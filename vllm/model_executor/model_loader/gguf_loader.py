# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections import Counter
from collections.abc import Generator
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.device_allocator.alloc_conf import (
    expandable_segments_enabled,
    non_expandable_allocations,
)
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.gguf_adapters import (
    get_mmproj_file,
    get_weights_adapter,
)
from vllm.model_executor.model_loader.utils import (
    initialize_model,
    process_weights_after_loading,
)
from vllm.model_executor.model_loader.weight_utils import (
    download_gguf,
    get_gguf_extra_tensor_names,
    get_gguf_weight_type_map,
    gguf_quant_weights_iterator,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.gguf_utils import reuse_gguf_metadata
from vllm.transformers_utils.repo_utils import hf_api
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.torch_utils import set_default_torch_dtype

if TYPE_CHECKING:
    from vllm.config import CacheConfig, ParallelConfig, SchedulerConfig
    from vllm.config.engram import EngramConfig

logger = init_logger(__name__)


def _gguf_placement_bytes(
    model: ModelConfig,
    host_ple: bool,
    tp: int = 1,
    *,
    shared_with: ModelConfig | None = None,
    rank: int = 0,
    pp: int = 1,
    stage: int = 0,
    dp: int = 1,
    ep: bool = False,
) -> tuple[int, int, int, int]:
    """Per-rank experts, other weights, whole-host PLE and largest expert param."""
    import gguf

    from vllm.distributed.utils import get_pp_indices
    from vllm.model_executor.layers.quantization.gguf_sharding import (
        expert_shard,
        gguf_layer_index,
    )
    from vllm.transformers_utils.gguf_utils import get_gguf_shard_files, read_gguf

    packed_experts = other_weights = ple = largest_expert_param = 0
    adapter = get_weights_adapter(model)
    name_map = adapter.build_name_map(model)
    if shared_with is not None:
        # Embedded drafts reuse the target's vocabulary tables.
        shared = get_weights_adapter(shared_with).build_name_map(shared_with)
        name_map = {k: v for k, v in name_map.items() if k not in shared}
    text = model.hf_text_config
    start, end = get_pp_indices(text.num_hidden_layers, stage, pp)
    tensors = {
        name_map[t.name]: t
        for shard in get_gguf_shard_files(model.model)
        for t in read_gguf(shard).tensors
        if t.name in name_map
    }
    for param, tensor in tensors.items():
        index = gguf_layer_index(param)
        if pp > 1:
            if ".layers." in param:
                if not start <= index < end:
                    continue
            elif param.endswith(".embed_tokens.weight"):
                if stage and not (stage == pp - 1 and text.tie_word_embeddings):
                    continue
            elif stage != pp - 1:
                continue
        if host_ple and param.endswith(".ngram_embedding.weight"):
            ple += tensor.n_bytes
        elif len(tensor.shape) == 3 and "experts" in param.split("."):
            block, projection, _ = param.rsplit(".", 2)
            down_proj = "w2" if projection in ("w1", "w2", "w3") else "down_proj"
            down = tensors.get(f"{block}.{down_proj}.weight")
            size = cdiv(tensor.n_bytes, tp * dp)
            if down is not None:
                width, _, count = map(int, down.shape)
                plan = expert_shard(
                    width, count, down.tensor_type, tp * dp, rank, index, ep=ep
                )
                size = (
                    tensor.n_bytes
                    * plan.local_experts
                    * plan.local_width
                    // (count * width)
                )
            packed_experts += size
            if projection in ("gate_proj", "up_proj", "w1", "w3"):
                size *= 2
            largest_expert_param = max(largest_expert_param, size)
        elif ".shared_expert." in param:
            down = tensors.get(param.rsplit(".", 2)[0] + ".down_proj.weight")
            divisor = 1
            if down is not None:
                block, _ = gguf.GGML_QUANT_SIZES[down.tensor_type]
                if int(down.shape[0]) % (tp * block) == 0:
                    divisor = tp
            other_weights += cdiv(tensor.n_bytes, divisor)
        elif param.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
            other_weights += cdiv(tensor.n_bytes, min(tp, text.num_key_value_heads))
        elif param.endswith(".linear_attn.out_proj.weight") and getattr(
            text, "linear_num_value_heads", 0
        ) > getattr(text, "linear_num_key_heads", 0):
            assert isinstance(model.dtype, torch.dtype)
            other_weights += cdiv(tensor.n_elements * model.dtype.itemsize, tp)
        else:
            other_weights += adapter.estimate_device_bytes(
                param, tensor, model.dtype, tp
            )
    # Companion encoder weights are resident on each TP rank during loading.
    mmproj = get_mmproj_file(model) if shared_with is None else None
    if mmproj is not None:
        other_weights += sum(tensor.n_bytes for tensor in read_gguf(mmproj).tensors)
    return packed_experts, other_weights, ple, largest_expert_param


def resolve_gguf_ple_disk_offload(
    model: ModelConfig, engram: "EngramConfig", host_experts: int
) -> None:
    """Choose PLE storage after reserving the host share of expert weights."""
    if (
        (
            not engram.disk_offload
            and (not engram.cpu_offload or not engram.auto_disk_offload)
        )
        or engram.peer_group_size
        or not os.path.isfile(model.model)
    ):
        return

    from vllm.transformers_utils.gguf_utils import get_gguf_shard_files, read_gguf
    from vllm.utils.cpu_resource_utils import get_available_memory

    table = next(
        (
            tensor
            for shard in get_gguf_shard_files(model.model)
            for tensor in read_gguf(shard).tensors
            if tensor.name == "per_layer_token_embd.weight"
        ),
        None,
    )
    if table is None or table.tensor_type.name in ("F32", "F16", "BF16"):
        logger.warning("PLE disk offload requires packed GGUF rows. Using RAM.")
        engram.disk_offload = False
        engram.cpu_offload = True
        return
    ple = table.n_bytes
    reserve = int(engram.disk_offload_host_reserve_gib * GiB_bytes)
    available = get_available_memory()
    if ple > max(0, available - reserve - host_experts):
        engram.disk_offload = True
    logger.info(
        "GGUF PLE storage=%s, table %.2f GiB, available RAM %.2f GiB, "
        "expert weights %.2f GiB, host reserve %.2f GiB.",
        "disk" if engram.disk_offload else "RAM",
        ple / GiB_bytes,
        available / GiB_bytes,
        host_experts / GiB_bytes,
        reserve / GiB_bytes,
    )


def _gguf_expert_offload_bytes(
    *,
    experts: int,
    largest_expert_param: int,
    other: int,
    host_ple: int,
    host_available: int,
    budgets: list[int],
    fixed_kv: int | None,
    probe_tokens: int,
    minimum_tokens: int,
) -> int:
    """Size a common per-rank UVA budget before workers measure live memory."""
    from vllm.v1.core.sched.prefill_budget import (
        KV_CACHE_NON_TORCH_RESERVE_BYTES,
        PREFILL_RUNTIME_HEADROOM,
        estimate_prefill_probe_bytes,
    )

    remaining = min(budgets) - experts - other - PREFILL_RUNTIME_HEADROOM
    host_per_rank = max(0, host_available - host_ple) // len(budgets)
    minimum = estimate_prefill_probe_bytes(minimum_tokens) if minimum_tokens else 0
    # Preserve full residency whenever the smallest probe and requested KV fit.
    needed = max(0, minimum + (fixed_kv or 0) - remaining)
    offload = 0
    if needed:
        # For automatic KV, keep the driver's share of warmup headroom
        # separate from the initial KV target.
        target = estimate_prefill_probe_bytes(probe_tokens) + (
            fixed_kv or (GiB_bytes + KV_CACHE_NON_TORCH_RESERVE_BYTES)
        )
        # Shrink optional workspace first. Live measurements can still admit
        # larger batches or reclaim memory currently charged to the cgroup.
        preferred = min(experts, max(needed, target - remaining))
        # UVA tests the budget before allocating each whole parameter. Leave
        # room for the last one, irrespective of checkpoint order.
        host_limit = host_per_rank - largest_expert_param
        offload = min(preferred, max(needed, host_limit))
        if offload < preferred:
            logger.info(
                "Reducing optional prefill workspace: "
                "expert offload %.2f -> %.2f GiB per GPU due to host headroom.",
                preferred / GiB_bytes,
                offload / GiB_bytes,
            )
    host_experts = min(experts, offload + largest_expert_param) if offload else 0
    host_required = host_ple + len(budgets) * host_experts
    if needed > experts or host_required > host_available:
        logger.warning(
            "GGUF placement estimated shortfall: %.2f GiB on the tightest GPU, "
            "%.2f GiB on host. Worker profiling will verify capacity.",
            max(0, needed - experts) / GiB_bytes,
            max(0, host_required - host_available) / GiB_bytes,
        )
    return offload


@reuse_gguf_metadata()
def estimate_gguf_expert_offload_gib(
    model: ModelConfig,
    draft: ModelConfig | None,
    parallel: "ParallelConfig",
    cache: "CacheConfig",
    scheduler: "SchedulerConfig",
    engram: "EngramConfig | None",
    num_speculative_tokens: int = 0,
    draft_tp: int | None = None,
) -> float:
    """Estimate the initial expert offload before workers can profile live memory."""
    from vllm import envs
    from vllm.utils.cpu_resource_utils import get_available_memory
    from vllm.utils.platform_utils import is_uva_available
    from vllm.v1.core.sched.prefill_budget import prefill_probe_sizes

    if (
        not current_platform.is_rocm()
        or model.quantization != "gguf"
        or not model.is_moe
        or model.dtype != torch.float16
        or model.enable_sleep_mode
        or parallel.nnodes != 1
        or parallel.data_parallel_size != parallel.data_parallel_size_local
        or parallel.enable_elastic_ep
        or parallel.prefill_context_parallel_size != 1
        or (
            parallel.pipeline_parallel_size > 1
            and model.hf_text_config.model_type not in ("qwen4_exp", "qwen4_exp_text")
        )
        or parallel.use_ubatching
        or parallel.distributed_executor_backend not in (None, "mp", "uni")
        or envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
        or not os.path.isfile(model.model)
        or (
            draft is not None
            and (draft.quantization != "gguf" or not os.path.isfile(draft.model))
        )
    ):
        logger.info(
            "Automatic GGUF expert placement unavailable for this model, "
            "offloader or parallel configuration."
        )
        return 0.0
    from vllm.platforms.rocm import get_vram_info_stateless, on_gfx906

    if not on_gfx906() or not is_uva_available():
        logger.info("Automatic GGUF expert placement requires gfx906 with UVA.")
        return 0.0

    tp = parallel.tensor_parallel_size
    pp = parallel.pipeline_parallel_size
    dp = parallel.data_parallel_size
    ranks = tp * pp * dp
    host_ple = engram is None or engram.cpu_offload or engram.disk_offload
    placements = [
        _gguf_placement_bytes(
            model,
            host_ple,
            tp,
            rank=replica * tp + local,
            pp=pp,
            stage=stage,
            dp=dp,
            ep=parallel.enable_expert_parallel,
        )
        for replica in range(dp)
        for stage in range(pp)
        for local in range(tp)
    ]
    experts = max(p[0] for p in placements)
    largest_expert_param = max(p[3] for p in placements)
    ple = sum(p[2] for p in placements[::tp])
    draft_budget = 0
    if experts == 0:
        logger.info("No packed GGUF expert tensors eligible for automatic offload.")
        return 0.0
    if draft is not None and (
        draft.model != model.model or draft.architecture == "Qwen4ExpMTP"
    ):
        draft_placements = [
            _gguf_placement_bytes(
                draft,
                host_ple,
                draft_tp or tp,
                rank=i,
                shared_with=model if draft.model == model.model else None,
            )
            for i in range(draft_tp or tp)
        ]
        draft_budget = max(p[0] + p[1] for p in draft_placements)
        ple += draft_placements[0][2] * dp
    device_ids = parallel.assigned_physical_gpu_ids or [
        current_platform.device_id_to_physical_device_id(i) for i in range(ranks)
    ]
    try:
        vram = get_vram_info_stateless(device_ids[:ranks])
    except Exception as exc:
        logger.warning("Cannot query free VRAM for automatic GGUF placement: %s", exc)
        return 0.0
    if len(vram) != ranks:
        logger.warning("Incomplete VRAM information for GGUF placement with TP=%d", tp)
        return 0.0

    from vllm.multimodal.gpu_ipc_memory import reserve_mm_ipc_gpu_memory

    # Fixed KV is sized against free VRAM and already includes MM IPC.
    fixed_kv = cache.kv_cache_memory_bytes
    utilization = cache.gpu_memory_utilization or 1.0
    if cache.enable_extensible_kv_cache is False:
        utilization = cache.resolved_gpu_memory_utilization
    budgets: list[int] = []
    for device, (free, total), placement in zip(
        device_ids[:ranks], vram, placements, strict=True
    ):
        budget = free
        if not fixed_kv:
            budget = reserve_mm_ipc_gpu_memory(
                min(free, int(total * utilization)),
                model.multimodal_config,
                getattr(parallel, "_api_process_count", 1),
            )
        # Express each rank's true remaining bytes against one common expert
        # offload limit. Only the last pipeline stage runs the draft.
        draft_bytes = draft_budget if len(budgets) // tp % pp == pp - 1 else 0
        budgets.append(budget - placement[0] - placement[1] - draft_bytes + experts)
        logger.info(
            "GGUF GPU %d: %.2f/%.2f GiB free, %.2f GiB budget, "
            "%.2f GiB experts and %.2f GiB other weights",
            device,
            free / GiB_bytes,
            total / GiB_bytes,
            budget / GiB_bytes,
            placement[0] / GiB_bytes,
            (placement[1] + draft_bytes) / GiB_bytes,
        )
    limit = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
    minimum = 0
    if scheduler.auto_prefill_chunk_size:
        minimum = prefill_probe_sizes(
            limit, scheduler.max_num_seqs * (1 + num_speculative_tokens)
        )[-1]
    host_available = get_available_memory()
    if engram and engram.disk_offload:
        ple = 0
    elif engram and engram.auto_disk_offload and ple and not parallel.enable_elastic_ep:
        # Size expert offload for the requested KV and probe before deciding
        # whether the remaining host memory can hold a resident PLE table.
        preferred = _gguf_expert_offload_bytes(
            experts=experts,
            largest_expert_param=largest_expert_param,
            other=0,
            host_ple=0,
            host_available=host_available,
            budgets=budgets,
            fixed_kv=fixed_kv,
            probe_tokens=min(limit, model.max_model_len, 12288),
            minimum_tokens=minimum,
        )
        host_experts = (
            min(experts, preferred + largest_expert_param) if preferred else 0
        )
        if host_experts:
            resolve_gguf_ple_disk_offload(
                model, engram, host_experts * ranks + ple // dp * (dp - 1)
            )
        if engram.disk_offload:
            ple = 0
    offload = _gguf_expert_offload_bytes(
        experts=experts,
        largest_expert_param=largest_expert_param,
        other=0,
        host_ple=ple,
        host_available=host_available,
        budgets=budgets,
        fixed_kv=fixed_kv,
        probe_tokens=min(limit, model.max_model_len, 12288),
        minimum_tokens=minimum,
    )
    logger.info(
        "GGUF placement estimate (GiB): limiting GPU %d, peak experts %.2f, "
        "host PLE %.2f, available host %.2f, "
        "expert offload target %.2f per rank (%.2f total), "
        "largest expert parameter %.2f per rank.",
        device_ids[budgets.index(min(budgets))],
        experts / GiB_bytes,
        ple / GiB_bytes,
        host_available / GiB_bytes,
        offload / GiB_bytes,
        offload * ranks / GiB_bytes,
        largest_expert_param / GiB_bytes,
    )
    return offload / GiB_bytes


def _compact_projection_weights(
    model: nn.Module, suffix: str | tuple[str, ...], dtype: torch.dtype
) -> None:
    # A small projection can pin an entire segment after adjoining weights
    # are repacked. Move them together before caching any views.
    groups: dict[int | None, list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if (
            not name.endswith(suffix)
            or isinstance(p, nn.UninitializedParameter)
            or not p.is_cuda
            or p.dtype != dtype
            or not p.is_contiguous()
            or p.nbytes != p.untyped_storage().nbytes()
            or getattr(p, "_vllm_is_uva_offloaded", False)
        ):
            continue
        # K-quants can be replaced by planar tensors during post-processing.
        # Keep them separate so Q8 views cannot pin their old storage.
        kind = None
        if dtype == torch.uint8:
            kind = model.get_parameter(name + "_type").weight_type
        groups.setdefault(kind, []).append(p)
    for weights in groups.values():
        if len(weights) < 2:
            continue
        packed = torch.cat([weight.view(-1) for weight in weights])
        views = packed.split([weight.numel() for weight in weights])
        for weight, view in zip(weights, views, strict=True):
            weight.data = view.view_as(weight)


class GGUFModelLoader(BaseModelLoader):
    """Model loader that can load GGUF files. This is useful for loading models
    that are quantized with GGUF and saved in the GGUF format. This loader
    supports loading both full models and sharded models.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        self._download_dir: TemporaryDirectory | None = None
        if load_config.model_loader_extra_config:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )

    @staticmethod
    def _get_mmproj_file(
        model_config: ModelConfig, model_name_or_path: str | None = None
    ) -> Path | None:
        return get_mmproj_file(model_config, model_name_or_path)

    def _prepare_weights(self, model_config: ModelConfig):
        model_name_or_path = model_config.model
        if os.path.isfile(model_name_or_path):
            return model_name_or_path
        # for raw HTTPS link
        if model_name_or_path.startswith(
            ("http://", "https://")
        ) and model_name_or_path.endswith(".gguf"):
            from vllm.connections import global_http_connection

            if self._download_dir is None:
                self._download_dir = TemporaryDirectory(
                    dir=self.load_config.download_dir
                )
            path = Path(self._download_dir.name) / "model.gguf"
            if not path.exists():
                global_http_connection.download_file(
                    model_name_or_path, path, chunk_size=1024 * 1024
                )
            return str(path)
        # repo id/filename.gguf
        if "/" in model_name_or_path and model_name_or_path.endswith(".gguf"):
            repo_id, filename = model_name_or_path.rsplit("/", 1)
            return hf_api().hf_hub_download(repo_id=repo_id, filename=filename)
        # repo_id:quant_type
        elif "/" in model_name_or_path and ":" in model_name_or_path:
            repo_id, quant_type = model_name_or_path.rsplit(":", 1)
            return download_gguf(
                repo_id,
                quant_type,
                cache_dir=self.load_config.download_dir,
                revision=model_config.revision,
                ignore_patterns=self.load_config.ignore_patterns,
            )

        raise ValueError(
            f"Unrecognised GGUF reference: {model_name_or_path} "
            "(expected local file, raw URL, <repo_id>/<filename>.gguf, "
            "or <repo_id>:<quant_type>)"
        )

    def _get_gguf_weights_map(self, model_config: ModelConfig):
        """GGUF uses this naming convention for their tensors from HF checkpoint:
        `blk.N.BB.weight` and `blk.N.BB.bias`
        where N signifies the block number of a layer, and BB signifies the
        attention/mlp layer components.
        See "Standardized tensor names" in
        https://github.com/ggerganov/ggml/blob/master/docs/gguf.md for details.
        """
        return get_weights_adapter(model_config).build_name_map(model_config)

    def _get_gguf_weight_type(
        self,
        model_config: ModelConfig,
        model_name_or_path: str,
        gguf_to_hf_name_map: dict[str, str],
    ) -> dict[str, str]:
        weight_type_map = get_gguf_weight_type_map(
            model_name_or_path, gguf_to_hf_name_map
        )
        mmproj_file = self._get_mmproj_file(model_config, model_name_or_path)
        if mmproj_file is not None:
            logger.info("Loading extra mm_proj weights from %s...", mmproj_file)
            mm_proj_weight_type_map = get_gguf_weight_type_map(
                str(mmproj_file), gguf_to_hf_name_map
            )
            weight_type_map.update(mm_proj_weight_type_map)
        return get_weights_adapter(model_config).transform_weight_types(weight_type_map)

    def _get_weights_iterator(
        self,
        model_config: ModelConfig,
        model_name_or_path: str,
        gguf_to_hf_name_map: dict[str, str],
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Iterate over GGUF model weights, loading from both main model file and
        mmproj.gguf for multimodal models.  Family-specific tensor transforms
        (fused-tensor splits, layout permutations) are applied by the matched
        weights adapter.
        """
        adapter = get_weights_adapter(model_config)
        mmproj_file = self._get_mmproj_file(model_config, model_name_or_path)
        if mmproj_file is not None:
            # Load mm_proj (mm_encoder + projector) for multimodal weights
            mmproj_weights = gguf_quant_weights_iterator(
                str(mmproj_file), gguf_to_hf_name_map
            )
            yield from adapter.transform_mmproj_weights(
                mmproj_weights, model_config, gguf_to_hf_name_map, mmproj_file
            )

        yield from adapter.transform_weights(
            gguf_quant_weights_iterator(model_name_or_path, gguf_to_hf_name_map),
            model_config,
        )

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(model_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        local_model_path = self._prepare_weights(model_config)
        gguf_weights_map = self._get_gguf_weights_map(model_config)
        model.load_weights(
            self._get_weights_iterator(model_config, local_model_path, gguf_weights_map)
        )

    @reuse_gguf_metadata()
    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> nn.Module:
        from vllm.model_executor.layers.quantization.gguf import GGUFConfig

        device_config = vllm_config.device_config
        local_model_path = self._prepare_weights(model_config)
        gguf_weights_map = self._get_gguf_weights_map(model_config)
        # we can only know if tie word embeddings after mapping weights
        extra_tensor_names = get_gguf_extra_tensor_names(
            local_model_path, gguf_weights_map
        )
        if (
            "lm_head.weight" in extra_tensor_names
            or "language_model.lm_head.weight" in extra_tensor_names
        ):
            model_config.hf_config.update({"tie_word_embeddings": True})
            model_config.hf_text_config.tie_word_embeddings = True

        weight_type_map = self._get_gguf_weight_type(
            model_config, local_model_path, gguf_weights_map
        )
        logger.info_once(
            "GGUF mapped tensor encodings for %s: %s",
            model_config.architecture,
            str(dict(Counter(weight_type_map.values()))),
        )
        logger.debug("GGUF checkpoint encoding by parameter: %s", weight_type_map)
        # filter out unquantized modules to skip
        unquant_names = [
            name.removesuffix(".weight")
            for name, weight_type in weight_type_map.items()
            if weight_type in ("F32", "F16", "BF16") and name.endswith(".weight")
        ]
        logger.debug(
            "GGUF unquantized modules: %s",
            unquant_names,
        )
        if model_config is not vllm_config.model_config:
            # MTP constructors also need the target model configuration.
            # Keep it in the loader context but scope the quantization to the
            # checkpoint being loaded.
            vllm_config = copy(vllm_config)
            vllm_config.quant_config = VllmConfig.get_quantization_config(
                model_config, self.load_config
            )
        quant_config = vllm_config.quant_config
        assert isinstance(quant_config, GGUFConfig)
        quant_config.unquantized_modules.extend(unquant_names)
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            import gguf

            from vllm.model_executor.layers.quantization.gguf_sharding import (
                gguf_layer_index,
            )

            quant_config.shared_expert_blocks = {
                gguf_layer_index(name): gguf.GGML_QUANT_SIZES[
                    gguf.GGMLQuantizationType[kind]
                ][0]
                for name, kind in weight_type_map.items()
                if name.endswith(".shared_expert.down_proj.weight")
            }

        target_device = torch.device(device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            # ROCm host transfers can lose checkpoint bytes in freshly mapped
            # expandable segments. Device-local repacking can use them safely.
            with (
                non_expandable_allocations()
                if current_platform.is_rocm() and target_device.type == "cuda"
                else nullcontext()
            ):
                with target_device:
                    model = initialize_model(
                        vllm_config=vllm_config,
                        model_config=model_config,
                        prefix=prefix,
                    )
                self.load_weights(model, model_config)

            if (
                current_platform.is_rocm()
                and model_config.hf_text_config.model_type
                in ("qwen4_exp", "qwen4_exp_text")
                and model_config.original_max_model_len == -1
                and vllm_config.parallel_config.world_size == 1
                and not model_config.enable_sleep_mode
                and vllm_config.weight_transfer_config is None
                and expandable_segments_enabled()
            ):
                _compact_projection_weights(
                    model,
                    (
                        ".shared_expert.down_proj.qweight",
                        ".linear_attn.in_proj_z.qweight",
                        ".self_attn.o_proj.qweight",
                        ".eh_proj.qweight",
                    ),
                    torch.uint8,
                )
                _compact_projection_weights(
                    model, ".linear_attn.out_proj.qweight", torch.int8
                )
                # The HC projections and indexers share allocator segments.
                # Moving only the HC weights leaves most of those segments
                # pinned by the smaller index projections.
                _compact_projection_weights(
                    model,
                    (
                        ".input_mix_weight_up.weight",
                        ".input_mix_weight_down_block_inject.weight",
                        ".input_mix_weight_down.weight",
                        ".self_attn.indexer.index_qk_proj.weight",
                    ),
                    torch.float16,
                )
            process_weights_after_loading(model, model_config, target_device)
        if model_config is vllm_config.model_config and model_config.is_moe:
            from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
                install_gguf_resident_workspace,
            )

            install_gguf_resident_workspace(model, vllm_config)
        return model
