# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Generator
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.device_allocator.alloc_conf import non_expandable_allocations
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
from vllm.utils.torch_utils import set_default_torch_dtype

if TYPE_CHECKING:
    from vllm.config import CacheConfig, ParallelConfig, SchedulerConfig
    from vllm.config.engram import EngramConfig

logger = init_logger(__name__)


def _gguf_placement_bytes(model: ModelConfig, host_ple: bool) -> tuple[int, int]:
    from vllm.transformers_utils.gguf_utils import get_gguf_shard_files, read_gguf

    packed_experts = other_weights = 0
    name_map = get_weights_adapter(model).build_name_map(model)
    for shard in get_gguf_shard_files(model.model):
        for tensor in read_gguf(shard).tensors:
            param = name_map.get(tensor.name)
            if param is None or (
                host_ple and param.endswith(".ngram_embedding.weight")
            ):
                continue
            if len(tensor.shape) == 3 and "experts" in param.split("."):
                packed_experts += tensor.n_bytes
            else:
                other_weights += tensor.n_bytes
    # Companion encoder weights are resident on each TP rank during loading.
    mmproj = get_mmproj_file(model)
    if mmproj is not None:
        other_weights += sum(tensor.n_bytes for tensor in read_gguf(mmproj).tensors)
    return packed_experts, other_weights


def estimate_gguf_expert_offload_gib(
    model: ModelConfig,
    draft: ModelConfig | None,
    parallel: "ParallelConfig",
    cache: "CacheConfig",
    scheduler: "SchedulerConfig",
    engram: "EngramConfig | None",
) -> float:
    """Estimate the initial expert offload before workers can profile live memory."""
    from vllm import envs
    from vllm.utils.platform_utils import is_uva_available
    from vllm.v1.core.sched.prefill_budget import (
        PREFILL_RUNTIME_HEADROOM,
        estimate_prefill_probe_bytes,
    )

    if (
        not current_platform.is_rocm()
        or model.quantization != "gguf"
        or not model.is_moe
        or model.dtype != torch.float16
        or model.enable_sleep_mode
        or parallel.nnodes != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.enable_expert_parallel
        or parallel.use_ubatching
        or parallel.distributed_executor_backend not in (None, "mp", "uni")
        or envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
        or not os.path.isfile(model.model)
        or (
            draft is not None
            and (draft.quantization != "gguf" or not os.path.isfile(draft.model))
        )
    ):
        return 0.0
    from vllm.platforms.rocm import get_vram_info_stateless, on_gfx906

    if not on_gfx906() or not is_uva_available():
        return 0.0

    host_ple = engram is None or engram.cpu_offload or engram.disk_offload
    experts, other = _gguf_placement_bytes(model, host_ple)
    if experts == 0:
        return 0.0
    tp = parallel.tensor_parallel_size
    # Expert projections are TP-sharded on this path. Other tensors can be
    # replicated or expanded during loading, so charge their packed size in full.
    weights = (experts + tp - 1) // tp + other
    if draft is not None and draft.model != model.model:
        draft_experts, draft_other = _gguf_placement_bytes(draft, host_ple)
        weights += (draft_experts + tp - 1) // tp + draft_other
    device_ids = parallel.assigned_physical_gpu_ids or [
        current_platform.device_id_to_physical_device_id(i) for i in range(tp)
    ]
    try:
        vram = get_vram_info_stateless(device_ids[:tp])
    except Exception as exc:
        logger.debug("Cannot query free VRAM for automatic GGUF placement: %s", exc)
        return 0.0
    utilization = cache.gpu_memory_utilization or 1.0
    budget = min(min(free, int(total * utilization)) for free, total in vram)
    if model.multimodal_config is not None:
        from vllm.multimodal.gpu_ipc_memory import reserve_mm_ipc_gpu_memory

        budget = reserve_mm_ipc_gpu_memory(
            budget,
            model.multimodal_config,
            getattr(parallel, "_api_process_count", 1),
        )
    # Fully resident models with ample room retain their normal execution path.
    if weights <= budget - PREFILL_RUNTIME_HEADROOM:
        return 0.0
    probe_tokens = min(scheduler.max_num_batched_tokens, model.max_model_len, 12288)
    workspace = estimate_prefill_probe_bytes(probe_tokens) + PREFILL_RUNTIME_HEADROOM
    kv = cache.kv_cache_memory_bytes or 2 * PREFILL_RUNTIME_HEADROOM
    needed = max(0, weights + workspace + kv - budget)
    return min((experts + tp - 1) // tp, needed) / (1 << 30)


class GGUFModelLoader(BaseModelLoader):
    """Model loader that can load GGUF files. This is useful for loading models
    that are quantized with GGUF and saved in the GGUF format. This loader
    supports loading both full models and sharded models.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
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
            return hf_hub_download(url=model_name_or_path)
        # repo id/filename.gguf
        if "/" in model_name_or_path and model_name_or_path.endswith(".gguf"):
            repo_id, filename = model_name_or_path.rsplit("/", 1)
            return hf_hub_download(repo_id=repo_id, filename=filename)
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
                mmproj_file, gguf_to_hf_name_map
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
                mmproj_file, gguf_to_hf_name_map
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

        weight_type_map = self._get_gguf_weight_type(
            model_config, local_model_path, gguf_weights_map
        )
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

            process_weights_after_loading(model, model_config, target_device)
        return model
