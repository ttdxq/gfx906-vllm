# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD ROCm QSA owner with Triton and native Octave HIP kernels."""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, ClassVar, cast
from weakref import WeakValueDictionary

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import _custom_ops as ops
from vllm.config import (
    CompilationMode,
    CUDAGraphMode,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.device_allocator.alloc_conf import non_expandable_allocations
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.gguf import (
    try_gguf_sigmoid_gated_out_proj_mmvq,
)
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx906
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.backends.rocm_octave_attn import _on_rdna4
from vllm.v1.attention.backends.utils import (
    get_per_token_head_scale_views,
    set_triton_ptr_range,
)
from vllm.v1.attention.ops import rocm_octave
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    KVQuantMode,
    SparseCacheRole,
    get_kv_quant_mode,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

if TYPE_CHECKING:
    from vllm.v1.attention.ops.rocm_octave_rdna4.hip import HipOctave

from ..common.qsa import (
    Qwen4ExpQSAHiSparseMetadata,
    Qwen4ExpQSAHiSparseMetadataBuilder,
    Qwen4ExpQSAMetadata,
    Qwen4ExpQSAMetadataBuilder,
)
from ..common.qsa_indexer import (
    QSA_ACTIVATION_DTYPES,
    QSAIndexerMetadata,
    qsa_kv_cache_dtype,
)
from .ops.hc import hc_gate_mix
from .qsa_indexer import QSAIndexer


class _CacheOnlyPrefillComplete(Exception):
    """Internal early exit once cache-only MTP prefill finishes KV/index writes."""

_QSA_ROPE_CACHE: WeakValueDictionary[tuple[Any, ...], RotaryEmbedding] = (
    WeakValueDictionary()
)


def _rdna4_sparse_wmma_geometry(
    head_size: int, rope_dim: int, num_heads: int, num_kv_heads: int
) -> bool:
    return (
        (head_size, rope_dim) == (256, 64)
        and num_heads % num_kv_heads == 0
        and 8 <= num_heads // num_kv_heads <= 16
    )


def _rdna4_sparse_splits(num_q: int, max_splits: int) -> int:
    """Trade split parallelism for fewer merges as the query grid grows."""
    if num_q <= 2:
        limit = 64
    elif num_q <= 8:
        limit = 32
    elif num_q <= 16:
        limit = 8
    elif num_q <= 32:
        limit = 4
    elif num_q <= 256:
        limit = 2
    else:
        limit = 1
    return max(1, min(limit, max_splits))


def _octave_mid_o_capacity(vllm_config: VllmConfig, *, wmma: bool = False) -> int:
    """Query rows times splits the Octave split-KV partials hold: every split
    up to the cudagraph capture size, and one split per row of a full chunk."""
    if wmma:
        # The largest split grid above is 256 queries × two partials.
        # Larger query batches write directly to the output.
        return 512
    capture = vllm_config.compilation_config.max_cudagraph_capture_size or 4
    return max(
        capture * vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph,
        2 * vllm_config.scheduler_config.max_num_batched_tokens,
    )


# Exact window of the Octave QSA cache: fp16 shadow tables (entries, powers of
# two) of every stored token and of each sequence's leading positions; the
# kernels keep the last 64 and the first 4 selected positions exact.
_OCTAVE_WINDOW_ENTRIES = 16384
_OCTAVE_SINK_ENTRIES = 2048


class Qwen4ExpROCmQSAMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    """Reserve the Octave workspace for ROCm QSA."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Layers run one after another, so they share one set of Octave
        # split-KV partials; reserve it before the workspace is locked.
        if kv_cache_spec.kv_quant_mode.is_octave and is_workspace_manager_initialized():
            num_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            rdna4 = _on_rdna4()
            wmma = rdna4 and _rdna4_sparse_wmma_geometry(
                kv_cache_spec.head_size,
                rocm_octave.registered_rope_dim(kv_cache_spec.head_size),
                num_heads,
                kv_cache_spec.num_kv_heads,
            )
            numel = (
                _octave_mid_o_capacity(vllm_config, wmma=wmma)
                * num_heads
                * (kv_cache_spec.head_size + 2)
            )
            if rdna4:
                output_shape = (
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    num_heads,
                    kv_cache_spec.head_size,
                )
                current_workspace_manager().get_simultaneous(
                    ((numel,), torch.float32), (output_shape, torch.float32)
                )
            else:
                current_workspace_manager().get_simultaneous(((numel,), torch.float32))


_OCTAVE_CACHE_DTYPES: tuple[CacheDType, ...] = (
    "octave_k3v4",
    "octave_k3v3",
    "octave_k3v3_compact",
)
_QSA_CACHE_DTYPES: tuple[CacheDType, ...] = (
    "auto",
    "float16",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "int8_per_token_head",
    "int4_per_token_head",
    *_OCTAVE_CACHE_DTYPES,
)


class Qwen4ExpQSABackend(AttentionBackend):
    """Full-attention cache backend used by the merged QSA owner.

    With an Octave `kv_cache_dtype` the main K/V cache holds one packed
    Octave slot per (token, KV head) and sparse attention runs the Octave
    sparse decode kernel over the selected positions.
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = list(QSA_ACTIVATION_DTYPES)
    # fp8/fp8_e4m3: uint8 storage read by the QSA Triton kernel.
    # octave_*: packed slots handled by the Octave kernels.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = list(_QSA_CACHE_DTYPES)
    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.kv_quant_mode in (
            KVQuantMode.INT8_PER_TOKEN_HEAD,
            KVQuantMode.INT4_PER_TOKEN_HEAD,
        ):
            from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

            return TritonAttentionBackend.customize_spec(spec)
        from vllm.v1.attention.backends.rocm_octave_attn import (
            RocmOctaveAttentionBackend,
        )

        return RocmOctaveAttentionBackend.customize_spec(spec)

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAImpl]:
        return Qwen4ExpQSAImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAMetadataBuilder]:
        return Qwen4ExpROCmQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        # Whole-block restore through a KV connector (UMBPStoreConnector)
        # matches the GPU prefix cache; see test_gsm8k_offloading.py.
        return True


class ROCmQSAHiSparseMetadataBuilder(Qwen4ExpQSAHiSparseMetadataBuilder):
    stage_full_prefix = False


class ROCmQSAHiSparseBackend(Qwen4ExpQSABackend):
    @staticmethod
    def get_builder_cls() -> type[ROCmQSAHiSparseMetadataBuilder]:
        return ROCmQSAHiSparseMetadataBuilder


class Qwen4ExpQSAImpl(AttentionImplBase[Qwen4ExpQSAMetadata]):
    """Run paged sparse GQA with Triton or native Octave HIP kernels."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
    ) -> None:
        """Initialize QSA state and preserve the optional Octave cache path."""
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if kv_cache_dtype not in _QSA_CACHE_DTYPES:
            raise NotImplementedError(
                "Qwen4Exp QSA requires an FP16, BF16, FP8-e4m3, INT4/8 per-token-head, "
                "or Octave KV cache"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.draft_rows: torch.Tensor | None = None
        self._kv_view_cache: tuple[torch.Tensor, ...] | None = None
        self.octave_fmt: rocm_octave.OctaveFormat | None = None
        self._octave_rdna4: HipOctave | None = None
        self._octave_wmma = False
        if self.kv_cache_dtype in _OCTAVE_CACHE_DTYPES:
            rope_dim = rocm_octave.registered_rope_dim(self.head_size)
            if _on_rdna4():
                from vllm.v1.attention.ops.rocm_octave_rdna4.hip import (
                    get_geometry_engine,
                )

                arch = torch.cuda.get_device_properties(
                    torch.accelerator.current_device_index()
                ).gcnArchName.split(":")[0]
                self._octave_rdna4 = get_geometry_engine(self.head_size, rope_dim, arch)
                self._octave_wmma = _rdna4_sparse_wmma_geometry(
                    self.head_size, rope_dim, self.num_heads, self.num_kv_heads
                )
                self.octave_fmt = self._octave_rdna4.layout(self.kv_cache_dtype)
            else:
                self.octave_fmt = rocm_octave.OctaveFormat.from_cache_dtype(
                    self.kv_cache_dtype, self.head_size, rope_dim
                )
            self._octave_signs: torch.Tensor | None = None
            self._octave_mid_o: torch.Tensor | None = None
            self._octave_output: torch.Tensor | None = None
            vllm_config = get_current_vllm_config()
            self._octave_max_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )
            self._octave_splits = (
                vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph
            )
            self._octave_capacity = _octave_mid_o_capacity(
                vllm_config, wmma=self._octave_wmma
            )
            self._octave_positions: torch.Tensor | None = None
            device = torch.device("cuda", torch.accelerator.current_device_index())
            dtype = vllm_config.model_config.dtype
            row = (self.num_kv_heads, 2 * self.head_size)

            def table(entries: int) -> tuple[torch.Tensor, ...]:
                return (
                    torch.zeros((entries, *row), dtype=dtype, device=device),
                    torch.full((entries,), -1, dtype=torch.int32, device=device),
                    torch.zeros(entries, dtype=torch.int32, device=device),
                )

            self._wtab, self._wtags, self._wlocks = table(_OCTAVE_WINDOW_ENTRIES)
            self._stab, self._stags, self._slocks = table(_OCTAVE_SINK_ENTRIES)

    def _octave_sign_bits(self, device: torch.device) -> torch.Tensor:
        assert self.octave_fmt is not None
        if self._octave_signs is None or self._octave_signs.device != device:
            self._octave_signs = rocm_octave.sign_bits(self.octave_fmt.head_size).to(
                device
            )
        return self._octave_signs

    def _octave_buffers(
        self, num_q: int, device: torch.device
    ) -> tuple[torch.Tensor | None, int, torch.Tensor | None]:
        """Use stable shared workspace for split partials and FP32 output."""
        capacity = self._octave_capacity
        splits = (
            _rdna4_sparse_splits(num_q, self._octave_splits)
            if self._octave_wmma
            else max(2, min(self._octave_splits, capacity // max(num_q, 1)))
        )
        row = self.head_size + 2
        numel = capacity * self.num_heads * row
        output = None
        if is_workspace_manager_initialized() and self._octave_rdna4 is not None:
            buf, output = current_workspace_manager().get_simultaneous(
                ((numel,), torch.float32),
                ((num_q, self.num_heads, self.head_size), torch.float32),
            )
        elif is_workspace_manager_initialized():
            (buf,) = current_workspace_manager().get_simultaneous(
                ((numel,), torch.float32)
            )
        else:
            if self._octave_mid_o is None:
                self._octave_mid_o = torch.empty(
                    numel, dtype=torch.float32, device=device
                )
            buf = self._octave_mid_o
            if self._octave_rdna4 is not None:
                if self._octave_output is None:
                    self._octave_output = torch.empty(
                        self._octave_max_tokens,
                        self.num_heads,
                        self.head_size,
                        dtype=torch.float32,
                        device=device,
                    )
                output = self._octave_output[:num_q]
        mid_o = (
            buf[: num_q * self.num_heads * splits * row].view(
                num_q, self.num_heads, splits, row
            )
            if splits > 1
            else None
        )
        return mid_o, splits, output

    def _quant_cache_views(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return unpadded data and inline scales for the currently bound cache."""
        cached = self._kv_view_cache
        if cached is None or cached[0] is not kv_cache:
            is_int4 = self.kv_cache_dtype == "int4_per_token_head"
            width = self.head_size // 2 if is_int4 else self.head_size
            padded_head_size = width + 4
            assert kv_cache.dtype == (torch.uint8 if is_int4 else torch.int8)
            assert kv_cache.shape[-1] == 2 * padded_head_size
            data = kv_cache.transpose(1, 2)
            key_cache = data[..., :width]
            value_cache = data[..., padded_head_size : padded_head_size + width]
            k_scale, v_scale = get_per_token_head_scale_views(kv_cache)
            views = (key_cache, value_cache, k_scale, v_scale)
            set_triton_ptr_range(kv_cache, *views)
            cached = (kv_cache, *views)
            self._kv_view_cache = cached
        return cached[1], cached[2], cached[3], cached[4]

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
    ) -> None:
        """Store K/V in the configured paged cache format."""
        if self.kv_cache_dtype in ("int4_per_token_head", "int8_per_token_head"):
            from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
                triton_reshape_and_cache_flash_per_token_head_quant,
            )

            key_cache, value_cache, k_scale, v_scale = self._quant_cache_views(kv_cache)
            n = slot_mapping.shape[0]
            if n == 0:
                return
            triton_reshape_and_cache_flash_per_token_head_quant(
                key[:n],
                value[:n],
                key_cache,
                value_cache,
                k_scale,
                v_scale,
                slot_mapping,
                kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            )
            return
        if self.octave_fmt is None:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
            ops.reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )
            return
        n = slot_mapping.shape[0]
        if n == 0:
            return
        if positions is not None:
            self._octave_positions = positions[:n].to(torch.int32)
        signs = self._octave_sign_bits(key.device)
        if self._octave_rdna4 is not None:
            self._octave_rdna4.store(
                key[:n], value[:n], kv_cache, slot_mapping, signs, self.kv_cache_dtype
            )
            window_store = self._octave_rdna4.window_store
        else:
            torch.ops._C.octave_cache_store(
                key[:n],
                value[:n],
                kv_cache,
                slot_mapping,
                signs,
                signs,
                self.octave_fmt.kernel_code,
            )
            window_store = torch.ops._C.octave_window_store
        assert self._octave_positions is not None
        window_store(
            key[:n],
            value[:n],
            slot_mapping,
            self._octave_positions[:n],
            self._wtab,
            self._wtags,
            self._wlocks,
            self._stab,
            self._stags,
            self._slocks,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        query_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        if self.octave_fmt is not None:
            assert self._octave_positions is not None
            signs = self._octave_sign_bits(query.device)
            mid_o, splits, fp32_output = self._octave_buffers(num_tokens, query.device)
            if self._octave_rdna4 is not None:
                assert fp32_output is not None
                self._octave_rdna4.decode_sparse(
                    query[:num_tokens],
                    kv_cache,
                    attn_metadata.block_table,
                    token_to_req,
                    logical_indices,
                    signs,
                    self.kv_cache_dtype,
                    positions=self._octave_positions[:num_tokens],
                    wtab=self._wtab,
                    wtags=self._wtags,
                    stab=self._stab,
                    stags=self._stags,
                    scale=self.scale,
                    splits=splits,
                    out=fp32_output,
                    scratch=mid_o,
                )
                output[:num_tokens].copy_(fp32_output)
                return output
            assert mid_o is not None
            torch.ops._C.octave_decode_sparse(
                output[:num_tokens],
                query[:num_tokens],
                kv_cache,
                attn_metadata.block_table,
                token_to_req,
                logical_indices,
                mid_o,
                signs,
                signs,
                self.scale,
                splits,
                self.octave_fmt.kernel_code,
                self._octave_positions[:num_tokens],
                self._wtab,
                self._wtags,
                self._stab,
                self._stags,
            )
            return output
        if isinstance(attn_metadata, Qwen4ExpQSAHiSparseMetadata):
            self._attend_tiered(
                layer,
                query[:num_tokens],
                logical_indices,
                output[:num_tokens],
                attn_metadata,
                query_positions,
            )
        elif (
            self.draft_rows is not None
            and query_positions is not None
            and num_tokens > self.draft_rows.numel()
        ):
            # All rows have already updated KV and both index caches. Keep
            # the original reduction order for the rows consumed by MTP.
            rows = self.draft_rows[: attn_metadata.block_table.shape[0]]
            selected_queries = query.index_select(0, rows)
            selected_output = torch.empty_like(selected_queries)
            self._attend(
                layer,
                selected_queries,
                kv_cache,
                logical_indices.index_select(0, rows),
                attn_metadata.block_table,
                token_to_req.index_select(0, rows),
                selected_output,
                query_positions.index_select(0, rows),
                batch_rows=num_tokens,
            )
            output.index_copy_(0, rows, selected_output)
        else:
            self._attend(
                layer,
                query[:num_tokens],
                kv_cache,
                logical_indices,
                attn_metadata.block_table,
                token_to_req,
                output[:num_tokens],
                query_positions,
            )
        return output

    def kv_view(self, rows: torch.Tensor) -> torch.Tensor:
        return rows.unflatten(-1, (self.num_kv_heads, -1)).transpose(1, 2)

    def _attend_tiered(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        selected: torch.Tensor,
        output: torch.Tensor,
        metadata: Qwen4ExpQSAHiSparseMetadata,
        positions: torch.Tensor | None,
    ) -> None:
        from vllm.v1.hisparse.rocm import (
            stream_ordered_prefill,
            stream_prefill,
            try_allocate_ordered_prefill,
        )

        from .ops.qsa import supports_qsa_window

        group = cast(HiSparseMLAIndexGroup, layer.index_group)
        cache = group.cache(0)
        runtime = cache.runtime
        assert cache.view is not None and cache.block_table is not None
        assert runtime.request_state_indices is not None
        requests = metadata.req_id_per_token[: query.shape[0]]
        batch_rows = query.shape[0]
        full_output = output
        decodes = metadata.num_decode_tokens
        rows = self.draft_rows
        if (
            rows is not None
            and positions is not None
            and decodes < batch_rows
            and batch_rows > rows.numel()
        ):
            # KV writes cover the full chunk. Only the sampled draft rows
            # need host reads, with the original batch's reduction order.
            rows = rows[metadata.num_decodes : metadata.num_reqs]
            if decodes:
                # Keep the original verification rows and their request IDs
                # together when resolving the hot-cache union.
                rows = torch.cat((torch.arange(decodes, device=rows.device), rows))
            query = query.index_select(0, rows)
            selected = selected.index_select(0, rows)
            requests = requests.index_select(0, rows)
            positions = positions.index_select(0, rows)
            output = torch.empty_like(query)
        else:
            rows = None
        if cache.all_context_pages_resident and decodes < query.shape[0]:
            states = runtime.request_state_indices[requests.long()]
            self._attend(
                layer,
                query,
                self.kv_view(cache.view.cache),
                selected,
                cache.block_table,
                states,
                output,
                positions,
                batch_rows=batch_rows,
            )
            if rows is not None:
                full_output.index_copy_(0, rows, output)
            return

        # Physical row IDs already include inter-layer padding. Present one
        # flat page without reapplying the resident page stride in attention.
        table = torch.zeros((1, 1), device=query.device, dtype=torch.int32)
        zero_req = torch.zeros_like(requests)

        def attend_physical(part: slice, rows: torch.Tensor, indices: torch.Tensor):
            self._attend(
                layer,
                query[part],
                self.kv_view(rows),
                indices,
                table,
                zero_req[part],
                output[part],
                None,
                batch_rows=batch_rows,
            )

        if decodes:
            physical = group.convert_logical_to_physical_topk(
                0,
                selected[:decodes],
                metadata,
                block_stride_rows=None,
                return_valid_counts=False,
            )
            assert isinstance(physical, torch.Tensor)
            hot = runtime.hot
            length = (
                hot.cache.shape[0] - 1
            ) * hot.attention_block_stride + hot.block_size
            flat = hot.cache.as_strided(
                (1, length, runtime.row_width),
                (length * runtime.row_width, runtime.row_width, 1),
            )
            attend_physical(slice(0, decodes), flat, physical)

        resident = cache.view.cache

        def attend_span(begin: int, end: int, bound: int) -> None:
            # Drop this window before allocating the next request's workspace.
            workspace = None
            if (
                rows is None
                and (
                    metadata.prefill_spans
                    or metadata.num_reqs - metadata.num_decodes == 1
                )
                # Block-aligned prefills may have fewer rows than the scheduler
                # budget. Two selections per position still amortize staging.
                and 65536 < bound <= selected[begin:end].numel() // 2
                and supports_qsa_window(query[begin:end], resident, self.num_kv_heads)
                and selected.dtype == requests.dtype == torch.int32
                and selected.device == requests.device == query.device
                and selected.is_contiguous()
                and requests.is_contiguous()
                and selected.ndim == 2
                and selected.shape[0] == query.shape[0]
                and requests.shape == (query.shape[0],)
            ):
                workspace = try_allocate_ordered_prefill(
                    runtime.cache_ops.host,
                    selected[begin:end],
                    bound,
                    16,
                    (self.num_heads, self.head_size + 4),
                    # Short tails need both KV heads in the same pass.
                    split_heads=end - begin > 512,
                )
            if workspace is not None:
                # The indexer emits complete groups in position order, followed
                # by a causal tail. Preserve the single-split 16-column reduction.
                tile, heads, _ = workspace.state.shape
                kv = workspace.slots.unflatten(-1, (-1, 2 * self.head_size)).transpose(
                    1, 2
                )
                for start in range(begin, end, tile):
                    part = slice(start, min(start + tile, end))
                    for index, indices, bounds in stream_ordered_prefill(
                        cache, selected[part], requests[part], workspace, 16
                    ):
                        head = slice(index * heads, (index + 1) * heads)
                        self._attend(
                            layer,
                            query[part, head],
                            kv,
                            indices,
                            table,
                            zero_req[part],
                            output[part, head],
                            None,
                            window_bounds=bounds,
                            window_state=workspace.state[: indices.shape[0]],
                        )
                return
            assert group.prefill_stream is not None
            for tile, payload, indices in stream_prefill(
                cache,
                selected[begin:end],
                requests[begin:end],
                group.prefill_stream,
                bound,
            ):
                part = slice(begin + tile.start, begin + tile.stop)
                attend_physical(part, payload, indices)
                self._kv_view_cache = None

        if decodes < query.shape[0]:
            if rows is None and metadata.prefill_spans:
                for span in metadata.prefill_spans:
                    attend_span(*span)
            else:
                attend_span(decodes, query.shape[0], metadata.prefill_row_bound)
        if rows is not None:
            full_output.index_copy_(0, rows, output)

    def _attend(
        self,
        layer,
        query,
        kv_cache,
        logical_indices,
        block_table,
        token_to_req,
        output,
        query_positions,
        *,
        batch_rows=None,
        window_bounds=None,
        window_state=None,
    ) -> None:
        k_scale_cache = v_scale_cache = None
        if self.kv_cache_dtype in ("int4_per_token_head", "int8_per_token_head"):
            key_cache, value_cache, k_scale_cache, v_scale_cache = (
                self._quant_cache_views(kv_cache)
            )
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
            key_cache = canonicalize_singleton_dim_strides(key_cache)
            value_cache = canonicalize_singleton_dim_strides(value_cache)
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            assert key_cache.dtype == torch.uint8, (
                "fp8 KV cache must be uint8 storage; a config mismatch would "
                "silently double the view's shape"
            )
            fp8_dtype = current_platform.fp8_dtype()
            key_cache = key_cache.view(fp8_dtype)
            value_cache = value_cache.view(fp8_dtype)
        if query.dtype not in QSA_ACTIVATION_DTYPES:
            raise NotImplementedError("Qwen4Exp QSA requires FP16 or BF16 queries")
        if key_cache.dtype in QSA_ACTIVATION_DTYPES and key_cache.dtype != query.dtype:
            raise ValueError("Qwen4Exp QSA cache dtype must match its query dtype")
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3") and (
            layer._k_scale_float != 1.0 or layer._v_scale_float != 1.0
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA with an FP8 KV cache requires unit scales on "
                "the AMD path (the NVIDIA port's host-side dequant fold is "
                "not yet ported here). Use bf16 KV caches or unit scales."
            )

        from .ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            query,
            key_cache,
            value_cache,
            logical_indices,
            block_table,
            token_to_req,
            output,
            query_positions=query_positions,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            batch_rows=batch_rows,
            window_bounds=window_bounds,
            window_state=window_state,
        )


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        from .model import without_modelopt_fp4

        nn.Module.__init__(self)
        compilation_config = vllm_config.compilation_config
        self._direct_eager_attention = (
            on_gfx906()
            and compilation_config.mode == CompilationMode.NONE
            and compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        )
        self._fuse_gguf_output_projection = (
            self._direct_eager_attention and not vllm_config.parallel_config.enable_dbo
        )
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype not in QSA_ACTIVATION_DTYPES:
            raise NotImplementedError("Qwen4Exp QSA requires FP16 or BF16")
        cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        if cache_dtype not in _QSA_CACHE_DTYPES:
            raise NotImplementedError(
                "Qwen4Exp QSA requires an FP16, BF16, FP8-e4m3, INT8 per-token-head, "
                "or Octave KV cache"
            )
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        spec_config = vllm_config.speculative_config
        target_config = (
            spec_config and spec_config.target_model_config
        ) or model_config
        mm_config = target_config.multimodal_config
        rope_factor = mrope_positions_factor(vllm_config)
        rope_parameters = config.rope_parameters or {}
        self._can_trim_rope_cache = (
            vllm_config.cache_config.enable_extensible_kv_cache
            and vllm_config.kv_transfer_config is None
            and current_platform.opaque_attention_op()
            and rope_factor == 1
            and (mm_config is None or not mm_config.enable_mm_embeds)
            and rope_parameters.get("rope_type", "default") == "default"
            and not rope_parameters.get("use_fope")
        )
        self._rope_parameters = rope_parameters
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=rope_parameters,
            mrope_positions_factor=rope_factor,
            cache=_QSA_ROPE_CACHE if self._can_trim_rope_cache else None,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and text_only
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_dtype
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if (
            self.kv_cache_dtype in ("auto", "float16", "bfloat16")
            and self.kv_cache_torch_dtype != model_config.dtype
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA cache storage must match the model dtype"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSABackend
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        # The fused prepare writes 16-bit, platform-fp8 or INT8 K/V; an Octave cache
        # is packed by do_kv_cache_update instead.
        self.use_fused_qsa_prepare = (
            self.attn_output_gate
            and self.indexer.use_fused_pre_indexer
            and self.head_dim & (self.head_dim - 1) == 0
            and self.kv_cache_dtype != "int4_per_token_head"
            and self.kv_cache_dtype not in _OCTAVE_CACHE_DTYPES
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        if topk_indices_buffer is None:
            topk_indices_buffer = torch.empty(
                max_tokens, self.indexer.output_width, dtype=torch.int32
            )
        if topk_indices_buffer.dtype != torch.int32 or topk_indices_buffer.shape != (
            max_tokens,
            self.indexer.output_width,
        ):
            raise ValueError(
                "QSA top-k storage must match its token and index capacity"
            )
        self.register_buffer(
            "topk_indices_buffer",
            topk_indices_buffer,
            persistent=False,
        )

        self.index_group: HiSparseMLAIndexGroup | None = None
        self.hisparse_cache = None
        self._cache_only_prefill: bool = False
        if vllm_config.attention_config.hisparse_config is not None:
            if self.impl.octave_fmt is not None:
                raise NotImplementedError(
                    "HiSparse requires self-contained QSA KV rows."
                )
            raw_spec = self.get_kv_cache_config(vllm_config).spec
            assert isinstance(raw_spec, AttentionSpec)
            spec = Qwen4ExpQSABackend.customize_spec(raw_spec)
            group, _ = SparseMLAIndexGroupBuilder(
                topk_indices_buffer, get_sparse_mla_index_group_max_rows(vllm_config)
            ).register_layer(
                True,
                vllm_config,
                row_width=spec.state_content_size_bytes
                * spec.num_heads
                // spec.dtype.itemsize,
                kv_cache_dtype=self.kv_cache_dtype,
            )
            assert isinstance(group, HiSparseMLAIndexGroup)
            self.index_group = group
            self.hisparse_cache = group.cache(0)
            self.attn_backend = ROCmQSAHiSparseBackend

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    @torch.inference_mode()
    def trim_rope_cache(
        self,
        max_position: int,
        trimmed: dict[RotaryEmbedding, RotaryEmbedding],
    ) -> None:
        # Unfused paths can lift the angle table into the already-compiled model.
        if not self._can_trim_rope_cache or not self.use_fused_qsa_prepare:
            return
        full_rope = self.rotary_emb
        cache = full_rope.cos_sin_cache
        if max_position >= cache.size(0):
            return
        rotary_emb = trimmed.get(full_rope)
        if rotary_emb is None:
            # A HIP copy spanning freshly mapped expandable segments can leave
            # part of the angle table unwritten. Keep this shared table in one
            # ordinary allocation before capturing the decode graphs.
            with (
                non_expandable_allocations() if on_gfx906() else nullcontext(),
                cache.device,
            ):
                rotary_emb = get_rope(
                    head_size=self.head_dim,
                    max_position=max_position,
                    rope_parameters=self._rope_parameters,
                    dtype=cache.dtype,
                    mrope_positions_factor=1,
                    cache={},
                )
            rotary_emb.cos_sin_cache.copy_(cache[:max_position])
            cache_bf16 = full_rope.cos_sin_cache_bf16
            if cache_bf16 is not None and rotary_emb.cos_sin_cache_bf16 is not None:
                rotary_emb.cos_sin_cache_bf16.copy_(cache_bf16[:max_position])
            trimmed[full_rope] = rotary_emb
        self.rotary_emb = self.indexer.rotary_emb = rotary_emb

    def process_weights_after_loading(
        self, act_dtype: torch.dtype | None = None
    ) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        self.impl._kv_view_cache = None

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=self.indexer.output_width,
            is_index_group_leader=True,
        )
        return FullAttentionManager.layer_config(spec)

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        qkv: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> None:
        # query/key/value are None when the fused prepare runs inside the
        # indexer launch, which then writes the gate into ``gate``.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            if gate is not None:
                gate.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if (
            os.getenv("VLLM_QWEN4EXP_NATIVE_QSA_DECODE", "1") == "1"
            and self.index_group is None
            and self.use_fused_qsa_prepare
            and num_tokens == hidden_states.shape[0] == output.shape[0]
            and num_tokens <= 4
            # Several query rows only share the recorded chain for decode;
            # a short prefill keeps the generic path.
            and (num_tokens == 1 or indexer_metadata.num_prefills == 0)
            and qkv is not None
            and gate is not None
            and qkv.dtype == hidden_states.dtype == torch.float16
            and self.kv_cache.dtype in (torch.float16, torch.int8)
            and self.indexer.indexer_dtype == torch.float16
            and self.impl.octave_fmt is None
            and not self.indexer.skip_topk
            and not torch.cuda.is_current_stream_capturing()
        ):
            from .ops.qsa_decode import run_qsa_decode

            if on_gfx906():
                run_qsa_decode(
                    self,
                    hidden_states,
                    positions,
                    qkv,
                    output,
                    gate,
                    main_metadata,
                    indexer_metadata,
                    metadata[self.indexer.compressed_key_cache.prefix],
                )
                return
        main_kv_cache = self.kv_cache
        slot_mapping = main_metadata.slot_mapping
        visual_kv = None
        if self.index_group is not None:
            self.index_group.prepare_for_batch(0, main_metadata)
            resident, slot_mapping, _ = self.index_group.cache(0).write_target(
                num_tokens, slot_mapping.shape[0]
            )
            main_kv_cache = self.impl.kv_view(resident)
        elif (
            main_metadata.is_mm_prefill
            and not self._cache_only_prefill
            and self.kv_cache_dtype == "int8_per_token_head"
            and self.use_fused_qsa_prepare
            and qkv is not None
            and self.impl.draft_rows is None
            and indexer_metadata.num_prefills == 1
            and indexer_metadata.num_decodes == 0
            and indexer_metadata.max_seq_len == num_tokens
            and on_gfx906()
        ):
            # A complete visual prompt has no cached history. Keep this layer's
            # K/V in activation precision until attention consumes them. Bucket
            # the page size to avoid compiling a kernel for each image grid.
            visual_kv = qkv.new_empty(
                1, self.num_kv_heads, next_power_of_2(num_tokens), 2 * self.head_dim
            )
            main_kv_cache = visual_kv
            slot_mapping = indexer_metadata.logical_positions
        selected, main_outputs = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=slot_mapping,
            main_kv_cache=main_kv_cache,
            gate_out=gate,
            draft_rows=(
                self.impl.draft_rows
                if isinstance(main_metadata, Qwen4ExpQSAHiSparseMetadata)
                and main_metadata.num_decode_tokens == 0
                and main_metadata.num_reqs == 1
                and indexer_metadata.num_prefills
                else None
            ),
        )
        if self.index_group is not None:
            self.index_group.set_logical_topk_ready(0)
        if selected.shape != (
            num_tokens,
            self.indexer.output_width,
        ):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        impl = self.impl
        if main_outputs is None:
            assert key is not None and value is not None
            # Shadow rows use the same logical positions as the selected KV
            # indices. Multimodal RoPE coordinates can differ from them.
            impl.do_kv_cache_update(
                self,
                key,
                value,
                main_kv_cache,
                slot_mapping,
                positions=indexer_metadata.logical_positions,
            )
        else:
            query, _ = main_outputs
            # The gate is applied to every row outside this op; padded rows
            # must stay finite so they keep the zero output forward gives.
            assert gate is not None
            gate[num_tokens:].zero_()
        if visual_kv is not None:
            from .ops.qsa import qsa_sparse_paged_attention

            key, value = visual_kv.transpose(1, 2).split(self.head_dim, dim=-1)
            impl.do_kv_cache_update(
                self,
                key[0],
                value[0],
                self.kv_cache,
                main_metadata.slot_mapping[:num_tokens],
            )
            assert query is not None
            output[num_tokens:].zero_()
            qsa_sparse_paged_attention(
                query,
                key,
                value,
                selected,
                main_metadata.block_table.new_zeros(1, 1),
                indexer_metadata.token_to_req[:num_tokens],
                output[:num_tokens],
                query_positions=indexer_metadata.logical_positions[:num_tokens],
            )
            return
        if self.hisparse_cache is not None:
            self.hisparse_cache.finish_kv_update()
        if self._cache_only_prefill:
            raise _CacheOnlyPrefillComplete()
        assert query is not None
        query_positions = None
        if indexer_metadata.num_prefills and not self.indexer.skip_topk and on_gfx906():
            compressed_metadata = cast(
                QSAIndexerMetadata,
                metadata[self.indexer.compressed_key_cache.prefix],
            )
            query_positions = compressed_metadata.logical_positions[:num_tokens]
        impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
            query_positions=query_positions,
        )

    def _project_output(
        self,
        output: torch.Tensor,
        gate: torch.Tensor | None,
    ) -> torch.Tensor:
        if gate is not None:
            if self._fuse_gguf_output_projection and not torch.compiler.is_compiling():
                projected = try_gguf_sigmoid_gated_out_proj_mmvq(
                    output, gate, self.o_proj, allow_tp_reduce=True
                )
                if projected is not None:
                    return projected
            output = output * torch.sigmoid(gate)
        projected, _ = self.o_proj(output)
        return projected

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        fused_gate: bool = False,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        encoded_layer_name = _encode_layer_name(self.layer_name)
        if self.use_fused_qsa_prepare:
            # Norm/RoPE/gate and the K/V cache write happen inside the op.
            attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
            gate = torch.empty_like(attn_output)
            if current_platform.opaque_attention_op() and not (
                self._direct_eager_attention
                and not torch.compiler.is_compiling()
                and type(qkv) is torch.Tensor
                and qkv.is_cuda
                and qkv.is_inference()
            ):
                torch.ops.vllm.qwen4_exp_qsa_prepare_with_output(
                    hidden_states,
                    positions,
                    qkv,
                    attn_output,
                    gate,
                    encoded_layer_name,
                )
            else:
                qwen4_exp_qsa_prepare_with_output(
                    hidden_states,
                    positions,
                    qkv,
                    attn_output,
                    gate,
                    encoded_layer_name,
                )
            flat_output = attn_output.view(num_tokens, -1)
            if fused_gate:
                # Keep sigmoid and multiply in FP32 until the projection,
                # as in the compiled pointwise kernel.
                gated = hc_gate_mix(flat_output, gate.view(num_tokens, -1), 1)
                return self.o_proj(gated)[0]
            return self._project_output(flat_output, gate.view(num_tokens, -1))

        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        else:
            qwen4_exp_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        flat_output = attn_output.view(num_tokens, -1)
        return self._project_output(flat_output, gate)


def qwen4_exp_qsa_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the complete QSA state/update/attend transaction."""
    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    layer._run_qsa(
        hidden_states,
        positions,
        query,
        key,
        value,
        output,
    )


direct_register_custom_op(
    op_name="qwen4_exp_qsa_with_output",
    op_func=qwen4_exp_qsa_with_output,
    mutates_args=["output"],
)


def qwen4_exp_qsa_prepare_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    qkv: torch.Tensor,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the QSA transaction with the main QK-norm/RoPE/gate fused in."""
    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    layer._run_qsa(
        hidden_states,
        positions,
        None,
        None,
        None,
        output,
        qkv=qkv,
        gate=gate,
    )


direct_register_custom_op(
    op_name="qwen4_exp_qsa_prepare_with_output",
    op_func=qwen4_exp_qsa_prepare_with_output,
    mutates_args=["output", "gate"],
)


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
    "qwen4_exp_qsa_prepare_with_output",
    "qwen4_exp_qsa_with_output",
]
