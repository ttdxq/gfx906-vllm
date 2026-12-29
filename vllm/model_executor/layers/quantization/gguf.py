# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Optional

import gguf
import torch
import torch.nn as nn
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    LinearMethodBase,
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.gguf_moe_staging import (
    MIN_STAGING_TOKENS,
    GGUFMoEStaging,
    get_gguf_moe_staging,
    use_gfx906_gguf_expert_cache,
)
from vllm.model_executor.layers.utils import use_gfx906_prefill_gemv
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.utils import copy_weight_, set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

logger = init_logger(__name__)


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


ENABLE_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN = _env_flag(
    "VLLM_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN", True
)
ENABLE_GGUF_RMS_GATED_OUT_PROJ_MMVQ = _env_flag(
    "VLLM_GGUF_RMS_GATED_OUT_PROJ_MMVQ", True
)
ENABLE_GGUF_SIGMOID_GATED_OUT_PROJ_MMVQ = _env_flag(
    "VLLM_GGUF_SIGMOID_GATED_OUT_PROJ_MMVQ", True
)
ENABLE_GGUF_Q8_0_FAST_MMVQ = _env_flag("VLLM_GGUF_Q8_0_FAST_MMVQ", False)
ENABLE_GGUF_SHARED_ACTIVATION = os.getenv("VLLM_GGUF_SHARED_ACTIVATION", "0") == "1"
ENABLE_GGUF_Q8_1_BUFFER_CACHE = _env_flag("VLLM_GGUF_Q8_1_BUFFER_CACHE", True)
ENABLE_GGUF_SINGLE_MMVQ_Q8_CACHE = _env_flag("VLLM_GGUF_SINGLE_MMVQ_Q8_CACHE", False)
ENABLE_GGUF_GROUPED_MMVQ_OUTPUT_CACHE = _env_flag(
    "VLLM_GGUF_GROUPED_MMVQ_OUTPUT_CACHE", False
)
ENABLE_GGUF_FUSED_MMVQ_OUTPUT_CACHE = _env_flag(
    "VLLM_GGUF_FUSED_MMVQ_OUTPUT_CACHE", True
)
ENABLE_GGUF_COALESCE_SAME_TYPE_SHARDS = _env_flag(
    "VLLM_GGUF_COALESCE_SAME_TYPE_SHARDS", False
)
# Keep the legacy zero-padded concat parameter for mixed-width merged GGUF
# layers (set VLLM_GGUF_MERGED_PADDED=1 to restore the old memory layout).
ENABLE_GGUF_MERGED_PADDED_COMPAT = _env_flag("VLLM_GGUF_MERGED_PADDED", False)
ENABLE_GGUF_SHARDED_MMVQ_Q8_CACHE = _env_flag("VLLM_GGUF_SHARDED_MMVQ_Q8_CACHE", True)
ENABLE_GGUF_GROUPED_SAME_TYPE_MMVQ = _env_flag("VLLM_GGUF_GROUPED_SAME_TYPE_MMVQ", True)
ENABLE_GGUF_IQ_MOE_MMQ = _env_flag("VLLM_GGUF_IQ_MOE_MMQ", True)
ENABLE_GGUF_QKV3_MMVQ = _env_flag("VLLM_GGUF_QKV3_MMVQ", False)
ENABLE_GGUF_MOE_HOST_FUSED_ACT_W2 = _env_flag("VLLM_GGUF_MOE_HOST_FUSED_ACT_W2", True)
ENABLE_GGUF_GFX906_SMALL_BATCH_MMVQ = _env_flag(
    "VLLM_GGUF_GFX906_SMALL_BATCH_MMVQ", True
)
ENABLE_GGUF_LINEAR_PROFILE = _env_flag("VLLM_GGUF_LINEAR_PROFILE", False)
ENABLE_GGUF_FORCE_DEQUANT_MATMUL = _env_flag("VLLM_GGUF_FORCE_DEQUANT_MATMUL", False)
# The repack doubles iq4_xs weight bytes (x2.09 VRAM) and its q8_0 decode
# speed only reaches ~300-360 GB/s of effective (original-byte) bandwidth on
# gfx906, below the native iq4_xs paths (~440-600 GB/s). Off by default; set
# VLLM_GGUF_REPACK_IQ4_XS_TO_Q8_0=1 to restore the repacked layout.
ENABLE_GGUF_REPACK_IQ4_XS_TO_Q8_0 = _env_flag("VLLM_GGUF_REPACK_IQ4_XS_TO_Q8_0", False)

_GGUF_Q8_1_BUFFER_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_GGUF_TENSOR_BUFFER_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_GGUF_MOE_PROFILE_COUNTS: dict[str, int] = {}
_GGUF_MOE_TIMING_COUNTS: dict[str, int] = {}
_GGUF_LINEAR_PROFILE_COUNTS: dict[tuple[Any, ...], int] = {}


@lru_cache(maxsize=1)
def _gguf_gfx906_small_batch_mmvq_enabled() -> bool:
    if not ENABLE_GGUF_GFX906_SMALL_BATCH_MMVQ:
        return False
    if not current_platform.is_rocm():
        return False
    try:
        from vllm.platforms.rocm import on_gfx906

        return on_gfx906()
    except Exception:
        return False


@lru_cache(maxsize=1)
def _gguf_gfx906_mmvq_max_batch() -> int:
    return max(2, _env_int("VLLM_GGUF_GFX906_MMVQ_MAX_BATCH", 8))


@lru_cache(maxsize=1)
def _gguf_gfx906_q4_mmvq_max_batch() -> int:
    return max(2, _env_int("VLLM_GGUF_GFX906_Q4_MMVQ_MAX_BATCH", 16))


@lru_cache(maxsize=1)
def _gguf_gfx906_q6_mmvq_max_batch() -> int:
    return max(2, _env_int("VLLM_GGUF_GFX906_Q6_MMVQ_MAX_BATCH", 16))


@lru_cache(maxsize=1)
def _gguf_planar_k_enabled() -> bool:
    # family switch for the plane-repacked K-quants (q4_K/q5_K/q6_K);
    # VLLM_GGUF_Q6_K_PLANAR is kept as a legacy alias. On by default on
    # gfx906: the wide-load q6_K MMVQ kernel on the planar layout raises the
    # q6_K decode GEMV family from ~410-500 to ~500-670 GB/s and end-to-end
    # decode by 5-7% on Q6_K models, and the per-tensor pack plus the
    # post-layer empty_cache measurably enlarge the KV budget (61,352 vs
    # 38,345 tokens on a 27B Q6_K model at the same utilization). Opt out
    # via VLLM_GGUF_KQUANT_PLANAR=0 (or VLLM_GGUF_Q6_K_PLANAR=0).
    legacy = os.getenv("VLLM_GGUF_Q6_K_PLANAR")
    if legacy is not None:
        if not _env_flag("VLLM_GGUF_Q6_K_PLANAR", True):
            return False
    elif not _env_flag("VLLM_GGUF_KQUANT_PLANAR", True):
        return False
    if ENABLE_GGUF_FORCE_DEQUANT_MATMUL:
        return False
    if not current_platform.is_rocm():
        return False
    try:
        from vllm.platforms.rocm import on_gfx906

        return on_gfx906()
    except Exception:
        return False


# quant types eligible for the planar repack, mapped to their bytes per
# 256-weight superblock. When the repack is enabled (VLLM_GGUF_KQUANT_PLANAR=1
# by default on gfx906), q4_K/q5_K/q6_K are packed and served by the
# wide-load planar kernels (~460-560 GB/s vs 410-500 for the block-layout
# paths on decode shapes). q5_K used to stay out of the default set because
# its old planar kernel lost ~19% on the 5376x4096-class shapes; the wide
# kernel no longer has that weakness. Override with VLLM_GGUF_KQUANT_PLANAR_TYPES
# (comma-separated WeightType values).
_GGUF_PLANAR_K_TYPE_SIZES = {
    int(WeightType.Q4_K): 144,
    int(WeightType.Q5_K): 176,
    int(WeightType.Q6_K): 210,
}


@lru_cache(maxsize=1)
def _gguf_planar_k_types() -> frozenset:
    default = frozenset(
        {
            int(WeightType.Q4_K),
            int(WeightType.Q5_K),
            int(WeightType.Q6_K),
        }
    )
    raw = os.getenv("VLLM_GGUF_KQUANT_PLANAR_TYPES")
    if not raw:
        return default
    chosen = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            t = int(part)
        except ValueError:
            continue
        if t in _GGUF_PLANAR_K_TYPE_SIZES:
            chosen.add(t)
    return frozenset(chosen) if chosen else default


def _qkv3_mmvq_planar_safe(qweight_types: list[int]) -> bool:
    # the fused qkv3 MMVQ kernel only understands the original block layout,
    # so it must not receive shards whose quant type is planar-packed
    if not _gguf_planar_k_enabled():
        return True
    packed = _gguf_planar_k_types()
    return qweight_types[0] not in packed and qweight_types[2] not in packed


@lru_cache(maxsize=1)
def _gguf_repack_iq4_xs_to_q8_0_enabled() -> bool:
    if not ENABLE_GGUF_REPACK_IQ4_XS_TO_Q8_0:
        return False
    if not current_platform.is_rocm():
        return False
    try:
        from vllm.platforms.rocm import on_gfx906

        return on_gfx906()
    except Exception:
        return False


@lru_cache(maxsize=1)
def _gguf_moe_mmq_min_tokens() -> int:
    # Sparse decode routes leave most grouped MMQ tiles empty.
    default = 9 if _gguf_gfx906_small_batch_mmvq_enabled() else 5
    return max(1, _env_int("VLLM_GGUF_MOE_MMQ_MIN_TOKENS", default))


@lru_cache(maxsize=1)
def _gguf_iq_moe_mmq_min_tokens() -> int:
    default = 256
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        if on_gfx906():
            default = 192
    return max(1, _env_int("VLLM_GGUF_IQ_MOE_MMQ_MIN_TOKENS", default))


@lru_cache(maxsize=1)
def _gguf_moe_runtime_config() -> tuple[bool, bool, int, bool, int]:
    use_weighted_sum = _env_flag("VLLM_GGUF_MOE_WEIGHTED_SUM", True)
    use_fused_act_quant = _env_flag("VLLM_GGUF_MOE_FUSED_ACT_QUANT", True)
    try:
        fused_act_quant_max_tokens = int(
            os.getenv("VLLM_GGUF_MOE_FUSED_ACT_QUANT_MAX_TOKENS", "4")
        )
    except ValueError:
        fused_act_quant_max_tokens = 4
    use_fused_w2_weighted_sum = _env_flag("VLLM_GGUF_MOE_FUSED_W2_WEIGHTED_SUM", True)
    try:
        fused_w2_weighted_sum_max_topk = int(
            os.getenv("VLLM_GGUF_MOE_FUSED_W2_WEIGHTED_SUM_MAX_TOPK", "8")
        )
    except ValueError:
        fused_w2_weighted_sum_max_topk = 8
    return (
        use_weighted_sum,
        use_fused_act_quant,
        fused_act_quant_max_tokens,
        use_fused_w2_weighted_sum,
        fused_w2_weighted_sum_max_topk,
    )


@lru_cache(maxsize=1)
def _gguf_moe_ops_available() -> tuple[bool, bool, bool]:
    return (
        hasattr(torch.ops._C, "ggml_silu_and_mul_quantize_row_q8_1")
        and hasattr(torch.ops._C, "ggml_moe_q8_vec"),
        hasattr(torch.ops._C, "ggml_moe_q8_vec_weighted_sum"),
        hasattr(torch.ops._C, "ggml_moe_a8_vec_silu_q8_weighted_sum_out"),
    )


@lru_cache(maxsize=1)
def _gguf_moe_profile_enabled() -> bool:
    return _env_flag("VLLM_GGUF_MOE_PROFILE", False)


def _gguf_moe_profile_hit(
    path: str,
    x: torch.Tensor,
    top_k: int,
    qweight_type: int,
    qweight_type2: int,
) -> None:
    if not _gguf_moe_profile_enabled():
        return
    count = _GGUF_MOE_PROFILE_COUNTS.get(path, 0) + 1
    _GGUF_MOE_PROFILE_COUNTS[path] = count
    if count <= 8 or count in {16, 32, 64, 128, 256, 512, 1024}:
        logger.warning(
            "GGUF_MOE_PROFILE path=%s count=%d tokens=%d hidden=%d top_k=%d "
            "w1_type=%s w2_type=%s dtype=%s",
            path,
            count,
            x.shape[0],
            x.shape[1],
            top_k,
            qweight_type,
            qweight_type2,
            x.dtype,
        )


@lru_cache(maxsize=1)
def _gguf_moe_timing_enabled() -> bool:
    return _env_flag("VLLM_GGUF_MOE_TIMING", False)


@lru_cache(maxsize=1)
def _gguf_linear_profile_enabled() -> bool:
    return ENABLE_GGUF_LINEAR_PROFILE


def _gguf_quant_name(qweight_type: int) -> str:
    try:
        return WeightType(qweight_type).name
    except ValueError:
        return str(qweight_type)


def _gguf_linear_profile_hit(
    path: str,
    x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
    *,
    grouped_same_type: bool | None = None,
) -> None:
    if not _gguf_linear_profile_enabled():
        return
    try:
        max_tokens = int(os.getenv("VLLM_GGUF_LINEAR_PROFILE_MAX_TOKENS", "4"))
    except ValueError:
        max_tokens = 4
    if x.shape[0] > max_tokens:
        return

    rows = tuple(int(qweight.shape[0]) for qweight in qweights)
    types = tuple(_gguf_quant_name(int(qweight_type)) for qweight_type in qweight_types)
    key = (
        path,
        types,
        rows,
        int(x.shape[0]),
        int(x.shape[1]),
        str(x.dtype),
        grouped_same_type,
    )
    count = _GGUF_LINEAR_PROFILE_COUNTS.get(key, 0) + 1
    _GGUF_LINEAR_PROFILE_COUNTS[key] = count
    try:
        limit = int(os.getenv("VLLM_GGUF_LINEAR_PROFILE_LIMIT", "24"))
    except ValueError:
        limit = 24
    if count <= limit or count in {32, 64, 128, 256, 512, 1024, 2048}:
        logger.warning(
            "GGUF_LINEAR_PROFILE path=%s count=%d tokens=%d hidden=%d "
            "types=%s rows=%s same_type=%s dtype=%s",
            path,
            count,
            x.shape[0],
            x.shape[1],
            ",".join(types),
            ",".join(str(row) for row in rows),
            grouped_same_type,
            x.dtype,
        )


class _GGUFMoeTimer:
    def __init__(
        self,
        path: str,
        x: torch.Tensor,
        top_k: int,
        qweight_type: int,
        qweight_type2: int,
    ) -> None:
        self.path = path
        self.x = x
        self.top_k = top_k
        self.qweight_type = qweight_type
        self.qweight_type2 = qweight_type2
        self.events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.enabled = self._should_enable(x)

    @staticmethod
    def _should_enable(x: torch.Tensor) -> bool:
        if not _gguf_moe_timing_enabled() or not x.is_cuda:
            return False
        try:
            if torch._dynamo.is_compiling():
                return False
        except AttributeError:
            pass
        try:
            if torch.cuda.is_current_stream_capturing():
                return False
        except RuntimeError:
            return False
        return True

    def record(self, name: str, fn: Callable[[], Any]) -> Any:
        if not self.enabled:
            return fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        self.events.append((name, start, end))
        return result

    def report(self) -> None:
        if not self.enabled or not self.events:
            return
        torch.accelerator.synchronize(self.x.device)
        count = _GGUF_MOE_TIMING_COUNTS.get(self.path, 0) + 1
        _GGUF_MOE_TIMING_COUNTS[self.path] = count
        try:
            limit = int(os.getenv("VLLM_GGUF_MOE_TIMING_LIMIT", "16"))
        except ValueError:
            limit = 16
        if count > limit and count not in {32, 64, 128, 256, 512, 1024}:
            return
        timings = [(name, start.elapsed_time(end)) for name, start, end in self.events]
        total = sum(value for _, value in timings)
        timing_text = " ".join(f"{name}={value:.4f}ms" for name, value in timings)
        logger.warning(
            "GGUF_MOE_TIMING path=%s count=%d tokens=%d hidden=%d top_k=%d "
            "w1_type=%s w2_type=%s total=%.4fms %s",
            self.path,
            count,
            self.x.shape[0],
            self.x.shape[1],
            self.top_k,
            self.qweight_type,
            self.qweight_type2,
            total,
            timing_text,
        )


def _gguf_q8_1_packed_cols(cols: int) -> int:
    return ((cols + 511) // 512 * 512) // 32 * 9


class _GGUFMoEWorkspace:
    """One prefill scratch allocation per execution slot, shared across layers."""

    def __init__(self, device: torch.device):
        self.device = device
        self.buffer: torch.Tensor | None = None
        self.done: torch.cuda.Event | None = None
        self.lock = Lock()

    @contextmanager
    def lease(
        self, x: torch.Tensor, rows: int, top_k: int, allow_growth: bool
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor] | None]:
        tokens, cols = x.shape
        output_bytes = tokens * top_k * rows * x.element_size()
        quant_offset = (output_bytes + 255) // 256 * 256
        quant_cols = _gguf_q8_1_packed_cols(cols)
        size = quant_offset + tokens * quant_cols * 4
        with self.lock:
            if self.buffer is None or self.buffer.numel() < size:
                if not allow_growth:
                    yield None
                    return
                self.buffer = torch.empty(size, dtype=torch.uint8, device=self.device)
            stream = torch.cuda.current_stream(self.device)
            if self.done is not None:
                stream.wait_event(self.done)
            self.buffer.record_stream(stream)
            output = self.buffer[:output_bytes].view(x.dtype).view(tokens * top_k, rows)
            quant_x = (
                self.buffer[quant_offset:size]
                .view(torch.int32)
                .view(tokens, quant_cols)
            )
            try:
                yield output, quant_x
            finally:
                if self.done is None:
                    self.done = torch.cuda.Event()
                self.done.record(stream)


@contextmanager
def _gguf_moe_prefill_workspace(
    x: torch.Tensor, w1: torch.Tensor, top_k: int, qweight_type: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor] | None]:
    if (
        x.shape[0] <= 4
        or not ENABLE_GGUF_Q8_1_BUFFER_CACHE
        or not x.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        yield None
        return
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        yield None
        return
    manager = current_workspace_manager()
    # Register during warmup even when W1 uses MMQ; runtime tails may use MMVQ.
    try:
        workspace = manager.get_persistent_resource(
            _GGUFMoEWorkspace, lambda: _GGUFMoEWorkspace(x.device)
        )
    except AssertionError:
        if not manager.is_locked():
            raise
        yield None
        return
    if _gguf_moe_use_mmq(qweight_type, x.shape[0]):
        yield None
        return
    with workspace.lease(x, w1.shape[1], top_k, not manager.is_locked()) as buffers:
        yield buffers


def _get_gguf_q8_1_buffer(
    owner: Any,
    cache_name: Any,
    rows: int,
    cols: int,
    device: torch.device,
) -> torch.Tensor | None:
    if not ENABLE_GGUF_Q8_1_BUFFER_CACHE:
        return None
    shape = (rows, _gguf_q8_1_packed_cols(cols))
    if owner is None:
        key = (cache_name, device.type, device.index, *shape)
        cached = _GGUF_Q8_1_BUFFER_CACHE.get(key)
        if cached is None or cached.device != device:
            cached = torch.empty(shape, dtype=torch.int32, device=device)
            _GGUF_Q8_1_BUFFER_CACHE[key] = cached
        return cached

    cached = getattr(owner, cache_name, None)
    if (
        cached is None
        or cached.shape != shape
        or cached.device != device
        or cached.dtype != torch.int32
    ):
        cached = torch.empty(shape, dtype=torch.int32, device=device)
        setattr(owner, cache_name, cached)
    return cached


def _get_gguf_tensor_buffer(
    cache_name: Any,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if not ENABLE_GGUF_Q8_1_BUFFER_CACHE:
        return None
    key = (cache_name, device.type, device.index, dtype, *shape)
    cached = _GGUF_TENSOR_BUFFER_CACHE.get(key)
    if cached is None or cached.device != device or cached.dtype != dtype:
        cached = torch.empty(shape, dtype=dtype, device=device)
        _GGUF_TENSOR_BUFFER_CACHE[key] = cached
    return cached


def _quantize_row_q8_1_cached(
    x: torch.Tensor,
    owner: Any,
    cache_name: Any,
) -> torch.Tensor:
    if hasattr(torch.ops._C, "ggml_quantize_row_q8_1_out"):
        quant_x = _get_gguf_q8_1_buffer(
            owner, cache_name, x.shape[0], x.shape[1], x.device
        )
        if quant_x is not None:
            ops.ggml_quantize_row_q8_1_out(x, quant_x)
            return quant_x
    return ops.ggml_quantize_row_q8_1(x)


def _silu_and_mul_quantize_row_q8_1_cached(
    x: torch.Tensor,
    owner: Any,
    cache_name: Any,
) -> torch.Tensor:
    if hasattr(torch.ops._C, "ggml_silu_and_mul_quantize_row_q8_1_out"):
        quant_x = _get_gguf_q8_1_buffer(
            owner, cache_name, x.shape[0], x.shape[1] // 2, x.device
        )
        if quant_x is not None:
            ops.ggml_silu_and_mul_quantize_row_q8_1_out(x, quant_x)
            return quant_x
    return ops.ggml_silu_and_mul_quantize_row_q8_1(x)


def _sigmoid_and_mul_quantize_row_q8_1_cached(
    x: torch.Tensor,
    gate: torch.Tensor,
    owner: Any,
    cache_name: Any,
) -> torch.Tensor:
    if hasattr(torch.ops._C, "ggml_sigmoid_and_mul_quantize_row_q8_1_out"):
        quant_x = _get_gguf_q8_1_buffer(
            owner, cache_name, x.shape[0], x.shape[1], x.device
        )
        if quant_x is not None:
            ops.ggml_sigmoid_and_mul_quantize_row_q8_1_out(x, gate, quant_x)
            return quant_x
    return ops.ggml_sigmoid_and_mul_quantize_row_q8_1(x, gate)


def _rms_norm_gated_quantize_row_q8_1_cached(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    epsilon: float,
    norm_before_gate: bool,
    owner: Any,
    cache_name: Any,
) -> torch.Tensor:
    if hasattr(torch.ops._C, "ggml_rms_norm_gated_quantize_row_q8_1_out"):
        quant_x = _get_gguf_q8_1_buffer(
            owner, cache_name, x.shape[0], x.shape[1] * x.shape[2], x.device
        )
        if quant_x is not None:
            ops.ggml_rms_norm_gated_quantize_row_q8_1_out(
                x, weight, gate, quant_x, epsilon, norm_before_gate
            )
            return quant_x
    return ops.ggml_rms_norm_gated_quantize_row_q8_1(
        x, weight, gate, epsilon, norm_before_gate
    )


def _gguf_moe_q8_vec_weighted_sum_cached(
    quant_out: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    top_k: int,
    qweight_type2: int,
    row: int,
    num_tokens: int,
    col: int,
    dtype: torch.dtype,
    cache_owner: torch.Tensor | None = None,
) -> torch.Tensor:
    if hasattr(torch.ops._C, "ggml_moe_q8_vec_weighted_sum_out"):
        owner_ptr = w2.data_ptr() if cache_owner is None else cache_owner.data_ptr()
        output = _get_gguf_tensor_buffer(
            ("_gguf_moe_w2_weighted_sum", owner_ptr, row, num_tokens),
            (num_tokens, row),
            dtype,
            w2.device,
        )
        if output is not None:
            ops.ggml_moe_q8_vec_weighted_sum_out(
                quant_out,
                w2,
                topk_ids,
                topk_weights,
                output,
                top_k,
                qweight_type2,
                row,
                num_tokens,
                col,
            )
            return output
    return ops.ggml_moe_q8_vec_weighted_sum(
        quant_out,
        w2,
        topk_ids,
        topk_weights,
        top_k,
        qweight_type2,
        row,
        num_tokens,
        col,
        dtype,
    )


def _gguf_moe_a8_vec_cached(
    x: torch.Tensor,
    w1: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    qweight_type: int,
    row: int,
    num_tokens: int,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if hasattr(torch.ops._C, "ggml_moe_a8_vec_out"):
        if workspace is not None:
            output, quant_x = workspace
        elif num_tokens > 4 and not torch.cuda.is_current_stream_capturing():
            # Unwarmed shapes use temporary storage rather than retaining a
            # buffer for every layer and tail size. Decode/capture keep theirs.
            return ops.ggml_moe_a8_vec(
                x, w1, topk_ids, top_k, qweight_type, row, num_tokens
            )
        else:
            output = _get_gguf_tensor_buffer(
                ("_gguf_moe_w1_out", w1.data_ptr(), row, num_tokens, top_k),
                (num_tokens * top_k, row),
                x.dtype,
                x.device,
            )
            quant_x = _get_gguf_q8_1_buffer(
                None,
                ("_gguf_moe_w1_quant_x", w1.data_ptr(), num_tokens, x.shape[1]),
                num_tokens,
                x.shape[1],
                x.device,
            )
        if output is not None and quant_x is not None:
            ops.ggml_moe_a8_vec_out(
                x,
                w1,
                topk_ids,
                output,
                quant_x,
                top_k,
                qweight_type,
                row,
                num_tokens,
            )
            return output
    return ops.ggml_moe_a8_vec(x, w1, topk_ids, top_k, qweight_type, row, num_tokens)


def _gguf_moe_decode_fused_cached(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    top_k: int,
    qweight_type: int,
    qweight_type2: int,
    w1_row: int,
    w2_row: int,
    num_tokens: int,
) -> torch.Tensor | None:
    if not hasattr(torch.ops._C, "ggml_moe_a8_vec_silu_q8_weighted_sum_out"):
        return None
    # w1_output, quant_x, and quant_w1_output are strictly transient scratch
    # consumed within this single synchronous C++ op; share across layers to
    # avoid allocating 40 copies per captured graph size.
    w1_output = _get_gguf_tensor_buffer(
        ("_gguf_moe_host_fused_w1_out", w1_row, num_tokens, top_k),
        (num_tokens * top_k, w1_row),
        x.dtype,
        x.device,
    )
    quant_x = _get_gguf_q8_1_buffer(
        None,
        ("_gguf_moe_host_fused_quant_x", num_tokens, x.shape[1]),
        num_tokens,
        x.shape[1],
        x.device,
    )
    quant_w1_output = _get_gguf_q8_1_buffer(
        None,
        (
            "_gguf_moe_host_fused_quant_w1_out",
            num_tokens,
            top_k,
            w1_row,
        ),
        num_tokens * top_k,
        w1_row // 2,
        x.device,
    )
    output = _get_gguf_tensor_buffer(
        ("_gguf_moe_host_fused_output", w2.data_ptr(), w2_row, num_tokens),
        (num_tokens, w2_row),
        x.dtype,
        x.device,
    )
    if (
        w1_output is None
        or quant_x is None
        or quant_w1_output is None
        or output is None
    ):
        return None
    ops.ggml_moe_a8_vec_silu_q8_weighted_sum_out(
        x,
        w1,
        w2,
        topk_ids,
        topk_weights,
        w1_output,
        quant_x,
        quant_w1_output,
        output,
        top_k,
        qweight_type,
        qweight_type2,
        w1_row,
        w2_row,
        num_tokens,
    )
    return output


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, unquantized_modules: list[str] | None = None) -> None:
        super().__init__()
        self.unquantized_modules = unquantized_modules or []
        self.shared_expert_blocks: dict[int, int] = {}

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_name(self) -> QuantizationMethods:
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # no extra configs.

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GGUFConfig":
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional["QuantizeMethodBase"]:
        if isinstance(layer, LinearBase):
            if is_layer_skipped_gguf(
                prefix, self.unquantized_modules, self.packed_modules_mapping
            ):
                return UnquantizedLinearMethod()
            return GGUFLinearMethod(self)
        elif isinstance(layer, VocabParallelEmbedding):
            if is_layer_skipped_gguf(
                prefix, self.unquantized_modules, self.packed_modules_mapping
            ):
                return UnquantizedEmbeddingMethod()
            return GGUFEmbeddingMethod(self)
        elif isinstance(layer, RoutedExperts):
            return GGUFMoEMethod(self, layer.moe_config)
        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        """Interface for models to update module names referenced in
        quantization configs in order to reflect the vllm model structure

        :param hf_to_vllm_mapper: maps from hf model structure (the assumed
            structure of the qconfig) to vllm model structure
        """
        if self.unquantized_modules is not None:
            self.unquantized_modules = hf_to_vllm_mapper.apply_list(
                self.unquantized_modules
            )


def is_layer_skipped_gguf(
    prefix: str,
    unquantized_modules: list[str],
    fused_mapping: Mapping[str, list[str]] = MappingProxyType({}),
):
    # Fused layers like gate_up_proj or qkv_proj will not be fused
    # in the safetensors checkpoint. So, we convert the name
    # from the fused version to unfused + check to make sure that
    # each shard of the fused layer has the same scheme.
    proj_name = prefix.split(".")[-1]
    if proj_name in fused_mapping:
        shard_prefixes = [
            prefix.replace(proj_name, shard_proj_name)
            for shard_proj_name in fused_mapping[proj_name]
        ]

        is_skipped = None
        for shard_prefix in shard_prefixes:
            is_shard_skipped = any(
                shard_prefix in module_name for module_name in unquantized_modules
            )

            if is_skipped is None:
                is_skipped = is_shard_skipped
            elif is_shard_skipped != is_skipped:
                raise ValueError(
                    f"Detected some but not all shards of {prefix} "
                    "are quantized. All shards of fused layers "
                    "to have the same precision."
                )
    else:
        is_skipped = any(module_name in prefix for module_name in unquantized_modules)

    assert is_skipped is not None
    return is_skipped


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
# I-Matrix types with a native MMQ kernel. On gfx906 these kernels beat the
# dequant+GEMM fallback only on k-heavy shapes (k > n), so their routing is
# shape-gated in _fused_mul_mat_gguf.
IQ_MMQ_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_NL,
}
# Q2_0 (GGML type 42) has dequantization and MoE kernels. Dense linear layers
# fall back to dequantization because their MMVQ and MMQ kernels lack type 42.
_Q2_0 = getattr(WeightType, "Q2_0", None)
Q2_0_QUANT_TYPES = {_Q2_0} if _Q2_0 is not None else set()
DEQUANT_TYPES = (
    STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES | Q2_0_QUANT_TYPES
)
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MOE_MMVQ_QUANT_TYPES = MMVQ_QUANT_TYPES | Q2_0_QUANT_TYPES
# Q8_1 is an activation format here; native weight kernels do not support it.
MMQ_QUANT_TYPES = (
    STANDARD_QUANT_TYPES | KQUANT_TYPES | {WeightType.IQ4_XS} | IQ_MMQ_QUANT_TYPES
)
# These formats share the normalized IQ tile loaders with dense MMQ.
IQ_MOE_MMQ_QUANT_TYPES = {
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
MOE_MMQ_QUANT_TYPES = (
    STANDARD_QUANT_TYPES | KQUANT_TYPES | IQ_MOE_MMQ_QUANT_TYPES | Q2_0_QUANT_TYPES
)


def _gguf_moe_use_mmq(qweight_type: int, num_tokens: int) -> bool:
    if qweight_type not in MOE_MMQ_QUANT_TYPES:
        return False
    min_tokens = _gguf_moe_mmq_min_tokens()
    if (
        min_tokens == 9
        and os.getenv("VLLM_GGUF_MOE_MMQ_MIN_TOKENS") is None
        and _gguf_gfx906_small_batch_mmvq_enabled()
        and qweight_type in (WeightType.Q4_K, WeightType.Q5_K, WeightType.Q6_K)
    ):
        min_tokens = 13
    if num_tokens < min_tokens:
        return False
    return qweight_type not in IQ_MOE_MMQ_QUANT_TYPES or (
        ENABLE_GGUF_IQ_MOE_MMQ and num_tokens >= _gguf_iq_moe_mmq_min_tokens()
    )


def _gguf_moe_prefill_token_tile(
    x: torch.Tensor, quant_type: int, routed_tokens: int, experts: int, rows: int
) -> int:
    """Choose a grouped tile without synchronizing routing counts to the host."""
    if (
        x.dtype != torch.float16
        or quant_type not in MOE_MMQ_QUANT_TYPES
        or x.shape[1] < 256
        or rows < 256
        or not current_platform.is_rocm()
        or not _env_flag("VLLM_GGUF_MOE_WIDE_MMQ", True)
    ):
        return 0
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906() or routed_tokens < 16 * experts:
        return 0
    # Q4_K gains from wider tiles only with full 128-row output groups.
    if quant_type == WeightType.Q8_0 or (quant_type == WeightType.Q4_K and rows % 128):
        return 0
    # The shared Q8 value/scale load makes the 32-token IQ4_NL tile
    # faster on short projections even with fewer routes per expert.
    if (
        quant_type == WeightType.IQ4_NL
        and x.shape[1] <= 512
        and routed_tokens >= 32 * experts
    ):
        return 32
    if quant_type == WeightType.Q4_K and routed_tokens < 24 * experts:
        return 0
    if quant_type in (2, 3, 10, 20, 23) and routed_tokens < 48 * experts:
        return 0
    # Amortize unpacking across 64 routes when padding is a small fraction
    # of the batch. Both projections can reuse the same route alignment.
    if routed_tokens >= max(32768, 192 * experts) and (
        (quant_type in (12, 13) and x.shape[1] == 2048 and rows in (512, 1024))
        or (quant_type in (13, 14) and x.shape[1] == 512 and rows in (1024, 2048))
        or (quant_type in (13, 14) and x.shape[1] == 256 and rows == 2048)
    ):
        return 64
    # Q4/Q5 reuse packed blocks efficiently across 64 tokens. IQ/K loaders
    # expand blocks in LDS and favor 32 tokens under uneven expert routing.
    if quant_type in (2, 3, 6, 7):
        return 64
    return 32


def _gguf_dense_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Offset the pitch of GDN output projections by a cache line. With
    # 4 KiB rows on TP2 both operands benefit from the offset.
    if (
        x.ndim == 2
        and (
            (weight.shape == (2048, 4096) and 4096 <= x.shape[0] <= 8192)
            or (weight.shape == (2048, 2048) and 4032 <= x.shape[0] <= 16384)
        )
        and x.dtype == weight.dtype == torch.float16
        and x.is_cuda
        and x.is_contiguous()
        and weight.is_contiguous()
        and current_platform.is_rocm()
    ):
        from vllm.platforms.rocm import on_gfx906

        if on_gfx906():
            from vllm.model_executor.layers.utils import cache_aliasing_pad_elems

            pad = cache_aliasing_pad_elems(x.shape[1], x.element_size())
            padded = x.new_empty((x.shape[0], x.shape[1] + pad))
            x = padded[:, : x.shape[1]].copy_(x)
            if weight.shape[1] == 2048:
                weight = torch.nn.functional.pad(weight, (0, pad))[:, :2048]
    return x @ weight.T


def _iq_mmq_beats_dequant(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> bool:
    """Shape gate for the i-quant MMQ kernels.

    gfx906 measurements at 256/2048-token batches: the dp4a MMQ kernels beat
    the dequant+fp16-GEMM fallback on k-heavy tensors (k > n, e.g. down-proj
    [5120, 17408]) at every batch size, but lose on tall tensors where the
    matrix-core GEMM dominates (even at batch 256). iq4_nl additionally
    needs k % 256 == 0 because its loader treats eight 32-weight blocks as
    one 256-weight unit. iq1_m's per-word float dot loses on both
    orientations, so it stays on the fallback until it is restructured.
    """
    if qweight_type == WeightType.IQ1_M:
        return False
    if qweight_type == WeightType.IQ4_NL and x.shape[1] % 256 != 0:
        return False
    return x.shape[1] > qweight.shape[0]


def _gguf_q8_gfx906_mmvq_max_batch(rows: int, cols: int) -> int:
    # A 64-token MMQ tile underfills gfx906 when decode batches have 9-48
    # verification rows. Keep narrow-K or tall-N shapes on MMQ once tiled
    # 4-row MMVQ launches exceed MMQ's fixed tile cost.
    if cols >= 4096 and rows <= 2048:
        return 48
    if cols == 2048:
        if rows <= 512:
            return 64
        if rows <= 2048:
            return 48
        if rows <= 4096:
            return 24
        if rows <= 8192:
            return 18
        return 12
    return 8


def _use_gfx906_prefill_mmvq(x: torch.Tensor, weight: torch.Tensor) -> bool:
    # A 64-token MMQ tile underfills the GPU for short, narrow projections.
    rows = weight.shape[0]
    cols = x.shape[1]
    return (
        8 < x.shape[0] <= _gguf_q8_gfx906_mmvq_max_batch(rows, cols)
        # GDN alpha and beta each have 16 rows after tensor parallel sharding.
        and (rows >= 32 or (rows == 16 and cols == 2048))
        and cols in (2048, 4096)
        and x.dtype == torch.float16
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and _gguf_gfx906_small_batch_mmvq_enabled()
        and _gguf_gfx906_mmvq_max_batch() == 8
        and not envs.VLLM_BATCH_INVARIANT
    )


def _fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    mmvq_safe = _mmvq_safe_batch(qweight, qweight_type)
    # HACK: when doing chunked prefill we don't generate output tokens
    # so input to logits generator is empty which causes invalid parameter
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    # there is no need to call any kernel for fp16/bf16
    if qweight_type in UNQUANTIZED_TYPES:
        # Qwen4Exp's planar GDN layout uses signed bytes to distinguish it
        # from raw GGUF bytes. Only the weights are compressed. Prefill and
        # unaligned inputs use the original FP16 projection after unpacking.
        if qweight_type == WeightType.F16 and qweight.dtype == torch.int8:
            if torch.compiler.is_compiling():
                return fused_mul_mat_gguf(x, qweight, qweight_type)
            if (
                envs.VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV
                and x.ndim == 2
                and x.shape[0] <= 36
                and x.is_contiguous()
                and x.data_ptr() % 16 == 0
            ):
                return torch.ops._rocm_C.gfx906_gemv(x, qweight)
            qweight = torch.ops._rocm_C.gfx906_gdn_q8_unpack(qweight)
        if (
            envs.VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV
            and current_platform.is_rocm()
            and x.ndim == 2
            and x.shape[0] <= 36
            and qweight.ndim == 2
            and 1024 <= qweight.shape[0] <= 8192
            and 512 <= qweight.shape[1] <= 8192
            and qweight.shape[1] % 8 == 0
            and x.shape[1] == qweight.shape[1]
            and x.dtype == qweight.dtype == torch.float16
            and x.device == qweight.device
            and x.stride(1) == qweight.stride(1) == 1
            and hasattr(torch.ops.vllm, "qwen4_exp_gemv_gfx906")
        ):
            from vllm.platforms.rocm import on_gfx906

            if on_gfx906() and (
                x.shape[0] <= 8
                or (
                    not envs.VLLM_BATCH_INVARIANT
                    and use_gfx906_prefill_gemv(
                        x.shape[0], qweight.shape[0], qweight.shape[1]
                    )
                )
            ):
                if (
                    not torch.compiler.is_compiling()
                    and type(x) is torch.Tensor
                    and x.is_inference()
                ):
                    from vllm.models.qwen4_exp.amd.low_latency_gemm import _hc_gemv

                    return _hc_gemv(x, qweight)
                return torch.ops.vllm.qwen4_exp_gemv_gfx906(x, qweight)
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit("single_unquantized", x, [qweight], [qweight_type])
        return _gguf_dense_mm(x, qweight)
    if ENABLE_GGUF_FORCE_DEQUANT_MATMUL:
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit(
                "single_forced_dequant", x, [qweight], [qweight_type]
            )
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
        weight = ops.ggml_dequantize(qweight, qweight_type, *shape, x.dtype)
        return x @ weight.T
    # enable MMVQ in contiguous batching with batch_size=1
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit("single_mmvq", x, [qweight], [qweight_type])
        if (
            ENABLE_GGUF_Q8_0_FAST_MMVQ
            and qweight_type == WeightType.Q8_0
            and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_0_fast")
        ):
            quant_x = ops.ggml_quantize_row_q8_1(x)
            y = ops.ggml_mul_mat_vec_q8_0_fast(
                qweight, quant_x, qweight.shape[0], x.shape[1], x.dtype
            )
        else:
            y = ops.ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    elif qweight_type == WeightType.Q8_0 and _use_gfx906_prefill_mmvq(x, qweight):
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit("prefill_mmvq", x, [qweight], [qweight_type])
        y = ops.ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    # Use MMQ Kernel if it's available (standard + k-quants); the shape-gated
    # i-quant kernels fall back to dequantize on shapes where the fp16 GEMM
    # path is faster
    elif qweight_type in MMQ_QUANT_TYPES and (
        qweight_type not in IQ_MMQ_QUANT_TYPES
        or _iq_mmq_beats_dequant(x, qweight, qweight_type)
    ):
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit("single_mmq", x, [qweight], [qweight_type])
        y = ops.ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # If there is no available MMQ kernel (or the shape gate sent an i-quant
    # here), fallback to dequantize
    elif qweight_type in DEQUANT_TYPES:
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit("single_dequant", x, [qweight], [qweight_type])
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
        weight = ops.ggml_dequantize(qweight, qweight_type, *shape, x.dtype)
        y = x @ weight.T
    else:
        # Raise an error if the quantization type is not supported.
        # Might be useful if llama.cpp adds a new quantization type.
        # Wrap to GGMLQuantizationType IntEnum to make sure it's a valid type.
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


def _gguf_mmvq_from_q8_activation(
    qweight: torch.Tensor,
    quant_x: torch.Tensor,
    qweight_type: int,
    row: int,
    col: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if (
        ENABLE_GGUF_Q8_0_FAST_MMVQ
        and qweight_type == WeightType.Q8_0
        and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_0_fast")
    ):
        return ops.ggml_mul_mat_vec_q8_0_fast(qweight, quant_x, row, col, dtype)
    return ops.ggml_mul_mat_vec_q8(qweight, quant_x, qweight_type, row, col, dtype)


def _gguf_mmvq_from_q8_activation_cached_out(
    qweight: torch.Tensor,
    quant_x: torch.Tensor,
    qweight_type: int,
    row: int,
    col: int,
    dtype: torch.dtype,
    cache_name: Any,
) -> torch.Tensor:
    if (
        ENABLE_GGUF_FUSED_MMVQ_OUTPUT_CACHE
        and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_out")
        and not (
            ENABLE_GGUF_Q8_0_FAST_MMVQ
            and qweight_type == WeightType.Q8_0
            and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_0_fast")
        )
    ):
        output = _get_gguf_tensor_buffer(
            (cache_name, "mmvq_output", qweight.data_ptr(), quant_x.shape[0], row),
            (quant_x.shape[0], row),
            dtype,
            qweight.device,
        )
        if output is not None:
            ops.ggml_mul_mat_vec_q8_out(
                qweight, quant_x, output, qweight_type, row, col
            )
            return output
    return _gguf_mmvq_from_q8_activation(
        qweight, quant_x, qweight_type, row, col, dtype
    )


def _fused_mul_mat_gguf_cached_mmvq(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    owner: Any,
    cache_name: Any,
) -> torch.Tensor:
    if not torch.compiler.is_compiling():
        descriptor = getattr(owner, "_gguf_eager_mmvq", None)
        if (
            descriptor is not None
            and qweight is descriptor[0]
            and qweight_type == descriptor[1]
            and not ENABLE_GGUF_SINGLE_MMVQ_Q8_CACHE
            and not ENABLE_GGUF_FORCE_DEQUANT_MATMUL
            and not ENABLE_GGUF_Q8_0_FAST_MMVQ
            and not ENABLE_GGUF_LINEAR_PROFILE
            and 0 < x.shape[0] <= descriptor[2]
        ):
            return ops.ggml_mul_mat_vec_a8(qweight, x, qweight_type, descriptor[3])
    if (
        not ENABLE_GGUF_SINGLE_MMVQ_Q8_CACHE
        or qweight_type not in MMVQ_QUANT_TYPES
        or qweight_type in UNQUANTIZED_TYPES
        or ENABLE_GGUF_FORCE_DEQUANT_MATMUL
        or x.shape[0] == 0
        or x.shape[0] > _mmvq_safe_batch(qweight, qweight_type)
    ):
        # Keep runtime dispatch opaque while compiling, but avoid a Python
        # dispatcher round trip when the caller is already running eagerly.
        if not torch.compiler.is_compiling():
            return _fused_mul_mat_gguf(x, qweight, qweight_type)
        return fused_mul_mat_gguf(x, qweight, qweight_type)

    if ENABLE_GGUF_LINEAR_PROFILE:
        _gguf_linear_profile_hit("single_mmvq_q8_cache", x, [qweight], [qweight_type])
    quant_x = _quantize_row_q8_1_cached(x, owner, cache_name)
    if hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_out"):
        output = _get_gguf_tensor_buffer(
            (cache_name, "output", qweight.data_ptr(), x.shape[0], qweight.shape[0]),
            (x.shape[0], qweight.shape[0]),
            x.dtype,
            qweight.device,
        )
        if output is not None:
            ops.ggml_mul_mat_vec_q8_out(
                qweight, quant_x, output, qweight_type, qweight.shape[0], x.shape[1]
            )
            return output
    return _gguf_mmvq_from_q8_activation(
        qweight, quant_x, qweight_type, qweight.shape[0], x.shape[1], x.dtype
    )


def _fused_mul_mat_gguf_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
) -> torch.Tensor:
    return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)


try:
    direct_register_custom_op(
        op_name="_fused_mul_mat_gguf",
        op_func=_fused_mul_mat_gguf,
        fake_impl=_fused_mul_mat_gguf_fake,
    )
    fused_mul_mat_gguf = torch.ops.vllm._fused_mul_mat_gguf

except AttributeError as error:
    raise error


def _mmvq_safe_batch(qweight: torch.Tensor, qweight_type: int) -> int:
    # The native dispatcher tiles planar inputs into groups of four and
    # preserves the packed layout for the second tile.
    planar_cap = (
        _gguf_planar_k_enabled() and int(qweight_type) in _gguf_planar_k_types()
    )
    if qweight_type in IMATRIX_QUANT_TYPES:
        cap = 8 if qweight.shape[0] > 5120 else 16
    elif (
        planar_cap or qweight_type == WeightType.Q8_0
    ) and _gguf_gfx906_small_batch_mmvq_enabled():
        # TP shrinks the local projection, but up to eight rows still benefit
        # from MMVQ on gfx906 even below the large-output threshold.
        if planar_cap:
            return min(8, _gguf_gfx906_mmvq_max_batch())
        cap = _gguf_gfx906_mmvq_max_batch()
    elif qweight.shape[0] > 5120:
        if qweight_type in MMQ_QUANT_TYPES and _gguf_gfx906_small_batch_mmvq_enabled():
            if qweight_type in {WeightType.Q4_0, WeightType.Q4_1, WeightType.Q4_K}:
                cap = _gguf_gfx906_q4_mmvq_max_batch()
            elif qweight_type == WeightType.Q6_K:
                cap = _gguf_gfx906_q6_mmvq_max_batch()
            else:
                cap = _gguf_gfx906_mmvq_max_batch()
        else:
            cap = 2
    else:
        cap = 6
    return 4 if planar_cap and cap > 4 else cap


def _can_share_mmvq_activation(
    x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
) -> bool:
    if x.shape[0] == 0:
        return False
    for qweight, qweight_type in zip(qweights, qweight_types):
        if qweight_type not in MMVQ_QUANT_TYPES:
            return False
        if x.shape[0] > _mmvq_safe_batch(qweight, qweight_type):
            return False
    return True


def _shared_mmvq_max_batch(
    qweights: list[torch.Tensor],
    qweight_types: list[int],
) -> int:
    max_batch = torch.iinfo(torch.int32).max
    for qweight, qweight_type in zip(qweights, qweight_types):
        if qweight_type not in MMVQ_QUANT_TYPES:
            return 0
        max_batch = min(max_batch, _mmvq_safe_batch(qweight, qweight_type))
    return max_batch


def _get_full_mmvq_shard_weight(
    layer: torch.nn.Module,
    qweight_types: list[int],
) -> tuple[torch.Tensor, int] | None:
    qweight = layer.qweight
    shard_id = getattr(qweight, "shard_id", [])
    shard_offset_map = getattr(qweight, "shard_offset_map", None)
    if not shard_id or not shard_offset_map:
        return None
    if len(set(qweight_types)) != 1:
        return None

    qweight_type = qweight_types[0]
    if qweight_type not in MMVQ_QUANT_TYPES:
        return None

    expected_start = 0
    packed_width = qweight.shape[1]
    for idx in _ordered_gguf_shard_ids(shard_id):
        start, end, offset = shard_offset_map[idx]
        if start != expected_start or offset != packed_width:
            return None
        expected_start = end

    if expected_start != qweight.shape[0]:
        return None
    return qweight, qweight_type


def _collect_gguf_linear_shards(
    layer: torch.nn.Module,
) -> tuple[list[torch.Tensor], list[int]] | None:
    cached = getattr(layer, "_gguf_collected_shards", None)
    if cached is not None:
        return cached

    if not hasattr(layer, "qweight") or not hasattr(layer, "qweight_type"):
        return None
    if getattr(layer, "use_dense_gguf_fallback", False):
        return None
    if not _has_loaded_gguf_weight(layer):
        return None

    shard_id = getattr(layer.qweight, "shard_id", [])
    if shard_id:
        if all(isinstance(idx, int) for idx in shard_id):
            shard_id = sorted(shard_id)
        elif {"q", "k", "v"}.issubset(set(shard_id)):
            shard_id = ["q", "k", "v"]
        qweight = layer.qweight
        qweights = []
        qweight_types = []
        for idx in shard_id:
            qweight_type = layer.qweight_type.shard_weight_type[idx]
            shard = getattr(layer, "_gguf_shard_cache", {}).get(idx)
            if shard is None:
                if hasattr(layer.qweight, "shard_offset_map"):
                    start, end, offset = layer.qweight.shard_offset_map[idx]
                    shard = qweight[start:end, :offset]
                    if not shard.is_contiguous():
                        shard = shard.contiguous()
                else:
                    shard = qweight.data_container[
                        qweight.shard_id_map[idx]
                    ].contiguous()
            qweights.append(shard)
            qweight_types.append(qweight_type)
        return qweights, qweight_types

    return [layer.qweight], [layer.qweight_type.weight_type]


def _coalesce_adjacent_same_type_mmvq_shards(
    qweights: list[torch.Tensor],
    qweight_types: list[int],
) -> tuple[list[torch.Tensor], list[int]] | None:
    if not ENABLE_GGUF_COALESCE_SAME_TYPE_SHARDS or len(qweights) <= 1:
        return None
    if len(set(qweight_types)) <= 1:
        return None

    merged_qweights: list[torch.Tensor] = []
    merged_qweight_types: list[int] = []
    changed = False
    i = 0
    while i < len(qweights):
        qweight_type = qweight_types[i]
        group = [qweights[i]]
        j = i + 1
        while (
            j < len(qweights)
            and qweight_types[j] == qweight_type
            and qweight_type in MMVQ_QUANT_TYPES
            and qweights[j].shape[1] == group[0].shape[1]
            and qweights[j].dtype == group[0].dtype
            and qweights[j].device == group[0].device
        ):
            group.append(qweights[j])
            j += 1

        if len(group) > 1:
            merged_qweights.append(torch.cat(group, dim=0).contiguous())
            merged_qweight_types.append(qweight_type)
            changed = True
        else:
            merged_qweights.append(qweights[i])
            merged_qweight_types.append(qweight_type)
        i = j

    if not changed:
        return None
    return merged_qweights, merged_qweight_types


def _fused_mul_mat_gguf_sharded_mmvq(
    x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
) -> torch.Tensor:
    if ENABLE_GGUF_SHARED_ACTIVATION and (
        ENABLE_GGUF_FORCE_DEQUANT_MATMUL
        or ENABLE_GGUF_Q8_0_FAST_MMVQ
        or not _can_share_mmvq_activation(x, qweights, qweight_types)
    ):
        return torch.cat(
            [
                _fused_mul_mat_gguf(x, weight, weight_type)
                for weight, weight_type in zip(qweights, qweight_types)
            ],
            dim=1,
        )
    return ops.ggml_mul_mat_vec_a8_sharded(qweights, x, qweight_types)


def _fused_mul_mat_gguf_sharded_mmvq_q8(
    quant_x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
    col: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return ops.ggml_mul_mat_vec_q8_sharded(qweights, quant_x, qweight_types, col, dtype)


def _fused_mul_mat_gguf_sharded_cached_mmvq(
    x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
    owner: Any,
    cache_name: Any,
) -> torch.Tensor:
    if (
        not ENABLE_GGUF_SHARDED_MMVQ_Q8_CACHE
        or x.shape[0] == 0
        or ENABLE_GGUF_FORCE_DEQUANT_MATMUL
    ):
        return fused_mul_mat_gguf_sharded_mmvq(x, qweights, qweight_types)

    quant_x = _quantize_row_q8_1_cached(x, owner, cache_name)
    if (
        ENABLE_GGUF_QKV3_MMVQ
        and len(qweights) == 3
        and qweight_types[0] == qweight_types[1]
        and qweight_types[0] in {WeightType.Q4_K, WeightType.Q5_K}
        and qweight_types[2] == WeightType.Q6_K
        and _qkv3_mmvq_planar_safe(qweight_types)
        and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_qkv3")
    ):
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit("sharded_qkv3_mmvq", x, qweights, qweight_types)
        return ops.ggml_mul_mat_vec_q8_qkv3(
            qweights[0],
            qweights[1],
            qweights[2],
            quant_x,
            qweight_types[0],
            x.shape[1],
            x.dtype,
        )
    return _fused_mul_mat_gguf_sharded_mmvq_q8(
        quant_x, qweights, qweight_types, x.shape[1], x.dtype
    )


def _can_group_same_type_mmvq(
    qweights: list[torch.Tensor],
    qweight_types: list[int],
) -> bool:
    if not ENABLE_GGUF_GROUPED_SAME_TYPE_MMVQ:
        return False
    return (
        len(qweights) <= 8
        and len(set(qweight_types)) == 1
        and qweight_types[0] in MMVQ_QUANT_TYPES
    )


def _fused_mul_mat_gguf_grouped_same_type_mmvq_q8(
    quant_x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_type: int,
    col: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return ops.ggml_mul_mat_vec_q8_grouped_same_type(
        qweights, quant_x, qweight_type, col, dtype
    )


def _get_grouped_mmvq_output_buffer(
    cache_name: str,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
    tokens: int,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if not ENABLE_GGUF_GROUPED_MMVQ_OUTPUT_CACHE:
        return None
    total_rows = sum(qweight.shape[0] for qweight in qweights)
    key = (
        cache_name,
        tuple(qweight.data_ptr() for qweight in qweights),
        tuple(int(qweight_type) for qweight_type in qweight_types),
        tokens,
        total_rows,
    )
    return _get_gguf_tensor_buffer(
        key,
        (tokens, total_rows),
        dtype,
        qweights[0].device,
    )


def _fused_mul_mat_gguf_sharded_mmvq_fake(
    x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
) -> torch.Tensor:
    return torch.empty(
        x.shape[0],
        sum(qweight.shape[0] for qweight in qweights),
        dtype=x.dtype,
        device=x.device,
    )


try:
    direct_register_custom_op(
        op_name="_fused_mul_mat_gguf_sharded_mmvq",
        op_func=_fused_mul_mat_gguf_sharded_mmvq,
        fake_impl=_fused_mul_mat_gguf_sharded_mmvq_fake,
    )
    fused_mul_mat_gguf_sharded_mmvq = torch.ops.vllm._fused_mul_mat_gguf_sharded_mmvq

except AttributeError as error:
    raise error


def _fused_mul_mat_gguf_sharded_mmvq_q8_fake(
    quant_x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_types: list[int],
    col: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.empty(
        quant_x.shape[0],
        sum(qweight.shape[0] for qweight in qweights),
        dtype=dtype,
        device=qweights[0].device,
    )


try:
    direct_register_custom_op(
        op_name="_fused_mul_mat_gguf_sharded_mmvq_q8",
        op_func=_fused_mul_mat_gguf_sharded_mmvq_q8,
        fake_impl=_fused_mul_mat_gguf_sharded_mmvq_q8_fake,
    )
    fused_mul_mat_gguf_sharded_mmvq_q8 = (
        torch.ops.vllm._fused_mul_mat_gguf_sharded_mmvq_q8
    )

except AttributeError as error:
    raise error


def _fused_mul_mat_gguf_grouped_same_type_mmvq_q8_fake(
    quant_x: torch.Tensor,
    qweights: list[torch.Tensor],
    qweight_type: int,
    col: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.empty(
        quant_x.shape[0],
        sum(qweight.shape[0] for qweight in qweights),
        dtype=dtype,
        device=qweights[0].device,
    )


try:
    direct_register_custom_op(
        op_name="_fused_mul_mat_gguf_grouped_same_type_mmvq_q8",
        op_func=_fused_mul_mat_gguf_grouped_same_type_mmvq_q8,
        fake_impl=_fused_mul_mat_gguf_grouped_same_type_mmvq_q8_fake,
    )
    fused_mul_mat_gguf_grouped_same_type_mmvq_q8 = (
        torch.ops.vllm._fused_mul_mat_gguf_grouped_same_type_mmvq_q8
    )

except AttributeError as error:
    raise error


def _gguf_q8_qkv(
    x: torch.Tensor, weight: torch.Tensor, sizes: list[int]
) -> torch.Tensor:
    # Decode uses one MMVQ. Keep the original per-shard dispatch on prefill:
    # narrow K/V can use MMVQ while Q uses MMQ, with different rounding.
    qtype = int(WeightType.Q8_0)
    if 1 <= x.shape[0] <= min(4, _gguf_gfx906_mmvq_max_batch()):
        return _fused_mul_mat_gguf(x, weight, qtype)
    return torch.cat(
        [_fused_mul_mat_gguf(x, w, qtype) for w in weight.split(sizes)], dim=1
    )


def _gguf_q8_qkv_fake(
    x: torch.Tensor, weight: torch.Tensor, sizes: list[int]
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="_gguf_q8_qkv",
    op_func=_gguf_q8_qkv,
    fake_impl=_gguf_q8_qkv_fake,
)


def _gguf_gdn_projections(
    x: torch.Tensor, weights: list[torch.Tensor]
) -> list[torch.Tensor]:
    # Keep the row-count decision inside the op. Prefill and verification
    # share a compiled graph, but only verification fits in one wave tile.
    if (
        1 <= x.shape[0] <= min(4, _gguf_gfx906_mmvq_max_batch())
        and x.is_contiguous()
        and all(w.storage_offset() % 2 == 0 for w in weights)
    ):
        return torch.ops._C.ggml_mul_mat_vec_a8_q8_0_group(weights, x)
    return [_fused_mul_mat_gguf(x, w, int(WeightType.Q8_0)) for w in weights]


def _gguf_gdn_projections_fake(
    x: torch.Tensor, weights: list[torch.Tensor]
) -> list[torch.Tensor]:
    return [x.new_empty((x.shape[0], w.shape[0])) for w in weights]


direct_register_custom_op(
    op_name="_gguf_gdn_projections",
    op_func=_gguf_gdn_projections,
    fake_impl=_gguf_gdn_projections_fake,
)


def try_gguf_gdn_projections(
    x: torch.Tensor, layers: list[torch.nn.Module]
) -> list[torch.Tensor] | None:
    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import on_gfx906

    if (
        len(layers) != 4
        or x.ndim != 2
        or x.dtype != torch.float16
        or not x.is_cuda
        or not on_gfx906()
        or not ENABLE_GGUF_GFX906_SMALL_BATCH_MMVQ
        or not ENABLE_GGUF_GROUPED_SAME_TYPE_MMVQ
        or ENABLE_GGUF_FORCE_DEQUANT_MATMUL
        or ENABLE_GGUF_SINGLE_MMVQ_Q8_CACHE
        or ENABLE_GGUF_Q8_0_FAST_MMVQ
        or ENABLE_GGUF_SHARED_ACTIVATION
        or ENABLE_GGUF_LINEAR_PROFILE
        or _env_int("VLLM_GGUF_Q8_0_ROW_TILE", 4) != 4
        or _env_int("VLLM_GGUF_Q8_0_ROW_TILE_MIN_ROWS", 2048) != 2048
        or not hasattr(torch.ops._C, "ggml_mul_mat_vec_a8_q8_0_group")
    ):
        return None

    block_size, type_size = gguf.GGML_QUANT_SIZES[WeightType.Q8_0]
    weights = []
    for layer in layers:
        # Only bypass plain, local linears with a fully packed single type.
        # Wrappers (e.g. LoRA), bias and TP gathers need their own forward.
        if (
            type(layer) not in (ColumnParallelLinear, MergedColumnParallelLinear)
            or type(layer.quant_method) is not GGUFLinearMethod
            or layer.bias is not None
            or layer.gather_output
            or getattr(layer, "use_dense_gguf_fallback", False)
        ):
            return None
        desc = getattr(layer, "_gguf_eager_mmvq", None)
        if desc is None or desc[1] != WeightType.Q8_0:
            return None
        weight = desc[0]
        if (
            weight is not layer.qweight
            or weight.device != x.device
            or weight.dtype != torch.uint8
            or not weight.is_contiguous()
            or weight.shape[0] % 4
            or weight.shape[0] == 0
            or weight.shape[1] * block_size != x.shape[1] * type_size
        ):
            return None
        weights.append(weight)
    return torch.ops.vllm._gguf_gdn_projections(x, weights)


def _get_grouped_gguf_mmvq_plan(
    layers: list[torch.nn.Module],
) -> tuple[list[torch.Tensor], list[int], list[int], int, bool] | None:
    if not layers:
        return None

    layer_ids = tuple(id(layer) for layer in layers)
    cached = getattr(layers[0], "_gguf_grouped_mmvq_plan", None)
    if cached is not None and cached[0] == layer_ids:
        return cached[1]

    qweights = []
    qweight_types = []
    split_sizes = []
    for layer in layers:
        if getattr(layer, "bias", None) is not None:
            return None
        if getattr(layer, "gather_output", False) and getattr(layer, "tp_size", 1) > 1:
            return None

        collected = _collect_gguf_linear_shards(layer)
        if collected is None:
            return None

        layer_qweights, layer_qweight_types = collected
        layer_mmvq_max_batch = _shared_mmvq_max_batch(
            layer_qweights, layer_qweight_types
        )
        if layer_mmvq_max_batch <= 0:
            return None

        full_mmvq = _get_full_mmvq_shard_weight(layer, layer_qweight_types)
        if full_mmvq is not None:
            qweight, qweight_type = full_mmvq
            qweights.append(qweight)
            qweight_types.append(qweight_type)
            split_sizes.append(qweight.shape[0])
        else:
            qweights.extend(layer_qweights)
            qweight_types.extend(layer_qweight_types)
            split_sizes.append(sum(qweight.shape[0] for qweight in layer_qweights))

    mmvq_max_batch = _shared_mmvq_max_batch(qweights, qweight_types)
    if mmvq_max_batch <= 0:
        return None

    use_same_type_kernel = _can_group_same_type_mmvq(qweights, qweight_types)
    plan = (
        qweights,
        qweight_types,
        split_sizes,
        mmvq_max_batch,
        use_same_type_kernel,
    )
    layers[0]._gguf_grouped_mmvq_plan = (layer_ids, plan)
    return plan


def try_grouped_gguf_linear_mmvq(
    x: torch.Tensor,
    layers: list[torch.nn.Module],
) -> list[torch.Tensor] | None:
    if not ENABLE_GGUF_SHARED_ACTIVATION and x.shape[0] == 0:
        return None

    plan = _get_grouped_gguf_mmvq_plan(layers)
    if plan is None:
        return None

    (
        qweights,
        qweight_types,
        split_sizes,
        mmvq_max_batch,
        use_same_type_kernel,
    ) = plan
    if ENABLE_GGUF_SHARED_ACTIVATION:
        out = fused_mul_mat_gguf_sharded_mmvq(x, qweights, qweight_types)
        return list(out.split(split_sizes, dim=1))
    if x.shape[0] > mmvq_max_batch:
        return None

    quant_x = _quantize_row_q8_1_cached(x, layers[0], "_gguf_grouped_mmvq_quant_x")
    out = _get_grouped_mmvq_output_buffer(
        "_gguf_grouped_mmvq_output",
        qweights,
        qweight_types,
        x.shape[0],
        x.dtype,
    )
    if use_same_type_kernel:
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit(
                "grouped_mmvq",
                x,
                qweights,
                qweight_types,
                grouped_same_type=True,
            )
        if out is not None and hasattr(
            torch.ops._C, "ggml_mul_mat_vec_q8_grouped_same_type_out"
        ):
            ops.ggml_mul_mat_vec_q8_grouped_same_type_out(
                qweights, quant_x, out, qweight_types[0], x.shape[1]
            )
        else:
            out = fused_mul_mat_gguf_grouped_same_type_mmvq_q8(
                quant_x, qweights, qweight_types[0], x.shape[1], x.dtype
            )
    else:
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit(
                "grouped_sharded_mmvq",
                x,
                qweights,
                qweight_types,
                grouped_same_type=False,
            )
        if out is not None and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_sharded_out"):
            ops.ggml_mul_mat_vec_q8_sharded_out(
                qweights, quant_x, out, qweight_types, x.shape[1]
            )
        else:
            out = fused_mul_mat_gguf_sharded_mmvq_q8(
                quant_x, qweights, qweight_types, x.shape[1], x.dtype
            )
    return list(torch.split(out, split_sizes, dim=-1))


def try_gguf_silu_and_mul_down_mmvq(
    gate_up: torch.Tensor,
    down_layer: torch.nn.Module,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not ENABLE_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN or ENABLE_GGUF_FORCE_DEQUANT_MATMUL:
        return None
    if gate_up.dim() != 2 or gate_up.shape[1] % 2 != 0:
        return None
    if gate_up.shape[0] == 0:
        return None
    if not gate_up.is_cuda:
        return None
    if not (
        hasattr(torch.ops._C, "ggml_silu_and_mul_quantize_row_q8_1")
        and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8")
    ):
        return None
    if getattr(down_layer, "use_dense_gguf_fallback", False):
        return None
    if getattr(down_layer, "input_is_parallel", True) is not True:
        return None
    if (
        getattr(down_layer, "reduce_results", False)
        and getattr(down_layer, "tp_size", 1) > 1
    ):
        return None
    if getattr(down_layer, "return_bias", True) is not True:
        return None
    if not hasattr(down_layer, "qweight") or not hasattr(down_layer, "qweight_type"):
        return None
    qweight = down_layer.qweight
    qweight_type_param = down_layer.qweight_type
    if qweight is None or qweight_type_param is None:
        return None
    if not _has_loaded_gguf_weight(down_layer):
        return None
    col = gate_up.shape[1] // 2

    if getattr(qweight, "shard_id", []):
        collected = _collect_gguf_linear_shards(down_layer)
        if collected is None:
            return None
        qweights, qweight_types = collected
        if not _can_share_mmvq_activation(gate_up[:, :col], qweights, qweight_types):
            return None
        if ENABLE_GGUF_LINEAR_PROFILE:
            _gguf_linear_profile_hit(
                "silu_down_sharded_mmvq", gate_up, qweights, qweight_types
            )
        quant_out = _silu_and_mul_quantize_row_q8_1_cached(
            gate_up, down_layer, "_gguf_silu_down_quant_x"
        )
        out = _get_gguf_tensor_buffer(
            ("_gguf_silu_down_sharded_output", id(down_layer), gate_up.shape[0]),
            (gate_up.shape[0], sum(qweight.shape[0] for qweight in qweights)),
            gate_up.dtype,
            gate_up.device,
        )
        if out is not None and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8_sharded_out"):
            ops.ggml_mul_mat_vec_q8_sharded_out(
                qweights, quant_out, out, qweight_types, col
            )
        else:
            out = _fused_mul_mat_gguf_sharded_mmvq_q8(
                quant_out, qweights, qweight_types, col, gate_up.dtype
            )
        if bias is not None:
            out.add_(bias)
        return out

    qweight_type = qweight_type_param.weight_type
    if qweight_type not in MMVQ_QUANT_TYPES:
        return None
    if gate_up.shape[0] > _mmvq_safe_batch(qweight, qweight_type):
        return None
    if not gate_up.is_contiguous():
        return None

    if ENABLE_GGUF_LINEAR_PROFILE:
        _gguf_linear_profile_hit("silu_down_mmvq", gate_up, [qweight], [qweight_type])
    if ENABLE_GGUF_Q8_0_FAST_MMVQ and qweight_type == WeightType.Q8_0:
        quant_out = _silu_and_mul_quantize_row_q8_1_cached(
            gate_up, down_layer, "_gguf_silu_down_quant_x"
        )
        out = _gguf_mmvq_from_q8_activation_cached_out(
            qweight,
            quant_out,
            qweight_type,
            qweight.shape[0],
            col,
            gate_up.dtype,
            "_gguf_silu_down_output",
        )
    else:
        out = ops.ggml_silu_and_mul_mat_vec_a8(
            qweight, gate_up, qweight_type, qweight.shape[0]
        )
    if bias is not None:
        out.add_(bias)
    return out


def try_gguf_rms_norm_gated_out_proj_mmvq(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    out_layer: torch.nn.Module,
    epsilon: float,
    norm_before_gate: bool,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not ENABLE_GGUF_RMS_GATED_OUT_PROJ_MMVQ:
        return None
    if x.dim() != 3 or gate.shape != x.shape:
        return None
    if x.shape[0] == 0:
        return None
    if not (x.is_cuda and gate.is_cuda and weight.is_cuda):
        return None
    if not (
        hasattr(torch.ops._C, "ggml_rms_norm_gated_quantize_row_q8_1")
        and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8")
    ):
        return None
    if x.dtype != gate.dtype or x.dtype != weight.dtype:
        return None
    if x.stride(-1) != 1 or gate.stride(-1) != 1 or not weight.is_contiguous():
        return None
    if getattr(out_layer, "use_dense_gguf_fallback", False):
        return None
    if getattr(out_layer, "input_is_parallel", True) is not True:
        return None
    if (
        getattr(out_layer, "reduce_results", False)
        and getattr(out_layer, "tp_size", 1) > 1
    ):
        return None
    if getattr(out_layer, "return_bias", True) is not True:
        return None
    if not hasattr(out_layer, "qweight") or not hasattr(out_layer, "qweight_type"):
        return None
    qweight = out_layer.qweight
    qweight_type_param = out_layer.qweight_type
    if qweight is None or qweight_type_param is None:
        return None
    if getattr(qweight, "shard_id", []):
        return None
    if not _has_loaded_gguf_weight(out_layer):
        return None
    qweight_type = qweight_type_param.weight_type
    if qweight_type not in MMVQ_QUANT_TYPES:
        return None

    col = x.shape[1] * x.shape[2]
    if col % 512 != 0 or x.shape[2] % 32 != 0:
        return None
    if weight.numel() != x.shape[2]:
        return None
    max_batch = _mmvq_safe_batch(qweight, qweight_type)
    if (
        qweight_type == WeightType.Q8_0
        and x.dtype == torch.float16
        and _gguf_gfx906_small_batch_mmvq_enabled()
        and _gguf_gfx906_mmvq_max_batch() == 8
        and not envs.VLLM_BATCH_INVARIANT
    ):
        max_batch = max(
            max_batch, _gguf_q8_gfx906_mmvq_max_batch(qweight.shape[0], col)
        )
    if x.shape[0] > max_batch:
        return None

    if ENABLE_GGUF_LINEAR_PROFILE:
        _gguf_linear_profile_hit(
            "rms_gated_out_mmvq",
            x.reshape(x.shape[0], col),
            [qweight],
            [qweight_type],
        )
    quant_x = _rms_norm_gated_quantize_row_q8_1_cached(
        x,
        weight,
        gate,
        epsilon,
        norm_before_gate,
        out_layer,
        "_gguf_rms_gated_out_quant_x",
    )
    out = _gguf_mmvq_from_q8_activation_cached_out(
        qweight,
        quant_x,
        qweight_type,
        qweight.shape[0],
        col,
        x.dtype,
        "_gguf_rms_gated_out_output",
    )
    if bias is not None:
        out.add_(bias)
    return out


def try_gguf_sigmoid_gated_out_proj_mmvq(
    x: torch.Tensor,
    gate: torch.Tensor,
    out_layer: torch.nn.Module,
    bias: torch.Tensor | None = None,
    *,
    allow_tp_reduce: bool = False,
) -> torch.Tensor | None:
    if not ENABLE_GGUF_SIGMOID_GATED_OUT_PROJ_MMVQ:
        return None
    if x.dim() != 2 or gate.shape != x.shape:
        return None
    if x.shape[0] == 0:
        return None
    if not (x.is_cuda and gate.is_cuda):
        return None
    if not (
        hasattr(torch.ops._C, "ggml_sigmoid_and_mul_quantize_row_q8_1")
        and hasattr(torch.ops._C, "ggml_mul_mat_vec_q8")
    ):
        return None
    if x.dtype != gate.dtype:
        return None
    if x.stride(-1) != 1 or gate.stride(-1) != 1:
        return None
    if getattr(out_layer, "use_dense_gguf_fallback", False):
        return None
    if getattr(out_layer, "input_is_parallel", True) is not True:
        return None
    if (
        getattr(out_layer, "reduce_results", False)
        and getattr(out_layer, "tp_size", 1) > 1
        and not allow_tp_reduce
    ):
        return None
    if type(getattr(out_layer, "quant_method", None)) is not GGUFLinearMethod:
        return None
    if getattr(out_layer, "bias", None) is not None:
        return None
    if getattr(out_layer, "return_bias", True) is not True:
        return None
    if not hasattr(out_layer, "qweight") or not hasattr(out_layer, "qweight_type"):
        return None
    qweight = out_layer.qweight
    qweight_type_param = out_layer.qweight_type
    if qweight is None or qweight_type_param is None:
        return None
    if getattr(qweight, "shard_id", []):
        return None
    if not _has_loaded_gguf_weight(out_layer):
        return None
    qweight_type = qweight_type_param.weight_type
    if qweight_type not in MMVQ_QUANT_TYPES:
        return None

    col = x.shape[1]
    max_batch = _mmvq_safe_batch(qweight, qweight_type)
    if (
        qweight_type == WeightType.Q8_0
        and x.dtype == torch.float16
        and _gguf_gfx906_small_batch_mmvq_enabled()
        and _gguf_gfx906_mmvq_max_batch() == 8
        and not envs.VLLM_BATCH_INVARIANT
    ):
        max_batch = max(
            max_batch, _gguf_q8_gfx906_mmvq_max_batch(qweight.shape[0], col)
        )
    if x.shape[0] > max_batch:
        return None

    if ENABLE_GGUF_LINEAR_PROFILE:
        _gguf_linear_profile_hit(
            "sigmoid_gated_out_mmvq",
            x,
            [qweight],
            [qweight_type],
        )
    quant_x = _sigmoid_and_mul_quantize_row_q8_1_cached(
        x, gate, out_layer, "_gguf_sigmoid_gated_out_quant_x"
    )
    out = _gguf_mmvq_from_q8_activation_cached_out(
        qweight,
        quant_x,
        qweight_type,
        qweight.shape[0],
        col,
        x.dtype,
        "_gguf_sigmoid_gated_out_output",
    )
    if bias is not None:
        out.add_(bias)
    if (
        getattr(out_layer, "reduce_results", False)
        and getattr(out_layer, "tp_size", 1) > 1
    ):
        from vllm.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    return out


def _decode_staging_widths(auto: bool, decode_limit: int) -> tuple[int, ...]:
    flag = "VLLM_GGUF_MOE_DECODE_STAGING"
    if flag not in os.environ:
        return (3,) if auto and decode_limit >= 3 else ()
    if _env_flag(flag, False):
        return tuple(range(2, min(4, decode_limit) + 1))
    return ()


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    w1_offloaded: bool = False,
    w2_offloaded: bool = False,
    expert_cache_default: bool = False,
    expert_cache_decode_tokens: int = 1,
    expert_cache_auto_staging: bool = False,
) -> torch.Tensor:
    expert_cache = None
    if (
        os.getenv("VLLM_GGUF_MOE_EXPERT_CACHE", str(int(expert_cache_default))) == "1"
        and (w1_offloaded or w2_offloaded)
        and qweight_type in MOE_MMVQ_QUANT_TYPES
        and qweight_type2 in MOE_MMVQ_QUANT_TYPES
        and activation == "silu"
        and w1.is_contiguous()
        and w2.is_contiguous()
        and topk_ids.dtype == torch.int32
        and current_platform.is_rocm()
    ):
        from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
            _CACHES,
            get_gguf_expert_cache,
        )
        from vllm.platforms.rocm import on_gfx906

        if on_gfx906():
            num_tokens = x.shape[0]
            cache = _CACHES.get(x.device)
            if cache is not None and cache.capturing_decode:
                if (
                    0 < num_tokens <= 4
                    and x.is_contiguous()
                    and topk_ids.is_contiguous()
                    and topk_weights.is_contiguous()
                ):
                    pointers = cache.graph_pointers(
                        w1, w2, topk_ids, (w1_offloaded, w2_offloaded)
                    )
                    return torch.ops._C.ggml_moe_decode_silu(
                        x,
                        w1,
                        w2,
                        topk_ids,
                        topk_weights,
                        qweight_type,
                        qweight_type2,
                        *pointers,
                    )
            elif not torch.cuda.is_current_stream_capturing() and (
                cache is None or cache.can_observe_on_current_stream()
            ):
                is_decode = (
                    get_forward_context().is_decode
                    if is_forward_context_available()
                    else None
                )
                if is_decode is None:
                    is_decode = 0 < num_tokens <= expert_cache_decode_tokens
                entry = None
                # For sparse decode batches even disjoint routes touch only a
                # fraction of the experts. Grouped MMQ reads the original weights,
                # whereas indirect MMVQ keeps using the resident expert rows.
                sparse_routes = (
                    num_tokens < MIN_STAGING_TOKENS
                    and 4 * topk_ids.numel() <= w1.shape[0]
                )
                if (
                    not is_decode
                    or sparse_routes
                    or not (
                        _gguf_moe_use_mmq(qweight_type, num_tokens)
                        or _gguf_moe_use_mmq(qweight_type2, num_tokens)
                    )
                ):
                    expert_cache = get_gguf_expert_cache(x.device)
                    staging_widths = _decode_staging_widths(
                        expert_cache_auto_staging, expert_cache_decode_tokens
                    )
                    expert_cache.decode_staging_widths.update(staging_widths)
                    entry = expert_cache.observe(
                        w1,
                        w2,
                        topk_ids,
                        offloaded=(w1_offloaded, w2_offloaded),
                        is_decode=is_decode,
                    )
                if entry is not None:
                    top_k = topk_ids.shape[1]
                    if (
                        x.is_contiguous()
                        and 0 < num_tokens <= 4
                        and topk_ids.is_contiguous()
                        and topk_weights.is_contiguous()
                    ):
                        pointers = entry.pointers
                        assert expert_cache is not None
                        if num_tokens in staging_widths and (
                            "VLLM_GGUF_MOE_DECODE_STAGING" in os.environ
                            or expert_cache.prefers_decode_staging()
                        ):
                            pointers = expert_cache.stage_decode_misses(entry, topk_ids)
                        return torch.ops._C.ggml_moe_decode_silu(
                            x,
                            w1,
                            w2,
                            topk_ids,
                            topk_weights,
                            qweight_type,
                            qweight_type2,
                            *pointers,
                        )
                    quant_x = _quantize_row_q8_1_cached(
                        x, None, ("_gguf_expert_cache_x", w1.data_ptr())
                    )
                    out = torch.ops._C.ggml_moe_q8_vec_indirect(
                        quant_x,
                        entry.pointers[0],
                        topk_ids,
                        qweight_type,
                        w1.shape[1],
                        num_tokens,
                        x.shape[1],
                        x.dtype,
                    )
                    quant_out = _silu_and_mul_quantize_row_q8_1_cached(
                        out, None, ("_gguf_expert_cache_act", w2.data_ptr())
                    )
                    top_k = topk_ids.shape[1]
                    out = torch.ops._C.ggml_moe_q8_vec_indirect(
                        quant_out,
                        entry.pointers[1],
                        topk_ids.reshape(-1, 1),
                        qweight_type2,
                        w2.shape[1],
                        num_tokens * top_k,
                        out.shape[1] // 2,
                        x.dtype,
                    ).view(num_tokens, top_k, w2.shape[1])
                    output = torch.empty_like(x)
                    ops.moe_weighted_sum(out, topk_weights, output)
                    return output
    staging = get_gguf_moe_staging(x, w1, w2, topk_ids, w1_offloaded, w2_offloaded)
    with ExitStack() as stack:
        workspace = stack.enter_context(
            _gguf_moe_prefill_workspace(x, w1, topk_ids.shape[1], qweight_type)
        )
        if staging is not None:
            if expert_cache is None and _env_flag("VLLM_GGUF_MOE_PREFILL_REUSE", True):
                from vllm.model_executor.layers.quantization import (
                    gguf_moe_expert_cache,
                )

                # Other quantizations may share this allocation without using
                # the indirect decode kernels. Their staging must also protect
                # any existing residents outside the overwritten prefix.
                expert_cache = gguf_moe_expert_cache._CACHES.get(x.device)
            scratch_bytes = max(
                (
                    w.numel() * w.element_size()
                    for w, offloaded in ((w1, w1_offloaded), (w2, w2_offloaded))
                    if offloaded
                    and w.is_contiguous()
                    and w.numel() * w.element_size() <= staging.max_bytes
                ),
                default=0,
            )
            stack.enter_context(
                staging.lease(
                    topk_ids,
                    w1.shape[0],
                    compact=staging.can_compact(w1, w2, w1_offloaded, w2_offloaded),
                    cache=(
                        expert_cache
                        if _env_flag("VLLM_GGUF_MOE_PREFILL_REUSE", True)
                        else None
                    ),
                    scratch_bytes=scratch_bytes,
                )
            )
        return _fused_moe_gguf_impl(
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            qweight_type,
            qweight_type2,
            activation,
            staging,
            w1_offloaded,
            w2_offloaded,
            workspace,
        )


def _gguf_moe_down_rows(x: torch.Tensor, rows: int, top_k: int) -> int:
    # A long prompt can need hundreds of MiB for [tokens, top_k, hidden].
    # Bound the live routed output when UVA weights compete for staging space.
    bytes_per_row = x.shape[0] * top_k * x.element_size()
    if bytes_per_row * rows <= 256 * (1 << 20) or not current_platform.is_rocm():
        return rows
    from vllm.model_executor.offloader import UVAOffloader, get_offloader
    from vllm.platforms.rocm import on_gfx906

    offloader = get_offloader()
    if not isinstance(offloader, UVAOffloader) or not on_gfx906():
        return rows
    return min(rows, 1024, max(64, (256 * (1 << 20) // bytes_per_row // 64) * 64))


def _fused_moe_gguf_impl(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    staging: GGUFMoEStaging | None = None,
    w1_offloaded: bool = False,
    w2_offloaded: bool = False,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    (
        use_weighted_sum,
        use_fused_act_quant,
        fused_act_quant_max_tokens,
        use_fused_w2_weighted_sum,
        fused_w2_weighted_sum_max_topk,
    ) = _gguf_moe_runtime_config()

    if staging is not None:
        topk_ids = staging.remap_topk_ids(topk_ids)

    def reduce_expert_outputs(out: torch.Tensor, output: torch.Tensor) -> None:
        if use_weighted_sum:
            ops.moe_weighted_sum(out, topk_weights, output)
        else:
            out.mul_(topk_weights.view(out.shape[0], out.shape[1], 1))
            ops.moe_sum(out, output)

    def act(x: torch.Tensor):
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        if activation == "silu":
            torch.ops._C.silu_and_mul(out, x)
        elif activation == "gelu":
            torch.ops._C.gelu_and_mul(out, x)
        elif activation == "gelu_tanh":
            torch.ops._C.gelu_tanh_and_mul(out, x)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        return out

    w1_mmq = _gguf_moe_use_mmq(qweight_type, x.shape[0])
    w2_mmq = _gguf_moe_use_mmq(qweight_type2, x.shape[0])
    if (
        (w1_mmq or w2_mmq)
        and qweight_type in MOE_MMVQ_QUANT_TYPES
        and qweight_type2 in MOE_MMVQ_QUANT_TYPES
    ):
        # lazy import to avoid triggering triton import in CPU/backend decode paths
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        if staging is not None:
            E = staging.effective_expert_count(E)
        top_k = topk_ids.shape[1]
        _gguf_moe_profile_hit(
            "mmq_prefill",
            x,
            top_k,
            qweight_type,
            qweight_type2,
        )
        timer = _GGUFMoeTimer(
            "mmq_prefill",
            x,
            top_k,
            qweight_type,
            qweight_type2,
        )
        alignments: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        loan = None
        if w2_mmq and is_forward_context_available():
            loan = get_forward_context().additional_kwargs.get(
                "gguf_resident_workspace"
            )

        def mmq(
            inp,
            weight,
            weight_type,
            offloaded,
            product_top_k,
            tokens,
            quant_x=None,
            output=None,
        ):
            token_tile = _gguf_moe_prefill_token_tile(
                inp, weight_type, topk_ids.numel(), E, weight.shape[1]
            )
            block_size = token_tile or ops.ggml_moe_get_block_size(weight_type)
            if block_size not in alignments:
                alignments[block_size] = timer.record(
                    "align", lambda: moe_align_block_size(topk_ids, block_size, E)
                )
            if quant_x is not None and loan is not None:
                shape = (tokens * product_top_k, weight.shape[1])
                scratch = loan.borrow(w1, shape[0] * shape[1] * x.element_size())
                if scratch is not None:
                    output = scratch.view(x.dtype).view(shape)
            return ops.ggml_moe_a8(
                inp,
                staging.stage(weight, offloaded) if staging is not None else weight,
                *alignments[block_size],
                weight_type,
                weight.shape[1],
                product_top_k,
                tokens,
                block_size=token_tile,
                quant_x=quant_x,
                output=output,
            )

        out = timer.record(
            "w1",
            lambda: (
                mmq(x, w1, qweight_type, w1_offloaded, top_k, num_tokens)
                if w1_mmq
                else _gguf_moe_a8_vec_cached(
                    x,
                    staging.stage(w1, w1_offloaded) if staging is not None else w1,
                    topk_ids,
                    top_k,
                    qweight_type,
                    N,
                    num_tokens,
                    workspace,
                )
            ),
        )
        fused_silu = (
            w2_mmq
            and activation == "silu"
            and _env_flag("VLLM_GGUF_MOE_PREFILL_FUSED_ACT", True)
        )
        quant_x = None
        down_rows = w2.shape[1]
        band_rows = _gguf_moe_down_rows(x, down_rows, top_k) if w2_mmq else down_rows
        band_output = None
        if w2_mmq:
            if not fused_silu:
                out = timer.record("act", lambda: act(out))
            input_cols = out.shape[1] // 2 if fused_silu else out.shape[1]

            def quantize_down():
                if staging is not None:
                    cols = _gguf_q8_1_packed_cols(input_cols)
                    scratch = staging.scratch_after(
                        w2, w2_offloaded, out.shape[0] * cols * 4
                    )
                    if scratch is not None:
                        packed = scratch.view(torch.int32).view(out.shape[0], cols)
                        if fused_silu:
                            ops.ggml_silu_and_mul_quantize_row_q8_1_out(out, packed)
                        else:
                            ops.ggml_quantize_row_q8_1_out(out, packed)
                        return packed
                if fused_silu:
                    return ops.ggml_silu_and_mul_quantize_row_q8_1(out)
                return ops.ggml_quantize_row_q8_1(out)

            quant_x = timer.record("quant_w2", quantize_down)
            # Down consumes only Q8_1. Reuse the spent gate/up output on the
            # same stream, reducing each band before the next overwrites it.
            if (
                fused_silu
                and w1_mmq
                and loan is None
                and use_weighted_sum
                and x.shape[1] == 2048
                and N == 1024
                and down_rows == 2048
                and band_rows >= N
                and topk_ids.numel() >= 32768
                and qweight_type in (WeightType.Q4_K, WeightType.Q5_K)
                and qweight_type2 in (WeightType.Q5_K, WeightType.Q6_K)
                and _gguf_moe_prefill_token_tile(
                    x, qweight_type, topk_ids.numel(), E, N
                )
                and hasattr(torch.ops._C, "ggml_moe_a8_out")
            ):
                band_output = out
                band_rows = N
            out = x.new_empty((0, input_cols))
        else:
            (
                fused_act_quant_available,
                fused_w2_weighted_sum_available,
                _,
            ) = _gguf_moe_ops_available()
            if (
                activation == "silu"
                and use_fused_act_quant
                and use_fused_w2_weighted_sum
                and top_k <= fused_w2_weighted_sum_max_topk
                and fused_act_quant_available
                and fused_w2_weighted_sum_available
                and out.is_contiguous()
                and topk_ids.dtype == torch.int32
                and topk_ids.is_contiguous()
                and topk_weights.is_contiguous()
            ):
                quant_w2 = timer.record(
                    "act",
                    lambda: ops.ggml_silu_and_mul_quantize_row_q8_1(
                        out.reshape(num_tokens * top_k, N)
                    ),
                )
                staged_w2 = (
                    staging.stage(w2, w2_offloaded) if staging is not None else w2
                )
                out_hidden_states = timer.record(
                    "w2",
                    lambda: ops.ggml_moe_q8_vec_weighted_sum(
                        quant_w2,
                        staged_w2,
                        topk_ids,
                        topk_weights,
                        top_k,
                        qweight_type2,
                        w2.shape[1],
                        num_tokens,
                        N // 2,
                        x.dtype,
                    ),
                )
                timer.report()
                return out_hidden_states
            out = timer.record("act", lambda: act(out))
        if band_rows < down_rows:
            staged = staging.stage(w2, w2_offloaded) if staging is not None else w2
            result = torch.empty_like(x)
            for start in range(0, down_rows, band_rows):
                weight = staged[:, start : start + band_rows]
                width = weight.shape[1]
                routed = mmq(
                    out,
                    weight,
                    qweight_type2,
                    False,
                    1,
                    num_tokens * top_k,
                    quant_x=quant_x,
                    output=band_output,
                )
                reduced = (
                    result[:, start : start + width]
                    if use_weighted_sum
                    else x.new_empty((num_tokens, width))
                )
                reduce_expert_outputs(routed.view(num_tokens, top_k, width), reduced)
                if not use_weighted_sum:
                    result[:, start : start + width].copy_(reduced)
                del routed, reduced
            timer.report()
            return result
        out = timer.record(
            "w2",
            lambda: (
                mmq(
                    out,
                    w2,
                    qweight_type2,
                    w2_offloaded,
                    1,
                    num_tokens * top_k,
                    quant_x=quant_x,
                )
                if w2_mmq
                else ops.ggml_moe_a8_vec(
                    out,
                    staging.stage(w2, w2_offloaded) if staging is not None else w2,
                    topk_ids,
                    1,
                    qweight_type2,
                    w2.shape[1],
                    num_tokens * top_k,
                )
            ),
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1])
        out_hidden_states = torch.empty_like(x)
        timer.record("reduce", lambda: reduce_expert_outputs(out, out_hidden_states))
        timer.report()
    elif qweight_type2 in MOE_MMVQ_QUANT_TYPES and qweight_type in MOE_MMVQ_QUANT_TYPES:
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        if (
            staging is None
            and 0 < num_tokens <= min(4, fused_act_quant_max_tokens)
            and use_weighted_sum
            and use_fused_act_quant
            and activation == "silu"
            and x.is_contiguous()
            and w1.is_contiguous()
            and w2.is_contiguous()
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
            and not (
                use_fused_w2_weighted_sum and top_k <= fused_w2_weighted_sum_max_topk
            )
        ):
            return torch.ops._C.ggml_moe_decode_silu(
                x,
                w1,
                w2,
                topk_ids,
                topk_weights,
                qweight_type,
                qweight_type2,
                None,
                None,
            )
        (
            fused_act_quant_available,
            fused_w2_weighted_sum_available,
            host_fused_act_w2_weighted_sum_available,
        ) = _gguf_moe_ops_available()

        if (
            staging is None
            and (num_tokens <= 4 or torch.cuda.is_current_stream_capturing())
            and ENABLE_GGUF_MOE_HOST_FUSED_ACT_W2
            and use_fused_act_quant
            and use_fused_w2_weighted_sum
            and activation == "silu"
            and top_k <= fused_w2_weighted_sum_max_topk
            and host_fused_act_w2_weighted_sum_available
        ):
            timer = _GGUFMoeTimer(
                "mmvq_decode_host_fused_act_w2_weighted_sum",
                x,
                top_k,
                qweight_type,
                qweight_type2,
            )
            out_hidden_states = timer.record(
                "host_fused",
                lambda: _gguf_moe_decode_fused_cached(
                    x,
                    w1,
                    w2,
                    topk_ids,
                    topk_weights,
                    top_k,
                    qweight_type,
                    qweight_type2,
                    N,
                    w2.shape[1],
                    num_tokens,
                ),
            )
            if out_hidden_states is not None:
                _gguf_moe_profile_hit(
                    "mmvq_decode_host_fused_act_w2_weighted_sum",
                    x,
                    top_k,
                    qweight_type,
                    qweight_type2,
                )
                timer.report()
                return out_hidden_states

        timer = _GGUFMoeTimer(
            "mmvq_decode",
            x,
            top_k,
            qweight_type,
            qweight_type2,
        )
        out = timer.record(
            "w1",
            lambda: _gguf_moe_a8_vec_cached(
                x,
                staging.stage(w1, w1_offloaded) if staging is not None else w1,
                topk_ids,
                top_k,
                qweight_type,
                N,
                num_tokens,
                workspace,
            ),
        )
        if (
            use_fused_act_quant
            and num_tokens <= fused_act_quant_max_tokens
            and activation == "silu"
            and fused_act_quant_available
        ):
            quant_out = timer.record(
                "act_quant",
                lambda: _silu_and_mul_quantize_row_q8_1_cached(
                    out,
                    None,
                    (
                        "_gguf_moe_silu_quant_x",
                        w2.data_ptr(),
                        num_tokens,
                        top_k,
                        out.shape[-1],
                    ),
                ),
            )
            if (
                use_fused_w2_weighted_sum
                and top_k <= fused_w2_weighted_sum_max_topk
                and qweight_type2 in MOE_MMVQ_QUANT_TYPES
                and fused_w2_weighted_sum_available
            ):
                _gguf_moe_profile_hit(
                    "mmvq_decode_fused_act_w2_weighted_sum",
                    x,
                    top_k,
                    qweight_type,
                    qweight_type2,
                )
                out_hidden_states = timer.record(
                    "w2_weighted_sum",
                    lambda: _gguf_moe_q8_vec_weighted_sum_cached(
                        quant_out,
                        staging.stage(w2, w2_offloaded) if staging is not None else w2,
                        topk_ids,
                        topk_weights,
                        top_k,
                        qweight_type2,
                        w2.shape[1],
                        num_tokens,
                        out.shape[-1] // 2,
                        x.dtype,
                        cache_owner=w2,
                    ),
                )
                timer.report()
                return out_hidden_states
            else:
                _gguf_moe_profile_hit(
                    "mmvq_decode_fused_act_w2_vec",
                    x,
                    top_k,
                    qweight_type,
                    qweight_type2,
                )
                out = timer.record(
                    "w2_vec",
                    lambda: ops.ggml_moe_q8_vec(
                        quant_out,
                        staging.stage(w2, w2_offloaded) if staging is not None else w2,
                        topk_ids,
                        1,
                        qweight_type2,
                        w2.shape[1],
                        num_tokens * top_k,
                        out.shape[-1] // 2,
                        x.dtype,
                    ),
                )
        else:
            _gguf_moe_profile_hit(
                "mmvq_decode_unfused_act",
                x,
                top_k,
                qweight_type,
                qweight_type2,
            )
            out = timer.record("act", lambda: act(out))
            out = timer.record(
                "w2",
                lambda: ops.ggml_moe_a8_vec(
                    out,
                    staging.stage(w2, w2_offloaded) if staging is not None else w2,
                    topk_ids,
                    1,
                    qweight_type2,
                    w2.shape[1],
                    num_tokens * top_k,
                ),
            )
        out = out.reshape(num_tokens, top_k, w2.shape[1])
        out_hidden_states = torch.empty_like(x)
        timer.record("reduce", lambda: reduce_expert_outputs(out, out_hidden_states))
        timer.report()
    else:
        _gguf_moe_profile_hit(
            "slow_fallback",
            x,
            topk_ids.shape[1],
            qweight_type,
            qweight_type2,
        )
        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        out_hidden_states = torch.empty_like(x)
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                expert = ii.clamp_min(0)
                expert_up = w1[expert]

                out = fused_mul_mat_gguf(inp, expert_up, qweight_type)
                out = act(out)

                expert_down = w2[expert]
                current_state = fused_mul_mat_gguf(
                    out, expert_down, qweight_type2
                ).mul_(ww)
                current_state = torch.where(ii >= 0, current_state, 0)
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def _fused_moe_gguf_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    w1_offloaded: bool = False,
    w2_offloaded: bool = False,
    expert_cache_default: bool = False,
    expert_cache_decode_tokens: int = 1,
    expert_cache_auto_staging: bool = False,
) -> torch.Tensor:
    return torch.empty_like(x)


try:
    direct_register_custom_op(
        op_name="_fused_moe_gguf",
        op_func=_fused_moe_gguf,
        fake_impl=_fused_moe_gguf_fake,
    )
    fused_moe_gguf = torch.ops.vllm._fused_moe_gguf

except AttributeError as error:
    raise error


def _apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    elif qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = ops.ggml_dequantize(
            quant, qweight_type, hidden_size, x_flat.shape[0], dtype
        )
        return dequant.view(*x.shape, hidden_size)
    else:
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


def _apply_gguf_embedding_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.empty(x.shape[0], hidden_size, dtype=dtype, device=x.device)


try:
    direct_register_custom_op(
        op_name="_apply_gguf_embedding",
        op_func=_apply_gguf_embedding,
        fake_impl=_apply_gguf_embedding_fake,
    )
    apply_gguf_embedding = torch.ops.vllm._apply_gguf_embedding

except AttributeError as error:
    raise error


def _dequantize_gguf_weight(
    qweight: torch.Tensor,
    qweight_type: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return qweight.to(dtype=out_dtype).contiguous()
    if qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
        return ops.ggml_dequantize(
            qweight, qweight_type, *shape, out_dtype
        ).contiguous()

    qweight_type = WeightType(qweight_type)
    raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


def _is_gfx906_qwen35_linear_attn_fallback(layer: torch.nn.Module) -> bool:
    return False


def _ordered_gguf_shard_ids(shard_id: list[int | str]) -> list[int | str]:
    if all(isinstance(idx, int) for idx in shard_id):
        return sorted(shard_id)
    if {"q", "k", "v"}.issubset(set(shard_id)):
        return ["q", "k", "v"]
    return list(shard_id)


def _materialize_dense_gguf_weight(
    layer: torch.nn.Module,
    out_dtype: torch.dtype,
) -> torch.nn.Parameter:
    shard_id = layer.qweight.shard_id
    if shard_id:
        qweight = layer.qweight
        parts = []
        for idx in _ordered_gguf_shard_ids(shard_id):
            qweight_type = layer.qweight_type.shard_weight_type[idx]
            if hasattr(qweight, "shard_offset_map"):
                start, end, offset = qweight.shard_offset_map[idx]
                shard = qweight[start:end, :offset].contiguous()
            else:
                shard = qweight.data_container[qweight.shard_id_map[idx]].contiguous()
            parts.append(_dequantize_gguf_weight(shard, qweight_type, out_dtype))
        weight = torch.cat(parts, dim=0).contiguous()
    else:
        weight = _dequantize_gguf_weight(
            layer.qweight,
            layer.qweight_type.weight_type,
            out_dtype,
        )
    return Parameter(weight, requires_grad=False)


def _has_loaded_gguf_weight(layer: torch.nn.Module) -> bool:
    qweight = layer.qweight
    if getattr(qweight, "shard_id", None):
        return True
    return not isinstance(qweight, UninitializedParameter)


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF.

    Args:
        quant_config: The GGUF quantization config.

    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def tie_weights(self, layer: torch.nn.Module, embed_tokens: nn.Module):
        """Tie a GGUF-quantized LM head to a GGUF-quantized embedding.

        Tied GGUF models (e.g. Gemma) keep the vocabulary only as a quantized
        `token_embd`, so both modules must share the quantized parameter
        pair instead of the dense `weight` tensor.
        """
        if hasattr(embed_tokens, "qweight"):
            layer.qweight = embed_tokens.qweight
            layer.qweight_type = embed_tokens.qweight_type
            return layer
        layer.weight = embed_tokens.weight
        return layer

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            qweight_type = WeightType(qweight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {qweight_type} in layer {layer}."
            )
        if _is_gfx906_qwen35_linear_attn_fallback(layer) and _has_loaded_gguf_weight(
            layer
        ):
            layer.register_parameter(
                "weight",
                _materialize_dense_gguf_weight(layer, self.params_dtype),
            )
            layer.register_parameter("qweight", None)
            layer.register_parameter("qweight_type", None)
            layer.use_dense_gguf_fallback = True
            return
        # For MergedColumnParallelLinear and QKVParallelLinear, we need to
        # materialize the padded weight parameter for CUDA Graph compatibility.
        self._create_padded_weight_param(layer)
        self._maybe_planar_pack_kquants(layer)
        self._maybe_repack_iq4_xs_to_q8_0(layer)
        self._cache_gguf_shards(layer)
        self._cache_gguf_shard_metadata(layer)
        # The planar packing replaces weight storages one tensor at a time;
        # the freed originals linger as cached blocks in the CUDA allocator,
        # which the later KV-cache sizing counts as consumed GPU memory.
        # Hand them back to the driver so the KV budget is measured cleanly.
        if _gguf_planar_k_enabled():
            torch.accelerator.empty_cache()

    def _maybe_planar_pack_kquants(self, layer: torch.nn.Module) -> None:
        """Rewrite q4_K/q5_K/q6_K weights into the plane
        planar layout. Byte count, tensor shape and the recorded quant type
        are all unchanged; planar-aware MMVQ/MMQ kernels pick the buffer up
        through the pointer registry in the C++ dispatch."""
        if not _gguf_planar_k_enabled():
            return
        if not hasattr(torch.ops._C, "ggml_planar_pack"):
            return
        if isinstance(layer, VocabParallelEmbedding) and not isinstance(
            layer, ParallelLMHead
        ):
            # Embedding rows are gathered and dequantized per row in the
            # original block layout (_apply_gguf_embedding); only the matmul
            # kernels can consume the planar layout. LM heads subclass the
            # embedding module but only ever run as matmuls, so they pack.
            return
        qweight = layer.qweight
        qweight_type = layer.qweight_type
        if qweight is None or qweight_type is None:
            return
        if isinstance(qweight, GGUFUninitializedParameter):
            return
        if qweight.numel() == 0:
            return
        if not qweight.is_cuda or not qweight.is_contiguous():
            return
        merged = bool(getattr(qweight, "shard_offset_map", None))
        if merged:
            full = _get_full_mmvq_shard_weight(
                layer, list(qweight_type.shard_weight_type.values())
            )
            if full is None:
                return  # Mixed types are packed per shard in _cache_gguf_shards.
            _, q_type = full
        else:
            q_type = int(qweight_type.weight_type)
        if q_type not in _gguf_planar_k_types():
            return
        block_size = 256
        type_size = _GGUF_PLANAR_K_TYPE_SIZES[q_type]
        row = qweight.shape[0]
        col = qweight.shape[1] // type_size * block_size
        if col % block_size or col == 0 or row == 0:
            return
        packed = torch.ops._C.ggml_planar_pack(qweight, q_type, row, col)
        qweight.data = packed
        if merged:
            # A planar tensor cannot be sliced at original block-row offsets.
            # Canonicalize the complete same-type group before shard caching,
            # so every MMVQ/MMQ consumer uses its registered base pointer.
            qweight.shard_id = []
            qweight.shard_offset_map = {}
            qweight_type.weight_type = q_type
            qweight_type.shard_weight_type = {}
        logger.info_once("Packed GGUF K-quant weights into the planar layout.")

    def _maybe_repack_iq4_xs_to_q8_0(self, layer: torch.nn.Module) -> None:
        if not _gguf_repack_iq4_xs_to_q8_0_enabled():
            return
        if not hasattr(torch.ops._C, "ggml_repack_iq4_xs_to_q8_0"):
            return
        qweight = layer.qweight
        qweight_type = layer.qweight_type
        if qweight is None or qweight_type is None:
            return
        if isinstance(qweight, GGUFUninitializedParameter):
            # Merged mixed-width layers keep standalone shard tensors in
            # _gguf_shard_cache; there is no padded qweight to repack, and
            # any tensor-method access on the uninitialized parameter raises.
            return
        if qweight.numel() == 0:
            # Zero-element placeholder over mixed-width shard cache entries.
            return
        if not qweight.is_cuda or not qweight.is_contiguous():
            return

        q8_type = int(WeightType.Q8_0)
        iq4_xs_type = int(WeightType.IQ4_XS)
        block_size, type_size = gguf.GGML_QUANT_SIZES[iq4_xs_type]
        shard_offset_map = getattr(qweight, "shard_offset_map", None)

        if shard_offset_map:
            shard_ids = list(getattr(qweight, "shard_id", []))
            if not shard_ids:
                return
            if any(
                int(qweight_type.shard_weight_type.get(idx, -1)) != iq4_xs_type
                for idx in shard_ids
            ):
                return
            offsets = [shard_offset_map[idx][2] for idx in shard_ids]
            if len(set(offsets)) != 1 or offsets[0] != qweight.shape[1]:
                return
            col = offsets[0] // type_size * block_size
            repacked = ops.ggml_repack_iq4_xs_to_q8_0(qweight, qweight.shape[0], col)
            new_offset = repacked.shape[1]
            new_map = {
                idx: (start, end, new_offset)
                for idx, (start, end, _offset) in shard_offset_map.items()
            }
            for idx in shard_ids:
                qweight_type.shard_weight_type[idx] = q8_type
        else:
            if int(qweight_type.weight_type) != iq4_xs_type:
                return
            col = qweight.shape[1] // type_size * block_size
            repacked = ops.ggml_repack_iq4_xs_to_q8_0(qweight, qweight.shape[0], col)
            new_map = None
            qweight_type.weight_type = q8_type
            if qweight_type.numel() > 0:
                qweight_type.data.fill_(q8_type)

        repacked_param = Parameter(repacked.contiguous(), requires_grad=False)
        attrs = vars(qweight).copy()
        if new_map is not None:
            attrs["shard_offset_map"] = new_map
        set_weight_attrs(repacked_param, attrs)
        layer.register_parameter("qweight", repacked_param)
        logger.info_once("Repacked GGUF IQ4_XS weights to Q8_0 for faster MMVQ.")

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        data_container = qweight.data_container
        if len(data_container) == 1:
            data = self._contiguous_shard(data_container[0], qweight.device)
            qweight.data_container.clear()
            padded_param = Parameter(data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            set_weight_attrs(
                padded_param,
                {"shard_offset_map": {shard_id[0]: (0, data.size(0), data.size(1))}},
            )
            layer.register_parameter("qweight", padded_param)
        elif len(data_container) > 1:
            packed_widths = {data.size(1) for data in data_container}
            if len(packed_widths) > 1 and not ENABLE_GGUF_MERGED_PADDED_COMPAT:
                # Mixed packed widths (per-shard quant types differ, e.g. UD
                # dynamic-quant gate/up): no runtime path reads the padded
                # concat whole (_get_full_mmvq_shard_weight returns None for
                # mixed types and apply consumes per-shard tensors), while
                # _cache_gguf_shards would duplicate every narrower shard as
                # a contiguous copy.  Promote the loader's standalone shard
                # tensors to the shard cache as the single resident copy.
                cache = {}
                for idx in shard_id:
                    shard = self._contiguous_shard(
                        data_container[shard_id_map[idx]], qweight.device
                    )
                    cache[idx] = shard
                qweight.data_container.clear()
                layer._gguf_shard_cache = cache
                # Replace the GGUFUninitializedParameter with a zero-element
                # placeholder that keeps the shard metadata attrs. apply() and
                # the shard collectors only read `qweight.shard_id` here; any
                # tensor-method access on an UninitializedParameter raises,
                # which breaks dynamo tracing of the compiled path.
                placeholder = Parameter(
                    torch.empty(
                        0,
                        0,
                        dtype=cache[shard_id[0]].dtype,
                        device=cache[shard_id[0]].device,
                    ),
                    requires_grad=False,
                )
                set_weight_attrs(placeholder, vars(qweight))
                layer.register_parameter("qweight", placeholder)
                return
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1, ValueError(
                f"Data container has mixed dtypes: {dtype}"
            )
            dtype = next(iter(dtype))
            # concat dim0 and pad dim1
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            # Pad the quantized weights to dense tensor, and create a map
            # with the location of each shard in the padded tensor.
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            # (dim0_start, dim0_end, dim1_size)
            shard_offset_map = dict[str, tuple[int, int, int]]()
            # GGUF can deliver K before Q. Place uniform Q8 shards in logical
            # order during the existing copy so one projection can read them.
            reorder_qkv = (
                len(shard_id) == len(data_container) == 3
                and set(shard_id) == {"q", "k", "v"}
                and [shard_id_map[key] for key in ("q", "k", "v")] != [0, 1, 2]
                and len(packed_widths) == 1
                and _gguf_gfx906_small_batch_mmvq_enabled()
                and ENABLE_GGUF_GROUPED_SAME_TYPE_MMVQ
                and not ENABLE_GGUF_SHARED_ACTIVATION
                and not ENABLE_GGUF_FORCE_DEQUANT_MATMUL
                and not ENABLE_GGUF_Q8_0_FAST_MMVQ
                and all(
                    layer.qweight_type.shard_weight_type.get(idx) == WeightType.Q8_0
                    for idx in shard_id
                )
            )
            if reorder_qkv:
                ordered = _ordered_gguf_shard_ids(shard_id)
                data_container[:] = [data_container[shard_id_map[i]] for i in ordered]
                shard_id_map.update({idx: i for i, idx in enumerate(ordered)})
            for idx in shard_id:
                id_in_container = shard_id_map[idx]
                start = sum(x.size(0) for x in data_container[:id_in_container])
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                copy_weight_(
                    padded_data[start:end, :size], data_container[id_in_container]
                )
                shard_offset_map[idx] = (start, end, size)
            if reorder_qkv:
                set_weight_attrs(
                    qweight, {"gguf_qkv_sizes": [w.size(0) for w in data_container]}
                )
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    @staticmethod
    def _contiguous_shard(data: torch.Tensor, device: torch.device) -> torch.Tensor:
        if data.device == device:
            return data.contiguous()
        result = torch.empty(data.shape, dtype=data.dtype, device=device)
        return copy_weight_(result, data)

    def _cache_gguf_shards(self, layer: torch.nn.Module):
        qweight = layer.qweight
        shard_offset_map = getattr(qweight, "shard_offset_map", None)
        if not shard_offset_map:
            # Mixed-width merged layers keep standalone shard tensors in the
            # cache from _create_padded_weight_param (no padded concat exists);
            # repack those in place so the sharded dispatch can route them to
            # the planar kernels
            cache = getattr(layer, "_gguf_shard_cache", None)
            if (
                cache
                and _gguf_planar_k_enabled()
                and hasattr(torch.ops._C, "ggml_planar_pack")
            ):
                shard_weight_type = getattr(
                    getattr(layer, "qweight_type", None), "shard_weight_type", {}
                )
                for idx, shard in list(cache.items()):
                    shard_type = int(shard_weight_type.get(idx, -1))
                    if (
                        shard_type in _gguf_planar_k_types()
                        and shard.is_cuda
                        and shard.is_contiguous()
                    ):
                        type_size = _GGUF_PLANAR_K_TYPE_SIZES[shard_type]
                        col = shard.shape[1] // type_size * 256
                        if col % 256 == 0 and col > 0 and shard.shape[0] > 0:
                            cache[idx] = torch.ops._C.ggml_planar_pack(
                                shard, shard_type, shard.shape[0], col
                            )
            return

        cache = {}
        layer_qweight_type = getattr(layer, "qweight_type", None)
        pack_shard = (
            _gguf_planar_k_enabled()
            and hasattr(torch.ops._C, "ggml_planar_pack")
            and layer_qweight_type is not None
        )
        shard_weight_type = getattr(layer_qweight_type, "shard_weight_type", {})
        # Same-type contiguous shard groups are served whole-tensor from the
        # original block-layout qweight (_get_full_mmvq_shard_weight takes
        # priority over the shard cache), so planar copies of their shards
        # would never be read and would only double the resident memory.
        if (
            pack_shard
            and _get_full_mmvq_shard_weight(layer, list(shard_weight_type.values()))
            is not None
        ):
            pack_shard = False
        all_packed = True
        for idx, (start, end, offset) in shard_offset_map.items():
            shard = qweight[start:end, :offset]
            if not shard.is_contiguous():
                shard = shard.contiguous()
            shard_type = int(shard_weight_type.get(idx, -1))
            packed_shard = False
            if pack_shard and shard_type in _gguf_planar_k_types():
                # repack each shard as its own planar tensor: the sharded
                # MMVQ/MMQ dispatch receives shard base pointers, so the
                # plane layout must be self-contained per shard
                type_size = _GGUF_PLANAR_K_TYPE_SIZES[shard_type]
                col = shard.shape[1] // type_size * 256
                if col % 256 == 0 and col > 0 and shard.shape[0] > 0:
                    shard = torch.ops._C.ggml_planar_pack(
                        shard, shard_type, shard.shape[0], col
                    )
                    packed_shard = True
            all_packed = all_packed and packed_shard
            cache[idx] = shard
        layer._gguf_shard_cache = cache
        if all_packed and cache:
            # every shard now lives as its own packed tensor in the cache;
            # the padded concat buffer is dead weight, so replace it with a
            # zero-element placeholder that keeps the shard metadata attrs
            # (same pattern as the mixed-width branch above)
            sh0 = next(iter(cache.values()))
            placeholder = Parameter(
                torch.empty(0, 0, dtype=sh0.dtype, device=sh0.device),
                requires_grad=False,
            )
            set_weight_attrs(placeholder, vars(qweight))
            layer.register_parameter("qweight", placeholder)

    def _cache_gguf_shard_metadata(self, layer: torch.nn.Module):
        layer._gguf_eager_mmvq = None
        if not getattr(layer.qweight, "shard_id", []):
            qweight_type = layer.qweight_type.weight_type
            if qweight_type in MMVQ_QUANT_TYPES:
                layer._gguf_eager_mmvq = (
                    layer.qweight,
                    qweight_type,
                    _mmvq_safe_batch(layer.qweight, qweight_type),
                    layer.qweight.shape[0],
                )
            return
        collected = _collect_gguf_linear_shards(layer)
        if collected is None:
            return
        qweights, qweight_types = collected
        layer._gguf_collected_shards = collected
        layer._gguf_sharded_mmvq_max_batch = _shared_mmvq_max_batch(
            qweights, qweight_types
        )
        full_mmvq = _get_full_mmvq_shard_weight(layer, qweight_types)
        if full_mmvq is not None:
            qweight, qweight_type = full_mmvq
            layer._gguf_full_shard_mmvq = (
                qweight,
                qweight_type,
                _mmvq_safe_batch(qweight, qweight_type),
            )
            layer._gguf_eager_mmvq = (*layer._gguf_full_shard_mmvq, qweight.shape[0])
            return

        coalesced = _coalesce_adjacent_same_type_mmvq_shards(qweights, qweight_types)
        if coalesced is not None:
            coalesced_qweights, coalesced_qweight_types = coalesced
            layer._gguf_coalesced_shards = (
                coalesced_qweights,
                coalesced_qweight_types,
                _shared_mmvq_max_batch(coalesced_qweights, coalesced_qweight_types),
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "use_dense_gguf_fallback", False):
            weight = layer.weight.to(dtype=x.dtype)
            out = x @ weight.T
            if bias is not None:
                out.add_(bias.to(dtype=out.dtype))
            return out

        # GGUF quantizes dense rows. Even a 2D input can have gaps, e.g.
        # the latent slice of an MLA cache row also containing RoPE keys.
        if x.ndim == 2:
            return self._apply_2d(layer, x.contiguous(), bias)
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        out = self._apply_2d(layer, flat, bias)
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def _apply_2d(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        shard_id = getattr(layer.qweight, "shard_id", [])

        qkv_sizes = getattr(layer.qweight, "gguf_qkv_sizes", None)
        if qkv_sizes is not None:
            out = torch.ops.vllm._gguf_q8_qkv(x, layer.qweight, qkv_sizes)
        elif shard_id:
            full_mmvq = getattr(layer, "_gguf_full_shard_mmvq", None)
            if full_mmvq is not None:
                # Keep batch-dependent MMVQ/MMQ selection inside the custom
                # op. Tracing the Python small-batch branch during prefill
                # otherwise leaves separate shard calls in the decode graph.
                qweight, qweight_type, _ = full_mmvq
                out = _fused_mul_mat_gguf_cached_mmvq(
                    x, qweight, qweight_type, layer, "_gguf_full_mmvq_quant_x"
                )
                if bias is not None:
                    out.add_(bias)
                return out
            collected = _collect_gguf_linear_shards(layer)
            assert collected is not None
            qweights, qweight_types = collected
            if ENABLE_GGUF_SHARED_ACTIVATION:
                out = fused_mul_mat_gguf_sharded_mmvq(x, qweights, qweight_types)
                if bias is not None:
                    out.add_(bias)
                return out
            mmvq_max_batch = getattr(layer, "_gguf_sharded_mmvq_max_batch", None)
            can_share_mmvq = (
                x.shape[0] > 0
                and mmvq_max_batch is not None
                and x.shape[0] <= mmvq_max_batch
            )
            if mmvq_max_batch is None:
                can_share_mmvq = _can_share_mmvq_activation(x, qweights, qweight_types)
            if can_share_mmvq:
                coalesced = getattr(layer, "_gguf_coalesced_shards", None)
                if coalesced is not None and x.shape[0] <= coalesced[2]:
                    qweights, qweight_types = coalesced[0], coalesced[1]
                    profile_path = "sharded_coalesced_mmvq"
                else:
                    profile_path = "sharded_mmvq"
                if ENABLE_GGUF_LINEAR_PROFILE:
                    _gguf_linear_profile_hit(profile_path, x, qweights, qweight_types)
                out = _fused_mul_mat_gguf_sharded_cached_mmvq(
                    x,
                    qweights,
                    qweight_types,
                    layer,
                    "_gguf_sharded_mmvq_quant_x",
                )
            else:
                if ENABLE_GGUF_LINEAR_PROFILE:
                    _gguf_linear_profile_hit(
                        "sharded_cat_fallback", x, qweights, qweight_types
                    )
                result = [
                    fused_mul_mat_gguf(x, shard, qweight_type)
                    for shard, qweight_type in zip(qweights, qweight_types)
                ]
                out = torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            qweight_type = layer.qweight_type.weight_type
            out = _fused_mul_mat_gguf_cached_mmvq(
                x, qweight, qweight_type, layer, "_gguf_single_mmvq_quant_x"
            )
        if bias is not None:
            out.add_(bias)
        return out


def load_gguf_row_shard(layer: LinearBase, weight: torch.Tensor) -> torch.Tensor:
    """Decode the enclosing blocks once if a TP boundary cuts a packed row."""
    kind = layer.qweight_type.weight_type
    width = layer.input_size // layer.tp_size
    block, stride = gguf.GGML_QUANT_SIZES[kind]
    if kind in UNQUANTIZED_TYPES or width % block == 0:
        return weight
    start = layer.tp_rank * width
    first = start // block
    end = (start + width + block - 1) // block
    packed = weight[:, first * stride : end * stride].contiguous()
    dense = _dequantize_gguf_weight(
        packed.to(layer.qweight.device), kind, layer.params_dtype
    )
    dense_type = {
        torch.float16: WeightType.F16,
        torch.bfloat16: WeightType.BF16,
        torch.float32: WeightType.F32,
    }[layer.params_dtype]
    layer.qweight_type.weight_type = int(dense_type)
    layer.qweight_type.data.fill_(dense_type)
    return dense.narrow(1, start % block, width).contiguous()


def load_gguf_expert_weight(
    layer: RoutedExperts, param: Parameter, weight: torch.Tensor, shard_id: str
) -> None:
    from .gguf_sharding import expert_shard, gguf_layer_index

    config = layer.moe_config
    parallel = config.moe_parallel_config
    width = config.intermediate_size
    down_type = layer.w2_qweight_type.weight_type
    if shard_id not in ("w1", "w2", "w3") or weight.ndim != 3:
        raise ValueError(f"Invalid GGUF expert stack {shard_id}: {weight.shape}")
    if weight.shape[0] != config.num_experts or (
        down_type is None and (shard_id == "w2" or parallel.tp_size > 1)
    ):
        raise ValueError(
            f"Missing GGUF experts or down encoding for {layer.layer_name}"
        )
    # An unsharded gate/up can arrive before down's type in streaming loaders.
    # F32 has a one-element block and only the complete row range is used.
    plan = expert_shard(
        width,
        config.num_experts,
        down_type or WeightType.F32,
        parallel.ep_size if parallel.use_ep else parallel.tp_size,
        parallel.ep_rank if parallel.use_ep else parallel.tp_rank,
        gguf_layer_index(layer.layer_name),
        ep=parallel.use_ep,
        round_robin=parallel.use_ep
        and layer.expert_placement_strategy == "round_robin",
    )
    if shard_id == "w2" and down_type in UNQUANTIZED_TYPES:
        # Dense tensors are indexed in elements, packed tensors in bytes.
        if weight.size(2) != width:
            raise ValueError(f"Invalid dense down width for {layer.layer_name}")
        source = weight[plan.experts, :, plan.rows]
    elif shard_id == "w2":
        block, stride = gguf.GGML_QUANT_SIZES[down_type]
        if weight.size(2) != width // block * stride:
            raise ValueError(f"Invalid packed down width for {layer.layer_name}")
        source = weight[plan.experts, :, plan.down_bytes]
    else:
        if weight.size(1) != width:
            raise ValueError(f"Invalid {shard_id} width for {layer.layer_name}")
        source = weight[plan.experts, plan.rows, :]
    if isinstance(param, UninitializedParameter):
        shape = list(source.shape)
        if shard_id != "w2":
            shape[1] *= 2
        dtype = layer.params_dtype if source.is_floating_point() else source.dtype
        param.materialize(shape, dtype=dtype)
        param.tensor_shape = (
            plan.local_experts,
            plan.local_width * (1 if shard_id == "w2" else 2),
            config.hidden_dim,
        )
        layer.intermediate_size_per_partition = plan.local_width
        config.intermediate_size_per_partition = plan.local_width
        config.intermediate_size_per_partition_unpadded = plan.local_width
        if plan.whole_experts and not parallel.use_ep and shard_id == "w2":
            mapping = torch.full(
                (config.num_experts,), -1, dtype=torch.int32, device=param.device
            )
            mapping[plan.experts] = torch.arange(
                plan.local_experts, device=param.device, dtype=mapping.dtype
            )
            layer.register_buffer("gguf_expert_map", mapping, persistent=False)
    destination = param.data
    if shard_id != "w2":
        destination = destination.chunk(2, dim=1)[int(shard_id == "w3")]
    if destination.shape != source.shape:
        raise ValueError(f"Inconsistent GGUF {shard_id} shape for {layer.layer_name}")
    copy_weight_(destination, source)


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF.

    Args:
        quant_config: The GGUF quantization config.

    """

    def __init__(
        self,
        quant_config: GGUFConfig,
        moe: FusedMoEConfig,
    ):
        super().__init__(moe)
        self.quant_config = quant_config
        vllm_config = get_current_vllm_config_or_none()
        self._expert_cache_default = use_gfx906_gguf_expert_cache(vllm_config)
        self._expert_cache_auto_staging = (
            self._expert_cache_default
            and vllm_config is not None
            and vllm_config.speculative_config is not None
            and vllm_config.speculative_config.method == "mtp"
            and vllm_config.num_speculative_tokens == 2
            and vllm_config.model_config is not None
            and vllm_config.model_config.hf_text_config.model_type
            in ("qwen4_exp", "qwen4_exp_text")
        )
        self._expert_cache_decode_tokens = 1
        if vllm_config is not None:
            self._expert_cache_decode_tokens = (
                vllm_config.scheduler_config.max_num_seqs
                * (1 + vllm_config.num_speculative_tokens)
            )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        # gate up proj
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        # gate down proj
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": None, "ignore_warning": True},
        )

        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return None

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None",
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        # Post-#41184 contract: expert selection (select_experts) runs in the
        # MoERunner router; this method only executes the routed experts.
        # Shared experts are computed by the runner via `shared_experts`.
        # The SiLU-fused decode shortcuts below are selected by activation
        # string, so non-SiLU models take the unfused act() paths.
        _MOE_ACTIVATION_TO_GGUF = {
            MoEActivation.SILU: "silu",
            MoEActivation.GELU_TANH: "gelu_tanh",
        }
        activation = _MOE_ACTIVATION_TO_GGUF.get(self.moe.activation)
        assert activation is not None, (
            f"Unsupported MoE activation: {self.moe.activation}"
        )
        if layer.w2_qweight.size(0) == 0:
            return torch.zeros_like(x)
        mapping = getattr(layer, "gguf_expert_map", layer.expert_map)
        if mapping is not None:
            # MMVQ zeros negative routes and MMQ excludes them during alignment.
            # Preserve padding instead of routing remote rows to local expert 0.
            local = mapping[topk_ids.clamp_min(0).long()]
            topk_ids = local.masked_fill(topk_ids < 0, -1)
        execute = fused_moe_gguf if torch.compiler.is_compiling() else _fused_moe_gguf
        return execute(
            x,
            layer.w13_qweight,
            layer.w2_qweight,
            topk_weights,
            topk_ids,
            layer.w13_qweight_type.weight_type,
            layer.w2_qweight_type.weight_type,
            activation,
            getattr(layer.w13_qweight, "_vllm_is_uva_offloaded", False),
            getattr(layer.w2_qweight, "_vllm_is_uva_offloaded", False),
            self._expert_cache_default,
            self._expert_cache_decode_tokens,
            self._expert_cache_auto_staging,
        )


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF.

    Args:
        quant_config: The GGUF quantization config.

    """

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]

        return apply_gguf_embedding(
            x, qweight, qweight_type, hidden_size, dtype=self.params_dtype
        )


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]
    _cpu_offload: (
        tuple[
            Callable[[Parameter], bool],
            Callable[[Sequence[int], torch.device, torch.dtype], torch.Tensor | None]
            | None,
        ]
        | None
    ) = None

    def defer_cpu_offload(
        self,
        callback: Callable[[Parameter], bool],
        allocate: Callable[
            [Sequence[int], torch.device, torch.dtype], torch.Tensor | None
        ]
        | None = None,
    ) -> None:
        self._cpu_offload = callback, allocate

    def materialize(self, shape, device=None, dtype=None) -> None:
        placement = self._cpu_offload
        if placement is None:
            super().materialize(shape, device=device, dtype=dtype)
            return
        del self._cpu_offload
        callback, allocate = placement
        if allocate is not None:
            view = allocate(
                shape,
                torch.device(device) if device is not None else self.device,
                dtype if dtype is not None else self.dtype,
            )
            if view is not None:
                self.data = view
                self._vllm_is_uva_offloaded = True
                self.__class__ = self.cls_to_become
                return
        super().materialize(shape, device=device, dtype=dtype)
        callback(self)
