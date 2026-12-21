# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, shared staging for UVA-backed GGUF expert matrices."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
        GGUFMoEExpertCache,
    )

logger = init_logger(__name__)
MIN_STAGING_TOKENS = 32


@triton.jit
def _stage_resident_experts(
    sources,
    routes,
    output,
    EXPERT_BYTES: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    COMPACT: tl.constexpr,
    BLOCK: tl.constexpr,
    active_count=None,
):
    expert = tl.program_id(1)
    COPY_BYTES: tl.constexpr = 4 if ALIGNMENT >= 4 else 1
    COPY_TYPE: tl.constexpr = tl.uint32 if COPY_BYTES == 4 else tl.uint8
    EXPERT_ELEMENTS: tl.constexpr = EXPERT_BYTES // COPY_BYTES
    destination = output.to(tl.pointer_type(COPY_TYPE))
    if active_count is None or expert < tl.load(active_count):
        source_expert = tl.load(routes + expert) if COMPACT else expert
        address = tl.multiple_of(tl.load(sources + source_expert), ALIGNMENT)
        source = address.to(tl.pointer_type(COPY_TYPE))
        for start in range(
            tl.program_id(0) * BLOCK, EXPERT_ELEMENTS, tl.num_programs(0) * BLOCK
        ):
            offsets = start + tl.arange(0, BLOCK)
            valid = offsets < EXPERT_ELEMENTS
            values = tl.load(source + offsets, valid, other=0)
            tl.store(destination + expert * EXPERT_ELEMENTS + offsets, values, valid)


def gfx906_gguf_expert_graph_fallback(model, parallel, scheduler, spec) -> str | None:
    """Explain why resident experts cannot be refreshed before graph replay."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return "requires ROCm"
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906():
        return "requires gfx906"
    if not envs.VLLM_GGUF_MOE_EXPERT_GRAPH:
        return "expert graphs disabled"
    if os.getenv("VLLM_GGUF_MOE_EXPERT_CACHE", "1") != "1":
        return "expert cache disabled"
    if model is None or model.quantization != "gguf" or model.dtype != torch.float16:
        return "requires GGUF with FP16 computation"
    if model.enforce_eager:
        return "eager execution requested"
    if model.hf_text_config.model_type not in ("qwen4_exp", "qwen4_exp_text"):
        return "requires Qwen4Exp"
    if spec is not None:
        if spec.method != "mtp" or spec.num_speculative_tokens != 2:
            return "requires two MTP draft tokens"
        if scheduler.max_num_seqs != 1:
            return "MTP requires max_num_seqs=1"
    if parallel.enable_elastic_ep:
        return "changing expert placement invalidates captured pointers"
    if parallel.use_ubatching:
        return "microbatching enabled"
    return None


def supports_gfx906_gguf_expert_graph(model, parallel, scheduler, spec) -> bool:
    return gfx906_gguf_expert_graph_fallback(model, parallel, scheduler, spec) is None


def use_gfx906_gguf_expert_graph(config) -> bool:
    from vllm.config import CompilationMode, CUDAGraphMode

    compilation = config.compilation_config
    return (
        supports_gfx906_gguf_expert_graph(
            config.model_config,
            config.parallel_config,
            config.scheduler_config,
            config.speculative_config,
        )
        and compilation.mode == CompilationMode.NONE
        and compilation.cudagraph_mode
        in (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY)
    )


def use_gfx906_gguf_expert_cache(config) -> bool:
    """Packed expert pointers and route observations share one execution stream."""
    if config is None:
        return False
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    model = config.model_config
    if model is None:
        return False
    if (
        model.quantization != "gguf"
        or model.dtype != torch.float16
        or not (model.enforce_eager or use_gfx906_gguf_expert_graph(config))
        or config.parallel_config.use_ubatching
    ):
        return False
    from vllm.platforms.rocm import on_gfx906

    return on_gfx906()


def use_gfx906_qwen4exp_decode_defaults(config) -> bool:
    return use_gfx906_gguf_expert_cache(
        config
    ) and config.model_config.hf_text_config.model_type in (
        "qwen4_exp",
        "qwen4_exp_text",
    )


class GGUFMoEStaging:
    def __init__(self, device: torch.device, max_bytes: int):
        self.device = device
        self.max_bytes = max_bytes
        self.buffer: torch.Tensor | None = None
        self.lock = Lock()
        self.done: torch.cuda.Event | None = None
        self.generation = 0
        self._route_ids: torch.Tensor | None = None
        self._route_index: torch.Tensor | None = None
        self._route_count = 0
        self._resident_sources: dict[int, tuple[torch.Tensor, int]] = {}
        self._scratch_bytes = 0

    @contextmanager
    def lease(
        self,
        topk_ids: torch.Tensor | None = None,
        expert_count: int | None = None,
        compact: bool = False,
        cache: "GGUFMoEExpertCache | None" = None,
        scratch_bytes: int = 0,
    ) -> Iterator["GGUFMoEStaging"]:
        # Keep enqueueing atomic across streams. The event protects the buffer
        # until its last consumer, not just its last copy, has finished.
        with self.lock:
            stream = torch.cuda.current_stream(self.device)
            if self.done is not None:
                stream.wait_event(self.done)
            self._route_ids = None
            self._route_index = None
            self._route_count = 0
            if compact and topk_ids is not None and expert_count is not None:
                route_ids, route_index = torch.unique(
                    topk_ids.reshape(-1), sorted=True, return_inverse=True
                )
                # A nearly dense route does not save enough transfer to pay for
                # the unique/remap work and the compact kernel indexing.
                if route_ids.numel() * 4 < expert_count * 3:
                    # Stage a valid row for the sentinel slot and keep it
                    # masked in the routes consumed by the kernels.
                    self._route_ids = route_ids.clamp_min(0)
                    self._route_index = (
                        route_index.to(topk_ids.dtype)
                        .view_as(topk_ids)
                        .masked_fill(topk_ids < 0, -1)
                    )
                    self._route_count = route_ids.numel()
                    # Both compact projections have one packed row per expert.
                    scratch_bytes = (scratch_bytes // expert_count) * self._route_count
            if scratch_bytes and not self._ensure_capacity(scratch_bytes):
                # UVA fallback must use original expert IDs, not compact IDs
                # indexing a matrix we could not stage.
                self._route_ids = None
                self._route_index = None
                self._route_count = 0
                scratch_bytes = 0
            sources = (
                cache.prepare_staging(scratch_bytes)
                if cache is not None and cache.pool is self
                else None
            )
            if sources is None:
                self.generation += 1
            self._resident_sources = sources or {}
            self._scratch_bytes = scratch_bytes
            try:
                yield self
            finally:
                if self.buffer is not None:
                    if self.done is None:
                        self.done = torch.cuda.Event()
                    self.done.record(stream)
                self._route_ids = None
                self._route_index = None
                self._route_count = 0
                self._resident_sources = {}
                self._scratch_bytes = 0

    def can_compact(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_offloaded: bool,
        w2_offloaded: bool,
    ) -> bool:
        return all(
            offloaded
            and weight.is_contiguous()
            and weight.numel() * weight.element_size() <= self.max_bytes
            for weight, offloaded in ((w1, w1_offloaded), (w2, w2_offloaded))
        )

    def remap_topk_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if self._route_index is None:
            return topk_ids
        return self._route_index

    def effective_expert_count(self, default: int) -> int:
        return self._route_count or default

    def scratch_after(
        self, weight: torch.Tensor, offloaded: bool, size: int
    ) -> torch.Tensor | None:
        """Borrow only the staging prefix already vacated by the previous GEMM."""
        if self.buffer is None or not 0 < size <= self._scratch_bytes:
            return None
        offset = 0
        if offloaded:
            experts = self.effective_expert_count(weight.shape[0])
            offset = (experts * weight[0].nbytes + 255) // 256 * 256
        if offset + size > self._scratch_bytes:
            return None
        return self.buffer[offset : offset + size]

    def _ensure_capacity(self, size: int) -> bool:
        """Allocate only the current lease's matrix capacity, within the limit."""
        if not 0 < size <= self.max_bytes:
            return False
        current = self.buffer.numel() if self.buffer is not None else 0
        if size <= current:
            return True
        alignment = 64 << 20
        target = min(self.max_bytes, (size + alignment - 1) // alignment * alignment)
        try:
            buffer = torch.empty(target, dtype=torch.uint8, device=self.device)
        except torch.cuda.OutOfMemoryError:
            self.max_bytes = current
            logger.warning_once(
                "Insufficient memory to grow GGUF MoE prefill staging; "
                "retaining its current capacity and using UVA for larger matrices."
            )
            return False
        if self.buffer is not None:
            # The lease waited on the last consumer. Keep the old allocation
            # alive until that wait has completed even when streams differ.
            self.buffer.record_stream(torch.cuda.current_stream(self.device))
        self.buffer = buffer
        self.generation += 1
        self._resident_sources = {}
        self._scratch_bytes = 0
        return True

    def stage(self, weight: torch.Tensor, offloaded: bool) -> torch.Tensor:
        size = weight.numel() * weight.element_size()
        if not offloaded or not weight.is_contiguous() or size > self.max_bytes:
            return weight
        if self._route_ids is not None:
            row_shape = weight.shape[1:]
            size = self._route_count * weight[0].numel() * weight.element_size()
        if not self._ensure_capacity(size):
            return weight
        buffer = self.buffer
        assert buffer is not None
        if self._route_ids is not None:
            staged = (
                buffer[:size].view(weight.dtype).view((self._route_count, *row_shape))
            )
        else:
            staged = buffer[:size].view(weight.dtype).view(weight.shape)
        if self._scratch_bytes and size > self._scratch_bytes:
            # Discard protected pointers before writing past the declared prefix.
            self.generation += 1
            self._resident_sources = {}
            self._scratch_bytes = 0
        source = self._resident_sources.get(weight.data_ptr())
        if source is not None:
            pointers, alignment = source
            expert_bytes = weight[0].numel() * weight.element_size()
            _stage_resident_experts[(1, staged.shape[0])](
                pointers,
                self._route_ids,
                staged,
                EXPERT_BYTES=expert_bytes,
                ALIGNMENT=alignment,
                COMPACT=self._route_ids is not None,
                BLOCK=256,
            )
        elif self._route_ids is not None:
            torch.index_select(weight, 0, self._route_ids, out=staged)
        else:
            staged.copy_(weight, non_blocking=True)
        return staged


_STAGING: dict[torch.device, GGUFMoEStaging] = {}
_STAGING_LOCK = Lock()


def get_gguf_moe_staging(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_offloaded: bool,
    w2_offloaded: bool,
) -> GGUFMoEStaging | None:
    if (
        not (w1_offloaded or w2_offloaded)
        or not x.is_cuda
        or x.shape[0] < MIN_STAGING_TOKENS
        or topk_ids.numel() < 2 * w1.shape[0]
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    with _STAGING_LOCK:
        if x.device not in _STAGING:
            max_bytes = (
                max(0, int(os.getenv("VLLM_GGUF_MOE_PREFILL_STAGING_MB", "512")))
                * 1024**2
            )
            _STAGING[x.device] = GGUFMoEStaging(x.device, max_bytes)
        staging = _STAGING[x.device]
    if not any(
        offloaded
        and weight.is_contiguous()
        and weight.numel() * weight.element_size() <= staging.max_bytes
        for weight, offloaded in [(w1, w1_offloaded), (w2, w2_offloaded)]
    ):
        return None
    return staging
