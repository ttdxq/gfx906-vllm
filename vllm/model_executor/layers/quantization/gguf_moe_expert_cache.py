# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed expert residency using the idle prefill staging allocation.

Enabled by default for eager FP16 GGUF MoE on gfx906 without microbatching,
and small Qwen4Exp FULL decode graphs.
Override with VLLM_GGUF_MOE_EXPERT_CACHE=0 or 1. An explicit
VLLM_GGUF_MOE_PREFILL_STAGING_MB caps residency capacity; otherwise eligible
workers can grow the shared allocation within profiled memory headroom.
VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH caps the refresh backoff (256 decode
steps by default). Each refresh spreads packed expert copies across steps.
"""

import heapq
import os
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import gcd

import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.gguf_moe_staging import (
    _STAGING,
    GGUFMoEStaging,
    _stage_resident_experts,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_REFRESH_BYTES_PER_STEP = 128 << 20
_DECODE_MISS_MAX_ROUTES = 64
_DECODE_MISS_MAX_EXPERTS = 2048


class GGUFResidentWorkspace(torch.nn.Module, WeightReloadValidator):
    """Loan a consumed gate/up matrix until the end of a target forward."""

    def __init__(self, weight: torch.Tensor, backup: torch.Tensor):
        super().__init__()
        self.storage = weight.detach().view(-1)[: backup.numel()]
        self.backup = backup
        self.used = 0
        self.stream: torch.cuda.Stream | torch.cpu.Stream | None = None
        self.active = False
        self.backup_valid = True

    def install(self, model: torch.nn.Module) -> None:
        model.add_module("gguf_resident_workspace", self)
        model.register_forward_pre_hook(self.begin)
        model.register_forward_hook(self.finish, always_call=True)

    def validate_weight_reload(self) -> None:
        if self.active:
            raise RuntimeError("Cannot reload GGUF expert weights during a forward")
        self.backup_valid = False
        # A restore may still be queued on the previous model stream.
        if self.stream is not None and self.storage.is_cuda:
            self.stream.synchronize()
        self.stream = None

    def process_weights_after_loading(self) -> None:
        # A failed or partial reload leaves borrowing disabled until finalization.
        self.backup.copy_(self.storage)
        self.backup_valid = True

    def begin(self, module, args) -> None:
        if not self.backup_valid or not is_forward_context_available():
            return
        context = get_forward_context()
        if (
            context.is_decode
            or context.cudagraph_runtime_mode != CUDAGraphMode.NONE
            or (self.storage.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            return
        device = self.storage.device
        stream = torch.get_device_module(device).current_stream(device)
        if self.stream is not None and stream != self.stream:
            return
        self.stream = stream
        self.active = True
        context.additional_kwargs["gguf_resident_workspace"] = self

    def borrow(self, w1: torch.Tensor, size: int) -> torch.Tensor | None:
        # The first call follows the donor's gate/up kernel on the model stream.
        if not self.used and w1.data_ptr() != self.storage.data_ptr():
            return None
        if not self.active or size > self.storage.nbytes:
            return None
        if self.stream != torch.get_device_module(w1.device).current_stream(w1.device):
            return None
        self.used = max(self.used, size)
        return self.storage[:size]

    def finish(self, module, args, output) -> None:
        if not self.active:
            return
        if is_forward_context_available():
            kwargs = get_forward_context().additional_kwargs
            if kwargs.get("gguf_resident_workspace") is self:
                del kwargs["gguf_resident_workspace"]
        if self.used:
            assert self.stream is not None
            with torch.get_device_module(self.storage.device).stream(self.stream):
                self.storage[: self.used].copy_(
                    self.backup[: self.used], non_blocking=True
                )
            self.used = 0
        self.active = False


def install_gguf_resident_workspace(model: torch.nn.Module, config) -> None:
    """Use one bounded host backup for sequential, fully resident GGUF experts."""
    if os.getenv("VLLM_GGUF_MOE_RESIDENT_WORKSPACE", "0") != "1":
        return

    from vllm.model_executor.offloader.host_staging import (
        host_staging_available,
        stage_weight,
    )
    from vllm.platforms import current_platform

    text = config.model_config.hf_text_config
    parallel = config.parallel_config
    if (
        not current_platform.is_rocm()
        or text.model_type not in ("qwen4_exp", "qwen4_exp_text")
        or config.model_config.dtype != torch.float16
        or config.model_config.enable_sleep_mode
        or config.weight_transfer_config is not None
        or parallel.world_size != 1
        or parallel.use_ubatching
        or parallel.enable_elastic_ep
        or config.scheduler_config.max_num_seqs != 1
        or config.offload_config.uva.cpu_offload_gb
        or config.offload_config.prefetch.offload_group_size
        or not hasattr(torch.ops._C, "ggml_moe_a8_out")
    ):
        return
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906() or not host_staging_available():
        return
    weights = [
        p for name, p in model.named_parameters() if name.endswith(".w13_qweight")
    ]
    if len(weights) < 2:
        return
    donor = weights[0]
    if (
        not donor.is_cuda
        or donor.dtype != torch.uint8
        or not donor.is_contiguous()
        or donor.nbytes != donor.untyped_storage().nbytes()
        or getattr(donor, "_vllm_is_uva_offloaded", False)
    ):
        return
    max_tokens = config.scheduler_config.max_num_batched_tokens
    size = min(
        donor.nbytes,
        256 << 20,
        max_tokens * text.num_experts_per_tok * text.hidden_size * 2,
    )
    staged = stage_weight(donor.detach().view(-1)[:size])
    if staged is None:
        return
    GGUFResidentWorkspace(donor, staged[0]).install(model)
    logger.info("GGUF resident expert workspace up to %.1f MiB", size / 2**20)


def _cache_growth_target(
    current: int,
    total_weights: int,
    available_bytes: int,
    free_bytes: int,
    *,
    capacity_limit: int | None = None,
) -> int:
    # The entire new buffer must fit while the old allocation is still live.
    target = min(total_weights, current + max(0, available_bytes), max(0, free_bytes))
    if capacity_limit is not None:
        target = min(target, capacity_limit)
    alignment = 64 << 20
    return max(current, target // alignment * alignment)


def _allocate_slots(
    rates: list[list[float]],
    pair_bytes: list[int],
    budget: int,
    current: list[int],
    horizon: int | None,
) -> list[int]:
    """Maximize saved reads, charging for relocation over a refresh horizon."""
    ordered = [sorted(values, reverse=True) for values in rates]
    best = current
    best_gain = 0.0
    # Value per resident byte is the route frequency. Also try absolute
    # saved bytes when indivisible experts have different packed sizes.
    for absolute_bytes in (False, True) if len(set(pair_bytes)) > 1 else (False,):
        candidate = [0] * len(rates)
        remaining = budget
        queue = [
            (-values[0] * (size if absolute_bytes else 1), i, 0)
            for i, (values, size) in enumerate(zip(ordered, pair_bytes))
            if values
        ]
        heapq.heapify(queue)
        while queue:
            score, i, n = heapq.heappop(queue)
            if score >= 0 or pair_bytes[i] > remaining:
                continue
            candidate[i] += 1
            remaining -= pair_bytes[i]
            n += 1
            if n < len(ordered[i]):
                score = -ordered[i][n] * (pair_bytes[i] if absolute_bytes else 1)
                heapq.heappush(queue, (score, i, n))
        gain = sum(
            (sum(values[:new]) - sum(values[:old]))
            * size
            * (horizon if horizon is not None else 1)
            for values, new, old, size in zip(ordered, candidate, current, pair_bytes)
        )
        net_gain = gain
        if horizon is not None:
            old_offset = new_offset = moved_bytes = 0
            for old, new, size in zip(current, candidate, pair_bytes):
                if old != new or old_offset != new_offset:
                    moved_bytes += new * size
                old_offset += old * size
                new_offset += new * size
            net_gain -= moved_bytes
        if net_gain > best_gain:
            best, best_gain = candidate, net_gain
    return best


def estimate_saved_read_fraction(
    rates: list[list[float]], pair_bytes: list[int], capacity: int
) -> float | None:
    """Estimate the share of packed host reads that this capacity can cover."""
    total = sum(sum(values) * size for values, size in zip(rates, pair_bytes))
    if total <= 0:
        return None
    slots = _allocate_slots(rates, pair_bytes, capacity, [0] * len(rates), None)
    saved = sum(
        sum(heapq.nlargest(count, values)) * size
        for values, size, count in zip(rates, pair_bytes, slots)
    )
    return min(1.0, saved / total)


@triton.jit
def _observe_routes(
    ids,
    counts,
    resident,
    stats,
    N: tl.constexpr,
    PAIR_BYTES: tl.constexpr,
    DECODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    experts = tl.load(ids + offsets, valid, other=0)
    valid = valid & (experts >= 0)
    tl.atomic_add(counts + experts, 1.0, valid, sem="relaxed")
    if DECODE:
        hit = tl.load(resident + experts, valid, other=0)
        routes = tl.sum(valid.to(tl.int32), 0).to(tl.int64)
        hits = tl.sum((hit & valid).to(tl.int32), 0).to(tl.int64)
        tl.atomic_add(stats, routes, sem="relaxed")
        tl.atomic_add(stats + 1, hits, sem="relaxed")
        tl.atomic_add(stats + 2, (routes - hits) * PAIR_BYTES, sem="relaxed")


@dataclass
class ExpertCacheEntry:
    weights: tuple[torch.Tensor, torch.Tensor]
    counts: torch.Tensor
    resident: torch.Tensor
    stats: torch.Tensor
    pointers: tuple[torch.Tensor, torch.Tensor]
    expert_slots: torch.Tensor
    offloaded: tuple[bool, bool] = (True, True)
    slots: int = 0
    layout: tuple[int, int] | None = None
    slot_experts: torch.Tensor | None = None
    pending: torch.Tensor | None = None
    routes_per_token: int = 1

    @property
    def pair_bytes(self) -> int:
        return sum(
            w[0].numel() * w.element_size()
            for w, offloaded in zip(self.weights, self.offloaded)
            if offloaded
        )


@triton.jit
def _plan_decode_misses(
    ids,
    resident,
    source1,
    source2,
    pointers1,
    pointers2,
    scratch1,
    scratch2,
    misses,
    miss_count,
    NUM_ROUTES: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BYTES1: tl.constexpr,
    BYTES2: tl.constexpr,
    ROUTES: tl.constexpr,
    EXPERTS: tl.constexpr,
):
    r = tl.arange(0, ROUTES)
    e = tl.arange(0, EXPERTS)
    ids = tl.load(ids + r, r < NUM_ROUTES, other=-1)
    selected = tl.histogram(ids, EXPERTS) != 0
    valid = e < NUM_EXPERTS
    missing = valid & selected & ~tl.load(resident + e, valid, other=False)
    slot = tl.cumsum(missing.to(tl.int32), 0) - 1
    tl.store(misses + slot, e, missing)
    tl.store(miss_count, tl.sum(missing.to(tl.int32), 0))
    if BYTES1:
        original = tl.load(source1 + e, valid, other=0)
        staged = scratch1.to(tl.int64) + slot.to(tl.int64) * BYTES1
        tl.store(pointers1 + e, tl.where(missing, staged, original), valid)
    if BYTES2:
        original = tl.load(source2 + e, valid, other=0)
        staged = scratch2.to(tl.int64) + slot.to(tl.int64) * BYTES2
        tl.store(pointers2 + e, tl.where(missing, staged, original), valid)


@triton.jit
def _invalidate_staging_prefix(
    resident,
    slots,
    pointers1,
    pointers2,
    base1,
    base2,
    scratch_end,
    EXPERTS: tl.constexpr,
    BYTES1: tl.constexpr,
    BYTES2: tl.constexpr,
    OFFLOAD1: tl.constexpr,
    OFFLOAD2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    experts = tl.arange(0, BLOCK)
    valid = experts < EXPERTS
    live = tl.load(resident + experts, valid, other=False)
    p1 = tl.load(pointers1 + experts, valid, other=0)
    p2 = tl.load(pointers2 + experts, valid, other=0)
    lost = (
        valid
        & live
        & ((OFFLOAD1 & (p1 < scratch_end)) | (OFFLOAD2 & (p2 < scratch_end)))
    )
    tl.store(resident + experts, False, lost)
    tl.store(slots + experts, -1, lost)
    tl.store(pointers1 + experts, base1 + experts.to(tl.int64) * BYTES1, lost)
    tl.store(pointers2 + experts, base2 + experts.to(tl.int64) * BYTES2, lost)


@triton.jit(do_not_specialize=["SLOTS", "PAIR_BYTES", "REUSE"])
def _plan_cache_update(
    selected,
    resident,
    slot_experts,
    old_slots,
    new_slots,
    pending,
    stats,
    SLOTS,
    PAIR_BYTES,
    REUSE,
    BLOCK: tl.constexpr,
):
    slots = tl.arange(0, BLOCK)
    valid = slots < SLOTS
    experts = tl.load(selected + slots, valid, other=0).to(tl.int32)
    if REUSE:
        previous = tl.load(slot_experts + slots, valid, other=0)
        keep = (
            valid
            & tl.load(resident + previous, valid, other=0)
            & (tl.load(old_slots + previous, valid, other=-1) == slots)
        )
        fresh = valid & (tl.load(old_slots + experts, valid, other=-1) < 0)
    else:
        previous = tl.full((BLOCK,), 0, tl.int32)
        keep = tl.full((BLOCK,), False, tl.int1)
        fresh = valid

    # Match newly selected experts to vacated slots without moving survivors.
    fresh_indices = tl.sort(tl.where(fresh, slots, BLOCK), descending=False)
    vacant = valid & ~keep
    vacant_index = tl.cumsum(vacant.to(tl.int32)) - 1
    selected_index = tl.gather(fresh_indices, tl.maximum(vacant_index, 0), 0)
    incoming = tl.gather(experts, tl.minimum(selected_index, BLOCK - 1), 0)
    current = tl.where(keep, previous, incoming)
    tl.store(slot_experts + slots, current, valid)
    tl.store(new_slots + current, slots, valid)
    tl.store(pending + vacant_index, incoming, vacant)
    tl.store(pending + SLOTS + vacant_index, slots, vacant)
    count = tl.sum(fresh.to(tl.int32), 0)
    tl.store(pending + 2 * SLOTS, count)
    copied_bytes = count.to(tl.int64) * PAIR_BYTES
    tl.store(stats + 3, tl.load(stats + 3) + copied_bytes)


@triton.jit(do_not_specialize=["SLOTS"])
def _copy_pending_experts(
    weight,
    cached,
    pending,
    SLOTS,
    EXPERT_ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    elements = tl.load(pending + 2 * SLOTS).to(tl.int64) * EXPERT_ELEMENTS
    for start in range(tl.program_id(0) * BLOCK, elements, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        valid = offsets < elements
        item = offsets // EXPERT_ELEMENTS
        within = offsets % EXPERT_ELEMENTS
        expert = tl.load(pending + item, valid, other=0).to(tl.int64)
        slot = tl.load(pending + SLOTS + item, valid, other=0).to(tl.int64)
        value = tl.load(weight + expert * EXPERT_ELEMENTS + within, valid, other=0)
        tl.store(cached + slot * EXPERT_ELEMENTS + within, value, valid)


@triton.jit
def _publish_expert_pointers(
    slots,
    pointers1,
    pointers2,
    weight1,
    weight2,
    cached1,
    cached2,
    EXPERTS: tl.constexpr,
    BYTES1: tl.constexpr,
    BYTES2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.arange(0, BLOCK).to(tl.int64)
    valid = expert < EXPERTS
    slot = tl.load(slots + expert, valid, other=-1).to(tl.int64)
    if BYTES1:
        host = weight1.to(tl.int64) + expert * BYTES1
        device = cached1.to(tl.int64) + slot * BYTES1
        tl.store(pointers1 + expert, tl.where(slot >= 0, device, host), valid)
    if BYTES2:
        host = weight2.to(tl.int64) + expert * BYTES2
        device = cached2.to(tl.int64) + slot * BYTES2
        tl.store(pointers2 + expert, tl.where(slot >= 0, device, host), valid)


class GGUFMoEExpertCache:
    """One execution stream owns the shared staging/cache storage on this device.

    Prefill invalidates residents covered by its staging prefix. Decode uses
    prefill routes to seed residency and updates it as decode routes accumulate.
    Refresh retains selected residents and limits incoming copies per step.
    """

    def __init__(self, device: torch.device, pool: GGUFMoEStaging):
        self.device = device
        self.pool = pool
        self.entries: dict[tuple[int, int], ExpertCacheEntry] = {}
        self._offloaded_weight_bytes = 0
        self.phase = "prefill"
        self.ready = False
        self.steps = 0
        self.refreshes = 0
        self.generation = -1
        self.stream: int | None = None
        self.capturing_decode = False
        self.graph_decode_widths: set[int] = set()
        self._graph_capture_stream: torch.cuda.Stream | None = None
        self.next_refresh = 1
        self._pending_refresh: deque[
            tuple[ExpertCacheEntry, int, int, torch.Tensor | None]
        ] = deque()
        self._refresh_budget = _REFRESH_BYTES_PER_STEP
        self._copy_sample: tuple[torch.cuda.Event, torch.cuda.Event, int] | None = None
        self._decay_on_refresh = True
        self.staging_prefix = 0
        self.staging_sources: dict[int, tuple[torch.Tensor, int]] = {}
        self.async_route_snapshot = os.getenv("VLLM_GGUF_MOE_ASYNC_ROUTES", "0") == "1"
        self.fused_refresh_pointers = (
            os.getenv("VLLM_GGUF_MOE_REFRESH_POINTERS", "0") == "1"
        )
        self._route_snapshot: tuple[torch.Tensor, torch.cuda.Event] | None = None
        self.decode_scratch: list[torch.Tensor | None] = [None, None]
        self.decode_pointers: list[torch.Tensor | None] = [None, None]
        self.decode_misses: torch.Tensor | None = None
        self.decode_miss_count: torch.Tensor | None = None
        self.decode_staging_widths: set[int] = set()
        self.refresh_interval = max(
            1, int(os.getenv("VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH", "256"))
        )

    def _get_entry(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        offloaded: tuple[bool, bool],
    ) -> ExpertCacheEntry:
        key = (w1.data_ptr(), w2.data_ptr())
        if key not in self.entries:
            self.ready = False
            experts = w1.shape[0]
            self.entries[key] = ExpertCacheEntry(
                (w1, w2),
                torch.zeros(experts, device=self.device, dtype=torch.float32),
                torch.zeros(experts, device=self.device, dtype=torch.bool),
                torch.zeros(4, device=self.device, dtype=torch.int64),
                tuple(
                    torch.arange(experts, device=self.device, dtype=torch.int64)
                    * w.stride(0)
                    * w.element_size()
                    + w.data_ptr()
                    for w in (w1, w2)
                ),
                torch.full((experts,), -1, device=self.device, dtype=torch.int32),
                offloaded=offloaded,
            )
            self._offloaded_weight_bytes += experts * self.entries[key].pair_bytes
        return self.entries[key]

    def _execution_stream(self) -> torch.cuda.Stream:
        stream = torch.cuda.current_stream(self.device)
        if self.stream is None:
            self.stream = stream.cuda_stream
        if self.stream != stream.cuda_stream:
            raise RuntimeError("GGUF expert residency requires one eager model stream")
        return stream

    def can_observe_on_current_stream(self) -> bool:
        return (
            not self.graph_decode_widths
            or self.stream == torch.cuda.current_stream(self.device).cuda_stream
        )

    def _advance_decode(self, stream: torch.cuda.Stream, new_step: bool) -> None:
        first_decode = self.phase == "prefill"
        self.phase = "decode"
        if self.generation != self.pool.generation:
            self.ready = False
        if new_step:
            self.steps += 1
        if not self.ready:
            self._route_snapshot = None
            self._fill(stream, first_decode)
        elif new_step and self._pending_refresh:
            with self.pool.lock:
                self._refresh_layers()
        elif new_step and self.steps >= self.next_refresh:
            if not self.async_route_snapshot or len(self.entries) == 1:
                self._fill(stream)
            elif self._route_snapshot is not None:
                counts, done = self._route_snapshot
                if done.query():
                    self._route_snapshot = None
                    self._fill(stream, route_counts=counts)

    @staticmethod
    def _record_routes(
        entry: ExpertCacheEntry, ids: torch.Tensor, decode: bool
    ) -> None:
        _observe_routes[(triton.cdiv(ids.numel(), 256),)](
            ids,
            entry.counts,
            entry.resident,
            entry.stats,
            N=ids.numel(),
            PAIR_BYTES=entry.pair_bytes,
            DECODE=decode,
            BLOCK=256,
        )

    def _maybe_snapshot(self, stream: torch.cuda.Stream) -> None:
        if (
            self.async_route_snapshot
            and self.ready
            and self.steps + 1 >= self.next_refresh
            and self._route_snapshot is None
            and not self._pending_refresh
            and len(self.entries) > 1
        ):
            counts = self._snapshot_routes()
            host = torch.empty_like(counts, device="cpu", pin_memory=True)
            host.copy_(counts, non_blocking=True)
            done = torch.cuda.Event()
            done.record(stream)
            self._route_snapshot = host, done

    @contextmanager
    def capture_decode(self) -> Iterator[None]:
        stream = self._execution_stream()
        if self.pool.done is not None:
            stream.wait_event(self.pool.done)
        if self.generation != self.pool.generation:
            self._discard_resident_pointers()
        self.capturing_decode = True
        self.graph_decode_widths.clear()
        try:
            yield
        finally:
            self.capturing_decode = False
            if self._graph_capture_stream is not None:
                stream.wait_stream(self._graph_capture_stream)
                self._graph_capture_stream = None

    def graph_pointers(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        ids: torch.Tensor,
        offloaded: tuple[bool, bool],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.cuda.is_current_stream_capturing():
            # The preceding eager warmup creates these buffers outside the graph.
            entry = self.entries[w1.data_ptr(), w2.data_ptr()]
            self.graph_decode_widths.add(ids.shape[0])
        else:
            self._graph_capture_stream = torch.cuda.current_stream(self.device)
            entry = self._get_entry(w1, w2, offloaded)
        entry.routes_per_token = ids.shape[1]
        self._record_routes(entry, ids, True)
        return entry.pointers

    def prepare_graph_replay(self, num_tokens: int) -> None:
        if num_tokens not in self.graph_decode_widths:
            return
        stream = self._execution_stream()
        if self.pool.done is not None:
            stream.wait_event(self.pool.done)
        self._maybe_snapshot(stream)
        self._advance_decode(stream, True)
        if self.ready and self.pool.buffer is not None:
            self.pool.buffer.record_stream(stream)
        else:
            # A graph always loads addresses from the table, including when
            # allocating a new cache pool fails after the old pool was released.
            self._discard_resident_pointers()

    def _discard_resident_pointers(self) -> None:
        self.ready = False
        self._pending_refresh.clear()
        for entry in self.entries.values():
            if entry.slots:
                self._reset_pointers(entry)
                entry.resident.zero_()
                entry.expert_slots.fill_(-1)
                entry.slots = 0
                entry.layout = None

    def observe(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        ids: torch.Tensor,
        decode_token_limit: int = 1,
        *,
        offloaded: tuple[bool, bool] = (True, True),
        is_decode: bool | None = None,
    ) -> ExpertCacheEntry | None:
        stream = self._execution_stream()
        entry = self._get_entry(w1, w2, offloaded)
        entry.routes_per_token = ids.shape[1]
        decode = (
            is_decode
            if is_decode is not None
            else (0 < ids.shape[0] <= decode_token_limit)
        )
        key = (w1.data_ptr(), w2.data_ptr())
        new_step = decode and key == next(iter(self.entries))
        if not decode:
            if self.phase == "decode":
                self._pending_refresh.clear()
                self._route_snapshot = None
                for value in self.entries.values():
                    value.counts.zero_()
                    value.stats.zero_()
                self.steps = 0
                self.next_refresh = 1
            self.phase = "prefill"
            self.ready = False
        else:
            self._advance_decode(stream, new_step)
        self._record_routes(entry, ids, decode and self.ready)
        if decode and (
            key == next(reversed(self.entries))
            or (new_step and self.steps >= self.next_refresh)
        ):
            self._maybe_snapshot(stream)
        return entry if decode and self.ready and entry.slots else None

    def prefers_decode_staging(self) -> bool:
        # At high residency, scanning routes and staging a few misses can cost
        # more than indirect host reads. Use the current, possibly loaned pool.
        buffer = self.pool.buffer
        return (
            buffer is not None and 0 < 3 * buffer.nbytes <= self._offloaded_weight_bytes
        )

    def stage_decode_misses(
        self, entry: ExpertCacheEntry, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy each routed host expert once without changing residency."""
        experts = entry.resident.numel()
        routes = topk_ids.numel()
        if (
            routes > _DECODE_MISS_MAX_ROUTES
            or experts > _DECODE_MISS_MAX_EXPERTS
            or entry.slots == experts
        ):
            return entry.pointers
        # A partial prefill refresh can invalidate residents while retaining
        # the pool's slot count. Bound staging by the routed experts, not by
        # the number of slots that were previously allocated.
        slots = min(experts, routes)
        if slots == 0:
            return entry.pointers
        strides = tuple(
            w.stride(0) * w.element_size() if host else 0
            for w, host in zip(entry.weights, entry.offloaded, strict=True)
        )
        if slots * sum(strides) > self.pool.max_bytes:
            return entry.pointers
        try:
            if self.decode_misses is None or slots > self.decode_misses.numel():
                self.decode_misses = torch.empty(
                    slots, dtype=torch.int32, device=self.device
                )
            if self.decode_miss_count is None:
                self.decode_miss_count = torch.empty(
                    1, dtype=torch.int32, device=self.device
                )
            for i, stride in enumerate(strides):
                if not stride:
                    continue
                scratch = self.decode_scratch[i]
                if scratch is None or slots * stride > scratch.numel():
                    self.decode_scratch[i] = torch.empty(
                        slots * stride, dtype=torch.uint8, device=self.device
                    )
                pointers = self.decode_pointers[i]
                if pointers is None or experts > pointers.numel():
                    self.decode_pointers[i] = torch.empty(
                        experts, dtype=torch.int64, device=self.device
                    )
        except torch.cuda.OutOfMemoryError:
            return entry.pointers

        _plan_decode_misses[(1,)](
            topk_ids,
            entry.resident,
            *entry.pointers,
            *self.decode_pointers,
            *self.decode_scratch,
            self.decode_misses,
            self.decode_miss_count,
            routes,
            experts,
            *strides,
            triton.next_power_of_2(routes),
            triton.next_power_of_2(experts),
        )
        staged = list(entry.pointers)
        for i, stride in enumerate(strides):
            if not stride:
                continue
            _stage_resident_experts[(min(64, triton.cdiv(stride, 1024)), slots)](
                entry.pointers[i],
                self.decode_misses,
                self.decode_scratch[i],
                EXPERT_BYTES=stride,
                ALIGNMENT=gcd(entry.weights[i].data_ptr(), stride, 4),
                COMPACT=True,
                BLOCK=256,
                active_count=self.decode_miss_count,
            )
            pointers = self.decode_pointers[i]
            assert pointers is not None
            staged[i] = pointers[:experts]
        return staged[0], staged[1]

    def decode_staging_workspace_bytes(self) -> int:
        """Return unallocated scratch needed by the enabled miss-staging path."""
        widths = self.decode_staging_widths - self.graph_decode_widths
        if not widths:
            return 0

        required_scratch = [0, 0]
        required_pointers = [0, 0]
        required_misses = 0
        for entry in self.entries.values():
            experts = entry.resident.numel()
            if experts > _DECODE_MISS_MAX_EXPERTS or entry.slots == experts:
                continue
            # The runtime bypasses staging when a whole batch exceeds the
            # route limit. A narrower eager batch may still be eligible.
            routes = max(
                (
                    rows * entry.routes_per_token
                    for rows in widths
                    if rows * entry.routes_per_token <= _DECODE_MISS_MAX_ROUTES
                ),
                default=0,
            )
            slots = min(experts, routes)
            if slots == 0:
                continue
            required_misses = max(required_misses, slots * 4)
            for index, (weight, offloaded) in enumerate(
                zip(entry.weights, entry.offloaded, strict=True)
            ):
                if not offloaded:
                    continue
                expert_bytes = weight.stride(0) * weight.element_size()
                required_scratch[index] = max(
                    required_scratch[index], slots * expert_bytes
                )
                required_pointers[index] = max(required_pointers[index], experts * 8)

        if not required_misses:
            return 0
        missing = 0
        for index, (required, scratch, pointers) in enumerate(
            zip(
                required_scratch,
                self.decode_scratch,
                self.decode_pointers,
                strict=True,
            )
        ):
            allocated_scratch = scratch.numel() if scratch is not None else 0
            allocated_pointers = (
                pointers.numel() * pointers.element_size()
                if pointers is not None
                else 0
            )
            missing += max(0, required - allocated_scratch)
            missing += max(0, required_pointers[index] - allocated_pointers)
        if self.decode_misses is not None:
            missing += max(
                0,
                required_misses
                - self.decode_misses.numel() * self.decode_misses.element_size(),
            )
        else:
            missing += required_misses
        if self.decode_miss_count is None:
            missing += 4
        return missing

    def prepare_staging(
        self, scratch_bytes: int
    ) -> dict[int, tuple[torch.Tensor, int]] | None:
        """Protect source pointers while holding the staging lease's lock."""
        if (
            self.pool.buffer is None
            or self.generation != self.pool.generation
            or self.stream != torch.cuda.current_stream(self.device).cuda_stream
            or not 0 < scratch_bytes <= self.pool.max_bytes
        ):
            return None
        self.ready = False
        if scratch_bytes <= self.staging_prefix:
            return self.staging_sources
        prefix = max(self.staging_prefix, scratch_bytes)
        end = self.pool.buffer.data_ptr() + prefix
        sources = {}
        for entry in self.entries.values():
            if not entry.slots or entry.layout is None:
                continue
            if prefix > self.staging_prefix:
                _invalidate_staging_prefix[(1,)](
                    entry.resident,
                    entry.expert_slots,
                    *entry.pointers,
                    *(w.data_ptr() for w in entry.weights),
                    end,
                    EXPERTS=entry.counts.numel(),
                    BYTES1=entry.weights[0][0].numel()
                    * entry.weights[0].element_size(),
                    BYTES2=entry.weights[1][0].numel()
                    * entry.weights[1].element_size(),
                    OFFLOAD1=entry.offloaded[0],
                    OFFLOAD2=entry.offloaded[1],
                    BLOCK=triton.next_power_of_2(entry.counts.numel()),
                )
            first = entry.weights[0 if entry.offloaded[0] else 1]
            first_bytes = first[0].numel() * first.element_size()
            # If the last slot of the first cached projection is covered, no pair
            # survives and a regular contiguous copy avoids pointer overhead.
            if entry.layout[0] + (entry.slots - 1) * first_bytes >= end:
                cached_start = entry.layout[0]
                for w, p, offloaded in zip(
                    entry.weights, entry.pointers, entry.offloaded
                ):
                    if not offloaded:
                        continue
                    expert_bytes = w[0].numel() * w.element_size()
                    alignment = gcd(w.data_ptr(), cached_start, expert_bytes, 16)
                    sources[w.data_ptr()] = (p, alignment)
                    cached_start += entry.slots * expert_bytes
        self.staging_prefix = prefix
        self.staging_sources = sources
        return sources

    def reserve_extra_memory(
        self,
        available_bytes: int,
        *,
        free_bytes: int,
        capacity_limit: int | None = None,
    ) -> int:
        """Grow the shared allocation within measured spare memory at startup."""
        with self.pool.lock:
            if not self.entries or self.pool.max_bytes <= 0:
                return 0
            current = self.pool.buffer.numel() if self.pool.buffer is not None else 0
            target = _cache_growth_target(
                current,
                current + self.extra_memory_demand(),
                available_bytes,
                free_bytes,
                capacity_limit=capacity_limit,
            )
            if target <= current:
                return 0
            try:
                buffer = torch.empty(target, device=self.device, dtype=torch.uint8)
            except torch.cuda.OutOfMemoryError:
                logger.warning("Keeping the existing GGUF expert cache after OOM")
                return 0
            self.pool.buffer = buffer
            self.pool.max_bytes = target
            self.pool.generation += 1
            self.ready = False
            for entry in self.entries.values():
                entry.layout = None
            logger.info(
                "GGUF expert cache uses %.0f MiB after reserving runtime headroom",
                target / 2**20,
            )
            return target - current

    def extra_memory_demand(self) -> int:
        if self.pool.max_bytes <= 0:
            return 0
        current = self.pool.buffer.numel() if self.pool.buffer is not None else 0
        return max(0, self._offloaded_weight_bytes - current)

    def restore_pool(self, buffer: torch.Tensor, limit: int) -> None:
        """End a decode loan before prefill reuses the shared staging buffer."""
        with self.pool.lock:
            self.pool.buffer = buffer
            self.pool.max_bytes = limit
            self.pool.generation += 1
            self.ready = False
            self._pending_refresh.clear()

    def _snapshot_routes(self) -> torch.Tensor:
        # Include residency in the same transfer, including partial invalidations.
        entries = list(self.entries.values())
        return torch.cat([e.counts for e in entries] + [e.resident for e in entries])

    def sample_routes(
        self, counts: torch.Tensor | None = None
    ) -> tuple[list[list[float]], list[int]]:
        entries = list(self.entries.values())
        if counts is None:
            counts = torch.cat([entry.counts for entry in entries]).cpu()
        values_by_expert = counts.tolist()
        rates = []
        start = 0
        for entry in entries:
            end = start + entry.counts.numel()
            values = values_by_expert[start:end]
            scale = entry.routes_per_token / max(sum(values), 1)
            rates.append([value * scale for value in values])
            start = end
        return rates, [entry.pair_bytes for entry in entries]

    def _fill(
        self,
        stream: torch.cuda.Stream,
        first_decode: bool = False,
        *,
        route_counts: torch.Tensor | None = None,
    ) -> None:
        # A short decode sample must not freeze the prompt's expert selection
        # for a full steady-state interval. Double the observation window until
        # reaching the configured limit, without per-token host readbacks.
        refresh_after = min(
            self.refresh_interval, max(16, 1 << self.steps.bit_length())
        )
        with self.pool.lock:
            if self.pool.max_bytes <= 0:
                return
            if self.pool.buffer is None:
                try:
                    self.pool.buffer = torch.empty(
                        self.pool.max_bytes, device=self.device, dtype=torch.uint8
                    )
                except torch.cuda.OutOfMemoryError:
                    self.pool.max_bytes = 0
                    return
            if self.pool.done is not None:
                stream.wait_event(self.pool.done)
            storage = self.pool.buffer
            storage.record_stream(stream)
            budget = storage.numel() // len(self.entries)
            entries = list(self.entries.values())
            capacities = [entry.slots for entry in entries]
            new_layout = sum(
                n * entry.pair_bytes for n, entry in zip(capacities, entries)
            ) > storage.numel() or any(entry.layout is None for entry in entries)
            if new_layout:
                capacities = [
                    min(entry.counts.numel(), budget // entry.pair_bytes)
                    for entry in entries
                ]
            selections: list[torch.Tensor | None] = [None] * len(entries)
            incoming = capacities.copy()
            if len(entries) > 1:
                if route_counts is None:
                    route_counts = self._snapshot_routes().cpu()
                counts, resident = route_counts.chunk(2)
                rates, pair_bytes = self.sample_routes(counts)
                capacities = _allocate_slots(
                    rates,
                    pair_bytes,
                    storage.numel(),
                    capacities,
                    refresh_after,
                )
                # Freeze the selection used for accounting until the queued
                # layer is published. Routes continue accumulating meanwhile.
                selected_ids = []
                live = resident.tolist()
                start = 0
                for i, (values, slots) in enumerate(zip(rates, capacities)):
                    ranked = sorted(
                        range(len(values)), key=values.__getitem__, reverse=True
                    )
                    chosen = ranked[:slots]
                    incoming[i] = sum(not live[start + j] for j in chosen)
                    selected_ids.extend(chosen)
                    start += len(values)
                ids = torch.tensor(selected_ids, dtype=torch.int64, pin_memory=True)
                selections = list(
                    ids.to(self.device, non_blocking=True).split(capacities)
                )
            self._pending_refresh.clear()
            self._decay_on_refresh = not first_decode
            offset = 0
            new_generation = self.generation != self.pool.generation
            for entry, slots, missing, selected in zip(
                entries, capacities, incoming, selections, strict=True
            ):
                if (
                    entry.layout != (storage.data_ptr() + offset, slots)
                    or new_generation
                ):
                    # No layer may retain a pointer into a region that an
                    # earlier refresh step can overwrite.
                    entry.resident.zero_()
                    entry.expert_slots.fill_(-1)
                    self._reset_pointers(entry)
                    entry.layout = None if slots else (storage.data_ptr() + offset, 0)
                    missing = slots
                entry.slots = slots
                if first_decode:
                    # Downweight long prompts before observing decode routes.
                    entry.counts.div_(entry.counts.max().clamp_min(1))
                if missing:
                    self._pending_refresh.append(
                        (entry, offset, missing * entry.pair_bytes, selected)
                    )
                elif not first_decode:
                    entry.counts.mul_(0.25)
                offset += slots * entry.pair_bytes
            self.ready = True
            self.staging_prefix = 0
            self.staging_sources = {}
            self.generation = self.pool.generation
            self.refreshes += 1
            self.next_refresh = self.steps + refresh_after
            self._refresh_layers()

    @staticmethod
    def _reset_pointers(entry: ExpertCacheEntry) -> None:
        for weight, pointers, offloaded in zip(
            entry.weights, entry.pointers, entry.offloaded, strict=True
        ):
            if offloaded:
                pointers.copy_(
                    torch.arange(
                        weight.shape[0], device=weight.device, dtype=torch.int64
                    )
                    * (weight.stride(0) * weight.element_size())
                    + weight.data_ptr()
                )

    def _refresh_layers(self) -> None:
        if self._copy_sample is not None:
            start, end, size = self._copy_sample
            if end.query():
                elapsed = start.elapsed_time(end)
                if elapsed > 0:
                    # Target 8 ms of local transfers. Smooth throughput changes
                    # independently on each rank without a collective.
                    target = min(
                        _REFRESH_BYTES_PER_STEP, max(16 << 20, int(size * 8 / elapsed))
                    )
                    self._refresh_budget = (self._refresh_budget + target) // 2
                self._copy_sample = None
        sampled = (
            self._copy_sample is None
            and len(self.entries) > 1
            and self._pending_refresh
            and self._pending_refresh[0][2] >= 1 << 20
        )
        if sampled:
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        copied = 0
        while self._pending_refresh:
            entry, offset, size, selected = self._pending_refresh[0]
            # A layer publishes atomically. Always make progress on the first.
            if copied and copied + size > self._refresh_budget:
                break
            self._pending_refresh.popleft()
            self._refresh_layer(entry, offset, selected)
            if self._decay_on_refresh:
                entry.counts.mul_(0.25)
            copied += size
        if sampled:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._copy_sample = start, end, copied

    def _refresh_layer(
        self, entry: ExpertCacheEntry, offset: int, selected: torch.Tensor | None
    ) -> None:
        slots = entry.slots
        storage = self.pool.buffer
        assert storage is not None
        layout = (storage.data_ptr() + offset, slots)
        reuse = entry.layout == layout
        if not reuse:
            entry.slot_experts = torch.empty(
                slots, device=storage.device, dtype=torch.int32
            )
            entry.pending = torch.empty(
                2 * slots + 1, device=storage.device, dtype=torch.int32
            )
        assert entry.slot_experts is not None and entry.pending is not None
        if selected is None:
            selected = torch.topk(entry.counts, slots, sorted=False).indices
        entry.resident.zero_()
        entry.resident.scatter_(0, selected, True)
        new_slots = torch.full_like(entry.expert_slots, -1)
        _plan_cache_update[(1,)](
            selected,
            entry.resident,
            entry.slot_experts,
            entry.expert_slots,
            new_slots,
            entry.pending,
            entry.stats,
            SLOTS=slots,
            PAIR_BYTES=entry.pair_bytes,
            REUSE=reuse,
            BLOCK=triton.next_power_of_2(entry.counts.numel()),
        )
        entry.expert_slots = new_slots
        if not self.fused_refresh_pointers:
            self._reset_pointers(entry)
        cached_weights: list[torch.Tensor | None] = [None, None]
        packed_bytes = [0, 0]
        for index, weight in enumerate(entry.weights):
            offloaded = entry.offloaded[index]
            if not offloaded:
                continue
            expert_bytes = weight[0].numel() * weight.element_size()
            size = slots * expert_bytes
            cached = (
                storage[offset : offset + size]
                .view(weight.dtype)
                .view(slots, *weight.shape[1:])
            )
            blocks = min(triton.cdiv(cached.numel(), 4096), 1024)
            _copy_pending_experts[(blocks,)](
                weight,
                cached,
                entry.pending,
                SLOTS=slots,
                EXPERT_ELEMENTS=weight[0].numel(),
                BLOCK=4096,
            )
            if self.fused_refresh_pointers:
                cached_weights[index] = cached
                packed_bytes[index] = expert_bytes
            else:
                addresses = (
                    torch.arange(slots, device=storage.device, dtype=torch.int64)
                    * expert_bytes
                    + cached.data_ptr()
                )
                entry.pointers[index].scatter_(
                    0, entry.slot_experts.to(torch.int64), addresses
                )
            offset += size
        if self.fused_refresh_pointers:
            experts = entry.expert_slots.numel()
            _publish_expert_pointers[(1,)](
                entry.expert_slots,
                *entry.pointers,
                *entry.weights,
                *cached_weights,
                experts,
                *packed_bytes,
                triton.next_power_of_2(experts),
            )
        entry.layout = layout


_CACHES: dict[torch.device, GGUFMoEExpertCache] = {}


def get_gguf_expert_cache(device: torch.device) -> GGUFMoEExpertCache:
    if device not in _CACHES:
        if device not in _STAGING:
            size = max(0, int(os.getenv("VLLM_GGUF_MOE_PREFILL_STAGING_MB", "512")))
            _STAGING[device] = GGUFMoEStaging(device, size * 1024**2)
        _CACHES[device] = GGUFMoEExpertCache(device, _STAGING[device])
    return _CACHES[device]
