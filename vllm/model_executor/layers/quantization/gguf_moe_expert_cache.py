# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed expert residency using the idle prefill staging allocation.

Enabled by default for eager FP16 GGUF MoE on gfx906 without microbatching.
Override with VLLM_GGUF_MOE_EXPERT_CACHE=0 or 1. An explicit
VLLM_GGUF_MOE_PREFILL_STAGING_MB caps residency capacity; otherwise eligible
workers can grow the shared allocation within profiled memory headroom.
VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH caps the refresh backoff (256 decode
steps by default). Each refresh spreads packed expert copies across steps.
"""

import heapq
import os
from collections import deque
from dataclasses import dataclass
from math import gcd

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.gguf_moe_staging import (
    _STAGING,
    GGUFMoEStaging,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_REFRESH_BYTES_PER_STEP = 128 << 20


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


class GGUFMoEExpertCache:
    """One eager stream owns the shared staging/cache storage on this device.

    Prefill invalidates residents covered by its staging prefix. Decode uses
    prefill routes to seed residency and updates it as decode routes accumulate.
    Refresh retains selected residents and limits incoming copies per step.
    """

    def __init__(self, device: torch.device, pool: GGUFMoEStaging):
        self.device = device
        self.pool = pool
        self.entries: dict[tuple[int, int], ExpertCacheEntry] = {}
        self.phase = "prefill"
        self.ready = False
        self.steps = 0
        self.refreshes = 0
        self.generation = -1
        self.stream: int | None = None
        self.next_refresh = 1
        self._pending_refresh: deque[tuple[ExpertCacheEntry, int, int]] = deque()
        self._decay_on_refresh = True
        self.staging_prefix = 0
        self.staging_sources: dict[int, tuple[torch.Tensor, int]] = {}
        self.refresh_interval = max(
            1, int(os.getenv("VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH", "256"))
        )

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
        stream = torch.cuda.current_stream(self.device)
        if self.stream is None:
            self.stream = stream.cuda_stream
        if self.stream != stream.cuda_stream:
            raise RuntimeError("GGUF expert residency requires one eager model stream")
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
        entry = self.entries[key]
        entry.routes_per_token = ids.shape[1]
        decode = (
            is_decode
            if is_decode is not None
            else (0 < ids.shape[0] <= decode_token_limit)
        )
        if not decode:
            if self.phase == "decode":
                self._pending_refresh.clear()
                for value in self.entries.values():
                    value.counts.zero_()
                    value.stats.zero_()
                self.steps = 0
                self.next_refresh = 1
            self.phase = "prefill"
            self.ready = False
        else:
            first_decode = self.phase == "prefill"
            self.phase = "decode"
            if self.generation != self.pool.generation:
                self.ready = False
            new_step = key == next(iter(self.entries))
            if new_step:
                self.steps += 1
            if not self.ready:
                self._fill(stream, first_decode)
            elif new_step and self._pending_refresh:
                with self.pool.lock:
                    self._refresh_layers()
            elif new_step and self.steps >= self.next_refresh:
                self._fill(stream)
        _observe_routes[(triton.cdiv(ids.numel(), 256),)](
            ids,
            entry.counts,
            entry.resident,
            entry.stats,
            N=ids.numel(),
            PAIR_BYTES=entry.pair_bytes,
            DECODE=decode and self.ready,
            BLOCK=256,
        )
        return entry if decode and self.ready and entry.slots else None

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
        weights = sum(
            entry.counts.numel() * entry.pair_bytes for entry in self.entries.values()
        )
        return max(0, weights - current)

    def restore_pool(self, buffer: torch.Tensor, limit: int) -> None:
        """End a decode loan before prefill reuses the shared staging buffer."""
        with self.pool.lock:
            self.pool.buffer = buffer
            self.pool.max_bytes = limit
            self.pool.generation += 1
            self.ready = False
            self._pending_refresh.clear()

    def sample_routes(self) -> tuple[list[list[float]], list[int]]:
        entries = list(self.entries.values())
        counts = torch.cat([entry.counts for entry in entries]).cpu().tolist()
        rates = []
        start = 0
        for entry in entries:
            end = start + entry.counts.numel()
            values = counts[start:end]
            scale = entry.routes_per_token / max(sum(values), 1)
            rates.append([value * scale for value in values])
            start = end
        return rates, [entry.pair_bytes for entry in entries]

    def _fill(self, stream: torch.cuda.Stream, first_decode: bool = False) -> None:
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
            if len(entries) > 1:
                rates, pair_bytes = self.sample_routes()
                capacities = _allocate_slots(
                    rates,
                    pair_bytes,
                    storage.numel(),
                    capacities,
                    refresh_after,
                )
            self._pending_refresh.clear()
            self._decay_on_refresh = not first_decode
            offset = 0
            new_generation = self.generation != self.pool.generation
            for entry, slots in zip(entries, capacities, strict=True):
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
                entry.slots = slots
                if first_decode:
                    # Downweight long prompts before observing decode routes.
                    entry.counts.div_(entry.counts.max().clamp_min(1))
                if slots:
                    self._pending_refresh.append((entry, offset, slots))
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
        budget = _REFRESH_BYTES_PER_STEP
        while self._pending_refresh:
            entry, offset, slots = self._pending_refresh[0]
            size = slots * entry.pair_bytes
            if size > budget and budget != _REFRESH_BYTES_PER_STEP:
                break
            self._pending_refresh.popleft()
            self._refresh_layer(entry, offset, slots)
            if self._decay_on_refresh:
                entry.counts.mul_(0.25)
            budget -= size

    def _refresh_layer(self, entry: ExpertCacheEntry, offset: int, slots: int) -> None:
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
        self._reset_pointers(entry)
        for weight, pointers, offloaded in zip(
            entry.weights, entry.pointers, entry.offloaded, strict=True
        ):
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
            addresses = (
                torch.arange(slots, device=storage.device, dtype=torch.int64)
                * expert_bytes
                + cached.data_ptr()
            )
            pointers.scatter_(0, entry.slot_experts.to(torch.int64), addresses)
            offset += size
        entry.layout = layout


_CACHES: dict[torch.device, GGUFMoEExpertCache] = {}


def get_gguf_expert_cache(device: torch.device) -> GGUFMoEExpertCache:
    if device not in _CACHES:
        if device not in _STAGING:
            size = max(0, int(os.getenv("VLLM_GGUF_MOE_PREFILL_STAGING_MB", "512")))
            _STAGING[device] = GGUFMoEStaging(device, size * 1024**2)
        _CACHES[device] = GGUFMoEExpertCache(device, _STAGING[device])
    return _CACHES[device]
