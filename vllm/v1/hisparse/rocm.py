# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm HiSparse data plane. Row payloads are opaque, including inline scales."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.v1.core.sched.prefill_budget import PREFILL_RUNTIME_HEADROOM
from vllm.v1.hisparse.backend import TorchHiSparseBackend
from vllm.v1.hisparse.rocm_hot import MAX_HOST_ROWS, replace_rows_direct

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseRuntime


@triton.jit
def _copy_rows(
    source,
    destination,
    src_ids,
    dst_ids,
    mask,
    counts,
    src_rows,
    dst_rows,
    source_stride,
    destination_stride,
    SRC_PAGE: tl.constexpr,
    DST_PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    TILE: tl.constexpr,
):
    idx = tl.program_id(0)
    if counts is not None:
        if idx % WIDTH >= tl.load(counts + idx // WIDTH):
            return
    elif mask is not None:
        active = tl.load(mask + idx)
        if active == 0:
            return
    src = tl.load(src_ids + idx).to(tl.int64)
    dst = idx.to(tl.int64)
    if dst_ids is not None:
        dst = tl.load(dst_ids + idx).to(tl.int64)
    if (src >= 0) & (src < src_rows) & (dst >= 0) & (dst < dst_rows):
        offsets = tl.arange(0, TILE)
        s = (src // SRC_PAGE) * source_stride + (src % SRC_PAGE) * WORDS
        d = (dst // DST_PAGE) * destination_stride + (dst % DST_PAGE) * WORDS
        data = tl.load(source + s + offsets, offsets < WORDS, other=0)
        tl.store(destination + d + offsets, data, offsets < WORDS)


def _gather(source, destination, src_ids, dst_ids=None, mask=None, counts=None):
    if not src_ids.numel():
        return
    src = source.view(torch.int32)
    dst = destination.view(torch.int32)
    words = src.shape[-1]
    assert words == dst.shape[-1]
    _copy_rows[(src_ids.numel(),)](
        src,
        dst,
        src_ids,
        dst_ids,
        mask,
        counts,
        src.numel() // words,
        dst.numel() // words,
        src.stride(0),
        dst.stride(0),
        src.shape[1] if src.ndim == 3 else 1,
        dst.shape[1] if dst.ndim == 3 else 1,
        src_ids.shape[-1],
        words,
        triton.next_power_of_2(words),
        num_warps=2,
    )


@triton.jit
def _invalidate(groups, states, requests, written, n_states, STRIDE: tl.constexpr):
    token = tl.program_id(0)
    request = tl.load(requests + token)
    state = tl.load(states + request, (request >= 0) & (request < n_states), other=-1)
    slot = tl.load(written + token)
    if (state >= 0) & (state < n_states) & (slot >= 0):
        table = tl.load(groups + tl.program_id(1)).to(tl.pointer_type(tl.int32))
        for start in range(0, STRIDE, 256):
            offset = start + tl.arange(0, 256)
            ptr = table + state * STRIDE + offset
            tag = tl.load(ptr, offset < STRIDE, other=-1)
            tl.store(ptr, -1, (offset < STRIDE) & (tag == slot))


@triton.jit
def _translate(
    indices,
    requests,
    states,
    source,
    resident,
    row,
    cols,
    live,
    index_stride,
    source_stride,
    resident_stride,
    source_width,
    resident_width,
    n_states,
    host_rows,
    gpu_rows,
    K: tl.constexpr,
    PAGE: tl.constexpr,
):
    req = tl.load(requests + row)
    state = tl.load(states + req, (req >= 0) & (req < n_states) & live, other=-1)
    pos = tl.load(indices + row * index_stride + cols, cols < K, other=-1)
    valid = (state >= 0) & (state < n_states) & (pos >= 0)
    page = pos // PAGE
    host_block = tl.load(
        source + req * source_stride + page, valid & (page < source_width), other=0
    )
    gpu_block = tl.load(
        resident + state * resident_stride + page,
        valid & (page < resident_width),
        other=0,
    )
    gpu = gpu_block * PAGE + pos % PAGE
    host = host_block * PAGE + pos % PAGE
    on_gpu = (gpu_block > 0) & (gpu < gpu_rows)
    on_host = (host_block > 0) & (host < host_rows) & ~on_gpu
    return tl.where(on_host, host, -1), tl.where(on_gpu, gpu, -1)


@triton.jit
def _resolve_pages(
    indices,
    requests,
    states,
    source,
    resident,
    valid_rows,
    host_out,
    gpu_out,
    first,
    index_stride,
    source_stride,
    resident_stride,
    source_width,
    resident_width,
    n_states,
    host_rows,
    gpu_rows,
    K: tl.constexpr,
    PAGE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * 256 + tl.arange(0, 256)
    live = True
    if valid_rows is not None:
        live = row < tl.load(valid_rows)
    host, gpu = _translate(
        indices,
        requests,
        states,
        source,
        resident,
        row,
        cols,
        live,
        index_stride,
        source_stride,
        resident_stride,
        source_width,
        resident_width,
        n_states,
        host_rows,
        gpu_rows,
        K,
        PAGE,
    )
    offset = row * K + cols
    if first is not None:
        # Prefill tiles share payloads even across requests with a shared prefix.
        key = tl.where(gpu >= 0, gpu + host_rows, host)
        tl.atomic_max(first + key, offset, (key >= 0) & (cols < K), sem="relaxed")
        tl.store(host_out + offset, key, cols < K)
    else:
        tl.store(host_out + offset, host, cols < K)
        tl.store(gpu_out + offset, gpu, cols < K)


@triton.jit
def _stage_selected(
    host,
    resident,
    staging,
    keys,
    first,
    physical,
    host_rows,
    resident_stride,
    PAGE: tl.constexpr,
    WORDS: tl.constexpr,
    TILE: tl.constexpr,
    SOURCE_WORDS: tl.constexpr = 0,
):
    index = tl.program_id(0)
    if first is None:
        key = tl.load(keys + index)
        dst = index
        copy = key >= 0
    elif keys is None:
        # With a bounded prefix the table holds compact staging offsets.
        key = index
        dst = tl.load(first + key)
        copy = dst >= 0
    else:
        key = tl.load(keys + index)
        dst = tl.load(first + key, key >= 0, other=-1)
        tl.store(physical + index, dst)
        copy = dst == index
    if copy:
        cols = tl.arange(0, TILE)
        stride: tl.constexpr = SOURCE_WORDS if SOURCE_WORDS else WORDS
        if key < host_rows:
            data = tl.load(host + key.to(tl.int64) * stride + cols, cols < WORDS, 0)
        else:
            gpu = (key - host_rows).to(tl.int64)
            start = (gpu // PAGE) * resident_stride + (gpu % PAGE) * stride
            data = tl.load(resident + start + cols, cols < WORDS, 0)
        tl.store(staging + dst.to(tl.int64) * WORDS + cols, data, cols < WORDS)


@triton.jit
def _remap_selected(keys, table, physical, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(keys + offsets, offsets < size, other=-1)
    dst = tl.load(table + key, key >= 0, other=-1)
    tl.store(physical + offsets, dst, offsets < size)


def _resolve(
    indices,
    requests,
    states,
    source,
    resident,
    valid_rows,
    host_out,
    gpu_out,
    first,
    host_rows,
    cache,
):
    rows, width = indices.shape
    _resolve_pages[(rows, triton.cdiv(width, 256))](
        indices,
        requests,
        states,
        source,
        resident,
        valid_rows,
        host_out,
        gpu_out,
        first,
        indices.stride(0),
        source.stride(0),
        resident.stride(0),
        source.shape[1],
        resident.shape[1],
        states.numel(),
        host_rows,
        cache.shape[0] * cache.shape[1],
        width,
        cache.shape[1],
    )


class ROCmHiSparseBackend(TorchHiSparseBackend):
    stats_dtype = torch.int64

    @property
    def mirror_per_layer(self) -> bool:
        from vllm.platforms.rocm import on_gfx906

        # Batch the target layers at finish_forward to keep the DMA stream
        # from interleaving host writes with the long gfx906 prefill stream.
        return not on_gfx906()

    def check_available(self) -> None:
        if not HAS_TRITON or not hasattr(torch.ops._C_cache_ops, "swap_blocks_batch"):
            raise RuntimeError("ROCm HiSparse requires Triton and swap_blocks_batch.")

    def create_cache_ops(self, runtime: HiSparseRuntime) -> ROCmCacheOps:
        return ROCmCacheOps(runtime.host_cache)

    def gather_resident_rows(self, source, destination, row_ids):
        _gather(source, destination, row_ids)


class ROCmCacheOps:
    def __init__(self, host_cache: torch.Tensor) -> None:
        from vllm.platforms.rocm import on_gfx906

        # HIP checks the storage base for pinning. The page-aligned pool
        # can start past that base. Rebase the storage without copying:
        # the UVA helper would otherwise map a stale, private snapshot.
        registered = torch.from_dlpack(host_cache)
        if not registered.is_pinned():
            raise RuntimeError("HiSparse requires a live HIP mapping of the host pool.")
        self.host = get_accelerator_view_from_cpu_tensor(registered)
        self.use_direct_lookup = on_gfx906() and 0 < self.host.shape[0] <= MAX_HOST_ROWS

    def hisparse_gather_plan(self, host, hot, source, target, mask):
        _gather(self.host, hot, source, target, mask=mask)

    def hisparse_gather_compact(self, host, hot, source, target, counts):
        _gather(self.host, hot, source, target, counts=counts)

    def hisparse_invalidate_written_slots(
        self, groups, states, requests, written, num_states, region_stride
    ):
        if requests.numel() and groups.numel():
            _invalidate[(requests.numel(), groups.numel())](
                groups, states, requests, written, num_states, region_stride
            )

    def hisparse_resolve_residency(
        self,
        host,
        hot,
        hot_table,
        indices,
        gpu_rows,
        tags,
        lru,
        states,
        region_stride,
        max_union_rows,
        stats,
        physical,
        attention_stride,
        requests,
        source,
        block_size,
        valid_counts,
        swap_src,
        swap_dst,
        counts,
        resident,
        resident_block_size,
        valid_rows,
    ):
        assert block_size == resident_block_size == hot.shape[1]
        host_rows = torch.empty_like(gpu_rows)
        _resolve(
            indices,
            requests,
            states,
            source,
            resident,
            valid_rows,
            host_rows,
            gpu_rows,
            None,
            self.host.shape[0],
            hot,
        )
        # _resolve masks inactive and resident rows. A request's verification
        # rows share one LRU, independent of its current batch position.
        if (
            self.use_direct_lookup
            and states.numel() == tags.shape[0]
            and 0 < host_rows.shape[0] <= 256
            and 0 < host_rows.shape[1] <= max_union_rows <= tags.shape[1] <= 32768
            and (states.numel() > 1 or host_rows.numel() <= max_union_rows)
            and valid_counts is None
            and hot_table.stride(1) == 1
            and physical.is_contiguous()
        ):
            replace_rows_direct(
                host_rows,
                gpu_rows,
                hot_table,
                tags,
                lru,
                stats,
                physical,
                attention_stride,
                block_size,
                swap_src,
                swap_dst,
                counts,
                self.host.shape[0],
                requests,
                states,
                valid_rows,
                max_union_rows,
            )
            return
        _replace_rows(
            host_rows,
            gpu_rows,
            hot_table,
            tags,
            lru,
            states,
            requests,
            max_union_rows,
            stats,
            physical,
            attention_stride,
            block_size,
            valid_counts,
            swap_src,
            swap_dst,
            counts,
            valid_rows,
        )


def _replace_rows(
    host_rows,
    gpu_rows,
    hot_table,
    tags,
    lru,
    states,
    requests,
    max_union_rows,
    stats,
    physical,
    attention_stride,
    block_size,
    valid_counts,
    swap_src,
    swap_dst,
    counts,
    valid_rows,
):
    """Batch LRU over the union of all verification rows for each request.

    Group by batch request, not state slot. Stable ordering puts existing tags
    before incoming references and the first occurrence before duplicates.
    All shapes depend only on launch metadata, including for padded graphs.
    """
    rows, k = host_rows.shape
    num_reqs = min(rows, states.numel())
    capacity = tags.shape[1]
    width = min(rows * k, max_union_rows)
    row_ids = torch.arange(rows, device=tags.device)
    req_ids = torch.arange(num_reqs, device=tags.device)
    req = requests.long()
    active = (row_ids < valid_rows) & (req >= 0) & (req < num_reqs)
    start = torch.searchsorted(torch.where(active, req, num_reqs), req_ids)
    sizes = torch.zeros_like(req_ids)
    batch = req.clamp(0, num_reqs - 1)
    sizes.scatter_add_(0, batch, active.long())
    state = states[:num_reqs].long()
    live = (sizes > 0) & (state >= 0) & (state < tags.shape[0])
    state = state.clamp(0, tags.shape[0] - 1)
    offsets = torch.arange(width, device=tags.device)
    index = start[:, None] * k + offsets
    selected = torch.where(
        (offsets < sizes[:, None] * k) & live[:, None],
        host_rows.flatten()[index.clamp_max(rows * k - 1)],
        -1,
    )
    old_lru = lru[state].long()
    previous = tags[state].gather(1, old_lru)
    values = torch.cat((previous, selected), dim=1)
    sorted_values, perm = torch.sort(values, dim=1, stable=True)
    positions = torch.arange(capacity + width, device=tags.device)
    group_start = (
        torch.where(sorted_values != sorted_values.roll(1, 1), positions, 0)
        .cummax(1)
        .values
    )
    first = torch.empty_like(perm).scatter_(1, perm, perm.gather(1, group_start))[
        :, capacity:
    ]
    miss = (selected >= 0) & (first == capacity + offsets)
    protected = torch.zeros_like(values, dtype=torch.bool)
    protected.scatter_(1, first, selected >= 0)
    protected = protected[:, :capacity]
    # Stable partition in MRU order. Use unprotected slots from the tail.
    rank = protected.long().cumsum(1)
    hits = rank[:, -1:]
    age = positions[:capacity]
    order = torch.where(protected, rank - 1, hits + age - rank)
    partition = torch.empty_like(old_lru).scatter_(1, order, old_lru)
    miss_rank = miss.long().cumsum(1)
    misses = miss_rank[:, -1:]
    victims = partition.gather(1, (capacity - miss_rank).clamp_max(capacity - 1))
    slot = torch.cat((old_lru, victims), 1).gather(1, first)
    block = hot_table[:num_reqs].gather(1, slot // block_size)
    target = block * block_size + (slot % block_size).int()
    target = torch.where((selected >= 0) & (block > 0), target, -1)
    # Compact misses into the request's original rows. The extra column
    # collects masked lanes, so none can overwrite a real request's output.
    compact = torch.where(miss, miss_rank - 1, width)
    scratch = torch.empty_like(selected[:, :1])

    def pack(data):
        return torch.cat((selected, scratch), 1).scatter_(1, compact, data)[:, :width]

    packed_src, packed_dst = pack(selected), pack(target)
    new_age = torch.where(age < misses, capacity - 1 - age, age - misses)
    updated = partition.gather(1, new_age)
    replacements = torch.where(
        age < misses,
        packed_src[:, age.clamp_max(width - 1)],
        tags[state].gather(1, updated),
    )
    updated_tags = torch.empty_like(previous).scatter_(1, updated, replacements)
    _commit_lru[(num_reqs, triton.cdiv(capacity, 256))](
        tags, lru, updated_tags, updated, live, state, capacity
    )
    stats[0].add_(hits.sum())
    stats[1].add_(misses.sum())
    base = (row_ids - start[batch]) * k
    column = (base[:, None] + offsets[:k]).clamp(0, width - 1)
    counts.copy_(torch.where(active, (misses[batch, 0] - base).clamp(0, k), 0))
    swap_src.copy_(packed_src[batch[:, None], column])
    swap_dst.copy_(packed_dst[batch[:, None], column])
    gpu_rows.copy_(
        torch.where(host_rows >= 0, target[batch[:, None], column], gpu_rows)
    )
    physical.copy_(
        torch.where(
            gpu_rows >= 0,
            gpu_rows // block_size * attention_stride + gpu_rows % block_size,
            -1,
        )
    )
    if valid_counts is not None:
        valid_counts.copy_((gpu_rows >= 0).sum(1))


@triton.jit
def _commit_lru(tags, lru, new_tags, new_lru, live, states, SIZE: tl.constexpr):
    req = tl.program_id(0)
    if tl.load(live + req):
        state = tl.load(states + req)
        col = tl.program_id(1) * 256 + tl.arange(0, 256)
        src = req * SIZE + col
        dst = state * SIZE + col
        tl.store(tags + dst, tl.load(new_tags + src, col < SIZE, -1), col < SIZE)
        tl.store(lru + dst, tl.load(new_lru + src, col < SIZE, 0), col < SIZE)


_PREFILL_BUFFER_BYTES = 64 << 20


@triton.jit
def _partition_ordered(
    indices,
    requests,
    states,
    source,
    resident,
    keys,
    physical,
    counts,
    index_stride,
    source_stride,
    resident_stride,
    source_width,
    resident_width,
    n_states,
    host_rows,
    gpu_rows,
    n_windows,
    capacity,
    K: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    GROUP: tl.constexpr,
    OVERLAP: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * 256 + tl.arange(0, 256)
    host, gpu = _translate(
        indices,
        requests,
        states,
        source,
        resident,
        row,
        cols,
        True,
        index_stride,
        source_stride,
        resident_stride,
        source_width,
        resident_width,
        n_states,
        host_rows,
        gpu_rows,
        K,
        PAGE,
    )
    # Each reduction group follows its first position. Only the last group
    # in a window can cross its boundary, so one spill group per row suffices.
    positions = indices + row * index_stride
    pos = tl.load(positions + cols, cols < K, -1)
    first = tl.load(positions + cols // GROUP * GROUP, cols < K, -1)
    window = tl.where(first >= 0, first // WINDOW, n_windows - 1)
    window = tl.minimum(window, n_windows - 1)
    local = pos - window * WINDOW
    # Share nearby overflow positions across queries. A group can span
    # arbitrarily distant positions, so keep the private spill for the rest.
    spill = WINDOW + OVERLAP + row * GROUP + cols % GROUP
    slot = tl.where((local >= 0) & (local < WINDOW + OVERLAP), local, spill)
    key = tl.where(gpu >= 0, host_rows + gpu, host)
    valid = (cols < K) & (key >= 0)
    tl.atomic_max(keys + window * capacity + slot, key, valid, sem="relaxed")
    tl.store(physical + row * K + cols, tl.where(valid, slot, -1), cols < K)
    tl.atomic_add(
        counts + (window + 1) * tl.num_programs(0) + row,
        1,
        (cols < K) & (cols % GROUP == 0),
        sem="relaxed",
    )


class OrderedPrefillWorkspace(NamedTuple):
    slots: torch.Tensor
    keys: torch.Tensor
    counts: torch.Tensor
    bounds: torch.Tensor
    physical: torch.Tensor
    state: torch.Tensor


def try_allocate_ordered_prefill(
    host: torch.Tensor,
    indices: torch.Tensor,
    row_bound: int,
    group: int,
    state_shape: tuple[int, int],
    *,
    split_heads: bool = False,
) -> OrderedPrefillWorkspace | None:
    """Reserve all tiles before submitting any work, including initialization."""
    rows, width = indices.shape
    row_bytes = host.shape[-1] * host.element_size()
    window = 2 * _PREFILL_BUFFER_BYTES // row_bytes
    n_windows = triton.cdiv(row_bound, window)
    # Share overflow positions across queries even when a block-aligned
    # chunk fits in a single two-head tile.
    split = split_heads and row_bytes % 8 == state_shape[0] % 2 == 0
    for parts in (2, 1) if split else (1,):
        tile = rows if parts == 2 or rows <= 4096 else triton.cdiv(rows, 2)
        overlap = window // 4 if parts == 2 else 0
        capacity = window + overlap + tile * group
        entries = n_windows * capacity + 2 * (n_windows + 1) * tile + tile * width
        heads = state_shape[0] // parts
        state_bytes = tile * heads * state_shape[1] * torch.float32.itemsize
        required = (
            capacity * (row_bytes // parts)
            + entries * torch.int32.itemsize
            + state_bytes
        )
        if required <= PREFILL_RUNTIME_HEADROOM - 2 * _PREFILL_BUFFER_BYTES:
            break
    else:
        return None

    device = indices.device
    try:
        return OrderedPrefillWorkspace(
            torch.empty(
                (1, capacity, host.shape[-1] // parts), dtype=host.dtype, device=device
            ),
            torch.empty((n_windows, capacity), dtype=torch.int32, device=device),
            torch.empty((n_windows + 1, tile), dtype=torch.int32, device=device),
            torch.empty((n_windows + 1, tile), dtype=torch.int32, device=device),
            torch.empty((tile, width), dtype=torch.int32, device=device),
            torch.empty(
                (tile, heads, state_shape[1]), dtype=torch.float32, device=device
            ),
        )
    except torch.OutOfMemoryError:
        return None
    except RuntimeError as exc:
        if (
            not str(exc)
            .lower()
            .startswith(("hip out of memory", "hip error: out of memory"))
        ):
            raise
        return None


def stream_ordered_prefill(
    cache, indices, requests, workspace: OrderedPrefillWorkspace, group: int
):
    """Populate workspace slots and yield the head pass, row IDs and tile bounds."""
    resident = cache.view.cache
    host = cache.runtime.cache_ops.host
    rows, width = indices.shape
    row_bytes = host.shape[-1] * host.element_size()
    slots, keys, counts, bounds, physical, _ = workspace
    n_windows, capacity = keys.shape
    window = 2 * _PREFILL_BUFFER_BYTES // row_bytes
    parts = 2 if slots.shape[-1] < host.shape[-1] else 1
    overlap = window // 4 if parts == 2 else 0
    if (
        indices.dtype != torch.int32
        or indices.stride(1) != 1
        or requests.dtype != torch.int32
        or requests.shape != (rows,)
        or not requests.is_contiguous()
        or requests.device != indices.device
        or physical.device != indices.device
        or rows > physical.shape[0]
        or width != physical.shape[1]
        or group <= 0
        or 256 % group
        or capacity != window + overlap + physical.shape[0] * group
        or slots.shape[-1] * parts != host.shape[-1]
        or slots.dtype != host.dtype
    ):
        raise ValueError("Invalid ordered prefill tile or workspace")
    # The last tile may have one fewer row. Keep the prefix sums dense.
    size = (n_windows + 1) * rows
    counts = counts.view(-1)[:size].view(n_windows + 1, rows)
    bounds = bounds.view(-1)[:size].view(n_windows + 1, rows)
    physical = physical[:rows]
    keys.fill_(-1)
    counts.zero_()
    source = cache.source_block_table
    states = cache.runtime.request_state_indices
    _partition_ordered[(rows, triton.cdiv(width, 256))](
        indices,
        requests,
        states,
        source,
        cache.block_table,
        keys,
        physical,
        counts,
        indices.stride(0),
        source.stride(0),
        cache.block_table.stride(0),
        source.shape[1],
        cache.block_table.shape[1],
        states.numel(),
        host.shape[0],
        resident.shape[0] * resident.shape[1],
        n_windows,
        capacity,
        width,
        resident.shape[1],
        window,
        group,
        overlap,
    )
    torch.cumsum(counts, 0, dtype=torch.int32, out=bounds)
    words = row_bytes // (4 * parts)
    for part in range(parts):
        src = host.view(torch.int32)[..., part * words :]
        gpu = resident.view(torch.int32)[..., part * words :]
        for i in range(n_windows):
            _stage_selected[(capacity,)](
                src,
                gpu,
                slots.view(torch.int32),
                keys[i],
                None,
                None,
                host.shape[0],
                gpu.stride(0),
                resident.shape[1],
                words,
                triton.next_power_of_2(words),
                SOURCE_WORDS=row_bytes // 4,
                num_warps=2,
            )
            yield part, physical, bounds[i : i + 2]


def stream_prefill(cache, indices, requests, stream, row_bound: int):
    """Yield selected row tiles in attention order with bounded double buffering.

    Row ids are local to each tile. The consumer enqueues attention on the
    current stream before asking for the next tile. A buffer cannot be reused
    until that attention has finished reading it.
    """
    runtime = cache.runtime
    resident = cache.view.cache
    host = runtime.cache_ops.host
    rows, width = indices.shape
    row_bytes = host.shape[-1] * host.element_size()
    # If the union fits in the double-buffer budget, pack the entire
    # chunk once. Otherwise limit each tile by the worst case (no overlap).
    compact = (
        0 < row_bound < rows * width
        and row_bound * row_bytes <= 2 * _PREFILL_BUFFER_BYTES
    )
    tile = (
        rows
        if compact
        else min(rows, max(1, _PREFILL_BUFFER_BYTES // (width * row_bytes)))
    )
    buffers = min(2, triton.cdiv(rows, tile))
    capacity = row_bound if compact else tile * width
    slots = torch.empty(
        (buffers, capacity, host.shape[-1]), dtype=host.dtype, device=indices.device
    )
    keys = torch.empty((tile, width), dtype=torch.int32, device=indices.device)
    ids = torch.empty((buffers, tile, width), dtype=torch.int32, device=indices.device)
    first = torch.empty(
        host.shape[0] + resident.shape[0] * resident.shape[1],
        dtype=torch.int32,
        device=indices.device,
    )
    current = torch.accelerator.current_stream()
    stream.wait_stream(current)
    pending = None
    try:
        for start in range(0, rows, tile):
            i = (start // tile) % buffers
            part = slice(start, min(start + tile, rows))
            n = part.stop - start
            if start >= buffers * tile:
                stream.wait_stream(current)
            with stream:
                first.fill_(-1)
                _resolve(
                    indices[part],
                    requests[part],
                    runtime.request_state_indices,
                    cache.source_block_table,
                    cache.block_table,
                    None,
                    keys[:n],
                    None,
                    first,
                    host.shape[0],
                    resident,
                )
                if compact:
                    selected = first >= 0
                    offsets = selected.cumsum(0, dtype=torch.int32) - 1
                    first.copy_(
                        torch.where(selected & (offsets < capacity), offsets, -1)
                    )
                    _remap_selected[(triton.cdiv(n * width, 256),)](
                        keys,
                        first,
                        ids[i],
                        n * width,
                        256,
                    )
                words = row_bytes // 4
                _stage_selected[(first.numel() if compact else n * width,)](
                    host.view(torch.int32),
                    resident.view(torch.int32),
                    slots[i].view(torch.int32),
                    None if compact else keys,
                    first,
                    ids[i],
                    host.shape[0],
                    resident.stride(0) * resident.element_size() // 4,
                    resident.shape[1],
                    words,
                    triton.next_power_of_2(words),
                    num_warps=2,
                )
                ready = torch.Event()
                ready.record(stream)
            if pending is not None:
                event, result = pending
                current.wait_event(event)
                yield result
            pending = ready, (part, slots[i].unsqueeze(0), ids[i, :n])
        if pending is not None:
            event, result = pending
            current.wait_event(event)
            yield result
    finally:
        # Early termination must also protect buffers allocated on current.
        current.wait_stream(stream)
