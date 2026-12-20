# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-request HiSparse hot-row replacement on gfx906."""

import torch

from vllm.triton_utils import tl, triton

# The directory is per call, including on graph replay. Limit it to 8 MiB.
MAX_HOST_ROWS = (8 << 20) // torch.int32.itemsize


@triton.jit
def _mark_first(host, first, N: tl.constexpr, TILE: tl.constexpr):
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # _resolve_pages already bounds the physical IDs and masks resident and
    # padded rows. The first occurrence fixes the stable miss order.
    key = tl.load(host + pos, pos < N, other=-1)
    tl.atomic_min(first + key, pos, key >= 0, sem="relaxed")


@triton.jit
def _mark_hits(
    tags, lru, first, hits, totals, host_limit, SIZE: tl.constexpr, TILE: tl.constexpr
):
    tile = tl.program_id(0)
    age = tile * TILE + tl.arange(0, TILE)
    slot = tl.load(lru + age, age < SIZE, other=0).to(tl.int32)
    key = tl.load(tags + slot, age < SIZE, other=-1)
    pos = tl.load(first + key, (key >= 0) & (key < host_limit), other=-1)
    hit = (pos >= 0) & (pos < SIZE)
    # Each valid tag owns a unique slot. Negative entries now denote hits.
    tl.store(first + key, -1 - slot, hit)
    tl.store(hits + age, hit.to(tl.int32), age < SIZE)
    tl.store(totals + tile, tl.sum(hit.to(tl.int32), 0))


@triton.jit
def _partition_lru(
    host,
    first,
    refs,
    lru,
    hits,
    totals,
    partition,
    stats,
    SIZE: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    hot_tiles: tl.constexpr = tl.cdiv(SIZE, TILE)
    lanes = tl.arange(0, TILE)
    if tile < hot_tiles:
        # Stable partition by age, with protected slots first. There are at
        # most 128 tiles since LRU slot IDs are nonnegative signed int16.
        age = tile * TILE + lanes
        local = tl.load(totals + lanes, lanes < hot_tiles, other=0)
        count = tl.sum(local, 0)
        before = tl.sum(tl.where(lanes < tile, local, 0), 0)
        protected = tl.load(hits + age, age < SIZE, other=0)
        rank = before + tl.cumsum(protected, 0)
        dest = tl.where(protected != 0, rank - 1, count + age - rank)
        slot = tl.load(lru + age, age < SIZE, other=0)
        tl.store(partition + dest, slot, age < SIZE)
        if tile == 0:
            tl.store(stats, tl.load(stats) + count)
    else:
        # The second part of totals holds unique misses per input tile.
        pos = (tile - hot_tiles) * TILE + lanes
        key = tl.load(host + pos, pos < N, other=-1)
        ref = tl.load(first + key, key >= 0, other=N)
        tl.store(refs + pos, ref, pos < N)
        miss = (ref == pos) & (pos < N)
        tl.store(totals + tile, tl.sum(miss.to(tl.int32), 0))


@triton.jit
def _commit_swaps(
    host,
    refs,
    tags,
    lru,
    partition,
    totals,
    victims,
    table,
    source,
    target,
    counts,
    stats,
    SIZE: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    lanes = tl.arange(0, TILE)
    local = tl.load(
        totals + tl.cdiv(SIZE, TILE) + lanes, lanes < tl.cdiv(N, TILE), other=0
    )
    misses = tl.sum(local, 0)
    age = tile * TILE + lanes
    # Reverse the evicted suffix and prepend it to the retained LRU.
    new_age = tl.where(age < misses, SIZE - 1 - age, age - misses)
    updated = tl.load(partition + new_age, age < SIZE, other=0)
    tl.store(lru + age, updated, age < SIZE)
    tl.store(
        counts + age,
        tl.minimum(WIDTH, tl.maximum(0, misses - age * WIDTH)),
        age < N // WIDTH,
    )
    if tile == 0:
        tl.store(stats + 1, tl.load(stats + 1) + misses)
    if tile * TILE < N:
        before = tl.sum(tl.where(lanes < tile, local, 0), 0)
        key = tl.load(host + age, age < N, other=-1)
        ref = tl.load(refs + age, age < N, other=-1)
        miss = ref == age
        rank = before + tl.cumsum(miss.to(tl.int32), 0) - 1
        slot = tl.load(partition + SIZE - 1 - rank, miss, other=0).to(tl.int32)
        tl.store(victims + age, slot, miss)
        tl.store(tags + slot, key, miss)
        block = tl.load(table + slot // PAGE, miss, other=0)
        dest = tl.where(block > 0, block * PAGE + slot % PAGE, -1)
        tl.store(source + rank, key, miss)
        tl.store(target + rank, dest, miss)


@triton.jit
def _map_rows(
    gpu,
    physical,
    refs,
    victims,
    table,
    STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ref = tl.load(refs + pos, pos < N, other=N)
    # All occurrences of a miss share the victim chosen for the first one.
    victim = tl.load(victims + ref, (ref < N) & (ref >= 0), other=0)
    slot = tl.where(ref < 0, -1 - ref, victim)
    block = tl.load(table + slot // PAGE, ref < N, other=0)
    resident = tl.load(gpu + pos, pos < N, other=-1)
    hot = tl.where(block > 0, block * PAGE + slot % PAGE, -1)
    dest = tl.where(ref < N, hot, resident)
    tl.store(gpu + pos, dest, pos < N)
    attention = tl.where(dest >= 0, (dest // PAGE) * STRIDE + dest % PAGE, -1)
    tl.store(physical + pos, attention, pos < N)


def replace_single_request(
    host,
    gpu,
    table,
    tags,
    lru,
    stats,
    physical,
    stride,
    page,
    source,
    target,
    counts,
    host_limit: int,
) -> None:
    """Resolve translated rows with a temporary directory indexed by host row ID."""
    size = tags.numel()
    n = host.numel()
    tile = 256
    hot_tiles = triton.cdiv(size, tile)
    input_tiles = triton.cdiv(n, tile)
    first = host.new_full((host_limit,), size)
    hits = tags.new_empty(size)
    partition = torch.empty_like(lru)
    totals = tags.new_empty(hot_tiles + input_tiles)
    refs = torch.empty_like(host)
    victims = torch.empty_like(host)
    launch = dict(num_warps=2, num_stages=1)
    _mark_first[(input_tiles,)](host, first, n, tile, **launch)
    _mark_hits[(hot_tiles,)](
        tags, lru, first, hits, totals, host_limit, size, tile, **launch
    )
    _partition_lru[(hot_tiles + input_tiles,)](
        host, first, refs, lru, hits, totals, partition, stats, size, n, tile, **launch
    )
    _commit_swaps[(hot_tiles,)](
        host,
        refs,
        tags,
        lru,
        partition,
        totals,
        victims,
        table,
        source,
        target,
        counts,
        stats,
        size,
        n,
        host.shape[1],
        page,
        tile,
        **launch,
    )
    _map_rows[(input_tiles,)](
        gpu, physical, refs, victims, table, stride, page, n, tile, **launch
    )
