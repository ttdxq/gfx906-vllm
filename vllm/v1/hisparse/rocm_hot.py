# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse hot-row replacement on gfx906."""

import torch

from vllm.triton_utils import tl, triton

# Limit each temporary directory to 8 MiB and all directories to 16 MiB.
MAX_HOST_ROWS = (8 << 20) // torch.int32.itemsize
MAX_DIRECTORY_ROWS = 2 * MAX_HOST_ROWS


@triton.jit
def _request_ranges(
    requests,
    states,
    valid_rows,
    ranges,
    rows,
    n_states,
    WIDTH: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    # Verification rows of each request are contiguous, but the split and
    # state permutation can change on every replay.
    req = tl.program_id(0)
    row = tl.arange(0, ROW_TILE)
    live = row < tl.minimum(rows, tl.load(valid_rows))
    match = tl.load(requests + row, live, other=-1) == req
    start = tl.min(tl.where(match, row, rows), 0)
    count = tl.sum(match.to(tl.int32), 0)
    state = tl.load(states + req)
    count = tl.where((state >= 0) & (state < n_states), count, 0)
    tl.store(ranges + req * 3, start * WIDTH)
    tl.store(ranges + req * 3 + 1, count * WIDTH)
    tl.store(ranges + req * 3 + 2, state)


@triton.jit
def _span(ranges, N: tl.constexpr):
    if ranges is None:
        return 0, N, 0
    else:
        base = ranges + tl.program_id(1) * 3
        return tl.load(base), tl.minimum(tl.load(base + 1), N), tl.load(base + 2)


@triton.jit
def _mark_first(host, first, ranges, host_limit, N: tl.constexpr, TILE: tl.constexpr):
    start, length, _ = _span(ranges, N)
    first += tl.program_id(1) * host_limit
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # _resolve_pages already bounds the physical IDs and masks resident and
    # padded rows. The first occurrence fixes the stable miss order.
    key = tl.load(host + start + pos, pos < length, other=-1)
    tl.atomic_min(first + key, pos, key >= 0, sem="relaxed")


@triton.jit
def _mark_hits(
    tags,
    lru,
    first,
    hits,
    totals,
    ranges,
    host_limit,
    SIZE: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    _, length, state = _span(ranges, N)
    if length == 0:
        return
    req = tl.program_id(1)
    first += req * host_limit
    tags += state * SIZE
    lru += state * SIZE
    hits += req * SIZE
    totals += req * (tl.cdiv(SIZE, TILE) + tl.cdiv(N, TILE))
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
    ranges,
    host_limit,
    SIZE: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    start, length, state = _span(ranges, N)
    if length == 0:
        return
    req = tl.program_id(1)
    host += start
    first += req * host_limit
    refs += req * N
    lru += state * SIZE
    hits += req * SIZE
    partition += req * SIZE
    totals += req * (tl.cdiv(SIZE, TILE) + tl.cdiv(N, TILE))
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
            tl.atomic_add(stats, count.to(tl.int64), sem="relaxed")
    else:
        # The second part of totals holds unique misses per input tile.
        pos = (tile - hot_tiles) * TILE + lanes
        key = tl.load(host + pos, pos < length, other=-1)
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
    ranges,
    table_stride,
    SIZE: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
):
    start, length, state = _span(ranges, N)
    if length == 0:
        return
    req = tl.program_id(1)
    host += start
    refs += req * N
    tags += state * SIZE
    lru += state * SIZE
    partition += req * SIZE
    totals += req * (tl.cdiv(SIZE, TILE) + tl.cdiv(N, TILE))
    victims += req * N
    table += req * table_stride
    source += start
    target += start
    counts += start // WIDTH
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
        age < length // WIDTH,
    )
    if tile == 0:
        tl.atomic_add(stats + 1, misses.to(tl.int64), sem="relaxed")
    if tile * TILE < N:
        before = tl.sum(tl.where(lanes < tile, local, 0), 0)
        key = tl.load(host + age, age < length, other=-1)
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
    ranges,
    table_stride,
    STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    start, length, _ = _span(ranges, N)
    if length == 0:
        return
    req = tl.program_id(1)
    gpu += start
    physical += start
    refs += req * N
    victims += req * N
    table += req * table_stride
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ref = tl.load(refs + pos, pos < N, other=N)
    # All occurrences of a miss share the victim chosen for the first one.
    victim = tl.load(victims + ref, (ref < N) & (ref >= 0), other=0)
    slot = tl.where(ref < 0, -1 - ref, victim)
    block = tl.load(table + slot // PAGE, ref < N, other=0)
    resident = tl.load(gpu + pos, pos < length, other=-1)
    hot = tl.where(block > 0, block * PAGE + slot % PAGE, -1)
    dest = tl.where(ref < N, hot, resident)
    tl.store(gpu + pos, dest, pos < length)
    attention = tl.where(dest >= 0, (dest // PAGE) * STRIDE + dest % PAGE, -1)
    tl.store(physical + pos, attention, pos < length)


def replace_rows_direct(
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
    requests,
    states,
    valid_rows,
    max_union_rows: int,
) -> None:
    """Group verification rows by request and reuse bounded directory storage."""
    rows, width = host.shape
    size = tags.shape[1]
    n = min(host.numel(), max_union_rows)
    tile = 256
    hot_tiles = triton.cdiv(size, tile)
    input_tiles = triton.cdiv(n, tile)
    num_reqs = min(rows, states.numel())
    group = min(MAX_DIRECTORY_ROWS // host_limit, num_reqs)
    launch = dict(num_warps=2, num_stages=1)
    ranges = None
    if states.numel() > 1:
        ranges = host.new_empty((num_reqs, 3))
        _request_ranges[(num_reqs,)](
            requests,
            states,
            valid_rows,
            ranges,
            rows,
            states.numel(),
            width,
            triton.next_power_of_2(rows),
            **launch,
        )
        counts.zero_()
        physical.fill_(-1)

    first = host.new_empty((group, host_limit))
    hits = tags.new_empty((group, size))
    partition = lru.new_empty((group, size))
    totals = tags.new_empty((group, hot_tiles + input_tiles))
    refs = host.new_empty((group, n))
    victims = torch.empty_like(refs)
    for offset in range(0, num_reqs, group):
        batch = min(group, num_reqs - offset)
        spans = ranges[offset:] if ranges is not None else None
        blocks = table[offset:]
        first[:batch].fill_(size)
        _mark_first[(input_tiles, batch)](
            host, first, spans, host_limit, n, tile, **launch
        )
        _mark_hits[(hot_tiles, batch)](
            tags, lru, first, hits, totals, spans, host_limit, size, n, tile, **launch
        )
        _partition_lru[(hot_tiles + input_tiles, batch)](
            host,
            first,
            refs,
            lru,
            hits,
            totals,
            partition,
            stats,
            spans,
            host_limit,
            size,
            n,
            tile,
            **launch,
        )
        _commit_swaps[(hot_tiles, batch)](
            host,
            refs,
            tags,
            lru,
            partition,
            totals,
            victims,
            blocks,
            source,
            target,
            counts,
            stats,
            spans,
            table.stride(0),
            size,
            n,
            width,
            page,
            tile,
            **launch,
        )
        _map_rows[(input_tiles, batch)](
            gpu,
            physical,
            refs,
            victims,
            blocks,
            spans,
            table.stride(0),
            stride,
            page,
            n,
            tile,
            **launch,
        )
