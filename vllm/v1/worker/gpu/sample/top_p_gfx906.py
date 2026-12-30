# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parallel top-p prefix sums for short batches on gfx906."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _scan_tiles(probs, parts, carries, vocab, SUMMARIZE: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    block = row * tl.num_programs(0) + tile
    idx = tl.arange(0, 1024)
    col = tile * 1024 + idx
    ptr = probs + row * vocab + col
    value = tl.load(ptr, col < vocab, other=0.0)

    # In ATen's multi-row scan, the carry is added to element zero
    # *before* the Sklansky tree. Save its ten right subtrees separately.
    if SUMMARIZE:
        tl.store(parts + block * 11 + idx, value, idx == 0)
    else:
        carry = tl.load(carries + block)
        value = tl.where(idx == 0, value + carry, value)
    for level in tl.static_range(10):
        step = 1 << level
        if SUMMARIZE:
            end = 2 * step - 1
            tl.store(parts + block * 11 + level + 1 + (idx - end), value, idx == end)
        left = tl.gather(value, tl.maximum((idx & ~(step - 1)) - 1, 0), axis=0)
        value = tl.where((idx & step) != 0, value + left, value)

    if not SUMMARIZE:
        tl.debug_barrier()
        tl.store(ptr, value, col < vocab)


@triton.jit
def _row_carries(parts, carries, tiles):
    base = tl.program_id(0) * tiles
    running = 0.0
    for i in range(tiles):
        tl.store(carries + base + i, running)
        for j in tl.static_range(11):
            running += tl.load(parts + (base + i) * 11 + j)


def cumsum_(probs: torch.Tensor) -> None:
    rows, vocab = probs.shape
    tiles = triton.cdiv(vocab, 1024)
    parts = probs.new_empty((rows, tiles, 11))
    carries = probs.new_empty((rows, tiles))
    grid = (tiles, rows)
    _scan_tiles[grid](probs, parts, carries, vocab, True, num_warps=2)
    _row_carries[(rows,)](parts, carries, tiles, num_warps=1)
    _scan_tiles[grid](probs, parts, carries, vocab, False, num_warps=2)
