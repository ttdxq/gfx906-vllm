# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import functools
import math
from types import ModuleType

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.platforms import current_platform
from vllm.platforms.rocm import get_cdna_version, on_gfx906
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.platform_utils import num_compute_units

from .qsa_decode import launch_qsa, qsa_splitk_output, qsa_topk

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_TOPK_WORKSPACE_BYTES = 1024 * 1024
_CACHE_WORD_OFFSETS_MAX_BYTES = 80 * 1024 * 1024
# CDNA version -> (maximum rows, column tile, warps) for row scoring.
_ROWS_KERNEL_PROFILES = {3: (32, 32, 4), 4: (128, 128, 2)}


# FP8 K/V sparse attention on 128-CU CDNA4 (MI350P): (programs below, block_n,
# splits, warps) by programs before splitting. Entries without a profile keep
# the CDNA4 rule. Just above 512 programs one split is slower than the CDNA4
# rule, and up to 768 slower than two splits.
_FP8_FEW_CUS_PROFILES = (
    (16,),
    (24, 128, 16, 2),
    (32, 32, 16, 4),
    (48, 64, 16, 1),
    (64, 32, 16, 2),
    (96, 64, 8, 1),
    (128, 32, 8, 2),
    (192, 32, 8, 1),
    (256, 32, 4, 2),
    (384, 32, 4, 1),
    (513, 128, 1, 1),
    (640,),
    (769, 128, 2, 1),
    (math.inf, 128, 1, 1),
)


def _fp8_few_cus_profile(
    base_programs: int, cdna_version: int
) -> tuple[int, ...] | None:
    """(block_n, splits, warps) for FP8 dots on 128-CU CDNA4, else None."""
    if cdna_version != 4 or num_compute_units() > 128:
        return None
    profile = next(p for limit, *p in _FP8_FEW_CUS_PROFILES if base_programs < limit)
    return tuple(profile) or None


@triton.jit
def _qsa_accumulate_head(query_ptrs, in_request, keys, accumulator):
    query = tl.load(query_ptrs, mask=in_request[:, None], other=0.0)
    return tl.dot(query, keys, acc=accumulator, out_dtype=tl.float32)


@triton.jit
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    UPCAST_FP8: tl.constexpr,
    SINGLE_REQUEST: tl.constexpr = False,
    DOT_K_TILE: tl.constexpr = 0,
) -> None:
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_valid = rows < num_rows
    requests = tl.load(token_to_req_ptr + rows, mask=row_valid, other=-1)
    request_valid = row_valid & (requests >= 0) & (requests < num_requests)
    safe_requests = tl.minimum(tl.maximum(requests, 0), num_requests - 1)
    query_positions = tl.load(query_positions_ptr + rows, mask=row_valid, other=0)
    if SINGLE_REQUEST:
        req0 = tl.minimum(tl.maximum(tl.load(token_to_req_ptr), 0), num_requests - 1)
        sequence_lengths = tl.where(
            request_valid, tl.load(sequence_lengths_ptr + req0), 0
        )
    else:
        sequence_lengths = tl.load(
            sequence_lengths_ptr + safe_requests,
            mask=request_valid,
            other=0,
        )
    visible = tl.minimum(
        (query_positions + 1) // COMPRESS_RATIO,
        sequence_lengths // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_valid)
    if tl.program_id(1) * BLOCK_N >= tl.max(tl.where(row_valid, visible, 0), axis=0):
        return
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    column_valid = (columns < num_columns) & (logical_page < PAGE_TABLE_WIDTH)
    safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
    score = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    valid = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)

    # Rows are request-major. The single-request specialization scores one
    # page table directly, while mixed tiles visit each represented request.
    request_limit = (req0 + 1) if SINGLE_REQUEST else num_requests
    request = (
        req0
        if SINGLE_REQUEST
        else tl.min(tl.where(request_valid, safe_requests, num_requests), axis=0)
    )
    while request < request_limit:
        in_request = request_valid & (safe_requests == request)
        request_visible = tl.max(tl.where(in_request, visible, 0), axis=0)
        if SINGLE_REQUEST or tl.program_id(1) * BLOCK_N < request_visible:
            physical_page = tl.load(
                page_table_ptr
                + request * stride_table_req
                + safe_logical_page * stride_table_page,
                mask=column_valid,
                other=-1,
            )
            key_valid = (
                column_valid & (physical_page >= 0) & (physical_page < num_pages)
            )
            # physical_page * block stride can overflow int32 for large caches.
            safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
            key_rows = (
                k_cache_ptr
                + safe_physical_page * stride_cache_block
                + page_offset * stride_cache_token
            )
            if DOT_K_TILE:
                # Keep the FP32 sums per head so ReLU still follows the full dot.
                # Loading only a slice of the head dimension avoids gfx906 spills.
                head0 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                head1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                head2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                head3 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for start_dim in range(0, HEAD_DIM, DOT_K_TILE):
                    dim_tile = start_dim + tl.arange(0, DOT_K_TILE)
                    keys = tl.load(
                        key_rows[:, None] + dim_tile[None, :] * stride_cache_dim,
                        mask=key_valid[:, None],
                        other=0.0,
                    )
                    keys = tl.trans(keys)
                    query_ptrs = (
                        q_ptr
                        + rows[:, None] * stride_q_row
                        + dim_tile[None, :] * stride_q_dim
                    )
                    head0 = _qsa_accumulate_head(query_ptrs, in_request, keys, head0)
                    head1 = _qsa_accumulate_head(
                        query_ptrs + stride_q_head, in_request, keys, head1
                    )
                    head2 = _qsa_accumulate_head(
                        query_ptrs + 2 * stride_q_head, in_request, keys, head2
                    )
                    head3 = _qsa_accumulate_head(
                        query_ptrs + 3 * stride_q_head, in_request, keys, head3
                    )
                request_score = tl.maximum(head0, 0.0)
                request_score += tl.maximum(head1, 0.0)
                request_score += tl.maximum(head2, 0.0)
                request_score += tl.maximum(head3, 0.0)
            else:
                keys = tl.load(
                    key_rows[:, None] + dims[None, :] * stride_cache_dim,
                    mask=key_valid[:, None] & (dims[None, :] < HEAD_DIM),
                    other=0.0,
                )
                keys = tl.trans(keys)
                if UPCAST_FP8:
                    keys = keys.to(tl.bfloat16)
                else:
                    keys = keys.to(q_ptr.dtype.element_ty)
                request_score = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for head in tl.static_range(0, NUM_HEADS):
                    query = tl.load(
                        q_ptr
                        + rows[:, None] * stride_q_row
                        + head * stride_q_head
                        + dims[None, :] * stride_q_dim,
                        mask=in_request[:, None] & (dims[None, :] < HEAD_DIM),
                        other=0.0,
                    )
                    if UPCAST_FP8:
                        query = query.to(tl.bfloat16)
                    dot = tl.dot(query, keys, out_dtype=tl.float32)
                    request_score += tl.maximum(dot, 0.0)
            request_valid_2d = (
                in_request[:, None]
                & key_valid[None, :]
                & (columns[None, :] < visible[:, None])
            )
            score = tl.where(request_valid_2d, request_score, score)
            valid |= request_valid_2d
        if SINGLE_REQUEST:
            request = request_limit
        else:
            request = tl.min(
                tl.where(
                    request_valid & (safe_requests > request),
                    safe_requests,
                    num_requests,
                ),
                axis=0,
            )

    score /= score_divisor
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + columns[None, :],
        tl.where(valid, score, -float("inf")),
        mask=row_valid[:, None] & (columns[None, :] < num_columns),
    )


@triton.jit
def _qsa_mqa_paged_rows_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    limit = tl.minimum(visible, num_columns)
    # Only narrow the tile loop for bounded sequence lengths. Physical
    # page offsets below still need 64 bits even for short requests.
    if sequence_lengths_ptr.dtype.element_ty == tl.int32 and COMPRESS_RATIO > 1:
        limit = limit.to(tl.int32)
    if tl.program_id(1) * BLOCK_N >= limit:
        return
    # Reuse each head across the visible tiles assigned to this program.
    queries = ()  # type: tuple[tl.tensor, ...]
    for head in tl.static_range(0, NUM_HEADS):
        query = tl.load(
            q_ptr + row * stride_q_row + head * stride_q_head + dims * stride_q_dim,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        queries += (query,)
    # Graph capture reserves columns for the maximum context. Stripe
    # visible tiles over a bounded grid instead of launching empty work.
    for first in range(
        tl.program_id(1) * BLOCK_N,
        limit,
        tl.num_programs(1) * BLOCK_N,
    ):
        columns = first + tl.arange(0, BLOCK_N)
        logical_page = columns // PAGE_SIZE
        page_offset = columns % PAGE_SIZE
        valid = (
            (columns < num_columns)
            & (columns < visible)
            & (request >= 0)
            & (request < num_requests)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_req
            + safe_logical_page * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_pages)
        # physical_page * block stride can overflow int32 for large caches.
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        score = tl.zeros((BLOCK_N,), dtype=tl.float32)

        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        for head in tl.static_range(0, NUM_HEADS):
            query = queries[head]
            dot = tl.sum(keys * query[None, :], axis=1)
            score += tl.maximum(dot, 0.0)

        score /= score_divisor
        tl.store(
            logits_ptr + row * stride_logits_row + columns,
            tl.where(valid, score, -float("inf")),
            mask=columns < num_columns,
        )


@triton.jit
def _qsa_mqa_paged_pairs_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    num_rows,
    num_columns,
    num_pages,
    stride_logits_row,
    stride_cache_block,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One request, two query rows sharing a tile of packed FP16 keys.
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, 64)
    pages = columns // PAGE_SIZE
    physical = tl.load(
        page_table_ptr + pages,
        mask=(columns < num_columns) & (pages < PAGE_TABLE_WIDTH),
        other=-1,
    )
    valid = (physical >= 0) & (physical < num_pages)
    offsets = physical.to(tl.int64) * stride_cache_block + (columns % PAGE_SIZE) * 64
    keys = tl.load(
        k_cache_ptr + offsets[:, None] + dims[None, :], mask=valid[:, None], other=0
    )
    for local in tl.static_range(2):
        row = tl.program_id(0) * 2 + local
        if row < num_rows:
            position = tl.load(query_positions_ptr + row)
            request = tl.load(token_to_req_ptr + row)
            length = tl.where(request == 0, tl.load(sequence_lengths_ptr), 0)
            visible = tl.minimum(
                (position + 1) // COMPRESS_RATIO, length // COMPRESS_RATIO
            )
            if tl.program_id(1) == 0:
                tl.store(visible_blocks_ptr + row, visible)
            score = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for head in tl.static_range(4):
                query = tl.load(q_ptr + (row * 4 + head) * 64 + dims)
                # Pair only adjacent products, starting from zero. The FP32
                # sum then follows the row kernel's remaining reduction tree.
                pairs = tl.inline_asm_elementwise(
                    "v_dot2_f32_f16 $0, $1, $2, 0",
                    constraints="=v,v,v",
                    args=(keys, query[None, :]),
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                score += tl.maximum(tl.sum(pairs, axis=1), 0.0)
            tl.store(
                logits_ptr + row * stride_logits_row + columns,
                tl.where(valid, score / score_divisor, -float("inf")),
                mask=(columns < num_columns) & (columns < visible),
            )


@triton.jit
def _qsa_score_tile(scores_row, stride_column, ids, length, cutoff):
    scores = tl.load(
        scores_row + ids * stride_column, ids < length, other=-float("inf")
    )
    scores = tl.where(scores == scores, scores, -float("inf"))
    return (ids < length) & (scores > cutoff), (ids < length) & (scores == cutoff)


@triton.jit
def _qsa_write_groups(output, ids, above, equal, written, ties, K: tl.constexpr):
    keep = above | (equal & (tl.cumsum(equal.to(tl.int32)) <= ties))
    dest = written + tl.cumsum(keep.to(tl.int32)) - 1
    tl.store(output + dest, ids, keep & (dest < K))
    return tl.sum(keep.to(tl.int32), 0), tl.sum(equal.to(tl.int32), 0)


@triton.jit
def _qsa_select_ordered_groups(
    logits_ptr,
    lengths_ptr,
    blocks_ptr,
    stride_row,
    stride_column,
    stride_output,
    columns,
    K: tl.constexpr,
    K_TILE: tl.constexpr,
    TILE: tl.constexpr,
    HAVE_TOPK: tl.constexpr,
    cutoff_ptr=None,
):
    """Resolve cutoff ties by group index and emit groups in position order."""
    row = tl.program_id(0)
    length = tl.minimum(tl.load(lengths_ptr + row), columns)
    ranks = tl.arange(0, K_TILE)
    output = blocks_ptr + row * stride_output + ranks
    if length <= K:
        tl.store(output, tl.where(ranks < length, ranks, -1), ranks < K)
    else:
        offsets = tl.arange(0, TILE)
        scores_row = logits_ptr + row * stride_row
        if HAVE_TOPK:
            # Long rows already have a native selection. Its cutoff is
            # independent of the order in which tied groups were emitted.
            selected = tl.load(output, ranks < K, other=0)
            best = tl.load(
                scores_row + selected * stride_column,
                (ranks < K) & (selected >= 0) & (selected < length),
                other=-float("inf"),
            )
        else:
            scores = tl.load(
                scores_row + offsets * stride_column,
                offsets < length,
                other=-float("inf"),
            )
            scores = tl.where(scores == scores, scores, -float("inf"))
            best = tl.topk(scores, K_TILE)
        best = tl.where(best == best, best, -float("inf"))
        cutoff = tl.min(tl.where(ranks < K, best, float("inf")), 0)
        if cutoff_ptr is not None:
            tl.store(cutoff_ptr + row, cutoff)
            return
        ties = K - tl.sum(((ranks < K) & (best > cutoff)).to(tl.int32), 0)
        written = 0
        for start in range(0, length, TILE):
            ids = start + offsets
            above, equal = _qsa_score_tile(
                scores_row, stride_column, ids, length, cutoff
            )
            count, tied = _qsa_write_groups(
                blocks_ptr + row * stride_output, ids, above, equal, written, ties, K
            )
            written += count
            ties -= tied


@triton.jit
def _qsa_ordered_tiles(
    logits_ptr,
    lengths_ptr,
    blocks_ptr,
    cutoff_ptr,
    counts_ptr,
    stride_row,
    columns,
    K: tl.constexpr,
    TILE: tl.constexpr,
    PREFIX_TILE: tl.constexpr,
    COUNT: tl.constexpr,
):
    """Count above-cutoff and tied groups per tile, then scatter in causal order."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    tiles = tl.num_programs(1)
    length = tl.minimum(tl.load(lengths_ptr + row), columns)
    if length <= K:
        return
    ids = tile * TILE + tl.arange(0, TILE)
    cutoff = tl.load(cutoff_ptr + row)
    above, equal = _qsa_score_tile(
        logits_ptr + row * stride_row, 1, ids, length, cutoff
    )
    counts = counts_ptr + row * 2 * tiles
    if COUNT:
        tl.store(counts + tile, tl.sum(above.to(tl.int32), 0))
        tl.store(counts + tiles + tile, tl.sum(equal.to(tl.int32), 0))
    else:
        offsets = tl.arange(0, PREFIX_TILE)
        higher = tl.load(counts + offsets, offsets < tiles, other=0)
        tied = tl.load(counts + tiles + offsets, offsets < tile, other=0)
        # Earlier tiles take the first available cutoff ties.
        budget = K - tl.sum(higher, 0)
        previous = tl.sum(tied, 0)
        written = tl.sum(tl.where(offsets < tile, higher, 0), 0)
        written += tl.minimum(previous, budget)
        _qsa_write_groups(
            blocks_ptr + row * K, ids, above, equal, written, budget - previous, K
        )


# Counts and slice offsets follow the batch; one variant serves every shape.
@triton.jit(
    do_not_specialize=["rows", "num_requests"],
    do_not_specialize_on_alignment=[
        "block_indices_ptr",
        "query_positions_ptr",
        "token_to_req_ptr",
        "output_ptr",
    ],
)
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    if block_indices_ptr is None:
        block = block_rank
    else:
        safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
        block = tl.load(
            block_indices_ptr
            + row * stride_blocks_row
            + safe_rank * stride_blocks_column,
            mask=(row < rows) & is_expanded,
            other=-1,
        )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (
        (row < rows)
        & (columns < OUTPUT_WIDTH)
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


@triton.jit
def _qsa_cache_word_offsets_kernel(
    indices,
    block_table,
    token_to_req,
    query_positions,
    offsets,
    stride_indices_row,
    stride_table_req,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    WORDS_PER_PAGE: tl.constexpr,
    WORDS_PER_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(
        indices + row.to(tl.int64) * stride_indices_row + column, column < TOPK, -1
    )
    request = tl.load(token_to_req + row)
    safe_token = tl.maximum(token, 0)
    page = safe_token // PAGE_SIZE
    valid = (request >= 0) & (request < num_requests) & (token >= 0)
    valid &= page < PAGE_TABLE_WIDTH
    if query_positions is not None:
        valid &= token <= tl.load(query_positions + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    physical_page = tl.load(
        block_table + safe_request.to(tl.int64) * stride_table_req + page, valid, -1
    )
    valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
    word = (
        tl.where(valid, physical_page, 0) * WORDS_PER_PAGE
        + (safe_token % PAGE_SIZE) * WORDS_PER_TOKEN
    )
    tl.store(offsets + row * TOPK + column, tl.where(valid, word, -1), column < TOPK)


@triton.jit
def _load_qsa_int8_as_fp16(cache, offsets, valid, HEAD_DIM: tl.constexpr, scales=None):
    words = tl.arange(0, HEAD_DIM // 4)
    addresses = (cache + offsets).to(tl.pointer_type(tl.uint32))
    packed = tl.load(addresses[:, None] + words[None, :], valid[:, None], 0)
    # Flipping the sign bit biases each byte by 128. Appending 0x64 as
    # the FP16 high byte adds 1024. Subtract 1152 in pairs to recover the
    # four signed values exactly.
    lo, hi = tl.inline_asm_elementwise(
        "v_perm_b32 $0, $3, $2, $4\n"
        "v_perm_b32 $1, $3, $2, $5\n"
        "v_pk_add_f16 $0, $0, $6\n"
        "v_pk_add_f16 $1, $1, $6\n",
        constraints="=&v,=&v,v,v,v,v,v",
        args=(
            packed ^ 0x80808080,
            tl.full((), 0x64, tl.int32),
            tl.full((), 0x04010400, tl.int32),  # FP16 pairs for bytes 0 and 1.
            tl.full((), 0x04030402, tl.int32),  # FP16 pairs for bytes 2 and 3.
            tl.full((), 0xE480E480, tl.uint32),  # Two copies of -1152 in FP16.
        ),
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    a = lo.to(tl.uint16).to(tl.float16, bitcast=True)
    b = (lo >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    c = hi.to(tl.uint16).to(tl.float16, bitcast=True)
    d = (hi >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    if scales is not None:
        # Apply each FP32 value scale in the packed layout before redistributing
        # elements for the PV dot. Each product still rounds to FP16 once.
        a = (a.to(tl.float32) * scales[:, None]).to(tl.float16)
        b = (b.to(tl.float32) * scales[:, None]).to(tl.float16)
        c = (c.to(tl.float32) * scales[:, None]).to(tl.float16)
        d = (d.to(tl.float32) * scales[:, None]).to(tl.float16)
    return tl.interleave(tl.interleave(a, c), tl.interleave(b, d))


@triton.jit
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_cache_ptr,
    v_scale_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    rht_signs_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_ks_block,
    stride_ks_token,
    stride_ks_head,
    stride_vs_block,
    stride_vs_token,
    stride_vs_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    IS_INT8: tl.constexpr,
    IS_INT4: tl.constexpr = False,
    FUSE_QUERY_RHT: tl.constexpr = False,
    query_positions_ptr=None,
    PACKED_INT8: tl.constexpr = False,
    CACHE_WORD_OFFSETS: tl.constexpr = False,
    TRANSPOSE_PV: tl.constexpr = False,
    KV_HEADS_FIRST: tl.constexpr = False,
    window_bounds=None,
    window_state=None,
) -> None:
    row = tl.program_id(1) if KV_HEADS_FIRST else tl.program_id(0)
    kv_head = tl.program_id(0) if KV_HEADS_FIRST else tl.program_id(1)
    split_id = tl.program_id(2)
    if not CACHE_WORD_OFFSETS and window_bounds is None:
        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    packed_dim_offsets = tl.arange(0, HEAD_DIM // 2)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )
    if FUSE_QUERY_RHT:
        query = query.to(tl.float32)
        signs = tl.load(rht_signs_ptr + dim_offsets)
        query *= signs[None, :]
        for stage in tl.static_range(HEAD_DIM.bit_length() - 1):
            rht_step = 1 << stage
            query_partners = tl.broadcast_to(
                (dim_offsets ^ rht_step)[None, :], (BLOCK_M, HEAD_DIM)
            )
            partner = tl.gather(query, query_partners, axis=1)
            query = tl.where(
                (dim_offsets[None, :] & rht_step) == 0,
                query + partner,
                partner - query,
            )
        query = query.to(q_ptr.dtype.element_ty)
    if IS_INT4:
        query_sum = tl.sum(query.to(tl.float32), axis=1)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    if TRANSPOSE_PV:
        accumulator = tl.zeros((HEAD_DIM, BLOCK_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if window_bounds is not None:
        tl.static_assert(NUM_SPLITS == 1 and BLOCK_N == 16)
        split_tile_start = tl.load(window_bounds + row)
        split_tile_end = tl.load(window_bounds + num_rows + row)
        if (
            (split_tile_start < 0)
            | (split_tile_end > NUM_TILES)
            | (split_tile_start >= split_tile_end)
        ):
            return
        state_heads = row * NUM_QUERY_HEADS + first_head + head_offsets
        state = window_state + state_heads * (HEAD_DIM + 4)
        state_acc = state[:, None] + dim_offsets[None, :]
        if split_tile_start > 0:
            max_value = tl.load(state + HEAD_DIM)
            normalizer = tl.load(state + HEAD_DIM + 1)
            accumulator = tl.load(state_acc)
    if query_positions_ptr is not None:
        # The indexer packs complete causal groups and then the current tail.
        # No selected column can be at or beyond the visible prefix length.
        visible = tl.load(query_positions_ptr + row) + 1
        num_visible_tiles = tl.cdiv(tl.minimum(tl.maximum(visible, 0), TOPK), BLOCK_N)
        split_tile_end = tl.minimum(split_tile_end, num_visible_tiles.to(tl.int32))
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        if CACHE_WORD_OFFSETS:
            word_offset = tl.maximum(logical_token, 0).to(tl.int64)
            valid = logical_token >= 0
            k_offsets = word_offset * 4 + kv_head.to(tl.int64) * stride_k_head
            v_offsets = word_offset * 4 + kv_head.to(tl.int64) * stride_v_head
        elif window_bounds is not None:
            valid = (logical_token >= 0) & (logical_token < PAGE_SIZE)
            safe_page = tl.full((BLOCK_N,), 0, tl.int32)
            page_offset = tl.maximum(logical_token, 0)
            cache_head = kv_head
        else:
            safe_token = tl.maximum(logical_token, 0)
            logical_page = safe_token // PAGE_SIZE
            # HiSparse decode flattens the entire KV pool into one page.
            # Widen before multiplying by the K/V row strides.
            page_offset = (safe_token % PAGE_SIZE).to(tl.int64)
            valid = (
                (request >= 0)
                & (request < num_requests)
                & (logical_token >= 0)
                & (logical_page < PAGE_TABLE_WIDTH)
            )
            if (IS_INT8 or IS_INT4) and query_positions_ptr is not None:
                valid &= logical_token < visible
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            # Cache offsets can exceed int32 for large caches or padded pages.
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            cache_head = kv_head.to(tl.int64) if IS_INT8 or IS_INT4 else kv_head
            if PACKED_INT8:
                k_offsets = (
                    safe_page * stride_k_block
                    + page_offset * stride_k_token
                    + cache_head * stride_k_head
                )
                v_offsets = (
                    safe_page * stride_v_block
                    + page_offset * stride_v_token
                    + cache_head * stride_v_head
                )
        if PACKED_INT8:
            keys = tl.trans(
                _load_qsa_int8_as_fp16(k_cache_ptr, k_offsets, valid, HEAD_DIM)
            )
        elif IS_INT4:
            if CACHE_WORD_OFFSETS:
                key_base = k_offsets
                value_base = v_offsets
            else:
                key_base = (
                    safe_page * stride_k_block
                    + page_offset * stride_k_token
                    + cache_head * stride_k_head
                )
                value_base = (
                    safe_page * stride_v_block
                    + page_offset * stride_v_token
                    + cache_head * stride_v_head
                )
            key_packed = tl.load(
                k_cache_ptr + key_base[:, None] + packed_dim_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
            value_packed = tl.load(
                v_cache_ptr + value_base[:, None] + packed_dim_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
        else:
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + cache_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + cache_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        if IS_FP8:
            # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (an fp8
            # QK dot measured slower and less accurate on the NVIDIA port).
            keys = keys.to(query.dtype)
            # Dequant V to fp16 for the PV dot: P <= 1 (online softmax) so
            # fp16 has the range, its wider mantissa is more accurate, and
            # the fp8->fp16 upcast with an fp16 PV dot is faster.
            values = values.to(tl.float16)
        elif IS_INT8 or IS_INT4:
            if CACHE_WORD_OFFSETS:
                ks_offsets = word_offset + kv_head.to(tl.int64) * stride_ks_head
                vs_offsets = word_offset + kv_head.to(tl.int64) * stride_vs_head
            else:
                ks_offsets = (
                    safe_page * stride_ks_block
                    + page_offset * stride_ks_token
                    + cache_head * stride_ks_head
                )
                vs_offsets = (
                    safe_page * stride_vs_block
                    + page_offset * stride_vs_token
                    + cache_head * stride_vs_head
                )
            k_scales = tl.load(
                k_scale_cache_ptr + ks_offsets,
                mask=valid,
                other=0.0,
            )
            v_scales = tl.load(
                v_scale_cache_ptr + vs_offsets,
                mask=valid,
                other=0.0,
            )
            if IS_INT4:
                k_meta = k_scales.to(tl.int32, bitcast=True)
                v_meta = v_scales.to(tl.int32, bitcast=True)
                key_codes = tl.interleave(key_packed & 15, key_packed >> 4).to(tl.int32)
                value_codes = tl.interleave(value_packed & 15, value_packed >> 4).to(
                    tl.int32
                )
                k_zero = k_meta & 15
                v_zero = v_meta & 15
                keys = tl.trans(key_codes.to(query.dtype))
                values = value_codes.to(query.dtype)
                k_scales = (k_meta & -16).to(tl.float32, bitcast=True)
                v_scales = (v_meta & -16).to(tl.float32, bitcast=True)
            else:
                keys = keys.to(query.dtype)
            if PACKED_INT8:
                values = _load_qsa_int8_as_fp16(
                    v_cache_ptr, v_offsets, valid, HEAD_DIM, v_scales
                )
            elif not IS_INT4:
                values = (values.to(tl.float32) * v_scales[:, None]).to(query.dtype)
        if CACHE_WORD_OFFSETS:
            # Keep the packed K tile on the left of the dot on gfx906.
            scores = tl.trans(tl.dot(tl.trans(keys), tl.trans(query)))
        else:
            scores = tl.dot(query, keys)
        if IS_INT4:
            scores -= query_sum[:, None] * k_zero[None, :]
            # The unnormalized forward Hadamard on Q and K multiplies QK by D.
            scores *= k_scales[None, :] / HEAD_DIM
        elif IS_INT8:
            scores *= k_scales[None, :]
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if IS_INT4:
            value_probabilities = (probabilities * v_scales[None, :]).to(query.dtype)
            value_zero_correction = tl.sum(
                value_probabilities.to(tl.float32) * v_zero[None, :], axis=1
            )
        else:
            value_probabilities = probabilities
        if TRANSPOSE_PV:
            accumulator = tl.dot(
                tl.trans(values),
                tl.trans(value_probabilities.to(values.dtype)),
                acc=accumulator * alpha[None, :],
            )
            if IS_INT4:
                accumulator -= value_zero_correction[None, :]
        else:
            accumulator = tl.dot(
                value_probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
            if IS_INT4:
                accumulator -= value_zero_correction[:, None]
        if CACHE_WORD_OFFSETS:
            # Preserve the original FP32 sum after changing the dot layout.
            tl.static_assert(BLOCK_N == 16 or BLOCK_N == 64)
            sum_order: tl.constexpr = (
                (1, 32, 16, 8, 4, 2) if BLOCK_N == 64 else (8, 4, 2, 1)
            )
            sums = probabilities
            for step in tl.static_range(len(sum_order)):
                partners = tl.broadcast_to(
                    (column_offsets ^ sum_order[step])[None, :], (BLOCK_M, BLOCK_N)
                )
                sums += tl.gather(sums, partners, axis=1)
            tile_sum = tl.sum(tl.where(column_offsets[None, :] == 0, sums, 0.0), 1)
        else:
            tile_sum = tl.sum(probabilities, axis=1)
        if TRANSPOSE_PV:
            # Keep one FP32 rounding when software-pipelining the tile loop.
            normalizer = tl.fma(normalizer, alpha, tile_sum)
        else:
            normalizer = normalizer * alpha + tile_sum
        max_value = next_max

    if window_bounds is not None:  # noqa: SIM102 - compile out state writes
        if split_tile_end < NUM_TILES:
            tl.store(state_acc, accumulator)
            tl.store(state + HEAD_DIM, max_value)
            tl.store(state + HEAD_DIM + 1, normalizer)
            return
    if TRANSPOSE_PV:
        accumulator = tl.trans(accumulator)
    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


# On gfx906, Triton's 32-bit buffer loads can miscompile the combination of
# packed INT8 data, inline FP32 scales, and the sparse MFMA tile layouts.
# Keep the FP16/FP8 specialization and other architectures on their usual
# path. Compile the same attention body with global cache addressing on gfx906.
if HAS_TRITON:
    _qsa_sparse_paged_gqa_int8_gfx906_kernel = triton.jit(
        _qsa_sparse_paged_gqa_splitk_kernel.fn,
        do_not_specialize=[
            "k_cache_ptr",
            "v_cache_ptr",
            "k_scale_cache_ptr",
            "v_scale_cache_ptr",
        ],
    )


@triton.jit
def _qsa_fp8_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_QK_DOTS: tl.constexpr,
    FP8_PV_DOTS: tl.constexpr,
    P_SCALE: tl.constexpr,
    SCAN_BLOCK: tl.constexpr = 256,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    # Avoid loading padding rows at positions < topk
    split_start = split_tile_start * BLOCK_N
    split_end = tl.minimum(split_tile_end * BLOCK_N, TOPK)
    row_end = 0
    scan_start = split_end
    while (row_end == 0) & (scan_start > split_start):
        scan_start = tl.maximum(scan_start - SCAN_BLOCK, split_start)
        scan_columns = scan_start + tl.arange(0, SCAN_BLOCK)
        scan_tokens = tl.load(
            indices_ptr + row * stride_indices_row + scan_columns,
            mask=scan_columns < split_end,
            other=-1,
        )
        row_end = tl.max(tl.where(scan_tokens >= 0, scan_columns + 1, 0), axis=0)
    split_tile_end = tl.minimum(split_tile_end, tl.cdiv(row_end, BLOCK_N))

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    fp8_dtype: tl.constexpr = k_cache_ptr.dtype.element_ty
    if FP8_QK_DOTS:
        # e4m3 keeps 3 mantissa bits, so split each query row into hi + lo
        # parts: 4 + 4 significant bits hold a BF16 value's 8 almost exactly.
        query_f32 = query.to(tl.float32)
        query_amax = tl.maximum(tl.max(tl.abs(query_f32), axis=1), 1.0e-30)
        # The scale must be a power of two: any other scale fills the fp32
        # mantissa, and hi + lo keeps only 8 of its bits. 2^ceil(log2 amax)
        # / 2^7 puts the row max in (64, 128], below both e4m3 maxima (240
        # fnuz, 448 fn) even if log2 rounds the wrong way.
        query_scale = tl.math.exp2(tl.math.ceil(tl.math.log2(query_amax)) - 7.0)
        query_f32 = query_f32 / query_scale[:, None]
        query = query_f32.to(fp8_dtype)
        query_lo = (query_f32 - query.to(tl.float32)).to(fp8_dtype)
        score_scale = query_scale * softmax_scale_log2

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if IS_FP8 and not FP8_QK_DOTS:
            # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (an fp8
            # QK dot measured slower and less accurate on the NVIDIA port).
            keys = keys.to(query.dtype)
        if IS_FP8 and not FP8_PV_DOTS:
            # Dequant V to fp16 for the PV dot: P <= 1 (online softmax) so
            # fp16 has the range, its wider mantissa is more accurate, and
            # the fp8->fp16 upcast with an fp16 PV dot is faster.
            values = values.to(tl.float16)
        scores = tl.dot(query, keys)
        if FP8_QK_DOTS:
            scores = tl.dot(query_lo, keys, acc=scores)
            scores *= score_scale[:, None]
        else:
            # Scaling scores avoids re-quantizing a scaled query to BF16.
            scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if FP8_PV_DOTS:
            # The same hi + lo split for P; P_SCALE keeps small P and the lo
            # part out of the e4m3 subnormals and is divided out after the loop.
            p_scaled = probabilities * P_SCALE
            p_hi = p_scaled.to(fp8_dtype)
            p_lo = (p_scaled - p_hi.to(tl.float32)).to(fp8_dtype)
            accumulator = tl.dot(p_hi, values, acc=accumulator * alpha[:, None])
            accumulator = tl.dot(p_lo, values, acc=accumulator)
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    if FP8_PV_DOTS:
        accumulator = accumulator * (1.0 / P_SCALE)
    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    rht_signs_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    INVERSE_RHT: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    if INVERSE_RHT:
        # Match the standalone inverse transform's FP16/BF16 input rounding.
        merged = merged.to(output_ptr.dtype.element_ty).to(tl.float32)
        signs = tl.load(rht_signs_ptr + dim_offsets)
        for stage in tl.static_range(HEAD_DIM.bit_length() - 1):
            step = 1 << stage
            partner = tl.gather(merged, dim_offsets ^ step, axis=0)
            merged = tl.where(
                (dim_offsets & step) == 0, merged + partner, partner - merged
            )
        merged = merged * signs / HEAD_DIM
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block > 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


def _gfx906_prefill_score_layout(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    columns: int,
    single_row_decode: bool,
) -> tuple[bool, int]:
    tiled = (
        not single_row_decode
        and columns >= 2048
        and q.dtype == k_cache.dtype == torch.float16
        and q.shape[1:] == (4, 128)
        and on_gfx906()
    )
    # Offset aligned rows by one 64-byte line to avoid memory partition
    # conflicts. Keep the number of visible columns independent of the stride.
    stride = columns + 16 if tiled and columns % 32 == 0 else columns
    return tiled, stride


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
    single_row_decode: bool = False,
    *,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    single_request_batch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache.

    `single_row_decode` marks a batch of decode requests with one query row
    each and no prefill. gfx906 also uses row scoring for small or scattered
    batches and shares paged keys across rows for large FP16 prefills.

    Returns:
        `logits` `[rows, columns]` fp32 and `visible_blocks` `[rows]` int32.
        Logits at or past `visible_blocks[row]` are undefined; read only
        `[0, visible_blocks[row])`.

    """
    _validate_mqa(q)
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA scoring requires a GPU and Triton")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if torch.float32 in (q.dtype, k_cache.dtype):
        raise ValueError("QSA paged scoring takes bf16, fp16 or fp8 inputs")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if q.shape[0] and (not all(k_cache.shape[:2]) or not all(page_table.shape)):
        raise ValueError("QSA paged scoring cache and page table must be nonempty")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    tiled_shape, logit_stride = _gfx906_prefill_score_layout(
        q, k_cache, columns, single_row_decode
    )
    if workspace is None:
        logits = torch.empty(
            (q.shape[0], logit_stride), dtype=torch.float32, device=q.device
        )
        visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    else:
        logits = workspace[0][: q.shape[0]]
        visible_blocks = workspace[1][: q.shape[0]]
    if logit_stride != columns:
        logits = logits[:, :columns]
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    rows_profile = (
        _ROWS_KERNEL_PROFILES.get(get_cdna_version()) if single_row_decode else None
    )
    gfx906 = on_gfx906()
    tiled_gfx906 = tiled_shape and q.shape[0] >= max(256, 16 * page_table.shape[0])
    # Long contexts can fit fewer than 256 rows in the score workspace.
    # Retain row scoring for decode and the sampled MTP row.
    if (
        tiled_shape
        and 16 <= q.shape[0] < 256
        and page_table.shape[0] == 1
        and page_table.stride(1) == 1
        and q.is_contiguous()
        and k_cache.stride(1) == 128
        and k_cache.stride(3) == 1
        and k_cache.stride(0) % 8 == 0
        and q.data_ptr() % 16 == k_cache.data_ptr() % 16 == 0
    ):
        block_n = 64
        launch_qsa(
            _qsa_mqa_paged_pairs_kernel,
            (triton.cdiv(q.shape[0], 2), triton.cdiv(columns, block_n)),
            q.view(torch.int32),
            k_cache.squeeze(2).view(torch.int32),
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            visible_blocks,
            logits,
            q.shape[0],
            columns,
            k_cache.shape[0],
            logits.stride(0),
            k_cache.stride(0) // 2,
            float(score_divisor),
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            COMPRESS_RATIO=compress_ratio,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=1,
        )
        return logits, visible_blocks
    if gfx906 and not tiled_gfx906:
        # Amortize page lookups over wider tiles for the four-head FP16 indexer.
        wide_rows = (
            q.shape[1:] == (4, 128) and q.dtype == k_cache.dtype == torch.float16
        )
        rows_profile = (q.shape[0], 64 if wide_rows else 32, 4)
    if rows_profile is not None and q.shape[0] <= rows_profile[0]:
        # Rows from different requests share no keys, so a 16-row tl.dot tile is
        # mostly padding.
        _, block_n, rows_warps = rows_profile
        column_tiles = triton.cdiv(columns, block_n)
        if gfx906:
            # Bound empty work for short requests in a long-context graph.
            # Leave enough independent tiles to fill the CUs at small M.
            column_tiles = min(column_tiles, max(64, triton.cdiv(768, q.shape[0])))
        launch_qsa(
            _qsa_mqa_paged_rows_kernel,
            (q.shape[0], column_tiles),
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            visible_blocks,
            logits,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(3),
            page_table.stride(0),
            page_table.stride(1),
            logits.stride(0),
            columns,
            k_cache.shape[0],
            page_table.shape[0],
            float(score_divisor),
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            BLOCK_N=block_n,
            BLOCK_D=triton.next_power_of_2(q.shape[2]),
            COMPRESS_RATIO=compress_ratio,
            num_warps=rows_warps,
        )
        return logits, visible_blocks
    # The gfx906 single-request specialization can reuse each key across
    # 16 queries without spilling. Keep mixed-request tiles narrow.
    single_request = tiled_gfx906 and (page_table.shape[0] == 1 or single_request_batch)
    block_m = 8 if tiled_gfx906 and not single_request else 16
    block_n = 64
    warps = 2 if tiled_gfx906 else 4
    grid = (triton.cdiv(q.shape[0], block_m), triton.cdiv(columns, block_n))
    launch_qsa(
        _qsa_mqa_paged_kernel,
        grid,
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        UPCAST_FP8=(
            q.dtype == current_platform.fp8_dtype() and get_cdna_version() != 3
        ),
        SINGLE_REQUEST=single_request,
        DOT_K_TILE=16 if tiled_gfx906 else 0,
        num_warps=warps,
    )
    return logits, visible_blocks


def expand_qsa_block_indices_cuda(
    block_indices: torch.Tensor | None,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand selected blocks, or all visible blocks when selection is implicit."""
    if (
        not HAS_TRITON
        or not query_positions.is_cuda
        or (block_indices is not None and not block_indices.is_cuda)
    ):
        raise RuntimeError("QSA index expansion requires a GPU and Triton")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    rows = query_positions.numel()
    if block_indices is not None and block_indices.shape != (rows, block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    if out is None:
        out = torch.empty(
            (rows, output_width),
            dtype=torch.int32,
            device=query_positions.device,
        )
    elif out.shape != (rows, output_width):
        raise ValueError("QSA expansion output has an invalid shape")
    if not rows:
        return out
    column_block = 256
    launch_qsa(
        _expand_qsa_indices_kernel,
        (rows, triton.cdiv(output_width, column_block)),
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0) if block_indices is not None else 0,
        block_indices.stride(1) if block_indices is not None else 0,
        out.stride(0),
        out.stride(1),
        rows,
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )
    return out


_unit_scales: dict[tuple, torch.Tensor] = {}

# AITER's FlyDSL scorer takes calls of more than this many rows (as in AITER's
# own dispatch) and addresses each buffer with signed 32-bit byte offsets (the
# logits of a call stay under _LOGITS_WORKSPACE_BYTES).
_FLYDSL_SCORES_MIN_ROWS = 256
_FLYDSL_SCORES_MAX_BYTES = 2**31 - 1


@functools.cache
def _flydsl_scorer() -> ModuleType | None:
    """AITER's FlyDSL QSA scorer layout module on gfx950, else None."""
    if get_cdna_version() != 4:
        return None
    try:
        from aiter.ops.flydsl.kernels.mqa_logits import qsa_flydsl_layout
    except ImportError:
        return None
    return qsa_flydsl_layout


def _flydsl_layout(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`k_cache` and `page_table` in the FlyDSL scorer's 16-row page layout.

    The scorer hard-codes 16 compressed rows per page; a page with a multiple
    of 16 rows is read as that many 16-row pages. It addresses the cache with
    signed 32-bit byte offsets from its base. A cache that is not one
    contiguous tensor within that range, such as a view into the shared KV
    buffer, is first copied: the pages `page_table` names, in its order.
    Returns None when the scorer is unavailable or cannot serve these
    operands.
    """
    scorer = _flydsl_scorer()
    if scorer is None or not (
        q.dtype == k_cache.dtype == torch.bfloat16
        and q.shape[1:] == (scorer.Q_HEADS, scorer.HDIMS)
        and q.is_contiguous()
        and k_cache.shape[2:] == (1, scorer.HDIMS)
        and k_cache.shape[1] % scorer.PAGE_SIZE == 0
        and compress_ratio == scorer.COMPRESS_RATIO
        and page_table.dtype == torch.int32
    ):
        return None
    page_bytes = math.prod(k_cache.shape[1:]) * k_cache.element_size()
    if not (
        k_cache.is_contiguous()
        and k_cache.shape[0] * page_bytes <= _FLYDSL_SCORES_MAX_BYTES
    ):
        if page_table.numel() * page_bytes > _FLYDSL_SCORES_MAX_BYTES:
            return None
        # Entries the Triton kernel would skip (negative or past the cache)
        # become -1, which the scorer skips too.
        valid = (page_table >= 0) & (page_table < k_cache.shape[0])
        k_cache = k_cache.index_select(
            0, page_table.clamp(0, k_cache.shape[0] - 1).flatten()
        )
        page_table = torch.where(
            valid,
            torch.arange(
                page_table.numel(), dtype=torch.int32, device=page_table.device
            ).view(page_table.shape),
            -1,
        )
    sub_pages = k_cache.shape[1] // scorer.PAGE_SIZE
    sub_page_table = (
        page_table.unsqueeze(-1) * sub_pages
        + torch.arange(sub_pages, dtype=torch.int32, device=page_table.device)
    ).flatten(1)
    return (
        k_cache.view(-1, scorer.PAGE_SIZE, 1, k_cache.shape[3]),
        sub_page_table,
    )


def _unit_scale_plane(k_cache: torch.Tensor) -> torch.Tensor:
    """FP32 ones [pages, page_size, 1]: the scale plane of an unscaled FP8 cache."""
    key = (k_cache.device, tuple(k_cache.shape[:3]))
    scale = _unit_scales.get(key)
    if scale is None:
        scale = _unit_scales[key] = torch.ones(
            k_cache.shape[:3], dtype=torch.float32, device=k_cache.device
        )
    return scale


def _use_aiter_mqa(
    q: torch.Tensor, k_cache: torch.Tensor, page_table: torch.Tensor
) -> bool:
    """Whether AITER's QSA scorer takes this call (ROCm, bf16 keys of Q's dtype
    or E4M3FN keys and Q, contiguous rows, AITER enabled and installed).
    An FP8 cache's unit scale plane is made eagerly: a graph capture that would
    allocate it scores with the Triton kernel."""
    if (
        k_cache.dtype != torch.bfloat16
        and (k_cache.device, tuple(k_cache.shape[:3])) not in _unit_scales
        and torch.cuda.is_current_stream_capturing()
    ):
        return False
    if not (
        current_platform.is_rocm()
        and rocm_aiter_ops.is_enabled()
        and q.dtype == k_cache.dtype
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and q.stride(2) == 1
        and k_cache.stride(3) == 1
        and page_table.stride(1) == 1
    ):
        return False
    try:
        import aiter.ops.qsa  # noqa: F401
    except ImportError:
        return False
    return True


def qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    single_row_decode: bool = False,
    max_seq_len: int | None = None,
    draft_rows: torch.Tensor | None = None,
    single_request_batch: bool = False,
    has_prefill: bool = False,
) -> torch.Tensor:
    """Score, select, and expand QSA indices without host synchronization.

    `max_seq_len` bounds the scored columns to the batch's longest sequence;
    without it every column of `page_table` is scored. `has_prefill` marks a
    batch with prefill rows: AITER scores its calls of more than 256 rows
    with its FlyDSL kernel when that takes them.
    """
    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    columns = page_table.shape[1] * k_cache.shape[1]
    if max_seq_len is not None:
        columns = min(columns, triton.cdiv(max_seq_len, compress_ratio))
    if columns == 0:
        return out.fill_(-1)
    block_topk = token_topk // compress_ratio
    if (
        current_platform.is_rocm()
        and max_seq_len is not None
        and max_seq_len // compress_ratio <= min(block_topk, columns)
    ):
        # ROCm top-k emits every visible group in positional order when all
        # fit. The open group's causal tail is expanded in the same launch.
        return expand_qsa_block_indices_cuda(
            None,
            query_positions,
            sequence_lengths,
            token_to_req,
            compress_ratio,
            token_topk,
            out,
        )
    tiled_shape, logit_stride = _gfx906_prefill_score_layout(
        q, k_cache, columns, single_row_decode
    )
    rows_per_chunk = max(
        1, _LOGITS_WORKSPACE_BYTES // (logit_stride * torch.float32.itemsize)
    )
    chunk_rows = min(rows, rows_per_chunk)
    # A long context can make every score slice too short for tiled dots.
    # Keep that row kernel's accumulation order when scoring just the MTP
    # row, and leave the index at its original offset for the next draft.
    sampled = None
    if (
        draft_rows is not None
        and 0 < draft_rows.numel() < rows
        and tiled_shape
        and chunk_rows < 256
        and page_table.shape[0] == 1
    ):
        sampled = draft_rows[:1]
        q = q.index_select(0, sampled)
        token_to_req = token_to_req.index_select(0, sampled)
        query_positions = query_positions.index_select(0, sampled)
        rows = chunk_rows = 1
        draft_out = out
        out = out.new_empty((1, output_width))
    blocks_buffer = torch.empty(
        (chunk_rows, block_topk), dtype=torch.int32, device=q.device
    )
    topk_workspace = (
        torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device)
        if current_platform.is_cuda()
        else None
    )
    # Scoring, selection, and expansion are ordered on the current stream.
    score_workspace = None
    if rows > chunk_rows:
        score_workspace = (
            torch.empty(
                (chunk_rows, logit_stride), dtype=torch.float32, device=q.device
            ),
            torch.empty(chunk_rows, dtype=torch.int32, device=q.device),
        )
    use_aiter = _use_aiter_mqa(q, k_cache, page_table)
    flydsl_layout = None
    if use_aiter and has_prefill and columns and chunk_rows > _FLYDSL_SCORES_MIN_ROWS:
        # Built once; a non-contiguous cache is gathered into a copy here, so
        # only the pages the scored columns can reach are taken.
        pages = -(-columns // k_cache.shape[1])
        flydsl_layout = _flydsl_layout(
            q, k_cache, page_table[:, :pages], compress_ratio
        )
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        if use_aiter:
            from aiter.ops.qsa import qsa_paged_mqa_logits

            # Same scores and visible counts; MFMA kernels that read a request's
            # keys once per call (stacked heads for <= 256 rows). FP8 keys take
            # a unit scale plane and Q in bf16 (both exact).
            fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)
            scored_cache, scored_table = k_cache, page_table
            flydsl = (
                flydsl_layout is not None
                and row_end - row_start > _FLYDSL_SCORES_MIN_ROWS
            )
            if flydsl:
                assert flydsl_layout is not None
                scored_cache, scored_table = flydsl_layout
            logits, visible_blocks = qsa_paged_mqa_logits(
                q[row_slice].to(torch.bfloat16) if fp8 else q[row_slice],
                scored_cache,
                scored_table,
                token_to_req[row_slice],
                query_positions[row_slice],
                sequence_lengths,
                compress_ratio,
                max_columns=columns,
                stacked_decode=True,
                compressed_k_scale=_unit_scale_plane(k_cache) if fp8 else None,
                allow_flydsl=flydsl,
            )
        else:
            logits, visible_blocks = qsa_mqa_paged(
                q[row_slice],
                k_cache,
                page_table,
                token_to_req[row_slice],
                query_positions[row_slice],
                sequence_lengths,
                compress_ratio,
                num_columns=columns,
                single_row_decode=single_row_decode,
                workspace=score_workspace,
                single_request_batch=single_request_batch,
            )
        blocks = blocks_buffer[: row_end - row_start]
        use_cooperative_topk = (
            current_platform.is_cuda()
            and blocks.shape[0] <= 32
            and logits.stride(0) % 4 == 0
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        if use_cooperative_topk:
            torch.ops._C.cooperative_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        elif current_platform.is_cuda():
            torch.ops._C.persistent_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        elif logits.is_cuda and current_platform.is_rocm() and block_topk > 0:
            k_tile = triton.next_power_of_2(block_topk)
            have_topk = columns > 2048
            if have_topk:
                qsa_topk(
                    ops.top_k_per_row_decode,
                    logits,
                    1,
                    visible_blocks,
                    blocks,
                    blocks.shape[0],
                    logits.stride(0),
                    logits.stride(1),
                    block_topk,
                )
            tile = 1024 if have_topk else max(k_tile, triton.next_power_of_2(columns))
            tiles = triton.cdiv(columns, tile)
            cutoff = None
            if 8 <= tiles <= 256 and blocks.shape[0] <= 32 and on_gfx906():
                cutoff = torch.empty(
                    blocks.shape[0], dtype=logits.dtype, device=q.device
                )
            launch_qsa(
                _qsa_select_ordered_groups,
                (blocks.shape[0],),
                logits,
                visible_blocks,
                blocks,
                logits.stride(0),
                logits.stride(1),
                blocks.stride(0),
                columns,
                K=block_topk,
                K_TILE=k_tile,
                TILE=tile,
                HAVE_TOPK=have_topk,
                cutoff_ptr=cutoff,
            )
            if cutoff is not None:
                counts = torch.empty(
                    (blocks.shape[0], 2 * tiles), dtype=torch.int32, device=q.device
                )
                for count in (True, False):
                    launch_qsa(
                        _qsa_ordered_tiles,
                        (blocks.shape[0], tiles),
                        logits,
                        visible_blocks,
                        blocks,
                        cutoff,
                        counts,
                        logits.stride(0),
                        columns,
                        K=block_topk,
                        TILE=tile,
                        PREFIX_TILE=triton.next_power_of_2(tiles),
                        COUNT=count,
                    )
        else:
            qsa_topk(
                ops.top_k_per_row_decode,
                logits,
                1,
                visible_blocks,
                blocks,
                blocks.shape[0],
                logits.stride(0),
                logits.stride(1),
                block_topk,
            )
        # Only the selected blocks are needed for expansion.
        del logits, visible_blocks
        expand_qsa_block_indices_cuda(
            blocks,
            query_positions[row_slice],
            sequence_lengths,
            token_to_req[row_slice],
            compress_ratio,
            token_topk,
            out[row_slice],
        )
    if sampled is not None:
        return draft_out.index_copy_(0, sampled, out)
    return out


def _is_window_device(device: torch.device) -> bool:
    if device.type != "cuda" or not on_gfx906():
        return False
    arch = torch.cuda.get_device_properties(device).gcnArchName
    return (
        arch.split(":")[0] == "gfx906"
        and torch.cuda.get_allocator_backend() == "native"
        and not torch.cuda.is_current_stream_capturing()
    )


def supports_qsa_window(
    q: torch.Tensor, kv: torch.Tensor, kv_heads: int, *, staged: bool = False
) -> bool:
    return (
        q.ndim == 3
        # Each pass must use the single-split 16-column reduction.
        and q.shape[0] * kv_heads > 512
        and q.shape[0] <= 8192
        and (kv_heads == 2 or (staged and kv_heads == 1))
        and q.shape[1:] == (8 * kv_heads, 256)
        and q.dtype == kv.dtype == torch.float16
        and q.device == kv.device
        and _is_window_device(q.device)
    )


def _validate_qsa_window(
    q: torch.Tensor,
    indices: torch.Tensor,
    requests: torch.Tensor,
    bounds: torch.Tensor | None,
    state: torch.Tensor | None,
) -> None:
    rows, heads, dim = q.shape
    if bounds is None or state is None:
        raise ValueError("QSA window bounds and state must be supplied together")
    for tensor, shape, dtype in (
        (bounds, (2, rows), torch.int32),
        (state, (rows, heads, dim + 4), torch.float32),
        (indices, (rows, indices.shape[1]), torch.int32),
        (requests, (rows,), torch.int32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != q.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"QSA window requires contiguous {dtype} {shape} on {q.device}"
            )


def _qsa_fp8_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged bf16 or fp8 K/V caches."""
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA sparse attention requires a GPU and Triton")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    is_fp8 = k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    assert q.dtype in (torch.bfloat16, torch.float16)
    assert k_cache.dtype == v_cache.dtype
    assert is_fp8 or k_cache.dtype == q.dtype, (
        "QSA sparse attention requires K/V in the query dtype or FP8-e4m3"
    )
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    base_programs = q.shape[0] * k_cache.shape[2]
    cdna_version = get_cdna_version()
    cdna_bf16 = cdna_version in (3, 4) and k_cache.dtype == torch.bfloat16
    # With FP8 K/V on CDNA3/4 the QK dot runs as FP8 MFMA on hi + lo e4m3
    # parts of the query, and K is never widened. On CDNA4 the PV dot does the
    # same with P; on CDNA3 those two dots cost more than widening V to FP16.
    # A full head group under 32 programs runs faster on CDNA3 with K/V widened.
    fp8_qk_dots = (
        cdna_version in (3, 4)
        and is_fp8
        and not (cdna_version == 3 and base_programs < 32 and block_m >= 16)
    )
    fp8_pv_dots = fp8_qk_dots and cdna_version == 4
    if cdna_bf16 or fp8_qk_dots:
        # tl.dot with fewer than 16 rows is slow on CDNA3/4; pad the head group.
        block_m = max(block_m, 16)
    small_profile_limit = 8 if block_m <= 8 else 4

    few_cus_profile = (
        _fp8_few_cus_profile(base_programs, cdna_version) if fp8_qk_dots else None
    )
    if few_cus_profile:
        block_n, target_splits, partial_warps = few_cus_profile
    elif fp8_qk_dots and base_programs < 32:
        block_n, partial_warps = 32, 4
        target_splits = 64 if base_programs <= small_profile_limit else 32
    elif fp8_qk_dots and cdna_version == 3:
        # 64-wide tiles and one warp, with enough splits for about 1024 programs.
        block_n, partial_warps = 64, 1
        target_splits = min(16, triton.next_power_of_2(-(-1024 // base_programs)))
    elif fp8_qk_dots and base_programs <= 128:
        block_n, partial_warps = 32, 2
        target_splits = triton.next_power_of_2(-(-1024 // base_programs))
    elif fp8_qk_dots:
        block_n, partial_warps = 64, 1
        target_splits = min(4, triton.next_power_of_2(-(-2048 // base_programs)))
    elif cdna_bf16 and base_programs >= 32:
        # Narrow tiles, one warp, and enough splits for about 2048 programs.
        # CDNA4 decode prefers about 1024 programs with four warps.
        block_n = 16
        target_splits = min(16, triton.next_power_of_2(-(-2048 // base_programs)))
        partial_warps = 2 if base_programs <= 128 else 1
        if cdna_version == 4 and base_programs <= 128:
            target_splits = triton.next_power_of_2(-(-1024 // base_programs))
            partial_warps = 4
    # The shared profiles were tuned on GB300 for the Qwen-Air TP1, TP2, and TP4
    # attention shapes. Narrow tiles favor decode; wide tiles improve throughput
    # for prefill.
    elif base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2
        if cdna_version in (3, 4):
            # Two warps fault on gfx942 with FP16 K/V and 8-row head groups.
            partial_warps = 1
    # gfx942 and gfx950 have a 64 KiB LDS limit. One software-pipelining
    # stage keeps the wide TP4 tile within that shared-memory budget.
    partial_stages = 1 if current_platform.is_rocm() else 2

    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_fp8_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_FP8=is_fp8,
        FP8_QK_DOTS=fp8_qk_dots,
        FP8_PV_DOTS=fp8_pv_dots,
        # P <= 1: the largest power of two below both e4m3 maxima (240, 448).
        P_SCALE=128.0 if fp8_pv_dots else 1.0,
        num_warps=partial_warps,
        num_stages=partial_stages,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        None,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    query_positions: torch.Tensor | None = None,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
    batch_rows: int | None = None,
    window_bounds: torch.Tensor | None = None,
    window_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA over paged K/V caches.

    INT8 caches require FP32 per-token, per-KV-head scale caches with shape
    [num_blocks, page_size, num_kv_heads].

    With query positions, columns beyond each row's causal prefix must be
    padding, as produced by the QSA indexer.
    """
    if k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        return _qsa_fp8_attention(
            q, k_cache, v_cache, logical_indices, block_table, token_to_req, out
        )
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA sparse attention requires a GPU and Triton")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    if window_bounds is not None or window_state is not None:
        _validate_qsa_window(
            q, logical_indices, token_to_req, window_bounds, window_state
        )
        if (
            not supports_qsa_window(q, k_cache, k_cache.shape[2], staged=True)
            or k_cache.shape[0] != 1
            or v_cache.dtype != q.dtype
            or v_cache.device != q.device
            or block_table.shape != (1, 1)
            or block_table.dtype != torch.int32
            or block_table.device != q.device
            or query_positions is not None
            or batch_rows is not None
            or k_scale_cache is not None
            or v_scale_cache is not None
        ):
            raise ValueError("QSA windows require single-page gfx906 FP16 prefill")
    is_int4 = k_cache.dtype == torch.uint8
    packing = 2 if is_int4 else 1
    if q.shape[2] != packing * k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    is_fp8 = k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    is_int8 = k_cache.dtype == torch.int8
    assert q.dtype in (torch.float16, torch.bfloat16)
    assert k_cache.dtype == v_cache.dtype
    assert is_fp8 or is_int8 or is_int4 or k_cache.dtype == q.dtype, (
        "QSA sparse attention requires matching 16-bit, FP8-e4m3, INT4 or INT8 K/V"
    )
    if is_int8 or is_int4:
        if k_scale_cache is None or v_scale_cache is None:
            raise ValueError("QSA quantized attention requires K/V scale caches")
        for scale_cache in (k_scale_cache, v_scale_cache):
            if (
                scale_cache.shape != k_cache.shape[:3]
                or scale_cache.dtype != torch.float32
                or scale_cache.device != q.device
            ):
                raise ValueError("QSA scale caches must match K/V token heads")
        k_scale_strides = k_scale_cache.stride()
        v_scale_strides = v_scale_cache.stride()
    else:
        if k_scale_cache is not None or v_scale_cache is not None:
            raise ValueError("QSA scale caches require INT4 or INT8 K/V caches")
        k_scale_strides = v_scale_strides = (0, 0, 0)
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    if query_positions is not None:
        assert query_positions.shape == token_to_req.shape
        assert query_positions.device == q.device
        assert query_positions.is_contiguous()
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    if not q.shape[0]:
        return out

    # Keep the same split/reduction order across streamed prefill tiles.
    if batch_rows is None:
        batch_rows = q.shape[0]
    group_size = q.shape[1] // k_cache.shape[2]
    fuse_query_rht = (
        is_int4
        and on_gfx906()
        and q.dtype == torch.float16
        and head_dim == 256
        and group_size == 8
        and batch_rows <= 8
    )
    rht_signs = None
    if is_int4:
        from vllm.v1.attention.ops.int4_per_token_head import single_rht

        if fuse_query_rht:
            from vllm.v1.attention.ops.int4_per_token_head import _get_rht_signs

            rht_signs = _get_rht_signs(head_dim, 0, q.device)
        else:
            q = single_rht(q)
    block_m = triton.next_power_of_2(group_size)
    base_programs = batch_rows * k_cache.shape[2]
    cdna_version = get_cdna_version()
    cdna_bf16 = cdna_version in (3, 4) and q.dtype == torch.bfloat16 and not is_fp8
    if cdna_bf16:
        block_m = max(block_m, 16)
    small_profile_limit = 8 if block_m <= 8 else 4

    if cdna_bf16 and base_programs >= 32:
        # Size the split grid for roughly 2048 programs on CDNA3 and CDNA4.
        block_n = 16
        target_splits = min(
            16, triton.next_power_of_2(triton.cdiv(2048, base_programs))
        )
        partial_warps = 2 if base_programs <= 128 else 1
        if cdna_version == 4 and base_programs <= 128:
            target_splits = triton.next_power_of_2(triton.cdiv(1024, base_programs))
            partial_warps = 4
    elif base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2
        if cdna_version in (3, 4):
            partial_warps = 1
    if (
        on_gfx906()
        and q.dtype == torch.float16
        and not is_fp8
        and head_dim == 256
        and group_size == 8
        and base_programs > 512
    ):
        # The wide single-split dot spills registers on gfx906.
        block_n = 16
    if (
        on_gfx906()
        and is_int4
        and q.dtype == torch.float16
        and head_dim == 256
        and group_size == 8
        and base_programs >= 32
    ):
        # INT4 dequantization raises register pressure; 16-column tiles avoid
        # spills in the wide gfx906 attention kernel.
        block_n, partial_warps = 16, 2
    if (
        on_gfx906()
        and q.dtype == torch.float16
        and not is_fp8
        and head_dim == 256
        and group_size == 12
        and base_programs >= 32
    ):
        # Narrow tiles avoid the wide dot's register pressure on gfx906.
        block_n, partial_warps = 16, 4
        if base_programs <= 64:
            target_splits = 16
        elif base_programs <= 256:
            target_splits = 8
        elif base_programs <= 512:
            target_splits = 4
        else:
            target_splits = 1
    gfx906_fp16_decode = (
        on_gfx906()
        and k_cache.dtype == torch.float16
        and q.dtype == torch.float16
        and head_dim == 256
        and group_size == 8
        and logical_indices.shape[1] > 1024
        and base_programs <= 256
    )
    if gfx906_fp16_decode:
        block_n, partial_warps = 16, 2
        if base_programs <= small_profile_limit:
            target_splits = 64
        elif base_programs <= 24:
            target_splits = 32
        elif base_programs <= 48:
            target_splits = 16
        else:
            target_splits = 8
    gfx906_small_decode = gfx906_fp16_decode or (
        on_gfx906()
        and is_int4
        and q.dtype == torch.float16
        and head_dim == 256
        and group_size == 8
        and base_programs <= small_profile_limit
    )
    if gfx906_small_decode:
        partial_warps = 2
    # gfx942 and gfx950 have a 64 KiB LDS limit. One software-pipelining
    # stage keeps the wide TP4 tile within that shared-memory budget.
    partial_stages = 1 if current_platform.is_rocm() else 2

    use_gfx906_int8 = is_int8 and on_gfx906()
    packed_int8 = (
        use_gfx906_int8
        and q.dtype == torch.float16
        and head_dim == 256
        and group_size in (8, 12)
        and block_n in (16, 64)
        and all(
            cache.data_ptr() % 4 == 0
            and all(stride % 4 == 0 for stride in cache.stride()[:3])
            for cache in (k_cache, v_cache)
        )
    )
    if packed_int8 and group_size == 8 and base_programs < 32:
        partial_warps = 2

    # One offset can address K, V and both scale views when their block and
    # token strides match in 32-bit words. Handle each head's stride separately.
    words_per_page = k_cache.stride(0) // 4
    words_per_token = k_cache.stride(1) // 4
    int4_word_offsets = (
        on_gfx906()
        and is_int4
        and q.dtype == torch.float16
        and head_dim == 256
        and group_size == 8
        and base_programs >= 2
        and logical_indices.shape[1] > 1024
        and logical_indices.numel()
        <= _CACHE_WORD_OFFSETS_MAX_BYTES // torch.int32.itemsize
        and k_cache.data_ptr() % 4 == 0
        and v_cache.data_ptr() % 4 == 0
        and k_cache.stride()[:2] == v_cache.stride()[:2]
        and all(stride % 4 == 0 for stride in k_cache.stride()[:2])
        and all(stride % 4 == 0 for stride in v_cache.stride()[:2])
        and (words_per_page, words_per_token)
        == k_scale_strides[:2]
        == v_scale_strides[:2]
        and (k_cache.shape[0] - 1) * words_per_page
        + (k_cache.shape[1] - 1) * words_per_token
        < 2**31
    )
    use_word_offsets = int4_word_offsets or (
        packed_int8
        and (base_programs > 512 or (group_size == 8 and base_programs >= 32))
        and logical_indices.shape[1] > 512
        and logical_indices.numel()
        <= _CACHE_WORD_OFFSETS_MAX_BYTES // torch.int32.itemsize
        and k_cache.stride()[:2] == v_cache.stride()[:2]
        and (words_per_page, words_per_token)
        == k_scale_strides[:2]
        == v_scale_strides[:2]
        and (k_cache.shape[0] - 1) * words_per_page
        + (k_cache.shape[1] - 1) * words_per_token
        < 2**31
    )
    if block_n == 64:
        # Keep the original wide-tile layout when packed offsets are unavailable.
        packed_int8 = use_word_offsets
    transpose_pv = use_word_offsets and (group_size == 12 or block_n == 64)
    if transpose_pv:
        partial_warps = 4
        partial_stages = 2 if block_n == 16 else 1
    indices = logical_indices
    launch_options: dict[str, object] = {}
    if use_word_offsets:
        rows, width = logical_indices.shape
        indices = torch.empty((rows, width), dtype=torch.int32, device=q.device)
        launch_qsa(
            _qsa_cache_word_offsets_kernel,
            (rows, triton.cdiv(width, 256)),
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            indices,
            logical_indices.stride(0),
            block_table.stride(0),
            k_cache.shape[0],
            block_table.shape[0],
            TOPK=width,
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            WORDS_PER_PAGE=words_per_page,
            WORDS_PER_TOKEN=words_per_token,
            BLOCK=256,
            num_warps=4,
        )
    if use_word_offsets or (packed_int8 and group_size == 8 and base_programs < 32):
        # Interleave packed loads and FP16 conversion even when small decode
        # grids resolve the cache addresses inside the attention kernel.
        launch_options["llvm_fn_attrs"] = "amdgpu-sched-strategy=iterative-ilp"
    if gfx906_small_decode:
        # With 64 splits, two waves can process the short tile loop while
        # keeping more independent cache reads in flight.
        launch_options["llvm_fn_attrs"] = "amdgpu-sched-strategy=iterative-ilp"

    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)
    fuse_inverse_rht = (
        is_int4 and on_gfx906() and batch_rows <= small_profile_limit and num_splits > 1
    )
    if fuse_inverse_rht and rht_signs is None:
        from vllm.v1.attention.ops.int4_per_token_head import _get_rht_signs

        rht_signs = _get_rht_signs(head_dim, 0, q.device)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = qsa_splitk_output(q, num_splits, logical_indices)
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    # Pair each query's KV heads on long gfx906 prefill grids.
    fp16_prefill = (
        on_gfx906()
        and q.dtype == k_cache.dtype == torch.float16
        and head_dim == 256
        and logical_indices.shape[1] > 1024
    )
    if fp16_prefill and group_size == 8 and block_n == 64:
        # Keep the two-wave reduction. Transposing PV with ILP scheduling
        # reduces scratch for the wide split-K tiles of short prefills.
        transpose_pv = True
        launch_options["llvm_fn_attrs"] = "amdgpu-sched-strategy=iterative-ilp"
    kv_heads_first = (
        (fp16_prefill or (packed_int8 and use_word_offsets))
        and group_size == 8
        and block_n == 16
        and num_splits == 1
        and k_cache.shape[2] == 2
        and 4096 <= q.shape[0] <= 65535
    )
    if kv_heads_first:
        partial_grid = (k_cache.shape[2], q.shape[0], num_splits)
        # Transposing PV avoids spills for packed INT8. Keep the FP16 dot layout.
        transpose_pv = packed_int8
        launch_options["llvm_fn_attrs"] = "amdgpu-sched-strategy=iterative-ilp"
    if window_bounds is not None:
        if num_splits != 1 or block_n != 16 or group_size != block_m or transpose_pv:
            raise ValueError("QSA windows require one split and 16-column tiles")
        if k_cache.shape[2] == 1:
            launch_options["llvm_fn_attrs"] = "amdgpu-sched-strategy=iterative-ilp"
        launch_options["window_bounds"] = window_bounds
        launch_options["window_state"] = window_state
    if (
        num_splits == 1
        and on_gfx906()
        and q.dtype == k_cache.dtype == v_cache.dtype == out.dtype == torch.float16
        and head_dim == 256
        and group_size == 8
        and q.shape[0] <= 65535
        and q.data_ptr() % 8 == 0
        and out.data_ptr() % 8 == 0
        and k_cache.data_ptr() % 8 == 0
        and v_cache.data_ptr() % 8 == 0
        and q.stride(0) % 4 == 0
        and q.stride(1) % 4 == 0
        and out.stride(0) % 4 == 0
        and out.stride(1) % 4 == 0
        and k_cache.stride(1) == v_cache.stride(1)
        and k_cache.stride(1) % 8 == 0
        and k_cache.stride(2) % 4 == 0
        and v_cache.stride(2) % 4 == 0
        and (
            k_cache.shape[0] == 1
            or (k_cache.stride(0) == v_cache.stride(0) and k_cache.stride(0) % 8 == 0)
        )
        and (k_cache.shape[0] - 1) * k_cache.stride(0)
        + (k_cache.shape[1] - 1) * k_cache.stride(1)
        < (1 << 34)
        and (
            query_positions is None
            or query_positions.dtype in (torch.int32, torch.int64)
        )
        and (window_state is None or window_state.data_ptr() % 16 == 0)
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "qsa_fp16_prefill_gfx906")
    ):
        torch.ops._rocm_C.qsa_fp16_prefill_gfx906(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out,
            query_positions,
            window_bounds,
            window_state,
        )
        return out
    partial_kernel = (
        _qsa_sparse_paged_gqa_int8_gfx906_kernel
        if use_gfx906_int8 or (is_int4 and on_gfx906())
        else _qsa_sparse_paged_gqa_splitk_kernel
    )
    launch_qsa(
        partial_kernel,
        partial_grid,
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        rht_signs if rht_signs is not None else out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        *k_scale_strides,
        *v_scale_strides,
        indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_FP8=is_fp8,
        IS_INT8=is_int8,
        IS_INT4=is_int4,
        FUSE_QUERY_RHT=fuse_query_rht,
        query_positions_ptr=query_positions,
        PACKED_INT8=packed_int8,
        CACHE_WORD_OFFSETS=use_word_offsets,
        TRANSPOSE_PV=transpose_pv,
        KV_HEADS_FIRST=kv_heads_first,
        num_warps=partial_warps,
        num_stages=partial_stages,
        **launch_options,
    )
    if num_splits > 1:
        launch_qsa(
            _qsa_merge_splitk_kernel,
            (q.shape[0], q.shape[1]),
            partial_output,
            partial_lse,
            out,
            rht_signs,
            out.stride(0),
            out.stride(1),
            q.shape[0],
            HEAD_DIM=q.shape[2],
            NUM_QUERY_HEADS=q.shape[1],
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            INVERSE_RHT=fuse_inverse_rht,
            num_warps=2,
            num_stages=1,
        )
    if is_int4 and not fuse_inverse_rht:
        single_rht(out, inverse=True, scale=1.0 / head_dim, out=out)
    return out


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA cache stores require a GPU and Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA compression requires a GPU and Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "expand_qsa_block_indices_cuda",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
]
