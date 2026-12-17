# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def use_gfx906_inner_grid(num_tokens: int) -> bool:
    """Map adjacent workgroups to contiguous heads/features for long prefills.

    On gfx906, stepping through many tokens at the same feature offset is
    particularly slow for power-of-two row strides. Keep grid.y within 65535.
    """
    if not current_platform.is_rocm() or not 1024 <= num_tokens <= 65535:
        return False
    from vllm.platforms.rocm import on_gfx906

    return on_gfx906()


@triton.jit
def tile_pointers(base, shape, strides, offsets, block_shape: tl.constexpr):
    rows = offsets[0] + tl.arange(0, block_shape[0])
    row_offsets = rows.to(tl.int64) * strides[0]
    valid_rows = (rows >= 0) & (rows < shape[0])
    if len(block_shape) == 1:
        return base + row_offsets, valid_rows
    else:
        cols = offsets[1] + tl.arange(0, block_shape[1])
        col_offsets = cols.to(tl.int64) * strides[1]
        valid_cols = (cols >= 0) & (cols < shape[1])
        return (
            base + row_offsets[:, None] + col_offsets[None, :],
            valid_rows[:, None] & valid_cols[None, :],
        )
