# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import gguf


def _partition(size: int, parts: int, rank: int) -> tuple[int, int]:
    base, extra = divmod(size, parts)
    return rank * base + min(rank, extra), base + int(rank < extra)


@dataclass(frozen=True)
class GGUFExpertShard:
    experts: slice
    rows: slice
    down_bytes: slice
    local_experts: int
    local_width: int
    whole_experts: bool


def expert_shard(
    width: int,
    experts: int,
    down_type: int,
    size: int,
    rank: int,
    layer: int,
    *,
    ep: bool = False,
    round_robin: bool = False,
) -> GGUFExpertShard:
    """Keep the same logical channels in gate/up rows and packed down columns."""
    block, stride = gguf.GGML_QUANT_SIZES[down_type]
    blocks, tail = divmod(width, block)
    if tail or not blocks or not 0 <= rank < size:
        raise ValueError(
            f"Invalid GGUF expert width {width}, block {block}, rank {rank}/{size}"
        )
    # When there are too few blocks to split a row, split the expert axis
    # instead. The runner still reduces partial outputs over the same group.
    whole = ep or blocks < size
    if whole:
        first, count = _partition(experts, size, rank)
        selected = (
            slice(rank, None, size) if round_robin else slice(first, first + count)
        )
        start, length = 0, blocks
    else:
        selected, count = slice(None), experts
        # Rotate surplus blocks across layers to balance aggregate storage.
        slot = (rank - layer * (blocks % size)) % size
        start, length = _partition(blocks, size, slot)
    return GGUFExpertShard(
        selected,
        slice(start * block, (start + length) * block),
        slice(start * stride, (start + length) * stride),
        count,
        length * block,
        whole,
    )


def gguf_layer_index(name: str) -> int:
    index = name.partition("layers.")[2].partition(".")[0]
    return int(index) if index.isdecimal() else 0
