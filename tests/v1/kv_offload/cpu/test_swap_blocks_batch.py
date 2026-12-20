# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `ops.swap_blocks_batch` C++ (cuMemcpyBatchAsync) path."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform


def _addrs(buffers: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor([b.data_ptr() for b in buffers], dtype=torch.int64)


def _run_batch(sizes: list[int]) -> None:
    src = [torch.randint(256, (s,), dtype=torch.uint8, device="cuda") for s in sizes]
    dst = [torch.zeros_like(s) for s in src]
    ops.swap_blocks_batch(
        _addrs(src), _addrs(dst), torch.tensor(sizes, dtype=torch.int64)
    )
    torch.accelerator.synchronize()
    for s, d in zip(src, dst):
        assert torch.equal(d, s)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="swap_blocks_batch requires CUDA or ROCm",
)
def test_swap_blocks_batch_default_stream():
    # cuMemcpyBatchAsync rejects the legacy default stream; the op must fall
    # back to per-copy transfers instead of raising.
    _run_batch([8, 4096, 8192])


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="swap_blocks_batch requires CUDA or ROCm",
)
def test_swap_blocks_batch_dedicated_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        _run_batch([8, 4096, 8192])


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="swap_blocks_batch requires CUDA or ROCm",
)
def test_batch_after_async_slot_snapshot():
    """A HiSparse slot snapshot and the following host mirrors must both finish."""
    with torch.cuda.stream(torch.cuda.Stream()):
        slots = torch.arange(8192, device="cuda", dtype=torch.int64)
        snapshot = torch.empty_like(slots, device="cpu", pin_memory=True)
        pages = torch.empty((8192, 2048), device="cuda", dtype=torch.uint8)
        host = torch.empty_like(pages, device="cpu", pin_memory=True)
        src = list(pages.split(1088))
        dst = list(host.split(1088))
        sizes = torch.tensor([page.nbytes for page in src], dtype=torch.int64)
        src_ptrs, dst_ptrs = _addrs(src), _addrs(dst)
        for step in range(8):
            pages.fill_(step)
            slots.add_(1)
            snapshot.copy_(slots, non_blocking=True)
            ops.swap_blocks_batch(src_ptrs, dst_ptrs, sizes)
            torch.cuda.current_stream().synchronize()
            assert snapshot[0].item() == step + 1
            assert host[-1, -1].item() == step
        assert torch.equal(snapshot, slots.cpu())
        assert torch.equal(host, pages.cpu())
