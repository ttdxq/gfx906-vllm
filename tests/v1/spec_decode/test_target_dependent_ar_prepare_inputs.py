# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA or XPU device",
)


def test_draft_prefill_initializes_rejected_rows():
    device = torch.device(current_platform.device_type)
    starts = [0, 3, 6, 1037]
    num_tokens = starts[-1]
    target_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)
    positions = torch.cat(
        [target_ids[:3] + 100, target_ids[:3] + 200, target_ids[6:]]
    ).to(torch.int64)
    target_buffers = InputBuffers(
        max_num_reqs=3, max_num_tokens=num_tokens, device=device
    )
    batch = InputBatch.make_dummy(3, num_tokens, target_buffers, is_padding=False)
    batch.input_ids.copy_(target_ids)
    batch.positions.copy_(positions)
    batch.idx_mapping.copy_(torch.tensor([2, 0, 1], device=device))
    batch.query_start_loc.copy_(torch.tensor(starts, device=device))
    batch.seq_lens.copy_(torch.tensor([103, 203, 1037], device=device))
    buffers = InputBuffers(max_num_reqs=4, max_num_tokens=num_tokens + 1, device=device)
    buffers.input_ids.fill_(-1)
    buffers.positions.fill_(-1)
    last_indices = torch.full((4,), -1, dtype=torch.int64, device=device)
    draft_step = torch.tensor(1, dtype=torch.int64, device=device)

    prepare_prefill_inputs(
        last_indices,
        draft_step,
        buffers,
        batch,
        num_sampled=torch.tensor([1, 2, 0], dtype=torch.int32, device=device),
        num_rejected=torch.tensor([2, 1, 0], dtype=torch.int32, device=device),
        last_sampled=torch.tensor([91, -1, 93, -1], dtype=torch.int64, device=device),
        next_prefill_tokens=torch.tensor(
            [-1, 92, -1, -1], dtype=torch.int32, device=device
        ),
        max_num_reqs=4,
    )

    assert buffers.input_ids[:6].tolist() == [93, 93, 93, 4, 91, 91]
    torch.testing.assert_close(buffers.input_ids[6 : num_tokens - 1], target_ids[7:])
    assert buffers.input_ids[num_tokens - 1 :].tolist() == [92, -1]
    torch.testing.assert_close(buffers.positions[:num_tokens], positions)
    assert buffers.positions[num_tokens].item() == -1
    assert last_indices.tolist() == [0, 4, 1036, 0]
    assert buffers.query_start_loc.tolist() == [0, 3, 6, 1037, 1037]
    assert buffers.seq_lens.tolist() == [103, 203, 1037, 0]
    assert draft_step.item() == 0
