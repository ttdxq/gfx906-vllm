# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fla.ops.chunk import chunk_gated_delta_rule
from vllm.platforms.rocm import on_gfx906


@pytest.mark.skipif(not on_gfx906(), reason="requires gfx906")
@pytest.mark.parametrize("rows", [201, 1318])
def test_grouped_chunk_prefill_preserves_output_and_recurrent_state(rows):
    torch.manual_seed(0)
    dtype = torch.float16
    device = "cuda"
    qk_heads, v_heads, dim = 2, 8, 128
    q = torch.randn(1, rows, qk_heads, dim, device=device, dtype=dtype)
    k = torch.nn.functional.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(1, rows, v_heads, dim, device=device, dtype=dtype)
    g = -torch.rand(1, rows, v_heads, device=device)
    beta = torch.rand_like(g, dtype=dtype)
    state = torch.randn(2, v_heads, dim, dim, device=device)
    cu_seqlens = torch.tensor([0, 132, rows], device=device, dtype=torch.int32)

    def run(query, key):
        return chunk_gated_delta_rule(
            query,
            key,
            v,
            g,
            beta,
            initial_state=state.clone(),
            output_final_state=True,
            cu_seqlens=cu_seqlens,
        )

    ratio = v_heads // qk_heads
    expected_o, expected_state = run(
        q.repeat_interleave(ratio, dim=2), k.repeat_interleave(ratio, dim=2)
    )
    actual_o, actual_state = run(q, k)
    torch.testing.assert_close(actual_o, expected_o, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(actual_state, expected_state, atol=1e-4, rtol=1e-3)
