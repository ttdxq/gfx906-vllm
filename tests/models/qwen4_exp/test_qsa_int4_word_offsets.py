# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.qwen4_exp.amd.ops import qsa as qsa_ops
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or not HAS_TRITON,
    reason="QSA INT4 cache offset kernels require ROCm and Triton",
)


def _dense_qsa_reference(q, k_cache, v_cache, indices, block_table, token_to_req):
    output = torch.zeros_like(q)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    for row in range(q.shape[0]):
        logical = indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = token_to_req[row].long()
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = k_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        values = v_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys.float())
        probabilities = torch.softmax(scores * (q.shape[-1] ** -0.5), dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values.float()).to(
            q.dtype
        )
    return output


def test_qsa_int4_low_batch_long_word_offsets_match_reference() -> None:
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSABackend, Qwen4ExpQSAImpl
    from vllm.v1.attention.ops.int4_per_token_head import (
        _get_rht_signs,
        fast_hadamard_transform,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    torch.manual_seed(37)
    rows, heads, head_dim, page_size, num_pages = 3, 2, 256, 1152, 2
    selection_width = 2051
    num_slots = page_size * num_pages
    impl = Qwen4ExpQSAImpl(16, head_dim, head_dim**-0.5, heads, "int4_per_token_head")
    spec = Qwen4ExpQSABackend.customize_spec(
        AttentionSpec(
            block_size=page_size,
            num_kv_heads=heads,
            head_size=head_dim,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
        )
    )
    cache = torch.zeros(
        num_pages,
        heads,
        page_size,
        spec.state_content_size_bytes,
        dtype=torch.uint8,
        device="cuda",
    )
    slots = torch.arange(num_slots, device="cuda")
    key, value = torch.randn(
        2, num_slots, heads, head_dim, device="cuda", dtype=torch.float16
    )
    impl.do_kv_cache_update(torch.nn.Module(), key, value, cache, slots)
    key_cache, value_cache, key_scales, value_scales = impl._quant_cache_views(cache)

    query = torch.randn(rows, 16, head_dim, device="cuda", dtype=torch.float16)
    indices = torch.stack(
        [torch.randperm(selection_width, device="cuda") for _ in range(rows)]
    ).to(torch.int32)
    block_table = torch.arange(num_pages, device="cuda", dtype=torch.int32).view(1, -1)
    token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    query_positions = torch.full(
        (rows,), selection_width - 1, device="cuda", dtype=torch.int64
    )

    actual = qsa_ops.qsa_sparse_paged_attention(
        query,
        key_cache,
        value_cache,
        indices,
        block_table,
        token_to_req,
        query_positions=query_positions,
        k_scale_cache=key_scales,
        v_scale_cache=value_scales,
    )

    signs = _get_rht_signs(head_dim, 0, query.device)

    def reconstruct(data, meta):
        codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
        metadata = meta.contiguous().view(torch.int32).unsqueeze(-1)
        rotated = (codes.float() - (metadata & 15)) * (metadata & -16).view(
            torch.float32
        )
        return fast_hadamard_transform(rotated) * signs / head_dim

    expected = _dense_qsa_reference(
        query,
        reconstruct(key_cache, key_scales),
        reconstruct(value_cache, value_scales),
        indices,
        block_table,
        token_to_req,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=8e-4)
