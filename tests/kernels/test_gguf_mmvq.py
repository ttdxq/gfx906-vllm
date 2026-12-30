# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization import gguf as gguf_layer
from vllm.model_executor.layers.quantization.gguf import (
    GGUFLinearMethod,
    _get_full_mmvq_shard_weight,
)

_NATIVE_WEIGHT_TYPES = [
    gguf.GGMLQuantizationType[name]
    for name in (
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "IQ1_S",
        "IQ1_M",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ4_NL",
        "IQ4_XS",
    )
]
_TEST_WEIGHT_STORAGE = []


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_native_moe_weighted_sum_preserves_sequential_rounding(dtype):
    """Splitting hidden rows must retain expert order and each dtype boundary."""
    torch.manual_seed(7319)
    for tokens in (1, 4, 5):
        for hidden in (1, 255, 257, 2560):
            for topk in (1, 2, 3, 4, 5, 8, 10, 17):
                for weight_dtype in (torch.float32, dtype):
                    x = torch.randn(tokens, topk, hidden, device="cuda", dtype=dtype)
                    weights = torch.randn(
                        tokens, topk, device="cuda", dtype=weight_dtype
                    )
                    # Five tokens retain the original launch geometry. Compare
                    # the same rows, including the native kernel's contraction
                    # and dtype conversions, rather than a different reduction.
                    reference_x = x.repeat(5, 1, 1)[:5].contiguous()
                    reference_weights = weights.repeat(5, 1)[:5].contiguous()
                    reference = torch.empty(5, hidden, device="cuda", dtype=dtype)
                    ops.moe_weighted_sum(reference_x, reference_weights, reference)
                    expected = reference[:tokens].clone()
                    actual = torch.full_like(expected, float("nan"))
                    ops.moe_weighted_sum(x, weights, actual)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    storage = torch.full(
                        (tokens + 2, hidden + 8), 42, device="cuda", dtype=dtype
                    )
                    band = storage[1:-1, 3 : 3 + hidden]
                    ops.moe_weighted_sum(x, weights, band)
                    torch.testing.assert_close(band, expected, atol=0, rtol=0)
                    if tokens == 4 and hidden == 257 and topk == 10:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            storage.fill_(42)
                            ops.moe_weighted_sum(x, weights, band)
                        graph.replay()
                        torch.testing.assert_close(band, expected, atol=0, rtol=0)
                    band.fill_(42)
                    assert storage.eq(42).all()
                    if tokens == 1 and hidden == 257 and topk == 10:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            actual.fill_(float("nan"))
                            ops.moe_weighted_sum(x, weights, actual)
                        graph.replay()
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        x.zero_()
                        graph.replay()
                        torch.testing.assert_close(
                            actual, torch.zeros_like(actual), atol=0, rtol=0
                        )


def _packed_moe_test_weights(qtype, experts, rows, cols):
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(7319 + int(qtype))
    data = rng.integers(0, 256, (experts, rows, cols // block, size), dtype=np.uint8)
    # Every packed code is valid. Keep all possible FP16 scale fields finite;
    # the codes and scales of different experts still differ.
    scales = rng.uniform(0.001, 0.01, (*data.shape[:-1], 2)).astype(np.float16)
    data[..., :4] = scales.view(np.uint8)
    data[..., -4:] = scales.view(np.uint8)
    if qtype == gguf.GGMLQuantizationType.IQ1_M:
        words = data[..., -8:].copy().view(np.uint16)
        bits = np.float16(0.003).view(np.uint16)
        for index in range(4):
            words[..., index] = (words[..., index] & 0x0FFF) | (
                ((bits >> (4 * index)) & 0xF) << 12
            )
        data[..., -8:] = words.view(np.uint8)
    return torch.tensor(data.reshape(experts, rows, -1), device="cuda")


@pytest.mark.parametrize("qtype", sorted(gguf_layer.MOE_MMVQ_QUANT_TYPES))
@torch.inference_mode()
def test_packed_expert_addresses_match_direct_mmvq(qtype):
    quant_block, _ = gguf.GGML_QUANT_SIZES[qtype]
    cols = 2 * quant_block
    weights = _packed_moe_test_weights(qtype, 4, 32, cols)
    x = torch.arange(cols, device="cuda", dtype=torch.float16).remainder(7)[None]
    quant = ops.ggml_quantize_row_q8_1(x)
    ids = torch.tensor([[3, 1]], device="cuda", dtype=torch.int32)
    copy = weights[3].clone()
    ptrs = torch.arange(4, device="cuda") * weights.stride(0) + weights.data_ptr()
    ptrs[3] = copy.data_ptr()
    expected = ops.ggml_moe_q8_vec(quant, weights, ids, 2, qtype, 32, 1, cols, x.dtype)
    actual = torch.ops._C.ggml_moe_q8_vec_indirect(
        quant, ptrs, ids, qtype, 32, 1, cols, x.dtype
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("q1,q2", [(8, 8), (17, 20), (18, 6), (22, 42)])
@pytest.mark.parametrize("with_shared", [False, True])
@torch.inference_mode()
def test_eager_gguf_moe_preserves_runner_and_compiled_dispatch(
    default_vllm_config, dist_init, q1, q2, with_shared
):
    from vllm.config import get_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory

    torch.manual_seed(7319)
    config = get_current_vllm_config()
    shared = (
        torch.nn.Linear(256, 256, bias=False, device="cuda", dtype=torch.float16)
        if with_shared
        else None
    )
    with torch.device("cuda"):
        runner = FusedMoEFactory(
            num_experts=8,
            top_k=2,
            hidden_size=256,
            intermediate_size=256,
            params_dtype=torch.float16,
            quant_config=gguf_layer.GGUFConfig(),
            prefix=f"eager_moe_{q1}_{q2}_{with_shared}",
            shared_experts=shared,
            reduce_results=False,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
        )
    layer = runner.routed_experts
    for name, qtype, shard in (("w13", q1, "w1"), ("w13", q1, "w3"), ("w2", q2, "w2")):
        weight = getattr(layer, name + "_qweight")
        weight_type = getattr(layer, name + "_qweight_type")
        weight_type.weight_loader(
            weight_type, torch.tensor(qtype), name + "_qweight_type", shard, 0
        )
        weight.weight_loader(
            weight,
            _packed_moe_test_weights(qtype, 8, 256, 256),
            name + "_qweight",
            shard,
            0,
        )
    _TEST_WEIGHT_STORAGE.append(runner)

    def execute(x, weights, ids):
        return layer.quant_method.apply(layer, x, weights, ids, None, None)

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(execute, backend=backend, dynamic=True, fullgraph=True)
    runner_graphs = []

    def runner_backend(graph, inputs):
        runner_graphs.append(graph)
        return graph.forward

    compiled_runner = torch.compile(
        runner, backend=runner_backend, dynamic=True, fullgraph=True
    )
    for tokens in (1, 4, 8, 17):
        x = torch.randn(tokens, 256, device="cuda", dtype=torch.float16) * 0.001
        logits = torch.randn(tokens, 8, device="cuda", dtype=torch.float16)
        with set_forward_context(None, config, num_tokens=tokens):
            expected = runner._forward_entry(x, logits, x, None, runner.layer_name, 0)
            if with_shared:
                expected = expected[0] + expected[1]
            torch.testing.assert_close(runner(x, logits), expected, atol=0, rtol=0)
            torch.testing.assert_close(
                compiled_runner(x, logits), expected, atol=0, rtol=0
            )
            weights, ids = runner.router.select_experts(
                hidden_states=x, router_logits=logits, topk_indices_dtype=torch.int32
            )
            expected = gguf_layer.fused_moe_gguf(
                x, layer.w13_qweight, layer.w2_qweight, weights, ids, q1, q2, "silu"
            )
            torch.testing.assert_close(
                execute(x, weights, ids), expected, atol=0, rtol=0
            )
            torch.testing.assert_close(
                compiled(x, weights, ids), expected, atol=0, rtol=0
            )
    assert graphs
    assert all(
        any("vllm._fused_moe_gguf" in str(n.target) for n in g.graph.nodes)
        for g in graphs
    )
    assert runner_graphs
    assert all(
        any("vllm.moe_forward" in str(n.target) for n in g.graph.nodes)
        for g in runner_graphs
    )
    # Compare skipped routes against a valid local index with zero contribution.
    mapping = torch.tensor(
        [0, -1, 1, -1, 2, -1, 3, -1], device="cuda", dtype=torch.int32
    )
    layer.register_buffer("gguf_expert_map", mapping)
    for tokens in (1, 8, 17, 513):
        x = torch.randn(tokens, 256, device="cuda", dtype=torch.float16) * 0.001
        ids = torch.arange(tokens * 2, device="cuda", dtype=torch.int32).view(-1, 2) % 8
        ids[0] = -1
        weights = torch.full_like(ids, 0.5, dtype=torch.float32)
        local = mapping[ids.long()]
        expected = gguf_layer.fused_moe_gguf(
            x,
            layer.w13_qweight,
            layer.w2_qweight,
            weights.masked_fill(local < 0, 0),
            local.clamp_min(0),
            q1,
            q2,
            "silu",
        ).clone()
        torch.testing.assert_close(execute(x, weights, ids), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "q1,q2",
    [(int(t), int(t)) for t in _NATIVE_WEIGHT_TYPES]
    + [(42, 42), (23, 8), (17, 20), (18, 6), (22, 42)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("hidden,intermediate", [(256, 256), (768, 768), (2560, 512)])
@torch.inference_mode()
def test_native_gguf_moe_decode_preserves_expert_order_and_graph(
    monkeypatch, q1, q2, dtype, hidden, intermediate
):
    """Submitting the existing chain together must preserve every arithmetic step."""
    torch.manual_seed(7319)
    experts, top_k = 13, 10
    w1 = _packed_moe_test_weights(q1, experts, 2 * intermediate, hidden)
    w2 = _packed_moe_test_weights(q2, experts, hidden, intermediate)
    _TEST_WEIGHT_STORAGE.extend((w1, w2))
    for tokens in (1, 3):
        # Random scale bytes can represent much larger weights than a model;
        # keep both reference projections in the finite FP16 range.
        x = torch.randn(tokens, hidden, device="cuda", dtype=dtype) * 0.001
        ids = torch.randint(experts, (tokens, top_k), device="cuda", dtype=torch.int32)
        weights = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1)
        monkeypatch.setenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", "0")
        up = ops.ggml_moe_a8_vec(x, w1, ids, top_k, q1, 2 * intermediate, tokens)
        quant_up = ops.ggml_silu_and_mul_quantize_row_q8_1(up)
        down = ops.ggml_moe_q8_vec(
            quant_up, w2, ids, 1, q2, hidden, tokens * top_k, intermediate, dtype
        ).view(tokens, top_k, hidden)
        expected = torch.empty_like(x)
        ops.moe_weighted_sum(down, weights, expected)
        assert torch.isfinite(expected).all()
        monkeypatch.setenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", "1")
        pointer_sets = [(None, None)]
        if q1 in (6, 8, 18, 20, 21, 23) and q2 in (6, 8, 18, 20, 21, 23):
            pointer_sets.append(
                tuple(
                    torch.arange(experts, device="cuda") * w.stride(0) + w.data_ptr()
                    for w in (w1, w2)
                )
            )
        for pointers in pointer_sets:
            actual = torch.ops._C.ggml_moe_decode_silu(
                x, w1, w2, ids, weights, q1, q2, *pointers
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = torch.ops._C.ggml_moe_decode_silu(
                    x, w1, w2, ids, weights, q1, q2, *pointers
                )
                observed = output.clone()
                output.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(observed, expected, atol=0, rtol=0)


@pytest.mark.parametrize("qtype", sorted(gguf_layer.MOE_MMVQ_QUANT_TYPES))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_native_gguf_moe_decode_weighted_subwarps(monkeypatch, qtype, dtype):
    """Compare packed rows with full waves, including tail rows and new routes."""
    torch.manual_seed(7319)
    tokens, top_k, rows = 3, 4, 129
    ids = torch.tensor(
        [[1, 2, 1, 0], [0, 3, 2, -1], [3, 3, 1, 2]], device="cuda", dtype=torch.int32
    )
    for cols in (256, 512, 1280):
        w = _packed_moe_test_weights(qtype, 4, rows, cols)
        x = torch.randn(tokens * top_k, cols, device="cuda", dtype=dtype) * 0.01
        quant = ops.ggml_quantize_row_q8_1(x)
        for gains_dtype in dict.fromkeys((torch.float32, dtype)):
            gains = torch.randn(tokens, top_k, device="cuda", dtype=gains_dtype)
            args = (top_k, qtype, rows, tokens, cols)
            monkeypatch.delenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", raising=False)
            out = torch.empty(tokens, rows, device="cuda", dtype=dtype)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ops.ggml_moe_q8_vec_weighted_sum_out(quant, w, ids, gains, out, *args)
            monkeypatch.setenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", "0")
            for _ in range(2):
                expected = ops.ggml_moe_q8_vec_weighted_sum(
                    quant, w, ids, gains, *args, dtype
                )
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
                ids.copy_(ids.roll(1, 1))


@pytest.mark.parametrize("qtype", [13, 14])  # Q5_K and Q6_K
@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
@torch.inference_mode()
def test_native_gguf_moe_decode_weighted_pairs(qtype, tokens):
    """Replaying new routes must retain the original per-expert FP16 rounding."""
    torch.manual_seed(7319)
    rows, cols, top_k = 2048, 512, 8
    w = _packed_moe_test_weights(qtype, 8, rows, cols)
    dtype = torch.float16
    x = torch.randn(5 * top_k, cols, device="cuda", dtype=dtype) * 0.01
    quant = ops.ggml_quantize_row_q8_1(x)
    ids = torch.randint(0, 8, (5, top_k), dtype=torch.int32, device="cuda")
    gains = torch.randn(5, top_k, device="cuda")
    out = torch.empty(tokens, rows, device="cuda", dtype=dtype)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.ggml_moe_q8_vec_weighted_sum_out(
            quant[: tokens * top_k],
            w,
            ids[:tokens],
            gains[:tokens],
            out,
            top_k,
            qtype,
            rows,
            tokens,
            cols,
        )
    for inactive in ((), (0, 3, 6), tuple(range(top_k))):
        ids[:, inactive] = -1
        # Five tokens use the existing one-route-at-a-time kernel.
        expected = ops.ggml_moe_q8_vec_weighted_sum(
            quant, w, ids, gains, top_k, qtype, rows, 5, cols, dtype
        )
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected[:tokens], atol=0, rtol=0)


@pytest.mark.parametrize(
    "qtype,cols,rows,tokens,top_k",
    [
        (7, 2048, 1024, 2, 4),
        (12, 2048, 1024, 3, 4),
        (12, 2048, 1024, 3, 8),
        (13, 2048, 1024, 3, 8),
        (13, 2048, 1024, 4, 4),
        (16, 2048, 512, 2, 4),
        (17, 2560, 640, 1, 4),
        (17, 4096, 512, 4, 4),
        (23, 2560, 640, 3, 4),
        (12, 2304, 1024, 3, 4),  # more than two wave iterations
        (17, 1792, 512, 3, 4),  # partial first iteration
        (23, 2560, 641, 3, 4),  # partial stripe
    ],
)
@torch.inference_mode()
def test_native_gguf_moe_decode_striped_routes(qtype, cols, rows, tokens, top_k):
    """Compare both weight layouts with one independent MMVQ per route."""
    torch.manual_seed(7319)
    experts = 5
    w = _packed_moe_test_weights(qtype, experts, rows, cols)
    ptrs = torch.arange(experts, device="cuda") * w.stride(0) + w.data_ptr()
    x = torch.randn(tokens, cols, device="cuda", dtype=torch.float16) * 0.001
    quant = ops.ggml_quantize_row_q8_1(x)
    ids = torch.tensor(
        [[1, 3, 4, 2], [0, 1, 2, 3], [1, 4, 1, 0], [2, 4, 3, 0]][:tokens],
        device="cuda",
        dtype=torch.int32,
    )
    if top_k == 8:
        ids = torch.cat((ids, ids.flip(1)), dim=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        direct = ops.ggml_moe_q8_vec(
            quant, w, ids, top_k, qtype, rows, tokens, cols, x.dtype
        )
        indirect = torch.ops._C.ggml_moe_q8_vec_indirect(
            quant, ptrs, ids, qtype, rows, tokens, cols, x.dtype
        )
    for _ in range(2):
        expected = ops.ggml_moe_q8_vec(
            quant.repeat_interleave(top_k, dim=0),
            w,
            ids.view(-1, 1),
            1,
            qtype,
            rows,
            tokens * top_k,
            cols,
            x.dtype,
        )
        direct.fill_(float("nan"))
        indirect.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(direct, expected, rtol=0, atol=0)
        torch.testing.assert_close(indirect, expected, rtol=0, atol=0)
        ids.copy_(ids.roll(1, 1))
        ids[:, 1] = -1
        quant.copy_(ops.ggml_quantize_row_q8_1(-x))


@pytest.mark.parametrize("q1", [18, 23])  # IQ3_XXS and IQ4_XS
@pytest.mark.parametrize("indirect", [False, True])
@torch.inference_mode()
def test_gguf_moe_paired_decode_replays_updated_routes(q1, indirect):
    """Shared gate/up weights must preserve each route across graph replays."""
    torch.manual_seed(781)
    hidden, intermediate, experts = 2560, 256, 5
    w1 = _packed_moe_test_weights(q1, experts, 2 * intermediate, hidden)
    w2 = _packed_moe_test_weights(6, experts, hidden, intermediate)
    x = torch.randn(3, hidden, device="cuda", dtype=torch.float16) * 0.001
    ids = torch.tensor(
        [[1, 1, 2], [2, -1, 3], [1, 4, 3]], device="cuda", dtype=torch.int32
    )
    weights = torch.softmax(torch.randn(3, 3, device="cuda"), dim=-1)
    pointers = (
        tuple(
            torch.arange(experts, device="cuda") * w.stride(0) + w.data_ptr()
            for w in (w1, w2)
        )
        if indirect
        else (None, None)
    )

    def decode(group_by_expert):
        return torch.ops._C.ggml_moe_decode_silu(
            x, w1, w2, ids, weights, q1, 6, *pointers, group_by_expert
        )

    expected = decode(False)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(decode(True), expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = decode(True)
    graph.replay()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    ids.copy_(
        torch.tensor(
            [[-1, 0, 4], [3, 0, 4], [0, -1, 4]], device="cuda", dtype=torch.int32
        )
    )
    x.mul_(-0.5)
    expected = decode(False)
    graph.replay()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("qtype", [12, 21])  # Q4_K and IQ3_S
@torch.inference_mode()
def test_gguf_moe_vec_zeros_padding_on_graph_replay(monkeypatch, qtype):
    monkeypatch.setenv("VLLM_GGUF_MOE_IQ3_S_LUT", "1")
    tokens, top_k, experts, cols, rows = 3, 2, 4, 256, 67
    w = _packed_moe_test_weights(qtype, experts, rows, cols)
    ptrs = torch.arange(experts, device="cuda") * w.stride(0) + w.data_ptr()
    x = torch.linspace(-0.05, 0.05, tokens * top_k * cols, device="cuda")
    quant_x = ops.ggml_quantize_row_q8_1(x.view(tokens * top_k, cols))
    valid = torch.tensor([[0, 3], [1, 2], [3, 1]], device="cuda", dtype=torch.int32)
    ids = valid.clone()
    weights = torch.full_like(ids, 0.5, dtype=torch.float32)
    dtype = torch.float32

    def weighted(routes, gains):
        return ops.ggml_moe_q8_vec_weighted_sum(
            quant_x, w, routes, gains, top_k, qtype, rows, tokens, cols, dtype
        )

    def forward():
        routed = ids.view(-1, 1)
        return (
            ops.ggml_moe_q8_vec(
                quant_x, w, routed, 1, qtype, rows, tokens * top_k, cols, dtype
            ),
            torch.ops._C.ggml_moe_q8_vec_indirect(
                quant_x, ptrs, routed, qtype, rows, tokens * top_k, cols, dtype
            ),
            weighted(ids, weights),
        )

    unpadded = forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward()
    for mask in ([[True, True], [False, True], [False, False]], [[False] * 2] * 3):
        padding = torch.tensor(mask, device="cuda")
        ids.copy_(valid.masked_fill(padding, -1))
        expected_weighted = weighted(valid, weights.masked_fill(padding, 0))
        graph.replay()
        for result, reference in zip(actual[:2], unpadded[:2]):
            expected = reference.masked_fill(padding.view(-1, 1), 0)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[2], expected_weighted, rtol=0, atol=0)


@pytest.mark.parametrize("qtype", [6, 8, 12, 13, 14, 17, 23])
@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("native_activation", [False, True])
@torch.inference_mode()
def test_shared_expert_gguf_activation_fusion_preserves_forward(
    request, monkeypatch, qtype, with_gate, native_activation
):
    """The real MLP preserves packed weights, gating and prefill fallback."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    if with_gate:
        request.getfixturevalue("dist_init")
    vllm_config = VllmConfig()
    vllm_config.compilation_config.custom_ops = ["all" if native_activation else "none"]
    torch.manual_seed(7319)
    hidden = intermediate = 256
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.float16),
        torch.device("cuda"),
    ):
        gate = (
            ReplicatedLinear(hidden, 1, bias=False, disable_tp=True)
            if with_gate
            else None
        )
        layer = Qwen2MoeMLP(
            hidden,
            intermediate,
            "silu",
            quant_config=gguf_layer.GGUFConfig(),
            reduce_results=False,
            expert_gate=gate,
            disable_tp=True,
        )
    if gate is not None:
        gate.weight.normal_(std=0.01)
    up = layer.gate_up_proj
    for shard in (0, 1):
        up.qweight_type.weight_loader(up.qweight_type, torch.tensor(qtype), shard)
        data = _packed_moe_test_weights(qtype, 1, intermediate, hidden)[0]
        up.qweight.weight_loader(up.qweight, data, shard)
    up.quant_method.process_weights_after_loading(up)
    down = layer.down_proj
    down.qweight_type.weight_loader(down.qweight_type, torch.tensor(qtype))
    down.qweight.weight_loader(
        down.qweight, _packed_moe_test_weights(qtype, 1, hidden, intermediate)[0]
    )
    down.quant_method.process_weights_after_loading(down)
    # Keep planar owners alive because their registry is pointer based.
    _TEST_WEIGHT_STORAGE.append(layer)
    for tokens in (1, 3, 5) if with_gate else (0, 1, 3, 5):
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.float16) * 0.01
        monkeypatch.setattr(
            gguf_layer, "ENABLE_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN", False
        )
        expected = layer(x).clone()
        monkeypatch.setattr(
            gguf_layer, "ENABLE_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN", True
        )
        actual = layer(x).clone()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if tokens == 1:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = layer(x)
            graph.replay()
            torch.testing.assert_close(captured, expected, atol=0, rtol=0)
            x.zero_()
            graph.replay()
            torch.testing.assert_close(
                captured, torch.zeros_like(captured), atol=0, rtol=0
            )


@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_eager_gguf_linear_preserves_runtime_dispatch(
    default_vllm_config, monkeypatch, qtype, dtype
):
    """The eager linear must match the opaque op across decode and prefill."""
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.manual_seed(7319)
    with set_default_torch_dtype(dtype), torch.device("cuda"):
        layer = ReplicatedLinear(
            256, 17, bias=False, disable_tp=True, quant_config=gguf_layer.GGUFConfig()
        )
    layer.qweight_type.weight_loader(layer.qweight_type, torch.tensor(int(qtype)))
    layer.qweight.weight_loader(
        layer.qweight, _packed_moe_test_weights(qtype, 1, 17, 256)[0]
    )
    layer.quant_method.process_weights_after_loading(layer)
    _TEST_WEIGHT_STORAGE.append(layer)
    for tokens in (0, 1, 4, 5, 17, 33):
        x = torch.randn(tokens, 256, device="cuda", dtype=dtype) * 0.001
        if tokens > 4:
            # One nonzero per row makes the GEMM fallback exact regardless
            # of its reduction schedule; decode keeps dense random inputs.
            x = torch.eye(tokens, 256, device="cuda", dtype=dtype) * 0.125
        expected = gguf_layer.fused_mul_mat_gguf(x, layer.qweight, int(qtype))
        actual, _ = layer(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if tokens == 1 and qtype == gguf.GGMLQuantizationType.Q8_0:
            for flag in (
                "ENABLE_GGUF_FORCE_DEQUANT_MATMUL",
                "ENABLE_GGUF_Q8_0_FAST_MMVQ",
            ):
                with monkeypatch.context() as options:
                    options.setattr(gguf_layer, flag, True)
                    # The forced FP32 GEMV can reduce blocks in any order.
                    # Use the same exact-dot input as the GEMM fallback above.
                    probe = x
                    if (
                        flag == "ENABLE_GGUF_FORCE_DEQUANT_MATMUL"
                        and dtype == torch.float32
                    ):
                        probe = (
                            torch.eye(tokens, 256, device=x.device, dtype=dtype) * 0.125
                        )
                    expected = gguf_layer.fused_mul_mat_gguf(
                        probe, layer.qweight, int(qtype)
                    )
                    actual, _ = layer(probe)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "qtype,rows",
    [
        (qtype, rows)
        for qtype in (2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 17, 18, 20, 21, 22, 23, 42)
        for rows in (129, 256)
    ]
    + [(12, 320), (13, 320)],
)
@pytest.mark.parametrize("block_size", [32, 64])
@pytest.mark.parametrize("tokens,top_k", [(67, 3), (641, 1)])
@torch.inference_mode()
def test_grouped_moe_prefill_tiles_match_legacy(qtype, block_size, tokens, top_k, rows):
    """Wider tiles preserve quantized sums, expert routing, tails and graph replay."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    qtype = gguf.GGMLQuantizationType(qtype)
    block, _ = gguf.GGML_QUANT_SIZES[qtype]
    experts = 13
    cols = 320 if block <= 64 else 768
    weight = _packed_moe_test_weights(qtype, experts, rows, cols)
    torch.manual_seed(7319)
    x = torch.randn(tokens, cols, device="cuda", dtype=torch.float16) * 0.1
    ids = torch.randint(
        0, experts - 2, (tokens, top_k), device="cuda", dtype=torch.int32
    )
    ids[::3] = 0  # a hot expert, repeated routes, and two empty experts
    aligned = moe_align_block_size(ids, ops.ggml_moe_get_block_size(qtype), experts)
    expected = ops.ggml_moe_a8(x, weight, *aligned, qtype, rows, top_k, tokens)
    assert torch.isfinite(expected).all()

    aligned = moe_align_block_size(ids, block_size, experts)

    def run():
        return ops.ggml_moe_a8(
            x, weight, *aligned, qtype, rows, top_k, tokens, block_size=block_size
        )

    actual = run()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "qtype,rows,cols,top_k",
    [
        (12, 1024, 2048, 8),
        (13, 1024, 2048, 8),
        (13, 2048, 512, 1),
        (14, 2048, 512, 1),
        (12, 512, 2048, 8),
        (13, 512, 2048, 8),
        (13, 2048, 256, 1),
        (14, 2048, 256, 1),
    ],
)
@torch.inference_mode()
def test_large_kquant_moe_prefill_matches_smaller_batches(qtype, rows, cols, top_k):
    """Compare full routing tiles with the original kernel on two half batches."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    experts = 13
    weight = _packed_moe_test_weights(
        gguf.GGMLQuantizationType(qtype), experts, rows + 1, cols
    )[:, :rows]
    torch.manual_seed(7319)
    tokens = 32768 // top_k
    ids = torch.randint(
        0, experts - 2, (tokens, top_k), device="cuda", dtype=torch.int32
    )
    ids[::3] = 0
    x = torch.randn(tokens, cols, dtype=torch.float16, device="cuda") * 0.1

    def run(batch, routes, tile=32):
        aligned = moe_align_block_size(routes, tile, experts)
        return ops.ggml_moe_a8(
            batch, weight, *aligned, qtype, rows, top_k, batch.shape[0], block_size=tile
        )

    half = tokens // 2
    expected = torch.cat([run(x[:half], ids[:half]), run(x[half:], ids[half:])])
    for tile in (32, 64):
        actual = run(x, ids, tile)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    if gguf_layer.current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        if on_gfx906():
            select = gguf_layer._gguf_moe_prefill_token_tile
            assert select(x, qtype, ids.numel(), experts, rows) == 64


@pytest.mark.parametrize(
    "q1,q2,tokens", [(12, 13, 4095), (12, 13, 4096), (13, 14, 8192)]
)
@torch.inference_mode()
def test_grouped_moe_prefill_reuses_gate_output(monkeypatch, q1, q2, tokens):
    """Only large gfx906 prefills reuse the gate/up output for both down bands."""
    experts, top_k = 13, 8
    w1 = _packed_moe_test_weights(q1, experts, 1024, 2048)
    w2 = _packed_moe_test_weights(q2, experts, 2048, 512)
    torch.manual_seed(7319)
    x = torch.randn(tokens, 2048, device="cuda", dtype=torch.half) * 0.001
    ids = torch.randint(experts, (tokens, top_k), device="cuda", dtype=torch.int32)
    ids[::3, :2] = 0
    ids[::7, 0] = -1
    gains = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1)
    args = x, w1, w2, gains, ids, q1, q2, "silu"
    monkeypatch.setenv("VLLM_GGUF_MOE_WIDE_MMQ", "1")
    monkeypatch.setenv("VLLM_GGUF_MOE_PREFILL_FUSED_ACT", "0")
    expected = gguf_layer.fused_moe_gguf(*args)
    assert torch.isfinite(expected).all()
    monkeypatch.setenv("VLLM_GGUF_MOE_PREFILL_FUSED_ACT", "1")
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as p:
        actual = gguf_layer.fused_moe_gguf(*args)
        torch.accelerator.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    reuse = False
    if gguf_layer.current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        reuse = on_gfx906() and tokens >= 4096
    counts = {e.key: e.count for e in p.key_averages()}
    assert counts.get("_C::ggml_moe_a8_out", 0) == (2 if reuse else 0)
    assert counts["_C::ggml_moe_a8"] == (1 if reuse else 2)
    if reuse:
        assert sum("moe_kquant_prefill" in e.name for e in p.events()) == 3


@pytest.mark.parametrize("qtype", [12, 13, 14])
@pytest.mark.parametrize("rows", [320, 384])
def test_grouped_moe_prefill_k_tile_threshold(monkeypatch, qtype, rows):
    """Check the density boundary and a 64-aligned shard with a partial tile."""
    wide = False
    if gguf_layer.current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        wide = on_gfx906() and (qtype in (13, 14) or rows % 128 == 0)
    monkeypatch.setenv("VLLM_GGUF_MOE_WIDE_MMQ", "1")
    x = torch.empty(1, 512, device="cuda", dtype=torch.float16)
    select = gguf_layer._gguf_moe_prefill_token_tile
    threshold = 24 if qtype == 12 else 16
    assert select(x, qtype, threshold * 13 - 1, 13, rows) == 0
    assert select(x, qtype, threshold * 13, 13, rows) == (32 if wide else 0)


@pytest.mark.parametrize("cols,rows", [(256, 1024), (512, 2048)])
@torch.inference_mode()
def test_q6_k_dense_down_prefill_reuses_activation_across_output_rows(cols, rows):
    """The gfx906 Q6_K large-N path matches legacy MMQ for routed down rows."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    qtype = gguf.GGMLQuantizationType.Q6_K
    experts, tokens, top_k = 13, 257, 8
    weight = _packed_moe_test_weights(qtype, experts, rows, cols)
    torch.manual_seed(7319)
    ids = torch.rand(tokens, experts, device="cuda").topk(top_k, dim=1).indices
    ids = ids.to(torch.int32)
    routed_x = (
        torch.randn(tokens * top_k, cols, dtype=torch.float16, device="cuda") * 0.1
    )

    legacy_block = ops.ggml_moe_get_block_size(qtype)
    legacy_aligned = moe_align_block_size(ids, legacy_block, experts)
    expected = ops.ggml_moe_a8(
        routed_x,
        weight,
        *legacy_aligned,
        qtype,
        rows,
        1,
        tokens * top_k,
        block_size=0,
    )

    aligned = moe_align_block_size(ids, 32, experts)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        actual = ops.ggml_moe_a8(
            routed_x,
            weight,
            *aligned,
            qtype,
            rows,
            1,
            tokens * top_k,
            block_size=32,
        )
        torch.accelerator.synchronize()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    kernel_names = [
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    wide_kernel = any(
        "ggml_moe_prefill_kernel<32,false,14,128>" in name.replace(" ", "")
        for name in kernel_names
    )
    gfx906 = False
    if gguf_layer.current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx906

        gfx906 = on_gfx906()
    assert wide_kernel == gfx906, kernel_names


@pytest.mark.parametrize("qtype", [6, 12, 13, 17, 18, 21, 23])
@pytest.mark.parametrize("tokens", [67, 195, 257])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@torch.inference_mode()
def test_grouped_moe_prefill_dispatch_matches_legacy(monkeypatch, qtype, tokens, dtype):
    """Automatic tiles retain the full mixed-quant MoE result across thresholds."""
    experts, hidden, intermediate, top_k = 13, 256, 256, 3
    w1 = _packed_moe_test_weights(qtype, experts, 2 * intermediate, hidden)
    w2 = _packed_moe_test_weights(20, experts, hidden, intermediate)
    torch.manual_seed(7319)
    x = torch.randn(tokens, hidden, device="cuda", dtype=dtype) * 0.1
    ids = torch.randint(0, experts - 2, (tokens, top_k), device="cuda")
    ids[::3] = 0
    weights = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1)

    def run():
        return gguf_layer._fused_moe_gguf_impl(
            x, w1, w2, weights, ids, qtype, 20, "silu"
        )

    monkeypatch.setenv("VLLM_GGUF_MOE_WIDE_MMQ", "0")
    monkeypatch.setenv("VLLM_GGUF_MOE_PREFILL_FUSED_ACT", "0")
    expected = run()
    assert torch.isfinite(expected).all()
    monkeypatch.setenv("VLLM_GGUF_MOE_WIDE_MMQ", "1")
    monkeypatch.setenv("VLLM_GGUF_MOE_PREFILL_FUSED_ACT", "1")
    torch.testing.assert_close(run(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "qtype", [2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 17, 18, 20, 21, 22, 23, 42]
)
@pytest.mark.parametrize("block_size", [0, 32, 64])
@pytest.mark.parametrize("rows", [129, 256])
@torch.inference_mode()
def test_grouped_moe_prefill_fused_activation_matches_separate(qtype, block_size, rows):
    """Fused SiLU/quantization preserves rounded activations and grouped products."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    block, _ = gguf.GGML_QUANT_SIZES[qtype]
    cols = 320 if block <= 64 else 768
    experts, tokens, top_k = 13, 67, 3
    weight = _packed_moe_test_weights(qtype, experts, rows, cols)
    torch.manual_seed(7319)
    gate_up = torch.randn(tokens * top_k, 2 * cols, device="cuda", dtype=torch.float16)
    gate_up[0].zero_()
    activated = torch.empty_like(
        gate_up[:, :cols], memory_format=torch.contiguous_format
    )
    torch.ops._C.silu_and_mul(activated, gate_up)
    ids = torch.randint(
        0, experts - 2, (tokens, top_k), device="cuda", dtype=torch.int32
    )
    ids[::3] = 0
    aligned = moe_align_block_size(
        ids, block_size or ops.ggml_moe_get_block_size(qtype), experts
    )
    args = (weight, *aligned, qtype, rows, 1, tokens * top_k)
    expected = ops.ggml_moe_a8(activated, *args, block_size=block_size)
    assert torch.isfinite(expected).all()

    def run():
        return ops.ggml_moe_a8(gate_up, *args, block_size=block_size, fused_silu=True)

    torch.testing.assert_close(run(), expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "qtype", [2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 17, 18, 20, 21, 22, 23, 42]
)
@pytest.mark.parametrize(
    "dtype,block_size",
    [(torch.float16, 0), (torch.float16, 32), (torch.float16, 64), (torch.float32, 0)],
)
@pytest.mark.parametrize("fused_silu", [False, True])
@torch.inference_mode()
def test_grouped_moe_prefill_reuses_quantized_input(
    qtype, dtype, block_size, fused_silu
):
    """Each output band can consume the same Q8 input, including graph replay."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    qtype = gguf.GGMLQuantizationType(qtype)
    block, _ = gguf.GGML_QUANT_SIZES[qtype]
    experts, rows, tokens, top_k = 13, 129, 67, 3
    cols = 320 if block <= 64 else 768
    weight = _packed_moe_test_weights(qtype, experts, rows, cols)
    torch.manual_seed(7319)
    x = (
        torch.randn(
            tokens * top_k,
            cols * (2 if fused_silu else 1),
            device="cuda",
            dtype=dtype,
        )
        * 0.1
    )
    ids = torch.randint(0, experts - 2, (tokens, top_k), device="cuda").int()
    ids[::3] = 0
    aligned = moe_align_block_size(
        ids, block_size or ops.ggml_moe_get_block_size(qtype), experts
    )
    args = (weight, *aligned, qtype, rows, 1, tokens * top_k)
    expected = ops.ggml_moe_a8(x, *args, block_size=block_size, fused_silu=fused_silu)
    quant_x = (
        ops.ggml_silu_and_mul_quantize_row_q8_1(x)
        if fused_silu
        else ops.ggml_quantize_row_q8_1(x)
    )
    original_quant_x = quant_x.clone()
    ignored_input = torch.full_like(x, float("nan"))
    empty_input = x.new_empty((0, cols))

    ignored = ops.ggml_moe_a8(
        ignored_input,
        *args,
        block_size=block_size,
        fused_silu=fused_silu,
        quant_x=quant_x,
    )
    torch.testing.assert_close(ignored, expected, atol=0, rtol=0)

    def run():
        return ops.ggml_moe_a8(
            empty_input, *args, block_size=block_size, quant_x=quant_x
        )

    torch.testing.assert_close(run(), expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.testing.assert_close(captured, expected, atol=0, rtol=0)
    assert torch.equal(quant_x, original_quant_x)
    torch.library.opcheck(
        torch.ops._C.ggml_moe_a8.default,
        (empty_input, *args),
        kwargs={
            "block_size": block_size,
            "quant_x": quant_x,
        },
        test_utils=("test_faketensor",),
    )


@torch.inference_mode()
def test_grouped_moe_prefill_output_respects_strided_expert_bands():
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    qtype = gguf.GGMLQuantizationType.Q4_0
    base = _packed_moe_test_weights(qtype, 2, 128, 320)
    weight = base[:, 16:80]
    original = weight.clone()
    x = torch.ones(2, 320, device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0], [1]], device=x.device, dtype=torch.int32)
    aligned = moe_align_block_size(ids, ops.ggml_moe_get_block_size(qtype), 2)
    args = (x, weight, *aligned, qtype, 64, 1, 2)
    expected = ops.ggml_moe_a8(*args)
    raw = base.flatten().view(x.dtype)

    def output_at(byte_offset):
        offset = byte_offset // x.element_size()
        return raw[offset : offset + expected.numel()].view_as(expected)

    gap = output_at(80 * base.stride(1))
    ops.ggml_moe_a8(*args, output=gap)
    torch.testing.assert_close(gap, expected, rtol=0, atol=0)
    second = base.stride(0) + 16 * base.stride(1)
    for offset in (second, second - expected.nbytes + x.element_size()):
        with pytest.raises(RuntimeError, match="must not overlap"):
            ops.ggml_moe_a8(*args, output=output_at(offset))
    with pytest.raises(RuntimeError, match="contiguous packed rows"):
        ops.ggml_moe_a8(x, base[:, ::2], *aligned, qtype, 64, 1, 2, output=gap)
    assert torch.equal(original, weight)


@pytest.mark.parametrize(
    "invalid", ["dtype", "device", "stride", "ndim", "rows", "cols"]
)
@torch.inference_mode()
def test_grouped_moe_prefill_rejects_invalid_quantized_input(invalid):
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    x = torch.zeros(3, 320, device="cuda", dtype=torch.float16)
    weight = _packed_moe_test_weights(gguf.GGMLQuantizationType.Q4_0, 2, 129, 320)
    ids = torch.tensor([[0], [1], [0]], device="cuda", dtype=torch.int32)
    aligned = moe_align_block_size(ids, ops.ggml_moe_get_block_size(2), 2)
    quant_x = ops.ggml_quantize_row_q8_1(x)
    if invalid == "dtype":
        quant_x = quant_x.float()
    elif invalid == "device":
        quant_x = quant_x.cpu()
    elif invalid == "stride":
        quant_x = quant_x.t().contiguous().t()
    elif invalid == "ndim":
        quant_x = quant_x.unsqueeze(0)
    elif invalid == "rows":
        quant_x = quant_x[:2]
    else:
        quant_x = quant_x[:, :-1].contiguous()
    with pytest.raises(RuntimeError, match="GGUF MoE quant_x"):
        ops.ggml_moe_a8(x, weight, *aligned, 2, 129, 1, 3, quant_x=quant_x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@torch.inference_mode()
def test_grouped_moe_prefill_fake_kernels_follow_gguf_capability(dtype):
    """GGUF compilation support must not depend on unrelated RDNA3 operators."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    x = torch.zeros(3, 320, device="cuda", dtype=dtype)
    weight = _packed_moe_test_weights(gguf.GGMLQuantizationType.Q4_0, 2, 129, 320)
    ids = torch.tensor([[0], [1], [0]], device="cuda", dtype=torch.int32)
    aligned = moe_align_block_size(ids, ops.ggml_moe_get_block_size(2), 2)
    torch.library.opcheck(
        torch.ops._C.ggml_quantize_row_q8_1.default,
        (x,),
        test_utils=("test_faketensor",),
    )
    torch.library.opcheck(
        torch.ops._C.ggml_moe_a8.default,
        (x, weight, *aligned, 2, 129, 1, 3),
        test_utils=("test_faketensor",),
    )
    with pytest.raises(RuntimeError, match="one row per token without quant_x"):
        ops.ggml_moe_a8(x[:0], weight, *aligned, 2, 129, 1, 3)


@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES[:5])
@pytest.mark.parametrize("cols", [64, 256, 320])
@pytest.mark.parametrize("rows", [128, 129])
@pytest.mark.parametrize("num_tokens", [1, 25, 320, 512])
@torch.inference_mode()
def test_mmq_k_tail_ignores_adjacent_storage(qtype, cols, rows, num_tokens):
    """An incomplete K tile must not read the following weight storage."""
    rng = np.random.default_rng(42)
    packed = gguf.quantize(rng.standard_normal((rows, cols)).astype(np.float32), qtype)
    # Four extra rows cover the largest tile overread for a 64-wide input.
    storage = torch.zeros(rows + 4, packed.shape[1], dtype=torch.uint8, device="cuda")
    storage[:rows].copy_(torch.from_numpy(packed))
    weight = storage[:rows]
    torch.manual_seed(42)
    x = torch.randn(num_tokens, cols, dtype=torch.float16, device="cuda")

    expected = ops.ggml_mul_mat_a8(weight, x, qtype, rows)
    assert torch.isfinite(expected).all()
    # 0xffff is a NaN FP16 scale in these formats, outside the logical weight.
    storage[rows:].fill_(255)
    actual = ops.ggml_mul_mat_a8(weight, x, qtype, rows)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("tokens", "rows", "cols"),
    [
        (512, 512, 512),
        (579, 2048, 4096),
        (1176, 4096, 512),
        (4032, 4224, 512),
        (4096, 512, 512),
        (4160, 4096, 512),
        (8067, 1024, 2048),
        (8192, 1024, 2048),
        (8193, 1024, 2048),
        (16128, 6144, 2048),
        (16384, 2048, 2048),
    ],
)
@torch.inference_mode()
def test_q8_0_mmq_full_tiles_match_partial_batch(tokens, rows, cols):
    """The gfx906 FP16 tile must preserve the generic MMQ accumulation order."""
    qtype = gguf.GGMLQuantizationType.Q8_0
    rng = np.random.default_rng(42)
    packed = gguf.quantize(rng.standard_normal((rows, cols)).astype(np.float32), qtype)
    weight = torch.tensor(packed, device="cuda")
    torch.manual_seed(42)
    # Use the generic MMQ kernel just above the prefill tile limit.
    ref_tokens = 16385
    x = torch.randn(ref_tokens, cols, device="cuda", dtype=torch.float16)
    x[::64].zero_()
    expected = ops.ggml_mul_mat_a8(weight, x, qtype, rows)[:tokens]
    actual = ops.ggml_mul_mat_a8(weight, x[:tokens], qtype, rows)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES[7:10])
@torch.inference_mode()
def test_small_planar_mmq_matches_full_tile(qtype):
    """Partial activation tiles must preserve the full MMQ dot-product order."""
    torch.manual_seed(431)
    for rows, cols in ((512, 512), (544, 2048), (2048, 4096), (8224, 2048)):
        repeats = (rows + 511) // 512
        data = np.tile(_quantized_test_rows(qtype, 512, cols), (repeats, 1))[:rows]
        raw = torch.tensor(data, device="cuda")
        packed = torch.ops._C.ggml_planar_pack(raw, int(qtype), rows, cols)
        _TEST_WEIGHT_STORAGE.extend([raw, packed])
        x = torch.randn(64, cols, device="cuda", dtype=torch.float16)
        x[8::7].zero_()
        expected = ops.ggml_mul_mat_a8(packed, x, int(qtype), rows)
        for tokens in (8, 9, 12, 16, 23, 24, 25, 32, 33):
            actual = ops.ggml_mul_mat_a8(packed, x[:tokens], int(qtype), rows)
            torch.testing.assert_close(actual, expected[:tokens], atol=0, rtol=0)


@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES[8:10])
@torch.inference_mode()
def test_planar_mmq_grid_swap_preserves_asymmetric_tiles(monkeypatch, qtype):
    """Swapping the launch grid must also swap both planar tile coordinates."""
    torch.manual_seed(432)
    cols = 512
    x = torch.randn(137, cols, device="cuda", dtype=torch.float16)
    for rows in (512, 544):
        raw = torch.tensor(_quantized_test_rows(qtype, rows, cols), device="cuda")
        packed = torch.ops._C.ggml_planar_pack(raw, int(qtype), rows, cols)
        _TEST_WEIGHT_STORAGE.extend([raw, packed])
        for tokens in (9, 32, 33, 137):
            monkeypatch.delenv("VLLM_GGUF_MMQ_GRIDSWAP", raising=False)
            expected = ops.ggml_mul_mat_a8(packed, x[:tokens], int(qtype), rows)
            monkeypatch.setenv("VLLM_GGUF_MMQ_GRIDSWAP", "1")
            actual = ops.ggml_mul_mat_a8(packed, x[:tokens], int(qtype), rows)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_q8_0_mmq_overwrites_output_without_zero_fill(monkeypatch, dtype):
    """Q8_0 MMQ writes every output element for partial tiles too."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 Q8_0 MMQ prefill path")

    qtype = gguf.GGMLQuantizationType.Q8_0
    rng = np.random.default_rng(6103)
    for cols, rows, num_tokens in ((64, 5, 1), (320, 129, 3)):
        packed = gguf.quantize(
            rng.standard_normal((rows, cols)).astype(np.float32), qtype
        )
        weight = torch.tensor(packed, device="cuda")
        x = torch.randn(num_tokens, cols, device="cuda", dtype=dtype) * 0.1

        monkeypatch.setenv("VLLM_GGUF_Q8_0_MMQ_ZERO_OUTPUT", "1")
        expected = ops.ggml_mul_mat_a8(weight, x, qtype, rows)
        monkeypatch.delenv("VLLM_GGUF_Q8_0_MMQ_ZERO_OUTPUT", raising=False)
        actual = ops.ggml_mul_mat_a8(weight, x, qtype, rows)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        x.zero_()
        actual_zero = ops.ggml_mul_mat_a8(weight, x, qtype, rows)
        torch.testing.assert_close(
            actual_zero, torch.zeros_like(actual_zero), atol=0, rtol=0
        )


@lru_cache(maxsize=1)
def _quantized_sample_dir():
    return Path(snapshot_download("Isotr0py/test-gguf-sample"))


def _quantized_test_rows(qtype, rows, cols):
    if qtype in (gguf.GGMLQuantizationType.Q4_1, gguf.GGMLQuantizationType.Q5_1):
        rng = np.random.default_rng(2710 + int(qtype))
        return gguf.quantize(
            rng.standard_normal((rows, cols)).astype(np.float32), qtype
        )
    sample_dir = _quantized_sample_dir()
    sample = gguf.GGUFReader(sample_dir / f"Quant_{qtype.name}_1024.gguf")
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    width = cols // block * size
    source = sample.tensors[0].data[:rows]
    return np.tile(source, (1, (width + source.shape[1] - 1) // source.shape[1]))[
        :, :width
    ].copy()


@pytest.mark.parametrize(
    "qtype,cols",
    [
        (8, 320),
        (8, 2560),
        (20, 320),
        (21, 256),
        (21, 2560),
        (23, 256),
        (6, 640),
        (6, 2560),
        (18, 2560),
    ],
)
@pytest.mark.parametrize("tokens,top_k", [(1, 10), (3, 1)])
@torch.inference_mode()
def test_indirect_moe_mixed_residency(monkeypatch, qtype, cols, tokens, top_k):
    """Mixed HBM/UVA experts preserve exact sums, repeated routes and tail rows."""
    from vllm.model_executor.offloader import UVAOffloader

    monkeypatch.setenv("VLLM_GGUF_MOE_IQ3_S_LUT", "1")
    monkeypatch.setenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", "1")
    qtype = gguf.GGMLQuantizationType(qtype)
    experts, rows = 512, 129
    data = np.tile(_quantized_test_rows(qtype, rows, cols)[None], (experts, 1, 1))
    _, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    scales = data.reshape(experts, rows, -1, block_bytes)[..., :2].view(np.float16)
    scales *= np.linspace(0.5, 1.5, experts).reshape(experts, 1, 1, 1)
    module = torch.nn.Module()
    module.register_parameter(
        "weight",
        torch.nn.Parameter(torch.tensor(data, device="cuda"), requires_grad=False),
    )
    UVAOffloader(2**30, {"weight"}).wrap_modules(iter([module]))
    weight = module.weight
    assert getattr(weight, "_vllm_is_uva_offloaded", False)
    selected = torch.tensor([0, 257, 511], device="cuda")
    cached = weight.index_select(0, selected)
    expert_bytes = weight[0].numel()
    pointers = torch.arange(experts, device="cuda") * expert_bytes + weight.data_ptr()
    pointers[selected] = (
        torch.arange(3, device="cuda") * expert_bytes + cached.data_ptr()
    )
    routes = [511, 1, 257, 511, 255, 0, 256, 383, 510, 127]
    ids = torch.tensor(routes[: tokens * top_k], dtype=torch.int32, device="cuda").view(
        tokens, top_k
    )
    x = torch.randn(tokens, cols, device="cuda", dtype=torch.float16)
    quant_x = ops.ggml_quantize_row_q8_1(x)
    expected = ops.ggml_moe_q8_vec(
        quant_x, weight, ids, top_k, qtype, rows, tokens, cols, x.dtype
    )
    actual = torch.ops._C.ggml_moe_q8_vec_indirect(
        quant_x, pointers, ids, qtype, rows, tokens, cols, x.dtype
    )
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "qtype", [gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.IQ4_NL]
)
@pytest.mark.parametrize("cols", [256, 320, 512, 640])
@pytest.mark.parametrize("top_k", [1, 10])
@pytest.mark.parametrize("subwarp_env", [None, "1"])
@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts_small_k_subwarp(
    monkeypatch, qtype, cols, top_k, subwarp_env
):
    """Short W2 rows retain exact sums, routing and padded-row coverage."""
    rows, experts, tokens = 129, 512, 10 // top_k
    data = np.tile(_quantized_test_rows(qtype, rows, cols)[None], (experts, 1, 1))
    _, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    scales = data.reshape(experts, rows, -1, block_bytes)[..., :2].view(np.float16)
    scales *= np.linspace(0.5, 1.5, experts).reshape(experts, 1, 1, 1)
    weight = torch.tensor(data, device="cuda")
    torch.manual_seed(2026)
    x = torch.randn(tokens, cols, dtype=torch.float16, device="cuda")
    ids = torch.tensor(
        [0, 1, 127, 254, 255, 256, 257, 383, 510, 511], device="cuda", dtype=torch.int32
    ).view(tokens, top_k)
    monkeypatch.setenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", "0")
    expected = ops.ggml_moe_a8_vec(x, weight, ids, top_k, qtype, rows, tokens)
    if subwarp_env is None:
        monkeypatch.delenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", raising=False)
    else:
        monkeypatch.setenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP", subwarp_env)
    output = torch.full_like(expected, float("nan"))
    quant_x = ops.ggml_quantize_row_q8_1(x)
    ops.ggml_moe_a8_vec_out(x, weight, ids, output, quant_x, top_k, qtype, rows, tokens)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    if (
        "gfx906" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        and qtype == gguf.GGMLQuantizationType.IQ4_NL
        and cols == 320
        and top_k == 10
    ):
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            ops.ggml_moe_a8_vec_out(
                x, weight, ids, output, quant_x, top_k, qtype, rows, tokens
            )
            torch.cuda.synchronize()
        kernels = [
            event.name
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert any(
            "moe_vec_q<" in name and ", 32, false>" in name for name in kernels
        ), kernels


@pytest.mark.parametrize("num_tokens", [1, 3])
@pytest.mark.parametrize("cols", [256, 2560])
@pytest.mark.parametrize("lut_env", [None, "1"])
@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts_iq3_lut_decode(
    monkeypatch, num_tokens, cols, lut_env
):
    """Routed LUT GEMV keeps the dense LUT math and full expert indices."""
    rows, experts, top_k = 129, 512, 10
    qtype = gguf.GGMLQuantizationType.IQ3_S
    data = np.tile(_quantized_test_rows(qtype, rows, cols)[None], (experts, 1, 1))
    _, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    scales = data.reshape(experts, rows, -1, block_bytes)[..., :2].view(np.float16)
    scales *= np.linspace(0.5, 1.5, experts).reshape(experts, 1, 1, 1)
    weight = torch.tensor(data, device="cuda")
    torch.manual_seed(7319)
    x = torch.randn(num_tokens, cols, dtype=torch.float16, device="cuda")
    route = [0, 1, 127, 254, 255, 256, 257, 383, 510, 511]
    ids = torch.tensor(route, device="cuda", dtype=torch.int32).repeat(num_tokens, 1)
    monkeypatch.setenv("VLLM_GGUF_IQ_WIDE", "1")
    monkeypatch.setenv("VLLM_GGUF_IQ_LUT", "2")
    expected = []
    for token in range(num_tokens):
        quant_x = ops.ggml_quantize_row_q8_1(x[token : token + 1])
        for expert in route:
            expected.append(
                ops.ggml_mul_mat_vec_q8(
                    weight[expert], quant_x, qtype, rows, cols, x.dtype
                )
            )
    expected = torch.cat(expected)
    if lut_env is None:
        monkeypatch.delenv("VLLM_GGUF_MOE_IQ3_S_LUT", raising=False)
    else:
        monkeypatch.setenv("VLLM_GGUF_MOE_IQ3_S_LUT", lut_env)
    output = torch.full_like(expected, float("nan"))
    quant_x = ops.ggml_quantize_row_q8_1(x)
    ops.ggml_moe_a8_vec_out(
        x, weight, ids, output, quant_x, top_k, qtype, rows, num_tokens
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("qtype,cols", [(21, 2560), (20, 320)])
@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts_prefill_row_tiles(
    monkeypatch, qtype, cols
):
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    qtype = gguf.GGMLQuantizationType(qtype)
    rows, experts, tokens, top_k = 129, 512, 65, 10
    weight = torch.tensor(
        np.tile(_quantized_test_rows(qtype, rows, cols)[None], (experts, 1, 1)),
        device="cuda",
    )
    ids = torch.tensor(
        [0, 1, 127, 254, 255, 256, 257, 383, 510, 511], device="cuda", dtype=torch.int32
    ).repeat(tokens, 1)
    torch.manual_seed(7319)
    x = torch.randn(tokens, cols, dtype=torch.float16, device="cuda")
    aligned = moe_align_block_size(ids, ops.ggml_moe_get_block_size(qtype), experts)
    env_name = f"VLLM_GGUF_MOE_{qtype.name}_TILE_ROWS"
    monkeypatch.setenv(env_name, "128")
    expected = ops.ggml_moe_a8(x, weight, *aligned, qtype, rows, top_k, tokens)
    for tile in (None, 32, 64):
        if tile is None:
            monkeypatch.delenv(env_name, raising=False)
            expected_tile = (
                32
                if "gfx906"
                in getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
                else 128
            )
        else:
            monkeypatch.setenv(env_name, str(tile))
            expected_tile = tile
        actual = ops.ggml_moe_a8(x, weight, *aligned, qtype, rows, top_k, tokens)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            ops.ggml_moe_a8(x, weight, *aligned, qtype, rows, top_k, tokens)
            torch.cuda.synchronize()
        kernels = [
            e.name
            for e in profile.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert any(
            f"moe_{qtype.name.lower()}<" in name and f", {expected_tile}>" in name
            for name in kernels
        ), kernels


@pytest.mark.parametrize(
    "qtype,cols",
    [
        pytest.param(gguf.GGMLQuantizationType.IQ3_S, 256, id="iq3_s-256"),
        pytest.param(gguf.GGMLQuantizationType.IQ3_S, 2560, id="iq3_s-2560"),
        (gguf.GGMLQuantizationType.IQ2_XS, 256),
        (gguf.GGMLQuantizationType.IQ2_XS, 2560),
        (gguf.GGMLQuantizationType.IQ2_S, 256),
        (gguf.GGMLQuantizationType.IQ2_S, 2560),
        (gguf.GGMLQuantizationType.IQ3_XXS, 256),
        (gguf.GGMLQuantizationType.IQ3_XXS, 2560),
        (gguf.GGMLQuantizationType.IQ4_XS, 2560),
        (gguf.GGMLQuantizationType.IQ4_NL, 256),
        (gguf.GGMLQuantizationType.IQ4_NL, 320),
        (gguf.GGMLQuantizationType.IQ4_NL, 640),
        (gguf.GGMLQuantizationType.IQ4_NL, 2560),
        (gguf.GGMLQuantizationType.Q4_0, 256),
        (gguf.GGMLQuantizationType.Q4_0, 2560),
        (gguf.GGMLQuantizationType.Q8_0, 256),
        (gguf.GGMLQuantizationType.Q8_0, 2560),
    ],
)
@pytest.mark.parametrize("num_tokens", [7, 65])
@pytest.mark.parametrize("top_k", [1, 10])
@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts(qtype, num_tokens, cols, top_k):
    """Grouped prefill must compute experts above 255 and padded token tiles."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    rows, experts = 129, 512
    data = _quantized_test_rows(qtype, rows, cols)
    data = np.tile(data[None], (experts, 1, 1))
    _, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    scales = data.reshape(experts, rows, -1, block_bytes)[..., :2].view(np.float16)
    scales *= np.linspace(0.5, 1.5, experts).reshape(experts, 1, 1, 1)
    weight = torch.tensor(data, device="cuda")
    torch.manual_seed(73)
    x = torch.randn(num_tokens, cols, dtype=torch.float16, device="cuda")
    # Include both sides of the old limit and the last expert. Repetition
    # exercises a full token tile as well as expert padding.
    ids = torch.tensor(
        [0, 1, 127, 254, 255, 256, 257, 383, 510, 511], device="cuda", dtype=torch.int32
    ).repeat(num_tokens, 1)
    if top_k == 1:
        ids = ids.flatten()[:num_tokens, None].contiguous()
    block_size = ops.ggml_moe_get_block_size(qtype)
    assert block_size > 0, "grouped MoE kernel is unavailable for this format"
    aligned = moe_align_block_size(ids, block_size, experts)
    expected = ops.ggml_moe_a8_vec(x, weight, ids, top_k, qtype, rows, num_tokens)
    actual = ops.ggml_moe_a8(x, weight, *aligned, qtype, rows, top_k, num_tokens)

    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "w1_type,w2_type,top_k",
    [
        (gguf.GGMLQuantizationType.IQ4_XS, gguf.GGMLQuantizationType.Q8_0, 10),
        (gguf.GGMLQuantizationType.IQ3_S, gguf.GGMLQuantizationType.Q8_0, 10),
        (gguf.GGMLQuantizationType.IQ3_S, gguf.GGMLQuantizationType.IQ4_NL, 10),
        (gguf.GGMLQuantizationType.IQ3_S, gguf.GGMLQuantizationType.IQ4_NL, 2),
    ],
)
@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts_bounds_prefill_cache(
    workspace_init, w1_type, w2_type, top_k
):
    """Layers and tail chunks must share scratch without retaining each shape."""
    torch.manual_seed(2026)
    experts, rows, cols = 512, 512, 256
    w1 = torch.from_numpy(
        np.tile(_quantized_test_rows(w1_type, rows, cols)[None], (experts, 1, 1))
    )
    w1 = w1.reshape(experts, rows, -1).cuda()
    w2 = torch.from_numpy(
        np.tile(_quantized_test_rows(w2_type, cols, rows // 2)[None], (experts, 1, 1))
    )
    w2 = w2.reshape(experts, cols, -1).cuda()
    layers = [(w1, w2), (w1.clone(), w2.clone())]
    x = torch.randn(513, cols, dtype=torch.float16, device="cuda")
    ids = torch.randint(experts, (513, top_k), dtype=torch.int32, device="cuda")
    weights = torch.softmax(torch.randn(513, top_k, device="cuda"), dim=-1)
    tensor_cache = set(gguf_layer._GGUF_TENSOR_BUFFER_CACHE)
    q8_cache = set(gguf_layer._GGUF_Q8_1_BUFFER_CACHE)
    initial = gguf_layer.fused_moe_gguf(
        x[:257], w1, w2, weights[:257], ids[:257], int(w1_type), int(w2_type), "silu"
    )
    assert torch.isfinite(initial).all()
    expected = initial.clone()
    from vllm.v1.worker.workspace import current_workspace_manager

    current_workspace_manager().lock()
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    for w1, w2 in layers:
        for tokens in [143, 32, 257, 97, 513]:
            output = gguf_layer.fused_moe_gguf(
                x[:tokens],
                w1,
                w2,
                weights[:tokens],
                ids[:tokens],
                int(w1_type),
                int(w2_type),
                "silu",
            )
            assert torch.isfinite(output).all()
            if tokens == 257 and w1 is layers[0][0]:
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
            del output
    torch.cuda.synchronize()
    torch.testing.assert_close(initial, expected, rtol=0, atol=0)
    assert torch.cuda.memory_allocated() == allocated
    assert set(gguf_layer._GGUF_TENSOR_BUFFER_CACHE) == tensor_cache
    assert set(gguf_layer._GGUF_Q8_1_BUFFER_CACHE) == q8_cache


@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts_prefill_streams(workspace_init):
    """The scratch lease must cover activation and all consumers on each stream."""
    torch.manual_seed(2027)
    experts, rows, cols, tokens, top_k = 512, 512, 256, 257, 10
    w1_type = gguf.GGMLQuantizationType.IQ4_XS
    w2_type = gguf.GGMLQuantizationType.Q8_0
    w1 = torch.from_numpy(
        np.tile(_quantized_test_rows(w1_type, rows, cols)[None], (experts, 1, 1))
    )
    w1 = w1.reshape(experts, rows, -1).cuda()
    w2 = torch.from_numpy(
        np.tile(_quantized_test_rows(w2_type, cols, rows // 2)[None], (experts, 1, 1))
    )
    w2 = w2.reshape(experts, cols, -1).cuda()
    inputs = [
        torch.randn(tokens, cols, dtype=torch.float16, device="cuda") for _ in range(4)
    ]
    ids = torch.randint(experts, (tokens, top_k), dtype=torch.int32, device="cuda")
    weights = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1)

    def forward(x):
        return gguf_layer.fused_moe_gguf(
            x, w1, w2, weights, ids, int(w1_type), int(w2_type), "silu"
        )

    expected = [forward(x).clone() for x in inputs]
    assert all(torch.isfinite(output).all() for output in expected)
    from vllm.v1.worker.workspace import current_workspace_manager

    current_workspace_manager().lock()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    actual = []
    for index in range(12):
        with torch.cuda.stream(streams[index % 2]):
            actual.append(forward(inputs[index % len(inputs)]))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for index, output in enumerate(actual):
        torch.testing.assert_close(
            output, expected[index % len(inputs)], rtol=0, atol=0
        )


@pytest.mark.parametrize("tokens", [1, 32])
@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts_workspace_graph(
    workspace_init, tokens
):
    """Decode and capture retain stable, independent storage for graph replay."""
    from vllm.v1.worker.workspace import current_workspace_manager

    torch.manual_seed(2028)
    experts, rows, cols, top_k = 512, 512, 256, 10
    w1_type = gguf.GGMLQuantizationType.IQ4_XS
    w2_type = gguf.GGMLQuantizationType.Q8_0
    w1 = torch.tensor(
        np.tile(_quantized_test_rows(w1_type, rows, cols)[None], (experts, 1, 1)),
        device="cuda",
    )
    w2 = torch.tensor(
        np.tile(_quantized_test_rows(w2_type, cols, rows // 2)[None], (experts, 1, 1)),
        device="cuda",
    )
    x = torch.randn(tokens, cols, dtype=torch.float16, device="cuda") * 0.1
    ids = torch.randint(experts, (tokens, top_k), dtype=torch.int32, device="cuda")
    weights = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1)

    def forward():
        return gguf_layer.fused_moe_gguf(
            x, w1, w2, weights, ids, int(w1_type), int(w2_type), "silu"
        )

    expected = forward().clone()
    assert torch.isfinite(expected).all()
    current_workspace_manager().lock()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward()
    for scale in [1.0, 0.5, 0.0]:
        x.mul_(scale)
        expected = forward().clone()
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [191, 192, 217])
@torch.inference_mode()
def test_iq_moe_prefill_crossover_matches_vector(num_tokens):
    """The full IQ2/IQ4 pipeline preserves outputs across the prefill crossover."""
    experts, hidden, intermediate, top_k = 512, 256, 128, 10
    w1 = torch.tensor(
        np.tile(
            _quantized_test_rows(gguf.GGMLQuantizationType.IQ2_XS, 256, hidden)[None],
            (experts, 1, 1),
        ),
        device="cuda",
    )
    w2 = torch.tensor(
        np.tile(
            _quantized_test_rows(
                gguf.GGMLQuantizationType.IQ4_NL, hidden, intermediate
            )[None],
            (experts, 1, 1),
        ),
        device="cuda",
    )
    torch.manual_seed(7319)
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.float16) * 0.1
    ids = torch.topk(torch.randn(num_tokens, experts, device="cuda"), top_k).indices
    ids = ids.to(torch.int32)
    weights = torch.softmax(torch.randn(num_tokens, top_k, device="cuda"), dim=-1)
    first = ops.ggml_moe_a8_vec(x, w1, ids, top_k, 17, 256, num_tokens)
    activated = torch.empty(
        num_tokens * top_k, intermediate, device=x.device, dtype=x.dtype
    )
    torch.ops._C.silu_and_mul(activated, first)
    second = ops.ggml_moe_a8_vec(
        activated, w2, ids, 1, 20, hidden, num_tokens * top_k
    ).reshape(num_tokens, top_k, hidden)
    expected = torch.empty_like(x)
    ops.moe_weighted_sum(second, weights, expected)
    actual = gguf_layer._fused_moe_gguf(x, w1, w2, weights, ids, 17, 20, "silu")
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "w1_type,w2_type,grouped_w1,grouped_w2",
    [
        (
            gguf.GGMLQuantizationType.IQ3_S,
            gguf.GGMLQuantizationType.IQ4_NL,
            True,
            True,
        ),
        (
            gguf.GGMLQuantizationType.IQ2_XS,
            gguf.GGMLQuantizationType.IQ4_XS,
            True,
            True,
        ),
        (gguf.GGMLQuantizationType.IQ4_NL, gguf.GGMLQuantizationType.Q8_0, True, True),
    ],
)
@torch.inference_mode()
def test_grouped_moe_matches_mmvq_with_512_experts_mixed_formats(
    monkeypatch, w1_type, w2_type, grouped_w1, grouped_w2
):
    """Each supported projection uses MMQ even if its partner needs MMVQ."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    experts, hidden, intermediate, top_k, tokens = 512, 256, 256, 10, 257
    w1 = torch.tensor(
        np.tile(
            _quantized_test_rows(w1_type, 2 * intermediate, hidden)[None],
            (experts, 1, 1),
        ),
        device="cuda",
    )
    w2 = torch.tensor(
        np.tile(
            _quantized_test_rows(w2_type, hidden, intermediate)[None], (experts, 1, 1)
        ),
        device="cuda",
    )
    # Different output rows across experts expose a lost expert stride when
    # the down projection is sliced into column bands.
    w2[1::2] = w2[1::2].flip(1)
    torch.manual_seed(7319)
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.float16) * 0.1
    ids = torch.topk(torch.randn(tokens, experts, device="cuda"), top_k).indices.int()
    weights = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1)
    if grouped_w1:
        aligned = moe_align_block_size(
            ids, ops.ggml_moe_get_block_size(w1_type), experts
        )
        first = ops.ggml_moe_a8(
            x, w1, *aligned, w1_type, 2 * intermediate, top_k, tokens
        )
    else:
        first = ops.ggml_moe_a8_vec(
            x, w1, ids, top_k, w1_type, 2 * intermediate, tokens
        )
    activated = torch.empty(
        tokens * top_k, intermediate, device=x.device, dtype=x.dtype
    )
    torch.ops._C.silu_and_mul(activated, first)
    if grouped_w2:
        aligned = moe_align_block_size(
            ids, ops.ggml_moe_get_block_size(w2_type), experts
        )
        second = ops.ggml_moe_a8(
            activated, w2, *aligned, w2_type, hidden, 1, tokens * top_k
        )
    else:
        second = ops.ggml_moe_a8_vec(
            activated, w2, ids, 1, w2_type, hidden, tokens * top_k
        )
    second = second.reshape(tokens, top_k, hidden)
    expected = torch.empty_like(x)
    ops.moe_weighted_sum(second, weights, expected)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
        actual = gguf_layer.fused_moe_gguf(
            x, w1, w2, weights, ids, w1_type, w2_type, "silu"
        )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert sum(e.count for e in p.key_averages() if e.key == "_C::ggml_moe_a8") == (
        int(grouped_w1) + int(grouped_w2)
    )
    monkeypatch.setattr(gguf_layer, "_gguf_moe_down_rows", lambda *_: 192)
    for fused_activation in (False, True):
        monkeypatch.setenv(
            "VLLM_GGUF_MOE_PREFILL_FUSED_ACT", str(int(fused_activation))
        )
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as p:
            banded = gguf_layer.fused_moe_gguf(
                x, w1, w2, weights, ids, w1_type, w2_type, "silu"
            )
        torch.testing.assert_close(banded, expected, atol=0, rtol=0)
        quantizer = (
            "_C::ggml_silu_and_mul_quantize_row_q8_1"
            if fused_activation
            else "_C::ggml_quantize_row_q8_1"
        )
        assert sum(e.count for e in p.key_averages() if e.key == quantizer) == 1



def _dequantized_reference(data, qtype):
    decoded = gguf.dequantize(data, qtype)
    if qtype not in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q5_K):
        return torch.from_numpy(decoded).double()
    # The dequantizer rounds coefficient products in FP16 even for FP32
    # output. HIP contracts its final half multiply/subtract into an FMA.
    _, size = gguf.GGML_QUANT_SIZES[qtype]
    raw = data.reshape(-1, size)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    minimum = raw[:, 2:4].copy().view(np.float16).astype(np.float32)
    sc, m = gguf.quants.Q4_K.get_scale_min(raw[:, 4:16].copy())
    scale = (d * sc).reshape(-1, 8, 1)
    offset = (minimum * m).reshape(-1, 8, 1)
    values = decoded.reshape(-1, 8, 32)
    integer = np.divide(
        values + offset, scale, out=np.zeros_like(values), where=scale != 0
    ).round()
    product = scale.astype(np.float16).astype(np.float32) * integer
    if not gguf_layer.current_platform.is_rocm():
        product = product.astype(np.float16).astype(np.float32)
    rounded = (product - offset.astype(np.float16).astype(np.float32)).astype(
        np.float16
    )
    return torch.from_numpy(rounded.reshape(decoded.shape)).double()


def _quantized_dot_reference(data, qtype, quant_x, cols, *, mmq=False):
    """CPU decoded weights plus each format's documented Q8 correction."""
    batch = quant_x.shape[0]
    blocks = quant_x.cpu().view(torch.uint8).reshape(batch, -1, 36)
    ds = blocks[..., :4].contiguous().view(torch.float16).double()
    qs = blocks[..., 4:].contiguous().view(torch.int8).double()
    dq_x = (ds[..., :1] * qs).reshape(batch, -1)[:, :cols]
    weight = torch.from_numpy(gguf.dequantize(data, qtype)).double()
    result = dq_x @ weight.T
    if mmq and qtype == gguf.GGMLQuantizationType.Q5_0:
        # MMQ centers the 5-bit values in its tile; MMVQ uses the original sum.
        return result
    count = cols // 32
    scale_x = ds[:, :count, 0]
    sums_x = ds[:, :count, 1]
    sum_quant = scale_x * qs[:, :count].sum(dim=-1)
    if qtype in (gguf.GGMLQuantizationType.Q4_1, gguf.GGMLQuantizationType.Q5_1):
        _, size = gguf.GGML_QUANT_SIZES[qtype]
        metadata = torch.from_numpy(data.reshape(len(data), -1, size)[..., :4].copy())
        metadata = metadata.view(torch.float16).double()
        dw, minimum = metadata[..., 0], metadata[..., 1]
        unsigned = torch.where(
            dw[..., None] != 0,
            (weight.reshape(len(data), count, 32) - minimum[..., None]) / dw[..., None],
            0,
        ).round()
        dots = torch.einsum("nbi,mbi->mnb", unsigned, qs[:, :count])
        # These two existing kernels multiply the half2 metadata in FP16.
        coefficient = (dw[None] * scale_x[:, None]).half().double()
        offset = (minimum[None] * sums_x[:, None]).half().double()
        return (coefficient * dots + offset).sum(dim=-1)
    if mmq and qtype in (
        gguf.GGMLQuantizationType.Q4_K,
        gguf.GGMLQuantizationType.Q5_K,
    ):
        _, size = gguf.GGML_QUANT_SIZES[qtype]
        raw = data.reshape(-1, size)
        minimum = raw[:, 2:4].copy().view(np.float16).astype(np.float64)
        _, minima = gguf.quants.Q4_K.get_scale_min(raw[:, 4:16].copy())
        offset = torch.from_numpy(-(minimum * minima).reshape(len(data), count))
    elif qtype in (gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q5_0):
        _, size = gguf.GGML_QUANT_SIZES[qtype]
        scales = torch.from_numpy(data.reshape(len(data), -1, size)[..., :2].copy())
        offset = scales.view(torch.float16).double().squeeze(-1)
        offset *= -8 if qtype == gguf.GGMLQuantizationType.Q4_0 else -16
    elif qtype == gguf.GGMLQuantizationType.IQ1_S:
        raw = data.reshape(len(data), -1, 50)
        d = raw[..., :2].copy().view(np.float16).astype(np.float64)
        high = raw[..., 34:].copy().view(np.uint16)
        multiplier = 2 * ((high >> 12) & 7).astype(np.float64) + 1
        delta = np.where((high & 0x8000) == 0, 0.125, -0.125) - 1
        offset = torch.from_numpy((d * multiplier * delta).reshape(len(data), count))
    else:
        return result
    return result + torch.einsum("nb,mb->mn", offset, sums_x - sum_quant)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_all_gguf_weight_formats_match_cpu_reference_and_graph(qtype, dtype):
    """Format coverage must include affine sums, odd rows and Q8 padding."""
    torch.manual_seed(2710 + int(qtype))
    for cols in (768, 1024):
        data = _quantized_test_rows(qtype, 3, cols)
        raw = torch.tensor(data, device="cuda")
        _TEST_WEIGHT_STORAGE.append(raw)
        dequant = ops.ggml_dequantize(raw, int(qtype), 3, cols, torch.float32).cpu()
        torch.testing.assert_close(
            dequant.double(),
            _dequantized_reference(data, qtype),
            atol=0.001,
            rtol=0.001,
        )
        empty = gguf_layer.fused_mul_mat_gguf(
            torch.empty((0, cols), device="cuda", dtype=dtype), raw, int(qtype)
        )
        assert empty.shape == (0, 3)
        for batch in (1, 4, 5, 8):
            x = torch.randn((batch, cols), device="cuda", dtype=dtype) * 0.2
            quant_x = ops.ggml_quantize_row_q8_1(x)
            expected = _quantized_dot_reference(data, qtype, quant_x, cols)
            actual = ops.ggml_mul_mat_vec_q8(raw, quant_x, int(qtype), 3, cols, dtype)
            atol, rtol = (0.001, 2e-4) if dtype == torch.float32 else (0.02, 0.01)
            torch.testing.assert_close(
                actual.cpu().double(), expected, atol=atol, rtol=rtol
            )
            if batch == 1:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = ops.ggml_mul_mat_vec_q8(
                        raw, quant_x, int(qtype), 3, cols, dtype
                    )
                    observed = output.clone()
                    output.fill_(float("nan"))
                for _ in range(2):
                    graph.replay()
                    torch.testing.assert_close(observed, actual, atol=0, rtol=0)
                quant_x.copy_(ops.ggml_quantize_row_q8_1(torch.zeros_like(x)))
                for _ in range(2):
                    graph.replay()
                    torch.testing.assert_close(
                        observed, torch.zeros_like(actual), atol=0, rtol=0
                    )
        if cols == 1024:
            for batch in (17, 65):
                x = torch.randn((batch, cols), device="cuda", dtype=dtype) * 0.2
                quant_x = ops.ggml_quantize_row_q8_1(x)
                expected = _quantized_dot_reference(
                    data, qtype, quant_x, cols, mmq=True
                )
                actual = ops.ggml_mul_mat_a8(raw, x, int(qtype), 3)
                torch.testing.assert_close(
                    actual.cpu().double(), expected, atol=atol, rtol=rtol
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize(
    ("qtype", "wide_env"),
    [
        (gguf.GGMLQuantizationType.IQ2_XXS, "VLLM_GGUF_IQ2_XXS_WIDE"),
        (gguf.GGMLQuantizationType.IQ1_S, "VLLM_GGUF_IQ1_S_WIDE"),
    ],
    ids=["IQ2_XXS", "IQ1_S"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("variant", ["1", "2", "3"])
@torch.inference_mode()
def test_iq_wide_candidates_match_reference_and_graph(
    monkeypatch, qtype, wide_env, dtype, variant
):
    """Exercise IQ decoders against generic MMVQ and CPU math."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 experimental IQ routing")
    torch.manual_seed(817 + int(qtype))
    monkeypatch.setenv("VLLM_GGUF_IQ_WIDE", "1")
    monkeypatch.delenv("VLLM_GGUF_IQ2_XXS_WIDE", raising=False)
    monkeypatch.delenv("VLLM_GGUF_IQ1_S_WIDE", raising=False)

    for rows, cols in ((3, 768), (65, 4096), (5, 17408)):
        if rows == 3:
            data = _quantized_test_rows(qtype, rows, cols)
        else:
            block, size = gguf.GGML_QUANT_SIZES[qtype]
            rng = np.random.default_rng(817 + int(qtype) + cols)
            data = rng.integers(
                0, 256, size=(rows, cols // block * size), dtype=np.uint8
            )
            metadata = data.reshape(-1, size)
            metadata[:, :2] = np.array([0.03125], dtype=np.float16).view(np.uint8)
        raw = torch.tensor(data, device="cuda")
        _TEST_WEIGHT_STORAGE.append(raw)
        for batch in (1, 2, 3, 4, 5, 8):
            x = torch.randn((batch, cols), device="cuda", dtype=dtype) * 0.2
            quant_x = ops.ggml_quantize_row_q8_1(x)
            expected = _quantized_dot_reference(data, qtype, quant_x, cols)

            monkeypatch.setenv(wide_env, "0")
            generic = ops.ggml_mul_mat_vec_q8(
                raw, quant_x, int(qtype), rows, cols, dtype
            )
            monkeypatch.setenv(wide_env, variant)
            candidate = ops.ggml_mul_mat_vec_q8(
                raw, quant_x, int(qtype), rows, cols, dtype
            )
            atol, rtol = (0.001, 2e-4) if dtype == torch.float32 else (0.02, 0.01)
            torch.testing.assert_close(
                generic.cpu().double(), expected, atol=atol, rtol=rtol
            )
            torch.testing.assert_close(
                candidate.cpu().double(), expected, atol=atol, rtol=rtol
            )
            torch.testing.assert_close(candidate, generic, atol=atol, rtol=rtol)

            if batch == 1:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = ops.ggml_mul_mat_vec_q8(
                        raw, quant_x, int(qtype), rows, cols, dtype
                    )
                    observed = output.clone()
                    output.fill_(float("nan"))
                for _ in range(2):
                    graph.replay()
                    torch.testing.assert_close(observed, candidate, atol=0, rtol=0)
                quant_x.copy_(ops.ggml_quantize_row_q8_1(torch.zeros_like(x)))
                for _ in range(2):
                    graph.replay()
                    torch.testing.assert_close(
                        observed, torch.zeros_like(candidate), atol=0, rtol=0
                    )
            monkeypatch.delenv(wide_env, raising=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize(
    ("qtype", "wide_env"),
    [
        (gguf.GGMLQuantizationType.IQ2_XXS, "VLLM_GGUF_IQ2_XXS_WIDE"),
        (gguf.GGMLQuantizationType.IQ1_S, "VLLM_GGUF_IQ1_S_WIDE"),
    ],
    ids=["IQ2_XXS", "IQ1_S"],
)
@torch.inference_mode()
def test_iq_candidate_gates_launch_selected_kernel(monkeypatch, qtype, wide_env):
    """Numerical equivalence alone must not accept an unused candidate gate."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 experimental IQ routing")
    raw = torch.tensor(_quantized_test_rows(qtype, 3, 768), device="cuda")
    _TEST_WEIGHT_STORAGE.append(raw)
    x = torch.randn((1, 768), device="cuda", dtype=torch.float16)
    quant_x = ops.ggml_quantize_row_q8_1(x)
    for master, variant, expected in (
        ("1", "0", "mul_mat_vec_q<"),
        ("1", "1", "mul_mat_vec_iq_wide<"),
        ("1", "2", "mul_mat_vec_iq_lut<"),
        ("1", "3", "mul_mat_vec_iq_lut<"),
        ("0", "2", "mul_mat_vec_q<"),
    ):
        monkeypatch.setenv("VLLM_GGUF_IQ_WIDE", master)
        monkeypatch.setenv(wide_env, variant)
        ops.ggml_mul_mat_vec_q8(raw, quant_x, int(qtype), 3, 768, x.dtype)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            ops.ggml_mul_mat_vec_q8(raw, quant_x, int(qtype), 3, 768, x.dtype)
            torch.cuda.synchronize()
        kernels = [
            event.name
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert any(expected in name for name in kernels), kernels


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_all_format_candidates_preserve_reference_and_poisoned_output(
    monkeypatch, qtype, dtype
):
    """Candidate scheduling must retain each format's scale and sum semantics."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 candidate routing")
    iq = qtype.name.startswith("IQ")
    monkeypatch.setenv("VLLM_GGUF_IQ_WIDE", "1")
    monkeypatch.setenv("VLLM_GGUF_IQ_LUT_TYPE", str(int(qtype)))
    monkeypatch.setenv("VLLM_GGUF_MMVQ_SCHEDULE_TYPE", str(int(qtype)))
    variants = (
        [("2", "0"), ("3", "0")]
        if iq
        else [("4", "0"), ("4", "1"), ("8", "0"), ("8", "1")]
    )
    torch.manual_seed(4100 + int(qtype))
    for cols in (768, 4096, 17408):
        data = _quantized_test_rows(qtype, 5, cols)
        raw = torch.tensor(data, device="cuda")
        _TEST_WEIGHT_STORAGE.append(raw)
        for batch in (1, 4, 5):
            x = torch.randn((batch, cols), device="cuda", dtype=dtype) * 0.2
            quant_x = ops.ggml_quantize_row_q8_1(x)
            expected = _quantized_dot_reference(data, qtype, quant_x, cols)
            atol, rtol = (0.001, 2e-4) if dtype == torch.float32 else (0.02, 0.01)
            monkeypatch.setenv("VLLM_GGUF_IQ_LUT", "0")
            monkeypatch.setenv("VLLM_GGUF_MMVQ_SCHEDULE", "0")
            baseline = ops.ggml_mul_mat_vec_q8(
                raw, quant_x, int(qtype), 5, cols, dtype
            )
            for variant, shared in variants:
                monkeypatch.setenv("VLLM_GGUF_IQ_LUT", variant if iq else "0")
                monkeypatch.setenv("VLLM_GGUF_MMVQ_SCHEDULE", "0" if iq else variant)
                monkeypatch.setenv("VLLM_GGUF_MMVQ_SHARED_X", shared)
                output = torch.full(
                    (batch, 5), float("nan"), device="cuda", dtype=dtype
                )
                ops.ggml_mul_mat_vec_q8_out(raw, quant_x, output, int(qtype), 5, cols)
                torch.testing.assert_close(
                    output.cpu().double(), expected, atol=atol, rtol=rtol
                )
                if int(qtype) in (17, 18, 21, 22, 29):
                    torch.testing.assert_close(output, baseline, atol=0, rtol=0)
                if batch == 1:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output.fill_(float("nan"))
                        ops.ggml_mul_mat_vec_q8_out(
                            raw, quant_x, output, int(qtype), 5, cols
                        )
                        observed = output.clone()
                    for _ in range(2):
                        graph.replay()
                        torch.testing.assert_close(
                            observed.cpu().double(), expected, atol=atol, rtol=rtol
                        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES, ids=lambda t: t.name)
@torch.inference_mode()
def test_all_format_candidate_gates_launch_selected_kernel(monkeypatch, qtype):
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 candidate routing")
    iq = qtype.name.startswith("IQ")
    monkeypatch.setenv("VLLM_GGUF_IQ_WIDE", "1")
    monkeypatch.delenv("VLLM_GGUF_IQ_LUT_TYPE", raising=False)
    monkeypatch.delenv("VLLM_GGUF_MMVQ_SCHEDULE_TYPE", raising=False)
    raw = torch.tensor(_quantized_test_rows(qtype, 5, 768), device="cuda")
    _TEST_WEIGHT_STORAGE.append(raw)
    x = torch.randn((1, 768), device="cuda", dtype=torch.float16)
    quant_x = ops.ggml_quantize_row_q8_1(x)
    expected = "mul_mat_vec_iq_lut<" if iq else "mul_mat_vec_q_schedule<"
    for enabled in (False, True):
        monkeypatch.setenv("VLLM_GGUF_IQ_LUT", "2" if iq and enabled else "0")
        monkeypatch.setenv(
            "VLLM_GGUF_MMVQ_SCHEDULE", "4" if not iq and enabled else "0"
        )
        ops.ggml_mul_mat_vec_q8(raw, quant_x, int(qtype), 5, 768, x.dtype)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]) as profile:
            ops.ggml_mul_mat_vec_q8(raw, quant_x, int(qtype), 5, 768, x.dtype)
            torch.cuda.synchronize()
        kernels = [event.name for event in profile.events()
                   if event.device_type == torch.autograd.DeviceType.CUDA]
        if enabled or int(qtype) not in (16, 19):
            assert any(expected in name for name in kernels) == enabled, kernels


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_q6_planar_schedule_preserves_reference_and_poisoned_output(monkeypatch, dtype):
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 candidate routing")
    qt = gguf.GGMLQuantizationType.Q6_K
    monkeypatch.setenv("VLLM_GGUF_MMVQ_SCHEDULE_TYPE", "14")
    for rows, cols in ((5, 768), (65, 17408)):
        data = _quantized_test_rows(qt, rows, cols)
        raw = torch.tensor(data, device="cuda")
        packed = torch.ops._C.ggml_planar_pack(raw, int(qt), rows, cols)
        _TEST_WEIGHT_STORAGE.extend([raw, packed])
        x = torch.randn((1, cols), device="cuda", dtype=dtype) * 0.1
        q = ops.ggml_quantize_row_q8_1(x)
        expected = _quantized_dot_reference(data, qt, q, cols)
        for variant, shared in (("4", "0"), ("4", "1"), ("8", "0"), ("8", "1")):
            monkeypatch.setenv("VLLM_GGUF_MMVQ_SCHEDULE", variant)
            monkeypatch.setenv("VLLM_GGUF_MMVQ_SHARED_X", shared)
            y = torch.empty((1, rows), device="cuda", dtype=dtype)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y.fill_(float("nan"))
                ops.ggml_mul_mat_vec_q8_out(packed, q, y, int(qt), rows, cols)
                observed = y.clone()
            for _ in range(2):
                graph.replay()
                atol, rtol = (0.001, 2e-4) if dtype == torch.float32 else (0.02, 0.01)
                torch.testing.assert_close(
                    observed.cpu().double(), expected, atol=atol, rtol=rtol
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_mixed_format_candidates_preserve_sharded_stride_and_graph(monkeypatch, dtype):
    """One output stride must survive mixed formats and odd shard tails."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 candidate routing")
    monkeypatch.setenv("VLLM_GGUF_IQ_WIDE", "1")
    monkeypatch.setenv("VLLM_GGUF_IQ_LUT", "2")
    monkeypatch.setenv("VLLM_GGUF_MMVQ_SCHEDULE", "8")
    monkeypatch.setenv("VLLM_GGUF_MMVQ_SHARED_X", "1")
    monkeypatch.delenv("VLLM_GGUF_IQ_LUT_TYPE", raising=False)
    monkeypatch.delenv("VLLM_GGUF_MMVQ_SCHEDULE_TYPE", raising=False)
    types = [
        gguf.GGMLQuantizationType[name]
        for name in ("IQ1_M", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "Q8_0")
    ]
    data = [_quantized_test_rows(t, 3 + 2 * (i % 2), 768) for i, t in enumerate(types)]
    weights = [torch.tensor(d, device="cuda") for d in data]
    _TEST_WEIGHT_STORAGE.extend(weights)
    rows = sum(d.shape[0] for d in data)
    for batch in (1, 2, 3, 4, 5):
        x = torch.randn((batch, 768), device="cuda", dtype=dtype) * 0.1
        q = ops.ggml_quantize_row_q8_1(x)
        expected = torch.cat(
            [_quantized_dot_reference(d, t, q, 768) for d, t in zip(data, types)],
            dim=1,
        )
        y = torch.empty((batch, rows), device="cuda", dtype=dtype)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y.fill_(float("nan"))
            ops.ggml_mul_mat_vec_q8_sharded_out(weights, q, y, types, 768)
            observed = y.clone()
        atol, rtol = (0.001, 2e-4) if dtype == torch.float32 else (0.02, 0.01)
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(
                observed.cpu().double(), expected, atol=atol, rtol=rtol
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("cols", [512, 768])
@torch.inference_mode()
def test_grouped_planar_shards_use_the_output_stride(dtype, cols):
    """A same-type planar group narrower than the layer must stride output rows by
    the whole output width; q/k as Q4_K followed by v as Q6_K is the common case."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 planar routing")
    q4_k, q6_k = gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K
    # (q, k, v): q and k form one group; the second order keeps every group alone.
    for layout in (((q4_k, 64), (q4_k, 32), (q6_k, 32)), ((q4_k, 64), (q6_k, 32), (q4_k, 32))):
        data = [_quantized_test_rows(t, rows, cols) for t, rows in layout]
        types = [t for t, _ in layout]
        weights = []
        for d, (t, _) in zip(data, layout):
            raw = torch.tensor(d, device="cuda")
            packed = torch.ops._C.ggml_planar_pack(raw, int(t), d.shape[0], cols)
            _TEST_WEIGHT_STORAGE.extend([raw, packed])
            weights.append(packed)
        rows = sum(d.shape[0] for d in data)
        x = torch.randn((8, cols), device="cuda", dtype=dtype) * 0.1
        q = ops.ggml_quantize_row_q8_1(x)
        expected = torch.cat(
            [_quantized_dot_reference(d, t, q, cols) for d, t in zip(data, types)],
            dim=1,
        )
        atol, rtol = (0.001, 2e-4) if dtype == torch.float32 else (0.02, 0.01)
        for batch in (1, 2, 3, 4, 5, 6, 7, 8):
            # Poisoned output: a wrong stride leaves part of a row unwritten.
            y = torch.full((batch, rows), float("nan"), device="cuda", dtype=dtype)
            ops.ggml_mul_mat_vec_q8_sharded_out(weights, q[:batch], y, types, cols)
            torch.testing.assert_close(y.cpu().double(), expected[:batch], atol=atol, rtol=rtol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_shared_activation_preserves_all_formats_and_graph(monkeypatch, dtype):
    """Sharing must retain single-kernel math, strides and replay overwrite."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 shared activation")
    monkeypatch.setenv("VLLM_GGUF_SHARED_ACTIVATION", "1")
    torch.manual_seed(2810)
    for cols in (768, 5120, 17408):
        weights = []
        for qtype in _NATIVE_WEIGHT_TYPES:
            rows = 2049 if qtype == 8 else (65 if qtype in (12, 13, 14) else 5)
            data = _quantized_test_rows(qtype, rows, cols)
            if len(data) < rows:
                data = np.tile(data, ((rows + len(data) - 1) // len(data), 1))[:rows]
            raw = torch.tensor(data, device="cuda")
            _TEST_WEIGHT_STORAGE.append(raw)
            weight = raw
            if qtype in (12, 13, 14):
                weight = torch.ops._C.ggml_planar_pack(raw, int(qtype), rows, cols)
                _TEST_WEIGHT_STORAGE.append(weight)
            weights.append(weight)
        x = torch.randn((4, cols), device="cuda", dtype=dtype) * 0.1
        for batch in (1, 2, 4):
            expected = torch.cat(
                [
                    ops.ggml_mul_mat_vec_a8(w, x[:batch], int(t), w.shape[0])
                    for w, t in zip(weights, _NATIVE_WEIGHT_TYPES)
                ],
                dim=1,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = ops.ggml_mul_mat_vec_a8_sharded(
                    weights, x[:batch], _NATIVE_WEIGHT_TYPES
                )
                observed = output.clone()
                output.fill_(float("nan"))
            for _ in range(2):
                graph.replay()
                torch.testing.assert_close(observed, expected, atol=0, rtol=0)
        # Exercise both single-representation producers as well as the dual one.
        for indices in ([7, 8], [0, 4, 18]):
            selected = [weights[i] for i in indices]
            types = [_NATIVE_WEIGHT_TYPES[i] for i in indices]
            for prepared in ("0", "1"):
                monkeypatch.setenv("VLLM_GGUF_K45_PREPARED", prepared)
                expected = torch.cat(
                    [
                        ops.ggml_mul_mat_vec_a8(w, x[:1], int(t), w.shape[0])
                        for w, t in zip(selected, types)
                    ],
                    dim=1,
                )
                actual = ops.ggml_mul_mat_vec_a8_sharded(selected, x[:1], types)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        x.zero_()
        graph.replay()
        torch.testing.assert_close(observed, torch.zeros_like(observed), atol=0, rtol=0)


def _make_layer(
    shard_offset_map: dict[int, tuple[int, int, int]],
    shard_weight_type: dict[int, int],
) -> SimpleNamespace:
    qweight = torch.empty((5, 4), dtype=torch.uint8)
    qweight.shard_id = list(shard_offset_map)
    qweight.shard_offset_map = shard_offset_map
    qweight_type = SimpleNamespace(shard_weight_type=shard_weight_type)
    return SimpleNamespace(qweight=qweight, qweight_type=qweight_type)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize(
    "qtype", [gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q5_K]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_prepared_k45_preserves_math_graph_replay_and_fallback(
    monkeypatch, qtype, dtype
):
    """The private producer/consumer must match standard Q8 and fully write tails."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 prepared routing")
    torch.manual_seed(2710)
    monkeypatch.setenv("VLLM_GGUF_K45_WIDE", "1")
    monkeypatch.setenv("VLLM_GGUF_K45_INT_ACC", "1")
    for rows, cols in (
        (65, 768),
        (64, 5120),
        (65, 6144),
        (65, 17408),
        (63, 1024),
        (65, 29440),
    ):
        data = _quantized_test_rows(qtype, rows, cols)
        raw = torch.tensor(data, device="cuda")
        packed = torch.ops._C.ggml_planar_pack(raw, int(qtype), rows, cols)
        _TEST_WEIGHT_STORAGE.extend((raw, packed))
        x = torch.randn((4, cols), device="cuda", dtype=dtype) * 0.2
        original_x = x.clone()
        for batch in (1, 2, 4):
            monkeypatch.setenv("VLLM_GGUF_K45_PREPARED", "0")
            quant_x = ops.ggml_quantize_row_q8_1(x[:batch])
            expected = ops.ggml_mul_mat_vec_a8(packed, x[:batch], int(qtype), rows)
            monkeypatch.setenv("VLLM_GGUF_K45_PREPARED", "1")
            actual = ops.ggml_mul_mat_vec_a8(packed, x[:batch], int(qtype), rows)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                ops.ggml_quantize_row_q8_1(x[:batch]), quant_x, atol=0, rtol=0
            )
            if batch != 1:
                continue
            reference = _quantized_dot_reference(data, qtype, quant_x, cols)
            atol, rtol = (0.003, 3e-4) if dtype == torch.float32 else (0.03, 0.01)
            torch.testing.assert_close(
                actual.cpu().double(), reference, atol=atol, rtol=rtol
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = ops.ggml_mul_mat_vec_a8(packed, x[:1], int(qtype), rows)
                observed = output.clone()
                output.fill_(float("nan"))
            for zero_input in (False, True):
                if zero_input:
                    x.zero_()
                for _ in range(2):
                    graph.replay()
                    torch.testing.assert_close(
                        observed,
                        torch.zeros_like(expected) if zero_input else expected,
                        atol=0,
                        rtol=0,
                    )
            x.copy_(original_x)
        if cols == 768:
            for alternating in (False, True):
                probe = torch.ones_like(x[:1])
                if alternating:
                    probe[:, 1::2] = -1
                monkeypatch.setenv("VLLM_GGUF_K45_PREPARED", "0")
                expected = ops.ggml_mul_mat_vec_a8(packed, probe, int(qtype), rows)
                monkeypatch.setenv("VLLM_GGUF_K45_PREPARED", "1")
                actual = ops.ggml_mul_mat_vec_a8(packed, probe, int(qtype), rows)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for gate in ("VLLM_GGUF_K45_INT_ACC", "VLLM_GGUF_K45_WIDE"):
            monkeypatch.setenv(gate, "0")
            monkeypatch.setenv("VLLM_GGUF_K45_PREPARED", "0")
            expected = ops.ggml_mul_mat_vec_a8(packed, x[:1], int(qtype), rows)
            monkeypatch.setenv("VLLM_GGUF_K45_PREPARED", "1")
            actual = ops.ggml_mul_mat_vec_a8(packed, x[:1], int(qtype), rows)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            monkeypatch.setenv(gate, "1")
        expected = ops.ggml_mul_mat_vec_a8(packed, x[:1], int(qtype), rows)
        monkeypatch.setenv("VLLM_GGUF_MMVQ_ZERO_OUTPUT", "1")
        torch.testing.assert_close(
            ops.ggml_mul_mat_vec_a8(packed, x[:1], int(qtype), rows),
            expected,
            atol=0,
            rtol=0,
        )
        monkeypatch.delenv("VLLM_GGUF_MMVQ_ZERO_OUTPUT")


def test_q8_1_weight_type_is_rejected():
    """Q8_1 activation records do not implement the GGUF weight format."""
    qtype = gguf.GGMLQuantizationType.Q8_1
    # Q2_0 ships the dequant and MoE vec kernels only; the other native
    # formats cover MMVQ, MMQ and dequant alike.
    vec_only = {gguf.GGMLQuantizationType.Q2_0}
    assert set(_NATIVE_WEIGHT_TYPES) == gguf_layer.MMVQ_QUANT_TYPES
    assert set(_NATIVE_WEIGHT_TYPES) == gguf_layer.MMQ_QUANT_TYPES
    assert set(_NATIVE_WEIGHT_TYPES) | vec_only == gguf_layer.DEQUANT_TYPES
    assert set(_NATIVE_WEIGHT_TYPES) | vec_only == gguf_layer.MOE_MMVQ_QUANT_TYPES
    assert qtype not in gguf_layer.MMVQ_QUANT_TYPES
    assert qtype not in gguf_layer.MMQ_QUANT_TYPES
    assert qtype not in gguf_layer.DEQUANT_TYPES
    with pytest.raises(NotImplementedError, match="Unsupported GGUF"):
        gguf_layer._fused_mul_mat_gguf(
            torch.ones((1, 32)), torch.zeros((3, 40), dtype=torch.uint8), qtype
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@torch.inference_mode()
def test_native_q8_1_weights_fail_explicitly():
    raw = torch.zeros((3, 40), device="cuda", dtype=torch.uint8)
    x = torch.ones((1, 32), device="cuda")
    quant_x = ops.ggml_quantize_row_q8_1(x)
    with pytest.raises(RuntimeError, match="Unsupported GGUF MMVQ"):
        ops.ggml_mul_mat_vec_q8(raw, quant_x, 9, 3, 32, x.dtype)
    with pytest.raises(RuntimeError, match="Unsupported GGUF MMQ"):
        ops.ggml_mul_mat_a8(raw, x, 9, 3)
    with pytest.raises(RuntimeError, match="Unsupported GGUF dequantization"):
        ops.ggml_dequantize(raw, 9, 3, 32, x.dtype)


def test_full_mmvq_shard_weight_accepts_contiguous_same_type_shards():
    qtype = int(gguf.GGMLQuantizationType.Q5_K)
    layer = _make_layer(
        {0: (0, 2, 4), 1: (2, 5, 4)},
        {0: qtype, 1: qtype},
    )

    assert _get_full_mmvq_shard_weight(layer, [qtype, qtype]) == (
        layer.qweight,
        qtype,
    )


def test_full_mmvq_shard_weight_rejects_mixed_types():
    q5 = int(gguf.GGMLQuantizationType.Q5_K)
    q4 = int(gguf.GGMLQuantizationType.Q4_K)
    layer = _make_layer(
        {0: (0, 2, 4), 1: (2, 5, 4)},
        {0: q5, 1: q4},
    )

    assert _get_full_mmvq_shard_weight(layer, [q5, q4]) is None


def test_full_mmvq_shard_weight_rejects_padded_or_gapped_shards():
    qtype = int(gguf.GGMLQuantizationType.Q5_K)
    padded = _make_layer(
        {0: (0, 2, 4), 1: (2, 5, 3)},
        {0: qtype, 1: qtype},
    )
    gapped = _make_layer(
        {0: (0, 2, 4), 1: (3, 5, 4)},
        {0: qtype, 1: qtype},
    )

    assert _get_full_mmvq_shard_weight(padded, [qtype, qtype]) is None
    assert _get_full_mmvq_shard_weight(gapped, [qtype, qtype]) is None


@pytest.mark.parametrize(
    "qtype",
    [
        gguf.GGMLQuantizationType.Q6_K,
        gguf.GGMLQuantizationType.Q5_K,
        gguf.GGMLQuantizationType.Q4_K,
        gguf.GGMLQuantizationType.IQ4_XS,
    ],
)
def test_compiled_full_shards_keep_one_runtime_dispatch(monkeypatch, qtype):
    """Large-batch tracing must not bake two shard calls into decode."""
    layer = _make_layer({0: (0, 2, 4), 1: (2, 5, 4)}, {0: qtype, 1: qtype})
    layer.qweight.copy_(torch.arange(20, dtype=torch.uint8).reshape(5, 4))
    method = GGUFLinearMethod(SimpleNamespace())
    method._cache_gguf_shard_metadata(layer)
    calls = []

    # CPU surrogates isolate dispatch and compiler behavior from GPU math.
    def matmul(weight, x, weight_type, rows):
        calls.append((x.shape[0], rows))
        return x.sum(dim=1, keepdim=True) + weight[:, 0].to(x)

    monkeypatch.setattr(gguf_layer.ops, "ggml_mul_mat_vec_a8", matmul)
    monkeypatch.setattr(gguf_layer.ops, "ggml_mul_mat_a8", matmul)
    bias = torch.arange(5, dtype=torch.float32)
    lib = torch.library.Library("vllm", "IMPL", "CPU")
    try:
        lib.impl("_fused_mul_mat_gguf", gguf_layer._fused_mul_mat_gguf)
        compiled = torch.compile(
            lambda x: method.apply(layer, x, bias),
            backend="eager",
            dynamic=True,
            fullgraph=True,
        )
        for batch in (32, 8, 5, 4, 1, 0):
            calls.clear()
            x = torch.ones((batch, 4))
            actual = compiled(x)
            expected = x.sum(dim=1, keepdim=True) + layer.qweight[:, 0].to(x) + bias
            torch.testing.assert_close(actual, expected)
            assert calls == ([(batch, 5)] if batch else [])
    finally:
        torch._dynamo.reset()
        lib._destroy()


@torch.inference_mode()
def test_q8_qkv_load_order_preserves_projection(default_vllm_config):
    """K arriving first must still produce logical Q, K, V for prefill and replay."""
    if not gguf_layer._gguf_gfx906_small_batch_mmvq_enabled():
        pytest.skip("Requires gfx906 MMVQ")
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.utils.torch_utils import set_default_torch_dtype

    cols = 2048
    qtype = gguf.GGMLQuantizationType.Q8_0
    with set_default_torch_dtype(torch.float16), torch.device("cuda"):
        layer = QKVParallelLinear(
            cols,
            128,
            16,
            4,
            bias=False,
            disable_tp=True,
            quant_config=gguf_layer.GGUFConfig(),
        )
    weights = _packed_moe_test_weights(qtype, 1, 3072, cols)[0]
    q, k, v = weights.split([2048, 512, 512])
    for name, shard in (("k", k), ("q", q), ("v", v)):
        layer.qweight_type.weight_loader(
            layer.qweight_type, torch.tensor(int(qtype)), name
        )
        layer.qweight.weight_loader(layer.qweight, shard, name)
    layer.quant_method.process_weights_after_loading(layer)
    assert torch.equal(layer.qweight, weights)

    def reference(x):
        return torch.cat(
            [gguf_layer.fused_mul_mat_gguf(x, w, int(qtype)) for w in (q, k, v)],
            dim=1,
        )

    compiled = torch.compile(layer, backend="eager", fullgraph=True, dynamic=True)
    for tokens in (128, 64, 9, 4, 1, 3):
        x = torch.randn((tokens, cols), device="cuda", dtype=torch.float16)
        torch.testing.assert_close(compiled(x)[0], reference(x), atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(x)[0]
    x.neg_()
    graph.replay()
    torch.testing.assert_close(out, reference(x), atol=0, rtol=0)


@torch.inference_mode()
def test_gdn_q8_projections_after_prefill(default_vllm_config):
    """Tracing prefill must allow a single grouped MMVQ at decode time."""
    if not gguf_layer._gguf_gfx906_small_batch_mmvq_enabled():
        pytest.skip("Requires gfx906 MMVQ")
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    cols = 320  # Nontrivial Q8_1 padding between tokens.
    qtype = gguf.GGMLQuantizationType.Q8_0
    sizes = [512, 512, 1024]
    with set_default_torch_dtype(torch.float16), torch.device("cuda"):
        config = dict(bias=False, disable_tp=True, quant_config=gguf_layer.GGUFConfig())
        qkv = MergedColumnParallelLinear(cols, sizes, **config)
        layers = [
            qkv,
            *(ColumnParallelLinear(cols, n, **config) for n in (8, 12, 1024)),
        ]
    for i, rows in enumerate(sizes):
        qkv.qweight_type.weight_loader(qkv.qweight_type, torch.tensor(int(qtype)), i)
        qkv.qweight.weight_loader(
            qkv.qweight, _packed_moe_test_weights(qtype, 1, rows, cols)[0], i
        )
    for i, layer in enumerate(layers[1:], 1):
        layer.qweight_type.weight_loader(layer.qweight_type, torch.tensor(int(qtype)))
        layer.qweight.weight_loader(
            layer.qweight,
            _packed_moe_test_weights(qtype, 4, layer.output_size, cols)[i],
        )
    for layer in layers:
        layer.quant_method.process_weights_after_loading(layer)

    project = torch.compile(
        lambda x: gguf_layer.try_gguf_gdn_projections(x, layers),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    native = torch.ops._C.ggml_mul_mat_vec_a8_q8_0_group
    weights = [layer.qweight for layer in layers]
    for tokens in (32, 5, 4, 3, 2, 1, 0):
        x = torch.randn(tokens, cols, device="cuda", dtype=torch.float16)
        expected = [layer(x)[0] for layer in layers]
        actual = project(x)
        assert actual is not None
        assert all(t.is_contiguous() for t in actual)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if 1 <= tokens <= 4:
            torch.testing.assert_close(native(weights, x), expected, atol=0, rtol=0)
        if tokens == 3:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = project(x)
            x.neg_()
            graph.replay()
            torch.testing.assert_close(
                captured, [layer(x)[0] for layer in layers], atol=0, rtol=0
            )

    x = torch.randn(3, cols, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="four Q8_0 weights"):
        native(weights[:3], x)
    with pytest.raises(RuntimeError, match="row count"):
        native([weights[0][1:], *weights[1:]], x)
    with pytest.raises(RuntimeError, match="input shape"):
        native(weights, x.repeat(2, 1))
    layers[1].gather_output = True
    assert gguf_layer.try_gguf_gdn_projections(x, layers) is None


@pytest.mark.parametrize("name", ["Q4_K", "Q5_K", "Q6_K"])
@torch.inference_mode()
def test_grouped_mmvq_shares_qkvz_activation(name):
    qtype = gguf.GGMLQuantizationType[name]
    layers = []
    for rows in (192, 64):
        layer = torch.nn.Module()
        layer.qweight = torch.from_numpy(_quantized_test_rows(qtype, rows, 1024)).cuda()
        layer.qweight_type = SimpleNamespace(weight_type=qtype)
        layers.append(layer)
    x = torch.rand((3, 1024), dtype=torch.float16, device="cuda")
    layers[1].bias = torch.nn.Parameter(torch.zeros(1))
    assert gguf_layer.try_grouped_gguf_linear_mmvq(x, layers) is None
    layers[1].bias = None
    output = gguf_layer.try_grouped_gguf_linear_mmvq(x, layers)
    assert output is not None
    for layer, result in zip(layers, output, strict=True):
        weight = layer.qweight
        expected = ops.ggml_mul_mat_vec_a8(weight, x, qtype, weight.shape[0])
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("grouped", [False, True])
def test_compiled_shared_activation_keeps_runtime_batch_selection(monkeypatch, grouped):
    """Prefill tracing must keep sharing available for mixed decode shards."""
    monkeypatch.setattr(gguf_layer, "ENABLE_GGUF_SHARED_ACTIVATION", True)
    types = [gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K]
    layer = _make_layer({0: (0, 2, 4), 1: (2, 5, 4)}, dict(enumerate(types)))
    layer.qweight.copy_(torch.arange(20, dtype=torch.uint8).reshape(5, 4))
    method = GGUFLinearMethod(SimpleNamespace())
    method._cache_gguf_shard_metadata(layer)
    weights = [layer.qweight[:2], layer.qweight[2:]]
    calls = []

    def matmul(weight, x, weight_type, rows):
        calls.append(("single", x.shape[0], rows))
        return x.sum(dim=1, keepdim=True) + weight[:, 0].to(x)

    def sharded(qweights, x, qtypes):
        calls.append(("shared", x.shape[0], sum(w.shape[0] for w in qweights)))
        return x.sum(dim=1, keepdim=True) + torch.cat(qweights)[:, 0].to(x)

    monkeypatch.setattr(gguf_layer.ops, "ggml_mul_mat_vec_a8", matmul)
    monkeypatch.setattr(gguf_layer.ops, "ggml_mul_mat_a8", matmul)
    monkeypatch.setattr(gguf_layer.ops, "ggml_mul_mat_vec_a8_sharded", sharded)
    if grouped:
        layers = []
        for w, t in zip(weights, types):
            sublayer = torch.nn.Module()
            sublayer.qweight = torch.nn.Parameter(w, requires_grad=False)
            sublayer.qweight_type = SimpleNamespace(weight_type=t)
            layers.append(sublayer)

        def apply(x):
            result = gguf_layer.try_grouped_gguf_linear_mmvq(x, layers)
            return torch.cat(result, dim=1)
    else:

        def apply(x):
            return method.apply(layer, x)

    lib = torch.library.Library("vllm", "IMPL", "CPU")
    try:
        lib.impl(
            "_fused_mul_mat_gguf_sharded_mmvq",
            gguf_layer._fused_mul_mat_gguf_sharded_mmvq,
        )
        compiled = torch.compile(apply, backend="eager", dynamic=True, fullgraph=True)
        for batch in (32, 8, 5, 4, 1, 0):
            calls.clear()
            x = torch.ones((batch, 4))
            actual = compiled(x)
            expected = x.sum(dim=1, keepdim=True) + layer.qweight[:, 0].to(x)
            torch.testing.assert_close(actual, expected)
            if 0 < batch <= 4:
                assert calls == [("shared", batch, 5)]
            else:
                assert calls == (
                    [("single", batch, 2), ("single", batch, 3)] if batch else []
                )
        monkeypatch.setattr(gguf_layer, "ENABLE_GGUF_Q8_0_FAST_MMVQ", True)
        calls.clear()
        compiled(torch.ones((1, 4)))
        assert calls == [("single", 1, 2), ("single", 1, 3)]
    finally:
        torch._dynamo.reset()
        lib._destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@torch.inference_mode()
def test_planar_merged_weights_have_no_original_layout_shard_views():
    """Every consumer must use the whole planar buffer after packing."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 planar routing")
    sample_dir = Path(snapshot_download("Isotr0py/test-gguf-sample"))
    method = GGUFLinearMethod(SimpleNamespace())
    keepalive: list[object] = []
    for qtype in (
        gguf.GGMLQuantizationType.Q4_K,
        gguf.GGMLQuantizationType.Q5_K,
        gguf.GGMLQuantizationType.Q6_K,
    ):
        sample = gguf.GGUFReader(sample_dir / f"Quant_{qtype.name}_1024.gguf")
        raw = torch.tensor(sample.tensors[0].data[:6].copy(), device="cuda")
        keepalive.append(raw)
        layer = torch.nn.Module()
        layer.qweight = torch.nn.Parameter(raw.clone(), requires_grad=False)
        layer.qweight.shard_id = [0, 1]
        layer.qweight.shard_offset_map = {
            0: (0, 3, raw.shape[1]),
            1: (3, 6, raw.shape[1]),
        }
        layer.qweight_type = SimpleNamespace(
            weight_type=0, shard_weight_type={0: int(qtype), 1: int(qtype)}
        )
        method._maybe_planar_pack_kquants(layer)
        method._cache_gguf_shards(layer)
        method._cache_gguf_shard_metadata(layer)
        keepalive.append(layer)
        shards = gguf_layer._collect_gguf_linear_shards(layer)
        assert shards is not None
        weights, types = shards
        assert weights == [layer.qweight]
        assert types == [int(qtype)]
        assert layer.qweight.shard_id == []
        assert not getattr(layer, "_gguf_shard_cache", None)
        for batch in (0, 1, 4, 5, 8, 32):
            x = torch.randn((batch, 1024), device="cuda", dtype=torch.float16)
            actual = method.apply(layer, x)
            expected = gguf_layer.fused_mul_mat_gguf(x, raw, int(qtype))
            torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@torch.inference_mode()
def test_planar_k45_matches_explicit_quantized_dot_product(monkeypatch):
    """Late scaling must preserve the dot product, including cancellation."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 planar routing")
    monkeypatch.setenv("VLLM_GGUF_K45_WIDE", "1")
    sample_dir = Path(snapshot_download("Isotr0py/test-gguf-sample"))
    keepalive: list[object] = []
    torch.manual_seed(27)
    for qtype in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q5_K):
        sample = gguf.GGUFReader(sample_dir / f"Quant_{qtype.name}_1024.gguf")
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        source = sample.tensors[0].data[:64]
        for cols in (768, 5120, 17408):
            width = cols // block * size
            repeats = (width + source.shape[1] - 1) // source.shape[1]
            data = np.tile(source, (1, repeats))[:, :width].copy()
            raw = torch.tensor(data, device="cuda")
            packed = torch.ops._C.ggml_planar_pack(raw, int(qtype), len(data), cols)
            keepalive.extend((raw, packed))
            weight = torch.from_numpy(gguf.dequantize(data, qtype)).double()
            x = torch.randn((4, cols), device="cuda", dtype=torch.float32)
            x[1].fill_(1)
            x[2].fill_(1)
            x[2, 1::2] = -1
            x[3].zero_()
            for batch in (1, 4):
                quant_x = ops.ggml_quantize_row_q8_1(x[:batch])
                blocks = quant_x.cpu().view(torch.uint8).reshape(batch, -1, 36)
                scale = blocks[..., :2].contiguous().view(torch.float16).double()
                values = blocks[..., 4:].contiguous().view(torch.int8).double()
                dequant_x = (scale * values).reshape(batch, -1)[:, :cols]
                expected = dequant_x @ weight.T
                for variant in ("0", "1"):
                    monkeypatch.setenv("VLLM_GGUF_K45_INT_ACC", variant)
                    actual = (
                        ops.ggml_mul_mat_vec_q8(
                            packed, quant_x, int(qtype), len(data), cols, torch.float32
                        )
                        .cpu()
                        .double()
                    )
                    torch.testing.assert_close(actual, expected, atol=0.001, rtol=2e-5)
                    if batch == 4:
                        assert torch.count_nonzero(actual[3]).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("qtype", [12, 13])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_planar_k45_overwrites_poisoned_output_on_graph_replay(
    monkeypatch, qtype, dtype
):
    """Every output must be written even when a prior replay left NaNs."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 planar routing")
    monkeypatch.setenv("VLLM_GGUF_K45_WIDE", "1")
    quant_type = gguf.GGMLQuantizationType(qtype)
    sample_dir = Path(snapshot_download("Isotr0py/test-gguf-sample"))
    sample = gguf.GGUFReader(sample_dir / f"Quant_{quant_type.name}_1024.gguf")
    block, size = gguf.GGML_QUANT_SIZES[quant_type]
    keepalive: list[object] = []
    for rows, cols in ((1, 256), (3, 768), (65, 17408)):
        width = cols // block * size
        source = sample.tensors[0].data[:rows]
        repeats = (width + source.shape[1] - 1) // source.shape[1]
        raw = torch.tensor(
            np.tile(source, (1, repeats))[:, :width].copy(), device="cuda"
        )
        packed = torch.ops._C.ggml_planar_pack(raw, qtype, rows, cols)
        keepalive.extend((raw, packed))
        for batch in (0, 1, 2, 3, 4):
            x = torch.randn((batch, cols), device="cuda", dtype=dtype)
            quant_x = ops.ggml_quantize_row_q8_1(x) if batch else raw[:0]
            if not batch:
                assert ops.ggml_mul_mat_vec_q8(
                    packed, quant_x, qtype, rows, cols, dtype
                ).shape == (0, rows)
                continue
            monkeypatch.setenv("VLLM_GGUF_MMVQ_ZERO_OUTPUT", "1")
            expected = ops.ggml_mul_mat_vec_q8(
                packed, quant_x, qtype, rows, cols, dtype
            )
            monkeypatch.setenv("VLLM_GGUF_MMVQ_ZERO_OUTPUT", "0")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = ops.ggml_mul_mat_vec_q8(
                    packed, quant_x, qtype, rows, cols, dtype
                )
                observed = output.clone()
                output.fill_(float("nan"))
            for zero_input in (False, True):
                if zero_input:
                    quant_x.copy_(ops.ggml_quantize_row_q8_1(torch.zeros_like(x)))
                for _ in range(2):
                    graph.replay()
                    assert torch.isfinite(observed).all()
                    torch.testing.assert_close(
                        observed,
                        torch.zeros_like(expected) if zero_input else expected,
                        atol=0,
                        rtol=0,
                    )


@pytest.mark.parametrize("qtype", _NATIVE_WEIGHT_TYPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_mmvq_all_formats_overwrite_output(monkeypatch, qtype, dtype):
    """Packed decode must overwrite poisoned outputs, including graph pool reuse."""
    torch.manual_seed(7319 + int(qtype))
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(7319 + int(qtype))
    shapes = [(1, 256), (3, 768), (129, 2560), (2049, 2560)]
    if block == 32:
        shapes.extend(((3, 32), (5, 320)))
    for rows, cols in shapes:
        data = rng.integers(0, 256, (rows, cols // block, size), dtype=np.uint8)
        scales = rng.uniform(0.001, 0.01, (*data.shape[:-1], 2)).astype(np.float16)
        data[..., :4] = scales.view(np.uint8)
        data[..., -4:] = scales.view(np.uint8)
        if qtype == gguf.GGMLQuantizationType.IQ1_M:
            # IQ1_M distributes its FP16 scale over the four high nibbles.
            words = data[..., -8:].copy().view(np.uint16)
            bits = np.float16(0.003).view(np.uint16)
            for index in range(4):
                words[..., index] = (words[..., index] & 0x0FFF) | (
                    ((bits >> (4 * index)) & 0xF) << 12
                )
            data[..., -8:] = words.view(np.uint8)
        weight = torch.tensor(data.reshape(rows, -1), device="cuda")
        # Pointer-based planar registrations in other tests retain their owners.
        _TEST_WEIGHT_STORAGE.append(weight)
        for batch in (1, 3, 5):
            x = torch.randn(batch, cols, device="cuda", dtype=dtype) * 0.1
            quant_x = ops.ggml_quantize_row_q8_1(x)
            monkeypatch.setenv("VLLM_GGUF_MMVQ_ZERO_OUTPUT", "1")
            expected = ops.ggml_mul_mat_vec_q8(
                weight, quant_x, int(qtype), rows, cols, dtype
            )
            assert torch.isfinite(expected).all()
            monkeypatch.setenv("VLLM_GGUF_MMVQ_ZERO_OUTPUT", "0")
            poisoned = torch.full_like(expected, float("nan"))
            ops.ggml_mul_mat_vec_q8_out(
                weight, quant_x, poisoned, int(qtype), rows, cols
            )
            torch.testing.assert_close(poisoned, expected, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = ops.ggml_mul_mat_vec_q8(
                    weight, quant_x, int(qtype), rows, cols, dtype
                )
                observed = output.clone()
                output.fill_(float("nan"))
            for zero_input in (False, True):
                if zero_input:
                    quant_x.copy_(ops.ggml_quantize_row_q8_1(torch.zeros_like(x)))
                for _ in range(2):
                    graph.replay()
                    torch.testing.assert_close(
                        observed,
                        torch.zeros_like(expected) if zero_input else expected,
                        atol=0,
                        rtol=0,
                    )

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_q8_m1_preserves_math_graph_and_multivec_fallback(monkeypatch, dtype):
    """M=1 specialization must preserve raw layout math and other batches."""
    if "gfx906" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("gfx906 Q8 row-tile dispatch")
    qtype = gguf.GGMLQuantizationType.Q8_0
    torch.manual_seed(2814)
    monkeypatch.setenv("VLLM_GGUF_MMVQ_SCHEDULE", "0")
    for cols in (768, 5120, 17408):
        for rows in (5, 2049):
            data = _quantized_test_rows(qtype, rows, cols)
            data = np.tile(data, ((rows + len(data) - 1) // len(data), 1))[:rows]
            weight = torch.tensor(data, device="cuda")
            _TEST_WEIGHT_STORAGE.append(weight)
            x = torch.randn((8, cols), device="cuda", dtype=dtype) * 0.1
            for batch in (1, 2, 4, 8):
                monkeypatch.setenv("VLLM_GGUF_Q8_0_M1_SPECIALIZE", "0")
                expected = ops.ggml_mul_mat_vec_a8(weight, x[:batch], qtype, rows)
                monkeypatch.setenv("VLLM_GGUF_Q8_0_M1_SPECIALIZE", "1")
                actual = ops.ggml_mul_mat_vec_a8(weight, x[:batch], qtype, rows)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            q = ops.ggml_quantize_row_q8_1(x[:1])
            expected = ops.ggml_mul_mat_vec_a8(weight, x[:1], qtype, rows)
            observed = torch.empty_like(expected)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                observed.fill_(float("nan"))
                ops.ggml_mul_mat_vec_q8_out(weight, q, observed, qtype, rows, cols)
            graph.replay()
            torch.testing.assert_close(observed, expected, atol=0, rtol=0)
            x.zero_()
            q.copy_(ops.ggml_quantize_row_q8_1(x[:1]))
            graph.replay()
            torch.testing.assert_close(
                observed, torch.zeros_like(observed), atol=0, rtol=0
            )
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        ops.ggml_mul_mat_vec_a8(weight, x[:1], qtype, rows)
        torch.cuda.synchronize()
    names = [
        e.name
        for e in profile.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert any("q8_0_q8_1_row_tile<" in n and ", true>" in n for n in names), names


@pytest.mark.parametrize("tokens", [5, 6, 7, 8, 9, 12, 15, 24, 36, 48])
@torch.inference_mode()
def test_q8_verify_tiles_preserve_padded_stride(tokens):
    """Tiled verification launches must start at the padded activation boundary."""
    if not gguf_layer._gguf_gfx906_small_batch_mmvq_enabled():
        pytest.skip("Requires gfx906 MMVQ")
    torch.manual_seed(17)
    rows, cols = 4097, 1568
    qtype = gguf.GGMLQuantizationType.Q8_0
    weight = _packed_moe_test_weights(qtype, 1, rows, cols)[0]
    x = torch.randn(49, cols, device="cuda", dtype=torch.float16)
    q = ops.ggml_quantize_row_q8_1(x)
    result = x.new_empty(tokens, rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.ggml_mul_mat_vec_q8_out(weight, q[:tokens], result, qtype, rows, cols)
    for _ in range(2):
        q.copy_(ops.ggml_quantize_row_q8_1(x.normal_()))
        graph.replay()
        # 49 rows use the untiled kernel.
        expected = ops.ggml_mul_mat_vec_q8(weight, q, qtype, rows, cols, x.dtype)[
            :tokens
        ]
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "qtype",
    [
        gguf.GGMLQuantizationType.Q4_K,
        gguf.GGMLQuantizationType.Q5_K,
        gguf.GGMLQuantizationType.Q6_K,
    ],
)
@pytest.mark.parametrize("tokens", [5, 6, 7, 8])
@torch.inference_mode()
def test_kquant_verify_tiles_preserve_padded_stride(qtype, tokens):
    """Wide K-quant verification tiles must match untiled MMVQ with padded Q8_1."""
    if not gguf_layer._gguf_gfx906_small_batch_mmvq_enabled():
        pytest.skip("Requires gfx906 MMVQ")
    torch.manual_seed(23)
    rows, cols = 4097, 1280
    weight = _packed_moe_test_weights(qtype, 1, rows, cols)[0]
    x = torch.randn(9, cols, device="cuda", dtype=torch.float16)
    q = ops.ggml_quantize_row_q8_1(x)
    result = x.new_empty(tokens, rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.ggml_mul_mat_vec_q8_out(weight, q[:tokens], result, qtype, rows, cols)
    for _ in range(2):
        q.copy_(ops.ggml_quantize_row_q8_1(x.normal_()))
        graph.replay()
        expected = ops.ggml_mul_mat_vec_q8(weight, q, qtype, rows, cols, x.dtype)[
            :tokens
        ]
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def _q2_0_test_rows(rows, cols, seed):
    rng = np.random.default_rng(seed)
    return gguf.quantize(
        rng.standard_normal((rows, cols)).astype(np.float32),
        gguf.GGMLQuantizationType.Q2_0,
    )


def _q8_1_dequantized_rows(quant_x, cols):
    batch = quant_x.shape[0]
    blocks = quant_x.cpu().view(torch.uint8).reshape(batch, -1, 36)
    ds = blocks[..., :4].contiguous().view(torch.float16).double()
    qs = blocks[..., 4:].contiguous().view(torch.int8).double()
    return (ds[..., :1] * qs).reshape(batch, -1)[:, :cols]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("cols", [640, 2560])
@pytest.mark.parametrize("rows", [3, 129])
@torch.inference_mode()
def test_q2_0_dequant_matches_cpu_reference(rows, cols):
    """The Q2_0 dequant kernel must reproduce d*(code-1) exactly."""
    data = _q2_0_test_rows(rows, cols, 2710)
    raw = torch.tensor(data, device="cuda")
    _TEST_WEIGHT_STORAGE.append(raw)
    dequant = ops.ggml_dequantize(
        raw, int(gguf.GGMLQuantizationType.Q2_0), rows, cols, torch.float32
    ).cpu()
    torch.testing.assert_close(
        dequant.double(),
        _dequantized_reference(data, gguf.GGMLQuantizationType.Q2_0),
        atol=0.001,
        rtol=0.001,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.parametrize("cols", [640, 2560])
@pytest.mark.parametrize("num_tokens", [1, 7])
@torch.inference_mode()
def test_q2_0_moe_vec_paths_match_cpu_reference(num_tokens, cols):
    """a8/q8 vec and the fused weighted sum must match decoded-weight math."""
    qtype = gguf.GGMLQuantizationType.Q2_0
    rows, experts, top_k = 129, 512, 10
    data = np.tile(_q2_0_test_rows(rows, cols, 73)[None], (experts, 1, 1))
    _, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    scales = data.reshape(experts, rows, -1, block_bytes)[..., :2].view(np.float16)
    scales *= np.linspace(0.5, 1.5, experts).reshape(experts, 1, 1, 1)
    weight = torch.tensor(data, device="cuda")
    _TEST_WEIGHT_STORAGE.append(weight)
    decoded = torch.from_numpy(gguf.dequantize(data, qtype)).double()

    torch.manual_seed(73)
    x = torch.randn(num_tokens, cols, dtype=torch.float16, device="cuda") * 0.2
    quant_x = ops.ggml_quantize_row_q8_1(x)
    ids = torch.tensor(
        [0, 1, 127, 254, 255, 256, 257, 383, 510, 511], device="cuda", dtype=torch.int32
    ).repeat(num_tokens, 1)
    weights = torch.rand(num_tokens, top_k, dtype=torch.float32, device="cuda")

    dq_x = _q8_1_dequantized_rows(quant_x, cols)
    gathered = decoded[ids.cpu().long()]  # (t, k, rows, cols)
    per_expert = torch.einsum("tc,tkrc->tkr", dq_x, gathered)
    expected_pure = per_expert.reshape(num_tokens * top_k, rows)

    actual_a8 = ops.ggml_moe_a8_vec(x, weight, ids, top_k, int(qtype), rows, num_tokens)
    torch.testing.assert_close(
        actual_a8.cpu().double(), expected_pure, atol=0.02, rtol=0.01
    )

    actual_q8 = ops.ggml_moe_q8_vec(
        quant_x, weight, ids, top_k, int(qtype), rows, num_tokens, cols, torch.float16
    )
    torch.testing.assert_close(
        actual_q8.cpu().double(), expected_pure, atol=0.02, rtol=0.01
    )

    # The weighted sum consumes per-expert activations with tokens*top_k rows
    # (the silu-quantized W1 output in the fused decode path).
    act = (
        torch.randn(num_tokens * top_k, cols, dtype=torch.float16, device="cuda") * 0.2
    )
    quant_act = ops.ggml_quantize_row_q8_1(act)
    dq_act = _q8_1_dequantized_rows(quant_act, cols).reshape(num_tokens, top_k, cols)
    per_expert_act = torch.einsum("tkc,tkrc->tkr", dq_act, gathered)
    expected_weighted = torch.einsum(
        "tk,tkr->tr", weights.cpu().double(), per_expert_act
    )

    actual_ws = ops.ggml_moe_q8_vec_weighted_sum(
        quant_act,
        weight,
        ids,
        weights,
        top_k,
        int(qtype),
        rows,
        num_tokens,
        cols,
        torch.float16,
    )
    # top_k fp16 partial sums accumulate slightly past the plain dot tolerance
    torch.testing.assert_close(
        actual_ws.cpu().double(), expected_weighted, atol=0.03, rtol=0.01
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.timeout(180)
@torch.inference_mode()
def test_q2_0_moe_vec_production_shape_matches_reference():
    """The model's exact ffn_down_exps shape [512, 2560, 640] end to end."""
    qtype = gguf.GGMLQuantizationType.Q2_0
    experts, rows, cols, num_tokens, top_k = 512, 2560, 640, 4, 10
    data = np.tile(_q2_0_test_rows(rows, cols, 2026)[None], (experts, 1, 1))
    weight = torch.tensor(data, device="cuda")
    _TEST_WEIGHT_STORAGE.append(weight)
    decoded = torch.from_numpy(gguf.dequantize(data, qtype)).double()

    torch.manual_seed(2026)
    x = torch.randn(num_tokens, cols, dtype=torch.float16, device="cuda") * 0.2
    quant_x = ops.ggml_quantize_row_q8_1(x)
    ids = torch.randint(
        0, experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    weights = torch.rand(num_tokens, top_k, dtype=torch.float32, device="cuda")

    dq_x = _q8_1_dequantized_rows(quant_x, cols)
    gathered = decoded[ids.cpu().long()]  # (t, k, rows, cols)
    per_expert = torch.einsum("tc,tkrc->tkr", dq_x, gathered)
    expected_pure = per_expert.reshape(num_tokens * top_k, rows)

    actual_q8 = ops.ggml_moe_q8_vec(
        quant_x, weight, ids, top_k, int(qtype), rows, num_tokens, cols, torch.float16
    )
    torch.testing.assert_close(
        actual_q8.cpu().double(), expected_pure, atol=0.02, rtol=0.01
    )

    act = (
        torch.randn(num_tokens * top_k, cols, dtype=torch.float16, device="cuda") * 0.2
    )
    quant_act = ops.ggml_quantize_row_q8_1(act)
    dq_act = _q8_1_dequantized_rows(quant_act, cols).reshape(num_tokens, top_k, cols)
    per_expert_act = torch.einsum("tkc,tkrc->tkr", dq_act, gathered)
    expected_weighted = torch.einsum(
        "tk,tkr->tr", weights.cpu().double(), per_expert_act
    )

    actual_ws = ops.ggml_moe_q8_vec_weighted_sum(
        quant_act,
        weight,
        ids,
        weights,
        top_k,
        int(qtype),
        rows,
        num_tokens,
        cols,
        torch.float16,
    )
    # top_k fp16 partial sums accumulate slightly past the plain dot tolerance
    torch.testing.assert_close(
        actual_ws.cpu().double(), expected_weighted, atol=0.03, rtol=0.01
    )
