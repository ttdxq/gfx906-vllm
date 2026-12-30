# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.gguf import (
    WeightType,
    _fused_mul_mat_gguf,
)
from vllm.models.qwen4_exp.amd.low_latency_gemm import (
    Qwen4ExpHCGemvMethod,
    _hc_gemv,
    enable_qwen4_exp_low_latency_gemm,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx906

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="gfx906 Triton path requires ROCm"
)


@pytest.mark.parametrize("rows,cols", [(1, 2560), (5, 10240)])
@torch.inference_mode()
def test_eager_hc_gemv_preserves_compiled_dispatch(
    default_vllm_config, dist_init, rows, cols
):
    torch.manual_seed(7319)
    layer = ReplicatedLinear(
        cols, rows, bias=False, params_dtype=torch.float16, disable_tp=True
    ).cuda()
    layer.weight.normal_(std=0.01)
    method = Qwen4ExpHCGemvMethod()

    def run(x):
        return method.apply(layer, x)

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(run, backend=backend, dynamic=True, fullgraph=True)
    for tokens in (1, 4, 16):
        x = torch.randn(tokens, cols + 11, device="cuda", dtype=torch.float16)
        x = x[:, :cols]
        expected = torch.ops.vllm.qwen4_exp_gemv_gfx906(x, layer.weight)
        torch.testing.assert_close(run(x), expected, atol=0, rtol=0)
        torch.testing.assert_close(compiled(x), expected, atol=0, rtol=0)
    assert graphs
    assert all(
        any("qwen4_exp_gemv_gfx906" in str(n.target) for n in g.graph.nodes)
        for g in graphs
    )


@pytest.mark.parametrize(
    "hidden,rank,branches",
    [
        (2560, 320, 4),
        (2048, 256, 4),
        (1032, 136, 2),
        (1024, 64, 1),
        (1024, 192, 3),
        (2048, 512, 4),
        (4096, 256, 4),
    ],
)
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("per_branch_norm", [False, True])
@pytest.mark.parametrize("input_scale", [1.0, 4.0])
@torch.inference_mode()
def test_native_hc_decode_mix_preserves_real_layer(
    default_vllm_config,
    dist_init,
    monkeypatch,
    hidden,
    rank,
    branches,
    tokens,
    pending,
    per_branch_norm,
    input_scale,
):
    from vllm.models.qwen4_exp.amd.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    monkeypatch.setenv("VLLM_QWEN4EXP_GGUF_HC_UP_QUANT", "0")
    torch.manual_seed(7319)
    with torch.device("cuda"):
        layer = GatedResidual(
            HyperConnectionConfig(
                hidden_size=hidden,
                hc_lowrank=rank,
                hc_count=branches,
                params_dtype=torch.float16,
                hc_per_branch_norm=per_branch_norm,
            )
        )
    for param in layer.parameters():
        param.normal_(std=0.01)
    enable_qwen4_exp_low_latency_gemm(layer, torch.float16)
    width = hidden * branches
    rows = rank + branches + layer.pad_size
    residual = torch.randn(tokens, width, dtype=torch.float16, device="cuda")
    block = torch.randn(tokens, hidden, dtype=torch.float16, device="cuda")
    residual.mul_(input_scale)
    block.mul_(input_scale)
    # Real layers pass a column view into the padded down/injection projection.
    projection = torch.randn(tokens, rows, dtype=torch.float16, device="cuda")
    injection = projection[:, rank : rank + branches]

    def run():
        return (
            layer.combine_and_mix(residual, block, injection)
            if pending
            else layer.mix(residual)
        )

    monkeypatch.setenv("VLLM_QWEN4EXP_NATIVE_HC_MIX", "0")
    expected = run()
    validated = branches == 4 and hidden % 256 == 0 and rank % 64 == 0
    monkeypatch.setenv("VLLM_QWEN4EXP_NATIVE_HC_MIX", "auto" if validated else "1")
    activities = [torch.profiler.ProfilerActivity.CPU]
    # Trace the device stages once. Repeated HIP profiler sessions can drop
    # device events, so use the operator dispatch for the full shape matrix.
    trace_stages = (
        (hidden, rank, tokens) == (2048, 256, 8)
        and pending
        and per_branch_norm
        and input_scale == 1.0
    )
    if trace_stages:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profile:
        actual = run()
        torch.cuda.current_stream().synchronize()
    assert actual[2].stride() == expected[2].stride() == (rows, 1)
    if (hidden, rank, branches) == (2048, 256, 4):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
    if on_gfx906():
        keys = {e.key for e in profile.key_averages()}
        native = tokens <= 5 or width <= 8192 or rank == 512 or not validated
        assert ("_rocm_C::qwen4exp_hc_mix" in keys) == native
        if trace_stages and any(
            e.device_type == torch.autograd.DeviceType.CUDA for e in profile.events()
        ):
            for stage in ("norm", "down", "up"):
                assert any(f"qwen4exp_hc_{stage}_" in key for key in keys), keys


@pytest.mark.parametrize(
    "tokens,rank,case",
    [
        (3, 256, "final"),
        (9, 256, "batch"),
        (2, 135, "tail"),
        (3, 256, "strided"),
        (3, 256, "offset"),
        (3, 256, "no_gemv"),
        (3, 256, "gguf"),
    ],
)
@torch.inference_mode()
def test_hc_decode_projection_boundaries(dist_init, monkeypatch, tokens, rank, case):
    import gguf

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.gguf import GGUFConfig
    from vllm.models.qwen4_exp.amd.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    torch.manual_seed(7319)
    quant = case == "gguf"
    if case == "no_gemv":
        monkeypatch.setenv("VLLM_QWEN4EXP_SMALL_M_GEMV", "0")
    monkeypatch.setenv("VLLM_QWEN4EXP_GGUF_HC_UP_QUANT", str(int(quant)))
    config = VllmConfig(quant_config=GGUFConfig() if quant else None)
    with set_current_vllm_config(config), torch.device("cuda"):
        layer = GatedResidual(
            HyperConnectionConfig(
                hidden_size=2048, hc_lowrank=rank, params_dtype=torch.float16
            ),
            use_combine=case != "final",
        )
        enable_qwen4_exp_low_latency_gemm(layer, torch.float16)
        residual = torch.randn(tokens, 8192 + (case == "strided"), dtype=torch.float16)
        if case == "offset":
            residual = torch.randn(tokens * 8192 + 1, dtype=torch.float16)[1:]
            residual = residual.view(tokens, 8192)
        block = torch.randn(tokens, 2048, dtype=torch.float16)
        injection = torch.randn(tokens, 8, dtype=torch.float16)[:, 1:5]
    for name, param in layer.named_parameters():
        if not name.endswith((".qweight", ".qweight_type")):
            param.normal_(std=0.01)
    if quant:
        up = layer.input_mix_weight_up
        weights = torch.randn(8192, rank) * 0.01
        packed = gguf.quantize(weights.numpy(), WeightType.Q8_0)
        up.weight_loader(up.qweight_type, torch.tensor(WeightType.Q8_0))
        up.weight_loader(up.qweight, torch.from_numpy(packed))
        up.quant_method.process_weights_after_loading(up)
    args = (residual[:, :8192], block, injection)
    monkeypatch.setenv("VLLM_QWEN4EXP_NATIVE_HC_MIX", "0")
    expected = layer.combine_and_mix(*args)
    monkeypatch.setenv("VLLM_QWEN4EXP_NATIVE_HC_MIX", "1")
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        actual = layer.combine_and_mix(*args)
    native = on_gfx906() and case == "final"
    keys = {e.key for e in profile.key_averages()}
    assert ("_rocm_C::qwen4exp_hc_mix" in keys) == native
    if quant:
        assert any("ggml_mul_mat" in key for key in keys)
    if case == "final":
        assert actual[2] is None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not on_gfx906(), reason="Requires gfx906 GGUF prefill")
@pytest.mark.parametrize("tokens", [256, 16128])
@torch.inference_mode()
def test_hc_prefill_reuses_mtp_buffer_only_during_target(default_vllm_config, tokens):
    from types import SimpleNamespace

    from vllm.forward_context import get_forward_context, set_forward_context
    from vllm.models.qwen4_exp.amd.hyperconnection import _hc_decode_mix
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM, Qwen4ExpModel

    torch.manual_seed(71)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16) * 0.01

    residual = rand(tokens, 8192)
    args = (
        residual,
        rand(tokens, 2048),
        rand(tokens, 4),
        rand(8192),
        rand(272, 8192),
        rand(8192, 256),
        1e-6,
        4,
        False,
    )
    expected = _hc_decode_mix(*args)
    workspace = torch.full_like(residual, torch.nan)

    class Backbone:
        mono_forward = Qwen4ExpModel.mono_forward
        mono = None
        _mtp_hidden_buffer = workspace

        def __call__(self, *inputs):
            state, mixed, logits = _hc_decode_mix(*args)
            assert workspace.isfinite().all()
            torch.testing.assert_close(logits, expected[2], atol=0, rtol=0)
            return mixed, state

    model = SimpleNamespace(
        model=Backbone(),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        model_config=SimpleNamespace(original_max_model_len=-1),
        vllm_config=default_vllm_config,
    )
    with set_forward_context(None, default_vllm_config):
        output = Qwen4ExpForCausalLM.forward(model, None, torch.arange(tokens))
        assert "qwen4_hc_gate" not in get_forward_context().additional_kwargs
        torch.testing.assert_close(output, expected[1], atol=0, rtol=0)
        torch.testing.assert_close(workspace, expected[0], atol=0, rtol=0)
        _hc_decode_mix(*args)
        torch.testing.assert_close(workspace, expected[0], atol=0, rtol=0)


@pytest.mark.parametrize("preserve_compiled_graph", [False, True])
@torch.inference_mode()
def test_hc_compiled_decode_dispatches_on_runtime_rows(
    dist_init, monkeypatch, preserve_compiled_graph
):
    from vllm.models.qwen4_exp.amd.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    torch.manual_seed(71)
    monkeypatch.delenv("VLLM_QWEN4EXP_NATIVE_HC_MIX", raising=False)
    config = HyperConnectionConfig(
        hidden_size=2048, hc_lowrank=256, params_dtype=torch.float16
    )
    with torch.device("cuda"):
        layer = GatedResidual(config, preserve_compiled_graph=preserve_compiled_graph)
    for param in layer.parameters():
        param.normal_(std=0.01)

    def run(x):
        state, block, logits = layer.mix(x)
        return layer.combine_and_mix(state, block, logits)

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(run, backend=backend, dynamic=True, fullgraph=True)
    for tokens in (3, 5, 8, 9, 2):
        x = torch.randn(tokens, 8192, device="cuda", dtype=torch.float16)
        expected = run(x)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile:
            actual = compiled(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)
        calls = sum(
            e.count
            for e in profile.key_averages()
            if e.key == "_rocm_C::qwen4exp_hc_mix"
        )
        native = on_gfx906() and tokens <= 8 and not preserve_compiled_graph
        assert calls == (2 if native else 0)
    assert len(graphs) == 1
    if preserve_compiled_graph:
        assert "qwen4_exp_hc_decode_mix" not in graphs[0].code
        assert "qwen4_exp_hc_gate_mix" in graphs[0].code


@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("rows,k", [(320, 10240), (336, 10240), (19, 8193), (7, 16384)])
@torch.inference_mode()
def test_hc_gemv_long_k_and_strided_rows(tokens: int, rows: int, k: int):
    """Cover HC shapes, padded K, output tails and noncontiguous row strides."""
    torch.manual_seed(7319)
    x = torch.randn(tokens, k + 11, device="cuda", dtype=torch.float16)[:, :k]
    weight = torch.randn(rows, k + 7, device="cuda", dtype=torch.float16)[:, :k]
    actual = _hc_gemv(x, weight)
    expected = torch.nn.functional.linear(x.float(), weight.float()).half()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("tokens", [1, 16, 17])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_hc_linear_hook_preserves_projection(
    default_vllm_config, dist_init, tokens, bias
):
    """The model hook must preserve the public linear forward, including fallback."""
    torch.manual_seed(7319)
    model = nn.Module()
    with torch.device("cuda"):
        model.input_mix_weight_down = ReplicatedLinear(
            10240, 336, bias=bias, params_dtype=torch.float16
        )
    layer = model.input_mix_weight_down
    layer.weight.normal_(std=0.01)
    if layer.bias is not None:
        layer.bias.normal_(std=0.01)
    x = torch.randn(tokens, 10240, device="cuda", dtype=torch.float16)
    expected, _ = layer(x)
    enable_qwen4_exp_low_latency_gemm(model, torch.float16)
    actual, _ = layer(x)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-3)
    if on_gfx906():
        from vllm.models.qwen4_exp.amd.low_latency_gemm import Qwen4ExpHCGemvMethod

        assert isinstance(layer.quant_method, Qwen4ExpHCGemvMethod)


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("rows,cols", [(2560, 3072), (2048, 4096), (1536, 768)])
@torch.inference_mode()
def test_gguf_f16_gdn_out_proj_gemv_matches_mm(tokens: int, rows: int, cols: int):
    """The long-K GEMV covers the GDN out projection for verify-sized batches."""
    torch.manual_seed(7319)
    x = torch.randn(tokens, cols, device="cuda", dtype=torch.float16)
    weight = torch.randn(rows, cols, device="cuda", dtype=torch.float16) * 0.01
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        actual = _fused_mul_mat_gguf(x, weight, WeightType.F16)
    expected = x @ weight.T
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
    if on_gfx906() and tokens <= 8:
        reference = torch.ops.vllm.qwen4_exp_gemv_gfx906(x, weight)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    used_gemv = any("qwen4_exp_gemv_gfx906" in e.key for e in profile.key_averages())
    assert not used_gemv


@pytest.mark.skipif(not on_gfx906(), reason="Requires gfx906 GGUF prefill")
@torch.inference_mode()
def test_gguf_tp_gdn_prefill_preserves_dense_projection():
    torch.manual_seed(7319)
    x = torch.randn(4032, 2048, device="cuda", dtype=torch.float16)
    weight = torch.randn(2048, 2048, device="cuda", dtype=x.dtype) * 0.01
    actual = _fused_mul_mat_gguf(x, weight, WeightType.F16)
    torch.testing.assert_close(actual, x @ weight.T, atol=0, rtol=0)


@pytest.mark.skipif(not on_gfx906(), reason="Requires gfx906 wave64 dot2")
@torch.inference_mode()
def test_planar_gdn_q8_preserves_fp16_projection(default_vllm_config):
    from types import SimpleNamespace

    from vllm.model_executor.model_loader.gguf_adapters import Qwen4ExpGGUFAdapter

    text = SimpleNamespace(
        hidden_size=2048,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    config = SimpleNamespace(
        hf_config=SimpleNamespace(get_text_config=lambda: text),
        dtype=torch.float16,
        enable_sleep_mode=False,
        original_max_model_len=-1,
    )
    torch.manual_seed(7319)
    blocks = torch.randint(0, 256, (2048, 128, 34), dtype=torch.uint8)
    blocks[..., :2].view(torch.float16).uniform_(-0.0002, 0.0002)
    name = "model.layers.0.linear_attn.out_proj.qweight"
    weights = [
        (name + "_type", torch.tensor(WeightType.Q8_0)),
        (name, blocks.view(2048, -1)),
    ]
    adapter = Qwen4ExpGGUFAdapter()
    restored = dict(adapter.transform_weights(iter(weights), config))
    assert int(restored[name + "_type"]) == WeightType.F16
    packed = restored[name].cuda()
    assert packed.dtype == torch.int8 and packed.nbytes == blocks.nbytes
    config.enable_sleep_mode = True
    dense = dict(adapter.transform_weights(iter(weights), config))[name].cuda()
    assert dense.dtype == torch.float16
    assert torch.equal(torch.ops._rocm_C.gfx906_gdn_q8_unpack(packed), dense)

    def project(x, weight):
        return _fused_mul_mat_gguf(x, weight, WeightType.F16)

    compiled = torch.compile(project, backend="eager", fullgraph=True, dynamic=True)
    for tokens in (0, 1, 2, 3, 4, 5, 8, 9, 12, 24, 32, 36, 37, 8192):
        x = torch.randn(tokens, 4096, device="cuda", dtype=torch.float16)
        expected = project(x, dense)
        assert torch.equal(project(x, packed), expected)
        if tokens in (3, 12, 36, 37):
            assert torch.equal(compiled(x, packed), expected)
    x = torch.randn(3, 4104, device="cuda", dtype=torch.float16)[:, 1:4097]
    assert torch.equal(project(x, packed), project(x, dense))


@pytest.mark.skipif(not on_gfx906(), reason="Requires gfx906 wave64 dot2")
@pytest.mark.parametrize("tokens", [2, 3, 4])
@torch.inference_mode()
def test_gdn_gemv_matches_fp32_reduction_order(tokens):
    from vllm.model_executor.layers.utils import _small_m_gemv

    torch.manual_seed(7319)
    x = torch.randn(tokens, 4096, device="cuda", dtype=torch.float16)
    weight = torch.randn(2048, 4096, device="cuda", dtype=torch.float16)
    expected = _small_m_gemv(x, weight)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        actual = _fused_mul_mat_gguf(x, weight, WeightType.F16)
    assert any(e.key == "_rocm_C::gfx906_gemv" for e in profile.key_averages())
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [1, 4, 5, 8, 9])
@pytest.mark.parametrize("rows,cols", [(2560, 3072), (2048, 4096)])
@torch.inference_mode()
def test_gguf_f16_gdn_out_proj_preserves_compiled_boundary(
    tokens: int, rows: int, cols: int
):
    torch.manual_seed(7324)
    x = torch.randn(tokens, cols, device="cuda", dtype=torch.float16)
    weight = torch.randn(rows, cols, device="cuda", dtype=torch.float16) * 0.01
    graphs = []

    def run(x, weight):
        return _fused_mul_mat_gguf(x, weight, WeightType.F16)

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    use_gemv = on_gfx906() and (tokens <= 8 or (rows, cols) == (2048, 4096))
    expected = (
        torch.ops.vllm.qwen4_exp_gemv_gfx906(x, weight) if use_gemv else x @ weight.T
    )
    compiled = torch.compile(run, backend=backend, fullgraph=True)
    torch.testing.assert_close(run(x, weight), expected, atol=0, rtol=0)
    torch.testing.assert_close(compiled(x, weight), expected, atol=0, rtol=0)
    assert graphs
    opaque = any(
        "qwen4_exp_gemv_gfx906" in str(node.target)
        for graph in graphs
        for node in graph.graph.nodes
    )
    assert opaque == use_gemv


@pytest.mark.parametrize(
    "tokens,rows",
    [
        (9, 16),
        (12, 16),
        (24, 16),
        (64, 16),
        (65, 16),
        (9, 32),
        (16, 512),
        (32, 1024),
        (48, 1024),
        (49, 1024),
        (64, 512),
        (65, 32),
    ],
)
@torch.inference_mode()
def test_short_prefill_q8_matches_mmq(tokens: int, rows: int):
    from vllm import _custom_ops as ops

    torch.manual_seed(7319)
    packed = torch.randint(0, 256, (rows, 64, 34), device="cuda", dtype=torch.uint8)
    packed[:, :, :2].view(torch.float16).uniform_(0.00005, 0.0002)
    weight = packed.view(rows, -1)
    x = torch.randn(tokens, 2048, device="cuda", dtype=torch.float16)
    actual = _fused_mul_mat_gguf(x, weight, WeightType.Q8_0)
    expected = ops.ggml_mul_mat_a8(weight, x, WeightType.Q8_0, rows)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
    if on_gfx906() and tokens <= (48 if rows == 1024 else 64):
        expected = ops.ggml_mul_mat_vec_a8(weight, x, WeightType.Q8_0, rows)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [9, 12, 16, 18, 32, 36, 37, 64, 65])
@torch.inference_mode()
def test_short_prefill_projection_matches_fp32(tokens: int):
    from vllm.model_executor.layers import utils

    torch.manual_seed(7319)
    for rows, k in ((272, 8192), (2048, 4096)):
        x = torch.randn(tokens, k + 8, device="cuda", dtype=torch.float16)[:, :k]
        w = torch.randn(rows, k, device="cuda", dtype=torch.float16) * 0.01
        if rows == 272:
            actual = utils.rocm_unquantized_gemm_impl(x, w)
        else:
            actual = _fused_mul_mat_gguf(x, w, WeightType.F16)
        expected = torch.nn.functional.linear(x.float(), w.float()).half()
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
        reference = x @ w.T
        if on_gfx906() and tokens <= (64 if rows == 272 else 36):
            reference = torch.cat([_hc_gemv(part, w) for part in x.split(8)])
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.parametrize(
    "tokens,rows",
    [(n, m) for n in (9, 16, 18, 24, 48, 64) for m in (1, 256)] + [(1152, 1)],
)
@torch.inference_mode()
def test_gfx906_batched_expert_gates(tokens, rows):
    from vllm.model_executor.layers import utils

    torch.manual_seed(7319)
    x = torch.randn(tokens, 2056, device="cuda", dtype=torch.float16)[:, :2048]
    w = torch.randn(rows, 2048, device="cuda", dtype=x.dtype) * 0.01
    with patch.object(utils, "_small_m_gemv", wraps=utils._small_m_gemv) as gemv:
        actual = utils.rocm_unquantized_gemm_impl(x, w)
    assert gemv.called == (on_gfx906() and tokens <= 64)
    expected = torch.nn.functional.linear(x.cpu().float(), w.cpu().float()).to(x)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
    if on_gfx906() and tokens <= 64:
        reference = torch.cat([_hc_gemv(part, w) for part in x.split(8)])
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.skipif(not on_gfx906(), reason="Requires gfx906 HC projections")
@pytest.mark.parametrize("tokens", [9, 12, 24, 36])
@torch.inference_mode()
def test_hc_batched_verification_preserves_mix(tokens):
    from vllm.models.qwen4_exp.amd import hyperconnection as hc

    torch.manual_seed(71)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16) * 0.01

    args = (
        rand(tokens, 8192),
        rand(tokens, 2048),
        rand(tokens, 4),
        rand(8192),
        rand(272, 8192),
        rand(8192, 256),
        1e-6,
        4,
        False,
    )
    with patch.object(hc, "on_gfx906", return_value=False):
        reference = hc._hc_decode_mix(*args)
    torch.testing.assert_close(hc._hc_decode_mix(*args), reference, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize(
    "rows,k,gemv_expected",
    [
        (512, 2560, True),  # MoE router
        (16, 2560, True),  # GDN a/b projections
        (2560, 3072, True),  # GDN out projection shape via the unquantized path
        (10240, 320, False),  # HC up: small K stays on triton_matmul
        (19, 257, False),  # odd rows and K tail below the crossover
        (128, 8192, True),  # K gate boundary
    ],
)
@torch.inference_mode()
def test_small_m_gemv_matches_fp32(tokens: int, rows: int, k: int, gemv_expected: bool):
    """Check weight reuse for decode batches and the small-K fallback."""
    from vllm.model_executor.layers import utils

    torch.manual_seed(7319)
    x = torch.randn(tokens, k, device="cuda", dtype=torch.float16)
    weight = torch.randn(rows, k, device="cuda", dtype=torch.float16) * 0.01
    with patch.object(utils, "_small_m_gemv", wraps=utils._small_m_gemv) as gemv:
        actual = utils.rocm_unquantized_gemm_impl(x, weight, None)
    expected = torch.nn.functional.linear(x.float(), weight.float()).half()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
    assert gemv.called == (on_gfx906() and gemv_expected and tokens <= 8)


@torch.inference_mode()
def test_small_m_gemv_accepts_row_strided_activation():
    """A row-strided activation (stride(0) > K, unit inner stride) rides the GEMV."""
    from vllm.model_executor.layers import utils

    torch.manual_seed(7319)
    x = torch.randn(2, 2, 2560, device="cuda", dtype=torch.float16)[:, 0, :]
    assert x.shape == (2, 2560) and x.stride() == (5120, 1)
    weight = torch.randn(512, 2560, device="cuda", dtype=torch.float16) * 0.01
    with patch.object(utils, "_small_m_gemv", wraps=utils._small_m_gemv) as gemv:
        actual = utils.rocm_unquantized_gemm_impl(x, weight, None)
    expected = torch.nn.functional.linear(x.float(), weight.float()).half()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
    assert gemv.called == on_gfx906()


@torch.inference_mode()
def test_small_m_gemv_opt_out(monkeypatch):
    """VLLM_QWEN4EXP_SMALL_M_GEMV=0 restores the triton_matmul dispatch."""
    from vllm import envs
    from vllm.model_executor.layers import utils

    monkeypatch.setattr(envs, "VLLM_QWEN4EXP_SMALL_M_GEMV", False)
    torch.manual_seed(7319)
    x = torch.randn(2, 2560, device="cuda", dtype=torch.float16)
    weight = torch.randn(512, 2560, device="cuda", dtype=torch.float16) * 0.01
    with patch.object(utils, "_small_m_gemv", wraps=utils._small_m_gemv) as gemv:
        actual = utils.rocm_unquantized_gemm_impl(x, weight, None)
    expected = torch.nn.functional.linear(x.float(), weight.float()).half()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
    gemv.assert_not_called()


@pytest.mark.parametrize("tokens", [1, 2, 16])
@pytest.mark.parametrize("k", [257, 2560, 8192])
@torch.inference_mode()
def test_scalar_expert_gate_gemv_matches_fp32(tokens: int, k: int):
    """Scalar gates also support odd K and strided token/weight rows."""
    torch.manual_seed(7319)
    x = torch.randn(tokens, k + 11, device="cuda", dtype=torch.float16)[:, :k]
    weight = torch.randn(1, k + 7, device="cuda", dtype=torch.float16)[:, :k]
    actual = _hc_gemv(x, weight)
    # One-output FP32 GEMM may select an unavailable rocBLAS GEMV on gfx906.
    expected = torch.nn.functional.linear(x.cpu().float(), weight.cpu().float()).to(x)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("tokens", [1, 16, 17])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_scalar_expert_gate_hook_preserves_linear(
    default_vllm_config, dist_init, tokens, bias
):
    """Check the real linear hook and bias/large-batch fallback."""
    torch.manual_seed(7319)
    model = nn.Module()
    with torch.device("cuda"):
        model.shared_expert_gate = ReplicatedLinear(
            2560, 1, bias=bias, params_dtype=torch.float16
        )
    layer = model.shared_expert_gate
    layer.weight.normal_(std=0.01)
    if layer.bias is not None:
        layer.bias.normal_(std=0.01)
    x = torch.randn(tokens, 2560, device="cuda", dtype=torch.float16)
    expected, _ = layer(x)
    enable_qwen4_exp_low_latency_gemm(model, torch.float16)
    actual, _ = layer(x)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-3)
    if on_gfx906():
        assert isinstance(layer.quant_method, Qwen4ExpHCGemvMethod)


@torch.inference_mode()
def test_scalar_expert_gate_hook_opt_out(default_vllm_config, dist_init, monkeypatch):
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    monkeypatch.setattr(envs, "VLLM_QWEN4EXP_SHARED_EXPERT_GATE_GEMV", False)
    model = nn.Module()
    with torch.device("cuda"):
        model.shared_expert_gate = ReplicatedLinear(
            2560, 1, bias=False, params_dtype=torch.float16
        )
    enable_qwen4_exp_low_latency_gemm(model, torch.float16)
    assert type(model.shared_expert_gate.quant_method) is UnquantizedLinearMethod
