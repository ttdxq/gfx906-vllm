# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader, quantize
from huggingface_hub import snapshot_download

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization import gguf
from vllm.models.qwen4_exp.amd import qsa
from vllm.platforms import current_platform

QUANT_TYPES = [
    GGMLQuantizationType.IQ1_M,
    GGMLQuantizationType.IQ1_S,
    GGMLQuantizationType.IQ2_S,
    GGMLQuantizationType.IQ2_XS,
    GGMLQuantizationType.IQ2_XXS,
    GGMLQuantizationType.IQ3_S,
    GGMLQuantizationType.IQ3_XXS,
    GGMLQuantizationType.IQ4_NL,
    GGMLQuantizationType.IQ4_XS,
    GGMLQuantizationType.Q2_K,
    GGMLQuantizationType.Q3_K,
    GGMLQuantizationType.Q4_K,
    GGMLQuantizationType.Q5_K,
    GGMLQuantizationType.Q6_K,
    GGMLQuantizationType.Q4_0,
    GGMLQuantizationType.Q4_1,
    GGMLQuantizationType.Q5_0,
    GGMLQuantizationType.Q5_1,
    GGMLQuantizationType.Q8_0,
]
LAYOUTS = [
    pytest.param(kind, False, id=f"{kind.name}-block") for kind in QUANT_TYPES
] + [
    pytest.param(kind, True, id=f"{kind.name}-planar")
    for kind in (
        GGMLQuantizationType.Q4_K,
        GGMLQuantizationType.Q5_K,
        GGMLQuantizationType.Q6_K,
    )
]


@lru_cache(maxsize=1)
def _sample_root() -> Path:
    return Path(snapshot_download("Isotr0py/test-gguf-sample"))


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm GGUF kernels")
@pytest.mark.parametrize("kind,planar", LAYOUTS)
@pytest.mark.parametrize("tokens", [1, 4, 5])
@pytest.mark.parametrize("cols", [1024, 1280])
@torch.inference_mode()
def test_sigmoid_gated_gguf_projection_preserves_quantized_output(
    kind, planar, tokens, cols, monkeypatch
):
    torch.manual_seed(7319)
    if kind in (GGMLQuantizationType.Q4_1, GGMLQuantizationType.Q5_1):
        values = np.random.default_rng(7319).normal(size=(64, cols)).astype(np.float32)
        data = quantize(values, kind)
    else:
        sample = GGUFReader(_sample_root() / f"Quant_{kind.name}_1024.gguf").tensors[0]
        block_size, block_bytes = GGML_QUANT_SIZES[kind]
        row_bytes = cols // block_size * block_bytes
        data = np.tile(sample.data[:64], (1, 2))[:, :row_bytes].copy()
    weight = torch.tensor(data, device="cuda")
    if planar:
        weight = torch.ops._C.ggml_planar_pack(weight, int(kind), weight.shape[0], cols)
    x = torch.randn(tokens, cols + 7, device="cuda", dtype=torch.float16)[:, :cols]
    gate = torch.randn(tokens, cols + 11, device="cuda", dtype=torch.float16)[:, :cols]
    method = gguf.GGUFLinearMethod(gguf.GGUFConfig())
    layer = SimpleNamespace(
        qweight=weight,
        qweight_type=SimpleNamespace(weight_type=kind),
        quant_method=method,
        bias=None,
        input_is_parallel=True,
        return_bias=True,
        reduce_results=False,
        tp_size=1,
    )
    monkeypatch.setattr(gguf, "ENABLE_GGUF_SIGMOID_GATED_OUT_PROJ_MMVQ", True)
    actual = gguf.try_gguf_sigmoid_gated_out_proj_mmvq(x, gate, layer)
    if tokens > gguf._mmvq_safe_batch(weight, kind):
        assert actual is None
        return
    expected = ops.ggml_mul_mat_vec_a8(
        weight, x * torch.sigmoid(gate), kind, weight.shape[0]
    )
    assert actual is not None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm GGUF kernels")
@pytest.mark.parametrize("reduce_results,tp_size", [(False, 2), (True, 1), (True, 2)])
@torch.inference_mode()
def test_sigmoid_gated_gguf_projection_preserves_tp_reduction(
    monkeypatch, reduce_results, tp_size
):
    import vllm.distributed

    x = torch.ones(1, 1024, device="cuda", dtype=torch.float16)
    partial = torch.ones(1, 32, device="cuda", dtype=torch.float16)
    layer = SimpleNamespace(
        qweight=torch.zeros(32, 1088, device="cuda", dtype=torch.uint8),
        qweight_type=SimpleNamespace(weight_type=GGMLQuantizationType.Q8_0),
        quant_method=gguf.GGUFLinearMethod(gguf.GGUFConfig()),
        bias=None,
        input_is_parallel=True,
        return_bias=True,
        reduce_results=reduce_results,
        tp_size=tp_size,
    )
    monkeypatch.setattr(gguf, "ENABLE_GGUF_SIGMOID_GATED_OUT_PROJ_MMVQ", True)
    monkeypatch.setattr(gguf, "_sigmoid_and_mul_quantize_row_q8_1_cached", lambda *a: x)
    monkeypatch.setattr(
        gguf, "_gguf_mmvq_from_q8_activation_cached_out", lambda *a: partial
    )
    reductions = []

    def reduce(value):
        reductions.append(value)
        return value * tp_size

    monkeypatch.setattr(vllm.distributed, "tensor_model_parallel_all_reduce", reduce)
    if reduce_results and tp_size > 1:
        assert gguf.try_gguf_sigmoid_gated_out_proj_mmvq(x, x, layer) is None
        assert not reductions
    actual = gguf.try_gguf_sigmoid_gated_out_proj_mmvq(
        x, x, layer, allow_tp_reduce=True
    )
    expected_reductions = int(reduce_results and tp_size > 1)
    assert len(reductions) == expected_reductions
    torch.testing.assert_close(
        actual, partial * (tp_size if expected_reductions else 1)
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("has_gate", [False, True])
def test_qsa_output_projection_dispatch(monkeypatch, enabled, fused, has_gate):
    x = torch.randn(2, 8)
    gate = torch.randn_like(x) if has_gate else None
    expected = x if gate is None else x * torch.sigmoid(gate)
    calls = []

    def try_project(value, supplied_gate, layer, *, allow_tp_reduce):
        assert allow_tp_reduce
        calls.append((value, supplied_gate, layer))
        return expected * 2 if fused else None

    monkeypatch.setattr(qsa, "try_gguf_sigmoid_gated_out_proj_mmvq", try_project)
    layer = SimpleNamespace(
        _fuse_gguf_output_projection=enabled,
        o_proj=lambda value: (value * 2, None),
    )
    actual = qsa.Qwen4ExpQSAAttention._project_output(layer, x, gate)
    torch.testing.assert_close(actual, expected * 2, atol=0, rtol=0)
    assert len(calls) == int(enabled and has_gate)


def test_qsa_output_projection_keeps_compiled_chain(monkeypatch):
    def try_project(*args):
        pytest.fail("compiled QSA used the eager GGUF projection")

    monkeypatch.setattr(qsa, "try_gguf_sigmoid_gated_out_proj_mmvq", try_project)
    layer = SimpleNamespace(
        _fuse_gguf_output_projection=True,
        o_proj=lambda value: (value * 2, None),
    )

    def project(x, gate):
        return qsa.Qwen4ExpQSAAttention._project_output(layer, x, gate)

    compiled = torch.compile(project, backend="eager", dynamic=True, fullgraph=True)
    for tokens in (1, 4, 5):
        x = torch.randn(tokens, 8)
        gate = torch.randn_like(x)
        torch.testing.assert_close(compiled(x, gate), x * torch.sigmoid(gate) * 2)
