# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from tests.config_utils import create_test_model_config
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.gguf import (
    GGUFConfig,
    GGUFUninitializedParameter,
    is_layer_skipped_gguf,
)
from vllm.model_executor.model_loader import gguf_adapters, gguf_loader
from vllm.model_executor.model_loader.gguf_adapters.qwen4_exp import (
    Qwen4ExpGGUFAdapter,
    Qwen4ExpMTPGGUFAdapter,
)
from vllm.models.qwen4_exp.amd.mtp import (
    Qwen4ExpMultiTokenPredictor,
    _remap_gguf_unquantized_modules,
    _remap_mtp_weight_name,
)
from vllm.transformers_utils.gguf_utils import (
    GGUFQ2_0UnsupportedError,
    detect_gguf_multimodal,
    qwen35_gguf_config_dict,
)
from vllm.transformers_utils.utils import is_remote_gguf
from vllm.utils.mem_constants import GiB_bytes


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("fused", [True, False])
def test_gguf_qkv_whole_kv_heads(monkeypatch, tp, fused):
    for rank in range(tp):
        monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: tp)
        monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda r=rank: r)
        layer = linear.QKVParallelLinear(
            32, 8, 16, 2, v_head_size=4, bias=False, quant_config=GGUFConfig()
        )
        widths = [128, 16, 8]
        weights = torch.arange(sum(widths) * 34).view(-1, 34).byte()
        parts = weights.split(widths)
        if fused:
            layer.weight_loader(layer.qweight_type, torch.tensor(8))
            layer.weight_loader(layer.qweight, weights)
        else:
            for i, key in enumerate(layer.shard_ids):
                layer.weight_loader(layer.qweight_type, torch.tensor(8), key)
                layer.weight_loader(layer.qweight, parts[i], key)
        assert layer.qweight_type.tolist() == [8, 8, 8]
        for i, part in enumerate(parts):
            groups = tp if i == 0 else min(tp, 2)
            expected = part.chunk(groups)[rank * groups // tp]
            assert torch.equal(layer.qweight.data_container[i], expected)


def test_single_projection_expert_mapping():
    mapping = RoutedExperts.build_expert_params_mapping("up_proj", "down_proj", None, 3)
    assert len(mapping) == 6
    assert {shard for _, _, _, shard in mapping} == {"w1", "w2"}


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_gguf_dense_expert_stacks(default_vllm_config, tmp_path, dtype):
    from vllm.model_executor.model_loader.weight_utils import (
        gguf_quant_weights_iterator,
    )

    model = tmp_path / "experts.gguf"
    writer = gguf.GGUFWriter(model, "qwen2moe")
    names = {}
    width = 64
    for proj in ("gate", "up", "down"):
        name = f"blk.0.ffn_{proj}_exps.weight"
        names[name] = f"model.layers.0.mlp.experts.0.{proj}_proj.weight"
        shape = (9, 256, width) if proj == "down" else (9, width, 256)
        writer.add_tensor(
            name, np.broadcast_to(np.arange(shape[-1], dtype=dtype), shape).copy()
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    layer = _gguf_experts(1, 2, width)
    weights = gguf_quant_weights_iterator(str(model), names)
    relative = ((k.removeprefix(layer.layer_name + "."), v) for k, v in weights)
    loaded = set(layer.load_weights(relative))
    assert {"w13_qweight", "w2_qweight"} <= loaded
    assert layer.w13_qweight.shape == (9, width, 256)
    assert layer.w2_qweight.dtype == torch.float16
    assert layer.w2_qweight.shape == (9, 256, width // 2)
    expected = torch.arange(width // 2, width, dtype=torch.float16)
    torch.testing.assert_close(layer.w2_qweight[0, 0].cpu(), expected)


def test_gguf_expert_rejects_mixed_gate_up_encoding(default_vllm_config):
    layer = _gguf_experts(0, 1, 512)
    weight_type = layer.w13_qweight_type
    layer.weight_loader(
        weight_type,
        torch.tensor(gguf.GGMLQuantizationType.Q8_0),
        "w13_qweight_type",
        "w1",
        0,
    )
    with pytest.raises(ValueError, match="fused gate/up expert weights"):
        layer.weight_loader(
            weight_type,
            torch.tensor(gguf.GGMLQuantizationType.Q4_0),
            "w13_qweight_type",
            "w3",
            0,
        )


def _gguf_experts(rank, size, width, ep=False):
    parallel = FusedMoEParallelConfig.make_no_parallel()
    if ep:
        parallel.use_ep = True
        parallel.ep_size, parallel.ep_rank = size, rank
    else:
        parallel.tp_size, parallel.tp_rank = size, rank
    manager = ExpertMapManager(64, 2, 9, 0, None, parallel, "linear", False)
    config = FusedMoEConfig(
        num_experts=9,
        num_logical_experts=9,
        num_local_experts=manager.local_num_experts,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=width,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel,
        in_dtype=torch.float16,
        allow_uneven_intermediate_size=True,
    )
    return RoutedExperts(
        "model.layers.0.mlp.experts", torch.float16, config, GGUFConfig(), manager
    )


@pytest.mark.parametrize(
    "tp, width, encoding, ep",
    [
        (2, 640, "Q8_0", False),
        (8, 640, "IQ4_NL", False),
        (4, 512, "Q6_K", False),
        (2, 512, "Q5_K", True),
        (3, 640, "Q8_0", False),
        (10, 512, "Q6_K", False),  # More ranks than experts.
    ],
)
def test_gguf_expert_shards(default_vllm_config, tp, width, encoding, ep):
    kind = gguf.GGMLQuantizationType[encoding]
    block, nbytes = gguf.GGML_QUANT_SIZES[kind]
    gate = torch.arange(9 * width * 272).reshape(9, width, 272).byte()
    down = torch.arange(9 * 256 * (width // block * nbytes)).reshape(9, 256, -1).byte()
    gates, ups, downs = [], [], []
    for rank in range(tp):
        layer = _gguf_experts(rank, tp, width, ep)
        projections = [
            ("w1", "w13", gate, 8),
            ("w3", "w13", gate + 1, 8),
            ("w2", "w2", down, kind),
        ]
        for shard, proj, _, qtype in projections:
            name = proj + "_qweight"
            layer.weight_loader(
                getattr(layer, name + "_type"),
                torch.tensor(qtype),
                name + "_type",
                shard,
                0,
                False,
            )
        for shard, proj, source, _ in projections:
            name = proj + "_qweight"
            layer.weight_loader(getattr(layer, name), source, name, shard, 0, False)
        left, right = layer.w13_qweight.chunk(2, dim=1)
        assert layer.w13_qweight.tensor_shape == (left.size(0), 2 * left.size(1), 256)
        assert layer.w2_qweight.tensor_shape == (left.size(0), left.size(1), 256)
        assert layer.moe_config.intermediate_size_per_partition_unpadded == left.size(1)
        assert left.size(1) % block == 0
        assert layer.w2_qweight.size(2) == left.size(1) // block * nbytes
        gates.append(left)
        ups.append(right)
        downs.append(layer.w2_qweight)
    whole = ep or width // block < tp
    assert torch.equal(torch.cat(gates, 0 if whole else 1), gate)
    assert torch.equal(torch.cat(ups, 0 if whole else 1), gate + 1)
    assert torch.equal(torch.cat(downs, 0 if whole else 2), down)


@pytest.mark.parametrize(
    ("free", "host", "kv", "expected"),
    [
        ([32, 32], 64, None, 0),  # Fully resident even with a large probe target.
        ([32, 25], 64, 4, 7),  # Only the second rank needs room for fixed KV.
        ([27, 32], 10, 4, 2.5),  # PLE is sharded, leave room for the last parameter.
        ([26, 32], 10, None, 0),  # Minimum probe fits without offload.
        ([25, 32], 10, None, 2.5),  # 1 GiB cannot hold the probe and headroom.
        ([25, 32], 4, 4, 4.125),  # Even minimum workspace exceeds host headroom.
        ([4, 32], 64, 4, 20),  # Non-experts and fixed KV alone exceed VRAM.
        ([32, 27, 32], 13, 4, 2.5),
    ],
)
def test_gguf_expert_budget(free, host, kv, expected):
    """Only the optional probe workspace may yield to host pressure."""
    offload = gguf_loader._gguf_expert_offload_bytes(
        experts=20 * GiB_bytes,
        largest_expert_param=GiB_bytes // 2,
        other=4 * GiB_bytes,
        host_ple=4 * GiB_bytes,
        host_available=host * GiB_bytes,
        budgets=[n * GiB_bytes for n in free],
        fixed_kv=kv * GiB_bytes if kv else None,
        probe_tokens=6144,
        minimum_tokens=256,
    )
    assert offload == expected * GiB_bytes


def test_gguf_ple_budget_reserves_experts_and_host_memory(tmp_path, monkeypatch):
    from vllm.config import EngramConfig
    from vllm.utils import cpu_resource_utils

    model = SimpleNamespace(model=str(tmp_path / "ple.gguf"))
    qtype = gguf.GGMLQuantizationType.Q4_0
    packed = gguf.quantize(np.zeros((16, 32), dtype=np.float32), qtype)
    _write_qwen4_exp_gguf(
        model.model, {"per_layer_token_embd.weight": packed}, qtype=qtype
    )
    available = 9 * GiB_bytes + packed.nbytes
    monkeypatch.setattr(cpu_resource_utils, "get_available_memory", lambda: available)
    engram = EngramConfig()
    gguf_loader.resolve_gguf_ple_disk_offload(model, engram, GiB_bytes)
    assert not engram.disk_offload
    gguf_loader.resolve_gguf_ple_disk_offload(model, engram, GiB_bytes + 1)
    assert engram.disk_offload
    for engram in (
        EngramConfig(cpu_offload=False),
        EngramConfig(auto_disk_offload=False),
    ):
        gguf_loader.resolve_gguf_ple_disk_offload(model, engram, 2 * GiB_bytes)
        assert not engram.disk_offload


def test_gguf_auto_kv_keeps_worker_headroom_when_offloading():
    """Driver and communication allocations must not displace the KV target."""
    from vllm.v1.core.sched.prefill_budget import KV_CACHE_NON_TORCH_RESERVE_BYTES

    offload = gguf_loader._gguf_expert_offload_bytes(
        experts=28 * GiB_bytes,
        largest_expert_param=GiB_bytes // 2,
        other=4 * GiB_bytes,
        host_ple=24 * GiB_bytes,
        host_available=64 * GiB_bytes,
        budgets=[32 * GiB_bytes] * 2,
        fixed_kv=None,
        probe_tokens=12288,
        minimum_tokens=256,
    )
    assert offload == 8 * GiB_bytes + KV_CACHE_NON_TORCH_RESERVE_BYTES


def test_gguf_replicated_hc_budget_uses_unpacked_size(tmp_path):
    from vllm.config import ModelConfig

    path = tmp_path / "hc.gguf"
    qtype = gguf.GGMLQuantizationType.Q8_0
    matrix = np.zeros((32, 32), dtype=np.float32)
    packed = gguf.quants.quantize(matrix, qtype)
    experts = np.stack([packed, packed])
    _write_qwen4_exp_gguf(
        path,
        {
            "blk.0.ffn_gate_exps.weight": experts,
            "blk.0.ffn_up_exps.weight": experts,
            "blk.0.ffn_down_exps.weight": experts,
            "blk.0.hc_ffn_down_inject.weight": packed,
            "blk.0.attn_qkv_gate.weight": packed,
            "blk.1.attn_q.weight": packed,
        },
        _qwen4_exp_gguf_metadata(),
        qtype,
    )
    target = ModelConfig(
        model=str(path), tokenizer=str(tmp_path), dtype="half", skip_tokenizer_init=True
    )
    assert gguf_loader._gguf_placement_bytes(target, host_ple=True, tp=2) == (
        3 * packed.nbytes,
        matrix.size * torch.float16.itemsize + packed.nbytes,
        0,
        experts.nbytes,
    )
    stages = [
        gguf_loader._gguf_placement_bytes(
            target, host_ple=True, tp=2, pp=2, stage=stage, ep=True, rank=1
        )
        for stage in range(2)
    ]
    assert stages[0][0] == 3 * packed.nbytes
    assert stages[1][0] == 0
    assert sum(stage[1] for stage in stages) == matrix.size * 2 + packed.nbytes


def test_q2_0_dependency_is_checked_when_loading(tmp_path):
    from vllm.model_executor.model_loader.weight_utils import (
        gguf_quant_weights_iterator,
    )

    # One Q2_0 block: 64 weights packed as 16 bytes plus an FP16 scale.
    path = tmp_path / "tiny.gguf"
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
    name = b"weight"
    tensor_info = (
        struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 64, 1, 42, 0)
    )
    metadata = header + tensor_info
    path.write_bytes(metadata + bytes(-len(metadata) % 32) + bytes(18))
    assert is_remote_gguf("org/repo:Q2_0")

    names = {"weight": "model.weight"}
    if not hasattr(gguf.GGMLQuantizationType, "Q2_0"):
        with pytest.raises(GGUFQ2_0UnsupportedError, match="Install a gguf-py build"):
            qwen35_gguf_config_dict(str(path))
        with pytest.raises(GGUFQ2_0UnsupportedError, match="Install a gguf-py build"):
            list(gguf_quant_weights_iterator(str(path), names))
    else:
        weights = dict(gguf_quant_weights_iterator(str(path), names))
        assert weights["model.qweight_type"].item() == 42
        assert weights["model.qweight"].shape == (1, 18)


def test_deferred_uva_weight_does_not_allocate_device_storage():
    from vllm.model_executor.offloader import UVAOffloader
    from vllm.platforms import current_platform

    if not current_platform.is_cuda_alike():
        pytest.skip("Requires a CUDA or ROCm allocator")
    offloader = UVAOffloader(cpu_offload_max_bytes=1)
    if not (offloader.pin_memory and offloader.uva_offloading):
        pytest.skip("Requires pinned memory and UVA")

    device = torch.device("cuda", torch.accelerator.current_device_index())
    layer = torch.nn.Module()
    for name in ("first", "second"):
        layer.register_parameter(
            name, GGUFUninitializedParameter(requires_grad=False, device=device)
        )
    offloader.wrap_modules(iter([layer]))
    shape = (128, 1024)
    weights = torch.full(shape, 37, dtype=torch.uint8, device="cpu")
    torch.accelerator.reset_peak_memory_stats(device)
    before = torch.accelerator.memory_allocated(device)
    layer.first.materialize(shape, dtype=weights.dtype)
    assert torch.accelerator.max_memory_allocated(device) == before
    assert layer.first._vllm_is_uva_offloaded
    assert layer.first.device == device
    assert offloader.cpu_offload_bytes == weights.nbytes
    layer.first.copy_(weights)
    torch.testing.assert_close(layer.first.cpu(), weights)

    layer.second.materialize(shape, dtype=weights.dtype)
    assert not getattr(layer.second, "_vllm_is_uva_offloaded", False)
    assert torch.accelerator.memory_allocated(device) >= before + weights.nbytes
    assert offloader.cpu_offload_bytes == weights.nbytes


@pytest.mark.parametrize("head_alias", [None, "module", "parameter", "view", "buffer"])
def test_gguf_lookup_only_weights_exclude_head_aliases(head_alias):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )
    from vllm.model_executor.offloader.embedding import _lookup_only_weights

    target = torch.nn.Module()
    target.embed_tokens = VocabParallelEmbedding(
        8, 32, quant_config=GGUFConfig(), disable_tp=True
    )
    weight = target.embed_tokens.qweight
    weight.materialize((8, 18), device="cpu", dtype=torch.uint8)
    draft = torch.nn.Module()
    draft.embed_tokens = target.embed_tokens
    if head_alias == "module":
        draft.lm_head = target.embed_tokens
    elif head_alias == "parameter":
        draft.lm_head = torch.nn.Module()
        draft.lm_head.weight = weight
    elif head_alias == "view":
        draft.lm_head = torch.nn.Module()
        draft.lm_head.weight = torch.nn.Parameter(weight[1:], requires_grad=False)
    elif head_alias == "buffer":
        draft.register_buffer("head_weights", weight[1:].detach())

    candidates = _lookup_only_weights(target, draft)
    if head_alias is None:
        assert len(candidates) == 1
        assert candidates[0] is weight
    else:
        assert not candidates


def _encoder_weight_fixture():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class _DeviceWeight(torch.nn.Parameter):
        @property
        def is_cuda(self):
            return True

    model = torch.nn.Module()
    model._tower_model_names = ("visual",)
    model.visual = torch.nn.Linear(4, 2)
    model.visual.weight = _DeviceWeight(model.visual.weight.detach(), False)
    model.visual.quant_method = UnquantizedLinearMethod()
    model.visual.quant_method._gemm_impl = lambda layer, x, weight, bias: (
        torch.nn.functional.linear(x, weight, bias)
    )
    return model


@pytest.mark.parametrize("case", ["module", "parameter", "buffer", "method", "view"])
def test_encoder_staging_rejects_aliases_and_unsupported_layouts(case):
    from vllm.model_executor.offloader.encoder import _encoder_linear_layers

    model = _encoder_weight_fixture()
    draft = torch.nn.Module()
    weight = model.visual.weight
    if case == "module":
        model.language_model = model.visual
    elif case == "parameter":
        draft.matmul_weight = weight
    elif case == "buffer":
        draft.register_buffer("matmul_weight", weight[:, 1:].detach())
    elif case == "method":
        model.visual.quant_method = object()
    else:
        weight.data = torch.empty(2, 5)[:, :4]

    assert list(_encoder_linear_layers(model, draft)) == []


@pytest.mark.parametrize("can_stage", [True, False])
def test_encoder_staging_preserves_forward_and_parameter_identity(
    monkeypatch, can_stage
):
    from vllm.model_executor.offloader import encoder

    model = _encoder_weight_fixture()
    layer = model.visual
    weight, method = layer.weight, layer.quant_method
    x = torch.ones(1, 4)
    expected = method.apply(layer, x, layer.bias)
    host = weight.detach().clone()
    # The mock mapping differs from the host tensor so this tests which
    # tensor reaches the original GEMM implementation.
    mapped = host + 10
    monkeypatch.setattr(encoder, "host_staging_available", lambda: True)
    monkeypatch.setattr(
        encoder, "stage_weight", lambda _: (host, mapped) if can_stage else None
    )

    assert encoder.stage_encoder_linear_weights(model) == (
        weight.nbytes if can_stage else 0
    )
    assert layer.weight is weight
    assert (layer.quant_method is method) == (not can_stage)
    assert getattr(weight, "_vllm_is_uva_offloaded", False) == can_stage
    torch.testing.assert_close(layer.quant_method.apply(layer, x, layer.bias), expected)
    assert encoder.stage_encoder_linear_weights(model) == 0


@pytest.mark.parametrize("failed_capability", ["pinned", "uva"])
def test_host_staging_requires_pin_memory_and_uva(monkeypatch, failed_capability):
    from vllm.model_executor.offloader import host_staging

    monkeypatch.setattr(
        host_staging, "should_pin_memory", lambda: failed_capability != "pinned"
    )
    monkeypatch.setattr(
        host_staging, "is_uva_available", lambda: failed_capability != "uva"
    )
    assert not host_staging.host_staging_available()


@pytest.mark.parametrize("host_bytes", [0, 1 << 20])
def test_host_staging_handles_insufficient_host_memory(monkeypatch, host_bytes):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm.model_executor.offloader import host_staging

    weight = torch.ones(64, 64)
    monkeypatch.setattr(host_staging, "get_available_memory", lambda: host_bytes)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _: nullcontext())
    failed_allocation = Mock(side_effect=RuntimeError("cannot pin host memory"))
    monkeypatch.setattr(torch, "empty_like", failed_allocation)
    assert host_staging.stage_weight(weight) is None
    assert failed_allocation.call_count == (1 if host_bytes else 0)


@pytest.fixture
def qwen4_exp_vision_gguf(tmp_path, request):
    """A local checkpoint with an intentionally non-default vision width."""
    from tokenizers import Tokenizer, models
    from transformers import Qwen4ExpConfig, TokenizersBackend

    repo = tmp_path / "tokenizer"
    vocab = {
        "<unk>": 0,
        "<|image_pad|>": 1,
        "<|video_pad|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "test": 5,
    }
    TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        additional_special_tokens=list(vocab)[1:5],
    ).save_pretrained(repo)
    config = Qwen4ExpConfig(
        architectures=["Qwen4ExpForCausalLM"],
        text_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "vocab_size": 6,
            "layer_types": ["indexed_attention"],
            "hc_count": 4,
            "hc_lowrank": 8,
        },
        image_token_id=1,
        video_token_id=2,
        vision_start_token_id=3,
        vision_end_token_id=4,
    )
    config.save_pretrained(repo)
    model = tmp_path / "tiny-Q4_0.gguf"
    writer = gguf.GGUFWriter(model, "qwen4exp")
    writer.add_tensor("output.weight", np.zeros((6, 32), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    mmproj = tmp_path / "mmproj-tiny-F16.gguf"
    writer = gguf.GGUFWriter(mmproj, "clip")
    patch_size = getattr(request, "param", 2)
    for key, value in {
        "clip.vision.image_size": 16 * patch_size,
        "clip.vision.patch_size": patch_size,
        "clip.vision.embedding_length": 16,
        "clip.vision.feed_forward_length": 32,
        "clip.vision.block_count": 1,
        "clip.vision.attention.head_count": 2,
        "clip.vision.projection_dim": 32,
        "clip.vision.spatial_merge_size": 2,
    }.items():
        writer.add_uint32(key, value)
    writer.add_string("clip.projector_type", "qwen3vl_merger")
    writer.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    writer.add_array("clip.vision.image_mean", [0.5] * 3)
    writer.add_array("clip.vision.image_std", [0.5] * 3)
    writer.add_array("clip.vision.is_deepstack_layers", [False])
    patch = np.arange(16 * 3 * patch_size**2, dtype=np.float32).reshape(
        16, 3, patch_size, patch_size
    )
    writer.add_tensor("v.patch_embd.weight", patch)
    writer.add_tensor("v.patch_embd.weight.1", patch + 1000)
    writer.add_tensor("v.position_embd.weight", np.zeros((256, 16), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return model, repo, mmproj, patch


def test_qwen4_exp_gguf_vision_config_and_patch_layout(qwen4_exp_vision_gguf):
    """Companion weights must enable vision and preserve temporal patch order."""
    from vllm.config import ModelConfig
    from vllm.model_executor.model_loader.weight_utils import (
        gguf_quant_weights_iterator,
    )

    model, repo, mmproj, patch = qwen4_exp_vision_gguf
    config = ModelConfig(
        model=str(model),
        tokenizer=str(repo),
        hf_config_path=str(repo),
        dtype="half",
        max_model_len=128,
    )
    assert config.is_multimodal_model
    vision = config.hf_config.vision_config
    assert (vision.depth, vision.hidden_size, vision.out_hidden_size) == (1, 16, 32)
    assert vision.temporal_patch_size == 2
    assert gguf_adapters.get_mmproj_file(config) == mmproj
    adapter = Qwen4ExpGGUFAdapter()
    names = adapter.build_name_map(config)
    weights = dict(
        adapter.transform_mmproj_weights(
            gguf_quant_weights_iterator(str(mmproj), names),
            config,
            names,
            mmproj,
        )
    )
    expected = torch.stack(
        (torch.from_numpy(patch), torch.from_numpy(patch + 1000)), dim=2
    )
    torch.testing.assert_close(
        weights["visual.patch_embed.proj.weight"], expected, rtol=0, atol=0
    )

    text_config = ModelConfig(
        model=str(model),
        tokenizer=str(repo),
        hf_config_path=str(repo),
        dtype="half",
        max_model_len=128,
        language_model_only=True,
    )
    assert not text_config.is_multimodal_model
    assert gguf_adapters.get_mmproj_file(text_config) is None
    assert text_config.hf_text_config.to_dict() == config.hf_text_config.to_dict()

    # Automatic expert placement must budget the companion encoder weights.
    text_bytes = 6 * 32 * np.dtype(np.float32).itemsize
    vision_bytes = 2 * patch.nbytes + 256 * 16 * np.dtype(np.float32).itemsize
    assert gguf_loader._gguf_placement_bytes(config, host_ple=True) == (
        0,
        text_bytes + vision_bytes,
        0,
        0,
    )
    assert gguf_loader._gguf_placement_bytes(text_config, host_ple=True) == (
        0,
        text_bytes,
        0,
        0,
    )


def test_qwen4_exp_gguf_processor_preserves_patch_tokens_and_normalization(
    qwen4_exp_vision_gguf,
):
    from PIL import Image
    from transformers import Qwen3VLProcessor

    from vllm.config import ModelConfig
    from vllm.model_executor.layers.fusion.mm_input_norm import _load_norm_params
    from vllm.transformers_utils.gguf_utils import _write_qwen4exp_gguf_processor

    model, repo, _, _ = qwen4_exp_vision_gguf
    _write_qwen4exp_gguf_processor(str(model), repo)
    processor = Qwen3VLProcessor.from_pretrained(repo)
    result = processor(
        text="<|vision_start|><|image_pad|><|vision_end|>",
        images=Image.new("RGB", (32, 32), "red"),
        size={"shortest_edge": 1024, "longest_edge": 1024},
        return_tensors="pt",
    )
    assert result["image_grid_thw"].tolist() == [[1, 16, 16]]
    assert (result["input_ids"] == processor.image_token_id).sum().item() == 64
    pixels = result["pixel_values"].reshape(256, 3, 2, 2, 2)
    assert torch.equal(pixels[:, 0], torch.ones_like(pixels[:, 0]))
    assert torch.equal(pixels[:, 1:], -torch.ones_like(pixels[:, 1:]))
    config = ModelConfig(model=str(repo), dtype="half", max_model_len=128)
    norm = _load_norm_params(config)
    assert norm.image_mean == list(processor.image_processor.image_mean)
    assert norm.image_std == list(processor.image_processor.image_std)
    assert norm.rescale_factor == processor.image_processor.rescale_factor


@pytest.mark.parametrize("qwen4_exp_vision_gguf", [16], indirect=True)
def test_qwen4_exp_gguf_processor_image_budget(qwen4_exp_vision_gguf):
    """Refresh older image configs and keep the default large-image token cap."""
    from PIL import Image
    from transformers import Qwen3VLProcessor

    from vllm.transformers_utils.gguf_utils import _write_qwen4exp_gguf_processor

    model, repo, _, _ = qwen4_exp_vision_gguf
    image_config = repo / "preprocessor_config.json"
    image_config.write_text('{"image_processor_type":"Qwen2VLImageProcessor"}')
    _write_qwen4exp_gguf_processor(str(model), repo)
    assert json.loads(image_config.read_text())["size"] == {
        "shortest_edge": 65_536,
        "longest_edge": 1_003_520,
    }
    video_config = repo / "video_preprocessor_config.json"
    assert "size" not in json.loads(video_config.read_text())

    processor = Qwen3VLProcessor.from_pretrained(repo)
    for size, grid, tokens in [
        ((400, 80), [1, 8, 36], 72),
        ((2240, 1792), [1, 56, 70], 980),
    ]:
        result = processor(
            text="<|vision_start|><|image_pad|><|vision_end|>",
            images=Image.new("RGB", size),
            return_tensors="pt",
        )
        assert result["image_grid_thw"].tolist() == [grid]
        assert (result["input_ids"] == processor.image_token_id).sum().item() == tokens


def _write_qwen4_exp_gguf(path, tensors, metadata=None, qtype=None):
    writer = gguf.GGUFWriter(path, "qwen4exp")
    for key, value in (metadata or {}).items():
        if isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        else:
            writer.add_uint32(key, value)
    for name, tensor in tensors.items():
        writer.add_tensor(name, tensor, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _qwen4_exp_gguf_metadata(**overrides):
    fields = {
        "block_count": 2,
        "embedding_length": 32,
        "context_length": 128,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": 16,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 16,
        "attention.indexer.top_k": 8,
        "attention.compress_ratios": [0, 2],
        "ssm.group_count": 2,
        "ssm.state_size": 4,
        "ssm.inner_size": 16,
        "expert_count": 2,
        "expert_used_count": 1,
        "expert_feed_forward_length": 32,
        "expert_shared_feed_forward_length": 32,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 6,
        "rope.freq_base": 10000.0,
        "rope.dimension_sections": [3, 3, 2, 0],
    }
    return {f"qwen4exp.{key}": value for key, value in (fields | overrides).items()} | {
        "tokenizer.ggml.tokens": ["a", "b", "c", "d"],
        "tokenizer.ggml.eos_token_id": 3,
    }


def test_qwen4_exp_gguf_metadata_reads_ple_and_mtp_across_shards(tmp_path):
    from vllm.config import ModelConfig, SpeculativeConfig
    from vllm.transformers_utils.config import get_config

    model = tmp_path / "model-00001-of-00002.gguf"
    second = tmp_path / "model-00002-of-00002.gguf"
    matrix = np.zeros((4, 32), dtype=np.float16)
    metadata = _qwen4_exp_gguf_metadata(
        block_count=3,
        nextn_predict_layers=1,
        embedding_length_per_layer_input=32,
        **{
            "ple.layers": [0],
            "ple.ngram_size": 2,
            "ple.heads_per_ngram": 1,
            "ple.head_vocab_sizes": [13],
            "ple.head_offsets": [0],
            "ple.layer_multipliers": [3, 5],
            "ple.eos_token_id": 2,
            "attention.compress_ratios": [0, 2, 2],
        },
    )
    _write_qwen4_exp_gguf(model, {"blk.0.attn_qkv_gate.weight": matrix}, metadata)
    _write_qwen4_exp_gguf(
        second,
        {
            "blk.1.attn_q.weight": matrix,
            "blk.2.attn_q.weight": matrix,
            "blk.2.nextn.eh_proj.weight": matrix,
            "output.weight": matrix,
            "per_layer_token_embd.weight": np.zeros((16, 32), dtype=np.float16),
        },
    )
    config = get_config(str(model), trust_remote_code=False)
    text = config.get_text_config()
    assert text.num_hidden_layers == 2
    assert text.layer_types == ["linear_attention", "indexed_attention"]
    assert text.indexer_compress_ratio == 2
    assert text.rope_parameters["mrope_section"] == [3, 3, 2]
    assert not text.tie_word_embeddings
    assert text.ple_layer_ids == [1]
    assert text.ple_gguf_table_rows == 16
    assert text.ple_head_vocab_sizes == [13]
    assert text.ple_head_offsets == [0]
    assert text.ple_layer_multipliers == [3, 5]
    assert (text.ple_eos_token_id, text.eos_token_id) == (2, 3)
    target = ModelConfig(
        model=str(model),
        tokenizer=str(tmp_path),
        dtype="half",
        skip_tokenizer_init=True,
    )
    _, device, host, _ = gguf_loader._gguf_placement_bytes(target, host_ple=True)
    assert host == 16 * 32 * np.dtype(np.float16).itemsize
    assert gguf_loader._gguf_placement_bytes(target, host_ple=False) == (
        0,
        device + host,
        0,
        0,
    )
    assert gguf_loader._gguf_placement_bytes(target, host_ple=True, tp=2) == (
        0,
        device // 2,
        host,
        0,
    )
    draft = ModelConfig(
        model=str(model),
        tokenizer=str(tmp_path),
        runner="draft",
        hf_overrides=SpeculativeConfig.hf_config_override,
        dtype="half",
        skip_tokenizer_init=True,
    )
    assert gguf_loader._gguf_placement_bytes(
        draft, host_ple=True, shared_with=target
    ) == (0, 2 * matrix.nbytes, 0, 0)
    assert SpeculativeConfig.hf_config_override(config).n_predict == 1

    second.rename(tmp_path / "other.gguf")
    with pytest.raises(ValueError, match="Incomplete or inconsistent.*split"):
        get_config(str(model), trust_remote_code=False)


def test_qwen4_exp_gguf_standalone_draft_reads_its_own_metadata(
    tmp_path, qwen4_exp_vision_gguf
):
    from vllm.config import ModelConfig, SpeculativeConfig

    _, tokenizer, _, _ = qwen4_exp_vision_gguf
    (tokenizer / ".vllm_gguf_metadata_tokenizer").touch()
    matrix = np.zeros((4, 32), dtype=np.float16)
    model = tmp_path / "mtp-tiny-Q8_0.gguf"
    _write_qwen4_exp_gguf(
        model,
        {
            "blk.2.attn_q.weight": matrix,
            "blk.2.nextn.eh_proj.weight": matrix,
        },
        _qwen4_exp_gguf_metadata(block_count=3, nextn_predict_layers=1),
    )
    draft = ModelConfig(
        model=str(model),
        tokenizer=str(tokenizer),
        runner="draft",
        hf_overrides=SpeculativeConfig.hf_config_override,
        dtype="half",
        max_model_len=128,
    )
    assert draft.architecture == "Qwen4ExpMTP"
    assert draft.hf_text_config.num_hidden_layers == 2
    assert draft.hf_config.n_predict == 1
    assert (
        Qwen4ExpMTPGGUFAdapter().build_name_map(draft)["blk.2.nextn.eh_proj.weight"]
        == "mtp.eh_proj.weight"
    )


@pytest.mark.parametrize("qtype", [None, gguf.GGMLQuantizationType.Q8_0])
def test_qwen4_exp_gguf_fused_weights_match_split_weights(
    tmp_path, qwen4_exp_vision_gguf, qtype
):
    from vllm.config import ModelConfig
    from vllm.model_executor.model_loader.weight_utils import (
        get_gguf_weight_type_map,
        gguf_quant_weights_iterator,
    )

    _, tokenizer, _, _ = qwen4_exp_vision_gguf
    metadata = _qwen4_exp_gguf_metadata()
    gdn_parts = {
        f"blk.0.{name}.weight": np.full((rows, 32), value, dtype=np.float16)
        for value, (name, rows) in enumerate(
            [
                ("attn_qkv", 32),
                ("attn_gate", 16),
                ("ssm_beta", 4),
                ("ssm_alpha", 4),
                ("hc_attn_down", 6),
                ("hc_attn_inject", 4),
            ],
            start=1,
        )
    }
    names = list(gdn_parts)
    rows = list(gdn_parts.values())
    fused_parts = {
        f"blk.0.{name}.weight": np.concatenate(rows[i : i + 2], axis=0)
        for i, name in zip(
            (0, 2, 4),
            ("attn_qkv_gate", "ssm_beta_alpha", "hc_attn_down_inject"),
            strict=True,
        )
    }
    gdn_parts["blk.1.attn_q.weight"] = fused_parts["blk.1.attn_q.weight"] = rows[0]
    weights = []
    type_maps = []
    for filename, tensors in (("split.gguf", gdn_parts), ("fused.gguf", fused_parts)):
        path = tmp_path / filename
        if qtype is not None:
            tensors = {
                name: gguf.quantize(tensor.astype(np.float32), qtype)
                for name, tensor in tensors.items()
            }
        _write_qwen4_exp_gguf(path, tensors, metadata, qtype)
        config = ModelConfig(
            model=str(path),
            tokenizer=str(tokenizer),
            hf_config_path=str(path),
            dtype="half",
            max_model_len=128,
            language_model_only=True,
        )
        adapter = Qwen4ExpGGUFAdapter()
        name_map = adapter.build_name_map(config)
        type_maps.append(
            adapter.transform_weight_types(
                get_gguf_weight_type_map(str(path), name_map)
            )
        )
        weights.append(
            dict(
                adapter.transform_weights(
                    gguf_quant_weights_iterator(str(path), name_map), config
                )
            )
        )

    assert type_maps[0] == type_maps[1]
    assert len(type_maps[1]) == len(names) + 1
    assert weights[0].keys() == weights[1].keys()
    for name, weight in weights[0].items():
        torch.testing.assert_close(weight, weights[1][name], rtol=0, atol=0)


def test_qwen4_exp_gguf_anonymous_projector_is_paired_with_target(
    qwen4_exp_vision_gguf,
):
    model, _, mmproj, _ = qwen4_exp_vision_gguf
    anonymous = mmproj.rename(mmproj.with_name("mmproj-F16.gguf"))
    draft = model.with_name("mtp-tiny-Q8_0.gguf")
    _write_qwen4_exp_gguf(draft, {})
    assert detect_gguf_multimodal(str(model)) == anonymous
    assert detect_gguf_multimodal(str(draft)) is None


@pytest.mark.parametrize(
    ("architecture", "has_vision_config", "expected"),
    [
        ("Qwen3_5ForCausalLM", True, None),
        ("Qwen3_5MoeForCausalLM", True, None),
        ("Qwen3_5ForConditionalGeneration", True, Path("mmproj.gguf")),
        ("Qwen3_5MoeForConditionalGeneration", True, Path("mmproj.gguf")),
        ("Gemma3ForConditionalGeneration", True, Path("mmproj.gguf")),
        ("Gemma3ForConditionalGeneration", False, None),
    ],
)
def test_get_mmproj_file_requires_multimodal_architecture(
    monkeypatch, architecture, has_vision_config, expected
):
    detected = Path("mmproj.gguf")
    monkeypatch.setattr(
        gguf_adapters.base, "detect_gguf_multimodal", lambda _: detected
    )
    model_config = SimpleNamespace(
        architecture=architecture,
        model="model.gguf",
        hf_config=SimpleNamespace(
            vision_config=object() if has_vision_config else None
        ),
    )

    assert gguf_loader.GGUFModelLoader._get_mmproj_file(model_config) == expected


@pytest.mark.parametrize(
    ("adapter_cls", "architecture", "weight_prefix"),
    [
        (Qwen4ExpGGUFAdapter, "Qwen4ExpForCausalLM", "model."),
        (Qwen4ExpMTPGGUFAdapter, "Qwen4ExpMTP", "mtp."),
    ],
)
def test_qwen4_exp_gguf_adapter_dequantizes_hyper_connection_weights(
    adapter_cls, architecture, weight_prefix
):
    qtype = gguf.GGMLQuantizationType.Q8_0
    quantized = gguf.quants.quantize(
        np.arange(32 * 32, dtype=np.float32).reshape(32, 32), qtype
    )
    name = f"{weight_prefix}hyper_connection_mixer.input_mix_weight_down"
    text_config = SimpleNamespace(
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_value_head_dim=1,
        linear_key_head_dim=1,
        ple_layer_ids=[],
    )
    model_config = SimpleNamespace(
        architecture=architecture,
        dtype=torch.float16,
        hf_config=SimpleNamespace(get_text_config=lambda: text_config),
    )

    transformed = list(
        adapter_cls().transform_weights(
            iter(
                [
                    (f"{name}.qweight_type", torch.tensor(qtype)),
                    (f"{name}.qweight", torch.from_numpy(quantized)),
                ]
            ),
            model_config,
        )
    )

    assert [weight_name for weight_name, _ in transformed] == [f"{name}.weight"]
    assert transformed[0][1].dtype == torch.float16
    expected = gguf.quants.dequantize(quantized, qtype)
    torch.testing.assert_close(transformed[0][1], torch.from_numpy(expected).half())


def test_qwen4_exp_mtp_gguf_adapter_dequantizes_and_maps_hc_injection():
    qtype = gguf.GGMLQuantizationType.Q8_0
    quantized = gguf.quants.quantize(
        np.arange(32 * 32, dtype=np.float32).reshape(32, 32), qtype
    )
    name = "mtp.layers.0.attn_hyper_connection.block_inject_weight"
    text_config = SimpleNamespace(
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_value_head_dim=1,
        linear_key_head_dim=1,
        ple_layer_ids=[],
    )
    model_config = SimpleNamespace(
        architecture="Qwen4ExpMTP",
        dtype=torch.float16,
        hf_config=SimpleNamespace(get_text_config=lambda: text_config),
    )

    transformed = list(
        Qwen4ExpMTPGGUFAdapter().transform_weights(
            iter(
                [
                    (f"{name}.qweight_type", torch.tensor(qtype)),
                    (f"{name}.qweight", torch.from_numpy(quantized)),
                ]
            ),
            model_config,
        )
    )

    assert [weight_name for weight_name, _ in transformed] == [f"{name}.weight"]
    assert transformed[0][1].dtype == torch.float16

    remapped_name = _remap_mtp_weight_name(transformed[0][0])
    assert remapped_name is not None
    child_name = remapped_name.removeprefix("model.")
    stacked = list(
        Qwen4ExpMultiTokenPredictor.hf_to_vllm_mapper.apply(
            [(child_name, transformed[0][1])]
        )
    )
    assert [weight_name for weight_name, _ in stacked] == [
        "layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"
    ]
    assert stacked[0][1].shard_id == 1


def test_qwen4_exp_mtp_gguf_preserves_dense_module_precision():
    draft = GGUFConfig(
        _remap_gguf_unquantized_modules(
            [
                "mtp.layers.0.self_attn.indexer.index_qk_proj",
                "model.embed_tokens",
                "lm_head",
            ],
            mtp_start_layer_idx=48,
        )
    )
    for prefix in (
        "mtp.layers.48.self_attn.indexer.index_qk_proj",
        "mtp.embed_tokens",
        "lm_head",
    ):
        assert is_layer_skipped_gguf(f"draft_model.{prefix}", draft.unquantized_modules)


@pytest.mark.parametrize("arch", ["llama", "mistral"])
@pytest.mark.parametrize("suffix", ["weight", "qweight"])
def test_gguf_rope_row_order(arch, suffix):
    config = create_test_model_config(
        dict(
            model_type=arch,
            architectures=[
                "LlamaForCausalLM" if arch == "llama" else "MistralForCausalLM"
            ],
            num_hidden_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )
    adapter = gguf_adapters.get_weights_adapter(config)
    names = adapter.build_name_map(config)
    expected = {}
    packed = {}
    for proj, heads in (("q", 4), ("k", 2), ("v", 2)):
        name = names[f"blk.0.attn_{proj}.weight"].removesuffix(".weight")
        key = f"{name}.{suffix}"
        weight = torch.arange(heads * 32 * 17).reshape(heads * 32, 17)
        weight = weight.byte() if suffix == "qweight" else weight.float()
        if suffix == "qweight":
            type_key = f"{name}.qweight_type"
            packed[type_key] = expected[type_key] = torch.tensor(8)
        expected[key] = weight
        packed[key] = (
            weight.view(heads, 2, 16, 17).transpose(1, 2).reshape_as(weight)
            if proj != "v"
            else weight
        )

    actual = dict(adapter.transform_weights(iter(packed.items()), config))
    assert actual.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(actual[key], tensor)


@pytest.mark.parametrize(
    "arch,model",
    [
        ("olmoe", "OlmoeForCausalLM"),
        ("mellum", "MellumForCausalLM"),
        ("minimax_m2", "MiniMaxM2ForCausalLM"),
        ("qwen2_moe", "Qwen2MoeForCausalLM"),
        ("qwen3_moe", "Qwen3MoeForCausalLM"),
        ("deepseek_v2", "DeepseekV2ForCausalLM"),
        ("deepseek_v3", "DeepseekV3ForCausalLM"),
    ],
)
def test_gguf_stacked_expert_names(arch, model):
    config = create_test_model_config(
        dict(
            model_type=arch,
            architectures=[model],
            num_hidden_layers=1,
            first_k_dense_replace=0,
            num_local_experts=4,
            num_experts=4,
            num_experts_per_tok=2,
            n_routed_experts=4,
        )
    )
    adapter = gguf_adapters.get_weights_adapter(config)
    names = adapter.build_name_map(config)
    minimax = arch == "minimax_m2"
    block = "model.layers.0." + ("block_sparse_moe" if minimax else "mlp")
    assert names["blk.0.ffn_gate_inp.weight"] == f"{block}.gate.weight"
    if minimax:
        assert names["blk.0.exp_probs_b.bias"] == f"{block}.e_score_correction_bias"
    for proj, w in (("gate", "w1"), ("down", "w2"), ("up", "w3")):
        leaf = w if minimax else f"{proj}_proj"
        name = names[f"blk.0.ffn_{proj}_exps.weight"]
        assert name == f"{block}.experts.0.{leaf}.weight"
    stack = torch.zeros(4, 32, 34, dtype=torch.uint8)
    key = names["blk.0.ffn_down_exps.weight"].removesuffix(".weight") + ".qweight"
    [(loaded_name, loaded_stack)] = adapter.transform_weights([(key, stack)], config)
    assert loaded_name == key
    assert loaded_stack is stack


@pytest.mark.parametrize("explicit", [None, False, True])
def test_gguf_qwen3_moe_norm_topk_prob(tmp_path, explicit):
    from transformers import Qwen3MoeConfig

    from vllm.config import ModelConfig

    model = tmp_path / "model.gguf"
    writer = gguf.GGUFWriter(model, "qwen3moe")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    config = Qwen3MoeConfig(architectures=["Qwen3MoeForCausalLM"]).to_dict()
    if explicit is None:
        config.pop("norm_topk_prob")
    else:
        config["norm_topk_prob"] = explicit
    (tmp_path / "config.json").write_text(json.dumps(config))
    actual = ModelConfig(
        model=str(model), hf_config_path=str(tmp_path), skip_tokenizer_init=True
    )
    assert actual.hf_config.norm_topk_prob is (explicit is not False)


@pytest.mark.parametrize("has_head", [True, False])
def test_gguf_embedding_metadata_across_shards(tmp_path, has_head):
    from transformers import Gemma3Config, Gemma3TextConfig

    from vllm.transformers_utils.gguf_utils import maybe_patch_hf_config_from_gguf

    config = Gemma3Config(
        text_config=Gemma3TextConfig(vocab_size=4, tie_word_embeddings=has_head)
    )
    matrix = np.zeros((8, 32), dtype=np.float16)
    first = tmp_path / "model-00001-of-00002.gguf"
    second = tmp_path / "model-00002-of-00002.gguf"
    for path in (first, second):
        writer = gguf.GGUFWriter(path, "gemma3")
        if path == first:
            writer.add_token_list(list("abcdefgh"))
            writer.add_tensor("token_embd.weight", matrix)
        elif has_head:
            writer.add_tensor("output.weight", matrix)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    actual = maybe_patch_hf_config_from_gguf(str(first), config)
    assert actual.text_config.vocab_size == 8
    assert actual.text_config.tie_word_embeddings == (not has_head)
    assert actual.tie_word_embeddings == (not has_head)


def test_gguf_gemma3_norm():
    config = create_test_model_config(
        dict(
            model_type="gemma3_text",
            architectures=["Gemma3ForCausalLM"],
            num_hidden_layers=1,
        )
    )
    adapter = gguf_adapters.get_weights_adapter(config)
    names = adapter.build_name_map(config)
    weights = [
        (names[k], torch.ones(4))
        for k in (
            "output_norm.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.ffn_gate.weight",
        )
    ]
    norm, q_norm, gate = adapter.transform_weights(iter(weights), config)
    assert torch.equal(norm[1], torch.zeros(4))
    assert torch.equal(q_norm[1], torch.zeros(4))
    assert torch.equal(gate[1], torch.ones(4))


def test_gguf_gemma3_projector(tmp_path):
    from transformers import Gemma3Config, Gemma3TextConfig

    from vllm.config import ModelConfig
    from vllm.model_executor.model_loader.weight_utils import (
        gguf_quant_weights_iterator,
    )

    Gemma3Config(
        text_config=Gemma3TextConfig(num_hidden_layers=1),
        mm_tokens_per_image=4,
        image_token_index=42,
        architectures=["Gemma3ForConditionalGeneration"],
    ).save_pretrained(tmp_path)
    model = tmp_path / "gemma3.gguf"
    writer = gguf.GGUFWriter(model, "gemma3")
    writer.add_block_count(1)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    kwargs = dict(model=str(model), tokenizer=str(tmp_path), skip_tokenizer_init=True)
    assert ModelConfig(**kwargs).architecture == "Gemma3ForCausalLM"
    mmproj = tmp_path / "mmproj-F16.gguf"
    writer = gguf.GGUFWriter(mmproj, "clip")
    writer.add_string(gguf.Keys.Clip.PROJECTOR_TYPE, "gemma3")
    for key, value in {
        "embedding_length": 32,
        "feed_forward_length": 64,
        "block_count": 1,
        "attention.head_count": 2,
        "image_size": 32,
        "patch_size": 8,
    }.items():
        writer.add_uint32(f"clip.vision.{key}", value)
    writer.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    for name in ("v.post_ln.weight", "mm.soft_emb_norm.weight"):
        writer.add_tensor(name, np.ones(32, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    config = ModelConfig(**kwargs)
    assert config.hf_config.mm_tokens_per_image == 4
    assert config.hf_config.image_token_index == 42
    adapter = gguf_adapters.get_weights_adapter(config)
    names = adapter.build_name_map(config)
    assert names["token_embd.weight"] == "language_model.model.embed_tokens.weight"
    assert names["v.blk.0.ffn_down.weight"].endswith(".mlp.fc1.weight")
    assert names["v.blk.0.ffn_up.weight"].endswith(".mlp.fc2.weight")
    weights = dict(
        adapter.transform_mmproj_weights(
            gguf_quant_weights_iterator(str(mmproj), names), config, names, mmproj
        )
    )
    assert torch.equal(
        weights["vision_tower.vision_model.post_layernorm.weight"], torch.ones(32)
    )
    assert torch.equal(
        weights["multi_modal_projector.mm_soft_emb_norm.weight"], torch.zeros(32)
    )
    text = ModelConfig(**kwargs, language_model_only=True)
    assert text.architecture == "Gemma3ForCausalLM"
    assert (
        adapter.build_name_map(text)["token_embd.weight"] == "model.embed_tokens.weight"
    )


def test_gguf_gpt2_conv1d_layout():
    config = create_test_model_config(
        dict(model_type="gpt2", architectures=["GPT2LMHeadModel"], n_layer=1)
    )
    adapter = gguf_adapters.get_weights_adapter(config)
    name = "transformer.h.0.attn.c_attn"
    dense = torch.arange(24).view(6, 4).float()
    packed = torch.zeros(6, 34, dtype=torch.uint8)
    weights = [(f"{name}.weight", dense), (f"{name}.qweight", packed)]
    actual = dict(adapter.transform_weights(weights, config))
    assert torch.equal(actual[f"{name}.weight"], dense.T)
    assert actual[f"{name}.qweight"] is packed


def test_gguf_batched_projection(default_vllm_config):
    layer = linear.ReplicatedLinear(
        32, 16, bias=False, quant_config=GGUFConfig(), disable_tp=True
    )
    weight = torch.arange(512, dtype=torch.float32).view(16, 32)
    layer.weight_loader(layer.qweight_type, torch.tensor(gguf.GGMLQuantizationType.F32))
    layer.weight_loader(layer.qweight, weight)
    layer.quant_method.process_weights_after_loading(layer)
    x = torch.arange(192, dtype=torch.float32).reshape(3, 2, 32).transpose(0, 1)
    for value in (x, x.contiguous(), x[:0]):
        actual = layer.quant_method.apply(layer, value)
        assert torch.equal(actual, value @ weight.T)
        assert torch.equal(layer(value)[0], actual)


@pytest.mark.parametrize("rows", [2, 64])
def test_gguf_mla_strided_kv_projection(default_vllm_config, rows):
    """The cache stores 64 RoPE columns after each 512-wide latent row."""
    qtype = gguf.GGMLQuantizationType.Q8_0
    rng = np.random.default_rng(123)
    weights = rng.standard_normal((256, 512), dtype=np.float32)
    with torch.device("cuda"):
        layer = linear.ReplicatedLinear(
            512,
            256,
            bias=False,
            quant_config=GGUFConfig(),
            params_dtype=torch.float16,
            disable_tp=True,
        )
        layer.weight_loader(layer.qweight_type, torch.tensor(qtype))
        layer.weight_loader(
            layer.qweight, torch.tensor(gguf.quants.quantize(weights, qtype))
        )
        layer.quant_method.process_weights_after_loading(layer)
        cache = torch.tensor(rng.standard_normal((rows, 576)), dtype=torch.float16)
        latent = cache[:, :512]
        expected = layer(latent.contiguous())[0].clone()
        assert torch.equal(layer(latent)[0], expected)


@pytest.mark.parametrize("bias", [False, True])
def test_gguf_tied_head(default_vllm_config, bias):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    config = GGUFConfig()
    embedding = VocabParallelEmbedding(64, 32, quant_config=config, disable_tp=True)
    head = ParallelLMHead(64, 32, bias=bias, quant_config=config, disable_tp=True)
    original_bias = head.bias
    tied = head.tie_weights(embedding)
    assert tied.bias is original_bias
    assert tied.qweight is embedding.qweight
    assert tied.qweight_type is embedding.qweight_type


def test_gguf_llama_f16_logprobs(tmp_path, vllm_runner):
    """Load a local GQA checkpoint and compare the full next-token distribution."""
    from transformers import LlamaConfig, LlamaForCausalLM

    from vllm import SamplingParams

    config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
    )
    # The companion config predates the extended vocabulary and separate head.
    companion = LlamaConfig.from_dict(config.to_dict())
    companion.vocab_size = 128
    companion.tie_word_embeddings = True
    companion.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        model = LlamaForCausalLM(config).eval()
    path = tmp_path / "llama.gguf"
    writer = gguf.GGUFWriter(path, "llama")
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, 1)
    for name, weight in model.state_dict().items():
        key = names.get_name(name, try_suffixes=(".weight",))
        assert key is not None
        if key in ("blk.0.attn_q.weight", "blk.0.attn_k.weight"):
            heads = 4 if key == "blk.0.attn_q.weight" else 2
            weight = weight.view(heads, 2, 16, 128).transpose(1, 2).reshape_as(weight)
        writer.add_tensor(key, weight.half().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    prompt = [1, 30, 41, 18, 76, 34, 60]
    with torch.no_grad():
        expected = model(torch.tensor([prompt])).logits[0, -1].log_softmax(-1)
    with vllm_runner(
        str(path),
        hf_config_path=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="half",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        max_logprobs=config.vocab_size,
    ) as runner:
        params = SamplingParams(temperature=0, max_tokens=1, logprobs=config.vocab_size)
        _, logprobs = runner.generate([prompt], params, return_logprobs=True)
    actual = torch.tensor([logprobs[0][0][i].logprob for i in range(config.vocab_size)])
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0)
