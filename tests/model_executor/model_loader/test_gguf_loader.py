# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import struct
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from vllm.model_executor.layers.quantization.gguf import (
    GGUFConfig,
    is_layer_skipped_gguf,
)
from vllm.model_executor.model_loader import gguf_adapters, gguf_loader
from vllm.model_executor.model_loader.gguf_adapters.qwen4_exp import (
    Qwen4ExpGGUFAdapter,
    Qwen4ExpMTPGGUFAdapter,
)
from vllm.models.qwen4_exp.amd.mtp import (
    Qwen4ExpMultiTokenPredictor,
    _inherit_gguf_unquantized_modules,
    _remap_mtp_weight_name,
)
from vllm.transformers_utils.gguf_utils import (
    GGUFQ2_0UnsupportedError,
    qwen35_gguf_config_dict,
)
from vllm.transformers_utils.utils import is_remote_gguf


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


@pytest.fixture
def qwen4_exp_vision_gguf(tmp_path):
    """A local checkpoint with an intentionally non-default vision width."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen4ExpConfig

    repo = tmp_path / "tokenizer"
    vocab = {
        "<unk>": 0,
        "<|image_pad|>": 1,
        "<|video_pad|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "test": 5,
    }
    PreTrainedTokenizerFast(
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
    for key, value in {
        "clip.vision.image_size": 32,
        "clip.vision.patch_size": 2,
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
    patch = np.arange(16 * 3 * 2 * 2, dtype=np.float32).reshape(16, 3, 2, 2)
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
    source = GGUFConfig(
        [
            "model.layers.3.self_attn.indexer.index_qk_proj",
            "mtp.layers.0.self_attn.indexer.index_qk_proj",
        ]
    )
    draft = GGUFConfig()

    _inherit_gguf_unquantized_modules(draft, source, mtp_start_layer_idx=48)

    expected = "mtp.layers.48.self_attn.indexer.index_qk_proj"
    assert draft.unquantized_modules == [expected]
    assert is_layer_skipped_gguf(
        "draft_model.mtp.layers.48.self_attn.indexer.index_qk_proj",
        draft.unquantized_modules,
    )
