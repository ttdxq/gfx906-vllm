# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from huggingface_hub import constants
from transformers import Qwen3_5Config, Qwen3_5TextConfig, Qwen3Config

from vllm.config import ModelConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.gguf_loader import GGUFModelLoader
from vllm.model_executor.model_loader.weight_utils import download_gguf
from vllm.transformers_utils.gguf_utils import (
    maybe_patch_hf_config_from_gguf,
    read_gguf,
    reuse_gguf_metadata,
)


def test_gguf_readers_are_scoped_and_keep_writable_mappings_private(tmp_path):
    path = tmp_path / "weights.gguf"
    with patch("gguf.GGUFReader", side_effect=lambda *a, **kw: object()):
        with reuse_gguf_metadata():
            reader = read_gguf(path)
            with reuse_gguf_metadata():
                assert read_gguf(str(path)) is reader
            assert read_gguf(path, "c") is not read_gguf(path, "c")
            assert read_gguf(path, "r+") is not reader
        with reuse_gguf_metadata():
            assert read_gguf(path) is not reader


@pytest.fixture
def qwen35_text_config() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        architectures=["Qwen3_5ForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        vocab_size=128,
    )


@pytest.fixture
def local_qwen3_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        dtype="bfloat16",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
    ).save_pretrained(tmp_path)
    return str(tmp_path)


class TestGGUFDownload:
    """Test GGUF model downloading functionality."""

    @patch("vllm.model_executor.model_loader.weight_utils.download_weights_from_hf")
    def test_download_gguf_single_file(self, mock_download):
        """Test downloading a single GGUF file."""
        # Setup mock
        mock_folder = "/tmp/mock_cache"
        mock_download.return_value = mock_folder

        # Mock glob to return a single file
        with patch("glob.glob") as mock_glob:
            mock_glob.side_effect = lambda pattern, **kwargs: (
                [f"{mock_folder}/model-IQ1_S.gguf"] if "IQ1_S" in pattern else []
            )

            result = download_gguf("unsloth/Qwen3-0.6B-GGUF", "IQ1_S")

            # Verify download_weights_from_hf was called with correct patterns
            mock_download.assert_called_once_with(
                model_name_or_path="unsloth/Qwen3-0.6B-GGUF",
                cache_dir=None,
                allow_patterns=[
                    "*-IQ1_S.gguf",
                    "*-IQ1_S-*.gguf",
                    "*/*-IQ1_S.gguf",
                    "*/*-IQ1_S-*.gguf",
                ],
                revision=None,
                ignore_patterns=None,
            )

            # Verify result is the file path, not folder
            assert result == f"{mock_folder}/model-IQ1_S.gguf"

    @patch("vllm.model_executor.model_loader.weight_utils.download_weights_from_hf")
    def test_download_gguf_sharded_files(self, mock_download):
        """Test downloading sharded GGUF files."""
        mock_folder = "/tmp/mock_cache"
        mock_download.return_value = mock_folder

        # Mock glob to return sharded files
        with patch("glob.glob") as mock_glob:
            mock_glob.side_effect = lambda pattern, **kwargs: (
                [
                    f"{mock_folder}/model-Q2_K-00001-of-00002.gguf",
                    f"{mock_folder}/model-Q2_K-00002-of-00002.gguf",
                ]
                if "Q2_K" in pattern
                else []
            )

            result = download_gguf("unsloth/gpt-oss-120b-GGUF", "Q2_K")

            # Should return the first file after sorting
            assert result == f"{mock_folder}/model-Q2_K-00001-of-00002.gguf"

    @patch("vllm.model_executor.model_loader.weight_utils.download_weights_from_hf")
    def test_download_gguf_subdir(self, mock_download):
        """Test downloading GGUF files from subdirectory."""
        mock_folder = "/tmp/mock_cache"
        mock_download.return_value = mock_folder

        with patch("glob.glob") as mock_glob:
            mock_glob.side_effect = lambda pattern, **kwargs: (
                [f"{mock_folder}/Q2_K/model-Q2_K.gguf"]
                if "Q2_K" in pattern or "**/*.gguf" in pattern
                else []
            )

            result = download_gguf("unsloth/gpt-oss-120b-GGUF", "Q2_K")

            assert result == f"{mock_folder}/Q2_K/model-Q2_K.gguf"

    @patch("vllm.model_executor.model_loader.weight_utils.download_weights_from_hf")
    @patch("glob.glob", return_value=[])
    def test_download_gguf_no_files_found(self, mock_glob, mock_download):
        """Test error when no GGUF files are found."""
        mock_folder = "/tmp/mock_cache"
        mock_download.return_value = mock_folder

        with pytest.raises(ValueError, match="Downloaded GGUF files not found"):
            download_gguf("unsloth/Qwen3-0.6B-GGUF", "IQ1_S")


class TestGGUFModelLoader:
    """Test GGUFModelLoader class methods."""

    @patch("os.path.isfile", return_value=True)
    def test_prepare_weights_local_file(self, mock_isfile):
        """Test _prepare_weights with local file."""
        load_config = LoadConfig(load_format="gguf")
        loader = GGUFModelLoader(load_config)

        # Create a simple mock ModelConfig with only the model attribute
        model_config = MagicMock()
        model_config.model = "/path/to/model.gguf"

        result = loader._prepare_weights(model_config)
        assert result == "/path/to/model.gguf"
        mock_isfile.assert_called_once_with("/path/to/model.gguf")

    @patch("vllm.connections.global_http_connection.download_file")
    def test_prepare_weights_https_url(self, mock_download, local_qwen3_config):
        """Test _prepare_weights with HTTPS URL."""
        load_config = LoadConfig(load_format="gguf")
        loader = GGUFModelLoader(load_config)

        url = "https://huggingface.co/model.gguf"
        model_config = ModelConfig(
            model=url,
            hf_config_path=local_qwen3_config,
            tokenizer=local_qwen3_config,
            skip_tokenizer_init=True,
        )
        mock_download.side_effect = lambda url, path, **kw: path.write_bytes(b"GGUF")
        result = loader._prepare_weights(model_config)
        assert Path(result).read_bytes() == b"GGUF"
        assert loader._prepare_weights(model_config) == result
        mock_download.assert_called_once_with(url, Path(result), chunk_size=1024 * 1024)

    @patch("vllm.model_executor.model_loader.gguf_loader.hf_api")
    def test_prepare_weights_repo_filename(self, mock_api, local_qwen3_config):
        """Test _prepare_weights with repo_id/filename.gguf format."""
        load_config = LoadConfig(load_format="gguf")
        loader = GGUFModelLoader(load_config)

        mock_hf_download = mock_api.return_value.hf_hub_download
        mock_hf_download.return_value = "/downloaded/model.gguf"
        model_config = ModelConfig(
            model="unsloth/Qwen3-0.6B-GGUF/model.gguf",
            hf_config_path=local_qwen3_config,
            tokenizer=local_qwen3_config,
            skip_tokenizer_init=True,
        )

        result = loader._prepare_weights(model_config)
        assert result == "/downloaded/model.gguf"
        mock_hf_download.assert_called_once_with(
            repo_id="unsloth/Qwen3-0.6B-GGUF", filename="model.gguf"
        )

    def test_qwen3_5_text_gguf_config_keeps_causal_lm_arch(
        self, tmp_path, qwen35_text_config
    ):
        patched_config = maybe_patch_hf_config_from_gguf(
            str(tmp_path / "qwen3.5.gguf"),
            qwen35_text_config,
        )

        assert patched_config.architectures == ["Qwen3_5ForCausalLM"]

    def test_qwen3_5_text_gguf_config_normalizes_rope_theta(
        self, tmp_path, qwen35_text_config
    ):
        qwen35_text_config.rope_parameters = {
            "rope_type": "default",
            "theta": 10000000.0,
        }

        patched_config = maybe_patch_hf_config_from_gguf(
            str(tmp_path / "qwen3.5.gguf"),
            qwen35_text_config,
        )

        assert patched_config.rope_parameters["rope_theta"] == 10000000.0
        assert "theta" not in patched_config.rope_parameters

    def test_qwen3_5_gguf_map_uses_language_model_prefix_for_wrapper(
        self, tmp_path, qwen35_text_config
    ):
        Qwen3_5Config(
            text_config=qwen35_text_config.to_dict(),
            architectures=["Qwen3_5ForConditionalGeneration"],
        ).save_pretrained(tmp_path)
        model_config = ModelConfig(model=str(tmp_path), tokenizer_mode="skip")

        load_config = LoadConfig(load_format="gguf")
        loader = GGUFModelLoader(load_config)

        weights_map = loader._get_gguf_weights_map(model_config)

        assert weights_map["blk.0.attn_qkv.weight"] == (
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        )
        assert "blk.1.attn_qkv.weight" not in weights_map

    def test_qwen3_5_gguf_map_handles_split_gdn_projections(
        self, tmp_path, qwen35_text_config
    ):
        qwen35_text_config.save_pretrained(tmp_path)
        model_config = ModelConfig(model=str(tmp_path), tokenizer_mode="skip")

        load_config = LoadConfig(load_format="gguf")
        loader = GGUFModelLoader(load_config)

        weights_map = loader._get_gguf_weights_map(model_config)

        assert weights_map["blk.0.attn_qkv.weight"] == (
            "model.layers.0.linear_attn.in_proj_qkv.weight"
        )
        assert weights_map["blk.0.attn_gate.weight"] == (
            "model.layers.0.linear_attn.in_proj_z.weight"
        )
        assert weights_map["blk.0.ssm_beta.weight"] == (
            "model.layers.0.linear_attn.in_proj_b.weight"
        )
        assert weights_map["blk.0.ssm_alpha.weight"] == (
            "model.layers.0.linear_attn.in_proj_a.weight"
        )
        assert "blk.1.attn_qkv.weight" not in weights_map

    @patch("vllm.model_executor.model_loader.gguf_loader.download_gguf")
    def test_prepare_weights_repo_quant_type(
        self, mock_download_gguf, local_qwen3_config
    ):
        """Test _prepare_weights with repo_id:quant_type format."""
        load_config = LoadConfig(load_format="gguf")
        loader = GGUFModelLoader(load_config)

        mock_download_gguf.return_value = "/downloaded/model-IQ1_S.gguf"

        model_config = ModelConfig(
            model="vllm-project/gguf-test:IQ1_S",
            hf_config_path=local_qwen3_config,
            revision="test-revision",
            tokenizer=local_qwen3_config,
            tokenizer_mode="skip",
        )
        result = loader._prepare_weights(model_config)
        # The actual result will be the downloaded file path from mock
        assert result == "/downloaded/model-IQ1_S.gguf"
        mock_download_gguf.assert_called_once_with(
            "vllm-project/gguf-test",
            "IQ1_S",
            cache_dir=None,
            revision="test-revision",
            ignore_patterns=["original/**/*"],
        )

    def test_prepare_weights_invalid_format(self, local_qwen3_config):
        """Test _prepare_weights with invalid format."""
        load_config = LoadConfig(load_format="gguf")
        loader = GGUFModelLoader(load_config)

        model_config = ModelConfig(
            model="invalid-format",
            hf_config_path=local_qwen3_config,
            tokenizer=local_qwen3_config,
            tokenizer_mode="skip",
        )
        with pytest.raises(ValueError, match="Unrecognised GGUF reference"):
            loader._prepare_weights(model_config)
