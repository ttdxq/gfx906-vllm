# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from .base import (
    BaseGGUFWeightsAdapter,
    GGUFWeight,
    build_name_map_via_gguf_py,
    get_mmproj_file,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig


class Gemma3GGUFAdapter(BaseGGUFWeightsAdapter):
    @classmethod
    def matches(cls, model_config: ModelConfig) -> bool:
        return model_config.hf_config.model_type in ("gemma3", "gemma3_text")

    def build_name_map(self, model_config: ModelConfig) -> dict[str, str]:
        # Use the text-only model for both layouts. HF's SigLIP names and
        # pooling head differ across versions.
        names = build_name_map_via_gguf_py(
            model_config,
            gguf_model_type="gemma3",
            dummy_config_override=lambda config, _: config.get_text_config(),
        )
        if get_mmproj_file(model_config) is None:
            return names

        names = {key: f"language_model.{name}" for key, name in names.items()}
        tower = "vision_tower.vision_model"
        names["mm.input_projection.weight"] = (
            "multi_modal_projector.mm_input_projection_weight"
        )
        names["mm.soft_emb_norm.weight"] = (
            "multi_modal_projector.mm_soft_emb_norm.weight"
        )
        names["v.position_embd.weight"] = (
            f"{tower}.embeddings.position_embedding.weight"
        )
        for suffix in ("weight", "bias"):
            names[f"v.patch_embd.{suffix}"] = (
                f"{tower}.embeddings.patch_embedding.{suffix}"
            )
            names[f"v.post_ln.{suffix}"] = f"{tower}.post_layernorm.{suffix}"
            for idx in range(model_config.hf_config.vision_config.num_hidden_layers):
                for src, dst in (
                    ("ln1", "layer_norm1"),
                    ("ln2", "layer_norm2"),
                    ("attn_q", "self_attn.q_proj"),
                    ("attn_k", "self_attn.k_proj"),
                    ("attn_v", "self_attn.v_proj"),
                    ("attn_out", "self_attn.out_proj"),
                    ("ffn_down", "mlp.fc1"),
                    ("ffn_up", "mlp.fc2"),
                ):
                    names[f"v.blk.{idx}.{src}.{suffix}"] = (
                        f"{tower}.encoder.layers.{idx}.{dst}.{suffix}"
                    )
        return names

    def transform_weights(
        self, weights: Iterable[GGUFWeight], model_config: ModelConfig
    ) -> Iterable[GGUFWeight]:
        # GGUF stores the effective scale, while GemmaRMSNorm adds one.
        for name, weight in weights:
            if name.endswith("norm.weight") and not name.startswith("vision_tower."):
                weight = weight - 1
            yield name, weight

    def transform_mmproj_weights(
        self,
        weights: Iterable[GGUFWeight],
        model_config: ModelConfig,
        gguf_to_hf_name_map: dict[str, str],
        mmproj_file: Path,
    ) -> Iterable[GGUFWeight]:
        # The projector uses GemmaRMSNorm, but SigLIP uses ordinary LayerNorm.
        yield from self.transform_weights(weights, model_config)
