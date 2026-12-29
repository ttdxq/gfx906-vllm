# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generic GGUF weights adapter backed by gguf-py tensor-name tables."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .base import BaseGGUFWeightsAdapter, GGUFWeight, build_name_map_via_gguf_py

if TYPE_CHECKING:
    from vllm.config import ModelConfig


_GGUF_ARCH_NAMES = {
    "cohere": "command-r",
    "mistral": "llama",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "qwen2_moe": "qwen2moe",
    "qwen3_moe": "qwen3moe",
    "minimax_m2": "minimax-m2",
}


def _minimax_checkpoint_name(name: str) -> str:
    # Transformers renamed the MoE block but vLLM uses the checkpoint names.
    return name.replace(".mlp.", ".block_sparse_moe.")


class GenericGGUFWeightsAdapter(BaseGGUFWeightsAdapter):
    """Map names via gguf-py, including stacked MoE projections."""

    @classmethod
    def matches(cls, model_config: ModelConfig) -> bool:
        return True

    def build_name_map(self, model_config: ModelConfig) -> dict[str, str]:
        config = model_config.hf_config
        arch = _GGUF_ARCH_NAMES.get(config.model_type, config.model_type)
        names: dict[str, str] = {}
        if arch in (
            "olmoe",
            "mellum",
            "deepseek2",
            "qwen2moe",
            "qwen3moe",
            "minimax-m2",
        ):
            minimax = arch == "minimax-m2"
            block = "block_sparse_moe" if minimax else "mlp"
            for idx in range(config.num_hidden_layers):
                prefix = f"model.layers.{idx}.{block}"
                if minimax:
                    names[f"blk.{idx}.exp_probs_b.bias"] = (
                        f"{prefix}.e_score_correction_bias"
                    )
                elif arch == "deepseek2":
                    names[f"blk.{idx}.exp_probs_b.bias"] = (
                        f"{prefix}.gate.e_score_correction_bias"
                    )
                for proj, w in (("gate", "w1"), ("down", "w2"), ("up", "w3")):
                    leaf = w if minimax else f"{proj}_proj"
                    names[f"blk.{idx}.ffn_{proj}_exps.weight"] = (
                        f"{prefix}.experts.0.{leaf}.weight"
                    )

        return build_name_map_via_gguf_py(
            model_config,
            gguf_model_type=arch,
            name_map=names,
            checkpoint_name=_minimax_checkpoint_name if arch == "minimax-m2" else None,
        )

    def transform_weights(
        self, weights: Iterable[GGUFWeight], model_config: ModelConfig
    ) -> Iterable[GGUFWeight]:
        text = model_config.hf_config.get_text_config()
        if text.model_type in ("llama", "mistral"):
            # Restore NeoX RoPE order before TP slicing. Move entire rows,
            # keeping each packed quantization block intact.
            heads = {
                "q_proj": text.num_attention_heads,
                "k_proj": text.num_key_value_heads,
            }
            for name, weight in weights:
                if name.endswith((".weight", ".qweight", ".bias")):
                    proj = name.split(".")[-2]
                    if proj in heads:
                        weight = (
                            weight.unflatten(0, (heads[proj], -1, 2))
                            .transpose(1, 2)
                            .flatten(0, 2)
                        )
                yield name, weight
        elif text.model_type == "gpt2":
            # GPT2Model transposes dense Conv1D weights on load. Packed
            # .qweight tensors already bypass that conversion.
            for name, weight in weights:
                if name.endswith((".c_attn.weight", ".c_proj.weight", ".c_fc.weight")):
                    weight = weight.t()
                yield name, weight
        else:
            yield from weights
