# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp MTP (Multi-Token Predictor) model.

The MTP draft model reuses the Qwen4Exp backbone (PLE/HC/MoE) but:
  - drops all multi-modal handling (text-only),
  - forces PLE off while keeping the main model's HC stream count,
  - fuses the backbone hidden and the new-token embedding via
    `residual_linear_shared` (fc_embedding + shared fc_hidden) instead of
    the `Linear(2H, H)` + repeat used by other MTP variants,
  - emits TWO hidden streams per step (scheme A): a single stream [T, H]
    (final-mixer collapsed, fed to the LM head) and a pre-final-mixer
    multi stream [T, hc_count*H] (fed to the next draft step).
"""

from collections.abc import Iterable

import regex as re
import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, replace, set_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    SupportsHCSP,
    SupportsPP,
    SupportsReplaySSM,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.platforms.rocm import on_gfx906
from vllm.sequence import IntermediateTensors

from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .model import (
    _EXTRA_WEIGHTS_MAPPER,
    _QWEN4_EXP_IGNORED_MISSING_SUFFIXES,
    Qwen4ExpDecoderLayer,
    Qwen4ExpMixtureOfExperts,
    Qwen4ExpSparseMoeBlock,
)
from .ops.sequence_parallel import sp_gather_tokens, sp_shard

logger = init_logger(__name__)


def _remap_ignored_layers(
    ignored_layers: list[str],
    mtp_start_layer_idx: int,
) -> list[str]:
    remapped: list[str] = []
    for name in ignored_layers:
        if name.startswith("mtp."):
            new_name = re.sub(
                r"(?<=\.layers\.)\d+",
                lambda m: str(mtp_start_layer_idx + int(m.group(0))),
                name,
            )
            remapped.append(new_name)
        else:
            remapped.append(name)
    return remapped


def _remap_quantized_layers(
    quantized_layers: dict[str, dict],
    mtp_start_layer_idx: int,
) -> dict[str, dict]:
    """Map checkpoint MTP layer indices to standalone draft indices."""
    return {
        _remap_ignored_layers([name], mtp_start_layer_idx)[0]: layer_info
        for name, layer_info in quantized_layers.items()
    }


def _remap_gguf_unquantized_modules(
    modules: list[str],
    mtp_start_layer_idx: int,
) -> list[str]:
    mapper = WeightsMapper(
        orig_to_new_prefix={"model.embed_tokens": "mtp.embed_tokens"}
    )
    return _remap_ignored_layers(mapper.apply_list(modules), mtp_start_layer_idx)


def _remap_mtp_weight_name(name: str) -> str | None:
    """Map Qwen4Exp checkpoint paths into the standalone draft model."""
    for checkpoint_prefix in (
        "model.language_model.",
        "language_model.",
    ):
        if name.startswith(checkpoint_prefix):
            name = name.removeprefix(checkpoint_prefix)
            break

    if name.startswith("embed_tokens."):
        name = f"model.{name}"
    if name.startswith("model.mtp."):
        name = name.removeprefix("model.")
    if name.startswith("mtp.shared_head.head."):
        return name.replace("mtp.shared_head.head.", "lm_head.", 1)
    if name.startswith("model.shared_head.head."):
        return name.replace("model.shared_head.head.", "lm_head.", 1)
    if name.startswith("shared_head.head."):
        return name.replace("shared_head.head.", "lm_head.", 1)
    if name.startswith("model.lm_head."):
        return name.removeprefix("model.")
    if name.startswith("mtp."):
        return name.replace("mtp.", "model.", 1)
    if name.startswith("model.embed_tokens.") or name.startswith("lm_head."):
        return name
    return None


def _make_draft_vllm_config(
    vllm_config: VllmConfig,
    mtp_start_layer_idx: int,
    num_mtp_layers: int,
) -> VllmConfig:
    """Ensure that the draft model config is set in the vLLM config."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.draft_model_config is None:
        raise ValueError("speculative_config.draft_model_config must be set")

    draft_model_config = speculative_config.draft_model_config
    if draft_model_config.quantization == "gguf":
        from vllm.model_executor.layers.quantization.gguf import GGUFConfig

        # GGUFModelLoader already resolved this checkpoint's tensor types.
        draft_quant_config = vllm_config.quant_config
        assert isinstance(draft_quant_config, GGUFConfig)
        draft_quant_config.unquantized_modules = _remap_gguf_unquantized_modules(
            draft_quant_config.unquantized_modules, mtp_start_layer_idx
        )
        draft_quant_config.shared_expert_blocks = {
            mtp_start_layer_idx + index: block
            for index, block in draft_quant_config.shared_expert_blocks.items()
        }
    else:
        draft_quant_config = get_draft_quant_config(vllm_config)

    # inject packed and ignored modules to the quantization config of draft model
    if draft_quant_config is not None:
        configure_quant_config(draft_quant_config, Qwen4ExpMTP)
        ignored_layers = getattr(draft_quant_config, "ignored_layers", None)
        if ignored_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "ignored_layers",
                _remap_ignored_layers(ignored_layers, mtp_start_layer_idx),
            )
        exclude_modules = getattr(draft_quant_config, "exclude_modules", None)
        if exclude_modules:
            setattr(  # noqa: B010
                draft_quant_config,
                "exclude_modules",
                _remap_ignored_layers(exclude_modules, mtp_start_layer_idx),
            )
        quantized_layers = getattr(draft_quant_config, "quantized_layers", None)
        if quantized_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "quantized_layers",
                _remap_quantized_layers(quantized_layers, mtp_start_layer_idx),
            )
        if draft_quant_config.get_name() in ("quark", "compressed-tensors"):
            draft_quant_config.apply_vllm_mapper(
                WeightsMapper(
                    orig_to_new_prefix={
                        f"mtp.layers.{i}.": f"mtp.layers.{mtp_start_layer_idx + i}."
                        for i in range(num_mtp_layers)
                    }
                )
            )

    draft_vllm_config = replace(
        vllm_config,
        model_config=draft_model_config,
    )
    # VllmConfig post-init derives the target quant config, so restore the
    # independently resolved draft quant config after replacement.
    draft_vllm_config.quant_config = draft_quant_config
    return draft_vllm_config


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    },
    enable_if=lambda config: on_gfx906(),
)
class Qwen4ExpMultiTokenPredictor(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

        spec_config = vllm_config.speculative_config
        if spec_config is None or spec_config.draft_model_config is None:
            raise ValueError("speculative_config.draft_model_config must be set")
        model_config = spec_config.draft_model_config
        config: Qwen4ExpTextConfig = model_config.hf_text_config
        target_config = vllm_config.model_config.hf_text_config
        for name in ("hidden_size", "hc_count", "vocab_size"):
            if getattr(config, name) != getattr(target_config, name):
                raise ValueError(f"Qwen4Exp MTP draft and target must match on {name}")

        self.config = config
        # --monokernel full mode: the drafter's steps as launches (MonoDraft), built
        # at the first eager forward after load; False once refused
        kc = getattr(vllm_config, "kernel_config", None)
        self.mono = None if getattr(kc, "monokernel", False) else False
        self._vllm_config = vllm_config
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.vocab_size = config.vocab_size

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)
        if self.num_mtp_layers < 1:
            raise ValueError("The Qwen4Exp draft checkpoint contains no MTP blocks")

        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count

        self.draft_vllm_config = _make_draft_vllm_config(
            vllm_config, self.mtp_start_layer_idx, self.num_mtp_layers
        )
        with set_current_vllm_config(self.draft_vllm_config, prefix=prefix):
            draft_config = self.draft_vllm_config.model_config
            self.embed_tokens: VocabParallelEmbedding | None = None
            if (
                draft_config.quantization == "gguf"
                and draft_config.model != vllm_config.model_config.model
            ):
                self.embed_tokens = VocabParallelEmbedding(
                    self.vocab_size,
                    self.hidden_size,
                    quant_config=self.draft_vllm_config.quant_config,
                    prefix=maybe_prefix(prefix, "embed_tokens"),
                )
            self.eh_proj = ColumnParallelLinear(
                self.hidden_size * 2,
                self.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=True,
                quant_config=self.draft_vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "eh_proj"),
            )
            self.layers = nn.ModuleList(
                Qwen4ExpDecoderLayer(
                    self.draft_vllm_config,
                    layer_type="indexed_attention",
                    prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + idx}",
                )
                for idx in range(self.num_mtp_layers)
            )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        # HC final mixer collapses the multi stream into [T, H] for the LM head.
        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=model_config.dtype,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = GatedResidual(
            hc_config,
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size * self.hc_count
        )

    def _iter_qsa_attentions(self):
        """Yield MTP attention modules that own a QSA indexer."""
        for layer in self.layers:
            attention = getattr(layer, "self_attn", None)
            if (
                attention is not None
                and getattr(attention, "indexer", None) is not None
            ):
                yield attention

    def set_skip_topk(self, skip: bool) -> None:
        """Select on MTP step 0 and reuse its QSA indices on later steps."""
        for attention in self._iter_qsa_attentions():
            attention.indexer.skip_topk = skip

    def cache_only_prefill(self):
        """Exit after KV and index writes when a prefill chunk samples no drafts."""
        from contextlib import contextmanager

        from .qsa import _CacheOnlyPrefillComplete

        @contextmanager
        def _guard():
            attentions = (
                list(self._iter_qsa_attentions()) if len(self.layers) == 1 else []
            )
            if len(attentions) != 1 or not attentions[0].use_fused_qsa_prepare:
                yield
                return
            attention = attentions[0]
            prev_skip = attention.indexer.skip_topk
            attention._cache_only_prefill = True
            attention.indexer.skip_topk = True
            try:
                yield
            except _CacheOnlyPrefillComplete:
                pass
            finally:
                attention._cache_only_prefill = False
                attention.indexer.skip_topk = prev_skip

        return _guard()

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        """Read attention only for rows the speculator may sample or recycle."""
        if on_gfx906():
            for attention in self._iter_qsa_attentions():
                attention.impl.draft_rows = rows

    def compact_topk_indices(self, row_indices: torch.Tensor) -> None:
        """Keep each request's target-aligned step-0 sparse-index row."""
        num_rows = row_indices.numel()
        for attention in self._iter_qsa_attentions():
            buffer = attention.topk_indices_buffer
            selected = buffer.index_select(0, row_indices)
            buffer[:num_rows].copy_(selected)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None, (
            "embed_tokens must be shared from the target model before inference"
        )
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hc_count = self.hc_count
        hidden_size = self.hidden_size

        assert hidden_states is not None
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        # Normalize the embedding and every HC hidden branch separately.
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)

        # Keep the token axis while packing the HC streams for normalization.
        num_tokens = hidden_states.shape[0]
        hidden_states = self.pre_fc_norm_hidden(hidden_states.flatten(1)).view(
            num_tokens, hc_count, hidden_size
        )
        expanded_embedding = inputs_embeds.unsqueeze(-2).expand(-1, hc_count, -1)
        eh_input = torch.cat([expanded_embedding, hidden_states], dim=-1)
        hidden_states, _ = self.eh_proj(eh_input.flatten(0, 1))
        hidden_states = hidden_states.reshape(num_tokens, hc_count * hidden_size)

        current_step_idx = spec_step_idx % self.num_mtp_layers
        full_num_tokens = positions.shape[-1]
        if self.use_hc_sequence_parallel:
            hidden_states = sp_shard(hidden_states)
        layer = self.layers[current_step_idx]
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=None,
            prev_injection=None,
            positions=positions,
            input_ids=None,
            query_start_loc=None,
            ngram_context=None,
        )
        # Keep both:
        #   (A) sample_hidden_states [T, H]  -> single stream for the LM head
        #   (B) multi_hidden [T, hc_count*H] -> pre-final-mixer multi stream
        #       for the next draft step (zero extra compute, just kept).
        multi_hidden, sample_hidden_states, _ = (
            self.hyper_connection_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        )
        if self.use_hc_sequence_parallel:
            # Gather both outputs together, then restore their contiguous layouts.
            packed_hidden_states = torch.cat(
                [sample_hidden_states, multi_hidden], dim=-1
            )
            packed_hidden_states = sp_gather_tokens(
                packed_hidden_states, full_num_tokens
            )
            sample_hidden_states, multi_hidden = packed_hidden_states.split(
                [hidden_size, hc_count * hidden_size], dim=-1
            )
            sample_hidden_states = sample_hidden_states.contiguous()
            multi_hidden = multi_hidden.contiguous()
        return sample_hidden_states, multi_hidden

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    },
    enable_if=lambda config: on_gfx906(),
)
class Qwen4ExpMTP(
    nn.Module,
    SupportsHCSP,
    SupportsPP,
    SupportsReplaySSM,
    Qwen4ExpMixtureOfExperts,
):
    # The MTP layer has no recurrent state; ReplaySSM applies to the target
    # model, whose config the draft config re-validates.

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        self.vllm_config = vllm_config

        super().__init__()
        self.model = Qwen4ExpMultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "mtp"),
        )
        config = self.config = self.model.config
        draft_vllm_config = self.model.draft_vllm_config
        self.quant_config = draft_vllm_config.quant_config
        draft_model_config = draft_vllm_config.model_config
        self._standalone_gguf = (
            draft_model_config.quantization == "gguf"
            and draft_model_config.model != vllm_config.model_config.model
        )

        # Installed from the target by `load_eagle_model`.
        self.lm_head: ParallelLMHead | None = None
        if self._standalone_gguf:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                with set_current_vllm_config(draft_vllm_config, prefix=prefix):
                    self.lm_head = ParallelLMHead(
                        config.vocab_size,
                        config.hidden_size,
                        quant_config=self.quant_config,
                        prefix=maybe_prefix(prefix, "lm_head"),
                    )

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, draft_vllm_config.model_config.dtype)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def resize_forward_buffers(self, num_rows: int) -> None:
        for attention in self.model._iter_qsa_attentions():
            buffer = attention.topk_indices_buffer
            if buffer.size(0) != num_rows:
                buffer.set_(buffer.new_empty((num_rows, buffer.size(1))))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        assert self.lm_head is not None, (
            "lm_head must be shared from the target model before inference"
        )
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        # Greedy drafting through the same head without gathering the full
        # vocabulary across tensor parallel ranks.
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    @classmethod
    def is_unused_checkpoint_weight(cls, name: str) -> bool:
        # lm_head and embed_tokens are shared from the target model.
        remapped_name = _remap_mtp_weight_name(name)
        return remapped_name is None or remapped_name.startswith(
            ("lm_head.", "model.embed_tokens.")
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remap_weight_names():
            for name, weight in weights:
                remapped = _remap_mtp_weight_name(name)
                if remapped is not None and (
                    self._standalone_gguf or not self.is_unused_checkpoint_weight(name)
                ):
                    yield remapped, weight

        mapper = WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(remap_weight_names(), mapper=mapper)
        if self._standalone_gguf:
            self.has_own_embed_tokens = any(
                name.startswith("model.embed_tokens.") for name in loaded
            )
            self.has_own_lm_head = (
                self.has_own_embed_tokens
                if self.lm_head is self.model.embed_tokens
                else any(name.startswith("lm_head.") for name in loaded)
            )
        return loaded


__all__ = ["Qwen4ExpMTP", "Qwen4ExpMultiTokenPredictor"]


_stock_call = Qwen4ExpMTP.__call__


def _mono_call(self, *args, **kwargs):
    """--monokernel: a planned draft step runs the launches; every other step the
    stock drafter."""
    pred = self.model
    if pred.mono is False:
        return _stock_call(self, *args, **kwargs)
    if pred.mono is None:
        if torch.cuda.is_current_stream_capturing():
            return _stock_call(self, *args, **kwargs)
        from .specialized_decode import runtime

        pred.mono = False
        try:
            pred.mono = runtime.MonoDraft(pred, pred._vllm_config)
        except ValueError as e:
            logger.warning("%s; the drafter runs unfused", e)
        if pred.mono is False:
            return _stock_call(self, *args, **kwargs)
    names = ("input_ids", "positions", "hidden_states", "intermediate_tensors")
    a = dict(zip(names, args)) | kwargs
    if a.get("intermediate_tensors") is None and a.get("inputs_embeds") is None:
        step = pred.mono.plan(
            a["positions"], a.get("input_ids"), a.get("hidden_states")
        )
        if step is not None:
            return pred.mono.forward(step, a["hidden_states"])
    return _stock_call(self, *args, **kwargs)


Qwen4ExpMTP.__call__ = _mono_call
