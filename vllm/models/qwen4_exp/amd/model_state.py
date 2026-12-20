# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state for Qwen4Exp PLE inputs."""

import gc
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
import torch.nn as nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.model_executor.layers.quantization.gguf_moe_expert_cache import (
    GGUFMoEExpertCache,
    get_gguf_expert_cache,
)
from vllm.model_executor.layers.quantization.gguf_moe_staging import (
    use_gfx906_gguf_expert_cache,
    use_gfx906_gguf_expert_graph,
)
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState

from ..common.qsa import Qwen4ExpQSAMetadata
from ..nvidia.ngram_embedding import (
    Qwen4ExpPLEHostStagedEmbedding,
    stage_host_rows,
)
from .ple_layer import Qwen4ExpNGramEmbedding
from .qsa import Qwen4ExpQSAAttention


class Qwen4ExpModelState(MambaHybridModelState):
    """Add rollback-safe PLE n-gram context to the model inputs."""

    _gguf_graph_cache: GGUFMoEExpertCache | None

    def supports_prefill_forward_split(self) -> bool:
        return self._supports_mamba_prefill_forward_split()

    def fullgraph_capture_context(
        self, mode: CUDAGraphMode
    ) -> AbstractContextManager[None]:
        if (
            mode == CUDAGraphMode.FULL_DECODE_ONLY
            and use_gfx906_gguf_expert_cache(self.vllm_config)
            and use_gfx906_gguf_expert_graph(self.vllm_config)
        ):
            self._gguf_graph_cache = get_gguf_expert_cache(self.device)
            return self._gguf_graph_cache.capture_decode()
        self._gguf_graph_cache = None
        return nullcontext()

    def prepare_fullgraph_replay(self, num_tokens: int) -> None:
        if self._gguf_graph_cache is not None:
            self._gguf_graph_cache.prepare_graph_replay(num_tokens)

    def trim_rope_cache(self, max_model_len: int) -> None:
        compilation_config = self.vllm_config.compilation_config
        # A synthetic warmup or graph can exceed the live per-request context.
        max_position = (
            max(
                max_model_len,
                compilation_config.max_cudagraph_capture_size or 0,
                self.scheduler_config.max_num_forward_tokens or self.max_num_tokens,
            )
            + self.vllm_config.num_speculative_tokens
        )
        trimmed: dict[RotaryEmbedding, RotaryEmbedding] = {}
        for layer in compilation_config.static_forward_context.values():
            if isinstance(layer, Qwen4ExpQSAAttention):
                layer.trim_rope_cache(max_position, trimmed)
        trimmed.clear()
        # RoPE custom ops store a bound dispatch method, which forms a cycle.
        gc.collect()

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self._gguf_graph_cache = None
        config = self.model_config.hf_text_config
        self.uses_ngram_embedding = bool(config.ple_layer_ids)
        if not self.uses_ngram_embedding:
            self.ngram_context_len = 0
            self.ngram_eos_token_id = 0
            return

        self.ngram_context_len = int(config.ngram_size) - 1
        if self.ngram_context_len <= 0:
            raise ValueError("N-gram embedding requires context length >= 1.")
        self.ngram_eos_token_id = int(
            getattr(config, "ple_eos_token_id", config.eos_token_id)
        )
        # PLE runs inside captured regions, so these buffers keep a fixed shape
        # and address as the active request count changes between replays.
        self.ngram_context = torch.full(
            (self.max_num_reqs, self.ngram_context_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.ngram_context_offsets = torch.arange(
            -self.ngram_context_len,
            0,
            dtype=torch.int64,
            device=self.device,
        )
        self.ple_query_start_loc = torch.zeros(
            self.max_num_reqs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.host_staged_modules = [
            (module, module.ngram_embedding)
            for module in model.modules()
            if isinstance(module, Qwen4ExpNGramEmbedding)
            and isinstance(module.ngram_embedding, Qwen4ExpPLEHostStagedEmbedding)
        ]

    def _prepare_ngram_context(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context

        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens.gpu[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
        valid_tokens = token_indices >= 0
        token_indices.clamp_min_(0)
        context_tokens = req_states.all_token_ids.gpu[
            request_indices.unsqueeze(1), token_indices
        ]
        context[:num_reqs].copy_(
            torch.where(
                valid_tokens,
                context_tokens,
                context_tokens.new_full((), self.ngram_eos_token_id),
            )
        )
        return context

    def prepare_attn(
        self, input_batch: InputBatch, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        metadata = super().prepare_attn(input_batch, *args, **kwargs)
        if (
            input_batch.has_prefill
            and self.supports_mm_inputs
            and self.cache_config.cache_dtype == "int8_per_token_head"
            and self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and input_batch.num_reqs == 1
            and input_batch.num_computed_tokens_np[0] == 0
            and input_batch.num_tokens == input_batch.prefill_len_np[0]
            and input_batch.pcp is None
            and input_batch.dcp_local_seq_lens is None
        ):
            features = self.encoder_cache.mm_features.get(input_batch.req_ids[0], ())
            # Never publish a text-only prefix computed at visual precision.
            # A visual token in the first block binds its key to the media.
            first_block = self.cache_config.hash_block_size or 0
            if any(
                feature.modality in ("image", "video")
                and (
                    not self.prefix_caching or feature.mm_position.offset < first_block
                )
                for feature in features
            ):
                for layer_metadata in metadata.values():
                    if isinstance(layer_metadata, Qwen4ExpQSAMetadata):
                        layer_metadata.is_mm_prefill = True
        return metadata

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if not self.uses_ngram_embedding:
            return model_inputs

        num_reqs_padded = input_batch.num_reqs_after_padding
        buffer = self.ple_query_start_loc
        query_start_loc = buffer[: num_reqs_padded + 1]
        query_start_loc.copy_(input_batch.query_start_loc[: num_reqs_padded + 1])
        # Unused capacity must be zero-length requests; the replay searches the
        # whole buffer at the request count it was captured with.
        buffer[num_reqs_padded + 1 :].fill_(input_batch.num_tokens)
        ngram_context = self._prepare_ngram_context(input_batch, req_states)
        if self.host_staged_modules:
            stage_host_rows(
                self.host_staged_modules,
                input_batch.input_ids,
                query_start_loc,
                ngram_context,
            )
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs

    def prepare_dummy_inputs(
        self,
        num_reqs: int,
        num_tokens: int,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if not self.uses_ngram_embedding:
            return model_inputs

        buffer = self.ple_query_start_loc
        query_start_loc = buffer[: num_reqs + 1]
        query_start_loc[0] = 0
        tokens_per_req, num_extra_tokens = divmod(num_tokens, num_reqs)
        query_lens = torch.full(
            (num_reqs,),
            tokens_per_req,
            dtype=query_start_loc.dtype,
            device=query_start_loc.device,
        )
        if num_extra_tokens > 0:
            query_lens[-num_extra_tokens:] += 1
        torch.cumsum(query_lens, dim=0, out=query_start_loc[1:])
        buffer[num_reqs + 1 :].fill_(num_tokens)

        ngram_context = self.ngram_context
        ngram_context.fill_(self.ngram_eos_token_id)
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs


__all__ = ["Qwen4ExpModelState"]
