# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext

import torch.nn as nn

from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if (
            self.draft_model_config.hf_config.model_type == "qwen4_exp_mtp"
            and self.vllm_config.parallel_config.world_size == 1
            and self.vllm_config.parallel_config.data_parallel_size == 1
            and self.vllm_config.model_config.original_max_model_len == -1
            and self.scheduler_config.auto_prefill_chunk_size
            and self.max_num_reqs == 1
            and hasattr(target_model, "resize_forward_buffers")
            and hasattr(target_model, "get_mtp_target_hidden_states")
        ):
            # The target writes every row before proposing. Draft steps can
            # reuse the same tensor, including after its in-place resize.
            target_hidden = target_model.get_mtp_target_hidden_states()
            if (
                target_hidden is not None
                and target_hidden.shape == self.hidden_states.shape
                and target_hidden.dtype == self.dtype
                and target_hidden.device == self.hidden_states.device
            ):
                self.hidden_states = target_hidden
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.use_local_argmax_reduction is None
            and not self.use_draft_logits
            and not self.use_acceptance_estimator
        ):
            self.use_local_argmax_reduction = getattr(
                draft_model, "prefer_local_argmax_reduction", False
            )
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs=None,
        skip_sample: bool = False,
    ) -> None:
        cache_only = (
            skip_sample
            and cudagraph_runtime_mode == CUDAGraphMode.NONE
            and mm_inputs is None
            and self.pcp_manager is None
            and hasattr(self.model.model, "cache_only_prefill")
        )
        ctx = self.model.model.cache_only_prefill() if cache_only else nullcontext()
        with ctx:
            super()._prefill(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                mm_inputs=mm_inputs,
                skip_sample=skip_sample,
            )
