# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`get_top_tokens` on the Qwen4Exp MTP drafter.

The speculator opts into `use_local_argmax_reduction` by probing the draft
model for `get_top_tokens`, and expects it to select the greedy draft token
the full-vocabulary argmax would.
"""

from types import SimpleNamespace

import torch

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP

# Not a multiple of 64, so every shard ends with padded vocabulary entries.
VOCAB_SIZE = 300
HIDDEN_SIZE = 64


@torch.inference_mode()
def test_get_top_tokens_matches_full_argmax(default_vllm_config, dist_init):
    torch.manual_seed(11)
    lm_head = ParallelLMHead(
        VOCAB_SIZE, HIDDEN_SIZE, params_dtype=torch.float16
    ).cuda()
    lm_head.weight.normal_()
    # Padded entries would win without the vocabulary mask.
    lm_head.weight[VOCAB_SIZE:].fill_(100)
    assert lm_head.shard_indices.num_org_vocab_padding > 0
    predictor = SimpleNamespace(
        lm_head=lm_head, logits_processor=LogitsProcessor(VOCAB_SIZE)
    )

    hidden_states = torch.randn(4, HIDDEN_SIZE, device="cuda", dtype=torch.float16)
    logits = Qwen4ExpMTP.compute_logits(predictor, hidden_states)
    top = Qwen4ExpMTP.get_top_tokens(predictor, hidden_states)

    assert top.dtype == torch.int64 and top.shape == (4,)
    assert (top < VOCAB_SIZE).all()
    selected = logits.gather(1, top.unsqueeze(1)).squeeze(1)
    torch.testing.assert_close(
        selected, logits.max(dim=-1).values, rtol=0, atol=0
    )
