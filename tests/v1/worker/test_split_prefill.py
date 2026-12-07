# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states import mamba_hybrid
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "start,end,block_size,cap,expected_chunks,expected_copies",
    [
        pytest.param(
            0,
            12000,
            576,
            8192,
            [(0, 8064, 12000), (8064, 3936, None)],
            [None],
            id="backend-exports-final-checkpoint",
        ),
        pytest.param(
            0,
            33,
            16,
            32,
            [(0, 32, 33), (32, 1, 33)],
            [1],
            id="checkpoints-at-boundary-with-single-token-tail",
        ),
        pytest.param(
            0,
            34,
            16,
            6,
            [
                (0, 6, 34),
                (6, 6, 34),
                (12, 4, 34),
                (16, 6, 34),
                (22, 6, 34),
                (28, 4, 34),
                (32, 2, 34),
            ],
            [None, None, None, None, None, 1],
            id="forward-limit-below-block-size",
        ),
        pytest.param(
            5,
            30,
            8,
            10,
            [(5, 3, 30), (8, 8, 30), (16, 8, 30), (24, 6, 30)],
            [None, None, None],
            id="mid-block-resume-preserves-original-checkpoint-eligibility",
        ),
    ],
)
def test_split_prefill_keeps_logical_mamba_checkpoint_and_encoder_inputs(
    monkeypatch, start, end, block_size, cap, expected_chunks, expected_copies
):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.supports_prefill_forward_split = Mock(return_value=True)
    state = MambaHybridModelState.__new__(MambaHybridModelState)
    state.prefix_caching = True
    state.cache_config = SimpleNamespace(
        block_size=block_size,
        mamba_block_size=block_size,
        hash_block_size=block_size,
        cache_hit_alignment_tokens=block_size,
    )
    state.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=1)
    monkeypatch.setattr(
        mamba_hybrid, "get_kv_cache_checkpoint_alignment", lambda config: block_size
    )
    runner.model_state = state
    runner.req_states = SimpleNamespace(
        req_id_to_index={"req": 0},
        num_computed_tokens_np=np.array([start]),
        num_computed_prefill_tokens=np.array([start]),
        prefill_len=SimpleNamespace(np=np.array([end])),
        prompt_len=SimpleNamespace(np=np.array([end])),
    )
    runner.prompt_logprobs_worker = SimpleNamespace(
        uses_prompt_logprobs=[False], token_id_scores={}
    )
    runner.observability_config = SimpleNamespace(cudagraph_metrics=False)
    output = SchedulerOutput.make_empty()
    output.total_num_scheduled_tokens = end - start
    output.num_scheduled_tokens = {"req": end - start}
    output.scheduled_encoder_inputs = {"req": [0]}
    calls = []

    def execute(chunk, *, logical_prefill_end):
        calls.append(
            (
                int(runner.req_states.num_computed_prefill_tokens[0]),
                chunk.total_num_scheduled_tokens,
                logical_prefill_end,
                chunk.scheduled_encoder_inputs,
            )
        )

    runner._execute_model_forward = execute
    runner._advance_split_prefill = Mock()
    runner._execute_split_prefill(output, max_num_forward_tokens=cap)

    assert [call[:3] for call in calls] == expected_chunks
    assert [call[3] for call in calls] == [{"req": [0]}] + [{}] * (len(calls) - 1)
    assert [c.args[0] for c in runner._advance_split_prefill.call_args_list] == (
        expected_copies
    )
    assert output.num_scheduled_tokens == {"req": end - start}
    assert runner.req_states.num_computed_tokens_np.tolist() == [expected_chunks[-1][0]]


def test_intermediate_prefill_advances_mtp_without_sampling():
    runner = GPUModelRunner.__new__(GPUModelRunner)
    events = Mock()
    input_batch = SimpleNamespace(seq_lens=torch.tensor([6]), idx_mapping=object())
    hidden_states = torch.zeros((6, 4))
    runner.execute_model_state = SimpleNamespace(
        input_batch=input_batch,
        hidden_states=hidden_states,
        attn_metadata={},
        slot_mappings_by_layer={},
        aux_hidden_states=None,
    )
    runner.step_timing = Mock()
    runner.speculator = SimpleNamespace(supports_mm_inputs=True, propose=events.propose)
    runner.supports_mm_inputs = True
    mm_inputs = ([], torch.zeros(6, dtype=torch.bool))
    runner.model_state = SimpleNamespace(
        gather_mm_embeddings=Mock(return_value=mm_inputs),
        postprocess_state=events.postprocess_state,
    )
    runner.model = SimpleNamespace()
    runner.draft_context = nullcontext
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=object()),
            seeds=SimpleNamespace(gpu=object()),
        ),
    )
    runner.req_states = SimpleNamespace(
        last_sampled_tokens=object(), next_prefill_tokens=object()
    )
    runner.postprocess_num_computed_tokens = events.advance

    runner._advance_split_prefill(None)

    assert runner.execute_model_state is None
    assert [call[0] for call in events.mock_calls] == [
        "propose",
        "advance",
        "postprocess_state",
    ]
    assert events.propose.call_args.args[3] is hidden_states
    assert events.propose.call_args.args[5].tolist() == [0]
    assert events.propose.call_args.args[6].tolist() == [0]
    assert events.propose.call_args.kwargs == {
        "num_speculative_tokens": 0,
        "mm_inputs": mm_inputs,
    }
    runner.model_state.gather_mm_embeddings.assert_called_once_with(
        input_batch, draft_lookahead=1
    )
    events.advance.assert_called_once_with(input_batch)
    events.postprocess_state.assert_called_once_with(input_batch.idx_mapping, 0)


def test_graph_dispatch_respects_forward_limit():
    manager = Mock()
    manager.dispatch.return_value = BatchExecutionDescriptor(CUDAGraphMode.FULL, 16, 1)

    bounded, _ = dispatch_cg_and_sync_dp(
        manager, 1, 9, None, dp_size=1, dp_rank=0, max_num_tokens=12
    )
    assert bounded == BatchExecutionDescriptor(CUDAGraphMode.NONE, 9, 1)

    unbounded, _ = dispatch_cg_and_sync_dp(manager, 1, 9, None, dp_size=1, dp_rank=0)
    assert unbounded is manager.dispatch.return_value


def test_split_ple_uses_logical_slot_and_physical_query_length():
    device = torch.device("cpu")
    config = VllmConfig()
    config.cache_config.enable_prefix_caching = True
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    builder = PleShortConvAttentionMetadataBuilder(
        MambaSpec(block_size=16, shapes=((16, 64),), dtypes=(torch.float32,)),
        ["ple"],
        config,
        device,
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[24], query_lens=[8]), 16, device
    )
    common.block_table_tensor = torch.tensor([[5, 0, 7]], dtype=torch.int32)
    common.is_prefilling = torch.tensor([True])
    common.mamba_state_seq_lens = torch.tensor([40], dtype=torch.int32)

    metadata = builder.build(0, common)
    assert metadata.state_indices_tensor.tolist() == [7]
    assert metadata.seq_lens.tolist() == [24]
    assert metadata.query_start_loc_p.tolist() == [0, 8]
    assert metadata.has_initial_states_p.tolist() == [True]
