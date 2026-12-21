# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.prefill_budget import PrefillSample, tune_prefill_probe


def test_prefill_probe_preserves_expert_coverage_when_rates_are_close():
    rates = {4096: (650.0, 0.90), 8192: (770.0, 0.94), 16384: (915.0, 0.70)}

    def profile(tokens):
        return [1 << 40], [1 << 40]

    def sample(tokens, _available):
        rate, coverage = rates[tokens]
        return [PrefillSample(tokens, tokens / rate, coverage, tokens / rate)]

    selected, _, _ = tune_prefill_probe(
        8192,
        [16384, 8192, 4096],
        [1 << 40],
        [1 << 40],
        profile,
        sample,
        score_expert_cache=True,
    )

    assert selected == 8192
