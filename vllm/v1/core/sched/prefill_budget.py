# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from statistics import median
from typing import NamedTuple

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.mem_constants import MiB_bytes

logger = init_logger(__name__)

# The dummy forward skips paged attention. Leave room for its long-context
# logits and the temporary buffers used by QSA and GDN with a live cache.
PREFILL_RUNTIME_HEADROOM = 512 * MiB_bytes

# Upper bound for driver scratch, collectives and lazily loaded code objects.
# Use the same allowance before loading weights and after worker warmup.
KV_CACHE_NON_TORCH_RESERVE_BYTES = (2 if current_platform.is_rocm() else 1) << 29

# A conservative admission check for the dummy forward, before KV is allocated.
# The measured peak of each admitted forward is used to size the cache.
_PROFILE_FIXED_BYTES = 512 * MiB_bytes
_PROFILE_BYTES_PER_TOKEN = 512 * 1024
_PREFILL_SCORE_TOLERANCE = 0.03
# Host-backed expert reads are paid on every decode step. Give their measured
# coverage enough weight to prevent a small prefill-rate gain from selecting a
# chunk that evicts most of the hot expert pool.
_PREFILL_EXPERT_COVERAGE_WEIGHT = 2.0


def estimate_prefill_probe_bytes(tokens: int) -> int:
    return _PROFILE_FIXED_BYTES + tokens * _PROFILE_BYTES_PER_TOKEN


def prefill_probe_sizes(
    max_num_batched_tokens: int,
    decode_batch_tokens: int,
    free_memory: int | None = None,
    *,
    reserved_memory: int = 0,
    split_forward: bool = False,
) -> list[int]:
    """Provide probe sizes with enough slots for a full decode batch."""
    minimum = min(max_num_batched_tokens, max(decode_batch_tokens, 256))
    if split_forward:
        candidates = {max_num_batched_tokens}
        tokens = minimum
        while tokens < max_num_batched_tokens:
            candidates.add(tokens)
            tokens *= 2
    else:
        candidates = {max_num_batched_tokens, 12288, 8192, 4096, 2048, 768, minimum}
    return [
        tokens
        for tokens in sorted(candidates, reverse=True)
        if minimum <= tokens <= max_num_batched_tokens
        and (
            free_memory is None
            or estimate_prefill_probe_bytes(tokens) <= free_memory - reserved_memory
        )
    ]


def next_prefill_probe(
    tokens: int, candidates: list[int], margins: list[int], workspaces: list[int]
) -> int | None:
    """Project one step up from a measured peak, within every rank's KV margin."""
    limit = min(
        tokens + tokens * max(0, margin) // max(1, workspace)
        for margin, workspace in zip(margins, workspaces, strict=True)
    )
    return next(
        (
            size
            for size in sorted(candidates)
            if tokens < size <= min(2 * tokens, limit)
        ),
        None,
    )


def prefill_trials_disagree(seconds: list[float]) -> bool:
    return max(seconds) > min(seconds) * (1 + _PREFILL_SCORE_TOLERANCE)


def select_prefill_probe(scores: dict[int, float]) -> int:
    """Prefer a smaller workspace among effectively tied scores."""
    threshold = (1 - _PREFILL_SCORE_TOLERANCE) * max(scores.values())
    return min(tokens for tokens, score in scores.items() if score >= threshold)


class PrefillSample(NamedTuple):
    workspace: int
    seconds: float
    coverage: float | None
    profile_seconds: float | None = None


def tune_prefill_probe(
    tokens: int,
    sizes: list[int],
    available: list[int],
    margins: list[int],
    profile: Callable[[int], tuple[list[int], list[int]]],
    sample: Callable[[int, list[int] | None], list[PrefillSample]],
    *,
    score_expert_cache: bool,
    stop_when_saturated: bool = False,
    full_context_bytes: list[int] | None = None,
) -> tuple[int, list[int], list[int]]:
    """Compare warmed rates starting at a probe measured to fit in memory."""
    smaller = (
        next((size for size in sizes if size < tokens), None)
        if score_expert_cache and not stop_when_saturated
        else None
    )
    # The preceding memory profile already measured the workspace at this size.
    if tokens == sizes[0] and smaller is None:
        return tokens, available, margins

    scores: dict[int, float] = {}
    rates: dict[int, float] = {}
    context_measurements: dict[int, tuple[float, float]] = {}

    def record_measurement(
        tokens: int, samples: list[PrefillSample], memory: list[int]
    ) -> None:
        def time_trial() -> float:
            return max(s.seconds for s in sample(tokens, None))

        # A memory probe can include compilation or allocator growth. Use
        # it to corroborate a warm run, never to score a candidate.
        trials = [max(s.seconds for s in samples)]
        if any(
            s.profile_seconds is None
            or prefill_trials_disagree([s.seconds, s.profile_seconds])
            for s in samples
        ):
            trials.append(time_trial())
            if prefill_trials_disagree(trials):
                trials.append(time_trial())
        rate = tokens / median(trials)
        logger.info(
            "Auto prefill warmed %d tokens at %.1f tokens/s (%s)",
            tokens,
            rate,
            "1 trial, profile matched" if len(trials) == 1 else f"{len(trials)} trials",
        )
        # Favor covering host reads when prefill throughput is close. Use
        # the most constrained rank that actually offloads experts.
        coverage = min(
            (s.coverage for s in samples if s.coverage is not None), default=0.0
        )
        weighted_rate = rate * (1 + _PREFILL_EXPERT_COVERAGE_WEIGHT * coverage)
        if score_expert_cache:
            logger.info(
                "Auto prefill with %d tokens can cover %.1f%% of "
                "sampled host expert reads (score %.1f)",
                tokens,
                100 * coverage,
                weighted_rate,
            )
        rates[tokens] = rate
        scores[tokens] = weighted_rate
        if full_context_bytes is not None:
            capacity = min(
                (
                    free / need
                    for free, need in zip(memory, full_context_bytes, strict=True)
                    if need
                ),
                default=1.0,
            )
            context_measurements[tokens] = rate, capacity

    while True:
        # Kernel dispatch and padding can make throughput nonmonotonic.
        samples = sample(tokens, available)
        peaks = [s.workspace for s in samples]
        larger = next_prefill_probe(tokens, sizes, margins, peaks)
        if not scores and larger is None and smaller is None:
            # The first sample supplies the peaks, but no ranking is needed.
            return tokens, available, margins
        record_measurement(tokens, samples, available)
        if (
            stop_when_saturated
            and len(context_measurements) > 1
            and all(capacity < 1 for _, capacity in context_measurements.values())
        ):
            rate, capacity = context_measurements[tokens]
            # The next doubling is useful only while its modest rate gain
            # pays for the KV capacity it displaces. Ignore small variations
            # in the measured score and preserve material throughput gains.
            if any(
                prev_rate >= rate * (1 - 2 * _PREFILL_SCORE_TOLERANCE)
                and capacity < prev_capacity * (1 - _PREFILL_SCORE_TOLERANCE)
                and scores[tokens] * capacity < scores[prev] * prev_capacity
                for prev, (prev_rate, prev_capacity) in context_measurements.items()
            ):
                break
        if (
            stop_when_saturated
            and len(scores) > 1
            and select_prefill_probe(scores) < tokens
        ):
            break
        if larger is None:
            break
        tokens = larger
        available, margins = profile(tokens)
        if min(margins) < 0:
            break
    if smaller is not None:
        # A smaller chunk may leave a larger expert pool.
        tokens = smaller
        available, margins = profile(tokens)
        if min(margins) >= 0:
            record_measurement(tokens, sample(tokens, available), available)
    if score_expert_cache:
        # Limit the prefill penalty from a high estimated expert hit rate.
        floor = 0.75 * max(rates.values())
        eligible = {n: score for n, score in scores.items() if rates[n] >= floor}
        best_tokens = select_prefill_probe(eligible)
    else:
        best_tokens = select_prefill_probe(scores)
    if context_measurements and all(
        capacity < 1 for _, capacity in context_measurements.values()
    ):
        # Compare relative throughput and capacity changes within the measured
        # throughput plateau. Leave throughput selection intact if the full
        # context already fits.
        peak_rate = max(rate for rate, _ in context_measurements.values())
        rate_floor = peak_rate * (1 - 2 * _PREFILL_SCORE_TOLERANCE)
        best_tokens = select_prefill_probe(
            {
                tokens: scores[tokens] * capacity
                for tokens, (rate, capacity) in context_measurements.items()
                if rate >= rate_floor
            }
        )
        rate, capacity = context_measurements[best_tokens]
        logger.info(
            "Auto prefill context trade-off favors %d tokens (%+.1f%% "
            "throughput versus measured peak %.1f tokens/s, %.1f%% of the "
            "full-context KV budget on the most constrained GPU)",
            best_tokens,
            100 * (rate / peak_rate - 1),
            peak_rate,
            100 * capacity,
        )
    if tokens != best_tokens:
        # A larger probe can retain workspace. Recheck the winner with the
        # current allocator state before committing KV.
        for tokens in (size for size in sizes if size <= best_tokens):
            available, margins = profile(tokens)
            if min(margins) >= 0:
                break
    return tokens, available, margins
