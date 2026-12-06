# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from statistics import median

from vllm.logger import init_logger
from vllm.utils.mem_constants import MiB_bytes

logger = init_logger(__name__)

# The dummy forward skips paged attention. Leave room for its long-context
# logits and the temporary buffers used by QSA and GDN with a live cache.
PREFILL_RUNTIME_HEADROOM = 512 * MiB_bytes

# A conservative admission check for the dummy forward, before KV is allocated.
# The measured peak of each admitted forward is used to size the cache.
_PROFILE_FIXED_BYTES = 512 * MiB_bytes
_PROFILE_BYTES_PER_TOKEN = 512 * 1024
_PREFILL_SCORE_TOLERANCE = 0.03


def estimate_prefill_probe_bytes(tokens: int) -> int:
    return _PROFILE_FIXED_BYTES + tokens * _PROFILE_BYTES_PER_TOKEN


def prefill_probe_sizes(
    max_num_batched_tokens: int,
    decode_batch_tokens: int,
    free_memory: int | None = None,
    *,
    reserved_memory: int = 0,
) -> list[int]:
    """Try faster chunks first, with enough slots for a full decode batch."""
    minimum = min(max_num_batched_tokens, max(decode_batch_tokens, 256))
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


PrefillSample = tuple[int, float, float | None]


def tune_prefill_probe(
    tokens: int,
    sizes: list[int],
    available: list[int],
    margins: list[int],
    profile: Callable[[int], tuple[list[int], list[int]]],
    sample: Callable[[int, list[int] | None], list[PrefillSample]],
    *,
    score_expert_cache: bool,
) -> tuple[int, list[int], list[int]]:
    """Compare warmed rates starting at a probe measured to fit in memory."""
    smaller = (
        next((size for size in sizes if size < tokens), None)
        if score_expert_cache
        else None
    )
    # The preceding memory profile already measured the workspace at this size.
    if tokens == sizes[0] and smaller is None:
        return tokens, available, margins

    def score(tokens: int, samples: list[PrefillSample]) -> float:
        def time_trial() -> float:
            return max(seconds for _, seconds, _ in sample(tokens, None))

        trials = [max(seconds for _, seconds, _ in samples), time_trial()]
        if prefill_trials_disagree(trials):
            trials.append(time_trial())
        rate = tokens / median(trials)
        logger.info(
            "Auto prefill warmed %d tokens at %.1f tokens/s (%d trials)",
            tokens,
            rate,
            len(trials),
        )
        # Favor covering host reads when prefill throughput is close. Use
        # the most constrained rank that actually offloads experts.
        coverage = min((c for _, _, c in samples if c is not None), default=0.0)
        weighted_rate = rate * (1 + coverage)
        if score_expert_cache:
            logger.info(
                "Auto prefill with %d tokens can cover %.1f%% of "
                "sampled host expert reads (score %.1f)",
                tokens,
                100 * coverage,
                weighted_rate,
            )
        return weighted_rate

    scores: dict[int, float] = {}
    while True:
        # Kernel dispatch and padding can make throughput nonmonotonic.
        samples = sample(tokens, available)
        peaks = [peak for peak, _, _ in samples]
        larger = next_prefill_probe(tokens, sizes, margins, peaks)
        if not scores and larger is None and smaller is None:
            # The first sample supplies the peaks, but no ranking is needed.
            return tokens, available, margins
        scores[tokens] = score(tokens, samples)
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
            scores[tokens] = score(tokens, sample(tokens, available))
    best_tokens = select_prefill_probe(scores)
    if tokens != best_tokens:
        # A larger probe can retain workspace. Recheck the winner with the
        # current allocator state before committing KV.
        for tokens in (size for size in sizes if size <= best_tokens):
            available, margins = profile(tokens)
            if min(margins) >= 0:
                break
    return tokens, available, margins
