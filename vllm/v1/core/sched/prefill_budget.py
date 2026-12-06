# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.utils.mem_constants import MiB_bytes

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
