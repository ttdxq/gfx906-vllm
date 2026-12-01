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


def prefill_probe_sizes(
    max_num_batched_tokens: int,
    max_num_seqs: int,
    free_memory: int,
    *,
    reserved_memory: int = 0,
) -> list[int]:
    """Try faster chunks first, with enough slots for a full decode batch."""
    free_memory -= reserved_memory
    minimum = min(max_num_batched_tokens, max(max_num_seqs, 256))
    candidates = {max_num_batched_tokens, 2048, 768, minimum}
    if max_num_batched_tokens > 4096:
        candidates.add(4096)
    return [
        tokens
        for tokens in sorted(candidates, reverse=True)
        if minimum <= tokens <= max_num_batched_tokens
        and _PROFILE_FIXED_BYTES + tokens * _PROFILE_BYTES_PER_TOKEN <= free_memory
    ]
