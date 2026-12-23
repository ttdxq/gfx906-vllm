# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from typing import TYPE_CHECKING

from vllm.multimodal.utils import get_mm_features_in_window
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler


def hisparse_prefill_budget(
    scheduler: "Scheduler", mixed_budget: int | None, last_step: int
) -> int | None:
    """Return the long-prompt quota, or None to use ordinary batching.

    A second prompt forces host-backed attention out of its single-request
    staging window. Give decoders a bounded turn between these chunks even
    under backlog. With no active decode, keep the full prefill throughput.
    """
    if (
        scheduler.kv_cache_config.hisparse_host_num_blocks is None
        or not scheduler.has_mamba_layers
        or scheduler.use_pp
        or scheduler.scheduler_config.prefill_schedule_interval != 1
    ):
        return None
    if mixed_budget is None:
        return scheduler.max_num_scheduled_tokens
    if last_step:
        # Scale the interval down with concurrent decode work. In-flight
        # completions cannot make progress and must never hold up a prompt.
        decoders = sum(
            not r.is_prefill_chunk and not scheduler._needs_no_more_steps(r)
            for r in scheduler.running
        )
        if decoders and (scheduler.current_step - last_step) * decoders < 256:
            return 0
    chunk = max(scheduler.block_size, scheduler.max_num_scheduled_tokens // 8)
    return min(mixed_budget, chunk)


def can_limit_prefill(
    scheduler: "Scheduler",
    request: Request,
    start: int,
    num_tokens: int,
    hisparse: bool,
) -> bool:
    """Keep a chunk that can reach encoder placeholders on the media path."""
    if not request.has_encoder_inputs:
        return True
    if not hisparse or scheduler.is_encoder_decoder or scheduler.is_mm_encoder_only:
        return False
    lo, hi = get_mm_features_in_window(
        request.mm_features,
        start=start,
        end=start + num_tokens + scheduler.num_prefill_lookahead,
    )
    return lo == hi


class WaitingPrefillEstimator:
    """Estimates the tokens waiting requests have left to prefill, for
    scheduling policies that size their decisions from the prefill backlog.
    Prefix-cache lookups are memoized across steps."""

    def __init__(self, kv_cache_manager: "KVCacheManager"):
        self.kv_cache_manager = kv_cache_manager
        # (num_tokens, prefix-cache hit, probed cached prefix) of waiting requests.
        self._cached_tokens = weakref.WeakKeyDictionary[Request, tuple[int, int, int]]()

    def num_prefill_tokens(self, request: Request) -> int:
        """Estimated tokens left to prefill for a waiting request: those not
        already computed (e.g. loaded by a KV connector), which the scheduler
        resumes from without a prefix-cache lookup, or else not prefix-cached."""
        done = request.num_computed_tokens or self._num_cached_tokens(request)
        return max(0, request.num_tokens - done)

    def _num_cached_tokens(self, request: Request) -> int:
        """`get_num_cached_tokens`, redone only when num_tokens changes
        (preemption) or more of the request's prefix has been cached since."""
        kv_cache_manager = self.kv_cache_manager
        cached = self._cached_tokens.get(request)
        if cached is not None and cached[0] == request.num_tokens:
            _, num_cached, prefix = cached
            if kv_cache_manager.extend_cached_prefix(request, prefix) == prefix:
                return num_cached
        num_cached = kv_cache_manager.get_num_cached_tokens(request)
        prefix = kv_cache_manager.extend_cached_prefix(request, num_cached)
        self._cached_tokens[request] = (request.num_tokens, num_cached, prefix)
        return num_cached
