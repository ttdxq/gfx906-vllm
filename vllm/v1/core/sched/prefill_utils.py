# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from itertools import chain, islice
from typing import TYPE_CHECKING

from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.math_utils import cdiv
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler


def hisparse_prefill_budget(
    scheduler: "Scheduler", mixed_budget: int | None, last_step: int
) -> int | None:
    """Return the long-prompt quota, or None to use ordinary batching.

    Give decoders a bounded turn between chunks even under backlog.
    Pure prefill batches can share the full budget across QSA windows.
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


def qsa_prefill_shares(scheduler: "Scheduler") -> dict[str, int]:
    """Share compact histories and fill spare tail capacity on larger ones."""
    budget = scheduler.max_num_scheduled_tokens
    block = scheduler.cache_config.block_size
    # Avoid narrow tiles that spend most of a step staging QSA histories.
    slots = min(4, scheduler.max_num_active_reqs, budget // max(1728, block))
    if slots < 2:
        return {}
    group: list[Request] = []
    host_pages = scheduler.kv_cache_config.hisparse_host_num_blocks
    pages = 2  # Reserve the host null block and a copy-on-write tail.
    for request in islice(chain(scheduler.running, scheduler.waiting), slots):
        if request.num_prompt_tokens <= budget or request.has_encoder_inputs:
            break
        if (
            group
            and abs(group[0].num_prompt_tokens - request.num_prompt_tokens) > budget
        ):
            break
        # Do not throttle a running prompt for a peer that cannot fit
        # alongside it even in the host pool.
        pages += cdiv(request.num_prompt_tokens, block)
        if host_pages is not None and pages > host_pages:
            break
        group.append(request)
        # For long histories, sharing every chunk repeatedly scans both
        # windows. Give the head a full chunk and use only its spare tail
        # capacity to begin the next prompt before decode starts.
        if len(group) == 2 and max(r.num_prompt_tokens for r in group) > 65536:
            head, peer = group
            left = head.num_tokens - head.num_computed_tokens
            if left > budget - block:
                return {}
            return {head.request_id: left, peer.request_id: budget - left}
    if len(group) < 2:
        return {}
    # The first request can be a full chunk ahead when peers arrive. Aim
    # for equal remaining work, preserving FCFS progress if admission fails.
    remaining = [r.num_tokens - r.num_computed_tokens for r in group]
    target = max(0, (sum(remaining) - budget) // len(group))
    return {
        req.request_id: max(block, left - target) for req, left in zip(group, remaining)
    }


def qsa_refill_budget(scheduler: "Scheduler", last_step: int) -> int:
    """Leave decode turns between refills, amortizing the mixed forward."""
    short = scheduler.block_size
    pending = next((r for r in scheduler.running if r.is_prefill_chunk), None)
    if pending is None and scheduler.waiting:
        pending = scheduler.waiting.peek_request()
    if pending is None:
        return short
    decoders = sum(
        not r.is_prefill_chunk and not scheduler._needs_no_more_steps(r)
        for r in scheduler.running
    )
    if pending.num_prompt_tokens <= short:
        interval, quota = 4, short
    elif pending.num_prompt_tokens > scheduler.max_num_scheduled_tokens:
        # Once two long requests reach decode together, avoid repeatedly
        # staging a third history in the middle of the same verification run.
        interval = 512 if decoders >= 2 else 256
        quota = scheduler.cache_config.block_size
    elif decoders >= 2:
        # Amortize mixed forward overhead over two aligned blocks, then
        # allow a longer stretch of uninterrupted graph replays.
        interval, quota = 64, 2 * short
    else:
        interval, quota = 32, scheduler.cache_config.block_size
    if (
        last_step
        and decoders
        and (scheduler.current_step - last_step) * decoders < interval
    ):
        return 0
    return quota


def can_limit_prefill(
    scheduler: "Scheduler",
    request: Request,
    start: int,
    num_tokens: int,
    long_chunk: int | None,
    mixed_budget: int | None,
) -> bool:
    """Limit mixed QSA chunks when their aligned quota fits whole media items."""
    if not request.has_encoder_inputs:
        return True
    if (
        long_chunk is None
        or scheduler.is_encoder_decoder
        or scheduler.is_mm_encoder_only
    ):
        return False
    limit_media = scheduler._qsa_windows and mixed_budget is not None
    if limit_media:
        assert mixed_budget is not None
        num_tokens = min(num_tokens, mixed_budget)
        if request.num_prompt_tokens > scheduler.max_num_scheduled_tokens:
            num_tokens = min(num_tokens, long_chunk)
        if not num_tokens:
            return True  # Decode-only turn. No placeholder will be consumed.
        if (
            scheduler.need_mamba_block_aligned_split
            and start + num_tokens < request.num_tokens
        ):
            num_tokens -= (start + num_tokens) % scheduler.cache_config.block_size
            if num_tokens <= 0:
                return False
    end = start + num_tokens
    lo, hi = get_mm_features_in_window(
        request.mm_features,
        start=start,
        end=end + scheduler.num_prefill_lookahead,
    )
    if lo == hi:
        return True
    last = request.mm_features[hi - 1].mm_position
    return limit_media and last.offset + last.length <= end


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
