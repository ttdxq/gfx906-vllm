# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from itertools import chain, islice
from typing import TYPE_CHECKING

from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.math_utils import cdiv
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler


def long_prefill_budget(
    scheduler: "Scheduler", mixed_budget: int | None, last_step: int
) -> int | None:
    """Return the long-prompt quota, or None to use ordinary batching.

    Give decoders a bounded turn between chunks even under backlog.
    Pure prefill batches can share the full budget across QSA windows.
    """
    gpu_qsa = scheduler._qsa_windows and scheduler.connector is None
    if (
        not scheduler.has_mamba_layers
        or (not gpu_qsa and scheduler.kv_cache_config.hisparse_host_num_blocks is None)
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


def _long_qsa_shares(group: list[Request], budget: int, block: int) -> dict[str, int]:
    """Rotate whole chunks, leaving aligned stops for one joint final forward."""
    head = group[0]
    admitted = [r for r in group if r.status == RequestStatus.RUNNING]
    if len(admitted) < 2:
        # Keep the first response early under backlog. A fresh pair can
        # start together, but do not hold up a prompt already well underway.
        if len(group) == 2 and head.num_computed_tokens <= budget:
            return {r.request_id: budget // 2 for r in group}
        left = head.num_tokens - head.num_computed_tokens
        peers = min(len(group) - 1, (budget - left) // block)
        if peers <= 0:
            return {}
        quota = (budget - left) // peers
        if peers > 1:
            quota -= quota % block
        shares = {r.request_id: quota for r in group[1 : peers + 1]}
        shares[head.request_id] = left
        return shares

    # Never skip a running request in favour of a pending admission that
    # could fail. Preserve a final slice of each prompt for joint decode.
    remaining = {r.request_id: r.num_tokens - r.num_computed_tokens for r in admitted}
    if sum(remaining.values()) <= budget:
        return remaining
    # The first prompt may have stopped at its last Mamba checkpoint on
    # the admission step. Do not hold its short tail for a full peer prefill.
    if remaining[head.request_id] <= budget and max(remaining.values()) > 2 * budget:
        return {head.request_id: remaining[head.request_id]}
    tail = budget // len(admitted)
    shares = dict.fromkeys(remaining, 0)
    for req in sorted(admitted, key=lambda r: remaining[r.request_id], reverse=True):
        start = req.num_computed_tokens
        stop = cdiv(req.num_tokens - tail, block) * block
        end = min(stop, (start + budget) // block * block)
        if end > start:
            shares[req.request_id] = end - start
            budget -= end - start
        if budget < block:
            break
    return shares


def qsa_admission_budget(scheduler: "Scheduler", request: Request, budget: int) -> int:
    """Leave one full checkpoint for peers arriving during the first forward."""
    block = scheduler.cache_config.block_size
    aligned = budget // block * block
    if (
        scheduler.need_mamba_block_aligned_split
        and scheduler.scheduler_config.auto_prefill_chunk_size
        and scheduler.scheduler_config.enable_chunked_prefill
        and not scheduler.scheduler_config.long_prefill_token_threshold
        and scheduler.max_num_active_reqs > 1
        and budget == scheduler.max_num_scheduled_tokens
        and budget >= 2 * max(1728, block)
        and budget < request.num_prompt_tokens < aligned + block
        and request.max_tokens > 1
        and not request.has_encoder_inputs
        and long_prefill_budget(scheduler, None, 0) is not None
    ):
        return aligned - block
    return budget


def qsa_prefill_shares(scheduler: "Scheduler") -> dict[str, int]:
    """Share compact histories and avoid repeated long-window scans."""
    budget = scheduler.max_num_scheduled_tokens
    block = scheduler.cache_config.block_size
    # Avoid narrow tiles that spend most of a step staging QSA histories.
    slots = min(4, scheduler.max_num_active_reqs, budget // max(1728, block))
    if slots < 2:
        return {}
    group: list[Request] = []
    host_pages = scheduler.kv_cache_config.hisparse_host_num_blocks
    pages = 2  # Reserve the host null block and a copy-on-write tail.
    free_blocks = None
    if host_pages is None and scheduler.waiting:
        manager = scheduler.kv_cache_manager
        free_blocks = (
            manager.block_pool.get_num_free_blocks() - manager.watermark_blocks
        )
    for request in islice(chain(scheduler.running, scheduler.waiting), slots):
        if request.num_prompt_tokens <= budget or request.has_encoder_inputs:
            break
        if (
            group
            and abs(group[0].num_prompt_tokens - request.num_prompt_tokens) > budget
        ):
            break
        # Reserve room for all unfinished prompts before sharing a step
        # with a new peer. GPU groups can have different page sizes.
        if host_pages is not None:
            pages += cdiv(request.num_prompt_tokens, block)
            if pages > host_pages:
                break
        elif free_blocks is not None:
            free_blocks -= scheduler._request_remaining_blocks(request)
            if free_blocks < 0 and request.status != RequestStatus.RUNNING:
                break
        group.append(request)
    if len(group) < 2:
        return {}
    if max(r.num_prompt_tokens for r in group) > 65536:
        return _long_qsa_shares(group, budget, block)
    # The first request can be a full chunk ahead when peers arrive. Aim
    # for equal remaining work, preserving FCFS progress if admission fails.
    remaining = [r.num_tokens - r.num_computed_tokens for r in group]
    # Only hold completed checkpoints while an admitted peer can advance.
    # A waiting peer can still fail admission, even with enough host pages.
    if (
        scheduler.need_mamba_block_aligned_split
        and min(remaining) < block
        and any(
            r.status == RequestStatus.RUNNING and left > block
            for r, left in zip(group, remaining)
        )
        and all(r.num_computed_tokens % block == 0 for r in group)
    ):
        return {
            r.request_id: min(budget, max(0, (left - 1) // block) * block)
            if r.status == RequestStatus.RUNNING
            else budget
            for r, left in zip(group, remaining)
        }
    target = max(0, (sum(remaining) - budget) // len(group))
    if (
        scheduler.need_mamba_block_aligned_split
        and target >= block
        and all(r.num_computed_tokens % block == 0 for r in group)
    ):
        # Return whole blocks lost to per-request rounding to the requests
        # with the most work left. The next step naturally favors laggards.
        blocks = [max(1, (left - target) // block) for left in remaining]
        spare = budget // block - sum(blocks)
        if spare > 0:
            residual = [left - count * block for left, count in zip(remaining, blocks)]
            order = sorted(range(len(group)), key=residual.__getitem__, reverse=True)
            for index in order[:spare]:
                blocks[index] += 1
        if spare >= 0:
            return {r.request_id: count * block for r, count in zip(group, blocks)}
    return {
        req.request_id: max(block, left - target) for req, left in zip(group, remaining)
    }


def qsa_defer_checkpoint_tails(scheduler: "Scheduler") -> bool:
    """Keep one bulk prefill turn for a bounded burst of text prompts."""
    block = scheduler.cache_config.block_size
    running, waiting = scheduler.get_request_counts()
    if (
        not scheduler.need_mamba_block_aligned_split
        or not running
        or not waiting
        or waiting != len(scheduler.waiting)
        or running + waiting > scheduler.max_num_active_reqs
        or scheduler.block_size != block
    ):
        return False

    budget = scheduler.max_num_scheduled_tokens
    remaining = 0
    for req in chain(scheduler.running, scheduler.waiting):
        left = req.num_prompt_tokens - req.num_computed_tokens
        if (
            req.has_encoder_inputs
            or req.max_tokens <= 1
            or req.num_tokens != req.num_prompt_tokens
            or not 2 * block <= req.num_prompt_tokens <= budget // 2
        ):
            return False
        if req.status == RequestStatus.RUNNING:
            if not 0 < left < block or req.num_computed_tokens % block:
                return False
        elif req.status != RequestStatus.WAITING or req.num_computed_tokens:
            return False
        remaining += left
    # A larger backlog would delay the first response for too long.
    # If everything fits now, FCFS already gives the same or better latency.
    return budget < remaining <= 2 * (budget // block * block)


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
        if scheduler.need_mamba_block_aligned_split and not pending.has_encoder_inputs:
            quota = 2 * scheduler.cache_config.block_size
            if short > scheduler.cache_config.block_size:
                # The LCM can span multiple attention blocks. Keep the
                # shorter forward from multiplying decode-only intervals.
                interval = 16
            elif decoders >= 5:
                interval = 32
        # A lone short text tail can also join four active decoders early.
        remaining = pending.num_tokens - pending.num_computed_tokens
        if (
            decoders >= 4
            and 0 < remaining <= scheduler.cache_config.block_size
            and not pending.has_encoder_inputs
            and scheduler.get_request_counts() == (decoders + 1, 0)
        ):
            interval = min(interval, 32)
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

    def __init__(self, kv_cache_manager: "KVCacheManager", prefix_replay_tokens: int):
        self.kv_cache_manager = kv_cache_manager
        self.prefix_replay_tokens = prefix_replay_tokens
        # (num_tokens, prefix-cache hit, probed cached prefix) of waiting requests.
        self._cached_tokens = weakref.WeakKeyDictionary[Request, tuple[int, int, int]]()

    def num_prefill_tokens(self, request: Request) -> int:
        """Estimated tokens left to prefill for a waiting request: those not
        already computed (e.g. loaded by a KV connector), which the scheduler
        resumes from without a prefix-cache lookup, or else not prefix-cached.
        SWA bounded replay recomputes the last window of a prefix-cache hit."""
        done = request.num_computed_tokens or max(
            0, self._num_cached_tokens(request) - self.prefix_replay_tokens
        )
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
