# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""mlock helpers that keep GPU-registered host shmem from being reclaimed.

On ROCm, pinned host allocations (``pin_memory=True`` / ``cudaHostAlloc``) are
backed by unlinked MAP_SHARED shmem mappings. The kernel is free to reclaim or
compact those pages, and every MMU-notifier invalidation stops all KFD queues
of the process until the entire buffer has been re-faulted, which shows up as
multi-second stalls (TTFT outliers, simultaneous pauses on both TP ranks).

``mlock`` makes the resident pages unevictable so reclaim skips them, and
``mlock2(MLOCK_ONFAULT)`` extends that to pages faulting in later without
pre-faulting sparse tails. Compaction must also be stopped from migrating the
locked pages via ``vm.compact_unevictable_allowed=0`` (a machine-wide sysctl),
because migration invalidates PTEs the same way reclaim does.

All shared-mapping locking is byte-budgeted: without a cap the sweeps mark
every touched host page unevictable, and a large GGUF load (pinned model
tables plus the streaming page cache of tens of GiB) deterministically pushes
a small-RAM host into the OOM killer. The budget is
``VLLM_ROCM_MLOCK_HOST_MAX_GB`` when set, otherwise
``min(8 GiB, 40% of MemAvailable)`` per pass, and pinned buffers larger than
``_DEFER_BIG_BYTES`` skip the allocation-time lock and are drained first by
the post-load pass within the same budget.
"""

import ctypes
import os
import re
import threading

from vllm.logger import init_logger

logger = init_logger(__name__)

# sys/mman.h: mlock2 flags
_MLOCK_ONFAULT = 0x01

_MAP_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S{4}) ")

# Pinned host buffers above this size are not locked where they are allocated:
# during the weight load the streaming page cache still needs reclaimable
# memory, so they are deferred to the post-load budgeted sweep instead.
_DEFER_BIG_BYTES = 1 << 30
# Keep at least this much MemAvailable when locking a small buffer eagerly.
_SMALL_LOCK_MARGIN_BYTES = 4 << 30
# Automatic per-pass budget for shared-mapping locks.
_AUTO_BUDGET_CAP_BYTES = 8 << 30
_AUTO_BUDGET_MEMAVAILABLE_SHARE = 0.4

# Big pinned buffers waiting for the post-load pass: (ptr, nbytes, desc).
_DEFERRED_BIG_BUFFERS: list[tuple[int, int, str]] = []
_DEFERRED_LOCK = threading.Lock()


def mlock_range(addr: int, num_bytes: int, *, onfault: bool = False) -> str | None:
    """Lock ``num_bytes`` at ``addr`` with mlock; returns an error string or
    None on success."""
    libc = ctypes.CDLL(None, use_errno=True)
    if onfault:
        mlock2 = getattr(libc, "mlock2", None)
        if mlock2 is None:
            return "glibc mlock2 is unavailable"
        mlock2.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        rc = mlock2(ctypes.c_void_p(addr), ctypes.c_size_t(num_bytes), _MLOCK_ONFAULT)
    else:
        libc.mlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        rc = libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(num_bytes))
    return os.strerror(ctypes.get_errno()) if rc != 0 else None


def iter_writable_shared_mappings() -> list[tuple[int, int, str]]:
    """Yield writable MAP_SHARED mappings backed by host memory."""
    mappings = []
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            match = _MAP_HEADER.match(line)
            if match is None:
                continue
            fields = line.split(None, 5)
            if "w" in match[3] and "s" in match[3]:
                name = fields[5].strip() if len(fields) > 5 else "(anonymous)"
                if name.startswith(("/dev/dri/", "/dev/kfd")):
                    continue
                mappings.append((int(match[1], 16), int(match[2], 16), name))
    return mappings


def _memavailable_bytes() -> int | None:
    """Read MemAvailable from /proc/meminfo, or None if unavailable."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def host_mlock_budget_bytes() -> int:
    """Byte budget for one shared-mapping lock pass.

    ``VLLM_ROCM_MLOCK_HOST_MAX_GB`` (GiB, ``0`` = auto) overrides the budget
    explicitly. The automatic budget is ``min(8 GiB, 40% of MemAvailable)`` so
    locking can never claim most of the host's reclaimable memory and push the
    machine toward the OOM killer while a large load streams.
    """
    from vllm import envs

    explicit_gb = envs.VLLM_ROCM_MLOCK_HOST_MAX_GB
    if explicit_gb > 0:
        return int(explicit_gb * 2**30)
    available = _memavailable_bytes()
    if available is None:
        return _AUTO_BUDGET_CAP_BYTES
    return min(
        _AUTO_BUDGET_CAP_BYTES,
        int(available * _AUTO_BUDGET_MEMAVAILABLE_SHARE),
    )


def _defer_pinned_buffer(ptr: int, nbytes: int) -> None:
    with _DEFERRED_LOCK:
        _DEFERRED_BIG_BUFFERS.append((ptr, nbytes, "pinned host buffer"))


def _take_deferred_buffers() -> list[tuple[int, int, str]]:
    with _DEFERRED_LOCK:
        pending = _DEFERRED_BIG_BUFFERS[:]
        _DEFERRED_BIG_BUFFERS.clear()
    return pending


def mlock_shared_mappings(
    min_bytes: int = 1 << 20,
    max_bytes: int | None = None,
    *,
    include_deferred: bool = False,
    verbose: bool = True,
) -> tuple[int, int]:
    """Lock writable MAP_SHARED mappings with mlock2(MLOCK_ONFAULT) within a
    byte budget.

    Skips mappings smaller than ``min_bytes`` (IPC rings and similar).
    ``max_bytes`` defaults to :func:`host_mlock_budget_bytes`; passing ``0``
    disables locking. Deferred big pinned buffers (see
    :func:`maybe_mlock_pinned_host_buffer`) are locked first when
    ``include_deferred`` is set, so the post-load pass protects the long-lived
    model tables before incidental mappings. Returns (locked_bytes,
    failed_bytes); mappings skipped because the budget ran out are logged.
    """
    budget = host_mlock_budget_bytes() if max_bytes is None else max_bytes
    locked = failed = skipped = 0
    deferred_ranges: list[tuple[int, int]] = []

    if include_deferred:
        page_bytes = os.sysconf("SC_PAGE_SIZE")
        for ptr, nbytes, desc in _take_deferred_buffers():
            start = ptr - ptr % page_bytes
            end = (ptr + nbytes + page_bytes - 1) // page_bytes * page_bytes
            num_bytes = end - start
            if any(lo <= start and end <= hi for lo, hi in deferred_ranges):
                continue
            if num_bytes > budget - locked:
                logger.info(
                    "shared-mapping lock budget (%.2f GiB) exhausted; leaving"
                    " %.2f GiB %s unlocked",
                    budget / 2**30,
                    nbytes / 2**30,
                    desc,
                )
                continue
            error = mlock_range(ptr, nbytes)
            if error is None:
                locked += num_bytes
                deferred_ranges.append((start, end))
                logger.info(
                    "mlocked %.2f GiB deferred %s at 0x%x",
                    nbytes / 2**30,
                    desc,
                    ptr,
                )
            else:
                failed += nbytes
                logger.warning(
                    "mlock of deferred %s (%d bytes) failed: %s",
                    desc,
                    nbytes,
                    error,
                )

    for start, end, name in iter_writable_shared_mappings():
        num_bytes = end - start
        if num_bytes < min_bytes:
            continue
        if any(lo <= start and end <= hi for lo, hi in deferred_ranges):
            continue
        if num_bytes > budget - locked:
            skipped += num_bytes
            continue
        error = mlock_range(start, num_bytes, onfault=True)
        if error is None:
            locked += num_bytes
        else:
            failed += num_bytes
            logger.warning(
                "mlock2(MLOCK_ONFAULT) failed on %d-byte shared mapping %s: %s",
                num_bytes,
                name or "(anonymous)",
                error,
            )
    if verbose and (locked or failed or skipped):
        logger.info(
            "mlocked %.2f GiB of shared host mappings (%.2f GiB failed, "
            "%.2f GiB left unlocked by the %.2f GiB budget)",
            locked / 2**30,
            failed / 2**30,
            skipped / 2**30,
            budget / 2**30,
        )
    return locked, failed


def maybe_mlock_pinned_host_buffer(tensor) -> None:
    """Mlock one freshly pinned host tensor when the ROCm opt-in is active.

    Intended for long-lived GPU-registered tables whose reclaim stops KFD
    queues. Buffers larger than ``_DEFER_BIG_BYTES`` are not locked here —
    during the weight load the streaming page cache still needs reclaimable
    memory — but deferred to the post-load budgeted sweep, which locks them
    first. Small buffers lock immediately when the host keeps enough margin.
    """
    from vllm import envs
    from vllm.platforms import current_platform

    if (
        not envs.VLLM_ROCM_MLOCK_HOST_SHMEM
        or not current_platform.is_rocm()
        or not tensor.is_pinned()
        or tensor.numel() == 0
    ):
        return
    if tensor.nbytes > _DEFER_BIG_BYTES:
        _defer_pinned_buffer(tensor.data_ptr(), tensor.nbytes)
        logger.info(
            "deferring %.2f GiB pinned host buffer lock to the post-load "
            "budgeted sweep",
            tensor.nbytes / 2**30,
        )
        return
    available = _memavailable_bytes()
    if available is not None and available - tensor.nbytes < _SMALL_LOCK_MARGIN_BYTES:
        logger.warning(
            "skipping mlock of a %d-byte pinned host buffer: only %.2f GiB "
            "MemAvailable",
            tensor.nbytes,
            available / 2**30,
        )
        return
    error = mlock_range(tensor.data_ptr(), tensor.nbytes)
    if error is None:
        logger.info(
            "mlocked %.2f GiB pinned host buffer at 0x%x",
            tensor.nbytes / 2**30,
            tensor.data_ptr(),
        )
    else:
        logger.warning(
            "mlock of a %d-byte pinned host buffer failed: %s "
            "(check RLIMIT_MEMLOCK / CAP_IPC_LOCK)",
            tensor.nbytes,
            error,
        )


def mlock_private_mappings(
    min_bytes: int = 1 << 20, max_bytes: int = 8 << 30, *, verbose: bool = True
) -> tuple[int, int]:
    """Lock every writable private mapping with mlock2(MLOCK_ONFAULT).

    Used by the frontend process, whose tokenizer/detokenizer heap otherwise
    ages into swap while the engine loads; the first long generation then
    stalls behind major faults on the output handler thread. Also used by
    workers whose offloaded expert host tensors are read through UVA: a
    swapped expert page stalls the reading kernel in a GPU page fault.
    Mappings smaller than ``min_bytes`` or larger than the remaining byte
    budget are skipped.
    """
    if not os.path.exists("/proc/self/smaps"):
        return 0, 0
    locked = failed = 0
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            match = _MAP_HEADER.match(line)
            if match is None:
                continue
            num_bytes = int(match[2], 16) - int(match[1], 16)
            if "w" in match[3] and "p" in match[3] and num_bytes >= min_bytes:
                if locked >= max_bytes:
                    logger.info(
                        "private mapping lock cap (%.1f GiB) reached; leaving the"
                        " rest swappable",
                        max_bytes / 2**30,
                    )
                    break
                if num_bytes > max_bytes - locked:
                    continue
                error = mlock_range(int(match[1], 16), num_bytes, onfault=True)
                if error is None:
                    locked += num_bytes
                else:
                    failed += num_bytes
                    logger.warning(
                        "mlock2(MLOCK_ONFAULT) failed on %d-byte private mapping: %s",
                        num_bytes,
                        error,
                    )
    if verbose and (locked or failed):
        logger.info(
            "mlocked %.2f GiB of private frontend mappings (%.2f GiB failed)",
            locked / 2**30,
            failed / 2**30,
        )
    return locked, failed


def sweep_shared_mappings_until(
    stop: threading.Event,
    interval_s: float = 2.0,
) -> None:
    """Re-sweep shared and private mappings on a timer until ``stop`` is set.

    The weight load pins fresh host shmem blocks and faults private host
    tensors (e.g. offloaded experts) as it streams; re-locking every couple
    of seconds keeps reclaim or swap from finding an unlocked window. mlock2
    on an already-locked range is a cheap no-op. Both passes are budgeted
    (shared via :func:`host_mlock_budget_bytes`, private via its ``max_bytes``
    cap) so the load's streaming page cache always stays reclaimable.
    """
    assert isinstance(stop, threading.Event)
    while not stop.is_set():
        mlock_shared_mappings(verbose=False)
        mlock_private_mappings(verbose=False)
        stop.wait(interval_s)
