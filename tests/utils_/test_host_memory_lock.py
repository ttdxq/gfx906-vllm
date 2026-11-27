# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""mlock helpers for GPU-registered host shmem (Linux-only)."""

import ctypes
import mmap
import re

import pytest
import torch

from vllm.utils.host_memory_lock import (
    _DEFERRED_BIG_BUFFERS,
    host_mlock_budget_bytes,
    iter_writable_shared_mappings,
    maybe_mlock_pinned_host_buffer,
    mlock_range,
    mlock_shared_mappings,
)

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "cuda") or not torch.cuda.is_available(),
    reason="pinned host memory needs an accelerator",
)


@pytest.fixture(autouse=True)
def _clear_deferred_buffers():
    _DEFERRED_BIG_BUFFERS.clear()
    yield
    _DEFERRED_BIG_BUFFERS.clear()


def _vmflags_for(ptr: int) -> str:
    current = None
    flags = ""
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
                if current:
                    lo, hi = (int(x, 16) for x in current.split("-"))
                    if lo <= ptr < hi:
                        return flags
                current = line.split()[0]
                flags = ""
            elif line.startswith("VmFlags:"):
                flags = line.strip()
    return flags


def test_mlock_range_marks_mapping_unevictable():
    tensor = torch.empty(1 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)
    ptr = tensor.data_ptr()
    before = _vmflags_for(ptr)
    assert " lo " not in before

    assert mlock_range(ptr, tensor.nbytes) is None

    after = _vmflags_for(ptr)
    assert " lo " in after, after


def test_mlock_shared_mappings_locks_pinned_buffer():
    tensor = torch.empty(2 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)
    assert any(
        start <= tensor.data_ptr() < end
        for start, end, _ in iter_writable_shared_mappings()
    )
    locked, failed = mlock_shared_mappings(min_bytes=1 << 20)
    assert failed == 0
    assert locked >= tensor.nbytes
    assert " lo " in _vmflags_for(tensor.data_ptr())


def test_host_lock_mappings_exclude_rocm_device_memory():
    device_tensor = torch.empty(2 << 20, dtype=torch.uint8, device="cuda")

    mappings = iter_writable_shared_mappings()

    assert not any(
        start <= device_tensor.data_ptr() < end for start, end, _ in mappings
    )
    assert all(
        not name.startswith(("/dev/dri/", "/dev/kfd")) for _, _, name in mappings
    )


def test_deferred_buffer_is_charged_once():
    from vllm.utils.host_memory_lock import _defer_pinned_buffer

    size = 64 << 20
    with mmap.mmap(-1, size, flags=mmap.MAP_SHARED) as mapping:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        _defer_pinned_buffer(ptr, size)

        locked, failed = mlock_shared_mappings(
            min_bytes=size, max_bytes=2 * size, include_deferred=True
        )

        assert failed == 0
        assert locked == size
        assert " lo " in _vmflags_for(ptr)


def test_maybe_mlock_pinned_host_buffer_opt_out(monkeypatch):
    from vllm import envs
    from vllm.utils import host_memory_lock as hml

    calls: list[tuple] = []
    monkeypatch.setattr(
        hml, "mlock_range", lambda *a, **k: calls.append(a) or "stubbed"
    )
    tensor = torch.empty(1 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)

    monkeypatch.setattr(envs, "VLLM_ROCM_MLOCK_HOST_SHMEM", False)
    maybe_mlock_pinned_host_buffer(tensor)
    assert calls == []


def test_mlock_private_mappings_locks_plain_host_tensor():
    from vllm.utils.host_memory_lock import mlock_private_mappings

    tensor = torch.empty(2 << 20, dtype=torch.uint8)  # plain anonymous pages
    ptr = tensor.data_ptr()
    assert " lo " not in _vmflags_for(ptr)

    locked, failed = mlock_private_mappings(min_bytes=1 << 20)

    assert failed == 0
    assert locked >= tensor.nbytes
    assert " lo " in _vmflags_for(ptr)


def test_mlock_private_mappings_does_not_exceed_budget():
    from vllm.utils.host_memory_lock import mlock_private_mappings

    with mmap.mmap(-1, 2 << 20, flags=mmap.MAP_PRIVATE) as mapping:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        locked, failed = mlock_private_mappings(min_bytes=2 << 20, max_bytes=1 << 20)

        assert locked == 0
        assert failed == 0
        assert " lo " not in _vmflags_for(ptr)


GIB = 2**30


def test_host_mlock_budget_bytes_explicit_env(monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_ROCM_MLOCK_HOST_MAX_GB", 2.0)
    assert host_mlock_budget_bytes() == 2 * GIB


def test_host_mlock_budget_bytes_auto(monkeypatch):
    from vllm import envs
    from vllm.utils import host_memory_lock as hml

    monkeypatch.setattr(envs, "VLLM_ROCM_MLOCK_HOST_MAX_GB", 0.0)
    monkeypatch.setattr(hml, "_memavailable_bytes", lambda: 100 * GIB)
    assert host_mlock_budget_bytes() == 8 * GIB  # capped at 8 GiB
    monkeypatch.setattr(hml, "_memavailable_bytes", lambda: 12 * GIB)
    assert host_mlock_budget_bytes() == int(12 * GIB * 0.4)
    monkeypatch.setattr(hml, "_memavailable_bytes", lambda: None)
    assert host_mlock_budget_bytes() == 8 * GIB


def test_mlock_shared_mappings_respects_budget(monkeypatch):
    from vllm.utils import host_memory_lock as hml

    calls: list[tuple] = []
    fake_mappings = [
        (0x1000, 0x1000 + 2 * GIB, "big"),
        (0x9000, 0x9000 + 3 * GIB, "bigger"),
    ]
    monkeypatch.setattr(
        hml, "iter_writable_shared_mappings", lambda: fake_mappings
    )
    monkeypatch.setattr(
        hml, "mlock_range", lambda *a, **k: calls.append((a, k)) or None
    )

    locked, failed = mlock_shared_mappings(max_bytes=4 * GIB)

    assert locked == 2 * GIB
    assert failed == 0
    assert calls == [((0x1000, 2 * GIB), {"onfault": True})]  # second one skipped


def test_maybe_mlock_defers_big_buffer(monkeypatch):
    from vllm.utils import host_memory_lock as hml

    calls: list[tuple] = []
    monkeypatch.setattr(
        hml, "mlock_range", lambda *a, **k: calls.append(a) or None
    )
    monkeypatch.setattr(hml, "_DEFER_BIG_BYTES", 1 << 10)
    monkeypatch.setattr(hml, "iter_writable_shared_mappings", lambda: [])
    tensor = torch.empty(1 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)

    maybe_mlock_pinned_host_buffer(tensor)
    assert calls == []  # not locked at allocation time
    expected = (tensor.data_ptr(), tensor.nbytes, "pinned host buffer")
    assert len(_DEFERRED_BIG_BUFFERS) == 1
    assert _DEFERRED_BIG_BUFFERS[0] == expected

    locked, failed = mlock_shared_mappings(
        max_bytes=1 << 30, include_deferred=True
    )
    assert calls == [(tensor.data_ptr(), tensor.nbytes)]  # drained, plain mlock
    assert locked == tensor.nbytes
    assert failed == 0
    assert _DEFERRED_BIG_BUFFERS == []


def test_maybe_mlock_deferred_budget_exhausted_leaves_unlocked(monkeypatch):
    from vllm.utils import host_memory_lock as hml

    calls: list[tuple] = []
    monkeypatch.setattr(
        hml, "mlock_range", lambda *a, **k: calls.append(a) or None
    )
    monkeypatch.setattr(hml, "_DEFER_BIG_BYTES", 1 << 10)
    tensor = torch.empty(1 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)

    maybe_mlock_pinned_host_buffer(tensor)
    locked, failed = mlock_shared_mappings(max_bytes=1 << 10, include_deferred=True)

    assert calls == []  # budget too small: left unlocked, not failed
    assert locked == 0
    assert failed == 0
    assert _DEFERRED_BIG_BUFFERS == []  # consumed either way


def test_maybe_mlock_skips_small_buffer_without_margin(monkeypatch):
    from vllm.utils import host_memory_lock as hml

    calls: list[tuple] = []
    monkeypatch.setattr(
        hml, "mlock_range", lambda *a, **k: calls.append(a) or None
    )
    monkeypatch.setattr(hml, "_memavailable_bytes", lambda: 1 * GIB)
    tensor = torch.empty(1 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)

    maybe_mlock_pinned_host_buffer(tensor)
    assert calls == []  # skipped: MemAvailable minus the buffer < margin
    assert _DEFERRED_BIG_BUFFERS == []


def test_mlock_shared_mappings_locks_pinned_buffer_still_works(monkeypatch):
    """The pre-existing integration behavior survives budgeting."""
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_ROCM_MLOCK_HOST_MAX_GB", 32.0)
    tensor = torch.empty(2 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)
    locked, failed = mlock_shared_mappings(min_bytes=1 << 20)
    assert failed == 0
    assert locked >= tensor.nbytes
    assert " lo " in _vmflags_for(tensor.data_ptr())
