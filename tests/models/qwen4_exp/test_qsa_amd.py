# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.models.qwen4_exp.amd import model as qwen4_exp_model
from vllm.models.qwen4_exp.amd import ple_layer as ple_layer_module
from vllm.models.qwen4_exp.amd import qsa_indexer
from vllm.models.qwen4_exp.amd.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.amd.ops.qsa_prepare import (
    qsa_prepare,
    supports_fused_pre_indexer,
)
from vllm.models.qwen4_exp.amd.qsa_indexer import (
    QSAIndexer,
    apply_qsa_rmsnorm,
    apply_qsa_rope,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx906
from vllm.triton_utils import HAS_TRITON
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparseRuntime,
    HiSparseSlotInvalidator,
    ResolvedHiSparseConfig,
    allocate_pinned_host_pool,
    release_pinned_state,
)
from vllm.v1.kv_cache_interface import KVQuantMode

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD QSA requires ROCm",
)

requires_qsa_kernels = pytest.mark.skipif(
    not HAS_TRITON,
    reason="AMD QSA kernels require Triton",
)


def _tiered_cache(
    host, registered, states, group=None, stride=8, top_k=4, verify_rows=2
):
    capacity = top_k * verify_rows
    runtime = HiSparseRuntime(
        ResolvedHiSparseConfig(
            top_k=top_k, device_buffer_size=capacity, max_union_rows=capacity
        ),
        max_num_reqs=2,
        row_width=host.shape[1],
        kv_dtype=host.dtype,
        device="cuda",
        max_swap_rows=4,
        index_group=group,
    )
    runtime.request_state_indices = states
    runtime.bind_host_cache(host, registered_host_pool=registered)
    handle = HiSparseCacheHandle(runtime)
    # Resident and hot pages interleave with a second layer in the same slab.
    pages = (capacity + 3) // 4
    blocks = 8 + 2 * pages
    backing = torch.zeros(
        blocks * stride * host.stride(0) * host.element_size(),
        dtype=torch.uint8,
        device="cuda",
    )
    layout = dict(
        byte_offset=0,
        block_stride=backing.numel() // blocks,
        num_blocks=blocks,
        block_size=4,
    )
    runtime.bind_hot_cache(
        backing,
        **layout,
        block_table=torch.arange(8, blocks, device="cuda", dtype=torch.int32)
        .view(2, pages)
        .flip(1),
    )
    handle.bind_cache(
        backing,
        **layout,
        block_table=torch.tensor(
            [[0, 5, 0, 0], [0, 6, 0, 0]], device="cuda", dtype=torch.int32
        ),
        slot_mapping=torch.empty(0, device="cuda", dtype=torch.long),
    )
    handle.host_block_table = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8]], device="cuda", dtype=torch.int32
    )
    return handle


@requires_qsa_kernels
def test_hisparse_verify_union_prefetch_and_rewrite():
    """Two layers share a plan but must fetch their own live host payloads."""
    pool, registered = allocate_pinned_host_pool(3 * 4096)
    try:
        states = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
        host = pool[4096:].view(2, 64, 64)
        leader = _tiered_cache(host[0], registered, states)
        group = leader.runtime.index_group
        follower = _tiered_cache(host[1], registered, states, group)
        # Populate only after binding: a copied UVA view would see stale bytes.
        host.copy_(torch.arange(128, dtype=torch.int8).view(2, 64, 1))
        leader.prefetch_decode_group = True
        for i, handle in enumerate((leader, follower)):
            handle.runtime.hot.cache[5:7].fill_(50 + 64 * i)
        reqs = torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.int32)
        valid = torch.tensor([3], device="cuda", dtype=torch.int32)

        def verify(selected, expected):
            indices = torch.tensor(selected, device="cuda", dtype=torch.int32)
            for i, handle in enumerate((leader, follower)):
                handle.runtime.begin_forward()
                physical, counts = handle.resolve_residency(
                    reqs,
                    handle.host_block_table,
                    indices,
                    block_size=4,
                    num_valid_rows=valid,
                    return_valid_counts=True,
                )
                rows = handle.runtime.hot.attention_cache.flatten(0, 1)
                actual = rows[physical].cpu()
                expected_ids = torch.tensor(expected)
                assert torch.equal(physical.cpu() < 0, expected_ids < 0)
                assert torch.equal(counts.cpu(), (expected_ids >= 0).sum(1))
                reference = (expected_ids + i * 64).to(torch.int8)
                mask = expected_ids >= 0
                assert torch.equal(
                    actual[mask], reference[mask][:, None].expand(-1, 64)
                )

        first = [[0, 0, 4, -1], [0, 1, 2, 3], [0, 1, 4, -1], [1, 2, 3, 4]]
        expected = [[4, 4, 50, -1], [4, 5, 6, 7], [20, 21, 50, -1], [-1] * 4]
        verify(first, expected)
        assert group.swap_stats.tolist() == [0, 6]
        verify(first, expected)
        assert group.swap_stats.tolist() == [6, 6]
        # Force replacement with a protected hit spanning both verification rows.
        verify(
            [[0, 8, 9, 10], [11, 12, 13, 14], *first[2:]],
            [[4, 12, 13, 14], [15, 16, 17, 18], *expected[2:]],
        )
        assert group.swap_stats.tolist() == [9, 13]
        HiSparseSlotInvalidator(states)(
            [leader.runtime], torch.tensor([4], device="cuda"), reqs[:1]
        )
        host[:, 4].add_(1)
        verify(first, [[5, 5, 50, -1], [5, 5, 6, 7], *expected[2:]])
        assert group.swap_stats.tolist() == [11, 17]
    finally:
        release_pinned_state([registered])


@requires_qsa_kernels
def test_hisparse_stream_prefill_reuses_two_buffers(monkeypatch):
    """Alternate tiles on a side stream while attention consumes the previous one."""
    from vllm.v1.hisparse import rocm

    pool, registered = allocate_pinned_host_pool(4096)
    try:
        states = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
        host = pool.view(64, 64)
        host.copy_(torch.arange(64).view(64, 1))
        cache = _tiered_cache(host, registered, states)
        cache.runtime.hot.cache[5].fill_(80)
        cache.runtime.hot.cache[6].fill_(81)
        requests = torch.tensor([0, 0, 0, 1, 1], device="cuda", dtype=torch.int32)
        indices = torch.tensor(
            [[i, 4, i, -1] for i in [0, 1, 2, 8, 9]], device="cuda", dtype=torch.int32
        )
        # Two full tiles followed by a one-row tail reusing the first buffer.
        monkeypatch.setattr(rocm, "_PREFILL_BUFFER_BYTES", 2 * 4 * 64)
        stream = torch.Stream(device="cuda")
        addresses = []
        actual = []
        for part, rows, ids in rocm.stream_prefill(
            cache, indices, requests, stream, 32
        ):
            addresses.append(rows.data_ptr())
            assert ids.shape == indices[part].shape
            payload = rows[0, ids.clamp_min(0)].int()
            actual.append(torch.where(ids[..., None] >= 0, payload, -1))
        assert len(addresses) == 3 and addresses[0] == addresses[2] != addresses[1]
        expected = torch.tensor(
            [
                [i, resident, i, -1]
                for i, resident in [(4, 81), (5, 81), (6, 81), (28, 80), (29, 80)]
            ]
        )
        assert torch.equal(
            torch.cat(actual).cpu(), expected[..., None].expand(-1, -1, 64)
        )
    finally:
        release_pinned_state([registered])


@pytest.mark.parametrize("rows", [1024, 4095, 4096, 4097, 8192])
def test_ordered_prefill_budget(rows, monkeypatch):
    from vllm.v1.hisparse import rocm

    host = torch.empty(1, 1024, device="meta", dtype=torch.float16)
    selected = torch.empty(rows, 2051, device="meta", dtype=torch.int32)
    args = host, selected, 1 << 20, 16, (16, 260)
    workspace = rocm.try_allocate_ordered_prefill(*args)
    assert workspace is not None
    tile = workspace.state.shape[0]
    assert 1024 <= tile <= 4096
    assert rows == tile or rows - tile in (tile, tile - 1)
    size = sum(t.nbytes for t in workspace)
    assert size <= 384 << 20
    limit = size + 2 * rocm._PREFILL_BUFFER_BYTES
    monkeypatch.setattr(rocm, "PREFILL_RUNTIME_HEADROOM", limit)
    assert rocm.try_allocate_ordered_prefill(*args) is not None
    monkeypatch.setattr(rocm, "PREFILL_RUNTIME_HEADROOM", limit - 1)
    assert rocm.try_allocate_ordered_prefill(*args) is None


@pytest.mark.parametrize(
    "rows,width,tile,heads",
    [
        (1024, 2051, 1024, 8),
        (1728, 2051, 1728, 8),
        (4032, 2051, 4032, 8),
        (4095, 2051, 4095, 8),
        (4096, 2051, 4096, 8),
        (4097, 2051, 4097, 8),
        (7168, 2051, 7168, 8),
        (8192, 2051, 8192, 8),
        (8191, 3200, 4096, 16),
        (8192, 8195, 0, 0),
    ],
)
def test_ordered_prefill_head_pass_budget(rows, width, tile, heads, monkeypatch):
    from vllm.v1.hisparse import rocm

    host = torch.empty(1, 1024, device="meta", dtype=torch.float16)
    indices = torch.empty(rows, width, device="meta", dtype=torch.int32)
    args = host, indices, 1 << 20, 16, (16, 260)
    workspace = rocm.try_allocate_ordered_prefill(*args, split_heads=True)
    if tile == 0:
        assert workspace is None
        return
    assert workspace is not None
    assert workspace.state.shape == (tile, heads, 260)
    assert workspace.physical.shape == (tile, width)
    assert workspace.slots.shape[-1] == heads * 64
    size = sum(t.nbytes for t in workspace)
    assert size <= 384 << 20
    if heads == 8:
        assert workspace.slots.shape[1] == 65536 + 16384 + rows * 16
        limit = size + 2 * rocm._PREFILL_BUFFER_BYTES
        monkeypatch.setattr(rocm, "PREFILL_RUNTIME_HEADROOM", limit)
        assert rocm.try_allocate_ordered_prefill(*args, split_heads=True) is not None
        monkeypatch.setattr(rocm, "PREFILL_RUNTIME_HEADROOM", limit - 1)
        assert rocm.try_allocate_ordered_prefill(*args, split_heads=True) is None


@pytest.mark.parametrize("split_heads", [False, True])
@pytest.mark.parametrize("fail_at", range(1, 7))
def test_ordered_prefill_allocation_failure(fail_at, split_heads, monkeypatch):
    import weakref

    from vllm.v1.hisparse import rocm

    host = torch.empty(1, 1024, device="meta", dtype=torch.float16)
    selected = torch.empty(8192, 2051, device="meta", dtype=torch.int32)
    alloc = torch.empty
    allocated: list[weakref.ReferenceType[torch.Tensor]] = []

    def oom(*args, **kwargs):
        if len(allocated) + 1 == fail_at:
            if fail_at == 1:
                raise RuntimeError("HIP out of memory")
            raise torch.OutOfMemoryError("injected")
        result = alloc(*args, **kwargs)
        allocated.append(weakref.ref(result))
        return result

    monkeypatch.setattr(torch, "empty", oom)
    args = host, selected, 1 << 20, 16, (16, 260)
    assert rocm.try_allocate_ordered_prefill(*args, split_heads=split_heads) is None
    assert len(allocated) == fail_at - 1
    assert all(ref() is None for ref in allocated)


def test_ordered_prefill_propagates_unrelated_errors(monkeypatch):
    from vllm.v1.hisparse import rocm

    host = torch.empty(1, 1024, device="meta", dtype=torch.float16)
    selected = torch.empty(8192, 2051, device="meta", dtype=torch.int32)

    def invalid(*args, **kwargs):
        raise RuntimeError("invalid device")

    monkeypatch.setattr(torch, "empty", invalid)
    with pytest.raises(RuntimeError, match="invalid device"):
        rocm.try_allocate_ordered_prefill(host, selected, 1 << 20, 16, (16, 260))


@pytest.mark.parametrize(
    "arch,allocator,capturing,eligible",
    [
        ("gfx906:sramecc+", "native", False, True),
        ("gfx942", "native", False, False),
        ("gfx906", "cudaMallocAsync", False, False),
        ("gfx906", "native", True, False),
    ],
)
def test_ordered_prefill_device(arch, allocator, capturing, eligible, monkeypatch):
    monkeypatch.setattr(qsa_ops, "on_gfx906", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName=arch)
    )
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: allocator)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    assert qsa_ops._is_window_device(torch.device("cuda:1")) == eligible


@pytest.mark.parametrize(
    "shape,kv_heads,dtype,eligible",
    [
        ((1024, 16, 256), 2, torch.float16, True),
        ((8192, 16, 256), 2, torch.float16, True),
        ((256, 16, 256), 2, torch.float16, False),
        ((257, 16, 256), 2, torch.float16, True),
        ((320, 16, 256), 2, torch.float16, True),
        ((512, 16, 256), 2, torch.float16, True),
        ((513, 16, 256), 2, torch.float16, True),
        ((1023, 16, 256), 2, torch.float16, True),
        ((8193, 16, 256), 2, torch.float16, False),
        ((1024, 8, 256), 1, torch.float16, False),
        ((512, 8, 256), 1, torch.float16, False),
        ((576, 8, 256), 1, torch.float16, False),
        ((4096, 8, 256), 1, torch.float16, False),
        ((4097, 8, 256), 1, torch.float16, False),
        ((8192, 8, 256), 1, torch.float16, False),
        ((1024, 16, 128), 2, torch.float16, False),
        ((1024, 16, 256), 1, torch.float16, False),
        ((1024, 16, 256), 2, torch.bfloat16, False),
        ((1024, 16, 256), 2, torch.int8, False),
        ((1024, 16, 256), 2, torch.uint8, False),
    ],
)
def test_ordered_prefill_geometry(shape, kv_heads, dtype, eligible, monkeypatch):
    monkeypatch.setattr(qsa_ops, "_is_window_device", lambda _: True)
    q_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float16
    q = torch.empty(shape, device="meta", dtype=q_dtype)
    kv = torch.empty(1, 1, 1024, device="meta", dtype=dtype)
    assert qsa_ops.supports_qsa_window(q, kv, kv_heads) == eligible
    head_pass = shape[1:] == (8, 256) and 512 < shape[0] <= 8192 and kv_heads == 1
    assert qsa_ops.supports_qsa_window(q, kv, kv_heads, staged=True) == (
        eligible or head_pass
    )


@pytest.mark.parametrize("name", ["bounds", "state", "indices", "requests"])
@pytest.mark.parametrize("problem", ["dtype", "shape", "strides", "device"])
def test_ordered_prefill_invalid_metadata(name, problem):
    rows = 1024
    q = torch.empty(rows, 16, 256, dtype=torch.float16, device="meta")
    data = dict(
        indices=torch.empty(rows, 2051, dtype=torch.int32, device="meta"),
        requests=torch.empty(rows, dtype=torch.int32, device="meta"),
        bounds=torch.empty(2, rows, dtype=torch.int32, device="meta"),
        state=torch.empty(rows, 16, 260, dtype=torch.float32, device="meta"),
    )
    value = data[name]
    qsa_ops._validate_qsa_window(q, **data)
    if problem == "dtype":
        data[name] = value.half()
    elif problem == "shape":
        data[name] = value[:-1]
    elif problem == "strides":
        data[name] = torch.empty((*value.shape, 2), device="meta", dtype=value.dtype)[
            ..., 0
        ]
    else:
        data[name] = torch.empty_like(value, device="cpu")
    with pytest.raises(ValueError, match="window"):
        qsa_ops._validate_qsa_window(q, **data)


@requires_qsa_kernels
def test_hisparse_ordered_prefill_preserves_reduction_groups(monkeypatch):
    """Mixed resident and host groups cross windows and skip empty intervals."""
    from vllm.v1.hisparse import rocm

    pool, registered = allocate_pinned_host_pool(64 * 64)
    try:
        host = pool.view(64, 64)
        host.copy_(torch.arange(64).view(-1, 1))
        cache = _tiered_cache(
            host,
            registered,
            torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            stride=6,
        )
        cache.runtime.hot.cache[6].fill_(80)
        indices = torch.tensor(
            [[0, 1, 2, 5, 6, 7, 10, 11, 15], [1, 3, 8, 10, 13, 14, -1, -1, -1]],
            dtype=torch.int32,
            device="cuda",
        )
        requests = torch.zeros(2, dtype=torch.int32, device="cuda")
        monkeypatch.setattr(rocm, "_PREFILL_BUFFER_BYTES", 2 * 64)
        workspace = rocm.try_allocate_ordered_prefill(
            cache.runtime.cache_ops.host, indices, 16, 4, (1, 1)
        )
        assert workspace is not None
        actual = torch.full_like(indices, -2)
        columns = torch.arange(indices.shape[1], device="cuda") // 4
        for part, ids, bounds in rocm.stream_ordered_prefill(
            cache, indices, requests, workspace, 4
        ):
            assert part == 0
            active = (columns >= bounds[0, :, None]) & (columns < bounds[1, :, None])
            payload = torch.where(ids >= 0, workspace.slots[0, ids, 0].int(), -1)
            actual = torch.where(active, payload, actual)
        expected = torch.tensor(
            [[4, 5, 6, 80, 80, 80, 14, 15, 19], [5, 7, 12, 14, 17, 18, -1, -1, -1]],
            dtype=torch.int32,
        )
        assert torch.equal(actual.cpu(), expected)
    finally:
        release_pinned_state([registered])


@requires_qsa_kernels
@pytest.mark.parametrize(
    "rows,decodes,split",
    [
        (1728, 0, 0),
        (4032, 0, 0),
        (4095, 0, 0),
        (4096, 0, 0),
        (4097, 0, 0),
        (4035, 3, 0),
        (323, 3, 0),
        (3457, 0, 1728),
    ],
)
def test_hisparse_window_head_pass_matches_row_stream(
    rows, decodes, split, monkeypatch
):
    """Cross both shared and private overflow with distinct K/V heads."""
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAHiSparseMetadata
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
    from vllm.v1.hisparse import rocm

    pool, registered = allocate_pinned_host_pool(64 * 1024 * 2)
    try:
        set_random_seed(510)
        host = pool.view(torch.float16).view(64, 1024).normal_()
        requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
        states = requests.new_tensor([1, 0] if decodes else [0, 1])
        if split:
            requests[split:] = 1
        if decodes:
            requests[decodes:] = 1
        # The short tail still needs enough selections to amortize staging.
        width = 2051 if rows - decodes <= 512 else 129
        cache = _tiered_cache(
            host, registered, states, stride=6, top_k=width, verify_rows=3
        )
        cache.all_context_pages_on_device = False
        cache.view.cache[5].normal_()
        # Only the selected logical pages need source payloads.
        source = requests.new_zeros((1, 24576))
        source[0, [0, 1, 16383, 16384, 20480, 20481]] = requests.new_tensor(
            [1, 2, 3, 4, 5, 6]
        )
        if decodes:
            source = torch.cat([source.new_full(source.shape, 7), source])
        if split:
            source = torch.cat([source, source.new_full(source.shape, 7)])
        cache.host_block_table = source
        selected = requests.new_full((rows, width), -1)
        selected[:, :8] = torch.arange(8, device="cuda")
        selected[:, 8:16] = torch.arange(65532, 65540, device="cuda")
        selected[:, 16:20] = torch.arange(81924, 81928, device="cuda")
        selected[1::2, 12:16] = torch.arange(81920, 81924, device="cuda")
        selected[0].fill_(-1)
        if decodes:
            selected[:decodes, 4:] = -1
            selected[:decodes, :4] = torch.arange(4, device="cuda")
        metadata = Qwen4ExpQSAHiSparseMetadata(
            num_actual_tokens=rows,
            max_query_len=rows - decodes,
            block_table=source,
            slot_mapping=requests.new_empty(0),
            num_reqs=source.shape[0],
            num_decodes=int(bool(decodes)),
            num_decode_tokens=decodes,
            block_size=4,
            req_id_per_token=requests,
            query_start_loc=requests.new_tensor(
                [0, decodes or split, rows] if decodes or split else [0, rows]
            ),
            prefill=None,
            prefill_row_bound=196608 if split else 98304,
            prefill_spans=((0, split, 98304), (split, rows, 98304)) if split else (),
        )
        layer = torch.nn.Module()
        layer.topk_indices_buffer = selected
        layer.index_group = HiSparseMLAIndexGroup(
            logical_topk_indices=selected,
            physical_topk_indices=torch.empty_like(selected),
            valid_topk_counts=requests[:1],
            side_stream=cache.runtime.index_group.copy_stream,
            logical_topk_ready=torch.Event(),
            physical_topk_ready=torch.Event(),
            has_indexer=True,
            caches=[cache],
            prefill_stream=torch.Stream(device="cuda"),
        )
        impl = Qwen4ExpQSAImpl(16, 256, 256**-0.5, 2, "float16")
        query = torch.randn(rows, 16, 256, device="cuda", dtype=torch.float16)

        def run():
            cache.prepare_group_for_batch(metadata)
            return impl.forward(
                layer,
                query,
                host,
                metadata,
                torch.empty_like(query),
                token_to_req=requests,
                query_positions=requests.long() + 98303,
            )

        windows = []
        allocate = rocm.try_allocate_ordered_prefill

        def record(host, indices, *args, **kwargs):
            workspace = allocate(host, indices, *args, **kwargs)
            if workspace is not None:
                windows.append(indices.shape[0])
            return workspace

        monkeypatch.setattr(rocm, "try_allocate_ordered_prefill", record)
        actual = run()
        if split:
            assert windows == [split, rows - split]
        sample = torch.tensor([1, rows - 2] if decodes else [rows - 2], device="cuda")
        if split:
            sample = requests.new_tensor([split - 1, rows - 2], dtype=torch.long)
        impl.draft_rows = sample
        draft = run()
        torch.testing.assert_close(draft[sample], actual[sample], rtol=0, atol=0)
        assert torch.count_nonzero(draft[-1]) == 0
        impl.draft_rows = None
        monkeypatch.setattr(rocm, "PREFILL_RUNTIME_HEADROOM", 0)
        expected = run()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        release_pinned_state([registered])


@requires_qsa_kernels
@pytest.mark.parametrize("stride", [6, 8])
def test_hisparse_qsa_strided_decode_and_prefill(stride):
    """Physical IDs include inter-page padding, even a fraction of a page."""
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAHiSparseMetadata
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    pool, registered = allocate_pinned_host_pool(64 * 128 * 2)
    try:

        def ints(data):
            return torch.tensor(data, dtype=torch.int32, device="cuda")

        host = pool.view(torch.float16).view(64, 128)
        host.copy_(torch.arange(64).view(64, 1))
        cache = _tiered_cache(host, registered, ints([1, 0]), stride=stride)
        cache.all_context_pages_on_device = False
        cache.runtime.hot.cache[5:7].fill_(80)
        # One decode request and a three-row prefill with different residency.
        selected = ints(
            [[4, -1, -1, -1], [0, -1, -1, -1], [5, -1, -1, -1], [9, -1, -1, -1]]
        )
        requests = ints([0, 1, 1, 1])
        metadata = Qwen4ExpQSAHiSparseMetadata(
            num_actual_tokens=4,
            max_query_len=3,
            block_table=cache.host_block_table,
            slot_mapping=ints([]),
            num_reqs=2,
            num_decodes=1,
            num_decode_tokens=1,
            block_size=4,
            req_id_per_token=requests,
            query_start_loc=ints([0, 1, 4]),
            prefill=None,
            prefill_row_bound=10,
        )
        layer = torch.nn.Module()
        layer.topk_indices_buffer = selected
        layer.index_group = HiSparseMLAIndexGroup(
            logical_topk_indices=selected,
            physical_topk_indices=torch.empty_like(selected),
            valid_topk_counts=ints([0]),
            side_stream=cache.runtime.index_group.copy_stream,
            logical_topk_ready=torch.Event(),
            physical_topk_ready=torch.Event(),
            has_indexer=True,
            caches=[cache],
            prefill_stream=torch.Stream(device="cuda"),
        )
        cache.prepare_group_for_batch(metadata)
        impl = Qwen4ExpQSAImpl(8, 64, 64**-0.5, 1, "float16")
        q = torch.zeros(4, 8, 64, device="cuda", dtype=torch.float16)
        out = impl.forward(
            layer, q, host, metadata, torch.empty_like(q), token_to_req=requests
        )
        expected = q.new_tensor([80, 20, 80, 29])[:, None, None].expand_as(q)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    finally:
        release_pinned_state([registered])


@pytest.fixture
def cpu_dist_init(tmp_path, default_vllm_config):
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=(tmp_path / "qsa-rank").as_uri(),
        local_rank=0,
        backend="gloo",
    )
    try:
        initialize_model_parallel(1, 1)
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def test_qsa_post_load_refreshes_checkpoint_scales(tmp_path, dist_init) -> None:
    from transformers import Qwen4ExpTextConfig

    from vllm.config import (
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention

    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=1,
        ple_layer_ids=[],
    )
    config.save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), dtype="half", max_model_len=128)
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            is_encoder_decoder=False,
        ),
    )
    with set_current_vllm_config(vllm_config):
        layer = Qwen4ExpQSAAttention(
            vllm_config=vllm_config,
            config=config,
            layer_id=0,
            prefix="model.layers.0.self_attn",
        )
        layer.load_state_dict(
            {"_k_scale": torch.tensor(0.5), "_v_scale": torch.tensor(0.25)},
            strict=False,
        )
        process_weights_after_loading(
            torch.nn.Sequential(layer), model_config, torch.device("cpu")
        )
    assert layer._k_scale_float == 0.5
    assert layer._v_scale_float == 0.25


@pytest.mark.parametrize(
    ("mode", "expected_content_bytes"),
    [
        (KVQuantMode.INT4_PER_TOKEN_HEAD, 264),
        (KVQuantMode.INT8_PER_TOKEN_HEAD, 520),
        (KVQuantMode.FP8_PER_TOKEN_HEAD, 520),
    ],
)
def test_qsa_quantized_spec_counts_storage_bytes(
    mode: KVQuantMode, expected_content_bytes: int
) -> None:
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.kv_cache_interface import AttentionSpec

    spec = AttentionSpec(
        block_size=1,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.float16,
        kv_quant_mode=mode,
    )

    packed = TritonAttentionBackend.customize_spec(spec)

    assert packed.state_content_bytes == expected_content_bytes
    assert packed.page_size_bytes == 2 * expected_content_bytes


def test_hybrid_int4_kv_sizing_uses_primary_qsa_page(tmp_path, cpu_dist_init) -> None:
    from transformers import Qwen4ExpTextConfig

    from vllm.config import (
        CacheConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpModel
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSABackend
    from vllm.platforms.interface import Platform
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_hidden_layers=2,
        layer_types=["indexed_attention", "linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=2,
        hc_lowrank=16,
        max_position_embeddings=128,
        eos_token_id=1,
        ple_layer_ids=[],
    )
    config.save_pretrained(tmp_path)
    cache_config = CacheConfig(block_size=80, cache_dtype="int4_per_token_head")
    model_config = ModelConfig(model=str(tmp_path), dtype="half", max_model_len=128)
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            is_encoder_decoder=False,
        ),
    )
    with set_current_vllm_config(vllm_config):
        Qwen4ExpModel(vllm_config=vllm_config, prefix="model")
        Platform.update_block_size_for_backend(vllm_config)
        primary_page_bytes = Qwen4ExpQSABackend.customize_spec(
            AttentionSpec(
                block_size=1,
                num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
                head_size=model_config.get_head_size(),
                dtype=model_config.dtype,
                kv_quant_mode=get_kv_quant_mode(cache_config.cache_dtype),
            )
        ).page_size_bytes

    assert model_config.is_hybrid
    assert cache_config.mamba_page_size_padded == (
        cache_config.block_size * primary_page_bytes
    )


@pytest.mark.parametrize("indexer_budget", [16, 32])
def test_qsa_model_reuses_topk_storage_without_aliasing_draft(
    tmp_path, cpu_dist_init, indexer_budget: int
) -> None:
    from transformers import Qwen4ExpTextConfig

    from vllm.config import (
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpModel
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention

    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_hidden_layers=2,
        layer_types=["indexed_attention", "indexed_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=2,
        hc_lowrank=16,
        max_position_embeddings=128,
        eos_token_id=1,
        ple_layer_ids=[],
    )
    config.save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype="half", max_model_len=128, enforce_eager=True
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            is_encoder_decoder=False,
        ),
    )
    with set_current_vllm_config(vllm_config):
        model = Qwen4ExpModel(vllm_config=vllm_config, prefix="model")
        draft = Qwen4ExpQSAAttention(
            vllm_config=vllm_config,
            config=config,
            layer_id=2,
            prefix="draft.layers.2.self_attn",
        )
    buffers = [layer.self_attn.topk_indices_buffer for layer in model.layers]
    assert buffers[0] is buffers[1]
    assert draft.topk_indices_buffer is not buffers[0]
    expected = 128 * (indexer_budget + 4 - 1) * torch.int32.itemsize
    storage_bytes = sum(
        {buffer.data_ptr(): buffer.nbytes for buffer in buffers}.values()
    )
    assert storage_bytes == expected
    buffers[0].fill_(7)
    assert torch.equal(buffers[0], torch.full_like(buffers[0], 7))
    assert torch.equal(buffers[1], buffers[0])

    for rows in (12, 64, 8):
        model.resize_forward_buffers(rows)
        assert model.topk_indices_buffer is buffers[0] is buffers[1]
        assert buffers[0].shape == (rows, indexer_budget + 3)
        assert buffers[0].untyped_storage().nbytes() == expected * rows // 128
        assert draft.topk_indices_buffer.shape[0] == 128


def test_qwen4_mtp_hidden_output_copies_into_resized_buffer(monkeypatch) -> None:
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM, Qwen4ExpModel

    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(qwen4_exp_model, "get_pp_group", lambda: pp_group)

    class Backbone(torch.nn.Module):
        forward = torch.compile(
            Qwen4ExpModel.forward, backend="aot_eager", fullgraph=True
        )
        resize_forward_buffers = Qwen4ExpModel.resize_forward_buffers

        mono_forward = Qwen4ExpModel.mono_forward
        mono = None
        _aux_hidden_state_source = "hc_mean"
        aux_hidden_state_layers = ()

    def mix(hidden_states):
        return hidden_states, hidden_states[:, :2], None

    backbone = Backbone()
    backbone.config = SimpleNamespace(hc_count=2, hidden_size=2)
    backbone.layers = torch.nn.ModuleList()
    backbone.start_layer = backbone.end_layer = 0
    backbone.use_hc_sequence_parallel = False
    backbone.return_mtp_hidden = True
    backbone.hyper_connection_mixer = SimpleNamespace(mix=mix)
    backbone.topk_indices_buffer = None
    backbone._mtp_hidden_buffer = torch.zeros(8, 4)
    model = SimpleNamespace(model=backbone)
    inputs_embeds = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    positions = torch.arange(3)
    expected_mtp = inputs_embeds.repeat(1, 2)
    sample_hidden, mtp_hidden = backbone(None, positions, inputs_embeds=inputs_embeds)
    torch.testing.assert_close(sample_hidden, inputs_embeds)
    torch.testing.assert_close(mtp_hidden, expected_mtp)

    original_storage = backbone._mtp_hidden_buffer.view_as(backbone._mtp_hidden_buffer)
    backbone.resize_forward_buffers(4)
    backbone._mtp_hidden_buffer.fill_(float("nan"))
    output = Qwen4ExpForCausalLM.forward(
        model, None, positions, inputs_embeds=inputs_embeds
    )
    torch.testing.assert_close(output, inputs_embeds)
    torch.testing.assert_close(backbone._mtp_hidden_buffer[:3], expected_mtp)
    assert backbone._mtp_hidden_buffer[3].isnan().all()
    assert original_storage.count_nonzero() == 0


def test_qsa_rope_cache_trims_shared_default_angles_before_capture(
    tmp_path, cpu_dist_init
) -> None:
    from transformers import Qwen4ExpTextConfig

    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention

    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=1,
        ple_layer_ids=[],
        max_position_embeddings=512,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    config.save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="half", max_model_len=128),
    )
    vllm_config.cache_config.enable_extensible_kv_cache = True
    with set_current_vllm_config(vllm_config):
        target, draft, other = [
            Qwen4ExpQSAAttention(
                vllm_config=vllm_config,
                config=config,
                layer_id=i,
                prefix=f"model.layers.{i}.self_attn",
            )
            for i in range(3)
        ]
        original = other.rotary_emb.cos_sin_cache
        assert target.rotary_emb is draft.rotary_emb is other.rotary_emb
        trimmed: dict[RotaryEmbedding, RotaryEmbedding] = {}
        target.trim_rope_cache(130, trimmed)
        draft.trim_rope_cache(130, trimmed)

    assert target.rotary_emb is target.indexer.rotary_emb is draft.rotary_emb
    assert draft.rotary_emb is draft.indexer.rotary_emb
    assert other.rotary_emb.cos_sin_cache is original
    assert original.shape == (512, 64)
    cache = target.rotary_emb.cos_sin_cache
    assert cache.shape == (130, 64)
    assert cache.untyped_storage().nbytes() == cache.nbytes
    torch.testing.assert_close(cache, original[:130], rtol=0, atol=0)


def test_ple_ngram_embedding_custom_op_uses_resident_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.ple"
    layer = ple_layer_module.Qwen4ExpPLELayer.__new__(ple_layer_module.Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.ple_embedding = torch.nn.Module()
    layer.ple_embedding.ngram_embedding = torch.nn.Embedding(8, 3)
    context = SimpleNamespace(no_compile_layers={layer_name: layer})
    monkeypatch.setattr(ple_layer_module, "get_forward_context", lambda: context)

    ngram_ids = torch.tensor([[0, 1], [2, 3]])
    output = torch.empty(2, 6)
    ple_layer_module.qwen4_exp_amd_ple_ngram_embedding(
        ngram_ids,
        output,
        layer_name,
    )

    expected = layer.ple_embedding.ngram_embedding(ngram_ids).flatten(-2)
    torch.testing.assert_close(output, expected)


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    output = torch.zeros_like(q)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    for row in range(q.shape[0]):
        logical = logical_indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = token_to_req[row].long()
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = k_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        values = v_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys.float())
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values.float()).to(
            q.dtype
        )
    return output


def test_qsa_rope_uses_platform_dispatch() -> None:
    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    positions = torch.tensor([0, 1])
    calls = []

    def apply_rotary_emb(
        rotary_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        calls.append((rotary_input, cos, sin))
        return rotary_input + 1

    rotary_emb = SimpleNamespace(
        rotary_dim=2,
        apply_rotary_emb=apply_rotary_emb,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(2, 4),
    )

    output = apply_qsa_rope(rotary_emb, positions, tensor)

    assert len(calls) == 1
    torch.testing.assert_close(output[..., :2], tensor[..., :2] + 1)
    torch.testing.assert_close(output[..., 2:], tensor[..., 2:])


def test_qsa_rmsnorm_uses_portable_implementation(default_vllm_config) -> None:
    norm = GemmaRMSNorm(4, eps=1e-6)
    norm.weight.data.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    output = apply_qsa_rmsnorm(norm, tensor)

    torch.testing.assert_close(output, norm.forward_native(tensor))


def _make_attn(*, use_fused: bool) -> SimpleNamespace:
    """The main-attention fields the fused QSA prepare reads from its owner."""
    return SimpleNamespace(
        use_fused_qsa_prepare=use_fused,
        kv_cache=torch.zeros(1, 2, 16, 8),
        kv_cache_dtype="auto",
        head_dim=4,
        q_norm=GemmaRMSNorm(4, eps=1e-6),
        k_norm=GemmaRMSNorm(4, eps=1e-6),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )


def _make_indexer(
    monkeypatch: pytest.MonkeyPatch, *, use_fused: bool, num_tokens: int = 2
) -> QSAIndexer:
    """A QSAIndexer whose unfused path runs for real, with no projection weights.

    Both branches have to be reachable: a fused-path test is only meaningful if
    the unfused one it replaces would otherwise have executed.
    """
    heads, head_dim = 2, 4
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads = heads
    indexer.index_kv_heads = 1
    indexer.index_head_dim = head_dim
    indexer.compress_ratio = 2
    indexer.indexer_dtype = torch.bfloat16
    indexer.use_fused_pre_indexer = use_fused
    indexer.skip_topk = True
    indexer.index_qk_proj = lambda hidden_states: (
        torch.zeros(hidden_states.shape[0], (heads + 1) * head_dim),
        None,
    )
    indexer.q_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.k_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.zeros(16, head_dim),
        rotary_dim=head_dim // 2,
        apply_rotary_emb=lambda tensor, cos, sin: tensor,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(16, head_dim),
    )
    # The raw cache's full width carries the MRoPE position tail that the fused
    # kernel writes; key_cache is only the leading key columns.
    indexer.raw_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 4, 1, head_dim + 12),
        key_cache=torch.zeros(1, 4, 1, head_dim),
        cache_rope_positions=True,
        rope_position_offset=head_dim,
    )
    indexer.compressed_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 2, 1, head_dim)
    )
    raw_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        logical_positions=torch.arange(num_tokens),
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
    )
    compressed_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        k_work_metadata=torch.zeros(1, 2, dtype=torch.int32),
    )
    monkeypatch.setattr(
        indexer, "_metadata", lambda: (raw_metadata, compressed_metadata)
    )
    indexer.test_metadata = (raw_metadata, compressed_metadata)
    return indexer


@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_fused_prepare_replaces_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=True)
    attn = _make_attn(use_fused=True)
    calls = []
    main_outputs = (torch.empty(0), torch.empty(0))

    def fake_prepare(*args, **kwargs):
        calls.append((args, kwargs))
        return main_outputs

    monkeypatch.setattr(qsa_indexer, "qsa_prepare", fake_prepare)
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: pytest.fail("fused path ran the unfused chain"),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)
    qkv = torch.zeros(4, 16)
    slot_mapping = torch.arange(4)
    gate_out = torch.empty(4, 1, 4)

    actual, actual_main = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=attn,
        qkv=qkv,
        slot_mapping=slot_mapping,
        gate_out=gate_out,
    )

    assert actual is rows
    assert actual_main is main_outputs
    assert len(calls) == 1
    args, kwargs = calls[0]
    passed = inspect.signature(qsa_prepare).bind(*args, **kwargs).arguments
    _, compressed_metadata = indexer.test_metadata
    # The kernel addresses the raw cache at its full width and writes the MRoPE
    # position tail itself, so it needs kv_cache, not the key_cache view.
    assert passed["state_cache"] is indexer.raw_key_cache.kv_cache
    assert passed["compressed_cache"] is indexer.compressed_key_cache.kv_cache
    assert passed["k_work_metadata"] is compressed_metadata.k_work_metadata
    assert passed["compress_ratio"] == indexer.compress_ratio
    assert passed["rope_pos_offset"] == indexer.index_head_dim
    # Main attention: only the real tokens, the vLLM cache viewed per token,
    # and the gate landing in the caller's buffer.
    assert passed["main_qkv"].shape[0] == 2
    assert passed["main_qkv"].data_ptr() == qkv.data_ptr()
    assert passed["main_slot_mapping"].shape == (2,)
    assert passed["main_kv_cache"].shape == (1, 16, 2, 8)
    assert passed["main_head_dim"] == attn.head_dim
    assert passed["main_kv_cache"].data_ptr() == attn.kv_cache.data_ptr()
    assert passed["main_gate_out"].shape[0] == 2
    assert passed["main_gate_out"].data_ptr() == gate_out.data_ptr()
    assert passed["main_q_norm_weight"] is attn.q_norm.weight
    assert passed["main_k_norm_weight"] is attn.k_norm.weight


@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_unsupported_config_keeps_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=False)
    monkeypatch.setattr(
        qsa_indexer,
        "qsa_prepare",
        lambda *args, **kwargs: pytest.fail("unfused path ran the fused kernel"),
    )
    updates = []
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: updates.append(args),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)

    actual, main_outputs = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=_make_attn(use_fused=False),
    )

    assert actual is rows
    assert main_outputs is None
    assert len(updates) == 1


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, True, id="qwen3_8_flash_next"),
        pytest.param({"is_neox_style": False}, False, id="not-neox"),
        pytest.param({"rotary_dim": 128}, False, id="rotary-dim"),
        pytest.param({"mrope_interleaved": False}, False, id="mrope-not-interleaved"),
        pytest.param({"mrope_section": (11, 11, 10, 0)}, False, id="mrope-section-len"),
    ],
)
def test_fused_pre_indexer_gate_is_config_shaped(overrides, expected) -> None:
    # Qwen3.8-Flash-Next's indexer geometry, which both vendors satisfy.
    rotary = SimpleNamespace(
        rotary_dim=64,
        is_neox_style=True,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    for name, value in overrides.items():
        setattr(rotary, name, value)

    assert (
        supports_fused_pre_indexer(
            rotary, head_dim=128, num_kv_heads=1, compress_ratio=4
        )
        is expected
    )


@pytest.mark.parametrize("k", [1, 7, 64, 129, 1024])
@pytest.mark.parametrize("have_topk", [False, True])
@requires_qsa_kernels
def test_ordered_qsa_groups(k: int, have_topk: bool):
    from vllm.triton_utils import triton

    lengths = [0, 1, k, k + 1, 2 * k + 33]
    columns = lengths[-1]
    scores = torch.randint(-4, 5, (len(lengths), columns)).float()
    scores[3].fill_(float("-inf"))
    scores[4, ::5] = -0.0
    device_scores = torch.empty(len(lengths), columns * 2, device="cuda")[:, ::2]
    device_scores.copy_(scores)
    device_lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    result = torch.empty((len(lengths), k), device="cuda", dtype=torch.int32)
    k_tile = triton.next_power_of_2(k)
    if have_topk:
        qsa_ops.ops.top_k_per_row_decode(
            device_scores,
            1,
            device_lengths,
            result,
            len(lengths),
            device_scores.stride(0),
            device_scores.stride(1),
            k,
        )
    qsa_ops._qsa_select_ordered_groups[(len(lengths),)](
        device_scores,
        device_lengths,
        result,
        *device_scores.stride(),
        result.stride(0),
        columns,
        K=k,
        K_TILE=k_tile,
        TILE=128 if have_topk else triton.next_power_of_2(columns),
        HAVE_TOPK=have_topk,
    )
    expected = torch.full_like(result, -1, device="cpu")
    for i, length in enumerate(lengths):
        selected = scores[i, :length].argsort(descending=True, stable=True)[:k]
        expected[i, : selected.numel()] = selected.sort().values
    torch.testing.assert_close(result.cpu(), expected)


@requires_qsa_kernels
def test_long_qsa_group_selection_is_stable_and_causal():
    ratio, budget, columns = 4, 2048, 32781
    # Cutoff ties span tiles. A high-scoring final group becomes visible only
    # when its last token arrives, and the next token starts a new tail.
    scores = torch.zeros((columns + 31) // 32 * 32)
    scores[::37] = 1
    scores[::257] = 2
    scores[columns - 1] = 3
    keys = scores.view(-1, 32, 1, 1).expand(-1, -1, 1, 32)
    keys = keys.to(device="cuda", dtype=torch.float16).contiguous()
    pages = torch.arange(len(keys), device="cuda", dtype=torch.int32)[None]
    end = columns * ratio
    positions = [62, end - 2, end - 1, end]
    rows = len(positions)
    actual = qsa_ops.qsa_select_paged_tokens(
        torch.ones((rows, 2, 32), device="cuda", dtype=torch.float16),
        keys,
        pages,
        torch.zeros(rows, device="cuda", dtype=torch.int32),
        torch.tensor(positions, device="cuda"),
        torch.tensor([end + 1], device="cuda", dtype=torch.int32),
        budget,
        ratio,
        max_seq_len=end + 1,
    )
    expected = torch.full_like(actual, -1, device="cpu")
    for row, pos in enumerate(positions):
        visible = (pos + 1) // ratio
        ranked = scores[:visible].argsort(descending=True, stable=True)
        groups = ranked[: budget // ratio].sort().values
        tokens = (groups[:, None] * ratio + torch.arange(ratio)).flatten()
        tail = torch.arange(visible * ratio, pos + 1)
        expected[row, : len(tokens) + len(tail)] = torch.cat((tokens, tail))
    torch.testing.assert_close(actual.cpu(), expected)


def test_qsa_selection_uses_portable_topk_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = 2
    token_topk = 8
    compress_ratio = 4
    block_topk = token_topk // compress_ratio
    blocks = torch.empty((rows, block_topk), dtype=torch.int32)
    visible_blocks = torch.tensor([4, 6], dtype=torch.int32)
    logits = torch.empty((rows, 8), dtype=torch.float32)
    selection_output = torch.empty(
        (rows, token_topk + compress_ratio - 1), dtype=torch.int32
    )
    topk_call: dict[str, Any] = {}

    monkeypatch.setattr(
        qsa_ops,
        "qsa_mqa_paged",
        lambda *args, **kwargs: (logits, visible_blocks),
    )
    monkeypatch.setattr(qsa_ops.current_platform, "is_cuda", lambda: False)

    def top_k_per_row_decode(
        topk_logits,
        next_n,
        seq_lens,
        raw_topk_indices,
        num_rows,
        stride0,
        stride1,
        topk_tokens,
    ) -> None:
        topk_call.update(
            logits=topk_logits,
            next_n=next_n,
            seq_lens=seq_lens,
            raw_topk_indices=raw_topk_indices,
            num_rows=num_rows,
            strides=(stride0, stride1),
            topk_tokens=topk_tokens,
        )
        raw_topk_indices.zero_()

    def expand_qsa_block_indices(*args) -> None:
        args[-1].fill_(-1)

    monkeypatch.setattr(qsa_ops.ops, "top_k_per_row_decode", top_k_per_row_decode)
    monkeypatch.setattr(
        qsa_ops,
        "expand_qsa_block_indices_cuda",
        expand_qsa_block_indices,
    )

    output = qsa_ops.qsa_select_paged_tokens(
        torch.empty((rows, 1, 1)),
        torch.empty((1, 4, 1, 1)),
        torch.empty((1, 2), dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.arange(rows, dtype=torch.int32),
        torch.tensor([8], dtype=torch.int32),
        token_topk,
        compress_ratio,
        selection_output,
    )

    assert output is selection_output
    assert torch.all(output == -1)
    assert topk_call["logits"] is logits
    assert topk_call["next_n"] == 1
    assert topk_call["seq_lens"] is visible_blocks
    assert topk_call["raw_topk_indices"].shape == blocks.shape
    assert topk_call["num_rows"] == rows
    assert topk_call["strides"] == (logits.stride(0), logits.stride(1))
    assert topk_call["topk_tokens"] == block_topk


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_lengths: torch.Tensor,
) -> torch.Tensor:
    pages = page_table.index_select(0, token_to_req.long()).long()
    keys = k_cache[pages, :, 0, :].flatten(1, 2)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys.float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    positions = torch.arange(keys.shape[1], device=q.device).unsqueeze(0)
    return logits.masked_fill(positions >= visible_lengths.unsqueeze(1), -torch.inf)


def _indexer_tensor(shape: tuple[int, ...], dtype: str) -> torch.Tensor:
    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8": current_platform.fp8_dtype(),
    }[dtype]
    return torch.randn(shape, device="cuda").to(torch_dtype)


class _KernelSpy:
    """Counts launches of a Triton kernel."""

    def __init__(self, kernel) -> None:
        self.kernel = kernel
        self.launches = 0

    def __getitem__(self, grid):
        self.launches += 1
        return self.kernel[grid]


@requires_qsa_kernels
@pytest.mark.parametrize("rows", [3, 24])
def test_qsa_row_scores_cross_grid_strides(rows):
    set_random_seed(0)
    # Different visible lengths in the same captured grid, including
    # a partially filled last tile and a query without visible keys.
    page_size = 144
    pages = 257
    q = torch.randn((rows, 4, 128), device="cuda", dtype=torch.float16)
    cache = torch.randn((pages, page_size, 1, 128), device="cuda", dtype=q.dtype)
    table = torch.randint(pages, (3, pages), device="cuda", dtype=torch.int32)
    reqs = torch.arange(rows, device="cuda", dtype=torch.int32) % 3
    lengths = torch.tensor(
        [1, 4127, 4 * pages * page_size - 9], device="cuda", dtype=torch.int32
    )
    positions = lengths[reqs.long()].long() - 1
    actual, visible = qsa_ops.qsa_mqa_paged(
        q, cache, table, reqs, positions, lengths, 4, single_row_decode=True
    )
    expected_counts = lengths[reqs.long()] // 4
    torch.testing.assert_close(visible, expected_counts, rtol=0, atol=0)
    expected = _qsa_mqa_paged_reference(q, cache, table, reqs, expected_counts)
    columns = torch.arange(actual.shape[1], device=q.device)
    actual.masked_fill_(columns >= visible[:, None], -torch.inf)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@requires_qsa_kernels
@pytest.mark.parametrize("rows_profile", [3, 4], ids=["cdna3_rows", "cdna4_rows"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp8"])
@pytest.mark.parametrize("case", ["mixed", "decode1", "decode_max", "decode_over"])
def test_qsa_mqa_paged_matches_reference(
    monkeypatch: pytest.MonkeyPatch, rows_profile: int, dtype: str, case: str
) -> None:
    # mixed: a prefill chunk, a decode request and rows with nothing visible
    # share one 16-row block of the tiled kernel, whose widest row sees 257
    # columns (one past a 64-column block). decode*: one row per request,
    # lengths ending mid-page; up to the profile's max rows use the one-row
    # kernel with that profile's tile, one more uses the tiled kernel. The
    # profile is forced for this GPU's CDNA version, so the tiled kernel's
    # dot dtype still follows the hardware. gfx906 uses row scoring here.
    profile = qsa_ops._ROWS_KERNEL_PROFILES[rows_profile]
    monkeypatch.setattr(
        qsa_ops, "_ROWS_KERNEL_PROFILES", {qsa_ops.get_cdna_version(): profile}
    )
    max_rows = profile[0]
    spy = _KernelSpy(qsa_ops._qsa_mqa_paged_rows_kernel)
    monkeypatch.setattr(qsa_ops, "_qsa_mqa_paged_rows_kernel", spy)
    set_random_seed(0)
    page_size, compress_ratio, table_width = 16, 4, 24
    if case == "mixed":
        positions = [range(986, 1029), range(159, 162), range(3)]
        lengths = torch.tensor([1029, 162, 3], device="cuda", dtype=torch.int32)
        token_to_req = torch.tensor(
            [r for r, p in enumerate(positions) for _ in p],
            device="cuda",
            dtype=torch.int32,
        )
        query_positions = torch.tensor(
            [i for p in positions for i in p], device="cuda", dtype=torch.int64
        )
    else:
        num_requests = {"decode1": 1, "decode_max": max_rows}.get(case, max_rows + 1)
        lengths = torch.randint(
            1,
            1500,
            (num_requests,),
            device="cuda",
            dtype=torch.int32,
        )
        token_to_req = torch.arange(num_requests, device="cuda", dtype=torch.int32)
        query_positions = (lengths - 1).to(torch.int64)
    num_requests = lengths.numel()
    num_pages = num_requests * table_width + 8
    q = _indexer_tensor((token_to_req.numel(), 2, 32), dtype)
    k_cache = _indexer_tensor((num_pages, page_size, 1, 32), dtype)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : num_requests * table_width
    ].view(num_requests, table_width)

    logits, visible_blocks = qsa_ops.qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        lengths,
        compress_ratio,
        single_row_decode=case != "mixed",
    )

    expect_row_kernel = qsa_ops.on_gfx906() or case in ("decode1", "decode_max")
    assert spy.launches == int(expect_row_kernel)
    expected_visible = torch.minimum(
        (query_positions + 1) // compress_ratio,
        lengths[token_to_req.long()] // compress_ratio,
    ).to(torch.int32)
    torch.testing.assert_close(visible_blocks, expected_visible, rtol=0, atol=0)
    # Logits at or past visible_blocks are undefined.
    columns = torch.arange(logits.shape[1], device="cuda")
    logits = logits.masked_fill(columns >= expected_visible[:, None], -torch.inf)
    expected = _qsa_mqa_paged_reference(
        q, k_cache, page_table, token_to_req, expected_visible
    )
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)


def _flydsl_scorer_unavailable() -> bool:
    if not current_platform.is_rocm() or qsa_ops.get_cdna_version() != 4:
        return True
    try:
        import aiter.ops.qsa  # noqa: F401
        from aiter.ops.flydsl.kernels.mqa_logits import (  # noqa: F401
            qsa_flydsl_layout,
        )
    except ImportError:
        return True
    return False


@requires_qsa_kernels
@pytest.mark.skipif(
    _flydsl_scorer_unavailable(), reason="needs gfx950 and AITER's FlyDSL QSA scorer"
)
@pytest.mark.parametrize("case", ["pool", "view", "bounded"])
def test_qsa_flydsl_layout_scores_match_reference(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """AITER's scorer with `allow_flydsl` over `_flydsl_layout`'s 16-row pages
    runs its FlyDSL kernel and matches the reference: for a contiguous cache
    pool, for a cache view it first gathers ("view", with invalid pages past a
    request's visible columns), and for a column bound below the page-table
    capacity ("bounded")."""
    import aiter.ops.qsa as aiter_qsa

    calls = []
    flydsl_scores = aiter_qsa.qsa_paged_mqa_logits_flydsl

    def counted_scores(*args, **kwargs):
        calls.append(1)
        return flydsl_scores(*args, **kwargs)

    monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits_flydsl", counted_scores)
    set_random_seed(0)
    # Qwen4MoE's indexer: 4 heads of 128, compress ratio 4. 32-row pages
    # are read as two of the scorer's 16-row pages.
    page_size, compress_ratio, table_width, head_dim = 32, 4, 16, 128
    positions = [range(1700, 2000), range(860, 900)]
    lengths = torch.tensor([2000, 900], device="cuda", dtype=torch.int32)
    token_to_req = torch.tensor(
        [r for r, p in enumerate(positions) for _ in p],
        device="cuda",
        dtype=torch.int32,
    )
    query_positions = torch.tensor(
        [i for p in positions for i in p], device="cuda", dtype=torch.int64
    )
    num_pages = lengths.numel() * table_width + 8
    q = _indexer_tensor((token_to_req.numel(), 4, head_dim), "bf16")
    k_cache = _indexer_tensor((num_pages, page_size, 1, 2 * head_dim), "bf16")
    k_cache = k_cache[..., head_dim:] if case == "view" else k_cache[..., :head_dim]
    if case != "view":
        k_cache = k_cache.contiguous()
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : lengths.numel() * table_width
    ].view(lengths.numel(), table_width)
    reference_table = page_table.clone()
    if case == "view":
        # Request 1 sees 225 blocks (pages 0-7); the gather maps these to -1.
        page_table[1, 12] = -1
        page_table[1, 13] = num_pages + 5
    num_columns = 500 if case == "bounded" else table_width * page_size

    layout = qsa_ops._flydsl_layout(q, k_cache, page_table, compress_ratio)
    assert layout is not None
    logits, visible_blocks = aiter_qsa.qsa_paged_mqa_logits(
        q,
        *layout,
        token_to_req,
        query_positions,
        lengths,
        compress_ratio,
        max_columns=num_columns,
        stacked_decode=True,
        allow_flydsl=True,
    )

    assert calls == [1]
    expected_visible = torch.minimum(
        (query_positions + 1) // compress_ratio,
        lengths[token_to_req.long()] // compress_ratio,
    ).to(torch.int32)
    torch.testing.assert_close(visible_blocks, expected_visible, rtol=0, atol=0)
    columns = torch.arange(logits.shape[1], device="cuda")
    logits = logits.masked_fill(columns >= expected_visible[:, None], -torch.inf)
    expected = _qsa_mqa_paged_reference(
        q, k_cache, reference_table, token_to_req, expected_visible
    )[:, : logits.shape[1]]
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)


@requires_qsa_kernels
@pytest.mark.skipif(
    _flydsl_scorer_unavailable(), reason="needs gfx950 and AITER's QSA scorer"
)
@pytest.mark.parametrize("aiter_enabled", [True, False], ids=["aiter", "no_aiter"])
def test_qsa_select_takes_flydsl_layout_for_prefill_only(
    monkeypatch: pytest.MonkeyPatch, aiter_enabled: bool
) -> None:
    """Decode batches are scored without the FlyDSL layout however many rows
    they hold (large or MTP batches); prefill batches build it over only the
    pages the scored columns reach. With AITER disabled (the default), both
    score with the Triton kernel."""
    layouts = []
    triton_calls = []

    def record_layout(q, k_cache, page_table, compress_ratio):
        layouts.append(page_table.shape)
        return None

    real_mqa_paged = qsa_ops.qsa_mqa_paged

    def mqa_paged(*args, **kwargs):
        triton_calls.append(args[0].shape[0])
        return real_mqa_paged(*args, **kwargs)

    monkeypatch.setattr(qsa_ops, "_flydsl_layout", record_layout)
    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", mqa_paged)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", str(int(aiter_enabled)))
    rocm_aiter_ops.refresh_env_variables()
    try:
        set_random_seed(0)
        page_size, compress_ratio, table_width, rows = 16, 4, 64, 300
        lengths = torch.full((rows,), 100, device="cuda", dtype=torch.int32)
        num_pages = rows * table_width
        args = (
            _indexer_tensor((rows, 2, 32), "bf16"),
            _indexer_tensor((num_pages, page_size, 1, 32), "bf16"),
            torch.arange(num_pages, device="cuda", dtype=torch.int32).view(
                rows, table_width
            ),
            torch.arange(rows, device="cuda", dtype=torch.int32),
            (lengths - 1).long(),
            lengths,
            8,
            compress_ratio,
        )

        qsa_ops.qsa_select_paged_tokens(*args, max_seq_len=100, has_prefill=False)
        assert not layouts
        qsa_ops.qsa_select_paged_tokens(*args, max_seq_len=100, has_prefill=True)
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()
    if aiter_enabled:
        # 100 tokens are 25 compressed blocks: 2 pages of 16.
        assert layouts == [(rows, 2)]
        assert not triton_calls
    else:
        assert not layouts
        assert triton_calls == [rows, rows]


@requires_qsa_kernels
@pytest.mark.parametrize("num_requests", [1, 2], ids=["single", "mixed"])
def test_qsa_long_fp16_prefill_shares_keys_within_each_request(
    monkeypatch: pytest.MonkeyPatch,
    num_requests: int,
) -> None:
    set_random_seed(0)
    page_size, page_count, ratio, dim = 400, 6, 4, 128
    length = page_count * page_size * ratio
    q = _indexer_tensor((259, 4, dim), "fp16")
    num_pages = num_requests * page_count
    keys = _indexer_tensor((num_pages, page_size, 1, dim), "fp16")
    pages = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    pages = pages.view(num_requests, page_count)
    requests = torch.zeros(q.shape[0], device="cuda", dtype=torch.int32)
    positions = torch.arange(length - q.shape[0], length, device="cuda")
    lengths = torch.full((num_requests,), length, device="cuda", dtype=torch.int32)
    if num_requests == 2:
        # One tile straddles the request boundary and the final tile is partial.
        requests[253:] = 1
        positions[:253] += 6
        positions[253:] = torch.arange(93, 99, device="cuda")
        lengths[1] = 99
    rows = _KernelSpy(qsa_ops._qsa_mqa_paged_rows_kernel)
    monkeypatch.setattr(qsa_ops, "_qsa_mqa_paged_rows_kernel", rows)

    logits, visible = qsa_ops.qsa_mqa_paged(
        q, keys, pages, requests, positions, lengths, ratio
    )

    assert rows.launches == 0
    assert logits.shape == (q.shape[0], page_count * page_size)
    expected_padding = 16 if qsa_ops.on_gfx906() else 0
    assert logits.stride(0) == logits.shape[1] + expected_padding
    expected_visible = ((positions + 1) // ratio).to(torch.int32)
    torch.testing.assert_close(visible, expected_visible, rtol=0, atol=0)
    selected_rows = torch.tensor([0, 251, 252, 253, 258], device="cuda")
    expected = _qsa_mqa_paged_reference(
        q[selected_rows],
        keys,
        pages,
        requests[selected_rows],
        expected_visible[selected_rows],
    )
    columns = torch.arange(logits.shape[1], device="cuda")
    actual = logits[selected_rows].masked_fill(
        columns >= expected_visible[selected_rows, None], -torch.inf
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    token_topk = 64
    chosen = qsa_ops.qsa_select_paged_tokens(
        q, keys, pages, requests, positions, lengths, token_topk, ratio
    )
    expected_blocks = expected.topk(token_topk // ratio, dim=1).indices.to(torch.int32)
    expected_tokens = qsa_ops.expand_qsa_block_indices_cuda(
        expected_blocks,
        positions[selected_rows],
        lengths,
        requests[selected_rows],
        ratio,
        token_topk,
    )
    torch.testing.assert_close(
        chosen[selected_rows].sort(dim=1).values,
        expected_tokens.sort(dim=1).values,
        rtol=0,
        atol=0,
    )


@requires_qsa_kernels
@pytest.mark.parametrize("single_row_decode", [False, True], ids=["tiled", "rows"])
@pytest.mark.parametrize(
    ("page_size", "compress_ratio", "table_width"),
    [(16, 4, 24), (8, 4, 24), (16, 8, 24)],
    ids=["p16_c4", "p8_c4", "p16_c8"],
)
@pytest.mark.parametrize("max_seq_len", [64, 48], ids=["covering", "short"])
def test_qsa_select_bounds_columns_to_max_seq_len(
    monkeypatch: pytest.MonkeyPatch,
    single_row_decode: bool,
    page_size: int,
    compress_ratio: int,
    table_width: int,
    max_seq_len: int,
) -> None:
    # The longest request (64 tokens) sees exactly cdiv(64, compress_ratio)
    # compressed blocks, and its last one gets the top score. A bound that
    # covers it keeps the selection; a shorter bound drops that block.
    monkeypatch.setattr(
        qsa_ops, "_ROWS_KERNEL_PROFILES", {qsa_ops.get_cdna_version(): (32, 32, 4)}
    )
    scored_columns = []
    real_mqa_paged = qsa_ops.qsa_mqa_paged

    def mqa_paged(*args, **kwargs):
        scored_columns.append(kwargs["num_columns"])
        return real_mqa_paged(*args, **kwargs)

    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", mqa_paged)
    # Where AITER's scorer is installed the scores come from its kernel, which
    # takes the column bound as `max_columns`.
    try:
        import aiter.ops.qsa as aiter_qsa
    except ImportError:
        aiter_qsa = None
    if aiter_qsa is not None:
        real_aiter_logits = aiter_qsa.qsa_paged_mqa_logits

        def aiter_logits(*args, **kwargs):
            scored_columns.append(kwargs["max_columns"])
            return real_aiter_logits(*args, **kwargs)

        monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits", aiter_logits)
    set_random_seed(0)
    token_topk = 8
    num_columns = -(-64 // compress_ratio)
    last_block = num_columns - 1
    lengths = torch.tensor([64, 5, 33, 8, 47, 12, 60], device="cuda", dtype=torch.int32)
    num_requests = lengths.numel()
    num_pages = num_requests * table_width + 8
    q = _indexer_tensor((num_requests, 2, 32), "bf16")
    k_cache = _indexer_tensor((num_pages, page_size, 1, 32), "bf16")
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : num_requests * table_width
    ].view(num_requests, table_width)
    last_page = page_table[0, last_block // page_size]
    k_cache[last_page, last_block % page_size, 0] = 4 * q[0].sum(dim=0)
    args = (
        q,
        k_cache,
        page_table,
        torch.arange(num_requests, device="cuda", dtype=torch.int32),
        (lengths - 1).long(),
        lengths,
        token_topk,
        compress_ratio,
    )

    expected = qsa_ops.qsa_select_paged_tokens(
        *args, single_row_decode=single_row_decode
    )
    actual = qsa_ops.qsa_select_paged_tokens(
        *args, single_row_decode=single_row_decode, max_seq_len=max_seq_len
    )

    bounded_columns = -(-max_seq_len // compress_ratio)
    assert scored_columns == [table_width * page_size, bounded_columns]

    def top_block_selected(selection: torch.Tensor) -> bool:
        top = (selection >= last_block * compress_ratio) & (selection < 64)
        return bool(top.any())

    assert top_block_selected(expected[0])
    if max_seq_len >= 64:
        # top-k emits the selected blocks in unspecified order.
        torch.testing.assert_close(
            actual.sort(dim=1).values, expected.sort(dim=1).values, rtol=0, atol=0
        )
    else:
        assert not top_block_selected(actual[0])


@pytest.mark.parametrize(
    "cdna_version,num_cus,base_programs,expected",
    [
        # MI350P: one (block_n, splits, warps) per program band.
        (4, 128, 15, None),
        (4, 128, 16, (128, 16, 2)),
        (4, 128, 24, (32, 16, 4)),
        (4, 128, 47, (64, 16, 1)),
        (4, 128, 64, (64, 8, 1)),
        (4, 128, 383, (32, 4, 1)),
        (4, 128, 384, (128, 1, 1)),
        (4, 128, 544, None),
        (4, 128, 768, (128, 2, 1)),
        (4, 128, 1 << 20, (128, 1, 1)),
        (4, 80, 64, (64, 8, 1)),
        # MI355X and gfx942 keep the shared FP8 rule.
        (4, 256, 64, None),
        (3, 128, 64, None),
        (3, 304, 64, None),
    ],
)
def test_qsa_fp8_few_cus_profile(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_cus: int,
    base_programs: int,
    expected: tuple[int, int, int] | None,
) -> None:
    monkeypatch.setattr(qsa_ops, "num_compute_units", lambda: num_cus)
    assert qsa_ops._fp8_few_cus_profile(base_programs, cdna_version) == expected


@requires_qsa_kernels
def test_qsa_skips_scoring_when_all_visible_groups_fit(monkeypatch):
    device = "cuda"
    args = (
        torch.randn(6, 2, 32, dtype=torch.float16, device=device),
        torch.randn(2, 8, 1, 32, dtype=torch.float16, device=device),
        torch.tensor([[1], [0]], dtype=torch.int32, device=device),
        torch.tensor([0, 0, 0, 1, 1, -1], dtype=torch.int32, device=device),
        torch.tensor([0, 15, 18, 3, 6, 0], dtype=torch.int32, device=device),
        torch.tensor([19, 7], dtype=torch.int32, device=device),
        16,
        4,
    )
    expected = qsa_ops.qsa_select_paged_tokens(*args)

    def unexpected_score(*args, **kwargs):
        pytest.fail("All visible groups fit in the selection")

    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", unexpected_score)
    actual = qsa_ops.qsa_select_paged_tokens(*args, max_seq_len=19)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.skipif(not on_gfx906(), reason="gfx906 FP16 pair scoring")
@pytest.mark.parametrize("rows,offset", [(16, 0), (127, 0), (255, 0), (127, 1)])
def test_qsa_prefill_pairs_match_row_score_bits(rows, offset, monkeypatch):
    """Preserve the MTP row's scores even with holes and an incomplete last tile."""
    set_random_seed(723)
    page_size, pages, ratio = 544, 5, 4
    columns = pages * page_size + 3
    q = _indexer_tensor((rows + 1, 4, 128), "fp16")
    q = q.flatten()[offset : offset + rows * 512].view(rows, 4, 128)
    keys = _indexer_tensor((pages, page_size + 16, 1, 128), "fp16")[:, :page_size]
    table = torch.tensor([[4, -1, 1, pages, 2]], device="cuda", dtype=torch.int32)
    reqs = table.new_zeros(rows)
    reqs[0] = -1
    positions = torch.arange(columns * ratio - rows, columns * ratio, device="cuda")
    lengths = table.new_tensor([columns * ratio])
    args = q, keys, table, reqs, positions, lengths, ratio, columns
    spy = _KernelSpy(qsa_ops._qsa_mqa_paged_pairs_kernel)
    monkeypatch.setattr(qsa_ops, "_qsa_mqa_paged_pairs_kernel", spy)
    expected, expected_visible = qsa_ops.qsa_mqa_paged(*args, single_row_decode=True)
    actual, visible = qsa_ops.qsa_mqa_paged(*args)
    assert spy.launches == int(offset == 0)
    assert torch.equal(visible, expected_visible)
    valid = torch.arange(columns, device="cuda") < visible[:, None]
    assert torch.equal(
        actual.view(torch.int32)[valid], expected.view(torch.int32)[valid]
    )


@requires_qsa_kernels
def test_qsa_draft_selection_preserves_row_scoring(monkeypatch):
    """Reproduce the sub-256-row logits slices of a long MTP prefill."""
    set_random_seed(723)
    rows, pages, page_size = 333, 17, 544
    columns = pages * page_size
    q = _indexer_tensor((rows, 4, 128), "fp16")
    keys = _indexer_tensor((pages, page_size, 1, 128), "fp16")
    table = torch.randperm(pages, dtype=torch.int32, device="cuda")[None]
    reqs = torch.zeros(rows, dtype=torch.int32, device="cuda")
    positions = torch.arange(columns * 4 - rows, columns * 4, device="cuda")
    lengths = table.new_tensor([columns * 4])
    args = q, keys, table, reqs, positions, lengths, 2048, 4
    monkeypatch.setattr(qsa_ops, "_LOGITS_WORKSPACE_BYTES", 127 * (columns + 16) * 4)
    expected = qsa_ops.qsa_select_paged_tokens(*args)
    sample = torch.tensor([rows - 3], device="cuda")
    actual = torch.full_like(expected, -2)
    qsa_ops.qsa_select_paged_tokens(*args, out=actual, draft_rows=sample)
    torch.testing.assert_close(actual[sample], expected[sample], rtol=0, atol=0)
    if on_gfx906():
        assert torch.all(actual[-1] == -2)


@requires_qsa_kernels
def test_qsa_prefill_peak_fits_one_score_slice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_random_seed(0)
    rows, page_size, pages, ratio = 1025, 400, 6, 4
    columns = page_size * pages
    workspace_bytes = rows * (columns + 16) * torch.float32.itemsize // 2
    q = _indexer_tensor((rows, 4, 128), "fp16")
    keys = _indexer_tensor((pages, page_size, 1, 128), "fp16")
    table = torch.randperm(pages, device=q.device, dtype=torch.int32)[None, :]
    requests = torch.zeros(rows, device=q.device, dtype=torch.int32)
    length = columns * ratio
    positions = torch.arange(length - rows, length, device=q.device)
    lengths = torch.tensor([length], device=q.device, dtype=torch.int32)
    output = torch.empty((rows, 67), device=q.device, dtype=torch.int32)
    args = (q, keys, table, requests, positions, lengths, 64, ratio, output)
    expected = qsa_ops.qsa_select_paged_tokens(*args).sort(dim=1).values

    monkeypatch.setattr(qsa_ops, "_LOGITS_WORKSPACE_BYTES", workspace_bytes)
    torch.accelerator.synchronize()
    before = torch.accelerator.memory_allocated(q.device)
    torch.accelerator.reset_peak_memory_stats(q.device)
    actual = qsa_ops.qsa_select_paged_tokens(*args)
    peak = torch.accelerator.max_memory_allocated(q.device) - before

    # The score matrix dominates the temporary memory. Allow space for top-k
    # scratch, but require adjacent score slices not to overlap.
    assert peak < workspace_bytes * 3 // 2
    torch.testing.assert_close(actual.sort(dim=1).values, expected, rtol=0, atol=0)


@requires_qsa_kernels
def test_qsa_flat_fp16_cache_large_row_offset():
    # Keep the wrapped address inside the allocation as a distinct sentinel.
    width = 512
    boundary = 2**31 // width
    if torch.accelerator.get_memory_info()[0] < 9 * 1024**3:
        pytest.skip("Large flat KV offset requires 9 GiB free")
    storage = torch.empty((2 * boundary + 1, width), device="cuda", dtype=torch.half)
    storage[0].fill_(-1)
    cache = storage[boundary:].view(1, boundary + 1, 1, width)
    cache[0, -2:].zero_()
    cache[0, -2, :, 256:] = 1
    cache[0, -1, :, 256:] = 2
    key, value = cache.split(256, dim=-1)
    query = torch.zeros((2, 8, 256), device="cuda", dtype=torch.half)
    ids = torch.full((2, 2051), -1, device="cuda", dtype=torch.int32)
    ids[0, 0] = boundary - 1
    ids[1, 0] = boundary
    table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    reqs = torch.zeros(2, device="cuda", dtype=torch.int32)
    actual = qsa_ops.qsa_sparse_paged_attention(query, key, value, ids, table, reqs)
    expected = torch.ones_like(query)
    expected[1].fill_(2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.parametrize("cdna_version", [3, 4])
# FP8 on 128-CU CDNA4 takes the MI350P launch table, at 256 CUs the shared rule.
@pytest.mark.parametrize(
    "kv_dtype,num_cus", [("bf16", 256), ("fp16", 256), ("fp8", 128), ("fp8", 256)]
)
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size,first_chunk",
    [
        # Ids give programs (rows x KV heads). BF16 on CDNA3/4 pads the head
        # group to 16 rows. From 32 programs it takes its splits from the
        # program count (on CDNA4, up to 128 programs use more splits and
        # four warps), and from 2048 programs one split writes the output
        # directly. FP8 pads the same way and runs FP8 dots: 32-wide tiles
        # under 32 programs, then 64-wide on CDNA3, and on CDNA4 32-wide up
        # to 128 programs and 64-wide past them. CDNA3 widens K/V instead for
        # a full head group under 32 programs (tp1_p2, tp2_p16).
        pytest.param(1, 24, 2, 1792, False, id="tp1_p2"),
        pytest.param(257, 24, 2, 1792, False, id="tp1_p514"),
        pytest.param(16, 12, 1, 1792, False, id="tp2_p16"),
        pytest.param(513, 12, 1, 1792, False, id="tp2_p513"),
        pytest.param(8, 6, 1, 1024, False, id="tp4_p8"),
        pytest.param(32, 6, 1, 1024, False, id="tp4_p32"),
        pytest.param(128, 6, 1, 1024, False, id="tp4_p128"),
        pytest.param(129, 6, 1, 1024, False, id="tp4_p129"),
        pytest.param(257, 6, 1, 1024, False, id="tp4_p257"),
        pytest.param(513, 6, 1, 1024, False, id="tp4_p513"),
        pytest.param(2048, 6, 1, 1024, False, id="tp4_p2048"),
        pytest.param(1, 3, 1, 1024, False, id="tp8_p1"),
        pytest.param(513, 3, 1, 1024, False, id="tp8_p513"),
        # A first prefill chunk: positions start at 0, so a row selects fewer
        # tokens than the selection width and -1 pads the rest. The kernel
        # stops at the last valid index, in split-K and in one-split launches.
        pytest.param(8, 16, 2, 1792, True, id="tp1_p16_first_chunk"),
        pytest.param(300, 16, 2, 1792, True, id="tp1_p600_first_chunk"),
        pytest.param(2100, 8, 1, 1024, True, id="tp2_p2100_first_chunk"),
    ],
)
def test_qsa_sparse_paged_attention_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    first_chunk: bool,
    kv_dtype: str,
    num_cus: int,
    query_gain: float = 1.0,
) -> None:
    # Every CDNA version's launch profile runs on any ROCm GPU.
    monkeypatch.setattr(qsa_ops, "get_cdna_version", lambda: cdna_version)
    monkeypatch.setattr(qsa_ops, "num_compute_units", lambda: num_cus)
    torch.manual_seed(2)
    head_dim = 256
    num_requests = 2
    num_selected_pages = 64
    num_pages_per_request = num_selected_pages + 1
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    dtype = torch.float16 if kv_dtype == "fp16" else torch.bfloat16
    q = (
        torch.randn(num_rows, num_query_heads, head_dim, device="cuda") * query_gain
    ).to(dtype)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=dtype,
    )
    kv_cache[..., :head_dim] /= query_gain
    if kv_dtype == "fp8":
        fp8_dtype = current_platform.fp8_dtype()
        # The kernel's contract is that the cache already holds values in
        # the attention dtype's numeric space; quantize the stored cache and
        # have the reference consume the stored (quantized) values upcast
        # to float, not the original input — the fp8 cast is lossy.
        kv_stored = kv_cache.to(fp8_dtype)
        k_cache, v_cache = kv_stored.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache.float(), v_cache.float()
    else:
        k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache, v_cache
    block_table = (
        torch.randperm(num_cache_blocks, device="cuda")
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows_per_request = math.ceil(num_rows / num_requests)
    row_indices = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    token_to_req = row_indices // rows_per_request
    request_row_counts = torch.tensor(
        [rows_per_request, num_rows - rows_per_request],
        device="cuda",
        dtype=torch.int32,
    )

    context_length = num_pages_per_request * page_size - 1
    block_topk = indexer_budget // indexer_compress_ratio
    compressed_blocks_per_page = page_size // indexer_compress_ratio
    selection = torch.arange(block_topk, device="cuda")
    selected_pages = selection % num_selected_pages
    selected_offsets = selection // num_selected_pages
    row_shifts = 2 * row_indices.unsqueeze(1)
    selected_offsets = (selected_offsets + row_shifts) % compressed_blocks_per_page
    block_indices = (selected_pages * compressed_blocks_per_page + selected_offsets).to(
        torch.int32
    )
    rows_within_request = row_indices % rows_per_request
    query_positions = (
        context_length - request_row_counts[token_to_req.long()] + rows_within_request
    ).to(torch.int64)
    sequence_lengths = torch.full(
        (num_requests,), context_length, device="cuda", dtype=torch.int32
    )
    if first_chunk:
        query_positions = rows_within_request.to(torch.int64)
        sequence_lengths = request_row_counts
        # Each row selects the complete blocks it sees, in a rotated order.
        visible = ((query_positions + 1) // indexer_compress_ratio).clamp(min=1)
        ranks = torch.arange(block_topk, device="cuda")
        block_indices = (
            (ranks.unsqueeze(0) + row_indices.unsqueeze(1)) % visible.unsqueeze(1)
        ).to(torch.int32)
    logical_indices = qsa_ops.expand_qsa_block_indices_cuda(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        indexer_compress_ratio,
        indexer_budget,
    )
    assert logical_indices.shape == (num_rows, selection_width)

    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
    )
    bounded = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions=query_positions,
    )
    torch.testing.assert_close(bounded, actual, rtol=0, atol=0)
    expected = _qsa_sparse_paged_attention_reference(
        q,
        ref_k,
        ref_v,
        logical_indices,
        block_table,
        token_to_req,
        q.shape[-1] ** -0.5,
    )

    tolerance = 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    # The elementwise bound misses a dropped hi/lo half of the FP8 dots
    # (rel L2 about 2e-2); the kernel stays under 2.5e-3 here.
    diff = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert diff < 5e-3, f"rel L2 {diff:.2e}"


@requires_qsa_kernels
@pytest.mark.parametrize("cdna_version", [3, 4])
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size",
    [
        pytest.param(8, 6, 1, 1024, id="tp4_p8"),
        pytest.param(513, 6, 1, 1024, id="tp4_p513"),
    ],
)
def test_qsa_sparse_paged_attention_fp8_large_queries(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
) -> None:
    # Query row maxima of about 900 exceed both e4m3 maxima (240 fnuz, 448 fn);
    # the keys shrink by the same gain, so the scores are as at gain 1. Fails
    # if the query is cast to e4m3 unscaled.
    test_qsa_sparse_paged_attention_matches_reference(
        monkeypatch,
        cdna_version,
        num_rows,
        num_query_heads,
        num_kv_heads,
        page_size,
        False,
        kv_dtype="fp8",
        num_cus=num_compute_units(),
        query_gain=256.0,
    )


@requires_qsa_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "num_rows,group_size,selection_width,cache_layout",
    [
        (1, 8, 95, "packed"),
        (3, 8, 95, "packed"),
        (4, 3, 15, "packed"),
        (18, 12, 95, "packed"),
        (257, 8, 33, "packed"),
        (1, 8, 2051, "packed"),
        (3, 8, 2051, "packed"),
        (16, 8, 2051, "packed"),
        (128, 8, 2051, "packed"),
        (256, 8, 2051, "packed"),
        (257, 8, 2051, "packed"),
        (257, 12, 2051, "packed"),
        (257, 8, 2051, "separate-scales"),
        (3, 8, 95, "unaligned-kv"),
    ],
)
def test_qsa_sparse_paged_int8_attention_matches_reference(
    dtype: torch.dtype,
    num_rows: int,
    group_size: int,
    selection_width: int,
    cache_layout: str,
) -> None:
    torch.manual_seed(2)
    # The large prefill cases exercise physical offsets with a non-power-of-two page.
    page_size = 24 if num_rows == 257 and selection_width == 2051 else 16
    if num_rows == 16:
        # Decode uses full pages and already filtered selections.
        page_size = 1152
    num_kv_heads, head_dim = 2, 256
    num_pages = max(6, (selection_width + page_size - 1) // page_size)
    num_blocks = 2 * num_pages
    q = torch.randn(
        num_rows, group_size * num_kv_heads, head_dim, device="cuda", dtype=dtype
    )
    # Embed FP32 scales in packed rows, with padding between physical pages.
    packed = torch.empty(
        (num_blocks * 2, page_size, 2, num_kv_heads, head_dim + 4),
        device=q.device,
        dtype=torch.int8,
    )[::2]
    k_cache, v_cache = packed[..., :head_dim].unbind(dim=2)
    k_scale_cache, v_scale_cache = (
        packed[..., head_dim:].view(torch.float32).squeeze(-1).unbind(dim=2)
    )
    if cache_layout == "unaligned-kv":
        # INT8 input views may start on a byte boundary that packed loads
        # cannot use, even when their row and head strides are aligned.
        data = torch.empty(
            (num_blocks, page_size, 2, num_kv_heads, head_dim + 4),
            device=q.device,
            dtype=torch.int8,
        )
        k_cache, v_cache = data[..., 1 : head_dim + 1].unbind(dim=2)
    elif cache_layout == "separate-scales":
        k_scale_cache = torch.empty_like(k_scale_cache)
        v_scale_cache = torch.empty_like(v_scale_cache)
    k_cache.random_(-128, 128)
    v_cache.random_(-128, 128)
    k_scale_cache.uniform_(0.002, 0.02)
    # Small V scales catch loss of precision from scaling FP16 probabilities.
    v_scale_cache.uniform_(1e-6, 5e-6)

    block_table = torch.randperm(num_blocks, device=q.device).view(2, num_pages)
    block_table = block_table.to(torch.int32)
    block_table[0, -1] = -1
    block_table[1, -1] = num_blocks
    token_to_req = torch.arange(num_rows, device=q.device, dtype=torch.int32) % 2
    logical_indices = (
        torch.rand(num_rows, num_pages * page_size, device=q.device)
        .argsort(dim=1)[:, :selection_width]
        .to(torch.int32)
    )
    query_positions = torch.full(
        (num_rows,), num_pages * page_size - 1, device=q.device, dtype=torch.int64
    )
    if num_rows >= 4:
        # Short rows, invalid requests, future tokens, and a wholly masked row.
        token_to_req[-1] = -1
        if num_rows != 16:
            query_positions[:2] = torch.tensor([-1, 2], device=q.device)
        logical_indices[0] = -1
        logical_indices[1, 3:] = -1
        logical_indices[1, :3] = torch.tensor([0, 2, 8], device=q.device)
        logical_indices[2, :3] = torch.tensor(
            [-1, (num_pages - 1) * page_size, num_pages * page_size], device=q.device
        )

    attention_positions = None if num_rows == 16 else query_positions
    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions=attention_positions,
        k_scale_cache=k_scale_cache,
        v_scale_cache=v_scale_cache,
    )
    safe_tokens = logical_indices.clamp(0, num_pages * page_size - 1)
    pages = block_table[token_to_req.clamp_min(0)[:, None], safe_tokens // page_size]
    valid = (
        (logical_indices >= 0)
        & (logical_indices <= query_positions[:, None])
        & (pages >= 0)
        & (pages < num_blocks)
        & (token_to_req[:, None] >= 0)
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache.float() * k_scale_cache.unsqueeze(-1),
        v_cache.float() * v_scale_cache.unsqueeze(-1),
        logical_indices.masked_fill(~valid, -1),
        block_table,
        token_to_req,
        head_dim**-0.5,
    )
    tolerance = 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance * 1e-4)
    if (
        on_gfx906()
        and dtype == torch.float16
        and num_rows in (16, 128, 256, 257)
        and selection_width == 2051
        and cache_layout == "packed"
    ):
        # Use normal FP16 outputs to expose rounding differences in the sum.
        v_scale_cache.mul_(4096)
        actual = qsa_ops.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions=attention_positions,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
        )
        # Separate scale storage retains the values and forces the original QK path.
        original = qsa_ops.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions=attention_positions,
            k_scale_cache=k_scale_cache.contiguous(),
            v_scale_cache=v_scale_cache.contiguous(),
        )
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        if num_rows == 257 and group_size == 8:
            # Cross the 4096-row dispatch boundary while retaining the same
            # page mapping, causal masks and reference for every query.
            repeats = 16
            long_output = qsa_ops.qsa_sparse_paged_attention(
                q.repeat(repeats, 1, 1),
                k_cache,
                v_cache,
                logical_indices.repeat(repeats, 1),
                block_table,
                token_to_req.repeat(repeats),
                query_positions=query_positions.repeat(repeats),
                k_scale_cache=k_scale_cache,
                v_scale_cache=v_scale_cache,
            )
            torch.testing.assert_close(
                long_output, original.repeat(repeats, 1, 1), rtol=0, atol=0
            )


@requires_qsa_kernels
@pytest.mark.parametrize("capacity", [3, 512])
def test_native_qsa_reuses_inactive_index_rows(capacity: int) -> None:
    """Rebinding a plan must move the scratch with the current top-k buffer."""
    from vllm.models.qwen4_exp.amd.ops.qsa_decode import QSADecodePlans

    set_random_seed(239)
    plans = QSADecodePlans()
    rows = 3
    with torch.device("cuda"):
        q = torch.randn(rows, 16, 256, dtype=torch.float16)
        kv = torch.randn(4, 2, 128, 512, dtype=torch.float16)
        table = torch.arange(4, dtype=torch.int32)[None]
        reqs = torch.zeros(rows, dtype=torch.int32)
        buffers = torch.zeros(2, capacity, 2051, dtype=torch.int32)
    k, v = kv.transpose(1, 2).split(256, dim=-1)
    for buffer in buffers:
        indices = buffer[:rows]
        indices.random_(-1, 512)
        saved = indices.clone()
        expected = qsa_ops.qsa_sparse_paged_attention(q, k, v, indices, table, reqs)
        actual = torch.empty_like(q)

        def attend(indices=indices, actual=actual):
            qsa_ops.qsa_sparse_paged_attention(q, k, v, indices, table, reqs, actual)

        plans.run([q, kv, buffer, table, reqs, actual], rows, attend)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(indices, saved)
        if capacity > rows:
            assert torch.count_nonzero(buffer[rows:]) > 0
    assert plans.builds == plans.replays == 1


@requires_qsa_kernels
def test_draft_attention_reads_last_accepted_rows_on_replay() -> None:
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata

    set_random_seed(431)
    rows, dim = 257, 256
    impl = Qwen4ExpQSAImpl(16, dim, dim**-0.5, 2, "float16")
    layer = torch.nn.Module()
    with torch.device("cuda"):
        cache = torch.randn(8, 2, 128, 2 * dim, dtype=torch.float16)
        query = torch.randn(rows, 16, dim, dtype=torch.float16)
        table = torch.arange(8, dtype=torch.int32).view(2, 4)
        reqs = torch.arange(rows, dtype=torch.int32) // 129
        positions = torch.arange(200, 200 + rows)
        metadata = Qwen4ExpQSAMetadata(rows, 129, table, positions)
        layer.topk_indices_buffer = torch.randint(200, (rows, 129), dtype=torch.int32)
        last = torch.tensor([128, 256])

    def run():
        return impl.forward(
            layer,
            query,
            cache,
            metadata,
            torch.empty_like(query),
            token_to_req=reqs,
            query_positions=positions,
        )

    expected = run()
    impl.draft_rows = last
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for _ in range(3):
        graph.replay()
        torch.testing.assert_close(actual[last], expected[last], atol=0, rtol=0)
        assert torch.count_nonzero(actual[0]) == 0
        last.sub_(1)


@requires_qsa_kernels
@pytest.mark.parametrize("head_major", [False, True])
def test_qsa_int8_packed_cache_update_and_rebind(head_major: bool) -> None:
    from vllm.models.qwen4_exp.amd.qsa import (
        Qwen4ExpQSABackend,
        Qwen4ExpQSAImpl,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    blocks, heads, tokens, dim = 3, 2, 16, 64
    impl = Qwen4ExpQSAImpl(8, dim, dim**-0.5, heads, "int8_per_token_head")
    spec = Qwen4ExpQSABackend.customize_spec(
        AttentionSpec(
            block_size=tokens,
            num_kv_heads=heads,
            head_size=dim,
            dtype=torch.int8,
            kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
        )
    )
    assert spec.page_size_bytes == tokens * heads * (2 * dim + 8)
    content = spec.state_content_size_bytes

    def allocate():
        shape = (2 * blocks + 1, tokens, heads, content)
        if head_major:
            shape = (2 * blocks + 1, heads, tokens, content)
        packed = torch.full(shape, 23, dtype=torch.int8, device="cuda")[1::2]
        return packed if head_major else packed.transpose(1, 2)

    key = torch.linspace(-1, 1, 3 * heads * dim, device="cuda").reshape(3, heads, dim)
    value = key.flip(-1) * 0.002
    key, value = key.half(), value.half()
    slots = torch.tensor([1, -1, 2 * tokens + 4], device="cuda", dtype=torch.int64)

    def reference(x):
        x = x.float()
        scale = (x.abs().amax(-1) / 127).clamp_min(1e-6)
        scaled = x / scale.unsqueeze(-1)
        codes = (scaled.sign() * (scaled.abs() + 0.5).floor()).clamp(-128, 127)
        return codes.to(torch.int8), scale

    first = allocate()
    impl.do_kv_cache_update(torch.nn.Module(), key, value, first, slots)
    views = impl._quant_cache_views(first)
    for data, scales, source in [
        (views[0], views[2], key),
        (views[1], views[3], value),
    ]:
        expected, expected_scale = reference(source)
        torch.testing.assert_close(data[0, 1], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(data[2, 4], expected[2], rtol=0, atol=0)
        torch.testing.assert_close(scales[0, 1], expected_scale[0])
        torch.testing.assert_close(scales[2, 4], expected_scale[2])
        assert bool((data[1] == 23).all())

    snapshot = first.clone()
    second = allocate()
    impl.do_kv_cache_update(torch.nn.Module(), key, value, second, slots)
    torch.testing.assert_close(first, snapshot, rtol=0, atol=0)
    torch.testing.assert_close(second, first, rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.parametrize("rows", [1, 3, 17])
def test_qsa_int4_sparse_matches_packed_reference(rows: int) -> None:
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSABackend, Qwen4ExpQSAImpl
    from vllm.v1.attention.ops.int4_per_token_head import (
        _get_rht_signs,
        fast_hadamard_transform,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    set_random_seed(37)
    d, h, page = 256, 2, 32
    impl = Qwen4ExpQSAImpl(16, d, d**-0.5, h, "int4_per_token_head")
    spec = Qwen4ExpQSABackend.customize_spec(
        AttentionSpec(
            block_size=page,
            num_kv_heads=h,
            head_size=d,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
        )
    )
    assert spec.page_size_bytes == page * h * 264
    cache = torch.zeros(
        3, h, page, spec.state_content_size_bytes, dtype=torch.uint8, device="cuda"
    )
    slots = torch.arange(3 * page, device="cuda")
    k, v = torch.randn(2, slots.numel(), h, d, device="cuda", dtype=torch.float16)
    impl.do_kv_cache_update(torch.nn.Module(), k, v, cache, slots)
    kc, vc, ks, vs = impl._quant_cache_views(cache)
    q = torch.randn(rows, 16, d, device="cuda", dtype=torch.float16)
    table = torch.tensor([[2, 0], [0, 1]], device="cuda", dtype=torch.int32)
    req = torch.arange(rows, device="cuda", dtype=torch.int32) % 2
    indices = torch.randint(-1, 80, (rows, 515), device="cuda", dtype=torch.int32)
    if rows > 1:
        indices[-1].fill_(-1)
    pos = torch.full_like(req, 60)
    indices[:, 61:] = -1  # The indexer pads columns beyond the visible prefix.
    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        kc,
        vc,
        indices,
        table,
        req,
        query_positions=pos,
        k_scale_cache=ks,
        v_scale_cache=vs,
    )
    signs = _get_rht_signs(d, 0, q.device)

    def reconstruct(codes, meta):
        values = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
        bits = meta.contiguous().view(torch.int32).unsqueeze(-1)
        x = (values.float() - (bits & 15)) * (bits & -16).view(torch.float32)
        return fast_hadamard_transform(x) * signs / d

    for data, meta, source in ((kc, ks, k), (vc, vs, v)):
        rotated = fast_hadamard_transform(source.float() * signs).half().float()
        span = rotated.amax(-1) - rotated.amin(-1)
        # Round the division once, as in the writer.
        scale = (span.double() / 15).float().clamp_min(1e-6)
        zero = (-rotated.amin(-1) / scale + 0.5).floor().clamp(0, 15)
        inv = scale.double().reciprocal().float().unsqueeze(-1)
        scaled = torch.addcmul(zero.unsqueeze(-1), rotated, inv)
        codes = (scaled + 0.5).floor().clamp(0, 15).byte()
        packed = codes[..., ::2] | (codes[..., 1::2] << 4)
        torch.testing.assert_close(data.reshape_as(packed), packed, rtol=0, atol=0)
        torch.testing.assert_close(
            meta.reshape_as(scale).view(torch.int32),
            (scale.view(torch.int32) & -16) | zero.int(),
            rtol=0,
            atol=0,
        )

    expected = _qsa_sparse_paged_attention_reference(
        q,
        reconstruct(kc, ks),
        reconstruct(vc, vs),
        indices.masked_fill(indices > pos[:, None], -1),
        table,
        req,
        d**-0.5,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=8e-4)


@requires_qsa_kernels
@pytest.mark.parametrize("shape", [(1, 16, 256), (3, 16, 256)])
def test_qsa_int4_rht_half_input_and_inplace_inverse(shape: tuple[int, ...]) -> None:
    from vllm.v1.attention.ops.int4_per_token_head import single_rht

    source = torch.randn(*shape, device="cuda", dtype=torch.float16)
    expected = single_rht(source.float()).to(source.dtype)
    actual = single_rht(source)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    actual = actual.clone()
    result = single_rht(actual, inverse=True, scale=1 / shape[-1], out=actual)
    expected = (
        single_rht(expected.float(), inverse=True).div(shape[-1]).to(actual.dtype)
    )
    assert result.data_ptr() == actual.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3"])
def test_qsa_impl_constructs_with_fp8_kv(kv_cache_dtype: str) -> None:
    """QSA accepts FP8 KV cache dtypes without probing FlashAttention."""
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl

    impl = Qwen4ExpQSAImpl(
        num_heads=24,
        head_size=128,
        scale=0.088,
        num_kv_heads=2,
        kv_cache_dtype=kv_cache_dtype,
    )
    assert impl.kv_cache_dtype == kv_cache_dtype


@requires_qsa_kernels
def test_qsa_mqa_paged_single_request_batch_nonzero_req() -> None:
    """Single-request specialization indexes the active request in a multi-req table."""
    torch.manual_seed(7)
    num_rows, num_heads, head_dim = 33, 4, 128
    num_requests, num_pages_per_req, page_size = 3, 4, 32
    k_cache = torch.randn(
        num_requests * num_pages_per_req,
        page_size,
        1,
        head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    q = torch.randn(num_rows, num_heads, head_dim, device="cuda", dtype=torch.float16)
    page_table = (
        torch.randperm(num_requests * num_pages_per_req, device="cuda")
        .reshape(num_requests, num_pages_per_req)
        .to(torch.int32)
    )
    token_to_req = torch.full((num_rows,), 2, device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([64, 96, 400], device="cuda", dtype=torch.int32)
    query_positions = torch.arange(
        300, 300 + num_rows, device="cuda", dtype=torch.int32
    )

    expected_logits, expected_vis = qsa_ops.qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        compress_ratio=4,
        single_request_batch=False,
    )
    actual_logits, actual_vis = qsa_ops.qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        compress_ratio=4,
        single_request_batch=True,
    )
    torch.testing.assert_close(actual_vis, expected_vis, rtol=0, atol=0)
    valid = torch.arange(actual_logits.shape[1], device="cuda") < actual_vis[:, None]
    torch.testing.assert_close(
        actual_logits[valid], expected_logits[valid], rtol=1e-4, atol=1e-4
    )
