# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager native submission of the existing decode QSA kernel chain.

One to four query rows share a recorded plan per row count, so ordinary
decode and speculative verification both replay it.
Enabled by default on gfx906 with FP16 caches; disable with
VLLM_QWEN4EXP_NATIVE_QSA_DECODE=0.
Inputs and metadata are rebound on every call; per-stream workspaces retain
ordinary compiled HIP kernels, without GPU graph capture. Group selection
and expansion replay in positional order, including native top-k followed
by cutoff tie resolution on long rows.
"""

import struct
from contextvars import ContextVar

import torch

_RECORDER: ContextVar = ContextVar("qsa_decode_recorder", default=None)


def launch_qsa(kernel, grid, *args, **kwargs):
    compiled = kernel[grid](*args, **kwargs)
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.kernel(kernel, compiled, grid, args, kwargs)
    return compiled


def qsa_splitk_output(q, num_splits, indices):
    """Borrow inactive top-k rows only while recording native decode."""
    shape = (num_splits, *q.shape)
    recorder = _RECORDER.get()
    if recorder is not None:
        # Decode selects a prefix of the full index buffer. The plan binds
        # this view by byte offset, so replay follows the current buffer.
        slot, offset = recorder.tensor(indices)
        if slot < len(recorder.anchors) and offset == 0:
            buffer = recorder.anchors[slot]
            start = (indices.numel() + 3) // 4 * 4
            end = start + num_splits * q.numel()
            if (
                buffer.dtype == torch.int32
                and buffer.is_contiguous()
                and indices.is_contiguous()
                and end <= buffer.numel()
            ):
                return buffer.view(-1)[start:end].view(torch.float32).view(shape)
    return torch.empty(shape, dtype=torch.float32, device=q.device)


def qsa_topk(op, logits, next_n, lengths, indices, rows, stride0, stride1, topk):
    op(logits, next_n, lengths, indices, rows, stride0, stride1, topk)
    recorder = _RECORDER.get()
    if recorder is not None:
        # Decode verification scores several query rows, one next_n each.
        assert next_n == 1
        slots = [recorder.tensor(t) for t in (logits, lengths, indices)]
        assert all(offset == 0 for _, offset in slots)
        recorder.plan.add_topk([slot for slot, _ in slots] + [topk])


class _RecordedQSA:
    def __init__(self, anchors):
        self.plan = torch.classes._C.Qwen4ExpQSADecodePlan(anchors[0].device.index)
        self.anchors = anchors
        self.static = []
        self.kernels = []

    def tensor(self, tensor):
        for i, anchor in enumerate(self.anchors):
            if tensor is anchor:
                return i, 0
        storage = tensor.untyped_storage().data_ptr()
        for i, anchor in enumerate(self.anchors):
            if storage == anchor.untyped_storage().data_ptr():
                return i, tensor.data_ptr() - anchor.data_ptr()
        for i, value in enumerate(self.static):
            if tensor is value:
                return len(self.anchors) + i, 0
        self.static.append(tensor)
        return len(self.anchors) + len(self.static) - 1, 0

    def kernel(self, jit, compiled, grid, args, kwargs):
        metadata = compiled.metadata
        assert (
            metadata.backend_name == "hip"
            and metadata.num_ctas == 1
            and not metadata.launch_cooperative_grid
            and metadata.global_scratch_size == metadata.profile_scratch_size == 0
        ), "QSA native submission requires ordinary HIP kernels without scratch"
        bound = dict(zip(jit.arg_names, args))
        bound.update({k: v for k, v in kwargs.items() if k in jit.arg_names})
        values: list[int] = []
        bindings: list[int] = []
        for name, kind in compiled.src.signature.items():
            if kind == "constexpr":
                continue
            value = bound[name]
            if kind.startswith("*"):
                if value is not None:
                    slot, offset = self.tensor(value)
                    bindings.extend((len(values), slot, offset))
                value = 0
            elif kind == "fp32":
                value = int.from_bytes(struct.pack("<f", value), "little")
            elif kind == "fp64":
                value = int.from_bytes(struct.pack("<d", value), "little", signed=True)
            else:
                assert kind in ("i1", "i8", "i16", "i32", "i64", "u32", "u64"), kind
                value = int(value)
            values.append(value)
        # Triton's HIP launcher appends global and profiling scratch pointers.
        values.extend((0, 0))
        grid = tuple(grid) + (1,) * (3 - len(grid))
        self.plan.add_kernel(
            compiled.function,
            list(grid),
            metadata.num_warps * metadata.warp_size,
            metadata.shared,
            values,
            bindings,
        )
        # The driver module must outlive every native launch using its handle.
        self.kernels.append(compiled)

    def finish(self):
        self.plan.bind_inputs(self.anchors, self.static)
        self.anchors = []

    def try_run(self, anchors):
        return self.plan.try_run(anchors)


class QSADecodePlans:
    """Bounded, per-attention eager workspaces with runtime tensor rebinding."""

    def __init__(self):
        self.entries = []
        self.builds = 0
        self.replays = 0

    def run(self, anchors, selection_config, body):
        stream = torch.cuda.current_stream(anchors[0].device).cuda_stream
        for saved_stream, saved_config, entry in reversed(self.entries):
            if (
                stream == saved_stream
                and selection_config == saved_config
                and entry.try_run(anchors)
            ):
                self.replays += 1
                return
        entry = _RecordedQSA(anchors)
        token = _RECORDER.set(entry)
        try:
            body()
        finally:
            _RECORDER.reset(token)
        entry.finish()
        if len(self.entries) >= 4:
            self.entries.pop(0)
        self.entries.append((stream, selection_config, entry))
        self.builds += 1


def run_qsa_decode(attn, hidden, positions, qkv, output, gate, main, raw, compressed):
    """Prepare/select/attend using the same kernels and FP16 boundaries."""
    indexer = attn.indexer
    # Record launch bounds and workspace strides for a capacity bucket, not
    # each compressed token. Scoring and top-k still read exact visible lengths
    # from GPU metadata; tiles beyond those lengths return without loading KV.
    # 128 columns bound padding to four gfx906 scoring tiles and amortize a
    # rebuild over 512 tokens at compression ratio four.
    columns = (
        compressed.max_seq_len + indexer.compress_ratio - 1
    ) // indexer.compress_ratio
    columns = min(
        compressed.block_table.shape[1]
        * indexer.compressed_key_cache.kv_cache.shape[1],
        (columns + 127) // 128 * 128,
    )
    projected_q, raw_keys = indexer.project(hidden)
    num_tokens = hidden.shape[0]
    anchors = [
        projected_q,
        raw_keys,
        positions,
        qkv,
        output,
        gate,
        attn.kv_cache,
        indexer.raw_key_cache.kv_cache,
        indexer.compressed_key_cache.kv_cache,
        attn.topk_indices_buffer,
        raw.slot_mapping,
        raw.block_table,
        raw.query_start_loc,
        raw.logical_positions,
        compressed.slot_mapping,
        compressed.k_work_metadata,
        compressed.block_table,
        compressed.token_to_req,
        compressed.logical_positions,
        compressed.seq_lens,
        main.slot_mapping,
        main.block_table,
        raw.token_to_req,
    ]

    def body():
        q, (main_q, _) = indexer._fused_prepare(
            projected_q,
            raw_keys,
            positions,
            raw,
            compressed,
            attn,
            qkv,
            main.slot_mapping,
            gate,
        )
        indexer._select(
            q,
            compressed,
            attn.topk_indices_buffer[:num_tokens],
            max_seq_len=columns * indexer.compress_ratio,
        )
        attn.impl.forward(
            attn,
            main_q,
            attn.kv_cache,
            main,
            output,
            token_to_req=raw.token_to_req,
        )

    plans = getattr(attn, "_native_decode_plans", None)
    if plans is None:
        attn._native_decode_plans = plans = QSADecodePlans()
    # The key must use the same capacity, query rows and decode shape as the
    # recorded workspace and grid.
    selection_config = (
        columns,
        num_tokens,
        compressed.num_prefills == 0 and compressed.decode_query_len == num_tokens,
    )
    plans.run(anchors, selection_config, body)
