# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ragged MLA prefill for gfx906, including cached-context partials."""

from typing import TYPE_CHECKING, ClassVar

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.attention.backends.mla.prefill.base import MLADimensions, MLAPrefillBackend

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonPrefillMetadata,
    )
    from vllm.platforms.interface import DeviceCapability


@triton.jit(do_not_specialize_on_alignment=["QueryStarts", "KVStarts"])
def _mla_prefill_kernel(
    Q,
    K,
    V,
    Out,
    LSE,
    QueryStarts,
    KVStarts,
    scale,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    num_tokens,
    CAUSAL: tl.constexpr,
    QK_DIM: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    V_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    request = tl.program_id(2)
    head = tl.program_id(1)
    start = tl.program_id(0) * BLOCK_M
    q_start = tl.load(QueryStarts + request).to(tl.int64)
    q_len = tl.load(QueryStarts + request + 1) - q_start
    if start >= q_len:
        return
    kv_start = tl.load(KVStarts + request).to(tl.int64)
    kv_len = tl.load(KVStarts + request + 1) - kv_start
    rows = start + tl.arange(0, BLOCK_M)
    qk_cols = tl.arange(0, BLOCK_QK)
    v_cols = tl.arange(0, V_DIM)
    q = tl.load(
        Q + (q_start + rows[:, None]) * stride_qt + head * stride_qh + qk_cols[None, :],
        mask=(rows[:, None] < q_len) & (qk_cols[None, :] < QK_DIM),
        other=0.0,
    )
    row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    denom = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, V_DIM), tl.float32)
    end = tl.minimum(kv_len, start + BLOCK_M) if CAUSAL else kv_len
    for offset in range(0, end, BLOCK_N):
        keys = offset + tl.arange(0, BLOCK_N)
        k = tl.load(
            K
            + (kv_start + keys[None, :]) * stride_kt
            + head * stride_kh
            + qk_cols[:, None],
            mask=(keys[None, :] < kv_len) & (qk_cols[:, None] < QK_DIM),
            other=0.0,
        )
        v = tl.load(
            V
            + (kv_start + keys[:, None]) * stride_vt
            + head * stride_vh
            + v_cols[None, :],
            mask=keys[:, None] < kv_len,
            other=0.0,
        )
        scores = tl.dot(q, k) * scale
        valid = keys[None, :] < kv_len
        if CAUSAL:
            valid = valid & (keys[None, :] <= rows[:, None])
        scores = tl.where(valid, scores, -float("inf"))
        new_max = tl.maximum(row_max, tl.max(scores, 1))
        correction = tl.exp(row_max - new_max)
        probs = tl.exp(scores - new_max[:, None])
        denom = denom * correction + tl.sum(probs, 1)
        acc = tl.dot(probs.to(v.dtype), v, acc * correction[:, None])
        row_max = new_max

    # An empty context contributes zero probability when merged with new tokens.
    result = acc / tl.where(denom > 0, denom, 1.0)[:, None]
    tl.store(
        Out
        + (q_start + rows[:, None]) * stride_ot
        + head * stride_oh
        + v_cols[None, :],
        result,
        mask=rows[:, None] < q_len,
    )
    if LSE is not None:
        tl.store(
            LSE + head.to(tl.int64) * num_tokens + q_start + rows,
            row_max + tl.log(denom),
            mask=rows < q_len,
        )


class RocmTritonMLAPrefillBackend(MLAPrefillBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16]
    supported_mla_dimensions: ClassVar[list[MLADimensions]] = [
        MLADimensions(qk_nope_head_dim=nope, qk_rope_head_dim=64, v_head_dim=128)
        for nope in (64, 128)
    ]

    @staticmethod
    def get_name() -> str:
        return "ROCM_TRITON"

    @classmethod
    def supports_compute_capability(
        cls, device_capability: "DeviceCapability | None"
    ) -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx906

        return on_gfx906()

    @classmethod
    def is_available(cls) -> bool:
        return HAS_TRITON

    def supports_out(self) -> bool:
        return True

    def _prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        query_starts: torch.Tensor,
        kv_starts: torch.Tensor,
        max_query_len: int,
        causal: bool,
        return_lse: bool,
        out: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens, heads, qk_dim = q.shape
        if out is None:
            out = q.new_empty((tokens, heads, self.v_head_dim))
        lse = q.new_empty((heads, tokens), dtype=torch.float32) if return_lse else None
        if tokens:
            block_m = 32
            grid = (
                triton.cdiv(max_query_len, block_m),
                heads,
                query_starts.numel() - 1,
            )
            _mla_prefill_kernel[grid](
                q,
                k,
                v,
                out,
                lse,
                query_starts,
                kv_starts,
                self.scale,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                out.stride(0),
                out.stride(1),
                tokens,
                CAUSAL=causal,
                QK_DIM=qk_dim,
                BLOCK_QK=triton.next_power_of_2(qk_dim),
                V_DIM=self.v_head_dim,
                BLOCK_M=block_m,
                BLOCK_N=32,
                num_warps=4,
                num_stages=1,
            )
        return out, lse

    def run_prefill_new_tokens(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_softmax_lse: bool,
        out: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert output_scale is None
        meta = self._prefill_metadata
        result, lse = self._prefill(
            q,
            k,
            v,
            meta.query_start_loc,
            meta.query_start_loc,
            meta.max_query_len,
            True,
            return_softmax_lse,
            out,
        )
        return result if lse is None else (result, lse)

    def run_prefill_context_chunk(
        self,
        chunk: "MLACommonPrefillMetadata.ContextChunk",
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result, lse = self._prefill(
            q,
            k,
            v,
            chunk.query_start_loc,
            chunk.cu_seq_lens,
            chunk.max_query_len,
            False,
            True,
            out,
        )
        assert lse is not None
        return result, lse
