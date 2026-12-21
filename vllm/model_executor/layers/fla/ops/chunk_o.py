# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# ruff: noqa: E501


import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.triton_utils.tile import tile_pointers, use_gfx906_inner_grid

from .index import prepare_chunk_indices
from .op import exp
from .utils import (
    FLA_GDN_FIX_BT,
    GFX906_GDN_TRITON_PREFILL_ENABLED,
    check_shared_mem,
    gdn_autotune,
    is_nvidia_hopper,
)

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8]


def _is_gfx906_rocm() -> bool:
    capability = current_platform.get_device_capability()
    return (
        current_platform.is_rocm()
        and capability is not None
        and capability.major == 9
        and capability.minor == 0
    )


def _chunk_fwd_o_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None,
    scale: float,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
) -> torch.Tensor:
    B, T, Hg, _ = q.shape
    H = v.shape[-2]
    BT = chunk_size
    head_ratio = H // Hg
    o = torch.empty_like(v)

    if cu_seqlens is None:
        seq_ranges = [(b, b, 0, T) for b in range(B)]
    else:
        seq_ranges = [
            (0, i, int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item()))
            for i in range(len(cu_seqlens) - 1)
        ]

    chunk_offset = 0
    for batch_idx, _seq_idx, seq_start, seq_end in seq_ranges:
        local_chunk_offset = chunk_offset
        for chunk_start in range(seq_start, seq_end, BT):
            chunk_end = min(chunk_start + BT, seq_end)

            for head_idx in range(H):
                key_head_idx = head_idx // head_ratio
                q_chunk = q[batch_idx, chunk_start:chunk_end, key_head_idx].float()
                k_chunk = k[batch_idx, chunk_start:chunk_end, key_head_idx].float()
                v_chunk = v[batch_idx, chunk_start:chunk_end, head_idx].float()
                h_chunk = h[batch_idx, local_chunk_offset, head_idx].float()

                out_chunk = torch.matmul(q_chunk, h_chunk)
                attn = torch.matmul(q_chunk, k_chunk.transpose(0, 1))

                if g is not None:
                    g_chunk = g[batch_idx, chunk_start:chunk_end, head_idx].float()
                    out_chunk = out_chunk * torch.exp(g_chunk).unsqueeze(-1)
                    attn = attn * torch.exp(g_chunk.unsqueeze(1) - g_chunk.unsqueeze(0))

                attn = torch.tril(attn, diagonal=0)
                out_chunk = (out_chunk + torch.matmul(attn, v_chunk)) * scale
                o[batch_idx, chunk_start:chunk_end, head_idx] = out_chunk.to(o.dtype)

            local_chunk_offset += 1

        chunk_offset += (seq_end - seq_start + BT - 1) // BT

    return o


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@gdn_autotune(
    gfx906_config=triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=3),
    configs=[
        triton.Config({"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BKV_LIST
        for BV in BKV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ],
    key=["H", "K", "V", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEADS_FIRST: tl.constexpr = False,
):
    i_v = tl.program_id(0)
    i_t = tl.program_id(2) if HEADS_FIRST else tl.program_id(1)
    i_bh = tl.program_id(1) if HEADS_FIRST else tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q, p_q_mask = tile_pointers(
            q, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK)
        )
        p_k, p_k_mask = tile_pointers(
            k, (K, T), (1, Hg * K), (i_k * BK, i_t * BT), (BK, BT)
        )
        p_h, p_h_mask = tile_pointers(h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV))
        # [BT, BK]
        b_q = tl.load(p_q, mask=p_q_mask, other=0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=p_k_mask, other=0)
        # [BK, BV]
        b_h = tl.load(p_h, mask=p_h_mask, other=0)

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, b_h)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g, p_g_mask = tile_pointers(g, (T,), (H,), (i_t * BT,), (BT,))
        b_g = tl.load(p_g, mask=p_g_mask, other=0)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v, p_v_mask = tile_pointers(v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV))
    p_o, p_o_mask = tile_pointers(o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV))
    b_v = tl.load(p_v, mask=p_v_mask, other=0)

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=p_o_mask)


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, Hg, K = q.shape
    V = v.shape[-1]
    H = v.shape[-2]
    BT = 64 if FLA_GDN_FIX_BT else min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if chunk_indices is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if _is_gfx906_rocm() and not GFX906_GDN_TRITON_PREFILL_ENABLED:
        return _chunk_fwd_o_eager(
            q=q,
            k=k,
            v=v,
            h=h,
            g=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
        )

    o = torch.empty_like(v)
    heads_first = k.dtype == torch.float16 and use_gfx906_inner_grid(T)

    def grid(meta):
        nv = triton.cdiv(V, meta["BV"])
        return (nv, B * H, NT) if heads_first else (nv, NT, B * H)

    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        HEADS_FIRST=heads_first,
    )
    return o
