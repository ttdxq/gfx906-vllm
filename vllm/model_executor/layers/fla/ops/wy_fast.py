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
from .utils import (
    GFX906_GDN_TRITON_PREFILL_ENABLED,
    gdn_autotune,
    prune_gdn_prefill_stages,
)


def _is_gfx906_rocm() -> bool:
    capability = current_platform.get_device_capability()
    return (
        current_platform.is_rocm()
        and capability is not None
        and capability.major == 9
        and capability.minor == 0
    )


def _recompute_w_u_fwd_eager(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, Hg, K = k.shape
    H = v.shape[-2]
    BT = A.shape[-1]
    head_ratio = H // Hg

    u = torch.empty_like(v)
    w = k.new_empty(B, T, H, K)

    if cu_seqlens is None:
        seq_ranges = [(b, 0, T) for b in range(B)]
    else:
        seq_ranges = [
            (0, int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item()))
            for i in range(len(cu_seqlens) - 1)
        ]

    for batch_idx, seq_start, seq_end in seq_ranges:
        for chunk_start in range(seq_start, seq_end, BT):
            chunk_end = min(chunk_start + BT, seq_end)
            chunk_len = chunk_end - chunk_start

            for head_idx in range(H):
                key_head_idx = head_idx // head_ratio
                beta_chunk = beta[batch_idx, chunk_start:chunk_end, head_idx].float()
                g_chunk = torch.exp(
                    g_cumsum[batch_idx, chunk_start:chunk_end, head_idx].float()
                )
                a_block = A[
                    batch_idx, chunk_start:chunk_end, head_idx, :chunk_len
                ].float()

                v_chunk = v[batch_idx, chunk_start:chunk_end, head_idx].float()
                u_chunk = torch.matmul(a_block, v_chunk * beta_chunk.unsqueeze(-1))
                u[batch_idx, chunk_start:chunk_end, head_idx] = u_chunk.to(u.dtype)

                k_chunk = k[batch_idx, chunk_start:chunk_end, key_head_idx].float()
                w_chunk = torch.matmul(
                    a_block,
                    k_chunk * beta_chunk.unsqueeze(-1) * g_chunk.unsqueeze(-1),
                )
                w[batch_idx, chunk_start:chunk_end, head_idx] = w_chunk.to(w.dtype)

    return w, u


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@gdn_autotune(
    gfx906_config=[
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=1),
    ],
    prune_configs_by={"early_config_prune": prune_gdn_prefill_stages},
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=["H", "K", "V", "BT", "BK", "BV", "IS_VARLEN"],
)
@triton.jit(do_not_specialize=["T"])
def recompute_w_u_fwd_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEADS_FIRST: tl.constexpr = False,
):
    i_t = tl.program_id(1) if HEADS_FIRST else tl.program_id(0)
    i_bh = tl.program_id(0) if HEADS_FIRST else tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    p_beta, p_beta_mask = tile_pointers(
        beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,)
    )
    p_g, p_g_mask = tile_pointers(g + (bos * H + i_h), (T,), (H,), (i_t * BT,), (BT,))
    p_A, p_A_mask = tile_pointers(
        A + (bos * H + i_h) * BT, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT)
    )
    b_beta = tl.load(p_beta, mask=p_beta_mask, other=0)
    b_A = tl.load(p_A, mask=p_A_mask, other=0)
    b_g = tl.exp(tl.load(p_g, mask=p_g_mask, other=0))

    for i_v in range(tl.cdiv(V, BV)):
        p_v, p_v_mask = tile_pointers(
            v + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV)
        )
        p_u, p_u_mask = tile_pointers(
            u + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV)
        )
        b_v = tl.load(p_v, mask=p_v_mask, other=0)
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=p_u_mask)

    for i_k in range(tl.cdiv(K, BK)):
        p_k, p_k_mask = tile_pointers(
            k + (bos * Hg + i_h // (H // Hg)) * K,
            (T, K),
            (Hg * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
        )
        p_w, p_w_mask = tile_pointers(
            w + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK)
        )
        b_k = tl.load(p_k, mask=p_k_mask, other=0)
        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kb)
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=p_w_mask)


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, Hg, K = k.shape
    V = v.shape[-1]
    H = v.shape[-2]
    BT = A.shape[-1]

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if chunk_indices is None else len(chunk_indices)
    BK = 64
    BV = 64

    if _is_gfx906_rocm() and not GFX906_GDN_TRITON_PREFILL_ENABLED:
        return _recompute_w_u_fwd_eager(
            k=k,
            v=v,
            beta=beta,
            g_cumsum=g_cumsum,
            A=A,
            cu_seqlens=cu_seqlens,
        )

    u = torch.empty_like(v)
    w = k.new_empty(B, T, H, K)
    heads_first = k.dtype == torch.float16 and use_gfx906_inner_grid(T)
    grid = (B * H, NT) if heads_first else (NT, B * H)
    recompute_w_u_fwd_kernel[grid](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        HEADS_FIRST=heads_first,
    )
    return w, u
