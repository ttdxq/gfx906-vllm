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
from vllm.triton_utils.tile import tile_pointers

from .index import prepare_chunk_indices, prepare_chunk_offsets
from .op import exp
from .utils import GFX906_GDN_TRITON_PREFILL_ENABLED, gdn_autotune, use_cuda_graph

NUM_WARPS = [2, 4, 8, 16]


def _is_gfx906_rocm() -> bool:
    capability = current_platform.get_device_capability()
    return (
        current_platform.is_rocm()
        and capability is not None
        and capability.major == 9
        and capability.minor == 0
    )


def _prune_chunk_delta_h_configs(
    configs: list[triton.Config], named_args: dict, **kwargs
) -> list[triton.Config]:
    args = named_args | kwargs
    if not current_platform.is_rocm():
        return configs
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906():
        return configs
    # Both gfx906 configs use two stages to fit the 64 KiB LDS limit.
    # Prune to one so a new ragged tail never triggers timed autotuning.
    long_chunk = (
        (args["K"], args["V"], args["BT"]) == (128, 128, 64)
        and args["T"] >= 512
        and all(args[name].dtype == torch.float16 for name in ("k", "w", "v"))
    )
    warps = 8 if long_chunk else 4
    return [config for config in configs if config.num_warps == warps]


def _chunk_gated_delta_rule_fwd_h_eager(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    chunk_size: int,
    save_new_value: bool,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, Hg, K = k.shape
    V = u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size
    head_ratio = H // Hg

    if cu_seqlens is None:
        N = B
        seq_ranges = [(b, b, 0, T) for b in range(B)]
    else:
        N = len(cu_seqlens) - 1
        seq_ranges = [
            (0, i, int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item()))
            for i in range(N)
        ]

    NT = sum(
        (seq_end - seq_start + BT - 1) // BT for _, _, seq_start, seq_end in seq_ranges
    )
    h = k.new_empty(B, NT, H, K, V)
    final_state = (
        k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    )
    v_new = torch.empty_like(u) if save_new_value else None

    chunk_offset = 0
    for batch_idx, seq_idx, seq_start, seq_end in seq_ranges:
        for head_idx in range(H):
            key_head_idx = head_idx // head_ratio
            if initial_state is None:
                state = torch.zeros((K, V), device=k.device, dtype=torch.float32)
            else:
                state = initial_state[seq_idx, head_idx].float().clone()

            local_chunk_offset = chunk_offset
            for chunk_start in range(seq_start, seq_end, BT):
                chunk_end = min(chunk_start + BT, seq_end)

                h[batch_idx, local_chunk_offset, head_idx] = state.to(h.dtype)

                w_chunk = w[batch_idx, chunk_start:chunk_end, head_idx].float()
                u_chunk = u[batch_idx, chunk_start:chunk_end, head_idx].float()

                residual = u_chunk - torch.matmul(w_chunk, state)

                if g is not None:
                    g_chunk = g[batch_idx, chunk_start:chunk_end, head_idx].float()
                    g_last = torch.exp(g_chunk[-1])
                    residual = residual * torch.exp(
                        (g_chunk[-1] - g_chunk).unsqueeze(-1)
                    )
                    state = state * g_last

                if gk is not None:
                    gk_last = torch.exp(
                        gk[batch_idx, chunk_end - 1, head_idx].float()
                    ).unsqueeze(-1)
                    state = state * gk_last

                if save_new_value and v_new is not None:
                    v_new[batch_idx, chunk_start:chunk_end, head_idx] = residual.to(
                        v_new.dtype
                    )

                k_chunk = k[batch_idx, chunk_start:chunk_end, key_head_idx].float()
                state = state + torch.matmul(k_chunk.transpose(0, 1), residual)
                local_chunk_offset += 1

            if final_state is not None:
                final_state[seq_idx, head_idx] = state

        chunk_offset += (seq_end - seq_start + BT - 1) // BT

    return h, v_new, final_state


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@gdn_autotune(
    gfx906_config=[
        triton.Config({"BV": 32}, num_warps=4, num_stages=2),
        triton.Config({"BV": 32}, num_warps=8, num_stages=2),
    ],
    configs=[
        triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
        for BV in [32, 64]
    ],
    key=["H", "K", "V", "BT"],
    prune_configs_by={"early_config_prune": _prune_chunk_delta_h_configs},
    use_cuda_graph=use_cuda_graph,
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BK, BV]
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset
    h += ((boh * H + i_h) * K * V).to(tl.int64)
    v += ((bos * H + i_h) * V).to(tl.int64)
    k += ((bos * Hg + i_h // (H // Hg)) * K).to(tl.int64)
    w += ((bos * H + i_h) * K).to(tl.int64)
    if SAVE_NEW_VALUE:
        v_new += ((bos * H + i_h) * V).to(tl.int64)
    stride_v = H * V
    stride_h = H * K * V
    stride_k = Hg * K
    stride_w = H * K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K * V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K * V

    # load initial state
    if USE_INITIAL_STATE:
        p_h0_1, p_h0_1_mask = tile_pointers(h0, (K, V), (V, 1), (0, i_v * BV), (64, BV))
        b_h1 += tl.load(p_h0_1, mask=p_h0_1_mask, other=0).to(tl.float32)
        if K > 64:
            p_h0_2, p_h0_2_mask = tile_pointers(
                h0, (K, V), (V, 1), (64, i_v * BV), (64, BV)
            )
            b_h2 += tl.load(p_h0_2, mask=p_h0_2_mask, other=0).to(tl.float32)
        if K > 128:
            p_h0_3, p_h0_3_mask = tile_pointers(
                h0, (K, V), (V, 1), (128, i_v * BV), (64, BV)
            )
            b_h3 += tl.load(p_h0_3, mask=p_h0_3_mask, other=0).to(tl.float32)
        if K > 192:
            p_h0_4, p_h0_4_mask = tile_pointers(
                h0, (K, V), (V, 1), (192, i_v * BV), (64, BV)
            )
            b_h4 += tl.load(p_h0_4, mask=p_h0_4_mask, other=0).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        p_h1, p_h1_mask = tile_pointers(
            h + i_t * stride_h, (K, V), (V, 1), (0, i_v * BV), (64, BV)
        )
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=p_h1_mask)
        if K > 64:
            p_h2, p_h2_mask = tile_pointers(
                h + i_t * stride_h, (K, V), (V, 1), (64, i_v * BV), (64, BV)
            )
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=p_h2_mask)
        if K > 128:
            p_h3, p_h3_mask = tile_pointers(
                h + i_t * stride_h, (K, V), (V, 1), (128, i_v * BV), (64, BV)
            )
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=p_h3_mask)
        if K > 192:
            p_h4, p_h4_mask = tile_pointers(
                h + i_t * stride_h, (K, V), (V, 1), (192, i_v * BV), (64, BV)
            )
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=p_h4_mask)

        p_w, p_w_mask = tile_pointers(w, (T, K), (stride_w, 1), (i_t * BT, 0), (BT, 64))
        b_w = tl.load(p_w, mask=p_w_mask, other=0)
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w, p_w_mask = tile_pointers(
                w, (T, K), (stride_w, 1), (i_t * BT, 64), (BT, 64)
            )
            b_w = tl.load(p_w, mask=p_w_mask, other=0)
            b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w, p_w_mask = tile_pointers(
                w, (T, K), (stride_w, 1), (i_t * BT, 128), (BT, 64)
            )
            b_w = tl.load(p_w, mask=p_w_mask, other=0)
            b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w, p_w_mask = tile_pointers(
                w, (T, K), (stride_w, 1), (i_t * BT, 192), (BT, 64)
            )
            b_w = tl.load(p_w, mask=p_w_mask, other=0)
            b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        p_v, p_v_mask = tile_pointers(
            v, (T, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV)
        )
        b_v = tl.load(p_v, mask=p_v_mask, other=0) - b_v

        if SAVE_NEW_VALUE:
            p_v, p_v_mask = tile_pointers(
                v_new, (T, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV)
            )
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=p_v_mask)

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            p_g, p_g_mask = tile_pointers(
                g + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,)
            )
            b_g = tl.load(p_g, mask=p_g_mask, other=0)
            b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
            b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            b_h1 *= exp(b_gk_last1)[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                b_h2 *= exp(b_gk_last2)[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                b_h3 *= exp(b_gk_last3)[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                b_h4 *= exp(b_gk_last4)[:, None]
        b_v = b_v.to(k.dtype.element_ty)

        p_k, p_k_mask = tile_pointers(k, (K, T), (1, stride_k), (0, i_t * BT), (64, BT))
        b_k = tl.load(p_k, mask=p_k_mask, other=0)
        b_h1 += tl.dot(b_k, b_v)
        if K > 64:
            p_k, p_k_mask = tile_pointers(
                k, (K, T), (1, stride_k), (64, i_t * BT), (64, BT)
            )
            b_k = tl.load(p_k, mask=p_k_mask, other=0)
            b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k, p_k_mask = tile_pointers(
                k, (K, T), (1, stride_k), (128, i_t * BT), (64, BT)
            )
            b_k = tl.load(p_k, mask=p_k_mask, other=0)
            b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k, p_k_mask = tile_pointers(
                k, (K, T), (1, stride_k), (192, i_t * BT), (64, BT)
            )
            b_k = tl.load(p_k, mask=p_k_mask, other=0)
            b_h4 += tl.dot(b_k, b_v)
    # epilogue
    if STORE_FINAL_STATE:
        p_ht, p_ht_mask = tile_pointers(ht, (K, V), (V, 1), (0, i_v * BV), (64, BV))
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=p_ht_mask)
        if K > 64:
            p_ht, p_ht_mask = tile_pointers(
                ht, (K, V), (V, 1), (64, i_v * BV), (64, BV)
            )
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=p_ht_mask)
        if K > 128:
            p_ht, p_ht_mask = tile_pointers(
                ht, (K, V), (V, 1), (128, i_v * BV), (64, BV)
            )
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=p_ht_mask)
        if K > 192:
            p_ht, p_ht_mask = tile_pointers(
                ht, (K, V), (V, 1), (192, i_v * BV), (64, BV)
            )
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=p_ht_mask)


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,  # SY: remove this argument and force chunk size 64?
    save_new_value: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # This kernel is slightly different from fla to support Q/K with different head numbers.
    # In fla, Q/K always have the same head number, so Hg is always equal to H.
    B, T, Hg, K = k.shape
    V = u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        assert chunk_indices is not None
        N, NT, chunk_offsets = (
            len(cu_seqlens) - 1,
            len(chunk_indices),
            prepare_chunk_offsets(cu_seqlens, BT),
        )
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    if _is_gfx906_rocm() and not GFX906_GDN_TRITON_PREFILL_ENABLED:
        return _chunk_gated_delta_rule_fwd_h_eager(
            k=k,
            w=w,
            u=u,
            g=g,
            gk=gk,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            save_new_value=save_new_value,
            cu_seqlens=cu_seqlens,
        )

    h = k.new_empty(B, NT, H, K, V)
    final_state = (
        k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
    )
    return h, v_new, final_state
