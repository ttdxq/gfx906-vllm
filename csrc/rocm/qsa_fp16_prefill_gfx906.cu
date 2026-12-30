// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native gfx906 FP16 QSA sparse paged/windowed prefill attention kernel.
// Uses 64 lanes/token (4 FP16 dims/lane), 4 Q-heads/wave (2 waves/CTA = 1 KV
// head of 8 Q-heads sharing L1), 4-way pipelined K/V loads, pure-DPP 64-lane
// and 16-lane reductions with readlane scalar broadcasts, zero LDS, zero
// barriers, and 4 waves/SIMD occupancy. Online softmax updates at every
// 16-token tile boundary so windowed head passes, paged fallback, and draft
// single-row slices produce bit-identical FP16 outputs.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <string>

#include "gfx906/ops.h"

namespace {

#if defined(__gfx906__)

using f16x2_v = _Float16 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ float readlane_f32(float v, int lane) {
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), lane));
}

static __device__ __forceinline__ float dot2_f16(uint32_t a_u32, uint32_t b_u32,
                                                 float c) {
  f16x2_v a = *reinterpret_cast<const f16x2_v*>(&a_u32);
  f16x2_v b = *reinterpret_cast<const f16x2_v*>(&b_u32);
  return __builtin_amdgcn_fdot2(a, b, c, false);
}

// Interleaved 4-head 64-lane DPP sum into wave-uniform scalars (0 LDS, 0
// ds_bpermute). Interleaving 4 independent registers hides gfx906's 2-cycle
// VALU->DPP hazard between stages.
static __device__ __forceinline__ void wave64_sum4_to_scalar(
    float v0, float v1, float v2, float v3, float& o0, float& o1, float& o2,
    float& o3) {
  asm volatile(
      "s_nop 1\n\t"
      "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0x8 bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 row_bcast:31 row_mask:0x8 bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 row_bcast:31 row_mask:0x8 bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 row_bcast:31 row_mask:0x8 bank_mask:0xf\n\t"
      "s_nop 1"
      : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
  o0 = readlane_f32(v0, 63);
  o1 = readlane_f32(v1, 63);
  o2 = readlane_f32(v2, 63);
  o3 = readlane_f32(v3, 63);
}

static __device__ __forceinline__ void row16_max4(float& v0, float& v1,
                                                  float& v2, float& v3) {
  asm volatile(
      "s_nop 1\n\t"
      "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_max_f32_dpp %1, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_max_f32_dpp %2, %2, %2 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_max_f32_dpp %3, %3, %3 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_max_f32_dpp %1, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_max_f32_dpp %2, %2, %2 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_max_f32_dpp %3, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "s_nop 1"
      : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
}

static __device__ __forceinline__ void row16_sum4(float& v0, float& v1,
                                                  float& v2, float& v3) {
  asm volatile(
      "s_nop 1\n\t"
      "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf "
      "bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %1, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %2, %2, %2 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "v_add_f32_dpp %3, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
      "s_nop 1"
      : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
}

#endif  // defined(__gfx906__)

template <bool WINDOW_MODE>
__global__ __launch_bounds__(128, 4) void qsa_fp16_prefill_gfx906_kernel(
    const half* __restrict__ Q, const half* __restrict__ K,
    const half* __restrict__ V, const int32_t* __restrict__ indices,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ query_positions_i32,
    const int64_t* __restrict__ query_positions_i64,
    const int32_t* __restrict__ window_bounds, float* __restrict__ window_state,
    half* __restrict__ Out, int num_rows, int num_kv_heads,
    int num_cache_blocks, int num_requests, int page_size, int page_table_width,
    int topk, int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_kv_block, int64_t stride_kv_tok, int64_t stride_k_head,
    int64_t stride_v_head, int64_t stride_idx_row, int64_t stride_table_req,
    int64_t stride_out_row, int64_t stride_out_head) {
#if defined(__gfx906__)
  const int kv_head = blockIdx.x;
  const int row = blockIdx.y;
  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int first_head = kv_head * 8 + wave * 4;
  const int num_tiles = (topk + 15) >> 4;

  int tile_start = 0;
  int tile_end = num_tiles;
  if constexpr (WINDOW_MODE) {
    tile_start = window_bounds[row];
    tile_end = window_bounds[num_rows + row];
    if (tile_start < 0 || tile_end > num_tiles || tile_start >= tile_end) {
      return;
    }
  } else if (query_positions_i32 != nullptr || query_positions_i64 != nullptr) {
    int64_t pos = (query_positions_i64 != nullptr)
                      ? query_positions_i64[row]
                      : static_cast<int64_t>(query_positions_i32[row]);
    int64_t visible = pos + 1;
    if (visible < 0) visible = 0;
    if (visible > topk) visible = topk;
    int num_visible_tiles = static_cast<int>((visible + 15) >> 4);
    if (num_visible_tiles < tile_end) tile_end = num_visible_tiles;
  }

  uint2 qv[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const half* qp = Q + static_cast<int64_t>(row) * stride_q_row +
                     static_cast<int64_t>(first_head + h) * stride_q_head +
                     lane * 4;
    qv[h] = *reinterpret_cast<const uint2*>(qp);
  }

  float acc[4][4];
  float m[4];
  float l[4];
  const int num_query_heads = num_kv_heads * 8;
  if constexpr (WINDOW_MODE) {
    if (tile_start > 0) {
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float* st =
            window_state +
            (static_cast<int64_t>(row) * num_query_heads + first_head + h) *
                260;
        m[h] = st[256];
        l[h] = st[257];
        float4 a4 = *reinterpret_cast<const float4*>(st + lane * 4);
        acc[h][0] = a4.x;
        acc[h][1] = a4.y;
        acc[h][2] = a4.z;
        acc[h][3] = a4.w;
      }
    } else {
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        m[h] = -1.0e20f;
        l[h] = 0.0f;
        acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
      }
    }
  } else {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      m[h] = -1.0e20f;
      l[h] = 0.0f;
      acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
    }
  }

  bool req_valid = true;
  const int32_t* req_table = nullptr;
  if constexpr (!WINDOW_MODE) {
    int req = token_to_req[row];
    req_valid = (req >= 0 && req < num_requests);
    int safe_req = req_valid ? req : 0;
    req_table = block_table + static_cast<int64_t>(safe_req) * stride_table_req;
  }

  // (HEAD_DIM^-0.5) * log2(e) for HEAD_DIM = 256.
  constexpr float scale_log2 = 0.0625f * 1.4426950408889634f;
  const int32_t* idx_row = indices + static_cast<int64_t>(row) * stride_idx_row;
  const half* k_base = K + static_cast<int64_t>(kv_head) * stride_k_head + lane * 4;
  const half* v_base = V + static_cast<int64_t>(kv_head) * stride_v_head + lane * 4;

  for (int tile = tile_start; tile < tile_end; ++tile) {
    int col_base = tile << 4;
    int my_col = col_base + (lane & 15);
    int my_tok = (my_col < topk) ? idx_row[my_col] : -1;

    // Unified KV offset in 8-half (16-byte) units fits in int32 up to 32 GiB.
    int32_t my_kv_q8 = -1;
    if constexpr (WINDOW_MODE) {
      if (my_tok >= 0 && my_tok < page_size) {
        my_kv_q8 =
            static_cast<int32_t>((static_cast<int64_t>(my_tok) * stride_kv_tok) >> 3);
      }
    } else {
      if (req_valid && my_tok >= 0) {
        int lpage = my_tok / page_size;
        int poff = my_tok % page_size;
        if (lpage < page_table_width) {
          int ppage = req_table[lpage];
          if (ppage >= 0 && ppage < num_cache_blocks) {
            my_kv_q8 = static_cast<int32_t>(
                (static_cast<int64_t>(ppage) * stride_kv_block +
                 static_cast<int64_t>(poff) * stride_kv_tok) >>
                3);
          }
        }
      }
    }

    float sc[4] = {-1.0e20f, -1.0e20f, -1.0e20f, -1.0e20f};

    for (int tb = 0; tb < 16; tb += 4) {
      int32_t o0 = __builtin_amdgcn_readlane(my_kv_q8, tb + 0);
      int32_t o1 = __builtin_amdgcn_readlane(my_kv_q8, tb + 1);
      int32_t o2 = __builtin_amdgcn_readlane(my_kv_q8, tb + 2);
      int32_t o3 = __builtin_amdgcn_readlane(my_kv_q8, tb + 3);
      uint2 k0 = (o0 >= 0) ? *reinterpret_cast<const uint2*>(
                                 k_base + (static_cast<int64_t>(o0) << 3))
                           : make_uint2(0, 0);
      uint2 k1 = (o1 >= 0) ? *reinterpret_cast<const uint2*>(
                                 k_base + (static_cast<int64_t>(o1) << 3))
                           : make_uint2(0, 0);
      uint2 k2 = (o2 >= 0) ? *reinterpret_cast<const uint2*>(
                                 k_base + (static_cast<int64_t>(o2) << 3))
                           : make_uint2(0, 0);
      uint2 k3 = (o3 >= 0) ? *reinterpret_cast<const uint2*>(
                                 k_base + (static_cast<int64_t>(o3) << 3))
                           : make_uint2(0, 0);

      int32_t offs[4] = {o0, o1, o2, o3};
      uint2 ks[4] = {k0, k1, k2, k3};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (offs[u] >= 0) {
          uint2 kv = ks[u];
          float d0 = dot2_f16(qv[0].y, kv.y, dot2_f16(qv[0].x, kv.x, 0.0f));
          float d1 = dot2_f16(qv[1].y, kv.y, dot2_f16(qv[1].x, kv.x, 0.0f));
          float d2 = dot2_f16(qv[2].y, kv.y, dot2_f16(qv[2].x, kv.x, 0.0f));
          float d3 = dot2_f16(qv[3].y, kv.y, dot2_f16(qv[3].x, kv.x, 0.0f));
          float r0, r1, r2, r3;
          wave64_sum4_to_scalar(d0, d1, d2, d3, r0, r1, r2, r3);
          bool hit = ((lane & 15) == (tb + u));
          sc[0] = hit ? (r0 * scale_log2) : sc[0];
          sc[1] = hit ? (r1 * scale_log2) : sc[1];
          sc[2] = hit ? (r2 * scale_log2) : sc[2];
          sc[3] = hit ? (r3 * scale_log2) : sc[3];
        }
      }
    }

    float tmax0 = sc[0], tmax1 = sc[1], tmax2 = sc[2], tmax3 = sc[3];
    row16_max4(tmax0, tmax1, tmax2, tmax3);
    float tmax[4] = {tmax0, tmax1, tmax2, tmax3};
    float p[4];
    float alpha[4];
    bool my_valid = (my_kv_q8 >= 0);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float tm = readlane_f32(tmax[h], 0);
      float nm = fmaxf(m[h], tm);
      alpha[h] = exp2f(m[h] - nm);
      m[h] = nm;
      p[h] = my_valid ? exp2f(sc[h] - nm) : 0.0f;
    }
    float tsum0 = p[0], tsum1 = p[1], tsum2 = p[2], tsum3 = p[3];
    row16_sum4(tsum0, tsum1, tsum2, tsum3);
    float tsum[4] = {tsum0, tsum1, tsum2, tsum3};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float ts = readlane_f32(tsum[h], 0);
      l[h] = fmaf(l[h], alpha[h], ts);
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[h][k] *= alpha[h];
    }

    uint32_t ph[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      half hval = __float2half(p[h]);
      ph[h] = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&hval));
    }

    for (int tb = 0; tb < 16; tb += 4) {
      int32_t o0 = __builtin_amdgcn_readlane(my_kv_q8, tb + 0);
      int32_t o1 = __builtin_amdgcn_readlane(my_kv_q8, tb + 1);
      int32_t o2 = __builtin_amdgcn_readlane(my_kv_q8, tb + 2);
      int32_t o3 = __builtin_amdgcn_readlane(my_kv_q8, tb + 3);
      uint2 v0 = (o0 >= 0) ? *reinterpret_cast<const uint2*>(
                                 v_base + (static_cast<int64_t>(o0) << 3))
                           : make_uint2(0, 0);
      uint2 v1 = (o1 >= 0) ? *reinterpret_cast<const uint2*>(
                                 v_base + (static_cast<int64_t>(o1) << 3))
                           : make_uint2(0, 0);
      uint2 v2 = (o2 >= 0) ? *reinterpret_cast<const uint2*>(
                                 v_base + (static_cast<int64_t>(o2) << 3))
                           : make_uint2(0, 0);
      uint2 v3 = (o3 >= 0) ? *reinterpret_cast<const uint2*>(
                                 v_base + (static_cast<int64_t>(o3) << 3))
                           : make_uint2(0, 0);

      if (o0 >= 0 || o1 >= 0) {
        uint32_t vp0 = (v0.x & 0xFFFFu) | ((v1.x & 0xFFFFu) << 16);
        uint32_t vp1 = (v0.x >> 16) | (v1.x & 0xFFFF0000u);
        uint32_t vp2 = (v0.y & 0xFFFFu) | ((v1.y & 0xFFFFu) << 16);
        uint32_t vp3 = (v0.y >> 16) | (v1.y & 0xFFFF0000u);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          uint32_t p01 = __builtin_amdgcn_readlane(ph[h], tb + 0) |
                         (__builtin_amdgcn_readlane(ph[h], tb + 1) << 16);
          acc[h][0] = dot2_f16(p01, vp0, acc[h][0]);
          acc[h][1] = dot2_f16(p01, vp1, acc[h][1]);
          acc[h][2] = dot2_f16(p01, vp2, acc[h][2]);
          acc[h][3] = dot2_f16(p01, vp3, acc[h][3]);
        }
      }
      if (o2 >= 0 || o3 >= 0) {
        uint32_t vp0 = (v2.x & 0xFFFFu) | ((v3.x & 0xFFFFu) << 16);
        uint32_t vp1 = (v2.x >> 16) | (v3.x & 0xFFFF0000u);
        uint32_t vp2 = (v2.y & 0xFFFFu) | ((v3.y & 0xFFFFu) << 16);
        uint32_t vp3 = (v2.y >> 16) | (v3.y & 0xFFFF0000u);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          uint32_t p23 = __builtin_amdgcn_readlane(ph[h], tb + 2) |
                         (__builtin_amdgcn_readlane(ph[h], tb + 3) << 16);
          acc[h][0] = dot2_f16(p23, vp0, acc[h][0]);
          acc[h][1] = dot2_f16(p23, vp1, acc[h][1]);
          acc[h][2] = dot2_f16(p23, vp2, acc[h][2]);
          acc[h][3] = dot2_f16(p23, vp3, acc[h][3]);
        }
      }
    }
  }

  if constexpr (WINDOW_MODE) {
    if (tile_end < num_tiles) {
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float* st =
            window_state +
            (static_cast<int64_t>(row) * num_query_heads + first_head + h) *
                260;
        *reinterpret_cast<float4*>(st + lane * 4) =
            make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        if (lane == 0) {
          st[256] = m[h];
          st[257] = l[h];
        }
      }
      return;
    }
  }

#pragma unroll
  for (int h = 0; h < 4; ++h) {
    bool has_vals = (l[h] > 0.0f);
    float denom = fmaxf(l[h], 1.0e-20f);
    half out4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      out4[k] = has_vals ? __float2half(acc[h][k] / denom) : __float2half(0.0f);
    }
    half* op = Out + static_cast<int64_t>(row) * stride_out_row +
               static_cast<int64_t>(first_head + h) * stride_out_head +
               lane * 4;
    *reinterpret_cast<uint2*>(op) = *reinterpret_cast<uint2*>(out4);
  }
#endif  // defined(__gfx906__)
}

}  // namespace

void qsa_fp16_prefill_gfx906(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& indices, const at::Tensor& block_table,
    const at::Tensor& token_to_req, at::Tensor& out,
    const std::optional<at::Tensor>& query_positions,
    const std::optional<at::Tensor>& window_bounds,
    const std::optional<at::Tensor>& window_state) {
  TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() &&
                  indices.is_cuda() && block_table.is_cuda() &&
                  token_to_req.is_cuda() && out.is_cuda(),
              "qsa_fp16_prefill_gfx906 requires CUDA/HIP tensors");
  TORCH_CHECK(q.scalar_type() == at::kHalf &&
                  k_cache.scalar_type() == at::kHalf &&
                  v_cache.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "qsa_fp16_prefill_gfx906 requires FP16 Q/K/V/Out");
  TORCH_CHECK(q.dim() == 3 && k_cache.dim() == 4 &&
                  v_cache.sizes() == k_cache.sizes() &&
                  out.sizes() == q.sizes(),
              "qsa_fp16_prefill_gfx906 received invalid Q/K/V/Out shapes");
  const int64_t num_rows = q.size(0);
  const int64_t num_query_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t num_cache_blocks = k_cache.size(0);
  const int64_t page_size = k_cache.size(1);
  const int64_t num_kv_heads = k_cache.size(2);
  const int64_t topk = indices.size(1);
  TORCH_CHECK(head_dim == 256 && num_kv_heads > 0 &&
                  num_query_heads == num_kv_heads * 8,
              "qsa_fp16_prefill_gfx906 requires head_dim=256 and group_size=8");
  TORCH_CHECK(num_rows <= 65535 && topk > 0,
              "qsa_fp16_prefill_gfx906 requires 0 <= num_rows <= 65535, topk>0");
  if (num_rows == 0) {
    return;
  }

  TORCH_CHECK(indices.scalar_type() == at::kInt &&
                  block_table.scalar_type() == at::kInt &&
                  token_to_req.scalar_type() == at::kInt,
              "qsa_fp16_prefill_gfx906 requires int32 metadata");
  TORCH_CHECK(q.stride(2) == 1 && out.stride(2) == 1 &&
                  k_cache.stride(3) == 1 && v_cache.stride(3) == 1 &&
                  indices.stride(1) == 1 && block_table.stride(1) == 1 &&
                  token_to_req.stride(0) == 1,
              "qsa_fp16_prefill_gfx906 requires unit inner strides");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 8 == 0 &&
                  q.stride(0) % 4 == 0 && q.stride(1) % 4 == 0 &&
                  out.stride(0) % 4 == 0 && out.stride(1) % 4 == 0 &&
                  k_cache.stride(1) == v_cache.stride(1) &&
                  k_cache.stride(1) % 8 == 0 && k_cache.stride(2) % 4 == 0 &&
                  v_cache.stride(2) % 4 == 0 &&
                  (num_cache_blocks == 1 ||
                   (k_cache.stride(0) == v_cache.stride(0) &&
                    k_cache.stride(0) % 8 == 0)),
              "qsa_fp16_prefill_gfx906 requires aligned KV strides");
  const int64_t max_kv_off =
      (num_cache_blocks - 1) * k_cache.stride(0) +
      (page_size - 1) * k_cache.stride(1);
  TORCH_CHECK(max_kv_off < (int64_t{1} << 34),
              "qsa_fp16_prefill_gfx906 KV offset exceeds 32-bit q8 range");

  const bool is_window = window_bounds.has_value();
  TORCH_CHECK(is_window == window_state.has_value(),
              "window_bounds and window_state must be provided together");
  const int32_t* qp_i32 = nullptr;
  const int64_t* qp_i64 = nullptr;
  if (query_positions.has_value()) {
    const auto& qp = *query_positions;
    TORCH_CHECK(qp.is_cuda() && qp.is_contiguous() && qp.numel() == num_rows,
                "query_positions must be contiguous [num_rows] on GPU");
    if (qp.scalar_type() == at::kInt) {
      qp_i32 = qp.data_ptr<int32_t>();
    } else if (qp.scalar_type() == at::kLong) {
      qp_i64 = qp.data_ptr<int64_t>();
    } else {
      TORCH_CHECK(false, "query_positions must be int32 or int64");
    }
  }
  const int32_t* wb_ptr = nullptr;
  float* ws_ptr = nullptr;
  if (is_window) {
    TORCH_CHECK(num_cache_blocks == 1 && !query_positions.has_value(),
                "window mode requires single-page cache and no query_positions");
    const auto& wb = *window_bounds;
    const auto& ws = *window_state;
    TORCH_CHECK(wb.is_cuda() && wb.is_contiguous() &&
                    wb.scalar_type() == at::kInt && wb.dim() == 2 &&
                    wb.size(0) == 2 && wb.size(1) == num_rows,
                "invalid window_bounds");
    TORCH_CHECK(ws.is_cuda() && ws.is_contiguous() &&
                    ws.scalar_type() == at::kFloat && ws.dim() == 3 &&
                    ws.size(0) == num_rows && ws.size(1) == num_query_heads &&
                    ws.size(2) == 260 &&
                    reinterpret_cast<uintptr_t>(ws.data_ptr()) % 16 == 0,
                "invalid window_state");
    wb_ptr = wb.data_ptr<int32_t>();
    ws_ptr = ws.data_ptr<float>();
  }

  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(props->gcnArchName).find("gfx906") == 0 &&
                  props->warpSize == 64,
              "qsa_fp16_prefill_gfx906 requires gfx906 wave64 execution");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(num_kv_heads),
                  static_cast<unsigned int>(num_rows));
  const auto* q_ptr = static_cast<const half*>(q.data_ptr());
  const auto* k_ptr = static_cast<const half*>(k_cache.data_ptr());
  const auto* v_ptr = static_cast<const half*>(v_cache.data_ptr());
  const auto* idx_ptr = indices.data_ptr<int32_t>();
  const auto* bt_ptr = block_table.data_ptr<int32_t>();
  const auto* req_ptr = token_to_req.data_ptr<int32_t>();
  auto* out_ptr = static_cast<half*>(out.data_ptr());
  const int64_t kv_block_stride = (num_cache_blocks > 1) ? k_cache.stride(0) : 0;

  if (is_window) {
    qsa_fp16_prefill_gfx906_kernel<true><<<grid, 128, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, idx_ptr, bt_ptr, req_ptr, nullptr, nullptr, wb_ptr,
        ws_ptr, out_ptr, static_cast<int>(num_rows),
        static_cast<int>(num_kv_heads), static_cast<int>(num_cache_blocks),
        static_cast<int>(block_table.size(0)), static_cast<int>(page_size),
        static_cast<int>(block_table.size(1)), static_cast<int>(topk),
        q.stride(0), q.stride(1), kv_block_stride, k_cache.stride(1),
        k_cache.stride(2), v_cache.stride(2), indices.stride(0),
        block_table.stride(0), out.stride(0), out.stride(1));
  } else {
    qsa_fp16_prefill_gfx906_kernel<false><<<grid, 128, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, idx_ptr, bt_ptr, req_ptr, qp_i32, qp_i64, nullptr,
        nullptr, out_ptr, static_cast<int>(num_rows),
        static_cast<int>(num_kv_heads), static_cast<int>(num_cache_blocks),
        static_cast<int>(block_table.size(0)), static_cast<int>(page_size),
        static_cast<int>(block_table.size(1)), static_cast<int>(topk),
        q.stride(0), q.stride(1), kv_block_stride, k_cache.stride(1),
        k_cache.stride(2), v_cache.stride(2), indices.stride(0),
        block_table.stride(0), out.stride(0), out.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
