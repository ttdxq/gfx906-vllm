#pragma once

#include <cstdint>

/* Adapted from ./csrc/quantization/gguf/mmq.cuh
   based on ./vllm/model_executor/layers/fused_moe/fused_moe.py */
template <typename scalar_t, int qk, int qr, int qi, bool need_sum,
          typename block_q_t, int mmq_x, int mmq_y, int nwarps,
          allocate_tiles_cuda_t allocate_tiles, load_tiles_cuda_t load_tiles,
          int vdr, vec_dot_q_mul_mat_cuda_t vec_dot, int storage_qk = qk,
          bool load_q8_with_scales = false, bool cache_q8_route_columns = false>
static __device__ __forceinline__ void moe_q(
    const void* __restrict__ vx, const void* __restrict__ vy,
    scalar_t* __restrict__ dst, const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_tokens_post_padded, const int exp_stride,
    const int ncols_x, const int nrows_x, const int ncols_y, const int nrows_y,
    const int nrows_dst, const int top_k) {
  const int blocks_per_row_x = ncols_x / storage_qk;
  const int blocks_per_col_y = nrows_y / QK8_1;
  const int blocks_per_warp = WARP_SIZE_GGUF / qi * (qk / storage_qk);

  const int ncols_dst = ncols_y * top_k;

  const auto row_dst_0 = blockIdx.x * mmq_y;
  const int& row_x_0 = row_dst_0;

  const auto col_dst_0 = blockIdx.y * mmq_x;

  if (col_dst_0 >= num_tokens_post_padded[0]) return;
  const int exp_idx = expert_ids[blockIdx.y];
  if (exp_idx < 0) return;

  int token_offs[mmq_x / nwarps];
  int input_columns[mmq_x / nwarps];
  for (int i = 0; i < mmq_x; i += nwarps) {
    const int offset = sorted_token_ids[col_dst_0 + threadIdx.y + i];
    if constexpr (cache_q8_route_columns) {
      input_columns[i / nwarps] = offset / top_k;
    } else {
      token_offs[i / nwarps] = offset;
    }
    if constexpr (load_q8_with_scales && !cache_q8_route_columns) {
      input_columns[i / nwarps] = offset / top_k;
    }
  }

  const block_q_t* x = (const block_q_t*)((char*)vx + exp_idx * exp_stride);
  const block_q8_1* y = (const block_q8_1*)(vy);

  int* tile_x_ql = nullptr;
  half2* tile_x_dm = nullptr;
  int* tile_x_qh = nullptr;
  int* tile_x_sc = nullptr;

  allocate_tiles(&tile_x_ql, &tile_x_dm, &tile_x_qh, &tile_x_sc);

  __shared__ int tile_y_qs[mmq_x * WARP_SIZE_GGUF];
  __shared__ half2 tile_y_ds[mmq_x * WARP_SIZE_GGUF / QI8_1];

  float sum[mmq_y / WARP_SIZE_GGUF][mmq_x / nwarps] = {{0.0f}};

  for (int ib0 = 0; ib0 < blocks_per_row_x; ib0 += blocks_per_warp) {
    load_tiles(x + row_x_0 * blocks_per_row_x + ib0, tile_x_ql, tile_x_dm,
               tile_x_qh, tile_x_sc, threadIdx.y, nrows_x - row_x_0 - 1,
               threadIdx.x, blocks_per_row_x, blocks_per_row_x - ib0);

    const int n_per_r = ((storage_qk * blocks_per_warp) / qr);
#pragma unroll
    for (int ir = 0; ir < qr && ib0 * storage_qk + ir * n_per_r < ncols_x;
         ++ir) {
      const auto kqs = ir * WARP_SIZE_GGUF + threadIdx.x;
      const int kbxd = kqs / QI8_1;

      constexpr int q8_load_unroll =
          cache_q8_route_columns ? 1 : mmq_x / nwarps;
#pragma unroll q8_load_unroll
      for (int i = 0; i < mmq_x; i += nwarps) {
        const int col_y_eff = load_q8_with_scales ? input_columns[i / nwarps]
                                                  : token_offs[i / nwarps] / top_k;
        const int block_x = ib0 * (storage_qk / QK8_1) + kbxd;
        if (col_y_eff < ncols_y && block_x < blocks_per_col_y) {
          const block_q8_1* by0 = &y[col_y_eff * blocks_per_col_y + block_x];
          const int index_y =
              (threadIdx.y + i) * WARP_SIZE_GGUF + kqs % WARP_SIZE_GGUF;
          tile_y_qs[index_y] =
              get_int_from_int8_aligned(by0->qs, threadIdx.x % QI8_1);
          if constexpr (load_q8_with_scales) {
            // The lane owning the first word also loads the block's scale.
            // Reuse the address above instead of decoding the route again.
            if (threadIdx.x % QI8_1 == 0) {
              const int index_ds =
                  (threadIdx.y + i) * (WARP_SIZE_GGUF / QI8_1) +
                  threadIdx.x / QI8_1;
              const half2 ds = by0->ds;
              if constexpr (need_sum) {
                tile_y_ds[index_ds] = ds;
              } else {
                reinterpret_cast<float*>(tile_y_ds)[index_ds] = __low2float(ds);
              }
            }
          }
        }
      }

      if constexpr (!load_q8_with_scales && mmq_x > 8) {
        // Wider token tiles need scales for every group of nwarps tokens.
        const auto kby = threadIdx.x % (WARP_SIZE_GGUF / QI8_1);
        const int block_x =
            ib0 * (storage_qk / QK8_1) + ir * (WARP_SIZE_GGUF / QI8_1) + kby;
        for (int ids0 = 0; ids0 < mmq_x; ids0 += nwarps * QI8_1) {
          const int ids = ids0 + threadIdx.y * QI8_1 +
                          threadIdx.x / (WARP_SIZE_GGUF / QI8_1);
          if (ids >= mmq_x) {
            continue;
          }
          const int col_y_eff = sorted_token_ids[col_dst_0 + ids] / top_k;
          if (col_y_eff >= ncols_y || block_x >= blocks_per_col_y) {
            continue;
          }
          const half2* dsi_src = &y[col_y_eff * blocks_per_col_y + block_x].ds;
          half2* dsi_dst = &tile_y_ds[ids * (WARP_SIZE_GGUF / QI8_1) + kby];
          if (need_sum) {
            *dsi_dst = *dsi_src;
          } else {
            float* dfi_dst = (float*)dsi_dst;
            *dfi_dst = __low2float(*dsi_src);
          }
        }
      } else if (!load_q8_with_scales && threadIdx.x < n_per_r / QK8_1) {
        const auto kby = threadIdx.x % (WARP_SIZE_GGUF / QI8_1);
        const int col_y_eff = token_offs[0] / top_k;
        const int block_x =
            ib0 * (storage_qk / QK8_1) + ir * (WARP_SIZE_GGUF / QI8_1) + kby;
        if (col_y_eff < ncols_y && block_x < blocks_per_col_y) {
          const half2* dsi_src = &y[col_y_eff * blocks_per_col_y + block_x].ds;
          half2* dsi_dst =
              &tile_y_ds[threadIdx.y * (WARP_SIZE_GGUF / QI8_1) + kby];
          if (need_sum) {
            *dsi_dst = *dsi_src;
          } else {
            float* dfi_dst = (float*)dsi_dst;
            *dfi_dst = __low2float(*dsi_src);
          }
        }
      }
      __syncthreads();

      // #pragma unroll // unrolling this loop causes too much register pressure
      for (int k = ir * WARP_SIZE_GGUF / qr; k < (ir + 1) * WARP_SIZE_GGUF / qr;
           k += vdr) {
        // Limit dot-temporary lifetimes for one-row-per-thread tiles.
        // Multiple rows need full unrolling to keep sums in registers.
        constexpr int token_unroll =
            mmq_y > WARP_SIZE_GGUF ? mmq_x / nwarps : 1;
#pragma unroll token_unroll
        for (int j = 0; j < mmq_x; j += nwarps) {
#pragma unroll
          for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
            sum[i / WARP_SIZE_GGUF][j / nwarps] +=
                vec_dot(tile_x_ql, tile_x_dm, tile_x_qh, tile_x_sc, tile_y_qs,
                        tile_y_ds, threadIdx.x + i, threadIdx.y + j, k);
          }
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int j = 0; j < mmq_x; j += nwarps) {
    const int col_dst = cache_q8_route_columns
                            ? sorted_token_ids[col_dst_0 + threadIdx.y + j]
                            : token_offs[j / nwarps];
    if (col_dst >= ncols_dst) {
      return;
    }

#pragma unroll
    for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
      const auto row_dst = row_dst_0 + threadIdx.x + i;
      if (row_dst >= nrows_dst) {
        continue;
      }
      dst[col_dst * nrows_dst + row_dst] = sum[i / WARP_SIZE_GGUF][j / nwarps];
    }
  }
}

// IQ4_NL rows may end after any 32-weight block (e.g. K=320 with TP2).
// Expand eight raw blocks per tile without rounding the stored row stride.
template <int mmq_y, int nwarps, bool need_check>
static __device__ __forceinline__ void load_tiles_moe_iq4_nl(
    const void* __restrict__ vx, int* __restrict__ x_ql,
    half2* __restrict__ x_dm, int* __restrict__ x_qh, int* __restrict__ x_sc,
    const int& i_offset, const int& i_max, const int& k,
    const int& blocks_per_row, const int& blocks_left) {
  const block_iq4_nl* bx0 = (const block_iq4_nl*)vx;
  const int sub = k >> 2, m = k & 3;
  float* x_scf = (float*)x_sc;
#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
    const int i = need_check ? min(i0 + i_offset, i_max) : i0 + i_offset;
    const block_iq4_nl* bxi = bx0 + i * blocks_per_row;
    int lo = 0, hi = 0;
    if (sub < blocks_left) {
      const uint32_t pw = get_int_from_uint8(bxi[sub].qs, m);
      lo = iq4xs_lookup_word(pw & 0x0F0F0F0F);
      hi = iq4xs_lookup_word((pw >> 4) & 0x0F0F0F0F);
    }
    x_ql[i * (2 * WARP_SIZE_GGUF + 1) + 8 * sub + m] = lo;
    x_ql[i * (2 * WARP_SIZE_GGUF + 1) + 8 * sub + m + 4] = hi;
    if (k < 8) {
      x_scf[i * 8 + k] = k < blocks_left ? __half2float(bxi[k].d) : 0.0f;
    }
  }
}
