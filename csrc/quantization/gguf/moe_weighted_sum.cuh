#pragma once

#include <cuda_fp16.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <c10/util/Exception.h>

#include "../../cuda_compat.h"
#include "ggml-common.h"
#include "vecdotq.cuh"
#include "moe_subwarp.h"
#include "moe_weighted_sum.h"

template <typename scalar_t, typename weight_t, int qk, int qi,
          typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda,
          int LANES>
static __global__ void moe_vec_q_weighted_sum(
    const void* __restrict__ vx, const void* __restrict__ vy,
    const weight_t* __restrict__ weights, scalar_t* __restrict__ dst,
    const int* __restrict__ topk_ids, const int topk, const int ncols,
    const int nrows, const int token_stride) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int token = blockIdx.z;

  if (row >= nrows) {
    return;
  }

  const int blocks_per_row = ncols / qk;
  const int row_lanes = LANES > 0 ? LANES : WARP_SIZE;
  const int blocks_per_warp = vdr * row_lanes / qi;
  scalar_t total = static_cast<scalar_t>(0.0f);

  for (int k = 0; k < topk; ++k) {
    const int flat_idx = token * topk + k;
    const int expert = topk_ids[flat_idx];
    if (expert < 0) {
      continue;
    }
    const block_q_t* x =
        ((const block_q_t*)vx) + expert * nrows * blocks_per_row;
    const block_q8_1* y =
        (const block_q8_1*)(((const int*)vy) + flat_idx * token_stride);

    float partial = 0.0f;
    for (int i = threadIdx.x / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
      const int ibx = row * blocks_per_row + i;
      const int iby = i * (qk / QK8_1);
      const int iqs = vdr * (threadIdx.x % (qi / vdr));
      partial += vec_dot_q_cuda(&x[ibx], &y[iby], iqs);
    }

#pragma unroll
    for (int mask = row_lanes / 2; mask > 0; mask >>= 1) {
      partial += VLLM_SHFL_XOR_SYNC(partial, mask);
    }

    const scalar_t value = static_cast<scalar_t>(partial);
    const float weight = static_cast<float>(weights[flat_idx]);
    const scalar_t product =
        static_cast<scalar_t>(static_cast<float>(value) * weight);
    total += product;
  }

  if (threadIdx.x == 0) {
    dst[token * nrows + row] = total;
  }
}

template <typename scalar_t, typename weight_t, int qk, int qi,
          typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
static void moe_vec_q_weighted_sum_cuda(const void* vx, const void* vy,
                                        const weight_t* weights, scalar_t* dst,
                                        const int* topk_ids, const int top_k,
                                        const int tokens, const int ncols,
                                        const int nrows, const int token_stride,
                                        cudaStream_t stream) {
  auto launch = [&]<int LANES>() {
    const int rows = LANES ? 128 / LANES : GGML_CUDA_MMV_Y;
    const dim3 grid((nrows + rows - 1) / rows, 1, tokens);
    const dim3 block(LANES ? LANES : WARP_SIZE, rows);
    moe_vec_q_weighted_sum<scalar_t, weight_t, qk, qi, block_q_t, vdr,
                           vec_dot_q_cuda, LANES><<<grid, block, 0, stream>>>(
        vx, vy, weights, dst, topk_ids, top_k, ncols, nrows, token_stride);
  };
#ifdef USE_ROCM
  const int lanes = moe_vec_subwarp_lanes<qk, qi, vdr>(ncols);
  if constexpr (qi / vdr <= 16) {
    if (lanes == 16) return launch.template operator()<16>();
  }
  if (lanes == 32) return launch.template operator()<32>();
#endif
  launch.template operator()<0>();
}

template <typename scalar_t, typename weight_t>
void ggml_moe_q8_vec_weighted_sum_dispatch(const void* W, const void* quant_X,
                                           const weight_t* weights,
                                           scalar_t* dst, const int* topk_ids,
                                           int top_k, int tokens, int64_t type,
                                           int row, int col, int token_stride,
                                           cudaStream_t stream) {
  switch (type) {
    case 2:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK4_0, QI4_0, block_q4_0,
                                  VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 3:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK4_0, QI4_1, block_q4_1,
                                  VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 6:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK5_0, QI5_0, block_q5_0,
                                  VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 7:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK5_1, QI5_1, block_q5_1,
                                  VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 8:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK8_0, QI8_0, block_q8_0,
                                  VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 10:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI2_K, block_q2_K,
                                  VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 11:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI3_K, block_q3_K,
                                  VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 12:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI4_K, block_q4_K,
                                  VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 13:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI5_K, block_q5_K,
                                  VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 14:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI6_K, block_q6_K,
                                  VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 16:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI2_XXS,
                                  block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 17:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI2_XS,
                                  block_iq2_xs, 1, vec_dot_iq2_xs_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 18:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI3_XXS,
                                  block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 19:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI1_S, block_iq1_s,
                                  1, vec_dot_iq1_s_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 20:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK4_NL, QI4_NL,
                                  block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ,
                                  vec_dot_iq4_nl_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 21:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI3_XS, block_iq3_s,
                                  1, vec_dot_iq3_s_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 22:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI2_S, block_iq2_s,
                                  1, vec_dot_iq2_s_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 23:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI4_XS,
                                  block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                                  vec_dot_iq4_xs_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 29:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK_K, QI1_M, block_iq1_m,
                                  1, vec_dot_iq1_m_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    case 42:
      moe_vec_q_weighted_sum_cuda<scalar_t, weight_t, QK2_0, QI2_0, block_q2_0,
                                  VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1>(
          W, quant_X, weights, dst, topk_ids, top_k, tokens, col, row,
          token_stride, stream);
      break;
    default:
      TORCH_CHECK(
          false,
          "Unsupported GGUF MoE weighted MMVQ quantization type: ", type);
  }
}
