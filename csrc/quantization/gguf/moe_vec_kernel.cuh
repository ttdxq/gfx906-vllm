#pragma once

enum class MoeVecSchedule { Linear, Striped, StripedFull };

#ifdef USE_ROCM
  #include "wave_reduce.cuh"

// Reuse the same activation words for two adjacent rows. Each row still
// accumulates two full wave iterations in the original block order.
template <typename Weight, int qi, int vdr, vec_dot_q_cuda_t dot>
static __global__ void moe_vec_q_two_rows(const Weight* __restrict__ weights,
                                          const int* __restrict__ quantized,
                                          c10::Half* __restrict__ output,
                                          const int* __restrict__ expert_ids,
                                          int quant_stride) {
  constexpr int rows = 1024;
  constexpr int top_k = 8;
  constexpr int lanes_per_block = qi / vdr;
  constexpr int blocks_per_wave = 64 / lanes_per_block;
  constexpr int blocks_per_row = 2 * blocks_per_wave;
  constexpr int q8_per_block = QK_K / QK8_1;
  const int tile = blockIdx.z * gridDim.x + blockIdx.x;
  const int row = (tile * blockDim.y + threadIdx.y) * 2;
  const int route = blockIdx.y;
  const int expert = expert_ids[route];
  float sums[2] = {};
  if (expert >= 0) {
    const int first = threadIdx.x / lanes_per_block;
    const int iqs = vdr * (threadIdx.x % lanes_per_block);
    const auto* x = reinterpret_cast<const block_q8_1*>(
                        quantized + (route / top_k) * quant_stride) +
                    first * q8_per_block;
  #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto* w =
          weights + (expert * rows + row + i) * blocks_per_row + first;
      sums[i] += dot(w, x, iqs);
      sums[i] +=
          dot(w + blocks_per_wave, x + blocks_per_wave * q8_per_block, iqs);
    }
  #pragma unroll
    for (int mask = 32; mask > 0; mask >>= 1) {
  #pragma unroll
      for (int i = 0; i < 2; ++i) {
        sums[i] += gguf_reduce_partner(sums[i], mask);
      }
    }
  }
  if (threadIdx.x == 0) {
    output[route * rows + row] = sums[0];
    output[route * rows + row + 1] = sums[1];
  }
}

template <bool Indirect>
bool try_moe_vec_striped(const void* weights, const void* quantized,
                         c10::Half* output, const int* expert_ids, int top_k,
                         int tokens, int cols, int rows, int quant_stride,
                         cudaStream_t stream, int64_t type);
#endif

// copied and adapted from
// https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/mmvq.cu
template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, MoeVecSchedule SCHEDULE, int LANES,
          bool INDIRECT>
static __global__ void moe_vec_q(const void* __restrict__ vx,
                                 const void* __restrict__ vy,
                                 scalar_t* __restrict__ dst,
                                 const int* topk_ids, const int topk,
                                 const int ncols, const int nrows,
                                 const int token_stride,
                                 const int64_t* expert_ptrs = nullptr) {
  // Visit the same output stripe across routes before advancing to the
  // next stripe, so repeated experts can reuse recently loaded weights.
  constexpr bool striped = SCHEDULE != MoeVecSchedule::Linear;
  const auto route = striped ? blockIdx.y : blockIdx.z;
  const auto tile = striped ? blockIdx.z * gridDim.x + blockIdx.x : blockIdx.x;
  const auto row = tile * blockDim.y + threadIdx.y;
  const auto token = route / topk;
  const auto expert = topk_ids[route];

  if (row >= nrows) {
    return;
  }
  if (expert < 0) {
    if (threadIdx.x == 0) {
      dst[route * nrows + row] = 0;
    }
    return;
  }

  const int blocks_per_row = ncols / qk;
  const int row_lanes = LANES > 0 ? LANES : WARP_SIZE;
  const int blocks_per_warp = vdr * row_lanes / qi;

  // partial sum for each thread
  float tmp = 0.0f;

  const block_q_t* x;
  if constexpr (INDIRECT) {
    x = reinterpret_cast<const block_q_t*>(expert_ptrs[expert]);
  } else {
    x = ((const block_q_t*)vx) + expert * nrows * blocks_per_row;
  }
  const block_q8_1* y =
      (const block_q8_1*)(((const int*)vy) + token * token_stride);

  const int first = threadIdx.x / (qi / vdr);
  const int iqs = vdr * (threadIdx.x % (qi / vdr));
  const auto dot = [&](int i) {
    return vec_dot_q_cuda(&x[row * blocks_per_row + i], &y[i * (qk / QK8_1)],
                          iqs);
  };
  if constexpr (striped) {
    // The first wave iteration is full. Only the second can have a tail.
    tmp += dot(first);
    const int second = first + blocks_per_warp;
    if (SCHEDULE == MoeVecSchedule::StripedFull || second < blocks_per_row) {
      tmp += dot(second);
    }
  } else {
    for (int i = first; i < blocks_per_row; i += blocks_per_warp) {
      tmp += dot(i);
    }
  }

  // sum up partial sums and write back result
#pragma unroll
  for (int mask = row_lanes / 2; mask > 0; mask >>= 1) {
    tmp += VLLM_SHFL_XOR_SYNC(tmp, mask);
  }

  if (threadIdx.x == 0) {
    dst[route * nrows + row] = tmp;
  }
}
