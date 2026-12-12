#pragma once

enum class MoeVecSchedule { Linear, Striped, StripedFull };

#ifdef USE_ROCM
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
