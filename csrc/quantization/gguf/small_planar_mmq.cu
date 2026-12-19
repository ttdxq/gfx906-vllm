// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_fp16.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

#include "small_planar_mmq.h"
#include "ggml-common.h"
#include "vecdotq.cuh"
#include "mmq.cuh"

namespace {

// Small batches would leave most of the 64-token tile doing padded work.
// Keep the same K traversal and dot products as the wide MMQ kernels.
constexpr int kTokens = 8;
constexpr int kRows = 32;
constexpr int kWarps = 4;

template <int Type>
__global__ __launch_bounds__(WARP_SIZE_GGUF* kWarps, 2) void small_planar_mmq(
    const void* weights, const void* activations, c10::Half* output, int tokens,
    int rows, int cols) {
  if constexpr (Type == 12) {
    mul_mat_q_planar<c10::Half, QK_K, QR4_K, QI4_K, true, kTokens, kRows,
                     kWarps, allocate_tiles_q4_K_split<kRows>,
                     load_tiles_q4_K_split_planar<kRows, kWarps, false>,
                     VDR_Q4_K_Q8_1_MMQ, vec_dot_q4_K_q8_1_mul_mat_split, false>(
        weights, activations, output, cols, rows, tokens, cols, rows);
  } else if constexpr (Type == 13) {
    mul_mat_q_planar<c10::Half, QK_K, QR5_K, QI5_K, true, kTokens, kRows,
                     kWarps, allocate_tiles_q5_K<kRows>,
                     load_tiles_q5_K_planar<kRows, kWarps, false>,
                     VDR_Q5_K_Q8_1_MMQ, vec_dot_q5_K_q8_1_mul_mat, false>(
        weights, activations, output, cols, rows, tokens, cols, rows);
  } else {
    mul_mat_q_planar<c10::Half, QK_K, QR6_K, QI6_K, false, kTokens, kRows,
                     kWarps, allocate_tiles_q6_K<kRows>,
                     load_tiles_q6_K_planar<kRows, kWarps, false>,
                     VDR_Q6_K_Q8_1_MMQ, vec_dot_q6_K_q8_1_mul_mat, false>(
        weights, activations, output, cols, rows, tokens, cols, rows);
  }
}

}  // namespace

void ggml_small_planar_mmq(const void* weights, const void* activations,
                           void* output, int type, int tokens, int rows,
                           int cols, cudaStream_t stream) {
  const dim3 grid(rows / kRows, (tokens + kTokens - 1) / kTokens);
  const dim3 block(WARP_SIZE_GGUF, kWarps);
  auto launch = [&]<int Type>() {
    small_planar_mmq<Type><<<grid, block, 0, stream>>>(
        weights, activations, static_cast<c10::Half*>(output), tokens, rows,
        cols);
  };
  switch (type) {
    case 12:
      launch.template operator()<12>();
      break;
    case 13:
      launch.template operator()<13>();
      break;
    case 14:
      launch.template operator()<14>();
      break;
  }
}
