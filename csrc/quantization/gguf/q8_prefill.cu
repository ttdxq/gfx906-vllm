// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_fp16.h>
#include <c10/util/BFloat16.h>

#include "q8_prefill.h"
#include "ggml-common.h"

namespace {

// Four consecutive blocks cover K=128. Separate planes keep LDS reads
// vectorized even though the packed GGUF records have 34/36-byte strides.
constexpr int kBlocks = 4;
constexpr int kRows = 128;
constexpr int kTokens = 64;

struct Q8Block {
  int4 lo, hi;
  float scale;
};

template <int Rows>
struct Q8Tile {
  int4 lo[kBlocks][Rows], hi[kBlocks][Rows];
  float scales[kBlocks][Rows];

  __device__ void store(int k, int row, const int8_t* qs, half scale) {
    int4 low, high;
    __builtin_memcpy(&low, qs, 16);
    __builtin_memcpy(&high, qs + 16, 16);
    lo[k][row] = low;
    hi[k][row] = high;
    scales[k][row] = __half2float(scale);
  }

  __device__ Q8Block load(int k, int row) const {
    return {lo[k][row], hi[k][row], scales[k][row]};
  }
};

__device__ int dot16(int4 a, int4 b, int sum) {
  sum = __dp4a(a.x, b.x, sum);
  sum = __dp4a(a.y, b.y, sum);
  sum = __dp4a(a.z, b.z, sum);
  return __dp4a(a.w, b.w, sum);
}

__global__ __launch_bounds__(512, 2) void q8_prefill_kernel(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ activations, half* __restrict__ output,
    int tokens, int rows, int blocks) {
  __shared__ Q8Tile<kRows> w;
  __shared__ Q8Tile<kTokens> x;
  // Reuse the same weight tile across eight adjacent token tiles for
  // wide projections. Keep partial groups in the original grid order.
  const int group = rows >= 4096 && gridDim.y % 8 == 0 ? 8 : 1;
  const int tile = blockIdx.x + blockIdx.y % group * gridDim.x;
  const int row_base = tile / group * kRows;
  const int token_base = (blockIdx.y / group * group + tile % group) * kTokens;
  const int index = threadIdx.x / kBlocks;
  const int offset = threadIdx.x % kBlocks;
  // Each wave64 computes 8 tokens by 128 rows. Each lane accumulates
  // a 4x4 outer product with one scale pair per 32-element dot.
  const int row = threadIdx.x % 32;
  const int token = threadIdx.x / 64 * 8 + threadIdx.x % 64 / 32;
  float sums[4][4] = {};

  for (int start = 0; start < blocks; start += kBlocks) {
    const auto& weight = weights[(row_base + index) * blocks + start + offset];
    w.store(offset, index, weight.qs, weight.d);
    if (index < kTokens) {
      const int act_row = min(token_base + index, tokens - 1);
      const auto& act = activations[act_row * blocks + start + offset];
      x.store(offset, index, act.qs, act.ds.x);
    }
    __syncthreads();

    // Keep only one group of 32 elements live to limit VGPR use.
#pragma unroll 1
    for (int k = 0; k < kBlocks; ++k) {
      Q8Block a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = x.load(k, token + 2 * i);
        b[i] = w.load(k, row + 32 * i);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int sum = dot16(a[i].lo, b[j].lo, 0);
          sum = dot16(a[i].hi, b[j].hi, sum);
          sums[i][j] += a[i].scale * b[j].scale * sum;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int out_token = token_base + token + 2 * i;
    if (out_token >= tokens) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      output[out_token * rows + row_base + row + 32 * j] =
          __float2half(sums[i][j]);
    }
  }
}
}  // namespace

void ggml_q8_prefill(const void* weights, const void* activations, void* output,
                     int tokens, int rows, int cols, cudaStream_t stream) {
  const dim3 grid(rows / kRows, (tokens + kTokens - 1) / kTokens);
  q8_prefill_kernel<<<grid, 512, 0, stream>>>(
      static_cast<const block_q8_0*>(weights),
      static_cast<const block_q8_1*>(activations), static_cast<half*>(output),
      tokens, rows, cols / QK8_0);
}
