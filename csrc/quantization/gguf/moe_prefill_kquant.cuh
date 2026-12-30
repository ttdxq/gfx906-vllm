// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda_fp16.h>
#include <c10/util/BFloat16.h>
#include <type_traits>

#include "moe_prefill.h"
#include "ggml-common.h"

namespace {

template <int Rows, int Tokens>
struct QuantTile {
  int4 data[8][2 * Rows];

  __device__ int4& word(int group, int row, int part) {
    // Separate 16-byte planes for the wider per-lane row loads.
    return data[group][Tokens == 64 ? part * Rows + row : 2 * row + part];
  }
};

template <int Tokens>
struct WeightTile {
  QuantTile<128, Tokens> values;
  unsigned scales[4][128];
  half2 dm[128];
};

template <int Tokens>
struct ActivationTile {
  QuantTile<Tokens, Tokens> values;
  half2 ds[8][Tokens];
};

template <int Tokens, typename Weight>
__device__ void unpack(WeightTile<Tokens>& tile, const Weight& block, int row,
                       int lane) {
  if (lane == 0) {
    tile.dm[row] = block.dm;
    unsigned packed[3];
    __builtin_memcpy(packed, block.scales, sizeof(packed));
    // Expand eight 6-bit scales followed by eight 6-bit minima.
    tile.scales[0][row] = packed[0] & 0x3f3f3f3f;
    tile.scales[1][row] =
        (packed[2] & 0x0f0f0f0f) | ((packed[0] >> 2) & 0x30303030);
    tile.scales[2][row] = packed[1] & 0x3f3f3f3f;
    tile.scales[3][row] =
        ((packed[2] >> 4) & 0x0f0f0f0f) | ((packed[1] >> 2) & 0x30303030);
  }
  unsigned high[4];
  const int half_group = lane % 2;
  if constexpr (std::is_same_v<Weight, block_q5_K>) {
    __builtin_memcpy(high, block.qh + half_group * 16, 16);
  }
#pragma unroll
  for (int pair = lane / 2; pair < 4; pair += 2) {
    unsigned low[4];
    __builtin_memcpy(low, block.qs + 32 * pair + half_group * 16, 16);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int group = 2 * pair + i;
      unsigned values[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        values[j] = (low[j] >> (4 * i)) & 0x0f0f0f0f;
        if constexpr (std::is_same_v<Weight, block_q5_K>) {
          values[j] |= ((high[j] >> group) << 4) & 0x10101010;
        }
      }
      __builtin_memcpy(&tile.values.word(group, row, half_group), values, 16);
    }
  }
}

template <int Tokens>
__device__ void unpack(WeightTile<Tokens>& tile, const block_q6_K& block,
                       int row, int lane) {
  if (lane == 0) {
    tile.dm[row] = __halves2half2(block.d, __float2half(0.0f));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __builtin_memcpy(&tile.scales[i][row], block.scales + i * 4, 4);
    }
  }
  // Each lane owns eight adjacent positions. Reuse their high bits across
  // all four groups instead of reloading the same bytes in every lane.
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    unsigned high[2];
    __builtin_memcpy(high, block.qh + part * 32 + lane * 8, 8);
#pragma unroll
    for (int group = 0; group < 4; ++group) {
      unsigned low[2], values[2];
      __builtin_memcpy(low, block.ql + part * 64 + group % 2 * 32 + lane * 8,
                       8);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const unsigned lo = (low[j] >> (group / 2 * 4)) & 0x0f0f0f0f;
        const unsigned hi = ((high[j] >> (group * 2)) << 4) & 0x30303030;
        // Subtract 32 independently from each 6-bit value without a borrow.
        values[j] = ((lo | hi) + 0x60606060) ^ 0x80808080;
      }
      auto& word = tile.values.word(part * 4 + group, row, lane / 2);
      __builtin_memcpy(reinterpret_cast<char*>(&word) + lane % 2 * 8, values,
                       8);
    }
  }
}

__device__ int dot16(int4 a, int4 b, int sum = 0) {
  sum = __dp4a(a.x, b.x, sum);
  sum = __dp4a(a.y, b.y, sum);
  sum = __dp4a(a.z, b.z, sum);
  return __dp4a(a.w, b.w, sum);
}

template <typename Weight, int Tokens>
__global__ __launch_bounds__(512, 2) void moe_kquant_prefill(
    GGUFMoePrefillArgs args) {
  constexpr bool has_min = !std::is_same_v<Weight, block_q6_K>;
  __shared__ WeightTile<Tokens> w;
  __shared__ ActivationTile<Tokens> x;
  const int route_base = blockIdx.y * Tokens;
  if (route_base >= args.num_tokens_post_padded[0]) return;
  const int expert = args.expert_ids[blockIdx.y];
  if (expert < 0) return;
  const int* ids = args.sorted_token_ids + route_base;
  const auto* weights = reinterpret_cast<const Weight*>(
      static_cast<const char*>(args.weights) +
      static_cast<size_t>(expert) * args.expert_stride);
  const auto* acts = static_cast<const block_q8_1*>(args.quant_x);
  const int blocks = args.cols / QK_K;
  const int activation_stride = args.padded_cols / QK8_1;
  const int base = blockIdx.x * 128;
  const int tid = threadIdx.x;
  // One wave covers 32x16 or 8x128 outputs. Each lane owns four tokens.
  constexpr int columns = Tokens / 16;
  constexpr int row_step = Tokens == 64 ? 32 : 8;
  constexpr int token_step = 64 / row_step;
  const int token = Tokens == 64 ? tid / 64 * 8 + tid % 64 / 32 : tid % 64 / 8;
  const int row = Tokens == 64 ? tid % 32 : tid / 64 * 16 + tid % 8;
  // A wave can cover eight padded routes at an expert boundary. Keep all
  // lanes in the cooperative loads and barriers, but skip unused dot products.
  int pairs = 4;
  if constexpr (Tokens == 64) {
    bool active = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      active |= ids[token + j * token_step] < args.tokens * args.top_k;
    }
    pairs = active ? 4 : 0;
  }
  float sums[4][columns] = {};
  for (int block = 0; block < blocks; ++block) {
    if (tid < Tokens * 8) {
      const int index = min(ids[tid / 8] / args.top_k, args.tokens - 1);
      const auto& a = acts[index * activation_stride + block * 8 + tid % 8];
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        __builtin_memcpy(&x.values.word(tid % 8, tid / 8, part),
                         a.qs + part * 16, 16);
      }
      x.ds[tid % 8][tid / 8] = a.ds;
    }
    unpack(w, weights[(base + tid / 4) * blocks + block], tid / 4, tid % 4);
    __syncthreads();

    // Integer scale operands fit in 8 bits and each dot is bounded by
    // 32 * 32 * 128, so signed 24-bit multiplies retain the full product.
    // Match the existing MMQ order: two groups share a final block scale.
#pragma unroll 1
    for (int pair = 0; pair < pairs; ++pair) {
      float dots[4][columns] = {}, mins[4][columns] = {};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int group = pair * 2 + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int index = token + j * token_step;
          const int4 a0 = x.values.word(group, index, 0);
          const int4 a1 = x.values.word(group, index, 1);
          const float2 ds = __half22float2(x.ds[group][index]);
#pragma unroll
          for (int l = 0; l < columns; ++l) {
            const int r = row + row_step * l;
            const int4 b0 = w.values.word(group, r, 0);
            const int4 b1 = w.values.word(group, r, 1);
            const int lo = dot16(a0, b0);
            if constexpr (has_min) {
              const int shift = (group % 4) * 8;
              const int scale = (w.scales[group / 4][r] >> shift) & 255;
              const int bias = (w.scales[group / 4 + 2][r] >> shift) & 255;
              dots[j][l] += ds.x * __mul24(scale, dot16(a1, b1, lo));
              mins[j][l] += ds.y * bias;
            } else {
              const unsigned sc = w.scales[pair][r] >> (i * 16);
              const int hi = dot16(a1, b1);
              dots[j][l] += ds.x * (__mul24(static_cast<int8_t>(sc), lo) +
                                    __mul24(static_cast<int8_t>(sc >> 8), hi));
            }
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int l = 0; l < columns; ++l) {
          const float2 dm = __half22float2(w.dm[row + row_step * l]);
          if constexpr (has_min) {
            sums[j][l] += dm.x * dots[j][l] - dm.y * mins[j][l];
          } else {
            sums[j][l] += dm.x * dots[j][l];
          }
        }
      }
    }
    __syncthreads();
  }
  auto* out = static_cast<half*>(args.output);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int id = ids[token + j * token_step];
    if (id >= args.tokens * args.top_k) continue;
#pragma unroll
    for (int l = 0; l < columns; ++l) {
      out[id * args.rows + base + row + l * row_step] =
          __float2half(sums[j][l]);
    }
  }
}

template <typename Weight>
void launch_kquant_prefill(const GGUFMoePrefillArgs& args, int tokens,
                           cudaStream_t stream) {
  const dim3 grid(args.rows / 128, (args.padded_tokens + tokens - 1) / tokens);
  if (tokens == 64) {
    moe_kquant_prefill<Weight, 64><<<grid, 512, 0, stream>>>(args);
  } else {
    moe_kquant_prefill<Weight, 32><<<grid, 512, 0, stream>>>(args);
  }
}
}  // namespace
