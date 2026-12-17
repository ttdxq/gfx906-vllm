// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda_fp16.h>
#include <c10/util/BFloat16.h>
#include <type_traits>

#include "moe_prefill.h"
#include "ggml-common.h"

namespace {

struct QuantGroup {
  int4 words[2];
};

struct WeightTile {
  QuantGroup values[8][128];
  unsigned scales[4][128];
  half2 dm[128];
};

struct ActivationTile {
  QuantGroup values[8][32];
  half2 ds[8][32];
};

template <typename Weight>
__device__ void unpack(WeightTile& tile, const Weight& block, int row,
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
      __builtin_memcpy(&tile.values[group][row].words[half_group], values, 16);
    }
  }
}

__device__ void unpack(WeightTile& tile, const block_q6_K& block, int row,
                       int lane) {
  if (lane == 0) {
    tile.dm[row] = __halves2half2(block.d, __float2half(0.0f));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __builtin_memcpy(&tile.scales[i][row], block.scales + i * 4, 4);
    }
  }
#pragma unroll
  for (int part = 0; part < 2; ++part) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      unsigned low[4], high[4], values[4];
      __builtin_memcpy(low, block.ql + part * 64 + lane % 2 * 32 + i * 16, 16);
      __builtin_memcpy(high, block.qh + part * 32 + i * 16, 16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned lo = (low[j] >> (lane / 2 * 4)) & 0x0f0f0f0f;
        const unsigned hi = ((high[j] >> (lane * 2)) << 4) & 0x30303030;
        // Subtract 32 independently from each 6-bit value without a borrow.
        values[j] = ((lo | hi) + 0x60606060) ^ 0x80808080;
      }
      __builtin_memcpy(&tile.values[part * 4 + lane][row].words[i], values, 16);
    }
  }
}

__device__ int dot16(int4 a, int4 b, int sum = 0) {
  sum = __dp4a(a.x, b.x, sum);
  sum = __dp4a(a.y, b.y, sum);
  sum = __dp4a(a.z, b.z, sum);
  return __dp4a(a.w, b.w, sum);
}

template <typename Weight>
__global__ __launch_bounds__(512, 2) void moe_kquant_prefill(
    GGUFMoePrefillArgs args) {
  constexpr bool has_min = !std::is_same_v<Weight, block_q6_K>;
  __shared__ WeightTile w;
  __shared__ ActivationTile x;
  const int route_base = blockIdx.y * 32;
  if (route_base >= args.num_tokens_post_padded[0]) return;
  const int expert = args.expert_ids[blockIdx.y];
  if (expert < 0) return;
  const int* ids = args.sorted_token_ids + route_base;
  const auto* weights = reinterpret_cast<const Weight*>(
      static_cast<const char*>(args.weights) +
      static_cast<size_t>(expert) * args.expert_stride);
  const auto* acts = static_cast<const block_q8_1*>(args.quant_x);
  const int blocks = args.cols / QK_K;
  const int base = blockIdx.x * 128;
  const int tid = threadIdx.x;
  // Each wave handles 32 tokens and 16 rows, four tokens by two rows per lane.
  const int token = tid % 64 / 8;
  const int row = tid / 64 * 16 + tid % 8;
  float sums[4][2] = {};
  for (int block = 0; block < blocks; ++block) {
    if (tid < 256) {
      const int index = min(ids[tid / 8] / args.top_k, args.tokens - 1);
      const auto& a = acts[(index * blocks + block) * 8 + tid % 8];
      __builtin_memcpy(&x.values[tid % 8][tid / 8], a.qs, 32);
      x.ds[tid % 8][tid / 8] = a.ds;
    }
    unpack(w, weights[(base + tid / 4) * blocks + block], tid / 4, tid % 4);
    __syncthreads();

    // Match the existing MMQ order: two groups share a final block scale.
#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
      float dots[4][2] = {}, mins[4][2] = {};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int group = pair * 2 + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int index = token + j * 8;
          const auto& a = x.values[group][index].words;
          const float2 ds = __half22float2(x.ds[group][index]);
#pragma unroll
          for (int l = 0; l < 2; ++l) {
            const int r = row + 8 * l;
            const auto& b = w.values[group][r].words;
            const int lo = dot16(a[0], b[0]);
            if constexpr (has_min) {
              const int shift = (group % 4) * 8;
              const int scale = (w.scales[group / 4][r] >> shift) & 255;
              const int bias = (w.scales[group / 4 + 2][r] >> shift) & 255;
              dots[j][l] += ds.x * (scale * dot16(a[1], b[1], lo));
              mins[j][l] += ds.y * bias;
            } else {
              const unsigned sc = w.scales[pair][r] >> (i * 16);
              const int hi = dot16(a[1], b[1]);
              dots[j][l] += ds.x * (static_cast<int8_t>(sc) * lo +
                                    static_cast<int8_t>(sc >> 8) * hi);
            }
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
          const float2 dm = __half22float2(w.dm[row + 8 * l]);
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
    const int id = ids[token + j * 8];
    if (id >= args.tokens * args.top_k) continue;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      out[id * args.rows + base + row + l * 8] = __float2half(sums[j][l]);
    }
  }
}

template <typename Weight>
void launch_kquant_prefill(const GGUFMoePrefillArgs& args,
                           cudaStream_t stream) {
  const dim3 grid(args.rows / 128, (args.padded_tokens + 31) / 32);
  moe_kquant_prefill<Weight><<<grid, 512, 0, stream>>>(args);
}
}  // namespace
