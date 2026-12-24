// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the LLMM1 skinny GEMM; kernels in skinny_gemms.cuh.
#include "skinny_gemms.cuh"
#include "ops.h"

namespace {

struct HCMixShape {
  int hidden;
  int branches;
  int rank;
  int rows;
  float inv_branches;
};

// Keep constant strides for the original padded, four-branch projection.
constexpr HCMixShape kPadded320{2560, 4, 320, 336, 0.25f};

__device__ __forceinline__ float hc_sum8(const float* a) {
  return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

__device__ __forceinline__ float hc_half_dot8(const half2* w, const half2* x) {
  // Match LLMM1's half2 multiply/FMA chain before the wave reduction.
  half2 product = __hmul2(w[0], x[0]);
#pragma unroll
  for (int i = 1; i < 4; ++i) product = __hfma2(w[i], x[i], product);
  const float2 value = __half22float2(product);
  return value.x + value.y;
}

__device__ __forceinline__ float hc_sigmoid(float x) {
  return 1.f / (1.f + exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ half hc_activate(float sum, int row, HCMixShape s) {
  const half projected = __float2half_rn(sum);
  if (row >= s.rank) return projected;
  // Round to the linear layer's output dtype before SiLU.
  const float value = __half2float(projected) * s.inv_branches;
  if (s.hidden * s.branches <= 8192)
    return __float2half_rn(value * hc_sigmoid(value));
  return __float2half_rn(value / (1.f + __expf(-value)));
}

// Short single-row projections use LLMM1, including its 16-wave reduction.
__global__ void qwen4exp_hc_down_single_kernel(const half* x,
                                               const half* weight, half* out,
                                               HCMixShape s) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int width = s.hidden * s.branches;
  float sum = 0.f;
  if (tid * 8 < width) {
    const auto* w = reinterpret_cast<const half2*>(weight + row * width);
    sum =
        hc_half_dot8(w + tid * 4, reinterpret_cast<const half2*>(x) + tid * 4);
  }
  for (int mask = 32; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 64);
  __shared__ float partial[16];
  if ((tid & 63) == 0) partial[tid >> 6] = sum;
  __syncthreads();
  if (tid < 16) {
    sum = tid < blockDim.x / 64 ? partial[tid] : 0.f;
    for (int mask = 8; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 16);
    if (tid == 0) out[row] = hc_activate(sum, row, s);
  }
}

template <int Tokens, bool ShortK>
__global__ __launch_bounds__(256) void qwen4exp_hc_down_vec_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ out, HCMixShape s) {
  const int row = blockIdx.x;
  const int vectors = s.hidden * s.branches / 8;
  const auto* xv = reinterpret_cast<const float4*>(x);
  const auto* wv = reinterpret_cast<const float4*>(weight) + row * vectors;
  float acc[Tokens][ShortK ? 4 : 8] = {};
  // Short K follows the small-M GEMV tree. Long K accumulates each vector
  // component separately to preserve the native HC reduction order.
#pragma unroll
  for (int tile = 0; tile < (ShortK ? 4 : 8); ++tile) {
    const int i = threadIdx.x + tile * 256;
    if (i >= vectors) {
      if constexpr (ShortK) continue;
      break;
    }
    const float4 b = wv[i];
    const auto* bh = reinterpret_cast<const half*>(&b);
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      const float4 a = xv[token * vectors + i];
      const auto* ah = reinterpret_cast<const half*>(&a);
      float products[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        products[j] = __fmul_rn(__half2float(ah[j]), __half2float(bh[j]));
        if constexpr (!ShortK) acc[token][j] += products[j];
      }
      if constexpr (ShortK) acc[token][tile] = hc_sum8(products);
    }
  }
  __shared__ float partial[Tokens][4];
#pragma unroll
  for (int token = 0; token < Tokens; ++token) {
    const auto& a = acc[token];
    float sum = ShortK ? (a[0] + a[1]) + (a[2] + a[3]) : hc_sum8(a);
    for (int mask = 32; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 64);
    if ((threadIdx.x & 63) == 0) partial[token][threadIdx.x >> 6] = sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      const auto& p = partial[token];
      const float sum = ShortK ? (p[0] + p[2]) + (p[1] + p[3])
                               : (p[0] + p[1]) + (p[2] + p[3]);
      out[token * s.rows + row] = hc_activate(sum, row, s);
    }
  }
}

template <bool Combine, int Items>
__global__ __launch_bounds__(256) void qwen4exp_hc_norm_kernel(
    const half* residual, const half* block, int64_t block_stride,
    const half* injection, int64_t injection_stride, const half* norm,
    half* materialized, half* normalized, float eps, bool shared_norm,
    HCMixShape s) {
  constexpr bool Packed = Items == 8;
  const int hidden = Items == 10 ? 10 * 256 : s.hidden;
  const int branch = blockIdx.x;
  const int token = blockIdx.y;
  const int base = (token * s.branches + branch) * hidden;
  const int tid = threadIdx.x;
  float scale = 0.f;
  if constexpr (Combine) {
    block += token * block_stride;
    const float logit =
        __half2float(injection[token * injection_stride + branch]) *
        s.inv_branches;
    scale = Packed ? 2.f * hc_sigmoid(logit) : 2.f / (1.f + __expf(-logit));
  }
  float values[Items];
  float sum = 0.f;
  if constexpr (Packed) {
    const int col = tid * 8;
    if (col < hidden) {
      float4 packed = *reinterpret_cast<const float4*>(residual + base + col);
      auto* v = reinterpret_cast<half*>(&packed);
      if constexpr (Combine) {
        const float4 b = *reinterpret_cast<const float4*>(block + col);
        const auto* x = reinterpret_cast<const half*>(&b);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          v[i] = __float2half_rn(
              fmaf(__half2float(x[i]), scale, __half2float(v[i])));
        *reinterpret_cast<float4*>(materialized + base + col) = packed;
      }
      float squares[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        values[i] = __half2float(v[i]);
        squares[i] = __fmul_rn(values[i], values[i]);
      }
      sum = hc_sum8(squares);
    }
  } else {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int col = tid + i * 256;
      if constexpr (Items != 10) {
        if (col >= hidden) break;
      }
      half value = residual[base + col];
      if constexpr (Combine) {
        value = __float2half_rn(__half2float(value) +
                                __half2float(block[col]) * scale);
        materialized[base + col] = value;
      }
      values[i] = __half2float(value);
      sum += __fmul_rn(values[i], values[i]);
    }
  }
  for (int mask = 32; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 64);
  __shared__ float partial[4];
  if ((tid & 63) == 0) partial[tid >> 6] = sum;
  __syncthreads();
  const auto& p = partial;
  const float ss =
      Packed ? (p[0] + p[2]) + (p[1] + p[3]) : (p[0] + p[1]) + (p[2] + p[3]);
  const float rrms = rsqrtf(ss / hidden + eps);
  if (!shared_norm) norm += branch * hidden;
  if constexpr (Packed) {
    const int col = tid * 8;
    if (col < hidden) {
      float4 packed = *reinterpret_cast<const float4*>(norm + col);
      auto* w = reinterpret_cast<half*>(&packed);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float y = values[i] * rrms;
        w[i] = __float2half_rn(fmaf(y, __half2float(w[i]), y));
      }
      *reinterpret_cast<float4*>(normalized + base + col) = packed;
    }
  } else {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int col = tid + i * 256;
      if constexpr (Items != 10) {
        if (col >= hidden) break;
      }
      const float y = values[i] * rrms;
      normalized[base + col] =
          __float2half_rn(fmaf(y, __half2float(norm[col]), y));
    }
  }
}

template <int Tokens, int Lanes, bool FourBranches, bool Fixed = false>
__global__ __launch_bounds__(64) void qwen4exp_hc_up_gate_kernel(
    const half* normalized, const half* lowrank, const half* weight,
    half* output, HCMixShape s) {
  if constexpr (Fixed) s = kPadded320;
  // Pack two columns per wave when a row fits in 32 vector loads.
  const int col = blockIdx.x * (64 / Lanes) + threadIdx.x / Lanes;
  const int lane = threadIdx.x % Lanes;
  const int vectors = s.rank / 8;
  const auto* input = reinterpret_cast<const half2*>(lowrank);
  const auto* weights = reinterpret_cast<const float4*>(weight);
  float acc[Tokens][4] = {};
  if (lane < vectors) {
#pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
      if constexpr (!FourBranches) {
        if (branch >= s.branches) break;
      }
      const float4 packed =
          load_ntmprl(weights + (branch * s.hidden + col) * vectors + lane);
      const auto* w = reinterpret_cast<const half2*>(&packed);
#pragma unroll
      for (int token = 0; token < Tokens; ++token) {
        const half2* x = input + token * (s.rows / 2) + lane * 4;
        acc[token][branch] = hc_half_dot8(w, x);
      }
    }
  }
#pragma unroll
  for (int mask = Lanes / 2; mask; mask >>= 1) {
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
#pragma unroll
      for (int branch = 0; branch < 4; ++branch) {
        acc[token][branch] += __shfl_xor(acc[token][branch], mask, Lanes);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      float sum = 0.f;
#pragma unroll
      for (int branch = 0; branch < 4; ++branch) {
        if constexpr (!FourBranches) {
          if (branch >= s.branches) break;
        }
        const float gate = __half2float(__float2half_rn(acc[token][branch]));
        const int idx = (token * s.branches + branch) * s.hidden + col;
        const float x = __half2float(normalized[idx]);
        if (s.hidden * s.branches > 8192) {
          sum += x / (1.f + __expf(-gate));
        } else {
          sum = fmaf(x, hc_sigmoid(gate), sum);
        }
      }
      output[token * s.hidden + col] = __float2half_rn(sum * s.inv_branches);
    }
  }
}

// A wave stages 64 output rows, then each lane follows the same ordered
// FP32 dot2 chain as the small-rank Triton matmul for all token rows.
template <int Tokens, bool FullTile, int FixedRows = 0>
__global__ __launch_bounds__(64) void qwen4exp_hc_up_dot_kernel(
    const half* normalized, const half* lowrank, const half* weight,
    half* output, HCMixShape s) {
#if defined(__gfx906__)
  constexpr int Columns = 16;
  constexpr int Tile = 64;
  constexpr int Width = Tile / 8;
  constexpr bool Prefetch = FixedRows != 0;
  if constexpr (Prefetch) {
    static_assert(Tokens == 3 && FullTile &&
                  (FixedRows == 256 || FixedRows == 272));
    s = HCMixShape{2048, 4, 256, FixedRows, 0.25f};
  }
  const int lane = threadIdx.x;
  const int branch = lane / Columns;
  const int col = blockIdx.x * Columns + lane % Columns;
  const int vectors = s.rank / 8;
  const auto* weights = reinterpret_cast<const float4*>(weight);
  const auto* inputs = reinterpret_cast<const half2*>(lowrank);
  // Swizzle the prefetched tile to spread LDS reads across banks.
  // Other shapes retain the padded layout and guarded loads.
  __shared__ float4 tile[64][Prefetch ? Width : Width + 1];
  const auto index = [](int row, int i) {
    return Prefetch ? (i ^ (row & (Width - 1))) : i;
  };
  const auto load_tile = [&](int k, int i) {
    const int row = lane / Width + i * (64 / Width);
    const int output_col = blockIdx.x * Columns + row % Columns;
    const int offset = (row / Columns) * s.hidden + output_col;
    return weights[offset * vectors + k / 8 + lane % Width];
  };
  float4 prefetched[Width];
  if constexpr (Prefetch) {
  #pragma unroll
    for (int i = 0; i < Width; ++i) prefetched[i] = load_tile(0, i);
  }
  float acc[Tokens] = {};
  constexpr int Unroll = Prefetch ? 2 : 1;
  #pragma unroll Unroll
  for (int k = 0; k < s.rank; k += Tile) {
  #pragma unroll
    for (int i = 0; i < Width; ++i) {
      const int row = lane / Width + i * (64 / Width);
      if constexpr (Prefetch) {
        tile[row][index(row, lane % Width)] = prefetched[i];
      } else {
        const int output_col = blockIdx.x * Columns + row % Columns;
        const int offset = (row / Columns) * s.hidden + output_col;
        const int v = k / 8 + lane % Width;
        const bool valid =
            row / Columns < s.branches && output_col < s.hidden && v < vectors;
        tile[row][lane % Width] =
            FullTile || valid ? weights[offset * vectors + v] : float4{};
      }
    }
    __syncthreads();
    if constexpr (Prefetch) {
      if (k + Tile < s.rank) {
  #pragma unroll
        for (int i = 0; i < Width; ++i) prefetched[i] = load_tile(k + Tile, i);
      }
    }
  #pragma unroll
    for (int i = 0; i < Width; ++i) {
      if constexpr (!FullTile) {
        if (k + i * 8 >= s.rank) break;
      }
      const float4 vec = tile[lane][index(lane, i)];
      const auto* w = reinterpret_cast<const half2*>(&vec);
  #pragma unroll
      for (int token = 0; token < Tokens; ++token) {
        const auto* x = inputs + (token * s.rows + k) / 2 + i * 4;
  #pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[token] = __builtin_amdgcn_fdot2(w[j], x[j], acc[token], false);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int token = 0; token < Tokens; ++token) {
    const float gate = __half2float(__float2half_rn(acc[token]));
    const bool active = branch < s.branches && col < s.hidden;
    const int idx = (token * s.branches + branch) * s.hidden + col;
    const float x = FullTile || active ? __half2float(normalized[idx]) : 0.f;
    const float sigmoid = hc_sigmoid(gate);
    float sum = x * sigmoid;
  #pragma unroll
    for (int b = 1; b < 4; ++b) {
      sum = fmaf(__shfl_xor(x, b * Columns, 64),
                 __shfl_xor(sigmoid, b * Columns, 64), sum);
    }
    if (branch == 0 && (FullTile || col < s.hidden))
      output[token * s.hidden + col] = __float2half_rn(sum * s.inv_branches);
  }
#endif
}

// The GDN projection stores all Q8_0 values followed by one FP16 scale per
// 32 columns. Reconstruct exactly the FP16 weights the dense loader produced.
constexpr int kGdnRows = 2048;
constexpr int kGdnCols = 4096;

bool is_gdn_q8(const at::Tensor& weight) {
  return weight.is_cuda() && weight.scalar_type() == at::kChar &&
         weight.sizes() == at::IntArrayRef({kGdnRows, kGdnCols / 32 * 34}) &&
         weight.is_contiguous() &&
         reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0;
}

__device__ __forceinline__ float4 gdn_q8_load(const void* weight, int i) {
  const uint2 packed = static_cast<const uint2*>(weight)[i];
  const auto* q = reinterpret_cast<const signed char*>(&packed);
  const auto* scales =
      static_cast<const half*>(weight) + kGdnRows * kGdnCols / 2;
  const half2 scale = __half2half2(scales[i / 4]);
  float4 result;
  auto* pairs = reinterpret_cast<half2*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pairs[j] = __hmul2(
        __halves2half2(__int2half_rn(q[2 * j]), __int2half_rn(q[2 * j + 1])),
        scale);
  }
  return result;
}

__global__ void gdn_q8_unpack_kernel(const void* weight, float4* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = gdn_q8_load(weight, i);
}

// Reuse each activation vector for two output rows. A zero accumulator
// makes dot2 match the first pairwise add of the FP32 reduction tree.
template <int Tokens, bool Packed>
__global__ __launch_bounds__(256) void gfx906_gemv_kernel(
    const float4* __restrict__ x, const void* __restrict__ weight,
    half* __restrict__ out) {
#if defined(__gfx906__)
  constexpr int vectors = 4096 / 8;
  const int row = blockIdx.x * 2;
  const int tid = threadIdx.x;
  float acc[2][Tokens][2];
  #pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const int i = tid + tile * 256;
  #pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int index = (row + n) * vectors + i;
      const float4 w = Packed ? gdn_q8_load(weight, index)
                              : static_cast<const float4*>(weight)[index];
      const auto* wh = reinterpret_cast<const half2*>(&w);
  #pragma unroll
      for (int token = 0; token < Tokens; ++token) {
        const float4 a = x[token * vectors + i];
        const auto* ah = reinterpret_cast<const half2*>(&a);
        float pairs[4];
  #pragma unroll
        for (int j = 0; j < 4; ++j)
          pairs[j] = __builtin_amdgcn_fdot2(wh[j], ah[j], 0.f, false);
        acc[n][token][tile] = (pairs[0] + pairs[1]) + (pairs[2] + pairs[3]);
      }
    }
  }
  __shared__ float partial[2][Tokens][4];
  #pragma unroll
  for (int n = 0; n < 2; ++n) {
  #pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      float sum = acc[n][token][0] + acc[n][token][1];
      for (int mask = 32; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 64);
      if ((tid & 63) == 0) partial[n][token][tid >> 6] = sum;
    }
  }
  __syncthreads();
  if (tid == 0) {
  #pragma unroll
    for (int n = 0; n < 2; ++n) {
  #pragma unroll
      for (int token = 0; token < Tokens; ++token) {
        const auto& p = partial[n][token];
        const float sum = (p[0] + p[2]) + (p[1] + p[3]);
        out[token * gridDim.x * 2 + row + n] = __float2half_rn(sum);
      }
    }
  }
#endif
}

}  // namespace

torch::Tensor gfx906_gdn_q8_unpack(const at::Tensor& weight) {
  TORCH_CHECK(is_gdn_q8(weight), "Expected an aligned planar GDN Q8_0 weight");
  const at::cuda::OptionalCUDAGuard guard(device_of(weight));
  auto out =
      torch::empty({kGdnRows, kGdnCols}, weight.options().dtype(at::kHalf));
  const auto stream = at::cuda::getCurrentCUDAStream();
  gdn_q8_unpack_kernel<<<kGdnRows * kGdnCols / 8 / 256, 256, 0, stream>>>(
      weight.data_ptr(), static_cast<float4*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor gfx906_gemv(const at::Tensor& x, const at::Tensor& weight) {
  const auto valid = [](const at::Tensor& t) {
    return t.is_cuda() && t.dim() == 2 && t.size(1) == 4096 &&
           t.scalar_type() == at::kHalf && t.is_contiguous() &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  const bool packed = is_gdn_q8(weight);
  TORCH_CHECK(
      valid(x) && (valid(weight) || packed) && x.device() == weight.device(),
      "gfx906 GEMV requires aligned contiguous FP16 input of width "
      "4096 and dense FP16 or planar GDN Q8_0 weights on one GPU");
  const int64_t rows = weight.size(0);
  const int64_t tokens = x.size(0);
  const int64_t max_tokens = packed ? 36 : 4;
  TORCH_CHECK(
      tokens >= (packed ? 1 : 2) && tokens <= max_tokens && rows >= 1024 &&
          rows <= 8192 && rows % 2 == 0,
      "gfx906 GEMV requires 2-4 tokens (1-36 for Q8_0) and 1024-8192 even rows");
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(props->gcnArchName).find("gfx906") == 0 &&
                  props->warpSize == 64,
              "gfx906 GEMV requires gfx906 wave64 execution");
  auto out = torch::empty({tokens, rows}, x.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int64_t kVecsPerRow = 4096 / 8;
  const auto launch = [&]<int Tokens, bool Packed>(const float4* x_chunk,
                                                    half* out_chunk) {
    gfx906_gemv_kernel<Tokens, Packed><<<rows / 2, 256, 0, stream>>>(
        x_chunk, weight.data_ptr(), out_chunk);
  };
  const auto dispatch = [&]<bool Packed>(int64_t count, const float4* x_chunk,
                                         half* out_chunk) {
    switch (count) {
      case 1:
        if constexpr (Packed) launch.template operator()<1, true>(x_chunk, out_chunk);
        break;
      case 2:
        launch.template operator()<2, Packed>(x_chunk, out_chunk);
        break;
      case 3:
        launch.template operator()<3, Packed>(x_chunk, out_chunk);
        break;
      case 4:
        launch.template operator()<4, Packed>(x_chunk, out_chunk);
        break;
    }
  };
  const auto* x_ptr = static_cast<const float4*>(x.data_ptr());
  auto* out_ptr = static_cast<half*>(out.data_ptr());
  if (packed) {
    for (int64_t start = 0; start < tokens; start += 4) {
      const int64_t chunk = std::min<int64_t>(4, tokens - start);
      dispatch.template operator()<true>(chunk, x_ptr + start * kVecsPerRow,
                                         out_ptr + start * rows);
    }
  } else {
    dispatch.template operator()<false>(tokens, x_ptr, out_ptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4exp_hc_mix(
    torch::Tensor residual, std::optional<torch::Tensor> block,
    std::optional<torch::Tensor> injection, torch::Tensor norm,
    torch::Tensor down, torch::Tensor up, double eps, int64_t hc_count) {
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kHalf &&
                  residual.dim() == 2 && residual.is_contiguous() &&
                  residual.size(0) >= 1 && residual.size(0) <= 8,
              "HC mix requires contiguous FP16 [1..8, branches * hidden]");
  const int64_t tokens = residual.size(0);
  const int64_t width = residual.size(1);
  TORCH_CHECK(
      hc_count >= 1 && hc_count <= 4 && width > 0 &&
          width % (8 * hc_count) == 0 && width / hc_count <= 4096,
      "HC mix requires 1..4 branches and an 8-aligned hidden size <= 4096");
  const int64_t hidden = width / hc_count;
  for (const auto& tensor : {norm, down, up}) {
    TORCH_CHECK(tensor.device() == residual.device() &&
                    tensor.scalar_type() == at::kHalf && tensor.is_contiguous(),
                "HC mix weights must be contiguous FP16 on the residual GPU");
  }
  TORCH_CHECK(
      up.dim() == 2 && up.size(0) == width && up.size(1) > 0 &&
          up.size(1) <= 512 && up.size(1) % 8 == 0,
      "HC mix needs up [branches * hidden, rank] with aligned rank <= 512");
  const int64_t rank = up.size(1);
  const int64_t padded = ((rank + hc_count + 15) / 16) * 16;
  TORCH_CHECK(down.dim() == 2 && down.size(1) == width &&
                  (down.size(0) == padded || down.size(0) == rank),
              "Invalid HC mix down projection");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(down.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(up.data_ptr()) % 16 == 0,
              "HC mix requires 16-byte aligned projection weights");
  TORCH_CHECK(norm.numel() == hidden || norm.numel() == width,
              "Invalid HC mix norm weight");
  TORCH_CHECK(block.has_value() == injection.has_value(),
              "HC mix needs both block and injection or neither");
  if (block.has_value()) {
    TORCH_CHECK(block->sizes() == at::IntArrayRef({tokens, hidden}) &&
                    injection->sizes() == at::IntArrayRef({tokens, hc_count}) &&
                    block->device() == residual.device() &&
                    injection->device() == residual.device() &&
                    block->scalar_type() == at::kHalf &&
                    injection->scalar_type() == at::kHalf &&
                    block->stride(1) == 1 && injection->stride(1) == 1,
                "Invalid HC mix pending block or injection");
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(residual));
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(props->gcnArchName).find("gfx906") == 0 &&
                  props->warpSize == 64,
              "HC decode mix requires gfx906 wave64 execution");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const HCMixShape shape{int(hidden), int(hc_count), int(rank),
                         int(down.size(0)), 1.f / hc_count};
  auto materialized =
      block.has_value() ? torch::empty_like(residual) : residual;
  auto normalized = torch::empty_like(residual);
  auto projected = torch::empty({tokens, shape.rows}, residual.options());
  auto output = torch::empty({tokens, hidden}, residual.options());
  const auto ptr = [](const torch::Tensor& t) {
    return reinterpret_cast<half*>(t.data_ptr<at::Half>());
  };
  const dim3 norm_grid(hc_count, tokens);
  const auto normalize = [&]<bool Combine, int Items>() {
    qwen4exp_hc_norm_kernel<Combine, Items><<<norm_grid, 256, 0, stream>>>(
        ptr(residual), Combine ? ptr(*block) : nullptr,
        Combine ? block->stride(0) : 0, Combine ? ptr(*injection) : nullptr,
        Combine ? injection->stride(0) : 0, ptr(norm), ptr(materialized),
        ptr(normalized), eps, norm.numel() == hidden, shape);
  };
  const auto launch_norm = [&]<int Items>() {
    if (block) {
      normalize.template operator()<true, Items>();
    } else {
      normalize.template operator()<false, Items>();
    }
  };
  const auto aligned = [](const torch::Tensor& t) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  if (hidden <= 8 * 256 && aligned(residual) && aligned(norm) &&
      (!block || (aligned(*block) && block->stride(0) % 8 == 0))) {
    launch_norm.template operator()<8>();
  } else if (hidden == 10 * 256) {
    launch_norm.template operator()<10>();
  } else {
    launch_norm.template operator()<16>();
  }
  const int active_rows = rank + (shape.rows == rank ? 0 : hc_count);
  const auto project = [&]<int Tokens>() {
    const auto down_vec = [&]<bool ShortK>() {
      qwen4exp_hc_down_vec_kernel<Tokens, ShortK>
          <<<active_rows, 256, 0, stream>>>(ptr(normalized), ptr(down),
                                            ptr(projected), shape);
    };
    if (width <= 8192) {
      if constexpr (Tokens == 1) {
        const int threads = (width + 511) / 512 * 64;
        qwen4exp_hc_down_single_kernel<<<active_rows, threads, 0, stream>>>(
            ptr(normalized), ptr(down), ptr(projected), shape);
      } else {
        down_vec.template operator()<true>();
      }
    } else {
      down_vec.template operator()<false>();
    }
    const auto up_gate =
        [&]<int Lanes, bool FourBranches, bool Fixed = false>() {
          qwen4exp_hc_up_gate_kernel<Tokens, Lanes, FourBranches, Fixed>
              <<<hidden / (64 / Lanes), 64, 0, stream>>>(
                  ptr(normalized), ptr(projected), ptr(up), ptr(output), shape);
        };
    if constexpr (Tokens > 1) {
      if (width <= 8192 && rank < 512) {
        const auto dot = [&]<bool FullTile, int FixedRows = 0>() {
          qwen4exp_hc_up_dot_kernel<Tokens, FullTile, FixedRows>
              <<<(hidden + 15) / 16, 64, 0, stream>>>(
                  ptr(normalized), ptr(projected), ptr(up), ptr(output), shape);
        };
        if constexpr (Tokens == 3) {
          if (hidden == 2048 && hc_count == 4 && rank == 256) {
            // The final mixer omits the padded injection columns.
            if (shape.rows == 256) {
              dot.template operator()<true, 256>();
            } else {
              dot.template operator()<true, 272>();
            }
            return;
          }
        }
        if (rank % 64 == 0 && hc_count == 4 && hidden % 16 == 0) {
          dot.template operator()<true>();
        } else {
          dot.template operator()<false>();
        }
        return;
      }
    }
    if (Tokens > 1 && hidden == kPadded320.hidden &&
        hc_count == kPadded320.branches && rank == kPadded320.rank &&
        shape.rows == kPadded320.rows) {
      up_gate.template operator()<64, true, true>();
    } else if (rank <= 256 && hc_count == 4) {
      up_gate.template operator()<32, true>();
    } else if (rank <= 256) {
      up_gate.template operator()<32, false>();
    } else if (hc_count == 4) {
      up_gate.template operator()<64, true>();
    } else {
      up_gate.template operator()<64, false>();
    }
  };
  switch (tokens) {
    case 1:
      project.template operator()<1>();
      break;
    case 2:
      project.template operator()<2>();
      break;
    case 3:
      project.template operator()<3>();
      break;
    case 4:
      project.template operator()<4>();
      break;
    case 5:
      project.template operator()<5>();
      break;
    case 6:
      project.template operator()<6>();
      break;
    case 7:
      project.template operator()<7>();
      break;
    case 8:
      project.template operator()<8>();
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {materialized, output, projected.narrow(1, rank, active_rows - rank)};
}

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block) {
  auto M = in_a.size(0);
  auto K = in_a.size(1);
  auto N = in_b.size(0);

  TORCH_CHECK(N == 1, "Row number of activation tensor must be 1.");
  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(in_b.dtype() == torch::kFloat16 ||
              in_b.dtype() == torch::kBFloat16);

  auto out_c = torch::empty(
      {N, M}, torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  // NUM_TREADS need to be a multiple of WARP_SIZE, as we are using warp shuffle
  // operations.
  const int NUM_THREADS =
      max(rows_per_block * 16,
          K * 2 / 16 % WARP_SIZE == 0
              ? K * 2 / 16
              : K * 2 / 16 + (WARP_SIZE - K * 2 / 16 % WARP_SIZE));

  int NUM_BLOCKS = M / rows_per_block;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_b));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // call the kernel function...
  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "LLGemm1", [&] {
    auto a_ptr = in_a.data_ptr<scalar_t>();
    auto b_ptr = in_b.data_ptr<scalar_t>();
    auto c_ptr = out_c.data_ptr<scalar_t>();
    if (rows_per_block == 2) {
      LLGemm1_kernel<scalar_t, 2>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 4) {
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 8) {
      LLGemm1_kernel<scalar_t, 8>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 16) {
      LLGemm1_kernel<scalar_t, 16>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else {
      NUM_BLOCKS = M / 4;
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    }
  });

  return out_c;
}
