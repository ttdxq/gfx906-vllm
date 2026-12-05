// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the LLMM1 skinny GEMM; kernels in skinny_gemms.cuh.
#include "skinny_gemms.cuh"
#include "ops.h"

__global__ void qwen4exp_hc_down_vec_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ out, int rows) {
  const int row = blockIdx.x;
  const int token = blockIdx.y;
  const auto* xv = reinterpret_cast<const float4*>(x + token * 10240);
  const auto* wv = reinterpret_cast<const float4*>(weight + row * 10240);
  float acc[8] = {};
#pragma unroll
  for (int i = threadIdx.x; i < 1280; i += 256) {
    const float4 a = xv[i];
    const float4 b = wv[i];
    const half* ah = reinterpret_cast<const half*>(&a);
    const half* bh = reinterpret_cast<const half*>(&b);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] += __fmul_rn(__half2float(ah[j]), __half2float(bh[j]));
    }
  }
  float sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) +
              ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (int offset = 32; offset; offset >>= 1) sum += __shfl_xor(sum, offset, 64);
  __shared__ float partial[4];
  if ((threadIdx.x & 63) == 0) partial[threadIdx.x >> 6] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    const half projected = __float2half_rn(
        (partial[0] + partial[1]) + (partial[2] + partial[3]));
    if (row < 320) {
      // Retain the projection's FP16 rounding before applying SiLU.
      const float value = __half2float(projected) * 0.25f;
      out[token * rows + row] =
          __float2half_rn(value / (1.f + __expf(-value)));
    } else {
      out[token * rows + row] = projected;
    }
  }
}

static torch::Tensor qwen4exp_hc_down(torch::Tensor x, torch::Tensor weight) {
  const int tokens = x.size(0);
  auto out = torch::empty({tokens, 336}, x.options());
  qwen4exp_hc_down_vec_kernel<<<dim3(336, tokens), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(weight.data_ptr<at::Half>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), 336);
  return out;
}

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                   const int64_t rows_per_block);

template <bool COMBINE>
__global__ void qwen4exp_hc_norm_kernel(
    const half* residual, const half* block, int64_t block_stride,
    const half* injection, int64_t injection_stride, const half* norm,
    half* materialized, half* normalized, float eps, bool shared_norm) {
  constexpr int dim = 2560;
  // One block per (HC branch, token); every token keeps the 1-token math.
  const int branch = blockIdx.x;
  const int token = blockIdx.y;
  residual += token * 4 * dim;
  normalized += token * 4 * dim;
  if constexpr (COMBINE) {
    block += token * block_stride;
    injection += token * injection_stride;
    materialized += token * 4 * dim;
  }
  const int tid = threadIdx.x;
  float scale = 0.f;
  if constexpr (COMBINE) {
    const float logit = __half2float(injection[branch]) * 0.25f;
    scale = 2.f / (1.f + __expf(-logit));
  }
  float values[10];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const int col = tid + i * 256;
    half value = residual[branch * dim + col];
    if constexpr (COMBINE) {
      value = __float2half_rn(__half2float(value) +
                             __half2float(block[col]) * scale);
      materialized[branch * dim + col] = value;
    }
    values[i] = __half2float(value);
    sum += __fmul_rn(values[i], values[i]);
  }
  for (int offset = 32; offset; offset >>= 1) sum += __shfl_xor(sum, offset, 64);
  __shared__ float partial[4];
  if ((tid & 63) == 0) partial[tid >> 6] = sum;
  __syncthreads();
  const float rrms = rsqrtf(((partial[0] + partial[1]) +
                             (partial[2] + partial[3])) / dim + eps);
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const int col = tid + i * 256;
    const float w = __half2float(norm[(shared_norm ? 0 : branch * dim) + col]);
    const float y = values[i] * rrms;
    normalized[branch * dim + col] = __float2half_rn(fmaf(y, w, y));
  }
}

__global__ void qwen4exp_hc_up_gate_kernel(
    const half* normalized, const half* lowrank, const half* weight,
    half* output) {
  const int col = blockIdx.x;
  const int token = blockIdx.y;
  const int lane = threadIdx.x;
  const auto* input = reinterpret_cast<const half2*>(lowrank + token * 336);
  const auto* weights = reinterpret_cast<const float4*>(weight);
  float acc[4] = {};
  if (lane < 40) {
    const half2 x0 = input[lane * 4];
    const half2 x1 = input[lane * 4 + 1];
    const half2 x2 = input[lane * 4 + 2];
    const half2 x3 = input[lane * 4 + 3];
#pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
      const float4 packed =
          load_ntmprl(weights + (branch * 2560 + col) * 40 + lane);
      const auto* w = reinterpret_cast<const half2*>(&packed);
      // Match LLMM1's half2 multiply/FMA chain and FP32 wave reduction.
      half2 product = __hmul2(w[0], x0);
      product = __hfma2(w[1], x1, product);
      product = __hfma2(w[2], x2, product);
      product = __hfma2(w[3], x3, product);
      const float2 value = __half22float2(product);
      acc[branch] = value.x + value.y;
    }
  }
#pragma unroll
  for (int mask = 32; mask; mask >>= 1) {
#pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
      acc[branch] += __shfl_xor(acc[branch], mask, 64);
    }
  }
  if (lane == 0) {
    float sum = 0.f;
#pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
      const float gate = __half2float(__float2half_rn(acc[branch]));
      const float x =
          __half2float(normalized[token * 10240 + branch * 2560 + col]);
      sum += x / (1.f + __expf(-gate));
    }
    output[token * 2560 + col] = __float2half_rn(sum * 0.25f);
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4exp_hc_mix(
    torch::Tensor residual, std::optional<torch::Tensor> block,
    std::optional<torch::Tensor> injection, torch::Tensor norm,
    torch::Tensor down, torch::Tensor up, double eps) {
  // Decode with 1 token and speculative verification with a few tokens share
  // the same per-token kernels.
  const int64_t tokens = residual.dim() == 2 ? residual.size(0) : 0;
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kHalf &&
                  tokens >= 1 && tokens <= 4 && residual.size(1) == 10240 &&
                  residual.is_contiguous(),
              "HC mix requires contiguous FP16 [1..4,10240]");
  TORCH_CHECK(down.sizes() == at::IntArrayRef({336, 10240}) &&
                  up.sizes() == at::IntArrayRef({10240, 320}) &&
                  down.is_contiguous() && up.is_contiguous(),
              "HC mix requires the padded 320/4 projection shapes");
  for (const auto& tensor : {norm, down, up}) {
    TORCH_CHECK(tensor.device() == residual.device() &&
                    tensor.scalar_type() == at::kHalf,
                "HC mix weights must be FP16 on the residual GPU");
  }
  TORCH_CHECK(norm.is_contiguous() && (norm.numel() == 2560 || norm.numel() == 10240),
              "Invalid HC mix norm weight");
  TORCH_CHECK(block.has_value() == injection.has_value(),
              "HC mix needs both block and injection or neither");
  if (block.has_value()) {
    TORCH_CHECK(block->sizes() == at::IntArrayRef({tokens, 2560}) &&
                    injection->sizes() == at::IntArrayRef({tokens, 4}) &&
                    block->device() == residual.device() &&
                    injection->device() == residual.device() &&
                    block->scalar_type() == at::kHalf &&
                    injection->scalar_type() == at::kHalf &&
                    block->stride(1) == 1 && injection->stride(1) == 1,
                "Invalid HC mix pending block or injection");
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(residual));
  TORCH_CHECK(std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
                      .find("gfx906") == 0,
              "HC decode mix requires gfx906 wave64 execution");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto materialized = block.has_value() ? torch::empty_like(residual) : residual;
  auto normalized = torch::empty_like(residual);
  const auto ptr = [](const torch::Tensor& t) {
    return reinterpret_cast<half*>(t.data_ptr<at::Half>());
  };
  const dim3 norm_grid(4, tokens);
  if (block.has_value()) {
    qwen4exp_hc_norm_kernel<true><<<norm_grid, 256, 0, stream>>>(
        ptr(residual), ptr(*block), block->stride(0), ptr(*injection),
        injection->stride(0), ptr(norm), ptr(materialized), ptr(normalized),
        eps, norm.numel() == 2560);
  } else {
    qwen4exp_hc_norm_kernel<false><<<norm_grid, 256, 0, stream>>>(
        ptr(residual), nullptr, 0, nullptr, 0, ptr(norm), ptr(materialized),
        ptr(normalized), eps, norm.numel() == 2560);
  }
  auto projected = qwen4exp_hc_down(normalized, down);
  auto output = torch::empty({tokens, 2560}, residual.options());
  qwen4exp_hc_up_gate_kernel<<<dim3(2560, tokens), 64, 0, stream>>>(
      ptr(normalized), ptr(projected), ptr(up), ptr(output));
  return {materialized, output, projected.narrow(1, 320, 4)};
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
