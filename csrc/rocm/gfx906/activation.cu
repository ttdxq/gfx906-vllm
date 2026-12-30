// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>

#include "cuda_compat.h"
#include "dispatch_utils.h"

namespace vllm {

template <typename scalar_t>
__global__ void scalar_sigmoid_mul_kernel(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ gate, int64_t width,
    int64_t input_stride, int64_t gate_stride) {
  const int64_t row = blockIdx.x;
  const int64_t col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col < width) {
    const float value = static_cast<float>(gate[row * gate_stride]);
    const scalar_t scale = static_cast<scalar_t>(1.0f / (1.0f + expf(-value)));
    out[row * width + col] = static_cast<scalar_t>(
        static_cast<float>(input[row * input_stride + col]) *
        static_cast<float>(scale));
  }
}

template <typename scalar_t>
__global__ void shared_expert_gate_mul_kernel(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weight, const int64_t tokens,
    const int64_t input_hidden, const int64_t output_hidden,
    const int64_t input_stride_token, const int64_t input_stride_hidden,
    const int64_t out_stride_token, const int64_t out_stride_hidden,
    const int64_t weight_stride_hidden) {
  extern __shared__ float partial_sums[];
  const int64_t token_idx = blockIdx.x;
  if (token_idx >= tokens) {
    return;
  }

  float sum = 0.0f;
  for (int64_t idx = threadIdx.x; idx < input_hidden; idx += blockDim.x) {
    const float x =
        static_cast<float>(VLLM_LDG(&input[token_idx * input_stride_token +
                                           idx * input_stride_hidden]));
    const float w =
        static_cast<float>(VLLM_LDG(&weight[idx * weight_stride_hidden]));
    sum += x * w;
  }
  partial_sums[threadIdx.x] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float gate = 1.0f / (1.0f + expf(-partial_sums[0]));
  for (int64_t idx = threadIdx.x; idx < output_hidden; idx += blockDim.x) {
    scalar_t* out_ptr =
        &out[token_idx * out_stride_token + idx * out_stride_hidden];
    const float value = static_cast<float>(VLLM_LDG(out_ptr));
    *out_ptr = static_cast<scalar_t>(value * gate);
  }
}

template <typename scalar_t>
__global__ void shared_expert_gate_add_kernel(
    scalar_t* __restrict__ routed_out, const scalar_t* __restrict__ shared_out,
    const scalar_t* __restrict__ input, const scalar_t* __restrict__ weight,
    const int64_t tokens, const int64_t input_hidden,
    const int64_t output_hidden, const int64_t input_stride_token,
    const int64_t input_stride_hidden, const int64_t shared_stride_token,
    const int64_t shared_stride_hidden, const int64_t routed_stride_token,
    const int64_t routed_stride_hidden, const int64_t weight_stride_hidden) {
  extern __shared__ float partial_sums[];
  const int64_t token_idx = blockIdx.x;
  if (token_idx >= tokens) {
    return;
  }

  float sum = 0.0f;
  for (int64_t idx = threadIdx.x; idx < input_hidden; idx += blockDim.x) {
    const float x =
        static_cast<float>(VLLM_LDG(&input[token_idx * input_stride_token +
                                           idx * input_stride_hidden]));
    const float w =
        static_cast<float>(VLLM_LDG(&weight[idx * weight_stride_hidden]));
    sum += x * w;
  }
  partial_sums[threadIdx.x] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float gate = 1.0f / (1.0f + expf(-partial_sums[0]));
  for (int64_t idx = threadIdx.x; idx < output_hidden; idx += blockDim.x) {
    scalar_t* routed_ptr =
        &routed_out[token_idx * routed_stride_token + idx * routed_stride_hidden];
    const scalar_t* shared_ptr =
        &shared_out[token_idx * shared_stride_token + idx * shared_stride_hidden];
    const float routed = static_cast<float>(VLLM_LDG(routed_ptr));
    const float shared = static_cast<float>(VLLM_LDG(shared_ptr));
    *routed_ptr = static_cast<scalar_t>(routed + shared * gate);
  }
}

}  // namespace vllm

void scalar_sigmoid_mul(torch::Tensor& out, torch::Tensor& input,
                        torch::Tensor& gate) {
  TORCH_CHECK(input.is_cuda() && input.device() == gate.device() &&
                  input.device() == out.device(),
              "Scalar gate operands must use the same GPU");
  TORCH_CHECK(input.dim() == 2 && gate.dim() == 2 &&
                  gate.size(0) == input.size(0) && gate.size(1) == 1 &&
                  out.sizes() == input.sizes() && input.stride(1) == 1 &&
                  out.is_contiguous(),
              "Scalar gating requires [tokens, hidden] and [tokens, 1]");
  TORCH_CHECK(input.scalar_type() == gate.scalar_type() &&
                  input.scalar_type() == out.scalar_type(),
              "Scalar gate operands must have the same dtype");
  if (input.numel() == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto width = input.size(1);
  dim3 grid(input.size(0), (width + 255) / 256);
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "scalar_sigmoid_mul", [&] {
    vllm::scalar_sigmoid_mul_kernel<scalar_t><<<grid, 256, 0, stream>>>(
        out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
        gate.data_ptr<scalar_t>(), width, input.stride(0), gate.stride(0));
  });
}

void shared_expert_gate_mul(torch::Tensor& out,     // [tokens, output_hidden]
                            torch::Tensor& input,   // [tokens, input_hidden]
                            torch::Tensor& weight)  // [1, input_hidden]
{
  TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
  TORCH_CHECK(out.dim() == 2, "out must have shape [tokens, output_hidden]");
  TORCH_CHECK(input.dim() == 2, "input must have shape [tokens, input_hidden]");
  TORCH_CHECK(weight.numel() == input.size(1),
              "weight must have input_hidden elements");
  TORCH_CHECK(out.size(0) == input.size(0),
              "out and input token dimensions must match");
  TORCH_CHECK(out.scalar_type() == input.scalar_type() &&
                  input.scalar_type() == weight.scalar_type(),
              "out, input, and weight dtypes must match");

  const int64_t tokens = input.size(0);
  if (tokens == 0) {
    return;
  }

  const int64_t input_hidden = input.size(1);
  const int64_t output_hidden = out.size(1);
  constexpr int threads = 256;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t weight_stride_hidden =
      weight.dim() == 1 ? weight.stride(0) : weight.stride(weight.dim() - 1);

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "shared_expert_gate_mul_kernel", [&] {
        vllm::shared_expert_gate_mul_kernel<scalar_t>
            <<<tokens, threads, threads * sizeof(float), stream>>>(
                out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(), tokens, input_hidden, output_hidden,
                input.stride(0), input.stride(1), out.stride(0), out.stride(1),
                weight_stride_hidden);
      });
}

void shared_expert_gate_add(torch::Tensor& routed_out,  // [tokens, output_hidden]
                            torch::Tensor& shared_out,  // [tokens, output_hidden]
                            torch::Tensor& input,       // [tokens, input_hidden]
                            torch::Tensor& weight)      // [1, input_hidden]
{
  TORCH_CHECK(routed_out.is_cuda(), "routed_out must be a CUDA tensor");
  TORCH_CHECK(shared_out.is_cuda(), "shared_out must be a CUDA tensor");
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
  TORCH_CHECK(routed_out.dim() == 2,
              "routed_out must have shape [tokens, output_hidden]");
  TORCH_CHECK(shared_out.dim() == 2,
              "shared_out must have shape [tokens, output_hidden]");
  TORCH_CHECK(input.dim() == 2, "input must have shape [tokens, input_hidden]");
  TORCH_CHECK(weight.numel() == input.size(1),
              "weight must have input_hidden elements");
  TORCH_CHECK(routed_out.sizes() == shared_out.sizes(),
              "routed_out and shared_out shapes must match");
  TORCH_CHECK(routed_out.size(0) == input.size(0),
              "output and input token dimensions must match");
  TORCH_CHECK(routed_out.scalar_type() == shared_out.scalar_type() &&
                  shared_out.scalar_type() == input.scalar_type() &&
                  input.scalar_type() == weight.scalar_type(),
              "routed_out, shared_out, input, and weight dtypes must match");

  const int64_t tokens = input.size(0);
  if (tokens == 0) {
    return;
  }

  const int64_t input_hidden = input.size(1);
  const int64_t output_hidden = routed_out.size(1);
  constexpr int threads = 256;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t weight_stride_hidden =
      weight.dim() == 1 ? weight.stride(0) : weight.stride(weight.dim() - 1);

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "shared_expert_gate_add_kernel", [&] {
        vllm::shared_expert_gate_add_kernel<scalar_t>
            <<<tokens, threads, threads * sizeof(float), stream>>>(
                routed_out.data_ptr<scalar_t>(), shared_out.data_ptr<scalar_t>(),
                input.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(), tokens,
                input_hidden, output_hidden, input.stride(0), input.stride(1),
                shared_out.stride(0), shared_out.stride(1), routed_out.stride(0),
                routed_out.stride(1), weight_stride_hidden);
      });
}
