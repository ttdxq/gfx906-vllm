// copied and adapted from
// https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/mmvq.cu
template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int LANES = 0, bool INDIRECT = false>
static __global__ void moe_vec_q(const void* __restrict__ vx,
                                 const void* __restrict__ vy,
                                 scalar_t* __restrict__ dst,
                                 const int* topk_ids, const int topk,
                                 const int ncols, const int nrows,
                                 const int token_stride,
                                 const int64_t* expert_ptrs = nullptr) {
  const auto row = blockIdx.x * blockDim.y + threadIdx.y;

  const auto token = blockIdx.z / topk;
  const auto expert = (topk_ids)[blockIdx.z];

  if (row >= nrows) {
    return;
  }
  if (expert < 0) {
    if (threadIdx.x == 0) {
      dst[blockIdx.z * nrows + row] = 0;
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

  for (auto i = threadIdx.x / (qi / vdr); i < blocks_per_row;
       i += blocks_per_warp) {
    const int ibx = row * blocks_per_row + i;  // x block index

    const int iby = i * (qk / QK8_1);  // y block index that aligns with ibx

    const int iqs =
        vdr *
        (threadIdx.x %
         (qi / vdr));  // x block quant index when casting the quants to int

    tmp += vec_dot_q_cuda(&x[ibx], &y[iby], iqs);
  }

  // sum up partial sums and write back result
#pragma unroll
  for (int mask = row_lanes / 2; mask > 0; mask >>= 1) {
    tmp += VLLM_SHFL_XOR_SYNC(tmp, mask);
  }

  if (threadIdx.x == 0) {
    dst[blockIdx.z * nrows + row] = tmp;
  }
}

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, bool INDIRECT = false>
static bool try_moe_vec_small_k(
    const void* vx, const void* vy, scalar_t* dst, const int* topk_ids,
    int top_k, int tokens, int ncols, int nrows, int token_stride,
    cudaStream_t stream) {
#ifdef USE_ROCM
  const char* enabled = std::getenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP");
  const int active_lanes = (ncols / qk) * (qi / vdr);
  if ((enabled != nullptr && enabled[0] != '1') || ncols <= 0 ||
      ncols % qk != 0 || active_lanes > 32 ||
      std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
              .find("gfx906") != 0) {
    return false;
  }
  // Keep 128 threads per CTA while packing independent short rows into
  // subwarps. Each row fits in one iteration, so the discarded lanes in
  // the 64-lane reference contributed only zeros to its reduction.
  const int lanes = active_lanes <= 16 ? 16 : 32;
  const int rows = 128 / lanes;
  const dim3 grid((nrows + rows - 1) / rows, 1, tokens * top_k);
  const dim3 block(lanes, rows, 1);
  if (lanes == 16) {
    moe_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 16, INDIRECT>
        <<<grid, block, 0, stream>>>(
            vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride,
            INDIRECT ? static_cast<const int64_t*>(vx) : nullptr);
  } else {
    moe_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 32, INDIRECT>
        <<<grid, block, 0, stream>>>(
            vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride,
            INDIRECT ? static_cast<const int64_t*>(vx) : nullptr);
  }
  return true;
#else
  return false;
#endif
}

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t dot, bool INDIRECT = false>
static void launch_moe_vec(
    const void* vx, const void* vy, scalar_t* dst, const int* topk_ids,
    int top_k, int tokens, int ncols, int nrows, int token_stride,
    cudaStream_t stream) {
  if (try_moe_vec_small_k<scalar_t, qk, qi, block_q_t, vdr, dot, INDIRECT>(
          vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride,
          stream)) {
    return;
  }
  moe_vec_q<scalar_t, qk, qi, block_q_t, vdr, dot, 0, INDIRECT>
      <<<dim3((nrows + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y, 1,
               tokens * top_k), dim3(WARP_SIZE, GGML_CUDA_MMV_Y), 0, stream>>>(
          vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride,
            INDIRECT ? static_cast<const int64_t*>(vx) : nullptr);
}

#ifdef USE_ROCM
// Consecutive occurrences of each expert share a CTA. Unpaired routes keep
// their original slots and the second slot of each pair is skipped.
static __global__ void plan_moe_vec_pairs(const int* ids, int* partners,
                                          int routes) {
  const int route = threadIdx.x;
  if (route >= routes) {
    return;
  }
  const int expert = ids[route];
  int partner = -1;
  if (expert >= 0) {
    bool second = false;
    for (int i = 0; i < route; ++i) {
      second ^= ids[i] == expert;
    }
    if (second) {
      partner = -2;
    } else {
      for (int i = route + 1; i < routes; ++i) {
        if (ids[i] == expert) {
          partner = i;
          break;
        }
      }
    }
  }
  partners[route] = partner;
}

template <typename Weight, typename Out, bool Indirect, int WeightLanes,
          int DotStride,
          void (*dot)(const Weight*, const block_q8_1* const (&)[2], int,
                      float (&)[2]),
          vec_dot_q_cuda_t single_dot>
static __global__ void moe_vec_pair_up(
    const void* weights, const int* quant, Out* output, const int* ids,
    const int* partners, int top_k, int rows, int blocks, int stride) {
  const int route = blockIdx.z;
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int partner = partners[route];
  if (row >= rows || partner == -2) {
    return;
  }
  const int expert = ids[route];
  if (expert < 0) {
    if (threadIdx.x == 0) {
      output[route * rows + row] = 0;
    }
    return;
  }

  const Weight* weight;
  if constexpr (Indirect) {
    weight = reinterpret_cast<const Weight*>(
        static_cast<const int64_t*>(weights)[expert]);
  } else {
    weight = static_cast<const Weight*>(weights) + expert * rows * blocks;
  }
  weight += row * blocks;
  const auto* y0 = reinterpret_cast<const block_q8_1*>(
      quant + (route / top_k) * stride);
  constexpr int q8_per_block = QK_K / QK8_1;
  constexpr int blocks_per_wave = 64 / WeightLanes;
  const int first = threadIdx.x / WeightLanes;
  const int iqs = DotStride * (threadIdx.x % WeightLanes);
  float a = 0.0f;
  float b = 0.0f;
  if (partner < 0) {
    for (int i = first; i < blocks; i += blocks_per_wave) {
      a += single_dot(weight + i, y0 + i * q8_per_block, iqs);
    }
  } else {
    const auto* y1 = reinterpret_cast<const block_q8_1*>(
        quant + (partner / top_k) * stride);
    for (int i = first; i < blocks; i += blocks_per_wave) {
      const int j = i * q8_per_block;
      float result[2];
      dot(weight + i, {y0 + j, y1 + j}, iqs, result);
      a += result[0];
      b += result[1];
    }
#pragma unroll
    for (int mask = 32; mask > 0; mask >>= 1) {
      b += VLLM_SHFL_XOR_SYNC(b, mask);
    }
    if (threadIdx.x == 0) {
      output[partner * rows + row] = b;
    }
  }
#pragma unroll
  for (int mask = 32; mask > 0; mask >>= 1) {
    a += VLLM_SHFL_XOR_SYNC(a, mask);
  }
  if (threadIdx.x == 0) {
    output[route * rows + row] = a;
  }
}
#endif

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q4_0_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ,
                 vec_dot_q4_0_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q4_1_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK4_0, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ,
                 vec_dot_q4_1_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q5_0_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ,
                 vec_dot_q5_0_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q5_1_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ,
                 vec_dot_q5_1_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q8_0_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ,
                 vec_dot_q8_0_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q2_0_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ,
                 vec_dot_q2_0_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q2_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ,
                 vec_dot_q2_K_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q3_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ,
                 vec_dot_q3_K_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q4_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ,
                 vec_dot_q4_K_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q5_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                 vec_dot_q5_K_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_q6_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                 vec_dot_q6_K_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq2_xxs_q8_1_cuda(const void* vx, const void* vy,
                                      scalar_t* dst, const int* topk_ids,
                                      const int top_k, const int tokens,
                                      const int ncols, const int nrows,
                                      const int token_stride,
                                      cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq2_xs_q8_1_cuda(const void* vx, const void* vy,
                                     scalar_t* dst, const int* topk_ids,
                                     const int top_k, const int tokens,
                                     const int ncols, const int nrows,
                                     const int token_stride,
                                     cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq2_s_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq3_xxs_q8_1_cuda(const void* vx, const void* vy,
                                      scalar_t* dst, const int* topk_ids,
                                      const int top_k, const int tokens,
                                      const int ncols, const int nrows,
                                      const int token_stride,
                                      cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI3_XXS, block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq1_s_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq1_m_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq4_nl_q8_1_cuda(const void* vx, const void* vy,
                                     scalar_t* dst, const int* topk_ids,
                                     const int top_k, const int tokens,
                                     const int ncols, const int nrows,
                                     const int token_stride,
                                     cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ,
                 vec_dot_iq4_nl_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq4_xs_q8_1_cuda(const void* vx, const void* vy,
                                     scalar_t* dst, const int* topk_ids,
                                     const int top_k, const int tokens,
                                     const int ncols, const int nrows,
                                     const int token_stride,
                                     cudaStream_t stream) {
  launch_moe_vec<scalar_t, QK_K, QI4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                 vec_dot_iq4_xs_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t, bool INDIRECT = false>
static void moe_vec_iq3_s_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
#ifdef USE_ROCM
  const char* lut_env = std::getenv("VLLM_GGUF_MOE_IQ3_S_LUT");
  if ((lut_env == nullptr || lut_env[0] == '1') &&
      std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
              .find("gfx906") == 0) {
    const dim3 grid((nrows + 3) / 4, 1, tokens * top_k);
    mul_mat_vec_iq_lut<scalar_t, 1, 3, true, true, INDIRECT>
        <<<grid, 256, 0, stream>>>(
            (const uint8_t*)vx, (const block_q8_1*)vy, dst, ncols,
            nrows, nrows, topk_ids, top_k, token_stride,
            INDIRECT ? static_cast<const int64_t*>(vx) : nullptr);
    return;
  }
#endif
  launch_moe_vec<scalar_t, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1, INDIRECT>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}
