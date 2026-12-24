#ifdef USE_ROCM
  #include <cuda_fp16.h>
  #include <ATen/cuda/CUDAContext.h>
  #include <string_view>
  #include <type_traits>

  #include "../../cuda_compat.h"
  #include "ggml-common.h"
  #include "vecdotq.cuh"
  #include "moe_vec_kernel.cuh"

template <bool Indirect>
bool try_moe_vec_striped(const void* weights, const void* quantized,
                         c10::Half* output, const int* expert_ids, int top_k,
                         int tokens, int cols, int rows, int quant_stride,
                         cudaStream_t stream, int64_t type) {
  constexpr int wave = 64;
  constexpr int rows_per_block = 4;
  constexpr int stripe = 128;
  if (rows < 4 * stripe || rows % stripe != 0 || top_k < 4) return false;

  const auto launch =
      [&]<int qk, int qi, typename Weight, int vdr, vec_dot_q_cuda_t dot>() {
        const int active = (cols / qk) * (qi / vdr);
        if (cols % qk != 0 || active < wave || active > 2 * wave) return false;
        constexpr bool iq2 = std::is_same_v<Weight, block_iq2_xxs> ||
                             std::is_same_v<Weight, block_iq2_xs>;
        constexpr bool iq4 = std::is_same_v<Weight, block_iq4_xs>;
        // Only IQ2 amortizes four waves per block on a single token. The
        // two-full-wave variants need enough work to fill the device.
        if constexpr (iq4) {
          if (tokens < 2 || active == wave) return false;
        } else if constexpr (!iq2) {
          if (tokens < 2 || rows < 8 * stripe || active != 2 * wave)
            return false;
        }
        if (!std::string_view(
                 at::cuda::getCurrentDeviceProperties()->gcnArchName)
                 .starts_with("gfx906")) {
          return false;
        }
        const dim3 block(wave, rows_per_block);
        if constexpr (!Indirect && (std::is_same_v<Weight, block_q4_K> ||
                                    std::is_same_v<Weight, block_q5_K>)) {
          if (tokens >= 2 && top_k == 8 && rows == 1024 && cols == 2048) {
            const dim3 grid(stripe / (2 * rows_per_block), tokens * top_k,
                            rows / stripe);
            moe_vec_q_two_rows<Weight, qi, vdr, dot>
                <<<grid, block, 0, stream>>>(
                    static_cast<const Weight*>(weights),
                    static_cast<const int*>(quantized), output, expert_ids,
                    quant_stride);
            return true;
          }
        }
        constexpr auto schedule =
            iq2 || iq4 ? MoeVecSchedule::Striped : MoeVecSchedule::StripedFull;
        const dim3 grid(stripe / rows_per_block, tokens * top_k, rows / stripe);
        moe_vec_q<c10::Half, qk, qi, Weight, vdr, dot, schedule, wave, Indirect>
            <<<grid, block, 0, stream>>>(
                weights, quantized, output, expert_ids, top_k, cols, rows,
                quant_stride,
                Indirect ? static_cast<const int64_t*>(weights) : nullptr);
        return true;
      };

  switch (type) {
    case 7:
      return launch.template operator()<
          QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>();
    case 12:
      return launch.template operator()<
          QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>();
    case 13:
      return launch.template operator()<
          QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>();
    case 16:
      return launch.template
      operator()<QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1>();
    case 17:
      return launch.template
      operator()<QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1>();
    case 23:
      return launch
          .template operator()<QK_K, QI4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                               vec_dot_iq4_xs_q8_1>();
    default:
      return false;
  }
}

template bool try_moe_vec_striped<false>(const void*, const void*, c10::Half*,
                                         const int*, int, int, int, int, int,
                                         cudaStream_t, int64_t);
template bool try_moe_vec_striped<true>(const void*, const void*, c10::Half*,
                                        const int*, int, int, int, int, int,
                                        cudaStream_t, int64_t);
#endif
