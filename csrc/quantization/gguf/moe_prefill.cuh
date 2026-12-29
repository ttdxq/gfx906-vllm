#pragma once

#include <cuda_fp16.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#ifdef USE_ROCM
  #include <ATen/cuda/CUDAContext.h>
  #include <string_view>
#endif

#include "../../cuda_compat.h"
#include "ggml-common.h"
#include "vecdotq.cuh"
#include "moe_common.cuh"
#include "moe_prefill.h"

template <int TYPE>
inline constexpr int ggml_moe_prefill_rows =
    TYPE == 2 || TYPE == 3 || TYPE == 6 || TYPE == 7 || TYPE == 8 || TYPE == 42
        ? 64
        : 32;

template <int TOKEN_TILE, bool CHECK_ROWS, int TYPE,
          int rows = ggml_moe_prefill_rows<TYPE>>
static __global__ __launch_bounds__(256, 1) void ggml_moe_prefill_kernel(
    GGUFMoePrefillArgs args) {
  constexpr bool load_q8_with_scales =
      TOKEN_TILE == 32 && (TYPE == 17 || TYPE == 18 || TYPE == 20 ||
                           TYPE == 21 || TYPE == 22 || TYPE == 23);
  // These two IQ loaders retain route offsets across a long dot-product loop.
  // Cache only Q8 input columns and reload output offsets after the loop.
  constexpr bool cache_q8_route_columns =
      TOKEN_TILE == 32 && (TYPE == 18 || TYPE == 22);
  // Bind device loaders in device code; the host dispatch only selects TYPE.
#define COMPUTE(QK, QR, QI, SUM, WEIGHT, ROWS, ALLOC, LOAD, VDR, DOT, STORAGE) \
  moe_q<c10::Half, QK, QR, QI, SUM, WEIGHT, TOKEN_TILE, ROWS, 8, ALLOC, LOAD,  \
        VDR, DOT, STORAGE, load_q8_with_scales,                                 \
        cache_q8_route_columns>(                                                \
      args.weights, args.quant_x, static_cast<c10::Half*>(args.output),        \
      args.sorted_token_ids, args.expert_ids, args.num_tokens_post_padded,     \
      args.expert_stride, args.cols, args.rows, args.tokens, args.padded_cols, \
      args.rows, args.top_k);                                                  \
  return
  if constexpr (TYPE == 12 && rows == 128) {
    // Unpack both nibbles once per tile before the token loop.
    constexpr auto alloc = allocate_tiles_q4_K_split<rows>;
    constexpr auto load = load_tiles_q4_K_split<rows, 8, CHECK_ROWS>;
    COMPUTE(QK_K, QR4_K, QI4_K, true, block_q4_K, rows, alloc, load,
            VDR_Q4_K_Q8_1_MMQ, vec_dot_q4_K_q8_1_mul_mat_split, QK_K);
  }
  switch (TYPE) {
    // Keep the GGML format constants explicit: enum ids are not bit widths.
#define LEGACY(ID, NAME, TAG, SUM)                                           \
  case ID: {                                                                 \
    constexpr auto alloc = allocate_tiles_##NAME<rows>;                      \
    constexpr auto load = load_tiles_##NAME<rows, 8, CHECK_ROWS>;            \
    COMPUTE(QK##TAG, QR##TAG, QI##TAG, SUM, block_##NAME, rows, alloc, load, \
            VDR_Q##TAG##_Q8_1_MMQ, vec_dot_##NAME##_q8_1_mul_mat, QK##TAG);  \
  }
    LEGACY(2, q4_0, 4_0, true)
    LEGACY(3, q4_1, 4_1, true)
    LEGACY(6, q5_0, 5_0, false)
    LEGACY(7, q5_1, 5_1, true)
    LEGACY(8, q8_0, 8_0, false)
#undef LEGACY
#define KQUANT(ID, NAME, TAG, SUM)                                        \
  case ID: {                                                              \
    constexpr auto alloc = allocate_tiles_##NAME<rows>;                   \
    constexpr auto load = load_tiles_##NAME<rows, 8, CHECK_ROWS>;         \
    COMPUTE(QK_K, QR##TAG, QI##TAG, SUM, block_##NAME, rows, alloc, load, \
            VDR_Q##TAG##_Q8_1_MMQ, vec_dot_##NAME##_q8_1_mul_mat, QK_K);  \
  }
    KQUANT(10, q2_K, 2_K, false)
    KQUANT(11, q3_K, 3_K, false)
    KQUANT(12, q4_K, 4_K, true)
    KQUANT(13, q5_K, 5_K, true)
    KQUANT(14, q6_K, 6_K, false)
#undef KQUANT
#define IQUANT(ID, NAME, LOAD, SCALES, DOT, STORAGE)                    \
  case ID: {                                                            \
    constexpr auto alloc = allocate_tiles_iq<32, 65, SCALES>;           \
    constexpr auto load = LOAD<32, 8, CHECK_ROWS>;                      \
    COMPUTE(QK_K, QR4_XS, QI4_XS, false, block_##NAME, 32, alloc, load, \
            VDR_IQ_Q8_1_MMQ, DOT, STORAGE);                             \
  }
    IQUANT(17, iq2_xs, load_tiles_iq2_xs, 16, vec_dot_iq_v8_mul_mat, QK_K)
    IQUANT(18, iq3_xxs, load_tiles_iq3_xxs, 8, vec_dot_iq_v4_mul_mat, QK_K)
    IQUANT(20, iq4_nl, load_tiles_moe_iq4_nl, 8, vec_dot_iq_v4_mul_mat, QK4_NL)
    IQUANT(21, iq3_s, load_tiles_iq3_s, 8, vec_dot_iq_v4_mul_mat, QK_K)
    IQUANT(22, iq2_s, load_tiles_iq2_s, 16, vec_dot_iq_v8_mul_mat, QK_K)
#undef IQUANT
    case 23: {
      constexpr auto alloc = allocate_tiles_iq4_xs<rows>;
      constexpr auto load = load_tiles_iq4_xs<rows, 8, CHECK_ROWS>;
      COMPUTE(QK_K, QR4_XS, QI4_XS, false, block_iq4_xs, rows, alloc, load,
              VDR_IQ4_XS_Q8_1_MMQ, vec_dot_iq4_xs_q8_1_mul_mat, QK_K);
    }
    case 42: {
      constexpr auto alloc = allocate_tiles_q2_0<64>;
      constexpr auto load = load_tiles_q2_0<64, 8, CHECK_ROWS>;
      COMPUTE(QK2_0, QR2_0, QI2_0_MMQ, false, block_q2_0, 64, alloc, load,
              VDR_Q2_0_Q8_1_MMQ, vec_dot_q2_0_q8_1_mul_mat, QK2_0);
    }
    default:
      return;
  }
#undef COMPUTE
}

template <int TOKEN_TILE, bool CHECK_ROWS>
static bool ggml_moe_prefill_dispatch(const GGUFMoePrefillArgs& args,
                                      cudaStream_t stream) {
  const dim3 threads(32, 8);
#define DISPATCH(TYPE)                                               \
  case TYPE:                                                         \
    ggml_moe_prefill_kernel<TOKEN_TILE, CHECK_ROWS, TYPE>            \
        <<<dim3((args.rows + ggml_moe_prefill_rows<TYPE> - 1) /      \
                    ggml_moe_prefill_rows<TYPE>,                     \
                (args.padded_tokens + TOKEN_TILE - 1) / TOKEN_TILE), \
           threads, 0, stream>>>(args);                              \
    return true
  switch (args.type) {
    DISPATCH(2);
    DISPATCH(3);
    DISPATCH(6);
    DISPATCH(7);
    DISPATCH(8);
    DISPATCH(10);
    DISPATCH(11);
    DISPATCH(12);
    DISPATCH(13);
    DISPATCH(14);
    DISPATCH(17);
    DISPATCH(18);
    DISPATCH(20);
    DISPATCH(21);
    DISPATCH(22);
    DISPATCH(23);
    DISPATCH(42);
    default:
      return false;
  }
#undef DISPATCH
}

template <int TOKEN_TILE>
static bool ggml_moe_prefill_launch(const GGUFMoePrefillArgs& args,
                                    cudaStream_t stream) {
#ifdef USE_ROCM
  {
    // Reuse each routed Q8 activation across four output rows per lane.
    const bool q6_down =
        args.type == 14 && args.cols <= 512 && args.rows >= 1024;
    if ((args.type == 12 || args.type == 13 || q6_down) &&
        args.rows % 128 == 0 &&
        std::string_view(at::cuda::getCurrentDeviceProperties()->gcnArchName)
            .starts_with("gfx906")) {
      const bool large_batch = args.tokens * args.top_k >= 32768;
      const bool down =
          (args.cols == 512 && (args.rows == 2048 || args.rows == 1024)) ||
          (args.cols == 256 && args.rows == 2048);
      const bool gate =
          args.cols == 2048 && (args.rows == 1024 || args.rows == 512);
      if (large_batch && args.type == 12 && gate) {
        ggml_moe_prefill_q4(args, TOKEN_TILE, stream);
        return true;
      }
      if (large_batch && args.type == 13 && (gate || down)) {
        ggml_moe_prefill_q5(args, TOKEN_TILE, stream);
        return true;
      }
      if (large_batch && args.type == 14 && down) {
        ggml_moe_prefill_q6(args, TOKEN_TILE, stream);
        return true;
      }
      if constexpr (TOKEN_TILE == 32) {
        const dim3 grid(args.rows / 128, (args.padded_tokens + 31) / 32);
        const dim3 threads(32, 8);
        if (args.type == 12) {
          ggml_moe_prefill_kernel<32, false, 12, 128>
              <<<grid, threads, 0, stream>>>(args);
        } else if (args.type == 13) {
          ggml_moe_prefill_kernel<32, false, 13, 128>
              <<<grid, threads, 0, stream>>>(args);
        } else {
          ggml_moe_prefill_kernel<32, false, 14, 128>
              <<<grid, threads, 0, stream>>>(args);
        }
        return true;
      }
    }
  }
#endif
  if (args.rows % 64 == 0) {
    return ggml_moe_prefill_dispatch<TOKEN_TILE, false>(args, stream);
  }
  return ggml_moe_prefill_dispatch<TOKEN_TILE, true>(args, stream);
}
