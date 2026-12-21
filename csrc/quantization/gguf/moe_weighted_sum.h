#pragma once

#include <cuda_runtime.h>
#include <cstdint>

template <typename scalar_t, typename weight_t>
void ggml_moe_q8_vec_weighted_sum_dispatch(const void* W, const void* quant_X,
                                           const weight_t* weights,
                                           scalar_t* dst, const int* topk_ids,
                                           int top_k, int tokens, int64_t type,
                                           int row, int col, int token_stride,
                                           cudaStream_t stream);
