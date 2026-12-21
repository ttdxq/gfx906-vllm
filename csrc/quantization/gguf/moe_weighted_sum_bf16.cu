#include "moe_weighted_sum.cuh"

template void ggml_moe_q8_vec_weighted_sum_dispatch<c10::BFloat16, float>(
    const void*, const void*, const float*, c10::BFloat16*, const int*, int,
    int, int64_t, int, int, int, cudaStream_t);

template void
ggml_moe_q8_vec_weighted_sum_dispatch<c10::BFloat16, c10::BFloat16>(
    const void*, const void*, const c10::BFloat16*, c10::BFloat16*, const int*,
    int, int, int64_t, int, int, int, cudaStream_t);
