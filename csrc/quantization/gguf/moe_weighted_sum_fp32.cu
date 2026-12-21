#include "moe_weighted_sum.cuh"

template void ggml_moe_q8_vec_weighted_sum_dispatch<float, float>(
    const void*, const void*, const float*, float*, const int*, int, int,
    int64_t, int, int, int, cudaStream_t);
