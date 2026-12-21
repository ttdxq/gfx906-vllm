#pragma once

#include <cuda_runtime.h>

void ggml_q8_prefill(const void* weights, const void* activations, void* output,
                     int tokens, int rows, int cols, cudaStream_t stream);
