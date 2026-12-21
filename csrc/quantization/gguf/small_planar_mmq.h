// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cuda_runtime.h>

void ggml_small_planar_mmq(const void* weights, const void* activations,
                           void* output, int type, int tokens, int rows,
                           int cols, cudaStream_t stream);
