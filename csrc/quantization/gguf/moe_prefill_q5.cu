// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "moe_prefill_kquant.cuh"

void ggml_moe_prefill_q5(const GGUFMoePrefillArgs& args, int tokens,
                         cudaStream_t stream) {
  launch_kquant_prefill<block_q5_K>(args, tokens, stream);
}
