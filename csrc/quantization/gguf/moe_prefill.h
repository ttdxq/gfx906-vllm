#pragma once

#include <cuda_runtime.h>

struct GGUFMoePrefillArgs {
  const void* weights;
  const void* quant_x;
  void* output;
  const int* sorted_token_ids;
  const int* expert_ids;
  const int* num_tokens_post_padded;
  int type;
  int expert_stride;
  int cols;
  int rows;
  int tokens;
  int padded_cols;
  int top_k;
  int padded_tokens;
};

bool ggml_moe_prefill_32(const GGUFMoePrefillArgs& args, cudaStream_t stream);
bool ggml_moe_prefill_64(const GGUFMoePrefillArgs& args, cudaStream_t stream);
void ggml_moe_prefill_q4(const GGUFMoePrefillArgs& args, int tokens,
                         cudaStream_t stream);
void ggml_moe_prefill_q5(const GGUFMoePrefillArgs& args, int tokens,
                         cudaStream_t stream);
void ggml_moe_prefill_q6(const GGUFMoePrefillArgs& args, int tokens,
                         cudaStream_t stream);
