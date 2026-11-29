#include "moe_prefill.cuh"

bool ggml_moe_prefill_64(const GGUFMoePrefillArgs& args, cudaStream_t stream) {
  return ggml_moe_prefill_launch<64>(args, stream);
}
