#pragma once

#ifdef USE_ROCM
  #include <ATen/cuda/CUDAContext.h>
  #include <cstdlib>
  #include <string_view>

// Each short row fits in one iteration. All omitted lanes would contribute
// only zeros to the wave64 reduction.
template <int qk, int qi, int vdr>
static inline int moe_vec_subwarp_lanes(int cols) {
  const int active = (cols / qk) * (qi / vdr);
  if (cols <= 0 || cols % qk != 0 || active > 32) return 0;
  const char* enabled = std::getenv("VLLM_GGUF_MOE_SMALL_K_SUBWARP");
  if ((enabled && enabled[0] != '1') ||
      !std::string_view(at::cuda::getCurrentDeviceProperties()->gcnArchName)
           .starts_with("gfx906")) {
    return 0;
  }
  return active <= 16 ? 16 : 32;
}
#endif
