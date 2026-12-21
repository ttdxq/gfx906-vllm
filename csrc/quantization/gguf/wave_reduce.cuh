#pragma once

#include "../../cuda_compat.h"

// For a descending power-of-two reduction consumed only by lane zero of
// each wave or half-wave. The live lanes read their right-hand neighbours,
// so DPP shifts preserve the XOR tree without a cross-lane gather.
static __device__ __forceinline__ float gguf_reduce_partner(float value,
                                                            int mask) {
#if defined(__gfx906__)
  const int bits = __float_as_int(value);
  switch (mask) {
    case 16:
      return __int_as_float(__builtin_amdgcn_ds_swizzle(bits, (16 << 10) | 31));
    case 8:
      return __int_as_float(
          __builtin_amdgcn_mov_dpp(bits, 0x108, 15, 15, false));
    case 4:
      return __int_as_float(
          __builtin_amdgcn_mov_dpp(bits, 0x104, 15, 15, false));
    case 2:
      return __int_as_float(
          __builtin_amdgcn_mov_dpp(bits, 0x102, 15, 15, false));
    case 1:
      return __int_as_float(
          __builtin_amdgcn_mov_dpp(bits, 0x101, 15, 15, false));
  }
#endif
  return VLLM_SHFL_XOR_SYNC(value, mask);
}
