// copied and adapted from https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/vecdotq.cuh
// and https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/mmq.cu
static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment

    int x32  = x16[2*i32 + 0] <<  0;
    x32     |= x16[2*i32 + 1] << 16;

    return x32;
}

static __device__ __forceinline__ int get_int_b4(const void * x, const int & i32) {
    return ((const int *) x)[i32]; // assume at least 4 byte alignment
}

static __device__ __forceinline__ int get_int_from_int8(const int8_t * x8, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) (x8 + sizeof(int) * i32); // assume at least 2 byte alignment
    int x32 = 0;
    x32 |= x16[0] <<  0;
    x32 |= x16[1] << 16;
    return x32;
}

static __device__ __forceinline__ int get_int_from_uint8(const uint8_t * x8, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) (x8 + sizeof(int) * i32); // assume at least 2 byte alignment
    int x32 = 0;
    x32 |= x16[0] <<  0;
    x32 |= x16[1] << 16;
    return x32;
}

static __device__ __forceinline__ int get_int_from_int8_aligned(const int8_t * x8, const int & i32) {
    return *((const int *) (x8 + sizeof(int) * i32)); // assume at least 4 byte alignment
}

static __device__ __forceinline__ int get_int_from_uint8_aligned(const uint8_t * x8, const int & i32) {
    return *((const int *) (x8 + sizeof(int) * i32)); // assume at least 4 byte alignment
}

// VDR = vec dot ratio, how many contiguous integers each thread processes when the vec dot kernel is called
// MMVQ = mul_mat_vec_q, MMQ = mul_mat_q

#define VDR_Q4_0_Q8_1_MMVQ 2
#define VDR_Q4_0_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_0_q8_1_impl(
    const int * v, const int * u, const float & d4, const half2 & ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = __dp4a(vi0, u[2*i+0], sumi);
        sumi = __dp4a(vi1, u[2*i+1], sumi);
    }

    const float2 ds8f = __half22float2(ds8);

    // second part effectively subtracts 8 from each quant value
    return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);
#endif
}

#define VDR_Q4_1_Q8_1_MMVQ 4
#define VDR_Q4_1_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm4, const half2 & ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = __dp4a(vi0, u[2*i+0], sumi);
        sumi = __dp4a(vi1, u[2*i+1], sumi);
    }

    const float2 tmp = __half22float2(__hmul2(dm4, ds8));
    const float d4d8 = tmp.x;
    const float m4s8 = tmp.y;

    // scale second part of sum by QI8_1/(vdr * QR4_1) to compensate for multiple threads adding it
    return sumi * d4d8 + m4s8 / (QI8_1 / (vdr * QR4_1));
#endif
}

#define VDR_Q5_0_Q8_1_MMVQ 2
#define VDR_Q5_0_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_0_q8_1_impl(
    const int * vl, const int * vh, const int * u, const float & d5, const half2 & ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = __dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = __dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

    const float2 ds8f = __half22float2(ds8);

    // second part effectively subtracts 16 from each quant value
    return d5 * (sumi * ds8f.x - (16*vdr/QI5_0) * ds8f.y);
#endif
}


#define VDR_Q5_1_Q8_1_MMVQ 2
#define VDR_Q5_1_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_1_q8_1_impl(
    const int * vl, const int * vh, const int * u, const half2 & dm5, const half2 & ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = __dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = __dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

    const float2 tmp = __half22float2(__hmul2(dm5, ds8));
    const float d5d8 = tmp.x;
    const float m5s8 = tmp.y;

    // scale second part of sum by QI5_1 / vdr to compensate for multiple threads adding it
    return sumi*d5d8 + m5s8 / (QI5_1 / vdr);
#endif
}

#define VDR_Q8_0_Q8_1_MMVQ 4
#define VDR_Q8_0_Q8_1_MMQ 8

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_0_q8_1_impl(
    const int * v, const int * u, const float & d8_0, const float & d8_1) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = __dp4a(v[i], u[i], sumi);
    }
    return d8_0*d8_1 * sumi;
#endif
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm8, const half2 & ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = __dp4a(v[i], u[i], sumi);
    }

    const float2 tmp = __half22float2(__hmul2(dm8, ds8));
    const float d8d8 = tmp.x;
    const float m8s8 = tmp.y;

    // scale second part of sum by QI8_1/ vdr to compensate for multiple threads adding it
    return sumi*d8d8 + m8s8 / (QI8_1 / vdr);
#endif
}

#define VDR_Q2_K_Q8_1_MMVQ 1
#define VDR_Q2_K_Q8_1_MMQ  2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmvq(
    const int & v, const int * __restrict__ u, const uint8_t * __restrict__ scales,
    const half2 & dm2, const float * __restrict__ d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = scales[2*i];

        const int vi = (v >> (2*i)) & 0x03030303;

        sumf_d += d8[i] * (__dp4a(vi, u[i], 0) * (sc & 0xF)); // SIMD dot product

        // fill int with 4x m
        int m = sc >> 4;
        m |= m <<  8;
        m |= m << 16;
        sumf_m += d8[i] * __dp4a(m, u[i], 0); // multiply constant q2_K part with sum of q8_1 values
    }

    const float2 dm2f = __half22float2(dm2);

    return dm2f.x*sumf_d - dm2f.y*sumf_m;
#endif
}

static __device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ scales,
    const half2 & dm2, const float & d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    int sumi_d = 0;
    int sumi_m = 0;

#pragma unroll
    for (int i0 = 0; i0 < QI8_1; i0 += QI8_1/2) {
        int sumi_d_sc = 0;

        const int sc = scales[i0 / (QI8_1/2)];

        // fill int with 4x m
        int m = sc >> 4;
        m |= m <<  8;
        m |= m << 16;

#pragma unroll
        for (int i = i0; i < i0 + QI8_1/2; ++i) {
            sumi_d_sc = __dp4a(v[i], u[i], sumi_d_sc); // SIMD dot product
            sumi_m    = __dp4a(m,    u[i], sumi_m); // multiply sum of q8_1 values with m
        }

        sumi_d += sumi_d_sc * (sc & 0xF);
    }

    const float2 dm2f = __half22float2(dm2);

    return d8 * (dm2f.x*sumi_d - dm2f.y*sumi_m);
#endif
}

#define VDR_Q3_K_Q8_1_MMVQ 1
#define VDR_Q3_K_Q8_1_MMQ  2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmvq(
    const int & vl, const int & vh, const int * __restrict__ u, const uint8_t * __restrict__ scales,
    const int & scale_offset, const float & d3, const float * __restrict__ d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2*i;

        const int isc_low = isc % (QK_K/32);
        const int sc_shift_low = 4 * (isc / (QK_K/32));
        const int sc_low  = (scales[isc_low] >> sc_shift_low) & 0xF;

        const int isc_high = isc % (QK_K/64);
        const int sc_shift_high = 2 * (isc / (QK_K/64));
        const int sc_high = ((scales[(QK_K/32) + isc_high] >> sc_shift_high) & 3) << 4;

        const int sc = (sc_low | sc_high) - 32;

        const int vil = (vl >> (2*i)) & 0x03030303;

        const int vih = ((vh >> i) << 2) & 0x04040404;

        const int vi = __vsubss4(vil, vih);

        sumf += d8[i] * (__dp4a(vi, u[i], 0) * sc); // SIMD dot product
    }

    return d3 * sumf;
#endif
}

static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const int8_t * __restrict__ scales,
    const float & d3, const float & d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    int sumi = 0;

#pragma unroll
    for (int i0 = 0; i0 < QR3_K*VDR_Q3_K_Q8_1_MMQ; i0 += QI8_1/2) {
        int sumi_sc = 0;

        for (int i = i0; i < i0 + QI8_1/2; ++i) {
            sumi_sc = __dp4a(v[i], u[i], sumi_sc); // SIMD dot product
        }

        sumi += sumi_sc * scales[i0 / (QI8_1/2)];
    }

    return d3*d8 * sumi;
#endif
}

#define VDR_Q4_K_Q8_1_MMVQ 2
#define VDR_Q4_K_Q8_1_MMQ  8

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const float * __restrict__ d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;

        const int dot1 = __dp4a(v1i, u[2*i+1], __dp4a(v0i, u[2*i+0], 0)); // SIMD dot product
        const int dot2 = __dp4a(0x01010101, u[2*i+1], __dp4a(0x01010101, u[2*i+0], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);  // multiply constant part of q4_K with sum of q8_1 values
    }

    const float2 dm4f = __half22float2(dm4);
    return dm4f.x*sumf_d - dm4f.y*sumf_m;
#endif
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const half2 * __restrict__ ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K*VDR_Q4_K_Q8_1_MMQ/QI8_1; ++i) {
        int sumi_d = 0;

#pragma unroll
        for (int j = 0; j < QI8_1; ++j) {
            sumi_d = __dp4a((v[j] >> (4*i)) & 0x0F0F0F0F, u[i*QI8_1 + j], sumi_d); // SIMD dot product
        }

        const float2 ds8f = __half22float2(ds8[i]);

        sumf_d += ds8f.x * (sc[i] * sumi_d);
        sumf_m += ds8f.y *   m[i]; // sum of q8_1 block * q4_K min val
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
#endif
}

#define VDR_Q5_K_Q8_1_MMVQ 2
#define VDR_Q5_K_Q8_1_MMQ  8

static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm5, const float * __restrict__ d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;

        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;

        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;

        const int dot1 = __dp4a(v0i, u[2*i+0], __dp4a(v1i, u[2*i+1], 0)); // SIMD dot product
        const int dot2 = __dp4a(0x01010101, u[2*i+0], __dp4a(0x01010101, u[2*i+1], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }

    const float2 dm5f = __half22float2(dm5);
    return dm5f.x*sumf_d - dm5f.y*sumf_m;
#endif
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const half2 * __restrict__ ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR5_K*VDR_Q5_K_Q8_1_MMQ/QI8_1; ++i) {
        int sumi_d = 0;

#pragma unroll
        for (int j = 0; j < QI8_1; ++j) {
            sumi_d = __dp4a(v[i*QI8_1 + j], u[i*QI8_1 + j], sumi_d); // SIMD dot product
        }

        const float2 ds8f = __half22float2(ds8[i]);

        sumf_d += ds8f.x * (sc[i] * sumi_d);
        sumf_m += ds8f.y *   m[i]; // sum of q8_1 block * q4_K min val
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
#endif
}

#define VDR_Q6_K_Q8_1_MMVQ 1
#define VDR_Q6_K_Q8_1_MMQ  8

#if defined(USE_ROCM)
// Q6 bytes are in [0, 63]. Set each high bit to prevent cross-byte
// borrows, then flip it back to recover the signed values in [-32, 31].
static __device__ __forceinline__ int gguf_q6_psub32(int x) {
    return (int)(((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}
#endif

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(
    const int & vl, const int & vh, const int * __restrict__ u, const int8_t * __restrict__ scales,
    const float & d, const float * __restrict__ d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4*i];
        const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
#if defined(__gfx906__)
        const int vi = gguf_q6_psub32(vil | vih);
#else
        const int vi = __vsubss4(vil | vih, 0x20202020);
#endif

        sumf += d8[i] * (__dp4a(vi, u[i], 0) * sc); // SIMD dot product
    }

    return d*sumf;
#endif
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const int8_t * __restrict__ sc,
    const float & d6, const float * __restrict__ d8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    float sumf_d = 0.0f;

#pragma unroll
    for (int i0 = 0; i0 < VDR_Q6_K_Q8_1_MMQ; i0 += 4) {
        int2 sumi_d = {0, 0}; // 2 q6_K scales per q8_1 scale

#pragma unroll
        for (int i = i0; i < i0 + 2; ++i) {
            sumi_d.x = __dp4a(v[2*i+0], u[2*i+0], sumi_d.x); // SIMD dot product
            sumi_d.x = __dp4a(v[2*i+1], u[2*i+1], sumi_d.x); // SIMD dot product

            sumi_d.y = __dp4a(v[2*i+4], u[2*i+4], sumi_d.y); // SIMD dot product
            sumi_d.y = __dp4a(v[2*i+5], u[2*i+5], sumi_d.y); // SIMD dot product
        }

        sumf_d += d8[i0/4] * (sc[i0/2+0]*sumi_d.x + sc[i0/2+1]*sumi_d.y);
    }

    return d6 * sumf_d;
#endif
}

// Q2_0 (group 64): one f16 scale per 64-weight block and four 2-bit codes per
// payload byte (w = d*(code-1)); each iqs chunk of 16 weights covers half of a
// 32-value q8_1 block. VDR 1 keeps four lanes per weight block.
#define VDR_Q2_0_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_q2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q2_0 * bq2_0 = (const block_q2_0 *) vbq;

    const int v = get_int_from_uint8(bq2_0->qs, iqs);

    const block_q8_1 * bq8 = bq8_1 + (iqs >> 1);
    const int u[4] = {
        get_int_from_int8_aligned(bq8->qs, (iqs & 1)*4 + 0),
        get_int_from_int8_aligned(bq8->qs, (iqs & 1)*4 + 1),
        get_int_from_int8_aligned(bq8->qs, (iqs & 1)*4 + 2),
        get_int_from_int8_aligned(bq8->qs, (iqs & 1)*4 + 3),
    };

    int sumi = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
        const int code = (v >> (2*w)) & 3;
        const int q8 = (int8_t)((u[w >> 2] >> (8*(w & 3))) & 0xFF);
        sumi += (code - 1) * q8;
    }

    const float d8 = __half2float(__low2half(bq8->ds));
    return __half2float(bq2_0->d) * d8 * sumi;
}

static __device__ __forceinline__ float vec_dot_q4_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq;

    int v[VDR_Q4_0_Q8_1_MMVQ];
    int u[2*VDR_Q4_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        v[i]     = get_int_from_uint8(bq4_0->qs, iqs + i);
        u[2*i+0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI4_0);
    }

    return vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMVQ>(v, u, __half2float(bq4_0->d), bq8_1->ds);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q4_0(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int  tile_x_qs[mmq_y * (WARP_SIZE_GGUF)       + mmq_y];
    __shared__ float tile_x_d[mmq_y * (WARP_SIZE_GGUF/QI4_0) + mmq_y/QI4_0];
    *x_ql = tile_x_qs;
    *x_dm = (half2 *) tile_x_d;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q4_0(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & blocks_left) {
    const int kbx  = k / QI4_0;
    const int kqsx = k % QI4_0;

    const block_q4_0 * bx0 = (const block_q4_0 *) vx;
    float * x_dmf = (float *) x_dm;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) {
            i = min(i, i_max);
        }
        if (kbx < blocks_left) {
            const block_q4_0 * bxi = bx0 + i*blocks_per_row + kbx;
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = get_int_from_uint8(bxi->qs, kqsx);
        } else {
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = 0;
        }
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI4_0;
    const int kbxd = k % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI4_0) {
        int i = i0 + i_offset * QI4_0 + k / blocks_per_tile_x_row;
        if (need_check) {
            i = min(i, i_max);
        }
        if (kbxd < blocks_left) {
            const block_q4_0 * bxi = bx0 + i*blocks_per_row + kbxd;
            x_dmf[i * (WARP_SIZE_GGUF/QI4_0) + i / QI4_0 + kbxd] = __half2float(bxi->d);
        } else {
            x_dmf[i * (WARP_SIZE_GGUF/QI4_0) + i / QI4_0 + kbxd] = 0.0f;
        }
    }
}

static __device__ __forceinline__ float vec_dot_q4_0_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_qh; (void)x_sc;

    const int kyqs = k % (QI8_1/2) + QI8_1 * (k / (QI8_1/2));
    const float * x_dmf = (const float *) x_dm;

    int u[2*VDR_Q4_0_Q8_1_MMQ];

#pragma unroll
    for (int l = 0; l < VDR_Q4_0_Q8_1_MMQ; ++l) {
        u[2*l+0] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l)         % WARP_SIZE_GGUF];
        u[2*l+1] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l + QI4_0) % WARP_SIZE_GGUF];
    }

    return vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMQ>
        (&x_ql[i * (WARP_SIZE_GGUF + 1) + k], u, x_dmf[i * (WARP_SIZE_GGUF/QI4_0) + i/QI4_0 + k/QI4_0],
         y_ds[j * (WARP_SIZE_GGUF/QI8_1) + (2*k/QI8_1) % (WARP_SIZE_GGUF/QI8_1)]);
}

// Q2_0 (GGML type 42) grouped MMQ. Four ints per 64-weight block; the 16
// codes in an int are byte-major (code 4b+s lives in byte b, bit 2s), so the
// tile keeps raw ints and the dot product transposes each int into four
// bit-plane ints: plane s, byte b holds code 4s+b, which are exactly the four
// int8 of y lanes 4*(k%8)+s. One mul_mat call consumes a single source int
// (16 codes -> 8 dp4a); weights are d*(code-1), so the code dot product also
// subtracts the raw int8 sums.
#define VDR_Q2_0_Q8_1_MMQ 1
#define QI2_0_MMQ 4 // ints per block for the tile geometry (not QI2_0)

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q2_0(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int  tile_x_qs[mmq_y * (WARP_SIZE_GGUF)       + mmq_y];
    __shared__ float tile_x_d[mmq_y * (WARP_SIZE_GGUF/QI2_0_MMQ) + mmq_y/QI2_0_MMQ];
    *x_ql = tile_x_qs;
    *x_dm = (half2 *) tile_x_d;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q2_0(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & blocks_left) {
    const int kbx  = k / QI2_0_MMQ;
    const int kqsx = k % QI2_0_MMQ;

    const block_q2_0 * bx0 = (const block_q2_0 *) vx;
    float * x_dmf = (float *) x_dm;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) {
            i = min(i, i_max);
        }
        if (kbx < blocks_left) {
            const block_q2_0 * bxi = bx0 + i*blocks_per_row + kbx;
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = get_int_from_uint8(bxi->qs, kqsx);
        } else {
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = 0;
        }
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI2_0_MMQ;
    const int kbxd = k % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI2_0_MMQ) {
        int i = i0 + i_offset * QI2_0_MMQ + k / blocks_per_tile_x_row;
        if (need_check) {
            i = min(i, i_max);
        }
        if (kbxd < blocks_left) {
            const block_q2_0 * bxi = bx0 + i*blocks_per_row + kbxd;
            x_dmf[i * (WARP_SIZE_GGUF/QI2_0_MMQ) + i / QI2_0_MMQ + kbxd] = __half2float(bxi->d);
        } else {
            x_dmf[i * (WARP_SIZE_GGUF/QI2_0_MMQ) + i / QI2_0_MMQ + kbxd] = 0.0f;
        }
    }
}

static __device__ __forceinline__ float vec_dot_q2_0_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_qh; (void)x_sc;

    const float * x_dmf = (const float *) x_dm;
    const float * y_df  = (const float *) y_ds;

    const int v = x_ql[i * (WARP_SIZE_GGUF + 1) + k];
    const float d = x_dmf[i * (WARP_SIZE_GGUF/QI2_0_MMQ) + i / QI2_0_MMQ + k / QI2_0_MMQ];

    const int index_y = j * WARP_SIZE_GGUF + (4*k) % WARP_SIZE_GGUF;

    int sumi = 0;
    int sumq = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int vs =
            (((v >> (8*s +  0)) & 0x03) <<  0) |
            (((v >> (8*s +  2)) & 0x03) <<  8) |
            (((v >> (8*s +  4)) & 0x03) << 16) |
            (((v >> (8*s +  6)) & 0x03) << 24);
        sumi = __dp4a(vs, y_qs[index_y + s], sumi);
        sumq = __dp4a(0x01010101, y_qs[index_y + s], sumq);
    }

    const float d8 = y_df[index_y / QI8_1];
    return d * d8 * (sumi - sumq);
}

static __device__ __forceinline__ float vec_dot_q4_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q4_1 * bq4_1 = (const block_q4_1 *) vbq;

    int v[VDR_Q4_1_Q8_1_MMVQ];
    int u[2*VDR_Q4_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        v[i]    = get_int_from_uint8_aligned(bq4_1->qs, iqs + i);
        u[2*i+0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI4_1);
    }

    return vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v, u, bq4_1->dm, bq8_1->ds);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q4_1(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_qs[mmq_y * (WARP_SIZE_GGUF) +     + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI4_1) + mmq_y/QI4_1];
    *x_ql = tile_x_qs;
    *x_dm = tile_x_dm;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q4_1(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & blocks_left) {
    const int kbx  = k / QI4_1;
    const int kqsx = k % QI4_1;

    const block_q4_1 * bx0 = (const block_q4_1 *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) {
            i = min(i, i_max);
        }
        if (kbx < blocks_left) {
            const block_q4_1 * bxi = bx0 + i*blocks_per_row + kbx;
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = get_int_from_uint8_aligned(bxi->qs, kqsx);
        } else {
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = 0;
        }
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI4_1;
    const int kbxd = k % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI4_1) {
        int i = i0 + i_offset * QI4_1 + k / blocks_per_tile_x_row;
        if (need_check) {
            i = min(i, i_max);
        }
        if (kbxd < blocks_left) {
            const block_q4_1 * bxi = bx0 + i*blocks_per_row + kbxd;
            x_dm[i * (WARP_SIZE_GGUF/QI4_1) + i / QI4_1 + kbxd] = bxi->dm;
        } else {
            x_dm[i * (WARP_SIZE_GGUF/QI4_1) + i / QI4_1 + kbxd] = __floats2half2_rn(0.0f, 0.0f);
        }
    }
}

static __device__ __forceinline__ float vec_dot_q4_1_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    const int kyqs = k % (QI8_1/2) + QI8_1 * (k / (QI8_1/2));

    int u[2*VDR_Q4_1_Q8_1_MMQ];

#pragma unroll
    for (int l = 0; l < VDR_Q4_1_Q8_1_MMQ; ++l) {
        u[2*l+0] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l)         % WARP_SIZE_GGUF];
        u[2*l+1] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l + QI4_1) % WARP_SIZE_GGUF];
    }

    return vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMQ>
        (&x_ql[i * (WARP_SIZE_GGUF + 1) + k], u, x_dm[i * (WARP_SIZE_GGUF/QI4_1) + i/QI4_1 + k/QI4_1],
         y_ds[j * (WARP_SIZE_GGUF/QI8_1) + (2*k/QI8_1) % (WARP_SIZE_GGUF/QI8_1)]);
}

static __device__ __forceinline__ float vec_dot_q5_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q5_0 * bq5_0 = (const block_q5_0 *) vbq;

    int vl[VDR_Q5_0_Q8_1_MMVQ];
    int vh[VDR_Q5_0_Q8_1_MMVQ];
    int  u[2*VDR_Q5_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_from_uint8(bq5_0->qs, iqs + i);
        vh[i]    = get_int_from_uint8(bq5_0->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI5_0);
    }

    return vec_dot_q5_0_q8_1_impl<VDR_Q5_0_Q8_1_MMVQ>(vl, vh, u, __half2float(bq5_0->d), bq8_1->ds);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q5_0(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int  tile_x_ql[mmq_y * (2*WARP_SIZE_GGUF)     + mmq_y];
    __shared__ float tile_x_d[mmq_y * (WARP_SIZE_GGUF/QI5_0) + mmq_y/QI5_0];

    *x_ql = tile_x_ql;
    *x_dm = (half2 *) tile_x_d;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q5_0(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & blocks_left) {
    const int kbx  = k / QI5_0;
    const int kqsx = k % QI5_0;

    const block_q5_0 * bx0 = (const block_q5_0 *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }
        if (kbx < blocks_left) {
            const block_q5_0 * bxi = bx0 + i*blocks_per_row + kbx;
            const int ql = get_int_from_uint8(bxi->qs, kqsx);
            const int qh = get_int_from_uint8(bxi->qh, 0) >> (4 * (k % QI5_0));

            int qs0 = (ql >>  0)   & 0x0F0F0F0F;
            qs0    |= (qh <<  4)   & 0x00000010;  // 0 ->  4
            qs0    |= (qh << 11)   & 0x00001000;  // 1 -> 12
            qs0    |= (qh << 18)   & 0x00100000;  // 2 -> 20
            qs0    |= (qh << 25)   & 0x10000000;  // 3 -> 28
            qs0     = __vsubss4(qs0, 0x10101010); // subtract 16

            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+0] = qs0;

            int qs1 = (ql >>  4)   & 0x0F0F0F0F;
            qs1    |= (qh >> 12)   & 0x00000010;  // 16 ->  4
            qs1    |= (qh >>  5)   & 0x00001000;  // 17 -> 12
            qs1    |= (qh <<  2)   & 0x00100000;  // 18 -> 20
            qs1    |= (qh <<  9)   & 0x10000000;  // 19 -> 28
            qs1     = __vsubss4(qs1, 0x10101010); // subtract 16

            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+1] = qs1;
        } else {
            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+0] = 0;
            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+1] = 0;
        }
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI5_0;
    const int kbxd = k % blocks_per_tile_x_row;
    float * x_dmf = (float *) x_dm;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI5_0) {
        int i = i0 + i_offset * QI5_0 + k / blocks_per_tile_x_row;

        if (need_check) {
            i = min(i, i_max);
        }

        if (kbxd < blocks_left) {
            const block_q5_0 * bxi = bx0 + i*blocks_per_row + kbxd;
            x_dmf[i * (WARP_SIZE_GGUF/QI5_0) + i / QI5_0 + kbxd] = __half2float(bxi->d);
        } else {
            x_dmf[i * (WARP_SIZE_GGUF/QI5_0) + i / QI5_0 + kbxd] = 0.0f;
        }
    }
}

static __device__ __forceinline__ float vec_dot_q5_0_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    const int kyqs = k % (QI8_1/2) + QI8_1 * (k / (QI8_1/2));
    const int index_bx = i * (WARP_SIZE_GGUF/QI5_0) + i/QI5_0 + k/QI5_0;
    const float * x_dmf = (const float *) x_dm;
    const float * y_df  = (const float *) y_ds;

    int u[2*VDR_Q5_0_Q8_1_MMQ];

#pragma unroll
    for (int l = 0; l < VDR_Q5_0_Q8_1_MMQ; ++l) {
        u[2*l+0] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l)         % WARP_SIZE_GGUF];
        u[2*l+1] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l + QI5_0) % WARP_SIZE_GGUF];
    }

    return vec_dot_q8_0_q8_1_impl<QR5_0*VDR_Q5_0_Q8_1_MMQ>
        (&x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2 * k], u, x_dmf[index_bx], y_df[j * (WARP_SIZE_GGUF/QI8_1) + (2*k/QI8_1) % (WARP_SIZE_GGUF/QI8_1)]);
}

static __device__ __forceinline__ float vec_dot_q5_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q5_1 * bq5_1 = (const block_q5_1 *) vbq;

    int vl[VDR_Q5_1_Q8_1_MMVQ];
    int vh[VDR_Q5_1_Q8_1_MMVQ];
    int  u[2*VDR_Q5_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
        vl[i]   = get_int_from_uint8_aligned(bq5_1->qs, iqs + i);
        vh[i]   = get_int_from_uint8_aligned(bq5_1->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI5_1);
    }

    return vec_dot_q5_1_q8_1_impl<VDR_Q5_1_Q8_1_MMVQ>(vl, vh, u, bq5_1->dm, bq8_1->ds);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q5_1(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (2*WARP_SIZE_GGUF)     + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI5_1) + mmq_y/QI5_1];

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q5_1(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & blocks_left) {
    const int kbx  = k / QI5_1;
    const int kqsx = k % QI5_1;

    const block_q5_1 * bx0 = (const block_q5_1 *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }

        if (kbx < blocks_left) {
            const block_q5_1 * bxi = bx0 + i*blocks_per_row + kbx;

            const int ql = get_int_from_uint8_aligned(bxi->qs, kqsx);
            const int qh = get_int_from_uint8_aligned(bxi->qh, 0) >> (4 * (k % QI5_1));

            int qs0 = (ql >>  0) & 0x0F0F0F0F;
            qs0    |= (qh <<  4) & 0x00000010; // 0 ->  4
            qs0    |= (qh << 11) & 0x00001000; // 1 -> 12
            qs0    |= (qh << 18) & 0x00100000; // 2 -> 20
            qs0    |= (qh << 25) & 0x10000000; // 3 -> 28

            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+0] = qs0;

            int qs1 = (ql >>  4) & 0x0F0F0F0F;
            qs1    |= (qh >> 12) & 0x00000010; // 16 ->  4
            qs1    |= (qh >>  5) & 0x00001000; // 17 -> 12
            qs1    |= (qh <<  2) & 0x00100000; // 18 -> 20
            qs1    |= (qh <<  9) & 0x10000000; // 19 -> 28

            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+1] = qs1;
        } else {
            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+0] = 0;
            x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2*k+1] = 0;
        }
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI5_1;
    const int kbxd = k % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI5_1) {
        int i = i0 + i_offset * QI5_1 + k / blocks_per_tile_x_row;

        if (need_check) {
            i = min(i, i_max);
        }

        if (kbxd < blocks_left) {
            const block_q5_1 * bxi = bx0 + i*blocks_per_row + kbxd;

            x_dm[i * (WARP_SIZE_GGUF/QI5_1) + i / QI5_1 + kbxd] = bxi->dm;
        } else {
            x_dm[i * (WARP_SIZE_GGUF/QI5_1) + i / QI5_1 + kbxd] = __floats2half2_rn(0.0f, 0.0f);
        }
    }
}

static __device__ __forceinline__ float vec_dot_q5_1_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    const int kyqs = k % (QI8_1/2) + QI8_1 * (k / (QI8_1/2));
    const int index_bx = i * (WARP_SIZE_GGUF/QI5_1) + + i/QI5_1 + k/QI5_1;

    int u[2*VDR_Q5_1_Q8_1_MMQ];

#pragma unroll
    for (int l = 0; l < VDR_Q5_1_Q8_1_MMQ; ++l) {
        u[2*l+0] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l)         % WARP_SIZE_GGUF];
        u[2*l+1] = y_qs[j * WARP_SIZE_GGUF + (kyqs + l + QI5_1) % WARP_SIZE_GGUF];
    }

    return vec_dot_q8_1_q8_1_impl<QR5_1*VDR_Q5_1_Q8_1_MMQ>
        (&x_ql[i * (2*WARP_SIZE_GGUF + 1) + 2 * k], u, x_dm[index_bx], y_ds[j * (WARP_SIZE_GGUF/QI8_1) + (2*k/QI8_1) % (WARP_SIZE_GGUF/QI8_1)]);
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq;

    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_from_int8(bq8_0->qs, iqs + i);
        u[i] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
    }

    return vec_dot_q8_0_q8_1_impl<VDR_Q8_0_Q8_1_MMVQ>(v, u, __half2float(bq8_0->d), __low2float(bq8_1->ds));
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q8_0(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int  tile_x_qs[mmq_y * (WARP_SIZE_GGUF)       + mmq_y];
    __shared__ float tile_x_d[mmq_y * (WARP_SIZE_GGUF/QI8_0) + mmq_y/QI8_0];

    *x_ql = tile_x_qs;
    *x_dm = (half2 *) tile_x_d;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q8_0(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & blocks_left) {
    const int kbx = k / QI8_0;
    const int kqsx = k % QI8_0;
    float * x_dmf = (float *) x_dm;
    const block_q8_0 * bx0 = (const block_q8_0 *) vx;

    if (kbx < blocks_left) {
#pragma unroll
        for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
            int i = i0 + i_offset;
            if (need_check) i = min(i, i_max);
            const block_q8_0 * bxi = bx0 + i * blocks_per_row + kbx;
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = get_int_from_int8(bxi->qs, kqsx);
        }
    } else {
#pragma unroll
        for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
            int i = i0 + i_offset;
            if (need_check) i = min(i, i_max);
            x_ql[i * (WARP_SIZE_GGUF + 1) + k] = 0;
        }
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI8_0;
    const int kbxd = k % blocks_per_tile_x_row;
    if (kbxd < blocks_left) {
#pragma unroll
        for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI8_0) {
            int i = i0 + i_offset * QI8_0 + k / blocks_per_tile_x_row;
            if (need_check) i = min(i, i_max);
            const block_q8_0 * bxi = bx0 + i * blocks_per_row + kbxd;
            x_dmf[i * (WARP_SIZE_GGUF/QI8_0) + i/QI8_0 + kbxd] = __half2float(bxi->d);
        }
    } else {
#pragma unroll
        for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI8_0) {
            int i = i0 + i_offset * QI8_0 + k / blocks_per_tile_x_row;
            if (need_check) i = min(i, i_max);
            x_dmf[i * (WARP_SIZE_GGUF/QI8_0) + i/QI8_0 + kbxd] = 0.0f;
        }
    }
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    const float * x_dmf = (const float *) x_dm;
    const float * y_df  = (const float *) y_ds;

    return vec_dot_q8_0_q8_1_impl<VDR_Q8_0_Q8_1_MMQ>
        (&x_ql[i * (WARP_SIZE_GGUF + 1) + k], &y_qs[j * WARP_SIZE_GGUF + k], x_dmf[i * (WARP_SIZE_GGUF/QI8_0) + i/QI8_0 + k/QI8_0],
         y_df[j * (WARP_SIZE_GGUF/QI8_1) + k/QI8_1]);
}

static __device__ __forceinline__ float vec_dot_q2_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q2_K * bq2_K = (const block_q2_K *) vbq;

    const int bq8_offset = QR2_K * (iqs / QI8_1);
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);

    const uint8_t * scales = bq2_K->scales + scale_offset;

    const int v = get_int_from_uint8_aligned(bq2_K->qs, iqs);
    int    u[QR2_K];
    float d8[QR2_K];

#pragma unroll
    for (int i = 0; i < QR2_K; ++ i) {
        u[i]  = get_int_from_int8_aligned(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, bq2_K->dm, d8);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q2_K(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (WARP_SIZE_GGUF)       + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI2_K) + mmq_y/QI2_K];
    __shared__ int   tile_x_sc[mmq_y * (WARP_SIZE_GGUF/4)     + mmq_y/4];

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_sc = tile_x_sc;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q2_K(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    const int kbx  = k / QI2_K;
    const int kqsx = k % QI2_K;

    const block_q2_K * bx0 = (const block_q2_K *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }
        const block_q2_K * bxi = bx0 + i*blocks_per_row + kbx;
        x_ql[i * (WARP_SIZE_GGUF + 1) + k] = get_int_from_uint8_aligned(bxi->qs, kqsx);
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI2_K;
    const int kbxd = k % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI2_K) {
        int i = (i0 + i_offset * QI2_K + k / blocks_per_tile_x_row) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }
        const block_q2_K * bxi = bx0 + i*blocks_per_row + kbxd;
        x_dm[i * (WARP_SIZE_GGUF/QI2_K) + i / QI2_K + kbxd] = bxi->dm;
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 4) {
        int i = i0 + i_offset * 4 + k / (WARP_SIZE_GGUF/4);

        if (need_check) {
            i = min(i, i_max);
        }
        const block_q2_K * bxi = bx0 + i*blocks_per_row + (k % (WARP_SIZE_GGUF/4)) / (QI2_K/4);
        x_sc[i * (WARP_SIZE_GGUF/4) + i / 4 + k % (WARP_SIZE_GGUF/4)] = get_int_from_uint8_aligned(bxi->scales, k % (QI2_K/4));
    }
}

static __device__ __forceinline__ float vec_dot_q2_K_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    const int kbx = k / QI2_K;
    const int ky  = (k % QI2_K) * QR2_K;
    const float * y_df = (const float *) y_ds;

    int v[QR2_K*VDR_Q2_K_Q8_1_MMQ];

    const int kqsx = i * (WARP_SIZE_GGUF + 1) + kbx*QI2_K + (QI2_K/2) * (ky/(2*QI2_K)) + ky % (QI2_K/2);
    const int shift = 2 * ((ky % (2*QI2_K)) / (QI2_K/2));

#pragma unroll
    for (int l = 0; l < QR2_K*VDR_Q2_K_Q8_1_MMQ; ++l) {
        v[l] = (x_ql[kqsx + l] >> shift) & 0x03030303;
    }

    const uint8_t * scales = ((const uint8_t *) &x_sc[i * (WARP_SIZE_GGUF/4) + i/4 + kbx*4]) + ky/4;

    const int index_y = j * WARP_SIZE_GGUF + (QR2_K*k) % WARP_SIZE_GGUF;
    return vec_dot_q2_K_q8_1_impl_mmq(v, &y_qs[index_y], scales, x_dm[i * (WARP_SIZE_GGUF/QI2_K) + i/QI2_K + kbx], y_df[index_y/QI8_1]);
}

static __device__ __forceinline__ float vec_dot_q3_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q3_K * bq3_K = (const block_q3_K *) vbq;

    const int bq8_offset = QR3_K * (iqs / (QI3_K/2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);

    const float d = __half2float(bq3_K->d);

    const int vl = get_int_from_uint8(bq3_K->qs, iqs);

    // invert the mask with ~ so that a 0/1 results in 4/0 being subtracted
    const int vh = ~get_int_from_uint8(bq3_K->hmask, iqs % (QI3_K/2)) >> bq8_offset;

    int    u[QR3_K];
    float d8[QR3_K];

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        u[i]  = get_int_from_int8_aligned(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q3_K_q8_1_impl_mmvq(vl, vh, u, bq3_K->scales, scale_offset, d, d8);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q3_K(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (WARP_SIZE_GGUF)       + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI3_K) + mmq_y/QI3_K];
    __shared__ int   tile_x_qh[mmq_y * (WARP_SIZE_GGUF/2)     + mmq_y/2];
    __shared__ int   tile_x_sc[mmq_y * (WARP_SIZE_GGUF/4)     + mmq_y/4];

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_qh = tile_x_qh;
    *x_sc = tile_x_sc;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q3_K(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    const int kbx  = k / QI3_K;
    const int kqsx = k % QI3_K;

    const block_q3_K * bx0 = (const block_q3_K *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) {
            i = min(i, i_max);
        }
        const block_q3_K * bxi = bx0 + i*blocks_per_row + kbx;
        x_ql[i * (WARP_SIZE_GGUF + 1) + k] = get_int_from_uint8(bxi->qs, kqsx);
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI3_K;
    const int kbxd = k % blocks_per_tile_x_row;
    float * x_dmf = (float *) x_dm;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI3_K) {
        int i = (i0 + i_offset * QI3_K + k / blocks_per_tile_x_row) % mmq_y;
        if (need_check) {
            i = min(i, i_max);
        }
        const block_q3_K * bxi = bx0 + i*blocks_per_row + kbxd;
        x_dmf[i * (WARP_SIZE_GGUF/QI3_K) + i / QI3_K + kbxd] = __half2float(bxi->d);
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 2) {
        int i = i0 + i_offset * 2 + k / (WARP_SIZE_GGUF/2);
        if (need_check) {
            i = min(i, i_max);
        }
        const block_q3_K * bxi = bx0 + i*blocks_per_row + (k % (WARP_SIZE_GGUF/2)) / (QI3_K/2);
        // invert the mask with ~ so that a 0/1 results in 4/0 being subtracted
        x_qh[i * (WARP_SIZE_GGUF/2) + i / 2 + k % (WARP_SIZE_GGUF/2)] = ~get_int_from_uint8(bxi->hmask, k % (QI3_K/2));
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 4) {
        int i = i0 + i_offset * 4 + k / (WARP_SIZE_GGUF/4);
        if (need_check) {
            i = min(i, i_max);
        }
        const block_q3_K * bxi = bx0 + i*blocks_per_row + (k % (WARP_SIZE_GGUF/4)) / (QI3_K/4);

        const int ksc = k % (QI3_K/4);

        const int ksc_low = ksc % (QI3_K/8);
        const int shift_low = 4 * (ksc / (QI3_K/8));
        const int sc_low = (get_int_from_uint8(bxi->scales, ksc_low) >> shift_low) & 0x0F0F0F0F;

        const int ksc_high = QI3_K/8;
        const int shift_high = 2 * ksc;
        const int sc_high = ((get_int_from_uint8(bxi->scales, ksc_high) >> shift_high) << 4) & 0x30303030;

        const int sc = __vsubss4(sc_low | sc_high, 0x20202020);

        x_sc[i * (WARP_SIZE_GGUF/4) + i / 4 + k % (WARP_SIZE_GGUF/4)] = sc;
    }
}

static __device__ __forceinline__ float vec_dot_q3_K_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {

    const int kbx  = k / QI3_K;
    const int ky  = (k % QI3_K) * QR3_K;
    const float * x_dmf = (const float *) x_dm;
    const float * y_df  = (const float *) y_ds;

    const int8_t * scales = ((const int8_t *) (x_sc + i * (WARP_SIZE_GGUF/4) + i/4 + kbx*4)) + ky/4;

    int v[QR3_K*VDR_Q3_K_Q8_1_MMQ];

#pragma unroll
    for (int l = 0; l < QR3_K*VDR_Q3_K_Q8_1_MMQ; ++l) {
        const int kqsx = i * (WARP_SIZE_GGUF + 1) + kbx*QI3_K + (QI3_K/2) * (ky/(2*QI3_K)) + ky % (QI3_K/2);
        const int shift = 2 * ((ky % 32) / 8);
        const int vll = (x_ql[kqsx + l] >> shift) & 0x03030303;

        const int vh = x_qh[i * (WARP_SIZE_GGUF/2) + i/2 + kbx * (QI3_K/2) + (ky+l)%8] >> ((ky+l) / 8);
        const int vlh = (vh << 2) & 0x04040404;

        v[l] = __vsubss4(vll, vlh);
    }

    const int index_y = j * WARP_SIZE_GGUF + (k*QR3_K) % WARP_SIZE_GGUF;
    return vec_dot_q3_K_q8_1_impl_mmq(v, &y_qs[index_y], scales, x_dmf[i * (WARP_SIZE_GGUF/QI3_K) + i/QI3_K + kbx], y_df[index_y/QI8_1]);
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    const block_q4_K * bq4_K = (const block_q4_K *) vbq;

    int    v[2];
    int    u[2*QR4_K];
    float d8[QR4_K];

    // iqs is in 0,2..30. bq8_offset = iqs/4 -> bq8_offset = 0, 2, 4, 6
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));

    // iqs = 0....3 -> bq8_offset = 0, want q4_offset = 0, 4, 8, 12
    // iqs = 4....7 -> bq8_offset = 2, want q4_offset = 32, 36, 40, 44
    // iqs = 8...11 -> bq8_offset = 4, want q4_offset = 64, 68, 72, 76
    // iqs = 12..15 -> bq8_offset = 6, want q4_offset = 96, 100, 104, 108

    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[4];

    const uint16_t * scales = (const uint16_t *)bq4_K->scales;
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q4_K(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (WARP_SIZE_GGUF)       + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI4_K) + mmq_y/QI4_K];
    __shared__ int   tile_x_sc[mmq_y * (WARP_SIZE_GGUF/8)     + mmq_y/8];

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_sc = tile_x_sc;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q4_K(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    const int kbx  = k / QI4_K; // == 0 if QK_K == 256
    const int kqsx = k % QI4_K; // == k if QK_K == 256

    const block_q4_K * bx0 = (const block_q4_K *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }
        const block_q4_K * bxi = bx0 + i*blocks_per_row + kbx;
        x_ql[i * (WARP_SIZE_GGUF + 1) + k] = get_int_from_uint8_aligned(bxi->qs, kqsx);
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI4_K; // == 1 if QK_K == 256
    const int kbxd = k % blocks_per_tile_x_row;          // == 0 if QK_K == 256

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI4_K) {
        int i = (i0 + i_offset * QI4_K + k / blocks_per_tile_x_row) % mmq_y;
        if (need_check) {
            i = min(i, i_max);
        }
        const block_q4_K * bxi = bx0 + i*blocks_per_row + kbxd;
        x_dm[i * (WARP_SIZE_GGUF/QI4_K) + i / QI4_K + kbxd] = bxi->dm;
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = (i0 + i_offset * 8 + k / (WARP_SIZE_GGUF/8)) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q4_K * bxi = bx0 + i*blocks_per_row + (k % (WARP_SIZE_GGUF/8)) / (QI4_K/8);

        const int * scales = (const int *) bxi->scales;

        const int ksc = k % (WARP_SIZE_GGUF/8);
        // scale arrangement after the following two lines: sc0,...,sc3, sc4,...,sc7, m0,...,m3, m4,...,m8
        int scales8 = (scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F; // lower 4 bits
        scales8    |= (scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030; // upper 2 bits

        x_sc[i * (WARP_SIZE_GGUF/8) + i / 8 + ksc] = scales8;
    }
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_qh;

    const uint8_t * sc = ((const uint8_t *) &x_sc[i * (WARP_SIZE_GGUF/8) + i/8 + k/16]) + 2*((k % 16) / 8);

    const int index_y = j * WARP_SIZE_GGUF + (QR4_K*k) % WARP_SIZE_GGUF;
    return vec_dot_q4_K_q8_1_impl_mmq(&x_ql[i * (WARP_SIZE_GGUF + 1) + k], &y_qs[index_y], sc, sc+8,
                                      x_dm[i * (WARP_SIZE_GGUF/QI4_K) + i/QI4_K], &y_ds[index_y/QI8_1]);
}

// gfx906 plane-split variant of the q4_K MMQ path: the stock loader keeps
// both 4-bit planes packed in the x_ql words, so every __dp4a inside the
// vec_dot re-applies `(v >> 4*i) & 0x0F0F0F0F` for each of the
// mmq_x/nwarps output columns. Splitting the planes once at load time (the
// structure the q5_K loader already uses) makes the inner dot plain __dp4a
// calls. Identical integer math and accumulation order, so outputs are
// bitwise-identical to the packed path.

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q4_K_split(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (2*WARP_SIZE_GGUF)     + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI4_K) + mmq_y/QI4_K];
    __shared__ int   tile_x_sc[mmq_y * (WARP_SIZE_GGUF/8)     + mmq_y/8];

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_sc = tile_x_sc;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q4_K_split(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    const int kbx  = k / QI4_K; // == 0 if QK_K == 256
    const int kqsx = k % QI4_K; // == k if QK_K == 256

    const block_q4_K * bx0 = (const block_q4_K *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }
        const block_q4_K * bxi = bx0 + i*blocks_per_row + kbx;
        const int ky = QR4_K*kqsx;

        const int ql = get_int_from_uint8_aligned(bxi->qs, kqsx);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int kq0 = ky - ky % (QI4_K/2) + k % (QI4_K/4) + 0;
        const int kq1 = ky - ky % (QI4_K/2) + k % (QI4_K/4) + (QI4_K/4);

        x_ql[i * (2*WARP_SIZE_GGUF + 1) + kq0] = ql0;
        x_ql[i * (2*WARP_SIZE_GGUF + 1) + kq1] = ql1;
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI4_K; // == 1 if QK_K == 256
    const int kbxd = k % blocks_per_tile_x_row;          // == 0 if QK_K == 256

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI4_K) {
        int i = (i0 + i_offset * QI4_K + k / blocks_per_tile_x_row) % mmq_y;
        if (need_check) {
            i = min(i, i_max);
        }
        const block_q4_K * bxi = bx0 + i*blocks_per_row + kbxd;
        x_dm[i * (WARP_SIZE_GGUF/QI4_K) + i / QI4_K + kbxd] = bxi->dm;
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = (i0 + i_offset * 8 + k / (WARP_SIZE_GGUF/8)) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q4_K * bxi = bx0 + i*blocks_per_row + (k % (WARP_SIZE_GGUF/8)) / (QI4_K/8);

        const int * scales = (const int *) bxi->scales;

        const int ksc = k % (WARP_SIZE_GGUF/8);
        // scale arrangement after the following two lines: sc0,...,sc3, sc4,...,sc7, m0,...,m3, m4,...,m8
        int scales8 = (scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F; // lower 4 bits
        scales8    |= (scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030; // upper 2 bits

        x_sc[i * (WARP_SIZE_GGUF/8) + i / 8 + ksc] = scales8;
    }
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_mmq_split(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const half2 * __restrict__ ds8) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K*VDR_Q4_K_Q8_1_MMQ/QI8_1; ++i) {
        int sumi_d = 0;

#pragma unroll
        for (int j = 0; j < QI8_1; ++j) {
            sumi_d = __dp4a(v[i*QI8_1 + j], u[i*QI8_1 + j], sumi_d); // SIMD dot product
        }

        const float2 ds8f = __half22float2(ds8[i]);

        sumf_d += ds8f.x * (sc[i] * sumi_d);
        sumf_m += ds8f.y *   m[i]; // sum of q8_1 block * q4_K min val
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
#endif
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_mul_mat_split(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_qh;

    const uint8_t * sc = ((const uint8_t *) &x_sc[i * (WARP_SIZE_GGUF/8) + i/8 + k/16]) + 2 * ((k % 16) / 8);

    const int index_x = i * (QR4_K*WARP_SIZE_GGUF + 1) +  QR4_K*k;
    const int index_y = j * WARP_SIZE_GGUF             + (QR4_K*k) % WARP_SIZE_GGUF;
    return vec_dot_q4_K_q8_1_impl_mmq_split(&x_ql[index_x], &y_qs[index_y], sc, sc+8,
                                            x_dm[i * (WARP_SIZE_GGUF/QI4_K) + i/QI4_K], &y_ds[index_y/QI8_1]);
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q5_K * bq5_K = (const block_q5_K *) vbq;

    int   vl[2];
    int   vh[2];
    int    u[2*QR5_K];
    float d8[QR5_K];

    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));

    vl[0] = ql[0];
    vl[1] = ql[4];

    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t * scales = (const uint16_t *)bq5_K->scales;
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q5_K(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (2*WARP_SIZE_GGUF)     + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI5_K) + mmq_y/QI5_K];
    __shared__ int   tile_x_sc[mmq_y * (WARP_SIZE_GGUF/8)     + mmq_y/8];

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_sc = tile_x_sc;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q5_K(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    const int kbx  = k / QI5_K; // == 0 if QK_K == 256
    const int kqsx = k % QI5_K; // == k if QK_K == 256

    const block_q5_K * bx0 = (const block_q5_K *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q5_K * bxi = bx0 + i*blocks_per_row + kbx;
        const int ky = QR5_K*kqsx;

        const int ql = get_int_from_uint8_aligned(bxi->qs, kqsx);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_from_uint8_aligned(bxi->qh, kqsx % (QI5_K/4));
        const int qh0 = ((qh >> (2 * (kqsx / (QI5_K/4)) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (kqsx / (QI5_K/4)) + 1)) << 4) & 0x10101010;

        const int kq0 = ky - ky % (QI5_K/2) + k % (QI5_K/4) + 0;
        const int kq1 = ky - ky % (QI5_K/2) + k % (QI5_K/4) + (QI5_K/4);

        x_ql[i * (2*WARP_SIZE_GGUF + 1) + kq0] = ql0 | qh0;
        x_ql[i * (2*WARP_SIZE_GGUF + 1) + kq1] = ql1 | qh1;
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI5_K; // == 1 if QK_K == 256
    const int kbxd = k % blocks_per_tile_x_row;          // == 0 if QK_K == 256

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI5_K) {
        int i = (i0 + i_offset * QI5_K + k / blocks_per_tile_x_row) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q5_K * bxi = bx0 + i*blocks_per_row + kbxd;
        x_dm[i * (WARP_SIZE_GGUF/QI5_K) + i / QI5_K + kbxd] = bxi->dm;
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = (i0 + i_offset * 8 + k / (WARP_SIZE_GGUF/8)) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q5_K * bxi = bx0 + i*blocks_per_row + (k % (WARP_SIZE_GGUF/8)) / (QI5_K/8);

        const int * scales = (const int *) bxi->scales;

        const int ksc = k % (WARP_SIZE_GGUF/8);

        // scale arrangement after the following two lines: sc0,...,sc3, sc4,...,sc7, m0,...,m3, m4,...,m8
        int scales8 = (scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F; // lower 4 bits
        scales8    |= (scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030; // upper 2 bits

        x_sc[i * (WARP_SIZE_GGUF/8) + i / 8 + ksc] = scales8;
    }
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    const uint8_t * sc = ((const uint8_t *) &x_sc[i * (WARP_SIZE_GGUF/8) + i/8 + k/16]) + 2 * ((k % 16) / 8);

    const int index_x = i * (QR5_K*WARP_SIZE_GGUF + 1) +  QR5_K*k;
    const int index_y = j * WARP_SIZE_GGUF             + (QR5_K*k) % WARP_SIZE_GGUF;
    return vec_dot_q5_K_q8_1_impl_mmq(&x_ql[index_x], &y_qs[index_y], sc, sc+8,
                                      x_dm[i * (WARP_SIZE_GGUF/QI5_K) + i/QI5_K], &y_ds[index_y/QI8_1]);
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q6_K * bq6_K = (const block_q6_K *) vbq;

    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    const int vl = get_int_from_uint8(bq6_K->ql, iqs);
    const int vh = get_int_from_uint8(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;

    const int8_t * scales = bq6_K->scales + scale_offset;

    int    u[QR6_K];
    float d8[QR6_K];

#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i]  = get_int_from_int8_aligned(bq8_1[bq8_offset + 2*i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2*i].ds);
    }

    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, __half2float(bq6_K->d), d8);
}

// ---------------------------------------------------------------------------
// Weight-prepare split for combined multi-vector MMVQ kernels.
//
// vec_dot_*_q8_1 above unpacks the weight block (nibble/6-bit extraction,
// scale extraction) on every call, so when one thread block combines 2-4
// activation vectors that weight-side ALU is re-executed per vector. The
// helpers below run the weight-side work once per (weight block, iqs) and
// leave only the q8_1 activation loads plus the dp4a chain per vector. The
// arithmetic and accumulation order mirror vec_dot_*_q8_1 exactly, so
// results are bit-identical to the single-vector path.
// ---------------------------------------------------------------------------

struct MmvqWeightQ4K {
    int v0i[QR4_K];
    int v1i[QR4_K];
    int sc[QR4_K];
    int m[QR4_K];
    float2 dm;
};

static __device__ __forceinline__ void mmvq_prepare_q4_K(
    const block_q4_K * __restrict__ bq, const int & iqs, MmvqWeightQ4K & w) {
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));

    const int * q4 = (const int *)(bq->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int v0 = q4[0];
    const int v1 = q4[4];

    const uint16_t * scales = (const uint16_t *)bq->scales;
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc8 = (const uint8_t *)aux;
    const uint8_t * m8  = sc8 + 2;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        w.v0i[i] = (v0 >> (4*i)) & 0x0F0F0F0F;
        w.v1i[i] = (v1 >> (4*i)) & 0x0F0F0F0F;
        w.sc[i]  = sc8[i];
        w.m[i]   = m8[i];
    }
    w.dm = __half22float2(bq->dm);
}

// y_block must point at the vec's i-th QK_K/QK8_1 q8_1 group, i.e.
// &y[vec*(q8_blocks_per_vec) + i*(QK_K/QK8_1)]; the bq8_offset stride is
// applied inside, matching vec_dot_q4_K_q8_1(&x[..], &y[iby], iqs).
static __device__ __forceinline__ float mmvq_dot_q4_K(
    const MmvqWeightQ4K & w, const block_q8_1 * __restrict__ y_block,
    const int & iqs) {
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    int u[2*QR4_K];
    float d8[QR4_K];
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = y_block + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int dot1 = __dp4a(w.v1i[i], u[2*i+1], __dp4a(w.v0i[i], u[2*i+0], 0));
        const int dot2 = __dp4a(0x01010101, u[2*i+1], __dp4a(0x01010101, u[2*i+0], 0));
        sumf_d += d8[i] * (dot1 * w.sc[i]);
        sumf_m += d8[i] * (dot2 * w.m[i]);
    }
    return w.dm.x*sumf_d - w.dm.y*sumf_m;
}

struct MmvqWeightQ5K {
    int v0i[QR5_K];
    int v1i[QR5_K];
    int sc[QR5_K];
    int m[QR5_K];
    float2 dm;
};

static __device__ __forceinline__ void mmvq_prepare_q5_K(
    const block_q5_K * __restrict__ bq, const int & iqs, MmvqWeightQ5K & w) {
    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));

    const int * ql = (const int *)(bq->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq->qh + 4 * ((iqs/2)%4));
    const int vl0 = ql[0];
    const int vl1 = ql[4];
    const int vh0 = qh[0] >> bq8_offset;
    const int vh1 = qh[4] >> bq8_offset;

    const uint16_t * scales = (const uint16_t *)bq->scales;
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc8 = (const uint8_t *)aux;
    const uint8_t * m8  = sc8 + 2;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        w.v0i[i] = ((vl0 >> (4*i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
        w.v1i[i] = ((vl1 >> (4*i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
        w.sc[i]  = sc8[i];
        w.m[i]   = m8[i];
    }
    w.dm = __half22float2(bq->dm);
}

static __device__ __forceinline__ float mmvq_dot_q5_K(
    const MmvqWeightQ5K & w, const block_q8_1 * __restrict__ y_block,
    const int & iqs) {
    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    int u[2*QR5_K];
    float d8[QR5_K];
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1 * bq8i = y_block + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int dot1 = __dp4a(w.v0i[i], u[2*i+0], __dp4a(w.v1i[i], u[2*i+1], 0));
        const int dot2 = __dp4a(0x01010101, u[2*i+0], __dp4a(0x01010101, u[2*i+1], 0));
        sumf_d += d8[i] * (dot1 * w.sc[i]);
        sumf_m += d8[i] * (dot2 * w.m[i]);
    }
    return w.dm.x*sumf_d - w.dm.y*sumf_m;
}

struct MmvqWeightQ6K {
    int vi[QR6_K];
    int sc[QR6_K];
    float d;
};

static __device__ __forceinline__ void mmvq_prepare_q6_K(
    const block_q6_K * __restrict__ bq, const int & iqs, MmvqWeightQ6K & w) {
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    const int vl = get_int_from_uint8(bq->ql, iqs);
    const int vh = get_int_from_uint8(bq->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;
    const int8_t * scales = bq->scales + scale_offset;

#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
        w.vi[i] = __vsubss4(vil | vih, 0x20202020);
        w.sc[i] = scales[4*i];
    }
    w.d = __half2float(bq->d);
}

static __device__ __forceinline__ float mmvq_dot_q6_K(
    const MmvqWeightQ6K & w, const block_q8_1 * __restrict__ y_block,
    const int & iqs) {
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    int u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i]  = get_int_from_int8_aligned(y_block[bq8_offset + 2*i].qs, iqs % QI8_1);
        d8[i] = __low2float(y_block[bq8_offset + 2*i].ds);
    }
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        sumf += d8[i] * (__dp4a(w.vi[i], u[i], 0) * w.sc[i]);
    }
    return w.d*sumf;
}

template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_q6_K(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (2*WARP_SIZE_GGUF)     + mmq_y];
    __shared__ half2 tile_x_dm[mmq_y * (WARP_SIZE_GGUF/QI6_K) + mmq_y/QI6_K];
    __shared__ int   tile_x_sc[mmq_y * (WARP_SIZE_GGUF/8)     + mmq_y/8];

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_sc = tile_x_sc;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q6_K(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    const int kbx  = k / QI6_K; // == 0 if QK_K == 256
    const int kqsx = k % QI6_K; // == k if QK_K == 256

    const block_q6_K * bx0 = (const block_q6_K *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = bx0 + i*blocks_per_row + kbx;
        const int ky = QR6_K*kqsx;

        const int ql = get_int_from_uint8(bxi->ql, kqsx);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_from_uint8(bxi->qh, (QI6_K/4) * (kqsx / (QI6_K/2)) + kqsx % (QI6_K/4));
        const int qh0 = ((qh >> (2 * ((kqsx % (QI6_K/2)) / (QI6_K/4)))) << 4) & 0x30303030;
        const int qh1 =  (qh >> (2 * ((kqsx % (QI6_K/2)) / (QI6_K/4))))       & 0x30303030;

        const int kq0 = ky - ky % QI6_K + k % (QI6_K/2) + 0;
        const int kq1 = ky - ky % QI6_K + k % (QI6_K/2) + (QI6_K/2);

        x_ql[i * (2*WARP_SIZE_GGUF + 1) + kq0] = __vsubss4(ql0 | qh0, 0x20202020);
        x_ql[i * (2*WARP_SIZE_GGUF + 1) + kq1] = __vsubss4(ql1 | qh1, 0x20202020);
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI6_K; // == 1 if QK_K == 256
    const int kbxd = k % blocks_per_tile_x_row;          // == 0 if QK_K == 256
    float * x_dmf = (float *) x_dm;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI6_K) {
        int i = (i0 + i_offset * QI6_K + k / blocks_per_tile_x_row) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = bx0 + i*blocks_per_row + kbxd;

        x_dmf[i * (WARP_SIZE_GGUF/QI6_K) + i / QI6_K + kbxd] = __half2float(bxi->d);
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = (i0 + i_offset * 8 + k / (WARP_SIZE_GGUF/8)) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = bx0 + i*blocks_per_row + (k % (WARP_SIZE_GGUF/8)) / 4;

        x_sc[i * (WARP_SIZE_GGUF/8) + i / 8 + k % (WARP_SIZE_GGUF/8)] = get_int_from_int8(bxi->scales, k % (QI6_K/8));
    }
}

// Planar-repack variant of load_tiles_q6_K: identical tile contents, but the
// weight bytes come from the four-plane layout produced by
// ggml_planar_pack_q6_k (ql | qh | scales | d). Extended signature so the
// loader can derive the plane bases (it needs the tensor row count, which the
// original pointer-per-tile calling convention does not carry).
template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q6_K_planar(
    const void * __restrict__ vx, const int & nrows_x, const int & row_x_0, const int & ib0,
    int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row) {
    const int kbx  = k / QI6_K; // == 0 if QK_K == 256
    const int kqsx = k % QI6_K; // == k if QK_K == 256

    const uint8_t * qlb = (const uint8_t *) vx;
    const uint8_t * qhb = qlb + (size_t)nrows_x * blocks_per_row * 128;
    const uint8_t * scb = qhb + (size_t)nrows_x * blocks_per_row * 64;
    const half   * db  = (const half *)(scb + (size_t)nrows_x * blocks_per_row * 16);

    // strength-reduced form of the row loop: the superblock index advances
    // linearly, so the plane pointers are carried as increments instead of
    // being recomputed with 64-bit multiplies (the MMQ tile loader is
    // arithmetic-bound enough for that to matter on gfx906)
    const size_t sb0   = (size_t)(row_x_0 + i_offset)*blocks_per_row + ib0 + kbx;
    const size_t sb_stp = (size_t)nwarps*blocks_per_row;
#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        const int i = i0 + i_offset;
        const size_t sb = need_check
            ? (size_t)(row_x_0 + min(i, i_max))*blocks_per_row + ib0 + kbx
            : sb0 + (size_t)(i0/nwarps)*nwarps*blocks_per_row;
        const int ky = QR6_K*kqsx;

        const int ql = *(const int *)(qlb + sb*128 + 4*kqsx);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = *(const int *)(qhb + sb*64 + 4*((QI6_K/4) * (kqsx / (QI6_K/2)) + kqsx % (QI6_K/4)));
        const int qh0 = ((qh >> (2 * ((kqsx % (QI6_K/2)) / (QI6_K/4)))) << 4) & 0x30303030;
        const int qh1 =  (qh >> (2 * ((kqsx % (QI6_K/2)) / (QI6_K/4))))       & 0x30303030;

        const int kq0 = ky - ky % QI6_K + k % (QI6_K/2) + 0;
        const int kq1 = ky - ky % QI6_K + k % (QI6_K/2) + (QI6_K/2);

        const int ii = need_check ? min(i, i_max) : i;
        x_ql[ii * (2*WARP_SIZE_GGUF + 1) + kq0] = __vsubss4(ql0 | qh0, 0x20202020);
        x_ql[ii * (2*WARP_SIZE_GGUF + 1) + kq1] = __vsubss4(ql1 | qh1, 0x20202020);
    }
    (void)sb_stp;

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI6_K; // == 1 if QK_K == 256
    const int kbxd = k % blocks_per_tile_x_row;          // == 0 if QK_K == 256
    float * x_dmf = (float *) x_dm;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI6_K) {
        int i = (i0 + i_offset * QI6_K + k / blocks_per_tile_x_row) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const size_t sb = (size_t)(row_x_0 + i)*blocks_per_row + ib0 + kbxd;

        x_dmf[i * (WARP_SIZE_GGUF/QI6_K) + i / QI6_K + kbxd] = __half2float(db[sb]);
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = (i0 + i_offset * 8 + k / (WARP_SIZE_GGUF/8)) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const size_t sb = (size_t)(row_x_0 + i)*blocks_per_row + ib0 + (k % (WARP_SIZE_GGUF/8)) / 4;

        x_sc[i * (WARP_SIZE_GGUF/8) + i / 8 + k % (WARP_SIZE_GGUF/8)] =
            *(const int *)(scb + sb*16 + 4*(k % (QI6_K/8)));
    }
}

// Plane-split q4_K MMQ loader (companion of load_tiles_q4_K_split): identical
// tile contents, addresses rebased onto the (ql | scales | dm) planes.
template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q4_K_split_planar(
    const void * __restrict__ vx, const int & nrows_x, const int & row_x_0, const int & ib0,
    int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row) {
    const int kbx  = k / QI4_K; // == 0 if QK_K == 256
    const int kqsx = k % QI4_K;

    const uint8_t * qlb = (const uint8_t *) vx;
    const uint8_t * scb = qlb + (size_t)nrows_x * blocks_per_row * 128;
    const half2  * dmb = (const half2 *)(scb + (size_t)nrows_x * blocks_per_row * 12);

    const size_t sb0 = (size_t)(row_x_0 + i_offset)*blocks_per_row + ib0 + kbx;
#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        const int i = i0 + i_offset;
        const size_t sb = need_check
            ? (size_t)(row_x_0 + min(i, i_max))*blocks_per_row + ib0 + kbx
            : sb0 + (size_t)(i0/nwarps)*nwarps*blocks_per_row;
        const int ky = QR4_K*kqsx;

        const int ql = *(const int *)(qlb + sb*128 + 4*kqsx);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int kq0 = ky - ky % (QI4_K/2) + k % (QI4_K/4) + 0;
        const int kq1 = ky - ky % (QI4_K/2) + k % (QI4_K/4) + (QI4_K/4);

        const int ii = need_check ? min(i, i_max) : i;
        x_ql[ii * (2*WARP_SIZE_GGUF + 1) + kq0] = ql0;
        x_ql[ii * (2*WARP_SIZE_GGUF + 1) + kq1] = ql1;
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI4_K; // == 1 if QK_K == 256
    const int kbxd = k % blocks_per_tile_x_row;          // == 0 if QK_K == 256

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI4_K) {
        int i = (i0 + i_offset * QI4_K + k / blocks_per_tile_x_row) % mmq_y;
        if (need_check) {
            i = min(i, i_max);
        }

        const size_t sb = (size_t)(row_x_0 + i)*blocks_per_row + ib0 + kbxd;

        x_dm[i * (WARP_SIZE_GGUF/QI4_K) + i / QI4_K + kbxd] = dmb[sb];
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = (i0 + i_offset * 8 + k / (WARP_SIZE_GGUF/8)) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const size_t sb = (size_t)(row_x_0 + i)*blocks_per_row + ib0 + (k % (WARP_SIZE_GGUF/8)) / (QI4_K/8);

        const int * scales = (const int *)(scb + sb*12);
        // the ksc=6,7 lanes of the unpack below read a 4th int past the
        // 12-byte scale array; in the original layout those bytes are the
        // block's qs[0..3], so fetch them from the ql plane to stay identical
        const int s4[4] = {scales[0], scales[1], scales[2],
                           *(const int *)(qlb + sb*128)};

        const int ksc = k % (WARP_SIZE_GGUF/8);
        // scale arrangement after the following two lines: sc0,...,sc3, sc4,...,sc7, m0,...,m3, m4,...,m8
        int scales8 = (s4[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F; // lower 4 bits
        scales8    |= (s4[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030; // upper 2 bits

        x_sc[i * (WARP_SIZE_GGUF/8) + i / 8 + ksc] = scales8;
    }
    (void)x_qh;
}

// q5_K MMQ loader onto the (ql | qh | scales | dm) planes; tile contents are
// identical to load_tiles_q5_K.
template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q5_K_planar(
    const void * __restrict__ vx, const int & nrows_x, const int & row_x_0, const int & ib0,
    int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row) {
    const int kbx  = k / QI5_K; // == 0 if QK_K == 256
    const int kqsx = k % QI5_K;

    const uint8_t * qlb = (const uint8_t *) vx;
    const uint8_t * qhb = qlb + (size_t)nrows_x * blocks_per_row * 128;
    const uint8_t * scb = qhb + (size_t)nrows_x * blocks_per_row * 32;
    const half2  * dmb = (const half2 *)(scb + (size_t)nrows_x * blocks_per_row * 12);

    const size_t sb0 = (size_t)(row_x_0 + i_offset)*blocks_per_row + ib0 + kbx;
#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        const int i = i0 + i_offset;
        const size_t sb = need_check
            ? (size_t)(row_x_0 + min(i, i_max))*blocks_per_row + ib0 + kbx
            : sb0 + (size_t)(i0/nwarps)*nwarps*blocks_per_row;
        const int ky = QR5_K*kqsx;

        const int ql = *(const int *)(qlb + sb*128 + 4*kqsx);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = *(const int *)(qhb + sb*32 + 4*(kqsx % (QI5_K/4)));
        const int qh0 = ((qh >> (2 * (kqsx / (QI5_K/4)) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (kqsx / (QI5_K/4)) + 1)) << 4) & 0x10101010;

        const int kq0 = ky - ky % (QI5_K/2) + k % (QI5_K/4) + 0;
        const int kq1 = ky - ky % (QI5_K/2) + k % (QI5_K/4) + (QI5_K/4);

        const int ii = need_check ? min(i, i_max) : i;
        x_ql[ii * (2*WARP_SIZE_GGUF + 1) + kq0] = ql0 | qh0;
        x_ql[ii * (2*WARP_SIZE_GGUF + 1) + kq1] = ql1 | qh1;
    }

    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI5_K; // == 1 if QK_K == 256
    const int kbxd = k % blocks_per_tile_x_row;          // == 0 if QK_K == 256

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI5_K) {
        int i = (i0 + i_offset * QI5_K + k / blocks_per_tile_x_row) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const size_t sb = (size_t)(row_x_0 + i)*blocks_per_row + ib0 + kbxd;

        x_dm[i * (WARP_SIZE_GGUF/QI5_K) + i / QI5_K + kbxd] = dmb[sb];
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = (i0 + i_offset * 8 + k / (WARP_SIZE_GGUF/8)) % mmq_y;

        if (need_check) {
            i = min(i, i_max);
        }

        const size_t sb = (size_t)(row_x_0 + i)*blocks_per_row + ib0 + (k % (WARP_SIZE_GGUF/8)) / (QI5_K/8);

        const int * scales = (const int *)(scb + sb*12);
        // the ksc=6,7 lanes of the unpack below read a 4th int past the
        // 12-byte scale array; in the original layout those bytes are the
        // block's qh[0..3], so fetch them from the qh plane to stay identical
        const int s4[4] = {scales[0], scales[1], scales[2],
                           *(const int *)(qhb + sb*32)};

        const int ksc = k % (WARP_SIZE_GGUF/8);
        // scale arrangement after the following two lines: sc0,...,sc3, sc4,...,sc7, m0,...,m3, m4,...,m8
        int scales8 = (s4[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F; // lower 4 bits
        scales8    |= (s4[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030; // upper 2 bits

        x_sc[i * (WARP_SIZE_GGUF/8) + i / 8 + ksc] = scales8;
    }
    (void)x_qh;
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    const float * x_dmf = (const float *) x_dm;
    const float * y_df  = (const float *) y_ds;

    const int8_t * sc = ((const int8_t *) &x_sc[i * (WARP_SIZE_GGUF/8) + i/8 + k/8]);

    const int index_x = i * (QR6_K*WARP_SIZE_GGUF + 1) +  QR6_K*k;
    const int index_y = j * WARP_SIZE_GGUF             + (QR6_K*k) % WARP_SIZE_GGUF;
    return vec_dot_q6_K_q8_1_impl_mmq(&x_ql[index_x], &y_qs[index_y], sc, x_dmf[i * (WARP_SIZE_GGUF/QI6_K) + i/QI6_K], &y_df[index_y/QI8_1]);
}

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq;

    const int ib32 = iqs;
    const uint16_t * q2 = bq2->qs + 4*ib32;
    const uint8_t  * aux8 = (const uint8_t *)q2;
    const int8_t   * q8 = bq8_1[ib32].qs;
    uint32_t aux32 = q2[2] | (q2[3] << 16);
    int sumi = 0;
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
        const uint8_t  signs = ksigns_iq2xs[aux32 & 127];
        for (int j = 0; j < 8; ++j) {
            sumi += q8[j] * grid[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
        }
        q8 += 8;
        aux32 >>= 7;
    }
    const float d = __half2float(bq2->d) * (0.5f + aux32) * __half2float(bq8_1[ib32].ds.x) * 0.25f;
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq;

    const int ib32 = iqs;
    const uint16_t * q2 = bq2->qs + 4*ib32;
    const int8_t   * q8 = bq8_1[ib32].qs;
    const uint8_t ls1 = bq2->scales[ib32] & 0xf;
    const uint8_t ls2 = bq2->scales[ib32] >>  4;
    int sumi1 = 0;
    for (int l = 0; l < 2; ++l) {
        const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
        const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
        for (int j = 0; j < 8; ++j) {
            sumi1 += q8[j] * grid[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
        }
        q8 += 8;
    }
    int sumi2 = 0;
    for (int l = 2; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
        const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
        for (int j = 0; j < 8; ++j) {
            sumi2 += q8[j] * grid[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
        }
        q8 += 8;
    }
    const float d = __half2float(bq2->d) * __half2float(bq8_1[ib32].ds.x) * 0.25f;
    return d * ((0.5f + ls1) * sumi1 + (0.5f + ls2) * sumi2);
}

static __device__ __forceinline__ uint32_t iq_sign_positive_grid(
    uint32_t grid, uint32_t signs) {
#ifdef USE_ROCM
    // Place the four sign bits in the low bit of each byte. The grid
    // magnitudes are nonzero, so the per-byte negation cannot carry.
    const uint32_t bits = (signs * 0x00204081u) & 0x01010101u;
    return (grid ^ (bits * 0xffu)) + bits;
#else
    const uint32_t mask = __vcmpeq4((signs * 0x01010101u) & 0x08040201u, 0x08040201u);
    return __vsub4(grid ^ mask, mask);
#endif
}

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    const block_iq2_s * bq2 = (const block_iq2_s *) vbq;

    const int ib32 = iqs;
    const int8_t  * q8 = bq8_1[ib32].qs;
    const uint8_t * signs = bq2->qs + QK_K/8 + 4*ib32;
    const uint8_t ls1 = bq2->scales[ib32] & 0xf;
    const uint8_t ls2 = bq2->scales[ib32] >>  4;
    int sumi1 = 0;
    for (int l = 0; l < 2; ++l) {
        const uint32_t * grid = (const uint32_t *)(iq2s_grid + (bq2->qs[4*ib32+l] | ((bq2->qh[ib32] << (8-2*l)) & 0x300)));
        const int grid_l = iq_sign_positive_grid(grid[0], signs[l] & 0xf);
        const int grid_h = iq_sign_positive_grid(grid[1], signs[l] >> 4);
        sumi1 = __dp4a(grid_l, *((const int *)q8 + 0), sumi1);
        sumi1 = __dp4a(grid_h, *((const int *)q8 + 1), sumi1);
        q8 += 8;
    }
    int sumi2 = 0;
    for (int l = 2; l < 4; ++l) {
        const uint32_t * grid = (const uint32_t *)(iq2s_grid + (bq2->qs[4*ib32+l] | ((bq2->qh[ib32] << (8-2*l)) & 0x300)));
        const int grid_l = iq_sign_positive_grid(grid[0], signs[l] & 0xf);
        const int grid_h = iq_sign_positive_grid(grid[1], signs[l] >> 4);
        sumi2 = __dp4a(grid_l, *((const int *)q8 + 0), sumi2);
        sumi2 = __dp4a(grid_h, *((const int *)q8 + 1), sumi2);
        q8 += 8;
    }
    const float d = __half2float(bq2->d) * __low2float(bq8_1[ib32].ds) * 0.25f;
    return d * ((0.5f + ls1) * sumi1 + (0.5f + ls2) * sumi2);
#endif
}

template <int N>
static __device__ __forceinline__ void vec_dot_iq3_xxs_q8_1_rows(
    const block_iq3_xxs* weight, const block_q8_1* const (&y)[N], int iqs,
    float (&result)[N]) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    const uint8_t* q3 = weight->qs + 8 * iqs;
    const uint16_t* gas =
        reinterpret_cast<const uint16_t*>(weight->qs + QK_K / 4) + 2 * iqs;
    uint32_t signs_scale = gas[0] | (static_cast<uint32_t>(gas[1]) << 16);
    int sums[N] = {};
    for (int l = 0; l < 4; ++l) {
        const uint32_t* signs =
            reinterpret_cast<const uint32_t*>(ksigns64 + (signs_scale & 127));
        const int grid_l = __vsub4(iq3xxs_grid[q3[2 * l]] ^ signs[0], signs[0]);
        const int grid_h =
            __vsub4(iq3xxs_grid[q3[2 * l + 1]] ^ signs[1], signs[1]);
#pragma unroll
        for (int r = 0; r < N; ++r) {
            const int* q8 = reinterpret_cast<const int*>(y[r][iqs].qs) + 2 * l;
            sums[r] = __dp4a(grid_l, q8[0], sums[r]);
            sums[r] = __dp4a(grid_h, q8[1], sums[r]);
        }
        signs_scale >>= 7;
    }
    const float scale = __half2float(weight->d) * (0.5f + signs_scale);
#pragma unroll
    for (int r = 0; r < N; ++r) {
        const float d = scale * __low2float(y[r][iqs].ds) * 0.5f;
        result[r] = d * sums[r];
    }
#endif
}

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& iqs) {
    float result[1];
    vec_dot_iq3_xxs_q8_1_rows(
        static_cast<const block_iq3_xxs*>(vbq), {bq8_1}, iqs, result);
    return result[0];
}

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    const block_iq3_s * bq2 = (const block_iq3_s *) vbq;

    const int ib32 = iqs;
    const uint8_t  * qs = bq2->qs + 8*ib32;
    const int8_t   * q8 = bq8_1[ib32].qs;
    int sumi = 0;
    for (int l = 0; l < 4; ++l) {
        const uint32_t * grid1 = iq3xs_grid + (qs[2*l+0] | ((bq2->qh[ib32] << (8 - 2*l)) & 256));
        const uint32_t * grid2 = iq3xs_grid + (qs[2*l+1] | ((bq2->qh[ib32] << (7 - 2*l)) & 256));
        const uint8_t signs = bq2->signs[4*ib32+l];
        const int grid_l = iq_sign_positive_grid(grid1[0], signs & 0xf);
        const int grid_h = iq_sign_positive_grid(grid2[0], signs >> 4);
        sumi = __dp4a(grid_l, *((int *)q8+0), sumi);
        sumi = __dp4a(grid_h, *((int *)q8+1), sumi);
        q8 += 8;
    }
    const float d = __half2float(bq2->d) * (0.5f + ((bq2->scales[ib32/2] >> 4*(ib32%2)) & 0xf)) * __low2float(bq8_1[ib32].ds) * 0.5f;
    return d * sumi;
#endif
}

static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    const block_iq1_s * bq1 = (const block_iq1_s *) vbq;

    const int       qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq1->qh[iqs];

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi = __dp4a(grid0, u0, sumi);
        sumi = __dp4a(grid1, u1, sumi);
    }

    const float  d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float  delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    const float2 ds    = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x*sumi + ds.y*delta);
#endif
}

static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq;

    const int       qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    int   sumi[2] = {0};
    float sumf[2] = {0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2*iqs + l0/4] >> (4 * ((l0/2) % 2));

        const int grid = iq1s_grid_gpu[qs[l0/2] | ((qhl & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi[l0/4] = __dp4a(grid0, u0, sumi[l0/4]);
        sumi[l0/4] = __dp4a(grid1, u1, sumi[l0/4]);

        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
        int sumy = 0;
        sumy = __dp4a(u0, 0x01010101, sumy);
        sumy = __dp4a(u1, 0x01010101, sumy);
        sumf[l0/4] += delta*sumy;
    }

    const uint16_t * sc = (const uint16_t *) bq1->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);

    const int tmp = sc[iqs/2] >> (6*(iqs%2));
    const int sc0 = 2*((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2*((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
#endif
}

static __device__ __forceinline__ void get_int_from_table_16(const uint32_t & q4, const uint8_t * values,
        int & val1, int & val2) {

    uint32_t aux32; const uint8_t * q8 = (const uint8_t *)&aux32;
    aux32 = q4 & 0x0f0f0f0f;
    uint16_t v1 = values[q8[0]] | (values[q8[1]] << 8);
    uint16_t v2 = values[q8[2]] | (values[q8[3]] << 8);
    val1 = v1 | (v2 << 16);
    aux32 = (q4 >> 4) & 0x0f0f0f0f;
    v1 = values[q8[0]] | (values[q8[1]] << 8);
    v2 = values[q8[2]] | (values[q8[3]] << 8);
    val2 = v1 | (v2 << 16);
}

static __device__ __forceinline__ uint32_t lookup_iq4nl_values_gfx906(
        const uint32_t indices) {
#if defined(USE_ROCM) && defined(__gfx906__)
    constexpr uint32_t values_0_3   = 0xBFAD9881;
    constexpr uint32_t values_4_7   = 0xF6EADDCF;
    constexpr uint32_t values_8_11  = 0x26190D01;
    constexpr uint32_t values_12_15 = 0x71594535;

    const uint32_t dict_select = indices & 0x07070707;
    const uint32_t low_values =
        __builtin_amdgcn_perm(values_4_7, values_0_3, dict_select);
    const uint32_t high_values =
        __builtin_amdgcn_perm(values_12_15, values_8_11, dict_select);
    const uint32_t group_select =
        ((indices & 0x08080808) >> 1) | 0x03020100;
    return __builtin_amdgcn_perm(high_values, low_values, group_select);
#else
    return indices;
#endif
}

static __device__ __forceinline__ void get_int_from_iq4nl_table_16(
        const uint32_t & q4, const uint8_t * values, int & val1, int & val2) {
#if defined(USE_ROCM) && defined(__gfx906__)
    val1 = lookup_iq4nl_values_gfx906(q4 & 0x0F0F0F0F);
    val2 = lookup_iq4nl_values_gfx906((q4 >> 4) & 0x0F0F0F0F);
#else
    get_int_from_table_16(q4, values, val1, val2);
#endif
}

static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM

    const block_iq4_nl * bq = (const block_iq4_nl *) vbq;

    const uint16_t * q4 = (const uint16_t *)bq->qs + 2*iqs;
    const int32_t  * q8 = (const int32_t  *)bq8_1->qs + iqs;

    const uint8_t * values = (const uint8_t *)kvalues_iq4nl;

    int v1, v2;
    int sumi1 = 0, sumi2 = 0;
    for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
        const uint32_t aux = q4[2*l] | (q4[2*l+1] << 16);
        get_int_from_iq4nl_table_16(aux, values, v1, v2);
        sumi1 = __dp4a(v1, q8[l+0], sumi1);
        sumi2 = __dp4a(v2, q8[l+4], sumi2);
    }
    const float d = __half2float(bq->d) * __low2float(bq8_1->ds);
    return d * (sumi1 + sumi2);
#endif
}


#define VDR_IQ4_XS_Q8_1_MMQ 8

// value-word lookup for the iq4_xs/iq4_nl lattice: nibbles hold indices into
// kvalues_iq4nl; on gfx906 the 3-perm trick resolves them register-only,
// elsewhere a byte LUT is used
static __device__ __forceinline__ int iq4xs_lookup_word(const uint32_t nibbles) {
#if defined(USE_ROCM) && defined(__gfx906__)
    return lookup_iq4nl_values_gfx906(nibbles);
#else
    const uint8_t * values = (const uint8_t *)kvalues_iq4nl;
    int out;
    uint8_t * ob = (uint8_t *)&out;
    const uint8_t * nb = (const uint8_t *)&nibbles;
#pragma unroll
    for (int t = 0; t < 4; ++t) ob[t] = values[nb[t]];
    return out;
#endif
}

// MMQ tiles for iq4_xs. The payload word k (bytes 4k..4k+3 of the 128-byte
// block payload) dequantizes to TWO consecutive 4-weight words: the lo
// nibbles are weights 32*(k/4) + 4*(k%4) .. +3 and the hi nibbles the same
// +16 (see dequantize_block_iq4_xs), so after the lattice lookup both words
// are directly dp4a-able against consecutive q8_1 words. Tile layout per row:
//   x_ql[i*(2W+1) + m]       = lo-nibble value word of payload word m
//   x_ql[i*(2W+1) + W + m]   = hi-nibble value word of payload word m
//   x_sc (as float*)[i*8+g]  = d * (ls_g - 32) per 32-weight group
template <int mmq_y> static __device__ __forceinline__ void allocate_tiles_iq4_xs(int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * (2*WARP_SIZE_GGUF) + mmq_y];
    __shared__ int   tile_x_sc[mmq_y * 8];
    __shared__ half2 tile_x_dm[1];   // unused, satisfies the pointer contract

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_qh = nullptr;
    *x_sc = tile_x_sc;
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq4_xs(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm;
    (void)x_qh;

    const block_iq4_xs * bx0 = (const block_iq4_xs *) vx;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq4_xs * bxi = bx0 + i*blocks_per_row;   // kbx == 0: QI4_XS == WARP_SIZE
        const int pw = get_int_from_uint8(bxi->qs, k);
        x_ql[i * (2*WARP_SIZE_GGUF + 1) + k]                     = iq4xs_lookup_word(pw & 0x0F0F0F0F);
        x_ql[i * (2*WARP_SIZE_GGUF + 1) + WARP_SIZE_GGUF + k]   = iq4xs_lookup_word((pw >> 4) & 0x0F0F0F0F);
    }

    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;

        if (need_check) {
            i = min(i, i_max);
        }

        if (k < 8) {
            const block_iq4_xs * bxi = bx0 + i*blocks_per_row;
            const int ls = ((bxi->scales_l[k >> 1] >> (4*(k & 1))) & 0x0F)
                         | (((bxi->scales_h >> (2*k)) & 0x03) << 4);
            x_scf[i*8 + k] = __half2float(bxi->d) * (ls - 32);
        }
    }
}

static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_dm;
    (void)x_qh;

    const float * scf  = (const float *) x_sc;
    const float * y_df = (const float *) y_ds;   // need_sum == false: pre-cast ds.x

    const int * ql = &x_ql[i * (2*WARP_SIZE_GGUF + 1)];
    const int * yq = &y_qs[j * WARP_SIZE_GGUF];

    // payload words k..k+7; the slab-local offset (k & 15) is either 0 or 8
    int sumi[2] = {0, 0};
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int m  = k + l;                 // global payload word index in the block
        // quad (4 weights) covered by payload word m inside the 128-weight slab
        const int qa = ((k & 15) << 1) + l + 4*(l >> 2);
        const int s  = __dp4a(ql[WARP_SIZE_GGUF + m], yq[qa + 4],
                              __dp4a(ql[m], yq[qa], 0));
        sumi[l >> 2] += s;
    }

    const int ir = k >> 4;          // slab (0 or 1) within the 256-weight block
    const int g0 = 4*ir + ((k & 15) >> 2);
    const int d8 = ((k & 15) >> 2); // q8_1 block index within the 4-block slab

    return y_df[j*(WARP_SIZE_GGUF/QI8_1) + d8 + 0] * (scf[i*8 + g0 + 0] * (float)sumi[0])
         + y_df[j*(WARP_SIZE_GGUF/QI8_1) + d8 + 1] * (scf[i*8 + g0 + 1] * (float)sumi[1]);
}

// ---------------------------------------------------------------------------
// gfx906 MMQ tiles for the i-quant family (iq4_nl, iq2_xxs/xs/s, iq3_xxs/s,
// iq1_s/m). Same scheme as iq4_xs above: the loader resolves each 256-weight
// superblock ONCE into dp4a-ready value words (int word = 4 consecutive
// weights as int8) stored span-major, plus float scales in x_sc, so the
// vec_dot inner loop is a plain dp4a against the q8_1 activation words:
//   x_ql[i*(2W+1) + span*W + w]  = value word w (weights 4w..4w+3) of the
//                                  128-weight span `span` (0/1); W = 32
//   x_sc (as float*): type-dependent scale slots per row (see loaders)
// y tiles are span-local (the template reloads them per ir), so y word w
// always pairs with x_ql[... + span*W + w].
// iq1_m stores the raw iq1s grid word (both nibble planes) in x_ql instead
// and unpacks in the vec_dot: its 32 scale pairs (one per 8-weight grid word)
// would otherwise blow the LDS budget.

#define VDR_IQ_Q8_1_MMQ 8

// eight consecutive 32-weight iq4_nl blocks so the 256-weight template
// arithmetic indexes them as one unit (same total bytes, contiguous)
struct block_iq4_nl_x8 { block_iq4_nl b[8]; };

template <int mmq_y, int ql_stride, int sc_stride> static __device__ __forceinline__ void allocate_tiles_iq(
    int ** x_ql, half2 ** x_dm, int ** x_qh, int ** x_sc) {
    __shared__ int   tile_x_ql[mmq_y * ql_stride];
    __shared__ int   tile_x_sc[mmq_y * sc_stride];
    __shared__ half2 tile_x_dm[1];   // unused, satisfies the pointer contract

    *x_ql = tile_x_ql;
    *x_dm = tile_x_dm;
    *x_qh = nullptr;
    *x_sc = tile_x_sc;
}

// one scale per 32 weights (4 per span): iq4_nl, iq2_xxs, iq3_xxs, iq3_s
static __device__ __forceinline__ float vec_dot_iq_v4_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_dm; (void)x_qh;

    const float * y_df = (const float *) y_ds;
    const float * scf  = (const float *) x_sc;
    const int * ql = &x_ql[i * (2*WARP_SIZE_GGUF + 1) + (k >> 4)*WARP_SIZE_GGUF];
    const int * yq = &y_qs[j * WARP_SIZE_GGUF];
    const int w0 = 2*(k & 15);
    const int b0 = (k & 15) >> 2;   // q8 block base of this call within the span

    int sumi[2] = {0, 0};
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int w = w0 + 2*l;
        int & sum = sumi[l >> 2];
        sum = __dp4a(ql[w+1], yq[w+1], __dp4a(ql[w], yq[w], sum));
    }

    return y_df[j*(WARP_SIZE_GGUF/QI8_1) + b0 + 0] * (scf[i*8 + (k>>4)*4 + b0 + 0] * (float)sumi[0])
         + y_df[j*(WARP_SIZE_GGUF/QI8_1) + b0 + 1] * (scf[i*8 + (k>>4)*4 + b0 + 1] * (float)sumi[1]);
}

// one scale per 16 weights (8 per span): iq2_xs, iq2_s
static __device__ __forceinline__ float vec_dot_iq_v8_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_dm; (void)x_qh;

    const float * y_df = (const float *) y_ds;
    const float * scf  = (const float *) x_sc;
    const int * ql = &x_ql[i * (2*WARP_SIZE_GGUF + 1) + (k >> 4)*WARP_SIZE_GGUF];
    const int * yq = &y_qs[j * WARP_SIZE_GGUF];
    const int w0 = 2*(k & 15);
    const int b0 = (k & 15) >> 2;   // q8 block base of this call within the span

    // t = 2*block + half: 16 dp4a split at the 16-weight scale boundary
    int sumi[4] = {0, 0, 0, 0};
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int w = w0 + 2*l;
        int & sum = sumi[2*(l >> 2) + ((l >> 1) & 1)];
        sum = __dp4a(ql[w+1], yq[w+1], __dp4a(ql[w], yq[w], sum));
    }

    const float * row = scf + i*16 + (k >> 4)*8;
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int b = b0 + (t >> 1), h = t & 1;
        acc += y_df[j*(WARP_SIZE_GGUF/QI8_1) + b] * (row[2*b + h] * (float)sumi[t]);
    }
    return acc;
}

// iq1_s: one (scale, scale*delta) pair per 32 weights; the delta term needs
// the q8_1 block sum (ds.y), so these kernels run with need_sum=true and read
// the unsplit half2 scales. sumy via dp4a is NOT equivalent: ds.y carries the
// pre-quantization block sum like the MMVQ path.
static __device__ __forceinline__ float vec_dot_iq1_s_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_dm; (void)x_qh;

    const int * ql = &x_ql[i * (2*WARP_SIZE_GGUF + 1) + (k >> 4)*WARP_SIZE_GGUF];
    const int * yq = &y_qs[j * WARP_SIZE_GGUF];
    const int w0 = 2*(k & 15);
    const int b0 = (k & 15) >> 2;   // q8 block base of this call within the span

    int sumi[2] = {0, 0};
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int w = w0 + 2*l;
        sumi[l >> 2] += __dp4a(ql[w+1], yq[w+1], __dp4a(ql[w], yq[w], 0));
    }

    const float * row = (const float *) x_sc + i*16;
    float acc = 0.0f;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int g = (k >> 4)*4 + b0 + b;
        const half2 ds = y_ds[j*(WARP_SIZE_GGUF/QI8_1) + b0 + b];
        // row[2g] = d1q, row[2g+1] = d1q*delta: d1q*(ds.x*sumi + ds.y*delta)
        acc += __low2float(ds) * (row[2*g] * (float)sumi[b]) + __high2float(ds) * row[2*g + 1];
    }
    return acc;
}

// iq1_m: x_ql keeps the packed iq1s grid word (low plane = even quad, high
// plane = odd quad); scales are per 8-weight grid word (one pair per word),
// so the dot mixes ints and floats word by word. The MMVQ reference applies
// each word's delta to that word's own quantized y-sum (dp4a of 0x01010101
// against the q8 bytes), which this reproduces exactly.
static __device__ __forceinline__ float vec_dot_iq1_m_mul_mat(
    const int * __restrict__ x_ql, const half2 * __restrict__ x_dm, const int * __restrict__ x_qh, const int * __restrict__ x_sc,
    const int * __restrict__ y_qs, const half2 * __restrict__ y_ds, const int & i, const int & j, const int & k) {
    (void)x_dm; (void)x_qh;

    const float * y_df = (const float *) y_ds;
    const float * row  = (const float *) x_sc + i*64;
    const int * ql = &x_ql[i * (WARP_SIZE_GGUF + 1)];
    const int * yq = &y_qs[j * WARP_SIZE_GGUF];
    const int pw0 = (k >> 4)*16 + (k & 15);
    const int b0 = (k & 15) >> 2;   // q8 block base of this call within the span

    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int p = pw0 + l;                 // packed grid word, 0..31 per block
        const int v  = ql[p];
        const int yw = 2*(p & 15);
        const int s  = __dp4a((v >> 4) & 0x0F0F0F0F, yq[yw+1], __dp4a(v & 0x0F0F0F0F, yq[yw], 0));
        const int sy = __dp4a(0x01010101, yq[yw+1], __dp4a(0x01010101, yq[yw], 0));
        sumf[l >> 2] += row[2*p] * (float)s + row[2*p + 1] * (float)sy;
    }

    return y_df[j*(WARP_SIZE_GGUF/QI8_1) + b0 + 0] * sumf[0]
         + y_df[j*(WARP_SIZE_GGUF/QI8_1) + b0 + 1] * sumf[1];
}

// byte-wise sign apply: expand the low/high nibble of a sign byte into
// 0x00/0xFF lanes, then (grid ^ mask) - mask negates the masked bytes
static __device__ __forceinline__ void iq_sign_words(const uint32_t & grid_lo, const uint32_t & grid_hi,
                                                     const uint8_t & signs, int & out_lo, int & out_hi) {
    const uint32_t s0 = __vcmpeq4(((signs & 0x0f) * 0x01010101) & 0x08040201, 0x08040201);
    const uint32_t s1 = __vcmpeq4(((signs >>  4) * 0x01010101) & 0x08040201, 0x08040201);
    // __vsub4: the negation must not carry borrows across the 4 byte lanes
    out_lo = (int)__vsub4(grid_lo ^ s0, s0);
    out_hi = (int)__vsub4(grid_hi ^ s1, s1);
}

// value-word base inside the row for group g (0..7) lookup l (0..3):
// group g covers quads 8*(g&3) + 2l..+1 of span g>>2
#define IQ_VAL_BASE(g, l)  (((g) >> 2)*WARP_SIZE_GGUF + 8*((g) & 3) + 2*(l))

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq4_nl(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq4_nl_x8 * bx0 = (const block_iq4_nl_x8 *) vx;
    const int sub = k >> 2, m = k & 3;
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq4_nl_x8 * bxi = bx0 + i*blocks_per_row;   // 8 sub-blocks = 256 weights
        // 16B payload: byte b -> lo nibble = weight b, hi = weight b+16, so
        // payload word m (bytes 4m..4m+3) is lo quads m, hi quads m+4
        const uint32_t pw = get_int_from_uint8(bxi->b[sub].qs, m);
        const int qw = 8*sub;
        x_ql[i * (2*WARP_SIZE_GGUF + 1) + qw + m]     = iq4xs_lookup_word(pw & 0x0F0F0F0F);
        x_ql[i * (2*WARP_SIZE_GGUF + 1) + qw + m + 4] = iq4xs_lookup_word((pw >> 4) & 0x0F0F0F0F);
        if (k < 8) {
            x_scf[i*8 + k] = __half2float(bxi->b[k].d);
        }
    }
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq2_xxs(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq2_xxs * bx0 = (const block_iq2_xxs *) vx;
    const int g = k >> 2, l = k & 3;
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq2_xxs * bxi = bx0 + i*blocks_per_row;
        const uint32_t * w = (const uint32_t *) bxi->qs;    // w[2g]: 4 grid bytes, w[2g+1]: signs+scale
        const uint32_t grid_lo = ((const uint32_t *)(iq2xxs_grid + ((w[2*g] >> (8*l)) & 0xFF)))[0];
        const uint32_t grid_hi = ((const uint32_t *)(iq2xxs_grid + ((w[2*g] >> (8*l)) & 0xFF)))[1];
        iq_sign_words(grid_lo, grid_hi, ksigns_iq2xs[(w[2*g + 1] >> (7*l)) & 127],
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l)],
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l) + 1]);
        if (k < 8) {
            x_scf[i*8 + k] = __half2float(bxi->d) * (0.5f + (w[2*k + 1] >> 28)) * 0.25f;
        }
    }
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq2_xs(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq2_xs * bx0 = (const block_iq2_xs *) vx;
    const int g = k >> 2, l = k & 3;
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq2_xs * bxi = bx0 + i*blocks_per_row;
        const uint16_t q2l = bxi->qs[4*g + l];
        const uint32_t grid_lo = ((const uint32_t *)(iq2xs_grid + (q2l & 511)))[0];
        const uint32_t grid_hi = ((const uint32_t *)(iq2xs_grid + (q2l & 511)))[1];
        iq_sign_words(grid_lo, grid_hi, ksigns_iq2xs[q2l >> 9],
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l)],
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l) + 1]);
        if (k < 8) {
            const float d = __half2float(bxi->d) * 0.25f;
            x_scf[i*16 + 2*k + 0] = d * (0.5f + (bxi->scales[k] & 0xf));
            x_scf[i*16 + 2*k + 1] = d * (0.5f + (bxi->scales[k] >>  4));
        }
    }
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq2_s(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq2_s * bx0 = (const block_iq2_s *) vx;
    const int g = k >> 2, l = k & 3;
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq2_s * bxi = bx0 + i*blocks_per_row;
        // adjacent lanes (l = 2m, 2m+1) need adjacent bytes of qs/signs: fetch
        // the pair as one 16-bit load instead of two byte loads
        const uint16_t qpair = *(const uint16_t *)(bxi->qs + 4*g + 2*(l >> 1));
        const int idx = ((qpair >> (8*(l & 1))) & 0xFF) | ((bxi->qh[g] << (8 - 2*l)) & 0x300);
        const uint32_t grid_lo = ((const uint32_t *)(iq2s_grid + idx))[0];
        const uint32_t grid_hi = ((const uint32_t *)(iq2s_grid + idx))[1];
        const uint16_t spair = *(const uint16_t *)(bxi->qs + QK_K/8 + 4*g + 2*(l >> 1));
        iq_sign_words(grid_lo, grid_hi, (uint8_t)(spair >> (8*(l & 1))),
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l)],
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l) + 1]);
        if (k < 8) {
            const float d = __half2float(bxi->d) * 0.25f;
            x_scf[i*16 + 2*k + 0] = d * (0.5f + (bxi->scales[k] & 0xf));
            x_scf[i*16 + 2*k + 1] = d * (0.5f + (bxi->scales[k] >>  4));
        }
    }
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq3_xxs(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq3_xxs * bx0 = (const block_iq3_xxs *) vx;
    const int g = k >> 2, l = k & 3;
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq3_xxs * bxi = bx0 + i*blocks_per_row;
        // q3[2*l] and q3[2*l+1] are adjacent bytes: fetch them as one 16-bit
        // load (qs is 2-byte aligned in every row) instead of two byte loads
        const uint16_t qpair = *(const uint16_t *)(bxi->qs + 8*g + 2*l);
        const uint16_t * gas = (const uint16_t *)(bxi->qs + QK_K/4) + 2*g;
        const uint32_t aux32 = (uint32_t)gas[0] | ((uint32_t)gas[1] << 16);
        const uint32_t grid1 = iq3xxs_grid[qpair & 0xFF];
        const uint32_t grid2 = iq3xxs_grid[qpair >> 8];
        // ksigns64[s7] expands bit b of s7 into 0xFF in byte b (b = 0..6) and
        // stores popcount(s7) & 1 in byte 7, i.e. exactly the nibble trick of
        // iq_sign_words with a signs byte of s7 | parity<<7 - this drops the
        // two 64-bit-table loads per row
        const uint32_t s7 = (aux32 >> (7*l)) & 0x7F;
        const uint8_t signs = (uint8_t)(s7 | ((uint32_t)(__popc(s7) & 1) << 7));
        const int base = i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l);
        iq_sign_words(grid1, grid2, signs, x_ql[base], x_ql[base + 1]);
        if (k < 8) {
            // build the word as uint32_t: an inline (ga[0] | (ga[1] << 16))
            // stays in promoted int and >> 28 becomes an arithmetic shift
            const uint16_t * ga = (const uint16_t *)(bxi->qs + QK_K/4) + 2*k;
            const uint32_t sc32 = (uint32_t)ga[0] | ((uint32_t)ga[1] << 16);
            x_scf[i*8 + k] = __half2float(bxi->d) * (0.5f + (sc32 >> 28)) * 0.5f;
        }
    }
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq3_s(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq3_s * bx0 = (const block_iq3_s *) vx;
    const int g = k >> 2, l = k & 3;
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq3_s * bxi = bx0 + i*blocks_per_row;
        const uint8_t * qs = bxi->qs + 8*g;
        const uint32_t grid1 = iq3xs_grid[qs[2*l + 0] | ((bxi->qh[g] << (8 - 2*l)) & 256)];
        const uint32_t grid2 = iq3xs_grid[qs[2*l + 1] | ((bxi->qh[g] << (7 - 2*l)) & 256)];
        iq_sign_words(grid1, grid2, bxi->signs[4*g + l],
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l)],
                      x_ql[i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l) + 1]);
        if (k < 8) {
            const float s = 0.5f + ((bxi->scales[k >> 1] >> 4*(k & 1)) & 0xf);
            x_scf[i*8 + k] = __half2float(bxi->d) * s * 0.5f;
        }
    }
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq1_s(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq1_s * bx0 = (const block_iq1_s *) vx;
    const int g = k >> 2, l = k & 3;
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq1_s * bxi = bx0 + i*blocks_per_row;
        const int qh = bxi->qh[g];
        const int grid = (int)iq1s_grid_gpu[bxi->qs[4*g + l] | (((qh >> 3*l) & 0x07) << 8)];
        const int base = i * (2*WARP_SIZE_GGUF + 1) + IQ_VAL_BASE(g, l);
        x_ql[base]     = grid & 0x0F0F0F0F;
        x_ql[base + 1] = (grid >> 4) & 0x0F0F0F0F;
        if (k < 8) {
            const int qhk = bxi->qh[k];
            const float d1 = __half2float(bxi->d) * (((qhk >> 11) & 0x0E) + 1);
            const float delta = -1.0f + IQ1S_DELTA - (qhk & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
            x_scf[i*16 + 2*k + 0] = d1;
            x_scf[i*16 + 2*k + 1] = d1 * delta;
        }
    }
}

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_iq1_m(
    const void * __restrict__ vx, int * __restrict__ x_ql, half2 * __restrict__ x_dm, int * __restrict__ x_qh,
    int * __restrict__ x_sc, const int & i_offset, const int & i_max, const int & k, const int & blocks_per_row,
    const int & /*blocks_left*/) {
    (void)x_dm; (void)x_qh;

    const block_iq1_m * bx0 = (const block_iq1_m *) vx;
    const int g = k >> 2, l = k & 3;   // packed grid word index p == 4*g + l == k
    float * x_scf = (float *) x_sc;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + i_offset;
        if (need_check) i = min(i, i_max);
        const block_iq1_m * bxi = bx0 + i*blocks_per_row;
        const int qhl = bxi->qh[2*g + (l >> 1)] >> (4 * (l & 1));
        x_ql[i * (WARP_SIZE_GGUF + 1) + k] = (int)iq1s_grid_gpu[bxi->qs[k] | ((qhl & 0x07) << 8)];
        if (k < 8) {
            const uint16_t * sc = (const uint16_t *) bxi->scales;
            iq1m_scale_t scale;
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            const float d = __half2float(scale.f16);
            const int tmp = sc[k >> 1] >> (6*(k & 1));
            const float sc0 = 2*((tmp >> 0) & 0x07) + 1;
            const float sc1 = 2*((tmp >> 3) & 0x07) + 1;
#pragma unroll
            for (int ll = 0; ll < 4; ++ll) {
                const int qhll = bxi->qh[2*k + (ll >> 1)] >> (4 * (ll & 1));
                const float delta = -1.0f + IQ1M_DELTA - (qhll & 0x08) * (2.0f*IQ1M_DELTA/0x08);
                const float scl = d * ((ll >> 1) ? sc1 : sc0);
                x_scf[i*64 + 2*(4*k + ll) + 0] = scl;
                x_scf[i*64 + 2*(4*k + ll) + 1] = scl * delta;
            }
        }
    }
}

#define VDR_IQ4_XS_Q8_1_MMVQ 4

template <int N>
static __device__ __forceinline__ void vec_dot_iq4_xs_q8_1_rows(
    const block_iq4_xs* weight, const block_q8_1* const (&y)[N], int iqs,
    float (&result)[N]) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 610 || defined USE_ROCM
    const uint8_t* values = reinterpret_cast<const uint8_t*>(kvalues_iq4nl);
    int sums[N] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t aux_q4 = get_int_b4(weight->qs, iqs + j);
        int v1, v2;
        get_int_from_iq4nl_table_16(aux_q4, values, v1, v2);
#pragma unroll
        for (int r = 0; r < N; ++r) {
            const auto& activation = y[r][iqs / 4];
            sums[r] = __dp4a(v1, get_int_b4(activation.qs, j), sums[r]);
            sums[r] = __dp4a(v2, get_int_b4(activation.qs, j + 4), sums[r]);
        }
    }
    const int ls = ((weight->scales_l[iqs / 8] >> (iqs & 4)) & 15) |
                   (((weight->scales_h >> (iqs / 2)) & 3) << 4);
    const float scale = __half2float(weight->d) * (ls - 32);
#pragma unroll
    for (int r = 0; r < N; ++r) {
        result[r] = scale * __low2float(y[r][iqs / 4].ds) * sums[r];
    }
#endif
}

static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& iqs) {
    float result[1];
    vec_dot_iq4_xs_q8_1_rows(
        static_cast<const block_iq4_xs*>(vbq), {bq8_1}, iqs, result);
    return result[0];
}
