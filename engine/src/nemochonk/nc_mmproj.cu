// engine/src/nemochonk/nc_mmproj.cu - GPU Pixtral vision encoder (mmproj GGUF) for NemoChonk.
#include "nc_mmproj.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace strata::nemochonk {

namespace {

inline unsigned grid_for(size_t cnt) {
    return (unsigned)std::min<size_t>((cnt + 255u) / 256u, 65535u * 4u);
}

inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Portable IEEE-754 float32 -> float16 (round-to-nearest-even) for rare host fallback weights.
inline uint16_t host_f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int e = (int)exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t)(sign | 0x7BFFu);  // clamp finite overflow to max normal FP16 (65504)
    }
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t m = mant | 0x00800000u;
        const int shift = 14 - e;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }
    uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        if (++q == 0x0400u) {
            q = 0;
            if (e + 1 >= 31) return (uint16_t)(sign | 0x7BFFu);
            return (uint16_t)(sign | ((uint32_t)(e + 1) << 10));
        }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | q);
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : -3.402823466e+38f;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

// Q8_0 GGUF block: 34 bytes per 32 values (2-byte FP16 scale, then 32 int8 values).
// Dequantize straight to FP16 for Tensor Core GEMM inputs.
__global__ void k_dequant_q8_0_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n_elems) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n_elems;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint8_t* blk = src + (i >> 5) * 34u;
        const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        const float d = __half2float(__ushort_as_half(d_bits));
        dst[i] = __float2half((float)(int8_t)blk[2u + (i & 31u)] * d);
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n_elems, float scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n_elems;
         i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2half(src[i] * scale);
    }
}

// Patches [N, 3*ps*ps] written directly as FP16 for patch_embd GEMM input.
__global__ void k_im2col_f32_to_f16(const float* __restrict__ img, int h, int w, int nw, int ps,
                                    __half* __restrict__ out) {
    const int p = blockIdx.x;
    const int py = p / nw;
    const int px = p % nw;
    const int ps2 = ps * ps;
    const int patch_elems = 3 * ps2;
    for (int e = threadIdx.x; e < patch_elems; e += blockDim.x) {
        const int c = e / ps2;
        const int r = e % ps2;
        const int ky = r / ps;
        const int kx = r % ps;
        out[(size_t)p * patch_elems + e] =
            __float2half(img[((size_t)c * h + (size_t)(py * ps + ky)) * w + (px * ps + kx)]);
    }
}

// y = x * rsqrt(mean(x^2) + eps) * w, one block (256) per row (FP32 output).
__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, int D, float eps,
                              float* __restrict__ y) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const float* xr = x + r * (size_t)D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)D + eps);
    float* yr = y + r * (size_t)D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// RMSNorm computed in FP32, storing FP16 directly for subsequent GEMM inputs.
__global__ void k_rmsnorm_f32_to_f16(const float* __restrict__ x, const float* __restrict__ w, int D, float eps,
                                     __half* __restrict__ y) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const float* xr = x + r * (size_t)D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)D + eps);
    __half* yr = y + r * (size_t)D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = __float2half(xr[i] * inv * w[i]);
    }
}

// Fused residual add (x += y in FP32) + RMSNorm (FP32) -> FP16 output for next GEMM.
// Requires x, y, and out to be non-aliasing allocations.
__global__ void k_add_rmsnorm_f32_to_f16(float* __restrict__ x, const float* __restrict__ y,
                                         const float* __restrict__ w, int D, float eps,
                                         __half* __restrict__ out) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    float* xr = x + r * (size_t)D;
    const float* yr = y + r * (size_t)D;
    __half* orow = out + r * (size_t)D;
    float ss = 0.0f;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        float4* xr4 = reinterpret_cast<float4*>(xr);
        const float4* yr4 = reinterpret_cast<const float4*>(yr);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 xv = xr4[i];
            const float4 yv = yr4[i];
            xv.x += yv.x;
            xv.y += yv.y;
            xv.z += yv.z;
            xv.w += yv.w;
            xr4[i] = xv;
            ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        ss = block_sum(ss, red);
        const float inv = rsqrtf(ss / (float)D + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        __half2* o2 = reinterpret_cast<__half2*>(orow);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 xv = xr4[i];
            const float4 wv = w4[i];
            o2[2 * i]     = __float22half2_rn(make_float2(xv.x * inv * wv.x, xv.y * inv * wv.y));
            o2[2 * i + 1] = __float22half2_rn(make_float2(xv.z * inv * wv.z, xv.w * inv * wv.w));
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = xr[i] + yr[i];
            xr[i] = v;
            ss += v * v;
        }
        ss = block_sum(ss, red);
        const float inv = rsqrtf(ss / (float)D + eps);
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            orow[i] = __float2half(xr[i] * inv * w[i]);
        }
    }
}

// Fused Pixtral 2D RoPE for both Q and K (FP32 -> FP16), one block per patch:
// computes sincosf once per (patch, pair) and reuses across all heads for both Q and K.
// first half [0, hd/2): pos_h (py), inv_freq_even = fr[2*i] = base^(-4*i / hd)
// second half [hd/2, hd): pos_w (px), inv_freq_odd = fr[2*(i-qtr)+1] = base^(-(4*(i-qtr)+2) / hd)
__global__ void k_rope_2d_qk_f32_to_f16(const float* __restrict__ src_q, const float* __restrict__ src_k,
                                        __half* __restrict__ dst_q, __half* __restrict__ dst_k,
                                        int nw, int n_heads, int hd, const float* __restrict__ fr) {
    const int p = (int)blockIdx.x;
    const int half_d = hd >> 1;
    const int qtr = half_d >> 1;
    const float py = (float)(p / nw);
    const float px = (float)(p % nw);
    const size_t patch_off = (size_t)p * (size_t)n_heads * (size_t)hd;
    for (int i = (int)threadIdx.x; i < half_d; i += (int)blockDim.x) {
        const float pos = (i < qtr) ? py : px;
        const float freq = (i < qtr) ? fr[2 * i] : fr[2 * (i - qtr) + 1];
        float s, c;
        sincosf(pos * freq, &s, &c);
        for (int hh = 0; hh < n_heads; ++hh) {
            const size_t off = patch_off + (size_t)hh * (size_t)hd + (size_t)(2 * i);
            const float2 qv = *reinterpret_cast<const float2*>(src_q + off);
            const float2 kv = *reinterpret_cast<const float2*>(src_k + off);
            *reinterpret_cast<__half2*>(dst_q + off) =
                __float22half2_rn(make_float2(qv.x * c - qv.y * s, qv.x * s + qv.y * c));
            *reinterpret_cast<__half2*>(dst_k + off) =
                __float22half2_rn(make_float2(kv.x * c - kv.y * s, kv.x * s + kv.y * c));
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void fa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                               const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void fa_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                     const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void fa_mma_m16n8k8(float& c0, float& c1, float& c2, float& c3,
                                               uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t fa_pack_f16x2(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

// Fused attention for head_dim == 128 on the tensor cores: 16-bit inputs, 32-bit scores, softmax and sums,
// writing 16-bit output directly for the wo GEMM.
// sm_75+: PTX mma.m16n8k8 + ldmatrix.x4, Br=64, Bc=64, 128 threads (4 warps), 2 blocks/SM (32 KB smem/block),
// XOR-swizzled sK/sV (0 bank conflicts), register-resident Q/S/P/O with exp2f softmax (0 smem round-trips).
// sm_70..sm_72: WMMA fallback matching the same Br=64, 128-thread launch geometry.
__global__ __launch_bounds__(128, 2)
void k_flash_attn_f16_d128(const __half* __restrict__ Q,
                           const __half* __restrict__ K,
                           const __half* __restrict__ V,
                           __half* __restrict__ O,
                           int N, int H, float scale, int q_block_offset) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 32,768 B static shared memory -> 2 blocks/SM in Turing's 64 KB smem carveout.
    // sK is also reused during prologue (stage Q) and epilogue (stage O for coalesced uint4 stores).
    struct Smem {
        __half sK[64][128];  // 16,384 B (XOR-swizzled: chunk = c8 ^ (r & 7))
        __half sV[64][128];  // 16,384 B (XOR-swizzled: chunk = c8 ^ (r & 7))
    };
    __shared__ __align__(128) Smem smem;

    const int tid     = (int)threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane    = tid & 31;   // 0..31
    const int gid     = lane >> 2;  // 0..7
    const int tig     = lane & 3;   // 0..3

    const int q0 = ((int)blockIdx.x + q_block_offset) * 64;
    const int head = (int)blockIdx.y;
    const size_t head_off = (size_t)head * 128u;
    const float scale_log2 = scale * 1.4426950408889634f;

    // Cooperative 64x128 tile loader geometry: 128 threads x 8 uint4 = 1024 uint4 = 16 KB.
    const int ld_r0 = tid >> 4;     // 0..7
    const int ld_c8 = tid & 15;     // 0..15 (8-half chunk)
    const int ld_sc = (ld_c8 ^ (ld_r0 & 7)) << 3;  // swizzled half col (same for ld_r0 + i*8)

    // Stage Q [64, 128] into smem.sK (swizzled), then hold permanently in q_reg[8][4].
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = ld_r0 + i * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (q0 + r < N) {
            v = *reinterpret_cast<const uint4*>(
                Q + (size_t)(q0 + r) * (size_t)H + head_off + (size_t)(ld_c8 << 3));
        }
        *reinterpret_cast<uint4*>(&smem.sK[r][ld_sc]) = v;
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    const int q_ld_r = warp_id * 16 + (lane & 15);
    const int q_ld_half = lane >> 4;  // 0 or 1
    #pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
        const int c8 = k16 * 2 + q_ld_half;
        const int sc = (c8 ^ (q_ld_r & 7)) << 3;
        fa_ldmatrix_x4(q_reg[k16][0], q_reg[k16][1], q_reg[k16][2], q_reg[k16][3],
                       &smem.sK[q_ld_r][sc]);
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        o_acc[d][0] = 0.0f;
        o_acc[d][1] = 0.0f;
        o_acc[d][2] = 0.0f;
        o_acc[d][3] = 0.0f;
    }

    float m_i0 = -3.402823466e+38f;
    float m_i1 = -3.402823466e+38f;
    float l_i0 = 0.0f;
    float l_i1 = 0.0f;

    // Load K(0) into smem.sK (swizzled) before entering loop.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = ld_r0 + i * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < N) {
            v = *reinterpret_cast<const uint4*>(
                K + (size_t)r * (size_t)H + head_off + (size_t)(ld_c8 << 3));
        }
        *reinterpret_cast<uint4*>(&smem.sK[r][ld_sc]) = v;
    }
    __syncthreads();

    const int v_ld_r = lane & 7;
    const int v_ld_g = lane >> 3;  // 0..3

    for (int kv0 = 0; kv0 < N; kv0 += 64) {
        // Issue V(kv0) global loads early into registers to overlap with QK + softmax.
        uint4 v_pf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = kv0 + ld_r0 + i * 8;
            v_pf[i] = (r < N)
                ? *reinterpret_cast<const uint4*>(
                      V + (size_t)r * (size_t)H + head_off + (size_t)(ld_c8 << 3))
                : make_uint4(0u, 0u, 0u, 0u);
        }

        // QK = Q[16, 128] * K[64, 128]^T -> FP32 scores directly in s_acc[8][4].
        float s_acc[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s_acc[n][0] = 0.0f;
            s_acc[n][1] = 0.0f;
            s_acc[n][2] = 0.0f;
            s_acc[n][3] = 0.0f;
        }

        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            const int k8_0 = k16 * 2;
            const int k8_1 = k8_0 + 1;
            const int sc0 = (k8_0 ^ (lane & 7)) << 3;
            const int sc1 = (k8_1 ^ (lane & 7)) << 3;
            uint32_t k0, k1, k2, k3;

            fa_ldmatrix_x4(k0, k1, k2, k3, &smem.sK[lane][sc0]);
            fa_mma_m16n8k8(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], q_reg[k16][0], q_reg[k16][1], k0);
            fa_mma_m16n8k8(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], q_reg[k16][0], q_reg[k16][1], k1);
            fa_mma_m16n8k8(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], q_reg[k16][0], q_reg[k16][1], k2);
            fa_mma_m16n8k8(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], q_reg[k16][0], q_reg[k16][1], k3);

            fa_ldmatrix_x4(k0, k1, k2, k3, &smem.sK[32 + lane][sc0]);
            fa_mma_m16n8k8(s_acc[4][0], s_acc[4][1], s_acc[4][2], s_acc[4][3], q_reg[k16][0], q_reg[k16][1], k0);
            fa_mma_m16n8k8(s_acc[5][0], s_acc[5][1], s_acc[5][2], s_acc[5][3], q_reg[k16][0], q_reg[k16][1], k1);
            fa_mma_m16n8k8(s_acc[6][0], s_acc[6][1], s_acc[6][2], s_acc[6][3], q_reg[k16][0], q_reg[k16][1], k2);
            fa_mma_m16n8k8(s_acc[7][0], s_acc[7][1], s_acc[7][2], s_acc[7][3], q_reg[k16][0], q_reg[k16][1], k3);

            fa_ldmatrix_x4(k0, k1, k2, k3, &smem.sK[lane][sc1]);
            fa_mma_m16n8k8(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], q_reg[k16][2], q_reg[k16][3], k0);
            fa_mma_m16n8k8(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], q_reg[k16][2], q_reg[k16][3], k1);
            fa_mma_m16n8k8(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], q_reg[k16][2], q_reg[k16][3], k2);
            fa_mma_m16n8k8(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], q_reg[k16][2], q_reg[k16][3], k3);

            fa_ldmatrix_x4(k0, k1, k2, k3, &smem.sK[32 + lane][sc1]);
            fa_mma_m16n8k8(s_acc[4][0], s_acc[4][1], s_acc[4][2], s_acc[4][3], q_reg[k16][2], q_reg[k16][3], k0);
            fa_mma_m16n8k8(s_acc[5][0], s_acc[5][1], s_acc[5][2], s_acc[5][3], q_reg[k16][2], q_reg[k16][3], k1);
            fa_mma_m16n8k8(s_acc[6][0], s_acc[6][1], s_acc[6][2], s_acc[6][3], q_reg[k16][2], q_reg[k16][3], k2);
            fa_mma_m16n8k8(s_acc[7][0], s_acc[7][1], s_acc[7][2], s_acc[7][3], q_reg[k16][2], q_reg[k16][3], k3);
        }

        // Online softmax in FP32 (log2 domain, zero smem traffic), packing P directly into p_reg[8][2].
        float m_tile0 = -3.402823466e+38f;
        float m_tile1 = -3.402823466e+38f;
        const bool full_tile = (kv0 + 64 <= N);
        if (full_tile) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                s_acc[n][0] *= scale_log2;
                s_acc[n][1] *= scale_log2;
                s_acc[n][2] *= scale_log2;
                s_acc[n][3] *= scale_log2;
                m_tile0 = fmaxf(m_tile0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_tile1 = fmaxf(m_tile1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col0 = kv0 + n * 8 + tig * 2;
                const int col1 = col0 + 1;
                if (col0 < N) {
                    s_acc[n][0] *= scale_log2;
                    s_acc[n][2] *= scale_log2;
                    m_tile0 = fmaxf(m_tile0, s_acc[n][0]);
                    m_tile1 = fmaxf(m_tile1, s_acc[n][2]);
                } else {
                    s_acc[n][0] = -3.402823466e+38f;
                    s_acc[n][2] = -3.402823466e+38f;
                }
                if (col1 < N) {
                    s_acc[n][1] *= scale_log2;
                    s_acc[n][3] *= scale_log2;
                    m_tile0 = fmaxf(m_tile0, s_acc[n][1]);
                    m_tile1 = fmaxf(m_tile1, s_acc[n][3]);
                } else {
                    s_acc[n][1] = -3.402823466e+38f;
                    s_acc[n][3] = -3.402823466e+38f;
                }
            }
        }
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

        const float m_new0 = fmaxf(m_i0, m_tile0);
        const float m_new1 = fmaxf(m_i1, m_tile1);
        if (kv0 > 0) {
            if (__any_sync(0xFFFFFFFFu, (m_new0 > m_i0) || (m_new1 > m_i1))) {
                const float alpha0 = (m_new0 > m_i0) ? exp2f(m_i0 - m_new0) : 1.0f;
                const float alpha1 = (m_new1 > m_i1) ? exp2f(m_i1 - m_new1) : 1.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o_acc[d][0] *= alpha0;
                    o_acc[d][1] *= alpha0;
                    o_acc[d][2] *= alpha1;
                    o_acc[d][3] *= alpha1;
                }
                l_i0 *= alpha0;
                l_i1 *= alpha1;
            }
        }
        m_i0 = m_new0;
        m_i1 = m_new1;

        uint32_t p_reg[8][2];
        float sum_p0 = 0.0f;
        float sum_p1 = 0.0f;
        if (full_tile) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float p0 = exp2f(s_acc[n][0] - m_i0);
                const float p1 = exp2f(s_acc[n][1] - m_i0);
                const float p2 = exp2f(s_acc[n][2] - m_i1);
                const float p3 = exp2f(s_acc[n][3] - m_i1);
                sum_p0 += p0 + p1;
                sum_p1 += p2 + p3;
                p_reg[n][0] = fa_pack_f16x2(p0, p1);
                p_reg[n][1] = fa_pack_f16x2(p2, p3);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col0 = kv0 + n * 8 + tig * 2;
                const int col1 = col0 + 1;
                const float p0 = (col0 < N) ? exp2f(s_acc[n][0] - m_i0) : 0.0f;
                const float p1 = (col1 < N) ? exp2f(s_acc[n][1] - m_i0) : 0.0f;
                const float p2 = (col0 < N) ? exp2f(s_acc[n][2] - m_i1) : 0.0f;
                const float p3 = (col1 < N) ? exp2f(s_acc[n][3] - m_i1) : 0.0f;
                sum_p0 += p0 + p1;
                sum_p1 += p2 + p3;
                p_reg[n][0] = fa_pack_f16x2(p0, p1);
                p_reg[n][1] = fa_pack_f16x2(p2, p3);
            }
        }
        sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 1);
        sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 2);
        sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 1);
        sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 2);
        l_i0 += sum_p0;
        l_i1 += sum_p1;

        // Commit V(kv0) to smem.sV; Barrier A guarantees sV ready and all warps done reading sK.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            *reinterpret_cast<uint4*>(&smem.sV[ld_r0 + i * 8][ld_sc]) = v_pf[i];
        }
        __syncthreads();

        // Issue K(kv0 + 64) global loads early into registers to overlap with PV.
        const int kv_next = kv0 + 64;
        uint4 k_pf[8];
        if (kv_next < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = kv_next + ld_r0 + i * 8;
                k_pf[i] = (r < N)
                    ? *reinterpret_cast<const uint4*>(
                          K + (size_t)r * (size_t)H + head_off + (size_t)(ld_c8 << 3))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // PV accumulation directly into o_acc[0..15] in registers.
        #pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int r_v = k8 * 8 + v_ld_r;
            #pragma unroll
            for (int d32 = 0; d32 < 4; ++d32) {
                const int d8 = d32 * 4 + v_ld_g;
                const int sc = (d8 ^ v_ld_r) << 3;
                uint32_t v0, v1, v2, v3;
                fa_ldmatrix_x4_trans(v0, v1, v2, v3, &smem.sV[r_v][sc]);
                const int d_base = d32 * 4;
                fa_mma_m16n8k8(o_acc[d_base + 0][0], o_acc[d_base + 0][1], o_acc[d_base + 0][2], o_acc[d_base + 0][3],
                               p_reg[k8][0], p_reg[k8][1], v0);
                fa_mma_m16n8k8(o_acc[d_base + 1][0], o_acc[d_base + 1][1], o_acc[d_base + 1][2], o_acc[d_base + 1][3],
                               p_reg[k8][0], p_reg[k8][1], v1);
                fa_mma_m16n8k8(o_acc[d_base + 2][0], o_acc[d_base + 2][1], o_acc[d_base + 2][2], o_acc[d_base + 2][3],
                               p_reg[k8][0], p_reg[k8][1], v2);
                fa_mma_m16n8k8(o_acc[d_base + 3][0], o_acc[d_base + 3][1], o_acc[d_base + 3][2], o_acc[d_base + 3][3],
                               p_reg[k8][0], p_reg[k8][1], v3);
            }
        }

        // Commit K(kv0 + 64) to smem.sK; Barrier B guarantees sK ready and all warps done reading sV.
        if (kv_next < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                *reinterpret_cast<uint4*>(&smem.sK[ld_r0 + i * 8][ld_sc]) = k_pf[i];
            }
            __syncthreads();
        }
    }

    // Final normalize and stage FP16 O [64, 128] in smem.sK for coalesced uint4 stores.
    __syncthreads();
    const float inv_l0 = 1.0f / fmaxf(l_i0, 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(l_i1, 1e-12f);
    const int r0_s = warp_id * 16 + gid;
    const int r1_s = r0_s + 8;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        const int c = d * 8 + tig * 2;
        *reinterpret_cast<__half2*>(&smem.sK[r0_s][c]) =
            __float22half2_rn(make_float2(o_acc[d][0] * inv_l0, o_acc[d][1] * inv_l0));
        *reinterpret_cast<__half2*>(&smem.sK[r1_s][c]) =
            __float22half2_rn(make_float2(o_acc[d][2] * inv_l1, o_acc[d][3] * inv_l1));
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = ld_r0 + i * 8;
        if (q0 + r < N) {
            *reinterpret_cast<uint4*>(O + (size_t)(q0 + r) * (size_t)H + head_off + (size_t)(ld_c8 << 3)) =
                *reinterpret_cast<const uint4*>(&smem.sK[r][ld_c8 << 3]);
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    union Smem {
        __half sQ_init[64][128];   // 16,384 B (init only)
        struct {
            __half sK[32][136];    // 8,704 B
            __half sV[32][136];    // 8,704 B
            float  sW[64][32];     // 8,192 B (2,048 B/warp)
        } st;
    };
    __shared__ __align__(32) Smem smem;

    const int tid     = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int r_local = lane >> 1;
    const int half_id = lane & 1;

    const int q0 = ((int)blockIdx.x + q_block_offset) * 64;
    const int head = (int)blockIdx.y;
    const size_t head_off = (size_t)head * 128u;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 128;
        const int r = idx >> 4;
        const int c = (idx & 15) << 3;
        uint4* dst = reinterpret_cast<uint4*>(&smem.sQ_init[r][c]);
        if (q0 + r < N) {
            *dst = *reinterpret_cast<const uint4*>(
                Q + (size_t)(q0 + r) * (size_t)H + head_off + (size_t)c);
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[8];
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        wmma::load_matrix_sync(q_frag[kd], &smem.sQ_init[warp_id * 16][kd * 16], 128);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[8];
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) {
        wmma::fill_fragment(o_acc[d_blk], 0.0f);
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    const int kv_r0 = tid >> 4;          // 0..7
    const int kv_c  = (tid & 15) << 3;   // 0, 8, ..., 120

    float*  sS_warp = &smem.st.sW[warp_id * 16][0];
    __half* sP_warp = reinterpret_cast<__half*>(sS_warp);
    float*  spv     = sS_warp + 256;
    const int c_start = half_id * 16;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = kv_r0 + i * 8;
        *reinterpret_cast<uint4*>(&smem.st.sK[r][kv_c]) = (r < N)
            ? *reinterpret_cast<const uint4*>(K + (size_t)r * (size_t)H + head_off + (size_t)kv_c)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    for (int kv0 = 0; kv0 < N; kv0 += 32) {
        uint4 vp[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = kv0 + kv_r0 + i * 8;
            vp[i] = (r < N)
                ? *reinterpret_cast<const uint4*>(V + (size_t)r * (size_t)H + head_off + (size_t)kv_c)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc0, s_acc1;
        wmma::fill_fragment(s_acc0, 0.0f);
        wmma::fill_fragment(s_acc1, 0.0f);
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag0, k_frag1;
            wmma::load_matrix_sync(k_frag0, &smem.st.sK[0][kd * 16], 136);
            wmma::load_matrix_sync(k_frag1, &smem.st.sK[16][kd * 16], 136);
            wmma::mma_sync(s_acc0, q_frag[kd], k_frag0, s_acc0);
            wmma::mma_sync(s_acc1, q_frag[kd], k_frag1, s_acc1);
        }
        wmma::store_matrix_sync(sS_warp,      s_acc0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(sS_warp + 16, s_acc1, 32, wmma::mem_row_major);
        __syncwarp();

        float vals[16];
        float m_tile = -3.402823466e+38f;
        const float* s_row_ptr = sS_warp + r_local * 32 + c_start;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = kv0 + c_start + j;
            const float v = (col < N) ? (s_row_ptr[j] * scale) : -3.402823466e+38f;
            vals[j] = v;
            m_tile = fmaxf(m_tile, v);
        }
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 1));
        const float m_new = fmaxf(m_i, m_tile);
        const bool need_rescale = (kv0 > 0) && __any_sync(0xFFFFFFFFu, m_new > m_i);
        const float alpha = (kv0 == 0) ? 0.0f : expf(m_i - m_new);
        __syncwarp();

        float sum_p = 0.0f;
        __half* p_row_ptr = sP_warp + r_local * 32 + c_start;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = kv0 + c_start + j;
            const float p = (col < N) ? expf(vals[j] - m_new) : 0.0f;
            sum_p += p;
            p_row_ptr[j] = __float2half(p);
        }
        sum_p += __shfl_xor_sync(0xFFFFFFFFu, sum_p, 1);
        l_i = l_i * alpha + sum_p;
        m_i = m_new;

        if (need_rescale) {
            #pragma unroll
            for (int d_blk = 0; d_blk < 8; ++d_blk) {
                wmma::store_matrix_sync(spv, o_acc[d_blk], 16, wmma::mem_row_major);
                __syncwarp();
                float* pv_row = spv + r_local * 16 + half_id * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) pv_row[j] *= alpha;
                __syncwarp();
                wmma::load_matrix_sync(o_acc[d_blk], spv, 16, wmma::mem_row_major);
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<uint4*>(&smem.st.sV[kv_r0 + i * 8][kv_c]) = vp[i];
        }
        __syncthreads();

        const int kv_next = kv0 + 32;
        uint4 kp[4];
        if (kv_next < N) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = kv_next + kv_r0 + i * 8;
                kp[i] = (r < N)
                    ? *reinterpret_cast<const uint4*>(K + (size_t)r * (size_t)H + head_off + (size_t)kv_c)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag0, p_frag1;
        wmma::load_matrix_sync(p_frag0, sP_warp,      32);
        wmma::load_matrix_sync(p_frag1, sP_warp + 16, 32);
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag0, v_frag1;
            wmma::load_matrix_sync(v_frag0, &smem.st.sV[0][d_blk * 16],  136);
            wmma::load_matrix_sync(v_frag1, &smem.st.sV[16][d_blk * 16], 136);
            wmma::mma_sync(o_acc[d_blk], p_frag0, v_frag0, o_acc[d_blk]);
            wmma::mma_sync(o_acc[d_blk], p_frag1, v_frag1, o_acc[d_blk]);
        }

        if (kv_next < N) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<uint4*>(&smem.st.sK[kv_r0 + i * 8][kv_c]) = kp[i];
            }
        }
        __syncthreads();
    }

    const int q_row = q0 + warp_id * 16 + r_local;
    const float inv_l = 1.0f / fmaxf(l_i, 1e-12f);
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) {
        wmma::store_matrix_sync(spv, o_acc[d_blk], 16, wmma::mem_row_major);
        __syncwarp();
        if (q_row < N) {
            const float* pv_row = spv + r_local * 16 + half_id * 8;
            __half* dp = O + (size_t)q_row * (size_t)H + head_off + d_blk * 16 + half_id * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dp[j] = __float2half(pv_row[j] * inv_l);
        }
        __syncwarp();
    }
#endif
}

// Fallback row softmax (used only when head_dim != 128): FP32 scores -> FP16 probabilities in [0, 1].
__global__ void k_softmax_rows_f32_to_f16(const float* __restrict__ scores, __half* __restrict__ probs,
                                          int N, float scale) {
    __shared__ float red[32];
    const size_t row = blockIdx.x;
    const float* r = scores + row * (size_t)N;
    float mx = -3.402823466e+38f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        mx = fmaxf(mx, r[j] * scale);
    }
    mx = block_max(mx, red);
    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        sum_e += expf(r[j] * scale - mx);
    }
    sum_e = block_sum(sum_e, red);
    const float inv_sum = 1.0f / fmaxf(sum_e, 1e-12f);
    __half* pr = probs + row * (size_t)N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        pr[j] = __float2half(expf(r[j] * scale - mx) * inv_sum);
    }
}

__global__ void k_add_inplace_f32(float* __restrict__ h, const float* __restrict__ y, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        h[i] += y[i];
    }
}

__global__ void k_swiglu_inplace_f32(float* __restrict__ a, const float* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        const float g = a[i];
        a[i] = (g / (1.0f + expf(-g))) * b[i];
    }
}

// Spatial unfold [nh, nw, H] -> [mh*mw, sm*sm*H], written directly as FP16 for patch_merger GEMM.
__global__ void k_unfold_f32_to_f16(const float* __restrict__ x, int nw, int mw, int sm, int H,
                                    __half* __restrict__ out) {
    const int l = blockIdx.x;
    const int my = l / mw;
    const int mx = l % mw;
    const int sm2 = sm * sm;
    const int merge_in_dim = sm2 * H;
    for (int e = threadIdx.x; e < merge_in_dim; e += blockDim.x) {
        const int c = e / sm2;
        const int rem = e % sm2;
        const int dy = rem / sm;
        const int dx = rem % sm;
        out[(size_t)l * (size_t)merge_in_dim + (size_t)e] = __float2half(
            x[((size_t)(my * sm + dy) * (size_t)nw + (size_t)(mx * sm + dx)) * (size_t)H + (size_t)c]);
    }
}

// Exact GELU using erff in FP32, storing FP16 for mm.2 GEMM input.
__global__ void k_gelu_erf_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        const float v = src[i];
        dst[i] = __float2half(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

// The last block's gate * up product reaches 66881 on some screenshots, above the largest FP16 (65504).
constexpr float kFfnScale = 16.0f;

constexpr int kWeightSlots = 3;  // weight tensors on their way to the GPU at once

}  // namespace

struct NcMmprojEncoder::PersistentCuda {
    static constexpr int kSlots = kWeightSlots;
    cudaStream_t mm_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t ev_copy_done[kSlots] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_slot_free[kSlots] = {nullptr, nullptr, nullptr};

    ~PersistentCuda() {
        if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
        if (mm_stream) (void)cudaStreamSynchronize(mm_stream);
        for (int i = 0; i < kSlots; ++i) {
            if (ev_slot_free[i]) cudaEventDestroy(ev_slot_free[i]);
            if (ev_copy_done[i]) cudaEventDestroy(ev_copy_done[i]);
        }
        if (cublas) cublasDestroy(cublas);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (mm_stream) cudaStreamDestroy(mm_stream);
        (void)cudaGetLastError();
    }
};

namespace {

struct GpuBuffers {
    static constexpr int kSlots = kWeightSlots;
    cudaStream_t mm_stream = nullptr;
    cudaStream_t copy_stream = nullptr;

    __half* d_w = nullptr;
    uint8_t* d_raw[kSlots] = {nullptr, nullptr, nullptr};
    float* d_norms = nullptr;
    float* d_x = nullptr;
    float* d_xn = nullptr;
    float* d_buf1 = nullptr;
    float* d_buf2 = nullptr;
    float* d_scores = nullptr;
    __half* d_scores_h = nullptr;

    void release() {
        if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
        if (mm_stream) (void)cudaStreamSynchronize(mm_stream);
        if (d_scores_h) { cudaFree(d_scores_h); d_scores_h = nullptr; }
        if (d_scores) { cudaFree(d_scores); d_scores = nullptr; }
        if (d_buf2) { cudaFree(d_buf2); d_buf2 = nullptr; }
        if (d_buf1) { cudaFree(d_buf1); d_buf1 = nullptr; }
        if (d_xn) { cudaFree(d_xn); d_xn = nullptr; }
        if (d_x) { cudaFree(d_x); d_x = nullptr; }
        if (d_norms) { cudaFree(d_norms); d_norms = nullptr; }
        for (int i = kSlots - 1; i >= 0; --i) {
            if (d_raw[i]) { cudaFree(d_raw[i]); d_raw[i] = nullptr; }
        }
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        (void)cudaGetLastError();
    }

    ~GpuBuffers() { release(); }
};

}  // namespace

NcMmprojEncoder::~NcMmprojEncoder() {
    unload();
}

void NcMmprojEncoder::unload() {
    std::lock_guard<std::mutex> lk(gpu_mu_);
    unload_locked();
}

void NcMmprojEncoder::unload_locked() {
    loaded_.store(false, std::memory_order_release);
    has_img_break_ = false;
    if (cuda_ctx_) {
        int prev_dev = -1;
        const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        (void)cudaSetDevice(cuda_dev_);
        delete cuda_ctx_;
        cuda_ctx_ = nullptr;
        if (have_prev && prev_dev != cuda_dev_) (void)cudaSetDevice(prev_dev);
        (void)cudaGetLastError();
    }
    if (host_weights_) {
        if (host_weights_pinned_) {
            int prev_dev = -1;
            const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            (void)cudaSetDevice(cuda_dev_);
            (void)cudaFreeHost(host_weights_);
            if (have_prev && prev_dev != cuda_dev_) (void)cudaSetDevice(prev_dev);
            (void)cudaGetLastError();
        } else {
            std::free(host_weights_);
        }
        host_weights_ = nullptr;
    }
    host_weights_bytes_ = 0;
    host_weights_pinned_ = false;
    max_w_elems_ = 0;
    max_quant_raw_bytes_ = 0;
    w_patch_embd_ = RawWeight{};
    w_patch_merger_ = RawWeight{};
    w_mm1_ = RawWeight{};
    w_mm2_ = RawWeight{};
    blocks_.clear();
    norms_buf_.clear();
    pre_ln_off_ = 0;
    mm_in_norm_off_ = 0;
    rope_fr_off_ = 0;
    img_break_.clear();
}

bool NcMmprojEncoder::load(const std::string& path, int cuda_dev, std::string& err) {
    std::lock_guard<std::mutex> lk(gpu_mu_);
    unload_locked();
    cuda_dev_ = cuda_dev;

    NcGgufDir gguf;
    if (!gguf.open(path, err)) return false;
    if (!parse_mmproj_config(gguf, cfg_, err)) return false;

    const int H = cfg_.hidden_size;
    const int F = cfg_.ffn_size;
    const int P = cfg_.projection_dim;
    const int ps = cfg_.patch_size;
    const int sm = cfg_.spatial_merge_size;
    const int hd = H / cfg_.head_count;
    if (ps <= 0 || sm <= 0 || F <= 0 || P <= 0 || cfg_.block_count <= 0 || hd <= 0 || (hd % 4) != 0) {
        err = "invalid mmproj config dimensions";
        return false;
    }

    // Load small 1D F32 norms into a single contiguous host buffer.
    auto append_norm = [&](const std::string& name, int expected_len, size_t& out_off) -> bool {
        std::vector<float> tmp;
        if (!gguf.read_tensor_f32(name, tmp, err)) return false;
        if ((int)tmp.size() != expected_len) {
            err = "mmproj norm dim mismatch for " + name;
            return false;
        }
        out_off = norms_buf_.size();
        norms_buf_.insert(norms_buf_.end(), tmp.begin(), tmp.end());
        return true;
    };

    if (!append_norm("v.pre_ln.weight", H, pre_ln_off_)) { unload_locked(); return false; }
    if (!append_norm("mm.input_norm.weight", H, mm_in_norm_off_)) { unload_locked(); return false; }

    blocks_.resize((size_t)cfg_.block_count);
    for (int i = 0; i < cfg_.block_count; ++i) {
        const std::string p = "v.blk." + std::to_string(i);
        if (!append_norm(p + ".ln1.weight", H, blocks_[(size_t)i].ln1_off) ||
            !append_norm(p + ".ln2.weight", H, blocks_[(size_t)i].ln2_off)) {
            unload_locked();
            return false;
        }
    }

    // Precompute RoPE base frequencies [hd / 2] into norms_buf_.
    const int half = hd / 2;
    rope_fr_off_ = norms_buf_.size();
    norms_buf_.resize(rope_fr_off_ + (size_t)half);
    for (int j = 0; j < half; ++j) {
        norms_buf_[rope_fr_off_ + (size_t)j] =
            1.0f / std::pow(cfg_.rope_freq_base, (float)(2 * j) / (float)hd);
    }

    if (gguf.has("v.token_embd.img_break")) {
        if (!gguf.read_tensor_f32("v.token_embd.img_break", img_break_, err)) {
            unload_locked();
            return false;
        }
    }
    has_img_break_ = (!img_break_.empty() && (int)img_break_.size() == P);

    // Plan contiguous raw host buffer for all matrix weights (no float/bf16 copy in RAM).
    struct PendingWeight {
        std::string name;
        RawWeight* dst = nullptr;
    };
    std::vector<PendingWeight> pending;
    pending.reserve((size_t)cfg_.block_count * 7u + 4u);
    size_t total_raw = 0;

    auto plan_weight = [&](const std::string& name, int out_d, int in_d, RawWeight& w) -> bool {
        const GgufTensorInfo* ti = gguf.find(name);
        if (!ti) {
            err = "missing GGUF tensor: " + name;
            return false;
        }
        int64_t total = 1;
        for (int64_t d : ti->dims) {
            if (d <= 0 || total > INT64_MAX / d) {
                err = "mmproj weight dims overflow for " + name;
                return false;
            }
            total *= d;
        }
        const int64_t expected = (int64_t)out_d * (int64_t)in_d;
        if (total != expected || ti->nbytes == 0) {
            err = "mmproj linear dim mismatch for " + name;
            return false;
        }
        if (ti->qtype == NcQuantType::Q8_0) {
            if ((total % 32) != 0 || ti->nbytes != (uint64_t)(total / 32) * 34ULL) {
                err = "mmproj invalid Q8_0 byte size for " + name;
                return false;
            }
        } else if (ti->qtype == NcQuantType::F16) {
            if (ti->nbytes != (uint64_t)total * 2ULL) {
                err = "mmproj invalid F16 byte size for " + name;
                return false;
            }
        } else if (ti->qtype == NcQuantType::F32) {
            if (ti->nbytes != (uint64_t)total * 4ULL) {
                err = "mmproj invalid F32 byte size for " + name;
                return false;
            }
        } else {
            const int64_t rk = ti->dims.empty() ? total : ti->dims[0];
            if (nc_qtype_row_bytes(ti->qtype, rk) == 0) {
                err = "unsupported GGUF weight type for " + name;
                return false;
            }
        }
        w.qtype = ti->qtype;
        w.offset = total_raw;
        w.nbytes = (size_t)ti->nbytes;
        w.out_d = out_d;
        w.in_d = in_d;
        w.row_k = ti->dims.empty() ? total : ti->dims[0];
        total_raw = align_up_256(total_raw + w.nbytes);
        max_w_elems_ = std::max(max_w_elems_, (size_t)expected);
        if (w.qtype == NcQuantType::Q8_0 || w.qtype == NcQuantType::F16) {
            max_quant_raw_bytes_ = std::max(max_quant_raw_bytes_, w.nbytes);
        }
        pending.push_back({name, &w});
        return true;
    };

    if (!plan_weight("v.patch_embd.weight", H, 3 * ps * ps, w_patch_embd_)) { unload_locked(); return false; }
    for (int i = 0; i < cfg_.block_count; ++i) {
        const std::string p = "v.blk." + std::to_string(i);
        BlockWeights& bw = blocks_[(size_t)i];
        if (!plan_weight(p + ".attn_q.weight", H, H, bw.wq) ||
            !plan_weight(p + ".attn_k.weight", H, H, bw.wk) ||
            !plan_weight(p + ".attn_v.weight", H, H, bw.wv) ||
            !plan_weight(p + ".attn_out.weight", H, H, bw.wo) ||
            !plan_weight(p + ".ffn_gate.weight", F, H, bw.w_gate) ||
            !plan_weight(p + ".ffn_up.weight", F, H, bw.w_up) ||
            !plan_weight(p + ".ffn_down.weight", H, F, bw.w_down)) {
            unload_locked();
            return false;
        }
    }
    if (!plan_weight("mm.patch_merger.weight", H, sm * sm * H, w_patch_merger_) ||
        !plan_weight("mm.1.weight", P, H, w_mm1_) ||
        !plan_weight("mm.2.weight", P, P, w_mm2_)) {
        unload_locked();
        return false;
    }

    // Allocate pinned host RAM if possible, otherwise fall back to normal host RAM.
    host_weights_bytes_ = total_raw;
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    void* pinned = nullptr;
    if (cudaSetDevice(cuda_dev_) == cudaSuccess &&
        cudaHostAlloc(&pinned, host_weights_bytes_, cudaHostAllocDefault) == cudaSuccess &&
        pinned != nullptr) {
        host_weights_ = static_cast<uint8_t*>(pinned);
        host_weights_pinned_ = true;
    } else {
        (void)cudaGetLastError();
        host_weights_ = static_cast<uint8_t*>(std::malloc(host_weights_bytes_));
        host_weights_pinned_ = false;
        if (!host_weights_) {
            if (have_prev && prev_dev != cuda_dev_) (void)cudaSetDevice(prev_dev);
            (void)cudaGetLastError();
            err = "mmproj host weight allocation failed (" + std::to_string(host_weights_bytes_) + " bytes)";
            unload_locked();
            return false;
        }
    }
    if (have_prev && prev_dev != cuda_dev_) (void)cudaSetDevice(prev_dev);
    (void)cudaGetLastError();

    for (const auto& pw : pending) {
        if (!gguf.read_tensor(pw.name, host_weights_ + pw.dst->offset, pw.dst->nbytes, err)) {
            unload_locked();
            return false;
        }
    }

    loaded_.store(true, std::memory_order_release);
    return true;
}

bool NcMmprojEncoder::probe_image_bytes(const uint8_t* raw, size_t raw_len, int& out_tokens,
                                        std::string& err) const {
    out_tokens = 0;
    if (!loaded_.load(std::memory_order_acquire)) { err = "mmproj encoder not loaded"; return false; }
    if (!raw || raw_len == 0) { err = "empty image bytes"; return false; }
    if (raw_len > (size_t)INT_MAX) { err = "image payload too large"; return false; }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(raw, (int)raw_len, &w, &h, &comp)) {
        err = "failed to decode image header";
        return false;
    }
    if (!nc_normalize_probed_image_size(raw, raw_len, w, h, err)) {
        return false;
    }
    const NcVisionGridSpec grid = nc_vision_grid_for_size(
        w, h, cfg_.image_size, cfg_.patch_size, cfg_.spatial_merge_size, has_img_break_);
    if (grid.n_tokens <= 0) {
        err = "invalid image dimensions";
        return false;
    }
    out_tokens = grid.n_tokens;
    return true;
}

bool NcMmprojEncoder::encode_image_bytes(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
                                         int& out_tokens, std::string& err, bool* out_bad_input) const {
    if (out_bad_input) *out_bad_input = false;
    if (!raw || raw_len == 0) {
        if (out_bad_input) *out_bad_input = true;
        err = "empty image bytes";
        return false;
    }
    if (raw_len > (size_t)INT_MAX) {
        if (out_bad_input) *out_bad_input = true;
        err = "image payload too large";
        return false;
    }
    int w = 0, h = 0, ch = 0;
    uint8_t* rgb = stbi_load_from_memory(raw, (int)raw_len, &w, &h, &ch, 3);
    if (!rgb) {
        if (out_bad_input) *out_bad_input = true;
        err = "failed to decode image bytes";
        return false;
    }
    bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
    stbi_image_free(rgb);
    return ok;
}

bool NcMmprojEncoder::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                        int& out_tokens, std::string& err) const {
    int w = 0, h = 0, ch = 0;
    uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!rgb) {
        err = "failed to decode image file: " + path;
        return false;
    }
    bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
    stbi_image_free(rgb);
    return ok;
}

bool NcMmprojEncoder::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                       int& out_tokens, std::string& err) const {
    if (url.rfind("data:image/", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
        std::vector<uint8_t> raw = nc_decode_base64(url.data() + comma + 1, url.size() - comma - 1);
        return encode_image_bytes(raw.data(), raw.size(), out_bf16, out_tokens, err);
    }
    err = "image_url over HTTP must use a data:image/...;base64,... URI";
    return false;
}

bool NcMmprojEncoder::encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                                 std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
    std::lock_guard<std::mutex> gpu_lk(gpu_mu_);
    if (!loaded_.load(std::memory_order_acquire)) { err = "mmproj encoder not loaded"; return false; }
    if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

    const auto t_start = std::chrono::steady_clock::now();

    // Pixtral bicubic image preparation (a = -0.75, half-pixel centers, clamp edge rule, no clipping),
    // computed as a separable two-pass float filter (parallelized across rows for large images).
    const NcVisionGridSpec grid = nc_vision_grid_for_size(
        src_w, src_h, cfg_.image_size, cfg_.patch_size, cfg_.spatial_merge_size, has_img_break_);
    if (grid.dst_w <= 0 || grid.dst_h <= 0 || grid.n_tokens <= 0) {
        err = "invalid vision grid dimensions";
        return false;
    }
    const int dst_w = grid.dst_w;
    const int dst_h = grid.dst_h;
    struct Tap { int p[4]; float w[4]; };
    auto taps = [](int n, int m) {
        std::vector<Tap> t((size_t)m);
        constexpr float A = -0.75f;
        for (int i = 0; i < m; ++i) {
            const double z = (i + 0.5) * ((double)n / m) - 0.5;
            const int b0 = (int)std::floor(z);
            const float x = (float)(z - b0);
            const float y = 1.0f - x;
            for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
            float* w = t[(size_t)i].w;
            w[0] = A * x * y * y;
            w[1] = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
            w[2] = ((A + 2.0f) * y - (A + 3.0f)) * y * y + 1.0f;
            w[3] = 1.0f - w[0] - w[1] - w[2];
        }
        return t;
    };
    const auto TX = taps(src_w, dst_w);
    const auto TY = taps(src_h, dst_h);

    const bool large_img = ((size_t)src_w * (size_t)src_h >= 262144u) ||
                           ((size_t)dst_w * (size_t)dst_h >= 262144u);
    const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const unsigned max_cpu_threads = large_img ? std::min(hw_threads, 8u) : 1u;
    auto parallel_rows = [&](int n_rows, auto&& fn) {
        const unsigned nt = std::min(max_cpu_threads, (unsigned)std::max(1, n_rows / 16));
        if (nt <= 1u) {
            fn(0, n_rows);
            return;
        }
        std::vector<std::thread> threads;
        threads.reserve(nt - 1u);
        struct Joiner {  // also when starting a thread throws
            std::vector<std::thread>& t;
            ~Joiner() { for (auto& th : t) th.join(); }
        } joiner{threads};
        for (unsigned ti = 1u; ti < nt; ++ti) {
            const int y0 = (int)((size_t)n_rows * ti / nt);
            const int y1 = (int)((size_t)n_rows * (ti + 1u) / nt);
            threads.emplace_back([&, y0, y1]() { fn(y0, y1); });
        }
        fn(0, (int)((size_t)n_rows / nt));
    };

    // Pass 1: horizontal resample [src_h, src_w, 3] -> [src_h, dst_w, 3].
    std::vector<float> tmp_h((size_t)src_h * (size_t)dst_w * 3u);
    parallel_rows(src_h, [&](int y0, int y1) {
        for (int sy = y0; sy < y1; ++sy) {
            const uint8_t* srow = rgb + (size_t)sy * (size_t)src_w * 3u;
            float* drow = tmp_h.data() + (size_t)sy * (size_t)dst_w * 3u;
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                const uint8_t* p0 = srow + (size_t)tx.p[0] * 3u;
                const uint8_t* p1 = srow + (size_t)tx.p[1] * 3u;
                const uint8_t* p2 = srow + (size_t)tx.p[2] * 3u;
                const uint8_t* p3 = srow + (size_t)tx.p[3] * 3u;
                const float w0 = tx.w[0], w1 = tx.w[1], w2 = tx.w[2], w3 = tx.w[3];
                float* out_px = drow + (size_t)x * 3u;
                out_px[0] = (float)p0[0] * w0 + (float)p1[0] * w1 + (float)p2[0] * w2 + (float)p3[0] * w3;
                out_px[1] = (float)p0[1] * w0 + (float)p1[1] * w1 + (float)p2[1] * w2 + (float)p3[1] * w3;
                out_px[2] = (float)p0[2] * w0 + (float)p1[2] * w1 + (float)p2[2] * w2 + (float)p3[2] * w3;
            }
        }
    });

    // Pass 2: vertical resample + normalize + CHW transpose [3, dst_h, dst_w].
    std::vector<float> img((size_t)3u * (size_t)dst_h * (size_t)dst_w);
    const size_t plane = (size_t)dst_h * (size_t)dst_w;
    const float m0 = cfg_.image_mean[0], m1 = cfg_.image_mean[1], m2 = cfg_.image_mean[2];
    const float s0 = cfg_.image_std[0],  s1 = cfg_.image_std[1],  s2 = cfg_.image_std[2];
    parallel_rows(dst_h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const Tap& ty = TY[(size_t)y];
            const float* r0 = tmp_h.data() + (size_t)ty.p[0] * (size_t)dst_w * 3u;
            const float* r1 = tmp_h.data() + (size_t)ty.p[1] * (size_t)dst_w * 3u;
            const float* r2 = tmp_h.data() + (size_t)ty.p[2] * (size_t)dst_w * 3u;
            const float* r3 = tmp_h.data() + (size_t)ty.p[3] * (size_t)dst_w * 3u;
            const float w0 = ty.w[0], w1 = ty.w[1], w2 = ty.w[2], w3 = ty.w[3];
            float* o0 = img.data() + (size_t)y * (size_t)dst_w;
            float* o1 = o0 + plane;
            float* o2 = o1 + plane;
            for (int x = 0; x < dst_w; ++x) {
                const size_t x3 = (size_t)x * 3u;
                const float v0 = r0[x3 + 0] * w0 + r1[x3 + 0] * w1 + r2[x3 + 0] * w2 + r3[x3 + 0] * w3;
                const float v1 = r0[x3 + 1] * w0 + r1[x3 + 1] * w1 + r2[x3 + 1] * w2 + r3[x3 + 1] * w3;
                const float v2 = r0[x3 + 2] * w0 + r1[x3 + 2] * w1 + r2[x3 + 2] * w2 + r3[x3 + 2] * w3;
                o0[x] = (v0 / 255.0f - m0) / s0;
                o1[x] = (v1 / 255.0f - m1) / s1;
                o2[x] = (v2 / 255.0f - m2) / s2;
            }
        }
    });
    tmp_h.clear();
    tmp_h.shrink_to_fit();

    const auto t_gpu_start = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t_gpu_start - t_start).count();

    const int ps = cfg_.patch_size;
    const int nh = grid.nh;
    const int nw = grid.nw;
    const int N = nh * nw;
    const int H = cfg_.hidden_size;
    const int F = cfg_.ffn_size;
    const int P = cfg_.projection_dim;
    const int n_heads = cfg_.head_count;
    const int hd = H / n_heads;
    const int sm = cfg_.spatial_merge_size;
    const int mh = grid.mh;
    const int mw = grid.mw;
    const int M = mh * mw;
    const int patch_elems = 3 * ps * ps;
    const int merge_in_dim = sm * sm * H;

    auto chk_cuda = [&](cudaError_t ce, const char* what) -> bool {
        if (ce == cudaSuccess) return true;
        (void)cudaGetLastError();
        err = std::string("mmproj ") + what + ": " + cudaGetErrorString(ce);
        return false;
    };
    auto chk_cublas = [&](cublasStatus_t st, const char* what) -> bool {
        if (st == CUBLAS_STATUS_SUCCESS) return true;
        err = std::string("mmproj ") + what + " failed (status=" + std::to_string((int)st) + ")";
        return false;
    };

    if (!chk_cuda(cudaSetDevice(cuda_dev_), "cudaSetDevice")) return false;

    static constexpr int kSlots = PersistentCuda::kSlots;
    if (!cuda_ctx_) {
        PersistentCuda* ctx = new PersistentCuda();
        bool ok =
            chk_cuda(cudaStreamCreateWithFlags(&ctx->mm_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(mm)") &&
            chk_cuda(cudaStreamCreateWithFlags(&ctx->copy_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(copy)") &&
            chk_cublas(cublasCreate(&ctx->cublas), "cublasCreate") &&
            chk_cublas(cublasSetStream(ctx->cublas, ctx->mm_stream), "cublasSetStream");
        for (int i = 0; ok && i < kSlots; ++i) {
            ok = chk_cuda(cudaEventCreateWithFlags(&ctx->ev_copy_done[i], cudaEventDisableTiming), "cudaEventCreate(copy)") &&
                 chk_cuda(cudaEventCreateWithFlags(&ctx->ev_slot_free[i], cudaEventDisableTiming), "cudaEventCreate(free)");
        }
        if (!ok) {
            delete ctx;
            return false;
        }
        (void)cudaFuncSetAttribute(k_flash_attn_f16_d128,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
        cuda_ctx_ = ctx;
    }
    PersistentCuda& ctx = *cuda_ctx_;
    // After an error the next picture starts with new streams, events and a new cuBLAS handle.
    // Declared before the buffers, so these are freed first.
    struct DropOnError {
        PersistentCuda*& ctx;
        bool ok = false;
        ~DropOnError() { if (!ok) { delete ctx; ctx = nullptr; } }
    } drop_on_error{cuda_ctx_};

    const bool use_flash_d128 = (hd == 128);
    const size_t buf1_elems = std::max<size_t>({
        (size_t)N * (size_t)F,
        (size_t)3u * (size_t)N * (size_t)H,
        (size_t)N * (size_t)patch_elems,
        (size_t)M * (size_t)merge_in_dim,
        (size_t)M * (size_t)P
    });
    const size_t buf2_elems = std::max<size_t>({
        (size_t)N * (size_t)F,
        (size_t)(3u * (size_t)N * (size_t)H + 1u) / 2u,
        (size_t)N * (size_t)patch_elems,
        (size_t)M * (size_t)H,
        (size_t)M * (size_t)P
    });
    const size_t scores_cap_elems = use_flash_d128
        ? 0u
        : std::max<size_t>(
              (size_t)N,
              std::min<size_t>((size_t)N * (size_t)N * (size_t)std::min(n_heads, 4), (size_t)12u * 1024u * 1024u));

    std::vector<float> p2;
    GpuBuffers ws;
    ws.mm_stream = ctx.mm_stream;
    ws.copy_stream = ctx.copy_stream;

    bool alloc_ok =
        cudaMalloc(&ws.d_w, max_w_elems_ * sizeof(__half)) == cudaSuccess &&
        cudaMalloc(&ws.d_norms, norms_buf_.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_x, (size_t)N * (size_t)H * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_xn, (size_t)N * (size_t)H * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_buf1, buf1_elems * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_buf2, buf2_elems * sizeof(float)) == cudaSuccess;
    if (alloc_ok && scores_cap_elems > 0) {
        alloc_ok = cudaMalloc(&ws.d_scores, scores_cap_elems * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&ws.d_scores_h, scores_cap_elems * sizeof(__half)) == cudaSuccess;
    }
    if (alloc_ok && max_quant_raw_bytes_ > 0) {
        for (int i = 0; alloc_ok && i < kSlots; ++i) {
            alloc_ok = cudaMalloc(&ws.d_raw[i], max_quant_raw_bytes_) == cudaSuccess;
        }
    }
    if (!alloc_ok) {
        (void)cudaGetLastError();
        err = "mmproj temporary CUDA alloc failed";
        return false;
    }

    auto is_gpu_dequant = [](NcQuantType qt) -> bool {
        return qt == NcQuantType::Q8_0 || qt == NcQuantType::F16;
    };

    // Pre-build linear weight execution schedule for 3-slot asynchronous H2D prefetching.
    std::vector<const RawWeight*> weight_schedule;
    weight_schedule.reserve((size_t)cfg_.block_count * 7u + 4u);
    weight_schedule.push_back(&w_patch_embd_);
    for (int bi = 0; bi < cfg_.block_count; ++bi) {
        const BlockWeights& bw = blocks_[(size_t)bi];
        weight_schedule.push_back(&bw.wq);
        weight_schedule.push_back(&bw.wk);
        weight_schedule.push_back(&bw.wv);
        weight_schedule.push_back(&bw.wo);
        weight_schedule.push_back(&bw.w_gate);
        weight_schedule.push_back(&bw.w_up);
        weight_schedule.push_back(&bw.w_down);
    }
    weight_schedule.push_back(&w_patch_merger_);
    weight_schedule.push_back(&w_mm1_);
    weight_schedule.push_back(&w_mm2_);

    std::vector<int> sched_slot(weight_schedule.size(), -1);
    size_t sched_next_prefetch = 0;
    size_t sched_cur = 0;
    int next_slot = 0;
    int inflight = 0;

    auto pump_prefetch = [&]() -> bool {
        while (inflight < kSlots && sched_next_prefetch < weight_schedule.size()) {
            const RawWeight* pw = weight_schedule[sched_next_prefetch];
            if (!is_gpu_dequant(pw->qtype)) {
                ++sched_next_prefetch;
                continue;
            }
            const int slot = next_slot;
            next_slot = (next_slot + 1) % kSlots;
            if (!chk_cuda(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_slot_free[slot], 0), "copy wait slot_free") ||
                !chk_cuda(cudaMemcpyAsync(ws.d_raw[slot], host_weights_ + pw->offset, pw->nbytes,
                                          cudaMemcpyHostToDevice, ctx.copy_stream), "H2D raw weight") ||
                !chk_cuda(cudaEventRecord(ctx.ev_copy_done[slot], ctx.copy_stream), "record copy_done")) {
                return false;
            }
            sched_slot[sched_next_prefetch] = slot;
            ++sched_next_prefetch;
            ++inflight;
        }
        return true;
    };

    auto gpu_linear = [&](const RawWeight& w, const __half* d_in_h, int rows, int in_d, int out_d,
                          float* d_out, float alpha = 1.0f) -> bool {
        if (w.out_d != out_d || w.in_d != in_d) {
            err = "mmproj linear dim mismatch";
            return false;
        }
        if (sched_cur >= weight_schedule.size() || weight_schedule[sched_cur] != &w) {
            err = "mmproj internal weight schedule mismatch";
            return false;
        }
        const int slot = sched_slot[sched_cur++];
        const size_t n_elems = (size_t)out_d * (size_t)in_d;
        const __half* w_ptr = ws.d_w;
        bool release_after_gemm = false;

        if (is_gpu_dequant(w.qtype)) {
            if (slot < 0) {
                err = "mmproj weight slot not prefetched";
                return false;
            }
            if (!chk_cuda(cudaStreamWaitEvent(ctx.mm_stream, ctx.ev_copy_done[slot], 0), "mm wait copy_done")) {
                return false;
            }
            if (w.qtype == NcQuantType::Q8_0) {
                k_dequant_q8_0_f16<<<grid_for(n_elems), 256, 0, ctx.mm_stream>>>(ws.d_raw[slot], ws.d_w, n_elems);
                if (!chk_cuda(cudaGetLastError(), "dequant q8_0->f16 launch") ||
                    !chk_cuda(cudaEventRecord(ctx.ev_slot_free[slot], ctx.mm_stream), "record slot_free")) {
                    return false;
                }
                --inflight;
                if (!pump_prefetch()) return false;
                w_ptr = ws.d_w;
            } else {
                // F16 weight: use directly from d_raw[slot] without conversion; release slot after GEMM.
                w_ptr = reinterpret_cast<const __half*>(ws.d_raw[slot]);
                release_after_gemm = true;
            }
        } else if (w.qtype == NcQuantType::F32) {
            std::vector<uint16_t> tmp_h(n_elems);
            const float* src = reinterpret_cast<const float*>(host_weights_ + w.offset);
            for (size_t i = 0; i < n_elems; ++i) tmp_h[i] = host_f32_to_f16(src[i]);
            if (!chk_cuda(cudaMemcpyAsync(ws.d_w, tmp_h.data(), n_elems * sizeof(uint16_t),
                                          cudaMemcpyHostToDevice, ctx.mm_stream), "H2D F32->F16 weight") ||
                !chk_cuda(cudaStreamSynchronize(ctx.mm_stream), "sync F32->F16 weight")) {
                return false;
            }
            w_ptr = ws.d_w;
        } else {
            // Fallback CPU dequantization for uncommon quant types.
            std::vector<float> tmp_f(n_elems);
            const int64_t K = w.row_k;
            const int64_t n_rows = (K > 0) ? ((int64_t)n_elems / K) : 1;
            const size_t rb = nc_qtype_row_bytes(w.qtype, K);
            if (rb == 0) {
                err = "unsupported GGUF weight type in encode";
                return false;
            }
            const uint8_t* src = host_weights_ + w.offset;
            for (int64_t r = 0; r < n_rows; ++r) {
                if (!nc_dq::dequant_row_f32(w.qtype, src + (size_t)r * rb, tmp_f.data() + (size_t)r * (size_t)K, K)) {
                    err = "failed CPU fallback dequant_row_f32";
                    return false;
                }
            }
            std::vector<uint16_t> tmp_h(n_elems);
            for (size_t i = 0; i < n_elems; ++i) tmp_h[i] = host_f32_to_f16(tmp_f[i]);
            if (!chk_cuda(cudaMemcpyAsync(ws.d_w, tmp_h.data(), n_elems * sizeof(uint16_t),
                                          cudaMemcpyHostToDevice, ctx.mm_stream), "H2D fallback weight") ||
                !chk_cuda(cudaStreamSynchronize(ctx.mm_stream), "sync fallback weight")) {
                return false;
            }
            w_ptr = ws.d_w;
        }

        // Split very large GEMMs along rows to keep each launch well under Windows TDR limits.
        const double flops_per_row = 2.0 * (double)out_d * (double)in_d;
        const int max_rows = std::max(1, (int)std::min((double)rows, 512.0e9 / std::max(1.0, flops_per_row)));
        const float zero = 0.0f;
        for (int r0 = 0; r0 < rows; r0 += max_rows) {
            const int cur_rows = std::min(max_rows, rows - r0);
            if (!chk_cublas(cublasGemmEx(ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                         out_d, cur_rows, in_d, &alpha,
                                         w_ptr, CUDA_R_16F, in_d,
                                         d_in_h + (size_t)r0 * (size_t)in_d, CUDA_R_16F, in_d, &zero,
                                         d_out + (size_t)r0 * (size_t)out_d, CUDA_R_32F, out_d,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                            "cublasGemmEx(F16->F32)")) {
                return false;
            }
        }

        if (release_after_gemm) {
            if (!chk_cuda(cudaEventRecord(ctx.ev_slot_free[slot], ctx.mm_stream), "record slot_free(f16)")) {
                return false;
            }
            --inflight;
            if (!pump_prefetch()) return false;
        }
        return true;
    };

    // Upload norms + RoPE frequencies and preprocessed image; start 3-slot weight prefetching.
    if (!chk_cuda(cudaMemcpyAsync(ws.d_norms, norms_buf_.data(), norms_buf_.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx.mm_stream), "H2D norms") ||
        !chk_cuda(cudaMemcpyAsync(ws.d_buf1, img.data(), img.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx.mm_stream), "H2D image")) {
        return false;
    }
    if (!pump_prefetch()) return false;

    // Patch embedding + pre-norm on GPU.
    __half* d_buf2_h = reinterpret_cast<__half*>(ws.d_buf2);
    __half* d_buf1_h = reinterpret_cast<__half*>(ws.d_buf1);
    __half* d_xn_h   = reinterpret_cast<__half*>(ws.d_xn);

    k_im2col_f32_to_f16<<<(unsigned)N, 128, 0, ctx.mm_stream>>>(ws.d_buf1, dst_h, dst_w, nw, ps, d_buf2_h);
    if (!chk_cuda(cudaGetLastError(), "k_im2col_f32_to_f16 launch")) return false;
    if (!gpu_linear(w_patch_embd_, d_buf2_h, N, patch_elems, H, ws.d_xn)) return false;
    k_rmsnorm_f32<<<(unsigned)N, 256, 0, ctx.mm_stream>>>(
        ws.d_xn, ws.d_norms + pre_ln_off_, H, cfg_.norm_eps, ws.d_x);
    if (!chk_cuda(cudaGetLastError(), "k_rmsnorm_f32(pre_ln) launch")) return false;

    // Fallback attention tiling geometry (used only when hd != 128).
    int attn_hc = 1;
    int attn_q_chunk = N;
    if (!use_flash_d128) {
        if ((size_t)N * (size_t)N <= scores_cap_elems) {
            attn_q_chunk = N;
            attn_hc = (int)std::min<size_t>((size_t)n_heads, scores_cap_elems / ((size_t)N * (size_t)N));
            if (attn_hc < 1) attn_hc = 1;
        } else {
            attn_hc = 1;
            attn_q_chunk = (int)std::max<size_t>(1u, scores_cap_elems / (size_t)N);
        }
    }

    const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
    const float one = 1.0f, zero = 0.0f;
    const float* d_fr = ws.d_norms + rope_fr_off_;
    const unsigned g_nh = grid_for((size_t)N * (size_t)H);
    const unsigned g_nf = grid_for((size_t)N * (size_t)F);
    const unsigned rope_blk = (unsigned)std::min(256, std::max(32, ((hd / 2) + 31) & ~31));

    float* d_q = ws.d_buf1;
    float* d_k = ws.d_buf1 + (size_t)N * (size_t)H;
    float* d_v = ws.d_buf1 + (size_t)2u * (size_t)N * (size_t)H;

    __half* d_q_h = d_buf2_h;
    __half* d_k_h = d_buf2_h + (size_t)N * (size_t)H;
    __half* d_v_h = d_buf2_h + (size_t)2u * (size_t)N * (size_t)H;

    for (int bi = 0; bi < cfg_.block_count; ++bi) {
        const BlockWeights& bw = blocks_[(size_t)bi];

        if (bi == 0) {
            k_rmsnorm_f32_to_f16<<<(unsigned)N, 256, 0, ctx.mm_stream>>>(
                ws.d_x, ws.d_norms + bw.ln1_off, H, cfg_.norm_eps, d_xn_h);
            if (!chk_cuda(cudaGetLastError(), "k_rmsnorm_f32_to_f16(ln1) launch")) return false;
        } else {
            // Fuses previous layer's FFN residual add (ws.d_buf1) with current layer's ln1.
            k_add_rmsnorm_f32_to_f16<<<(unsigned)N, 256, 0, ctx.mm_stream>>>(
                ws.d_x, ws.d_buf1, ws.d_norms + bw.ln1_off, H, cfg_.norm_eps, d_xn_h);
            if (!chk_cuda(cudaGetLastError(), "k_add_rmsnorm_f32_to_f16(ln1) launch")) return false;
        }

        if (!gpu_linear(bw.wq, d_xn_h, N, H, H, d_q) ||
            !gpu_linear(bw.wk, d_xn_h, N, H, H, d_k) ||
            !gpu_linear(bw.wv, d_xn_h, N, H, H, d_v)) {
            return false;
        }

        k_rope_2d_qk_f32_to_f16<<<(unsigned)N, rope_blk, 0, ctx.mm_stream>>>(
            d_q, d_k, d_q_h, d_k_h, nw, n_heads, hd, d_fr);
        k_f32_to_f16<<<g_nh, 256, 0, ctx.mm_stream>>>(d_v, d_v_h, (size_t)N * (size_t)H, 1.0f);
        if (!chk_cuda(cudaGetLastError(), "rope/v f16 convert launch")) return false;

        // Reuse d_xn as attention output buffer (FP16 directly for flash_d128, FP32 for fallback).
        const __half* d_wo_in = d_xn_h;
        if (use_flash_d128) {
            const int total_q_blocks = (N + 63) / 64;
            const double flops_per_q_block = 4.0 * 64.0 * (double)N * 128.0 * (double)n_heads;
            const int max_q_blocks = std::max(
                1, (int)std::min((double)total_q_blocks, 1.0e12 / std::max(1.0, flops_per_q_block)));
            for (int qb0 = 0; qb0 < total_q_blocks; qb0 += max_q_blocks) {
                const int qb_cur = std::min(max_q_blocks, total_q_blocks - qb0);
                const dim3 grid_fa((unsigned)qb_cur, (unsigned)n_heads);
                k_flash_attn_f16_d128<<<grid_fa, 128, 0, ctx.mm_stream>>>(
                    d_q_h, d_k_h, d_v_h, d_xn_h, N, H, inv_sqrt_d, qb0);
                if (!chk_cuda(cudaGetLastError(), "k_flash_attn_f16_d128 launch")) return false;
            }
        } else {
            float* d_ao = ws.d_xn;
            for (int h0 = 0; h0 < n_heads; h0 += attn_hc) {
                const int h_cur = std::min(attn_hc, n_heads - h0);
                for (int r0 = 0; r0 < N; r0 += attn_q_chunk) {
                    const int nr = std::min(attn_q_chunk, N - r0);
                    const long long s_stride = (long long)((size_t)nr * (size_t)N);
                    if (!chk_cublas(cublasGemmStridedBatchedEx(
                                        ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        N, nr, hd, &one,
                                        d_k_h + (size_t)h0 * (size_t)hd, CUDA_R_16F, H, (long long)hd,
                                        d_q_h + (size_t)r0 * (size_t)H + (size_t)h0 * (size_t)hd, CUDA_R_16F, H, (long long)hd,
                                        &zero,
                                        ws.d_scores, CUDA_R_32F, N, s_stride,
                                        h_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                    "attention QK cublasGemmStridedBatchedEx")) {
                        return false;
                    }
                    k_softmax_rows_f32_to_f16<<<(unsigned)(h_cur * nr), 256, 0, ctx.mm_stream>>>(
                        ws.d_scores, ws.d_scores_h, N, inv_sqrt_d);
                    if (!chk_cuda(cudaGetLastError(), "k_softmax_rows_f32_to_f16 launch")) return false;
                    if (!chk_cublas(cublasGemmStridedBatchedEx(
                                        ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                        hd, nr, N, &one,
                                        d_v_h + (size_t)h0 * (size_t)hd, CUDA_R_16F, H, (long long)hd,
                                        ws.d_scores_h, CUDA_R_16F, N, s_stride,
                                        &zero,
                                        d_ao + (size_t)r0 * (size_t)H + (size_t)h0 * (size_t)hd, CUDA_R_32F, H, (long long)hd,
                                        h_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                    "attention PV cublasGemmStridedBatchedEx")) {
                        return false;
                    }
                }
            }
            k_f32_to_f16<<<g_nh, 256, 0, ctx.mm_stream>>>(d_ao, d_buf2_h, (size_t)N * (size_t)H, 1.0f);
            if (!chk_cuda(cudaGetLastError(), "k_f32_to_f16(ao) launch")) return false;
            d_wo_in = d_buf2_h;
        }

        // wo into d_q (FP32) + fused residual add & ln2 -> d_xn_h.
        if (!gpu_linear(bw.wo, d_wo_in, N, H, H, d_q)) return false;
        k_add_rmsnorm_f32_to_f16<<<(unsigned)N, 256, 0, ctx.mm_stream>>>(
            ws.d_x, d_q, ws.d_norms + bw.ln2_off, H, cfg_.norm_eps, d_xn_h);
        if (!chk_cuda(cudaGetLastError(), "k_add_rmsnorm_f32_to_f16(ln2) launch")) return false;

        // FFN block: gate & up -> SwiGLU (FP32) -> f16 -> down into d_buf1 (FP32).
        if (!gpu_linear(bw.w_gate, d_xn_h, N, H, F, ws.d_buf1) ||
            !gpu_linear(bw.w_up, d_xn_h, N, H, F, ws.d_buf2)) {
            return false;
        }
        k_swiglu_inplace_f32<<<g_nf, 256, 0, ctx.mm_stream>>>(ws.d_buf1, ws.d_buf2, (size_t)N * (size_t)F);
        k_f32_to_f16<<<g_nf, 256, 0, ctx.mm_stream>>>(ws.d_buf1, d_buf2_h, (size_t)N * (size_t)F, 1.0f / kFfnScale);
        if (!chk_cuda(cudaGetLastError(), "k_swiglu/f16 launch")) return false;

        if (!gpu_linear(bw.w_down, d_buf2_h, N, F, H, ws.d_buf1, kFfnScale)) return false;
        if (bi + 1 == cfg_.block_count) {
            k_add_inplace_f32<<<g_nh, 256, 0, ctx.mm_stream>>>(ws.d_x, ws.d_buf1, (size_t)N * (size_t)H);
            if (!chk_cuda(cudaGetLastError(), "k_add_inplace_f32(ffn) launch")) return false;
        }
    }

    // Projector: mm.input_norm (FP32) -> spatial unfold (FP16) -> patch_merger -> mm.1 -> GELU(erf) -> mm.2.
    k_rmsnorm_f32<<<(unsigned)N, 256, 0, ctx.mm_stream>>>(
        ws.d_x, ws.d_norms + mm_in_norm_off_, H, cfg_.norm_eps, ws.d_xn);
    if (!chk_cuda(cudaGetLastError(), "k_rmsnorm_f32(mm_in) launch")) return false;

    k_unfold_f32_to_f16<<<(unsigned)M, 256, 0, ctx.mm_stream>>>(ws.d_xn, nw, mw, sm, H, d_buf1_h);
    if (!chk_cuda(cudaGetLastError(), "k_unfold_f32_to_f16 launch")) return false;

    if (!gpu_linear(w_patch_merger_, d_buf1_h, M, merge_in_dim, H, ws.d_buf2)) return false;
    k_f32_to_f16<<<grid_for((size_t)M * (size_t)H), 256, 0, ctx.mm_stream>>>(
        ws.d_buf2, d_buf1_h, (size_t)M * (size_t)H, 1.0f);
    if (!chk_cuda(cudaGetLastError(), "k_f32_to_f16(merger) launch")) return false;

    if (!gpu_linear(w_mm1_, d_buf1_h, M, H, P, ws.d_buf2)) return false;
    k_gelu_erf_f32_to_f16<<<grid_for((size_t)M * (size_t)P), 256, 0, ctx.mm_stream>>>(
        ws.d_buf2, d_buf1_h, (size_t)M * (size_t)P);
    if (!chk_cuda(cudaGetLastError(), "k_gelu_erf_f32_to_f16 launch")) return false;

    if (!gpu_linear(w_mm2_, d_buf1_h, M, P, P, ws.d_buf2)) return false;

    p2.resize((size_t)M * (size_t)P);
    if (!chk_cuda(cudaMemcpyAsync(p2.data(), ws.d_buf2, p2.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, ctx.mm_stream), "D2H p2") ||
        !chk_cuda(cudaStreamSynchronize(ctx.mm_stream), "final cudaStreamSynchronize(mm)") ||
        !chk_cuda(cudaStreamSynchronize(ctx.copy_stream), "final cudaStreamSynchronize(copy)")) {
        out_bf16.clear();
        out_tokens = 0;
        return false;
    }
    ws.release();
    drop_on_error.ok = true;

    const double gpu_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_gpu_start).count();

    auto is_finite_f32 = [](float v) -> bool {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return (u & 0x7F800000u) != 0x7F800000u;
    };
    double sum2 = 0.0;
    int nonfinite = 0;
    for (float v_i : p2) {
        if (!is_finite_f32(v_i)) nonfinite++;
        else sum2 += (double)v_i * v_i;
    }
    if (has_img_break_) {
        for (float v_i : img_break_) {
            if (!is_finite_f32(v_i)) nonfinite++;
        }
    }
    if (nonfinite > 0) {
        out_bf16.clear();
        out_tokens = 0;
        err = "mmproj encode produced non-finite values (" + std::to_string(nonfinite) + ")";
        return false;
    }

    out_tokens = grid.n_tokens;
    out_bf16.resize((size_t)out_tokens * (size_t)P);
    size_t wpos = 0;
    for (int my = 0; my < mh; ++my) {
        for (int mx = 0; mx < mw; ++mx) {
            const float* src = p2.data() + (size_t)(my * mw + mx) * (size_t)P;
            for (int d = 0; d < P; ++d) {
                out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
            }
        }
        if (has_img_break_ && my + 1 < mh) {
            for (int d = 0; d < P; ++d) {
                out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
            }
        }
    }

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=0) in %.2fs (cpu=%.1fms, gpu=%.1fms)\n",
                 dst_w, dst_h, nw, nh, out_tokens,
                 std::sqrt(sum2 / std::max<size_t>(1u, p2.size())), elapsed_s, cpu_ms, gpu_ms);
    return true;
}

}  // namespace strata::nemochonk
