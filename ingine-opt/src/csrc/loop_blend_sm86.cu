// src/csrc/loop_blend_sm86.cu
//
// Fused `sm_86` CUDA kernels for the Inkling-2-Mini loop controller:
//   - pair_rms_norm_cuda
//   - blend_rms_norm_cuda
//   - up_blend_rms_cuda (fused bf16/int8 -> blend -> RMSNorm; 2-kernel design)
//
// Implemented per the SPEC (Part 2). All math is fp32 with explicit non-fused
// mul/add for the blend (matching `enable_fp_fusion=False` in the Triton
// reference), non-FTZ `rsqrt.approx.f32`, and IEEE-rounded division. No
// Hopper/Blackwell PTX; compiles for `-gencode arch=compute_86,code=sm_86`.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>
#include <optional>

#if defined(__has_include) && __has_include("ops_sm86.h")
#include "ops_sm86.h"
#else
// Fallback declarations (identical prototypes to ops_sm86.h) so this file
// compiles even before pi-2 writes the shared header.
namespace inkling2_sm86 {
torch::Tensor pair_rms_norm_cuda(const torch::Tensor& dest, const torch::Tensor& message, double eps);
torch::Tensor blend_rms_norm_cuda(const torch::Tensor& dest, const torch::Tensor& message,
                                  const torch::Tensor& gain_forget, const torch::Tensor& norm_weight,
                                  double norm_eps);
torch::Tensor up_blend_rms_cuda(const torch::Tensor& hidden, const torch::Tensor& up_weight,
                                const std::optional<torch::Tensor>& up_scale,
                                const torch::Tensor& dest, const torch::Tensor& message,
                                const torch::Tensor& norm_weight, double norm_eps);
}  // namespace inkling2_sm86
#endif

namespace inkling2_sm86 {

static constexpr int kFastD = 2304;      // Inkling-2-Mini TP2 hidden size
static constexpr int kFastThreads = 288;  // 9 warps, 8 channels/thread
static constexpr int kTileC = 64;        // channels per kernel-1 CTA
static constexpr int kTokenBlock = 32;   // tokens staged in smem per chunk
static constexpr int kUpThreads = 256;   // 8 warps, 4 threads per channel

// ---------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------

// Non-FTZ rsqrt.approx.f32, as emitted by cute.math.rsqrt (see norm.py).
__device__ __forceinline__ float rsqrt_nonftz(float x) {
    float y;
    asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float bf16_lo(uint32_t w) {  // low bf16 -> fp32
    return __uint_as_float(w << 16);
}
__device__ __forceinline__ float bf16_hi(uint32_t w) {  // high bf16 -> fp32
    return __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf162(float lo, float hi) {
    __nv_bfloat162 p = __float22bfloat162_rn(make_float2(lo, hi));
    return *reinterpret_cast<uint32_t*>(&p);
}

__device__ __forceinline__ uint4 pack8_bf16(const float v[8]) {
    return make_uint4(
        pack_bf162(v[0], v[1]), pack_bf162(v[2], v[3]),
        pack_bf162(v[4], v[5]), pack_bf162(v[6], v[7]));
}

// 9-warp (288-thread) block reduction of two fp32 partials, one barrier;
// both results identical in every thread.
__device__ __forceinline__ void block_reduce_sum2(float& a, float& b, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
    }
    if (lane == 0) {
        sh[warp * 2] = a;
        sh[warp * 2 + 1] = b;
    }
    __syncthreads();
    a = 0.0f;
    b = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        a += sh[i * 2];
        b += sh[i * 2 + 1];
    }
}

// 9-warp (288-thread) block reduction of one fp32 partial, one barrier.
__device__ __forceinline__ float block_reduce_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) t += sh[i];
    return t;
}

// ---------------------------------------------------------------------------
// pair_rms_norm
// ---------------------------------------------------------------------------

// 288 threads (9 warps), 8 channels per thread, D == 2304.
__global__ void pair_rms_norm_fast_kernel(
    const float* __restrict__ dest,      // [S, T, D] fp32, stride(0) may be 0
    const float* __restrict__ message,   // [S, T, D] fp32, contiguous
    uint8_t* __restrict__ out_bytes,     // bf16 [S, T, 2*D]
    int T, int D, int64_t stride_dest_s, float eps)
{
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const float* dest_row = dest + (int64_t)s * stride_dest_s + (int64_t)t * D;
    const float* msg_row = message + ((int64_t)s * T + t) * (int64_t)D;
    uint8_t* out_row = out_bytes + ((int64_t)s * T + t) * (2 * (int64_t)D) * 2;

    const int c0 = threadIdx.x * 8;
    const float4 d0 = *reinterpret_cast<const float4*>(dest_row + c0);
    const float4 d1 = *reinterpret_cast<const float4*>(dest_row + c0 + 4);
    const float4 m0 = *reinterpret_cast<const float4*>(msg_row + c0);
    const float4 m1 = *reinterpret_cast<const float4*>(msg_row + c0 + 4);
    const float dvec[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    const float mvec[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sd = fmaf(dvec[i], dvec[i], sd);
        sm = fmaf(mvec[i], mvec[i], sm);
    }
    __shared__ float sh[18];
    block_reduce_sum2(sd, sm, sh);
    const float dest_rstd = rsqrt_nonftz(__fdiv_rn(sd, (float)D) + eps);
    const float msg_rstd = rsqrt_nonftz(__fdiv_rn(sm, (float)D) + eps);
    float out_lo[8], out_hi[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_lo[i] = __fmul_rn(dvec[i], dest_rstd);
        out_hi[i] = __fmul_rn(mvec[i], msg_rstd);
    }
    *reinterpret_cast<uint4*>(out_row + (int64_t)c0 * 2) = pack8_bf16(out_lo);
    *reinterpret_cast<uint4*>(out_row + ((int64_t)D + c0) * 2) = pack8_bf16(out_hi);
}

// Generic path (any D), 288 threads, scalar loads.
__global__ void pair_rms_norm_generic_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    uint8_t* __restrict__ out_bytes,
    int T, int D, int64_t stride_dest_s, float eps)
{
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const float* dest_row = dest + (int64_t)s * stride_dest_s + (int64_t)t * D;
    const float* msg_row = message + ((int64_t)s * T + t) * (int64_t)D;
    nv_bfloat16* out_row = reinterpret_cast<nv_bfloat16*>(
        out_bytes + ((int64_t)s * T + t) * (2 * (int64_t)D) * 2);
    float sd = 0.0f, sm = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float d = dest_row[c];
        const float m = msg_row[c];
        sd = fmaf(d, d, sd);
        sm = fmaf(m, m, sm);
    }
    __shared__ float sh[18];
    block_reduce_sum2(sd, sm, sh);
    const float dest_rstd = rsqrt_nonftz(__fdiv_rn(sd, (float)D) + eps);
    const float msg_rstd = rsqrt_nonftz(__fdiv_rn(sm, (float)D) + eps);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        out_row[c] = __float2bfloat16_rn(__fmul_rn(dest_row[c], dest_rstd));
        out_row[D + c] = __float2bfloat16_rn(__fmul_rn(msg_row[c], msg_rstd));
    }
}

// ---------------------------------------------------------------------------
// blend_rms_norm
// ---------------------------------------------------------------------------

// 288 threads (9 warps), 8 channels per thread, D == 2304.
__global__ void blend_rms_norm_fast_kernel(
    const float* __restrict__ dest,       // [S, T, D] fp32, stride(0) may be 0
    const float* __restrict__ message,    // [S, T, D] fp32, contiguous
    const float* __restrict__ gain_forget,  // [S, T, 2*D] fp32, contiguous
    const uint8_t* __restrict__ norm_weight,  // fp32 or bf16 [S, D], stride(0) may be 0
    bool norm_weight_is_bf16,
    uint8_t* __restrict__ out_bytes,      // bf16 [S, T, D]
    int T, int D, int64_t stride_dest_s, int64_t stride_w_s, float eps)
{
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const float* dest_row = dest + (int64_t)s * stride_dest_s + (int64_t)t * D;
    const float* msg_row = message + ((int64_t)s * T + t) * (int64_t)D;
    const float* gf_row = gain_forget + ((int64_t)s * T + t) * (2 * (int64_t)D);
    uint8_t* out_row = out_bytes + ((int64_t)s * T + t) * (int64_t)D * 2;

    const int c0 = threadIdx.x * 8;
    const float4 d0 = *reinterpret_cast<const float4*>(dest_row + c0);
    const float4 d1 = *reinterpret_cast<const float4*>(dest_row + c0 + 4);
    const float4 m0 = *reinterpret_cast<const float4*>(msg_row + c0);
    const float4 m1 = *reinterpret_cast<const float4*>(msg_row + c0 + 4);
    const float4 g0 = *reinterpret_cast<const float4*>(gf_row + c0);
    const float4 g1 = *reinterpret_cast<const float4*>(gf_row + c0 + 4);
    const float4 f0 = *reinterpret_cast<const float4*>(gf_row + D + c0);
    const float4 f1 = *reinterpret_cast<const float4*>(gf_row + D + c0 + 4);
    const float dvec[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    const float mvec[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
    const float gain[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const float forget[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
    float x[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float t_gain = tanhf(gain[i]);
        const float t_forget = tanhf(forget[i]);
        // (1 - tanh(forget)) * dest + tanh(gain) * message, no FMA fusion
        x[i] = __fadd_rn(
            __fmul_rn(1.0f - t_forget, dvec[i]),
            __fmul_rn(t_gain, mvec[i]));
        ss = __fadd_rn(ss, __fmul_rn(x[i], x[i]));
    }
    __shared__ float sh[9];
    ss = block_reduce_sum(ss, sh);
    const float rstd = rsqrt_nonftz(__fdiv_rn(ss, (float)D) + eps);
    float w[8];
    if (norm_weight_is_bf16) {
        const nv_bfloat16* w_row =
            reinterpret_cast<const nv_bfloat16*>(norm_weight) + (int64_t)s * stride_w_s;
        const uint4 wp = *reinterpret_cast<const uint4*>(w_row + c0);
        w[0] = bf16_lo(wp.x); w[1] = bf16_hi(wp.x); w[2] = bf16_lo(wp.y); w[3] = bf16_hi(wp.y);
        w[4] = bf16_lo(wp.z); w[5] = bf16_hi(wp.z); w[6] = bf16_lo(wp.w); w[7] = bf16_hi(wp.w);
    } else {
        const float* w_row =
            reinterpret_cast<const float*>(norm_weight) + (int64_t)s * stride_w_s;
        const float4 w0 = *reinterpret_cast<const float4*>(w_row + c0);
        const float4 w1 = *reinterpret_cast<const float4*>(w_row + c0 + 4);
        w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
        w[4] = w1.x; w[5] = w1.y; w[6] = w1.z; w[7] = w1.w;
    }
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = __fmul_rn(__fmul_rn(x[i], rstd), w[i]);
    *reinterpret_cast<uint4*>(out_row + (int64_t)c0 * 2) = pack8_bf16(y);
}

// Generic path (any D), 288 threads, scalar loads.
__global__ void blend_rms_norm_generic_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const float* __restrict__ gain_forget,
    const uint8_t* __restrict__ norm_weight,
    bool norm_weight_is_bf16,
    uint8_t* __restrict__ out_bytes,
    int T, int D, int64_t stride_dest_s, int64_t stride_w_s, float eps)
{
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const float* dest_row = dest + (int64_t)s * stride_dest_s + (int64_t)t * D;
    const float* msg_row = message + ((int64_t)s * T + t) * (int64_t)D;
    const float* gf_row = gain_forget + ((int64_t)s * T + t) * (2 * (int64_t)D);
    nv_bfloat16* out_row = reinterpret_cast<nv_bfloat16*>(
        out_bytes + ((int64_t)s * T + t) * (int64_t)D * 2);
    float ss = 0.0f;
    // Two passes over the row (reduction then scale-store); D is small enough.
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float t_gain = tanhf(gf_row[c]);
        const float t_forget = tanhf(gf_row[D + c]);
        const float x = __fadd_rn(
            __fmul_rn(1.0f - t_forget, dest_row[c]),
            __fmul_rn(t_gain, msg_row[c]));
        ss = __fadd_rn(ss, __fmul_rn(x, x));
    }
    __shared__ float sh[9];
    ss = block_reduce_sum(ss, sh);
    const float rstd = rsqrt_nonftz(__fdiv_rn(ss, (float)D) + eps);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float t_gain = tanhf(gf_row[c]);
        const float t_forget = tanhf(gf_row[D + c]);
        const float x = __fadd_rn(
            __fmul_rn(1.0f - t_forget, dest_row[c]),
            __fmul_rn(t_gain, msg_row[c]));
        float w;
        if (norm_weight_is_bf16) {
            w = __bfloat162float(
                reinterpret_cast<const nv_bfloat16*>(norm_weight)
                    [(int64_t)s * stride_w_s + c]);
        } else {
            w = reinterpret_cast<const float*>(norm_weight)
                [(int64_t)s * stride_w_s + c];
        }
        out_row[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x, rstd), w));
    }
}

// ---------------------------------------------------------------------------
// up_blend_rms (fused): kernel 1 (tile dot + blend) and kernel 2 (finish)
// ---------------------------------------------------------------------------
//
// Kernel 1: one CTA per (tile of 64 channels, stream s). Loads hidden once per
// chunk of tokens into smem (fp32), keeps the thread's half-row of the two
// weight rows (gain = row c, forget = row D + c) in registers, computes the
// dot products against all tokens in the chunk, blends them with dest/message,
// writes x to blend_buf and reduces partial sum(x^2) per tile into part_ss.
// Kernel 2: one CTA per (token, stream); deterministic tile-order sum of the
// partials, then scale + normalize + store.
// ---------------------------------------------------------------------------

template <bool kInt8>
__global__ void up_blend_part_kernel(
    const nv_bfloat16* __restrict__ hidden,   // [S, T, 64] bf16, contiguous
    const uint8_t* __restrict__ up_weight,    // [S, 2D, 64] bf16 or int8
    const float* __restrict__ up_scale,       // [S, 2D] fp32 or nullptr (int8 path)
    const float* __restrict__ dest,           // [S, T, D] fp32, stride(0) may be 0
    const float* __restrict__ message,        // [S, T, D] fp32, contiguous
    float* __restrict__ blend_buf,            // [S, T, D] fp32 (out)
    float* __restrict__ part_ss,              // [S, N_TILES, T] fp32 (out)
    int T, int D, int64_t stride_dest_s)
{
    const int tile = blockIdx.x;
    const int s = blockIdx.y;
    const int c0 = tile * kTileC;
    const int chan = threadIdx.x >> 2;   // 0..63
    const int sub = threadIdx.x & 3;     // 0..3
    const int c = c0 + chan;             // channel
    const int N_TILES = gridDim.x;
    const bool c_valid = (c < D);

    // Packed per-thread weights: 16 of the 64 R values of the two rows.
    uint32_t wg[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}, wf[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t wi_g[4] = {0u, 0u, 0u, 0u}, wi_f[4] = {0u, 0u, 0u, 0u};
    float g_scale = 0.0f, f_scale = 0.0f;
    if constexpr (kInt8) {
        if (c_valid) {
            const uint8_t* gw = up_weight + ((int64_t)s * (2 * (int64_t)D) + c) * 64 + sub * 16;
            const uint8_t* fw = up_weight + ((int64_t)s * (2 * (int64_t)D) + D + c) * 64 + sub * 16;
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gw));
            const uint4 fv = __ldg(reinterpret_cast<const uint4*>(fw));
            wi_g[0] = gv.x; wi_g[1] = gv.y; wi_g[2] = gv.z; wi_g[3] = gv.w;
            wi_f[0] = fv.x; wi_f[1] = fv.y; wi_f[2] = fv.z; wi_f[3] = fv.w;
            g_scale = __ldg(up_scale + (int64_t)s * (2 * (int64_t)D) + c);
            f_scale = __ldg(up_scale + (int64_t)s * (2 * (int64_t)D) + D + c);
        } else {
            wi_g[0] = wi_g[1] = wi_g[2] = wi_g[3] = 0u;
            wi_f[0] = wi_f[1] = wi_f[2] = wi_f[3] = 0u;
        }
    } else {
        if (c_valid) {
            const uint8_t* gw = up_weight + ((int64_t)s * (2 * (int64_t)D) + c) * 128 + sub * 32;
            const uint8_t* fw = up_weight + ((int64_t)s * (2 * (int64_t)D) + D + c) * 128 + sub * 32;
            const uint4 gv0 = __ldg(reinterpret_cast<const uint4*>(gw));
            const uint4 gv1 = __ldg(reinterpret_cast<const uint4*>(gw) + 1);
            const uint4 fv0 = __ldg(reinterpret_cast<const uint4*>(fw));
            const uint4 fv1 = __ldg(reinterpret_cast<const uint4*>(fw) + 1);
            wg[0] = gv0.x; wg[1] = gv0.y; wg[2] = gv0.z; wg[3] = gv0.w;
            wg[4] = gv1.x; wg[5] = gv1.y; wg[6] = gv1.z; wg[7] = gv1.w;
            wf[0] = fv0.x; wf[1] = fv0.y; wf[2] = fv0.z; wf[3] = fv0.w;
            wf[4] = fv1.x; wf[5] = fv1.y; wf[6] = fv1.z; wf[7] = fv1.w;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { wg[i] = 0u; wf[i] = 0u; }
        }
    }

    __shared__ float sh_hidden[kTokenBlock * 64];
    __shared__ float sh_parts[kTokenBlock * 8];  // 8 warps

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int t0 = 0; t0 < T; t0 += kTokenBlock) {
        const int tN = min(kTokenBlock, T - t0);
        __syncthreads();  // protect sh_hidden / sh_parts from the previous chunk
        for (int idx = threadIdx.x; idx < kTokenBlock * 64; idx += kUpThreads) {
            const int ti = idx >> 6;
            const int r = idx & 63;
            float hv = 0.0f;
            if (ti < tN) {
                hv = __bfloat162float(hidden[((int64_t)s * T + t0 + ti) * 64 + r]);
            }
            sh_hidden[idx] = hv;
        }
        __syncthreads();
        for (int ti = 0; ti < tN; ++ti) {
            float gain = 0.0f, forget = 0.0f;
            const float* h = sh_hidden + ti * 64;
            if constexpr (kInt8) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float hv = h[sub * 16 + j];
                    const uint32_t gw32 = wi_g[j >> 2];
                    const uint32_t fw32 = wi_f[j >> 2];
                    const float gw = (float)(int8_t)(uint8_t)((gw32 >> ((j & 3) * 8)) & 0xFFu);
                    const float fw = (float)(int8_t)(uint8_t)((fw32 >> ((j & 3) * 8)) & 0xFFu);
                    gain = fmaf(hv, gw, gain);
                    forget = fmaf(hv, fw, forget);
                }
                gain = __fmul_rn(g_scale, gain);
                forget = __fmul_rn(f_scale, forget);
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float hv = h[sub * 16 + j];
                    const uint32_t gw32 = wg[j >> 1];
                    const uint32_t fw32 = wf[j >> 1];
                    const float gw = (j & 1) ? __uint_as_float(gw32 & 0xFFFF0000u) : __uint_as_float(gw32 << 16);
                    const float fw = (j & 1) ? __uint_as_float(fw32 & 0xFFFF0000u) : __uint_as_float(fw32 << 16);
                    gain = fmaf(hv, gw, gain);
                    forget = fmaf(hv, fw, forget);
                }
            }
            // reduce the 4 sub-lanes of each channel (sub in 0..3)
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                gain += __shfl_xor_sync(0xffffffffu, gain, off);
                forget += __shfl_xor_sync(0xffffffffu, forget, off);
            }
            float x = 0.0f;
            if (sub == 0 && c_valid) {
                const int t = t0 + ti;
                const float t_gain = tanhf(gain);
                const float t_forget = tanhf(forget);
                const float dest_v = __ldg(dest + (int64_t)s * stride_dest_s + (int64_t)t * D + c);
                const float msg_v = __ldg(message + ((int64_t)s * T + t) * (int64_t)D + c);
                x = __fadd_rn(
                    __fmul_rn(1.0f - t_forget, dest_v),
                    __fmul_rn(t_gain, msg_v));
                blend_buf[((int64_t)s * T + t) * (int64_t)D + c] = x;
            }
            // partial sum(x^2) over the tile's 64 channels
            float sq = (sub == 0 && c_valid) ? __fmul_rn(x, x) : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if (lane == 0) sh_parts[ti * 8 + warp] = sq;
        }
        __syncthreads();
        if (threadIdx.x < tN) {
            const int ti = threadIdx.x;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh_parts[ti * 8 + w];
            part_ss[((int64_t)s * N_TILES + tile) * (int64_t)T + t0 + ti] = sum;
        }
    }
}

// Kernel 2: one CTA per (token, stream); deterministic tile-order partial sum,
// then scale + normalize + store.
template <bool kFast>
__global__ void rms_norm_finish_kernel(
    const float* __restrict__ blend_buf,  // [S, T, D] fp32
    const float* __restrict__ part_ss,    // [S, N_TILES, T] fp32
    const uint8_t* __restrict__ norm_weight,  // fp32 or bf16 [S, D], stride(0) may be 0
    bool norm_weight_is_bf16,
    uint8_t* __restrict__ out_bytes,       // bf16 [S, T, D]
    int T, int D, int N_TILES, int64_t stride_w_s, float eps)
{
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    __shared__ float sh_rstd;
    if (threadIdx.x == 0) {
        const float* ps = part_ss + ((int64_t)s * N_TILES) * (int64_t)T + t;
        float sum = 0.0f;
        for (int i = 0; i < N_TILES; ++i) sum += ps[(int64_t)i * T];
        sh_rstd = rsqrt_nonftz(__fdiv_rn(sum, (float)D) + eps);
    }
    __syncthreads();
    const float rstd = sh_rstd;
    const float* x_row = blend_buf + ((int64_t)s * T + t) * (int64_t)D;
    uint8_t* out_row = out_bytes + ((int64_t)s * T + t) * (int64_t)D * 2;

    if constexpr (kFast) {
        const int c0 = threadIdx.x * 8;
        const float4 x0 = *reinterpret_cast<const float4*>(x_row + c0);
        const float4 x1 = *reinterpret_cast<const float4*>(x_row + c0 + 4);
        const float x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float w[8];
        if (norm_weight_is_bf16) {
            const nv_bfloat16* w_row =
                reinterpret_cast<const nv_bfloat16*>(norm_weight) + (int64_t)s * stride_w_s;
            const uint4 wp = *reinterpret_cast<const uint4*>(w_row + c0);
            w[0] = bf16_lo(wp.x); w[1] = bf16_hi(wp.x); w[2] = bf16_lo(wp.y); w[3] = bf16_hi(wp.y);
            w[4] = bf16_lo(wp.z); w[5] = bf16_hi(wp.z); w[6] = bf16_lo(wp.w); w[7] = bf16_hi(wp.w);
        } else {
            const float* w_row =
                reinterpret_cast<const float*>(norm_weight) + (int64_t)s * stride_w_s;
            const float4 w0 = *reinterpret_cast<const float4*>(w_row + c0);
            const float4 w1 = *reinterpret_cast<const float4*>(w_row + c0 + 4);
            w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
            w[4] = w1.x; w[5] = w1.y; w[6] = w1.z; w[7] = w1.w;
        }
        float y[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = __fmul_rn(__fmul_rn(x[i], rstd), w[i]);
        *reinterpret_cast<uint4*>(out_row + (int64_t)c0 * 2) = pack8_bf16(y);
    } else {
        for (int c = threadIdx.x; c < D; c += blockDim.x) {
            const float x = x_row[c];
            float w;
            if (norm_weight_is_bf16) {
                w = __bfloat162float(
                    reinterpret_cast<const nv_bfloat16*>(norm_weight)
                        [(int64_t)s * stride_w_s + c]);
            } else {
                w = reinterpret_cast<const float*>(norm_weight)
                    [(int64_t)s * stride_w_s + c];
            }
            const float y = __fmul_rn(__fmul_rn(x, rstd), w);
            reinterpret_cast<nv_bfloat16*>(out_row)[c] = __float2bfloat16_rn(y);
        }
    }
}

// Fallback (R != 64): materialise gain_forget then let blend_rms_norm_cuda
// finish the job. One thread per (s, t, i) over the [S, T, 2*D] output.
template <bool kInt8>
__global__ void up_gf_fill_kernel(
    const nv_bfloat16* __restrict__ hidden,
    const uint8_t* __restrict__ up_weight,
    const float* __restrict__ up_scale,
    float* __restrict__ gf,          // [S, T, 2D] fp32
    int T, int R, int D, int total)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int i = idx % (2 * D);
    const int t = (idx / (2 * D)) % T;
    const int s = idx / (2 * D * T);
    const nv_bfloat16* h_row = hidden + ((int64_t)s * T + t) * (int64_t)R;
    const uint8_t* w_row_b = up_weight + ((int64_t)s * (2 * (int64_t)D) + i) * (int64_t)R *
                                             (kInt8 ? 1 : 2);
    float acc = 0.0f;
    if constexpr (kInt8) {
        for (int r = 0; r < R; ++r) {
            const float hv = __bfloat162float(h_row[r]);
            const int q = (int)(int8_t)w_row_b[r];
            acc = fmaf(hv, (float)q, acc);
        }
        acc = __fmul_rn(__ldg(up_scale + (int64_t)s * (2 * (int64_t)D) + i), acc);
    } else {
        const nv_bfloat16* w_row16 = reinterpret_cast<const nv_bfloat16*>(w_row_b);
        for (int r = 0; r < R; ++r) {
            acc = fmaf(__bfloat162float(h_row[r]), __bfloat162float(w_row16[r]), acc);
        }
    }
    gf[idx] = acc;
}

// ---------------------------------------------------------------------------
// host wrappers
// ---------------------------------------------------------------------------

static inline int cdiv(int64_t a, int64_t b) { return (int)((a + b - 1) / b); }

torch::Tensor pair_rms_norm_cuda(const torch::Tensor& dest, const torch::Tensor& message, double eps) {
    TORCH_CHECK(dest.dim() == 3 && message.dim() == 3,
                "pair_rms_norm_cuda: expect [S, T, D] fp32 inputs");
    TORCH_CHECK(dest.is_cuda() && message.is_cuda(),
                "pair_rms_norm_cuda: inputs must be CUDA tensors");
    TORCH_CHECK(message.scalar_type() == torch::kFloat32 && dest.scalar_type() == torch::kFloat32,
                "pair_rms_norm_cuda: dest and message must be fp32");
    TORCH_CHECK(message.is_contiguous(),
                "pair_rms_norm_cuda: message must be contiguous");
    TORCH_CHECK(dest.size(0) == message.size(0) && dest.size(1) == message.size(1) &&
                    dest.size(2) == message.size(2),
                "pair_rms_norm_cuda: dest and message must have identical shape");
    const int64_t S = message.size(0);
    const int64_t T = message.size(1);
    const int64_t D = message.size(2);
    TORCH_CHECK(dest.stride(1) == D && dest.stride(2) == 1,
                "pair_rms_norm_cuda: dest must have stride(1) == D and stride(2) == 1");

    auto out = torch::empty({S, T, 2 * D}, message.options().dtype(torch::kBFloat16));
    if (S == 0 || T == 0 || D == 0) return out;

    const c10::cuda::CUDAGuard device_guard(message.device());
    const float eps_f = static_cast<float>(eps);
    const int64_t stride_dest_s = dest.stride(0);
    const float* dest_ptr = dest.data_ptr<float>();
    const float* message_ptr = message.data_ptr<float>();
    uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((uint32_t)T, (uint32_t)S);

    const bool fast = (D == kFastD) && (stride_dest_s % 4 == 0) &&
                      (dest.storage_offset() % 4 == 0) && (message.storage_offset() % 4 == 0);
    if (fast) {
        pair_rms_norm_fast_kernel<<<grid, kFastThreads, 0, stream>>>(
            dest_ptr, message_ptr, out_ptr, (int)T, (int)D, stride_dest_s, eps_f);
    } else {
        pair_rms_norm_generic_kernel<<<grid, kFastThreads, 0, stream>>>(
            dest_ptr, message_ptr, out_ptr, (int)T, (int)D, stride_dest_s, eps_f);
    }
    return out;
}

torch::Tensor blend_rms_norm_cuda(const torch::Tensor& dest, const torch::Tensor& message,
                                  const torch::Tensor& gain_forget, const torch::Tensor& norm_weight,
                                  double norm_eps) {
    TORCH_CHECK(dest.dim() == 3 && message.dim() == 3,
                "blend_rms_norm_cuda: expect [S, T, D] fp32 inputs");
    TORCH_CHECK(dest.is_cuda() && message.is_cuda() && gain_forget.is_cuda() && norm_weight.is_cuda(),
                "blend_rms_norm_cuda: inputs must be CUDA tensors");
    TORCH_CHECK(message.scalar_type() == torch::kFloat32 && dest.scalar_type() == torch::kFloat32 &&
                    gain_forget.scalar_type() == torch::kFloat32,
                "blend_rms_norm_cuda: dest, message and gain_forget must be fp32");
    TORCH_CHECK(message.is_contiguous() && gain_forget.is_contiguous(),
                "blend_rms_norm_cuda: message and gain_forget must be contiguous");
    TORCH_CHECK(dest.size(0) == message.size(0) && dest.size(1) == message.size(1) &&
                    dest.size(2) == message.size(2),
                "blend_rms_norm_cuda: dest and message must have identical shape");
    const int64_t S = message.size(0);
    const int64_t T = message.size(1);
    const int64_t D = message.size(2);
    TORCH_CHECK(dest.stride(1) == D && dest.stride(2) == 1,
                "blend_rms_norm_cuda: dest must have stride(1) == D and stride(2) == 1");
    TORCH_CHECK(gain_forget.dim() == 3 && gain_forget.size(0) == S && gain_forget.size(1) == T &&
                    gain_forget.size(2) == 2 * D,
                "blend_rms_norm_cuda: gain_forget must be [S, T, 2*D]");
    const bool w_is_bf16 = (norm_weight.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w_is_bf16 || norm_weight.scalar_type() == torch::kFloat32,
                "blend_rms_norm_cuda: norm_weight must be fp32 or bf16");
    TORCH_CHECK(norm_weight.dim() == 2 && norm_weight.size(0) == S && norm_weight.size(1) == D &&
                    norm_weight.stride(1) == 1,
                "blend_rms_norm_cuda: norm_weight must be [S, D] with stride(1) == 1");

    auto out = torch::empty({S, T, D}, message.options().dtype(torch::kBFloat16));
    if (S == 0 || T == 0 || D == 0) return out;

    const c10::cuda::CUDAGuard device_guard(message.device());
    const float eps_f = static_cast<float>(norm_eps);
    const int64_t stride_dest_s = dest.stride(0);
    const int64_t stride_w_s = norm_weight.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((uint32_t)T, (uint32_t)S);

    const int w_align = w_is_bf16 ? 8 : 4;  // 16B / 16B loads
    const bool fast = (D == kFastD) && (stride_dest_s % 4 == 0) && (stride_w_s % w_align == 0) &&
                      (dest.storage_offset() % 4 == 0) && (message.storage_offset() % 4 == 0) &&
                      (gain_forget.storage_offset() % 4 == 0) && (norm_weight.storage_offset() % w_align == 0);
    if (fast) {
        blend_rms_norm_fast_kernel<<<grid, kFastThreads, 0, stream>>>(
            dest.data_ptr<float>(), message.data_ptr<float>(), gain_forget.data_ptr<float>(),
            reinterpret_cast<const uint8_t*>(norm_weight.data_ptr()), w_is_bf16,
            reinterpret_cast<uint8_t*>(out.data_ptr()), (int)T, (int)D, stride_dest_s, stride_w_s, eps_f);
    } else {
        blend_rms_norm_generic_kernel<<<grid, kFastThreads, 0, stream>>>(
            dest.data_ptr<float>(), message.data_ptr<float>(), gain_forget.data_ptr<float>(),
            reinterpret_cast<const uint8_t*>(norm_weight.data_ptr()), w_is_bf16,
            reinterpret_cast<uint8_t*>(out.data_ptr()), (int)T, (int)D, stride_dest_s, stride_w_s, eps_f);
    }
    return out;
}

torch::Tensor up_blend_rms_cuda(const torch::Tensor& hidden, const torch::Tensor& up_weight,
                                const std::optional<torch::Tensor>& up_scale,
                                const torch::Tensor& dest, const torch::Tensor& message,
                                const torch::Tensor& norm_weight, double norm_eps) {
    TORCH_CHECK(hidden.dim() == 3 && up_weight.dim() == 3 && dest.dim() == 3 && message.dim() == 3,
                "up_blend_rms_cuda: expect 3D inputs");
    TORCH_CHECK(hidden.is_cuda() && up_weight.is_cuda() && dest.is_cuda() && message.is_cuda() &&
                    norm_weight.is_cuda(),
                "up_blend_rms_cuda: inputs must be CUDA tensors");
    TORCH_CHECK(hidden.scalar_type() == torch::kBFloat16,
                "up_blend_rms_cuda: hidden must be bf16");
    TORCH_CHECK(hidden.is_contiguous(),
                "up_blend_rms_cuda: hidden must be contiguous");
    const bool int8_path = (up_weight.scalar_type() == torch::kInt8);
    const bool bf16_path = (up_weight.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(int8_path || bf16_path,
                "up_blend_rms_cuda: up_weight must be bf16 (no scale) or int8 (with up_scale)");
    const bool has_scale = up_scale.has_value() && up_scale->defined();
    TORCH_CHECK(has_scale == int8_path,
                "up_blend_rms_cuda: up_scale (fp32) is required iff up_weight is int8");
    const int64_t S = hidden.size(0);
    const int64_t T = hidden.size(1);
    const int64_t R = hidden.size(2);
    TORCH_CHECK(dest.size(0) == S && dest.size(1) == T && dest.size(2) == message.size(2),
                "up_blend_rms_cuda: dest must match hidden [S, T, D]");
    const int64_t D = message.size(2);
    TORCH_CHECK(message.size(0) == S && message.size(1) == T && message.dim() == 3,
                "up_blend_rms_cuda: message must be [S, T, D]");
    TORCH_CHECK(message.scalar_type() == torch::kFloat32 && dest.scalar_type() == torch::kFloat32,
                "up_blend_rms_cuda: dest and message must be fp32");
    TORCH_CHECK(message.is_contiguous(),
                "up_blend_rms_cuda: message must be contiguous");
    TORCH_CHECK(dest.stride(1) == D && dest.stride(2) == 1,
                "up_blend_rms_cuda: dest must have stride(1) == D and stride(2) == 1");
    TORCH_CHECK(up_weight.size(0) == S && up_weight.size(1) == 2 * D && up_weight.size(2) == R,
                "up_blend_rms_cuda: up_weight must be [S, 2*D, R]");
    TORCH_CHECK(up_weight.is_contiguous(),
                "up_blend_rms_cuda: up_weight must be contiguous");
    if (has_scale) {
        const torch::Tensor& scale = *up_scale;
        TORCH_CHECK(scale.dim() == 2 && scale.size(0) == S && scale.size(1) == 2 * D,
                    "up_blend_rms_cuda: up_scale must be [S, 2*D]");
        TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && scale.is_contiguous(),
                    "up_blend_rms_cuda: up_scale must be fp32 and contiguous");
    }
    const bool w_is_bf16 = (norm_weight.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w_is_bf16 || norm_weight.scalar_type() == torch::kFloat32,
                "up_blend_rms_cuda: norm_weight must be fp32 or bf16");
    TORCH_CHECK(norm_weight.dim() == 2 && norm_weight.size(0) == S && norm_weight.size(1) == D &&
                    norm_weight.stride(1) == 1,
                "up_blend_rms_cuda: norm_weight must be [S, D] with stride(1) == 1");

    auto out = torch::empty({S, T, D}, message.options().dtype(torch::kBFloat16));
    if (S == 0 || T == 0 || D == 0) return out;

    const c10::cuda::CUDAGuard device_guard(message.device());
    const float eps_f = static_cast<float>(norm_eps);
    const int64_t stride_dest_s = dest.stride(0);
    const int64_t stride_w_s = norm_weight.stride(0);
    const int N_TILES = cdiv(D, kTileC);
    auto stream = at::cuda::getCurrentCUDAStream();

    const nv_bfloat16* hidden_ptr = reinterpret_cast<const nv_bfloat16*>(hidden.data_ptr());
    const uint8_t* up_weight_ptr = reinterpret_cast<const uint8_t*>(up_weight.data_ptr());
    const float* dest_ptr = dest.data_ptr<float>();
    const float* message_ptr = message.data_ptr<float>();
    uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
    const uint8_t* norm_weight_ptr = reinterpret_cast<const uint8_t*>(norm_weight.data_ptr());

    if (R == 64) {
        // Fast path: fused 2-kernel design (any D, any S, any T).
        auto opts_f32 = message.options().dtype(torch::kFloat32);
        auto blend_buf = torch::empty({S, T, D}, opts_f32);
        auto part_ss = torch::empty({S, (int64_t)N_TILES, T}, opts_f32);
        float* blend_buf_ptr = blend_buf.data_ptr<float>();
        float* part_ss_ptr = part_ss.data_ptr<float>();

        dim3 g1((uint32_t)N_TILES, (uint32_t)S);
        if (int8_path) {
            const float* scale_ptr = up_scale->data_ptr<float>();
            up_blend_part_kernel<true><<<g1, kUpThreads, 0, stream>>>(
                hidden_ptr, up_weight_ptr, scale_ptr, dest_ptr, message_ptr,
                blend_buf_ptr, part_ss_ptr, (int)T, (int)D, stride_dest_s);
        } else {
            up_blend_part_kernel<false><<<g1, kUpThreads, 0, stream>>>(
                hidden_ptr, up_weight_ptr, nullptr, dest_ptr, message_ptr,
                blend_buf_ptr, part_ss_ptr, (int)T, (int)D, stride_dest_s);
        }

        const int w_align = w_is_bf16 ? 8 : 4;
        const bool fast2 = (D == kFastD) && (norm_weight.storage_offset() % w_align == 0) &&
                           (stride_w_s % w_align == 0);
        dim3 g2((uint32_t)T, (uint32_t)S);
        if (fast2) {
            rms_norm_finish_kernel<true><<<g2, kFastThreads, 0, stream>>>(
                blend_buf_ptr, part_ss_ptr, norm_weight_ptr, w_is_bf16, out_ptr,
                (int)T, (int)D, N_TILES, stride_w_s, eps_f);
        } else {
            rms_norm_finish_kernel<false><<<g2, kFastThreads, 0, stream>>>(
                blend_buf_ptr, part_ss_ptr, norm_weight_ptr, w_is_bf16, out_ptr,
                (int)T, (int)D, N_TILES, stride_w_s, eps_f);
        }
        return out;
    }

    // Fallback (R != 64): materialise gain_forget, then blend_rms_norm_cuda.
    auto gf = torch::empty({S, T, 2 * D}, message.options().dtype(torch::kFloat32));
    float* gf_ptr = gf.data_ptr<float>();
    const int64_t total = S * T * 2 * D;
    const int norm_threads = 256;
    dim3 g((uint32_t)cdiv(total, norm_threads));
    if (int8_path) {
        up_gf_fill_kernel<true><<<g, norm_threads, 0, stream>>>(
            hidden_ptr, up_weight_ptr, up_scale->data_ptr<float>(), gf_ptr,
            (int)T, (int)R, (int)D, (int)total);
    } else {
        up_gf_fill_kernel<false><<<g, norm_threads, 0, stream>>>(
            hidden_ptr, up_weight_ptr, nullptr, gf_ptr,
            (int)T, (int)R, (int)D, (int)total);
    }
    return blend_rms_norm_cuda(dest, message, gf, norm_weight, norm_eps);
}

}  // namespace inkling2_sm86
