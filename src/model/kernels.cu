// Kernels of the byte Transformer (compiled at runtime with NVRTC, see src/gpu/device.zig).
// All tensors are row-major f32. N = B*T tokens, d = H*D model width.
// qkv layout per token: [q (d) | k (d) | v (d)], head h occupies columns h*D .. h*D+D-1.
// Attention: key j is visible to query t iff j <= t and t - j <= window (window >= T: full) and,
// if lo != NULL, j >= lo[b*T + t] (a per-query lower bound, e.g. a segment start; lo[n] <= t).

#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_sum_k(float v, int d_k) {
    if (d_k > 16) v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ unsigned pack_f16x2(float a, float b) {
    a = fminf(fmaxf(a, -65504.f), 65504.f);
    b = fminf(fmaxf(b, -65504.f), 65504.f);
    unsigned r;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
#else
    unsigned short ha, hb;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
    r = (unsigned)ha | ((unsigned)hb << 16);
#endif
    return r;
}

__device__ __forceinline__ unsigned short pack_f16(float a) {
    a = fminf(fmaxf(a, -65504.f), 65504.f);
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(a));
    return h;
}

// ---------------------------------------------------------------- embedding

extern "C" __global__ void embed_fwd(const int* idx, const float* E, float* x, int N, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * d) return;
    int n = (int)(i / d), f = (int)(i % d);
    x[i] = E[(long)idx[n] * d + f];
}

// grid1(N * d, 256): coalesced single pass over dx with atomicAdd into dE[idx[n], f].
extern "C" __global__ void embed_bwd(const int* idx, const float* dx, float* dE, int N, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * d) return;
    int n = (int)(i / d), f = (int)(i % d);
    atomicAdd(&dE[(long)idx[n] * d + f], dx[i]);
}

// ---------------------------------------------------------------- RMSNorm

// One warp per row. Register-cached float4 paths for d % 4 == 0 && d <= 1024 (zero second read of x).
extern "C" __global__ void rmsnorm_fwd(const float* x, const float* g, float* y, float* rstd, int N, int d, float eps) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const float* xr = x + (long)warp * d;
    float* yr = y + (long)warp * d;
    if ((d & 3) == 0 && d <= 512) {
        int d4 = d >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* y4 = reinterpret_cast<float4*>(yr);
        float4 xv[4];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = x4[idx];
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                y4[idx] = make_float4(v.x * r * gv.x, v.y * r * gv.y, v.z * r * gv.z, v.w * r * gv.w);
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    } else if ((d & 3) == 0 && d <= 1024) {
        int d4 = d >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* y4 = reinterpret_cast<float4*>(yr);
        float4 xv[8];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = x4[idx];
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                y4[idx] = make_float4(v.x * r * gv.x, v.y * r * gv.y, v.z * r * gv.z, v.w * r * gv.w);
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    }
    float s = 0.f;
    for (int i = lane; i < d; i += 32) s += xr[i] * xr[i];
    s = warp_sum(s);
    float r = rsqrtf(s / d + eps);
    for (int i = lane; i < d; i += 32) yr[i] = xr[i] * r * g[i];
    if (lane == 0) rstd[warp] = r;
}

// Fused residual add + RMSNorm: x_out = x_res + delta; y = rmsnorm(x_out, g).
// Eliminates separate residual copy + second global read of x_out. x_out may alias delta.
extern "C" __global__ void rmsnorm_res_fwd(const float* x_res, const float* delta, const float* g, float* x_out,
                                           float* y, float* rstd, int N, int d, float eps) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    long off = (long)warp * d;
    if ((d & 3) == 0 && d <= 512) {
        int d4 = d >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(x_res + off);
        const float4* d4p = reinterpret_cast<const float4*>(delta + off);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* xo4 = reinterpret_cast<float4*>(x_out + off);
        float4* y4 = reinterpret_cast<float4*>(y + off);
        float4 xv[4];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 a = xr4[idx], b = d4p[idx];
                float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                xo4[idx] = v;
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                y4[idx] = make_float4(v.x * r * gv.x, v.y * r * gv.y, v.z * r * gv.z, v.w * r * gv.w);
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    } else if ((d & 3) == 0 && d <= 1024) {
        int d4 = d >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(x_res + off);
        const float4* d4p = reinterpret_cast<const float4*>(delta + off);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* xo4 = reinterpret_cast<float4*>(x_out + off);
        float4* y4 = reinterpret_cast<float4*>(y + off);
        float4 xv[8];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 a = xr4[idx], b = d4p[idx];
                float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                xo4[idx] = v;
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                y4[idx] = make_float4(v.x * r * gv.x, v.y * r * gv.y, v.z * r * gv.z, v.w * r * gv.w);
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    }
    const float* xr = x_res + off;
    const float* dr = delta + off;
    float* xo = x_out + off;
    float* yr = y + off;
    float s = 0.f;
    for (int i = lane; i < d; i += 32) {
        float v = xr[i] + dr[i];
        xo[i] = v;
        s += v * v;
    }
    s = warp_sum(s);
    float r = rsqrtf(s / d + eps);
    for (int i = lane; i < d; i += 32) yr[i] = xo[i] * r * g[i];
    if (lane == 0) rstd[warp] = r;
}

// Direct FP16-output RMSNorm (halves output bandwidth and skips f32_to_f16 cast before FP16 GEMM).
extern "C" __global__ void rmsnorm_fwd_f16(const float* x, const float* g, unsigned short* y16, float* rstd, int N, int d, float eps) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const float* xr = x + (long)warp * d;
    unsigned short* yr = y16 + (long)warp * d;
    if ((d & 3) == 0 && d <= 512) {
        int d4 = d >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        uint2* y4 = reinterpret_cast<uint2*>(yr);
        float4 xv[4];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = x4[idx];
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                uint2 out;
                out.x = pack_f16x2(v.x * r * gv.x, v.y * r * gv.y);
                out.y = pack_f16x2(v.z * r * gv.z, v.w * r * gv.w);
                y4[idx] = out;
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    } else if ((d & 3) == 0 && d <= 1024) {
        int d4 = d >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        uint2* y4 = reinterpret_cast<uint2*>(yr);
        float4 xv[8];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = x4[idx];
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                uint2 out;
                out.x = pack_f16x2(v.x * r * gv.x, v.y * r * gv.y);
                out.y = pack_f16x2(v.z * r * gv.z, v.w * r * gv.w);
                y4[idx] = out;
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    }
    float s = 0.f;
    for (int i = lane; i < d; i += 32) s += xr[i] * xr[i];
    s = warp_sum(s);
    float r = rsqrtf(s / d + eps);
    for (int i = lane; i < d; i += 32) yr[i] = pack_f16(xr[i] * r * g[i]);
    if (lane == 0) rstd[warp] = r;
}

// Fused residual add + direct FP16-output RMSNorm.
extern "C" __global__ void rmsnorm_res_fwd_f16(const float* x_res, const float* delta, const float* g, float* x_out,
                                               unsigned short* y16, float* rstd, int N, int d, float eps) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    long off = (long)warp * d;
    if ((d & 3) == 0 && d <= 512) {
        int d4 = d >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(x_res + off);
        const float4* d4p = reinterpret_cast<const float4*>(delta + off);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* xo4 = reinterpret_cast<float4*>(x_out + off);
        uint2* y4 = reinterpret_cast<uint2*>(y16 + off);
        float4 xv[4];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 a = xr4[idx], b = d4p[idx];
                float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                xo4[idx] = v;
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                uint2 out;
                out.x = pack_f16x2(v.x * r * gv.x, v.y * r * gv.y);
                out.y = pack_f16x2(v.z * r * gv.z, v.w * r * gv.w);
                y4[idx] = out;
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    } else if ((d & 3) == 0 && d <= 1024) {
        int d4 = d >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(x_res + off);
        const float4* d4p = reinterpret_cast<const float4*>(delta + off);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* xo4 = reinterpret_cast<float4*>(x_out + off);
        uint2* y4 = reinterpret_cast<uint2*>(y16 + off);
        float4 xv[8];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 a = xr4[idx], b = d4p[idx];
                float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                xo4[idx] = v;
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                uint2 out;
                out.x = pack_f16x2(v.x * r * gv.x, v.y * r * gv.y);
                out.y = pack_f16x2(v.z * r * gv.z, v.w * r * gv.w);
                y4[idx] = out;
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    }
    const float* xr = x_res + off;
    const float* dr = delta + off;
    float* xo = x_out + off;
    unsigned short* yr = y16 + off;
    float s = 0.f;
    for (int i = lane; i < d; i += 32) {
        float v = xr[i] + dr[i];
        xo[i] = v;
        s += v * v;
    }
    s = warp_sum(s);
    float r = rsqrtf(s / d + eps);
    for (int i = lane; i < d; i += 32) yr[i] = pack_f16(xo[i] * r * g[i]);
    if (lane == 0) rstd[warp] = r;
}

// Fused residual add + dual FP32/FP16-output RMSNorm (for SlowMoE layers under fp16_tc).
extern "C" __global__ void rmsnorm_res_fwd_dual(const float* x_res, const float* delta, const float* g, float* x_out,
                                                float* y, unsigned short* y16, float* rstd, int N, int d, float eps) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    long off = (long)warp * d;
    if ((d & 3) == 0 && d <= 512) {
        int d4 = d >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(x_res + off);
        const float4* d4p = reinterpret_cast<const float4*>(delta + off);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* xo4 = reinterpret_cast<float4*>(x_out + off);
        float4* y4 = reinterpret_cast<float4*>(y + off);
        uint2* y16_4 = reinterpret_cast<uint2*>(y16 + off);
        float4 xv[4];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 a = xr4[idx], b = d4p[idx];
                float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                xo4[idx] = v;
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                float4 o = make_float4(v.x * r * gv.x, v.y * r * gv.y, v.z * r * gv.z, v.w * r * gv.w);
                y4[idx] = o;
                uint2 o16;
                o16.x = pack_f16x2(o.x, o.y);
                o16.y = pack_f16x2(o.z, o.w);
                y16_4[idx] = o16;
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    } else if ((d & 3) == 0 && d <= 1024) {
        int d4 = d >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(x_res + off);
        const float4* d4p = reinterpret_cast<const float4*>(delta + off);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* xo4 = reinterpret_cast<float4*>(x_out + off);
        float4* y4 = reinterpret_cast<float4*>(y + off);
        uint2* y16_4 = reinterpret_cast<uint2*>(y16 + off);
        float4 xv[8];
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 a = xr4[idx], b = d4p[idx];
                float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                xo4[idx] = v;
                xv[c] = v;
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        s = warp_sum(s);
        float r = rsqrtf(s / (float)d + eps);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            if (idx < d4) {
                float4 v = xv[c];
                float4 gv = g4[idx];
                float4 o = make_float4(v.x * r * gv.x, v.y * r * gv.y, v.z * r * gv.z, v.w * r * gv.w);
                y4[idx] = o;
                uint2 o16;
                o16.x = pack_f16x2(o.x, o.y);
                o16.y = pack_f16x2(o.z, o.w);
                y16_4[idx] = o16;
            }
        }
        if (lane == 0) rstd[warp] = r;
        return;
    }
    const float* xr = x_res + off;
    const float* dr = delta + off;
    float* xo = x_out + off;
    float* yr = y + off;
    unsigned short* y16r = y16 + off;
    float s = 0.f;
    for (int i = lane; i < d; i += 32) {
        float v = xr[i] + dr[i];
        xo[i] = v;
        s += v * v;
    }
    s = warp_sum(s);
    float r = rsqrtf(s / d + eps);
    for (int i = lane; i < d; i += 32) {
        float ov = xo[i] * r * g[i];
        yr[i] = ov;
        y16r[i] = pack_f16(ov);
    }
    if (lane == 0) rstd[warp] = r;
}

// Warps stride over rows; per-lane partial dg in registers (d <= 32 * 32 = 1024), block-reduced in
// shared memory, one atomicAdd per block and feature. dx is accumulated (dx += ...).
// Register-cached float4 paths for d % 4 == 0 && d <= 1024 load g once and vectorize x, dy, dx.
#define RMS_MAXC 32
extern "C" __global__ void rmsnorm_bwd(const float* x, const float* g, const float* rstd, const float* dy,
                                       float* dx, float* dg, int N, int d) {
    extern __shared__ float sh[];  // [warps][d]
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if ((d & 3) == 0 && d <= 512) {
        int d4 = d >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4 gv[4];
        float4 pg4[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int idx = lane + c * 32;
            gv[c] = idx < d4 ? g4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
            pg4[c] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        for (int row = blockIdx.x * nw + w; row < N; row += gridDim.x * nw) {
            long off = (long)row * d;
            const float4* x4 = reinterpret_cast<const float4*>(x + off);
            const float4* dy4 = reinterpret_cast<const float4*>(dy + off);
            float4* dx4 = reinterpret_cast<float4*>(dx + off);
            float r = rstd[row];
            float4 xv[4], dyv[4];
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int idx = lane + c * 32;
                if (idx < d4) {
                    float4 vx = x4[idx], vdy = dy4[idx], vg = gv[c];
                    xv[c] = vx;
                    dyv[c] = vdy;
                    dot += vdy.x * vg.x * vx.x + vdy.y * vg.y * vx.y + vdy.z * vg.z * vx.z + vdy.w * vg.w * vx.w;
                    pg4[c].x += vdy.x * vx.x * r;
                    pg4[c].y += vdy.y * vx.y * r;
                    pg4[c].z += vdy.z * vx.z * r;
                    pg4[c].w += vdy.w * vx.w * r;
                }
            }
            dot = warp_sum(dot);
            float coef = r * r * r * dot / (float)d;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int idx = lane + c * 32;
                if (idx < d4) {
                    float4 vx = xv[c], vdy = dyv[c], vg = gv[c], cur = dx4[idx];
                    cur.x += r * vdy.x * vg.x - vx.x * coef;
                    cur.y += r * vdy.y * vg.y - vx.y * coef;
                    cur.z += r * vdy.z * vg.z - vx.z * coef;
                    cur.w += r * vdy.w * vg.w - vx.w * coef;
                    dx4[idx] = cur;
                }
            }
        }
        if (dg != nullptr) {
            float4* sh4 = reinterpret_cast<float4*>(sh + w * d);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int idx = lane + c * 32;
                if (idx < d4) sh4[idx] = pg4[c];
            }
            __syncthreads();
            for (int i = threadIdx.x; i < d; i += blockDim.x) {
                float s = 0.f;
                for (int k = 0; k < nw; k++) s += sh[k * d + i];
                atomicAdd(&dg[i], s);
            }
        }
        return;
    } else if ((d & 3) == 0 && d <= 1024) {
        int d4 = d >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4 gv[8];
        float4 pg4[8];
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int idx = lane + c * 32;
            gv[c] = idx < d4 ? g4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
            pg4[c] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        for (int row = blockIdx.x * nw + w; row < N; row += gridDim.x * nw) {
            long off = (long)row * d;
            const float4* x4 = reinterpret_cast<const float4*>(x + off);
            const float4* dy4 = reinterpret_cast<const float4*>(dy + off);
            float4* dx4 = reinterpret_cast<float4*>(dx + off);
            float r = rstd[row];
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                int idx = lane + c * 32;
                if (idx < d4) {
                    float4 vx = x4[idx], vdy = dy4[idx], vg = gv[c];
                    dot += vdy.x * vg.x * vx.x + vdy.y * vg.y * vx.y + vdy.z * vg.z * vx.z + vdy.w * vg.w * vx.w;
                    pg4[c].x += vdy.x * vx.x * r;
                    pg4[c].y += vdy.y * vx.y * r;
                    pg4[c].z += vdy.z * vx.z * r;
                    pg4[c].w += vdy.w * vx.w * r;
                }
            }
            dot = warp_sum(dot);
            float coef = r * r * r * dot / (float)d;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                int idx = lane + c * 32;
                if (idx < d4) {
                    float4 vx = x4[idx], vdy = dy4[idx], vg = gv[c], cur = dx4[idx];
                    cur.x += r * vdy.x * vg.x - vx.x * coef;
                    cur.y += r * vdy.y * vg.y - vx.y * coef;
                    cur.z += r * vdy.z * vg.z - vx.z * coef;
                    cur.w += r * vdy.w * vg.w - vx.w * coef;
                    dx4[idx] = cur;
                }
            }
        }
        if (dg != nullptr) {
            float4* sh4 = reinterpret_cast<float4*>(sh + w * d);
#pragma unroll
            for (int c = 0; c < 8; c++) {
                int idx = lane + c * 32;
                if (idx < d4) sh4[idx] = pg4[c];
            }
            __syncthreads();
            for (int i = threadIdx.x; i < d; i += blockDim.x) {
                float s = 0.f;
                for (int k = 0; k < nw; k++) s += sh[k * d + i];
                atomicAdd(&dg[i], s);
            }
        }
        return;
    }
    float pg[RMS_MAXC];
    for (int c = 0; c < RMS_MAXC; c++) pg[c] = 0.f;
    for (int row = blockIdx.x * nw + w; row < N; row += gridDim.x * nw) {
        const float* xr = x + (long)row * d;
        const float* dyr = dy + (long)row * d;
        float r = rstd[row];
        float dot = 0.f;
        for (int i = lane, c = 0; i < d; i += 32, c++) {
            float u = dyr[i] * g[i];
            dot += u * xr[i];
            if (dg != nullptr) pg[c] += dyr[i] * xr[i] * r;
        }
        dot = warp_sum(dot);
        float coef = r * r * r * dot / d;
        float* dxr = dx + (long)row * d;
        for (int i = lane; i < d; i += 32) dxr[i] += r * dyr[i] * g[i] - xr[i] * coef;
    }
    if (dg != nullptr) {
        for (int i = lane, c = 0; i < d; i += 32, c++) sh[w * d + i] = pg[c];
        __syncthreads();
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            float s = 0.f;
            for (int k = 0; k < nw; k++) s += sh[k * d + i];
            atomicAdd(&dg[i], s);
        }
    }
}

// ---------------------------------------------------------------- RoPE

// Rotates q and k of every head in place; sign = -1 applies the inverse (backward).
// Full-occupancy 1 thread per (token, head, pair) with coalesced access and fast SFU __expf/__sincosf.
extern "C" __global__ void rope(float* qkv, int N, int T, int H, int D, float base, float sign) {
    int half = D >> 1;
    int d = H * D;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * H * half;
    if (idx >= total) return;
    int p = (int)(idx % half);
    long nh = idx / half;
    int h = (int)(nh % H);
    int n = (int)(nh / H);
    int t = n % T;
    float freq = __expf((-2.0f * (float)p / (float)D) * __logf(base));
    float s, c;
    __sincosf(sign * (float)t * freq, &s, &c);
    float* qp = qkv + (long)n * 3 * d + h * D + p;
    float* kp = qp + d;
    float aq = qp[0], bq = qp[half];
    qp[0] = aq * c - bq * s;
    qp[half] = aq * s + bq * c;
    float ak = kp[0], bk = kp[half];
    kp[0] = ak * c - bk * s;
    kp[half] = ak * s + bk * c;
}

// Inverse RoPE (backward) fused with scaled FP16 conversion of [dQ | dK | dV] in one pass.
extern "C" __global__ void rope_bwd_f16(const float* dqkv, unsigned short* dqkv16, int N, int T, int H, int D, float base, float scale) {
    int half = D >> 1;
    int d = H * D;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * H * half;
    if (idx >= total) return;
    int p = (int)(idx % half);
    long nh = idx / half;
    int h = (int)(nh % H);
    int n = (int)(nh / H);
    int t = n % T;
    float freq = __expf((-2.0f * (float)p / (float)D) * __logf(base));
    float s, c;
    __sincosf(-(float)t * freq, &s, &c);
    long row = (long)n * 3 * d + h * D + p;
    const float* qp = dqkv + row;
    const float* kp = qp + d;
    const float* vp = kp + d;
    unsigned short* q16 = dqkv16 + row;
    unsigned short* k16 = q16 + d;
    unsigned short* v16 = k16 + d;
    float aq = qp[0], bq = qp[half];
    q16[0] = pack_f16((aq * c - bq * s) * scale);
    q16[half] = pack_f16((aq * s + bq * c) * scale);
    float ak = kp[0], bk = kp[half];
    k16[0] = pack_f16((ak * c - bk * s) * scale);
    k16[half] = pack_f16((ak * s + bk * c) * scale);
    v16[0] = pack_f16(vp[0] * scale);
    v16[half] = pack_f16(vp[half] * scale);
}

// ---------------------------------------------------------------- attention

#define ATT_BLOCK 64
// Keys of the forward kernel are processed in chunks: ATT_CHUNK independent dot products give
// instruction-level parallelism, and the online-softmax rescale happens once per chunk.
// Shared tiles have ATT_CHUNK extra rows; rows that are not loaded are zero-filled, so a
// chunk may run past the last valid row without clamping (masked entries contribute 0).
#define ATT_CHUNK 8
#define ATT_ROWS (ATT_BLOCK + ATT_CHUNK)

// grid (ceil(T/64), H, B), block 64: one thread per query row, online softmax over key tiles.
template <int D>
__device__ void attn_fwd_impl(const float* qkv, float* o, float* lse, int T, int H, int window, const int* lo) {
    __shared__ float Ks[ATT_ROWS][D];
    __shared__ float Vs[ATT_ROWS][D];
    for (int e = threadIdx.x; e < ATT_CHUNK * D; e += ATT_BLOCK) {
        Ks[ATT_BLOCK + e / D][e % D] = 0.f;
        Vs[ATT_BLOCK + e / D][e % D] = 0.f;
    }
    int b = blockIdx.z, h = blockIdx.y;
    int q0 = blockIdx.x * ATT_BLOCK;
    int t = q0 + threadIdx.x;
    int d = H * D;
    const float* base = qkv + (long)b * T * 3 * d;
    float scale = rsqrtf((float)D);
    float q[D], acc[D];
    bool active = t < T;
    if (active) {
        const float* qr = base + (long)t * 3 * d + h * D;
        for (int i = 0; i < D; i++) { q[i] = qr[i] * scale; acc[i] = 0.f; }
    }
    int lot = (lo != nullptr && active) ? lo[(long)b * T + t] : 0;
    float m = NEG_INF, l = 0.f;
    int kmin = max(0, q0 - window);
    int kmax = min(T - 1, q0 + ATT_BLOCK - 1);
    for (int k0 = kmin; k0 <= kmax; k0 += ATT_BLOCK) {
        __syncthreads();
        for (int e = threadIdx.x; e < ATT_BLOCK * D; e += ATT_BLOCK) {
            int r = e / D, c = e % D, j = k0 + r;
            if (j <= kmax) {
                const float* kr = base + (long)j * 3 * d + d + h * D;
                Ks[r][c] = kr[c];
                Vs[r][c] = kr[d + c];
            } else {
                Ks[r][c] = 0.f;
                Vs[r][c] = 0.f;
            }
        }
        __syncthreads();
        if (!active) continue;
        int jlo = max(max(k0, t - window), lot), jhi = min(min(k0 + ATT_BLOCK - 1, kmax), t);
        int rmax = jhi - k0;
        for (int j = jlo; j <= jhi; j += ATT_CHUNK) {
            int r = j - k0;
            float sc[ATT_CHUNK];
#pragma unroll
            for (int c = 0; c < ATT_CHUNK; c++) sc[c] = 0.f;
#pragma unroll
            for (int i = 0; i < D; i++) {
                float qi = q[i];
#pragma unroll
                for (int c = 0; c < ATT_CHUNK; c++) sc[c] += qi * Ks[r + c][i];
            }
            float mc = m;
#pragma unroll
            for (int c = 0; c < ATT_CHUNK; c++) {
                if (r + c > rmax) sc[c] = NEG_INF;
                mc = fmaxf(mc, sc[c]);
            }
            if (mc > m) {
                float corr = __expf(m - mc);
                l *= corr;
#pragma unroll
                for (int i = 0; i < D; i++) acc[i] *= corr;
                m = mc;
            }
            float pc[ATT_CHUNK];
#pragma unroll
            for (int c = 0; c < ATT_CHUNK; c++) {
                pc[c] = __expf(sc[c] - m);
                l += pc[c];
            }
#pragma unroll
            for (int i = 0; i < D; i++) {
                float a = acc[i];
#pragma unroll
                for (int c = 0; c < ATT_CHUNK; c++) a += pc[c] * Vs[r + c][i];
                acc[i] = a;
            }
        }
    }
    if (active) {
        float inv = 1.f / l;
        float* orow = o + ((long)b * T + t) * d + h * D;
        for (int i = 0; i < D; i++) orow[i] = acc[i] * inv;
        lse[((long)b * H + h) * T + t] = m + logf(l);
    }
}

// Dv[b,h,t] = sum_i dO[t, h*D+i] * O[t, h*D+i]. One warp per (n, h) for 100% coalesced reads.
extern "C" __global__ void attn_bwd_pre(const float* o, const float* dO, float* Dv, int N, int T, int H, int D) {
    long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= (long)N * H) return;
    int h = (int)(warp % H);
    long n = warp / H;
    int b = (int)(n / T), t = (int)(n % T);
    const float* orow = o + n * H * D + h * D;
    const float* drow = dO + n * H * D + h * D;
    float s = 0.f;
    for (int k = lane; k < D; k += 32) s += orow[k] * drow[k];
    s = warp_sum(s);
    if (lane == 0) Dv[((long)b * H + h) * T + t] = s;
}

// One thread per query row: dq = sum_j p (dp - Dv) k * scale.
template <int D>
__device__ void attn_bwd_dq_impl(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,
                                 int T, int H, int window, const int* lo) {
    __shared__ float Ks[ATT_ROWS][D];
    __shared__ float Vs[ATT_ROWS][D];
    for (int e = threadIdx.x; e < ATT_CHUNK * D; e += ATT_BLOCK) {
        Ks[ATT_BLOCK + e / D][e % D] = 0.f;
        Vs[ATT_BLOCK + e / D][e % D] = 0.f;
    }
    int b = blockIdx.z, h = blockIdx.y;
    int q0 = blockIdx.x * ATT_BLOCK;
    int t = q0 + threadIdx.x;
    int d = H * D;
    const float* base = qkv + (long)b * T * 3 * d;
    float scale = rsqrtf((float)D);
    float q[D], go[D], dq[D];
    bool active = t < T;
    float L = 0.f, Dt = 0.f;
    if (active) {
        const float* qr = base + (long)t * 3 * d + h * D;
        const float* gr = dO + ((long)b * T + t) * d + h * D;
        for (int i = 0; i < D; i++) { q[i] = qr[i] * scale; go[i] = gr[i]; dq[i] = 0.f; }
        L = lse[((long)b * H + h) * T + t];
        Dt = Dv[((long)b * H + h) * T + t];
    }
    int lot = (lo != nullptr && active) ? lo[(long)b * T + t] : 0;
    int kmin = max(0, q0 - window);
    int kmax = min(T - 1, q0 + ATT_BLOCK - 1);
    for (int k0 = kmin; k0 <= kmax; k0 += ATT_BLOCK) {
        __syncthreads();
        for (int e = threadIdx.x; e < ATT_BLOCK * D; e += ATT_BLOCK) {
            int r = e / D, c = e % D, j = k0 + r;
            if (j <= kmax) {
                const float* kr = base + (long)j * 3 * d + d + h * D;
                Ks[r][c] = kr[c];
                Vs[r][c] = kr[d + c];
            } else {
                Ks[r][c] = 0.f;
                Vs[r][c] = 0.f;
            }
        }
        __syncthreads();
        if (!active) continue;
        int jlo = max(max(k0, t - window), lot), jhi = min(min(k0 + ATT_BLOCK - 1, kmax), t);
        for (int j = jlo; j <= jhi; j++) {
            int r = j - k0;
            float s = 0.f, dp = 0.f;
#pragma unroll
            for (int i = 0; i < D; i++) { s += q[i] * Ks[r][i]; dp += go[i] * Vs[r][i]; }
            float ds = __expf(s - L) * (dp - Dt);
#pragma unroll
            for (int i = 0; i < D; i++) dq[i] += ds * Ks[r][i];
        }
    }
    if (active) {
        float* dqr = dqkv + ((long)b * T + t) * 3 * d + h * D;
        for (int i = 0; i < D; i++) dqr[i] = dq[i] * scale;
    }
}

// One thread per key row j: dv = sum_t p dO_t, dk = sum_t p (dp - Dv_t) q_t * scale.
template <int D>
__device__ void attn_bwd_dkv_impl(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,
                                  int T, int H, int window, const int* lo) {
    __shared__ float Qs[ATT_BLOCK][D];
    __shared__ float Gs[ATT_BLOCK][D];
    __shared__ float Ls[ATT_BLOCK];
    __shared__ float Ds[ATT_BLOCK];
    __shared__ int Los[ATT_BLOCK];
    int b = blockIdx.z, h = blockIdx.y;
    int j0 = blockIdx.x * ATT_BLOCK;
    int j = j0 + threadIdx.x;
    int d = H * D;
    const float* base = qkv + (long)b * T * 3 * d;
    float scale = rsqrtf((float)D);
    float k[D], v[D], dk[D], dv[D];
    bool active = j < T;
    if (active) {
        const float* kr = base + (long)j * 3 * d + d + h * D;
        for (int i = 0; i < D; i++) { k[i] = kr[i] * scale; v[i] = kr[d + i]; dk[i] = 0.f; dv[i] = 0.f; }
    }
    int tmin = j0;
    long tmax_l = (long)j0 + ATT_BLOCK - 1 + window;
    int tmax = (int)min((long)T - 1, tmax_l);
    for (int t0 = tmin; t0 <= tmax; t0 += ATT_BLOCK) {
        __syncthreads();
        for (int e = threadIdx.x; e < ATT_BLOCK * D; e += ATT_BLOCK) {
            int r = e / D, c = e % D, t = t0 + r;
            if (t <= tmax) {
                Qs[r][c] = base[(long)t * 3 * d + h * D + c];
                Gs[r][c] = dO[((long)b * T + t) * d + h * D + c];
            }
        }
        if (threadIdx.x < ATT_BLOCK) {
            int t = t0 + threadIdx.x;
            if (t <= tmax) {
                Ls[threadIdx.x] = lse[((long)b * H + h) * T + t];
                Ds[threadIdx.x] = Dv[((long)b * H + h) * T + t];
                Los[threadIdx.x] = lo != nullptr ? lo[(long)b * T + t] : 0;
            }
        }
        __syncthreads();
        if (!active) continue;
        // All threads walk the same query rows (shared-memory broadcast instead of 32-way bank
        // conflicts from per-thread start rows); invalid (t, j) pairs are masked.
        int tlo = max(t0, j0), thi = min(t0 + ATT_BLOCK - 1, tmax);
        for (int t = tlo; t <= thi; t++) {
            int r = t - t0;
            bool ok = t >= j && t - j <= window && j >= Los[r];
            float s = 0.f, dp = 0.f;
#pragma unroll
            for (int i = 0; i < D; i++) { s += Qs[r][i] * k[i]; dp += Gs[r][i] * v[i]; }
            float p = ok ? __expf(s - Ls[r]) : 0.f;
            float ds = p * (dp - Ds[r]);
#pragma unroll
            for (int i = 0; i < D; i++) { dv[i] += p * Gs[r][i]; dk[i] += ds * Qs[r][i]; }
        }
    }
    if (active) {
        float* row = dqkv + ((long)b * T + j) * 3 * d + h * D;
        for (int i = 0; i < D; i++) { row[d + i] = dk[i] * scale; row[2 * d + i] = dv[i]; }
    }
}

#define ATT_INSTANCES(D)                                                                                         \
    extern "C" __global__ void __launch_bounds__(ATT_BLOCK) attn_fwd_##D(const float* qkv, float* o, float* lse, \
                                                                         int T, int H, int window,              \
                                                                         const int* lo) {                       \
        attn_fwd_impl<D>(qkv, o, lse, T, H, window, lo);                                                         \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(ATT_BLOCK)                                                      \
        attn_bwd_dq_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv, int T, \
                        int H, int window, const int* lo) {                                                      \
        attn_bwd_dq_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window, lo);                                           \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(ATT_BLOCK)                                                      \
        attn_bwd_dkv_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,      \
                         int T, int H, int window, const int* lo) {                                              \
        attn_bwd_dkv_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window, lo);                                          \
    }

ATT_INSTANCES(32)
ATT_INSTANCES(64)

// ---------------------------------------------------------------- GELU (tanh approximation)

#define GELU_C 0.7978845608028654f

__device__ __forceinline__ float fast_tanhf(float z) {
    float e = __expf(-2.f * fabsf(z));
    return copysignf((1.f - e) / (1.f + e), z);
}

__device__ __forceinline__ float gelu_val(float x) {
    float t = fast_tanhf(GELU_C * (x + 0.044715f * x * x * x));
    return 0.5f * x * (1.f + t);
}

__device__ __forceinline__ float gelu_grad_val(float x) {
    float t = fast_tanhf(GELU_C * (x + 0.044715f * x * x * x));
    return 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * GELU_C * (1.f + 3.f * 0.044715f * x * x);
}

extern "C" __global__ void gelu_fwd(const float* a, float* u, long n) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n4 = n >> 2;
    if (idx < n4) {
        float4 v = reinterpret_cast<const float4*>(a)[idx];
        reinterpret_cast<float4*>(u)[idx] = make_float4(gelu_val(v.x), gelu_val(v.y), gelu_val(v.z), gelu_val(v.w));
        return;
    }
    long tail = n4 * 4 + (idx - n4);
    if (tail < n) u[tail] = gelu_val(a[tail]);
}

// du *= gelu'(a)
extern "C" __global__ void gelu_bwd(const float* a, float* du, long n) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n4 = n >> 2;
    if (idx < n4) {
        float4 av = reinterpret_cast<const float4*>(a)[idx];
        float4 dv = reinterpret_cast<float4*>(du)[idx];
        dv.x *= gelu_grad_val(av.x);
        dv.y *= gelu_grad_val(av.y);
        dv.z *= gelu_grad_val(av.z);
        dv.w *= gelu_grad_val(av.w);
        reinterpret_cast<float4*>(du)[idx] = dv;
        return;
    }
    long tail = n4 * 4 + (idx - n4);
    if (tail < n) du[tail] *= gelu_grad_val(a[tail]);
}

// Direct FP16-output GELU forward (halves write bandwidth and skips f32_to_f16 casts in w2 fwd+bwd).
extern "C" __global__ void gelu_fwd_f16(const float* a, unsigned short* u16, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n4 = n >> 2;
    if (idx < n4) {
        float4 v = reinterpret_cast<const float4*>(a)[idx];
        uint2 out;
        out.x = pack_f16x2(gelu_val(v.x), gelu_val(v.y));
        out.y = pack_f16x2(gelu_val(v.z), gelu_val(v.w));
        reinterpret_cast<uint2*>(u16)[idx] = out;
        return;
    }
    long long tail = (n4 << 2) + (idx - n4);
    if (tail < n) u16[tail] = pack_f16(gelu_val(a[tail]));
}

// Direct scaled FP16-output GELU backward: du16 = f16(du * gelu'(a) * scale) (no f32 write-back).
extern "C" __global__ void gelu_bwd_f16(const float* a, const float* du, unsigned short* du16, long long n, float scale) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n4 = n >> 2;
    if (idx < n4) {
        float4 av = reinterpret_cast<const float4*>(a)[idx];
        float4 dv = reinterpret_cast<const float4*>(du)[idx];
        uint2 out;
        out.x = pack_f16x2(dv.x * gelu_grad_val(av.x) * scale, dv.y * gelu_grad_val(av.y) * scale);
        out.y = pack_f16x2(dv.z * gelu_grad_val(av.z) * scale, dv.w * gelu_grad_val(av.w) * scale);
        reinterpret_cast<uint2*>(du16)[idx] = out;
        return;
    }
    long long tail = (n4 << 2) + (idx - n4);
    if (tail < n) du16[tail] = pack_f16(du[tail] * gelu_grad_val(a[tail]) * scale);
}

// ---------------------------------------------------------------- loss

// One warp per row (V <= 1024). loss[n] = lse - logit[target] (nats). If grad_scale != 0 the
// logits are overwritten with grad_scale * (softmax - onehot).
extern "C" __global__ void xent(float* logits, const int* targets, float* loss, int N, int V, float grad_scale) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    float* row = logits + (long)warp * V;
    float m = NEG_INF;
    for (int i = lane; i < V; i += 32) m = fmaxf(m, row[i]);
    m = warp_max(m);
    float s = 0.f;
    for (int i = lane; i < V; i += 32) s += __expf(row[i] - m);
    s = warp_sum(s);
    float lse = m + logf(s);
    int tgt = targets[warp];
    if (tgt < 0) {
        // masked position (online learning: context bytes that are not trained on)
        if (lane == 0) loss[warp] = 0.f;
        if (grad_scale != 0.f) {
            __syncwarp();
            for (int i = lane; i < V; i += 32) row[i] = 0.f;
        }
        return;
    }
    if (lane == 0) loss[warp] = lse - row[tgt];
    if (grad_scale != 0.f) {
        __syncwarp();
        for (int i = lane; i < V; i += 32) {
            float p = __expf(row[i] - lse);
            row[i] = grad_scale * (p - (i == tgt ? 1.f : 0.f));
        }
    }
}

// ---------------------------------------------------------------- optimiser

extern "C" __global__ void sumsq(const float* g, long n, float* out) {
    __shared__ float sh[32];
    float s = 0.f;
    long n4 = n >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(g);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long)gridDim.x * blockDim.x) {
        float4 v = g4[i];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (blockIdx.x == 0 && threadIdx.x < (n & 3)) {
        float v = g[n4 * 4 + threadIdx.x];
        s += v * v;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        s = warp_sum(s);
        if (threadIdx.x == 0) atomicAdd(out, s);
    }
}

__device__ __forceinline__ void adamw_elem(float& p, float g, float& m, float& v, float lr, float b1, float b2,
                                           float eps, float wd, float ibc1, float ibc2, float gscale) {
    float gi = g * gscale;
    float mi = b1 * m + (1.f - b1) * gi;
    float vi = b2 * v + (1.f - b2) * gi * gi;
    m = mi;
    v = vi;
    p -= lr * ((mi * ibc1) / (sqrtf(vi * ibc2) + eps) + wd * p);
}

// AdamW with bias correction; the gradient is multiplied by gscale (global-norm clipping).
// Vectorized float4 path (all tensors in Layout are 4-aligned).
extern "C" __global__ void adamw(float* p, const float* g, float* m, float* v, long n, float lr, float b1, float b2,
                                 float eps, float wd, float bc1, float bc2, float gscale) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    float ibc1 = 1.f / bc1, ibc2 = 1.f / bc2;
    long n4 = n >> 2;
    if (idx < n4) {
        float4 pv = reinterpret_cast<float4*>(p)[idx];
        float4 gv = reinterpret_cast<const float4*>(g)[idx];
        float4 mv = reinterpret_cast<float4*>(m)[idx];
        float4 vv = reinterpret_cast<float4*>(v)[idx];
        adamw_elem(pv.x, gv.x, mv.x, vv.x, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
        adamw_elem(pv.y, gv.y, mv.y, vv.y, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
        adamw_elem(pv.z, gv.z, mv.z, vv.z, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
        adamw_elem(pv.w, gv.w, mv.w, vv.w, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
        reinterpret_cast<float4*>(p)[idx] = pv;
        reinterpret_cast<float4*>(m)[idx] = mv;
        reinterpret_cast<float4*>(v)[idx] = vv;
        return;
    }
    long tail = n4 * 4 + (idx - n4);
    if (tail < n) {
        float pi = p[tail], mi = m[tail], vi = v[tail];
        adamw_elem(pi, g[tail], mi, vi, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
        p[tail] = pi; m[tail] = mi; v[tail] = vi;
    }
}

// ================================================================ B-det (learned chunking)
// Per sequence b of length T: p[b*T+t] boundary probability, bnd[b*T+t] in {0,1} marks the
// START of a chunk, cid[b*T+t] chunk index of byte t, cstart[b*T+j] start position of chunk j,
// ccount[b] number of chunks. Chunk tensors are packed as [B, Tc, d].

// p_t = 0.5 * (1 - cos(q_t, k_{t-1})) for t >= 1, p_0 = 1. One warp per token.
extern "C" __global__ void route_fwd(const float* q, const float* k, float* p, int B, int T, int d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B * T) return;
    int t = warp % T;
    if (t == 0) { if (lane == 0) p[warp] = 1.f; return; }
    const float* qr = q + (long)warp * d;
    const float* kr = k + (long)(warp - 1) * d;
    float qk = 0.f, qq = 0.f, kk = 0.f;
    for (int i = lane; i < d; i += 32) { qk += qr[i] * kr[i]; qq += qr[i] * qr[i]; kk += kr[i] * kr[i]; }
    qk = warp_sum(qk); qq = warp_sum(qq); kk = warp_sum(kk);
    if (lane == 0) p[warp] = 0.5f * (1.f - qk * rsqrtf(qq * kk + 1e-12f));
}

// dq_t, dk_{t-1} from dp_t (+ dp_extra, the per-token ratio-loss gradient). dk row T-1 = 0.
extern "C" __global__ void route_bwd(const float* q, const float* k, const float* dp, float dp_extra, float* dq, float* dk,
                                     int B, int T, int d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B * T) return;
    int t = warp % T;
    float* dqr = dq + (long)warp * d;
    if (t == 0) {
        for (int i = lane; i < d; i += 32) dqr[i] = 0.f;
    } else {
        const float* qr = q + (long)warp * d;
        const float* kr = k + (long)(warp - 1) * d;
        float qk = 0.f, qq = 0.f, kk = 0.f;
        for (int i = lane; i < d; i += 32) { qk += qr[i] * kr[i]; qq += qr[i] * qr[i]; kk += kr[i] * kr[i]; }
        qk = warp_sum(qk); qq = warp_sum(qq); kk = warp_sum(kk);
        float inv = rsqrtf(qq * kk + 1e-12f);
        float c = qk * inv;
        float g = -0.5f * (dp[warp] + dp_extra);  // dL/dc
        float* dkr = dk + (long)(warp - 1) * d;
        for (int i = lane; i < d; i += 32) {
            dqr[i] = g * (kr[i] * inv - c * qr[i] / (qq + 1e-12f));
            dkr[i] = g * (qr[i] * inv - c * kr[i] / (kk + 1e-12f));
        }
    }
    if (t == T - 1) {
        float* dkl = dk + (long)warp * d;
        for (int i = lane; i < d; i += 32) dkl[i] = 0.f;
    }
}

// N42 causal UTF-8 byte-class transition adapter for script-adaptive byte chunking.
// Pure ASCII transitions (c0 <= 1 && c1 <= 1) are permanently locked at 0.0 -> 100% bitwise-identical English!
__device__ __forceinline__ int utf8_route_class(int b) {
    if (b < 0 || b >= 256) return 0;
    if (b < 0x80) return ((b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z')) ? 1 : 0;
    if (b < 0xC0) return 2;  // UTF-8 continuation bytes 0x80..0xBF
    if (b <= 0xC5) return 3; // Latin extended (DE/FR diacritics)
    if (b <= 0xCD) return 10;
    if (b <= 0xCF) return 4; // Greek
    if (b <= 0xD3) return 5; // Cyrillic
    if (b <= 0xD5) return 11;
    if (b <= 0xDF) return 6; // Arabic / Hebrew
    if (b <= 0xE2) return 8; // 3-byte punctuation/symbols
    if (b <= 0xE9) return 7; // CJK / Hiragana / Katakana / Han
    if (b <= 0xEF) return 12;
    if (b <= 0xF4) return 9; // 4-byte UTF-8
    return 13;
}

extern "C" __global__ void route_utf8_fwd(const int* inputs, const float* bias, float* p, int B, int T) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= B * T) return;
    int t = n % T;
    if (t == 0) return;
    int c0 = utf8_route_class(inputs[n - 1]);
    int c1 = utf8_route_class(inputs[n]);
    if (c0 <= 2 && c1 <= 2) return;
    float db = bias[c0 * 16 + c1];
    if (db == 0.f) return;
    float pb = fminf(fmaxf(p[n], 1e-4f), 1.f - 1e-4f);
    p[n] = 1.f / (1.f + __expf(-(logf(pb / (1.f - pb)) + db)));
}

extern "C" __global__ void route_utf8_bwd(const int* inputs, const float* p, const float* dp, float dp_extra,
                                          float* g_bias, int B, int T) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= B * T) return;
    int t = n % T;
    if (t == 0) return;
    int c0 = utf8_route_class(inputs[n - 1]);
    int c1 = utf8_route_class(inputs[n]);
    if (c0 <= 2 && c1 <= 2) return;
    float pn = p[n];
    float g = (dp[n] + dp_extra) * pn * (1.f - pn);
    atomicAdd(&g_bias[c0 * 16 + c1], g);
}

// One thread per sequence: hard boundaries with forced start and length cap n_max.
extern "C" __global__ void segment_scan(const float* p, int* bnd, int* cid, int* cstart, int* ccount, int B, int T, int n_max) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int j = -1, len = 0;
    for (int t = 0; t < T; t++) {
        int i = b * T + t;
        int s = (t == 0) || (p[i] >= 0.5f) || (len >= n_max);
        bnd[i] = s;
        if (s) { j++; len = 0; cstart[b * T + j] = t; }
        len++;
        cid[i] = j;
    }
    ccount[b] = j + 1;
}

// dst[b, j] = src[b*T + cstart[b*T+j]] for j < ccount[b], else 0. dst is [B, Tc, d].
extern "C" __global__ void gather_rows(const float* src, const int* cstart, const int* ccount, float* dst, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    dst[i] = j < ccount[b] ? src[((long)b * T + cstart[b * T + j]) * d + f] : 0.f;
}

// dst[b*T + cstart[b*T+j]] += src[b, j] (chunk starts are distinct: no conflicts).
extern "C" __global__ void scatter_add_rows(const float* src, const int* cstart, const int* ccount, float* dst, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j < ccount[b]) dst[((long)b * T + cstart[b * T + j]) * d + f] += src[i];
}

// N45a Strictly causal segment mean-pooling for B-det (L1 & L2):
// dst[b, 0] = src[b, 0]; for 1 <= j < ccount[b], dst[b, j] = mean_{t = a_{j-1}+1 .. a_j} src[b, t];
// for j >= ccount[b], dst[b, j] = 0. All t <= a_j (zero causal leakage).
extern "C" __global__ void pool_rows_fwd(const float* src, const int* cstart, const int* ccount, float* dst, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) {
        dst[i] = 0.f;
        return;
    }
    if (j == 0) {
        dst[i] = src[((long)b * T) * d + f];
    } else {
        int a0 = cstart[b * T + j - 1];
        int a1 = cstart[b * T + j];
        float s = 0.f;
        for (int t = a0 + 1; t <= a1; t++) s += src[((long)b * T + t) * d + f];
        dst[i] = s / (float)(a1 - a0);
    }
}

// Backward of pool_rows_fwd: intervals (a_{j-1}, a_j] are strictly disjoint and exclude 0 -> race-free.
extern "C" __global__ void pool_rows_bwd(const float* src, const int* cstart, const int* ccount, float* dst, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) return;
    float g = src[i];
    if (j == 0) {
        dst[((long)b * T) * d + f] += g;
    } else {
        int a0 = cstart[b * T + j - 1];
        int a1 = cstart[b * T + j];
        float gs = g / (float)(a1 - a0);
        for (int t = a0 + 1; t <= a1; t++) dst[((long)b * T + t) * d + f] += gs;
    }
}

// N45b Learned per-channel gated causal segment pooling for B-det (L1 & L2):
// alpha[f] = sigmoid(gate[f]).
// dst[b, 0, f] = src[b, 0, f];
// for 1 <= j < ccount[b]:
//   m = mean_{t = a_{j-1}+1 .. a_j} src[b, t, f]
//   dst[b, j, f] = alpha[f] * m + (1 - alpha[f]) * src[b, a_j, f]
// Strictly causal (t <= a_j); alpha -> 0 recovers gather_rows, alpha -> 1 recovers pool_rows_fwd.
extern "C" __global__ void pool_gate_rows_fwd(const float* src, const int* cstart, const int* ccount,
                                              const float* gate, float* dst, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) {
        dst[i] = 0.f;
        return;
    }
    if (j == 0) {
        dst[i] = src[((long)b * T) * d + f];
    } else {
        int a0 = cstart[b * T + j - 1];
        int a1 = cstart[b * T + j];
        float s = 0.f;
        for (int t = a0 + 1; t <= a1; t++) s += src[((long)b * T + t) * d + f];
        float m = s / (float)(a1 - a0);
        float hb = src[((long)b * T + a1) * d + f];
        float a = 1.f / (1.f + expf(-gate[f]));
        dst[i] = a * m + (1.f - a) * hb;
    }
}

// Backward of pool_gate_rows_fwd: writes to d_src are race-free (disjoint (a_{j-1}, a_j] intervals);
// gate gradients accumulate via atomicAdd into d_gate[f].
extern "C" __global__ void pool_gate_rows_bwd(const float* d_out, const float* src, const int* cstart,
                                              const int* ccount, const float* gate, float* d_src, float* d_gate,
                                              int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) return;
    float g = d_out[i];
    if (j == 0) {
        d_src[((long)b * T) * d + f] += g;
    } else {
        int a0 = cstart[b * T + j - 1];
        int a1 = cstart[b * T + j];
        float a = 1.f / (1.f + expf(-gate[f]));
        float inv_len = 1.f / (float)(a1 - a0);
        float gs = g * a * inv_len;
        float s = 0.f;
        for (int t = a0 + 1; t <= a1; t++) {
            long off = ((long)b * T + t) * d + f;
            s += src[off];
            d_src[off] += gs;
        }
        long off_b = ((long)b * T + a1) * d + f;
        d_src[off_b] += g * (1.f - a);
        if (d_gate != nullptr) {
            float m = s * inv_len;
            float hb = src[off_b];
            atomicAdd(&d_gate[f], g * (m - hb) * a * (1.f - a));
        }
    }
}

// EMA over chunks: zs_j = P_j z_j + (1 - P_j) zs_{j-1}, P_j = p at the start of chunk j.
// One thread per (b, feature).
extern "C" __global__ void ema_fwd(const float* z, const float* p, const int* cstart, const int* ccount, float* zs, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * d) return;
    int b = i / d, f = i % d;
    float prev = 0.f;
    for (int j = 0; j < Tc; j++) {
        long r = ((long)b * Tc + j) * d + f;
        if (j < ccount[b]) {
            float P = p[b * T + cstart[b * T + j]];
            prev = P * z[r] + (1.f - P) * prev;
            zs[r] = prev;
        } else {
            zs[r] = 0.f;
        }
    }
}

// Reverse pass: dz_j = P_j g_j, dP_j += g_j (z_j - zs_{j-1}) (atomic into dp at the chunk start),
// carry g_{j-1} += (1 - P_j) g_j.
extern "C" __global__ void ema_bwd(const float* z, const float* zs, const float* p, const int* cstart, const int* ccount,
                                   const float* dzs, float* dz, float* dp, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * d) return;
    int b = i / d, f = i % d;
    float carry = 0.f;
    for (int j = Tc - 1; j >= 0; j--) {
        long r = ((long)b * Tc + j) * d + f;
        if (j >= ccount[b]) { dz[r] = 0.f; continue; }
        int pi = b * T + cstart[b * T + j];
        float P = p[pi];
        float g = dzs[r] + carry;
        float prev = j > 0 ? zs[r - d] : 0.f;
        dz[r] = P * g;
        atomicAdd(&dp[pi], g * (z[r] - prev));
        carry = (1.f - P) * g;
    }
}

// y_t = h_t + zs_{cid(t)} (the straight-through confidence factor is 1 in the forward pass).
extern "C" __global__ void dechunk_fwd(const float* h, const float* zs, const int* cid, float* y, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * T * d) return;
    int f = (int)(i % d);
    long n = i / d;
    int b = (int)(n / T);
    y[i] = h[i] + zs[((long)b * Tc + cid[n]) * d + f];
}

// Backward of dechunk with the straight-through confidence c_t = bnd ? p_t : 1 - p_t:
// dzs[chunk] += dy (atomic), dp_t += (bnd ? +1 : -1) * dot(dy_t, zs_chunk). One warp per token.
// (dh = dy is handled by the caller, the residual is the identity.)
extern "C" __global__ void dechunk_bwd(const float* dy, const float* zs, const int* cid, const int* bnd, float* dzs, float* dp,
                                       int B, int T, int Tc, int d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B * T) return;
    int b = warp / T;
    const float* dyr = dy + (long)warp * d;
    long zr = ((long)b * Tc + cid[warp]) * d;
    float s = 0.f;
    for (int i = lane; i < d; i += 32) {
        s += dyr[i] * zs[zr + i];
        atomicAdd(&dzs[zr + i], dyr[i]);
    }
    s = warp_sum(s);
    if (lane == 0) dp[warp] += (bnd[warp] ? 1.f : -1.f) * s;
}

// Variable-length sequence variants for 2-level B-det (where sequence b has valid length tlen[b] <= T).
// segment_scan_var also accumulates sum_{b, t < tlen[b]} p[b*T+t] into psum (caller zeroes psum) and sets cid=-1 for padding.
extern "C" __global__ void segment_scan_var(const float* p, const int* tlen, int* bnd, int* cid, int* cstart, int* ccount,
                                            float* psum, int B, int T, int n_max) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int Tb = tlen[b];
    int j = -1, len = 0;
    float ps = 0.f;
    for (int t = 0; t < Tb; t++) {
        int i = b * T + t;
        float pt = p[i];
        ps += pt;
        int s = (t == 0) || (pt >= 0.5f) || (len >= n_max);
        bnd[i] = s;
        if (s) { j++; len = 0; cstart[b * T + j] = t; }
        len++;
        cid[i] = j;
    }
    for (int t = Tb; t < T; t++) {
        int i = b * T + t;
        bnd[i] = 0;
        cid[i] = -1;
    }
    ccount[b] = j + 1;
    if (psum != nullptr) atomicAdd(psum, ps);
}

extern "C" __global__ void dechunk_fwd_var(const float* h, const float* zs, const int* cid, float* y, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * T * d) return;
    int f = (int)(i % d);
    long n = i / d;
    int c = cid[n];
    if (c < 0) { y[i] = 0.f; return; }
    int b = (int)(n / T);
    y[i] = h[i] + zs[((long)b * Tc + c) * d + f];
}

extern "C" __global__ void dechunk_bwd_var(const float* dy, const float* zs, const int* cid, const int* bnd, float* dzs, float* dp,
                                           int B, int T, int Tc, int d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B * T) return;
    int c = cid[warp];
    if (c < 0) return;
    int b = warp / T;
    const float* dyr = dy + (long)warp * d;
    long zr = ((long)b * Tc + c) * d;
    float s = 0.f;
    for (int i = lane; i < d; i += 32) {
        s += dyr[i] * zs[zr + i];
        atomicAdd(&dzs[zr + i], dyr[i]);
    }
    s = warp_sum(s);
    if (lane == 0) dp[warp] += (bnd[warp] ? 1.f : -1.f) * s;
}

extern "C" __global__ void route_bwd_var(const float* q, const float* k, const float* dp, const int* tlen, float dp_extra,
                                         float* dq, float* dk, int B, int T, int d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B * T) return;
    int b = warp / T;
    int t = warp % T;
    int Tb = tlen[b];
    float* dqr = dq + (long)warp * d;
    if (t == 0 || t >= Tb) {
        for (int i = lane; i < d; i += 32) dqr[i] = 0.f;
    } else {
        const float* qr = q + (long)warp * d;
        const float* kr = k + (long)(warp - 1) * d;
        float qk = 0.f, qq = 0.f, kk = 0.f;
        for (int i = lane; i < d; i += 32) { qk += qr[i] * kr[i]; qq += qr[i] * qr[i]; kk += kr[i] * kr[i]; }
        qk = warp_sum(qk); qq = warp_sum(qq); kk = warp_sum(kk);
        float inv = rsqrtf(qq * kk + 1e-12f);
        float c = qk * inv;
        float g = -0.5f * (dp[warp] + dp_extra);
        float* dkr = dk + (long)(warp - 1) * d;
        for (int i = lane; i < d; i += 32) {
            dqr[i] = g * (kr[i] * inv - c * qr[i] / (qq + 1e-12f));
            dkr[i] = g * (qr[i] * inv - c * kr[i] / (kk + 1e-12f));
        }
    }
    if (t >= Tb - 1) {
        float* dkl = dk + (long)warp * d;
        for (int i = lane; i < d; i += 32) dkl[i] = 0.f;
    }
}

// ---------------------------------------------------------------- tensor-core attention (TF32)
//
// FlashAttention-2 style on mma.sync.m16n8k8 (TF32 inputs, f32 accumulation). A block of 4 warps
// owns 64 query rows; each warp owns 16 rows and keeps its Q fragments, the output accumulator
// and the online-softmax state in registers. K/V tiles of 64 keys go through shared memory,
// rounded to TF32 once at load. Score tiles are converted from the accumulator layout to the
// A-operand layout with warp shuffles (no shared-memory round trip).
//
// Fragment layouts of m16n8k8 (g = lane / 4, q = lane % 4):
//   A (16x8, row-major):  a0 (g, q)   a1 (g+8, q)   a2 (g, q+4)   a3 (g+8, q+4)
//   B (8x8, k x n):       b0 (k=q, n=g)   b1 (k=q+4, n=g)
//   C (16x8):             c0 (g, 2q)  c1 (g, 2q+1)  c2 (g+8, 2q)  c3 (g+8, 2q+1)

#define TC_BLOCK 64
#define TC_THREADS 128

// TF32 mma needs sm_80+. On older GPUs (e.g. T4, sm_75) the module still compiles, the host
// turns TF32 off (Device.init) and these kernels are never launched; if they are, they trap.
__device__ __forceinline__ unsigned to_tf32(float x) {
#if __CUDA_ARCH__ >= 800
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    __trap();
    return 0u;
#endif
}

__device__ __forceinline__ void mma_tf32(float c[4], const unsigned a[4], unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// Accumulator tile (16x8, C layout) -> A fragment (16x8, rounded to TF32).
__device__ __forceinline__ void c_to_a(const float c[4], unsigned a[4], int lane) {
    int q = lane & 3;
    int s0 = (lane & ~3) | (q >> 1), s1 = s0 + 2;
    bool odd = q & 1;
    float x0 = __shfl_sync(0xffffffffu, c[0], s0), x1 = __shfl_sync(0xffffffffu, c[1], s0);
    float y0 = __shfl_sync(0xffffffffu, c[2], s0), y1 = __shfl_sync(0xffffffffu, c[3], s0);
    float z0 = __shfl_sync(0xffffffffu, c[0], s1), z1 = __shfl_sync(0xffffffffu, c[1], s1);
    float w0 = __shfl_sync(0xffffffffu, c[2], s1), w1 = __shfl_sync(0xffffffffu, c[3], s1);
    a[0] = to_tf32(odd ? x1 : x0);
    a[1] = to_tf32(odd ? y1 : y0);
    a[2] = to_tf32(odd ? z1 : z0);
    a[3] = to_tf32(odd ? w1 : w0);
}

// Load rows [r0, r0 + 64) of a row-major slice (row stride row_stride) into a TF32-rounded shared
// tile with row stride LD; rows beyond rlast are zero.
template <int D, int LD>
__device__ __forceinline__ void tc_load_tile(float* dst, const float* src, long row_stride, int r0, int rlast) {
    for (int e = threadIdx.x; e < TC_BLOCK * (D / 4); e += TC_THREADS) {
        int r = e / (D / 4), c4 = e % (D / 4), j = r0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (j <= rlast) v = *reinterpret_cast<const float4*>(src + (long)j * row_stride + c4 * 4);
        float4 t;
        t.x = __uint_as_float(to_tf32(v.x));
        t.y = __uint_as_float(to_tf32(v.y));
        t.z = __uint_as_float(to_tf32(v.z));
        t.w = __uint_as_float(to_tf32(v.w));
        *reinterpret_cast<float4*>(dst + r * LD + c4 * 4) = t;
    }
}

// grid (ceil(T/64), H, B), block 128. Same contract as attn_fwd_impl (o, lse of scaled scores).
template <int D>
__device__ void attn_fwd_tc_impl(const float* qkv, float* o, float* lse, int T, int H, int window, const int* lo) {
    constexpr int KLD = D + 4;  // B operand indexed (n = key row, k = feature): conflict-free
    constexpr int VLD = D + 8;  // B operand indexed (k = key row, n = feature): conflict-free
    __shared__ __align__(16) float Ks[TC_BLOCK * KLD];
    __shared__ __align__(16) float Vs[TC_BLOCK * VLD];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, q = lane & 3;
    int b = blockIdx.z, h = blockIdx.y;
    int q0 = blockIdx.x * TC_BLOCK;
    int wq0 = q0 + warp * 16;
    int r0 = wq0 + g, r1 = r0 + 8;
    int d = H * D;
    long rs = 3L * d;
    const float* base = qkv + (long)b * T * rs;
    float scale = rsqrtf((float)D);

    unsigned qa[D / 8][4];
#pragma unroll
    for (int ks = 0; ks < D / 8; ks++) {
        int c = h * D + ks * 8 + q;
        qa[ks][0] = to_tf32(r0 < T ? base[r0 * rs + c] * scale : 0.f);
        qa[ks][1] = to_tf32(r1 < T ? base[r1 * rs + c] * scale : 0.f);
        qa[ks][2] = to_tf32(r0 < T ? base[r0 * rs + c + 4] * scale : 0.f);
        qa[ks][3] = to_tf32(r1 < T ? base[r1 * rs + c + 4] * scale : 0.f);
    }
    float acc[D / 8][4];
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) acc[nf][0] = acc[nf][1] = acc[nf][2] = acc[nf][3] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    int lo0 = (lo != nullptr && r0 < T) ? lo[(long)b * T + r0] : 0;
    int lo1 = (lo != nullptr && r1 < T) ? lo[(long)b * T + r1] : 0;

    int kmin = max(0, q0 - window);
    int kmax = min(T - 1, q0 + TC_BLOCK - 1);
    for (int k0 = kmin; k0 <= kmax; k0 += TC_BLOCK) {
        __syncthreads();
        tc_load_tile<D, KLD>(Ks, base + d + h * D, rs, k0, kmax);
        tc_load_tile<D, VLD>(Vs, base + 2 * d + h * D, rs, k0, kmax);
        __syncthreads();
        // whole tile invisible to this warp's rows (future keys or beyond the window)?
        if (k0 > wq0 + 15 || (long)k0 + TC_BLOCK - 1 < (long)wq0 - window) continue;

        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const float* kr = Ks + (nt * 8 + g) * KLD + q;
#pragma unroll
            for (int ks = 0; ks < D / 8; ks++)
                mma_tf32(s[nt], qa[ks], __float_as_uint(kr[ks * 8]), __float_as_uint(kr[ks * 8 + 4]));
        }
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = e < 2 ? r0 : r1;
                int key = k0 + nt * 8 + 2 * q + (e & 1);
                bool ok = key <= row && row - key <= window && key <= kmax && key >= (e < 2 ? lo0 : lo1);
                if (!ok) s[nt][e] = NEG_INF;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        float b0 = mx0 == NEG_INF ? 0.f : mx0, b1 = mx1 == NEG_INF ? 0.f : mx1;
        float c0 = __expf(m0 - b0), c1 = __expf(m1 - b1);
        m0 = mx0;
        m1 = mx1;
        l0 *= c0;
        l1 *= c1;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            acc[nf][0] *= c0;
            acc[nf][1] *= c0;
            acc[nf][2] *= c1;
            acc[nf][3] *= c1;
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = __expf(s[nt][0] - b0);
            s[nt][1] = __expf(s[nt][1] - b0);
            s[nt][2] = __expf(s[nt][2] - b1);
            s[nt][3] = __expf(s[nt][3] - b1);
            l0 += s[nt][0] + s[nt][1];
            l1 += s[nt][2] + s[nt][3];
        }
#pragma unroll
        for (int kt = 0; kt < 8; kt++) {
            unsigned pa[4];
            c_to_a(s[kt], pa, lane);
            const float* vr = Vs + (kt * 8 + q) * VLD + g;
#pragma unroll
            for (int nf = 0; nf < D / 8; nf++)
                mma_tf32(acc[nf], pa, __float_as_uint(vr[nf * 8]), __float_as_uint(vr[4 * VLD + nf * 8]));
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (r0 < T) {
        float inv = 1.f / l0;
        float* orow = o + ((long)b * T + r0) * d + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(orow + nf * 8) = make_float2(acc[nf][0] * inv, acc[nf][1] * inv);
        if (q == 0) lse[((long)b * H + h) * T + r0] = m0 + logf(l0);
    }
    if (r1 < T) {
        float inv = 1.f / l1;
        float* orow = o + ((long)b * T + r1) * d + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(orow + nf * 8) = make_float2(acc[nf][2] * inv, acc[nf][3] * inv);
        if (q == 0) lse[((long)b * H + h) * T + r1] = m1 + logf(l1);
    }
}

#define TC_INSTANCES(D)                                                                                    \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                               \
        attn_fwd_tc_##D(const float* qkv, float* o, float* lse, int T, int H, int window, const int* lo) { \
        attn_fwd_tc_impl<D>(qkv, o, lse, T, H, window, lo);                                                \
    }

TC_INSTANCES(32)
TC_INSTANCES(64)

// Load row r of a [*, row_stride] slice as an A fragment set (16 rows r0 / r0 + 8, D columns),
// multiplied by mul and rounded to TF32; rows >= T are zero.
template <int D>
__device__ __forceinline__ void tc_load_a(unsigned fr[D / 8][4], const float* src, long row_stride, int r0, int r1,
                                          int T, int q, float mul) {
#pragma unroll
    for (int ks = 0; ks < D / 8; ks++) {
        int c = ks * 8 + q;
        fr[ks][0] = to_tf32(r0 < T ? src[r0 * row_stride + c] * mul : 0.f);
        fr[ks][1] = to_tf32(r1 < T ? src[r1 * row_stride + c] * mul : 0.f);
        fr[ks][2] = to_tf32(r0 < T ? src[r0 * row_stride + c + 4] * mul : 0.f);
        fr[ks][3] = to_tf32(r1 < T ? src[r1 * row_stride + c + 4] * mul : 0.f);
    }
}

// acc[8][4] = A (16 x D, fragments) * Bt^T where Bt is a shared [64][LD] tile (rows = n).
template <int D, int LD>
__device__ __forceinline__ void tc_mm_nt(float acc[8][4], const unsigned a[D / 8][4], const float* Bt, int g, int q) {
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
        const float* br = Bt + (nt * 8 + g) * LD + q;
#pragma unroll
        for (int ks = 0; ks < D / 8; ks++)
            mma_tf32(acc[nt], a[ks], __float_as_uint(br[ks * 8]), __float_as_uint(br[ks * 8 + 4]));
    }
}

// out[D/8][4] += P (16 x 64, accumulator layout) * B where B is a shared [64][LD] tile (rows = k).
template <int D, int LD>
__device__ __forceinline__ void tc_mm_pn(float out[D / 8][4], const float p[8][4], const float* B, int lane) {
    int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
        unsigned pa[4];
        c_to_a(p[kt], pa, lane);
        const float* br = B + (kt * 8 + q) * LD + g;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            mma_tf32(out[nf], pa, __float_as_uint(br[nf * 8]), __float_as_uint(br[4 * LD + nf * 8]));
    }
}

// dQ: grid (ceil(T/64), H, B), block 128; same contract as attn_bwd_dq_impl.
template <int D>
__device__ void attn_bwd_dq_tc_impl(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,
                                    int T, int H, int window, const int* lo) {
    constexpr int LD = D + 4;
    __shared__ __align__(16) float Ks[TC_BLOCK * LD];
    __shared__ __align__(16) float Vs[TC_BLOCK * LD];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, q = lane & 3;
    int b = blockIdx.z, h = blockIdx.y;
    int q0 = blockIdx.x * TC_BLOCK;
    int wq0 = q0 + warp * 16;
    int r0 = wq0 + g, r1 = r0 + 8;
    int d = H * D;
    long rs = 3L * d;
    const float* base = qkv + (long)b * T * rs;
    float scale = rsqrtf((float)D);

    unsigned qa[D / 8][4], ga[D / 8][4];
    tc_load_a<D>(qa, base + h * D, rs, r0, r1, T, q, scale);
    tc_load_a<D>(ga, dO + (long)b * T * d + h * D, d, r0, r1, T, q, 1.f);
    long hb = ((long)b * H + h) * T;
    float L0 = r0 < T ? lse[hb + r0] : 0.f, L1 = r1 < T ? lse[hb + r1] : 0.f;
    float D0 = r0 < T ? Dv[hb + r0] : 0.f, D1 = r1 < T ? Dv[hb + r1] : 0.f;
    int lo0 = (lo != nullptr && r0 < T) ? lo[(long)b * T + r0] : 0;
    int lo1 = (lo != nullptr && r1 < T) ? lo[(long)b * T + r1] : 0;
    float dq[D / 8][4];
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) dq[nf][0] = dq[nf][1] = dq[nf][2] = dq[nf][3] = 0.f;

    int kmin = max(0, q0 - window);
    int kmax = min(T - 1, q0 + TC_BLOCK - 1);
    for (int k0 = kmin; k0 <= kmax; k0 += TC_BLOCK) {
        __syncthreads();
        tc_load_tile<D, LD>(Ks, base + d + h * D, rs, k0, kmax);
        tc_load_tile<D, LD>(Vs, base + 2 * d + h * D, rs, k0, kmax);
        __syncthreads();
        if (k0 > wq0 + 15 || (long)k0 + TC_BLOCK - 1 < (long)wq0 - window) continue;
        float s[8][4], dp[8][4];
        tc_mm_nt<D, LD>(s, qa, Ks, g, q);
        tc_mm_nt<D, LD>(dp, ga, Vs, g, q);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = e < 2 ? r0 : r1;
                int key = k0 + nt * 8 + 2 * q + (e & 1);
                bool ok = row < T && key <= row && row - key <= window && key <= kmax && key >= (e < 2 ? lo0 : lo1);
                float p = ok ? __expf(s[nt][e] - (e < 2 ? L0 : L1)) : 0.f;
                s[nt][e] = p * (dp[nt][e] - (e < 2 ? D0 : D1));  // dS
            }
        }
        tc_mm_pn<D, LD>(dq, s, Ks, lane);
    }
    if (r0 < T) {
        float* row = dqkv + ((long)b * T + r0) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(row + nf * 8) = make_float2(dq[nf][0] * scale, dq[nf][1] * scale);
    }
    if (r1 < T) {
        float* row = dqkv + ((long)b * T + r1) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(row + nf * 8) = make_float2(dq[nf][2] * scale, dq[nf][3] * scale);
    }
}

// dK, dV: grid (ceil(T/64), H, B), block 128; each warp owns 16 key rows. Same contract as
// attn_bwd_dkv_impl. Scores are computed transposed (keys x queries).
template <int D>
__device__ void attn_bwd_dkv_tc_impl(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,
                                     int T, int H, int window, const int* lo) {
    constexpr int LD = D + 4;
    __shared__ __align__(16) float Qs[TC_BLOCK * LD];
    __shared__ __align__(16) float Gs[TC_BLOCK * LD];
    __shared__ float Ls[TC_BLOCK];
    __shared__ float Ds[TC_BLOCK];
    __shared__ int Los[TC_BLOCK];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, q = lane & 3;
    int b = blockIdx.z, h = blockIdx.y;
    int j0 = blockIdx.x * TC_BLOCK;
    int wj0 = j0 + warp * 16;
    int r0 = wj0 + g, r1 = r0 + 8;  // this thread's key rows
    int d = H * D;
    long rs = 3L * d;
    const float* base = qkv + (long)b * T * rs;
    const float* gbase = dO + (long)b * T * d + h * D;
    float scale = rsqrtf((float)D);
    long hb = ((long)b * H + h) * T;

    unsigned ka[D / 8][4], va[D / 8][4];
    tc_load_a<D>(ka, base + d + h * D, rs, r0, r1, T, q, scale);
    tc_load_a<D>(va, base + 2 * d + h * D, rs, r0, r1, T, q, 1.f);
    float dk[D / 8][4], dv[D / 8][4];
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) {
        dk[nf][0] = dk[nf][1] = dk[nf][2] = dk[nf][3] = 0.f;
        dv[nf][0] = dv[nf][1] = dv[nf][2] = dv[nf][3] = 0.f;
    }

    int tmax = (int)min((long)T - 1, (long)j0 + TC_BLOCK - 1 + window);
    for (int t0 = j0; t0 <= tmax; t0 += TC_BLOCK) {
        __syncthreads();
        tc_load_tile<D, LD>(Qs, base + h * D, rs, t0, tmax);
        tc_load_tile<D, LD>(Gs, gbase, d, t0, tmax);
        if (threadIdx.x < TC_BLOCK) {
            int t = t0 + threadIdx.x;
            Ls[threadIdx.x] = t <= tmax ? lse[hb + t] : 0.f;
            Ds[threadIdx.x] = t <= tmax ? Dv[hb + t] : 0.f;
            Los[threadIdx.x] = (lo != nullptr && t <= tmax) ? lo[(long)b * T + t] : 0;
        }
        __syncthreads();
        if (t0 + TC_BLOCK - 1 < wj0 || (long)t0 > (long)wj0 + 15 + window) continue;
        float s[8][4], dp[8][4];
        tc_mm_nt<D, LD>(s, ka, Qs, g, q);   // S^T = K Q^T (scaled)
        tc_mm_nt<D, LD>(dp, va, Gs, g, q);  // dP^T = V dO^T
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = e < 2 ? r0 : r1;
                int c = nt * 8 + 2 * q + (e & 1);
                int t = t0 + c;
                bool ok = key < T && t >= key && t - key <= window && t <= tmax && key >= Los[c];
                float p = ok ? __expf(s[nt][e] - Ls[c]) : 0.f;
                s[nt][e] = p;
                dp[nt][e] = p * (dp[nt][e] - Ds[c]);  // dS^T
            }
        }
        tc_mm_pn<D, LD>(dv, s, Gs, lane);   // dV += P^T dO
        tc_mm_pn<D, LD>(dk, dp, Qs, lane);  // dK += dS^T Q (unscaled Q; scale applied below)
    }
    if (r0 < T) {
        float* row = dqkv + ((long)b * T + r0) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            *reinterpret_cast<float2*>(row + d + nf * 8) = make_float2(dk[nf][0] * scale, dk[nf][1] * scale);
            *reinterpret_cast<float2*>(row + 2 * d + nf * 8) = make_float2(dv[nf][0], dv[nf][1]);
        }
    }
    if (r1 < T) {
        float* row = dqkv + ((long)b * T + r1) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            *reinterpret_cast<float2*>(row + d + nf * 8) = make_float2(dk[nf][2] * scale, dk[nf][3] * scale);
            *reinterpret_cast<float2*>(row + 2 * d + nf * 8) = make_float2(dv[nf][2], dv[nf][3]);
        }
    }
}

#define TC_BWD_INSTANCES(D)                                                                                     \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                    \
        attn_bwd_dq_tc_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,   \
                           int T, int H, int window, const int* lo) {                                           \
        attn_bwd_dq_tc_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window, lo);                                       \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                    \
        attn_bwd_dkv_tc_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,  \
                            int T, int H, int window, const int* lo) {                                          \
        attn_bwd_dkv_tc_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window, lo);                                      \
    }

TC_BWD_INSTANCES(32)
TC_BWD_INSTANCES(64)

// ================================================================ FP16 Tensor Core attention (sm_75+)
// Uses mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (Turing/T4 sm_75 and sm_80+) with FP32
// softmax & accumulation. Same contract as attn_*_impl. Backward scales dO/Dv by 512 before FP16
// conversion and unscales outputs in FP32 to prevent subnormal underflow of 1/N-scaled gradients.

__device__ __forceinline__ void mma_f16(float c[4], const unsigned a[2], unsigned b0) {
#if __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
#else
    __trap();
#endif
}

template <int D, int LD>
__device__ __forceinline__ void f16_load_tile(unsigned short* dst, const float* src, long row_stride, int r0, int rlast, float mul) {
    for (int e = threadIdx.x; e < TC_BLOCK * (D / 4); e += TC_THREADS) {
        int r = e / (D / 4), c4 = e % (D / 4), j = r0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (j <= rlast) v = *reinterpret_cast<const float4*>(src + (long)j * row_stride + c4 * 4);
        uint2 p;
        p.x = pack_f16x2(v.x * mul, v.y * mul);
        p.y = pack_f16x2(v.z * mul, v.w * mul);
        *reinterpret_cast<uint2*>(dst + r * LD + c4 * 4) = p;
    }
}

template <int D>
__device__ __forceinline__ void f16_load_a(unsigned fr[D / 8][2], const float* src, long row_stride, int r0, int r1,
                                           int T, int q, float mul) {
#pragma unroll
    for (int ks = 0; ks < D / 8; ks++) {
        int c = ks * 8 + 2 * q;
        float a0 = r0 < T ? src[r0 * row_stride + c] * mul : 0.f;
        float a1 = r0 < T ? src[r0 * row_stride + c + 1] * mul : 0.f;
        float b0 = r1 < T ? src[r1 * row_stride + c] * mul : 0.f;
        float b1 = r1 < T ? src[r1 * row_stride + c + 1] * mul : 0.f;
        fr[ks][0] = pack_f16x2(a0, a1);
        fr[ks][1] = pack_f16x2(b0, b1);
    }
}

template <int D, int LD>
__device__ __forceinline__ void f16_mm_nt(float acc[8][4], const unsigned a[D / 8][2], const unsigned short* Bt, int g, int q) {
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
        const unsigned short* br = Bt + (nt * 8 + g) * LD + 2 * q;
#pragma unroll
        for (int ks = 0; ks < D / 8; ks++) {
            unsigned b0 = *reinterpret_cast<const unsigned*>(br + ks * 8);
            mma_f16(acc[nt], a[ks], b0);
        }
    }
}

template <int D, int LD>
__device__ __forceinline__ void f16_mm_pn(float out[D / 8][4], const float p[8][4], const unsigned short* B, int g, int q) {
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
        unsigned pa[2];
        pa[0] = pack_f16x2(p[kt][0], p[kt][1]);
        pa[1] = pack_f16x2(p[kt][2], p[kt][3]);
        const unsigned short* r0 = B + (kt * 8 + 2 * q) * LD + g;
        const unsigned short* r1 = r0 + LD;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            unsigned b0 = (unsigned)r0[nf * 8] | ((unsigned)r1[nf * 8] << 16);
            mma_f16(out[nf], pa, b0);
        }
    }
}

// Per-warp dynamically scaled f16_mm_pn: normalizes `p` to max_abs = 1024 before FP16 packing,
// eliminating subnormal underflow of tiny p*(dP - D) tiles at long sequence lengths (T=4096+)
// and preventing FP16 overflow at any dO scale.
template <int D, int LD>
__device__ __forceinline__ void f16_mm_pn_scaled(float out[D / 8][4], const float p[8][4], const unsigned short* B, int g, int q) {
    float mx = 0.f;
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
        mx = fmaxf(mx, fmaxf(fabsf(p[kt][0]), fabsf(p[kt][1])));
        mx = fmaxf(mx, fmaxf(fabsf(p[kt][2]), fabsf(p[kt][3])));
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (mx == 0.f) return;
    float sc = 1024.f / mx;
    float inv_sc = mx * (1.f / 1024.f);
    float acc[D / 8][4];
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) acc[nf][0] = acc[nf][1] = acc[nf][2] = acc[nf][3] = 0.f;
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
        unsigned pa[2];
        pa[0] = pack_f16x2(p[kt][0] * sc, p[kt][1] * sc);
        pa[1] = pack_f16x2(p[kt][2] * sc, p[kt][3] * sc);
        const unsigned short* r0 = B + (kt * 8 + 2 * q) * LD + g;
        const unsigned short* r1 = r0 + LD;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            unsigned b0 = (unsigned)r0[nf * 8] | ((unsigned)r1[nf * 8] << 16);
            mma_f16(acc[nf], pa, b0);
        }
    }
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) {
        out[nf][0] += acc[nf][0] * inv_sc;
        out[nf][1] += acc[nf][1] * inv_sc;
        out[nf][2] += acc[nf][2] * inv_sc;
        out[nf][3] += acc[nf][3] * inv_sc;
    }
}

template <int D>
__device__ void attn_fwd_f16_impl(const float* qkv, float* o, float* lse, int T, int H, int window, const int* lo) {
    constexpr int LD = D + 8;  // multiple of 8 halfs (16 B aligned, conflict-free)
    __shared__ __align__(16) unsigned short Ks[TC_BLOCK * LD];
    __shared__ __align__(16) unsigned short Vs[TC_BLOCK * LD];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, q = lane & 3;
    int b = blockIdx.z, h = blockIdx.y;
    int q0 = blockIdx.x * TC_BLOCK;
    int wq0 = q0 + warp * 16;
    int r0 = wq0 + g, r1 = r0 + 8;
    int d = H * D;
    long rs = 3L * d;
    const float* base = qkv + (long)b * T * rs;
    float scale = rsqrtf((float)D);

    unsigned qa[D / 8][2];
    f16_load_a<D>(qa, base + h * D, rs, r0, r1, T, q, scale);
    float acc[D / 8][4];
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) acc[nf][0] = acc[nf][1] = acc[nf][2] = acc[nf][3] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    int lo0 = (lo != nullptr && r0 < T) ? lo[(long)b * T + r0] : 0;
    int lo1 = (lo != nullptr && r1 < T) ? lo[(long)b * T + r1] : 0;

    int kmin = max(0, q0 - window);
    int kmax = min(T - 1, q0 + TC_BLOCK - 1);
    for (int k0 = kmin; k0 <= kmax; k0 += TC_BLOCK) {
        __syncthreads();
        f16_load_tile<D, LD>(Ks, base + d + h * D, rs, k0, kmax, 1.f);
        f16_load_tile<D, LD>(Vs, base + 2 * d + h * D, rs, k0, kmax, 1.f);
        __syncthreads();
        if (k0 > wq0 + 15 || (long)k0 + TC_BLOCK - 1 < (long)wq0 - window) continue;

        float s[8][4];
        f16_mm_nt<D, LD>(s, qa, Ks, g, q);
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = e < 2 ? r0 : r1;
                int key = k0 + nt * 8 + 2 * q + (e & 1);
                bool ok = key <= row && row - key <= window && key <= kmax && key >= (e < 2 ? lo0 : lo1);
                if (!ok) s[nt][e] = NEG_INF;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        float b0 = mx0 == NEG_INF ? 0.f : mx0, b1 = mx1 == NEG_INF ? 0.f : mx1;
        float c0 = __expf(m0 - b0), c1 = __expf(m1 - b1);
        m0 = mx0;
        m1 = mx1;
        l0 *= c0;
        l1 *= c1;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            acc[nf][0] *= c0; acc[nf][1] *= c0;
            acc[nf][2] *= c1; acc[nf][3] *= c1;
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = __expf(s[nt][0] - b0);
            s[nt][1] = __expf(s[nt][1] - b0);
            s[nt][2] = __expf(s[nt][2] - b1);
            s[nt][3] = __expf(s[nt][3] - b1);
            l0 += s[nt][0] + s[nt][1];
            l1 += s[nt][2] + s[nt][3];
        }
        f16_mm_pn<D, LD>(acc, s, Vs, g, q);
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (r0 < T) {
        float inv = 1.f / l0;
        float* orow = o + ((long)b * T + r0) * d + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(orow + nf * 8) = make_float2(acc[nf][0] * inv, acc[nf][1] * inv);
        if (q == 0) lse[((long)b * H + h) * T + r0] = m0 + logf(l0);
    }
    if (r1 < T) {
        float inv = 1.f / l1;
        float* orow = o + ((long)b * T + r1) * d + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(orow + nf * 8) = make_float2(acc[nf][2] * inv, acc[nf][3] * inv);
        if (q == 0) lse[((long)b * H + h) * T + r1] = m1 + logf(l1);
    }
}

#define F16_GSCALE 512.f
#define F16_INV_GSCALE (1.f / 512.f)

template <int D>
__device__ void attn_bwd_dq_f16_impl(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,
                                     int T, int H, int window, const int* lo) {
    constexpr int LD = D + 8;
    __shared__ __align__(16) unsigned short Ks[TC_BLOCK * LD];
    __shared__ __align__(16) unsigned short Vs[TC_BLOCK * LD];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, q = lane & 3;
    int b = blockIdx.z, h = blockIdx.y;
    int q0 = blockIdx.x * TC_BLOCK;
    int wq0 = q0 + warp * 16;
    int r0 = wq0 + g, r1 = r0 + 8;
    int d = H * D;
    long rs = 3L * d;
    const float* base = qkv + (long)b * T * rs;
    float scale = rsqrtf((float)D);

    unsigned qa[D / 8][2], ga[D / 8][2];
    f16_load_a<D>(qa, base + h * D, rs, r0, r1, T, q, scale);
    f16_load_a<D>(ga, dO + (long)b * T * d + h * D, d, r0, r1, T, q, F16_GSCALE);
    long hb = ((long)b * H + h) * T;
    float L0 = r0 < T ? lse[hb + r0] : 0.f, L1 = r1 < T ? lse[hb + r1] : 0.f;
    float D0 = r0 < T ? Dv[hb + r0] * F16_GSCALE : 0.f, D1 = r1 < T ? Dv[hb + r1] * F16_GSCALE : 0.f;
    int lo0 = (lo != nullptr && r0 < T) ? lo[(long)b * T + r0] : 0;
    int lo1 = (lo != nullptr && r1 < T) ? lo[(long)b * T + r1] : 0;
    float dq[D / 8][4];
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) dq[nf][0] = dq[nf][1] = dq[nf][2] = dq[nf][3] = 0.f;

    int kmin = max(0, q0 - window);
    int kmax = min(T - 1, q0 + TC_BLOCK - 1);
    for (int k0 = kmin; k0 <= kmax; k0 += TC_BLOCK) {
        __syncthreads();
        f16_load_tile<D, LD>(Ks, base + d + h * D, rs, k0, kmax, 1.f);
        f16_load_tile<D, LD>(Vs, base + 2 * d + h * D, rs, k0, kmax, 1.f);
        __syncthreads();
        if (k0 > wq0 + 15 || (long)k0 + TC_BLOCK - 1 < (long)wq0 - window) continue;
        float s[8][4], dp[8][4];
        f16_mm_nt<D, LD>(s, qa, Ks, g, q);
        f16_mm_nt<D, LD>(dp, ga, Vs, g, q);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = e < 2 ? r0 : r1;
                int key = k0 + nt * 8 + 2 * q + (e & 1);
                bool ok = row < T && key <= row && row - key <= window && key <= kmax && key >= (e < 2 ? lo0 : lo1);
                float p = ok ? __expf(s[nt][e] - (e < 2 ? L0 : L1)) : 0.f;
                s[nt][e] = p * (dp[nt][e] - (e < 2 ? D0 : D1));
            }
        }
        f16_mm_pn_scaled<D, LD>(dq, s, Ks, g, q);
    }
    float out_scale = scale * F16_INV_GSCALE;
    if (r0 < T) {
        float* row = dqkv + ((long)b * T + r0) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(row + nf * 8) = make_float2(dq[nf][0] * out_scale, dq[nf][1] * out_scale);
    }
    if (r1 < T) {
        float* row = dqkv + ((long)b * T + r1) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++)
            *reinterpret_cast<float2*>(row + nf * 8) = make_float2(dq[nf][2] * out_scale, dq[nf][3] * out_scale);
    }
}

template <int D>
__device__ void attn_bwd_dkv_f16_impl(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,
                                      int T, int H, int window, const int* lo) {
    constexpr int LD = D + 8;
    __shared__ __align__(16) unsigned short Qs[TC_BLOCK * LD];
    __shared__ __align__(16) unsigned short Gs[TC_BLOCK * LD];
    __shared__ float Ls[TC_BLOCK];
    __shared__ float Ds[TC_BLOCK];
    __shared__ int Los[TC_BLOCK];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, q = lane & 3;
    int b = blockIdx.z, h = blockIdx.y;
    int j0 = blockIdx.x * TC_BLOCK;
    int wj0 = j0 + warp * 16;
    int r0 = wj0 + g, r1 = r0 + 8;
    int d = H * D;
    long rs = 3L * d;
    const float* base = qkv + (long)b * T * rs;
    const float* gbase = dO + (long)b * T * d + h * D;
    float scale = rsqrtf((float)D);
    long hb = ((long)b * H + h) * T;

    unsigned ka[D / 8][2], va[D / 8][2];
    f16_load_a<D>(ka, base + d + h * D, rs, r0, r1, T, q, scale);
    f16_load_a<D>(va, base + 2 * d + h * D, rs, r0, r1, T, q, 1.f);
    float dk[D / 8][4], dv[D / 8][4];
#pragma unroll
    for (int nf = 0; nf < D / 8; nf++) {
        dk[nf][0] = dk[nf][1] = dk[nf][2] = dk[nf][3] = 0.f;
        dv[nf][0] = dv[nf][1] = dv[nf][2] = dv[nf][3] = 0.f;
    }

    int tmax = (int)min((long)T - 1, (long)j0 + TC_BLOCK - 1 + window);
    for (int t0 = j0; t0 <= tmax; t0 += TC_BLOCK) {
        __syncthreads();
        f16_load_tile<D, LD>(Qs, base + h * D, rs, t0, tmax, 1.f);
        f16_load_tile<D, LD>(Gs, gbase, d, t0, tmax, F16_GSCALE);
        if (threadIdx.x < TC_BLOCK) {
            int t = t0 + threadIdx.x;
            Ls[threadIdx.x] = t <= tmax ? lse[hb + t] : 0.f;
            Ds[threadIdx.x] = t <= tmax ? Dv[hb + t] * F16_GSCALE : 0.f;
            Los[threadIdx.x] = (lo != nullptr && t <= tmax) ? lo[(long)b * T + t] : 0;
        }
        __syncthreads();
        if (t0 + TC_BLOCK - 1 < wj0 || (long)t0 > (long)wj0 + 15 + window) continue;
        float s[8][4], dp[8][4];
        f16_mm_nt<D, LD>(s, ka, Qs, g, q);
        f16_mm_nt<D, LD>(dp, va, Gs, g, q);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = e < 2 ? r0 : r1;
                int c = nt * 8 + 2 * q + (e & 1);
                int t = t0 + c;
                bool ok = key < T && t >= key && t - key <= window && t <= tmax && key >= Los[c];
                float p = ok ? __expf(s[nt][e] - Ls[c]) : 0.f;
                s[nt][e] = p;
                dp[nt][e] = p * (dp[nt][e] - Ds[c]);
            }
        }
        f16_mm_pn_scaled<D, LD>(dv, s, Gs, g, q);
        f16_mm_pn_scaled<D, LD>(dk, dp, Qs, g, q);
    }
    float kscale = scale * F16_INV_GSCALE;
    if (r0 < T) {
        float* row = dqkv + ((long)b * T + r0) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            *reinterpret_cast<float2*>(row + d + nf * 8) = make_float2(dk[nf][0] * kscale, dk[nf][1] * kscale);
            *reinterpret_cast<float2*>(row + 2 * d + nf * 8) = make_float2(dv[nf][0] * F16_INV_GSCALE, dv[nf][1] * F16_INV_GSCALE);
        }
    }
    if (r1 < T) {
        float* row = dqkv + ((long)b * T + r1) * rs + h * D + 2 * q;
#pragma unroll
        for (int nf = 0; nf < D / 8; nf++) {
            *reinterpret_cast<float2*>(row + d + nf * 8) = make_float2(dk[nf][2] * kscale, dk[nf][3] * kscale);
            *reinterpret_cast<float2*>(row + 2 * d + nf * 8) = make_float2(dv[nf][2] * F16_INV_GSCALE, dv[nf][3] * F16_INV_GSCALE);
        }
    }
}

#define F16_ATT_INSTANCES(D)                                                                                     \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                     \
        attn_fwd_f16_##D(const float* qkv, float* o, float* lse, int T, int H, int window, const int* lo) {      \
        attn_fwd_f16_impl<D>(qkv, o, lse, T, H, window, lo);                                                     \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                     \
        attn_bwd_dq_f16_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,   \
                            int T, int H, int window, const int* lo) {                                           \
        attn_bwd_dq_f16_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window, lo);                                       \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                     \
        attn_bwd_dkv_f16_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,  \
                             int T, int H, int window, const int* lo) {                                          \
        attn_bwd_dkv_f16_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window, lo);                                      \
    }

F16_ATT_INSTANCES(32)
F16_ATT_INSTANCES(64)

// ================================================================ HPGM, one latent level (hpgm.zig)
// Per sequence b of length T, position n = b*T + t. Ends: mend[n] = 1 if a segment ends with
// byte t; start[n] = 1 if one starts at t (start[b*T] = 1). kid[n] segment index, cstart[b*T+j]
// first byte of segment j, ccount[b] number of segments. cnt[n] = bytes of the current segment
// up to and including t (1..n_max); valid[n] = boundary at t is not forced. Latent rows are
// [mu (dz) | log-sigma raw (dz)]; log sigma = 4 tanh((raw + bias) / 4).

__device__ __forceinline__ unsigned long long hpgm_mix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform in (0, 1) from a counter-based hash (clamped strictly inside (0, 1) so float32
// round-to-even at x>>40 == 2^24-1 can never produce 1.0f and make -log(-log(u)) == +inf).
__device__ __forceinline__ float hpgm_uniform(unsigned long long seed, unsigned long long i) {
    unsigned long long x = hpgm_mix(seed ^ hpgm_mix(i));
    float u = ((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ float hpgm_bound(float raw) { return 4.f * tanhf(0.25f * raw); }

__device__ __forceinline__ float hpgm_logsig(float x) { return x >= 0.f ? -log1pf(__expf(-x)) : x - log1pf(__expf(x)); }

// logi[i] (i < n_log): logistic noise; eps[i] (i < n_eps): N(0, 1) (Box-Muller).
extern "C" __global__ void hpgm_noise(float* logi, float* eps, int n_log, int n_eps, unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_log) {
        float u = hpgm_uniform(seed, (unsigned long long)i);
        logi[i] = logf(u) - logf(1.f - u);
    }
    if (i < n_eps) {
        unsigned long long s2 = seed ^ 0xA5A5A5A5DEADBEEFull;
        float u1 = hpgm_uniform(s2, 2ull * i), u2 = hpgm_uniform(s2, 2ull * i + 1);
        eps[i] = sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
    }
}

// Categorical HPGM noise: logi[i] logistic noise; eps[i] Gumbel(0, 1) = -log(-log(u)).
extern "C" __global__ void hpgm_noise_cat(float* logi, float* eps, int n_log, int n_eps, unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_log) {
        float u = hpgm_uniform(seed, (unsigned long long)i);
        logi[i] = logf(u) - logf(1.f - u);
    }
    if (i < n_eps) {
        unsigned long long s2 = seed ^ 0xA5A5A5A5DEADBEEFull;
        float u = hpgm_uniform(s2, (unsigned long long)i);
        eps[i] = -logf(-logf(u));
    }
}

// dst[b, t] = src[b, min(t + k, T - 1)]
extern "C" __global__ void hpgm_shift_rows(const float* src, float* dst, int B, int T, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * T * d) return;
    int f = i % d, n = i / d, t = n % T, b = n / T;
    dst[i] = src[((long)b * T + min(t + k, T - 1)) * d + f];
}

// Adjoint of hpgm_shift_rows: dsrc[b, r] += sum over t with min(t + k, T - 1) = r of ddst[b, t].
extern "C" __global__ void hpgm_shift_rows_bwd(const float* ddst, float* dsrc, int B, int T, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * T * d) return;
    int f = i % d, n = i / d, r = n % T, b = n / T;
    float s = 0.f;
    if (r < T - 1) {
        int t = r - k;
        if (t >= 0) s = ddst[((long)b * T + t) * d + f];
    } else {
        for (int t = max(0, T - 1 - k); t < T; t++) s += ddst[((long)b * T + t) * d + f];
    }
    dsrc[i] += s;
}

// out = a + shift(h, k): out[b, t] = a[b, t] + h[b, min(t + k, T - 1)] (k = 0: plain sum).
extern "C" __global__ void hpgm_add_shift(const float* a, const float* h, float* out, int B, int T, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * T * d) return;
    int f = i % d, n = i / d, t = n % T, b = n / T;
    out[i] = a[i] + h[((long)b * T + min(t + k, T - 1)) * d + f];
}

// dst += src (vectorized float4 path)
extern "C" __global__ void hpgm_add_inplace(float* dst, const float* src, int n) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n4 = n >> 2;
    if (idx < n4) {
        float4 a = reinterpret_cast<float4*>(dst)[idx];
        float4 b = reinterpret_cast<const float4*>(src)[idx];
        reinterpret_cast<float4*>(dst)[idx] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        return;
    }
    long tail = (n4 << 2) + (idx - n4);
    if (tail < n) dst[tail] += src[tail];
}

// One thread per sequence: sample the segment ends left to right under q (logistic noise; zero
// noise gives the deterministic threshold lq > 0), with forced ends at t = T - 1 and at n_max.
// y[n] = sigmoid((lq + noise) / tau) is the relaxed sample for the straight-through gradient.
extern "C" __global__ void hpgm_scan(const float* lq_raw, const float* logi, const float* bq, float* lq, int* cnt, int* valid,
                                     float* y, int* mend, int* start, int* kid, int* cstart, int* ccount, int B, int T,
                                     int n_max, float tau, int* lo, int lo_w, const int* fixed, float* lq_own, float mix) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int c = 0, j = -1, prev_end = 1, seg0 = 0;
    for (int t = 0; t < T; t++) {
        int i = b * T + t;
        start[i] = prev_end;
        if (prev_end) {
            j++;
            cstart[b * T + j] = t;
            seg0 = t;
        }
        kid[i] = j;
        if (lo_w >= 0) lo[i] = max(0, seg0 - lo_w);  // segment-masked decoder (lo_w = W)
        c++;
        cnt[i] = c;
        int forced = (t == T - 1) || (c >= n_max);
        valid[i] = !forced;
        // fixed != NULL: oracle segmentation, q is (nearly) a point mass on the given ends;
        // during a gradual release the logit is (1 - mix) * oracle + mix * own
        float own = lq_raw[i] + bq[c - 1];  // the posterior's own logit along this segmentation
        lq_own[i] = own;
        float l = fixed != nullptr ? (1.f - mix) * (fixed[i] ? 12.f : -12.f) + mix * own : own;
        lq[i] = l;
        int m;
        float yy;
        if (forced) {
            m = 1;
            yy = 1.f;
        } else {
            float v = l + logi[i];
            m = v > 0.f;
            yy = 1.f / (1.f + __expf(-v / tau));
        }
        y[i] = yy;
        mend[i] = m;
        prev_end = m;
        if (m) c = 0;
    }
    ccount[b] = j + 1;
}

// zhat = mu_q + sigma_q eps (one thread per element).
extern "C" __global__ void hpgm_zhat_fwd(const float* QZ, const float* bqz, const float* eps, float* zhat, int N, int dz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * dz) return;
    int n = i / dz, f = i % dz;
    const float* r = QZ + (long)n * 2 * dz;
    float mu = r[f] + bqz[f];
    float lq = hpgm_bound(r[dz + f] + bqz[dz + f]);
    zhat[i] = mu + __expf(lq) * eps[i];
}

// zbar[b, t] = zhat[b, cstart[b, kid[b, t]]];
// zprev[b, t] = (t == 0) ? 0 : zhat[b, cstart[b, kid[b, t - 1]]].
// N47: O(1) per element, 100% parallel across B * T * dz (bit-exact with serial recursion).
extern "C" __global__ void hpgm_zbar_fwd(const float* zhat, const int* kid, const int* cstart,
                                         float* zbar, float* zprev, int B, int T, int dz) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * T * dz;
    if (i >= total) return;
    int f = (int)(i % dz);
    long n = i / dz;
    int t = (int)(n % T);
    int b = (int)(n / T);
    int j = kid[n];
    int a = cstart[(long)b * T + j];
    zbar[i] = zhat[((long)b * T + a) * dz + f];
    if (t == 0) {
        zprev[i] = 0.f;
    } else {
        int jp = kid[n - 1];
        int ap = cstart[(long)b * T + jp];
        zprev[i] = zhat[((long)b * T + ap) * dz + f];
    }
}

// Reverse pass of the copy/update recursion zbar_t = s_t zhat_t + (1 - s_t) zbar_{t-1}, with the
// gradient of zbar_t from the decoder/hazard (dzb) and of zprev_{t+1} = zbar_t from the main input
// (dzprev). dzhat_t = s_t G_t (written); dys_t += <G_t, zhat_t - zbar_{t-1}> (straight-through
// start gradient, t >= 1).
// N47: 100% segment-parallel (one warp per segment (b, j), lanes over features dz <= 256):
// because carry resets to 0 at every segment start, segments [t0, t1) are independent (~250x faster).
extern "C" __global__ void hpgm_zbar_bwd(const float* dzb, const float* dzprev, const float* zhat, const float* zbar,
                                         const int* cstart, const int* ccount, float* dzhat, float* dys,
                                         int B, int T, int Tc, int dz) {
    int seg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (seg >= B * Tc) return;
    int b = seg / Tc;
    int j = seg % Tc;
    int K = ccount[b];
    if (j >= K) return;
    int t0 = cstart[(long)b * T + j];
    int t1 = (j + 1 < K) ? cstart[(long)b * T + j + 1] : T;
    float carry[8];
#pragma unroll
    for (int k = 0; k < 8; k++) carry[k] = 0.f;
    for (int t = t1 - 1; t >= t0; t--) {
        long n = (long)b * T + t;
        int s = (t == t0);
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int f = k * 32 + lane;
            if (f < dz) {
                float G = dzb[n * dz + f] + carry[k];
                if (t + 1 < T) G += dzprev[(n + 1) * dz + f];
                dzhat[n * dz + f] = s ? G : 0.f;
                if (t > 0) dot += G * (zhat[n * dz + f] - zbar[(n - 1) * dz + f]);
                carry[k] = s ? 0.f : G;
            }
        }
        dot = warp_sum(dot);
        if (lane == 0 && t > 0) dys[n] += dot;
    }
}

// Per position (one warp, lanes over features): KL(q(zhat_n) || p(. | u_{k_n})) and the sampled
// log-ratio lwz_n = log p(zhat_n) - log q(zhat_n) (constants cancel), for importance weights.
extern "C" __global__ void hpgm_kl_fwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz, const float* eps,
                                       const float* zhat, float* kl, float* lwz, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    const float* q = QZ + (long)n * 2 * dz;
    const float* p = PZ + (long)n * 2 * dz;
    float s = 0.f, lw = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float mq = q[f] + bqz[f], lq = hpgm_bound(q[dz + f] + bqz[dz + f]);
        float mp = p[f] + bpz[f], lp = hpgm_bound(p[dz + f] + bpz[dz + f]);
        float ip = __expf(-2.f * lp), diff = mq - mp;
        s += lp - lq + (__expf(2.f * lq) + diff * diff) * ip * 0.5f - 0.5f;
        float e = eps[(long)n * dz + f];
        float zp = zhat[(long)n * dz + f] - mp;
        lw += (-lp - 0.5f * zp * zp * ip) - (-lq - 0.5f * e * e);
    }
    s = warp_sum(s);
    lw = warp_sum(lw);
    if (lane == 0) {
        kl[n] = s;
        lwz[n] = lw;
    }
}

// Gradient of scale * sum_n start_n max(fb, KL_n) (scale = beta_z / N) with respect to the raw
// head outputs (written: KL part of dQZ, all of dPZ), and the straight-through start gradient
// dys_n = scale * max(fb, KL_n) (written). Free bits: KL_n < fb gets no gradient.
extern "C" __global__ void hpgm_kl_bwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz, const float* kl,
                                       const int* start, float scale, float fb, float* dQZ, float* dPZ, float* dys, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    float k = kl[n];
    float w = (fb > 0.f && k < fb) ? 0.f : scale * (float)start[n];
    const float* q = QZ + (long)n * 2 * dz;
    const float* p = PZ + (long)n * 2 * dz;
    float* gq = dQZ + (long)n * 2 * dz;
    float* gp = dPZ + (long)n * 2 * dz;
    for (int f = lane; f < dz; f += 32) {
        float mq = q[f] + bqz[f], lq = hpgm_bound(q[dz + f] + bqz[dz + f]);
        float mp = p[f] + bpz[f], lp = hpgm_bound(p[dz + f] + bpz[dz + f]);
        float e = __expf(-2.f * lp), diff = mq - mp;
        gq[f] = w * diff * e;
        gq[dz + f] = w * (-1.f + __expf(2.f * (lq - lp))) * (1.f - 0.0625f * lq * lq);
        gp[f] = -w * diff * e;
        gp[dz + f] = w * (1.f - (__expf(2.f * lq) + diff * diff) * e) * (1.f - 0.0625f * lp * lp);
    }
    if (lane == 0) dys[n] = scale * fmaxf(fb, k);
}

// Reparameterisation part: dQZ += d zhat / d raw * dzhat (one thread per element).
extern "C" __global__ void hpgm_zhat_bwd(const float* QZ, const float* bqz, const float* eps, const float* dzhat, float* dQZ, int N, int dz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * dz) return;
    int n = i / dz, f = i % dz;
    float lq = hpgm_bound(QZ[(long)n * 2 * dz + dz + f] + bqz[dz + f]);
    float g = dzhat[i];
    dQZ[(long)n * 2 * dz + f] += g;
    dQZ[(long)n * 2 * dz + dz + f] += g * __expf(lq) * eps[i] * (1.f - 0.0625f * lq * lq);
}

// Categorical HPGM: one warp per position n, dz <= 256.
// zhat[n, k] = onehot(argmax_k (QZ[n,k] + bqz[k] + gumbel[n,k])).
extern "C" __global__ void hpgm_zhat_cat_fwd(const float* QZ, const float* bqz, const float* gumbel, float* zhat, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    const float* q = QZ + (long)n * dz;
    const float* g = gumbel + (long)n * dz;
    float* z = zhat + (long)n * dz;
    float best = NEG_INF;
    int best_k = 0;
    for (int f = lane; f < dz; f += 32) {
        float v = q[f] + bqz[f] + g[f];
        if (v > best) { best = v; best_k = f; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ob = __shfl_down_sync(0xffffffffu, best, off);
        int ok = __shfl_down_sync(0xffffffffu, best_k, off);
        if (ob > best || (ob == best && ok < best_k)) { best = ob; best_k = ok; }
    }
    best_k = __shfl_sync(0xffffffffu, best_k, 0);
    for (int f = lane; f < dz; f += 32) z[f] = (f == best_k) ? 1.f : 0.f;
}

// Categorical KL(q || p) = sum_k q_k (log q_k - log p_k) and exact importance log-weight
// lwz = log p(k*) - log q(k*) where k* = argmax_k zhat[n, k]. One warp per position n.
extern "C" __global__ void hpgm_kl_cat_fwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz,
                                           const float* zhat, float* kl, float* lwz, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    const float* q = QZ + (long)n * dz;
    const float* p = PZ + (long)n * dz;
    const float* z = zhat + (long)n * dz;
    float mq = NEG_INF, mp = NEG_INF;
    float best_z = NEG_INF;
    int kstar = 0;
    for (int f = lane; f < dz; f += 32) {
        mq = fmaxf(mq, q[f] + bqz[f]);
        mp = fmaxf(mp, p[f] + bpz[f]);
        if (z[f] > best_z) { best_z = z[f]; kstar = f; }
    }
    mq = warp_max(mq);
    mp = warp_max(mp);
    for (int off = 16; off > 0; off >>= 1) {
        float oz = __shfl_down_sync(0xffffffffu, best_z, off);
        int ok = __shfl_down_sync(0xffffffffu, kstar, off);
        if (oz > best_z || (oz == best_z && ok < kstar)) { best_z = oz; kstar = ok; }
    }
    kstar = __shfl_sync(0xffffffffu, kstar, 0);
    float sq = 0.f, sp = 0.f;
    for (int f = lane; f < dz; f += 32) {
        sq += __expf(q[f] + bqz[f] - mq);
        sp += __expf(p[f] + bpz[f] - mp);
    }
    float lseq = mq + logf(warp_sum(sq));
    float lsep = mp + logf(warp_sum(sp));
    float s = 0.f;
    float lw = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float lq = q[f] + bqz[f] - lseq;
        float lp = p[f] + bpz[f] - lsep;
        s += __expf(lq) * (lq - lp);
        if (f == kstar) lw = lp - lq;
    }
    s = warp_sum(s);
    lw = warp_sum(lw);
    if (lane == 0) {
        kl[n] = (s < 0.f) ? 0.f : s;
        lwz[n] = lw;
    }
}

// Categorical KL backward:
// dPZ[n, k] = w * (p_k - q_k), dQZ[n, k] = w * q_k * (log q_k - log p_k - KL_n), dys[n] = scale * max(fb, KL_n).
extern "C" __global__ void hpgm_kl_cat_bwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz, const float* kl,
                                           const int* start, float scale, float fb, float* dQZ, float* dPZ, float* dys, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    float k_val = kl[n];
    float w = (fb > 0.f && k_val < fb) ? 0.f : scale * (float)start[n];
    const float* q = QZ + (long)n * dz;
    const float* p = PZ + (long)n * dz;
    float* gq = dQZ + (long)n * dz;
    float* gp = dPZ + (long)n * dz;
    if (w == 0.f) {
        for (int f = lane; f < dz; f += 32) { gq[f] = 0.f; gp[f] = 0.f; }
        if (lane == 0) dys[n] = scale * fmaxf(fb, k_val);
        return;
    }
    float mq = NEG_INF, mp = NEG_INF;
    for (int f = lane; f < dz; f += 32) {
        mq = fmaxf(mq, q[f] + bqz[f]);
        mp = fmaxf(mp, p[f] + bpz[f]);
    }
    mq = warp_max(mq);
    mp = warp_max(mp);
    float sq = 0.f, sp = 0.f;
    for (int f = lane; f < dz; f += 32) {
        sq += __expf(q[f] + bqz[f] - mq);
        sp += __expf(p[f] + bpz[f] - mp);
    }
    float lseq = mq + logf(warp_sum(sq));
    float lsep = mp + logf(warp_sum(sp));
    float kl_exact = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float lq = q[f] + bqz[f] - lseq;
        float lp = p[f] + bpz[f] - lsep;
        kl_exact += __expf(lq) * (lq - lp);
    }
    kl_exact = warp_sum(kl_exact);
    for (int f = lane; f < dz; f += 32) {
        float lq = q[f] + bqz[f] - lseq;
        float lp = p[f] + bpz[f] - lsep;
        float qk = __expf(lq);
        float pk = __expf(lp);
        gq[f] = w * qk * ((lq - lp) - kl_exact);
        gp[f] = w * (pk - qk);
    }
    if (lane == 0) dys[n] = scale * fmaxf(fb, k_val);
}

// Straight-through Gumbel-Softmax backward: y = softmax((QZ + bqz + gumbel) / tau),
// dQZ[n, k] += (y_k / tau) * (dzhat[n, k] - sum_j y_j dzhat[n, j]). One warp per position n.
extern "C" __global__ void hpgm_zhat_cat_bwd(const float* QZ, const float* bqz, const float* gumbel, const float* dzhat,
                                             float inv_tau, float* dQZ, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    const float* q = QZ + (long)n * dz;
    const float* g = gumbel + (long)n * dz;
    const float* dzh = dzhat + (long)n * dz;
    float* gq = dQZ + (long)n * dz;
    float mv = NEG_INF;
    for (int f = lane; f < dz; f += 32) mv = fmaxf(mv, (q[f] + bqz[f] + g[f]) * inv_tau);
    mv = warp_max(mv);
    float sv = 0.f;
    for (int f = lane; f < dz; f += 32) sv += __expf((q[f] + bqz[f] + g[f]) * inv_tau - mv);
    float lse = mv + logf(warp_sum(sv));
    float dot = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float yk = __expf((q[f] + bqz[f] + g[f]) * inv_tau - lse);
        dot += yk * dzh[f];
    }
    dot = warp_sum(dot);
    for (int f = lane; f < dz; f += 32) {
        float yk = __expf((q[f] + bqz[f] + g[f]) * inv_tau - lse);
        gq[f] += yk * inv_tau * (dzh[f] - dot);
    }
}

// N44b Categorical batch-marginal codebook load-balancing:
// Pass 1: accumulate sum_{n: start[n]!=0} softmax(QZ[n] + bqz) into marg[0..dz] (caller zeros marg first).
extern "C" __global__ void hpgm_zcat_marg(const float* QZ, const float* bqz, const int* start, float* marg, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N || !start[n]) return;
    const float* q = QZ + (long)n * dz;
    float mq = NEG_INF;
    for (int f = lane; f < dz; f += 32) mq = fmaxf(mq, q[f] + bqz[f]);
    mq = warp_max(mq);
    float sq = 0.f;
    for (int f = lane; f < dz; f += 32) sq += __expf(q[f] + bqz[f] - mq);
    float lseq = mq + logf(warp_sum(sq));
    for (int f = lane; f < dz; f += 32) atomicAdd(&marg[f], __expf(q[f] + bqz[f] - lseq));
}

// Pass 2: exact gradient of (z_cat_bal * segments / N) * sum_k (q_bar_k + eps) log(K * (q_bar_k + eps)) w.r.t. QZ+bqz:
// dQZ[n, k] += scale * q_{n,k} * (log(q_bar_k + eps) - sum_j q_{n,j} log(q_bar_j + eps)) for start[n] != 0.
extern "C" __global__ void hpgm_zcat_bal_bwd(const float* QZ, const float* bqz, const int* start, const float* marg,
                                             float inv_segs, float scale, float* dQZ, int N, int dz) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N || !start[n]) return;
    const float* q = QZ + (long)n * dz;
    float* gq = dQZ + (long)n * dz;
    float mq = NEG_INF;
    for (int f = lane; f < dz; f += 32) mq = fmaxf(mq, q[f] + bqz[f]);
    mq = warp_max(mq);
    float sq = 0.f;
    for (int f = lane; f < dz; f += 32) sq += __expf(q[f] + bqz[f] - mq);
    float lseq = mq + logf(warp_sum(sq));
    float dot = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float qk = __expf(q[f] + bqz[f] - lseq);
        float lg = logf(marg[f] * inv_segs + 1e-7f);
        dot += qk * lg;
    }
    dot = warp_sum(dot);
    for (int f = lane; f < dz; f += 32) {
        float qk = __expf(q[f] + bqz[f] - lseq);
        float lg = logf(marg[f] * inv_segs + 1e-7f);
        gq[f] += scale * qk * (lg - dot);
    }
}

// Boundary terms per position: lp = lp_raw + bp[cnt - 1]; on free (valid) positions:
// - sampled_kl == 0 (default): analytic Bernoulli KL(q || p), dlp = scale (p - q),
//   dlq = (scale (lq - lp) + rate) q (1 - q).
// - sampled_kl != 0 (pool_z, v0.2 Section 3.2): exact unbiased sampled log-ratio -lwb =
//   log q(m) - log p(m | z), dlp = scale (p - m), dlq = (scale * lq + rate) q (1 - q)
//   (the -log p(m | z) part enters dlq through the score-function reward).
extern "C" __global__ void hpgm_boundary(const float* lq, const float* lp_raw, const float* bp, const int* cnt, const int* valid,
                                         const int* mend, float scale, float rate, int sampled_kl, float* lp, float* klb, float* lwb,
                                         float* dlp, float* dlq, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float l = lp_raw[n] + bp[cnt[n] - 1];
    lp[n] = l;
    if (!valid[n]) {
        klb[n] = 0.f;
        lwb[n] = 0.f;
        dlp[n] = 0.f;
        dlq[n] = 0.f;
        return;
    }
    float a = lq[n];
    float q = 1.f / (1.f + __expf(-a)), p = 1.f / (1.f + __expf(-l));
    float lw = mend[n] ? hpgm_logsig(l) - hpgm_logsig(a) : hpgm_logsig(-l) - hpgm_logsig(-a);
    lwb[n] = lw;
    if (sampled_kl) {
        klb[n] = -lw;
        dlp[n] = scale * (p - (float)mend[n]);
        dlq[n] = (scale * a + rate) * q * (1.f - q);
    } else {
        klb[n] = q * (a - l) + hpgm_logsig(-a) - hpgm_logsig(-l);
        dlp[n] = scale * (p - q);
        dlq[n] = (scale * (a - l) + rate) * q * (1.f - q);
    }
}

// Straight-through: start[t+1] = mend[t], so dlq[t] += dys[t+1] y_t (1 - y_t) / tau on free t.
extern "C" __global__ void hpgm_st_bwd(const float* dys, const float* y, const int* valid, float inv_tau, float* dlq, int B, int T) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= B * T) return;
    int t = n % T;
    if (t == T - 1 || !valid[n]) return;
    float yy = y[n];
    dlq[n] += dys[n + 1] * yy * (1.f - yy) * inv_tau;
}

// dbias[c - 1] += sum of dl over free positions with cnt == c. Grid (n_max), block 256.
extern "C" __global__ void hpgm_count_bias_grad(const float* dl, const int* cnt, const int* valid, float* dbias, int N) {
    __shared__ float sh[32];
    int c = blockIdx.x + 1;
    float s = 0.f;
    for (int n = threadIdx.x; n < N; n += blockDim.x)
        if (cnt[n] == c && valid[n]) s += dl[n];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        s = warp_sum(s);
        if (threadIdx.x == 0) dbias[c - 1] += s;
    }
}

// dst[b*T + t] = src[b, kid[b*T + t]]; src is [B, Tc, d].
extern "C" __global__ void hpgm_seg_bcast(const float* src, const int* kid, float* dst, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * T * d) return;
    int f = i % d, n = i / d, b = n / T;
    dst[i] = src[((long)b * Tc + kid[n]) * d + f];
}

// dst[b, j] = sum of src over the bytes of segment j (0 for j >= ccount[b]); dst is [B, Tc, d].
extern "C" __global__ void hpgm_seg_sum(const float* src, const int* cstart, const int* ccount, float* dst, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * Tc * d) return;
    int f = i % d, row = i / d, j = row % Tc, b = row / Tc;
    float s = 0.f;
    int K = ccount[b];
    if (j < K) {
        int t0 = cstart[b * T + j], t1 = j + 1 < K ? cstart[b * T + j + 1] : T;
        for (int t = t0; t < t1; t++) s += src[((long)b * T + t) * d + f];
    }
    dst[i] = s;
}

// Per-position code length (nats) of the bound with beta = 1: ce + klb + start * kl.
extern "C" __global__ void hpgm_code_len(const float* ce, const float* klb, const float* kl, const int* start, float* out, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) out[n] = ce[n] + klb[n] + (start[n] ? kl[n] : 0.f);
}

// dst[i] += alpha * src[i] (gradient accumulation).
extern "C" __global__ void axpy(float* dst, const float* src, float alpha, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += alpha * src[i];
}

// Per-position weighted training objective (nats), matching hpgm_boundary / hpgm_kl_bwd:
// ce + beta_m * klb + valid * rate_mu * sigmoid(lq) + start * beta_z * max(free_bits, kl).
// Used as the reward-to-go of the score-function boundary gradient so SF optimizes the exact
// active training objective during warm-ups, free-bits, beta_m != 1, and rate constraints.
extern "C" __global__ void hpgm_train_cost(const float* ce, const float* klb, const float* kl, const float* lq, const int* start,
                                           const int* valid, float beta_m, float beta_z, float free_bits, float rate_mu,
                                           float* out, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float c = ce[n] + beta_m * klb[n];
    if (valid[n] && rate_mu != 0.f) c += rate_mu / (1.f + __expf(-lq[n]));
    if (start[n]) c += beta_z * fmaxf(free_bits, kl[n]);
    out[n] = c;
}

// dst[n] += table[cnt[n] - 1] (position-in-segment embedding).
extern "C" __global__ void hpgm_pos_add(float* dst, const float* table, const int* cnt, int N, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * d) return;
    int n = i / d, f = i % d;
    dst[i] += table[(long)(cnt[n] - 1) * d + f];
}

// dtable[c - 1] += sum of dsrc over positions with cnt == c.
// N47: split along N via gridDim.z for full SM occupancy + atomicAdd.
extern "C" __global__ void hpgm_pos_bwd(const float* dsrc, const int* cnt, float* dtable, int N, int d) {
    int c = blockIdx.x + 1;
    int f = blockIdx.y * blockDim.x + threadIdx.x;
    if (f >= d) return;
    int splits = gridDim.z;
    int sid = blockIdx.z;
    int chunk = (N + splits - 1) / splits;
    int n0 = sid * chunk;
    int n1 = min(N, n0 + chunk);
    float acc = 0.f;
    for (int n = n0; n < n1; n++)
        if (cnt[n] == c) acc += dsrc[(long)n * d + f];
    if (acc != 0.f) atomicAdd(&dtable[(long)(c - 1) * d + f], acc);
}

// Oracle phase with imitation: dlq = scale (sigmoid(own) - fixed) on free positions (the gradient
// of scale * BCE(q_own, fixed)), so the posterior learns to place the oracle's ends.
extern "C" __global__ void hpgm_imitate(const float* lq_own, const int* fixed, const int* valid, float scale, float* dlq, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    dlq[n] = valid[n] ? scale * (1.f / (1.f + __expf(-lq_own[n])) - (float)fixed[n]) : 0.f;
}

// Segment-pooled main input (v0.2 Section 2.5):
// dst[b, 0] += h[b, 0]; for j >= 1, dst[b, j] += mean_{t = a_{j-1}+1 .. a_j} h[b, t].
// Strictly causal: all t <= a_j, so h[b, t] sees only bytes < a_j.
extern "C" __global__ void hpgm_pool_main_fwd(const float* h, const int* cstart, const int* ccount, float* dst, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * Tc * d) return;
    int f = i % d, row = i / d, j = row % Tc, b = row / Tc;
    int K = ccount[b];
    if (j >= K) return;
    if (j == 0) {
        dst[i] += h[(long)(b * T) * d + f];
    } else {
        int a0 = cstart[b * T + j - 1];
        int a1 = cstart[b * T + j];
        float s = 0.f;
        for (int t = a0 + 1; t <= a1; t++) s += h[((long)b * T + t) * d + f];
        dst[i] += s / (float)(a1 - a0);
    }
}

extern "C" __global__ void hpgm_pool_main_bwd(const float* dmain, const int* cstart, const int* ccount, float* dh, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * Tc * d) return;
    int f = i % d, row = i / d, j = row % Tc, b = row / Tc;
    int K = ccount[b];
    if (j >= K) return;
    float g = dmain[i];
    if (j == 0) {
        dh[(long)(b * T) * d + f] += g;
    } else {
        int a0 = cstart[b * T + j - 1];
        int a1 = cstart[b * T + j];
        float gs = g / (float)(a1 - a0);
        // Segments are disjoint on (a_{j-1}+1 .. a_j), so each t in 1..T-1 is written by at most one j.
        for (int t = a0 + 1; t <= a1; t++) dh[((long)b * T + t) * d + f] += gs;
    }
}

// Segment-pooled latent posterior (v0.2 Eq. 7):
// At segment start a_j, xz[b, a_j] = mean_{u = a_j .. e_j} xin[b, min(u + 1, T - 1)].
// Caller zeroes xz beforehand; non-start positions are unused.
extern "C" __global__ void hpgm_pool_z_fwd(const float* xin, const int* cstart, const int* ccount, float* xz, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * Tc * d) return;
    int f = i % d, row = i / d, j = row % Tc, b = row / Tc;
    int K = ccount[b];
    if (j >= K) return;
    int a0 = cstart[b * T + j];
    int e0 = (j + 1 < K ? cstart[b * T + j + 1] : T) - 1;
    float s = 0.f;
    for (int u = a0; u <= e0; u++) {
        int src_t = u + 1 < T ? u + 1 : T - 1;
        s += xin[((long)b * T + src_t) * d + f];
    }
    xz[((long)b * T + a0) * d + f] = s / (float)(e0 - a0 + 1);
}

extern "C" __global__ void hpgm_pool_z_bwd(const float* dxz, const int* cstart, const int* ccount, float* dxin, int B, int T, int Tc, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * Tc * d) return;
    int f = i % d, row = i / d, j = row % Tc, b = row / Tc;
    int K = ccount[b];
    if (j >= K) return;
    int a0 = cstart[b * T + j];
    int e0 = (j + 1 < K ? cstart[b * T + j + 1] : T) - 1;
    float gs = dxz[((long)b * T + a0) * d + f] / (float)(e0 - a0 + 1);
    for (int u = a0; u <= e0; u++) {
        int src_t = u + 1 < T ? u + 1 : T - 1;
        atomicAdd(&dxin[((long)b * T + src_t) * d + f], gs);
    }
}

// ---------------------------------------------------------------- score-function boundary gradient
// Decision m_t (free t) changes the cost of downstream bytes. Reward-to-go over horizon H:
// - pool_z == 0: R_t = sum_{u = t+1}^{min(t+H, T-1)} cost[u].
// - pool_z != 0: z_j depends on the segment end e_j >= t, so m_t also affects bytes u in [a_j, t]
//   of the current segment j; R_t sums from u = a_j to min(t+H, T-1), omitting rate_mu * q_u for
//   u <= t (independent of m_t or analytic) and omitting beta_m * log q(m_t) at u = t (analytic).
extern "C" __global__ void hpgm_sf_reward(const float* cost, const float* lq, const int* mend, const int* valid,
                                          const int* cstart, const int* kid, float beta_m, float rate_mu, int pool_z,
                                          float* R, int B, int T, int H) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= B * T) return;
    int b = n / T, t = n % T;
    float s = 0.f;
    if (valid[n]) {
        int hi = min(t + H, T - 1);
        if (pool_z) {
            int a0 = cstart[b * T + kid[n]];
            for (int u = a0; u <= t; u++) {
                int un = b * T + u;
                float cu = cost[un];
                if (valid[un] && rate_mu != 0.f) cu -= rate_mu / (1.f + __expf(-lq[un]));
                if (u == t && beta_m != 0.f) {
                    float a = lq[un];
                    float logq = mend[un] ? hpgm_logsig(a) : hpgm_logsig(-a);
                    cu -= beta_m * logq;
                }
                s += cu;
            }
        }
        for (int u = t + 1; u <= hi; u++) s += cost[b * T + u];
    }
    R[n] = s;
}

// Kernel 2: per segment length c (block c - 1), the mean of R over free positions with cnt == c,
// written to base[c - 1]. Grid (n_max), block 256.
extern "C" __global__ void hpgm_sf_baseline(const float* R, const int* cnt, const int* valid, float* base, int N) {
    __shared__ float sh[2][32];
    int c = blockIdx.x + 1;
    float s = 0.f, k = 0.f;
    for (int n = threadIdx.x; n < N; n += blockDim.x)
        if (cnt[n] == c && valid[n]) {
            s += R[n];
            k += 1.f;
        }
    s = warp_sum(s);
    k = warp_sum(k);
    if ((threadIdx.x & 31) == 0) {
        sh[0][threadIdx.x >> 5] = s;
        sh[1][threadIdx.x >> 5] = k;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? sh[0][threadIdx.x] : 0.f;
        k = threadIdx.x < (blockDim.x >> 5) ? sh[1][threadIdx.x] : 0.f;
        s = warp_sum(s);
        k = warp_sum(k);
        if (threadIdx.x == 0) base[c - 1] = k > 0.f ? s / k : 0.f;
    }
}

// Kernel 3: dlq += scale (m - q) (R - base[c]) on free positions (scale = 1 / N).
extern "C" __global__ void hpgm_sf_apply(const float* R, const float* base, const float* lq, const int* mend, const int* cnt,
                                         const int* valid, float scale, float* dlq, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N || !valid[n]) return;
    float q = 1.f / (1.f + __expf(-lq[n]));
    dlq[n] += scale * ((float)mend[n] - q) * (R[n] - base[cnt[n] - 1]);
}

// ---------------------------------------------------------------- predictive entropy (M4 warm start)
// H[n] = entropy (nats) of softmax(logits row n); one warp per row.
extern "C" __global__ void row_entropy(const float* logits, float* H, int N, int V) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const float* row = logits + (long)warp * V;
    float m = NEG_INF;
    for (int i = lane; i < V; i += 32) m = fmaxf(m, row[i]);
    m = warp_max(m);
    float s = 0.f, sx = 0.f;
    for (int i = lane; i < V; i += 32) {
        float e = __expf(row[i] - m);
        s += e;
        sx += e * (row[i] - m);
    }
    s = warp_sum(s);
    sx = warp_sum(sx);
    if (lane == 0) H[warp] = logf(s) - sx / s;
}

// Gradual release (oracle logit mixed with the posterior's own, weight mix = alpha): dlq holds
// d(loss)/d(l); the own logit gets alpha * dlq plus (1 - alpha) * the imitation gradient.
extern "C" __global__ void hpgm_mix_grad(const float* lq_own, const int* fixed, const int* valid, float alpha, float scale,
                                         float* dlq, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float g = alpha * dlq[n];
    if (valid[n]) g += (1.f - alpha) * scale * (1.f / (1.f + __expf(-lq_own[n])) - (float)fixed[n]);
    dlq[n] = g;
}

// ================================================================ N47 Fast HPGM Kernels
// Parallel chunked semi-Markov boundary scan (n_max <= 32, BLK = 256):
// Phase 1: 1 warp per (b, blk), lane c0 in [0..n_max) simulates the BLK bytes starting from run-length c0.
extern "C" __global__ void hpgm_scan_blocks(const float* lq_raw, const float* logi, const float* bq,
                                            const int* fixed, float mix, int* end_c, int* end_segs,
                                            int B, int T, int n_max, int n_blks) {
    int bid = blockIdx.x;
    if (bid >= B * n_blks) return;
    int b = bid / n_blks;
    int blk = bid % n_blks;
    int c0 = threadIdx.x;
    __shared__ float sbq[32];
    if (c0 < n_max) sbq[c0] = bq[c0];
    __syncthreads();
    if (c0 >= n_max) return;
    int t0 = blk * 256;
    int t1 = min(T, t0 + 256);
    int c = c0;
    int segs = 0;
    for (int t = t0; t < t1; t++) {
        int i = b * T + t;
        int forced = (t == T - 1) || (c + 1 >= n_max);
        int m;
        if (forced) {
            m = 1;
        } else {
            float own = lq_raw[i] + sbq[c];
            float l = fixed != nullptr ? (1.f - mix) * (fixed[i] ? 12.f : -12.f) + mix * own : own;
            m = (l + logi[i]) > 0.f;
        }
        if (m) {
            segs++;
            c = 0;
        } else {
            c++;
        }
    }
    int out_idx = bid * 32 + c0;
    end_c[out_idx] = c;
    end_segs[out_idx] = segs;
}

// Phase 2: 1 thread per sequence b composes block transition tables (n_blks iterations instead of T).
extern "C" __global__ void hpgm_scan_prefix(const int* end_c, const int* end_segs, int* init_c, int* init_seg,
                                            int* ccount, int B, int n_blks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int c = 0;
    int seg = 0;
    for (int blk = 0; blk < n_blks; blk++) {
        int pos = b * n_blks + blk;
        init_c[pos] = c;
        init_seg[pos] = seg;
        int base = pos * 32 + c;
        seg += end_segs[base];
        c = end_c[base];
    }
    ccount[b] = seg;
}

// Phase 3: 1 thread per (b, blk) emits exact segmentation arrays in parallel across all chunks.
extern "C" __global__ void hpgm_scan_emit(const float* lq_raw, const float* logi, const float* bq,
                                          const int* init_c, const int* init_seg, float* lq, int* cnt, int* valid,
                                          float* y, int* mend, int* start, int* kid, int* cstart, int B, int T,
                                          int n_max, int n_blks, float tau, int* lo, int lo_w, const int* fixed,
                                          float* lq_own, float mix, int compute_y) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= B * n_blks) return;
    int b = bid / n_blks;
    int blk = bid % n_blks;
    int t0 = blk * 256;
    int t1 = min(T, t0 + 256);
    int c = init_c[bid];
    int prev_end = (c == 0) ? 1 : 0;
    int j = init_seg[bid] - prev_end;
    int seg0 = t0 - c;
    for (int t = t0; t < t1; t++) {
        int i = b * T + t;
        start[i] = prev_end;
        if (prev_end) {
            j++;
            cstart[(long)b * T + j] = t;
            seg0 = t;
        }
        kid[i] = j;
        if (lo_w >= 0) lo[i] = max(0, seg0 - lo_w);
        c++;
        cnt[i] = c;
        int forced = (t == T - 1) || (c >= n_max);
        valid[i] = !forced;
        float own = lq_raw[i] + bq[c - 1];
        lq_own[i] = own;
        float l = fixed != nullptr ? (1.f - mix) * (fixed[i] ? 12.f : -12.f) + mix * own : own;
        lq[i] = l;
        int m;
        float yy;
        if (forced) {
            m = 1;
            yy = 1.f;
        } else {
            float v = l + logi[i];
            m = v > 0.f;
            yy = compute_y ? (1.f / (1.f + __expf(-v / tau))) : (m ? 1.f : 0.f);
        }
        y[i] = yy;
        mend[i] = m;
        prev_end = m;
        if (m) c = 0;
    }
}

// Segment-packed shift gather: dst[b, j, f] = (j < ccount[b]) ? src[b, min(cstart[b, j] + k, T - 1), f] : 0.
extern "C" __global__ void hpgm_gather_shift_fwd(const float* src, const int* cstart, const int* ccount,
                                                 float* dst, int B, int T, int Tc, int d, int k) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) {
        dst[i] = 0.f;
        return;
    }
    int r = min(cstart[(long)b * T + j] + k, T - 1);
    dst[i] = src[((long)b * T + r) * d + f];
}

extern "C" __global__ void hpgm_gather_shift_bwd(const float* ddst, const int* cstart, const int* ccount,
                                                 float* dsrc, int B, int T, int Tc, int d, int k) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) return;
    int r = min(cstart[(long)b * T + j] + k, T - 1);
    atomicAdd(&dsrc[((long)b * T + r) * d + f], ddst[i]);
}

// Segment-packed pool_z: writes directly into [B, Tc, d] instead of [B, T, d].
extern "C" __global__ void hpgm_pool_z_seg_fwd(const float* xin, const int* cstart, const int* ccount,
                                               float* xz_seg, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    int K = ccount[b];
    if (j >= K) {
        xz_seg[i] = 0.f;
        return;
    }
    int a0 = cstart[(long)b * T + j];
    int e0 = (j + 1 < K ? cstart[(long)b * T + j + 1] : T) - 1;
    float s = 0.f;
    for (int u = a0; u <= e0; u++) {
        int src_t = u + 1 < T ? u + 1 : T - 1;
        s += xin[((long)b * T + src_t) * d + f];
    }
    xz_seg[i] = s / (float)(e0 - a0 + 1);
}

extern "C" __global__ void hpgm_pool_z_seg_bwd(const float* dxz_seg, const int* cstart, const int* ccount,
                                               float* dxin, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    int K = ccount[b];
    if (j >= K) return;
    int a0 = cstart[(long)b * T + j];
    int e0 = (j + 1 < K ? cstart[(long)b * T + j + 1] : T) - 1;
    float gs = dxz_seg[i] / (float)(e0 - a0 + 1);
    for (int u = a0; u <= e0; u++) {
        int src_t = u + 1 < T ? u + 1 : T - 1;
        atomicAdd(&dxin[((long)b * T + src_t) * d + f], gs);
    }
}

// Segment-packed Gaussian zhat using eps at exact segment-start index cstart[b, j] (bit-exact RNG).
extern "C" __global__ void hpgm_zhat_seg_fwd(const float* QZ, const float* bqz, const float* eps,
                                             const int* cstart, const int* ccount, float* z_seg,
                                             int B, int T, int Tc, int dz) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * dz) return;
    int f = (int)(i % dz);
    long row = i / dz;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) {
        z_seg[i] = 0.f;
        return;
    }
    int a = cstart[(long)b * T + j];
    const float* r = QZ + row * 2 * dz;
    float mu = r[f] + bqz[f];
    float lq = hpgm_bound(r[dz + f] + bqz[dz + f]);
    z_seg[i] = mu + __expf(lq) * eps[((long)b * T + a) * dz + f];
}

extern "C" __global__ void hpgm_zhat_seg_bwd(const float* QZ, const float* bqz, const float* eps,
                                             const int* cstart, const int* ccount, const float* dz_seg,
                                             float* dQZ, int B, int T, int Tc, int dz) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * dz) return;
    int f = (int)(i % dz);
    long row = i / dz;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j >= ccount[b]) return;
    int a = cstart[(long)b * T + j];
    float lq = hpgm_bound(QZ[row * 2 * dz + dz + f] + bqz[dz + f]);
    float g = dz_seg[i];
    dQZ[row * 2 * dz + f] += g;
    dQZ[row * 2 * dz + dz + f] += g * __expf(lq) * eps[((long)b * T + a) * dz + f] * (1.f - 0.0625f * lq * lq);
}

// Segment-packed Categorical zhat using gumbel at exact segment-start index cstart[b, j] (one warp per segment).
extern "C" __global__ void hpgm_zhat_cat_seg_fwd(const float* QZ, const float* bqz, const float* gumbel,
                                                 const int* cstart, const int* ccount, float* z_seg,
                                                 int B, int T, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    float* z = z_seg + (long)row * dz;
    if (j >= ccount[b]) {
        for (int f = lane; f < dz; f += 32) z[f] = 0.f;
        return;
    }
    int a = cstart[(long)b * T + j];
    const float* q = QZ + (long)row * dz;
    const float* g = gumbel + ((long)b * T + a) * dz;
    float best = NEG_INF;
    int best_k = 0;
    for (int f = lane; f < dz; f += 32) {
        float v = q[f] + bqz[f] + g[f];
        if (v > best) { best = v; best_k = f; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ob = __shfl_down_sync(0xffffffffu, best, off);
        int ok = __shfl_down_sync(0xffffffffu, best_k, off);
        if (ob > best || (ob == best && ok < best_k)) { best = ob; best_k = ok; }
    }
    best_k = __shfl_sync(0xffffffffu, best_k, 0);
    for (int f = lane; f < dz; f += 32) z[f] = (f == best_k) ? 1.f : 0.f;
}

extern "C" __global__ void hpgm_zhat_cat_seg_bwd(const float* QZ, const float* bqz, const float* gumbel,
                                                 const int* cstart, const int* ccount, const float* dz_seg,
                                                 float inv_tau, float* dQZ, int B, int T, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    if (j >= ccount[b]) return;
    int a = cstart[(long)b * T + j];
    const float* q = QZ + (long)row * dz;
    const float* g = gumbel + ((long)b * T + a) * dz;
    const float* dzh = dz_seg + (long)row * dz;
    float* gq = dQZ + (long)row * dz;
    float mv = NEG_INF;
    for (int f = lane; f < dz; f += 32) mv = fmaxf(mv, (q[f] + bqz[f] + g[f]) * inv_tau);
    mv = warp_max(mv);
    float sv = 0.f;
    for (int f = lane; f < dz; f += 32) sv += __expf((q[f] + bqz[f] + g[f]) * inv_tau - mv);
    float lse = mv + logf(warp_sum(sv));
    float dot = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float yk = __expf((q[f] + bqz[f] + g[f]) * inv_tau - lse);
        dot += yk * dzh[f];
    }
    dot = warp_sum(dot);
    for (int f = lane; f < dz; f += 32) {
        float yk = __expf((q[f] + bqz[f] + g[f]) * inv_tau - lse);
        gq[f] += yk * inv_tau * (dzh[f] - dot);
    }
}

// Segment-packed zprev_seg[b, j] = (j == 0 || j >= K) ? 0 : z_seg[b, j - 1].
extern "C" __global__ void hpgm_zprev_seg_fwd(const float* z_seg, const int* ccount, float* zprev_seg,
                                              int B, int Tc, int dz) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * dz) return;
    int f = (int)(i % dz);
    long row = i / dz;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    zprev_seg[i] = (j > 0 && j < ccount[b]) ? z_seg[(row - 1) * dz + f] : 0.f;
}

extern "C" __global__ void hpgm_zprev_seg_bwd(const float* dzprev_seg, const int* ccount, float* dz_seg,
                                              int B, int Tc, int dz) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * dz) return;
    int f = (int)(i % dz);
    long row = i / dz;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j + 1 < ccount[b]) dz_seg[i] += dzprev_seg[(row + 1) * dz + f];
}

// Add gathered encoder rows directly into dst[b, j] += src[b, cstart[b, j]].
extern "C" __global__ void hpgm_gather_add_rows(const float* src, const int* cstart, const int* ccount,
                                                float* dst, int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * d) return;
    int f = (int)(i % d);
    long row = i / d;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j < ccount[b]) dst[i] += src[((long)b * T + cstart[(long)b * T + j]) * d + f];
}

// Scatter segment rows [B, Tc, cols] into full-sequence buffer [B, T, cols] at cstart[b, j] (eval compatibility).
extern "C" __global__ void hpgm_scatter_seg_rows(const float* src_seg, const int* cstart, const int* ccount,
                                                 float* dst_full, int B, int T, int Tc, int cols) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * Tc * cols) return;
    int f = (int)(i % cols);
    long row = i / cols;
    int j = (int)(row % Tc), b = (int)(row / Tc);
    if (j < ccount[b]) dst_full[((long)b * T + cstart[(long)b * T + j]) * cols + f] = src_seg[i];
}

// Segment-packed Gaussian KL forward (one warp per segment), scattering kl & lwz to full [B, T] at cstart[b, j].
extern "C" __global__ void hpgm_kl_seg_fwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz,
                                           const float* eps, const float* z_seg, const int* cstart, const int* ccount,
                                           float* kl_seg, float* kl_full, float* lwz_full, int B, int T, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    if (j >= ccount[b]) {
        if (lane == 0) kl_seg[row] = 0.f;
        return;
    }
    int a = cstart[(long)b * T + j];
    const float* q = QZ + (long)row * 2 * dz;
    const float* p = PZ + (long)row * 2 * dz;
    float s = 0.f, lw = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float mq = q[f] + bqz[f], lq = hpgm_bound(q[dz + f] + bqz[dz + f]);
        float mp = p[f] + bpz[f], lp = hpgm_bound(p[dz + f] + bpz[dz + f]);
        float ip = __expf(-2.f * lp), diff = mq - mp;
        s += lp - lq + (__expf(2.f * lq) + diff * diff) * ip * 0.5f - 0.5f;
        float e = eps[((long)b * T + a) * dz + f];
        float zp = z_seg[(long)row * dz + f] - mp;
        lw += (-lp - 0.5f * zp * zp * ip) - (-lq - 0.5f * e * e);
    }
    s = warp_sum(s);
    lw = warp_sum(lw);
    if (lane == 0) {
        kl_seg[row] = s;
        kl_full[(long)b * T + a] = s;
        lwz_full[(long)b * T + a] = lw;
    }
}

extern "C" __global__ void hpgm_kl_seg_bwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz,
                                           const float* kl_seg, const int* ccount, float scale, float fb,
                                           float* dQZ, float* dPZ, int B, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    float* gq = dQZ + (long)row * 2 * dz;
    float* gp = dPZ + (long)row * 2 * dz;
    float k = kl_seg[row];
    float w = (j >= ccount[b] || (fb > 0.f && k < fb)) ? 0.f : scale;
    if (w == 0.f) {
        for (int f = lane; f < dz; f += 32) {
            gq[f] = 0.f; gq[dz + f] = 0.f;
            gp[f] = 0.f; gp[dz + f] = 0.f;
        }
        return;
    }
    const float* q = QZ + (long)row * 2 * dz;
    const float* p = PZ + (long)row * 2 * dz;
    for (int f = lane; f < dz; f += 32) {
        float mq = q[f] + bqz[f], lq = hpgm_bound(q[dz + f] + bqz[dz + f]);
        float mp = p[f] + bpz[f], lp = hpgm_bound(p[dz + f] + bpz[dz + f]);
        float e = __expf(-2.f * lp), diff = mq - mp;
        gq[f] = w * diff * e;
        gq[dz + f] = w * (-1.f + __expf(2.f * (lq - lp))) * (1.f - 0.0625f * lq * lq);
        gp[f] = -w * diff * e;
        gp[dz + f] = w * (1.f - (__expf(2.f * lq) + diff * diff) * e) * (1.f - 0.0625f * lp * lp);
    }
}

// Segment-packed Categorical KL forward (one warp per segment).
extern "C" __global__ void hpgm_kl_cat_seg_fwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz,
                                               const float* z_seg, const int* cstart, const int* ccount,
                                               float* kl_seg, float* kl_full, float* lwz_full, int B, int T, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    if (j >= ccount[b]) {
        if (lane == 0) kl_seg[row] = 0.f;
        return;
    }
    int a = cstart[(long)b * T + j];
    const float* q = QZ + (long)row * dz;
    const float* p = PZ + (long)row * dz;
    const float* z = z_seg + (long)row * dz;
    float mq = NEG_INF, mp = NEG_INF, best_z = NEG_INF;
    int kstar = 0;
    for (int f = lane; f < dz; f += 32) {
        mq = fmaxf(mq, q[f] + bqz[f]);
        mp = fmaxf(mp, p[f] + bpz[f]);
        if (z[f] > best_z) { best_z = z[f]; kstar = f; }
    }
    mq = warp_max(mq);
    mp = warp_max(mp);
    for (int off = 16; off > 0; off >>= 1) {
        float oz = __shfl_down_sync(0xffffffffu, best_z, off);
        int ok = __shfl_down_sync(0xffffffffu, kstar, off);
        if (oz > best_z || (oz == best_z && ok < kstar)) { best_z = oz; kstar = ok; }
    }
    kstar = __shfl_sync(0xffffffffu, kstar, 0);
    float sq = 0.f, sp = 0.f;
    for (int f = lane; f < dz; f += 32) {
        sq += __expf(q[f] + bqz[f] - mq);
        sp += __expf(p[f] + bpz[f] - mp);
    }
    float lseq = mq + logf(warp_sum(sq));
    float lsep = mp + logf(warp_sum(sp));
    float s = 0.f, lw = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float lq = q[f] + bqz[f] - lseq;
        float lp = p[f] + bpz[f] - lsep;
        s += __expf(lq) * (lq - lp);
        if (f == kstar) lw = lp - lq;
    }
    s = warp_sum(s);
    lw = warp_sum(lw);
    if (lane == 0) {
        float ks = (s < 0.f) ? 0.f : s;
        kl_seg[row] = ks;
        kl_full[(long)b * T + a] = ks;
        lwz_full[(long)b * T + a] = lw;
    }
}

extern "C" __global__ void hpgm_kl_cat_seg_bwd(const float* QZ, const float* PZ, const float* bqz, const float* bpz,
                                               const float* kl_seg, const int* ccount, float scale, float fb,
                                               float* dQZ, float* dPZ, int B, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    float* gq = dQZ + (long)row * dz;
    float* gp = dPZ + (long)row * dz;
    float k_val = kl_seg[row];
    float w = (j >= ccount[b] || (fb > 0.f && k_val < fb)) ? 0.f : scale;
    if (w == 0.f) {
        for (int f = lane; f < dz; f += 32) { gq[f] = 0.f; gp[f] = 0.f; }
        return;
    }
    const float* q = QZ + (long)row * dz;
    const float* p = PZ + (long)row * dz;
    float mq = NEG_INF, mp = NEG_INF;
    for (int f = lane; f < dz; f += 32) {
        mq = fmaxf(mq, q[f] + bqz[f]);
        mp = fmaxf(mp, p[f] + bpz[f]);
    }
    mq = warp_max(mq);
    mp = warp_max(mp);
    float sq = 0.f, sp = 0.f;
    for (int f = lane; f < dz; f += 32) {
        sq += __expf(q[f] + bqz[f] - mq);
        sp += __expf(p[f] + bpz[f] - mp);
    }
    float lseq = mq + logf(warp_sum(sq));
    float lsep = mp + logf(warp_sum(sp));
    float kl_exact = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float lq = q[f] + bqz[f] - lseq;
        float lp = p[f] + bpz[f] - lsep;
        kl_exact += __expf(lq) * (lq - lp);
    }
    kl_exact = warp_sum(kl_exact);
    for (int f = lane; f < dz; f += 32) {
        float lq = q[f] + bqz[f] - lseq;
        float lp = p[f] + bpz[f] - lsep;
        float qk = __expf(lq);
        float pk = __expf(lp);
        gq[f] = w * qk * ((lq - lp) - kl_exact);
        gp[f] = w * (pk - qk);
    }
}

extern "C" __global__ void hpgm_zcat_marg_seg(const float* QZ, const float* bqz, const int* ccount,
                                              float* marg, int B, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    if (j >= ccount[b]) return;
    const float* q = QZ + (long)row * dz;
    float mq = NEG_INF;
    for (int f = lane; f < dz; f += 32) mq = fmaxf(mq, q[f] + bqz[f]);
    mq = warp_max(mq);
    float sq = 0.f;
    for (int f = lane; f < dz; f += 32) sq += __expf(q[f] + bqz[f] - mq);
    float lseq = mq + logf(warp_sum(sq));
    for (int f = lane; f < dz; f += 32) atomicAdd(&marg[f], __expf(q[f] + bqz[f] - lseq));
}

extern "C" __global__ void hpgm_zcat_bal_seg_bwd(const float* QZ, const float* bqz, const int* ccount,
                                                 const float* marg, float inv_segs, float scale, float* dQZ,
                                                 int B, int Tc, int dz) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * Tc) return;
    int j = row % Tc, b = row / Tc;
    if (j >= ccount[b]) return;
    const float* q = QZ + (long)row * dz;
    float* gq = dQZ + (long)row * dz;
    float mq = NEG_INF;
    for (int f = lane; f < dz; f += 32) mq = fmaxf(mq, q[f] + bqz[f]);
    mq = warp_max(mq);
    float sq = 0.f;
    for (int f = lane; f < dz; f += 32) sq += __expf(q[f] + bqz[f] - mq);
    float lseq = mq + logf(warp_sum(sq));
    float dot = 0.f;
    for (int f = lane; f < dz; f += 32) {
        float qk = __expf(q[f] + bqz[f] - lseq);
        float lg = logf(marg[f] * inv_segs + 1e-7f);
        dot += qk * lg;
    }
    dot = warp_sum(dot);
    for (int f = lane; f < dz; f += 32) {
        float qk = __expf(q[f] + bqz[f] - lseq);
        float lg = logf(marg[f] * inv_segs + 1e-7f);
        gq[f] += scale * qk * (lg - dot);
    }
}

// Fused decoder input: dst[b, t, f] = (dec_bytes ? h[b, t, f] : 0) + uz_dec[b, kid[n], f] + e_dpos[cnt[n]-1, f].
extern "C" __global__ void hpgm_dec_in_fwd(const float* h, const float* uz_dec, const float* e_dpos,
                                           const int* kid, const int* cnt, float* dst,
                                           int B, int T, int Tc, int d, int dec_bytes) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * T * d) return;
    int f = (int)(i % d);
    long n = i / d;
    int b = (int)(n / T);
    float v = uz_dec[((long)b * Tc + kid[n]) * d + f] + e_dpos[(long)(cnt[n] - 1) * d + f];
    if (dec_bytes) v += h[i];
    dst[i] = v;
}

// Fused hazard input: dst[b, t, f] = h[b, min(t+1, T-1), f] + uz_haz[b, kid[n], f] + e_hpos[cnt[n]-1, f].
extern "C" __global__ void hpgm_haz_in_fwd(const float* h, const float* uz_haz, const float* e_hpos,
                                           const int* kid, const int* cnt, float* dst,
                                           int B, int T, int Tc, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * T * d) return;
    int f = (int)(i % d);
    long n = i / d;
    int t = (int)(n % T);
    int b = (int)(n / T);
    int tn = min(t + 1, T - 1);
    dst[i] = h[((long)b * T + tn) * d + f] + uz_haz[((long)b * Tc + kid[n]) * d + f] + e_hpos[(long)(cnt[n] - 1) * d + f];
}

// GPU reduction for expectedRate: out[0] += sum_n (valid[n] ? sigmoid(lq[n]) : 1.0f).
extern "C" __global__ void hpgm_expected_rate(const float* lq, const int* valid, float* out, int N) {
    __shared__ float sh[32];
    float s = 0.f;
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < N; n += gridDim.x * blockDim.x) {
        s += valid[n] ? (1.f / (1.f + __expf(-lq[n]))) : 1.f;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        s = warp_sum(s);
        if (threadIdx.x == 0) atomicAdd(out, s);
    }
}

// N47 O(T) KV-cached HPGM prior decode helpers:
extern "C" __global__ void hpgm_kv_dec_in(const float* h, const float* u_cur, const float* z_zd,
                                          const float* e_dpos, const int* seg_len, float* dst,
                                          int B, int d, int dec_bytes) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * d) return;
    int b = (int)(i / d), f = (int)(i % d);
    int c = seg_len[b];
    float v = u_cur[i] + z_zd[i] + e_dpos[(long)c * d + f];
    if (dec_bytes) v += h[i];
    dst[i] = v;
}

extern "C" __global__ void hpgm_kv_haz_in(const float* h, const float* u_cur, const float* z_zh,
                                          const float* e_hpos, const int* seg_len, float* dst, int B, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * d) return;
    int b = (int)(i / d), f = (int)(i % d);
    int c = seg_len[b]; // 0-indexed count of completed bytes in segment - 1
    dst[i] = h[i] + u_cur[i] + z_zh[i] + e_hpos[(long)c * d + f];
}

extern "C" __global__ void hpgm_kv_gather_main_in(const float* h, const float* pool_sum, const int* pool_cnt,
                                                  const float* z_zm, const int* act_seq, float* dst,
                                                  int n_act, int pos, int d, int strict, int pool_main) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)n_act * d) return;
    int ai = (int)(i / d), f = (int)(i % d);
    int b = act_seq[ai];
    long off = (long)b * d + f;
    float v = (pos == 0) ? 0.f : z_zm[off];
    if (!strict) {
        if (pool_main && pos > 0) {
            v += (pool_sum[off] + h[off]) / (float)(pool_cnt[b] + 1);
        } else {
            v += h[off];
        }
    }
    dst[i] = v;
}

extern "C" __global__ void hpgm_kv_scatter_rows(const float* src_act, const int* act_seq, float* dst_full,
                                                int n_act, int cols) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)n_act * cols) return;
    int ai = (int)(i / cols), f = (int)(i % cols);
    int b = act_seq[ai];
    dst_full[(long)b * cols + f] = src_act[i];
}

// Auxiliary latent prediction (Architecture A / C probes, auxpred.zig). P [B, Tn, d] holds the
// predictions W_k zhat_j on entry and d(loss)/dP on exit (scale = weight / (horizons * pairs);
// 0 = evaluation, dP = 0). Row (b, j) is a pair if j + k < ccount[b]; its target is X[b, j + k].
// loss = 1 - cos(P_j, X_{j+k}), summed into acc[0].
extern "C" __global__ void aux_cos(float* P, const float* X, const int* ccount, float* acc, int B, int Tn, int d, int k, float scale) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B * Tn) return;
    int b = warp / Tn, j = warp % Tn;
    float* pr = P + (long)warp * d;
    if (j + k >= ccount[b]) {
        for (int i = lane; i < d; i += 32) pr[i] = 0.f;
        return;
    }
    const float* xr = X + ((long)warp + k) * d;
    float px = 0.f, pp = 0.f, xx = 0.f;
    for (int i = lane; i < d; i += 32) { px += pr[i] * xr[i]; pp += pr[i] * pr[i]; xx += xr[i] * xr[i]; }
    px = warp_sum(px); pp = warp_sum(pp); xx = warp_sum(xx);
    float np = sqrtf(fmaxf(pp, 1e-12f)), nx = sqrtf(fmaxf(xx, 1e-12f));
    float cs = px / (np * nx);
    if (lane == 0) atomicAdd(acc, 1.f - cs);
    float a = -scale / (np * nx), c = scale * cs / (np * np);
    for (int i = lane; i < d; i += 32) pr[i] = a * xr[i] + c * pr[i];
}

// sum[f] += X[b, j, f] / |X[b, j]| over the rows j < ccount[b] (constant-prediction baseline).
extern "C" __global__ void aux_nsum(const float* X, const int* ccount, float* sum, int B, int Tn, int d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B * Tn) return;
    int b = warp / Tn, j = warp % Tn;
    if (j >= ccount[b]) return;
    const float* xr = X + (long)warp * d;
    float xx = 0.f;
    for (int i = lane; i < d; i += 32) xx += xr[i] * xr[i];
    xx = warp_sum(xx);
    float inv = 1.f / sqrtf(fmaxf(xx, 1e-12f));
    for (int i = lane; i < d; i += 32) atomicAdd(&sum[i], xr[i] * inv);
}

// ================================================================ FastMem (N4, persistent-learning v0.1 Section 5.2)
// L2-normalized gated delta-rule associative memory (dense multi-head and sparse top-r routed banks).
// State per head/bank M[d_k, d_v] (d_k <= 32, d_v <= 16) lives in warp registers: lane i < d_k owns row i.

extern "C" __global__ void fm_l2norm_fwd(const float* in, float* out, float* inv_norm, int rows, int D) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const float* xr = in + (long)warp * D;
    float* yr = out + (long)warp * D;
    float v = lane < D ? xr[lane] : 0.f;
    float ss = warp_sum(v * v);
    float inv = rsqrtf(ss + 1e-6f);
    if (lane < D) yr[lane] = v * inv;
    if (lane == 0) inv_norm[warp] = inv;
}

extern "C" __global__ void fm_l2norm_bwd(const float* out, const float* inv_norm, const float* dout, float* din, int rows, int D) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const float* yr = out + (long)warp * D;
    const float* dyr = dout + (long)warp * D;
    float* dxr = din + (long)warp * D;
    float y = lane < D ? yr[lane] : 0.f;
    float dy = lane < D ? dyr[lane] : 0.f;
    float dot = warp_sum(y * dy);
    float inv = inv_norm[warp];
    if (lane < D) dxr[lane] = (dy - y * dot) * inv;
}

extern "C" __global__ void fm_gate_fwd(const float* raw, const float* bias, float* out, int N, int H, float lo, float hi,
                                       const int* ccount, int doc_tc) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long tot = (long)N * H;
    if (idx >= tot) return;
    long tok = idx / H;
    if (ccount != nullptr && (int)(tok % doc_tc) >= ccount[tok / doc_tc]) {
        out[idx] = (lo > 0.f) ? 1.f : 0.f;
        return;
    }
    int h = (int)(idx % H);
    float x = raw[idx] + bias[h];
    float s = 1.f / (1.f + expf(-x));
    out[idx] = lo + (hi - lo) * s;
}

extern "C" __global__ void fm_gate_bwd(const float* out, const float* dout, float* draw, int N, int H, float lo, float hi, float add_g,
                                       const int* ccount, int doc_tc) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long tot = (long)N * H;
    if (idx >= tot) return;
    long tok = idx / H;
    if (ccount != nullptr && (int)(tok % doc_tc) >= ccount[tok / doc_tc]) {
        draw[idx] = 0.f;
        return;
    }
    float span = hi - lo;
    float s = (out[idx] - lo) / span;
    draw[idx] = (dout[idx] + add_g) * span * s * (1.f - s);
}

// Straight-through fp16 rounding of carried persistent memory state (honest 2 B/element accounting).
extern "C" __global__ void fm_quant_f16(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fminf(fmaxf(x[i], -65504.f), 65504.f);
    unsigned short h;
    float out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    x[i] = out;
}

// Per-bank symmetric int8 quantization with fp16 scale (honest 1 B/elem + 2 B/bank accounting).
// 1 warp per bank.
extern "C" __global__ void fm_quant_i8(float* x, int n_banks, int bank_elems) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (b >= n_banks) return;
    float* row = x + (long)b * bank_elems;
    float mx = 0.f;
    for (int i = lane; i < bank_elems; i += 32) mx = fmaxf(mx, fabsf(row[i]));
    mx = warp_max(mx);
    if (mx <= 1e-12f) {
        for (int i = lane; i < bank_elems; i += 32) row[i] = 0.f;
        return;
    }
    float sc = fminf(mx / 127.f, 65504.f);
    unsigned short h;
    float scale;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(sc));
    asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(h));
    scale = fmaxf(scale, 6.1035156e-5f);
    float inv = 1.f / scale;
    for (int i = lane; i < bank_elems; i += 32) {
        float q = rintf(fminf(fmaxf(row[i] * inv, -127.f), 127.f));
        row[i] = q * scale;
    }
}

// Top-r bank router forward (G <= 256, topk <= 4): 1 warp per token.
extern "C" __global__ void fm_route_fwd(const float* logits, float* probs, int* topk_idx, float* topk_w,
                                        float* bank_f, float* bank_p, int N, int G, int topk,
                                        const int* ccount, int doc_tc, int n_valid) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    if (ccount != nullptr && (warp % doc_tc) >= ccount[warp / doc_tc]) {
        if (lane < topk) {
            topk_idx[(long)warp * topk + lane] = -1;
            topk_w[(long)warp * topk + lane] = 0.f;
        }
        return;
    }
    const float* lr = logits + (long)warp * G;
    float* pr = probs + (long)warp * G;
    float mx = NEG_INF;
    for (int g = lane; g < G; g += 32) mx = fmaxf(mx, lr[g]);
    mx = warp_max(mx);
    float s = 0.f;
    for (int g = lane; g < G; g += 32) {
        float e = expf(lr[g] - mx);
        pr[g] = e;
        s += e;
    }
    s = warp_sum(s);
    float inv_s = 1.f / s;
    float inv_n = 1.f / (float)n_valid;
    for (int g = lane; g < G; g += 32) {
        float p = pr[g] * inv_s;
        pr[g] = p;
        if (bank_p != nullptr) atomicAdd(&bank_p[g], p * inv_n);
    }
    __syncwarp();
    if (lane == 0) {
        int sel[4];
        float vals[4];
        float z = 0.f;
        for (int a = 0; a < topk; a++) {
            int best_g = -1;
            float best_p = -1.f;
            for (int g = 0; g < G; g++) {
                bool taken = false;
                for (int prev = 0; prev < a; prev++) if (sel[prev] == g) taken = true;
                if (taken) continue;
                float p = pr[g];
                if (p > best_p) { best_p = p; best_g = g; }
            }
            sel[a] = best_g;
            vals[a] = best_p;
            z += best_p;
            if (bank_f != nullptr) atomicAdd(&bank_f[best_g], 1.f / ((float)n_valid * (float)topk));
        }
        float inv_z = 1.f / fmaxf(z, 1e-12f);
        for (int a = 0; a < topk; a++) {
            topk_idx[(long)warp * topk + a] = sel[a];
            topk_w[(long)warp * topk + a] = vals[a] * inv_z;
        }
    }
}

extern "C" __global__ void fm_route_bwd(const float* probs, const int* topk_idx, const float* topk_w, const float* dtopk_w,
                                        const float* bank_f, float* dlogits, int N, int G, int topk, float bal_scale,
                                        const int* ccount, int doc_tc, int n_valid) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    float* dlr = dlogits + (long)warp * G;
    if (ccount != nullptr && (warp % doc_tc) >= ccount[warp / doc_tc]) {
        for (int g = lane; g < G; g += 32) dlr[g] = 0.f;
        return;
    }
    const float* pr = probs + (long)warp * G;
    int sel[4];
    float dw[4];
    float z = 0.f, dot_g = 0.f;
    for (int a = 0; a < topk; a++) {
        int g = topk_idx[(long)warp * topk + a];
        sel[a] = g;
        dw[a] = dtopk_w[(long)warp * topk + a];
        z += pr[g];
        dot_g += topk_w[(long)warp * topk + a] * dw[a];
    }
    float inv_z = 1.f / fmaxf(z, 1e-12f);
    float bal_c = bal_scale * (float)G / (float)n_valid;
    float sum_pdp = 0.f;
    for (int g = lane; g < G; g += 32) {
        float dp = bal_c * bank_f[g];
        for (int a = 0; a < topk; a++) if (sel[a] == g) dp += (dw[a] - dot_g) * inv_z;
        sum_pdp += pr[g] * dp;
    }
    sum_pdp = warp_sum(sum_pdp);
    for (int g = lane; g < G; g += 32) {
        float dp = bal_c * bank_f[g];
        for (int a = 0; a < topk; a++) if (sel[a] == g) dp += (dw[a] - dot_g) * inv_z;
        dlr[g] = pr[g] * (dp - sum_pdp);
    }
}

// Dense multi-head gated delta-rule forward: 1 warp per (stream s, head h).
// Grid: (H, S_str, 1), Block: (32, 1, 1). d_k <= 32, d_v <= 16.
extern "C" __global__ void fm_dense_fwd(const float* q, const float* k, const float* v, const float* beta, const float* gamma,
                                        const float* M_init, float* y, float* e_buf, float* M_ckpt, float* M_final,
                                        int S_str, int L_seq, int H, int d_k, int d_v, int ckpt_stride, int do_write, int intra_reset) {
    int h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
    if (h >= H || s >= S_str) return;
    long m_off = ((long)s * H + h) * d_k * d_v;
    int n_ckpts = (L_seq + ckpt_stride - 1) / ckpt_stride;
    float m[16];
    for (int j = 0; j < d_v; j++) m[j] = lane < d_k ? M_init[m_off + (long)lane * d_v + j] : 0.f;
    long base_t = (long)s * L_seq;
    for (int t = 0; t < L_seq; t++) {
        if (intra_reset > 0 && t > 0 && (t % intra_reset == 0)) {
            for (int j = 0; j < d_v; j++) m[j] = 0.f;
        }
        if (M_ckpt != nullptr && (t % ckpt_stride == 0)) {
            int ci = t / ckpt_stride;
            long coff = (((long)s * H + h) * n_ckpts + ci) * d_k * d_v;
            if (lane < d_k) for (int j = 0; j < d_v; j++) M_ckpt[coff + (long)lane * d_v + j] = m[j];
        }
        long tok = base_t + t;
        long qk_off = (tok * H + h) * d_k;
        long vy_off = (tok * H + h) * d_v;
        float qi = lane < d_k ? q[qk_off + lane] : 0.f;
        for (int j = 0; j < d_v; j++) {
            float yj = warp_sum(qi * m[j]);
            if (lane == 0) y[vy_off + j] = yj;
        }
        if (do_write) {
            float ki = lane < d_k ? k[qk_off + lane] : 0.f;
            float b = beta[tok * H + h];
            float g = gamma != nullptr ? gamma[tok * H + h] : 1.f;
            float bki = b * ki;
            for (int j = 0; j < d_v; j++) {
                float rj = warp_sum(ki * m[j]);
                float ej = v[vy_off + j] - rj;
                if (lane == 0) e_buf[vy_off + j] = ej;
                if (lane < d_k) m[j] = g * m[j] + bki * ej;
            }
        }
    }
    if (lane < d_k) {
        if (d_v == 4) *reinterpret_cast<float4*>(M_final + m_off + (long)lane * 4) = make_float4(m[0], m[1], m[2], m[3]);
        else for (int j = 0; j < d_v; j++) M_final[m_off + (long)lane * d_v + j] = m[j];
    }
}

// Exact chunked-replay dense multi-head gated delta-rule backward (zero division by gamma).
extern "C" __global__ void fm_dense_bwd(const float* q, const float* k, const float* beta, const float* gamma,
                                        const float* e_buf, const float* M_ckpt, const float* M_final, const float* dy,
                                        float* dq, float* dk, float* dv, float* dbeta, float* dgamma,
                                        int S_str, int L_seq, int H, int d_k, int d_v, int ckpt_stride, int do_write, int intra_reset) {
    extern __shared__ float m_sh[];
    int h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
    if (h >= H || s >= S_str) return;
    long m_off = ((long)s * H + h) * d_k * d_v;
    long base_t = (long)s * L_seq;
    if (!do_write) {
        float m[16];
        for (int j = 0; j < d_v; j++) m[j] = lane < d_k ? M_final[m_off + (long)lane * d_v + j] : 0.f;
        for (int t = L_seq - 1; t >= 0; t--) {
            long tok = base_t + t;
            long qk_off = (tok * H + h) * d_k;
            long vy_off = (tok * H + h) * d_v;
            float dqi = 0.f;
            for (int j = 0; j < d_v; j++) dqi += m[j] * dy[vy_off + j];
            if (lane < d_k) { dq[qk_off + lane] = dqi; dk[qk_off + lane] = 0.f; }
            if (lane < d_v) dv[vy_off + lane] = 0.f;
            if (lane == 0) {
                dbeta[tok * H + h] = 0.f;
                if (dgamma != nullptr) dgamma[tok * H + h] = 0.f;
            }
        }
        return;
    }
    int n_ckpts = (L_seq + ckpt_stride - 1) / ckpt_stride;
    float dm[16];
    for (int j = 0; j < d_v; j++) dm[j] = 0.f;
    for (int ci = n_ckpts - 1; ci >= 0; ci--) {
        int c0 = ci * ckpt_stride;
        int c1 = (c0 + ckpt_stride < L_seq) ? (c0 + ckpt_stride) : L_seq;
        long coff = (((long)s * H + h) * n_ckpts + ci) * d_k * d_v;
        float m[16];
        for (int j = 0; j < d_v; j++) m[j] = lane < d_k ? M_ckpt[coff + (long)lane * d_v + j] : 0.f;
        for (int t = c0; t < c1; t++) {
            if (intra_reset > 0 && t > c0 && (t % intra_reset == 0)) {
                for (int j = 0; j < d_v; j++) m[j] = 0.f;
            }
            int sh_off = ((t - c0) * d_k + lane) * d_v;
            if (lane < d_k) for (int j = 0; j < d_v; j++) m_sh[sh_off + j] = m[j];
            long tok = base_t + t;
            long qk_off = (tok * H + h) * d_k;
            long vy_off = (tok * H + h) * d_v;
            float ki = lane < d_k ? k[qk_off + lane] : 0.f;
            float bki = beta[tok * H + h] * ki;
            float g = gamma != nullptr ? gamma[tok * H + h] : 1.f;
            if (lane < d_k) for (int j = 0; j < d_v; j++) m[j] = g * m[j] + bki * e_buf[vy_off + j];
        }
        for (int t = c1 - 1; t >= c0; t--) {
            int sh_off = ((t - c0) * d_k + lane) * d_v;
            float mprev[16];
            for (int j = 0; j < d_v; j++) mprev[j] = lane < d_k ? m_sh[sh_off + j] : 0.f;
            long tok = base_t + t;
            long qk_off = (tok * H + h) * d_k;
            long vy_off = (tok * H + h) * d_v;
            float qi = lane < d_k ? q[qk_off + lane] : 0.f;
            float ki = lane < d_k ? k[qk_off + lane] : 0.f;
            float b = beta[tok * H + h];
            float g = gamma != nullptr ? gamma[tok * H + h] : 1.f;
            float dqi = 0.f, dki = 0.f, db = 0.f, dg_loc = 0.f;
            for (int j = 0; j < d_v; j++) {
                float dyj = dy[vy_off + j];
                float ej = e_buf[vy_off + j];
                float uj = warp_sum(ki * dm[j]);
                float dvj = b * uj;
                if (lane == 0) dv[vy_off + j] = dvj;
                db += uj * ej;
                dqi += mprev[j] * dyj;
                dki += b * dm[j] * ej - mprev[j] * dvj;
                if (dgamma != nullptr) dg_loc += dm[j] * mprev[j];
                if (lane < d_k) dm[j] = g * dm[j] + qi * dyj - ki * dvj;
            }
            if (lane < d_k) {
                dq[qk_off + lane] = dqi;
                dk[qk_off + lane] = dki;
            }
            if (dgamma != nullptr) {
                float dg = warp_sum(dg_loc);
                if (lane == 0) dgamma[tok * H + h] = dg;
            }
            if (lane == 0) dbeta[tok * H + h] = db;
            if (intra_reset > 0 && t > 0 && (t % intra_reset == 0)) {
                for (int j = 0; j < d_v; j++) dm[j] = 0.f;
            }
        }
    }
}

#define FM_CSR_TILE 512

// Compacted per-bank CSR builder (Pass 1): count active events per (stream s, tile ti, bank h).
// Grid: (n_tiles, S_str, 1), Block: (256, 1, 1). G <= 256.
extern "C" __global__ void fm_csr_count(const int* topk_idx, int* tile_cnt, int S_str, int L_seq, int G, int topk, int n_tiles) {
    __shared__ int sh_cnt[256];
    int ti = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    if (ti >= n_tiles || s >= S_str) return;
    if (tid < G) sh_cnt[tid] = 0;
    __syncthreads();
    int t0 = ti * FM_CSR_TILE;
    int t1 = t0 + FM_CSR_TILE < L_seq ? t0 + FM_CSR_TILE : L_seq;
    long base = ((long)s * L_seq + t0) * topk;
    int n_ent = (t1 - t0) * topk;
    for (int i = tid; i < n_ent; i += blockDim.x) {
        int h = topk_idx[base + i];
        if (h >= 0 && h < G) atomicAdd(&sh_cnt[h], 1);
    }
    __syncthreads();
    if (tid < G) tile_cnt[((long)s * n_tiles + ti) * G + tid] = sh_cnt[tid];
}

// Compacted per-bank CSR builder (Pass 2): exclusive scans -> bank_off, bank_len, ckpt_off, tile_off.
// Grid: (S_str, 1, 1), Block: (256, 1, 1). G <= 256.
extern "C" __global__ void fm_csr_scan(const int* tile_cnt, int* tile_off, int* bank_off, int* bank_len, int* ckpt_off,
                                       int S_str, int L_seq, int G, int topk, int n_tiles, int ckpt_stride) {
    __shared__ int sh_tot[256];
    __shared__ int sh_ck[256];
    int s = blockIdx.x, h = threadIdx.x;
    if (s >= S_str) return;
    int sum = 0;
    if (h < G) {
        for (int ti = 0; ti < n_tiles; ti++) {
            long idx = ((long)s * n_tiles + ti) * G + h;
            tile_off[idx] = sum;
            sum += tile_cnt[idx];
        }
        sh_tot[h] = sum;
        sh_ck[h] = (sum + ckpt_stride - 1) / ckpt_stride;
    }
    __syncthreads();
    if (h == 0) {
        int acc_e = s * L_seq * topk;
        int ck_stride_stream = (L_seq * topk) / ckpt_stride + G;
        int acc_c = s * ck_stride_stream;
        for (int g = 0; g < G; g++) {
            int c = sh_tot[g];
            int k = sh_ck[g];
            sh_tot[g] = acc_e;
            sh_ck[g] = acc_c;
            acc_e += c;
            acc_c += k;
        }
    }
    __syncthreads();
    if (h < G) {
        int bo = sh_tot[h];
        bank_off[s * G + h] = bo;
        bank_len[s * G + h] = sum;
        ckpt_off[s * G + h] = sh_ck[h];
        for (int ti = 0; ti < n_tiles; ti++) {
            long idx = ((long)s * n_tiles + ti) * G + h;
            tile_off[idx] += bo;
        }
    }
}

// Compacted per-bank CSR builder (Pass 3): strictly-increasing-t scatter into bank_evt (zero global atomics).
// Grid: (n_tiles, S_str, 1), Block: (256, 1, 1).
extern "C" __global__ void fm_csr_scatter(const int* topk_idx, const int* tile_cnt, const int* tile_off, int* bank_evt,
                                          int S_str, int L_seq, int G, int topk, int n_tiles) {
    __shared__ int sh_idx[FM_CSR_TILE * 4];
    int ti = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    if (ti >= n_tiles || s >= S_str) return;
    int t0 = ti * FM_CSR_TILE;
    int t1 = t0 + FM_CSR_TILE < L_seq ? t0 + FM_CSR_TILE : L_seq;
    int tlen = t1 - t0;
    long base = ((long)s * L_seq + t0) * topk;
    int n_ent = tlen * topk;
    for (int i = tid; i < n_ent; i += blockDim.x) sh_idx[i] = topk_idx[base + i];
    __syncthreads();
    if (tid < G) {
        long t_idx = ((long)s * n_tiles + ti) * G + tid;
        if (tile_cnt[t_idx] == 0) return;
        int pos = tile_off[t_idx];
        for (int u = 0; u < tlen; u++) {
            int row = u * topk;
            for (int a = 0; a < topk; a++) {
                if (sh_idx[row + a] == tid) {
                    bank_evt[pos++] = ((t0 + u) << 2) | a;
                }
            }
        }
    }
}

// Sparse top-r routed banked gated delta-rule forward (compacted CSR event list): 1 warp per (stream s, bank h).
// Multi-warp blocks: Grid (ceil(G / W), S_str, 1), Block (W * 32, 1, 1). Vectorized float4 path for d_v == 4.
extern "C" __global__ void fm_routed_fwd(const float* q, const float* k, const float* v, const float* beta, const float* gamma,
                                         const int* bank_off, const int* bank_len, const int* ckpt_off, const int* bank_evt,
                                         const float* topk_w, const float* M_init,
                                         float* yp_buf, float* e_buf, float* M_ckpt, float* M_final,
                                         int S_str, int L_seq, int G, int d_k, int d_v, int topk, int ckpt_stride, int do_write, int intra_reset) {
    int w_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + w_id;
    int s = blockIdx.y;
    if (h >= G || s >= S_str) return;
    int sg = s * G + h;
    long m_off = (long)sg * d_k * d_v;
    float m[16];
    if (d_v == 4) {
        if (lane < d_k) {
            float4 mv = *reinterpret_cast<const float4*>(M_init + m_off + (long)lane * 4);
            m[0] = mv.x; m[1] = mv.y; m[2] = mv.z; m[3] = mv.w;
        } else {
            m[0] = 0.f; m[1] = 0.f; m[2] = 0.f; m[3] = 0.f;
        }
    } else {
        for (int j = 0; j < d_v; j++) m[j] = lane < d_k ? M_init[m_off + (long)lane * d_v + j] : 0.f;
    }
    int e0 = bank_off[sg];
    int cnt = bank_len[sg];
    int cbase = ckpt_off[sg];
    long base_t = (long)s * L_seq;
    int prev_blk = 0;
    for (int r = 0; r < cnt; r++) {
        int ev = bank_evt[e0 + r];
        int t = ev >> 2;
        if (intra_reset > 0) {
            int blk = t / intra_reset;
            if (blk != prev_blk) {
                for (int j = 0; j < d_v; j++) m[j] = 0.f;
                prev_blk = blk;
            }
        }
        if (M_ckpt != nullptr && (r % ckpt_stride == 0)) {
            int ci = r / ckpt_stride;
            long coff = (long)(cbase + ci) * d_k * d_v;
            if (lane < d_k) {
                if (d_v == 4) *reinterpret_cast<float4*>(M_ckpt + coff + (long)lane * 4) = make_float4(m[0], m[1], m[2], m[3]);
                else for (int j = 0; j < d_v; j++) M_ckpt[coff + (long)lane * d_v + j] = m[j];
            }
        }
        int slot = ev & 3;
        long tok = base_t + t;
        long sl = tok * topk + slot;
        long qk_off = tok * d_k;
        long v_off = tok * d_v;
        long sl_v = sl * d_v;
        float qi = lane < d_k ? q[qk_off + lane] : 0.f;
        if (d_v == 4) {
            float y0 = warp_sum_k(qi * m[0], d_k);
            float y1 = warp_sum_k(qi * m[1], d_k);
            float y2 = warp_sum_k(qi * m[2], d_k);
            float y3 = warp_sum_k(qi * m[3], d_k);
            if (lane == 0) *reinterpret_cast<float4*>(yp_buf + sl_v) = make_float4(y0, y1, y2, y3);
            if (do_write) {
                float ki = lane < d_k ? k[qk_off + lane] : 0.f;
                float bki = topk_w[sl] * beta[tok] * ki;
                float g = gamma != nullptr ? gamma[tok] : 1.f;
                float4 vv = *reinterpret_cast<const float4*>(v + v_off);
                float e0v = vv.x - warp_sum_k(ki * m[0], d_k);
                float e1v = vv.y - warp_sum_k(ki * m[1], d_k);
                float e2v = vv.z - warp_sum_k(ki * m[2], d_k);
                float e3v = vv.w - warp_sum_k(ki * m[3], d_k);
                if (lane == 0) *reinterpret_cast<float4*>(e_buf + sl_v) = make_float4(e0v, e1v, e2v, e3v);
                if (lane < d_k) {
                    m[0] = g * m[0] + bki * e0v;
                    m[1] = g * m[1] + bki * e1v;
                    m[2] = g * m[2] + bki * e2v;
                    m[3] = g * m[3] + bki * e3v;
                }
            }
        } else {
            for (int j = 0; j < d_v; j++) {
                float yj = warp_sum_k(qi * m[j], d_k);
                if (lane == 0) yp_buf[sl_v + j] = yj;
            }
            if (do_write) {
                float ki = lane < d_k ? k[qk_off + lane] : 0.f;
                float bki = topk_w[sl] * beta[tok] * ki;
                float g = gamma != nullptr ? gamma[tok] : 1.f;
                for (int j = 0; j < d_v; j++) {
                    float rj = warp_sum_k(ki * m[j], d_k);
                    float ej = v[v_off + j] - rj;
                    if (lane == 0) e_buf[sl_v + j] = ej;
                    if (lane < d_k) m[j] = g * m[j] + bki * ej;
                }
            }
        }
    }
    if (intra_reset > 0 && L_seq > 0 && ((L_seq - 1) / intra_reset) != prev_blk) {
        for (int j = 0; j < d_v; j++) m[j] = 0.f;
    }
    if (lane < d_k) {
        if (d_v == 4) *reinterpret_cast<float4*>(M_final + m_off + (long)lane * 4) = make_float4(m[0], m[1], m[2], m[3]);
        else for (int j = 0; j < d_v; j++) M_final[m_off + (long)lane * d_v + j] = m[j];
    }
}

extern "C" __global__ void fm_routed_combine_fwd(const float* yp_buf, const float* topk_w, float* y, int N, int d_v, int topk) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long tot = (long)N * d_v;
    if (idx >= tot) return;
    long tok = idx / d_v;
    int j = (int)(idx % d_v);
    float sum = 0.f;
    for (int a = 0; a < topk; a++) {
        float w = topk_w[tok * topk + a];
        if (w != 0.f) sum += w * yp_buf[(tok * topk + a) * d_v + j];
    }
    y[idx] = sum;
}

// Exact chunked-replay sparse top-r routed banked delta-rule backward (compacted CSR event list, zero atomics).
extern "C" __global__ void fm_routed_bwd(const float* q, const float* k, const float* beta, const float* gamma,
                                         const int* bank_off, const int* bank_len, const int* ckpt_off, const int* bank_evt,
                                         const float* topk_w, const float* yp_buf, const float* e_buf,
                                         const float* M_ckpt, const float* M_final, const float* dy,
                                         float* dq_sl, float* dk_sl, float* dv_sl, float* db_sl, float* dg_sl, float* dw_sl,
                                         int S_str, int L_seq, int G, int d_k, int d_v, int topk, int ckpt_stride, int do_write, int intra_reset) {
    extern __shared__ float m_sh_all[];
    int w_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + w_id;
    int s = blockIdx.y;
    if (h >= G || s >= S_str) return;
    float* m_sh = m_sh_all + (size_t)w_id * ckpt_stride * d_k * d_v;
    int sg = s * G + h;
    int e0 = bank_off[sg];
    int cnt = bank_len[sg];
    if (cnt == 0) return;
    long m_off = (long)sg * d_k * d_v;
    long base_t = (long)s * L_seq;
    if (!do_write) {
        float m[16];
        for (int j = 0; j < d_v; j++) m[j] = lane < d_k ? M_final[m_off + (long)lane * d_v + j] : 0.f;
        for (int r = cnt - 1; r >= 0; r--) {
            int ev = bank_evt[e0 + r];
            int t = ev >> 2;
            int slot = ev & 3;
            long tok = base_t + t;
            long sl = tok * topk + slot;
            long v_off = tok * d_v;
            long sl_qk = sl * d_k;
            long sl_v = sl * d_v;
            float w = topk_w[sl];
            float dqi = 0.f, dw_read = 0.f;
            for (int j = 0; j < d_v; j++) {
                float dyj = dy[v_off + j];
                dqi += m[j] * (w * dyj);
                dw_read += dyj * yp_buf[sl_v + j];
            }
            if (lane < d_k) { dq_sl[sl_qk + lane] = dqi; dk_sl[sl_qk + lane] = 0.f; }
            if (lane < d_v) dv_sl[sl_v + lane] = 0.f;
            if (lane == 0) {
                db_sl[sl] = 0.f;
                dw_sl[sl] = dw_read;
                if (dg_sl != nullptr) dg_sl[sl] = 0.f;
            }
        }
        return;
    }
    int cbase = ckpt_off[sg];
    int n_ckpts = (cnt + ckpt_stride - 1) / ckpt_stride;
    float dm[16];
    for (int j = 0; j < d_v; j++) dm[j] = 0.f;
    for (int ci = n_ckpts - 1; ci >= 0; ci--) {
        int r0 = ci * ckpt_stride;
        int r1 = (r0 + ckpt_stride < cnt) ? (r0 + ckpt_stride) : cnt;
        long coff = (long)(cbase + ci) * d_k * d_v;
        float m[16];
        if (d_v == 4) {
            if (lane < d_k) {
                float4 mv = *reinterpret_cast<const float4*>(M_ckpt + coff + (long)lane * 4);
                m[0] = mv.x; m[1] = mv.y; m[2] = mv.z; m[3] = mv.w;
            } else {
                m[0] = 0.f; m[1] = 0.f; m[2] = 0.f; m[3] = 0.f;
            }
        } else {
            for (int j = 0; j < d_v; j++) m[j] = lane < d_k ? M_ckpt[coff + (long)lane * d_v + j] : 0.f;
        }
        int prev_blk = (intra_reset > 0) ? ((bank_evt[e0 + r0] >> 2) / intra_reset) : 0;
        for (int r = r0; r < r1; r++) {
            int ev = bank_evt[e0 + r];
            int t = ev >> 2;
            if (intra_reset > 0) {
                int blk = t / intra_reset;
                if (blk != prev_blk) {
                    for (int j = 0; j < d_v; j++) m[j] = 0.f;
                    prev_blk = blk;
                }
            }
            // Bank-conflict-free shared layout [ckpt_stride, d_v, d_k]: consecutive lanes hit consecutive banks.
            int sh_row = (r - r0) * d_v * d_k + lane;
            if (lane < d_k) for (int j = 0; j < d_v; j++) m_sh[sh_row + j * d_k] = m[j];
            int slot = ev & 3;
            long tok = base_t + t;
            long sl = tok * topk + slot;
            long qk_off = tok * d_k;
            long sl_v = sl * d_v;
            float ki = lane < d_k ? k[qk_off + lane] : 0.f;
            float bki = topk_w[sl] * beta[tok] * ki;
            float g = gamma != nullptr ? gamma[tok] : 1.f;
            if (d_v == 4) {
                float4 ev4 = *reinterpret_cast<const float4*>(e_buf + sl_v);
                if (lane < d_k) {
                    m[0] = g * m[0] + bki * ev4.x;
                    m[1] = g * m[1] + bki * ev4.y;
                    m[2] = g * m[2] + bki * ev4.z;
                    m[3] = g * m[3] + bki * ev4.w;
                }
            } else {
                if (lane < d_k) for (int j = 0; j < d_v; j++) m[j] = g * m[j] + bki * e_buf[sl_v + j];
            }
        }
        for (int r = r1 - 1; r >= r0; r--) {
            int sh_row = (r - r0) * d_v * d_k + lane;
            float mprev[16];
            for (int j = 0; j < d_v; j++) mprev[j] = lane < d_k ? m_sh[sh_row + j * d_k] : 0.f;
            int ev = bank_evt[e0 + r];
            int t = ev >> 2;
            int slot = ev & 3;
            long tok = base_t + t;
            long sl = tok * topk + slot;
            long qk_off = tok * d_k;
            long v_off = tok * d_v;
            long sl_qk = sl * d_k;
            long sl_v = sl * d_v;
            float qi = lane < d_k ? q[qk_off + lane] : 0.f;
            float ki = lane < d_k ? k[qk_off + lane] : 0.f;
            float w = topk_w[sl];
            float b_raw = beta[tok];
            float b = w * b_raw;
            float g = gamma != nullptr ? gamma[tok] : 1.f;
            float dqi = 0.f, dki = 0.f, db_eff = 0.f, dw_read = 0.f, dg_loc = 0.f;
            if (d_v == 4) {
                float4 dy4 = *reinterpret_cast<const float4*>(dy + v_off);
                float4 ev4 = *reinterpret_cast<const float4*>(e_buf + sl_v);
                float4 yp4 = *reinterpret_cast<const float4*>(yp_buf + sl_v);
                float u0 = warp_sum_k(ki * dm[0], d_k);
                float u1 = warp_sum_k(ki * dm[1], d_k);
                float u2 = warp_sum_k(ki * dm[2], d_k);
                float u3 = warp_sum_k(ki * dm[3], d_k);
                float dv0 = b * u0, dv1 = b * u1, dv2 = b * u2, dv3 = b * u3;
                if (lane == 0) *reinterpret_cast<float4*>(dv_sl + sl_v) = make_float4(dv0, dv1, dv2, dv3);
                db_eff = u0 * ev4.x + u1 * ev4.y + u2 * ev4.z + u3 * ev4.w;
                dw_read = dy4.x * yp4.x + dy4.y * yp4.y + dy4.z * yp4.z + dy4.w * yp4.w;
                float dyp0 = w * dy4.x, dyp1 = w * dy4.y, dyp2 = w * dy4.z, dyp3 = w * dy4.w;
                dqi = mprev[0] * dyp0 + mprev[1] * dyp1 + mprev[2] * dyp2 + mprev[3] * dyp3;
                dki = b * (dm[0] * ev4.x + dm[1] * ev4.y + dm[2] * ev4.z + dm[3] * ev4.w)
                    - (mprev[0] * dv0 + mprev[1] * dv1 + mprev[2] * dv2 + mprev[3] * dv3);
                if (dg_sl != nullptr) dg_loc = dm[0] * mprev[0] + dm[1] * mprev[1] + dm[2] * mprev[2] + dm[3] * mprev[3];
                if (lane < d_k) {
                    dm[0] = g * dm[0] + qi * dyp0 - ki * dv0;
                    dm[1] = g * dm[1] + qi * dyp1 - ki * dv1;
                    dm[2] = g * dm[2] + qi * dyp2 - ki * dv2;
                    dm[3] = g * dm[3] + qi * dyp3 - ki * dv3;
                }
            } else {
                for (int j = 0; j < d_v; j++) {
                    float dyj = dy[v_off + j];
                    float dypj = w * dyj;
                    float ej = e_buf[sl_v + j];
                    float uj = warp_sum_k(ki * dm[j], d_k);
                    float dvj = b * uj;
                    if (lane == 0) dv_sl[sl_v + j] = dvj;
                    db_eff += uj * ej;
                    dw_read += dyj * yp_buf[sl_v + j];
                    dqi += mprev[j] * dypj;
                    dki += b * dm[j] * ej - mprev[j] * dvj;
                    if (dg_sl != nullptr) dg_loc += dm[j] * mprev[j];
                    if (lane < d_k) dm[j] = g * dm[j] + qi * dypj - ki * dvj;
                }
            }
            if (lane < d_k) {
                dq_sl[sl_qk + lane] = dqi;
                dk_sl[sl_qk + lane] = dki;
            }
            if (dg_sl != nullptr) {
                float dg = warp_sum_k(dg_loc, d_k);
                if (lane == 0) dg_sl[sl] = dg;
            }
            if (lane == 0) {
                db_sl[sl] = db_eff * w;
                dw_sl[sl] = dw_read + db_eff * b_raw;
            }
            if (intra_reset > 0) {
                int blk = t / intra_reset;
                int pblk = (r == 0) ? 0 : ((bank_evt[e0 + r - 1] >> 2) / intra_reset);
                if (blk != pblk) {
                    for (int j = 0; j < d_v; j++) dm[j] = 0.f;
                }
            }
        }
    }
}

extern "C" __global__ void fm_routed_reduce_bwd(const float* src_sl, float* dst, int N, int D, int topk,
                                                const int* ccount, int doc_tc) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long tot = (long)N * D;
    if (idx >= tot) return;
    long tok = idx / D;
    if (ccount != nullptr && (int)(tok % doc_tc) >= ccount[tok / doc_tc]) {
        dst[idx] = 0.f;
        return;
    }
    int j = (int)(idx % D);
    float sum = 0.f;
    for (int a = 0; a < topk; a++) sum += src_sl[(tok * topk + a) * D + j];
    dst[idx] = sum;
}

extern "C" __global__ void fm_ema_update(float* ema, const float* cur, float alpha, int G) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;
    ema[g] = (1.f - alpha) * ema[g] + alpha * cur[g];
}

// ================================================================ Fused single-kernel AdamW + shadow FP16 weights & GPU sum

// Single-kernel device-side AdamW: reads global squared grad norm from `sq_ptr[0]` on GPU (zero host sync),
// applies per-float4 weight decay from `decay_mask`, accumulates `norm` into `gn_acc[0]` (optional),
// and updates persistent FP16 shadow weights `p16` in-place (optional, eliminates weight casts in fp16 GEMMs).
extern "C" __global__ void adamw_fused(float* p, unsigned short* p16, const float* g, float* m, float* v,
                                       const unsigned int* decay_mask, const float* sq_ptr, float* gn_acc,
                                       long long n, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, float clip) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n4 = n >> 2;
    float norm = sqrtf(sq_ptr[0]);
    if (idx == 0 && gn_acc != nullptr) gn_acc[0] += norm;
    if (idx >= n4) return;
    float gscale = (clip > 0.f && norm > clip) ? (clip / norm) : 1.f;
    float ibc1 = 1.f / bc1, ibc2 = 1.f / bc2;
    float wdi = ((decay_mask[idx >> 5] >> (idx & 31)) & 1u) ? wd : 0.f;
    float4 pv = reinterpret_cast<float4*>(p)[idx];
    float4 gv = reinterpret_cast<const float4*>(g)[idx];
    float4 mv = reinterpret_cast<float4*>(m)[idx];
    float4 vv = reinterpret_cast<float4*>(v)[idx];
    adamw_elem(pv.x, gv.x, mv.x, vv.x, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    adamw_elem(pv.y, gv.y, mv.y, vv.y, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    adamw_elem(pv.z, gv.z, mv.z, vv.z, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    adamw_elem(pv.w, gv.w, mv.w, vv.w, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    reinterpret_cast<float4*>(p)[idx] = pv;
    reinterpret_cast<float4*>(m)[idx] = mv;
    reinterpret_cast<float4*>(v)[idx] = vv;
    if (p16 != nullptr) {
        uint2 out;
        out.x = pack_f16x2(pv.x, pv.y);
        out.y = pack_f16x2(pv.z, pv.w);
        reinterpret_cast<uint2*>(p16)[idx] = out;
    }
}

__device__ __forceinline__ void adamw_elem_sparse(float& p, float g, float& m, float& v, float lr, float b1, float b2,
                                                  float eps, float wd, float ibc1, float ibc2, float gscale) {
    if (g == 0.f) {
        if (wd != 0.f) p -= lr * wd * p;
        return;
    }
    adamw_elem(p, g, m, v, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
}

// Active-only sparse AdamW (N14): skips parameters whose gradient is identically zero (e.g., idle
// SlowMoE experts) so stale momentum `m` never coasts idle weights and `v` never decays while idle.
extern "C" __global__ void adamw_sparse_fused(float* p, unsigned short* p16, const float* g, float* m, float* v,
                                              const unsigned int* decay_mask, const float* sq_ptr, float* gn_acc,
                                              long long n, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, float clip) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n4 = n >> 2;
    float norm = sqrtf(sq_ptr[0]);
    if (idx == 0 && gn_acc != nullptr) gn_acc[0] += norm;
    if (idx >= n4) return;
    float wdi = ((decay_mask[idx >> 5] >> (idx & 31)) & 1u) ? wd : 0.f;
    float4 gv = reinterpret_cast<const float4*>(g)[idx];
    if (gv.x == 0.f && gv.y == 0.f && gv.z == 0.f && gv.w == 0.f && wdi == 0.f) return;
    float gscale = (clip > 0.f && norm > clip) ? (clip / norm) : 1.f;
    float ibc1 = 1.f / bc1, ibc2 = 1.f / bc2;
    float4 pv = reinterpret_cast<float4*>(p)[idx];
    float4 mv = reinterpret_cast<float4*>(m)[idx];
    float4 vv = reinterpret_cast<float4*>(v)[idx];
    adamw_elem_sparse(pv.x, gv.x, mv.x, vv.x, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.y, gv.y, mv.y, vv.y, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.z, gv.z, mv.z, vv.z, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.w, gv.w, mv.w, vv.w, lr, b1, b2, eps, wdi, ibc1, ibc2, gscale);
    reinterpret_cast<float4*>(p)[idx] = pv;
    reinterpret_cast<float4*>(m)[idx] = mv;
    reinterpret_cast<float4*>(v)[idx] = vv;
    if (p16 != nullptr) {
        uint2 out;
        out.x = pack_f16x2(pv.x, pv.y);
        out.y = pack_f16x2(pv.z, pv.w);
        reinterpret_cast<uint2*>(p16)[idx] = out;
    }
}

extern "C" __global__ void f32_to_f16_buf(const float* src, unsigned short* dst, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n4 = n >> 2;
    if (idx < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[idx];
        uint2 out;
        out.x = pack_f16x2(v.x, v.y);
        out.y = pack_f16x2(v.z, v.w);
        reinterpret_cast<uint2*>(dst)[idx] = out;
        return;
    }
    long long tail = (n4 << 2) + (idx - n4);
    if (tail < n) dst[tail] = (unsigned short)(pack_f16x2(src[tail], 0.f) & 0xffffu);
}

extern "C" __global__ void sum_f32(const float* x, long long n, float* out) {
    __shared__ float sh[32];
    float s = 0.f;
    long long n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
        float4 v = x4[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (blockIdx.x == 0 && threadIdx.x < (n & 3)) s += x[n4 * 4 + threadIdx.x];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        s = warp_sum(s);
        if (threadIdx.x == 0) atomicAdd(out, s);
    }
}

// ================================================================ N5 Consolidation (KL distillation, KV-cache decode, release)

// Soft-target KL distillation blended with optional hard CE:
//   L = (1 - alpha) * (1 / inv_temp^2) * KL(softmax(z_T * inv_temp) || softmax(z_S * inv_temp))
//     + alpha * CE(z_S, tgt)
// Targets < 0 are masked (zero loss, zero grad). If kl_thresh > 0 and raw KL < kl_thresh, the
// gradient is zeroed while loss[warp] still reports the unmasked value (surgical fact distillation).
// If grad_scale != 0, student_logits is overwritten in place with grad_scale * dL/d(student_logits).
// One warp per row (V <= 1024).
extern "C" __global__ void kl_distill(float* student_logits, const float* teacher_logits, const int* targets,
                                      float* loss, int N, int V, float alpha, float inv_temp, float grad_scale,
                                      float kl_thresh, float surp_thresh) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    float* zs = student_logits + (long)warp * V;
    const float* zt = teacher_logits + (long)warp * V;
    int tgt = targets[warp];
    if (tgt < 0) {
        if (lane == 0) loss[warp] = 0.f;
        if (grad_scale != 0.f) {
            __syncwarp();
            for (int i = lane; i < V; i += 32) zs[i] = 0.f;
        }
        return;
    }
    float mt = NEG_INF, ms = NEG_INF, ms1 = NEG_INF;
    for (int i = lane; i < V; i += 32) {
        float tv = zt[i] * inv_temp;
        float sv_raw = zs[i];
        float sv = sv_raw * inv_temp;
        mt = fmaxf(mt, tv);
        ms = fmaxf(ms, sv);
        ms1 = fmaxf(ms1, sv_raw);
    }
    mt = warp_max(mt);
    ms = warp_max(ms);
    ms1 = warp_max(ms1);
    float st = 0.f, ss = 0.f, ss1 = 0.f;
    for (int i = lane; i < V; i += 32) {
        st += __expf(zt[i] * inv_temp - mt);
        ss += __expf(zs[i] * inv_temp - ms);
        if (alpha > 0.f) ss1 += __expf(zs[i] - ms1);
    }
    st = warp_sum(st);
    ss = warp_sum(ss);
    float lse_t = mt + logf(st);
    float lse_s = ms + logf(ss);
    float lse_s1 = alpha > 0.f ? (ms1 + logf(warp_sum(ss1))) : lse_s;
    float temp = 1.f / inv_temp;
    float kl = 0.f;
    for (int i = lane; i < V; i += 32) {
        float lpt = zt[i] * inv_temp - lse_t;
        float lps = zs[i] * inv_temp - lse_s;
        float pt = __expf(lpt);
        kl += pt * (lpt - lps);
    }
    kl = warp_sum(kl);
    float z_tgt = (alpha > 0.f && lane == 0) ? zs[tgt] : 0.f;
    float ce_val = alpha > 0.f ? (lse_s1 - __shfl_sync(0xffffffffu, z_tgt, 0)) : 0.f;
    if (lane == 0) {
        float l_kl = temp * temp * kl;
        loss[warp] = (1.f - alpha) * l_kl + alpha * ce_val;
    }
    if (grad_scale != 0.f) {
        __syncwarp();
        if ((kl_thresh > 0.f && kl < kl_thresh) || (surp_thresh > 0.f && alpha > 0.f && ce_val < surp_thresh)) {
            for (int i = lane; i < V; i += 32) zs[i] = 0.f;
            return;
        }
        for (int i = lane; i < V; i += 32) {
            float pt = __expf(zt[i] * inv_temp - lse_t);
            float ps = __expf(zs[i] * inv_temp - lse_s);
            float g_kl = temp * (ps - pt);
            float g_ce = 0.f;
            if (alpha > 0.f) {
                float ps1 = (inv_temp == 1.f) ? ps : __expf(zs[i] - lse_s1);
                g_ce = ps1 - (i == tgt ? 1.f : 0.f);
            }
            zs[i] = grad_scale * ((1.f - alpha) * g_kl + alpha * g_ce);
        }
    }
}

// Single-token KV-cached RoPE + causal windowed attention for fast autoregressive decode.
// grid (H, B, 1), block (32, 1, 1). Supports even D <= 64 (D = 32 or 64).
// qkv: [B, 3*d], k_cache/v_cache: [B, T_max, d], o: [B, d].
extern "C" __global__ void attn_decode_step(const float* qkv, float* k_cache, float* v_cache, float* o,
                                            int B, int T_max, int pos, int H, int D, float rope_base, int window) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= H || b >= B) return;
    int d = H * D;
    int half = D >> 1;
    __shared__ float q_sh[64];
    const float* qb = qkv + (long)b * 3 * d + h * D;
    const float* kb = qb + d;
    const float* vb = kb + d;
    long cache_base = ((long)b * T_max + pos) * d + h * D;
    float* kdst = k_cache + cache_base;
    float* vdst = v_cache + cache_base;
    if (lane < half) {
        float freq = __expf((-2.0f * (float)lane / (float)D) * __logf(rope_base));
        float s, c;
        __sincosf((float)pos * freq, &s, &c);
        float aq = qb[lane], bq = qb[lane + half];
        q_sh[lane] = aq * c - bq * s;
        q_sh[lane + half] = aq * s + bq * c;
        float ak = kb[lane], bk = kb[lane + half];
        kdst[lane] = ak * c - bk * s;
        kdst[lane + half] = ak * s + bk * c;
    }
    for (int i = lane; i < D; i += 32) vdst[i] = vb[i];
    __syncwarp();

    float scale = rsqrtf((float)D);
    float m = NEG_INF;
    float l = 0.f;
    float acc0 = 0.f, acc1 = 0.f;
    int lo = pos - window;
    if (lo < 0) lo = 0;
    const float* kc_b = k_cache + (long)b * T_max * d + h * D;
    const float* vc_b = v_cache + (long)b * T_max * d + h * D;
    for (int j = lo; j <= pos; j++) {
        const float* kj = kc_b + (long)j * d;
        const float* vj = vc_b + (long)j * d;
        float dot = 0.f;
        if (lane < D) dot += q_sh[lane] * kj[lane];
        if (lane + 32 < D) dot += q_sh[lane + 32] * kj[lane + 32];
        float s = warp_sum(dot) * scale;
        float mn = fmaxf(m, s);
        float c_old = __expf(m - mn);
        float p = __expf(s - mn);
        l = l * c_old + p;
        m = mn;
        if (lane < D) acc0 = acc0 * c_old + p * vj[lane];
        if (lane + 32 < D) acc1 = acc1 * c_old + p * vj[lane + 32];
    }
    float inv_l = 1.f / l;
    float* ob = o + (long)b * d + h * D;
    if (lane < D) ob[lane] = acc0 * inv_l;
    if (lane + 32 < D) ob[lane + 32] = acc1 * inv_l;
}

// L2 anchor penalty gradient toward initial parameters p0: g[i] += lambda * (p[i] - p0[i]).
extern "C" __global__ void anchor_grad(const float* p, const float* p0, float* g, long long n, float lambda) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] += lambda * (p[i] - p0[i]);
}

// Decoupled post-AdamW anchor decay toward initial parameters p0 (N13):
//   p[i] -= scale * (p[i] - p0[i]), with optional in-place FP16 shadow sync `p16`.
// Avoids AdamW normalizing coupled L2 gradients on idle SlowMoE experts (`data_grad == 0`)
// into full-LR sign descent (`-lr * sign(p - p0)`).
extern "C" __global__ void anchor_decay(float* p, unsigned short* p16, const float* p0, long long n, float scale) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = p[i] - scale * (p[i] - p0[i]);
        p[i] = v;
        if (p16 != nullptr) p16[i] = (unsigned short)(pack_f16x2(v, 0.f) & 0xffffu);
    }
}

// Hard L_inf trust-region projection around initial parameters p0 (N14):
//   p[i] = clamp(p[i], p0[i] - delta, p0[i] + delta), with optional in-place FP16 shadow sync.
// Idle experts inside the ball experience 0% decay forever, while active experts stay bounded.
extern "C" __global__ void anchor_clip(float* p, unsigned short* p16, const float* p0, long long n, float delta) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float base = p0[i];
        float v = fminf(base + delta, fmaxf(base - delta, p[i]));
        p[i] = v;
        if (p16 != nullptr) p16[i] = (unsigned short)(pack_f16x2(v, 0.f) & 0xffffu);
    }
}

// In-place uniform scaling: x[i] *= s.
extern "C" __global__ void scale_buf(float* x, long long n, float s) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// Per-bank FastMem state scaling for selective release: m[g * bank_elems + e] *= bank_scales[g].
extern "C" __global__ void fm_scale_banks(float* m, const float* bank_scales, int G, int bank_elems) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)G * bank_elems;
    if (i >= tot) return;
    int g = (int)(i / bank_elems);
    m[i] *= bank_scales[g];
}

// ================================================================ N7 SlowMoE (Sparse Routed Slow FFN Experts)

// Count valid routed tokens per expert (topk_idx[i] < 0 for padded chunks).
extern "C" __global__ void moe_count(const int* topk_idx, int* counts, int NK) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NK) return;
    int e = topk_idx[i];
    if (e >= 0) atomicAdd(&counts[e], 1);
}

// Exclusive prefix sum over expert counts (E <= 256, single thread block of 1 thread).
extern "C" __global__ void moe_prefix_sum(const int* counts, int* offsets, int* cursor, int E) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int s = 0;
    for (int e = 0; e < E; e++) {
        offsets[e] = s;
        cursor[e] = s;
        s += counts[e];
    }
    offsets[E] = s;
}

// Assign each (token, slot) pair to its contiguous per-expert bucket position (-1 for padded).
extern "C" __global__ void moe_assign_pos(const int* topk_idx, int* cursor, int* pair_pos, int NK) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NK) return;
    int e = topk_idx[i];
    pair_pos[i] = (e >= 0) ? atomicAdd(&cursor[e], 1) : -1;
}

// Gather input rows h2[t] into contiguous expert buckets x_perm[pair_pos[t*K+a]].
extern "C" __global__ void moe_gather_rows(const float* h2, const int* pair_pos, float* x_perm, int N, int K, int d) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)N * K * d;
    if (idx >= tot) return;
    int c = (int)(idx % d);
    long long pair = idx / d;
    int p = pair_pos[pair];
    if (p < 0) return;
    long long t = pair / K;
    x_perm[(long long)p * d + c] = h2[t * d + c];
}

// Weighted residual combine: x_out[t, c] += scale * sum_a topk_w[t, a] * y_perm[pair_pos[t, a], c].
extern "C" __global__ void moe_combine_fwd(const float* y_perm, const int* pair_pos, const float* topk_w,
                                           float* x_out, int N, int K, int d, float scale) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)N * d;
    if (idx >= tot) return;
    int c = (int)(idx % d);
    long long t = idx / d;
    float s = 0.f;
    for (int a = 0; a < K; a++) {
        int p = pair_pos[t * K + a];
        if (p >= 0) s += topk_w[t * K + a] * y_perm[(long long)p * d + c];
    }
    x_out[idx] += scale * s;
}

// Backward of moe_combine_fwd: 1 warp per (token, slot) pair.
extern "C" __global__ void moe_combine_bwd(const float* dx_out, const float* y_perm, const int* pair_pos,
                                           const float* topk_w, float* dy_perm, float* dtopk_w, int N, int K, int d,
                                           float scale) {
    long long pair = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (pair >= (long long)N * K) return;
    int p = pair_pos[pair];
    if (p < 0) {
        if (lane == 0) dtopk_w[pair] = 0.f;
        return;
    }
    long long t = pair / K;
    float w = topk_w[pair] * scale;
    const float* dxr = dx_out + t * d;
    const float* yr = y_perm + (long long)p * d;
    float* dyr = dy_perm + (long long)p * d;
    float dot = 0.f;
    for (int c = lane; c < d; c += 32) {
        float dxv = dxr[c];
        float yv = yr[c];
        dyr[c] = w * dxv;
        dot += dxv * yv;
    }
    dot = warp_sum(dot);
    if (lane == 0) dtopk_w[pair] = dot * scale;
}

// Scatter-add expert input gradients dx_perm back into dh2[t, c] (zero atomics).
extern "C" __global__ void moe_scatter_bwd(const float* dx_perm, const int* pair_pos, float* dh2, int N, int K, int d) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)N * d;
    if (idx >= tot) return;
    int c = (int)(idx % d);
    long long t = idx / d;
    float s = 0.f;
    for (int a = 0; a < K; a++) {
        int p = pair_pos[t * K + a];
        if (p >= 0) s += dx_perm[(long long)p * d + c];
    }
    dh2[idx] += s;
}

// Strictly causal per-sequence EMA of chunk states h2[B, Tc, d] for topic-conditioned SlowMoE routing (N8):
//   s[b, 0] = h2[b, 0],  s[b, t] = (1 - lam) * s[b, t-1] + lam * h2[b, t]  for t < ccount[b], 0 for padding.
extern "C" __global__ void moe_topic_ema_fwd(const float* h2, float* s_out, const int* ccount,
                                             int B, int Tc, int d, float lam) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)B * d) return;
    int b = (int)(idx / d);
    int c = (int)(idx % d);
    int len = (ccount != nullptr) ? ccount[b] : Tc;
    if (len > Tc) len = Tc;
    float one_m = 1.f - lam;
    if (len > 0) {
        long long base = (long long)b * Tc * d + c;
        float acc = h2[base];
        s_out[base] = acc;
        for (int t = 1; t < len; t++) {
            long long pos = ((long long)b * Tc + t) * d + c;
            acc = one_m * acc + lam * h2[pos];
            s_out[pos] = acc;
        }
    }
    for (int t = (len > 0 ? len : 0); t < Tc; t++) {
        s_out[((long long)b * Tc + t) * d + c] = 0.f;
    }
}

// Exact reverse-mode backward of moe_topic_ema_fwd: accumulates into dh2[B, Tc, d].
extern "C" __global__ void moe_topic_ema_bwd(const float* ds, float* dh2, const int* ccount,
                                             int B, int Tc, int d, float lam) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)B * d) return;
    int b = (int)(idx / d);
    int c = (int)(idx % d);
    int len = (ccount != nullptr) ? ccount[b] : Tc;
    if (len > Tc) len = Tc;
    if (len <= 0) return;
    float one_m = 1.f - lam;
    float acc = 0.f;
    for (int t = len - 1; t >= 1; t--) {
        long long pos = ((long long)b * Tc + t) * d + c;
        acc = ds[pos] + one_m * acc;
        dh2[pos] += lam * acc;
    }
    long long pos0 = (long long)b * Tc * d + c;
    acc = ds[pos0] + one_m * acc;
    dh2[pos0] += acc;
}

// ================================================================ N17 Zero-Sync Grouped SlowMoE Kernels

// Prefix sum over expert counts + GPU 16-row tile schedule (zero DtoH sync).
// Emits at most E + (NK + 15) / 16 tiles into (tile_exp, tile_row0, tile_rows) and writes n_tiles[0].
extern "C" __global__ void moe_schedule(const int* counts, int* offsets, int* cursor,
                                        int* tile_exp, int* tile_row0, int* tile_rows, int* n_tiles, int E) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int s = 0;
    int nt = 0;
    for (int e = 0; e < E; e++) {
        int c = counts[e];
        offsets[e] = s;
        cursor[e] = s;
        for (int r = 0; r < c; r += 16) {
            tile_exp[nt] = e;
            tile_row0[nt] = s + r;
            tile_rows[nt] = (c - r < 16) ? (c - r) : 16;
            nt++;
        }
        s += c;
    }
    offsets[E] = s;
    n_tiles[0] = nt;
}

// GPU-side GELU forward reading tot_valid = offsets[E] directly from device memory (zero DtoH sync).
extern "C" __global__ void moe_gelu_fwd(const float* x, float* y, const int* tot_valid_ptr, int de) {
    long long tot = (long long)tot_valid_ptr[0] * de;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot) return;
    float v = x[i];
    float k = 0.7978845608f; // sqrt(2/pi)
    float u = k * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.f + tanhf(u));
}

// GPU-side GELU backward reading tot_valid = offsets[E] directly from device memory (zero DtoH sync).
extern "C" __global__ void moe_gelu_bwd(const float* x, float* dy, const int* tot_valid_ptr, int de) {
    long long tot = (long long)tot_valid_ptr[0] * de;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot) return;
    float v = x[i];
    float k = 0.7978845608f;
    float v2 = v * v;
    float u = k * (v + 0.044715f * v * v2);
    float th = tanhf(u);
    float sech2 = 1.f - th * th;
    float du = k * (1.f + 0.134145f * v2);
    dy[i] *= 0.5f * (1.f + th) + 0.5f * v * sech2 * du;
}

// ---- Strict FP32 zero-sync grouped SlowMoE GEMMs (16x32 output tile, BK=16, 128 threads = 8x16, 2x2 per thread)

// C[row0..+rows, N_out] = A[row0..+rows, K_in] @ W[e, K_in, N_out]
extern "C" __global__ void moe_grouped_nn_f32(const float* A, const float* W, float* C,
                                              const int* tile_exp, const int* tile_row0, const int* tile_rows,
                                              const int* n_tiles, int K_in, int N_out) {
    int tid = blockIdx.y;
    if (tid >= n_tiles[0]) return;
    int e = tile_exp[tid];
    int row0 = tile_row0[tid];
    int rows = tile_rows[tid];
    int col0 = blockIdx.x * 32;
    int ty = threadIdx.x >> 4; // 0..7 (2 rows each)
    int tx = threadIdx.x & 15; // 0..15 (2 cols each)
    __shared__ float sA[16][17];
    __shared__ float sB[16][33];
    const float* We = W + (long long)e * K_in * N_out;
    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    for (int k0 = 0; k0 < K_in; k0 += 16) {
        // Load sA[16][16] (128 threads -> 2 elements/thread)
        for (int s = 0; s < 2; s++) {
            int idx = threadIdx.x + s * 128;
            int r = idx >> 4, k = idx & 15;
            sA[r][k] = (r < rows && k0 + k < K_in) ? A[(long long)(row0 + r) * K_in + (k0 + k)] : 0.f;
        }
        // Load sB[16][32] (128 threads -> 4 elements/thread)
        for (int s = 0; s < 4; s++) {
            int idx = threadIdx.x + s * 128;
            int k = idx >> 5, n = idx & 31;
            sB[k][n] = (k0 + k < K_in && col0 + n < N_out) ? We[(long long)(k0 + k) * N_out + (col0 + n)] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float a0 = sA[ty][k], a1 = sA[ty + 8][k];
            float b0 = sB[k][tx], b1 = sB[k][tx + 16];
            c00 += a0 * b0; c01 += a0 * b1;
            c10 += a1 * b0; c11 += a1 * b1;
        }
        __syncthreads();
    }
    if (ty < rows) {
        if (col0 + tx < N_out) C[(long long)(row0 + ty) * N_out + col0 + tx] = c00;
        if (col0 + tx + 16 < N_out) C[(long long)(row0 + ty) * N_out + col0 + tx + 16] = c01;
    }
    if (ty + 8 < rows) {
        if (col0 + tx < N_out) C[(long long)(row0 + ty + 8) * N_out + col0 + tx] = c10;
        if (col0 + tx + 16 < N_out) C[(long long)(row0 + ty + 8) * N_out + col0 + tx + 16] = c11;
    }
}

// C[row0..+rows, N_out] = A[row0..+rows, K_in] @ W[e, N_out, K_in]^T
extern "C" __global__ void moe_grouped_nt_f32(const float* A, const float* W, float* C,
                                              const int* tile_exp, const int* tile_row0, const int* tile_rows,
                                              const int* n_tiles, int K_in, int N_out) {
    int tid = blockIdx.y;
    if (tid >= n_tiles[0]) return;
    int e = tile_exp[tid];
    int row0 = tile_row0[tid];
    int rows = tile_rows[tid];
    int col0 = blockIdx.x * 32;
    int ty = threadIdx.x >> 4;
    int tx = threadIdx.x & 15;
    __shared__ float sA[16][17];
    __shared__ float sB[32][17];
    const float* We = W + (long long)e * N_out * K_in;
    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    for (int k0 = 0; k0 < K_in; k0 += 16) {
        for (int s = 0; s < 2; s++) {
            int idx = threadIdx.x + s * 128;
            int r = idx >> 4, k = idx & 15;
            sA[r][k] = (r < rows && k0 + k < K_in) ? A[(long long)(row0 + r) * K_in + (k0 + k)] : 0.f;
        }
        for (int s = 0; s < 4; s++) {
            int idx = threadIdx.x + s * 128;
            int n = idx >> 4, k = idx & 15;
            sB[n][k] = (col0 + n < N_out && k0 + k < K_in) ? We[(long long)(col0 + n) * K_in + (k0 + k)] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float a0 = sA[ty][k], a1 = sA[ty + 8][k];
            float b0 = sB[tx][k], b1 = sB[tx + 16][k];
            c00 += a0 * b0; c01 += a0 * b1;
            c10 += a1 * b0; c11 += a1 * b1;
        }
        __syncthreads();
    }
    if (ty < rows) {
        if (col0 + tx < N_out) C[(long long)(row0 + ty) * N_out + col0 + tx] = c00;
        if (col0 + tx + 16 < N_out) C[(long long)(row0 + ty) * N_out + col0 + tx + 16] = c01;
    }
    if (ty + 8 < rows) {
        if (col0 + tx < N_out) C[(long long)(row0 + ty + 8) * N_out + col0 + tx] = c10;
        if (col0 + tx + 16 < N_out) C[(long long)(row0 + ty + 8) * N_out + col0 + tx + 16] = c11;
    }
}

// dW[e, M_out, N_out] = A[off..end, M_out]^T @ B[off..end, N_out]
extern "C" __global__ void moe_grouped_tn_f32(const float* A, const float* B, float* dW,
                                              const int* offsets, int M_out, int N_out) {
    int e = blockIdx.z;
    int off = offsets[e];
    int end = offsets[e + 1];
    if (off >= end) return;
    int m0 = blockIdx.y * 16;
    int n0 = blockIdx.x * 32;
    int ty = threadIdx.x >> 4;
    int tx = threadIdx.x & 15;
    __shared__ float sA[16][17];
    __shared__ float sB[16][33];
    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    for (int k0 = off; k0 < end; k0 += 16) {
        for (int s = 0; s < 2; s++) {
            int idx = threadIdx.x + s * 128;
            int k = idx >> 4, m = idx & 15;
            sA[m][k] = (k0 + k < end && m0 + m < M_out) ? A[(long long)(k0 + k) * M_out + (m0 + m)] : 0.f;
        }
        for (int s = 0; s < 4; s++) {
            int idx = threadIdx.x + s * 128;
            int k = idx >> 5, n = idx & 31;
            sB[k][n] = (k0 + k < end && n0 + n < N_out) ? B[(long long)(k0 + k) * N_out + (n0 + n)] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float a0 = sA[ty][k], a1 = sA[ty + 8][k];
            float b0 = sB[k][tx], b1 = sB[k][tx + 16];
            c00 += a0 * b0; c01 += a0 * b1;
            c10 += a1 * b0; c11 += a1 * b1;
        }
        __syncthreads();
    }
    float* dWe = dW + (long long)e * M_out * N_out;
    if (m0 + ty < M_out) {
        if (n0 + tx < N_out) dWe[(long long)(m0 + ty) * N_out + n0 + tx] = c00;
        if (n0 + tx + 16 < N_out) dWe[(long long)(m0 + ty) * N_out + n0 + tx + 16] = c01;
    }
    if (m0 + ty + 8 < M_out) {
        if (n0 + tx < N_out) dWe[(long long)(m0 + ty + 8) * N_out + n0 + tx] = c10;
        if (n0 + tx + 16 < N_out) dWe[(long long)(m0 + ty + 8) * N_out + n0 + tx + 16] = c11;
    }
}

// ---- FP16 Tensor Core zero-sync grouped SlowMoE GEMMs (sm_75+, mma.sync.m16n8k8, 16x64 tile, BK=32, 4 warps)

// C[row0..+rows, N_out] = A[row0..+rows, K_in] @ W16[e, K_in, N_out]
extern "C" __global__ void moe_grouped_nn_f16(const float* A, const unsigned short* W16, float* C,
                                              const int* tile_exp, const int* tile_row0, const int* tile_rows,
                                              const int* n_tiles, int K_in, int N_out) {
    int tid = blockIdx.y;
    if (tid >= n_tiles[0]) return;
    int e = tile_exp[tid];
    int row0 = tile_row0[tid];
    int rows = tile_rows[tid];
    int col0 = blockIdx.x * 64;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int q = lane & 3;
    __shared__ unsigned short sA[16][34];
    __shared__ unsigned short sB[32][66];
    const unsigned short* We = W16 + (long long)e * K_in * N_out;
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < K_in; k0 += 32) {
        // Load sA[16][32] (128 threads -> 4 elements/thread)
        for (int s = 0; s < 4; s++) {
            int idx = threadIdx.x + s * 128;
            int r = idx >> 5, k = idx & 31;
            float v = (r < rows && k0 + k < K_in) ? A[(long long)(row0 + r) * K_in + (k0 + k)] : 0.f;
            sA[r][k] = pack_f16(v);
        }
        // Load sB[32][64] directly from FP16 shadow (128 threads -> 16 halfs/thread, coalesced)
        for (int s = 0; s < 16; s++) {
            int idx = threadIdx.x + s * 128;
            int k = idx >> 6, n = idx & 63;
            sB[k][n] = (k0 + k < K_in && col0 + n < N_out) ? We[(long long)(k0 + k) * N_out + (col0 + n)] : 0;
        }
        __syncthreads();
        int wn = warp * 16;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            unsigned a[2];
            a[0] = *reinterpret_cast<const unsigned*>(&sA[g][kk + 2 * q]);
            a[1] = *reinterpret_cast<const unsigned*>(&sA[g + 8][kk + 2 * q]);
            int k2 = kk + 2 * q;
            unsigned b0 = (unsigned)sB[k2][wn + g] | ((unsigned)sB[k2 + 1][wn + g] << 16);
            unsigned b1 = (unsigned)sB[k2][wn + 8 + g] | ((unsigned)sB[k2 + 1][wn + 8 + g] << 16);
            mma_f16(c0, a, b0);
            mma_f16(c1, a, b1);
        }
        __syncthreads();
    }
    int cbase = col0 + warp * 16 + 2 * q;
    if (g < rows) {
        long long rb = (long long)(row0 + g) * N_out;
        if (cbase < N_out) C[rb + cbase] = c0[0];
        if (cbase + 1 < N_out) C[rb + cbase + 1] = c0[1];
        if (cbase + 8 < N_out) C[rb + cbase + 8] = c1[0];
        if (cbase + 9 < N_out) C[rb + cbase + 9] = c1[1];
    }
    if (g + 8 < rows) {
        long long rb = (long long)(row0 + g + 8) * N_out;
        if (cbase < N_out) C[rb + cbase] = c0[2];
        if (cbase + 1 < N_out) C[rb + cbase + 1] = c0[3];
        if (cbase + 8 < N_out) C[rb + cbase + 8] = c1[2];
        if (cbase + 9 < N_out) C[rb + cbase + 9] = c1[3];
    }
}

// C[row0..+rows, N_out] = A[row0..+rows, K_in] @ W16[e, N_out, K_in]^T (with 512x grad scaling for FP16 safety)
extern "C" __global__ void moe_grouped_nt_f16(const float* A, const unsigned short* W16, float* C,
                                              const int* tile_exp, const int* tile_row0, const int* tile_rows,
                                              const int* n_tiles, int K_in, int N_out) {
    int tid = blockIdx.y;
    if (tid >= n_tiles[0]) return;
    int e = tile_exp[tid];
    int row0 = tile_row0[tid];
    int rows = tile_rows[tid];
    int col0 = blockIdx.x * 64;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int q = lane & 3;
    __shared__ unsigned short sA[16][34];
    __shared__ unsigned short sB[64][34];
    const unsigned short* We = W16 + (long long)e * N_out * K_in;
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    const float sc = 512.f;
    const float inv_sc = 1.f / 512.f;
    for (int k0 = 0; k0 < K_in; k0 += 32) {
        for (int s = 0; s < 4; s++) {
            int idx = threadIdx.x + s * 128;
            int r = idx >> 5, k = idx & 31;
            float v = (r < rows && k0 + k < K_in) ? A[(long long)(row0 + r) * K_in + (k0 + k)] * sc : 0.f;
            sA[r][k] = pack_f16(v);
        }
        // Load sB[64][32] = W16[e, col0..+64, k0..+32] (100% coalesced!)
        for (int s = 0; s < 16; s++) {
            int idx = threadIdx.x + s * 128;
            int n = idx >> 5, k = idx & 31;
            sB[n][k] = (col0 + n < N_out && k0 + k < K_in) ? We[(long long)(col0 + n) * K_in + (k0 + k)] : 0;
        }
        __syncthreads();
        int wn = warp * 16;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            unsigned a[2];
            a[0] = *reinterpret_cast<const unsigned*>(&sA[g][kk + 2 * q]);
            a[1] = *reinterpret_cast<const unsigned*>(&sA[g + 8][kk + 2 * q]);
            unsigned b0 = *reinterpret_cast<const unsigned*>(&sB[wn + g][kk + 2 * q]);
            unsigned b1 = *reinterpret_cast<const unsigned*>(&sB[wn + 8 + g][kk + 2 * q]);
            mma_f16(c0, a, b0);
            mma_f16(c1, a, b1);
        }
        __syncthreads();
    }
    int cbase = col0 + warp * 16 + 2 * q;
    if (g < rows) {
        long long rb = (long long)(row0 + g) * N_out;
        if (cbase < N_out) C[rb + cbase] = c0[0] * inv_sc;
        if (cbase + 1 < N_out) C[rb + cbase + 1] = c0[1] * inv_sc;
        if (cbase + 8 < N_out) C[rb + cbase + 8] = c1[0] * inv_sc;
        if (cbase + 9 < N_out) C[rb + cbase + 9] = c1[1] * inv_sc;
    }
    if (g + 8 < rows) {
        long long rb = (long long)(row0 + g + 8) * N_out;
        if (cbase < N_out) C[rb + cbase] = c0[2] * inv_sc;
        if (cbase + 1 < N_out) C[rb + cbase + 1] = c0[3] * inv_sc;
        if (cbase + 8 < N_out) C[rb + cbase + 8] = c1[2] * inv_sc;
        if (cbase + 9 < N_out) C[rb + cbase + 9] = c1[3] * inv_sc;
    }
}

// dW[e, M_out, N_out] = A[off..end, M_out]^T @ B[off..end, N_out] (B is 512x-scaled grad)
extern "C" __global__ void moe_grouped_tn_f16(const float* A, const float* B, float* dW,
                                              const int* offsets, int M_out, int N_out) {
    int e = blockIdx.z;
    int off = offsets[e];
    int end = offsets[e + 1];
    if (off >= end) return;
    int m0 = blockIdx.y * 16;
    int n0 = blockIdx.x * 64;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int q = lane & 3;
    __shared__ unsigned short sA[16][34];
    __shared__ unsigned short sB[32][66];
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    const float sc = 512.f;
    const float inv_sc = 1.f / 512.f;
    for (int k0 = off; k0 < end; k0 += 32) {
        // Load A[k0..+32, m0..+16] transposed into sA[16][32]
        for (int s = 0; s < 4; s++) {
            int idx = threadIdx.x + s * 128;
            int k = idx >> 4, m = idx & 15;
            float v = (k0 + k < end && m0 + m < M_out) ? A[(long long)(k0 + k) * M_out + (m0 + m)] : 0.f;
            sA[m][k] = pack_f16(v);
        }
        // Load B[k0..+32, n0..+64] scaled into sB[32][64]
        for (int s = 0; s < 16; s++) {
            int idx = threadIdx.x + s * 128;
            int k = idx >> 6, n = idx & 63;
            float v = (k0 + k < end && n0 + n < N_out) ? B[(long long)(k0 + k) * N_out + (n0 + n)] * sc : 0.f;
            sB[k][n] = pack_f16(v);
        }
        __syncthreads();
        int wn = warp * 16;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            unsigned a[2];
            a[0] = *reinterpret_cast<const unsigned*>(&sA[g][kk + 2 * q]);
            a[1] = *reinterpret_cast<const unsigned*>(&sA[g + 8][kk + 2 * q]);
            int k2 = kk + 2 * q;
            unsigned b0 = (unsigned)sB[k2][wn + g] | ((unsigned)sB[k2 + 1][wn + g] << 16);
            unsigned b1 = (unsigned)sB[k2][wn + 8 + g] | ((unsigned)sB[k2 + 1][wn + 8 + g] << 16);
            mma_f16(c0, a, b0);
            mma_f16(c1, a, b1);
        }
        __syncthreads();
    }
    float* dWe = dW + (long long)e * M_out * N_out;
    int cbase = n0 + warp * 16 + 2 * q;
    if (m0 + g < M_out) {
        long long rb = (long long)(m0 + g) * N_out;
        if (cbase < N_out) dWe[rb + cbase] = c0[0] * inv_sc;
        if (cbase + 1 < N_out) dWe[rb + cbase + 1] = c0[1] * inv_sc;
        if (cbase + 8 < N_out) dWe[rb + cbase + 8] = c1[0] * inv_sc;
        if (cbase + 9 < N_out) dWe[rb + cbase + 9] = c1[1] * inv_sc;
    }
    if (m0 + g + 8 < M_out) {
        long long rb = (long long)(m0 + g + 8) * N_out;
        if (cbase < N_out) dWe[rb + cbase] = c0[2] * inv_sc;
        if (cbase + 1 < N_out) dWe[rb + cbase + 1] = c0[3] * inv_sc;
        if (cbase + 8 < N_out) dWe[rb + cbase + 8] = c1[2] * inv_sc;
        if (cbase + 9 < N_out) dWe[rb + cbase + 9] = c1[3] * inv_sc;
    }
}

// ================================================================ N17 B-det O(L) KV-Cached Autoregressive Decode

// Single-token KV-cached RoPE + causal windowed attention for variable per-sequence cache slots/positions.
// grid (H, n_act, 1), block (32, 1, 1). Supports even D <= 64 (D = 32 or 64).
// qkv: [n_act, 3*d], k_cache/v_cache: [B_max, T_max, d], o: [n_act, d].
extern "C" __global__ void attn_decode_step_var(const float* qkv, float* k_cache, float* v_cache, float* o,
                                                const int* seq_ids, const int* pos_arr,
                                                int n_act, int T_max, int H, int D, float rope_base, int window) {
    int h = blockIdx.x;
    int idx = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= H || idx >= n_act) return;
    int b_slot = seq_ids[idx];
    int pos = pos_arr[idx];
    int d = H * D;
    int half = D >> 1;
    __shared__ float q_sh[64];
    const float* qb = qkv + (long)idx * 3 * d + h * D;
    const float* kb = qb + d;
    const float* vb = kb + d;
    long cache_base = ((long)b_slot * T_max + pos) * d + h * D;
    float* kdst = k_cache + cache_base;
    float* vdst = v_cache + cache_base;
    if (lane < half) {
        float freq = __expf((-2.0f * (float)lane / (float)D) * __logf(rope_base));
        float s, c;
        __sincosf((float)pos * freq, &s, &c);
        float aq = qb[lane], bq = qb[lane + half];
        q_sh[lane] = aq * c - bq * s;
        q_sh[lane + half] = aq * s + bq * c;
        float ak = kb[lane], bk = kb[lane + half];
        kdst[lane] = ak * c - bk * s;
        kdst[lane + half] = ak * s + bk * c;
    }
    for (int i = lane; i < D; i += 32) vdst[i] = vb[i];
    __syncwarp();

    float scale = rsqrtf((float)D);
    float m = NEG_INF;
    float l = 0.f;
    float acc0 = 0.f, acc1 = 0.f;
    int lo = pos - window;
    if (lo < 0) lo = 0;
    const float* kc_b = k_cache + (long)b_slot * T_max * d + h * D;
    const float* vc_b = v_cache + (long)b_slot * T_max * d + h * D;
    for (int j = lo; j <= pos; j++) {
        const float* kj = kc_b + (long)j * d;
        const float* vj = vc_b + (long)j * d;
        float dot = 0.f;
        if (lane < D) dot += q_sh[lane] * kj[lane];
        if (lane + 32 < D) dot += q_sh[lane + 32] * kj[lane + 32];
        float s = warp_sum(dot) * scale;
        float mn = fmaxf(m, s);
        float c_old = __expf(m - mn);
        float p = __expf(s - mn);
        l = l * c_old + p;
        m = mn;
        if (lane < D) acc0 = acc0 * c_old + p * vj[lane];
        if (lane + 32 < D) acc1 = acc1 * c_old + p * vj[lane + 32];
    }
    float inv_l = 1.f / l;
    float* ob = o + (long)idx * d + h * D;
    if (lane < D) ob[lane] = acc0 * inv_l;
    if (lane + 32 < D) ob[lane + 32] = acc1 * inv_l;
}

// Per-byte B-det boundary routing step for KV-cached decoding.
// Grid (B, 1, 1), Block (32, 1, 1) â€” one warp per sequence.
extern "C" __global__ void bdet_route_step(const float* qr, const float* kr, float* k_prev,
                                           float* p_step, int* bnd_step, int* cpos_step,
                                           int* ccount, int* run_len, const float* utf8_bias,
                                           const int* tok_cur, int* tok_prev,
                                           int B, int pos, int d, int n_max) {
    int b = blockIdx.x;
    int lane = threadIdx.x;
    if (b >= B) return;
    const float* qrow = qr + (long)b * d;
    const float* krow = kr + (long)b * d;
    float* kprow = k_prev + (long)b * d;
    float p = 1.f;
    if (pos > 0) {
        float qk = 0.f, qq = 0.f, kk = 0.f;
        for (int i = lane; i < d; i += 32) {
            float qv = qrow[i];
            float kv = kprow[i];
            qk += qv * kv;
            qq += qv * qv;
            kk += kv * kv;
        }
        qk = warp_sum(qk); qq = warp_sum(qq); kk = warp_sum(kk);
        p = 0.5f * (1.f - qk * rsqrtf(qq * kk + 1e-12f));
        if (lane == 0 && utf8_bias && tok_cur && tok_prev) {
            int c0 = utf8_route_class(tok_prev[b]);
            int c1 = utf8_route_class(tok_cur[b]);
            if (c0 > 2 || c1 > 2) {
                float db = utf8_bias[c0 * 16 + c1];
                if (db != 0.f) {
                    float pb = fminf(fmaxf(p, 1e-4f), 1.f - 1e-4f);
                    p = 1.f / (1.f + __expf(-(logf(pb / (1.f - pb)) + db)));
                }
            }
        }
    }
    for (int i = lane; i < d; i += 32) kprow[i] = krow[i];
    if (lane == 0) {
        if (tok_prev && tok_cur) tok_prev[b] = tok_cur[b];
        p_step[b] = p;
        int cc = (pos == 0) ? 0 : ccount[b];
        int rl = (pos == 0) ? 0 : run_len[b];
        int s = (pos == 0) || (p >= 0.5f) || (rl >= n_max);
        bnd_step[b] = s;
        if (s) {
            cpos_step[b] = cc;
            ccount[b] = cc + 1;
            run_len[b] = 1;
        } else {
            cpos_step[b] = cc - 1;
            ccount[b] = cc;
            run_len[b] = rl + 1;
        }
    }
}

// Compact active sequences (bnd_step[b] == 1) into (act_seq, act_cpos, act_p) and write n_act[0].
extern "C" __global__ void bdet_pack_active(const int* bnd_step, const int* cpos_step, const float* p_step,
                                            int* act_seq, int* act_cpos, float* act_p, int* n_act, int B) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int k = 0;
    for (int b = 0; b < B; b++) {
        if (bnd_step[b]) {
            act_seq[k] = b;
            act_cpos[k] = cpos_step[b];
            act_p[k] = p_step[b];
            k++;
        }
    }
    n_act[0] = k;
}

// Gather active encoder rows: dst[i, f] = src[act_seq[i], f] for i in 0..n_act-1.
extern "C" __global__ void bdet_gather_act(const float* src, const int* act_seq, float* dst, int n_act, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n_act * d) return;
    int i = (int)(idx / d), f = (int)(idx % d);
    dst[idx] = src[(long)act_seq[i] * d + f];
}

// N45b Streaming causal segment pooling (plain or gated) for active sequences in KV-cached decode:
// At pos == 0: dst[i, f] = h[b, f].
// At pos > 0: m = (pool_sum[b, f] + h[b, f]) / (pool_cnt[b] + 1);
//   if gate != nullptr: dst[i, f] = sigmoid(gate[f]) * m + (1 - sigmoid(gate[f])) * h[b, f]
//   else:               dst[i, f] = m
extern "C" __global__ void bdet_pool_gather_act(const float* h, const int* act_seq, const float* pool_sum,
                                                const int* pool_cnt, const float* gate, float* dst,
                                                int n_act, int pos, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n_act * d) return;
    int i = (int)(idx / d), f = (int)(idx % d);
    int b = act_seq[i];
    long off = (long)b * d + f;
    float hb = h[off];
    if (pos == 0) {
        dst[idx] = hb;
        return;
    }
    float m = (pool_sum[off] + hb) / (float)(pool_cnt[b] + 1);
    if (gate != nullptr) {
        float a = 1.f / (1.f + expf(-gate[f]));
        dst[idx] = a * m + (1.f - a) * hb;
    } else {
        dst[idx] = m;
    }
}

// N45b Update streaming causal segment pool accumulators after bdet_pool_gather_act:
// Resets (pool_sum[b], pool_cnt[b]) to 0 on pos == 0 or boundary; otherwise accumulates h[b].
extern "C" __global__ void bdet_pool_update_step(const float* h, const int* bnd_step, float* pool_sum,
                                                 int* pool_cnt, int B, int pos, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * d) return;
    int b = (int)(idx / d), f = (int)(idx % d);
    if (pos == 0 || bnd_step[b] != 0) {
        pool_sum[idx] = 0.f;
        if (f == 0) pool_cnt[b] = 0;
    } else {
        pool_sum[idx] += h[idx];
        if (f == 0) pool_cnt[b] += 1;
    }
}

// Incremental chunk EMA update for active sequences:
//   z_prev[act_seq[i]] = P * main_out[i] + (1 - P) * (cpos == 0 ? 0 : z_prev[act_seq[i]]).
extern "C" __global__ void bdet_ema_step(const float* main_out, const int* act_seq, const int* act_cpos,
                                         const float* act_p, float* z_prev, int n_act, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n_act * d) return;
    int i = (int)(idx / d), f = (int)(idx % d);
    int b = act_seq[i];
    int cpos = act_cpos[i];
    float P = act_p[i];
    long off = (long)b * d + f;
    float prev = (cpos == 0) ? 0.f : z_prev[off];
    z_prev[off] = P * main_out[idx] + (1.f - P) * prev;
}

// Incremental dechunk: dec_in[b, f] = h[b, f] + z_prev[b, f].
extern "C" __global__ void bdet_dechunk_step(const float* h, const float* z_prev, float* dec_in, int B, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * d) return;
    dec_in[idx] = h[idx] + z_prev[idx];
}

// N47 L2 B-det KV-decode helpers (operating on `n_act` active L1 sequences `act_seq_in[0..n_act]`):
// One warp per active L1 sequence `i in 0..n_act`.
extern "C" __global__ void bdet_route_step_var(const float* qr, const float* kr, float* k_prev,
                                               const int* act_seq_in, const int* act_cpos_in,
                                               float* p_step, int* bnd_step, int* cpos_step,
                                               int* ccount, int* run_len, int n_act, int d, int n_max) {
    int i = blockIdx.x;
    int lane = threadIdx.x;
    if (i >= n_act) return;
    int b = act_seq_in[i];
    int pos1 = act_cpos_in[i];
    const float* q = qr + (long)i * d;
    const float* k_cur = kr + (long)i * d;
    float* kp = k_prev + (long)b * d;
    float p = 1.f;
    if (pos1 > 0) {
        float dot = 0.f, nq = 0.f, nk = 0.f;
        for (int f = lane; f < d; f += 32) {
            float qv = q[f], kv = kp[f];
            dot += qv * kv;
            nq += qv * qv;
            nk += kv * kv;
        }
        dot = warp_sum(dot);
        nq = warp_sum(nq);
        nk = warp_sum(nk);
        float denom = sqrtf(nq * nk);
        float cosv = denom > 1e-12f ? dot / denom : 0.f;
        p = 0.5f * (1.f - cosv);
        if (p < 0.f) p = 0.f;
        if (p > 1.f) p = 1.f;
    }
    for (int f = lane; f < d; f += 32) kp[f] = k_cur[f];
    if (lane == 0) {
        int r = (pos1 == 0) ? 0 : run_len[b];
        int cc = (pos1 == 0) ? 0 : ccount[b];
        int is_bnd = (pos1 == 0) || (p >= 0.5f) || (r >= n_max);
        p_step[i] = p;
        bnd_step[i] = is_bnd;
        if (is_bnd) {
            cpos_step[i] = cc;
            ccount[b] = cc + 1;
            run_len[b] = 1;
        } else {
            cpos_step[i] = cc - 1;
            run_len[b] = r + 1;
        }
    }
}

extern "C" __global__ void bdet_pack_active_var(const int* act_seq_in, const int* act_cpos_in,
                                                const int* bnd_step, const int* cpos_step, const float* p_step,
                                                int* act_seq2, int* act_idx2, int* act_cpos2, float* act_p2,
                                                int* act_pos1, int* n_act2, int n_act) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int k = 0;
    for (int i = 0; i < n_act; i++) {
        if (bnd_step[i]) {
            act_seq2[k] = act_seq_in[i];
            act_idx2[k] = i;
            act_cpos2[k] = cpos_step[i];
            act_p2[k] = p_step[i];
            act_pos1[k] = act_cpos_in[i];
            k++;
        }
    }
    n_act2[0] = k;
}

extern "C" __global__ void bdet_pool_gather_act_var(const float* h_in, const int* act_seq2, const int* act_idx2,
                                                    const int* act_pos1, const float* pool_sum, const int* pool_cnt,
                                                    const float* gate, float* dst, int n_act2, int d, int do_pool) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n_act2 * d) return;
    int k = (int)(idx / d), f = (int)(idx % d);
    int b = act_seq2[k];
    int i = act_idx2[k];
    int pos1 = act_pos1[k];
    float hb = h_in[(long)i * d + f];
    if (!do_pool || pos1 == 0) {
        dst[idx] = hb;
        return;
    }
    long off = (long)b * d + f;
    float m = (pool_sum[off] + hb) / (float)(pool_cnt[b] + 1);
    if (gate != nullptr) {
        float a = 1.f / (1.f + expf(-gate[f]));
        dst[idx] = a * m + (1.f - a) * hb;
    } else {
        dst[idx] = m;
    }
}

extern "C" __global__ void bdet_pool_update_step_var(const float* h_in, const int* act_seq_in, const int* act_cpos_in,
                                                     const int* bnd_step, float* pool_sum, int* pool_cnt,
                                                     int n_act, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n_act * d) return;
    int i = (int)(idx / d), f = (int)(idx % d);
    int b = act_seq_in[i];
    long off = (long)b * d + f;
    if (act_cpos_in[i] == 0 || bnd_step[i] != 0) {
        pool_sum[off] = 0.f;
        if (f == 0) pool_cnt[b] = 0;
    } else {
        pool_sum[off] += h_in[idx];
        if (f == 0) pool_cnt[b] += 1;
    }
}

extern "C" __global__ void bdet_dechunk_step_var(const float* h_in, const int* act_seq_in, const float* z_prev,
                                                 float* dec_in, int n_act, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n_act * d) return;
    int i = (int)(idx / d), f = (int)(idx % d);
    int b = act_seq_in[i];
    dec_in[idx] = h_in[idx] + z_prev[(long)b * d + f];
}

// N47 L2 UTF-8 byte-lead signature EMA over L2 super-chunks (maps cstart2 -> cstart1 -> raw bytes).
extern "C" __global__ void addon_byte_sig_chunks_l2(const int* inputs, const int* cstart1, const int* cstart2,
                                                    const int* ccount2, float* sig_out,
                                                    int B, int T, int Tc1, int Tc2, float lam) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= B || tid >= 16) return;
    int K2 = ccount2[b];
    const int* inp = inputs + (long)b * T;
    const int* cs1 = cstart1 + (long)b * T;
    const int* cs2 = cstart2 + (long)b * Tc1;
    __shared__ float s[16];
    s[tid] = 0.f;
    __syncthreads();
    int t_prev = 0;
    for (int j2 = 0; j2 < K2; j2++) {
        int t_end = cs1[cs2[j2]];
        if (tid == 0) {
            for (int t = t_prev; t <= t_end; t++) {
                int v = inp[t];
                int bin = -1;
                if (v >= 0 && v < 128) bin = (v < 64) ? 0 : 1;
                else if (v >= 192 && v < 256) bin = 2 + ((v - 192) >> 2);
                if (bin >= 0) {
                    if (bin > 15) bin = 15;
                    for (int k = 0; k < 16; k++) s[k] *= (1.f - lam);
                    s[bin] += lam;
                }
            }
        }
        __syncthreads();
        t_prev = t_end + 1;
        float val = s[tid];
        float sq = val * val;
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFu, sq, off);
        float inv = (sq > 1e-12f) ? rsqrtf(sq) : 0.f;
        sig_out[((long)b * Tc2 + j2) * 16 + tid] = val * inv;
    }
    for (int j2 = K2; j2 < Tc2; j2++) {
        sig_out[((long)b * Tc2 + j2) * 16 + tid] = 0.f;
    }
}

// Incremental causal per-sequence topic-EMA update for KV-cached SlowMoE decode step.
extern "C" __global__ void moe_topic_ema_step(const float* h2, float* s_state, float* s_out,
                                              const int* act_seq, const int* act_cpos, int n_act, int d, float lam) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n_act * d) return;
    int i = (int)(idx / d), c = (int)(idx % d);
    int b = act_seq[i];
    int cpos = act_cpos[i];
    float v = h2[idx];
    long soff = (long)b * d + c;
    float s = (cpos == 0) ? v : (1.f - lam) * s_state[soff] + lam * v;
    s_state[soff] = s;
    s_out[idx] = s;
}

// N46c Parallel KV-cache prefill helpers: copy RoPE-rotated K/V from [B_chunk, T_src, 3*d] into [B_max, T_max, d] at batch offset b_off.
extern "C" __global__ void kv_prefill_copy(const float* qkv, float* k_cache, float* v_cache,
                                           int B_chunk, int b_off, int T_src, int T_max, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B_chunk * T_src * d;
    if (idx >= total) return;
    int f = (int)(idx % d);
    long bt = idx / d;
    int b = (int)(bt / T_src);
    int t = (int)(bt % T_src);
    long src = ((long)b * T_src + t) * (3 * d) + f;
    long dst = ((long)(b_off + b) * T_max + t) * d + f;
    k_cache[dst] = qkv[src + d];
    v_cache[dst] = qkv[src + 2 * d];
}

// N46c Populate B-det KvCache incremental routing, EMA, and segment-pooling state at end of parallel prefix [0..T_pfx-1].
// Grid (B_chunk, 1, 1), Block (256, 1, 1).
extern "C" __global__ void bdet_prefill_kv_state(const float* kr, const float* zs, const float* h,
                                                 const int* cstart, const int* ccount, const int* inputs,
                                                 float* k_prev, float* z_prev, int* kv_ccount, int* kv_run_len,
                                                 int* kv_tok_prev, float* pool_sum, int* pool_cnt,
                                                 int B_chunk, int b_off, int T_pfx, int Tc, int d, int do_pool) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= B_chunk) return;
    int b_dst = b_off + b;
    int cc = ccount[b];
    int last_c = (cc > 0) ? (cc - 1) : 0;
    int last_cs = cstart[(long)b * T_pfx + last_c];
    int tail_cnt = (T_pfx - 1) - last_cs;
    if (tail_cnt < 0) tail_cnt = 0;
    if (tid == 0) {
        kv_ccount[b_dst] = cc;
        kv_run_len[b_dst] = T_pfx - last_cs;
        kv_tok_prev[b_dst] = inputs[(long)b * T_pfx + (T_pfx - 1)];
        if (do_pool) pool_cnt[b_dst] = tail_cnt;
    }
    long kr_base = ((long)b * T_pfx + (T_pfx - 1)) * d;
    long zs_base = ((long)b * Tc + last_c) * d;
    long dst_base = (long)b_dst * d;
    for (int f = tid; f < d; f += blockDim.x) {
        k_prev[dst_base + f] = kr[kr_base + f];
        z_prev[dst_base + f] = zs[zs_base + f];
        if (do_pool) {
            float ps = 0.f;
            for (int t = last_cs + 1; t < T_pfx; t++) {
                ps += h[((long)b * T_pfx + t) * d + f];
            }
            pool_sum[dst_base + f] = ps;
        }
    }
}

// N46c Extract each sequence's final valid chunk topic-EMA vector into kv.s_topic[l] at batch offset b_off.
extern "C" __global__ void moe_topic_ema_last(const float* s_topic, const int* ccount, float* kv_s_topic,
                                              int B_chunk, int b_off, int Tc, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B_chunk * d) return;
    int b = (int)(idx / d);
    int f = (int)(idx % d);
    int last_c = ccount[b] - 1;
    if (last_c < 0) last_c = 0;
    kv_s_topic[(long)(b_off + b) * d + f] = s_topic[((long)b * Tc + last_c) * d + f];
}

// ================================================================ N19 Per-Expert Cumulative-Displacement Stiffness

// One block (256 threads) per SlowMoE expert e in [0, E): computes RMS displacement from Î¸_0 across
// (w1, w2) and outputs an EWC-lite per-expert LR multiplier (N19/N20):
//   r_e = rms_e / ref_scale, d_e = max(0, r_e - thresh)
//   stiff_scale[e] = 1 / (1 + stiff * d_e^power)
// Experts with r_e <= thresh stay at 1.0 (full plasticity); specialized experts stiffen smoothly.
extern "C" __global__ void moe_expert_stiffness(const float* p_w1, const float* p0_w1,
                                                const float* p_w2, const float* p0_w2,
                                                float* stiff_scale, int E, int n_w1, int n_w2,
                                                float stiff, float inv_ref, float thresh, float power,
                                                float unstiff) {
    int e = blockIdx.x;
    if (e >= E) return;
    int tid = threadIdx.x;
    __shared__ float sh[8];
    float ss = 0.f;
    if ((n_w1 & 3) == 0 && (n_w2 & 3) == 0) {
        int n4_1 = n_w1 >> 2;
        const float4* pw1 = reinterpret_cast<const float4*>(p_w1 + (long long)e * n_w1);
        const float4* b01 = reinterpret_cast<const float4*>(p0_w1 + (long long)e * n_w1);
        for (int i = tid; i < n4_1; i += blockDim.x) {
            float4 a = pw1[i], b = b01[i];
            float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z, dw = a.w - b.w;
            ss += dx * dx + dy * dy + dz * dz + dw * dw;
        }
        int n4_2 = n_w2 >> 2;
        const float4* pw2 = reinterpret_cast<const float4*>(p_w2 + (long long)e * n_w2);
        const float4* b02 = reinterpret_cast<const float4*>(p0_w2 + (long long)e * n_w2);
        for (int i = tid; i < n4_2; i += blockDim.x) {
            float4 a = pw2[i], b = b02[i];
            float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z, dw = a.w - b.w;
            ss += dx * dx + dy * dy + dz * dz + dw * dw;
        }
    } else {
        long long base1 = (long long)e * n_w1;
        for (int i = tid; i < n_w1; i += blockDim.x) {
            float d = p_w1[base1 + i] - p0_w1[base1 + i];
            ss += d * d;
        }
        long long base2 = (long long)e * n_w2;
        for (int i = tid; i < n_w2; i += blockDim.x) {
            float d = p_w2[base2 + i] - p0_w2[base2 + i];
            ss += d * d;
        }
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) sh[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float tot = sh[tid];
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor_sync(0xffu, tot, off);
        if (tid == 0) {
            float rms = sqrtf(tot / (float)(n_w1 + n_w2));
            float r = rms * inv_ref;
            float d = r - thresh;
            float s = 1.f;
            if (d > 0.f) {
                float dp = (power == 2.f) ? (d * d) : (power == 4.f ? (d * d * d * d) : powf(d, power));
                s = 1.f / (1.f + stiff * dp);
            }
            stiff_scale[e] = s + unstiff * (1.f - s);
        }
    }
}

// N21 Stiffness-aware free-expert steering gradient on router logits (1 warp per token):
// Exact gradient of L_free = (reg_scale / n_live) * sum_{seq < n_live_seqs} sum_g probs[t,g] * (1 - stiff[g]).
// Only touches the first `n_live_seqs` sequences in the batch (so Î¸_0 and Î¸_self anchor sequences stay untouched).
extern "C" __global__ void moe_router_free_bwd(const float* probs, const float* stiff_scale, float* dlogits,
                                               int N, int E, float reg_scale, int n_live_seqs,
                                               const int* ccount, int doc_tc) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    int seq = warp / doc_tc;
    if (seq >= n_live_seqs) return;
    int pos = warp % doc_tc;
    if (ccount != nullptr && pos >= ccount[seq]) return;
    const float* pr = probs + (long long)warp * E;
    float* dlr = dlogits + (long long)warp * E;
    float mean_u = 0.f;
    for (int g = lane; g < E; g += 32) {
        mean_u += pr[g] * (1.f - stiff_scale[g]);
    }
    mean_u = warp_sum(mean_u);
    int n_live_tok = (ccount != nullptr) ? (n_live_seqs * doc_tc) : (n_live_seqs * doc_tc);
    if (ccount != nullptr) {
        int s_tot = 0;
        for (int s = 0; s < n_live_seqs; s++) s_tot += ccount[s];
        if (s_tot > 0) n_live_tok = s_tot;
    }
    float sc = reg_scale / (float)max(1, n_live_tok);
    for (int g = lane; g < E; g += 32) {
        float u = 1.f - stiff_scale[g];
        dlr[g] += sc * pr[g] * (u - mean_u);
    }
}

// Sparse AdamW over a single topic-router tensor `wrt` (4-aligned) with scaled LR (`lr * router_lr_scale`)
// and FP16 shadow sync, preserving zero-grad sparsity.
extern "C" __global__ void moe_wrt_adamw(float* p, unsigned short* p16, const float* g, float* m, float* v,
                                         const float* sq_ptr, long long n, float lr, float b1, float b2,
                                         float eps, float wd, float bc1, float bc2, float clip) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n4 = n >> 2;
    if (idx >= n4) return;
    float4 gv = reinterpret_cast<const float4*>(g)[idx];
    if (gv.x == 0.f && gv.y == 0.f && gv.z == 0.f && gv.w == 0.f && wd == 0.f) return;
    float norm = sqrtf(sq_ptr[0]);
    float gscale = (clip > 0.f && norm > clip) ? (clip / norm) : 1.f;
    float ibc1 = 1.f / bc1, ibc2 = 1.f / bc2;
    float4 pv = reinterpret_cast<float4*>(p)[idx];
    float4 mv = reinterpret_cast<float4*>(m)[idx];
    float4 vv = reinterpret_cast<float4*>(v)[idx];
    adamw_elem_sparse(pv.x, gv.x, mv.x, vv.x, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.y, gv.y, mv.y, vv.y, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.z, gv.z, mv.z, vv.z, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.w, gv.w, mv.w, vv.w, lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
    reinterpret_cast<float4*>(p)[idx] = pv;
    reinterpret_cast<float4*>(m)[idx] = mv;
    reinterpret_cast<float4*>(v)[idx] = vv;
    if (p16 != nullptr) {
        uint2 out;
        out.x = pack_f16x2(pv.x, pv.y);
        out.y = pack_f16x2(pv.z, pv.w);
        reinterpret_cast<uint2*>(p16)[idx] = out;
    }
}

// Sparse AdamW over a single SlowMoE expert tensor (w1 or w2, layout [E, elem_per_exp], 4-aligned),
// multiplying the step size by per-expert `stiff_scale[e]` while preserving zero-grad sparsity and FP16 shadows.
extern "C" __global__ void moe_adamw_stiff(float* p, unsigned short* p16, const float* g, float* m, float* v,
                                           const float* sq_ptr, const float* stiff_scale,
                                           long long n, long long elem_per_exp, float lr, float b1, float b2,
                                           float eps, float wd, float bc1, float bc2, float clip) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n4 = n >> 2;
    if (idx >= n4) return;
    float4 gv = reinterpret_cast<const float4*>(g)[idx];
    if (gv.x == 0.f && gv.y == 0.f && gv.z == 0.f && gv.w == 0.f && wd == 0.f) return;
    int e = (int)((idx << 2) / elem_per_exp);
    float lr_e = stiff_scale != nullptr ? (lr * stiff_scale[e]) : lr;
    float norm = sqrtf(sq_ptr[0]);
    float gscale = (clip > 0.f && norm > clip) ? (clip / norm) : 1.f;
    float ibc1 = 1.f / bc1, ibc2 = 1.f / bc2;
    float4 pv = reinterpret_cast<float4*>(p)[idx];
    float4 mv = reinterpret_cast<float4*>(m)[idx];
    float4 vv = reinterpret_cast<float4*>(v)[idx];
    adamw_elem_sparse(pv.x, gv.x, mv.x, vv.x, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.y, gv.y, mv.y, vv.y, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.z, gv.z, mv.z, vv.z, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.w, gv.w, mv.w, vv.w, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    reinterpret_cast<float4*>(p)[idx] = pv;
    reinterpret_cast<float4*>(m)[idx] = mv;
    reinterpret_cast<float4*>(v)[idx] = vv;
    if (p16 != nullptr) {
        uint2 out;
        out.x = pack_f16x2(pv.x, pv.y);
        out.y = pack_f16x2(pv.z, pv.w);
        reinterpret_cast<uint2*>(p16)[idx] = out;
    }
}

// N46d Active-expert-only sum-of-squares for SlowMoE expert tensor [E, elem_per_exp] (4-aligned).
// Grid = (blocks_per_exp, E, 1), Block = (256, 1, 1). Inactive experts exit immediately without touching DRAM.
extern "C" __global__ void moe_sumsq_active(const float* g, const int* offsets, float* out,
                                            long long elem_per_exp, int E) {
    int e = blockIdx.y;
    if (e >= E) return;
    if (offsets != nullptr && offsets[e] >= offsets[e + 1]) return;
    long long n4 = elem_per_exp >> 2;
    const float4* ge = reinterpret_cast<const float4*>(g + (long long)e * elem_per_exp);
    float s = 0.f;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = ge[i];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    s = warp_sum(s);
    __shared__ float sh[8];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 8) {
        float tot = sh[threadIdx.x];
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor_sync(0xffu, tot, off);
        if (threadIdx.x == 0 && tot != 0.f) atomicAdd(out, tot);
    }
}

// N46d Active-expert fused SlowMoE sparse AdamW + per-expert stiffness + L_inf clip around p0 + FP16 shadow sync + grad zero.
// Grid = ((n4_exp + 255) / 256, E, 1), Block = (256, 1, 1).
// Inactive experts exit immediately without touching g/p/m/v/p0/p16 DRAM when wd == 0.
extern "C" __global__ void moe_adamw_stiff_active(float* p, unsigned short* p16, float* g, float* m, float* v,
                                                  const float* p0, const float* sq_ptr, const float* stiff_scale,
                                                  const int* offsets, long long elem_per_exp, int E,
                                                  float lr, float b1, float b2, float eps, float wd,
                                                  float bc1, float bc2, float gclip, float pclip, int zero_g) {
    int e = blockIdx.y;
    if (e >= E) return;
    bool active = (offsets == nullptr) || (offsets[e] < offsets[e + 1]);
    if (!active && wd == 0.f) return;
    long long n4_exp = elem_per_exp >> 2;
    long long li = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= n4_exp) return;
    long long idx = (long long)e * n4_exp + li;
    float4 gv;
    if (active) {
        gv = reinterpret_cast<const float4*>(g)[idx];
        if (zero_g) reinterpret_cast<float4*>(g)[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gv.x == 0.f && gv.y == 0.f && gv.z == 0.f && gv.w == 0.f && wd == 0.f) return;
    } else {
        gv = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float lr_e = stiff_scale != nullptr ? (lr * stiff_scale[e]) : lr;
    float norm = sqrtf(sq_ptr[0]);
    float gscale = (gclip > 0.f && norm > gclip) ? (gclip / norm) : 1.f;
    float ibc1 = 1.f / bc1, ibc2 = 1.f / bc2;
    float4 pv = reinterpret_cast<float4*>(p)[idx];
    float4 mv = reinterpret_cast<float4*>(m)[idx];
    float4 vv = reinterpret_cast<float4*>(v)[idx];
    adamw_elem_sparse(pv.x, gv.x, mv.x, vv.x, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.y, gv.y, mv.y, vv.y, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.z, gv.z, mv.z, vv.z, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    adamw_elem_sparse(pv.w, gv.w, mv.w, vv.w, lr_e, b1, b2, eps, wd, ibc1, ibc2, gscale);
    if (pclip > 0.f && p0 != nullptr) {
        float4 b0 = reinterpret_cast<const float4*>(p0)[idx];
        pv.x = fminf(b0.x + pclip, fmaxf(b0.x - pclip, pv.x));
        pv.y = fminf(b0.y + pclip, fmaxf(b0.y - pclip, pv.y));
        pv.z = fminf(b0.z + pclip, fmaxf(b0.z - pclip, pv.z));
        pv.w = fminf(b0.w + pclip, fmaxf(b0.w - pclip, pv.w));
    }
    reinterpret_cast<float4*>(p)[idx] = pv;
    reinterpret_cast<float4*>(m)[idx] = mv;
    reinterpret_cast<float4*>(v)[idx] = vv;
    if (p16 != nullptr) {
        uint2 out;
        out.x = pack_f16x2(pv.x, pv.y);
        out.y = pack_f16x2(pv.z, pv.w);
        reinterpret_cast<uint2*>(p16)[idx] = out;
    }
}


// N22 Delta-interpolated parameters: dst[i] = p0[i] + alpha * (p1[i] - p0[i]), keeping p16 shadow synced.
extern "C" __global__ void lerp_params(float* dst, unsigned short* dst16, const float* p0, const float* p1,
                                       long long n, float alpha) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float b = p0[i];
        float v = b + alpha * (p1[i] - b);
        dst[i] = v;
        if (dst16 != nullptr) dst16[i] = (unsigned short)(pack_f16x2(v, 0.f) & 0xffffu);
    }
}

// N31 universal 16-bin UTF-8 byte-lead script/class classifier (-1 for BOS or UTF-8 continuation bytes 0x80..0xBF).
__device__ __forceinline__ int utf8_sig_bin(int b) {
    if (b < 0 || b >= 256) return -1;
    if (b >= 0x80 && b <= 0xBF) return -1; // UTF-8 continuation byte
    if (b == ' ' || b == '\n' || b == '\t' || b == '\r') return 0;
    if (b >= '0' && b <= '9') return 1;
    if (b >= 'A' && b <= 'Z') return 2;
    if (b >= 'a' && b <= 'z') return 3;
    if (b < 0x80) {
        if (b == '\\' || b == '{' || b == '}' || b == '$' || b == '_' || b == '=' ||
            b == '(' || b == ')' || b == '[' || b == ']' || b == '<' || b == '>' ||
            b == '/' || b == '*' || b == '+' || b == '#' || b == '|' || b == '~' ||
            b == '^' || b == '@' || b == '%' || b == '&') return 4;
        return 5;
    }
    if (b >= 0xC2 && b <= 0xC7) return 6;  // Latin Extended (DE/FR/ES/...)
    if (b >= 0xCE && b <= 0xCF) return 7;  // Greek / Coptic
    if (b >= 0xD0 && b <= 0xD3) return 8;  // Cyrillic
    if (b >= 0xD6 && b <= 0xDB) return 9;  // Hebrew / Arabic / Syriac
    if (b <= 0xDF) return 10;              // Other 2-byte UTF-8
    if (b <= 0xE1) return 11;              // Indic / Thai / SE-Asian 3-byte
    if (b <= 0xE3) return 12;              // Symbols / CJK punct / Hiragana / Katakana
    if (b <= 0xE9) return 13;              // CJK Unified Ideographs
    if (b <= 0xEF) return 14;              // Hangul / Other 3-byte
    return 15;                             // 4-byte UTF-8
}

// N31 causal 16-bin UTF-8 byte-lead EMA signature sampled at every chunk start:
// Grid = (B, 1, 1), Block = (16, 1, 1). Outputs L2-normalized [B * Tc, 16] vectors.
extern "C" __global__ void addon_byte_sig_chunks(const int* inputs, const int* cstart, const int* ccount,
                                                 float* sig_out, int B, int T, int Tc, float ema) {
    int b = blockIdx.x;
    int bin = threadIdx.x;
    if (b >= B || bin >= 16) return;
    const int* inp = inputs + (long long)b * T;
    const int* cs = cstart + (long long)b * T;
    int nc = ccount[b];
    if (nc > Tc) nc = Tc;
    float* dst = sig_out + (long long)b * Tc * 16;
    float v = 0.f;
    float om = 1.f - ema;
    int c = 0;
    int next_t = (c < nc) ? cs[c] : T;
    for (int t = 0; t < T && c < nc; t++) {
        int cls = utf8_sig_bin(inp[t]);
        if (cls >= 0) v = om * v + (cls == bin ? ema : 0.f);
        while (c < nc && t == next_t) {
            float sq = v * v;
            for (int off = 8; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffu, sq, off);
            float inv = (sq > 1e-12f) ? rsqrtf(sq) : 0.f;
            dst[(long long)c * 16 + bin] = v * inv;
            c++;
            next_t = (c < nc) ? cs[c] : T;
        }
    }
    for (; c < Tc; c++) dst[(long long)c * 16 + bin] = 0.f;
}

// N22/N23/N30/N31 Zero-initialized prototype-routed additive LoRA-MoE domain bank (`AddonMoE`):
// Route each token t using mean-centered (and optionally per-dim z-score whitened) unit-normalized
// causal topic vector `(s_topic[t] - mu0) * inv_std` against `protos[0..n_claimed, d]`,
// optionally gated by causal 16-bin UTF-8 byte-lead script compatibility (`sig_power > 0`)
// and decoupled inference radial dead-zone `[id_lo, id_hi]`.
extern "C" __global__ void addon_route_fwd(const float* s_topic, const float* mu0, const float* inv_std,
                                           const float* protos, const float* sig_in, const float* sig_protos,
                                           int* slot_out, float* gate_out,
                                           int N, int d, int n_claimed, float gate_lo, float inv_gate_span,
                                           float inv_sigma0, float id_lo, float inv_id_span, float sig_power,
                                           const int* ccount, int doc_tc) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    if (n_claimed <= 0 || (ccount != nullptr && (warp % doc_tc) >= ccount[warp / doc_tc])) {
        if (lane == 0) {
            slot_out[warp] = -1;
            gate_out[warp] = 0.f;
        }
        return;
    }
    const float* sr = s_topic + (long long)warp * d;
    float nsq = 0.f;
    for (int c = lane; c < d; c += 32) {
        float v = sr[c] - (mu0 != nullptr ? mu0[c] : 0.f);
        if (inv_std != nullptr) v *= inv_std[c];
        nsq += v * v;
    }
    nsq = warp_sum(nsq);
    float inv_n = (nsq > 1e-12f) ? rsqrtf(nsq) : 0.f;

    int best_m = -1;
    float best_cos = -2.f;
    for (int m = 0; m < n_claimed; m++) {
        const float* pr = protos + (long long)m * d;
        float dot = 0.f;
        for (int c = lane; c < d; c += 32) {
            float v = sr[c] - (mu0 != nullptr ? mu0[c] : 0.f);
            if (inv_std != nullptr) v *= inv_std[c];
            dot += v * pr[c];
        }
        dot = warp_sum(dot) * inv_n;
        float sim = dot;
        if (sig_in != nullptr && sig_protos != nullptr && sig_power > 0.f && sim > 0.f) {
            float sdot = 0.f;
            if (lane < 16) sdot = sig_in[(long long)warp * 16 + lane] * sig_protos[(long long)m * 16 + lane];
            sdot = warp_sum(sdot);
            if (sdot < 0.f) sdot = 0.f;
            sim *= (sig_power == 1.f) ? sdot : powf(sdot, sig_power);
        }
        if (sim > best_cos) {
            best_cos = sim;
            best_m = m;
        }
    }
    if (lane == 0) {
        float g = (best_cos - gate_lo) * inv_gate_span;
        if (g < 0.f) g = 0.f;
        if (g > 1.f) g = 1.f;
        if (id_lo > 0.f && inv_sigma0 > 0.f && g > 0.f) {
            float rel = sqrtf(nsq) * inv_sigma0;
            float rg = (rel - id_lo) * inv_id_span;
            if (rg < 0.f) rg = 0.f;
            if (rg > 1.f) rg = 1.f;
            g *= rg;
        }
        slot_out[warp] = (g > 0.f) ? best_m : -1;
        gate_out[warp] = g;
    }
}

// Fused per-token AddonMoE forward: 1 block (128 threads) per token t < N.
// Computes a = h2[t] @ A[m], u = GELU(a), x_out[t] += gate[t] * (u @ B[m]).
// Shared memory: (d + r) floats.
extern "C" __global__ void addon_ffn_fwd(const float* h2, const float* A, const float* B,
                                         const int* slot_idx, const float* gate,
                                         float* a_buf, float* u_buf, float* x_out,
                                         int N, int d, int r) {
    int t = blockIdx.x;
    if (t >= N) return;
    int m = slot_idx[t];
    float g = gate[t];
    if (m < 0 || g <= 0.f) return;

    extern __shared__ float sh[];
    float* sh_h = sh;          // [d]
    float* sh_u = sh + d;      // [r]
    int tid = threadIdx.x;

    const float* hr = h2 + (long long)t * d;
    for (int c = tid; c < d; c += blockDim.x) sh_h[c] = hr[c];
    __syncthreads();

    // A layout: [M, r, d] (row-major per expert: row j has length d for coalesced dot!)
    const float* Am = A + (long long)m * r * d;
    const float k0 = 0.7978845608f;
    const float k1 = 0.044715f;
    for (int j = tid; j < r; j += blockDim.x) {
        const float* Aj = Am + (long long)j * d;
        float s = 0.f;
        for (int c = 0; c < d; c++) s += sh_h[c] * Aj[c];
        float u = 0.5f * s * (1.f + tanhf(k0 * (s + k1 * s * s * s)));
        sh_u[j] = u;
        if (a_buf != nullptr) a_buf[(long long)t * r + j] = s;
        if (u_buf != nullptr) u_buf[(long long)t * r + j] = u;
    }
    __syncthreads();

    // B layout: [M, d, r] (row-major per expert: row c has length r for fast output accumulation!)
    const float* Bm = B + (long long)m * d * r;
    float* xo = x_out + (long long)t * d;
    for (int c = tid; c < d; c += blockDim.x) {
        const float* Bc = Bm + (long long)c * r;
        float s = 0.f;
        for (int j = 0; j < r; j++) s += sh_u[j] * Bc[j];
        xo[c] += g * s;
    }
}

// Fused per-token AddonMoE backward: 1 block (128 threads) per token t < N.
// Accumulates dh2[t] += ..., gA[m] += ..., gB[m] += ... (zero gradient for inactive slots).
// Shared memory: (2 * d + 2 * r) floats.
extern "C" __global__ void addon_ffn_bwd(const float* h2, const float* A, const float* B,
                                         const int* slot_idx, const float* gate,
                                         const float* a_buf, const float* u_buf, const float* dx_out,
                                         float* dh2, float* gA, float* gB,
                                         int N, int d, int r) {
    int t = blockIdx.x;
    if (t >= N) return;
    int m = slot_idx[t];
    float g = gate[t];
    if (m < 0 || g <= 0.f) return;

    extern __shared__ float sh[];
    float* sh_dx = sh;              // [d]
    float* sh_h = sh + d;           // [d]
    float* sh_u = sh + 2 * d;       // [r]
    float* sh_da = sh + 2 * d + r;  // [r]
    int tid = threadIdx.x;

    const float* dxr = dx_out + (long long)t * d;
    const float* hr = h2 + (long long)t * d;
    for (int c = tid; c < d; c += blockDim.x) {
        sh_dx[c] = g * dxr[c];
        sh_h[c] = hr[c];
    }
    for (int j = tid; j < r; j += blockDim.x) sh_u[j] = u_buf[(long long)t * r + j];
    __syncthreads();

    const float* Bm = B + (long long)m * d * r;
    const float k0 = 0.7978845608f;
    const float k1 = 0.044715f;
    for (int j = tid; j < r; j += blockDim.x) {
        float du = 0.f;
        for (int c = 0; c < d; c++) du += sh_dx[c] * Bm[(long long)c * r + j];
        float s = a_buf[(long long)t * r + j];
        float s2 = s * s;
        float th = tanhf(k0 * (s + k1 * s * s2));
        float gd = 0.5f * (1.f + th) + 0.5f * s * (1.f - th * th) * k0 * (1.f + 3.f * k1 * s2);
        sh_da[j] = du * gd;
    }
    __syncthreads();

    // dh2[t, c] += sum_j sh_da[j] * A[m, j, c]
    const float* Am = A + (long long)m * r * d;
    float* dh = dh2 + (long long)t * d;
    for (int c = tid; c < d; c += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < r; j++) s += sh_da[j] * Am[(long long)j * d + c];
        dh[c] += s;
    }

    // gB[m, c, j] += sh_dx[c] * sh_u[j]; gA[m, j, c] += sh_da[j] * sh_h[c]
    float* gBm = gB + (long long)m * d * r;
    float* gAm = gA + (long long)m * r * d;
    long long dr = (long long)d * r;
    for (long long idx = tid; idx < dr; idx += blockDim.x) {
        int c = (int)(idx / r);
        int j = (int)(idx % r);
        atomicAdd(&gBm[idx], sh_dx[c] * sh_u[j]);
        int a_j = (int)(idx / d);
        int a_c = (int)(idx % d);
        atomicAdd(&gAm[idx], sh_da[a_j] * sh_h[a_c]);
    }
}

// Sparse AdamW + per-slot stiffness scaling + L_inf clip around p0 for AddonMoE tensor [M * d * r].
extern "C" __global__ void addon_adamw_sparse(float* p, const float* p0, const float* g, float* m, float* v,
                                              const float* sq_ptr, const float* slot_scales,
                                              long long n, long long elem_per_slot, float lr, float b1, float b2,
                                              float eps, float wd, float bc1, float bc2, float gclip, float pclip) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    if (gv == 0.f && wd == 0.f) return;
    float eff_lr = lr;
    if (slot_scales != nullptr && elem_per_slot > 0) {
        int slot = (int)(i / elem_per_slot);
        eff_lr *= slot_scales[slot];
        if (eff_lr <= 0.f) return;
    }
    float norm = sqrtf(sq_ptr[0]);
    float gscale = (gclip > 0.f && norm > gclip) ? (gclip / norm) : 1.f;
    float ibc1 = 1.f / bc1, ibc2 = 1.f / bc2;
    float pv = p[i];
    float mv = m[i];
    float vv = v[i];
    adamw_elem_sparse(pv, gv, mv, vv, eff_lr, b1, b2, eps, wd, ibc1, ibc2, gscale);
    if (pclip > 0.f && p0 != nullptr) {
        float base = p0[i];
        pv = fminf(base + pclip, fmaxf(base - pclip, pv));
    }
    p[i] = pv;
    m[i] = mv;
    v[i] = vv;
}

// N25 zero-sync GPU per-slot displacement stiffness accumulation for AddonMoE `B[M, d*r]`.
extern "C" __global__ void addon_slot_sq_accum(const float* B, float* sq_slot, int M_claimed, int dr) {
    int m = blockIdx.x;
    if (m >= M_claimed) return;
    int tid = threadIdx.x;
    __shared__ float sh[8];
    const float* Bm = B + (long long)m * dr;
    float ss = 0.f;
    for (int i = tid; i < dr; i += blockDim.x) {
        float v = Bm[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) sh[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float tot = sh[tid];
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor_sync(0xffu, tot, off);
        if (tid == 0) sq_slot[m] += tot;
    }
}

extern "C" __global__ void addon_slot_scales_finalize(const float* sq_slot, float* slot_scales,
                                                      int M_total, int M_claimed,
                                                      float inv_denom, float inv_ref, float slot_stiff) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_total) return;
    if (m >= M_claimed) {
        slot_scales[m] = 1.f;
        return;
    }
    float rms = sqrtf(sq_slot[m] * inv_denom);
    float ex = fmaxf(0.f, rms * inv_ref - 0.25f);
    float ex2 = ex * ex;
    float ex4 = ex2 * ex2;
    slot_scales[m] = 1.f / (1.f + slot_stiff * ex4);
}

// N27 SM-saturated 2-launch SlowMoE KV-decode FFN:
//   Launch 1 (`moe_decode_w1_gelu_{f16,f32}`): Grid ((de+31)/32, n_act, K), Block (32, 8, 1) -> coalesced 64B warp reads on W1
//   Launch 2 (`moe_decode_w2_combine_{f16,f32}`): Grid ((d+31)/32, n_act, 1), Block (32, 8, 1) -> coalesced 64B warp reads on W2
__device__ __forceinline__ float decode_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

extern "C" __global__ void moe_decode_w1_gelu_f16(const float* h2, const unsigned short* w1_f16,
                                                  const int* topk_idx, float* u_perm,
                                                  int n_act, int K, int d, int de) {
    int lane = threadIdx.x;
    int wy = threadIdx.y;
    int j = blockIdx.x * 32 + lane;
    int n = blockIdx.y;
    int ki = blockIdx.z;
    if (n >= n_act || ki >= K) return;
    int e = topk_idx[(long long)n * K + ki];
    float* dst = u_perm + ((long long)n * K + ki) * de;
    if (e < 0) {
        if (wy == 0 && j < de) dst[j] = 0.f;
        return;
    }
    const float* hn = h2 + (long long)n * d;
    const unsigned short* W1e = w1_f16 + (long long)e * d * de;
    float acc = 0.f;
    if (j < de) {
        int i = wy;
        for (; i + 24 < d; i += 32) {
            acc += hn[i]      * decode_f16_to_f32(W1e[(long long)i * de + j]);
            acc += hn[i + 8]  * decode_f16_to_f32(W1e[(long long)(i + 8) * de + j]);
            acc += hn[i + 16] * decode_f16_to_f32(W1e[(long long)(i + 16) * de + j]);
            acc += hn[i + 24] * decode_f16_to_f32(W1e[(long long)(i + 24) * de + j]);
        }
        for (; i < d; i += 8) acc += hn[i] * decode_f16_to_f32(W1e[(long long)i * de + j]);
    }
    __shared__ float red[8][32];
    red[wy][lane] = acc;
    __syncthreads();
    if (wy == 0 && j < de) {
        float a = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]
                + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
        float u = 0.7978845608f * (a + 0.044715f * a * a * a);
        dst[j] = 0.5f * a * (1.f + tanhf(u));
    }
}

extern "C" __global__ void moe_decode_w2_combine_f16(const float* u_perm, const unsigned short* w2_f16,
                                                     const int* topk_idx, const float* topk_w, float* x_out,
                                                     int n_act, int K, int d, int de, float moe_scale) {
    int lane = threadIdx.x;
    int wy = threadIdx.y;
    int c = blockIdx.x * 32 + lane;
    int n = blockIdx.y;
    if (n >= n_act) return;
    float acc = 0.f;
    if (c < d) {
        const long long stride_e = (long long)de * d;
        for (int ki = 0; ki < K; ki++) {
            int e = topk_idx[(long long)n * K + ki];
            if (e < 0) continue;
            float w = topk_w[(long long)n * K + ki] * moe_scale;
            if (w == 0.f) continue;
            const float* un = u_perm + ((long long)n * K + ki) * de;
            const unsigned short* W2e = w2_f16 + (long long)e * stride_e;
            float k_acc = 0.f;
            int j = wy;
            for (; j + 24 < de; j += 32) {
                k_acc += un[j]      * decode_f16_to_f32(W2e[(long long)j * d + c]);
                k_acc += un[j + 8]  * decode_f16_to_f32(W2e[(long long)(j + 8) * d + c]);
                k_acc += un[j + 16] * decode_f16_to_f32(W2e[(long long)(j + 16) * d + c]);
                k_acc += un[j + 24] * decode_f16_to_f32(W2e[(long long)(j + 24) * d + c]);
            }
            for (; j < de; j += 8) k_acc += un[j] * decode_f16_to_f32(W2e[(long long)j * d + c]);
            acc += w * k_acc;
        }
    }
    __shared__ float red[8][32];
    red[wy][lane] = acc;
    __syncthreads();
    if (wy == 0 && c < d) {
        float s = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]
                + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
        x_out[(long long)n * d + c] += s;
    }
}

extern "C" __global__ void moe_decode_w1_gelu_f32(const float* h2, const float* w1,
                                                  const int* topk_idx, float* u_perm,
                                                  int n_act, int K, int d, int de) {
    int lane = threadIdx.x;
    int wy = threadIdx.y;
    int j = blockIdx.x * 32 + lane;
    int n = blockIdx.y;
    int ki = blockIdx.z;
    if (n >= n_act || ki >= K) return;
    int e = topk_idx[(long long)n * K + ki];
    float* dst = u_perm + ((long long)n * K + ki) * de;
    if (e < 0) {
        if (wy == 0 && j < de) dst[j] = 0.f;
        return;
    }
    const float* hn = h2 + (long long)n * d;
    const float* W1e = w1 + (long long)e * d * de;
    float acc = 0.f;
    if (j < de) {
        int i = wy;
        for (; i + 24 < d; i += 32) {
            acc += hn[i]      * W1e[(long long)i * de + j];
            acc += hn[i + 8]  * W1e[(long long)(i + 8) * de + j];
            acc += hn[i + 16] * W1e[(long long)(i + 16) * de + j];
            acc += hn[i + 24] * W1e[(long long)(i + 24) * de + j];
        }
        for (; i < d; i += 8) acc += hn[i] * W1e[(long long)i * de + j];
    }
    __shared__ float red[8][32];
    red[wy][lane] = acc;
    __syncthreads();
    if (wy == 0 && j < de) {
        float a = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]
                + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
        float u = 0.7978845608f * (a + 0.044715f * a * a * a);
        dst[j] = 0.5f * a * (1.f + tanhf(u));
    }
}

extern "C" __global__ void moe_decode_w2_combine_f32(const float* u_perm, const float* w2,
                                                     const int* topk_idx, const float* topk_w, float* x_out,
                                                     int n_act, int K, int d, int de, float moe_scale) {
    int lane = threadIdx.x;
    int wy = threadIdx.y;
    int c = blockIdx.x * 32 + lane;
    int n = blockIdx.y;
    if (n >= n_act) return;
    float acc = 0.f;
    if (c < d) {
        const long long stride_e = (long long)de * d;
        for (int ki = 0; ki < K; ki++) {
            int e = topk_idx[(long long)n * K + ki];
            if (e < 0) continue;
            float w = topk_w[(long long)n * K + ki] * moe_scale;
            if (w == 0.f) continue;
            const float* un = u_perm + ((long long)n * K + ki) * de;
            const float* W2e = w2 + (long long)e * stride_e;
            float k_acc = 0.f;
            int j = wy;
            for (; j + 24 < de; j += 32) {
                k_acc += un[j]      * W2e[(long long)j * d + c];
                k_acc += un[j + 8]  * W2e[(long long)(j + 8) * d + c];
                k_acc += un[j + 16] * W2e[(long long)(j + 16) * d + c];
                k_acc += un[j + 24] * W2e[(long long)(j + 24) * d + c];
            }
            for (; j < de; j += 8) k_acc += un[j] * W2e[(long long)j * d + c];
            acc += w * k_acc;
        }
    }
    __shared__ float red[8][32];
    red[wy][lane] = acc;
    __syncthreads();
    if (wy == 0 && c < d) {
        float s = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]
                + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
        x_out[(long long)n * d + c] += s;
    }
}

// ================================================================ N48 L2-Routed L1 Sparse Global Attention

// Select top-K strictly earlier L2 super-chunks (mk < mq with cstart2[b, mk] < cstart2[b, mq] - window)
// for each L2 query position (b, mq), scored by max attention probability across all heads of main's last
// layer (and optionally second-to-last layer when qkv_prev != nullptr).
// Grid (Tc2, B, 1), Block (32, 1, 1). Outputs sorted valid indices in route_l2[B, Tc2, K] (padded with -1).
extern "C" __global__ void l2_route_topk(const float* qkv_last, const float* lse_last,
                                         const float* qkv_prev, const float* lse_prev,
                                         const int* cstart2, const int* ccount2, int* route_l2,
                                         int B, int Tc, int Tc2, int H, int D, int window, int K) {
    int mq = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (mq >= Tc2 || b >= B) return;
    int* dst = route_l2 + ((long long)b * Tc2 + mq) * K;
    int n2 = ccount2[b];
    if (mq >= n2 || mq <= 0 || K <= 0) {
        if (lane < K) dst[lane] = -1;
        return;
    }
    int sq = cstart2[(long long)b * Tc + mq];
    int elig_lim = sq - window;
    if (elig_lim <= 0) {
        if (lane < K) dst[lane] = -1;
        return;
    }

    int d = H * D;
    float scale = rsqrtf((float)D);
    __shared__ float q0_sh[1024];
    __shared__ float q1_sh[1024];
    __shared__ float lse0_sh[32];
    __shared__ float lse1_sh[32];
    __shared__ float top_s[32];
    __shared__ int top_idx[32];
    __shared__ float cand_s[32];
    __shared__ int cand_idx[32];

    const float* q0_src = qkv_last + ((long long)b * Tc2 + mq) * 3 * d;
    for (int i = lane; i < d; i += 32) q0_sh[i] = q0_src[i];
    if (lane < H) lse0_sh[lane] = lse_last[((long long)b * H + lane) * Tc2 + mq];
    if (qkv_prev != nullptr) {
        const float* q1_src = qkv_prev + ((long long)b * Tc2 + mq) * 3 * d;
        for (int i = lane; i < d; i += 32) q1_sh[i] = q1_src[i];
        if (lane < H) lse1_sh[lane] = lse_prev[((long long)b * H + lane) * Tc2 + mq];
    }
    if (lane < K) {
        top_s[lane] = -1.f;
        top_idx[lane] = -1;
    }
    __syncwarp();

    float min_s = -1.f;
    int min_idx = -1;
    int min_pos = 0;

    for (int m0 = 0; m0 < mq; m0 += 32) {
        if (cstart2[(long long)b * Tc + m0] >= elig_lim) break;
        int mk = m0 + lane;
        float sc = -1.f;
        if (mk < mq && cstart2[(long long)b * Tc + mk] < elig_lim) {
            const float* k0 = qkv_last + ((long long)b * Tc2 + mk) * 3 * d + d;
            float best = 0.f;
            for (int h = 0; h < H; h++) {
                const float* qh = q0_sh + h * D;
                const float* kh = k0 + h * D;
                float dot = 0.f;
                for (int c = 0; c < D; c++) dot += qh[c] * kh[c];
                float p = __expf(dot * scale - lse0_sh[h]);
                if (p > best) best = p;
            }
            if (qkv_prev != nullptr) {
                const float* k1 = qkv_prev + ((long long)b * Tc2 + mk) * 3 * d + d;
                for (int h = 0; h < H; h++) {
                    const float* qh = q1_sh + h * D;
                    const float* kh = k1 + h * D;
                    float dot = 0.f;
                    for (int c = 0; c < D; c++) dot += qh[c] * kh[c];
                    float p = __expf(dot * scale - lse1_sh[h]);
                    if (p > best) best = p;
                }
            }
            sc = best;
        }
        bool better = (sc >= 0.f) && (sc > min_s || (sc == min_s && (min_idx < 0 || mk < min_idx)));
        if (__any_sync(0xffffffff, better)) {
            cand_s[lane] = sc;
            cand_idx[lane] = mk;
            __syncwarp();
            if (lane == 0) {
                for (int t = 0; t < 32; t++) {
                    float cs = cand_s[t];
                    int ci = cand_idx[t];
                    if (cs < 0.f) continue;
                    if (cs > min_s || (cs == min_s && (min_idx < 0 || ci < min_idx))) {
                        top_s[min_pos] = cs;
                        top_idx[min_pos] = ci;
                        float ns = top_s[0];
                        int ni = top_idx[0];
                        int np = 0;
                        for (int r = 1; r < K; r++) {
                            float rs = top_s[r];
                            int ri = top_idx[r];
                            if (rs < ns || (rs == ns && ((ri < 0 && ni >= 0) || (ri >= 0 && ni >= 0 && ri > ni)))) {
                                ns = rs;
                                ni = ri;
                                np = r;
                            }
                        }
                        min_s = ns;
                        min_idx = ni;
                        min_pos = np;
                    }
                }
            }
            min_s = __shfl_sync(0xffffffff, min_s, 0);
            min_idx = __shfl_sync(0xffffffff, min_idx, 0);
            __syncwarp();
        }
    }

    // Compact valid entries and sort ascending by mk so sparse attention scans L1 keys monotonically.
    if (lane == 0) {
        int n_valid = 0;
        for (int r = 0; r < K; r++) {
            if (top_idx[r] >= 0) top_idx[n_valid++] = top_idx[r];
        }
        for (int i = 1; i < n_valid; i++) {
            int key = top_idx[i];
            int j = i - 1;
            while (j >= 0 && top_idx[j] > key) {
                top_idx[j + 1] = top_idx[j];
                j--;
            }
            top_idx[j + 1] = key;
        }
        for (int r = n_valid; r < K; r++) top_idx[r] = -1;
    }
    __syncwarp();
    if (lane < K) dst[lane] = top_idx[lane];
}

// Record L2 super-chunk start/end L1 indices and current L2 id during KV-cached streaming decode.
// Grid (ceil(n_act2/64), 1, 1), Block (64, 1, 1).
extern "C" __global__ void l2_span_step(const int* act_seq2, const int* act_cpos2, const int* act_pos1,
                                        int* cstart2_kv, int* cend2_kv, int* cur_mq_kv,
                                        int n_act2, int T_max) {
    int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if (ai >= n_act2) return;
    int b_slot = act_seq2[ai];
    int mq = act_cpos2[ai];
    int pos1 = act_pos1[ai];
    cstart2_kv[(long long)b_slot * T_max + mq] = pos1;
    if (mq > 0) cend2_kv[(long long)b_slot * T_max + (mq - 1)] = pos1;
    cur_mq_kv[b_slot] = mq;
}

// Streaming KV-decode mirror of l2_route_topk for n_act2 newly created L2 chunks.
// Reads un-RoPE'd Q from main's qkv buffers and already-RoPE'd K from kv.main.k caches.
// Grid (n_act2, 1, 1), Block (32, 1, 1).
extern "C" __global__ void l2_route_topk_step(const float* qkv_last, const float* kcache_last,
                                              const float* qkv_prev, const float* kcache_prev,
                                              const int* act_seq2, const int* act_cpos2, const int* cstart2_kv,
                                              int* route_l2_kv, int n_act2, int T_max, int H, int D,
                                              float rope_base, int window, int K) {
    int ai = blockIdx.x;
    int lane = threadIdx.x;
    if (ai >= n_act2) return;
    int b_slot = act_seq2[ai];
    int mq = act_cpos2[ai];
    int* dst = route_l2_kv + ((long long)b_slot * T_max + mq) * K;
    if (mq <= 0 || K <= 0) {
        if (lane < K) dst[lane] = -1;
        return;
    }
    int sq = cstart2_kv[(long long)b_slot * T_max + mq];
    int elig_lim = sq - window;
    if (elig_lim <= 0) {
        if (lane < K) dst[lane] = -1;
        return;
    }

    int d = H * D;
    int half = D >> 1;
    float scale = rsqrtf((float)D);
    __shared__ float q0_sh[1024];
    __shared__ float q1_sh[1024];
    __shared__ float lse0_sh[32];
    __shared__ float lse1_sh[32];
    __shared__ float top_s[32];
    __shared__ int top_idx[32];
    __shared__ float cand_s[32];
    __shared__ int cand_idx[32];

    // Apply RoPE at position mq to raw Q of last (and optional prev) main layer.
    const float* q0_raw = qkv_last + (long long)ai * 3 * d;
    for (int h = 0; h < H; h++) {
        if (lane < half) {
            float freq = __expf((-2.0f * (float)lane / (float)D) * __logf(rope_base));
            float s, c;
            __sincosf((float)mq * freq, &s, &c);
            float aq = q0_raw[h * D + lane];
            float bq = q0_raw[h * D + lane + half];
            q0_sh[h * D + lane] = aq * c - bq * s;
            q0_sh[h * D + lane + half] = aq * s + bq * c;
            if (qkv_prev != nullptr) {
                const float* q1_raw = qkv_prev + (long long)ai * 3 * d;
                float aq1 = q1_raw[h * D + lane];
                float bq1 = q1_raw[h * D + lane + half];
                q1_sh[h * D + lane] = aq1 * c - bq1 * s;
                q1_sh[h * D + lane + half] = aq1 * s + bq1 * c;
            }
        }
    }
    __syncwarp();

    // Pass 1: exact per-head LSE over mk = 0..mq (matching attn_fwd).
    const float* kc0_b = kcache_last + (long long)b_slot * T_max * d;
    const float* kc1_b = (kcache_prev != nullptr) ? (kcache_prev + (long long)b_slot * T_max * d) : nullptr;
    for (int h = 0; h < H; h++) {
        float m0 = NEG_INF, l0 = 0.f;
        float m1 = NEG_INF, l1 = 0.f;
        const float* qh0 = q0_sh + h * D;
        const float* qh1 = q1_sh + h * D;
        for (int mk = 0; mk <= mq; mk++) {
            const float* kh0 = kc0_b + (long long)mk * d + h * D;
            float dot0 = 0.f;
            if (lane < D) dot0 += qh0[lane] * kh0[lane];
            if (lane + 32 < D) dot0 += qh0[lane + 32] * kh0[lane + 32];
            float s0 = warp_sum(dot0) * scale;
            float mn0 = fmaxf(m0, s0);
            l0 = l0 * __expf(m0 - mn0) + __expf(s0 - mn0);
            m0 = mn0;
            if (kc1_b != nullptr) {
                const float* kh1 = kc1_b + (long long)mk * d + h * D;
                float dot1 = 0.f;
                if (lane < D) dot1 += qh1[lane] * kh1[lane];
                if (lane + 32 < D) dot1 += qh1[lane + 32] * kh1[lane + 32];
                float s1 = warp_sum(dot1) * scale;
                float mn1 = fmaxf(m1, s1);
                l1 = l1 * __expf(m1 - mn1) + __expf(s1 - mn1);
                m1 = mn1;
            }
        }
        if (lane == 0) {
            lse0_sh[h] = m0 + logf(l0);
            if (kc1_b != nullptr) lse1_sh[h] = m1 + logf(l1);
        }
    }
    if (lane < K) {
        top_s[lane] = -1.f;
        top_idx[lane] = -1;
    }
    __syncwarp();

    // Pass 2: exact top-K selection over eligible mk < mq.
    float min_s = -1.f;
    int min_idx = -1;
    int min_pos = 0;
    for (int m0 = 0; m0 < mq; m0 += 32) {
        if (cstart2_kv[(long long)b_slot * T_max + m0] >= elig_lim) break;
        int mk = m0 + lane;
        float sc = -1.f;
        if (mk < mq && cstart2_kv[(long long)b_slot * T_max + mk] < elig_lim) {
            const float* k0 = kc0_b + (long long)mk * d;
            float best = 0.f;
            for (int h = 0; h < H; h++) {
                const float* qh = q0_sh + h * D;
                const float* kh = k0 + h * D;
                float dot = 0.f;
                for (int c = 0; c < D; c++) dot += qh[c] * kh[c];
                float p = __expf(dot * scale - lse0_sh[h]);
                if (p > best) best = p;
            }
            if (kc1_b != nullptr) {
                const float* k1 = kc1_b + (long long)mk * d;
                for (int h = 0; h < H; h++) {
                    const float* qh = q1_sh + h * D;
                    const float* kh = k1 + h * D;
                    float dot = 0.f;
                    for (int c = 0; c < D; c++) dot += qh[c] * kh[c];
                    float p = __expf(dot * scale - lse1_sh[h]);
                    if (p > best) best = p;
                }
            }
            sc = best;
        }
        bool better = (sc >= 0.f) && (sc > min_s || (sc == min_s && (min_idx < 0 || mk < min_idx)));
        if (__any_sync(0xffffffff, better)) {
            cand_s[lane] = sc;
            cand_idx[lane] = mk;
            __syncwarp();
            if (lane == 0) {
                for (int t = 0; t < 32; t++) {
                    float cs = cand_s[t];
                    int ci = cand_idx[t];
                    if (cs < 0.f) continue;
                    if (cs > min_s || (cs == min_s && (min_idx < 0 || ci < min_idx))) {
                        top_s[min_pos] = cs;
                        top_idx[min_pos] = ci;
                        float ns = top_s[0];
                        int ni = top_idx[0];
                        int np = 0;
                        for (int r = 1; r < K; r++) {
                            float rs = top_s[r];
                            int ri = top_idx[r];
                            if (rs < ns || (rs == ns && ((ri < 0 && ni >= 0) || (ri >= 0 && ni >= 0 && ri > ni)))) {
                                ns = rs;
                                ni = ri;
                                np = r;
                            }
                        }
                        min_s = ns;
                        min_idx = ni;
                        min_pos = np;
                    }
                }
            }
            min_s = __shfl_sync(0xffffffff, min_s, 0);
            min_idx = __shfl_sync(0xffffffff, min_idx, 0);
            __syncwarp();
        }
    }

    if (lane == 0) {
        int n_valid = 0;
        for (int r = 0; r < K; r++) {
            if (top_idx[r] >= 0) top_idx[n_valid++] = top_idx[r];
        }
        for (int i = 1; i < n_valid; i++) {
            int key = top_idx[i];
            int j = i - 1;
            while (j >= 0 && top_idx[j] > key) {
                top_idx[j + 1] = top_idx[j];
                j--;
            }
            top_idx[j + 1] = key;
        }
        for (int r = n_valid; r < K; r++) top_idx[r] = -1;
    }
    __syncwarp();
    if (lane < K) dst[lane] = top_idx[lane];
}

// Unified local-window + L2-routed sparse L1 causal attention forward.
// per_l1 == 0: route_tbl is [B, Tc2, K] (N48 shared per L2 query mq).
// per_l1 == 1: route_tbl is [B, H, Tc, K] (N48b per-head per-L1-query i).
// Grid (ceil(Tc/4), H, B), Block (32, 4, 1). Supports D = 32 or 64.
extern "C" __global__ void sparse_attn_fwd(const float* qkv, float* o, float* lse,
                                           const int* cid2, const int* cstart2,
                                           const int* ccount, const int* ccount2,
                                           const int* route_tbl,
                                           int Tc, int Tc2, int H, int D, int window, int K, int per_l1) {
    int i = blockIdx.x * 4 + threadIdx.y;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int lane = threadIdx.x;
    if (i >= Tc) return;
    int d = H * D;
    long long stride3 = 3LL * d;
    const float* base = qkv + (long long)b * Tc * stride3 + h * D;
    const float* qrow = base + (long long)i * stride3;
    float scale = rsqrtf((float)D);
    float q0 = (lane < D) ? qrow[lane] : 0.f;
    float q1 = (lane + 32 < D) ? qrow[lane + 32] : 0.f;
    float m = NEG_INF, l = 0.f, acc0 = 0.f, acc1 = 0.f;

    int local_lo = i - window;
    int j0 = local_lo > 0 ? local_lo : 0;
    for (int j = j0; j <= i; j++) {
        const float* kj = base + (long long)j * stride3 + d;
        const float* vj = kj + d;
        float dot = 0.f;
        if (lane < D) dot += q0 * kj[lane];
        if (lane + 32 < D) dot += q1 * kj[lane + 32];
        float s = warp_sum(dot) * scale;
        float mn = fmaxf(m, s);
        float co = __expf(m - mn);
        float p = __expf(s - mn);
        l = l * co + p;
        m = mn;
        if (lane < D) acc0 = acc0 * co + p * vj[lane];
        if (lane + 32 < D) acc1 = acc1 * co + p * vj[lane + 32];
    }

    int n1 = ccount[b];
    if (i < n1 && local_lo > 0 && K > 0) {
        int mq = cid2[(long long)b * Tc + i];
        int n2 = ccount2[b];
        const int* rrow = per_l1
            ? (route_tbl + (((long long)b * H + h) * Tc + i) * K)
            : (route_tbl + ((long long)b * Tc2 + mq) * K);
        for (int r = 0; r < K; r++) {
            int mk = rrow[r];
            if (mk < 0) break;
            int js = cstart2[(long long)b * Tc + mk];
            int je = (mk + 1 < n2) ? cstart2[(long long)b * Tc + mk + 1] : n1;
            if (je > local_lo) je = local_lo;
            for (int j = js; j < je; j++) {
                const float* kj = base + (long long)j * stride3 + d;
                const float* vj = kj + d;
                float dot = 0.f;
                if (lane < D) dot += q0 * kj[lane];
                if (lane + 32 < D) dot += q1 * kj[lane + 32];
                float s = warp_sum(dot) * scale;
                float mn = fmaxf(m, s);
                float co = __expf(m - mn);
                float p = __expf(s - mn);
                l = l * co + p;
                m = mn;
                if (lane < D) acc0 = acc0 * co + p * vj[lane];
                if (lane + 32 < D) acc1 = acc1 * co + p * vj[lane + 32];
            }
        }
    }

    float inv = 1.f / l;
    float* orow = o + ((long long)b * Tc + i) * d + h * D;
    if (lane < D) orow[lane] = acc0 * inv;
    if (lane + 32 < D) orow[lane + 32] = acc1 * inv;
    if (lane == 0) lse[((long long)b * H + h) * Tc + i] = m + logf(l);
}

// Sparse routed-key backward pass: accumulates routed (j < i - window) dQ, dK, dV into dqkv
// AFTER dense local-window attn_bwd_dq + attn_bwd_dkv have written local contributions using joint lse/Dv.
// Grid (ceil(Tc/4), H, B), Block (32, 4, 1). Supports D = 32 or 64.
extern "C" __global__ void sparse_attn_bwd_routed(const float* qkv, const float* dO,
                                                  const float* lse, const float* Dv, float* dqkv,
                                                  const int* cid2, const int* cstart2,
                                                  const int* ccount, const int* ccount2,
                                                  const int* route_tbl,
                                                  int Tc, int Tc2, int H, int D, int window, int K, int per_l1) {
    int i = blockIdx.x * 4 + threadIdx.y;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int lane = threadIdx.x;
    if (i >= Tc || K <= 0) return;
    int n1 = ccount[b];
    int local_lo = i - window;
    if (i >= n1 || local_lo <= 0) return;
    int mq = cid2[(long long)b * Tc + i];
    const int* rrow = per_l1
        ? (route_tbl + (((long long)b * H + h) * Tc + i) * K)
        : (route_tbl + ((long long)b * Tc2 + mq) * K);
    if (rrow[0] < 0) return;

    int d = H * D;
    long long stride3 = 3LL * d;
    const float* base = qkv + (long long)b * Tc * stride3 + h * D;
    float* dbase = dqkv + (long long)b * Tc * stride3 + h * D;
    const float* qrow = base + (long long)i * stride3;
    const float* dorow = dO + ((long long)b * Tc + i) * d + h * D;
    float scale = rsqrtf((float)D);
    float q0 = (lane < D) ? qrow[lane] : 0.f;
    float q1 = (lane + 32 < D) ? qrow[lane + 32] : 0.f;
    float do0 = (lane < D) ? dorow[lane] : 0.f;
    float do1 = (lane + 32 < D) ? dorow[lane + 32] : 0.f;
    long long hb = ((long long)b * H + h) * Tc + i;
    float lse_i = lse[hb];
    float dv_i = Dv[hb];
    float dq0 = 0.f, dq1 = 0.f;

    int n2 = ccount2[b];
    for (int r = 0; r < K; r++) {
        int mk = rrow[r];
        if (mk < 0) break;
        int js = cstart2[(long long)b * Tc + mk];
        int je = (mk + 1 < n2) ? cstart2[(long long)b * Tc + mk + 1] : n1;
        if (je > local_lo) je = local_lo;
        for (int j = js; j < je; j++) {
            const float* kj = base + (long long)j * stride3 + d;
            const float* vj = kj + d;
            float k0 = (lane < D) ? kj[lane] : 0.f;
            float k1 = (lane + 32 < D) ? kj[lane + 32] : 0.f;
            float v0 = (lane < D) ? vj[lane] : 0.f;
            float v1 = (lane + 32 < D) ? vj[lane + 32] : 0.f;
            float dot = 0.f;
            if (lane < D) dot += q0 * k0;
            if (lane + 32 < D) dot += q1 * k1;
            float p = __expf(warp_sum(dot) * scale - lse_i);
            float dp_dot = 0.f;
            if (lane < D) dp_dot += do0 * v0;
            if (lane + 32 < D) dp_dot += do1 * v1;
            float ds = p * (warp_sum(dp_dot) - dv_i) * scale;
            dq0 += ds * k0;
            dq1 += ds * k1;
            float* dkj = dbase + (long long)j * stride3 + d;
            float* dvj = dkj + d;
            if (lane < D) {
                atomicAdd(dkj + lane, ds * q0);
                atomicAdd(dvj + lane, p * do0);
            }
            if (lane + 32 < D) {
                atomicAdd(dkj + lane + 32, ds * q1);
                atomicAdd(dvj + lane + 32, p * do1);
            }
        }
    }

    float* dqrow = dbase + (long long)i * stride3;
    if (lane < D) dqrow[lane] += dq0;
    if (lane + 32 < D) dqrow[lane + 32] += dq1;
}

// Streaming KV-decode mirror of sparse_attn_fwd for variable per-sequence slots/positions.
// Grid (H, n_act, 1), Block (32, 1, 1).
extern "C" __global__ void sparse_attn_decode_step_var(const float* qkv, float* k_cache, float* v_cache, float* o,
                                                       const int* seq_ids, const int* pos_arr,
                                                       const int* route_l2_kv, const int* cstart2_kv,
                                                       const int* cend2_kv, const int* cur_mq_kv,
                                                       int n_act, int T_max, int H, int D, float rope_base,
                                                       int window, int K) {
    int h = blockIdx.x;
    int idx = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= H || idx >= n_act) return;
    int b_slot = seq_ids[idx];
    int pos = pos_arr[idx];
    int d = H * D;
    int half = D >> 1;
    __shared__ float q_sh[64];
    const float* qb = qkv + (long long)idx * 3 * d + h * D;
    const float* kb = qb + d;
    const float* vb = kb + d;
    long long cache_base = ((long long)b_slot * T_max + pos) * d + h * D;
    float* kdst = k_cache + cache_base;
    float* vdst = v_cache + cache_base;
    if (lane < half) {
        float freq = __expf((-2.0f * (float)lane / (float)D) * __logf(rope_base));
        float s, c;
        __sincosf((float)pos * freq, &s, &c);
        float aq = qb[lane], bq = qb[lane + half];
        q_sh[lane] = aq * c - bq * s;
        q_sh[lane + half] = aq * s + bq * c;
        float ak = kb[lane], bk = kb[lane + half];
        kdst[lane] = ak * c - bk * s;
        kdst[lane + half] = ak * s + bk * c;
    }
    for (int i = lane; i < D; i += 32) vdst[i] = vb[i];
    __syncwarp();

    float scale = rsqrtf((float)D);
    float m = NEG_INF, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    int local_lo = pos - window;
    int lo = local_lo > 0 ? local_lo : 0;
    const float* kc_b = k_cache + (long long)b_slot * T_max * d + h * D;
    const float* vc_b = v_cache + (long long)b_slot * T_max * d + h * D;
    for (int j = lo; j <= pos; j++) {
        const float* kj = kc_b + (long long)j * d;
        const float* vj = vc_b + (long long)j * d;
        float dot = 0.f;
        if (lane < D) dot += q_sh[lane] * kj[lane];
        if (lane + 32 < D) dot += q_sh[lane + 32] * kj[lane + 32];
        float s = warp_sum(dot) * scale;
        float mn = fmaxf(m, s);
        float c_old = __expf(m - mn);
        float p = __expf(s - mn);
        l = l * c_old + p;
        m = mn;
        if (lane < D) acc0 = acc0 * c_old + p * vj[lane];
        if (lane + 32 < D) acc1 = acc1 * c_old + p * vj[lane + 32];
    }

    if (local_lo > 0 && K > 0) {
        int mq = cur_mq_kv[b_slot];
        const int* rrow = route_l2_kv + ((long long)b_slot * T_max + mq) * K;
        for (int r = 0; r < K; r++) {
            int mk = rrow[r];
            if (mk < 0) break;
            int js = cstart2_kv[(long long)b_slot * T_max + mk];
            int je = cend2_kv[(long long)b_slot * T_max + mk];
            if (je > local_lo) je = local_lo;
            for (int j = js; j < je; j++) {
                const float* kj = kc_b + (long long)j * d;
                const float* vj = vc_b + (long long)j * d;
                float dot = 0.f;
                if (lane < D) dot += q_sh[lane] * kj[lane];
                if (lane + 32 < D) dot += q_sh[lane + 32] * kj[lane + 32];
                float s = warp_sum(dot) * scale;
                float mn = fmaxf(m, s);
                float c_old = __expf(m - mn);
                float p = __expf(s - mn);
                l = l * c_old + p;
                m = mn;
                if (lane < D) acc0 = acc0 * c_old + p * vj[lane];
                if (lane + 32 < D) acc1 = acc1 * c_old + p * vj[lane + 32];
            }
        }
    }

    float inv_l = 1.f / l;
    float* ob = o + (long long)idx * d + h * D;
    if (lane < D) ob[lane] = acc0 * inv_l;
    if (lane + 32 < D) ob[lane + 32] = acc1 * inv_l;
}

// ================================================================ N48b Per-L1-Query Compressed-Key Routing (NSA-style)

// Pool RoPE-rotated L1 keys of a dec2 layer into block-mean L2 compressed keys:
// k_cmp[b, mk, c] = mean_{j in [cstart2[b, mk], cend2[b, mk])} qkv[b, j, d + c].
// Grid (Tc2, B, 1), Block (256, 1, 1).
extern "C" __global__ void l1_kcmp_pool(const float* qkv, const int* cstart2,
                                        const int* ccount, const int* ccount2,
                                        float* k_cmp, int B, int Tc, int Tc2, int d) {
    int mk = blockIdx.x;
    int b = blockIdx.y;
    if (mk >= Tc2 || b >= B) return;
    int n2 = ccount2[b];
    if (mk >= n2) return;
    int n1 = ccount[b];
    int js = cstart2[(long long)b * Tc + mk];
    int je = (mk + 1 < n2) ? cstart2[(long long)b * Tc + mk + 1] : n1;
    int len = je - js;
    if (len <= 0) return;
    float inv = 1.f / (float)len;
    long long stride3 = 3LL * d;
    const float* kbase = qkv + (long long)b * Tc * stride3 + d;
    float* dst = k_cmp + ((long long)b * Tc2 + mk) * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float s = 0.f;
        for (int j = js; j < je; j++) s += kbase[(long long)j * stride3 + c];
        dst[c] = s * inv;
    }
}

// Per-head per-L1-query top-K L2 block selection using live RoPE-rotated Q_L1[b, i, h] against
// block-mean compressed keys k_cmp[b, mk, h] (zero L2-boundary lag!).
// Eligible blocks: mk < cid2[b, i] AND cstart2[b, mk] < i - window.
// Grid (ceil(Tc/32), H, B), Block (32, 1, 1) — 32 queries share 64-block Ks tiles in shared memory.
extern "C" __global__ void l1_route_topk(const float* qkv, const float* k_cmp,
                                         const int* cid2, const int* cstart2,
                                         const int* ccount, const int* ccount2,
                                         int* route_l1, int Tc, int Tc2, int H, int D,
                                         int window, int K) {
    int tid = threadIdx.x;
    int q0 = blockIdx.x * 32;
    int i = q0 + tid;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int d = H * D;
    int n1 = ccount[b];
    int n2 = ccount2[b];

    bool in_bounds = (i < Tc);
    int elig_lim = i - window;
    int mq = (in_bounds && i < n1) ? cid2[(long long)b * Tc + i] : 0;
    bool active = in_bounds && (i < n1) && (elig_lim > 0) && (mq > 0) && (K > 0);

    int max_mq = warp_max(active ? mq : 0);
    int max_elig = warp_max(active ? elig_lim : 0);
    if (max_mq <= 0 || max_elig <= 0 || K <= 0) {
        if (in_bounds && K > 0) {
            int* dst = route_l1 + (((long long)b * H + h) * Tc + i) * K;
            for (int r = 0; r < K; r++) dst[r] = -1;
        }
        return;
    }

    __shared__ float Ks[64][65];
    __shared__ int Cs[64];
    __shared__ float top_s[32][32];
    __shared__ int top_idx[32][32];

    float q[64];
    if (active) {
        const float* qr = qkv + ((long long)b * Tc + i) * 3 * d + h * D;
        for (int c = 0; c < D; c++) q[c] = qr[c];
        for (int r = 0; r < K; r++) {
            top_s[tid][r] = NEG_INF;
            top_idx[tid][r] = -1;
        }
    }

    float min_s = NEG_INF;
    int min_idx = -1;
    int min_pos = 0;

    const float* kcmp_b = k_cmp + (long long)b * Tc2 * d + h * D;
    const int* cs_b = cstart2 + (long long)b * Tc;

    for (int m0 = 0; m0 < max_mq; m0 += 64) {
        if (m0 >= n2 || cs_b[m0] >= max_elig) break;
        int tile_n = max_mq - m0;
        if (tile_n > 64) tile_n = 64;
        if (m0 + tile_n > n2) tile_n = n2 - m0;
        for (int r = tid; r < tile_n; r += 32) Cs[r] = cs_b[m0 + r];
        int total_e = tile_n * D;
        for (int e = tid; e < total_e; e += 32) {
            int r = e / D;
            int c = e % D;
            Ks[r][c] = kcmp_b[(long long)(m0 + r) * d + c];
        }
        __syncwarp();

        if (active) {
            for (int r = 0; r < tile_n; r++) {
                int mk = m0 + r;
                if (mk >= mq || Cs[r] >= elig_lim) break;
                float dot = 0.f;
                for (int c = 0; c < D; c++) dot += q[c] * Ks[r][c];
                if (min_idx < 0 || dot > min_s || (dot == min_s && mk < min_idx)) {
                    top_s[tid][min_pos] = dot;
                    top_idx[tid][min_pos] = mk;
                    float ns = top_s[tid][0];
                    int ni = top_idx[tid][0];
                    int np = 0;
                    for (int k = 1; k < K; k++) {
                        float rs = top_s[tid][k];
                        int ri = top_idx[tid][k];
                        if (ni >= 0 && ri < 0) {
                            ns = rs; ni = ri; np = k;
                        } else if (ri >= 0 && ni >= 0 && (rs < ns || (rs == ns && ri > ni))) {
                            ns = rs; ni = ri; np = k;
                        }
                    }
                    min_s = ns;
                    min_idx = ni;
                    min_pos = np;
                }
            }
        }
        __syncwarp();
    }

    if (in_bounds) {
        int* dst = route_l1 + (((long long)b * H + h) * Tc + i) * K;
        if (!active) {
            for (int r = 0; r < K; r++) dst[r] = -1;
        } else {
            int n_valid = 0;
            for (int r = 0; r < K; r++) {
                if (top_idx[tid][r] >= 0) top_idx[tid][n_valid++] = top_idx[tid][r];
            }
            for (int a = 1; a < n_valid; a++) {
                int key = top_idx[tid][a];
                int j = a - 1;
                while (j >= 0 && top_idx[tid][j] > key) {
                    top_idx[tid][j + 1] = top_idx[tid][j];
                    j--;
                }
                top_idx[tid][j + 1] = key;
            }
            for (int r = 0; r < n_valid; r++) dst[r] = top_idx[tid][r];
            for (int r = n_valid; r < K; r++) dst[r] = -1;
        }
    }
}

// Streaming KV-decode compressed-key update: whenever a new L2 super-chunk mq > 0 starts,
// finalize k_cmp_kv[b_slot, mq - 1] = mean_{j in [cstart2, cend2)} k_cache[b_slot, j].
// Grid (n_act2, 1, 1), Block (256, 1, 1).
extern "C" __global__ void l1_kcmp_update_step(const float* k_cache, const int* act_seq2,
                                               const int* act_cpos2, const int* cstart2_kv,
                                               const int* cend2_kv, float* k_cmp_kv,
                                               int n_act2, int T_max, int d) {
    int ai = blockIdx.x;
    if (ai >= n_act2) return;
    int mq = act_cpos2[ai];
    if (mq <= 0) return;
    int b_slot = act_seq2[ai];
    int mk = mq - 1;
    int js = cstart2_kv[(long long)b_slot * T_max + mk];
    int je = cend2_kv[(long long)b_slot * T_max + mk];
    int len = je - js;
    if (len <= 0) return;
    float inv = 1.f / (float)len;
    const float* kc_b = k_cache + (long long)b_slot * T_max * d;
    float* dst = k_cmp_kv + ((long long)b_slot * T_max + mk) * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float s = 0.f;
        for (int j = js; j < je; j++) s += kc_b[(long long)j * d + c];
        dst[c] = s * inv;
    }
}

// Streaming KV-decode mirror of l1_route_topk + sparse_attn_fwd (per-head per-L1-query routing).
// Grid (H, n_act, 1), Block (32, 1, 1).
extern "C" __global__ void sparse_attn_decode_step_var_l1(const float* qkv, float* k_cache, float* v_cache, float* o,
                                                          const int* seq_ids, const int* pos_arr,
                                                          const float* k_cmp_kv, const int* cstart2_kv,
                                                          const int* cend2_kv, const int* cur_mq_kv,
                                                          int n_act, int T_max, int H, int D, float rope_base,
                                                          int window, int K) {
    int h = blockIdx.x;
    int idx = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= H || idx >= n_act) return;
    int b_slot = seq_ids[idx];
    int pos = pos_arr[idx];
    int d = H * D;
    int half = D >> 1;
    __shared__ float q_sh[64];
    __shared__ float top_s[32];
    __shared__ int top_idx[32];
    const float* qb = qkv + (long long)idx * 3 * d + h * D;
    const float* kb = qb + d;
    const float* vb = kb + d;
    long long cache_base = ((long long)b_slot * T_max + pos) * d + h * D;
    float* kdst = k_cache + cache_base;
    float* vdst = v_cache + cache_base;
    if (lane < half) {
        float freq = __expf((-2.0f * (float)lane / (float)D) * __logf(rope_base));
        float s, c;
        __sincosf((float)pos * freq, &s, &c);
        float aq = qb[lane], bq = qb[lane + half];
        q_sh[lane] = aq * c - bq * s;
        q_sh[lane + half] = aq * s + bq * c;
        float ak = kb[lane], bk = kb[lane + half];
        kdst[lane] = ak * c - bk * s;
        kdst[lane + half] = ak * s + bk * c;
    }
    for (int i = lane; i < D; i += 32) vdst[i] = vb[i];
    __syncwarp();

    float scale = rsqrtf((float)D);
    float m = NEG_INF, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    int local_lo = pos - window;
    int lo = local_lo > 0 ? local_lo : 0;
    const float* kc_b = k_cache + (long long)b_slot * T_max * d + h * D;
    const float* vc_b = v_cache + (long long)b_slot * T_max * d + h * D;
    for (int j = lo; j <= pos; j++) {
        const float* kj = kc_b + (long long)j * d;
        const float* vj = vc_b + (long long)j * d;
        float dot = 0.f;
        if (lane < D) dot += q_sh[lane] * kj[lane];
        if (lane + 32 < D) dot += q_sh[lane + 32] * kj[lane + 32];
        float s = warp_sum(dot) * scale;
        float mn = fmaxf(m, s);
        float c_old = __expf(m - mn);
        float p = __expf(s - mn);
        l = l * c_old + p;
        m = mn;
        if (lane < D) acc0 = acc0 * c_old + p * vj[lane];
        if (lane + 32 < D) acc1 = acc1 * c_old + p * vj[lane + 32];
    }

    int mq = cur_mq_kv[b_slot];
    if (local_lo > 0 && mq > 0 && K > 0) {
        if (lane < K) {
            top_s[lane] = NEG_INF;
            top_idx[lane] = -1;
        }
        __syncwarp();
        float min_s = NEG_INF;
        int min_idx = -1;
        int min_pos = 0;
        const float* kcmp_b = k_cmp_kv + (long long)b_slot * T_max * d + h * D;
        const int* cs_b = cstart2_kv + (long long)b_slot * T_max;
        for (int mk = 0; mk < mq; mk++) {
            if (cs_b[mk] >= local_lo) break;
            const float* km = kcmp_b + (long long)mk * d;
            float dot = 0.f;
            if (lane < D) dot += q_sh[lane] * km[lane];
            if (lane + 32 < D) dot += q_sh[lane + 32] * km[lane + 32];
            dot = warp_sum(dot);
            if (lane == 0 && (min_idx < 0 || dot > min_s || (dot == min_s && mk < min_idx))) {
                top_s[min_pos] = dot;
                top_idx[min_pos] = mk;
                float ns = top_s[0];
                int ni = top_idx[0];
                int np = 0;
                for (int r = 1; r < K; r++) {
                    float rs = top_s[r];
                    int ri = top_idx[r];
                    if (ni >= 0 && ri < 0) {
                        ns = rs; ni = ri; np = r;
                    } else if (ri >= 0 && ni >= 0 && (rs < ns || (rs == ns && ri > ni))) {
                        ns = rs; ni = ri; np = r;
                    }
                }
                min_s = ns;
                min_idx = ni;
                min_pos = np;
            }
            __syncwarp();
        }
        if (lane == 0) {
            int n_valid = 0;
            for (int r = 0; r < K; r++) {
                if (top_idx[r] >= 0) top_idx[n_valid++] = top_idx[r];
            }
            for (int a = 1; a < n_valid; a++) {
                int key = top_idx[a];
                int j = a - 1;
                while (j >= 0 && top_idx[j] > key) {
                    top_idx[j + 1] = top_idx[j];
                    j--;
                }
                top_idx[j + 1] = key;
            }
            for (int r = n_valid; r < K; r++) top_idx[r] = -1;
        }
        __syncwarp();
        for (int r = 0; r < K; r++) {
            int mk = top_idx[r];
            if (mk < 0) break;
            int js = cs_b[mk];
            int je = cend2_kv[(long long)b_slot * T_max + mk];
            if (je > local_lo) je = local_lo;
            for (int j = js; j < je; j++) {
                const float* kj = kc_b + (long long)j * d;
                const float* vj = vc_b + (long long)j * d;
                float dot = 0.f;
                if (lane < D) dot += q_sh[lane] * kj[lane];
                if (lane + 32 < D) dot += q_sh[lane + 32] * kj[lane + 32];
                float s = warp_sum(dot) * scale;
                float mn = fmaxf(m, s);
                float c_old = __expf(m - mn);
                float p = __expf(s - mn);
                l = l * c_old + p;
                m = mn;
                if (lane < D) acc0 = acc0 * c_old + p * vj[lane];
                if (lane + 32 < D) acc1 = acc1 * c_old + p * vj[lane + 32];
            }
        }
    }

    float inv_l = 1.f / l;
    float* ob = o + (long long)idx * d + h * D;
    if (lane < D) ob[lane] = acc0 * inv_l;
    if (lane + 32 < D) ob[lane + 32] = acc1 * inv_l;
}
