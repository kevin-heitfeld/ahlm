// Kernels of the byte Transformer (compiled at runtime with NVRTC, see src/gpu/device.zig).
// All tensors are row-major f32. N = B*T tokens, d = H*D model width.
// qkv layout per token: [q (d) | k (d) | v (d)], head h occupies columns h*D .. h*D+D-1.
// Attention: key j is visible to query t iff j <= t and t - j <= window (window >= T: full).

#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// ---------------------------------------------------------------- embedding

extern "C" __global__ void embed_fwd(const int* idx, const float* E, float* x, int N, int d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * d) return;
    int n = (int)(i / d), f = (int)(i % d);
    x[i] = E[(long)idx[n] * d + f];
}

// grid (vocab, ceil(d / blockDim.x)): each thread sums dx over the tokens of one symbol.
extern "C" __global__ void embed_bwd(const int* idx, const float* dx, float* dE, int N, int d) {
    int v = blockIdx.x;
    int f = blockIdx.y * blockDim.x + threadIdx.x;
    if (f >= d) return;
    float acc = 0.f;
    for (int n = 0; n < N; n++)
        if (idx[n] == v) acc += dx[(long)n * d + f];
    dE[(long)v * d + f] += acc;
}

// ---------------------------------------------------------------- RMSNorm

// One warp per row.
extern "C" __global__ void rmsnorm_fwd(const float* x, const float* g, float* y, float* rstd, int N, int d, float eps) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const float* xr = x + (long)warp * d;
    float s = 0.f;
    for (int i = lane; i < d; i += 32) s += xr[i] * xr[i];
    s = warp_sum(s);
    float r = rsqrtf(s / d + eps);
    float* yr = y + (long)warp * d;
    for (int i = lane; i < d; i += 32) yr[i] = xr[i] * r * g[i];
    if (lane == 0) rstd[warp] = r;
}

// Warps stride over rows; per-lane partial dg in registers (d <= 32 * 16), block-reduced in
// shared memory, one atomicAdd per block and feature. dx is accumulated (dx += ...).
#define RMS_MAXC 16
extern "C" __global__ void rmsnorm_bwd(const float* x, const float* g, const float* rstd, const float* dy,
                                       float* dx, float* dg, int N, int d) {
    extern __shared__ float sh[];  // [warps][d]
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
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
            pg[c] += dyr[i] * xr[i] * r;
        }
        dot = warp_sum(dot);
        float coef = r * r * r * dot / d;
        float* dxr = dx + (long)row * d;
        for (int i = lane; i < d; i += 32) dxr[i] += r * dyr[i] * g[i] - xr[i] * coef;
    }
    for (int i = lane, c = 0; i < d; i += 32, c++) sh[w * d + i] = pg[c];
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < nw; k++) s += sh[k * d + i];
        atomicAdd(&dg[i], s);
    }
}

// ---------------------------------------------------------------- RoPE

// Rotates q and k of every head in place; sign = -1 applies the inverse (backward).
extern "C" __global__ void rope(float* qkv, int N, int T, int H, int D, float base, float sign) {
    int half = D / 2;
    long total = (long)N * H * half;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int p = (int)(i % half);
    int h = (int)((i / half) % H);
    long n = i / ((long)half * H);
    int t = (int)(n % T);
    float freq = powf(base, -2.0f * p / D);
    float s, c;
    sincosf(sign * (float)t * freq, &s, &c);
    int d = H * D;
    float* row = qkv + n * 3 * d + h * D;
    for (int part = 0; part < 2; part++) {  // q then k
        float* v = row + part * d;
        float a = v[p], b = v[p + half];
        v[p] = a * c - b * s;
        v[p + half] = a * s + b * c;
    }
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
__device__ void attn_fwd_impl(const float* qkv, float* o, float* lse, int T, int H, int window) {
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
        int jlo = max(k0, t - window), jhi = min(min(k0 + ATT_BLOCK - 1, kmax), t);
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

// Dv[b,h,t] = sum_i dO[t, h*D+i] * O[t, h*D+i]
extern "C" __global__ void attn_bwd_pre(const float* o, const float* dO, float* Dv, int N, int T, int H, int D) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * H) return;
    int h = (int)(i % H);
    long n = i / H;
    int b = (int)(n / T), t = (int)(n % T);
    const float* orow = o + n * H * D + h * D;
    const float* drow = dO + n * H * D + h * D;
    float s = 0.f;
    for (int k = 0; k < D; k++) s += orow[k] * drow[k];
    Dv[((long)b * H + h) * T + t] = s;
}

// One thread per query row: dq = sum_j p (dp - Dv) k * scale.
template <int D>
__device__ void attn_bwd_dq_impl(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,
                                 int T, int H, int window) {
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
        int jlo = max(k0, t - window), jhi = min(min(k0 + ATT_BLOCK - 1, kmax), t);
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
                                  int T, int H, int window) {
    __shared__ float Qs[ATT_BLOCK][D];
    __shared__ float Gs[ATT_BLOCK][D];
    __shared__ float Ls[ATT_BLOCK];
    __shared__ float Ds[ATT_BLOCK];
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
            }
        }
        __syncthreads();
        if (!active) continue;
        // All threads walk the same query rows (shared-memory broadcast instead of 32-way bank
        // conflicts from per-thread start rows); invalid (t, j) pairs are masked.
        int tlo = max(t0, j0), thi = min(t0 + ATT_BLOCK - 1, tmax);
        for (int t = tlo; t <= thi; t++) {
            int r = t - t0;
            bool ok = t >= j && t - j <= window;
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
                                                                         int T, int H, int window) {            \
        attn_fwd_impl<D>(qkv, o, lse, T, H, window);                                                             \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(ATT_BLOCK)                                                      \
        attn_bwd_dq_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv, int T, \
                        int H, int window) {                                                                     \
        attn_bwd_dq_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window);                                               \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(ATT_BLOCK)                                                      \
        attn_bwd_dkv_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,      \
                         int T, int H, int window) {                                                             \
        attn_bwd_dkv_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window);                                              \
    }

ATT_INSTANCES(32)
ATT_INSTANCES(64)

// ---------------------------------------------------------------- GELU (tanh approximation)

#define GELU_C 0.7978845608028654f

extern "C" __global__ void gelu_fwd(const float* a, float* u, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float t = tanhf(GELU_C * (x + 0.044715f * x * x * x));
    u[i] = 0.5f * x * (1.f + t);
}

// du *= gelu'(a)
extern "C" __global__ void gelu_bwd(const float* a, float* du, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float t = tanhf(GELU_C * (x + 0.044715f * x * x * x));
    float g = 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * GELU_C * (1.f + 3.f * 0.044715f * x * x);
    du[i] *= g;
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
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) s += g[i] * g[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        s = warp_sum(s);
        if (threadIdx.x == 0) atomicAdd(out, s);
    }
}

// AdamW with bias correction; the gradient is multiplied by gscale (global-norm clipping).
extern "C" __global__ void adamw(float* p, const float* g, float* m, float* v, long n, float lr, float b1, float b2,
                                 float eps, float wd, float bc1, float bc2, float gscale) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = b1 * m[i] + (1.f - b1) * gi;
    float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * p[i];
    p[i] -= lr * upd;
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

__device__ __forceinline__ unsigned to_tf32(float x) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32(float c[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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
__device__ void attn_fwd_tc_impl(const float* qkv, float* o, float* lse, int T, int H, int window) {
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
                bool ok = key <= row && row - key <= window && key <= kmax;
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
        attn_fwd_tc_##D(const float* qkv, float* o, float* lse, int T, int H, int window) {                \
        attn_fwd_tc_impl<D>(qkv, o, lse, T, H, window);                                                    \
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
                                    int T, int H, int window) {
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
                bool ok = row < T && key <= row && row - key <= window && key <= kmax;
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
                                     int T, int H, int window) {
    constexpr int LD = D + 4;
    __shared__ __align__(16) float Qs[TC_BLOCK * LD];
    __shared__ __align__(16) float Gs[TC_BLOCK * LD];
    __shared__ float Ls[TC_BLOCK];
    __shared__ float Ds[TC_BLOCK];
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
                bool ok = key < T && t >= key && t - key <= window && t <= tmax;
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
                           int T, int H, int window) {                                                          \
        attn_bwd_dq_tc_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window);                                           \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                    \
        attn_bwd_dkv_tc_##D(const float* qkv, const float* dO, const float* lse, const float* Dv, float* dqkv,  \
                            int T, int H, int window) {                                                         \
        attn_bwd_dkv_tc_impl<D>(qkv, dO, lse, Dv, dqkv, T, H, window);                                          \
    }

TC_BWD_INSTANCES(32)
TC_BWD_INSTANCES(64)
