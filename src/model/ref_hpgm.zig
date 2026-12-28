//! f64 CPU reference of HPGM with one latent level (hpgm_config.zig): forward pass, ELBO
//! terms and manual backward pass. In `relaxed` mode the loss is a smooth function of all
//! parameters for a fixed hard segmentation and is checked by finite differences; in
//! straight-through mode it is the reference for the GPU implementation (hpgm.zig).

const std = @import("std");
const ref = @import("ref.zig");
const hc = @import("hpgm_config.zig");
const HpgmConfig = hc.HpgmConfig;
const Layout = hc.Layout;
const Schedule = hc.Schedule;
const p = ref.p;
const g = ref.g;

/// Noise of one sample: logistic noise per position (boundaries) and N(0, 1) per position
/// and latent dimension (reparameterised candidates zhat_t).
pub const Noise = struct {
    logi: []const f64,
    eps: []const f64,
};

/// Optional override of the posterior samples (causality tests): hard segment ends and the
/// candidate latents are taken as given instead of being sampled from q.
pub const Override = struct {
    mend: []const u8,
    zhat: []const f64,
};

pub const Result = struct {
    /// Training objective per byte (nats): (CE + beta_m KLB + beta_z KLZ_eff + mu sum q) / N.
    loss: f64,
    /// Per byte (nats), beta = 1, without free bits: CE, boundary KL, latent KL.
    ce: f64,
    klb: f64,
    klz: f64,
    segments: usize,
};

/// Per-position values of the last forward pass (tests and diagnostics).
pub const Last = struct {
    mend: []u8 = &.{},
    lq: []f64 = &.{},
    lp: []f64 = &.{},
    kl: []f64 = &.{},
    logits: []f64 = &.{},
    mu_q: []f64 = &.{},
};

pub const RefHpgm = struct {
    arena: std.heap.ArenaAllocator,
    c: HpgmConfig,
    lay: *const Layout,
    B: usize,
    T: usize,
    last: Last = .{},

    pub fn init(gpa: std.mem.Allocator, c: HpgmConfig, lay: *const Layout, B: usize, T: usize) RefHpgm {
        return .{ .arena = .init(gpa), .c = c, .lay = lay, .B = B, .T = T };
    }

    pub fn deinit(self: *RefHpgm) void {
        self.arena.deinit();
    }

    fn zeros(self: *RefHpgm, n: usize) ![]f64 {
        const s = try self.arena.allocator().alloc(f64, n);
        @memset(s, 0);
        return s;
    }

    fn sigmoid(x: f64) f64 {
        return 1 / (1 + @exp(-x));
    }

    /// log sigmoid(x), stable.
    fn logSigmoid(x: f64) f64 {
        return if (x >= 0) -std.math.log1p(@exp(-x)) else x - std.math.log1p(@exp(x));
    }

    /// Soft bound of log sigma: 4 tanh(raw / 4).
    fn bound(raw: f64) f64 {
        return 4 * std.math.tanh(raw / 4);
    }

    pub fn lossAndGrad(self: *RefHpgm, params: []const f64, inputs: []const u32, targets: []const u32, noise: Noise, sched: Schedule, override: ?Override, grad: ?[]f64) !Result {
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const c = self.c;
        const lay = self.lay;
        const B = self.B;
        const T = self.T;
        const N = B * T;
        const d: usize = c.d_model;
        const dz: usize = c.d_z;
        const zpd: usize = c.zParamDim();
        const dh: usize = c.d_hazard;
        const V: usize = 256;
        const kap: usize = c.lookahead;
        const kz: usize = c.z_lookahead;
        const nf: f64 = @floatFromInt(N);
        const tau: f64 = sched.tau;
        const fb: f64 = sched.free_bits;
        const dm: ref.StackDims = .{ .d = d, .ff = c.d_ff, .H = c.n_heads, .rope_base = c.rope_base, .eps = c.eps };
        var w_enc: [64]u32 = undefined;
        var w_post: [64]u32 = undefined;
        var w_dec: [64]u32 = undefined;
        var w_main: [64]u32 = undefined;
        for (0..64) |i| {
            w_enc[i] = c.enc_window;
            w_post[i] = c.post_window;
            w_dec[i] = c.dec_window;
            w_main[i] = std.math.maxInt(u32);
        }
        const clampT = struct {
            fn f(t: usize, k: usize, TT: usize) usize {
                return @min(t + k, TT - 1);
            }
        }.f;

        // ---- encoder and posterior encoder ----
        const x0 = try self.zeros(N * d);
        for (0..N) |n| @memcpy(x0[n * d ..][0..d], p(params, lay.emb)[inputs[n] * d ..][0..d]);
        const enc = try ref.stackForward(a, params, lay.enc, w_enc[0..lay.enc.len], dm, x0, B, T);
        const h = enc.out;
        const post = try ref.stackForward(a, params, lay.post, w_post[0..lay.post.len], dm, h, B, T);
        const xin = try self.zeros(N * d);
        const rxi = try self.zeros(N);
        ref.rmsnorm(post.out, p(params, lay.g_xi), xin, rxi, N, d, c.eps);

        // ---- posterior boundary head ----
        const lq_raw = try self.zeros(N);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            const rb = (b * T + clampT(t, 1 + kap, T)) * d;
            var s: f64 = 0;
            for (0..d) |f| s += xin[rb + f] * p(params, lay.w_qb)[f];
            lq_raw[i] = s;
        };

        // ---- boundary scan (sequential per document) ----
        const lq = try self.zeros(N);
        const cnt = try a.alloc(usize, N);
        const valid = try a.alloc(bool, N);
        const mend = try a.alloc(u8, N);
        const y = try self.zeros(N);
        const sfw = try self.zeros(N); // start indicator used in the forward pass
        const kid = try a.alloc(usize, N);
        const starts = try a.alloc(usize, N);
        const kcount = try a.alloc(usize, B);
        var segments: usize = 0;
        for (0..B) |b| {
            var cc: usize = 0;
            var j: usize = 0;
            for (0..T) |t| {
                const i = b * T + t;
                const start = t == 0 or mend[i - 1] == 1;
                if (start) {
                    if (t > 0) j += 1;
                    starts[b * T + j] = t;
                }
                kid[i] = j;
                const s_soft = if (t == 0) 1 else y[i - 1];
                sfw[i] = if (t == 0) 1 else if (c.relaxed) s_soft else @floatFromInt(mend[i - 1]);
                cc += 1;
                cnt[i] = cc;
                const forced = t == T - 1 or cc >= c.n_max;
                valid[i] = !forced;
                lq[i] = lq_raw[i] + p(params, lay.b_q)[cc - 1];
                if (forced) {
                    mend[i] = 1;
                    y[i] = 1;
                } else {
                    const v = lq[i] + noise.logi[i];
                    mend[i] = if (override) |o| o.mend[i] else @intFromBool(v > 0);
                    y[i] = sigmoid(v / tau);
                }
                if (mend[i] == 1) cc = 0;
            }
            kcount[b] = j + 1;
            segments += j + 1;
        }

        // ---- posterior latent head ----
        const xz = try self.zeros(N * d);
        if (c.pool_z) {
            for (0..B) |b| {
                const K = kcount[b];
                for (0..K) |j| {
                    const a0 = starts[b * T + j];
                    const e0 = (if (j + 1 < K) starts[b * T + j + 1] else T) - 1;
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(e0 - a0 + 1));
                    for (a0..e0 + 1) |u| {
                        const src = (b * T + clampT(u, 1, T)) * d;
                        for (0..d) |f| xz[(b * T + a0) * d + f] += xin[src + f] * inv;
                    }
                }
            }
        } else {
            for (0..B) |b| for (0..T) |t| {
                const i = b * T + t;
                const rz = (b * T + clampT(t, kz, T)) * d;
                @memcpy(xz[i * d ..][0..d], xin[rz..][0..d]);
            };
        }
        const QZ = try self.zeros(N * zpd);
        for (0..N) |i| {
            for (0..zpd) |o| {
                var acc: f64 = p(params, lay.b_qz)[o];
                for (0..d) |f| acc += xz[i * d + f] * p(params, lay.w_qz)[f * zpd + o];
                QZ[i * zpd + o] = acc;
            }
        }
        const mu_q = try self.zeros(N * dz);
        const lam_q = try self.zeros(N * dz);
        const y_cat = try self.zeros(N * dz);
        const zhat = try self.zeros(N * dz);
        if (c.z_cat) {
            for (0..N) |i| {
                var mq: f64 = -std.math.inf(f64);
                var mv: f64 = -std.math.inf(f64);
                var best_v: f64 = -std.math.inf(f64);
                var best_k: usize = 0;
                for (0..dz) |f| {
                    const a_f = QZ[i * dz + f];
                    const v_f = a_f + noise.eps[i * dz + f];
                    mq = @max(mq, a_f);
                    mv = @max(mv, v_f / tau);
                    if (v_f > best_v) {
                        best_v = v_f;
                        best_k = f;
                    }
                }
                var sq: f64 = 0;
                var sv: f64 = 0;
                for (0..dz) |f| {
                    sq += @exp(QZ[i * dz + f] - mq);
                    sv += @exp((QZ[i * dz + f] + noise.eps[i * dz + f]) / tau - mv);
                }
                for (0..dz) |f| {
                    mu_q[i * dz + f] = @exp(QZ[i * dz + f] - mq) / sq;
                    y_cat[i * dz + f] = @exp((QZ[i * dz + f] + noise.eps[i * dz + f]) / tau - mv) / sv;
                    if (override) |o| {
                        zhat[i * dz + f] = o.zhat[i * dz + f];
                    } else if (c.relaxed) {
                        zhat[i * dz + f] = y_cat[i * dz + f];
                    } else {
                        zhat[i * dz + f] = if (f == best_k) 1.0 else 0.0;
                    }
                }
            }
        } else {
            for (0..N) |i| for (0..dz) |f| {
                mu_q[i * dz + f] = QZ[i * 2 * dz + f];
                lam_q[i * dz + f] = bound(QZ[i * 2 * dz + dz + f]);
                zhat[i * dz + f] = if (override) |o| o.zhat[i * dz + f] else mu_q[i * dz + f] + @exp(lam_q[i * dz + f]) * noise.eps[i * dz + f];
            };
        }

        // ---- zbar (copy / update) ----
        const zbar = try self.zeros(N * dz);
        const zprev = try self.zeros(N * dz);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            for (0..dz) |f| {
                const prev = if (t > 0) zbar[(i - 1) * dz + f] else 0;
                zprev[i * dz + f] = prev;
                zbar[i * dz + f] = sfw[i] * zhat[i * dz + f] + (1 - sfw[i]) * prev;
            }
        };

        // ---- main network over segments ----
        const mains = try a.alloc(ref.StackCache, B);
        const U = try self.zeros(N * d);
        for (0..B) |b| {
            const K = kcount[b];
            const X = try self.zeros(K * d);
            for (0..K) |j| {
                const ai = b * T + starts[b * T + j];
                for (0..d) |f| {
                    var s: f64 = 0;
                    if (!c.strict) {
                        if (c.pool_main and j > 0) {
                            const a0 = starts[b * T + j - 1];
                            const a1 = starts[b * T + j];
                            var acc_h: f64 = 0;
                            for (a0 + 1 .. a1 + 1) |tt| acc_h += h[(b * T + tt) * d + f];
                            s = acc_h / @as(f64, @floatFromInt(a1 - a0));
                        } else {
                            s = h[ai * d + f];
                        }
                    }
                    for (0..dz) |e| s += zprev[ai * dz + e] * p(params, lay.w_zm)[e * d + f];
                    X[j * d + f] = s;
                }
            }
            mains[b] = try ref.stackForward(a, params, lay.main, w_main[0..lay.main.len], dm, X, 1, K);
            for (0..T) |t| {
                const i = b * T + t;
                @memcpy(U[i * d ..][0..d], mains[b].out[kid[i] * d ..][0..d]);
            }
        }

        // ---- prior over latents and KL ----
        const un = try self.zeros(N * d);
        const ru = try self.zeros(N);
        ref.rmsnorm(U, p(params, lay.g_u), un, ru, N, d, c.eps);
        const PZ = try self.zeros(N * zpd);
        ref.matmul(un, p(params, lay.w_pz), PZ, N, d, zpd);
        for (0..N) |i| for (0..zpd) |o| {
            PZ[i * zpd + o] += p(params, lay.b_pz)[o];
        };
        const kl = try self.zeros(N);
        if (c.z_cat) {
            for (0..N) |i| {
                var mq: f64 = -std.math.inf(f64);
                var mp: f64 = -std.math.inf(f64);
                for (0..dz) |f| {
                    mq = @max(mq, QZ[i * dz + f]);
                    mp = @max(mp, PZ[i * dz + f]);
                }
                var sq: f64 = 0;
                var sp: f64 = 0;
                for (0..dz) |f| {
                    sq += @exp(QZ[i * dz + f] - mq);
                    sp += @exp(PZ[i * dz + f] - mp);
                }
                const lseq = mq + @log(sq);
                const lsep = mp + @log(sp);
                var s: f64 = 0;
                for (0..dz) |f| {
                    const lqf = QZ[i * dz + f] - lseq;
                    const lpf = PZ[i * dz + f] - lsep;
                    s += @exp(lqf) * (lqf - lpf);
                }
                kl[i] = @max(0.0, s);
            }
        } else {
            for (0..N) |i| {
                var s: f64 = 0;
                for (0..dz) |f| {
                    const mq = mu_q[i * dz + f];
                    const lqq = lam_q[i * dz + f];
                    const mp = PZ[i * 2 * dz + f];
                    const lpp = bound(PZ[i * 2 * dz + dz + f]);
                    s += lpp - lqq + (@exp(2 * lqq) + (mq - mp) * (mq - mp)) * @exp(-2 * lpp) / 2 - 0.5;
                }
                kl[i] = s;
            }
        }

        // ---- decoder ----
        const yin = try self.zeros(N * d);
        for (0..N) |i| for (0..d) |f| {
            yin[i * d + f] = (if (c.dec_bytes) h[i * d + f] else 0) + U[i * d + f];
        };
        ref.matmulAcc(zbar, p(params, lay.w_zd), yin, N, dz, d);
        for (0..N) |i| for (0..d) |f| {
            yin[i * d + f] += p(params, lay.e_dpos)[(cnt[i] - 1) * d + f];
        };
        var dm_dec = dm;
        if (c.dec_segment) |W| {
            const lo = try a.alloc(usize, N);
            for (0..B) |b| for (0..T) |t| {
                const i = b * T + t;
                lo[i] = starts[b * T + kid[i]] -| W;
            };
            dm_dec.lo = lo;
        }
        const dec = try ref.stackForward(a, params, lay.dec, w_dec[0..lay.dec.len], dm_dec, yin, B, T);
        const hf = try self.zeros(N * d);
        const rf = try self.zeros(N);
        ref.rmsnorm(dec.out, p(params, lay.gf), hf, rf, N, d, c.eps);
        const logits = try self.zeros(N * V);
        ref.matmul(hf, p(params, lay.wout), logits, N, d, V);
        var ce: f64 = 0;
        const dlogits = try self.zeros(N * V);
        for (0..N) |n| {
            const row = logits[n * V ..][0..V];
            var m: f64 = -std.math.inf(f64);
            for (row) |v| m = @max(m, v);
            var s: f64 = 0;
            for (row) |v| s += @exp(v - m);
            const lse = m + @log(s);
            ce += lse - row[targets[n]];
            for (0..V) |v| dlogits[n * V + v] = @exp(row[v] - lse) / nf;
            dlogits[n * V + targets[n]] -= 1.0 / nf;
        }

        // ---- hazard (prior boundary) ----
        const v = try self.zeros(N * d);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            const hi = b * T + clampT(t, 1, T);
            for (0..d) |f| v[i * d + f] = h[hi * d + f] + U[i * d + f];
        };
        ref.matmulAcc(zbar, p(params, lay.w_zh), v, N, dz, d);
        for (0..N) |i| for (0..d) |f| {
            v[i * d + f] += p(params, lay.e_hpos)[(cnt[i] - 1) * d + f];
        };
        const vn = try self.zeros(N * d);
        const rv = try self.zeros(N);
        ref.rmsnorm(v, p(params, lay.g_h), vn, rv, N, d, c.eps);
        const A = try self.zeros(N * dh);
        ref.matmul(vn, p(params, lay.w_h1), A, N, d, dh);
        const Gl = try self.zeros(N * dh);
        for (A, Gl) |av, *gv| gv.* = ref.gelu(av);
        const lp = try self.zeros(N);
        ref.matmul(Gl, p(params, lay.w_h2), lp, N, dh, 1);
        for (0..N) |i| lp[i] += p(params, lay.b_p)[cnt[i] - 1];

        var klb: f64 = 0;
        for (0..N) |i| {
            if (!valid[i]) continue;
            if (c.pool_z) {
                const lw = if (mend[i] == 1) logSigmoid(lp[i]) - logSigmoid(lq[i]) else logSigmoid(-lp[i]) - logSigmoid(-lq[i]);
                klb += -lw;
            } else {
                const q = sigmoid(lq[i]);
                klb += q * (lq[i] - lp[i]) + logSigmoid(-lq[i]) - logSigmoid(-lp[i]);
            }
        }
        var qsum: f64 = 0;
        for (0..N) |i| {
            if (valid[i]) qsum += sigmoid(lq[i]);
        }
        var klz: f64 = 0;
        var klz_eff: f64 = 0;
        for (0..N) |i| {
            klz += sfw[i] * kl[i];
            klz_eff += sfw[i] * @max(fb, kl[i]);
        }
        self.last = .{ .mend = mend, .lq = lq, .lp = lp, .kl = kl, .logits = logits, .mu_q = mu_q };
        const res: Result = .{
            .loss = (ce + sched.beta_m * klb + sched.beta_z * klz_eff + sched.rate_mu * qsum) / nf + blk_bal: {
                if (!c.z_cat or sched.z_cat_bal <= 0 or segments == 0) break :blk_bal @as(f64, 0);
                var marg: [256]f64 = @splat(0);
                for (0..B) |b| for (0..kcount[b]) |j| {
                    const i = b * T + starts[b * T + j];
                    for (0..dz) |f| marg[f] += mu_q[i * dz + f];
                };
                const inv_s: f64 = 1.0 / @as(f64, @floatFromInt(segments));
                const kf: f64 = @floatFromInt(dz);
                var bal: f64 = 0;
                for (0..dz) |f| {
                    const qb = marg[f] * inv_s + 1e-7;
                    bal += qb * @log(kf * qb);
                }
                break :blk_bal @as(f64, sched.z_cat_bal) * @as(f64, @floatFromInt(segments)) * bal / nf;
            },
            .ce = ce / nf,
            .klb = klb / nf,
            .klz = klz / nf,
            .segments = segments,
        };
        const gr = grad orelse return res;
        @memset(gr, 0);

        // ================= backward =================
        // head, decoder
        ref.matmulTA(hf, dlogits, g(gr, lay.wout), N, d, V);
        const dhf = try self.zeros(N * d);
        ref.matmulTB(dlogits, p(params, lay.wout), dhf, N, V, d);
        const ddec = try self.zeros(N * d);
        ref.rmsnormBwd(dec.out, p(params, lay.gf), rf, dhf, ddec, g(gr, lay.gf), N, d);
        const dyin = try ref.stackBackward(a, params, gr, lay.dec, dm_dec, dec, ddec);
        const dh_ = try self.zeros(N * d);
        const dU = try self.zeros(N * d);
        if (c.dec_bytes) @memcpy(dh_, dyin);
        @memcpy(dU, dyin);
        const dzb = try self.zeros(N * dz);
        ref.matmulTB(dyin, p(params, lay.w_zd), dzb, N, d, dz);
        ref.matmulTA(zbar, dyin, g(gr, lay.w_zd), N, dz, d);
        for (0..N) |i| for (0..d) |f| {
            g(gr, lay.e_dpos)[(cnt[i] - 1) * d + f] += dyin[i * d + f];
        };

        // hazard
        const dlp = try self.zeros(N);
        const dlq = try self.zeros(N);
        for (0..N) |i| {
            if (!valid[i]) continue;
            const q = sigmoid(lq[i]);
            const pp = sigmoid(lp[i]);
            if (c.pool_z) {
                dlp[i] = sched.beta_m * (pp - @as(f64, @floatFromInt(mend[i]))) / nf;
                dlq[i] = (sched.beta_m * lq[i] + sched.rate_mu) * q * (1 - q) / nf;
            } else {
                dlp[i] = sched.beta_m * (pp - q) / nf;
                dlq[i] = (sched.beta_m * (lq[i] - lp[i]) + sched.rate_mu) * q * (1 - q) / nf;
            }
            g(gr, lay.b_p)[cnt[i] - 1] += dlp[i];
        }
        ref.matmulTA(Gl, dlp, g(gr, lay.w_h2), N, dh, 1);
        const dA = try self.zeros(N * dh);
        for (0..N) |i| for (0..dh) |k| {
            dA[i * dh + k] = dlp[i] * p(params, lay.w_h2)[k] * ref.geluGrad(A[i * dh + k]);
        };
        ref.matmulTA(vn, dA, g(gr, lay.w_h1), N, d, dh);
        const dvn = try self.zeros(N * d);
        ref.matmulTB(dA, p(params, lay.w_h1), dvn, N, dh, d);
        const dv = try self.zeros(N * d);
        ref.rmsnormBwd(v, p(params, lay.g_h), rv, dvn, dv, g(gr, lay.g_h), N, d);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            const hi = b * T + clampT(t, 1, T);
            for (0..d) |f| {
                dh_[hi * d + f] += dv[i * d + f];
                dU[i * d + f] += dv[i * d + f];
            }
        };
        const tmpz = try self.zeros(N * dz);
        ref.matmulTB(dv, p(params, lay.w_zh), tmpz, N, d, dz);
        for (dzb, tmpz) |*u, w| u.* += w;
        ref.matmulTA(zbar, dv, g(gr, lay.w_zh), N, dz, d);
        for (0..N) |i| for (0..d) |f| {
            g(gr, lay.e_hpos)[(cnt[i] - 1) * d + f] += dv[i * d + f];
        };

        // latent KL
        const dmu_q = try self.zeros(N * dz);
        const dlam_q = try self.zeros(N * dz);
        const dQZ = try self.zeros(N * zpd);
        const dPZ = try self.zeros(N * zpd);
        const dys = try self.zeros(N);
        for (0..N) |i| {
            const w = sched.beta_z * sfw[i] / nf;
            const active = !(fb > 0 and kl[i] < fb);
            dys[i] += sched.beta_z * @max(fb, kl[i]) / nf;
            if (!active) continue;
            if (c.z_cat) {
                var mq: f64 = -std.math.inf(f64);
                var mp: f64 = -std.math.inf(f64);
                for (0..dz) |f| {
                    mq = @max(mq, QZ[i * dz + f]);
                    mp = @max(mp, PZ[i * dz + f]);
                }
                var sq: f64 = 0;
                var sp: f64 = 0;
                for (0..dz) |f| {
                    sq += @exp(QZ[i * dz + f] - mq);
                    sp += @exp(PZ[i * dz + f] - mp);
                }
                const lseq = mq + @log(sq);
                const lsep = mp + @log(sp);
                var kl_exact: f64 = 0;
                for (0..dz) |f| {
                    const lqf = QZ[i * dz + f] - lseq;
                    const lpf = PZ[i * dz + f] - lsep;
                    kl_exact += @exp(lqf) * (lqf - lpf);
                }
                for (0..dz) |f| {
                    const lqf = QZ[i * dz + f] - lseq;
                    const lpf = PZ[i * dz + f] - lsep;
                    const qk = @exp(lqf);
                    const pk = @exp(lpf);
                    dQZ[i * dz + f] += w * qk * ((lqf - lpf) - kl_exact);
                    dPZ[i * dz + f] = w * (pk - qk);
                }
            } else {
                for (0..dz) |f| {
                    const mq = mu_q[i * dz + f];
                    const lqq = lam_q[i * dz + f];
                    const mp = PZ[i * 2 * dz + f];
                    const lpp = bound(PZ[i * 2 * dz + dz + f]);
                    const e = @exp(-2 * lpp);
                    const diff = mq - mp;
                    dmu_q[i * dz + f] += w * diff * e;
                    dlam_q[i * dz + f] += w * (-1 + @exp(2 * lqq - 2 * lpp));
                    dPZ[i * 2 * dz + f] = -w * diff * e;
                    const dlam_p = w * (1 - (@exp(2 * lqq) + diff * diff) * e);
                    dPZ[i * 2 * dz + dz + f] = dlam_p * (1 - (lpp / 4) * (lpp / 4));
                }
            }
        }
        for (0..N) |i| for (0..zpd) |o| {
            g(gr, lay.b_pz)[o] += dPZ[i * zpd + o];
        };
        ref.matmulTA(un, dPZ, g(gr, lay.w_pz), N, d, zpd);
        const dun = try self.zeros(N * d);
        ref.matmulTB(dPZ, p(params, lay.w_pz), dun, N, zpd, d);
        const dUn = try self.zeros(N * d);
        ref.rmsnormBwd(U, p(params, lay.g_u), ru, dun, dUn, g(gr, lay.g_u), N, d);
        for (dU, dUn) |*u, w| u.* += w;

        // main network
        const dzprev = try self.zeros(N * dz);
        for (0..B) |b| {
            const K = kcount[b];
            const du = try self.zeros(K * d);
            for (0..T) |t| {
                const i = b * T + t;
                for (0..d) |f| du[kid[i] * d + f] += dU[i * d + f];
            }
            const dX = try ref.stackBackward(a, params, gr, lay.main, dm, mains[b], du);
            for (0..K) |j| {
                const ai = b * T + starts[b * T + j];
                if (!c.strict) {
                    if (c.pool_main and j > 0) {
                        const a0 = starts[b * T + j - 1];
                        const a1 = starts[b * T + j];
                        const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                        for (a0 + 1 .. a1 + 1) |tt| for (0..d) |f| {
                            dh_[(b * T + tt) * d + f] += dX[j * d + f] * inv;
                        };
                    } else {
                        for (0..d) |f| {
                            dh_[ai * d + f] += dX[j * d + f];
                        }
                    }
                }
                for (0..dz) |e| {
                    var s: f64 = 0;
                    for (0..d) |f| {
                        s += dX[j * d + f] * p(params, lay.w_zm)[e * d + f];
                        g(gr, lay.w_zm)[e * d + f] += zprev[ai * dz + e] * dX[j * d + f];
                    }
                    dzprev[ai * dz + e] = s;
                }
            }
        }

        // zbar recursion (reverse)
        const dzhat = try self.zeros(N * dz);
        const carry = try self.zeros(dz);
        for (0..B) |b| {
            @memset(carry, 0);
            var t = T;
            while (t > 0) {
                t -= 1;
                const i = b * T + t;
                var dot: f64 = 0;
                for (0..dz) |f| {
                    var G = dzb[i * dz + f] + carry[f];
                    if (t + 1 < T) G += dzprev[(i + 1) * dz + f];
                    dzhat[i * dz + f] += sfw[i] * G;
                    if (t > 0) dot += G * (zhat[i * dz + f] - zbar[(i - 1) * dz + f]);
                    carry[f] = (1 - sfw[i]) * G;
                }
                if (t > 0) dys[i] += dot;
            }
        }
        // straight-through into the boundary logits: s_t = m_{t-1}
        if (sched.freeze_boundaries) @memset(dlq, 0);
        if (!sched.freeze_boundaries) for (0..B) |b| for (1..T) |t| {
            const i = b * T + t;
            if (!valid[i - 1]) continue;
            dlq[i - 1] += dys[i] * y[i - 1] * (1 - y[i - 1]) / tau;
        };

        // reparameterisation (with an override the latents are constants)
        if (override == null) {
            if (c.z_cat) {
                for (0..N) |i| {
                    var dot: f64 = 0;
                    for (0..dz) |f| dot += y_cat[i * dz + f] * dzhat[i * dz + f];
                    for (0..dz) |f| dQZ[i * dz + f] += (y_cat[i * dz + f] / tau) * (dzhat[i * dz + f] - dot);
                }
                if (sched.z_cat_bal > 0 and segments > 0) {
                    var marg: [256]f64 = @splat(0);
                    for (0..B) |b| for (0..kcount[b]) |j| {
                        const i = b * T + starts[b * T + j];
                        for (0..dz) |f| marg[f] += mu_q[i * dz + f];
                    };
                    const inv_s: f64 = 1.0 / @as(f64, @floatFromInt(segments));
                    const bscale: f64 = @as(f64, sched.z_cat_bal) / nf;
                    var lg: [256]f64 = @splat(0);
                    for (0..dz) |f| lg[f] = @log(marg[f] * inv_s + 1e-7);
                    for (0..B) |b| for (0..kcount[b]) |j| {
                        const i = b * T + starts[b * T + j];
                        var dot: f64 = 0;
                        for (0..dz) |f| dot += mu_q[i * dz + f] * lg[f];
                        for (0..dz) |f| dQZ[i * dz + f] += bscale * mu_q[i * dz + f] * (lg[f] - dot);
                    };
                }
            } else {
                for (0..N * dz) |k| {
                    dmu_q[k] += dzhat[k];
                    dlam_q[k] += dzhat[k] * @exp(lam_q[k]) * noise.eps[k];
                }
            }
        }
        if (!c.z_cat) {
            for (0..N) |i| {
                for (0..dz) |f| {
                    dQZ[i * 2 * dz + f] = dmu_q[i * dz + f];
                    const lv = lam_q[i * dz + f];
                    dQZ[i * 2 * dz + dz + f] = dlam_q[i * dz + f] * (1 - (lv / 4) * (lv / 4));
                }
            }
        }
        const dxz = try self.zeros(N * d);
        const dxin = try self.zeros(N * d);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            for (0..zpd) |o| {
                const go = dQZ[i * zpd + o];
                g(gr, lay.b_qz)[o] += go;
                for (0..d) |f| {
                    g(gr, lay.w_qz)[f * zpd + o] += xz[i * d + f] * go;
                    dxz[i * d + f] += go * p(params, lay.w_qz)[f * zpd + o];
                }
            }
            const rb = (b * T + clampT(t, 1 + kap, T)) * d;
            g(gr, lay.b_q)[cnt[i] - 1] += dlq[i];
            for (0..d) |f| {
                g(gr, lay.w_qb)[f] += xin[rb + f] * dlq[i];
                dxin[rb + f] += dlq[i] * p(params, lay.w_qb)[f];
            }
        };
        if (c.pool_z) {
            for (0..B) |b| {
                const K = kcount[b];
                for (0..K) |j| {
                    const a0 = starts[b * T + j];
                    const e0 = (if (j + 1 < K) starts[b * T + j + 1] else T) - 1;
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(e0 - a0 + 1));
                    for (a0..e0 + 1) |u| {
                        const dst = (b * T + clampT(u, 1, T)) * d;
                        for (0..d) |f| dxin[dst + f] += dxz[(b * T + a0) * d + f] * inv;
                    }
                }
            }
        } else {
            for (0..B) |b| for (0..T) |t| {
                const i = b * T + t;
                const rz = (b * T + clampT(t, kz, T)) * d;
                for (0..d) |f| dxin[rz + f] += dxz[i * d + f];
            };
        }
        const dxi = try self.zeros(N * d);
        ref.rmsnormBwd(post.out, p(params, lay.g_xi), rxi, dxin, dxi, g(gr, lay.g_xi), N, d);
        const dh_post = try ref.stackBackward(a, params, gr, lay.post, dm, post, dxi);
        for (dh_, dh_post) |*u, w| u.* += w;
        const dx0 = try ref.stackBackward(a, params, gr, lay.enc, dm, enc, dh_);
        const demb = g(gr, lay.emb);
        for (0..N) |n| {
            for (0..d) |f| demb[inputs[n] * d + f] += dx0[n * d + f];
        }
        return res;
    }
};

pub const test_config: HpgmConfig = .{
    .d_model = 64,
    .n_heads = 2,
    .d_ff = 64,
    .enc_layers = 1,
    .post_layers = 1,
    .main_layers = 1,
    .dec_layers = 1,
    .enc_window = 3,
    .post_window = 3,
    .dec_window = 3,
    .d_z = 4,
    .d_hazard = 8,
    .n_max = 4,
    .lookahead = 1,
    .z_lookahead = 2,
    .seq_len = 13,
};

/// test_config with the segment-masked decoder and B-strict.
pub const test_config_seg: HpgmConfig = blk: {
    var c = test_config;
    c.dec_segment = 1;
    c.strict = true;
    break :blk c;
};

/// Parameters for tests: standard init, then perturbations so that boundaries depend on the
/// data, latent heads and norm gains are not at their trivial initial values.
pub fn testParams(lay: *const Layout, c: HpgmConfig, out: []f64, seed: u64) void {
    const Rng = @import("../core/rng.zig").Rng;
    const p32 = std.heap.page_allocator.alloc(f32, lay.total) catch unreachable;
    defer std.heap.page_allocator.free(p32);
    hc.initParams(lay, c, p32, seed);
    var rng = Rng.init(seed + 100);
    for (out, p32) |*o, v| o.* = v;
    const Tensor = @import("config.zig").Tensor;
    for ([_]Tensor{ lay.w_qb, lay.w_qz, lay.w_pz, lay.w_zm, lay.w_zd, lay.w_zh, lay.w_h1, lay.w_h2 }) |t| {
        for (out[t.off..][0..t.len()]) |*x| x.* += (rng.uniform() - 0.5) * 0.8;
    }
    for ([_]Tensor{ lay.b_qz, lay.b_pz, lay.b_q, lay.b_p }) |t| {
        for (out[t.off..][0..t.len()]) |*x| x.* += (rng.uniform() - 0.5) * 1.0;
    }
    for (lay.tensors) |t| {
        if (t.rows != 1 or t.off == lay.b_qz.off or t.off == lay.b_pz.off or t.off == lay.b_q.off or t.off == lay.b_p.off) continue;
        for (out[t.off..][0..t.len()]) |*x| x.* += (rng.uniform() - 0.5) * 0.4;
    }
}

pub fn testNoise(rng: anytype, logi: []f64, eps: []f64) void {
    for (logi) |*x| {
        const u = @min(@max(rng.uniform(), 1e-12), 1 - 1e-12);
        x.* = @log(u) - @log(1 - u);
    }
    for (eps) |*x| {
        const u_1 = @max(rng.uniform(), 1e-300);
        const u_2 = rng.uniform();
        x.* = @sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2);
    }
}

pub fn testNoiseCat(rng: anytype, logi: []f64, gumbel: []f64) void {
    for (logi) |*x| {
        const u = @min(@max(rng.uniform(), 1e-12), 1 - 1e-12);
        x.* = @log(u) - @log(1 - u);
    }
    for (gumbel) |*x| {
        const u = @min(@max(rng.uniform(), 1e-12), 1 - 1e-12);
        x.* = -@log(-@log(u));
    }
}

const test_sched: Schedule = .{ .beta_m = 0.7, .beta_z = 0.9, .free_bits = 0, .tau = 0.7, .rate_mu = -0.3 };

test "HPGM reference gradients match finite differences (relaxed mode, B-res)" {
    try fdCheck(.{});
}

test "HPGM reference gradients match finite differences (relaxed mode, B-strict)" {
    try fdCheck(.{ .strict = true });
}

test "HPGM reference gradients match finite differences (B-strict, segment-masked decoder)" {
    try fdCheck(.{ .strict = true, .dec_segment = 1 });
}

test "HPGM reference gradients match finite differences (boundary lookahead 3)" {
    try fdCheck(.{ .lookahead = 3 });
}

test "HPGM reference gradients match finite differences (boundary lookahead 0)" {
    try fdCheck(.{ .lookahead = 0 });
}

test "HPGM reference gradients match finite differences (decoder without bytes)" {
    try fdCheck(.{ .dec_bytes = false });
}

test "HPGM reference gradients match finite differences (pool_main)" {
    try fdCheck(.{ .pool_main = true });
}

test "HPGM reference gradients match finite differences (categorical z_cat, B-res)" {
    try fdCheck(.{ .z_cat = true });
}

test "HPGM reference gradients match finite differences (categorical z_cat, B-strict)" {
    try fdCheck(.{ .z_cat = true, .strict = true });
}

test "HPGM reference gradients match finite differences (categorical z_cat + z_cat_bal)" {
    try fdCheck(.{ .z_cat = true, .z_cat_bal = 0.6 });
}

/// Variant switches of the gradient tests.
pub const Variant = struct {
    strict: bool = false,
    pool_main: bool = false,
    pool_z: bool = false,
    z_cat: bool = false,
    z_cat_bal: f32 = 0,
    dec_segment: ?u32 = null,
    dec_bytes: bool = true,
    freeze: bool = false,
    lookahead: u32 = 1,
};

fn fdCheck(vr: Variant) !void {
    const gpa = std.testing.allocator;
    const Rng = @import("../core/rng.zig").Rng;
    var c = test_config;
    c.relaxed = true;
    c.strict = vr.strict;
    c.pool_main = vr.pool_main;
    c.pool_z = vr.pool_z;
    c.z_cat = vr.z_cat;
    c.dec_segment = vr.dec_segment;
    c.dec_bytes = vr.dec_bytes;
    c.lookahead = vr.lookahead;
    var lay = try Layout.init(gpa, c);
    defer lay.deinit(gpa);
    const B = 2;
    const T = c.seq_len;
    var r = RefHpgm.init(gpa, c, &lay, B, T);
    defer r.deinit();
    const params = try gpa.alloc(f64, lay.total);
    defer gpa.free(params);
    testParams(&lay, c, params, 7);
    const grad = try gpa.alloc(f64, lay.total);
    defer gpa.free(grad);
    var inputs: [B * 13]u32 = undefined;
    var targets: [B * 13]u32 = undefined;
    var rng = Rng.init(3);
    ref.testBatch(&rng, &inputs, &targets, B, T);
    var logi: [B * 13]f64 = undefined;
    var eps: [B * 13 * 4]f64 = undefined;
    if (vr.z_cat) testNoiseCat(&rng, &logi, &eps) else testNoise(&rng, &logi, &eps);
    const noise: Noise = .{ .logi = &logi, .eps = &eps };
    var sched = test_sched;
    sched.z_cat_bal = vr.z_cat_bal;
    const res = try r.lossAndGrad(params, &inputs, &targets, noise, sched, null, grad);
    try std.testing.expect(res.segments > B + 2 and res.segments < B * T - 2); // non-trivial segmentation
    try std.testing.expect(res.klb > 0 and res.klz > 0);
    const bnd0 = try gpa.dupe(u8, r.last.mend);
    defer gpa.free(bnd0);

    var checked: usize = 0;
    var skipped: usize = 0;
    for (lay.tensors) |t| {
        for (0..6) |_| {
            const i = t.off + @as(usize, @intCast(rng.below(t.len())));
            const old = params[i];
            const hstep = 1e-6;
            params[i] = old + hstep;
            const lp = try r.lossAndGrad(params, &inputs, &targets, noise, sched, null, null);
            const same_p = std.mem.eql(u8, bnd0, r.last.mend);
            params[i] = old - hstep;
            const lm = try r.lossAndGrad(params, &inputs, &targets, noise, sched, null, null);
            const same_m = std.mem.eql(u8, bnd0, r.last.mend);
            params[i] = old;
            if (!same_p or !same_m) {
                skipped += 1;
                continue; // a boundary flipped: not differentiable here
            }
            const num = (lp.loss - lm.loss) / (2 * hstep);
            if (@abs(num - grad[i]) > 1e-6 + 1e-4 * @abs(num)) {
                std.debug.print("tensor at off {d} ({d}x{d}), index {d}: numeric {e} analytic {e}\n", .{ t.off, t.rows, t.cols, i - t.off, num, grad[i] });
                return error.TestUnexpectedResult;
            }
            checked += 1;
        }
    }
    try std.testing.expect(checked > lay.tensors.len * 5);
}

test "HPGM reference: ST and relaxed gradients agree where the segmentation does not matter" {
    // The two modes differ only in the forward value of the start indicator (hard vs. relaxed
    // sample); with saturated relaxed samples (tau -> 0) the losses must coincide.
    const gpa = std.testing.allocator;
    const Rng = @import("../core/rng.zig").Rng;
    var lay = try Layout.init(gpa, test_config);
    defer lay.deinit(gpa);
    const B = 2;
    const T = test_config.seq_len;
    const params = try gpa.alloc(f64, lay.total);
    defer gpa.free(params);
    testParams(&lay, test_config, params, 9);
    var inputs: [B * 13]u32 = undefined;
    var targets: [B * 13]u32 = undefined;
    var rng = Rng.init(4);
    ref.testBatch(&rng, &inputs, &targets, B, T);
    var logi: [B * 13]f64 = undefined;
    var eps: [B * 13 * 4]f64 = undefined;
    testNoise(&rng, &logi, &eps);
    const noise: Noise = .{ .logi = &logi, .eps = &eps };
    var sched = test_sched;
    sched.tau = 1e-4;
    var r_st = RefHpgm.init(gpa, test_config, &lay, B, T);
    defer r_st.deinit();
    var crel = test_config;
    crel.relaxed = true;
    var r_rel = RefHpgm.init(gpa, crel, &lay, B, T);
    defer r_rel.deinit();
    const a = try r_st.lossAndGrad(params, &inputs, &targets, noise, sched, null, null);
    const b = try r_rel.lossAndGrad(params, &inputs, &targets, noise, sched, null, null);
    try std.testing.expectEqual(a.segments, b.segments);
    try std.testing.expectApproxEqRel(a.loss, b.loss, 1e-9);
}

test "HPGM reference is causal (prior given the latents, posterior within its lookahead)" {
    const gpa = std.testing.allocator;
    const Rng = @import("../core/rng.zig").Rng;
    const c = test_config;
    var lay = try Layout.init(gpa, c);
    defer lay.deinit(gpa);
    const B = 1;
    const T = c.seq_len;
    const N = B * T;
    const dz: usize = c.d_z;
    const params = try gpa.alloc(f64, lay.total);
    defer gpa.free(params);
    testParams(&lay, c, params, 11);
    var r = RefHpgm.init(gpa, c, &lay, B, T);
    defer r.deinit();
    var rng = Rng.init(5);
    var inputs: [13]u32 = undefined;
    var targets: [13]u32 = undefined;
    ref.testBatch(&rng, &inputs, &targets, B, T);
    var logi: [13]f64 = undefined;
    var eps: [13 * 4]f64 = undefined;
    testNoise(&rng, &logi, &eps);
    const noise: Noise = .{ .logi = &logi, .eps = &eps };
    // fixed segmentation (ends at 2, 5, 6, 9, 12) and latents
    var mend: [13]u8 = @splat(0);
    for ([_]usize{ 2, 5, 6, 9, 12 }) |e| mend[e] = 1;
    var zh: [13 * 4]f64 = undefined;
    for (&zh) |*z| z.* = rng.uniform() - 0.5;
    const ov: Override = .{ .mend = &mend, .zhat = &zh };

    _ = try r.lossAndGrad(params, &inputs, &targets, noise, test_sched, ov, null);
    const logits0 = try gpa.dupe(f64, r.last.logits);
    defer gpa.free(logits0);
    const lp0 = try gpa.dupe(f64, r.last.lp);
    defer gpa.free(lp0);
    _ = try r.lossAndGrad(params, &inputs, &targets, noise, test_sched, null, null);
    const lq0 = try gpa.dupe(f64, r.last.lq);
    defer gpa.free(lq0);
    const muq0 = try gpa.dupe(f64, r.last.mu_q);
    defer gpa.free(muq0);

    for ([_]usize{ 3, 7, 10 }) |u| {
        // change every input from position u on (bytes b_{u-1} ...)
        var inp2 = inputs;
        for (u..T) |t| inp2[t] = 'a' + @as(u32, @intCast((inputs[t] - 'a' + 1 + t % 3) % 4));
        _ = try r.lossAndGrad(params, &inp2, &targets, noise, test_sched, ov, null);
        // prior: logits at t use inputs <= t; the hazard at t uses inputs <= t + 1
        for (0..u) |t| for (0..256) |k| try std.testing.expectEqual(logits0[t * 256 + k], r.last.logits[t * 256 + k]);
        for (0..u - 1) |t| try std.testing.expectEqual(lp0[t], r.last.lp[t]);
        // and the change is visible at u (the test would be vacuous otherwise)
        var diff = false;
        for (0..256) |k| diff = diff or logits0[u * 256 + k] != r.last.logits[u * 256 + k];
        try std.testing.expect(diff);
        // posterior: q(m_t) uses inputs <= t + 1 + kappa, q(zhat_t) inputs <= t + kappa_z
        _ = try r.lossAndGrad(params, &inp2, &targets, noise, test_sched, null, null);
        for (0..N) |t| {
            if (t + 1 + c.lookahead < u) try std.testing.expectEqual(lq0[t], r.last.lq[t]);
            if (t + c.z_lookahead < u) for (0..dz) |f| try std.testing.expectEqual(muq0[t * dz + f], r.last.mu_q[t * dz + f]);
        }
    }
}
