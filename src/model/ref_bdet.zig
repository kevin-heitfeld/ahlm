//! f64 CPU reference of B-det (bdet_config.zig): forward, loss and manual backward. With
//! `exact_confidence` the model is a smooth function of all parameters (for fixed boundary
//! decisions) and is checked by finite differences; with the straight-through estimator it is
//! the reference for the GPU implementation (bdet.zig).

const std = @import("std");
const ref = @import("ref.zig");
const bc = @import("bdet_config.zig");
const BdetConfig = bc.BdetConfig;
const Layout = bc.Layout;
const auxmod = @import("auxpred.zig");
const p = ref.p;
const g = ref.g;

pub const Result = struct {
    loss: f64, // cross-entropy + ratio_weight * ratio loss (+ ratio2 + aux unless probing)
    ce: f64, // mean cross-entropy (nats)
    aux: f64 = 0, // aux weight * L_aux
    chunks: usize,
    chunks2: usize = 0,
};

pub const RefBdet = struct {
    arena: std.heap.ArenaAllocator,
    c: BdetConfig,
    lay: *const Layout,
    B: usize,
    T: usize,
    /// Boundary pattern of the last forward pass (B*T), for tests.
    last_bnd: []u8 = &.{},
    /// Level-2 boundary pattern of the last forward pass (concatenated over B sequences, len = chunks), for tests.
    last_bnd2: []u8 = &.{},
    /// Auxiliary targets of the last forward pass (per sequence), and an override for
    /// finite-difference tests: the targets are stop-gradient, so the check holds them fixed.
    last_targets: []const []const f64 = &.{},
    fixed_targets: ?[]const []const f64 = null,

    pub fn init(gpa: std.mem.Allocator, c: BdetConfig, lay: *const Layout, B: usize, T: usize) RefBdet {
        return .{ .arena = .init(gpa), .c = c, .lay = lay, .B = B, .T = T };
    }

    pub fn deinit(self: *RefBdet) void {
        self.arena.deinit();
    }

    fn zeros(self: *RefBdet, n: usize) ![]f64 {
        const s = try self.arena.allocator().alloc(f64, n);
        @memset(s, 0);
        return s;
    }

    pub fn lossAndGrad(self: *RefBdet, params: []const f64, inputs: []const u32, targets: []const u32, grad: ?[]f64) !Result {
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const c = self.c;
        const lay = self.lay;
        const B = self.B;
        const T = self.T;
        const N = B * T;
        const d: usize = c.d_model;
        const V: usize = 256;
        const dm: ref.StackDims = .{ .d = d, .ff = c.d_ff, .H = c.n_heads, .rope_base = c.rope_base, .eps = c.eps };
        var w_enc: [64]u32 = undefined;
        var w_mid: [64]u32 = undefined;
        var w_dec2: [64]u32 = undefined;
        var w_dec: [64]u32 = undefined;
        var w_main: [64]u32 = undefined;
        for (0..64) |i| {
            w_enc[i] = c.enc_window;
            w_mid[i] = c.mid_window;
            w_dec2[i] = c.effectiveDec2Window();
            w_dec[i] = c.dec_window;
            w_main[i] = std.math.maxInt(u32);
        }
        const has_l2 = c.hasLevel2();

        // ---- encoder ----
        const x0 = try self.zeros(N * d);
        for (0..N) |n| @memcpy(x0[n * d ..][0..d], p(params, lay.emb)[inputs[n] * d ..][0..d]);
        const enc = try ref.stackForward(a, params, lay.enc, w_enc[0..lay.enc.len], dm, x0, B, T);
        const h = enc.out;

        // ---- routing ----
        const qr = try self.zeros(N * d);
        const kr = try self.zeros(N * d);
        ref.matmul(h, p(params, lay.wq), qr, N, d, d);
        ref.matmul(h, p(params, lay.wk), kr, N, d, d);
        const prob = try self.zeros(N);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            if (t == 0) {
                prob[i] = 1;
                continue;
            }
            var qk: f64 = 0;
            var qq: f64 = 0;
            var kk: f64 = 0;
            for (0..d) |f| {
                qk += qr[i * d + f] * kr[(i - 1) * d + f];
                qq += qr[i * d + f] * qr[i * d + f];
                kk += kr[(i - 1) * d + f] * kr[(i - 1) * d + f];
            }
            prob[i] = 0.5 * (1 - qk / @sqrt(qq * kk + 1e-12));
        };
        // ---- segmentation ----
        const bnd = try a.alloc(u8, N);
        const cid = try a.alloc(usize, N);
        const starts = try a.alloc(usize, N);
        const kcount = try a.alloc(usize, B);
        var chunks: usize = 0;
        for (0..B) |b| {
            var j: usize = 0;
            var len: usize = 0;
            var first = true;
            for (0..T) |t| {
                const i = b * T + t;
                const s = t == 0 or prob[i] >= 0.5 or len >= c.n_max;
                bnd[i] = @intFromBool(s);
                if (s) {
                    if (!first) j += 1;
                    first = false;
                    len = 0;
                    starts[b * T + j] = t;
                }
                len += 1;
                cid[i] = j;
            }
            kcount[b] = j + 1;
            chunks += j + 1;
        }
        self.last_bnd = bnd;

        // ---- main network (or L2 enc2 -> route2 -> main -> dec2) per sequence, EMA smoothing ----
        const zs = try a.alloc([]f64, B);
        const zhat = try a.alloc([]f64, B);
        const xcs = try a.alloc([]f64, B);
        const mains = try a.alloc(ref.StackCache, B);
        // Optional L2 caches per sequence
        const enc2s = try a.alloc(ref.StackCache, B);
        const dec2s = try a.alloc(ref.StackCache, B);
        const qr2s = try a.alloc([]f64, B);
        const kr2s = try a.alloc([]f64, B);
        const prob2s = try a.alloc([]f64, B);
        const bnd2s = try a.alloc([]u8, B);
        const cid2s = try a.alloc([]usize, B);
        const starts2s = try a.alloc([]usize, B);
        const kcount2 = try a.alloc(usize, B);
        const xcs2 = try a.alloc([]f64, B);
        const zhat2s = try a.alloc([]f64, B);
        const zs2s = try a.alloc([]f64, B);
        const conf2s = try a.alloc([]f64, B);
        var chunks2: usize = 0;
        var G2: f64 = 0;
        const bnd2_flat: []u8 = if (has_l2) try a.alloc(u8, chunks) else &.{};
        var bnd2_off: usize = 0;

        for (0..B) |b| {
            const K = kcount[b];
            const xc = try self.zeros(K * d);
            for (0..K) |j| {
                if (c.pool_gate and j > 0) {
                    const a0 = starts[b * T + j - 1];
                    const a1 = starts[b * T + j];
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                    const pg1 = p(params, lay.pool_g1);
                    for (0..d) |f| {
                        var s: f64 = 0;
                        for (a0 + 1 .. a1 + 1) |tt| s += h[(b * T + tt) * d + f];
                        const m = s * inv;
                        const hb = h[(b * T + a1) * d + f];
                        const al = 1.0 / (1.0 + @exp(-pg1[f]));
                        xc[j * d + f] = al * m + (1.0 - al) * hb;
                    }
                } else if (c.pool_main and j > 0) {
                    const a0 = starts[b * T + j - 1];
                    const a1 = starts[b * T + j];
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                    for (a0 + 1 .. a1 + 1) |tt| for (0..d) |f| {
                        xc[j * d + f] += h[(b * T + tt) * d + f] * inv;
                    };
                } else {
                    @memcpy(xc[j * d ..][0..d], h[(b * T + starts[b * T + j]) * d ..][0..d]);
                }
            }
            xcs[b] = xc;
            if (has_l2) {
                enc2s[b] = try ref.stackForward(a, params, lay.enc2, w_mid[0..lay.enc2.len], dm, xc, 1, K);
                const h2 = enc2s[b].out;
                const qr2 = try self.zeros(K * d);
                const kr2 = try self.zeros(K * d);
                ref.matmul(h2, p(params, lay.wq2), qr2, K, d, d);
                ref.matmul(h2, p(params, lay.wk2), kr2, K, d, d);
                qr2s[b] = qr2;
                kr2s[b] = kr2;
                const prob2 = try self.zeros(K);
                for (0..K) |t| {
                    if (t == 0) {
                        prob2[t] = 1;
                        continue;
                    }
                    var qk: f64 = 0;
                    var qq: f64 = 0;
                    var kk: f64 = 0;
                    for (0..d) |f| {
                        qk += qr2[t * d + f] * kr2[(t - 1) * d + f];
                        qq += qr2[t * d + f] * qr2[t * d + f];
                        kk += kr2[(t - 1) * d + f] * kr2[(t - 1) * d + f];
                    }
                    prob2[t] = 0.5 * (1 - qk / @sqrt(qq * kk + 1e-12));
                }
                prob2s[b] = prob2;
                for (prob2) |v| G2 += v;
                const bnd2 = try a.alloc(u8, K);
                const cid2 = try a.alloc(usize, K);
                const starts2 = try a.alloc(usize, K);
                var j2: usize = 0;
                var len2: usize = 0;
                var first2 = true;
                for (0..K) |t| {
                    const s2 = t == 0 or prob2[t] >= 0.5 or len2 >= c.n_max2;
                    bnd2[t] = @intFromBool(s2);
                    if (s2) {
                        if (!first2) j2 += 1;
                        first2 = false;
                        len2 = 0;
                        starts2[j2] = t;
                    }
                    len2 += 1;
                    cid2[t] = j2;
                }
                const K2 = j2 + 1;
                kcount2[b] = K2;
                chunks2 += K2;
                bnd2s[b] = bnd2;
                cid2s[b] = cid2;
                starts2s[b] = starts2;
                @memcpy(bnd2_flat[bnd2_off..][0..K], bnd2);
                bnd2_off += K;

                const xc2 = try self.zeros(K2 * d);
                for (0..K2) |jj| {
                    if (c.pool_gate and jj > 0) {
                        const a0 = starts2[jj - 1];
                        const a1 = starts2[jj];
                        const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                        const pg2 = p(params, lay.pool_g2);
                        for (0..d) |f| {
                            var s: f64 = 0;
                            for (a0 + 1 .. a1 + 1) |tt| s += h2[tt * d + f];
                            const m = s * inv;
                            const hb = h2[a1 * d + f];
                            const al = 1.0 / (1.0 + @exp(-pg2[f]));
                            xc2[jj * d + f] = al * m + (1.0 - al) * hb;
                        }
                    } else if (c.pool_main and jj > 0) {
                        const a0 = starts2[jj - 1];
                        const a1 = starts2[jj];
                        const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                        for (a0 + 1 .. a1 + 1) |tt| for (0..d) |f| {
                            xc2[jj * d + f] += h2[tt * d + f] * inv;
                        };
                    } else {
                        @memcpy(xc2[jj * d ..][0..d], h2[starts2[jj] * d ..][0..d]);
                    }
                }
                xcs2[b] = xc2;
                mains[b] = try ref.stackForward(a, params, lay.main, w_main[0..lay.main.len], dm, xc2, 1, K2);
                zhat2s[b] = mains[b].out;
                const zs2 = try self.zeros(K2 * d);
                for (0..K2) |jj| {
                    const P2 = prob2[starts2[jj]];
                    for (0..d) |f| {
                        const prev = if (jj > 0) zs2[(jj - 1) * d + f] else 0;
                        zs2[jj * d + f] = P2 * zhat2s[b][jj * d + f] + (1 - P2) * prev;
                    }
                }
                zs2s[b] = zs2;
                const conf2 = try self.zeros(K);
                const y2 = try self.zeros(K * d);
                for (0..K) |t| {
                    conf2[t] = if (!c.exact_confidence) 1 else if (bnd2[t] == 1) prob2[t] else 1 - prob2[t];
                    for (0..d) |f| y2[t * d + f] = h2[t * d + f] + conf2[t] * zs2[cid2[t] * d + f];
                }
                conf2s[b] = conf2;
                dec2s[b] = try ref.stackForward(a, params, lay.dec2, w_dec2[0..lay.dec2.len], dm, y2, 1, K);
                zhat[b] = dec2s[b].out;
            } else {
                mains[b] = try ref.stackForward(a, params, lay.main, w_main[0..lay.main.len], dm, xc, 1, K);
                zhat[b] = mains[b].out;
            }
            zs[b] = try self.zeros(K * d);
            for (0..K) |j| {
                const P = prob[b * T + starts[b * T + j]];
                for (0..d) |f| {
                    const prev = if (j > 0) zs[b][(j - 1) * d + f] else 0;
                    zs[b][j * d + f] = P * zhat[b][j * d + f] + (1 - P) * prev;
                }
            }
        }
        self.last_bnd2 = bnd2_flat;
        // ---- dechunk ----
        const conf = try self.zeros(N);
        const y = try self.zeros(N * d);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            conf[i] = if (!c.exact_confidence) 1 else if (bnd[i] == 1) prob[i] else 1 - prob[i];
            for (0..d) |f| y[i * d + f] = h[i * d + f] + conf[i] * zs[b][cid[i] * d + f];
        };
        // ---- decoder and head ----
        const dec = try ref.stackForward(a, params, lay.dec, w_dec[0..lay.dec.len], dm, y, B, T);
        const hf = try self.zeros(N * d);
        const rf = try self.zeros(N);
        ref.rmsnorm(dec.out, p(params, lay.gf), hf, rf, N, d, c.eps);
        const logits = try self.zeros(N * V);
        ref.matmul(hf, p(params, lay.wout), logits, N, d, V);
        var ce: f64 = 0;
        const dlogits = try self.zeros(N * V);
        const nf: f64 = @floatFromInt(N);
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
        ce /= nf;
        // ---- ratio loss ----
        const R: f64 = c.target_ratio;
        const F = @as(f64, @floatFromInt(chunks)) / nf;
        var G: f64 = 0;
        for (prob) |v| G += v;
        G /= nf;
        const ratio = R / (R - 1) * ((R - 1) * F * G + (1 - F) * (1 - G));
        var ratio2: f64 = 0;
        var dratio2: f64 = 0;
        if (has_l2) {
            const nc1: f64 = @floatFromInt(chunks);
            const R2: f64 = c.target_ratio2;
            const F2 = @as(f64, @floatFromInt(chunks2)) / nc1;
            G2 /= nc1;
            ratio2 = R2 / (R2 - 1) * ((R2 - 1) * F2 * G2 + (1 - F2) * (1 - G2));
            dratio2 = c.ratio_weight2 * R2 / (R2 - 1) * ((R2 - 1) * F2 - (1 - F2)) / nc1;
        }
        const dzaux = try a.alloc([]f64, B);
        for (0..B) |b| dzaux[b] = try self.zeros((if (has_l2) kcount2[b] else kcount[b]) * d);
        const aux_preds: []const []const f64 = if (has_l2) zhat2s else zhat;
        const aux_raw_targs: []const []const f64 = if (has_l2) xcs2 else xcs;
        self.last_targets = aux_raw_targs;
        const targ: []const []const f64 = self.fixed_targets orelse aux_raw_targs;
        const aux = auxmod.refLoss(c.aux, lay.aux, params, null, d, aux_preds, targ, dzaux);
        const res: Result = .{
            .loss = ce + c.ratio_weight * ratio + (if (has_l2) c.ratio_weight2 * ratio2 else 0) + (if (c.aux.probe) 0 else aux),
            .ce = ce,
            .aux = aux,
            .chunks = chunks,
            .chunks2 = chunks2,
        };
        const gr = grad orelse return res;
        @memset(gr, 0);
        _ = auxmod.refLoss(c.aux, lay.aux, params, gr, d, aux_preds, targ, dzaux);

        // ---------------- backward ----------------
        ref.matmulTA(hf, dlogits, g(gr, lay.wout), N, d, V);
        const dhf = try self.zeros(N * d);
        ref.matmulTB(dlogits, p(params, lay.wout), dhf, N, V, d);
        const ddec = try self.zeros(N * d);
        ref.rmsnormBwd(dec.out, p(params, lay.gf), rf, dhf, ddec, g(gr, lay.gf), N, d);
        const dy = try ref.stackBackward(a, params, gr, lay.dec, dm, dec, ddec);

        const dh = try self.zeros(N * d);
        const dprob = try self.zeros(N);
        const dzs = try a.alloc([]f64, B);
        for (0..B) |b| dzs[b] = try self.zeros(kcount[b] * d);
        for (0..B) |b| for (0..T) |t| {
            const i = b * T + t;
            var dc: f64 = 0;
            for (0..d) |f| {
                dh[i * d + f] += dy[i * d + f];
                dzs[b][cid[i] * d + f] += conf[i] * dy[i * d + f];
                dc += dy[i * d + f] * zs[b][cid[i] * d + f];
            }
            dprob[i] += if (bnd[i] == 1) dc else -dc;
        };
        for (0..B) |b| {
            const K = kcount[b];
            const dz = try self.zeros(K * d);
            var j = K;
            var carry = try self.zeros(d);
            while (j > 0) {
                j -= 1;
                const pi = b * T + starts[b * T + j];
                const P = prob[pi];
                for (0..d) |f| {
                    const gv = dzs[b][j * d + f] + carry[f];
                    const prev = if (j > 0) zs[b][(j - 1) * d + f] else 0;
                    dz[j * d + f] = P * gv;
                    dprob[pi] += gv * (zhat[b][j * d + f] - prev);
                    carry[f] = (1 - P) * gv;
                }
            }
            const dxc = if (has_l2) blk: {
                const K2 = kcount2[b];
                const h2 = enc2s[b].out;
                const dy2 = try ref.stackBackward(a, params, gr, lay.dec2, dm, dec2s[b], dz);
                const dh2 = try self.zeros(K * d);
                const dprob2 = try self.zeros(K);
                const dzs2 = try self.zeros(K2 * d);
                for (0..K) |t| {
                    var dc2: f64 = 0;
                    for (0..d) |f| {
                        dh2[t * d + f] += dy2[t * d + f];
                        dzs2[cid2s[b][t] * d + f] += conf2s[b][t] * dy2[t * d + f];
                        dc2 += dy2[t * d + f] * zs2s[b][cid2s[b][t] * d + f];
                    }
                    dprob2[t] += if (bnd2s[b][t] == 1) dc2 else -dc2;
                }
                const dz2 = try self.zeros(K2 * d);
                var j2 = K2;
                const carry2 = try self.zeros(d);
                while (j2 > 0) {
                    j2 -= 1;
                    const pi2 = starts2s[b][j2];
                    const P2 = prob2s[b][pi2];
                    for (0..d) |f| {
                        const gv = dzs2[j2 * d + f] + carry2[f];
                        const prev = if (j2 > 0) zs2s[b][(j2 - 1) * d + f] else 0;
                        dz2[j2 * d + f] = P2 * gv;
                        dprob2[pi2] += gv * (zhat2s[b][j2 * d + f] - prev);
                        carry2[f] = (1 - P2) * gv;
                    }
                }
                for (dz2, dzaux[b]) |*u, v| u.* += v;
                const dxc2 = try ref.stackBackward(a, params, gr, lay.main, dm, mains[b], dz2);
                for (0..K2) |jj| {
                    if (c.pool_gate and jj > 0) {
                        const a0 = starts2s[b][jj - 1];
                        const a1 = starts2s[b][jj];
                        const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                        const pg2 = p(params, lay.pool_g2);
                        const dpg2 = g(gr, lay.pool_g2);
                        for (0..d) |f| {
                            const gv = dxc2[jj * d + f];
                            const al = 1.0 / (1.0 + @exp(-pg2[f]));
                            var s: f64 = 0;
                            for (a0 + 1 .. a1 + 1) |tt| {
                                s += h2[tt * d + f];
                                dh2[tt * d + f] += gv * al * inv;
                            }
                            dh2[a1 * d + f] += gv * (1.0 - al);
                            const m = s * inv;
                            const hb = h2[a1 * d + f];
                            dpg2[f] += gv * (m - hb) * al * (1.0 - al);
                        }
                    } else if (c.pool_main and jj > 0) {
                        const a0 = starts2s[b][jj - 1];
                        const a1 = starts2s[b][jj];
                        const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                        for (a0 + 1 .. a1 + 1) |tt| for (0..d) |f| {
                            dh2[tt * d + f] += dxc2[jj * d + f] * inv;
                        };
                    } else {
                        const row = starts2s[b][jj] * d;
                        for (0..d) |f| dh2[row + f] += dxc2[jj * d + f];
                    }
                }
                for (dprob2) |*v| v.* += dratio2;
                const dq2 = try self.zeros(K * d);
                const dk2 = try self.zeros(K * d);
                for (1..K) |t| {
                    var qk: f64 = 0;
                    var qq: f64 = 0;
                    var kk: f64 = 0;
                    for (0..d) |f| {
                        qk += qr2s[b][t * d + f] * kr2s[b][(t - 1) * d + f];
                        qq += qr2s[b][t * d + f] * qr2s[b][t * d + f];
                        kk += kr2s[b][(t - 1) * d + f] * kr2s[b][(t - 1) * d + f];
                    }
                    const inv = 1 / @sqrt(qq * kk + 1e-12);
                    const cs = qk * inv;
                    const gc = -0.5 * dprob2[t];
                    for (0..d) |f| {
                        dq2[t * d + f] = gc * (kr2s[b][(t - 1) * d + f] * inv - cs * qr2s[b][t * d + f] / (qq + 1e-12));
                        dk2[(t - 1) * d + f] = gc * (qr2s[b][t * d + f] * inv - cs * kr2s[b][(t - 1) * d + f] / (kk + 1e-12));
                    }
                }
                ref.matmulTA(h2, dq2, g(gr, lay.wq2), K, d, d);
                ref.matmulTA(h2, dk2, g(gr, lay.wk2), K, d, d);
                const tmp2 = try self.zeros(K * d);
                ref.matmulTB(dq2, p(params, lay.wq2), tmp2, K, d, d);
                for (dh2, tmp2) |*u, v| u.* += v;
                ref.matmulTB(dk2, p(params, lay.wk2), tmp2, K, d, d);
                for (dh2, tmp2) |*u, v| u.* += v;
                break :blk try ref.stackBackward(a, params, gr, lay.enc2, dm, enc2s[b], dh2);
            } else blk: {
                for (dz, dzaux[b]) |*u, v| u.* += v;
                break :blk try ref.stackBackward(a, params, gr, lay.main, dm, mains[b], dz);
            };
            for (0..K) |jj| {
                if (c.pool_gate and jj > 0) {
                    const a0 = starts[b * T + jj - 1];
                    const a1 = starts[b * T + jj];
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                    const pg1 = p(params, lay.pool_g1);
                    const dpg1 = g(gr, lay.pool_g1);
                    for (0..d) |f| {
                        const gv = dxc[jj * d + f];
                        const al = 1.0 / (1.0 + @exp(-pg1[f]));
                        var s: f64 = 0;
                        for (a0 + 1 .. a1 + 1) |tt| {
                            s += h[(b * T + tt) * d + f];
                            dh[(b * T + tt) * d + f] += gv * al * inv;
                        }
                        dh[(b * T + a1) * d + f] += gv * (1.0 - al);
                        const m = s * inv;
                        const hb = h[(b * T + a1) * d + f];
                        dpg1[f] += gv * (m - hb) * al * (1.0 - al);
                    }
                } else if (c.pool_main and jj > 0) {
                    const a0 = starts[b * T + jj - 1];
                    const a1 = starts[b * T + jj];
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(a1 - a0));
                    for (a0 + 1 .. a1 + 1) |tt| for (0..d) |f| {
                        dh[(b * T + tt) * d + f] += dxc[jj * d + f] * inv;
                    };
                } else {
                    const row = (b * T + starts[b * T + jj]) * d;
                    for (0..d) |f| dh[row + f] += dxc[jj * d + f];
                }
            }
        }
        const dratio = c.ratio_weight * R / (R - 1) * ((R - 1) * F - (1 - F)) / nf;
        for (dprob) |*v| v.* += dratio;
        // routing backward
        const dq = try self.zeros(N * d);
        const dk = try self.zeros(N * d);
        for (0..B) |b| for (1..T) |t| {
            const i = b * T + t;
            var qk: f64 = 0;
            var qq: f64 = 0;
            var kk: f64 = 0;
            for (0..d) |f| {
                qk += qr[i * d + f] * kr[(i - 1) * d + f];
                qq += qr[i * d + f] * qr[i * d + f];
                kk += kr[(i - 1) * d + f] * kr[(i - 1) * d + f];
            }
            const inv = 1 / @sqrt(qq * kk + 1e-12);
            const cs = qk * inv;
            const gc = -0.5 * dprob[i];
            for (0..d) |f| {
                dq[i * d + f] = gc * (kr[(i - 1) * d + f] * inv - cs * qr[i * d + f] / (qq + 1e-12));
                dk[(i - 1) * d + f] = gc * (qr[i * d + f] * inv - cs * kr[(i - 1) * d + f] / (kk + 1e-12));
            }
        };
        ref.matmulTA(h, dq, g(gr, lay.wq), N, d, d);
        ref.matmulTA(h, dk, g(gr, lay.wk), N, d, d);
        const tmp = try self.zeros(N * d);
        ref.matmulTB(dq, p(params, lay.wq), tmp, N, d, d);
        for (dh, tmp) |*u, v| u.* += v;
        ref.matmulTB(dk, p(params, lay.wk), tmp, N, d, d);
        for (dh, tmp) |*u, v| u.* += v;
        const dx0 = try ref.stackBackward(a, params, gr, lay.enc, dm, enc, dh);
        const demb = g(gr, lay.emb);
        for (0..N) |n| {
            for (0..d) |f| demb[inputs[n] * d + f] += dx0[n * d + f];
        }
        return res;
    }
};

pub const test_config: BdetConfig = .{
    .d_model = 64,
    .n_heads = 2,
    .d_ff = 64,
    .enc_layers = 1,
    .main_layers = 1,
    .dec_layers = 1,
    .enc_window = 3,
    .dec_window = 3,
    .n_max = 4,
    .target_ratio = 3,
    .ratio_weight = 0.5,
    .seq_len = 13,
};

pub const test_config_l2: BdetConfig = .{
    .d_model = 64,
    .n_heads = 2,
    .d_ff = 64,
    .enc_layers = 1,
    .enc2_layers = 1,
    .main_layers = 1,
    .dec2_layers = 1,
    .dec_layers = 1,
    .enc_window = 3,
    .mid_window = 3,
    .dec_window = 3,
    .n_max = 3,
    .n_max2 = 3,
    .target_ratio = 2,
    .target_ratio2 = 2,
    .ratio_weight = 0.5,
    .ratio_weight2 = 0.5,
    .seq_len = 24,
};

/// Parameters for tests: standard init, then routing projections perturbed so that the
/// boundaries are data-dependent and not all near p = 0.5.
pub fn testParams(lay: *const Layout, c: BdetConfig, out: []f64, seed: u64) void {
    const Rng = @import("../core/rng.zig").Rng;
    const p32 = std.heap.page_allocator.alloc(f32, lay.total) catch unreachable;
    defer std.heap.page_allocator.free(p32);
    bc.initParams(lay, c, p32, seed);
    var rng = Rng.init(seed + 100);
    for (out, p32) |*o, v| o.* = v;
    for ([_]@import("config.zig").Tensor{ lay.wq, lay.wk }) |t| {
        for (out[t.off..][0..t.len()]) |*x| x.* += (rng.uniform() - 0.5) * 0.6;
    }
    if (c.hasLevel2()) {
        for ([_]@import("config.zig").Tensor{ lay.wq2, lay.wk2 }) |t| {
            for (out[t.off..][0..t.len()]) |*x| x.* += (rng.uniform() - 0.5) * 0.6;
        }
    }
    for (lay.tensors) |t| {
        if (t.rows != 1) continue;
        for (out[t.off..][0..t.len()]) |*x| x.* += (rng.uniform() - 0.5) * 0.4;
    }
}

test "B-det reference gradients match finite differences (exact confidence)" {
    try fdCheck(test_config);
}

test "B-det reference gradients match finite differences (auxiliary prediction, A)" {
    var c = test_config;
    c.aux = .{ .weight = 0.7, .horizons = .{ 1, 2, 0, 0 } };
    try fdCheck(c);
}

test "B-det 2-level reference gradients match finite differences (exact confidence)" {
    try fdCheck(test_config_l2);
}

test "B-det N45a: L1 pool_main reference gradients match finite differences" {
    var c = test_config;
    c.pool_main = true;
    try fdCheck(c);
}

test "B-det N45a: L2 pool_main reference gradients match finite differences" {
    var c = test_config_l2;
    c.pool_main = true;
    try fdCheck(c);
}

test "B-det N45b: L1 pool_gate reference gradients match finite differences" {
    var c = test_config;
    c.pool_gate = true;
    try fdCheck(c);
}

test "B-det N45b: L2 pool_gate reference gradients match finite differences" {
    var c = test_config_l2;
    c.pool_gate = true;
    try fdCheck(c);
}

fn fdCheck(c_in: BdetConfig) !void {
    const gpa = std.testing.allocator;
    const Rng = @import("../core/rng.zig").Rng;
    var c = c_in;
    c.exact_confidence = true;
    var lay = try Layout.init(gpa, c);
    defer lay.deinit(gpa);
    const B = 2;
    const T: usize = c.seq_len;
    var r = RefBdet.init(gpa, c, &lay, B, T);
    defer r.deinit();
    const params = try gpa.alloc(f64, lay.total);
    defer gpa.free(params);
    testParams(&lay, c, params, 7);
    const grad = try gpa.alloc(f64, lay.total);
    defer gpa.free(grad);
    const inputs = try gpa.alloc(u32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(u32, B * T);
    defer gpa.free(targets);
    var rng = Rng.init(3);
    ref.testBatch(&rng, inputs, targets, B, T);
    const res = try r.lossAndGrad(params, inputs, targets, grad);
    try std.testing.expect(res.chunks > B and res.chunks < B * T); // non-trivial L1 segmentation
    if (c.hasLevel2()) try std.testing.expect(res.chunks2 > B and res.chunks2 < res.chunks); // non-trivial L2 segmentation
    const bnd0 = try gpa.dupe(u8, r.last_bnd);
    defer gpa.free(bnd0);
    const bnd2_0 = try gpa.dupe(u8, r.last_bnd2);
    defer gpa.free(bnd2_0);
    // hold the (stop-gradient) auxiliary targets fixed
    var targ_arena: std.heap.ArenaAllocator = .init(gpa);
    defer targ_arena.deinit();
    const targ = try targ_arena.allocator().alloc([]const f64, r.last_targets.len);
    for (targ, r.last_targets) |*dst, src| dst.* = try targ_arena.allocator().dupe(f64, src);
    r.fixed_targets = targ;

    var checked: usize = 0;
    for (lay.tensors) |t| {
        for (0..5) |_| {
            const i = t.off + @as(usize, @intCast(rng.below(t.len())));
            const old = params[i];
            const hstep = 1e-6;
            params[i] = old + hstep;
            const lp = try r.lossAndGrad(params, inputs, targets, null);
            const same_p = std.mem.eql(u8, bnd0, r.last_bnd) and std.mem.eql(u8, bnd2_0, r.last_bnd2);
            params[i] = old - hstep;
            const lm = try r.lossAndGrad(params, inputs, targets, null);
            const same_m = std.mem.eql(u8, bnd0, r.last_bnd) and std.mem.eql(u8, bnd2_0, r.last_bnd2);
            params[i] = old;
            if (!same_p or !same_m) continue; // a boundary flipped: not differentiable here
            const num = (lp.loss - lm.loss) / (2 * hstep);
            try std.testing.expectApproxEqAbs(num, grad[i], 1e-6 + 1e-4 * @abs(num));
            checked += 1;
        }
    }
    try std.testing.expect(checked > lay.tensors.len * 4);
}
