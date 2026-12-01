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
    loss: f64, // cross-entropy + ratio_weight * ratio loss (+ aux unless probing)
    ce: f64, // mean cross-entropy (nats)
    aux: f64 = 0, // aux weight * L_aux
    chunks: usize,
};

pub const RefBdet = struct {
    arena: std.heap.ArenaAllocator,
    c: BdetConfig,
    lay: *const Layout,
    B: usize,
    T: usize,
    /// Boundary pattern of the last forward pass (B*T), for tests.
    last_bnd: []u8 = &.{},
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
        var w_dec: [64]u32 = undefined;
        var w_main: [64]u32 = undefined;
        for (0..64) |i| {
            w_enc[i] = c.enc_window;
            w_dec[i] = c.dec_window;
            w_main[i] = std.math.maxInt(u32);
        }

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

        // ---- main network per sequence, EMA smoothing ----
        const zs = try a.alloc([]f64, B);
        const zhat = try a.alloc([]f64, B);
        const xcs = try a.alloc([]f64, B);
        const mains = try a.alloc(ref.StackCache, B);
        for (0..B) |b| {
            const K = kcount[b];
            const xc = try self.zeros(K * d);
            for (0..K) |j| @memcpy(xc[j * d ..][0..d], h[(b * T + starts[b * T + j]) * d ..][0..d]);
            xcs[b] = xc;
            mains[b] = try ref.stackForward(a, params, lay.main, w_main[0..lay.main.len], dm, xc, 1, K);
            zhat[b] = mains[b].out;
            zs[b] = try self.zeros(K * d);
            for (0..K) |j| {
                const P = prob[b * T + starts[b * T + j]];
                for (0..d) |f| {
                    const prev = if (j > 0) zs[b][(j - 1) * d + f] else 0;
                    zs[b][j * d + f] = P * zhat[b][j * d + f] + (1 - P) * prev;
                }
            }
        }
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
        const dzaux = try a.alloc([]f64, B);
        for (0..B) |b| dzaux[b] = try self.zeros(kcount[b] * d);
        self.last_targets = xcs;
        const targ: []const []const f64 = self.fixed_targets orelse xcs;
        const aux = auxmod.refLoss(c.aux, lay.aux, params, null, d, zhat, targ, dzaux);
        const res: Result = .{ .loss = ce + c.ratio_weight * ratio + (if (c.aux.probe) 0 else aux), .ce = ce, .aux = aux, .chunks = chunks };
        const gr = grad orelse return res;
        @memset(gr, 0);
        _ = auxmod.refLoss(c.aux, lay.aux, params, gr, d, zhat, targ, dzaux);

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
            for (dz, dzaux[b]) |*u, v| u.* += v;
            const dxc = try ref.stackBackward(a, params, gr, lay.main, dm, mains[b], dz);
            for (0..K) |jj| {
                const row = (b * T + starts[b * T + jj]) * d;
                for (0..d) |f| dh[row + f] += dxc[jj * d + f];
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

fn fdCheck(c_in: BdetConfig) !void {
    const gpa = std.testing.allocator;
    const Rng = @import("../core/rng.zig").Rng;
    var c = c_in;
    c.exact_confidence = true;
    var lay = try Layout.init(gpa, c);
    defer lay.deinit(gpa);
    const B = 2;
    const T = c.seq_len;
    var r = RefBdet.init(gpa, c, &lay, B, T);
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
    const res = try r.lossAndGrad(params, &inputs, &targets, grad);
    try std.testing.expect(res.chunks > B and res.chunks < B * T); // non-trivial segmentation
    const bnd0 = try gpa.dupe(u8, r.last_bnd);
    defer gpa.free(bnd0);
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
            const lp = try r.lossAndGrad(params, &inputs, &targets, null);
            const same_p = std.mem.eql(u8, bnd0, r.last_bnd);
            params[i] = old - hstep;
            const lm = try r.lossAndGrad(params, &inputs, &targets, null);
            const same_m = std.mem.eql(u8, bnd0, r.last_bnd);
            params[i] = old;
            if (!same_p or !same_m) continue; // a boundary flipped: not differentiable here
            const num = (lp.loss - lm.loss) / (2 * hstep);
            try std.testing.expectApproxEqAbs(num, grad[i], 1e-6 + 1e-4 * @abs(num));
            checked += 1;
        }
    }
    try std.testing.expect(checked > lay.tensors.len * 4);
}
