//! CPU reference implementation of the byte Transformer in f64: forward pass, loss and the
//! full manual backward pass. It is slow and only meant for verification: it is checked
//! against finite differences, and the GPU implementation is checked against it.

const std = @import("std");
const cfgmod = @import("config.zig");
const Config = cfgmod.Config;
const Layout = cfgmod.Layout;
const Tensor = cfgmod.Tensor;
const auxmod = @import("auxpred.zig");

pub fn p(params: []const f64, t: Tensor) []const f64 {
    return params[t.off..][0..t.len()];
}

pub fn g(grad: []f64, t: Tensor) []f64 {
    return grad[t.off..][0..t.len()];
}

pub const StackDims = struct {
    d: usize,
    ff: usize,
    H: usize,
    rope_base: f32,
    eps: f32,
    /// Optional per-query lower key bound [B*T]: query t sees keys lo[t] .. t only.
    lo: ?[]const usize = null,
};

/// Forward caches of one layer stack call.
pub const StackCache = struct {
    layers: []LayerCache,
    out: []f64,
    B: usize,
    T: usize,
};

fn zeros(a: std.mem.Allocator, n: usize) ![]f64 {
    const s = try a.alloc(f64, n);
    @memset(s, 0);
    return s;
}

/// Pre-norm Transformer layer stack on x_in [B*T, d] (same math as stack.zig).
pub fn stackForward(a: std.mem.Allocator, params: []const f64, layers: []const cfgmod.LayerParams, windows: []const u32, dm: StackDims, x_in: []f64, B: usize, T: usize) !StackCache {
    const N = B * T;
    const d = dm.d;
    const ff = dm.ff;
    const H = dm.H;
    const D = d / H;
    var x = x_in;
    const caches = try a.alloc(LayerCache, layers.len);
    for (layers, 0..) |lp, l| {
        const cc = &caches[l];
        cc.x_in = x;
        cc.h1 = try zeros(a, N * d);
        cc.r1 = try zeros(a, N);
        rmsnorm(x, p(params, lp.g1), cc.h1, cc.r1, N, d, dm.eps);
        cc.qkv = try zeros(a, N * 3 * d);
        matmul(cc.h1, p(params, lp.wqkv), cc.qkv, N, d, 3 * d);
        for (0..B) |b| for (0..T) |t| {
            const row = cc.qkv[(b * T + t) * 3 * d ..];
            for (0..H) |h| {
                rope(row[h * D ..][0..D], t, dm.rope_base, 1);
                rope(row[d + h * D ..][0..D], t, dm.rope_base, 1);
            }
        };
        cc.p = try zeros(a, B * H * T * T);
        cc.o = try zeros(a, N * d);
        attentionLo(cc.qkv, cc.p, cc.o, B, T, H, D, windows[l], dm.lo);
        cc.x_mid = try zeros(a, N * d);
        @memcpy(cc.x_mid, x);
        matmulAcc(cc.o, p(params, lp.wo), cc.x_mid, N, d, d);
        cc.h2 = try zeros(a, N * d);
        cc.r2 = try zeros(a, N);
        rmsnorm(cc.x_mid, p(params, lp.g2), cc.h2, cc.r2, N, d, dm.eps);
        cc.a = try zeros(a, N * ff);
        matmul(cc.h2, p(params, lp.w1), cc.a, N, d, ff);
        cc.u = try zeros(a, N * ff);
        for (cc.a, cc.u) |av, *uv| uv.* = gelu(av);
        const x_out = try zeros(a, N * d);
        @memcpy(x_out, cc.x_mid);
        matmulAcc(cc.u, p(params, lp.w2), x_out, N, ff, d);
        x = x_out;
    }
    return .{ .layers = caches, .out = x, .B = B, .T = T };
}

/// Backward of `stackForward`: returns d(x_in) for d(out) = dx_out; parameter gradients are
/// accumulated into `grad`.
pub fn stackBackward(a: std.mem.Allocator, params: []const f64, grad: []f64, layers: []const cfgmod.LayerParams, dm: StackDims, cache: StackCache, dx_out: []f64) ![]f64 {
    const B = cache.B;
    const T = cache.T;
    const N = B * T;
    const d = dm.d;
    const ff = dm.ff;
    const H = dm.H;
    const D = d / H;
    var dx = dx_out;
    var l = layers.len;
    while (l > 0) {
        l -= 1;
        const lp = layers[l];
        const cc = &cache.layers[l];
        const du = try zeros(a, N * ff);
        matmulTB(dx, p(params, lp.w2), du, N, d, ff);
        matmulTA(cc.u, dx, g(grad, lp.w2), N, ff, d);
        for (du, cc.a) |*dv, av| dv.* *= geluGrad(av);
        matmulTA(cc.h2, du, g(grad, lp.w1), N, d, ff);
        const dh2 = try zeros(a, N * d);
        matmulTB(du, p(params, lp.w1), dh2, N, ff, d);
        const dx_mid = try zeros(a, N * d);
        rmsnormBwd(cc.x_mid, p(params, lp.g2), cc.r2, dh2, dx_mid, g(grad, lp.g2), N, d);
        for (dx_mid, dx) |*u, v| u.* += v;
        const do_ = try zeros(a, N * d);
        matmulTB(dx_mid, p(params, lp.wo), do_, N, d, d);
        matmulTA(cc.o, dx_mid, g(grad, lp.wo), N, d, d);
        const dqkv = try zeros(a, N * 3 * d);
        attentionBwd(cc.qkv, cc.p, do_, dqkv, B, T, H, D);
        for (0..B) |b| for (0..T) |t| {
            const row = dqkv[(b * T + t) * 3 * d ..];
            for (0..H) |h| {
                rope(row[h * D ..][0..D], t, dm.rope_base, -1);
                rope(row[d + h * D ..][0..D], t, dm.rope_base, -1);
            }
        };
        matmulTA(cc.h1, dqkv, g(grad, lp.wqkv), N, d, 3 * d);
        const dh1 = try zeros(a, N * d);
        matmulTB(dqkv, p(params, lp.wqkv), dh1, N, 3 * d, d);
        const dx_in = try zeros(a, N * d);
        rmsnormBwd(cc.x_in, p(params, lp.g1), cc.r1, dh1, dx_in, g(grad, lp.g1), N, d);
        for (dx_in, dx_mid) |*u, v| u.* += v;
        dx = dx_in;
    }
    return dx;
}

const LayerCache = struct {
    x_in: []f64, // [N, d] residual stream entering the layer
    h1: []f64, // [N, d]
    r1: []f64, // [N]
    qkv: []f64, // [N, 3d] after RoPE on q and k
    p: []f64, // [B, H, T, T] attention probabilities
    o: []f64, // [N, d]
    x_mid: []f64, // [N, d]
    h2: []f64, // [N, d]
    r2: []f64, // [N]
    a: []f64, // [N, d_ff] pre-activation
    u: []f64, // [N, d_ff] GELU output
};

pub const Ref = struct {
    arena: std.heap.ArenaAllocator,
    c: Config,
    lay: *const Layout,
    B: usize,
    T: usize,
    /// Auxiliary loss of the last call (weight * L_aux; included in the returned loss unless
    /// the heads are probes).
    last_aux: f64 = 0,
    /// Auxiliary targets of the last call, and an override for finite-difference tests (the
    /// targets are stop-gradient, so the check holds them fixed).
    last_targets: []const []const f64 = &.{},
    fixed_targets: ?[]const []const f64 = null,

    pub fn init(gpa: std.mem.Allocator, c: Config, lay: *const Layout, B: usize, T: usize) Ref {
        return .{ .arena = .init(gpa), .c = c, .lay = lay, .B = B, .T = T };
    }

    pub fn deinit(self: *Ref) void {
        self.arena.deinit();
    }

    fn alloc(self: *Ref, n: usize) ![]f64 {
        const s = try self.arena.allocator().alloc(f64, n);
        @memset(s, 0);
        return s;
    }

    /// Mean cross-entropy in nats over all B*T positions (plus the auxiliary loss, see
    /// `last_aux`). If `grad` is given, it receives d loss / d params (same layout as `params`,
    /// overwritten).
    pub fn lossAndGrad(self: *Ref, params: []const f64, inputs: []const u32, targets: []const u32, grad: ?[]f64) !f64 {
        _ = self.arena.reset(.retain_capacity);
        const c = self.c;
        const lay = self.lay;
        const B = self.B;
        const T = self.T;
        const N = B * T;
        const d: usize = c.d_model;
        const ff: usize = c.d_ff;
        const H: usize = c.n_heads;
        const V: usize = c.vocab_out;
        const L: usize = c.n_layers;

        // ---------------- forward ----------------
        var x = try self.alloc(N * d);
        const emb = p(params, lay.emb);
        for (0..N) |n| @memcpy(x[n * d ..][0..d], emb[inputs[n] * d ..][0..d]);

        var windows: [64]u32 = undefined;
        for (0..L) |l| windows[l] = c.layerWindow(@intCast(l));
        const dims: StackDims = .{ .d = d, .ff = ff, .H = H, .rope_base = c.rope_base, .eps = c.eps };
        const stack = try stackForward(self.arena.allocator(), params, lay.layers, windows[0..L], dims, x, B, T);
        x = stack.out;
        const hf = try self.alloc(N * d);
        const rf = try self.alloc(N);
        rmsnorm(x, p(params, lay.gf), hf, rf, N, d, c.eps);
        const logits = try self.alloc(N * V);
        matmul(hf, p(params, lay.wout), logits, N, d, V);

        var loss: f64 = 0;
        const dlogits = try self.alloc(N * V);
        for (0..N) |n| {
            const row = logits[n * V ..][0..V];
            var m: f64 = -std.math.inf(f64);
            for (row) |v| m = @max(m, v);
            var s: f64 = 0;
            for (row) |v| s += @exp(v - m);
            const lse = m + @log(s);
            loss += lse - row[targets[n]];
            for (0..V) |v| dlogits[n * V + v] = @exp(row[v] - lse) / @as(f64, @floatFromInt(N));
            dlogits[n * V + targets[n]] -= 1.0 / @as(f64, @floatFromInt(N));
        }
        loss /= @floatFromInt(N);
        // auxiliary prediction rows: patch j starts at byte stride * j
        const aux_on = c.aux.enabled();
        const s: usize = c.aux.stride;
        const Tn = (T + s - 1) / s;
        const zs = try self.arena.allocator().alloc([]f64, B);
        const xs = try self.arena.allocator().alloc([]f64, B);
        const dzs = try self.arena.allocator().alloc([]f64, B);
        if (aux_on) {
            for (0..B) |b| {
                zs[b] = try self.alloc(Tn * d);
                xs[b] = try self.alloc(Tn * d);
                dzs[b] = try self.alloc(Tn * d);
                for (0..Tn) |j| {
                    const row = (b * T + j * s) * d;
                    @memcpy(zs[b][j * d ..][0..d], x[row..][0..d]);
                    @memcpy(xs[b][j * d ..][0..d], stack.layers[1].x_in[row..][0..d]);
                }
            }
        }
        self.last_targets = xs;
        const targ: []const []const f64 = self.fixed_targets orelse xs;
        self.last_aux = if (aux_on) auxmod.refLoss(c.aux, lay.aux, params, null, d, zs, targ, dzs) else 0;
        if (!c.aux.probe) loss += self.last_aux;
        const gr = grad orelse return loss;
        @memset(gr, 0);

        // ---------------- backward ----------------
        matmulTA(hf, dlogits, g(gr, lay.wout), N, d, V);
        const dhf = try self.alloc(N * d);
        matmulTB(dlogits, p(params, lay.wout), dhf, N, V, d);
        var dx = try self.alloc(N * d);
        rmsnormBwd(x, p(params, lay.gf), rf, dhf, dx, g(gr, lay.gf), N, d);
        if (aux_on) {
            _ = auxmod.refLoss(c.aux, lay.aux, params, gr, d, zs, targ, dzs);
            for (0..B) |b| for (0..Tn) |j| {
                const row = (b * T + j * s) * d;
                for (0..d) |f| dx[row + f] += dzs[b][j * d + f];
            };
        }

        dx = try stackBackward(self.arena.allocator(), params, gr, lay.layers, dims, stack, dx);
        const demb = g(gr, lay.emb);
        for (0..N) |n| {
            for (0..d) |i| demb[inputs[n] * d + i] += dx[n * d + i];
        }
        return loss;
    }
};

// ------------------------------------------------------------------ primitives (row-major)

/// Y[n,b] = X[n,a] * W[a,b]
pub fn matmul(X: []const f64, W: []const f64, Y: []f64, n: usize, a: usize, b: usize) void {
    @memset(Y[0 .. n * b], 0);
    matmulAcc(X, W, Y, n, a, b);
}

pub fn matmulAcc(X: []const f64, W: []const f64, Y: []f64, n: usize, a: usize, b: usize) void {
    for (0..n) |i| for (0..a) |k| {
        const xv = X[i * a + k];
        for (0..b) |j| Y[i * b + j] += xv * W[k * b + j];
    };
}

/// dW[a,b] += X[n,a]^T * dY[n,b]
pub fn matmulTA(X: []const f64, dY: []const f64, dW: []f64, n: usize, a: usize, b: usize) void {
    for (0..n) |i| for (0..a) |k| {
        const xv = X[i * a + k];
        for (0..b) |j| dW[k * b + j] += xv * dY[i * b + j];
    };
}

/// dX[n,a] = dY[n,b] * W[a,b]^T
pub fn matmulTB(dY: []const f64, W: []const f64, dX: []f64, n: usize, b: usize, a: usize) void {
    for (0..n) |i| for (0..a) |k| {
        var s: f64 = 0;
        for (0..b) |j| s += dY[i * b + j] * W[k * b + j];
        dX[i * a + k] = s;
    };
}

pub fn rmsnorm(x: []const f64, gain: []const f64, y: []f64, r: []f64, n: usize, d: usize, eps: f32) void {
    for (0..n) |i| {
        var s: f64 = 0;
        for (x[i * d ..][0..d]) |v| s += v * v;
        const ri = 1.0 / @sqrt(s / @as(f64, @floatFromInt(d)) + eps);
        r[i] = ri;
        for (0..d) |k| y[i * d + k] = x[i * d + k] * ri * gain[k];
    }
}

pub fn rmsnormBwd(x: []const f64, gain: []const f64, r: []const f64, dy: []const f64, dx: []f64, dgain: []f64, n: usize, d: usize) void {
    for (0..n) |i| {
        const ri = r[i];
        var dot: f64 = 0;
        for (0..d) |k| {
            const u = dy[i * d + k] * gain[k];
            dot += u * x[i * d + k];
            dgain[k] += dy[i * d + k] * x[i * d + k] * ri;
        }
        const coef = ri * ri * ri * dot / @as(f64, @floatFromInt(d));
        for (0..d) |k| dx[i * d + k] = ri * dy[i * d + k] * gain[k] - x[i * d + k] * coef;
    }
}

/// Rotate pairs (i, i + D/2) by angle sign * t * base^(-2i/D) (GPT-NeoX convention).
pub fn rope(v: []f64, t: usize, base: f32, sign: f64) void {
    const half = v.len / 2;
    for (0..half) |i| {
        const freq = std.math.pow(f64, base, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(v.len)));
        const ang = sign * @as(f64, @floatFromInt(t)) * freq;
        const cs = @cos(ang);
        const sn = @sin(ang);
        const a = v[i];
        const b = v[i + half];
        v[i] = a * cs - b * sn;
        v[i + half] = a * sn + b * cs;
    }
}

pub fn attention(qkv: []const f64, P: []f64, o: []f64, B: usize, T: usize, H: usize, D: usize, window: u32) void {
    attentionLo(qkv, P, o, B, T, H, D, window, null);
}

pub fn attentionLo(qkv: []const f64, P: []f64, o: []f64, B: usize, T: usize, H: usize, D: usize, window: u32, lo: ?[]const usize) void {
    const d = H * D;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
    for (0..B) |b| for (0..H) |h| for (0..T) |t| {
        const q = qkv[(b * T + t) * 3 * d + h * D ..][0..D];
        const jw = if (window == std.math.maxInt(u32) or t < window) 0 else t - window;
        const j0 = if (lo) |l| @max(jw, l[b * T + t]) else jw;
        const prow = P[((b * H + h) * T + t) * T ..][0..T];
        var m: f64 = -std.math.inf(f64);
        for (j0..t + 1) |j| {
            const k = qkv[(b * T + j) * 3 * d + d + h * D ..][0..D];
            var s: f64 = 0;
            for (0..D) |i| s += q[i] * k[i];
            prow[j] = s * scale;
            m = @max(m, prow[j]);
        }
        var z: f64 = 0;
        for (j0..t + 1) |j| {
            prow[j] = @exp(prow[j] - m);
            z += prow[j];
        }
        const orow = o[(b * T + t) * d + h * D ..][0..D];
        @memset(orow, 0);
        for (j0..t + 1) |j| {
            prow[j] /= z;
            const v = qkv[(b * T + j) * 3 * d + 2 * d + h * D ..][0..D];
            for (0..D) |i| orow[i] += prow[j] * v[i];
        }
    };
}

pub fn attentionBwd(qkv: []const f64, P: []const f64, dO: []const f64, dqkv: []f64, B: usize, T: usize, H: usize, D: usize) void {
    const d = H * D;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
    var dp_buf: [4096]f64 = undefined;
    for (0..B) |b| for (0..H) |h| for (0..T) |t| {
        const prow = P[((b * H + h) * T + t) * T ..][0..T];
        const dorow = dO[(b * T + t) * d + h * D ..][0..D];
        const q = qkv[(b * T + t) * 3 * d + h * D ..][0..D];
        var sum: f64 = 0;
        for (0..t + 1) |j| {
            if (prow[j] == 0) {
                dp_buf[j] = 0;
                continue;
            }
            const v = qkv[(b * T + j) * 3 * d + 2 * d + h * D ..][0..D];
            const dv = dqkv[(b * T + j) * 3 * d + 2 * d + h * D ..][0..D];
            var dp: f64 = 0;
            for (0..D) |i| {
                dp += dorow[i] * v[i];
                dv[i] += prow[j] * dorow[i];
            }
            dp_buf[j] = dp;
            sum += prow[j] * dp;
        }
        const dq = dqkv[(b * T + t) * 3 * d + h * D ..][0..D];
        for (0..t + 1) |j| {
            if (prow[j] == 0) continue;
            const ds = prow[j] * (dp_buf[j] - sum) * scale;
            const k = qkv[(b * T + j) * 3 * d + d + h * D ..][0..D];
            const dk = dqkv[(b * T + j) * 3 * d + d + h * D ..][0..D];
            for (0..D) |i| {
                dq[i] += ds * k[i];
                dk[i] += ds * q[i];
            }
        }
    };
}

const gelu_c = 0.7978845608028654; // sqrt(2/pi)

pub fn gelu(x: f64) f64 {
    const u = gelu_c * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1 + std.math.tanh(u));
}

pub fn geluGrad(x: f64) f64 {
    const u = gelu_c * (x + 0.044715 * x * x * x);
    const th = std.math.tanh(u);
    return 0.5 * (1 + th) + 0.5 * x * (1 - th * th) * gelu_c * (1 + 3 * 0.044715 * x * x);
}

// ------------------------------------------------------------------ tests

pub const test_config: Config = .{ .d_model = 64, .n_layers = 2, .n_heads = 2, .d_ff = 96, .seq_len = 11 };

pub fn testBatch(rng: anytype, inputs: []u32, targets: []u32, B: usize, T: usize) void {
    for (0..B) |b| {
        inputs[b * T] = cfgmod.bos;
        for (0..T) |t| {
            const byte: u32 = @intCast(rng.below(4) + 'a');
            targets[b * T + t] = byte;
            if (t + 1 < T) inputs[b * T + t + 1] = byte;
        }
    }
}

test "reference gradients match finite differences (full and windowed attention)" {
    const gpa = std.testing.allocator;
    const Rng = @import("../core/rng.zig").Rng;
    for ([_]?u32{ null, 4, 5 }) |context| {
        var c = test_config;
        c.context = context;
        if (context == 5) c.aux = .{ .weight = 0.7, .horizons = .{ 1, 2, 0, 0 }, .stride = 3 }; // Architecture A
        var lay = try Layout.init(gpa, c);
        defer lay.deinit(gpa);
        const B = 2;
        const T = c.seq_len;
        var ref = Ref.init(gpa, c, &lay, B, T);
        defer ref.deinit();

        const p32 = try gpa.alloc(f32, lay.total);
        defer gpa.free(p32);
        cfgmod.initParams(&lay, c, p32, 3);
        const params = try gpa.alloc(f64, lay.total);
        defer gpa.free(params);
        var rng = Rng.init(5);
        // perturb the norm gains so their gradients are non-trivial, scale weights up
        for (params, p32) |*a, b| a.* = @as(f64, b) * 5 + (if (b == 1) (rng.uniform() - 0.5) * 0.4 else 0);
        const grad = try gpa.alloc(f64, lay.total);
        defer gpa.free(grad);

        var inputs: [B * 11]u32 = undefined;
        var targets: [B * 11]u32 = undefined;
        testBatch(&rng, &inputs, &targets, B, T);
        _ = try ref.lossAndGrad(params, &inputs, &targets, grad);
        // hold the (stop-gradient) auxiliary targets fixed
        var targ_arena: std.heap.ArenaAllocator = .init(gpa);
        defer targ_arena.deinit();
        if (c.aux.enabled()) {
            const targ = try targ_arena.allocator().alloc([]const f64, ref.last_targets.len);
            for (targ, ref.last_targets) |*dst, src| dst.* = try targ_arena.allocator().dupe(f64, src);
            ref.fixed_targets = targ;
        }

        // check random coordinates of every tensor
        const Ctx = struct {
            ref: *Ref,
            params: []f64,
            grad: []const f64,
            rng: *Rng,
            inputs: []const u32,
            targets: []const u32,
            fn f(ctx: @This(), t: Tensor) !void {
                for (0..6) |_| {
                    const i = t.off + @as(usize, @intCast(ctx.rng.below(t.len())));
                    const old = ctx.params[i];
                    const h = 1e-5;
                    ctx.params[i] = old + h;
                    const lp = try ctx.ref.lossAndGrad(ctx.params, ctx.inputs, ctx.targets, null);
                    ctx.params[i] = old - h;
                    const lm = try ctx.ref.lossAndGrad(ctx.params, ctx.inputs, ctx.targets, null);
                    ctx.params[i] = old;
                    const num = (lp - lm) / (2 * h);
                    try std.testing.expectApproxEqAbs(num, ctx.grad[i], 1e-7 + 1e-5 * @abs(num));
                }
            }
        };
        try lay.forEach(Ctx{ .ref = &ref, .params = params, .grad = grad, .rng = &rng, .inputs = &inputs, .targets = &targets }, Ctx.f);
    }
}
