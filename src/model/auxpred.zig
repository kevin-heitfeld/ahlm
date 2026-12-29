//! Auxiliary latent prediction: Architecture A of plan v0.2 (fallback after G1), and its probe
//! variant C. Shared by B-det (bdet.zig: one row per chunk) and the flat model (gpt.zig: one
//! row per fixed patch of `stride` bytes).
//!
//! Per sequence there are K rows. Row j has a prediction state zhat_j (B-det: main network
//! output of chunk j; flat: top-layer state at the first byte of patch j) and a target state x_j
//! (B-det: main network input of chunk j, i.e. the encoder state at its first byte; flat: the
//! state after layer 1 at the first byte of patch j). For each horizon k a linear head W_k
//! (d x d) predicts x_{j+k} from zhat_j:
//!
//!   L_aux = 1/|H| sum_k mean_{j : j+k < K} (1 - cos(W_k zhat_j, sg(x_{j+k})))
//!   loss  = byte cross-entropy (+ ratio loss) + weight * L_aux
//!
//! The target is not differentiated (stop-gradient): the auxiliary loss cannot move it, so it
//! cannot collapse the representations. zhat_j depends only on rows <= j (causal), the targets
//! enter the loss only; generation does not use the heads.
//!
//! Probe mode (C): the heads are trained, but no gradient flows into zhat, and the heads are left
//! out of the clipping norm (ops.AdamW.norm_len), so the model trains exactly as without them.
//! The heads carry no weight decay (the cosine is scale-invariant in W_k).

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const ops = @import("ops.zig");
const Tensor = @import("config.zig").Tensor;
const Device = gpu.Device;
const Buf = ops.Buf;
const IBuf = ops.IBuf;
const grid1 = ops.grid1;
const ci = ops.ci;

pub const max_horizons = 4;

pub const AuxConfig = struct {
    /// Weight of L_aux in the loss (Architecture A). In probe mode it only scales the heads'
    /// gradient (0 = 1).
    weight: f32 = 0,
    /// Horizons k in rows (chunks or patches); unused entries 0, used ones first.
    horizons: [max_horizons]u8 = @splat(0),
    /// C: train the heads as probes, without gradient into the model.
    probe: bool = false,
    /// Flat model only: patch length in bytes (one row per patch).
    stride: u32 = 4,

    pub fn count(c: AuxConfig) usize {
        var n: usize = 0;
        for (c.horizons) |k| {
            if (k == 0) break;
            n += 1;
        }
        return n;
    }

    pub fn enabled(c: AuxConfig) bool {
        return c.count() > 0;
    }

    pub fn lossWeight(c: AuxConfig) f32 {
        return if (c.weight > 0) c.weight else 1;
    }

    pub fn validate(c: AuxConfig) error{InvalidConfig}!void {
        const n = c.count();
        for (c.horizons[n..]) |k| if (k != 0) return error.InvalidConfig;
        if (n > 0 and !c.probe and !(c.weight > 0)) return error.InvalidConfig;
        if (n == 0 and (c.probe or c.weight != 0)) return error.InvalidConfig;
        if (c.stride == 0 or c.weight < 0) return error.InvalidConfig;
    }

    /// Parse a comma-separated horizon list ("1,2,4").
    pub fn parseHorizons(text: []const u8) error{InvalidConfig}![max_horizons]u8 {
        var out: [max_horizons]u8 = @splat(0);
        var it = std.mem.splitScalar(u8, text, ',');
        var n: usize = 0;
        while (it.next()) |part| {
            if (n == max_horizons) return error.InvalidConfig;
            const k = std.fmt.parseInt(u8, std.mem.trim(u8, part, " "), 10) catch return error.InvalidConfig;
            if (k == 0) return error.InvalidConfig;
            out[n] = k;
            n += 1;
        }
        return out;
    }
};

/// Validation statistics: mean cosine per horizon and the cosine of the best constant
/// prediction (|mean of the normalised targets|, over all target rows).
pub const EvalStats = struct {
    cos: [max_horizons]f64 = @splat(std.math.nan(f64)),
    baseline: f64 = std.math.nan(f64),
};

/// GPU part. The model owns the head tensors (in its layout) and passes packed [B, Tn, d] row
/// tensors Z (predictions) and X (targets).
pub const Aux = struct {
    c: AuxConfig,
    d: usize,
    nh: usize,
    heads: [max_horizons]Tensor,
    /// Per horizon: predictions, then d(loss)/d(prediction) [rows_max, d].
    pbuf: [max_horizons]Buf,
    acc: Buf,
    nsum: Buf,
    host_nsum: []f32,
    gpa: std.mem.Allocator,
    /// Last forward pass: mean (1 - cos) per horizon and its number of pairs.
    loss: [max_horizons]f64 = @splat(0),
    pairs: [max_horizons]usize = @splat(0),
    // evaluation accumulators
    ev_sum: [max_horizons]f64 = @splat(0),
    ev_pairs: [max_horizons]f64 = @splat(0),
    ev_rows: f64 = 0,

    pub fn init(gpa: std.mem.Allocator, arena: *ops.DevArena, c: AuxConfig, d: usize, rows_max: usize, heads: [max_horizons]Tensor) !Aux {
        var self: Aux = .{ .c = c, .d = d, .nh = c.count(), .heads = heads, .pbuf = undefined, .acc = undefined, .nsum = undefined, .host_nsum = &.{}, .gpa = gpa };
        for (0..self.nh) |h| self.pbuf[h] = try arena.f32s(rows_max * d);
        self.acc = try arena.f32s(max_horizons);
        self.nsum = try arena.f32s(d);
        self.host_nsum = try gpa.alloc(f32, d);
        return self;
    }

    pub fn deinit(self: *Aux) void {
        self.gpa.free(self.host_nsum);
    }

    fn t(b: Buf, tensor: Tensor) Buf {
        return b.slice(tensor.off, tensor.len());
    }

    /// Predictions, loss and (with `train`) d(loss)/d(prediction). Z, X: [B, Tn, d]; `counts`
    /// (device) and `host_counts`: valid rows per sequence. Without `train` the validation
    /// accumulators are updated.
    pub fn forward(self: *Aux, dev: *Device, k: *const ops.Kernels, P: Buf, Z: Buf, X: Buf, counts: IBuf, host_counts: []const i32, B: usize, Tn: usize, train: bool) !void {
        const d = self.d;
        const rows = B * Tn;
        try dev.zero(f32, self.acc);
        var pairs: [max_horizons]usize = @splat(0);
        for (0..self.nh) |h| {
            const kk: usize = self.c.horizons[h];
            for (host_counts) |n| pairs[h] += @as(usize, @intCast(n)) -| kk;
            const scale: f32 = if (train and pairs[h] > 0) self.c.lossWeight() / @as(f32, @floatFromInt(self.nh * pairs[h])) else 0;
            try dev.gemm(false, false, rows, d, d, 1, Z.slice(0, rows * d), t(P, self.heads[h]), 0, self.pbuf[h].slice(0, rows * d));
            try dev.launch(k.aux_cos, grid1(rows * 32, 256), .{ 256, 1, 1 }, 0, .{ self.pbuf[h].ptr, X.ptr, counts.ptr, self.acc.slice(h, 1).ptr, ci(B), ci(Tn), ci(d), ci(kk), scale });
        }
        var host: [max_horizons]f32 = undefined;
        try dev.download(f32, &host, self.acc);
        for (0..self.nh) |h| {
            self.pairs[h] = pairs[h];
            self.loss[h] = if (pairs[h] > 0) host[h] / @as(f64, @floatFromInt(pairs[h])) else 0;
        }
        if (!train) {
            for (0..self.nh) |h| {
                self.ev_sum[h] += host[h];
                self.ev_pairs[h] += @floatFromInt(pairs[h]);
            }
            try dev.launch(k.aux_nsum, grid1(rows * 32, 256), .{ 256, 1, 1 }, 0, .{ X.ptr, counts.ptr, self.nsum.ptr, ci(B), ci(Tn), ci(d) });
            for (host_counts) |n| self.ev_rows += @floatFromInt(n);
        }
    }

    /// Weighted auxiliary loss of the last forward pass (as added to the training loss).
    pub fn weightedLoss(self: *const Aux) f64 {
        if (self.nh == 0) return 0;
        var s: f64 = 0;
        for (self.loss[0..self.nh]) |x| s += x;
        return self.c.lossWeight() * s / @as(f64, @floatFromInt(self.nh));
    }

    /// Head gradients into G; unless probing, dZ += d(loss)/dZ (dZ: [B, Tn, d]).
    pub fn backward(self: *Aux, dev: *Device, P: Buf, G: Buf, Z: Buf, dZ: Buf, rows: usize) !void {
        const d = self.d;
        for (0..self.nh) |h| {
            const dp = self.pbuf[h].slice(0, rows * d);
            try dev.gemm(true, false, d, d, rows, 1, Z.slice(0, rows * d), dp, 0, t(G, self.heads[h]));
            if (!self.c.probe) try dev.gemm(false, true, rows, d, d, 1, dp, t(P, self.heads[h]), 1, dZ.slice(0, rows * d));
        }
    }

    pub fn evalReset(self: *Aux, dev: *Device) !void {
        self.ev_sum = @splat(0);
        self.ev_pairs = @splat(0);
        self.ev_rows = 0;
        try dev.zero(f32, self.nsum);
    }

    pub fn evalStats(self: *Aux, dev: *Device) !EvalStats {
        var st: EvalStats = .{};
        for (0..self.nh) |h| {
            if (self.ev_pairs[h] > 0) st.cos[h] = 1 - self.ev_sum[h] / self.ev_pairs[h];
        }
        try dev.download(f32, self.host_nsum, self.nsum);
        var s: f64 = 0;
        for (self.host_nsum) |v| s += @as(f64, v) * v;
        if (self.ev_rows > 0) st.baseline = @sqrt(s) / self.ev_rows;
        return st;
    }
};

/// f64 CPU reference. `zs[b]`, `xs[b]`: K_b rows of d values per sequence. Returns
/// weight * L_aux (the probe's own loss in probe mode). With `grad`: adds the head gradients,
/// and unless probing adds d(loss)/d(zhat) to `dzs[b]`.
pub fn refLoss(c: AuxConfig, heads: [max_horizons]Tensor, params: []const f64, grad: ?[]f64, d: usize, zs: []const []const f64, xs: []const []const f64, dzs: []const []f64) f64 {
    const nh = c.count();
    if (nh == 0) return 0;
    const w: f64 = c.lossWeight();
    var total: f64 = 0;
    var pbuf: [1024]f64 = undefined;
    var dp: [1024]f64 = undefined;
    std.debug.assert(d <= 1024);
    for (0..nh) |h| {
        const k: usize = c.horizons[h];
        const W = params[heads[h].off..][0 .. d * d];
        var pairs: usize = 0;
        for (zs) |z| pairs += z.len / d -| k;
        if (pairs == 0) continue;
        const scale = w / @as(f64, @floatFromInt(nh * pairs));
        var sum: f64 = 0;
        for (zs, xs, 0..) |z, x, b| {
            const K = z.len / d;
            if (K <= k) continue;
            for (0..K - k) |j| {
                const zr = z[j * d ..][0..d];
                const xr = x[(j + k) * d ..][0..d];
                const p = pbuf[0..d];
                @memset(p, 0);
                for (0..d) |a| for (0..d) |o| {
                    p[o] += zr[a] * W[a * d + o];
                };
                var px: f64 = 0;
                var pp: f64 = 0;
                var xx: f64 = 0;
                for (0..d) |i| {
                    px += p[i] * xr[i];
                    pp += p[i] * p[i];
                    xx += xr[i] * xr[i];
                }
                const np = @sqrt(@max(pp, 1e-12));
                const nx = @sqrt(@max(xx, 1e-12));
                const cs = px / (np * nx);
                sum += 1 - cs;
                const gr = grad orelse continue;
                for (0..d) |i| dp[i] = scale * (-xr[i] / (np * nx) + cs * p[i] / (np * np));
                const gw = gr[heads[h].off..][0 .. d * d];
                for (0..d) |a| for (0..d) |o| {
                    gw[a * d + o] += zr[a] * dp[o];
                };
                if (!c.probe) {
                    const dz = dzs[b][j * d ..][0..d];
                    for (0..d) |a| {
                        var s: f64 = 0;
                        for (0..d) |o| s += dp[o] * W[a * d + o];
                        dz[a] += s;
                    }
                }
            }
        }
        total += sum / @as(f64, @floatFromInt(pairs));
    }
    return w * total / @as(f64, @floatFromInt(nh));
}

test "parse horizons" {
    const h = try AuxConfig.parseHorizons("1,2,4");
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 4, 0 }, &h);
    try std.testing.expectError(error.InvalidConfig, AuxConfig.parseHorizons("1,0"));
    try std.testing.expectError(error.InvalidConfig, AuxConfig.parseHorizons("1,2,3,4,5"));
    const c: AuxConfig = .{ .weight = 0.3, .horizons = h };
    try c.validate();
    try std.testing.expectEqual(@as(usize, 3), c.count());
}

/// The "aux" object of a run's summary.json (model section), for tools that reload a run.
pub const SummaryAux = struct {
    weight: f32 = 0,
    horizons: []const u32 = &.{},
    probe: bool = false,
    stride: u32 = 4,

    pub fn config(s: ?SummaryAux) error{InvalidConfig}!AuxConfig {
        const a = s orelse return .{};
        if (a.horizons.len > max_horizons) return error.InvalidConfig;
        var c: AuxConfig = .{ .weight = a.weight, .probe = a.probe, .stride = a.stride };
        for (a.horizons, 0..) |k, i| c.horizons[i] = std.math.cast(u8, k) orelse return error.InvalidConfig;
        try c.validate();
        return c;
    }
};
