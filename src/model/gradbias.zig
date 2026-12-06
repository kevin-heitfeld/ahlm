//! `ahlm-bench gradbias --run NAME [--params FILE] --samples K --tau X`: how biased is the
//! straight-through boundary gradient of an HPGM run (M4, v0.2 Section 3.4)?
//!
//! For a set of directions v in parameter space it compares, over K samples (each: B val
//! documents and one draw of the posterior noise):
//!   ST:  <g, v>, g = the gradient the trainer uses (beta = 1, no free bits, temperature tau);
//!   FD:  (L(theta + delta v) - L(theta - delta v)) / (2 delta) with the same documents and the
//!        same noise on both sides (common random numbers). L is the per-byte negative ELBO of
//!        the sample (nats). Averaged over samples this is the derivative of the smoothed
//!        expected bound, d E[L] / dv + O(delta^2), including the effect of boundaries that flip;
//!        that effect is exactly what straight-through approximates.
//! Directions: all posterior count biases b_q at once (the boundary rate), single b_q[c], the
//! mean ST gradient restricted to the boundary readout (w_qb, b_q), and a control: the mean
//! gradient restricted to the output head, a pathwise direction without boundary flips, where
//! ST and FD must agree. Strict f32 (no TF32), so small perturbations are resolved.

const std = @import("std");
const Io = std.Io;
const segments = @import("segments.zig");
const hc = @import("hpgm_config.zig");
const Tensor = @import("config.zig").Tensor;

const Dir = struct {
    name: []const u8,
    v: []f32, // full parameter vector, unit norm
};

fn dotSlice(a: []const f32, b: []const f32) f64 {
    var s: f64 = 0;
    for (a, b) |x, y| s += @as(f64, x) * y;
    return s;
}

const MeanSe = struct {
    sum: f64 = 0,
    sum2: f64 = 0,
    n: usize = 0,
    fn add(m: *MeanSe, x: f64) void {
        m.sum += x;
        m.sum2 += x * x;
        m.n += 1;
    }
    fn mean(m: MeanSe) f64 {
        return m.sum / @as(f64, @floatFromInt(m.n));
    }
    fn se(m: MeanSe) f64 {
        const n: f64 = @floatFromInt(m.n);
        const mu = m.mean();
        return @sqrt(@max(0, m.sum2 / n - mu * mu) / @max(1, n - 1));
    }
};

pub fn run(gpa: std.mem.Allocator, io: Io, run_name: []const u8, params_file: ?[]const u8, K: usize, tau: f32, sf_horizon: u32, beta_m: f32, beta_z: f32, free_bits: f32, batch: usize, log: *Io.Writer) !void {
    var L: segments.Loaded = undefined;
    try segments.load(&L, gpa, io, run_name, batch, params_file);
    defer L.deinit(gpa);
    try L.dev.setTf32(false);
    const model = &L.model;
    const lay = &model.lay;
    const total = lay.total;
    const T: usize = L.c.seq_len;
    const B = batch;
    const N = B * T;
    if (L.docs < B) return error.TooFewDocs;
    const deltas = [_]f32{ 0.05, 0.2 };

    const base = try gpa.alloc(f32, total);
    defer gpa.free(base);
    try model.getParams(base);
    const grad = try gpa.alloc(f32, total);
    defer gpa.free(grad);
    const work = try gpa.alloc(f32, total);
    defer gpa.free(work);
    const inputs = try gpa.alloc(i32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, N);
    defer gpa.free(targets);
    const losses = try gpa.alloc(f32, N);
    defer gpa.free(losses);
    model.setSchedule(.{ .beta_m = beta_m, .beta_z = beta_z, .free_bits = free_bits, .tau = tau, .sf_horizon = sf_horizon });
    model.noise_mode = .sample;

    // ---- pass 1: straight-through gradients (kept for the boundary readout and the head)
    const sel = [_]Tensor{ lay.b_q, lay.w_qb, lay.wout };
    var sel_len: usize = 0;
    for (sel) |t| sel_len += t.len();
    const gk = try gpa.alloc(f32, K * sel_len);
    defer gpa.free(gk);
    var segs: f64 = 0;
    for (0..K) |k| {
        const doc = (k * B) % (L.docs - B + 1);
        try L.setDocs(doc, B, inputs, targets);
        model.setNoiseSeed(segments.seedOf(0x9b1a, k, 0));
        try model.forward(true);
        try model.backward();
        segs += @floatFromInt(model.segments);
        try model.getGrads(grad);
        var o: usize = 0;
        for (sel) |t| {
            @memcpy(gk[k * sel_len + o ..][0..t.len()], grad[t.off..][0..t.len()]);
            o += t.len();
        }
    }

    // ---- directions
    var dirs: std.ArrayList(Dir) = .empty;
    defer {
        for (dirs.items) |d| gpa.free(d.v);
        dirs.deinit(gpa);
    }
    const mk = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList(Dir), n: usize, name: []const u8) ![]f32 {
            const v = try a.alloc(f32, n);
            @memset(v, 0);
            try list.append(a, .{ .name = name, .v = v });
            return v;
        }
        fn normalise(v: []f32) void {
            var s: f64 = 0;
            for (v) |x| s += @as(f64, x) * x;
            const inv: f32 = @floatCast(1 / @sqrt(@max(s, 1e-300)));
            for (v) |*x| x.* *= inv;
        }
    };
    {
        const v = try mk.f(gpa, &dirs, total, "b_q, all counts (boundary rate)");
        @memset(v[lay.b_q.off..][0..lay.b_q.len()], 1);
        mk.normalise(v);
    }
    const names = [_][]const u8{ "b_q[c=1]", "b_q[c=2]", "b_q[c=3]", "b_q[c=4]", "b_q[c=5]", "b_q[c=6]" };
    for (names, 0..) |name, ci| {
        if (ci + 1 >= L.c.n_max) break;
        const v = try mk.f(gpa, &dirs, total, name);
        v[lay.b_q.off + ci] = 1;
    }
    {
        // mean ST gradient on (b_q, w_qb), and on the head
        const vb = try mk.f(gpa, &dirs, total, "mean estimated gradient on (w_qb, b_q)");
        const vh = try mk.f(gpa, &dirs, total, "control: mean gradient on the output head");
        for (0..K) |k| {
            const g = gk[k * sel_len ..][0..sel_len];
            var o: usize = 0;
            for (sel, 0..) |t, si| {
                const dst = if (si < 2) vb else vh;
                for (g[o..][0..t.len()], dst[t.off..][0..t.len()]) |x, *y| y.* += x;
                o += t.len();
            }
        }
        mk.normalise(vb);
        mk.normalise(vh);
    }

    // ---- ST projections per sample
    const nd = dirs.items.len;
    const st = try gpa.alloc(MeanSe, nd);
    defer gpa.free(st);
    @memset(st, .{});
    for (0..K) |k| {
        const g = gk[k * sel_len ..][0..sel_len];
        for (dirs.items, 0..) |d, di| {
            var s: f64 = 0;
            var o: usize = 0;
            for (sel) |t| {
                s += dotSlice(g[o..][0..t.len()], d.v[t.off..][0..t.len()]);
                o += t.len();
            }
            st[di].add(s);
        }
    }

    // ---- pass 2: central differences with common random numbers
    const fd = try gpa.alloc(MeanSe, nd * deltas.len);
    defer gpa.free(fd);
    @memset(fd, .{});
    for (0..K) |k| {
        const doc = (k * B) % (L.docs - B + 1);
        try L.setDocs(doc, B, inputs, targets);
        for (dirs.items, 0..) |d, di| {
            for (deltas, 0..) |delta, dj| {
                var lv: [2]f64 = undefined;
                for ([_]f32{ 1, -1 }, 0..) |sign, si| {
                    for (work, base, d.v) |*w, b, x| w.* = b + sign * delta * x;
                    try model.setParams(work);
                    model.setNoiseSeed(segments.seedOf(0x9b1a, k, 0));
                    try model.forward(false);
                    try model.getTrainLosses(losses);
                    var s: f64 = 0;
                    for (losses) |x| s += x;
                    lv[si] = s / @as(f64, @floatFromInt(N));
                }
                fd[di * deltas.len + dj].add((lv[0] - lv[1]) / (2 * delta));
            }
        }
        if ((k + 1) % 16 == 0) {
            try log.print("  {d}/{d} samples\n", .{ k + 1, K });
            try log.flush();
        }
    }
    try model.setParams(base);

    try log.print("run {s} ({s}): {d} samples of {d} val docs, tau {d:.3}, beta_m {d:.2}, beta_z {d:.2}, free_bits {d:.2}, {d:.2} bytes/segment\n", .{
        run_name, params_file orelse "params.bin", K, B, tau, beta_m, beta_z, free_bits, @as(f64, @floatFromInt(K * N)) / segs,
    });
    try log.writeAll("directional derivative of the per-byte -ELBO (nats), mean +- se over samples\n");
    var est_buf: [32]u8 = undefined;
    const est = if (sf_horizon > 0) try std.fmt.bufPrint(&est_buf, "score fn (H={d})", .{sf_horizon}) else "straight-through";
    try log.print("{s:<44} {s:>22} {s:>22} {s:>22}\n", .{ "direction", est, "FD delta 0.05", "FD delta 0.2" });
    for (dirs.items, 0..) |d, di| {
        try log.print("{s:<44} {e:>11.3} +- {e:<8.2}", .{ d.name, st[di].mean(), st[di].se() });
        for (0..deltas.len) |dj| {
            const m = fd[di * deltas.len + dj];
            try log.print(" {e:>11.3} +- {e:<8.2}", .{ m.mean(), m.se() });
        }
        try log.writeAll("\n");
    }
}
