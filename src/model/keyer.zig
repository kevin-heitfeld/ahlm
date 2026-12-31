//! N21 Lightweight Contrastive Semantic Keyer (`SemanticKeyer` + `ahlm-bench keyer-train`).
//!
//! Trains a tiny (~132K-param, ~529 KB) 2-layer MLP projection head on top of frozen B-det
//! lower-trunk chunk embeddings (`main.output()`, `d = 384`) using symmetric multi-view InfoNCE
//! on `(intro, later_doc)` WorldStream pairs.
//!
//! Solves Task D cross-paragraph unseen-probe retrieval (where lexical 4-grams get ~0% recall
//! and raw unsupervised LM embeddings suffer 100% false-positive rate) with zero backbone
//! retraining and auto-calibrated false-positive thresholding on held-out unseen controls.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const bdet = @import("bdet.zig");
const bdet_cfg = @import("bdet_config.zig");
const auxmod = @import("auxpred.zig");
const fastmem = @import("fastmem.zig");
const slowmoe = @import("slowmoe.zig");
const Rng = @import("../core/rng.zig").Rng;
const Json = @import("../core/json.zig").Writer;
const ws = @import("../synth/worldstream.zig");

const file_magic_prefix = "AHLK01";

pub const EmbedMode = enum(u8) {
    lo = 0,
    hi = 1,
    lo_hi = 2,
};

fn randNormal(r: *Rng) f64 {
    const r1 = @max(1e-12, r.uniform());
    const r2 = r.uniform();
    return @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
}

fn gelu(x: f32) f32 {
    // Tanh GELU approximation (matches CUDA kernels.cu)
    const k0: f32 = 0.7978845608;
    const k1: f32 = 0.044715;
    const u = k0 * (x + k1 * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(u));
}

fn geluDeriv(x: f32) f32 {
    const k0: f32 = 0.7978845608;
    const k1: f32 = 0.044715;
    const x2 = x * x;
    const u = k0 * (x + k1 * x * x2);
    const th = std.math.tanh(u);
    const sech2 = 1.0 - th * th;
    const du = k0 * (1.0 + 3.0 * k1 * x2);
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du;
}

pub const Keyer = struct {
    gpa: std.mem.Allocator,
    d_in: usize,
    d_hid: usize,
    d_out: usize,
    embed_mode: u8 = 0, // 0=lo, 1=hi, 2=lo_hi (stored in magic byte 6 low nibble)
    mv_k: u8 = 0, // N32: 0=doc-mean keyer, >0=chunk-level MaxSim keyer (stored in magic byte 7)
    strip_templates: bool = false, // N38: strip Title:/Question:/Answer: wrapper markers (stored in magic byte 6 bit 7)
    cal_thresh: f32 = 0.45,
    cal_sem_lex: f32 = 0.45,
    mean: []f32, // [d_in]
    inv_std: []f32, // [d_in]
    w1: []f32, // [d_in * d_hid]
    b1: []f32, // [d_hid]
    w2: []f32, // [d_hid * d_out]
    b2: []f32, // [d_out]

    pub fn init(gpa: std.mem.Allocator, d_in: usize, d_hid: usize, d_out: usize, seed: u64) !Keyer {
        const mean = try gpa.alloc(f32, d_in);
        errdefer gpa.free(mean);
        const inv_std = try gpa.alloc(f32, d_in);
        errdefer gpa.free(inv_std);
        const w1 = try gpa.alloc(f32, d_in * d_hid);
        errdefer gpa.free(w1);
        const b1 = try gpa.alloc(f32, d_hid);
        errdefer gpa.free(b1);
        const w2 = try gpa.alloc(f32, d_hid * d_out);
        errdefer gpa.free(w2);
        const b2 = try gpa.alloc(f32, d_out);
        errdefer gpa.free(b2);

        @memset(mean, 0);
        @memset(inv_std, 1);
        @memset(b1, 0);
        @memset(b2, 0);

        var rng = Rng.init(seed);
        const s1: f32 = @floatCast(@sqrt(2.0 / @as(f64, @floatFromInt(d_in))));
        const s2: f32 = @floatCast(@sqrt(1.0 / @as(f64, @floatFromInt(d_hid))));
        for (w1) |*v| v.* = @as(f32, @floatCast(randNormal(&rng))) * s1;
        for (w2) |*v| v.* = @as(f32, @floatCast(randNormal(&rng))) * s2;

        return .{
            .gpa = gpa,
            .d_in = d_in,
            .d_hid = d_hid,
            .d_out = d_out,
            .mean = mean,
            .inv_std = inv_std,
            .w1 = w1,
            .b1 = b1,
            .w2 = w2,
            .b2 = b2,
        };
    }

    pub fn deinit(self: *Keyer) void {
        self.gpa.free(self.mean);
        self.gpa.free(self.inv_std);
        self.gpa.free(self.w1);
        self.gpa.free(self.b1);
        self.gpa.free(self.w2);
        self.gpa.free(self.b2);
    }

    pub fn paramCount(self: *const Keyer) usize {
        return self.w1.len + self.b1.len + self.w2.len + self.b2.len;
    }

    /// Project a single raw `d_in`-dim chunk embedding to a unit-norm `d_out`-dim semantic key.
    pub fn project(self: *const Keyer, raw: []const f32, out: []f32) void {
        std.debug.assert(raw.len == self.d_in and out.len == self.d_out);
        var xn_buf: [2048]f32 = undefined;
        var h_buf: [2048]f32 = undefined;
        std.debug.assert(self.d_in <= xn_buf.len and self.d_hid <= h_buf.len);
        const xn = xn_buf[0..self.d_in];
        const h = h_buf[0..self.d_hid];
        for (0..self.d_in) |i| xn[i] = (raw[i] - self.mean[i]) * self.inv_std[i];
        @memcpy(h, self.b1);
        for (0..self.d_in) |i| {
            axpyF32(h, self.w1[i * self.d_hid ..][0..self.d_hid], xn[i]);
        }
        for (0..self.d_hid) |j| h[j] = gelu(h[j]);
        @memcpy(out, self.b2);
        for (0..self.d_hid) |j| {
            axpyF32(out, self.w2[j * self.d_out ..][0..self.d_out], h[j]);
        }
        var nsq: f64 = 0;
        for (out) |v| nsq += @as(f64, v) * @as(f64, v);
        const inv_n: f32 = if (nsq > 1e-12) @floatCast(1.0 / @sqrt(nsq)) else 0.0;
        for (out) |*v| v.* *= inv_n;
    }

    pub fn save(self: *const Keyer, io: Io, path: []const u8) !void {
        if (std.fs.path.dirname(path)) |parent| {
            try Io.Dir.cwd().createDirPath(io, parent);
        }
        var f = try Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var buf: [1 << 15]u8 = undefined;
        var fw = f.writer(io, &buf);
        const w = &fw.interface;
        const mode_byte: u8 = (self.embed_mode & 0x0F) | (if (self.strip_templates) @as(u8, 0x80) else 0);
        var magic_hdr: [8]u8 = .{ 'A', 'H', 'L', 'K', '0', '1', mode_byte, self.mv_k };
        try w.writeAll(&magic_hdr);
        var hdr: [20]u8 = @splat(0);
        std.mem.writeInt(u32, hdr[0..4], @intCast(self.d_in), .little);
        std.mem.writeInt(u32, hdr[4..8], @intCast(self.d_hid), .little);
        std.mem.writeInt(u32, hdr[8..12], @intCast(self.d_out), .little);
        std.mem.writeInt(u32, hdr[12..16], @bitCast(self.cal_thresh), .little);
        std.mem.writeInt(u32, hdr[16..20], @bitCast(self.cal_sem_lex), .little);
        try w.writeAll(&hdr);
        try w.writeAll(std.mem.sliceAsBytes(self.mean));
        try w.writeAll(std.mem.sliceAsBytes(self.inv_std));
        try w.writeAll(std.mem.sliceAsBytes(self.w1));
        try w.writeAll(std.mem.sliceAsBytes(self.b1));
        try w.writeAll(std.mem.sliceAsBytes(self.w2));
        try w.writeAll(std.mem.sliceAsBytes(self.b2));
        try w.flush();
    }

    pub fn load(gpa: std.mem.Allocator, io: Io, path: []const u8) !Keyer {
        const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(raw);
        if (raw.len < 28 or !std.mem.eql(u8, raw[0..6], file_magic_prefix)) return error.BadDataFile;
        const embed_mode: u8 = raw[6] & 0x0F;
        const strip_templates: bool = (raw[6] & 0x80) != 0;
        const mv_k: u8 = raw[7];
        const d_in: usize = std.mem.readInt(u32, raw[8..12], .little);
        const d_hid: usize = std.mem.readInt(u32, raw[12..16], .little);
        const d_out: usize = std.mem.readInt(u32, raw[16..20], .little);
        const cal_thresh: f32 = @bitCast(std.mem.readInt(u32, raw[20..24], .little));
        const cal_sem_lex: f32 = @bitCast(std.mem.readInt(u32, raw[24..28], .little));
        if (d_in == 0 or d_hid == 0 or d_out == 0 or d_in > 2048 or d_hid > 2048 or d_out > 2048) return error.BadDataFile;
        const n_floats = 2 * d_in + d_in * d_hid + d_hid + d_hid * d_out + d_out;
        if (raw.len != 28 + n_floats * @sizeOf(f32)) return error.BadDataFile;
        var k = try Keyer.init(gpa, d_in, d_hid, d_out, 1);
        errdefer k.deinit();
        k.embed_mode = embed_mode;
        k.mv_k = mv_k;
        k.strip_templates = strip_templates;
        k.cal_thresh = cal_thresh;
        k.cal_sem_lex = cal_sem_lex;
        var off: usize = 28;
        inline for (.{ k.mean, k.inv_std, k.w1, k.b1, k.w2, k.b2 }) |sl| {
            const nb = sl.len * @sizeOf(f32);
            @memcpy(std.mem.sliceAsBytes(sl), raw[off..][0..nb]);
            off += nb;
        }
        return k;
    }

    /// Copy trainable weights `(w1, b1, w2, b2)` from `src`.
    fn copyWeightsFrom(self: *Keyer, src: *const Keyer) void {
        @memcpy(self.w1, src.w1);
        @memcpy(self.b1, src.b1);
        @memcpy(self.w2, src.w2);
        @memcpy(self.b2, src.b2);
    }
};

pub const TrainConfig = struct {
    steps: usize = 1500,
    batch_size: usize = 128,
    lr: f32 = 1e-3,
    wd: f32 = 1e-2,
    tau: f32 = 0.07,
    dropout: f32 = 0.15,
    in_dropout: f32 = 0.0,
    target_fp: f32 = 0.03,
    seed: u64 = 1,
};

pub const EvalMetrics = struct {
    recall1: f64,
    hit_rate: f64,
    precision: f64,
    exact_at_thresh: f64,
    ctrl_fp: f64,
    mean_pos_sim: f64,
    mean_neg_max: f64,
};

pub const TrainResult = struct {
    final_loss: f64,
    best_step: usize,
    val_xpara: EvalMetrics,
    val_lit: EvalMetrics,
    cal_thresh: f32,
};

const V8 = @Vector(8, f32);

inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var i: usize = 0;
    var acc: V8 = @splat(0);
    while (i + 8 <= n) : (i += 8) {
        const va: V8 = a[i..][0..8].*;
        const vb: V8 = b[i..][0..8].*;
        acc += va * vb;
    }
    var s: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) s += a[i] * b[i];
    return s;
}

inline fn axpyF32(dst: []f32, src: []const f32, alpha: f32) void {
    const n = dst.len;
    var i: usize = 0;
    const va: V8 = @splat(alpha);
    while (i + 8 <= n) : (i += 8) {
        const vd: V8 = dst[i..][0..8].*;
        const vs: V8 = src[i..][0..8].*;
        dst[i..][0..8].* = vd + va * vs;
    }
    while (i < n) : (i += 1) dst[i] += alpha * src[i];
}

/// Evaluate retrieval accuracy & FP rate of `keyer` on a held-out store `store_raw` (`[M, d_in]`),
/// positive queries `pos_raw` (`[M, d_in]`, matching index `0..M`), and unseen control queries
/// `ctrl_raw` (`[C, d_in]`).
pub fn evalSplit(
    gpa: std.mem.Allocator,
    keyer: *const Keyer,
    store_raw: []const f32,
    pos_raw: []const f32,
    ctrl_raw: []const f32,
    thresh: f32,
) !EvalMetrics {
    const d_in = keyer.d_in;
    const d_out = keyer.d_out;
    const M = store_raw.len / d_in;
    const C = ctrl_raw.len / d_in;
    const store_p = try gpa.alloc(f32, M * d_out);
    defer gpa.free(store_p);
    for (0..M) |i| keyer.project(store_raw[i * d_in ..][0..d_in], store_p[i * d_out ..][0..d_out]);

    const q_p = try gpa.alloc(f32, d_out);
    defer gpa.free(q_p);

    var r1: usize = 0;
    var hits: usize = 0;
    var exact_t: usize = 0;
    var pos_sim_sum: f64 = 0;
    for (0..M) |i| {
        keyer.project(pos_raw[i * d_in ..][0..d_in], q_p);
        var best_j: usize = 0;
        var best_s: f32 = -2.0;
        for (0..M) |j| {
            const s = dotF32(q_p, store_p[j * d_out ..][0..d_out]);
            if (s > best_s) {
                best_s = s;
                best_j = j;
            }
        }
        pos_sim_sum += dotF32(q_p, store_p[i * d_out ..][0..d_out]);
        if (best_j == i) r1 += 1;
        if (best_s >= thresh) {
            hits += 1;
            if (best_j == i) exact_t += 1;
        }
    }

    var fp: usize = 0;
    var neg_max_sum: f64 = 0;
    for (0..C) |i| {
        keyer.project(ctrl_raw[i * d_in ..][0..d_in], q_p);
        var best_s: f32 = -2.0;
        for (0..M) |j| {
            const s = dotF32(q_p, store_p[j * d_out ..][0..d_out]);
            if (s > best_s) best_s = s;
        }
        neg_max_sum += best_s;
        if (best_s >= thresh) fp += 1;
    }

    const mf: f64 = @floatFromInt(@max(@as(usize, 1), M));
    const cf: f64 = @floatFromInt(@max(@as(usize, 1), C));
    return .{
        .recall1 = @as(f64, @floatFromInt(r1)) / mf,
        .hit_rate = @as(f64, @floatFromInt(hits)) / mf,
        .precision = if (hits > 0) @as(f64, @floatFromInt(exact_t)) / @as(f64, @floatFromInt(hits)) else 0.0,
        .exact_at_thresh = @as(f64, @floatFromInt(exact_t)) / mf,
        .ctrl_fp = @as(f64, @floatFromInt(fp)) / cf,
        .mean_pos_sim = pos_sim_sum / mf,
        .mean_neg_max = neg_max_sum / cf,
    };
}

/// Calibrate similarity threshold on held-out unseen control queries against `store_raw`
/// so control false-positive rate is `<= target_fp` (with a small +0.01 safety margin).
pub fn calibrateThreshold(
    gpa: std.mem.Allocator,
    keyer: *const Keyer,
    store_raw: []const f32,
    ctrl_raw: []const f32,
    target_fp: f32,
) !f32 {
    const d_in = keyer.d_in;
    const d_out = keyer.d_out;
    const M = store_raw.len / d_in;
    const C = ctrl_raw.len / d_in;
    if (M == 0 or C == 0) return 0.45;
    const store_p = try gpa.alloc(f32, M * d_out);
    defer gpa.free(store_p);
    for (0..M) |i| keyer.project(store_raw[i * d_in ..][0..d_in], store_p[i * d_out ..][0..d_out]);

    const q_p = try gpa.alloc(f32, d_out);
    defer gpa.free(q_p);
    const max_sims = try gpa.alloc(f32, C);
    defer gpa.free(max_sims);
    for (0..C) |i| {
        keyer.project(ctrl_raw[i * d_in ..][0..d_in], q_p);
        var best_s: f32 = -2.0;
        for (0..M) |j| {
            const s = dotF32(q_p, store_p[j * d_out ..][0..d_out]);
            if (s > best_s) best_s = s;
        }
        max_sims[i] = best_s;
    }
    std.sort.pdq(f32, max_sims, {}, std.sort.asc(f32));
    const q_frac: f32 = std.math.clamp(1.0 - target_fp, 0.50, 0.995);
    const idx: usize = @min(C - 1, @as(usize, @intFromFloat(@ceil(q_frac * @as(f32, @floatFromInt(C - 1))))));
    return std.math.clamp(max_sims[idx] + 0.01, 0.25, 0.90);
}

/// Forward + exact analytical backward for one symmetric InfoNCE batch of `B` pairs `(A, P)`.
/// Accumulates gradients into `(gw1, gb1, gw2, gb2)` (caller must zero them first) and returns mean loss.
fn infoNceBatchGrad(
    keyer: *const Keyer,
    a_raw: []const f32, // [B * d_in]
    p_raw: []const f32, // [B * d_in]
    B: usize,
    tau: f32,
    dropout: f32,
    in_dropout: f32,
    drop_rng: ?*Rng,
    gw1: []f32,
    gb1: []f32,
    gw2: []f32,
    gb2: []f32,
    scratch: *BatchScratch,
) f64 {
    const d_in = keyer.d_in;
    const d_hid = keyer.d_hid;
    const d_out = keyer.d_out;
    const inv_tau: f32 = 1.0 / tau;
    const use_drop = (dropout > 0.0 and dropout < 0.99 and drop_rng != null);
    const keep_p: f64 = 1.0 - @as(f64, dropout);
    const drop_scale: f32 = if (use_drop) @floatCast(1.0 / keep_p) else 1.0;
    const use_in_drop = (in_dropout > 0.0 and in_dropout < 0.99 and drop_rng != null);
    const in_keep_p: f64 = 1.0 - @as(f64, in_dropout);
    const in_drop_scale: f32 = if (use_in_drop) @floatCast(1.0 / in_keep_p) else 1.0;

    // Helper: forward both sides (side 0 = A, side 1 = P)
    const sides_raw = [2][]const f32{ a_raw, p_raw };
    for (0..2) |side| {
        const src = sides_raw[side];
        const xn = scratch.xn[side];
        const pre = scratch.pre[side];
        const h = scratch.h[side];
        const dmask = scratch.dmask[side];
        const y = scratch.y[side];
        const u = scratch.u[side];
        const inv_n = scratch.inv_norm[side];
        for (0..B) |b| {
            const r_b = src[b * d_in ..][0..d_in];
            const xn_b = xn[b * d_in ..][0..d_in];
            for (0..d_in) |i| {
                const v = (r_b[i] - keyer.mean[i]) * keyer.inv_std[i];
                xn_b[i] = if (use_in_drop) (if (drop_rng.?.uniform() < in_keep_p) v * in_drop_scale else 0.0) else v;
            }
            const pre_b = pre[b * d_hid ..][0..d_hid];
            const h_b = h[b * d_hid ..][0..d_hid];
            const dm_b = dmask[b * d_hid ..][0..d_hid];
            @memcpy(pre_b, keyer.b1);
            for (0..d_in) |i| {
                const xi = xn_b[i];
                if (xi != 0.0) axpyF32(pre_b, keyer.w1[i * d_hid ..][0..d_hid], xi);
            }
            for (0..d_hid) |j| {
                const m: f32 = if (use_drop) (if (drop_rng.?.uniform() < keep_p) drop_scale else 0.0) else 1.0;
                dm_b[j] = m;
                h_b[j] = gelu(pre_b[j]) * m;
            }
            const y_b = y[b * d_out ..][0..d_out];
            const u_b = u[b * d_out ..][0..d_out];
            @memcpy(y_b, keyer.b2);
            for (0..d_hid) |j| {
                const hj = h_b[j];
                if (hj != 0.0) axpyF32(y_b, keyer.w2[j * d_out ..][0..d_out], hj);
            }
            var nsq: f64 = 0;
            for (y_b) |v| nsq += @as(f64, v) * @as(f64, v);
            const inorm: f32 = if (nsq > 1e-12) @floatCast(1.0 / @sqrt(nsq)) else 0.0;
            inv_n[b] = inorm;
            for (0..d_out) |k| u_b[k] = y_b[k] * inorm;
        }
    }

    // Similarity matrix S[i, j] = (uA[i] . uP[j]) / tau
    const S = scratch.sim[0 .. B * B];
    const dS = scratch.dsim[0 .. B * B];
    @memset(dS, 0);
    for (0..B) |i| {
        const ua = scratch.u[0][i * d_out ..][0..d_out];
        for (0..B) |j| {
            const up = scratch.u[1][j * d_out ..][0..d_out];
            S[i * B + j] = dotF32(ua, up) * inv_tau;
        }
    }

    const scale_ce: f32 = 0.5 / @as(f32, @floatFromInt(B));
    var loss_tot: f64 = 0;

    // Row-wise CE (A -> P)
    for (0..B) |i| {
        const row = S[i * B ..][0..B];
        var mx: f32 = -std.math.inf(f32);
        for (row) |v| mx = @max(mx, v);
        var sum_e: f64 = 0;
        for (row) |v| sum_e += @exp(@as(f64, v - mx));
        const lse: f64 = @as(f64, mx) + @log(sum_e);
        loss_tot += 0.5 * (lse - @as(f64, row[i]));
        const inv_se: f64 = 1.0 / sum_e;
        for (0..B) |j| {
            const p: f32 = @floatCast(@exp(@as(f64, row[j] - mx)) * inv_se);
            dS[i * B + j] += scale_ce * (p - (if (i == j) @as(f32, 1.0) else @as(f32, 0.0)));
        }
    }

    // Col-wise CE (P -> A)
    for (0..B) |j| {
        var mx: f32 = -std.math.inf(f32);
        for (0..B) |i| mx = @max(mx, S[i * B + j]);
        var sum_e: f64 = 0;
        for (0..B) |i| sum_e += @exp(@as(f64, S[i * B + j] - mx));
        const lse: f64 = @as(f64, mx) + @log(sum_e);
        loss_tot += 0.5 * (lse - @as(f64, S[j * B + j]));
        const inv_se: f64 = 1.0 / sum_e;
        for (0..B) |i| {
            const p: f32 = @floatCast(@exp(@as(f64, S[i * B + j] - mx)) * inv_se);
            dS[i * B + j] += scale_ce * (p - (if (i == j) @as(f32, 1.0) else @as(f32, 0.0)));
        }
    }

    // Backprop to uA and uP
    const duA = scratch.du[0][0 .. B * d_out];
    const duP = scratch.du[1][0 .. B * d_out];
    @memset(duA, 0);
    @memset(duP, 0);
    for (0..B) |i| {
        const dua = duA[i * d_out ..][0..d_out];
        const ua = scratch.u[0][i * d_out ..][0..d_out];
        for (0..B) |j| {
            const g = dS[i * B + j] * inv_tau;
            const up = scratch.u[1][j * d_out ..][0..d_out];
            const dup = duP[j * d_out ..][0..d_out];
            for (0..d_out) |k| {
                dua[k] += g * up[k];
                dup[k] += g * ua[k];
            }
        }
    }

    // Backprop through L2 norm -> W2, b2 -> GELU -> W1, b1 for both sides
    for (0..2) |side| {
        const xn = scratch.xn[side];
        const pre = scratch.pre[side];
        const h = scratch.h[side];
        const u = scratch.u[side];
        const inv_n = scratch.inv_norm[side];
        const du = scratch.du[side];
        const dy = scratch.dy;
        const dh = scratch.dh;
        for (0..B) |b| {
            const u_b = u[b * d_out ..][0..d_out];
            const du_b = du[b * d_out ..][0..d_out];
            const inorm = inv_n[b];
            const dot_u = dotF32(u_b, du_b);
            for (0..d_out) |k| {
                const dyk = (du_b[k] - u_b[k] * dot_u) * inorm;
                dy[k] = dyk;
                gb2[k] += dyk;
            }
            const h_b = h[b * d_hid ..][0..d_hid];
            const pre_b = pre[b * d_hid ..][0..d_hid];
            const dm_b = scratch.dmask[side][b * d_hid ..][0..d_hid];
            for (0..d_hid) |j| {
                const hj = h_b[j];
                const wrow = keyer.w2[j * d_out ..][0..d_out];
                const gwrow = gw2[j * d_out ..][0..d_out];
                if (hj != 0.0) axpyF32(gwrow, dy, hj);
                const s = dotF32(wrow, dy);
                const dpre = s * dm_b[j] * geluDeriv(pre_b[j]);
                dh[j] = dpre;
                gb1[j] += dpre;
            }
            const xn_b = xn[b * d_in ..][0..d_in];
            for (0..d_in) |i| {
                const xi = xn_b[i];
                if (xi != 0.0) axpyF32(gw1[i * d_hid ..][0..d_hid], dh, xi);
            }
        }
    }

    return loss_tot / @as(f64, @floatFromInt(B));
}

const BatchScratch = struct {
    gpa: std.mem.Allocator,
    xn: [2][]f32,
    pre: [2][]f32,
    h: [2][]f32,
    dmask: [2][]f32,
    y: [2][]f32,
    u: [2][]f32,
    du: [2][]f32,
    inv_norm: [2][]f32,
    sim: []f32,
    dsim: []f32,
    dy: []f32,
    dh: []f32,

    fn init(gpa: std.mem.Allocator, max_b: usize, d_in: usize, d_hid: usize, d_out: usize) !BatchScratch {
        var s: BatchScratch = undefined;
        s.gpa = gpa;
        for (0..2) |i| {
            s.xn[i] = try gpa.alloc(f32, max_b * d_in);
            s.pre[i] = try gpa.alloc(f32, max_b * d_hid);
            s.h[i] = try gpa.alloc(f32, max_b * d_hid);
            s.dmask[i] = try gpa.alloc(f32, max_b * d_hid);
            s.y[i] = try gpa.alloc(f32, max_b * d_out);
            s.u[i] = try gpa.alloc(f32, max_b * d_out);
            s.du[i] = try gpa.alloc(f32, max_b * d_out);
            s.inv_norm[i] = try gpa.alloc(f32, max_b);
        }
        s.sim = try gpa.alloc(f32, max_b * max_b);
        s.dsim = try gpa.alloc(f32, max_b * max_b);
        s.dy = try gpa.alloc(f32, d_out);
        s.dh = try gpa.alloc(f32, d_hid);
        return s;
    }

    fn deinit(self: *BatchScratch) void {
        for (0..2) |i| {
            self.gpa.free(self.xn[i]);
            self.gpa.free(self.pre[i]);
            self.gpa.free(self.h[i]);
            self.gpa.free(self.dmask[i]);
            self.gpa.free(self.y[i]);
            self.gpa.free(self.u[i]);
            self.gpa.free(self.du[i]);
            self.gpa.free(self.inv_norm[i]);
        }
        self.gpa.free(self.sim);
        self.gpa.free(self.dsim);
        self.gpa.free(self.dy);
        self.gpa.free(self.dh);
    }
};

fn adamwStep(p: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, wd: f32, step: usize) void {
    const b1: f32 = 0.9;
    const b2: f32 = 0.999;
    const eps: f32 = 1e-8;
    const sf: f32 = @floatFromInt(step);
    const bc1: f32 = 1.0 - std.math.pow(f32, b1, sf);
    const bc2: f32 = 1.0 - std.math.pow(f32, b2, sf);
    const step_size: f32 = lr / bc1;
    const inv_bc2: f32 = 1.0 / bc2;
    for (p, g, m, v) |*pv, gv, *mv, *vv| {
        mv.* = b1 * mv.* + (1.0 - b1) * gv;
        vv.* = b2 * vv.* + (1.0 - b2) * gv * gv;
        const denom: f32 = @sqrt(vv.* * inv_bc2) + eps;
        pv.* = pv.* * (1.0 - lr * wd) - step_size * (mv.* / denom);
    }
}

/// Pure-CPU multi-view symmetric InfoNCE trainer over pre-extracted frozen `B-det` embeddings.
///
/// Layout:
///   - `train_intros`: `[N_tr * d_in]` intro embeddings (`doc_0[8..256]`)
///   - `train_views`:  `[N_tr * n_views * d_in]` positive view embeddings per world (e.g. lit48 + xpara96s + xpara248s)
///   - `val_intros`, `val_lit`, `val_xpara`: `[N_val * d_in]` held-out recurring worlds
///   - `val_ctrl`: `[N_ctrl * d_in]` held-out unseen negative control probes
pub fn trainFromEmbeddings(
    gpa: std.mem.Allocator,
    keyer: *Keyer,
    train_intros: []const f32,
    train_views: []const f32,
    n_views: usize,
    val_intros: []const f32,
    val_lit: []const f32,
    val_xpara: []const f32,
    val_ctrl: []const f32,
    cfg: TrainConfig,
) !TrainResult {
    const d_in = keyer.d_in;
    const d_hid = keyer.d_hid;
    const d_out = keyer.d_out;
    const N_tr = train_intros.len / d_in;
    std.debug.assert(N_tr >= 2 and n_views >= 1);

    // 1. Compute standardization stats (mean, inv_std) strictly on training embeddings
    const sum = try gpa.alloc(f64, d_in);
    defer gpa.free(sum);
    const sumsq = try gpa.alloc(f64, d_in);
    defer gpa.free(sumsq);
    @memset(sum, 0);
    @memset(sumsq, 0);
    const total_tr_vecs = N_tr * (1 + n_views);
    for (0..N_tr) |w| {
        const r = train_intros[w * d_in ..][0..d_in];
        for (0..d_in) |j| {
            const v: f64 = r[j];
            sum[j] += v;
            sumsq[j] += v * v;
        }
        for (0..n_views) |vi| {
            const rv = train_views[(w * n_views + vi) * d_in ..][0..d_in];
            for (0..d_in) |j| {
                const v: f64 = rv[j];
                sum[j] += v;
                sumsq[j] += v * v;
            }
        }
    }
    const inv_tot: f64 = 1.0 / @as(f64, @floatFromInt(total_tr_vecs));
    for (0..d_in) |j| {
        const mu = sum[j] * inv_tot;
        const vr = @max(0.0, sumsq[j] * inv_tot - mu * mu);
        keyer.mean[j] = @floatCast(mu);
        keyer.inv_std[j] = @floatCast(1.0 / @sqrt(vr + 1e-4));
    }

    const B = @min(cfg.batch_size, N_tr);
    var scratch = try BatchScratch.init(gpa, B, d_in, d_hid, d_out);
    defer scratch.deinit();

    const gw1 = try gpa.alloc(f32, keyer.w1.len);
    defer gpa.free(gw1);
    const gb1 = try gpa.alloc(f32, keyer.b1.len);
    defer gpa.free(gb1);
    const gw2 = try gpa.alloc(f32, keyer.w2.len);
    defer gpa.free(gw2);
    const gb2 = try gpa.alloc(f32, keyer.b2.len);
    defer gpa.free(gb2);

    const mw1 = try gpa.alloc(f32, keyer.w1.len);
    defer gpa.free(mw1);
    const vw1 = try gpa.alloc(f32, keyer.w1.len);
    defer gpa.free(vw1);
    const mb1 = try gpa.alloc(f32, keyer.b1.len);
    defer gpa.free(mb1);
    const vb1 = try gpa.alloc(f32, keyer.b1.len);
    defer gpa.free(vb1);
    const mw2 = try gpa.alloc(f32, keyer.w2.len);
    defer gpa.free(mw2);
    const vw2 = try gpa.alloc(f32, keyer.w2.len);
    defer gpa.free(vw2);
    const mb2 = try gpa.alloc(f32, keyer.b2.len);
    defer gpa.free(mb2);
    const vb2 = try gpa.alloc(f32, keyer.b2.len);
    defer gpa.free(vb2);
    @memset(mw1, 0);
    @memset(vw1, 0);
    @memset(mb1, 0);
    @memset(vb1, 0);
    @memset(mw2, 0);
    @memset(vw2, 0);
    @memset(mb2, 0);
    @memset(vb2, 0);

    const batch_a = try gpa.alloc(f32, B * d_in);
    defer gpa.free(batch_a);
    const batch_p = try gpa.alloc(f32, B * d_in);
    defer gpa.free(batch_p);
    const perm = try gpa.alloc(usize, N_tr);
    defer gpa.free(perm);
    for (0..N_tr) |i| perm[i] = i;

    var best_keyer = try Keyer.init(gpa, d_in, d_hid, d_out, cfg.seed);
    defer best_keyer.deinit();
    best_keyer.copyWeightsFrom(keyer);
    @memcpy(best_keyer.mean, keyer.mean);
    @memcpy(best_keyer.inv_std, keyer.inv_std);
    var best_score: f64 = -1.0;
    var best_step: usize = 0;

    var rng = Rng.init(cfg.seed ^ 0x4B45_5945_5201);
    var cursor: usize = N_tr;
    var last_loss: f64 = 0;
    const eval_every: usize = @max(@as(usize, 1), cfg.steps / 15);
    const warmup: usize = @max(@as(usize, 1), cfg.steps / 15);

    for (1..cfg.steps + 1) |step| {
        if (cursor + B > N_tr) {
            rng.shuffle(usize, perm);
            cursor = 0;
        }
        for (0..B) |b| {
            const w = perm[cursor + b];
            @memcpy(batch_a[b * d_in ..][0..d_in], train_intros[w * d_in ..][0..d_in]);
            const vi: usize = @intCast(rng.below(n_views));
            @memcpy(batch_p[b * d_in ..][0..d_in], train_views[(w * n_views + vi) * d_in ..][0..d_in]);
        }
        cursor += B;

        @memset(gw1, 0);
        @memset(gb1, 0);
        @memset(gw2, 0);
        @memset(gb2, 0);
        last_loss = infoNceBatchGrad(keyer, batch_a, batch_p, B, cfg.tau, cfg.dropout, cfg.in_dropout, &rng, gw1, gb1, gw2, gb2, &scratch);

        // Cosine LR with linear warmup
        const lr: f32 = if (step <= warmup)
            cfg.lr * (@as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(warmup)))
        else blk: {
            const prog = @as(f64, @floatFromInt(step - warmup)) / @as(f64, @floatFromInt(@max(@as(usize, 1), cfg.steps - warmup)));
            break :blk @floatCast(@as(f64, cfg.lr) * (0.05 + 0.95 * 0.5 * (1.0 + @cos(std.math.pi * prog))));
        };

        adamwStep(keyer.w1, gw1, mw1, vw1, lr, cfg.wd, step);
        adamwStep(keyer.b1, gb1, mb1, vb1, lr, 0.0, step);
        adamwStep(keyer.w2, gw2, mw2, vw2, lr, cfg.wd, step);
        adamwStep(keyer.b2, gb2, mb2, vb2, lr, 0.0, step);

        if (val_intros.len > 0 and (step % eval_every == 0 or step == cfg.steps)) {
            const vx = try evalSplit(gpa, keyer, val_intros, val_xpara, val_ctrl, 0.45);
            const vl = try evalSplit(gpa, keyer, val_intros, val_lit, val_ctrl, 0.45);
            const score = 0.75 * vx.recall1 + 0.25 * vl.recall1;
            if (score > best_score) {
                best_score = score;
                best_step = step;
                best_keyer.copyWeightsFrom(keyer);
            }
        }
    }

    if (val_intros.len > 0 and best_score >= 0.0) {
        keyer.copyWeightsFrom(&best_keyer);
    }

    // Calibrate similarity threshold on held-out unseen controls
    const cal_t = if (val_intros.len > 0 and val_ctrl.len > 0)
        try calibrateThreshold(gpa, keyer, val_intros, val_ctrl, cfg.target_fp)
    else
        0.45;
    keyer.cal_thresh = cal_t;
    keyer.cal_sem_lex = cal_t;

    const val_x = if (val_intros.len > 0) try evalSplit(gpa, keyer, val_intros, val_xpara, val_ctrl, cal_t) else EvalMetrics{
        .recall1 = 0,
        .hit_rate = 0,
        .precision = 0,
        .exact_at_thresh = 0,
        .ctrl_fp = 0,
        .mean_pos_sim = 0,
        .mean_neg_max = 0,
    };
    const val_l = if (val_intros.len > 0) try evalSplit(gpa, keyer, val_intros, val_lit, val_ctrl, cal_t) else EvalMetrics{
        .recall1 = 0,
        .hit_rate = 0,
        .precision = 0,
        .exact_at_thresh = 0,
        .ctrl_fp = 0,
        .mean_pos_sim = 0,
        .mean_neg_max = 0,
    };

    return .{
        .final_loss = last_loss,
        .best_step = best_step,
        .val_xpara = val_x,
        .val_lit = val_l,
        .cal_thresh = cal_t,
    };
}

/// N32 ColBERT-style MaxSim score between query chunks `q_p[0..nq, d_out]` and doc chunks `d_p[0..nd, d_out]`.
fn maxSimScore(q_p: []const f32, nq: usize, d_p: []const f32, nd: usize, d_out: usize) f32 {
    if (nq == 0 or nd == 0) return -2.0;
    var sum: f32 = 0;
    for (0..nq) |r| {
        const qr = q_p[r * d_out ..][0..d_out];
        var best: f32 = -2.0;
        for (0..nd) |c| {
            const s = dotF32(qr, d_p[c * d_out ..][0..d_out]);
            if (s > best) best = s;
        }
        sum += best;
    }
    return sum / @as(f32, @floatFromInt(nq));
}

/// N32 Evaluate chunk-level MaxSim retrieval on held-out multi-vector splits (`[M, K, d_in]` + counts `[M]`).
pub fn evalSplitMultiVec(
    gpa: std.mem.Allocator,
    keyer: *const Keyer,
    store_raw: []const f32,
    store_cnt: []const u8,
    pos_raw: []const f32,
    pos_cnt: []const u8,
    ctrl_raw: []const f32,
    ctrl_cnt: []const u8,
    K: usize,
    thresh: f32,
) !EvalMetrics {
    const d_in = keyer.d_in;
    const d_out = keyer.d_out;
    const M = store_cnt.len;
    const C = ctrl_cnt.len;
    const store_p = try gpa.alloc(f32, M * K * d_out);
    defer gpa.free(store_p);
    for (0..M) |i| {
        const nd: usize = @min(K, store_cnt[i]);
        for (0..nd) |c| {
            keyer.project(store_raw[(i * K + c) * d_in ..][0..d_in], store_p[(i * K + c) * d_out ..][0..d_out]);
        }
    }
    const q_p = try gpa.alloc(f32, K * d_out);
    defer gpa.free(q_p);

    var r1: usize = 0;
    var hits: usize = 0;
    var exact_t: usize = 0;
    var pos_sim_sum: f64 = 0;
    for (0..M) |i| {
        const nq: usize = @min(K, pos_cnt[i]);
        for (0..nq) |r| keyer.project(pos_raw[(i * K + r) * d_in ..][0..d_in], q_p[r * d_out ..][0..d_out]);
        var best_j: usize = 0;
        var best_s: f32 = -2.0;
        for (0..M) |j| {
            const s = maxSimScore(q_p, nq, store_p[j * K * d_out ..], @min(K, store_cnt[j]), d_out);
            if (s > best_s) {
                best_s = s;
                best_j = j;
            }
        }
        pos_sim_sum += maxSimScore(q_p, nq, store_p[i * K * d_out ..], @min(K, store_cnt[i]), d_out);
        if (best_j == i) r1 += 1;
        if (best_s >= thresh) {
            hits += 1;
            if (best_j == i) exact_t += 1;
        }
    }

    var fp: usize = 0;
    var neg_max_sum: f64 = 0;
    for (0..C) |i| {
        const nq: usize = @min(K, ctrl_cnt[i]);
        for (0..nq) |r| keyer.project(ctrl_raw[(i * K + r) * d_in ..][0..d_in], q_p[r * d_out ..][0..d_out]);
        var best_s: f32 = -2.0;
        for (0..M) |j| {
            const s = maxSimScore(q_p, nq, store_p[j * K * d_out ..], @min(K, store_cnt[j]), d_out);
            if (s > best_s) best_s = s;
        }
        neg_max_sum += best_s;
        if (best_s >= thresh) fp += 1;
    }

    const mf: f64 = @floatFromInt(@max(@as(usize, 1), M));
    const cf: f64 = @floatFromInt(@max(@as(usize, 1), C));
    return .{
        .recall1 = @as(f64, @floatFromInt(r1)) / mf,
        .hit_rate = @as(f64, @floatFromInt(hits)) / mf,
        .precision = if (hits > 0) @as(f64, @floatFromInt(exact_t)) / @as(f64, @floatFromInt(hits)) else 0.0,
        .exact_at_thresh = @as(f64, @floatFromInt(exact_t)) / mf,
        .ctrl_fp = @as(f64, @floatFromInt(fp)) / cf,
        .mean_pos_sim = pos_sim_sum / mf,
        .mean_neg_max = neg_max_sum / cf,
    };
}

/// N32 Calibrate MaxSim threshold on held-out unseen controls so control FP <= `target_fp`.
pub fn calibrateThresholdMultiVec(
    gpa: std.mem.Allocator,
    keyer: *const Keyer,
    store_raw: []const f32,
    store_cnt: []const u8,
    ctrl_raw: []const f32,
    ctrl_cnt: []const u8,
    K: usize,
    target_fp: f32,
) !f32 {
    const d_in = keyer.d_in;
    const d_out = keyer.d_out;
    const M = store_cnt.len;
    const C = ctrl_cnt.len;
    if (M == 0 or C == 0) return 0.50;
    const store_p = try gpa.alloc(f32, M * K * d_out);
    defer gpa.free(store_p);
    for (0..M) |i| {
        const nd: usize = @min(K, store_cnt[i]);
        for (0..nd) |c| keyer.project(store_raw[(i * K + c) * d_in ..][0..d_in], store_p[(i * K + c) * d_out ..][0..d_out]);
    }
    const q_p = try gpa.alloc(f32, K * d_out);
    defer gpa.free(q_p);
    const max_sims = try gpa.alloc(f32, C);
    defer gpa.free(max_sims);
    for (0..C) |i| {
        const nq: usize = @min(K, ctrl_cnt[i]);
        for (0..nq) |r| keyer.project(ctrl_raw[(i * K + r) * d_in ..][0..d_in], q_p[r * d_out ..][0..d_out]);
        var best_s: f32 = -2.0;
        for (0..M) |j| {
            const s = maxSimScore(q_p, nq, store_p[j * K * d_out ..], @min(K, store_cnt[j]), d_out);
            if (s > best_s) best_s = s;
        }
        max_sims[i] = best_s;
    }
    std.sort.pdq(f32, max_sims, {}, std.sort.asc(f32));
    const q_frac: f32 = std.math.clamp(1.0 - target_fp, 0.50, 0.995);
    const idx: usize = @min(C - 1, @as(usize, @intFromFloat(@ceil(q_frac * @as(f32, @floatFromInt(C - 1))))));
    return std.math.clamp(max_sims[idx] + 0.01, 0.25, 0.90);
}

/// N32 Forward + exact analytical backward for symmetric ColBERT MaxSim InfoNCE over `B` worlds × `<= K` chunks.
/// `d_raw` (`side 0`) holds intro doc chunks `[B, K, d_in]` with counts `d_cnt[B]`;
/// `q_raw` (`side 1`) holds query view chunks `[B, K, d_in]` with counts `q_cnt[B]`.
/// Similarity `S[i, j] = (1 / (tau * q_cnt[i])) * sum_{r < q_cnt[i]} max_{c < d_cnt[j]} (uQ[i,r] . uD[j,c])`.
fn infoNceMaxSimBatchGrad(
    keyer: *const Keyer,
    d_raw: []const f32,
    d_cnt: []const u8,
    q_raw: []const f32,
    q_cnt: []const u8,
    B: usize,
    K: usize,
    tau: f32,
    dropout: f32,
    in_dropout: f32,
    drop_rng: ?*Rng,
    gw1: []f32,
    gb1: []f32,
    gw2: []f32,
    gb2: []f32,
    scratch: *BatchScratch,
    best_c_buf: []u8,
) f64 {
    const d_in = keyer.d_in;
    const d_hid = keyer.d_hid;
    const d_out = keyer.d_out;
    const inv_tau: f32 = 1.0 / tau;
    const use_drop = (dropout > 0.0 and dropout < 0.99 and drop_rng != null);
    const keep_p: f64 = 1.0 - @as(f64, dropout);
    const drop_scale: f32 = if (use_drop) @floatCast(1.0 / keep_p) else 1.0;
    const use_in_drop = (in_dropout > 0.0 and in_dropout < 0.99 and drop_rng != null);
    const in_keep_p: f64 = 1.0 - @as(f64, in_dropout);
    const in_drop_scale: f32 = if (use_in_drop) @floatCast(1.0 / in_keep_p) else 1.0;

    // 1. Project all active chunk vectors on both sides (side 0 = doc/intro, side 1 = query/view)
    const sides_raw = [2][]const f32{ d_raw, q_raw };
    const sides_cnt = [2][]const u8{ d_cnt, q_cnt };
    for (0..2) |side| {
        const src = sides_raw[side];
        const cnts = sides_cnt[side];
        const xn = scratch.xn[side];
        const pre = scratch.pre[side];
        const h = scratch.h[side];
        const dmask = scratch.dmask[side];
        const y = scratch.y[side];
        const u = scratch.u[side];
        const inv_n = scratch.inv_norm[side];
        for (0..B) |b| {
            const nc: usize = @min(K, cnts[b]);
            for (0..nc) |ci| {
                const row_i = b * K + ci;
                const r_b = src[row_i * d_in ..][0..d_in];
                const xn_b = xn[row_i * d_in ..][0..d_in];
                for (0..d_in) |i| {
                    const v = (r_b[i] - keyer.mean[i]) * keyer.inv_std[i];
                    xn_b[i] = if (use_in_drop) (if (drop_rng.?.uniform() < in_keep_p) v * in_drop_scale else 0.0) else v;
                }
                const pre_b = pre[row_i * d_hid ..][0..d_hid];
                const h_b = h[row_i * d_hid ..][0..d_hid];
                const dm_b = dmask[row_i * d_hid ..][0..d_hid];
                @memcpy(pre_b, keyer.b1);
                for (0..d_in) |i| {
                    const xi = xn_b[i];
                    if (xi != 0.0) axpyF32(pre_b, keyer.w1[i * d_hid ..][0..d_hid], xi);
                }
                for (0..d_hid) |j| {
                    const m: f32 = if (use_drop) (if (drop_rng.?.uniform() < keep_p) drop_scale else 0.0) else 1.0;
                    dm_b[j] = m;
                    h_b[j] = gelu(pre_b[j]) * m;
                }
                const y_b = y[row_i * d_out ..][0..d_out];
                const u_b = u[row_i * d_out ..][0..d_out];
                @memcpy(y_b, keyer.b2);
                for (0..d_hid) |j| {
                    const hj = h_b[j];
                    if (hj != 0.0) axpyF32(y_b, keyer.w2[j * d_out ..][0..d_out], hj);
                }
                var nsq: f64 = 0;
                for (y_b) |v| nsq += @as(f64, v) * @as(f64, v);
                const inorm: f32 = if (nsq > 1e-12) @floatCast(1.0 / @sqrt(nsq)) else 0.0;
                inv_n[row_i] = inorm;
                for (0..d_out) |k| u_b[k] = y_b[k] * inorm;
            }
        }
    }

    // 2. Compute MaxSim matrix S[i, j] (query i against doc j) and record argmax chunk indices
    const S = scratch.sim[0 .. B * B];
    const dS = scratch.dsim[0 .. B * B];
    @memset(dS, 0);
    for (0..B) |i| {
        const nq: usize = @min(K, q_cnt[i]);
        const inv_nq: f32 = if (nq > 0) inv_tau / @as(f32, @floatFromInt(nq)) else 0.0;
        for (0..B) |j| {
            const nd: usize = @min(K, d_cnt[j]);
            var sum_m: f32 = 0;
            for (0..nq) |r| {
                const uq = scratch.u[1][(i * K + r) * d_out ..][0..d_out];
                var best_s: f32 = -std.math.inf(f32);
                var best_c: u8 = 0;
                for (0..nd) |c| {
                    const ud = scratch.u[0][(j * K + c) * d_out ..][0..d_out];
                    const sc = dotF32(uq, ud);
                    if (sc > best_s) {
                        best_s = sc;
                        best_c = @intCast(c);
                    }
                }
                best_c_buf[(i * B + j) * K + r] = best_c;
                if (nd > 0) sum_m += best_s;
            }
            S[i * B + j] = sum_m * inv_nq;
        }
    }

    const scale_ce: f32 = 0.5 / @as(f32, @floatFromInt(B));
    var loss_tot: f64 = 0;
    // Row-wise CE (Q_i -> D_i)
    for (0..B) |i| {
        const row = S[i * B ..][0..B];
        var mx: f32 = -std.math.inf(f32);
        for (row) |v| mx = @max(mx, v);
        var sum_e: f64 = 0;
        for (row) |v| sum_e += @exp(@as(f64, v - mx));
        const lse: f64 = @as(f64, mx) + @log(sum_e);
        loss_tot += 0.5 * (lse - @as(f64, row[i]));
        const inv_se: f64 = 1.0 / sum_e;
        for (0..B) |j| {
            const p: f32 = @floatCast(@exp(@as(f64, row[j] - mx)) * inv_se);
            dS[i * B + j] += scale_ce * (p - (if (i == j) @as(f32, 1.0) else @as(f32, 0.0)));
        }
    }
    // Col-wise CE (D_j -> Q_j)
    for (0..B) |j| {
        var mx: f32 = -std.math.inf(f32);
        for (0..B) |i| mx = @max(mx, S[i * B + j]);
        var sum_e: f64 = 0;
        for (0..B) |i| sum_e += @exp(@as(f64, S[i * B + j] - mx));
        const lse: f64 = @as(f64, mx) + @log(sum_e);
        loss_tot += 0.5 * (lse - @as(f64, S[j * B + j]));
        const inv_se: f64 = 1.0 / sum_e;
        for (0..B) |i| {
            const p: f32 = @floatCast(@exp(@as(f64, S[i * B + j] - mx)) * inv_se);
            dS[i * B + j] += scale_ce * (p - (if (i == j) @as(f32, 1.0) else @as(f32, 0.0)));
        }
    }

    // 3. Backprop through MaxSim argmax to uD (side 0) and uQ (side 1)
    const duD = scratch.du[0][0 .. B * K * d_out];
    const duQ = scratch.du[1][0 .. B * K * d_out];
    @memset(duD, 0);
    @memset(duQ, 0);
    for (0..B) |i| {
        const nq: usize = @min(K, q_cnt[i]);
        if (nq == 0) continue;
        const inv_nq: f32 = inv_tau / @as(f32, @floatFromInt(nq));
        for (0..B) |j| {
            if (d_cnt[j] == 0) continue;
            const g = dS[i * B + j] * inv_nq;
            for (0..nq) |r| {
                const c: usize = best_c_buf[(i * B + j) * K + r];
                const uq = scratch.u[1][(i * K + r) * d_out ..][0..d_out];
                const ud = scratch.u[0][(j * K + c) * d_out ..][0..d_out];
                const duq = duQ[(i * K + r) * d_out ..][0..d_out];
                const dud = duD[(j * K + c) * d_out ..][0..d_out];
                for (0..d_out) |k| {
                    duq[k] += g * ud[k];
                    dud[k] += g * uq[k];
                }
            }
        }
    }

    // 4. Backprop through L2 norm -> W2, b2 -> GELU -> W1, b1 for all active chunk rows
    for (0..2) |side| {
        const cnts = sides_cnt[side];
        const xn = scratch.xn[side];
        const pre = scratch.pre[side];
        const h = scratch.h[side];
        const u = scratch.u[side];
        const inv_n = scratch.inv_norm[side];
        const du = scratch.du[side];
        const dy = scratch.dy;
        const dh = scratch.dh;
        for (0..B) |b| {
            const nc: usize = @min(K, cnts[b]);
            for (0..nc) |ci| {
                const row_i = b * K + ci;
                const u_b = u[row_i * d_out ..][0..d_out];
                const du_b = du[row_i * d_out ..][0..d_out];
                const inorm = inv_n[row_i];
                const dot_u = dotF32(u_b, du_b);
                for (0..d_out) |k| {
                    const dyk = (du_b[k] - u_b[k] * dot_u) * inorm;
                    dy[k] = dyk;
                    gb2[k] += dyk;
                }
                const h_b = h[row_i * d_hid ..][0..d_hid];
                const pre_b = pre[row_i * d_hid ..][0..d_hid];
                const dm_b = scratch.dmask[side][row_i * d_hid ..][0..d_hid];
                for (0..d_hid) |j| {
                    const hj = h_b[j];
                    const wrow = keyer.w2[j * d_out ..][0..d_out];
                    const gwrow = gw2[j * d_out ..][0..d_out];
                    if (hj != 0.0) axpyF32(gwrow, dy, hj);
                    const s = dotF32(wrow, dy);
                    const dpre = s * dm_b[j] * geluDeriv(pre_b[j]);
                    dh[j] = dpre;
                    gb1[j] += dpre;
                }
                const xn_b = xn[row_i * d_in ..][0..d_in];
                for (0..d_in) |i| {
                    const xi = xn_b[i];
                    if (xi != 0.0) axpyF32(gw1[i * d_hid ..][0..d_hid], dh, xi);
                }
            }
        }
    }

    return loss_tot / @as(f64, @floatFromInt(B));
}

/// N32 Pure-CPU chunk-level MaxSim symmetric InfoNCE trainer over top-`K` high-surprisal B-det chunk embeddings.
pub fn trainFromMultiVecEmbeddings(
    gpa: std.mem.Allocator,
    keyer: *Keyer,
    train_intros: []const f32, // [N_tr, K, d_in]
    train_intro_cnt: []const u8, // [N_tr]
    train_views: []const f32, // [N_tr, n_views, K, d_in]
    train_view_cnt: []const u8, // [N_tr, n_views]
    n_views: usize,
    K: usize,
    val_intros: []const f32,
    val_intro_cnt: []const u8,
    val_lit: []const f32,
    val_lit_cnt: []const u8,
    val_xpara: []const f32,
    val_xpara_cnt: []const u8,
    val_ctrl: []const f32,
    val_ctrl_cnt: []const u8,
    cfg: TrainConfig,
) !TrainResult {
    const d_in = keyer.d_in;
    const d_hid = keyer.d_hid;
    const d_out = keyer.d_out;
    const N_tr = train_intro_cnt.len;
    std.debug.assert(N_tr >= 2 and n_views >= 1 and K >= 1);

    // 1. Compute chunk-level standardization stats strictly across active training chunks
    const sum = try gpa.alloc(f64, d_in);
    defer gpa.free(sum);
    const sumsq = try gpa.alloc(f64, d_in);
    defer gpa.free(sumsq);
    @memset(sum, 0);
    @memset(sumsq, 0);
    var total_chunks: usize = 0;
    for (0..N_tr) |w| {
        const ni: usize = @min(K, train_intro_cnt[w]);
        for (0..ni) |ci| {
            const r = train_intros[(w * K + ci) * d_in ..][0..d_in];
            for (0..d_in) |j| {
                const v: f64 = r[j];
                sum[j] += v;
                sumsq[j] += v * v;
            }
            total_chunks += 1;
        }
        for (0..n_views) |vi| {
            const nv: usize = @min(K, train_view_cnt[w * n_views + vi]);
            for (0..nv) |ci| {
                const rv = train_views[((w * n_views + vi) * K + ci) * d_in ..][0..d_in];
                for (0..d_in) |j| {
                    const v: f64 = rv[j];
                    sum[j] += v;
                    sumsq[j] += v * v;
                }
                total_chunks += 1;
            }
        }
    }
    const inv_tot: f64 = 1.0 / @as(f64, @floatFromInt(@max(@as(usize, 1), total_chunks)));
    for (0..d_in) |j| {
        const mu = sum[j] * inv_tot;
        const vr = @max(0.0, sumsq[j] * inv_tot - mu * mu);
        keyer.mean[j] = @floatCast(mu);
        keyer.inv_std[j] = @floatCast(1.0 / @sqrt(vr + 1e-4));
    }

    const B = @min(cfg.batch_size, N_tr);
    var scratch = try BatchScratch.init(gpa, B * K, d_in, d_hid, d_out);
    defer scratch.deinit();
    const best_c_buf = try gpa.alloc(u8, B * B * K);
    defer gpa.free(best_c_buf);

    const gw1 = try gpa.alloc(f32, keyer.w1.len);
    defer gpa.free(gw1);
    const gb1 = try gpa.alloc(f32, keyer.b1.len);
    defer gpa.free(gb1);
    const gw2 = try gpa.alloc(f32, keyer.w2.len);
    defer gpa.free(gw2);
    const gb2 = try gpa.alloc(f32, keyer.b2.len);
    defer gpa.free(gb2);
    const mw1 = try gpa.alloc(f32, keyer.w1.len);
    defer gpa.free(mw1);
    const vw1 = try gpa.alloc(f32, keyer.w1.len);
    defer gpa.free(vw1);
    const mb1 = try gpa.alloc(f32, keyer.b1.len);
    defer gpa.free(mb1);
    const vb1 = try gpa.alloc(f32, keyer.b1.len);
    defer gpa.free(vb1);
    const mw2 = try gpa.alloc(f32, keyer.w2.len);
    defer gpa.free(mw2);
    const vw2 = try gpa.alloc(f32, keyer.w2.len);
    defer gpa.free(vw2);
    const mb2 = try gpa.alloc(f32, keyer.b2.len);
    defer gpa.free(mb2);
    const vb2 = try gpa.alloc(f32, keyer.b2.len);
    defer gpa.free(vb2);
    @memset(mw1, 0);
    @memset(vw1, 0);
    @memset(mb1, 0);
    @memset(vb1, 0);
    @memset(mw2, 0);
    @memset(vw2, 0);
    @memset(mb2, 0);
    @memset(vb2, 0);

    const batch_d = try gpa.alloc(f32, B * K * d_in);
    defer gpa.free(batch_d);
    const batch_dc = try gpa.alloc(u8, B);
    defer gpa.free(batch_dc);
    const batch_q = try gpa.alloc(f32, B * K * d_in);
    defer gpa.free(batch_q);
    const batch_qc = try gpa.alloc(u8, B);
    defer gpa.free(batch_qc);
    const perm = try gpa.alloc(usize, N_tr);
    defer gpa.free(perm);
    for (0..N_tr) |i| perm[i] = i;

    var best_keyer = try Keyer.init(gpa, d_in, d_hid, d_out, cfg.seed);
    defer best_keyer.deinit();
    best_keyer.copyWeightsFrom(keyer);
    @memcpy(best_keyer.mean, keyer.mean);
    @memcpy(best_keyer.inv_std, keyer.inv_std);
    var best_score: f64 = -1.0;
    var best_step: usize = 0;

    var rng = Rng.init(cfg.seed ^ 0x4B45_594D_5601);
    var cursor: usize = N_tr;
    var last_loss: f64 = 0;
    const eval_every: usize = @max(@as(usize, 1), cfg.steps / 10);
    const warmup: usize = @max(@as(usize, 1), cfg.steps / 15);

    for (1..cfg.steps + 1) |step| {
        if (cursor + B > N_tr) {
            rng.shuffle(usize, perm);
            cursor = 0;
        }
        for (0..B) |b| {
            const w = perm[cursor + b];
            batch_dc[b] = train_intro_cnt[w];
            @memcpy(batch_d[b * K * d_in ..][0 .. K * d_in], train_intros[w * K * d_in ..][0 .. K * d_in]);
            const vi: usize = @intCast(rng.below(n_views));
            batch_qc[b] = train_view_cnt[w * n_views + vi];
            @memcpy(batch_q[b * K * d_in ..][0 .. K * d_in], train_views[(w * n_views + vi) * K * d_in ..][0 .. K * d_in]);
        }
        cursor += B;

        @memset(gw1, 0);
        @memset(gb1, 0);
        @memset(gw2, 0);
        @memset(gb2, 0);
        last_loss = infoNceMaxSimBatchGrad(
            keyer, batch_d, batch_dc, batch_q, batch_qc, B, K, cfg.tau, cfg.dropout, cfg.in_dropout, &rng,
            gw1, gb1, gw2, gb2, &scratch, best_c_buf,
        );

        const lr: f32 = if (step <= warmup)
            cfg.lr * (@as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(warmup)))
        else blk: {
            const prog = @as(f64, @floatFromInt(step - warmup)) / @as(f64, @floatFromInt(@max(@as(usize, 1), cfg.steps - warmup)));
            break :blk @floatCast(@as(f64, cfg.lr) * (0.05 + 0.95 * 0.5 * (1.0 + @cos(std.math.pi * prog))));
        };

        adamwStep(keyer.w1, gw1, mw1, vw1, lr, cfg.wd, step);
        adamwStep(keyer.b1, gb1, mb1, vb1, lr, 0.0, step);
        adamwStep(keyer.w2, gw2, mw2, vw2, lr, cfg.wd, step);
        adamwStep(keyer.b2, gb2, mb2, vb2, lr, 0.0, step);

        if (val_intro_cnt.len > 0 and (step % eval_every == 0 or step == cfg.steps)) {
            const vx = try evalSplitMultiVec(gpa, keyer, val_intros, val_intro_cnt, val_xpara, val_xpara_cnt, val_ctrl, val_ctrl_cnt, K, 0.50);
            const vl = try evalSplitMultiVec(gpa, keyer, val_intros, val_intro_cnt, val_lit, val_lit_cnt, val_ctrl, val_ctrl_cnt, K, 0.50);
            const score = 0.75 * vx.recall1 + 0.25 * vl.recall1;
            if (score > best_score) {
                best_score = score;
                best_step = step;
                best_keyer.copyWeightsFrom(keyer);
            }
        }
    }

    if (val_intro_cnt.len > 0 and best_score >= 0.0) {
        keyer.copyWeightsFrom(&best_keyer);
    }

    const cal_t = if (val_intro_cnt.len > 0 and val_ctrl_cnt.len > 0)
        try calibrateThresholdMultiVec(gpa, keyer, val_intros, val_intro_cnt, val_ctrl, val_ctrl_cnt, K, cfg.target_fp)
    else
        0.50;
    keyer.cal_thresh = cal_t;
    keyer.cal_sem_lex = cal_t;
    keyer.mv_k = @intCast(K);

    const val_x = if (val_intro_cnt.len > 0) try evalSplitMultiVec(gpa, keyer, val_intros, val_intro_cnt, val_xpara, val_xpara_cnt, val_ctrl, val_ctrl_cnt, K, cal_t) else EvalMetrics{
        .recall1 = 0, .hit_rate = 0, .precision = 0, .exact_at_thresh = 0, .ctrl_fp = 0, .mean_pos_sim = 0, .mean_neg_max = 0,
    };
    const val_l = if (val_intro_cnt.len > 0) try evalSplitMultiVec(gpa, keyer, val_intros, val_intro_cnt, val_lit, val_lit_cnt, val_ctrl, val_ctrl_cnt, K, cal_t) else EvalMetrics{
        .recall1 = 0, .hit_rate = 0, .precision = 0, .exact_at_thresh = 0, .ctrl_fp = 0, .mean_pos_sim = 0, .mean_neg_max = 0,
    };

    return .{
        .final_loss = last_loss,
        .best_step = best_step,
        .val_xpara = val_x,
        .val_lit = val_l,
        .cal_thresh = cal_t,
    };
}

pub const CliOptions = struct {
    meta_run: []const u8,
    params_file: ?[]const u8 = null,
    data_dirs: []const u8, // comma-separated list of WorldStream package dirs
    schedule: []const u8 = "blocked",
    out_dir: []const u8, // output dir, e.g. runs/n21-keyer -> writes keyer.bin & summary.json
    d_hid: usize = 256,
    d_out: usize = 128,
    embed_mode: EmbedMode = .lo_hi,
    keyer_chunks: usize = 0, // N32: 0=doc-mean mode, >0=chunk-level MaxSim mode (e.g. 6 or 8)
    qa_views: bool = true, // N35: auto-slice QA later docs strictly pre-answer (`Answer: `) + title-stripped question view
    strip_templates: bool = false, // N38: strip literal Title:/Question:/Answer: template markers before embedding
    epi_bytes: usize = 256,
    steps: usize = 1500,
    batch_size: usize = 128,
    lr: f32 = 1e-3,
    wd: f32 = 1e-2,
    tau: f32 = 0.07,
    dropout: f32 = 0.15,
    in_dropout: f32 = 0.0,
    target_fp: f32 = 0.03,
    seed: u64 = 1,
    tf32: bool = true,
    fp16: bool = false,
};

fn readFileFmt(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) ![]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
}

/// N35b extract a canonical article-level grouping hash from an intro document body so
/// multi-paragraph worlds from the same article (`"Title: Normans"` and `"Title: Normans (Part 4)"`)
/// are assigned together during the train/val/ctrl split, preventing sibling paragraphs from leaking
/// into `val_ctrl` and inflating `cal_thresh`. Non-titled prose docs return `fallback_id`.
pub fn extractBaseTitleHash(intro_body: []const u8, fallback_id: u64) u64 {
    const prefix = "Title: ";
    if (!std.mem.startsWith(u8, intro_body, prefix)) return fallback_id;
    const rest = intro_body[prefix.len..];
    const nl = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
    var title = std.mem.trim(u8, rest[0..nl], " \t\r");
    if (std.mem.indexOf(u8, title, " (Part ")) |p_idx| {
        title = std.mem.trimEnd(u8, title[0..p_idx], " \t");
    }
    if (title.len == 0) return fallback_id;
    var h: u64 = 14695981039346656037;
    for (title) |ch| {
        const lc: u8 = if (ch >= 'A' and ch <= 'Z') ch + 32 else ch;
        h ^= lc;
        h *%= 1099511628211;
    }
    return h;
}

/// N35 QA-aware causal view extractor for `keyer-train`:
///   - For ordinary prose docs (no `"\nAnswer: "`), returns `body[0..@min(body.len, max_len)]` unchanged.
///   - For QA docs containing `"\nAnswer: "`, slices strictly up to `"\nAnswer: "` (<= 192 B), matching
///     `recall.zig` Task B's causal pre-answer boundary with zero answer leakage; when `strip_title` is
///     true and `"Question: "` is present, strips the `"Title: ..."` line so the keyer also learns pure
///     question-to-passage semantic matching without relying on title overlap.
pub fn extractViewSlice(body: []const u8, max_len: usize, qa_views: bool, strip_title: bool) []const u8 {
    if (!qa_views) return body[0..@min(body.len, max_len)];
    const ans_marker = "\nAnswer: ";
    const ans_idx = std.mem.indexOf(u8, body, ans_marker) orelse return body[0..@min(body.len, max_len)];
    const pre_end = @min(body.len, @min(@as(usize, 192), ans_idx + ans_marker.len));
    if (strip_title) {
        if (std.mem.indexOf(u8, body[0..pre_end], "Question: ")) |q_idx| {
            if (pre_end - q_idx >= 16) return body[q_idx..pre_end];
        }
    }
    return body[0..pre_end];
}

/// N38 template-marker stripper: removes structural QA/passage wrapper syntax (`Title: `, ` (Part N)`,
/// `Question: `, and `Answer: ...` strictly pre-answer) before frozen B-det embedding extraction so
/// mixed prose+QA keyers align on semantic content instead of separating QA templates from prose.
/// Plain prose without these markers passes through unchanged.
pub fn stripTemplateMarkers(src: []const u8, dst: []u8) []const u8 {
    if (src.len == 0 or dst.len == 0) return src[0..0];
    var out_n: usize = 0;
    var i: usize = 0;
    var at_line_start = true;
    while (i < src.len and out_n < dst.len) {
        if (at_line_start) {
            if (std.mem.startsWith(u8, src[i..], "Answer:")) break;
            if (std.mem.startsWith(u8, src[i..], "Title: ")) {
                i += "Title: ".len;
                const nl = std.mem.indexOfScalarPos(u8, src, i, '\n') orelse src.len;
                var line = src[i..nl];
                if (std.mem.indexOf(u8, line, " (Part ")) |p_idx| {
                    line = std.mem.trimEnd(u8, line[0..p_idx], " \t");
                }
                const cp = @min(line.len, dst.len - out_n);
                @memcpy(dst[out_n .. out_n + cp], line[0..cp]);
                out_n += cp;
                i = nl;
                if (i < src.len and src[i] == '\n') {
                    if (out_n > 0 and out_n < dst.len) {
                        dst[out_n] = '\n';
                        out_n += 1;
                    }
                    i += 1;
                }
                at_line_start = true;
                continue;
            }
            if (std.mem.startsWith(u8, src[i..], "Question: ")) {
                i += "Question: ".len;
                at_line_start = false;
                continue;
            }
        }
        if (std.mem.startsWith(u8, src[i..], "\nAnswer:")) break;
        const c = src[i];
        dst[out_n] = c;
        out_n += 1;
        i += 1;
        at_line_start = (c == '\n');
    }
    while (out_n > 0 and (dst[out_n - 1] == '\n' or dst[out_n - 1] == '\r' or dst[out_n - 1] == ' ' or dst[out_n - 1] == '\t')) {
        out_n -= 1;
    }
    if (out_n < 8) {
        const fb = @min(src.len, dst.len);
        @memcpy(dst[0..fb], src[0..fb]);
        return dst[0..fb];
    }
    return dst[0..out_n];
}

/// Helper for both `keyer-train` and `recall`: returns template-stripped slice into `buf` when
/// `strip == true`, or zero-copy `raw` when `strip == false`.
pub fn prepareEmbedText(raw: []const u8, strip: bool, buf: []u8) []const u8 {
    if (!strip) return raw;
    return stripTemplateMarkers(raw, buf);
}

fn tryReadFileFmt(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) !?[]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return e,
    };
}

/// CLI entrypoint (`ahlm-bench keyer-train`): extracts frozen B-det chunk embeddings from one or
/// more WorldStream datasets, trains the contrastive MLP keyer, auto-calibrates on held-out
/// controls, and writes `<out_dir>/keyer.bin` + `<out_dir>/summary.json`.
pub fn runCli(gpa: std.mem.Allocator, io: Io, o: CliOptions) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Load meta run summary & construct frozen B-det model (matches recall.zig MetaSum layout)
    const sum_txt = try readFileFmt(arena, io, "runs/{s}/summary.json", .{o.meta_run});
    const MetaSummary = struct {
        model: struct {
            arch: []const u8 = "flat",
            d_model: u32,
            n_layers: u32 = 4,
            n_heads: u32,
            d_ff: u32,
            seq_len: u32,
            enc_layers: u32 = 1,
            enc2_layers: u32 = 0,
            main_layers: u32 = 2,
            dec2_layers: u32 = 0,
            dec_layers: u32 = 1,
            enc_window: u32 = 31,
            mid_window: u32 = 31,
            dec2_window: u32 = 0,
            dec_window: u32 = 31,
            n_max: u32 = 16,
            n_max2: u32 = 16,
            target_ratio: f32 = 4,
            target_ratio2: f32 = 4,
            ratio_weight: f32 = 0.03,
            ratio_weight2: f32 = 0.03,
            pool_main: bool = false,
            pool_gate: bool = false,
            l1_cls: bool = false,
            l2_route_k: u32 = 0,
            l2_route_l1: bool = false,
            aux: ?auxmod.SummaryAux = null,
            mem: ?fastmem.SummaryMem = null,
            moe: ?slowmoe.SummaryMoe = null,
        },
    };
    const ms = (try std.json.parseFromSliceLeaky(MetaSummary, arena, sum_txt, .{ .ignore_unknown_fields = true })).model;
    if (!std.mem.eql(u8, ms.arch, "bdet")) {
        std.log.err("keyer-train requires a B-det meta run (got arch '{s}')", .{ms.arch});
        return error.InvalidConfig;
    }

    const c: bdet_cfg.BdetConfig = .{
        .d_model = ms.d_model,
        .n_heads = ms.n_heads,
        .d_ff = ms.d_ff,
        .seq_len = ms.seq_len,
        .enc_layers = ms.enc_layers,
        .enc2_layers = ms.enc2_layers,
        .main_layers = ms.main_layers,
        .dec2_layers = ms.dec2_layers,
        .dec_layers = ms.dec_layers,
        .enc_window = ms.enc_window,
        .mid_window = ms.mid_window,
        .dec2_window = ms.dec2_window,
        .dec_window = ms.dec_window,
        .n_max = ms.n_max,
        .n_max2 = ms.n_max2,
        .target_ratio = ms.target_ratio,
        .target_ratio2 = ms.target_ratio2,
        .ratio_weight = ms.ratio_weight,
        .ratio_weight2 = ms.ratio_weight2,
        .pool_main = ms.pool_main,
        .pool_gate = ms.pool_gate,
        .l1_cls = ms.l1_cls,
        .l2_route_k = ms.l2_route_k,
        .l2_route_l1 = ms.l2_route_l1,
        .aux = try auxmod.SummaryAux.config(ms.aux),
        .mem = fastmem.SummaryMem.toConfig(ms.mem),
        .moe = slowmoe.SummaryMoe.toConfig(ms.moe),
    };

    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (!o.tf32) try dev.setTf32(false) else if (o.fp16) try dev.setFp16Tc(true);
    var model = try bdet.Model.init(gpa, &dev, c, 2);
    defer model.deinit();

    const p0_raw: []u8 = blk: {
        if (o.params_file) |pf| break :blk try readFileFmt(gpa, io, "runs/{s}/{s}", .{ o.meta_run, pf });
        if (try tryReadFileFmt(gpa, io, "runs/{s}/best_params.bin", .{o.meta_run})) |raw| break :blk raw;
        break :blk try readFileFmt(gpa, io, "runs/{s}/params.bin", .{o.meta_run});
    };
    defer gpa.free(p0_raw);
    if (p0_raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    @memcpy(std.mem.sliceAsBytes(p0), p0_raw);
    try model.setParams(p0);

    const emode: u8 = @intFromEnum(o.embed_mode);
    const has_hi = (model.main_hi != null and c.mem.enabled());
    const d_in: usize = if (o.embed_mode == .lo_hi and has_hi) 2 * @as(usize, c.d_model) else @as(usize, c.d_model);
    const n_views: usize = 5; // [0]=lit48, [1]=doc1_96B, [2]=doc2_96B, [3]=doc3_96B, [4]=doc1_248B
    const mv_k: usize = @min(o.keyer_chunks, 16);
    const stride_k: usize = if (mv_k > 0) mv_k else 1;
    var all_intros: std.ArrayList(f32) = .empty;
    defer all_intros.deinit(gpa);
    var all_intro_cnt: std.ArrayList(u8) = .empty;
    defer all_intro_cnt.deinit(gpa);
    var all_views: std.ArrayList(f32) = .empty;
    defer all_views.deinit(gpa);
    var all_view_cnt: std.ArrayList(u8) = .empty;
    defer all_view_cnt.deinit(gpa);
    var all_groups: std.ArrayList(u64) = .empty;
    defer all_groups.deinit(gpa);
    var n_worlds_tot: usize = 0;
    var n_qa_worlds: usize = 0;

    const emb_tmp = try gpa.alloc(f32, stride_k * d_in);
    defer gpa.free(emb_tmp);
    const intro_len = @max(ws.tag_len + 16, o.epi_bytes);

    var dir_it = std.mem.splitScalar(u8, o.data_dirs, ',');
    while (dir_it.next()) |dir_raw| {
        const dir = std.mem.trim(u8, dir_raw, " \t\r\n");
        if (dir.len == 0) continue;
        const dsum_txt = try readFileFmt(arena, io, "{s}/summary.json", .{dir});
        const DSum = struct { ws_doc_len: u32 = 2048 };
        const dsum = try std.json.parseFromSliceLeaky(DSum, arena, dsum_txt, .{ .ignore_unknown_fields = true });
        const N: usize = dsum.ws_doc_len;
        const stream = try readFileFmt(gpa, io, "{s}/stream_{s}.bytes", .{ dir, o.schedule });
        defer gpa.free(stream);
        const docs_txt = try readFileFmt(arena, io, "{s}/stream_{s}.docs.csv", .{ dir, o.schedule });

        // Group document indices by recurring world id
        const WorldDocs = struct { intro: ?usize = null, laters: [8]usize = @splat(0), n_later: usize = 0 };
        var wmap = std.AutoHashMap(u64, WorldDocs).init(arena);
        var worder: std.ArrayList(u64) = .empty;
        var lines = std.mem.splitScalar(u8, docs_txt, '\n');
        _ = lines.next(); // header
        var doc_i: usize = 0;
        while (lines.next()) |line_raw| {
            const line = std.mem.trimEnd(u8, line_raw, "\r");
            if (line.len == 0) continue;
            var it = std.mem.splitScalar(u8, line, ',');
            _ = it.next(); // doc
            const wid_s = it.next() orelse continue;
            const kind_s = it.next() orelse continue;
            const k_s = it.next() orelse continue;
            const wid = try std.fmt.parseInt(u64, wid_s, 10);
            const k = try std.fmt.parseInt(usize, k_s, 10);
            if (std.mem.eql(u8, kind_s, "recurring")) {
                const gop = try wmap.getOrPut(wid);
                if (!gop.found_existing) {
                    gop.value_ptr.* = .{};
                    try worder.append(arena, wid);
                }
                if (k == 0) {
                    gop.value_ptr.intro = doc_i;
                } else if (gop.value_ptr.n_later < 8) {
                    gop.value_ptr.laters[gop.value_ptr.n_later] = doc_i;
                    gop.value_ptr.n_later += 1;
                }
            }
            doc_i += 1;
        }

        for (worder.items) |wid| {
            const wd = wmap.get(wid).?;
            if (wd.intro == null or wd.n_later == 0) continue;
            const intro_i = wd.intro.?;
            const d0 = stream[intro_i * N ..][0..N];
            const b0_end = @min(N, intro_len);
            const fallback_grp = wid ^ (@as(u64, n_worlds_tot) *% 0x9E37_79B9_7F4A_7C15);
            try all_groups.append(gpa, extractBaseTitleHash(d0[ws.tag_len..b0_end], fallback_grp));
            const first_later_body = stream[wd.laters[0] * N + ws.tag_len .. wd.laters[0] * N + @min(N, intro_len)];
            if (o.qa_views and std.mem.indexOf(u8, first_later_body, "\nAnswer: ") != null) n_qa_worlds += 1;
            var sbuf: [512]u8 = undefined;
            if (mv_k > 0) {
                @memset(emb_tmp, 0);
                const intro_txt = prepareEmbedText(d0[ws.tag_len..b0_end], o.strip_templates, &sbuf);
                const n_i = try model.extractTopChunkEmbeds(intro_txt, emode, mv_k, emb_tmp);
                try all_intros.appendSlice(gpa, emb_tmp);
                try all_intro_cnt.append(gpa, @intCast(n_i));

                // View 0: literal 48B cue
                @memset(emb_tmp, 0);
                const lit_txt = prepareEmbedText(d0[ws.tag_len..@min(N, 48)], o.strip_templates, &sbuf);
                const n_v0 = try model.extractTopChunkEmbeds(lit_txt, emode, mv_k, emb_tmp);
                try all_views.appendSlice(gpa, emb_tmp);
                try all_view_cnt.append(gpa, @intCast(n_v0));
                // Views 1..3: cross-paragraph 96B probes (or causal pre-answer QA slices; View 3 title-stripped on QA docs)
                for (0..3) |li| {
                    const di = wd.laters[li % wd.n_later];
                    const db = stream[di * N ..][0..N];
                    const vslice = extractViewSlice(db[ws.tag_len..@min(N, intro_len)], 96 - ws.tag_len, o.qa_views, li == 2);
                    const vtxt = prepareEmbedText(vslice, o.strip_templates, &sbuf);
                    @memset(emb_tmp, 0);
                    const n_vl = try model.extractTopChunkEmbeds(vtxt, emode, mv_k, emb_tmp);
                    try all_views.appendSlice(gpa, emb_tmp);
                    try all_view_cnt.append(gpa, @intCast(n_vl));
                }
                // View 4: longer cross-paragraph 248B probe (or causal pre-answer QA slice)
                {
                    const di = wd.laters[(wd.n_later - 1) % wd.n_later];
                    const db = stream[di * N ..][0..N];
                    const vslice = extractViewSlice(db[ws.tag_len..@min(N, intro_len)], intro_len - ws.tag_len, o.qa_views, false);
                    const vtxt = prepareEmbedText(vslice, o.strip_templates, &sbuf);
                    @memset(emb_tmp, 0);
                    const n_v4 = try model.extractTopChunkEmbeds(vtxt, emode, mv_k, emb_tmp);
                    try all_views.appendSlice(gpa, emb_tmp);
                    try all_view_cnt.append(gpa, @intCast(n_v4));
                }
            } else {
                const intro_txt = prepareEmbedText(d0[ws.tag_len..b0_end], o.strip_templates, &sbuf);
                try model.extractEmbedMode(intro_txt, emode, emb_tmp);
                try all_intros.appendSlice(gpa, emb_tmp);

                // View 0: literal 48B cue (bytes 8..48)
                const lit_txt = prepareEmbedText(d0[ws.tag_len..@min(N, 48)], o.strip_templates, &sbuf);
                try model.extractEmbedMode(lit_txt, emode, emb_tmp);
                try all_views.appendSlice(gpa, emb_tmp);
                // Views 1..3: cross-paragraph 96B probes (or causal pre-answer QA slices; View 3 title-stripped on QA docs)
                for (0..3) |li| {
                    const di = wd.laters[li % wd.n_later];
                    const db = stream[di * N ..][0..N];
                    const vslice = extractViewSlice(db[ws.tag_len..@min(N, intro_len)], 96 - ws.tag_len, o.qa_views, li == 2);
                    const vtxt = prepareEmbedText(vslice, o.strip_templates, &sbuf);
                    try model.extractEmbedMode(vtxt, emode, emb_tmp);
                    try all_views.appendSlice(gpa, emb_tmp);
                }
                // View 4: longer cross-paragraph 248B probe (or causal pre-answer QA slice)
                {
                    const di = wd.laters[(wd.n_later - 1) % wd.n_later];
                    const db = stream[di * N ..][0..N];
                    const vslice = extractViewSlice(db[ws.tag_len..@min(N, intro_len)], intro_len - ws.tag_len, o.qa_views, false);
                    const vtxt = prepareEmbedText(vslice, o.strip_templates, &sbuf);
                    try model.extractEmbedMode(vtxt, emode, emb_tmp);
                    try all_views.appendSlice(gpa, emb_tmp);
                }
            }
            n_worlds_tot += 1;
        }
    }

    if (n_worlds_tot < 16) {
        std.log.err("keyer-train found only {d} worlds (need >= 16)", .{n_worlds_tot});
        return error.BadDataFile;
    }

    // N35b deterministic article/group-disjoint split: 80% train, 13% val-recurring, 7% val-unseen-controls
    // Grouping by canonical base title ensures sibling paragraphs from the same Wikipedia article stay
    // in the same split (hard negatives inside train, zero sibling leakage into val_ctrl calibration!).
    var gmap = std.AutoHashMap(u64, usize).init(arena);
    var groups: std.ArrayList(std.ArrayList(usize)) = .empty;
    for (0..n_worlds_tot) |wi| {
        const gh = all_groups.items[wi];
        const gop = try gmap.getOrPut(gh);
        if (!gop.found_existing) {
            gop.value_ptr.* = groups.items.len;
            try groups.append(arena, .empty);
        }
        try groups.items[gop.value_ptr.*].append(arena, wi);
    }
    const n_groups_tot = groups.items.len;
    const g_order = try gpa.alloc(usize, n_groups_tot);
    defer gpa.free(g_order);
    for (0..n_groups_tot) |i| g_order[i] = i;
    var shuf_rng = Rng.init(o.seed ^ 0x5350_4C49_5401);
    shuf_rng.shuffle(usize, g_order);

    const target_val_ctrl: usize = @max(@as(usize, 4), (n_worlds_tot * 7) / 100);
    const target_val_rec: usize = @max(@as(usize, 8), (n_worlds_tot * 13) / 100);
    var ctrl_ids: std.ArrayList(usize) = .empty;
    var rec_ids: std.ArrayList(usize) = .empty;
    var tr_ids: std.ArrayList(usize) = .empty;
    for (g_order) |gi| {
        const members = groups.items[gi].items;
        if (ctrl_ids.items.len < target_val_ctrl and (tr_ids.items.len + rec_ids.items.len + members.len < n_worlds_tot)) {
            try ctrl_ids.appendSlice(arena, members);
        } else if (rec_ids.items.len < target_val_rec and (ctrl_ids.items.len + rec_ids.items.len + members.len < n_worlds_tot)) {
            try rec_ids.appendSlice(arena, members);
        } else {
            try tr_ids.appendSlice(arena, members);
        }
    }
    const n_tr: usize = tr_ids.items.len;
    const n_val_rec: usize = rec_ids.items.len;
    const n_val_ctrl: usize = ctrl_ids.items.len;
    const order = try gpa.alloc(usize, n_worlds_tot);
    defer gpa.free(order);
    @memcpy(order[0..n_tr], tr_ids.items);
    @memcpy(order[n_tr .. n_tr + n_val_rec], rec_ids.items);
    @memcpy(order[n_tr + n_val_rec ..][0..n_val_ctrl], ctrl_ids.items);
    shuf_rng.shuffle(usize, order[0..n_tr]);

    const w_elems = stride_k * d_in;
    const tr_intros = try gpa.alloc(f32, n_tr * w_elems);
    defer gpa.free(tr_intros);
    const tr_views = try gpa.alloc(f32, n_tr * n_views * w_elems);
    defer gpa.free(tr_views);
    const tr_ic: []u8 = if (mv_k > 0) try gpa.alloc(u8, n_tr) else &.{};
    defer if (mv_k > 0) gpa.free(tr_ic);
    const tr_vc: []u8 = if (mv_k > 0) try gpa.alloc(u8, n_tr * n_views) else &.{};
    defer if (mv_k > 0) gpa.free(tr_vc);
    for (0..n_tr) |i| {
        const w = order[i];
        @memcpy(tr_intros[i * w_elems ..][0..w_elems], all_intros.items[w * w_elems ..][0..w_elems]);
        @memcpy(tr_views[i * n_views * w_elems ..][0 .. n_views * w_elems], all_views.items[w * n_views * w_elems ..][0 .. n_views * w_elems]);
        if (mv_k > 0) {
            tr_ic[i] = all_intro_cnt.items[w];
            @memcpy(tr_vc[i * n_views ..][0..n_views], all_view_cnt.items[w * n_views ..][0..n_views]);
        }
    }
    const vr_intros = try gpa.alloc(f32, n_val_rec * w_elems);
    defer gpa.free(vr_intros);
    const vr_lit = try gpa.alloc(f32, n_val_rec * w_elems);
    defer gpa.free(vr_lit);
    const vr_xpara = try gpa.alloc(f32, n_val_rec * w_elems);
    defer gpa.free(vr_xpara);
    const vr_ic: []u8 = if (mv_k > 0) try gpa.alloc(u8, n_val_rec) else &.{};
    defer if (mv_k > 0) gpa.free(vr_ic);
    const vr_lc: []u8 = if (mv_k > 0) try gpa.alloc(u8, n_val_rec) else &.{};
    defer if (mv_k > 0) gpa.free(vr_lc);
    const vr_xc: []u8 = if (mv_k > 0) try gpa.alloc(u8, n_val_rec) else &.{};
    defer if (mv_k > 0) gpa.free(vr_xc);
    for (0..n_val_rec) |i| {
        const w = order[n_tr + i];
        @memcpy(vr_intros[i * w_elems ..][0..w_elems], all_intros.items[w * w_elems ..][0..w_elems]);
        @memcpy(vr_lit[i * w_elems ..][0..w_elems], all_views.items[(w * n_views + 0) * w_elems ..][0..w_elems]);
        @memcpy(vr_xpara[i * w_elems ..][0..w_elems], all_views.items[(w * n_views + 1) * w_elems ..][0..w_elems]);
        if (mv_k > 0) {
            vr_ic[i] = all_intro_cnt.items[w];
            vr_lc[i] = all_view_cnt.items[w * n_views + 0];
            vr_xc[i] = all_view_cnt.items[w * n_views + 1];
        }
    }
    const vc_xpara = try gpa.alloc(f32, n_val_ctrl * w_elems);
    defer gpa.free(vc_xpara);
    const vc_xc: []u8 = if (mv_k > 0) try gpa.alloc(u8, n_val_ctrl) else &.{};
    defer if (mv_k > 0) gpa.free(vc_xc);
    for (0..n_val_ctrl) |i| {
        const w = order[n_tr + n_val_rec + i];
        @memcpy(vc_xpara[i * w_elems ..][0..w_elems], all_views.items[(w * n_views + 1) * w_elems ..][0..w_elems]);
        if (mv_k > 0) vc_xc[i] = all_view_cnt.items[w * n_views + 1];
    }

    var keyer = try Keyer.init(gpa, d_in, o.d_hid, o.d_out, o.seed);
    defer keyer.deinit();
    keyer.embed_mode = emode;
    keyer.mv_k = @intCast(mv_k);
    keyer.strip_templates = o.strip_templates;
    const tcfg: TrainConfig = .{
        .steps = o.steps,
        .batch_size = o.batch_size,
        .lr = o.lr,
        .wd = o.wd,
        .tau = o.tau,
        .dropout = o.dropout,
        .in_dropout = o.in_dropout,
        .target_fp = o.target_fp,
        .seed = o.seed,
    };
    const res = if (mv_k > 0)
        try trainFromMultiVecEmbeddings(gpa, &keyer, tr_intros, tr_ic, tr_views, tr_vc, n_views, mv_k, vr_intros, vr_ic, vr_lit, vr_lc, vr_xpara, vr_xc, vc_xpara, vc_xc, tcfg)
    else
        try trainFromEmbeddings(gpa, &keyer, tr_intros, tr_views, n_views, vr_intros, vr_lit, vr_xpara, vc_xpara, tcfg);

    try Io.Dir.cwd().createDirPath(io, o.out_dir);
    var pbuf: [512]u8 = undefined;
    const bin_path = try std.fmt.bufPrint(&pbuf, "{s}/keyer.bin", .{o.out_dir});
    try keyer.save(io, bin_path);

    const sum_path = try std.fmt.bufPrint(&pbuf, "{s}/summary.json", .{o.out_dir});
    {
        var sf = try Io.Dir.cwd().createFile(io, sum_path, .{});
        defer sf.close(io);
        var sbuf: [8192]u8 = undefined;
        var sfw = sf.writer(io, &sbuf);
        var j: Json = .{ .w = &sfw.interface };
        try j.beginObject();
        try j.fieldStr("command", "keyer-train");
        try j.fieldStr("meta_run", o.meta_run);
        try j.fieldStr("data", o.data_dirs);
        try j.fieldInt("d_in", d_in);
        try j.fieldInt("d_hid", o.d_hid);
        try j.fieldInt("d_out", o.d_out);
        try j.fieldStr("embed_mode", @tagName(o.embed_mode));
        try j.fieldInt("keyer_chunks", mv_k);
        try j.fieldBool("qa_views", o.qa_views);
        try j.fieldBool("strip_templates", o.strip_templates);
        try j.fieldInt("qa_worlds", n_qa_worlds);
        try j.fieldFloat("dropout", o.dropout);
        try j.fieldInt("params", keyer.paramCount());
        try j.fieldInt("worlds_total", n_worlds_tot);
        try j.fieldInt("groups_total", n_groups_tot);
        try j.fieldInt("worlds_train", n_tr);
        try j.fieldInt("worlds_val_rec", n_val_rec);
        try j.fieldInt("worlds_val_ctrl", n_val_ctrl);
        try j.fieldInt("steps", o.steps);
        try j.fieldInt("best_step", res.best_step);
        try j.fieldFloat("final_loss", res.final_loss);
        try j.fieldFloat("cal_thresh", res.cal_thresh);
        try j.fieldFloat("val_lit_r1", res.val_lit.recall1);
        try j.fieldFloat("val_lit_exact", res.val_lit.exact_at_thresh);
        try j.fieldFloat("val_lit_prec", res.val_lit.precision);
        try j.fieldFloat("val_lit_fp", res.val_lit.ctrl_fp);
        try j.fieldFloat("val_xpara_r1", res.val_xpara.recall1);
        try j.fieldFloat("val_xpara_exact", res.val_xpara.exact_at_thresh);
        try j.fieldFloat("val_xpara_prec", res.val_xpara.precision);
        try j.fieldFloat("val_xpara_fp", res.val_xpara.ctrl_fp);
        try j.endObject();
        try sfw.interface.writeByte('\n');
        try sfw.interface.flush();
    }

    var out_buf: [4096]u8 = undefined;
    var stdout_w = Io.File.stdout().writer(io, &out_buf);
    const out = &stdout_w.interface;
    try out.print(
        "keyer-train: {d} worlds (tr={d}, val={d}, ctrl={d}, qa={d}), {d}->{d}->{d} ({d} params), loss={d:.4}, best_step={d}, cal_thresh={d:.3}\n" ++
            "  val_lit48 : R@1={d:.1}% exact@th={d:.1}% prec={d:.1}% ctrl_fp={d:.1}%\n" ++
            "  val_xpara : R@1={d:.1}% exact@th={d:.1}% prec={d:.1}% ctrl_fp={d:.1}% (pos={d:.3} vs neg_max={d:.3})\n" ++
            "  saved: {s}/keyer.bin\n",
        .{
            n_worlds_tot,                  n_tr,                                 n_val_rec,                           n_val_ctrl,
            n_qa_worlds,                   d_in,                                 o.d_hid,                             o.d_out,
            keyer.paramCount(),            res.final_loss,                       res.best_step,                       res.cal_thresh,
            res.val_lit.recall1 * 100.0,   res.val_lit.exact_at_thresh * 100.0,  res.val_lit.precision * 100.0,       res.val_lit.ctrl_fp * 100.0,
            res.val_xpara.recall1 * 100.0, res.val_xpara.exact_at_thresh * 100.0, res.val_xpara.precision * 100.0,    res.val_xpara.ctrl_fp * 100.0,
            res.val_xpara.mean_pos_sim,    res.val_xpara.mean_neg_max,           o.out_dir,
        },
    );
    try out.flush();
}

test "keyer: InfoNCE finite-difference gradient check and synthetic cross-view retrieval + calibration" {
    const gpa = std.testing.allocator;
    // 1. Finite-difference gradient verification on tiny MLP (d_in=6, d_hid=5, d_out=4, B=3)
    var k = try Keyer.init(gpa, 6, 5, 4, 123);
    defer k.deinit();
    const B: usize = 3;
    var rng = Rng.init(456);
    var a_raw: [B * 6]f32 = undefined;
    var p_raw: [B * 6]f32 = undefined;
    for (&a_raw) |*v| v.* = @floatCast(randNormal(&rng));
    for (&p_raw) |*v| v.* = @floatCast(randNormal(&rng));
    var sc = try BatchScratch.init(gpa, B, 6, 5, 4);
    defer sc.deinit();
    var gw1: [30]f32 = @splat(0);
    var gb1: [5]f32 = @splat(0);
    var gw2: [20]f32 = @splat(0);
    var gb2: [4]f32 = @splat(0);
    _ = infoNceBatchGrad(&k, &a_raw, &p_raw, B, 0.2, 0.0, 0.0, null, &gw1, &gb1, &gw2, &gb2, &sc);

    const eps: f32 = 1e-3;
    var tmp_g1: [30]f32 = undefined;
    var tmp_b1: [5]f32 = undefined;
    var tmp_g2: [20]f32 = undefined;
    var tmp_b2: [4]f32 = undefined;
    inline for (.{ .{ k.w1, &gw1 }, .{ k.b1, &gb1 }, .{ k.w2, &gw2 }, .{ k.b2, &gb2 } }) |pair| {
        const param = pair[0];
        const grad = pair[1];
        for (0..param.len) |idx| {
            const orig = param[idx];
            param[idx] = orig + eps;
            const lp = infoNceBatchGrad(&k, &a_raw, &p_raw, B, 0.2, 0.0, 0.0, null, &tmp_g1, &tmp_b1, &tmp_g2, &tmp_b2, &sc);
            param[idx] = orig - eps;
            const lm = infoNceBatchGrad(&k, &a_raw, &p_raw, B, 0.2, 0.0, 0.0, null, &tmp_g1, &tmp_b1, &tmp_g2, &tmp_b2, &sc);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try std.testing.expectApproxEqAbs(fd, @as(f64, grad[idx]), 2e-3);
        }
    }

    // 2. End-to-end synthetic training: noisy anisotropic embeddings with a hidden semantic subspace
    // (large distracting nuisance dimensions + shared latent topic across views)
    const d_in: usize = 24;
    const d_sem: usize = 8;
    const N_tr: usize = 192;
    const N_val: usize = 24;
    const N_ctrl: usize = 24;
    const tr_i = try gpa.alloc(f32, N_tr * d_in);
    defer gpa.free(tr_i);
    const tr_v = try gpa.alloc(f32, N_tr * 2 * d_in);
    defer gpa.free(tr_v);
    const vi_arr = try gpa.alloc(f32, N_val * d_in);
    defer gpa.free(vi_arr);
    const vl_arr = try gpa.alloc(f32, N_val * d_in);
    defer gpa.free(vl_arr);
    const vx_arr = try gpa.alloc(f32, N_val * d_in);
    defer gpa.free(vx_arr);
    const vc_arr = try gpa.alloc(f32, N_ctrl * d_in);
    defer gpa.free(vc_arr);

    var srng = Rng.init(999);
    const makeVec = struct {
        fn fill(dst: []f32, topic: []const f32, noise_sd: f64, r: *Rng) void {
            for (0..dst.len) |j| {
                // Dimensions 0..8 carry subtle topic signal; 8..24 carry 5x larger distracting noise + +10 offset!
                dst[j] = if (j < d_sem)
                    @floatCast(topic[j] + noise_sd * randNormal(r))
                else
                    @floatCast(10.0 + 5.0 * randNormal(r));
            }
        }
    }.fill;

    var topic: [d_sem]f32 = undefined;
    for (0..N_tr) |w| {
        for (&topic) |*t| t.* = @floatCast(randNormal(&srng));
        makeVec(tr_i[w * d_in ..][0..d_in], &topic, 0.15, &srng);
        makeVec(tr_v[(w * 2 + 0) * d_in ..][0..d_in], &topic, 0.15, &srng);
        makeVec(tr_v[(w * 2 + 1) * d_in ..][0..d_in], &topic, 0.25, &srng);
    }
    for (0..N_val) |w| {
        for (&topic) |*t| t.* = @floatCast(randNormal(&srng));
        makeVec(vi_arr[w * d_in ..][0..d_in], &topic, 0.15, &srng);
        makeVec(vl_arr[w * d_in ..][0..d_in], &topic, 0.15, &srng);
        makeVec(vx_arr[w * d_in ..][0..d_in], &topic, 0.25, &srng);
    }
    for (0..N_ctrl) |w| {
        for (&topic) |*t| t.* = @floatCast(randNormal(&srng));
        makeVec(vc_arr[w * d_in ..][0..d_in], &topic, 0.25, &srng);
    }

    var kt = try Keyer.init(gpa, d_in, 32, 16, 7);
    defer kt.deinit();
    const res = try trainFromEmbeddings(gpa, &kt, tr_i, tr_v, 2, vi_arr, vl_arr, vx_arr, vc_arr, .{
        .steps = 400,
        .batch_size = 48,
        .lr = 5e-3,
        .wd = 2e-2,
        .tau = 0.1,
        .target_fp = 0.05,
        .seed = 7,
    });
    // Must cleanly isolate the subtle 8D semantic subspace from the 5x louder 16D nuisance noise!
    try std.testing.expect(res.val_xpara.recall1 >= 0.85);
    try std.testing.expect(res.val_xpara.ctrl_fp <= 0.15);
    try std.testing.expect(res.val_xpara.mean_pos_sim > res.val_xpara.mean_neg_max + 0.15);
}

test "keyer N32: chunk-level MaxSim InfoNCE finite-difference gradient check and buried-chunk recovery" {
    const gpa = std.testing.allocator;
    // 1. Finite-difference gradient check for infoNceMaxSimBatchGrad (B=3, K=3, d_in=6, d_hid=5, d_out=4)
    var k = try Keyer.init(gpa, 6, 5, 4, 321);
    defer k.deinit();
    const B: usize = 3;
    const K: usize = 3;
    var rng = Rng.init(654);
    var d_raw: [B * K * 6]f32 = undefined;
    var q_raw: [B * K * 6]f32 = undefined;
    for (&d_raw) |*v| v.* = @floatCast(randNormal(&rng));
    for (&q_raw) |*v| v.* = @floatCast(randNormal(&rng));
    const d_cnt = [B]u8{ 3, 2, 3 };
    const q_cnt = [B]u8{ 2, 3, 2 };
    var sc = try BatchScratch.init(gpa, B * K, 6, 5, 4);
    defer sc.deinit();
    var best_c: [B * B * K]u8 = undefined;
    var gw1: [30]f32 = @splat(0);
    var gb1: [5]f32 = @splat(0);
    var gw2: [20]f32 = @splat(0);
    var gb2: [4]f32 = @splat(0);
    _ = infoNceMaxSimBatchGrad(&k, &d_raw, &d_cnt, &q_raw, &q_cnt, B, K, 0.25, 0.0, 0.0, null, &gw1, &gb1, &gw2, &gb2, &sc, &best_c);

    const eps: f32 = 1e-3;
    var tmp_g1: [30]f32 = undefined;
    var tmp_b1: [5]f32 = undefined;
    var tmp_g2: [20]f32 = undefined;
    var tmp_b2: [4]f32 = undefined;
    inline for (.{ .{ k.w1, &gw1 }, .{ k.b1, &gb1 }, .{ k.w2, &gw2 }, .{ k.b2, &gb2 } }) |pair| {
        const param = pair[0];
        const grad = pair[1];
        for (0..param.len) |idx| {
            const orig = param[idx];
            param[idx] = orig + eps;
            const lp = infoNceMaxSimBatchGrad(&k, &d_raw, &d_cnt, &q_raw, &q_cnt, B, K, 0.25, 0.0, 0.0, null, &tmp_g1, &tmp_b1, &tmp_g2, &tmp_b2, &sc, &best_c);
            param[idx] = orig - eps;
            const lm = infoNceMaxSimBatchGrad(&k, &d_raw, &d_cnt, &q_raw, &q_cnt, B, K, 0.25, 0.0, 0.0, null, &tmp_g1, &tmp_b1, &tmp_g2, &tmp_b2, &sc, &best_c);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try std.testing.expectApproxEqAbs(fd, @as(f64, grad[idx]), 3e-3);
        }
    }

    // 2. Buried-chunk multi-vector recovery: each stored intro doc has nd=4 chunks where 2 are
    //    independent random distractor chunks and 2 carry distinct world-specific concepts (topic_a,
    //    topic_b) at random slots in a subtle 12D subspace (masked by 5x louder 12D nuisance noise
    //    + +8 offset). Queries have nq=2 chunks matching the two buried concepts + paraphrase noise.
    const d_in: usize = 24;
    const d_sem: usize = 12;
    const Km: usize = 4;
    const N_tr: usize = 192;
    const N_val: usize = 24;
    const N_ctrl: usize = 24;
    const tr_i = try gpa.alloc(f32, N_tr * Km * d_in);
    defer gpa.free(tr_i);
    const tr_ic = try gpa.alloc(u8, N_tr);
    defer gpa.free(tr_ic);
    const tr_v = try gpa.alloc(f32, N_tr * 2 * Km * d_in);
    defer gpa.free(tr_v);
    const tr_vc = try gpa.alloc(u8, N_tr * 2);
    defer gpa.free(tr_vc);
    const vi_arr = try gpa.alloc(f32, N_val * Km * d_in);
    defer gpa.free(vi_arr);
    const vi_c = try gpa.alloc(u8, N_val);
    defer gpa.free(vi_c);
    const vl_arr = try gpa.alloc(f32, N_val * Km * d_in);
    defer gpa.free(vl_arr);
    const vl_c = try gpa.alloc(u8, N_val);
    defer gpa.free(vl_c);
    const vx_arr = try gpa.alloc(f32, N_val * Km * d_in);
    defer gpa.free(vx_arr);
    const vx_c = try gpa.alloc(u8, N_val);
    defer gpa.free(vx_c);
    const vc_arr = try gpa.alloc(f32, N_ctrl * Km * d_in);
    defer gpa.free(vc_arr);
    const vc_c = try gpa.alloc(u8, N_ctrl);
    defer gpa.free(vc_c);
    @memset(tr_ic, Km);
    @memset(tr_vc, 2);
    @memset(vi_c, Km);
    @memset(vl_c, 2);
    @memset(vx_c, 2);
    @memset(vc_c, 2);

    var srng = Rng.init(3232);
    const fillDoc = struct {
        fn run(dst: []f32, ta: []const f32, tb: []const f32, noise_sd: f64, r: *Rng) void {
            const sa: usize = @intCast(r.below(Km));
            const sb: usize = (sa + 1 + @as(usize, @intCast(r.below(Km - 1)))) % Km;
            for (0..Km) |ci| {
                const row = dst[ci * d_in ..][0..d_in];
                for (0..d_in) |j| {
                    if (j < d_sem) {
                        row[j] = if (ci == sa)
                            @floatCast(ta[j] + noise_sd * randNormal(r))
                        else if (ci == sb)
                            @floatCast(tb[j] + noise_sd * randNormal(r))
                        else
                            @floatCast(randNormal(r));
                    } else {
                        row[j] = @floatCast(8.0 + 4.0 * randNormal(r));
                    }
                }
            }
        }
    }.run;
    const fillQuery = struct {
        fn run(dst: []f32, ta: []const f32, tb: []const f32, noise_sd: f64, r: *Rng) void {
            @memset(dst, 0);
            for (0..2) |ci| {
                const src = if (ci == 0) ta else tb;
                const row = dst[ci * d_in ..][0..d_in];
                for (0..d_in) |j| {
                    row[j] = if (j < d_sem)
                        @floatCast(src[j] + noise_sd * randNormal(r))
                    else
                        @floatCast(8.0 + 4.0 * randNormal(r));
                }
            }
        }
    }.run;

    var ta: [d_sem]f32 = undefined;
    var tb: [d_sem]f32 = undefined;
    for (0..N_tr) |w| {
        for (&ta) |*t| t.* = @floatCast(randNormal(&srng));
        for (&tb) |*t| t.* = @floatCast(randNormal(&srng));
        fillDoc(tr_i[w * Km * d_in ..][0 .. Km * d_in], &ta, &tb, 0.15, &srng);
        fillQuery(tr_v[(w * 2 + 0) * Km * d_in ..][0 .. Km * d_in], &ta, &tb, 0.15, &srng);
        fillQuery(tr_v[(w * 2 + 1) * Km * d_in ..][0 .. Km * d_in], &ta, &tb, 0.25, &srng);
    }
    for (0..N_val) |w| {
        for (&ta) |*t| t.* = @floatCast(randNormal(&srng));
        for (&tb) |*t| t.* = @floatCast(randNormal(&srng));
        fillDoc(vi_arr[w * Km * d_in ..][0 .. Km * d_in], &ta, &tb, 0.15, &srng);
        fillQuery(vl_arr[w * Km * d_in ..][0 .. Km * d_in], &ta, &tb, 0.15, &srng);
        fillQuery(vx_arr[w * Km * d_in ..][0 .. Km * d_in], &ta, &tb, 0.25, &srng);
    }
    for (0..N_ctrl) |w| {
        for (&ta) |*t| t.* = @floatCast(randNormal(&srng));
        for (&tb) |*t| t.* = @floatCast(randNormal(&srng));
        fillQuery(vc_arr[w * Km * d_in ..][0 .. Km * d_in], &ta, &tb, 0.25, &srng);
    }

    var kmv = try Keyer.init(gpa, d_in, 32, 16, 11);
    defer kmv.deinit();
    const res = try trainFromMultiVecEmbeddings(gpa, &kmv, tr_i, tr_ic, tr_v, tr_vc, 2, Km, vi_arr, vi_c, vl_arr, vl_c, vx_arr, vx_c, vc_arr, vc_c, .{
        .steps = 300,
        .batch_size = 48,
        .lr = 5e-3,
        .wd = 2e-2,
        .tau = 0.1,
        .target_fp = 0.05,
        .seed = 11,
    });
    try std.testing.expectEqual(@as(u8, Km), kmv.mv_k);
    try std.testing.expect(res.val_xpara.recall1 >= 0.85);
    try std.testing.expect(res.val_xpara.mean_pos_sim > res.val_xpara.mean_neg_max + 0.15);
}

test "keyer N35: QA-aware causal view slicing strips Answer payload and supports title-free questions" {
    const prose = "The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region in France.";
    try std.testing.expectEqualStrings(prose[0..40], extractViewSlice(prose, 40, true, false));
    try std.testing.expectEqualStrings(prose[0..40], extractViewSlice(prose, 40, true, true));

    const qa_doc = "Title: Normans\nQuestion: In what country is Normandy located?\nAnswer: France\n\nQuestion: When were the Normans in Normandy?\nAnswer: 10th century\n";
    // Causal pre-answer slice stops right after "\nAnswer: " with zero answer token leakage!
    const full_view = extractViewSlice(qa_doc, 88, true, false);
    try std.testing.expectEqualStrings("Title: Normans\nQuestion: In what country is Normandy located?\nAnswer: ", full_view);
    try std.testing.expect(std.mem.indexOf(u8, full_view, "France") == null);

    // Title-stripped view starts at "Question: " and stops right after "\nAnswer: "
    const q_only = extractViewSlice(qa_doc, 88, true, true);
    try std.testing.expectEqualStrings("Question: In what country is Normandy located?\nAnswer: ", q_only);
    try std.testing.expect(std.mem.indexOf(u8, q_only, "Title:") == null);

    // Disabled qa_views falls back to raw byte prefix
    try std.testing.expectEqualStrings(qa_doc[0..88], extractViewSlice(qa_doc, 88, false, true));

    // N35b article-disjoint grouping collapses "Title: Normans" and "Title: Normans (Part 4)" to the same hash
    const g1 = extractBaseTitleHash("Title: Normans\nThe Normans were...", 1);
    const g2 = extractBaseTitleHash("Title: Normans (Part 4)\nIn 1066...", 2);
    const g3 = extractBaseTitleHash("Title: normans (Part 2)\nLater...", 3);
    const g_other = extractBaseTitleHash("Title: Vikings\nThe Vikings...", 4);
    const g_prose1 = extractBaseTitleHash("Plain prose without title header.", 100);
    const g_prose2 = extractBaseTitleHash("Plain prose without title header.", 200);
    try std.testing.expectEqual(g1, g2);
    try std.testing.expectEqual(g1, g3);
    try std.testing.expect(g1 != g_other);
    try std.testing.expectEqual(@as(u64, 100), g_prose1);
    try std.testing.expectEqual(@as(u64, 200), g_prose2);
}

test "keyer N38: template marker stripping removes Title/Part/Question/Answer without touching plain prose" {
    var buf: [256]u8 = undefined;
    const qa_full = "Title: Normans (Part 4)\nQuestion: In what country is Normandy located?\nAnswer: France\n";
    try std.testing.expectEqualStrings("Normans\nIn what country is Normandy located?", stripTemplateMarkers(qa_full, &buf));

    const intro = "Title: Super Bowl 50 (Part 2)\nSuper Bowl 50 was played in Santa Clara.";
    try std.testing.expectEqualStrings("Super Bowl 50\nSuper Bowl 50 was played in Santa Clara.", stripTemplateMarkers(intro, &buf));

    const raw_hp = "Question: Were Scott Derrickson and Ed Wood of the same nationality?\nAnswer: ";
    try std.testing.expectEqualStrings("Were Scott Derrickson and Ed Wood of the same nationality?", stripTemplateMarkers(raw_hp, &buf));

    const plain = "Plain Wikipedia prose with zero QA template headers.";
    try std.testing.expectEqualStrings(plain, stripTemplateMarkers(plain, &buf));
    try std.testing.expectEqualStrings(qa_full, prepareEmbedText(qa_full, false, &buf));
}

test "keyer N46b: 1536d lo_hi project and save/load round-trip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var k = try Keyer.init(gpa, 1536, 512, 128, 46);
    defer k.deinit();
    k.embed_mode = @intFromEnum(EmbedMode.lo_hi);
    k.mv_k = 6;
    k.strip_templates = true;
    k.cal_thresh = 0.62;
    k.cal_sem_lex = 0.62;

    var rng = Rng.init(4646);
    const raw = try gpa.alloc(f32, 1536);
    defer gpa.free(raw);
    for (raw) |*v| v.* = @floatCast(randNormal(&rng));

    var out1: [128]f32 = undefined;
    k.project(raw, &out1);
    var nsq: f64 = 0;
    for (out1) |v| nsq += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), @sqrt(nsq), 1e-4);

    const tmp_path = "temp/test_n46b_keyer1536.bin";
    defer Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    try k.save(io, tmp_path);

    var loaded = try Keyer.load(gpa, io, tmp_path);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 1536), loaded.d_in);
    try std.testing.expectEqual(@as(usize, 512), loaded.d_hid);
    try std.testing.expectEqual(@as(usize, 128), loaded.d_out);
    try std.testing.expectEqual(@as(u8, @intFromEnum(EmbedMode.lo_hi)), loaded.embed_mode);
    try std.testing.expectEqual(@as(u8, 6), loaded.mv_k);
    try std.testing.expect(loaded.strip_templates);
    try std.testing.expectApproxEqAbs(k.cal_thresh, loaded.cal_thresh, 1e-6);

    var out2: [128]f32 = undefined;
    loaded.project(raw, &out2);
    for (out1, out2) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
}
