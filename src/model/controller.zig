//! N43 Learned End-to-End Memory Controller (`MemController` + `ahlm-bench ctrl-train`).
//!
//! Unifies AHLM's 3-timescale Complementary Learning Systems (CLS) stack (`FastMem`,
//! `EpisodicStore`, `SlowMoE` + closed-book self-recall) behind a single compact (~2.7K-param,
//! ~11 KB on disk) learned routing & gating controller with 4 specialized MLP heads:
//!
//!   1. `rerank_mlp` (`12 -> 32 -> 1`) + `admit_mlp` (`14 -> 32 -> 1`):
//!      Replaces hand-tuned `queryMvEntSemRerank` linear weights, `z_admit`, `evt_scale`,
//!      and 4 boolean gates with learned cross-retriever ranking and calibrated admission/abstention
//!      probability `p_admit ∈ (0, 1)`.
//!   2. `hop_mlp` (`14 -> 32 -> 1`):
//!      Replaces hand-tuned `queryHopNext` adaptive-stopping cascades with a learned next-hop
//!      scorer & stop/continue probability `p_hop ∈ (0, 1)` across 1-hop, 2-hop, and 3-hop queries.
//!   3. `blend_mlp` (`16 -> 32 -> 5`):
//!      Replaces hardcoded `epi_delta_alpha = 0.25`, `epi_gate_fm`, `self_recall_min_lift = 0.15`,
//!      and `self_recall_blend = 0.50` with a strictly causal per-query 5-pathway probabilistic
//!      mixture over `[epi(θ_0), slow_epi(θ_end), slow(θ_end,M=0), fast(θ_end,M_end), sr(rationale)]`,
//!      trained via exact end-to-end byte-level NLL minimization in both open-book and closed-book modes.
//!   4. `evict_mlp` (`10 -> 32 -> 2`):
//!      Replaces hardcoded `evict_surp_thresh`, `evict_min_hits`, and fixed `release_decay = 0.95`
//!      with learned pre-eviction consolidation utility `p_evict` and adaptive `FastMem` release decay.

const std = @import("std");
const Io = std.Io;
const Rng = @import("../core/rng.zig").Rng;
const Json = @import("../core/json.zig").Writer;

pub const ctrl_magic = "AHLC01\x00\x00";
pub const trace_magic = "AHLT01\x00\x00";

pub const d_rerank: usize = 12;
pub const d_admit: usize = 14;
pub const d_hop: usize = 14;
pub const d_blend: usize = 16;
pub const d_evict: usize = 10;
pub const d_hid: usize = 32;
pub const n_blend_paths: usize = 5;
pub const max_rerank_cands: usize = 16;
pub const max_hop_cands: usize = 12;

/// Pathway indices for `blend_mlp` output simplex.
pub const Path = enum(u8) {
    epi = 0, // EpisodicStore prefix + θ_0 (M = 0)
    slow_epi = 1, // EpisodicStore prefix + θ_end (M = 0)
    slow = 2, // Closed-book SlowMoE θ_end (M = 0)
    fast = 3, // Working memory FastMem M_end + θ_end
    sr = 4, // Closed-book self-recall rationale + θ_end
};

fn randNormal(r: *Rng) f64 {
    const r1 = @max(1e-12, r.uniform());
    const r2 = r.uniform();
    return @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
}

pub fn sigmoid(x: f32) f32 {
    const xc = std.math.clamp(x, -20.0, 20.0);
    return 1.0 / (1.0 + @exp(-xc));
}

fn gelu(x: f32) f32 {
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

/// Compact stack-resident 2-layer GELU MLP with input standardization.
pub fn Mlp(comptime DIn: usize, comptime DHid: usize, comptime DOut: usize) type {
    return struct {
        const Self = @This();
        pub const d_in = DIn;
        pub const d_hid = DHid;
        pub const d_out = DOut;
        pub const n_params = DIn * DHid + DHid + DHid * DOut + DOut;
        pub const n_floats = 2 * DIn + n_params;

        mean: [DIn]f32 = @splat(0.0),
        inv_std: [DIn]f32 = @splat(1.0),
        w1: [DIn * DHid]f32 = @splat(0.0),
        b1: [DHid]f32 = @splat(0.0),
        w2: [DHid * DOut]f32 = @splat(0.0),
        b2: [DOut]f32 = @splat(0.0),

        pub const Cache = struct {
            xn: [DIn]f32,
            z1: [DHid]f32,
            h1: [DHid]f32,
        };

        pub const Grad = struct {
            w1: [DIn * DHid]f32 = @splat(0.0),
            b1: [DHid]f32 = @splat(0.0),
            w2: [DHid * DOut]f32 = @splat(0.0),
            b2: [DOut]f32 = @splat(0.0),

            pub fn zero(self: *Grad) void {
                @memset(&self.w1, 0.0);
                @memset(&self.b1, 0.0);
                @memset(&self.w2, 0.0);
                @memset(&self.b2, 0.0);
            }
        };

        pub const Adam = struct {
            m_w1: [DIn * DHid]f32 = @splat(0.0),
            v_w1: [DIn * DHid]f32 = @splat(0.0),
            m_b1: [DHid]f32 = @splat(0.0),
            v_b1: [DHid]f32 = @splat(0.0),
            m_w2: [DHid * DOut]f32 = @splat(0.0),
            v_w2: [DHid * DOut]f32 = @splat(0.0),
            m_b2: [DOut]f32 = @splat(0.0),
            v_b2: [DOut]f32 = @splat(0.0),
            step_n: usize = 0,

            fn updateSlice(p: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, wd: f32, bc1: f32, bc2: f32, scale: f32) void {
                for (p, g, m, v) |*pv, gv_raw, *mv, *vv| {
                    const gv = std.math.clamp(gv_raw * scale, -10.0, 10.0);
                    mv.* = 0.9 * mv.* + 0.1 * gv;
                    vv.* = 0.999 * vv.* + 0.001 * gv * gv;
                    const mh = mv.* / bc1;
                    const vh = vv.* / bc2;
                    pv.* -= lr * (mh / (@sqrt(vh) + 1e-8) + wd * pv.*);
                }
            }

            pub fn step(self: *Adam, net: *Self, g: *const Grad, lr: f32, wd: f32, batch_inv: f32) void {
                self.step_n += 1;
                const t_f: f64 = @floatFromInt(self.step_n);
                const bc1: f32 = @floatCast(1.0 - std.math.pow(f64, 0.9, t_f));
                const bc2: f32 = @floatCast(1.0 - std.math.pow(f64, 0.999, t_f));
                updateSlice(&net.w1, &g.w1, &self.m_w1, &self.v_w1, lr, wd, bc1, bc2, batch_inv);
                updateSlice(&net.b1, &g.b1, &self.m_b1, &self.v_b1, lr, 0.0, bc1, bc2, batch_inv);
                updateSlice(&net.w2, &g.w2, &self.m_w2, &self.v_w2, lr, wd, bc1, bc2, batch_inv);
                updateSlice(&net.b2, &g.b2, &self.m_b2, &self.v_b2, lr, 0.0, bc1, bc2, batch_inv);
            }
        };

        pub fn initRandom(seed: u64) Self {
            var self: Self = .{};
            var rng = Rng.init(seed);
            const s1: f32 = @floatCast(@sqrt(2.0 / @as(f64, @floatFromInt(DIn))));
            const s2: f32 = @floatCast(@sqrt(1.0 / @as(f64, @floatFromInt(DHid))));
            for (&self.w1) |*v| v.* = @as(f32, @floatCast(randNormal(&rng))) * s1;
            for (&self.w2) |*v| v.* = @as(f32, @floatCast(randNormal(&rng))) * s2;
            return self;
        }

        pub fn forward(self: *const Self, x: *const [DIn]f32) [DOut]f32 {
            var cache: Cache = undefined;
            return self.forwardCache(x, &cache);
        }

        pub fn forwardCache(self: *const Self, x: *const [DIn]f32, cache: *Cache) [DOut]f32 {
            for (0..DIn) |i| {
                const v = (x[i] - self.mean[i]) * self.inv_std[i];
                cache.xn[i] = if (std.math.isFinite(v)) std.math.clamp(v, -10.0, 10.0) else 0.0;
            }
            for (0..DHid) |j| {
                var acc: f32 = self.b1[j];
                for (0..DIn) |i| acc += cache.xn[i] * self.w1[i * DHid + j];
                cache.z1[j] = acc;
                cache.h1[j] = gelu(acc);
            }
            var out: [DOut]f32 = undefined;
            for (0..DOut) |k| {
                var acc: f32 = self.b2[k];
                for (0..DHid) |j| acc += cache.h1[j] * self.w2[j * DOut + k];
                out[k] = acc;
            }
            return out;
        }

        pub fn backwardAccum(self: *const Self, cache: *const Cache, dy: *const [DOut]f32, g: *Grad) void {
            var d_h1: [DHid]f32 = @splat(0.0);
            for (0..DOut) |k| {
                const dk = dy[k];
                g.b2[k] += dk;
                for (0..DHid) |j| {
                    g.w2[j * DOut + k] += cache.h1[j] * dk;
                    d_h1[j] += self.w2[j * DOut + k] * dk;
                }
            }
            for (0..DHid) |j| {
                const dz = d_h1[j] * geluDeriv(cache.z1[j]);
                g.b1[j] += dz;
                for (0..DIn) |i| {
                    g.w1[i * DHid + j] += cache.xn[i] * dz;
                }
            }
        }

        pub fn fitNorm(self: *Self, xs: []const [DIn]f32) void {
            if (xs.len == 0) return;
            var sum: [DIn]f64 = @splat(0.0);
            var sum2: [DIn]f64 = @splat(0.0);
            for (xs) |x| {
                for (0..DIn) |i| {
                    const v: f64 = if (std.math.isFinite(x[i])) @floatCast(x[i]) else 0.0;
                    sum[i] += v;
                    sum2[i] += v * v;
                }
            }
            const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(xs.len));
            for (0..DIn) |i| {
                const mu = sum[i] * inv_n;
                const vr = @max(sum2[i] * inv_n - mu * mu, 1e-4);
                self.mean[i] = @floatCast(mu);
                self.inv_std[i] = @floatCast(1.0 / @sqrt(vr));
            }
        }

        pub fn writeBytes(self: *const Self, w: *Io.Writer) !void {
            try w.writeAll(std.mem.sliceAsBytes(&self.mean));
            try w.writeAll(std.mem.sliceAsBytes(&self.inv_std));
            try w.writeAll(std.mem.sliceAsBytes(&self.w1));
            try w.writeAll(std.mem.sliceAsBytes(&self.b1));
            try w.writeAll(std.mem.sliceAsBytes(&self.w2));
            try w.writeAll(std.mem.sliceAsBytes(&self.b2));
        }

        pub fn readBytes(self: *Self, raw: []const u8, off: *usize) !void {
            const need = n_floats * @sizeOf(f32);
            if (off.* + need > raw.len) return error.BadDataFile;
            inline for (.{ &self.mean, &self.inv_std, &self.w1, &self.b1, &self.w2, &self.b2 }) |arr| {
                const nb = arr.len * @sizeOf(f32);
                @memcpy(std.mem.sliceAsBytes(arr), raw[off.*..][0..nb]);
                off.* += nb;
            }
        }
    };
}

pub const EvictDecision = struct {
    p_consolidate: f32,
    should_consolidate: bool,
    release_decay: f32,
};

/// Unified N43 Learned End-to-End Memory Controller (`FastMem` + `EpisodicStore` + `SlowMoE`).
pub const MemController = struct {
    rerank_mlp: Mlp(d_rerank, d_hid, 1) = .{},
    admit_mlp: Mlp(d_admit, d_hid, 1) = .{},
    hop_mlp: Mlp(d_hop, d_hid, 1) = .{},
    blend_mlp: Mlp(d_blend, d_hid, n_blend_paths) = .{},
    evict_mlp: Mlp(d_evict, d_hid, 2) = .{},

    cal_admit_thresh: f32 = 0.50,
    cal_hop_thresh: f32 = 0.50,
    cal_evict_thresh: f32 = 0.50,
    /// Bitmask of heads actively trained on real trace data:
    /// bit 0 = rerank/admit, bit 1 = hop, bit 2 = blend, bit 3 = evict.
    trained_mask: u32 = 0,

    pub fn initRandom(seed: u64) MemController {
        return .{
            .rerank_mlp = Mlp(d_rerank, d_hid, 1).initRandom(seed ^ 0x1111_2222),
            .admit_mlp = Mlp(d_admit, d_hid, 1).initRandom(seed ^ 0x3333_4444),
            .hop_mlp = Mlp(d_hop, d_hid, 1).initRandom(seed ^ 0x5555_6666),
            .blend_mlp = Mlp(d_blend, d_hid, n_blend_paths).initRandom(seed ^ 0x7777_8888),
            .evict_mlp = Mlp(d_evict, d_hid, 2).initRandom(seed ^ 0x9999_AAAA),
        };
    }

    pub fn paramCount() usize {
        return Mlp(d_rerank, d_hid, 1).n_params +
            Mlp(d_admit, d_hid, 1).n_params +
            Mlp(d_hop, d_hid, 1).n_params +
            Mlp(d_blend, d_hid, n_blend_paths).n_params +
            Mlp(d_evict, d_hid, 2).n_params;
    }

    pub fn scoreRerankCand(self: *const MemController, feat: *const [d_rerank]f32) f32 {
        return self.rerank_mlp.forward(feat)[0];
    }

    pub fn predictAdmit(self: *const MemController, feat: *const [d_admit]f32) f32 {
        return sigmoid(self.admit_mlp.forward(feat)[0]);
    }

    pub fn predictHop(self: *const MemController, feat: *const [d_hop]f32) f32 {
        return sigmoid(self.hop_mlp.forward(feat)[0]);
    }

    /// Compute strictly causal 5-way simplex `[epi, slow_epi, slow, fast, sr]` over available pathways.
    pub fn predictBlend(self: *const MemController, feat: *const [d_blend]f32, avail: [n_blend_paths]bool) [n_blend_paths]f32 {
        const logits = self.blend_mlp.forward(feat);
        return maskedSoftmax(logits, avail);
    }

    pub fn predictEvict(self: *const MemController, feat: *const [d_evict]f32) EvictDecision {
        const o = self.evict_mlp.forward(feat);
        const p = sigmoid(o[0]);
        const rel = 0.85 + 0.14 * sigmoid(o[1]);
        return .{
            .p_consolidate = p,
            .should_consolidate = p >= self.cal_evict_thresh,
            .release_decay = std.math.clamp(rel, 0.85, 0.99),
        };
    }

    pub fn buildAdmitFeat(best_cand: *const [d_rerank]f32, rerank_margin: f32, dual_agree: f32) [d_admit]f32 {
        var f: [d_admit]f32 = undefined;
        @memcpy(f[0..d_rerank], best_cand);
        f[12] = std.math.clamp(rerank_margin, -2.0, 12.0);
        f[13] = dual_agree;
        return f;
    }

    pub fn save(self: *const MemController, io: Io, path: []const u8) !void {
        if (std.fs.path.dirname(path)) |d| {
            if (d.len > 0) try Io.Dir.cwd().createDirPath(io, d);
        }
        var f = try Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var buf: [1 << 15]u8 = undefined;
        var fw = f.writer(io, &buf);
        const w = &fw.interface;
        try w.writeAll(ctrl_magic);
        var hdr: [24]u8 = @splat(0);
        std.mem.writeInt(u32, hdr[0..4], @intCast(d_hid), .little);
        std.mem.writeInt(u32, hdr[4..8], self.trained_mask, .little);
        std.mem.writeInt(u32, hdr[8..12], @bitCast(self.cal_admit_thresh), .little);
        std.mem.writeInt(u32, hdr[12..16], @bitCast(self.cal_hop_thresh), .little);
        std.mem.writeInt(u32, hdr[16..20], @bitCast(self.cal_evict_thresh), .little);
        std.mem.writeInt(u32, hdr[20..24], @intCast(paramCount()), .little);
        try w.writeAll(&hdr);
        try self.rerank_mlp.writeBytes(w);
        try self.admit_mlp.writeBytes(w);
        try self.hop_mlp.writeBytes(w);
        try self.blend_mlp.writeBytes(w);
        try self.evict_mlp.writeBytes(w);
        try w.flush();
    }

    pub fn load(gpa: std.mem.Allocator, io: Io, path: []const u8) !MemController {
        const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(raw);
        if (raw.len < 32 or !std.mem.eql(u8, raw[0..8], ctrl_magic)) return error.BadDataFile;
        const h_dim = std.mem.readInt(u32, raw[8..12], .little);
        if (h_dim != d_hid) return error.BadDataFile;
        var c: MemController = .{};
        c.trained_mask = std.mem.readInt(u32, raw[12..16], .little);
        c.cal_admit_thresh = @bitCast(std.mem.readInt(u32, raw[16..20], .little));
        c.cal_hop_thresh = @bitCast(std.mem.readInt(u32, raw[20..24], .little));
        c.cal_evict_thresh = @bitCast(std.mem.readInt(u32, raw[24..28], .little));
        var off: usize = 32;
        try c.rerank_mlp.readBytes(raw, &off);
        try c.admit_mlp.readBytes(raw, &off);
        try c.hop_mlp.readBytes(raw, &off);
        try c.blend_mlp.readBytes(raw, &off);
        try c.evict_mlp.readBytes(raw, &off);
        if (off != raw.len) return error.BadDataFile;
        return c;
    }
};

pub fn maskedSoftmax(logits: [n_blend_paths]f32, avail: [n_blend_paths]bool) [n_blend_paths]f32 {
    var mx: f32 = -1e30;
    var any = false;
    for (0..n_blend_paths) |m| {
        if (avail[m]) {
            any = true;
            if (logits[m] > mx) mx = logits[m];
        }
    }
    var w: [n_blend_paths]f32 = @splat(0.0);
    if (!any) {
        w[@intFromEnum(Path.slow)] = 1.0;
        return w;
    }
    var sum: f32 = 0.0;
    for (0..n_blend_paths) |m| {
        if (avail[m]) {
            const e = @exp(std.math.clamp(logits[m] - mx, -30.0, 0.0));
            w[m] = e;
            sum += e;
        }
    }
    if (sum <= 0.0) {
        for (0..n_blend_paths) |m| {
            if (avail[m]) {
                w[m] = 1.0;
                break;
            }
        }
        return w;
    }
    const inv = 1.0 / sum;
    for (0..n_blend_paths) |m| w[m] *= inv;
    return w;
}

/// Compute strictly causal predictive entropy (bits) of a 256-byte logit row.
pub fn logitEntropyBits(logits: []const f32) f32 {
    std.debug.assert(logits.len == 256);
    var mx: f32 = -1e30;
    for (logits) |v| {
        if (v > mx) mx = v;
    }
    var sum: f64 = 0.0;
    var probs: [256]f64 = undefined;
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v - mx));
        probs[i] = e;
        sum += e;
    }
    if (sum <= 0.0) return 8.0;
    const inv = 1.0 / sum;
    var h_nats: f64 = 0.0;
    for (probs) |e| {
        const p = e * inv;
        if (p > 1e-12) h_nats -= p * @log(p);
    }
    return @floatCast(h_nats / @log(@as(f64, 2.0)));
}

/// Compute strictly causal Jensen-Shannon divergence (bits, in [0, 1]) between two 256-byte probability rows.
pub fn probJsBits(p: []const f32, q: []const f32) f32 {
    std.debug.assert(p.len == 256 and q.len == 256);
    var kl_pm: f64 = 0.0;
    var kl_qm: f64 = 0.0;
    for (p, q) |pv_f, qv_f| {
        const pv: f64 = @max(@as(f64, pv_f), 0.0);
        const qv: f64 = @max(@as(f64, qv_f), 0.0);
        const mv: f64 = 0.5 * (pv + qv);
        if (pv > 1e-12 and mv > 1e-12) kl_pm += pv * @log(pv / mv);
        if (qv > 1e-12 and mv > 1e-12) kl_qm += qv * @log(qv / mv);
    }
    const js = 0.5 * (kl_pm + kl_qm) / @log(@as(f64, 2.0));
    return @floatCast(std.math.clamp(js, 0.0, 1.0));
}

pub fn softmax256(logits: []const f32, out_probs: []f32) void {
    std.debug.assert(logits.len == 256 and out_probs.len == 256);
    var mx: f32 = -1e30;
    for (logits) |v| {
        if (v > mx) mx = v;
    }
    var sum: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v - mx));
        out_probs[i] = @floatCast(e);
        sum += e;
    }
    const inv: f32 = if (sum > 0.0) @floatCast(1.0 / sum) else (1.0 / 256.0);
    for (out_probs) |*p| p.* *= inv;
}

// ============================================================================
// Binary Controller Training Trace Format (`AHLT01\x00\x00`)
// ============================================================================

pub const RecKind = enum(u8) {
    rerank_admit = 1,
    hop = 2,
    blend = 3,
    evict = 4,
};

pub const RerankAdmitRec = struct {
    n_cands: u8,
    gold_idx: i8, // -1 if unseen control / gold absent from pool
    is_ctrl: u8, // 1 if unseen control world, 0 if recurring world
    dual_agree_top: f32,
    cands: [max_rerank_cands][d_rerank]f32,
    /// Per-candidate dual agreement indicator (1.0 if #1 in both emb & mv, 0.5 if top-3, else 0.0)
    cand_dual: [max_rerank_cands]f32,
};

pub const HopRec = struct {
    n_cands: u8,
    gold_idx: i8, // -1 if should stop cleanly (no more gold hops)
    hop_idx: u8, // 1 = Hop 2, 2 = Hop 3, 3 = Hop 4
    cands: [max_hop_cands][d_hop]f32,
};

pub const BlendRec = struct {
    feat: [d_blend]f32,
    avail_mask: u8, // bit m set if pathway m is valid for this probe
    /// `[n_bytes][n_blend_paths]` exact probability assigned to the true target byte by each pathway.
    probs: [][n_blend_paths]f32,
};

pub const EvictRec = struct {
    feat: [d_evict]f32,
    surp_before: f32,
    surp_after: f32,
    target_consolidate: u8, // 1 if consolidation yielded useful gain, else 0
    target_release: f32, // target FastMem release decay in [0.85, 0.99]
};

pub const TraceDataset = struct {
    gpa: std.mem.Allocator,
    rerank: std.ArrayList(RerankAdmitRec) = .empty,
    hop: std.ArrayList(HopRec) = .empty,
    blend: std.ArrayList(BlendRec) = .empty,
    evict: std.ArrayList(EvictRec) = .empty,

    pub fn init(gpa: std.mem.Allocator) TraceDataset {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *TraceDataset) void {
        self.rerank.deinit(self.gpa);
        self.hop.deinit(self.gpa);
        for (self.blend.items) |br| self.gpa.free(br.probs);
        self.blend.deinit(self.gpa);
        self.evict.deinit(self.gpa);
    }

    pub fn loadFile(self: *TraceDataset, io: Io, path: []const u8) !void {
        const raw = try Io.Dir.cwd().readFileAlloc(io, path, self.gpa, .unlimited);
        defer self.gpa.free(raw);
        if (raw.len < 8 or !std.mem.eql(u8, raw[0..8], trace_magic)) return error.BadDataFile;
        var off: usize = 8;
        while (off < raw.len) {
            const kind_b = raw[off];
            off += 1;
            switch (kind_b) {
                @intFromEnum(RecKind.rerank_admit) => {
                    if (off + 7 > raw.len) return error.BadDataFile;
                    const n_cands = raw[off];
                    const gold_idx: i8 = @bitCast(raw[off + 1]);
                    const is_ctrl = raw[off + 2];
                    const dual_top: f32 = @bitCast(std.mem.readInt(u32, raw[off + 3 ..][0..4], .little));
                    off += 7;
                    if (n_cands > max_rerank_cands) return error.BadDataFile;
                    var rec: RerankAdmitRec = .{
                        .n_cands = n_cands,
                        .gold_idx = gold_idx,
                        .is_ctrl = is_ctrl,
                        .dual_agree_top = dual_top,
                        .cands = @splat(@splat(0.0)),
                        .cand_dual = @splat(0.0),
                    };
                    const nb_c = @as(usize, n_cands) * d_rerank * @sizeOf(f32);
                    const nb_d = @as(usize, n_cands) * @sizeOf(f32);
                    if (off + nb_c + nb_d > raw.len) return error.BadDataFile;
                    for (0..n_cands) |i| {
                        const cb = d_rerank * @sizeOf(f32);
                        @memcpy(std.mem.sliceAsBytes(&rec.cands[i]), raw[off..][0..cb]);
                        off += cb;
                    }
                    @memcpy(std.mem.sliceAsBytes(rec.cand_dual[0..n_cands]), raw[off..][0..nb_d]);
                    off += nb_d;
                    try self.rerank.append(self.gpa, rec);
                },
                @intFromEnum(RecKind.hop) => {
                    if (off + 3 > raw.len) return error.BadDataFile;
                    const n_cands = raw[off];
                    const gold_idx: i8 = @bitCast(raw[off + 1]);
                    const hop_idx = raw[off + 2];
                    off += 3;
                    if (n_cands > max_hop_cands) return error.BadDataFile;
                    var rec: HopRec = .{
                        .n_cands = n_cands,
                        .gold_idx = gold_idx,
                        .hop_idx = hop_idx,
                        .cands = @splat(@splat(0.0)),
                    };
                    const cb = d_hop * @sizeOf(f32);
                    if (off + @as(usize, n_cands) * cb > raw.len) return error.BadDataFile;
                    for (0..n_cands) |i| {
                        @memcpy(std.mem.sliceAsBytes(&rec.cands[i]), raw[off..][0..cb]);
                        off += cb;
                    }
                    try self.hop.append(self.gpa, rec);
                },
                @intFromEnum(RecKind.blend) => {
                    const hdr_b = d_blend * @sizeOf(f32) + 3;
                    if (off + hdr_b > raw.len) return error.BadDataFile;
                    var feat: [d_blend]f32 = undefined;
                    @memcpy(std.mem.sliceAsBytes(&feat), raw[off..][0 .. d_blend * @sizeOf(f32)]);
                    off += d_blend * @sizeOf(f32);
                    const avail_mask = raw[off];
                    const n_bytes = std.mem.readInt(u16, raw[off + 1 ..][0..2], .little);
                    off += 3;
                    const pb = @as(usize, n_bytes) * n_blend_paths * @sizeOf(f32);
                    if (off + pb > raw.len) return error.BadDataFile;
                    const probs = try self.gpa.alloc([n_blend_paths]f32, n_bytes);
                    errdefer self.gpa.free(probs);
                    @memcpy(std.mem.sliceAsBytes(probs), raw[off..][0..pb]);
                    off += pb;
                    try self.blend.append(self.gpa, .{
                        .feat = feat,
                        .avail_mask = avail_mask,
                        .probs = probs,
                    });
                },
                @intFromEnum(RecKind.evict) => {
                    const rec_b = (d_evict + 3) * @sizeOf(f32) + 1;
                    if (off + rec_b > raw.len) return error.BadDataFile;
                    var rec: EvictRec = undefined;
                    @memcpy(std.mem.sliceAsBytes(&rec.feat), raw[off..][0 .. d_evict * @sizeOf(f32)]);
                    off += d_evict * @sizeOf(f32);
                    rec.surp_before = @bitCast(std.mem.readInt(u32, raw[off..][0..4], .little));
                    rec.surp_after = @bitCast(std.mem.readInt(u32, raw[off + 4 ..][0..4], .little));
                    rec.target_release = @bitCast(std.mem.readInt(u32, raw[off + 8 ..][0..4], .little));
                    rec.target_consolidate = raw[off + 12];
                    off += 13;
                    try self.evict.append(self.gpa, rec);
                },
                else => return error.BadDataFile,
            }
        }
    }
};

pub const TraceWriter = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,
    n_rerank: usize = 0,
    n_hop: usize = 0,
    n_blend: usize = 0,
    n_evict: usize = 0,

    pub fn init(gpa: std.mem.Allocator) !TraceWriter {
        var tw: TraceWriter = .{ .gpa = gpa };
        try tw.buf.appendSlice(gpa, trace_magic);
        return tw;
    }

    pub fn deinit(self: *TraceWriter) void {
        self.buf.deinit(self.gpa);
    }

    pub fn writeRerankAdmit(self: *TraceWriter, rec: *const RerankAdmitRec) !void {
        try self.buf.append(self.gpa, @intFromEnum(RecKind.rerank_admit));
        try self.buf.append(self.gpa, rec.n_cands);
        try self.buf.append(self.gpa, @bitCast(rec.gold_idx));
        try self.buf.append(self.gpa, rec.is_ctrl);
        var b4: [4]u8 = undefined;
        std.mem.writeInt(u32, &b4, @bitCast(rec.dual_agree_top), .little);
        try self.buf.appendSlice(self.gpa, &b4);
        for (0..rec.n_cands) |i| {
            try self.buf.appendSlice(self.gpa, std.mem.sliceAsBytes(&rec.cands[i]));
        }
        try self.buf.appendSlice(self.gpa, std.mem.sliceAsBytes(rec.cand_dual[0..rec.n_cands]));
        self.n_rerank += 1;
    }

    pub fn writeHop(self: *TraceWriter, rec: *const HopRec) !void {
        try self.buf.append(self.gpa, @intFromEnum(RecKind.hop));
        try self.buf.append(self.gpa, rec.n_cands);
        try self.buf.append(self.gpa, @bitCast(rec.gold_idx));
        try self.buf.append(self.gpa, rec.hop_idx);
        for (0..rec.n_cands) |i| {
            try self.buf.appendSlice(self.gpa, std.mem.sliceAsBytes(&rec.cands[i]));
        }
        self.n_hop += 1;
    }

    pub fn writeBlend(self: *TraceWriter, feat: *const [d_blend]f32, avail_mask: u8, probs: []const [n_blend_paths]f32) !void {
        if (probs.len == 0 or probs.len > 65535) return;
        try self.buf.append(self.gpa, @intFromEnum(RecKind.blend));
        try self.buf.appendSlice(self.gpa, std.mem.sliceAsBytes(feat));
        try self.buf.append(self.gpa, avail_mask);
        var b2: [2]u8 = undefined;
        std.mem.writeInt(u16, &b2, @intCast(probs.len), .little);
        try self.buf.appendSlice(self.gpa, &b2);
        try self.buf.appendSlice(self.gpa, std.mem.sliceAsBytes(probs));
        self.n_blend += 1;
    }

    pub fn writeEvict(self: *TraceWriter, rec: *const EvictRec) !void {
        try self.buf.append(self.gpa, @intFromEnum(RecKind.evict));
        try self.buf.appendSlice(self.gpa, std.mem.sliceAsBytes(&rec.feat));
        var b12: [12]u8 = undefined;
        std.mem.writeInt(u32, b12[0..4], @bitCast(rec.surp_before), .little);
        std.mem.writeInt(u32, b12[4..8], @bitCast(rec.surp_after), .little);
        std.mem.writeInt(u32, b12[8..12], @bitCast(rec.target_release), .little);
        try self.buf.appendSlice(self.gpa, &b12);
        try self.buf.append(self.gpa, rec.target_consolidate);
        self.n_evict += 1;
    }

    pub fn save(self: *const TraceWriter, io: Io, path: []const u8) !void {
        if (std.fs.path.dirname(path)) |d| {
            if (d.len > 0) try Io.Dir.cwd().createDirPath(io, d);
        }
        var f = try Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var wbuf: [1 << 15]u8 = undefined;
        var fw = f.writer(io, &wbuf);
        try fw.interface.writeAll(self.buf.items);
        try fw.interface.flush();
    }
};

// ============================================================================
// End-to-End Multi-Head Training (`ctrl-train`)
// ============================================================================

pub const TrainOptions = struct {
    traces: []const u8, // comma-separated list of trace files
    out_dir: []const u8,
    steps: usize = 1200,
    lr: f32 = 3e-3,
    wd: f32 = 1e-2,
    fp_weight: f32 = 1.5,
    target_fp: f32 = 0.08,
    seed: u64 = 1,
};

pub const TrainReport = struct {
    n_rerank: usize = 0,
    n_hop: usize = 0,
    n_blend: usize = 0,
    n_evict: usize = 0,
    rerank_val_top1: f64 = 0.0,
    admit_val_f1: f64 = 0.0,
    admit_val_prec: f64 = 0.0,
    admit_val_rec: f64 = 0.0,
    admit_val_fp: f64 = 0.0,
    hop_val_f1: f64 = 0.0,
    hop_val_prec: f64 = 0.0,
    hop_val_rec: f64 = 0.0,
    blend_val_bpb: f64 = 0.0,
    blend_val_cb_bpb: f64 = 0.0,
    blend_val_path_bpb: [n_blend_paths]f64 = @splat(0.0),
    blend_val_mean_w: [n_blend_paths]f64 = @splat(0.0),
    evict_val_f1: f64 = 0.0,
    evict_val_rel_rmse: f64 = 0.0,
};

fn isValIdx(i: usize) bool {
    // Deterministic ~15% validation split (3 of every 20 indices)
    return ((i * 2654435761) >> 24) % 20 < 3;
}

fn cosLr(base_lr: f32, step: usize, total: usize) f32 {
    const t: f64 = @as(f64, @floatFromInt(step)) / @as(f64, @floatFromInt(@max(total, 1)));
    return @floatCast(@as(f64, base_lr) * (0.05 + 0.95 * 0.5 * (1.0 + @cos(std.math.pi * t))));
}

fn maskToAvail(mask: u8) [n_blend_paths]bool {
    var a: [n_blend_paths]bool = undefined;
    for (0..n_blend_paths) |m| a[m] = ((mask >> @intCast(m)) & 1) != 0;
    return a;
}

/// Evaluate & backprop one `BlendRec` under exact byte-level mixture NLL:
/// `L = -(1/T) sum_t log(sum_m w_m * p_{m,t} + eps)`.
/// Returns mean NLL (nats/byte) and accumulates gradients into `g`.
pub fn blendStepAccum(
    net: *const Mlp(d_blend, d_hid, n_blend_paths),
    feat: *const [d_blend]f32,
    avail: [n_blend_paths]bool,
    probs: []const [n_blend_paths]f32,
    ent_reg: f32,
    g: ?*Mlp(d_blend, d_hid, n_blend_paths).Grad,
) f64 {
    if (probs.len == 0) return 0.0;
    var cache: Mlp(d_blend, d_hid, n_blend_paths).Cache = undefined;
    const logits = net.forwardCache(feat, &cache);
    const w = maskedSoftmax(logits, avail);

    const eps: f64 = 1e-7;
    var nll_sum: f64 = 0.0;
    var d_w: [n_blend_paths]f64 = @splat(0.0);
    for (probs) |row| {
        var pmix: f64 = eps;
        for (0..n_blend_paths) |m| {
            if (avail[m]) pmix += @as(f64, w[m]) * @as(f64, @max(row[m], 0.0));
        }
        nll_sum -= @log(pmix);
        const inv_pmix = -1.0 / pmix;
        for (0..n_blend_paths) |m| {
            if (avail[m]) d_w[m] += inv_pmix * @as(f64, @max(row[m], 0.0));
        }
    }
    const inv_t: f64 = 1.0 / @as(f64, @floatFromInt(probs.len));
    if (g) |grad| {
        // Optional mild entropy bonus (-ent_reg * H(w)) keeps simplex smooth & calibrated
        for (0..n_blend_paths) |m| {
            d_w[m] *= inv_t;
            if (avail[m] and ent_reg > 0.0 and w[m] > 1e-7) {
                d_w[m] += @as(f64, ent_reg) * (@log(@as(f64, w[m])) + 1.0);
            }
        }
        var dot_wd: f64 = 0.0;
        for (0..n_blend_paths) |m| {
            if (avail[m]) dot_wd += @as(f64, w[m]) * d_w[m];
        }
        var d_logits: [n_blend_paths]f32 = @splat(0.0);
        for (0..n_blend_paths) |m| {
            if (avail[m]) d_logits[m] = @floatCast(@as(f64, w[m]) * (d_w[m] - dot_wd));
        }
        net.backwardAccum(&cache, &d_logits, grad);
    }
    return nll_sum * inv_t;
}

/// Core end-to-end training routine (CPU, zero GPU needed, runs in ~1-3 seconds).
pub fn trainFromTraces(
    gpa: std.mem.Allocator,
    ds: *const TraceDataset,
    steps: usize,
    lr: f32,
    wd: f32,
    fp_weight: f32,
    target_fp: f32,
    seed: u64,
    ctrl_out: *MemController,
) !TrainReport {
    var ctrl = MemController.initRandom(seed);
    var rep: TrainReport = .{
        .n_rerank = ds.rerank.items.len,
        .n_hop = ds.hop.items.len,
        .n_blend = ds.blend.items.len,
        .n_evict = ds.evict.items.len,
    };
    var rng = Rng.init(seed ^ 0xCAFE_BABE);

    // ---- 1. Head 1a (Rerank) + Head 1b (Admit/Abstain) ----
    if (ds.rerank.items.len >= 4) {
        var tr_pos: std.ArrayList(usize) = .empty;
        defer tr_pos.deinit(gpa);
        var va_pos: std.ArrayList(usize) = .empty;
        defer va_pos.deinit(gpa);
        var tr_all: std.ArrayList(usize) = .empty;
        defer tr_all.deinit(gpa);
        var va_all: std.ArrayList(usize) = .empty;
        defer va_all.deinit(gpa);
        var norm_x: std.ArrayList([d_rerank]f32) = .empty;
        defer norm_x.deinit(gpa);

        for (ds.rerank.items, 0..) |rec, idx| {
            if (rec.n_cands == 0) continue;
            const is_v = isValIdx(idx) and ds.rerank.items.len >= 12;
            if (is_v) {
                try va_all.append(gpa, idx);
                if (rec.gold_idx >= 0) try va_pos.append(gpa, idx);
            } else {
                try tr_all.append(gpa, idx);
                if (rec.gold_idx >= 0) try tr_pos.append(gpa, idx);
                for (0..rec.n_cands) |ci| try norm_x.append(gpa, rec.cands[ci]);
            }
        }
        ctrl.rerank_mlp.fitNorm(norm_x.items);

        // 1a. Train `rerank_mlp` with listwise softmax cross-entropy over positive pools
        if (tr_pos.items.len > 0) {
            var adam_r: Mlp(d_rerank, d_hid, 1).Adam = .{};
            var grad_r: Mlp(d_rerank, d_hid, 1).Grad = .{};
            const bs: usize = @min(@as(usize, 64), tr_pos.items.len);
            const r_steps = @max(@as(usize, 200), steps / 2);
            for (0..r_steps) |st| {
                grad_r.zero();
                var used: usize = 0;
                for (0..bs) |_| {
                    const idx = tr_pos.items[rng.below(tr_pos.items.len)];
                    const rec = &ds.rerank.items[idx];
                    if (rec.n_cands < 2 or rec.gold_idx < 0) continue;
                    const g_i: usize = @intCast(rec.gold_idx);
                    if (g_i >= rec.n_cands) continue;
                    var caches: [max_rerank_cands]Mlp(d_rerank, d_hid, 1).Cache = undefined;
                    var scores: [max_rerank_cands]f32 = undefined;
                    var mx: f32 = -1e30;
                    for (0..rec.n_cands) |ci| {
                        scores[ci] = ctrl.rerank_mlp.forwardCache(&rec.cands[ci], &caches[ci])[0];
                        if (scores[ci] > mx) mx = scores[ci];
                    }
                    var sum_e: f32 = 0.0;
                    var probs: [max_rerank_cands]f32 = undefined;
                    for (0..rec.n_cands) |ci| {
                        probs[ci] = @exp(std.math.clamp(scores[ci] - mx, -30.0, 0.0));
                        sum_e += probs[ci];
                    }
                    const inv_s = 1.0 / @max(sum_e, 1e-12);
                    for (0..rec.n_cands) |ci| {
                        const y: f32 = if (ci == g_i) 1.0 else 0.0;
                        var d1 = [1]f32{probs[ci] * inv_s - y};
                        ctrl.rerank_mlp.backwardAccum(&caches[ci], &d1, &grad_r);
                    }
                    used += 1;
                }
                if (used > 0) {
                    adam_r.step(&ctrl.rerank_mlp, &grad_r, cosLr(lr, st, r_steps), wd, 1.0 / @as(f32, @floatFromInt(used)));
                }
            }
        }

        // Build `admit_mlp` dataset from top-1 reranked candidates (with exact `rerank_margin`)
        const AdmitRow = struct { x: [d_admit]f32, y: u8, is_ctrl: u8 };
        var adm_tr: std.ArrayList(AdmitRow) = .empty;
        defer adm_tr.deinit(gpa);
        var adm_va: std.ArrayList(AdmitRow) = .empty;
        defer adm_va.deinit(gpa);
        var adm_norm: std.ArrayList([d_admit]f32) = .empty;
        defer adm_norm.deinit(gpa);

        var va_r1_ok: usize = 0;
        var va_r1_n: usize = 0;
        for ([_]struct { idxs: []const usize, is_val: bool }{
            .{ .idxs = tr_all.items, .is_val = false },
            .{ .idxs = if (va_all.items.len > 0) va_all.items else tr_all.items, .is_val = true },
        }) |split| {
            for (split.idxs) |idx| {
                const rec = &ds.rerank.items[idx];
                var best_ci: usize = 0;
                var best_s: f32 = -1e30;
                var sec_s: f32 = -1e30;
                for (0..rec.n_cands) |ci| {
                    const s = ctrl.scoreRerankCand(&rec.cands[ci]);
                    if (s > best_s) {
                        sec_s = best_s;
                        best_s = s;
                        best_ci = ci;
                    } else if (s > sec_s) {
                        sec_s = s;
                    }
                }
                const margin: f32 = if (rec.n_cands >= 2) (best_s - sec_s) else best_s;
                const af = MemController.buildAdmitFeat(&rec.cands[best_ci], margin, rec.cand_dual[best_ci]);
                const is_pos: u8 = if (rec.gold_idx >= 0 and @as(usize, @intCast(rec.gold_idx)) == best_ci) 1 else 0;
                if (split.is_val) {
                    if (rec.gold_idx >= 0) {
                        va_r1_n += 1;
                        if (is_pos == 1) va_r1_ok += 1;
                    }
                    try adm_va.append(gpa, .{ .x = af, .y = is_pos, .is_ctrl = rec.is_ctrl });
                } else {
                    try adm_tr.append(gpa, .{ .x = af, .y = is_pos, .is_ctrl = rec.is_ctrl });
                    try adm_norm.append(gpa, af);
                }
            }
        }
        rep.rerank_val_top1 = if (va_r1_n > 0) @as(f64, @floatFromInt(va_r1_ok)) / @as(f64, @floatFromInt(va_r1_n)) else 0.0;
        ctrl.admit_mlp.fitNorm(adm_norm.items);

        // 1b. Train `admit_mlp` with FP-weighted BCE
        if (adm_tr.items.len > 0) {
            var adam_a: Mlp(d_admit, d_hid, 1).Adam = .{};
            var grad_a: Mlp(d_admit, d_hid, 1).Grad = .{};
            const bs: usize = @min(@as(usize, 64), adm_tr.items.len);
            const a_steps = @max(@as(usize, 300), steps);
            for (0..a_steps) |st| {
                grad_a.zero();
                for (0..bs) |_| {
                    const row = &adm_tr.items[rng.below(adm_tr.items.len)];
                    var cache: Mlp(d_admit, d_hid, 1).Cache = undefined;
                    const z = ctrl.admit_mlp.forwardCache(&row.x, &cache)[0];
                    const p = sigmoid(z);
                    const y: f32 = @floatFromInt(row.y);
                    const w_ex: f32 = if (row.is_ctrl == 1) fp_weight * 2.5 else if (row.y == 0) fp_weight else 1.0;
                    var d1 = [1]f32{w_ex * (p - y)};
                    ctrl.admit_mlp.backwardAccum(&cache, &d1, &grad_a);
                }
                adam_a.step(&ctrl.admit_mlp, &grad_a, cosLr(lr, st, a_steps), wd, 1.0 / @as(f32, @floatFromInt(bs)));
            }

            // N43b/N46d: Calibrate `cal_admit_thresh` on validation split maximizing F_1.2 subject to ctrl_fp <= target_fp;
            // if target_fp is infeasible across [0.15, 0.98], fall back to minimizing ctrl_fp (breaking ties by highest F_1.2).
            var best_th: f32 = 0.50;
            var best_fb_ok: f64 = -1.0;
            var best_min_cfp: f64 = 2.0;
            var best_fb_min_fp: f64 = -1.0;
            var best_th_min_fp: f32 = 0.50;
            const beta2_adm: f64 = 1.44; // beta = 1.2
            for (15..99) |ti| {
                const th: f32 = @as(f32, @floatFromInt(ti)) * 0.01;
                var tp: usize = 0;
                var fp: usize = 0;
                var fn_c: usize = 0;
                var c_n: usize = 0;
                var c_fp: usize = 0;
                for (adm_va.items) |row| {
                    const pred = ctrl.predictAdmit(&row.x) >= th;
                    if (row.is_ctrl == 1) {
                        c_n += 1;
                        if (pred) c_fp += 1;
                    }
                    if (row.y == 1) {
                        if (pred) tp += 1 else fn_c += 1;
                    } else if (pred) {
                        fp += 1;
                    }
                }
                const prec = if (tp + fp > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fp)) else 0.0;
                const rec_v = if (tp + fn_c > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fn_c)) else 0.0;
                const fb = if (prec + rec_v > 0.0) (1.0 + beta2_adm) * prec * rec_v / (beta2_adm * prec + rec_v) else 0.0;
                const cfp = if (c_n > 0) @as(f64, @floatFromInt(c_fp)) / @as(f64, @floatFromInt(c_n)) else 0.0;
                if (cfp < best_min_cfp - 1e-6 or (cfp <= best_min_cfp + 1e-6 and fb > best_fb_min_fp)) {
                    best_min_cfp = cfp;
                    best_fb_min_fp = fb;
                    best_th_min_fp = th;
                }
                if (cfp <= @as(f64, target_fp) + 1e-6 and fb > best_fb_ok) {
                    best_fb_ok = fb;
                    best_th = th;
                }
            }
            ctrl.cal_admit_thresh = if (best_fb_ok >= 0.0) best_th else best_th_min_fp;
            // Final val stats at calibrated threshold
            var tp: usize = 0;
            var fp: usize = 0;
            var fn_c: usize = 0;
            var c_n: usize = 0;
            var c_fp: usize = 0;
            for (adm_va.items) |row| {
                const pred = ctrl.predictAdmit(&row.x) >= ctrl.cal_admit_thresh;
                if (row.is_ctrl == 1) {
                    c_n += 1;
                    if (pred) c_fp += 1;
                }
                if (row.y == 1) {
                    if (pred) tp += 1 else fn_c += 1;
                } else if (pred) {
                    fp += 1;
                }
            }
            rep.admit_val_prec = if (tp + fp > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fp)) else 0.0;
            rep.admit_val_rec = if (tp + fn_c > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fn_c)) else 0.0;
            rep.admit_val_f1 = if (rep.admit_val_prec + rep.admit_val_rec > 0) 2.0 * rep.admit_val_prec * rep.admit_val_rec / (rep.admit_val_prec + rep.admit_val_rec) else 0.0;
            rep.admit_val_fp = if (c_n > 0) @as(f64, @floatFromInt(c_fp)) / @as(f64, @floatFromInt(c_n)) else 0.0;
            ctrl.trained_mask |= 1;
        }
    }

    // ---- 2. Head 2 (N43b Balanced Hard-Negative + Listwise Multi-Hop Chaining Policy) ----
    if (ds.hop.items.len >= 4) {
        var tr_h: std.ArrayList(usize) = .empty;
        defer tr_h.deinit(gpa);
        var tr_h_pos: std.ArrayList(usize) = .empty;
        defer tr_h_pos.deinit(gpa);
        var tr_h_neg: std.ArrayList(usize) = .empty;
        defer tr_h_neg.deinit(gpa);
        var va_h: std.ArrayList(usize) = .empty;
        defer va_h.deinit(gpa);
        var norm_h: std.ArrayList([d_hop]f32) = .empty;
        defer norm_h.deinit(gpa);

        for (ds.hop.items, 0..) |rec, idx| {
            if (rec.n_cands == 0) continue;
            if (isValIdx(idx) and ds.hop.items.len >= 12) {
                try va_h.append(gpa, idx);
            } else {
                try tr_h.append(gpa, idx);
                if (rec.gold_idx >= 0) try tr_h_pos.append(gpa, idx) else try tr_h_neg.append(gpa, idx);
                for (0..rec.n_cands) |ci| try norm_h.append(gpa, rec.cands[ci]);
            }
        }
        ctrl.hop_mlp.fitNorm(norm_h.items);
        if (tr_h.items.len > 0) {
            var adam_h: Mlp(d_hop, d_hid, 1).Adam = .{};
            var grad_h: Mlp(d_hop, d_hid, 1).Grad = .{};
            const bs: usize = @min(@as(usize, 64), tr_h.items.len);
            const h_steps = @max(@as(usize, 400), steps);
            for (0..h_steps) |st| {
                grad_h.zero();
                var n_terms: usize = 0;
                for (0..bs) |bi| {
                    // 50/50 balanced sampling between CONTINUE (gold_idx >= 0) and STOP (gold_idx < 0) records
                    const rec_idx: usize = if (tr_h_pos.items.len > 0 and tr_h_neg.items.len > 0)
                        (if ((bi & 1) == 0) tr_h_pos.items[rng.below(tr_h_pos.items.len)] else tr_h_neg.items[rng.below(tr_h_neg.items.len)])
                    else
                        tr_h.items[rng.below(tr_h.items.len)];
                    const rec = &ds.hop.items[rec_idx];
                    if (rec.n_cands == 0) continue;

                    var caches: [max_hop_cands]Mlp(d_hop, d_hid, 1).Cache = undefined;
                    var zs: [max_hop_cands]f32 = undefined;
                    for (0..rec.n_cands) |ci| {
                        zs[ci] = ctrl.hop_mlp.forwardCache(&rec.cands[ci], &caches[ci])[0];
                    }

                    if (rec.gold_idx >= 0 and @as(usize, @intCast(rec.gold_idx)) < rec.n_cands) {
                        const g_i: usize = @intCast(rec.gold_idx);
                        // 1. Positive BCE on gold candidate (weight 1.5)
                        var d_pos = [1]f32{1.5 * (sigmoid(zs[g_i]) - 1.0)};
                        ctrl.hop_mlp.backwardAccum(&caches[g_i], &d_pos, &grad_h);
                        n_terms += 1;

                        // 2. Hard-negative BCE on highest-scoring non-gold candidate + listwise softmax ranking
                        if (rec.n_cands >= 2) {
                            var hard_ni: ?usize = null;
                            var hard_nz: f32 = -1e30;
                            var mx_z: f32 = zs[0];
                            for (0..rec.n_cands) |ci| {
                                if (zs[ci] > mx_z) mx_z = zs[ci];
                                if (ci != g_i and zs[ci] > hard_nz) {
                                    hard_nz = zs[ci];
                                    hard_ni = ci;
                                }
                            }
                            if (hard_ni) |hni| {
                                var d_hn = [1]f32{1.0 * sigmoid(zs[hni])};
                                ctrl.hop_mlp.backwardAccum(&caches[hni], &d_hn, &grad_h);
                                n_terms += 1;
                            }
                            var sum_e: f32 = 0.0;
                            var probs_h: [max_hop_cands]f32 = undefined;
                            for (0..rec.n_cands) |ci| {
                                probs_h[ci] = @exp(std.math.clamp(zs[ci] - mx_z, -30.0, 0.0));
                                sum_e += probs_h[ci];
                            }
                            const inv_s = 1.0 / @max(sum_e, 1e-12);
                            for (0..rec.n_cands) |ci| {
                                const y_r: f32 = if (ci == g_i) 1.0 else 0.0;
                                var d_r = [1]f32{0.5 * (probs_h[ci] * inv_s - y_r)};
                                ctrl.hop_mlp.backwardAccum(&caches[ci], &d_r, &grad_h);
                            }
                            n_terms += 1;
                        }
                    } else {
                        // STOP record: directly align with max-candidate inference by penalizing the hardest candidate!
                        var hard_i: usize = 0;
                        var hard_z: f32 = zs[0];
                        for (1..rec.n_cands) |ci| {
                            if (zs[ci] > hard_z) {
                                hard_z = zs[ci];
                                hard_i = ci;
                            }
                        }
                        var d_stop = [1]f32{1.2 * sigmoid(zs[hard_i])};
                        ctrl.hop_mlp.backwardAccum(&caches[hard_i], &d_stop, &grad_h);
                        n_terms += 1;
                        if (rec.n_cands >= 2) {
                            const r_ci = rng.below(rec.n_cands);
                            if (r_ci != hard_i) {
                                var d_rn = [1]f32{0.3 * sigmoid(zs[r_ci])};
                                ctrl.hop_mlp.backwardAccum(&caches[r_ci], &d_rn, &grad_h);
                                n_terms += 1;
                            }
                        }
                    }
                }
                if (n_terms > 0) {
                    adam_h.step(&ctrl.hop_mlp, &grad_h, cosLr(lr, st, h_steps), wd, 1.0 / @as(f32, @floatFromInt(n_terms)));
                }
            }

            // N43b/N46d: Calibrate `cal_hop_thresh` over [0.25, 0.94] maximizing F_1.2 (high multi-hop recall without 1-hop over-hopping)
            const eval_idxs = if (va_h.items.len > 0) va_h.items else tr_h.items;
            var best_th: f32 = 0.50;
            var best_fb: f64 = -1.0;
            const beta2_hop: f64 = 1.44; // beta = 1.2
            for (25..95) |ti| {
                const th: f32 = @as(f32, @floatFromInt(ti)) * 0.01;
                var tp: usize = 0;
                var fp: usize = 0;
                var fn_c: usize = 0;
                for (eval_idxs) |idx| {
                    const rec = &ds.hop.items[idx];
                    var best_ci: usize = 0;
                    var best_p: f32 = -1.0;
                    for (0..rec.n_cands) |ci| {
                        const p = ctrl.predictHop(&rec.cands[ci]);
                        if (p > best_p) {
                            best_p = p;
                            best_ci = ci;
                        }
                    }
                    const pred_cont = best_p >= th;
                    if (rec.gold_idx >= 0) {
                        if (pred_cont and @as(usize, @intCast(rec.gold_idx)) == best_ci) {
                            tp += 1;
                        } else if (pred_cont) {
                            fp += 1;
                            fn_c += 1;
                        } else {
                            fn_c += 1;
                        }
                    } else if (pred_cont) {
                        fp += 1;
                    }
                }
                const prec = if (tp + fp > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fp)) else 0.0;
                const rec_v = if (tp + fn_c > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fn_c)) else 0.0;
                const fb = if (prec + rec_v > 0.0) (1.0 + beta2_hop) * prec * rec_v / (beta2_hop * prec + rec_v) else 0.0;
                if (fb > best_fb) {
                    best_fb = fb;
                    best_th = th;
                }
            }
            ctrl.cal_hop_thresh = best_th;
            var tp: usize = 0;
            var fp: usize = 0;
            var fn_c: usize = 0;
            for (eval_idxs) |idx| {
                const rec = &ds.hop.items[idx];
                var best_ci: usize = 0;
                var best_p: f32 = -1.0;
                for (0..rec.n_cands) |ci| {
                    const p = ctrl.predictHop(&rec.cands[ci]);
                    if (p > best_p) {
                        best_p = p;
                        best_ci = ci;
                    }
                }
                const pred_cont = best_p >= ctrl.cal_hop_thresh;
                if (rec.gold_idx >= 0) {
                    if (pred_cont and @as(usize, @intCast(rec.gold_idx)) == best_ci) {
                        tp += 1;
                    } else if (pred_cont) {
                        fp += 1;
                        fn_c += 1;
                    } else {
                        fn_c += 1;
                    }
                } else if (pred_cont) {
                    fp += 1;
                }
            }
            rep.hop_val_prec = if (tp + fp > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fp)) else 0.0;
            rep.hop_val_rec = if (tp + fn_c > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fn_c)) else 0.0;
            rep.hop_val_f1 = if (rep.hop_val_prec + rep.hop_val_rec > 0) 2.0 * rep.hop_val_prec * rep.hop_val_rec / (rep.hop_val_prec + rep.hop_val_rec) else 0.0;
            ctrl.trained_mask |= 2;
        }
    }

    // ---- 3. Head 3 (Unified 3-Timescale Probabilistic Mixture `blend_mlp`) ----
    if (ds.blend.items.len >= 4) {
        var tr_b: std.ArrayList(usize) = .empty;
        defer tr_b.deinit(gpa);
        var va_b: std.ArrayList(usize) = .empty;
        defer va_b.deinit(gpa);
        var norm_b: std.ArrayList([d_blend]f32) = .empty;
        defer norm_b.deinit(gpa);

        for (ds.blend.items, 0..) |rec, idx| {
            if (rec.probs.len == 0) continue;
            if (isValIdx(idx) and ds.blend.items.len >= 12) {
                try va_b.append(gpa, idx);
            } else {
                try tr_b.append(gpa, idx);
                try norm_b.append(gpa, rec.feat);
            }
        }
        ctrl.blend_mlp.fitNorm(norm_b.items);

        if (tr_b.items.len > 0) {
            var adam_b: Mlp(d_blend, d_hid, n_blend_paths).Adam = .{};
            var grad_b: Mlp(d_blend, d_hid, n_blend_paths).Grad = .{};
            const bs: usize = @min(@as(usize, 64), tr_b.items.len);
            for (0..steps) |st| {
                grad_b.zero();
                var used: usize = 0;
                for (0..bs) |_| {
                    const rec = &ds.blend.items[tr_b.items[rng.below(tr_b.items.len)]];
                    const avail_full = maskToAvail(rec.avail_mask);
                    // Pass A: native open-book / actual availability (N43b tighter 2e-4 entropy reg for sharper routing)
                    _ = blendStepAccum(&ctrl.blend_mlp, &rec.feat, avail_full, rec.probs, 2e-4, &grad_b);
                    used += 1;
                    // Pass B (25% closed-book dropout augmentation): mask epi/slow_epi and zero episodic features
                    // so ONE blend_mlp masters both open-book 3-timescale AND closed-book (SlowMoE + FastMem + Self-Recall)!
                    if ((avail_full[0] or avail_full[1]) and avail_full[2] and rng.uniform() < 0.25) {
                        var f_cb = rec.feat;
                        f_cb[0] = 0.0; // has_epi
                        f_cb[1] = 0.0; // p_admit
                        f_cb[2] = 0.0; // n_hops_norm
                        f_cb[3] = 0.0; // min_hop_p
                        f_cb[10] = 0.0; // delta_epi_cue
                        f_cb[12] = 0.0; // h_epi_a0
                        f_cb[15] = 0.0; // js_epi_slow_a0
                        var av_cb = avail_full;
                        av_cb[0] = false;
                        av_cb[1] = false;
                        _ = blendStepAccum(&ctrl.blend_mlp, &f_cb, av_cb, rec.probs, 2e-4, &grad_b);
                        used += 1;
                    }
                }
                if (used > 0) {
                    adam_b.step(&ctrl.blend_mlp, &grad_b, cosLr(lr, st, steps), wd, 1.0 / @as(f32, @floatFromInt(used)));
                }
            }

            // Evaluate validation BPB for open-book `ctrl`, closed-book `ctrl_cb`, and each single pathway
            const eval_idxs = if (va_b.items.len > 0) va_b.items else tr_b.items;
            const inv_ln2: f64 = 1.0 / @log(@as(f64, 2.0));
            var b_nll_sum: f64 = 0.0;
            var cb_nll_sum: f64 = 0.0;
            var b_bytes: usize = 0;
            var cb_bytes: usize = 0;
            var p_nll: [n_blend_paths]f64 = @splat(0.0);
            var p_bytes: [n_blend_paths]usize = @splat(0);
            var w_sum: [n_blend_paths]f64 = @splat(0.0);
            for (eval_idxs) |idx| {
                const rec = &ds.blend.items[idx];
                const avail = maskToAvail(rec.avail_mask);
                const w = ctrl.predictBlend(&rec.feat, avail);
                for (0..n_blend_paths) |m| w_sum[m] += w[m];
                const nll = blendStepAccum(&ctrl.blend_mlp, &rec.feat, avail, rec.probs, 0.0, null);
                b_nll_sum += nll * @as(f64, @floatFromInt(rec.probs.len));
                b_bytes += rec.probs.len;

                // Closed-book eval
                if (avail[2]) {
                    var f_cb = rec.feat;
                    f_cb[0] = 0.0;
                    f_cb[1] = 0.0;
                    f_cb[2] = 0.0;
                    f_cb[3] = 0.0;
                    f_cb[10] = 0.0;
                    f_cb[12] = 0.0;
                    f_cb[15] = 0.0;
                    var av_cb = avail;
                    av_cb[0] = false;
                    av_cb[1] = false;
                    const cb_nll = blendStepAccum(&ctrl.blend_mlp, &f_cb, av_cb, rec.probs, 0.0, null);
                    cb_nll_sum += cb_nll * @as(f64, @floatFromInt(rec.probs.len));
                    cb_bytes += rec.probs.len;
                }
                for (rec.probs) |row| {
                    for (0..n_blend_paths) |m| {
                        if (avail[m]) {
                            p_nll[m] -= @log(@as(f64, @max(row[m], 0.0)) + 1e-7);
                            p_bytes[m] += 1;
                        }
                    }
                }
            }
            rep.blend_val_bpb = if (b_bytes > 0) (b_nll_sum / @as(f64, @floatFromInt(b_bytes))) * inv_ln2 else 0.0;
            rep.blend_val_cb_bpb = if (cb_bytes > 0) (cb_nll_sum / @as(f64, @floatFromInt(cb_bytes))) * inv_ln2 else 0.0;
            for (0..n_blend_paths) |m| {
                rep.blend_val_path_bpb[m] = if (p_bytes[m] > 0) (p_nll[m] / @as(f64, @floatFromInt(p_bytes[m]))) * inv_ln2 else 0.0;
                rep.blend_val_mean_w[m] = if (eval_idxs.len > 0) w_sum[m] / @as(f64, @floatFromInt(eval_idxs.len)) else 0.0;
            }
            ctrl.trained_mask |= 4;
        }
    }

    // ---- 4. Head 4 (Online Eviction Consolidation & Adaptive FastMem Release) ----
    if (ds.evict.items.len >= 4) {
        var tr_e: std.ArrayList(usize) = .empty;
        defer tr_e.deinit(gpa);
        var va_e: std.ArrayList(usize) = .empty;
        defer va_e.deinit(gpa);
        var norm_e: std.ArrayList([d_evict]f32) = .empty;
        defer norm_e.deinit(gpa);

        for (ds.evict.items, 0..) |rec, idx| {
            if (isValIdx(idx) and ds.evict.items.len >= 12) {
                try va_e.append(gpa, idx);
            } else {
                try tr_e.append(gpa, idx);
                try norm_e.append(gpa, rec.feat);
            }
        }
        ctrl.evict_mlp.fitNorm(norm_e.items);
        if (tr_e.items.len > 0) {
            var adam_e: Mlp(d_evict, d_hid, 2).Adam = .{};
            var grad_e: Mlp(d_evict, d_hid, 2).Grad = .{};
            const bs: usize = @min(@as(usize, 64), tr_e.items.len);
            const e_steps = @max(@as(usize, 300), steps);
            for (0..e_steps) |st| {
                grad_e.zero();
                for (0..bs) |_| {
                    const rec = &ds.evict.items[tr_e.items[rng.below(tr_e.items.len)]];
                    var cache: Mlp(d_evict, d_hid, 2).Cache = undefined;
                    const o = ctrl.evict_mlp.forwardCache(&rec.feat, &cache);
                    const p_con = sigmoid(o[0]);
                    const y_con: f32 = @floatFromInt(rec.target_consolidate);
                    // Release target mapped to [0, 1] via (target - 0.85) / 0.14
                    const p_rel = sigmoid(o[1]);
                    const y_rel = std.math.clamp((rec.target_release - 0.85) / 0.14, 0.0, 1.0);
                    var d2 = [2]f32{
                        p_con - y_con,
                        2.0 * (p_rel - y_rel) * p_rel * (1.0 - p_rel),
                    };
                    ctrl.evict_mlp.backwardAccum(&cache, &d2, &grad_e);
                }
                adam_e.step(&ctrl.evict_mlp, &grad_e, cosLr(lr, st, e_steps), wd, 1.0 / @as(f32, @floatFromInt(bs)));
            }

            const eval_idxs = if (va_e.items.len > 0) va_e.items else tr_e.items;
            var best_th: f32 = 0.50;
            var best_f1: f64 = -1.0;
            for (20..86) |ti| {
                const th: f32 = @as(f32, @floatFromInt(ti)) * 0.01;
                var tp: usize = 0;
                var fp: usize = 0;
                var fn_c: usize = 0;
                for (eval_idxs) |idx| {
                    const rec = &ds.evict.items[idx];
                    const pred = ctrl.predictEvict(&rec.feat).p_consolidate >= th;
                    if (rec.target_consolidate == 1) {
                        if (pred) tp += 1 else fn_c += 1;
                    } else if (pred) {
                        fp += 1;
                    }
                }
                const prec = if (tp + fp > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fp)) else 0.0;
                const rec_v = if (tp + fn_c > 0) @as(f64, @floatFromInt(tp)) / @as(f64, @floatFromInt(tp + fn_c)) else 0.0;
                const f1 = if (prec + rec_v > 0.0) 2.0 * prec * rec_v / (prec + rec_v) else 0.0;
                if (f1 > best_f1) {
                    best_f1 = f1;
                    best_th = th;
                }
            }
            ctrl.cal_evict_thresh = best_th;
            rep.evict_val_f1 = if (best_f1 >= 0.0) best_f1 else 0.0;
            var sq_err: f64 = 0.0;
            for (eval_idxs) |idx| {
                const rec = &ds.evict.items[idx];
                const d = @as(f64, ctrl.predictEvict(&rec.feat).release_decay - rec.target_release);
                sq_err += d * d;
            }
            rep.evict_val_rel_rmse = if (eval_idxs.len > 0) @sqrt(sq_err / @as(f64, @floatFromInt(eval_idxs.len))) else 0.0;
            ctrl.trained_mask |= 8;
        }
    }

    ctrl_out.* = ctrl;
    return rep;
}

/// CLI entrypoint for `ahlm-bench ctrl-train`.
pub fn runTrain(gpa: std.mem.Allocator, io: Io, o: TrainOptions, log: *Io.Writer) !void {
    const t0 = Io.Clock.awake.now(io);
    var ds = TraceDataset.init(gpa);
    defer ds.deinit();

    var it = std.mem.splitScalar(u8, o.traces, ',');
    var n_files: usize = 0;
    while (it.next()) |raw_p| {
        const p = std.mem.trim(u8, raw_p, " \t\r\n");
        if (p.len == 0) continue;
        try ds.loadFile(io, p);
        n_files += 1;
    }
    if (n_files == 0) return error.InvalidArgument;

    try log.print("ctrl-train: loaded {d} trace file(s) -> rerank={d} hop={d} blend={d} evict={d} (params={d}, fp_w={d:.2}, target_fp={d:.2})\n", .{
        n_files, ds.rerank.items.len, ds.hop.items.len, ds.blend.items.len, ds.evict.items.len, MemController.paramCount(), o.fp_weight, o.target_fp,
    });
    try log.flush();

    var ctrl: MemController = undefined;
    const rep = try trainFromTraces(gpa, &ds, o.steps, o.lr, o.wd, o.fp_weight, o.target_fp, o.seed, &ctrl);

    try Io.Dir.cwd().createDirPath(io, o.out_dir);
    const bin_path = try std.fmt.allocPrint(gpa, "{s}/controller.bin", .{o.out_dir});
    defer gpa.free(bin_path);
    try ctrl.save(io, bin_path);

    const dt_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
    try log.print("ctrl-train done in {d:.2}s -> {s} (trained_mask=0x{x})\n", .{ dt_s, bin_path, ctrl.trained_mask });
    if ((ctrl.trained_mask & 1) != 0) {
        try log.print("  Head 1 (Rerank+Admit): top1={d:.2}%  admit_th={d:.2}  val F1={d:.3} (P={d:.2}% R={d:.2}% ctrl_FP={d:.2}%)\n", .{
            rep.rerank_val_top1 * 100.0, ctrl.cal_admit_thresh, rep.admit_val_f1, rep.admit_val_prec * 100.0, rep.admit_val_rec * 100.0, rep.admit_val_fp * 100.0,
        });
    }
    if ((ctrl.trained_mask & 2) != 0) {
        try log.print("  Head 2 (Multi-Hop):    hop_th={d:.2}  val F1={d:.3} (P={d:.2}% R={d:.2}%)\n", .{
            ctrl.cal_hop_thresh, rep.hop_val_f1, rep.hop_val_prec * 100.0, rep.hop_val_rec * 100.0,
        });
    }
    if ((ctrl.trained_mask & 4) != 0) {
        try log.print("  Head 3 (3-Timescale):  val ctrl={d:.4} bpb  ctrl_cb={d:.4} bpb  [epi={d:.4} slow_epi={d:.4} slow={d:.4} fast={d:.4} sr={d:.4}]  mean_w=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}]\n", .{
            rep.blend_val_bpb,
            rep.blend_val_cb_bpb,
            rep.blend_val_path_bpb[0],
            rep.blend_val_path_bpb[1],
            rep.blend_val_path_bpb[2],
            rep.blend_val_path_bpb[3],
            rep.blend_val_path_bpb[4],
            rep.blend_val_mean_w[0],
            rep.blend_val_mean_w[1],
            rep.blend_val_mean_w[2],
            rep.blend_val_mean_w[3],
            rep.blend_val_mean_w[4],
        });
    }
    if ((ctrl.trained_mask & 8) != 0) {
        try log.print("  Head 4 (Evict+Rel):    evict_th={d:.2}  val F1={d:.3}  release_rmse={d:.4}\n", .{
            ctrl.cal_evict_thresh, rep.evict_val_f1, rep.evict_val_rel_rmse,
        });
    }
    try log.flush();

    // Save summary.json
    const sum_path = try std.fmt.allocPrint(gpa, "{s}/summary.json", .{o.out_dir});
    defer gpa.free(sum_path);
    var sf = try Io.Dir.cwd().createFile(io, sum_path, .{});
    defer sf.close(io);
    var sbuf: [1 << 14]u8 = undefined;
    var sfw = sf.writer(io, &sbuf);
    var j: Json = .{ .w = &sfw.interface };
    try j.beginObject();
    try j.fieldInt("params", MemController.paramCount());
    try j.fieldInt("trained_mask", ctrl.trained_mask);
    try j.fieldFloat("wall_s", dt_s);
    try j.fieldInt("n_rerank", rep.n_rerank);
    try j.fieldInt("n_hop", rep.n_hop);
    try j.fieldInt("n_blend", rep.n_blend);
    try j.fieldInt("n_evict", rep.n_evict);
    try j.fieldFloat("cal_admit_thresh", ctrl.cal_admit_thresh);
    try j.fieldFloat("cal_hop_thresh", ctrl.cal_hop_thresh);
    try j.fieldFloat("cal_evict_thresh", ctrl.cal_evict_thresh);
    try j.fieldFloat("rerank_val_top1", rep.rerank_val_top1);
    try j.fieldFloat("admit_val_f1", rep.admit_val_f1);
    try j.fieldFloat("admit_val_prec", rep.admit_val_prec);
    try j.fieldFloat("admit_val_rec", rep.admit_val_rec);
    try j.fieldFloat("admit_val_fp", rep.admit_val_fp);
    try j.fieldFloat("hop_val_f1", rep.hop_val_f1);
    try j.fieldFloat("hop_val_prec", rep.hop_val_prec);
    try j.fieldFloat("hop_val_rec", rep.hop_val_rec);
    try j.fieldFloat("blend_val_bpb", rep.blend_val_bpb);
    try j.fieldFloat("blend_val_cb_bpb", rep.blend_val_cb_bpb);
    try j.fieldFloat("blend_val_epi_bpb", rep.blend_val_path_bpb[0]);
    try j.fieldFloat("blend_val_slow_epi_bpb", rep.blend_val_path_bpb[1]);
    try j.fieldFloat("blend_val_slow_bpb", rep.blend_val_path_bpb[2]);
    try j.fieldFloat("blend_val_fast_bpb", rep.blend_val_path_bpb[3]);
    try j.fieldFloat("blend_val_sr_bpb", rep.blend_val_path_bpb[4]);
    try j.fieldFloat("evict_val_f1", rep.evict_val_f1);
    try j.fieldFloat("evict_val_rel_rmse", rep.evict_val_rel_rmse);
    try j.endObject();
    try sfw.interface.writeAll("\n");
    try sfw.interface.flush();
}

// ============================================================================
// Unit Tests
// ============================================================================

test "controller N43: finite-difference gradient check for exact blend NLL MLP" {
    var net = Mlp(d_blend, d_hid, n_blend_paths).initRandom(42);
    var feat: [d_blend]f32 = undefined;
    for (0..d_blend) |i| feat[i] = @as(f32, @floatFromInt(i)) * 0.13 - 0.5;
    const avail = [n_blend_paths]bool{ true, true, true, false, true };
    const probs = [_][n_blend_paths]f32{
        .{ 0.70, 0.55, 0.15, 0.00, 0.25 },
        .{ 0.10, 0.45, 0.60, 0.00, 0.50 },
        .{ 0.40, 0.40, 0.20, 0.00, 0.35 },
    };
    var g: Mlp(d_blend, d_hid, n_blend_paths).Grad = .{};
    _ = blendStepAccum(&net, &feat, avail, &probs, 1e-3, &g);

    const eps: f32 = 1e-3;
    // Check spot gradients across w1, b1, w2, b2
    const check_w2_idx = [_]usize{ 0, 7, 33, 99, 159 };
    for (check_w2_idx) |idx| {
        const orig = net.w2[idx];
        net.w2[idx] = orig + eps;
        const lp = blendStepAccum(&net, &feat, avail, &probs, 0.0, null);
        // Include entropy term in numeric check
        const wp = maskedSoftmax(net.forward(&feat), avail);
        var hp: f64 = 0.0;
        for (0..n_blend_paths) |m| if (avail[m] and wp[m] > 1e-7) {
            hp += @as(f64, wp[m]) * @log(@as(f64, wp[m]));
        };
        net.w2[idx] = orig - eps;
        const lm = blendStepAccum(&net, &feat, avail, &probs, 0.0, null);
        const wm = maskedSoftmax(net.forward(&feat), avail);
        var hm: f64 = 0.0;
        for (0..n_blend_paths) |m| if (avail[m] and wm[m] > 1e-7) {
            hm += @as(f64, wm[m]) * @log(@as(f64, wm[m]));
        };
        net.w2[idx] = orig;
        const num = ((lp + 1e-3 * hp) - (lm + 1e-3 * hm)) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(num, @as(f64, g.w2[idx]), 2e-3);
    }
    const check_w1_idx = [_]usize{ 0, 17, 128, 300, 511 };
    for (check_w1_idx) |idx| {
        const orig = net.w1[idx];
        net.w1[idx] = orig + eps;
        const lp = blendStepAccum(&net, &feat, avail, &probs, 0.0, null);
        const wp = maskedSoftmax(net.forward(&feat), avail);
        var hp: f64 = 0.0;
        for (0..n_blend_paths) |m| if (avail[m] and wp[m] > 1e-7) {
            hp += @as(f64, wp[m]) * @log(@as(f64, wp[m]));
        };
        net.w1[idx] = orig - eps;
        const lm = blendStepAccum(&net, &feat, avail, &probs, 0.0, null);
        const wm = maskedSoftmax(net.forward(&feat), avail);
        var hm: f64 = 0.0;
        for (0..n_blend_paths) |m| if (avail[m] and wm[m] > 1e-7) {
            hm += @as(f64, wm[m]) * @log(@as(f64, wm[m]));
        };
        net.w1[idx] = orig;
        const num = ((lp + 1e-3 * hp) - (lm + 1e-3 * hm)) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(num, @as(f64, g.w1[idx]), 2e-3);
    }
}

test "controller N43: end-to-end 4-head training, beat-single-pathway blend, and binary round-trip" {
    const gpa = std.testing.allocator;
    var rng = Rng.init(2026);
    var ds = TraceDataset.init(gpa);
    defer ds.deinit();

    // Generate synthetic records across all 4 heads
    for (0..120) |i| {
        const is_ctrl = (i % 4 == 0);
        var rr: RerankAdmitRec = .{
            .n_cands = 4,
            .gold_idx = if (is_ctrl) -1 else 1,
            .is_ctrl = if (is_ctrl) 1 else 0,
            .dual_agree_top = if (is_ctrl) 0.0 else 1.0,
            .cands = @splat(@splat(0.0)),
            .cand_dual = @splat(0.0),
        };
        for (0..4) |ci| {
            const is_g = (!is_ctrl and ci == 1);
            rr.cands[ci][0] = if (is_g) 0.72 else @floatCast(0.25 + 0.1 * rng.uniform());
            rr.cands[ci][1] = if (is_g) 0.75 else @floatCast(0.25 + 0.1 * rng.uniform());
            rr.cands[ci][2] = if (is_g) 6.5 else @floatCast(1.2 + 0.8 * rng.uniform());
            rr.cands[ci][3] = if (is_g) 7.0 else @floatCast(1.0 + 0.8 * rng.uniform());
            rr.cands[ci][4] = if (is_g) 3.0 else 0.3;
            rr.cands[ci][5] = if (is_g) 3.2 else 0.3;
            rr.cands[ci][6] = if (is_g) 0.85 else 0.2;
            rr.cands[ci][7] = if (is_g) 1.6 else 0.1;
            rr.cands[ci][8] = 1.0;
            rr.cands[ci][9] = 1.0;
            rr.cand_dual[ci] = if (is_g) 1.0 else 0.0;
        }
        try ds.rerank.append(gpa, rr);

        // Hop record: even = continue on cand 0, odd = stop
        const should_cont = (i % 2 == 0);
        var hr: HopRec = .{
            .n_cands = 3,
            .gold_idx = if (should_cont) 0 else -1,
            .hop_idx = 1,
            .cands = @splat(@splat(0.0)),
        };
        for (0..3) |ci| {
            const is_g = (should_cont and ci == 0);
            hr.cands[ci][0] = 0.33;
            hr.cands[ci][1] = if (is_g) 1.0 else 0.0;
            hr.cands[ci][5] = if (is_g) 0.6 else 0.05;
            hr.cands[ci][10] = if (is_g) 5.5 else 1.0;
            hr.cands[ci][11] = if (is_g) 5.8 else 1.1;
        }
        try ds.hop.append(gpa, hr);

        // Blend record: half where epi is sharp & accurate, half where slow_sr/slow is sharp & epi is noisy
        const epi_good = (i % 2 == 0);
        var bf: [d_blend]f32 = @splat(0.0);
        bf[0] = 1.0; // has_epi
        bf[1] = if (epi_good) 0.95 else 0.30; // p_admit
        bf[4] = 1.0; // has_fast
        bf[5] = 1.0; // has_sr
        bf[6] = if (epi_good) 0.05 else 0.65; // sr_mem_lift
        bf[11] = if (epi_good) 3.5 else 0.8; // h_slow_a0
        bf[12] = if (epi_good) 0.4 else 4.2; // h_epi_a0
        bf[14] = if (epi_good) 3.8 else 0.4; // h_sr_a0
        const probs = try gpa.alloc([n_blend_paths]f32, 4);
        for (0..4) |bi| {
            probs[bi] = if (epi_good)
                .{ 0.85, 0.70, 0.10, 0.12, 0.10 }
            else
                .{ 0.05, 0.08, 0.45, 0.35, 0.88 };
        }
        try ds.blend.append(gpa, .{ .feat = bf, .avail_mask = 0x1F, .probs = probs });

        // Evict record: high surp_slow & low kl -> consolidate + slower release; low surp -> skip + faster release
        const high_surp = (i % 2 == 0);
        var ef: [d_evict]f32 = @splat(0.0);
        ef[0] = if (high_surp) 3.2 else 0.9;
        ef[1] = if (high_surp) 1.8 else 0.5;
        ef[2] = 3.3;
        ef[3] = ef[2] - ef[0];
        ef[4] = ef[0] / ef[2];
        ef[9] = if (high_surp) 0.6 else 1.8;
        try ds.evict.append(gpa, .{
            .feat = ef,
            .surp_before = ef[0],
            .surp_after = if (high_surp) 1.9 else 0.85,
            .target_consolidate = if (high_surp) 1 else 0,
            .target_release = if (high_surp) 0.96 else 0.89,
        });
    }

    var ctrl: MemController = undefined;
    const rep = try trainFromTraces(gpa, &ds, 250, 5e-3, 1e-3, 1.5, 0.08, 7, &ctrl);
    try std.testing.expectEqual(@as(u32, 0xF), ctrl.trained_mask);
    try std.testing.expect(rep.rerank_val_top1 >= 0.95);
    try std.testing.expect(rep.admit_val_f1 >= 0.90);
    try std.testing.expect(rep.admit_val_fp <= 0.08);
    try std.testing.expect(rep.hop_val_f1 >= 0.90);
    // Learned blend must strictly beat every individual pathway on val BPB!
    for (0..n_blend_paths) |m| {
        try std.testing.expect(rep.blend_val_bpb < rep.blend_val_path_bpb[m] - 0.15);
    }
    try std.testing.expect(rep.evict_val_f1 >= 0.90);
    try std.testing.expect(rep.evict_val_rel_rmse < 0.03);

    // Binary save/load round-trip (controller.bin + trace.bin)
    var threaded = Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const tmp_ctrl = "temp/test_n43_ctrl.bin";
    const tmp_trace = "temp/test_n43_trace.bin";
    defer Io.Dir.cwd().deleteFile(io, tmp_ctrl) catch {};
    defer Io.Dir.cwd().deleteFile(io, tmp_trace) catch {};

    try ctrl.save(io, tmp_ctrl);
    const loaded = try MemController.load(gpa, io, tmp_ctrl);
    try std.testing.expectEqual(ctrl.trained_mask, loaded.trained_mask);
    try std.testing.expectEqual(ctrl.cal_admit_thresh, loaded.cal_admit_thresh);
    try std.testing.expectEqual(ctrl.cal_hop_thresh, loaded.cal_hop_thresh);
    try std.testing.expectEqual(ctrl.cal_evict_thresh, loaded.cal_evict_thresh);
    try std.testing.expectEqualSlices(f32, &ctrl.blend_mlp.w2, &loaded.blend_mlp.w2);

    var tw = try TraceWriter.init(gpa);
    defer tw.deinit();
    try tw.writeRerankAdmit(&ds.rerank.items[0]);
    try tw.writeHop(&ds.hop.items[0]);
    try tw.writeBlend(&ds.blend.items[0].feat, ds.blend.items[0].avail_mask, ds.blend.items[0].probs);
    try tw.writeEvict(&ds.evict.items[0]);
    try tw.save(io, tmp_trace);

    var ds2 = TraceDataset.init(gpa);
    defer ds2.deinit();
    try ds2.loadFile(io, tmp_trace);
    try std.testing.expectEqual(@as(usize, 1), ds2.rerank.items.len);
    try std.testing.expectEqual(@as(usize, 1), ds2.hop.items.len);
    try std.testing.expectEqual(@as(usize, 1), ds2.blend.items.len);
    try std.testing.expectEqual(@as(usize, 1), ds2.evict.items.len);
    try std.testing.expectEqual(ds.blend.items[0].probs[0][0], ds2.blend.items[0].probs[0][0]);
}

test "controller N46d: infeasible target_fp falls back to FP-minimizing threshold instead of unconstrained F1" {
    const gpa = std.testing.allocator;
    var rng = Rng.init(4604);
    var ds = TraceDataset.init(gpa);
    defer ds.deinit();

    // Construct noisy controls that partially overlap positives so target_fp=0.0 is infeasible,
    // verifying the N46d fallback picks a high FP-minimizing threshold rather than dumping at 0.15.
    for (0..200) |i| {
        const is_ctrl = (i % 5 == 0);
        const hard_ctrl = is_ctrl and (i % 10 == 0);
        var rr: RerankAdmitRec = .{
            .n_cands = 3,
            .gold_idx = if (is_ctrl) -1 else 0,
            .is_ctrl = if (is_ctrl) 1 else 0,
            .dual_agree_top = if (is_ctrl and !hard_ctrl) 0.0 else 1.0,
            .cands = @splat(@splat(0.0)),
            .cand_dual = @splat(0.0),
        };
        for (0..3) |ci| {
            const hi = ((!is_ctrl or hard_ctrl) and ci == 0);
            rr.cands[ci][0] = if (hi) @floatCast(0.70 + 0.08 * rng.uniform()) else @floatCast(0.30 + 0.1 * rng.uniform());
            rr.cands[ci][2] = if (hi) @floatCast(4.5 + 1.0 * rng.uniform()) else @floatCast(1.0 + 0.5 * rng.uniform());
            rr.cand_dual[ci] = if (hi) 1.0 else 0.0;
        }
        try ds.rerank.append(gpa, rr);
    }

    var ctrl: MemController = undefined;
    const rep = try trainFromTraces(gpa, &ds, 200, 5e-3, 1e-3, 1.5, 0.0, 9, &ctrl);
    try std.testing.expect(ctrl.cal_admit_thresh >= 0.40);
    try std.testing.expect(rep.admit_val_fp <= 0.55);
}
