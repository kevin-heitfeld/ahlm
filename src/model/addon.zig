//! N22 Zero-Initialized Prototype-Routed Additive LoRA-MoE Domain Bank (`AddonMoE`).
//!
//! Attaches an online-only bank of `M` zero-initialized residual FFN experts `(A_m, B_m)`
//! in parallel with `SlowMoE` inside each `main_hi` layer (requiring ZERO changes to `θ_0`):
//!   y_addon(t) = g(t) * B_{l, m(t)} @ GELU(A_{l, m(t)} @ h2_t)
//!   m(t) = argmax_{m < n_claimed} cos(s_topic(t), k_{l, m})
//!   g(t) = clamp((cos - gate_lo) / (gate_hi - gate_lo), 0, 1)
//!
//! Key guarantees:
//!   1. `B_{l,m} = 0` and `n_claimed = 0` at init -> identically 0.0000 perturbation to `θ_0`.
//!   2. Task-free novelty-triggered allocation: when a live document's causal topic vector `s_doc`
//!      has max cosine `< nov_thresh` against all claimed prototypes, a brand-new untouched slot
//!      `m* = n_claimed` is claimed across all `main_hi` layers.
//!   3. Strict zero-gradient isolation: inactive slots receive identically `0.0` gradient in
//!      `addon_ffn_bwd` and are skipped by `addon_adamw_sparse` -> zero overwriting of prior domains.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const ops = @import("ops.zig");
const Rng = @import("../core/rng.zig").Rng;
const Device = gpu.Device;
const Buf = ops.Buf;
const IBuf = ops.IBuf;
const grid1 = ops.grid1;
const ci = ops.ci;

const file_magic = "AHLA01\x00\x00";

pub const AddonConfig = struct {
    /// Maximum additive domain experts per `main_hi` layer (0 = disabled, 1..32).
    experts: u32 = 0,
    /// Bottleneck FFN hidden width per additive expert (multiple of 4, e.g. 64).
    rank: u32 = 64,
    /// Cosine similarity threshold below which a live doc claims a new untouched slot.
    nov_thresh: f32 = 0.72,
    /// Smooth confidence gate lower bound (cos <= gate_lo -> gate = 0, zero activation!).
    gate_lo: f32 = 0.55,
    /// Smooth confidence gate upper bound (cos >= gate_hi -> gate = 1).
    gate_hi: f32 = 0.75,
    /// Prototype EMA rate while slot is young (`slot_uses <= 32`).
    proto_ema: f32 = 0.05,
    /// L_inf clip around initialization `(A0, B0=0)` (0 = off).
    clip: f32 = 0.05,
    /// LR multiplier relative to `online --lr` (default 4.0 because additive experts start from B=0).
    lr_scale: f32 = 4.0,

    pub fn enabled(c: AddonConfig) bool {
        return c.experts > 0;
    }

    pub fn validate(c: AddonConfig) error{InvalidConfig}!void {
        if (c.experts == 0) return;
        const ok = c.experts <= 32 and c.rank >= 4 and c.rank <= 256 and c.rank % 4 == 0 and
            c.nov_thresh > 0.0 and c.nov_thresh <= 1.0 and
            c.gate_lo >= 0.0 and c.gate_hi > c.gate_lo and c.gate_hi <= 1.0 and
            c.proto_ema >= 0.0 and c.proto_ema <= 1.0 and c.clip >= 0.0 and c.lr_scale > 0.0;
        if (!ok) return error.InvalidConfig;
    }
};

const LayerAddon = struct {
    protos: Buf, // [M, d] (unit-normalized on GPU)
    A: Buf, // [M * r * d]
    A0: Buf, // [M * r * d] (initial A for L_inf clip)
    B: Buf, // [M * d * r] (initialized to 0)
    B0: Buf, // [M * d * r] (zeros)
    gA: Buf,
    gB: Buf,
    mA: Buf,
    vA: Buf,
    mB: Buf,
    vB: Buf,
    slot_idx: IBuf, // [max_n]
    gate: Buf, // [max_n]
    a_buf: Buf, // [max_n * r]
    u_buf: Buf, // [max_n * r]
};

fn randNormal(r: *Rng) f64 {
    const u = @max(1e-12, r.uniform());
    const v = r.uniform();
    return @sqrt(-2.0 * @log(u)) * @cos(2.0 * std.math.pi * v);
}

fn normalizeVec(v: []f32) bool {
    var nsq: f64 = 0;
    for (v) |x| nsq += @as(f64, x) * @as(f64, x);
    if (nsq <= 1e-12) return false;
    const inv: f32 = @floatCast(1.0 / @sqrt(nsq));
    for (v) |*x| x.* *= inv;
    return true;
}

pub const AddonMoE = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    c: AddonConfig,
    n_layers: usize,
    d: usize,
    max_n: usize,
    arena: ops.DevArena,
    layers: []LayerAddon,
    scalar: Buf, // [1] for grad norm
    // Host prototype metadata (synchronized across all layers by slot index)
    n_claimed: usize = 0,
    protos_h: [][]f32, // [L][M * d]
    slot_uses: []u32, // [M]
    step: usize = 0,
    /// Toggle to temporarily bypass AddonMoE during θ_0 scoring / embedding extraction.
    active: bool = true,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, c: AddonConfig, n_layers: usize, d: usize, max_n: usize, seed: u64) !AddonMoE {
        try c.validate();
        const M: usize = c.experts;
        const r: usize = c.rank;
        const dr: usize = d * r;
        const mdr: usize = M * dr;

        var arena: ops.DevArena = .{ .gpa = gpa, .dev = dev };
        errdefer arena.deinit();

        const layers = try gpa.alloc(LayerAddon, n_layers);
        errdefer gpa.free(layers);
        const protos_h = try gpa.alloc([]f32, n_layers);
        errdefer gpa.free(protos_h);
        var alloc_p: usize = 0;
        errdefer {
            for (0..alloc_p) |l| gpa.free(protos_h[l]);
        }
        const slot_uses = try gpa.alloc(u32, M);
        errdefer gpa.free(slot_uses);
        @memset(slot_uses, 0);

        const init_a = try gpa.alloc(f32, mdr);
        defer gpa.free(init_a);
        const zeros = try gpa.alloc(f32, mdr);
        defer gpa.free(zeros);
        @memset(zeros, 0);

        var rng = Rng.init(seed ^ 0xADD0_4E22_0001);
        const a_std: f32 = @floatCast(@sqrt(2.0 / @as(f64, @floatFromInt(d))) * 0.25);

        for (0..n_layers) |l| {
            protos_h[l] = try gpa.alloc(f32, M * d);
            alloc_p = l + 1;
            @memset(protos_h[l], 0);
            for (init_a) |*x| x.* = @as(f32, @floatCast(randNormal(&rng))) * a_std;

            const la: LayerAddon = .{
                .protos = try arena.f32s(M * d),
                .A = try arena.f32s(mdr),
                .A0 = try arena.f32s(mdr),
                .B = try arena.f32s(mdr),
                .B0 = try arena.f32s(mdr),
                .gA = try arena.f32s(mdr),
                .gB = try arena.f32s(mdr),
                .mA = try arena.f32s(mdr),
                .vA = try arena.f32s(mdr),
                .mB = try arena.f32s(mdr),
                .vB = try arena.f32s(mdr),
                .slot_idx = try arena.i32s(max_n),
                .gate = try arena.f32s(max_n),
                .a_buf = try arena.f32s(max_n * r),
                .u_buf = try arena.f32s(max_n * r),
            };
            try dev.zero(f32, la.protos);
            try dev.upload(f32, la.A, init_a);
            try dev.upload(f32, la.A0, init_a);
            try dev.upload(f32, la.B, zeros);
            try dev.upload(f32, la.B0, zeros);
            try dev.zero(f32, la.gA);
            try dev.zero(f32, la.gB);
            try dev.zero(f32, la.mA);
            try dev.zero(f32, la.vA);
            try dev.zero(f32, la.mB);
            try dev.zero(f32, la.vB);
            layers[l] = la;
        }

        const scalar = try arena.f32s(1);
        return .{
            .gpa = gpa,
            .dev = dev,
            .c = c,
            .n_layers = n_layers,
            .d = d,
            .max_n = max_n,
            .arena = arena,
            .layers = layers,
            .scalar = scalar,
            .protos_h = protos_h,
            .slot_uses = slot_uses,
        };
    }

    pub fn deinit(self: *AddonMoE) void {
        for (self.protos_h) |p| self.gpa.free(p);
        self.gpa.free(self.protos_h);
        self.gpa.free(self.slot_uses);
        self.gpa.free(self.layers);
        self.arena.deinit();
    }

    pub fn paramCount(self: *const AddonMoE) usize {
        return self.n_layers * @as(usize, self.c.experts) * 2 * self.d * @as(usize, self.c.rank);
    }

    /// Observe per-layer document topic vectors `doc_topics[l][0..d]` (unit-normalized or raw):
    /// if `max_cos < nov_thresh` (measured on layer 0) and free slots remain, claim a brand-new
    /// untouched slot `m* = n_claimed`; otherwise gently EMA-update the winning prototype while young.
    /// Returns the assigned slot index and cosine similarity (0 if newly claimed).
    pub fn observeAndMaybeClaim(self: *AddonMoE, doc_topics: []const []const f32) !struct { slot: usize, cos: f32, claimed_new: bool } {
        std.debug.assert(doc_topics.len == self.n_layers);
        const d = self.d;
        const M: usize = self.c.experts;
        var norm_buf: [1024]f32 = undefined;
        std.debug.assert(d <= norm_buf.len);
        const t0 = norm_buf[0..d];
        @memcpy(t0, doc_topics[0]);
        if (!normalizeVec(t0)) return .{ .slot = 0, .cos = 0, .claimed_new = false };

        var best_m: usize = 0;
        var best_cos: f32 = -2.0;
        for (0..self.n_claimed) |m| {
            const p = self.protos_h[0][m * d ..][0..d];
            var dot: f32 = 0;
            for (0..d) |c| dot += t0[c] * p[c];
            if (dot > best_cos) {
                best_cos = dot;
                best_m = m;
            }
        }

        if (self.n_claimed == 0 or (best_cos < self.c.nov_thresh and self.n_claimed < M)) {
            const m_new = self.n_claimed;
            self.n_claimed += 1;
            self.slot_uses[m_new] = 1;
            for (0..self.n_layers) |l| {
                const dst = self.protos_h[l][m_new * d ..][0..d];
                @memcpy(dst, doc_topics[l]);
                _ = normalizeVec(dst);
                try self.dev.upload(f32, self.layers[l].protos.slice(m_new * d, d), dst);
            }
            return .{ .slot = m_new, .cos = best_cos, .claimed_new = true };
        }

        self.slot_uses[best_m] += 1;
        if (self.slot_uses[best_m] <= 32 and self.c.proto_ema > 0.0) {
            const a = self.c.proto_ema;
            const om = 1.0 - a;
            for (0..self.n_layers) |l| {
                var tl: [1024]f32 = undefined;
                const tv = tl[0..d];
                @memcpy(tv, doc_topics[l]);
                if (normalizeVec(tv)) {
                    const dst = self.protos_h[l][best_m * d ..][0..d];
                    for (0..d) |c| dst[c] = om * dst[c] + a * tv[c];
                    _ = normalizeVec(dst);
                    try self.dev.upload(f32, self.layers[l].protos.slice(best_m * d, d), dst);
                }
            }
        }
        return .{ .slot = best_m, .cos = best_cos, .claimed_new = false };
    }

    pub fn forwardLayer(
        self: *AddonMoE,
        l: usize,
        k: *const ops.Kernels,
        s_topic: Buf,
        h2: Buf,
        x_out: Buf,
        N: usize,
        ccount_ptr: u64,
        doc_tc: usize,
        save_acts: bool,
    ) !void {
        if (!self.active or self.n_claimed == 0 or N == 0) return;
        const la = &self.layers[l];
        const d = self.d;
        const r: usize = self.c.rank;
        const inv_span: f32 = 1.0 / @max(@as(f32, 1e-4), self.c.gate_hi - self.c.gate_lo);
        try self.dev.launch(k.addon_route_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
            s_topic.ptr, la.protos.ptr, la.slot_idx.ptr, la.gate.ptr,
            ci(N),       ci(d),         ci(self.n_claimed), self.c.gate_lo,
            inv_span,    ccount_ptr,    ci(doc_tc),
        });
        const sh_bytes: u32 = @intCast((d + r) * @sizeOf(f32));
        const a_ptr: u64 = if (save_acts) la.a_buf.ptr else 0;
        const u_ptr: u64 = if (save_acts) la.u_buf.ptr else 0;
        try self.dev.launch(k.addon_ffn_fwd, .{ @intCast(N), 1, 1 }, .{ 128, 1, 1 }, sh_bytes, .{
            h2.ptr, la.A.ptr, la.B.ptr, la.slot_idx.ptr, la.gate.ptr,
            a_ptr,  u_ptr,    x_out.ptr, ci(N),          ci(d),
            ci(r),
        });
    }

    pub fn backwardLayer(
        self: *AddonMoE,
        l: usize,
        k: *const ops.Kernels,
        h2: Buf,
        dx_out: Buf,
        dh2: Buf,
        N: usize,
    ) !void {
        if (!self.active or self.n_claimed == 0 or N == 0) return;
        const la = &self.layers[l];
        const d = self.d;
        const r: usize = self.c.rank;
        const sh_bytes: u32 = @intCast((2 * d + 2 * r) * @sizeOf(f32));
        try self.dev.launch(k.addon_ffn_bwd, .{ @intCast(N), 1, 1 }, .{ 128, 1, 1 }, sh_bytes, .{
            h2.ptr,      la.A.ptr,  la.B.ptr, la.slot_idx.ptr, la.gate.ptr,
            la.a_buf.ptr, la.u_buf.ptr, dx_out.ptr, dh2.ptr,   la.gA.ptr,
            la.gB.ptr,   ci(N),     ci(d),    ci(r),
        });
    }

    pub fn zeroGrads(self: *AddonMoE) !void {
        for (self.layers) |la| {
            try self.dev.zero(f32, la.gA);
            try self.dev.zero(f32, la.gB);
        }
    }

    pub fn optimizerStep(self: *AddonMoE, k: *const ops.Kernels, hp: ops.AdamW) !void {
        if (!self.active or self.n_claimed == 0) return;
        self.step += 1;
        const s: f32 = @floatFromInt(self.step);
        const bc1 = 1.0 - std.math.pow(f32, hp.beta1, s);
        const bc2 = 1.0 - std.math.pow(f32, hp.beta2, s);
        const eff_lr: f32 = hp.lr * self.c.lr_scale;
        const n_elem: usize = @as(usize, self.c.experts) * self.d * @as(usize, self.c.rank);

        try self.dev.zero(f32, self.scalar);
        for (self.layers) |la| {
            try self.dev.launch(k.sumsq, .{ self.dev.sm_count * 2, 1, 1 }, .{ 256, 1, 1 }, 0, .{ la.gA.ptr, @as(i64, @intCast(n_elem)), self.scalar.ptr });
            try self.dev.launch(k.sumsq, .{ self.dev.sm_count * 2, 1, 1 }, .{ 256, 1, 1 }, 0, .{ la.gB.ptr, @as(i64, @intCast(n_elem)), self.scalar.ptr });
        }
        for (self.layers) |la| {
            try self.dev.launch(k.addon_adamw_sparse, grid1(n_elem, 256), .{ 256, 1, 1 }, 0, .{
                la.A.ptr, la.A0.ptr, la.gA.ptr, la.mA.ptr, la.vA.ptr, self.scalar.ptr,
                @as(i64, @intCast(n_elem)), eff_lr, hp.beta1, hp.beta2, hp.eps, hp.weight_decay,
                bc1, bc2, hp.clip, self.c.clip,
            });
            try self.dev.launch(k.addon_adamw_sparse, grid1(n_elem, 256), .{ 256, 1, 1 }, 0, .{
                la.B.ptr, la.B0.ptr, la.gB.ptr, la.mB.ptr, la.vB.ptr, self.scalar.ptr,
                @as(i64, @intCast(n_elem)), eff_lr, hp.beta1, hp.beta2, hp.eps, hp.weight_decay,
                bc1, bc2, hp.clip, self.c.clip,
            });
        }
    }

    pub fn save(self: *const AddonMoE, io: Io, dir: Io.Dir, filename: []const u8) !void {
        var f = try dir.createFile(io, filename, .{});
        defer f.close(io);
        var buf: [1 << 15]u8 = undefined;
        var fw = f.writer(io, &buf);
        const w = &fw.interface;
        try w.writeAll(file_magic);
        var hdr: [32]u8 = @splat(0);
        std.mem.writeInt(u32, hdr[0..4], @intCast(self.n_layers), .little);
        std.mem.writeInt(u32, hdr[4..8], self.c.experts, .little);
        std.mem.writeInt(u32, hdr[8..12], @intCast(self.d), .little);
        std.mem.writeInt(u32, hdr[12..16], self.c.rank, .little);
        std.mem.writeInt(u32, hdr[16..20], @intCast(self.n_claimed), .little);
        std.mem.writeInt(u32, hdr[20..24], @bitCast(self.c.gate_lo), .little);
        std.mem.writeInt(u32, hdr[24..28], @bitCast(self.c.gate_hi), .little);
        std.mem.writeInt(u32, hdr[28..32], @bitCast(self.c.nov_thresh), .little);
        try w.writeAll(&hdr);
        try w.writeAll(std.mem.sliceAsBytes(self.slot_uses));
        const mdr: usize = @as(usize, self.c.experts) * self.d * @as(usize, self.c.rank);
        const tmp = try self.gpa.alloc(f32, mdr);
        defer self.gpa.free(tmp);
        for (self.layers, 0..) |la, l| {
            try w.writeAll(std.mem.sliceAsBytes(self.protos_h[l]));
            try self.dev.download(f32, tmp, la.A);
            try w.writeAll(std.mem.sliceAsBytes(tmp));
            try self.dev.download(f32, tmp, la.B);
            try w.writeAll(std.mem.sliceAsBytes(tmp));
        }
        try w.flush();
    }

    pub fn load(gpa: std.mem.Allocator, dev: *Device, io: Io, path: []const u8, max_n: usize) !AddonMoE {
        const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(raw);
        if (raw.len < 40 or !std.mem.eql(u8, raw[0..8], file_magic)) return error.BadDataFile;
        const n_layers: usize = std.mem.readInt(u32, raw[8..12], .little);
        const experts: u32 = std.mem.readInt(u32, raw[12..16], .little);
        const d: usize = std.mem.readInt(u32, raw[16..20], .little);
        const rank: u32 = std.mem.readInt(u32, raw[20..24], .little);
        const n_claimed: usize = std.mem.readInt(u32, raw[24..28], .little);
        const gate_lo: f32 = @bitCast(std.mem.readInt(u32, raw[28..32], .little));
        const gate_hi: f32 = @bitCast(std.mem.readInt(u32, raw[32..36], .little));
        const nov_thresh: f32 = @bitCast(std.mem.readInt(u32, raw[36..40], .little));
        const c: AddonConfig = .{ .experts = experts, .rank = rank, .nov_thresh = nov_thresh, .gate_lo = gate_lo, .gate_hi = gate_hi };
        var am = try AddonMoE.init(gpa, dev, c, n_layers, d, max_n, 1);
        errdefer am.deinit();
        am.n_claimed = @min(n_claimed, experts);

        var off: usize = 40;
        const uses_b = @as(usize, experts) * @sizeOf(u32);
        if (off + uses_b > raw.len) return error.BadDataFile;
        @memcpy(std.mem.sliceAsBytes(am.slot_uses), raw[off..][0..uses_b]);
        off += uses_b;

        const mdr: usize = @as(usize, experts) * d * @as(usize, rank);
        const proto_b = @as(usize, experts) * d * @sizeOf(f32);
        const w_b = mdr * @sizeOf(f32);
        const tmp = try gpa.alloc(f32, mdr);
        defer gpa.free(tmp);
        for (am.layers, 0..) |la, l| {
            if (off + proto_b + 2 * w_b > raw.len) return error.BadDataFile;
            @memcpy(std.mem.sliceAsBytes(am.protos_h[l]), raw[off..][0..proto_b]);
            try dev.upload(f32, la.protos, am.protos_h[l]);
            off += proto_b;
            @memcpy(std.mem.sliceAsBytes(tmp), raw[off..][0..w_b]);
            try dev.upload(f32, la.A, tmp);
            try dev.upload(f32, la.A0, tmp);
            off += w_b;
            @memcpy(std.mem.sliceAsBytes(tmp), raw[off..][0..w_b]);
            try dev.upload(f32, la.B, tmp);
            off += w_b;
        }
        return am;
    }
};

test "AddonMoE: zero-init identity, novelty slot claiming, exact backward gradient, and zero-grad slot isolation" {
    const gpa = std.testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const k = try ops.Kernels.load(&dev, 32);

    const d: usize = 16;
    const r: u32 = 8;
    const N: usize = 4;
    var am = try AddonMoE.init(gpa, &dev, .{ .experts = 4, .rank = r, .nov_thresh = 0.70, .gate_lo = 0.50, .gate_hi = 0.80 }, 1, d, N, 42);
    defer am.deinit();

    // 1. Claim two orthogonal domain prototypes: slot 0 along axis 0, slot 1 along axis 1
    var t0: [d]f32 = @splat(0);
    t0[0] = 1.0;
    var t1: [d]f32 = @splat(0);
    t1[1] = 1.0;
    const r0 = try am.observeAndMaybeClaim(&.{&t0});
    const r1 = try am.observeAndMaybeClaim(&.{&t1});
    try std.testing.expectEqual(@as(usize, 0), r0.slot);
    try std.testing.expect(r0.claimed_new);
    try std.testing.expectEqual(@as(usize, 1), r1.slot);
    try std.testing.expect(r1.claimed_new);
    try std.testing.expectEqual(@as(usize, 2), am.n_claimed);
    // Re-observing t0 must route back to slot 0 without claiming a 3rd slot!
    const r0b = try am.observeAndMaybeClaim(&.{&t0});
    try std.testing.expectEqual(@as(usize, 0), r0b.slot);
    try std.testing.expect(!r0b.claimed_new);

    // 2. Verify zero-init exact identity (B == 0 -> x_out unchanged)
    var s_h: [N * d]f32 = @splat(0);
    // Tokens 0,1 match slot 1; tokens 2,3 are orthogonal (axis 2 -> gate == 0!)
    s_h[0 * d + 1] = 1.0;
    s_h[1 * d + 1] = 1.0;
    s_h[2 * d + 2] = 1.0;
    s_h[3 * d + 2] = 1.0;
    var h2_h: [N * d]f32 = undefined;
    var dx_h: [N * d]f32 = undefined;
    var rng = Rng.init(777);
    for (&h2_h) |*v| v.* = @floatCast(randNormal(&rng));
    for (&dx_h) |*v| v.* = @floatCast(randNormal(&rng));

    const s_d = try dev.alloc(f32, N * d);
    defer dev.free(s_d);
    const h2_d = try dev.alloc(f32, N * d);
    defer dev.free(h2_d);
    const xout_d = try dev.alloc(f32, N * d);
    defer dev.free(xout_d);
    const dx_d = try dev.alloc(f32, N * d);
    defer dev.free(dx_d);
    const dh2_d = try dev.alloc(f32, N * d);
    defer dev.free(dh2_d);
    try dev.upload(f32, s_d, &s_h);
    try dev.upload(f32, h2_d, &h2_h);
    try dev.upload(f32, dx_d, &dx_h);
    try dev.zero(f32, xout_d);

    try am.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, N, true);
    var xout_h: [N * d]f32 = undefined;
    try dev.download(f32, &xout_h, xout_d);
    for (xout_h) |v| try std.testing.expectEqual(@as(f32, 0.0), v);

    // 3. Give B non-zero weights and verify finite-difference gradient + strict zero-grad on slot 0!
    const mdr = 4 * d * r;
    const b_h = try gpa.alloc(f32, mdr);
    defer gpa.free(b_h);
    for (b_h) |*v| v.* = @as(f32, @floatCast(randNormal(&rng))) * 0.2;
    try dev.upload(f32, am.layers[0].B, b_h);

    try dev.zero(f32, xout_d);
    try dev.zero(f32, dh2_d);
    try am.zeroGrads();
    try am.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, N, true);
    try am.backwardLayer(0, &k, h2_d, dx_d, dh2_d, N);

    const gA_h = try gpa.alloc(f32, mdr);
    defer gpa.free(gA_h);
    const gB_h = try gpa.alloc(f32, mdr);
    defer gpa.free(gB_h);
    var dh2_h: [N * d]f32 = undefined;
    try dev.download(f32, gA_h, am.layers[0].gA);
    try dev.download(f32, gB_h, am.layers[0].gB);
    try dev.download(f32, &dh2_h, dh2_d);

    // Slot 0 (inactive!) and slots 2,3 must have IDENTICALLY ZERO gradient!
    for (0..d * r) |i| {
        try std.testing.expectEqual(@as(f32, 0.0), gA_h[i]);
        try std.testing.expectEqual(@as(f32, 0.0), gB_h[i]);
    }
    // Orthogonal tokens 2,3 (gate == 0) must have identically zero dh2!
    for (2 * d .. 4 * d) |i| try std.testing.expectEqual(@as(f32, 0.0), dh2_h[i]);

    // Finite-difference check on 4 entries of B[slot 1] and h2[token 0]
    const eps: f32 = 1e-3;
    const evalLoss = struct {
        fn run(d_dev: *Device, kk: *const ops.Kernels, mod: *AddonMoE, sd: Buf, hd: Buf, xd: Buf, dxh: []const f32) !f64 {
            try d_dev.zero(f32, xd);
            try mod.forwardLayer(0, kk, sd, hd, xd, N, 0, N, false);
            var xh: [N * d]f32 = undefined;
            try d_dev.download(f32, &xh, xd);
            var s: f64 = 0;
            for (xh, dxh) |x, g| s += @as(f64, x) * @as(f64, g);
            return s;
        }
    }.run;

    for (0..4) |j| {
        const idx = d * r + j * 3; // inside slot 1!
        const orig = b_h[idx];
        b_h[idx] = orig + eps;
        try dev.upload(f32, am.layers[0].B, b_h);
        const lp = try evalLoss(&dev, &k, &am, s_d, h2_d, xout_d, &dx_h);
        b_h[idx] = orig - eps;
        try dev.upload(f32, am.layers[0].B, b_h);
        const lm = try evalLoss(&dev, &k, &am, s_d, h2_d, xout_d, &dx_h);
        b_h[idx] = orig;
        try dev.upload(f32, am.layers[0].B, b_h);
        try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * eps), @as(f64, gB_h[idx]), 2e-3);
    }
    for (0..4) |c_i| {
        const orig = h2_h[c_i];
        h2_h[c_i] = orig + eps;
        try dev.upload(f32, h2_d, &h2_h);
        const lp = try evalLoss(&dev, &k, &am, s_d, h2_d, xout_d, &dx_h);
        h2_h[c_i] = orig - eps;
        try dev.upload(f32, h2_d, &h2_h);
        const lm = try evalLoss(&dev, &k, &am, s_d, h2_d, xout_d, &dx_h);
        h2_h[c_i] = orig;
        try dev.upload(f32, h2_d, &h2_h);
        try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * eps), @as(f64, dh2_h[c_i]), 2e-3);
    }
}
