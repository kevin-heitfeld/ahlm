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

const file_magic_v1 = "AHLA01\x00\x00";
const file_magic_v2 = "AHLA02\x00\x00";
const file_magic_v3 = "AHLA03\x00\x00";
const file_magic_v4 = "AHLA04\x00\x00";

pub const sig_dim: usize = 16;
pub const sig_ema: f32 = 0.015;

/// N31 universal 16-bin UTF-8 byte-lead script/class classifier (matches `utf8_sig_bin` in `kernels.cu`).
/// Returns `null` for BOS (`>= 256`) or UTF-8 continuation bytes (`0x80..0xBF`) so each codepoint counts once.
pub fn utf8SigBin(b: i32) ?usize {
    if (b < 0 or b >= 256) return null;
    if (b >= 0x80 and b <= 0xBF) return null;
    if (b == ' ' or b == '\n' or b == '\t' or b == '\r') return 0;
    if (b >= '0' and b <= '9') return 1;
    if (b >= 'A' and b <= 'Z') return 2;
    if (b >= 'a' and b <= 'z') return 3;
    if (b < 0x80) {
        return switch (b) {
            '\\', '{', '}', '$', '_', '=', '(', ')', '[', ']', '<', '>', '/', '*', '+', '#', '|', '~', '^', '@', '%', '&' => 4,
            else => 5,
        };
    }
    if (b >= 0xC2 and b <= 0xC7) return 6;
    if (b >= 0xCE and b <= 0xCF) return 7;
    if (b >= 0xD0 and b <= 0xD3) return 8;
    if (b >= 0xD6 and b <= 0xDB) return 9;
    if (b <= 0xDF) return 10;
    if (b <= 0xE1) return 11;
    if (b <= 0xE3) return 12;
    if (b <= 0xE9) return 13;
    if (b <= 0xEF) return 14;
    return 15;
}

/// Compute L2-normalized 16-bin causal UTF-8 byte-lead EMA signature over `doc_bytes[0..@min(len, 512)]`.
pub fn computeDocByteSig(doc_bytes: []const u8, out_sig: *[sig_dim]f32) void {
    @memset(out_sig, 0);
    const lim = @min(doc_bytes.len, 512);
    const om: f32 = 1.0 - sig_ema;
    for (doc_bytes[0..lim]) |byte| {
        if (utf8SigBin(@intCast(byte))) |bin| {
            for (out_sig) |*x| x.* *= om;
            out_sig[bin] += sig_ema;
        }
    }
    _ = normalizeVec(out_sig);
}

pub const AddonConfig = struct {
    /// Maximum additive domain experts per `main_hi` layer (0 = disabled, 1..64).
    experts: u32 = 0,
    /// Bottleneck FFN hidden width per additive expert (multiple of 4, e.g. 64).
    rank: u32 = 64,
    /// Cosine similarity threshold below which a live doc claims a new untouched slot.
    nov_thresh: f32 = 0.45,
    /// Smooth confidence gate lower bound (cos <= gate_lo -> gate = 0, zero activation!).
    gate_lo: f32 = 0.35,
    /// Smooth confidence gate upper bound (cos >= gate_hi -> gate = 1).
    gate_hi: f32 = 0.60,
    /// Prototype EMA rate while slot is young (`slot_uses <= 32`).
    proto_ema: f32 = 0.05,
    /// L_inf clip around initialization `(A0, B0=0)` (0 = off).
    clip: f32 = 0.05,
    /// LR multiplier relative to `online --lr` (default 4.0 because additive experts start from B=0).
    lr_scale: f32 = 4.0,
    /// N23 subtract pretrained EnWiki t=0 anchor mean `mu_0` from `s_topic` before cosine routing.
    center: bool = true,
    /// N23/N30 claim-time EnWiki radial dead-zone threshold (`rel_norm < id_norm` skips claiming; 0 = off).
    id_norm: f32 = 0.0,
    /// N30 decoupled inference/routing radial dead-zone (`< 0` inherits `id_norm`; `0` = off at inference;
    /// e.g. `1.15` lets borderline OOD prose like Books route cleanly while keeping strict claim `id_norm`).
    route_id_norm: f32 = -1.0,
    /// N30 diagonal Mahalanobis / per-dimension shrinkage z-score whitening (`(s - mu_0) * inv_std`)
    /// so `rel_norm` has unit calibration RMS (`1.00`) across all widths `d` and subtle OOD shifts stand out.
    zscore: bool = false,
    /// N31 causal 16-bin UTF-8 byte-lead script compatibility power (`sim = cos_topic * max(0, cos_sig)^sig_power`; 0 = off, e.g. 1.0).
    sig_power: f32 = 0.0,
    /// N31 surprisal-triggered slot forking: if a mature slot (`uses >= 32`) is matched with `sim < 0.75`
    /// yet `doc_bpb_addon >= fork_bpb`, fork a fresh untouched slot instead of overwriting (`0.0` = off, e.g. `2.15`).
    fork_bpb: f32 = 0.0,
    /// N23 optional per-slot quartic displacement stiffness (`1 / (1 + stiff * max(0, rms(B_m)/ref - 0.25)^4)`, 0 = off).
    slot_stiff: f32 = 0.0,
    /// N24 optional OOD surprisal gate for slot claiming: docs with base BPB (`M=0, Addon=off`) `< claim_bpb`
    /// are treated as in-distribution and do not claim or shift AddonMoE slots (`0.0` = off; e.g. `1.55`).
    claim_bpb: f32 = 0.0,
    /// N42 dynamic slot lifecycle: when all `experts` slots are claimed and a novel OOD domain arrives,
    /// merge the closest compatible pair (`>= merge_sim`, same UTF-8 script) or recycle a low-usage
    /// outlier slot (`uses <= recycle_max_uses`) to free capacity for unbounded lifelong streams.
    dynamic_slots: bool = false,
    /// N42 minimum prototype cosine similarity to merge two compatible slots when full (default `0.65`).
    merge_sim: f32 = 0.65,
    /// N42 fallback maximum usage count for recycling an outlier slot when no merge pair exists (default `6`).
    recycle_max_uses: u32 = 6,

    pub fn enabled(c: AddonConfig) bool {
        return c.experts > 0;
    }

    pub fn effectiveRouteIdNorm(c: AddonConfig) f32 {
        return if (c.route_id_norm >= 0.0) c.route_id_norm else c.id_norm;
    }

    pub fn validate(c: AddonConfig) error{InvalidConfig}!void {
        if (c.experts == 0) return;
        const ok = c.experts <= 64 and c.rank >= 4 and c.rank <= 256 and c.rank % 4 == 0 and
            c.nov_thresh > 0.0 and c.nov_thresh <= 1.0 and
            c.gate_lo >= 0.0 and c.gate_hi > c.gate_lo and c.gate_hi <= 1.0 and
            c.proto_ema >= 0.0 and c.proto_ema <= 1.0 and c.clip >= 0.0 and c.lr_scale > 0.0 and
            c.id_norm >= 0.0 and (c.route_id_norm == -1.0 or c.route_id_norm >= 0.0) and
            c.sig_power >= 0.0 and c.fork_bpb >= 0.0 and
            c.slot_stiff >= 0.0 and c.claim_bpb >= 0.0 and
            c.merge_sim >= 0.0 and c.merge_sim <= 1.0;
        if (!ok) return error.InvalidConfig;
    }
};

const LayerAddon = struct {
    mu0: Buf, // [d] pretrained EnWiki t=0 topic mean (zeros when uncentered)
    inv_std: Buf, // [d] N30 per-dim z-score whitening scale (ones when zscore is off)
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
    slot_scales_d: Buf, // [M] per-slot stiffness LR multiplier
    slot_sq_d: Buf, // [M] GPU scratch for zero-sync slot stiffness reduction
    // N31 16-bin causal UTF-8 byte-lead signature buffers
    sig_protos_d: Buf, // [M * 16] unit-normalized per-slot byte-lead prototypes
    sig_cur_d: Buf, // [max_n * 16] current forward/decode chunk signatures
    sig_ready: bool = false,
    // Host prototype & baseline metadata (synchronized across all layers by slot index)
    n_claimed: usize = 0,
    has_mu0: bool = false,
    has_inv_std: bool = false,
    mu0_h: [][]f32, // [L][d]
    inv_std_h: [][]f32, // [L][d]
    sigma0_h: []f32, // [L]
    protos_h: [][]f32, // [L][M * d]
    sig_protos_h: []f32, // [M * 16]
    slot_uses: []u32, // [M]
    slot_last_seen: []u64, // [M] N42 observation clock when slot was last matched
    slot_scales_h: []f32, // [M]
    obs_clock: u64 = 0,
    n_merges: u64 = 0,
    n_recycles: u64 = 0,
    step: usize = 0,
    /// Toggle to temporarily bypass AddonMoE during θ_0 scoring / embedding extraction.
    active: bool = true,
    /// N33: When > 0, restrict AddonMoE forward/backward to the first `active_batch_limit`
    /// batch rows (`0 .. active_batch_limit * doc_tc`), masking off trailing `θ_0`/`self_rem`
    /// anchor rows during consolidation so anchors protect SlowMoE without poisoning AddonMoE slots.
    active_batch_limit: usize = 0,
    last_eff_n: usize = 0,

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
        const mu0_h = try gpa.alloc([]f32, n_layers);
        errdefer gpa.free(mu0_h);
        var alloc_m: usize = 0;
        errdefer for (0..alloc_m) |l| gpa.free(mu0_h[l]);
        const inv_std_h = try gpa.alloc([]f32, n_layers);
        errdefer gpa.free(inv_std_h);
        var alloc_is: usize = 0;
        errdefer for (0..alloc_is) |l| gpa.free(inv_std_h[l]);
        const sigma0_h = try gpa.alloc(f32, n_layers);
        errdefer gpa.free(sigma0_h);
        @memset(sigma0_h, 1.0);
        const protos_h = try gpa.alloc([]f32, n_layers);
        errdefer gpa.free(protos_h);
        var alloc_p: usize = 0;
        errdefer {
            for (0..alloc_p) |l| gpa.free(protos_h[l]);
        }
        const slot_uses = try gpa.alloc(u32, M);
        errdefer gpa.free(slot_uses);
        @memset(slot_uses, 0);
        const slot_last_seen = try gpa.alloc(u64, M);
        errdefer gpa.free(slot_last_seen);
        @memset(slot_last_seen, 0);
        const sig_protos_h = try gpa.alloc(f32, M * sig_dim);
        errdefer gpa.free(sig_protos_h);
        @memset(sig_protos_h, 0);
        const slot_scales_h = try gpa.alloc(f32, M);
        errdefer gpa.free(slot_scales_h);
        @memset(slot_scales_h, 1.0);

        const init_a = try gpa.alloc(f32, mdr);
        defer gpa.free(init_a);
        const zeros = try gpa.alloc(f32, mdr);
        defer gpa.free(zeros);
        @memset(zeros, 0);

        var rng = Rng.init(seed ^ 0xADD0_4E22_0001);
        const a_std: f32 = @floatCast(@sqrt(2.0 / @as(f64, @floatFromInt(d))) * 0.25);

        for (0..n_layers) |l| {
            mu0_h[l] = try gpa.alloc(f32, d);
            alloc_m = l + 1;
            @memset(mu0_h[l], 0);
            inv_std_h[l] = try gpa.alloc(f32, d);
            alloc_is = l + 1;
            @memset(inv_std_h[l], 1.0);
            protos_h[l] = try gpa.alloc(f32, M * d);
            alloc_p = l + 1;
            @memset(protos_h[l], 0);
            for (init_a) |*x| x.* = @as(f32, @floatCast(randNormal(&rng))) * a_std;

            const la: LayerAddon = .{
                .mu0 = try arena.f32s(d),
                .inv_std = try arena.f32s(d),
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
            try dev.zero(f32, la.mu0);
            try dev.upload(f32, la.inv_std, inv_std_h[l]);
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
        const slot_scales_d = try arena.f32s(M);
        const slot_sq_d = try arena.f32s(M);
        const sig_protos_d = try arena.f32s(M * sig_dim);
        const sig_cur_d = try arena.f32s(max_n * sig_dim);
        try dev.upload(f32, slot_scales_d, slot_scales_h);
        try dev.zero(f32, slot_sq_d);
        try dev.zero(f32, sig_protos_d);
        try dev.zero(f32, sig_cur_d);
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
            .slot_scales_d = slot_scales_d,
            .slot_sq_d = slot_sq_d,
            .sig_protos_d = sig_protos_d,
            .sig_cur_d = sig_cur_d,
            .mu0_h = mu0_h,
            .inv_std_h = inv_std_h,
            .sigma0_h = sigma0_h,
            .protos_h = protos_h,
            .sig_protos_h = sig_protos_h,
            .slot_uses = slot_uses,
            .slot_last_seen = slot_last_seen,
            .slot_scales_h = slot_scales_h,
        };
    }

    pub fn deinit(self: *AddonMoE) void {
        for (self.mu0_h) |m| self.gpa.free(m);
        self.gpa.free(self.mu0_h);
        for (self.inv_std_h) |iv| self.gpa.free(iv);
        self.gpa.free(self.inv_std_h);
        self.gpa.free(self.sigma0_h);
        for (self.protos_h) |p| self.gpa.free(p);
        self.gpa.free(self.protos_h);
        self.gpa.free(self.sig_protos_h);
        self.gpa.free(self.slot_uses);
        self.gpa.free(self.slot_last_seen);
        self.gpa.free(self.slot_scales_h);
        self.gpa.free(self.layers);
        self.arena.deinit();
    }

    pub fn paramCount(self: *const AddonMoE) usize {
        return self.n_layers * @as(usize, self.c.experts) * 2 * self.d * @as(usize, self.c.rank);
    }

    /// N23 install per-layer pretrained EnWiki topic mean `mu0[l]` and RMS centered norm `sigma0[l]`
    /// (computed once at t = 0 on θ_0 anchor rollouts, 0 B stream data).
    pub fn setBaselineMean(self: *AddonMoE, mu0_per_layer: []const []const f32, sigma0_per_layer: []const f32) !void {
        std.debug.assert(mu0_per_layer.len == self.n_layers and sigma0_per_layer.len == self.n_layers);
        for (0..self.n_layers) |l| {
            @memcpy(self.mu0_h[l], mu0_per_layer[l][0..self.d]);
            self.sigma0_h[l] = @max(@as(f32, 1e-4), sigma0_per_layer[l]);
            try self.dev.upload(f32, self.layers[l].mu0, self.mu0_h[l]);
        }
        self.has_mu0 = true;
    }

    /// N30 install per-layer diagonal Mahalanobis whitening scale `inv_std[l][0..d]`
    /// (shrinkage-regularized `1 / (std_reg[c] * z_cal_rms)` so calibration RMS `z_rms == 1.00` for any `d`).
    pub fn setBaselineInvStd(self: *AddonMoE, inv_std_per_layer: []const []const f32) !void {
        std.debug.assert(inv_std_per_layer.len == self.n_layers);
        for (0..self.n_layers) |l| {
            @memcpy(self.inv_std_h[l], inv_std_per_layer[l][0..self.d]);
            try self.dev.upload(f32, self.layers[l].inv_std, self.inv_std_h[l]);
        }
        self.has_inv_std = true;
    }

    /// N23/N25 zero-sync GPU per-slot quartic displacement stiffness from `B` across layers:
    ///   scale[m] = 1 / (1 + slot_stiff * max(0, rms(B_m) / ref - 0.25)^4)
    /// Runs completely on GPU with zero PCIe syncs during the stream.
    pub fn updateSlotStiffness(self: *AddonMoE, k: *const ops.Kernels) !void {
        if (self.c.slot_stiff <= 0.0 or self.n_claimed == 0) return;
        const dr: usize = self.d * @as(usize, self.c.rank);
        try self.dev.zero(f32, self.slot_sq_d);
        for (self.layers) |la| {
            try self.dev.launch(k.addon_slot_sq_accum, .{ @intCast(self.n_claimed), 1, 1 }, .{ 256, 1, 1 }, 0, .{
                la.B.ptr, self.slot_sq_d.ptr, ci(self.n_claimed), ci(dr),
            });
        }
        const inv_denom: f32 = 1.0 / @as(f32, @floatFromInt(self.n_layers * dr));
        const ref_sc: f32 = if (self.c.clip > 0.0) self.c.clip * 0.25 else 0.0125;
        const inv_ref: f32 = 1.0 / ref_sc;
        try self.dev.launch(k.addon_slot_scales_finalize, grid1(self.c.experts, 32), .{ 32, 1, 1 }, 0, .{
            self.slot_sq_d.ptr, self.slot_scales_d.ptr, ci(self.c.experts), ci(self.n_claimed),
            inv_denom,          inv_ref,                self.c.slot_stiff,
        });
    }

    /// Download `slot_scales_d` once at the end of a run for `summary.json` diagnostics.
    pub fn syncSlotScalesToHost(self: *AddonMoE) !void {
        try self.dev.download(f32, self.slot_scales_h, self.slot_scales_d);
    }

    /// Observe per-layer document topic vectors `doc_topics[l][0..d]` and base surprisal `doc_bpb`:
    /// subtracts `mu0[l]` when centered, skips claiming when `doc_bpb < claim_bpb` or inside the EnWiki
    /// dead-zone (`id_norm`), and if `max_cos < nov_thresh` (measured on layer 0) and free slots remain,
    /// claims a brand-new untouched slot `m* = n_claimed`; otherwise gently EMA-updates the winning prototype while young.
    pub const ObserveResult = struct {
        slot: usize,
        cos: f32,
        rel_norm: f32,
        claimed_new: bool,
        forked: bool,
        in_dist_skip: bool,
        merged_into: ?usize = null,
        recycled: bool = false,
    };

    /// N42 usage-weighted merge of `src_slot` into `dst_slot` (prototypes, UTF-8 signatures, and LoRA weights),
    /// then cleanly reset `src_slot` back to `(A0, B=0, m=v=0)` so it can be claimed by a brand-new domain.
    fn mergeAndResetSlot(self: *AddonMoE, dst_slot: usize, src_slot: usize) !void {
        const d = self.d;
        const dr: usize = d * @as(usize, self.c.rank);
        const u_d: f32 = @floatFromInt(@max(@as(u32, 1), self.slot_uses[dst_slot]));
        const u_s: f32 = @floatFromInt(@max(@as(u32, 1), self.slot_uses[src_slot]));
        const w_d: f32 = u_d / (u_d + u_s);
        const w_s: f32 = u_s / (u_d + u_s);

        const tmp_d = try self.gpa.alloc(f32, dr);
        defer self.gpa.free(tmp_d);
        const tmp_s = try self.gpa.alloc(f32, dr);
        defer self.gpa.free(tmp_s);

        for (0..self.n_layers) |l| {
            const la = &self.layers[l];
            const pd = self.protos_h[l][dst_slot * d ..][0..d];
            const ps = self.protos_h[l][src_slot * d ..][0..d];
            for (0..d) |c_i| pd[c_i] = w_d * pd[c_i] + w_s * ps[c_i];
            _ = normalizeVec(pd);
            try self.dev.upload(f32, la.protos.slice(dst_slot * d, d), pd);

            try self.dev.download(f32, tmp_d, la.A.slice(dst_slot * dr, dr));
            try self.dev.download(f32, tmp_s, la.A.slice(src_slot * dr, dr));
            for (0..dr) |k| tmp_d[k] = w_d * tmp_d[k] + w_s * tmp_s[k];
            try self.dev.upload(f32, la.A.slice(dst_slot * dr, dr), tmp_d);

            try self.dev.download(f32, tmp_d, la.B.slice(dst_slot * dr, dr));
            try self.dev.download(f32, tmp_s, la.B.slice(src_slot * dr, dr));
            for (0..dr) |k| tmp_d[k] = w_d * tmp_d[k] + w_s * tmp_s[k];
            try self.dev.upload(f32, la.B.slice(dst_slot * dr, dr), tmp_d);

            try self.dev.copy(f32, la.A.slice(src_slot * dr, dr), la.A0.slice(src_slot * dr, dr));
            try self.dev.zero(f32, la.B.slice(src_slot * dr, dr));
            for ([_]usize{ dst_slot, src_slot }) |sl| {
                try self.dev.zero(f32, la.mA.slice(sl * dr, dr));
                try self.dev.zero(f32, la.vA.slice(sl * dr, dr));
                try self.dev.zero(f32, la.mB.slice(sl * dr, dr));
                try self.dev.zero(f32, la.vB.slice(sl * dr, dr));
            }
        }
        if (self.c.sig_power > 0.0) {
            const sd = self.sig_protos_h[dst_slot * sig_dim ..][0..sig_dim];
            const ss = self.sig_protos_h[src_slot * sig_dim ..][0..sig_dim];
            for (0..sig_dim) |bi| sd[bi] = w_d * sd[bi] + w_s * ss[bi];
            _ = normalizeVec(sd);
            try self.dev.upload(f32, self.sig_protos_d.slice(dst_slot * sig_dim, sig_dim), sd);
        }
        self.slot_uses[dst_slot] +|= self.slot_uses[src_slot];
        self.slot_last_seen[dst_slot] = @max(self.slot_last_seen[dst_slot], self.slot_last_seen[src_slot]);
        self.slot_scales_h[src_slot] = 1.0;
        try self.dev.upload(f32, self.slot_scales_d.slice(src_slot, 1), self.slot_scales_h[src_slot .. src_slot + 1]);
        self.n_merges += 1;
    }

    /// N42 reset a low-usage outlier slot back to initialization `(A0, B=0, m=v=0)` for reclamation.
    fn resetSlotOnly(self: *AddonMoE, slot: usize) !void {
        const dr: usize = self.d * @as(usize, self.c.rank);
        for (0..self.n_layers) |l| {
            const la = &self.layers[l];
            try self.dev.copy(f32, la.A.slice(slot * dr, dr), la.A0.slice(slot * dr, dr));
            try self.dev.zero(f32, la.B.slice(slot * dr, dr));
            try self.dev.zero(f32, la.mA.slice(slot * dr, dr));
            try self.dev.zero(f32, la.vA.slice(slot * dr, dr));
            try self.dev.zero(f32, la.mB.slice(slot * dr, dr));
            try self.dev.zero(f32, la.vB.slice(slot * dr, dr));
        }
        self.slot_scales_h[slot] = 1.0;
        try self.dev.upload(f32, self.slot_scales_d.slice(slot, 1), self.slot_scales_h[slot .. slot + 1]);
        self.n_recycles += 1;
    }

    /// Backwards-compatible N22–N30 wrapper without byte-lead signature or surprisal slot forking.
    pub fn observeAndMaybeClaim(self: *AddonMoE, doc_topics: []const []const f32, doc_bpb: f32) !ObserveResult {
        return self.observeAndMaybeClaimEx(doc_topics, null, doc_bpb, 0.0);
    }

    /// N31 generalized slot observer supporting causal 16-bin UTF-8 byte-lead script gating (`sig_power`)
    /// and surprisal-triggered slot forking (`fork_bpb` on mature slots with `doc_bpb_addon >= fork_bpb`).
    pub fn observeAndMaybeClaimEx(
        self: *AddonMoE,
        doc_topics: []const []const f32,
        doc_sig: ?*const [sig_dim]f32,
        doc_bpb: f32,
        doc_bpb_addon: f32,
    ) !ObserveResult {
        std.debug.assert(doc_topics.len == self.n_layers);
        const d = self.d;
        const M: usize = self.c.experts;
        const use_mu0 = self.c.center and self.has_mu0;
        const use_z = self.c.zscore and use_mu0 and self.has_inv_std;
        var norm_buf: [1024]f32 = undefined;
        std.debug.assert(d <= norm_buf.len);
        const t0 = norm_buf[0..d];
        var nsq0: f64 = 0;
        for (0..d) |c_i| {
            var v = doc_topics[0][c_i] - (if (use_mu0) self.mu0_h[0][c_i] else 0.0);
            if (use_z) v *= self.inv_std_h[0][c_i];
            t0[c_i] = v;
            nsq0 += @as(f64, v) * @as(f64, v);
        }
        const norm0: f32 = @floatCast(@sqrt(nsq0));
        const rel_norm: f32 = if (use_z)
            norm0 / @sqrt(@as(f32, @floatFromInt(d)))
        else if (use_mu0 and self.sigma0_h[0] > 1e-6)
            norm0 / self.sigma0_h[0]
        else
            1.0;
        if (norm0 <= 1e-6) return .{ .slot = 0, .cos = 0, .rel_norm = rel_norm, .claimed_new = false, .forked = false, .in_dist_skip = true };
        if (self.c.claim_bpb > 0.0 and doc_bpb < self.c.claim_bpb) {
            return .{ .slot = 0, .cos = 0, .rel_norm = rel_norm, .claimed_new = false, .forked = false, .in_dist_skip = true };
        }
        if (use_mu0 and self.c.id_norm > 0.0 and rel_norm < self.c.id_norm) {
            return .{ .slot = 0, .cos = 0, .rel_norm = rel_norm, .claimed_new = false, .forked = false, .in_dist_skip = true };
        }
        const inv0: f32 = 1.0 / norm0;
        for (t0) |*x| x.* *= inv0;

        var best_m: usize = 0;
        var best_cos: f32 = -2.0;
        for (0..self.n_claimed) |m| {
            const p = self.protos_h[0][m * d ..][0..d];
            var dot: f32 = 0;
            for (0..d) |c| dot += t0[c] * p[c];
            var sim = dot;
            if (doc_sig) |ds| if (self.c.sig_power > 0.0 and sim > 0.0) {
                const sp = self.sig_protos_h[m * sig_dim ..][0..sig_dim];
                var sdot: f32 = 0;
                for (0..sig_dim) |bi| sdot += ds[bi] * sp[bi];
                if (sdot < 0.0) sdot = 0.0;
                sim *= if (self.c.sig_power == 1.0) sdot else std.math.pow(f32, sdot, self.c.sig_power);
            };
            if (sim > best_cos) {
                best_cos = sim;
                best_m = m;
            }
        }

        const fork_new = self.n_claimed > 0 and self.n_claimed < M and
            self.c.fork_bpb > 0.0 and doc_bpb_addon >= self.c.fork_bpb and
            self.slot_uses[best_m] >= 32 and best_cos < 0.75;

        self.obs_clock += 1;
        if (self.n_claimed == 0 or ((best_cos < self.c.nov_thresh or fork_new) and self.n_claimed < M)) {
            const m_new = self.n_claimed;
            self.n_claimed += 1;
            self.slot_uses[m_new] = 1;
            self.slot_last_seen[m_new] = self.obs_clock;
            for (0..self.n_layers) |l| {
                const dst = self.protos_h[l][m_new * d ..][0..d];
                for (0..d) |c_i| {
                    var v = doc_topics[l][c_i] - (if (use_mu0) self.mu0_h[l][c_i] else 0.0);
                    if (use_z) v *= self.inv_std_h[l][c_i];
                    dst[c_i] = v;
                }
                _ = normalizeVec(dst);
                try self.dev.upload(f32, self.layers[l].protos.slice(m_new * d, d), dst);
            }
            if (doc_sig) |ds| {
                const sd = self.sig_protos_h[m_new * sig_dim ..][0..sig_dim];
                @memcpy(sd, ds);
                _ = normalizeVec(sd);
                try self.dev.upload(f32, self.sig_protos_d.slice(m_new * sig_dim, sig_dim), sd);
            }
            return .{ .slot = m_new, .cos = best_cos, .rel_norm = rel_norm, .claimed_new = true, .forked = fork_new and best_cos >= self.c.nov_thresh, .in_dist_skip = false };
        }

        // N42/N42b dynamic slot lifecycle when all M slots are occupied and a novel OOD domain arrives:
        // 1) Recycle stale low-usage outlier slot first (uses <= recycle_max_uses, last_seen >= 2 obs ago)
        //    so dead 1-use outlier slots are reclaimed BEFORE merging active multi-hundred-use domains.
        // 2) Fallback: merge closest compatible active pair (>= merge_sim, same UTF-8 script).
        if (self.c.dynamic_slots and self.n_claimed == M and M >= 2 and best_cos < self.c.nov_thresh) {
            var reclaim_slot: ?usize = null;
            var merged_into: ?usize = null;
            var recycled = false;
            if (self.c.recycle_max_uses > 0) {
                var best_rec: ?usize = null;
                for (0..M) |s| {
                    if (self.slot_uses[s] > self.c.recycle_max_uses) continue;
                    if (self.obs_clock < self.slot_last_seen[s] + 2) continue;
                    if (best_rec == null or
                        self.slot_uses[s] < self.slot_uses[best_rec.?] or
                        (self.slot_uses[s] == self.slot_uses[best_rec.?] and self.slot_last_seen[s] < self.slot_last_seen[best_rec.?]))
                    {
                        best_rec = s;
                    }
                }
                if (best_rec) |ms| {
                    try self.resetSlotOnly(ms);
                    reclaim_slot = ms;
                    recycled = true;
                }
            }
            if (reclaim_slot == null) {
                var best_pair_sim: f32 = -2.0;
                var pair_a: usize = 0;
                var pair_b: usize = 0;
                var found_pair = false;
                for (0..M) |a| {
                    const pa = self.protos_h[0][a * d ..][0..d];
                    for (a + 1..M) |b| {
                        if (self.c.sig_power > 0.0) {
                            const sa = self.sig_protos_h[a * sig_dim ..][0..sig_dim];
                            const sb = self.sig_protos_h[b * sig_dim ..][0..sig_dim];
                            var sdot: f32 = 0;
                            for (0..sig_dim) |bi| sdot += sa[bi] * sb[bi];
                            if (sdot < 0.85) continue;
                        }
                        const pb = self.protos_h[0][b * d ..][0..d];
                        var dot: f32 = 0;
                        for (0..d) |c_i| dot += pa[c_i] * pb[c_i];
                        if (dot > best_pair_sim) {
                            best_pair_sim = dot;
                            pair_a = a;
                            pair_b = b;
                            found_pair = true;
                        }
                    }
                }
                if (found_pair and best_pair_sim >= self.c.merge_sim) {
                    const dst_s = if (self.slot_uses[pair_a] >= self.slot_uses[pair_b]) pair_a else pair_b;
                    const src_s = if (dst_s == pair_a) pair_b else pair_a;
                    try self.mergeAndResetSlot(dst_s, src_s);
                    reclaim_slot = src_s;
                    merged_into = dst_s;
                }
            }
            if (reclaim_slot) |m_new| {
                self.slot_uses[m_new] = 1;
                self.slot_last_seen[m_new] = self.obs_clock;
                for (0..self.n_layers) |l| {
                    const dst = self.protos_h[l][m_new * d ..][0..d];
                    for (0..d) |c_i| {
                        var v = doc_topics[l][c_i] - (if (use_mu0) self.mu0_h[l][c_i] else 0.0);
                        if (use_z) v *= self.inv_std_h[l][c_i];
                        dst[c_i] = v;
                    }
                    _ = normalizeVec(dst);
                    try self.dev.upload(f32, self.layers[l].protos.slice(m_new * d, d), dst);
                }
                if (doc_sig) |ds| {
                    const sd = self.sig_protos_h[m_new * sig_dim ..][0..sig_dim];
                    @memcpy(sd, ds);
                    _ = normalizeVec(sd);
                    try self.dev.upload(f32, self.sig_protos_d.slice(m_new * sig_dim, sig_dim), sd);
                }
                return .{ .slot = m_new, .cos = best_cos, .rel_norm = rel_norm, .claimed_new = true, .forked = false, .in_dist_skip = false, .merged_into = merged_into, .recycled = recycled };
            }
        }

        self.slot_uses[best_m] += 1;
        self.slot_last_seen[best_m] = self.obs_clock;
        if (self.slot_uses[best_m] <= 32 and self.c.proto_ema > 0.0) {
            const a = self.c.proto_ema;
            const om = 1.0 - a;
            for (0..self.n_layers) |l| {
                var tl: [1024]f32 = undefined;
                const tv = tl[0..d];
                for (0..d) |c_i| {
                    var v = doc_topics[l][c_i] - (if (use_mu0) self.mu0_h[l][c_i] else 0.0);
                    if (use_z) v *= self.inv_std_h[l][c_i];
                    tv[c_i] = v;
                }
                if (normalizeVec(tv)) {
                    const dst = self.protos_h[l][best_m * d ..][0..d];
                    for (0..d) |c| dst[c] = om * dst[c] + a * tv[c];
                    _ = normalizeVec(dst);
                    try self.dev.upload(f32, self.layers[l].protos.slice(best_m * d, d), dst);
                }
            }
            if (doc_sig) |ds| {
                const sd = self.sig_protos_h[best_m * sig_dim ..][0..sig_dim];
                for (0..sig_dim) |bi| sd[bi] = om * sd[bi] + a * ds[bi];
                _ = normalizeVec(sd);
                try self.dev.upload(f32, self.sig_protos_d.slice(best_m * sig_dim, sig_dim), sd);
            }
        }
        return .{ .slot = best_m, .cos = best_cos, .rel_norm = rel_norm, .claimed_new = false, .forked = false, .in_dist_skip = false };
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
        const eff_n: usize = if (self.active_batch_limit > 0 and doc_tc > 0) @min(N, self.active_batch_limit * doc_tc) else N;
        self.last_eff_n = eff_n;
        if (eff_n == 0) return;
        const la = &self.layers[l];
        const d = self.d;
        const r: usize = self.c.rank;
        const inv_span: f32 = 1.0 / @max(@as(f32, 1e-4), self.c.gate_hi - self.c.gate_lo);
        const use_mu0 = self.c.center and self.has_mu0;
        const use_z = self.c.zscore and use_mu0 and self.has_inv_std;
        const mu0_ptr: u64 = if (use_mu0) la.mu0.ptr else 0;
        const inv_std_ptr: u64 = if (use_z) la.inv_std.ptr else 0;
        const inv_sig: f32 = if (use_z)
            1.0 / @sqrt(@as(f32, @floatFromInt(d)))
        else if (use_mu0 and self.sigma0_h[l] > 1e-6)
            1.0 / self.sigma0_h[l]
        else
            0.0;
        const eff_rid = self.c.effectiveRouteIdNorm();
        const id_lo: f32 = if (use_mu0 and eff_rid > 0.0) eff_rid * 0.85 else 0.0;
        const inv_id_span: f32 = if (id_lo > 0.0) 1.0 / @max(@as(f32, 1e-4), eff_rid * 0.30) else 0.0;
        const use_sig = self.c.sig_power > 0.0 and self.sig_ready;
        const sig_in_ptr: u64 = if (use_sig) self.sig_cur_d.ptr else 0;
        const sig_pr_ptr: u64 = if (use_sig) self.sig_protos_d.ptr else 0;
        try self.dev.launch(k.addon_route_fwd, grid1(eff_n * 32, 256), .{ 256, 1, 1 }, 0, .{
            s_topic.ptr, mu0_ptr, inv_std_ptr, la.protos.ptr, sig_in_ptr, sig_pr_ptr,
            la.slot_idx.ptr, la.gate.ptr, ci(eff_n), ci(d), ci(self.n_claimed),
            self.c.gate_lo, inv_span, inv_sig, id_lo, inv_id_span, self.c.sig_power,
            ccount_ptr, ci(doc_tc),
        });
        const sh_bytes: u32 = @intCast((d + r) * @sizeOf(f32));
        const a_ptr: u64 = if (save_acts) la.a_buf.ptr else 0;
        const u_ptr: u64 = if (save_acts) la.u_buf.ptr else 0;
        try self.dev.launch(k.addon_ffn_fwd, .{ @intCast(eff_n), 1, 1 }, .{ 128, 1, 1 }, sh_bytes, .{
            h2.ptr, la.A.ptr, la.B.ptr, la.slot_idx.ptr, la.gate.ptr,
            a_ptr,  u_ptr,    x_out.ptr, ci(eff_n),      ci(d),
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
        const eff_n: usize = if (self.active_batch_limit > 0) @min(N, self.last_eff_n) else N;
        if (eff_n == 0) return;
        const la = &self.layers[l];
        const d = self.d;
        const r: usize = self.c.rank;
        const sh_bytes: u32 = @intCast((2 * d + 2 * r) * @sizeOf(f32));
        try self.dev.launch(k.addon_ffn_bwd, .{ @intCast(eff_n), 1, 1 }, .{ 128, 1, 1 }, sh_bytes, .{
            h2.ptr,       la.A.ptr,    la.B.ptr,    la.slot_idx.ptr, la.gate.ptr,
            la.a_buf.ptr, la.u_buf.ptr, dx_out.ptr, dh2.ptr,         la.gA.ptr,
            la.gB.ptr,    ci(eff_n),   ci(d),       ci(r),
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
        const dr: usize = self.d * @as(usize, self.c.rank);
        const n_elem: usize = @as(usize, self.c.experts) * dr;
        const sc_ptr: u64 = if (self.c.slot_stiff > 0.0) self.slot_scales_d.ptr else 0;

        try self.dev.zero(f32, self.scalar);
        for (self.layers) |la| {
            try self.dev.launch(k.sumsq, .{ self.dev.sm_count * 2, 1, 1 }, .{ 256, 1, 1 }, 0, .{ la.gA.ptr, @as(i64, @intCast(n_elem)), self.scalar.ptr });
            try self.dev.launch(k.sumsq, .{ self.dev.sm_count * 2, 1, 1 }, .{ 256, 1, 1 }, 0, .{ la.gB.ptr, @as(i64, @intCast(n_elem)), self.scalar.ptr });
        }
        for (self.layers) |la| {
            try self.dev.launch(k.addon_adamw_sparse, grid1(n_elem, 256), .{ 256, 1, 1 }, 0, .{
                la.A.ptr, la.A0.ptr, la.gA.ptr, la.mA.ptr, la.vA.ptr, self.scalar.ptr, sc_ptr,
                @as(i64, @intCast(n_elem)), @as(i64, @intCast(dr)), eff_lr, hp.beta1, hp.beta2, hp.eps, hp.weight_decay,
                bc1, bc2, hp.clip, self.c.clip,
            });
            try self.dev.launch(k.addon_adamw_sparse, grid1(n_elem, 256), .{ 256, 1, 1 }, 0, .{
                la.B.ptr, la.B0.ptr, la.gB.ptr, la.mB.ptr, la.vB.ptr, self.scalar.ptr, sc_ptr,
                @as(i64, @intCast(n_elem)), @as(i64, @intCast(dr)), eff_lr, hp.beta1, hp.beta2, hp.eps, hp.weight_decay,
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
        try w.writeAll(file_magic_v4);
        const use_mu0 = self.c.center and self.has_mu0;
        const use_z = self.c.zscore and use_mu0 and self.has_inv_std;
        const use_sig = self.c.sig_power > 0.0;
        const flags: u32 = (if (use_mu0) @as(u32, 1) else 0) | (if (use_z) @as(u32, 2) else 0) | (if (use_sig) @as(u32, 4) else 0);
        var hdr: [48]u8 = @splat(0);
        std.mem.writeInt(u32, hdr[0..4], @intCast(self.n_layers), .little);
        std.mem.writeInt(u32, hdr[4..8], self.c.experts, .little);
        std.mem.writeInt(u32, hdr[8..12], @intCast(self.d), .little);
        std.mem.writeInt(u32, hdr[12..16], self.c.rank, .little);
        std.mem.writeInt(u32, hdr[16..20], @intCast(self.n_claimed), .little);
        std.mem.writeInt(u32, hdr[20..24], @bitCast(self.c.gate_lo), .little);
        std.mem.writeInt(u32, hdr[24..28], @bitCast(self.c.gate_hi), .little);
        std.mem.writeInt(u32, hdr[28..32], @bitCast(self.c.nov_thresh), .little);
        std.mem.writeInt(u32, hdr[32..36], @bitCast(self.c.id_norm), .little);
        std.mem.writeInt(u32, hdr[36..40], flags, .little);
        std.mem.writeInt(u32, hdr[40..44], @bitCast(self.c.route_id_norm), .little);
        std.mem.writeInt(u32, hdr[44..48], @bitCast(self.c.sig_power), .little);
        try w.writeAll(&hdr);
        try w.writeAll(std.mem.sliceAsBytes(self.slot_uses));
        try w.writeAll(std.mem.sliceAsBytes(self.sigma0_h));
        if (use_sig) try w.writeAll(std.mem.sliceAsBytes(self.sig_protos_h));
        const mdr: usize = @as(usize, self.c.experts) * self.d * @as(usize, self.c.rank);
        const tmp = try self.gpa.alloc(f32, mdr);
        defer self.gpa.free(tmp);
        for (self.layers, 0..) |la, l| {
            try w.writeAll(std.mem.sliceAsBytes(self.mu0_h[l]));
            if (use_z) try w.writeAll(std.mem.sliceAsBytes(self.inv_std_h[l]));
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
        const is_v4 = raw.len >= 56 and std.mem.eql(u8, raw[0..8], file_magic_v4);
        const is_v3 = !is_v4 and raw.len >= 52 and std.mem.eql(u8, raw[0..8], file_magic_v3);
        const is_v2 = !is_v4 and !is_v3 and raw.len >= 48 and std.mem.eql(u8, raw[0..8], file_magic_v2);
        const is_v1 = !is_v4 and !is_v3 and !is_v2 and raw.len >= 40 and std.mem.eql(u8, raw[0..8], file_magic_v1);
        if (!is_v4 and !is_v3 and !is_v2 and !is_v1) return error.BadDataFile;
        const n_layers: usize = std.mem.readInt(u32, raw[8..12], .little);
        const experts: u32 = std.mem.readInt(u32, raw[12..16], .little);
        const d: usize = std.mem.readInt(u32, raw[16..20], .little);
        const rank: u32 = std.mem.readInt(u32, raw[20..24], .little);
        const n_claimed: usize = std.mem.readInt(u32, raw[24..28], .little);
        const gate_lo: f32 = @bitCast(std.mem.readInt(u32, raw[28..32], .little));
        const gate_hi: f32 = @bitCast(std.mem.readInt(u32, raw[32..36], .little));
        const nov_thresh: f32 = @bitCast(std.mem.readInt(u32, raw[36..40], .little));
        const id_norm: f32 = if (!is_v1) @bitCast(std.mem.readInt(u32, raw[40..44], .little)) else 0.0;
        const flags: u32 = if (!is_v1) std.mem.readInt(u32, raw[44..48], .little) else 0;
        const has_mu0: bool = (flags & 1) != 0;
        const has_inv_std: bool = (is_v3 or is_v4) and (flags & 2) != 0;
        const has_sig: bool = is_v4 and (flags & 4) != 0;
        const route_id_norm: f32 = if (is_v3 or is_v4) @bitCast(std.mem.readInt(u32, raw[48..52], .little)) else -1.0;
        const sig_power: f32 = if (is_v4) @bitCast(std.mem.readInt(u32, raw[52..56], .little)) else 0.0;
        const c: AddonConfig = .{
            .experts = experts,
            .rank = rank,
            .nov_thresh = nov_thresh,
            .gate_lo = gate_lo,
            .gate_hi = gate_hi,
            .center = has_mu0,
            .id_norm = id_norm,
            .route_id_norm = route_id_norm,
            .zscore = has_inv_std,
            .sig_power = if (has_sig) sig_power else 0.0,
        };
        var am = try AddonMoE.init(gpa, dev, c, n_layers, d, max_n, 1);
        errdefer am.deinit();
        am.n_claimed = @min(n_claimed, experts);
        am.has_mu0 = has_mu0;
        am.has_inv_std = has_inv_std;

        var off: usize = if (is_v4) 56 else if (is_v3) 52 else if (is_v2) 48 else 40;
        const uses_b = @as(usize, experts) * @sizeOf(u32);
        if (off + uses_b > raw.len) return error.BadDataFile;
        @memcpy(std.mem.sliceAsBytes(am.slot_uses), raw[off..][0..uses_b]);
        off += uses_b;
        if (!is_v1) {
            const sig_b = n_layers * @sizeOf(f32);
            if (off + sig_b > raw.len) return error.BadDataFile;
            @memcpy(std.mem.sliceAsBytes(am.sigma0_h), raw[off..][0..sig_b]);
            off += sig_b;
        }
        if (has_sig) {
            const sp_b = @as(usize, experts) * sig_dim * @sizeOf(f32);
            if (off + sp_b > raw.len) return error.BadDataFile;
            @memcpy(std.mem.sliceAsBytes(am.sig_protos_h), raw[off..][0..sp_b]);
            try dev.upload(f32, am.sig_protos_d, am.sig_protos_h);
            off += sp_b;
        }

        const mdr: usize = @as(usize, experts) * d * @as(usize, rank);
        const mu_b = d * @sizeOf(f32);
        const proto_b = @as(usize, experts) * d * @sizeOf(f32);
        const w_b = mdr * @sizeOf(f32);
        const tmp = try gpa.alloc(f32, mdr);
        defer gpa.free(tmp);
        for (am.layers, 0..) |la, l| {
            if (!is_v1) {
                if (off + mu_b > raw.len) return error.BadDataFile;
                @memcpy(std.mem.sliceAsBytes(am.mu0_h[l]), raw[off..][0..mu_b]);
                try dev.upload(f32, la.mu0, am.mu0_h[l]);
                off += mu_b;
            }
            if (has_inv_std) {
                if (off + mu_b > raw.len) return error.BadDataFile;
                @memcpy(std.mem.sliceAsBytes(am.inv_std_h[l]), raw[off..][0..mu_b]);
                try dev.upload(f32, la.inv_std, am.inv_std_h[l]);
                off += mu_b;
            }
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
    const r0 = try am.observeAndMaybeClaim(&.{&t0}, 2.0);
    const r1 = try am.observeAndMaybeClaim(&.{&t1}, 2.0);
    try std.testing.expectEqual(@as(usize, 0), r0.slot);
    try std.testing.expect(r0.claimed_new);
    try std.testing.expectEqual(@as(usize, 1), r1.slot);
    try std.testing.expect(r1.claimed_new);
    try std.testing.expectEqual(@as(usize, 2), am.n_claimed);
    // Re-observing t0 must route back to slot 0 without claiming a 3rd slot!
    const r0b = try am.observeAndMaybeClaim(&.{&t0}, 2.0);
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

test "AddonMoE N23: mean-centering removes anisotropy, radial EnWiki dead-zone zeroes ID output, and slot stiffness" {
    const gpa = std.testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const k = try ops.Kernels.load(&dev, 32);

    const d: usize = 16;
    const r: u32 = 8;
    const N: usize = 3;
    var am = try AddonMoE.init(gpa, &dev, .{
        .experts = 4,
        .rank = r,
        .nov_thresh = 0.45,
        .gate_lo = 0.35,
        .gate_hi = 0.65,
        .center = true,
        .id_norm = 1.2,
        .slot_stiff = 12.0,
        .claim_bpb = 1.5,
        .clip = 0.05,
    }, 1, d, N, 99);
    defer am.deinit();

    // Baseline EnWiki mean mu0 = (10, 0, 0, ...) with sigma0 = 1.0 (huge anisotropy!)
    var mu0: [d]f32 = @splat(0);
    mu0[0] = 10.0;
    try am.setBaselineMean(&.{&mu0}, &.{1.0});

    // In-distribution EnWiki sample: norm(v - mu0) = 0.5 < 1.2 -> must be skipped (0 slots claimed!)
    var s_id: [d]f32 = mu0;
    s_id[1] = 0.5;
    const obs_id = try am.observeAndMaybeClaim(&.{&s_id}, 2.0);
    try std.testing.expect(obs_id.in_dist_skip);
    try std.testing.expectEqual(@as(usize, 0), am.n_claimed);

    // High-norm EnWiki outlier with low surprisal (bpb = 1.2 < claim_bpb 1.5): must ALSO be skipped!
    var s_ood1: [d]f32 = mu0;
    s_ood1[1] = 2.0; // rel_norm = 2.0 >= 1.2
    const obs_low_bpb = try am.observeAndMaybeClaim(&.{&s_ood1}, 1.2);
    try std.testing.expect(obs_low_bpb.in_dist_skip);
    try std.testing.expectEqual(@as(usize, 0), am.n_claimed);

    // Two OOD domains (bpb = 2.2 >= 1.5) sharing the huge +10.0 mean on axis 0, differing orthogonally on axes 1 and 2
    // (raw uncentered cos = 100/104 = 0.96, but centered cos = 0.0!)
    var s_ood2: [d]f32 = mu0;
    s_ood2[2] = 2.0; // rel_norm = 2.0 >= 1.2
    const o1 = try am.observeAndMaybeClaim(&.{&s_ood1}, 2.2);
    const o2 = try am.observeAndMaybeClaim(&.{&s_ood2}, 2.2);
    try std.testing.expect(o1.claimed_new and o1.slot == 0);
    try std.testing.expect(o2.claimed_new and o2.slot == 1);
    try std.testing.expectEqual(@as(usize, 2), am.n_claimed);

    // Give B non-zero weights on slot 0 only and verify:
    //   - token 0 (in-distribution s_id): gate == 0 -> x_out == 0.0 identically!
    //   - token 1 (OOD domain 1): gate == 1 -> non-zero output!
    //   - token 2 (OOD domain 2, slot 1 has B=0): x_out == 0.0!
    const mdr = 4 * d * r;
    const b_h = try gpa.alloc(f32, mdr);
    defer gpa.free(b_h);
    @memset(b_h, 0);
    for (0..d * r) |idx| b_h[idx] = 0.04; // slot 0 displaced (~3.2x ref=0.0125 -> stiff!)
    try dev.upload(f32, am.layers[0].B, b_h);

    var s_batch: [N * d]f32 = undefined;
    @memcpy(s_batch[0..d], &s_id);
    @memcpy(s_batch[d .. 2 * d], &s_ood1);
    @memcpy(s_batch[2 * d .. 3 * d], &s_ood2);
    var h2_h: [N * d]f32 = @splat(1.0);
    const s_d = try dev.alloc(f32, N * d);
    defer dev.free(s_d);
    const h2_d = try dev.alloc(f32, N * d);
    defer dev.free(h2_d);
    const xout_d = try dev.alloc(f32, N * d);
    defer dev.free(xout_d);
    try dev.upload(f32, s_d, &s_batch);
    try dev.upload(f32, h2_d, &h2_h);
    try dev.zero(f32, xout_d);

    try am.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, N, false);
    var xout_h: [N * d]f32 = undefined;
    try dev.download(f32, &xout_h, xout_d);
    // Token 0 (EnWiki in-distribution) must have ZERO perturbation!
    for (0..d) |c_i| try std.testing.expectEqual(@as(f32, 0.0), xout_h[c_i]);
    // Token 1 (OOD domain 1) must have non-zero output!
    var ood1_mag: f32 = 0;
    for (d .. 2 * d) |c_i| ood1_mag += @abs(xout_h[c_i]);
    try std.testing.expect(ood1_mag > 1e-3);

    // Slot stiffness (N25 GPU kernel): slot 0 (B=0.04, ref=0.0125 -> r=3.2, ex=2.95, 1/(1+12*2.95^4) ≈ 0.00110)
    try am.updateSlotStiffness(&k);
    try am.syncSlotScalesToHost();
    const expected_s0: f32 = 1.0 / (1.0 + 12.0 * std.math.pow(f32, 0.04 / 0.0125 - 0.25, 4.0));
    try std.testing.expectApproxEqAbs(expected_s0, am.slot_scales_h[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), am.slot_scales_h[1], 1e-6);
}

test "AddonMoE N30: decoupled claim vs route id_norm, per-dim zscore whitening, and v3 save/load round-trip" {
    const gpa = std.testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const k = try ops.Kernels.load(&dev, 32);

    const d: usize = 16;
    const r: u32 = 8;
    const N: usize = 3;
    var am = try AddonMoE.init(gpa, &dev, .{
        .experts = 8,
        .rank = r,
        .nov_thresh = 0.45,
        .gate_lo = 0.30,
        .gate_hi = 0.60,
        .center = true,
        .zscore = true,
        .id_norm = 1.60, // strict claim-time threshold
        .route_id_norm = 1.00, // decoupled softer inference/routing threshold (ramps 0.85 -> 1.15)
        .claim_bpb = 1.50,
    }, 1, d, N, 3030);
    defer am.deinit();

    // Anisotropic EnWiki baseline: dim 0 has huge std=5.0, dims 1..15 have tight std=0.25.
    var mu0: [d]f32 = @splat(0);
    mu0[0] = 3.0;
    var inv_std: [d]f32 = undefined;
    inv_std[0] = 1.0 / 5.0; // high-variance EnWiki noise axis
    for (1..d) |c_i| inv_std[c_i] = 1.0 / 0.25; // tight English syntax/style axes
    try am.setBaselineMean(&.{&mu0}, &.{5.0});
    try am.setBaselineInvStd(&.{&inv_std});

    // 1. EnWiki noise along high-variance axis 0 (+5.0 = 1 std on 1/16 dims -> z_rms = 0.25 < 1.60):
    //    must be skipped even with high bpb!
    var s_id: [d]f32 = mu0;
    s_id[0] += 5.0;
    const obs_id = try am.observeAndMaybeClaim(&.{&s_id}, 2.5);
    try std.testing.expect(obs_id.in_dist_skip);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), obs_id.rel_norm, 1e-4);
    try std.testing.expectEqual(@as(usize, 0), am.n_claimed);

    // 2. Subtle OOD shift along low-variance axes 1..4 (+1.0 each -> +4 std on 4 dims -> z_rms = sqrt(4*16/16) = 2.0 >= 1.60):
    //    Euclidean norm is only 2.0 vs sigma0=5.0 (rel=0.40!), yet zscore detects it cleanly at z_rms = 2.0!
    var s_ood: [d]f32 = mu0;
    for (1..5) |c_i| s_ood[c_i] += 1.0;
    const obs_ood = try am.observeAndMaybeClaim(&.{&s_ood}, 2.0);
    try std.testing.expect(obs_ood.claimed_new and obs_ood.slot == 0);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), obs_ood.rel_norm, 1e-4);

    // 3. Borderline prose doc in the same direction (half amplitude: +0.625 on dims 1..4 -> z_rms = 1.25):
    //    Below claim-time id_norm=1.60 (so it must NOT claim a new slot),
    //    yet ABOVE route_id_norm=1.00 (1.25 >= 1.15 -> rg = 1.0 at inference!).
    var s_mid: [d]f32 = mu0;
    for (1..5) |c_i| s_mid[c_i] += 0.625;
    const obs_mid = try am.observeAndMaybeClaim(&.{&s_mid}, 2.0);
    try std.testing.expect(obs_mid.in_dist_skip);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), obs_mid.rel_norm, 1e-4);
    try std.testing.expectEqual(@as(usize, 1), am.n_claimed);

    // Give slot 0 non-zero B and verify forwardLayer:
    //   token 0 (s_id, z_rms=0.25 < 0.85): exact 0.0 output!
    //   token 1 (s_mid, z_rms=1.25 >= 1.15, cos=1.0): full non-zero output (decoupled routing works!)
    //   token 2 (s_ood, z_rms=2.00 >= 1.15, cos=1.0): exact same output as token 1 (both gate=1.0!)
    const mdr = 8 * d * r;
    const b_h = try gpa.alloc(f32, mdr);
    defer gpa.free(b_h);
    @memset(b_h, 0);
    for (0..d * r) |idx| b_h[idx] = 0.05;
    try dev.upload(f32, am.layers[0].B, b_h);

    var s_batch: [N * d]f32 = undefined;
    @memcpy(s_batch[0..d], &s_id);
    @memcpy(s_batch[d .. 2 * d], &s_mid);
    @memcpy(s_batch[2 * d .. 3 * d], &s_ood);
    var h2_h: [N * d]f32 = @splat(1.0);
    const s_d = try dev.alloc(f32, N * d);
    defer dev.free(s_d);
    const h2_d = try dev.alloc(f32, N * d);
    defer dev.free(h2_d);
    const xout_d = try dev.alloc(f32, N * d);
    defer dev.free(xout_d);
    try dev.upload(f32, s_d, &s_batch);
    try dev.upload(f32, h2_d, &h2_h);
    try dev.zero(f32, xout_d);

    try am.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, N, false);
    var xout_h: [N * d]f32 = undefined;
    try dev.download(f32, &xout_h, xout_d);
    for (0..d) |c_i| try std.testing.expectEqual(@as(f32, 0.0), xout_h[c_i]);
    var mid_mag: f32 = 0;
    for (0..d) |c_i| {
        mid_mag += @abs(xout_h[d + c_i]);
        try std.testing.expectApproxEqAbs(xout_h[2 * d + c_i], xout_h[d + c_i], 1e-6);
    }
    try std.testing.expect(mid_mag > 1e-3);

    // 4. Save/load v3 round-trip check
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try am.save(io, tmp.dir, "addon_v3.bin");
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/addon_v3.bin", .{tmp.sub_path});
    defer gpa.free(path);
    var am2 = try AddonMoE.load(gpa, &dev, io, path, N);
    defer am2.deinit();
    try std.testing.expect(am2.c.zscore and am2.has_inv_std);
    try std.testing.expectApproxEqAbs(@as(f32, 1.00), am2.c.route_id_norm, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.60), am2.c.id_norm, 1e-6);
    try dev.zero(f32, xout_d);
    try am2.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, N, false);
    var xout2_h: [N * d]f32 = undefined;
    try dev.download(f32, &xout2_h, xout_d);
    for (xout_h, xout2_h) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
}

test "AddonMoE N31: causal UTF-8 script signature prevents cross-script collision, surprisal slot forking, and v4 save/load" {
    const gpa = std.testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const k = try ops.Kernels.load(&dev, 32);

    const d: usize = 16;
    const r: u32 = 8;
    const N: usize = 2;
    var am = try AddonMoE.init(gpa, &dev, .{
        .experts = 8,
        .rank = r,
        .nov_thresh = 0.35,
        .gate_lo = 0.25,
        .gate_hi = 0.55,
        .center = false,
        .sig_power = 1.0,
        .fork_bpb = 2.15,
    }, 1, d, N, 3131);
    defer am.deinit();

    // Russian, Greek, Arabic, and Japanese UTF-8 samples sharing the EXACT SAME frozen-English `s_topic`!
    const ru_txt = "Развитие фундаментальной науки и технологий определило облик современного общества и культуры.";
    const el_txt = "Η ανάπτυξη της φιλοσοφίας και των μαθηματικών στην αρχαία Ελλάδα επηρέασε τον κόσμο.";
    const ar_txt = "ساهم تطور الفلك والرياضيات والطب في ازدهار الحضارة العلمية ونقل المعرفة عبر القرون.";
    const ja_txt = "量子力学と情報理論の発展は現代の計算機科学および人工知能研究の基礎を築いた。";

    var sig_ru: [sig_dim]f32 = undefined;
    var sig_el: [sig_dim]f32 = undefined;
    var sig_ar: [sig_dim]f32 = undefined;
    var sig_ja: [sig_dim]f32 = undefined;
    computeDocByteSig(ru_txt, &sig_ru);
    computeDocByteSig(el_txt, &sig_el);
    computeDocByteSig(ar_txt, &sig_ar);
    computeDocByteSig(ja_txt, &sig_ja);

    var same_topic: [d]f32 = @splat(0);
    same_topic[0] = 1.0;

    // Without sig_power, all 4 would collide on slot 0 (cos_topic = 1.0 > 0.35)!
    // With sig_power = 1.0, UTF-8 byte-lead signatures cleanly separate all 4 scripts into 4 distinct slots!
    const o_ru = try am.observeAndMaybeClaimEx(&.{&same_topic}, &sig_ru, 2.5, 0.0);
    const o_el = try am.observeAndMaybeClaimEx(&.{&same_topic}, &sig_el, 2.5, 0.0);
    const o_ar = try am.observeAndMaybeClaimEx(&.{&same_topic}, &sig_ar, 2.5, 0.0);
    const o_ja = try am.observeAndMaybeClaimEx(&.{&same_topic}, &sig_ja, 2.5, 0.0);
    try std.testing.expect(o_ru.claimed_new and o_ru.slot == 0);
    try std.testing.expect(o_el.claimed_new and o_el.slot == 1);
    try std.testing.expect(o_ar.claimed_new and o_ar.slot == 2);
    try std.testing.expect(o_ja.claimed_new and o_ja.slot == 3);
    try std.testing.expectEqual(@as(usize, 4), am.n_claimed);

    // Surprisal-triggered slot forking: mature slot 0 (uses >= 32) matched with sim = 0.60 (>= 0.35, < 0.75)
    // forks a brand-new slot #4 when doc_bpb_addon = 2.50 >= fork_bpb (2.15)!
    am.slot_uses[0] = 40;
    var shifted_topic: [d]f32 = @splat(0);
    shifted_topic[0] = 0.60;
    shifted_topic[1] = 0.80;
    const o_nofork = try am.observeAndMaybeClaimEx(&.{&shifted_topic}, &sig_ru, 2.5, 1.80);
    try std.testing.expect(!o_nofork.claimed_new and o_nofork.slot == 0);
    const o_fork = try am.observeAndMaybeClaimEx(&.{&shifted_topic}, &sig_ru, 2.5, 2.50);
    try std.testing.expect(o_fork.claimed_new and o_fork.forked and o_fork.slot == 4);
    try std.testing.expectEqual(@as(usize, 5), am.n_claimed);

    // Verify GPU addon_route_fwd blocks cross-script activation:
    // Give slot 0 (ru) non-zero B, keep slots 1..4 B=0.
    // Token 0 has (same_topic, sig_ru) -> routes to slot 0 (non-zero output!).
    // Token 1 has (same_topic, sig_el) -> routes to slot 1 (B=0 -> zero output; zero leakage from slot 0!).
    const mdr = 8 * d * r;
    const b_h = try gpa.alloc(f32, mdr);
    defer gpa.free(b_h);
    @memset(b_h, 0);
    for (0..d * r) |idx| b_h[idx] = 0.05;
    try dev.upload(f32, am.layers[0].B, b_h);

    var s_batch: [N * d]f32 = undefined;
    @memcpy(s_batch[0..d], &same_topic);
    @memcpy(s_batch[d .. 2 * d], &same_topic);
    var sig_batch: [N * sig_dim]f32 = undefined;
    @memcpy(sig_batch[0..sig_dim], &sig_ru);
    @memcpy(sig_batch[sig_dim .. 2 * sig_dim], &sig_el);
    var h2_h: [N * d]f32 = @splat(1.0);

    const s_d = try dev.alloc(f32, N * d);
    defer dev.free(s_d);
    const h2_d = try dev.alloc(f32, N * d);
    defer dev.free(h2_d);
    const xout_d = try dev.alloc(f32, N * d);
    defer dev.free(xout_d);
    try dev.upload(f32, s_d, &s_batch);
    try dev.upload(f32, h2_d, &h2_h);
    try dev.upload(f32, am.sig_cur_d.slice(0, N * sig_dim), &sig_batch);
    am.sig_ready = true;
    try dev.zero(f32, xout_d);

    try am.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, N, false);
    var xout_h: [N * d]f32 = undefined;
    try dev.download(f32, &xout_h, xout_d);
    var ru_mag: f32 = 0;
    for (0..d) |c_i| ru_mag += @abs(xout_h[c_i]);
    try std.testing.expect(ru_mag > 1e-3);
    for (d .. 2 * d) |c_i| try std.testing.expectEqual(@as(f32, 0.0), xout_h[c_i]);

    // Verify v4 save/load round-trip preserves sig_power and sig_protos identically!
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try am.save(io, tmp.dir, "addon_v4.bin");
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/addon_v4.bin", .{tmp.sub_path});
    defer gpa.free(path);
    var am2 = try AddonMoE.load(gpa, &dev, io, path, N);
    defer am2.deinit();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), am2.c.sig_power, 1e-6);
    try dev.upload(f32, am2.sig_cur_d.slice(0, N * sig_dim), &sig_batch);
    am2.sig_ready = true;
    try dev.zero(f32, xout_d);
    try am2.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, N, false);
    var xout2_h: [N * d]f32 = undefined;
    try dev.download(f32, &xout2_h, xout_d);
    for (xout_h, xout2_h) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
}

test "AddonMoE N33: active_batch_limit masks trailing anchor rows in forward and backward" {
    const gpa = std.testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const k = try ops.Kernels.load(&dev, 32);

    const d: usize = 16;
    const r: u32 = 8;
    const B: usize = 2;
    const Tc: usize = 2;
    const N: usize = B * Tc;
    var am = try AddonMoE.init(gpa, &dev, .{ .experts = 2, .rank = r, .nov_thresh = 0.70, .gate_lo = 0.50, .gate_hi = 0.80 }, 1, d, N, 99);
    defer am.deinit();

    var t0: [d]f32 = @splat(0);
    t0[0] = 1.0;
    var t1: [d]f32 = @splat(0);
    t1[1] = 1.0;
    _ = try am.observeAndMaybeClaim(&.{&t0}, 2.0);
    _ = try am.observeAndMaybeClaim(&.{&t1}, 2.0);

    const mdr = 2 * d * r;
    const b_h = try gpa.alloc(f32, mdr);
    defer gpa.free(b_h);
    @memset(b_h, 0.1);
    try dev.upload(f32, am.layers[0].B, b_h);

    // Batch row 0 (chunks 0,1) matches slot 0; batch row 1 (anchor row, chunks 2,3) matches slot 1!
    var s_h: [N * d]f32 = @splat(0);
    s_h[0 * d + 0] = 1.0;
    s_h[1 * d + 0] = 1.0;
    s_h[2 * d + 1] = 1.0;
    s_h[3 * d + 1] = 1.0;
    var h2_h: [N * d]f32 = @splat(1.0);
    var dx_h: [N * d]f32 = @splat(1.0);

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
    try dev.zero(f32, dh2_d);
    try am.zeroGrads();

    am.active_batch_limit = 1; // mask out trailing anchor row 1!
    defer am.active_batch_limit = 0;
    try am.forwardLayer(0, &k, s_d, h2_d, xout_d, N, 0, Tc, true);
    try am.backwardLayer(0, &k, h2_d, dx_d, dh2_d, N);

    var xout_h: [N * d]f32 = undefined;
    var dh2_h: [N * d]f32 = undefined;
    const gA_h = try gpa.alloc(f32, mdr);
    defer gpa.free(gA_h);
    const gB_h = try gpa.alloc(f32, mdr);
    defer gpa.free(gB_h);
    try dev.download(f32, &xout_h, xout_d);
    try dev.download(f32, &dh2_h, dh2_d);
    try dev.download(f32, gA_h, am.layers[0].gA);
    try dev.download(f32, gB_h, am.layers[0].gB);

    // Row 0 (replay) must have non-zero output & slot-0 gradients
    var r0_mag: f32 = 0;
    for (0 .. 2 * d) |i| r0_mag += @abs(xout_h[i]);
    try std.testing.expect(r0_mag > 1e-3);
    var g0_mag: f32 = 0;
    for (0 .. d * r) |i| g0_mag += @abs(gB_h[i]);
    try std.testing.expect(g0_mag > 1e-3);

    // Row 1 (anchor) must have IDENTICALLY ZERO x_out, dh2, AND slot-1 gradients!
    for (2 * d .. 4 * d) |i| {
        try std.testing.expectEqual(@as(f32, 0.0), xout_h[i]);
        try std.testing.expectEqual(@as(f32, 0.0), dh2_h[i]);
    }
    for (d * r .. 2 * d * r) |i| {
        try std.testing.expectEqual(@as(f32, 0.0), gA_h[i]);
        try std.testing.expectEqual(@as(f32, 0.0), gB_h[i]);
    }
}

test "AddonMoE N42: dynamic slot merge and low-usage outlier recycle lifecycle" {
    const gpa = std.testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();

    const d: usize = 8;
    const r: u32 = 4;
    var am = try AddonMoE.init(gpa, &dev, .{
        .experts = 3,
        .rank = r,
        .nov_thresh = 0.80,
        .gate_lo = 0.40,
        .gate_hi = 0.70,
        .dynamic_slots = true,
        .merge_sim = 0.60,
        .recycle_max_uses = 2,
    }, 1, d, 8, 123);
    defer am.deinit();

    // Fill all 3 slots: slot 0 and slot 1 are similar (cos ~ 0.707 >= merge_sim 0.60), slot 2 is orthogonal
    var t0: [d]f32 = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
    var t1: [d]f32 = .{ 0.7071, 0.7071, 0, 0, 0, 0, 0, 0 };
    var t2: [d]f32 = .{ 0, 0, 1, 0, 0, 0, 0, 0 };
    var t3: [d]f32 = .{ 0, 0, 0, 1, 0, 0, 0, 0 };
    var t4: [d]f32 = .{ 0, 0, 0, 0, 1, 0, 0, 0 };

    // Fill all 3 slots: slot 0 active (uses=3), slot 1 active & similar to 0 (uses=3), slot 2 stale outlier (uses=1)
    const c0 = try am.observeAndMaybeClaim(&.{&t0}, 2.0);
    try std.testing.expect(c0.claimed_new and c0.slot == 0);
    const c2 = try am.observeAndMaybeClaim(&.{&t2}, 2.0);
    try std.testing.expect(c2.claimed_new and c2.slot == 1); // stale outlier slot 1 (uses=1)
    const c1 = try am.observeAndMaybeClaim(&.{&t1}, 2.0);
    try std.testing.expect(c1.claimed_new and c1.slot == 2);
    // Boost slots 0 and 2 above recycle_max_uses (2), advancing obs_clock so slot 1 is stale
    for (0..2) |_| _ = try am.observeAndMaybeClaim(&.{&t0}, 2.0);
    for (0..2) |_| _ = try am.observeAndMaybeClaim(&.{&t1}, 2.0);
    try std.testing.expectEqual(@as(usize, 3), am.n_claimed);

    // 4th novel orthogonal domain -> N42b recycles stale 1-use outlier slot 1 BEFORE merging active slots 0 & 2!
    const c3 = try am.observeAndMaybeClaim(&.{&t3}, 2.0);
    try std.testing.expect(c3.claimed_new and c3.recycled and c3.slot == 1);
    try std.testing.expectEqual(@as(u64, 1), am.n_recycles);
    try std.testing.expectEqual(@as(u64, 0), am.n_merges);

    // Now make slot 1 active too (uses=3) so ALL 3 slots are active (> recycle_max_uses)
    for (0..2) |_| _ = try am.observeAndMaybeClaim(&.{&t3}, 2.0);
    const mdr = 3 * d * r;
    const b_h = try gpa.alloc(f32, mdr);
    defer gpa.free(b_h);
    @memset(b_h[0 .. d * r], 0.2);
    @memset(b_h[d * r .. 2 * d * r], 0.4);
    @memset(b_h[2 * d * r .. 3 * d * r], 0.6);
    try dev.upload(f32, am.layers[0].B, b_h);

    // 5th novel orthogonal domain -> no stale outliers left, so merges compatible active pair (slot 2 -> slot 0)!
    const c4 = try am.observeAndMaybeClaim(&.{&t4}, 2.0);
    try std.testing.expect(c4.claimed_new and !c4.recycled);
    try std.testing.expectEqual(@as(?usize, 0), c4.merged_into);
    try std.testing.expectEqual(@as(usize, 2), c4.slot);
    try std.testing.expectEqual(@as(u64, 1), am.n_merges);

    try dev.download(f32, b_h, am.layers[0].B);
    // Slot 0 blended (3 * 0.2 + 3 * 0.6) / 6 = 0.4; reclaimed slot 2 zero-initialized!
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), b_h[0], 1e-4);
    try std.testing.expectEqual(@as(f32, 0.0), b_h[2 * d * r]);
}
