//! B-det (E2): deterministic learned chunking with one hierarchy level (H-Net-like), the
//! deterministic control of HPGM (v0.2, Section 2.5: "B-det").
//!
//!   bytes -> embedding -> encoder (local causal layers) -> h_t
//!   routing:  p_t = 0.5 (1 - cos(Wq h_t, Wk h_{t-1})), p_0 = 1
//!             chunk starts where p_t >= 0.5, forced at t = 0 and after n_max bytes
//!   main:     chunk j = h at its first byte; causal Transformer over chunks -> zhat_j
//!   smooth:   zs_j = P_j zhat_j + (1 - P_j) zs_{j-1},  P_j = p at the start of chunk j
//!   dechunk:  y_t = h_t + c_t zs_{chunk(t)}, confidence c_t = p_t (start) or 1 - p_t, used with
//!             the straight-through estimator (forward value 1, gradient into p)
//!   decoder (local causal layers) -> RMSNorm -> logits
//!   loss:     mean next-byte cross-entropy + w * ratio loss (H-Net) with target ratio R:
//!             L_r = R/(R-1) ((R-1) F G + (1-F)(1-G)),  F = chunks/bytes, G = mean p
//!
//! Causality: chunk boundaries at t use h_t and h_{t-1} only; chunk j's vector is the state at
//! its first byte s_j <= t for every byte t of chunk j; the main network is causal over chunks.

const std = @import("std");
const cfgmod = @import("config.zig");
const auxmod = @import("auxpred.zig");
const fastmem = @import("fastmem.zig");
const slowmoe = @import("slowmoe.zig");
const Tensor = cfgmod.Tensor;
const LayerParams = cfgmod.LayerParams;

pub const BdetConfig = struct {
    d_model: u32 = 256,
    n_heads: u32 = 8,
    d_ff: u32 = 1024,
    enc_layers: u32 = 1,
    main_layers: u32 = 2,
    dec_layers: u32 = 1,
    /// Attention window (keys t-w..t) of every encoder / decoder layer.
    enc_window: u32 = 31,
    dec_window: u32 = 31,
    /// Maximum chunk length in bytes (forced boundary).
    n_max: u32 = 16,
    /// Target bytes per chunk for the ratio loss.
    target_ratio: f32 = 4,
    ratio_weight: f32 = 0.03,
    /// Optional Level-2 recursive hierarchy (enc2 -> route2 -> main -> dec2) over Level-1 chunks.
    /// When `enc2_layers > 0` (and `dec2_layers > 0`), `main` attends globally over L2 super-chunks.
    enc2_layers: u32 = 0,
    dec2_layers: u32 = 0,
    /// Attention window (in L1 chunks) of enc2 (and dec2 when `dec2_window == 0`).
    mid_window: u32 = 31,
    /// N42 optional asymmetric L1 attention window for `dec2` (`0` = inherit `mid_window`; e.g. `256`–`512`
    /// gives L2 B-det a wide L1 motif-retrieval window while keeping `enc2` cheap and `main` global at L2).
    dec2_window: u32 = 0,
    /// Maximum L1 chunks per L2 super-chunk (forced boundary).
    n_max2: u32 = 16,
    /// Target L1 chunks per L2 super-chunk for the L2 ratio loss.
    target_ratio2: f32 = 4,
    ratio_weight2: f32 = 0.03,
    /// N45a strictly causal segment mean-pooling into `enc2`/`main`: chunk `j >= 1` receives
    /// `mean_{t = a_{j-1}+1 .. a_j} h[t]` (all `t <= a_j`, summarizing the entire previous chunk
    /// instead of only its final boundary state `h[a_j]`). Applies to both L1 and L2 when enabled.
    pool_main: bool = false,
    /// N45b learned per-channel gated causal pooling residual:
    /// `u_j = sigmoid(g) * mean_{t = a_{j-1}+1 .. a_j} h[t] + (1 - sigmoid(g)) * h[a_j]`,
    /// with independent per-level gates `pool_g1` (L1) and `pool_g2` (L2, when L2 is enabled)
    /// initialized to `0.0` (`sigmoid(0) = 0.5`). Takes precedence over `pool_main` when enabled.
    pool_gate: bool = false,
    seq_len: u32 = 4096,
    rope_base: f32 = 10000,
    eps: f32 = 1e-5,
    /// CPU reference only: multiply by the exact confidence c_t in the forward pass (a smooth
    /// function, checkable by finite differences) instead of the straight-through estimator.
    exact_confidence: bool = false,
    /// Auxiliary latent prediction (Architecture A / C probes, auxpred.zig): the main network
    /// output of chunk j predicts the main network input of chunk j + k.
    aux: auxmod.AuxConfig = .{},
    /// N47b Hybrid L1-CLS + L2-Global placement: when L2 hierarchy, FastMem, and SlowMoE are all
    /// enabled and `l1_cls` is true, `FastMem` sits at L1 word granularity (before `dec2`), `SlowMoE`
    /// attaches to `dec2` layers (also L1!), and `main` provides global attention at L2 phrases —
    /// avoiding the L2 entity-copying bottleneck while keeping L2 global context cheap at 16–32 KiB.
    l1_cls: bool = false,
    /// N48 L2-Routed L1 Sparse Global Attention (`0` = disabled; `1..32`, e.g. `16`):
    /// uses `main`'s global L2 attention weights to select the top-`l2_route_k` earlier L2 phrases per
    /// L2 position, and lets `dec2` attend directly to their verbatim L1 word chunks outside `dec2_window`.
    l2_route_k: u32 = 0,
    /// N48b Per-L1-Query Compressed-Key Routing (NSA-style): when true (with `l2_route_k > 0`), each
    /// `(dec2 layer, head, L1 query i)` selects its own top-`l2_route_k` earlier L2 phrases by querying
    /// block-mean RoPE-rotated L1 keys `k_cmp[m_k]` directly with its live `Q_L1[i]` (zero L2-boundary lag).
    l2_route_l1: bool = false,
    /// Optional persistent fast-memory layer inserted inside the chunk-level `main` stack (N4).
    mem: fastmem.MemConfig = .{},
    /// Optional sparse routed residual FFN experts attached to `main_hi` (or `dec2` when `l1_cls`) strictly above FastMem (N7).
    moe: slowmoe.MoeConfig = .{},

    pub fn hasLevel2(c: BdetConfig) bool {
        return c.enc2_layers > 0 or c.dec2_layers > 0;
    }

    /// N47b Hybrid L1-CLS + L2-Global: L2 global attention in `main`, L1 `FastMem` before `dec2`, L1 `SlowMoE` in `dec2`.
    pub fn hasL2HybridCls(c: BdetConfig) bool {
        return c.hasLevel2() and c.mem.enabled() and c.moe.enabled() and c.l1_cls;
    }

    /// N47 Unified L2 Phrase-Level CLS: when both L2 hierarchy and SlowMoE are enabled (without `l1_cls`),
    /// FastMem + SlowMoE sit inside the L2 `main` trunk (`main_lo -> FastMem -> main_hi(+SlowMoE)`),
    /// preserving N42's L1-FastMem placement when `hasLevel2() and !moe.enabled()`.
    pub fn hasL2MainCls(c: BdetConfig) bool {
        return c.hasLevel2() and c.mem.enabled() and c.moe.enabled() and !c.l1_cls;
    }

    pub fn effectiveDec2Window(c: BdetConfig) u32 {
        return if (c.dec2_window > 0) c.dec2_window else c.mid_window;
    }

    pub fn headDim(c: BdetConfig) u32 {
        return c.d_model / c.n_heads;
    }

    pub fn validate(c: BdetConfig) error{InvalidConfig}!void {
        const D = c.headDim();
        const total_layers = c.enc_layers + c.enc2_layers + c.main_layers + c.dec2_layers + c.dec_layers;
        const ok = c.n_heads > 0 and c.d_model % c.n_heads == 0 and (D == 32 or D == 64) and c.d_model <= 1024 and
            c.enc_layers > 0 and c.main_layers > 0 and c.dec_layers > 0 and c.n_max >= 1 and c.target_ratio > 1 and
            total_layers <= 64;
        if (!ok) return error.InvalidConfig;
        if (c.hasLevel2()) {
            if (c.enc2_layers == 0 or c.dec2_layers == 0 or c.n_max2 < 1 or c.target_ratio2 <= 1) return error.InvalidConfig;
        } else if (c.l2_route_k > 0) {
            return error.InvalidConfig;
        }
        if (c.l2_route_k > 32) return error.InvalidConfig;
        if (c.l2_route_l1 and c.l2_route_k == 0) return error.InvalidConfig;
        try c.aux.validate();
        try c.mem.validate();
        try c.moe.validate();
        if (c.mem.enabled() and (!c.hasLevel2() or c.hasL2MainCls())) {
            const mid = c.mem.insertAfter(c.main_layers);
            if (mid == 0 or mid > c.main_layers) return error.InvalidConfig;
        }
        if (c.moe.enabled()) {
            if (!c.mem.enabled()) return error.InvalidConfig;
            if (!c.hasL2HybridCls() and c.mem.insertAfter(c.main_layers) >= c.main_layers) return error.InvalidConfig;
        }
    }
};

pub const Layout = struct {
    emb: Tensor,
    enc: []LayerParams,
    wq: Tensor,
    wk: Tensor,
    pool_g1: Tensor,
    enc2: []LayerParams,
    wq2: Tensor,
    wk2: Tensor,
    pool_g2: Tensor,
    main: []LayerParams,
    dec2: []LayerParams,
    dec: []LayerParams,
    gf: Tensor,
    wout: Tensor,
    mem: fastmem.MemParams,
    moe_off: usize,
    moe: []slowmoe.MoeLayerParams,
    /// Auxiliary prediction heads [d, d] (first `aux_n`), after all model tensors.
    aux: [auxmod.max_horizons]Tensor,
    aux_n: usize,
    aux_off: usize,
    total: usize,
    tensors: []Tensor,

    pub fn init(gpa: std.mem.Allocator, c: BdetConfig) !Layout {
        var off: usize = 0;
        var list: std.ArrayList(Tensor) = .empty;
        errdefer list.deinit(gpa);
        const d: usize = c.d_model;
        const T = struct {
            fn t(o: *usize, l: *std.ArrayList(Tensor), a: std.mem.Allocator, rows: usize, cols: usize, decay: bool) !Tensor {
                const r: Tensor = .{ .off = o.*, .rows = rows, .cols = cols, .decay = decay };
                o.* += std.mem.alignForward(usize, rows * cols, 4);
                try l.append(a, r);
                return r;
            }
            fn layers(o: *usize, l: *std.ArrayList(Tensor), a: std.mem.Allocator, n: usize, dd: usize, ff: usize) ![]LayerParams {
                const out = try a.alloc(LayerParams, n);
                for (out) |*lp| lp.* = .{
                    .g1 = try t(o, l, a, 1, dd, false),
                    .wqkv = try t(o, l, a, dd, 3 * dd, true),
                    .wo = try t(o, l, a, dd, dd, true),
                    .g2 = try t(o, l, a, 1, dd, false),
                    .w1 = try t(o, l, a, dd, ff, true),
                    .w2 = try t(o, l, a, ff, dd, true),
                };
                return out;
            }
        };
        var self: Layout = undefined;
        self.emb = try T.t(&off, &list, gpa, 257, d, false);
        self.enc = try T.layers(&off, &list, gpa, c.enc_layers, d, c.d_ff);
        errdefer gpa.free(self.enc);
        self.wq = try T.t(&off, &list, gpa, d, d, false);
        self.wk = try T.t(&off, &list, gpa, d, d, false);
        if (c.pool_gate) {
            self.pool_g1 = try T.t(&off, &list, gpa, 1, d, false);
        } else {
            self.pool_g1 = .{ .off = 0, .rows = 0, .cols = 0, .decay = false };
        }
        if (c.hasLevel2()) {
            self.enc2 = try T.layers(&off, &list, gpa, c.enc2_layers, d, c.d_ff);
            self.wq2 = try T.t(&off, &list, gpa, d, d, false);
            self.wk2 = try T.t(&off, &list, gpa, d, d, false);
            if (c.pool_gate) {
                self.pool_g2 = try T.t(&off, &list, gpa, 1, d, false);
            } else {
                self.pool_g2 = .{ .off = 0, .rows = 0, .cols = 0, .decay = false };
            }
        } else {
            self.enc2 = &.{};
            self.wq2 = .{ .off = 0, .rows = 0, .cols = 0, .decay = false };
            self.wk2 = .{ .off = 0, .rows = 0, .cols = 0, .decay = false };
            self.pool_g2 = .{ .off = 0, .rows = 0, .cols = 0, .decay = false };
        }
        errdefer if (self.enc2.len > 0) gpa.free(self.enc2);
        self.main = try T.layers(&off, &list, gpa, c.main_layers, d, c.d_ff);
        errdefer gpa.free(self.main);
        if (c.hasLevel2()) {
            self.dec2 = try T.layers(&off, &list, gpa, c.dec2_layers, d, c.d_ff);
        } else {
            self.dec2 = &.{};
        }
        errdefer if (self.dec2.len > 0) gpa.free(self.dec2);
        self.dec = try T.layers(&off, &list, gpa, c.dec_layers, d, c.d_ff);
        errdefer gpa.free(self.dec);
        self.gf = try T.t(&off, &list, gpa, 1, d, false);
        self.wout = try T.t(&off, &list, gpa, d, 256, true);
        self.mem = fastmem.MemParams.init(&off, d, c.mem);
        const MemCtx = struct { l: *std.ArrayList(Tensor), a: std.mem.Allocator };
        try self.mem.forEach(MemCtx{ .l = &list, .a = gpa }, struct {
            fn add(ctx: MemCtx, tensor: Tensor) !void {
                try ctx.l.append(ctx.a, tensor);
            }
        }.add);
        self.moe_off = off;
        const n_hi: usize = if (!c.moe.enabled()) 0 else if (c.hasL2HybridCls()) c.dec2_layers else c.main_layers - c.mem.insertAfter(c.main_layers);
        self.moe = try slowmoe.initLayout(gpa, &off, &list, n_hi, d, c.moe);
        errdefer if (self.moe.len > 0) gpa.free(self.moe);
        self.aux_off = off;
        self.aux_n = c.aux.count();
        self.aux = @splat(.{ .off = off, .rows = 0, .cols = 0, .decay = false });
        for (self.aux[0..self.aux_n]) |*h| h.* = try T.t(&off, &list, gpa, d, d, false);
        self.total = off;
        self.tensors = try list.toOwnedSlice(gpa);
        return self;
    }

    pub fn deinit(self: *Layout, gpa: std.mem.Allocator) void {
        gpa.free(self.enc);
        if (self.enc2.len > 0) gpa.free(self.enc2);
        gpa.free(self.main);
        if (self.dec2.len > 0) gpa.free(self.dec2);
        gpa.free(self.dec);
        if (self.moe.len > 0) gpa.free(self.moe);
        gpa.free(self.tensors);
    }

    pub fn count(self: *const Layout) usize {
        var n: usize = 0;
        for (self.tensors) |t| n += t.len();
        return n;
    }
};

/// Initialisation: N(0, 0.02) matrices and embedding, residual projections scaled by
/// 1/sqrt(2 L_total), norm gains 1, routing projections Wq = Wk = I (H-Net).
pub fn initParams(lay: *const Layout, c: BdetConfig, params: []f32, seed: u64) void {
    const Rng = @import("../core/rng.zig").Rng;
    var rng = Rng.init(seed);
    @memset(params, 0);
    const L: f64 = @floatFromInt(c.enc_layers + c.enc2_layers + c.main_layers + c.dec2_layers + c.dec_layers);
    const rs = 1.0 / @sqrt(2.0 * L);
    const has_l2 = c.hasLevel2();
    for (lay.tensors) |t| {
        const dst = params[t.off..][0..t.len()];
        if (t.rows == 1) {
            @memset(dst, 1);
        } else if (t.off == lay.wq.off or t.off == lay.wk.off or (has_l2 and (t.off == lay.wq2.off or t.off == lay.wk2.off))) {
            for (0..t.rows) |i| dst[i * t.cols + i] = 1;
        } else {
            var sd: f64 = 0.02;
            for ([_][]LayerParams{ lay.enc, lay.enc2, lay.main, lay.dec2, lay.dec }) |group| for (group) |lp| {
                if (t.off == lp.wo.off or t.off == lp.w2.off) sd *= rs;
            };
            for (dst) |*x| {
                const u_1 = @max(rng.uniform(), 1e-300);
                const u_2 = rng.uniform();
                x.* = @floatCast(@sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2) * sd);
            }
        }
    }
    if (c.pool_gate) {
        @memset(params[lay.pool_g1.off..][0..lay.pool_g1.len()], 0);
        if (has_l2) @memset(params[lay.pool_g2.off..][0..lay.pool_g2.len()], 0);
    }
    lay.mem.initSpecial(c.mem, params, rs);
    if (lay.moe.len > 0) slowmoe.scaleInitParams(lay.moe, params, rs);
}

/// Analytic forward FLOPs per byte given the mean L1 chunk length (bytes per chunk).
pub fn forwardFlopsPerByte(c: BdetConfig, bytes_per_chunk: f64) f64 {
    return forwardFlopsPerByte2(c, bytes_per_chunk, c.target_ratio2);
}

/// Analytic forward FLOPs per byte for 1-level or 2-level B-det given L1 bytes/chunk and L2 chunks1/chunk2.
pub fn forwardFlopsPerByte2(c: BdetConfig, bytes_per_chunk: f64, chunks1_per_chunk2: f64) f64 {
    const d: f64 = @floatFromInt(c.d_model);
    const ff: f64 = @floatFromInt(c.d_ff);
    const layer_mat = 2 * (d * 3 * d + d * d + 2 * d * ff);
    const T: f64 = @floatFromInt(c.seq_len);
    const Tc1 = T / bytes_per_chunk;
    const local1 = @as(f64, @floatFromInt(c.enc_layers)) * (layer_mat + 4 * d * @min(@as(f64, @floatFromInt(c.enc_window)) + 1, T / 2)) +
        @as(f64, @floatFromInt(c.dec_layers)) * (layer_mat + 4 * d * @min(@as(f64, @floatFromInt(c.dec_window)) + 1, T / 2));
    if (c.hasLevel2()) {
        const Tc2 = Tc1 / chunks1_per_chunk2;
        const w_d2: f64 = @floatFromInt(c.effectiveDec2Window());
        const d2_local = @min(w_d2 + 1, Tc1 / 2);
        const d2_sparse = if (c.l2_route_k > 0)
            @min(@as(f64, @floatFromInt(c.l2_route_k)) * chunks1_per_chunk2, @max(0.0, Tc1 / 2 - d2_local))
        else
            0.0;
        const d2_route = if (c.l2_route_l1) 2 * d * (Tc2 / 2) else 0.0;
        const local2 = (@as(f64, @floatFromInt(c.enc2_layers)) *
            (layer_mat + 4 * d * @min(@as(f64, @floatFromInt(c.mid_window)) + 1, Tc1 / 2)) +
            @as(f64, @floatFromInt(c.dec2_layers)) *
                (layer_mat + 4 * d * (d2_local + d2_sparse) + d2_route)) / bytes_per_chunk;
        const main = @as(f64, @floatFromInt(c.main_layers)) * (layer_mat + 4 * d * (Tc2 + 1) / 2) / (bytes_per_chunk * chunks1_per_chunk2);
        const mem_div = if (c.hasL2MainCls()) (bytes_per_chunk * chunks1_per_chunk2) else bytes_per_chunk;
        const mem_f = c.mem.flopsPerByte(c.d_model) / mem_div;
        const moe_f: f64 = if (!c.moe.enabled()) 0 else if (c.hasL2HybridCls())
            @as(f64, @floatFromInt(c.dec2_layers)) * c.moe.flopsPerChunk(c.d_model) / bytes_per_chunk
        else
            @as(f64, @floatFromInt(c.main_layers - c.mem.insertAfter(c.main_layers))) * c.moe.flopsPerChunk(c.d_model) / (bytes_per_chunk * chunks1_per_chunk2);
        const route2 = (2 * 2 * d * d) / bytes_per_chunk;
        return local1 + local2 + main + mem_f + moe_f + route2 + 2 * 2 * d * d + 2 * d * 256;
    }
    const main = @as(f64, @floatFromInt(c.main_layers)) * (layer_mat + 4 * d * (Tc1 + 1) / 2) / bytes_per_chunk;
    const mem_f = c.mem.flopsPerByte(c.d_model) / bytes_per_chunk;
    const n_hi: f64 = if (c.moe.enabled()) @floatFromInt(c.main_layers - c.mem.insertAfter(c.main_layers)) else 0;
    const moe_f = n_hi * c.moe.flopsPerChunk(c.d_model) / bytes_per_chunk;
    return local1 + main + mem_f + moe_f + 2 * 2 * d * d + 2 * d * 256;
}
