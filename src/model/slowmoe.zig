//! Sparse routed residual slow-weight FFN experts (N7, SlowMoE).
//!
//! Attached to the upper chunk-level Transformer layers (`main_hi`, strictly above `FastMem`)
//! in `B-det`:
//!   y_layer = x_mid + FFN_shared(h2) + sum_{a=1..k} w_{t,a} W2_{e_{t,a}} GELU(W1_{e_{t,a}} h2_t)
//!
//! During meta-training, `FFN_shared` and the routed experts `(W_r, W1_e, W2_e)` train jointly
//! with Switch-style load balancing. During online consolidation (`--consolidate-scope main-moe`),
//! 100% of the shared dense model (including `FFN_shared`, attention, lower layers, `FastMem`,
//! decoder, and the MoE routers `W_r`) is frozen, and only the active routed expert weights
//! `(W1_e, W2_e)` receive gradients—eliminating dense interference with general English and
//! unrelated past worlds.

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const ops = @import("ops.zig");
const addonmod = @import("addon.zig");
const Rng = @import("../core/rng.zig").Rng;
const Device = gpu.Device;
const Buf = ops.Buf;
const IBuf = ops.IBuf;
const Tensor = cfgmod.Tensor;
const grid1 = ops.grid1;
const ci = ops.ci;

pub const MoeConfig = struct {
    /// Number of routed FFN experts per `main_hi` layer (0 = disabled, 2..256 when enabled).
    experts: u32 = 0,
    /// Active experts per chunk (1..4, <= experts).
    topk: u32 = 2,
    /// Hidden width per expert (multiple of 4, >= 16).
    d_exp: u32 = 192,
    /// Switch load-balancing loss weight per MoE layer.
    balance_weight: f32 = 0.01,
    /// EMA decay for expert utilization `f_ema` (1.0 = instantaneous per-step).
    bal_ema: f32 = 0.01,
    /// Causal topic-EMA decay λ for document/topic-conditioned routing (N8; 0 = local chunk routing).
    /// When > 0, s_0 = h2_0, s_t = (1 - λ) s_{t-1} + λ h2_t steers routing by running document topic.
    topic_ema: f32 = 0.0,
    /// When true (requires topic_ema > 0), route strictly from the causal topic vector s_t (r = s_t W_r);
    /// when false, use hybrid routing (r = h2_t W_r + s_t W_rt).
    topic_only: bool = false,

    pub fn enabled(c: MoeConfig) bool {
        return c.experts > 0;
    }

    pub fn validate(c: MoeConfig) error{InvalidConfig}!void {
        if (c.experts == 0) return;
        const ok = c.experts >= 2 and c.experts <= 256 and
            c.topk >= 1 and c.topk <= 4 and c.topk <= c.experts and
            c.d_exp >= 16 and c.d_exp % 4 == 0 and
            c.balance_weight >= 0 and c.bal_ema > 0 and c.bal_ema <= 1.0 and
            c.topic_ema >= 0 and c.topic_ema <= 1.0 and
            (!c.topic_only or c.topic_ema > 0);
        if (!ok) return error.InvalidConfig;
    }

    /// Forward FLOPs per chunk added by one MoE layer (router + top-k expert FFNs).
    pub fn flopsPerChunk(c: MoeConfig, d: u32) f64 {
        if (!c.enabled()) return 0;
        const df: f64 = @floatFromInt(d);
        const ef: f64 = @floatFromInt(c.experts);
        const kf: f64 = @floatFromInt(c.topk);
        const hf: f64 = @floatFromInt(c.d_exp);
        const r_mult: f64 = if (c.topic_ema > 0 and !c.topic_only) 4.0 else 2.0;
        return r_mult * df * ef + 4.0 * kf * df * hf;
    }
};

/// JSON-serialisable mirror of MoeConfig (for summary.json -> online.zig).
pub const SummaryMoe = struct {
    experts: u32 = 0,
    topk: u32 = 2,
    d_exp: u32 = 192,
    balance_weight: f32 = 0.01,
    bal_ema: f32 = 0.01,
    topic_ema: f32 = 0.0,
    topic_only: bool = false,

    pub fn fromConfig(c: MoeConfig) SummaryMoe {
        return .{
            .experts = c.experts,
            .topk = c.topk,
            .d_exp = c.d_exp,
            .balance_weight = c.balance_weight,
            .bal_ema = c.bal_ema,
            .topic_ema = c.topic_ema,
            .topic_only = c.topic_only,
        };
    }

    pub fn toConfig(m: ?SummaryMoe) MoeConfig {
        const s = m orelse return .{};
        return .{
            .experts = s.experts,
            .topk = s.topk,
            .d_exp = s.d_exp,
            .balance_weight = s.balance_weight,
            .bal_ema = s.bal_ema,
            .topic_ema = s.topic_ema,
            .topic_only = s.topic_only,
        };
    }
};

pub const MoeLayerParams = struct {
    wr: Tensor, // [d, E] (local router, or pure-topic router when topic_only == true)
    wrt: Tensor, // [d, E] (topic router when topic_ema > 0 and !topic_only; empty otherwise)
    w1: Tensor, // [E * d, d_exp] (contiguous E blocks of [d, d_exp])
    w2: Tensor, // [E * d_exp, d] (contiguous E blocks of [d_exp, d])
};

pub fn initLayout(gpa: std.mem.Allocator, off: *usize, list: *std.ArrayList(Tensor), n_layers: usize, d: usize, c: MoeConfig) ![]MoeLayerParams {
    if (!c.enabled() or n_layers == 0) return &.{};
    const T = struct {
        fn t(o: *usize, l: *std.ArrayList(Tensor), a: std.mem.Allocator, rows: usize, cols: usize, decay: bool) !Tensor {
            const r: Tensor = .{ .off = o.*, .rows = rows, .cols = cols, .decay = decay };
            o.* += std.mem.alignForward(usize, rows * cols, 4);
            try l.append(a, r);
            return r;
        }
    };
    const E: usize = c.experts;
    const de: usize = c.d_exp;
    const has_wrt = c.topic_ema > 0 and !c.topic_only;
    const out = try gpa.alloc(MoeLayerParams, n_layers);
    errdefer gpa.free(out);
    for (out) |*lp| {
        const wr = try T.t(off, list, gpa, d, E, true);
        const wrt: Tensor = if (has_wrt) try T.t(off, list, gpa, d, E, true) else .{ .off = off.*, .rows = 0, .cols = 0, .decay = false };
        lp.* = .{
            .wr = wr,
            .wrt = wrt,
            .w1 = try T.t(off, list, gpa, E * d, de, true),
            .w2 = try T.t(off, list, gpa, E * de, d, true),
        };
    }
    return out;
}

/// Residual-scale expert down-projections `w2` (called from bdet_config.initParams after generic N(0, 0.02) init).
pub fn scaleInitParams(layers: []const MoeLayerParams, params: []f32, resid_scale: f64) void {
    const s: f32 = @floatCast(resid_scale);
    for (layers) |lp| {
        for (params[lp.w2.off..][0..lp.w2.len()]) |*x| x.* *= s;
    }
}

const LayerState = struct {
    probs: Buf, // [max_n, E]
    topk_idx: IBuf, // [max_n, K]
    topk_w: Buf, // [max_n, K]
    pair_pos: IBuf, // [max_n, K]
    a_perm: Buf, // [max_n * K, d_exp]
    u_perm: Buf, // [max_n * K, d_exp]
    y_perm: Buf, // [max_n * K, d]
    bank_f: Buf, // [E]
    bank_p: Buf, // [E]
    bank_f_ema: Buf, // [E]
    offsets: IBuf, // [E + 1] (offsets[E] = tot_valid on GPU; zero DtoH sync)
    tile_exp: IBuf, // [max_tiles]
    tile_row0: IBuf, // [max_tiles]
    tile_rows: IBuf, // [max_tiles]
    n_tiles: IBuf, // [1]
    n_valid: usize = 1,
};

pub const SlowMoE = struct {
    gpa: std.mem.Allocator,
    c: MoeConfig,
    d: usize,
    max_n: usize,
    params: []const MoeLayerParams,
    layers: []LayerState,
    // Shared scratch across MoE layers (reused per layer in forward & backward)
    r_logits: Buf, // [max_n, E]
    dr_logits: Buf, // [max_n, E]
    s_topic: Buf, // [max_n, d] (when topic_ema > 0)
    ds_topic: Buf, // [max_n, d] (when topic_ema > 0)
    x_perm: Buf, // [max_n * K, d]
    dy_perm: Buf, // [max_n * K, d]
    du_perm: Buf, // [max_n * K, d_exp]
    dx_perm: Buf, // [max_n * K, d]
    dtopk_w: Buf, // [max_n, K]
    counts: IBuf, // [E]
    cursor: IBuf, // [E]
    host_f: []f32, // [E]
    host_p: []f32, // [E]
    /// N21 residual scale on SlowMoE output combine (`1.0` normal; `< 1.0` when damped on episodic prefix hits).
    moe_scale: f32 = 1.0,
    /// N21 optional stiffness-aware free-expert steering strength for live consolidation sequences (`0.0` = off).
    free_reg: f32 = 0.0,
    /// Device buffer `[L * E]` of per-expert stiffness scales (`0..1`), set transiently during consolidation backward.
    free_stiff: ?Buf = null,
    /// Number of leading sequences in the current batch that receive free-expert repulsion (excludes anchor slots).
    free_live_seqs: usize = 0,
    /// N22 optional zero-initialized prototype-routed additive LoRA-MoE domain bank.
    addon: ?*addonmod.AddonMoE = null,
    /// Optional per-layer topic-EMA host capture buffer (used once per live doc by `extractTopicMean`).
    capture_topics: ?[][]f32 = null,

    pub fn init(gpa: std.mem.Allocator, arena: *ops.DevArena, dev: *Device, c: MoeConfig, d: usize, max_n: usize, params: []const MoeLayerParams) !SlowMoE {
        const E: usize = c.experts;
        const K: usize = c.topk;
        const de: usize = c.d_exp;
        const L = params.len;
        const max_tiles: usize = E + (max_n * K + 15) / 16;
        const layers = try gpa.alloc(LayerState, L);
        errdefer gpa.free(layers);

        const init_f = try gpa.alloc(f32, E);
        defer gpa.free(init_f);
        @memset(init_f, 1.0 / @as(f32, @floatFromInt(E)));

        for (layers) |*st| {
            st.* = .{
                .probs = try arena.f32s(max_n * E),
                .topk_idx = try arena.i32s(max_n * K),
                .topk_w = try arena.f32s(max_n * K),
                .pair_pos = try arena.i32s(max_n * K),
                .a_perm = try arena.f32s(max_n * K * de),
                .u_perm = try arena.f32s(max_n * K * de),
                .y_perm = try arena.f32s(max_n * K * d),
                .bank_f = try arena.f32s(E),
                .bank_p = try arena.f32s(E),
                .bank_f_ema = try arena.f32s(E),
                .offsets = try arena.i32s(E + 1),
                .tile_exp = try arena.i32s(max_tiles),
                .tile_row0 = try arena.i32s(max_tiles),
                .tile_rows = try arena.i32s(max_tiles),
                .n_tiles = try arena.i32s(1),
            };
            try dev.upload(f32, st.bank_f_ema, init_f);
        }
        const host_f = try gpa.alloc(f32, E);
        errdefer gpa.free(host_f);
        const host_p = try gpa.alloc(f32, E);
        errdefer gpa.free(host_p);

        return .{
            .gpa = gpa,
            .c = c,
            .d = d,
            .max_n = max_n,
            .params = params,
            .layers = layers,
            .r_logits = try arena.f32s(max_n * E),
            .dr_logits = try arena.f32s(max_n * E),
            .s_topic = if (c.topic_ema > 0) try arena.f32s(max_n * d) else .{},
            .ds_topic = if (c.topic_ema > 0) try arena.f32s(max_n * d) else .{},
            .x_perm = try arena.f32s(max_n * K * d),
            .dy_perm = try arena.f32s(max_n * K * d),
            .du_perm = try arena.f32s(max_n * K * de),
            .dx_perm = try arena.f32s(max_n * K * d),
            .dtopk_w = try arena.f32s(max_n * K),
            .counts = try arena.i32s(E),
            .cursor = try arena.i32s(E),
            .host_f = host_f,
            .host_p = host_p,
        };
    }

    pub fn deinit(self: *SlowMoE) void {
        self.gpa.free(self.layers);
        self.gpa.free(self.host_f);
        self.gpa.free(self.host_p);
    }

    fn t(b: Buf, tensor: Tensor) Buf {
        return b.slice(tensor.off, tensor.len());
    }

    /// Forward pass for `main_hi` layer `l`: computes sparse routed expert FFN on `h2` (`[N, d]`)
    /// and accumulates its weighted output into `x_out` (`[N, d]`).
    pub fn forwardLayer(
        self: *SlowMoE,
        l: usize,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        h2: Buf,
        x_out: Buf,
        N: usize,
        ccount_ptr: u64,
        doc_tc: usize,
        n_valid: usize,
        want_grad: bool,
    ) !void {
        const E: usize = self.c.experts;
        const K: usize = self.c.topk;
        const d = self.d;
        const de: usize = self.c.d_exp;
        const lp = self.params[l];
        const st = &self.layers[l];
        const nv = @max(@as(usize, 1), n_valid);
        st.n_valid = nv;

        // 1. Router logits [N, E] (local, hybrid, or pure causal topic-EMA) + top-k softmax selection
        if (self.c.topic_ema > 0) {
            const B_cur = N / doc_tc;
            try dev.launch(k.moe_topic_ema_fwd, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
                h2.ptr, self.s_topic.ptr, ccount_ptr, ci(B_cur), ci(doc_tc), ci(d), self.c.topic_ema,
            });
            if (self.c.topic_only) {
                try dev.gemm(false, false, N, E, d, 1, self.s_topic, t(P, lp.wr), 0, self.r_logits);
            } else {
                try dev.gemm(false, false, N, E, d, 1, h2, t(P, lp.wr), 0, self.r_logits);
                try dev.gemm(false, false, N, E, d, 1, self.s_topic, t(P, lp.wrt), 1, self.r_logits);
            }
        } else {
            try dev.gemm(false, false, N, E, d, 1, h2, t(P, lp.wr), 0, self.r_logits);
        }
        try dev.zero(f32, st.bank_f);
        try dev.zero(f32, st.bank_p);
        try dev.launch(k.fm_route_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
            self.r_logits.ptr, st.probs.ptr, st.topk_idx.ptr, st.topk_w.ptr,
            st.bank_f.ptr,     st.bank_p.ptr, ci(N),           ci(E),
            ci(K),             ccount_ptr,    ci(doc_tc),      ci(nv),
        });
        if (want_grad) {
            try dev.launch(k.fm_ema_update, grid1(E, 64), .{ 64, 1, 1 }, 0, .{
                st.bank_f_ema.ptr, st.bank_f.ptr, self.c.bal_ema, ci(E),
            });
        }

        // 2. Permute tokens into contiguous per-expert buckets + build GPU tile schedule (zero DtoH sync)
        const nk = N * K;
        const max_tiles: usize = @max(@as(usize, 1), @min(E + (nk + 15) / 16, nk));
        try dev.zero(i32, self.counts);
        try dev.launch(k.moe_count, grid1(nk, 256), .{ 256, 1, 1 }, 0, .{ st.topk_idx.ptr, self.counts.ptr, ci(nk) });
        try dev.launch(k.moe_schedule, .{ 1, 1, 1 }, .{ 1, 1, 1 }, 0, .{
            self.counts.ptr, st.offsets.ptr, self.cursor.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(E),
        });
        try dev.launch(k.moe_assign_pos, grid1(nk, 256), .{ 256, 1, 1 }, 0, .{ st.topk_idx.ptr, self.cursor.ptr, st.pair_pos.ptr, ci(nk) });
        try dev.launch(k.moe_gather_rows, grid1(nk * d, 256), .{ 256, 1, 1 }, 0, .{
            h2.ptr, st.pair_pos.ptr, self.x_perm.ptr, ci(N), ci(K), ci(d),
        });

        // 3-5. Zero-sync single-launch grouped W1 -> GELU -> W2 (FP16 Tensor Cores with shadow weights, or strict FP32)
        const w1_f16 = if (dev.fp16_tc) dev.shadowPtr(t(P, lp.w1), lp.w1.len(), 1.0) else null;
        const w2_f16 = if (dev.fp16_tc) dev.shadowPtr(t(P, lp.w2), lp.w2.len(), 1.0) else null;
        const tot_valid_ptr = st.offsets.slice(E, 1).ptr;
        if (w1_f16 != null and w2_f16 != null) {
            try dev.launch(k.moe_grouped_nn_f16, .{ @intCast((de + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                self.x_perm.ptr, w1_f16.?, st.a_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(d), ci(de),
            });
            try dev.launch(k.moe_gelu_fwd, grid1(nk * de, 256), .{ 256, 1, 1 }, 0, .{
                st.a_perm.ptr, st.u_perm.ptr, tot_valid_ptr, ci(de),
            });
            try dev.launch(k.moe_grouped_nn_f16, .{ @intCast((d + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                st.u_perm.ptr, w2_f16.?, st.y_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(de), ci(d),
            });
        } else {
            try dev.launch(k.moe_grouped_nn_f32, .{ @intCast((de + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                self.x_perm.ptr, t(P, lp.w1).ptr, st.a_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(d), ci(de),
            });
            try dev.launch(k.moe_gelu_fwd, grid1(nk * de, 256), .{ 256, 1, 1 }, 0, .{
                st.a_perm.ptr, st.u_perm.ptr, tot_valid_ptr, ci(de),
            });
            try dev.launch(k.moe_grouped_nn_f32, .{ @intCast((d + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                st.u_perm.ptr, t(P, lp.w2).ptr, st.y_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(de), ci(d),
            });
        }

        // 6. Weighted residual combine into x_out
        try dev.launch(k.moe_combine_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{
            st.y_perm.ptr, st.pair_pos.ptr, st.topk_w.ptr, x_out.ptr, ci(N), ci(K), ci(d), self.moe_scale,
        });
        if (self.c.topic_ema > 0) {
            if (self.capture_topics) |ct| {
                const tmp_s = try self.gpa.alloc(f32, N * d);
                defer self.gpa.free(tmp_s);
                try dev.download(f32, tmp_s, self.s_topic.slice(0, N * d));
                const dst = ct[l];
                @memset(dst, 0);
                // Mean over second half of chunks (where topic EMA has settled!)
                const t0: usize = N / 2;
                const cnt: f32 = @floatFromInt(@max(@as(usize, 1), N - t0));
                for (t0..N) |ti| {
                    const row = tmp_s[ti * d ..][0..d];
                    for (0..d) |c_i| dst[c_i] += row[c_i];
                }
                const inv: f32 = 1.0 / cnt;
                for (0..d) |c_i| dst[c_i] *= inv;
            }
            if (self.addon) |ad| {
                try ad.forwardLayer(l, k, self.s_topic, h2, x_out, N, ccount_ptr, doc_tc, true);
            }
        }
    }

    /// Single-chunk KV-cached decode forward for `n_act` active sequences at variable chunk positions.
    /// Updates per-layer `s_topic_state` (`[B_max, d]`) when `topic_ema > 0` and accumulates routed
    /// expert outputs into `x_out` (`[n_act, d]`).
    pub fn forwardStep(
        self: *SlowMoE,
        l: usize,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        h2: Buf,
        x_out: Buf,
        n_act: usize,
        act_seq: IBuf,
        act_cpos: IBuf,
        s_topic_state: Buf,
    ) !void {
        const E: usize = self.c.experts;
        const K: usize = self.c.topk;
        const d = self.d;
        const de: usize = self.c.d_exp;
        const lp = self.params[l];
        const st = &self.layers[l];
        std.debug.assert(n_act > 0 and n_act <= self.max_n);

        if (self.c.topic_ema > 0) {
            try dev.launch(k.moe_topic_ema_step, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                h2.ptr, s_topic_state.ptr, self.s_topic.ptr, act_seq.ptr, act_cpos.ptr, ci(n_act), ci(d), self.c.topic_ema,
            });
            if (self.c.topic_only) {
                try dev.gemm(false, false, n_act, E, d, 1, self.s_topic, t(P, lp.wr), 0, self.r_logits);
            } else {
                try dev.gemm(false, false, n_act, E, d, 1, h2, t(P, lp.wr), 0, self.r_logits);
                try dev.gemm(false, false, n_act, E, d, 1, self.s_topic, t(P, lp.wrt), 1, self.r_logits);
            }
        } else {
            try dev.gemm(false, false, n_act, E, d, 1, h2, t(P, lp.wr), 0, self.r_logits);
        }
        try dev.zero(f32, st.bank_f);
        try dev.zero(f32, st.bank_p);
        try dev.launch(k.fm_route_fwd, grid1(n_act * 32, 256), .{ 256, 1, 1 }, 0, .{
            self.r_logits.ptr, st.probs.ptr, st.topk_idx.ptr, st.topk_w.ptr,
            st.bank_f.ptr,     st.bank_p.ptr, ci(n_act),       ci(E),
            ci(K),             @as(u64, 0),  ci(1),           ci(n_act),
        });

        const nk = n_act * K;
        const max_tiles: usize = @max(@as(usize, 1), @min(E + (nk + 15) / 16, nk));
        try dev.zero(i32, self.counts);
        try dev.launch(k.moe_count, grid1(nk, 256), .{ 256, 1, 1 }, 0, .{ st.topk_idx.ptr, self.counts.ptr, ci(nk) });
        try dev.launch(k.moe_schedule, .{ 1, 1, 1 }, .{ 1, 1, 1 }, 0, .{
            self.counts.ptr, st.offsets.ptr, self.cursor.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(E),
        });
        try dev.launch(k.moe_assign_pos, grid1(nk, 256), .{ 256, 1, 1 }, 0, .{ st.topk_idx.ptr, self.cursor.ptr, st.pair_pos.ptr, ci(nk) });
        try dev.launch(k.moe_gather_rows, grid1(nk * d, 256), .{ 256, 1, 1 }, 0, .{
            h2.ptr, st.pair_pos.ptr, self.x_perm.ptr, ci(n_act), ci(K), ci(d),
        });

        const w1_f16 = if (dev.fp16_tc) dev.shadowPtr(t(P, lp.w1), lp.w1.len(), 1.0) else null;
        const w2_f16 = if (dev.fp16_tc) dev.shadowPtr(t(P, lp.w2), lp.w2.len(), 1.0) else null;
        const tot_valid_ptr = st.offsets.slice(E, 1).ptr;
        if (w1_f16 != null and w2_f16 != null) {
            try dev.launch(k.moe_grouped_nn_f16, .{ @intCast((de + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                self.x_perm.ptr, w1_f16.?, st.a_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(d), ci(de),
            });
            try dev.launch(k.moe_gelu_fwd, grid1(nk * de, 256), .{ 256, 1, 1 }, 0, .{
                st.a_perm.ptr, st.u_perm.ptr, tot_valid_ptr, ci(de),
            });
            try dev.launch(k.moe_grouped_nn_f16, .{ @intCast((d + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                st.u_perm.ptr, w2_f16.?, st.y_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(de), ci(d),
            });
        } else {
            try dev.launch(k.moe_grouped_nn_f32, .{ @intCast((de + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                self.x_perm.ptr, t(P, lp.w1).ptr, st.a_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(d), ci(de),
            });
            try dev.launch(k.moe_gelu_fwd, grid1(nk * de, 256), .{ 256, 1, 1 }, 0, .{
                st.a_perm.ptr, st.u_perm.ptr, tot_valid_ptr, ci(de),
            });
            try dev.launch(k.moe_grouped_nn_f32, .{ @intCast((d + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                st.u_perm.ptr, t(P, lp.w2).ptr, st.y_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(de), ci(d),
            });
        }

        try dev.launch(k.moe_combine_fwd, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
            st.y_perm.ptr, st.pair_pos.ptr, st.topk_w.ptr, x_out.ptr, ci(n_act), ci(K), ci(d), self.moe_scale,
        });
        if (self.c.topic_ema > 0) {
            if (self.addon) |ad| {
                try ad.forwardLayer(l, k, self.s_topic, h2, x_out, n_act, 0, 1, false);
            }
        }
    }

    /// Backward pass for `main_hi` layer `l`: writes parameter gradients into `G` (must be zeroed)
    /// and accumulates (`+=`) `d(h2)` into `dh2`.
    pub fn backwardLayer(
        self: *SlowMoE,
        l: usize,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        G: Buf,
        h2: Buf,
        dx_out: Buf,
        dh2: Buf,
        N: usize,
        ccount_ptr: u64,
        doc_tc: usize,
    ) !void {
        return self.backwardLayerEx(l, dev, k, P, G, h2, dx_out, dh2, N, ccount_ptr, doc_tc, false, false, true, false);
    }

    /// N25 exact scoped backward for `main_hi` layer `l`:
    ///   - `skip_expert_grads`: skip `dW1`/`dW2` (`moe_grouped_tn`) and `x_perm` gather (`addon_only`).
    ///   - `skip_router_grads`: skip `dW_r` (and `dW_rt` unless `allow_wrt` is true).
    ///   - `stop_dh2`: caller discards `dh2` (bottom trainable layer `l == 0`), so skip `dx_perm`,
    ///     `moe_scatter_bwd`, and input-gradient router propagation while keeping all requested param grads exact.
    pub fn backwardLayerEx(
        self: *SlowMoE,
        l: usize,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        G: Buf,
        h2: Buf,
        dx_out: Buf,
        dh2: Buf,
        N: usize,
        ccount_ptr: u64,
        doc_tc: usize,
        skip_expert_grads: bool,
        skip_router_grads: bool,
        allow_wrt: bool,
        stop_dh2: bool,
    ) !void {
        const E: usize = self.c.experts;
        const K: usize = self.c.topk;
        const d = self.d;
        const de: usize = self.c.d_exp;
        const lp = self.params[l];
        const st = &self.layers[l];
        const nk = N * K;
        const max_tiles: usize = @max(@as(usize, 1), @min(E + (nk + 15) / 16, nk));
        const tot_valid_ptr = st.offsets.slice(E, 1).ptr;
        const need_router_bwd = !stop_dh2 or !skip_router_grads or (allow_wrt and self.c.topic_ema > 0 and !self.c.topic_only);

        // 1. Backward through weighted combine -> dy_perm, dtopk_w (needed unless skipping both expert grads, dh2, and router)
        if (!skip_expert_grads or !stop_dh2 or need_router_bwd) {
            try dev.launch(k.moe_combine_bwd, grid1(nk * 32, 256), .{ 256, 1, 1 }, 0, .{
                dx_out.ptr, st.y_perm.ptr, st.pair_pos.ptr, st.topk_w.ptr, self.dy_perm.ptr, self.dtopk_w.ptr, ci(N), ci(K), ci(d), self.moe_scale,
            });
        }

        // 2. Re-gather x_perm from h2 only when computing expert W1 weight gradients
        if (!skip_expert_grads) {
            try dev.launch(k.moe_gather_rows, grid1(nk * d, 256), .{ 256, 1, 1 }, 0, .{
                h2.ptr, st.pair_pos.ptr, self.x_perm.ptr, ci(N), ci(K), ci(d),
            });
        }

        // 3-5. Zero-sync single-launch grouped W2 bwd -> GELU bwd -> W1 bwd
        const need_expert_bwd = !skip_expert_grads or !stop_dh2;
        if (need_expert_bwd) {
            const w1_f16 = if (dev.fp16_tc) dev.shadowPtr(t(P, lp.w1), lp.w1.len(), 1.0) else null;
            const w2_f16 = if (dev.fp16_tc) dev.shadowPtr(t(P, lp.w2), lp.w2.len(), 1.0) else null;
            if (w1_f16 != null and w2_f16 != null) {
                if (!skip_expert_grads) {
                    try dev.launch(k.moe_grouped_tn_f16, .{ @intCast((d + 63) / 64), @intCast((de + 15) / 16), @intCast(E) }, .{ 128, 1, 1 }, 0, .{
                        st.u_perm.ptr, self.dy_perm.ptr, t(G, lp.w2).ptr, st.offsets.ptr, ci(de), ci(d),
                    });
                }
                try dev.launch(k.moe_grouped_nt_f16, .{ @intCast((de + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                    self.dy_perm.ptr, w2_f16.?, self.du_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(d), ci(de),
                });
                try dev.launch(k.moe_gelu_bwd, grid1(nk * de, 256), .{ 256, 1, 1 }, 0, .{
                    st.a_perm.ptr, self.du_perm.ptr, tot_valid_ptr, ci(de),
                });
                if (!skip_expert_grads) {
                    try dev.launch(k.moe_grouped_tn_f16, .{ @intCast((de + 63) / 64), @intCast((d + 15) / 16), @intCast(E) }, .{ 128, 1, 1 }, 0, .{
                        self.x_perm.ptr, self.du_perm.ptr, t(G, lp.w1).ptr, st.offsets.ptr, ci(d), ci(de),
                    });
                }
                if (!stop_dh2) {
                    try dev.launch(k.moe_grouped_nt_f16, .{ @intCast((d + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                        self.du_perm.ptr, w1_f16.?, self.dx_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(de), ci(d),
                    });
                }
            } else {
                if (!skip_expert_grads) {
                    try dev.launch(k.moe_grouped_tn_f32, .{ @intCast((d + 31) / 32), @intCast((de + 15) / 16), @intCast(E) }, .{ 128, 1, 1 }, 0, .{
                        st.u_perm.ptr, self.dy_perm.ptr, t(G, lp.w2).ptr, st.offsets.ptr, ci(de), ci(d),
                    });
                }
                try dev.launch(k.moe_grouped_nt_f32, .{ @intCast((de + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                    self.dy_perm.ptr, t(P, lp.w2).ptr, self.du_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(d), ci(de),
                });
                try dev.launch(k.moe_gelu_bwd, grid1(nk * de, 256), .{ 256, 1, 1 }, 0, .{
                    st.a_perm.ptr, self.du_perm.ptr, tot_valid_ptr, ci(de),
                });
                if (!skip_expert_grads) {
                    try dev.launch(k.moe_grouped_tn_f32, .{ @intCast((de + 31) / 32), @intCast((d + 15) / 16), @intCast(E) }, .{ 128, 1, 1 }, 0, .{
                        self.x_perm.ptr, self.du_perm.ptr, t(G, lp.w1).ptr, st.offsets.ptr, ci(d), ci(de),
                    });
                }
                if (!stop_dh2) {
                    try dev.launch(k.moe_grouped_nt_f32, .{ @intCast((d + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
                        self.du_perm.ptr, t(P, lp.w1).ptr, self.dx_perm.ptr, st.tile_exp.ptr, st.tile_row0.ptr, st.tile_rows.ptr, st.n_tiles.ptr, ci(de), ci(d),
                    });
                }
            }
        }

        // 6. Scatter dx_perm back into dh2 (+=) when propagating below this layer
        if (!stop_dh2) {
            try dev.launch(k.moe_scatter_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{
                self.dx_perm.ptr, st.pair_pos.ptr, dh2.ptr, ci(N), ci(K), ci(d),
            });
        }
        if (self.c.topic_ema > 0) {
            if (self.addon) |ad| {
                try ad.backwardLayer(l, k, h2, dx_out, dh2, N);
            }
        }

        // 7. Router backward (including Switch load-balancing gradient) -> dW_r[, dW_rt] and dh2 += ...
        if (!need_router_bwd) return;
        const f_src = if (self.c.bal_ema >= 1.0) st.bank_f else st.bank_f_ema;
        try dev.launch(k.fm_route_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
            st.probs.ptr,    st.topk_idx.ptr, st.topk_w.ptr, self.dtopk_w.ptr,
            f_src.ptr,       self.dr_logits.ptr, ci(N),      ci(E),
            ci(K),           self.c.balance_weight, ccount_ptr, ci(doc_tc),
            ci(st.n_valid),
        });
        if (self.free_reg > 0.0 and self.free_live_seqs > 0) {
            if (self.free_stiff) |fs| {
                try dev.launch(k.moe_router_free_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
                    st.probs.ptr, fs.slice(l * E, E).ptr, self.dr_logits.ptr, ci(N), ci(E),
                    self.free_reg, ci(self.free_live_seqs), ccount_ptr, ci(doc_tc),
                });
            }
        }
        if (self.c.topic_ema > 0) {
            const B_cur = N / doc_tc;
            const need_topic_vec = !skip_router_grads or (allow_wrt and !self.c.topic_only);
            if (need_topic_vec) {
                try dev.launch(k.moe_topic_ema_fwd, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
                    h2.ptr, self.s_topic.ptr, ccount_ptr, ci(B_cur), ci(doc_tc), ci(d), self.c.topic_ema,
                });
            }
            if (self.c.topic_only) {
                if (!skip_router_grads) try dev.gemm(true, false, d, E, N, 1, self.s_topic, self.dr_logits, 0, t(G, lp.wr));
                if (!stop_dh2) try dev.gemm(false, true, N, d, E, 1, self.dr_logits, t(P, lp.wr), 0, self.ds_topic);
            } else {
                if (!skip_router_grads) try dev.gemm(true, false, d, E, N, 1, h2, self.dr_logits, 0, t(G, lp.wr));
                if (!stop_dh2) try dev.gemm(false, true, N, d, E, 1, self.dr_logits, t(P, lp.wr), 1, dh2);
                if (!skip_router_grads or allow_wrt) try dev.gemm(true, false, d, E, N, 1, self.s_topic, self.dr_logits, 0, t(G, lp.wrt));
                if (!stop_dh2) try dev.gemm(false, true, N, d, E, 1, self.dr_logits, t(P, lp.wrt), 0, self.ds_topic);
            }
            if (!stop_dh2) {
                try dev.launch(k.moe_topic_ema_bwd, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
                    self.ds_topic.ptr, dh2.ptr, ccount_ptr, ci(B_cur), ci(doc_tc), ci(d), self.c.topic_ema,
                });
            }
        } else {
            if (!skip_router_grads) try dev.gemm(true, false, d, E, N, 1, h2, self.dr_logits, 0, t(G, lp.wr));
            if (!stop_dh2) try dev.gemm(false, true, N, d, E, 1, self.dr_logits, t(P, lp.wr), 1, dh2);
        }
    }

    /// Total Switch load-balancing loss summed across all MoE layers.
    pub fn balanceLoss(self: *const SlowMoE, dev: *Device) !f64 {
        if (!self.c.enabled() or self.c.balance_weight <= 0) return 0;
        const E: usize = self.c.experts;
        var tot: f64 = 0;
        for (self.layers) |st| {
            const f_src = if (self.c.bal_ema >= 1.0) st.bank_f else st.bank_f_ema;
            try dev.download(f32, self.host_f, f_src);
            try dev.download(f32, self.host_p, st.bank_p);
            var s: f64 = 0;
            for (0..E) |e| s += @as(f64, self.host_f[e]) * @as(f64, self.host_p[e]);
            tot += @as(f64, self.c.balance_weight) * @as(f64, @floatFromInt(E)) * s;
        }
        return tot;
    }
};
