//! Fast associative memory layer (N4, persistent-learning plan v0.1 Section 5.2).
//!
//! Sits between Transformer blocks (e.g. after layer L/2) and maintains a persistent state M
//! across documents within a stream. Supports two geometries under one L2-normalized gated
//! delta-rule formulation:
//!
//!   1. Dense multi-head (`topk == 0`): H heads, each with M^(h) in R^{d_k x d_v} and its own
//!      (q, k, v, beta, [gamma]) projections.
//!        y_{t,h} = M_{t-1}^{(h)T} q_{t,h}
//!        e_{t,h} = v_{t,h} - M_{t-1}^{(h)T} k_{t,h}
//!        M_t^{(h)} = gamma_{t,h} M_{t-1}^{(h)} + beta_{t,h} k_{t,h} e_{t,h}^T
//!
//!   2. Sparse top-r routed banks (`topk > 0`): G banks M^(h) in R^{d_k x d_v} sharing (q, k, v,
//!      beta, [gamma]), addressed by a learned top-r softmax router from the residual stream with
//!      Switch-style load balancing. Only the r active banks are read/written per byte (zero
//!      interference on the other G - r banks).
//!
//! Exact chunked-replay backward: M is checkpointed every `ckpt_stride` (16) tokens during forward
//! and replayed forward in shared memory inside each chunk during backward using saved e_t,
//! avoiding any division by gamma_t (exact to fp32 precision for arbitrary sequence length and decay).

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const ops = @import("ops.zig");
const Rng = @import("../core/rng.zig").Rng;
const Device = gpu.Device;
const Buf = ops.Buf;
const IBuf = ops.IBuf;
const Tensor = cfgmod.Tensor;
const grid1 = ops.grid1;
const ci = ops.ci;

pub const ckpt_stride: usize = 16;

pub const MemConfig = struct {
    /// Number of heads (dense, topk == 0) or banks (routed, topk > 0). 0 = disabled.
    heads: u32 = 0,
    /// Key / query dim per head or bank (<= 32; 16 or 32 typical).
    d_k: u32 = 32,
    /// Value dim per head or bank (<= 16; 8 or 16 typical).
    d_v: u32 = 16,
    /// 0 = dense multi-head; 1..4 = top-r sparse-routed banked delta rule.
    topk: u32 = 0,
    /// Quantize persistent state M to fp16 between segments/documents (legacy flag; superseded by state_bits).
    fp16_state: bool = true,
    /// Persistent state precision in bits: 32 (f32), 16 (fp16), 8 (per-bank symmetric int8 + fp16 scale).
    /// 0 means infer from `fp16_state` (backwards-compatible with older summary.json files).
    state_bits: u8 = 0,
    /// Optional learned decay gate gamma in (0.5, 1.0); false = gamma == 1 (no decay).
    decay: bool = false,
    /// Switch load-balancing auxiliary loss weight (routed mode only).
    balance_weight: f32 = 0.01,
    /// EMA decay rate for routed bank usage `bank_f_ema` (1.0 = instantaneous per-step).
    bal_ema: f32 = 0.01,
    /// L1 sparsity penalty on write gate beta: `write_l1 * mean(beta)` (nats) during writes.
    write_l1: f32 = 0.0,
    /// Soft readout norm: use eps = 1.0 in readout RMSNorm (`y * go / sqrt(mean(y^2) + 1)`),
    /// eliminating the M=0 discontinuity, control drift, and write_l1 scale-cheating loophole.
    soft_norm: bool = false,
    /// Insertion depth: 0 = auto (n_layers / 2); 1..n_layers-1 = after that Transformer layer.
    layer: u32 = 0,
    /// Initial write-gate bias (sigmoid(-2) ~ 0.12; -4.5 ~ 0.011 preserves intro headers).
    beta_bias_init: f32 = -2.0,
    /// Initial decay-gate bias when decay == true (0.5 + 0.5*sigmoid(4) ~ 0.991).
    gamma_bias_init: f32 = 4.0,

    pub fn enabled(c: MemConfig) bool {
        return c.heads > 0;
    }

    pub fn insertAfter(c: MemConfig, n_layers: u32) usize {
        return if (c.layer == 0) @max(@as(usize, 1), @as(usize, n_layers) / 2) else @as(usize, c.layer);
    }

    pub fn isRouted(c: MemConfig) bool {
        return c.heads > 0 and c.topk > 0;
    }

    /// Number of projected (q, k, v, beta, gamma) heads (1 when shared across routed banks).
    pub fn projHeads(c: MemConfig) u32 {
        return if (c.isRouted()) 1 else c.heads;
    }

    pub fn dkTotal(c: MemConfig) usize {
        return @as(usize, c.projHeads()) * c.d_k;
    }

    pub fn dvTotal(c: MemConfig) usize {
        return @as(usize, c.projHeads()) * c.d_v;
    }

    pub fn stateElems(c: MemConfig) usize {
        return @as(usize, c.heads) * c.d_k * c.d_v;
    }

    pub fn effectiveStateBits(c: MemConfig) u8 {
        return if (c.state_bits != 0) c.state_bits else if (c.fp16_state) 16 else 32;
    }

    /// Honest persistent state size in bytes (Gate G6 budget S).
    pub fn storedBytes(c: MemConfig) usize {
        return switch (c.effectiveStateBits()) {
            8 => @as(usize, c.heads) * (@as(usize, c.d_k) * c.d_v + 2), // 1 B/elem + 2 B fp16 scale/bank
            16 => c.stateElems() * 2,
            else => c.stateElems() * 4,
        };
    }

    pub fn validate(c: MemConfig) error{InvalidConfig}!void {
        if (c.heads == 0) return;
        const sb = c.effectiveStateBits();
        const ok = c.d_k >= 4 and c.d_k <= 32 and c.d_v >= 4 and c.d_v <= 16 and
            c.topk <= 4 and c.topk <= c.heads and c.heads <= 512 and
            c.balance_weight >= 0 and c.bal_ema > 0 and c.bal_ema <= 1.0 and
            c.write_l1 >= 0 and (sb == 8 or sb == 16 or sb == 32) and
            (!c.isRouted() or c.heads <= 256);
        if (!ok) return error.InvalidConfig;
    }

    /// Forward FLOPs per byte added by the fast-memory layer (projections + delta rule).
    pub fn flopsPerByte(c: MemConfig, d: u32) f64 {
        if (!c.enabled()) return 0;
        const df: f64 = @floatFromInt(d);
        const dkt: f64 = @floatFromInt(c.dkTotal());
        const dvt: f64 = @floatFromInt(c.dvTotal());
        const hp: f64 = @floatFromInt(c.projHeads());
        const r_proj: f64 = if (c.isRouted()) @floatFromInt(c.heads) else 0;
        const g_proj: f64 = if (c.decay) hp else 0;
        // Linear projections: wq, wk, wv, wb, [wg], [wr], wo (2 MACs each)
        const lin = 2.0 * df * (2.0 * dkt + 2.0 * dvt + hp + g_proj + r_proj);
        // Active delta-rule state ops per byte: read M^T q (2 d_k d_v), read M^T k (2 d_k d_v),
        // update M = gamma M + beta k e^T (3 d_k d_v) -> 7 d_k d_v per active head/bank.
        const active: f64 = @floatFromInt(if (c.isRouted()) c.topk else c.heads);
        const state_ops = 7.0 * active * @as(f64, @floatFromInt(c.d_k)) * @as(f64, @floatFromInt(c.d_v));
        return lin + state_ops;
    }
};

/// JSON-serialisable mirror of MemConfig (for summary.json -> online.zig).
pub const SummaryMem = struct {
    heads: u32 = 0,
    d_k: u32 = 32,
    d_v: u32 = 16,
    topk: u32 = 0,
    fp16_state: bool = true,
    state_bits: u8 = 0,
    decay: bool = false,
    balance_weight: f32 = 0.01,
    bal_ema: f32 = 0.01,
    write_l1: f32 = 0.0,
    soft_norm: bool = false,
    layer: u32 = 0,
    beta_bias_init: f32 = -2.0,
    gamma_bias_init: f32 = 4.0,

    pub fn fromConfig(c: MemConfig) SummaryMem {
        return .{
            .heads = c.heads,
            .d_k = c.d_k,
            .d_v = c.d_v,
            .topk = c.topk,
            .fp16_state = c.effectiveStateBits() == 16,
            .state_bits = c.effectiveStateBits(),
            .decay = c.decay,
            .balance_weight = c.balance_weight,
            .bal_ema = c.bal_ema,
            .write_l1 = c.write_l1,
            .soft_norm = c.soft_norm,
            .layer = c.layer,
            .beta_bias_init = c.beta_bias_init,
            .gamma_bias_init = c.gamma_bias_init,
        };
    }

    pub fn toConfig(m: ?SummaryMem) MemConfig {
        const s = m orelse return .{};
        return .{
            .heads = s.heads,
            .d_k = s.d_k,
            .d_v = s.d_v,
            .topk = s.topk,
            .fp16_state = s.fp16_state,
            .state_bits = s.state_bits,
            .decay = s.decay,
            .balance_weight = s.balance_weight,
            .bal_ema = s.bal_ema,
            .write_l1 = s.write_l1,
            .soft_norm = s.soft_norm,
            .layer = s.layer,
            .beta_bias_init = s.beta_bias_init,
            .gamma_bias_init = s.gamma_bias_init,
        };
    }
};

pub const MemParams = struct {
    gn: Tensor = emptyTensor(0), // [1, d]
    wq: Tensor = emptyTensor(0), // [d, D_k]
    wk: Tensor = emptyTensor(0), // [d, D_k]
    wv: Tensor = emptyTensor(0), // [d, D_v]
    wb: Tensor = emptyTensor(0), // [d, H_proj]
    bb: Tensor = emptyTensor(0), // [1, H_proj]
    wg: Tensor = emptyTensor(0), // [d, H_proj] (if decay)
    bg: Tensor = emptyTensor(0), // [1, H_proj] (if decay)
    wr: Tensor = emptyTensor(0), // [d, G] (if routed)
    go: Tensor = emptyTensor(0), // [1, D_v]
    wo: Tensor = emptyTensor(0), // [D_v, d]

    fn emptyTensor(off: usize) Tensor {
        return .{ .off = off, .rows = 0, .cols = 0, .decay = false };
    }

    pub fn init(off: *usize, d: usize, c: MemConfig) MemParams {
        if (!c.enabled()) return .{};
        const T = struct {
            fn t(o: *usize, rows: usize, cols: usize, decay: bool) Tensor {
                const r: Tensor = .{ .off = o.*, .rows = rows, .cols = cols, .decay = decay };
                o.* += std.mem.alignForward(usize, rows * cols, 4);
                return r;
            }
        }.t;
        const hp: usize = c.projHeads();
        const dk = c.dkTotal();
        const dv = c.dvTotal();
        var mp: MemParams = .{};
        mp.gn = T(off, 1, d, false);
        mp.wq = T(off, d, dk, true);
        mp.wk = T(off, d, dk, true);
        mp.wv = T(off, d, dv, true);
        mp.wb = T(off, d, hp, true);
        mp.bb = T(off, 1, hp, false);
        if (c.decay) {
            mp.wg = T(off, d, hp, true);
            mp.bg = T(off, 1, hp, false);
        }
        if (c.isRouted()) {
            mp.wr = T(off, d, c.heads, true);
        }
        mp.go = T(off, 1, dv, false);
        mp.wo = T(off, dv, d, true);
        return mp;
    }

    pub fn forEach(self: MemParams, ctx: anytype, comptime f: anytype) !void {
        inline for (@typeInfo(MemParams).@"struct".field_names) |name| {
            const t = @field(self, name);
            if (t.len() > 0) try f(ctx, t);
        }
    }

    pub fn count(self: MemParams) usize {
        var n: usize = 0;
        inline for (@typeInfo(MemParams).@"struct".field_names) |name| n += @field(self, name).len();
        return n;
    }

    /// Initialise FastMem parameters (called from config.initParams after the standard pass).
    pub fn initSpecial(self: MemParams, c: MemConfig, params: []f32, resid_scale: f64) void {
        if (!c.enabled()) return;
        // Override write/decay biases (initParams filled rows==1 tensors with 1.0).
        @memset(params[self.bb.off..][0..self.bb.len()], c.beta_bias_init);
        if (c.decay) @memset(params[self.bg.off..][0..self.bg.len()], c.gamma_bias_init);
        // Scale wo like residual output projections (wo, w2).
        for (params[self.wo.off..][0..self.wo.len()]) |*x| x.* = @floatCast(@as(f64, x.*) * resid_scale);
    }
};

/// GPU FastMem layer (owns activations, backward scratch, and persistent stream states).
pub const FastMem = struct {
    c: MemConfig,
    d: usize,
    max_n: usize,
    max_streams: usize,
    mp: MemParams,
    // Forward activations
    u: Buf, // [N, d] RMSNorm(x)
    ru: Buf, // [N]
    q_raw: Buf, // [N, D_k]
    k_raw: Buf, // [N, D_k]
    q: Buf, // [N, D_k]
    k: Buf, // [N, D_k]
    q_inv: Buf, // [N * H_proj]
    k_inv: Buf, // [N * H_proj]
    v: Buf, // [N, D_v]
    b_raw: Buf, // [N, H_proj]
    beta: Buf, // [N, H_proj]
    g_raw: Buf, // [N, H_proj] (if decay)
    gamma: Buf, // [N, H_proj] (if decay)
    // Routed-only forward buffers
    r_logits: Buf, // [N, G]
    r_probs: Buf, // [N, G]
    topk_idx: IBuf, // [N, topk]
    topk_w: Buf, // [N, topk]
    bank_f: Buf, // [G]
    bank_f_ema: Buf, // [G] long-horizon EMA of bank_f for world-level load balancing
    bank_p: Buf, // [G]
    yp_buf: Buf, // [N, topk, d_v]
    // Compacted per-bank CSR buffers (routed mode)
    csr_tile_cnt: IBuf, // [max_streams * max_tiles * G]
    csr_tile_off: IBuf, // [max_streams * max_tiles * G]
    csr_bank_off: IBuf, // [max_streams * G]
    csr_bank_len: IBuf, // [max_streams * G]
    csr_ckpt_off: IBuf, // [max_streams * G]
    csr_bank_evt: IBuf, // [max_n * topk]
    // Shared state & output
    e_buf: Buf, // [N, D_v] (dense) or [N, topk, d_v] (routed)
    y: Buf, // [N, D_v]
    yn: Buf, // [N, D_v]
    ry: Buf, // [N]
    m_init: Buf, // [max_streams, stateElems]
    m_final: Buf, // [max_streams, stateElems]
    m_ckpt: Buf, // [max_streams, n_ckpts_max * stateElems]
    // Backward scratch
    dy: Buf, // [N, D_v]
    dyn: Buf, // [N, D_v]
    dq: Buf, // [N, D_k]
    dk: Buf, // [N, D_k]
    dq_raw: Buf, // [N, D_k]
    dk_raw: Buf, // [N, D_k]
    dv: Buf, // [N, D_v]
    dbeta: Buf, // [N, H_proj]
    db_raw: Buf, // [N, H_proj]
    dgamma: Buf, // [N, H_proj]
    dg_raw: Buf, // [N, H_proj]
    du: Buf, // [N, d]
    ones: Buf, // [N] (for bias grads via gemm)
    // Routed-only backward scratch (per-slot buffers -> zero atomics)
    dq_sl: Buf, // [N, topk, d_k]
    dk_sl: Buf, // [N, topk, d_k]
    dv_sl: Buf, // [N, topk, d_v]
    db_sl: Buf, // [N, topk]
    dg_sl: Buf, // [N, topk]
    dw_sl: Buf, // [N, topk]
    dr_logits: Buf, // [N, G]
    // Per-call state saved for backward
    last_streams: usize = 1,
    last_lseq: usize = 0,
    last_write: bool = false,
    last_bal_loss: f64 = 0,
    last_ccount: u64 = 0,
    last_doc_tc: usize = 0,
    last_n_valid: usize = 0,
    /// Optional intra-document periodic state reset (in chunks/tokens; 0 = off).
    /// Used during single-document long-context curriculum training (N44).
    intra_reset: usize = 0,
    last_intra_reset: usize = 0,

    pub fn init(arena: *ops.DevArena, dev: *Device, c: MemConfig, d: usize, max_n: usize, max_streams: usize, mp: MemParams) !FastMem {
        const empty: Buf = .{ .ptr = 0, .len = 0 };
        const iempty: IBuf = .{ .ptr = 0, .len = 0 };
        var self: FastMem = .{
            .c = c,
            .d = d,
            .max_n = max_n,
            .max_streams = max_streams,
            .mp = mp,
            .u = empty,
            .ru = empty,
            .q_raw = empty,
            .k_raw = empty,
            .q = empty,
            .k = empty,
            .q_inv = empty,
            .k_inv = empty,
            .v = empty,
            .b_raw = empty,
            .beta = empty,
            .g_raw = empty,
            .gamma = empty,
            .r_logits = empty,
            .r_probs = empty,
            .topk_idx = iempty,
            .topk_w = empty,
            .bank_f = empty,
            .bank_f_ema = empty,
            .bank_p = empty,
            .yp_buf = empty,
            .csr_tile_cnt = iempty,
            .csr_tile_off = iempty,
            .csr_bank_off = iempty,
            .csr_bank_len = iempty,
            .csr_ckpt_off = iempty,
            .csr_bank_evt = iempty,
            .e_buf = empty,
            .y = empty,
            .yn = empty,
            .ry = empty,
            .m_init = empty,
            .m_final = empty,
            .m_ckpt = empty,
            .dy = empty,
            .dyn = empty,
            .dq = empty,
            .dk = empty,
            .dq_raw = empty,
            .dk_raw = empty,
            .dv = empty,
            .dbeta = empty,
            .db_raw = empty,
            .dgamma = empty,
            .dg_raw = empty,
            .du = empty,
            .ones = empty,
            .dq_sl = empty,
            .dk_sl = empty,
            .dv_sl = empty,
            .db_sl = empty,
            .dg_sl = empty,
            .dw_sl = empty,
            .dr_logits = empty,
        };
        if (!c.enabled()) return self;
        const hp: usize = c.projHeads();
        const dk = c.dkTotal();
        const dv = c.dvTotal();
        const se = c.stateElems();
        const max_total_ckpts = max_n / ckpt_stride + max_streams;
        self.u = try arena.f32s(max_n * d);
        self.ru = try arena.f32s(max_n);
        self.q_raw = try arena.f32s(max_n * dk);
        self.k_raw = try arena.f32s(max_n * dk);
        self.q = try arena.f32s(max_n * dk);
        self.k = try arena.f32s(max_n * dk);
        self.q_inv = try arena.f32s(max_n * hp);
        self.k_inv = try arena.f32s(max_n * hp);
        self.v = try arena.f32s(max_n * dv);
        self.b_raw = try arena.f32s(max_n * hp);
        self.beta = try arena.f32s(max_n * hp);
        if (c.decay) {
            self.g_raw = try arena.f32s(max_n * hp);
            self.gamma = try arena.f32s(max_n * hp);
            self.dgamma = try arena.f32s(max_n * hp);
            self.dg_raw = try arena.f32s(max_n * hp);
        }
        if (c.isRouted()) {
            const r: usize = c.topk;
            self.r_logits = try arena.f32s(max_n * c.heads);
            self.r_probs = try arena.f32s(max_n * c.heads);
            self.topk_idx = try arena.i32s(max_n * r);
            self.topk_w = try arena.f32s(max_n * r);
            self.bank_f = try arena.f32s(c.heads);
            self.bank_f_ema = try arena.f32s(c.heads);
            self.bank_p = try arena.f32s(c.heads);
            {
                const init_f = try arena.gpa.alloc(f32, c.heads);
                defer arena.gpa.free(init_f);
                @memset(init_f, 1.0 / @as(f32, @floatFromInt(c.heads)));
                try dev.upload(f32, self.bank_f_ema, init_f);
            }
            self.yp_buf = try arena.f32s(max_n * r * c.d_v);
            self.e_buf = try arena.f32s(max_n * r * c.d_v);
            const max_tiles = (max_n + 511) / 512 + max_streams;
            self.csr_tile_cnt = try arena.i32s(max_streams * max_tiles * c.heads);
            self.csr_tile_off = try arena.i32s(max_streams * max_tiles * c.heads);
            self.csr_bank_off = try arena.i32s(max_streams * c.heads);
            self.csr_bank_len = try arena.i32s(max_streams * c.heads);
            self.csr_ckpt_off = try arena.i32s(max_streams * c.heads);
            self.csr_bank_evt = try arena.i32s(max_n * r);
            self.dq_sl = try arena.f32s(max_n * r * c.d_k);
            self.dk_sl = try arena.f32s(max_n * r * c.d_k);
            self.dv_sl = try arena.f32s(max_n * r * c.d_v);
            self.db_sl = try arena.f32s(max_n * r);
            if (c.decay) self.dg_sl = try arena.f32s(max_n * r);
            self.dw_sl = try arena.f32s(max_n * r);
            self.dr_logits = try arena.f32s(max_n * c.heads);
        } else {
            self.e_buf = try arena.f32s(max_n * dv);
        }
        self.y = try arena.f32s(max_n * dv);
        self.yn = try arena.f32s(max_n * dv);
        self.ry = try arena.f32s(max_n);
        self.m_init = try arena.f32s(max_streams * se);
        self.m_final = try arena.f32s(max_streams * se);
        if (c.isRouted()) {
            const max_routed_ckpts = (max_n * c.topk) / ckpt_stride + max_streams * c.heads;
            self.m_ckpt = try arena.f32s(max_routed_ckpts * c.d_k * c.d_v);
        } else {
            self.m_ckpt = try arena.f32s(max_total_ckpts * se);
        }
        try dev.zero(f32, self.m_init);
        try dev.zero(f32, self.m_final);

        self.dy = try arena.f32s(max_n * dv);
        self.dyn = try arena.f32s(max_n * dv);
        self.dq = try arena.f32s(max_n * dk);
        self.dk = try arena.f32s(max_n * dk);
        self.dq_raw = try arena.f32s(max_n * dk);
        self.dk_raw = try arena.f32s(max_n * dk);
        self.dv = try arena.f32s(max_n * dv);
        self.dbeta = try arena.f32s(max_n * hp);
        self.db_raw = try arena.f32s(max_n * hp);
        self.du = try arena.f32s(max_n * d);
        self.ones = try arena.f32s(max_n);
        const ones_h = try arena.gpa.alloc(f32, max_n);
        defer arena.gpa.free(ones_h);
        @memset(ones_h, 1);
        try dev.upload(f32, self.ones, ones_h);
        return self;
    }

    fn t(b: Buf, tensor: Tensor) Buf {
        return b.slice(tensor.off, tensor.len());
    }

    /// Zero persistent state `m_init` (all streams).
    pub fn resetState(self: *FastMem, dev: *Device) !void {
        if (!self.c.enabled()) return;
        try dev.zero(f32, self.m_init);
    }

    /// Carry `m_final` -> `m_init` (applying fp16 or per-bank int8 quantization per `state_bits`).
    pub fn commitState(self: *FastMem, dev: *Device, k: *const ops.Kernels, n_streams: usize) !void {
        if (!self.c.enabled()) return;
        const elems = n_streams * self.c.stateElems();
        try dev.copy(f32, self.m_init.slice(0, elems), self.m_final.slice(0, elems));
        switch (self.c.effectiveStateBits()) {
            8 => {
                const n_banks = n_streams * self.c.heads;
                const bank_elems = @as(usize, self.c.d_k) * self.c.d_v;
                try dev.launch(k.fm_quant_i8, grid1(n_banks * 32, 256), .{ 256, 1, 1 }, 0, .{ self.m_init.ptr, ci(n_banks), ci(bank_elems) });
            },
            16 => try dev.launch(k.fm_quant_f16, grid1(elems, 256), .{ 256, 1, 1 }, 0, .{ self.m_init.ptr, ci(elems) }),
            else => {},
        }
    }

    /// Mean write gate beta over valid positions of the last forward pass (for periodic logging).
    pub fn meanBeta(self: *const FastMem, dev: *Device, gpa: std.mem.Allocator) !f64 {
        if (!self.c.enabled() or self.last_lseq == 0) return 0;
        const hp: usize = self.c.projHeads();
        const n = self.last_streams * self.last_lseq * hp;
        const denom = @max(@as(usize, 1), self.last_n_valid) * hp;
        const host = try gpa.alloc(f32, n);
        defer gpa.free(host);
        try dev.download(f32, host, self.beta.slice(0, n));
        var s: f64 = 0;
        for (host) |x| s += x;
        return s / @as(f64, @floatFromInt(denom));
    }

    /// Forward pass: `x_in` [N, d] -> `x_out` [N, d] (x_out = x_in + RMSNorm(y) * W_o).
    /// Treats the N = n_streams * l_seq tokens as `n_streams` independent temporal streams.
    pub fn forward(
        self: *FastMem,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        x_in: Buf,
        x_out: Buf,
        n_streams: usize,
        l_seq: usize,
        eps: f32,
        do_write: bool,
        want_grad: bool,
    ) !void {
        try self.forwardMasked(dev, k, P, x_in, x_out, n_streams, l_seq, eps, do_write, want_grad, 0, 0, n_streams * l_seq);
    }

    /// Forward pass with optional per-doc valid-chunk mask (`ccount_ptr != 0`): position `tok` belongs
    /// to doc `tok / doc_tc` at chunk `tok % doc_tc`, and padded slots (`>= ccount[doc]`) are exact
    /// state no-ops with zero router/write-L1 contribution.
    pub fn forwardMasked(
        self: *FastMem,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        x_in: Buf,
        x_out: Buf,
        n_streams: usize,
        l_seq: usize,
        eps: f32,
        do_write: bool,
        want_grad: bool,
        ccount_ptr: u64,
        doc_tc: usize,
        n_valid: usize,
    ) !void {
        const c = self.c;
        const N = n_streams * l_seq;
        std.debug.assert(c.enabled() and N <= self.max_n and n_streams <= self.max_streams);
        const nv = @max(@as(usize, 1), n_valid);
        self.last_streams = n_streams;
        self.last_lseq = l_seq;
        self.last_write = do_write;
        self.last_bal_loss = 0;
        self.last_ccount = ccount_ptr;
        self.last_doc_tc = doc_tc;
        self.last_n_valid = nv;
        const ir = self.intra_reset;
        self.last_intra_reset = ir;
        const d = self.d;
        const hp: usize = c.projHeads();
        const dk = c.dkTotal();
        const dv = c.dvTotal();

        // 1. Input RMSNorm & projections (grouped consecutively so self.u casts to FP16 only once)
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x_in.ptr, t(P, self.mp.gn).ptr, self.u.ptr, self.ru.ptr, ci(N), ci(d), eps });
        try dev.gemm(false, false, N, dk, d, 1, self.u, t(P, self.mp.wq), 0, self.q_raw);
        try dev.gemm(false, false, N, dk, d, 1, self.u, t(P, self.mp.wk), 0, self.k_raw);
        try dev.gemm(false, false, N, dv, d, 1, self.u, t(P, self.mp.wv), 0, self.v);
        try dev.gemm(false, false, N, hp, d, 1, self.u, t(P, self.mp.wb), 0, self.b_raw);
        if (c.decay) try dev.gemm(false, false, N, hp, d, 1, self.u, t(P, self.mp.wg), 0, self.g_raw);
        if (c.isRouted()) try dev.gemm(false, false, N, c.heads, d, 1, self.u, t(P, self.mp.wr), 0, self.r_logits);
        try dev.launch(k.fm_l2norm_fwd, grid1(N * hp * 32, 256), .{ 256, 1, 1 }, 0, .{ self.q_raw.ptr, self.q.ptr, self.q_inv.ptr, ci(N * hp), ci(c.d_k) });
        try dev.launch(k.fm_l2norm_fwd, grid1(N * hp * 32, 256), .{ 256, 1, 1 }, 0, .{ self.k_raw.ptr, self.k.ptr, self.k_inv.ptr, ci(N * hp), ci(c.d_k) });
        try dev.launch(k.fm_gate_fwd, grid1(N * hp, 256), .{ 256, 1, 1 }, 0, .{ self.b_raw.ptr, t(P, self.mp.bb).ptr, self.beta.ptr, ci(N), ci(hp), @as(f32, 0), @as(f32, 1), ccount_ptr, ci(doc_tc) });
        if (c.decay) {
            try dev.launch(k.fm_gate_fwd, grid1(N * hp, 256), .{ 256, 1, 1 }, 0, .{ self.g_raw.ptr, t(P, self.mp.bg).ptr, self.gamma.ptr, ci(N), ci(hp), @as(f32, 0.5), @as(f32, 1), ccount_ptr, ci(doc_tc) });
        }

        // 2. Recurrent delta-rule core
        const ckpt_ptr: u64 = if (want_grad and do_write) self.m_ckpt.ptr else 0;
        const gamma_ptr: u64 = if (c.decay) self.gamma.ptr else 0;
        const wr_flag: c_int = if (do_write) 1 else 0;
        if (c.isRouted()) {
            try dev.zero(f32, self.bank_f);
            try dev.zero(f32, self.bank_p);
            try dev.launch(k.fm_route_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
                self.r_logits.ptr, self.r_probs.ptr, self.topk_idx.ptr, self.topk_w.ptr,
                self.bank_f.ptr,   self.bank_p.ptr,  ci(N),             ci(c.heads),
                ci(c.topk),        ccount_ptr,       ci(doc_tc),        ci(nv),
            });
            if (want_grad and do_write) {
                if (c.bal_ema >= 1.0) {
                    try dev.copy(f32, self.bank_f_ema, self.bank_f);
                } else {
                    try dev.launch(k.fm_ema_update, grid1(c.heads, 64), .{ 64, 1, 1 }, 0, .{
                        self.bank_f_ema.ptr, self.bank_f.ptr, c.bal_ema, ci(c.heads),
                    });
                }
            }
            const n_tiles = @max(@as(usize, 1), (l_seq + 511) / 512);
            try dev.launch(k.fm_csr_count, .{ @intCast(n_tiles), @intCast(n_streams), 1 }, .{ 256, 1, 1 }, 0, .{
                self.topk_idx.ptr, self.csr_tile_cnt.ptr, ci(n_streams), ci(l_seq), ci(c.heads), ci(c.topk), ci(n_tiles),
            });
            try dev.launch(k.fm_csr_scan, .{ @intCast(n_streams), 1, 1 }, .{ 256, 1, 1 }, 0, .{
                self.csr_tile_cnt.ptr, self.csr_tile_off.ptr, self.csr_bank_off.ptr, self.csr_bank_len.ptr,
                self.csr_ckpt_off.ptr, ci(n_streams),         ci(l_seq),             ci(c.heads),
                ci(c.topk),            ci(n_tiles),           ci(ckpt_stride),
            });
            try dev.launch(k.fm_csr_scatter, .{ @intCast(n_tiles), @intCast(n_streams), 1 }, .{ 256, 1, 1 }, 0, .{
                self.topk_idx.ptr, self.csr_tile_cnt.ptr, self.csr_tile_off.ptr, self.csr_bank_evt.ptr,
                ci(n_streams),     ci(l_seq),             ci(c.heads),           ci(c.topk),
                ci(n_tiles),
            });
            const fwd_warps: u32 = 4;
            try dev.launch(k.fm_routed_fwd, .{ (c.heads + fwd_warps - 1) / fwd_warps, @intCast(n_streams), 1 }, .{ fwd_warps * 32, 1, 1 }, 0, .{
                self.q.ptr,            self.k.ptr,            self.v.ptr,            self.beta.ptr,
                gamma_ptr,             self.csr_bank_off.ptr, self.csr_bank_len.ptr, self.csr_ckpt_off.ptr,
                self.csr_bank_evt.ptr, self.topk_w.ptr,       self.m_init.ptr,
                self.yp_buf.ptr,       self.e_buf.ptr,        ckpt_ptr,              self.m_final.ptr,
                ci(n_streams),         ci(l_seq),             ci(c.heads),           ci(c.d_k),
                ci(c.d_v),             ci(c.topk),            ci(ckpt_stride),       wr_flag,
                ci(ir),
            });
            try dev.launch(k.fm_routed_combine_fwd, grid1(N * c.d_v, 256), .{ 256, 1, 1 }, 0, .{
                self.yp_buf.ptr, self.topk_w.ptr, self.y.ptr, ci(N), ci(c.d_v), ci(c.topk),
            });
        } else {
            try dev.launch(k.fm_dense_fwd, .{ c.heads, @intCast(n_streams), 1 }, .{ 32, 1, 1 }, 0, .{
                self.q.ptr,     self.k.ptr,     self.v.ptr,      self.beta.ptr,
                gamma_ptr,      self.m_init.ptr, self.y.ptr,     self.e_buf.ptr,
                ckpt_ptr,       self.m_final.ptr, ci(n_streams), ci(l_seq),
                ci(c.heads),    ci(c.d_k),      ci(c.d_v),       ci(ckpt_stride),
                wr_flag,        ci(ir),
            });
        }

        // 3. Readout RMSNorm (or soft-norm with eps = 1.0) + residual projection
        const readout_eps: f32 = if (c.soft_norm) 1.0 else eps;
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.y.ptr, t(P, self.mp.go).ptr, self.yn.ptr, self.ry.ptr, ci(N), ci(dv), readout_eps });
        try dev.gemm(false, false, N, d, dv, 1, self.yn, t(P, self.mp.wo), 0, x_out);
        try dev.launch(k.hpgm_add_inplace, grid1(((N * d) >> 2) + ((N * d) & 3), 256), .{ 256, 1, 1 }, 0, .{ x_out.ptr, x_in.ptr, ci(N * d) });
    }

    /// Compute scalar load-balancing auxiliary loss (nats) for routed mode (downloads G floats).
    pub fn balanceLoss(self: *FastMem, dev: *Device) !f64 {
        if (!self.c.isRouted() or self.c.balance_weight == 0) return 0;
        var bf: [256]f32 = undefined;
        var bp: [256]f32 = undefined;
        const G: usize = self.c.heads;
        try dev.download(f32, bf[0..G], self.bank_f_ema);
        try dev.download(f32, bp[0..G], self.bank_p);
        var s: f64 = 0;
        for (0..G) |g| s += @as(f64, bf[g]) * @as(f64, bp[g]);
        self.last_bal_loss = @as(f64, self.c.balance_weight) * @as(f64, @floatFromInt(G)) * s;
        return self.last_bal_loss;
    }

    /// Backward pass: `dx` holds d(loss)/d(x_out) on entry and receives d(loss)/d(x_in) on exit.
    /// Accumulates FastMem parameter gradients into `G` (which must already be zeroed).
    pub fn backward(
        self: *FastMem,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        G: Buf,
        x_in: Buf,
        dx: Buf,
    ) !void {
        const c = self.c;
        const n_streams = self.last_streams;
        const l_seq = self.last_lseq;
        const N = n_streams * l_seq;
        const d = self.d;
        const hp: usize = c.projHeads();
        const dk = c.dkTotal();
        const dv = c.dvTotal();
        const rms_blocks: u32 = @intCast(@min((N + 7) / 8, @as(usize, dev.sm_count) * 8));

        // 1. Through x_out = x_in + yn * W_o and yn = RMSNorm(y; go)
        try dev.gemm(true, false, dv, d, N, 1, self.yn, dx, 0, t(G, self.mp.wo));
        try dev.gemm(false, true, N, dv, d, 1, dx, t(P, self.mp.wo), 0, self.dyn);
        try dev.zero(f32, self.dy);
        const rms_y_shared: u32 = @intCast(8 * dv * @sizeOf(f32));
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_y_shared, .{
            self.y.ptr, t(P, self.mp.go).ptr, self.ry.ptr, self.dyn.ptr, self.dy.ptr, t(G, self.mp.go).ptr, ci(N), ci(dv),
        });

        // 2. Recurrent delta-rule backward
        const gamma_ptr: u64 = if (c.decay) self.gamma.ptr else 0;
        const dgamma_ptr: u64 = if (c.decay) (if (c.isRouted()) self.dg_sl.ptr else self.dgamma.ptr) else 0;
        const wr_flag: c_int = if (self.last_write) 1 else 0;
        const bwd_smem: u32 = if (self.last_write) @intCast(ckpt_stride * c.d_k * c.d_v * @sizeOf(f32)) else 0;
        const ccount_ptr = self.last_ccount;
        const doc_tc = self.last_doc_tc;
        const nv = @max(@as(usize, 1), self.last_n_valid);
        const ir = self.last_intra_reset;
        if (c.isRouted()) {
            const r: usize = c.topk;
            const bwd_warps: u32 = if (bwd_smem == 0 or bwd_smem * 4 <= 48 * 1024) 4 else 1;
            try dev.launch(k.fm_routed_bwd, .{ (c.heads + bwd_warps - 1) / bwd_warps, @intCast(n_streams), 1 }, .{ bwd_warps * 32, 1, 1 }, bwd_smem * bwd_warps, .{
                self.q.ptr,            self.k.ptr,            self.beta.ptr,         gamma_ptr,
                self.csr_bank_off.ptr, self.csr_bank_len.ptr, self.csr_ckpt_off.ptr, self.csr_bank_evt.ptr,
                self.topk_w.ptr,       self.yp_buf.ptr,       self.e_buf.ptr,
                self.m_ckpt.ptr,       self.m_final.ptr,      self.dy.ptr,
                self.dq_sl.ptr,        self.dk_sl.ptr,        self.dv_sl.ptr,        self.db_sl.ptr,
                dgamma_ptr,            self.dw_sl.ptr,
                ci(n_streams),         ci(l_seq),             ci(c.heads),           ci(c.d_k),
                ci(c.d_v),             ci(r),                 ci(ckpt_stride),       wr_flag,
                ci(ir),
            });
            try dev.launch(k.fm_routed_reduce_bwd, grid1(N * c.d_k, 256), .{ 256, 1, 1 }, 0, .{ self.dq_sl.ptr, self.dq.ptr, ci(N), ci(c.d_k), ci(r), ccount_ptr, ci(doc_tc) });
            try dev.launch(k.fm_routed_reduce_bwd, grid1(N * c.d_k, 256), .{ 256, 1, 1 }, 0, .{ self.dk_sl.ptr, self.dk.ptr, ci(N), ci(c.d_k), ci(r), ccount_ptr, ci(doc_tc) });
            try dev.launch(k.fm_routed_reduce_bwd, grid1(N * c.d_v, 256), .{ 256, 1, 1 }, 0, .{ self.dv_sl.ptr, self.dv.ptr, ci(N), ci(c.d_v), ci(r), ccount_ptr, ci(doc_tc) });
            try dev.launch(k.fm_routed_reduce_bwd, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.db_sl.ptr, self.dbeta.ptr, ci(N), ci(1), ci(r), ccount_ptr, ci(doc_tc) });
            if (c.decay) {
                try dev.launch(k.fm_routed_reduce_bwd, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.dg_sl.ptr, self.dgamma.ptr, ci(N), ci(1), ci(r), ccount_ptr, ci(doc_tc) });
            }
            const bal_scale: f32 = if (self.last_write) c.balance_weight else 0;
            try dev.launch(k.fm_route_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
                self.r_probs.ptr,    self.topk_idx.ptr, self.topk_w.ptr, self.dw_sl.ptr,
                self.bank_f_ema.ptr, self.dr_logits.ptr, ci(N),          ci(c.heads),
                ci(r),               bal_scale,          ccount_ptr,     ci(doc_tc),
                ci(nv),
            });
        } else {
            try dev.launch(k.fm_dense_bwd, .{ c.heads, @intCast(n_streams), 1 }, .{ 32, 1, 1 }, bwd_smem, .{
                self.q.ptr,     self.k.ptr,     self.beta.ptr,    gamma_ptr,
                self.e_buf.ptr, self.m_ckpt.ptr, self.m_final.ptr, self.dy.ptr,
                self.dq.ptr,    self.dk.ptr,    self.dv.ptr,      self.dbeta.ptr,
                dgamma_ptr,     ci(n_streams),  ci(l_seq),        ci(c.heads),
                ci(c.d_k),      ci(c.d_v),      ci(ckpt_stride),  wr_flag,
                ci(ir),
            });
        }

        // 3. Through L2-norm, gates, projections, and input RMSNorm (accumulating into dx)
        try dev.launch(k.fm_l2norm_bwd, grid1(N * hp * 32, 256), .{ 256, 1, 1 }, 0, .{ self.q.ptr, self.q_inv.ptr, self.dq.ptr, self.dq_raw.ptr, ci(N * hp), ci(c.d_k) });
        try dev.launch(k.fm_l2norm_bwd, grid1(N * hp * 32, 256), .{ 256, 1, 1 }, 0, .{ self.k.ptr, self.k_inv.ptr, self.dk.ptr, self.dk_raw.ptr, ci(N * hp), ci(c.d_k) });
        const l1_add: f32 = if (self.last_write and c.write_l1 > 0) c.write_l1 / @as(f32, @floatFromInt(nv * hp)) else 0;
        try dev.launch(k.fm_gate_bwd, grid1(N * hp, 256), .{ 256, 1, 1 }, 0, .{ self.beta.ptr, self.dbeta.ptr, self.db_raw.ptr, ci(N), ci(hp), @as(f32, 0), @as(f32, 1), l1_add, ccount_ptr, ci(doc_tc) });

        try dev.gemm(true, false, d, dk, N, 1, self.u, self.dq_raw, 0, t(G, self.mp.wq));
        try dev.gemm(false, true, N, d, dk, 1, self.dq_raw, t(P, self.mp.wq), 0, self.du);
        try dev.gemm(true, false, d, dk, N, 1, self.u, self.dk_raw, 0, t(G, self.mp.wk));
        try dev.gemm(false, true, N, d, dk, 1, self.dk_raw, t(P, self.mp.wk), 1, self.du);
        try dev.gemm(true, false, d, dv, N, 1, self.u, self.dv, 0, t(G, self.mp.wv));
        try dev.gemm(false, true, N, d, dv, 1, self.dv, t(P, self.mp.wv), 1, self.du);
        try dev.gemm(true, false, d, hp, N, 1, self.u, self.db_raw, 0, t(G, self.mp.wb));
        try dev.gemm(true, false, 1, hp, N, 1, self.ones, self.db_raw, 0, t(G, self.mp.bb));
        try dev.gemm(false, true, N, d, hp, 1, self.db_raw, t(P, self.mp.wb), 1, self.du);
        if (c.decay) {
            try dev.launch(k.fm_gate_bwd, grid1(N * hp, 256), .{ 256, 1, 1 }, 0, .{ self.gamma.ptr, self.dgamma.ptr, self.dg_raw.ptr, ci(N), ci(hp), @as(f32, 0.5), @as(f32, 1), @as(f32, 0), ccount_ptr, ci(doc_tc) });
            try dev.gemm(true, false, d, hp, N, 1, self.u, self.dg_raw, 0, t(G, self.mp.wg));
            try dev.gemm(true, false, 1, hp, N, 1, self.ones, self.dg_raw, 0, t(G, self.mp.bg));
            try dev.gemm(false, true, N, d, hp, 1, self.dg_raw, t(P, self.mp.wg), 1, self.du);
        }
        if (c.isRouted()) {
            try dev.gemm(true, false, d, c.heads, N, 1, self.u, self.dr_logits, 0, t(G, self.mp.wr));
            try dev.gemm(false, true, N, d, c.heads, 1, self.dr_logits, t(P, self.mp.wr), 1, self.du);
        }
        const rms_x_shared: u32 = @intCast(8 * d * @sizeOf(f32));
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_x_shared, .{
            x_in.ptr, t(P, self.mp.gn).ptr, self.ru.ptr, self.du.ptr, dx.ptr, t(G, self.mp.gn).ptr, ci(N), ci(d),
        });
    }
};

// ================================================================ f64 CPU reference & verification tests

pub const RefResult = struct {
    x_out: []f64,
    m_final: []f64,
    bal_loss: f64,
    dx_in: []f64,
    grads: []f64,

    pub fn deinit(self: *RefResult, gpa: std.mem.Allocator) void {
        gpa.free(self.x_out);
        gpa.free(self.m_final);
        gpa.free(self.dx_in);
        gpa.free(self.grads);
    }
};

fn sliceF64(p: []const f64, tensor: Tensor) []const f64 {
    return p[tensor.off..][0..tensor.len()];
}
fn sliceF64Mut(p: []f64, tensor: Tensor) []f64 {
    return p[tensor.off..][0..tensor.len()];
}

fn refRmsFwd(x: []const f64, g: []const f64, y: []f64, inv: []f64, N: usize, D: usize, eps: f64) void {
    for (0..N) |n| {
        var ss: f64 = 0;
        for (0..D) |i| ss += x[n * D + i] * x[n * D + i];
        const r = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(D)) + eps);
        inv[n] = r;
        for (0..D) |i| y[n * D + i] = x[n * D + i] * r * g[i];
    }
}

fn refRmsBwd(x: []const f64, g: []const f64, inv: []const f64, dy: []const f64, dx: []f64, dg: []f64, N: usize, D: usize) void {
    for (0..N) |n| {
        const r = inv[n];
        var dot: f64 = 0;
        for (0..D) |i| {
            const xi = x[n * D + i];
            const dyi = dy[n * D + i];
            dg[i] += xi * r * dyi;
            dot += xi * dyi * g[i];
        }
        const scale = dot * r * r / @as(f64, @floatFromInt(D));
        for (0..D) |i| dx[n * D + i] += r * (dy[n * D + i] * g[i] - x[n * D + i] * scale);
    }
}

fn refMatmul(a: []const f64, b: []const f64, c: []f64, M: usize, N: usize, K: usize) void {
    @memset(c[0 .. M * N], 0);
    for (0..M) |i| for (0..K) |k| {
        const aik = a[i * K + k];
        for (0..N) |j| c[i * N + j] += aik * b[k * N + j];
    };
}

/// Exact f64 CPU reference for FastMem forward and (when `dx_out != null`) backward.
pub fn refRun(
    gpa: std.mem.Allocator,
    c: MemConfig,
    mp: MemParams,
    d: usize,
    params: []const f64,
    x_in: []const f64,
    m_init: []const f64,
    n_streams: usize,
    l_seq: usize,
    eps: f64,
    do_write: bool,
    dx_out: ?[]const f64,
) !RefResult {
    return refRunEx(gpa, c, mp, d, params, x_in, m_init, n_streams, l_seq, eps, do_write, 0, dx_out);
}

pub fn refRunEx(
    gpa: std.mem.Allocator,
    c: MemConfig,
    mp: MemParams,
    d: usize,
    params: []const f64,
    x_in: []const f64,
    m_init: []const f64,
    n_streams: usize,
    l_seq: usize,
    eps: f64,
    do_write: bool,
    intra_reset: usize,
    dx_out: ?[]const f64,
) !RefResult {
    const N = n_streams * l_seq;
    const hp: usize = c.projHeads();
    const dk = c.dkTotal();
    const dv = c.dvTotal();
    const se = c.stateElems();

    const u = try gpa.alloc(f64, N * d);
    defer gpa.free(u);
    const ru = try gpa.alloc(f64, N);
    defer gpa.free(ru);
    refRmsFwd(x_in, sliceF64(params, mp.gn), u, ru, N, d, eps);

    const q_raw = try gpa.alloc(f64, N * dk);
    defer gpa.free(q_raw);
    const k_raw = try gpa.alloc(f64, N * dk);
    defer gpa.free(k_raw);
    const v = try gpa.alloc(f64, N * dv);
    defer gpa.free(v);
    const b_raw = try gpa.alloc(f64, N * hp);
    defer gpa.free(b_raw);
    const beta = try gpa.alloc(f64, N * hp);
    defer gpa.free(beta);
    refMatmul(u, sliceF64(params, mp.wq), q_raw, N, dk, d);
    refMatmul(u, sliceF64(params, mp.wk), k_raw, N, dk, d);
    refMatmul(u, sliceF64(params, mp.wv), v, N, dv, d);
    refMatmul(u, sliceF64(params, mp.wb), b_raw, N, hp, d);

    const q = try gpa.alloc(f64, N * dk);
    defer gpa.free(q);
    const k = try gpa.alloc(f64, N * dk);
    defer gpa.free(k);
    const q_inv = try gpa.alloc(f64, N * hp);
    defer gpa.free(q_inv);
    const k_inv = try gpa.alloc(f64, N * hp);
    defer gpa.free(k_inv);
    for (0..N * hp) |row| {
        var sq: f64 = 0;
        var sk: f64 = 0;
        for (0..c.d_k) |i| {
            sq += q_raw[row * c.d_k + i] * q_raw[row * c.d_k + i];
            sk += k_raw[row * c.d_k + i] * k_raw[row * c.d_k + i];
        }
        q_inv[row] = 1.0 / @sqrt(sq + 1e-6);
        k_inv[row] = 1.0 / @sqrt(sk + 1e-6);
        for (0..c.d_k) |i| {
            q[row * c.d_k + i] = q_raw[row * c.d_k + i] * q_inv[row];
            k[row * c.d_k + i] = k_raw[row * c.d_k + i] * k_inv[row];
        }
    }
    const bb = sliceF64(params, mp.bb);
    for (0..N) |n| for (0..hp) |h| {
        beta[n * hp + h] = 1.0 / (1.0 + @exp(-(b_raw[n * hp + h] + bb[h])));
    };
    const gamma = try gpa.alloc(f64, if (c.decay) N * hp else 1);
    defer gpa.free(gamma);
    if (c.decay) {
        const g_raw = try gpa.alloc(f64, N * hp);
        defer gpa.free(g_raw);
        refMatmul(u, sliceF64(params, mp.wg), g_raw, N, hp, d);
        const bg = sliceF64(params, mp.bg);
        for (0..N) |n| for (0..hp) |h| {
            gamma[n * hp + h] = 0.5 + 0.5 / (1.0 + @exp(-(g_raw[n * hp + h] + bg[h])));
        };
    }

    const r_probs = try gpa.alloc(f64, if (c.isRouted()) N * c.heads else 1);
    defer gpa.free(r_probs);
    const topk_idx = try gpa.alloc(usize, if (c.isRouted()) N * c.topk else 1);
    defer gpa.free(topk_idx);
    const topk_w = try gpa.alloc(f64, if (c.isRouted()) N * c.topk else 1);
    defer gpa.free(topk_w);
    const bank_f = try gpa.alloc(f64, if (c.isRouted()) c.heads else 1);
    defer gpa.free(bank_f);
    const bank_p = try gpa.alloc(f64, if (c.isRouted()) c.heads else 1);
    defer gpa.free(bank_p);
    var bal_loss: f64 = 0;
    if (do_write and c.write_l1 > 0) {
        var bs: f64 = 0;
        for (beta) |b| bs += b;
        bal_loss += @as(f64, c.write_l1) * bs / @as(f64, @floatFromInt(N * hp));
    }

    if (c.isRouted()) {
        const G: usize = c.heads;
        const r: usize = c.topk;
        const rl = try gpa.alloc(f64, N * G);
        defer gpa.free(rl);
        refMatmul(u, sliceF64(params, mp.wr), rl, N, G, d);
        @memset(bank_f, 0);
        @memset(bank_p, 0);
        for (0..N) |n| {
            var mx: f64 = -std.math.inf(f64);
            for (0..G) |g| mx = @max(mx, rl[n * G + g]);
            var sm: f64 = 0;
            for (0..G) |g| {
                r_probs[n * G + g] = @exp(rl[n * G + g] - mx);
                sm += r_probs[n * G + g];
            }
            for (0..G) |g| {
                r_probs[n * G + g] /= sm;
                bank_p[g] += r_probs[n * G + g] / @as(f64, @floatFromInt(N));
            }
            var z: f64 = 0;
            for (0..r) |a| {
                var best_g: usize = 0;
                var best_p: f64 = -1;
                for (0..G) |g| {
                    var taken = false;
                    for (0..a) |prev| if (topk_idx[n * r + prev] == g) {
                        taken = true;
                    };
                    if (taken) continue;
                    if (r_probs[n * G + g] > best_p) {
                        best_p = r_probs[n * G + g];
                        best_g = g;
                    }
                }
                topk_idx[n * r + a] = best_g;
                topk_w[n * r + a] = best_p;
                z += best_p;
                bank_f[best_g] += 1.0 / @as(f64, @floatFromInt(N * r));
            }
            for (0..r) |a| topk_w[n * r + a] /= @max(z, 1e-12);
        }
        if (do_write and c.balance_weight > 0) {
            var sum_fp: f64 = 0;
            for (0..G) |g| sum_fp += bank_f[g] * bank_p[g];
            bal_loss += @as(f64, c.balance_weight) * @as(f64, @floatFromInt(G)) * sum_fp;
        }
    }

    const y = try gpa.alloc(f64, N * dv);
    defer gpa.free(y);
    @memset(y, 0);
    const m_final = try gpa.alloc(f64, n_streams * se);
    errdefer gpa.free(m_final);
    @memcpy(m_final, m_init[0 .. n_streams * se]);
    // Save full per-step M_prev and e for exact reference backward
    const m_hist = try gpa.alloc(f64, if (dx_out != null) n_streams * l_seq * se else 1);
    defer gpa.free(m_hist);
    const e_hist = try gpa.alloc(f64, if (c.isRouted()) N * c.topk * c.d_v else N * dv);
    defer gpa.free(e_hist);
    const yp_hist = try gpa.alloc(f64, if (c.isRouted()) N * c.topk * c.d_v else 1);
    defer gpa.free(yp_hist);

    for (0..n_streams) |s| {
        const ms = m_final[s * se ..][0..se];
        for (0..l_seq) |t_i| {
            if (intra_reset > 0 and t_i > 0 and (t_i % intra_reset == 0)) @memset(ms, 0);
            const tok = s * l_seq + t_i;
            if (dx_out != null) @memcpy(m_hist[tok * se ..][0..se], ms);
            if (c.isRouted()) {
                const r: usize = c.topk;
                for (0..r) |a| {
                    const h = topk_idx[tok * r + a];
                    const w = topk_w[tok * r + a];
                    const mh = ms[h * c.d_k * c.d_v ..][0 .. c.d_k * c.d_v];
                    const sl_v = (tok * r + a) * c.d_v;
                    for (0..c.d_v) |j| {
                        var yj: f64 = 0;
                        for (0..c.d_k) |i| yj += mh[i * c.d_v + j] * q[tok * c.d_k + i];
                        yp_hist[sl_v + j] = yj;
                        y[tok * dv + j] += w * yj;
                    }
                    if (do_write) {
                        const b = w * beta[tok];
                        const g = if (c.decay) gamma[tok] else 1.0;
                        for (0..c.d_v) |j| {
                            var rj: f64 = 0;
                            for (0..c.d_k) |i| rj += mh[i * c.d_v + j] * k[tok * c.d_k + i];
                            const ej = v[tok * dv + j] - rj;
                            e_hist[sl_v + j] = ej;
                            for (0..c.d_k) |i| mh[i * c.d_v + j] = g * mh[i * c.d_v + j] + b * k[tok * c.d_k + i] * ej;
                        }
                    }
                }
            } else {
                for (0..c.heads) |h| {
                    const mh = ms[h * c.d_k * c.d_v ..][0 .. c.d_k * c.d_v];
                    const qk_off = (tok * c.heads + h) * c.d_k;
                    const vy_off = (tok * c.heads + h) * c.d_v;
                    for (0..c.d_v) |j| {
                        var yj: f64 = 0;
                        for (0..c.d_k) |i| yj += mh[i * c.d_v + j] * q[qk_off + i];
                        y[vy_off + j] = yj;
                    }
                    if (do_write) {
                        const b = beta[tok * c.heads + h];
                        const g = if (c.decay) gamma[tok * c.heads + h] else 1.0;
                        for (0..c.d_v) |j| {
                            var rj: f64 = 0;
                            for (0..c.d_k) |i| rj += mh[i * c.d_v + j] * k[qk_off + i];
                            const ej = v[vy_off + j] - rj;
                            e_hist[vy_off + j] = ej;
                            for (0..c.d_k) |i| mh[i * c.d_v + j] = g * mh[i * c.d_v + j] + b * k[qk_off + i] * ej;
                        }
                    }
                }
            }
        }
    }

    const yn = try gpa.alloc(f64, N * dv);
    defer gpa.free(yn);
    const ry = try gpa.alloc(f64, N);
    defer gpa.free(ry);
    const readout_eps: f64 = if (c.soft_norm) 1.0 else eps;
    refRmsFwd(y, sliceF64(params, mp.go), yn, ry, N, dv, readout_eps);

    const x_out = try gpa.alloc(f64, N * d);
    errdefer gpa.free(x_out);
    refMatmul(yn, sliceF64(params, mp.wo), x_out, N, d, dv);
    for (x_out, x_in) |*xo, xi| xo.* += xi;

    const dx_in = try gpa.alloc(f64, N * d);
    errdefer gpa.free(dx_in);
    const grads = try gpa.alloc(f64, params.len);
    errdefer gpa.free(grads);
    @memset(dx_in, 0);
    @memset(grads, 0);

    const dx = dx_out orelse return .{ .x_out = x_out, .m_final = m_final, .bal_loss = bal_loss, .dx_in = dx_in, .grads = grads };
    @memcpy(dx_in, dx);

    // Backward through wo & readout RMSNorm
    const dyn = try gpa.alloc(f64, N * dv);
    defer gpa.free(dyn);
    @memset(dyn, 0);
    const wo = sliceF64(params, mp.wo);
    const dwo = sliceF64Mut(grads, mp.wo);
    for (0..N) |n| for (0..dv) |j| for (0..d) |i| {
        dwo[j * d + i] += yn[n * dv + j] * dx[n * d + i];
        dyn[n * dv + j] += dx[n * d + i] * wo[j * d + i];
    };
    const dy = try gpa.alloc(f64, N * dv);
    defer gpa.free(dy);
    @memset(dy, 0);
    refRmsBwd(y, sliceF64(params, mp.go), ry, dyn, dy, sliceF64Mut(grads, mp.go), N, dv);

    const dq = try gpa.alloc(f64, N * dk);
    defer gpa.free(dq);
    const dk_b = try gpa.alloc(f64, N * dk);
    defer gpa.free(dk_b);
    const dv_b = try gpa.alloc(f64, N * dv);
    defer gpa.free(dv_b);
    const dbeta = try gpa.alloc(f64, N * hp);
    defer gpa.free(dbeta);
    const dgamma = try gpa.alloc(f64, if (c.decay) N * hp else 1);
    defer gpa.free(dgamma);
    const dw_sl = try gpa.alloc(f64, if (c.isRouted()) N * c.topk else 1);
    defer gpa.free(dw_sl);
    @memset(dq, 0);
    @memset(dk_b, 0);
    @memset(dv_b, 0);
    @memset(dbeta, 0);
    @memset(dgamma, 0);
    @memset(dw_sl, 0);

    const dm = try gpa.alloc(f64, se);
    defer gpa.free(dm);
    for (0..n_streams) |s| {
        @memset(dm, 0);
        var t_i: usize = l_seq;
        while (t_i > 0) {
            t_i -= 1;
            const tok = s * l_seq + t_i;
            const mprev_s = m_hist[tok * se ..][0..se];
            if (c.isRouted()) {
                const r: usize = c.topk;
                for (0..r) |a| {
                    const h = topk_idx[tok * r + a];
                    const w = topk_w[tok * r + a];
                    const mp_h = mprev_s[h * c.d_k * c.d_v ..][0 .. c.d_k * c.d_v];
                    const dm_h = dm[h * c.d_k * c.d_v ..][0 .. c.d_k * c.d_v];
                    const sl_v = (tok * r + a) * c.d_v;
                    for (0..c.d_v) |j| {
                        const dyj = dy[tok * dv + j];
                        dw_sl[tok * r + a] += dyj * yp_hist[sl_v + j];
                        for (0..c.d_k) |i| dq[tok * c.d_k + i] += mp_h[i * c.d_v + j] * (w * dyj);
                    }
                    if (do_write) {
                        const b = w * beta[tok];
                        const g = if (c.decay) gamma[tok] else 1.0;
                        var db_eff: f64 = 0;
                        for (0..c.d_v) |j| {
                            var uj: f64 = 0;
                            for (0..c.d_k) |i| uj += dm_h[i * c.d_v + j] * k[tok * c.d_k + i];
                            const dvj = b * uj;
                            dv_b[tok * dv + j] += dvj;
                            const ej = e_hist[sl_v + j];
                            db_eff += uj * ej;
                            for (0..c.d_k) |i| {
                                dk_b[tok * c.d_k + i] += b * dm_h[i * c.d_v + j] * ej - mp_h[i * c.d_v + j] * dvj;
                                if (c.decay) dgamma[tok] += dm_h[i * c.d_v + j] * mp_h[i * c.d_v + j];
                                dm_h[i * c.d_v + j] = g * dm_h[i * c.d_v + j] + q[tok * c.d_k + i] * (w * dy[tok * dv + j]) - k[tok * c.d_k + i] * dvj;
                            }
                        }
                        dbeta[tok] += db_eff * w;
                        dw_sl[tok * r + a] += db_eff * beta[tok];
                    }
                }
            } else {
                for (0..c.heads) |h| {
                    const mp_h = mprev_s[h * c.d_k * c.d_v ..][0 .. c.d_k * c.d_v];
                    const dm_h = dm[h * c.d_k * c.d_v ..][0 .. c.d_k * c.d_v];
                    const qk_off = (tok * c.heads + h) * c.d_k;
                    const vy_off = (tok * c.heads + h) * c.d_v;
                    for (0..c.d_v) |j| {
                        const dyj = dy[vy_off + j];
                        for (0..c.d_k) |i| dq[qk_off + i] += mp_h[i * c.d_v + j] * dyj;
                    }
                    if (do_write) {
                        const b = beta[tok * c.heads + h];
                        const g = if (c.decay) gamma[tok * c.heads + h] else 1.0;
                        var db: f64 = 0;
                        for (0..c.d_v) |j| {
                            var uj: f64 = 0;
                            for (0..c.d_k) |i| uj += dm_h[i * c.d_v + j] * k[qk_off + i];
                            const dvj = b * uj;
                            dv_b[vy_off + j] = dvj;
                            const ej = e_hist[vy_off + j];
                            db += uj * ej;
                            for (0..c.d_k) |i| {
                                dk_b[qk_off + i] += b * dm_h[i * c.d_v + j] * ej - mp_h[i * c.d_v + j] * dvj;
                                if (c.decay) dgamma[tok * c.heads + h] += dm_h[i * c.d_v + j] * mp_h[i * c.d_v + j];
                                dm_h[i * c.d_v + j] = g * dm_h[i * c.d_v + j] + q[qk_off + i] * dy[vy_off + j] - k[qk_off + i] * dvj;
                            }
                        }
                        dbeta[tok * c.heads + h] = db;
                    }
                }
            }
            if (intra_reset > 0 and t_i > 0 and (t_i % intra_reset == 0)) @memset(dm, 0);
        }
    }

    // L2-norm backward
    const dq_raw = try gpa.alloc(f64, N * dk);
    defer gpa.free(dq_raw);
    const dk_raw = try gpa.alloc(f64, N * dk);
    defer gpa.free(dk_raw);
    for (0..N * hp) |row| {
        var dot_q: f64 = 0;
        var dot_k: f64 = 0;
        for (0..c.d_k) |i| {
            dot_q += q[row * c.d_k + i] * dq[row * c.d_k + i];
            dot_k += k[row * c.d_k + i] * dk_b[row * c.d_k + i];
        }
        for (0..c.d_k) |i| {
            dq_raw[row * c.d_k + i] = (dq[row * c.d_k + i] - q[row * c.d_k + i] * dot_q) * q_inv[row];
            dk_raw[row * c.d_k + i] = (dk_b[row * c.d_k + i] - k[row * c.d_k + i] * dot_k) * k_inv[row];
        }
    }

    const du = try gpa.alloc(f64, N * d);
    defer gpa.free(du);
    @memset(du, 0);
    const addProjBwd = struct {
        fn f(u_: []const f64, dy_: []const f64, w_: []const f64, dw_: []f64, du_: []f64, N_: usize, d_: usize, M_: usize) void {
            for (0..N_) |n| for (0..d_) |i| {
                const ui = u_[n * d_ + i];
                var s_: f64 = 0;
                for (0..M_) |j| {
                    const dyj = dy_[n * M_ + j];
                    dw_[i * M_ + j] += ui * dyj;
                    s_ += dyj * w_[i * M_ + j];
                }
                du_[n * d_ + i] += s_;
            };
        }
    }.f;

    addProjBwd(u, dq_raw, sliceF64(params, mp.wq), sliceF64Mut(grads, mp.wq), du, N, d, dk);
    addProjBwd(u, dk_raw, sliceF64(params, mp.wk), sliceF64Mut(grads, mp.wk), du, N, d, dk);
    addProjBwd(u, dv_b, sliceF64(params, mp.wv), sliceF64Mut(grads, mp.wv), du, N, d, dv);

    const db_raw = try gpa.alloc(f64, N * hp);
    defer gpa.free(db_raw);
    const dbb = sliceF64Mut(grads, mp.bb);
    const l1_add64: f64 = if (do_write and c.write_l1 > 0) @as(f64, c.write_l1) / @as(f64, @floatFromInt(N * hp)) else 0;
    for (0..N) |n| for (0..hp) |h| {
        const b = beta[n * hp + h];
        const dr = (dbeta[n * hp + h] + l1_add64) * b * (1.0 - b);
        db_raw[n * hp + h] = dr;
        dbb[h] += dr;
    };
    addProjBwd(u, db_raw, sliceF64(params, mp.wb), sliceF64Mut(grads, mp.wb), du, N, d, hp);

    if (c.decay) {
        const dg_raw = try gpa.alloc(f64, N * hp);
        defer gpa.free(dg_raw);
        const dbg = sliceF64Mut(grads, mp.bg);
        for (0..N) |n| for (0..hp) |h| {
            const s = (gamma[n * hp + h] - 0.5) * 2.0;
            const dr = dgamma[n * hp + h] * 0.5 * s * (1.0 - s);
            dg_raw[n * hp + h] = dr;
            dbg[h] += dr;
        };
        addProjBwd(u, dg_raw, sliceF64(params, mp.wg), sliceF64Mut(grads, mp.wg), du, N, d, hp);
    }

    if (c.isRouted()) {
        const G: usize = c.heads;
        const r: usize = c.topk;
        const drl = try gpa.alloc(f64, N * G);
        defer gpa.free(drl);
        const bal_c = (if (do_write) @as(f64, c.balance_weight) else 0.0) * @as(f64, @floatFromInt(G)) / @as(f64, @floatFromInt(N));
        for (0..N) |n| {
            var z: f64 = 0;
            var dot_g: f64 = 0;
            for (0..r) |a| {
                z += r_probs[n * G + topk_idx[n * r + a]];
                dot_g += topk_w[n * r + a] * dw_sl[n * r + a];
            }
            const inv_z = 1.0 / @max(z, 1e-12);
            var sum_pdp: f64 = 0;
            for (0..G) |g| {
                var dp = bal_c * bank_f[g];
                for (0..r) |a| if (topk_idx[n * r + a] == g) {
                    dp += (dw_sl[n * r + a] - dot_g) * inv_z;
                };
                sum_pdp += r_probs[n * G + g] * dp;
            }
            for (0..G) |g| {
                var dp = bal_c * bank_f[g];
                for (0..r) |a| if (topk_idx[n * r + a] == g) {
                    dp += (dw_sl[n * r + a] - dot_g) * inv_z;
                };
                drl[n * G + g] = r_probs[n * G + g] * (dp - sum_pdp);
            }
        }
        addProjBwd(u, drl, sliceF64(params, mp.wr), sliceF64Mut(grads, mp.wr), du, N, d, G);
    }

    refRmsBwd(x_in, sliceF64(params, mp.gn), ru, du, dx_in, sliceF64Mut(grads, mp.gn), N, d);
    return .{ .x_out = x_out, .m_final = m_final, .bal_loss = bal_loss, .dx_in = dx_in, .grads = grads };
}

// ================================================================ unit tests

const testing = std.testing;

fn randNorm(rng: *Rng) f64 {
    const r1 = @max(rng.uniform(), 1e-300);
    const r2 = rng.uniform();
    return @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
}

fn checkFd(c: MemConfig, do_write: bool, seed: u64) !void {
    return checkFdEx(c, do_write, 0, seed);
}

fn checkFdEx(c: MemConfig, do_write: bool, intra_reset: usize, seed: u64) !void {
    const gpa = testing.allocator;
    const d: usize = 16;
    const n_streams: usize = 2;
    const l_seq: usize = 12;
    const N = n_streams * l_seq;
    var off: usize = 0;
    const mp = MemParams.init(&off, d, c);
    const total = off;

    var rng = Rng.init(seed);
    const params = try gpa.alloc(f64, total);
    defer gpa.free(params);
    for (params) |*p| p.* = randNorm(&rng) * 0.2;
    @memset(params[mp.gn.off..][0..mp.gn.len()], 1.0);
    @memset(params[mp.go.off..][0..mp.go.len()], 1.0);

    const x_in = try gpa.alloc(f64, N * d);
    defer gpa.free(x_in);
    for (x_in) |*x| x.* = randNorm(&rng) * 0.5;
    const m_init = try gpa.alloc(f64, n_streams * c.stateElems());
    defer gpa.free(m_init);
    for (m_init) |*m| m.* = randNorm(&rng) * 0.3;
    const w_out = try gpa.alloc(f64, N * d);
    defer gpa.free(w_out);
    for (w_out) |*w| w.* = randNorm(&rng) * 0.4;

    var res = try refRunEx(gpa, c, mp, d, params, x_in, m_init, n_streams, l_seq, 1e-5, do_write, intra_reset, w_out);
    defer res.deinit(gpa);

    const evalLoss = struct {
        fn f(gpa_: std.mem.Allocator, c_: MemConfig, mp_: MemParams, d_: usize, p_: []const f64, x_: []const f64, m_: []const f64, ns_: usize, ls_: usize, dw_: bool, ir_: usize, wo_: []const f64) !f64 {
            var r_ = try refRunEx(gpa_, c_, mp_, d_, p_, x_, m_, ns_, ls_, 1e-5, dw_, ir_, null);
            defer r_.deinit(gpa_);
            var loss: f64 = r_.bal_loss;
            for (r_.x_out, wo_) |xo, w| loss += xo * w;
            return loss;
        }
    }.f;

    const eps_fd: f64 = 1e-6;
    // Check a spread of parameters across all tensors
    var checked: usize = 0;
    const stride = @max(1, total / 32);
    var idx: usize = 0;
    while (idx < total) : (idx += stride) {
        const orig = params[idx];
        params[idx] = orig + eps_fd;
        const lp = try evalLoss(gpa, c, mp, d, params, x_in, m_init, n_streams, l_seq, do_write, intra_reset, w_out);
        params[idx] = orig - eps_fd;
        const lm = try evalLoss(gpa, c, mp, d, params, x_in, m_init, n_streams, l_seq, do_write, intra_reset, w_out);
        params[idx] = orig;
        const fd = (lp - lm) / (2.0 * eps_fd);
        const ana = res.grads[idx];
        if (@abs(fd - ana) > 1e-5 * (@abs(fd) + @abs(ana) + 1.0)) {
            std.debug.print("FD param mismatch idx={d}: ana={e} fd={e}\n", .{ idx, ana, fd });
            return error.TestUnexpectedResult;
        }
        checked += 1;
    }
    try testing.expect(checked >= 10);

    // Check input gradient dx_in
    const x_stride = @max(1, x_in.len / 16);
    var xi: usize = 0;
    while (xi < x_in.len) : (xi += x_stride) {
        const orig = x_in[xi];
        x_in[xi] = orig + eps_fd;
        const lp = try evalLoss(gpa, c, mp, d, params, x_in, m_init, n_streams, l_seq, do_write, intra_reset, w_out);
        x_in[xi] = orig - eps_fd;
        const lm = try evalLoss(gpa, c, mp, d, params, x_in, m_init, n_streams, l_seq, do_write, intra_reset, w_out);
        x_in[xi] = orig;
        const fd = (lp - lm) / (2.0 * eps_fd);
        const ana = res.dx_in[xi];
        if (@abs(fd - ana) > 1e-5 * (@abs(fd) + @abs(ana) + 1.0)) {
            std.debug.print("FD dx_in mismatch xi={d}: ana={e} fd={e}\n", .{ xi, ana, fd });
            return error.TestUnexpectedResult;
        }
    }
}

test "FastMem f64 reference gradients match finite differences (dense, routed, decay, read-only, intra_reset)" {
    try checkFd(.{ .heads = 2, .d_k = 8, .d_v = 4, .topk = 0, .decay = false }, true, 101);
    try checkFd(.{ .heads = 2, .d_k = 8, .d_v = 4, .topk = 0, .decay = true }, true, 102);
    try checkFd(.{ .heads = 6, .d_k = 8, .d_v = 4, .topk = 2, .decay = false, .balance_weight = 0.05, .write_l1 = 0.1 }, true, 103);
    try checkFd(.{ .heads = 6, .d_k = 8, .d_v = 4, .topk = 2, .decay = true, .balance_weight = 0.05 }, true, 104);
    try checkFd(.{ .heads = 2, .d_k = 8, .d_v = 4, .topk = 0, .decay = false }, false, 105);
    try checkFd(.{ .heads = 6, .d_k = 8, .d_v = 4, .topk = 2, .decay = false }, false, 106);
    try checkFdEx(.{ .heads = 2, .d_k = 8, .d_v = 4, .topk = 0, .decay = false }, true, 5, 107);
    try checkFdEx(.{ .heads = 6, .d_k = 8, .d_v = 4, .topk = 2, .decay = true, .balance_weight = 0.05 }, true, 5, 108);
}

fn checkGpuVsRef(dev: *Device, k: *const ops.Kernels, c: MemConfig, l_seq: usize, do_write: bool, seed: u64) !void {
    return checkGpuVsRefEx(dev, k, c, l_seq, do_write, 0, seed);
}

fn checkGpuVsRefEx(dev: *Device, k: *const ops.Kernels, c: MemConfig, l_seq: usize, do_write: bool, intra_reset: usize, seed: u64) !void {
    const gpa = testing.allocator;
    const d: usize = 32;
    const n_streams: usize = 2;
    const N = n_streams * l_seq;
    var off: usize = 0;
    const mp = MemParams.init(&off, d, c);
    const total = off;

    var rng = Rng.init(seed);
    const p64 = try gpa.alloc(f64, total);
    defer gpa.free(p64);
    const p32 = try gpa.alloc(f32, total);
    defer gpa.free(p32);
    for (p32, p64) |*a, *b| {
        a.* = @floatCast(randNorm(&rng) * 0.15);
        b.* = a.*;
    }
    for (mp.gn.off .. mp.gn.off + mp.gn.len()) |i| { p32[i] = 1; p64[i] = 1; }
    for (mp.go.off .. mp.go.off + mp.go.len()) |i| { p32[i] = 1; p64[i] = 1; }

    const x64 = try gpa.alloc(f64, N * d);
    defer gpa.free(x64);
    const x32 = try gpa.alloc(f32, N * d);
    defer gpa.free(x32);
    for (x32, x64) |*a, *b| { a.* = @floatCast(randNorm(&rng) * 0.4); b.* = a.*; }

    const m64 = try gpa.alloc(f64, n_streams * c.stateElems());
    defer gpa.free(m64);
    const m32 = try gpa.alloc(f32, n_streams * c.stateElems());
    defer gpa.free(m32);
    for (m32, m64) |*a, *b| { a.* = @floatCast(randNorm(&rng) * 0.25); b.* = a.*; }

    const dx64 = try gpa.alloc(f64, N * d);
    defer gpa.free(dx64);
    const dx32 = try gpa.alloc(f32, N * d);
    defer gpa.free(dx32);
    for (dx32, dx64) |*a, *b| { a.* = @floatCast(randNorm(&rng) * 0.05); b.* = a.*; }

    var ref = try refRunEx(gpa, c, mp, d, p64, x64, m64, n_streams, l_seq, 1e-5, do_write, intra_reset, dx64);
    defer ref.deinit(gpa);

    var arena: ops.DevArena = .{ .gpa = gpa, .dev = dev };
    defer arena.deinit();
    const dP = try arena.f32s(total);
    const dG = try arena.f32s(total);
    const dXin = try arena.f32s(N * d);
    const dXout = try arena.f32s(N * d);
    const dDx = try arena.f32s(N * d);
    try dev.upload(f32, dP, p32);
    try dev.zero(f32, dG);
    try dev.upload(f32, dXin, x32);
    try dev.upload(f32, dDx, dx32);

    var fm = try FastMem.init(&arena, dev, c, d, N, n_streams, mp);
    fm.intra_reset = intra_reset;
    try dev.upload(f32, fm.m_init, m32);
    try fm.forward(dev, k, dP, dXin, dXout, n_streams, l_seq, 1e-5, do_write, true);
    const bal_gpu = if (do_write) try fm.balanceLoss(dev) + (if (c.write_l1 > 0) @as(f64, c.write_l1) * try fm.meanBeta(dev, gpa) else 0) else 0;
    try fm.backward(dev, k, dP, dG, dXin, dDx);

    const hXout = try gpa.alloc(f32, N * d);
    defer gpa.free(hXout);
    const hMfin = try gpa.alloc(f32, n_streams * c.stateElems());
    defer gpa.free(hMfin);
    const hDx = try gpa.alloc(f32, N * d);
    defer gpa.free(hDx);
    const hG = try gpa.alloc(f32, total);
    defer gpa.free(hG);
    try dev.download(f32, hXout, dXout);
    try dev.download(f32, hMfin, fm.m_final);
    try dev.download(f32, hDx, dDx);
    try dev.download(f32, hG, dG);

    try testing.expectApproxEqAbs(ref.bal_loss, bal_gpu, 1e-5);
    const checkSlice = struct {
        fn f(label: []const u8, g_: []const f32, r_: []const f64, tol: f64) !void {
            var mx_r: f64 = 0;
            var mx_d: f64 = 0;
            for (g_, r_) |a, b| {
                mx_r = @max(mx_r, @abs(b));
                mx_d = @max(mx_d, @abs(@as(f64, a) - b));
            }
            if (mx_d > tol * @max(mx_r, 1.0)) {
                std.debug.print("GPU vs ref mismatch in {s}: max_diff={e} max_ref={e}\n", .{ label, mx_d, mx_r });
                return error.TestUnexpectedResult;
            }
        }
    }.f;
    try checkSlice("x_out", hXout, ref.x_out, 2e-4);
    try checkSlice("m_final", hMfin, ref.m_final, 2e-4);
    try checkSlice("dx_in", hDx, ref.dx_in, 5e-4);
    try checkSlice("grads", hG, ref.grads, 5e-4);
}

test "FastMem GPU forward and backward match f64 CPU reference (spanning checkpoints)" {
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const k = try ops.Kernels.load(&dev, 32);
    // l_seq = 140 > ckpt_stride (16) spans 9 checkpoint chunks in backward replay.
    try checkGpuVsRef(&dev, &k, .{ .heads = 4, .d_k = 16, .d_v = 8, .topk = 0, .decay = false }, 140, true, 201);
    try checkGpuVsRef(&dev, &k, .{ .heads = 4, .d_k = 16, .d_v = 8, .topk = 0, .decay = true }, 140, true, 202);
    try checkGpuVsRef(&dev, &k, .{ .heads = 8, .d_k = 16, .d_v = 8, .topk = 2, .decay = false, .balance_weight = 0.02, .bal_ema = 1.0, .write_l1 = 0.05 }, 140, true, 203);
    try checkGpuVsRef(&dev, &k, .{ .heads = 8, .d_k = 16, .d_v = 8, .topk = 2, .decay = true, .balance_weight = 0.02, .bal_ema = 1.0 }, 140, true, 204);
    try checkGpuVsRef(&dev, &k, .{ .heads = 8, .d_k = 16, .d_v = 8, .topk = 2, .decay = false, .bal_ema = 1.0 }, 40, false, 205);
    try checkGpuVsRef(&dev, &k, .{ .heads = 8, .d_k = 16, .d_v = 8, .topk = 2, .decay = false, .balance_weight = 0.02, .bal_ema = 1.0, .write_l1 = 0.01, .soft_norm = true }, 140, true, 206);
    try checkGpuVsRef(&dev, &k, .{ .heads = 4, .d_k = 16, .d_v = 8, .topk = 0, .decay = false, .write_l1 = 0.01, .soft_norm = true }, 64, true, 207);
    // N44 intra-document reset boundaries (non-multiple of ckpt_stride=16, spanning both d_v=4 and d_v=8 paths)
    try checkGpuVsRefEx(&dev, &k, .{ .heads = 4, .d_k = 16, .d_v = 8, .topk = 0, .decay = false, .soft_norm = true }, 140, true, 25, 208);
    try checkGpuVsRefEx(&dev, &k, .{ .heads = 8, .d_k = 16, .d_v = 8, .topk = 2, .decay = false, .balance_weight = 0.02, .bal_ema = 1.0, .soft_norm = true }, 140, true, 25, 209);
    try checkGpuVsRefEx(&dev, &k, .{ .heads = 8, .d_k = 16, .d_v = 4, .topk = 2, .decay = true, .balance_weight = 0.02, .bal_ema = 1.0, .soft_norm = true }, 140, true, 16, 210);

    // Verify per-bank int8 quantization kernel (fm_quant_i8) bounds and zero-bank invariance.
    {
        const gpa = testing.allocator;
        var arena: ops.DevArena = .{ .gpa = gpa, .dev = &dev };
        defer arena.deinit();
        const n_banks: usize = 4;
        const bank_elems: usize = 64;
        const dX = try arena.f32s(n_banks * bank_elems);
        const hIn = try gpa.alloc(f32, n_banks * bank_elems);
        defer gpa.free(hIn);
        const hOut = try gpa.alloc(f32, n_banks * bank_elems);
        defer gpa.free(hOut);
        var rng = Rng.init(303);
        for (0..n_banks) |b| {
            const scale: f32 = switch (b) {
                0 => 0.0,
                1 => 0.05,
                2 => 2.5,
                else => 40.0,
            };
            for (0..bank_elems) |i| hIn[b * bank_elems + i] = @floatCast(randNorm(&rng) * scale);
        }
        try dev.upload(f32, dX, hIn);
        try dev.launch(k.fm_quant_i8, grid1(n_banks * 32, 256), .{ 256, 1, 1 }, 0, .{ dX.ptr, ci(n_banks), ci(bank_elems) });
        try dev.download(f32, hOut, dX);
        for (0..n_banks) |b| {
            var mx: f32 = 0;
            var err: f32 = 0;
            for (0..bank_elems) |i| {
                const a = hIn[b * bank_elems + i];
                const y = hOut[b * bank_elems + i];
                try testing.expect(std.math.isFinite(y));
                mx = @max(mx, @abs(a));
                err = @max(err, @abs(a - y));
            }
            if (b == 0) {
                try testing.expectEqual(@as(f32, 0), err);
            } else {
                // Symmetric int8 step is mx/127, max quantization error <= 0.55 * mx / 127 + fp16 rounding.
                try testing.expect(err <= mx / 120.0 + 1e-4);
            }
        }
    }
}

test "FastMem storedBytes matches exact Gate G6 16 KiB budget (fp16 and int8)" {
    const dense16: MemConfig = .{ .heads = 16, .d_k = 32, .d_v = 16, .topk = 0, .state_bits = 16 };
    const routed16: MemConfig = .{ .heads = 64, .d_k = 16, .d_v = 8, .topk = 2, .state_bits = 16 };
    const routed_dv4: MemConfig = .{ .heads = 128, .d_k = 16, .d_v = 4, .topk = 2, .state_bits = 16 };
    const routed_i8: MemConfig = .{ .heads = 248, .d_k = 16, .d_v = 4, .topk = 2, .state_bits = 8 };
    const routed_i8_w: MemConfig = .{ .heads = 124, .d_k = 32, .d_v = 4, .topk = 2, .state_bits = 8 };
    try dense16.validate();
    try routed16.validate();
    try routed_dv4.validate();
    try routed_i8.validate();
    try routed_i8_w.validate();
    try testing.expectEqual(@as(usize, 16384), dense16.storedBytes());
    try testing.expectEqual(@as(usize, 16384), routed16.storedBytes());
    try testing.expectEqual(@as(usize, 16384), routed_dv4.storedBytes());
    try testing.expectEqual(@as(usize, 16368), routed_i8.storedBytes());
    try testing.expectEqual(@as(usize, 16120), routed_i8_w.storedBytes());
}
