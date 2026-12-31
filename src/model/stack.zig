//! A stack of pre-norm Transformer layers (RMSNorm, RoPE attention with per-layer window,
//! GELU MLP) operating on a [B, T, d] residual stream. Used by the flat byte model (gpt.zig)
//! and by the encoder / main network / decoder of B-det (bdet.zig).
//!
//! The input is written by the caller into `xs[0]`; `forward` leaves the output in `xs[L]`.
//! `backward` takes d(output) in `dx` and leaves d(input) in `dx`.

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const ops = @import("ops.zig");
const slowmoe = @import("slowmoe.zig");
const Device = gpu.Device;
const Buf = ops.Buf;
const Buf16 = ops.Buf16;
const Tensor = cfgmod.Tensor;
const LayerParams = cfgmod.LayerParams;
const grid1 = ops.grid1;
const ci = ops.ci;

const LayerActs = struct {
    h1: Buf,
    h1_f16: Buf16,
    r1: Buf,
    qkv: Buf,
    o: Buf,
    lse: Buf,
    x_mid: Buf,
    h2: Buf,
    h2_f16: Buf16,
    r2: Buf,
    a: Buf,
    u: Buf,
    u_f16: Buf16,
};

pub const Dims = struct {
    B: usize,
    T: usize,
    d: usize,
    H: usize,
    ff: usize,
    rope_base: f32,
    eps: f32,
    /// Optional per-query lower key bound [B*T] (attention sees keys lo[t] .. t only).
    lo: ?gpu.Buffer(i32) = null,
    /// Allocate f32 `h2` even under `fp16_tc` so an attached `SlowMoE` can read `h2` directly.
    has_moe: bool = false,
    /// Optional B-det chunk-count pointer and valid chunk count for attached `SlowMoE`.
    ccount_ptr: u64 = 0,
    n_valid: usize = 0,
    want_grad: bool = false,

    pub fn N(self: Dims) usize {
        return self.B * self.T;
    }

    pub fn D(self: Dims) usize {
        return self.d / self.H;
    }
};

/// Backward scratch shared by all stacks of a model (sized for the largest N).
pub const Workspace = struct {
    dh: Buf,
    dO: Buf,
    dqkv: Buf,
    dqkv_f16: Buf16,
    du: Buf,
    du_f16: Buf16,
    dvec: Buf,

    pub fn init(arena: *ops.DevArena, n_max: usize, d: usize, ff: usize, H: usize) !Workspace {
        const use_f16 = arena.dev.fp16_tc;
        return .{
            .dh = try arena.f32s(n_max * d),
            .dO = try arena.f32s(n_max * d),
            .dqkv = try arena.f32s(n_max * 3 * d),
            .dqkv_f16 = if (use_f16) try arena.u16s(n_max * 3 * d) else .{},
            .du = try arena.f32s(n_max * ff),
            .du_f16 = if (use_f16) try arena.u16s(n_max * ff) else .{},
            .dvec = try arena.f32s(n_max * H),
        };
    }
};

fn loPtr(dm: Dims) u64 {
    return if (dm.lo) |b| b.ptr else 0;
}

/// Per-layer KV cache for fast O(L) autoregressive decoding on a flat Transformer (`gpt.Model`).
pub const KvCache = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    B_max: usize,
    T_max: usize,
    d: usize,
    k: []Buf,
    v: []Buf,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, n_layers: usize, B_max: usize, T_max: usize, d: usize) !KvCache {
        const ks = try gpa.alloc(Buf, n_layers);
        errdefer gpa.free(ks);
        const vs = try gpa.alloc(Buf, n_layers);
        errdefer gpa.free(vs);
        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |l| {
                dev.free(ks[l]);
                dev.free(vs[l]);
            }
        }
        const elems = B_max * T_max * d;
        for (0..n_layers) |l| {
            ks[l] = try dev.alloc(f32, elems);
            vs[l] = try dev.alloc(f32, elems);
            allocated = l + 1;
        }
        return .{ .gpa = gpa, .dev = dev, .B_max = B_max, .T_max = T_max, .d = d, .k = ks, .v = vs };
    }

    pub fn deinit(self: *KvCache) void {
        for (self.k, self.v) |kb, vb| {
            self.dev.free(kb);
            self.dev.free(vb);
        }
        self.gpa.free(self.k);
        self.gpa.free(self.v);
    }
};

pub const SparseRoute = struct {
    cid2: ops.IBuf,
    cstart2: ops.IBuf,
    ccount: ops.IBuf,
    ccount2: ops.IBuf,
    route_l2: ops.IBuf = .{},
    route_l1: []const ops.IBuf = &.{},
    k_cmp: Buf = .{},
    Tc2: usize,
    K: u32,
    per_l1: bool = false,
};

pub const SparseRouteStep = struct {
    route_l2_kv: ops.IBuf = .{},
    k_cmp_kv: []const Buf = &.{},
    cstart2_kv: ops.IBuf,
    cend2_kv: ops.IBuf,
    cur_mq_kv: ops.IBuf,
    K: u32,
    per_l1: bool = false,
};

pub const Stack = struct {
    dims: Dims,
    layers: []const LayerParams,
    windows: []c_int,
    xs: []Buf,
    acts: []LayerActs,
    moe: ?*slowmoe.SlowMoE = null,
    sparse: ?SparseRoute = null,
    sparse_step: ?SparseRouteStep = null,

    /// `window_of(l)` gives the attention window of layer l (maxInt = unlimited).
    pub fn init(gpa: std.mem.Allocator, arena: *ops.DevArena, dims: Dims, layers: []const LayerParams, windows: []const u32) !Stack {
        const N = dims.N();
        const L = layers.len;
        var self: Stack = .{ .dims = dims, .layers = layers, .windows = undefined, .xs = undefined, .acts = undefined };
        self.windows = try gpa.alloc(c_int, L);
        errdefer gpa.free(self.windows);
        for (self.windows, windows) |*w, src| w.* = @intCast(@min(@as(u64, src), dims.T));
        self.xs = try gpa.alloc(Buf, L + 1);
        errdefer gpa.free(self.xs);
        for (self.xs) |*x| x.* = try arena.f32s(N * dims.d);
        self.acts = try gpa.alloc(LayerActs, L);
        errdefer gpa.free(self.acts);
        const use_f16 = arena.dev.fp16_tc;
        for (self.acts) |*a| {
            a.* = .{
                .h1 = if (use_f16) .{} else try arena.f32s(N * dims.d),
                .h1_f16 = if (use_f16) try arena.u16s(N * dims.d) else .{},
                .r1 = try arena.f32s(N),
                .qkv = try arena.f32s(N * 3 * dims.d),
                .o = try arena.f32s(N * dims.d),
                .lse = try arena.f32s(N * dims.H),
                .x_mid = try arena.f32s(N * dims.d),
                .h2 = if (use_f16 and !dims.has_moe) .{} else try arena.f32s(N * dims.d),
                .h2_f16 = if (use_f16) try arena.u16s(N * dims.d) else .{},
                .r2 = try arena.f32s(N),
                .a = try arena.f32s(N * dims.ff),
                .u = if (use_f16) .{} else try arena.f32s(N * dims.ff),
                .u_f16 = if (use_f16) try arena.u16s(N * dims.ff) else .{},
            };
        }
        return self;
    }

    pub fn deinit(self: *Stack, gpa: std.mem.Allocator) void {
        gpa.free(self.windows);
        gpa.free(self.xs);
        gpa.free(self.acts);
    }

    pub fn input(self: *const Stack) Buf {
        return self.xs[0];
    }

    pub fn output(self: *const Stack) Buf {
        return self.xs[self.layers.len];
    }

    fn t(b: Buf, tensor: Tensor) Buf {
        return b.slice(tensor.off, tensor.len());
    }

    /// Forward over the first `T_eff` positions of every sequence would need re-striding, so
    /// stacks always process the full [B, T] block; callers pad unused positions (causal
    /// attention keeps padding from affecting valid positions).
    pub fn forward(self: *Stack, dev: *Device, k: *const ops.Kernels, P: Buf) !void {
        const dm = self.dims;
        const N = dm.N();
        const d = dm.d;
        const ff = dm.ff;
        const H = dm.H;
        const D = dm.D();
        const att_grid = [3]u32{ @intCast((dm.T + 63) / 64), @intCast(H), @intCast(dm.B) };
        const nff = N * ff;
        const gelu_grid = grid1((nff >> 2) + (nff & 3), 256);
        const add_grid = grid1(((N * d) >> 2) + ((N * d) & 3), 256);
        for (self.layers, self.acts, 0..) |lp, a, l| {
            const x = self.xs[l];
            const f16_acts = dev.fp16_tc and a.h1_f16.ptr != 0;
            if (f16_acts) {
                if (l == 0) {
                    try dev.launch(k.rmsnorm_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, t(P, lp.g1).ptr, a.h1_f16.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.acts[l - 1].x_mid.ptr, x.ptr, t(P, lp.g1).ptr, x.ptr, a.h1_f16.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemmF16In(false, false, N, 3 * d, d, 1, a.h1_f16, 1.0, t(P, lp.wqkv), 1.0, 0, a.qkv);
            } else {
                if (l == 0) {
                    try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, t(P, lp.g1).ptr, a.h1.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.acts[l - 1].x_mid.ptr, x.ptr, t(P, lp.g1).ptr, x.ptr, a.h1.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemm(false, false, N, 3 * d, d, 1, a.h1, t(P, lp.wqkv), 0, a.qkv);
            }
            try dev.launch(k.rope, grid1(N * d / 2, 256), .{ 256, 1, 1 }, 0, .{ a.qkv.ptr, ci(N), ci(dm.T), ci(H), ci(D), dm.rope_base, @as(f32, 1) });
            if (self.sparse) |sp| {
                const route_ptr: u64 = if (sp.per_l1) blk_r: {
                    try dev.launch(k.l1_kcmp_pool, .{ @intCast(sp.Tc2), @intCast(dm.B), 1 }, .{ 256, 1, 1 }, 0, .{
                        a.qkv.ptr, sp.cstart2.ptr, sp.ccount.ptr, sp.ccount2.ptr,
                        sp.k_cmp.ptr, ci(dm.B), ci(dm.T), ci(sp.Tc2), ci(d),
                    });
                    const rt_grid = [3]u32{ @intCast((dm.T + 31) / 32), @intCast(H), @intCast(dm.B) };
                    try dev.launch(k.l1_route_topk, rt_grid, .{ 32, 1, 1 }, 0, .{
                        a.qkv.ptr, sp.k_cmp.ptr, sp.cid2.ptr, sp.cstart2.ptr,
                        sp.ccount.ptr, sp.ccount2.ptr, sp.route_l1[l].ptr,
                        ci(dm.T), ci(sp.Tc2), ci(H), ci(D), self.windows[l], ci(sp.K),
                    });
                    break :blk_r sp.route_l1[l].ptr;
                } else sp.route_l2.ptr;
                const sp_grid = [3]u32{ @intCast((dm.T + 3) / 4), @intCast(H), @intCast(dm.B) };
                try dev.launch(k.sparse_attn_fwd, sp_grid, .{ 32, 4, 1 }, 0, .{
                    a.qkv.ptr,       a.o.ptr,         a.lse.ptr,        sp.cid2.ptr,
                    sp.cstart2.ptr,  sp.ccount.ptr,   sp.ccount2.ptr,   route_ptr,
                    ci(dm.T),        ci(sp.Tc2),      ci(H),            ci(D),
                    self.windows[l], ci(sp.K),        ci(@as(u32, if (sp.per_l1) 1 else 0)),
                });
            } else if (dev.tf32)
                try dev.launch(k.attn_fwd_tc, att_grid, .{ 128, 1, 1 }, 0, .{ a.qkv.ptr, a.o.ptr, a.lse.ptr, ci(dm.T), ci(H), self.windows[l], loPtr(dm) })
            else if (dev.fp16_tc)
                try dev.launch(k.attn_fwd_f16, att_grid, .{ 128, 1, 1 }, 0, .{ a.qkv.ptr, a.o.ptr, a.lse.ptr, ci(dm.T), ci(H), self.windows[l], loPtr(dm) })
            else
                try dev.launch(k.attn_fwd, att_grid, .{ 64, 1, 1 }, 0, .{ a.qkv.ptr, a.o.ptr, a.lse.ptr, ci(dm.T), ci(H), self.windows[l], loPtr(dm) });
            try dev.gemm(false, false, N, d, d, 1, a.o, t(P, lp.wo), 0, a.x_mid);
            const x_out = self.xs[l + 1];
            if (f16_acts) {
                if (self.moe != null) {
                    try dev.launch(k.rmsnorm_res_fwd_dual, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2.ptr, a.h2_f16.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2_f16.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemmF16In(false, false, N, ff, d, 1, a.h2_f16, 1.0, t(P, lp.w1), 1.0, 0, a.a);
                try dev.launch(k.gelu_fwd_f16, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, a.u_f16.ptr, @as(i64, @intCast(nff)) });
                try dev.gemmF16In(false, false, N, d, ff, 1, a.u_f16, 1.0, t(P, lp.w2), 1.0, 0, x_out);
            } else {
                try dev.launch(k.rmsnorm_res_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                try dev.gemm(false, false, N, ff, d, 1, a.h2, t(P, lp.w1), 0, a.a);
                try dev.launch(k.gelu_fwd, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, a.u.ptr, @as(i64, @intCast(nff)) });
                try dev.gemm(false, false, N, d, ff, 1, a.u, t(P, lp.w2), 0, x_out);
            }
            if (self.moe) |moe| {
                const nv = if (dm.n_valid > 0) dm.n_valid else N;
                try moe.forwardLayer(l, dev, k, P, a.h2, x_out, N, dm.ccount_ptr, dm.T, nv, dm.want_grad);
            }
            if (l + 1 == self.layers.len) {
                try dev.launch(k.hpgm_add_inplace, add_grid, .{ 256, 1, 1 }, 0, .{ x_out.ptr, a.x_mid.ptr, ci(N * d) });
            }
        }
    }

    /// Single-position KV-cached forward step for `B_cur` sequences at position `pos`.
    /// Input must be in `xs[0][0..B_cur*d]`; output is written to `xs[L][0..B_cur*d]`.
    pub fn forwardStep(self: *Stack, dev: *Device, k: *const ops.Kernels, P: Buf, kv: *const KvCache, layer_off: usize, B_cur: usize, pos: usize) !void {
        const dm = self.dims;
        const N = B_cur;
        const d = dm.d;
        const ff = dm.ff;
        const H = dm.H;
        const D = dm.D();
        std.debug.assert(B_cur <= kv.B_max and pos < kv.T_max and d == kv.d);
        const nff = N * ff;
        const gelu_grid = grid1((nff >> 2) + (nff & 3), 256);
        const add_grid = grid1(((N * d) >> 2) + ((N * d) & 3), 256);
        for (self.layers, self.acts, 0..) |lp, a, l| {
            const x = self.xs[l];
            const f16_acts = dev.fp16_tc and a.h1_f16.ptr != 0;
            if (f16_acts) {
                if (l == 0) {
                    try dev.launch(k.rmsnorm_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, t(P, lp.g1).ptr, a.h1_f16.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.acts[l - 1].x_mid.ptr, x.ptr, t(P, lp.g1).ptr, x.ptr, a.h1_f16.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemmF16In(false, false, N, 3 * d, d, 1, a.h1_f16, 1.0, t(P, lp.wqkv), 1.0, 0, a.qkv);
            } else {
                if (l == 0) {
                    try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, t(P, lp.g1).ptr, a.h1.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.acts[l - 1].x_mid.ptr, x.ptr, t(P, lp.g1).ptr, x.ptr, a.h1.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemm(false, false, N, 3 * d, d, 1, a.h1, t(P, lp.wqkv), 0, a.qkv);
            }
            const kl = kv.k[layer_off + l];
            const vl = kv.v[layer_off + l];
            try dev.launch(k.attn_decode_step, .{ @intCast(H), @intCast(B_cur), 1 }, .{ 32, 1, 1 }, 0, .{
                a.qkv.ptr, kl.ptr, vl.ptr, a.o.ptr, ci(B_cur), ci(kv.T_max), ci(pos), ci(H), ci(D), dm.rope_base, self.windows[l],
            });
            try dev.gemm(false, false, N, d, d, 1, a.o, t(P, lp.wo), 0, a.x_mid);
            const x_out = self.xs[l + 1];
            if (f16_acts) {
                if (self.moe != null) {
                    try dev.launch(k.rmsnorm_res_fwd_dual, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2.ptr, a.h2_f16.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2_f16.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemmF16In(false, false, N, ff, d, 1, a.h2_f16, 1.0, t(P, lp.w1), 1.0, 0, a.a);
                try dev.launch(k.gelu_fwd_f16, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, a.u_f16.ptr, @as(i64, @intCast(nff)) });
                try dev.gemmF16In(false, false, N, d, ff, 1, a.u_f16, 1.0, t(P, lp.w2), 1.0, 0, x_out);
            } else {
                try dev.launch(k.rmsnorm_res_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                try dev.gemm(false, false, N, ff, d, 1, a.h2, t(P, lp.w1), 0, a.a);
                try dev.launch(k.gelu_fwd, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, a.u.ptr, @as(i64, @intCast(nff)) });
                try dev.gemm(false, false, N, d, ff, 1, a.u, t(P, lp.w2), 0, x_out);
            }
            if (self.moe) |moe| {
                const nv = if (dm.n_valid > 0) dm.n_valid else N;
                try moe.forwardLayer(l, dev, k, P, a.h2, x_out, N, dm.ccount_ptr, dm.T, nv, dm.want_grad);
            }
            if (l + 1 == self.layers.len) {
                try dev.launch(k.hpgm_add_inplace, add_grid, .{ 256, 1, 1 }, 0, .{ x_out.ptr, a.x_mid.ptr, ci(N * d) });
            }
        }
    }

    /// Single-position KV-cached forward step for `n_act` active sequences at variable per-sequence
    /// cache slots (`seq_ids[0..n_act]`) and positions (`pos_arr[0..n_act]`), used by B-det chunk-level
    /// `main` / `main_hi` stacks. Input must be in `xs[0][0..n_act*d]`; output in `xs[L][0..n_act*d]`.
    pub fn forwardStepVar(
        self: *Stack,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        kv: *const KvCache,
        layer_off: usize,
        n_act: usize,
        seq_ids: ops.IBuf,
        pos_arr: ops.IBuf,
        s_topic_kv: ?[]const Buf,
    ) !void {
        const dm = self.dims;
        const N = n_act;
        const d = dm.d;
        const ff = dm.ff;
        const H = dm.H;
        const D = dm.D();
        std.debug.assert(n_act > 0 and n_act <= kv.B_max and d == kv.d);
        const nff = N * ff;
        const gelu_grid = grid1((nff >> 2) + (nff & 3), 256);
        const add_grid = grid1(((N * d) >> 2) + ((N * d) & 3), 256);
        for (self.layers, self.acts, 0..) |lp, a, l| {
            const x = self.xs[l];
            const f16_acts = dev.fp16_tc and a.h1_f16.ptr != 0;
            if (f16_acts) {
                if (l == 0) {
                    try dev.launch(k.rmsnorm_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, t(P, lp.g1).ptr, a.h1_f16.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.acts[l - 1].x_mid.ptr, x.ptr, t(P, lp.g1).ptr, x.ptr, a.h1_f16.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemmF16In(false, false, N, 3 * d, d, 1, a.h1_f16, 1.0, t(P, lp.wqkv), 1.0, 0, a.qkv);
            } else {
                if (l == 0) {
                    try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, t(P, lp.g1).ptr, a.h1.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.acts[l - 1].x_mid.ptr, x.ptr, t(P, lp.g1).ptr, x.ptr, a.h1.ptr, a.r1.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemm(false, false, N, 3 * d, d, 1, a.h1, t(P, lp.wqkv), 0, a.qkv);
            }
            const kl = kv.k[layer_off + l];
            const vl = kv.v[layer_off + l];
            if (self.sparse_step) |sp| {
                if (sp.per_l1) {
                    try dev.launch(k.sparse_attn_decode_step_var_l1, .{ @intCast(H), @intCast(n_act), 1 }, .{ 32, 1, 1 }, 0, .{
                        a.qkv.ptr,         kl.ptr,           vl.ptr,            a.o.ptr,
                        seq_ids.ptr,       pos_arr.ptr,      sp.k_cmp_kv[l].ptr, sp.cstart2_kv.ptr,
                        sp.cend2_kv.ptr,   sp.cur_mq_kv.ptr, ci(n_act),          ci(kv.T_max),
                        ci(H),             ci(D),            dm.rope_base,       self.windows[l],
                        ci(sp.K),
                    });
                } else {
                    try dev.launch(k.sparse_attn_decode_step_var, .{ @intCast(H), @intCast(n_act), 1 }, .{ 32, 1, 1 }, 0, .{
                        a.qkv.ptr,        kl.ptr,           vl.ptr,            a.o.ptr,
                        seq_ids.ptr,      pos_arr.ptr,      sp.route_l2_kv.ptr, sp.cstart2_kv.ptr,
                        sp.cend2_kv.ptr,  sp.cur_mq_kv.ptr, ci(n_act),          ci(kv.T_max),
                        ci(H),            ci(D),            dm.rope_base,       self.windows[l],
                        ci(sp.K),
                    });
                }
            } else {
                try dev.launch(k.attn_decode_step_var, .{ @intCast(H), @intCast(n_act), 1 }, .{ 32, 1, 1 }, 0, .{
                    a.qkv.ptr, kl.ptr, vl.ptr, a.o.ptr, seq_ids.ptr, pos_arr.ptr, ci(n_act), ci(kv.T_max), ci(H), ci(D), dm.rope_base, self.windows[l],
                });
            }
            try dev.gemm(false, false, N, d, d, 1, a.o, t(P, lp.wo), 0, a.x_mid);
            const x_out = self.xs[l + 1];
            if (f16_acts) {
                if (self.moe != null) {
                    try dev.launch(k.rmsnorm_res_fwd_dual, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2.ptr, a.h2_f16.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                } else {
                    try dev.launch(k.rmsnorm_res_fwd_f16, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2_f16.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                }
                try dev.gemmF16In(false, false, N, ff, d, 1, a.h2_f16, 1.0, t(P, lp.w1), 1.0, 0, a.a);
                try dev.launch(k.gelu_fwd_f16, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, a.u_f16.ptr, @as(i64, @intCast(nff)) });
                try dev.gemmF16In(false, false, N, d, ff, 1, a.u_f16, 1.0, t(P, lp.w2), 1.0, 0, x_out);
            } else {
                try dev.launch(k.rmsnorm_res_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, a.x_mid.ptr, t(P, lp.g2).ptr, a.x_mid.ptr, a.h2.ptr, a.r2.ptr, ci(N), ci(d), dm.eps });
                try dev.gemm(false, false, N, ff, d, 1, a.h2, t(P, lp.w1), 0, a.a);
                try dev.launch(k.gelu_fwd, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, a.u.ptr, @as(i64, @intCast(nff)) });
                try dev.gemm(false, false, N, d, ff, 1, a.u, t(P, lp.w2), 0, x_out);
            }
            if (self.moe) |moe| {
                const st_buf: Buf = if (s_topic_kv) |stk| stk[l] else .{};
                try moe.forwardStep(l, dev, k, P, a.h2, x_out, n_act, seq_ids, pos_arr, st_buf);
            }
            if (l + 1 == self.layers.len) {
                try dev.launch(k.hpgm_add_inplace, add_grid, .{ 256, 1, 1 }, 0, .{ x_out.ptr, a.x_mid.ptr, ci(N * d) });
            }
        }
    }

    /// `dx` holds d(output) on entry and d(input) on exit. Parameter gradients are written
    /// (not accumulated) into `G`, except norm gains which are accumulated (G must be zeroed).
    pub fn backward(self: *Stack, dev: *Device, k: *const ops.Kernels, P: Buf, G: Buf, ws: Workspace, dx: Buf) !void {
        return self.backwardEx(dev, k, P, G, ws, dx, false, false, false, true, false);
    }

    /// N25 exact scoped backward:
    ///   - `skip_dense_grads`: skip all dense Transformer parameter-gradient GEMMs & norm `dg` writes (compute `dx` only).
    ///   - `skip_moe_expert_grads`: skip SlowMoE `dW1`/`dW2` (used by `addon_only`).
    ///   - `skip_moe_router_grads`: skip SlowMoE `dW_r` (and `dW_rt` unless `allow_moe_wrt` is true).
    ///   - `stop_at_layer0_moe`: at `l == 0`, skip dense MLP, attention, and norm backward after computing MoE/AddonMoE grads.
    pub fn backwardEx(
        self: *Stack,
        dev: *Device,
        k: *const ops.Kernels,
        P: Buf,
        G: Buf,
        ws: Workspace,
        dx: Buf,
        skip_dense_grads: bool,
        skip_moe_expert_grads: bool,
        skip_moe_router_grads: bool,
        allow_moe_wrt: bool,
        stop_at_layer0_moe: bool,
    ) !void {
        const dm = self.dims;
        const N = dm.N();
        const d = dm.d;
        const ff = dm.ff;
        const H = dm.H;
        const D = dm.D();
        const rms_blocks: u32 = @intCast(@min((N + 7) / 8, @as(usize, dev.sm_count) * 8));
        const rms_shared: u32 = @intCast(8 * d * @sizeOf(f32));
        const att_grid = [3]u32{ @intCast((dm.T + 63) / 64), @intCast(H), @intCast(dm.B) };
        const nff = N * ff;
        const gelu_grid = grid1((nff >> 2) + (nff & 3), 256);
        var l: usize = self.layers.len;
        while (l > 0) {
            l -= 1;
            const lp = self.layers[l];
            const a = self.acts[l];
            const f16_acts = dev.fp16_tc and a.h1_f16.ptr != 0 and ws.du_f16.ptr != 0;
            const stop_here = stop_at_layer0_moe and l == 0;
            // MLP (skipped entirely at l == 0 when stop_at_layer0_moe is true since dense MLP is frozen and parallel to MoE)
            if (!stop_here) {
                try dev.gemm(false, true, N, ff, d, 1, dx, t(P, lp.w2), 0, ws.du);
                if (f16_acts) {
                    if (!skip_dense_grads) try dev.gemmF16In(true, false, ff, d, N, 1, a.u_f16, 1.0, dx, 512.0, 0, t(G, lp.w2));
                    try dev.launch(k.gelu_bwd_f16, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, ws.du.ptr, ws.du_f16.ptr, @as(i64, @intCast(nff)), @as(f32, 512.0) });
                    if (!skip_dense_grads) try dev.gemmF16In(true, false, d, ff, N, 1, a.h2_f16, 1.0, ws.du_f16, 512.0, 0, t(G, lp.w1));
                    try dev.gemmF16In(false, true, N, d, ff, 1, ws.du_f16, 512.0, t(P, lp.w1), 1.0, 0, ws.dh);
                } else {
                    if (!skip_dense_grads) try dev.gemm(true, false, ff, d, N, 1, a.u, dx, 0, t(G, lp.w2));
                    try dev.launch(k.gelu_bwd, gelu_grid, .{ 256, 1, 1 }, 0, .{ a.a.ptr, ws.du.ptr, @as(i64, @intCast(nff)) });
                    if (!skip_dense_grads) try dev.gemm(true, false, d, ff, N, 1, a.h2, ws.du, 0, t(G, lp.w1));
                    try dev.gemm(false, true, N, d, ff, 1, ws.du, t(P, lp.w1), 0, ws.dh);
                }
            }
            if (self.moe) |moe| {
                try moe.backwardLayerEx(l, dev, k, P, G, a.h2, dx, ws.dh, N, dm.ccount_ptr, dm.T, skip_moe_expert_grads, skip_moe_router_grads, allow_moe_wrt, stop_here);
            }
            if (stop_here) break;
            const dg2_ptr: u64 = if (skip_dense_grads) 0 else t(G, lp.g2).ptr;
            try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ a.x_mid.ptr, t(P, lp.g2).ptr, a.r2.ptr, ws.dh.ptr, dx.ptr, dg2_ptr, ci(N), ci(d) });
            // attention
            try dev.gemm(false, true, N, d, d, 1, dx, t(P, lp.wo), 0, ws.dO);
            if (!skip_dense_grads) try dev.gemm(true, false, d, d, N, 1, a.o, dx, 0, t(G, lp.wo));
            try dev.launch(k.attn_bwd_pre, grid1(N * H * 32, 256), .{ 256, 1, 1 }, 0, .{ a.o.ptr, ws.dO.ptr, ws.dvec.ptr, ci(N), ci(dm.T), ci(H), ci(D) });
            const bwd_args = .{ a.qkv.ptr, ws.dO.ptr, a.lse.ptr, ws.dvec.ptr, ws.dqkv.ptr, ci(dm.T), ci(H), self.windows[l], loPtr(dm) };
            if (dev.tf32) {
                try dev.launch(k.attn_bwd_dq_tc, att_grid, .{ 128, 1, 1 }, 0, bwd_args);
                try dev.launch(k.attn_bwd_dkv_tc, att_grid, .{ 128, 1, 1 }, 0, bwd_args);
            } else if (dev.fp16_tc) {
                try dev.launch(k.attn_bwd_dq_f16, att_grid, .{ 128, 1, 1 }, 0, bwd_args);
                try dev.launch(k.attn_bwd_dkv_f16, att_grid, .{ 128, 1, 1 }, 0, bwd_args);
            } else {
                try dev.launch(k.attn_bwd_dq, att_grid, .{ 64, 1, 1 }, 0, bwd_args);
                try dev.launch(k.attn_bwd_dkv, att_grid, .{ 64, 1, 1 }, 0, bwd_args);
            }
            if (self.sparse) |sp| {
                const route_ptr: u64 = if (sp.per_l1) sp.route_l1[l].ptr else sp.route_l2.ptr;
                const sp_grid = [3]u32{ @intCast((dm.T + 3) / 4), @intCast(H), @intCast(dm.B) };
                try dev.launch(k.sparse_attn_bwd_routed, sp_grid, .{ 32, 4, 1 }, 0, .{
                    a.qkv.ptr,       ws.dO.ptr,      a.lse.ptr,        ws.dvec.ptr,
                    ws.dqkv.ptr,     sp.cid2.ptr,    sp.cstart2.ptr,   sp.ccount.ptr,
                    sp.ccount2.ptr,  route_ptr,      ci(dm.T),         ci(sp.Tc2),
                    ci(H),           ci(D),          self.windows[l],  ci(sp.K),
                    ci(@as(u32, if (sp.per_l1) 1 else 0)),
                });
            }
            if (f16_acts) {
                try dev.launch(k.rope_bwd_f16, grid1(N * d / 2, 256), .{ 256, 1, 1 }, 0, .{ ws.dqkv.ptr, ws.dqkv_f16.ptr, ci(N), ci(dm.T), ci(H), ci(D), dm.rope_base, @as(f32, 512.0) });
                if (!skip_dense_grads) try dev.gemmF16In(true, false, d, 3 * d, N, 1, a.h1_f16, 1.0, ws.dqkv_f16, 512.0, 0, t(G, lp.wqkv));
                try dev.gemmF16In(false, true, N, d, 3 * d, 1, ws.dqkv_f16, 512.0, t(P, lp.wqkv), 1.0, 0, ws.dh);
            } else {
                try dev.launch(k.rope, grid1(N * d / 2, 256), .{ 256, 1, 1 }, 0, .{ ws.dqkv.ptr, ci(N), ci(dm.T), ci(H), ci(D), dm.rope_base, @as(f32, -1) });
                if (!skip_dense_grads) try dev.gemm(true, false, d, 3 * d, N, 1, a.h1, ws.dqkv, 0, t(G, lp.wqkv));
                try dev.gemm(false, true, N, d, 3 * d, 1, ws.dqkv, t(P, lp.wqkv), 0, ws.dh);
            }
            const dg1_ptr: u64 = if (skip_dense_grads) 0 else t(G, lp.g1).ptr;
            try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.xs[l].ptr, t(P, lp.g1).ptr, a.r1.ptr, ws.dh.ptr, dx.ptr, dg1_ptr, ci(N), ci(d) });
        }
    }
};
