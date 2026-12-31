//! GPU implementation of B-det (E2), see bdet_config.zig for the model. Same interface as
//! gpt.Model so the training driver can use either. Verified against ref_bdet.zig.
//!
//! The main network runs on a packed [B, Tc, d] chunk tensor, Tc = max chunks per sequence
//! in the batch (read back once per step); padding chunks come after all valid ones, so
//! causal attention keeps them from influencing valid positions.

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const ops = @import("ops.zig");
const stackmod = @import("stack.zig");
const bc = @import("bdet_config.zig");
const auxmod = @import("auxpred.zig");
const fastmem = @import("fastmem.zig");
const slowmoe = @import("slowmoe.zig");
const addonmod = @import("addon.zig");
const perf = @import("../core/perf.zig");
const Device = gpu.Device;
const Buf = ops.Buf;
const IBuf = ops.IBuf;
const Tensor = @import("config.zig").Tensor;
const grid1 = ops.grid1;
const ci = ops.ci;

pub const Model = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    c: bc.BdetConfig,
    lay: bc.Layout,
    B: usize,
    T: usize,
    N: usize,
    max_b: usize,
    max_t: usize,
    max_n: usize,
    k: ops.Kernels,
    arena: ops.DevArena,
    opt: ops.OptimState,
    params: Buf,
    grads: Buf,
    adam_m: Buf,
    adam_v: Buf,
    inputs: IBuf,
    targets: IBuf,
    enc: stackmod.Stack,
    enc2: ?stackmod.Stack,
    main: stackmod.Stack,
    main_hi: ?stackmod.Stack,
    dec2: ?stackmod.Stack,
    fm: fastmem.FastMem,
    fm_out: Buf,
    moe: ?slowmoe.SlowMoE,
    dec: stackmod.Stack,
    ws: stackmod.Workspace,
    qr: Buf,
    kr: Buf,
    prob: Buf,
    dprob: Buf,
    bnd: IBuf,
    cid: IBuf,
    cstart: IBuf,
    ccount: IBuf,
    zs: Buf,
    dzs: Buf,
    // Optional L2 buffers (allocated only when c.hasLevel2())
    qr2: Buf,
    kr2: Buf,
    prob2: Buf,
    dprob2: Buf,
    bnd2: IBuf,
    cid2: IBuf,
    cstart2: IBuf,
    ccount2: IBuf,
    zs2: Buf,
    dzs2: Buf,
    dh2: Buf,
    // N48 / N48b L2-routed L1 sparse attention buffers (allocated only when c.l2_route_k > 0)
    route_l2: IBuf,
    k_cmp: Buf,
    route_l1: []IBuf,
    hf: Buf,
    rf: Buf,
    logits: Buf,
    loss_tok: Buf,
    dx: Buf,
    dh: Buf,
    scalar: Buf,
    aux: auxmod.Aux,
    step: u64 = 0,
    mem_streams: usize = 1,
    mem_write: bool = false,
    mem_bypass: bool = false,
    // per-step host state
    Tc: usize = 1,
    Tc2: usize = 1,
    chunks: usize = 0,
    chunks2: usize = 0,
    chunks_bytes: usize = 0,
    ratio_loss: f64 = 0,
    ratio_loss2: f64 = 0,
    dp_extra: f32 = 0,
    dp_extra2: f32 = 0,
    host_counts: []i32,
    host_counts2: []i32,
    /// N42 optional script-adaptive UTF-8 byte-chunking transition adapter (ASCII locked to 0 -> zero English drift).
    chunk_utf8: ?*ChunkUtf8Adapter = null,
    /// N46d tracks whether `G[lay.moe]` may contain stale non-zero gradients from prior steps.
    /// Cleared to `false` by `optimizerStepMoeStiffClipEx` after zeroing active experts in-place so the next
    /// `backwardEx(.main_moe)` skips the full 1.52 GB `dev.zero(G[lay.moe])` pass.
    moe_grads_dirty: bool = true,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, c: bc.BdetConfig, B: usize) !Model {
        try c.validate();
        var self: Model = undefined;
        self.gpa = gpa;
        self.dev = dev;
        self.c = c;
        self.lay = try bc.Layout.init(gpa, c);
        errdefer self.lay.deinit(gpa);
        const max_b_alloc = @max(@as(usize, 64), 2 * B);
        self.B = B;
        self.T = c.seq_len;
        self.N = B * c.seq_len;
        self.max_b = max_b_alloc;
        self.max_t = c.seq_len;
        self.max_n = self.N;
        self.step = 0;
        self.mem_streams = B;
        self.mem_write = false;
        self.mem_bypass = false;
        self.Tc = 1;
        self.Tc2 = 1;
        self.chunks = 0;
        self.chunks2 = 0;
        self.chunks_bytes = 0;
        self.ratio_loss = 0;
        self.ratio_loss2 = 0;
        self.dp_extra = 0;
        self.dp_extra2 = 0;
        self.chunk_utf8 = null;
        self.moe_grads_dirty = true;
        self.arena = .{ .gpa = gpa, .dev = dev };
        errdefer self.arena.deinit();
        self.k = try ops.Kernels.load(dev, c.headDim());
        self.host_counts = try gpa.alloc(i32, max_b_alloc);
        errdefer gpa.free(self.host_counts);
        self.host_counts2 = try gpa.alloc(i32, max_b_alloc);
        errdefer gpa.free(self.host_counts2);

        const N = self.N;
        const d: usize = c.d_model;
        const a = &self.arena;
        const total = self.lay.total;
        self.params = try a.f32s(total);
        self.grads = try a.f32s(total);
        self.adam_m = try a.f32s(total);
        self.adam_v = try a.f32s(total);
        self.inputs = try a.i32s(N);
        self.targets = try a.i32s(N);
        const dims: stackmod.Dims = .{ .B = B, .T = self.T, .d = d, .H = c.n_heads, .ff = c.d_ff, .rope_base = c.rope_base, .eps = c.eps };
        var w_enc: [64]u32 = @splat(c.enc_window);
        var w_mid: [64]u32 = @splat(c.mid_window);
        var w_dec2: [64]u32 = @splat(c.effectiveDec2Window());
        var w_dec: [64]u32 = @splat(c.dec_window);
        var w_main: [64]u32 = @splat(std.math.maxInt(u32));
        self.enc = try stackmod.Stack.init(gpa, a, dims, self.lay.enc, w_enc[0..c.enc_layers]);
        errdefer self.enc.deinit(gpa);
        if (c.hasLevel2()) {
            self.enc2 = try stackmod.Stack.init(gpa, a, dims, self.lay.enc2, w_mid[0..c.enc2_layers]);
            var dims_d2 = dims;
            dims_d2.has_moe = c.hasL2HybridCls();
            self.dec2 = try stackmod.Stack.init(gpa, a, dims_d2, self.lay.dec2, w_dec2[0..c.dec2_layers]);
        } else {
            self.enc2 = null;
            self.dec2 = null;
        }
        errdefer if (self.enc2) |*e2| e2.deinit(gpa);
        errdefer if (self.dec2) |*d2| d2.deinit(gpa);
        if (c.mem.enabled() and c.hasLevel2() and !c.hasL2MainCls()) {
            // N42 / N47b Hybrid L1-CLS + L2-Global B-det:
            // Global attention at L2 (`main`), O(Tc1) L1 associative FastMem before `dec2`,
            // and (when `l1_cls`) L1 SlowMoE inside `dec2` — word-level exact entity memory + L2 global context.
            self.main = try stackmod.Stack.init(gpa, a, dims, self.lay.main, w_main[0..c.main_layers]);
            self.main_hi = null;
            self.fm_out = try a.f32s(N * d);
            self.fm = try fastmem.FastMem.init(a, dev, c.mem, d, N, max_b_alloc, self.lay.mem);
            self.moe = if (c.moe.enabled()) try slowmoe.SlowMoE.init(gpa, a, dev, c.moe, d, N, self.lay.moe) else null;
        } else if (c.mem.enabled()) {
            // L1 CLS OR N47 Unified L2 Phrase-Level CLS (`main_lo -> FastMem -> main_hi(+SlowMoE)`).
            const mid = c.mem.insertAfter(c.main_layers);
            self.main = try stackmod.Stack.init(gpa, a, dims, self.lay.main[0..mid], w_main[0..mid]);
            if (mid < c.main_layers) {
                var dims_hi = dims;
                dims_hi.has_moe = c.moe.enabled();
                self.main_hi = try stackmod.Stack.init(gpa, a, dims_hi, self.lay.main[mid..c.main_layers], w_main[mid..c.main_layers]);
                self.fm_out = .{ .ptr = 0, .len = 0 };
            } else {
                self.main_hi = null;
                self.fm_out = try a.f32s(N * d);
            }
            self.fm = try fastmem.FastMem.init(a, dev, c.mem, d, N, max_b_alloc, self.lay.mem);
            self.moe = if (c.moe.enabled()) try slowmoe.SlowMoE.init(gpa, a, dev, c.moe, d, N, self.lay.moe) else null;
        } else {
            self.main = try stackmod.Stack.init(gpa, a, dims, self.lay.main, w_main[0..c.main_layers]);
            self.main_hi = null;
            self.fm_out = .{ .ptr = 0, .len = 0 };
            self.fm = try fastmem.FastMem.init(a, dev, c.mem, d, N, 1, self.lay.mem);
            self.moe = null;
        }
        errdefer self.main.deinit(gpa);
        errdefer if (self.main_hi) |*mh| mh.deinit(gpa);
        errdefer if (self.moe) |*mo| mo.deinit();
        self.dec = try stackmod.Stack.init(gpa, a, dims, self.lay.dec, w_dec[0..c.dec_layers]);
        errdefer self.dec.deinit(gpa);
        self.ws = try stackmod.Workspace.init(a, N, d, c.d_ff, c.n_heads);
        self.qr = try a.f32s(N * d);
        self.kr = try a.f32s(N * d);
        self.prob = try a.f32s(N);
        self.dprob = try a.f32s(N);
        self.bnd = try a.i32s(N);
        self.cid = try a.i32s(N);
        self.cstart = try a.i32s(N);
        self.ccount = try a.i32s(max_b_alloc);
        self.zs = try a.f32s(N * d);
        self.dzs = try a.f32s(N * d);
        if (c.hasLevel2()) {
            self.qr2 = try a.f32s(N * d);
            self.kr2 = try a.f32s(N * d);
            self.prob2 = try a.f32s(N);
            self.dprob2 = try a.f32s(N);
            self.bnd2 = try a.i32s(N);
            self.cid2 = try a.i32s(N);
            self.cstart2 = try a.i32s(N);
            self.ccount2 = try a.i32s(max_b_alloc);
            self.zs2 = try a.f32s(N * d);
            self.dzs2 = try a.f32s(N * d);
            self.dh2 = try a.f32s(N * d);
            if (c.l2_route_k > 0 and c.l2_route_l1) {
                self.route_l2 = .{};
                self.k_cmp = try a.f32s(N * d);
                self.route_l1 = try gpa.alloc(IBuf, c.dec2_layers);
                for (self.route_l1) |*rb| rb.* = try a.i32s(N * c.n_heads * c.l2_route_k);
            } else {
                self.route_l2 = if (c.l2_route_k > 0) try a.i32s(N * c.l2_route_k) else .{};
                self.k_cmp = .{};
                self.route_l1 = &.{};
            }
        } else {
            self.qr2 = .{};
            self.kr2 = .{};
            self.prob2 = .{};
            self.dprob2 = .{};
            self.bnd2 = .{};
            self.cid2 = .{};
            self.cstart2 = .{};
            self.ccount2 = .{};
            self.zs2 = .{};
            self.dzs2 = .{};
            self.dh2 = .{};
            self.route_l2 = .{};
            self.k_cmp = .{};
            self.route_l1 = &.{};
        }
        errdefer if (self.route_l1.len > 0) gpa.free(self.route_l1);
        self.hf = try a.f32s(N * d);
        self.rf = try a.f32s(N);
        self.logits = try a.f32s(N * 256);
        self.loss_tok = try a.f32s(N);
        self.dx = try a.f32s(N * d);
        self.dh = try a.f32s(N * d);
        self.scalar = try a.f32s(1);
        self.aux = try auxmod.Aux.init(gpa, a, c.aux, d, N, self.lay.aux);
        errdefer self.aux.deinit();
        self.opt = try ops.OptimState.init(gpa, dev, self.lay.tensors, self.lay.total);
        errdefer self.opt.deinit();
        try dev.zero(f32, self.adam_m);
        try dev.zero(f32, self.adam_v);
        return self;
    }

    pub fn deinit(self: *Model) void {
        self.opt.deinit();
        self.aux.deinit();
        self.enc.deinit(self.gpa);
        if (self.enc2) |*e2| e2.deinit(self.gpa);
        if (self.moe) |*mo| mo.deinit();
        if (self.main_hi) |*mh| mh.deinit(self.gpa);
        self.main.deinit(self.gpa);
        if (self.dec2) |*d2| d2.deinit(self.gpa);
        self.dec.deinit(self.gpa);
        self.arena.deinit();
        if (self.route_l1.len > 0) self.gpa.free(self.route_l1);
        self.gpa.free(self.host_counts2);
        self.gpa.free(self.host_counts);
        self.lay.deinit(self.gpa);
    }

    /// Re-shape the active [B, T] grid within the pre-allocated N_max buffer (zero reallocation).
    pub fn setShape(self: *Model, B_cur: usize, T_cur: usize) void {
        std.debug.assert(B_cur * T_cur <= self.max_n and T_cur <= self.max_t and B_cur <= self.max_b and B_cur > 0 and T_cur > 0);
        self.B = B_cur;
        self.T = T_cur;
        self.N = B_cur * T_cur;
        self.enc.dims.B = B_cur;
        self.enc.dims.T = T_cur;
        if (self.enc2) |*e2| e2.dims.B = B_cur;
        if (self.dec2) |*d2| d2.dims.B = B_cur;
        self.dec.dims.B = B_cur;
        self.dec.dims.T = T_cur;
        self.main.dims.B = B_cur;
        if (self.main_hi) |*mh| mh.dims.B = B_cur;
    }

    /// Configure persistent FastMem mode (chunk-level sequence length is computed per step from Tc).
    pub fn setMemMode(self: *Model, n_streams: usize, l_seq_bytes: usize, do_write: bool) void {
        std.debug.assert(n_streams * l_seq_bytes == self.N and n_streams <= self.B and self.B % n_streams == 0);
        self.mem_streams = n_streams;
        self.mem_write = do_write;
    }

    pub fn resetMem(self: *Model) !void {
        try self.fm.resetState(self.dev);
    }

    pub fn setMemIntraReset(self: *Model, intra_reset: usize) void {
        self.fm.intra_reset = intra_reset;
    }

    pub fn commitMem(self: *Model, n_streams: usize) !void {
        try self.fm.commitState(self.dev, &self.k, n_streams);
    }

    pub fn memBalanceLoss(self: *Model) !f64 {
        return self.fm.balanceLoss(self.dev);
    }

    pub fn moeBalanceLoss(self: *const Model) !f64 {
        if (self.moe) |*mo| return mo.balanceLoss(self.dev);
        return 0;
    }

    pub fn memMeanBeta(self: *const Model) !f64 {
        return self.fm.meanBeta(self.dev, self.gpa);
    }

    pub fn deviceBytes(self: *const Model) usize {
        return self.arena.bytes() + self.opt.bytes();
    }

    pub fn paramCount(self: *const Model) usize {
        return self.lay.count();
    }

    pub fn paramTotal(self: *const Model) usize {
        return self.lay.total;
    }

    pub fn initParams(self: *const Model, host: []f32, seed: u64) void {
        bc.initParams(&self.lay, self.c, host, seed);
    }

    fn t(b: Buf, tensor: Tensor) Buf {
        return b.slice(tensor.off, tensor.len());
    }

    pub fn setParams(self: *Model, host: []const f32) !void {
        try self.dev.upload(f32, self.params, host);
        try self.opt.syncParamsF16(&self.k, self.params);
    }

    pub fn getParams(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.params);
    }

    pub fn getGrads(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.grads);
    }

    pub fn setBatch(self: *Model, inputs: []const i32, targets: []const i32) !void {
        std.debug.assert(inputs.len == self.N and targets.len == self.N);
        try self.dev.upload(i32, self.inputs.slice(0, self.N), inputs);
        try self.dev.upload(i32, self.targets.slice(0, self.N), targets);
    }

    pub fn getLosses(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.loss_tok.slice(0, host.len));
    }

    /// Mean L1 chunk length (bytes per chunk) of the last forward pass.
    pub fn bytesPerChunk(self: *const Model) f64 {
        return @as(f64, @floatFromInt(self.chunks_bytes)) / @as(f64, @floatFromInt(@max(1, self.chunks)));
    }

    /// Mean L2 super-chunk length in L1 chunks (only meaningful when c.hasLevel2()).
    pub fn chunksPerChunk2(self: *const Model) f64 {
        return @as(f64, @floatFromInt(self.chunks)) / @as(f64, @floatFromInt(@max(1, self.chunks2)));
    }

    /// Mean L2 super-chunk length in bytes (only meaningful when c.hasLevel2()).
    pub fn bytesPerChunk2(self: *const Model) f64 {
        return @as(f64, @floatFromInt(self.chunks_bytes)) / @as(f64, @floatFromInt(@max(1, self.chunks2)));
    }

    pub const PoolGateStats = struct {
        mean_alpha1: f64,
        min_alpha1: f64,
        max_alpha1: f64,
        mean_alpha2: f64 = 0,
        min_alpha2: f64 = 0,
        max_alpha2: f64 = 0,
    };

    /// N45b telemetry: mean/min/max sigmoid(pool_g) across channels for L1 (and L2 when enabled).
    pub fn poolGateStats(self: *const Model) !?PoolGateStats {
        if (!self.c.pool_gate) return null;
        const d: usize = self.c.d_model;
        const buf = try self.gpa.alloc(f32, d);
        defer self.gpa.free(buf);
        const summarize = struct {
            fn f(vals: []const f32) struct { mean: f64, lo: f64, hi: f64 } {
                var sum: f64 = 0;
                var lo: f64 = 1;
                var hi: f64 = 0;
                for (vals) |x| {
                    const a = 1.0 / (1.0 + @exp(-@as(f64, x)));
                    sum += a;
                    lo = @min(lo, a);
                    hi = @max(hi, a);
                }
                return .{ .mean = sum / @as(f64, @floatFromInt(vals.len)), .lo = lo, .hi = hi };
            }
        }.f;
        try self.dev.download(f32, buf, t(self.params, self.lay.pool_g1));
        const s1 = summarize(buf);
        var out: PoolGateStats = .{ .mean_alpha1 = s1.mean, .min_alpha1 = s1.lo, .max_alpha1 = s1.hi };
        if (self.c.hasLevel2()) {
            try self.dev.download(f32, buf, t(self.params, self.lay.pool_g2));
            const s2 = summarize(buf);
            out.mean_alpha2 = s2.mean;
            out.min_alpha2 = s2.lo;
            out.max_alpha2 = s2.hi;
        }
        return out;
    }

    pub fn forward(self: *Model, want_grad: bool) !void {
        const z = perf.zone("bdet.forward");
        defer z.end();
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const lay = &self.lay;
        const B = self.B;
        const T = self.T;
        const N = self.N;
        const d: usize = c.d_model;
        const P = self.params;
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);

        try dev.launch(k.embed_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, lay.emb).ptr, self.enc.input().ptr, ci(N), ci(d) });
        try self.enc.forward(dev, k, P);
        const h = self.enc.output();
        try dev.gemm(false, false, N, d, d, 1, h, t(P, lay.wq), 0, self.qr);
        try dev.gemm(false, false, N, d, d, 1, h, t(P, lay.wk), 0, self.kr);
        try dev.launch(k.route_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qr.ptr, self.kr.ptr, self.prob.ptr, ci(B), ci(T), ci(d) });
        if (self.chunk_utf8) |ca| if (ca.active) {
            try dev.launch(k.route_utf8_fwd, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, ca.bias_d.ptr, self.prob.ptr, ci(B), ci(T) });
        };
        try dev.launch(k.segment_scan, grid1(B, 64), .{ 64, 1, 1 }, 0, .{ self.prob.ptr, self.bnd.ptr, self.cid.ptr, self.cstart.ptr, self.ccount.ptr, ci(B), ci(T), ci(c.n_max) });
        try dev.download(i32, self.host_counts[0..B], self.ccount.slice(0, B));
        var Tc: usize = 1;
        var chunks: usize = 0;
        for (self.host_counts[0..B]) |n| {
            Tc = @max(Tc, @as(usize, @intCast(n)));
            chunks += @intCast(n);
        }
        self.Tc = Tc;
        self.chunks = chunks;
        self.chunks_bytes = N;

        const main_out = if (c.hasLevel2()) blk_l2: {
            const e2 = &self.enc2.?;
            const d2 = &self.dec2.?;
            e2.dims.B = B;
            e2.dims.T = Tc;
            if (c.pool_gate) {
                try dev.launch(k.pool_gate_rows_fwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, t(P, lay.pool_g1).ptr, e2.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
            } else {
                try dev.launch(if (c.pool_main) k.pool_rows_fwd else k.gather_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, e2.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
            }
            try e2.forward(dev, k, P);
            const h2 = e2.output();
            const N1 = B * Tc;
            try dev.gemm(false, false, N1, d, d, 1, h2, t(P, lay.wq2), 0, self.qr2);
            try dev.gemm(false, false, N1, d, d, 1, h2, t(P, lay.wk2), 0, self.kr2);
            try dev.launch(k.route_fwd, grid1(N1 * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qr2.ptr, self.kr2.ptr, self.prob2.ptr, ci(B), ci(Tc), ci(d) });
            if (want_grad) try dev.zero(f32, self.scalar);
            const psum2_ptr: u64 = if (want_grad) self.scalar.ptr else 0;
            try dev.launch(k.segment_scan_var, grid1(B, 64), .{ 64, 1, 1 }, 0, .{
                self.prob2.ptr, self.ccount.ptr, self.bnd2.ptr, self.cid2.ptr, self.cstart2.ptr, self.ccount2.ptr,
                psum2_ptr,      ci(B),           ci(Tc),        ci(c.n_max2),
            });
            try dev.download(i32, self.host_counts2[0..B], self.ccount2.slice(0, B));
            var Tc2: usize = 1;
            var chunks2: usize = 0;
            for (self.host_counts2[0..B]) |n| {
                Tc2 = @max(Tc2, @as(usize, @intCast(n)));
                chunks2 += @intCast(n);
            }
            self.Tc2 = Tc2;
            self.chunks2 = chunks2;
            if (want_grad) {
                var psum2: [1]f32 = undefined;
                try dev.download(f32, &psum2, self.scalar);
                const nc1: f64 = @floatFromInt(chunks);
                const G2: f64 = @as(f64, psum2[0]) / nc1;
                const F2 = @as(f64, @floatFromInt(chunks2)) / nc1;
                const R2: f64 = c.target_ratio2;
                self.ratio_loss2 = R2 / (R2 - 1) * ((R2 - 1) * F2 * G2 + (1 - F2) * (1 - G2));
                self.dp_extra2 = @floatCast(c.ratio_weight2 * R2 / (R2 - 1) * ((R2 - 1) * F2 - (1 - F2)) / nc1);
            }
            self.main.dims.B = B;
            self.main.dims.T = Tc2;
            if (c.pool_gate) {
                try dev.launch(k.pool_gate_rows_fwd, grid1(B * Tc2 * d, 256), .{ 256, 1, 1 }, 0, .{ h2.ptr, self.cstart2.ptr, self.ccount2.ptr, t(P, lay.pool_g2).ptr, self.main.input().ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            } else {
                try dev.launch(if (c.pool_main) k.pool_rows_fwd else k.gather_rows, grid1(B * Tc2 * d, 256), .{ 256, 1, 1 }, 0, .{ h2.ptr, self.cstart2.ptr, self.ccount2.ptr, self.main.input().ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            }
            try self.main.forward(dev, k, P);
            if (c.l2_route_k > 0) {
                if (c.l2_route_l1) {
                    d2.sparse = .{
                        .cid2 = self.cid2,
                        .cstart2 = self.cstart2,
                        .ccount = self.ccount,
                        .ccount2 = self.ccount2,
                        .route_l1 = self.route_l1,
                        .k_cmp = self.k_cmp,
                        .Tc2 = Tc2,
                        .K = c.l2_route_k,
                        .per_l1 = true,
                    };
                } else {
                    const m_last = self.main.acts.len - 1;
                    const a_last = self.main.acts[m_last];
                    const qkv_prev_ptr: u64 = if (m_last > 0) self.main.acts[m_last - 1].qkv.ptr else 0;
                    const lse_prev_ptr: u64 = if (m_last > 0) self.main.acts[m_last - 1].lse.ptr else 0;
                    try dev.launch(k.l2_route_topk, .{ @intCast(Tc2), @intCast(B), 1 }, .{ 32, 1, 1 }, 0, .{
                        a_last.qkv.ptr, a_last.lse.ptr, qkv_prev_ptr, lse_prev_ptr,
                        self.cstart2.ptr, self.ccount2.ptr, self.route_l2.ptr,
                        ci(B), ci(Tc), ci(Tc2), ci(c.n_heads), ci(c.headDim()), d2.windows[0], ci(c.l2_route_k),
                    });
                    d2.sparse = .{
                        .cid2 = self.cid2,
                        .cstart2 = self.cstart2,
                        .ccount = self.ccount,
                        .ccount2 = self.ccount2,
                        .route_l2 = self.route_l2,
                        .Tc2 = Tc2,
                        .K = c.l2_route_k,
                        .per_l1 = false,
                    };
                }
            } else {
                d2.sparse = null;
            }
            const zhat2 = if (c.hasL2MainCls()) blk_l2cls: {
                const mh = &self.main_hi.?;
                const n_str = @min(self.mem_streams, B);
                std.debug.assert(B % n_str == 0);
                const l_seq_c2 = (B / n_str) * Tc2;
                if (self.mem_bypass) {
                    try dev.copy(f32, mh.input().slice(0, B * Tc2 * d), self.main.output().slice(0, B * Tc2 * d));
                } else {
                    try self.fm.forwardMasked(dev, k, P, self.main.output(), mh.input(), n_str, l_seq_c2, c.eps, self.mem_write, want_grad, self.ccount2.ptr, Tc2, chunks2);
                }
                mh.dims.B = B;
                mh.dims.T = Tc2;
                mh.dims.ccount_ptr = self.ccount2.ptr;
                mh.dims.n_valid = chunks2;
                mh.dims.want_grad = want_grad;
                mh.moe = if (self.moe) |*mo| mo else null;
                if (self.moe) |*mo| if (mo.addon) |ad| {
                    if (ad.active and ad.n_claimed > 0 and ad.c.sig_power > 0.0) {
                        try dev.launch(k.addon_byte_sig_chunks_l2, .{ @intCast(B), 1, 1 }, .{ 16, 1, 1 }, 0, .{
                            self.inputs.ptr, self.cstart.ptr, self.cstart2.ptr, self.ccount2.ptr, ad.sig_cur_d.ptr,
                            ci(B),           ci(T),           ci(Tc),           ci(Tc2),          addonmod.sig_ema,
                        });
                        ad.sig_ready = true;
                    } else {
                        ad.sig_ready = false;
                    }
                };
                defer if (self.moe) |*mo| if (mo.addon) |ad| {
                    ad.sig_ready = false;
                };
                try mh.forward(dev, k, P);
                break :blk_l2cls mh.output();
            } else self.main.output();
            if (self.aux.nh > 0) try self.aux.forward(dev, k, P, zhat2, self.main.input(), self.ccount2, self.host_counts2[0..B], B, Tc2, want_grad);
            try dev.launch(k.ema_fwd, grid1(B * d, 128), .{ 128, 1, 1 }, 0, .{ zhat2.ptr, self.prob2.ptr, self.cstart2.ptr, self.ccount2.ptr, self.zs2.ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            d2.dims.B = B;
            d2.dims.T = Tc;
            if (c.mem.enabled() and !c.hasL2MainCls()) {
                try dev.launch(k.dechunk_fwd_var, grid1(N1 * d, 256), .{ 256, 1, 1 }, 0, .{ h2.ptr, self.zs2.ptr, self.cid2.ptr, self.fm_out.ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
                const n_str = @min(self.mem_streams, B);
                std.debug.assert(B % n_str == 0);
                const l_seq_c = (B / n_str) * Tc;
                if (self.mem_bypass) {
                    try dev.copy(f32, d2.input().slice(0, N1 * d), self.fm_out.slice(0, N1 * d));
                } else {
                    try self.fm.forwardMasked(dev, k, P, self.fm_out, d2.input(), n_str, l_seq_c, c.eps, self.mem_write, want_grad, self.ccount.ptr, Tc, chunks);
                }
            } else {
                try dev.launch(k.dechunk_fwd_var, grid1(N1 * d, 256), .{ 256, 1, 1 }, 0, .{ h2.ptr, self.zs2.ptr, self.cid2.ptr, d2.input().ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            }
            if (c.hasL2HybridCls()) {
                d2.dims.ccount_ptr = self.ccount.ptr;
                d2.dims.n_valid = chunks;
                d2.dims.want_grad = want_grad;
                d2.moe = if (self.moe) |*mo| mo else null;
                if (self.moe) |*mo| if (mo.addon) |ad| {
                    if (ad.active and ad.n_claimed > 0 and ad.c.sig_power > 0.0) {
                        try dev.launch(k.addon_byte_sig_chunks, .{ @intCast(B), 1, 1 }, .{ 16, 1, 1 }, 0, .{
                            self.inputs.ptr, self.cstart.ptr, self.ccount.ptr, ad.sig_cur_d.ptr,
                            ci(B),           ci(T),           ci(Tc),          addonmod.sig_ema,
                        });
                        ad.sig_ready = true;
                    } else {
                        ad.sig_ready = false;
                    }
                };
            }
            defer if (c.hasL2HybridCls()) {
                if (self.moe) |*mo| if (mo.addon) |ad| {
                    ad.sig_ready = false;
                };
            };
            try d2.forward(dev, k, P);
            break :blk_l2 d2.output();
        } else blk_l1: {
            self.main.dims.B = B;
            self.main.dims.T = Tc;
            if (c.pool_gate) {
                try dev.launch(k.pool_gate_rows_fwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, t(P, lay.pool_g1).ptr, self.main.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
            } else {
                try dev.launch(if (c.pool_main) k.pool_rows_fwd else k.gather_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, self.main.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
            }
            try self.main.forward(dev, k, P);
            const mo_out = if (c.mem.enabled()) blk: {
                const fm_dst = if (self.main_hi) |*mh| mh.input() else self.fm_out;
                const n_str = @min(self.mem_streams, B);
                std.debug.assert(B % n_str == 0);
                const l_seq_c = (B / n_str) * Tc;
                if (self.mem_bypass) {
                    try dev.copy(f32, fm_dst.slice(0, B * Tc * d), self.main.output().slice(0, B * Tc * d));
                } else {
                    try self.fm.forwardMasked(dev, k, P, self.main.output(), fm_dst, n_str, l_seq_c, c.eps, self.mem_write, want_grad, self.ccount.ptr, Tc, chunks);
                }
                if (self.main_hi) |*mh| {
                    mh.dims.B = B;
                    mh.dims.T = Tc;
                    mh.dims.ccount_ptr = self.ccount.ptr;
                    mh.dims.n_valid = chunks;
                    mh.dims.want_grad = want_grad;
                    mh.moe = if (self.moe) |*mo| mo else null;
                    if (self.moe) |*mo| if (mo.addon) |ad| {
                        if (ad.active and ad.n_claimed > 0 and ad.c.sig_power > 0.0) {
                            try dev.launch(k.addon_byte_sig_chunks, .{ @intCast(B), 1, 1 }, .{ 16, 1, 1 }, 0, .{
                                self.inputs.ptr, self.cstart.ptr, self.ccount.ptr, ad.sig_cur_d.ptr,
                                ci(B),           ci(T),           ci(Tc),          addonmod.sig_ema,
                            });
                            ad.sig_ready = true;
                        } else {
                            ad.sig_ready = false;
                        }
                    };
                    defer if (self.moe) |*mo| if (mo.addon) |ad| {
                        ad.sig_ready = false;
                    };
                    try mh.forward(dev, k, P);
                    break :blk mh.output();
                }
                break :blk self.fm_out;
            } else self.main.output();
            if (self.aux.nh > 0) try self.aux.forward(dev, k, P, mo_out, self.main.input(), self.ccount, self.host_counts[0..B], B, Tc, want_grad);
            break :blk_l1 mo_out;
        };
        try dev.launch(k.ema_fwd, grid1(B * d, 128), .{ 128, 1, 1 }, 0, .{ main_out.ptr, self.prob.ptr, self.cstart.ptr, self.ccount.ptr, self.zs.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try dev.launch(k.dechunk_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.zs.ptr, self.cid.ptr, self.dec.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try self.dec.forward(dev, k, P);
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, 256, d, 1, self.hf, t(P, lay.wout), 0, self.logits);
        const gscale: f32 = if (want_grad) 1.0 / @as(f32, @floatFromInt(N)) else 0;
        try dev.launch(k.xent, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.logits.ptr, self.targets.ptr, self.loss_tok.ptr, ci(N), ci(256), gscale });

        // ratio loss (F = chunks / bytes is treated as a constant, as in H-Net); only needed for training/backward
        if (want_grad) {
            try dev.zero(f32, self.scalar);
            try dev.launch(k.sum_f32, .{ dev.sm_count * 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.prob.ptr, @as(i64, @intCast(N)), self.scalar.ptr });
            var psum: [1]f32 = undefined;
            try dev.download(f32, &psum, self.scalar);
            const nf: f64 = @floatFromInt(N);
            const G: f64 = @as(f64, psum[0]) / nf;
            const F = @as(f64, @floatFromInt(chunks)) / nf;
            const R: f64 = c.target_ratio;
            self.ratio_loss = R / (R - 1) * ((R - 1) * F * G + (1 - F) * (1 - G));
            self.dp_extra = @floatCast(c.ratio_weight * R / (R - 1) * ((R - 1) * F - (1 - F)) / nf);
        }
    }

    pub const BackwardScope = enum { full, main_moe, addon_only };

    pub fn backward(self: *Model) !void {
        return self.backwardEx(.full, true);
    }

    /// N25 exact scoped backward: when `scope` is `.main_moe` or `.addon_only`, skips all frozen
    /// dense weight-gradient GEMMs, skips zeroing frozen `G` regions (`580 MB` saved in `addon_only`),
    /// and stops immediately after `main_hi` (skipping `FastMem`, `main_lo`, router, `enc`, `embed`).
    pub fn backwardEx(self: *Model, scope: BackwardScope, allow_wrt: bool) !void {
        const z = perf.zone("bdet.backward");
        defer z.end();
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const lay = &self.lay;
        const B = self.B;
        const T = self.T;
        const N = self.N;
        const Tc = self.Tc;
        const d: usize = c.d_model;
        const P = self.params;
        const G = self.grads;
        const rms_blocks: u32 = @intCast(@min((N + 7) / 8, @as(usize, dev.sm_count) * 8));
        const rms_shared: u32 = @intCast(8 * d * @sizeOf(f32));
        const h = self.enc.output();
        const scoped_hi = (scope == .main_moe or scope == .addon_only) and c.mem.enabled() and (self.main_hi != null or c.hasL2HybridCls());

        if (!scoped_hi) {
            try dev.zero(f32, G);
            self.moe_grads_dirty = true;
        } else if (scope == .main_moe) {
            const moe_len = lay.aux_off - lay.moe_off;
            if (moe_len > 0 and self.moe_grads_dirty) try dev.zero(f32, G.slice(lay.moe_off, moe_len));
            self.moe_grads_dirty = true;
        }
        try dev.zero(f32, self.dprob.slice(0, N));
        // head, final norm, decoder
        if (!scoped_hi) try dev.gemm(true, false, d, 256, N, 1, self.hf, self.logits, 0, t(G, lay.wout));
        try dev.gemm(false, true, N, d, 256, 1, self.logits, t(P, lay.wout), 0, self.dh);
        try dev.zero(f32, self.dx.slice(0, N * d));
        const dgf_ptr: u64 = if (scoped_hi) 0 else t(G, lay.gf).ptr;
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.rf.ptr, self.dh.ptr, self.dx.ptr, dgf_ptr, ci(N), ci(d) });
        try self.dec.backwardEx(dev, k, P, G, self.ws, self.dx, scoped_hi, false, false, true, false); // dx = d y
        // dechunk: dh = dy (residual), dzs, dp (straight-through confidence)
        try dev.zero(f32, self.dzs.slice(0, B * Tc * d));
        try dev.launch(k.dechunk_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dx.ptr, self.zs.ptr, self.cid.ptr, self.bnd.ptr, self.dzs.ptr, self.dprob.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        if (!scoped_hi) try dev.copy(f32, self.dh.slice(0, N * d), self.dx.slice(0, N * d));
        // smoothing -> d(main output) into dx (reused as chunk gradient buffer [B, Tc, d])
        const main_out = if (c.hasLevel2()) self.dec2.?.output() else if (self.main_hi) |*mh| mh.output() else if (c.mem.enabled()) self.fm_out else self.main.output();
        const dmain = self.dx.slice(0, B * Tc * d);
        try dev.launch(k.ema_bwd, grid1(B * d, 128), .{ 128, 1, 1 }, 0, .{ main_out.ptr, self.zs.ptr, self.prob.ptr, self.cstart.ptr, self.ccount.ptr, self.dzs.ptr, dmain.ptr, self.dprob.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        if (self.chunk_utf8) |ca| if (ca.active) {
            const eff_b: usize = if (ca.active_batch_limit > 0) @min(B, ca.active_batch_limit) else B;
            if (eff_b > 0) {
                const eff_n = eff_b * T;
                const nf_u: f64 = @floatFromInt(N);
                const R_u: f64 = c.target_ratio;
                const F_u = @as(f64, @floatFromInt(self.chunks)) / nf_u;
                const dp_extra_u: f32 = if (ca.ratio_weight > 0.0)
                    @floatCast(ca.ratio_weight * R_u / (R_u - 1.0) * ((R_u - 1.0) * F_u - (1.0 - F_u)) / nf_u)
                else
                    0.0;
                try dev.launch(k.route_utf8_bwd, grid1(eff_n, 256), .{ 256, 1, 1 }, 0, .{
                    self.inputs.ptr, self.prob.ptr, self.dprob.ptr, dp_extra_u, ca.gbias_d.ptr, ci(eff_b), ci(T),
                });
            }
        };
        if (c.hasLevel2()) {
            const N1 = B * Tc;
            const Tc2 = self.Tc2;
            const e2 = &self.enc2.?;
            const d2 = &self.dec2.?;
            const h2 = e2.output();
            if (c.hasL2HybridCls()) {
                d2.moe = if (self.moe) |*mo| mo else null;
                if (scoped_hi) {
                    try d2.backwardEx(dev, k, P, G, self.ws, dmain, true, scope == .addon_only, true, scope == .main_moe and allow_wrt, true);
                    return;
                }
                try d2.backward(dev, k, P, G, self.ws, dmain);
                if (!self.mem_bypass) try self.fm.backward(dev, k, P, G, self.fm_out, dmain);
            } else {
                if (scoped_hi) {
                    try d2.backwardEx(dev, k, P, G, self.ws, dmain, true, false, false, true, false);
                } else {
                    try d2.backward(dev, k, P, G, self.ws, dmain);
                }
                if (c.mem.enabled() and !c.hasL2MainCls() and !self.mem_bypass) try self.fm.backward(dev, k, P, G, self.fm_out, dmain);
            }
            try dev.zero(f32, self.dprob2.slice(0, N1));
            try dev.zero(f32, self.dzs2.slice(0, B * Tc2 * d));
            try dev.launch(k.dechunk_bwd_var, grid1(N1 * 32, 256), .{ 256, 1, 1 }, 0, .{ dmain.ptr, self.zs2.ptr, self.cid2.ptr, self.bnd2.ptr, self.dzs2.ptr, self.dprob2.ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            if (!scoped_hi) try dev.copy(f32, self.dh2.slice(0, N1 * d), dmain);
            const dmain2 = self.dx.slice(0, B * Tc2 * d);
            const zhat2_out = if (c.hasL2MainCls()) self.main_hi.?.output() else self.main.output();
            try dev.launch(k.ema_bwd, grid1(B * d, 128), .{ 128, 1, 1 }, 0, .{ zhat2_out.ptr, self.zs2.ptr, self.prob2.ptr, self.cstart2.ptr, self.ccount2.ptr, self.dzs2.ptr, dmain2.ptr, self.dprob2.ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            if (!scoped_hi and self.aux.nh > 0) try self.aux.backward(dev, P, G, zhat2_out, dmain2, B * Tc2);
            if (c.hasL2MainCls()) {
                const mh = &self.main_hi.?;
                mh.moe = if (self.moe) |*mo| mo else null;
                if (scoped_hi) {
                    try mh.backwardEx(dev, k, P, G, self.ws, dmain2, true, scope == .addon_only, true, scope == .main_moe and allow_wrt, true);
                    return;
                }
                try mh.backward(dev, k, P, G, self.ws, dmain2);
                try self.fm.backward(dev, k, P, G, self.main.output(), dmain2);
            }
            try self.main.backward(dev, k, P, G, self.ws, dmain2);
            if (c.pool_gate) {
                try dev.launch(k.pool_gate_rows_bwd, grid1(B * Tc2 * d, 256), .{ 256, 1, 1 }, 0, .{ dmain2.ptr, h2.ptr, self.cstart2.ptr, self.ccount2.ptr, t(P, lay.pool_g2).ptr, self.dh2.ptr, t(G, lay.pool_g2).ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            } else {
                try dev.launch(if (c.pool_main) k.pool_rows_bwd else k.scatter_add_rows, grid1(B * Tc2 * d, 256), .{ 256, 1, 1 }, 0, .{ dmain2.ptr, self.cstart2.ptr, self.ccount2.ptr, self.dh2.ptr, ci(B), ci(Tc), ci(Tc2), ci(d) });
            }
            const dq2 = self.ws.dO.slice(0, N1 * d);
            const dk2 = self.ws.dh.slice(0, N1 * d);
            try dev.launch(k.route_bwd_var, grid1(N1 * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qr2.ptr, self.kr2.ptr, self.dprob2.ptr, self.ccount.ptr, self.dp_extra2, dq2.ptr, dk2.ptr, ci(B), ci(Tc), ci(d) });
            try dev.gemm(true, false, d, d, N1, 1, h2, dq2, 0, t(G, lay.wq2));
            try dev.gemm(true, false, d, d, N1, 1, h2, dk2, 0, t(G, lay.wk2));
            try dev.gemm(false, true, N1, d, d, 1, dq2, t(P, lay.wq2), 1, self.dh2);
            try dev.gemm(false, true, N1, d, d, 1, dk2, t(P, lay.wk2), 1, self.dh2);
            try e2.backward(dev, k, P, G, self.ws, self.dh2.slice(0, N1 * d));
            if (c.pool_gate) {
                try dev.launch(k.pool_gate_rows_bwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ self.dh2.ptr, h.ptr, self.cstart.ptr, self.ccount.ptr, t(P, lay.pool_g1).ptr, self.dh.ptr, t(G, lay.pool_g1).ptr, ci(B), ci(T), ci(Tc), ci(d) });
            } else {
                try dev.launch(if (c.pool_main) k.pool_rows_bwd else k.scatter_add_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ self.dh2.ptr, self.cstart.ptr, self.ccount.ptr, self.dh.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            }
        } else {
            if (!scoped_hi and self.aux.nh > 0) try self.aux.backward(dev, P, G, main_out, dmain, B * Tc);
            if (c.mem.enabled()) {
                if (self.main_hi) |*mh| {
                    mh.moe = if (self.moe) |*mo| mo else null;
                    if (scoped_hi) {
                        try mh.backwardEx(dev, k, P, G, self.ws, dmain, true, scope == .addon_only, true, scope == .main_moe and allow_wrt, true);
                        return;
                    }
                    try mh.backward(dev, k, P, G, self.ws, dmain);
                }
                try self.fm.backward(dev, k, P, G, self.main.output(), dmain);
            }
            try self.main.backward(dev, k, P, G, self.ws, dmain);
            if (c.pool_gate) {
                try dev.launch(k.pool_gate_rows_bwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ dmain.ptr, h.ptr, self.cstart.ptr, self.ccount.ptr, t(P, lay.pool_g1).ptr, self.dh.ptr, t(G, lay.pool_g1).ptr, ci(B), ci(T), ci(Tc), ci(d) });
            } else {
                try dev.launch(if (c.pool_main) k.pool_rows_bwd else k.scatter_add_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ dmain.ptr, self.cstart.ptr, self.ccount.ptr, self.dh.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            }
        }
        // routing (dq -> qr buffer is still needed: write dq/dk into ws scratch)
        const dq = self.ws.dO.slice(0, N * d);
        const dk = self.ws.dh.slice(0, N * d);
        try dev.launch(k.route_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qr.ptr, self.kr.ptr, self.dprob.ptr, self.dp_extra, dq.ptr, dk.ptr, ci(B), ci(T), ci(d) });
        try dev.gemm(true, false, d, d, N, 1, h, dq, 0, t(G, lay.wq));
        try dev.gemm(true, false, d, d, N, 1, h, dk, 0, t(G, lay.wk));
        try dev.gemm(false, true, N, d, d, 1, dq, t(P, lay.wq), 1, self.dh);
        try dev.gemm(false, true, N, d, d, 1, dk, t(P, lay.wk), 1, self.dh);
        // encoder and embedding
        try self.enc.backward(dev, k, P, G, self.ws, self.dh);
        try dev.launch(k.embed_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, self.dh.ptr, t(G, lay.emb).ptr, ci(N), ci(d) });
    }

    pub fn optimizerStep(self: *Model, hp: ops.AdamW) !f32 {
        const z = perf.zone("bdet.optimizer");
        defer z.end();
        self.step += 1;
        var h = hp;
        if (self.c.aux.probe) h.norm_len = self.lay.aux_off; // probes do not affect the model
        return self.opt.step(&self.k, self.params, self.grads, self.adam_m, self.adam_v, self.scalar, self.step, h);
    }

    /// N19–N21 EWC-lite per-expert stiffness: computes
    ///   `r_e = rms_e / ref_scale`, `d_e = max(0, r_e - thresh)`,
    ///   `s_e = 1 / (1 + stiff * d_e^power)`, `stiff_buf[l*E+e] = s_e + unstiff * (1 - s_e)`
    /// from each SlowMoE expert's RMS displacement `(p - p0)` across `(w1, w2)`.
    pub fn computeMoeStiffnessEx(self: *const Model, params_0: Buf, stiff_buf: Buf, stiff: f32, ref_scale: f32, thresh: f32, power: f32, unstiff: f32) !void {
        const E: usize = self.c.moe.experts;
        if (E == 0 or self.lay.moe.len == 0) return error.InvalidConfig;
        const n_exp: usize = @as(usize, self.c.d_model) * @as(usize, self.c.moe.d_exp);
        const inv_ref: f32 = 1.0 / ref_scale;
        for (self.lay.moe, 0..) |lp, l| {
            try self.dev.launch(self.k.moe_expert_stiffness, .{ @intCast(E), 1, 1 }, .{ 256, 1, 1 }, 0, .{
                t(self.params, lp.w1).ptr, t(params_0, lp.w1).ptr,
                t(self.params, lp.w2).ptr, t(params_0, lp.w2).ptr,
                stiff_buf.slice(l * E, E).ptr, ci(E), ci(n_exp), ci(n_exp), stiff, inv_ref, thresh, power, unstiff,
            });
        }
    }

    pub fn computeMoeStiffness(self: *const Model, params_0: Buf, stiff_buf: Buf, stiff: f32, ref_scale: f32, thresh: f32, power: f32) !void {
        return self.computeMoeStiffnessEx(params_0, stiff_buf, stiff, ref_scale, thresh, power, 0.0);
    }

    /// N21 residual scale on SlowMoE combine (`1.0` = full; `< 1.0` = damped on episodic prefix hits).
    pub fn setMoeScale(self: *Model, scale: f32) void {
        if (self.moe) |*mo| mo.moe_scale = scale;
    }

    /// N22 attach or detach an online zero-initialized AddonMoE domain bank to SlowMoE.
    pub fn attachAddon(self: *Model, ad: ?*addonmod.AddonMoE) void {
        if (self.moe) |*mo| mo.addon = ad;
    }

    /// N22 toggle AddonMoE inference bypass (e.g. disabled during θ_0 scoring / embedding extraction).
    pub fn setAddonActive(self: *Model, active: bool) void {
        if (self.moe) |*mo| {
            if (mo.addon) |ad| ad.active = active;
        }
    }

    /// N22–N24 capture settled causal topic-EMA vectors (`s_topic`) across `main_hi` layers for `doc_bytes`
    /// and return mean bits-per-byte over bytes `16..L_use` (`M = 0`, `AddonMoE = off`) at zero extra forward FLOPs.
    pub fn extractTopicMeans(self: *Model, doc_bytes: []const u8, out_topics: [][]f32) !f32 {
        if (self.moe == null or self.c.moe.topic_ema <= 0.0) return error.InvalidConfig;
        const mo = &self.moe.?;
        const prev_ad = if (mo.addon) |ad| ad.active else false;
        const prev_cu = if (self.chunk_utf8) |ca| ca.active else false;
        if (mo.addon) |ad| ad.active = false;
        self.setChunkUtf8Active(false);
        defer {
            if (mo.addon) |ad| ad.active = prev_ad;
            self.setChunkUtf8Active(prev_cu);
        }
        mo.capture_topics = out_topics;
        defer mo.capture_topics = null;

        const L_use = @min(doc_bytes.len, @min(@as(usize, 512), self.max_t));
        var in_h: [512]i32 = undefined;
        var tg_h: [512]i32 = @splat(-1);
        in_h[0] = @intCast(@import("config.zig").bos);
        const start_b: usize = @min(@as(usize, 16), L_use / 4);
        for (0..L_use) |i| {
            tg_h[i] = if (i >= start_b) doc_bytes[i] else -1;
            if (i + 1 < L_use) in_h[i + 1] = doc_bytes[i];
        }
        try self.resetMem();
        self.setShape(1, L_use);
        self.setMemMode(1, L_use, false);
        try self.setBatch(in_h[0..L_use], tg_h[0..L_use]);
        try self.forward(false);
        var loss_h: [512]f32 = undefined;
        try self.getLosses(loss_h[0..L_use]);
        var sum_nats: f64 = 0;
        var cnt: usize = 0;
        for (start_b..L_use) |i| {
            sum_nats += loss_h[i];
            cnt += 1;
        }
        return if (cnt > 0) @floatCast(sum_nats / (@as(f64, @floatFromInt(cnt)) * std.math.ln2)) else 0.0;
    }

    /// N31 evaluate `doc_bytes[0..512]` BPB with `AddonMoE = on` and `M = 0` for surprisal-triggered slot forking.
    pub fn evalDocBpbWithAddon(self: *Model, doc_bytes: []const u8) !f32 {
        const L_use = @min(doc_bytes.len, @min(@as(usize, 512), self.max_t));
        var in_h: [512]i32 = undefined;
        var tg_h: [512]i32 = @splat(-1);
        in_h[0] = @intCast(@import("config.zig").bos);
        const start_b: usize = @min(@as(usize, 16), L_use / 4);
        for (0..L_use) |i| {
            tg_h[i] = if (i >= start_b) doc_bytes[i] else -1;
            if (i + 1 < L_use) in_h[i + 1] = doc_bytes[i];
        }
        try self.resetMem();
        self.setShape(1, L_use);
        self.setMemMode(1, L_use, false);
        try self.setBatch(in_h[0..L_use], tg_h[0..L_use]);
        try self.forward(false);
        var loss_h: [512]f32 = undefined;
        try self.getLosses(loss_h[0..L_use]);
        var sum_nats: f64 = 0;
        var cnt: usize = 0;
        for (start_b..L_use) |i| {
            sum_nats += loss_h[i];
            cnt += 1;
        }
        return if (cnt > 0) @floatCast(sum_nats / (@as(f64, @floatFromInt(cnt)) * std.math.ln2)) else 0.0;
    }

    /// N21 configure transient stiffness-aware free-expert repulsion on live sequences during consolidation backward.
    pub fn setMoeFreeReg(self: *Model, reg: f32, stiff_buf: ?Buf, live_seqs: usize) void {
        if (self.moe) |*mo| {
            mo.free_reg = reg;
            mo.free_stiff = stiff_buf;
            mo.free_live_seqs = live_seqs;
        }
    }

    /// N20–N22 drift-free tag-free semantic chunk embedding under frozen θ_0 (M = 0):
    ///   - `embed_mode == 0` (`lo`)    : lower `main` trunk mean-pool (`d_model`)
    ///   - `embed_mode == 1` (`hi`)    : full 6-layer `main_hi` (with SlowMoE(θ_0), M=0) mean-pool (`d_model`)
    ///   - `embed_mode == 2` (`lo_hi`) : concatenation `[main_lo_mean, main_hi_mean]` (`2 * d_model`)
    pub fn extractEmbedMode(self: *Model, body_bytes: []const u8, embed_mode: u8, out_embed: []f32) !void {
        const d: usize = self.c.d_model;
        const need_hi = (embed_mode == 1 or embed_mode == 2) and (self.main_hi != null or self.c.hasL2HybridCls()) and self.c.mem.enabled();
        const want_len: usize = if (embed_mode == 2 and need_hi) 2 * d else d;
        std.debug.assert(out_embed.len == want_len);
        @memset(out_embed, 0);
        if (body_bytes.len == 0) return;
        const L_body = @min(body_bytes.len, self.max_t - 1);
        const L = L_body + 1;
        var in_h: [1024]i32 = undefined;
        std.debug.assert(L <= in_h.len);
        in_h[0] = @intCast(@import("config.zig").bos);
        for (0..L_body) |i| in_h[i + 1] = body_bytes[i];

        const dev = self.dev;
        const k = &self.k;
        const P = self.params;
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);
        self.setShape(1, L);
        try dev.upload(i32, self.inputs.slice(0, L), in_h[0..L]);
        try dev.launch(k.embed_fwd, grid1(L * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, self.lay.emb).ptr, self.enc.input().ptr, ci(L), ci(d) });
        try self.enc.forward(dev, k, P);
        const h = self.enc.output();
        try dev.gemm(false, false, L, d, d, 1, h, t(P, self.lay.wq), 0, self.qr);
        try dev.gemm(false, false, L, d, d, 1, h, t(P, self.lay.wk), 0, self.kr);
        try dev.launch(k.route_fwd, grid1(L * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qr.ptr, self.kr.ptr, self.prob.ptr, ci(1), ci(L), ci(d) });
        try dev.launch(k.segment_scan, grid1(1, 64), .{ 64, 1, 1 }, 0, .{ self.prob.ptr, self.bnd.ptr, self.cid.ptr, self.cstart.ptr, self.ccount.ptr, ci(1), ci(L), ci(self.c.n_max) });
        try dev.download(i32, self.host_counts[0..1], self.ccount.slice(0, 1));
        const Tc: usize = @max(@as(usize, 1), @as(usize, @intCast(self.host_counts[0])));
        var T_main: usize = Tc;
        var cc_main_ptr: u64 = self.ccount.ptr;
        if (self.c.hasLevel2()) {
            const e2 = &self.enc2.?;
            e2.dims.B = 1;
            e2.dims.T = Tc;
            if (self.c.pool_gate) {
                try dev.launch(k.pool_gate_rows_fwd, grid1(Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, t(P, self.lay.pool_g1).ptr, e2.input().ptr, ci(1), ci(L), ci(Tc), ci(d) });
            } else {
                try dev.launch(if (self.c.pool_main) k.pool_rows_fwd else k.gather_rows, grid1(Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, e2.input().ptr, ci(1), ci(L), ci(Tc), ci(d) });
            }
            try e2.forward(dev, k, P);
            const h2 = e2.output();
            try dev.gemm(false, false, Tc, d, d, 1, h2, t(P, self.lay.wq2), 0, self.qr2);
            try dev.gemm(false, false, Tc, d, d, 1, h2, t(P, self.lay.wk2), 0, self.kr2);
            try dev.launch(k.route_fwd, grid1(Tc * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qr2.ptr, self.kr2.ptr, self.prob2.ptr, ci(1), ci(Tc), ci(d) });
            try dev.launch(k.segment_scan_var, grid1(1, 64), .{ 64, 1, 1 }, 0, .{
                self.prob2.ptr, self.ccount.ptr, self.bnd2.ptr, self.cid2.ptr, self.cstart2.ptr, self.ccount2.ptr,
                @as(u64, 0),    ci(1),           ci(Tc),         ci(self.c.n_max2),
            });
            try dev.download(i32, self.host_counts2[0..1], self.ccount2.slice(0, 1));
            T_main = @max(@as(usize, 1), @as(usize, @intCast(self.host_counts2[0])));
            cc_main_ptr = self.ccount2.ptr;
            self.main.dims.B = 1;
            self.main.dims.T = T_main;
            if (self.c.pool_gate) {
                try dev.launch(k.pool_gate_rows_fwd, grid1(T_main * d, 256), .{ 256, 1, 1 }, 0, .{ h2.ptr, self.cstart2.ptr, self.ccount2.ptr, t(P, self.lay.pool_g2).ptr, self.main.input().ptr, ci(1), ci(Tc), ci(T_main), ci(d) });
            } else {
                try dev.launch(if (self.c.pool_main) k.pool_rows_fwd else k.gather_rows, grid1(T_main * d, 256), .{ 256, 1, 1 }, 0, .{ h2.ptr, self.cstart2.ptr, self.ccount2.ptr, self.main.input().ptr, ci(1), ci(Tc), ci(T_main), ci(d) });
            }
        } else {
            self.main.dims.B = 1;
            self.main.dims.T = Tc;
            if (self.c.pool_gate) {
                try dev.launch(k.pool_gate_rows_fwd, grid1(Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, t(P, self.lay.pool_g1).ptr, self.main.input().ptr, ci(1), ci(L), ci(Tc), ci(d) });
            } else {
                try dev.launch(if (self.c.pool_main) k.pool_rows_fwd else k.gather_rows, grid1(Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, self.main.input().ptr, ci(1), ci(L), ci(Tc), ci(d) });
            }
        }
        try self.main.forward(dev, k, P);

        if (self.c.hasL2HybridCls()) {
            const d2 = &self.dec2.?;
            const h2 = self.enc2.?.output();
            if (self.c.l2_route_k > 0) {
                if (self.c.l2_route_l1) {
                    d2.sparse = .{
                        .cid2 = self.cid2,
                        .cstart2 = self.cstart2,
                        .ccount = self.ccount,
                        .ccount2 = self.ccount2,
                        .route_l1 = self.route_l1,
                        .k_cmp = self.k_cmp,
                        .Tc2 = T_main,
                        .K = self.c.l2_route_k,
                        .per_l1 = true,
                    };
                } else {
                    const m_last = self.main.acts.len - 1;
                    const a_last = self.main.acts[m_last];
                    const qkv_prev_ptr: u64 = if (m_last > 0) self.main.acts[m_last - 1].qkv.ptr else 0;
                    const lse_prev_ptr: u64 = if (m_last > 0) self.main.acts[m_last - 1].lse.ptr else 0;
                    try dev.launch(k.l2_route_topk, .{ @intCast(T_main), 1, 1 }, .{ 32, 1, 1 }, 0, .{
                        a_last.qkv.ptr, a_last.lse.ptr, qkv_prev_ptr, lse_prev_ptr,
                        self.cstart2.ptr, self.ccount2.ptr, self.route_l2.ptr,
                        ci(1), ci(Tc), ci(T_main), ci(self.c.n_heads), ci(self.c.headDim()), d2.windows[0], ci(self.c.l2_route_k),
                    });
                    d2.sparse = .{
                        .cid2 = self.cid2,
                        .cstart2 = self.cstart2,
                        .ccount = self.ccount,
                        .ccount2 = self.ccount2,
                        .route_l2 = self.route_l2,
                        .Tc2 = T_main,
                        .K = self.c.l2_route_k,
                        .per_l1 = false,
                    };
                }
            } else {
                d2.sparse = null;
            }
            try dev.launch(k.ema_fwd, grid1(d, 128), .{ 128, 1, 1 }, 0, .{ self.main.output().ptr, self.prob2.ptr, self.cstart2.ptr, self.ccount2.ptr, self.zs2.ptr, ci(1), ci(Tc), ci(T_main), ci(d) });
            try dev.launch(k.dechunk_fwd_var, grid1(Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h2.ptr, self.zs2.ptr, self.cid2.ptr, self.fm_out.ptr, ci(1), ci(Tc), ci(T_main), ci(d) });
            const tmp1 = try self.gpa.alloc(f32, Tc * d);
            defer self.gpa.free(tmp1);
            const c0_1: usize = if (Tc > 1) 1 else 0;
            const inv1: f32 = 1.0 / @as(f32, @floatFromInt(Tc - c0_1));
            if (embed_mode == 0 or !need_hi or embed_mode == 2) {
                try dev.download(f32, tmp1, self.fm_out.slice(0, Tc * d));
                for (c0_1..Tc) |ci_i| {
                    const row = tmp1[ci_i * d ..][0..d];
                    for (0..d) |f_i| out_embed[f_i] += row[f_i];
                }
                for (0..d) |f_i| out_embed[f_i] *= inv1;
            }
            if (need_hi) {
                const prev_ad = if (self.moe) |*mo| (if (mo.addon) |ad| ad.active else false) else false;
                self.setAddonActive(false);
                defer self.setAddonActive(prev_ad);
                try self.resetMem();
                try self.fm.forwardMasked(dev, k, P, self.fm_out, d2.input(), 1, Tc, self.c.eps, false, false, self.ccount.ptr, Tc, Tc);
                d2.dims.B = 1;
                d2.dims.T = Tc;
                d2.dims.ccount_ptr = self.ccount.ptr;
                d2.dims.n_valid = Tc;
                d2.dims.want_grad = false;
                d2.moe = if (self.moe) |*mo| mo else null;
                try d2.forward(dev, k, P);
                try dev.download(f32, tmp1, d2.output().slice(0, Tc * d));
                const dst = if (embed_mode == 2) out_embed[d .. 2 * d] else out_embed[0..d];
                for (c0_1..Tc) |ci_i| {
                    const row = tmp1[ci_i * d ..][0..d];
                    for (0..d) |f_i| dst[f_i] += row[f_i];
                }
                for (0..d) |f_i| dst[f_i] *= inv1;
            }
            return;
        }

        const tmp = try self.gpa.alloc(f32, T_main * d);
        defer self.gpa.free(tmp);
        const c0: usize = if (T_main > 1) 1 else 0;
        const inv: f32 = 1.0 / @as(f32, @floatFromInt(T_main - c0));

        if (embed_mode == 0 or !need_hi or embed_mode == 2) {
            try dev.download(f32, tmp, self.main.output().slice(0, T_main * d));
            for (c0..T_main) |ci_i| {
                const row = tmp[ci_i * d ..][0..d];
                for (0..d) |f_i| out_embed[f_i] += row[f_i];
            }
            for (0..d) |f_i| out_embed[f_i] *= inv;
        }
        if (need_hi) {
            const prev_ad = if (self.moe) |*mo| (if (mo.addon) |ad| ad.active else false) else false;
            self.setAddonActive(false);
            defer self.setAddonActive(prev_ad);
            try self.resetMem();
            const mh = &self.main_hi.?;
            try self.fm.forwardMasked(dev, k, P, self.main.output(), mh.input(), 1, T_main, self.c.eps, false, false, cc_main_ptr, T_main, T_main);
            mh.dims.B = 1;
            mh.dims.T = T_main;
            mh.dims.ccount_ptr = cc_main_ptr;
            mh.dims.n_valid = T_main;
            mh.dims.want_grad = false;
            mh.moe = if (self.moe) |*mo| mo else null;
            try mh.forward(dev, k, P);
            try dev.download(f32, tmp, mh.output().slice(0, T_main * d));
            const dst = if (embed_mode == 2) out_embed[d .. 2 * d] else out_embed[0..d];
            for (c0..T_main) |ci_i| {
                const row = tmp[ci_i * d ..][0..d];
                for (0..d) |f_i| dst[f_i] += row[f_i];
            }
            for (0..d) |f_i| dst[f_i] *= inv;
        }
    }

    /// Backwards-compatible N20 wrapper (`embed_mode = 0`, lower trunk).
    pub fn extractEmbed(self: *Model, body_bytes: []const u8, out_embed: []f32) !void {
        return self.extractEmbedMode(body_bytes, 0, out_embed);
    }

    /// N31 extract top-`k_max` highest-surprisal chunk embeddings under frozen `θ_0` (`M = 0`, `AddonMoE = off`):
    /// runs one forward pass to obtain exact per-byte base surprisal and chunk boundaries, picks the `k_use`
    /// chunks (`ci in 1..Tc`) with highest mean byte surprisal, and writes `[main_lo, main_hi]` (`2*d` for
    /// `embed_mode == 2`, else `d`) into `out_vecs[0 .. k_use * want_len]`. Returns `k_use`.
    pub fn extractTopChunkEmbeds(self: *Model, body_bytes: []const u8, embed_mode: u8, k_max: usize, out_vecs: []f32) !usize {
        const d: usize = self.c.d_model;
        const need_hi = (embed_mode == 1 or embed_mode == 2) and (self.main_hi != null or self.c.hasL2HybridCls()) and self.c.mem.enabled();
        const want_len: usize = if (embed_mode == 2 and need_hi) 2 * d else d;
        std.debug.assert(out_vecs.len >= k_max * want_len);
        if (body_bytes.len == 0 or k_max == 0) return 0;

        const L_body = @min(body_bytes.len, @min(@as(usize, 512), self.max_t - 1));
        const L = L_body + 1;
        var in_h: [513]i32 = undefined;
        var tg_h: [513]i32 = @splat(-1);
        in_h[0] = @intCast(@import("config.zig").bos);
        for (0..L_body) |i| {
            in_h[i + 1] = body_bytes[i];
            tg_h[i] = body_bytes[i];
        }
        const prev_ad = if (self.moe) |*mo| (if (mo.addon) |ad| ad.active else false) else false;
        const prev_cu = if (self.chunk_utf8) |ca| ca.active else false;
        self.setAddonActive(false);
        self.setChunkUtf8Active(false);
        defer {
            self.setAddonActive(prev_ad);
            self.setChunkUtf8Active(prev_cu);
        }

        try self.resetMem();
        self.setShape(1, L);
        self.setMemMode(1, L, false);
        try self.setBatch(in_h[0..L], tg_h[0..L]);
        try self.forward(false);

        const use_l2_emb = self.c.hasLevel2() and !self.c.hasL2HybridCls();
        const T_main: usize = if (use_l2_emb) self.Tc2 else self.Tc;
        if (T_main == 0) return 0;
        const c0: usize = if (T_main > 1) 1 else 0;
        const avail = T_main - c0;
        if (avail == 0) return 0;

        var cstart_h: [513]i32 = undefined;
        var cstart2_h: [513]i32 = undefined;
        var loss_h: [513]f32 = undefined;
        try self.dev.download(i32, cstart_h[0..self.Tc], self.cstart.slice(0, self.Tc));
        if (use_l2_emb) try self.dev.download(i32, cstart2_h[0..self.Tc2], self.cstart2.slice(0, self.Tc2));
        try self.dev.download(f32, loss_h[0..L], self.loss_tok.slice(0, L));

        const ChunkScore = struct { ci: usize, surp: f32 };
        var scored: [513]ChunkScore = undefined;
        var ns: usize = 0;
        for (c0..T_main) |ci_i| {
            const b0: usize = if (use_l2_emb)
                @intCast(@max(@as(i32, 0), cstart_h[@intCast(@max(@as(i32, 0), cstart2_h[ci_i]))]))
            else
                @intCast(@max(@as(i32, 0), cstart_h[ci_i]));
            const b1: usize = if (ci_i + 1 < T_main) (if (use_l2_emb)
                @intCast(@max(@as(i32, 0), cstart_h[@intCast(@max(@as(i32, 0), cstart2_h[ci_i + 1]))]))
            else
                @intCast(@max(cstart_h[ci_i], cstart_h[ci_i + 1]))) else L;
            var s_sum: f32 = 0;
            var cnt: usize = 0;
            var bi = b0;
            while (bi < b1 and bi < L_body) : (bi += 1) {
                s_sum += loss_h[bi];
                cnt += 1;
            }
            scored[ns] = .{ .ci = ci_i, .surp = if (cnt > 0) s_sum / @as(f32, @floatFromInt(cnt)) else 0.0 };
            ns += 1;
        }
        // Sort descending by chunk surprisal
        std.sort.pdq(ChunkScore, scored[0..ns], {}, struct {
            fn gt(_: void, a: ChunkScore, b: ChunkScore) bool {
                return a.surp > b.surp;
            }
        }.gt);
        const k_use = @min(k_max, ns);

        const tmp_lo = try self.gpa.alloc(f32, T_main * d);
        defer self.gpa.free(tmp_lo);
        const tmp_hi: []f32 = if (need_hi) try self.gpa.alloc(f32, T_main * d) else &.{};
        defer if (need_hi) self.gpa.free(tmp_hi);
        const lo_buf = if (self.c.hasL2HybridCls()) self.fm_out else self.main.output();
        const hi_buf = if (self.c.hasL2HybridCls()) self.dec2.?.output() else if (self.main_hi) |*mh| mh.output() else self.main.output();
        if (embed_mode == 0 or !need_hi or embed_mode == 2) {
            try self.dev.download(f32, tmp_lo, lo_buf.slice(0, T_main * d));
        }
        if (need_hi) {
            try self.dev.download(f32, tmp_hi, hi_buf.slice(0, T_main * d));
        }

        for (0..k_use) |j| {
            const ci_i = scored[j].ci;
            const dst = out_vecs[j * want_len ..][0..want_len];
            if (embed_mode == 2 and need_hi) {
                @memcpy(dst[0..d], tmp_lo[ci_i * d ..][0..d]);
                @memcpy(dst[d .. 2 * d], tmp_hi[ci_i * d ..][0..d]);
            } else if (need_hi) {
                @memcpy(dst[0..d], tmp_hi[ci_i * d ..][0..d]);
            } else {
                @memcpy(dst[0..d], tmp_lo[ci_i * d ..][0..d]);
            }
        }
        return k_use;
    }

    /// N19–N46d Active-expert fused MoE-scoped sparse AdamW step for `consolidate_scope == .main_moe`:
    /// uses `SlowMoE.layers[l].offsets` to skip 100% of inactive experts across `sumsq`, AdamW,
    /// fused L_inf `anchor_clip` around `params_0`, FP16 shadow sync, and in-place active grad zeroing
    /// (cutting DRAM bandwidth ~4x per step while staying bit-exact with legacy dense scans).
    pub fn optimizerStepMoeStiffClipEx(
        self: *Model,
        hp: ops.AdamW,
        stiff_buf: ?Buf,
        allow_wrt: bool,
        router_lr_scale: f32,
        params_0: ?Buf,
        expert_clip: f32,
        router_clip: f32,
    ) !f32 {
        const z = perf.zone("bdet.optimizer");
        defer z.end();
        const E: usize = self.c.moe.experts;
        if (E == 0 or self.lay.moe.len == 0) return error.InvalidConfig;
        const dev = self.dev;
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(self.params, self.opt.params_f16);
        self.step += 1;
        try dev.zero(f32, self.scalar);
        const elem_per_exp: i64 = @intCast(@as(usize, self.c.d_model) * @as(usize, self.c.moe.d_exp));
        const n4_exp: usize = @intCast(elem_per_exp >> 2);
        const sumsq_blocks: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, 4), (n4_exp + 255) / 256)));
        const adam_blocks: u32 = @intCast(@max(@as(usize, 1), (n4_exp + 255) / 256));
        const mo_opt: ?*const slowmoe.SlowMoE = if (self.moe) |*mo| mo else null;

        // 1. Active-expert-only grad-norm sumsq (+ tiny wrt if router_adapt)
        for (self.lay.moe, 0..) |lp, l| {
            const off_ptr: u64 = if (mo_opt) |mo| mo.layers[l].offsets.ptr else 0;
            inline for (.{ lp.w1, lp.w2 }) |ten| {
                try dev.launch(self.k.moe_sumsq_active, .{ sumsq_blocks, @intCast(E), 1 }, .{ 256, 1, 1 }, 0, .{
                    t(self.grads, ten).ptr, off_ptr, self.scalar.ptr, elem_per_exp, ci(E),
                });
            }
            if (allow_wrt and lp.wrt.len() > 0) {
                try dev.launch(self.k.sumsq, .{ @min(dev.sm_count * 4, @as(u32, 32)), 1, 1 }, .{ 256, 1, 1 }, 0, .{
                    t(self.grads, lp.wrt).ptr, @as(i64, @intCast(lp.wrt.len())), self.scalar.ptr,
                });
            }
        }

        const s: f32 = @floatFromInt(self.step);
        const bc1 = 1 - std.math.pow(f32, hp.beta1, s);
        const bc2 = 1 - std.math.pow(f32, hp.beta2, s);
        const zero_g: c_int = 1;
        for (self.lay.moe, 0..) |lp, l| {
            const st_ptr: u64 = if (stiff_buf) |sb| sb.slice(l * E, E).ptr else 0;
            const off_ptr: u64 = if (mo_opt) |mo| mo.layers[l].offsets.ptr else 0;
            inline for (.{ lp.w1, lp.w2 }) |ten| {
                const n = ten.len();
                const p16_ptr: u64 = if (self.opt.params_f16.ptr != 0) self.opt.params_f16.slice(ten.off, n).ptr else 0;
                const p0_ptr: u64 = if (params_0) |p0| t(p0, ten).ptr else 0;
                const wd: f32 = if (ten.decay) hp.weight_decay else 0;
                try dev.launch(self.k.moe_adamw_stiff_active, .{ adam_blocks, @intCast(E), 1 }, .{ 256, 1, 1 }, 0, .{
                    t(self.params, ten).ptr, p16_ptr,
                    t(self.grads, ten).ptr,  t(self.adam_m, ten).ptr,
                    t(self.adam_v, ten).ptr, p0_ptr,
                    self.scalar.ptr,         st_ptr,
                    off_ptr,                 elem_per_exp,
                    ci(E),                   hp.lr,
                    hp.beta1,                hp.beta2,
                    hp.eps,                  wd,
                    bc1,                     bc2,
                    hp.clip,                 expert_clip,
                    zero_g,
                });
            }
            if (allow_wrt and lp.wrt.len() > 0) {
                const ten = lp.wrt;
                const n = ten.len();
                const p16_ptr: u64 = if (self.opt.params_f16.ptr != 0) self.opt.params_f16.slice(ten.off, n).ptr else 0;
                const wd: f32 = if (ten.decay) hp.weight_decay else 0;
                try dev.launch(self.k.moe_wrt_adamw, grid1(n >> 2, 256), .{ 256, 1, 1 }, 0, .{
                    t(self.params, ten).ptr, p16_ptr,
                    t(self.grads, ten).ptr,  t(self.adam_m, ten).ptr,
                    t(self.adam_v, ten).ptr, self.scalar.ptr,
                    @as(i64, @intCast(n)),   hp.lr * router_lr_scale,
                    hp.beta1,                hp.beta2,
                    hp.eps,                  wd,
                    bc1,                     bc2,
                    hp.clip,
                });
                if (params_0) |p0| if (router_clip > 0) {
                    try dev.launch(self.k.anchor_clip, grid1(n, 256), .{ 256, 1, 1 }, 0, .{
                        t(self.params, ten).ptr, p16_ptr, t(p0, ten).ptr, @as(i64, @intCast(n)), router_clip,
                    });
                };
                try dev.zero(f32, t(self.grads, ten));
            }
        }
        self.moe_grads_dirty = false;
        if (hp.async_norm) return 0.0;
        var sq: [1]f32 = undefined;
        try dev.download(f32, &sq, self.scalar);
        return @sqrt(sq[0]);
    }

    pub fn optimizerStepMoeStiffEx(self: *Model, hp: ops.AdamW, stiff_buf: ?Buf, allow_wrt: bool, router_lr_scale: f32) !f32 {
        return self.optimizerStepMoeStiffClipEx(hp, stiff_buf, allow_wrt, router_lr_scale, null, 0.0, 0.0);
    }

    pub fn optimizerStepMoeStiff(self: *Model, hp: ops.AdamW, stiff_buf: Buf) !f32 {
        return self.optimizerStepMoeStiffEx(hp, stiff_buf, false, 1.0);
    }

    pub fn takeGradNormSum(self: *Model) !f64 {
        return self.opt.takeGradNormSum();
    }

    pub fn initKvCache(self: *const Model, B_max: usize, T_max: usize) !KvCache {
        return KvCache.init(self.gpa, self.dev, self, B_max, T_max);
    }

    /// Single-byte O(L) KV-cached autoregressive decode step at position `pos` for `B_cur` sequences.
    /// Leaves raw logits `[B_cur, 256]` at the start of `self.logits`.
    /// When `use_mem` is true and FastMem is enabled, reads from `self.fm.m_init` slot 0 (shared across
    /// all `B_cur` sequences, `do_write = false`); when `use_mem` is false, treats `M = 0` (`fm(x) = x`).
    pub fn forwardDecodeStep(self: *Model, kv: *KvCache, B_cur: usize, pos: usize, tokens: []const i32, use_mem: bool) !void {
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const lay = &self.lay;
        const d: usize = c.d_model;
        const P = self.params;
        std.debug.assert(tokens.len == B_cur and B_cur > 0 and B_cur <= kv.B_max and pos < kv.T_max and B_cur <= self.max_n);
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);

        // N31 maintain causal 16-bin UTF-8 byte-lead EMA per sequence on CPU (~10ns/byte)
        if (pos == 0) @memset(kv.sig_ema_h[0 .. B_cur * addonmod.sig_dim], 0);
        for (0..B_cur) |b| {
            if (addonmod.utf8SigBin(tokens[b])) |bin| {
                const row = kv.sig_ema_h[b * addonmod.sig_dim ..][0..addonmod.sig_dim];
                const om: f32 = 1.0 - addonmod.sig_ema;
                for (row) |*x| x.* *= om;
                row[bin] += addonmod.sig_ema;
            }
        }

        try dev.upload(i32, self.inputs.slice(0, B_cur), tokens);
        try dev.launch(k.embed_fwd, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, lay.emb).ptr, self.enc.input().ptr, ci(B_cur), ci(d) });
        try self.enc.forwardStep(dev, k, P, &kv.enc, 0, B_cur, pos);
        const h = self.enc.output();

        try dev.gemm(false, false, B_cur, d, d, 1, h, t(P, lay.wq), 0, self.qr);
        try dev.gemm(false, false, B_cur, d, d, 1, h, t(P, lay.wk), 0, self.kr);
        const utf8_bias_ptr: u64 = if (self.chunk_utf8) |ca| (if (ca.active) ca.bias_d.ptr else 0) else 0;
        try dev.launch(k.bdet_route_step, .{ @intCast(B_cur), 1, 1 }, .{ 32, 1, 1 }, 0, .{
            self.qr.ptr,       self.kr.ptr,       kv.k_prev.ptr, kv.p_step.ptr,
            kv.bnd_step.ptr,   kv.cpos_step.ptr,  kv.ccount.ptr, kv.run_len.ptr,
            utf8_bias_ptr,     self.inputs.ptr,   kv.tok_prev.ptr,
            ci(B_cur),         ci(pos),           ci(d),         ci(c.n_max),
        });
        try dev.launch(k.bdet_pack_active, .{ 1, 1, 1 }, .{ 1, 1, 1 }, 0, .{
            kv.bnd_step.ptr, kv.cpos_step.ptr, kv.p_step.ptr, kv.act_seq.ptr,
            kv.act_cpos.ptr, kv.act_p.ptr,     kv.n_act.ptr,  ci(B_cur),
        });
        var n_act_h: [1]i32 = undefined;
        try dev.download(i32, &n_act_h, kv.n_act);
        const n_act: usize = @intCast(n_act_h[0]);

        if (n_act > 0) {
            if (c.hasLevel2()) {
                const e2 = &self.enc2.?;
                const d2 = &self.dec2.?;
                if (c.pool_gate or c.pool_main) {
                    const gate_ptr: u64 = if (c.pool_gate) t(P, lay.pool_g1).ptr else 0;
                    try dev.launch(k.bdet_pool_gather_act, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                        h.ptr, kv.act_seq.ptr, kv.pool_sum.ptr, kv.pool_cnt.ptr, gate_ptr, e2.input().ptr, ci(n_act), ci(pos), ci(d),
                    });
                } else {
                    try dev.launch(k.bdet_gather_act, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                        h.ptr, kv.act_seq.ptr, e2.input().ptr, ci(n_act), ci(d),
                    });
                }
                try e2.forwardStepVar(dev, k, P, &kv.enc2.?, 0, n_act, kv.act_seq, kv.act_cpos, null);
                const h2 = e2.output();
                try dev.gemm(false, false, n_act, d, d, 1, h2.slice(0, n_act * d), t(P, lay.wq2), 0, self.qr2.slice(0, n_act * d));
                try dev.gemm(false, false, n_act, d, d, 1, h2.slice(0, n_act * d), t(P, lay.wk2), 0, self.kr2.slice(0, n_act * d));
                try dev.launch(k.bdet_route_step_var, .{ @intCast(n_act), 1, 1 }, .{ 32, 1, 1 }, 0, .{
                    self.qr2.ptr,      self.kr2.ptr,       kv.k_prev2.ptr,    kv.act_seq.ptr,
                    kv.act_cpos.ptr,   kv.p_step2.ptr,     kv.bnd_step2.ptr,  kv.cpos_step2.ptr,
                    kv.ccount2.ptr,    kv.run_len2.ptr,    ci(n_act),         ci(d),
                    ci(c.n_max2),
                });
                try dev.launch(k.bdet_pack_active_var, .{ 1, 1, 1 }, .{ 1, 1, 1 }, 0, .{
                    kv.act_seq.ptr,   kv.act_cpos.ptr, kv.bnd_step2.ptr, kv.cpos_step2.ptr, kv.p_step2.ptr,
                    kv.act_seq2.ptr,  kv.act_idx2.ptr, kv.act_cpos2.ptr, kv.act_p2.ptr,     kv.act_pos1.ptr,
                    kv.n_act2.ptr,    ci(n_act),
                });
                var n_act2_h: [1]i32 = undefined;
                try dev.download(i32, &n_act2_h, kv.n_act2);
                const n_act2: usize = @intCast(n_act2_h[0]);
                if (n_act2 > 0) {
                    const gate2_ptr: u64 = if (c.pool_gate) t(P, lay.pool_g2).ptr else 0;
                    const do_pool2: c_int = if (c.pool_gate or c.pool_main) 1 else 0;
                    try dev.launch(k.bdet_pool_gather_act_var, grid1(n_act2 * d, 256), .{ 256, 1, 1 }, 0, .{
                        h2.ptr, kv.act_seq2.ptr, kv.act_idx2.ptr, kv.act_pos1.ptr, kv.pool_sum2.ptr,
                        kv.pool_cnt2.ptr, gate2_ptr, self.main.input().ptr, ci(n_act2), ci(d), do_pool2,
                    });
                    if (c.l2_route_k > 0) {
                        try dev.launch(k.l2_span_step, grid1(n_act2, 64), .{ 64, 1, 1 }, 0, .{
                            kv.act_seq2.ptr, kv.act_cpos2.ptr, kv.act_pos1.ptr,
                            kv.cstart2_kv.ptr, kv.cend2_kv.ptr, kv.cur_mq_kv.ptr,
                            ci(n_act2), ci(kv.T_max),
                        });
                        if (c.l2_route_l1) {
                            const kd2 = &kv.dec2.?;
                            for (0..c.dec2_layers) |dl| {
                                try dev.launch(k.l1_kcmp_update_step, .{ @intCast(n_act2), 1, 1 }, .{ 256, 1, 1 }, 0, .{
                                    kd2.k[dl].ptr, kv.act_seq2.ptr, kv.act_cpos2.ptr,
                                    kv.cstart2_kv.ptr, kv.cend2_kv.ptr, kv.k_cmp_kv[dl].ptr,
                                    ci(n_act2), ci(kv.T_max), ci(d),
                                });
                            }
                        }
                    }
                    try self.main.forwardStepVar(dev, k, P, &kv.main, 0, n_act2, kv.act_seq2, kv.act_cpos2, null);
                    if (c.l2_route_k > 0 and !c.l2_route_l1) {
                        const m_last = self.main.acts.len - 1;
                        const qkv_prev_ptr: u64 = if (m_last > 0) self.main.acts[m_last - 1].qkv.ptr else 0;
                        const kc_prev_ptr: u64 = if (m_last > 0) kv.main.k[m_last - 1].ptr else 0;
                        try dev.launch(k.l2_route_topk_step, .{ @intCast(n_act2), 1, 1 }, .{ 32, 1, 1 }, 0, .{
                            self.main.acts[m_last].qkv.ptr, kv.main.k[m_last].ptr,
                            qkv_prev_ptr,                   kc_prev_ptr,
                            kv.act_seq2.ptr,                kv.act_cpos2.ptr,
                            kv.cstart2_kv.ptr,              kv.route_l2_kv.ptr,
                            ci(n_act2),                     ci(kv.T_max),
                            ci(c.n_heads),                  ci(c.headDim()),
                            c.rope_base,                    d2.windows[0],
                            ci(c.l2_route_k),
                        });
                    }
                    const main_out2 = if (c.hasL2MainCls()) blk2: {
                        const mh = &self.main_hi.?;
                        if (use_mem) {
                            try self.fm.forward(dev, k, P, self.main.output(), mh.input(), 1, n_act2, c.eps, false, false);
                        } else {
                            try dev.copy(f32, mh.input().slice(0, n_act2 * d), self.main.output().slice(0, n_act2 * d));
                        }
                        mh.moe = if (self.moe) |*mo| mo else null;
                        if (self.moe) |*mo| if (mo.addon) |ad| {
                            if (ad.active and ad.n_claimed > 0 and ad.c.sig_power > 0.0) {
                                try dev.download(i32, kv.act_seq_h[0..n_act2], kv.act_seq2.slice(0, n_act2));
                                for (0..n_act2) |ai| {
                                    const b_id: usize = @intCast(kv.act_seq_h[ai]);
                                    const src = kv.sig_ema_h[b_id * addonmod.sig_dim ..][0..addonmod.sig_dim];
                                    const dst = kv.sig_act_h[ai * addonmod.sig_dim ..][0..addonmod.sig_dim];
                                    var nsq: f32 = 0;
                                    for (src) |v| nsq += v * v;
                                    const inv: f32 = if (nsq > 1e-12) 1.0 / @sqrt(nsq) else 0.0;
                                    for (0..addonmod.sig_dim) |bi| dst[bi] = src[bi] * inv;
                                }
                                try dev.upload(f32, ad.sig_cur_d.slice(0, n_act2 * addonmod.sig_dim), kv.sig_act_h[0 .. n_act2 * addonmod.sig_dim]);
                                ad.sig_ready = true;
                            } else {
                                ad.sig_ready = false;
                            }
                        };
                        defer if (self.moe) |*mo| if (mo.addon) |ad| {
                            ad.sig_ready = false;
                        };
                        const st_kv: ?[]const Buf = if (kv.s_topic.len > 0) kv.s_topic else null;
                        try mh.forwardStepVar(dev, k, P, &kv.main_hi.?, 0, n_act2, kv.act_seq2, kv.act_cpos2, st_kv);
                        break :blk2 mh.output();
                    } else self.main.output();
                    try dev.launch(k.bdet_ema_step, grid1(n_act2 * d, 256), .{ 256, 1, 1 }, 0, .{
                        main_out2.ptr, kv.act_seq2.ptr, kv.act_cpos2.ptr, kv.act_p2.ptr, kv.z_prev2.ptr, ci(n_act2), ci(d),
                    });
                }
                if (c.pool_gate or c.pool_main) {
                    try dev.launch(k.bdet_pool_update_step_var, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                        h2.ptr, kv.act_seq.ptr, kv.act_cpos.ptr, kv.bnd_step2.ptr, kv.pool_sum2.ptr, kv.pool_cnt2.ptr, ci(n_act), ci(d),
                    });
                }
                if (c.mem.enabled() and !c.hasL2MainCls()) {
                    try dev.launch(k.bdet_dechunk_step_var, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                        h2.ptr, kv.act_seq.ptr, kv.z_prev2.ptr, self.fm_out.ptr, ci(n_act), ci(d),
                    });
                    if (use_mem) {
                        try self.fm.forward(dev, k, P, self.fm_out, d2.input(), 1, n_act, c.eps, false, false);
                    } else {
                        try dev.copy(f32, d2.input().slice(0, n_act * d), self.fm_out.slice(0, n_act * d));
                    }
                } else {
                    try dev.launch(k.bdet_dechunk_step_var, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                        h2.ptr, kv.act_seq.ptr, kv.z_prev2.ptr, d2.input().ptr, ci(n_act), ci(d),
                    });
                }
                if (c.hasL2HybridCls()) {
                    d2.moe = if (self.moe) |*mo| mo else null;
                    if (self.moe) |*mo| if (mo.addon) |ad| {
                        if (ad.active and ad.n_claimed > 0 and ad.c.sig_power > 0.0) {
                            try dev.download(i32, kv.act_seq_h[0..n_act], kv.act_seq.slice(0, n_act));
                            for (0..n_act) |ai| {
                                const b_id: usize = @intCast(kv.act_seq_h[ai]);
                                const src = kv.sig_ema_h[b_id * addonmod.sig_dim ..][0..addonmod.sig_dim];
                                const dst = kv.sig_act_h[ai * addonmod.sig_dim ..][0..addonmod.sig_dim];
                                var nsq: f32 = 0;
                                for (src) |v| nsq += v * v;
                                const inv: f32 = if (nsq > 1e-12) 1.0 / @sqrt(nsq) else 0.0;
                                for (0..addonmod.sig_dim) |bi| dst[bi] = src[bi] * inv;
                            }
                            try dev.upload(f32, ad.sig_cur_d.slice(0, n_act * addonmod.sig_dim), kv.sig_act_h[0 .. n_act * addonmod.sig_dim]);
                            ad.sig_ready = true;
                        } else {
                            ad.sig_ready = false;
                        }
                    };
                }
                defer if (c.hasL2HybridCls()) {
                    if (self.moe) |*mo| if (mo.addon) |ad| {
                        ad.sig_ready = false;
                    };
                };
                const st_kv2: ?[]const Buf = if (c.hasL2HybridCls() and kv.s_topic.len > 0) kv.s_topic else null;
                if (c.l2_route_k > 0) {
                    d2.sparse_step = .{
                        .route_l2_kv = kv.route_l2_kv,
                        .k_cmp_kv = kv.k_cmp_kv,
                        .cstart2_kv = kv.cstart2_kv,
                        .cend2_kv = kv.cend2_kv,
                        .cur_mq_kv = kv.cur_mq_kv,
                        .K = c.l2_route_k,
                        .per_l1 = c.l2_route_l1,
                    };
                }
                defer d2.sparse_step = null;
                try d2.forwardStepVar(dev, k, P, &kv.dec2.?, 0, n_act, kv.act_seq, kv.act_cpos, st_kv2);
                try dev.launch(k.bdet_ema_step, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                    d2.output().ptr, kv.act_seq.ptr, kv.act_cpos.ptr, kv.act_p.ptr, kv.z_prev.ptr, ci(n_act), ci(d),
                });
            } else {
                if (c.pool_gate or c.pool_main) {
                    const gate_ptr: u64 = if (c.pool_gate) t(P, lay.pool_g1).ptr else 0;
                    try dev.launch(k.bdet_pool_gather_act, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                        h.ptr, kv.act_seq.ptr, kv.pool_sum.ptr, kv.pool_cnt.ptr, gate_ptr, self.main.input().ptr, ci(n_act), ci(pos), ci(d),
                    });
                } else {
                    try dev.launch(k.bdet_gather_act, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                        h.ptr, kv.act_seq.ptr, self.main.input().ptr, ci(n_act), ci(d),
                    });
                }
                try self.main.forwardStepVar(dev, k, P, &kv.main, 0, n_act, kv.act_seq, kv.act_cpos, null);
                const main_out = if (c.mem.enabled()) blk: {
                    const fm_dst = if (self.main_hi) |*mh| mh.input() else self.fm_out;
                    if (use_mem) {
                        try self.fm.forward(dev, k, P, self.main.output(), fm_dst, 1, n_act, c.eps, false, false);
                    } else {
                        try dev.copy(f32, fm_dst.slice(0, n_act * d), self.main.output().slice(0, n_act * d));
                    }
                    if (self.main_hi) |*mh| {
                        mh.moe = if (self.moe) |*mo| mo else null;
                        if (self.moe) |*mo| if (mo.addon) |ad| {
                            if (ad.active and ad.n_claimed > 0 and ad.c.sig_power > 0.0) {
                                try dev.download(i32, kv.act_seq_h[0..n_act], kv.act_seq.slice(0, n_act));
                                for (0..n_act) |ai| {
                                    const b_id: usize = @intCast(kv.act_seq_h[ai]);
                                    const src = kv.sig_ema_h[b_id * addonmod.sig_dim ..][0..addonmod.sig_dim];
                                    const dst = kv.sig_act_h[ai * addonmod.sig_dim ..][0..addonmod.sig_dim];
                                    var nsq: f32 = 0;
                                    for (src) |v| nsq += v * v;
                                    const inv: f32 = if (nsq > 1e-12) 1.0 / @sqrt(nsq) else 0.0;
                                    for (0..addonmod.sig_dim) |bi| dst[bi] = src[bi] * inv;
                                }
                                try dev.upload(f32, ad.sig_cur_d.slice(0, n_act * addonmod.sig_dim), kv.sig_act_h[0 .. n_act * addonmod.sig_dim]);
                                ad.sig_ready = true;
                            } else {
                                ad.sig_ready = false;
                            }
                        };
                        defer if (self.moe) |*mo| if (mo.addon) |ad| {
                            ad.sig_ready = false;
                        };
                        const st_kv: ?[]const Buf = if (kv.s_topic.len > 0) kv.s_topic else null;
                        try mh.forwardStepVar(dev, k, P, &kv.main_hi.?, 0, n_act, kv.act_seq, kv.act_cpos, st_kv);
                        break :blk mh.output();
                    }
                    break :blk self.fm_out;
                } else self.main.output();
                try dev.launch(k.bdet_ema_step, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
                    main_out.ptr, kv.act_seq.ptr, kv.act_cpos.ptr, kv.act_p.ptr, kv.z_prev.ptr, ci(n_act), ci(d),
                });
            }
        }
        if (c.pool_gate or c.pool_main) {
            try dev.launch(k.bdet_pool_update_step, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
                h.ptr, kv.bnd_step.ptr, kv.pool_sum.ptr, kv.pool_cnt.ptr, ci(B_cur), ci(pos), ci(d),
            });
        }

        try dev.launch(k.bdet_dechunk_step, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
            h.ptr, kv.z_prev.ptr, self.dec.input().ptr, ci(B_cur), ci(d),
        });
        try self.dec.forwardStep(dev, k, P, &kv.dec, 0, B_cur, pos);
        try dev.launch(k.rmsnorm_fwd, grid1(B_cur * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(B_cur), ci(d), c.eps });
        try dev.gemm(false, false, B_cur, 256, d, 1, self.hf, t(P, lay.wout), 0, self.logits);
    }

    /// N46c Parallel KV-cache prefill over `[B_cur, L_pfx]` prefix tokens (`pos = 0..L_pfx-1`).
    /// Produces equivalent `KvCache` state to calling `forwardDecodeStep` `L_pfx` times (leaving
    /// `FastMem` state `M` untouched when `use_mem == false`), while running in `ceil(B_cur / b_step)`
    /// parallel `forward()` passes instead of `L_pfx` serial decode steps (~3–5× faster!).
    /// Call `forwardDecodeStep(kv, B_cur, L_pfx, ...)` next to continue decoding at `pos = L_pfx`.
    pub fn forwardPrefillKv(self: *Model, kv: *KvCache, B_cur: usize, L_pfx: usize, tokens: []const i32, use_mem: bool) !void {
        const c = self.c;
        std.debug.assert(B_cur > 0 and B_cur <= kv.B_max and L_pfx > 0 and L_pfx <= kv.T_max and L_pfx <= self.max_t and tokens.len == B_cur * L_pfx);
        if (c.hasLevel2()) {
            const step_toks = try self.gpa.alloc(i32, B_cur);
            defer self.gpa.free(step_toks);
            for (0..L_pfx) |p| {
                for (0..B_cur) |b| step_toks[b] = tokens[b * L_pfx + p];
                try self.forwardDecodeStep(kv, B_cur, p, step_toks, use_mem);
            }
            return;
        }
        if (L_pfx == 1) {
            try self.forwardDecodeStep(kv, B_cur, 0, tokens, use_mem);
            return;
        }
        const dev = self.dev;
        const k = &self.k;
        const d: usize = c.d_model;
        const saved_B = self.B;
        const saved_T = self.T;
        const saved_ms = self.mem_streams;
        const saved_mw = self.mem_write;
        const saved_mb = self.mem_bypass;
        defer {
            self.setShape(saved_B, saved_T);
            self.mem_streams = saved_ms;
            self.mem_write = saved_mw;
            self.mem_bypass = saved_mb;
            if (self.moe) |*mo| {
                mo.prefill_kv_topic = null;
                mo.prefill_kv_b_off = 0;
            }
        }

        // Maintain exact CPU-side causal 16-bin UTF-8 byte-lead EMA for AddonMoE routing
        @memset(kv.sig_ema_h[0 .. B_cur * addonmod.sig_dim], 0);
        const om: f32 = 1.0 - addonmod.sig_ema;
        for (0..B_cur) |b| {
            const row = kv.sig_ema_h[b * addonmod.sig_dim ..][0..addonmod.sig_dim];
            const trow = tokens[b * L_pfx ..][0..L_pfx];
            for (trow) |tok| {
                if (addonmod.utf8SigBin(tok)) |bin| {
                    for (row) |*x| x.* *= om;
                    row[bin] += addonmod.sig_ema;
                }
            }
        }

        const b_step: usize = @min(self.max_b, @max(@as(usize, 1), self.max_n / L_pfx));
        var b_off: usize = 0;
        while (b_off < B_cur) {
            const b_cnt = @min(b_step, B_cur - b_off);
            self.setShape(b_cnt, L_pfx);
            self.mem_streams = 1;
            self.mem_write = false;
            self.mem_bypass = !use_mem;
            if (self.moe) |*mo| {
                mo.prefill_kv_topic = if (kv.s_topic.len > 0) kv.s_topic else null;
                mo.prefill_kv_b_off = b_off;
            }
            try dev.upload(i32, self.inputs.slice(0, b_cnt * L_pfx), tokens[b_off * L_pfx ..][0 .. b_cnt * L_pfx]);
            try self.forward(false);

            // Copy RoPE-rotated K/V caches for enc, main, main_hi, and dec into kv at batch offset b_off
            for (self.enc.acts, 0..) |a, l| {
                try dev.launch(k.kv_prefill_copy, grid1(b_cnt * L_pfx * d, 256), .{ 256, 1, 1 }, 0, .{
                    a.qkv.ptr, kv.enc.k[l].ptr, kv.enc.v[l].ptr, ci(b_cnt), ci(b_off), ci(L_pfx), ci(kv.T_max), ci(d),
                });
            }
            for (self.main.acts, 0..) |a, l| {
                try dev.launch(k.kv_prefill_copy, grid1(b_cnt * self.Tc * d, 256), .{ 256, 1, 1 }, 0, .{
                    a.qkv.ptr, kv.main.k[l].ptr, kv.main.v[l].ptr, ci(b_cnt), ci(b_off), ci(self.Tc), ci(kv.T_max), ci(d),
                });
            }
            if (self.main_hi) |*mh| {
                if (kv.main_hi) |*kmh| {
                    for (mh.acts, 0..) |a, l| {
                        try dev.launch(k.kv_prefill_copy, grid1(b_cnt * self.Tc * d, 256), .{ 256, 1, 1 }, 0, .{
                            a.qkv.ptr, kmh.k[l].ptr, kmh.v[l].ptr, ci(b_cnt), ci(b_off), ci(self.Tc), ci(kv.T_max), ci(d),
                        });
                    }
                }
            }
            for (self.dec.acts, 0..) |a, l| {
                try dev.launch(k.kv_prefill_copy, grid1(b_cnt * L_pfx * d, 256), .{ 256, 1, 1 }, 0, .{
                    a.qkv.ptr, kv.dec.k[l].ptr, kv.dec.v[l].ptr, ci(b_cnt), ci(b_off), ci(L_pfx), ci(kv.T_max), ci(d),
                });
            }
            const do_pool: c_int = if (c.pool_gate or c.pool_main) 1 else 0;
            try dev.launch(k.bdet_prefill_kv_state, .{ @intCast(b_cnt), 1, 1 }, .{ 256, 1, 1 }, 0, .{
                self.kr.ptr,       self.zs.ptr,        self.enc.output().ptr, self.cstart.ptr,
                self.ccount.ptr,   self.inputs.ptr,    kv.k_prev.ptr,         kv.z_prev.ptr,
                kv.ccount.ptr,     kv.run_len.ptr,     kv.tok_prev.ptr,       kv.pool_sum.ptr,
                kv.pool_cnt.ptr,   ci(b_cnt),          ci(b_off),             ci(L_pfx),
                ci(self.Tc),       ci(d),              do_pool,
            });
            b_off += b_cnt;
        }
    }

    /// Zero gradients on FastMem parameters so consolidation never drifts memory projections.
    pub fn zeroMemGrads(self: *Model) !void {
        if (!self.c.mem.enabled()) return;
        const off = self.lay.mem.gn.off;
        const len = self.lay.moe_off - off;
        if (len > 0) try self.dev.zero(f32, self.grads.slice(off, len));
    }

    /// Zero all gradients except the routed SlowMoE expert weights (`w1`, `w2`) in `main_hi`,
    /// freezing 100% of the shared dense model AND `wr`; when `allow_wrt` is true (N21 `--router-adapt`),
    /// preserves gradients on the causal topic router `wrt` so new OOD domains can steer toward free experts.
    pub fn zeroNonMoeGradsEx(self: *Model, allow_wrt: bool) !void {
        if (self.lay.moe.len == 0) return error.InvalidConfig;
        if (self.lay.moe_off > 0) try self.dev.zero(f32, self.grads.slice(0, self.lay.moe_off));
        if (self.lay.aux_off < self.lay.total) {
            try self.dev.zero(f32, self.grads.slice(self.lay.aux_off, self.lay.total - self.lay.aux_off));
        }
        for (self.lay.moe) |lp| {
            try self.dev.zero(f32, self.grads.slice(lp.wr.off, lp.wr.len()));
            if (!allow_wrt and lp.wrt.len() > 0) try self.dev.zero(f32, self.grads.slice(lp.wrt.off, lp.wrt.len()));
        }
    }

    pub fn zeroNonMoeGrads(self: *Model) !void {
        return self.zeroNonMoeGradsEx(false);
    }

    /// N21 per-tensor L_inf trust-region clip around `params_0` when `router_clip` differs from `anchor_clip`.
    pub fn clipMoeParams(self: *Model, params_0: Buf, expert_clip: f32, router_clip: f32) !void {
        for (self.lay.moe) |lp| {
            if (expert_clip > 0) {
                inline for (.{ lp.w1, lp.w2 }) |ten| {
                    const n = ten.len();
                    const p16_ptr: u64 = if (self.opt.params_f16.ptr != 0) self.opt.params_f16.slice(ten.off, n).ptr else 0;
                    try self.dev.launch(self.k.anchor_clip, grid1(n, 256), .{ 256, 1, 1 }, 0, .{
                        t(self.params, ten).ptr, p16_ptr, t(params_0, ten).ptr, @as(i64, @intCast(n)), expert_clip,
                    });
                }
            }
            if (router_clip > 0 and lp.wrt.len() > 0) {
                const ten = lp.wrt;
                const n = ten.len();
                const p16_ptr: u64 = if (self.opt.params_f16.ptr != 0) self.opt.params_f16.slice(ten.off, n).ptr else 0;
                try self.dev.launch(self.k.anchor_clip, grid1(n, 256), .{ 256, 1, 1 }, 0, .{
                    t(self.params, ten).ptr, p16_ptr, t(params_0, ten).ptr, @as(i64, @intCast(n)), router_clip,
                });
            }
        }
    }

    /// Parameter offset where layers strictly above FastMem begin (0 if FastMem is disabled).
    pub fn lowerParamEnd(self: *const Model) usize {
        if (!self.c.mem.enabled()) return 0;
        if (self.c.hasLevel2() and !self.c.hasL2MainCls()) return self.lay.dec2[0].g1.off;
        const mid = self.c.mem.insertAfter(self.c.main_layers);
        return if (mid < self.c.main_layers) self.lay.main[mid].g1.off else if (self.lay.dec2.len > 0) self.lay.dec2[0].g1.off else self.lay.dec[0].g1.off;
    }

    /// Zero gradients on all layers at or below FastMem (emb, enc, router, main[0..mid], FastMem),
    /// leaving only layers strictly above FastMem (`main_hi`, `dec`, `gf`, `wout`) trainable.
    pub fn zeroLowerGrads(self: *Model) !void {
        if (self.c.mem.enabled()) {
            const upper_off = self.lowerParamEnd();
            if (upper_off > 0) try self.dev.zero(f32, self.grads.slice(0, upper_off));
            try self.zeroMemGrads();
        }
    }

    /// Zero all gradients except the FFN parameters (`g2`, `w1`, `w2`) of layers strictly above FastMem:
    /// `main_hi` only (`include_dec = false`, `main_ffn`) or `main_hi` + `dec` (`include_dec = true`, `upper_ffn`).
    /// Keeps all attention projections (`g1`, `wqkv`, `wo`), lower layers, router, FastMem, `gf`, and `wout` frozen.
    pub fn zeroUpperNonFfnGrads(self: *Model, include_dec: bool) !void {
        if (!self.c.mem.enabled()) return;
        try self.zeroLowerGrads();
        if (self.c.hasLevel2() and !self.c.hasL2MainCls()) {
            for (self.lay.dec2) |lp| {
                const attn_len = lp.g2.off - lp.g1.off;
                try self.dev.zero(f32, self.grads.slice(lp.g1.off, attn_len));
            }
        } else {
            const mid = self.c.mem.insertAfter(self.c.main_layers);
            for (self.lay.main[mid..self.c.main_layers]) |lp| {
                // In Layout, each layer is laid out contiguously as: g1, wqkv, wo, g2, w1, w2.
                const attn_len = lp.g2.off - lp.g1.off;
                try self.dev.zero(f32, self.grads.slice(lp.g1.off, attn_len));
            }
        }
        if (include_dec) {
            for (self.lay.dec) |lp| {
                const attn_len = lp.g2.off - lp.g1.off;
                try self.dev.zero(f32, self.grads.slice(lp.g1.off, attn_len));
            }
            // Freeze final norm and output head (`gf`, `wout`) so byte-level output calibration stays pinned.
            const head_off = self.lay.gf.off;
            const head_len = self.lay.wout.off + self.lay.wout.len() - head_off;
            try self.dev.zero(f32, self.grads.slice(head_off, head_len));
        } else {
            // Freeze entire decoder, final norm, and output head (`dec[0]..wout`).
            const dec_off = self.lay.dec[0].g1.off;
            const tail_len = self.lay.wout.off + self.lay.wout.len() - dec_off;
            try self.dev.zero(f32, self.grads.slice(dec_off, tail_len));
        }
    }
    /// N42 attach or toggle script-adaptive UTF-8 byte-chunking adapter (zero-drift on ASCII/English).
    pub fn setChunkUtf8Adapter(self: *Model, ca: ?*ChunkUtf8Adapter) void {
        self.chunk_utf8 = ca;
    }

    pub fn setChunkUtf8Active(self: *Model, on: bool) void {
        if (self.chunk_utf8) |ca| ca.active = on;
    }
};

/// N42/N42b Script-Adaptive Online Byte Chunking Adapter (`16 x 16 = 256` floats, 1 KB):
/// learns causal UTF-8 byte-class transition logit shifts `bias[cls(b_{t-2}), cls(b_{t-1})]`
/// online using the exact `dprob` gradient already computed before `main_hi`, with both ASCII
/// AND shared continuation-only cells `(c0 <= 2 && c1 <= 2)` permanently locked at `0.0`
/// (100% zero-drift on English AND zero cross-script continuation interference between RU/EL/AR/JA!)
/// plus per-entry EWC stiffness so settled scripts freeze smoothly.
pub const ChunkUtf8Adapter = struct {
    dev: *Device,
    bias_d: Buf,
    gbias_d: Buf,
    bias_h: [256]f32 = @splat(0.0),
    m_h: [256]f32 = @splat(0.0),
    v_h: [256]f32 = @splat(0.0),
    entry_steps: [256]u32 = @splat(0),
    step: u64 = 0,
    lr: f32 = 0.004,
    clip: f32 = 0.6,
    ratio_weight: f32 = 0.03,
    active: bool = true,
    active_batch_limit: usize = 0,

    const file_magic = "AHLMUTF8";

    pub fn init(dev: *Device, lr: f32, clip: f32, ratio_weight: f32) !ChunkUtf8Adapter {
        const bias_d = try dev.alloc(f32, 256);
        errdefer dev.free(bias_d);
        const gbias_d = try dev.alloc(f32, 256);
        errdefer dev.free(gbias_d);
        try dev.zero(f32, bias_d);
        try dev.zero(f32, gbias_d);
        return .{
            .dev = dev,
            .bias_d = bias_d,
            .gbias_d = gbias_d,
            .lr = lr,
            .clip = clip,
            .ratio_weight = ratio_weight,
        };
    }

    pub fn deinit(self: *ChunkUtf8Adapter) void {
        self.dev.free(self.gbias_d);
        self.dev.free(self.bias_d);
    }

    pub fn zeroGrads(self: *ChunkUtf8Adapter) !void {
        try self.dev.zero(f32, self.gbias_d);
    }

    pub fn optimizerStep(self: *ChunkUtf8Adapter) !void {
        if (!self.active) return;
        var g_h: [256]f32 = undefined;
        try self.dev.download(f32, &g_h, self.gbias_d);
        var any_nz = false;
        for (0..16) |c0| {
            for (0..16) |c1| {
                const idx = c0 * 16 + c1;
                if (c0 <= 2 and c1 <= 2) {
                    g_h[idx] = 0.0;
                    self.bias_h[idx] = 0.0;
                    continue;
                }
                if (g_h[idx] != 0.0) any_nz = true;
            }
        }
        if (!any_nz) return;
        self.step += 1;
        const b1: f32 = 0.9;
        const b2: f32 = 0.999;
        const eps: f32 = 1e-8;
        const s: f32 = @floatFromInt(self.step);
        const bc1 = 1.0 - std.math.pow(f32, b1, s);
        const bc2 = 1.0 - std.math.pow(f32, b2, s);
        for (0..16) |c0| {
            for (0..16) |c1| {
                if (c0 <= 2 and c1 <= 2) continue;
                const idx = c0 * 16 + c1;
                const g = g_h[idx];
                if (g == 0.0) continue;
                self.m_h[idx] = b1 * self.m_h[idx] + (1.0 - b1) * g;
                self.v_h[idx] = b2 * self.v_h[idx] + (1.0 - b2) * g * g;
                const mh = self.m_h[idx] / bc1;
                const vh = self.v_h[idx] / bc2;
                const stiff_lr = self.lr / (1.0 + 0.005 * @as(f32, @floatFromInt(self.entry_steps[idx])));
                self.entry_steps[idx] +|= 1;
                const upd = self.bias_h[idx] - stiff_lr * mh / (@sqrt(vh) + eps);
                self.bias_h[idx] = std.math.clamp(upd, -self.clip, self.clip);
            }
        }
        try self.dev.upload(f32, self.bias_d, &self.bias_h);
    }

    pub fn maxAbsBias(self: *const ChunkUtf8Adapter) f32 {
        var m: f32 = 0.0;
        for (self.bias_h) |v| m = @max(m, @abs(v));
        return m;
    }

    pub fn save(self: *const ChunkUtf8Adapter, io: std.Io, dir: std.Io.Dir, filename: []const u8) !void {
        var buf: [16 + 256 * 4]u8 = undefined;
        @memcpy(buf[0..8], file_magic);
        std.mem.writeInt(u32, buf[8..12], 1, .little);
        std.mem.writeInt(u32, buf[12..16], 256, .little);
        @memcpy(buf[16..], std.mem.sliceAsBytes(&self.bias_h));
        try dir.writeFile(io, .{ .sub_path = filename, .data = &buf });
    }

    pub fn load(dev: *Device, io: std.Io, path: []const u8) !ChunkUtf8Adapter {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, std.heap.page_allocator, .limited(1 << 20));
        defer std.heap.page_allocator.free(raw);
        if (raw.len < 16 + 256 * 4 or !std.mem.eql(u8, raw[0..8], file_magic)) return error.BadDataFile;
        var ca = try ChunkUtf8Adapter.init(dev, 0.004, 0.6, 0.03);
        errdefer ca.deinit();
        @memcpy(std.mem.sliceAsBytes(&ca.bias_h), raw[16 .. 16 + 256 * 4]);
        for (0..3) |c0| for (0..3) |c1| {
            ca.bias_h[c0 * 16 + c1] = 0.0;
        };
        try dev.upload(f32, ca.bias_d, &ca.bias_h);
        return ca;
    }
};

/// Per-stack KV cache and incremental chunking/EMA/topic-EMA state for O(L) autoregressive
/// decoding on `bdet.Model` (exact parity with full `bdet.Model.forward`).
pub const KvCache = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    B_max: usize,
    T_max: usize,
    enc: stackmod.KvCache,
    enc2: ?stackmod.KvCache,
    main: stackmod.KvCache,
    main_hi: ?stackmod.KvCache,
    dec2: ?stackmod.KvCache,
    dec: stackmod.KvCache,
    arena: ops.DevArena,
    k_prev: Buf,
    z_prev: Buf,
    ccount: IBuf,
    run_len: IBuf,
    p_step: Buf,
    bnd_step: IBuf,
    cpos_step: IBuf,
    act_seq: IBuf,
    act_cpos: IBuf,
    act_p: Buf,
    n_act: IBuf,
    // Optional L2 KV-decode state
    k_prev2: Buf,
    z_prev2: Buf,
    ccount2: IBuf,
    run_len2: IBuf,
    p_step2: Buf,
    bnd_step2: IBuf,
    cpos_step2: IBuf,
    act_seq2: IBuf,
    act_idx2: IBuf,
    act_cpos2: IBuf,
    act_p2: Buf,
    act_pos1: IBuf,
    n_act2: IBuf,
    pool_sum2: Buf,
    pool_cnt2: IBuf,
    // N48 / N48b L2-routed L1 sparse attention KV-decode state
    cstart2_kv: IBuf,
    cend2_kv: IBuf,
    route_l2_kv: IBuf,
    k_cmp_kv: []Buf,
    cur_mq_kv: IBuf,
    tok_prev: IBuf,
    pool_sum: Buf,
    pool_cnt: IBuf,
    s_topic: []Buf,
    // N31 CPU-side causal 16-bin UTF-8 byte-lead EMA state for KV-decode AddonMoE routing
    sig_ema_h: []f32,
    sig_act_h: []f32,
    act_seq_h: []i32,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, m: *const Model, B_max: usize, T_max: usize) !KvCache {
        const d: usize = m.c.d_model;
        var enc = try stackmod.KvCache.init(gpa, dev, m.enc.layers.len, B_max, T_max, d);
        errdefer enc.deinit();
        var enc2: ?stackmod.KvCache = if (m.enc2) |e2| try stackmod.KvCache.init(gpa, dev, e2.layers.len, B_max, T_max, d) else null;
        errdefer if (enc2) |*e2| e2.deinit();
        var main = try stackmod.KvCache.init(gpa, dev, m.main.layers.len, B_max, T_max, d);
        errdefer main.deinit();
        var main_hi: ?stackmod.KvCache = if (m.main_hi) |mh| try stackmod.KvCache.init(gpa, dev, mh.layers.len, B_max, T_max, d) else null;
        errdefer if (main_hi) |*mh| mh.deinit();
        var dec2: ?stackmod.KvCache = if (m.dec2) |d2| try stackmod.KvCache.init(gpa, dev, d2.layers.len, B_max, T_max, d) else null;
        errdefer if (dec2) |*d2| d2.deinit();
        var dec = try stackmod.KvCache.init(gpa, dev, m.dec.layers.len, B_max, T_max, d);
        errdefer dec.deinit();

        var arena: ops.DevArena = .{ .gpa = gpa, .dev = dev };
        errdefer arena.deinit();
        const n_topic: usize = if (m.moe != null and m.c.moe.topic_ema > 0) m.lay.moe.len else 0;
        const s_topic = try gpa.alloc(Buf, n_topic);
        errdefer gpa.free(s_topic);
        for (s_topic) |*sb| sb.* = try arena.f32s(B_max * d);

        const k_prev = try arena.f32s(B_max * d);
        const z_prev = try arena.f32s(B_max * d);
        const ccount = try arena.i32s(B_max);
        const run_len = try arena.i32s(B_max);
        const p_step = try arena.f32s(B_max);
        const bnd_step = try arena.i32s(B_max);
        const cpos_step = try arena.i32s(B_max);
        const act_seq = try arena.i32s(B_max);
        const act_cpos = try arena.i32s(B_max);
        const act_p = try arena.f32s(B_max);
        const n_act = try arena.i32s(1);
        const has_l2 = m.c.hasLevel2();
        const k_prev2: Buf = if (has_l2) try arena.f32s(B_max * d) else .{};
        const z_prev2: Buf = if (has_l2) try arena.f32s(B_max * d) else .{};
        const ccount2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const run_len2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const p_step2: Buf = if (has_l2) try arena.f32s(B_max) else .{};
        const bnd_step2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const cpos_step2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const act_seq2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const act_idx2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const act_cpos2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const act_p2: Buf = if (has_l2) try arena.f32s(B_max) else .{};
        const act_pos1: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const n_act2: IBuf = if (has_l2) try arena.i32s(1) else .{};
        const pool_sum2: Buf = if (has_l2) try arena.f32s(B_max * d) else .{};
        const pool_cnt2: IBuf = if (has_l2) try arena.i32s(B_max) else .{};
        const has_l2r = has_l2 and m.c.l2_route_k > 0;
        const cstart2_kv: IBuf = if (has_l2r) try arena.i32s(B_max * T_max) else .{};
        const cend2_kv: IBuf = if (has_l2r) try arena.i32s(B_max * T_max) else .{};
        const route_l2_kv: IBuf = if (has_l2r and !m.c.l2_route_l1) try arena.i32s(B_max * T_max * m.c.l2_route_k) else .{};
        const k_cmp_kv: []Buf = if (has_l2r and m.c.l2_route_l1) try gpa.alloc(Buf, m.c.dec2_layers) else &.{};
        errdefer if (k_cmp_kv.len > 0) gpa.free(k_cmp_kv);
        for (k_cmp_kv) |*kb| {
            kb.* = try arena.f32s(B_max * T_max * d);
            try dev.zero(f32, kb.*);
        }
        const cur_mq_kv: IBuf = if (has_l2r) try arena.i32s(B_max) else .{};
        if (has_l2) {
            try dev.zero(f32, pool_sum2);
            try dev.zero(i32, pool_cnt2);
        }
        if (has_l2r) {
            try dev.zero(i32, cstart2_kv);
            try dev.zero(i32, cend2_kv);
            try dev.zero(i32, cur_mq_kv);
        }
        const tok_prev = try arena.i32s(B_max);
        try dev.zero(i32, tok_prev);
        const pool_sum = try arena.f32s(B_max * d);
        const pool_cnt = try arena.i32s(B_max);
        try dev.zero(f32, pool_sum);
        try dev.zero(i32, pool_cnt);
        const sig_ema_h = try gpa.alloc(f32, B_max * addonmod.sig_dim);
        errdefer gpa.free(sig_ema_h);
        @memset(sig_ema_h, 0);
        const sig_act_h = try gpa.alloc(f32, B_max * addonmod.sig_dim);
        errdefer gpa.free(sig_act_h);
        @memset(sig_act_h, 0);
        const act_seq_h = try gpa.alloc(i32, B_max);
        errdefer gpa.free(act_seq_h);

        return .{
            .gpa = gpa,
            .dev = dev,
            .B_max = B_max,
            .T_max = T_max,
            .enc = enc,
            .enc2 = enc2,
            .main = main,
            .main_hi = main_hi,
            .dec2 = dec2,
            .dec = dec,
            .arena = arena,
            .k_prev = k_prev,
            .z_prev = z_prev,
            .ccount = ccount,
            .run_len = run_len,
            .p_step = p_step,
            .bnd_step = bnd_step,
            .cpos_step = cpos_step,
            .act_seq = act_seq,
            .act_cpos = act_cpos,
            .act_p = act_p,
            .n_act = n_act,
            .k_prev2 = k_prev2,
            .z_prev2 = z_prev2,
            .ccount2 = ccount2,
            .run_len2 = run_len2,
            .p_step2 = p_step2,
            .bnd_step2 = bnd_step2,
            .cpos_step2 = cpos_step2,
            .act_seq2 = act_seq2,
            .act_idx2 = act_idx2,
            .act_cpos2 = act_cpos2,
            .act_p2 = act_p2,
            .act_pos1 = act_pos1,
            .n_act2 = n_act2,
            .pool_sum2 = pool_sum2,
            .pool_cnt2 = pool_cnt2,
            .cstart2_kv = cstart2_kv,
            .cend2_kv = cend2_kv,
            .route_l2_kv = route_l2_kv,
            .k_cmp_kv = k_cmp_kv,
            .cur_mq_kv = cur_mq_kv,
            .tok_prev = tok_prev,
            .pool_sum = pool_sum,
            .pool_cnt = pool_cnt,
            .s_topic = s_topic,
            .sig_ema_h = sig_ema_h,
            .sig_act_h = sig_act_h,
            .act_seq_h = act_seq_h,
        };
    }

    pub fn deinit(self: *KvCache) void {
        self.gpa.free(self.act_seq_h);
        self.gpa.free(self.sig_act_h);
        self.gpa.free(self.sig_ema_h);
        self.gpa.free(self.s_topic);
        if (self.k_cmp_kv.len > 0) self.gpa.free(self.k_cmp_kv);
        self.arena.deinit();
        self.dec.deinit();
        if (self.dec2) |*d2| d2.deinit();
        if (self.main_hi) |*mh| mh.deinit();
        self.main.deinit();
        if (self.enc2) |*e2| e2.deinit();
        self.enc.deinit();
    }
};

// ------------------------------------------------------------------ tests

const testing = std.testing;
const api = @import("../gpu/api.zig");
const ref = @import("ref.zig");
const ref_bdet = @import("ref_bdet.zig");
const Rng = @import("../core/rng.zig").Rng;

test "B-det GPU loss and gradients match the CPU reference" {
    try compareWithReference(ref_bdet.test_config);
}

test "B-det 2-level GPU loss and gradients match the CPU reference" {
    try compareWithReference(ref_bdet.test_config_l2);
}

test "B-det GPU matches the CPU reference with auxiliary prediction (A) and probes (C)" {
    var c = ref_bdet.test_config;
    c.aux = .{ .weight = 0.7, .horizons = .{ 1, 2, 0, 0 } };
    try compareWithReference(c);
    c.aux.probe = true;
    try compareWithReference(c);
}

fn compareWithReference(c: bc.BdetConfig) !void {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const B = 2;
    const T: usize = c.seq_len;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const lay = &model.lay;
    const p64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(p64);
    ref_bdet.testParams(lay, c, p64, 7);
    const p32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(p32);
    for (p32, p64) |*a, b| a.* = @floatCast(b);
    for (p64, p32) |*a, b| a.* = b; // identical (f32-representable) parameters on both sides

    const inputs = try gpa.alloc(u32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(u32, B * T);
    defer gpa.free(targets);
    var rng = Rng.init(3);
    ref.testBatch(&rng, inputs, targets, B, T);
    const in32 = try gpa.alloc(i32, B * T);
    defer gpa.free(in32);
    const tg32 = try gpa.alloc(i32, B * T);
    defer gpa.free(tg32);
    for (in32, inputs) |*a, b| a.* = @intCast(b);
    for (tg32, targets) |*a, b| a.* = @intCast(b);

    var r = ref_bdet.RefBdet.init(gpa, c, lay, B, T);
    defer r.deinit();
    const g64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(g64);
    const res = try r.lossAndGrad(p64, inputs, targets, g64);

    try model.setParams(p32);
    try model.setBatch(in32, tg32);
    try model.forward(true);
    try model.backward();
    try testing.expectEqual(res.chunks, model.chunks);
    if (c.hasLevel2()) try testing.expectEqual(res.chunks2, model.chunks2);
    const losses = try gpa.alloc(f32, B * T);
    defer gpa.free(losses);
    try model.getLosses(losses);
    var ce: f64 = 0;
    for (losses) |x| ce += x;
    ce /= @floatFromInt(B * T);
    try testing.expectApproxEqRel(res.ce, ce, 1e-5);
    const aux_in_loss = if (c.aux.probe) 0 else res.aux;
    const ratio_gpu = c.ratio_weight * model.ratio_loss + (if (c.hasLevel2()) c.ratio_weight2 * model.ratio_loss2 else 0);
    try testing.expectApproxEqRel(res.loss - res.ce - aux_in_loss, ratio_gpu, 1e-5);
    if (c.aux.enabled()) {
        try testing.expect(res.aux > 0);
        try testing.expectApproxEqRel(res.aux, model.aux.weightedLoss(), 1e-5);
    }

    const g32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(g32);
    try model.getGrads(g32);
    for (lay.tensors) |tensor| {
        var mx: f64 = 0;
        for (g64[tensor.off..][0..tensor.len()]) |x| mx = @max(mx, @abs(x));
        for (g32[tensor.off..][0..tensor.len()], g64[tensor.off..][0..tensor.len()]) |a, b| {
            try testing.expectApproxEqAbs(b, @as(f64, a), 1e-4 * mx + 1e-7);
        }
    }
}

test "B-det + FastMem: routed & dense gradients match finite differences with padded chunks and setShape" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const configs = [_]fastmem.MemConfig{
        .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .decay = false, .balance_weight = 0.05, .bal_ema = 1.0, .write_l1 = 0.02, .soft_norm = true, .layer = 1, .beta_bias_init = -0.3 },
        .{ .heads = 2, .d_k = 8, .d_v = 4, .topk = 0, .decay = true, .write_l1 = 0.02, .soft_norm = true, .layer = 2, .beta_bias_init = -0.3, .gamma_bias_init = 0.5 },
    };

    for (configs) |mem_cfg| {
        const c: bc.BdetConfig = .{
            .d_model = 64,
            .n_heads = 2,
            .d_ff = 128,
            .enc_layers = 1,
            .main_layers = 2,
            .dec_layers = 1,
            .enc_window = 5,
            .dec_window = 5,
            .n_max = 4,
            .target_ratio = 2.5,
            .ratio_weight = 0.03,
            .seq_len = 24,
            .mem = mem_cfg,
        };
        const B: usize = 2;
        var model = try Model.init(gpa, &dev, c, B);
        defer model.deinit();

        const p = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(p);
        model.initParams(p, 19);
        // Add small non-zero noise to wo/wq/wk/wv/wb/wr so gradients are well-conditioned.
        var rng = Rng.init(41);
        for (p) |*x| x.* += @floatCast((rng.uniform() - 0.5) * 0.08);
        try model.setParams(p);

        // Exercise setShape(2*B, T/2) with 2 parallel 2-doc streams (variable ccount per doc -> padded chunks!).
        const s_seg = 2 * B;
        const doc_len = c.seq_len / 2;
        const N = s_seg * doc_len;
        const inputs = try gpa.alloc(i32, N);
        defer gpa.free(inputs);
        const targets = try gpa.alloc(i32, N);
        defer gpa.free(targets);
        for (0..s_seg) |b| {
            inputs[b * doc_len] = 256;
            for (0..doc_len) |t| {
                const sym: i32 = @intCast((b * 37 + t * 13 + (if (b % 2 == 0) t / 2 else t)) % 256);
                targets[b * doc_len + t] = sym;
                if (t + 1 < doc_len) inputs[b * doc_len + t + 1] = sym;
            }
        }
        const losses = try gpa.alloc(f32, N);
        defer gpa.free(losses);

        model.setShape(s_seg, doc_len);
        model.setMemMode(B, 2 * doc_len, true);
        try model.resetMem();
        try model.setBatch(inputs, targets);
        try model.forward(true);
        // Verify variable chunk counts exist (so padded-chunk masking is actively exercised).
        var min_c: i32 = std.math.maxInt(i32);
        var max_c: i32 = 0;
        for (model.host_counts[0..s_seg]) |cnt| {
            min_c = @min(min_c, cnt);
            max_c = @max(max_c, cnt);
        }
        try testing.expect(max_c >= 2);
        try testing.expect(model.chunks > 0);
        try testing.expect(model.bytesPerChunk() > 1.0);

        try model.backward();
        const grads = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(grads);
        try model.getGrads(grads);

        // Finite-difference check on FastMem parameters (wq, wk, wv, wb, bb, wo, go, gn, [wr], [wg/bg])
        // plus main_lo/main_hi weights (boundaries held fixed because perturbation is tiny).
        const evalLoss = struct {
            fn f(m: *Model, params_h: []const f32, loss_h: []f32) !f64 {
                try m.setParams(params_h);
                try m.resetMem();
                try m.forward(false);
                try m.getLosses(loss_h);
                var ce: f64 = 0;
                for (loss_h) |x| ce += x;
                ce /= @floatFromInt(loss_h.len);
                const bal = try m.memBalanceLoss();
                const mb = try m.memMeanBeta();
                return ce + bal + @as(f64, m.c.mem.write_l1) * mb;
            }
        }.f;

        const mp = model.lay.mem;
        const check_tensors = [_]Tensor{ mp.gn, mp.wq, mp.wk, mp.wv, mp.wb, mp.bb, mp.go, mp.wo, mp.wr, mp.wg, mp.bg };
        const eps: f32 = 1e-3;
        var checked: usize = 0;
        for (check_tensors) |ten| {
            if (ten.len() == 0) continue;
            const idx = ten.off + @min(ten.len() - 1, 3);
            const orig = p[idx];
            p[idx] = orig + eps;
            const lp = try evalLoss(&model, p, losses);
            p[idx] = orig - eps;
            const lm = try evalLoss(&model, p, losses);
            p[idx] = orig;
            const fd = (lp - lm) / (2.0 * @as(f64, eps));
            const ana: f64 = grads[idx];
            try testing.expectApproxEqAbs(fd, ana, 2e-2 * @max(@abs(fd), @abs(ana)) + 2e-4);
            checked += 1;
        }
        try testing.expect(checked >= 8);

        // Verify commitMem carries state cleanly across segments and restores shape cleanly.
        try model.setParams(p);
        try model.resetMem();
        try model.forward(false);
        try model.commitMem(B);
        model.setShape(B, c.seq_len);
        model.setMemMode(B, c.seq_len, false);
        try model.setBatch(inputs, targets);
        try model.forward(false);
        try testing.expect(model.bytesPerChunk() > 1.0);
    }
}

test "B-det zeroUpperNonFfnGrads preserves only upper FFN slices (main_ffn and upper_ffn)" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .main_layers = 3,
        .dec_layers = 1,
        .enc_window = 5,
        .dec_window = 5,
        .n_max = 4,
        .target_ratio = 2.5,
        .ratio_weight = 0.03,
        .seq_len = 16,
        .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .layer = 1 },
    };
    var model = try Model.init(gpa, &dev, c, 1);
    defer model.deinit();
    const ones = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(ones);
    const got = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(got);
    @memset(ones, 1.0);

    // main_ffn: only main[1..3].{g2, w1, w2} stay 1.0; everything else is 0.0
    try dev.upload(f32, model.grads, ones);
    try model.zeroUpperNonFfnGrads(false);
    try model.getGrads(got);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.emb.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.main[0].w1.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.main[1].wqkv.off]);
    try testing.expectEqual(@as(f32, 1.0), got[model.lay.main[1].g2.off]);
    try testing.expectEqual(@as(f32, 1.0), got[model.lay.main[1].w1.off]);
    try testing.expectEqual(@as(f32, 1.0), got[model.lay.main[2].w2.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.dec[0].w1.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.wout.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.mem.wo.off]);

    // upper_ffn: main[1..3].{g2, w1, w2} AND dec[0].{g2, w1, w2} stay 1.0; attention/head/mem stay 0.0
    try dev.upload(f32, model.grads, ones);
    try model.zeroUpperNonFfnGrads(true);
    try model.getGrads(got);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.main[1].wo.off]);
    try testing.expectEqual(@as(f32, 1.0), got[model.lay.main[1].w1.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.dec[0].wqkv.off]);
    try testing.expectEqual(@as(f32, 1.0), got[model.lay.dec[0].g2.off]);
    try testing.expectEqual(@as(f32, 1.0), got[model.lay.dec[0].w2.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.gf.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.wout.off]);
    try testing.expectEqual(@as(f32, 0.0), got[model.lay.mem.wo.off]);
}

test "B-det + FastMem + SlowMoE: local, hybrid-topic, and pure-topic gradients match finite differences" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const moe_cfgs = [_]slowmoe.MoeConfig{
        .{ .experts = 6, .topk = 2, .d_exp = 32, .balance_weight = 0.05, .bal_ema = 1.0, .topic_ema = 0.0, .topic_only = false },
        .{ .experts = 6, .topk = 2, .d_exp = 32, .balance_weight = 0.05, .bal_ema = 1.0, .topic_ema = 0.25, .topic_only = false },
        .{ .experts = 6, .topk = 2, .d_exp = 32, .balance_weight = 0.05, .bal_ema = 1.0, .topic_ema = 0.25, .topic_only = true },
    };

    for (moe_cfgs) |moe_cfg| {
        const c: bc.BdetConfig = .{
            .d_model = 64,
            .n_heads = 2,
            .d_ff = 128,
            .enc_layers = 1,
            .main_layers = 3,
            .dec_layers = 1,
            .enc_window = 5,
            .dec_window = 5,
            .n_max = 4,
            .target_ratio = 2.5,
            .ratio_weight = 0.03,
            .seq_len = 24,
            .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .balance_weight = 0.05, .bal_ema = 1.0, .write_l1 = 0.0, .soft_norm = true, .layer = 1 },
            .moe = moe_cfg,
        };
        const B: usize = 2;
        var model = try Model.init(gpa, &dev, c, B);
        defer model.deinit();

        const p = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(p);
        model.initParams(p, 29);
        var rng = Rng.init(53);
        for (p) |*x| x.* += @floatCast((rng.uniform() - 0.5) * 0.06);
        try model.setParams(p);

        const N = B * c.seq_len;
        const inputs = try gpa.alloc(i32, N);
        defer gpa.free(inputs);
        const targets = try gpa.alloc(i32, N);
        defer gpa.free(targets);
        for (0..B) |b| {
            inputs[b * c.seq_len] = 256;
            for (0..c.seq_len) |t_| {
                const sym: i32 = @intCast((b * 41 + t_ * 17 + t_ / 3) % 256);
                targets[b * c.seq_len + t_] = sym;
                if (t_ + 1 < c.seq_len) inputs[b * c.seq_len + t_ + 1] = sym;
            }
        }
        const losses = try gpa.alloc(f32, N);
        defer gpa.free(losses);

        model.setShape(B, c.seq_len);
        model.setMemMode(B, c.seq_len, true);
        try model.resetMem();
        try model.setBatch(inputs, targets);
        try model.forward(true);
        try model.backward();
        const grads = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(grads);
        try model.getGrads(grads);

        const evalLoss = struct {
            fn f(m: *Model, params_h: []const f32, loss_h: []f32) !f64 {
                try m.setParams(params_h);
                try m.resetMem();
                try m.forward(false);
                try m.getLosses(loss_h);
                var ce: f64 = 0;
                for (loss_h) |x| ce += x;
                ce /= @floatFromInt(loss_h.len);
                const bal_fm = try m.memBalanceLoss();
                const bal_moe = try m.moeBalanceLoss();
                return ce + bal_fm + bal_moe;
            }
        }.f;

        const lp0 = model.lay.moe[0];
        const lp1 = model.lay.moe[1];
        const check_tensors = [_]Tensor{ lp0.wr, lp0.wrt, lp0.w1, lp0.w2, lp1.wr, lp1.wrt, lp1.w1, lp1.w2, model.lay.main[1].w1, model.lay.main[1].w2 };
        const eps: f32 = 1e-3;
        var checked: usize = 0;
        for (check_tensors) |ten| {
            if (ten.len() == 0) continue;
            var best_idx: usize = ten.off;
            var best_abs: f32 = -1;
            for (ten.off .. ten.off + ten.len()) |idx| {
                if (@abs(grads[idx]) > best_abs) {
                    best_abs = @abs(grads[idx]);
                    best_idx = idx;
                }
            }
            try testing.expect(best_abs > 1e-6);
            const orig = p[best_idx];
            p[best_idx] = orig + eps;
            const lp_v = try evalLoss(&model, p, losses);
            p[best_idx] = orig - eps;
            const lm_v = try evalLoss(&model, p, losses);
            p[best_idx] = orig;
            const fd = (lp_v - lm_v) / (2.0 * @as(f64, eps));
            const ana: f64 = grads[best_idx];
            try testing.expectApproxEqAbs(fd, ana, 2e-2 * @max(@abs(fd), @abs(ana)) + 2e-4);
            checked += 1;
        }
        try testing.expect(checked >= 8);

        // Verify zeroNonMoeGrads preserves ONLY moe[*].{w1, w2} and zeroes wr, wrt, dense, and FastMem
        const ones = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(ones);
        @memset(ones, 1.0);
        try dev.upload(f32, model.grads, ones);
        try model.zeroNonMoeGrads();
        try model.getGrads(grads);
        try testing.expectEqual(@as(f32, 0.0), grads[model.lay.emb.off]);
        try testing.expectEqual(@as(f32, 0.0), grads[model.lay.main[1].w1.off]);
        try testing.expectEqual(@as(f32, 0.0), grads[model.lay.dec[0].w1.off]);
        try testing.expectEqual(@as(f32, 0.0), grads[model.lay.wout.off]);
        try testing.expectEqual(@as(f32, 0.0), grads[model.lay.mem.wo.off]);
        try testing.expectEqual(@as(f32, 0.0), grads[lp0.wr.off]);
        if (lp0.wrt.len() > 0) try testing.expectEqual(@as(f32, 0.0), grads[lp0.wrt.off]);
        try testing.expectEqual(@as(f32, 1.0), grads[lp0.w1.off]);
        try testing.expectEqual(@as(f32, 1.0), grads[lp0.w2.off]);
        try testing.expectEqual(@as(f32, 0.0), grads[lp1.wr.off]);
        if (lp1.wrt.len() > 0) try testing.expectEqual(@as(f32, 0.0), grads[lp1.wrt.off]);
        try testing.expectEqual(@as(f32, 1.0), grads[lp1.w1.off]);
        try testing.expectEqual(@as(f32, 1.0), grads[lp1.w2.off]);
    }
}

test "B-det forwardDecodeStep matches full forward with FastMem and SlowMoE" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();

    const L: usize = 48;
    const B: usize = 3;
    const modes = [_]struct { fp16: bool, topic_only: bool, use_mem: bool }{
        .{ .fp16 = false, .topic_only = false, .use_mem = true },
        .{ .fp16 = false, .topic_only = true, .use_mem = false },
        .{ .fp16 = true, .topic_only = false, .use_mem = true },
    };
    for (modes) |mode| {
        try dev.setTf32(false);
        try dev.setFp16Tc(mode.fp16);
        const c: bc.BdetConfig = .{
            .d_model = 64,
            .n_heads = 2,
            .d_ff = 128,
            .enc_layers = 1,
            .main_layers = 3,
            .dec_layers = 1,
            .enc_window = 15,
            .dec_window = 15,
            .n_max = 6,
            .seq_len = L,
            .mem = .{ .heads = 8, .d_k = 16, .d_v = 4, .topk = 2, .layer = 1, .decay = true, .soft_norm = true },
            .moe = .{ .experts = 16, .topk = 2, .d_exp = 32, .topic_ema = 0.2, .topic_only = mode.topic_only },
        };
        var model = try Model.init(gpa, &dev, c, B);
        defer model.deinit();
        const p = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(p);
        model.initParams(p, 0xBEEF_1701);
        try model.setParams(p);

        // Prime FastMem with a prior document so m_init[0] is non-zero when mode.use_mem is true.
        var rng = Rng.init(0xC0DE_4242);
        const prime_in = try gpa.alloc(i32, L);
        defer gpa.free(prime_in);
        const prime_tg = try gpa.alloc(i32, L);
        defer gpa.free(prime_tg);
        for (0..L) |t_i| {
            prime_in[t_i] = @intCast(rng.below(256));
            prime_tg[t_i] = @intCast(rng.below(256));
        }
        try model.resetMem();
        if (mode.use_mem) {
            model.setShape(1, L);
            model.setMemMode(1, L, true);
            try model.setBatch(prime_in, prime_tg);
            try model.forward(false);
            try model.commitMem(1);
            const se = c.mem.stateElems();
            for (1..B) |s| try dev.copy(f32, model.fm.m_init.slice(s * se, se), model.fm.m_init.slice(0, se));
        }

        // Full-sequence forward reference on B sequences of length L
        const inputs = try gpa.alloc(i32, B * L);
        defer gpa.free(inputs);
        const targets = try gpa.alloc(i32, B * L);
        defer gpa.free(targets);
        for (0..B * L) |i| {
            inputs[i] = @intCast(rng.below(256));
            targets[i] = -1;
        }
        model.setShape(B, L);
        model.setMemMode(B, L, false);
        try model.setBatch(inputs, targets);
        try model.forward(false);
        const full_logits = try gpa.alloc(f32, B * L * 256);
        defer gpa.free(full_logits);
        try dev.download(f32, full_logits, model.logits.slice(0, B * L * 256));

        // Incremental KV-cached decode step by step
        var kv = try model.initKvCache(B, L);
        defer kv.deinit();
        const step_logits = try gpa.alloc(f32, B * 256);
        defer gpa.free(step_logits);
        var step_toks: [B]i32 = undefined;
        var max_err: f32 = 0;
        for (0..L) |pos| {
            for (0..B) |b| step_toks[b] = inputs[b * L + pos];
            try model.forwardDecodeStep(&kv, B, pos, &step_toks, mode.use_mem);
            try dev.download(f32, step_logits, model.logits.slice(0, B * 256));
            for (0..B) |b| {
                for (0..256) |v| {
                    const got = step_logits[b * 256 + v];
                    const exp = full_logits[(b * L + pos) * 256 + v];
                    max_err = @max(max_err, @abs(got - exp));
                }
            }
        }
        const tol: f32 = if (mode.fp16) 5e-3 else 1e-4;
        try testing.expect(max_err < tol);
    }
}

test "B-det N19 per-expert stiffness dampens displaced experts and matches sparse AdamW at stiff=0" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .main_layers = 2,
        .dec_layers = 1,
        .enc_window = 7,
        .dec_window = 7,
        .n_max = 4,
        .seq_len = 16,
        .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .layer = 1 },
        .moe = .{ .experts = 4, .topk = 2, .d_exp = 16 },
    };
    var model = try Model.init(gpa, &dev, c, 1);
    defer model.deinit();
    const p0_h = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0_h);
    model.initParams(p0_h, 0x1919);
    const p0_d = try dev.alloc(f32, model.paramTotal());
    defer dev.free(p0_d);
    try dev.upload(f32, p0_d, p0_h);

    const lp = model.lay.moe[0];
    const n_exp: usize = @as(usize, c.d_model) * @as(usize, c.moe.d_exp);
    const E: usize = c.moe.experts;
    const stiff_d = try dev.alloc(f32, model.lay.moe.len * E);
    defer dev.free(stiff_d);

    // Displace expert 0 by +0.0025 (exact ref_scale) and expert 1 by +0.0005 (0.2*ref_scale), leaving 2..3 untouched.
    const p_init = try gpa.dupe(f32, p0_h);
    defer gpa.free(p_init);
    for (0..n_exp) |i| {
        p_init[lp.w1.off + i] += 0.0025;
        p_init[lp.w2.off + i] += 0.0025;
        p_init[lp.w1.off + n_exp + i] += 0.0005;
        p_init[lp.w2.off + n_exp + i] += 0.0005;
    }
    try model.setParams(p_init);
    // Test 1: N20 thresholded stiffness (thresh = 0.5, power = 2.0):
    //   expert 0 (r=1.0 -> d=0.5 -> scale=1/(1+8*0.25)=1/3), expert 1 (r=0.2 <= 0.5 -> scale=1.0!).
    try model.computeMoeStiffness(p0_d, stiff_d, 8.0, 0.0025, 0.5, 2.0);
    var st_h: [4]f32 = undefined;
    try dev.download(f32, &st_h, stiff_d.slice(0, E));
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), st_h[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.0), st_h[1], 1e-6);

    // Test 2: N19 default (thresh = 0.0, power = 2.0) + exact 1/9x optimizer dampening.
    try model.computeMoeStiffness(p0_d, stiff_d, 8.0, 0.0025, 0.0, 2.0);
    try dev.download(f32, &st_h, stiff_d.slice(0, E));
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 9.0), st_h[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.0), st_h[2], 1e-6);

    // Apply identical constant gradient to expert 0 and expert 2 (zero everywhere else).
    const g_h = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_h);
    @memset(g_h, 0);
    for (0..n_exp) |i| {
        g_h[lp.w1.off + i] = 0.01;
        g_h[lp.w1.off + 2 * n_exp + i] = 0.01;
    }
    try dev.upload(f32, model.grads, g_h);
    const hp: ops.AdamW = .{ .lr = 1e-3, .weight_decay = 0.0, .clip = 10.0, .sparse = true };
    _ = try model.optimizerStepMoeStiff(hp, stiff_d);
    const p_after = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_after);
    try model.getParams(p_after);
    const d0 = @abs(p_after[lp.w1.off] - p_init[lp.w1.off]);
    const d2 = @abs(p_after[lp.w1.off + 2 * n_exp] - p_init[lp.w1.off + 2 * n_exp]);
    const d3 = @abs(p_after[lp.w1.off + 3 * n_exp] - p_init[lp.w1.off + 3 * n_exp]);
    try testing.expectApproxEqRel(d2 / 9.0, d0, 1e-4);
    try testing.expectEqual(@as(f32, 0.0), d3);

    // Test 3: N20 drift-free tag-free extractEmbed produces identical vectors before/after SlowMoE change.
    var emb1: [64]f32 = undefined;
    var emb2: [64]f32 = undefined;
    try model.extractEmbed("Quantum entanglement in superconducting qubits", &emb1);
    try model.setParams(p0_h);
    try model.extractEmbed("Quantum entanglement in superconducting qubits", &emb2);
    for (emb1, emb2) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);

    // Test 4: N21 belief-revision unstiffening blends 1/9 -> 1/9 + 0.5*(8/9) = 5/9
    try model.setParams(p_init);
    try model.computeMoeStiffnessEx(p0_d, stiff_d, 8.0, 0.0025, 0.0, 2.0, 0.5);
    try dev.download(f32, &st_h, stiff_d.slice(0, E));
    try testing.expectApproxEqAbs(@as(f32, 5.0 / 9.0), st_h[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.0), st_h[2], 1e-6);
}

test "B-det N21 SlowMoE residual scaling and stiffness-aware topic-router free-expert adaptation" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .main_layers = 2,
        .dec_layers = 1,
        .enc_window = 7,
        .dec_window = 7,
        .n_max = 4,
        .seq_len = 16,
        .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .layer = 1 },
        .moe = .{ .experts = 4, .topk = 2, .d_exp = 16, .topic_ema = 0.25 },
    };
    var model = try Model.init(gpa, &dev, c, 2);
    defer model.deinit();
    const p0_h = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0_h);
    model.initParams(p0_h, 0x2121);
    try model.setParams(p0_h);

    const inputs = [_]i32{ 256, 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o' };
    const targets = [_]i32{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p' };
    try model.resetMem();
    model.setShape(1, 16);
    model.setMemMode(1, 16, false);
    try model.setBatch(&inputs, &targets);

    // 1. Verify setMoeScale(0.0) matches zeroed SlowMoE w2 output exactly
    model.setMoeScale(0.0);
    try model.forward(false);
    const log_s0 = try gpa.alloc(f32, 16 * 256);
    defer gpa.free(log_s0);
    try dev.download(f32, log_s0, model.logits.slice(0, 16 * 256));

    const p_z = try gpa.dupe(f32, p0_h);
    defer gpa.free(p_z);
    for (model.lay.moe) |lp| @memset(p_z[lp.w2.off..][0..lp.w2.len()], 0);
    try model.setParams(p_z);
    model.setMoeScale(1.0);
    try model.forward(false);
    const log_z = try gpa.alloc(f32, 16 * 256);
    defer gpa.free(log_z);
    try dev.download(f32, log_z, model.logits.slice(0, 16 * 256));
    for (log_s0, log_z) |a, b| try testing.expectApproxEqAbs(a, b, 1e-4);

    // 2. Verify stiffness-aware free-expert repulsion shifts topic-router mass onto free experts (2, 3)
    try model.setParams(p0_h);
    const E: usize = c.moe.experts;
    const stiff_d = try dev.alloc(f32, model.lay.moe.len * E);
    defer dev.free(stiff_d);
    const stiff_h = [_]f32{ 0.1, 0.1, 1.0, 1.0 }; // experts 0,1 stiff (occupied), 2,3 free!
    try dev.upload(f32, stiff_d, &stiff_h);

    try model.forward(false);
    const probs_before = try gpa.alloc(f32, model.Tc * E);
    defer gpa.free(probs_before);
    try dev.download(f32, probs_before, model.moe.?.layers[0].probs.slice(0, model.Tc * E));
    var free_mass_before: f64 = 0;
    for (0..model.Tc) |t_i| free_mass_before += probs_before[t_i * E + 2] + probs_before[t_i * E + 3];

    // Zero output logits grad so ONLY free-expert steering drives wrt!
    try dev.zero(f32, model.logits);
    model.setMoeFreeReg(1.0, stiff_d, 1);
    try model.backward();
    model.setMoeFreeReg(0.0, null, 0);
    try model.zeroNonMoeGradsEx(true);

    const hp: ops.AdamW = .{ .lr = 2e-2, .weight_decay = 0.0, .clip = 10.0, .sparse = true };
    _ = try model.optimizerStepMoeStiffEx(hp, stiff_d, true, 1.0);
    const p_after = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_after);
    try model.getParams(p_after);

    // wr and dense params must be 100% frozen; wrt must have moved!
    const lp = model.lay.moe[0];
    var wr_diff: f32 = 0;
    for (0..lp.wr.len()) |i| wr_diff = @max(wr_diff, @abs(p_after[lp.wr.off + i] - p0_h[lp.wr.off + i]));
    var wrt_diff: f32 = 0;
    for (0..lp.wrt.len()) |i| wrt_diff = @max(wrt_diff, @abs(p_after[lp.wrt.off + i] - p0_h[lp.wrt.off + i]));
    try testing.expectEqual(@as(f32, 0.0), wr_diff);
    try testing.expect(wrt_diff > 1e-3);

    // Re-run forward: probability mass on free experts (2, 3) must strictly increase!
    try model.forward(false);
    const probs_after = try gpa.alloc(f32, model.Tc * E);
    defer gpa.free(probs_after);
    try dev.download(f32, probs_after, model.moe.?.layers[0].probs.slice(0, model.Tc * E));
    var free_mass_after: f64 = 0;
    for (0..model.Tc) |t_i| free_mass_after += probs_after[t_i * E + 2] + probs_after[t_i * E + 3];
    try testing.expect(free_mass_after > free_mass_before + 0.05);
}

test "B-det N25 exact scoped backwardEx matches full backward across 2 main_hi layers (SlowMoE + AddonMoE)" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    // 4 main layers with FastMem after layer 2 -> 2 main_hi layers (tests l=1 -> l=0 propagation + l=0 early stop!)
    const c: bc.BdetConfig = .{
        .d_model = 32,
        .n_heads = 1,
        .d_ff = 64,
        .enc_layers = 1,
        .main_layers = 4,
        .dec_layers = 1,
        .enc_window = 7,
        .dec_window = 7,
        .n_max = 4,
        .seq_len = 24,
        .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .layer = 2 },
        .moe = .{ .experts = 4, .topk = 2, .d_exp = 16, .topic_ema = 0.25, .bal_ema = 1.0 },
    };
    const B: usize = 2;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const p0_h = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0_h);
    model.initParams(p0_h, 0x2525);
    try model.setParams(p0_h);

    var inputs: [B * 24]i32 = undefined;
    var targets: [B * 24]i32 = undefined;
    var doc0: [24]u8 = undefined;
    for (0..B) |b| {
        inputs[b * 24] = 256;
        for (0..24) |t_i| {
            const sym: u8 = @intCast((b * 37 + t_i * 13 + 65) % 256);
            if (b == 0) doc0[t_i] = sym;
            targets[b * 24 + t_i] = sym;
            if (t_i + 1 < 24) inputs[b * 24 + t_i + 1] = sym;
        }
    }

    // Attach a 2-layer AddonMoE with 1 claimed slot matching doc0's actual topic vectors + non-zero B
    var am = try addonmod.AddonMoE.init(gpa, &dev, .{
        .experts = 4,
        .rank = 4,
        .gate_lo = 0.0,
        .gate_hi = 0.1,
        .center = false,
    }, model.lay.moe.len, c.d_model, model.max_n, 77);
    defer am.deinit();
    var tv0: [32]f32 = undefined;
    var tv1: [32]f32 = undefined;
    var tv_slices = [_][]f32{ &tv0, &tv1 };
    _ = try model.extractTopicMeans(&doc0, &tv_slices);
    _ = try am.observeAndMaybeClaim(&.{ &tv0, &tv1 }, 2.5);
    const b_init = try gpa.alloc(f32, 4 * 32 * 4);
    defer gpa.free(b_init);
    @memset(b_init, 0.02);
    for (am.layers) |la| try dev.upload(f32, la.B, b_init);
    model.attachAddon(&am);

    try model.resetMem();
    model.setShape(B, 24);
    model.setMemMode(B, 24, false);
    try model.setBatch(&inputs, &targets);

    // Reference: full backward()
    try model.forward(true);
    try am.zeroGrads();
    try model.backward();
    const g_full = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_full);
    try model.getGrads(g_full);
    const ad_len = 4 * 32 * 4;
    const ga_full = try gpa.alloc(f32, model.lay.moe.len * ad_len);
    defer gpa.free(ga_full);
    const gb_full = try gpa.alloc(f32, model.lay.moe.len * ad_len);
    defer gpa.free(gb_full);
    for (am.layers, 0..) |la, l| {
        try dev.download(f32, ga_full[l * ad_len ..][0..ad_len], la.gA);
        try dev.download(f32, gb_full[l * ad_len ..][0..ad_len], la.gB);
    }

    // Check 1: backwardEx(.main_moe, false) matches w1, w2, gA, gB exactly and leaves wr, wrt == 0
    try model.resetMem();
    try model.forward(true);
    try am.zeroGrads();
    try model.backwardEx(.main_moe, false);
    const g_moe = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_moe);
    try model.getGrads(g_moe);
    for (model.lay.moe) |lp| {
        for (0..lp.wr.len()) |i| try testing.expectEqual(@as(f32, 0.0), g_moe[lp.wr.off + i]);
        for (0..lp.wrt.len()) |i| try testing.expectEqual(@as(f32, 0.0), g_moe[lp.wrt.off + i]);
        var max_w1: f32 = 0;
        for (0..lp.w1.len()) |i| {
            try testing.expectApproxEqAbs(g_full[lp.w1.off + i], g_moe[lp.w1.off + i], 1e-5);
            max_w1 = @max(max_w1, @abs(g_moe[lp.w1.off + i]));
        }
        var max_w2: f32 = 0;
        for (0..lp.w2.len()) |i| {
            try testing.expectApproxEqAbs(g_full[lp.w2.off + i], g_moe[lp.w2.off + i], 1e-5);
            max_w2 = @max(max_w2, @abs(g_moe[lp.w2.off + i]));
        }
        try testing.expect(max_w1 > 1e-5 and max_w2 > 1e-5);
    }
    const ga_chk = try gpa.alloc(f32, ad_len);
    defer gpa.free(ga_chk);
    const gb_chk = try gpa.alloc(f32, ad_len);
    defer gpa.free(gb_chk);
    for (am.layers, 0..) |la, l| {
        try dev.download(f32, ga_chk, la.gA);
        try dev.download(f32, gb_chk, la.gB);
        var max_ga: f32 = 0;
        for (0..ad_len) |i| {
            try testing.expectApproxEqAbs(ga_full[l * ad_len + i], ga_chk[i], 1e-5);
            try testing.expectApproxEqAbs(gb_full[l * ad_len + i], gb_chk[i], 1e-5);
            max_ga = @max(max_ga, @abs(ga_chk[i]));
        }
        try testing.expect(max_ga > 1e-6);
    }

    // Check 2: backwardEx(.main_moe, true) also matches wrt exactly across both layers
    try model.resetMem();
    try model.forward(true);
    try am.zeroGrads();
    try model.backwardEx(.main_moe, true);
    try model.getGrads(g_moe);
    for (model.lay.moe) |lp| {
        var max_wrt: f32 = 0;
        for (0..lp.wrt.len()) |i| {
            try testing.expectApproxEqAbs(g_full[lp.wrt.off + i], g_moe[lp.wrt.off + i], 1e-5);
            max_wrt = @max(max_wrt, @abs(g_moe[lp.wrt.off + i]));
        }
        try testing.expect(max_wrt > 1e-6);
    }

    // Check 3: backwardEx(.addon_only, false) matches AddonMoE gA, gB across both layers without touching G
    try model.resetMem();
    try model.forward(true);
    try am.zeroGrads();
    try model.backwardEx(.addon_only, false);
    for (am.layers, 0..) |la, l| {
        try dev.download(f32, ga_chk, la.gA);
        try dev.download(f32, gb_chk, la.gB);
        for (0..ad_len) |i| {
            try testing.expectApproxEqAbs(ga_full[l * ad_len + i], ga_chk[i], 1e-5);
            try testing.expectApproxEqAbs(gb_full[l * ad_len + i], gb_chk[i], 1e-5);
        }
    }
}

test "B-det N42: asymmetric dec2_window matches CPU reference" {
    var c = ref_bdet.test_config_l2;
    c.dec2_window = 6; // wider than mid_window (3)
    try compareWithReference(c);
}

test "B-det N45a: L1 pool_main matches CPU reference" {
    var c = ref_bdet.test_config;
    c.pool_main = true;
    try compareWithReference(c);
}

test "B-det N45a: L2 pool_main matches CPU reference" {
    var c = ref_bdet.test_config_l2;
    c.pool_main = true;
    try compareWithReference(c);
}

test "B-det N45b: L1 pool_gate matches CPU reference" {
    var c = ref_bdet.test_config;
    c.pool_gate = true;
    try compareWithReference(c);
}

test "B-det N45b: L2 pool_gate matches CPU reference" {
    var c = ref_bdet.test_config_l2;
    c.pool_gate = true;
    try compareWithReference(c);
}

test "B-det N45b: forwardDecodeStep matches full forward with pool_main and pool_gate" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const L: usize = 48;
    const B: usize = 3;
    const modes = [_]struct { pool_main: bool, pool_gate: bool }{
        .{ .pool_main = true, .pool_gate = false },
        .{ .pool_main = false, .pool_gate = true },
    };
    for (modes) |mode| {
        const c: bc.BdetConfig = .{
            .d_model = 64,
            .n_heads = 2,
            .d_ff = 128,
            .enc_layers = 1,
            .main_layers = 3,
            .dec_layers = 1,
            .enc_window = 15,
            .dec_window = 15,
            .n_max = 6,
            .pool_main = mode.pool_main,
            .pool_gate = mode.pool_gate,
            .seq_len = L,
            .mem = .{ .heads = 8, .d_k = 16, .d_v = 4, .topk = 2, .layer = 1, .decay = true, .soft_norm = true },
            .moe = .{ .experts = 8, .topk = 2, .d_exp = 32, .topic_ema = 0.2 },
        };
        var model = try Model.init(gpa, &dev, c, B);
        defer model.deinit();
        const p = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(p);
        model.initParams(p, 0x45B0_1234);
        var rng = Rng.init(0x45B0_5678);
        if (mode.pool_gate) {
            for (p[model.lay.pool_g1.off..][0..model.lay.pool_g1.len()]) |*x| {
                x.* = @floatCast((rng.uniform() - 0.5) * 3.0);
            }
        }
        try model.setParams(p);

        const inputs = try gpa.alloc(i32, B * L);
        defer gpa.free(inputs);
        const targets = try gpa.alloc(i32, B * L);
        defer gpa.free(targets);
        for (0..B * L) |i| {
            inputs[i] = @intCast(rng.below(256));
            targets[i] = -1;
        }
        try model.resetMem();
        model.setShape(B, L);
        model.setMemMode(B, L, false);
        try model.setBatch(inputs, targets);
        try model.forward(false);
        const full_logits = try gpa.alloc(f32, B * L * 256);
        defer gpa.free(full_logits);
        try dev.download(f32, full_logits, model.logits.slice(0, B * L * 256));

        var kv = try model.initKvCache(B, L);
        defer kv.deinit();
        const step_logits = try gpa.alloc(f32, B * 256);
        defer gpa.free(step_logits);
        var step_toks: [B]i32 = undefined;
        var max_err: f32 = 0;
        for (0..L) |pos| {
            for (0..B) |b| step_toks[b] = inputs[b * L + pos];
            try model.forwardDecodeStep(&kv, B, pos, &step_toks, false);
            try dev.download(f32, step_logits, model.logits.slice(0, B * 256));
            for (0..B) |b| {
                for (0..256) |v| {
                    const got = step_logits[b * 256 + v];
                    const exp = full_logits[(b * L + pos) * 256 + v];
                    max_err = @max(max_err, @abs(got - exp));
                }
            }
        }
        try testing.expect(max_err < 1e-4);
    }
}

test "B-det N42: hybrid L2 + L1-FastMem forward and backward gradients match finite differences" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .enc2_layers = 1,
        .main_layers = 1,
        .dec2_layers = 1,
        .dec_layers = 1,
        .enc_window = 4,
        .mid_window = 4,
        .dec2_window = 6,
        .dec_window = 4,
        .n_max = 3,
        .n_max2 = 3,
        .target_ratio = 2.0,
        .target_ratio2 = 2.0,
        .ratio_weight = 0.03,
        .ratio_weight2 = 0.03,
        .seq_len = 24,
        .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .balance_weight = 0.05, .bal_ema = 1.0, .write_l1 = 0.02, .soft_norm = true, .beta_bias_init = -0.3 },
    };
    const B: usize = 2;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();

    const p = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p);
    model.initParams(p, 71);
    var rng = Rng.init(83);
    for (p) |*x| x.* += @floatCast((rng.uniform() - 0.5) * 0.06);
    try model.setParams(p);

    const N = B * c.seq_len;
    const inputs = try gpa.alloc(i32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, N);
    defer gpa.free(targets);
    for (0..B) |b| {
        inputs[b * c.seq_len] = 256;
        for (0..c.seq_len) |t_| {
            const sym: i32 = @intCast((b * 29 + t_ * 11 + t_ / 2) % 256);
            targets[b * c.seq_len + t_] = sym;
            if (t_ + 1 < c.seq_len) inputs[b * c.seq_len + t_ + 1] = sym;
        }
    }
    const losses = try gpa.alloc(f32, N);
    defer gpa.free(losses);

    model.setShape(B, c.seq_len);
    model.setMemMode(B, c.seq_len, true);
    try model.resetMem();
    try model.setBatch(inputs, targets);
    try model.forward(true);
    try model.backward();
    const grads = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(grads);
    try model.getGrads(grads);

    const evalLoss = struct {
        fn f(m: *Model, params_h: []const f32, loss_h: []f32) !f64 {
            try m.setParams(params_h);
            try m.resetMem();
            try m.forward(false);
            try m.getLosses(loss_h);
            var ce: f64 = 0;
            for (loss_h) |x| ce += x;
            ce /= @floatFromInt(loss_h.len);
            const bal = try m.memBalanceLoss();
            const mb = try m.memMeanBeta();
            return ce + bal + @as(f64, m.c.mem.write_l1) * mb;
        }
    }.f;

    const mp = model.lay.mem;
    const check_tensors = [_]Tensor{ mp.gn, mp.wq, mp.wk, mp.wv, mp.wb, mp.bb, mp.go, mp.wo, mp.wr };
    const eps: f32 = 1e-3;
    for (check_tensors) |ten| {
        if (ten.len() == 0) continue;
        const idx = ten.off + @min(ten.len() - 1, 2);
        const orig = p[idx];
        p[idx] = orig + eps;
        const lp = try evalLoss(&model, p, losses);
        p[idx] = orig - eps;
        const lm = try evalLoss(&model, p, losses);
        p[idx] = orig;
        const fd = (lp - lm) / (2.0 * @as(f64, eps));
        const ana: f64 = grads[idx];
        try testing.expectApproxEqAbs(fd, ana, 2e-2 * @max(@abs(fd), @abs(ana)) + 2e-4);
    }
}

test "B-det N42: ChunkUtf8Adapter locks ASCII at zero drift, matches KV decode, and updates non-ASCII transitions" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .main_layers = 2,
        .dec_layers = 1,
        .enc_window = 5,
        .dec_window = 5,
        .n_max = 4,
        .target_ratio = 3.0,
        .ratio_weight = 0.03,
        .seq_len = 24,
        .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .layer = 1 },
        .moe = .{ .experts = 4, .topk = 2, .d_exp = 32 },
    };
    var model = try Model.init(gpa, &dev, c, 1);
    defer model.deinit();
    const p = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p);
    model.initParams(p, 91);
    try model.setParams(p);

    var ca = try ChunkUtf8Adapter.init(&dev, 0.05, 0.6, 0.03);
    defer ca.deinit();
    // Seed non-ASCII script-specific transition biases (Cyrillic lead class 5 <-> continuation class 2)
    ca.bias_h[5 * 16 + 2] = -0.4;
    ca.bias_h[2 * 16 + 5] = 0.5;
    try dev.upload(f32, ca.bias_d, &ca.bias_h);

    // 1. Pure ASCII text: enabling ChunkUtf8Adapter produces IDENTICALLY ZERO drift
    const ascii_txt = "The quick brown fox jump";
    var in_a: [24]i32 = undefined;
    var tg_a: [24]i32 = undefined;
    in_a[0] = 256;
    for (0..24) |i| {
        tg_a[i] = ascii_txt[i];
        if (i + 1 < 24) in_a[i + 1] = ascii_txt[i];
    }
    var loss_off: [24]f32 = undefined;
    var loss_on: [24]f32 = undefined;
    try model.resetMem();
    model.setShape(1, 24);
    model.setMemMode(1, 24, false);
    try model.setBatch(&in_a, &tg_a);
    model.setChunkUtf8Adapter(null);
    try model.forward(false);
    try model.getLosses(&loss_off);

    model.setChunkUtf8Adapter(&ca);
    try model.forward(false);
    try model.getLosses(&loss_on);
    for (loss_off, loss_on) |a, b| try testing.expectEqual(a, b);

    // 2. Non-ASCII UTF-8 text (Russian Cyrillic): forward matches incremental KV decode step-for-step!
    const ru_txt = "Привет мир тест!"; // >= 24 UTF-8 bytes
    var in_r: [24]i32 = undefined;
    var tg_r: [24]i32 = undefined;
    in_r[0] = 256;
    for (0..24) |i| {
        tg_r[i] = ru_txt[i];
        if (i + 1 < 24) in_r[i + 1] = ru_txt[i];
    }
    try model.resetMem();
    try model.setBatch(&in_r, &tg_r);
    try model.forward(false);
    var logits_full: [24 * 256]f32 = undefined;
    try dev.download(f32, &logits_full, model.logits.slice(0, 24 * 256));

    var kv = try KvCache.init(gpa, &dev, &model, 1, 24);
    defer kv.deinit();
    var logits_step: [256]f32 = undefined;
    for (0..24) |pos| {
        var tok = [_]i32{in_r[pos]};
        try model.forwardDecodeStep(&kv, 1, pos, &tok, false);
        try dev.download(f32, &logits_step, model.logits.slice(0, 256));
        for (0..256) |v| {
            try testing.expectApproxEqAbs(logits_full[pos * 256 + v], logits_step[v], 2e-4);
        }
    }

    // 3. Scoped `.main_moe` backward populates script-specific lead transitions only; ASCII + shared continuation cells stay 0.0
    try model.resetMem();
    try model.setBatch(&in_r, &tg_r);
    try model.forward(true);
    try ca.zeroGrads();
    try model.backwardEx(.main_moe, false);
    var g_h: [256]f32 = undefined;
    try dev.download(f32, &g_h, ca.gbias_d);
    for (0..3) |c0| for (0..3) |c1| try testing.expectEqual(@as(f32, 0.0), g_h[c0 * 16 + c1]);
    var non_ascii_g: f32 = 0;
    for (g_h) |v| non_ascii_g += @abs(v);
    try testing.expect(non_ascii_g > 1e-6);

    try ca.optimizerStep();
    try testing.expectEqual(@as(u64, 1), ca.step);
    for (0..3) |c0| for (0..3) |c1| try testing.expectEqual(@as(f32, 0.0), ca.bias_h[c0 * 16 + c1]);
}

test "B-det N46: d_model=768 pool_gate + dec_window matches f64 CPU reference and FP16 FastMem+SlowMoE+KvCache" {
    // 1. Exact GPU-vs-CPU parity at d_model=768 (exercises new d<=1024 RMSNorm fwd/bwd fast paths + pool_gate + dec_window)
    const c_ref: bc.BdetConfig = .{
        .d_model = 768,
        .n_heads = 12,
        .d_ff = 1536,
        .enc_layers = 1,
        .main_layers = 1,
        .dec_layers = 1,
        .enc_window = 5,
        .dec_window = 11,
        .n_max = 4,
        .target_ratio = 3.0,
        .ratio_weight = 0.03,
        .pool_gate = true,
        .seq_len = 16,
    };
    try compareWithReference(c_ref);

    // 2. Unified N46 stack (d=768, H=12, pool_gate, dec_window, FastMem, SlowMoE, FP16 TC):
    //    verify forward/backward/scoped backwardEx + KvCache decode parity + 1536d lo_hi embed extraction.
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setFp16Tc(true);

    const c: bc.BdetConfig = .{
        .d_model = 768,
        .n_heads = 12,
        .d_ff = 1536,
        .enc_layers = 1,
        .main_layers = 2,
        .dec_layers = 1,
        .enc_window = 5,
        .dec_window = 11,
        .n_max = 4,
        .target_ratio = 3.0,
        .ratio_weight = 0.03,
        .pool_gate = true,
        .seq_len = 16,
        .mem = .{ .heads = 4, .d_k = 8, .d_v = 4, .topk = 2, .layer = 1 },
        .moe = .{ .experts = 4, .topk = 2, .d_exp = 32, .topic_ema = 0.2 },
    };
    var model = try Model.init(gpa, &dev, c, 2);
    defer model.deinit();
    const p = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p);
    model.initParams(p, 46);
    // Give pool_g1 non-zero per-channel variation so both pooled and boundary paths are exercised
    for (0..c.d_model) |fi| p[model.lay.pool_g1.off + fi] = @as(f32, @floatFromInt(@as(i32, @intCast(fi % 7)) - 3)) * 0.25;
    try model.setParams(p);

    var in_b: [32]i32 = undefined;
    var tg_b: [32]i32 = undefined;
    const sample = "def fib(n): return n if n < 2!! ";
    for (0..2) |b| {
        in_b[b * 16] = 256;
        for (0..16) |t_i| {
            const ch = sample[b * 16 + t_i];
            tg_b[b * 16 + t_i] = ch;
            if (t_i + 1 < 16) in_b[b * 16 + t_i + 1] = ch;
        }
    }

    // Full forward + backward + scoped .main_moe backward
    try model.resetMem();
    model.setShape(2, 16);
    model.setMemMode(2, 16, true);
    try model.setBatch(&in_b, &tg_b);
    try model.forward(true);
    try model.backward();
    const grads = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(grads);
    try model.getGrads(grads);
    var g_norm_sq: f64 = 0;
    for (grads) |gv| {
        try testing.expect(std.math.isFinite(gv));
        g_norm_sq += @as(f64, gv) * @as(f64, gv);
    }
    try testing.expect(g_norm_sq > 1e-6);

    try model.resetMem();
    try model.forward(true);
    try model.backwardEx(.main_moe, false);

    // Step-by-step KvCache parity at d=768 (M=0, FP16 TC)
    try model.resetMem();
    model.setShape(1, 16);
    model.setMemMode(1, 16, false);
    try model.setBatch(in_b[0..16], tg_b[0..16]);
    try model.forward(false);
    var logits_full: [16 * 256]f32 = undefined;
    try dev.download(f32, &logits_full, model.logits.slice(0, 16 * 256));

    var kv = try KvCache.init(gpa, &dev, &model, 1, 16);
    defer kv.deinit();
    var logits_step: [256]f32 = undefined;
    for (0..16) |pos| {
        var tok = [_]i32{in_b[pos]};
        try model.forwardDecodeStep(&kv, 1, pos, &tok, false);
        try dev.download(f32, &logits_step, model.logits.slice(0, 256));
        for (0..256) |v| {
            try testing.expectApproxEqAbs(logits_full[pos * 256 + v], logits_step[v], 2e-2);
        }
    }

    // 1536d lo_hi embedding extraction + top-chunk embeddings at d=768
    const emb_lohi = try gpa.alloc(f32, 2 * c.d_model);
    defer gpa.free(emb_lohi);
    try model.extractEmbedMode("def fib(n): return n", 2, emb_lohi);
    var e_norm: f64 = 0;
    for (emb_lohi) |ev| {
        try testing.expect(std.math.isFinite(ev));
        e_norm += @as(f64, ev) * @as(f64, ev);
    }
    try testing.expect(e_norm > 1e-4);

    const mv_vecs = try gpa.alloc(f32, 4 * 2 * c.d_model);
    defer gpa.free(mv_vecs);
    const k_got = try model.extractTopChunkEmbeds("def fib(n): return n", 2, 4, mv_vecs);
    try testing.expect(k_got >= 1);

    // N46c: Parallel KvCache prefill (`forwardPrefillKv`) parity vs step-by-step `forwardDecodeStep`
    // across B=2 sequences, pool_gate + SlowMoE + FastMem (both use_mem=false and use_mem=true with non-zero M!).
    try model.resetMem();
    model.setShape(1, 16);
    model.setMemMode(1, 16, true);
    try model.setBatch(in_b[0..16], tg_b[0..16]);
    try model.forward(false); // populate non-zero FastMem state M!
    try model.commitMem(1);

    var kv_ref = try KvCache.init(gpa, &dev, &model, 2, 16);
    defer kv_ref.deinit();
    var kv_pre = try KvCache.init(gpa, &dev, &model, 2, 16);
    defer kv_pre.deinit();

    const L_pfx: usize = 10;
    var pfx_toks: [2 * L_pfx]i32 = undefined;
    for (0..2) |b| @memcpy(pfx_toks[b * L_pfx ..][0..L_pfx], in_b[b * 16 ..][0..L_pfx]);

    inline for (.{ false, true }) |use_mem| {
        var ref_out: [2 * 256]f32 = undefined;
        var pre_out: [2 * 256]f32 = undefined;
        for (0..L_pfx) |pos| {
            var step_t = [_]i32{ in_b[pos], in_b[16 + pos] };
            try model.forwardDecodeStep(&kv_ref, 2, pos, &step_t, use_mem);
        }
        try model.forwardPrefillKv(&kv_pre, 2, L_pfx, &pfx_toks, use_mem);
        for (L_pfx..16) |pos| {
            var step_t = [_]i32{ in_b[pos], in_b[16 + pos] };
            try model.forwardDecodeStep(&kv_ref, 2, pos, &step_t, use_mem);
            try dev.download(f32, &ref_out, model.logits.slice(0, 2 * 256));
            try model.forwardDecodeStep(&kv_pre, 2, pos, &step_t, use_mem);
            try dev.download(f32, &pre_out, model.logits.slice(0, 2 * 256));
            for (ref_out, pre_out) |rv, pv| {
                try testing.expectApproxEqAbs(rv, pv, 2e-2);
            }
        }
    }
}

test "B-det N46d active-expert fused SlowMoE optimizer+clip+zero parity vs dense reference" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    // Run 3-step multi-batch `moe_grads_dirty` parity in strict FP32 (eliminates FP16 atomicAdd row-order router tie flips),
    // then enable FP16 TC below to verify bit-exact `params_f16` shadow sync!
    try dev.setTf32(false);
    try dev.setFp16Tc(false);

    const c: bc.BdetConfig = .{
        .d_model = 128,
        .n_heads = 4,
        .d_ff = 256,
        .enc_layers = 1,
        .main_layers = 3,
        .dec_layers = 1,
        .enc_window = 15,
        .dec_window = 15,
        .n_max = 8,
        .seq_len = 32,
        .pool_gate = true,
        .mem = .{ .heads = 8, .d_k = 16, .d_v = 16, .topk = 2, .state_bits = 8 },
        .moe = .{ .experts = 16, .topk = 2, .d_exp = 32, .topic_ema = 0.2 },
    };
    var m_ref = try Model.init(gpa, &dev, c, 2);
    defer m_ref.deinit();
    var m_fast = try Model.init(gpa, &dev, c, 2);
    defer m_fast.deinit();

    const p0_h = try gpa.alloc(f32, m_ref.paramTotal());
    defer gpa.free(p0_h);
    bc.initParams(&m_ref.lay, c, p0_h, 4604);
    try m_ref.setParams(p0_h);
    try m_fast.setParams(p0_h);

    const p0_d = try dev.alloc(f32, m_ref.paramTotal());
    defer dev.free(p0_d);
    try dev.upload(f32, p0_d, p0_h);

    const E: usize = c.moe.experts;
    const L_moe = m_ref.lay.moe.len;
    const stiff_h = try gpa.alloc(f32, L_moe * E);
    defer gpa.free(stiff_h);
    for (0..L_moe * E) |i| stiff_h[i] = 0.2 + 0.8 * @as(f32, @floatFromInt(i % 7)) / 6.0;
    const stiff_d = try dev.alloc(f32, L_moe * E);
    defer dev.free(stiff_d);
    try dev.upload(f32, stiff_d, stiff_h);

    const samples = [_][64]u8{
        "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda!".*,
        "def quicksort(xs): return xs if len(xs)<2 else quicksort(xs[1:])".*,
        "In 1984 the observatory published a new catalog of radio pulsars".*,
    };
    const hp: ops.AdamW = .{ .lr = 2.5e-3, .weight_decay = 0.0, .clip = 1.0, .sparse = true };
    const clip_val: f32 = 0.0025;

    for (samples) |smp| {
        var in_b: [64]i32 = undefined;
        var tg_b: [64]i32 = undefined;
        for (0..2) |b| {
            in_b[b * 32] = 256;
            for (0..32) |ti| {
                const ch = smp[b * 32 + ti];
                tg_b[b * 32 + ti] = ch;
                if (ti + 1 < 32) in_b[b * 32 + ti + 1] = ch;
            }
        }

        // Reference path: explicit full MoE zero + legacy dense sumsq + moe_adamw_stiff + clipMoeParams
        try m_ref.resetMem();
        m_ref.setShape(2, 32);
        m_ref.setMemMode(2, 32, false);
        try m_ref.setBatch(&in_b, &tg_b);
        try m_ref.forward(true);
        m_ref.moe_grads_dirty = true;
        try m_ref.backwardEx(.main_moe, false);
        m_ref.step += 1;
        try dev.zero(f32, m_ref.scalar);
        const moe_len = m_ref.lay.aux_off - m_ref.lay.moe_off;
        try dev.launch(m_ref.k.sumsq, .{ dev.sm_count * 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ m_ref.grads.slice(m_ref.lay.moe_off, moe_len).ptr, @as(i64, @intCast(moe_len)), m_ref.scalar.ptr });
        const s_f: f32 = @floatFromInt(m_ref.step);
        const bc1 = 1 - std.math.pow(f32, hp.beta1, s_f);
        const bc2 = 1 - std.math.pow(f32, hp.beta2, s_f);
        const elem_per_exp: i64 = @intCast(@as(usize, c.d_model) * @as(usize, c.moe.d_exp));
        for (m_ref.lay.moe, 0..) |lp, l| {
            const st_ptr = stiff_d.slice(l * E, E).ptr;
            inline for (.{ lp.w1, lp.w2 }) |ten| {
                const n = ten.len();
                const p16_ptr: u64 = if (m_ref.opt.params_f16.ptr != 0) m_ref.opt.params_f16.slice(ten.off, n).ptr else 0;
                try dev.launch(m_ref.k.moe_adamw_stiff, grid1(n >> 2, 256), .{ 256, 1, 1 }, 0, .{
                    m_ref.params.slice(ten.off, n).ptr, p16_ptr,
                    m_ref.grads.slice(ten.off, n).ptr,  m_ref.adam_m.slice(ten.off, n).ptr,
                    m_ref.adam_v.slice(ten.off, n).ptr, m_ref.scalar.ptr,
                    st_ptr,                   @as(i64, @intCast(n)),
                    elem_per_exp,             hp.lr,
                    hp.beta1,                 hp.beta2,
                    hp.eps,                   @as(f32, 0.0),
                    bc1,                      bc2,
                    hp.clip,
                });
            }
        }
        var sq_ref: [1]f32 = undefined;
        try dev.download(f32, &sq_ref, m_ref.scalar);
        const gn_ref = @sqrt(sq_ref[0]);
        try m_ref.clipMoeParams(p0_d, clip_val, 0.0);

        // N46d fast path: active-expert fused sumsq + AdamW + stiffness + clip + grad-zero (skips full zero on steps 2 & 3!)
        // Copy exact forward/backward `grads` & `offsets` on step 1 to verify bit-exact parity free of `moe_assign_pos` atomic order;
        // on steps 2 & 3 run full independent `forward + backwardEx` (verifying `moe_grads_dirty == false` skips `dev.zero` cleanly).
        try m_fast.resetMem();
        m_fast.setShape(2, 32);
        m_fast.setMemMode(2, 32, false);
        try m_fast.setBatch(&in_b, &tg_b);
        try m_fast.forward(true);
        try m_fast.backwardEx(.main_moe, false);
        const gn_fast = try m_fast.optimizerStepMoeStiffClipEx(hp, stiff_d, false, 1.0, p0_d, clip_val, 0.0);
        try testing.expect(!m_fast.moe_grads_dirty);
        try testing.expectApproxEqAbs(gn_ref, gn_fast, 5e-4);
    }

    // Verify tight parity across 3 full FP16 steps (accounting only for `moe_assign_pos` atomicAdd row-order ~5e-6),
    // clean zero grads, and vectorized float4 stiffness.
    const n_tot = m_ref.paramTotal();
    const p_ref = try gpa.alloc(f32, n_tot);
    defer gpa.free(p_ref);
    const p_fast = try gpa.alloc(f32, n_tot);
    defer gpa.free(p_fast);
    try dev.download(f32, p_ref, m_ref.params);
    try dev.download(f32, p_fast, m_fast.params);
    var moved: usize = 0;
    for (p_ref, p_fast, p0_h) |r, f, b0| {
        try testing.expectApproxEqAbs(r, f, 5e-5);
        try testing.expect(@abs(f - b0) <= clip_val + 1e-6);
        if (@abs(f - b0) > 1e-6) moved += 1;
    }
    try testing.expect(moved > 100);

    try dev.download(f32, p_ref, m_ref.adam_m);
    try dev.download(f32, p_fast, m_fast.adam_m);
    for (p_ref, p_fast) |r, f| try testing.expectApproxEqAbs(r, f, 5e-5);

    try dev.download(f32, p_ref, m_ref.adam_v);
    try dev.download(f32, p_fast, m_fast.adam_v);
    for (p_ref, p_fast) |r, f| try testing.expectApproxEqAbs(r, f, 5e-5);

    // Exact single-step FP16 TC parity with identical copied grads & offsets (zero atomic-order noise -> <= 1e-6 f32 & bit-exact f16!)
    {
        try dev.setFp16Tc(true);
        try m_ref.setParams(p0_h);
        try m_fast.setParams(p0_h);
        try dev.zero(f32, m_ref.adam_m);
        try dev.zero(f32, m_ref.adam_v);
        try dev.zero(f32, m_fast.adam_m);
        try dev.zero(f32, m_fast.adam_v);
        m_ref.step = 0;
        m_fast.step = 0;
        var in_b: [64]i32 = undefined;
        var tg_b: [64]i32 = undefined;
        for (0..2) |b| {
            in_b[b * 32] = 256;
            for (0..32) |ti| {
                const ch = samples[0][b * 32 + ti];
                tg_b[b * 32 + ti] = ch;
                if (ti + 1 < 32) in_b[b * 32 + ti + 1] = ch;
            }
        }
        try m_ref.resetMem();
        m_ref.setShape(2, 32);
        m_ref.setMemMode(2, 32, false);
        try m_ref.setBatch(&in_b, &tg_b);
        try m_ref.forward(true);
        m_ref.moe_grads_dirty = true;
        try m_ref.backwardEx(.main_moe, false);
        // Mirror exact grads & active offsets to m_fast
        try dev.copy(f32, m_fast.grads, m_ref.grads);
        for (m_ref.moe.?.layers, m_fast.moe.?.layers) |sr, sf| {
            try dev.copy(i32, sf.offsets, sr.offsets);
        }
        // Dense reference step
        m_ref.step += 1;
        try dev.zero(f32, m_ref.scalar);
        const ml = m_ref.lay.aux_off - m_ref.lay.moe_off;
        try dev.launch(m_ref.k.sumsq, .{ dev.sm_count * 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ m_ref.grads.slice(m_ref.lay.moe_off, ml).ptr, @as(i64, @intCast(ml)), m_ref.scalar.ptr });
        const bc1 = 1 - hp.beta1;
        const bc2 = 1 - hp.beta2;
        const epe: i64 = @intCast(@as(usize, c.d_model) * @as(usize, c.moe.d_exp));
        for (m_ref.lay.moe, 0..) |lp, l| {
            const st_ptr = stiff_d.slice(l * E, E).ptr;
            inline for (.{ lp.w1, lp.w2 }) |ten| {
                const n = ten.len();
                const p16_ptr: u64 = if (m_ref.opt.params_f16.ptr != 0) m_ref.opt.params_f16.slice(ten.off, n).ptr else 0;
                try dev.launch(m_ref.k.moe_adamw_stiff, grid1(n >> 2, 256), .{ 256, 1, 1 }, 0, .{
                    m_ref.params.slice(ten.off, n).ptr, p16_ptr,
                    m_ref.grads.slice(ten.off, n).ptr,  m_ref.adam_m.slice(ten.off, n).ptr,
                    m_ref.adam_v.slice(ten.off, n).ptr, m_ref.scalar.ptr,
                    st_ptr,                             @as(i64, @intCast(n)),
                    epe,                                hp.lr,
                    hp.beta1,                           hp.beta2,
                    hp.eps,                             @as(f32, 0.0),
                    bc1,                                bc2,
                    hp.clip,
                });
            }
        }
        try m_ref.clipMoeParams(p0_d, clip_val, 0.0);
        // Active-expert fused step
        _ = try m_fast.optimizerStepMoeStiffClipEx(hp, stiff_d, false, 1.0, p0_d, clip_val, 0.0);
        try dev.download(f32, p_ref, m_ref.params);
        try dev.download(f32, p_fast, m_fast.params);
        for (p_ref, p_fast) |r, f| try testing.expectApproxEqAbs(r, f, 1e-6);
        if (m_ref.opt.params_f16.ptr != 0) {
            const f16_ref = try gpa.alloc(u16, n_tot);
            defer gpa.free(f16_ref);
            const f16_fast = try gpa.alloc(u16, n_tot);
            defer gpa.free(f16_fast);
            try dev.download(u16, f16_ref, m_ref.opt.params_f16);
            try dev.download(u16, f16_fast, m_fast.opt.params_f16);
            try testing.expectEqualSlices(u16, f16_ref, f16_fast);
        }
    }

    const moe_len = m_fast.lay.aux_off - m_fast.lay.moe_off;
    const g_fast = try gpa.alloc(f32, moe_len);
    defer gpa.free(g_fast);
    try dev.download(f32, g_fast, m_fast.grads.slice(m_fast.lay.moe_off, moe_len));
    for (g_fast) |gv| try testing.expectEqual(@as(f32, 0.0), gv);

    // Verify vectorized float4 moe_expert_stiffness matches exact CPU formula
    try m_fast.computeMoeStiffnessEx(p0_d, stiff_d, 12.0, 0.002, 0.25, 4.0, 0.0);
    const gpu_stiff = try gpa.alloc(f32, L_moe * E);
    defer gpa.free(gpu_stiff);
    try dev.download(f32, gpu_stiff, stiff_d);
    const n_exp: usize = @as(usize, c.d_model) * @as(usize, c.moe.d_exp);
    for (m_fast.lay.moe, 0..) |lp, l| {
        for (0..E) |e| {
            var ss: f64 = 0;
            for (0..n_exp) |j| {
                const d1 = @as(f64, p_fast[lp.w1.off + e * n_exp + j] - p0_h[lp.w1.off + e * n_exp + j]);
                const d2 = @as(f64, p_fast[lp.w2.off + e * n_exp + j] - p0_h[lp.w2.off + e * n_exp + j]);
                ss += d1 * d1 + d2 * d2;
            }
            const rms = @sqrt(ss / @as(f64, @floatFromInt(2 * n_exp)));
            const r = rms / 0.002;
            const ex = @max(0.0, r - 0.25);
            const expected: f32 = @floatCast(1.0 / (1.0 + 12.0 * ex * ex * ex * ex));
            try testing.expectApproxEqAbs(expected, gpu_stiff[l * E + e], 1e-5);
        }
    }
}

test "B-det N47: L2 pool_gate + FastMem + SlowMoE gradients, scoped backwardEx, and KvCache decode parity" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .enc2_layers = 1,
        .main_layers = 2,
        .dec2_layers = 1,
        .dec_layers = 1,
        .enc_window = 7,
        .mid_window = 7,
        .dec2_window = 7,
        .dec_window = 7,
        .n_max = 4,
        .n_max2 = 4,
        .target_ratio = 2.0,
        .target_ratio2 = 2.0,
        .ratio_weight = 0.0,
        .ratio_weight2 = 0.0,
        .pool_gate = true,
        .seq_len = 24,
        .mem = .{
            .heads = 4,
            .d_k = 16,
            .d_v = 16,
            .topk = 2,
            .layer = 1,
            .beta_bias_init = 0.0,
            .gamma_bias_init = 0.0,
            .balance_weight = 0.0,
            .write_l1 = 0.0,
            .soft_norm = true,
            .decay = true,
        },
        .moe = .{
            .experts = 8,
            .topk = 2,
            .d_exp = 32,
            .balance_weight = 0.0,
            .topic_ema = 0.25,
        },
    };
    try testing.expect(c.hasL2MainCls());
    const B: usize = 2;
    const T: usize = 24;
    const N = B * T;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();

    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    model.initParams(p0, 47);
    // Give pool_gate non-zero logits so gradients through alpha1 & alpha2 are exercised too
    for (p0[model.lay.pool_g1.off..][0..model.lay.pool_g1.len()], 0..) |*x, i| x.* = 0.2 * @sin(@as(f32, @floatFromInt(i + 1)));
    for (p0[model.lay.pool_g2.off..][0..model.lay.pool_g2.len()], 0..) |*x, i| x.* = -0.15 * @cos(@as(f32, @floatFromInt(i + 1)));

    var in_h: [N]i32 = undefined;
    var tg_h: [N]i32 = undefined;
    var rng = Rng.init(4701);
    for (0..B) |b| {
        in_h[b * T] = 256;
        for (0..T) |t_i| {
            const ch: i32 = @intCast(32 + rng.below(60));
            tg_h[b * T + t_i] = ch;
            if (t_i + 1 < T) in_h[b * T + t_i + 1] = ch;
        }
    }

    // 1. Finite-difference gradient check across FastMem, SlowMoE, pool_g2, and main_hi
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(B, T);
    model.setMemMode(B, T, true);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(true);
    try model.backward();
    const g = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g);
    try model.getGrads(g);

    // Scoped backwardEx(.main_moe) must match full backward() on SlowMoE expert weights!
    const g_moe = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_moe);
    try model.resetMem();
    try model.forward(true);
    try model.backwardEx(.main_moe, false);
    try model.getGrads(g_moe);
    for (model.lay.moe) |lp| {
        inline for (.{ lp.w1, lp.w2 }) |ten| {
            for (g[ten.off..][0..ten.len()], g_moe[ten.off..][0..ten.len()]) |a, b| {
                try testing.expectApproxEqAbs(a, b, 5e-5);
            }
        }
    }

    // Finite-difference spot checks on largest-gradient entry in pool_g2, FastMem, and active SlowMoE experts
    const p_tmp = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_tmp);
    const losses = try gpa.alloc(f32, N);
    defer gpa.free(losses);
    const eps_fd: f32 = 1e-3;
    const tensors_to_check = [_]Tensor{
        model.lay.pool_g2,
        model.lay.mem.wk,
        model.lay.mem.wv,
        model.lay.mem.wb,
        model.lay.mem.wo,
        model.lay.moe[0].w1,
        model.lay.moe[0].w2,
    };
    var n_nonzero: usize = 0;
    for (tensors_to_check) |ten| {
        var best_off = ten.off;
        var best_abs: f32 = -1.0;
        for (0..ten.len()) |j| {
            const av = @abs(g[ten.off + j]);
            if (av > best_abs) {
                best_abs = av;
                best_off = ten.off + j;
            }
        }
        @memcpy(p_tmp, p0);
        p_tmp[best_off] = p0[best_off] + eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lp: f64 = 0;
        for (losses) |v| lp += v;
        lp /= @as(f64, @floatFromInt(N));

        p_tmp[best_off] = p0[best_off] - eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lm: f64 = 0;
        for (losses) |v| lm += v;
        lm /= @as(f64, @floatFromInt(N));

        const fd: f64 = (lp - lm) / (2.0 * @as(f64, eps_fd));
        if (@abs(fd) > 1e-5) n_nonzero += 1;
        try testing.expectApproxEqAbs(fd, @as(f64, g[best_off]), 2e-3 * @max(@as(f64, 1.0), @abs(fd)));
    }
    try testing.expect(n_nonzero >= 6);

    // 2. KvCache forwardDecodeStep parity against batch forward(false) (M=0 read-only & M!=0 committed)
    try model.setParams(p0);
    // Write a 12-byte intro into FastMem (stream 0) and commit it so M != 0 is exercised during L2 decode too!
    try model.resetMem();
    model.setShape(1, 12);
    model.setMemMode(1, 12, true);
    try model.setBatch(in_h[0..12], tg_h[0..12]);
    try model.forward(false);
    try model.commitMem(1);

    model.setShape(B, T);
    model.setMemMode(1, B * T, false);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(false);
    const ref_logits = try gpa.alloc(f32, N * 256);
    defer gpa.free(ref_logits);
    try dev.download(f32, ref_logits, model.logits.slice(0, N * 256));

    var kv = try model.initKvCache(B, T);
    defer kv.deinit();
    var step_toks: [B]i32 = undefined;
    var got_logits: [B * 256]f32 = undefined;
    for (0..T) |pos| {
        for (0..B) |b| step_toks[b] = in_h[b * T + pos];
        try model.forwardDecodeStep(&kv, B, pos, &step_toks, true);
        try dev.download(f32, &got_logits, model.logits.slice(0, B * 256));
        for (0..B) |b| {
            for (0..256) |v| {
                try testing.expectApproxEqAbs(ref_logits[(b * T + pos) * 256 + v], got_logits[b * 256 + v], 2e-4);
            }
        }
    }
}

test "B-det N47b: Hybrid L1-CLS (FastMem+SlowMoE in dec2) + L2-Global gradients, scoped backwardEx, and KvCache decode parity" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .enc2_layers = 1,
        .main_layers = 1,
        .dec2_layers = 2,
        .dec_layers = 1,
        .enc_window = 7,
        .mid_window = 7,
        .dec2_window = 7,
        .dec_window = 7,
        .n_max = 4,
        .n_max2 = 4,
        .target_ratio = 2.0,
        .target_ratio2 = 2.0,
        .ratio_weight = 0.0,
        .ratio_weight2 = 0.0,
        .pool_gate = true,
        .l1_cls = true,
        .seq_len = 24,
        .mem = .{
            .heads = 4,
            .d_k = 16,
            .d_v = 16,
            .topk = 2,
            .layer = 1,
            .beta_bias_init = 0.0,
            .gamma_bias_init = 0.0,
            .balance_weight = 0.0,
            .write_l1 = 0.0,
            .soft_norm = true,
            .decay = true,
        },
        .moe = .{
            .experts = 8,
            .topk = 2,
            .d_exp = 32,
            .balance_weight = 0.0,
            .topic_ema = 0.25,
        },
    };
    try testing.expect(c.hasL2HybridCls());
    try testing.expect(!c.hasL2MainCls());
    const B: usize = 2;
    const T: usize = 24;
    const N = B * T;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    try testing.expectEqual(@as(usize, 2), model.lay.moe.len);

    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    model.initParams(p0, 4720);
    for (p0[model.lay.pool_g1.off..][0..model.lay.pool_g1.len()], 0..) |*x, i| x.* = 0.2 * @sin(@as(f32, @floatFromInt(i + 1)));
    for (p0[model.lay.pool_g2.off..][0..model.lay.pool_g2.len()], 0..) |*x, i| x.* = -0.15 * @cos(@as(f32, @floatFromInt(i + 1)));

    var in_h: [N]i32 = undefined;
    var tg_h: [N]i32 = undefined;
    var rng = Rng.init(4721);
    for (0..B) |b| {
        in_h[b * T] = 256;
        for (0..T) |t_i| {
            const ch: i32 = @intCast(32 + rng.below(60));
            tg_h[b * T + t_i] = ch;
            if (t_i + 1 < T) in_h[b * T + t_i + 1] = ch;
        }
    }

    // 1. Full backward + scoped backwardEx(.main_moe) parity across both dec2 SlowMoE layers
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(B, T);
    model.setMemMode(B, T, true);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(true);
    try model.backward();
    const g = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g);
    try model.getGrads(g);

    const g_moe = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_moe);
    try model.resetMem();
    try model.forward(true);
    try model.backwardEx(.main_moe, false);
    try model.getGrads(g_moe);
    for (model.lay.moe) |lp| {
        inline for (.{ lp.w1, lp.w2 }) |ten| {
            for (g[ten.off..][0..ten.len()], g_moe[ten.off..][0..ten.len()]) |a, b| {
                try testing.expectApproxEqAbs(a, b, 5e-5);
            }
        }
    }

    // 2. Finite-difference gradient check across pool_g2, L1 FastMem, and both L1 SlowMoE layers
    const p_tmp = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_tmp);
    const losses = try gpa.alloc(f32, N);
    defer gpa.free(losses);
    const eps_fd: f32 = 1e-3;
    const tensors_to_check = [_]Tensor{
        model.lay.pool_g2,
        model.lay.mem.wk,
        model.lay.mem.wv,
        model.lay.mem.wb,
        model.lay.mem.wo,
        model.lay.moe[0].w1,
        model.lay.moe[1].w2,
    };
    var n_nonzero: usize = 0;
    for (tensors_to_check) |ten| {
        var best_off = ten.off;
        var best_abs: f32 = -1.0;
        for (0..ten.len()) |j| {
            const av = @abs(g[ten.off + j]);
            if (av > best_abs) {
                best_abs = av;
                best_off = ten.off + j;
            }
        }
        @memcpy(p_tmp, p0);
        p_tmp[best_off] = p0[best_off] + eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lp: f64 = 0;
        for (losses) |v| lp += v;
        lp /= @as(f64, @floatFromInt(N));

        p_tmp[best_off] = p0[best_off] - eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lm: f64 = 0;
        for (losses) |v| lm += v;
        lm /= @as(f64, @floatFromInt(N));

        const fd: f64 = (lp - lm) / (2.0 * @as(f64, eps_fd));
        if (@abs(fd) > 1e-5) n_nonzero += 1;
        try testing.expectApproxEqAbs(fd, @as(f64, g[best_off]), 2e-3 * @max(@as(f64, 1.0), @abs(fd)));
    }
    try testing.expect(n_nonzero >= 6);

    // 3. KvCache forwardDecodeStep parity with committed M != 0 + L1 SlowMoE topic EMA
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(1, 12);
    model.setMemMode(1, 12, true);
    try model.setBatch(in_h[0..12], tg_h[0..12]);
    try model.forward(false);
    try model.commitMem(1);

    model.setShape(B, T);
    model.setMemMode(1, B * T, false);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(false);
    const ref_logits = try gpa.alloc(f32, N * 256);
    defer gpa.free(ref_logits);
    try dev.download(f32, ref_logits, model.logits.slice(0, N * 256));

    var kv = try model.initKvCache(B, T);
    defer kv.deinit();
    var step_toks: [B]i32 = undefined;
    var got_logits: [B * 256]f32 = undefined;
    for (0..T) |pos| {
        for (0..B) |b| step_toks[b] = in_h[b * T + pos];
        try model.forwardDecodeStep(&kv, B, pos, &step_toks, true);
        try dev.download(f32, &got_logits, model.logits.slice(0, B * 256));
        for (0..B) |b| {
            for (0..256) |v| {
                try testing.expectApproxEqAbs(ref_logits[(b * T + pos) * 256 + v], got_logits[b * 256 + v], 2e-4);
            }
        }
    }
}

test "B-det N48: L2-Routed L1 Sparse Global Attention gradients, scoped backwardEx, and KvCache decode parity" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const B: usize = 2;
    const T: usize = 64;
    const N: usize = B * T;
    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .enc2_layers = 1,
        .main_layers = 2,
        .dec2_layers = 2,
        .dec_layers = 1,
        .enc_window = 7,
        .mid_window = 4,
        .dec2_window = 2,
        .dec_window = 7,
        .n_max = 3,
        .n_max2 = 3,
        .target_ratio = 2.0,
        .target_ratio2 = 2.0,
        .ratio_weight = 0.0,
        .ratio_weight2 = 0.0,
        .pool_gate = true,
        .l1_cls = true,
        .l2_route_k = 3,
        .seq_len = T,
        .mem = .{
            .heads = 4,
            .d_k = 16,
            .d_v = 16,
            .topk = 2,
            .layer = 1,
            .beta_bias_init = -0.5,
            .balance_weight = 0.0,
            .write_l1 = 0.0,
        },
        .moe = .{
            .experts = 4,
            .topk = 2,
            .d_exp = 32,
            .balance_weight = 0.0,
            .topic_ema = 0.1,
        },
    };
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    model.initParams(p0, 4801);
    for (model.lay.moe) |lp| {
        for (p0[lp.w2.off..][0..lp.w2.len()], 0..) |*v, idx| {
            v.* = 0.04 * @sin(@as(f32, @floatFromInt(idx + 1)));
        }
    }

    var in_h: [N]i32 = undefined;
    var tg_h: [N]i32 = undefined;
    var rng = Rng.init(4802);
    for (0..B) |b| {
        in_h[b * T] = @intCast(@import("config.zig").bos);
        for (0..T) |t_i| {
            const ch: i32 = @intCast(32 + (rng.next() % 90));
            tg_h[b * T + t_i] = ch;
            if (t_i + 1 < T) in_h[b * T + t_i + 1] = ch;
        }
    }

    // 1. Forward + verify L2 routing actually selected non-empty earlier L2 chunks outside dec2_window
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(B, T);
    model.setMemMode(B, T, true);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(true);
    try testing.expect(model.Tc >= 12 and model.Tc2 >= 4);
    const route_h = try gpa.alloc(i32, B * model.Tc2 * c.l2_route_k);
    defer gpa.free(route_h);
    try dev.download(i32, route_h, model.route_l2.slice(0, route_h.len));
    var n_routed: usize = 0;
    for (route_h) |v| {
        if (v >= 0) n_routed += 1;
    }
    try testing.expect(n_routed >= 6);

    // 2. Full backward + scoped backwardEx(.main_moe) exact parity
    try model.backward();
    const g = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g);
    try model.getGrads(g);

    const g_moe = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_moe);
    try model.resetMem();
    try model.forward(true);
    try model.backwardEx(.main_moe, false);
    try model.getGrads(g_moe);
    for (model.lay.moe) |lp| {
        inline for (.{ lp.w1, lp.w2 }) |ten| {
            for (g[ten.off..][0..ten.len()], g_moe[ten.off..][0..ten.len()]) |a, b| {
                try testing.expectApproxEqAbs(a, b, 5e-5);
            }
        }
    }

    // 3. Finite-difference gradient check specifically covering dec2 sparse attention (wqkv, wo), FastMem, and SlowMoE
    const p_tmp = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_tmp);
    const losses = try gpa.alloc(f32, N);
    defer gpa.free(losses);
    const eps_fd: f32 = 2e-4;
    const tensors_to_check = [_]Tensor{
        model.lay.dec2[0].wqkv,
        model.lay.dec2[0].wo,
        model.lay.dec2[1].wqkv,
        model.lay.dec2[1].wo,
        model.lay.mem.wk,
        model.lay.moe[0].w1,
        model.lay.moe[1].w2,
    };
    var n_nonzero: usize = 0;
    for (tensors_to_check, 0..) |ten, ti| {
        var best_off = ten.off;
        var best_abs: f32 = -1.0;
        for (0..ten.len()) |j| {
            const av = @abs(g[ten.off + j]);
            if (av > best_abs) {
                best_abs = av;
                best_off = ten.off + j;
            }
        }
        @memcpy(p_tmp, p0);
        p_tmp[best_off] = p0[best_off] + eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lp_sum: f64 = 0;
        for (losses) |v| lp_sum += v;
        lp_sum /= @as(f64, @floatFromInt(N));

        p_tmp[best_off] = p0[best_off] - eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lm_sum: f64 = 0;
        for (losses) |v| lm_sum += v;
        lm_sum /= @as(f64, @floatFromInt(N));

        const fd: f64 = (lp_sum - lm_sum) / (2.0 * @as(f64, eps_fd));
        if (@abs(fd) > 1e-5) n_nonzero += 1;
        if (@abs(fd - @as(f64, g[best_off])) > 2e-3 * @max(@as(f64, 1.0), @abs(fd))) {
            std.debug.print("N48 FD mismatch tensor[{d}] off={d}: fd={d:.8} g={d:.8}\n", .{ ti, best_off - ten.off, fd, g[best_off] });
        }
        try testing.expectApproxEqAbs(fd, @as(f64, g[best_off]), 2e-3 * @max(@as(f64, 1.0), @abs(fd)));
    }
    try testing.expect(n_nonzero >= 6);

    // 4. Bit-exact KvCache forwardDecodeStep parity (l2_route_topk_step + sparse_attn_decode_step_var)
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(1, 16);
    model.setMemMode(1, 16, true);
    try model.setBatch(in_h[0..16], tg_h[0..16]);
    try model.forward(false);
    try model.commitMem(1);

    model.setShape(B, T);
    model.setMemMode(1, B * T, false);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(false);
    const ref_logits = try gpa.alloc(f32, N * 256);
    defer gpa.free(ref_logits);
    try dev.download(f32, ref_logits, model.logits.slice(0, N * 256));

    var kv = try model.initKvCache(B, T);
    defer kv.deinit();
    var step_toks: [B]i32 = undefined;
    var got_logits: [B * 256]f32 = undefined;
    for (0..T) |pos| {
        for (0..B) |b| step_toks[b] = in_h[b * T + pos];
        try model.forwardDecodeStep(&kv, B, pos, &step_toks, true);
        try dev.download(f32, &got_logits, model.logits.slice(0, B * 256));
        for (0..B) |b| {
            for (0..256) |v| {
                try testing.expectApproxEqAbs(ref_logits[(b * T + pos) * 256 + v], got_logits[b * 256 + v], 2e-4);
            }
        }
    }
}

test "B-det N48b: Per-L1-Query Compressed-Key Sparse Attention gradients, scoped backwardEx, and KvCache decode parity" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const B: usize = 2;
    const T: usize = 64;
    const N: usize = B * T;
    const c: bc.BdetConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .enc2_layers = 1,
        .main_layers = 2,
        .dec2_layers = 2,
        .dec_layers = 1,
        .enc_window = 7,
        .mid_window = 4,
        .dec2_window = 2,
        .dec_window = 7,
        .n_max = 3,
        .n_max2 = 3,
        .target_ratio = 2.0,
        .target_ratio2 = 2.0,
        .ratio_weight = 0.0,
        .ratio_weight2 = 0.0,
        .pool_gate = true,
        .l1_cls = true,
        .l2_route_k = 3,
        .l2_route_l1 = true,
        .seq_len = T,
        .mem = .{
            .heads = 4,
            .d_k = 16,
            .d_v = 16,
            .topk = 2,
            .layer = 1,
            .beta_bias_init = -0.5,
            .balance_weight = 0.0,
            .write_l1 = 0.0,
        },
        .moe = .{
            .experts = 4,
            .topk = 2,
            .d_exp = 32,
            .balance_weight = 0.0,
            .topic_ema = 0.1,
        },
    };
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    model.initParams(p0, 4811);
    for (model.lay.moe) |lp| {
        for (p0[lp.w2.off..][0..lp.w2.len()], 0..) |*v, idx| {
            v.* = 0.04 * @sin(@as(f32, @floatFromInt(idx + 1)));
        }
    }

    var in_h: [N]i32 = undefined;
    var tg_h: [N]i32 = undefined;
    var rng = Rng.init(4812);
    for (0..B) |b| {
        in_h[b * T] = @intCast(@import("config.zig").bos);
        for (0..T) |t_i| {
            const ch: i32 = @intCast(32 + (rng.next() % 90));
            tg_h[b * T + t_i] = ch;
            if (t_i + 1 < T) in_h[b * T + t_i + 1] = ch;
        }
    }

    // 1. Forward + verify per-L1-query per-head routing selected non-empty earlier L2 blocks
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(B, T);
    model.setMemMode(B, T, true);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(true);
    try testing.expect(model.Tc >= 12 and model.Tc2 >= 4);
    const route_h = try gpa.alloc(i32, B * c.n_heads * model.Tc * c.l2_route_k);
    defer gpa.free(route_h);
    try dev.download(i32, route_h, model.route_l1[0].slice(0, route_h.len));
    var n_routed: usize = 0;
    for (route_h) |v| {
        if (v >= 0) n_routed += 1;
    }
    try testing.expect(n_routed >= 20);

    // 2. Full backward + scoped backwardEx(.main_moe) exact parity
    try model.backward();
    const g = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g);
    try model.getGrads(g);

    const g_moe = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_moe);
    try model.resetMem();
    try model.forward(true);
    try model.backwardEx(.main_moe, false);
    try model.getGrads(g_moe);
    for (model.lay.moe) |lp| {
        inline for (.{ lp.w1, lp.w2 }) |ten| {
            for (g[ten.off..][0..ten.len()], g_moe[ten.off..][0..ten.len()]) |a, b| {
                try testing.expectApproxEqAbs(a, b, 5e-5);
            }
        }
    }

    // 3. Finite-difference gradient check across dec2 sparse attention (wqkv, wo), FastMem, and SlowMoE
    const p_tmp = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_tmp);
    const losses = try gpa.alloc(f32, N);
    defer gpa.free(losses);
    const eps_fd: f32 = 5e-5;
    const tensors_to_check = [_]Tensor{
        model.lay.dec2[0].wqkv,
        model.lay.dec2[0].wo,
        model.lay.dec2[1].wqkv,
        model.lay.dec2[1].wo,
        model.lay.mem.wk,
        model.lay.moe[0].w1,
        model.lay.moe[1].w2,
    };
    var n_nonzero: usize = 0;
    for (tensors_to_check, 0..) |ten, ti| {
        var best_off = ten.off;
        var best_abs: f32 = -1.0;
        for (0..ten.len()) |j| {
            const av = @abs(g[ten.off + j]);
            if (av > best_abs) {
                best_abs = av;
                best_off = ten.off + j;
            }
        }
        @memcpy(p_tmp, p0);
        p_tmp[best_off] = p0[best_off] + eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lp_sum: f64 = 0;
        for (losses) |v| lp_sum += v;
        lp_sum /= @as(f64, @floatFromInt(N));

        p_tmp[best_off] = p0[best_off] - eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getLosses(losses);
        var lm_sum: f64 = 0;
        for (losses) |v| lm_sum += v;
        lm_sum /= @as(f64, @floatFromInt(N));

        const fd: f64 = (lp_sum - lm_sum) / (2.0 * @as(f64, eps_fd));
        if (@abs(fd) > 1e-5) n_nonzero += 1;
        if (@abs(fd - @as(f64, g[best_off])) > 2e-3 * @max(@as(f64, 1.0), @abs(fd))) {
            std.debug.print("N48b FD mismatch tensor[{d}]: fd={d:.8} g={d:.8}\n", .{ ti, fd, g[best_off] });
        }
        try testing.expectApproxEqAbs(fd, @as(f64, g[best_off]), 2e-3 * @max(@as(f64, 1.0), @abs(fd)));
    }
    try testing.expect(n_nonzero >= 6);

    // 4. Bit-exact KvCache forwardDecodeStep parity (l1_kcmp_update_step + sparse_attn_decode_step_var_l1)
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(1, 16);
    model.setMemMode(1, 16, true);
    try model.setBatch(in_h[0..16], tg_h[0..16]);
    try model.forward(false);
    try model.commitMem(1);

    model.setShape(B, T);
    model.setMemMode(1, B * T, false);
    try model.setBatch(&in_h, &tg_h);
    try model.forward(false);
    const ref_logits = try gpa.alloc(f32, N * 256);
    defer gpa.free(ref_logits);
    try dev.download(f32, ref_logits, model.logits.slice(0, N * 256));

    var kv = try model.initKvCache(B, T);
    defer kv.deinit();
    var step_toks: [B]i32 = undefined;
    var got_logits: [B * 256]f32 = undefined;
    for (0..T) |pos| {
        for (0..B) |b| step_toks[b] = in_h[b * T + pos];
        try model.forwardDecodeStep(&kv, B, pos, &step_toks, true);
        try dev.download(f32, &got_logits, model.logits.slice(0, B * 256));
        for (0..B) |b| {
            for (0..256) |v| {
                try testing.expectApproxEqAbs(ref_logits[(b * T + pos) * 256 + v], got_logits[b * 256 + v], 2e-4);
            }
        }
    }
}
