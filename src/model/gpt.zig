//! GPU implementation of the flat byte Transformer (E1, see config.zig): embedding, one layer
//! stack (stack.zig), final norm and output head, plus AdamW. Matrix products use cuBLAS
//! (TF32 tensor cores unless disabled), everything else the kernels in kernels.cu.
//! Verified against the CPU reference (ref.zig).

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const api = @import("../gpu/api.zig");
const cfgmod = @import("config.zig");
const ops = @import("ops.zig");
const stackmod = @import("stack.zig");
const auxmod = @import("auxpred.zig");
const fastmem = @import("fastmem.zig");
const perf = @import("../core/perf.zig");
const Config = cfgmod.Config;
const Layout = cfgmod.Layout;
const Tensor = cfgmod.Tensor;
const Device = gpu.Device;
const Buf = ops.Buf;
const IBuf = ops.IBuf;
const grid1 = ops.grid1;
const ci = ops.ci;

pub const AdamW = ops.AdamW;

pub const Model = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    c: Config,
    lay: Layout,
    tensors: []Tensor,
    B: usize,
    T: usize,
    N: usize,
    max_n: usize,
    max_t: usize,
    k: ops.Kernels,
    arena: ops.DevArena,
    opt: ops.OptimState,
    params: Buf,
    grads: Buf,
    adam_m: Buf,
    adam_v: Buf,
    inputs: IBuf,
    targets: IBuf,
    stack: stackmod.Stack,
    stack_hi: ?stackmod.Stack,
    fm: fastmem.FastMem,
    mem_streams: usize,
    mem_lseq: usize,
    mem_write: bool,
    ws: stackmod.Workspace,
    hf: Buf,
    rf: Buf,
    logits: Buf,
    loss_tok: Buf,
    dx: Buf,
    dh: Buf,
    scalar: Buf,
    aux: auxmod.Aux,
    /// Auxiliary prediction rows: patch j starts at byte stride * j (Tn patches per sequence).
    Tn: usize,
    pstart: IBuf,
    pcount: IBuf,
    host_pcount: []i32,
    zrows: Buf,
    xrows: Buf,
    dzrows: Buf,
    step: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, c: Config, B: usize) !Model {
        try c.validate();
        if (c.d_model > 1024) return error.InvalidConfig; // rmsnorm_bwd register/shared budget
        var self: Model = undefined;
        self.gpa = gpa;
        self.dev = dev;
        self.c = c;
        self.lay = try Layout.init(gpa, c);
        errdefer self.lay.deinit(gpa);
        self.B = B;
        self.T = c.seq_len;
        self.N = B * c.seq_len;
        self.max_n = self.N;
        self.max_t = self.T;
        self.mem_streams = B;
        self.mem_lseq = self.T;
        self.mem_write = true;
        self.step = 0;
        self.arena = .{ .gpa = gpa, .dev = dev };
        errdefer self.arena.deinit();
        self.k = try ops.Kernels.load(dev, c.headDim());

        var tl: std.ArrayList(Tensor) = .empty;
        errdefer tl.deinit(gpa);
        const Collect = struct {
            l: *std.ArrayList(Tensor),
            gpa: std.mem.Allocator,
            fn f(ctx: @This(), tensor: Tensor) !void {
                try ctx.l.append(ctx.gpa, tensor);
            }
        };
        try self.lay.forEach(Collect{ .l = &tl, .gpa = gpa }, Collect.f);
        self.tensors = try tl.toOwnedSlice(gpa);
        errdefer gpa.free(self.tensors);

        const N = self.N;
        const d: usize = c.d_model;
        const a = &self.arena;
        self.params = try a.f32s(self.lay.total);
        self.grads = try a.f32s(self.lay.total);
        self.adam_m = try a.f32s(self.lay.total);
        self.adam_v = try a.f32s(self.lay.total);
        self.inputs = try a.i32s(N);
        self.targets = try a.i32s(N);
        var windows: [64]u32 = undefined;
        for (0..c.n_layers) |l| windows[l] = c.layerWindow(@intCast(l));
        const dims: stackmod.Dims = .{ .B = B, .T = self.T, .d = d, .H = c.n_heads, .ff = c.d_ff, .rope_base = c.rope_base, .eps = c.eps };
        if (c.mem.enabled()) {
            const mid: usize = c.mem.insertAfter(c.n_layers);
            self.stack = try stackmod.Stack.init(gpa, a, dims, self.lay.layers[0..mid], windows[0..mid]);
            errdefer self.stack.deinit(gpa);
            self.stack_hi = try stackmod.Stack.init(gpa, a, dims, self.lay.layers[mid..c.n_layers], windows[mid..c.n_layers]);
            errdefer self.stack_hi.?.deinit(gpa);
            self.fm = try fastmem.FastMem.init(a, dev, c.mem, d, N, @max(2 * B, 1), self.lay.mem);
        } else {
            self.stack = try stackmod.Stack.init(gpa, a, dims, self.lay.layers, windows[0..c.n_layers]);
            errdefer self.stack.deinit(gpa);
            self.stack_hi = null;
            self.fm = try fastmem.FastMem.init(a, dev, c.mem, d, 0, 0, self.lay.mem);
        }
        self.ws = try stackmod.Workspace.init(a, N, d, c.d_ff, c.n_heads);
        self.hf = try a.f32s(N * d);
        self.rf = try a.f32s(N);
        self.logits = try a.f32s(N * c.vocab_out);
        self.loss_tok = try a.f32s(N);
        self.dx = try a.f32s(N * d);
        self.dh = try a.f32s(N * d);
        self.scalar = try a.f32s(1);
        const s: usize = c.aux.stride;
        self.Tn = if (c.aux.enabled()) (self.T + s - 1) / s else 1;
        const Tn = self.Tn;
        self.host_pcount = try gpa.alloc(i32, B);
        errdefer gpa.free(self.host_pcount);
        @memset(self.host_pcount, @intCast(Tn));
        self.pcount = try a.i32s(B);
        try dev.upload(i32, self.pcount, self.host_pcount);
        self.pstart = try a.i32s(B * self.T);
        {
            const host = try gpa.alloc(i32, B * self.T);
            defer gpa.free(host);
            @memset(host, 0);
            for (0..B) |b| for (0..Tn) |j| {
                host[b * self.T + j] = @intCast(j * s);
            };
            try dev.upload(i32, self.pstart, host);
        }
        const rows = if (c.aux.enabled()) B * Tn else 1;
        self.zrows = try a.f32s(rows * d);
        self.xrows = try a.f32s(rows * d);
        self.dzrows = try a.f32s(rows * d);
        self.aux = try auxmod.Aux.init(gpa, a, c.aux, d, rows, self.lay.aux);
        errdefer self.aux.deinit();
        self.opt = try ops.OptimState.init(gpa, dev, self.tensors, self.lay.total);
        errdefer self.opt.deinit();
        try dev.zero(f32, self.adam_m);
        try dev.zero(f32, self.adam_v);
        return self;
    }

    pub fn deinit(self: *Model) void {
        self.opt.deinit();
        self.aux.deinit();
        self.gpa.free(self.host_pcount);
        if (self.stack_hi) |*sh| sh.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.free(self.tensors);
        self.lay.deinit(self.gpa);
    }

    /// Re-shape the active [B, T] grid within the pre-allocated N_max buffer (zero reallocation).
    /// Enables mixing e.g. (B=8, T=2048) mini-stream steps with (B=4, T=4096) in-context steps.
    pub fn setShape(self: *Model, B_cur: usize, T_cur: usize) void {
        std.debug.assert(B_cur * T_cur <= self.max_n and T_cur <= self.max_t and B_cur > 0 and T_cur > 0);
        self.B = B_cur;
        self.T = T_cur;
        self.N = B_cur * T_cur;
        self.stack.dims.B = B_cur;
        self.stack.dims.T = T_cur;
        if (self.stack_hi) |*sh| {
            sh.dims.B = B_cur;
            sh.dims.T = T_cur;
        }
    }

    pub fn setMemMode(self: *Model, n_streams: usize, l_seq: usize, do_write: bool) void {
        std.debug.assert(n_streams * l_seq == self.N);
        self.mem_streams = n_streams;
        self.mem_lseq = l_seq;
        self.mem_write = do_write;
    }

    pub fn resetMem(self: *Model) !void {
        try self.fm.resetState(self.dev);
    }

    pub fn commitMem(self: *Model, n_streams: usize) !void {
        try self.fm.commitState(self.dev, &self.k, n_streams);
    }

    pub fn setMemIntraReset(self: *Model, intra_reset: usize) void {
        self.fm.intra_reset = intra_reset;
    }

    pub fn memBalanceLoss(self: *Model) !f64 {
        return self.fm.balanceLoss(self.dev);
    }

    pub fn memMeanBeta(self: *const Model) !f64 {
        return self.fm.meanBeta(self.dev, self.gpa);
    }

    /// Bytes of device memory held by the model.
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
        cfgmod.initParams(&self.lay, self.c, host, seed);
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

    /// Upload a batch: `inputs` and `targets` hold B*T symbols each (inputs may contain BOS).
    pub fn setBatch(self: *Model, inputs: []const i32, targets: []const i32) !void {
        std.debug.assert(inputs.len == self.N and targets.len == self.N);
        try self.dev.upload(i32, self.inputs.slice(0, self.N), inputs);
        try self.dev.upload(i32, self.targets.slice(0, self.N), targets);
    }

    /// Per-token losses (nats) of the last forward pass.
    pub fn getLosses(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.loss_tok.slice(0, host.len));
    }

    /// Forward pass over the current batch. With `want_grad`, the logits buffer is replaced by
    /// d(mean loss)/d(logits) for the backward pass.
    pub fn forward(self: *Model, want_grad: bool) !void {
        const z = perf.zone("gpt.forward");
        defer z.end();
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const N = self.N;
        const d: usize = c.d_model;
        const P = self.params;
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);
        try dev.launch(k.embed_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, self.lay.emb).ptr, self.stack.input().ptr, ci(N), ci(d) });
        try self.stack.forward(dev, k, P);
        const top_out = if (self.stack_hi) |*sh| blk: {
            try self.fm.forward(dev, k, P, self.stack.output(), sh.input(), self.mem_streams, self.mem_lseq, c.eps, self.mem_write, want_grad);
            try sh.forward(dev, k, P);
            break :blk sh.output();
        } else self.stack.output();
        if (self.aux.nh > 0) {
            const B = self.B;
            const T = self.T;
            const Tn = self.Tn;
            try dev.launch(k.gather_rows, grid1(B * Tn * d, 256), .{ 256, 1, 1 }, 0, .{ top_out.ptr, self.pstart.ptr, self.pcount.ptr, self.zrows.ptr, ci(B), ci(T), ci(Tn), ci(d) });
            try dev.launch(k.gather_rows, grid1(B * Tn * d, 256), .{ 256, 1, 1 }, 0, .{ self.stack.xs[1].ptr, self.pstart.ptr, self.pcount.ptr, self.xrows.ptr, ci(B), ci(T), ci(Tn), ci(d) });
            try self.aux.forward(dev, k, P, self.zrows, self.xrows, self.pcount, self.host_pcount, B, Tn, want_grad);
        }
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ top_out.ptr, t(P, self.lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, c.vocab_out, d, 1, self.hf, t(P, self.lay.wout), 0, self.logits);
        const gscale: f32 = if (want_grad) 1.0 / @as(f32, @floatFromInt(N)) else 0;
        try dev.launch(k.xent, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.logits.ptr, self.targets.ptr, self.loss_tok.ptr, ci(N), ci(c.vocab_out), gscale });
    }

    /// N20 tag-free semantic embedding: mean-pools lower `stack.output()` on `[BOS, body_bytes]`.
    pub fn extractEmbed(self: *Model, body_bytes: []const u8, out_embed: []f32) !void {
        const d: usize = self.c.d_model;
        std.debug.assert(out_embed.len == d);
        @memset(out_embed, 0);
        if (body_bytes.len == 0) return;
        const L_body = @min(body_bytes.len, self.c.seq_len - 1);
        const L = L_body + 1;
        var in_h: [1024]i32 = undefined;
        std.debug.assert(L <= in_h.len);
        in_h[0] = @intCast(cfgmod.bos);
        for (0..L_body) |i| in_h[i + 1] = body_bytes[i];
        const dev = self.dev;
        const k = &self.k;
        const P = self.params;
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);
        self.setShape(1, L);
        try dev.upload(i32, self.inputs.slice(0, L), in_h[0..L]);
        try dev.launch(k.embed_fwd, grid1(L * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, self.lay.emb).ptr, self.stack.input().ptr, ci(L), ci(d) });
        try self.stack.forward(dev, k, P);
        const tmp = try self.gpa.alloc(f32, L * d);
        defer self.gpa.free(tmp);
        try dev.download(f32, tmp, self.stack.output().slice(0, L * d));
        const inv = 1.0 / @as(f32, @floatFromInt(L_body));
        for (1..L) |pos| {
            const row = tmp[pos * d ..][0..d];
            for (0..d) |f_i| out_embed[f_i] += row[f_i];
        }
        for (0..d) |f_i| out_embed[f_i] *= inv;
    }

    /// Backward pass (after `forward(true)`): writes d(mean loss)/d(params) into `grads`.
    pub fn backward(self: *Model) !void {
        const z = perf.zone("gpt.backward");
        defer z.end();
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const N = self.N;
        const d: usize = c.d_model;
        const V: usize = c.vocab_out;
        const P = self.params;
        const G = self.grads;
        const lay = &self.lay;
        const rms_blocks: u32 = @intCast(@min((N + 7) / 8, @as(usize, dev.sm_count) * 8));
        const rms_shared: u32 = @intCast(8 * d * @sizeOf(f32));
        const top_out = if (self.stack_hi) |*sh| sh.output() else self.stack.output();

        try dev.zero(f32, G);
        try dev.gemm(true, false, d, V, N, 1, self.hf, self.logits, 0, t(G, lay.wout));
        try dev.gemm(false, true, N, d, V, 1, self.logits, t(P, lay.wout), 0, self.dh);
        try dev.zero(f32, self.dx);
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ top_out.ptr, t(P, lay.gf).ptr, self.rf.ptr, self.dh.ptr, self.dx.ptr, t(G, lay.gf).ptr, ci(N), ci(d) });
        if (self.aux.nh > 0) {
            const B = self.B;
            const T = self.T;
            const Tn = self.Tn;
            try dev.zero(f32, self.dzrows);
            try self.aux.backward(dev, P, G, self.zrows, self.dzrows, B * Tn);
            if (!c.aux.probe) try dev.launch(k.scatter_add_rows, grid1(B * Tn * d, 256), .{ 256, 1, 1 }, 0, .{ self.dzrows.ptr, self.pstart.ptr, self.pcount.ptr, self.dx.ptr, ci(B), ci(T), ci(Tn), ci(d) });
        }
        if (self.stack_hi) |*sh| {
            try sh.backward(dev, k, P, G, self.ws, self.dx);
            try self.fm.backward(dev, k, P, G, self.stack.output(), self.dx);
        }
        try self.stack.backward(dev, k, P, G, self.ws, self.dx);
        try dev.launch(k.embed_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, self.dx.ptr, t(G, lay.emb).ptr, ci(N), ci(d) });
    }

    /// One AdamW update with global-norm clipping. Returns the gradient norm before clipping.
    pub fn optimizerStep(self: *Model, hp: AdamW) !f32 {
        const z = perf.zone("gpt.optimizer");
        defer z.end();
        self.step += 1;
        var h = hp;
        if (self.c.aux.probe) h.norm_len = self.lay.aux_off; // probes do not affect the model
        return self.opt.step(&self.k, self.params, self.grads, self.adam_m, self.adam_v, self.scalar, self.step, h);
    }

    pub fn takeGradNormSum(self: *Model) !f64 {
        return self.opt.takeGradNormSum();
    }

    pub fn initKvCache(self: *const Model, B_max: usize, T_max: usize) !stackmod.KvCache {
        return stackmod.KvCache.init(self.gpa, self.dev, self.c.n_layers, B_max, T_max, self.c.d_model);
    }

    /// Single-token KV-cached decode step at position `pos` for `B_cur` sequences.
    /// Leaves raw logits [B_cur, vocab_out] at the start of `self.logits`.
    /// When `use_mem` is true and FastMem is enabled, reads from `self.fm.m_init` (first `B_cur`
    /// streams) without writing (`do_write = false`).
    pub fn forwardDecodeStep(self: *Model, kv: *const stackmod.KvCache, B_cur: usize, pos: usize, tokens: []const i32, use_mem: bool) !void {
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const d: usize = c.d_model;
        const P = self.params;
        std.debug.assert(tokens.len == B_cur and B_cur <= self.max_n);
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);
        try dev.upload(i32, self.inputs.slice(0, B_cur), tokens);
        try dev.launch(k.embed_fwd, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, self.lay.emb).ptr, self.stack.input().ptr, ci(B_cur), ci(d) });
        try self.stack.forwardStep(dev, k, P, kv, 0, B_cur, pos);
        const top_out = if (self.stack_hi) |*sh| blk: {
            if (use_mem) {
                try self.fm.forward(dev, k, P, self.stack.output(), sh.input(), B_cur, 1, c.eps, false, false);
            } else {
                try dev.copy(f32, sh.input().slice(0, B_cur * d), self.stack.output().slice(0, B_cur * d));
            }
            try sh.forwardStep(dev, k, P, kv, self.stack.layers.len, B_cur, pos);
            break :blk sh.output();
        } else self.stack.output();
        try dev.launch(k.rmsnorm_fwd, grid1(B_cur * 32, 256), .{ 256, 1, 1 }, 0, .{ top_out.ptr, t(P, self.lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(B_cur), ci(d), c.eps });
        try dev.gemm(false, false, B_cur, c.vocab_out, d, 1, self.hf, t(P, self.lay.wout), 0, self.logits);
    }

    /// Zero gradients on FastMem parameters so consolidation never drifts memory projections.
    pub fn zeroMemGrads(self: *Model) !void {
        if (!self.c.mem.enabled()) return;
        const off = self.lay.mem.gn.off;
        const len = self.lay.aux_off - off;
        if (len > 0) try self.dev.zero(f32, self.grads.slice(off, len));
    }

    /// Parameter offset where layers strictly above FastMem begin (0 if FastMem is disabled).
    pub fn lowerParamEnd(self: *const Model) usize {
        if (!self.c.mem.enabled()) return 0;
        const mid = self.c.mem.insertAfter(self.c.n_layers);
        return self.lay.layers[mid].g1.off;
    }

    /// Zero gradients on all layers at or below FastMem (plus FastMem itself), leaving only
    /// layers strictly above FastMem (`stack_hi`, `gf`, `wout`) trainable.
    pub fn zeroLowerGrads(self: *Model) !void {
        if (self.c.mem.enabled()) {
            const upper_off = self.lowerParamEnd();
            if (upper_off > 0) try self.dev.zero(f32, self.grads.slice(0, upper_off));
            try self.zeroMemGrads();
        }
    }

    /// Zero all gradients except the FFN parameters (`g2`, `w1`, `w2`) of layers strictly above FastMem.
    pub fn zeroUpperNonFfnGrads(self: *Model, _: bool) !void {
        if (!self.c.mem.enabled()) return;
        try self.zeroLowerGrads();
        const mid = self.c.mem.insertAfter(self.c.n_layers);
        for (self.lay.layers[mid..self.c.n_layers]) |lp| {
            const attn_len = lp.g2.off - lp.g1.off;
            try self.dev.zero(f32, self.grads.slice(lp.g1.off, attn_len));
        }
        const head_off = self.lay.gf.off;
        const head_len = self.lay.wout.off + self.lay.wout.len() - head_off;
        try self.dev.zero(f32, self.grads.slice(head_off, head_len));
    }

    pub fn zeroNonMoeGrads(_: *Model) !void {
        return error.InvalidConfig;
    }
};

// ------------------------------------------------------------------ tests

const testing = std.testing;
const ref = @import("ref.zig");
const Rng = @import("../core/rng.zig").Rng;

/// `scale` multiplies the initial weights (larger = sharper attention, worse conditioning);
/// `tol` is the allowed error relative to each tensor's largest gradient.
fn compareWithReference(c: Config, B: usize, scale: f32, tol: f64) !void {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    // Strict f32 GEMMs for the comparison (TF32 would dominate the error).
    try dev.setTf32(false);

    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const lay = &model.lay;
    const T = c.seq_len;

    const p32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(p32);
    cfgmod.initParams(lay, c, p32, 3);
    var rng = Rng.init(11);
    for (p32) |*x| x.* = x.* * scale + (if (x.* == 1) @as(f32, @floatCast((rng.uniform() - 0.5) * 0.4)) else 0);
    const p64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(p64);
    for (p64, p32) |*a, b| a.* = b;

    const inputs = try gpa.alloc(u32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(u32, B * T);
    defer gpa.free(targets);
    ref.testBatch(&rng, inputs, targets, B, T);
    const in32 = try gpa.alloc(i32, B * T);
    defer gpa.free(in32);
    const tg32 = try gpa.alloc(i32, B * T);
    defer gpa.free(tg32);
    for (in32, inputs) |*a, b| a.* = @intCast(b);
    for (tg32, targets) |*a, b| a.* = @intCast(b);

    var r = ref.Ref.init(gpa, c, lay, B, T);
    defer r.deinit();
    const g64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(g64);
    const loss_ref = try r.lossAndGrad(p64, inputs, targets, g64) - (if (c.aux.probe) 0 else r.last_aux);

    try model.setParams(p32);
    try model.setBatch(in32, tg32);
    try model.forward(true);
    try model.backward();
    const losses = try gpa.alloc(f32, B * T);
    defer gpa.free(losses);
    try model.getLosses(losses);
    var loss_gpu: f64 = 0;
    for (losses) |x| loss_gpu += x;
    loss_gpu /= @floatFromInt(B * T);
    try testing.expectApproxEqRel(loss_ref, loss_gpu, 1e-5);
    if (c.aux.enabled()) {
        try testing.expect(r.last_aux > 0);
        try testing.expectApproxEqRel(r.last_aux, model.aux.weightedLoss(), 1e-5);
    }

    const g32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(g32);
    try model.getGrads(g32);
    // per-tensor relative error against the tensor's max gradient
    const Ctx = struct {
        g32: []const f32,
        g64: []const f64,
        tol: f64,
        fn f(ctx: @This(), tensor: Tensor) !void {
            var mx: f64 = 0;
            for (ctx.g64[tensor.off..][0..tensor.len()]) |x| mx = @max(mx, @abs(x));
            for (ctx.g32[tensor.off..][0..tensor.len()], ctx.g64[tensor.off..][0..tensor.len()]) |a, b| {
                try testing.expectApproxEqAbs(b, @as(f64, a), ctx.tol * mx + 1e-7);
            }
        }
    };
    try lay.forEach(Ctx{ .g32 = g32, .g64 = g64, .tol = tol }, Ctx.f);
}

test "GPU loss and gradients match the CPU reference (head dim 32, full attention)" {
    try compareWithReference(ref.test_config, 2, 5, 1e-4);
}

test "GPU loss and gradients match the CPU reference (windowed attention)" {
    var c = ref.test_config;
    c.context = 4;
    try compareWithReference(c, 2, 5, 1e-4);
}

test "GPU loss and gradients match the CPU reference (auxiliary prediction, A and C probes)" {
    var c = ref.test_config;
    c.context = 6;
    c.aux = .{ .weight = 0.7, .horizons = .{ 1, 2, 0, 0 }, .stride = 3 };
    try compareWithReference(c, 2, 5, 1e-4);
    c.aux.probe = true;
    try compareWithReference(c, 2, 5, 1e-4);
}

test "GPU masked targets (negative) give zero loss and the complementary gradients sum to the full one" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const c = ref.test_config;
    const B = 2;
    const T = c.seq_len;
    const N = B * T;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const lay = &model.lay;
    const p32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(p32);
    cfgmod.initParams(lay, c, p32, 3);
    try model.setParams(p32);

    var rng = Rng.init(5);
    const inputs = try gpa.alloc(u32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(u32, N);
    defer gpa.free(targets);
    ref.testBatch(&rng, inputs, targets, B, T);
    const in32 = try gpa.alloc(i32, N);
    defer gpa.free(in32);
    for (in32, inputs) |*a, b| a.* = @intCast(b);
    // three target sets: all, the even-hash positions, the rest
    var tg: [3][]i32 = undefined;
    for (&tg) |*x| x.* = try gpa.alloc(i32, N);
    defer for (tg) |x| gpa.free(x);
    for (targets, 0..) |b, i| {
        const in_a = (i * 7 + 3) % 5 < 2;
        tg[0][i] = @intCast(b);
        tg[1][i] = if (in_a) @intCast(b) else -1;
        tg[2][i] = if (in_a) -1 else @intCast(b);
    }
    var loss: [3][]f32 = undefined;
    var grad: [3][]f32 = undefined;
    for (&loss, &grad) |*l, *g| {
        l.* = try gpa.alloc(f32, N);
        g.* = try gpa.alloc(f32, lay.total);
    }
    defer for (loss, grad) |l, g| {
        gpa.free(l);
        gpa.free(g);
    };
    for (tg, loss, grad) |t_, l, g| {
        try model.setBatch(in32, t_);
        try model.forward(true);
        try model.backward();
        try model.getLosses(l);
        try model.getGrads(g);
    }
    for (0..N) |i| {
        const masked_in_1 = tg[1][i] < 0;
        try testing.expectEqual(@as(f32, 0), if (masked_in_1) loss[1][i] else loss[2][i]);
        const kept = if (masked_in_1) loss[2][i] else loss[1][i];
        try testing.expectApproxEqRel(loss[0][i], kept, 1e-6);
        try testing.expect(loss[0][i] > 0);
    }
    var mx: f32 = 0;
    for (grad[0]) |x| mx = @max(mx, @abs(x));
    try testing.expect(mx > 0);
    for (grad[0], grad[1], grad[2]) |a, b, d| try testing.expectApproxEqAbs(a, b + d, 1e-5 * mx);
}

test "GPU loss and gradients match the CPU reference (head dim 64, long sequence)" {
    // T > 64 exercises multiple attention tiles; the window crosses tile boundaries. At the
    // real initialisation scale the f32 result agrees to ~4e-7 of each tensor's maximum.
    var c: Config = .{ .d_model = 128, .n_layers = 2, .n_heads = 2, .d_ff = 64, .seq_len = 150, .context = 90 };
    try compareWithReference(c, 2, 1, 1e-5);
    c.context = null;
    try compareWithReference(c, 1, 1, 1e-5);
}

test "FP16 direct activation pipeline matches f32 GPU forward and backward (D=32 and D=64)" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    if (!dev.hasFp16Tc()) return error.SkipZigTest;
    const cfgs = [_]Config{
        .{ .d_model = 128, .n_layers = 2, .n_heads = 4, .d_ff = 256, .seq_len = 96, .context = 48 },
        .{ .d_model = 128, .n_layers = 2, .n_heads = 2, .d_ff = 256, .seq_len = 96, .context = null },
    };
    for (cfgs) |c| {
        const B: usize = 2;
        const N = B * c.seq_len;
        try dev.setTf32(false);
        var m32 = try Model.init(gpa, &dev, c, B);
        defer m32.deinit();
        const p = try gpa.alloc(f32, m32.paramTotal());
        defer gpa.free(p);
        m32.initParams(p, 77);

        var rng = Rng.init(19);
        const u_in = try gpa.alloc(u32, N);
        defer gpa.free(u_in);
        const u_tg = try gpa.alloc(u32, N);
        defer gpa.free(u_tg);
        ref.testBatch(&rng, u_in, u_tg, B, c.seq_len);
        const in32 = try gpa.alloc(i32, N);
        defer gpa.free(in32);
        const tg32 = try gpa.alloc(i32, N);
        defer gpa.free(tg32);
        for (in32, u_in) |*a, b| a.* = @intCast(b);
        for (tg32, u_tg) |*a, b| a.* = @intCast(b);

        try m32.setParams(p);
        try m32.setBatch(in32, tg32);
        try m32.forward(true);
        try m32.backward();
        const l32 = try gpa.alloc(f32, N);
        defer gpa.free(l32);
        const g32 = try gpa.alloc(f32, m32.paramTotal());
        defer gpa.free(g32);
        try m32.getLosses(l32);
        try m32.getGrads(g32);

        try dev.setFp16Tc(true);
        var m16 = try Model.init(gpa, &dev, c, B);
        defer m16.deinit();
        try m16.setParams(p);
        try m16.setBatch(in32, tg32);
        try m16.forward(true);
        try m16.backward();
        const l16 = try gpa.alloc(f32, N);
        defer gpa.free(l16);
        const g16 = try gpa.alloc(f32, m16.paramTotal());
        defer gpa.free(g16);
        try m16.getLosses(l16);
        try m16.getGrads(g16);

        var s32: f64 = 0;
        var s16: f64 = 0;
        for (l32, l16) |a, b| {
            s32 += a;
            s16 += b;
        }
        try testing.expectApproxEqRel(s32 / @as(f64, @floatFromInt(N)), s16 / @as(f64, @floatFromInt(N)), 2e-3);
        for (m32.tensors) |ten| {
            var mx: f32 = 0;
            for (g32[ten.off..][0..ten.len()]) |x| mx = @max(mx, @abs(x));
            for (g32[ten.off..][0..ten.len()], g16[ten.off..][0..ten.len()]) |a, b| {
                try testing.expectApproxEqAbs(a, b, 8e-3 * @max(mx, 1e-4));
            }
        }
    }
}

test "N5 KV-cache forwardDecodeStep matches full forward with and without FastMem" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const cfgs = [_]Config{
        .{ .d_model = 128, .n_layers = 3, .n_heads = 4, .d_ff = 256, .seq_len = 24, .context = 8 },
        .{ .d_model = 128, .n_layers = 3, .n_heads = 2, .d_ff = 256, .seq_len = 24, .context = null },
        .{
            .d_model = 128,
            .n_layers = 3,
            .n_heads = 4,
            .d_ff = 256,
            .seq_len = 24,
            .context = null,
            .mem = .{ .heads = 8, .d_k = 16, .d_v = 8, .topk = 2, .soft_norm = true, .layer = 2 },
        },
    };
    for (cfgs) |c| {
        const B: usize = 2;
        const T: usize = c.seq_len;
        const V: usize = c.vocab_out;
        var model = try Model.init(gpa, &dev, c, B);
        defer model.deinit();
        const p = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(p);
        model.initParams(p, 42);
        try model.setParams(p);

        var rng = Rng.init(99);
        const u_in = try gpa.alloc(u32, B * T);
        defer gpa.free(u_in);
        const u_tg = try gpa.alloc(u32, B * T);
        defer gpa.free(u_tg);
        ref.testBatch(&rng, u_in, u_tg, B, T);
        const in32 = try gpa.alloc(i32, B * T);
        defer gpa.free(in32);
        const tg32 = try gpa.alloc(i32, B * T);
        defer gpa.free(tg32);
        for (in32, u_in) |*a, b| a.* = @intCast(b);
        for (tg32, u_tg) |*a, b| a.* = @intCast(b);

        if (c.mem.enabled()) {
            const se = c.mem.stateElems();
            const m_host = try gpa.alloc(f32, B * se);
            defer gpa.free(m_host);
            for (m_host) |*x| x.* = @floatCast((rng.uniform() - 0.5) * 0.6);
            try dev.upload(f32, model.fm.m_init.slice(0, B * se), m_host);
            model.setMemMode(B, T, false);
        }

        try model.setBatch(in32, tg32);
        try model.forward(false);
        const full_logits = try gpa.alloc(f32, B * T * V);
        defer gpa.free(full_logits);
        try dev.download(f32, full_logits, model.logits);

        var kv = try model.initKvCache(B, T);
        defer kv.deinit();
        const step_toks = try gpa.alloc(i32, B);
        defer gpa.free(step_toks);
        const step_logits = try gpa.alloc(f32, B * V);
        defer gpa.free(step_logits);
        for (0..T) |pos| {
            for (0..B) |b| step_toks[b] = in32[b * T + pos];
            try model.forwardDecodeStep(&kv, B, pos, step_toks, c.mem.enabled());
            try dev.download(f32, step_logits, model.logits.slice(0, B * V));
            for (0..B) |b| {
                const ref_row = full_logits[(b * T + pos) * V ..][0..V];
                const got_row = step_logits[b * V ..][0..V];
                for (ref_row, got_row) |r, g| try testing.expectApproxEqAbs(r, g, 1e-4);
            }
        }
    }
}

test "N5 kl_distill, anchor_grad, and fm_scale_banks match exact CPU reference" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const k = try ops.Kernels.load(&dev, 32);

    const N: usize = 6;
    const V: usize = 256;
    var rng = Rng.init(31415);
    const zs_h = try gpa.alloc(f32, N * V);
    defer gpa.free(zs_h);
    const zt_h = try gpa.alloc(f32, N * V);
    defer gpa.free(zt_h);
    for (zs_h, zt_h) |*s, *t_| {
        s.* = @floatCast((rng.uniform() - 0.5) * 3.0);
        t_.* = @floatCast((rng.uniform() - 0.5) * 3.0);
    }
    const tg_h = [_]i32{ -1, 17, 255, -1, 0, 128 };
    const zs_d = try dev.alloc(f32, N * V);
    defer dev.free(zs_d);
    const zt_d = try dev.alloc(f32, N * V);
    defer dev.free(zt_d);
    const tg_d = try dev.alloc(i32, N);
    defer dev.free(tg_d);
    const loss_d = try dev.alloc(f32, N);
    defer dev.free(loss_d);
    try dev.upload(f32, zt_d, zt_h);
    try dev.upload(i32, tg_d, &tg_h);

    const cases = [_]struct { alpha: f32, inv_temp: f32, kl_thresh: f32 }{
        .{ .alpha = 0.0, .inv_temp = 1.0, .kl_thresh = 0.0 },
        .{ .alpha = 0.3, .inv_temp = 1.0, .kl_thresh = 0.0 },
        .{ .alpha = 0.25, .inv_temp = 0.5, .kl_thresh = 0.0 },
        .{ .alpha = 0.0, .inv_temp = 1.0, .kl_thresh = 100.0 }, // masks all gradients while preserving loss
    };
    const gscale: f32 = 0.25;
    const loss_gpu = try gpa.alloc(f32, N);
    defer gpa.free(loss_gpu);
    const grad_gpu = try gpa.alloc(f32, N * V);
    defer gpa.free(grad_gpu);

    for (cases) |cs| {
        try dev.upload(f32, zs_d, zs_h);
        try dev.launch(k.kl_distill, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
            zs_d.ptr, zt_d.ptr, tg_d.ptr, loss_d.ptr, ci(N), ci(V), cs.alpha, cs.inv_temp, gscale, cs.kl_thresh,
        });
        try dev.download(f32, loss_gpu, loss_d);
        try dev.download(f32, grad_gpu, zs_d);

        const temp: f64 = 1.0 / @as(f64, cs.inv_temp);
        for (0..N) |n| {
            if (tg_h[n] < 0) {
                try testing.expectEqual(@as(f32, 0), loss_gpu[n]);
                for (0..V) |v| try testing.expectEqual(@as(f32, 0), grad_gpu[n * V + v]);
                continue;
            }
            var mt: f64 = -std.math.inf(f64);
            var ms: f64 = -std.math.inf(f64);
            var ms1: f64 = -std.math.inf(f64);
            for (0..V) |v| {
                mt = @max(mt, @as(f64, zt_h[n * V + v]) * cs.inv_temp);
                ms = @max(ms, @as(f64, zs_h[n * V + v]) * cs.inv_temp);
                ms1 = @max(ms1, @as(f64, zs_h[n * V + v]));
            }
            var st: f64 = 0;
            var ss: f64 = 0;
            var ss1: f64 = 0;
            for (0..V) |v| {
                st += @exp(@as(f64, zt_h[n * V + v]) * cs.inv_temp - mt);
                ss += @exp(@as(f64, zs_h[n * V + v]) * cs.inv_temp - ms);
                ss1 += @exp(@as(f64, zs_h[n * V + v]) - ms1);
            }
            const lse_t = mt + @log(st);
            const lse_s = ms + @log(ss);
            const lse_s1 = ms1 + @log(ss1);
            var kl: f64 = 0;
            for (0..V) |v| {
                const lpt = @as(f64, zt_h[n * V + v]) * cs.inv_temp - lse_t;
                const lps = @as(f64, zs_h[n * V + v]) * cs.inv_temp - lse_s;
                kl += @exp(lpt) * (lpt - lps);
            }
            const l_ce = lse_s1 - @as(f64, zs_h[n * V + @as(usize, @intCast(tg_h[n]))]);
            const l_ref = (1.0 - cs.alpha) * temp * temp * kl + cs.alpha * l_ce;
            try testing.expectApproxEqAbs(l_ref, loss_gpu[n], 1e-4);
            const masked_kl = cs.kl_thresh > 0 and kl < cs.kl_thresh;
            for (0..V) |v| {
                if (masked_kl) {
                    try testing.expectEqual(@as(f32, 0), grad_gpu[n * V + v]);
                    continue;
                }
                const pt = @exp(@as(f64, zt_h[n * V + v]) * cs.inv_temp - lse_t);
                const ps = @exp(@as(f64, zs_h[n * V + v]) * cs.inv_temp - lse_s);
                const ps1 = @exp(@as(f64, zs_h[n * V + v]) - lse_s1);
                const g_kl = temp * (ps - pt);
                const g_ce = ps1 - (if (@as(i32, @intCast(v)) == tg_h[n]) @as(f64, 1.0) else 0.0);
                const g_ref = gscale * ((1.0 - cs.alpha) * g_kl + cs.alpha * g_ce);
                try testing.expectApproxEqAbs(g_ref, grad_gpu[n * V + v], 1e-5);
            }
        }
    }

    // fm_scale_banks & anchor_grad
    const m_h = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const sc_h = [_]f32{ 0.5, 0.25 };
    const m_d = try dev.alloc(f32, 8);
    defer dev.free(m_d);
    const sc_d = try dev.alloc(f32, 2);
    defer dev.free(sc_d);
    try dev.upload(f32, m_d, &m_h);
    try dev.upload(f32, sc_d, &sc_h);
    try dev.launch(k.fm_scale_banks, grid1(8, 64), .{ 64, 1, 1 }, 0, .{ m_d.ptr, sc_d.ptr, ci(2), ci(4) });
    var m_out: [8]f32 = undefined;
    try dev.download(f32, &m_out, m_d);
    for (0..4) |i| try testing.expectApproxEqAbs(m_h[i] * 0.5, m_out[i], 1e-6);
    for (4..8) |i| try testing.expectApproxEqAbs(m_h[i] * 0.25, m_out[i], 1e-6);

    const p_h = [_]f32{ 3.0, -1.0, 2.0, 0.5 };
    const p0_h = [_]f32{ 1.0, 1.0, 2.0, -0.5 };
    const g_h = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    const p_d = try dev.alloc(f32, 4);
    defer dev.free(p_d);
    const p0_d = try dev.alloc(f32, 4);
    defer dev.free(p0_d);
    const g_d = try dev.alloc(f32, 4);
    defer dev.free(g_d);
    try dev.upload(f32, p_d, &p_h);
    try dev.upload(f32, p0_d, &p0_h);
    try dev.upload(f32, g_d, &g_h);
    try dev.launch(k.anchor_grad, grid1(4, 64), .{ 64, 1, 1 }, 0, .{ p_d.ptr, p0_d.ptr, g_d.ptr, @as(i64, 4), @as(f32, 0.1) });
    var g_out: [4]f32 = undefined;
    try dev.download(f32, &g_out, g_d);
    for (0..4) |i| try testing.expectApproxEqAbs(g_h[i] + 0.1 * (p_h[i] - p0_h[i]), g_out[i], 1e-6);
}
