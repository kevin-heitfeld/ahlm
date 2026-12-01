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
    k: ops.Kernels,
    arena: ops.DevArena,
    params: Buf,
    grads: Buf,
    adam_m: Buf,
    adam_v: Buf,
    inputs: IBuf,
    targets: IBuf,
    enc: stackmod.Stack,
    main: stackmod.Stack,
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
    hf: Buf,
    rf: Buf,
    logits: Buf,
    loss_tok: Buf,
    dx: Buf,
    dh: Buf,
    scalar: Buf,
    aux: auxmod.Aux,
    step: u64 = 0,
    // per-step host state
    Tc: usize = 1,
    chunks: usize = 0,
    ratio_loss: f64 = 0,
    dp_extra: f32 = 0,
    host_counts: []i32,
    host_prob: []f32,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, c: bc.BdetConfig, B: usize) !Model {
        try c.validate();
        var self: Model = undefined;
        self.gpa = gpa;
        self.dev = dev;
        self.c = c;
        self.lay = try bc.Layout.init(gpa, c);
        errdefer self.lay.deinit(gpa);
        self.B = B;
        self.T = c.seq_len;
        self.N = B * c.seq_len;
        self.step = 0;
        self.Tc = 1;
        self.chunks = 0;
        self.ratio_loss = 0;
        self.dp_extra = 0;
        self.arena = .{ .gpa = gpa, .dev = dev };
        errdefer self.arena.deinit();
        self.k = try ops.Kernels.load(dev, c.headDim());
        self.host_counts = try gpa.alloc(i32, B);
        errdefer gpa.free(self.host_counts);
        self.host_prob = try gpa.alloc(f32, self.N);
        errdefer gpa.free(self.host_prob);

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
        var w_dec: [64]u32 = @splat(c.dec_window);
        var w_main: [64]u32 = @splat(std.math.maxInt(u32));
        self.enc = try stackmod.Stack.init(gpa, a, dims, self.lay.enc, w_enc[0..c.enc_layers]);
        errdefer self.enc.deinit(gpa);
        self.main = try stackmod.Stack.init(gpa, a, dims, self.lay.main, w_main[0..c.main_layers]);
        errdefer self.main.deinit(gpa);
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
        self.ccount = try a.i32s(B);
        self.zs = try a.f32s(N * d);
        self.dzs = try a.f32s(N * d);
        self.hf = try a.f32s(N * d);
        self.rf = try a.f32s(N);
        self.logits = try a.f32s(N * 256);
        self.loss_tok = try a.f32s(N);
        self.dx = try a.f32s(N * d);
        self.dh = try a.f32s(N * d);
        self.scalar = try a.f32s(1);
        self.aux = try auxmod.Aux.init(gpa, a, c.aux, d, N, self.lay.aux);
        errdefer self.aux.deinit();
        try dev.zero(f32, self.adam_m);
        try dev.zero(f32, self.adam_v);
        return self;
    }

    pub fn deinit(self: *Model) void {
        self.aux.deinit();
        self.enc.deinit(self.gpa);
        self.main.deinit(self.gpa);
        self.dec.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.free(self.host_counts);
        self.gpa.free(self.host_prob);
        self.lay.deinit(self.gpa);
    }

    pub fn deviceBytes(self: *const Model) usize {
        return self.arena.bytes();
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
    }

    pub fn getParams(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.params);
    }

    pub fn getGrads(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.grads);
    }

    pub fn setBatch(self: *Model, inputs: []const i32, targets: []const i32) !void {
        std.debug.assert(inputs.len == self.N and targets.len == self.N);
        try self.dev.upload(i32, self.inputs, inputs);
        try self.dev.upload(i32, self.targets, targets);
    }

    pub fn getLosses(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.loss_tok);
    }

    /// Mean chunk length (bytes per chunk) of the last forward pass.
    pub fn bytesPerChunk(self: *const Model) f64 {
        return @as(f64, @floatFromInt(self.N)) / @as(f64, @floatFromInt(@max(1, self.chunks)));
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

        try dev.launch(k.embed_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, lay.emb).ptr, self.enc.input().ptr, ci(N), ci(d) });
        try self.enc.forward(dev, k, P);
        const h = self.enc.output();
        try dev.gemm(false, false, N, d, d, 1, h, t(P, lay.wq), 0, self.qr);
        try dev.gemm(false, false, N, d, d, 1, h, t(P, lay.wk), 0, self.kr);
        try dev.launch(k.route_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qr.ptr, self.kr.ptr, self.prob.ptr, ci(B), ci(T), ci(d) });
        try dev.launch(k.segment_scan, grid1(B, 64), .{ 64, 1, 1 }, 0, .{ self.prob.ptr, self.bnd.ptr, self.cid.ptr, self.cstart.ptr, self.ccount.ptr, ci(B), ci(T), ci(c.n_max) });
        try dev.download(i32, self.host_counts, self.ccount);
        var Tc: usize = 1;
        var chunks: usize = 0;
        for (self.host_counts) |n| {
            Tc = @max(Tc, @as(usize, @intCast(n)));
            chunks += @intCast(n);
        }
        self.Tc = Tc;
        self.chunks = chunks;

        self.main.dims.T = Tc;
        try dev.launch(k.gather_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, self.main.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try self.main.forward(dev, k, P);
        if (self.aux.nh > 0) try self.aux.forward(dev, k, P, self.main.output(), self.main.input(), self.ccount, self.host_counts, B, Tc, want_grad);
        try dev.launch(k.ema_fwd, grid1(B * d, 128), .{ 128, 1, 1 }, 0, .{ self.main.output().ptr, self.prob.ptr, self.cstart.ptr, self.ccount.ptr, self.zs.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try dev.launch(k.dechunk_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.zs.ptr, self.cid.ptr, self.dec.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try self.dec.forward(dev, k, P);
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, 256, d, 1, self.hf, t(P, lay.wout), 0, self.logits);
        const gscale: f32 = if (want_grad) 1.0 / @as(f32, @floatFromInt(N)) else 0;
        try dev.launch(k.xent, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.logits.ptr, self.targets.ptr, self.loss_tok.ptr, ci(N), ci(256), gscale });

        // ratio loss (F = chunks / bytes is treated as a constant, as in H-Net)
        try dev.download(f32, self.host_prob, self.prob);
        var G: f64 = 0;
        for (self.host_prob) |v| G += v;
        const nf: f64 = @floatFromInt(N);
        G /= nf;
        const F = @as(f64, @floatFromInt(chunks)) / nf;
        const R: f64 = c.target_ratio;
        self.ratio_loss = R / (R - 1) * ((R - 1) * F * G + (1 - F) * (1 - G));
        self.dp_extra = @floatCast(c.ratio_weight * R / (R - 1) * ((R - 1) * F - (1 - F)) / nf);
    }

    pub fn backward(self: *Model) !void {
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

        try dev.zero(f32, G);
        try dev.zero(f32, self.dprob);
        // head, final norm, decoder
        try dev.gemm(true, false, d, 256, N, 1, self.hf, self.logits, 0, t(G, lay.wout));
        try dev.gemm(false, true, N, d, 256, 1, self.logits, t(P, lay.wout), 0, self.dh);
        try dev.zero(f32, self.dx);
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.rf.ptr, self.dh.ptr, self.dx.ptr, t(G, lay.gf).ptr, ci(N), ci(d) });
        try self.dec.backward(dev, k, P, G, self.ws, self.dx); // dx = d y
        // dechunk: dh = dy (residual), dzs, dp (straight-through confidence)
        try dev.zero(f32, self.dzs.slice(0, B * Tc * d));
        try dev.launch(k.dechunk_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dx.ptr, self.zs.ptr, self.cid.ptr, self.bnd.ptr, self.dzs.ptr, self.dprob.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try dev.copy(f32, self.dh, self.dx);
        // smoothing -> d(main output) into dx (reused as chunk gradient buffer [B, Tc, d])
        const dmain = self.dx.slice(0, B * Tc * d);
        try dev.launch(k.ema_bwd, grid1(B * d, 128), .{ 128, 1, 1 }, 0, .{ self.main.output().ptr, self.zs.ptr, self.prob.ptr, self.cstart.ptr, self.ccount.ptr, self.dzs.ptr, dmain.ptr, self.dprob.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        if (self.aux.nh > 0) try self.aux.backward(dev, P, G, self.main.output(), dmain, B * Tc);
        try self.main.backward(dev, k, P, G, self.ws, dmain);
        try dev.launch(k.scatter_add_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ dmain.ptr, self.cstart.ptr, self.ccount.ptr, self.dh.ptr, ci(B), ci(T), ci(Tc), ci(d) });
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
        const emb_blocks = [3]u32{ 257, @intCast((d + 127) / 128), 1 };
        try dev.launch(k.embed_bwd, emb_blocks, .{ 128, 1, 1 }, 0, .{ self.inputs.ptr, self.dh.ptr, t(G, lay.emb).ptr, ci(N), ci(d) });
    }

    pub fn optimizerStep(self: *Model, hp: ops.AdamW) !f32 {
        const z = perf.zone("bdet.optimizer");
        defer z.end();
        self.step += 1;
        var h = hp;
        if (self.c.aux.probe) h.norm_len = self.lay.aux_off; // probes do not affect the model
        return ops.adamwStep(self.dev, &self.k, self.lay.tensors, self.params, self.grads, self.adam_m, self.adam_v, self.scalar, self.step, h);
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
    const T = c.seq_len;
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

    var inputs: [B * 13]u32 = undefined;
    var targets: [B * 13]u32 = undefined;
    var rng = Rng.init(3);
    ref.testBatch(&rng, &inputs, &targets, B, T);
    var in32: [B * 13]i32 = undefined;
    var tg32: [B * 13]i32 = undefined;
    for (&in32, inputs) |*a, b| a.* = @intCast(b);
    for (&tg32, targets) |*a, b| a.* = @intCast(b);

    var r = ref_bdet.RefBdet.init(gpa, c, lay, B, T);
    defer r.deinit();
    const g64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(g64);
    const res = try r.lossAndGrad(p64, &inputs, &targets, g64);

    try model.setParams(p32);
    try model.setBatch(&in32, &tg32);
    try model.forward(true);
    try model.backward();
    try testing.expectEqual(res.chunks, model.chunks);
    var losses: [B * 13]f32 = undefined;
    try model.getLosses(&losses);
    var ce: f64 = 0;
    for (losses) |x| ce += x;
    ce /= @floatFromInt(B * T);
    try testing.expectApproxEqRel(res.ce, ce, 1e-5);
    const aux_in_loss = if (c.aux.probe) 0 else res.aux;
    try testing.expectApproxEqRel(res.loss - res.ce - aux_in_loss, c.ratio_weight * model.ratio_loss, 1e-5);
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
