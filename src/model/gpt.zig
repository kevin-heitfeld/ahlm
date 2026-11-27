//! GPU implementation of the byte Transformer (see config.zig): forward pass, manual backward
//! pass and AdamW. Matrix products use cuBLAS (TF32 tensor cores unless disabled), all other
//! operations use the kernels in kernels.cu. Verified against the CPU reference (ref.zig).

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const api = @import("../gpu/api.zig");
const cfgmod = @import("config.zig");
const perf = @import("../core/perf.zig");
const Config = cfgmod.Config;
const Layout = cfgmod.Layout;
const Tensor = cfgmod.Tensor;
const Device = gpu.Device;
const Buf = gpu.Buffer(f32);
const IBuf = gpu.Buffer(i32);
const Kernel = gpu.Kernel;

const kernels_src = @embedFile("kernels.cu");

const Kernels = struct {
    embed_fwd: Kernel,
    embed_bwd: Kernel,
    rmsnorm_fwd: Kernel,
    rmsnorm_bwd: Kernel,
    rope: Kernel,
    attn_fwd: Kernel,
    attn_bwd_pre: Kernel,
    attn_bwd_dq: Kernel,
    attn_bwd_dkv: Kernel,
    gelu_fwd: Kernel,
    gelu_bwd: Kernel,
    xent: Kernel,
    sumsq: Kernel,
    adamw: Kernel,

    fn load(dev: *Device, head_dim: u32) !Kernels {
        const m = try dev.compile("gpt", kernels_src);
        var k: Kernels = undefined;
        inline for (.{ "embed_fwd", "embed_bwd", "rmsnorm_fwd", "rmsnorm_bwd", "rope", "attn_bwd_pre", "gelu_fwd", "gelu_bwd", "xent", "sumsq", "adamw" }) |name| {
            @field(k, name) = try m.get(dev, name);
        }
        if (head_dim == 32) {
            k.attn_fwd = try m.get(dev, "attn_fwd_32");
            k.attn_bwd_dq = try m.get(dev, "attn_bwd_dq_32");
            k.attn_bwd_dkv = try m.get(dev, "attn_bwd_dkv_32");
        } else {
            k.attn_fwd = try m.get(dev, "attn_fwd_64");
            k.attn_bwd_dq = try m.get(dev, "attn_bwd_dq_64");
            k.attn_bwd_dkv = try m.get(dev, "attn_bwd_dkv_64");
        }
        return k;
    }
};

const LayerActs = struct {
    h1: Buf,
    r1: Buf,
    qkv: Buf,
    o: Buf,
    lse: Buf,
    x_mid: Buf,
    h2: Buf,
    r2: Buf,
    a: Buf,
    u: Buf,
};

pub const AdamW = struct {
    lr: f32 = 1e-3,
    beta1: f32 = 0.9,
    beta2: f32 = 0.95,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.1,
    /// Global gradient-norm clipping threshold (0 = off).
    clip: f32 = 1.0,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    c: Config,
    lay: Layout,
    B: usize,
    T: usize,
    N: usize,
    k: Kernels,
    params: Buf,
    grads: Buf,
    adam_m: Buf,
    adam_v: Buf,
    inputs: IBuf,
    targets: IBuf,
    xs: []Buf,
    acts: []LayerActs,
    hf: Buf,
    rf: Buf,
    logits: Buf,
    loss_tok: Buf,
    dx: Buf,
    dh: Buf,
    dO: Buf,
    dqkv: Buf,
    du: Buf,
    dvec: Buf,
    scalar: Buf,
    step: u64 = 0,
    /// All device allocations, freed in deinit.
    owned: std.ArrayList(Buf),

    pub fn init(gpa: std.mem.Allocator, dev: *Device, c: Config, B: usize) !Model {
        try c.validate();
        if (c.d_model > 512) return error.InvalidConfig; // rmsnorm_bwd register budget
        var self: Model = undefined;
        self.gpa = gpa;
        self.dev = dev;
        self.c = c;
        self.lay = try Layout.init(gpa, c);
        errdefer self.lay.deinit(gpa);
        self.B = B;
        self.T = c.seq_len;
        self.N = B * c.seq_len;
        self.owned = .empty;
        errdefer self.freeAll();
        self.k = try Kernels.load(dev, c.headDim());

        const N = self.N;
        const d: usize = c.d_model;
        const ff: usize = c.d_ff;
        const H: usize = c.n_heads;
        const L: usize = c.n_layers;
        self.params = try self.buf(self.lay.total);
        self.grads = try self.buf(self.lay.total);
        self.adam_m = try self.buf(self.lay.total);
        self.adam_v = try self.buf(self.lay.total);
        self.inputs = try dev.alloc(i32, N);
        errdefer dev.free(self.inputs);
        self.targets = try dev.alloc(i32, N);
        errdefer dev.free(self.targets);
        self.xs = try gpa.alloc(Buf, L + 1);
        errdefer gpa.free(self.xs);
        for (self.xs) |*x| x.* = try self.buf(N * d);
        self.acts = try gpa.alloc(LayerActs, L);
        errdefer gpa.free(self.acts);
        for (self.acts) |*a| {
            a.* = .{
                .h1 = try self.buf(N * d),
                .r1 = try self.buf(N),
                .qkv = try self.buf(N * 3 * d),
                .o = try self.buf(N * d),
                .lse = try self.buf(N * H),
                .x_mid = try self.buf(N * d),
                .h2 = try self.buf(N * d),
                .r2 = try self.buf(N),
                .a = try self.buf(N * ff),
                .u = try self.buf(N * ff),
            };
        }
        self.hf = try self.buf(N * d);
        self.rf = try self.buf(N);
        self.logits = try self.buf(N * c.vocab_out);
        self.loss_tok = try self.buf(N);
        self.dx = try self.buf(N * d);
        self.dh = try self.buf(N * d);
        self.dO = try self.buf(N * d);
        self.dqkv = try self.buf(N * 3 * d);
        self.du = try self.buf(N * ff);
        self.dvec = try self.buf(N * H);
        self.scalar = try self.buf(1);
        self.step = 0;
        try dev.zero(f32, self.adam_m);
        try dev.zero(f32, self.adam_v);
        return self;
    }

    fn buf(self: *Model, n: usize) !Buf {
        const b = try self.dev.alloc(f32, n);
        errdefer self.dev.free(b);
        try self.owned.append(self.gpa, b);
        return b;
    }

    fn freeAll(self: *Model) void {
        for (self.owned.items) |b| self.dev.free(b);
        self.owned.deinit(self.gpa);
    }

    pub fn deinit(self: *Model) void {
        self.freeAll();
        self.dev.free(self.inputs);
        self.dev.free(self.targets);
        self.gpa.free(self.xs);
        self.gpa.free(self.acts);
        self.lay.deinit(self.gpa);
    }

    /// Bytes of device memory held by the model.
    pub fn deviceBytes(self: *const Model) usize {
        var n: usize = 2 * self.N * @sizeOf(i32);
        for (self.owned.items) |b| n += b.bytes();
        return n;
    }

    fn t(self: *Model, b: Buf, tensor: Tensor) Buf {
        _ = self;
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

    /// Upload a batch: `inputs` and `targets` hold B*T symbols each (inputs may contain BOS).
    pub fn setBatch(self: *Model, inputs: []const i32, targets: []const i32) !void {
        std.debug.assert(inputs.len == self.N and targets.len == self.N);
        try self.dev.upload(i32, self.inputs, inputs);
        try self.dev.upload(i32, self.targets, targets);
    }

    /// Per-token losses (nats) of the last forward pass.
    pub fn getLosses(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.loss_tok);
    }

    fn grid1(n: usize, block: usize) [3]u32 {
        return .{ @intCast((n + block - 1) / block), 1, 1 };
    }

    fn window(self: *const Model, l: usize) c_int {
        const w = self.c.layerWindow(@intCast(l));
        return @intCast(@min(@as(u64, w), self.T));
    }

    /// Forward pass over the current batch. With `want_grad`, the logits buffer is replaced by
    /// d(mean loss)/d(logits) for the backward pass.
    pub fn forward(self: *Model, want_grad: bool) !void {
        const z = perf.zone("gpt.forward");
        defer z.end();
        const dev = self.dev;
        const k = self.k;
        const c = self.c;
        const N = self.N;
        const d: usize = c.d_model;
        const ff: usize = c.d_ff;
        const H: usize = c.n_heads;
        const D: usize = c.headDim();
        const ci = struct {
            fn f(x: usize) c_int {
                return @intCast(x);
            }
        }.f;
        const P = self.params;

        try dev.launch(k.embed_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, self.t(P, self.lay.emb).ptr, self.xs[0].ptr, ci(N), ci(d) });
        const att_grid = [3]u32{ @intCast((self.T + 63) / 64), @intCast(H), @intCast(self.B) };
        for (self.lay.layers, self.acts, 0..) |lp, a, l| {
            const x = self.xs[l];
            try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ x.ptr, self.t(P, lp.g1).ptr, a.h1.ptr, a.r1.ptr, ci(N), ci(d), c.eps });
            try dev.gemm(false, false, N, 3 * d, d, 1, a.h1, self.t(P, lp.wqkv), 0, a.qkv);
            try dev.launch(k.rope, grid1(N * H * D / 2, 256), .{ 256, 1, 1 }, 0, .{ a.qkv.ptr, ci(N), ci(self.T), ci(H), ci(D), c.rope_base, @as(f32, 1) });
            try dev.launch(k.attn_fwd, att_grid, .{ 64, 1, 1 }, 0, .{ a.qkv.ptr, a.o.ptr, a.lse.ptr, ci(self.T), ci(H), self.window(l) });
            try dev.copy(f32, a.x_mid, x);
            try dev.gemm(false, false, N, d, d, 1, a.o, self.t(P, lp.wo), 1, a.x_mid);
            try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ a.x_mid.ptr, self.t(P, lp.g2).ptr, a.h2.ptr, a.r2.ptr, ci(N), ci(d), c.eps });
            try dev.gemm(false, false, N, ff, d, 1, a.h2, self.t(P, lp.w1), 0, a.a);
            try dev.launch(k.gelu_fwd, grid1(N * ff, 256), .{ 256, 1, 1 }, 0, .{ a.a.ptr, a.u.ptr, @as(i64, @intCast(N * ff)) });
            const x_out = self.xs[l + 1];
            try dev.copy(f32, x_out, a.x_mid);
            try dev.gemm(false, false, N, d, ff, 1, a.u, self.t(P, lp.w2), 1, x_out);
        }
        const xl = self.xs[c.n_layers];
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ xl.ptr, self.t(P, self.lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, c.vocab_out, d, 1, self.hf, self.t(P, self.lay.wout), 0, self.logits);
        const gscale: f32 = if (want_grad) 1.0 / @as(f32, @floatFromInt(N)) else 0;
        try dev.launch(k.xent, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.logits.ptr, self.targets.ptr, self.loss_tok.ptr, ci(N), ci(c.vocab_out), gscale });
    }

    /// Backward pass (after `forward(true)`): writes d(mean loss)/d(params) into `grads`.
    pub fn backward(self: *Model) !void {
        const z = perf.zone("gpt.backward");
        defer z.end();
        const dev = self.dev;
        const k = self.k;
        const c = self.c;
        const N = self.N;
        const d: usize = c.d_model;
        const ff: usize = c.d_ff;
        const H: usize = c.n_heads;
        const D: usize = c.headDim();
        const V: usize = c.vocab_out;
        const ci = struct {
            fn f(x: usize) c_int {
                return @intCast(x);
            }
        }.f;
        const P = self.params;
        const G = self.grads;
        const lay = &self.lay;
        const rms_blocks: u32 = @intCast(@min((N + 7) / 8, @as(usize, dev.sm_count) * 8));
        const rms_shared: u32 = @intCast(8 * d * @sizeOf(f32));

        try dev.zero(f32, G);
        try dev.gemm(true, false, d, V, N, 1, self.hf, self.logits, 0, self.t(G, lay.wout));
        try dev.gemm(false, true, N, d, V, 1, self.logits, self.t(P, lay.wout), 0, self.dh);
        try dev.zero(f32, self.dx);
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.xs[c.n_layers].ptr, self.t(P, lay.gf).ptr, self.rf.ptr, self.dh.ptr, self.dx.ptr, self.t(G, lay.gf).ptr, ci(N), ci(d) });

        const att_grid = [3]u32{ @intCast((self.T + 63) / 64), @intCast(H), @intCast(self.B) };
        var l: usize = c.n_layers;
        while (l > 0) {
            l -= 1;
            const lp = lay.layers[l];
            const a = self.acts[l];
            // MLP
            try dev.gemm(false, true, N, ff, d, 1, self.dx, self.t(P, lp.w2), 0, self.du);
            try dev.gemm(true, false, ff, d, N, 1, a.u, self.dx, 0, self.t(G, lp.w2));
            try dev.launch(k.gelu_bwd, grid1(N * ff, 256), .{ 256, 1, 1 }, 0, .{ a.a.ptr, self.du.ptr, @as(i64, @intCast(N * ff)) });
            try dev.gemm(true, false, d, ff, N, 1, a.h2, self.du, 0, self.t(G, lp.w1));
            try dev.gemm(false, true, N, d, ff, 1, self.du, self.t(P, lp.w1), 0, self.dh);
            try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ a.x_mid.ptr, self.t(P, lp.g2).ptr, a.r2.ptr, self.dh.ptr, self.dx.ptr, self.t(G, lp.g2).ptr, ci(N), ci(d) });
            // attention
            try dev.gemm(false, true, N, d, d, 1, self.dx, self.t(P, lp.wo), 0, self.dO);
            try dev.gemm(true, false, d, d, N, 1, a.o, self.dx, 0, self.t(G, lp.wo));
            try dev.launch(k.attn_bwd_pre, grid1(N * H, 256), .{ 256, 1, 1 }, 0, .{ a.o.ptr, self.dO.ptr, self.dvec.ptr, ci(N), ci(self.T), ci(H), ci(D) });
            try dev.launch(k.attn_bwd_dq, att_grid, .{ 64, 1, 1 }, 0, .{ a.qkv.ptr, self.dO.ptr, a.lse.ptr, self.dvec.ptr, self.dqkv.ptr, ci(self.T), ci(H), self.window(l) });
            try dev.launch(k.attn_bwd_dkv, att_grid, .{ 64, 1, 1 }, 0, .{ a.qkv.ptr, self.dO.ptr, a.lse.ptr, self.dvec.ptr, self.dqkv.ptr, ci(self.T), ci(H), self.window(l) });
            try dev.launch(k.rope, grid1(N * H * D / 2, 256), .{ 256, 1, 1 }, 0, .{ self.dqkv.ptr, ci(N), ci(self.T), ci(H), ci(D), c.rope_base, @as(f32, -1) });
            try dev.gemm(true, false, d, 3 * d, N, 1, a.h1, self.dqkv, 0, self.t(G, lp.wqkv));
            try dev.gemm(false, true, N, d, 3 * d, 1, self.dqkv, self.t(P, lp.wqkv), 0, self.dh);
            try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.xs[l].ptr, self.t(P, lp.g1).ptr, a.r1.ptr, self.dh.ptr, self.dx.ptr, self.t(G, lp.g1).ptr, ci(N), ci(d) });
        }
        const emb_blocks = [3]u32{ c.vocab_in, @intCast((d + 127) / 128), 1 };
        try dev.launch(k.embed_bwd, emb_blocks, .{ 128, 1, 1 }, 0, .{ self.inputs.ptr, self.dx.ptr, self.t(G, lay.emb).ptr, ci(N), ci(d) });
    }

    /// One AdamW update with global-norm clipping. Returns the gradient norm before clipping.
    pub fn optimizerStep(self: *Model, hp: AdamW) !f32 {
        const z = perf.zone("gpt.optimizer");
        defer z.end();
        const dev = self.dev;
        try dev.zero(f32, self.scalar);
        try dev.launch(self.k.sumsq, .{ dev.sm_count * 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.grads.ptr, @as(i64, @intCast(self.lay.total)), self.scalar.ptr });
        var sq: [1]f32 = undefined;
        try dev.download(f32, &sq, self.scalar);
        const norm = @sqrt(sq[0]);
        const gscale: f32 = if (hp.clip > 0 and norm > hp.clip) hp.clip / norm else 1;
        self.step += 1;
        const s: f32 = @floatFromInt(self.step);
        const bc1 = 1 - std.math.pow(f32, hp.beta1, s);
        const bc2 = 1 - std.math.pow(f32, hp.beta2, s);
        const Ctx = struct {
            m: *Model,
            hp: AdamW,
            bc1: f32,
            bc2: f32,
            gscale: f32,
            fn f(ctx: @This(), tensor: Tensor) !void {
                const mm = ctx.m;
                const n = tensor.len();
                try mm.dev.launch(mm.k.adamw, grid1(n, 256), .{ 256, 1, 1 }, 0, .{
                    mm.t(mm.params, tensor).ptr, mm.t(mm.grads, tensor).ptr,                             mm.t(mm.adam_m, tensor).ptr, mm.t(mm.adam_v, tensor).ptr,
                    @as(i64, @intCast(n)),       ctx.hp.lr,                                              ctx.hp.beta1,                ctx.hp.beta2,
                    ctx.hp.eps,                  if (tensor.decay) ctx.hp.weight_decay else @as(f32, 0), ctx.bc1,                     ctx.bc2,
                    ctx.gscale,
                });
            }
        };
        try self.lay.forEach(Ctx{ .m = self, .hp = hp, .bc1 = bc1, .bc2 = bc2, .gscale = gscale }, Ctx.f);
        return norm;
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
    try dev.checkBlas(dev.blas.cublasSetMathMode(dev.blas_handle, api.CUBLAS_DEFAULT_MATH));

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
    const loss_ref = try r.lossAndGrad(p64, inputs, targets, g64);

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

test "GPU loss and gradients match the CPU reference (head dim 64, long sequence)" {
    // T > 64 exercises multiple attention tiles; the window crosses tile boundaries. At the
    // real initialisation scale the f32 result agrees to ~4e-7 of each tensor's maximum.
    var c: Config = .{ .d_model = 128, .n_layers = 2, .n_heads = 2, .d_ff = 64, .seq_len = 150, .context = 90 };
    try compareWithReference(c, 2, 1, 1e-5);
    c.context = null;
    try compareWithReference(c, 1, 1, 1e-5);
}
