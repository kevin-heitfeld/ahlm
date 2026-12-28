//! GPU implementation of HPGM with one latent level (M4), see hpgm_config.zig for the model.
//! Same interface as gpt.Model / bdet.Model so the training driver can use it, plus the
//! estimator schedule, the noise source and per-step statistics. Verified against
//! ref_hpgm.zig (straight-through mode).
//!
//! The main network runs on a packed [B, Tc, d] segment tensor, Tc = most segments of any
//! sequence in the batch (read back once per forward pass), as in B-det.

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const ops = @import("ops.zig");
const stackmod = @import("stack.zig");
const hc = @import("hpgm_config.zig");
const perf = @import("../core/perf.zig");
const Device = gpu.Device;
const Buf = ops.Buf;
const IBuf = ops.IBuf;
const Tensor = @import("config.zig").Tensor;
const grid1 = ops.grid1;
const ci = ops.ci;

pub const NoiseMode = enum {
    /// Fresh noise from `noise_seed` on every forward pass.
    sample,
    /// Zero noise: posterior means and thresholded boundaries (q > 1/2).
    mean,
    /// Use the noise buffers as they are (tests upload their own).
    fixed,
};

/// Sums over the last forward pass, in nats per byte (beta = 1, no free bits).
pub const Stats = struct {
    ce: f64,
    klb: f64,
    klz: f64,
    segments: usize,
    bytes: usize,

    pub fn elbo(s: Stats) f64 {
        return s.ce + s.klb + s.klz;
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    c: hc.HpgmConfig,
    lay: hc.Layout,
    B: usize,
    T: usize,
    N: usize,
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
    post: stackmod.Stack,
    main: stackmod.Stack,
    dec: stackmod.Stack,
    ws: stackmod.Workspace,
    // noise
    logi: Buf,
    eps: Buf,
    // posterior
    xin: Buf,
    rxi: Buf,
    xb: Buf,
    xz: Buf,
    lq_raw: Buf,
    lq: Buf,
    qz: Buf,
    // segmentation
    cnt: IBuf,
    valid: IBuf,
    y: Buf,
    mend: IBuf,
    start: IBuf,
    kid: IBuf,
    dec_lo: IBuf,
    fixed_ends: IBuf,
    lq_own: Buf,
    sf_cost: Buf,
    sf_r: Buf,
    sf_base: Buf,
    cstart: IBuf,
    ccount: IBuf,
    // latents
    zhat: Buf,
    zbar: Buf,
    zprev: Buf,
    hm: Buf,
    u_bc: Buf,
    un: Buf,
    ru: Buf,
    pz: Buf,
    kl: Buf,
    lwz: Buf,
    // decoder and hazard
    hf: Buf,
    rf: Buf,
    logits: Buf,
    loss_tok: Buf,
    v: Buf,
    vn: Buf,
    rv: Buf,
    ha: Buf,
    hg: Buf,
    lp_raw: Buf,
    lp: Buf,
    klb: Buf,
    lwb: Buf,
    dlp: Buf,
    dlq: Buf,
    code_len: Buf,
    // backward scratch
    dx: Buf,
    dh: Buf,
    du: Buf,
    dv: Buf,
    dtmp: Buf,
    dxin: Buf,
    dseg: Buf,
    dqz: Buf,
    dpz: Buf,
    dzb: Buf,
    dzprev: Buf,
    dzhat: Buf,
    dys: Buf,
    zcat_marg: Buf,
    ones: Buf,
    scalar: Buf,
    step: u64 = 0,
    // per-step host state
    sched: hc.Schedule = .{},
    noise_mode: NoiseMode = .sample,
    /// Oracle segmentation (diagnostic): the posterior boundaries are the uploaded ends.
    use_fixed: bool = false,
    /// Diagnostic / generation: bypass q(z) and use uploaded zhat directly.
    use_override_z: bool = false,
    noise_seed: u64 = 1,
    Tc: usize = 1,
    segments: usize = 0,
    host_counts: []i32,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, c: hc.HpgmConfig, B: usize) !Model {
        try c.validate();
        if (c.relaxed) return error.InvalidConfig; // the relaxed forward pass is CPU-only
        var self: Model = undefined;
        self.gpa = gpa;
        self.dev = dev;
        self.c = c;
        self.lay = try hc.Layout.init(gpa, c);
        errdefer self.lay.deinit(gpa);
        self.B = B;
        self.T = c.seq_len;
        self.N = B * c.seq_len;
        self.step = 0;
        self.sched = .{};
        self.noise_mode = .sample;
        self.use_fixed = false;
        self.use_override_z = false;
        self.noise_seed = 1;
        self.Tc = 1;
        self.segments = 0;
        self.arena = .{ .gpa = gpa, .dev = dev };
        errdefer self.arena.deinit();
        self.k = try ops.Kernels.load(dev, c.headDim());
        self.host_counts = try gpa.alloc(i32, B);
        errdefer gpa.free(self.host_counts);

        const N = self.N;
        const d: usize = c.d_model;
        const dz: usize = c.d_z;
        const zpd: usize = c.zParamDim();
        const dh: usize = c.d_hazard;
        const a = &self.arena;
        const total = self.lay.total;
        self.params = try a.f32s(total);
        self.grads = try a.f32s(total);
        self.adam_m = try a.f32s(total);
        self.adam_v = try a.f32s(total);
        self.inputs = try a.i32s(N);
        self.targets = try a.i32s(N);
        const dims: stackmod.Dims = .{ .B = B, .T = self.T, .d = d, .H = c.n_heads, .ff = c.d_ff, .rope_base = c.rope_base, .eps = c.eps };
        const w_enc: [64]u32 = @splat(c.enc_window);
        const w_post: [64]u32 = @splat(c.post_window);
        const w_dec: [64]u32 = @splat(c.dec_window);
        const w_main: [64]u32 = @splat(std.math.maxInt(u32));
        self.enc = try stackmod.Stack.init(gpa, a, dims, self.lay.enc, w_enc[0..c.enc_layers]);
        errdefer self.enc.deinit(gpa);
        self.post = try stackmod.Stack.init(gpa, a, dims, self.lay.post, w_post[0..c.post_layers]);
        errdefer self.post.deinit(gpa);
        self.main = try stackmod.Stack.init(gpa, a, dims, self.lay.main, w_main[0..c.main_layers]);
        errdefer self.main.deinit(gpa);
        self.dec = try stackmod.Stack.init(gpa, a, dims, self.lay.dec, w_dec[0..c.dec_layers]);
        errdefer self.dec.deinit(gpa);
        self.ws = try stackmod.Workspace.init(a, N, d, c.d_ff, c.n_heads);

        self.logi = try a.f32s(N);
        self.eps = try a.f32s(N * dz);
        self.xin = try a.f32s(N * d);
        self.rxi = try a.f32s(N);
        self.xb = try a.f32s(N * d);
        self.xz = try a.f32s(N * d);
        self.lq_raw = try a.f32s(N);
        self.lq = try a.f32s(N);
        self.qz = try a.f32s(N * zpd);
        self.cnt = try a.i32s(N);
        self.valid = try a.i32s(N);
        self.y = try a.f32s(N);
        self.mend = try a.i32s(N);
        self.start = try a.i32s(N);
        self.kid = try a.i32s(N);
        self.dec_lo = try a.i32s(N);
        self.fixed_ends = try a.i32s(N);
        self.lq_own = try a.f32s(N);
        self.sf_cost = try a.f32s(N);
        self.sf_r = try a.f32s(N);
        self.sf_base = try a.f32s(c.n_max);
        if (c.dec_segment != null) self.dec.dims.lo = self.dec_lo;
        self.cstart = try a.i32s(N);
        self.ccount = try a.i32s(B);
        self.zhat = try a.f32s(N * dz);
        self.zbar = try a.f32s(N * dz);
        self.zprev = try a.f32s(N * dz);
        self.hm = try a.f32s(N * d);
        self.u_bc = try a.f32s(N * d);
        self.un = try a.f32s(N * d);
        self.ru = try a.f32s(N);
        self.pz = try a.f32s(N * zpd);
        self.kl = try a.f32s(N);
        self.lwz = try a.f32s(N);
        self.hf = try a.f32s(N * d);
        self.rf = try a.f32s(N);
        self.logits = try a.f32s(N * 256);
        self.loss_tok = try a.f32s(N);
        self.v = try a.f32s(N * d);
        self.vn = try a.f32s(N * d);
        self.rv = try a.f32s(N);
        self.ha = try a.f32s(N * dh);
        self.hg = try a.f32s(N * dh);
        self.lp_raw = try a.f32s(N);
        self.lp = try a.f32s(N);
        self.klb = try a.f32s(N);
        self.lwb = try a.f32s(N);
        self.dlp = try a.f32s(N);
        self.dlq = try a.f32s(N);
        self.code_len = try a.f32s(N);
        self.dx = try a.f32s(N * d);
        self.dh = try a.f32s(N * d);
        self.du = try a.f32s(N * d);
        self.dv = try a.f32s(N * d);
        self.dtmp = try a.f32s(N * @max(d, dh));
        self.dxin = try a.f32s(N * d);
        self.dseg = try a.f32s(N * d);
        self.dqz = try a.f32s(N * zpd);
        self.dpz = try a.f32s(N * zpd);
        self.dzb = try a.f32s(N * dz);
        self.dzprev = try a.f32s(N * dz);
        self.dzhat = try a.f32s(N * dz);
        self.dys = try a.f32s(N);
        self.zcat_marg = try a.f32s(dz);
        self.ones = try a.f32s(N);
        self.scalar = try a.f32s(1);
        {
            const host = try gpa.alloc(f32, N);
            defer gpa.free(host);
            @memset(host, 1);
            try dev.upload(f32, self.ones, host);
        }
        self.opt = try ops.OptimState.init(gpa, dev, self.lay.tensors, self.lay.total);
        errdefer self.opt.deinit();
        try dev.zero(f32, self.adam_m);
        try dev.zero(f32, self.adam_v);
        return self;
    }

    pub fn deinit(self: *Model) void {
        self.opt.deinit();
        self.enc.deinit(self.gpa);
        self.post.deinit(self.gpa);
        self.main.deinit(self.gpa);
        self.dec.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.free(self.host_counts);
        self.lay.deinit(self.gpa);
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
        hc.initParams(&self.lay, self.c, host, seed);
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
        try self.dev.upload(i32, self.inputs, inputs);
        try self.dev.upload(i32, self.targets, targets);
    }

    /// Oracle segmentation: q puts (nearly) all mass on these segment ends (1 = a segment
    /// ends with byte t), so the bound stays valid; forced ends still apply. The posterior
    /// boundary parameters get no gradient while this is on (the trainer freezes them).
    pub fn setFixedEnds(self: *Model, ends: []const i32) !void {
        try self.dev.upload(i32, self.fixed_ends, ends);
        self.use_fixed = true;
    }

    /// Diagnostic / prior generation: upload candidate latents zhat [N, d_z] and bypass q(z).
    pub fn setOverrideZ(self: *Model, zhat: []const f32) !void {
        try self.dev.upload(f32, self.zhat, zhat);
        self.use_override_z = true;
    }

    pub fn setSchedule(self: *Model, s: hc.Schedule) void {
        self.sched = s;
    }

    pub fn setNoiseSeed(self: *Model, seed: u64) void {
        self.noise_seed = seed;
    }

    /// Upload noise and switch to `.fixed` (tests).
    pub fn setNoise(self: *Model, logi: []const f32, eps: []const f32) !void {
        try self.dev.upload(f32, self.logi, logi);
        try self.dev.upload(f32, self.eps, eps);
        self.noise_mode = .fixed;
    }

    /// Per-position code lengths of the bound (nats, beta = 1): CE_t + boundary KL_t + the
    /// latent KL of a segment on its first byte. Their sum is -ELBO.
    pub fn getLosses(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.code_len);
    }

    /// Per-position weighted training objective (nats) under the current schedule.
    pub fn getTrainLosses(self: *Model, host: []f32) !void {
        const s = self.sched;
        const sf_fb: f32 = if (s.sf_no_fb_tax) 0.0 else s.free_bits;
        try self.dev.launch(self.k.hpgm_train_cost, grid1(self.N, 256), .{ 256, 1, 1 }, 0, .{
            self.loss_tok.ptr, self.klb.ptr, self.kl.ptr,    self.lq.ptr,      self.start.ptr, self.valid.ptr,
            s.beta_m,          s.beta_z,     sf_fb,          s.rate_mu,        self.sf_cost.ptr, ci(self.N),
        });
        try self.dev.download(f32, host, self.sf_cost);
    }

    /// Posterior expected boundary rate of the last forward pass: (forced ends + sum of q over
    /// free positions) / N (downloads two per-position buffers).
    pub fn expectedRate(self: *Model) !f64 {
        const N = self.N;
        const lq = try self.gpa.alloc(f32, N);
        defer self.gpa.free(lq);
        const valid = try self.gpa.alloc(i32, N);
        defer self.gpa.free(valid);
        try self.dev.download(f32, lq, self.lq);
        try self.dev.download(i32, valid, self.valid);
        var s: f64 = 0;
        for (lq, valid) |x, v| s += if (v == 0) 1 else 1 / (1 + @exp(-@as(f64, x)));
        return s / @as(f64, @floatFromInt(N));
    }

    /// Mean segment length (bytes per segment) of the last forward pass.
    pub fn bytesPerChunk(self: *const Model) f64 {
        return @as(f64, @floatFromInt(self.N)) / @as(f64, @floatFromInt(@max(1, self.segments)));
    }

    /// Rate decomposition of the last forward pass (downloads per-position buffers).
    pub fn stats(self: *Model) !Stats {
        const N = self.N;
        const buf = try self.gpa.alloc(f32, 3 * N);
        defer self.gpa.free(buf);
        const st = try self.gpa.alloc(i32, N);
        defer self.gpa.free(st);
        try self.dev.download(f32, buf[0..N], self.loss_tok);
        try self.dev.download(f32, buf[N .. 2 * N], self.klb);
        try self.dev.download(f32, buf[2 * N ..], self.kl);
        try self.dev.download(i32, st, self.start);
        var ce: f64 = 0;
        var klb: f64 = 0;
        var klz: f64 = 0;
        for (0..N) |i| {
            ce += buf[i];
            klb += buf[N + i];
            if (st[i] != 0) klz += buf[2 * N + i];
        }
        const nf: f64 = @floatFromInt(N);
        return .{ .ce = ce / nf, .klb = klb / nf, .klz = klz / nf, .segments = self.segments, .bytes = N };
    }

    pub fn forward(self: *Model, want_grad: bool) !void {
        const z = perf.zone("hpgm.forward");
        defer z.end();
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const lay = &self.lay;
        const B = self.B;
        const T = self.T;
        const N = self.N;
        const d: usize = c.d_model;
        const dz: usize = c.d_z;
        const zpd: usize = c.zParamDim();
        const dh: usize = c.d_hazard;
        const P = self.params;
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);
        const nf: f32 = @floatFromInt(N);

        switch (self.noise_mode) {
            .sample => try dev.launch(if (c.z_cat) k.hpgm_noise_cat else k.hpgm_noise, grid1(N * dz, 256), .{ 256, 1, 1 }, 0, .{ self.logi.ptr, self.eps.ptr, ci(N), ci(N * dz), self.noise_seed }),
            .mean => {
                try dev.zero(f32, self.logi);
                try dev.zero(f32, self.eps);
            },
            .fixed => {},
        }
        // encoders
        try dev.launch(k.embed_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, lay.emb).ptr, self.enc.input().ptr, ci(N), ci(d) });
        try self.enc.forward(dev, k, P);
        const h = self.enc.output();
        try dev.copy(f32, self.post.input(), h);
        try self.post.forward(dev, k, P);
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.post.output().ptr, t(P, lay.g_xi).ptr, self.xin.ptr, self.rxi.ptr, ci(N), ci(d), c.eps });
        // posterior boundary head
        try dev.launch(k.hpgm_shift_rows, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.xb.ptr, ci(B), ci(T), ci(d), ci(1 + c.lookahead) });
        try dev.gemm(false, false, N, 1, d, 1, self.xb, t(P, lay.w_qb), 0, self.lq_raw);
        // segmentation under q
        try dev.launch(k.hpgm_scan, grid1(B, 64), .{ 64, 1, 1 }, 0, .{
            self.lq_raw.ptr,                                          self.logi.ptr,   t(P, lay.b_q).ptr,     self.lq.ptr,    self.cnt.ptr,    self.valid.ptr,
            self.y.ptr,                                               self.mend.ptr,   self.start.ptr,        self.kid.ptr,   self.cstart.ptr, self.ccount.ptr,
            ci(B),                                                    ci(T),           ci(c.n_max),           self.sched.tau, self.dec_lo.ptr, if (c.dec_segment) |w| ci(w) else @as(c_int, -1),
            if (self.use_fixed) self.fixed_ends.ptr else @as(u64, 0), self.lq_own.ptr, self.sched.oracle_mix,
        });
        try dev.download(i32, self.host_counts, self.ccount);
        var Tc: usize = 1;
        var segs: usize = 0;
        for (self.host_counts) |n| {
            Tc = @max(Tc, @as(usize, @intCast(n)));
            segs += @intCast(n);
        }
        self.Tc = Tc;
        self.segments = segs;
        // posterior latent head
        if (c.pool_z) {
            try dev.zero(f32, self.xz);
            try dev.launch(k.hpgm_pool_z_fwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.cstart.ptr, self.ccount.ptr, self.xz.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        } else {
            try dev.launch(k.hpgm_shift_rows, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.xz.ptr, ci(B), ci(T), ci(d), ci(c.z_lookahead) });
        }
        try dev.gemm(false, false, N, zpd, d, 1, self.xz, t(P, lay.w_qz), 0, self.qz);
        // latents
        if (!self.use_override_z) {
            if (c.z_cat)
                try dev.launch(k.hpgm_zhat_cat_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.zhat.ptr, ci(N), ci(dz) })
            else
                try dev.launch(k.hpgm_zhat_fwd, grid1(N * dz, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.zhat.ptr, ci(N), ci(dz) });
        }
        try dev.launch(k.hpgm_zbar_fwd, grid1(B * dz, 64), .{ 64, 1, 1 }, 0, .{ self.zhat.ptr, self.start.ptr, self.zbar.ptr, self.zprev.ptr, ci(B), ci(T), ci(dz) });
        // main network over segments
        if (c.strict or c.pool_main) try dev.zero(f32, self.hm) else try dev.copy(f32, self.hm, h);
        try dev.gemm(false, false, N, d, dz, 1, self.zprev, t(P, lay.w_zm), 1, self.hm);
        self.main.dims.T = Tc;
        try dev.launch(k.gather_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ self.hm.ptr, self.cstart.ptr, self.ccount.ptr, self.main.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
        if (!c.strict and c.pool_main)
            try dev.launch(k.hpgm_pool_main_fwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, self.main.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try self.main.forward(dev, k, P);
        try dev.launch(k.hpgm_seg_bcast, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.main.output().ptr, self.kid.ptr, self.u_bc.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        // prior over latents, KL
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.u_bc.ptr, t(P, lay.g_u).ptr, self.un.ptr, self.ru.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, zpd, d, 1, self.un, t(P, lay.w_pz), 0, self.pz);
        if (c.z_cat)
            try dev.launch(k.hpgm_kl_cat_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, self.pz.ptr, t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, self.zhat.ptr, self.kl.ptr, self.lwz.ptr, ci(N), ci(dz) })
        else
            try dev.launch(k.hpgm_kl_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, self.pz.ptr, t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, self.eps.ptr, self.zhat.ptr, self.kl.ptr, self.lwz.ptr, ci(N), ci(dz) });
        // decoder
        if (c.dec_bytes)
            try dev.launch(k.hpgm_add_shift, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.u_bc.ptr, h.ptr, self.dec.input().ptr, ci(B), ci(T), ci(d), ci(0) })
        else
            try dev.copy(f32, self.dec.input(), self.u_bc);
        try dev.gemm(false, false, N, d, dz, 1, self.zbar, t(P, lay.w_zd), 1, self.dec.input());
        try dev.launch(k.hpgm_pos_add, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.dec.input().ptr, t(P, lay.e_dpos).ptr, self.cnt.ptr, ci(N), ci(d) });
        try self.dec.forward(dev, k, P);
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, 256, d, 1, self.hf, t(P, lay.wout), 0, self.logits);
        const gscale: f32 = if (want_grad) 1.0 / nf else 0;
        try dev.launch(k.xent, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.logits.ptr, self.targets.ptr, self.loss_tok.ptr, ci(N), ci(256), gscale });
        // hazard
        try dev.launch(k.hpgm_add_shift, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.u_bc.ptr, h.ptr, self.v.ptr, ci(B), ci(T), ci(d), ci(1) });
        try dev.gemm(false, false, N, d, dz, 1, self.zbar, t(P, lay.w_zh), 1, self.v);
        try dev.launch(k.hpgm_pos_add, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.v.ptr, t(P, lay.e_hpos).ptr, self.cnt.ptr, ci(N), ci(d) });
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.v.ptr, t(P, lay.g_h).ptr, self.vn.ptr, self.rv.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, dh, d, 1, self.vn, t(P, lay.w_h1), 0, self.ha);
        try dev.launch(k.gelu_fwd, grid1(((N * dh) >> 2) + ((N * dh) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.ha.ptr, self.hg.ptr, @as(i64, @intCast(N * dh)) });
        try dev.gemm(false, false, N, 1, dh, 1, self.hg, t(P, lay.w_h2), 0, self.lp_raw);
        const bscale: f32 = if (want_grad) self.sched.beta_m / nf else 0;
        const rscale: f32 = if (want_grad) self.sched.rate_mu / nf else 0;
        const sampled_kl: c_int = if (c.pool_z) 1 else 0;
        try dev.launch(k.hpgm_boundary, grid1(N, 256), .{ 256, 1, 1 }, 0, .{
            self.lq.ptr,  self.lp_raw.ptr, t(P, lay.b_p).ptr, self.cnt.ptr, self.valid.ptr, self.mend.ptr,
            bscale,       rscale,          sampled_kl,        self.lp.ptr,  self.klb.ptr,   self.lwb.ptr,
            self.dlp.ptr, self.dlq.ptr,    ci(N),
        });
        try dev.launch(k.hpgm_code_len, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.loss_tok.ptr, self.klb.ptr, self.kl.ptr, self.start.ptr, self.code_len.ptr, ci(N) });
    }

    pub fn backward(self: *Model) !void {
        const z = perf.zone("hpgm.backward");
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
        const dz: usize = c.d_z;
        const zpd: usize = c.zParamDim();
        const dh: usize = c.d_hazard;
        const P = self.params;
        const G = self.grads;
        const nf: f32 = @floatFromInt(N);
        const rms_blocks: u32 = @intCast(@min((N + 7) / 8, @as(usize, dev.sm_count) * 8));
        const rms_shared: u32 = @intCast(8 * d * @sizeOf(f32));
        const h = self.enc.output();
        const tmp = self.dtmp.slice(0, N * d);

        try dev.zero(f32, G);
        // head, final norm, decoder -> dx = d(decoder input)
        try dev.gemm(true, false, d, 256, N, 1, self.hf, self.logits, 0, t(G, lay.wout));
        try dev.gemm(false, true, N, d, 256, 1, self.logits, t(P, lay.wout), 0, self.dh);
        try dev.zero(f32, self.dx);
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.rf.ptr, self.dh.ptr, self.dx.ptr, t(G, lay.gf).ptr, ci(N), ci(d) });
        try self.dec.backward(dev, k, P, G, self.ws, self.dx);
        if (c.dec_bytes) try dev.copy(f32, self.dh, self.dx) else try dev.zero(f32, self.dh);
        try dev.copy(f32, self.du, self.dx);
        try dev.gemm(false, true, N, dz, d, 1, self.dx, t(P, lay.w_zd), 0, self.dzb);
        try dev.gemm(true, false, dz, d, N, 1, self.zbar, self.dx, 0, t(G, lay.w_zd));
        const pos_blocks = [3]u32{ c.n_max, @intCast((d + 127) / 128), 1 };
        try dev.launch(k.hpgm_pos_bwd, pos_blocks, .{ 128, 1, 1 }, 0, .{ self.dx.ptr, self.cnt.ptr, t(G, lay.e_dpos).ptr, ci(N), ci(d) });
        // hazard
        const dhg = self.dtmp.slice(0, N * dh);
        try dev.gemm(true, false, dh, 1, N, 1, self.hg, self.dlp, 0, t(G, lay.w_h2));
        try dev.gemm(false, true, N, dh, 1, 1, self.dlp, t(P, lay.w_h2), 0, dhg);
        try dev.launch(k.gelu_bwd, grid1(((N * dh) >> 2) + ((N * dh) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.ha.ptr, dhg.ptr, @as(i64, @intCast(N * dh)) });
        try dev.gemm(true, false, d, dh, N, 1, self.vn, dhg, 0, t(G, lay.w_h1));
        try dev.gemm(false, true, N, d, dh, 1, dhg, t(P, lay.w_h1), 0, self.dxin); // dxin as scratch: d vn
        try dev.zero(f32, self.dv);
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.v.ptr, t(P, lay.g_h).ptr, self.rv.ptr, self.dxin.ptr, self.dv.ptr, t(G, lay.g_h).ptr, ci(N), ci(d) });
        try dev.launch(k.hpgm_shift_rows_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.dv.ptr, self.dh.ptr, ci(B), ci(T), ci(d), ci(1) });
        try dev.launch(k.hpgm_add_inplace, grid1(((N * d) >> 2) + ((N * d) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.du.ptr, self.dv.ptr, ci(N * d) });
        try dev.gemm(false, true, N, dz, d, 1, self.dv, t(P, lay.w_zh), 1, self.dzb);
        try dev.gemm(true, false, dz, d, N, 1, self.zbar, self.dv, 0, t(G, lay.w_zh));
        try dev.launch(k.hpgm_pos_bwd, pos_blocks, .{ 128, 1, 1 }, 0, .{ self.dv.ptr, self.cnt.ptr, t(G, lay.e_hpos).ptr, ci(N), ci(d) });
        // latent KL: dqz (KL part), dpz, dys
        try dev.launch(if (c.z_cat) k.hpgm_kl_cat_bwd else k.hpgm_kl_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{
            self.qz.ptr,            self.pz.ptr,          t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, self.kl.ptr,  self.start.ptr,
            self.sched.beta_z / nf, self.sched.free_bits, self.dqz.ptr,       self.dpz.ptr,       self.dys.ptr, ci(N),
            ci(dz),
        });
        try dev.gemm(true, false, 1, zpd, N, 1, self.ones, self.dpz, 0, t(G, lay.b_pz));
        try dev.gemm(true, false, d, zpd, N, 1, self.un, self.dpz, 0, t(G, lay.w_pz));
        try dev.gemm(false, true, N, d, zpd, 1, self.dpz, t(P, lay.w_pz), 0, tmp);
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.u_bc.ptr, t(P, lay.g_u).ptr, self.ru.ptr, tmp.ptr, self.du.ptr, t(G, lay.g_u).ptr, ci(N), ci(d) });
        // main network: segment sums of du -> d(main output)
        const dmain = self.dseg.slice(0, B * Tc * d);
        try dev.launch(k.hpgm_seg_sum, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ self.du.ptr, self.cstart.ptr, self.ccount.ptr, dmain.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try self.main.backward(dev, k, P, G, self.ws, dmain);
        if (!c.strict) {
            if (c.pool_main)
                try dev.launch(k.hpgm_pool_main_bwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ dmain.ptr, self.cstart.ptr, self.ccount.ptr, self.dh.ptr, ci(B), ci(T), ci(Tc), ci(d) })
            else
                try dev.launch(k.scatter_add_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ dmain.ptr, self.cstart.ptr, self.ccount.ptr, self.dh.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        }
        try dev.zero(f32, tmp);
        try dev.launch(k.scatter_add_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ dmain.ptr, self.cstart.ptr, self.ccount.ptr, tmp.ptr, ci(B), ci(T), ci(Tc), ci(d) });
        try dev.gemm(false, true, N, dz, d, 1, tmp, t(P, lay.w_zm), 0, self.dzprev);
        try dev.gemm(true, false, dz, d, N, 1, self.zprev, tmp, 0, t(G, lay.w_zm));
        // copy/update recursion, straight-through into the boundary logits
        try dev.launch(k.hpgm_zbar_bwd, grid1(B * 32, 64), .{ 64, 1, 1 }, 0, .{ self.dzb.ptr, self.dzprev.ptr, self.zhat.ptr, self.zbar.ptr, self.start.ptr, self.dzhat.ptr, self.dys.ptr, ci(B), ci(T), ci(dz) });
        const mixing = self.use_fixed and self.sched.imitate and self.sched.oracle_mix > 0;
        if (self.use_fixed and self.sched.imitate and !mixing)
            try dev.launch(k.hpgm_imitate, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.lq_own.ptr, self.fixed_ends.ptr, self.valid.ptr, 1.0 / nf, self.dlq.ptr, ci(N) })
        else if (self.sched.freeze_boundaries)
            try dev.zero(f32, self.dlq)
        else if (self.sched.sf_horizon > 0) {
            // score function: dlq keeps the direct (analytic KL + rate) part and gets the reward term
            // computed from the exact weighted training objective under the current schedule.
            const s = self.sched;
            const sf_fb: f32 = if (s.sf_no_fb_tax) 0.0 else s.free_bits;
            try dev.launch(k.hpgm_train_cost, grid1(N, 256), .{ 256, 1, 1 }, 0, .{
                self.loss_tok.ptr, self.klb.ptr, self.kl.ptr, self.lq.ptr, self.start.ptr, self.valid.ptr,
                s.beta_m,          s.beta_z,     sf_fb,       s.rate_mu,   self.sf_cost.ptr, ci(N),
            });
            try dev.launch(k.hpgm_sf_reward, grid1(N, 256), .{ 256, 1, 1 }, 0, .{
                self.sf_cost.ptr, self.lq.ptr,  self.mend.ptr, self.valid.ptr, self.cstart.ptr, self.kid.ptr,
                s.beta_m,         s.rate_mu,    @as(c_int, if (c.pool_z) 1 else 0),
                self.sf_r.ptr,    ci(B),        ci(T),         ci(s.sf_horizon),
            });
            try dev.launch(k.hpgm_sf_baseline, .{ c.n_max, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.sf_r.ptr, self.cnt.ptr, self.valid.ptr, self.sf_base.ptr, ci(N) });
            try dev.launch(k.hpgm_sf_apply, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.sf_r.ptr, self.sf_base.ptr, self.lq.ptr, self.mend.ptr, self.cnt.ptr, self.valid.ptr, 1.0 / nf, self.dlq.ptr, ci(N) });
        } else try dev.launch(k.hpgm_st_bwd, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.dys.ptr, self.y.ptr, self.valid.ptr, 1.0 / self.sched.tau, self.dlq.ptr, ci(B), ci(T) });
        if (mixing) try dev.launch(k.hpgm_mix_grad, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.lq_own.ptr, self.fixed_ends.ptr, self.valid.ptr, self.sched.oracle_mix, 1.0 / nf, self.dlq.ptr, ci(N) });
        // posterior heads
        if (c.z_cat) {
            try dev.launch(k.hpgm_zhat_cat_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.dzhat.ptr, 1.0 / self.sched.tau, self.dqz.ptr, ci(N), ci(dz) });
            if (self.sched.z_cat_bal > 0 and self.segments > 0) {
                try dev.zero(f32, self.zcat_marg);
                try dev.launch(k.hpgm_zcat_marg, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.start.ptr, self.zcat_marg.ptr, ci(N), ci(dz) });
                const inv_segs: f32 = 1.0 / @as(f32, @floatFromInt(self.segments));
                try dev.launch(k.hpgm_zcat_bal_bwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.start.ptr, self.zcat_marg.ptr, inv_segs, self.sched.z_cat_bal / nf, self.dqz.ptr, ci(N), ci(dz) });
            }
        } else try dev.launch(k.hpgm_zhat_bwd, grid1(N * dz, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.dzhat.ptr, self.dqz.ptr, ci(N), ci(dz) });
        try dev.gemm(true, false, 1, zpd, N, 1, self.ones, self.dqz, 0, t(G, lay.b_qz));
        try dev.gemm(true, false, d, zpd, N, 1, self.xz, self.dqz, 0, t(G, lay.w_qz));
        try dev.gemm(false, true, N, d, zpd, 1, self.dqz, t(P, lay.w_qz), 0, tmp);
        try dev.zero(f32, self.dxin);
        if (c.pool_z)
            try dev.launch(k.hpgm_pool_z_bwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ tmp.ptr, self.cstart.ptr, self.ccount.ptr, self.dxin.ptr, ci(B), ci(T), ci(Tc), ci(d) })
        else
            try dev.launch(k.hpgm_shift_rows_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ tmp.ptr, self.dxin.ptr, ci(B), ci(T), ci(d), ci(c.z_lookahead) });
        try dev.launch(k.hpgm_count_bias_grad, .{ c.n_max, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.dlq.ptr, self.cnt.ptr, self.valid.ptr, t(G, lay.b_q).ptr, ci(N) });
        try dev.launch(k.hpgm_count_bias_grad, .{ c.n_max, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.dlp.ptr, self.cnt.ptr, self.valid.ptr, t(G, lay.b_p).ptr, ci(N) });
        try dev.gemm(true, false, d, 1, N, 1, self.xb, self.dlq, 0, t(G, lay.w_qb));
        try dev.gemm(false, true, N, d, 1, 1, self.dlq, t(P, lay.w_qb), 0, tmp);
        try dev.launch(k.hpgm_shift_rows_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ tmp.ptr, self.dxin.ptr, ci(B), ci(T), ci(d), ci(1 + c.lookahead) });
        // posterior encoder
        try dev.zero(f32, self.dv);
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.post.output().ptr, t(P, lay.g_xi).ptr, self.rxi.ptr, self.dxin.ptr, self.dv.ptr, t(G, lay.g_xi).ptr, ci(N), ci(d) });
        try self.post.backward(dev, k, P, G, self.ws, self.dv);
        try dev.launch(k.hpgm_add_inplace, grid1(((N * d) >> 2) + ((N * d) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.dh.ptr, self.dv.ptr, ci(N * d) });
        // encoder and embedding
        try self.enc.backward(dev, k, P, G, self.ws, self.dh);
        try dev.launch(k.embed_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, self.dh.ptr, t(G, lay.emb).ptr, ci(N), ci(d) });
        _ = h;
    }

    pub fn optimizerStep(self: *Model, hp: ops.AdamW) !f32 {
        const z = perf.zone("hpgm.optimizer");
        defer z.end();
        self.step += 1;
        return self.opt.step(&self.k, self.params, self.grads, self.adam_m, self.adam_v, self.scalar, self.step, hp);
    }

    pub fn takeGradNormSum(self: *Model) !f64 {
        return self.opt.takeGradNormSum();
    }
};

// ------------------------------------------------------------------ tests

const testing = std.testing;
const ref = @import("ref.zig");
const ref_hpgm = @import("ref_hpgm.zig");
const Rng = @import("../core/rng.zig").Rng;

test "HPGM GPU loss and gradients match the CPU reference (straight-through, B-res)" {
    try gpuCheck(.{});
}

test "HPGM GPU loss and gradients match the CPU reference (B-strict, segment-masked decoder)" {
    try gpuCheck(.{ .strict = true, .dec_segment = 1 });
}

test "HPGM GPU loss and gradients match the CPU reference (B-strict, frozen boundaries)" {
    try gpuCheck(.{ .strict = true, .freeze = true });
}

test "HPGM GPU loss and gradients match the CPU reference (boundary lookahead 3)" {
    try gpuCheck(.{ .lookahead = 3 });
}

test "HPGM GPU loss and gradients match the CPU reference (boundary lookahead 0)" {
    try gpuCheck(.{ .lookahead = 0 });
}

test "HPGM GPU loss and gradients match the CPU reference (decoder without bytes)" {
    try gpuCheck(.{ .dec_bytes = false });
}

test "HPGM GPU loss and gradients match the CPU reference (pool_main)" {
    try gpuCheck(.{ .pool_main = true });
}

test "HPGM GPU loss and gradients match the CPU reference (pool_z, frozen boundaries)" {
    try gpuCheck(.{ .pool_z = true, .freeze = true });
}

test "HPGM GPU loss and gradients match the CPU reference (categorical z_cat, B-res)" {
    try gpuCheck(.{ .z_cat = true });
}

test "HPGM GPU loss and gradients match the CPU reference (categorical z_cat, B-strict)" {
    try gpuCheck(.{ .z_cat = true, .strict = true });
}

test "HPGM GPU loss and gradients match the CPU reference (categorical z_cat + z_cat_bal)" {
    try gpuCheck(.{ .z_cat = true, .z_cat_bal = 0.6 });
}

fn gpuCheck(vr: ref_hpgm.Variant) !void {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    var c = ref_hpgm.test_config;
    c.strict = vr.strict;
    c.pool_main = vr.pool_main;
    c.pool_z = vr.pool_z;
    c.z_cat = vr.z_cat;
    c.dec_segment = vr.dec_segment;
    c.dec_bytes = vr.dec_bytes;
    c.lookahead = vr.lookahead;
    const B = 2;
    const T = ref_hpgm.test_config.seq_len;
    const N = B * T;
    const dz: usize = c.d_z;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const lay = &model.lay;
    const p64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(p64);
    ref_hpgm.testParams(lay, c, p64, 7);
    const p32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(p32);
    for (p32, p64) |*a, b| a.* = @floatCast(b);
    for (p64, p32) |*a, b| a.* = b; // identical (f32-representable) parameters on both sides

    var inputs: [N]u32 = undefined;
    var targets: [N]u32 = undefined;
    var rng = Rng.init(3);
    ref.testBatch(&rng, &inputs, &targets, B, T);
    var in32: [N]i32 = undefined;
    var tg32: [N]i32 = undefined;
    for (&in32, inputs) |*a, b| a.* = @intCast(b);
    for (&tg32, targets) |*a, b| a.* = @intCast(b);
    var logi: [N]f64 = undefined;
    var eps: [N * 4]f64 = undefined;
    if (vr.z_cat) ref_hpgm.testNoiseCat(&rng, &logi, &eps) else ref_hpgm.testNoise(&rng, &logi, &eps);
    var logi32: [N]f32 = undefined;
    var eps32: [N * 4]f32 = undefined;
    for (&logi32, &logi) |*a, *b| {
        a.* = @floatCast(b.*);
        b.* = a.*;
    }
    for (&eps32, &eps) |*a, *b| {
        a.* = @floatCast(b.*);
        b.* = a.*;
    }
    const sched: hc.Schedule = .{ .beta_m = 0.7, .beta_z = 0.9, .free_bits = 0, .tau = 0.7, .freeze_boundaries = vr.freeze, .rate_mu = -0.3, .z_cat_bal = vr.z_cat_bal };

    var r = ref_hpgm.RefHpgm.init(gpa, c, lay, B, T);
    defer r.deinit();
    const g64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(g64);
    const res = try r.lossAndGrad(p64, &inputs, &targets, .{ .logi = &logi, .eps = &eps }, sched, null, g64);
    try testing.expect(res.segments > B + 2 and res.segments < N - 2);

    try model.setParams(p32);
    try model.setBatch(&in32, &tg32);
    try model.setNoise(&logi32, &eps32);
    model.setSchedule(sched);
    try model.forward(true);
    try model.backward();
    try testing.expectEqual(res.segments, model.segments);
    var mend: [N]i32 = undefined;
    try dev.download(i32, &mend, model.mend);
    for (mend, r.last.mend) |a, b| try testing.expectEqual(@as(i32, b), a);
    const st = try model.stats();
    try testing.expectApproxEqRel(res.ce, st.ce, 1e-5);
    try testing.expectApproxEqRel(res.klb, st.klb, 1e-4);
    try testing.expectApproxEqRel(res.klz, st.klz, 1e-4);
    var losses: [N]f32 = undefined;
    try model.getLosses(&losses);
    var tot: f64 = 0;
    for (losses) |x| tot += x;
    try testing.expectApproxEqRel(res.ce + res.klb + res.klz, tot / @as(f64, @floatFromInt(N)), 1e-5);
    _ = dz;

    const g32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(g32);
    try model.getGrads(g32);
    for (lay.tensors) |tensor| {
        var mx: f64 = 0;
        for (g64[tensor.off..][0..tensor.len()]) |x| mx = @max(mx, @abs(x));
        for (g32[tensor.off..][0..tensor.len()], g64[tensor.off..][0..tensor.len()], 0..) |a, b, i| {
            if (@abs(b - @as(f64, a)) > 1e-4 * mx + 1e-7) {
                std.debug.print("tensor off {d} ({d}x{d}) index {d}: gpu {e} ref {e} (max {e})\n", .{ tensor.off, tensor.rows, tensor.cols, i, a, b, mx });
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "HPGM GPU noise is reproducible and has the right moments" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    var c = ref_hpgm.test_config;
    c.seq_len = 4096;
    var model = try Model.init(gpa, &dev, c, 4);
    defer model.deinit();
    const N = model.N;
    const dz: usize = c.d_z;
    const k = &model.k;
    const out = try gpa.alloc(f32, N * dz);
    defer gpa.free(out);
    const out2 = try gpa.alloc(f32, N * dz);
    defer gpa.free(out2);
    try dev.launch(k.hpgm_noise, grid1(N * dz, 256), .{ 256, 1, 1 }, 0, .{ model.logi.ptr, model.eps.ptr, ci(N), ci(N * dz), @as(u64, 42) });
    try dev.download(f32, out, model.eps);
    try dev.launch(k.hpgm_noise, grid1(N * dz, 256), .{ 256, 1, 1 }, 0, .{ model.logi.ptr, model.eps.ptr, ci(N), ci(N * dz), @as(u64, 42) });
    try dev.download(f32, out2, model.eps);
    try testing.expectEqualSlices(f32, out, out2);
    var m1: f64 = 0;
    var m2: f64 = 0;
    for (out) |x| {
        m1 += x;
        m2 += x * x;
    }
    const n: f64 = @floatFromInt(out.len);
    // tolerances ~4 standard errors (n = 65536: sd of the mean 0.004, of the second moment 0.0055)
    try testing.expect(@abs(m1 / n) < 0.016 and @abs(m2 / n - 1) < 0.022);
    // logistic: mean 0, variance pi^2 / 3
    try dev.download(f32, out[0..N], model.logi);
    m1 = 0;
    m2 = 0;
    for (out[0..N]) |x| {
        m1 += x;
        m2 += x * x;
    }
    const nl: f64 = @floatFromInt(N);
    // n = 16384: sd of the mean 0.014, of the second moment 0.046
    try testing.expect(@abs(m1 / nl) < 0.06 and @abs(m2 / nl - std.math.pi * std.math.pi / 3.0) < 0.2);
}

test "HPGM categorical noise has no NaN/Inf across 1M draws and right Gumbel moments" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    var c = ref_hpgm.test_config;
    c.z_cat = true;
    c.d_z = 64;
    c.seq_len = 4096;
    var model = try Model.init(gpa, &dev, c, 4);
    defer model.deinit();
    const N = model.N;
    const dz: usize = c.d_z;
    const n_eps = N * dz; // 1,048,576 draws
    const k = &model.k;
    const out = try gpa.alloc(f32, n_eps);
    defer gpa.free(out);
    // Test multiple seeds to stress extreme 24-bit hash outputs (including x>>40 == 2^24-1)
    for ([_]u64{ 1, 42, 1234567 }) |seed| {
        try dev.launch(k.hpgm_noise_cat, grid1(n_eps, 256), .{ 256, 1, 1 }, 0, .{ model.logi.ptr, model.eps.ptr, ci(N), ci(n_eps), seed });
        try dev.download(f32, out, model.eps);
        var m1: f64 = 0;
        var m2: f64 = 0;
        for (out) |x| {
            try testing.expect(std.math.isFinite(x));
            m1 += x;
            m2 += x * x;
        }
        const nf: f64 = @floatFromInt(n_eps);
        const mean = m1 / nf;
        const variance = m2 / nf - mean * mean;
        // Gumbel(0, 1): mean = gamma ~= 0.5772, var = pi^2 / 6 ~= 1.6449
        try testing.expect(@abs(mean - 0.5772156649) < 0.02);
        try testing.expect(@abs(variance - std.math.pi * std.math.pi / 6.0) < 0.04);
        try dev.download(f32, out[0..N], model.logi);
        for (out[0..N]) |x| try testing.expect(std.math.isFinite(x));
    }
}

test "HPGM GPU oracle segmentation: segment ends follow the given ends" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const c = ref_hpgm.test_config;
    const B = 2;
    const T = c.seq_len;
    const N = B * T;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const p32 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p32);
    model.initParams(p32, 3);
    try model.setParams(p32);
    var inputs: [N]u32 = undefined;
    var targets: [N]u32 = undefined;
    var rng = Rng.init(8);
    ref.testBatch(&rng, &inputs, &targets, B, T);
    var in32: [N]i32 = undefined;
    var tg32: [N]i32 = undefined;
    for (&in32, inputs) |*a, b| a.* = @intCast(b);
    for (&tg32, targets) |*a, b| a.* = @intCast(b);
    try model.setBatch(&in32, &tg32);
    var ends: [N]i32 = @splat(0);
    for ([_]usize{ 1, 2, 5, 13 + 3, 13 + 4, 13 + 7 }) |e| ends[e] = 1;
    try model.setFixedEnds(&ends);
    model.setNoiseSeed(99);
    try model.forward(false);
    var mend: [N]i32 = undefined;
    try dev.download(i32, &mend, model.mend);
    for (0..B) |b| {
        var len: usize = 0;
        for (0..T) |t| {
            const i = b * T + t;
            len += 1;
            const forced = t == T - 1 or len >= c.n_max;
            try testing.expectEqual(@as(i32, @intFromBool(ends[i] != 0 or forced)), mend[i]);
            if (mend[i] != 0) len = 0;
        }
    }
    // gradual release: l = (1 - a) * oracle + a * own, own unchanged along the same segmentation
    var own0: [N]f32 = undefined;
    try dev.download(f32, &own0, model.lq_own);
    model.setSchedule(.{ .oracle_mix = 0.25 });
    try model.forward(false);
    var lq: [N]f32 = undefined;
    var own: [N]f32 = undefined;
    var valid: [N]i32 = undefined;
    try dev.download(f32, &lq, model.lq);
    try dev.download(f32, &own, model.lq_own);
    try dev.download(i32, &valid, model.valid);
    for (0..N) |i| {
        const o: f32 = if (ends[i] != 0) 12 else -12;
        try testing.expectApproxEqAbs(0.75 * o + 0.25 * own[i], lq[i], 1e-4);
    }
    // gradient blend: alpha * dlq + (1 - alpha) * scale * (sigmoid(own) - fixed) on free positions
    var dlq0: [N]f32 = undefined;
    for (&dlq0, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 7)) * 0.1 - 0.3;
    try dev.upload(f32, model.dlq, &dlq0);
    try dev.launch(model.k.hpgm_mix_grad, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ model.lq_own.ptr, model.fixed_ends.ptr, model.valid.ptr, @as(f32, 0.25), @as(f32, 0.5), model.dlq.ptr, ci(N) });
    var got: [N]f32 = undefined;
    try dev.download(f32, &got, model.dlq);
    for (0..N) |i| {
        var want: f32 = 0.25 * dlq0[i];
        if (valid[i] != 0) want += 0.75 * 0.5 * (1 / (1 + @exp(-own[i])) - @as(f32, @floatFromInt(ends[i])));
        try testing.expectApproxEqAbs(want, got[i], 1e-5);
    }
}

test "HPGM GPU score-function boundary gradient matches a CPU computation" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const c = ref_hpgm.test_config;
    const B = 2;
    const T = c.seq_len;
    const N = B * T;
    const H = 3;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const k = &model.k;
    var rng = Rng.init(21);
    var code: [N]f32 = undefined;
    var lq: [N]f32 = undefined;
    var dlq0: [N]f32 = undefined;
    var valid: [N]i32 = undefined;
    var cnt: [N]i32 = undefined;
    var mend: [N]i32 = undefined;
    for (0..N) |i| {
        code[i] = @floatCast(rng.uniform() * 3);
        lq[i] = @floatCast(rng.uniform() * 4 - 2);
        dlq0[i] = @floatCast(rng.uniform() - 0.5);
        valid[i] = @intFromBool(i % T != T - 1 and rng.uniform() < 0.9);
        cnt[i] = @intCast(1 + rng.below(c.n_max - 1));
        mend[i] = @intFromBool(rng.uniform() < 0.3);
    }
    try dev.upload(f32, model.code_len, &code);
    try dev.upload(f32, model.lq, &lq);
    try dev.upload(f32, model.dlq, &dlq0);
    try dev.upload(i32, model.valid, &valid);
    try dev.upload(i32, model.cnt, &cnt);
    try dev.upload(i32, model.mend, &mend);
    const nf: f32 = @floatFromInt(N);
    try dev.launch(k.hpgm_sf_reward, grid1(N, 256), .{ 256, 1, 1 }, 0, .{
        model.code_len.ptr, model.lq.ptr, model.mend.ptr, model.valid.ptr, model.cstart.ptr, model.kid.ptr,
        @as(f32, 1.0),      @as(f32, 0.0), @as(c_int, 0),
        model.sf_r.ptr,     ci(B),        ci(T),          ci(H),
    });
    try dev.launch(k.hpgm_sf_baseline, .{ c.n_max, 1, 1 }, .{ 256, 1, 1 }, 0, .{ model.sf_r.ptr, model.cnt.ptr, model.valid.ptr, model.sf_base.ptr, ci(N) });
    try dev.launch(k.hpgm_sf_apply, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ model.sf_r.ptr, model.sf_base.ptr, model.lq.ptr, model.mend.ptr, model.cnt.ptr, model.valid.ptr, 1.0 / nf, model.dlq.ptr, ci(N) });
    var got: [N]f32 = undefined;
    try dev.download(f32, &got, model.dlq);
    // CPU
    var R: [N]f64 = @splat(0);
    for (0..B) |b| for (0..T) |t| {
        const i = b * T + t;
        if (valid[i] == 0) continue;
        var u = t + 1;
        while (u <= @min(t + H, T - 1)) : (u += 1) R[i] += code[b * T + u];
    };
    var sum: [4]f64 = @splat(0);
    var num: [4]f64 = @splat(0);
    for (0..N) |i| if (valid[i] != 0) {
        sum[@intCast(cnt[i] - 1)] += R[i];
        num[@intCast(cnt[i] - 1)] += 1;
    };
    for (0..N) |i| {
        var want: f64 = dlq0[i];
        if (valid[i] != 0) {
            const ci_: usize = @intCast(cnt[i] - 1);
            const q = 1 / (1 + @exp(-@as(f64, lq[i])));
            want += (@as(f64, @floatFromInt(mend[i])) - q) * (R[i] - sum[ci_] / num[ci_]) / @as(f64, @floatFromInt(N));
        }
        try testing.expectApproxEqAbs(want, @as(f64, got[i]), 1e-5);
    }
}

test "HPGM GPU score-function boundary gradient is unbiased for weighted training objective" {
    try sfUnbiasedCheck(false);
}

test "HPGM GPU score-function boundary gradient is unbiased with pool_z" {
    try sfUnbiasedCheck(true);
}

fn sfUnbiasedCheck(pool_z: bool) !void {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    var c = ref_hpgm.test_config;
    c.d_model = 32;
    c.n_heads = 1;
    c.d_ff = 32;
    c.pool_z = pool_z;
    c.pool_main = pool_z;
    const T: usize = 5;
    c.seq_len = T;
    c.n_max = 4;
    const dz: usize = 4;
    const sched: hc.Schedule = .{
        .beta_m = 0.4,
        .beta_z = 0.3,
        .free_bits = 0.6,
        .rate_mu = -0.5,
        .sf_horizon = @intCast(T),
    };

    // Exact expected training objective E_{q(m)}[L_train] over all 2^(T-1) = 16 boundary masks
    // (with deterministic z = mu_q, eps = 0) via CPU reference.
    var lay = try hc.Layout.init(gpa, c);
    defer lay.deinit(gpa);
    const p64 = try gpa.alloc(f64, lay.total);
    defer gpa.free(p64);
    ref_hpgm.testParams(&lay, c, p64, 19);
    const p32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(p32);
    for (p32, p64) |*a, b| a.* = @floatCast(b);
    for (p64, p32) |*a, b| a.* = b;

    var inputs: [T]u32 = undefined;
    var targets: [T]u32 = undefined;
    var rng = Rng.init(31);
    ref.testBatch(&rng, &inputs, &targets, 1, T);
    var r = ref_hpgm.RefHpgm.init(gpa, c, &lay, 1, T);
    defer r.deinit();
    const zero_logi: [T]f64 = @splat(0);
    const zero_eps: [T * 4]f64 = @splat(0);
    const exactExpectedLoss = struct {
        fn f(rr: *ref_hpgm.RefHpgm, params: []const f64, ins: []const u32, tgs: []const u32, zl: []const f64, ze: []const f64, sch: hc.Schedule) !f64 {
            const n_masks: usize = @as(usize, 1) << (T - 1);
            var total_p: f64 = 0;
            var total_l: f64 = 0;
            for (0..n_masks) |mask| {
                var mend: [T]u8 = undefined;
                var cc: usize = 0;
                var ok = true;
                for (0..T) |t| {
                    cc += 1;
                    const forced = t == T - 1 or cc >= rr.c.n_max;
                    const bit: u8 = if (t == T - 1) 1 else @intCast((mask >> @intCast(t)) & 1);
                    if (forced and bit == 0) {
                        ok = false;
                        break;
                    }
                    mend[t] = bit;
                    if (bit == 1) cc = 0;
                }
                if (!ok) continue;
                // Pass mend via Override with dummy zhat? No: we need z = mu_q(mend) when pool_z=true!
                // With eps = 0 and logi = ±1e6 matching mend, lossAndGrad sets mend = bit and zhat = mu_q!
                var big_logi: [T]f64 = undefined;
                for (0..T) |t| big_logi[t] = if (mend[t] == 1) 1e6 else -1e6;
                const res = try rr.lossAndGrad(params, ins, tgs, .{ .logi = &big_logi, .eps = ze }, sch, null, null);
                _ = zl;
                var prob: f64 = 1;
                var cc2: usize = 0;
                for (0..T) |t| {
                    cc2 += 1;
                    const forced = t == T - 1 or cc2 >= rr.c.n_max;
                    if (!forced) {
                        const q = 1.0 / (1.0 + @exp(-rr.last.lq[t]));
                        prob *= if (mend[t] == 1) q else (1.0 - q);
                    }
                    if (mend[t] == 1) cc2 = 0;
                }
                total_p += prob;
                total_l += prob * res.loss;
            }
            try testing.expectApproxEqAbs(@as(f64, 1.0), total_p, 1e-9);
            return total_l;
        }
    }.f;

    // Exact central finite difference of E[L_train] w.r.t. b_q[0..n_max-1]
    var exact_g: [3]f64 = undefined;
    const h: f64 = 1e-4;
    for (0..3) |ci_| {
        const orig = p64[lay.b_q.off + ci_];
        p64[lay.b_q.off + ci_] = orig + h;
        const lp_ = try exactExpectedLoss(&r, p64, &inputs, &targets, &zero_logi, &zero_eps, sched);
        p64[lay.b_q.off + ci_] = orig - h;
        const lm_ = try exactExpectedLoss(&r, p64, &inputs, &targets, &zero_logi, &zero_eps, sched);
        p64[lay.b_q.off + ci_] = orig;
        exact_g[ci_] = (lp_ - lm_) / (2 * h);
    }

    // GPU score-function gradient averaged over 128 batches x B=64 = 8192 samples (eps = 0).
    const B: usize = 64;
    const N = B * T;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    try model.setParams(p32);
    model.setSchedule(sched);
    const in32 = try gpa.alloc(i32, N);
    defer gpa.free(in32);
    const tg32 = try gpa.alloc(i32, N);
    defer gpa.free(tg32);
    for (0..B) |b| for (0..T) |t| {
        in32[b * T + t] = @intCast(inputs[t]);
        tg32[b * T + t] = @intCast(targets[t]);
    };
    try model.setBatch(in32, tg32);

    const logi_buf = try gpa.alloc(f32, N);
    defer gpa.free(logi_buf);
    const eps_buf = try gpa.alloc(f32, N * dz);
    defer gpa.free(eps_buf);
    @memset(eps_buf, 0);
    const g32 = try gpa.alloc(f32, lay.total);
    defer gpa.free(g32);

    const batches: usize = 128;
    var sum_g: [3]f64 = @splat(0);
    var sum2_g: [3]f64 = @splat(0);
    var nrng = Rng.init(777);
    for (0..batches) |_| {
        for (logi_buf) |*x| {
            const u = @min(@max(nrng.uniform(), 1e-7), 1.0 - 1e-7);
            x.* = @floatCast(@log(u / (1.0 - u)));
        }
        try model.setNoise(logi_buf, eps_buf);
        try model.forward(true);
        try model.backward();
        try model.getGrads(g32);
        for (0..3) |ci_| {
            const v: f64 = g32[lay.b_q.off + ci_];
            sum_g[ci_] += v;
            sum2_g[ci_] += v * v;
        }
    }
    const nb: f64 = @floatFromInt(batches);
    for (0..3) |ci_| {
        const mean = sum_g[ci_] / nb;
        const se = @sqrt(@max(0, sum2_g[ci_] / nb - mean * mean) / (nb - 1));
        if (@abs(mean - exact_g[ci_]) > 4.0 * se + 2e-4) {
            std.debug.print("SF b_q[{d}]: gpu mean {e} +- {e}, exact {e}\n", .{ ci_, mean, se, exact_g[ci_] });
            return error.TestUnexpectedResult;
        }
    }
}

test "HPGM N42: sf_no_fb_tax removes free-bits floor tax from SF cost while preserving KL free-bits grads" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const B: usize = 1;
    const T: usize = 8;
    const N = B * T;
    var c = ref_hpgm.test_config;
    c.seq_len = T;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();

    const p = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p);
    model.initParams(p, 37);
    try model.setParams(p);

    var in_h: [N]i32 = undefined;
    var tg_h: [N]i32 = undefined;
    in_h[0] = 256;
    for (0..N) |i| {
        const b: i32 = @intCast((i * 19 + 7) % 256);
        tg_h[i] = b;
        if (i + 1 < N) in_h[i + 1] = b;
    }
    try model.setBatch(&in_h, &tg_h);

    const logi = try gpa.alloc(f32, N);
    defer gpa.free(logi);
    const eps = try gpa.alloc(f32, N * c.d_z);
    defer gpa.free(eps);
    @memset(logi, 0.5);
    @memset(eps, 0.0);

    var cost_tax: [N]f32 = undefined;
    var cost_notax: [N]f32 = undefined;
    const g_tax = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_tax);
    const g_notax = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g_notax);

    const base_sched: hc.Schedule = .{
        .beta_m = 1.0,
        .beta_z = 1.0,
        .free_bits = 2.0, // large floor so max(kl_z, free_bits) > kl_z
        .sf_horizon = 4,
        .sf_no_fb_tax = false,
    };
    model.setSchedule(base_sched);
    try model.setNoise(logi, eps);
    try model.forward(true);
    try model.getTrainLosses(&cost_tax);
    try model.backward();
    try model.getGrads(g_tax);

    var notax_sched = base_sched;
    notax_sched.sf_no_fb_tax = true;
    model.setSchedule(notax_sched);
    try model.setNoise(logi, eps);
    try model.forward(true);
    try model.getTrainLosses(&cost_notax);
    try model.backward();
    try model.getGrads(g_notax);

    var sum_tax: f64 = 0;
    var sum_notax: f64 = 0;
    for (cost_tax, cost_notax) |a, b| {
        sum_tax += a;
        sum_notax += b;
    }
    // Removing free_bits floor tax strictly lowers total SF boundary cost at segment ends
    try testing.expect(sum_notax < sum_tax - 0.1);
    // Latent KL free-bits gradients on w_qz / w_pz are unaffected by sf_no_fb_tax
    for (0..model.lay.w_qz.len()) |i| {
        try testing.expectApproxEqAbs(g_tax[model.lay.w_qz.off + i], g_notax[model.lay.w_qz.off + i], 1e-5);
    }
}
