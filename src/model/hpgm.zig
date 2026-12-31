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
const fastmem = @import("fastmem.zig");
const slowmoe = @import("slowmoe.zig");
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
    post: stackmod.Stack,
    main: stackmod.Stack,
    main_hi: ?stackmod.Stack,
    dec: stackmod.Stack,
    ws: stackmod.Workspace,
    fm: fastmem.FastMem,
    fm_out: Buf,
    moe: ?slowmoe.SlowMoE,
    mem_streams: usize = 1,
    mem_write: bool = true,
    mem_bypass: bool = false,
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
    // N47 parallel chunked scan scratch (B * n_blks * 32)
    scan_end_c: IBuf,
    scan_end_segs: IBuf,
    scan_init_c: IBuf,
    scan_init_seg: IBuf,
    scan_n_blks: usize,
    last_seg_packed: bool = false,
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
    eff_rate_mu: f32 = 0,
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
        const max_b_alloc: usize = if (c.mem.enabled()) @max(@as(usize, 64), 2 * B) else B;
        self.max_b = max_b_alloc;
        self.max_t = c.seq_len;
        self.max_n = self.N;
        self.mem_streams = 1;
        self.mem_write = true;
        self.mem_bypass = false;
        self.step = 0;
        self.sched = .{};
        self.eff_rate_mu = 0;
        self.noise_mode = .sample;
        self.use_fixed = false;
        self.use_override_z = false;
        self.noise_seed = 1;
        self.Tc = 1;
        self.segments = 0;
        self.last_seg_packed = false;
        self.scan_n_blks = (self.T + 255) / 256;
        self.arena = .{ .gpa = gpa, .dev = dev };
        errdefer self.arena.deinit();
        self.k = try ops.Kernels.load(dev, c.headDim());
        self.host_counts = try gpa.alloc(i32, max_b_alloc);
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
        if (c.mem.enabled()) {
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
        self.ccount = try a.i32s(max_b_alloc);
        const max_scan_blks = max_b_alloc * self.scan_n_blks;
        self.scan_end_c = try a.i32s(max_scan_blks * 32);
        self.scan_end_segs = try a.i32s(max_scan_blks * 32);
        self.scan_init_c = try a.i32s(max_scan_blks);
        self.scan_init_seg = try a.i32s(max_scan_blks);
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
        if (self.moe) |*mo| mo.deinit();
        if (self.main_hi) |*mh| mh.deinit(self.gpa);
        self.main.deinit(self.gpa);
        self.dec.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.free(self.host_counts);
        self.lay.deinit(self.gpa);
    }

    /// Re-shape the active [B, T] grid within the pre-allocated N_max buffer (zero reallocation).
    pub fn setShape(self: *Model, B_cur: usize, T_cur: usize) void {
        std.debug.assert(B_cur * T_cur <= self.max_n and T_cur <= self.max_t and B_cur <= self.max_b and B_cur > 0 and T_cur > 0);
        self.B = B_cur;
        self.T = T_cur;
        self.N = B_cur * T_cur;
        self.scan_n_blks = (T_cur + 255) / 256;
        self.enc.dims.B = B_cur;
        self.enc.dims.T = T_cur;
        self.post.dims.B = B_cur;
        self.post.dims.T = T_cur;
        self.dec.dims.B = B_cur;
        self.dec.dims.T = T_cur;
        self.main.dims.B = B_cur;
        if (self.main_hi) |*mh| mh.dims.B = B_cur;
    }

    /// Configure persistent FastMem mode (segment-level sequence length is computed per step from Tc).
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

    fn mainUpperOutput(self: *const Model) Buf {
        if (self.c.mem.enabled()) {
            if (self.main_hi) |*mh| return mh.output();
            return self.fm_out;
        }
        return self.main.output();
    }

    fn runMainUpperFwd(self: *Model, want_grad: bool) !Buf {
        if (!self.c.mem.enabled()) return self.main.output();
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const P = self.params;
        const B = self.B;
        const Tc = self.Tc;
        const d: usize = c.d_model;
        const fm_dst = if (self.main_hi) |*mh| mh.input() else self.fm_out;
        const n_str = @min(self.mem_streams, B);
        std.debug.assert(B % n_str == 0);
        const l_seq_c = (B / n_str) * Tc;
        if (self.mem_bypass) {
            try dev.copy(f32, fm_dst.slice(0, B * Tc * d), self.main.output().slice(0, B * Tc * d));
        } else {
            try self.fm.forwardMasked(dev, k, P, self.main.output(), fm_dst, n_str, l_seq_c, c.eps, self.mem_write, want_grad, self.ccount.ptr, Tc, self.segments);
        }
        if (self.main_hi) |*mh| {
            mh.dims.B = B;
            mh.dims.T = Tc;
            mh.dims.ccount_ptr = self.ccount.ptr;
            mh.dims.n_valid = self.segments;
            mh.dims.want_grad = want_grad;
            mh.moe = if (self.moe) |*mo| mo else null;
            try mh.forward(dev, k, P);
            return mh.output();
        }
        return self.fm_out;
    }

    fn runMainUpperBwd(self: *Model, dmain: Buf) !void {
        if (!self.c.mem.enabled()) return;
        const dev = self.dev;
        const k = &self.k;
        const P = self.params;
        const G = self.grads;
        if (self.main_hi) |*mh| {
            mh.moe = if (self.moe) |*mo| mo else null;
            try mh.backward(dev, k, P, G, self.ws, dmain);
        }
        if (!self.mem_bypass) {
            try self.fm.backward(dev, k, P, G, self.main.output(), dmain);
        }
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
        try self.dev.upload(i32, self.inputs.slice(0, self.N), inputs);
        try self.dev.upload(i32, self.targets.slice(0, self.N), targets);
    }

    /// Oracle segmentation: q puts (nearly) all mass on these segment ends (1 = a segment
    /// ends with byte t), so the bound stays valid; forced ends still apply. The posterior
    /// boundary parameters get no gradient while this is on (the trainer freezes them).
    pub fn setFixedEnds(self: *Model, ends: []const i32) !void {
        try self.dev.upload(i32, self.fixed_ends.slice(0, ends.len), ends);
        self.use_fixed = true;
    }

    /// Diagnostic / prior generation: upload candidate latents zhat [N, d_z] and bypass q(z).
    pub fn setOverrideZ(self: *Model, zhat: []const f32) !void {
        try self.dev.upload(f32, self.zhat.slice(0, zhat.len), zhat);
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
        try self.dev.upload(f32, self.logi.slice(0, logi.len), logi);
        try self.dev.upload(f32, self.eps.slice(0, eps.len), eps);
        self.noise_mode = .fixed;
    }

    /// Per-position code lengths of the bound (nats, beta = 1): CE_t + boundary KL_t + the
    /// latent KL of a segment on its first byte. Their sum is -ELBO.
    pub fn getLosses(self: *Model, host: []f32) !void {
        try self.dev.download(f32, host, self.code_len.slice(0, host.len));
    }

    /// Per-position weighted training objective (nats) under the current schedule.
    pub fn getTrainLosses(self: *Model, host: []f32) !void {
        const s = self.sched;
        const sf_fb: f32 = if (s.sf_no_fb_tax) 0.0 else s.free_bits;
        try self.dev.launch(self.k.hpgm_train_cost, grid1(self.N, 256), .{ 256, 1, 1 }, 0, .{
            self.loss_tok.ptr, self.klb.ptr, self.kl.ptr,    self.lq.ptr,      self.start.ptr, self.valid.ptr,
            s.beta_m,          s.beta_z,     sf_fb,          s.rate_mu,        self.sf_cost.ptr, ci(self.N),
        });
        try self.dev.download(f32, host, self.sf_cost.slice(0, host.len));
    }

    /// Posterior expected boundary rate of the last forward pass: (forced ends + sum of q over
    /// free positions) / N (N47: GPU reduction into scalar, 4-byte download instead of 2*N arrays).
    pub fn expectedRate(self: *Model) !f64 {
        try self.dev.zero(f32, self.scalar);
        const blocks: u32 = @intCast(@min((self.N + 255) / 256, @as(usize, self.dev.sm_count) * 4));
        try self.dev.launch(self.k.hpgm_expected_rate, .{ @max(@as(u32, 1), blocks), 1, 1 }, .{ 256, 1, 1 }, 0, .{
            self.lq.ptr, self.valid.ptr, self.scalar.ptr, ci(self.N),
        });
        var out: [1]f32 = undefined;
        try self.dev.download(f32, &out, self.scalar);
        return @as(f64, out[0]) / @as(f64, @floatFromInt(self.N));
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
        try self.dev.download(f32, buf[0..N], self.loss_tok.slice(0, N));
        try self.dev.download(f32, buf[N .. 2 * N], self.klb.slice(0, N));
        try self.dev.download(f32, buf[2 * N ..], self.kl.slice(0, N));
        try self.dev.download(i32, st, self.start.slice(0, N));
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
                try dev.zero(f32, self.logi.slice(0, N));
                try dev.zero(f32, self.eps.slice(0, N * dz));
            },
            .fixed => {},
        }
        // encoders
        try dev.launch(k.embed_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, lay.emb).ptr, self.enc.input().ptr, ci(N), ci(d) });
        try self.enc.forward(dev, k, P);
        const h = self.enc.output();
        try dev.copy(f32, self.post.input().slice(0, N * d), h.slice(0, N * d));
        try self.post.forward(dev, k, P);
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.post.output().ptr, t(P, lay.g_xi).ptr, self.xin.ptr, self.rxi.ptr, ci(N), ci(d), c.eps });
        // posterior boundary head
        try dev.launch(k.hpgm_shift_rows, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.xb.ptr, ci(B), ci(T), ci(d), ci(1 + c.lookahead) });
        try dev.gemm(false, false, N, 1, d, 1, self.xb, t(P, lay.w_qb), 0, self.lq_raw);
        // segmentation under q
        const need_st = want_grad and !self.sched.freeze_boundaries and self.sched.sf_horizon == 0 and !(self.use_fixed and self.sched.imitate and self.sched.oracle_mix == 0);
        const seg_packed = !need_st;
        self.last_seg_packed = seg_packed;
        const fixed_ptr: u64 = if (self.use_fixed) self.fixed_ends.ptr else 0;
        const lo_w: c_int = if (c.dec_segment) |w| ci(w) else -1;
        if (T > 512 and c.n_max <= 32) {
            const n_blks = self.scan_n_blks;
            try dev.launch(k.hpgm_scan_blocks, .{ @intCast(B * n_blks), 1, 1 }, .{ 32, 1, 1 }, 0, .{
                self.lq_raw.ptr,       self.logi.ptr,         t(P, lay.b_q).ptr,     fixed_ptr,
                self.sched.oracle_mix, self.scan_end_c.ptr,   self.scan_end_segs.ptr, ci(B),
                ci(T),                 ci(c.n_max),           ci(n_blks),
            });
            try dev.launch(k.hpgm_scan_prefix, grid1(B, 64), .{ 64, 1, 1 }, 0, .{
                self.scan_end_c.ptr, self.scan_end_segs.ptr, self.scan_init_c.ptr, self.scan_init_seg.ptr,
                self.ccount.ptr,     ci(B),                  ci(n_blks),
            });
            const compute_y: c_int = if (need_st) 1 else 0;
            try dev.launch(k.hpgm_scan_emit, grid1(B * n_blks, 64), .{ 64, 1, 1 }, 0, .{
                self.lq_raw.ptr,     self.logi.ptr,        t(P, lay.b_q).ptr,    self.scan_init_c.ptr,
                self.scan_init_seg.ptr, self.lq.ptr,       self.cnt.ptr,         self.valid.ptr,
                self.y.ptr,          self.mend.ptr,        self.start.ptr,       self.kid.ptr,
                self.cstart.ptr,     ci(B),                ci(T),                ci(c.n_max),
                ci(n_blks),          self.sched.tau,       self.dec_lo.ptr,      lo_w,
                fixed_ptr,           self.lq_own.ptr,      self.sched.oracle_mix, compute_y,
            });
        } else {
            try dev.launch(k.hpgm_scan, grid1(B, 64), .{ 64, 1, 1 }, 0, .{
                self.lq_raw.ptr, self.logi.ptr, t(P, lay.b_q).ptr,     self.lq.ptr,    self.cnt.ptr,    self.valid.ptr,
                self.y.ptr,      self.mend.ptr, self.start.ptr,        self.kid.ptr,   self.cstart.ptr, self.ccount.ptr,
                ci(B),           ci(T),         ci(c.n_max),           self.sched.tau, self.dec_lo.ptr, lo_w,
                fixed_ptr,       self.lq_own.ptr, self.sched.oracle_mix,
            });
        }
        try dev.download(i32, self.host_counts[0..B], self.ccount.slice(0, B));
        var Tc: usize = 1;
        var segs: usize = 0;
        for (self.host_counts[0..B]) |n| {
            Tc = @max(Tc, @as(usize, @intCast(n)));
            segs += @intCast(n);
        }
        self.Tc = Tc;
        self.segments = segs;

        if (seg_packed) {
            // N47 Segment-packed fast path (Ns = B * Tc, ~5x fewer GEMM/norm/KL rows; 100% exact for SF/freeze/eval)
            const Ns = B * Tc;
            const xz_seg = self.xz.slice(0, Ns * d);
            const qz_seg = if (want_grad) self.qz.slice(0, Ns * zpd) else self.dqz.slice(0, Ns * zpd);
            const pz_seg = if (want_grad) self.pz.slice(0, Ns * zpd) else self.dpz.slice(0, Ns * zpd);
            const z_seg = self.zbar.slice(0, Ns * dz);
            const zprev_seg = self.zprev.slice(0, Ns * dz);
            const uz_dec = self.hm.slice(0, Ns * d);
            const uz_haz = self.u_bc.slice(0, Ns * d);
            const un_seg = self.un.slice(0, Ns * d);
            const ru_seg = self.ru.slice(0, Ns);
            const kl_seg = self.dys.slice(0, Ns);

            // posterior latent head on Ns segments
            if (c.pool_z) {
                try dev.launch(k.hpgm_pool_z_seg_fwd, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.cstart.ptr, self.ccount.ptr, xz_seg.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            } else {
                try dev.launch(k.hpgm_gather_shift_fwd, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.cstart.ptr, self.ccount.ptr, xz_seg.ptr, ci(B), ci(T), ci(Tc), ci(d), ci(c.z_lookahead) });
            }
            try dev.gemm(false, false, Ns, zpd, d, 1, xz_seg, t(P, lay.w_qz), 0, qz_seg);
            if (self.use_override_z) {
                try dev.launch(k.gather_rows, grid1(Ns * dz, 256), .{ 256, 1, 1 }, 0, .{ self.zhat.ptr, self.cstart.ptr, self.ccount.ptr, z_seg.ptr, ci(B), ci(T), ci(Tc), ci(dz) });
            } else if (c.z_cat) {
                try dev.launch(k.hpgm_zhat_cat_seg_fwd, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.cstart.ptr, self.ccount.ptr, z_seg.ptr, ci(B), ci(T), ci(Tc), ci(dz) });
            } else {
                try dev.launch(k.hpgm_zhat_seg_fwd, grid1(Ns * dz, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.cstart.ptr, self.ccount.ptr, z_seg.ptr, ci(B), ci(T), ci(Tc), ci(dz) });
            }
            try dev.launch(k.hpgm_zprev_seg_fwd, grid1(Ns * dz, 256), .{ 256, 1, 1 }, 0, .{ z_seg.ptr, self.ccount.ptr, zprev_seg.ptr, ci(B), ci(Tc), ci(dz) });

            // main network directly on Ns segments
            self.main.dims.B = B;
            self.main.dims.T = Tc;
            const main_in = self.main.input().slice(0, Ns * d);
            try dev.gemm(false, false, Ns, d, dz, 1, zprev_seg, t(P, lay.w_zm), 0, main_in);
            if (!c.strict) {
                if (c.pool_main)
                    try dev.launch(k.hpgm_pool_main_fwd, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, main_in.ptr, ci(B), ci(T), ci(Tc), ci(d) })
                else
                    try dev.launch(k.hpgm_gather_add_rows, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, main_in.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            }
            try self.main.forward(dev, k, P);
            const u_seg = (try self.runMainUpperFwd(want_grad)).slice(0, Ns * d);

            // prior over latents & KL directly on Ns segments
            try dev.launch(k.rmsnorm_fwd, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{ u_seg.ptr, t(P, lay.g_u).ptr, un_seg.ptr, ru_seg.ptr, ci(Ns), ci(d), c.eps });
            try dev.gemm(false, false, Ns, zpd, d, 1, un_seg, t(P, lay.w_pz), 0, pz_seg);
            if (c.z_cat)
                try dev.launch(k.hpgm_kl_cat_seg_fwd, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, pz_seg.ptr, t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, z_seg.ptr, self.cstart.ptr, self.ccount.ptr, kl_seg.ptr, self.kl.ptr, self.lwz.ptr, ci(B), ci(T), ci(Tc), ci(dz) })
            else
                try dev.launch(k.hpgm_kl_seg_fwd, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, pz_seg.ptr, t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, self.eps.ptr, z_seg.ptr, self.cstart.ptr, self.ccount.ptr, kl_seg.ptr, self.kl.ptr, self.lwz.ptr, ci(B), ci(T), ci(Tc), ci(dz) });

            // Eval compatibility: populate full-sequence qz/zhat/pz for segments/probe/generate when !want_grad
            if (!want_grad) {
                if (!self.use_override_z)
                    try dev.launch(k.hpgm_scatter_seg_rows, grid1(Ns * dz, 256), .{ 256, 1, 1 }, 0, .{ z_seg.ptr, self.cstart.ptr, self.ccount.ptr, self.zhat.ptr, ci(B), ci(T), ci(Tc), ci(dz) });
                try dev.launch(k.hpgm_scatter_seg_rows, grid1(Ns * zpd, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, self.cstart.ptr, self.ccount.ptr, self.qz.ptr, ci(B), ci(T), ci(Tc), ci(zpd) });
                try dev.launch(k.hpgm_seg_bcast, grid1(N * zpd, 256), .{ 256, 1, 1 }, 0, .{ pz_seg.ptr, self.kid.ptr, self.pz.ptr, ci(B), ci(T), ci(Tc), ci(zpd) });
            }

            // fused decoder input: uz_dec = u_seg + z_seg @ w_zd (Ns rows), then fused broadcast + h + e_dpos
            try dev.copy(f32, uz_dec, u_seg);
            try dev.gemm(false, false, Ns, d, dz, 1, z_seg, t(P, lay.w_zd), 1, uz_dec);
            try dev.launch(k.hpgm_dec_in_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{
                h.ptr, uz_dec.ptr, t(P, lay.e_dpos).ptr, self.kid.ptr, self.cnt.ptr, self.dec.input().ptr,
                ci(B), ci(T),      ci(Tc),               ci(d),        @as(c_int, if (c.dec_bytes) 1 else 0),
            });
            try self.dec.forward(dev, k, P);
            try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(N), ci(d), c.eps });
            try dev.gemm(false, false, N, 256, d, 1, self.hf, t(P, lay.wout), 0, self.logits);
            const gscale: f32 = if (want_grad) 1.0 / nf else 0;
            try dev.launch(k.xent, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.logits.ptr, self.targets.ptr, self.loss_tok.ptr, ci(N), ci(256), gscale });

            // fused hazard input: uz_haz = u_seg + z_seg @ w_zh (Ns rows), then fused broadcast + shift(h,1) + e_hpos
            try dev.copy(f32, uz_haz, u_seg);
            try dev.gemm(false, false, Ns, d, dz, 1, z_seg, t(P, lay.w_zh), 1, uz_haz);
            try dev.launch(k.hpgm_haz_in_fwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{
                h.ptr, uz_haz.ptr, t(P, lay.e_hpos).ptr, self.kid.ptr, self.cnt.ptr, self.v.ptr, ci(B), ci(T), ci(Tc), ci(d),
            });
        } else {
            // Original full-sequence path for straight-through boundary gradient (sf_horizon == 0)
            if (c.pool_z) {
                try dev.zero(f32, self.xz.slice(0, N * d));
                try dev.launch(k.hpgm_pool_z_fwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.cstart.ptr, self.ccount.ptr, self.xz.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            } else {
                try dev.launch(k.hpgm_shift_rows, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.xin.ptr, self.xz.ptr, ci(B), ci(T), ci(d), ci(c.z_lookahead) });
            }
            try dev.gemm(false, false, N, zpd, d, 1, self.xz, t(P, lay.w_qz), 0, self.qz);
            if (!self.use_override_z) {
                if (c.z_cat)
                    try dev.launch(k.hpgm_zhat_cat_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.zhat.ptr, ci(N), ci(dz) })
                else
                    try dev.launch(k.hpgm_zhat_fwd, grid1(N * dz, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.zhat.ptr, ci(N), ci(dz) });
            }
            try dev.launch(k.hpgm_zbar_fwd, grid1(N * dz, 256), .{ 256, 1, 1 }, 0, .{ self.zhat.ptr, self.kid.ptr, self.cstart.ptr, self.zbar.ptr, self.zprev.ptr, ci(B), ci(T), ci(dz) });
            if (c.strict or c.pool_main) try dev.zero(f32, self.hm.slice(0, N * d)) else try dev.copy(f32, self.hm.slice(0, N * d), h.slice(0, N * d));
            try dev.gemm(false, false, N, d, dz, 1, self.zprev, t(P, lay.w_zm), 1, self.hm);
            self.main.dims.B = B;
            self.main.dims.T = Tc;
            try dev.launch(k.gather_rows, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ self.hm.ptr, self.cstart.ptr, self.ccount.ptr, self.main.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
            if (!c.strict and c.pool_main)
                try dev.launch(k.hpgm_pool_main_fwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ h.ptr, self.cstart.ptr, self.ccount.ptr, self.main.input().ptr, ci(B), ci(T), ci(Tc), ci(d) });
            try self.main.forward(dev, k, P);
            const main_out = try self.runMainUpperFwd(want_grad);
            try dev.launch(k.hpgm_seg_bcast, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ main_out.ptr, self.kid.ptr, self.u_bc.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.u_bc.ptr, t(P, lay.g_u).ptr, self.un.ptr, self.ru.ptr, ci(N), ci(d), c.eps });
            try dev.gemm(false, false, N, zpd, d, 1, self.un, t(P, lay.w_pz), 0, self.pz);
            if (c.z_cat)
                try dev.launch(k.hpgm_kl_cat_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, self.pz.ptr, t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, self.zhat.ptr, self.kl.ptr, self.lwz.ptr, ci(N), ci(dz) })
            else
                try dev.launch(k.hpgm_kl_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.qz.ptr, self.pz.ptr, t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, self.eps.ptr, self.zhat.ptr, self.kl.ptr, self.lwz.ptr, ci(N), ci(dz) });
            if (c.dec_bytes)
                try dev.launch(k.hpgm_add_shift, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.u_bc.ptr, h.ptr, self.dec.input().ptr, ci(B), ci(T), ci(d), ci(0) })
            else
                try dev.copy(f32, self.dec.input().slice(0, N * d), self.u_bc.slice(0, N * d));
            try dev.gemm(false, false, N, d, dz, 1, self.zbar, t(P, lay.w_zd), 1, self.dec.input());
            try dev.launch(k.hpgm_pos_add, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.dec.input().ptr, t(P, lay.e_dpos).ptr, self.cnt.ptr, ci(N), ci(d) });
            try self.dec.forward(dev, k, P);
            try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(N), ci(d), c.eps });
            try dev.gemm(false, false, N, 256, d, 1, self.hf, t(P, lay.wout), 0, self.logits);
            const gscale: f32 = if (want_grad) 1.0 / nf else 0;
            try dev.launch(k.xent, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.logits.ptr, self.targets.ptr, self.loss_tok.ptr, ci(N), ci(256), gscale });
            try dev.launch(k.hpgm_add_shift, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.u_bc.ptr, h.ptr, self.v.ptr, ci(B), ci(T), ci(d), ci(1) });
            try dev.gemm(false, false, N, d, dz, 1, self.zbar, t(P, lay.w_zh), 1, self.v);
            try dev.launch(k.hpgm_pos_add, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.v.ptr, t(P, lay.e_hpos).ptr, self.cnt.ptr, ci(N), ci(d) });
        }
        try dev.launch(k.rmsnorm_fwd, grid1(N * 32, 256), .{ 256, 1, 1 }, 0, .{ self.v.ptr, t(P, lay.g_h).ptr, self.vn.ptr, self.rv.ptr, ci(N), ci(d), c.eps });
        try dev.gemm(false, false, N, dh, d, 1, self.vn, t(P, lay.w_h1), 0, self.ha);
        try dev.launch(k.gelu_fwd, grid1(((N * dh) >> 2) + ((N * dh) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.ha.ptr, self.hg.ptr, @as(i64, @intCast(N * dh)) });
        try dev.gemm(false, false, N, 1, dh, 1, self.hg, t(P, lay.w_h2), 0, self.lp_raw);
        const bscale: f32 = if (want_grad) self.sched.beta_m / nf else 0;
        var eff_mu: f32 = self.sched.rate_mu;
        if (want_grad and !self.sched.freeze_boundaries and self.sched.rate_weight > 0 and self.sched.target_rate > 0 and self.sched.target_rate < 1) {
            const g_rate = try self.expectedRate();
            const r_star: f64 = self.sched.target_rate;
            const mu_p = @as(f64, self.sched.rate_weight) * (g_rate - r_star) / (r_star * (1.0 - r_star));
            eff_mu = std.math.clamp(@as(f32, @floatCast(@as(f64, self.sched.rate_mu) + mu_p)), -2.0, 2.0);
        }
        self.eff_rate_mu = eff_mu;
        const rscale: f32 = if (want_grad) eff_mu / nf else 0;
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
        try dev.zero(f32, self.dx.slice(0, N * d));
        try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.rf.ptr, self.dh.ptr, self.dx.ptr, t(G, lay.gf).ptr, ci(N), ci(d) });
        try self.dec.backward(dev, k, P, G, self.ws, self.dx);
        const pos_splits: u32 = @intCast(@min(@as(usize, 32), @max(@as(usize, 1), (N + 1023) / 1024)));
        const pos_blocks = [3]u32{ c.n_max, @intCast((d + 127) / 128), pos_splits };
        if (self.last_seg_packed) {
            // N47 Segment-packed backward (Ns = B * Tc, zero hpgm_zbar_bwd, ~5x smaller latent/prior/main-input GEMMs)
            const Ns = B * Tc;
            const xz_seg = self.xz.slice(0, Ns * d);
            const qz_seg = self.qz.slice(0, Ns * zpd);
            const pz_seg = self.pz.slice(0, Ns * zpd);
            const z_seg = self.zbar.slice(0, Ns * dz);
            const zprev_seg = self.zprev.slice(0, Ns * dz);
            const un_seg = self.un.slice(0, Ns * d);
            const ru_seg = self.ru.slice(0, Ns);
            const kl_seg = self.dys.slice(0, Ns);
            const u_seg = self.mainUpperOutput().slice(0, Ns * d);
            const duz_dec = self.dseg.slice(0, Ns * d);
            const duz_haz = self.du.slice(0, Ns * d);
            const dz_seg = self.dzhat.slice(0, Ns * dz);
            const dzprev_seg = self.dzprev.slice(0, Ns * dz);
            const dqz_seg = self.dqz.slice(0, Ns * zpd);
            const dpz_seg = self.dpz.slice(0, Ns * zpd);
            const tmp_seg = self.dtmp.slice(0, Ns * d);
            const rms_blocks_s: u32 = @intCast(@min((Ns + 7) / 8, @as(usize, dev.sm_count) * 8));

            if (c.dec_bytes) try dev.copy(f32, self.dh.slice(0, N * d), self.dx.slice(0, N * d)) else try dev.zero(f32, self.dh.slice(0, N * d));
            try dev.launch(k.hpgm_pos_bwd, pos_blocks, .{ 128, 1, 1 }, 0, .{ self.dx.ptr, self.cnt.ptr, t(G, lay.e_dpos).ptr, ci(N), ci(d) });
            try dev.launch(k.hpgm_seg_sum, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ self.dx.ptr, self.cstart.ptr, self.ccount.ptr, duz_dec.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            try dev.gemm(false, true, Ns, dz, d, 1, duz_dec, t(P, lay.w_zd), 0, dz_seg);
            try dev.gemm(true, false, dz, d, Ns, 1, z_seg, duz_dec, 0, t(G, lay.w_zd));

            // hazard backward
            const dhg = self.dtmp.slice(0, N * dh);
            try dev.gemm(true, false, dh, 1, N, 1, self.hg, self.dlp, 0, t(G, lay.w_h2));
            try dev.gemm(false, true, N, dh, 1, 1, self.dlp, t(P, lay.w_h2), 0, dhg);
            try dev.launch(k.gelu_bwd, grid1(((N * dh) >> 2) + ((N * dh) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.ha.ptr, dhg.ptr, @as(i64, @intCast(N * dh)) });
            try dev.gemm(true, false, d, dh, N, 1, self.vn, dhg, 0, t(G, lay.w_h1));
            try dev.gemm(false, true, N, d, dh, 1, dhg, t(P, lay.w_h1), 0, self.dxin);
            try dev.zero(f32, self.dv.slice(0, N * d));
            try dev.launch(k.rmsnorm_bwd, .{ rms_blocks, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ self.v.ptr, t(P, lay.g_h).ptr, self.rv.ptr, self.dxin.ptr, self.dv.ptr, t(G, lay.g_h).ptr, ci(N), ci(d) });
            try dev.launch(k.hpgm_shift_rows_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ self.dv.ptr, self.dh.ptr, ci(B), ci(T), ci(d), ci(1) });
            try dev.launch(k.hpgm_pos_bwd, pos_blocks, .{ 128, 1, 1 }, 0, .{ self.dv.ptr, self.cnt.ptr, t(G, lay.e_hpos).ptr, ci(N), ci(d) });
            try dev.launch(k.hpgm_seg_sum, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ self.dv.ptr, self.cstart.ptr, self.ccount.ptr, duz_haz.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            try dev.gemm(false, true, Ns, dz, d, 1, duz_haz, t(P, lay.w_zh), 1, dz_seg);
            try dev.gemm(true, false, dz, d, Ns, 1, z_seg, duz_haz, 0, t(G, lay.w_zh));

            // Combine du_seg = duz_dec + duz_haz, then add prior KL gradient through RMSNorm(u_seg)
            try dev.launch(k.hpgm_add_inplace, grid1(((Ns * d) >> 2) + ((Ns * d) & 3), 256), .{ 256, 1, 1 }, 0, .{ duz_dec.ptr, duz_haz.ptr, ci(Ns * d) });
            try dev.launch(if (c.z_cat) k.hpgm_kl_cat_seg_bwd else k.hpgm_kl_seg_bwd, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{
                qz_seg.ptr, pz_seg.ptr, t(P, lay.b_qz).ptr, t(P, lay.b_pz).ptr, kl_seg.ptr, self.ccount.ptr,
                self.sched.beta_z / nf, self.sched.free_bits, dqz_seg.ptr, dpz_seg.ptr, ci(B), ci(Tc), ci(dz),
            });
            try dev.gemm(true, false, 1, zpd, Ns, 1, self.ones.slice(0, Ns), dpz_seg, 0, t(G, lay.b_pz));
            try dev.gemm(true, false, d, zpd, Ns, 1, un_seg, dpz_seg, 0, t(G, lay.w_pz));
            try dev.gemm(false, true, Ns, d, zpd, 1, dpz_seg, t(P, lay.w_pz), 0, tmp_seg);
            try dev.launch(k.rmsnorm_bwd, .{ rms_blocks_s, 1, 1 }, .{ 256, 1, 1 }, rms_shared, .{ u_seg.ptr, t(P, lay.g_u).ptr, ru_seg.ptr, tmp_seg.ptr, duz_dec.ptr, t(G, lay.g_u).ptr, ci(Ns), ci(d) });

            // main network backward directly on Ns segments (upper SlowMoE/main_hi + FastMem + lower main)
            try self.runMainUpperBwd(duz_dec);
            try self.main.backward(dev, k, P, G, self.ws, duz_dec);
            if (!c.strict) {
                if (c.pool_main)
                    try dev.launch(k.hpgm_pool_main_bwd, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ duz_dec.ptr, self.cstart.ptr, self.ccount.ptr, self.dh.ptr, ci(B), ci(T), ci(Tc), ci(d) })
                else
                    try dev.launch(k.scatter_add_rows, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ duz_dec.ptr, self.cstart.ptr, self.ccount.ptr, self.dh.ptr, ci(B), ci(T), ci(Tc), ci(d) });
            }
            try dev.gemm(false, true, Ns, dz, d, 1, duz_dec, t(P, lay.w_zm), 0, dzprev_seg);
            try dev.gemm(true, false, dz, d, Ns, 1, zprev_seg, duz_dec, 0, t(G, lay.w_zm));
            try dev.launch(k.hpgm_zprev_seg_bwd, grid1(Ns * dz, 256), .{ 256, 1, 1 }, 0, .{ dzprev_seg.ptr, self.ccount.ptr, dz_seg.ptr, ci(B), ci(Tc), ci(dz) });

            // boundary gradient (imitate / freeze / SF)
            const mixing = self.use_fixed and self.sched.imitate and self.sched.oracle_mix > 0;
            if (self.use_fixed and self.sched.imitate and !mixing)
                try dev.launch(k.hpgm_imitate, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.lq_own.ptr, self.fixed_ends.ptr, self.valid.ptr, 1.0 / nf, self.dlq.ptr, ci(N) })
            else if (self.sched.freeze_boundaries)
                try dev.zero(f32, self.dlq.slice(0, N))
            else if (self.sched.sf_horizon > 0) {
                const s = self.sched;
                const sf_fb: f32 = if (s.sf_no_fb_tax) 0.0 else s.free_bits;
                try dev.launch(k.hpgm_train_cost, grid1(N, 256), .{ 256, 1, 1 }, 0, .{
                    self.loss_tok.ptr, self.klb.ptr, self.kl.ptr, self.lq.ptr,      self.start.ptr, self.valid.ptr,
                    s.beta_m,          s.beta_z,     sf_fb,       self.eff_rate_mu, self.sf_cost.ptr, ci(N),
                });
                try dev.launch(k.hpgm_sf_reward, grid1(N, 256), .{ 256, 1, 1 }, 0, .{
                    self.sf_cost.ptr, self.lq.ptr,      self.mend.ptr, self.valid.ptr, self.cstart.ptr, self.kid.ptr,
                    s.beta_m,         self.eff_rate_mu, @as(c_int, if (c.pool_z) 1 else 0),
                    self.sf_r.ptr,    ci(B),            ci(T),         ci(s.sf_horizon),
                });
                try dev.launch(k.hpgm_sf_baseline, .{ c.n_max, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.sf_r.ptr, self.cnt.ptr, self.valid.ptr, self.sf_base.ptr, ci(N) });
                try dev.launch(k.hpgm_sf_apply, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.sf_r.ptr, self.sf_base.ptr, self.lq.ptr, self.mend.ptr, self.cnt.ptr, self.valid.ptr, 1.0 / nf, self.dlq.ptr, ci(N) });
            }
            if (mixing) try dev.launch(k.hpgm_mix_grad, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.lq_own.ptr, self.fixed_ends.ptr, self.valid.ptr, self.sched.oracle_mix, 1.0 / nf, self.dlq.ptr, ci(N) });

            // posterior heads directly on Ns segments
            if (c.z_cat) {
                try dev.launch(k.hpgm_zhat_cat_seg_bwd, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.cstart.ptr, self.ccount.ptr, dz_seg.ptr, 1.0 / self.sched.tau, dqz_seg.ptr, ci(B), ci(T), ci(Tc), ci(dz) });
                if (self.sched.z_cat_bal > 0 and self.segments > 0) {
                    try dev.zero(f32, self.zcat_marg);
                    try dev.launch(k.hpgm_zcat_marg_seg, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, t(P, lay.b_qz).ptr, self.ccount.ptr, self.zcat_marg.ptr, ci(B), ci(Tc), ci(dz) });
                    const inv_segs: f32 = 1.0 / @as(f32, @floatFromInt(self.segments));
                    try dev.launch(k.hpgm_zcat_bal_seg_bwd, grid1(Ns * 32, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, t(P, lay.b_qz).ptr, self.ccount.ptr, self.zcat_marg.ptr, inv_segs, self.sched.z_cat_bal / nf, dqz_seg.ptr, ci(B), ci(Tc), ci(dz) });
                }
            } else {
                try dev.launch(k.hpgm_zhat_seg_bwd, grid1(Ns * dz, 256), .{ 256, 1, 1 }, 0, .{ qz_seg.ptr, t(P, lay.b_qz).ptr, self.eps.ptr, self.cstart.ptr, self.ccount.ptr, dz_seg.ptr, dqz_seg.ptr, ci(B), ci(T), ci(Tc), ci(dz) });
            }
            try dev.gemm(true, false, 1, zpd, Ns, 1, self.ones.slice(0, Ns), dqz_seg, 0, t(G, lay.b_qz));
            try dev.gemm(true, false, d, zpd, Ns, 1, xz_seg, dqz_seg, 0, t(G, lay.w_qz));
            try dev.gemm(false, true, Ns, d, zpd, 1, dqz_seg, t(P, lay.w_qz), 0, tmp_seg);
            try dev.zero(f32, self.dxin.slice(0, N * d));
            if (c.pool_z)
                try dev.launch(k.hpgm_pool_z_seg_bwd, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ tmp_seg.ptr, self.cstart.ptr, self.ccount.ptr, self.dxin.ptr, ci(B), ci(T), ci(Tc), ci(d) })
            else
                try dev.launch(k.hpgm_gather_shift_bwd, grid1(Ns * d, 256), .{ 256, 1, 1 }, 0, .{ tmp_seg.ptr, self.cstart.ptr, self.ccount.ptr, self.dxin.ptr, ci(B), ci(T), ci(Tc), ci(d), ci(c.z_lookahead) });
        } else {
            if (c.dec_bytes) try dev.copy(f32, self.dh.slice(0, N * d), self.dx.slice(0, N * d)) else try dev.zero(f32, self.dh.slice(0, N * d));
            try dev.copy(f32, self.du.slice(0, N * d), self.dx.slice(0, N * d));
            try dev.gemm(false, true, N, dz, d, 1, self.dx, t(P, lay.w_zd), 0, self.dzb);
            try dev.gemm(true, false, dz, d, N, 1, self.zbar, self.dx, 0, t(G, lay.w_zd));
            try dev.launch(k.hpgm_pos_bwd, pos_blocks, .{ 128, 1, 1 }, 0, .{ self.dx.ptr, self.cnt.ptr, t(G, lay.e_dpos).ptr, ci(N), ci(d) });
            // hazard
            const dhg = self.dtmp.slice(0, N * dh);
            try dev.gemm(true, false, dh, 1, N, 1, self.hg, self.dlp, 0, t(G, lay.w_h2));
            try dev.gemm(false, true, N, dh, 1, 1, self.dlp, t(P, lay.w_h2), 0, dhg);
            try dev.launch(k.gelu_bwd, grid1(((N * dh) >> 2) + ((N * dh) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.ha.ptr, dhg.ptr, @as(i64, @intCast(N * dh)) });
            try dev.gemm(true, false, d, dh, N, 1, self.vn, dhg, 0, t(G, lay.w_h1));
            try dev.gemm(false, true, N, d, dh, 1, dhg, t(P, lay.w_h1), 0, self.dxin); // dxin as scratch: d vn
            try dev.zero(f32, self.dv.slice(0, N * d));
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
            try self.runMainUpperBwd(dmain);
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
            // copy/update recursion (N47: segment-parallel 1 warp per segment)
            try dev.launch(k.hpgm_zbar_bwd, grid1(B * Tc * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dzb.ptr, self.dzprev.ptr, self.zhat.ptr, self.zbar.ptr, self.cstart.ptr, self.ccount.ptr, self.dzhat.ptr, self.dys.ptr, ci(B), ci(T), ci(Tc), ci(dz) });
            const mixing = self.use_fixed and self.sched.imitate and self.sched.oracle_mix > 0;
            try dev.launch(k.hpgm_st_bwd, grid1(N, 256), .{ 256, 1, 1 }, 0, .{ self.dys.ptr, self.y.ptr, self.valid.ptr, 1.0 / self.sched.tau, self.dlq.ptr, ci(B), ci(T) });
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
            try dev.zero(f32, self.dxin.slice(0, N * d));
            if (c.pool_z)
                try dev.launch(k.hpgm_pool_z_bwd, grid1(B * Tc * d, 256), .{ 256, 1, 1 }, 0, .{ tmp.ptr, self.cstart.ptr, self.ccount.ptr, self.dxin.ptr, ci(B), ci(T), ci(Tc), ci(d) })
            else
                try dev.launch(k.hpgm_shift_rows_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ tmp.ptr, self.dxin.ptr, ci(B), ci(T), ci(d), ci(c.z_lookahead) });
        }
        try dev.launch(k.hpgm_count_bias_grad, .{ c.n_max, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.dlq.ptr, self.cnt.ptr, self.valid.ptr, t(G, lay.b_q).ptr, ci(N) });
        try dev.launch(k.hpgm_count_bias_grad, .{ c.n_max, 1, 1 }, .{ 256, 1, 1 }, 0, .{ self.dlp.ptr, self.cnt.ptr, self.valid.ptr, t(G, lay.b_p).ptr, ci(N) });
        try dev.gemm(true, false, d, 1, N, 1, self.xb, self.dlq, 0, t(G, lay.w_qb));
        try dev.gemm(false, true, N, d, 1, 1, self.dlq, t(P, lay.w_qb), 0, tmp);
        try dev.launch(k.hpgm_shift_rows_bwd, grid1(N * d, 256), .{ 256, 1, 1 }, 0, .{ tmp.ptr, self.dxin.ptr, ci(B), ci(T), ci(d), ci(1 + c.lookahead) });
        // posterior encoder
        try dev.zero(f32, self.dv.slice(0, N * d));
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

    pub fn initKvCache(self: *const Model, B_max: usize, T_max: usize) !KvCache {
        return KvCache.init(self.gpa, self.dev, self, B_max, T_max);
    }

    /// N47 Exact O(T) KV-cached prior decode step at byte `pos` for `B_cur` sequences:
    ///   - Step 1: encode `tokens[0..B_cur]` -> `h_t`
    ///   - Step 2 (if `pos > 0`): evaluate prior hazard `lp_raw[0..B_cur]` on `(h_t, u_cur, z_cur, seg_len)`
    ///     into `out_haz_raw` so caller samples `mend[pos-1]`; caller provides `act_seq`/`act_cpos` of sequences
    ///     starting a new segment (all `B_cur` at `pos == 0`).
    /// Split into `priorEncodeAndHazard` + `priorMainAndDecode` so RNG stays 100% deterministic in caller!
    pub fn priorEncodeAndHazard(
        self: *Model,
        kv: *KvCache,
        B_cur: usize,
        pos: usize,
        tokens: []const i32,
        seg_len_prev: []const i32,
        out_lp_raw: []f32,
    ) !void {
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const lay = &self.lay;
        const d: usize = c.d_model;
        const dh: usize = c.d_hazard;
        const P = self.params;
        if (self.opt.params_f16.ptr != 0) dev.bindParamsShadow(P, self.opt.params_f16);
        try dev.upload(i32, self.inputs.slice(0, B_cur), tokens);
        try dev.launch(k.embed_fwd, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{ self.inputs.ptr, t(P, lay.emb).ptr, self.enc.input().ptr, ci(B_cur), ci(d) });
        try self.enc.forwardStep(dev, k, P, &kv.enc, 0, B_cur, pos);
        if (pos > 0) {
            const h = self.enc.output();
            try dev.upload(i32, kv.seg_len.slice(0, B_cur), seg_len_prev);
            try dev.launch(k.hpgm_kv_haz_in, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
                h.ptr, kv.u_cur.ptr, kv.z_zh.ptr, t(P, lay.e_hpos).ptr, kv.seg_len.ptr, self.v.ptr, ci(B_cur), ci(d),
            });
            try dev.launch(k.rmsnorm_fwd, grid1(B_cur * 32, 256), .{ 256, 1, 1 }, 0, .{ self.v.ptr, t(P, lay.g_h).ptr, self.vn.ptr, self.rv.ptr, ci(B_cur), ci(d), c.eps });
            try dev.gemm(false, false, B_cur, dh, d, 1, self.vn.slice(0, B_cur * d), t(P, lay.w_h1), 0, self.ha.slice(0, B_cur * dh));
            try dev.launch(k.gelu_fwd, grid1(((B_cur * dh) >> 2) + ((B_cur * dh) & 3), 256), .{ 256, 1, 1 }, 0, .{ self.ha.ptr, self.hg.ptr, @as(i64, @intCast(B_cur * dh)) });
            try dev.gemm(false, false, B_cur, 1, dh, 1, self.hg.slice(0, B_cur * dh), t(P, lay.w_h2), 0, self.lp_raw.slice(0, B_cur));
            try dev.download(f32, out_lp_raw, self.lp_raw.slice(0, B_cur));
        }
    }

    pub fn priorAdvanceMain(
        self: *Model,
        kv: *KvCache,
        B_cur: usize,
        pos: usize,
        act_seq: []const i32,
        act_cpos: []const i32,
        out_pz: []f32,
    ) !void {
        const n_act = act_seq.len;
        if (n_act == 0) return;
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const lay = &self.lay;
        const d: usize = c.d_model;
        const dz: usize = c.d_z;
        const zpd: usize = c.zParamDim();
        const P = self.params;
        const h = self.enc.output();
        try dev.upload(i32, kv.act_seq.slice(0, n_act), act_seq);
        try dev.upload(i32, kv.act_cpos.slice(0, n_act), act_cpos);
        if (pos > 0) {
            try dev.gemm(false, false, B_cur, d, dz, 1, kv.z_cur.slice(0, B_cur * dz), t(P, lay.w_zm), 0, kv.z_zm.slice(0, B_cur * d));
        }
        try dev.launch(k.hpgm_kv_gather_main_in, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{
            h.ptr,          kv.pool_sum.ptr, kv.pool_cnt.ptr, kv.z_zm.ptr, kv.act_seq.ptr, self.main.input().ptr,
            ci(n_act),      ci(pos),         ci(d),
            @as(c_int, if (c.strict) 1 else 0),
            @as(c_int, if (c.pool_main) 1 else 0),
        });
        try self.main.forwardStepVar(dev, k, P, &kv.main, 0, n_act, kv.act_seq, kv.act_cpos, null);
        const u_act = if (c.mem.enabled()) blk_mem: {
            const fm_dst = if (self.main_hi) |*mh| mh.input() else self.fm_out;
            if (!self.mem_bypass) {
                try self.fm.forward(dev, k, P, self.main.output(), fm_dst, 1, n_act, c.eps, false, false);
            } else {
                try dev.copy(f32, fm_dst.slice(0, n_act * d), self.main.output().slice(0, n_act * d));
            }
            if (self.main_hi) |*mh| {
                mh.moe = if (self.moe) |*mo| mo else null;
                const st_kv: ?[]const Buf = if (kv.s_topic.len > 0) kv.s_topic else null;
                try mh.forwardStepVar(dev, k, P, &kv.main_hi.?, 0, n_act, kv.act_seq, kv.act_cpos, st_kv);
                break :blk_mem mh.output().slice(0, n_act * d);
            }
            break :blk_mem self.fm_out.slice(0, n_act * d);
        } else self.main.output().slice(0, n_act * d);
        try dev.launch(k.hpgm_kv_scatter_rows, grid1(n_act * d, 256), .{ 256, 1, 1 }, 0, .{ u_act.ptr, kv.act_seq.ptr, kv.u_cur.ptr, ci(n_act), ci(d) });
        try dev.launch(k.rmsnorm_fwd, grid1(n_act * 32, 256), .{ 256, 1, 1 }, 0, .{ u_act.ptr, t(P, lay.g_u).ptr, self.un.ptr, self.ru.ptr, ci(n_act), ci(d), c.eps });
        try dev.gemm(false, false, n_act, zpd, d, 1, self.un.slice(0, n_act * d), t(P, lay.w_pz), 0, self.pz.slice(0, n_act * zpd));
        try dev.download(f32, out_pz, self.pz.slice(0, n_act * zpd));
    }

    pub fn priorDecodeLogits(
        self: *Model,
        kv: *KvCache,
        B_cur: usize,
        pos: usize,
        z_cur_h: []const f32,
        z_dirty: bool,
        bnd_h: []const i32,
        seg_len_cur: []const i32,
        out_logits: []f32,
    ) !void {
        const dev = self.dev;
        const k = &self.k;
        const c = self.c;
        const lay = &self.lay;
        const d: usize = c.d_model;
        const dz: usize = c.d_z;
        const P = self.params;
        const h = self.enc.output();
        if (z_dirty) {
            try dev.upload(f32, kv.z_cur.slice(0, B_cur * dz), z_cur_h);
            try dev.gemm(false, false, B_cur, d, dz, 1, kv.z_cur.slice(0, B_cur * dz), t(P, lay.w_zd), 0, kv.z_zd.slice(0, B_cur * d));
            try dev.gemm(false, false, B_cur, d, dz, 1, kv.z_cur.slice(0, B_cur * dz), t(P, lay.w_zh), 0, kv.z_zh.slice(0, B_cur * d));
        }
        if (c.pool_main) {
            try dev.upload(i32, kv.bnd_step.slice(0, B_cur), bnd_h);
            try dev.launch(k.bdet_pool_update_step, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
                h.ptr, kv.bnd_step.ptr, kv.pool_sum.ptr, kv.pool_cnt.ptr, ci(B_cur), ci(pos), ci(d),
            });
        }
        try dev.upload(i32, kv.seg_len.slice(0, B_cur), seg_len_cur);
        try dev.launch(k.hpgm_kv_dec_in, grid1(B_cur * d, 256), .{ 256, 1, 1 }, 0, .{
            h.ptr, kv.u_cur.ptr, kv.z_zd.ptr, t(P, lay.e_dpos).ptr, kv.seg_len.ptr, self.dec.input().ptr,
            ci(B_cur), ci(d), @as(c_int, if (c.dec_bytes) 1 else 0),
        });
        try self.dec.forwardStep(dev, k, P, &kv.dec, 0, B_cur, pos);
        try dev.launch(k.rmsnorm_fwd, grid1(B_cur * 32, 256), .{ 256, 1, 1 }, 0, .{ self.dec.output().ptr, t(P, lay.gf).ptr, self.hf.ptr, self.rf.ptr, ci(B_cur), ci(d), c.eps });
        try dev.gemm(false, false, B_cur, 256, d, 1, self.hf.slice(0, B_cur * d), t(P, lay.wout), 0, self.logits.slice(0, B_cur * 256));
        try dev.download(f32, out_logits, self.logits.slice(0, B_cur * 256));
    }
};

/// N47 Per-stack KV cache and incremental segment/latent state for exact O(T) HPGM prior generation.
pub const KvCache = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    B_max: usize,
    T_max: usize,
    enc: stackmod.KvCache,
    main: stackmod.KvCache,
    main_hi: ?stackmod.KvCache,
    dec: stackmod.KvCache,
    s_topic: []Buf,
    arena: ops.DevArena,
    u_cur: Buf,
    z_cur: Buf,
    z_zd: Buf,
    z_zh: Buf,
    z_zm: Buf,
    pool_sum: Buf,
    pool_cnt: IBuf,
    seg_len: IBuf,
    bnd_step: IBuf,
    act_seq: IBuf,
    act_cpos: IBuf,

    pub fn init(gpa: std.mem.Allocator, dev: *Device, m: *const Model, B_max: usize, T_max: usize) !KvCache {
        const d: usize = m.c.d_model;
        const dz: usize = m.c.d_z;
        var enc = try stackmod.KvCache.init(gpa, dev, m.enc.layers.len, B_max, T_max, d);
        errdefer enc.deinit();
        var main = try stackmod.KvCache.init(gpa, dev, m.main.layers.len, B_max, T_max, d);
        errdefer main.deinit();
        var main_hi: ?stackmod.KvCache = if (m.main_hi) |*mh| try stackmod.KvCache.init(gpa, dev, mh.layers.len, B_max, T_max, d) else null;
        errdefer if (main_hi) |*mh| mh.deinit();
        var dec = try stackmod.KvCache.init(gpa, dev, m.dec.layers.len, B_max, T_max, d);
        errdefer dec.deinit();
        var arena: ops.DevArena = .{ .gpa = gpa, .dev = dev };
        errdefer arena.deinit();
        const n_topic: usize = if (m.moe != null and m.c.moe.topic_ema > 0.0) m.lay.moe.len else 0;
        const s_topic: []Buf = if (n_topic > 0) try gpa.alloc(Buf, n_topic) else &.{};
        errdefer if (n_topic > 0) gpa.free(s_topic);
        for (s_topic) |*st| {
            st.* = try arena.f32s(B_max * d);
            try dev.zero(f32, st.*);
        }
        const u_cur = try arena.f32s(B_max * d);
        const z_cur = try arena.f32s(B_max * dz);
        const z_zd = try arena.f32s(B_max * d);
        const z_zh = try arena.f32s(B_max * d);
        const z_zm = try arena.f32s(B_max * d);
        const pool_sum = try arena.f32s(B_max * d);
        const pool_cnt = try arena.i32s(B_max);
        const seg_len = try arena.i32s(B_max);
        const bnd_step = try arena.i32s(B_max);
        const act_seq = try arena.i32s(B_max);
        const act_cpos = try arena.i32s(B_max);
        try dev.zero(f32, pool_sum);
        try dev.zero(i32, pool_cnt);
        return .{
            .gpa = gpa,
            .dev = dev,
            .B_max = B_max,
            .T_max = T_max,
            .enc = enc,
            .main = main,
            .main_hi = main_hi,
            .dec = dec,
            .s_topic = s_topic,
            .arena = arena,
            .u_cur = u_cur,
            .z_cur = z_cur,
            .z_zd = z_zd,
            .z_zh = z_zh,
            .z_zm = z_zm,
            .pool_sum = pool_sum,
            .pool_cnt = pool_cnt,
            .seg_len = seg_len,
            .bnd_step = bnd_step,
            .act_seq = act_seq,
            .act_cpos = act_cpos,
        };
    }

    pub fn deinit(self: *KvCache) void {
        if (self.s_topic.len > 0) self.gpa.free(self.s_topic);
        self.arena.deinit();
        self.dec.deinit();
        if (self.main_hi) |*mh| mh.deinit();
        self.main.deinit();
        self.enc.deinit();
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

test "HPGM GPU N47: parallel chunked scan matches serial hpgm_scan bit-for-bit at T=1024" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    var c = ref_hpgm.test_config;
    c.seq_len = 1024;
    c.n_max = 16;
    c.dec_segment = 4;
    const B: usize = 2;
    const T: usize = c.seq_len;
    const N = B * T;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const p = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p);
    model.initParams(p, 47);
    try model.setParams(p);

    const lq_raw = try gpa.alloc(f32, N);
    defer gpa.free(lq_raw);
    const logi = try gpa.alloc(f32, N);
    defer gpa.free(logi);
    var rng = Rng.init(101);
    for (0..N) |i| {
        lq_raw[i] = @floatCast((rng.uniform() - 0.5) * 3.0);
        const u = @min(@max(rng.uniform(), 1e-6), 1.0 - 1e-6);
        logi[i] = @floatCast(@log(u / (1.0 - u)));
    }
    try dev.upload(f32, model.lq_raw, lq_raw);
    try dev.upload(f32, model.logi, logi);

    const k = &model.k;
    const bq_ptr = model.params.slice(model.lay.b_q.off, model.lay.b_q.len()).ptr;
    // Serial scan
    try dev.launch(k.hpgm_scan, grid1(B, 64), .{ 64, 1, 1 }, 0, .{
        model.lq_raw.ptr, model.logi.ptr, bq_ptr,           model.lq.ptr,     model.cnt.ptr,    model.valid.ptr,
        model.y.ptr,      model.mend.ptr, model.start.ptr,  model.kid.ptr,    model.cstart.ptr, model.ccount.ptr,
        ci(B),            ci(T),          ci(c.n_max),      @as(f32, 0.7),    model.dec_lo.ptr, @as(c_int, 4),
        @as(u64, 0),      model.lq_own.ptr, @as(f32, 0.0),
    });
    const mend_s = try gpa.alloc(i32, N);
    defer gpa.free(mend_s);
    const kid_s = try gpa.alloc(i32, N);
    defer gpa.free(kid_s);
    const lo_s = try gpa.alloc(i32, N);
    defer gpa.free(lo_s);
    const y_s = try gpa.alloc(f32, N);
    defer gpa.free(y_s);
    var cc_s: [B]i32 = undefined;
    try dev.download(i32, mend_s, model.mend);
    try dev.download(i32, kid_s, model.kid);
    try dev.download(i32, lo_s, model.dec_lo);
    try dev.download(f32, y_s, model.y);
    try dev.download(i32, &cc_s, model.ccount);

    // Parallel chunked scan
    const n_blks = model.scan_n_blks;
    try dev.launch(k.hpgm_scan_blocks, .{ @intCast(B * n_blks), 1, 1 }, .{ 32, 1, 1 }, 0, .{
        model.lq_raw.ptr, model.logi.ptr, bq_ptr, @as(u64, 0), @as(f32, 0.0),
        model.scan_end_c.ptr, model.scan_end_segs.ptr, ci(B), ci(T), ci(c.n_max), ci(n_blks),
    });
    try dev.launch(k.hpgm_scan_prefix, grid1(B, 64), .{ 64, 1, 1 }, 0, .{
        model.scan_end_c.ptr, model.scan_end_segs.ptr, model.scan_init_c.ptr, model.scan_init_seg.ptr,
        model.ccount.ptr, ci(B), ci(n_blks),
    });
    try dev.launch(k.hpgm_scan_emit, grid1(B * n_blks, 64), .{ 64, 1, 1 }, 0, .{
        model.lq_raw.ptr, model.logi.ptr, bq_ptr, model.scan_init_c.ptr, model.scan_init_seg.ptr,
        model.lq.ptr, model.cnt.ptr, model.valid.ptr, model.y.ptr, model.mend.ptr, model.start.ptr,
        model.kid.ptr, model.cstart.ptr, ci(B), ci(T), ci(c.n_max), ci(n_blks), @as(f32, 0.7),
        model.dec_lo.ptr, @as(c_int, 4), @as(u64, 0), model.lq_own.ptr, @as(f32, 0.0), @as(c_int, 1),
    });
    const mend_p = try gpa.alloc(i32, N);
    defer gpa.free(mend_p);
    const kid_p = try gpa.alloc(i32, N);
    defer gpa.free(kid_p);
    const lo_p = try gpa.alloc(i32, N);
    defer gpa.free(lo_p);
    const y_p = try gpa.alloc(f32, N);
    defer gpa.free(y_p);
    var cc_p: [B]i32 = undefined;
    try dev.download(i32, mend_p, model.mend);
    try dev.download(i32, kid_p, model.kid);
    try dev.download(i32, lo_p, model.dec_lo);
    try dev.download(f32, y_p, model.y);
    try dev.download(i32, &cc_p, model.ccount);

    try testing.expectEqualSlices(i32, &cc_s, &cc_p);
    try testing.expectEqualSlices(i32, mend_s, mend_p);
    try testing.expectEqualSlices(i32, kid_s, kid_p);
    try testing.expectEqualSlices(i32, lo_s, lo_p);
    for (y_s, y_p) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);
}

test "HPGM GPU N47: segment-packed cat+pool_main+bal matches CPU reference & KV-cache prior decode matches forward" {
    // 1. Segment-packed freeze-boundaries categorical + pool_main + z_cat_bal gradient check against ref_hpgm
    try gpuCheck(.{ .z_cat = true, .pool_main = true, .freeze = true, .z_cat_bal = 0.5 });

    // 2. O(T) HPGM KvCache prior decode parity against full forward(false)
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);
    const B: usize = 2;
    const T: usize = 24;
    const N = B * T;
    const dz: usize = 8;
    var c = ref_hpgm.test_config;
    c.z_cat = true;
    c.d_z = dz;
    c.pool_main = true;
    c.seq_len = T;
    c.n_max = 6;
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const p = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p);
    model.initParams(p, 53);
    try model.setParams(p);

    var inputs: [N]i32 = undefined;
    var targets: [N]i32 = @splat(0);
    var ends: [N]i32 = @splat(0);
    var zhat: [N * 8]f32 = @splat(0);
    var rng = Rng.init(61);
    for (0..B) |b| {
        inputs[b * T] = 256;
        for (1..T) |t| inputs[b * T + t] = @intCast(rng.below(256));
        var len: usize = 0;
        for (0..T) |t| {
            len += 1;
            const m: i32 = if (t == T - 1 or len >= c.n_max or rng.uniform() < 0.3) 1 else 0;
            ends[b * T + t] = m;
            if (m != 0) len = 0;
            const pick = rng.below(dz);
            zhat[(b * T + t) * dz + pick] = 1.0;
        }
    }

    // Reference full forward with fixed ends & override zhat
    model.noise_mode = .mean;
    try model.setBatch(&inputs, &targets);
    try model.setFixedEnds(&ends);
    try model.setOverrideZ(&zhat);
    try model.forward(false);
    var ref_logits: [N * 256]f32 = undefined;
    var ref_pz: [N * 8]f32 = undefined;
    var ref_lp_raw: [N]f32 = undefined;
    try dev.download(f32, &ref_logits, model.logits);
    try dev.download(f32, &ref_pz, model.pz);
    try dev.download(f32, &ref_lp_raw, model.lp_raw);

    // O(T) KV-cached prior replay along the exact same tokens, ends, and zhat
    var kv = try model.initKvCache(B, T);
    defer kv.deinit();
    var tok_cur: [B]i32 = undefined;
    var seg_len_prev: [B]i32 = @splat(0);
    var seg_len_cur: [B]i32 = @splat(0);
    var bnd_h: [B]i32 = @splat(0);
    var cpos_h: [B]i32 = @splat(0);
    var act_seq: [B]i32 = undefined;
    var act_cpos: [B]i32 = undefined;
    var lp_raw: [B]f32 = undefined;
    var pz_act: [B * 8]f32 = undefined;
    var z_cur_h: [B * 8]f32 = @splat(0);
    var got_logits: [B * 256]f32 = undefined;

    for (0..T) |t| {
        for (0..B) |b| {
            tok_cur[b] = inputs[b * T + t];
            if (t > 0) seg_len_prev[b] = seg_len_cur[b];
        }
        try model.priorEncodeAndHazard(&kv, B, t, &tok_cur, &seg_len_prev, &lp_raw);
        if (t > 0) {
            for (0..B) |b| {
                try testing.expectApproxEqAbs(ref_lp_raw[b * T + t - 1], lp_raw[b], 1e-4);
            }
        }
        var n_act: usize = 0;
        if (t == 0) {
            for (0..B) |b| {
                act_seq[n_act] = @intCast(b);
                act_cpos[n_act] = 0;
                cpos_h[b] = 1;
                seg_len_cur[b] = 0;
                bnd_h[b] = 1;
                n_act += 1;
            }
        } else {
            for (0..B) |b| {
                const m = ends[b * T + t - 1];
                bnd_h[b] = m;
                if (m != 0) {
                    act_seq[n_act] = @intCast(b);
                    act_cpos[n_act] = cpos_h[b];
                    cpos_h[b] += 1;
                    seg_len_cur[b] = 0;
                    n_act += 1;
                } else {
                    seg_len_cur[b] += 1;
                }
            }
        }
        if (n_act > 0) {
            try model.priorAdvanceMain(&kv, B, t, act_seq[0..n_act], act_cpos[0..n_act], pz_act[0 .. n_act * dz]);
            for (0..n_act) |ai| {
                const b: usize = @intCast(act_seq[ai]);
                for (0..dz) |f| {
                    try testing.expectApproxEqAbs(ref_pz[(b * T + t) * dz + f], pz_act[ai * dz + f], 1e-4);
                    z_cur_h[b * dz + f] = zhat[(b * T + t) * dz + f];
                }
            }
        }
        try model.priorDecodeLogits(&kv, B, t, &z_cur_h, n_act > 0, &bnd_h, &seg_len_cur, &got_logits);
        for (0..B) |b| {
            for (0..256) |v| {
                try testing.expectApproxEqAbs(ref_logits[(b * T + t) * 256 + v], got_logits[b * 256 + v], 1e-4);
            }
        }
    }
}

test "HPGM GPU N47: discrete z_cat + FastMem + SlowMoE gradients, setShape/commitMem, and KV-cache parity" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const B: usize = 2;
    const T: usize = 24;
    const N = B * T;
    const dz: usize = 8;
    const c: hc.HpgmConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .post_layers = 1,
        .main_layers = 2,
        .dec_layers = 1,
        .enc_window = 7,
        .post_window = 7,
        .dec_window = 7,
        .d_z = dz,
        .z_cat = true,
        .d_hazard = 32,
        .n_max = 6,
        .lookahead = 1,
        .z_lookahead = 3,
        .pool_main = true,
        .seq_len = T,
        .mem = .{
            .heads = 4,
            .d_k = 16,
            .d_v = 16,
            .topk = 2,
            .layer = 1,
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
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();

    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    model.initParams(p0, 4702);

    var inputs: [N]i32 = undefined;
    var targets: [N]i32 = undefined;
    var rng = Rng.init(4703);
    for (0..B) |b| {
        inputs[b * T] = 256;
        for (0..T) |t_i| {
            const ch: i32 = @intCast(32 + rng.below(60));
            targets[b * T + t_i] = ch;
            if (t_i + 1 < T) inputs[b * T + t_i + 1] = ch;
        }
    }
    var logi: [N]f32 = undefined;
    var eps: [N * dz]f32 = undefined;
    for (&logi) |*x| x.* = @floatCast(rng.uniform() * 2.0 - 1.0);
    for (&eps) |*x| {
        const u = @max(1e-5, @min(1.0 - 1e-5, rng.uniform()));
        x.* = @floatCast(-@log(-@log(u)));
    }

    // 1. Finite-difference gradient verification in seg_packed mode (freeze_boundaries = true)
    // All parameters downstream of discrete z_hat (w_zm, main, FastMem, main_hi, SlowMoE, w_pz, dec) are smooth!
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(B, T);
    model.setMemMode(B, T, true);
    try model.setBatch(&inputs, &targets);
    try model.setNoise(&logi, &eps);
    model.setSchedule(.{ .beta_m = 0.8, .beta_z = 0.9, .free_bits = 0.0, .tau = 0.7, .freeze_boundaries = true });
    try model.forward(true);
    try testing.expect(model.last_seg_packed);
    try model.backward();
    const g = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g);
    try model.getGrads(g);

    const p_tmp = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_tmp);
    const losses = try gpa.alloc(f32, N);
    defer gpa.free(losses);
    const eps_fd: f32 = 1e-3;
    const check_offs = [_]usize{
        model.lay.w_zm.off + 5,
        model.lay.mem.wk.off + 7,
        model.lay.mem.wv.off + 11,
        model.lay.mem.wb.off + 1,
        model.lay.mem.wo.off + 5,
        model.lay.moe[0].w1.off + 13,
        model.lay.moe[0].w2.off + 19,
        model.lay.w_pz.off + 9,
    };
    var n_nonzero: usize = 0;
    for (check_offs) |off| {
        @memcpy(p_tmp, p0);
        p_tmp[off] = p0[off] + eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getTrainLosses(losses);
        var lp: f64 = 0;
        for (losses) |v| lp += v;
        lp /= @as(f64, @floatFromInt(N));

        p_tmp[off] = p0[off] - eps_fd;
        try model.setParams(p_tmp);
        try model.resetMem();
        try model.forward(false);
        try model.getTrainLosses(losses);
        var lm: f64 = 0;
        for (losses) |v| lm += v;
        lm /= @as(f64, @floatFromInt(N));

        const fd: f64 = (lp - lm) / (2.0 * @as(f64, eps_fd));
        if (@abs(fd) > 1e-5) n_nonzero += 1;
        try testing.expectApproxEqAbs(fd, @as(f64, g[off]), 2e-3 * @max(@as(f64, 1.0), @abs(fd)));
    }
    try testing.expect(n_nonzero >= 4);

    // 2. Test WorldStream-style setShape(2*B, T/2) + commitMem + KV-cache prior decode parity with FastMem+SlowMoE
    try model.setParams(p0);
    try model.resetMem();
    model.setShape(2 * B, T / 2);
    model.setMemMode(2 * B, T / 2, true);
    try model.setBatch(&inputs, &targets);
    model.setNoiseSeed(4704);
    model.noise_mode = .sample;
    try model.forward(false);
    try model.commitMem(1);

    model.setShape(B, T);
    model.setMemMode(1, B * T, false);
    try model.setBatch(&inputs, &targets);
    var ends: [N]i32 = @splat(0);
    for (0..B) |b| {
        ends[b * T + 3] = 1;
        ends[b * T + 8] = 1;
        ends[b * T + 14] = 1;
        ends[b * T + 19] = 1;
        ends[b * T + T - 1] = 1;
    }
    try model.setFixedEnds(&ends);
    var zhat: [N * dz]f32 = @splat(0);
    for (0..N) |i| zhat[i * dz + (i % dz)] = 1.0;
    try model.setOverrideZ(&zhat);
    try model.forward(false);

    var ref_logits: [N * 256]f32 = undefined;
    var ref_pz: [N * dz]f32 = undefined;
    try dev.download(f32, &ref_logits, model.logits.slice(0, N * 256));
    try dev.download(f32, &ref_pz, model.pz.slice(0, N * dz));

    var kv = try model.initKvCache(B, T);
    defer kv.deinit();
    var tok_cur: [B]i32 = undefined;
    var seg_len_prev: [B]i32 = @splat(0);
    var seg_len_cur: [B]i32 = @splat(0);
    var bnd_h: [B]i32 = @splat(0);
    var cpos_h: [B]i32 = @splat(0);
    var act_seq: [B]i32 = undefined;
    var act_cpos: [B]i32 = undefined;
    var lp_raw: [B]f32 = undefined;
    var pz_act: [B * dz]f32 = undefined;
    var z_cur_h: [B * dz]f32 = @splat(0);
    var got_logits: [B * 256]f32 = undefined;

    for (0..T) |pos| {
        for (0..B) |b| {
            tok_cur[b] = inputs[b * T + pos];
            if (pos > 0) seg_len_prev[b] = seg_len_cur[b];
        }
        try model.priorEncodeAndHazard(&kv, B, pos, &tok_cur, &seg_len_prev, &lp_raw);
        var n_act: usize = 0;
        if (pos == 0) {
            for (0..B) |b| {
                act_seq[n_act] = @intCast(b);
                act_cpos[n_act] = 0;
                cpos_h[b] = 1;
                seg_len_cur[b] = 0;
                bnd_h[b] = 1;
                n_act += 1;
            }
        } else {
            for (0..B) |b| {
                const m = ends[b * T + pos - 1];
                bnd_h[b] = m;
                if (m != 0) {
                    act_seq[n_act] = @intCast(b);
                    act_cpos[n_act] = cpos_h[b];
                    cpos_h[b] += 1;
                    seg_len_cur[b] = 0;
                    n_act += 1;
                } else {
                    seg_len_cur[b] += 1;
                }
            }
        }
        if (n_act > 0) {
            try model.priorAdvanceMain(&kv, B, pos, act_seq[0..n_act], act_cpos[0..n_act], pz_act[0 .. n_act * dz]);
            for (0..n_act) |ai| {
                const b: usize = @intCast(act_seq[ai]);
                for (0..dz) |f| {
                    try testing.expectApproxEqAbs(ref_pz[(b * T + pos) * dz + f], pz_act[ai * dz + f], 2e-4);
                    z_cur_h[b * dz + f] = zhat[(b * T + pos) * dz + f];
                }
            }
        }
        try model.priorDecodeLogits(&kv, B, pos, &z_cur_h, n_act > 0, &bnd_h, &seg_len_cur, &got_logits);
        for (0..B) |b| {
            for (0..256) |v| {
                try testing.expectApproxEqAbs(ref_logits[(b * T + pos) * 256 + v], got_logits[b * 256 + v], 2e-4);
            }
        }
    }
}

test "HPGM GPU N47b: smooth quadratic rate_weight gradient matches finite differences" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.setTf32(false);

    const B: usize = 2;
    const T: usize = 16;
    const N = B * T;
    const dz: usize = 4;
    const c: hc.HpgmConfig = .{
        .d_model = 64,
        .n_heads = 2,
        .d_ff = 128,
        .enc_layers = 1,
        .post_layers = 1,
        .main_layers = 1,
        .dec_layers = 1,
        .enc_window = 7,
        .post_window = 7,
        .dec_window = 7,
        .d_z = dz,
        .z_cat = false,
        .d_hazard = 32,
        .n_max = 6,
        .lookahead = 1,
        .z_lookahead = 2,
        .seq_len = T,
    };
    var model = try Model.init(gpa, &dev, c, B);
    defer model.deinit();

    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    model.initParams(p0, 4710);

    var inputs: [N]i32 = undefined;
    var targets: [N]i32 = undefined;
    var rng = Rng.init(4711);
    for (0..B) |b| {
        inputs[b * T] = 256;
        for (0..T) |t_i| {
            const ch: i32 = @intCast(32 + rng.below(40));
            targets[b * T + t_i] = ch;
            if (t_i + 1 < T) inputs[b * T + t_i + 1] = ch;
        }
    }
    var logi: [N]f32 = undefined;
    var eps: [N * dz]f32 = undefined;
    for (&logi) |*x| x.* = @floatCast(rng.uniform() * 2.0 - 1.0);
    for (&eps) |*x| x.* = @floatCast(rng.uniform() * 0.5 - 0.25);

    const target_r: f32 = 0.20;
    const rate_w: f32 = 0.5;
    // Isolate the smooth quadratic rate loss on b_q (beta_m = 0, sf_horizon = 16 -> only rate term moves b_q with fixed hard boundaries?
    // Even cleaner: set beta_m = 0, beta_z = 0, and use ST with fixed hard segmentation — wait: just compare analytical grad with rate_w=0.5 minus rate_w=0.0 against finite diff of 0.5 * rate_w * (G - target_r)^2 / (target_r*(1-target_r))!)
    try model.setParams(p0);
    try model.setBatch(&inputs, &targets);
    try model.setNoise(&logi, &eps);

    model.setSchedule(.{ .beta_m = 1.0, .beta_z = 1.0, .tau = 0.7, .sf_horizon = 0, .target_rate = target_r, .rate_weight = 0.0 });
    try model.forward(true);
    try model.backward();
    const g0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g0);
    try model.getGrads(g0);

    model.setSchedule(.{ .beta_m = 1.0, .beta_z = 1.0, .tau = 0.7, .sf_horizon = 0, .target_rate = target_r, .rate_weight = rate_w });
    try model.forward(true);
    try model.backward();
    const g1 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(g1);
    try model.getGrads(g1);
    try testing.expect(@abs(model.eff_rate_mu) > 1e-4);

    // Analytical difference g1 - g0 on b_q must equal exact finite-difference derivative of L_rate(G) w.r.t. b_q!
    const p_tmp = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_tmp);
    const eps_fd: f32 = 1e-3;
    const denom: f64 = @as(f64, target_r) * (1.0 - @as(f64, target_r));
    var checked: usize = 0;
    for (0..c.n_max - 1) |ci_i| {
        const off = model.lay.b_q.off + ci_i;
        @memcpy(p_tmp, p0);
        p_tmp[off] = p0[off] + eps_fd;
        try model.setParams(p_tmp);
        try model.forward(false);
        const gp = try model.expectedRate();
        const lp = 0.5 * @as(f64, rate_w) * (gp - target_r) * (gp - target_r) / denom;

        p_tmp[off] = p0[off] - eps_fd;
        try model.setParams(p_tmp);
        try model.forward(false);
        const gm = try model.expectedRate();
        const lm = 0.5 * @as(f64, rate_w) * (gm - target_r) * (gm - target_r) / denom;

        const fd = (lp - lm) / (2.0 * @as(f64, eps_fd));
        const ana: f64 = @as(f64, g1[off] - g0[off]);
        try testing.expectApproxEqAbs(fd, ana, 2e-3 * @max(@as(f64, 1.0), @abs(fd)));
        if (@abs(fd) > 1e-4) checked += 1;
    }
    try testing.expect(checked >= 2);
}
