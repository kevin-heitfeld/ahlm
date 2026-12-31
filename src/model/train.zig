//! Training driver for the byte Transformer baselines (M3, experiments E1/E2) on a benchmark
//! package produced by `ahlm-bench gen`.
//!
//! Each training sequence is one whole document: inputs [BOS, b_1..b_{N-1}], targets
//! [b_1..b_N]. Validation BPB is therefore directly comparable with the source's exact
//! `true_bpb` from summary.json (same documents, same bytes scored).
//!
//! Outputs in runs/<name>/: log.csv (per log interval), summary.json, params.bin (f32),
//! val_nll.f32 (final per-byte code lengths in bits, same layout as <data>/val.nll). While
//! training, ckpt.bin (every `ckpt_every` steps; `resume_run` continues from it; deleted at the
//! end).
//!
//! Besides the plain average, validation reports the average over the first `near_bytes`
//! bytes after each true regime start (from val.labels), next to the source's exact value on
//! the same bytes (val.nll). On the `topics` preset most of the long-range information is
//! there.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const gpt = @import("gpt.zig");
const bdet = @import("bdet.zig");
const bc = @import("bdet_config.zig");
const hpgm = @import("hpgm.zig");
const hc = @import("hpgm_config.zig");
const fastmem = @import("fastmem.zig");
const auxmod = @import("auxpred.zig");
const perf = @import("../core/perf.zig");
const Json = @import("../core/json.zig").Writer;
const Rng = @import("../core/rng.zig").Rng;
const ws = @import("../synth/worldstream.zig");
const Config = cfgmod.Config;

/// Model architecture of a run.
pub const Arch = union(enum) {
    /// E1: flat (optionally context-limited) byte Transformer.
    flat: Config,
    /// E2: B-det, deterministic learned chunking.
    bdet: bc.BdetConfig,
    /// M4 (E3): HPGM with one latent level (B-res).
    hpgm: hc.HpgmConfig,
};

/// Estimator schedule of HPGM runs (ignored by the other architectures).
pub const HpgmTraining = struct {
    /// Fraction of the steps over which beta_z rises linearly from 0 to 1 (KL warm-up).
    kl_warmup: f32 = 0.1,
    /// Free bits per segment (nats), applied during the KL warm-up.
    free_bits: f32 = 0,
    /// Persistent minimum-rate floor (nats per segment) after KL warm-up (0 = off; eval ELBO/IWAE remains exact).
    free_bits_end: f32 = 0,
    /// Concrete temperature, annealed geometrically from tau_start to tau_end over the run.
    tau_start: f32 = 1.0,
    tau_end: f32 = 0.3,
    /// Weight of the boundary KL (1 = the bound).
    beta_m: f32 = 1,
    /// Final weight of the latent KL (1 = the bound; 0 = diagnostic: latents are free).
    beta_z: f32 = 1,
    /// Fraction of the steps over which beta_m rises linearly from 0 to beta_m (boundary
    /// warm-up: early on the boundaries move only by the straight-through usefulness signal).
    boundary_warmup: f32 = 0,
    /// Target segment rate (segment ends per byte, forced ends included) of a signed
    /// rate constraint on the posterior; 0 = off. Its multiplier follows dual ascent,
    /// mu <- mu + rate_lr (rate - target), starting when the boundary freeze ends.
    target_rate: f32 = 0,
    rate_lr: f32 = 0.02,
    /// N47b smooth quadratic proportional target-rate penalty weight (0 = off; e.g. 0.5 eliminates dual-ascent oscillation).
    rate_weight: f32 = 0,
    /// Diagnostic: fix the posterior boundaries to the true ends of this source level
    /// (1 syllable, 2 motif, 3 regime; 0 = off). Needs <data>/{train,val}.labels.
    oracle_level: u8 = 0,
    /// With oracle_level: use the oracle only for this fraction of the steps, training the
    /// posterior boundaries to imitate it, then release them (0 = oracle for the whole run).
    oracle_until: f32 = 0,
    /// Instead of the true ends: an unsupervised segmentation from runs/<ends_from>/{train,val}.ends
    /// (written by `ahlm-bench entropy`), used like an oracle (with oracle_until: warm start).
    ends_from: ?[]const u8 = null,
    /// With oracle_until: release gradually over this fraction of the steps (the boundary
    /// logit moves linearly from the oracle to the posterior's own); 0 = release at once.
    release_over: f32 = 0,
    /// Boundary gradient: 0 = straight-through; H > 0 = score function, reward = code length
    /// of the next H bytes.
    sf_horizon: u32 = 0,
    /// N42 exclude free-bits floor slack from score-function boundary reward (keeps free_bits on q(z)/p(z)).
    sf_no_fb_tax: bool = false,
    /// N44b batch-marginal codebook load-balancing weight for `--z-cat` (0 = off).
    z_cat_bal: f32 = 0,
    /// Fraction of the steps during which the posterior boundaries are frozen at their initial
    /// rate (warm start, v0.2 Section 3.4); boundary_warmup counts from its end.
    boundary_freeze: f32 = 0,

    pub fn at(h: HpgmTraining, step: usize, steps: usize) hc.Schedule {
        const s: f32 = @floatFromInt(step);
        const n: f32 = @floatFromInt(@max(1, steps));
        const warm = h.kl_warmup * n;
        const in_warmup = warm > 0 and s < warm;
        const prog = @min(s / n, 1);
        const freeze = h.boundary_freeze * n;
        const bwarm = h.boundary_warmup * n;
        const sb = @max(0, s - freeze); // boundary warm-up starts when the freeze ends
        return .{
            .freeze_boundaries = s < freeze,
            .beta_m = if (bwarm > 0 and sb < bwarm) h.beta_m * (sb + 1) / bwarm else h.beta_m,
            .beta_z = h.beta_z * (if (in_warmup) (s + 1) / warm else 1),
            .free_bits = if (in_warmup) h.free_bits else h.free_bits_end,
            .tau = h.tau_start * std.math.pow(f32, h.tau_end / h.tau_start, prog),
            .sf_no_fb_tax = h.sf_no_fb_tax,
            .z_cat_bal = h.z_cat_bal,
            .target_rate = h.target_rate,
            .rate_weight = h.rate_weight,
        };
    }
};

/// Noise seeds of HPGM: training step `step`, or evaluation batch `batch` (fixed across runs).
fn trainNoiseSeed(seed: u64, step: usize) u64 {
    var r = Rng.derive(seed, 0x6e6f697365, step);
    return r.next();
}

fn evalNoiseSeed(batch: usize) u64 {
    var r = Rng.derive(0xe7a1, 0x6e6f697365, batch);
    return r.next();
}

pub const Options = struct {
    data_dir: []const u8,
    run_name: []const u8,
    arch: Arch,
    batch: usize = 4,
    /// Gradient accumulation micro-steps per optimizer update (effective batch = batch * grad_accum).
    grad_accum: usize = 1,
    steps: usize = 2000,
    lr: f32 = 1e-3,
    min_lr_frac: f32 = 0.1,
    warmup: usize = 100,
    weight_decay: f32 = 0.1,
    clip: f32 = 1.0,
    eval_every: usize = 250,
    log_every: usize = 25,
    seed: u64 = 1,
    tf32: bool = true,
    fp16: bool = false,
    /// Profile GPU time per operation for this many steps (starting at step 5); 0 = off.
    profile_steps: usize = 0,
    /// Write runs/<name>/params_step<N>.bin every this many steps (0 = off).
    save_every: usize = 0,
    /// Continue from runs/<name>/ckpt.bin if it exists (the options must match).
    resume_run: bool = false,
    /// Optional binary parameter file (`params.bin` / `best_params.bin`) to warm-start weights (N31 SFT).
    /// Ignored if `--resume` finds an existing `ckpt.bin`.
    init_from: ?[]const u8 = null,
    /// N39 decoupled post-AdamW elastic decay toward `--init-from` weights `θ_init` (`p -= lr * w * (p - p_init)`).
    init_anchor_wd: f32 = 0.0,
    /// N39 hard L_inf trust-region clamp around `--init-from` weights `θ_init` (`|p - p_init| <= c`, `0` = off).
    init_anchor_clip: f32 = 0.0,
    /// Write the resumable checkpoint runs/<name>/ckpt.bin every this many steps (0 = off). It
    /// is written to ckpt.tmp and renamed, and deleted once summary.json is written.
    ckpt_every: usize = 1000,
    /// FastMem meta-training: reset persistent state M every N stream documents (0 = never).
    mem_reset_docs: usize = 96,
    /// Optional FastMem curriculum schedule of reset horizons (e.g. 2,4,8,16,32,96 across training).
    mem_reset_sched: []const usize = &.{},
    /// Fraction of training steps to hold write_l1 at 0 before linearly ramping to target over +40% of training.
    mem_wl1_warmup: f32 = 0.0,
    hpgm: HpgmTraining = .{},
};

fn memResetAt(o: Options, step: usize) usize {
    if (o.mem_reset_sched.len == 0) return o.mem_reset_docs;
    const idx = @min(o.mem_reset_sched.len - 1, (step * o.mem_reset_sched.len) / @max(1, o.steps));
    return o.mem_reset_sched[idx];
}

pub fn memWl1At(target: f32, warmup_frac: f32, step: usize, steps: usize) f32 {
    if (target <= 0 or warmup_frac <= 0) return target;
    const prog: f32 = @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(@max(1, steps)));
    if (prog < warmup_frac) return 0;
    const ramp_end: f32 = @min(1.0, warmup_frac + 0.40);
    const span = @max(1e-6, ramp_end - warmup_frac);
    return target * @min(1.0, (prog - warmup_frac) / span);
}

test "memWl1At holds 0 during warmup then ramps linearly over +0.40" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.015), memWl1At(0.015, 0.0, 0, 1000), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), memWl1At(0.015, 0.25, 0, 1000), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), memWl1At(0.015, 0.25, 249, 1000), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0075), memWl1At(0.015, 0.25, 450, 1000), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.015), memWl1At(0.015, 0.25, 650, 1000), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.015), memWl1At(0.015, 0.25, 999, 1000), 1e-6);
}

/// Header of runs/<name>/ckpt.bin, followed by the parameters and the AdamW moments m and v
/// (f32 each, `n_params` values). Everything else a step depends on is a function of the step:
/// the learning rate, the HPGM schedule and noise seeds, and the batch order (replayed from the
/// seed on resume).
const Ckpt = extern struct {
    magic: [8]u8 = ckpt_magic,
    version: u32 = 1,
    _pad: u32 = 0,
    /// completed steps
    step: u64,
    /// the optimiser's step counter (AdamW bias correction)
    opt_step: u64,
    n_params: u64,
    batch: u64,
    seq_len: u64,
    steps: u64,
    seed: u64,
    best_val: f64,
    train_secs: f64,
    rate_mu: f32,
    _pad2: u32 = 0,
};
const ckpt_magic = "AHLMCKPT".*;

fn writeCkpt(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, dev: *gpu.Device, model: anytype, hdr: Ckpt) !void {
    const n = model.paramTotal();
    const state = try gpa.alloc(f32, 3 * n);
    defer gpa.free(state);
    try model.getParams(state[0..n]);
    try dev.download(f32, state[n .. 2 * n], model.adam_m);
    try dev.download(f32, state[2 * n ..], model.adam_v);
    {
        var f = try dir.createFile(io, "ckpt.tmp", .{});
        defer f.close(io);
        var buf: [1 << 16]u8 = undefined;
        var w = f.writer(io, &buf);
        try w.interface.writeAll(std.mem.asBytes(&hdr));
        try w.interface.writeAll(std.mem.sliceAsBytes(state));
        try w.interface.flush();
    }
    try dir.rename("ckpt.tmp", dir, "ckpt.bin", io);
}

/// Load runs/<name>/ckpt.bin into the model; null if there is none.
fn readCkpt(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, dev: *gpu.Device, model: anytype, o: Options, T: usize) !?Ckpt {
    const raw = dir.readFileAlloc(io, "ckpt.bin", gpa, .unlimited) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return e,
    };
    defer gpa.free(raw);
    const n = model.paramTotal();
    if (raw.len != @sizeOf(Ckpt) + 3 * n * @sizeOf(f32)) return error.CheckpointMismatch;
    var hdr: Ckpt = undefined;
    @memcpy(std.mem.asBytes(&hdr), raw[0..@sizeOf(Ckpt)]);
    if (!std.mem.eql(u8, &hdr.magic, &ckpt_magic) or hdr.version != 1) return error.CheckpointMismatch;
    if (hdr.n_params != n or hdr.batch != o.batch or hdr.seq_len != T or hdr.steps != o.steps or hdr.seed != o.seed or hdr.step >= o.steps) {
        std.log.err("runs/{s}/ckpt.bin was written with other options (params {d}, batch {d}, seq_len {d}, steps {d}, seed {d}, at step {d})", .{
            o.run_name, hdr.n_params, hdr.batch, hdr.seq_len, hdr.steps, hdr.seed, hdr.step,
        });
        return error.CheckpointMismatch;
    }
    const state = try gpa.alloc(f32, 3 * n);
    defer gpa.free(state);
    @memcpy(std.mem.sliceAsBytes(state), raw[@sizeOf(Ckpt)..]);
    try model.setParams(state[0..n]);
    try dev.upload(f32, model.adam_m, state[n .. 2 * n]);
    try dev.upload(f32, model.adam_v, state[2 * n ..]);
    model.step = hdr.opt_step;
    return hdr;
}

const BenchSummary = struct {
    preset: []const u8,
    doc_len: usize,
    splits: struct {
        val: struct { true_bpb: f64, docs: usize },
    },
};

const Data = struct {
    bytes: []u8,
    docs: usize,
    /// Oracle segmentation (HPGM diagnostic): 1 where a true segment of the chosen level ends.
    ends: ?[]i32 = null,
};

fn loadEnds(gpa: std.mem.Allocator, io: Io, dir: []const u8, split: []const u8, n_bytes: usize, level: u8) ![]i32 {
    const sampler = @import("../synth/sampler.zig");
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/{s}.labels", .{ dir, split });
    const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(raw);
    if (raw.len != n_bytes * @sizeOf(sampler.Label)) return error.BadDataFile;
    const flag: u8 = switch (level) {
        1 => sampler.flag_end_l1,
        2 => sampler.flag_end_l2,
        3 => sampler.flag_end_l3,
        else => return error.InvalidArgs,
    };
    const ends = try gpa.alloc(i32, n_bytes);
    for (ends, 0..) |*e, i| e.* = @intFromBool(raw[i * @sizeOf(sampler.Label) + 5] & flag != 0);
    return ends;
}

/// Segment ends from runs/RUN/<split>.ends (one u8 per byte).
fn loadEndsFile(gpa: std.mem.Allocator, io: Io, run_name: []const u8, split: []const u8, n_bytes: usize) ![]i32 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "runs/{s}/{s}.ends", .{ run_name, split });
    const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(raw);
    if (raw.len != n_bytes) return error.BadDataFile;
    const ends = try gpa.alloc(i32, n_bytes);
    for (ends, raw) |*e, r| e.* = @intFromBool(r != 0);
    return ends;
}

fn setOracle(model: anytype, data: Data, doc_ids: []const usize, T: usize, buf: []i32) !void {
    const ends = data.ends orelse return;
    for (doc_ids, 0..) |doc, b| @memcpy(buf[b * T ..][0..T], ends[doc * T ..][0..T]);
    try model.setFixedEnds(buf);
}

/// Bytes after a regime start that count as "near" (as in `bpbw`).
pub const near_bytes = 16;

/// Positions near a true regime start, and the source's exact bits on them.
const Near = struct {
    mask: []bool,
    count: usize,
    /// Sum of exact -log2 p(b_t | b_<t) over the masked positions (NaN without val.nll).
    true_bits: f64,

    fn deinit(self: *Near, gpa: std.mem.Allocator) void {
        gpa.free(self.mask);
    }
};

fn loadNear(gpa: std.mem.Allocator, io: Io, dir: []const u8, n_bytes: usize) !?Near {
    const sampler = @import("../synth/sampler.zig");
    var buf: [512]u8 = undefined;
    const lpath = try std.fmt.bufPrint(&buf, "{s}/val.labels", .{dir});
    const lab_bytes = Io.Dir.cwd().readFileAlloc(io, lpath, gpa, .unlimited) catch return null;
    defer gpa.free(lab_bytes);
    if (lab_bytes.len != n_bytes * @sizeOf(sampler.Label)) return error.BadDataFile;
    const mask = try gpa.alloc(bool, n_bytes);
    errdefer gpa.free(mask);
    var count: usize = 0;
    var since: usize = std.math.maxInt(usize);
    for (0..n_bytes) |i| {
        const flags = lab_bytes[i * @sizeOf(sampler.Label) + 5];
        if (flags & sampler.flag_regime_start != 0) since = 0 else if (since != std.math.maxInt(usize)) since += 1;
        mask[i] = since < near_bytes;
        count += @intFromBool(mask[i]);
    }
    var true_bits: f64 = std.math.nan(f64);
    const npath = try std.fmt.bufPrint(&buf, "{s}/val.nll", .{dir});
    if (Io.Dir.cwd().readFileAlloc(io, npath, gpa, .unlimited)) |nll_bytes| {
        defer gpa.free(nll_bytes);
        if (nll_bytes.len == n_bytes * 4) {
            true_bits = 0;
            for (0..n_bytes) |i| {
                if (mask[i]) true_bits += @as(f32, @bitCast(nll_bytes[i * 4 ..][0..4].*));
            }
        }
    } else |_| {}
    return .{ .mask = mask, .count = count, .true_bits = true_bits };
}

/// doclex packages (with val.hdr): every val byte in one of four classes, to show where a model
/// pays for distant information: the header, body motifs that occur for the first time in the
/// body (their spelling is only in the header), and recurrences whose previous occurrence starts
/// at most / more than `recur_window` bytes earlier.
pub const recur_window = 256;
pub const n_doclex_classes = 4;
pub const doclex_class_names = [n_doclex_classes][]const u8{ "header", "body_first", "body_recur_near", "body_recur_far" };
pub const max_classes = ws.n_roles * ws.n_classes;

/// WorldStream classes: role.class (key = role * ws.n_classes + class).
const ws_class_names = blk: {
    var a: [max_classes][]const u8 = undefined;
    for (0..ws.n_roles) |r| {
        for (0..ws.n_classes) |c| a[r * ws.n_classes + c] = ws.role_names[r] ++ "." ++ ws.class_names[c];
    }
    break :blk a;
};

const Classes = struct {
    cls: []u8,
    n: usize,
    names: []const []const u8,
    /// WorldStream package (val.cls): keys are role.class.
    worldstream: bool,
    count: [max_classes]usize,
    /// Exact bits per class (NaN without val.nll).
    true_bits: [max_classes]f64,

    fn deinit(self: *Classes, gpa: std.mem.Allocator) void {
        gpa.free(self.cls);
    }

    fn exactBpb(self: *const Classes, k: usize) f64 {
        return self.true_bits[k] / @as(f64, @floatFromInt(@max(1, self.count[k])));
    }

    /// WorldStream: model minus exact bits per byte over the body bytes of the test documents
    /// with `role` (ctx or never), optionally of one class only.
    fn wsDelta(self: *const Classes, ev: *const EvalResult, role: ws.Role, class: ?ws.Class) f64 {
        var n: f64 = 0;
        var d: f64 = 0;
        for ([_]ws.Class{ .body_shared, .body_first, .body_recur }) |c| {
            if (class) |only| if (c != only) continue;
            const k = @as(usize, @intFromEnum(role)) * ws.n_classes + @intFromEnum(c);
            if (self.count[k] == 0) continue;
            const cnt: f64 = @floatFromInt(self.count[k]);
            n += cnt;
            d += (ev.cls_bpb[k] - self.exactBpb(k)) * cnt;
        }
        return if (n > 0) d / n else std.math.nan(f64);
    }

    fn wsG4(self: *const Classes, ev: *const EvalResult) ws.G4 {
        return ws.G4.of(self.wsDelta(ev, .ctx, .body_first), self.wsDelta(ev, .never, .body_first), self.wsDelta(ev, .ctx, .body_recur));
    }
};

fn loadClasses(gpa: std.mem.Allocator, io: Io, dir: []const u8, n_bytes: usize, doc_len: usize) !?Classes {
    if (try loadWsClasses(gpa, io, dir, n_bytes)) |c| return c;
    return loadDoclexClasses(gpa, io, dir, n_bytes, doc_len);
}

/// WorldStream packages: val.cls (class | role << 4) and val.nll.
fn loadWsClasses(gpa: std.mem.Allocator, io: Io, dir: []const u8, n_bytes: usize) !?Classes {
    var buf: [512]u8 = undefined;
    const raw = Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}/val.cls", .{dir}), gpa, .unlimited) catch return null;
    errdefer gpa.free(raw);
    if (raw.len != n_bytes) return error.BadDataFile;
    for (raw) |*c| {
        const r = c.* >> 4;
        const k = c.* & 15;
        if (r >= ws.n_roles or k >= ws.n_classes) return error.BadDataFile;
        c.* = r * ws.n_classes + k;
    }
    var res: Classes = .{ .cls = raw, .n = max_classes, .names = &ws_class_names, .worldstream = true, .count = @splat(0), .true_bits = @splat(std.math.nan(f64)) };
    for (raw) |c| res.count[c] += 1;
    try addTrueBits(gpa, io, dir, n_bytes, &res);
    return res;
}

fn addTrueBits(gpa: std.mem.Allocator, io: Io, dir: []const u8, n_bytes: usize, res: *Classes) !void {
    var buf: [512]u8 = undefined;
    if (Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}/val.nll", .{dir}), gpa, .unlimited)) |nll_bytes| {
        defer gpa.free(nll_bytes);
        if (nll_bytes.len == n_bytes * 4) {
            res.true_bits = @splat(0);
            for (0..n_bytes) |i| res.true_bits[res.cls[i]] += @as(f32, @bitCast(nll_bytes[i * 4 ..][0..4].*));
        }
    } else |_| {}
}

/// WorldStream: model-minus-exact bits on the test documents' bodies, ctx and never, by class.
fn logWsDeltas(log: *Io.Writer, cl: *const Classes, ev: *const EvalResult) !void {
    const d_ctx = cl.wsDelta(ev, .ctx, null);
    const d_never = cl.wsDelta(ev, .never, null);
    try log.print("worldstream test bodies: Δctx {d:.4}  Δnever {d:.4}  ratio {d:.3}", .{ d_ctx, d_never, d_ctx / d_never });
    for ([_]ws.Class{ .body_shared, .body_first, .body_recur }) |c| {
        const a = cl.wsDelta(ev, .ctx, c);
        if (!std.math.isFinite(a)) continue;
        try log.print("  {s} {d:.4} / {d:.4}", .{ ws.class_names[@intFromEnum(c)], a, cl.wsDelta(ev, .never, c) });
    }
    const g = cl.wsG4(ev);
    try log.print("\nG4 (in-context): gain {d:.4} of headroom {d:.4} bit/B, share {d:.3} (needs >= {d:.2} and gain >= {d:.2}): {s}\n", .{
        g.gain, g.headroom, g.share, ws.g4_min_share, ws.g4_min_gain, if (g.met) "met" else "not met",
    });
    if (std.math.isFinite(ev.delta_mem) and std.math.isFinite(ev.delta_mem_zero)) {
        const denom = ev.delta_mem_zero - d_ctx;
        const eta0 = if (@abs(denom) > 1e-9) (ev.delta_mem_zero - ev.delta_mem) / denom else std.math.nan(f64);
        const eta4 = if (@abs(denom) > 1e-9 and std.math.isFinite(ev.delta_mem_k4)) (ev.delta_mem_zero - ev.delta_mem_k4) / denom else std.math.nan(f64);
        const eta16 = if (@abs(denom) > 1e-9 and std.math.isFinite(ev.delta_mem_k16)) (ev.delta_mem_zero - ev.delta_mem_k16) / denom else std.math.nan(f64);
        const eta64 = if (@abs(denom) > 1e-9 and std.math.isFinite(ev.delta_mem_k64)) (ev.delta_mem_zero - ev.delta_mem_k64) / denom else std.math.nan(f64);
        const denom_f = ev.delta_mem_zero_first - cl.wsDelta(ev, .ctx, .body_first);
        const eta0_f = if (@abs(denom_f) > 1e-9) (ev.delta_mem_zero_first - ev.delta_mem_first) / denom_f else std.math.nan(f64);
        try log.print("FastMem val probe (K=1/4/16/64 worlds): Δmem {d:.4}/{d:.4}/{d:.4}/{d:.4} vs M=0 {d:.4} (η {d:.3}/{d:.3}/{d:.3}/{d:.3}; K=1 first {d:.4} vs {d:.4}, η_first {d:.3}; β_hdr/body {d:.4}/{d:.4})\n", .{
            ev.delta_mem, ev.delta_mem_k4, ev.delta_mem_k16, ev.delta_mem_k64, ev.delta_mem_zero, eta0, eta4, eta16, eta64, ev.delta_mem_first, ev.delta_mem_zero_first, eta0_f, ev.beta_hdr, ev.beta_body,
        });
    }
}

fn loadDoclexClasses(gpa: std.mem.Allocator, io: Io, dir: []const u8, n_bytes: usize, doc_len: usize) !?Classes {
    const sampler = @import("../synth/sampler.zig");
    var buf: [512]u8 = undefined;
    const hdr = Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}/val.hdr", .{dir}), gpa, .unlimited) catch return null;
    defer gpa.free(hdr);
    const lab = try Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}/val.labels", .{dir}), gpa, .unlimited);
    defer gpa.free(lab);
    const docs = n_bytes / doc_len;
    const L = @sizeOf(sampler.Label);
    if (hdr.len != docs * 4 or lab.len != n_bytes * L) return error.BadDataFile;
    const cls = try gpa.alloc(u8, n_bytes);
    errdefer gpa.free(cls);
    var last = try gpa.alloc(usize, 65536);
    defer gpa.free(last);
    for (0..docs) |d| {
        const H: usize = std.mem.readInt(u32, hdr[d * 4 ..][0..4], .little);
        const base = d * doc_len;
        @memset(cls[base..][0..H], 0);
        @memset(last, std.math.maxInt(usize));
        var t = H;
        while (t < doc_len) {
            // one motif instance: from t to the next motif end
            const motif = std.mem.readInt(u16, lab[(base + t) * L + 2 ..][0..2], .little);
            var e = t;
            while (e + 1 < doc_len and lab[(base + e) * L + 5] & sampler.flag_end_l2 == 0) e += 1;
            const prev = last[motif];
            const c: u8 = if (prev == std.math.maxInt(usize)) 1 else if (t - prev <= recur_window) 2 else 3;
            @memset(cls[base + t .. base + e + 1], c);
            last[motif] = t;
            t = e + 1;
        }
    }
    var res: Classes = .{ .cls = cls, .n = n_doclex_classes, .names = &doclex_class_names, .worldstream = false, .count = @splat(0), .true_bits = @splat(std.math.nan(f64)) };
    for (cls) |c| res.count[c] += 1;
    try addTrueBits(gpa, io, dir, n_bytes, &res);
    return res;
}

fn loadSplit(gpa: std.mem.Allocator, io: Io, dir: []const u8, split: []const u8, doc_len: usize) !Data {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/{s}.bytes", .{ dir, split });
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    if (bytes.len % doc_len != 0) return error.BadDataFile;
    return .{ .bytes = bytes, .docs = bytes.len / doc_len };
}

/// Fill inputs/targets for documents `doc_ids` (one sequence of length T per document).
fn makeBatch(data: Data, doc_ids: []const usize, T: usize, inputs: []i32, targets: []i32) void {
    for (doc_ids, 0..) |doc, b| {
        const src = data.bytes[doc * T ..][0..T];
        inputs[b * T] = @intCast(cfgmod.bos);
        for (0..T) |t| {
            targets[b * T + t] = src[t];
            if (t + 1 < T) inputs[b * T + t + 1] = src[t];
        }
    }
}

/// Analytic FLOPs per predicted byte for one forward pass (matmuls + attention scores and
/// weighted values); training costs ~3x. Embedding lookups and elementwise ops are ignored.
pub fn forwardFlopsPerByte(c: Config) f64 {
    const d: f64 = @floatFromInt(c.d_model);
    const ff: f64 = @floatFromInt(c.d_ff);
    const L: f64 = @floatFromInt(c.n_layers);
    const T: usize = c.seq_len;
    var attn: f64 = 0;
    for (0..c.n_layers) |l| {
        const w: u64 = c.layerWindow(@intCast(l));
        var keys: f64 = 0; // average number of keys per query
        for (0..T) |t| keys += @floatFromInt(@min(@as(u64, t), w) + 1);
        attn += 4 * d * keys / @as(f64, @floatFromInt(T));
    }
    const mat = L * 2 * (d * 3 * d + d * d + 2 * d * ff) + 2 * d * @as(f64, @floatFromInt(c.vocab_out));
    return mat + attn + c.mem.flopsPerByte(c.d_model);
}

/// Stateful multi-world mini-stream sampler built on the fly from `WorldSet.train` ctx windows
/// in `train.bytes` (each ctx window holds [intro(w), later(w)] of length 2 * N).
const WsMiniStream = struct {
    ctx_ids: []usize,
    cursor: usize = 0,
    rng: Rng,
    ring: [512]?usize = @splat(null),
    pos: usize = 0,
    docs_since_reset: usize = 0,

    fn init(gpa: std.mem.Allocator, data: Data, T: usize, seed: u64) !WsMiniStream {
        const N = T / 2;
        var list: std.ArrayList(usize) = .empty;
        errdefer list.deinit(gpa);
        for (0..data.docs) |i| {
            const win = data.bytes[i * T ..][0..T];
            const t0 = ws.parseTag(win[0..N]) catch continue;
            const t1 = ws.parseTag(win[N..T]) catch continue;
            if (t0 == t1) try list.append(gpa, i);
        }
        const ids = try list.toOwnedSlice(gpa);
        var rng = Rng.derive(seed, 0x464D_5354, 0);
        rng.shuffle(usize, ids);
        return .{ .ctx_ids = ids, .rng = rng };
    }

    fn deinit(self: *WsMiniStream, gpa: std.mem.Allocator) void {
        gpa.free(self.ctx_ids);
    }

    fn nextCtx(self: *WsMiniStream) usize {
        if (self.cursor == self.ctx_ids.len) {
            self.rng.shuffle(usize, self.ctx_ids);
            self.cursor = 0;
        }
        const id = self.ctx_ids[self.cursor];
        self.cursor += 1;
        return id;
    }

    const SegInfo = struct { reset: bool, n_streams: usize, l_seq: usize };

    fn writeDoc(doc_bytes: []const u8, slot: usize, N: usize, inputs: []i32, targets: []i32) void {
        inputs[slot * N] = @intCast(cfgmod.bos);
        for (0..N) |t| {
            targets[slot * N + t] = doc_bytes[t];
            if (t + 1 < N) inputs[slot * N + t + 1] = doc_bytes[t];
        }
    }

    /// Fill `s_seg` documents of length N = T/2 into `inputs`/`targets`.
    /// When `reset_docs` divides `s_seg` and is `< s_seg` (e.g. `reset_docs == 2` for Rung-1
    /// single-world pairs), runs `n_streams = s_seg / reset_docs` parallel independent streams.
    fn nextSegment(self: *WsMiniStream, data: Data, T: usize, s_seg: usize, reset_docs: usize, inputs: []i32, targets: []i32) SegInfo {
        const N = T / 2;
        if (reset_docs == 2 and s_seg % 2 == 0) {
            const n_str = s_seg / 2;
            for (0..n_str) |s| {
                const win_id = self.nextCtx();
                writeDoc(data.bytes[win_id * T ..][0..N], 2 * s, N, inputs, targets);
                writeDoc(data.bytes[win_id * T + N ..][0..N], 2 * s + 1, N, inputs, targets);
            }
            return .{ .reset = true, .n_streams = n_str, .l_seq = 2 * N };
        }
        if (reset_docs > 2 and reset_docs < s_seg and s_seg % reset_docs == 0) {
            const n_str = s_seg / reset_docs;
            var local_ring: [64]?usize = @splat(null);
            for (0..n_str) |s| {
                @memset(local_ring[0..reset_docs], null);
                for (0..reset_docs) |p| {
                    const doc_bytes: []const u8 = if (local_ring[p]) |win_id| blk: {
                        local_ring[p] = null;
                        break :blk data.bytes[win_id * T + N ..][0..N];
                    } else blk: {
                        const win_id = self.nextCtx();
                        const rem = reset_docs - 1 - p;
                        if (rem >= 1) {
                            const delay = 1 + self.rng.below(rem);
                            var off = delay;
                            while (off <= rem) : (off += 1) {
                                if (local_ring[p + off] == null) {
                                    local_ring[p + off] = win_id;
                                    break;
                                }
                            }
                        }
                        break :blk data.bytes[win_id * T ..][0..N];
                    };
                    writeDoc(doc_bytes, s * reset_docs + p, N, inputs, targets);
                }
            }
            return .{ .reset = true, .n_streams = n_str, .l_seq = reset_docs * N };
        }
        var do_reset = false;
        if (reset_docs > 0 and self.docs_since_reset >= reset_docs) {
            do_reset = true;
            self.docs_since_reset = 0;
            @memset(&self.ring, null);
        }
        for (0..s_seg) |b| {
            const slot = self.pos % self.ring.len;
            const doc_bytes: []const u8 = if (self.ring[slot]) |win_id| blk: {
                self.ring[slot] = null;
                break :blk data.bytes[win_id * T + N ..][0..N];
            } else blk: {
                const win_id = self.nextCtx();
                const rem: usize = if (reset_docs > 0) (reset_docs -| 1) -| self.docs_since_reset else 256;
                if (rem >= 1) {
                    const short_hi: usize = @min(rem + 1, @max(2, s_seg));
                    const long_hi: usize = @min(rem, 256);
                    const p_short: f64 = if (reset_docs >= 16 or reset_docs == 0) 0.5 else 0.75;
                    const delay: usize = if (short_hi > long_hi or self.rng.uniform() < p_short)
                        1 + self.rng.below(short_hi - 1)
                    else blk_d: {
                        // Log-uniform long-range delay in [short_hi, long_hi] covering 8..256 docs smoothly.
                        const lo_f: f64 = @floatFromInt(short_hi);
                        const hi_f: f64 = @floatFromInt(long_hi);
                        const d_f = @round(lo_f * std.math.pow(f64, hi_f / lo_f, self.rng.uniform()));
                        break :blk_d @min(long_hi, @max(short_hi, @as(usize, @intFromFloat(d_f))));
                    };
                    var off = delay;
                    const max_off = @min(rem, self.ring.len - 1);
                    while (off <= max_off) : (off += 1) {
                        const dst = (self.pos + off) % self.ring.len;
                        if (self.ring[dst] == null) {
                            self.ring[dst] = win_id;
                            break;
                        }
                    }
                }
                break :blk data.bytes[win_id * T ..][0..N];
            };
            self.pos += 1;
            self.docs_since_reset += 1;
            writeDoc(doc_bytes, b, N, inputs, targets);
        }
        return .{ .reset = do_reset, .n_streams = 1, .l_seq = s_seg * N };
    }
};

pub fn lrAt(o: Options, step: usize) f32 {
    if (step < o.warmup) return o.lr * @as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(o.warmup));
    const span = @max(1, o.steps - o.warmup);
    const prog: f32 = @as(f32, @floatFromInt(step - o.warmup)) / @as(f32, @floatFromInt(span));
    const cos = 0.5 * (1 + @cos(std.math.pi * @min(prog, 1)));
    return o.lr * (o.min_lr_frac + (1 - o.min_lr_frac) * cos);
}

const EvalResult = struct {
    /// Bits per byte (for HPGM: the negative ELBO, one posterior sample per document).
    bpb: f64,
    /// HPGM only: rate decomposition in bits per byte (byte bits given latents, boundary
    /// bits, latent bits) and mean segment length.
    rate_d: f64 = std.math.nan(f64),
    rate_m: f64 = std.math.nan(f64),
    rate_z: f64 = std.math.nan(f64),
    bytes_per_segment: f64 = std.math.nan(f64),
    /// Mean bits per byte in 64 position bins.
    by_pos: [64]f64,
    /// Mean bits per byte near regime starts (NaN without labels).
    near_bpb: f64 = std.math.nan(f64),
    /// Auxiliary prediction heads (Architecture A / C probes): val cosine per horizon.
    aux: auxmod.EvalStats = .{},
    /// doclex: bits per byte per byte class (header, body first / near / far recurrence).
    cls_bpb: [max_classes]f64 = @splat(std.math.nan(f64)),
    /// FastMem val probe: Δ on later(w) body bytes with K=1/4/16/64 worlds in M vs M=0.
    delta_mem: f64 = std.math.nan(f64),
    delta_mem_k4: f64 = std.math.nan(f64),
    delta_mem_k16: f64 = std.math.nan(f64),
    delta_mem_k64: f64 = std.math.nan(f64),
    delta_mem_zero: f64 = std.math.nan(f64),
    delta_mem_first: f64 = std.math.nan(f64),
    delta_mem_zero_first: f64 = std.math.nan(f64),
    beta_hdr: f64 = std.math.nan(f64),
    beta_body: f64 = std.math.nan(f64),
};

/// The auxiliary prediction module of a model, if it has active heads.
fn auxOf(model: anytype) ?*auxmod.Aux {
    if (comptime !@hasField(@TypeOf(model.*), "aux")) return null;
    return if (model.aux.nh > 0) &model.aux else null;
}

/// Validation BPB. `nll_out` (optional, one entry per byte) receives per-byte bits.
fn evaluate(gpa: std.mem.Allocator, model: anytype, data: Data, T: usize, near: ?Near, classes: ?*const Classes, nll_out: ?[]f32) !EvalResult {
    const z = perf.zone("train.evaluate");
    defer z.end();
    const B = model.B;
    const inputs = try gpa.alloc(i32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, B * T);
    defer gpa.free(targets);
    const losses = try gpa.alloc(f32, B * T);
    defer gpa.free(losses);
    var ids: [64]usize = undefined;
    var total: f64 = 0;
    var near_total: f64 = 0;
    var cls_total: [max_classes]f64 = @splat(0);
    var by_pos: [64]f64 = @splat(0);
    const bin = (T + 63) / 64;
    const has_rates = @hasDecl(@TypeOf(model.*), "stats");
    var rates: [3]f64 = @splat(0);
    var segs: f64 = 0;
    var batch_i: usize = 0;
    var doc: usize = 0;
    if (auxOf(model)) |ax| try ax.evalReset(model.dev);
    while (doc < data.docs) {
        const n = @min(B, data.docs - doc);
        for (0..B) |b| ids[b] = doc + @min(b, n - 1); // pad a short last batch by repetition
        makeBatch(data, ids[0..B], T, inputs, targets);
        try model.setBatch(inputs, targets);
        if (comptime has_rates) try setOracle(model, data, ids[0..B], T, inputs);
        if (comptime has_rates) model.setNoiseSeed(evalNoiseSeed(batch_i));
        batch_i += 1;
        try model.forward(false);
        try model.getLosses(losses);
        if (comptime has_rates) {
            // the padded copies of a short last batch are counted with weight n / B
            const st = try model.stats();
            const w = @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(B));
            rates[0] += st.ce * w;
            rates[1] += st.klb * w;
            rates[2] += st.klz * w;
            segs += @as(f64, @floatFromInt(st.segments)) * w;
        }
        for (0..n) |b| {
            const base = (doc + b) * T;
            for (losses[b * T ..][0..T], 0..) |x, t| {
                total += x;
                by_pos[t / bin] += x;
                if (near) |nr| {
                    if (nr.mask[base + t]) near_total += x;
                }
                if (classes) |cl| cls_total[cl.cls[base + t]] += x;
                if (nll_out) |o| o[base + t] = @floatCast(x / std.math.ln2);
            }
        }
        doc += n;
    }
    const ln2 = std.math.ln2;
    var res: EvalResult = .{ .bpb = total / (@as(f64, @floatFromInt(data.docs * T)) * ln2), .by_pos = undefined };
    if (near) |nr| res.near_bpb = near_total / (@as(f64, @floatFromInt(nr.count)) * ln2);
    if (classes) |cl| for (0..cl.n) |c| {
        if (cl.count[c] > 0) res.cls_bpb[c] = cls_total[c] / (@as(f64, @floatFromInt(cl.count[c])) * ln2);
    };
    if (auxOf(model)) |ax| res.aux = try ax.evalStats(model.dev);
    if (comptime has_rates) {
        const batches = @as(f64, @floatFromInt(data.docs)) / @as(f64, @floatFromInt(B));
        res.rate_d = rates[0] / (batches * ln2);
        res.rate_m = rates[1] / (batches * ln2);
        res.rate_z = rates[2] / (batches * ln2);
        res.bytes_per_segment = @as(f64, @floatFromInt(data.docs * T)) / segs;
    }
    for (0..64) |i| {
        const w = @min(bin, T -| i * bin);
        res.by_pos[i] = if (w > 0) by_pos[i] / (@as(f64, @floatFromInt(data.docs * w)) * ln2) else std.math.nan(f64);
    }
    // FastMem Rung-1 (d=0) single-world val probe: write intro(w) into M (fp16-committed), then
    // score later(w) at length N = T/2 with M(intro) vs M = 0 (apples-to-apples at the same length).
    if (comptime @hasField(@TypeOf(model.*), "fm")) {
        if (model.c.mem.enabled() and T % 2 == 0) if (classes) |cl| if (cl.worldstream) {
            const N = T / 2;
            var ctx_list: std.ArrayList(usize) = .empty;
            defer ctx_list.deinit(gpa);
            for (0..data.docs) |d| {
                if (cl.cls[d * T + N] / ws.n_classes == @intFromEnum(ws.Role.ctx)) try ctx_list.append(gpa, d);
            }
            if (ctx_list.items.len > 0) {
                var mem_cls: [max_classes]f64 = @splat(0);
                var zero_cls: [max_classes]f64 = @splat(0);
                var b_hdr_sum: f64 = 0;
                var b_hdr_cnt: usize = 0;
                var b_body_sum: f64 = 0;
                var b_body_cnt: usize = 0;
                const s_eval = 2 * B;
                const hp_m: usize = model.c.mem.projHeads();
                const beta_host = try gpa.alloc(f32, s_eval * N * hp_m);
                defer gpa.free(beta_host);
                const is_chunked_mem = comptime (@TypeOf(model.*) == bdet.Model or @TypeOf(model.*) == hpgm.Model);
                const cstart_host = if (comptime is_chunked_mem) try gpa.alloc(i32, s_eval * N) else &[_]i32{};
                defer if (comptime is_chunked_mem) gpa.free(cstart_host);
                const cstart2_host = if (comptime @TypeOf(model.*) == bdet.Model) try gpa.alloc(i32, s_eval * N) else &[_]i32{};
                defer if (comptime @TypeOf(model.*) == bdet.Model) gpa.free(cstart2_host);
                var idx: usize = 0;
                while (idx < ctx_list.items.len) {
                    const n = @min(s_eval, ctx_list.items.len - idx);
                    // 1. Write intro(w) -> commitMem (fp16) -> read later(w)
                    try model.resetMem();
                    for (0..n) |b| {
                        const d = ctx_list.items[idx + b];
                        WsMiniStream.writeDoc(data.bytes[d * T ..][0..N], b, N, inputs, targets);
                    }
                    model.setShape(n, N);
                    model.setMemMode(n, N, true);
                    try model.setBatch(inputs[0 .. n * N], targets[0 .. n * N]);
                    if (comptime has_rates) model.setNoiseSeed(evalNoiseSeed(idx + 0x10000));
                    try model.forward(false);
                    // Measure header vs body write-gate selectivity on intro(w)
                    if (comptime is_chunked_mem) {
                        const is_l2_cls = if (comptime @TypeOf(model.*) == bdet.Model) model.c.hasL2MainCls() else false;
                        const Tc_mem = if (comptime @TypeOf(model.*) == bdet.Model) (if (is_l2_cls) model.Tc2 else model.Tc) else model.Tc;
                        const nb_len = n * Tc_mem * hp_m;
                        try model.dev.download(f32, beta_host[0..nb_len], model.fm.beta.slice(0, nb_len));
                        try model.dev.download(i32, cstart_host[0 .. n * N], model.cstart.slice(0, n * N));
                        if (comptime @TypeOf(model.*) == bdet.Model) {
                            if (is_l2_cls) try model.dev.download(i32, cstart2_host[0 .. n * model.Tc], model.cstart2.slice(0, n * model.Tc));
                        }
                        for (0..n) |b| {
                            const base = ctx_list.items[idx + b] * T;
                            const cnt: usize = if (comptime @TypeOf(model.*) == bdet.Model)
                                @intCast(if (is_l2_cls) model.host_counts2[b] else model.host_counts[b])
                            else
                                @intCast(model.host_counts[b]);
                            for (0..cnt) |j| {
                                const pos: usize = if (comptime @TypeOf(model.*) == bdet.Model) blk_pos: {
                                    if (is_l2_cls) {
                                        const c1: usize = @intCast(cstart2_host[b * model.Tc + j]);
                                        break :blk_pos @intCast(cstart_host[b * N + c1]);
                                    }
                                    break :blk_pos @intCast(cstart_host[b * N + j]);
                                } else @intCast(cstart_host[b * N + j]);
                                const wc = cl.cls[base + pos] % ws.n_classes;
                                const is_hdr = wc == @intFromEnum(ws.Class.header_world) or wc == @intFromEnum(ws.Class.header_known);
                                const is_body = wc == @intFromEnum(ws.Class.body_shared) or wc == @intFromEnum(ws.Class.body_first) or wc == @intFromEnum(ws.Class.body_recur);
                                if (!is_hdr and !is_body) continue;
                                var bs: f64 = 0;
                                for (0..hp_m) |h| bs += beta_host[(b * Tc_mem + j) * hp_m + h];
                                bs /= @floatFromInt(hp_m);
                                if (is_hdr) {
                                    b_hdr_sum += bs;
                                    b_hdr_cnt += 1;
                                } else {
                                    b_body_sum += bs;
                                    b_body_cnt += 1;
                                }
                            }
                        }
                    } else {
                        const nb_len = n * N * hp_m;
                        try model.dev.download(f32, beta_host[0..nb_len], model.fm.beta.slice(0, nb_len));
                        for (0..n) |b| {
                            const base = ctx_list.items[idx + b] * T;
                            for (0..N) |t| {
                                const wc = cl.cls[base + t] % ws.n_classes;
                                const is_hdr = wc == @intFromEnum(ws.Class.header_world) or wc == @intFromEnum(ws.Class.header_known);
                                const is_body = wc == @intFromEnum(ws.Class.body_shared) or wc == @intFromEnum(ws.Class.body_first) or wc == @intFromEnum(ws.Class.body_recur);
                                if (!is_hdr and !is_body) continue;
                                var bs: f64 = 0;
                                for (0..hp_m) |h| bs += beta_host[(b * N + t) * hp_m + h];
                                bs /= @floatFromInt(hp_m);
                                if (is_hdr) {
                                    b_hdr_sum += bs;
                                    b_hdr_cnt += 1;
                                } else {
                                    b_body_sum += bs;
                                    b_body_cnt += 1;
                                }
                            }
                        }
                    }
                    try model.commitMem(n);
                    for (0..n) |b| {
                        const d = ctx_list.items[idx + b];
                        WsMiniStream.writeDoc(data.bytes[d * T + N ..][0..N], b, N, inputs, targets);
                    }
                    model.setMemMode(n, N, false);
                    try model.setBatch(inputs[0 .. n * N], targets[0 .. n * N]);
                    if (comptime has_rates) model.setNoiseSeed(evalNoiseSeed(idx + 0x20000));
                    try model.forward(false);
                    try model.getLosses(losses[0 .. n * N]);
                    for (0..n) |b| {
                        const base = ctx_list.items[idx + b] * T + N;
                        for (losses[b * N ..][0..N], 0..) |x, t| mem_cls[cl.cls[base + t]] += x;
                    }
                    // 2. Same later(w) with M = 0 read-only (exact single-doc baseline)
                    try model.resetMem();
                    if (comptime has_rates) model.setNoiseSeed(evalNoiseSeed(idx + 0x20000));
                    try model.forward(false);
                    try model.getLosses(losses[0 .. n * N]);
                    for (0..n) |b| {
                        const base = ctx_list.items[idx + b] * T + N;
                        for (losses[b * N ..][0..N], 0..) |x, t| zero_cls[cl.cls[base + t]] += x;
                    }
                    idx += n;
                }
                model.setShape(B, T);
                model.setMemMode(B, T, false);
                try model.resetMem();
                var n_all: f64 = 0;
                var d_mem: f64 = 0;
                var d_zero: f64 = 0;
                for ([_]ws.Class{ .body_shared, .body_first, .body_recur }) |cc| {
                    const k = @as(usize, @intFromEnum(ws.Role.ctx)) * ws.n_classes + @intFromEnum(cc);
                    if (cl.count[k] == 0) continue;
                    const cnt: f64 = @floatFromInt(cl.count[k]);
                    const mb = mem_cls[k] / (cnt * ln2);
                    const zb = zero_cls[k] / (cnt * ln2);
                    const ex = cl.exactBpb(k);
                    n_all += cnt;
                    d_mem += (mb - ex) * cnt;
                    d_zero += (zb - ex) * cnt;
                    if (cc == .body_first) {
                        res.delta_mem_first = mb - ex;
                        res.delta_mem_zero_first = zb - ex;
                    }
                }
                if (n_all > 0) {
                    res.delta_mem = d_mem / n_all;
                    res.delta_mem_zero = d_zero / n_all;
                }
                if (b_hdr_cnt > 0) res.beta_hdr = b_hdr_sum / @as(f64, @floatFromInt(b_hdr_cnt));
                if (b_body_cnt > 0) res.beta_body = b_body_sum / @as(f64, @floatFromInt(b_body_cnt));
                // Multi-world K=4, K=16, and K=64 val probes: write K intros into M (quantized between docs),
                // then replicate committed M across available streams to score later(w) documents in parallel.
                const st_elems = model.c.mem.stateElems();
                for ([_]struct { k: usize, out: *f64 }{ .{ .k = 4, .out = &res.delta_mem_k4 }, .{ .k = 16, .out = &res.delta_mem_k16 }, .{ .k = 64, .out = &res.delta_mem_k64 } }) |probe| {
                    const K = probe.k;
                    const n_groups = ctx_list.items.len / K;
                    if (n_groups == 0) continue;
                    var mk_cls: [max_classes]f64 = @splat(0);
                    var mk_cnt: [max_classes]usize = @splat(0);
                    var g: usize = 0;
                    while (g < n_groups) {
                        const ng = @min(s_eval, n_groups - g);
                        try model.resetMem();
                        model.setShape(ng, N);
                        for (0..K) |j| {
                            for (0..ng) |b| {
                                const d = ctx_list.items[(g + b) * K + j];
                                WsMiniStream.writeDoc(data.bytes[d * T ..][0..N], b, N, inputs, targets);
                            }
                            model.setMemMode(ng, N, true);
                            try model.setBatch(inputs[0 .. ng * N], targets[0 .. ng * N]);
                            if (comptime has_rates) model.setNoiseSeed(evalNoiseSeed(g * K + j + 0x30000));
                            try model.forward(false);
                            try model.commitMem(ng);
                        }
                        const reps = @min(s_eval / ng, K);
                        if (reps > 1) {
                            // Replicate each group's committed M in reverse order so dst >= src (zero overlap).
                            var bi: usize = ng;
                            while (bi > 0) {
                                bi -= 1;
                                const src_m = model.fm.m_init.slice(bi * st_elems, st_elems);
                                var ri: usize = reps;
                                while (ri > 0) {
                                    ri -= 1;
                                    const dst_idx = bi * reps + ri;
                                    if (dst_idx != bi) try model.dev.copy(f32, model.fm.m_init.slice(dst_idx * st_elems, st_elems), src_m);
                                }
                            }
                        }
                        const s_read = ng * reps;
                        model.setShape(s_read, N);
                        model.setMemMode(s_read, N, false);
                        var j: usize = 0;
                        while (j < K) {
                            const nr = @min(reps, K - j);
                            for (0..ng) |b| {
                                for (0..reps) |r| {
                                    const jj = j + @min(r, nr - 1);
                                    const d = ctx_list.items[(g + b) * K + jj];
                                    WsMiniStream.writeDoc(data.bytes[d * T + N ..][0..N], b * reps + r, N, inputs, targets);
                                }
                            }
                            try model.setBatch(inputs[0 .. s_read * N], targets[0 .. s_read * N]);
                            if (comptime has_rates) model.setNoiseSeed(evalNoiseSeed(g * K + j + 0x40000));
                            try model.forward(false);
                            try model.getLosses(losses[0 .. s_read * N]);
                            for (0..ng) |b| {
                                for (0..nr) |r| {
                                    const slot = b * reps + r;
                                    const base = ctx_list.items[(g + b) * K + j + r] * T + N;
                                    for (losses[slot * N ..][0..N], 0..) |x, t| {
                                        const ci_ = cl.cls[base + t];
                                        mk_cls[ci_] += x;
                                        mk_cnt[ci_] += 1;
                                    }
                                }
                            }
                            j += nr;
                        }
                        g += ng;
                    }
                    var na: f64 = 0;
                    var dm: f64 = 0;
                    for ([_]ws.Class{ .body_shared, .body_first, .body_recur }) |cc| {
                        const ck = @as(usize, @intFromEnum(ws.Role.ctx)) * ws.n_classes + @intFromEnum(cc);
                        if (mk_cnt[ck] == 0) continue;
                        const cnt: f64 = @floatFromInt(mk_cnt[ck]);
                        na += cnt;
                        dm += (mk_cls[ck] / (cnt * ln2) - cl.exactBpb(ck)) * cnt;
                    }
                    if (na > 0) probe.out.* = dm / na;
                }
                model.setShape(B, T);
                model.setMemMode(B, T, false);
                try model.resetMem();
            }
        };
    }
    return res;
}

fn seconds(io: Io, since: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
}

pub fn run(gpa: std.mem.Allocator, io: Io, o: Options, log: *Io.Writer) !void {
    switch (o.arch) {
        .flat => |c| try runModel(gpt.Model, c, gpa, io, o, log),
        .bdet => |c| try runModel(bdet.Model, c, gpa, io, o, log),
        .hpgm => |c| try runModel(hpgm.Model, c, gpa, io, o, log),
    }
}

fn describeModel(cfg: anytype, n_params: usize, gpa: std.mem.Allocator, log: *Io.Writer) !void {
    if (@TypeOf(cfg) == Config) {
        const c = cfg;
        const ctx_str = if (c.context) |w| try std.fmt.allocPrint(gpa, "{d}", .{w}) else try gpa.dupe(u8, "full");
        defer gpa.free(ctx_str);
        try log.print("model: flat, d={d} L={d} H={d} ff={d} context={s}, {d} params, {d:.2} MFLOP/byte fwd", .{ c.d_model, c.n_layers, c.n_heads, c.d_ff, ctx_str, n_params, forwardFlopsPerByte(c) * 1e-6 });
        if (c.mem.enabled()) {
            try log.print(", FastMem({s} L={d} H={d} dk={d} dv={d} topk={d} bb={d:.1} wl1={d:.3} {d}b S={d} B{s}{s})", .{
                if (c.mem.isRouted()) "routed" else "dense",
                c.mem.insertAfter(c.n_layers),
                c.mem.heads,
                c.mem.d_k,
                c.mem.d_v,
                c.mem.topk,
                c.mem.beta_bias_init,
                c.mem.write_l1,
                c.mem.effectiveStateBits(),
                c.mem.storedBytes(),
                if (c.mem.soft_norm) " sn" else "",
                if (c.mem.decay) " decay" else "",
            });
        }
        try log.writeAll("\n");
    } else if (@TypeOf(cfg) == hc.HpgmConfig) {
        const c = cfg;
        try log.print("model: HPGM (L=1, {s}, {s}), d={d} H={d} ff={d} layers enc/post/main/dec {d}/{d}/{d}/{d}, windows {d}/{d}/{d}, d_z {d}, n_max {d}, lookahead {d}, z lookahead {d}, {d} params", .{
            if (c.strict) "B-strict" else "B-res", if (c.z_cat) "cat" else "gauss", c.d_model, c.n_heads, c.d_ff, c.enc_layers, c.post_layers, c.main_layers, c.dec_layers, c.enc_window, c.post_window, c.dec_window, c.d_z, c.n_max, c.lookahead, c.z_lookahead, n_params,
        });
        if (c.mem.enabled()) {
            try log.print(", FastMem({s} main-L={d} H={d} dk={d} dv={d} topk={d} bb={d:.1} wl1={d:.3} {d}b S={d} B{s}{s})", .{
                if (c.mem.isRouted()) "routed" else "dense",
                c.mem.insertAfter(c.main_layers),
                c.mem.heads,
                c.mem.d_k,
                c.mem.d_v,
                c.mem.topk,
                c.mem.beta_bias_init,
                c.mem.write_l1,
                c.mem.effectiveStateBits(),
                c.mem.storedBytes(),
                if (c.mem.soft_norm) " sn" else "",
                if (c.mem.decay) " decay" else "",
            });
        }
        if (c.moe.enabled()) {
            try log.print(", SlowMoE(E={d} k={d} dff={d} bal={d:.3})", .{ c.moe.experts, c.moe.topk, c.moe.d_exp, c.moe.balance_weight });
        }
        try log.writeAll("\n");
    } else {
        const c = cfg;
        if (c.hasLevel2()) {
            try log.print("model: B-det (L=2{s}{s}{s}", .{
                if (c.pool_gate) ", pool-gate" else if (c.pool_main) ", pool" else "",
                if (c.hasL2HybridCls()) ", L1-CLS" else "",
                if (c.l2_route_k > 0) (if (c.l2_route_l1) ", L1-route" else ", L2-route") else "",
            });
            if (c.l2_route_k > 0) try log.print(" K={d}", .{c.l2_route_k});
            try log.print("), d={d} H={d} ff={d} layers {d}/{d}/{d}/{d}/{d} (enc1/enc2/main/dec2/dec1), windows {d}/{d}/{d}, n_max {d}/{d}, target {d}x{d} (w {d}/{d}), {d} params", .{
                c.d_model, c.n_heads, c.d_ff, c.enc_layers, c.enc2_layers, c.main_layers, c.dec2_layers, c.dec_layers,
                c.enc_window, c.mid_window, c.dec_window, c.n_max, c.n_max2, c.target_ratio, c.target_ratio2, c.ratio_weight, c.ratio_weight2, n_params,
            });
        } else {
            try log.print("model: B-det{s}, d={d} H={d} ff={d} layers enc/main/dec {d}/{d}/{d}, windows {d}/{d}, n_max {d}, target {d} B/chunk (weight {d}), {d} params", .{
                if (c.pool_gate) " (pool-gate)" else if (c.pool_main) " (pool)" else "",
                c.d_model, c.n_heads, c.d_ff, c.enc_layers, c.main_layers, c.dec_layers, c.enc_window, c.dec_window, c.n_max, c.target_ratio, c.ratio_weight, n_params,
            });
        }
        if (c.mem.enabled()) {
            try log.print(", FastMem({s} main-L={d} H={d} dk={d} dv={d} topk={d} bb={d:.1} wl1={d:.3} {d}b S={d} B{s}{s})", .{
                if (c.mem.isRouted()) "routed" else "dense",
                c.mem.insertAfter(c.main_layers),
                c.mem.heads,
                c.mem.d_k,
                c.mem.d_v,
                c.mem.topk,
                c.mem.beta_bias_init,
                c.mem.write_l1,
                c.mem.effectiveStateBits(),
                c.mem.storedBytes(),
                if (c.mem.soft_norm) " sn" else "",
                if (c.mem.decay) " decay" else "",
            });
        }
        try log.writeAll("\n");
    }
}

fn describeAux(a: auxmod.AuxConfig, flat: bool, log: *Io.Writer) !void {
    if (!a.enabled()) return;
    try log.print("auxiliary prediction ({s}): horizons", .{if (a.probe) "C, probes" else "A"});
    for (a.horizons[0..a.count()]) |k| try log.print(" {d}", .{k});
    try log.print(" {s}", .{if (flat) "patches" else "chunks"});
    if (flat) try log.print(" of {d} B", .{a.stride});
    try log.print(", weight {d}\n", .{a.lossWeight()});
}

/// Training FLOPs per byte of the auxiliary heads (forward GEMM, head gradient and, unless
/// probing, the gradient into the model), at `bytes_per_row` bytes per row.
fn auxTrainFlopsPerByte(a: auxmod.AuxConfig, d: u32, bytes_per_row: f64) f64 {
    const dd: f64 = @floatFromInt(d);
    const gemms: f64 = if (a.probe) 2 else 3;
    return @as(f64, @floatFromInt(a.count())) * gemms * 2 * dd * dd / bytes_per_row;
}

fn auxJson(j: *Json, a: auxmod.AuxConfig, flat: bool) !void {
    if (!a.enabled()) return;
    try j.key("aux");
    try j.beginObject();
    try j.fieldFloat("weight", a.weight);
    try j.key("horizons");
    try j.beginArray();
    for (a.horizons[0..a.count()]) |k| try j.int(k);
    try j.endArray();
    try j.fieldBool("probe", a.probe);
    if (flat) try j.fieldInt("stride", a.stride);
    try j.endObject();
}

fn runModel(comptime M: type, cfg_in: anytype, gpa: std.mem.Allocator, io: Io, o: Options, log: *Io.Writer) !void {
    // ---- data and known answers ----
    var sum_path_buf: [512]u8 = undefined;
    const sum_path = try std.fmt.bufPrint(&sum_path_buf, "{s}/summary.json", .{o.data_dir});
    const sum_text = try Io.Dir.cwd().readFileAlloc(io, sum_path, gpa, .limited(16 << 20));
    defer gpa.free(sum_text);
    const parsed = try std.json.parseFromSlice(BenchSummary, gpa, sum_text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const bench = parsed.value;
    const T = bench.doc_len;
    var c = cfg_in;
    c.seq_len = @intCast(T);
    try c.validate();
    const is_bdet = M == bdet.Model;
    const is_hpgm = M == hpgm.Model;

    var train = try loadSplit(gpa, io, o.data_dir, "train", T);
    defer gpa.free(train.bytes);
    var val = try loadSplit(gpa, io, o.data_dir, "val", T);
    defer gpa.free(val.bytes);
    if (is_hpgm and o.hpgm.ends_from != null) {
        if (o.hpgm.oracle_level > 0) return error.InvalidArgs;
        train.ends = try loadEndsFile(gpa, io, o.hpgm.ends_from.?, "train", train.bytes.len);
        val.ends = try loadEndsFile(gpa, io, o.hpgm.ends_from.?, "val", val.bytes.len);
        try log.print("posterior boundaries fixed to the ends in runs/{s}/{{train,val}}.ends\n", .{o.hpgm.ends_from.?});
    } else if (is_hpgm and o.hpgm.oracle_level > 0) {
        train.ends = try loadEnds(gpa, io, o.data_dir, "train", train.bytes.len, o.hpgm.oracle_level);
        val.ends = try loadEnds(gpa, io, o.data_dir, "val", val.bytes.len, o.hpgm.oracle_level);
        try log.print("oracle segmentation: posterior boundaries fixed to the true level-{d} ends\n", .{o.hpgm.oracle_level});
    }
    defer if (train.ends) |e| gpa.free(e);
    defer if (val.ends) |e| gpa.free(e);
    const oracle_buf = try gpa.alloc(i32, o.batch * T);
    defer gpa.free(oracle_buf);
    var near = try loadNear(gpa, io, o.data_dir, val.bytes.len);
    defer if (near) |*nr| nr.deinit(gpa);
    const true_near: f64 = if (near) |nr| nr.true_bits / @as(f64, @floatFromInt(nr.count)) else std.math.nan(f64);
    var classes = try loadClasses(gpa, io, o.data_dir, val.bytes.len, T);
    defer if (classes) |*cl| cl.deinit(gpa);
    const cls_ptr: ?*const Classes = if (classes) |*cl| cl else null;

    // ---- device and model ----
    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (!o.tf32) {
        try dev.setTf32(false);
    } else if (o.fp16) {
        try dev.setFp16Tc(true);
    }
    var model = try M.init(gpa, &dev, c, o.batch);
    defer model.deinit();
    const params = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(params);
    model.initParams(params, o.seed);
    var params_init: ?@import("ops.zig").Buf = null;
    defer if (params_init) |p0| dev.free(p0);
    if (o.init_from) |init_path| {
        const raw = try Io.Dir.cwd().readFileAlloc(io, init_path, gpa, .unlimited);
        defer gpa.free(raw);
        if (raw.len != params.len * @sizeOf(f32)) {
            std.log.err("--init-from '{s}': size mismatch (got {d} B, expected {d} B for {d} params)", .{
                init_path, raw.len, params.len * @sizeOf(f32), params.len,
            });
            return error.ParamMismatch;
        }
        @memcpy(std.mem.sliceAsBytes(params), raw);
        if (o.init_anchor_wd > 0.0 or o.init_anchor_clip > 0.0) {
            const p0 = try dev.alloc(f32, params.len);
            try dev.upload(f32, p0, params);
            params_init = p0;
        }
        try log.print("initialized weights from {s} ({d} params, warm-start SFT; init_anchor_wd={e:.2}, init_anchor_clip={e:.2})\n", .{
            init_path, params.len, o.init_anchor_wd, o.init_anchor_clip,
        });
    }
    try model.setParams(params);

    const n_params = model.paramCount();
    const mem = try dev.memInfo();
    try log.print("device: {s} (sm_{d}{d}, {d} SMs), model memory {d:.0} MiB, free {d:.0} MiB\n", .{
        dev.deviceName(), dev.cc_major, dev.cc_minor, dev.sm_count, @as(f64, @floatFromInt(model.deviceBytes())) / (1 << 20), @as(f64, @floatFromInt(mem.free)) / (1 << 20),
    });
    if (dev.fp16_tc)
        try log.print("FP16 tensor cores (FP32 accum) active for GEMMs and attention\n", .{})
    else if (o.tf32 and !dev.tf32)
        try log.print("tensor cores unavailable: strict f32 GEMMs and attention\n", .{});
    try log.print("data: {s} (preset {s}), {d} train / {d} val docs of {d} B, true val BPB {d:.4}\n", .{ o.data_dir, bench.preset, train.docs, val.docs, T, bench.splits.val.true_bpb });
    try describeModel(c, n_params, gpa, log);
    if (comptime M != hpgm.Model) try describeAux(c.aux, M == gpt.Model, log);
    try log.flush();

    // ---- output directory ----
    var run_dir_buf: [512]u8 = undefined;
    const run_dir = try std.fmt.bufPrint(&run_dir_buf, "runs/{s}", .{o.run_name});
    const cwd = Io.Dir.cwd();
    try cwd.createDirPath(io, run_dir);
    var dir = try cwd.openDir(io, run_dir, .{});
    defer dir.close(io);

    // ---- resume ----
    var start: usize = 0;
    var secs_before: f64 = 0;
    var resumed: ?Ckpt = null;
    if (o.resume_run) {
        if (try readCkpt(gpa, io, dir, &dev, &model, o, T)) |h| {
            resumed = h;
            start = h.step;
            secs_before = h.train_secs;
            try log.print("resumed from {s}/ckpt.bin at step {d} of {d} ({d:.0} s of training before)\n", .{ run_dir, start, o.steps, secs_before });
        } else try log.print("--resume: no {s}/ckpt.bin, starting at step 0\n", .{run_dir});
        try log.flush();
    }
    // log.csv: on resume keep the rows up to the checkpoint's step
    const old_csv: ?[]u8 = if (start > 0) dir.readFileAlloc(io, "log.csv", gpa, .unlimited) catch null else null;
    defer if (old_csv) |x| gpa.free(x);
    var csv_file = try dir.createFile(io, "log.csv", .{});
    defer csv_file.close(io);
    var csv_buf: [4096]u8 = undefined;
    var csv_w = csv_file.writer(io, &csv_buf);
    const csv = &csv_w.interface;
    try csv.writeAll("step,bytes_seen,lr,train_bpb,grad_norm,step_ms,bytes_per_s,bytes_per_chunk,ratio_loss,val_bpb,rate_d,rate_m,rate_z,beta_z,tau,aux_loss\n");
    if (old_csv) |txt| {
        var lines = std.mem.splitScalar(u8, txt, '\n');
        _ = lines.next();
        while (lines.next()) |line| {
            const comma = std.mem.indexOfScalar(u8, line, ',') orelse continue;
            const st = std.fmt.parseInt(usize, line[0..comma], 10) catch continue;
            if (st <= start) try csv.print("{s}\n", .{line});
        }
        try csv.flush();
    }

    // ---- training loop ----
    const B = o.batch;
    const ga = @max(1, o.grad_accum);
    const grad_acc: ?@import("ops.zig").Buf = if (ga > 1) try dev.alloc(f32, model.paramTotal()) else null;
    defer if (grad_acc) |g| dev.free(g);
    const inputs = try gpa.alloc(i32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, B * T);
    defer gpa.free(targets);
    const losses = try gpa.alloc(f32, B * T);
    defer gpa.free(losses);
    const perm = try gpa.alloc(usize, train.docs);
    defer gpa.free(perm);
    for (perm, 0..) |*p, i| p.* = i;
    var rng = Rng.derive(o.seed, 0x7472, 0);
    rng.shuffle(usize, perm);
    var cursor: usize = 0;
    var ids: [64]usize = undefined;
    if (B > ids.len) return error.BatchTooLarge;
    // resume: replay the batch order of the completed steps
    for (0..start * ga) |_| for (0..B) |_| {
        if (cursor == train.docs) {
            rng.shuffle(usize, perm);
            cursor = 0;
        }
        cursor += 1;
    };

    const has_mem = comptime (M == gpt.Model or M == bdet.Model or M == hpgm.Model);
    const mem_on = if (comptime has_mem) c.mem.enabled() else false;
    var mem_stream: ?WsMiniStream = null;
    defer if (mem_stream) |*ms| ms.deinit(gpa);
    var mem_saved: ?@import("ops.zig").Buf = null;
    defer if (mem_saved) |sb| dev.free(sb);
    if (comptime has_mem) {
        if (c.mem.enabled()) {
            mem_saved = try dev.alloc(f32, model.fm.m_init.len);
            try dev.zero(f32, mem_saved.?);
            if (classes) |*cl| if (cl.worldstream and T % 2 == 0) {
                var ms = try WsMiniStream.init(gpa, train, T, o.seed);
                if (ms.ctx_ids.len > 0) {
                    const s_seg = 2 * B;
                    const r0 = memResetAt(o, start);
                    const par: usize = if (r0 > 0 and r0 < s_seg and s_seg % r0 == 0) s_seg / r0 else 1;
                    try log.print("FastMem meta-training: {d} train ctx worlds, {d}x{d}-doc mini-streams (reset every {d} docs", .{ ms.ctx_ids.len, par, s_seg / par, r0 });
                    if (o.mem_reset_sched.len > 0) {
                        try log.writeAll(", sched");
                        for (o.mem_reset_sched, 0..) |rv, si| try log.print("{s}{d}", .{ if (si == 0) " " else "->", rv });
                    }
                    if (o.mem_wl1_warmup > 0 and c.mem.write_l1 > 0) {
                        try log.print(", wl1 warmup {d:.0}%->{d:.0}%", .{ 100.0 * o.mem_wl1_warmup, 100.0 * @min(1.0, o.mem_wl1_warmup + 0.40) });
                    }
                    try log.writeAll(", 25% in-context windows)\n");
                    mem_stream = ms;
                } else ms.deinit(gpa);
            };
            if (mem_stream == null and o.mem_reset_sched.len > 0) {
                const r0 = memResetAt(o, start);
                model.setMemIntraReset(r0);
                try log.print("FastMem intra-doc curriculum (single-doc): reset every {d} chunks (0 = full doc; sched", .{r0});
                for (o.mem_reset_sched, 0..) |rv, si| try log.print("{s}{d}", .{ if (si == 0) " " else "->", rv });
                try log.writeAll(")\n");
            }
        }
    }

    var rate_mu: f32 = if (resumed) |h| h.rate_mu else 0;
    var last_rate: f64 = std.math.nan(f64);
    const hp_base: @import("ops.zig").AdamW = .{ .lr = o.lr, .weight_decay = o.weight_decay, .clip = o.clip };
    const t_start = Io.Clock.awake.now(io);
    var t_log = t_start;
    var acc_loss: f64 = 0;
    var acc_n: usize = 0;
    var acc_gn: f64 = 0;
    var acc_aux: f64 = 0;
    var last_val: f64 = std.math.nan(f64);
    var best_val: f64 = if (resumed) |h| h.best_val else std.math.inf(f64);

    var profiler: gpu.GpuProfiler = .{ .gpa = gpa };
    defer profiler.deinit();
    const prof_first: usize = 5;

    var cur_mem_reset: usize = memResetAt(o, start);
    const val_nll = try gpa.alloc(f32, val.bytes.len);
    defer gpa.free(val_nll);
    var final_ev: ?EvalResult = null;

    for (start..o.steps) |step| {
        if (o.profile_steps > 0 and step == prof_first) dev.prof = &profiler;
        if (comptime has_mem) {
            if (mem_on) {
                if (mem_stream) |*ms| {
                    const want_reset = memResetAt(o, step);
                    if (want_reset != cur_mem_reset) {
                        cur_mem_reset = want_reset;
                        ms.docs_since_reset = 0;
                        @memset(&ms.ring, null);
                        try model.resetMem();
                        const s_seg = 2 * B;
                        const par: usize = if (want_reset > 0 and want_reset < s_seg and s_seg % want_reset == 0) s_seg / want_reset else 1;
                        try log.print("step {d}: FastMem curriculum -> reset every {d} docs ({d}x{d}-doc streams)\n", .{ step, want_reset, par, s_seg / par });
                        try log.flush();
                    }
                } else if (o.mem_reset_sched.len > 0) {
                    const want_reset = memResetAt(o, step);
                    if (want_reset != cur_mem_reset) {
                        cur_mem_reset = want_reset;
                        try log.print("step {d}: FastMem intra-doc curriculum -> reset every {d} chunks (0 = full doc)\n", .{ step, want_reset });
                        try log.flush();
                    }
                    model.setMemIntraReset(cur_mem_reset);
                }
            }
            if (mem_on) model.fm.c.write_l1 = memWl1At(c.mem.write_l1, o.mem_wl1_warmup, step, o.steps);
        }
        const sched = o.hpgm.at(step, o.steps);
        var hpgm_rate_active = false;
        if (comptime is_hpgm) {
            // oracle phase ends: release the boundaries (evaluation follows suit)
            const fstep: f32 = @floatFromInt(step);
            const fsteps: f32 = @floatFromInt(o.steps);
            const rel0 = o.hpgm.oracle_until * fsteps;
            const rel1 = (o.hpgm.oracle_until + o.hpgm.release_over) * fsteps;
            if (train.ends != null and o.hpgm.oracle_until > 0 and fstep >= rel1) {
                gpa.free(train.ends.?);
                train.ends = null;
                gpa.free(val.ends.?);
                val.ends = null;
                model.use_fixed = false;
                try log.print("step {d}: oracle phase over, posterior boundaries released\n", .{step});
            }
            var sch = sched;
            sch.rate_mu = rate_mu;
            sch.sf_horizon = o.hpgm.sf_horizon;
            if (train.ends != null) {
                sch.freeze_boundaries = true;
                sch.imitate = o.hpgm.oracle_until > 0;
                if (o.hpgm.oracle_until > 0 and fstep >= rel0) {
                    // gradual release: the boundary gradient flows (weighted) into q's own logits
                    sch.freeze_boundaries = false;
                    sch.oracle_mix = @min(1, (fstep - rel0 + 1) / @max(1, rel1 - rel0));
                    if (step == @as(usize, @intFromFloat(@ceil(rel0)))) try log.print("step {d}: gradual release starts\n", .{step});
                }
            }
            hpgm_rate_active = o.hpgm.target_rate > 0 and !sch.freeze_boundaries;
            model.setSchedule(sch);
        }
        if (grad_acc) |gbuf| try dev.zero(f32, gbuf);
        const inv_ga: f32 = 1.0 / @as(f32, @floatFromInt(ga));
        var rate_sum: f64 = 0;
        var mem_used_stream = false;
        var mem_n_streams: usize = 1;
        for (0..ga) |micro| {
            if (comptime has_mem) {
                if (mem_on) {
                    if (mem_stream) |*ms| {
                        const is_ctx_step = (step % 4 == 3);
                        if (!is_ctx_step) {
                            mem_used_stream = true;
                            const s_seg = 2 * B;
                            const doc_len = T / 2;
                            const seg = ms.nextSegment(train, T, s_seg, cur_mem_reset, inputs, targets);
                            mem_n_streams = seg.n_streams;
                            if (seg.reset) try model.resetMem();
                            model.setShape(s_seg, doc_len);
                            model.setMemMode(seg.n_streams, seg.l_seq, true);
                        } else {
                            // 25% in-context steps: save persistent M, run standard 4096-B windows with M=0 read-only.
                            try dev.copy(f32, mem_saved.?, model.fm.m_init);
                            try model.resetMem();
                            model.setShape(B, T);
                            model.setMemMode(B, T, false);
                            for (0..B) |b| {
                                if (cursor == train.docs) {
                                    rng.shuffle(usize, perm);
                                    cursor = 0;
                                }
                                ids[b] = perm[cursor];
                                cursor += 1;
                            }
                            makeBatch(train, ids[0..B], T, inputs, targets);
                        }
                    } else {
                        try model.resetMem();
                        model.setShape(B, T);
                        model.setMemMode(B, T, true);
                        for (0..B) |b| {
                            if (cursor == train.docs) {
                                rng.shuffle(usize, perm);
                                cursor = 0;
                            }
                            ids[b] = perm[cursor];
                            cursor += 1;
                        }
                        makeBatch(train, ids[0..B], T, inputs, targets);
                    }
                } else {
                    for (0..B) |b| {
                        if (cursor == train.docs) {
                            rng.shuffle(usize, perm);
                            cursor = 0;
                        }
                        ids[b] = perm[cursor];
                        cursor += 1;
                    }
                    makeBatch(train, ids[0..B], T, inputs, targets);
                }
            } else {
                for (0..B) |b| {
                    if (cursor == train.docs) {
                        rng.shuffle(usize, perm);
                        cursor = 0;
                    }
                    ids[b] = perm[cursor];
                    cursor += 1;
                }
                makeBatch(train, ids[0..B], T, inputs, targets);
            }
            try model.setBatch(inputs, targets);
            if (comptime is_hpgm) {
                try setOracle(&model, train, ids[0..B], T, oracle_buf);
                model.setNoiseSeed(trainNoiseSeed(o.seed, step * ga + micro));
            }
            try model.forward(true);
            if (auxOf(&model)) |ax| acc_aux += (ax.weightedLoss() / ax.c.lossWeight()) * inv_ga;
            if (comptime is_hpgm) {
                if (hpgm_rate_active) {
                    rate_sum += try model.expectedRate();
                }
            }
            try model.backward();
            if (comptime has_mem) {
                if (mem_on and mem_stream != null) {
                    if (mem_used_stream) {
                        if (mem_n_streams == 1) try model.commitMem(1);
                    } else {
                        try dev.copy(f32, model.fm.m_init, mem_saved.?);
                    }
                }
            }
            if (grad_acc) |gbuf| {
                const ntot = model.paramTotal();
                try dev.launch(model.k.axpy, @import("ops.zig").grid1(ntot, 256), .{ 256, 1, 1 }, 0, .{ gbuf.ptr, model.grads.ptr, inv_ga, @as(i64, @intCast(ntot)) });
            }
        }
        if (comptime is_hpgm) {
            if (hpgm_rate_active) {
                last_rate = rate_sum * inv_ga;
                if (o.hpgm.rate_weight > 0) {
                    if (o.hpgm.rate_lr > 0) {
                        rate_mu = std.math.clamp(rate_mu * 0.995 + o.hpgm.rate_lr * @as(f32, @floatCast(last_rate - o.hpgm.target_rate)), -1.0, 1.0);
                    }
                } else {
                    rate_mu += o.hpgm.rate_lr * @as(f32, @floatCast(last_rate - o.hpgm.target_rate));
                }
            }
        }
        if (grad_acc) |gbuf| try dev.copy(f32, model.grads, gbuf);
        var hp = hp_base;
        hp.lr = lrAt(o, step);
        hp.async_norm = true;
        _ = try model.optimizerStep(hp);
        if (params_init) |p0| {
            const n_tot = model.paramTotal();
            if (o.init_anchor_wd > 0.0) {
                try dev.launch(model.k.anchor_decay, @import("ops.zig").grid1(n_tot, 256), .{ 256, 1, 1 }, 0, .{
                    model.params.ptr, model.opt.params_f16.ptr, p0.ptr, @as(i64, @intCast(n_tot)), hp.lr * o.init_anchor_wd,
                });
            }
            if (o.init_anchor_clip > 0.0) {
                try dev.launch(model.k.anchor_clip, @import("ops.zig").grid1(n_tot, 256), .{ 256, 1, 1 }, 0, .{
                    model.params.ptr, model.opt.params_f16.ptr, p0.ptr, @as(i64, @intCast(n_tot)), o.init_anchor_clip,
                });
            }
        }
        if (dev.prof != null) {
            try profiler.collect(&dev);
            if (step + 1 == prof_first + o.profile_steps) {
                dev.prof = null;
                try profiler.report(log, o.profile_steps);
                try log.flush();
            }
        }

        const do_log = (step + 1) % o.log_every == 0 or step + 1 == o.steps;
        const do_eval = (step + 1) % o.eval_every == 0 or step + 1 == o.steps;
        if (o.save_every > 0 and (step + 1) % o.save_every == 0) {
            try model.getParams(params);
            var nbuf: [64]u8 = undefined;
            try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nbuf, "params_step{d}.bin", .{step + 1}), .data = std.mem.sliceAsBytes(params) });
        }
        var train_rates: [3]f64 = @splat(std.math.nan(f64));
        var last_bal: f64 = 0;
        var last_beta: f64 = 0;
        if (do_log or do_eval) {
            acc_gn += try model.takeGradNormSum();
            try model.getLosses(losses);
            var s: f64 = 0;
            for (losses) |x| s += x;
            acc_loss += s;
            acc_n += losses.len;
            if (comptime has_mem) {
                if (mem_on) {
                    if (model.c.mem.isRouted()) last_bal = try model.memBalanceLoss();
                    last_beta = try model.memMeanBeta();
                }
            }
            if (comptime is_hpgm) {
                const st = try model.stats();
                train_rates = .{ st.ce / std.math.ln2, st.klb / std.math.ln2, st.klz / std.math.ln2 };
            }
        }
        var last_near: f64 = std.math.nan(f64);
        var last_ev: EvalResult = .{ .bpb = std.math.nan(f64), .by_pos = undefined };
        if (do_eval) {
            if (comptime has_mem) {
                if (mem_on) {
                    try dev.copy(f32, mem_saved.?, model.fm.m_init);
                    try model.resetMem();
                    model.setShape(B, T);
                    // N42: for single-document benchmarks (e.g. L2 B-det + L1 FastMem on doclex32 where
                    // mem_stream == null), enable causal within-document writes during eval (reset per batch).
                    model.setMemMode(B, T, mem_stream == null);
                    model.setMemIntraReset(0);
                }
            }
            const ev = try evaluate(gpa, &model, val, T, near, cls_ptr, if (step + 1 == o.steps) val_nll else null);
            if (step + 1 == o.steps) final_ev = ev;
            if (comptime has_mem) {
                if (mem_on) {
                    try dev.copy(f32, model.fm.m_init, mem_saved.?);
                    if (mem_stream == null and o.mem_reset_sched.len > 0) model.setMemIntraReset(cur_mem_reset);
                }
            }
            last_ev = ev;
            last_val = ev.bpb;
            last_near = ev.near_bpb;
            if (ev.bpb < best_val) {
                best_val = ev.bpb;
                try model.getParams(params);
                try dir.writeFile(io, .{ .sub_path = "best_params.bin", .data = std.mem.sliceAsBytes(params) });
            }
        }
        if (do_log or do_eval) {
            const dt = seconds(io, t_log);
            t_log = Io.Clock.awake.now(io);
            const steps_in = if (do_log) o.log_every else 1;
            const train_bpb = acc_loss / (@as(f64, @floatFromInt(acc_n)) * std.math.ln2);
            const bytes_seen = (step + 1) * B * ga * T;
            const bps = @as(f64, @floatFromInt(steps_in * B * ga * T)) / dt;
            try csv.print("{d},{d},{e:.4},{d:.5},{d:.4},{d:.2},{d:.0},", .{ step + 1, bytes_seen, hp.lr, train_bpb, acc_gn / @as(f64, @floatFromInt(steps_in)), dt * 1e3 / @as(f64, @floatFromInt(steps_in)), bps });
            if (is_bdet) try csv.print("{d:.3},{d:.4},", .{ model.bytesPerChunk(), model.ratio_loss }) else if (is_hpgm) try csv.print("{d:.3},,", .{model.bytesPerChunk()}) else try csv.writeAll(",,");
            if (do_eval) try csv.print("{d:.5},", .{last_val}) else try csv.writeAll(",");
            if (is_hpgm) try csv.print("{d:.5},{d:.5},{d:.5},{d:.4},{d:.4},", .{ train_rates[0], train_rates[1], train_rates[2], sched.beta_z, sched.tau }) else try csv.writeAll(",,,,,");
            const aux_mean = acc_aux / @as(f64, @floatFromInt(steps_in));
            if (auxOf(&model) != null) try csv.print("{d:.5}\n", .{aux_mean}) else try csv.writeAll("\n");
            try csv.flush();
            try log.print("step {d:>6}  lr {e:.2}  train {d:.4}  |g| {d:.3}  {d:>7.0} B/s", .{ step + 1, hp.lr, train_bpb, acc_gn / @as(f64, @floatFromInt(steps_in)), bps });
            if (comptime has_mem) {
                if (mem_on) {
                    if (model.c.mem.isRouted()) try log.print("  bal {d:.3}", .{last_bal});
                    try log.print("  β̄ {d:.4}", .{last_beta});
                }
            }
            if (is_bdet) {
                if (model.c.hasLevel2())
                    try log.print("  B/c1 {d:.2} c1/c2 {d:.2} (B/c2 {d:.1})", .{ model.bytesPerChunk(), model.chunksPerChunk2(), model.bytesPerChunk2() })
                else
                    try log.print("  B/chunk {d:.2}", .{model.bytesPerChunk()});
                if (do_eval and model.c.pool_gate) {
                    if (try model.poolGateStats()) |pg| {
                        if (model.c.hasLevel2())
                            try log.print("  α1={d:.3} α2={d:.3}", .{ pg.mean_alpha1, pg.mean_alpha2 })
                        else
                            try log.print("  α1={d:.3}", .{pg.mean_alpha1});
                    }
                }
            }
            if (is_hpgm and o.hpgm.target_rate > 0) try log.print("  rate {d:.3} mu {d:.3}", .{ last_rate, model.eff_rate_mu });
            if (is_hpgm) try log.print("  B/seg {d:.2}  D/R_M/R_z {d:.3}/{d:.3}/{d:.3}  beta_z {d:.2} tau {d:.2}", .{ model.bytesPerChunk(), train_rates[0], train_rates[1], train_rates[2], sched.beta_z, sched.tau });
            if (do_eval) try log.print("  val {d:.4} (true {d:.4}, gap {d:.4})", .{ last_val, bench.splits.val.true_bpb, last_val - bench.splits.val.true_bpb });
            if (do_eval and near != null) try log.print("  near-start gap {d:.4}", .{last_near - true_near});
            if (do_eval) if (classes) |*cl| if (cl.worldstream) {
                const d_ctx = cl.wsDelta(&last_ev, .ctx, null);
                try log.print("  Δctx {d:.4} Δnever {d:.4} (first {d:.3} / {d:.3})  G4 share {d:.3}", .{
                    d_ctx,                                   cl.wsDelta(&last_ev, .never, null),
                    cl.wsDelta(&last_ev, .ctx, .body_first), cl.wsDelta(&last_ev, .never, .body_first),
                    cl.wsG4(&last_ev).share,
                });
                if (std.math.isFinite(last_ev.delta_mem) and std.math.isFinite(last_ev.delta_mem_zero)) {
                    const denom = last_ev.delta_mem_zero - d_ctx;
                    const eta0 = if (@abs(denom) > 1e-9) (last_ev.delta_mem_zero - last_ev.delta_mem) / denom else std.math.nan(f64);
                    const eta4 = if (@abs(denom) > 1e-9 and std.math.isFinite(last_ev.delta_mem_k4)) (last_ev.delta_mem_zero - last_ev.delta_mem_k4) / denom else std.math.nan(f64);
                    const eta16 = if (@abs(denom) > 1e-9 and std.math.isFinite(last_ev.delta_mem_k16)) (last_ev.delta_mem_zero - last_ev.delta_mem_k16) / denom else std.math.nan(f64);
                    const eta64 = if (@abs(denom) > 1e-9 and std.math.isFinite(last_ev.delta_mem_k64)) (last_ev.delta_mem_zero - last_ev.delta_mem_k64) / denom else std.math.nan(f64);
                    try log.print("  Δmem {d:.4}/{d:.4} η(1/4/16/64) {d:.3}/{d:.3}/{d:.3}/{d:.3}", .{ last_ev.delta_mem, last_ev.delta_mem_zero, eta0, eta4, eta16, eta64 });
                    if (std.math.isFinite(last_ev.beta_hdr) and std.math.isFinite(last_ev.beta_body)) {
                        try log.print("  β_h/b {d:.4}/{d:.4}", .{ last_ev.beta_hdr, last_ev.beta_body });
                    }
                }
            };
            if (auxOf(&model)) |ax| {
                try log.print("  aux {d:.4}", .{aux_mean});
                if (do_eval) {
                    try log.writeAll("  [val cos");
                    for (0..ax.nh) |h| try log.print(" k{d} {d:.3}", .{ ax.c.horizons[h], last_ev.aux.cos[h] });
                    try log.print(", const {d:.3}]", .{last_ev.aux.baseline});
                }
            }
            if (do_eval and is_hpgm) try log.print("  [val D/R_M/R_z {d:.3}/{d:.3}/{d:.3}, B/seg {d:.2}]", .{ last_ev.rate_d, last_ev.rate_m, last_ev.rate_z, last_ev.bytes_per_segment });
            try log.writeAll("\n");
            try log.flush();
            acc_loss = 0;
            acc_n = 0;
            acc_gn = 0;
            acc_aux = 0;
        }
        if (o.ckpt_every > 0 and (step + 1) % o.ckpt_every == 0 and step + 1 < o.steps) {
            try writeCkpt(gpa, io, dir, &dev, &model, .{
                .step = step + 1,
                .opt_step = model.step,
                .n_params = model.paramTotal(),
                .batch = B,
                .seq_len = T,
                .steps = o.steps,
                .seed = o.seed,
                .best_val = best_val,
                .train_secs = secs_before + seconds(io, t_start),
                .rate_mu = rate_mu,
            });
        }
    }
    const train_secs = secs_before + seconds(io, t_start);

    // ---- final evaluation and outputs ----
    const ev = if (final_ev) |fev| fev else blk_fev: {
        if (comptime has_mem) {
            if (mem_on) {
                try model.resetMem();
                model.setShape(B, T);
                model.setMemMode(B, T, mem_stream == null);
                model.setMemIntraReset(0);
            }
        }
        break :blk_fev try evaluate(gpa, &model, val, T, near, cls_ptr, val_nll);
    };
    if (classes) |cl| {
        try log.writeAll("val bits/byte by class (model / exact, share of bytes):");
        for (0..cl.n) |ci_| {
            if (cl.count[ci_] == 0) continue;
            try log.print("  {s} {d:.4} / {d:.4} ({d:.1} %)", .{
                cl.names[ci_], ev.cls_bpb[ci_], cl.exactBpb(ci_),
                100 * @as(f64, @floatFromInt(cl.count[ci_])) / @as(f64, @floatFromInt(val.bytes.len)),
            });
        }
        try log.writeAll("\n");
        if (cl.worldstream) try logWsDeltas(log, &cl, &ev);
    }
    try dir.writeFile(io, .{ .sub_path = "val_nll.f32", .data = std.mem.sliceAsBytes(val_nll) });
    try model.getParams(params);
    try dir.writeFile(io, .{ .sub_path = "params.bin", .data = std.mem.sliceAsBytes(params) });

    var sf = try dir.createFile(io, "summary.json", .{});
    defer sf.close(io);
    var sbuf: [8192]u8 = undefined;
    var sw = sf.writer(io, &sbuf);
    var j: Json = .{ .w = &sw.interface };
    try j.beginObject();
    try j.fieldStr("run", o.run_name);
    try j.fieldStr("data_dir", o.data_dir);
    try j.fieldStr("preset", bench.preset);
    try j.key("model");
    try j.beginObject();
    if (comptime M == hpgm.Model) {
        try j.fieldStr("arch", "hpgm");
        try j.fieldInt("d_model", c.d_model);
        try j.fieldInt("n_layers", c.enc_layers + c.main_layers + c.dec_layers);
        try j.fieldInt("enc_layers", c.enc_layers);
        try j.fieldInt("post_layers", c.post_layers);
        try j.fieldInt("main_layers", c.main_layers);
        try j.fieldInt("dec_layers", c.dec_layers);
        try j.fieldInt("n_heads", c.n_heads);
        try j.fieldInt("d_ff", c.d_ff);
        try j.fieldInt("seq_len", c.seq_len);
        try j.fieldInt("enc_window", c.enc_window);
        try j.fieldInt("post_window", c.post_window);
        try j.fieldInt("dec_window", c.dec_window);
        try j.fieldInt("d_z", c.d_z);
        try j.fieldInt("d_hazard", c.d_hazard);
        try j.fieldInt("n_max", c.n_max);
        try j.fieldInt("lookahead", c.lookahead);
        try j.fieldInt("z_lookahead", c.z_lookahead);
        try j.fieldFloat("init_boundary_prob", c.init_boundary_prob);
        try j.fieldBool("strict", c.strict);
        try j.fieldBool("pool_main", c.pool_main);
        try j.fieldBool("pool_z", c.pool_z);
        try j.fieldBool("z_cat", c.z_cat);
        try j.fieldBool("dec_bytes", c.dec_bytes);
        if (c.dec_segment) |w| try j.fieldInt("dec_segment", w);
        try j.fieldInt("posterior_params", model.lay.countPosterior());
        try j.key("context");
        try j.str("full");
        if (c.mem.enabled()) {
            try j.key("mem");
            try j.beginObject();
            try j.fieldInt("heads", c.mem.heads);
            try j.fieldInt("d_k", c.mem.d_k);
            try j.fieldInt("d_v", c.mem.d_v);
            try j.fieldInt("topk", c.mem.topk);
            try j.fieldBool("fp16_state", c.mem.effectiveStateBits() == 16);
            try j.fieldInt("state_bits", c.mem.effectiveStateBits());
            try j.fieldBool("decay", c.mem.decay);
            try j.fieldFloat("balance_weight", c.mem.balance_weight);
            try j.fieldFloat("bal_ema", c.mem.bal_ema);
            try j.fieldFloat("write_l1", c.mem.write_l1);
            try j.fieldBool("soft_norm", c.mem.soft_norm);
            try j.fieldInt("layer", c.mem.layer);
            try j.fieldFloat("beta_bias_init", c.mem.beta_bias_init);
            try j.fieldFloat("gamma_bias_init", c.mem.gamma_bias_init);
            try j.fieldInt("stored_bytes", c.mem.storedBytes());
            try j.endObject();
        }
        if (c.moe.enabled()) {
            try j.key("moe");
            try j.beginObject();
            try j.fieldInt("experts", c.moe.experts);
            try j.fieldInt("topk", c.moe.topk);
            try j.fieldInt("d_exp", c.moe.d_exp);
            try j.fieldFloat("balance_weight", c.moe.balance_weight);
            try j.fieldFloat("bal_ema", c.moe.bal_ema);
            try j.fieldFloat("topic_ema", c.moe.topic_ema);
            try j.fieldBool("topic_only", c.moe.topic_only);
            try j.endObject();
        }
    } else if (comptime !is_bdet_type(M)) {
        try j.fieldStr("arch", "flat");
        try j.fieldInt("d_model", c.d_model);
        try j.fieldInt("n_layers", c.n_layers);
        try j.fieldInt("n_heads", c.n_heads);
        try j.fieldInt("d_ff", c.d_ff);
        try j.fieldInt("seq_len", c.seq_len);
        if (c.context) |w| try j.fieldInt("context", w) else {
            try j.key("context");
            try j.str("full");
        }
        try j.key("layer_windows");
        try j.beginArray();
        for (0..c.n_layers) |l| {
            const w = c.layerWindow(@intCast(l));
            if (w == std.math.maxInt(u32)) try j.int(-1) else try j.int(w);
        }
        try j.endArray();
        try auxJson(&j, c.aux, true);
        if (c.mem.enabled()) {
            try j.key("mem");
            try j.beginObject();
            try j.fieldInt("heads", c.mem.heads);
            try j.fieldInt("d_k", c.mem.d_k);
            try j.fieldInt("d_v", c.mem.d_v);
            try j.fieldInt("topk", c.mem.topk);
            try j.fieldBool("fp16_state", c.mem.effectiveStateBits() == 16);
            try j.fieldInt("state_bits", c.mem.effectiveStateBits());
            try j.fieldBool("decay", c.mem.decay);
            try j.fieldFloat("balance_weight", c.mem.balance_weight);
            try j.fieldFloat("bal_ema", c.mem.bal_ema);
            try j.fieldFloat("write_l1", c.mem.write_l1);
            try j.fieldBool("soft_norm", c.mem.soft_norm);
            try j.fieldInt("layer", c.mem.layer);
            try j.fieldFloat("beta_bias_init", c.mem.beta_bias_init);
            try j.fieldFloat("gamma_bias_init", c.mem.gamma_bias_init);
            try j.fieldInt("stored_bytes", c.mem.storedBytes());
            try j.endObject();
        }
    } else {
        try j.fieldStr("arch", "bdet");
        try j.fieldInt("d_model", c.d_model);
        try j.fieldInt("n_layers", c.enc_layers + c.enc2_layers + c.main_layers + c.dec2_layers + c.dec_layers);
        try j.fieldInt("enc_layers", c.enc_layers);
        if (c.hasLevel2()) try j.fieldInt("enc2_layers", c.enc2_layers);
        try j.fieldInt("main_layers", c.main_layers);
        if (c.hasLevel2()) try j.fieldInt("dec2_layers", c.dec2_layers);
        try j.fieldInt("dec_layers", c.dec_layers);
        try j.fieldInt("n_heads", c.n_heads);
        try j.fieldInt("d_ff", c.d_ff);
        try j.fieldInt("seq_len", c.seq_len);
        try j.fieldInt("enc_window", c.enc_window);
        if (c.hasLevel2()) try j.fieldInt("mid_window", c.mid_window);
        if (c.hasLevel2() and c.dec2_window > 0) try j.fieldInt("dec2_window", c.dec2_window);
        try j.fieldInt("dec_window", c.dec_window);
        try j.fieldInt("n_max", c.n_max);
        if (c.hasLevel2()) try j.fieldInt("n_max2", c.n_max2);
        try j.fieldFloat("target_ratio", c.target_ratio);
        if (c.hasLevel2()) try j.fieldFloat("target_ratio2", c.target_ratio2);
        try j.fieldFloat("ratio_weight", c.ratio_weight);
        if (c.hasLevel2()) try j.fieldFloat("ratio_weight2", c.ratio_weight2);
        if (c.pool_main) try j.fieldBool("pool_main", true);
        if (c.l1_cls) try j.fieldBool("l1_cls", true);
        if (c.l2_route_k > 0) try j.fieldInt("l2_route_k", c.l2_route_k);
        if (c.l2_route_l1) try j.fieldBool("l2_route_l1", true);
        if (c.pool_gate) {
            try j.fieldBool("pool_gate", true);
            if (try model.poolGateStats()) |pg| {
                try j.fieldFloat("pool_alpha1_mean", pg.mean_alpha1);
                try j.fieldFloat("pool_alpha1_min", pg.min_alpha1);
                try j.fieldFloat("pool_alpha1_max", pg.max_alpha1);
                if (c.hasLevel2()) {
                    try j.fieldFloat("pool_alpha2_mean", pg.mean_alpha2);
                    try j.fieldFloat("pool_alpha2_min", pg.min_alpha2);
                    try j.fieldFloat("pool_alpha2_max", pg.max_alpha2);
                }
            }
        }
        try j.fieldFloat("bytes_per_chunk", model.bytesPerChunk());
        if (c.hasLevel2()) {
            try j.fieldFloat("chunks1_per_chunk2", model.chunksPerChunk2());
            try j.fieldFloat("bytes_per_chunk2", model.bytesPerChunk2());
        }
        try j.key("context");
        try j.str("full");
        try auxJson(&j, c.aux, false);
        if (c.mem.enabled()) {
            try j.key("mem");
            try j.beginObject();
            try j.fieldInt("heads", c.mem.heads);
            try j.fieldInt("d_k", c.mem.d_k);
            try j.fieldInt("d_v", c.mem.d_v);
            try j.fieldInt("topk", c.mem.topk);
            try j.fieldBool("fp16_state", c.mem.effectiveStateBits() == 16);
            try j.fieldInt("state_bits", c.mem.effectiveStateBits());
            try j.fieldBool("decay", c.mem.decay);
            try j.fieldFloat("balance_weight", c.mem.balance_weight);
            try j.fieldFloat("bal_ema", c.mem.bal_ema);
            try j.fieldFloat("write_l1", c.mem.write_l1);
            try j.fieldBool("soft_norm", c.mem.soft_norm);
            try j.fieldInt("layer", c.mem.layer);
            try j.fieldFloat("beta_bias_init", c.mem.beta_bias_init);
            try j.fieldFloat("gamma_bias_init", c.mem.gamma_bias_init);
            try j.fieldInt("stored_bytes", c.mem.storedBytes());
            try j.endObject();
        }
        if (c.moe.enabled()) {
            try j.key("moe");
            try j.beginObject();
            try j.fieldInt("experts", c.moe.experts);
            try j.fieldInt("topk", c.moe.topk);
            try j.fieldInt("d_exp", c.moe.d_exp);
            try j.fieldFloat("balance_weight", c.moe.balance_weight);
            try j.fieldFloat("bal_ema", c.moe.bal_ema);
            try j.fieldFloat("topic_ema", c.moe.topic_ema);
            try j.fieldBool("topic_only", c.moe.topic_only);
            try j.endObject();
        }
    }
    try j.fieldInt("params", n_params);
    if (comptime M == hpgm.Model) {
        // generation cost (prior only) and training cost (prior and posterior), at the mean
        // segment length of the final validation pass
        try j.fieldFloat("forward_flops_per_byte", hc.generativeFlopsPerByte(c, ev.bytes_per_segment));
        try j.fieldFloat("train_flops_per_byte", 3 * hc.trainingForwardFlopsPerByte(c, ev.bytes_per_segment));
    } else {
        const fwd_flops = if (comptime is_bdet_type(M))
            bc.forwardFlopsPerByte2(c, model.bytesPerChunk(), if (c.hasLevel2()) model.chunksPerChunk2() else c.target_ratio2)
        else
            forwardFlopsPerByte(c);
        try j.fieldFloat("forward_flops_per_byte", fwd_flops);
        // the auxiliary heads are training-only
        const bytes_per_row: f64 = if (comptime is_bdet_type(M)) (if (c.hasLevel2()) model.bytesPerChunk2() else model.bytesPerChunk()) else @floatFromInt(c.aux.stride);
        const aux_flops = if (c.aux.enabled()) auxTrainFlopsPerByte(c.aux, c.d_model, bytes_per_row) else 0;
        try j.fieldFloat("train_flops_per_byte", 3 * fwd_flops + aux_flops);
        if (c.aux.enabled()) try j.fieldFloat("aux_train_flops_per_byte", aux_flops);
    }
    try j.endObject();
    try j.key("training");
    try j.beginObject();
    try j.fieldInt("batch_docs", B * ga);
    if (ga > 1) try j.fieldInt("grad_accum", ga);
    try j.fieldInt("steps", o.steps);
    try j.fieldInt("bytes_seen", o.steps * B * ga * T);
    try j.fieldFloat("epochs", @as(f64, @floatFromInt(o.steps * B * ga)) / @as(f64, @floatFromInt(train.docs)));
    try j.fieldFloat("lr", o.lr);
    try j.fieldInt("warmup", o.warmup);
    try j.fieldFloat("weight_decay", o.weight_decay);
    try j.fieldFloat("clip", o.clip);
    try j.fieldInt("seed", o.seed);
    try j.fieldBool("tf32", dev.tf32); // as used: off below sm_80 even if requested
    try j.fieldBool("fp16_tc", dev.fp16_tc);
    if (o.mem_wl1_warmup > 0) try j.fieldFloat("mem_wl1_warmup", o.mem_wl1_warmup);
    try j.fieldStr("device", dev.deviceName());
    if (comptime M == hpgm.Model) {
        try j.fieldFloat("kl_warmup", o.hpgm.kl_warmup);
        try j.fieldFloat("free_bits", o.hpgm.free_bits);
        if (o.hpgm.free_bits_end > 0) try j.fieldFloat("free_bits_end", o.hpgm.free_bits_end);
        try j.fieldFloat("tau_start", o.hpgm.tau_start);
        try j.fieldFloat("tau_end", o.hpgm.tau_end);
        try j.fieldFloat("beta_m", o.hpgm.beta_m);
        try j.fieldFloat("beta_z", o.hpgm.beta_z);
        try j.fieldFloat("boundary_warmup", o.hpgm.boundary_warmup);
        try j.fieldFloat("boundary_freeze", o.hpgm.boundary_freeze);
        try j.fieldFloat("target_rate", o.hpgm.target_rate);
        try j.fieldFloat("rate_lr", o.hpgm.rate_lr);
        try j.fieldInt("oracle_level", o.hpgm.oracle_level);
        try j.fieldFloat("oracle_until", o.hpgm.oracle_until);
        if (o.hpgm.ends_from) |r| try j.fieldStr("ends_from", r);
        try j.fieldFloat("release_over", o.hpgm.release_over);
        try j.fieldInt("sf_horizon", o.hpgm.sf_horizon);
        if (o.hpgm.sf_no_fb_tax) try j.fieldBool("sf_no_fb_tax", true);
        if (o.hpgm.z_cat_bal > 0) try j.fieldFloat("z_cat_bal", o.hpgm.z_cat_bal);
    }
    try j.fieldFloat("seconds", train_secs);
    try j.fieldFloat("train_bytes_per_second", @as(f64, @floatFromInt(o.steps * B * ga * T)) / train_secs);
    try j.endObject();
    try j.key("result");
    try j.beginObject();
    try j.fieldFloat("val_bpb", ev.bpb);
    if (comptime M == hpgm.Model) {
        // val_bpb is the negative ELBO (one sample per document): an upper bound on the code
        // length of the model; `ahlm-bench iwae` gives tighter bounds
        try j.fieldStr("val_bpb_kind", "elbo");
        try j.fieldFloat("rate_d", ev.rate_d);
        try j.fieldFloat("rate_m", ev.rate_m);
        try j.fieldFloat("rate_z", ev.rate_z);
        try j.fieldFloat("bytes_per_segment", ev.bytes_per_segment);
    }
    if (auxOf(&model)) |ax| {
        try j.key("aux_val_cos");
        try j.floatArray(ev.aux.cos[0..ax.nh]);
        try j.fieldFloat("aux_val_cos_const", ev.aux.baseline);
    }
    try j.fieldFloat("best_val_bpb", @min(best_val, ev.bpb));
    try j.fieldFloat("true_val_bpb", bench.splits.val.true_bpb);
    try j.fieldFloat("gap_bpb", ev.bpb - bench.splits.val.true_bpb);
    if (near) |nr| {
        try j.fieldInt("near_bytes", near_bytes);
        try j.fieldInt("near_positions", nr.count);
        try j.fieldFloat("val_near_bpb", ev.near_bpb);
        try j.fieldFloat("true_val_near_bpb", true_near);
        try j.fieldFloat("near_gap_bpb", ev.near_bpb - true_near);
    }
    if (classes) |cl| {
        try j.key("val_bpb_by_class");
        try j.beginObject();
        for (0..cl.n) |ci_| {
            if (cl.count[ci_] == 0) continue;
            try j.key(cl.names[ci_]);
            try j.beginObject();
            try j.fieldFloat("share", @as(f64, @floatFromInt(cl.count[ci_])) / @as(f64, @floatFromInt(val.bytes.len)));
            try j.fieldFloat("model", ev.cls_bpb[ci_]);
            try j.fieldFloat("exact", cl.exactBpb(ci_));
            try j.endObject();
        }
        if (!cl.worldstream) try j.fieldInt("recur_window", recur_window);
        try j.endObject();
        if (cl.worldstream) {
            // persistent-learning plan, gate G4 (in-context part), restated: see ws.G4
            const d_ctx = cl.wsDelta(&ev, .ctx, null);
            const d_never = cl.wsDelta(&ev, .never, null);
            const g = cl.wsG4(&ev);
            try j.key("worldstream");
            try j.beginObject();
            try j.fieldFloat("delta_ctx", d_ctx);
            try j.fieldFloat("delta_never", d_never);
            try j.fieldFloat("delta_ratio", d_ctx / d_never);
            try j.fieldFloat("g4_gain_first", g.gain);
            try j.fieldFloat("g4_headroom_first", g.headroom);
            try j.fieldFloat("g4_share", g.share);
            try j.fieldBool("g4_in_context_met", g.met);
            try j.fieldBool("g4_ratio_form_met", d_ctx <= 0.5 * d_never);
            for ([_]ws.Class{ .body_shared, .body_first, .body_recur }) |wc| {
                var kb: [64]u8 = undefined;
                for ([_]ws.Role{ .ctx, .never }) |r| {
                    const v = cl.wsDelta(&ev, r, wc);
                    if (std.math.isFinite(v)) try j.fieldFloat(try std.fmt.bufPrint(&kb, "delta_{s}_{s}", .{ ws.role_names[@intFromEnum(r)], ws.class_names[@intFromEnum(wc)] }), v);
                }
            }
            if (std.math.isFinite(ev.delta_mem) and std.math.isFinite(ev.delta_mem_zero)) {
                const denom = ev.delta_mem_zero - d_ctx;
                const eta0 = if (@abs(denom) > 1e-9) (ev.delta_mem_zero - ev.delta_mem) / denom else std.math.nan(f64);
                try j.fieldFloat("delta_mem", ev.delta_mem);
                try j.fieldFloat("delta_mem_zero", ev.delta_mem_zero);
                try j.fieldFloat("delta_mem_body_first", ev.delta_mem_first);
                try j.fieldFloat("delta_mem_zero_body_first", ev.delta_mem_zero_first);
                try j.fieldFloat("eta_mem_d0", eta0);
                if (std.math.isFinite(ev.delta_mem_k4)) {
                    const eta4 = if (@abs(denom) > 1e-9) (ev.delta_mem_zero - ev.delta_mem_k4) / denom else std.math.nan(f64);
                    try j.fieldFloat("delta_mem_k4", ev.delta_mem_k4);
                    try j.fieldFloat("eta_mem_k4", eta4);
                }
                if (std.math.isFinite(ev.delta_mem_k16)) {
                    const eta16 = if (@abs(denom) > 1e-9) (ev.delta_mem_zero - ev.delta_mem_k16) / denom else std.math.nan(f64);
                    try j.fieldFloat("delta_mem_k16", ev.delta_mem_k16);
                    try j.fieldFloat("eta_mem_k16", eta16);
                }
                if (std.math.isFinite(ev.delta_mem_k64)) {
                    const eta64 = if (@abs(denom) > 1e-9) (ev.delta_mem_zero - ev.delta_mem_k64) / denom else std.math.nan(f64);
                    try j.fieldFloat("delta_mem_k64", ev.delta_mem_k64);
                    try j.fieldFloat("eta_mem_k64", eta64);
                }
                if (std.math.isFinite(ev.beta_hdr)) try j.fieldFloat("beta_hdr", ev.beta_hdr);
                if (std.math.isFinite(ev.beta_body)) try j.fieldFloat("beta_body", ev.beta_body);
            }
            try j.endObject();
        }
    }
    try j.key("val_bits_by_position");
    try j.floatArray(&ev.by_pos);
    try j.endObject();
    try j.endObject();
    try sw.interface.flush();
    // the run is complete: the checkpoint is no longer needed
    dir.deleteFile(io, "ckpt.bin") catch {};
    try log.print("final val BPB {d:.5} (true {d:.5}, gap {d:.5}); {d:.1} s, wrote {s}/summary.json\n", .{ ev.bpb, bench.splits.val.true_bpb, ev.bpb - bench.splits.val.true_bpb, train_secs, run_dir });
}

fn is_bdet_type(comptime M: type) bool {
    return M == bdet.Model;
}

/// Re-evaluate a trained flat run on val with a different attention window (a probe of how
/// far back the trained model looks): `context` replaces the run's total context (split over
/// the layers as in training), `layer_window` gives every layer the same window. Writes
/// runs/<name>/val_nll_<tag>.f32 and prints BPB and near-regime-start BPB.
pub fn evalRun(gpa: std.mem.Allocator, io: Io, run_name: []const u8, context: ?u32, layer_window: ?u32, bytes_path: ?[]const u8, doc_len_override: ?usize, batch: usize, fp16: bool, log: *Io.Writer) !void {
    const Summary = struct {
        data_dir: []const u8,
        model: struct { arch: []const u8, d_model: u32, n_layers: u32, n_heads: u32, d_ff: u32, seq_len: u32, context: std.json.Value, aux: ?auxmod.SummaryAux = null },
    };
    var buf: [512]u8 = undefined;
    const sum_text = try Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "runs/{s}/summary.json", .{run_name}), gpa, .limited(16 << 20));
    defer gpa.free(sum_text);
    const parsed = try std.json.parseFromSlice(Summary, gpa, sum_text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const m = parsed.value.model;
    if (!std.mem.eql(u8, m.arch, "flat")) {
        std.log.err("run {s} is not a flat run (arch {s})", .{ run_name, m.arch });
        return error.NotFlat;
    }
    const T: usize = doc_len_override orelse m.seq_len;
    var c: Config = .{ .d_model = m.d_model, .n_layers = m.n_layers, .n_heads = m.n_heads, .d_ff = m.d_ff, .seq_len = @intCast(T), .aux = try auxmod.SummaryAux.config(m.aux) };
    c.context = switch (m.context) {
        .integer => |w| @intCast(w),
        else => null,
    };
    if (context) |w| c.context = w;
    c.layer_window = layer_window;
    try c.validate();

    const data_dir = parsed.value.data_dir;
    const val: Data = if (bytes_path) |bp| blk: {
        const raw = try Io.Dir.cwd().readFileAlloc(io, bp, gpa, .unlimited);
        if (raw.len % T != 0) return error.BadDataFile;
        break :blk .{ .bytes = raw, .docs = raw.len / T };
    } else try loadSplit(gpa, io, data_dir, "val", T);
    defer gpa.free(val.bytes);
    var near: ?Near = if (bytes_path == null) try loadNear(gpa, io, data_dir, val.bytes.len) else null;
    defer if (near) |*nr| nr.deinit(gpa);
    const true_near: f64 = if (near) |nr| nr.true_bits / @as(f64, @floatFromInt(nr.count)) else std.math.nan(f64);
    const true_bpb: f64 = if (bytes_path == null) blk_tb: {
        const bench_text = try Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}/summary.json", .{data_dir}), gpa, .limited(16 << 20));
        defer gpa.free(bench_text);
        const bparsed = try std.json.parseFromSlice(BenchSummary, gpa, bench_text, .{ .ignore_unknown_fields = true });
        defer bparsed.deinit();
        break :blk_tb bparsed.value.splits.val.true_bpb;
    } else 0.0;

    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (fp16) try dev.setFp16Tc(true);
    var model = try gpt.Model.init(gpa, &dev, c, @min(batch, val.docs));
    defer model.deinit();
    const params_raw = try Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "runs/{s}/params.bin", .{run_name}), gpa, .unlimited);
    defer gpa.free(params_raw);
    if (params_raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
    const params = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(params);
    @memcpy(std.mem.sliceAsBytes(params), params_raw);
    try model.setParams(params);

    const nll = try gpa.alloc(f32, val.bytes.len);
    defer gpa.free(nll);
    const ev = try evaluate(gpa, &model, val, T, near, null, nll);

    if (bytes_path) |bp| {
        try log.print("eval {s} on {s} ({d} docs x {d} B): BPB {d:.4}\n", .{ run_name, bp, val.docs, T, ev.bpb });
        return;
    }
    var tag_buf: [64]u8 = undefined;
    const tag = if (layer_window) |w|
        try std.fmt.bufPrint(&tag_buf, "lw{d}", .{w})
    else if (c.context) |w|
        try std.fmt.bufPrint(&tag_buf, "c{d}", .{w})
    else
        "full";
    var dir = try Io.Dir.cwd().openDir(io, try std.fmt.bufPrint(&buf, "runs/{s}", .{run_name}), .{});
    defer dir.close(io);
    var name_buf: [96]u8 = undefined;
    const out_name = try std.fmt.bufPrint(&name_buf, "val_nll_{s}.f32", .{tag});
    try dir.writeFile(io, .{ .sub_path = out_name, .data = std.mem.sliceAsBytes(nll) });
    try log.print("{s} [{s}]: val BPB {d:.4} (gap {d:.4}), near-start BPB {d:.4} (gap {d:.4}); wrote runs/{s}/{s}\n", .{
        run_name, tag, ev.bpb, ev.bpb - true_bpb, ev.near_bpb, ev.near_bpb - true_near, run_name, out_name,
    });
}

const RunSummary = struct {
    run: []const u8,
    preset: []const u8,
    model: struct {
        n_layers: u32,
        d_model: u32,
        context: std.json.Value,
        params: u64,
        forward_flops_per_byte: f64,
    },
    training: struct {
        bytes_seen: u64,
        train_bytes_per_second: f64,
        seconds: f64,
    },
    result: struct {
        val_bpb: f64,
        best_val_bpb: f64,
        true_val_bpb: f64,
        gap_bpb: f64,
        near_gap_bpb: f64 = std.math.nan(f64),
    },
};

/// Print one table row per runs/*/summary.json, sorted by context (full context last).
pub fn listRuns(gpa: std.mem.Allocator, io: Io, w: *Io.Writer) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var dir = Io.Dir.cwd().openDir(io, "runs", .{ .iterate = true }) catch {
        try w.writeAll("no runs/ directory\n");
        return;
    };
    defer dir.close(io);
    var rows: std.ArrayList(RunSummary) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .directory) continue;
        const path = try std.fmt.allocPrint(arena, "runs/{s}/summary.json", .{e.name});
        const text = Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20)) catch continue;
        const parsed = std.json.parseFromSliceLeaky(RunSummary, arena, text, .{ .ignore_unknown_fields = true }) catch continue;
        try rows.append(arena, parsed);
    }
    const key = struct {
        fn ctx(r: RunSummary) u64 {
            return switch (r.model.context) {
                .integer => |i| @intCast(i),
                else => std.math.maxInt(u64),
            };
        }
        fn lt(_: void, a: RunSummary, b: RunSummary) bool {
            if (ctx(a) != ctx(b)) return ctx(a) < ctx(b);
            return std.mem.lessThan(u8, a.run, b.run);
        }
    };
    std.mem.sort(RunSummary, rows.items, {}, key.lt);
    try w.print("{s:<18} {s:<10} {s:>7} {s:>3} {s:>4} {s:>9} {s:>10} {s:>9} {s:>8} {s:>8} {s:>8} {s:>9} {s:>9}\n", .{
        "run", "preset", "context", "L", "d", "params", "MFLOP/B", "MB seen", "val BPB", "best", "gap", "near gap", "train B/s",
    });
    for (rows.items) |r| {
        var cbuf: [16]u8 = undefined;
        const cs = switch (r.model.context) {
            .integer => |i| try std.fmt.bufPrint(&cbuf, "{d}", .{i}),
            else => "full",
        };
        var nbuf: [16]u8 = undefined;
        const ng = if (std.math.isNan(r.result.near_gap_bpb)) "-" else try std.fmt.bufPrint(&nbuf, "{d:.4}", .{r.result.near_gap_bpb});
        try w.print("{s:<18} {s:<10} {s:>7} {d:>3} {d:>4} {d:>9} {d:>10.2} {d:>9.1} {d:>8.4} {d:>8.4} {d:>8.4} {s:>9} {d:>9.0}\n", .{
            r.run,                                 r.preset,                                              cs,
            r.model.n_layers,                      r.model.d_model,                                       r.model.params,
            r.model.forward_flops_per_byte * 1e-6, @as(f64, @floatFromInt(r.training.bytes_seen)) * 1e-6, r.result.val_bpb,
            r.result.best_val_bpb,                 r.result.gap_bpb,                                      ng,
            r.training.train_bytes_per_second,
        });
    }
    // true val BPB per preset (gaps are relative to the run's own source)
    var seen: std.ArrayList([]const u8) = .empty;
    for (rows.items) |r| {
        var dup = false;
        for (seen.items) |p| dup = dup or std.mem.eql(u8, p, r.preset);
        if (dup) continue;
        try seen.append(arena, r.preset);
        try w.print("true val BPB of '{s}': {d:.4}\n", .{ r.preset, r.result.true_val_bpb });
    }
}

test "learning-rate schedule" {
    const o: Options = .{ .data_dir = "", .run_name = "", .arch = .{ .flat = .{} }, .steps = 1000, .warmup = 100, .lr = 1e-3, .min_lr_frac = 0.1 };
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), lrAt(o, 0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-3), lrAt(o, 100), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-4), lrAt(o, 1000), 1e-9);
}

test "flops count grows with context" {
    const full: Config = .{ .seq_len = 4096 };
    var w: Config = full;
    w.context = 64;
    try std.testing.expect(forwardFlopsPerByte(full) > forwardFlopsPerByte(w));
}
