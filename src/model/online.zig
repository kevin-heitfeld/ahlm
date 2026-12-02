//! Online-learning driver for WorldStream evaluation streams (persistent-learning plan v0.1,
//! Section 5.1 baselines, experiments L2 and L3).
//!
//! A meta-trained flat run (`train` on a WorldStream package) reads one evaluation stream
//! once, in order:
//!
//! - **Prequential scoring.** Document i is scored in the window [document i-1, document i]
//!   *before* the learner updates on it (document 0: the window [0, 1], scored on the first
//!   half). The code lengths of later documents give plasticity Π, and in-stream adaptation.
//! - **Update** (method): `frozen` (no update; the η = 0 reference), `ogd` (B0: `--steps-per-doc`
//!   AdamW steps on the current window, loss on document i only, constant learning rate), or
//!   `replay` (B2: as ogd, plus `--replay-batch` windows of two documents drawn from a reservoir
//!   buffer of `--replay-docs` stream documents, loss on both halves).
//! - **Events** (`events_<schedule>.csv`): after stream document `after_doc` the probes are
//!   scored without updating. A checkpoint scores every probe of the worlds introduced so far and
//!   all control probes; a delay event the probes of its episodic world and the control probes.
//!   Delay events score only the controls' never probes. Probe results are cached while the
//!   weights do not change.
//!
//! Every Δ is model minus exact bits per byte over the body bytes of a test document (classes
//! body_shared, body_first, body_recur), byte-weighted over the probes of a set.
//!
//! Outputs in runs/<out>/: stream.csv (prequential bits per document and class), probes.csv
//! (per event and probe), summary.json (η(d), forgetting, plasticity, costs), log.txt.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const gpt = @import("gpt.zig");
const ops = @import("ops.zig");
const auxmod = @import("auxpred.zig");
const train = @import("train.zig");
const perf = @import("../core/perf.zig");
const Json = @import("../core/json.zig").Writer;
const Rng = @import("../core/rng.zig").Rng;
const ws = @import("../synth/worldstream.zig");
const Config = cfgmod.Config;

pub const Method = enum { frozen, ogd, replay };

pub const Options = struct {
    meta_run: []const u8,
    out_run: []const u8,
    schedule: []const u8,
    method: Method = .ogd,
    lr: f32 = 1e-4,
    weight_decay: f32 = 0,
    clip: f32 = 1.0,
    steps_per_doc: u32 = 1,
    /// Replay buffer capacity in stream documents (stored bytes = capacity * doc_len).
    replay_docs: usize = 64,
    replay_batch: usize = 1,
    seed: u64 = 1,
    tf32: bool = true,
};

/// Body classes in which Δ is measured (index into the per-probe arrays).
const body_classes = [_]ws.Class{ .body_shared, .body_first, .body_recur };
const nb = body_classes.len;

fn bodyIndex(c: u8) ?usize {
    for (body_classes, 0..) |bc, i| if (c & 15 == @intFromEnum(bc)) return i;
    return null;
}

const StreamDoc = struct { world: u64, kind: ws.WorldKind, k: u64, gap: u64 };
const ProbeInfo = struct { world: u64, kind: ws.WorldKind, variant: ws.ProbeVariant, intro_doc: ?u64 };
const EventInfo = struct { after_doc: u64, kind: ws.EventKind, world: ?u64, delay: u32 };

/// Bits of one document half by body class: model, exact, bytes.
const Tally = struct {
    model: [nb]f64 = @splat(0),
    exact: [nb]f64 = @splat(0),
    count: [nb]u64 = @splat(0),

    fn add(self: *Tally, o: Tally) void {
        for (0..nb) |i| {
            self.model[i] += o.model[i];
            self.exact[i] += o.exact[i];
            self.count[i] += o.count[i];
        }
    }

    fn delta(self: Tally) f64 {
        var d: f64 = 0;
        var n: u64 = 0;
        for (0..nb) |i| {
            d += self.model[i] - self.exact[i];
            n += self.count[i];
        }
        return if (n > 0) d / @as(f64, @floatFromInt(n)) else std.math.nan(f64);
    }

    fn deltaClass(self: Tally, i: usize) f64 {
        return if (self.count[i] > 0) (self.model[i] - self.exact[i]) / @as(f64, @floatFromInt(self.count[i])) else std.math.nan(f64);
    }
};

// ------------------------------------------------------------------ files

fn readFile(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) ![]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| {
        std.log.err("cannot read {s}: {s}", .{ path, @errorName(e) });
        return e;
    };
}

/// Rows of a CSV file with a header line; fields split at ','.
fn csvRows(gpa: std.mem.Allocator, text: []const u8) ![][][]const u8 {
    var rows: std.ArrayList([][]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    _ = lines.next(); // header
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (line.len == 0) continue;
        var fields: std.ArrayList([]const u8) = .empty;
        var it = std.mem.splitScalar(u8, line, ',');
        while (it.next()) |f| try fields.append(gpa, f);
        try rows.append(gpa, try fields.toOwnedSlice(gpa));
    }
    return rows.toOwnedSlice(gpa);
}

fn int(f: []const u8) !u64 {
    return std.fmt.parseInt(u64, f, 10);
}

fn kindOf(f: []const u8) !ws.WorldKind {
    return std.meta.stringToEnum(ws.WorldKind, f) orelse error.BadDataFile;
}

// ------------------------------------------------------------------ driver

const Driver = struct {
    gpa: std.mem.Allocator,
    model: *gpt.Model,
    B: usize,
    T: usize,
    N: usize,
    inputs: []i32,
    targets: []i32,
    losses: []f32,
    stream: []const u8,
    stream_nll: []const f32,
    stream_cls: []const u8,
    probe: []const u8,
    probe_nll: []const f32,
    probe_cls: []const u8,
    /// Model version: incremented by every update (probe cache key).
    version: u64 = 0,
    bytes_trained: u64 = 0,
    bytes_scored: u64 = 0,

    /// Fill batch slot b with a window of two documents; `train_first` / `train_second` select
    /// which halves have targets (the other positions are masked).
    fn setSlot(self: *Driver, b: usize, first: []const u8, second: []const u8, train_first: bool, train_second: bool) void {
        const T = self.T;
        const N = self.N;
        const in = self.inputs[b * T ..][0..T];
        const tg = self.targets[b * T ..][0..T];
        in[0] = @intCast(cfgmod.bos);
        for (0..T) |t| {
            const x: u8 = if (t < N) first[t] else second[t - N];
            tg[t] = if ((t < N and train_first) or (t >= N and train_second)) x else -1;
            if (t + 1 < T) in[t + 1] = x;
        }
    }

    fn maskSlot(self: *Driver, b: usize) void {
        @memset(self.targets[b * self.T ..][0..self.T], -1);
        @memset(self.inputs[b * self.T ..][0..self.T], 0);
        self.inputs[b * self.T] = @intCast(cfgmod.bos);
    }

    fn streamDoc(self: *const Driver, i: usize) []const u8 {
        return self.stream[i * self.N ..][0..self.N];
    }

    /// Tally the losses of batch slot b, half `h` (0 or 1), against exact bits and classes.
    fn tally(self: *const Driver, b: usize, h: usize, nll: []const f32, cls: []const u8) Tally {
        var r: Tally = .{};
        const l = self.losses[b * self.T + h * self.N ..][0..self.N];
        for (l, nll[0..self.N], cls[0..self.N]) |x, e, c| {
            const i = bodyIndex(c) orelse continue;
            r.model[i] += x / std.math.ln2;
            r.exact[i] += e;
            r.count[i] += 1;
        }
        return r;
    }

    /// Score probes (forward only) in batches of B; results into `out`.
    fn scoreProbes(self: *Driver, ids: []const usize, results: []Tally) !void {
        const W = 2 * self.N;
        var out = results;
        var i: usize = 0;
        while (i < ids.len) {
            const n = @min(self.B, ids.len - i);
            for (0..self.B) |b| {
                if (b < n) {
                    const p = ids[i + b];
                    self.setSlot(b, self.probe[p * W ..][0..self.N], self.probe[p * W + self.N ..][0..self.N], false, true);
                } else self.maskSlot(b);
            }
            try self.model.setBatch(self.inputs, self.targets);
            try self.model.forward(false);
            try self.model.getLosses(self.losses);
            for (0..n) |b| {
                const p = ids[i + b];
                out[b] = self.tally(b, 1, self.probe_nll[p * W + self.N ..], self.probe_cls[p * W + self.N ..]);
            }
            self.bytes_scored += n * self.N;
            i += n;
            out = out[n..];
        }
    }
};

pub fn run(gpa: std.mem.Allocator, io: Io, o: Options, log: *Io.Writer) !void {
    // ---- meta-trained run ----
    const Summary = struct {
        data_dir: []const u8,
        model: struct { arch: []const u8, d_model: u32, n_layers: u32, n_heads: u32, d_ff: u32, seq_len: u32, context: std.json.Value, aux: ?auxmod.SummaryAux = null },
    };
    const sum_text = try readFile(gpa, io, "runs/{s}/summary.json", .{o.meta_run});
    defer gpa.free(sum_text);
    const parsed = try std.json.parseFromSlice(Summary, gpa, sum_text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const m = parsed.value.model;
    if (!std.mem.eql(u8, m.arch, "flat")) return error.NotFlat;
    var c: Config = .{ .d_model = m.d_model, .n_layers = m.n_layers, .n_heads = m.n_heads, .d_ff = m.d_ff, .seq_len = m.seq_len, .aux = try auxmod.SummaryAux.config(m.aux) };
    c.context = switch (m.context) {
        .integer => |w| @intCast(w),
        else => null,
    };
    try c.validate();
    const T: usize = c.seq_len;
    if (T % 2 != 0) return error.BadDataFile;
    const N = T / 2;
    const data = parsed.value.data_dir;
    const sch = o.schedule;

    // ---- stream, probes, events ----
    const stream = try readFile(gpa, io, "{s}/stream_{s}.bytes", .{ data, sch });
    defer gpa.free(stream);
    const stream_nll_raw = try readFile(gpa, io, "{s}/stream_{s}.nll", .{ data, sch });
    defer gpa.free(stream_nll_raw);
    const stream_cls = try readFile(gpa, io, "{s}/stream_{s}.cls", .{ data, sch });
    defer gpa.free(stream_cls);
    const probe = try readFile(gpa, io, "{s}/probe_{s}.bytes", .{ data, sch });
    defer gpa.free(probe);
    const probe_nll_raw = try readFile(gpa, io, "{s}/probe_{s}.nll", .{ data, sch });
    defer gpa.free(probe_nll_raw);
    const probe_cls = try readFile(gpa, io, "{s}/probe_{s}.cls", .{ data, sch });
    defer gpa.free(probe_cls);
    if (stream.len % N != 0 or probe.len % T != 0 or stream_nll_raw.len != 4 * stream.len or stream_cls.len != stream.len or probe_nll_raw.len != 4 * probe.len or probe_cls.len != probe.len) return error.BadDataFile;
    const stream_nll = try gpa.alloc(f32, stream.len);
    defer gpa.free(stream_nll);
    @memcpy(std.mem.sliceAsBytes(stream_nll), stream_nll_raw);
    const probe_nll = try gpa.alloc(f32, probe.len);
    defer gpa.free(probe_nll);
    @memcpy(std.mem.sliceAsBytes(probe_nll), probe_nll_raw);

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const docs_rows = try csvRows(arena, try readFile(arena, io, "{s}/stream_{s}.docs.csv", .{ data, sch }));
    const probe_rows = try csvRows(arena, try readFile(arena, io, "{s}/probe_{s}.csv", .{ data, sch }));
    const event_rows = try csvRows(arena, try readFile(arena, io, "{s}/events_{s}.csv", .{ data, sch }));
    const S = stream.len / N;
    const P = probe.len / T;
    if (docs_rows.len != S or probe_rows.len != P) return error.BadDataFile;
    const docs = try arena.alloc(StreamDoc, S);
    for (docs_rows, docs) |r, *d| d.* = .{ .world = try int(r[1]), .kind = try kindOf(r[2]), .k = try int(r[3]), .gap = try int(r[5]) };
    const probes = try arena.alloc(ProbeInfo, P);
    for (probe_rows, probes) |r, *p| p.* = .{
        .world = try int(r[1]),
        .kind = try kindOf(r[2]),
        .variant = std.meta.stringToEnum(ws.ProbeVariant, r[3]) orelse return error.BadDataFile,
        .intro_doc = if (r[6].len > 0) try int(r[6]) else null,
    };
    const events = try arena.alloc(EventInfo, event_rows.len);
    for (event_rows, events) |r, *e| e.* = .{
        .after_doc = try int(r[1]),
        .kind = std.meta.stringToEnum(ws.EventKind, r[2]) orelse return error.BadDataFile,
        .world = if (r[3].len > 0) try int(r[3]) else null,
        .delay = if (r[4].len > 0) @intCast(try int(r[4])) else 0,
    };

    // ---- device and model ----
    const B: usize = if (o.method == .replay) 1 + o.replay_batch else 1;
    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (!o.tf32) try dev.setTf32(false);
    var model = try gpt.Model.init(gpa, &dev, c, B);
    defer model.deinit();
    const params_raw = try readFile(gpa, io, "runs/{s}/params.bin", .{o.meta_run});
    defer gpa.free(params_raw);
    if (params_raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
    const params = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(params);
    @memcpy(std.mem.sliceAsBytes(params), params_raw);
    try model.setParams(params);

    const inputs = try gpa.alloc(i32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, B * T);
    defer gpa.free(targets);
    const losses = try gpa.alloc(f32, B * T);
    defer gpa.free(losses);
    var drv: Driver = .{
        .gpa = gpa,
        .model = &model,
        .B = B,
        .T = T,
        .N = N,
        .inputs = inputs,
        .targets = targets,
        .losses = losses,
        .stream = stream,
        .stream_nll = stream_nll,
        .stream_cls = stream_cls,
        .probe = probe,
        .probe_nll = probe_nll,
        .probe_cls = probe_cls,
    };
    const hp: ops.AdamW = .{ .lr = o.lr, .weight_decay = o.weight_decay, .clip = o.clip };

    var buf: [512]u8 = undefined;
    const run_dir = try std.fmt.bufPrint(&buf, "runs/{s}", .{o.out_run});
    try Io.Dir.cwd().createDirPath(io, run_dir);
    var dir = try Io.Dir.cwd().openDir(io, run_dir, .{});
    defer dir.close(io);

    try log.print("online '{s}' on {s}/stream_{s}: {d} documents, {d} probes, {d} events; method {s}, lr {e:.2}, wd {d}, {d} step(s)/doc", .{
        o.meta_run, data, sch, S, P, events.len, @tagName(o.method), o.lr, o.weight_decay, o.steps_per_doc,
    });
    if (o.method == .replay) try log.print(", replay buffer {d} docs ({d} B), {d} replay window(s)/step", .{ o.replay_docs, o.replay_docs * N, o.replay_batch });
    try log.print("\ndevice {s}, model {d} params, {d:.1} MFLOP/byte forward\n", .{ dev.deviceName(), model.paramCount(), train.forwardFlopsPerByte(c) * 1e-6 });
    try log.flush();

    // ---- the stream ----
    const t_start = Io.Clock.awake.now(io);
    const preq = try arena.alloc(Tally, S);
    var cache = try arena.alloc(Tally, P);
    const cache_version = try arena.alloc(u64, P);
    @memset(cache_version, std.math.maxInt(u64));
    const Rec = struct { event: usize, probe: usize, t: Tally };
    var recs: std.ArrayList(Rec) = .empty;
    var reservoir: std.ArrayList(usize) = .empty;
    var rng = Rng.derive(o.seed, 0x4F4E_4C49_4E45, 0);
    var seen: usize = 0;
    var ev_i: usize = 0;
    var ids: std.ArrayList(usize) = .empty;
    var pending: std.ArrayList(usize) = .empty;
    const tmp = try arena.alloc(Tally, P);
    var eval_flops_bytes: u64 = 0;

    for (0..S) |i| {
        // prequential forward (with gradients, unless frozen) on [i-1, i]
        const first = if (i == 0) drv.streamDoc(0) else drv.streamDoc(i - 1);
        const second = if (i == 0) drv.streamDoc(@min(1, S - 1)) else drv.streamDoc(i);
        const half: usize = if (i == 0) 0 else 1;
        const steps: u32 = if (o.method == .frozen) 1 else o.steps_per_doc;
        for (0..steps) |s| {
            drv.setSlot(0, first, second, half == 0, half == 1);
            for (1..B) |b| {
                if (reservoir.items.len >= 2) {
                    const a = reservoir.items[rng.below(reservoir.items.len)];
                    const bb = reservoir.items[rng.below(reservoir.items.len)];
                    drv.setSlot(b, drv.streamDoc(a), drv.streamDoc(bb), true, true);
                } else drv.maskSlot(b);
            }
            try model.setBatch(inputs, targets);
            const learn = o.method != .frozen;
            try model.forward(learn);
            if (s == 0) {
                try model.getLosses(losses);
                preq[i] = drv.tally(0, half, stream_nll[i * N ..], stream_cls[i * N ..]);
            }
            if (learn) {
                try model.backward();
                _ = try model.optimizerStep(hp);
                drv.version += 1;
                for (0..B) |b| {
                    for (targets[b * T ..][0..T]) |x| drv.bytes_trained += @intFromBool(x >= 0);
                }
            }
        }
        // reservoir sampling over the stream documents (replay)
        if (o.method == .replay and o.replay_docs > 0) {
            seen += 1;
            if (reservoir.items.len < o.replay_docs) {
                try reservoir.append(arena, i);
            } else {
                const j = rng.below(seen);
                if (j < o.replay_docs) reservoir.items[j] = i;
            }
        }

        // events after document i
        while (ev_i < events.len and events[ev_i].after_doc == i) : (ev_i += 1) {
            const e = events[ev_i];
            ids.clearRetainingCapacity();
            for (probes, 0..) |p, j| {
                // delay events need only Δnever from the controls (η(d)); checkpoints also
                // score the controls' paired ctx probes
                const take = switch (p.kind) {
                    .control => e.kind == .checkpoint or p.variant == .never,
                    else => if (e.kind == .checkpoint) p.intro_doc.? <= i else p.world == e.world.?,
                };
                if (take) try ids.append(arena, j);
            }
            pending.clearRetainingCapacity();
            for (ids.items) |j| if (cache_version[j] != drv.version) try pending.append(arena, j);
            try drv.scoreProbes(pending.items, tmp[0..pending.items.len]);
            eval_flops_bytes += pending.items.len * T;
            for (pending.items, 0..) |j, x| {
                cache[j] = tmp[x];
                cache_version[j] = drv.version;
            }
            for (ids.items) |j| try recs.append(arena, .{ .event = ev_i, .probe = j, .t = cache[j] });
            if (e.kind == .checkpoint) {
                var agg: [4]Tally = @splat(.{});
                for (ids.items) |j| agg[@intFromEnum(probes[j].variant)].add(cache[j]);
                try log.print("doc {d:>5}/{d}  checkpoint  Δctx {d:.4}  Δafter {d:.4}  Δnever {d:.4}  Δctx_control {d:.4}  ({d:.0} s)\n", .{
                    i + 1, S, agg[0].delta(), agg[1].delta(), agg[2].delta(), agg[3].delta(), secondsSince(io, t_start),
                });
                try log.flush();
            }
        }
    }
    const secs = secondsSince(io, t_start);

    // ---- outputs ----
    var fbuf: [1 << 16]u8 = undefined;
    {
        var f = try dir.createFile(io, "stream.csv", .{});
        defer f.close(io);
        var fw = f.writer(io, &fbuf);
        const w = &fw.interface;
        try w.writeAll("doc,world,world_kind,k,gap");
        for (body_classes) |bc| try w.print(",{s}_bytes,{s}_model,{s}_exact", .{ @tagName(bc), @tagName(bc), @tagName(bc) });
        try w.writeAll("\n");
        for (docs, preq, 0..) |d, t, i| {
            try w.print("{d},{d},{s},{d},{d}", .{ i, d.world, @tagName(d.kind), d.k, d.gap });
            for (0..nb) |x| try w.print(",{d},{d:.4},{d:.4}", .{ t.count[x], t.model[x], t.exact[x] });
            try w.writeAll("\n");
        }
        try w.flush();
    }
    {
        var f = try dir.createFile(io, "probes.csv", .{});
        defer f.close(io);
        var fw = f.writer(io, &fbuf);
        const w = &fw.interface;
        try w.writeAll("event,after_doc,event_kind,delay,probe,world,world_kind,variant");
        for (body_classes) |bc| try w.print(",{s}_bytes,{s}_model,{s}_exact", .{ @tagName(bc), @tagName(bc), @tagName(bc) });
        try w.writeAll("\n");
        for (recs.items) |r| {
            const e = events[r.event];
            const p = probes[r.probe];
            try w.print("{d},{d},{s},{d},{d},{d},{s},{s}", .{ r.event, e.after_doc, @tagName(e.kind), e.delay, r.probe, p.world, @tagName(p.kind), @tagName(p.variant) });
            for (0..nb) |x| try w.print(",{d},{d:.4},{d:.4}", .{ r.t.count[x], r.t.model[x], r.t.exact[x] });
            try w.writeAll("\n");
        }
        try w.flush();
    }

    // η(d) from delay events: the episodic world's after and ctx probes, the controls' never probes
    var delays: std.ArrayList(u32) = .empty;
    for (events) |e| if (e.kind == .delay and std.mem.indexOfScalar(u32, delays.items, e.delay) == null) try delays.append(arena, e.delay);
    std.sort.pdq(u32, delays.items, {}, std.sort.asc(u32));
    const EtaRow = struct { delay: u32, after: Tally = .{}, ctx: Tally = .{}, never: Tally = .{}, events: u32 = 0 };
    const eta = try arena.alloc(EtaRow, delays.items.len);
    for (eta, delays.items) |*row, d| row.* = .{ .delay = d };
    for (recs.items) |r| {
        const e = events[r.event];
        if (e.kind != .delay) continue;
        const row = &eta[std.mem.indexOfScalar(u32, delays.items, e.delay).?];
        switch (probes[r.probe].variant) {
            .after => row.after.add(r.t),
            .ctx => row.ctx.add(r.t),
            .never => row.never.add(r.t),
            .ctx_control => {},
        }
    }
    for (events) |e| if (e.kind == .delay) {
        eta[std.mem.indexOfScalar(u32, delays.items, e.delay).?].events += 1;
    };

    // forgetting: Δafter of each recurring world at the first checkpoint after its last document
    // (τ_j) and at the final checkpoint
    var last_doc = std.AutoHashMap(u64, usize).init(arena);
    for (docs, 0..) |d, i| if (d.kind == .recurring) try last_doc.put(d.world, i);
    var final_ev: usize = 0;
    for (events, 0..) |e, x| if (e.kind == .checkpoint) {
        final_ev = x;
    };
    var f_sum: f64 = 0;
    var f_n: usize = 0;
    var tau_tally: Tally = .{};
    var end_tally: Tally = .{};
    {
        var it = last_doc.iterator();
        while (it.next()) |kv| {
            var tau_ev: ?usize = null;
            for (events, 0..) |e, x| if (e.kind == .checkpoint and e.after_doc >= kv.value_ptr.*) {
                tau_ev = x;
                break;
            };
            const te = tau_ev orelse continue;
            if (te == final_ev) continue;
            var a: Tally = .{};
            var z: Tally = .{};
            for (recs.items) |r| {
                if (probes[r.probe].world != kv.key_ptr.* or probes[r.probe].variant != .after) continue;
                if (r.event == te) a.add(r.t);
                if (r.event == final_ev) z.add(r.t);
            }
            f_sum += z.delta() - a.delta();
            f_n += 1;
            tau_tally.add(a);
            end_tally.add(z);
        }
    }

    // final checkpoint by variant and world kind
    var fin: [4][3]Tally = @splat(@splat(.{}));
    for (recs.items) |r| if (r.event == final_ev) fin[@intFromEnum(probes[r.probe].variant)][@intFromEnum(probes[r.probe].kind)].add(r.t);

    // plasticity: prequential Δ of later documents by their index k in the world, for worlds
    // introduced in the first and the last third of the stream
    const max_k = 16;
    var plast: [2][max_k]Tally = @splat(@splat(.{}));
    {
        var intro_at = std.AutoHashMap(u64, usize).init(arena);
        for (docs, 0..) |d, i| if (d.k == 0) try intro_at.put(d.world, i);
        for (docs, preq) |d, t| {
            if (d.k == 0 or d.k >= max_k or d.kind != .recurring) continue;
            const at = intro_at.get(d.world).?;
            if (at < S / 3) plast[0][d.k].add(t) else if (at >= 2 * S / 3) plast[1][d.k].add(t);
        }
    }
    var preq_all: [2]Tally = @splat(.{});
    for (docs, preq) |d, t| preq_all[@intFromBool(d.k > 0)].add(t);

    const fwd = train.forwardFlopsPerByte(c);
    {
        var f = try dir.createFile(io, "summary.json", .{});
        defer f.close(io);
        var fw = f.writer(io, &fbuf);
        var j: Json = .{ .w = &fw.interface };
        try j.beginObject();
        try j.fieldStr("run", o.out_run);
        try j.fieldStr("kind", "online");
        try j.fieldStr("meta_run", o.meta_run);
        try j.fieldStr("data_dir", data);
        try j.fieldStr("schedule", sch);
        try j.fieldStr("method", @tagName(o.method));
        try j.fieldFloat("lr", o.lr);
        try j.fieldFloat("weight_decay", o.weight_decay);
        try j.fieldFloat("clip", o.clip);
        try j.fieldInt("steps_per_doc", o.steps_per_doc);
        try j.fieldInt("replay_docs", if (o.method == .replay) o.replay_docs else 0);
        try j.fieldInt("replay_batch", if (o.method == .replay) o.replay_batch else 0);
        try j.fieldInt("seed", o.seed);
        try j.fieldInt("stream_docs", S);
        try j.fieldInt("probes", P);
        try j.fieldInt("events", events.len);
        try j.key("cost");
        try j.beginObject();
        try j.fieldFloat("forward_flops_per_byte", fwd);
        try j.fieldInt("bytes_trained", drv.bytes_trained);
        try j.fieldFloat("train_flops", 3 * fwd * @as(f64, @floatFromInt(drv.bytes_trained)));
        try j.fieldFloat("prequential_flops", fwd * @as(f64, @floatFromInt(S * T)));
        try j.fieldFloat("probe_eval_flops", fwd * @as(f64, @floatFromInt(eval_flops_bytes)));
        try j.fieldInt("stored_bytes", if (o.method == .replay) o.replay_docs * N else 0);
        try j.fieldFloat("seconds", secs);
        try j.endObject();

        try j.key("eta");
        try j.beginArray();
        for (eta) |row| {
            const dn = row.never.delta();
            try j.beginObject();
            try j.fieldInt("delay", row.delay);
            try j.fieldInt("events", row.events);
            try j.fieldFloat("delta_ctx", row.ctx.delta());
            try j.fieldFloat("delta_after", row.after.delta());
            try j.fieldFloat("delta_never", dn);
            try j.fieldFloat("eta", (dn - row.after.delta()) / (dn - row.ctx.delta()));
            try j.fieldFloat("delta_after_body_first", row.after.deltaClass(1));
            try j.fieldFloat("delta_never_body_first", row.never.deltaClass(1));
            try j.endObject();
        }
        try j.endArray();

        try j.key("forgetting");
        try j.beginObject();
        try j.fieldInt("worlds", f_n);
        try j.fieldFloat("mean_F", if (f_n > 0) f_sum / @as(f64, @floatFromInt(f_n)) else std.math.nan(f64));
        try j.fieldFloat("delta_after_at_tau", tau_tally.delta());
        try j.fieldFloat("delta_after_at_end", end_tally.delta());
        try j.endObject();

        try j.key("final_checkpoint");
        try j.beginObject();
        for (0..4) |v| for (0..3) |k| {
            if (fin[v][k].count[0] + fin[v][k].count[1] + fin[v][k].count[2] == 0) continue;
            var kb: [64]u8 = undefined;
            try j.fieldFloat(try std.fmt.bufPrint(&kb, "delta_{s}_{s}", .{ ws.probe_variant_names[v], ws.world_kind_names[k] }), fin[v][k].delta());
        };
        try j.endObject();

        try j.key("prequential");
        try j.beginObject();
        try j.fieldFloat("delta_intro_docs", preq_all[0].delta());
        try j.fieldFloat("delta_later_docs", preq_all[1].delta());
        try j.fieldFloat("delta_later_docs_body_first", preq_all[1].deltaClass(1));
        for (0..2) |g| {
            try j.key(if (g == 0) "delta_by_k_early_worlds" else "delta_by_k_late_worlds");
            var vals: [max_k]f64 = undefined;
            var nk: usize = 0;
            for (1..max_k) |k| {
                if (plast[g][k].count[0] + plast[g][k].count[1] + plast[g][k].count[2] == 0) break;
                vals[nk] = plast[g][k].delta();
                nk += 1;
            }
            try j.floatArray(vals[0..nk]);
        }
        try j.endObject();
        try j.endObject();
        try fw.interface.flush();
    }

    try log.print("done in {d:.1} s: {d} B trained, {d} probe windows scored\n", .{ secs, drv.bytes_trained, drv.bytes_scored / N });
    try log.writeAll("η(d):");
    for (eta) |row| {
        const dn = row.never.delta();
        try log.print("  d={d} {d:.3}", .{ row.delay, (dn - row.after.delta()) / (dn - row.ctx.delta()) });
    }
    try log.print("\nforgetting: mean F {d:.4} over {d} worlds (Δafter at τ {d:.4}, at end {d:.4})\n", .{
        if (f_n > 0) f_sum / @as(f64, @floatFromInt(f_n)) else std.math.nan(f64), f_n, tau_tally.delta(), end_tally.delta(),
    });
    try log.print("prequential Δ: introductions {d:.4}, later documents {d:.4}; wrote {s}/summary.json\n", .{ preq_all[0].delta(), preq_all[1].delta(), run_dir });
}

fn secondsSince(io: Io, t: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
}
