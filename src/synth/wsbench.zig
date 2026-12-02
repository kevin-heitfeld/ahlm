//! WorldStream package generation (`wsgen`, persistent-learning plan v0.1, L0): window splits
//! for the flat model (meta-training and the in-context reference), with exact code lengths,
//! byte classes and known answers.
//!
//! Output directory layout (binary data little-endian):
//!   source.json          base source definition (as `gen`)
//!   summary.json         known answers per split, role and class; train-compatible fields
//!                        (`doc_len` is the window length, 2 documents)
//!   <split>.bytes        windows of 2 * ws_doc_len bytes: [introduction, later document]
//!   <split>.labels       6-byte records per byte (sampler.Label; tag bytes: ids 0xFFFF, flag header)
//!   <split>.nll          f32 per byte: exact -log2 p*(b_t | b_<t) (tags 0; scored splits only)
//!   <split>.cls          u8 per byte: class (low 4 bits, worldstream.Class) | role << 4
//!   <split>.windows.csv  per window: worlds, tags, ctx, header length, exact bits
//!
//! Splits: train (world set A, independent windows, ctx with probability ctx_prob), val and test
//! (world sets B and C, paired: window 2j ctx, 2j+1 never, with the same test document).

const std = @import("std");
const Io = std.Io;
const parallel = @import("../core/parallel.zig");
const Json = @import("../core/json.zig").Writer;
const source = @import("source.zig");
const Source = source.Source;
const sampler = @import("sampler.zig");
const bench = @import("bench.zig");
const ws = @import("worldstream.zig");

pub const format_version = 1;

pub const SplitSpec = struct {
    name: []const u8,
    set: ws.WorldSet,
    windows: usize,
    paired: bool,
    score: bool,
};

pub const Options = struct {
    preset_name: []const u8,
    cfg: source.Config,
    ws: ws.Config,
    model_seed: u64,
    data_seed: u64,
    ctx_prob: f64,
    splits: []const SplitSpec,
    threads: usize,
    out_dir: []const u8,
    /// Evaluation streams to write (same worlds in every schedule), with their stream config.
    schedules: []const ws.Schedule = &.{},
    stream: ws.StreamConfig = .{},
};

const Worker = struct {
    src: *const Source,
    opts: *const Options,
    spec: SplitSpec,
    bytes: []u8,
    labels: []sampler.Label,
    nll: ?[]f32,
    cls: []u8,
    results: []ws.WindowResult,
    specs: []ws.WindowSpec,
    accs: []ws.Accum,
    failed: *std.atomic.Value(bool),

    fn run(self: *const Worker, i: usize, worker: usize) void {
        const W = 2 * self.opts.ws.doc_len;
        self.runImpl(i, worker, W) catch |e| {
            std.log.err("window {d}: {s}", .{ i, @errorName(e) });
            self.failed.store(true, .monotonic);
        };
    }

    fn runImpl(self: *const Worker, i: usize, worker: usize, W: usize) !void {
        const spec = try ws.windowSpec(self.spec.set, self.spec.paired, self.opts.data_seed, i, self.opts.ctx_prob);
        self.specs[i] = spec;
        self.results[i] = try ws.makeWindow(
            self.src,
            std.heap.smp_allocator,
            self.opts.ws,
            self.opts.data_seed,
            spec,
            self.bytes[i * W ..][0..W],
            self.labels[i * W ..][0..W],
            if (self.nll) |v| v[i * W ..][0..W] else null,
            self.cls[i * W ..][0..W],
            &self.accs[worker],
        );
    }
};

fn seconds(io: Io, since: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
}

const SplitOut = struct {
    spec: SplitSpec,
    acc: ws.Accum,
    seconds: f64,
};

pub fn generate(gpa: std.mem.Allocator, io: Io, opts: Options, log: *Io.Writer) !void {
    try opts.ws.validate(opts.cfg);
    var src = try Source.build(gpa, opts.cfg, opts.model_seed);
    defer src.deinit();
    const N = opts.ws.doc_len;
    const W = 2 * N;
    try log.print("worldstream on '{s}' (model seed {d}, data seed {d}): {d} motifs, {d} shared; documents {d} B, windows {d} B; {d} threads; output '{s}'\n", .{
        opts.preset_name, opts.model_seed, opts.data_seed, opts.cfg.n_motifs, opts.ws.n_shared, N, W, opts.threads, opts.out_dir,
    });
    try log.flush();

    const cwd = Io.Dir.cwd();
    try cwd.createDirPath(io, opts.out_dir);
    var dir = try cwd.openDir(io, opts.out_dir, .{});
    defer dir.close(io);
    try bench.writeSourceJson(io, dir, &src, opts.preset_name, opts.model_seed);

    var outs: std.ArrayList(SplitOut) = .empty;
    defer outs.deinit(gpa);

    for (opts.splits) |spec| {
        if (spec.windows == 0) continue;
        if (spec.paired and spec.windows % 2 != 0) return error.OddPairedSplit;
        if (spec.windows * 2 > ws.set_size) return error.TooManyWorlds;
        const t0 = Io.Clock.awake.now(io);
        const total = spec.windows * W;
        const bytes = try gpa.alloc(u8, total);
        defer gpa.free(bytes);
        const labels = try gpa.alloc(sampler.Label, total);
        defer gpa.free(labels);
        const nll: ?[]f32 = if (spec.score) try gpa.alloc(f32, total) else null;
        defer if (nll) |v| gpa.free(v);
        const cls = try gpa.alloc(u8, total);
        defer gpa.free(cls);
        const results = try gpa.alloc(ws.WindowResult, spec.windows);
        defer gpa.free(results);
        const specs = try gpa.alloc(ws.WindowSpec, spec.windows);
        defer gpa.free(specs);
        const n_threads = @max(1, opts.threads);
        const accs = try gpa.alloc(ws.Accum, n_threads);
        defer gpa.free(accs);
        @memset(accs, .{});
        var failed: std.atomic.Value(bool) = .init(false);
        const ctx: Worker = .{
            .src = &src,
            .opts = &opts,
            .spec = spec,
            .bytes = bytes,
            .labels = labels,
            .nll = nll,
            .cls = cls,
            .results = results,
            .specs = specs,
            .accs = accs,
            .failed = &failed,
        };
        try parallel.forEach(n_threads, spec.windows, &ctx, Worker.run);
        if (failed.load(.monotonic)) return error.WorldStreamFailed;
        var acc: ws.Accum = .{};
        for (accs) |*a| acc.merge(a);

        try writeFile(io, dir, spec.name, "bytes", bytes);
        // labels and classes of unscored splits (train) are not written: `train` reads only the
        // bytes, and the labels would be 6x the data
        if (spec.score) {
            try writeFile(io, dir, spec.name, "labels", std.mem.sliceAsBytes(labels));
            if (nll) |v| try writeFile(io, dir, spec.name, "nll", std.mem.sliceAsBytes(v));
            try writeFile(io, dir, spec.name, "cls", cls);
        }
        try writeWindowsCsv(io, dir, spec.name, specs, results);

        const secs = seconds(io, t0);
        try log.print("  {s:<6} {d:>6} windows ({d} ctx)  {d:>10} B  {d:>7.2} s", .{ spec.name, spec.windows, acc.ctx_windows, total, secs });
        if (spec.score) {
            try log.print("  true BPB {d:.5} (tags excluded {d:.5})", .{ trueBpb(&acc, false), trueBpb(&acc, true) });
            try log.print("\n         test-document body bits/byte: ctx {d:.5}, never {d:.5}; first-occurrence share {d:.1} %", .{
                bodyBpb(&acc, .ctx), bodyBpb(&acc, .never), 100 * firstShare(&acc),
            });
        }
        try log.writeAll("\n");
        try log.flush();
        try outs.append(gpa, .{ .spec = spec, .acc = acc, .seconds = secs });
    }
    var streams: std.ArrayList(StreamOut) = .empty;
    defer streams.deinit(gpa);
    for (opts.schedules) |sch| try streams.append(gpa, try generateStream(gpa, io, dir, &src, opts, sch, log));
    try writeSummary(io, dir, opts, outs.items, streams.items);
    try log.print("wrote {s}/summary.json\n", .{opts.out_dir});
}

fn sumRole(acc: *const ws.Accum, r: usize, classes: []const ws.Class) struct { n: u64, bits: f64 } {
    var n: u64 = 0;
    var b: f64 = 0;
    for (classes) |c| {
        n += acc.count[r][@intFromEnum(c)];
        b += acc.bits[r][@intFromEnum(c)];
    }
    return .{ .n = n, .bits = b };
}

const body_classes = [_]ws.Class{ .body_shared, .body_first, .body_recur };

fn bodyBpb(acc: *const ws.Accum, role: ws.Role) f64 {
    const s = sumRole(acc, @intFromEnum(role), &body_classes);
    return s.bits / @as(f64, @floatFromInt(@max(1, s.n)));
}

fn firstShare(acc: *const ws.Accum) f64 {
    var first: u64 = 0;
    var body: u64 = 0;
    for ([_]ws.Role{ .ctx, .never }) |r| {
        first += acc.count[@intFromEnum(r)][@intFromEnum(ws.Class.body_first)];
        body += sumRole(acc, @intFromEnum(r), &body_classes).n;
    }
    return @as(f64, @floatFromInt(first)) / @as(f64, @floatFromInt(@max(1, body)));
}

fn trueBpb(acc: *const ws.Accum, exclude_tags: bool) f64 {
    var n: u64 = 0;
    var b: f64 = 0;
    for (0..ws.n_roles) |r| for (0..ws.n_classes) |c| {
        if (exclude_tags and c == @intFromEnum(ws.Class.tag)) continue;
        n += acc.count[r][c];
        b += acc.bits[r][c];
    };
    return b / @as(f64, @floatFromInt(@max(1, n)));
}

fn writeFile(io: Io, dir: Io.Dir, split: []const u8, ext: []const u8, data: []const u8) !void {
    var name_buf: [256]u8 = undefined;
    var f = try dir.createFile(io, try std.fmt.bufPrint(&name_buf, "{s}.{s}", .{ split, ext }), .{});
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var w = f.writer(io, &buf);
    try w.interface.writeAll(data);
    try w.interface.flush();
}

fn writeWindowsCsv(io: Io, dir: Io.Dir, split: []const u8, specs: []const ws.WindowSpec, results: []const ws.WindowResult) !void {
    var name_buf: [256]u8 = undefined;
    var f = try dir.createFile(io, try std.fmt.bufPrint(&name_buf, "{s}.windows.csv", .{split}), .{});
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var w = f.writer(io, &buf);
    const o = &w.interface;
    try o.writeAll("window,test_world,prefix_world,ctx,test_tag,prefix_tag,prefix_header_bytes,pool_bits,prefix_bits,test_bits,joint_bits\n");
    for (specs, results, 0..) |s, r, i| {
        try o.print("{d},{d},{d},{d},{d:0>6},{d:0>6},{d},{d:.6},", .{ i, s.test_world.id, s.prefix_world.id, @intFromBool(r.ctx), r.test_tag, r.prefix_tag, r.prefix_header_len, r.pool_bits });
        if (std.math.isFinite(r.prefix_bits)) try o.print("{d:.6},{d:.6}", .{ r.prefix_bits, r.test_bits }) else try o.writeAll(",");
        try o.print(",{d:.6}\n", .{r.joint_bits});
    }
    try o.flush();
}

fn writeSummary(io: Io, dir: Io.Dir, opts: Options, outs: []const SplitOut, streams: []const StreamOut) !void {
    var f = try dir.createFile(io, "summary.json", .{});
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = f.writer(io, &buf);
    var j: Json = .{ .w = &fw.interface };
    const N = opts.ws.doc_len;

    try j.beginObject();
    try j.fieldStr("benchmark", "ahlm-worldstream");
    try j.fieldInt("format_version", format_version);
    try j.fieldStr("preset", opts.preset_name);
    try j.fieldInt("model_seed", opts.model_seed);
    try j.fieldInt("data_seed", opts.data_seed);
    // `doc_len` is what `train` reads as the sequence length: one window
    try j.fieldInt("doc_len", 2 * N);
    try j.fieldInt("ws_doc_len", N);
    try j.fieldInt("window_docs", 2);
    try j.fieldInt("n_motifs", opts.cfg.n_motifs);
    try j.fieldInt("n_shared", opts.ws.n_shared);
    try j.fieldFloat("shared_fraction", @as(f64, @floatFromInt(opts.ws.n_shared)) / @as(f64, @floatFromInt(opts.cfg.n_motifs)));
    try j.fieldFloat("ctx_prob_train", opts.ctx_prob);
    try j.fieldInt("tag_len", ws.tag_len);
    try j.fieldInt("label_record_bytes", @sizeOf(sampler.Label));
    try j.key("classes");
    try j.beginArray();
    for (ws.class_names) |n| try j.str(n);
    try j.endArray();
    try j.key("roles");
    try j.beginArray();
    for (ws.role_names) |n| try j.str(n);
    try j.endArray();

    try j.key("splits");
    try j.beginObject();
    for (outs) |o| {
        const a = &o.acc;
        try j.key(o.spec.name);
        try j.beginObject();
        try j.fieldInt("docs", a.windows); // windows (train reads `docs`)
        try j.fieldInt("windows", a.windows);
        try j.fieldInt("ctx_windows", a.ctx_windows);
        try j.fieldBool("paired", o.spec.paired);
        try j.fieldInt("bytes", a.bytes);
        try j.fieldBool("scored", o.spec.score);
        try j.fieldFloat("seconds", o.seconds);
        try j.fieldFloat("header_bytes_per_intro", @as(f64, @floatFromInt(a.header_bytes)) / @as(f64, @floatFromInt(a.intro_docs)));
        try j.fieldFloat("pool_bits_per_intro", a.pool_bits / @as(f64, @floatFromInt(a.intro_docs)));
        try j.fieldFloat("joint_bpb_excl_tags", a.joint_bits / @as(f64, @floatFromInt(a.bytes - tagBytes(a))));
        if (o.spec.score) {
            try j.fieldFloat("true_bpb", trueBpb(a, false));
            try j.fieldFloat("true_bpb_excl_tags", trueBpb(a, true));
            try j.fieldFloat("true_bpb_test_body_ctx", bodyBpb(a, .ctx));
            try j.fieldFloat("true_bpb_test_body_never", bodyBpb(a, .never));
        }
        try j.key("by_role");
        try writeByRole(&j, a, o.spec.score);
        try j.endObject();
    }
    try j.endObject();
    if (streams.len > 0) {
        const sc = opts.stream;
        try j.key("stream_config");
        try j.beginObject();
        try j.fieldInt("recurring_worlds", sc.worlds);
        try j.fieldInt("docs_per_world", sc.docs_per_world);
        try j.fieldInt("episodic_worlds", sc.episodic);
        try j.key("delays");
        try j.intArray(sc.delays);
        try j.fieldInt("control_worlds", sc.controls);
        try j.fieldInt("tests_per_world", sc.tests_per_world);
        try j.fieldInt("checkpoints", sc.checkpoints);
        try j.fieldInt("spacing", sc.spacing);
        try j.endObject();
        try j.key("streams");
        try j.beginObject();
        for (streams) |st| {
            try j.key(@tagName(st.schedule));
            try j.beginObject();
            try j.fieldInt("docs", st.docs);
            try j.fieldInt("bytes", st.stream.bytes);
            try j.fieldInt("probes", st.probes);
            try j.fieldInt("events", st.events);
            try j.fieldInt("checkpoint_events", st.checkpoints);
            try j.fieldFloat("mean_recurrence_gap_docs", st.gap_sum / @as(f64, @floatFromInt(@max(1, st.gap_n))));
            try j.fieldFloat("seconds", st.seconds);
            try j.fieldFloat("true_bpb_excl_tags", trueBpb(&st.stream, true));
            try j.key("stream_by_role");
            try writeByRole(&j, &st.stream, true);
            try j.key("probes_by_role");
            try writeByRole(&j, &st.probe, true);
            try j.endObject();
        }
        try j.endObject();
    }
    try j.endObject();
    try fw.interface.flush();
}

fn writeByRole(j: *Json, a: *const ws.Accum, scored: bool) !void {
    try j.beginObject();
    for (0..ws.n_roles) |r| {
        var any: u64 = 0;
        for (a.count[r]) |c| any += c;
        if (any == 0) continue;
        try j.key(ws.role_names[r]);
        try j.beginObject();
        for (0..ws.n_classes) |c| {
            const n = a.count[r][c];
            if (n == 0) continue;
            try j.key(ws.class_names[c]);
            try j.beginObject();
            try j.fieldInt("bytes", n);
            try j.fieldFloat("share", @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(a.bytes)));
            if (scored) try j.fieldFloat("true_bits_per_byte", a.bits[r][c] / @as(f64, @floatFromInt(n)));
            try j.endObject();
        }
        try j.endObject();
    }
    try j.endObject();
}

// ------------------------------------------------------------------ evaluation streams
//
//   stream_<schedule>.bytes / .labels / .nll / .cls   the stream, ws_doc_len bytes per document
//   stream_<schedule>.docs.csv                        per document: world, kind, index, gap, bits
//   probe_<schedule>.bytes / .labels / .nll / .cls    probe windows [prefix, test] (2 documents)
//   probe_<schedule>.csv                              per probe: world, variant, test document
//   events_<schedule>.csv                             evaluation events (checkpoints, delays)

const StreamOut = struct {
    schedule: ws.Schedule,
    docs: usize,
    probes: usize,
    events: usize,
    checkpoints: usize,
    gap_sum: f64,
    gap_n: u64,
    stream: ws.Accum,
    probe: ws.Accum,
    seconds: f64,
};

const StreamWorker = struct {
    src: *const Source,
    opts: *const Options,
    s: *const ws.Stream,
    phase: enum { sample, score, probe },
    bytes: []u8,
    labels: []sampler.Label,
    nll: []f32,
    cls: []u8,
    bits: []f64,
    probe_bytes: []u8,
    probe_labels: []sampler.Label,
    probe_nll: []f32,
    probe_cls: []u8,
    probe_res: []ws.WindowResult,
    accs: []ws.Accum,
    failed: *std.atomic.Value(bool),

    fn run(self: *const StreamWorker, i: usize, worker: usize) void {
        self.runImpl(i, worker) catch |e| {
            std.log.err("stream {s} {d}: {s}", .{ @tagName(self.phase), i, @errorName(e) });
            self.failed.store(true, .monotonic);
        };
    }

    fn runImpl(self: *const StreamWorker, i: usize, worker: usize) !void {
        const N = self.opts.ws.doc_len;
        const gpa = std.heap.smp_allocator;
        switch (self.phase) {
            .sample => _ = try ws.sampleStreamDoc(self.src, gpa, self.opts.ws, self.opts.data_seed, self.s.docs[i], self.bytes[i * N ..][0..N], self.labels[i * N ..][0..N], self.cls[i * N ..][0..N]),
            .score => {
                const sc = try ws.scoreStreamDoc(self.src, gpa, self.opts.ws, self.bytes, self.s.docs, i, self.nll[i * N ..][0..N]);
                self.bits[i] = sc.bits();
                self.accs[worker].addBytes(self.cls[i * N ..][0..N], self.nll[i * N ..][0..N]);
            },
            .probe => {
                const W = 2 * N;
                self.probe_res[i] = try ws.makeProbe(self.src, gpa, self.opts.ws, self.opts.data_seed, self.s.probes[i], self.bytes, self.probe_bytes[i * W ..][0..W], self.probe_labels[i * W ..][0..W], self.probe_nll[i * W ..][0..W], self.probe_cls[i * W ..][0..W]);
                self.accs[worker].addBytes(self.probe_cls[i * W ..][0..W], self.probe_nll[i * W ..][0..W]);
            },
        }
    }
};

fn generateStream(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, src: *const Source, opts: Options, schedule: ws.Schedule, log: *Io.Writer) !StreamOut {
    const t0 = Io.Clock.awake.now(io);
    var scfg = opts.stream;
    scfg.schedule = schedule;
    var s = try ws.buildStream(gpa, scfg, opts.data_seed);
    defer s.deinit(gpa);
    const N = opts.ws.doc_len;
    const S = s.docs.len;
    const P = s.probes.len;
    const bytes = try gpa.alloc(u8, S * N);
    defer gpa.free(bytes);
    const labels = try gpa.alloc(sampler.Label, S * N);
    defer gpa.free(labels);
    const nll = try gpa.alloc(f32, S * N);
    defer gpa.free(nll);
    const cls = try gpa.alloc(u8, S * N);
    defer gpa.free(cls);
    const bits = try gpa.alloc(f64, S);
    defer gpa.free(bits);
    const pbytes = try gpa.alloc(u8, P * 2 * N);
    defer gpa.free(pbytes);
    const plabels = try gpa.alloc(sampler.Label, P * 2 * N);
    defer gpa.free(plabels);
    const pnll = try gpa.alloc(f32, P * 2 * N);
    defer gpa.free(pnll);
    const pcls = try gpa.alloc(u8, P * 2 * N);
    defer gpa.free(pcls);
    const pres = try gpa.alloc(ws.WindowResult, P);
    defer gpa.free(pres);
    const n_threads = @max(1, opts.threads);
    const accs = try gpa.alloc(ws.Accum, n_threads);
    defer gpa.free(accs);
    var failed: std.atomic.Value(bool) = .init(false);
    var w: StreamWorker = .{
        .src = src,
        .opts = &opts,
        .s = &s,
        .phase = .sample,
        .bytes = bytes,
        .labels = labels,
        .nll = nll,
        .cls = cls,
        .bits = bits,
        .probe_bytes = pbytes,
        .probe_labels = plabels,
        .probe_nll = pnll,
        .probe_cls = pcls,
        .probe_res = pres,
        .accs = accs,
        .failed = &failed,
    };
    // phase 1 samples every document; phase 2 scores them (a later document needs its world's
    // introduction, which p* reads from the stream bytes); phase 3 builds the probes
    var out: StreamOut = .{ .schedule = schedule, .docs = S, .probes = P, .events = s.events.len, .checkpoints = 0, .gap_sum = 0, .gap_n = 0, .stream = .{}, .probe = .{}, .seconds = 0 };
    for ([_]@TypeOf(w.phase){ .sample, .score, .probe }) |ph| {
        w.phase = ph;
        @memset(accs, .{});
        try parallel.forEach(n_threads, if (ph == .probe) P else S, &w, StreamWorker.run);
        if (failed.load(.monotonic)) return error.WorldStreamFailed;
        if (ph == .score) for (accs) |*a| out.stream.merge(a);
        if (ph == .probe) for (accs) |*a| out.probe.merge(a);
    }
    for (s.docs) |d| if (d.k > 0) {
        out.gap_sum += @floatFromInt(d.gap);
        out.gap_n += 1;
    };
    for (s.events) |e| out.checkpoints += @intFromBool(e.kind == .checkpoint);

    var name_buf: [64]u8 = undefined;
    const sname = try std.fmt.bufPrint(&name_buf, "stream_{s}", .{@tagName(schedule)});
    try writeFile(io, dir, sname, "bytes", bytes);
    try writeFile(io, dir, sname, "labels", std.mem.sliceAsBytes(labels));
    try writeFile(io, dir, sname, "nll", std.mem.sliceAsBytes(nll));
    try writeFile(io, dir, sname, "cls", cls);
    var pname_buf: [64]u8 = undefined;
    const pname = try std.fmt.bufPrint(&pname_buf, "probe_{s}", .{@tagName(schedule)});
    try writeFile(io, dir, pname, "bytes", pbytes);
    try writeFile(io, dir, pname, "labels", std.mem.sliceAsBytes(plabels));
    try writeFile(io, dir, pname, "nll", std.mem.sliceAsBytes(pnll));
    try writeFile(io, dir, pname, "cls", pcls);
    try writeStreamCsvs(io, dir, schedule, &s, bits, pres, opts.data_seed);
    out.seconds = seconds(io, t0);

    try log.print("  stream {s:<11} {d:>5} docs, {d:>5} probes, {d:>4} events ({d} checkpoints)  mean gap {d:.1} docs  true BPB {d:.5}  {d:.2} s\n", .{
        @tagName(schedule), S, P, s.events.len, out.checkpoints, out.gap_sum / @as(f64, @floatFromInt(@max(1, out.gap_n))), trueBpb(&out.stream, true), out.seconds,
    });
    try log.flush();
    return out;
}

fn writeStreamCsvs(io: Io, dir: Io.Dir, schedule: ws.Schedule, s: *const ws.Stream, bits: []const f64, pres: []const ws.WindowResult, data_seed: u64) !void {
    var name_buf: [64]u8 = undefined;
    var buf: [1 << 16]u8 = undefined;
    {
        var f = try dir.createFile(io, try std.fmt.bufPrint(&name_buf, "stream_{s}.docs.csv", .{@tagName(schedule)}), .{});
        defer f.close(io);
        var fw = f.writer(io, &buf);
        const o = &fw.interface;
        try o.writeAll("doc,world,world_kind,k,intro_doc,gap,tag,bits\n");
        for (s.docs, bits, 0..) |d, b, i| try o.print("{d},{d},{s},{d},{d},{d},{d:0>6},{d:.6}\n", .{ i, d.world.id, ws.world_kind_names[@intFromEnum(d.world_kind)], d.k, d.intro_doc, d.gap, d.world.tag(data_seed), b });
        try o.flush();
    }
    {
        var f = try dir.createFile(io, try std.fmt.bufPrint(&name_buf, "probe_{s}.csv", .{@tagName(schedule)}), .{});
        defer f.close(io);
        var fw = f.writer(io, &buf);
        const o = &fw.interface;
        try o.writeAll("probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n");
        for (s.probes, pres, 0..) |p, r, i| {
            try o.print("{d},{d},{s},{s},{d},{d},", .{ i, p.world.id, ws.world_kind_names[@intFromEnum(p.world_kind)], ws.probe_variant_names[@intFromEnum(p.variant)], p.test_k - ws.test_doc_base, p.prefix_world.id });
            if (p.intro_doc) |x| try o.print("{d}", .{x});
            try o.print(",{d:0>6},{d:0>6},{d:.6},{d:.6}\n", .{ r.test_tag, r.prefix_tag, r.prefix_bits, r.test_bits });
        }
        try o.flush();
    }
    {
        var f = try dir.createFile(io, try std.fmt.bufPrint(&name_buf, "events_{s}.csv", .{@tagName(schedule)}), .{});
        defer f.close(io);
        var fw = f.writer(io, &buf);
        const o = &fw.interface;
        try o.writeAll("event,after_doc,kind,world,delay\n");
        for (s.events, 0..) |e, i| {
            try o.print("{d},{d},{s},", .{ i, e.after_doc, @tagName(e.kind) });
            if (e.world) |x| try o.print("{d},{d}\n", .{ x.id, e.delay }) else try o.writeAll(",\n");
        }
        try o.flush();
    }
}

fn tagBytes(a: *const ws.Accum) u64 {
    var n: u64 = 0;
    for (0..ws.n_roles) |r| n += a.count[r][@intFromEnum(ws.Class.tag)];
    return n;
}
