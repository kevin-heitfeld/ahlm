//! Benchmark package generation (milestone M2): samples train/val/test splits from the
//! synthetic source, scores them with the exact forward algorithm, and writes data files,
//! ground truth and a summary with the known answers.
//!
//! Output directory layout (all binary data little-endian):
//!   source.json        full source definition (config, syllables, motifs, lexicons, hazards)
//!   summary.json       known answers per split (true BPB, per-level rates, timescales, ...)
//!   <split>.bytes      raw bytes, docs concatenated, each exactly doc_len bytes
//!   <split>.labels     6-byte records per byte, see sampler.Label
//!   <split>.nll        f32 per byte: exact -log2 p(b_t | b_<t) (scored splits only)
//!   <split>.post       4 x f32 per byte: exact posterior P(level-1/2/3/4 segment ends at t | b)
//!                      (scored splits, unless disabled)
//!   <split>.docs.csv   per-document exact and joint code lengths, segment counts
//!   <split>.hdr        doclex only: u32 header length per document

const std = @import("std");
const Io = std.Io;
const Rng = @import("../core/rng.zig").Rng;
const parallel = @import("../core/parallel.zig");
const perf = @import("../core/perf.zig");
const Json = @import("../core/json.zig").Writer;
const source = @import("source.zig");
const Source = source.Source;
const Config = source.Config;
const sampler = @import("sampler.zig");
const forward = @import("forward.zig");
const posterior = @import("posterior.zig");
const stats = @import("stats.zig");
const doclex = @import("doclex.zig");

pub const format_version = 2; // 2: level 4 (topic) in .post, labels and summary
pub const n_pos_bins = 64;

pub const SplitSpec = struct {
    name: []const u8,
    /// Stable stream id: documents of a split never depend on the size of other splits.
    id: u64,
    docs: usize,
    score: bool,
};

pub const Options = struct {
    preset_name: []const u8,
    cfg: Config,
    model_seed: u64,
    data_seed: u64,
    doc_len: usize,
    splits: []const SplitSpec,
    threads: usize,
    out_dir: []const u8,
    /// Compute exact posterior boundary marginals for scored splits.
    posterior: bool = true,
};

const SplitResult = struct {
    spec: SplitSpec,
    acc: stats.Accum,
    docs: []stats.DocResult,
    seconds_sample: f64,
    seconds_total: f64,
};

const Worker = struct {
    src: *const Source,
    data_seed: u64,
    split_id: u64,
    doc_len: usize,
    bytes: []u8,
    labels: []sampler.Label,
    nll: ?[]f32,
    results: []stats.DocResult,
    accs: []stats.Accum,
    posts: []posterior.Posterior,
    post: ?[]posterior.Marginals,
    failed: *std.atomic.Value(bool),

    fn run(self: *const Worker, i: usize, worker: usize) void {
        if (self.src.cfg.doc_lexicon) return self.runDocLex(i, worker);
        const N = self.doc_len;
        const b = self.bytes[i * N ..][0..N];
        const l = self.labels[i * N ..][0..N];
        var rng = Rng.derive(self.data_seed, self.split_id, i);
        const acc = &self.accs[worker];
        var res = blk: {
            const z = perf.zone("synth.sample_doc");
            defer z.end();
            break :blk sampler.sampleDoc(self.src, &rng, b, l, acc);
        };
        var nll_doc: ?[]f32 = null;
        if (self.nll) |v| {
            nll_doc = v[i * N ..][0..N];
            const pw = &self.posts[worker];
            if (self.post) |all| {
                const out = all[i * N ..][0..N];
                res.bits_marginal = (pw.run(b, nll_doc, out) catch {
                    self.failed.store(true, .monotonic);
                    return;
                }).bits;
                acc.addOracle(out, l, self.src.cfg.n_topics > 1);
            } else {
                res.bits_marginal = pw.fw.run(b, nll_doc).bits;
            }
        }
        self.results[i] = res;
        acc.addDoc(res, N, nll_doc);
    }

    /// doclex: per-document pool and header; the body is scored with the document's source
    /// (per-document layout and workspaces, allocated with the thread-safe smp allocator).
    fn runDocLex(self: *const Worker, i: usize, worker: usize) void {
        const N = self.doc_len;
        const b = self.bytes[i * N ..][0..N];
        const l = self.labels[i * N ..][0..N];
        var rng = Rng.derive(self.data_seed, self.split_id, i);
        const acc = &self.accs[worker];
        const gpa = std.heap.smp_allocator;
        var res = doclex.sampleDoc(self.src, gpa, &rng, b, l, acc) catch {
            self.failed.store(true, .monotonic);
            return;
        };
        var nll_doc: ?[]f32 = null;
        if (self.nll) |v| {
            nll_doc = v[i * N ..][0..N];
            const out: ?[]posterior.Marginals = if (self.post) |all| all[i * N ..][0..N] else null;
            const sc = doclex.score(self.src, gpa, b, nll_doc, out) catch {
                self.failed.store(true, .monotonic);
                return;
            };
            res.bits_marginal = sc.bits;
            const H = sc.header_len;
            if (out) |o| acc.addOracle(o[H..], l[H..], self.src.cfg.n_topics > 1);
        }
        self.results[i] = res;
        acc.addDoc(res, N, nll_doc);
    }
};

fn seconds(io: Io, since: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
}

pub fn generate(gpa: std.mem.Allocator, io: Io, opts: Options, log: *Io.Writer) !void {
    const t_start = Io.Clock.awake.now(io);
    var src = blk: {
        const z = perf.zone("synth.build_source");
        defer z.end();
        break :blk try Source.build(gpa, opts.cfg, opts.model_seed);
    };
    defer src.deinit();
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();

    // The posterior keeps the forward start masses of a whole document per thread
    // (doc_len * contexts * 8 B, ~0.9 GB for 4 KiB documents of the topic preset). Cap the
    // number of workers so that these buffers stay within a fixed memory budget.
    const post_budget: usize = 16 << 30;
    const post_bytes = opts.doc_len * src.n_states * src.cfg.lexicon_size * lay.n_cnt * @sizeOf(f64);
    const n_threads = if (opts.posterior) @max(1, @min(opts.threads, post_budget / @max(1, post_bytes))) else @max(1, opts.threads);
    try log.print("source '{s}' (model seed {d}): {d} syllables, {d} motifs, max motif length {d} B, {d} motif positions\n", .{
        opts.preset_name, opts.model_seed, src.cfg.n_syllables, src.cfg.n_motifs, src.max_motif_len, lay.n_pos,
    });
    try log.print("doc length {d} B, {d} threads, output '{s}'\n", .{ opts.doc_len, n_threads, opts.out_dir });
    try log.flush();

    const cwd = Io.Dir.cwd();
    try cwd.createDirPath(io, opts.out_dir);
    var dir = try cwd.openDir(io, opts.out_dir, .{});
    defer dir.close(io);

    try writeSourceJson(io, dir, &src, opts.preset_name, opts.model_seed);

    // per-thread state (the posterior workspace contains the forward workspace)
    const posts = try gpa.alloc(posterior.Posterior, n_threads);
    defer gpa.free(posts);
    var n_post: usize = 0;
    defer for (posts[0..n_post]) |*p| p.deinit();
    // (doclex documents get per-document workspaces instead)
    if (!src.cfg.doc_lexicon) {
        while (n_post < n_threads) : (n_post += 1) posts[n_post] = try posterior.Posterior.init(gpa, &lay);
    }

    var results: std.ArrayList(SplitResult) = .empty;
    defer {
        for (results.items) |*r| {
            r.acc.deinit(gpa);
            gpa.free(r.docs);
        }
        results.deinit(gpa);
    }

    for (opts.splits) |spec| {
        if (spec.docs == 0) continue;
        const t_split = Io.Clock.awake.now(io);
        const total = spec.docs * opts.doc_len;
        const bytes = try gpa.alloc(u8, total);
        defer gpa.free(bytes);
        const labels = try gpa.alloc(sampler.Label, total);
        defer gpa.free(labels);
        const nll: ?[]f32 = if (spec.score) try gpa.alloc(f32, total) else null;
        defer if (nll) |v| gpa.free(v);
        const post: ?[]posterior.Marginals = if (spec.score and opts.posterior) try gpa.alloc(posterior.Marginals, total) else null;
        defer if (post) |v| gpa.free(v);
        if (post != null) for (posts[0..n_post]) |*p| try p.ensureCapacity(opts.doc_len);
        var failed: std.atomic.Value(bool) = .init(false);
        const docs = try gpa.alloc(stats.DocResult, spec.docs);
        errdefer gpa.free(docs);

        const accs = try gpa.alloc(stats.Accum, n_threads);
        defer gpa.free(accs);
        var n_acc: usize = 0;
        defer for (accs[0..n_acc]) |*a| a.deinit(gpa);
        while (n_acc < n_threads) : (n_acc += 1) accs[n_acc] = try stats.Accum.init(gpa, &src, opts.doc_len, n_pos_bins);

        const ctx: Worker = .{
            .src = &src,
            .data_seed = opts.data_seed,
            .split_id = spec.id,
            .doc_len = opts.doc_len,
            .bytes = bytes,
            .labels = labels,
            .nll = nll,
            .results = docs,
            .accs = accs,
            .posts = posts,
            .post = post,
            .failed = &failed,
        };
        {
            const z = perf.zone("synth.split_parallel");
            defer z.end();
            try parallel.forEach(n_threads, spec.docs, &ctx, Worker.run);
        }
        if (failed.load(.monotonic)) return if (src.cfg.doc_lexicon) error.DocLexFailed else error.OutOfMemory;
        const t_compute = seconds(io, t_split);

        var merged = try stats.Accum.init(gpa, &src, opts.doc_len, n_pos_bins);
        errdefer merged.deinit(gpa);
        for (accs) |*a| merged.merge(a);

        {
            const z = perf.zone("synth.write_split");
            defer z.end();
            try writeSplitFiles(io, dir, spec, bytes, labels, nll, post, docs, src.cfg.doc_lexicon);
        }

        const secs = seconds(io, t_split);
        try log.print("  {s:<6} {d:>6} docs  {d:>10} B  compute {d:>7.2} s ({d:>7.2} MB/s)", .{
            spec.name, spec.docs, total, t_compute, @as(f64, @floatFromInt(total)) / t_compute * 1e-6,
        });
        if (spec.score) {
            try log.print("  true BPB {d:.5}", .{merged.bits_marginal / @as(f64, @floatFromInt(merged.scoredBytes(opts.doc_len)))});
            if (src.cfg.doc_lexicon) try log.print(" (header {d:.4} over {d:.0} B/doc, body {d:.5})", .{
                merged.scored_header_bits / @as(f64, @floatFromInt(merged.scored_header_bytes)),
                @as(f64, @floatFromInt(merged.scored_header_bytes)) / @as(f64, @floatFromInt(merged.scored_docs)),
                (merged.bits_marginal - merged.scored_header_bits) / @as(f64, @floatFromInt(merged.scoredBytes(opts.doc_len) - merged.scored_header_bytes)),
            });
        }
        try log.print("  joint BPB {d:.5}\n", .{(sumBits(merged.choice_bits) + merged.header_bits) / @as(f64, @floatFromInt(merged.bytes))});
        if (post != null) {
            try log.writeAll("         oracle boundary F1 (syllable / motif / regime / topic):");
            for (&merged.oracle) |*o| if (o.positions > 0) try log.print(" {d:.4}", .{o.f1()});
            try log.writeAll("\n");
        }
        try log.flush();

        try results.append(gpa, .{ .spec = spec, .acc = merged, .docs = docs, .seconds_sample = t_compute, .seconds_total = secs });
    }

    try writeSummaryJson(io, dir, &src, &lay, opts, results.items, seconds(io, t_start));
    try log.print("wrote {s}/summary.json\n", .{opts.out_dir});
}

fn sumBits(b: [stats.n_levels]f64) f64 {
    var s: f64 = 0;
    for (b) |x| s += x;
    return s;
}

fn createFile(io: Io, dir: Io.Dir, comptime fmt: []const u8, args: anytype) !Io.File {
    var name_buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_buf, fmt, args);
    return dir.createFile(io, name, .{});
}

fn writeSplitFiles(
    io: Io,
    dir: Io.Dir,
    spec: SplitSpec,
    bytes: []const u8,
    labels: []const sampler.Label,
    nll: ?[]const f32,
    post: ?[]const posterior.Marginals,
    docs: []const stats.DocResult,
    doc_lexicon: bool,
) !void {
    var buf: [1 << 16]u8 = undefined;
    if (doc_lexicon) {
        var f = try createFile(io, dir, "{s}.hdr", .{spec.name});
        defer f.close(io);
        var w = f.writer(io, &buf);
        for (docs) |d| try w.interface.writeInt(u32, d.header_len, .little);
        try w.interface.flush();
    }
    {
        var f = try createFile(io, dir, "{s}.bytes", .{spec.name});
        defer f.close(io);
        var w = f.writer(io, &buf);
        try w.interface.writeAll(bytes);
        try w.interface.flush();
    }
    {
        var f = try createFile(io, dir, "{s}.labels", .{spec.name});
        defer f.close(io);
        var w = f.writer(io, &buf);
        try w.interface.writeAll(std.mem.sliceAsBytes(labels));
        try w.interface.flush();
    }
    if (nll) |v| {
        var f = try createFile(io, dir, "{s}.nll", .{spec.name});
        defer f.close(io);
        var w = f.writer(io, &buf);
        try w.interface.writeAll(std.mem.sliceAsBytes(v));
        try w.interface.flush();
    }
    if (post) |v| {
        var f = try createFile(io, dir, "{s}.post", .{spec.name});
        defer f.close(io);
        var w = f.writer(io, &buf);
        try w.interface.writeAll(std.mem.sliceAsBytes(v));
        try w.interface.flush();
    }
    {
        var f = try createFile(io, dir, "{s}.docs.csv", .{spec.name});
        defer f.close(io);
        var w = f.writer(io, &buf);
        const o = &w.interface;
        try o.writeAll("doc,bits_marginal,bits_joint,bits_l0_bytes,bits_l1_syllable,bits_l2_motif,bits_l3_regime,bits_l4_topic,segments_l1,segments_l2,segments_l3,segments_l4,header_bytes,header_bits\n");
        for (docs, 0..) |d, i| {
            try o.print("{d},", .{i});
            if (std.math.isFinite(d.bits_marginal)) try o.print("{d:.6}", .{d.bits_marginal});
            try o.print(",{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d},{d},{d},{d},{d},{d:.6}\n", .{
                d.bitsJoint(), d.choice_bits[0], d.choice_bits[1], d.choice_bits[2], d.choice_bits[3], d.choice_bits[4],
                d.segments[1], d.segments[2],    d.segments[3],    d.segments[4],    d.header_len,     d.header_bits,
            });
        }
        try o.flush();
    }
}

pub fn writeSourceJson(io: Io, dir: Io.Dir, src: *const Source, preset_name: []const u8, model_seed: u64) !void {
    var f = try dir.createFile(io, "source.json", .{});
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = f.writer(io, &buf);
    var j: Json = .{ .w = &fw.interface };
    const cfg = src.cfg;

    try j.beginObject();
    try j.fieldStr("benchmark", "ahlm-synth-hsmm");
    try j.fieldInt("format_version", format_version);
    try j.fieldStr("preset", preset_name);
    try j.fieldInt("model_seed", model_seed);
    try j.key("config");
    try j.beginObject();
    try j.fieldStr("alphabet", cfg.alphabet);
    const info = @typeInfo(Config).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        switch (@typeInfo(T)) {
            .int => try j.fieldInt(name, @field(cfg, name)),
            .float => try j.fieldFloat(name, @field(cfg, name)),
            .bool => try j.fieldInt(name, @intFromBool(@field(cfg, name))),
            else => {},
        }
    }
    try j.endObject();
    try j.fieldInt("max_motif_len", src.max_motif_len);

    try j.key("syllables");
    try j.beginArray();
    var sb: [64]u8 = undefined;
    for (0..cfg.n_syllables) |s| {
        const chars = src.syllableChars(@intCast(s));
        for (chars, 0..) |c, i| sb[i] = cfg.alphabet[c];
        try j.str(sb[0..chars.len]);
    }
    try j.endArray();

    try j.key("motifs");
    try j.beginArray();
    for (0..cfg.n_motifs) |m| {
        try j.beginObject();
        try j.key("slots");
        try j.beginArray();
        for (src.motifSlots(@intCast(m))) |slot| {
            try j.beginArray();
            for (src.slotVariants(slot)) |v| {
                try j.beginObject();
                try j.fieldInt("syllable", v.syllable);
                try j.fieldFloat("p", v.weight);
                try j.endObject();
            }
            try j.endArray();
        }
        try j.endArray();
        try j.endObject();
    }
    try j.endArray();

    try j.key("regimes");
    try j.beginArray();
    // Per regime; `p_next_regime` is the transition under topic 0 (the only one without a
    // topic level). With topics, `topics` below holds every topic's transitions.
    const R = cfg.n_regimes;
    const Lx = cfg.lexicon_size;
    for (0..R) |r| {
        try j.beginObject();
        try j.fieldFloat("p_init", 1.0 / @as(f64, @floatFromInt(R)));
        try j.key("p_next_regime");
        try j.floatArray(src.topic_trans[r * R ..][0..R]);
        try j.fieldFloat("len_mean_motifs", src.regime_len_mean[r]);
        try j.key("hazard");
        try j.floatArray(src.hazard[r * (cfg.regime_len_max + 1) + 1 ..][0..cfg.regime_len_max]);
        try j.key("lexicon_motifs");
        try j.intArray(src.lexicon[r * Lx ..][0..Lx]);
        try j.key("lexicon_p");
        try j.floatArray(src.lexicon_prob[r * Lx ..][0..Lx]);
        try j.key("key_p");
        try j.floatArray(src.key_prob[r * Lx ..][0..Lx]);
        try j.endObject();
    }
    try j.endArray();
    if (cfg.n_topics > 1) {
        try j.key("topics");
        try j.beginArray();
        for (0..cfg.n_topics) |tp| {
            try j.beginObject();
            try j.key("preferred_successor");
            try j.intArray(src.topic_succ[tp * R ..][0..R]);
            try j.key("p_next_regime");
            try j.beginArray();
            for (0..R) |r| try j.floatArray(src.topic_trans[(tp * R + r) * R ..][0..R]);
            try j.endArray();
            try j.endObject();
        }
        try j.endArray();
    }
    try j.endObject();
    try fw.interface.flush();
}

fn writeSummaryJson(
    io: Io,
    dir: Io.Dir,
    src: *const Source,
    lay: *const forward.Layout,
    opts: Options,
    results: []const SplitResult,
    total_seconds: f64,
) !void {
    var f = try dir.createFile(io, "summary.json", .{});
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = f.writer(io, &buf);
    var j: Json = .{ .w = &fw.interface };
    const N = opts.doc_len;

    try j.beginObject();
    try j.fieldStr("benchmark", "ahlm-synth-hsmm");
    try j.fieldInt("format_version", format_version);
    try j.fieldStr("preset", opts.preset_name);
    try j.fieldInt("model_seed", opts.model_seed);
    try j.fieldInt("data_seed", opts.data_seed);
    try j.fieldInt("doc_len", N);
    try j.fieldInt("label_record_bytes", @sizeOf(sampler.Label));
    try j.key("label_flags");
    try j.beginObject();
    try j.fieldInt("end_l1_syllable", sampler.flag_end_l1);
    try j.fieldInt("end_l2_motif", sampler.flag_end_l2);
    try j.fieldInt("end_l3_regime", sampler.flag_end_l3);
    try j.fieldInt("noise", sampler.flag_noise);
    try j.fieldInt("repeat", sampler.flag_repeat);
    try j.fieldInt("regime_start", sampler.flag_regime_start);
    try j.fieldInt("end_l4_topic", sampler.flag_end_l4);
    try j.fieldInt("header", sampler.flag_header);
    try j.endObject();
    try j.fieldBool("doc_lexicon", src.cfg.doc_lexicon);
    try j.fieldInt("max_motif_len", src.max_motif_len);
    try j.fieldInt("forward_motif_positions", lay.n_pos);
    try j.fieldFloat("seconds_total", total_seconds);

    try j.key("splits");
    try j.beginObject();
    for (results) |res| {
        const a = &res.acc;
        const bytes_f: f64 = @floatFromInt(a.bytes);
        try j.key(res.spec.name);
        try j.beginObject();
        try j.fieldInt("docs", a.docs);
        try j.fieldInt("bytes", a.bytes);
        try j.fieldBool("scored", res.spec.score);
        try j.fieldFloat("seconds_compute", res.seconds_sample);
        try j.fieldFloat("seconds_total", res.seconds_total);

        const joint_bpb = (sumBits(a.choice_bits) + a.header_bits) / bytes_f;
        if (src.cfg.doc_lexicon) {
            try j.fieldFloat("header_bytes_per_doc", @as(f64, @floatFromInt(a.header_bytes)) / @as(f64, @floatFromInt(a.docs)));
            try j.fieldFloat("pool_bits_per_doc", a.header_bits / @as(f64, @floatFromInt(a.docs)));
        }
        try j.fieldFloat("joint_bpb", joint_bpb);
        if (res.spec.score and a.scored_docs > 0) {
            const nd: f64 = @floatFromInt(a.scored_docs);
            const mean = a.bits_marginal / (nd * @as(f64, @floatFromInt(N)));
            const variance = @max(0, a.bits_marginal_sq_per_doc / nd - mean * mean) * nd / @max(1, nd - 1);
            try j.fieldFloat("true_bpb", mean);
            try j.fieldFloat("true_bpb_stderr", @sqrt(variance / nd));
            try j.fieldFloat("true_bpb_second_half", a.bits_second_half / @as(f64, @floatFromInt(a.bytes_second_half)));
            if (src.cfg.doc_lexicon) {
                const hb: f64 = @floatFromInt(a.scored_header_bytes);
                try j.fieldFloat("true_bpb_header", a.scored_header_bits / hb);
                try j.fieldFloat("true_bpb_body", (a.bits_marginal - a.scored_header_bits) / (nd * @as(f64, @floatFromInt(N)) - hb));
            }
            try j.fieldFloat("posterior_entropy_bpb", joint_bpb - mean);
            try j.key("true_bits_by_position");
            try j.beginObject();
            try j.fieldInt("bin_width", a.pos_bin_width);
            try j.key("mean_bits");
            try j.beginArray();
            for (a.pos_bins, 0..) |s, bi| {
                const lo = bi * a.pos_bin_width;
                const w = @min(a.pos_bin_width, N - lo);
                try j.float(s / (nd * @as(f64, @floatFromInt(w))));
            }
            try j.endArray();
            try j.endObject();
        }
        if (a.oracle[0].positions > 0) try writeOracleJson(&j, &a.oracle);

        try j.key("choice_bits_per_byte");
        try j.beginObject();
        try j.fieldFloat("l0_bytes", a.choice_bits[0] / bytes_f);
        try j.fieldFloat("l1_syllable", a.choice_bits[1] / bytes_f);
        try j.fieldFloat("l2_motif", a.choice_bits[2] / bytes_f);
        try j.fieldFloat("l3_regime", a.choice_bits[3] / bytes_f);
        try j.fieldFloat("l4_topic", a.choice_bits[4] / bytes_f);
        try j.endObject();

        try j.key("levels");
        try j.beginArray();
        const level_names = [_][]const u8{ "bytes", "syllable", "motif", "regime", "topic" };
        for (1..stats.n_levels) |l| {
            const segs: f64 = @floatFromInt(a.segments[l]);
            try j.beginObject();
            try j.fieldInt("level", l);
            try j.fieldStr("name", level_names[l]);
            try j.fieldInt("segments", a.segments[l]);
            try j.fieldFloat("tau_bytes", bytes_f / segs);
            try j.fieldFloat("choice_bits_per_segment", a.choice_bits[l] / segs);
            try j.fieldFloat("mean_children_complete", histMean(a.hist_children[l]));
            try j.fieldFloat("mean_bytes_complete", histMean(a.hist_bytes[l]));
            try j.key("hist_children");
            try j.intArray(a.hist_children[l]);
            try j.key("hist_bytes");
            try j.intArray(trimmed(a.hist_bytes[l]));
            try j.endObject();
        }
        try j.endArray();
        try j.endObject();
    }
    try j.endObject();
    try j.endObject();
    try fw.interface.flush();
}

/// Oracle boundary recovery: exact posterior marginals vs. sampled true boundaries.
fn writeOracleJson(j: *Json, oracle: *const [4]stats.OracleLevel) !void {
    const names = [_][]const u8{ "syllable", "motif", "regime", "topic" };
    try j.key("oracle_boundaries");
    try j.beginArray();
    for (oracle, 0..) |*o, l| {
        if (o.positions == 0) continue; // topic level of a source without topics
        const n: f64 = @floatFromInt(o.positions);
        try j.beginObject();
        try j.fieldInt("level", l + 1);
        try j.fieldStr("name", names[l]);
        try j.fieldInt("positions", o.positions);
        try j.fieldInt("true_boundaries", o.true_boundaries);
        try j.fieldFloat("expected_boundaries", o.expected_boundaries);
        try j.fieldFloat("precision_at_0_5", o.precision());
        try j.fieldFloat("recall_at_0_5", o.recall());
        try j.fieldFloat("f1_at_0_5", o.f1());
        try j.fieldFloat("log_loss_bits_per_position", o.log_loss_bits / n);
        try j.fieldFloat("brier", o.brier / n);
        try j.key("calibration");
        try j.beginArray();
        for (0..stats.n_calib_bins) |i| {
            const bn: f64 = @floatFromInt(o.bin_n[i]);
            try j.beginObject();
            try j.fieldFloat("p_lo", @as(f64, @floatFromInt(i)) / stats.n_calib_bins);
            try j.fieldInt("n", o.bin_n[i]);
            try j.fieldFloat("mean_p", if (o.bin_n[i] > 0) o.bin_p[i] / bn else std.math.nan(f64));
            try j.fieldFloat("freq", if (o.bin_n[i] > 0) o.bin_y[i] / bn else std.math.nan(f64));
            try j.endObject();
        }
        try j.endArray();
        try j.endObject();
    }
    try j.endArray();
}

fn histMean(h: []const u64) f64 {
    var n: f64 = 0;
    var s: f64 = 0;
    for (h, 0..) |c, i| {
        n += @floatFromInt(c);
        s += @as(f64, @floatFromInt(c)) * @as(f64, @floatFromInt(i));
    }
    return if (n > 0) s / n else std.math.nan(f64);
}

fn trimmed(h: []const u64) []const u64 {
    var n = h.len;
    while (n > 1 and h[n - 1] == 0) n -= 1;
    return h[0..n];
}
