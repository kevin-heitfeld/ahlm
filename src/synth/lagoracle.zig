//! Fixed-lag oracle for boundary recovery: the best possible *causal* boundary predictor.
//!
//! The full oracle (posterior.zig, `<split>.post`) answers P(segment ends at j | b_0..b_{N-1})
//! with the whole document. A causal model that decides about byte j after seeing k more bytes
//! can at best use P(segment ends at j | b_0..b_{j+k}). The posterior treats the end of its
//! input as an open cut (the last motif may be complete or still open), so running it on the
//! prefix b_0..b_{L-1} gives exactly these lag-k marginals at j = L - 1 - k for every k.
//!
//! One posterior run on a prefix of length L yields all lags at once; prefix lengths are sampled
//! on a stride (cost ≈ N² / (2·stride) bytes per document). Each lag is scored at threshold 0.5
//! against the true segment ends of the labels (the regime level skips the last byte of the
//! document, as the full oracle does).

const std = @import("std");
const Io = std.Io;
const Source = @import("source.zig").Source;
const Config = @import("source.zig").Config;
const forward = @import("forward.zig");
const posterior = @import("posterior.zig");
const Posterior = posterior.Posterior;
const Marginals = posterior.Marginals;
const sampler = @import("sampler.zig");
const doclex = @import("doclex.zig");
const Rng = @import("../core/rng.zig").Rng;
const parallel = @import("../core/parallel.zig");
const Json = @import("../core/json.zig").Writer;

pub const n_levels = 3;
const level_flags = [n_levels]u8{ sampler.flag_end_l1, sampler.flag_end_l2, sampler.flag_end_l3 };
const level_names = [n_levels][]const u8{ "syllable", "motif", "regime" };

pub const Counts = struct {
    n: u64 = 0,
    tp: u64 = 0,
    fp: u64 = 0,
    fn_: u64 = 0,

    pub fn add(c: *Counts, pred: bool, truth: bool) void {
        c.n += 1;
        if (pred and truth) c.tp += 1 else if (pred) c.fp += 1 else if (truth) c.fn_ += 1;
    }
    pub fn merge(c: *Counts, x: Counts) void {
        c.n += x.n;
        c.tp += x.tp;
        c.fp += x.fp;
        c.fn_ += x.fn_;
    }
    pub fn precision(c: Counts) f64 {
        return ratio(c.tp, c.tp + c.fp);
    }
    pub fn recall(c: Counts) f64 {
        return ratio(c.tp, c.tp + c.fn_);
    }
    pub fn f1(c: Counts) f64 {
        return ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn_);
    }
};

fn ratio(a: u64, b: u64) f64 {
    return if (b == 0) std.math.nan(f64) else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
}

/// Accumulate lag-k counts for one document. `counts[i][l]` belongs to `lags[i]`, level l.
/// Prefix lengths L = stride, 2·stride, …, plus N. `marg` is scratch of length N.
pub fn addDoc(post: *Posterior, bytes: []const u8, labels: []const sampler.Label, lags: []const usize, stride: usize, marg: []Marginals, counts: [][n_levels]Counts) !void {
    const N = bytes.len;
    std.debug.assert(labels.len == N and marg.len >= N and counts.len == lags.len and stride >= 1);
    var L: usize = @min(stride, N);
    while (true) {
        _ = try post.run(bytes[0..L], null, marg[0..L]);
        for (lags, 0..) |k, i| {
            if (k >= L) continue;
            const j = L - 1 - k;
            for (0..n_levels) |l| {
                if (l == 2 and j + 1 == N) continue;
                counts[i][l].add(marg[j][l] >= 0.5, labels[j].flags & level_flags[l] != 0);
            }
        }
        if (L == N) break;
        L = @min(L + stride, N);
    }
}

pub const Options = struct {
    preset_name: []const u8,
    cfg: Config,
    model_seed: u64,
    data_seed: u64,
    doc_len: usize,
    docs: usize,
    lags: []const usize,
    stride: usize,
    threads: usize,
    out_dir: []const u8,
};

/// Fixed-lag oracle F1 on the first `docs` validation documents (regenerated from the seeds,
/// identical to `<split>.bytes` of the benchmark package); writes `<out_dir>/lag_oracle.json`.
pub fn report(gpa: std.mem.Allocator, io: Io, o: Options, log: *Io.Writer) !void {
    var src = try Source.build(gpa, o.cfg, o.model_seed);
    defer src.deinit();
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();
    const N = o.doc_len;
    const nL = o.lags.len;
    const nt = @max(1, @min(o.threads, o.docs));

    const posts = try gpa.alloc(Posterior, nt);
    defer gpa.free(posts);
    var n_posts: usize = 0;
    defer for (posts[0..n_posts]) |*p| p.deinit();
    // (doclex documents get per-document workspaces instead)
    while (!src.cfg.doc_lexicon and n_posts < nt) : (n_posts += 1) {
        posts[n_posts] = try Posterior.init(gpa, &lay);
        try posts[n_posts].ensureCapacity(N);
    }
    const bytes = try gpa.alloc(u8, nt * N);
    defer gpa.free(bytes);
    const labels = try gpa.alloc(sampler.Label, nt * N);
    defer gpa.free(labels);
    const marg = try gpa.alloc(Marginals, nt * N);
    defer gpa.free(marg);
    // per worker: nL lags + 1 full-document row
    const counts = try gpa.alloc([n_levels]Counts, nt * (nL + 1));
    defer gpa.free(counts);
    @memset(counts, @splat(.{}));

    const Ctx = struct {
        o: *const Options,
        src: *const Source,
        posts: []Posterior,
        bytes: []u8,
        labels: []sampler.Label,
        marg: []Marginals,
        counts: [][n_levels]Counts,
        failed: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This(), d: usize, w: usize) void {
            const n = c.o.doc_len;
            const b = c.bytes[w * n ..][0..n];
            const lab = c.labels[w * n ..][0..n];
            const m = c.marg[w * n ..][0..n];
            const cnt = c.counts[w * (c.o.lags.len + 1) ..][0 .. c.o.lags.len + 1];
            var rng = Rng.derive(c.o.data_seed, 1, d); // validation split stream
            if (c.src.cfg.doc_lexicon) return c.runDocLex(&rng, b, lab, m, cnt);
            _ = sampler.sampleDoc(c.src, &rng, b, lab, null);
            addDoc(&c.posts[w], b, lab, c.o.lags, c.o.stride, m, cnt[0..c.o.lags.len]) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            // full-document oracle over all positions (same as gen's oracle_boundaries)
            _ = c.posts[w].run(b, null, m) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            fullCounts(m, lab, &cnt[c.o.lags.len]);
        }

        /// doclex: the oracle over the body, with the document's source (from its header).
        fn runDocLex(c: *@This(), rng: *Rng, b: []u8, lab: []sampler.Label, m: []Marginals, cnt: [][n_levels]Counts) void {
            const al = std.heap.smp_allocator;
            const res = doclex.sampleDoc(c.src, al, rng, b, lab, null) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            const H: usize = res.header_len;
            var parsed = doclex.parseHeader(c.src, al, b, null) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            defer parsed.doc.deinit();
            var dlay = forward.Layout.init(al, &parsed.doc.src) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            defer dlay.deinit();
            var post = Posterior.init(al, &dlay) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            defer post.deinit();
            const nb = b.len - H;
            post.ensureCapacity(nb) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            addDoc(&post, b[H..], lab[H..], c.o.lags, c.o.stride, m[0..nb], cnt[0..c.o.lags.len]) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            _ = post.run(b[H..], null, m[0..nb]) catch {
                c.failed.store(true, .monotonic);
                return;
            };
            fullCounts(m[0..nb], lab[H..], &cnt[c.o.lags.len]);
        }

        fn fullCounts(m: []const Marginals, lab: []const sampler.Label, cnt: *[n_levels]Counts) void {
            const n = m.len;
            for (0..n) |j| for (0..n_levels) |l| {
                if (l == 2 and j + 1 == n) continue;
                cnt[l].add(m[j][l] >= 0.5, lab[j].flags & level_flags[l] != 0);
            };
        }
    };
    var ctx: Ctx = .{ .o = &o, .src = &src, .posts = posts, .bytes = bytes, .labels = labels, .marg = marg, .counts = counts };
    const t0 = Io.Clock.awake.now(io);
    try parallel.forEach(nt, o.docs, &ctx, Ctx.run);
    if (ctx.failed.load(.monotonic)) return error.PosteriorFailed;
    const secs = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;

    var total = try gpa.alloc([n_levels]Counts, nL + 1);
    defer gpa.free(total);
    @memset(total, @splat(.{}));
    for (0..nt) |w| for (0..nL + 1) |i| for (0..n_levels) |l| total[i][l].merge(counts[w * (nL + 1) + i][l]);

    try log.print("fixed-lag oracle F1 (threshold 0.5), preset {s}, {d} val docs, prefix stride {d}, {d:.1} s\n", .{ o.preset_name, o.docs, o.stride, secs });
    try log.print("{s:>6} {s:>9} {s:>21} {s:>21} {s:>21}\n", .{ "lag", "positions", "syllable P/R/F1", "motif P/R/F1", "regime P/R/F1" });
    for (0..nL + 1) |i| {
        if (i < nL) try log.print("{d:>6}", .{o.lags[i]}) else try log.print("{s:>6}", .{"full"});
        try log.print(" {d:>9}", .{total[i][0].n});
        for (0..n_levels) |l| {
            const c = total[i][l];
            try log.print("  {d:.3}/{d:.3}/{d:.3}", .{ c.precision(), c.recall(), c.f1() });
        }
        try log.writeAll("\n");
    }

    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/lag_oracle.json", .{o.out_dir});
    var f = try Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    var fbuf: [8192]u8 = undefined;
    var fw = f.writer(io, &fbuf);
    var j: Json = .{ .w = &fw.interface };
    try j.beginObject();
    try j.fieldStr("preset", o.preset_name);
    try j.fieldInt("docs", o.docs);
    try j.fieldInt("doc_len", N);
    try j.fieldInt("stride", o.stride);
    try j.fieldStr("threshold", "0.5");
    try j.key("rows");
    try j.beginArray();
    for (0..nL + 1) |i| {
        try j.beginObject();
        if (i < nL) try j.fieldInt("lag", o.lags[i]) else try j.fieldStr("lag", "full");
        for (0..n_levels) |l| {
            const c = total[i][l];
            try j.key(level_names[l]);
            try j.beginObject();
            try j.fieldInt("positions", c.n);
            try j.fieldFloat("precision", c.precision());
            try j.fieldFloat("recall", c.recall());
            try j.fieldFloat("f1", c.f1());
            try j.endObject();
        }
        try j.endObject();
    }
    try j.endArray();
    try j.endObject();
    try fw.interface.writeAll("\n");
    try fw.interface.flush();
    try log.print("wrote {s}\n", .{path});
}

test "fixed-lag oracle: one prefix of full length equals the full-document oracle" {
    const gpa = std.testing.allocator;
    var src = try Source.build(gpa, .ambiguous, 3);
    defer src.deinit();
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();
    var post = try Posterior.init(gpa, &lay);
    defer post.deinit();

    const N = 200;
    var bytes: [N]u8 = undefined;
    var labels: [N]sampler.Label = undefined;
    var rng = Rng.init(11);
    _ = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
    var marg: [N]Marginals = undefined;

    // stride N: a single run on the whole document; lags 0..N-1 then cover every position
    var lags: [N]usize = undefined;
    for (&lags, 0..) |*k, i| k.* = i;
    var counts: [N][n_levels]Counts = @splat(@splat(.{}));
    try addDoc(&post, &bytes, &labels, &lags, N, &marg, &counts);
    var merged: [n_levels]Counts = @splat(.{});
    for (counts) |row| for (0..n_levels) |l| merged[l].merge(row[l]);

    var full: [N]Marginals = undefined;
    _ = try post.run(&bytes, null, &full);
    var expect: [n_levels]Counts = @splat(.{});
    for (0..N) |j| for (0..n_levels) |l| {
        if (l == 2 and j + 1 == N) continue;
        expect[l].add(full[j][l] >= 0.5, labels[j].flags & level_flags[l] != 0);
    };
    for (0..n_levels) |l| try std.testing.expectEqual(expect[l], merged[l]);
    try std.testing.expect(merged[1].tp > 0);
}

test "fixed-lag oracle: lag k at stride 1 uses the prefix that ends k bytes after j" {
    const gpa = std.testing.allocator;
    var src = try Source.build(gpa, .ambiguous, 3);
    defer src.deinit();
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();
    var post = try Posterior.init(gpa, &lay);
    defer post.deinit();

    const N = 60;
    var bytes: [N]u8 = undefined;
    var labels: [N]sampler.Label = undefined;
    var rng = Rng.init(12);
    _ = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
    var marg: [N]Marginals = undefined;
    const lags = [_]usize{ 0, 3 };
    var counts: [2][n_levels]Counts = @splat(@splat(.{}));
    try addDoc(&post, &bytes, &labels, &lags, 1, &marg, &counts);

    // direct computation: for each j, run the posterior on b_0..b_{j+k}
    for (lags, 0..) |k, i| {
        var expect: [n_levels]Counts = @splat(.{});
        for (0..N - k) |j| {
            var m: [N]Marginals = undefined;
            _ = try post.run(bytes[0 .. j + k + 1], null, m[0 .. j + k + 1]);
            for (0..n_levels) |l| {
                if (l == 2 and j + 1 == N) continue;
                expect[l].add(m[j][l] >= 0.5, labels[j].flags & level_flags[l] != 0);
            }
        }
        for (0..n_levels) |l| try std.testing.expectEqual(expect[l], counts[i][l]);
    }
}
