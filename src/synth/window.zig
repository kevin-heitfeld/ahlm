//! Exact context-limited code lengths of the synthetic source: the model-free reference
//! for the BPB(W) curve of the M3 baselines.
//!
//! A byte model with context W predicts b_k from the last W bytes b_{k-W..k-1} only.
//!   * If the window reaches the document start (k <= W), such a model also sees BOS, so the
//!     reference is the ordinary exact predictive p(b_k | b_<k).
//!   * Otherwise the reference is p(b_k | b_{k-W..k-1}) under the source, where the latent state
//!     at the window start is drawn from its prior marginal at that position. The prior is
//!     obtained by running the forward recursion with "unobserved" bytes (emission summed over
//!     all bytes = 1); the window is then observed and b_k scored.
//! The reference uses the absolute position of the window, which a relative-position model
//! does not know; after the first few hundred bytes the prior marginal is (numerically)
//! stationary, so the difference is negligible.
//!
//! Cost: N * (W + 1) forward steps per document, or N + (N / stride) * (W + 1) when only every
//! stride-th position is scored (an unbiased, paired estimate: all contexts and the exact code
//! length are evaluated on the same positions).
//!
//! Besides the plain average, the report gives the average over the bytes shortly after a true
//! regime start (`near` bytes, from the labels). That is where long-range information about
//! the next regime (e.g. a topic's preferred successor) pays off.

const std = @import("std");
const forward = @import("forward.zig");
const Forward = forward.Forward;
const Source = @import("source.zig").Source;

/// Fill `bits[k-1] = -log2 p_W(b_k | context)` for the scored positions k (k - 1 a multiple of
/// `stride`); other entries are left untouched. `exact_bits` must hold the exact prefix code
/// lengths of the same document (from Forward.run). Uses two workspaces.
pub fn contextBits(prior: *Forward, work: *Forward, bytes: []const u8, W: usize, exact_bits: []const f32, bits: []f64, stride: usize) void {
    const src = prior.lay.src;
    const N = bytes.len;
    std.debug.assert(stride >= 1);
    var i: usize = 0;
    while (i < @min(W, N)) : (i += stride) bits[i] = exact_bits[i];
    if (W >= N) return;
    const unobs = prior.unobserved();
    prior.begin();
    // k = W+1 .. N, window start s = k - W; prior state at time s-1.
    for (W + 1..N + 1) |k| {
        const s = k - W;
        if (s > 1) _ = prior.step(unobs); // advance prior to time s-1
        if ((k - 1) % stride != 0) continue;
        work.copyFrom(prior);
        for (bytes[s - 1 .. k - 1]) |b| _ = work.step(src.alpha_index[b]);
        const q = work.step(src.alpha_index[bytes[k - 1]]);
        bits[k - 1] = if (q > 0) -@log2(q) else std.math.inf(f64);
    }
}

pub const ReportOptions = struct {
    preset_name: []const u8,
    cfg: @import("source.zig").Config,
    model_seed: u64,
    data_seed: u64,
    doc_len: usize,
    docs: usize,
    contexts: []const usize,
    threads: usize,
    out_dir: []const u8,
    /// Score every stride-th position only (1 = all).
    stride: usize = 1,
    /// Bytes after a true regime start that count as "near" for the targeted average.
    near: usize = 16,
};

/// Per document and context: summed bits over all scored positions and over the scored
/// positions near a regime start.
const DocSums = struct { all: f64 = 0, near: f64 = 0 };

/// Exact BPB(W) on the first `docs` validation documents (identical to <split>.bytes of the
/// benchmark package with the same seeds), written to <out_dir>/bpbw.json.
pub fn report(gpa: std.mem.Allocator, io: std.Io, o: ReportOptions, log: *std.Io.Writer) !void {
    const Rng = @import("../core/rng.zig").Rng;
    const sampler = @import("sampler.zig");
    const parallel = @import("../core/parallel.zig");
    const Json = @import("../core/json.zig").Writer;
    var src = try Source.build(gpa, o.cfg, o.model_seed);
    defer src.deinit();
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();
    const N = o.doc_len;
    const nW = o.contexts.len;
    const nt = @max(1, @min(o.threads, o.docs));

    const ws = try gpa.alloc(Forward, 2 * nt);
    defer gpa.free(ws);
    var n_ws: usize = 0;
    defer for (ws[0..n_ws]) |*w| w.deinit();
    while (n_ws < ws.len) : (n_ws += 1) ws[n_ws] = try Forward.init(gpa, &lay);
    // per document: bits for every context and the exact bits (last entry), plus counts
    const doc_bits = try gpa.alloc(DocSums, o.docs * (nW + 1));
    defer gpa.free(doc_bits);
    @memset(doc_bits, .{});
    const doc_counts = try gpa.alloc([2]usize, o.docs);
    defer gpa.free(doc_counts);
    if (N % 8 != 0) return error.DocLenMustBeMultipleOf8;
    const scratch = try gpa.alignedAlloc(u8, .@"8", nt * N * (1 + @sizeOf(sampler.Label) + @sizeOf(f32) + @sizeOf(f64)));
    defer gpa.free(scratch);

    const Ctx = struct {
        o: *const ReportOptions,
        src: *const Source,
        ws: []Forward,
        doc_bits: []DocSums,
        doc_counts: [][2]usize,
        scratch: []u8,
        fn run(c: *const @This(), d: usize, w: usize) void {
            const n = c.o.doc_len;
            const per = n * (1 + @sizeOf(sampler.Label) + @sizeOf(f32) + @sizeOf(f64));
            const base = c.scratch[w * per ..][0..per];
            const bytes = base[0..n];
            const labels: []sampler.Label = @alignCast(std.mem.bytesAsSlice(sampler.Label, base[n..][0 .. n * @sizeOf(sampler.Label)]));
            const off_f = n + n * @sizeOf(sampler.Label);
            const exact: []f32 = @alignCast(std.mem.bytesAsSlice(f32, base[off_f..][0 .. n * @sizeOf(f32)]));
            const bits: []f64 = @alignCast(std.mem.bytesAsSlice(f64, base[off_f + n * @sizeOf(f32) ..][0 .. n * @sizeOf(f64)]));
            var rng = Rng.derive(c.o.data_seed, 1, d); // validation split stream
            _ = sampler.sampleDoc(c.src, &rng, bytes, labels, null);
            const row = c.doc_bits[d * (c.o.contexts.len + 1) ..][0 .. c.o.contexts.len + 1];
            _ = c.ws[2 * w].run(bytes, exact);
            // near[t]: byte t lies within `near` bytes after a regime start
            var since: usize = std.math.maxInt(usize);
            var counts: [2]usize = .{ 0, 0 };
            for (0..n) |t| {
                if (labels[t].flags & sampler.flag_regime_start != 0) since = 0 else if (since != std.math.maxInt(usize)) since += 1;
                if (t % c.o.stride != 0) continue;
                const is_near = since < c.o.near;
                counts[0] += 1;
                if (is_near) counts[1] += 1;
                row[c.o.contexts.len].all += exact[t];
                if (is_near) row[c.o.contexts.len].near += exact[t];
            }
            c.doc_counts[d] = counts;
            for (c.o.contexts, 0..) |W, i| {
                contextBits(&c.ws[2 * w], &c.ws[2 * w + 1], bytes, W, exact, bits, c.o.stride);
                since = std.math.maxInt(usize);
                for (0..n) |t| {
                    if (labels[t].flags & sampler.flag_regime_start != 0) since = 0 else if (since != std.math.maxInt(usize)) since += 1;
                    if (t % c.o.stride != 0) continue;
                    row[i].all += bits[t];
                    if (since < c.o.near) row[i].near += bits[t];
                }
            }
        }
    };
    const ctx: Ctx = .{ .o = &o, .src = &src, .ws = ws, .doc_bits = doc_bits, .doc_counts = doc_counts, .scratch = scratch };
    try parallel.forEach(nt, o.docs, &ctx, Ctx.run);

    // Aggregate: pooled mean over scored positions; standard errors over documents (per-doc
    // means; the excess is paired per document, so its error is much smaller).
    var total_n: [2]usize = .{ 0, 0 };
    for (doc_counts) |cnt| {
        total_n[0] += cnt[0];
        total_n[1] += cnt[1];
    }
    const Agg = struct { mean: f64, err: f64, excess: f64, excess_err: f64 };
    var aggs = try gpa.alloc([2]Agg, nW + 1);
    defer gpa.free(aggs);
    for (0..nW + 1) |i| for (0..2) |part| {
        const tot_n: f64 = @floatFromInt(@max(1, total_n[part]));
        var s: f64 = 0;
        var sx: f64 = 0;
        for (0..o.docs) |d| {
            const v = doc_bits[d * (nW + 1) + i];
            s += if (part == 0) v.all else v.near;
            const f = doc_bits[d * (nW + 1) + nW];
            sx += (if (part == 0) v.all else v.near) - (if (part == 0) f.all else f.near);
        }
        // per-document means for the standard errors
        var m1: f64 = 0;
        var m2: f64 = 0;
        var e1: f64 = 0;
        var e2: f64 = 0;
        var nd_used: f64 = 0;
        for (0..o.docs) |d| {
            const cnt: f64 = @floatFromInt(doc_counts[d][part]);
            if (cnt == 0) continue;
            const v = doc_bits[d * (nW + 1) + i];
            const f = doc_bits[d * (nW + 1) + nW];
            const x = (if (part == 0) v.all else v.near) / cnt;
            const y = x - (if (part == 0) f.all else f.near) / cnt;
            m1 += x;
            m2 += x * x;
            e1 += y;
            e2 += y * y;
            nd_used += 1;
        }
        const nd = @max(1, nd_used);
        m1 /= nd;
        e1 /= nd;
        aggs[i][part] = .{
            .mean = s / tot_n,
            .err = @sqrt(@max(0, m2 / nd - m1 * m1) / @max(1, nd - 1)),
            .excess = sx / tot_n,
            .excess_err = @sqrt(@max(0, e2 / nd - e1 * e1) / @max(1, nd - 1)),
        };
    };
    try log.print("exact BPB(W) of source '{s}' on {d} val docs of {d} B (model seed {d}, data seed {d}), every {d}. position\n", .{ o.preset_name, o.docs, N, o.model_seed, o.data_seed, o.stride });
    try log.print("{s:>8} {s:>10} {s:>9} {s:>10} {s:>9}   {s:>12} {s:>12} {s:>9}\n", .{ "W", "BPB(W)", "stderr", "excess", "+-", "near BPB(W)", "near excess", "+-" });
    for (0..nW + 1) |i| {
        const a = aggs[i];
        if (i < nW) try log.print("{d:>8}", .{o.contexts[i]}) else try log.print("{s:>8}", .{"full"});
        try log.print(" {d:>10.5} {d:>9.5} {d:>10.5} {d:>9.5}   {d:>12.5} {d:>12.5} {d:>9.5}\n", .{ a[0].mean, a[0].err, a[0].excess, a[0].excess_err, a[1].mean, a[1].excess, a[1].excess_err });
    }
    try log.print("near = first {d} bytes after a true regime start ({d:.1} % of scored positions)\n", .{ o.near, 100 * @as(f64, @floatFromInt(total_n[1])) / @as(f64, @floatFromInt(@max(1, total_n[0]))) });

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, o.out_dir);
    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/bpbw.json", .{o.out_dir});
    var f = try cwd.createFile(io, path, .{});
    defer f.close(io);
    var buf: [4096]u8 = undefined;
    var fw = f.writer(io, &buf);
    var j: Json = .{ .w = &fw.interface };
    try j.beginObject();
    try j.fieldStr("preset", o.preset_name);
    try j.fieldInt("model_seed", o.model_seed);
    try j.fieldInt("data_seed", o.data_seed);
    try j.fieldStr("split", "val");
    try j.fieldInt("docs", o.docs);
    try j.fieldInt("doc_len", N);
    try j.fieldInt("stride", o.stride);
    try j.fieldInt("near_bytes", o.near);
    try j.fieldInt("scored_positions", total_n[0]);
    try j.fieldInt("near_positions", total_n[1]);
    try j.key("contexts");
    try j.beginArray();
    for (o.contexts, 0..) |W, i| {
        try j.beginObject();
        try j.fieldInt("context", W);
        try j.fieldFloat("bpb", aggs[i][0].mean);
        try j.fieldFloat("stderr", aggs[i][0].err);
        try j.fieldFloat("excess", aggs[i][0].excess);
        try j.fieldFloat("excess_stderr", aggs[i][0].excess_err);
        try j.fieldFloat("near_bpb", aggs[i][1].mean);
        try j.fieldFloat("near_excess", aggs[i][1].excess);
        try j.fieldFloat("near_excess_stderr", aggs[i][1].excess_err);
        try j.endObject();
    }
    try j.endArray();
    try j.fieldFloat("full_bpb", aggs[nW][0].mean);
    try j.fieldFloat("full_stderr", aggs[nW][0].err);
    try j.fieldFloat("full_near_bpb", aggs[nW][1].mean);
    try j.endObject();
    try fw.interface.flush();
    try log.print("wrote {s}\n", .{path});
}

const testing = std.testing;
const Layout = forward.Layout;

test "unobserved steps keep probability one and windowed predictive matches brute force" {
    const gpa = testing.allocator;
    var src = try Source.build(gpa, .tiny, 2);
    defer src.deinit();
    var lay = try Layout.init(gpa, &src);
    defer lay.deinit();
    var a = try Forward.init(gpa, &lay);
    defer a.deinit();
    var b = try Forward.init(gpa, &lay);
    defer b.deinit();

    a.begin();
    for (0..10) |_| try testing.expectApproxEqAbs(@as(f64, 1), a.step(a.unobserved()), 1e-12);

    // Document over {a, b}; brute force sums the exact joint over every unobserved prefix.
    const doc = "abbabab";
    const N = doc.len;
    var exact_f32: [N]f32 = undefined;
    _ = a.run(doc, &exact_f32);
    for ([_]usize{ 1, 2, 3 }) |W| {
        var bits: [N]f64 = undefined;
        contextBits(&a, &b, doc, W, &exact_f32, &bits, 1);
        for (W + 1..N + 1) |k| {
            const s = k - W;
            const pre = s - 1; // number of unobserved bytes before the window
            var num: f64 = 0;
            var den: f64 = 0;
            var buf: [N]u8 = undefined;
            for (0..(@as(usize, 1) << @intCast(pre))) |code| {
                for (0..pre) |i| buf[i] = src.cfg.alphabet[(code >> @intCast(i)) & 1];
                @memcpy(buf[pre..k], doc[pre..k]);
                num += forward.bruteForceProb(&src, buf[0..k]);
                den += forward.bruteForceProb(&src, buf[0 .. k - 1]);
            }
            try testing.expectApproxEqRel(-@log2(num / den), bits[k - 1], 1e-10);
        }
    }
}

test "context covering the whole document reproduces the exact code length" {
    const gpa = testing.allocator;
    var src = try Source.build(gpa, .ambiguous, 1);
    defer src.deinit();
    var lay = try Layout.init(gpa, &src);
    defer lay.deinit();
    var a = try Forward.init(gpa, &lay);
    defer a.deinit();
    var b = try Forward.init(gpa, &lay);
    defer b.deinit();
    const Rng = @import("../core/rng.zig").Rng;
    const sampler = @import("sampler.zig");
    var bytes: [300]u8 = undefined;
    var labels: [300]sampler.Label = undefined;
    var rng = Rng.init(4);
    _ = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
    var exact: [300]f32 = undefined;
    const total = a.run(&bytes, &exact).bits;
    var bits: [300]f64 = undefined;
    contextBits(&a, &b, &bytes, 400, &exact, &bits, 1);
    var s: f64 = 0;
    for (bits) |x| s += x;
    try testing.expectApproxEqRel(total, s, 1e-5);
    // A shorter context can only lose information on average; per document it is usually worse.
    var bits8: [300]f64 = undefined;
    contextBits(&a, &b, &bytes, 8, &exact, &bits8, 1);
    var s8: f64 = 0;
    for (bits8) |x| s8 += x;
    try testing.expect(s8 > total);
}
