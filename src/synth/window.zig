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
//! Cost: N * (W + 1) forward steps per document.

const std = @import("std");
const forward = @import("forward.zig");
const Forward = forward.Forward;
const Source = @import("source.zig").Source;

/// Fill `bits[k-1] = -log2 p_W(b_k | context)` for k = 1..N. `exact_bits` must hold the exact
/// prefix code lengths of the same document (from Forward.run). Uses two workspaces.
pub fn contextBits(prior: *Forward, work: *Forward, bytes: []const u8, W: usize, exact_bits: []const f32, bits: []f64) void {
    const src = prior.lay.src;
    const N = bytes.len;
    for (0..@min(W, N)) |i| bits[i] = exact_bits[i];
    if (W >= N) return;
    const unobs = prior.unobserved();
    prior.begin();
    // k = W+1 .. N, window start s = k - W; prior state at time s-1.
    for (W + 1..N + 1) |k| {
        const s = k - W;
        if (s > 1) _ = prior.step(unobs); // advance prior to time s-1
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
};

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
    // per document: exact bits and bits for every context
    const doc_bits = try gpa.alloc(f64, o.docs * (nW + 1));
    defer gpa.free(doc_bits);
    if (N % 8 != 0) return error.DocLenMustBeMultipleOf8;
    const scratch = try gpa.alignedAlloc(u8, .@"8", nt * N * (1 + @sizeOf(sampler.Label) + @sizeOf(f32) + @sizeOf(f64)));
    defer gpa.free(scratch);

    const Ctx = struct {
        o: *const ReportOptions,
        src: *const Source,
        ws: []Forward,
        doc_bits: []f64,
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
            row[c.o.contexts.len] = c.ws[2 * w].run(bytes, exact).bits;
            for (c.o.contexts, 0..) |W, i| {
                contextBits(&c.ws[2 * w], &c.ws[2 * w + 1], bytes, W, exact, bits);
                var s: f64 = 0;
                for (bits) |x| s += x;
                row[i] = s;
            }
        }
    };
    const ctx: Ctx = .{ .o = &o, .src = &src, .ws = ws, .doc_bits = doc_bits, .scratch = scratch };
    try parallel.forEach(nt, o.docs, &ctx, Ctx.run);

    // aggregate: mean BPB and standard error over documents
    const nd: f64 = @floatFromInt(o.docs);
    const nf: f64 = @floatFromInt(N);
    var means = try gpa.alloc(f64, nW + 1);
    defer gpa.free(means);
    var errs = try gpa.alloc(f64, nW + 1);
    defer gpa.free(errs);
    for (0..nW + 1) |i| {
        var s: f64 = 0;
        var s2: f64 = 0;
        for (0..o.docs) |d| {
            const v = doc_bits[d * (nW + 1) + i] / nf;
            s += v;
            s2 += v * v;
        }
        means[i] = s / nd;
        errs[i] = @sqrt(@max(0, s2 / nd - means[i] * means[i]) / @max(1, nd - 1));
    }
    try log.print("exact BPB(W) of source '{s}' on {d} val docs of {d} B (model seed {d}, data seed {d})\n", .{ o.preset_name, o.docs, N, o.model_seed, o.data_seed });
    try log.print("{s:>8} {s:>10} {s:>10} {s:>14}\n", .{ "W", "BPB(W)", "stderr", "excess vs full" });
    for (o.contexts, 0..) |W, i| try log.print("{d:>8} {d:>10.5} {d:>10.5} {d:>14.5}\n", .{ W, means[i], errs[i], means[i] - means[nW] });
    try log.print("{s:>8} {d:>10.5} {d:>10.5}\n", .{ "full", means[nW], errs[nW] });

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
    try j.key("contexts");
    try j.beginArray();
    for (o.contexts, 0..) |W, i| {
        try j.beginObject();
        try j.fieldInt("context", W);
        try j.fieldFloat("bpb", means[i]);
        try j.fieldFloat("stderr", errs[i]);
        try j.endObject();
    }
    try j.endArray();
    try j.fieldFloat("full_bpb", means[nW]);
    try j.fieldFloat("full_stderr", errs[nW]);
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
        contextBits(&a, &b, doc, W, &exact_f32, &bits);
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
    contextBits(&a, &b, &bytes, 400, &exact, &bits);
    var s: f64 = 0;
    for (bits) |x| s += x;
    try testing.expectApproxEqRel(total, s, 1e-5);
    // A shorter context can only lose information on average; per document it is usually worse.
    var bits8: [300]f64 = undefined;
    contextBits(&a, &b, &bytes, 8, &exact, &bits8);
    var s8: f64 = 0;
    for (bits8) |x| s8 += x;
    try testing.expect(s8 > total);
}
