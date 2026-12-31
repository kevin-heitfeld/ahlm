//! Boundary analysis of a trained B-det run (E2): do the learned chunk boundaries line up with
//! the source's true syllable / motif / regime boundaries?
//!
//! `ahlm-bench chunks --run NAME` loads runs/NAME (summary.json + params.bin), runs the model
//! on the validation split and compares its chunk starts with the ground-truth labels.
//!
//! Alignment: inputs are [BOS, b_0..b_{T-2}], so a chunk starting at input position t begins
//! with byte b_{t-1}; the previous chunk therefore ends with byte b_{t-2}. The predicted
//! "segment ends with byte j" flag is bnd[j + 2], for j = 0..T-3 (the forced start at t = 0
//! and the document start at t = 1 carry no information). Labels mark complete segments only.
//!
//! Besides offset 0 the F1 is reported for label offsets -2..+2 (prediction at j compared with
//! the label at j + offset) to expose a systematic shift. The chance baseline is the F1 of
//! random boundaries at the same rate: 2πq / (π + q) for true rate π and predicted rate q.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const bdet = @import("bdet.zig");
const bc = @import("bdet_config.zig");
const cfgmod = @import("config.zig");
const sampler = @import("../synth/sampler.zig");
const Json = @import("../core/json.zig").Writer;

pub const n_levels = 3;
pub const max_offset = 2;
pub const n_offsets = 2 * max_offset + 1;
pub const level_names = [n_levels][]const u8{ "syllable", "motif", "regime" };
const level_flags = [n_levels]u8{ sampler.flag_end_l1, sampler.flag_end_l2, sampler.flag_end_l3 };

pub const Counts = struct {
    tp: u64 = 0,
    fp: u64 = 0,
    fn_: u64 = 0,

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

pub const Stats = struct {
    /// counts[level][offset + max_offset]
    counts: [n_levels][n_offsets]Counts = @splat(@splat(.{})),
    /// Positions scored at offset 0, predicted boundaries and true boundaries per level there.
    positions: u64 = 0,
    predicted: u64 = 0,
    true_ends: [n_levels]u64 = @splat(0),
    /// Chunk-length histogram (index = length, capped at the last bin) and forced chunks.
    chunk_len: [65]u64 = @splat(0),
    chunks: u64 = 0,
    forced: u64 = 0,

    /// Add one document: `bnd` is the model's chunk-start mask over input positions (length T),
    /// `labels` the ground truth of the document's bytes (length T).
    pub fn addDoc(s: *Stats, bnd: []const i32, labels: []const sampler.Label, n_max: u32) void {
        const T = bnd.len;
        std.debug.assert(labels.len == T and T >= 3);
        for (0..T - 2) |j| {
            if (labels[j].flags & sampler.flag_header != 0) continue; // doclex header: no boundaries to find
            const pred = bnd[j + 2] != 0;
            s.positions += 1;
            if (pred) s.predicted += 1;
            for (0..n_levels) |l| {
                if (labels[j].flags & level_flags[l] != 0) s.true_ends[l] += 1;
                for (0..n_offsets) |oi| {
                    const jj = @as(isize, @intCast(j)) + @as(isize, @intCast(oi)) - max_offset;
                    if (jj < 0 or jj >= T - 2) continue;
                    if (labels[@intCast(jj)].flags & sampler.flag_header != 0) continue;
                    const truth = labels[@intCast(jj)].flags & level_flags[l] != 0;
                    const c = &s.counts[l][oi];
                    if (pred and truth) c.tp += 1 else if (pred) c.fp += 1 else if (truth) c.fn_ += 1;
                }
            }
        }
        // chunk lengths (over input positions)
        var len: usize = 0;
        for (bnd, 0..) |x, t| {
            if (x != 0 and t > 0) s.closeChunk(len, n_max);
            if (x != 0) len = 0;
            len += 1;
        }
        s.closeChunk(len, n_max);
    }

    /// Add one document given segment-end flags directly (HPGM convention): `ends[j] != 0`
    /// means a segment ends with byte j. The last byte (a forced end) is not scored.
    pub fn addEnds(s: *Stats, ends: []const i32, labels: []const sampler.Label, n_max: u32) void {
        const T = ends.len;
        std.debug.assert(labels.len == T and T >= 2);
        for (0..T - 1) |j| {
            if (labels[j].flags & sampler.flag_header != 0) continue; // doclex header
            const pred = ends[j] != 0;
            s.positions += 1;
            if (pred) s.predicted += 1;
            for (0..n_levels) |l| {
                if (labels[j].flags & level_flags[l] != 0) s.true_ends[l] += 1;
                for (0..n_offsets) |oi| {
                    const jj = @as(isize, @intCast(j)) + @as(isize, @intCast(oi)) - max_offset;
                    if (jj < 0 or jj >= T - 1) continue;
                    if (labels[@intCast(jj)].flags & sampler.flag_header != 0) continue;
                    const truth = labels[@intCast(jj)].flags & level_flags[l] != 0;
                    const c = &s.counts[l][oi];
                    if (pred and truth) c.tp += 1 else if (pred) c.fp += 1 else if (truth) c.fn_ += 1;
                }
            }
        }
        var len: usize = 0;
        for (ends, 0..) |x, t| {
            len += 1;
            if (x != 0 or t == T - 1) {
                s.closeChunk(len, n_max);
                len = 0;
            }
        }
    }

    /// Record chunk lengths and predicted boundary rate without ground-truth labels (natural text).
    pub fn addDocNoLabels(s: *Stats, bnd: []const i32, n_max: u32) void {
        const T = bnd.len;
        std.debug.assert(T >= 3);
        for (0..T - 2) |j| {
            s.positions += 1;
            if (bnd[j + 2] != 0) s.predicted += 1;
        }
        var len: usize = 0;
        for (bnd, 0..) |x, t| {
            if (x != 0 and t > 0) s.closeChunk(len, n_max);
            if (x != 0) len = 0;
            len += 1;
        }
        s.closeChunk(len, n_max);
    }

    /// Record segment lengths and predicted boundary rate from HPGM ends without labels (natural text).
    pub fn addEndsNoLabels(s: *Stats, ends: []const i32, n_max: u32) void {
        const T = ends.len;
        std.debug.assert(T >= 2);
        for (0..T - 1) |j| {
            s.positions += 1;
            if (ends[j] != 0) s.predicted += 1;
        }
        var len: usize = 0;
        for (ends, 0..) |x, t| {
            len += 1;
            if (x != 0 or t == T - 1) {
                s.closeChunk(len, n_max);
                len = 0;
            }
        }
    }

    fn closeChunk(s: *Stats, len: usize, n_max: u32) void {
        s.chunks += 1;
        s.chunk_len[@min(len, s.chunk_len.len - 1)] += 1;
        if (len >= n_max) s.forced += 1;
    }

    /// F1 of random boundaries at the predicted rate.
    pub fn chanceF1(s: *const Stats, level: usize) f64 {
        const n: f64 = @floatFromInt(s.positions);
        const pi = @as(f64, @floatFromInt(s.true_ends[level])) / n;
        const q = @as(f64, @floatFromInt(s.predicted)) / n;
        return 2 * pi * q / (pi + q);
    }
};

const RunSummary = struct {
    data_dir: []const u8,
    model: struct {
        arch: []const u8,
        d_model: u32,
        enc_layers: u32 = 0,
        enc2_layers: u32 = 0,
        main_layers: u32 = 0,
        dec2_layers: u32 = 0,
        dec_layers: u32 = 0,
        n_heads: u32,
        d_ff: u32,
        seq_len: u32,
        enc_window: u32 = 0,
        mid_window: u32 = 31,
        dec2_window: u32 = 0,
        dec_window: u32 = 0,
        n_max: u32 = 0,
        n_max2: u32 = 16,
        target_ratio: f32 = 0,
        target_ratio2: f32 = 4,
        ratio_weight: f32 = 0,
        ratio_weight2: f32 = 0.03,
        pool_main: bool = false,
        pool_gate: bool = false,
        l1_cls: bool = false,
        l2_route_k: u32 = 0,
        l2_route_l1: bool = false,
        aux: ?@import("auxpred.zig").SummaryAux = null,
        mem: ?@import("fastmem.zig").SummaryMem = null,
        moe: ?@import("slowmoe.zig").SummaryMoe = null,
    },
    result: struct { val_bpb: f64 },
};

fn readFile(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) ![]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| {
        std.log.err("cannot read {s}: {s}", .{ path, @errorName(e) });
        return e;
    };
}

/// Oracle F1 at threshold 0.5 per level from the benchmark package (val split), if present.
fn oracleF1(gpa: std.mem.Allocator, text: []const u8) ![n_levels]f64 {
    var res: [n_levels]f64 = @splat(std.math.nan(f64));
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    const splits = parsed.value.object.get("splits") orelse return res;
    const val = splits.object.get("val") orelse return res;
    const ob = val.object.get("oracle_boundaries") orelse return res;
    for (ob.array.items, 0..) |item, l| {
        if (l >= n_levels) break;
        if (item.object.get("f1_at_0_5")) |v| res[l] = switch (v) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => std.math.nan(f64),
        };
    }
    return res;
}

pub fn run(gpa: std.mem.Allocator, io: Io, run_name: []const u8, batch: usize, fp16: bool, log: *Io.Writer) !void {
    const sum_text = try readFile(gpa, io, "runs/{s}/summary.json", .{run_name});
    defer gpa.free(sum_text);
    const parsed = try std.json.parseFromSlice(RunSummary, gpa, sum_text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const rs = parsed.value;
    if (!std.mem.eql(u8, rs.model.arch, "bdet")) {
        std.log.err("run {s} is not a B-det run (arch {s})", .{ run_name, rs.model.arch });
        return error.NotBdet;
    }
    const m = rs.model;
    const c: bc.BdetConfig = .{
        .d_model = m.d_model,
        .n_heads = m.n_heads,
        .d_ff = m.d_ff,
        .enc_layers = m.enc_layers,
        .enc2_layers = m.enc2_layers,
        .main_layers = m.main_layers,
        .dec2_layers = m.dec2_layers,
        .dec_layers = m.dec_layers,
        .enc_window = m.enc_window,
        .mid_window = m.mid_window,
        .dec2_window = m.dec2_window,
        .dec_window = m.dec_window,
        .n_max = m.n_max,
        .n_max2 = m.n_max2,
        .target_ratio = m.target_ratio,
        .target_ratio2 = m.target_ratio2,
        .ratio_weight = m.ratio_weight,
        .ratio_weight2 = m.ratio_weight2,
        .pool_main = m.pool_main,
        .pool_gate = m.pool_gate,
        .l1_cls = m.l1_cls,
        .l2_route_k = m.l2_route_k,
        .l2_route_l1 = m.l2_route_l1,
        .seq_len = m.seq_len,
        .aux = try @import("auxpred.zig").SummaryAux.config(m.aux),
        .mem = @import("fastmem.zig").SummaryMem.toConfig(m.mem),
        .moe = @import("slowmoe.zig").SummaryMoe.toConfig(m.moe),
    };
    try c.validate();
    const T: usize = c.seq_len;

    const bytes = try readFile(gpa, io, "{s}/val.bytes", .{rs.data_dir});
    defer gpa.free(bytes);
    if (bytes.len % T != 0) return error.BadDataFile;
    const docs = bytes.len / T;
    var labels_opt: ?[]sampler.Label = null;
    defer if (labels_opt) |l| gpa.free(l);
    {
        var lbuf: [512]u8 = undefined;
        const lpath = try std.fmt.bufPrint(&lbuf, "{s}/val.labels", .{rs.data_dir});
        if (Io.Dir.cwd().readFileAlloc(io, lpath, gpa, .unlimited)) |label_raw| {
            defer gpa.free(label_raw);
            if (label_raw.len != bytes.len * @sizeOf(sampler.Label)) return error.BadDataFile;
            const lab = try gpa.alloc(sampler.Label, bytes.len);
            @memcpy(std.mem.sliceAsBytes(lab), label_raw);
            labels_opt = lab;
        } else |_| {}
    }
    const bench_text = try readFile(gpa, io, "{s}/summary.json", .{rs.data_dir});
    defer gpa.free(bench_text);
    const oracle = try oracleF1(gpa, bench_text);

    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (fp16) try dev.setFp16Tc(true);
    var model = try bdet.Model.init(gpa, &dev, c, batch);
    defer model.deinit();
    const params_raw = try readFile(gpa, io, "runs/{s}/params.bin", .{run_name});
    defer gpa.free(params_raw);
    if (params_raw.len != model.paramTotal() * @sizeOf(f32)) {
        std.log.err("params.bin has {d} bytes, the configuration needs {d}", .{ params_raw.len, model.paramTotal() * 4 });
        return error.ParamMismatch;
    }
    const params = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(params);
    @memcpy(std.mem.sliceAsBytes(params), params_raw);
    try model.setParams(params);

    const B = batch;
    const inputs = try gpa.alloc(i32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, B * T);
    defer gpa.free(targets);
    const losses = try gpa.alloc(f32, B * T);
    defer gpa.free(losses);
    const bnd = try gpa.alloc(i32, B * T);
    defer gpa.free(bnd);
    const has_l2 = c.hasLevel2();
    const cstart1: []i32 = if (has_l2) try gpa.alloc(i32, B * T) else &.{};
    defer if (has_l2) gpa.free(cstart1);
    const cstart2: []i32 = if (has_l2) try gpa.alloc(i32, B * T) else &.{};
    defer if (has_l2) gpa.free(cstart2);
    const bnd2_bytes: []i32 = if (has_l2) try gpa.alloc(i32, T) else &.{};
    defer if (has_l2) gpa.free(bnd2_bytes);

    var st: Stats = .{};
    var st2: Stats = .{};
    var bits: f64 = 0;
    var doc: usize = 0;
    while (doc < docs) {
        const n = @min(B, docs - doc);
        for (0..B) |b| {
            const d = doc + @min(b, n - 1); // pad a short last batch by repetition
            const src = bytes[d * T ..][0..T];
            inputs[b * T] = @intCast(cfgmod.bos);
            for (0..T) |t| {
                targets[b * T + t] = src[t];
                if (t + 1 < T) inputs[b * T + t + 1] = src[t];
            }
        }
        if (c.mem.enabled()) {
            try model.resetMem();
            model.setMemMode(B, T, true);
        }
        try model.setBatch(inputs, targets);
        try model.forward(false);
        try model.getLosses(losses);
        try dev.download(i32, bnd, model.bnd);
        if (has_l2) {
            try dev.download(i32, cstart1, model.cstart);
            try dev.download(i32, cstart2[0 .. B * model.Tc], model.cstart2.slice(0, B * model.Tc));
        }
        for (0..n) |b| {
            for (losses[b * T ..][0..T]) |x| bits += x;
            if (labels_opt) |labels| {
                const lab = labels[(doc + b) * T ..][0..T];
                st.addDoc(bnd[b * T ..][0..T], lab, c.n_max);
                if (has_l2) {
                    @memset(bnd2_bytes, 0);
                    const k2: usize = @intCast(model.host_counts2[b]);
                    for (0..k2) |m2| {
                        const c1_idx: usize = @intCast(cstart2[b * model.Tc + m2]);
                        const byte_pos: usize = @intCast(cstart1[b * T + c1_idx]);
                        bnd2_bytes[byte_pos] = 1;
                    }
                    st2.addDoc(bnd2_bytes, lab, c.n_max * c.n_max2);
                }
            } else {
                st.addDocNoLabels(bnd[b * T ..][0..T], c.n_max);
                if (has_l2) {
                    @memset(bnd2_bytes, 0);
                    const k2: usize = @intCast(model.host_counts2[b]);
                    for (0..k2) |m2| {
                        const c1_idx: usize = @intCast(cstart2[b * model.Tc + m2]);
                        const byte_pos: usize = @intCast(cstart1[b * T + c1_idx]);
                        bnd2_bytes[byte_pos] = 1;
                    }
                    st2.addDocNoLabels(bnd2_bytes, c.n_max * c.n_max2);
                }
            }
        }
        doc += n;
    }
    const val_bpb = bits / (@as(f64, @floatFromInt(docs * T)) * std.math.ln2);

    // ---- report ----
    const npos: f64 = @floatFromInt(st.positions);
    try log.print("run {s}: {d} val docs, val BPB {d:.4} (summary.json: {d:.4})\n", .{ run_name, docs, val_bpb, rs.result.val_bpb });
    try log.print("chunks (L1): {d:.3} bytes/chunk, {d:.2}% forced by n_max={d}\n", .{
        @as(f64, @floatFromInt(docs * T)) / @as(f64, @floatFromInt(st.chunks)), 100 * @as(f64, @floatFromInt(st.forced)) / @as(f64, @floatFromInt(st.chunks)), c.n_max,
    });
    try log.print("predicted boundary rate {d:.4} (1 per {d:.2} bytes)\n\n", .{ @as(f64, @floatFromInt(st.predicted)) / npos, npos / @as(f64, @floatFromInt(st.predicted)) });
    try log.print("{s:<9} {s:>9} {s:>7} {s:>7} {s:>7} {s:>7} {s:>7}   F1 at label offset -2..+2\n", .{ "level", "true rate", "P", "R", "F1", "chance", "oracle" });
    for (0..n_levels) |l| {
        const c0 = st.counts[l][max_offset];
        try log.print("{s:<9} {d:>9.4} {d:>7.4} {d:>7.4} {d:>7.4} {d:>7.4} {d:>7.4}  ", .{
            level_names[l], @as(f64, @floatFromInt(st.true_ends[l])) / npos, c0.precision(), c0.recall(), c0.f1(), st.chanceF1(l), oracle[l],
        });
        for (st.counts[l]) |cc| try log.print(" {d:.3}", .{cc.f1()});
        try log.writeAll("\n");
    }
    if (has_l2) {
        const npos2: f64 = @floatFromInt(st2.positions);
        try log.print("\nchunks (L2): {d:.3} bytes/chunk2 ({d:.3} L1-chunks/chunk2)\n", .{
            @as(f64, @floatFromInt(docs * T)) / @as(f64, @floatFromInt(st2.chunks)),
            @as(f64, @floatFromInt(st.chunks)) / @as(f64, @floatFromInt(st2.chunks)),
        });
        try log.print("predicted L2 boundary rate {d:.4} (1 per {d:.2} bytes)\n", .{ @as(f64, @floatFromInt(st2.predicted)) / npos2, npos2 / @as(f64, @floatFromInt(@max(1, st2.predicted))) });
        try log.print("{s:<9} {s:>9} {s:>7} {s:>7} {s:>7} {s:>7} {s:>7}   F1 at label offset -2..+2\n", .{ "level", "true rate", "P", "R", "F1", "chance", "oracle" });
        for (0..n_levels) |l| {
            const c0 = st2.counts[l][max_offset];
            try log.print("{s:<9} {d:>9.4} {d:>7.4} {d:>7.4} {d:>7.4} {d:>7.4} {d:>7.4}  ", .{
                level_names[l], @as(f64, @floatFromInt(st2.true_ends[l])) / npos2, c0.precision(), c0.recall(), c0.f1(), st2.chanceF1(l), oracle[l],
            });
            for (st2.counts[l]) |cc| try log.print(" {d:.3}", .{cc.f1()});
            try log.writeAll("\n");
        }
    }
    try log.writeAll("(oracle = exact posterior with the whole document, threshold 0.5; the model is causal)\n");
    try log.writeAll("chunk lengths:");
    for (st.chunk_len, 0..) |x, len| if (x > 0) try log.print(" {d}:{d:.1}%", .{ len, 100 * @as(f64, @floatFromInt(x)) / @as(f64, @floatFromInt(st.chunks)) });
    try log.writeAll("\n");

    // ---- chunks.json ----
    var dbuf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dbuf, "runs/{s}", .{run_name});
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var f = try dir.createFile(io, "chunks.json", .{});
    defer f.close(io);
    var fbuf: [8192]u8 = undefined;
    var fw = f.writer(io, &fbuf);
    var j: Json = .{ .w = &fw.interface };
    try j.beginObject();
    try j.fieldStr("run", run_name);
    try j.fieldInt("val_docs", docs);
    try j.fieldFloat("val_bpb", val_bpb);
    try j.fieldFloat("bytes_per_chunk", @as(f64, @floatFromInt(docs * T)) / @as(f64, @floatFromInt(st.chunks)));
    try j.fieldFloat("forced_fraction", @as(f64, @floatFromInt(st.forced)) / @as(f64, @floatFromInt(st.chunks)));
    try j.fieldFloat("predicted_rate", @as(f64, @floatFromInt(st.predicted)) / npos);
    try j.key("levels");
    try j.beginArray();
    for (0..n_levels) |l| {
        const c0 = st.counts[l][max_offset];
        try j.beginObject();
        try j.fieldStr("name", level_names[l]);
        try j.fieldFloat("true_rate", @as(f64, @floatFromInt(st.true_ends[l])) / npos);
        try j.fieldFloat("precision", c0.precision());
        try j.fieldFloat("recall", c0.recall());
        try j.fieldFloat("f1", c0.f1());
        try j.fieldFloat("chance_f1", st.chanceF1(l));
        try j.fieldFloat("oracle_f1", oracle[l]);
        var by_off: [n_offsets]f64 = undefined;
        for (st.counts[l], 0..) |cc, oi| by_off[oi] = cc.f1();
        try j.key("f1_by_offset");
        try j.floatArray(&by_off);
        try j.endObject();
    }
    try j.endArray();
    var hist: [65]u64 = st.chunk_len;
    try j.key("chunk_len_hist");
    try j.intArray(&hist);
    if (has_l2) {
        const npos2: f64 = @floatFromInt(st2.positions);
        try j.key("level2");
        try j.beginObject();
        try j.fieldFloat("bytes_per_chunk2", @as(f64, @floatFromInt(docs * T)) / @as(f64, @floatFromInt(st2.chunks)));
        try j.fieldFloat("chunks1_per_chunk2", @as(f64, @floatFromInt(st.chunks)) / @as(f64, @floatFromInt(st2.chunks)));
        try j.fieldFloat("predicted_rate", @as(f64, @floatFromInt(st2.predicted)) / npos2);
        try j.key("levels");
        try j.beginArray();
        for (0..n_levels) |l| {
            const c0 = st2.counts[l][max_offset];
            try j.beginObject();
            try j.fieldStr("name", level_names[l]);
            try j.fieldFloat("true_rate", @as(f64, @floatFromInt(st2.true_ends[l])) / npos2);
            try j.fieldFloat("precision", c0.precision());
            try j.fieldFloat("recall", c0.recall());
            try j.fieldFloat("f1", c0.f1());
            try j.fieldFloat("chance_f1", st2.chanceF1(l));
            try j.fieldFloat("oracle_f1", oracle[l]);
            var by_off2: [n_offsets]f64 = undefined;
            for (st2.counts[l], 0..) |cc, oi| by_off2[oi] = cc.f1();
            try j.key("f1_by_offset");
            try j.floatArray(&by_off2);
            try j.endObject();
        }
        try j.endArray();
        try j.endObject();
    }
    try j.endObject();
    try fw.interface.writeAll("\n");
    try fw.interface.flush();
}

test "boundary stats from segment ends (HPGM convention)" {
    const T = 8;
    var labels: [T]sampler.Label = @splat(.{ .syllable = 0, .motif = 0, .regime = 0, .flags = 0 });
    labels[2].flags = sampler.flag_end_l2;
    labels[5].flags = sampler.flag_end_l2;
    var ends: [T]i32 = @splat(0);
    ends[2] = 1; // hit
    ends[4] = 1; // one byte early
    ends[7] = 1; // last byte: not scored
    var s: Stats = .{};
    s.addEnds(&ends, &labels, 16);
    const c0 = s.counts[1][max_offset];
    try std.testing.expectEqual(@as(u64, 1), c0.tp);
    try std.testing.expectEqual(@as(u64, 1), c0.fp);
    try std.testing.expectEqual(@as(u64, 1), c0.fn_);
    try std.testing.expectEqual(@as(u64, 1), s.counts[1][max_offset + 1].tp); // byte 4 vs label 5
    try std.testing.expectEqual(@as(u64, 7), s.positions);
    try std.testing.expectEqual(@as(u64, 2), s.predicted);
    try std.testing.expectEqual(@as(u64, 3), s.chunks); // lengths 3, 2, 3
    try std.testing.expectEqual(@as(u64, 2), s.chunk_len[3]);
}

test "boundary stats: alignment, offsets and chance baseline" {
    const T = 10;
    var labels: [T]sampler.Label = @splat(.{ .syllable = 0, .motif = 0, .regime = 0, .flags = 0 });
    // true motif ends at bytes 2 and 5
    labels[2].flags = sampler.flag_end_l2;
    labels[5].flags = sampler.flag_end_l2;
    // model starts chunks at input positions 0, 4 (byte 3 starts a chunk -> byte 2 ends one)
    // and 6 (byte 4 ends one: off by one from the true end at 5)
    var bnd: [T]i32 = @splat(0);
    bnd[0] = 1;
    bnd[4] = 1;
    bnd[6] = 1;
    var s: Stats = .{};
    s.addDoc(&bnd, &labels, 16);
    const c0 = s.counts[1][max_offset];
    try std.testing.expectEqual(@as(u64, 1), c0.tp);
    try std.testing.expectEqual(@as(u64, 1), c0.fp);
    try std.testing.expectEqual(@as(u64, 1), c0.fn_);
    // offset +1: prediction at byte j vs label at j+1 -> byte 4 matches label 5, byte 2 vs 3 misses
    const c1 = s.counts[1][max_offset + 1];
    try std.testing.expectEqual(@as(u64, 1), c1.tp);
    try std.testing.expectEqual(@as(u64, 8), s.positions);
    try std.testing.expectEqual(@as(u64, 2), s.predicted);
    try std.testing.expectEqual(@as(u64, 3), s.chunks);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), s.chanceF1(1), 1e-12);
}
