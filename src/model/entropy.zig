//! `ahlm-bench entropy --run FLAT [--rule abs|rise --rate R]`: an unsupervised segmentation
//! from a trained flat byte model (v0.2 Section 3.4, "entropy" warm start for M4).
//!
//! For every byte the flat model gives the predictive entropy H_t = H(b_t | b_<t) and the
//! surprisal S_t = -log2 p(b_t | b_<t) (bits). A segment end at byte j is placed where the
//! *next* byte is hard to predict:
//!   abs:  end_j = [H_{j+1} > theta]
//!   rise: end_j = [H_{j+1} - H_j > theta]   (entropy jumps; cf. BLT's monotonicity rule)
//! Both depend on b_0..b_j only, so the HPGM prior hazard and the posterior can represent them.
//!
//! Always: the validation split is scored against the true syllable / motif ends for a grid
//! of rates (theta = the matching quantile on val), for H (both rules) and, for reference, for
//! S. Writes runs/FLAT/val.entropy.f32 and val.surprisal.f32 (bits per byte).
//! With --rate R: theta is the val quantile giving R ends per byte under --rule; the ends of
//! train and val are written to runs/FLAT/{train,val}.ends (one u8 per byte, 1 = a segment ends
//! with this byte; the last byte of a document is always an end). `train --ends-from FLAT`
//! reads them.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const gpt = @import("gpt.zig");
const cfgmod = @import("config.zig");
const chunks = @import("chunks.zig");
const sampler = @import("../synth/sampler.zig");

pub const Rule = enum { abs, rise };

const Summary = struct {
    data_dir: []const u8,
    model: struct { arch: []const u8 = "flat", d_model: u32, n_layers: u32, n_heads: u32, d_ff: u32, seq_len: u32, context: std.json.Value, aux: ?@import("auxpred.zig").SummaryAux = null },
};

fn readFile(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) ![]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| {
        std.log.err("cannot read {s}: {s}", .{ path, @errorName(e) });
        return e;
    };
}

/// Per-byte entropy and surprisal (bits) of `bytes` (documents of length T) under the model.
fn score(gpa: std.mem.Allocator, model: *gpt.Model, bytes: []const u8, T: usize, ent: []f32, sur: ?[]f32, log: *Io.Writer) !void {
    const B = model.B;
    const N = B * T;
    const docs = bytes.len / T;
    const inputs = try gpa.alloc(i32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, N);
    defer gpa.free(targets);
    const hb = try gpa.alloc(f32, N);
    defer gpa.free(hb);
    const lb = try gpa.alloc(f32, N);
    defer gpa.free(lb);
    const inv_ln2: f32 = 1.0 / std.math.ln2;
    var doc: usize = 0;
    while (doc < docs) {
        const n = @min(B, docs - doc);
        for (0..B) |b| {
            const src = bytes[(doc + @min(b, n - 1)) * T ..][0..T];
            inputs[b * T] = @intCast(cfgmod.bos);
            for (0..T) |t| {
                targets[b * T + t] = src[t];
                if (t + 1 < T) inputs[b * T + t + 1] = src[t];
            }
        }
        try model.setBatch(inputs, targets);
        try model.forward(false);
        if (sur) |s| {
            try model.getLosses(lb);
            for (0..n * T) |i| s[doc * T + i] = lb[i] * inv_ln2;
        }
        // overwrite the per-byte losses with the entropy of each row
        try model.dev.launch(model.k.row_entropy, .{ @intCast((N * 32 + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, .{
            model.logits.ptr, model.loss_tok.ptr, @as(c_int, @intCast(N)), @as(c_int, @intCast(model.c.vocab_out)),
        });
        try model.dev.download(f32, hb, model.loss_tok);
        for (0..n * T) |i| ent[doc * T + i] = hb[i] * inv_ln2;
        doc += n;
        if (doc % (256 * B) == 0) {
            try log.print("  {d}/{d} docs\n", .{ doc, docs });
            try log.flush();
        }
    }
}

/// The boundary signal for "segment ends with byte j" (j < T - 1) under `rule`.
fn signal(x: []const f32, T: usize, i: usize, rule: Rule) f32 {
    const j = i % T;
    std.debug.assert(j + 1 < T);
    return switch (rule) {
        .abs => x[i + 1],
        .rise => x[i + 1] - x[i],
    };
}

/// Threshold so that a fraction `rate` of the free positions (all but each document's last
/// byte) exceeds it.
fn quantile(gpa: std.mem.Allocator, x: []const f32, T: usize, rule: Rule, rate: f64) !f32 {
    const docs = x.len / T;
    const v = try gpa.alloc(f32, docs * (T - 1));
    defer gpa.free(v);
    var n: usize = 0;
    for (0..x.len) |i| {
        if (i % T == T - 1) continue;
        v[n] = signal(x, T, i, rule);
        n += 1;
    }
    std.mem.sortUnstable(f32, v, {}, std.sort.asc(f32));
    const k: usize = @min(n - 1, @as(usize, @intFromFloat(@floor((1 - rate) * @as(f64, @floatFromInt(n))))));
    return v[k];
}

fn makeEnds(x: []const f32, T: usize, rule: Rule, theta: f32, ends: []u8) void {
    for (ends, 0..) |*e, i| e.* = if (i % T == T - 1) 1 else @intFromBool(signal(x, T, i, rule) > theta);
}

fn scoreEnds(gpa: std.mem.Allocator, ends: []const u8, labels: []const sampler.Label, T: usize) !chunks.Stats {
    var st: chunks.Stats = .{};
    const buf = try gpa.alloc(i32, T);
    defer gpa.free(buf);
    for (0..ends.len / T) |d| {
        for (buf, ends[d * T ..][0..T]) |*b, e| b.* = e;
        st.addEnds(buf, labels[d * T ..][0..T], 64);
    }
    return st;
}

pub fn run(gpa: std.mem.Allocator, io: Io, run_name: []const u8, rule: Rule, rate: ?f64, batch: usize, fp16: bool, log: *Io.Writer) !void {
    const sum_text = try readFile(gpa, io, "runs/{s}/summary.json", .{run_name});
    defer gpa.free(sum_text);
    const parsed = try std.json.parseFromSlice(Summary, gpa, sum_text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const m = parsed.value.model;
    if (!std.mem.eql(u8, m.arch, "flat")) {
        std.log.err("run {s} is not a flat run (arch {s})", .{ run_name, m.arch });
        return error.NotFlat;
    }
    var c: cfgmod.Config = .{ .d_model = m.d_model, .n_layers = m.n_layers, .n_heads = m.n_heads, .d_ff = m.d_ff, .seq_len = m.seq_len, .aux = try @import("auxpred.zig").SummaryAux.config(m.aux) };
    c.context = switch (m.context) {
        .integer => |w| @intCast(w),
        else => null,
    };
    try c.validate();
    const T: usize = c.seq_len;
    const data_dir = parsed.value.data_dir;

    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (fp16) try dev.setFp16Tc(true);
    var model = try gpt.Model.init(gpa, &dev, c, batch);
    defer model.deinit();
    {
        const params_raw = try readFile(gpa, io, "runs/{s}/params.bin", .{run_name});
        defer gpa.free(params_raw);
        if (params_raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
        const params = try gpa.alloc(f32, model.paramTotal());
        defer gpa.free(params);
        @memcpy(std.mem.sliceAsBytes(params), params_raw);
        try model.setParams(params);
    }

    // ---- validation: entropy, surprisal, sweep
    const val = try readFile(gpa, io, "{s}/val.bytes", .{data_dir});
    defer gpa.free(val);
    if (val.len % T != 0) return error.BadDataFile;
    var labels_opt: ?[]sampler.Label = null;
    defer if (labels_opt) |l| gpa.free(l);
    {
        var lbuf: [512]u8 = undefined;
        const lpath = try std.fmt.bufPrint(&lbuf, "{s}/val.labels", .{data_dir});
        if (Io.Dir.cwd().readFileAlloc(io, lpath, gpa, .unlimited)) |label_raw| {
            defer gpa.free(label_raw);
            if (label_raw.len != val.len * @sizeOf(sampler.Label)) return error.BadDataFile;
            const lab = try gpa.alloc(sampler.Label, val.len);
            @memcpy(std.mem.sliceAsBytes(lab), label_raw);
            labels_opt = lab;
        } else |_| {}
    }

    const ent = try gpa.alloc(f32, val.len);
    defer gpa.free(ent);
    const sur = try gpa.alloc(f32, val.len);
    defer gpa.free(sur);
    try score(gpa, &model, val, T, ent, sur, log);
    var dbuf: [512]u8 = undefined;
    var dir = try Io.Dir.cwd().openDir(io, try std.fmt.bufPrint(&dbuf, "runs/{s}", .{run_name}), .{});
    defer dir.close(io);
    try dir.writeFile(io, .{ .sub_path = "val.entropy.f32", .data = std.mem.sliceAsBytes(ent) });
    try dir.writeFile(io, .{ .sub_path = "val.surprisal.f32", .data = std.mem.sliceAsBytes(sur) });
    {
        var hs: f64 = 0;
        var ss: f64 = 0;
        for (ent, sur) |h, s| {
            hs += h;
            ss += s;
        }
        const nb: f64 = @floatFromInt(val.len);
        try log.print("run {s}: val mean entropy {d:.4} bits, mean surprisal (BPB) {d:.4}\n\n", .{ run_name, hs / nb, ss / nb });
    }

    const ends = try gpa.alloc(u8, val.len);
    defer gpa.free(ends);
    if (labels_opt) |labels| {
        const rates = [_]f64{ 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50 };
        const Sig = struct { name: []const u8, x: []const f32, rule: Rule };
        const sigs = [_]Sig{
            .{ .name = "entropy, abs", .x = ent, .rule = .abs },
            .{ .name = "entropy, rise", .x = ent, .rule = .rise },
            .{ .name = "surprisal, abs", .x = sur, .rule = .abs },
        };
        try log.print("{s:<16} {s:>6} {s:>8} {s:>9} {s:>9} {s:>9} {s:>9}  motif F1 at offset -2..+2\n", .{ "signal", "rate", "theta", "motif F1", "chance", "motif P", "syl F1" });
        for (sigs) |sg| {
            for (rates) |r| {
                const th = try quantile(gpa, sg.x, T, sg.rule, r);
                makeEnds(sg.x, T, sg.rule, th, ends);
                const st = try scoreEnds(gpa, ends, labels, T);
                const c0 = st.counts[1][chunks.max_offset];
                try log.print("{s:<16} {d:>6.3} {d:>8.3} {d:>9.4} {d:>9.4} {d:>9.4} {d:>9.4} ", .{
                    sg.name, @as(f64, @floatFromInt(st.predicted)) / @as(f64, @floatFromInt(st.positions)), th, c0.f1(), st.chanceF1(1), c0.precision(), st.counts[0][chunks.max_offset].f1(),
                });
                for (st.counts[1]) |cc| try log.print(" {d:.3}", .{cc.f1()});
                try log.writeAll("\n");
            }
            try log.flush();
        }
    }

    const r = rate orelse return;
    const th = try quantile(gpa, ent, T, rule, r);
    makeEnds(ent, T, rule, th, ends);
    try dir.writeFile(io, .{ .sub_path = "val.ends", .data = ends });
    if (labels_opt) |labels| {
        const st = try scoreEnds(gpa, ends, labels, T);
        try log.print("\nrule {s}, rate {d:.3}: theta {d:.4} bits; val motif F1 {d:.4} (chance {d:.4}); wrote runs/{s}/val.ends\n", .{
            @tagName(rule), r, th, st.counts[1][chunks.max_offset].f1(), st.chanceF1(1), run_name,
        });
    } else {
        var vcnt: usize = 0;
        for (ends) |e| vcnt += e;
        try log.print("\nrule {s}, rate {d:.3}: theta {d:.4} bits; val {d:.4} ends/B; wrote runs/{s}/val.ends\n", .{
            @tagName(rule), r, th, @as(f64, @floatFromInt(vcnt)) / @as(f64, @floatFromInt(val.len)), run_name,
        });
    }
    try log.flush();

    const train = try readFile(gpa, io, "{s}/train.bytes", .{data_dir});
    defer gpa.free(train);
    if (train.len % T != 0) return error.BadDataFile;
    const tent = try gpa.alloc(f32, train.len);
    defer gpa.free(tent);
    try score(gpa, &model, train, T, tent, null, log);
    const tends = try gpa.alloc(u8, train.len);
    defer gpa.free(tends);
    makeEnds(tent, T, rule, th, tends);
    try dir.writeFile(io, .{ .sub_path = "train.ends", .data = tends });
    var cnt: usize = 0;
    for (tends) |e| cnt += e;
    try log.print("train: {d:.4} ends per byte; wrote runs/{s}/train.ends\n", .{ @as(f64, @floatFromInt(cnt)) / @as(f64, @floatFromInt(train.len)), run_name });
}
