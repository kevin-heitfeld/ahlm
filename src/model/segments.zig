//! Evaluation of trained HPGM runs (M4).
//!
//! `ahlm-bench segments --run NAME`: do the learned segment ends line up with the source's
//! true syllable / motif / regime ends? Two boundary predictors are scored on the validation
//! split, both with zero noise:
//!   - posterior: the greedy thresholded segmentation m_t = [q(m_t = 1) > 1/2] (q sees the
//!     bytes up to t + lookahead, so its bound is the fixed-lag oracle at lag = lookahead);
//!   - prior hazard: [lambda_t > 1/2] along that segmentation (teacher-forced; it sees bytes up
//!     to t, so its bound is the lag-0 oracle). Forced ends count as predicted ends for both.
//! A segment end m_t refers directly to byte t (no offset, unlike B-det's chunk starts). The
//! last byte of a document (forced) is not scored. Writes runs/NAME/segments.json.
//!
//! `ahlm-bench iwae --run NAME --samples K`: importance-weighted bounds (v0.2 Section 7)
//!   L_K = E log (1/K) sum_k p(b, m_k, z_k) / q(m_k, z_k | b)
//! with the sampled log-ratios of boundaries and latents. L_1 is the (sampled) ELBO and L_K
//! increases towards log p(b) with K. For K below the largest K the estimate averages over
//! disjoint groups of samples. Writes runs/NAME/iwae.json.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const hpgm = @import("hpgm.zig");
const hc = @import("hpgm_config.zig");
const cfgmod = @import("config.zig");
const chunks = @import("chunks.zig");
const sampler = @import("../synth/sampler.zig");
const Json = @import("../core/json.zig").Writer;
const Rng = @import("../core/rng.zig").Rng;

const RunSummary = struct {
    data_dir: []const u8,
    model: struct {
        arch: []const u8,
        d_model: u32,
        enc_layers: u32,
        post_layers: u32,
        main_layers: u32,
        dec_layers: u32,
        n_heads: u32,
        d_ff: u32,
        seq_len: u32,
        enc_window: u32,
        post_window: u32,
        dec_window: u32,
        d_z: u32,
        d_hazard: u32,
        n_max: u32,
        lookahead: u32,
        z_lookahead: u32,
        init_boundary_prob: f32 = 0.25,
        strict: bool = false,
        pool_main: bool = false,
        pool_z: bool = false,
        z_cat: bool = false,
        dec_segment: ?u32 = null,
        dec_bytes: bool = true,
        mem: ?@import("fastmem.zig").SummaryMem = null,
        moe: ?@import("slowmoe.zig").SummaryMoe = null,
    },
    training: struct {
        oracle_level: u8 = 0,
        oracle_until: f32 = 0,
    } = .{},
    result: struct { val_bpb: f64 },
};

pub fn seedOf(a: u64, b: u64, c: u64) u64 {
    var r = Rng.derive(a, b, c);
    return r.next();
}

fn readFile(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) ![]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| {
        std.log.err("cannot read {s}: {s}", .{ path, @errorName(e) });
        return e;
    };
}

/// A trained HPGM run loaded onto the device, with its validation data.
pub const Loaded = struct {
    parsed: std.json.Parsed(RunSummary),
    c: hc.HpgmConfig,
    dev: gpu.Device,
    model: hpgm.Model,
    bytes: []u8,
    doc_stride: usize,
    docs: usize,
    oracle_ends: ?[]i32 = null,

    pub fn deinit(self: *Loaded, gpa: std.mem.Allocator) void {
        self.model.deinit();
        self.dev.deinit();
        if (self.oracle_ends) |e| gpa.free(e);
        gpa.free(self.bytes);
        self.parsed.deinit();
    }

    pub fn setDocs(self: *Loaded, doc: usize, n: usize, inputs: []i32, targets: []i32) !void {
        const T: usize = self.c.seq_len;
        const S: usize = self.doc_stride;
        const B = self.model.B;
        for (0..B) |b| {
            const d = doc + @min(b, n - 1); // pad a short last batch by repetition
            const src = self.bytes[d * S ..][0..T];
            inputs[b * T] = @intCast(cfgmod.bos);
            for (0..T) |t| {
                targets[b * T + t] = src[t];
                if (t + 1 < T) inputs[b * T + t + 1] = src[t];
            }
        }
        try self.model.setBatch(inputs, targets);
        if (self.oracle_ends) |oe| {
            // reuse inputs slice after upload to stage oracle ends
            for (0..B) |b| {
                const d = doc + @min(b, n - 1);
                @memcpy(inputs[b * T ..][0..T], oe[d * S ..][0..T]);
            }
            try self.model.setFixedEnds(inputs);
        }
    }
};

/// `self` must not move after this call (the model keeps a pointer to the device).
/// `params_file` overrides runs/NAME/params.bin (e.g. a checkpoint params_step<N>.bin).
pub fn load(self: *Loaded, gpa: std.mem.Allocator, io: Io, run_name: []const u8, batch: usize, params_file: ?[]const u8) !void {
    return loadWithLen(self, gpa, io, run_name, batch, params_file, null, false);
}

pub fn loadWithLen(self: *Loaded, gpa: std.mem.Allocator, io: Io, run_name: []const u8, batch: usize, params_file: ?[]const u8, len_override: ?usize, fp16: bool) !void {
    const sum_text = try readFile(gpa, io, "runs/{s}/summary.json", .{run_name});
    defer gpa.free(sum_text);
    self.parsed = try std.json.parseFromSlice(RunSummary, gpa, sum_text, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    errdefer self.parsed.deinit();
    const m = self.parsed.value.model;
    if (!std.mem.eql(u8, m.arch, "hpgm")) {
        std.log.err("run {s} is not an HPGM run (arch {s})", .{ run_name, m.arch });
        return error.NotHpgm;
    }
    const orig_T: usize = m.seq_len;
    const T: usize = if (len_override) |l| @min(l, orig_T) else orig_T;
    self.c = .{
        .d_model = m.d_model,
        .n_heads = m.n_heads,
        .d_ff = m.d_ff,
        .enc_layers = m.enc_layers,
        .post_layers = m.post_layers,
        .main_layers = m.main_layers,
        .dec_layers = m.dec_layers,
        .enc_window = m.enc_window,
        .post_window = m.post_window,
        .dec_window = m.dec_window,
        .d_z = m.d_z,
        .d_hazard = m.d_hazard,
        .n_max = m.n_max,
        .lookahead = m.lookahead,
        .z_lookahead = m.z_lookahead,
        .init_boundary_prob = m.init_boundary_prob,
        .strict = m.strict,
        .pool_main = m.pool_main,
        .pool_z = m.pool_z,
        .z_cat = m.z_cat,
        .dec_segment = m.dec_segment,
        .dec_bytes = m.dec_bytes,
        .seq_len = @intCast(T),
        .mem = @import("fastmem.zig").SummaryMem.toConfig(m.mem),
        .moe = @import("slowmoe.zig").SummaryMoe.toConfig(m.moe),
    };
    try self.c.validate();
    self.bytes = try readFile(gpa, io, "{s}/val.bytes", .{self.parsed.value.data_dir});
    errdefer gpa.free(self.bytes);
    if (self.bytes.len % orig_T != 0) return error.BadDataFile;
    self.doc_stride = orig_T;
    self.docs = self.bytes.len / orig_T;
    self.oracle_ends = null;
    const tr = self.parsed.value.training;
    if (tr.oracle_level > 0 and tr.oracle_until == 0) {
        const lraw = try readFile(gpa, io, "{s}/val.labels", .{self.parsed.value.data_dir});
        defer gpa.free(lraw);
        if (lraw.len != self.bytes.len * @sizeOf(sampler.Label)) return error.BadDataFile;
        const flag: u8 = switch (tr.oracle_level) {
            1 => sampler.flag_end_l1,
            2 => sampler.flag_end_l2,
            3 => sampler.flag_end_l3,
            else => return error.InvalidArgs,
        };
        const oe = try gpa.alloc(i32, self.bytes.len);
        for (oe, 0..) |*e, i| e.* = @intFromBool(lraw[i * @sizeOf(sampler.Label) + 5] & flag != 0);
        self.oracle_ends = oe;
    }
    errdefer if (self.oracle_ends) |e| gpa.free(e);
    self.dev = try gpu.Device.init(gpa, io);
    errdefer self.dev.deinit();
    if (fp16) try self.dev.setFp16Tc(true);
    self.model = try hpgm.Model.init(gpa, &self.dev, self.c, batch);
    errdefer self.model.deinit();
    const params_raw = try readFile(gpa, io, "runs/{s}/{s}", .{ run_name, params_file orelse "params.bin" });
    defer gpa.free(params_raw);
    if (params_raw.len != self.model.paramTotal() * @sizeOf(f32)) {
        std.log.err("params.bin has {d} bytes, the configuration needs {d}", .{ params_raw.len, self.model.paramTotal() * 4 });
        return error.ParamMismatch;
    }
    const params = try gpa.alloc(f32, self.model.paramTotal());
    defer gpa.free(params);
    @memcpy(std.mem.sliceAsBytes(params), params_raw);
    try self.model.setParams(params);
}

/// F1 of the fixed-lag oracle at `lag` per level from <data>/lag_oracle.json, if present.
fn lagOracleF1(gpa: std.mem.Allocator, io: Io, data_dir: []const u8, lag: usize) [chunks.n_levels]f64 {
    var res: [chunks.n_levels]f64 = @splat(std.math.nan(f64));
    var buf: [512]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/lag_oracle.json", .{data_dir}) catch return res;
    const text = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch return res;
    defer gpa.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return res;
    defer parsed.deinit();
    const rows = parsed.value.object.get("rows") orelse return res;
    for (rows.array.items) |row| {
        const l = row.object.get("lag") orelse continue;
        if (l != .integer or l.integer != lag) continue;
        for (chunks.level_names, 0..) |name, li| {
            const lv = row.object.get(name) orelse continue;
            const f = lv.object.get("f1") orelse continue;
            res[li] = switch (f) {
                .float => |x| x,
                .integer => |x| @floatFromInt(x),
                else => std.math.nan(f64),
            };
        }
    }
    return res;
}

fn printStats(log: *Io.Writer, name: []const u8, st: *const chunks.Stats, oracle: [chunks.n_levels]f64, oracle_name: []const u8) !void {
    const npos: f64 = @floatFromInt(st.positions);
    try log.print("{s}: 1 end per {d:.2} bytes, {d:.1}% of segments forced\n", .{
        name, npos / @as(f64, @floatFromInt(@max(1, st.predicted))), 100 * @as(f64, @floatFromInt(st.forced)) / @as(f64, @floatFromInt(@max(1, st.chunks))),
    });
    try log.print("  {s:<9} {s:>9} {s:>7} {s:>7} {s:>7} {s:>7} {s:>9}   F1 at label offset -2..+2\n", .{ "level", "true rate", "P", "R", "F1", "chance", oracle_name });
    for (0..chunks.n_levels) |l| {
        const c0 = st.counts[l][chunks.max_offset];
        try log.print("  {s:<9} {d:>9.4} {d:>7.4} {d:>7.4} {d:>7.4} {d:>7.4} {d:>9.4}  ", .{
            chunks.level_names[l], @as(f64, @floatFromInt(st.true_ends[l])) / npos, c0.precision(), c0.recall(), c0.f1(), st.chanceF1(l), oracle[l],
        });
        for (st.counts[l]) |cc| try log.print(" {d:.3}", .{cc.f1()});
        try log.writeAll("\n");
    }
}

fn writeStats(j: *Json, st: *const chunks.Stats, oracle: [chunks.n_levels]f64) !void {
    const npos: f64 = @floatFromInt(st.positions);
    try j.beginObject();
    try j.fieldFloat("predicted_rate", @as(f64, @floatFromInt(st.predicted)) / npos);
    try j.fieldFloat("forced_fraction", @as(f64, @floatFromInt(st.forced)) / @as(f64, @floatFromInt(@max(1, st.chunks))));
    try j.key("levels");
    try j.beginArray();
    for (0..chunks.n_levels) |l| {
        const c0 = st.counts[l][chunks.max_offset];
        try j.beginObject();
        try j.fieldStr("name", chunks.level_names[l]);
        try j.fieldFloat("true_rate", @as(f64, @floatFromInt(st.true_ends[l])) / npos);
        try j.fieldFloat("precision", c0.precision());
        try j.fieldFloat("recall", c0.recall());
        try j.fieldFloat("f1", c0.f1());
        try j.fieldFloat("chance_f1", st.chanceF1(l));
        try j.fieldFloat("oracle_f1", oracle[l]);
        var by_off: [chunks.n_offsets]f64 = undefined;
        for (st.counts[l], 0..) |cc, oi| by_off[oi] = cc.f1();
        try j.key("f1_by_offset");
        try j.floatArray(&by_off);
        try j.endObject();
    }
    try j.endArray();
    var hist: [65]u64 = st.chunk_len;
    try j.key("segment_len_hist");
    try j.intArray(&hist);
    try j.endObject();
}

/// Thresholded posterior ends (q > 1/2, forced ends included) of an HPGM run on the train and
/// val splits, written as runs/OUT/{train,val}.ends (one u8 per byte) for `train --ends-from
/// OUT`: one round of self-training from the model's own segmentation. Val is scored against
/// the true motif ends.
pub fn writeEnds(gpa: std.mem.Allocator, io: Io, run_name: []const u8, out_run: []const u8, batch: usize, fp16: bool, log: *Io.Writer) !void {
    var L: Loaded = undefined;
    try loadWithLen(&L, gpa, io, run_name, batch, null, null, fp16);
    defer L.deinit(gpa);
    const T: usize = L.c.seq_len;
    const B = batch;
    const data_dir = L.parsed.value.data_dir;
    const inputs = try gpa.alloc(i32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, B * T);
    defer gpa.free(targets);
    const mend = try gpa.alloc(i32, B * T);
    defer gpa.free(mend);

    var dbuf: [512]u8 = undefined;
    const out_dir = try std.fmt.bufPrint(&dbuf, "runs/{s}", .{out_run});
    try Io.Dir.cwd().createDirPath(io, out_dir);
    var dir = try Io.Dir.cwd().openDir(io, out_dir, .{});
    defer dir.close(io);

    const val_bytes = L.bytes;
    defer L.bytes = val_bytes; // L.deinit frees the val bytes
    for ([_][]const u8{ "train", "val" }) |split| {
        const bytes = if (std.mem.eql(u8, split, "val")) val_bytes else try readFile(gpa, io, "{s}/{s}.bytes", .{ data_dir, split });
        defer if (bytes.ptr != val_bytes.ptr) gpa.free(bytes);
        if (bytes.len % T != 0) return error.BadDataFile;
        L.bytes = bytes;
        const docs = bytes.len / T;
        const ends = try gpa.alloc(u8, bytes.len);
        defer gpa.free(ends);
        var doc: usize = 0;
        while (doc < docs) {
            const n = @min(B, docs - doc);
            try L.setDocs(doc, n, inputs, targets);
            L.model.noise_mode = .mean;
            try L.model.forward(false);
            try L.dev.download(i32, mend, L.model.mend);
            for (0..n) |b| {
                for (ends[(doc + b) * T ..][0..T], mend[b * T ..][0..T]) |*e, m| e.* = @intFromBool(m != 0);
            }
            doc += n;
        }
        var nbuf: [64]u8 = undefined;
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nbuf, "{s}.ends", .{split}), .data = ends });
        var count: usize = 0;
        for (ends) |e| count += e;
        try log.print("{s}: {d} docs, 1 end per {d:.2} bytes -> runs/{s}/{s}.ends\n", .{ split, docs, @as(f64, @floatFromInt(bytes.len)) / @as(f64, @floatFromInt(@max(1, count))), out_run, split });
        if (std.mem.eql(u8, split, "val")) {
            var lbuf: [512]u8 = undefined;
            const lpath = try std.fmt.bufPrint(&lbuf, "{s}/val.labels", .{data_dir});
            if (Io.Dir.cwd().readFileAlloc(io, lpath, gpa, .unlimited)) |label_raw| {
                defer gpa.free(label_raw);
                if (label_raw.len != bytes.len * @sizeOf(sampler.Label)) return error.BadDataFile;
                const labels = try gpa.alloc(sampler.Label, bytes.len);
                defer gpa.free(labels);
                @memcpy(std.mem.sliceAsBytes(labels), label_raw);
                const e32 = try gpa.alloc(i32, T);
                defer gpa.free(e32);
                var st: chunks.Stats = .{};
                for (0..docs) |d| {
                    for (e32, ends[d * T ..][0..T]) |*x, e| x.* = e;
                    st.addEnds(e32, labels[d * T ..][0..T], L.c.n_max);
                }
                try printStats(log, "val ends", &st, lagOracleF1(gpa, io, data_dir, L.c.lookahead), "lag orc");
            } else |_| {}
        }
        try log.flush();
    }
}

pub fn segments(gpa: std.mem.Allocator, io: Io, run_name: []const u8, batch: usize, fp16: bool, log: *Io.Writer) !void {
    var L: Loaded = undefined;
    try loadWithLen(&L, gpa, io, run_name, batch, null, null, fp16);
    defer L.deinit(gpa);
    const c = L.c;
    const T: usize = c.seq_len;
    const B = batch;
    const data_dir = L.parsed.value.data_dir;
    var labels_opt: ?[]sampler.Label = null;
    defer if (labels_opt) |l| gpa.free(l);
    {
        var lbuf: [512]u8 = undefined;
        const lpath = try std.fmt.bufPrint(&lbuf, "{s}/val.labels", .{data_dir});
        if (Io.Dir.cwd().readFileAlloc(io, lpath, gpa, .unlimited)) |label_raw| {
            defer gpa.free(label_raw);
            if (label_raw.len != L.bytes.len * @sizeOf(sampler.Label)) return error.BadDataFile;
            const lab = try gpa.alloc(sampler.Label, L.bytes.len);
            @memcpy(std.mem.sliceAsBytes(lab), label_raw);
            labels_opt = lab;
        } else |_| {}
    }

    const inputs = try gpa.alloc(i32, B * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, B * T);
    defer gpa.free(targets);
    const mend = try gpa.alloc(i32, B * T);
    defer gpa.free(mend);
    const valid = try gpa.alloc(i32, B * T);
    defer gpa.free(valid);
    const lp = try gpa.alloc(f32, B * T);
    defer gpa.free(lp);
    const prior_ends = try gpa.alloc(i32, B * T);
    defer gpa.free(prior_ends);
    const dz: usize = c.d_z;
    const zhat_h: []f32 = if (c.z_cat) try gpa.alloc(f32, B * T * dz) else &.{};
    defer if (c.z_cat) gpa.free(zhat_h);
    const qz_h: []f32 = if (c.z_cat) try gpa.alloc(f32, B * T * dz) else &.{};
    defer if (c.z_cat) gpa.free(qz_h);
    var bqz_h: [256]f32 = @splat(0);
    if (c.z_cat) {
        const lay = &L.model.lay;
        try L.dev.download(f32, bqz_h[0..dz], L.model.params.slice(lay.b_qz.off, dz));
    }
    const start_h: []i32 = if (c.z_cat) try gpa.alloc(i32, B * T) else &.{};
    defer if (c.z_cat) gpa.free(start_h);
    var code_counts: [256]u64 = @splat(0);
    var marg_probs: [256]f64 = @splat(0);
    const max_ex: usize = 6;
    const max_ex_len: usize = 20;
    var code_ex_n: [256]u8 = @splat(0);
    var code_ex_len: [256][max_ex]u8 = @splat(@splat(0));
    var code_ex_buf: [256][max_ex][max_ex_len]u8 = undefined;
    var total_cat_segs: u64 = 0;

    var post_st: chunks.Stats = .{};
    var prior_st: chunks.Stats = .{};
    var sample_segments: f64 = 0;
    var doc: usize = 0;
    while (doc < L.docs) {
        const n = @min(B, L.docs - doc);
        try L.setDocs(doc, n, inputs, targets);
        // one posterior sample (segment rate under q)
        L.model.noise_mode = .sample;
        L.model.setNoiseSeed(seedOf(0x5e9, doc, 0));
        try L.model.forward(false);
        sample_segments += @as(f64, @floatFromInt(L.model.segments)) * @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(B));
        // thresholded posterior and the hazard along it
        L.model.noise_mode = .mean;
        try L.model.forward(false);
        try L.dev.download(i32, mend, L.model.mend);
        try L.dev.download(i32, valid, L.model.valid);
        try L.dev.download(f32, lp, L.model.lp);
        if (c.z_cat) {
            try L.dev.download(f32, zhat_h, L.model.zhat);
            try L.dev.download(f32, qz_h, L.model.qz);
            try L.dev.download(i32, start_h, L.model.start);
        }
        for (prior_ends, valid, lp) |*pe, v, x| pe.* = if (v == 0) 1 else @intFromBool(x > 0);
        for (0..n) |b| {
            if (labels_opt) |labels| {
                const lab = labels[(doc + b) * T ..][0..T];
                post_st.addEnds(mend[b * T ..][0..T], lab, c.n_max);
                prior_st.addEnds(prior_ends[b * T ..][0..T], lab, c.n_max);
            } else {
                post_st.addEndsNoLabels(mend[b * T ..][0..T], c.n_max);
                prior_st.addEndsNoLabels(prior_ends[b * T ..][0..T], c.n_max);
            }
            if (c.z_cat) {
                const doc_bytes = L.bytes[(doc + b) * T ..][0..T];
                const m_doc = mend[b * T ..][0..T];
                const s_doc = start_h[b * T ..][0..T];
                var t: usize = 0;
                while (t < T) {
                    if (s_doc[t] == 0 and t > 0) {
                        t += 1;
                        continue;
                    }
                    var e = t;
                    while (e + 1 < T and m_doc[e] == 0) e += 1;
                    const zrow = zhat_h[(b * T + t) * dz ..][0..dz];
                    var pick: usize = 0;
                    var best_v: f32 = zrow[0];
                    for (1..dz) |k| if (zrow[k] > best_v) {
                        best_v = zrow[k];
                        pick = k;
                    };
                    code_counts[pick] += 1;
                    total_cat_segs += 1;
                    const qrow = qz_h[(b * T + t) * dz ..][0..dz];
                    var mq: f64 = -std.math.inf(f64);
                    for (0..dz) |k| mq = @max(mq, @as(f64, qrow[k] + bqz_h[k]));
                    var sq: f64 = 0;
                    for (0..dz) |k| sq += @exp(@as(f64, qrow[k] + bqz_h[k]) - mq);
                    for (0..dz) |k| marg_probs[k] += @exp(@as(f64, qrow[k] + bqz_h[k]) - mq) / sq;
                    const seg = doc_bytes[t .. e + 1];
                    const take = @min(seg.len, max_ex_len);
                    const cur_n = code_ex_n[pick];
                    if (cur_n < max_ex and take > 0) {
                        var dup = false;
                        for (0..cur_n) |ei| {
                            if (code_ex_len[pick][ei] == take and std.mem.eql(u8, code_ex_buf[pick][ei][0..take], seg[0..take])) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            @memcpy(code_ex_buf[pick][cur_n][0..take], seg[0..take]);
                            code_ex_len[pick][cur_n] = @intCast(take);
                            code_ex_n[pick] = cur_n + 1;
                        }
                    }
                    t = e + 1;
                }
            }
        }
        doc += n;
    }
    const lag_q = lagOracleF1(gpa, io, data_dir, c.lookahead);
    const lag_0 = lagOracleF1(gpa, io, data_dir, 0);
    const sampled_bps = @as(f64, @floatFromInt(L.docs * T)) / sample_segments;
    try log.print("run {s}: {d} val docs; sampled posterior: {d:.2} bytes/segment\n\n", .{ run_name, L.docs, sampled_bps });
    var name_buf: [64]u8 = undefined;
    try printStats(log, "posterior (thresholded)", &post_st, lag_q, try std.fmt.bufPrint(&name_buf, "lag-{d} orc", .{c.lookahead}));
    try log.writeAll("\n");
    try printStats(log, "prior hazard (teacher-forced)", &prior_st, lag_0, "lag-0 orc");
    try log.writeAll("(oracle: exact posterior P(end at j | b_0..b_j+lag) > 1/2, from <data>/lag_oracle.json)\n");

    var active_codes: usize = 0;
    var code_entropy: f64 = 0;
    var code_ppl: f64 = 0;
    var marg_entropy: f64 = 0;
    var marg_ppl: f64 = 0;
    if (c.z_cat and total_cat_segs > 0) {
        const tot_f: f64 = @floatFromInt(total_cat_segs);
        for (0..dz) |k| {
            const mp = marg_probs[k] / tot_f;
            if (mp > 1e-12) marg_entropy -= mp * @log2(mp);
            if (code_counts[k] == 0) continue;
            active_codes += 1;
            const p = @as(f64, @floatFromInt(code_counts[k])) / tot_f;
            code_entropy -= p * @log2(p);
        }
        code_ppl = std.math.pow(f64, 2.0, code_entropy);
        marg_ppl = std.math.pow(f64, 2.0, marg_entropy);
        try log.print("\ndiscrete codebook (z_cat K={d}): MAP active {d}/{d}, H_map {d:.3} bits (ppl {d:.2}) | soft marginal H_marg {d:.3} bits (ppl {d:.2}, max {d:.3} bits)\n", .{
            dz, active_codes, dz, code_entropy, code_ppl, marg_entropy, marg_ppl, @log2(@as(f64, @floatFromInt(dz))),
        });
        var order: [256]usize = undefined;
        for (0..dz) |k| order[k] = k;
        const Ctx = struct { cnts: *const [256]u64 };
        std.mem.sort(usize, order[0..dz], Ctx{ .cnts = &code_counts }, struct {
            fn gt(ctx: Ctx, a: usize, b: usize) bool {
                return ctx.cnts[a] > ctx.cnts[b];
            }
        }.gt);
        for (0..@min(dz, @as(usize, 8))) |rank| {
            const k = order[rank];
            if (code_counts[k] == 0) break;
            try log.print("  code {d:>3} ({d:>5.2}%): ", .{ k, 100.0 * @as(f64, @floatFromInt(code_counts[k])) / tot_f });
            for (0..code_ex_n[k]) |ei| {
                if (ei > 0) try log.writeAll(" | ");
                try log.writeAll("\"");
                const seg = code_ex_buf[k][ei][0..code_ex_len[k][ei]];
                for (seg) |ch| {
                    if (ch == '\n') try log.writeAll("\\n") else if (ch == '\t') try log.writeAll("\\t") else if (ch >= 32 and ch < 127) try log.writeByte(ch) else try log.print("\\x{x:0>2}", .{ch});
                }
                try log.writeAll("\"");
            }
            try log.writeAll("\n");
        }
    }

    var dbuf: [512]u8 = undefined;
    var dir = try Io.Dir.cwd().openDir(io, try std.fmt.bufPrint(&dbuf, "runs/{s}", .{run_name}), .{});
    defer dir.close(io);
    var f = try dir.createFile(io, "segments.json", .{});
    defer f.close(io);
    var fbuf: [8192]u8 = undefined;
    var fw = f.writer(io, &fbuf);
    var j: Json = .{ .w = &fw.interface };
    try j.beginObject();
    try j.fieldStr("run", run_name);
    try j.fieldInt("val_docs", L.docs);
    try j.fieldFloat("sampled_bytes_per_segment", sampled_bps);
    try j.fieldInt("lookahead", c.lookahead);
    if (c.z_cat) {
        try j.key("codebook");
        try j.beginObject();
        try j.fieldInt("k", dz);
        try j.fieldInt("active_codes", active_codes);
        try j.fieldFloat("entropy_bits", code_entropy);
        try j.fieldFloat("perplexity", code_ppl);
        try j.fieldFloat("marg_entropy_bits", marg_entropy);
        try j.fieldFloat("marg_perplexity", marg_ppl);
        try j.key("counts");
        try j.intArray(code_counts[0..dz]);
        try j.endObject();
    }
    try j.key("posterior");
    try writeStats(&j, &post_st, lag_q);
    try j.key("prior_hazard");
    try writeStats(&j, &prior_st, lag_0);
    try j.endObject();
    try fw.interface.writeAll("\n");
    try fw.interface.flush();
}

fn logSumExp(xs: []const f64) f64 {
    var m: f64 = -std.math.inf(f64);
    for (xs) |x| m = @max(m, x);
    var s: f64 = 0;
    for (xs) |x| s += @exp(x - m);
    return m + @log(s);
}

pub fn iwae(gpa: std.mem.Allocator, io: Io, run_name: []const u8, ks: []const usize, docs_limit: ?usize, len_override: ?usize, batch: usize, fp16: bool, log: *Io.Writer) !void {
    var L: Loaded = undefined;
    try loadWithLen(&L, gpa, io, run_name, batch, null, len_override, fp16);
    defer L.deinit(gpa);
    const T: usize = L.c.seq_len;
    const B = batch;
    const N = B * T;
    var kmax: usize = 1;
    for (ks) |k| kmax = @max(kmax, k);
    for (ks) |k| if (k == 0 or kmax % k != 0) {
        std.log.err("every K must divide the largest K ({d})", .{kmax});
        return error.InvalidArgs;
    };
    const docs = @min(L.docs, docs_limit orelse L.docs);
    const logw = try gpa.alloc(f64, docs * kmax);
    defer gpa.free(logw);
    var elbo_analytic: f64 = 0; // sum over docs of the analytic-KL code length (nats)

    const inputs = try gpa.alloc(i32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, N);
    defer gpa.free(targets);
    const ce = try gpa.alloc(f32, N);
    defer gpa.free(ce);
    const lwb = try gpa.alloc(f32, N);
    defer gpa.free(lwb);
    const lwz = try gpa.alloc(f32, N);
    defer gpa.free(lwz);
    const code = try gpa.alloc(f32, N);
    defer gpa.free(code);
    const start = try gpa.alloc(i32, N);
    defer gpa.free(start);

    L.model.noise_mode = .sample;
    var doc: usize = 0;
    while (doc < docs) {
        const n = @min(B, docs - doc);
        try L.setDocs(doc, n, inputs, targets);
        for (0..kmax) |k| {
            L.model.setNoiseSeed(seedOf(0x1fae, doc, k));
            try L.model.forward(false);
            try L.dev.download(f32, ce, L.model.loss_tok);
            try L.dev.download(f32, lwb, L.model.lwb);
            try L.dev.download(f32, lwz, L.model.lwz);
            try L.dev.download(i32, start, L.model.start);
            if (k == 0) try L.dev.download(f32, code, L.model.code_len);
            for (0..n) |b| {
                var s: f64 = 0;
                for (b * T..(b + 1) * T) |i| {
                    s += -@as(f64, ce[i]) + lwb[i];
                    if (start[i] != 0) s += lwz[i];
                }
                logw[(doc + b) * kmax + k] = s;
                if (k == 0) {
                    for (code[b * T ..][0..T]) |x| elbo_analytic += x;
                }
            }
        }
        doc += n;
        if (doc % (16 * B) == 0 or doc == docs) {
            try log.print("  {d}/{d} docs\n", .{ doc, docs });
            try log.flush();
        }
    }
    const nb: f64 = @floatFromInt(docs * T);
    const ln2 = std.math.ln2;
    const res = try gpa.alloc(f64, ks.len);
    defer gpa.free(res);
    const se = try gpa.alloc(f64, ks.len);
    defer gpa.free(se);
    for (ks, 0..) |k, ki| {
        // per document: mean over disjoint groups of k samples of logsumexp - log k
        var sum: f64 = 0;
        var sum2: f64 = 0;
        for (0..docs) |d| {
            const w = logw[d * kmax ..][0..kmax];
            var acc: f64 = 0;
            var g: usize = 0;
            while (g < kmax) : (g += k) acc += logSumExp(w[g .. g + k]) - @log(@as(f64, @floatFromInt(k)));
            const lk = acc / @as(f64, @floatFromInt(kmax / k));
            const bpb_doc = -lk / (@as(f64, @floatFromInt(T)) * ln2);
            sum += bpb_doc;
            sum2 += bpb_doc * bpb_doc;
        }
        const nd: f64 = @floatFromInt(docs);
        res[ki] = sum / nd;
        se[ki] = @sqrt(@max(0, sum2 / nd - res[ki] * res[ki]) / @max(1, nd - 1));
    }
    const elbo_bpb = elbo_analytic / (nb * ln2);
    try log.print("run {s}: {d} val docs (len {d}), {d} samples per document\n", .{ run_name, docs, T, kmax });
    try log.print("  ELBO (analytic KL, sample 0): {d:.5} bits/byte (summary.json val_bpb {d:.5})\n", .{ elbo_bpb, L.parsed.value.result.val_bpb });
    for (ks, 0..) |k, ki| try log.print("  IWAE K={d:<4} {d:.5} bits/byte (+- {d:.5} across docs)\n", .{ k, res[ki], se[ki] });
    try log.print("  gap L_{d} - L_1: {d:.5} bits/byte\n", .{ kmax, res[0] - res[ks.len - 1] });

    var dbuf: [512]u8 = undefined;
    var dir = try Io.Dir.cwd().openDir(io, try std.fmt.bufPrint(&dbuf, "runs/{s}", .{run_name}), .{});
    defer dir.close(io);
    var fname_buf: [64]u8 = undefined;
    const fname = if (len_override) |l| try std.fmt.bufPrint(&fname_buf, "iwae_{d}.json", .{l}) else "iwae.json";
    var f = try dir.createFile(io, fname, .{});
    defer f.close(io);
    var fbuf: [4096]u8 = undefined;
    var fw = f.writer(io, &fbuf);
    var j: Json = .{ .w = &fw.interface };
    try j.beginObject();
    try j.fieldStr("run", run_name);
    try j.fieldInt("val_docs", docs);
    try j.fieldInt("seq_len", T);
    try j.fieldFloat("elbo_bpb_analytic", elbo_bpb);
    try j.key("rows");
    try j.beginArray();
    for (ks, 0..) |k, ki| {
        try j.beginObject();
        try j.fieldInt("k", k);
        try j.fieldFloat("bpb", res[ki]);
        try j.fieldFloat("stderr", se[ki]);
        try j.endObject();
    }
    try j.endArray();
    try j.endObject();
    try fw.interface.writeAll("\n");
    try fw.interface.flush();
}

/// Latent ablation probe (Delta_1^z, v0.2 Section 7): on validation documents, compares the
/// posterior ELBO against replacing segment latents z_j with (a) prior samples z_j ~ p(.|u_j),
/// (b) prior mean z_j = mu_p(u_j), and (c) zero latents z_j = 0, along the same segmentation.
pub fn probe(gpa: std.mem.Allocator, io: Io, run_name: []const u8, docs_limit: ?usize, batch: usize, fp16: bool, log: *Io.Writer) !void {
    var L: Loaded = undefined;
    try loadWithLen(&L, gpa, io, run_name, batch, null, null, fp16);
    defer L.deinit(gpa);
    const T: usize = L.c.seq_len;
    const B = batch;
    const N = B * T;
    const dz: usize = L.c.d_z;
    const zpd: usize = L.c.zParamDim();
    const docs = @min(L.docs, docs_limit orelse L.docs);

    const inputs = try gpa.alloc(i32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, N);
    defer gpa.free(targets);
    const mend = try gpa.alloc(i32, N);
    defer gpa.free(mend);
    const pz = try gpa.alloc(f32, N * zpd);
    defer gpa.free(pz);
    const bpz = try gpa.alloc(f32, zpd);
    defer gpa.free(bpz);
    const z_buf = try gpa.alloc(f32, N * dz);
    defer gpa.free(z_buf);
    const params = try gpa.alloc(f32, L.model.paramTotal());
    defer gpa.free(params);
    try L.model.getParams(params);
    @memcpy(bpz, params[L.model.lay.b_pz.off..][0..zpd]);

    var d_post: f64 = 0;
    var rm_post: f64 = 0;
    var rz_post: f64 = 0;
    var d_prior_samp: f64 = 0;
    var d_prior_mean: f64 = 0;
    var d_zero: f64 = 0;
    var weight_tot: f64 = 0;

    var doc: usize = 0;
    var batch_i: usize = 0;
    while (doc < docs) {
        const n = @min(B, docs - doc);
        const w = @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(B));
        weight_tot += w;
        // 1. Posterior pass
        L.model.use_override_z = false;
        L.model.use_fixed = L.oracle_ends != null;
        try L.setDocs(doc, n, inputs, targets);
        L.model.noise_mode = .sample;
        L.model.setNoiseSeed(seedOf(0xe7a1, 0x6e6f697365, batch_i));
        try L.model.forward(false);
        const st0 = try L.model.stats();
        d_post += st0.ce * w;
        rm_post += st0.klb * w;
        rz_post += st0.klz * w;

        // Capture segmentation mend and prior params pz
        try L.dev.download(i32, mend, L.model.mend);
        try L.dev.download(f32, pz, L.model.pz);
        try L.model.setFixedEnds(mend);

        // 2. Prior sample z ~ p(. | u)
        var rng = Rng.derive(0xab1a, doc, 1);
        if (L.c.z_cat) {
            for (0..N) |i| {
                var mx: f32 = -std.math.inf(f32);
                for (0..dz) |f| mx = @max(mx, pz[i * dz + f] + bpz[f]);
                var sum_p: f64 = 0;
                for (0..dz) |f| sum_p += @exp(@as(f64, pz[i * dz + f] + bpz[f] - mx));
                var u = rng.uniform() * sum_p;
                var pick: usize = dz - 1;
                for (0..dz) |f| {
                    u -= @exp(@as(f64, pz[i * dz + f] + bpz[f] - mx));
                    if (u <= 0) {
                        pick = f;
                        break;
                    }
                }
                for (0..dz) |f| z_buf[i * dz + f] = if (f == pick) 1.0 else 0.0;
            }
        } else {
            for (0..N) |i| {
                for (0..dz) |f| {
                    const mu = pz[i * 2 * dz + f] + bpz[f];
                    const raw = pz[i * 2 * dz + dz + f] + bpz[dz + f];
                    const lsig: f32 = 4.0 * std.math.tanh(raw / 4.0);
                    const u_1 = @max(rng.uniform(), 1e-300);
                    const u_2 = rng.uniform();
                    const eps: f32 = @floatCast(@sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2));
                    z_buf[i * dz + f] = mu + @exp(lsig) * eps;
                }
            }
        }
        try L.model.setOverrideZ(z_buf);
        try L.model.forward(false);
        d_prior_samp += (try L.model.stats()).ce * w;

        // 3. Prior mean z = E_p[z]
        if (L.c.z_cat) {
            for (0..N) |i| {
                var mx: f32 = -std.math.inf(f32);
                for (0..dz) |f| mx = @max(mx, pz[i * dz + f] + bpz[f]);
                var sum_p: f64 = 0;
                for (0..dz) |f| sum_p += @exp(@as(f64, pz[i * dz + f] + bpz[f] - mx));
                for (0..dz) |f| z_buf[i * dz + f] = @floatCast(@exp(@as(f64, pz[i * dz + f] + bpz[f] - mx)) / sum_p);
            }
        } else {
            for (0..N) |i| for (0..dz) |f| {
                z_buf[i * dz + f] = pz[i * 2 * dz + f] + bpz[f];
            };
        }
        try L.model.setOverrideZ(z_buf);
        try L.model.forward(false);
        d_prior_mean += (try L.model.stats()).ce * w;

        // 4. Zero z = 0
        @memset(z_buf, 0);
        try L.model.setOverrideZ(z_buf);
        try L.model.forward(false);
        d_zero += (try L.model.stats()).ce * w;

        doc += n;
        batch_i += 1;
    }
    const ln2 = std.math.ln2;
    const dp = d_post / (weight_tot * ln2);
    const rmp = rm_post / (weight_tot * ln2);
    const rzp = rz_post / (weight_tot * ln2);
    const dps = d_prior_samp / (weight_tot * ln2);
    const dpm = d_prior_mean / (weight_tot * ln2);
    const dz0 = d_zero / (weight_tot * ln2);
    try log.print("probe {s} ({d} val docs):\n", .{ run_name, docs });
    try log.print("  posterior q(z):  ELBO {d:.4}  D {d:.4}  R_M {d:.4}  R_z {d:.4}\n", .{ dp + rmp + rzp, dp, rmp, rzp });
    try log.print("  prior sample z:  D {d:.4}  Delta_1^z (prior-samp - q) = +{d:.4} bits/B\n", .{ dps, dps - dp });
    try log.print("  prior mean z:    D {d:.4}  Delta_1^z (prior-mean - q) = +{d:.4} bits/B\n", .{ dpm, dpm - dp });
    try log.print("  zero z = 0:      D {d:.4}  Delta_1^z (zero - q)       = +{d:.4} bits/B\n", .{ dz0, dz0 - dp });
}
