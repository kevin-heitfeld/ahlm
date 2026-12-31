//! Autoregressive unconditional generation from a trained model checkpoint (flat, B-det, or
//! HPGM generative prior only -- zero posterior). Writes raw bytes so `ahlm-bench score` can
//! evaluate exact source -log2 p_true(sample) for Gate G1 generation quality.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const gpt = @import("gpt.zig");
const bdet = @import("bdet.zig");
const bc = @import("bdet_config.zig");
const hpgm = @import("hpgm.zig");
const hc = @import("hpgm_config.zig");
const auxmod = @import("auxpred.zig");
const Rng = @import("../core/rng.zig").Rng;

const AnySummary = struct {
    model: struct {
        arch: []const u8 = "flat",
        d_model: u32,
        n_layers: u32 = 4,
        enc_layers: u32 = 1,
        enc2_layers: u32 = 0,
        post_layers: u32 = 1,
        main_layers: u32 = 2,
        dec2_layers: u32 = 0,
        dec_layers: u32 = 1,
        n_heads: u32,
        d_ff: u32,
        seq_len: u32,
        context: std.json.Value = .null,
        enc_window: u32 = 31,
        mid_window: u32 = 31,
        dec2_window: u32 = 0,
        post_window: u32 = 31,
        dec_window: u32 = 31,
        d_z: u32 = 32,
        d_hazard: u32 = 256,
        n_max: u32 = 16,
        n_max2: u32 = 16,
        lookahead: u32 = 1,
        z_lookahead: u32 = 8,
        init_boundary_prob: f32 = 0.25,
        strict: bool = false,
        pool_main: bool = false,
        pool_gate: bool = false,
        l1_cls: bool = false,
        l2_route_k: u32 = 0,
        l2_route_l1: bool = false,
        pool_z: bool = false,
        z_cat: bool = false,
        dec_segment: ?u32 = null,
        dec_bytes: bool = true,
        target_ratio: f32 = 4,
        target_ratio2: f32 = 4,
        ratio_weight: f32 = 0.03,
        ratio_weight2: f32 = 0.03,
        aux: ?auxmod.SummaryAux = null,
        mem: ?@import("fastmem.zig").SummaryMem = null,
        moe: ?@import("slowmoe.zig").SummaryMoe = null,
    },
};

fn sampleCategorical(logits: []const f32, rng: *Rng) u8 {
    var m: f32 = -std.math.inf(f32);
    for (logits) |x| m = @max(m, x);
    var probs: [256]f64 = undefined;
    var s: f64 = 0;
    for (logits, 0..) |x, i| {
        const p = @exp(@as(f64, x - m));
        probs[i] = p;
        s += p;
    }
    var u = rng.uniform() * s;
    for (probs, 0..) |p, i| {
        u -= p;
        if (u <= 0) return @intCast(i);
    }
    return 255;
}

fn randNormal(rng: *Rng) f32 {
    const u_1 = @max(rng.uniform(), 1e-300);
    const u_2 = rng.uniform();
    return @floatCast(@sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2));
}

pub fn run(gpa: std.mem.Allocator, io: Io, run_name: []const u8, docs: usize, doc_len: usize, batch: usize, seed: u64, fp16: bool, out_path: []const u8, log: *Io.Writer) !void {
    var pbuf: [512]u8 = undefined;
    const sum_text = try Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&pbuf, "runs/{s}/summary.json", .{run_name}), gpa, .limited(16 << 20));
    defer gpa.free(sum_text);
    const parsed = try std.json.parseFromSlice(AnySummary, gpa, sum_text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const m = parsed.value.model;

    const params_raw = try Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&pbuf, "runs/{s}/params.bin", .{run_name}), gpa, .unlimited);
    defer gpa.free(params_raw);
    const B = @min(batch, docs);
    const T = doc_len;
    const out_bytes = try gpa.alloc(u8, docs * T);
    defer gpa.free(out_bytes);

    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (fp16) try dev.setFp16Tc(true);
    var rng = Rng.init(seed);

    if (std.mem.eql(u8, m.arch, "flat")) {
        var c: cfgmod.Config = .{
            .d_model = m.d_model,
            .n_layers = m.n_layers,
            .n_heads = m.n_heads,
            .d_ff = m.d_ff,
            .seq_len = @intCast(T),
            .aux = try auxmod.SummaryAux.config(m.aux),
            .mem = @import("fastmem.zig").SummaryMem.toConfig(m.mem),
        };
        c.context = switch (m.context) {
            .integer => |w| @intCast(w),
            else => null,
        };
        try c.validate();
        var model = try gpt.Model.init(gpa, &dev, c, B);
        defer model.deinit();
        try loadParams(gpa, &model, params_raw);
        try genDet(gpa, &dev, &model, docs, T, out_bytes, &rng);
    } else if (std.mem.eql(u8, m.arch, "bdet")) {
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
            .seq_len = @intCast(T),
            .aux = try auxmod.SummaryAux.config(m.aux),
            .mem = @import("fastmem.zig").SummaryMem.toConfig(m.mem),
            .moe = @import("slowmoe.zig").SummaryMoe.toConfig(m.moe),
        };
        try c.validate();
        var model = try bdet.Model.init(gpa, &dev, c, B);
        defer model.deinit();
        try loadParams(gpa, &model, params_raw);
        try genDet(gpa, &dev, &model, docs, T, out_bytes, &rng);
    } else if (std.mem.eql(u8, m.arch, "hpgm")) {
        const c: hc.HpgmConfig = .{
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
        try c.validate();
        var model = try hpgm.Model.init(gpa, &dev, c, B);
        defer model.deinit();
        try loadParams(gpa, &model, params_raw);
        const segs = try genHpgmPrior(gpa, &dev, &model, docs, T, out_bytes, &rng);
        try log.print("HPGM prior generation: {d:.2} bytes/segment\n", .{@as(f64, @floatFromInt(docs * T)) / @as(f64, @floatFromInt(@max(1, segs)))});
    } else return error.InvalidArgs;

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = out_bytes });
    try log.print("generated {d} docs x {d} B from {s} ({s}) -> {s}\n", .{ docs, T, run_name, m.arch, out_path });
}

fn loadParams(gpa: std.mem.Allocator, model: anytype, raw: []const u8) !void {
    if (raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
    const p = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p);
    @memcpy(std.mem.sliceAsBytes(p), raw);
    try model.setParams(p);
}

fn genDet(gpa: std.mem.Allocator, dev: *gpu.Device, model: anytype, docs: usize, T: usize, out_bytes: []u8, rng: *Rng) !void {
    const B = model.B;
    const N = B * T;
    const inputs = try gpa.alloc(i32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, N);
    defer gpa.free(targets);
    const logits = try gpa.alloc(f32, N * 256);
    defer gpa.free(logits);
    @memset(targets, 0);

    var doc: usize = 0;
    while (doc < docs) {
        const n = @min(B, docs - doc);
        @memset(inputs, 0);
        for (0..B) |b| inputs[b * T] = @intCast(cfgmod.bos);
        for (0..T) |t| {
            if (comptime @hasField(@TypeOf(model.*), "fm")) {
                if (model.c.mem.enabled()) {
                    try model.resetMem();
                    model.setMemMode(B, T, true);
                }
            }
            try model.setBatch(inputs, targets);
            try model.forward(false);
            try dev.download(f32, logits, model.logits);
            for (0..n) |b| {
                const row = logits[(b * T + t) * 256 ..][0..256];
                const byte = sampleCategorical(row, rng);
                out_bytes[(doc + b) * T + t] = byte;
                if (t + 1 < T) inputs[b * T + t + 1] = byte;
            }
        }
        doc += n;
    }
}

/// Exact O(T) KV-cached autoregressive sampling from the HPGM generative prior p(b, m, z)
/// (falls back to full-sequence genHpgmPriorSlow only when dec_segment != null).
fn genHpgmPrior(gpa: std.mem.Allocator, dev: *gpu.Device, model: *hpgm.Model, docs: usize, T: usize, out_bytes: []u8, rng: *Rng) !usize {
    if (model.c.dec_segment != null) return genHpgmPriorSlow(gpa, dev, model, docs, T, out_bytes, rng);
    const B = model.B;
    const dz: usize = model.c.d_z;
    const zpd: usize = model.c.zParamDim();
    const n_max: usize = model.c.n_max;
    var kv = try model.initKvCache(B, T);
    defer kv.deinit();

    const params = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(params);
    try model.getParams(params);
    const bpz = params[model.lay.b_pz.off..][0..zpd];
    const bp = params[model.lay.b_p.off..][0..n_max];

    const tok_cur = try gpa.alloc(i32, B);
    defer gpa.free(tok_cur);
    const seg_len_prev = try gpa.alloc(i32, B);
    defer gpa.free(seg_len_prev);
    const seg_len_cur = try gpa.alloc(i32, B);
    defer gpa.free(seg_len_cur);
    const bnd_h = try gpa.alloc(i32, B);
    defer gpa.free(bnd_h);
    const cpos_h = try gpa.alloc(i32, B);
    defer gpa.free(cpos_h);
    const act_seq = try gpa.alloc(i32, B);
    defer gpa.free(act_seq);
    const act_cpos = try gpa.alloc(i32, B);
    defer gpa.free(act_cpos);
    const lp_raw = try gpa.alloc(f32, B);
    defer gpa.free(lp_raw);
    const pz_act = try gpa.alloc(f32, B * zpd);
    defer gpa.free(pz_act);
    const z_cur_h = try gpa.alloc(f32, B * dz);
    defer gpa.free(z_cur_h);
    const logits = try gpa.alloc(f32, B * 256);
    defer gpa.free(logits);

    var total_segs: usize = 0;
    var doc: usize = 0;
    while (doc < docs) {
        const n = @min(B, docs - doc);
        @memset(tok_cur, @intCast(cfgmod.bos));
        @memset(seg_len_cur, 0);
        @memset(cpos_h, 0);
        @memset(z_cur_h, 0);
        for (0..T) |t| {
            if (t > 0) {
                for (0..B) |b| seg_len_prev[b] = seg_len_cur[b];
            }
            try model.priorEncodeAndHazard(&kv, B, t, tok_cur, seg_len_prev, lp_raw);
            var n_act: usize = 0;
            if (t == 0) {
                for (0..B) |b| {
                    act_seq[n_act] = @intCast(b);
                    act_cpos[n_act] = 0;
                    cpos_h[b] = 1;
                    seg_len_cur[b] = 0;
                    bnd_h[b] = 1;
                    n_act += 1;
                }
            } else {
                for (0..B) |b| {
                    const c_completed: usize = @intCast(seg_len_cur[b] + 1);
                    const forced = c_completed >= n_max;
                    const m: i32 = if (forced) 1 else blk: {
                        const l = lp_raw[b] + bp[c_completed - 1];
                        const p = 1.0 / (1.0 + @exp(-@as(f64, l)));
                        break :blk @intFromBool(rng.uniform() < p);
                    };
                    bnd_h[b] = m;
                    if (m == 1) {
                        act_seq[n_act] = @intCast(b);
                        act_cpos[n_act] = cpos_h[b];
                        cpos_h[b] += 1;
                        seg_len_cur[b] = 0;
                        n_act += 1;
                        if (b < n) total_segs += 1;
                    } else {
                        seg_len_cur[b] = @intCast(c_completed);
                    }
                }
            }
            if (n_act > 0) {
                try model.priorAdvanceMain(&kv, B, t, act_seq[0..n_act], act_cpos[0..n_act], pz_act[0 .. n_act * zpd]);
                for (0..n_act) |ai| {
                    const b: usize = @intCast(act_seq[ai]);
                    const base = ai * zpd;
                    const dst = b * dz;
                    if (model.c.z_cat) {
                        var mx: f32 = -std.math.inf(f32);
                        for (0..dz) |f| mx = @max(mx, pz_act[base + f] + bpz[f]);
                        var sum_p: f64 = 0;
                        for (0..dz) |f| sum_p += @exp(@as(f64, pz_act[base + f] + bpz[f] - mx));
                        var u = rng.uniform() * sum_p;
                        var pick: usize = dz - 1;
                        for (0..dz) |f| {
                            u -= @exp(@as(f64, pz_act[base + f] + bpz[f] - mx));
                            if (u <= 0) {
                                pick = f;
                                break;
                            }
                        }
                        for (0..dz) |f| z_cur_h[dst + f] = if (f == pick) 1.0 else 0.0;
                    } else {
                        for (0..dz) |f| {
                            const mu = pz_act[base + f] + bpz[f];
                            const raw = pz_act[base + dz + f] + bpz[dz + f];
                            const lsig: f32 = 4.0 * std.math.tanh(raw / 4.0);
                            z_cur_h[dst + f] = mu + @exp(lsig) * randNormal(rng);
                        }
                    }
                }
            }
            try model.priorDecodeLogits(&kv, B, t, z_cur_h, n_act > 0, bnd_h, seg_len_cur, logits);
            for (0..n) |b| {
                const byte = sampleCategorical(logits[b * 256 ..][0..256], rng);
                out_bytes[(doc + b) * T + t] = byte;
                tok_cur[b] = byte;
            }
            for (n..B) |b| tok_cur[b] = 0;
        }
        total_segs += n;
        doc += n;
    }
    return total_segs;
}

/// Exact reference autoregressive sampling from the HPGM generative prior p(b, m, z) (fallback for dec_segment != null).
fn genHpgmPriorSlow(gpa: std.mem.Allocator, dev: *gpu.Device, model: *hpgm.Model, docs: usize, T: usize, out_bytes: []u8, rng: *Rng) !usize {
    const B = model.B;
    const N = B * T;
    const dz: usize = model.c.d_z;
    const zpd: usize = model.c.zParamDim();
    const n_max: usize = model.c.n_max;
    const inputs = try gpa.alloc(i32, N);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, N);
    defer gpa.free(targets);
    const ends = try gpa.alloc(i32, N);
    defer gpa.free(ends);
    const zhat = try gpa.alloc(f32, N * dz);
    defer gpa.free(zhat);
    const logits = try gpa.alloc(f32, N * 256);
    defer gpa.free(logits);
    const pz = try gpa.alloc(f32, N * zpd);
    defer gpa.free(pz);
    const lp = try gpa.alloc(f32, N);
    defer gpa.free(lp);
    const params = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(params);
    try model.getParams(params);
    const bpz = params[model.lay.b_pz.off..][0..zpd];
    const seg_len = try gpa.alloc(usize, B);
    defer gpa.free(seg_len);
    const need_z = try gpa.alloc(bool, B);
    defer gpa.free(need_z);
    @memset(targets, 0);

    model.noise_mode = .mean;
    var total_segs: usize = 0;
    var doc: usize = 0;
    while (doc < docs) {
        const n = @min(B, docs - doc);
        @memset(inputs, 0);
        @memset(ends, 0);
        @memset(zhat, 0);
        @memset(seg_len, 0);
        for (0..B) |b| inputs[b * T] = @intCast(cfgmod.bos);

        for (0..T) |t| {
            var any_new = (t == 0);
            if (t == 0) {
                for (0..B) |b| need_z[b] = true;
            } else {
                // inputs[b*T + t] now holds b_{t-1}, so forward computes exact prior hazard lp[t-1].
                try model.setBatch(inputs, targets);
                try model.setFixedEnds(ends);
                try model.setOverrideZ(zhat);
                try model.forward(false);
                try dev.download(f32, lp, model.lp);
                for (0..B) |b| {
                    seg_len[b] += 1;
                    const forced = seg_len[b] >= n_max;
                    const m: i32 = if (forced) 1 else blk: {
                        const p = 1.0 / (1.0 + @exp(-@as(f64, lp[b * T + t - 1])));
                        break :blk @intFromBool(rng.uniform() < p);
                    };
                    ends[b * T + t - 1] = m;
                    if (m == 1) {
                        seg_len[b] = 0;
                        need_z[b] = true;
                        any_new = true;
                        if (b < n) total_segs += 1;
                    } else {
                        need_z[b] = false;
                    }
                }
            }
            if (any_new) {
                // Forward with updated ends gives exact prior p(z_j | u_j) at segment starts t.
                try model.setBatch(inputs, targets);
                try model.setFixedEnds(ends);
                try model.setOverrideZ(zhat);
                try model.forward(false);
                try dev.download(f32, pz, model.pz);
                for (0..B) |b| if (need_z[b]) {
                    const base = (b * T + t) * zpd;
                    const dst = (b * T + t) * dz;
                    if (model.c.z_cat) {
                        var mx: f32 = -std.math.inf(f32);
                        for (0..dz) |f| mx = @max(mx, pz[base + f] + bpz[f]);
                        var sum_p: f64 = 0;
                        for (0..dz) |f| sum_p += @exp(@as(f64, pz[base + f] + bpz[f] - mx));
                        var u = rng.uniform() * sum_p;
                        var pick: usize = dz - 1;
                        for (0..dz) |f| {
                            u -= @exp(@as(f64, pz[base + f] + bpz[f] - mx));
                            if (u <= 0) {
                                pick = f;
                                break;
                            }
                        }
                        for (0..dz) |f| zhat[dst + f] = if (f == pick) 1.0 else 0.0;
                    } else {
                        for (0..dz) |f| {
                            const mu = pz[base + f] + bpz[f];
                            const raw = pz[base + dz + f] + bpz[dz + f];
                            const lsig: f32 = 4.0 * std.math.tanh(raw / 4.0);
                            zhat[dst + f] = mu + @exp(lsig) * randNormal(rng);
                        }
                    }
                };
            }
            // Forward with sampled z_j gives exact decoder logits at position t.
            try model.setBatch(inputs, targets);
            try model.setFixedEnds(ends);
            try model.setOverrideZ(zhat);
            try model.forward(false);
            try dev.download(f32, logits, model.logits);
            for (0..n) |b| {
                const row = logits[(b * T + t) * 256 ..][0..256];
                const byte = sampleCategorical(row, rng);
                out_bytes[(doc + b) * T + t] = byte;
                if (t + 1 < T) inputs[b * T + t + 1] = byte;
            }
        }
        total_segs += n; // final segment of each doc
        doc += n;
    }
    return total_segs;
}
