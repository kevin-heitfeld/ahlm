//! Per-split statistics: per-level choice bits, segment counts, timescales and duration
//! histograms of the true hierarchy, plus exact likelihood aggregates for scored splits.
//! One `Accum` exists per worker thread; they are merged after the parallel loop.

const std = @import("std");
const Source = @import("source.zig").Source;
const sampler = @import("sampler.zig");

pub const n_levels = 5; // index 0 = bytes, 1 = syllable, 2 = motif, 3 = regime, 4 = topic
pub const n_calib_bins = 10;

/// Quality of the exact posterior boundary marginals against the sampled true boundaries
/// for one level. The exact posterior is the Bayes-optimal boundary detector given the
/// bytes; these numbers are the oracle targets for boundary recovery (E0, gate G0).
pub const OracleLevel = struct {
    positions: u64 = 0,
    true_boundaries: u64 = 0,
    expected_boundaries: f64 = 0,
    /// Decisions at threshold 0.5.
    tp: u64 = 0,
    fp: u64 = 0,
    fn_: u64 = 0,
    log_loss_bits: f64 = 0,
    brier: f64 = 0,
    /// Calibration: per bin of predicted probability, count, sum of p and sum of labels.
    bin_n: [n_calib_bins]u64 = @splat(0),
    bin_p: [n_calib_bins]f64 = @splat(0),
    bin_y: [n_calib_bins]f64 = @splat(0),

    pub fn add(o: *OracleLevel, p_raw: f32, y: bool) void {
        const p: f64 = std.math.clamp(@as(f64, p_raw), 0, 1);
        const yf: f64 = if (y) 1 else 0;
        o.positions += 1;
        if (y) o.true_boundaries += 1;
        o.expected_boundaries += p;
        const pred = p >= 0.5;
        if (pred and y) o.tp += 1;
        if (pred and !y) o.fp += 1;
        if (!pred and y) o.fn_ += 1;
        const pc = std.math.clamp(p, 1e-12, 1 - 1e-12);
        o.log_loss_bits -= if (y) @log2(pc) else @log2(1 - pc);
        o.brier += (p - yf) * (p - yf);
        const bin: usize = @min(n_calib_bins - 1, @as(usize, @intFromFloat(p * n_calib_bins)));
        o.bin_n[bin] += 1;
        o.bin_p[bin] += p;
        o.bin_y[bin] += yf;
    }

    pub fn merge(o: *OracleLevel, x: *const OracleLevel) void {
        o.positions += x.positions;
        o.true_boundaries += x.true_boundaries;
        o.expected_boundaries += x.expected_boundaries;
        o.tp += x.tp;
        o.fp += x.fp;
        o.fn_ += x.fn_;
        o.log_loss_bits += x.log_loss_bits;
        o.brier += x.brier;
        for (0..n_calib_bins) |i| {
            o.bin_n[i] += x.bin_n[i];
            o.bin_p[i] += x.bin_p[i];
            o.bin_y[i] += x.bin_y[i];
        }
    }

    pub fn precision(o: *const OracleLevel) f64 {
        return ratio(o.tp, o.tp + o.fp);
    }

    pub fn recall(o: *const OracleLevel) f64 {
        return ratio(o.tp, o.tp + o.fn_);
    }

    pub fn f1(o: *const OracleLevel) f64 {
        return ratio(2 * o.tp, 2 * o.tp + o.fp + o.fn_);
    }

    fn ratio(a: u64, b: u64) f64 {
        return if (b == 0) std.math.nan(f64) else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
    }
};

/// Result for a single document.
pub const DocResult = struct {
    /// Exact -log2 p(b_1:N) under the source; NaN when the split is not scored.
    bits_marginal: f64 = std.math.nan(f64),
    /// -log2 p(b_1:N, z) along the sampled latent path, split by level. Index 0 is the
    /// byte emission (noise) term, 1..4 are the syllable-variant, motif, regime and topic
    /// choices (regime choices include key and duration-hazard decisions; topic choices are
    /// the switch decisions at regime ends and the initial topic).
    choice_bits: [n_levels]f64 = @splat(0),
    /// Number of segments that start inside the document (index 1..4; index 0 = bytes).
    segments: [n_levels]u32 = @splat(0),
    /// doclex: header length and -log2 P(pool) (the header's exact code length, which is also
    /// its joint code length: the header determines the pool).
    header_len: u32 = 0,
    header_bits: f64 = 0,

    pub fn bitsJoint(r: DocResult) f64 {
        var s: f64 = r.header_bits;
        for (r.choice_bits) |b| s += b;
        return s;
    }
};

pub const Accum = struct {
    docs: u64 = 0,
    bytes: u64 = 0,
    choice_bits: [n_levels]f64 = @splat(0),
    segments: [n_levels]u64 = @splat(0),
    /// Histograms of complete segments: number of children / length in bytes.
    hist_children: [n_levels][]u64,
    hist_bytes: [n_levels][]u64,

    /// doclex headers (all documents / scored documents).
    header_bytes: u64 = 0,
    header_bits: f64 = 0,
    scored_header_bytes: u64 = 0,
    scored_header_bits: f64 = 0,

    scored_docs: u64 = 0,
    bits_marginal: f64 = 0,
    bits_marginal_sq_per_doc: f64 = 0, // sum of (bits/N)^2, for the standard error
    bits_second_half: f64 = 0,
    bytes_second_half: u64 = 0,
    /// Exact per-byte predictive bits averaged into position bins.
    pos_bins: []f64,
    pos_bin_width: usize,

    /// Oracle boundary quality per level (index 0 = syllable, 1 = motif, 2 = regime, 3 = topic;
    /// the topic level only for sources with more than one topic).
    oracle: [4]OracleLevel = @splat(.{}),

    pub fn init(gpa: std.mem.Allocator, src: *const Source, doc_len: usize, n_pos_bins: usize) !Accum {
        const cfg = src.cfg;
        // Topic durations are unbounded (geometric in regimes); their histograms are capped.
        // Geometric regime and topic durations are unbounded; their histograms are capped.
        const n3: usize = if (cfg.regime_geometric) 256 else cfg.regime_len_max;
        const max_children = [n_levels]usize{ 0, cfg.syllable_len_max, cfg.motif_slots_max, n3, 256 };
        // per-document pools (doclex) can have longer motifs than the global one
        const max_motif = if (cfg.doc_lexicon) cfg.motif_slots_max * cfg.syllable_len_max else src.max_motif_len;
        const max_bytes = [n_levels]usize{ 0, cfg.syllable_len_max, max_motif, n3 * max_motif, doc_len };
        var self: Accum = .{
            .hist_children = undefined,
            .hist_bytes = undefined,
            .pos_bins = undefined,
            .pos_bin_width = @max(1, std.math.divCeil(usize, doc_len, @max(1, n_pos_bins)) catch 1),
        };
        for (0..n_levels) |l| {
            self.hist_children[l] = try gpa.alloc(u64, max_children[l] + 1);
            @memset(self.hist_children[l], 0);
            self.hist_bytes[l] = try gpa.alloc(u64, max_bytes[l] + 1);
            @memset(self.hist_bytes[l], 0);
        }
        self.pos_bins = try gpa.alloc(f64, std.math.divCeil(usize, doc_len, self.pos_bin_width) catch 1);
        @memset(self.pos_bins, 0);
        return self;
    }

    pub fn deinit(self: *Accum, gpa: std.mem.Allocator) void {
        for (0..n_levels) |l| {
            gpa.free(self.hist_children[l]);
            gpa.free(self.hist_bytes[l]);
        }
        gpa.free(self.pos_bins);
    }

    pub fn recordSegment(self: *Accum, level: usize, children: usize, n_bytes: usize) void {
        const hc = self.hist_children[level];
        const hb = self.hist_bytes[level];
        hc[@min(children, hc.len - 1)] += 1;
        hb[@min(n_bytes, hb.len - 1)] += 1;
    }

    pub fn addDoc(self: *Accum, r: DocResult, doc_len: usize, nll: ?[]const f32) void {
        self.docs += 1;
        self.bytes += doc_len;
        self.header_bytes += r.header_len;
        self.header_bits += r.header_bits;
        for (0..n_levels) |l| {
            self.choice_bits[l] += r.choice_bits[l];
            self.segments[l] += r.segments[l];
        }
        if (nll) |v| {
            self.scored_docs += 1;
            self.scored_header_bytes += r.header_len;
            self.scored_header_bits += r.header_bits;
            self.bits_marginal += r.bits_marginal;
            const bpb = r.bits_marginal / @as(f64, @floatFromInt(doc_len));
            self.bits_marginal_sq_per_doc += bpb * bpb;
            const half = doc_len / 2;
            for (v, 0..) |x, t| {
                self.pos_bins[t / self.pos_bin_width] += x;
                if (t >= half) self.bits_second_half += x;
            }
            self.bytes_second_half += doc_len - half;
        }
    }

    pub fn merge(self: *Accum, o: *const Accum) void {
        self.docs += o.docs;
        self.bytes += o.bytes;
        for (0..n_levels) |l| {
            self.choice_bits[l] += o.choice_bits[l];
            self.segments[l] += o.segments[l];
            for (self.hist_children[l], o.hist_children[l]) |*a, b| a.* += b;
            for (self.hist_bytes[l], o.hist_bytes[l]) |*a, b| a.* += b;
        }
        self.header_bytes += o.header_bytes;
        self.header_bits += o.header_bits;
        self.scored_header_bytes += o.scored_header_bytes;
        self.scored_header_bits += o.scored_header_bits;
        self.scored_docs += o.scored_docs;
        self.bits_marginal += o.bits_marginal;
        self.bits_marginal_sq_per_doc += o.bits_marginal_sq_per_doc;
        self.bits_second_half += o.bits_second_half;
        self.bytes_second_half += o.bytes_second_half;
        for (self.pos_bins, o.pos_bins) |*a, b| a.* += b;
        for (&self.oracle, &o.oracle) |*a, *b| a.merge(b);
    }

    /// Compare posterior boundary marginals of one document with its true labels. The
    /// level-3/4 decisions after the last byte lie beyond the horizon (label 0), so the last
    /// byte is excluded at levels 3 and 4.
    pub fn addOracle(self: *Accum, post: []const [4]f32, labels: []const sampler.Label, topics: bool) void {
        const flags = [4]u8{ sampler.flag_end_l1, sampler.flag_end_l2, sampler.flag_end_l3, sampler.flag_end_l4 };
        const n_lev: usize = if (topics) 4 else 3;
        for (post, labels, 0..) |p, lab, t| {
            for (0..n_lev) |l| {
                if (l >= 2 and t + 1 == post.len) continue;
                self.oracle[l].add(p[l], lab.flags & flags[l] != 0);
            }
        }
    }

    pub fn scoredBytes(self: *const Accum, doc_len: usize) u64 {
        return self.scored_docs * doc_len;
    }
};
