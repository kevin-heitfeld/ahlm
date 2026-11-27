//! Per-split statistics: per-level choice bits, segment counts, timescales and duration
//! histograms of the true hierarchy, plus exact likelihood aggregates for scored splits.
//! One `Accum` exists per worker thread; they are merged after the parallel loop.

const std = @import("std");
const Source = @import("source.zig").Source;

pub const n_levels = 4; // index 0 = bytes, 1 = syllable, 2 = motif, 3 = regime

/// Result for a single document.
pub const DocResult = struct {
    /// Exact -log2 p(b_1:N) under the source; NaN when the split is not scored.
    bits_marginal: f64 = std.math.nan(f64),
    /// -log2 p(b_1:N, z) along the sampled latent path, split by level. Index 0 is the
    /// byte emission (noise) term, 1..3 are the syllable-variant, motif and regime
    /// choices (regime choices include key and duration-hazard decisions).
    choice_bits: [n_levels]f64 = @splat(0),
    /// Number of segments that start inside the document (index 1..3; index 0 = bytes).
    segments: [n_levels]u32 = @splat(0),

    pub fn bitsJoint(r: DocResult) f64 {
        var s: f64 = 0;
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

    scored_docs: u64 = 0,
    bits_marginal: f64 = 0,
    bits_marginal_sq_per_doc: f64 = 0, // sum of (bits/N)^2, for the standard error
    bits_second_half: f64 = 0,
    bytes_second_half: u64 = 0,
    /// Exact per-byte predictive bits averaged into position bins.
    pos_bins: []f64,
    pos_bin_width: usize,

    pub fn init(gpa: std.mem.Allocator, src: *const Source, doc_len: usize, n_pos_bins: usize) !Accum {
        const cfg = src.cfg;
        const max_children = [n_levels]usize{ 0, cfg.syllable_len_max, cfg.motif_slots_max, cfg.regime_len_max };
        const max_bytes = [n_levels]usize{ 0, cfg.syllable_len_max, src.max_motif_len, @as(usize, cfg.regime_len_max) * src.max_motif_len };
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
        for (0..n_levels) |l| {
            self.choice_bits[l] += r.choice_bits[l];
            self.segments[l] += r.segments[l];
        }
        if (nll) |v| {
            self.scored_docs += 1;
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
        self.scored_docs += o.scored_docs;
        self.bits_marginal += o.bits_marginal;
        self.bits_marginal_sq_per_doc += o.bits_marginal_sq_per_doc;
        self.bits_second_half += o.bits_second_half;
        self.bytes_second_half += o.bytes_second_half;
        for (self.pos_bins, o.pos_bins) |*a, b| a.* += b;
    }

    pub fn scoredBytes(self: *const Accum, doc_len: usize) u64 {
        return self.scored_docs * doc_len;
    }
};
