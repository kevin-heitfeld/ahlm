//! Ancestral sampler for the synthetic source. Produces the byte string together with the
//! complete ground truth: per-byte labels (syllable, motif, regime, boundary flags) and the
//! exact log-probability of every latent choice, split by level.
//!
//! A document is the first N bytes of a stream started from the initial state. Latent
//! decisions that would only affect bytes after position N (e.g. the regime hazard after a
//! motif that ends exactly at byte N) are not taken, so Sum_z p(b, z) = p(b_1:N), which is
//! exactly what forward.zig computes.

const std = @import("std");
const Rng = @import("../core/rng.zig").Rng;
const source = @import("source.zig");
const Source = source.Source;
const stats = @import("stats.zig");

/// Per-byte ground-truth record, stored little-endian in `<split>.labels` (6 bytes).
pub const Label = extern struct {
    /// Global syllable id (index into the syllable inventory) of the intended syllable.
    syllable: u16,
    /// Global motif id.
    motif: u16,
    /// Regime id.
    regime: u8,
    flags: u8,
};

pub const flag_end_l1: u8 = 1 << 0; // a syllable (level-1 segment) ends with this byte
pub const flag_end_l2: u8 = 1 << 1; // a motif (level-2 segment) ends with this byte
pub const flag_end_l3: u8 = 1 << 2; // a regime (level-3 segment) ends with this byte
pub const flag_noise: u8 = 1 << 3; // byte differs from the intended character
pub const flag_repeat: u8 = 1 << 4; // motif was produced by the key-repeat branch
pub const flag_regime_start: u8 = 1 << 5; // first byte of a regime

comptime {
    std.debug.assert(@sizeOf(Label) == 6);
}

inline fn nlog2(p: f64) f64 {
    return -@log2(p);
}

/// Fill `bytes` (length N) and `labels` with one document. Complete segments are recorded
/// in `acc` (if given). Returns per-level choice bits and segment counts.
pub fn sampleDoc(src: *const Source, rng: *Rng, bytes: []u8, labels: []Label, acc: ?*stats.Accum) stats.DocResult {
    std.debug.assert(bytes.len == labels.len);
    const N = bytes.len;
    var res: stats.DocResult = .{};
    res.segments[0] = @intCast(N);
    if (N == 0) return res;

    const cfg = src.cfg;
    const R = cfg.n_regimes;
    const Lx = cfg.lexicon_size;
    const A = src.alphabetSize();
    var t: usize = 0;
    var r: u32 = 0;
    var first = true;

    while (true) {
        // ---- level 3: open a regime, draw its key motif ----
        if (first) {
            r = @intCast(rng.categorical(src.regime_init, 1.0));
            res.choice_bits[3] += nlog2(src.regime_init[r]);
            first = false;
        } else {
            const row = src.regime_trans[r * R ..][0..R];
            r = @intCast(rng.categorical(row, 1.0));
            res.choice_bits[3] += nlog2(row[r]);
        }
        const k: u32 = @intCast(rng.categorical(src.lexicon_prob[r * Lx ..][0..Lx], 1.0));
        res.choice_bits[3] += nlog2(src.keyProb(r, k));
        res.segments[3] += 1;
        const regime_start = t;
        var completed: u32 = 0;

        while (true) {
            // ---- level 2: choose a motif ----
            const repeat = rng.bernoulli(cfg.repeat_prob);
            const m: u32 = if (repeat) src.keyMotif(r, k) else src.lexicon[r * Lx + rng.categorical(src.lexicon_prob[r * Lx ..][0..Lx], 1.0)];
            res.choice_bits[2] += nlog2(src.motifChoiceProb(r, k, m));
            res.segments[2] += 1;
            const motif_start = t;
            const slots = src.motifSlots(m);

            for (slots, 0..) |slot, i| {
                // ---- level 1: choose a syllable variant ----
                const vars = src.slotVariants(slot);
                var v: usize = 0;
                if (vars.len > 1) {
                    var w: [64]f64 = undefined;
                    for (vars, 0..) |x, j| w[j] = x.weight;
                    v = rng.categorical(w[0..vars.len], 1.0);
                    res.choice_bits[1] += nlog2(vars[v].weight);
                }
                res.segments[1] += 1;
                const syl = vars[v].syllable;
                const chars = src.syllableChars(syl);
                const last_slot = i + 1 == slots.len;

                // ---- level 0: emit bytes with substitution noise ----
                for (chars, 0..) |c, j| {
                    var b = cfg.alphabet[c];
                    if (rng.bernoulli(cfg.noise_prob)) b = cfg.alphabet[@intCast(rng.below(A))];
                    res.choice_bits[0] += nlog2(src.emission(b, c));
                    var flags: u8 = 0;
                    if (b != cfg.alphabet[c]) flags |= flag_noise;
                    if (repeat) flags |= flag_repeat;
                    if (t == regime_start) flags |= flag_regime_start;
                    const syl_end = j + 1 == chars.len;
                    if (syl_end) flags |= flag_end_l1;
                    if (syl_end and last_slot) flags |= flag_end_l2;
                    bytes[t] = b;
                    labels[t] = .{ .syllable = @intCast(syl), .motif = @intCast(m), .regime = @intCast(r), .flags = flags };
                    t += 1;
                    if (syl_end) {
                        if (acc) |a| a.recordSegment(1, chars.len, chars.len);
                        if (last_slot) {
                            if (acc) |a| a.recordSegment(2, slots.len, t - motif_start);
                        }
                    }
                    if (t == N) return res; // horizon reached; later decisions are not part of z
                }
            }

            // ---- level 3: duration hazard after the completed motif ----
            completed += 1;
            const h = src.hazardAt(r, completed);
            const end = if (h >= 1) true else if (h <= 0) false else rng.bernoulli(h);
            if (h > 0 and h < 1) res.choice_bits[3] += nlog2(if (end) h else 1 - h);
            if (end) {
                labels[t - 1].flags |= flag_end_l3;
                if (acc) |a| a.recordSegment(3, completed, t - regime_start);
                break;
            }
        }
    }
}

test "sampler is deterministic and labels are nested" {
    const gpa = std.testing.allocator;
    var src = try Source.build(gpa, .default, 3);
    defer src.deinit();
    var b1: [2048]u8 = undefined;
    var b2: [2048]u8 = undefined;
    var l1: [2048]Label = undefined;
    var l2: [2048]Label = undefined;
    var r1 = Rng.derive(5, 0, 0);
    var r2 = Rng.derive(5, 0, 0);
    const res1 = sampleDoc(&src, &r1, &b1, &l1, null);
    const res2 = sampleDoc(&src, &r2, &b2, &l2, null);
    try std.testing.expectEqualSlices(u8, &b1, &b2);
    try std.testing.expectEqual(res1.bitsJoint(), res2.bitsJoint());
    for (l1) |lab| {
        // nesting: a level-l boundary is also a level-(l-1) boundary
        if (lab.flags & flag_end_l3 != 0) try std.testing.expect(lab.flags & flag_end_l2 != 0);
        if (lab.flags & flag_end_l2 != 0) try std.testing.expect(lab.flags & flag_end_l1 != 0);
        try std.testing.expect(src.alpha_index[b1[0]] != source.not_in_alphabet);
    }
}
