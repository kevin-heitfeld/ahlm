//! Per-document lexicon source (`doclex`, Config.doc_lexicon): every document draws its own
//! motif pool and spells it out in a header, followed by the body, which is the ordinary
//! source process with that pool. Everything else (syllables, regime lexicons over motif ids,
//! durations, noise) is global.
//!
//! The header makes the likelihood exact: it is a prefix-free serialisation of the pool in the
//! order of its draws, so every header byte reveals one construction step, and the body given
//! the header is scored by the existing forward algorithm with the document's `Source`.
//!
//! Header grammar (separators are outside the alphabet; no noise):
//!   header  = motif{M} '\n'
//!   motif   = slot ('.' slot)* ';'
//!   slot    = syllable ('/' syllable)*        (main variant first)
//!   syllable = its characters
//!
//! Pool construction per motif (as Source.build, but without rejecting duplicate motifs, so
//! that the header probabilities are local): n_slots ~ U[slots_min, slots_max]; per slot
//! n_var = 1 with probability 1 - slot_variant_prob, else U[2, slot_variants_max]; variant
//! syllables uniform without replacement within the slot; weights main_variant_prob for the
//! first, the rest shared equally.

const std = @import("std");
const Rng = @import("../core/rng.zig").Rng;
const source = @import("source.zig");
const Source = source.Source;
const sampler = @import("sampler.zig");
const stats = @import("stats.zig");
const forward = @import("forward.zig");
const posterior = @import("posterior.zig");

pub const sep_variant: u8 = '/';
pub const sep_slot: u8 = '.';
pub const sep_motif: u8 = ';';
pub const header_end: u8 = '\n';
pub const separators = [_]u8{ sep_variant, sep_slot, sep_motif, header_end };

/// Label `syllable` value of separator bytes in the header.
pub const no_syllable: u16 = 0xFFFF;

/// A document's source: shares all tables of the base source except the motif pool, which
/// lives in its own arena (deinit frees only that).
pub const DocSource = struct {
    src: Source,
    /// -log2 P(pool) (= the header's exact code length).
    bits: f64,

    pub fn deinit(self: *DocSource) void {
        self.src.arena.deinit();
    }
};

fn variantCountProb(cfg: source.Config, n: u32) f64 {
    const V = cfg.slot_variants_max;
    if (V < 2) return if (n == 1) 1 else 0;
    if (n == 1) return 1 - cfg.slot_variant_prob;
    if (n >= 2 and n <= V) return cfg.slot_variant_prob / @as(f64, @floatFromInt(V - 1));
    return 0;
}

/// P(n_var > k | n_var >= k).
fn moreVariants(cfg: source.Config, k: u32) f64 {
    var ge: f64 = 0;
    var gt: f64 = 0;
    var n: u32 = k;
    while (n <= @max(cfg.slot_variants_max, 1)) : (n += 1) {
        const p = variantCountProb(cfg, n);
        ge += p;
        if (n > k) gt += p;
    }
    return if (ge > 0) gt / ge else 0;
}

/// P(n_slots > s | n_slots >= s) for n_slots ~ U[min, max].
fn moreSlots(cfg: source.Config, s: u32) f64 {
    if (s < cfg.motif_slots_min) return 1;
    if (s >= cfg.motif_slots_max) return 0;
    return @as(f64, @floatFromInt(cfg.motif_slots_max - s)) / @as(f64, @floatFromInt(cfg.motif_slots_max - s + 1));
}

fn variantWeight(cfg: source.Config, n_var: u32, j: u32) f64 {
    if (n_var == 1) return 1;
    return if (j == 0) cfg.main_variant_prob else (1 - cfg.main_variant_prob) / @as(f64, @floatFromInt(n_var - 1));
}

fn emptyDocSource(base: *const Source, gpa: std.mem.Allocator) !DocSource {
    var d: DocSource = .{ .src = base.*, .bits = 0 };
    d.src.arena = .init(gpa);
    d.src.motifs = try d.src.arena.allocator().alloc(source.Motif, base.cfg.n_motifs);
    d.src.max_motif_len = 0;
    return d;
}

/// Draw a document's motif pool from `rng`.
pub fn samplePool(base: *const Source, gpa: std.mem.Allocator, rng: *Rng) !DocSource {
    return samplePoolShared(base, gpa, rng, 0);
}

/// Copy motif `m` of the base source (its global spelling) into a document source.
fn copyMotif(base: *const Source, m: u32, a: std.mem.Allocator, slots: *std.ArrayList(source.Slot), variants: *std.ArrayList(source.Variant)) !source.Motif {
    const slot_off: u32 = @intCast(slots.items.len);
    for (base.motifSlots(m)) |slot| {
        const var_off: u32 = @intCast(variants.items.len);
        try variants.appendSlice(a, base.slotVariants(slot));
        try slots.append(a, .{ .var_off = var_off, .n_var = slot.n_var });
    }
    return .{ .slot_off = slot_off, .n_slots = base.motifs[m].n_slots, .max_len = base.motifs[m].max_len };
}

/// Draw a pool in which motif ids [0, n_shared) keep the base source's (global) spelling and
/// the others are drawn from `rng` (WorldStream: shared knowledge across worlds). Shared motifs
/// consume no randomness and add no bits.
pub fn samplePoolShared(base: *const Source, gpa: std.mem.Allocator, rng: *Rng, n_shared: u32) !DocSource {
    const cfg = base.cfg;
    std.debug.assert(n_shared <= cfg.n_motifs);
    var d = try emptyDocSource(base, gpa);
    errdefer d.deinit();
    const a = d.src.arena.allocator();
    var slots: std.ArrayList(source.Slot) = .empty;
    var variants: std.ArrayList(source.Variant) = .empty;
    const pick = try a.alloc(u32, cfg.n_syllables);
    const n_range = cfg.motif_slots_max - cfg.motif_slots_min + 1;
    for (d.src.motifs, 0..) |*mo, m| {
        if (m < n_shared) {
            mo.* = try copyMotif(base, @intCast(m), a, &slots, &variants);
            d.src.max_motif_len = @max(d.src.max_motif_len, mo.max_len);
            continue;
        }
        const slot_off: u32 = @intCast(slots.items.len);
        const n_slots: u32 = cfg.motif_slots_min + @as(u32, @intCast(rng.below(n_range)));
        d.bits += @log2(@as(f64, @floatFromInt(n_range)));
        var max_len: u32 = 0;
        for (0..n_slots) |_| {
            var n_var: u32 = 1;
            if (cfg.slot_variants_max >= 2 and rng.bernoulli(cfg.slot_variant_prob)) {
                n_var = 2 + @as(u32, @intCast(rng.below(cfg.slot_variants_max - 1)));
            }
            d.bits -= @log2(variantCountProb(cfg, n_var));
            for (pick, 0..) |*p, j| p.* = @intCast(j);
            const var_off: u32 = @intCast(variants.items.len);
            var slot_max: u32 = 0;
            for (0..n_var) |j| {
                const r: usize = j + @as(usize, @intCast(rng.below(pick.len - j)));
                std.mem.swap(u32, &pick[j], &pick[r]);
                d.bits += @log2(@as(f64, @floatFromInt(pick.len - j)));
                try variants.append(a, .{ .syllable = pick[j], .weight = variantWeight(cfg, n_var, @intCast(j)) });
                slot_max = @max(slot_max, base.syllables[pick[j]].len);
            }
            try slots.append(a, .{ .var_off = var_off, .n_var = n_var });
            max_len += slot_max;
        }
        mo.* = .{ .slot_off = slot_off, .n_slots = n_slots, .max_len = max_len };
        d.src.max_motif_len = @max(d.src.max_motif_len, max_len);
    }
    d.src.slots = slots.items;
    d.src.variants = variants.items;
    return d;
}

/// Write the header of a document source into `out` (and its labels, if given). Returns its
/// length.
pub fn writeHeader(d: *const Source, out: []u8, labels: ?[]sampler.Label) error{HeaderTooLong}!usize {
    var t: usize = 0;
    const put = struct {
        fn f(o: []u8, l: ?[]sampler.Label, tt: *usize, b: u8, motif: usize, syl: u16) error{HeaderTooLong}!void {
            if (tt.* >= o.len) return error.HeaderTooLong;
            o[tt.*] = b;
            if (l) |ls| ls[tt.*] = .{ .syllable = syl, .motif = @intCast(motif), .regime = 0, .flags = sampler.flag_header };
            tt.* += 1;
        }
    }.f;
    for (0..d.cfg.n_motifs) |m| {
        const slots = d.motifSlots(@intCast(m));
        for (slots, 0..) |slot, si| {
            const vars = d.slotVariants(slot);
            for (vars, 0..) |v, j| {
                for (d.syllableChars(v.syllable)) |c| try put(out, labels, &t, d.cfg.alphabet[c], m, @intCast(v.syllable));
                const sep = if (j + 1 < vars.len) sep_variant else if (si + 1 < slots.len) sep_slot else sep_motif;
                try put(out, labels, &t, sep, m, no_syllable);
            }
        }
    }
    try put(out, labels, &t, header_end, d.cfg.n_motifs - 1, no_syllable);
    return t;
}

/// Check that `bytes` starts with the serialisation of base motif `m` (as writeHeader writes
/// it); every byte is certain. Returns its length.
fn matchShared(base: *const Source, m: u32, bytes: []const u8, nll: ?[]f32) error{InvalidHeader}!usize {
    var t: usize = 0;
    const slots = base.motifSlots(m);
    for (slots, 0..) |slot, si| {
        const vars = base.slotVariants(slot);
        for (vars, 0..) |v, j| {
            for (base.syllableChars(v.syllable)) |c| {
                if (t >= bytes.len or bytes[t] != base.cfg.alphabet[c]) return error.InvalidHeader;
                if (nll) |x| x[t] = 0;
                t += 1;
            }
            const sep = if (j + 1 < vars.len) sep_variant else if (si + 1 < slots.len) sep_slot else sep_motif;
            if (t >= bytes.len or bytes[t] != sep) return error.InvalidHeader;
            if (nll) |x| x[t] = 0;
            t += 1;
        }
    }
    return t;
}

pub const Parsed = struct {
    doc: DocSource,
    /// Header length in bytes.
    len: usize,
};

/// Parse a document's header: rebuilds the document source and writes the exact per-byte
/// code lengths -log2 p(b_t | b_<t) of the header bytes into `nll[0..len]` (if given).
pub fn parseHeader(base: *const Source, gpa: std.mem.Allocator, bytes: []const u8, nll: ?[]f32) !Parsed {
    return parseHeaderShared(base, gpa, bytes, nll, 0);
}

/// parseHeader for pools whose motif ids [0, n_shared) have the base source's spelling
/// (samplePoolShared). The coder knows these spellings: their header bytes are certain
/// (0 bits), and any other byte there has probability 0 (error.InvalidHeader).
pub fn parseHeaderShared(base: *const Source, gpa: std.mem.Allocator, bytes: []const u8, nll: ?[]f32, n_shared: u32) !Parsed {
    const cfg = base.cfg;
    std.debug.assert(n_shared <= cfg.n_motifs);
    var d = try emptyDocSource(base, gpa);
    errdefer d.deinit();
    const a = d.src.arena.allocator();
    var slots: std.ArrayList(source.Slot) = .empty;
    var variants: std.ArrayList(source.Variant) = .empty;
    const used = try a.alloc(bool, cfg.n_syllables);
    var t: usize = 0;
    for (d.src.motifs, 0..) |*mo, m| {
        if (m < n_shared) {
            t += try matchShared(base, @intCast(m), bytes[t..], if (nll) |v| v[t..] else null);
            mo.* = try copyMotif(base, @intCast(m), a, &slots, &variants);
            d.src.max_motif_len = @max(d.src.max_motif_len, mo.max_len);
            continue;
        }
        const slot_off: u32 = @intCast(slots.items.len);
        var n_slots: u32 = 0;
        var max_len: u32 = 0;
        while (true) { // slots
            @memset(used, false);
            const var_off: u32 = @intCast(variants.items.len);
            var n_var: u32 = 0;
            var slot_max: u32 = 0;
            var sep: u8 = 0;
            while (true) { // variants
                // read one syllable and its separator
                const start = t;
                var syl: ?u32 = null;
                while (true) {
                    if (t >= bytes.len) return error.InvalidHeader;
                    const x = bytes[t];
                    const plen = t - start;
                    var cand: u32 = 0;
                    var ext: u32 = 0;
                    var complete: ?u32 = null;
                    const ax = base.alpha_index[x];
                    for (0..cfg.n_syllables) |s| {
                        if (used[s]) continue;
                        const ch = base.syllableChars(@intCast(s));
                        if (ch.len < plen) continue;
                        var ok = true;
                        for (0..plen) |i| ok = ok and cfg.alphabet[ch[i]] == bytes[start + i];
                        if (!ok) continue;
                        cand += 1;
                        if (ch.len == plen) complete = @intCast(s) else if (ax != source.not_in_alphabet and ch[plen] == ax) ext += 1;
                    }
                    var p: f64 = 0;
                    if (ax != source.not_in_alphabet) {
                        if (cand > 0) p = @as(f64, @floatFromInt(ext)) / @as(f64, @floatFromInt(cand));
                    } else if (complete != null) {
                        const more_v = moreVariants(cfg, n_var + 1);
                        const more_s = moreSlots(cfg, n_slots + 1);
                        const ps: f64 = switch (x) {
                            sep_variant => more_v,
                            sep_slot => (1 - more_v) * more_s,
                            sep_motif => (1 - more_v) * (1 - more_s),
                            else => 0,
                        };
                        p = ps / @as(f64, @floatFromInt(cand));
                    }
                    if (!(p > 0)) return error.InvalidHeader;
                    if (nll) |v| v[t] = @floatCast(-@log2(p));
                    d.bits -= @log2(p);
                    t += 1;
                    if (ax == source.not_in_alphabet) {
                        syl = complete;
                        sep = x;
                        break;
                    }
                }
                const s = syl.?;
                used[s] = true;
                try variants.append(a, .{ .syllable = s, .weight = 0 });
                n_var += 1;
                slot_max = @max(slot_max, base.syllables[s].len);
                if (sep != sep_variant) break;
            }
            for (variants.items[var_off..], 0..) |*v, j| v.weight = variantWeight(cfg, n_var, @intCast(j));
            try slots.append(a, .{ .var_off = var_off, .n_var = n_var });
            n_slots += 1;
            max_len += slot_max;
            if (sep == sep_motif) break;
        }
        mo.* = .{ .slot_off = slot_off, .n_slots = n_slots, .max_len = max_len };
        d.src.max_motif_len = @max(d.src.max_motif_len, max_len);
    }
    if (t >= bytes.len or bytes[t] != header_end) return error.InvalidHeader;
    if (nll) |v| v[t] = 0; // the header end is certain after the last motif
    t += 1;
    d.src.slots = slots.items;
    d.src.variants = variants.items;
    return .{ .doc = d, .len = t };
}

/// Sample one doclex document: pool, header, then the body. The result's choice bits cover
/// the body, `header_bits` the pool.
pub fn sampleDoc(base: *const Source, gpa: std.mem.Allocator, rng: *Rng, bytes: []u8, labels: []sampler.Label, acc: ?*stats.Accum) !stats.DocResult {
    var d = try samplePool(base, gpa, rng);
    defer d.deinit();
    const H = try writeHeader(&d.src, bytes, labels);
    if (H >= bytes.len) return error.HeaderTooLong;
    var res = sampler.sampleDoc(&d.src, rng, bytes[H..], labels[H..], acc);
    res.segments[0] = @intCast(bytes.len);
    res.header_bits = d.bits;
    res.header_len = @intCast(H);
    return res;
}

/// Exact scoring of one doclex document: header code lengths from the parser, the body with the
/// document's source (forward, or forward-backward when `post` is given; header positions get
/// zero boundary marginals).
pub const Score = struct {
    bits: f64,
    header_bits: f64,
    header_len: usize,
};

pub fn score(base: *const Source, gpa: std.mem.Allocator, bytes: []const u8, nll: ?[]f32, post: ?[]posterior.Marginals) !Score {
    var parsed = try parseHeader(base, gpa, bytes, nll);
    defer parsed.doc.deinit();
    const H = parsed.len;
    var lay = try forward.Layout.init(gpa, &parsed.doc.src);
    defer lay.deinit();
    const body = bytes[H..];
    const body_nll: ?[]f32 = if (nll) |v| v[H..] else null;
    var body_bits: f64 = 0;
    if (post) |out| {
        @memset(out[0..H], @splat(0));
        var pw = try posterior.Posterior.init(gpa, &lay);
        defer pw.deinit();
        try pw.ensureCapacity(body.len);
        body_bits = (try pw.run(body, body_nll, out[H..])).bits;
    } else {
        var fw = try forward.Forward.init(gpa, &lay);
        defer fw.deinit();
        body_bits = fw.run(body, body_nll).bits;
    }
    return .{ .bits = parsed.doc.bits + body_bits, .header_bits = parsed.doc.bits, .header_len = H };
}

// ------------------------------------------------------------------ tests

const testing = std.testing;

test "doclex header: parse inverts write, code lengths equal the pool bits" {
    const gpa = testing.allocator;
    var base = try Source.build(gpa, .doclex, 1);
    defer base.deinit();
    var buf: [4096]u8 = undefined;
    var labels: [4096]sampler.Label = undefined;
    var nll: [4096]f32 = undefined;
    for (0..20) |i| {
        var rng = Rng.derive(7, 0, i);
        var d = try samplePool(&base, gpa, &rng);
        defer d.deinit();
        const H = try writeHeader(&d.src, &buf, &labels);
        try testing.expectEqual(header_end, buf[H - 1]);
        var p = try parseHeader(&base, gpa, buf[0..H], &nll);
        defer p.doc.deinit();
        try testing.expectEqual(H, p.len);
        try testing.expectApproxEqRel(d.bits, p.doc.bits, 1e-12);
        var s: f64 = 0;
        for (nll[0..H]) |x| s += x;
        try testing.expectApproxEqRel(d.bits, s, 1e-5);
        try testing.expectEqual(d.src.max_motif_len, p.doc.src.max_motif_len);
        for (0..base.cfg.n_motifs) |m| {
            const sa = d.src.motifSlots(@intCast(m));
            const sb = p.doc.src.motifSlots(@intCast(m));
            try testing.expectEqual(sa.len, sb.len);
            for (sa, sb) |x, y| {
                const va = d.src.slotVariants(x);
                const vb = p.doc.src.slotVariants(y);
                try testing.expectEqual(va.len, vb.len);
                for (va, vb) |u, w| {
                    try testing.expectEqual(u.syllable, w.syllable);
                    try testing.expectEqual(u.weight, w.weight);
                }
            }
        }
    }
}

/// Enumerate every header of the tiny doclex source (all pools) and sum their probabilities;
/// optionally collect the complete headers (caller frees them).
pub fn enumerate(base: *const Source, gpa: std.mem.Allocator, prefix: *std.ArrayList(u8), depth: usize, total: *f64, n_shared: u32, out: ?*std.ArrayList([]u8)) !void {
    // extend the prefix byte by byte; a complete header is detected by a successful parse
    if (depth > 64) return error.TooDeep;
    var p = parseHeaderShared(base, gpa, prefix.items, null, n_shared) catch |e| switch (e) {
        error.InvalidHeader => {
            // incomplete: try every continuation that keeps it a valid prefix
            for ([_][]const u8{ base.cfg.alphabet, &separators }) |set| for (set) |c| {
                try prefix.append(gpa, c);
                if (validPrefix(base, gpa, prefix.items, n_shared)) try enumerate(base, gpa, prefix, depth + 1, total, n_shared, out);
                _ = prefix.pop();
            };
            return;
        },
        else => return e,
    };
    defer p.doc.deinit();
    if (p.len == prefix.items.len) {
        total.* += std.math.exp2(-p.doc.bits);
        if (out) |o| try o.append(gpa, try gpa.dupe(u8, prefix.items));
    }
}

/// A prefix is valid if its bytes so far have non-zero probability: parse with a sentinel and
/// check that the failure happens only at the end.
fn validPrefix(base: *const Source, gpa: std.mem.Allocator, prefix: []const u8, n_shared: u32) bool {
    const nll = gpa.alloc(f32, prefix.len + 1) catch return false;
    defer gpa.free(nll);
    @memset(nll, std.math.nan(f32));
    var p = parseHeaderShared(base, gpa, prefix, nll, n_shared) catch {
        // the parser writes code lengths for every byte it accepted
        for (nll[0..prefix.len]) |x| if (std.math.isNan(x)) return false;
        return true;
    };
    defer p.doc.deinit();
    return p.len == prefix.len;
}

test "doclex header probabilities sum to one over all pools (tiny source)" {
    const gpa = testing.allocator;
    var base = try Source.build(gpa, .tiny_doclex, 2);
    defer base.deinit();
    var prefix: std.ArrayList(u8) = .empty;
    defer prefix.deinit(gpa);
    var total: f64 = 0;
    try enumerate(&base, gpa, &prefix, 0, &total, 0, null);
    try testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);
}

test "doclex header with shared spellings: sums to one, shared bytes cost nothing, round trip" {
    const gpa = testing.allocator;
    var base = try Source.build(gpa, .tiny_doclex, 2);
    defer base.deinit();
    // tiny: one of the two motifs shared; the sum runs over the other motif's spellings only
    {
        var prefix: std.ArrayList(u8) = .empty;
        defer prefix.deinit(gpa);
        var total: f64 = 0;
        try enumerate(&base, gpa, &prefix, 0, &total, 1, null);
        try testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);
        // all shared: a single header with probability one
        total = 0;
        try enumerate(&base, gpa, &prefix, 0, &total, 2, null);
        try testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);
    }
    var full = try Source.build(gpa, .doclex, 1);
    defer full.deinit();
    var buf: [4096]u8 = undefined;
    var nll: [4096]f32 = undefined;
    for ([_]u32{ 0, 12, 24, 48 }) |n_shared| {
        for (0..5) |i| {
            var rng = Rng.derive(9, n_shared, i);
            var d = try samplePoolShared(&full, gpa, &rng, n_shared);
            defer d.deinit();
            const H = try writeHeader(&d.src, &buf, null);
            var p = try parseHeaderShared(&full, gpa, buf[0..H], &nll, n_shared);
            defer p.doc.deinit();
            try testing.expectEqual(H, p.len);
            try testing.expectApproxEqRel(d.bits, p.doc.bits, 1e-12);
            // the shared motifs are the base spellings, their header bytes cost 0 bits
            var t: usize = 0;
            for (0..n_shared) |m| {
                try testing.expectEqual(full.motifs[m].n_slots, d.src.motifs[m].n_slots);
                const len = try matchShared(&full, @intCast(m), buf[t..H], null);
                for (nll[t..][0..len]) |x| try testing.expectEqual(@as(f32, 0), x);
                t += len;
            }
            if (n_shared == full.cfg.n_motifs) try testing.expectEqual(@as(f64, 0), d.bits);
            // a header that changes a shared spelling has probability zero
            if (n_shared > 0) {
                buf[0] = if (buf[0] == 'a') 'b' else 'a';
                try testing.expectError(error.InvalidHeader, parseHeaderShared(&full, gpa, buf[0..H], null, n_shared));
            }
        }
    }
}

test "doclex document: exact bits match brute force on the tiny source, labels mark the header" {
    const gpa = testing.allocator;
    var base = try Source.build(gpa, .tiny_doclex, 2);
    defer base.deinit();
    // short documents: the brute-force enumeration is exponential in the body length
    var bytes: [18]u8 = undefined;
    var labels: [18]sampler.Label = undefined;
    var nll: [18]f32 = undefined;
    var checked: usize = 0;
    for (0..200) |i| {
        var rng = Rng.derive(3, 1, i);
        const res = sampleDoc(&base, gpa, &rng, &bytes, &labels, null) catch |e| switch (e) {
            error.HeaderTooLong => continue,
            else => return e,
        };
        const H: usize = res.header_len;
        for (labels[0..H]) |l| try testing.expect(l.flags & sampler.flag_header != 0);
        for (labels[H..]) |l| try testing.expect(l.flags & sampler.flag_header == 0);
        const sc = try score(&base, gpa, &bytes, &nll, null);
        try testing.expectEqual(H, sc.header_len);
        try testing.expectApproxEqRel(res.header_bits, sc.header_bits, 1e-12);
        var p = try parseHeader(&base, gpa, &bytes, null);
        defer p.doc.deinit();
        const brute = forward.bruteForceProb(&p.doc.src, bytes[H..]);
        try testing.expectApproxEqRel(sc.bits, res.header_bits - @log2(brute), 1e-9);
        var s: f64 = 0;
        for (nll) |x| s += x;
        try testing.expectApproxEqRel(sc.bits, s, 1e-5);
        checked += 1;
        if (checked == 12) break;
    }
    try testing.expect(checked >= 12);
}
