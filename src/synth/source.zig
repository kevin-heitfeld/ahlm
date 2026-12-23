//! Synthetic hierarchical semi-Markov source with a known three-level hierarchy
//! (HPGM v0.2, Section 8.1).
//!
//! Levels (bytes are level 0):
//!   level 3  regime   - slow "topic" states. A regime lasts a content-independent,
//!                       semi-Markov number of motifs (shifted-Poisson duration, capped at
//!                       `regime_len_max`, expressed as a hazard). At regime start a *key
//!                       motif* is drawn from the regime lexicon; later motif slots repeat
//!                       the key with probability `repeat_prob` (long-range dependency).
//!   level 2  motif    - drawn from a regime-dependent Zipf lexicon. Lexicons of different
//!                       regimes overlap, so a motif alone does not identify the regime.
//!                       A motif is a fixed sequence of 2..4 syllable *slots*.
//!   level 1  syllable - each slot has 1..3 alternative syllables (variants); the variant
//!                       is a stochastic level-1 choice. Syllables are short fixed strings.
//!   level 0  byte     - each syllable character is emitted with substitution noise:
//!                       e(b|c) = (1-eps)[b=c] + eps/|alphabet|.
//!
//! Durations at levels 1 and 2 are content-dependent (they follow from the chosen
//! syllable/motif), the level-3 duration is an explicit hazard. Segments are strictly
//! nested. There are no separators: boundaries must be inferred from statistics.
//!
//! Every probability used by the sampler (sampler.zig) and the exact forward algorithm
//! (forward.zig) is defined in this file, so both always describe the same distribution.

const std = @import("std");
const Rng = @import("../core/rng.zig").Rng;

pub const Config = struct {
    // Field defaults define the primary E0 source, `ambiguous`: a small alphabet and a small
    // inventory of short, overlapping syllables, so that segmentations genuinely compete at
    // every level. All study variants below derive from it.

    /// Byte values the source can emit. Noise substitutes within this alphabet only.
    alphabet: []const u8 = "abcd",

    n_regimes: u32 = 4,
    /// Global motif pool; each regime draws `lexicon_size` distinct motifs from it.
    n_motifs: u32 = 48,
    lexicon_size: u32 = 12,
    /// Zipf exponent of the in-lexicon motif distribution.
    lexicon_zipf: f64 = 1.0,
    /// Probability that a motif slot repeats the regime's key motif.
    repeat_prob: f64 = 0.25,

    n_syllables: u32 = 10,
    syllable_len_min: u32 = 1,
    syllable_len_max: u32 = 2,

    motif_slots_min: u32 = 2,
    motif_slots_max: u32 = 4,
    /// Probability that a slot has more than one variant syllable.
    slot_variant_prob: f64 = 0.35,
    slot_variants_max: u32 = 3,
    /// Probability of the first (main) variant in a multi-variant slot.
    main_variant_prob: f64 = 0.7,

    /// Mean regime durations (in motifs) are spread linearly over [min, max] across regimes.
    regime_len_mean_min: f64 = 6,
    regime_len_mean_max: f64 = 14,
    /// Hard cap n_max on motifs per regime (forced boundary).
    regime_len_max: u32 = 24,
    /// Geometric regime durations (hazard 1 / mean after every motif, no cap) instead of the
    /// capped shifted Poisson. Needs no duration counter (requires regime_len_max = 1, the
    /// single counter then saturates), which makes the exact algorithms much cheaper.
    regime_geometric: bool = false,

    /// Byte substitution noise probability.
    noise_prob: f64 = 0.05,

    /// Level 4 (topic). Each topic prefers one successor for every regime: after a regime
    /// ends, the next regime is that successor with probability `topic_succ_prob`, otherwise
    /// uniform over the other regimes. At every regime end the topic switches with probability
    /// `topic_switch_prob` (to a uniformly chosen other topic, whose successor table then
    /// governs the transition). With one topic and `topic_succ_prob` = 0 the regime chain is
    /// the plain uniform switch of the three-level source.
    n_topics: u32 = 1,
    topic_switch_prob: f64 = 0,
    topic_succ_prob: f64 = 0,

    /// Per-document lexicon (`doclex`, doclex.zig): every document draws its own motif pool
    /// and spells it out in a header before the body. The regime lexicons stay global (over
    /// motif ids), so a model must look up a motif's spelling in the document.
    doc_lexicon: bool = false,

    /// Primary E0 source: genuinely ambiguous boundaries at every level.
    pub const ambiguous: Config = .{};

    /// The original reference source: 16-letter alphabet, 40 distinct syllables of 1-4 bytes.
    /// Syllable and motif boundaries are almost deterministic given the bytes; only the regime
    /// level is uncertain.
    pub const distinct: Config = .{
        .alphabet = "abcdefghijklmnop",
        .n_syllables = 40,
        .syllable_len_min = 1,
        .syllable_len_max = 4,
        .noise_prob = 0.03,
    };

    /// Small instance for exhaustive verification tests.
    pub const tiny: Config = .{
        .alphabet = "ab",
        .n_regimes = 2,
        .n_motifs = 3,
        .lexicon_size = 2,
        .repeat_prob = 0.3,
        .n_syllables = 3,
        .syllable_len_min = 1,
        .syllable_len_max = 2,
        .motif_slots_min = 1,
        .motif_slots_max = 2,
        .slot_variant_prob = 0.5,
        .slot_variants_max = 2,
        .main_variant_prob = 0.6,
        .regime_len_mean_min = 1.5,
        .regime_len_mean_max = 2.5,
        .regime_len_max = 3,
        .noise_prob = 0.1,
    };

    /// tiny_topics with geometric regime durations (saturating counter), for verification.
    pub const tiny_geometric: Config = blk: {
        var c = tiny_topics;
        c.regime_geometric = true;
        c.regime_len_max = 1;
        break :blk c;
    };

    /// Four-level source: a slow topic level above the regimes. 30 topics each prefer one
    /// successor per regime (8 regimes); topics last ~20 regimes (~2.7 KB), regimes are
    /// geometric with 25-40 motifs on average (~110-180 B). The topic carries the only
    /// information beyond a few hundred bytes; it is small (a few bits per topic segment).
    pub const topics: Config = .{
        .n_regimes = 8,
        .n_topics = 30,
        .topic_succ_prob = 0.7,
        .topic_switch_prob = 0.05,
        .regime_geometric = true,
        .regime_len_max = 1,
        .regime_len_mean_min = 25,
        .regime_len_mean_max = 40,
    };

    /// Tiny source with a topic level (3 regimes, 2 topics) for exhaustive verification.
    pub const tiny_topics: Config = blk: {
        var c = tiny;
        c.n_regimes = 3;
        c.n_topics = 2;
        c.topic_switch_prob = 0.3;
        c.topic_succ_prob = 0.6;
        break :blk c;
    };

    /// Long-range source: `ambiguous` with a per-document motif pool, spelled out in a header
    /// (~550 B) at the start of each document. Predicting a motif needs its spelling, which
    /// lies in the header or in an earlier occurrence, often thousands of bytes back.
    pub const doclex: Config = .{
        .doc_lexicon = true,
    };

    /// `doclex` scaled 4x for 16 KiB documents (gen --doc-len 16384): 192 motifs per document
    /// (header ~2.2 KB, again ~13 %) and 16 regimes, so that each regime's lexicon recurs 4x less
    /// often and motif recurrence distances grow with the document.
    pub const doclex16: Config = .{
        .doc_lexicon = true,
        .n_motifs = 192,
        .n_regimes = 16,
    };

    /// `doclex` scaled 8x for 32 KiB documents (gen --doc-len 32768): 384 motifs, 32 regimes.
    pub const doclex32: Config = .{
        .doc_lexicon = true,
        .n_motifs = 384,
        .n_regimes = 32,
    };

    /// `doclex` scaled 16x for 64 KiB documents (gen --doc-len 65536): 768 motifs per document
    /// (header ~9.1 KB, ~14 %) and 64 regimes, testing 2-level learned hierarchies where 1-level
    /// chunking hits 16k-chunk global attention and flat full attention costs ~140 MFLOP/B.
    pub const doclex64: Config = .{
        .doc_lexicon = true,
        .n_motifs = 768,
        .n_regimes = 64,
    };

    /// Tiny per-document lexicon source (2 motifs) for exhaustive verification.
    pub const tiny_doclex: Config = blk: {
        var c = tiny;
        c.n_motifs = 2;
        c.doc_lexicon = true;
        break :blk c;
    };

    /// Stronger and longer-range top level: more regimes with larger, more overlapping
    /// lexicons, frequent key repeats and long regimes. Most regime information lies far
    /// beyond a small decoder window (experiment E7, W sweep).
    pub const long_range: Config = .{
        .n_regimes = 6,
        .lexicon_size = 16,
        .repeat_prob = 0.5,
        .regime_len_mean_min = 15,
        .regime_len_mean_max = 30,
        .regime_len_max = 48,
    };

    /// No byte noise: the posterior over the hierarchy is limited only by genuine
    /// segmentation ambiguity. Byte strings outside the support have probability zero.
    pub const clean: Config = .{
        .noise_prob = 0,
    };

    /// Control without an informative top level: a single regime and no key repeats. Level-3
    /// boundaries are a renewal process that does not influence the bytes, so they are not
    /// identifiable; a learned hierarchy should not need (or should prune) a third level.
    pub const no_regime: Config = .{
        .n_regimes = 1,
        .repeat_prob = 0,
    };

    /// Longer units at every level (syllables 2-4 B, motifs 3-6 slots): larger timescales and
    /// a larger forward window.
    pub const wide: Config = .{
        .n_syllables = 16,
        .syllable_len_min = 2,
        .syllable_len_max = 4,
        .motif_slots_min = 3,
        .motif_slots_max = 6,
        .regime_len_max = 32,
    };

    pub const Preset = struct { name: []const u8, cfg: Config, description: []const u8 };

    pub const presets = [_]Preset{
        .{ .name = "ambiguous", .cfg = ambiguous, .description = "primary E0 source: 4 letters, 10 short overlapping syllables" },
        .{ .name = "distinct", .cfg = distinct, .description = "16 letters, distinct syllables: near-deterministic low levels" },
        .{ .name = "long-range", .cfg = long_range, .description = "ambiguous + long regimes, strong key repeats, 6 regimes" },
        .{ .name = "clean", .cfg = clean, .description = "ambiguous without byte noise" },
        .{ .name = "no-regime", .cfg = no_regime, .description = "control: uninformative level 3 (1 regime, no repeats)" },
        .{ .name = "wide", .cfg = wide, .description = "ambiguous with longer syllables and motifs" },
        .{ .name = "topics", .cfg = topics, .description = "ambiguous + level-4 topics (30) over 8 geometric regimes" },
        .{ .name = "doclex", .cfg = doclex, .description = "ambiguous with a per-document motif pool spelled out in a header" },
        .{ .name = "doclex16", .cfg = doclex16, .description = "doclex x4 for 16 KiB documents: 192 motifs, 16 regimes" },
        .{ .name = "doclex32", .cfg = doclex32, .description = "doclex x8 for 32 KiB documents: 384 motifs, 32 regimes" },
        .{ .name = "doclex64", .cfg = doclex64, .description = "doclex x16 for 64 KiB documents: 768 motifs, 64 regimes" },
        .{ .name = "tiny", .cfg = tiny, .description = "exhaustive-verification source for unit tests" },
        .{ .name = "tiny-topics", .cfg = tiny_topics, .description = "tiny with a topic level (unit tests)" },
        .{ .name = "tiny-geometric", .cfg = tiny_geometric, .description = "tiny-topics, geometric regime durations (unit tests)" },
        .{ .name = "tiny-doclex", .cfg = tiny_doclex, .description = "tiny with a per-document lexicon (unit tests)" },
    };

    pub fn preset(name: []const u8) ?Config {
        for (presets) |p| if (std.mem.eql(u8, p.name, name)) return p.cfg;
        return null;
    }

    pub fn validate(c: Config) error{InvalidConfig}!void {
        const ok = c.alphabet.len >= 2 and c.alphabet.len <= 255 and
            c.n_regimes >= 1 and c.n_regimes <= 255 and
            c.n_motifs >= 1 and c.n_motifs <= 65535 and
            c.lexicon_size >= 1 and c.lexicon_size <= c.n_motifs and
            c.n_syllables >= 1 and c.n_syllables <= 65535 and
            c.syllable_len_min >= 1 and c.syllable_len_min <= c.syllable_len_max and c.syllable_len_max <= 64 and
            c.motif_slots_min >= 1 and c.motif_slots_min <= c.motif_slots_max and c.motif_slots_max <= 64 and
            c.slot_variants_max >= 1 and c.slot_variants_max <= c.n_syllables and
            // Kernel limits of forward.zig: duration counters and live rows are SIMD registers.
            c.regime_len_max >= 1 and c.regime_len_max <= 128 and
            (!c.regime_geometric or c.regime_len_max == 1) and
            c.motif_slots_max * c.syllable_len_max <= 64 and
            c.regime_len_mean_min >= 1 and c.regime_len_mean_min <= c.regime_len_mean_max and
            inUnit(c.repeat_prob) and inUnit(c.slot_variant_prob) and inUnit(c.main_variant_prob) and
            inUnit(c.noise_prob) and c.lexicon_zipf >= 0 and
            // Topic level: (topic, regime) states are stored in the u8 regime label.
            c.n_topics >= 1 and c.n_topics * c.n_regimes <= 255 and
            inUnit(c.topic_switch_prob) and inUnit(c.topic_succ_prob) and
            (c.topic_succ_prob == 0 or c.n_regimes >= 2);
        if (!ok) return error.InvalidConfig;
        // Alphabet bytes must be distinct.
        var seen: [256]bool = @splat(false);
        for (c.alphabet) |ch| {
            if (seen[ch]) return error.InvalidConfig;
            seen[ch] = true;
        }
        // The doclex header separators must not be alphabet bytes.
        if (c.doc_lexicon) for ([_]u8{ '/', '.', ';', 10 }) |ch| if (seen[ch]) return error.InvalidConfig;
    }

    fn inUnit(p: f64) bool {
        return p >= 0 and p <= 1;
    }
};

pub const Syllable = struct {
    /// Offset into `Source.syllable_chars` (alphabet indices, not bytes).
    off: u32,
    len: u32,
};

pub const Variant = struct {
    syllable: u32,
    weight: f64,
};

pub const Slot = struct {
    var_off: u32,
    n_var: u32,
};

pub const Motif = struct {
    slot_off: u32,
    n_slots: u32,
    /// Maximum length in bytes over all variant choices.
    max_len: u32,
};

pub const not_in_alphabet: u8 = 0xFF;

pub const Source = struct {
    cfg: Config,
    model_seed: u64,
    arena: std.heap.ArenaAllocator,

    /// byte -> alphabet index, or `not_in_alphabet`.
    alpha_index: [256]u8,

    syllables: []Syllable,
    syllable_chars: []u8,
    motifs: []Motif,
    slots: []Slot,
    variants: []Variant,

    /// Number of level-3 states e = topic * n_regimes + regime (= n_regimes with one topic).
    /// All per-regime tables below are indexed by the state; the lexicon, key and duration
    /// tables of a state are those of its regime, so the topic only enters through the
    /// transition matrix. The exact algorithms treat states as regimes.
    n_states: u32,
    /// [n_topics * n_regimes] preferred successor regime of each regime under each topic.
    topic_succ: []u32,
    /// [n_topics * n_regimes * n_regimes] regime transition under each topic, P_topic(r -> r').
    topic_trans: []f64,

    /// [n_states * lexicon_size] motif ids of each state's lexicon.
    lexicon: []u32,
    /// [n_states * lexicon_size] in-lexicon probabilities.
    lexicon_prob: []f64,
    /// [n_states * lexicon_size] key-motif distribution: the lexicon distribution, or the
    /// point mass on slot 0 when `repeat_prob` = 0 (the key is then never used, so drawing
    /// it would only add unidentifiable choice bits).
    key_prob: []f64,
    /// [n_states * n_motifs] dense P_r(m) (zero outside the lexicon).
    motif_prob: []f64,
    /// [n_states] initial state distribution (uniform topic, uniform regime).
    regime_init: []f64,
    /// [n_states * n_states] state transition matrix (row = previous state).
    regime_trans: []f64,
    /// [n_states] mean regime duration in motifs (before truncation at the cap).
    regime_len_mean: []f64,
    /// [n_states * (regime_len_max + 1)] hazard h_r(n): probability that the regime ends
    /// after its n-th completed motif (n = 1..regime_len_max; index 0 unused; h(max) = 1).
    hazard: []f64,

    max_motif_len: u32,

    pub fn deinit(self: *Source) void {
        self.arena.deinit();
    }

    pub fn alphabetSize(self: *const Source) u32 {
        return @intCast(self.cfg.alphabet.len);
    }

    pub fn nRegimes(self: *const Source) u32 {
        return self.cfg.n_regimes;
    }

    pub fn nStates(self: *const Source) u32 {
        return self.n_states;
    }

    pub fn topicOf(self: *const Source, e: u32) u32 {
        return e / self.cfg.n_regimes;
    }

    pub fn regimeOf(self: *const Source, e: u32) u32 {
        return e % self.cfg.n_regimes;
    }

    pub fn lexiconSize(self: *const Source) u32 {
        return self.cfg.lexicon_size;
    }

    pub fn regimeLenMax(self: *const Source) u32 {
        return self.cfg.regime_len_max;
    }

    pub fn motifSlots(self: *const Source, m: u32) []const Slot {
        const mo = self.motifs[m];
        return self.slots[mo.slot_off..][0..mo.n_slots];
    }

    pub fn slotVariants(self: *const Source, slot: Slot) []const Variant {
        return self.variants[slot.var_off..][0..slot.n_var];
    }

    pub fn syllableChars(self: *const Source, s: u32) []const u8 {
        const sy = self.syllables[s];
        return self.syllable_chars[sy.off..][0..sy.len];
    }

    /// Hazard after the `completed`-th motif. Counts beyond the cap use the hazard at the cap
    /// (1 unless durations are geometric, where the single counter saturates).
    pub fn hazardAt(self: *const Source, r: u32, completed: u32) f64 {
        return self.hazard[r * (self.cfg.regime_len_max + 1) + @min(completed, self.cfg.regime_len_max)];
    }

    /// Topic part of a state transition: stay in the topic, or move to one specific other one.
    pub fn topicStay(self: *const Source) f64 {
        return if (self.cfg.n_topics == 1) 1 else 1 - self.cfg.topic_switch_prob;
    }

    pub fn topicMove(self: *const Source) f64 {
        const T = self.cfg.n_topics;
        return if (T == 1) 0 else self.cfg.topic_switch_prob / @as(f64, @floatFromInt(T - 1));
    }

    /// into[e'] = Sum_e end[e] * regime_trans[e, e'] in O(T R^2) instead of O((T R)^2), using
    /// regime_trans[(t, r), (t', r')] = P(t -> t') P_t'(r -> r').
    pub fn transInto(self: *const Source, end: []const f64, into: []f64) void {
        const R = self.cfg.n_regimes;
        const T = self.cfg.n_topics;
        const stay = self.topicStay();
        const move = self.topicMove();
        var tot: [256]f64 = undefined;
        @memset(tot[0..R], 0);
        for (0..T) |tp| for (0..R) |r| {
            tot[r] += end[tp * R + r];
        };
        for (0..T) |tp2| {
            const tt = self.topic_trans[tp2 * R * R ..][0 .. R * R];
            const out = into[tp2 * R ..][0..R];
            @memset(out, 0);
            for (0..R) |r| {
                const e = end[tp2 * R + r];
                const a = stay * e + move * (tot[r] - e); // mass ending in regime r, now in topic tp2
                if (a == 0) continue;
                for (out, tt[r * R ..][0..R]) |*o, p| o.* += a * p;
            }
        }
    }

    /// back[e] = Sum_e' regime_trans[e, e'] * s[e'], and back4[e] = the part of it with a topic
    /// change, in O(T R^2).
    pub fn transBack(self: *const Source, s: []const f64, back: []f64, back4: []f64) void {
        const R = self.cfg.n_regimes;
        const T = self.cfg.n_topics;
        const stay = self.topicStay();
        const move = self.topicMove();
        var tot: [256]f64 = undefined;
        @memset(tot[0..R], 0);
        // u(t', r) = Sum_r' P_t'(r -> r') s(t', r'), stored in back4 temporarily
        for (0..T) |tp| {
            const tt = self.topic_trans[tp * R * R ..][0 .. R * R];
            const sv = s[tp * R ..][0..R];
            for (0..R) |r| {
                var u: f64 = 0;
                for (tt[r * R ..][0..R], sv) |p, x| u += p * x;
                back4[tp * R + r] = u;
                tot[r] += u;
            }
        }
        for (0..T) |tp| for (0..R) |r| {
            const u = back4[tp * R + r];
            const other = move * (tot[r] - u);
            back[tp * R + r] = stay * u + other;
            back4[tp * R + r] = other;
        };
    }

    pub fn keyMotif(self: *const Source, r: u32, k: u32) u32 {
        return self.lexicon[r * self.cfg.lexicon_size + k];
    }

    pub fn keyProb(self: *const Source, r: u32, k: u32) f64 {
        return self.key_prob[r * self.cfg.lexicon_size + k];
    }

    /// P(motif m | regime r, key slot k) = repeat*[m = key] + (1-repeat)*P_r(m).
    pub fn motifChoiceProb(self: *const Source, r: u32, k: u32, m: u32) f64 {
        const rep = self.cfg.repeat_prob;
        const is_key: f64 = if (self.keyMotif(r, k) == m) 1 else 0;
        return rep * is_key + (1 - rep) * self.motif_prob[r * self.cfg.n_motifs + m];
    }

    /// Emission probability e(byte | intended alphabet char c).
    pub fn emission(self: *const Source, byte: u8, c: u8) f64 {
        const a = self.alpha_index[byte];
        if (a == not_in_alphabet) return 0;
        const eps = self.cfg.noise_prob;
        const base = eps / @as(f64, @floatFromInt(self.cfg.alphabet.len));
        return if (a == c) (1 - eps) + base else base;
    }

    pub fn build(gpa: std.mem.Allocator, cfg: Config, model_seed: u64) !Source {
        try cfg.validate();
        var self: Source = .{
            .cfg = cfg,
            .model_seed = model_seed,
            .arena = .init(gpa),
            .alpha_index = @splat(not_in_alphabet),
            .syllables = undefined,
            .syllable_chars = undefined,
            .motifs = undefined,
            .slots = undefined,
            .variants = undefined,
            .n_states = cfg.n_topics * cfg.n_regimes,
            .topic_succ = undefined,
            .topic_trans = undefined,
            .lexicon = undefined,
            .lexicon_prob = undefined,
            .key_prob = undefined,
            .motif_prob = undefined,
            .regime_init = undefined,
            .regime_trans = undefined,
            .regime_len_mean = undefined,
            .hazard = undefined,
            .max_motif_len = 0,
        };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        for (cfg.alphabet, 0..) |ch, i| self.alpha_index[ch] = @intCast(i);

        // Independent sub-streams so that changing one part of the config does not
        // reshuffle unrelated parts of the source.
        var rng_syl = Rng.derive(model_seed, 0x5359, 0);
        var rng_mot = Rng.derive(model_seed, 0x4D4F, 0);
        var rng_lex = Rng.derive(model_seed, 0x4C45, 0);
        var rng_reg = Rng.derive(model_seed, 0x5245, 0);

        // --- syllables: distinct random strings over the alphabet ---
        const A: u64 = cfg.alphabet.len;
        self.syllables = try a.alloc(Syllable, cfg.n_syllables);
        var chars: std.ArrayList(u8) = .empty;
        {
            var attempts: usize = 0;
            var i: u32 = 0;
            while (i < cfg.n_syllables) {
                attempts += 1;
                if (attempts > 1000 * @as(usize, cfg.n_syllables) + 10_000) return error.CannotGenerateDistinctSyllables;
                const len: u32 = cfg.syllable_len_min + @as(u32, @intCast(rng_syl.below(cfg.syllable_len_max - cfg.syllable_len_min + 1)));
                const off: u32 = @intCast(chars.items.len);
                for (0..len) |_| try chars.append(a, @intCast(rng_syl.below(A)));
                const cand = chars.items[off..];
                var dup = false;
                for (self.syllables[0..i]) |s| {
                    if (std.mem.eql(u8, chars.items[s.off..][0..s.len], cand)) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    chars.shrinkRetainingCapacity(off);
                    continue;
                }
                self.syllables[i] = .{ .off = off, .len = len };
                i += 1;
            }
        }
        self.syllable_chars = chars.items;

        // --- motifs: sequences of slots with 1..V variant syllables, distinct structures ---
        self.motifs = try a.alloc(Motif, cfg.n_motifs);
        var slots: std.ArrayList(Slot) = .empty;
        var variants: std.ArrayList(Variant) = .empty;
        {
            var attempts: usize = 0;
            var m: u32 = 0;
            const pick = try a.alloc(u32, cfg.n_syllables);
            while (m < cfg.n_motifs) {
                attempts += 1;
                if (attempts > 1000 * @as(usize, cfg.n_motifs) + 10_000) return error.CannotGenerateDistinctMotifs;
                const slot_off: u32 = @intCast(slots.items.len);
                const var_off0: u32 = @intCast(variants.items.len);
                const n_slots: u32 = cfg.motif_slots_min + @as(u32, @intCast(rng_mot.below(cfg.motif_slots_max - cfg.motif_slots_min + 1)));
                var max_len: u32 = 0;
                for (0..n_slots) |_| {
                    var n_var: u32 = 1;
                    if (cfg.slot_variants_max >= 2 and rng_mot.bernoulli(cfg.slot_variant_prob)) {
                        n_var = 2 + @as(u32, @intCast(rng_mot.below(cfg.slot_variants_max - 1)));
                    }
                    // distinct syllables via partial Fisher-Yates
                    for (pick, 0..) |*p, j| p.* = @intCast(j);
                    const var_off: u32 = @intCast(variants.items.len);
                    var slot_max: u32 = 0;
                    for (0..n_var) |j| {
                        const r: usize = j + @as(usize, @intCast(rng_mot.below(pick.len - j)));
                        std.mem.swap(u32, &pick[j], &pick[r]);
                        const w: f64 = if (n_var == 1) 1.0 else if (j == 0) cfg.main_variant_prob else (1 - cfg.main_variant_prob) / @as(f64, @floatFromInt(n_var - 1));
                        try variants.append(a, .{ .syllable = pick[j], .weight = w });
                        slot_max = @max(slot_max, self.syllables[pick[j]].len);
                    }
                    try slots.append(a, .{ .var_off = var_off, .n_var = n_var });
                    max_len += slot_max;
                }
                const cand: Motif = .{ .slot_off = slot_off, .n_slots = n_slots, .max_len = max_len };
                var dup = false;
                for (self.motifs[0..m]) |other| {
                    if (sameMotif(slots.items, variants.items, other, cand)) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    slots.shrinkRetainingCapacity(slot_off);
                    variants.shrinkRetainingCapacity(var_off0);
                    continue;
                }
                self.motifs[m] = cand;
                self.max_motif_len = @max(self.max_motif_len, max_len);
                m += 1;
            }
        }
        self.slots = slots.items;
        self.variants = variants.items;

        // --- lexicons: distinct motifs per regime with Zipf weights ---
        const R = cfg.n_regimes;
        const Lx = cfg.lexicon_size;
        const M = cfg.n_motifs;
        const S = self.n_states;
        self.lexicon = try a.alloc(u32, S * Lx);
        self.lexicon_prob = try a.alloc(f64, S * Lx);
        self.key_prob = try a.alloc(f64, S * Lx);
        self.motif_prob = try a.alloc(f64, S * M);
        @memset(self.motif_prob, 0);
        {
            const pool = try a.alloc(u32, M);
            var zsum: f64 = 0;
            for (0..Lx) |k| zsum += zipf(k, cfg.lexicon_zipf);
            for (0..R) |r| {
                for (pool, 0..) |*p, j| p.* = @intCast(j);
                for (0..Lx) |k| {
                    const j: usize = k + @as(usize, @intCast(rng_lex.below(M - k)));
                    std.mem.swap(u32, &pool[k], &pool[j]);
                    const p = zipf(k, cfg.lexicon_zipf) / zsum;
                    self.lexicon[r * Lx + k] = pool[k];
                    self.lexicon_prob[r * Lx + k] = p;
                    self.motif_prob[r * M + pool[k]] = p;
                    self.key_prob[r * Lx + k] = if (cfg.repeat_prob > 0) p else @as(f64, if (k == 0) 1 else 0);
                }
            }
        }

        // --- regimes: durations; the transitions follow from the topics below ---
        self.regime_len_mean = try a.alloc(f64, S);
        {
            const perm = try a.alloc(u32, R);
            for (perm, 0..) |*p, j| p.* = @intCast(j);
            rng_reg.shuffle(u32, perm);
            for (0..R) |r| {
                const frac: f64 = if (R == 1) 0.5 else @as(f64, @floatFromInt(perm[r])) / @as(f64, @floatFromInt(R - 1));
                self.regime_len_mean[r] = cfg.regime_len_mean_min + frac * (cfg.regime_len_mean_max - cfg.regime_len_mean_min);
            }
        }
        const NM = cfg.regime_len_max;
        self.hazard = try a.alloc(f64, S * (NM + 1));
        for (0..R) |r| {
            const h = self.hazard[r * (NM + 1) ..][0 .. NM + 1];
            if (cfg.regime_geometric) {
                h[0] = 0;
                h[1] = 1.0 / self.regime_len_mean[r];
            } else hazardFromShiftedPoisson(h, self.regime_len_mean[r]);
        }

        // --- topics: preferred successors and per-topic regime transitions. With one topic
        // and topic_succ_prob = 0 this is the uniform switch to a different regime. ---
        const T = cfg.n_topics;
        self.topic_succ = try a.alloc(u32, T * R);
        self.topic_trans = try a.alloc(f64, T * R * R);
        try buildTopicSuccessors(a, cfg, model_seed, self.topic_succ);
        for (0..T) |tp| for (0..R) |r| for (0..R) |r2| {
            const uniform: f64 = if (R == 1) 1.0 else if (r == r2) 0.0 else 1.0 / @as(f64, @floatFromInt(R - 1));
            const pref: f64 = if (self.topic_succ[tp * R + r] == r2) 1 else 0;
            self.topic_trans[(tp * R + r) * R + r2] = cfg.topic_succ_prob * pref + (1 - cfg.topic_succ_prob) * uniform;
        };

        // --- states (topic, regime): replicate the regime tables, build the transitions ---
        for (1..T) |tp| {
            const o = tp * R;
            @memcpy(self.lexicon[o * Lx ..][0 .. R * Lx], self.lexicon[0 .. R * Lx]);
            @memcpy(self.lexicon_prob[o * Lx ..][0 .. R * Lx], self.lexicon_prob[0 .. R * Lx]);
            @memcpy(self.key_prob[o * Lx ..][0 .. R * Lx], self.key_prob[0 .. R * Lx]);
            @memcpy(self.motif_prob[o * M ..][0 .. R * M], self.motif_prob[0 .. R * M]);
            @memcpy(self.regime_len_mean[o..][0..R], self.regime_len_mean[0..R]);
            @memcpy(self.hazard[o * (NM + 1) ..][0 .. R * (NM + 1)], self.hazard[0 .. R * (NM + 1)]);
        }
        self.regime_init = try a.alloc(f64, S);
        self.regime_trans = try a.alloc(f64, S * S);
        const sw: f64 = if (T == 1) 0 else cfg.topic_switch_prob;
        for (0..S) |e| {
            self.regime_init[e] = 1.0 / @as(f64, @floatFromInt(S));
            const tp = e / R;
            const r = e % R;
            for (0..S) |e2| {
                const tp2 = e2 / R;
                const r2 = e2 % R;
                const p_topic: f64 = if (tp2 == tp) 1 - sw else sw / @as(f64, @floatFromInt(T - 1));
                self.regime_trans[e * S + e2] = p_topic * self.topic_trans[(tp2 * R + r) * R + r2];
            }
        }

        return self;
    }
};

/// One preferred successor per (topic, regime): a random derangement of the regimes per topic
/// (no regime prefers itself), distinct across topics while enough derangements exist. Uses
/// its own random stream, so sources without topics are unchanged.
fn buildTopicSuccessors(a: std.mem.Allocator, cfg: Config, model_seed: u64, out: []u32) !void {
    const R = cfg.n_regimes;
    const T = cfg.n_topics;
    if (R < 2) {
        @memset(out, 0);
        return;
    }
    var rng = Rng.derive(model_seed, 0x544F, 0);
    const perm = try a.alloc(u32, R);
    var tp: usize = 0;
    var attempts: usize = 0;
    while (tp < T) {
        attempts += 1;
        for (perm, 0..) |*p, j| p.* = @intCast(j);
        rng.shuffle(u32, perm);
        var fixed = false;
        for (perm, 0..) |p, j| fixed = fixed or p == j;
        if (fixed) continue;
        var dup = false;
        if (attempts < 100_000) {
            for (0..tp) |o| dup = dup or std.mem.eql(u32, out[o * R ..][0..R], perm);
        }
        if (dup) continue;
        @memcpy(out[tp * R ..][0..R], perm);
        tp += 1;
    }
}

fn zipf(rank: usize, s: f64) f64 {
    return 1.0 / std.math.pow(f64, @floatFromInt(rank + 1), s);
}

fn sameMotif(slots: []const Slot, variants: []const Variant, x: Motif, y: Motif) bool {
    if (x.n_slots != y.n_slots) return false;
    for (0..x.n_slots) |i| {
        const sx = slots[x.slot_off + i];
        const sy = slots[y.slot_off + i];
        if (sx.n_var != sy.n_var) return false;
        for (0..sx.n_var) |j| {
            if (variants[sx.var_off + j].syllable != variants[sy.var_off + j].syllable) return false;
        }
    }
    return true;
}

/// Duration pmf P(n) = Poisson(n-1; mean-1) for n = 1..max-1, remaining mass at n = max,
/// converted to the hazard h(n) = P(n) / P(N >= n). h[0] is unused, h[max] = 1.
fn hazardFromShiftedPoisson(h: []f64, mean: f64) void {
    const max = h.len - 1;
    h[0] = 0;
    const lam = mean - 1;
    var survival: f64 = 1; // P(N >= n)
    var pmf: f64 = @exp(-lam); // Poisson(0; lam)
    var n: usize = 1;
    while (n < max) : (n += 1) {
        const hz = if (survival > 0) @min(1.0, pmf / survival) else 1.0;
        h[n] = hz;
        survival -= pmf;
        pmf *= lam / @as(f64, @floatFromInt(n));
    }
    h[max] = 1;
}

/// Duration pmf implied by a hazard vector (index n = 1..max).
pub fn durationPmf(h: []const f64, out: []f64) void {
    var surv: f64 = 1;
    out[0] = 0;
    for (1..h.len) |n| {
        out[n] = surv * h[n];
        surv *= 1 - h[n];
    }
}

test "hazard induces a normalised duration pmf with the requested mean" {
    var h: [25]f64 = undefined;
    hazardFromShiftedPoisson(&h, 10);
    var pmf: [25]f64 = undefined;
    durationPmf(&h, &pmf);
    var sum: f64 = 0;
    var mean: f64 = 0;
    for (pmf, 0..) |p, n| {
        sum += p;
        mean += p * @as(f64, @floatFromInt(n));
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10), mean, 0.05); // cap truncates a little tail
}

test "topic states: transitions are stochastic and factorise into topic and regime choices" {
    const gpa = std.testing.allocator;
    var src = try Source.build(gpa, .tiny_topics, 3);
    defer src.deinit();
    const S = src.nStates();
    const R = src.nRegimes();
    try std.testing.expectEqual(@as(u32, 6), S);
    var init_sum: f64 = 0;
    for (0..S) |e| {
        init_sum += src.regime_init[e];
        var sum: f64 = 0;
        for (0..S) |e2| {
            const p = src.regime_trans[e * S + e2];
            sum += p;
            // never stay in the same regime, whatever happens to the topic
            if (e2 % R == e % R) try std.testing.expectEqual(@as(f64, 0), p);
        }
        try std.testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-12);
        // the preferred successor under the same topic gets topic_succ_prob + uniform share
        const tp = e / R;
        const succ = src.topic_succ[tp * R + e % R];
        try std.testing.expect(succ != e % R);
        const expect = (1 - src.cfg.topic_switch_prob) * (src.cfg.topic_succ_prob + (1 - src.cfg.topic_succ_prob) / @as(f64, @floatFromInt(R - 1)));
        try std.testing.expectApproxEqAbs(expect, src.regime_trans[e * S + tp * R + succ], 1e-12);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1), init_sum, 1e-12);
    // the two topics prefer different successors
    try std.testing.expect(!std.mem.eql(u32, src.topic_succ[0..R], src.topic_succ[R .. 2 * R]));
}

test "source build is deterministic and consistent" {
    const gpa = std.testing.allocator;
    var s1 = try Source.build(gpa, .ambiguous, 1);
    defer s1.deinit();
    var s2 = try Source.build(gpa, .ambiguous, 1);
    defer s2.deinit();
    try std.testing.expectEqualSlices(u8, s1.syllable_chars, s2.syllable_chars);
    try std.testing.expectEqualSlices(u32, s1.lexicon, s2.lexicon);

    // P(m | r, k) sums to one for every (r, k).
    for (0..s1.nRegimes()) |r| for (0..s1.lexiconSize()) |k| {
        var sum: f64 = 0;
        for (0..s1.cfg.n_motifs) |m| sum += s1.motifChoiceProb(@intCast(r), @intCast(k), @intCast(m));
        try std.testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-12);
    };
    // Emission sums to one over the alphabet.
    for (0..s1.alphabetSize()) |c| {
        var sum: f64 = 0;
        for (s1.cfg.alphabet) |b| sum += s1.emission(b, @intCast(c));
        try std.testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-12);
    }
}
