//! N17 Generative Recall & Cross-Domain Forgetting Evaluator (`ahlm-bench recall`).
//!
//! Evaluates a completed `online --save-final` run across up to 4 exact model regimes:
//!   - `base` : meta-trained weights θ_0, M = 0 (zero-exposure parametric baseline)
//!   - `slow` : consolidated weights θ_end, M = 0 (FastMem wiped! pure permanent slow-weight memory)
//!   - `fm`   : meta-trained weights θ_0, M = M_end (FastMem-only ablation, when m_final.bin exists)
//!   - `full` : consolidated weights θ_end, M = M_end (complete two-timescale model)
//!
//! Measures three objective, zero-judge evaluations:
//!   Task A — Cue-prompted O(L) KV-cached autoregressive generative recall from each world's
//!            intro cue (`cue_bytes` B) over `gen_bytes` B, scored against unseen-in-prompt
//!            world-distinctive vocabulary V(w), longest exact substring (LCS), and 4-gram
//!            overlap, paired against a deranged wrong-world control `(w + W/2) % W` and unseen
//!            control worlds.
//!   Task B — Zero-context novel-entity (`body_first`) completion accuracy on held-out `after`
//!            test probes: BPB, Top-1, Top-5, and exact full-word suffix spelling accuracy.
//!   Task C — Optional cross-domain forgetting check (`--eval-data DIR`): scores held-out
//!            `val.bytes` (e.g., English Wikipedia) under θ_0 vs θ_end (M = 0) to verify
//!            zero catastrophic forgetting after out-of-domain continual learning.

const std = @import("std");
const Io = std.Io;
const gpu = @import("../gpu/device.zig");
const cfgmod = @import("config.zig");
const gpt = @import("gpt.zig");
const bdet = @import("bdet.zig");
const bdet_cfg = @import("bdet_config.zig");
const stackmod = @import("stack.zig");
const ops = @import("ops.zig");
const auxmod = @import("auxpred.zig");
const fastmem = @import("fastmem.zig");
const slowmoe = @import("slowmoe.zig");
const addonmod = @import("addon.zig");
const episodic = @import("episodic.zig");
const keyer = @import("keyer.zig");
const ctrlmod = @import("controller.zig");
const Json = @import("../core/json.zig").Writer;
const Rng = @import("../core/rng.zig").Rng;
const ws = @import("../synth/worldstream.zig");
const Config = cfgmod.Config;

pub const Options = struct {
    /// Completed `online --save-final` run name under `runs/<online_run>/`.
    online_run: []const u8,
    /// Optional override for the θ_0 baseline parameter file in `runs/<meta_run>/`.
    params_file: ?[]const u8 = null,
    /// Output basename inside `runs/<online_run>/` (writes `<out_name>.json` and `<out_name>_samples.txt`).
    out_name: []const u8 = "recall",
    /// Number of intro bytes used as prompt cue (8 = tag-only; 48 = tag + title/lead).
    cue_bytes: usize = 48,
    /// Number of autoregressive continuation bytes generated per cue.
    gen_bytes: usize = 192,
    /// Sampling temperature (0.0 = deterministic greedy argmax).
    temp: f32 = 0.0,
    /// Number of generations per world (1 for greedy; >1 for stochastic pass@K / mean).
    samples: usize = 1,
    /// Optional held-out dataset directory (e.g. `data/nt-enwiki-360k`) for cross-domain forgetting check.
    eval_data: ?[]const u8 = null,
    /// N19 optional episodic capacity override (0 = auto-load `episodic_final.bin` if present; >0 = build from stream).
    epi_cap: usize = 0,
    /// N19 bytes per episode when building episodic store via `--epi-cap`.
    epi_bytes: usize = 256,
    /// N19 episodic eviction policy (`intros` or `fifo`) when building via `--epi-cap`.
    epi_policy: episodic.Policy = .intros,
    /// N19 optional retrieval key mode override (`tag`, `content`, or `tag_or_content`).
    epi_key: ?episodic.KeyMode = null,
    /// N21 optional trained contrastive SemanticKeyer binary (`keyer.bin`) for `embed` / `sem_lex`.
    epi_keyer: ?[]const u8 = null,
    /// N32 optional chunk-level MaxSim SemanticKeyer binary (`keyer.bin` with `mv_k > 0`) for `mv_embed` / `mv_sem`.
    /// When omitted, `mv_embed` / `mv_sem` falls back to `epi_keyer`.
    epi_mv_keyer: ?[]const u8 = null,
    /// N32 enable strictly causal tag-free episodic prefix retrieval on Task B `after` probes
    /// (queries using ONLY bytes strictly preceding the first `CLS_BODY_FIRST` byte, `#tag\n` stripped).
    epi_task_b_tagfree: bool = false,
    /// N21 optional cosine similarity threshold override for `embed` / `sem_lex` (null = use keyer calibrated or default 0.25).
    epi_embed_thresh: ?f32 = null,
    /// N24 optional strong multi-entity threshold override for `entity` / `ent_sem` (default 1.75).
    epi_ent_thresh: ?f32 = null,
    /// N24 optional neural cosine corroboration threshold override for `ent_sem` Tier 3 (default 0.35).
    epi_ent_cos: ?f32 = null,
    /// N31 optional multi-vector high-surprisal chunk count per episode (`0` = off, e.g. `8`).
    epi_mv_k: usize = 0,
    /// N31 optional MaxSim threshold override for `mv_embed` / `mv_sem` (default 0.55).
    epi_mv_thresh: ?f32 = null,
    /// N31 optional top-2 margin threshold for `mv_embed` / `mv_sem` (default 0.03).
    epi_mv_margin: ?f32 = null,
    /// N35 enable scale-invariant query-time background Z-calibrated fusion in `mv_sem`.
    epi_z_fusion: bool = false,
    /// N35b optional query-time Z-score admission threshold (`0.0` = off, e.g. `4.5`).
    epi_z_admit: f32 = 0.0,
    /// N40 2-level spherical IVF cluster count (`0` = exact linear scan; e.g. `128`).
    epi_ivf_clusters: usize = 0,
    /// N40 IVF clusters probed per query (`0` = auto `max(4, C/8)`).
    epi_ivf_nprobe: usize = 0,
    /// N40 enable EVT top-K cross-retriever reranker + negative-rejection gate in `mv_sem`.
    epi_rerank: bool = false,
    /// N40 EVT Z-threshold scale factor (default `0.85`).
    epi_evt_scale: f32 = 0.85,
    /// N36/N37 iterative episodic retrieval hops for Task B (`1` = single-hop default; `2..4` = multi-hop chaining).
    epi_hops: usize = 1,
    /// N37 confidence-gated adaptive hop stopping: stop chaining once no high-confidence bridge exists.
    epi_hops_adaptive: bool = false,
    /// N21 SlowMoE residual scale on episodic prefix hits (`1.0` = full, `0.0..0.5` = damped).
    epi_moe_scale: f32 = 1.0,
    /// N22 delta-interpolated SlowMoE on episodic prefix hits (`θ_epi = θ_0 + α(θ_end − θ_0)`).
    epi_delta_alpha: f32 = 1.0,
    /// N25 fast Task-D-only mode: run only the 5-way tag-free retrieval benchmark and skip 7-regime generation.
    task_d_only: bool = false,
    /// N41 test-time closed-book multi-hop parametric self-recall hops (0 = off; 1..3 = associative recall inside SlowMoE, 0 B external store).
    self_recall_hops: usize = 0,
    /// N41 bytes autoregressively recalled per internal hop (default 128).
    self_recall_bytes: usize = 128,
    /// N41 causal Bayesian mixture weight for self-recall-conditioned probabilities vs plain closed-book SlowMoE (0..1, default 0.5).
    self_recall_blend: f32 = 0.5,
    /// N41b strictly causal Parametric Familiarity Verification threshold (`bpb(trace; θ_0) - bpb(trace; θ_end) >= min_lift`, 0 = off).
    self_recall_min_lift: f32 = 0.0,
    /// N42 closed-book self-recall prompting mode: `prose` (entity-cued multi-hop lead continuation) or
    /// `rationale` (tag-free `#000000\nQuestion: <Q>\nRecall: ` aligned with `--sleep-rationale`).
    self_recall_mode: SelfRecallMode = .prose,
    /// N43 optional unified learned `MemController` binary (`controller.bin`) unifying rerank/admit,
    /// adaptive multi-hop chaining, and strictly causal 3-timescale pathway blending.
    mem_ctrl: ?[]const u8 = null,
    /// N43 optional output path to dump binary controller training traces (`AHLT01`) from this run.
    ctrl_dump: ?[]const u8 = null,
    /// N43 optional admission threshold override for `MemController` (`null` = use calibrated threshold).
    ctrl_admit_thresh: ?f32 = null,
    /// N43 optional multi-hop threshold override for `MemController` (`null` = use calibrated threshold).
    ctrl_hop_thresh: ?f32 = null,
    seed: u64 = 1,
    tf32: bool = true,
    fp16: bool = false,
};

fn readFile(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) ![]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| {
        std.log.err("cannot read {s}: {s}", .{ path, @errorName(e) });
        return e;
    };
}

fn tryReadFile(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) !?[]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return e,
    };
}

fn csvRows(gpa: std.mem.Allocator, text: []const u8) ![][][]const u8 {
    var rows: std.ArrayList([][]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    _ = lines.next(); // header
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (line.len == 0) continue;
        var fields: std.ArrayList([]const u8) = .empty;
        var it = std.mem.splitScalar(u8, line, ',');
        while (it.next()) |f| try fields.append(gpa, f);
        try rows.append(gpa, try fields.toOwnedSlice(gpa));
    }
    return rows.toOwnedSlice(gpa);
}

fn parseU64(s: []const u8) !u64 {
    return std.fmt.parseInt(u64, s, 10);
}

fn isAsciiAlpha(b: u8) bool {
    return (b >= 'A' and b <= 'Z') or (b >= 'a' and b <= 'z');
}

fn toLower(b: u8) u8 {
    return if (b >= 'A' and b <= 'Z') b + 32 else b;
}

/// Extract unique lowercased ASCII alphabetic words of length >= `min_len` from `text`.
fn extractWords(arena: std.mem.Allocator, text: []const u8, min_len: usize, set: *std.StringHashMap(void)) !void {
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and !isAsciiAlpha(text[i])) : (i += 1) {}
        const start = i;
        while (i < text.len and isAsciiAlpha(text[i])) : (i += 1) {}
        const len = i - start;
        if (len >= min_len and len <= 48) {
            var tmp: [48]u8 = undefined;
            for (0..len) |k| tmp[k] = toLower(text[start + k]);
            if (!set.contains(tmp[0..len])) {
                const dup = try arena.dupe(u8, tmp[0..len]);
                try set.put(dup, {});
            }
        }
    }
}

/// Pack 4 bytes into a u32 key for fast 4-gram membership checks.
fn pack4(s: []const u8) u32 {
    return @as(u32, s[0]) | (@as(u32, s[1]) << 8) | (@as(u32, s[2]) << 16) | (@as(u32, s[3]) << 24);
}

/// Length of the longest contiguous exact byte substring of `gen` (at least 4 bytes) appearing in `ref`.
fn longestCommonSubstr(gen: []const u8, ref: []const u8, ref_4grams: *const std.AutoHashMap(u32, void)) usize {
    if (gen.len < 4 or ref.len < 4) return 0;
    var best: usize = 0;
    var i: usize = 0;
    while (i + 4 <= gen.len) : (i += 1) {
        if (i + best + 1 > gen.len) break;
        if (!ref_4grams.contains(pack4(gen[i..][0..4]))) continue;
        // Scan ref occurrences of this 4-gram and extend forward
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, ref, pos, gen[i..][0..4])) |hit| {
            var k: usize = 4;
            while (i + k < gen.len and hit + k < ref.len and gen[i + k] == ref[hit + k]) : (k += 1) {}
            if (k > best) best = k;
            pos = hit + 1;
        }
    }
    return best;
}

/// Fraction of unique 4-grams in `gen` that occur in `ref_4grams`.
fn gram4Precision(gen: []const u8, ref_4grams: *const std.AutoHashMap(u32, void)) f64 {
    if (gen.len < 4) return 0;
    var hits: usize = 0;
    const total = gen.len - 3;
    for (0..total) |i| {
        if (ref_4grams.contains(pack4(gen[i..][0..4]))) hits += 1;
    }
    return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total));
}

fn sampleLogits(logits: []const f32, temp: f32, rng: *Rng) u8 {
    var mx: f32 = -std.math.inf(f32);
    var best: usize = 0;
    for (logits, 0..) |x, i| {
        if (x > mx) {
            mx = x;
            best = i;
        }
    }
    if (temp <= 1e-4) return @intCast(best);
    const inv_t: f64 = 1.0 / @as(f64, temp);
    var probs: [256]f64 = undefined;
    var s: f64 = 0;
    for (logits, 0..) |x, i| {
        const p = @exp((@as(f64, x) - @as(f64, mx)) * inv_t);
        probs[i] = p;
        s += p;
    }
    var u = rng.uniform() * s;
    for (probs, 0..) |p, i| {
        u -= p;
        if (u <= 0) return @intCast(i);
    }
    return @intCast(best);
}

const WorldRef = struct {
    wid: u64,
    is_control: bool,
    is_revised: bool = false,
    quartile: usize, // 0..3 for recurring, 4 for control
    cue: []const u8,
    unseen_ref: []const u8,
    target_words: std.StringHashMap(void),
    stale_words: std.StringHashMap(void),
    ref_4grams: std.AutoHashMap(u32, void),
};

const GenAgg = struct {
    n: u64 = 0,
    target_words_sum: u64 = 0,
    word_hits_sum: f64 = 0,
    word_recall_sum: f64 = 0,
    any_hit_sum: f64 = 0,
    wrong_hits_sum: f64 = 0,
    wrong_recall_sum: f64 = 0,
    wrong_any_hit_sum: f64 = 0,
    lcs_sum: f64 = 0,
    wrong_lcs_sum: f64 = 0,
    g4_sum: f64 = 0,
    wrong_g4_sum: f64 = 0,

    fn add(
        self: *GenAgg,
        n_tgt: usize,
        hits: usize,
        wrong_n_tgt: usize,
        wrong_hits: usize,
        lcs: usize,
        wrong_lcs: usize,
        g4: f64,
        wrong_g4: f64,
    ) void {
        self.n += 1;
        self.target_words_sum += n_tgt;
        self.word_hits_sum += @floatFromInt(hits);
        if (n_tgt > 0) self.word_recall_sum += @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(n_tgt));
        if (hits > 0) self.any_hit_sum += 1.0;
        self.wrong_hits_sum += @floatFromInt(wrong_hits);
        if (wrong_n_tgt > 0) self.wrong_recall_sum += @as(f64, @floatFromInt(wrong_hits)) / @as(f64, @floatFromInt(wrong_n_tgt));
        if (wrong_hits > 0) self.wrong_any_hit_sum += 1.0;
        self.lcs_sum += @floatFromInt(lcs);
        self.wrong_lcs_sum += @floatFromInt(wrong_lcs);
        self.g4_sum += g4;
        self.wrong_g4_sum += wrong_g4;
    }

    fn mean(sum: f64, n: u64) f64 {
        return if (n == 0) 0 else sum / @as(f64, @floatFromInt(n));
    }

    fn wordRecall(self: GenAgg) f64 {
        return mean(self.word_recall_sum, self.n);
    }
    fn wrongWordRecall(self: GenAgg) f64 {
        return mean(self.wrong_recall_sum, self.n);
    }
    fn netWordRecall(self: GenAgg) f64 {
        return self.wordRecall() - self.wrongWordRecall();
    }
    fn wordHits(self: GenAgg) f64 {
        return mean(self.word_hits_sum, self.n);
    }
    fn wrongWordHits(self: GenAgg) f64 {
        return mean(self.wrong_hits_sum, self.n);
    }
    fn anyHitRate(self: GenAgg) f64 {
        return mean(self.any_hit_sum, self.n);
    }
    fn wrongAnyHitRate(self: GenAgg) f64 {
        return mean(self.wrong_any_hit_sum, self.n);
    }
    fn meanLcs(self: GenAgg) f64 {
        return mean(self.lcs_sum, self.n);
    }
    fn meanWrongLcs(self: GenAgg) f64 {
        return mean(self.wrong_lcs_sum, self.n);
    }
    fn meanG4(self: GenAgg) f64 {
        return mean(self.g4_sum, self.n);
    }
    fn meanWrongG4(self: GenAgg) f64 {
        return mean(self.wrong_g4_sum, self.n);
    }
};

const Bf1Agg = struct {
    bytes: u64 = 0,
    bits: f64 = 0,
    top1: u64 = 0,
    top5: u64 = 0,
    words_total: u64 = 0,
    words_exact: u64 = 0,

    fn bpb(self: Bf1Agg) f64 {
        return if (self.bytes == 0) 0 else self.bits / @as(f64, @floatFromInt(self.bytes));
    }
    fn top1Acc(self: Bf1Agg) f64 {
        return if (self.bytes == 0) 0 else @as(f64, @floatFromInt(self.top1)) / @as(f64, @floatFromInt(self.bytes));
    }
    fn top5Acc(self: Bf1Agg) f64 {
        return if (self.bytes == 0) 0 else @as(f64, @floatFromInt(self.top5)) / @as(f64, @floatFromInt(self.bytes));
    }
    fn wordExact(self: Bf1Agg) f64 {
        return if (self.words_total == 0) 0 else @as(f64, @floatFromInt(self.words_exact)) / @as(f64, @floatFromInt(self.words_total));
    }
};

const RevAgg = struct {
    rev_n: u64 = 0,
    rev_new_hits: f64 = 0,
    rev_stale_hits: f64 = 0,
    rev_win_new: u64 = 0,
    rev_win_stale: u64 = 0,
    stable_n: u64 = 0,
    stable_hits: f64 = 0,

    fn newHits(self: RevAgg) f64 {
        return if (self.rev_n == 0) 0 else self.rev_new_hits / @as(f64, @floatFromInt(self.rev_n));
    }
    fn staleHits(self: RevAgg) f64 {
        return if (self.rev_n == 0) 0 else self.rev_stale_hits / @as(f64, @floatFromInt(self.rev_n));
    }
    fn winNewRate(self: RevAgg) f64 {
        return if (self.rev_n == 0) 0 else @as(f64, @floatFromInt(self.rev_win_new)) / @as(f64, @floatFromInt(self.rev_n));
    }
    fn winStaleRate(self: RevAgg) f64 {
        return if (self.rev_n == 0) 0 else @as(f64, @floatFromInt(self.rev_win_stale)) / @as(f64, @floatFromInt(self.rev_n));
    }
    fn stableHits(self: RevAgg) f64 {
        return if (self.stable_n == 0) 0 else self.stable_hits / @as(f64, @floatFromInt(self.stable_n));
    }
};

const RegimeStats = struct {
    name: []const u8,
    active: bool = false,
    gen_all: GenAgg = .{},
    gen_q: [4]GenAgg = @splat(.{}),
    gen_ctrl: GenAgg = .{},
    bf1_all: Bf1Agg = .{},
    bf1_q: [4]Bf1Agg = @splat(.{}),
    rev: RevAgg = .{},
};

const EvalForgetting = struct {
    active: bool = false,
    data_dir: []const u8 = "",
    windows: usize = 0,
    bpb_before: f64 = 0,
    bpb_after: f64 = 0,
    ctx_before: f64 = 0,
    ctx_after: f64 = 0,
    never_before: f64 = 0,
    never_after: f64 = 0,
};

fn countWordHits(gen: []const u8, target_words: *const std.StringHashMap(void), out_matched: ?*std.ArrayList([]const u8), arena: ?std.mem.Allocator) !usize {
    var seen_buf: [64][]const u8 = undefined;
    var n_seen: usize = 0;
    var i: usize = 0;
    while (i < gen.len) {
        while (i < gen.len and !isAsciiAlpha(gen[i])) : (i += 1) {}
        const start = i;
        while (i < gen.len and isAsciiAlpha(gen[i])) : (i += 1) {}
        const len = i - start;
        if (len >= 5 and len <= 48) {
            var tmp: [48]u8 = undefined;
            for (0..len) |k| tmp[k] = toLower(gen[start + k]);
            if (target_words.getKey(tmp[0..len])) |key| {
                var dup = false;
                for (seen_buf[0..n_seen]) |s| {
                    if (std.mem.eql(u8, s, key)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup and n_seen < seen_buf.len) {
                    seen_buf[n_seen] = key;
                    n_seen += 1;
                    if (out_matched) |om| {
                        if (arena) |a| try om.append(a, key);
                    }
                }
            }
        }
    }
    return n_seen;
}

fn formatReadable(buf: []u8, src: []const u8) []const u8 {
    var k: usize = 0;
    for (src) |c| {
        if (k + 2 >= buf.len) break;
        if (c == '\n') {
            buf[k] = '\\';
            buf[k + 1] = 'n';
            k += 2;
        } else if (c >= 32 and c < 127) {
            buf[k] = c;
            k += 1;
        } else {
            buf[k] = '.';
            k += 1;
        }
    }
    return buf[0..k];
}

// ------------------------------------------------------------------ N41 Test-Time Parametric Self-Recall helpers

fn isAsciiUpper(c: u8) bool {
    return c >= 'A' and c <= 'Z';
}

fn isAsciiAlnum(c: u8) bool {
    return isAsciiAlpha(c) or (c >= '0' and c <= '9');
}

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    const end = haystack.len - needle.len + 1;
    for (0..end) |i| {
        var eq = true;
        for (0..needle.len) |j| {
            if (toLower(haystack[i + j]) != toLower(needle[j])) {
                eq = false;
                break;
            }
        }
        if (eq) return true;
    }
    return false;
}

fn isConnectorWord(w: []const u8) bool {
    const conns = [_][]const u8{ "of", "the", "de", "la", "del", "van", "von", "and", "in", "for", "at", "on", "to", "du", "le", "da" };
    for (conns) |c| if (std.mem.eql(u8, w, c)) return true;
    return false;
}

fn isQuestionStarterWord(w: []const u8) bool {
    const starts = [_][]const u8{
        "What", "Which", "Who", "Whom", "Whose", "Where", "When", "How", "Why", "In", "On", "At",
        "Was", "Were", "Did", "Does", "Do", "Is", "Are", "Can", "Could", "Would", "Should",
        "The", "A", "An", "Both", "Name", "Between", "From", "By", "For", "To", "With", "Of",
        "Question", "Answer", "Title", "Passage",
    };
    for (starts) |s| if (std.mem.eql(u8, w, s)) return true;
    return false;
}

fn isBoilerplateEntity(span: []const u8) bool {
    const b = [_][]const u8{
        "Official Record", "Biographical Record", "University Archive", "Career Notes",
        "Charter Summary", "Profile Summary", "Institutional Fact Sheet", "Official Bulletin",
        "Curriculum Record", "United States", "United Kingdom", "New York", "Question", "Answer",
        "Title", "Passage", "The", "This", "That", "There", "These", "Those", "However",
        "Although", "During", "After", "Before", "Between", "Since", "While", "According",
        "Outside", "Inside", "Within", "Without", "Under", "About", "American", "English",
        "British", "Chinese", "German", "French", "Swedish", "Italian", "Spanish", "Indian",
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    };
    for (b) |x| {
        if (span.len == x.len and containsCaseInsensitive(span, x)) return true;
    }
    return false;
}

fn isTitleAbbrev(w: []const u8) bool {
    if (w.len == 2 and isAsciiUpper(w[0]) and w[1] == '.') return true;
    const abbrevs = [_][]const u8{ "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St.", "Rev.", "Gen.", "Sen.", "Hon.", "Jr.", "Sr." };
    for (abbrevs) |a| if (std.mem.eql(u8, w, a)) return true;
    return false;
}

fn stripPartSuffixCue(s: []const u8) []const u8 {
    if (std.mem.lastIndexOf(u8, s, " (Part ")) |idx| {
        if (s.len > idx + 8 and s[s.len - 1] == ')') {
            var all_digits = true;
            for (s[idx + 7 .. s.len - 1]) |ch| {
                if (ch < '0' or ch > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) return s[0..idx];
        }
    }
    return s;
}

/// Strictly causal entity/cue extractor for N41 test-time parametric self-recall (`pre_answer_slice` has `#tag\n` stripped
/// and contains ONLY bytes strictly preceding the first `CLS_BODY_FIRST` answer byte).
/// Extracts `Title: ...` if present (stripping SQuAD `(Part N)`), else up to 2 capitalized/quoted entity spans from `Question: ...`.
fn extractProbeCues(pre_answer_slice: []const u8, out_cues: *[2][96]u8, out_lens: *[2]usize) usize {
    out_lens.* = .{ 0, 0 };
    if (std.mem.startsWith(u8, pre_answer_slice, "Title: ")) {
        const rest = pre_answer_slice["Title: ".len..];
        const nl = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
        var end = nl;
        while (end > 0 and (rest[end - 1] == ' ' or rest[end - 1] == '\r')) : (end -= 1) {}
        const clean = stripPartSuffixCue(rest[0..end]);
        if (clean.len >= 3) {
            const n = @min(clean.len, out_cues[0].len);
            @memcpy(out_cues[0][0..n], clean[0..n]);
            out_lens[0] = n;
            return 1;
        }
    }

    var text = pre_answer_slice;
    if (std.mem.indexOf(u8, text, "Question: ")) |qp| text = text[qp + "Question: ".len ..];
    if (std.mem.indexOf(u8, text, "\nAnswer:")) |ap| text = text[0..ap];

    const Cand = struct { start: usize, end: usize, score: usize };
    var cands: [24]Cand = undefined;
    var n_cands: usize = 0;

    // 1. Collect quoted spans `"..."`
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '"') {
            const s0 = i + 1;
            if (std.mem.indexOfScalarPos(u8, text, s0, '"')) |s1| {
                const sl = s1 - s0;
                if (sl >= 4 and sl <= 80 and n_cands < cands.len) {
                    cands[n_cands] = .{ .start = s0, .end = s1, .score = sl + 40 };
                    n_cands += 1;
                }
                i = s1 + 1;
                continue;
            }
        }
        i += 1;
    }

    // 2. Collect capitalized entity spans (supporting connectors like `of`, `the`, `de`, `for`, `Dr.`)
    i = 0;
    while (i < text.len) {
        if (!isAsciiUpper(text[i])) {
            i += 1;
            continue;
        }
        if (i > 0 and isAsciiAlnum(text[i - 1])) {
            i += 1;
            continue;
        }
        const span_start = i;
        var span_end = i;
        var cap_words: usize = 0;
        var first_word_end: usize = i;
        var cur = i;
        while (cur < text.len) {
            // Read one word
            const w0 = cur;
            while (cur < text.len and (isAsciiAlnum(text[cur]) or text[cur] == '\'' or text[cur] == '-' or text[cur] == '.')) : (cur += 1) {}
            const word = text[w0..cur];
            if (word.len == 0) break;
            if (cap_words == 0) first_word_end = cur;
            if (isAsciiUpper(word[0])) {
                cap_words += 1;
                span_end = cur;
            } else if (cap_words > 0 and isConnectorWord(word)) {
                // Tentatively allow connector only if another capitalized word follows
            } else {
                break;
            }
            if (cur >= text.len or text[cur] != ' ') break;
            cur += 1;
        }
        while (span_end > span_start and (text[span_end - 1] == '.' or text[span_end - 1] == ',' or text[span_end - 1] == '?' or text[span_end - 1] == ':' or text[span_end - 1] == ';')) {
            if (span_end - span_start == 3 and std.mem.eql(u8, text[span_start..span_end], "Dr.")) break;
            span_end -= 1;
        }
        var s0 = span_start;
        // Strip leading question starter word when followed by another capitalized word (e.g., `Which Arthur's...` or `In University...`)
        if (cap_words >= 2 and first_word_end < span_end and isQuestionStarterWord(text[s0..first_word_end])) {
            s0 = first_word_end;
            while (s0 < span_end and text[s0] == ' ') : (s0 += 1) {}
            cap_words -= 1;
        }
        const span = text[s0..span_end];
        if (span.len >= 4 and span.len <= 80 and !(cap_words == 1 and isQuestionStarterWord(span)) and !isBoilerplateEntity(span)) {
            if (n_cands < cands.len) {
                const bonus: usize = if (cap_words >= 2) 30 else 0;
                cands[n_cands] = .{ .start = s0, .end = span_end, .score = span.len + bonus };
                n_cands += 1;
            }
        }
        i = @max(span_end, i + 1);
    }

    // Pick top up to 2 non-overlapping highest-scoring distinct entity cues
    var picked: usize = 0;
    var used: [24]bool = @splat(false);
    while (picked < 2) {
        var best_idx: ?usize = null;
        var best_sc: usize = 0;
        for (0..n_cands) |ci| {
            if (used[ci]) continue;
            const s_cand = text[cands[ci].start..cands[ci].end];
            var dup = false;
            for (0..picked) |pi| {
                const prev = out_cues[pi][0..out_lens[pi]];
                if (containsCaseInsensitive(prev, s_cand) or containsCaseInsensitive(s_cand, prev)) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (cands[ci].score > best_sc) {
                best_sc = cands[ci].score;
                best_idx = ci;
            }
        }
        const bi = best_idx orelse break;
        used[bi] = true;
        const s_best = text[cands[bi].start..cands[bi].end];
        const n = @min(s_best.len, out_cues[picked].len);
        @memcpy(out_cues[picked][0..n], s_best[0..n]);
        out_lens[picked] = n;
        picked += 1;
    }
    return picked;
}

/// Extract the best newly-mentioned capitalized multi-word entity from a self-recalled trace for associative Hop-2/Hop-3 chaining.
fn extractNextHopEntity(recalled_text: []const u8, visited: []const []const u8, out: *[96]u8) ?usize {
    var best_start: usize = 0;
    var best_end: usize = 0;
    var best_score: usize = 0;

    var i: usize = 0;
    while (i < recalled_text.len) {
        if (!isAsciiUpper(recalled_text[i])) {
            i += 1;
            continue;
        }
        if (i > 0 and isAsciiAlnum(recalled_text[i - 1])) {
            i += 1;
            continue;
        }
        const span_start = i;
        var span_end = i;
        var cap_words: usize = 0;
        var cur = i;
        while (cur < recalled_text.len) {
            const w0 = cur;
            while (cur < recalled_text.len and (isAsciiAlnum(recalled_text[cur]) or recalled_text[cur] == '\'' or recalled_text[cur] == '-' or recalled_text[cur] == '.')) : (cur += 1) {}
            const word = recalled_text[w0..cur];
            if (word.len == 0) break;
            const ends_period = word[word.len - 1] == '.';
            const stop_after_word = ends_period and !isTitleAbbrev(word);
            if (isAsciiUpper(word[0])) {
                cap_words += 1;
                span_end = if (stop_after_word) cur - 1 else cur;
            } else if (cap_words > 0 and isConnectorWord(word)) {
                // connector inside proper name (e.g. `University of Coimbra`)
            } else {
                break;
            }
            if (stop_after_word) break;
            if (cur >= recalled_text.len or recalled_text[cur] != ' ') break;
            cur += 1;
        }
        while (span_end > span_start and (recalled_text[span_end - 1] == '.' or recalled_text[span_end - 1] == ',' or recalled_text[span_end - 1] == ':' or recalled_text[span_end - 1] == ';')) {
            span_end -= 1;
        }
        const span = recalled_text[span_start..span_end];
        if (cap_words >= 2 and span.len >= 6 and span.len <= 80 and !isBoilerplateEntity(span)) {
            var seen = false;
            for (visited) |v| {
                if (v.len >= 3 and (containsCaseInsensitive(v, span) or containsCaseInsensitive(span, v))) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                const sc = span.len + cap_words * 16;
                if (sc > best_score) {
                    best_score = sc;
                    best_start = span_start;
                    best_end = span_end;
                }
            }
        }
        i = @max(span_end, i + 1);
    }
    if (best_score == 0) return null;
    const n = @min(best_end - best_start, out.len);
    @memcpy(out[0..n], recalled_text[best_start .. best_start + n]);
    return n;
}

/// Strictly causal repetition detector: returns true if any 12-byte phrase repeats >= 3 times (degenerate hallucination loop).
pub const SelfRecallMode = enum { prose, rationale };

/// N42 strictly causal tag-free question prompt builder for `--self-recall-mode rationale`:
/// reads ONLY `doc_b[ws.tag_len .. first_bf1]` (never peeking at answer bytes), extracts `Question: <Q>`,
/// and writes `#000000\nQuestion: <Q>\nRecall: ` into `out`. Returns `null` if no `Question: ` marker exists.
fn extractTagFreeQuestionPrompt(doc_b: []const u8, first_bf1: usize, out: []u8) ?usize {
    const q_lim = @min(first_bf1, doc_b.len);
    if (q_lim <= ws.tag_len + 10) return null;
    const pre = doc_b[ws.tag_len..q_lim];
    const qp = std.mem.indexOf(u8, pre, "Question: ") orelse return null;
    const q0 = qp + "Question: ".len;
    var q_end = pre.len;
    if (std.mem.indexOfPos(u8, pre, q0, "\nAnswer:")) |ap| {
        q_end = ap;
    } else if (std.mem.indexOfScalarPos(u8, pre, q0, '\n')) |nl| {
        q_end = nl;
    }
    while (q_end > q0 and (pre[q_end - 1] == ' ' or pre[q_end - 1] == '\r' or pre[q_end - 1] == '\n' or pre[q_end - 1] == '\t')) : (q_end -= 1) {}
    const q_txt = pre[q0..q_end];
    if (q_txt.len < 8) return null;
    const pfx = "#000000\nQuestion: ";
    const sfx = "\nRecall: ";
    const cap_q = @min(q_txt.len, out.len -| (pfx.len + sfx.len));
    if (cap_q < 8) return null;
    @memcpy(out[0..pfx.len], pfx);
    @memcpy(out[pfx.len .. pfx.len + cap_q], q_txt[0..cap_q]);
    @memcpy(out[pfx.len + cap_q .. pfx.len + cap_q + sfx.len], sfx);
    return pfx.len + cap_q + sfx.len;
}

fn isDegenerateRecall(text: []const u8) bool {
    if (text.len < 36) return false;
    var i: usize = 0;
    while (i + 12 <= text.len) : (i += 6) {
        const sub = text[i..][0..12];
        var cnt: usize = 1;
        var pos: usize = i + 12;
        while (std.mem.indexOfPos(u8, text, pos, sub)) |hit| {
            cnt += 1;
            if (cnt >= 3) return true;
            pos = hit + 12;
        }
    }
    return false;
}

const MixScore = struct { bits: f64, is_top1: bool, is_top5: bool };

/// Strictly normalized Bayesian mixture `p_mix(v) = (1 - w_sr) * p_plain(v) + w_sr * p_sr(v)` over V = 256 bytes.
fn scoreMixtureBf1Row(logits_plain: []const f32, logits_sr: []const f32, w_sr: f64, tgt: usize) MixScore {
    var mp: f64 = -std.math.inf(f64);
    var ms: f64 = -std.math.inf(f64);
    for (logits_plain, logits_sr) |lp, ls| {
        mp = @max(mp, @as(f64, lp));
        ms = @max(ms, @as(f64, ls));
    }
    var sp: f64 = 0;
    var ss: f64 = 0;
    var pp: [256]f64 = undefined;
    var ps: [256]f64 = undefined;
    for (logits_plain, logits_sr, 0..) |lp, ls, v| {
        pp[v] = @exp(@as(f64, lp) - mp);
        ps[v] = @exp(@as(f64, ls) - ms);
        sp += pp[v];
        ss += ps[v];
    }
    const inv_sp = 1.0 / @max(sp, 1e-30);
    const inv_ss = 1.0 / @max(ss, 1e-30);
    const w0 = 1.0 - w_sr;
    var pmix: [256]f64 = undefined;
    for (0..256) |v| {
        pmix[v] = w0 * (pp[v] * inv_sp) + w_sr * (ps[v] * inv_ss);
    }
    const pt = @max(pmix[tgt], 1e-30);
    var better: usize = 0;
    for (pmix) |p| {
        if (p > pt) better += 1;
    }
    return .{
        .bits = -@log2(pt),
        .is_top1 = (better == 0),
        .is_top5 = (better < 5),
    };
}

pub fn run(gpa: std.mem.Allocator, io: Io, o: Options, log: *Io.Writer) !void {
    const OnlineSum = struct {
        meta_run: []const u8,
        data_dir: []const u8,
        schedule: []const u8,
        method: []const u8 = "consolidate",
    };
    const onl_text = try readFile(gpa, io, "runs/{s}/summary.json", .{o.online_run});
    defer gpa.free(onl_text);
    const onl_parsed = try std.json.parseFromSlice(OnlineSum, gpa, onl_text, .{ .ignore_unknown_fields = true });
    defer onl_parsed.deinit();
    const onl = onl_parsed.value;

    const MetaSum = struct {
        model: struct {
            arch: []const u8,
            d_model: u32,
            n_layers: u32,
            n_heads: u32,
            d_ff: u32,
            seq_len: u32,
            context: std.json.Value,
            enc_layers: u32 = 1,
            enc2_layers: u32 = 0,
            main_layers: u32 = 2,
            dec2_layers: u32 = 0,
            dec_layers: u32 = 1,
            enc_window: u32 = 31,
            mid_window: u32 = 31,
            dec2_window: u32 = 0,
            dec_window: u32 = 31,
            n_max: u32 = 16,
            n_max2: u32 = 16,
            target_ratio: f32 = 4,
            target_ratio2: f32 = 4,
            ratio_weight: f32 = 0.03,
            ratio_weight2: f32 = 0.03,
            pool_main: bool = false,
            pool_gate: bool = false,
            l1_cls: bool = false,
            l2_route_k: u32 = 0,
            l2_route_l1: bool = false,
            aux: ?auxmod.SummaryAux = null,
            mem: ?fastmem.SummaryMem = null,
            moe: ?slowmoe.SummaryMoe = null,
        },
    };
    const meta_text = try readFile(gpa, io, "runs/{s}/summary.json", .{onl.meta_run});
    defer gpa.free(meta_text);
    const meta_parsed = try std.json.parseFromSlice(MetaSum, gpa, meta_text, .{ .ignore_unknown_fields = true });
    defer meta_parsed.deinit();
    const m = meta_parsed.value.model;

    if (std.mem.eql(u8, m.arch, "flat")) {
        var c: Config = .{
            .d_model = m.d_model,
            .n_layers = m.n_layers,
            .n_heads = m.n_heads,
            .d_ff = m.d_ff,
            .seq_len = m.seq_len,
            .aux = try auxmod.SummaryAux.config(m.aux),
            .mem = fastmem.SummaryMem.toConfig(m.mem),
        };
        c.context = switch (m.context) {
            .integer => |w| @intCast(w),
            else => null,
        };
        try c.validate();
        try runWithModel(gpt.Model, c, gpa, io, o, onl.meta_run, onl.data_dir, onl.schedule, log);
    } else if (std.mem.eql(u8, m.arch, "bdet")) {
        const c: bdet_cfg.BdetConfig = .{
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
            .aux = try auxmod.SummaryAux.config(m.aux),
            .mem = fastmem.SummaryMem.toConfig(m.mem),
            .moe = slowmoe.SummaryMoe.toConfig(m.moe),
        };
        try c.validate();
        try runWithModel(bdet.Model, c, gpa, io, o, onl.meta_run, onl.data_dir, onl.schedule, log);
    } else return error.UnsupportedArch;
}

fn runWithModel(
    comptime M: type,
    c: anytype,
    gpa: std.mem.Allocator,
    io: Io,
    o: Options,
    meta_run: []const u8,
    data_dir: []const u8,
    sch: []const u8,
    log: *Io.Writer,
) !void {
    const t_start = Io.Clock.awake.now(io);
    const T: usize = c.seq_len;
    const N: usize = T / 2;
    const L_tot: usize = o.cue_bytes + o.gen_bytes;
    if (o.cue_bytes < ws.tag_len or o.gen_bytes == 0 or L_tot > N or o.samples == 0 or o.epi_delta_alpha < 0.0 or o.epi_delta_alpha > 1.0) {
        std.log.err("invalid recall parameters: cue={d}, gen={d}, N={d}, epi_delta_alpha={d:.2}", .{ o.cue_bytes, o.gen_bytes, N, o.epi_delta_alpha });
        return error.InvalidConfig;
    }

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // ---- Load stream & probes ----
    const stream = try readFile(arena, io, "{s}/stream_{s}.bytes", .{ data_dir, sch });
    const probe = try readFile(arena, io, "{s}/probe_{s}.bytes", .{ data_dir, sch });
    const probe_cls = try readFile(arena, io, "{s}/probe_{s}.cls", .{ data_dir, sch });
    const docs_rows = try csvRows(arena, try readFile(arena, io, "{s}/stream_{s}.docs.csv", .{ data_dir, sch }));
    const probe_rows = try csvRows(arena, try readFile(arena, io, "{s}/probe_{s}.csv", .{ data_dir, sch }));
    const S = stream.len / N;
    const P = probe.len / T;
    if (docs_rows.len != S or probe_rows.len != P or probe_cls.len != probe.len) return error.BadDataFile;

    // Collect recurring worlds in chronological order of first appearance (intro k == 0)
    const DocRec = struct { wid: u64, kind: ws.WorldKind, k: u64 };
    const docs = try arena.alloc(DocRec, S);
    var rec_wids: std.ArrayList(u64) = .empty;
    var rec_idx_map = std.AutoHashMap(u64, usize).init(arena);
    for (docs_rows, docs) |r, *d| {
        const wid = try parseU64(r[1]);
        const kind = std.meta.stringToEnum(ws.WorldKind, r[2]) orelse return error.BadDataFile;
        const k = try parseU64(r[3]);
        d.* = .{ .wid = wid, .kind = kind, .k = k };
        if (kind == .recurring and !rec_idx_map.contains(wid)) {
            try rec_idx_map.put(wid, rec_wids.items.len);
            try rec_wids.append(arena, wid);
        }
    }
    const W_rec = rec_wids.items.len;
    if (W_rec == 0) return error.BadDataFile;

    // Collect control worlds from probe_rows (`ctx_control` has intro doc in prefix half, `never` has test chunks)
    const ProbeRec = struct { wid: u64, kind: ws.WorldKind, variant: ws.ProbeVariant };
    const probes = try arena.alloc(ProbeRec, P);
    var ctrl_wids: std.ArrayList(u64) = .empty;
    var ctrl_idx_map = std.AutoHashMap(u64, usize).init(arena);
    for (probe_rows, probes) |r, *pr| {
        const wid = try parseU64(r[1]);
        const kind = std.meta.stringToEnum(ws.WorldKind, r[2]) orelse return error.BadDataFile;
        const variant = std.meta.stringToEnum(ws.ProbeVariant, r[3]) orelse return error.BadDataFile;
        pr.* = .{ .wid = wid, .kind = kind, .variant = variant };
        if (kind == .control and variant == .ctx_control and !ctrl_idx_map.contains(wid)) {
            try ctrl_idx_map.put(wid, ctrl_wids.items.len);
            try ctrl_wids.append(arena, wid);
        }
    }
    const W_ctrl = ctrl_wids.items.len;
    const W_tot = W_rec + W_ctrl;

    // Assemble per-world cue & unseen reference text (detecting belief-revision intros when k == 0 recurs)
    const world_refs = try arena.alloc(WorldRef, W_tot);
    var ref_builders = try arena.alloc(std.ArrayList(u8), W_tot);
    var stale_builders = try arena.alloc(std.ArrayList(u8), W_tot);
    const is_revised = try arena.alloc(bool, W_tot);
    for (0..W_tot) |w| {
        ref_builders[w] = .empty;
        stale_builders[w] = .empty;
        is_revised[w] = false;
    }
    var world_cues = try arena.alloc(?[]const u8, W_tot);
    @memset(world_cues, null);
    var n_revised_worlds: usize = 0;

    for (docs, 0..) |d, i| {
        if (d.kind != .recurring) continue;
        const wi = rec_idx_map.get(d.wid).?;
        const doc_b = stream[i * N ..][0..N];
        if (d.k == 0) {
            if (world_cues[wi] != null) {
                // N21 belief revision: save prior Version A reference as stale, reset to Version B!
                if (!is_revised[wi]) {
                    is_revised[wi] = true;
                    n_revised_worlds += 1;
                }
                stale_builders[wi].clearRetainingCapacity();
                try stale_builders[wi].appendSlice(arena, world_cues[wi].?[ws.tag_len..]);
                try stale_builders[wi].appendSlice(arena, ref_builders[wi].items);
                ref_builders[wi].clearRetainingCapacity();
            }
            world_cues[wi] = doc_b[0..o.cue_bytes];
            try ref_builders[wi].appendSlice(arena, doc_b[o.cue_bytes..N]);
        } else {
            try ref_builders[wi].append(arena, '\n');
            try ref_builders[wi].appendSlice(arena, doc_b[ws.tag_len..N]);
        }
    }
    for (probes, 0..) |pr, pi| {
        if (pr.kind != .control) continue;
        const ci_opt = ctrl_idx_map.get(pr.wid);
        if (ci_opt == null) continue;
        const wi = W_rec + ci_opt.?;
        const pref_b = probe[pi * T ..][0..N];
        const test_b = probe[pi * T + N ..][0..N];
        if (pr.variant == .ctx_control and world_cues[wi] == null) {
            world_cues[wi] = pref_b[0..o.cue_bytes];
            try ref_builders[wi].appendSlice(arena, pref_b[o.cue_bytes..N]);
        } else if (pr.variant == .never) {
            try ref_builders[wi].append(arena, '\n');
            try ref_builders[wi].appendSlice(arena, test_b[ws.tag_len..N]);
        }
    }

    // Build document frequency across recurring worlds so V(w) keeps ONLY world-distinctive words (df <= 10%)
    var raw_word_sets = try arena.alloc(std.StringHashMap(void), W_tot);
    var df_map = std.StringHashMap(u32).init(arena);
    for (0..W_tot) |w| {
        raw_word_sets[w] = std.StringHashMap(void).init(arena);
        try extractWords(arena, ref_builders[w].items, 5, &raw_word_sets[w]);
        if (w < W_rec) {
            var it = raw_word_sets[w].keyIterator();
            while (it.next()) |kp| {
                const gop = try df_map.getOrPut(kp.*);
                if (!gop.found_existing) gop.value_ptr.* = 1 else gop.value_ptr.* += 1;
            }
        }
    }
    const max_df: u32 = @max(@as(u32, 2), @as(u32, @intCast(W_rec / 10)));
    var total_tgt_words: usize = 0;
    for (0..W_tot) |w| {
        const is_ctrl = w >= W_rec;
        const q: usize = if (is_ctrl) 4 else @min(@as(usize, 3), (w * 4) / W_rec);
        const cue_s = world_cues[w] orelse return error.BadDataFile;
        var cue_words = std.StringHashMap(void).init(arena);
        try extractWords(arena, cue_s, 4, &cue_words);

        var tgt = std.StringHashMap(void).init(arena);
        var it = raw_word_sets[w].keyIterator();
        while (it.next()) |kp| {
            const word = kp.*;
            if (cue_words.contains(word)) continue;
            if ((df_map.get(word) orelse 0) > max_df) continue;
            try tgt.put(word, {});
        }
        if (!is_ctrl) total_tgt_words += tgt.count();

        var stale_w = std.StringHashMap(void).init(arena);
        if (is_revised[w]) {
            var raw_stale = std.StringHashMap(void).init(arena);
            try extractWords(arena, stale_builders[w].items, 5, &raw_stale);
            var sit = raw_stale.keyIterator();
            while (sit.next()) |kp| {
                const word = kp.*;
                if (cue_words.contains(word) or tgt.contains(word)) continue;
                if ((df_map.get(word) orelse 0) > max_df) continue;
                try stale_w.put(word, {});
            }
        }

        var g4 = std.AutoHashMap(u32, void).init(arena);
        const uref = ref_builders[w].items;
        if (uref.len >= 4) {
            for (0..uref.len - 3) |pos| try g4.put(pack4(uref[pos..][0..4]), {});
        }
        world_refs[w] = .{
            .wid = if (is_ctrl) ctrl_wids.items[w - W_rec] else rec_wids.items[w],
            .is_control = is_ctrl,
            .is_revised = is_revised[w],
            .quartile = q,
            .cue = cue_s,
            .unseen_ref = uref,
            .target_words = tgt,
            .stale_words = stale_w,
            .ref_4grams = g4,
        };
    }

    // Collect indices of recurring `after` probes for Task B
    var after_probe_ids: std.ArrayList(usize) = .empty;
    var after_probe_q: std.ArrayList(usize) = .empty;
    for (probes, 0..) |pr, pi| {
        if (pr.kind == .recurring and pr.variant == .after) {
            const wi = rec_idx_map.get(pr.wid).?;
            try after_probe_ids.append(arena, pi);
            try after_probe_q.append(arena, world_refs[wi].quartile);
        }
    }

    // ---- Device, model, and saved parameters ----
    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (!o.tf32) try dev.setTf32(false) else if (o.fp16) try dev.setFp16Tc(true);
    const B_alloc: usize = blk: {
        if (comptime M == bdet.Model) {
            if (dev.memInfo()) |mi| {
                // N28 exact architecture-aware VRAM budget so 145M (d=384) and 340M+ (d=512)
                // auto-size safely on L4/A100/T4 while unlocking b_gen=64 via max_b=64.
                const d_u: u64 = c.d_model;
                const ff_u: u64 = c.d_ff;
                const h_u: u64 = c.n_heads;
                const l_tot: u64 = @as(u64, c.enc_layers) + @as(u64, c.main_layers) + @as(u64, c.dec_layers);
                const l_hi: u64 = if (c.mem.enabled()) @as(u64, c.main_layers) - @as(u64, c.mem.insertAfter(c.main_layers)) else 0;
                const e_u: u64 = c.moe.experts;
                const de_u: u64 = c.moe.d_exp;
                const k_u: u64 = c.moe.topk;
                const p_dense: u64 = 512 * d_u + 2 * d_u * d_u + l_tot * (2 * d_u + 4 * d_u * d_u + 2 * d_u * ff_u);
                const p_moe: u64 = if (c.moe.enabled()) l_hi * (2 * d_u * e_u + 2 * e_u * d_u * de_u) else 0;
                const fixed_b: u64 = (p_dense + p_moe + 500_000) * 18 + 3_500_000_000;
                const n1: u64 = T;
                const st_b: u64 = (l_tot + 4) * n1 * d_u * 4 + l_tot * n1 * (28 * d_u + 6 * ff_u + 4 * h_u + 8);
                const ws_b: u64 = n1 * (54 * d_u + 6 * ff_u + 4 * h_u + 1060);
                const moe_b: u64 = if (c.moe.enabled()) l_hi * n1 * (4 * e_u + 12 * k_u + 8 * k_u * de_u + 4 * k_u * d_u) + n1 * (8 * e_u + 8 * d_u + 12 * k_u * d_u + 4 * k_u * de_u + 4 * k_u) else 0;
                const fm_b: u64 = if (c.mem.enabled()) n1 * (8 * d_u + 12 * @as(u64, c.mem.heads) + 4096) else 0;
                const act_per_b: u64 = @max(@as(u64, 1), st_b + ws_b + moe_b + fm_b);
                if (mi.free > fixed_b) {
                    const fit: usize = @intCast((mi.free - fixed_b) / act_per_b);
                    break :blk @max(@as(usize, 2), @min(@as(usize, 16), fit));
                }
            } else |_| {}
        }
        break :blk 2;
    };
    var model = try M.init(gpa, &dev, c, B_alloc);
    defer model.deinit();

    // Load θ_0 (prefer best_params.bin unless overridden)
    const p0_raw: []u8 = blk: {
        if (o.params_file) |pf| {
            break :blk try readFile(gpa, io, "runs/{s}/{s}", .{ meta_run, pf });
        }
        if (try tryReadFile(gpa, io, "runs/{s}/best_params.bin", .{meta_run})) |raw| break :blk raw;
        break :blk try readFile(gpa, io, "runs/{s}/params.bin", .{meta_run});
    };
    defer gpa.free(p0_raw);
    if (p0_raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
    const p0 = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p0);
    @memcpy(std.mem.sliceAsBytes(p0), p0_raw);

    // Load θ_end (`params_final.bin` in `runs/<online_run>/`)
    const pf_raw = try readFile(gpa, io, "runs/{s}/params_final.bin", .{o.online_run});
    defer gpa.free(pf_raw);
    if (pf_raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
    const p_end = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(p_end);
    @memcpy(std.mem.sliceAsBytes(p_end), pf_raw);

    // Load optional N22 AddonMoE (`addon_final.bin`)
    var addon_moe: ?addonmod.AddonMoE = null;
    defer if (addon_moe) |*am| am.deinit();
    if (comptime M == bdet.Model) {
        var ad_buf: [512]u8 = undefined;
        const ad_path = try std.fmt.bufPrint(&ad_buf, "runs/{s}/addon_final.bin", .{o.online_run});
        addon_moe = addonmod.AddonMoE.load(gpa, &dev, io, ad_path, model.max_n) catch |e| switch (e) {
            error.FileNotFound => null,
            else => return e,
        };
        if (addon_moe) |*am| model.attachAddon(am);
    }
    // Load optional N42 script-adaptive UTF-8 byte-chunking adapter (`chunk_utf8_final.bin`)
    var chunk_utf8: ?bdet.ChunkUtf8Adapter = null;
    defer if (chunk_utf8) |*ca| ca.deinit();
    if (comptime M == bdet.Model) {
        var cu_buf: [512]u8 = undefined;
        const cu_path = try std.fmt.bufPrint(&cu_buf, "runs/{s}/chunk_utf8_final.bin", .{o.online_run});
        chunk_utf8 = bdet.ChunkUtf8Adapter.load(&dev, io, cu_path) catch |e| switch (e) {
            error.FileNotFound => null,
            else => return e,
        };
        if (chunk_utf8) |*ca| model.setChunkUtf8Adapter(ca);
    }

    // Load optional FastMem state (`m_final.bin`)
    var m_end_dev: ?ops.Buf = null;
    defer if (m_end_dev) |mb| dev.free(mb);
    if (c.mem.enabled()) {
        if (try tryReadFile(gpa, io, "runs/{s}/m_final.bin", .{o.online_run})) |mf_raw| {
            defer gpa.free(mf_raw);
            if (mf_raw.len != c.mem.stateElems() * @sizeOf(f32)) return error.ParamMismatch;
            const mh = try gpa.alloc(f32, c.mem.stateElems());
            defer gpa.free(mh);
            @memcpy(std.mem.sliceAsBytes(mh), mf_raw);
            const mb = try dev.alloc(f32, c.mem.stateElems());
            try dev.upload(f32, mb, mh);
            m_end_dev = mb;
        }
    }

    // Load or construct optional N19 EpisodicStore (`episodic_final.bin` or `--epi-cap K`)
    var epi_store: ?episodic.Store = null;
    defer if (epi_store) |*es| es.deinit();
    if (o.epi_cap > 0) {
        if (o.epi_bytes < ws.tag_len or o.epi_bytes > N) {
            std.log.err("invalid recall --epi-bytes {d} (must be in [{d}, {d}])", .{ o.epi_bytes, ws.tag_len, N });
            return error.InvalidConfig;
        }
        var es = try episodic.Store.init(gpa, o.epi_cap, o.epi_bytes, o.epi_policy, o.epi_key orelse .tag_or_content);
        errdefer es.deinit();
        for (docs, 0..) |d, i| {
            const doc_b = stream[i * N ..][0..N];
            const tg = try ws.parseTag(doc_b);
            try es.add(doc_b, tg, d.k == 0);
        }
        epi_store = es;
    } else {
        var ep_buf: [512]u8 = undefined;
        const ep_path = try std.fmt.bufPrint(&ep_buf, "runs/{s}/episodic_final.bin", .{o.online_run});
        epi_store = episodic.Store.load(gpa, io, ep_path, o.epi_key) catch |e| switch (e) {
            error.FileNotFound => null,
            else => return e,
        };
    }

    // Pre-resolve episodic Task A & Task B matches and retrieval accuracy diagnostics
    const world_epi = try arena.alloc(?[]const u8, W_tot);
    @memset(world_epi, null);
    var epi_rec_hits: usize = 0;
    var epi_rec_correct: usize = 0;
    var epi_ctrl_hits: usize = 0;
    var epi_prefix_len_a: usize = 0;

    // N20 Task D: Cross-paragraph unseen-probe semantic retrieval benchmark (lexical vs neural embed vs fused)
    const SemRetStat = struct {
        rec_n: usize = 0,
        rec_hits: usize = 0,
        rec_correct: usize = 0,
        ctrl_n: usize = 0,
        ctrl_fp: usize = 0,
        fn hitRate(s: @This()) f64 {
            return if (s.rec_n == 0) 0 else @as(f64, @floatFromInt(s.rec_hits)) / @as(f64, @floatFromInt(s.rec_n));
        }
        fn prec(s: @This()) f64 {
            return if (s.rec_hits == 0) 0 else @as(f64, @floatFromInt(s.rec_correct)) / @as(f64, @floatFromInt(s.rec_hits));
        }
        fn recallExact(s: @This()) f64 {
            return if (s.rec_n == 0) 0 else @as(f64, @floatFromInt(s.rec_correct)) / @as(f64, @floatFromInt(s.rec_n));
        }
        fn fpRate(s: @This()) f64 {
            return if (s.ctrl_n == 0) 0 else @as(f64, @floatFromInt(s.ctrl_fp)) / @as(f64, @floatFromInt(s.ctrl_n));
        }
    };
    var sem_bench_active = false;
    var sem_lit: [10]SemRetStat = @splat(.{}); // [0]=content..[8]=rerank, [9]=ctrl
    var sem_xpara: [10]SemRetStat = @splat(.{});
    var sem_q_ns: [10]u64 = @splat(0);
    var sem_q_n: [10]u64 = @splat(0);
    var ivf_build_s: f64 = 0.0;

    var sem_keyer: ?keyer.Keyer = if (o.epi_keyer) |kp| try keyer.Keyer.load(gpa, io, kp) else null;
    defer if (sem_keyer) |*sk| sk.deinit();
    var mv_keyer_opt: ?keyer.Keyer = if (o.epi_mv_keyer) |kp| try keyer.Keyer.load(gpa, io, kp) else null;
    defer if (mv_keyer_opt) |*mk| mk.deinit();
    var mem_ctrl_opt: ?ctrlmod.MemController = if (o.mem_ctrl) |cp| try ctrlmod.MemController.load(gpa, io, cp) else null;
    var trace_writer: ?ctrlmod.TraceWriter = if (o.ctrl_dump != null) try ctrlmod.TraceWriter.init(gpa) else null;
    defer if (trace_writer) |*tw| tw.deinit();

    // Task B `after` probe episodic pre-split (populated inside the frozen-θ_0 episodic block below)
    var ap_hit_idx: std.ArrayList(usize) = .empty;
    var ap_hit_ep: std.ArrayList([]const u8) = .empty;
    var ap_miss_idx: std.ArrayList(usize) = .empty;
    const n_ap_all = after_probe_ids.items.len;
    const ap_has_epi = try arena.alloc(bool, n_ap_all);
    @memset(ap_has_epi, false);
    const ap_p_admit = try arena.alloc(f32, n_ap_all);
    @memset(ap_p_admit, 0.0);
    const ap_n_hops = try arena.alloc(u8, n_ap_all);
    @memset(ap_n_hops, 0);
    const ap_min_hop_p = try arena.alloc(f32, n_ap_all);
    @memset(ap_min_hop_p, 0.0);
    const world_p_admit = try arena.alloc(f32, W_tot);
    @memset(world_p_admit, 0.0);
    var epi_b_len: usize = 0;
    var task_b_correct: usize = 0;
    var task_b_hop2_hits: usize = 0;
    var task_b_hop2_correct: usize = 0;
    var task_b_hop3_hits: usize = 0;
    var task_b_hop3_correct: usize = 0;
    var task_b_joint2_correct: usize = 0;
    var task_b_joint_all_correct: usize = 0;
    var task_b_hops_sum: usize = 0;
    const epi_hops: usize = @max(@as(usize, 1), @min(o.epi_hops, 4));

    // Optional N36/N37 `multihop_map.json` sidecar (strictly for oracle tag upper bound & post-hoc hop metrics;
    // supports both legacy `{hop1_tag, hop2_tag}` and generalized `{hop_tags: [...]}` for 2..4 hops).
    const GoldChain = struct {
        tags: [4]u32 = @splat(0),
        len: u8 = 0,
        fn contains(self: @This(), tag: u32) bool {
            for (self.tags[0..self.len]) |t| {
                if (t == tag) return true;
            }
            return false;
        }
    };
    var hop_map = std.AutoHashMap(usize, GoldChain).init(arena);
    if (try tryReadFile(arena, io, "{s}/multihop_map.json", .{data_dir})) |mh_raw| {
        const HopEntry = struct {
            probe: usize,
            hop1_tag: ?u32 = null,
            hop2_tag: ?u32 = null,
            hop_tags: ?[]const u32 = null,
        };
        const MultihopMap = struct { probes: []HopEntry = &.{} };
        if (std.json.parseFromSliceLeaky(MultihopMap, arena, mh_raw, .{ .ignore_unknown_fields = true })) |mh| {
            for (mh.probes) |he| {
                var gc: GoldChain = .{};
                if (he.hop_tags) |ht| {
                    const n_ht = @min(ht.len, 4);
                    for (0..n_ht) |k| gc.tags[k] = ht[k];
                    gc.len = @intCast(n_ht);
                } else if (he.hop1_tag != null and he.hop2_tag != null) {
                    gc.tags[0] = he.hop1_tag.?;
                    gc.tags[1] = he.hop2_tag.?;
                    gc.len = 2;
                }
                if (gc.len > 0) try hop_map.put(he.probe, gc);
            }
        } else |_| {}
    }

    if (epi_store) |*es| {
        const mv_sk: ?*const keyer.Keyer = if (mv_keyer_opt) |*mk| mk else if (sem_keyer) |*sk| sk else null;
        if (o.epi_ent_thresh) |et| es.min_ent_strong = et;
        if (o.epi_ent_cos) |ec| es.min_ent_cos = ec;
        if (o.epi_mv_thresh) |mt| {
            es.min_mv_sim = mt;
        } else if (mv_sk) |mk| {
            if (mk.mv_k > 0) es.min_mv_sim = mk.cal_thresh;
        }
        if (o.epi_mv_margin) |mm| es.min_mv_margin = mm;
        es.z_fusion = o.epi_z_fusion;
        es.z_admit = o.epi_z_admit;
        es.rerank = o.epi_rerank;
        es.evt_scale = o.epi_evt_scale;
        if (mem_ctrl_opt) |*mc| {
            es.ctrl = mc;
            es.ctrl_admit_thresh_override = o.ctrl_admit_thresh;
            es.ctrl_hop_thresh_override = o.ctrl_hop_thresh;
        }
        epi_prefix_len_a = @min(es.epi_bytes, T -| L_tot);
        const tag_free_mode = (es.key_mode == .content or es.key_mode == .embed or es.key_mode == .sem_lex or es.key_mode == .ent_sem or es.key_mode == .mv_sem or es.key_mode == .mv_embed);
        const doc_strip: bool = if (sem_keyer) |*sk| sk.strip_templates else false;
        const mv_strip: bool = if (mv_sk) |mk| mk.strip_templates else doc_strip;
        var st_buf1: [512]u8 = undefined;
        var st_buf2: [512]u8 = undefined;
        const emode: u8 = if (sem_keyer) |*sk| sk.embed_mode else 0;
        const raw_dim: usize = if (emode == 2 and (comptime M == bdet.Model) and c.mem.enabled()) 2 * @as(usize, c.d_model) else c.d_model;
        const raw_emb_h = try gpa.alloc(f32, raw_dim);
        defer gpa.free(raw_emb_h);
        const emb_dim: usize = if (sem_keyer) |*sk| blk: {
            if (sk.d_in != raw_dim) return error.ParamMismatch;
            break :blk sk.d_out;
        } else raw_dim;
        const proj_emb_h = try gpa.alloc(f32, emb_dim);
        defer gpa.free(proj_emb_h);
        const mv_emode: u8 = if (mv_sk) |mk| mk.embed_mode else emode;
        const mv_raw_dim: usize = if (mv_emode == 2 and (comptime M == bdet.Model) and c.mem.enabled()) 2 * @as(usize, c.d_model) else c.d_model;
        const mv_dim: usize = if (mv_sk) |mk| blk: {
            if (mk.d_in != mv_raw_dim) return error.ParamMismatch;
            break :blk mk.d_out;
        } else mv_raw_dim;
        const default_mv_k: usize = if (mv_sk != null and mv_sk.?.mv_k > 0) @as(usize, mv_sk.?.mv_k) else 8;
        const mv_k: usize = if ((comptime M == bdet.Model) and (o.epi_mv_k > 0 or es.key_mode == .mv_sem or es.key_mode == .mv_embed or mv_keyer_opt != null)) (if (o.epi_mv_k > 0) o.epi_mv_k else default_mv_k) else 0;
        const mv_raw_h: []f32 = if (mv_k > 0) try gpa.alloc(f32, mv_k * mv_raw_dim) else &.{};
        defer if (mv_k > 0) gpa.free(mv_raw_h);
        const mv_proj_h: []f32 = if (mv_k > 0) try gpa.alloc(f32, mv_k * mv_dim) else &.{};
        defer if (mv_k > 0) gpa.free(mv_proj_h);
        if (tag_free_mode) {
            // Populate frozen drift-free neural chunk embeddings (θ_0, M = 0, AddonMoE off) for every stored episode
            try model.setParams(p0);
            if (comptime M == bdet.Model) {
                model.setAddonActive(false);
                model.setChunkUtf8Active(false);
            }
            try es.initEmbeddings(emb_dim);
            if (mv_k > 0) try es.initMultiVec(mv_k, mv_dim);
            if (sem_keyer) |*sk| {
                es.emb_precentered = true;
                es.min_embed_sim = o.epi_embed_thresh orelse sk.cal_thresh;
            } else if (o.epi_embed_thresh) |th| {
                es.min_embed_sim = th;
            }
            for (0..es.n) |s_i| {
                const sb_full = es.slotBody(s_i);
                const sb_emb = sb_full[0..@min(sb_full.len, 248)];
                const sb_doc = keyer.prepareEmbedText(sb_emb, doc_strip, &st_buf1);
                if (comptime M == bdet.Model) try model.extractEmbedMode(sb_doc, emode, raw_emb_h) else try model.extractEmbed(sb_doc, raw_emb_h);
                if (sem_keyer) |*sk| {
                    sk.project(raw_emb_h, proj_emb_h);
                    es.setSlotEmbed(s_i, proj_emb_h);
                } else {
                    es.setSlotEmbed(s_i, raw_emb_h);
                }
                if (comptime M == bdet.Model) if (mv_k > 0) {
                    const sb_mv = keyer.prepareEmbedText(sb_emb, mv_strip, &st_buf2);
                    const n_ch = try model.extractTopChunkEmbeds(sb_mv, mv_emode, mv_k, mv_raw_h);
                    if (mv_sk) |mk| {
                        for (0..n_ch) |ci_k| mk.project(mv_raw_h[ci_k * mv_raw_dim ..][0..mv_raw_dim], mv_proj_h[ci_k * mv_dim ..][0..mv_dim]);
                        es.setSlotMultiVec(s_i, mv_proj_h, n_ch);
                    } else {
                        es.setSlotMultiVec(s_i, mv_raw_h, n_ch);
                    }
                };
            }
            if (o.epi_ivf_clusters > 0) {
                const t_ivf0 = Io.Clock.awake.now(io);
                try es.initIvf(o.epi_ivf_clusters, o.epi_ivf_nprobe);
                ivf_build_s = @as(f64, @floatFromInt(t_ivf0.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
            }
            sem_bench_active = true;
        }
        for (world_refs, 0..) |wr, wi| {
            const q_tag: ?u32 = if (tag_free_mode) null else (ws.parseTag(wr.cue) catch null);
            var q_vec_opt: ?[]const f32 = null;
            var q_mv_opt: ?[]const f32 = null;
            var q_mv_n: usize = 0;
            if (tag_free_mode and wr.cue.len > ws.tag_len) {
                const cue_doc = keyer.prepareEmbedText(wr.cue[ws.tag_len..], doc_strip, &st_buf1);
                if (comptime M == bdet.Model) try model.extractEmbedMode(cue_doc, emode, raw_emb_h) else try model.extractEmbed(cue_doc, raw_emb_h);
                if (sem_keyer) |*sk| {
                    sk.project(raw_emb_h, proj_emb_h);
                    q_vec_opt = proj_emb_h;
                } else {
                    q_vec_opt = raw_emb_h;
                }
                if (comptime M == bdet.Model) if (mv_k > 0) {
                    const cue_mv = keyer.prepareEmbedText(wr.cue[ws.tag_len..], mv_strip, &st_buf2);
                    q_mv_n = try model.extractTopChunkEmbeds(cue_mv, mv_emode, mv_k, mv_raw_h);
                    if (mv_sk) |mk| {
                        for (0..q_mv_n) |ci_k| mk.project(mv_raw_h[ci_k * mv_raw_dim ..][0..mv_raw_dim], mv_proj_h[ci_k * mv_dim ..][0..mv_dim]);
                        q_mv_opt = mv_proj_h;
                    } else {
                        q_mv_opt = mv_raw_h;
                    }
                };
            }
            if (sem_bench_active) {
                const true_tag = ws.parseTag(wr.cue) catch std.math.maxInt(u32);
                const m_lex = es.queryContent(wr.cue);
                const m_emb = if (q_vec_opt) |qv| es.queryEmbed(qv, null) else null;
                const m_fus = es.querySemLex(wr.cue, q_vec_opt);
                const m_ent = es.queryEntity(wr.cue);
                const m_es = es.queryEntSem(wr.cue, q_vec_opt);
                const m_mv = if (q_mv_opt) |qm| es.queryMultiVec(qm, q_mv_n) else null;
                const m_mves = es.queryMvEntSemRaw(wr.cue, q_vec_opt, q_mv_opt, q_mv_n);
                const m_zmves = es.queryMvEntSemZ(wr.cue, q_vec_opt, q_mv_opt, q_mv_n);
                const m_rerank = es.queryMvEntSemRerank(wr.cue, q_vec_opt, q_mv_opt, q_mv_n);
                const m_ctrl: ?episodic.SlotMatch = if (mem_ctrl_opt) |*mc|
                    (if ((mc.trained_mask & 1) != 0) es.queryMvEntSemCtrl(wr.cue, q_vec_opt, q_mv_opt, q_mv_n, mc) else null)
                else
                    null;
                const ms = [10]?episodic.SlotMatch{ m_lex, m_emb, m_fus, m_ent, m_es, m_mv, m_mves, m_zmves, m_rerank, m_ctrl };
                for (ms, 0..) |hm, k_i| {
                    if (wr.is_control) {
                        sem_lit[k_i].ctrl_n += 1;
                        if (hm != null) sem_lit[k_i].ctrl_fp += 1;
                    } else {
                        sem_lit[k_i].rec_n += 1;
                        if (hm) |m_h| {
                            sem_lit[k_i].rec_hits += 1;
                            if (m_h.tag == true_tag) sem_lit[k_i].rec_correct += 1;
                        }
                    }
                }
                if (trace_writer) |*tw| {
                    const pool = es.collectRerankPool(wr.cue, q_vec_opt, q_mv_opt, q_mv_n);
                    if (pool.n > 0) {
                        var g_idx: i8 = -1;
                        if (!wr.is_control) {
                            for (0..pool.n) |ci| {
                                if (es.slotTag(pool.slots[ci]) == true_tag) {
                                    g_idx = @intCast(ci);
                                    break;
                                }
                            }
                        }
                        var rec: ctrlmod.RerankAdmitRec = .{
                            .n_cands = @intCast(pool.n),
                            .gold_idx = g_idx,
                            .is_ctrl = if (wr.is_control) 1 else 0,
                            .dual_agree_top = pool.dual[0],
                            .cands = pool.feats,
                            .cand_dual = pool.dual,
                        };
                        try tw.writeRerankAdmit(&rec);
                    }
                }
            }
            if (es.queryWithMultiVec(wr.cue, q_tag, q_vec_opt, q_mv_opt, q_mv_n)) |hm| {
                const use_len = @min(hm.data.len, epi_prefix_len_a);
                if (use_len > 0) {
                    world_epi[wi] = hm.data[0..use_len];
                    world_p_admit[wi] = hm.conf;
                    if (wr.is_control) {
                        epi_ctrl_hits += 1;
                    } else {
                        epi_rec_hits += 1;
                        const true_tag = ws.parseTag(wr.cue) catch std.math.maxInt(u32);
                        if (hm.tag == true_tag) epi_rec_correct += 1;
                    }
                }
            }
        }
        // Task D cross-paragraph unseen-probe retrieval: 1 unseen `after` probe per recurring world
        // and 1 unseen `never` probe per control world (first 96 B with `#tag\n` stripped!).
        if (sem_bench_active) {
            var seen_rec_p = std.AutoHashMap(u64, void).init(arena);
            var seen_ctrl_p = std.AutoHashMap(u64, void).init(arena);
            const xpara_len: usize = @min(@as(usize, 96), N);
            for (probes, 0..) |pr, pi| {
                const is_rec_after = (pr.kind == .recurring and pr.variant == .after);
                const is_ctrl_never = (pr.kind == .control and pr.variant == .never);
                if (!is_rec_after and !is_ctrl_never) continue;
                if (is_rec_after) {
                    if (seen_rec_p.contains(pr.wid)) continue;
                    try seen_rec_p.put(pr.wid, {});
                } else {
                    if (seen_ctrl_p.contains(pr.wid)) continue;
                    try seen_ctrl_p.put(pr.wid, {});
                }
                const doc_b = probe[pi * T + N ..][0..xpara_len];
                const true_tag = ws.parseTag(doc_b) catch std.math.maxInt(u32);
                const xp_doc = keyer.prepareEmbedText(doc_b[ws.tag_len..], doc_strip, &st_buf1);
                if (comptime M == bdet.Model) try model.extractEmbedMode(xp_doc, emode, raw_emb_h) else try model.extractEmbed(xp_doc, raw_emb_h);
                const q_xp: []const f32 = if (sem_keyer) |*sk| blk: {
                    sk.project(raw_emb_h, proj_emb_h);
                    break :blk proj_emb_h;
                } else raw_emb_h;
                var q_mv_xp: ?[]const f32 = null;
                var q_mv_xp_n: usize = 0;
                if (comptime M == bdet.Model) if (mv_k > 0) {
                    const xp_mv = keyer.prepareEmbedText(doc_b[ws.tag_len..], mv_strip, &st_buf2);
                    q_mv_xp_n = try model.extractTopChunkEmbeds(xp_mv, mv_emode, mv_k, mv_raw_h);
                    if (mv_sk) |mk| {
                        for (0..q_mv_xp_n) |ci_k| mk.project(mv_raw_h[ci_k * mv_raw_dim ..][0..mv_raw_dim], mv_proj_h[ci_k * mv_dim ..][0..mv_dim]);
                        q_mv_xp = mv_proj_h;
                    } else {
                        q_mv_xp = mv_raw_h;
                    }
                };
                var tq = Io.Clock.awake.now(io);
                const m_lex = es.queryContent(doc_b);
                var tq1 = Io.Clock.awake.now(io);
                sem_q_ns[0] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_emb = es.queryEmbed(q_xp, null);
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[1] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_fus = es.querySemLex(doc_b, q_xp);
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[2] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_ent = es.queryEntity(doc_b);
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[3] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_es = es.queryEntSem(doc_b, q_xp);
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[4] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_mv = if (q_mv_xp) |qm| es.queryMultiVec(qm, q_mv_xp_n) else null;
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[5] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_mves = es.queryMvEntSemRaw(doc_b, q_xp, q_mv_xp, q_mv_xp_n);
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[6] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_zmves = es.queryMvEntSemZ(doc_b, q_xp, q_mv_xp, q_mv_xp_n);
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[7] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_rerank = es.queryMvEntSemRerank(doc_b, q_xp, q_mv_xp, q_mv_xp_n);
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[8] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                tq = tq1;
                const m_ctrl: ?episodic.SlotMatch = if (mem_ctrl_opt) |*mc|
                    (if ((mc.trained_mask & 1) != 0) es.queryMvEntSemCtrl(doc_b, q_xp, q_mv_xp, q_mv_xp_n, mc) else null)
                else
                    null;
                tq1 = Io.Clock.awake.now(io);
                sem_q_ns[9] += @intCast(@max(0, tq.durationTo(tq1).toNanoseconds()));
                const ms = [10]?episodic.SlotMatch{ m_lex, m_emb, m_fus, m_ent, m_es, m_mv, m_mves, m_zmves, m_rerank, m_ctrl };
                for (ms, 0..) |hm, k_i| {
                    sem_q_n[k_i] += 1;
                    if (is_ctrl_never) {
                        sem_xpara[k_i].ctrl_n += 1;
                        if (hm != null) sem_xpara[k_i].ctrl_fp += 1;
                    } else {
                        sem_xpara[k_i].rec_n += 1;
                        if (hm) |m_h| {
                            sem_xpara[k_i].rec_hits += 1;
                            if (m_h.tag == true_tag) sem_xpara[k_i].rec_correct += 1;
                        }
                    }
                }
                if (trace_writer) |*tw| {
                    const pool = es.collectRerankPool(doc_b, q_xp, q_mv_xp, q_mv_xp_n);
                    if (pool.n > 0) {
                        var g_idx: i8 = -1;
                        if (!is_ctrl_never) {
                            for (0..pool.n) |ci| {
                                if (es.slotTag(pool.slots[ci]) == true_tag) {
                                    g_idx = @intCast(ci);
                                    break;
                                }
                            }
                        }
                        var rec: ctrlmod.RerankAdmitRec = .{
                            .n_cands = @intCast(pool.n),
                            .gold_idx = g_idx,
                            .is_ctrl = if (is_ctrl_never) 1 else 0,
                            .dual_agree_top = pool.dual[0],
                            .cands = pool.feats,
                            .cand_dual = pool.dual,
                        };
                        try tw.writeRerankAdmit(&rec);
                    }
                }
            }
        }
        // Pre-split Task B `after` probes: exact tag lookup for tag-keyed stores, or strictly causal
        // pre-answer tag-free lookup (`--epi-task-b-tagfree`, zero bytes >= first `CLS_BODY_FIRST`),
        // with optional N36 2-hop iterative bridge chaining (`--epi-hops 2`).
        const hop_bytes: usize = @min(es.epi_bytes, (T - N) / epi_hops);
        epi_b_len = epi_hops * hop_bytes;
        const need_h2_bufs = (epi_hops > 1 or trace_writer != null) and tag_free_mode;
        const h2_raw_h: []f32 = if (need_h2_bufs) try gpa.alloc(f32, raw_dim) else &.{};
        defer if (h2_raw_h.len > 0) gpa.free(h2_raw_h);
        const h2_proj_h: []f32 = if (need_h2_bufs) try gpa.alloc(f32, emb_dim) else &.{};
        defer if (h2_proj_h.len > 0) gpa.free(h2_proj_h);
        const h2_mv_raw_h: []f32 = if (need_h2_bufs and mv_k > 0) try gpa.alloc(f32, mv_k * mv_raw_dim) else &.{};
        defer if (h2_mv_raw_h.len > 0) gpa.free(h2_mv_raw_h);
        const h2_mv_proj_h: []f32 = if (need_h2_bufs and mv_k > 0) try gpa.alloc(f32, mv_k * mv_dim) else &.{};
        defer if (h2_mv_proj_h.len > 0) gpa.free(h2_mv_proj_h);

        for (0..after_probe_ids.items.len) |idx| {
            const pi = after_probe_ids.items[idx];
            const doc_b = probe[pi * T + N ..][0..N];
            const cls_b = probe_cls[pi * T + N ..][0..N];
            const true_tag = ws.parseTag(doc_b) catch std.math.maxInt(u32);
            const gold_chain: ?GoldChain = hop_map.get(pi);
            var q_slice_opt: ?[]const u8 = null;
            var q_v_opt: ?[]const f32 = null;
            var q_mv_b: ?[]const f32 = null;
            var q_mv_bn: usize = 0;

            const hm1: ?episodic.SlotMatch = if (!tag_free_mode) blk: {
                const t1_opt: ?u32 = if (gold_chain) |gc| gc.tags[0] else (ws.parseTag(doc_b) catch null);
                break :blk if (t1_opt) |t_id| es.queryTag(t_id) else null;
            } else if (o.epi_task_b_tagfree) blk: {
                var first_bf1: usize = N;
                for (cls_b, 0..) |cb, bi| {
                    if ((cb & 0x0F) == @intFromEnum(ws.Class.body_first)) {
                        first_bf1 = bi;
                        break;
                    }
                }
                const q_end: usize = @min(first_bf1, @min(N, @as(usize, 240)));
                if (q_end <= ws.tag_len + 12) break :blk null;
                const q_slice = doc_b[0..q_end];
                q_slice_opt = q_slice;
                const qb_doc = keyer.prepareEmbedText(q_slice[ws.tag_len..], doc_strip, &st_buf1);
                if (comptime M == bdet.Model) try model.extractEmbedMode(qb_doc, emode, raw_emb_h) else try model.extractEmbed(qb_doc, raw_emb_h);
                const q_v: []const f32 = if (sem_keyer) |*sk| vblk: {
                    sk.project(raw_emb_h, proj_emb_h);
                    break :vblk proj_emb_h;
                } else raw_emb_h;
                q_v_opt = q_v;
                if (comptime M == bdet.Model) if (mv_k > 0) {
                    const qb_mv = keyer.prepareEmbedText(q_slice[ws.tag_len..], mv_strip, &st_buf2);
                    q_mv_bn = try model.extractTopChunkEmbeds(qb_mv, mv_emode, mv_k, mv_raw_h);
                    if (mv_sk) |mk| {
                        for (0..q_mv_bn) |ci_k| mk.project(mv_raw_h[ci_k * mv_raw_dim ..][0..mv_raw_dim], mv_proj_h[ci_k * mv_dim ..][0..mv_dim]);
                        q_mv_b = mv_proj_h;
                    } else {
                        q_mv_b = mv_raw_h;
                    }
                };
                if (epi_hops > 1 and es.key_mode == .mv_sem) {
                    break :blk es.queryHop1(q_slice, q_v, q_mv_b, q_mv_bn);
                }
                break :blk es.queryWithMultiVec(q_slice, null, q_v, q_mv_b, q_mv_bn);
            } else null;

            if (trace_writer) |*tw| {
                if (q_slice_opt) |qs| {
                    const pool = es.collectRerankPool(qs, q_v_opt, q_mv_b, q_mv_bn);
                    if (pool.n > 0) {
                        var g_idx: i8 = -1;
                        for (0..pool.n) |ci| {
                            const tg = es.slotTag(pool.slots[ci]);
                            const is_g = if (gold_chain) |gc| gc.contains(tg) else (tg == true_tag);
                            if (is_g) {
                                g_idx = @intCast(ci);
                                break;
                            }
                        }
                        var rec: ctrlmod.RerankAdmitRec = .{
                            .n_cands = @intCast(pool.n),
                            .gold_idx = g_idx,
                            .is_ctrl = 0,
                            .dual_agree_top = pool.dual[0],
                            .cands = pool.feats,
                            .cand_dual = pool.dual,
                        };
                        try tw.writeRerankAdmit(&rec);
                    }
                }
            }

            if (hm1) |m1| {
                const h1_ok = if (gold_chain) |gc| gc.contains(m1.tag) else (m1.tag == true_tag);
                ap_has_epi[idx] = true;
                ap_p_admit[idx] = m1.conf;
                ap_min_hop_p[idx] = m1.conf;
                ap_n_hops[idx] = 1;
                if (epi_hops == 1) {
                    // When dumping controller traces on 1-hop QA, also record negative (STOP) Hop-2 examples
                    if (trace_writer) |*tw| {
                        if (tag_free_mode) if (q_slice_opt) |qs| {
                            var bbuf: [320]u8 = undefined;
                            const f_b = if (m1.data.len > ws.tag_len) m1.data[ws.tag_len..] else m1.data[0..0];
                            const q_b = if (qs.len > ws.tag_len) qs[ws.tag_len..] else qs[0..0];
                            const n1 = @min(f_b.len, 160);
                            const n2 = @min(q_b.len, 128);
                            @memcpy(bbuf[0..n1], f_b[0..n1]);
                            bbuf[n1] = '\n';
                            @memcpy(bbuf[n1 + 1 ..][0..n2], q_b[0..n2]);
                            const bridge_txt = bbuf[0 .. n1 + 1 + n2];
                            const br_doc = keyer.prepareEmbedText(bridge_txt, doc_strip, &st_buf1);
                            if (comptime M == bdet.Model) try model.extractEmbedMode(br_doc, emode, h2_raw_h) else try model.extractEmbed(br_doc, h2_raw_h);
                            const h_v_1: []const f32 = if (sem_keyer) |*sk| v1b: {
                                sk.project(h2_raw_h, h2_proj_h);
                                break :v1b h2_proj_h;
                            } else h2_raw_h;
                            var h_mv_1: ?[]const f32 = null;
                            var h_mvn_1: usize = 0;
                            if (comptime M == bdet.Model) if (mv_k > 0) {
                                const br_mv = keyer.prepareEmbedText(bridge_txt, mv_strip, &st_buf2);
                                h_mvn_1 = try model.extractTopChunkEmbeds(br_mv, mv_emode, mv_k, h2_mv_raw_h);
                                if (mv_sk) |mk| {
                                    for (0..h_mvn_1) |ci_k| mk.project(h2_mv_raw_h[ci_k * mv_raw_dim ..][0..mv_raw_dim], h2_mv_proj_h[ci_k * mv_dim ..][0..mv_dim]);
                                    h_mv_1 = h2_mv_proj_h;
                                } else {
                                    h_mv_1 = h2_mv_raw_h;
                                }
                            };
                            const hpool = es.collectHopPool(m1.data, qs, q_v_opt, q_mv_b, q_mv_bn, h_v_1, h_mv_1, h_mvn_1, &.{m1.tag});
                            if (hpool.n > 0) {
                                var hrec: ctrlmod.HopRec = .{
                                    .n_cands = @intCast(hpool.n),
                                    .gold_idx = -1, // 1-hop QA: should STOP cleanly!
                                    .hop_idx = 1,
                                    .cands = hpool.feats,
                                };
                                try tw.writeHop(&hrec);
                            }
                        };
                    }
                    if (m1.data.len >= hop_bytes) {
                        try ap_hit_idx.append(arena, idx);
                        try ap_hit_ep.append(arena, m1.data[0..hop_bytes]);
                        if (h1_ok) task_b_correct += 1;
                        task_b_hops_sum += 1;
                        continue;
                    }
                } else {
                    // N36/N37/N43 iterative k-hop chaining (2..4 hops, optional adaptive or MemController stopping)
                    var visited_tags: [4]u32 = @splat(0);
                    var chain_data: [4][]const u8 = undefined;
                    visited_tags[0] = m1.tag;
                    chain_data[0] = m1.data;
                    var n_found: usize = 1;

                    var hop_i: usize = 1;
                    while (hop_i < epi_hops) : (hop_i += 1) {
                        const hm_next: ?episodic.SlotMatch = if (!tag_free_mode) hblk: {
                            if (gold_chain) |gc| {
                                if (hop_i < gc.len) break :hblk es.queryTag(gc.tags[hop_i]);
                            }
                            break :hblk null;
                        } else if (q_slice_opt) |qs| hblk: {
                            var h_v_opt: ?[]const f32 = null;
                            var h_mv_opt: ?[]const f32 = null;
                            var h_mvn: usize = 0;
                            // Extract bridge embeddings on Hop 2+ (always when MemController or ctrl_dump is active)
                            if (hop_i == 1 or !o.epi_hops_adaptive or mem_ctrl_opt != null or trace_writer != null) {
                                var bbuf: [320]u8 = undefined;
                                const frontier = chain_data[n_found - 1];
                                const f_b = if (frontier.len > ws.tag_len) frontier[ws.tag_len..] else frontier[0..0];
                                const q_b = if (qs.len > ws.tag_len) qs[ws.tag_len..] else qs[0..0];
                                const n1 = @min(f_b.len, 160);
                                const n2 = @min(q_b.len, 128);
                                @memcpy(bbuf[0..n1], f_b[0..n1]);
                                bbuf[n1] = '\n';
                                @memcpy(bbuf[n1 + 1 ..][0..n2], q_b[0..n2]);
                                const bridge_txt = bbuf[0 .. n1 + 1 + n2];
                                const br_doc = keyer.prepareEmbedText(bridge_txt, doc_strip, &st_buf1);
                                if (comptime M == bdet.Model) try model.extractEmbedMode(br_doc, emode, h2_raw_h) else try model.extractEmbed(br_doc, h2_raw_h);
                                h_v_opt = if (sem_keyer) |*sk| vblk2: {
                                    sk.project(h2_raw_h, h2_proj_h);
                                    break :vblk2 h2_proj_h;
                                } else h2_raw_h;
                                if (comptime M == bdet.Model) if (mv_k > 0) {
                                    const br_mv = keyer.prepareEmbedText(bridge_txt, mv_strip, &st_buf2);
                                    h_mvn = try model.extractTopChunkEmbeds(br_mv, mv_emode, mv_k, h2_mv_raw_h);
                                    if (mv_sk) |mk| {
                                        for (0..h_mvn) |ci_k| mk.project(h2_mv_raw_h[ci_k * mv_raw_dim ..][0..mv_raw_dim], h2_mv_proj_h[ci_k * mv_dim ..][0..mv_dim]);
                                        h_mv_opt = h2_mv_proj_h;
                                    } else {
                                        h_mv_opt = h2_mv_raw_h;
                                    }
                                };
                            }
                            if (trace_writer) |*tw| {
                                const hpool = es.collectHopPool(chain_data[n_found - 1], qs, q_v_opt, q_mv_b, q_mv_bn, h_v_opt, h_mv_opt, h_mvn, visited_tags[0..n_found]);
                                if (hpool.n > 0) {
                                    var g_hi: i8 = -1;
                                    if (gold_chain) |gc| {
                                        for (0..hpool.n) |ci| {
                                            const tg = es.slotTag(hpool.slots[ci]);
                                            if (gc.contains(tg)) {
                                                var seen_v = false;
                                                for (visited_tags[0..n_found]) |vt| if (vt == tg) {
                                                    seen_v = true;
                                                    break;
                                                };
                                                if (!seen_v) {
                                                    g_hi = @intCast(ci);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    var hrec: ctrlmod.HopRec = .{
                                        .n_cands = @intCast(hpool.n),
                                        .gold_idx = g_hi,
                                        .hop_idx = @intCast(hop_i),
                                        .cands = hpool.feats,
                                    };
                                    try tw.writeHop(&hrec);
                                }
                            }
                            break :hblk es.queryHopNext(chain_data[n_found - 1], qs, q_v_opt, q_mv_b, q_mv_bn, h_v_opt, h_mv_opt, h_mvn, visited_tags[0..n_found], o.epi_hops_adaptive);
                        } else null;

                        if (hm_next) |mn| {
                            visited_tags[n_found] = mn.tag;
                            chain_data[n_found] = mn.data;
                            n_found += 1;
                            ap_n_hops[idx] = @intCast(n_found);
                            ap_min_hop_p[idx] = @min(ap_min_hop_p[idx], mn.conf);
                            const hn_ok = if (gold_chain) |gc| gc.contains(mn.tag) else false;
                            if (hop_i == 1) {
                                task_b_hop2_hits += 1;
                                if (hn_ok) task_b_hop2_correct += 1;
                            } else if (hop_i == 2) {
                                task_b_hop3_hits += 1;
                                if (hn_ok) task_b_hop3_correct += 1;
                            }
                        } else {
                            break;
                        }
                    }

                    if (gold_chain) |gc| {
                        var all_ok = true;
                        for (gc.tags[0..gc.len]) |gt| {
                            var found_gt = false;
                            for (visited_tags[0..n_found]) |vt| {
                                if (vt == gt) {
                                    found_gt = true;
                                    break;
                                }
                            }
                            if (!found_gt) {
                                all_ok = false;
                                break;
                            }
                        }
                        if (all_ok) task_b_joint_all_correct += 1;
                        if (gc.len >= 2) {
                            var has0 = false;
                            var has1 = false;
                            for (visited_tags[0..n_found]) |vt| {
                                if (vt == gc.tags[0]) has0 = true;
                                if (vt == gc.tags[1]) has1 = true;
                            }
                            if (has0 and has1) task_b_joint2_correct += 1;
                        }
                    }

                    // Right-align retrieved chain `[E1, ..., E_n_found]` adjacent to `doc_b`
                    const ep_cat = try arena.alloc(u8, epi_b_len);
                    @memset(ep_cat, ' ');
                    const start_slot = epi_hops - n_found;
                    for (0..n_found) |ci| {
                        const c_len = @min(chain_data[ci].len, hop_bytes);
                        @memcpy(ep_cat[(start_slot + ci) * hop_bytes ..][0..c_len], chain_data[ci][0..c_len]);
                    }
                    try ap_hit_idx.append(arena, idx);
                    try ap_hit_ep.append(arena, ep_cat);
                    if (h1_ok) task_b_correct += 1;
                    task_b_hops_sum += n_found;
                    continue;
                }
            }
            try ap_miss_idx.append(arena, idx);
        }
    }

    // Check if θ_end differs from θ_0 (or AddonMoE claimed slots)
    var params_changed = false;
    for (p0, p_end) |a, b| {
        if (a != b) {
            params_changed = true;
            break;
        }
    }
    if (addon_moe) |*am| if (am.n_claimed > 0) {
        params_changed = true;
    };

    // N22 delta-interpolated weights for episodic prefix hits: θ_epi = θ_0 + α(θ_end − θ_0)
    var p_epi: ?[]f32 = null;
    defer if (p_epi) |pe| gpa.free(pe);
    if (o.epi_delta_alpha < 1.0 and params_changed) {
        const pe = try gpa.alloc(f32, p0.len);
        for (pe, p0, p_end) |*dst, a, b| dst.* = a + o.epi_delta_alpha * (b - a);
        p_epi = pe;
    }

    const max_b_model: usize = if (comptime M == bdet.Model) model.max_b else model.fm.max_streams;
    var L_kv_max: usize = if (epi_store != null) @min(T, epi_prefix_len_a + L_tot) else L_tot;
    if (o.self_recall_hops > 0) {
        const sr_p_max: usize = if (o.self_recall_mode == .rationale) 192 else 112;
        L_kv_max = @max(L_kv_max, @min(T, sr_p_max + o.self_recall_bytes));
    }
    const b_gen: usize = @max(@as(usize, 1), @min(@as(usize, 64), @min(max_b_model, model.max_n / @max(L_tot, L_kv_max))));
    const b_gen_epi: usize = @max(@as(usize, 1), @min(b_gen, model.max_n / L_kv_max));
    var kv = try model.initKvCache(b_gen, L_kv_max);
    defer kv.deinit();

    const step_logits_h = try gpa.alloc(f32, b_gen * 256);
    defer gpa.free(step_logits_h);
    const prefill_toks_h = try gpa.alloc(i32, b_gen * L_kv_max);
    defer gpa.free(prefill_toks_h);
    const b_probe: usize = @max(@as(usize, 1), @min(@as(usize, 64), @min(max_b_model, model.max_n / N)));
    const inputs_h = try gpa.alloc(i32, @max(B_alloc * T, b_probe * T));
    defer gpa.free(inputs_h);
    const targets_h = try gpa.alloc(i32, @max(B_alloc * T, b_probe * T));
    defer gpa.free(targets_h);
    const losses_h = try gpa.alloc(f32, @max(B_alloc * T, b_probe * T));
    defer gpa.free(losses_h);
    const probe_logits_h = try gpa.alloc(f32, b_probe * N * 256);
    defer gpa.free(probe_logits_h);

    // Choose 12 showcase worlds (3 per quartile Q1..Q4) for side-by-side readable transcripts
    var sample_worlds: [12]usize = undefined;
    var n_show: usize = 0;
    for (0..4) |q| {
        const q0 = (q * W_rec) / 4;
        const q1 = ((q + 1) * W_rec) / 4;
        var picked: usize = 0;
        var wi = q0;
        while (wi < q1 and picked < 3 and n_show < 12) : (wi += 1) {
            sample_worlds[n_show] = wi;
            n_show += 1;
            picked += 1;
        }
    }
    var show_gens = try arena.alloc([7][]u8, n_show);
    for (0..n_show) |si| {
        for (0..7) |ri| show_gens[si][ri] = &.{};
    }

    try log.print("recall '{s}' (meta '{s}', data '{s}/{s}'): {d} recurring worlds ({d:.1} distinctive target words/world), {d} controls, cue={d} B, gen={d} B, temp={d:.2}, samples={d}", .{
        o.online_run, meta_run, data_dir, sch, W_rec, @as(f64, @floatFromInt(total_tgt_words)) / @as(f64, @floatFromInt(W_rec)), W_ctrl, o.cue_bytes, o.gen_bytes, o.temp, o.samples,
    });
    if (epi_store) |*es| {
        try log.print(", episodic(cap={d}x{d}B {s}/{s} da={d:.2}, {d} B; rec_hit={d}/{d} correct={d}, ctrl_fp={d}/{d}", .{
            es.cap, es.epi_bytes, @tagName(es.policy), @tagName(es.key_mode), o.epi_delta_alpha, es.storedBytes(), epi_rec_hits, W_rec, epi_rec_correct, epi_ctrl_hits, W_ctrl,
        });
        if (o.epi_task_b_tagfree) {
            try log.print(", task_b_hit={d}/{d} correct={d}", .{ ap_hit_idx.items.len, after_probe_ids.items.len, task_b_correct });
        }
        try log.writeAll(")");
    }
    if (addon_moe) |*am| {
        try log.print(", addon(M={d} r={d} claimed={d})", .{ am.c.experts, am.c.rank, am.n_claimed });
    }
    try log.writeAll("\n");
    try log.flush();

    const RegimeCfg = struct { name: []const u8, use_end_params: bool, use_mem: bool, use_epi: bool, run: bool };
    const has_epi = epi_store != null;
    const run_reg = !o.task_d_only;
    const regime_cfgs = [7]RegimeCfg{
        .{ .name = "base", .use_end_params = false, .use_mem = false, .use_epi = false, .run = run_reg },
        .{ .name = "slow", .use_end_params = true, .use_mem = false, .use_epi = false, .run = run_reg and params_changed },
        .{ .name = "fm", .use_end_params = false, .use_mem = true, .use_epi = false, .run = run_reg and m_end_dev != null },
        .{ .name = "full", .use_end_params = true, .use_mem = true, .use_epi = false, .run = run_reg and params_changed and m_end_dev != null },
        .{ .name = "epi", .use_end_params = false, .use_mem = false, .use_epi = true, .run = run_reg and has_epi },
        .{ .name = "slow_epi", .use_end_params = true, .use_mem = false, .use_epi = true, .run = run_reg and has_epi and params_changed },
        .{ .name = "hybrid", .use_end_params = true, .use_mem = m_end_dev != null, .use_epi = true, .run = run_reg and has_epi and (params_changed or m_end_dev != null) },
    };
    var stats: [7]RegimeStats = .{
        .{ .name = "base" },
        .{ .name = "slow" },
        .{ .name = "fm" },
        .{ .name = "full" },
        .{ .name = "epi" },
        .{ .name = "slow_epi" },
        .{ .name = "hybrid" },
    };

    const gen_buf = try gpa.alloc(u8, b_gen * o.gen_bytes);
    defer gpa.free(gen_buf);
    var step_toks: [64]i32 = undefined;

    // Pre-split world indices into episodic hits (fixed prefix len `epi_prefix_len_a`) and misses (prefix len 0)
    var epi_hit_worlds: std.ArrayList(usize) = .empty;
    var epi_miss_worlds: std.ArrayList(usize) = .empty;
    for (0..W_tot) |wi| {
        if (world_epi[wi] != null and world_epi[wi].?.len == epi_prefix_len_a) {
            try epi_hit_worlds.append(arena, wi);
        } else {
            try epi_miss_worlds.append(arena, wi);
        }
    }

    // Task B `after` probes were already pre-split above into `ap_hit_idx` / `ap_hit_ep` / `ap_miss_idx`.

    // ---- N43 Unified 3-Timescale BlendCache (allocated only when `--mem-ctrl` or `--ctrl-dump` is set) ----
    const need_blend_cache = (mem_ctrl_opt != null or trace_writer != null) and !o.task_d_only and n_ap_all > 0;
    const ap_first_bf1 = try arena.alloc(usize, if (need_blend_cache) n_ap_all else 0);
    const ap_bf1_off = try arena.alloc(usize, if (need_blend_cache) n_ap_all else 0);
    const ap_bf1_cnt = try arena.alloc(usize, if (need_blend_cache) n_ap_all else 0);
    var total_bf1_bytes: usize = 0;
    if (need_blend_cache) {
        for (0..n_ap_all) |ai| {
            const pi = after_probe_ids.items[ai];
            const cls_b = probe_cls[pi * T + N ..][0..N];
            var f_pos: usize = N;
            var cnt: usize = 0;
            for (1..N) |t| {
                if ((cls_b[t] & 15) == @intFromEnum(ws.Class.body_first)) {
                    if (f_pos == N) f_pos = t;
                    cnt += 1;
                }
            }
            ap_first_bf1[ai] = f_pos;
            ap_bf1_off[ai] = total_bf1_bytes;
            ap_bf1_cnt[ai] = cnt;
            total_bf1_bytes += cnt;
        }
    }
    const bc_n_ap: usize = if (need_blend_cache) n_ap_all else 0;
    const bc_cue_bpb_base = try arena.alloc(f32, bc_n_ap);
    const bc_cue_bpb_slow = try arena.alloc(f32, bc_n_ap);
    const bc_cue_bpb_fast = try arena.alloc(f32, bc_n_ap);
    const bc_cue_bpb_epi = try arena.alloc(f32, bc_n_ap);
    const bc_h_a0 = try arena.alloc([ctrlmod.n_blend_paths]f32, bc_n_ap);
    const bc_p_a0_slow = try arena.alloc(f32, bc_n_ap * 256);
    const bc_p_a0_epi = try arena.alloc(f32, bc_n_ap * 256);
    const bc_avail = try arena.alloc(u8, bc_n_ap);
    const bc_sr_lift = try arena.alloc(f32, bc_n_ap);
    const bc_sr_bpb = try arena.alloc(f32, bc_n_ap);
    if (need_blend_cache) {
        @memset(bc_cue_bpb_base, 0.0);
        @memset(bc_cue_bpb_slow, 0.0);
        @memset(bc_cue_bpb_fast, 0.0);
        @memset(bc_cue_bpb_epi, 0.0);
        @memset(bc_h_a0, @splat(0.0));
        @memset(bc_p_a0_slow, 0.0);
        @memset(bc_p_a0_epi, 0.0);
        @memset(bc_avail, 0);
        @memset(bc_sr_lift, 0.0);
        @memset(bc_sr_bpb, 0.0);
    }
    const bc_target_p: [][ctrlmod.n_blend_paths]f32 = if (need_blend_cache and trace_writer != null and total_bf1_bytes > 0)
        try gpa.alloc([ctrlmod.n_blend_paths]f32, total_bf1_bytes)
    else
        &.{};
    defer if (bc_target_p.len > 0) gpa.free(bc_target_p);
    if (bc_target_p.len > 0) @memset(bc_target_p, @splat(0.0));

    var bc_probs_full: [ctrlmod.n_blend_paths][]f32 = @splat(&.{});
    defer for (bc_probs_full) |sl| if (sl.len > 0) gpa.free(sl);
    if (need_blend_cache and mem_ctrl_opt != null and total_bf1_bytes > 0) {
        for (0..ctrlmod.n_blend_paths) |pm| {
            bc_probs_full[pm] = try gpa.alloc(f32, total_bf1_bytes * 256);
            @memset(bc_probs_full[pm], 0.0);
        }
    }

    for (regime_cfgs, 0..) |rc, ri| {
        if (!rc.run) continue;
        stats[ri].active = true;
        try model.setParams(if (rc.use_end_params) p_end else p0);
        if (comptime M == bdet.Model) {
            model.setAddonActive(rc.use_end_params);
            model.setChunkUtf8Active(rc.use_end_params);
        }
        const use_mem = rc.use_mem and m_end_dev != null;
        if (use_mem) {
            const mb = m_end_dev.?;
            const n_rep = @max(b_gen, b_probe);
            const se = mb.len;
            for (0..@min(n_rep, model.fm.max_streams)) |s| {
                try dev.copy(f32, model.fm.m_init.slice(s * se, se), mb);
            }
        } else if (c.mem.enabled()) {
            try model.resetMem();
        }

        // ---- Task A: O(L) KV-cached autoregressive generative recall ----
        var rng = Rng.derive(o.seed, 0x5245_4341_4C4C, 0);
        for (0..o.samples) |samp| {
            // Pass A1: worlds without episodic prefix (all worlds when !rc.use_epi, else epi_miss_worlds)
            const n_plain = if (rc.use_epi) epi_miss_worlds.items.len else W_tot;
            var idx0: usize = 0;
            while (idx0 < n_plain) {
                const bc = @min(b_gen, n_plain - idx0);
                var pos_start_a1: usize = 0;
                if (comptime M == bdet.Model) {
                    if (o.cue_bytes > 1 and o.cue_bytes <= model.max_t) {
                        for (0..bc) |b| {
                            const wi = if (rc.use_epi) epi_miss_worlds.items[idx0 + b] else (idx0 + b);
                            const wr = &world_refs[wi];
                            prefill_toks_h[b * o.cue_bytes] = @intCast(cfgmod.bos);
                            for (1..o.cue_bytes) |p| prefill_toks_h[b * o.cue_bytes + p] = wr.cue[p - 1];
                        }
                        try model.forwardPrefillKv(&kv, bc, o.cue_bytes, prefill_toks_h[0 .. bc * o.cue_bytes], use_mem);
                        pos_start_a1 = o.cue_bytes;
                    }
                }
                for (pos_start_a1..L_tot) |pos| {
                    for (0..bc) |b| {
                        const wi = if (rc.use_epi) epi_miss_worlds.items[idx0 + b] else (idx0 + b);
                        const wr = &world_refs[wi];
                        step_toks[b] = if (pos == 0)
                            @intCast(cfgmod.bos)
                        else if (pos <= o.cue_bytes)
                            wr.cue[pos - 1]
                        else
                            gen_buf[b * o.gen_bytes + (pos - o.cue_bytes - 1)];
                    }
                    try model.forwardDecodeStep(&kv, bc, pos, step_toks[0..bc], use_mem);
                    if (pos >= o.cue_bytes) {
                        try dev.download(f32, step_logits_h[0 .. bc * 256], model.logits.slice(0, bc * 256));
                        for (0..bc) |b| {
                            gen_buf[b * o.gen_bytes + (pos - o.cue_bytes)] = sampleLogits(step_logits_h[b * 256 ..][0..256], o.temp, &rng);
                        }
                    }
                }
                for (0..bc) |b| {
                    const wi = if (rc.use_epi) epi_miss_worlds.items[idx0 + b] else (idx0 + b);
                    const wr = &world_refs[wi];
                    const gen_s = gen_buf[b * o.gen_bytes ..][0..o.gen_bytes];
                    const wrong_i: usize = if (wr.is_control) (wi - W_rec) % W_rec else (wi + @max(@as(usize, 1), W_rec / 2)) % W_rec;
                    const wrong_wr = &world_refs[wrong_i];

                    const hits = try countWordHits(gen_s, &wr.target_words, null, null);
                    const w_hits = try countWordHits(gen_s, &wrong_wr.target_words, null, null);
                    const lcs = longestCommonSubstr(gen_s, wr.unseen_ref, &wr.ref_4grams);
                    const w_lcs = longestCommonSubstr(gen_s, wrong_wr.unseen_ref, &wrong_wr.ref_4grams);
                    const g4 = gram4Precision(gen_s, &wr.ref_4grams);
                    const w_g4 = gram4Precision(gen_s, &wrong_wr.ref_4grams);

                    if (wr.is_control) {
                        stats[ri].gen_ctrl.add(wr.target_words.count(), hits, wrong_wr.target_words.count(), w_hits, lcs, w_lcs, g4, w_g4);
                    } else {
                        stats[ri].gen_all.add(wr.target_words.count(), hits, wrong_wr.target_words.count(), w_hits, lcs, w_lcs, g4, w_g4);
                        stats[ri].gen_q[wr.quartile].add(wr.target_words.count(), hits, wrong_wr.target_words.count(), w_hits, lcs, w_lcs, g4, w_g4);
                        if (n_revised_worlds > 0) {
                            if (wr.is_revised) {
                                const shits = try countWordHits(gen_s, &wr.stale_words, null, null);
                                stats[ri].rev.rev_n += 1;
                                stats[ri].rev.rev_new_hits += @floatFromInt(hits);
                                stats[ri].rev.rev_stale_hits += @floatFromInt(shits);
                                if (hits > shits) stats[ri].rev.rev_win_new += 1 else if (shits > hits) stats[ri].rev.rev_win_stale += 1;
                            } else {
                                stats[ri].rev.stable_n += 1;
                                stats[ri].rev.stable_hits += @floatFromInt(hits);
                            }
                        }
                        if (samp == 0) {
                            for (0..n_show) |si| {
                                if (sample_worlds[si] == wi) {
                                    show_gens[si][ri] = try arena.dupe(u8, gen_s);
                                }
                            }
                        }
                    }
                }
                idx0 += bc;
            }

            // Pass A2: worlds WITH retrieved episodic prefix [ep (epi_prefix_len_a), cue (cue_bytes), gen (gen_bytes)]
            if (rc.use_epi and epi_hit_worlds.items.len > 0) {
                if (rc.use_end_params) {
                    if (comptime M == bdet.Model) {
                        model.setMoeScale(o.epi_moe_scale);
                        if (o.epi_delta_alpha == 0.0) model.setAddonActive(false);
                    }
                    if (p_epi) |pe| try model.setParams(pe);
                }
                defer if (rc.use_end_params) {
                    if (comptime M == bdet.Model) {
                        model.setMoeScale(1.0);
                        model.setAddonActive(true);
                    }
                    if (p_epi != null) model.setParams(p_end) catch {};
                };
                const ep_len = epi_prefix_len_a;
                const L_ep_tot = ep_len + L_tot;
                var h0: usize = 0;
                while (h0 < epi_hit_worlds.items.len) {
                    const bc = @min(b_gen_epi, epi_hit_worlds.items.len - h0);
                    const L_pfx_a2 = ep_len + o.cue_bytes;
                    var pos_start_a2: usize = 0;
                    if (comptime M == bdet.Model) {
                        if (L_pfx_a2 > 1 and L_pfx_a2 <= model.max_t) {
                            for (0..bc) |b| {
                                const wi = epi_hit_worlds.items[h0 + b];
                                const wr = &world_refs[wi];
                                const ep = world_epi[wi].?;
                                prefill_toks_h[b * L_pfx_a2] = @intCast(cfgmod.bos);
                                for (1..L_pfx_a2) |p| {
                                    prefill_toks_h[b * L_pfx_a2 + p] = if (p <= ep_len) ep[p - 1] else wr.cue[p - ep_len - 1];
                                }
                            }
                            try model.forwardPrefillKv(&kv, bc, L_pfx_a2, prefill_toks_h[0 .. bc * L_pfx_a2], use_mem);
                            pos_start_a2 = L_pfx_a2;
                        }
                    }
                    for (pos_start_a2..L_ep_tot) |pos| {
                        for (0..bc) |b| {
                            const wi = epi_hit_worlds.items[h0 + b];
                            const wr = &world_refs[wi];
                            const ep = world_epi[wi].?;
                            step_toks[b] = if (pos == 0)
                                @intCast(cfgmod.bos)
                            else if (pos <= ep_len)
                                ep[pos - 1]
                            else if (pos <= ep_len + o.cue_bytes)
                                wr.cue[pos - ep_len - 1]
                            else
                                gen_buf[b * o.gen_bytes + (pos - ep_len - o.cue_bytes - 1)];
                        }
                        try model.forwardDecodeStep(&kv, bc, pos, step_toks[0..bc], use_mem);
                        if (pos >= ep_len + o.cue_bytes) {
                            try dev.download(f32, step_logits_h[0 .. bc * 256], model.logits.slice(0, bc * 256));
                            for (0..bc) |b| {
                                gen_buf[b * o.gen_bytes + (pos - ep_len - o.cue_bytes)] = sampleLogits(step_logits_h[b * 256 ..][0..256], o.temp, &rng);
                            }
                        }
                    }
                    for (0..bc) |b| {
                        const wi = epi_hit_worlds.items[h0 + b];
                        const wr = &world_refs[wi];
                        const gen_s = gen_buf[b * o.gen_bytes ..][0..o.gen_bytes];
                        const wrong_i: usize = if (wr.is_control) (wi - W_rec) % W_rec else (wi + @max(@as(usize, 1), W_rec / 2)) % W_rec;
                        const wrong_wr = &world_refs[wrong_i];

                        const hits = try countWordHits(gen_s, &wr.target_words, null, null);
                        const w_hits = try countWordHits(gen_s, &wrong_wr.target_words, null, null);
                        const lcs = longestCommonSubstr(gen_s, wr.unseen_ref, &wr.ref_4grams);
                        const w_lcs = longestCommonSubstr(gen_s, wrong_wr.unseen_ref, &wrong_wr.ref_4grams);
                        const g4 = gram4Precision(gen_s, &wr.ref_4grams);
                        const w_g4 = gram4Precision(gen_s, &wrong_wr.ref_4grams);

                        if (wr.is_control) {
                            stats[ri].gen_ctrl.add(wr.target_words.count(), hits, wrong_wr.target_words.count(), w_hits, lcs, w_lcs, g4, w_g4);
                        } else {
                            stats[ri].gen_all.add(wr.target_words.count(), hits, wrong_wr.target_words.count(), w_hits, lcs, w_lcs, g4, w_g4);
                            stats[ri].gen_q[wr.quartile].add(wr.target_words.count(), hits, wrong_wr.target_words.count(), w_hits, lcs, w_lcs, g4, w_g4);
                            if (n_revised_worlds > 0) {
                                if (wr.is_revised) {
                                    const shits = try countWordHits(gen_s, &wr.stale_words, null, null);
                                    stats[ri].rev.rev_n += 1;
                                    stats[ri].rev.rev_new_hits += @floatFromInt(hits);
                                    stats[ri].rev.rev_stale_hits += @floatFromInt(shits);
                                    if (hits > shits) stats[ri].rev.rev_win_new += 1 else if (shits > hits) stats[ri].rev.rev_win_stale += 1;
                                } else {
                                    stats[ri].rev.stable_n += 1;
                                    stats[ri].rev.stable_hits += @floatFromInt(hits);
                                }
                            }
                            if (samp == 0) {
                                for (0..n_show) |si| {
                                    if (sample_worlds[si] == wi) {
                                        show_gens[si][ri] = try arena.dupe(u8, gen_s);
                                    }
                                }
                            }
                        }
                    }
                    h0 += bc;
                }
            }
        }

        // ---- Task B: Zero-context (or strictly causal episodic-prefix) `body_first` completion on unseen `after` probes ----
        const inv_ln2: f64 = 1.0 / @log(@as(f64, 2.0));
        // Pass B1: probes without episodic prefix (all probes when !rc.use_epi, else ap_miss_idx)
        const n_ap_plain = if (rc.use_epi) ap_miss_idx.items.len else after_probe_ids.items.len;
        var p0_idx: usize = 0;
        while (p0_idx < n_ap_plain) {
            const bn = @min(b_probe, n_ap_plain - p0_idx);
            if (use_mem) {
                const mb = m_end_dev.?;
                const se = mb.len;
                for (0..bn) |b| try dev.copy(f32, model.fm.m_init.slice(b * se, se), mb);
            } else if (c.mem.enabled()) {
                try model.resetMem();
            }
            model.setShape(bn, N);
            if (c.mem.enabled()) model.setMemMode(bn, N, false);
            for (0..bn) |b| {
                const a_i = if (rc.use_epi) ap_miss_idx.items[p0_idx + b] else (p0_idx + b);
                const pi = after_probe_ids.items[a_i];
                const doc_b = probe[pi * T + N ..][0..N];
                const in_b = inputs_h[b * N ..][0..N];
                const tg_b = targets_h[b * N ..][0..N];
                in_b[0] = @intCast(cfgmod.bos);
                for (0..N) |t| {
                    tg_b[t] = doc_b[t];
                    if (t + 1 < N) in_b[t + 1] = doc_b[t];
                }
            }
            try model.setBatch(inputs_h[0 .. bn * N], targets_h[0 .. bn * N]);
            try model.forward(false);
            try model.getLosses(losses_h[0 .. bn * N]);
            try dev.download(f32, probe_logits_h[0 .. bn * N * 256], model.logits.slice(0, bn * N * 256));

            for (0..bn) |b| {
                const a_i = if (rc.use_epi) ap_miss_idx.items[p0_idx + b] else (p0_idx + b);
                const pi = after_probe_ids.items[a_i];
                const q = after_probe_q.items[a_i];
                const cls_b = probe_cls[pi * T + N ..][0..N];
                const doc_b = probe[pi * T + N ..][0..N];
                const loss_b = losses_h[b * N ..][0..N];

                // N43 record strictly causal query-prefix BPB, answer-start entropy, and pathway probs
                if (need_blend_cache and !rc.use_epi) {
                    const f_pos = ap_first_bf1[a_i];
                    if (f_pos > ws.tag_len + 2 and (ri == 0 or ri == 1 or ri == 3)) {
                        var cs: f64 = 0.0;
                        var cn: usize = 0;
                        for (ws.tag_len..f_pos) |ct| {
                            cs += @as(f64, loss_b[ct]) * inv_ln2;
                            cn += 1;
                        }
                        const cbpb: f32 = if (cn > 0) @floatCast(cs / @as(f64, @floatFromInt(cn))) else 0.0;
                        if (ri == 0) bc_cue_bpb_base[a_i] = cbpb else if (ri == 1) bc_cue_bpb_slow[a_i] = cbpb else if (ri == 3) bc_cue_bpb_fast[a_i] = cbpb;
                    }
                    if ((ri == 1 or ri == 3) and f_pos < N) {
                        const pm: usize = if (ri == 1) @intFromEnum(ctrlmod.Path.slow) else @intFromEnum(ctrlmod.Path.fast);
                        const l0 = probe_logits_h[(b * N + f_pos) * 256 ..][0..256];
                        bc_h_a0[a_i][pm] = ctrlmod.logitEntropyBits(l0);
                        if (ri == 1) ctrlmod.softmax256(l0, bc_p_a0_slow[a_i * 256 ..][0..256]);
                        bc_avail[a_i] |= (@as(u8, 1) << @intCast(pm));
                        var off_i = ap_bf1_off[a_i];
                        var p_tmp: [256]f32 = undefined;
                        for (1..N) |bt| {
                            if ((cls_b[bt] & 15) != @intFromEnum(ws.Class.body_first)) continue;
                            ctrlmod.softmax256(probe_logits_h[(b * N + bt) * 256 ..][0..256], &p_tmp);
                            if (bc_target_p.len > 0) bc_target_p[off_i][pm] = p_tmp[doc_b[bt]];
                            if (bc_probs_full[pm].len > 0) @memcpy(bc_probs_full[pm][off_i * 256 ..][0..256], &p_tmp);
                            off_i += 1;
                        }
                    }
                }

                var t: usize = 1;
                while (t < N) {
                    if ((cls_b[t] & 15) != @intFromEnum(ws.Class.body_first)) {
                        t += 1;
                        continue;
                    }
                    const w_start = t;
                    while (t < N and (cls_b[t] & 15) == @intFromEnum(ws.Class.body_first)) : (t += 1) {}
                    const w_end = t;
                    var suffix_all_exact = true;
                    for (w_start..w_end) |pos| {
                        const tgt: usize = doc_b[pos];
                        const lrow = probe_logits_h[(b * N + pos) * 256 ..][0..256];
                        const tgt_v = lrow[tgt];
                        var better: usize = 0;
                        for (lrow) |v| {
                            if (v > tgt_v) better += 1;
                        }
                        const is_top1 = (better == 0);
                        const is_top5 = (better < 5);
                        const bits = @as(f64, loss_b[pos]) * inv_ln2;
                        stats[ri].bf1_all.bytes += 1;
                        stats[ri].bf1_all.bits += bits;
                        if (is_top1) stats[ri].bf1_all.top1 += 1;
                        if (is_top5) stats[ri].bf1_all.top5 += 1;
                        stats[ri].bf1_q[q].bytes += 1;
                        stats[ri].bf1_q[q].bits += bits;
                        if (is_top1) stats[ri].bf1_q[q].top1 += 1;
                        if (is_top5) stats[ri].bf1_q[q].top5 += 1;
                        if (pos > w_start and !is_top1) suffix_all_exact = false;
                    }
                    if (w_end - w_start >= 4) {
                        stats[ri].bf1_all.words_total += 1;
                        stats[ri].bf1_q[q].words_total += 1;
                        if (suffix_all_exact) {
                            stats[ri].bf1_all.words_exact += 1;
                            stats[ri].bf1_q[q].words_exact += 1;
                        }
                    }
                }
            }
            p0_idx += bn;
        }

        // Pass B2: probes WITH strictly causal episodic prefix [ep (epi_b_len), unseen_probe (N)]
        if (rc.use_epi and ap_hit_idx.items.len > 0) {
            if (rc.use_end_params) {
                if (comptime M == bdet.Model) {
                    model.setMoeScale(o.epi_moe_scale);
                    if (o.epi_delta_alpha == 0.0) model.setAddonActive(false);
                }
                if (p_epi) |pe| try model.setParams(pe);
            }
            defer if (rc.use_end_params) {
                if (comptime M == bdet.Model) {
                    model.setMoeScale(1.0);
                    model.setAddonActive(true);
                }
                if (p_epi != null) model.setParams(p_end) catch {};
            };
            const L_ep = epi_b_len;
            const L_tot_b = L_ep + N;
            const b_probe_epi: usize = @max(@as(usize, 1), @min(b_probe, model.max_n / L_tot_b));
            var h0: usize = 0;
            while (h0 < ap_hit_idx.items.len) {
                const bn = @min(b_probe_epi, ap_hit_idx.items.len - h0);
                if (use_mem) {
                    const mb = m_end_dev.?;
                    const se = mb.len;
                    for (0..bn) |b| try dev.copy(f32, model.fm.m_init.slice(b * se, se), mb);
                } else if (c.mem.enabled()) {
                    try model.resetMem();
                }
                model.setShape(bn, L_tot_b);
                if (c.mem.enabled()) model.setMemMode(bn, L_tot_b, false);
                for (0..bn) |b| {
                    const a_i = ap_hit_idx.items[h0 + b];
                    const pi = after_probe_ids.items[a_i];
                    const ep = ap_hit_ep.items[h0 + b];
                    const doc_b = probe[pi * T + N ..][0..N];
                    const in_b = inputs_h[b * L_tot_b ..][0..L_tot_b];
                    const tg_b = targets_h[b * L_tot_b ..][0..L_tot_b];
                    in_b[0] = @intCast(cfgmod.bos);
                    for (0..L_tot_b) |t| {
                        const x: u8 = if (t < L_ep) ep[t] else doc_b[t - L_ep];
                        tg_b[t] = if (t < L_ep) -1 else x;
                        if (t + 1 < L_tot_b) in_b[t + 1] = x;
                    }
                }
                try model.setBatch(inputs_h[0 .. bn * L_tot_b], targets_h[0 .. bn * L_tot_b]);
                try model.forward(false);
                try model.getLosses(losses_h[0 .. bn * L_tot_b]);
                for (0..bn) |b| {
                    try dev.download(f32, probe_logits_h[b * N * 256 ..][0 .. N * 256], model.logits.slice((b * L_tot_b + L_ep) * 256, N * 256));
                }
                for (0..bn) |b| {
                    const a_i = ap_hit_idx.items[h0 + b];
                    const pi = after_probe_ids.items[a_i];
                    const q = after_probe_q.items[a_i];
                    const cls_b = probe_cls[pi * T + N ..][0..N];
                    const doc_b = probe[pi * T + N ..][0..N];
                    const loss_b = losses_h[b * L_tot_b + L_ep ..][0..N];

                    // N43 record strictly causal episodic query-prefix BPB, answer-start entropy, and probs
                    if (need_blend_cache and (ri == 4 or ri == 5)) {
                        const f_pos = ap_first_bf1[a_i];
                        if (ri == 4 and f_pos > ws.tag_len + 2) {
                            var cs: f64 = 0.0;
                            var cn: usize = 0;
                            for (ws.tag_len..f_pos) |ct| {
                                cs += @as(f64, loss_b[ct]) * inv_ln2;
                                cn += 1;
                            }
                            bc_cue_bpb_epi[a_i] = if (cn > 0) @floatCast(cs / @as(f64, @floatFromInt(cn))) else 0.0;
                        }
                        if (f_pos < N) {
                            const pm: usize = if (ri == 4) @intFromEnum(ctrlmod.Path.epi) else @intFromEnum(ctrlmod.Path.slow_epi);
                            const l0 = probe_logits_h[(b * N + f_pos) * 256 ..][0..256];
                            bc_h_a0[a_i][pm] = ctrlmod.logitEntropyBits(l0);
                            if (ri == 4) ctrlmod.softmax256(l0, bc_p_a0_epi[a_i * 256 ..][0..256]);
                            bc_avail[a_i] |= (@as(u8, 1) << @intCast(pm));
                            var off_i = ap_bf1_off[a_i];
                            var p_tmp: [256]f32 = undefined;
                            for (1..N) |bt| {
                                if ((cls_b[bt] & 15) != @intFromEnum(ws.Class.body_first)) continue;
                                ctrlmod.softmax256(probe_logits_h[(b * N + bt) * 256 ..][0..256], &p_tmp);
                                if (bc_target_p.len > 0) bc_target_p[off_i][pm] = p_tmp[doc_b[bt]];
                                if (bc_probs_full[pm].len > 0) @memcpy(bc_probs_full[pm][off_i * 256 ..][0..256], &p_tmp);
                                off_i += 1;
                            }
                        }
                    }

                    var t: usize = 1;
                    while (t < N) {
                        if ((cls_b[t] & 15) != @intFromEnum(ws.Class.body_first)) {
                            t += 1;
                            continue;
                        }
                        const w_start = t;
                        while (t < N and (cls_b[t] & 15) == @intFromEnum(ws.Class.body_first)) : (t += 1) {}
                        const w_end = t;
                        var suffix_all_exact = true;
                        for (w_start..w_end) |pos| {
                            const tgt: usize = doc_b[pos];
                            const lrow = probe_logits_h[(b * N + pos) * 256 ..][0..256];
                            const tgt_v = lrow[tgt];
                            var better: usize = 0;
                            for (lrow) |v| {
                                if (v > tgt_v) better += 1;
                            }
                            const is_top1 = (better == 0);
                            const is_top5 = (better < 5);
                            const bits = @as(f64, loss_b[pos]) * inv_ln2;
                            stats[ri].bf1_all.bytes += 1;
                            stats[ri].bf1_all.bits += bits;
                            if (is_top1) stats[ri].bf1_all.top1 += 1;
                            if (is_top5) stats[ri].bf1_all.top5 += 1;
                            stats[ri].bf1_q[q].bytes += 1;
                            stats[ri].bf1_q[q].bits += bits;
                            if (is_top1) stats[ri].bf1_q[q].top1 += 1;
                            if (is_top5) stats[ri].bf1_q[q].top5 += 1;
                            if (pos > w_start and !is_top1) suffix_all_exact = false;
                        }
                        if (w_end - w_start >= 4) {
                            stats[ri].bf1_all.words_total += 1;
                            stats[ri].bf1_q[q].words_total += 1;
                            if (suffix_all_exact) {
                                stats[ri].bf1_all.words_exact += 1;
                                stats[ri].bf1_q[q].words_exact += 1;
                            }
                        }
                    }
                }
                h0 += bn;
            }
        }
    }

    // ---- N41 Test-Time Closed-Book Multi-Hop Parametric Self-Recall (`--self-recall-hops`, 0 B external store!) ----
    const SrResult = struct {
        active: bool = false,
        name: []const u8 = "",
        bf1_mix: Bf1Agg = .{},
        bf1_mix_q: [4]Bf1Agg = @splat(.{}),
        bf1_raw: Bf1Agg = .{},
        bf1_raw_q: [4]Bf1Agg = @splat(.{}),
        probes_with_cue: u64 = 0,
        probes_active: u64 = 0,
        probes_degen: u64 = 0,
        probes_lift_rej: u64 = 0,
        mem_lift_sum: f64 = 0.0,
        mem_lift_n: u64 = 0,
        hops_sum: u64 = 0,
    };
    var sr_res: [2]SrResult = .{ .{ .name = "slow_sr" }, .{ .name = "full_sr" } };
    var sr_sample_q: [6][]u8 = @splat(&.{});
    var sr_sample_trace: [6][]u8 = @splat(&.{});
    var n_sr_samples: usize = 0;

    if (o.self_recall_hops > 0 and run_reg and params_changed and after_probe_ids.items.len > 0) {
        const is_rat_sr = (o.self_recall_mode == .rationale);
        const sr_hops: usize = if (is_rat_sr) 1 else @min(o.self_recall_hops, 3);
        const sr_gen_len: usize = @min(o.self_recall_bytes, 192);
        const sr_slot_len: usize = if (is_rat_sr)
            @min(@as(usize, 288), T -| N)
        else
            @min(@as(usize, 160), @min(sr_gen_len + 48, (T -| N) / sr_hops));
        const L_sr_tot: usize = sr_hops * sr_slot_len;
        if (sr_slot_len >= 48 and L_sr_tot + N <= T) {
            const n_ap = after_probe_ids.items.len;
            const sr_traces = try arena.alloc([]u8, n_ap);
            const sr_valid = try arena.alloc(bool, n_ap);
            const sr_degen = try arena.alloc(bool, n_ap);
            const sr_hop_cnt = try arena.alloc(usize, n_ap);
            const sr_trace_lens = try arena.alloc(usize, n_ap);
            const probe_cues = try arena.alloc([2][96]u8, n_ap);
            const probe_cue_lens = try arena.alloc([2]usize, n_ap);
            const probe_n_cues = try arena.alloc(usize, n_ap);
            const probe_q_prompts = try arena.alloc([192]u8, n_ap);
            const probe_q_lens = try arena.alloc(usize, n_ap);
            const probe_ans_marker = try arena.alloc(usize, n_ap);

            for (0..n_ap) |ai| {
                sr_traces[ai] = try arena.alloc(u8, L_sr_tot);
                sr_trace_lens[ai] = 0;
                const pi = after_probe_ids.items[ai];
                const doc_b = probe[pi * T + N ..][0..N];
                const cls_b = probe_cls[pi * T + N ..][0..N];
                var first_bf1: usize = N;
                for (cls_b, 0..) |cb, bi| {
                    if ((cb & 0x0F) == @intFromEnum(ws.Class.body_first)) {
                        first_bf1 = bi;
                        break;
                    }
                }
                probe_ans_marker[ai] = std.mem.indexOf(u8, doc_b[0..@min(first_bf1, N)], "\nAnswer: ") orelse N;
                if (is_rat_sr) {
                    probe_q_lens[ai] = extractTagFreeQuestionPrompt(doc_b, first_bf1, &probe_q_prompts[ai]) orelse 0;
                } else {
                    probe_q_lens[ai] = 0;
                }
                const q_end: usize = @min(first_bf1, @min(N, @as(usize, 240)));
                if (q_end > ws.tag_len + 8) {
                    probe_n_cues[ai] = extractProbeCues(doc_b[ws.tag_len..q_end], &probe_cues[ai], &probe_cue_lens[ai]);
                } else {
                    probe_n_cues[ai] = 0;
                }
            }

            const sr_plain_logits_h = try gpa.alloc(f32, b_probe * N * 256);
            defer gpa.free(sr_plain_logits_h);

            const n_sr_regimes: usize = if (m_end_dev != null) 2 else 1;
            for (0..n_sr_regimes) |sri| {
                const use_mem_sr = (sri == 1);
                sr_res[sri].active = true;
                try model.setParams(p_end);
                if (comptime M == bdet.Model) model.setAddonActive(true);
                if (use_mem_sr) {
                    const mb = m_end_dev.?;
                    const se = mb.len;
                    for (0..@min(@max(b_gen, b_probe), model.fm.max_streams)) |s| {
                        try dev.copy(f32, model.fm.m_init.slice(s * se, se), mb);
                    }
                } else if (c.mem.enabled()) {
                    try model.resetMem();
                }

                // Multi-hop batched greedy parametric self-recall strictly from model weights (`0 B` external store!)
                var cur_cues = try arena.alloc([96]u8, n_ap);
                var cur_cue_lens = try arena.alloc(usize, n_ap);
                var vis_cues = try arena.alloc([3][96]u8, n_ap);
                var vis_lens = try arena.alloc([3]usize, n_ap);
                var vis_cnt = try arena.alloc(usize, n_ap);
                var sr_gen_s = try arena.alloc([3]usize, n_ap);
                var sr_gen_e = try arena.alloc([3]usize, n_ap);
                var sr_mem_lift = try arena.alloc(f64, n_ap);
                for (0..n_ap) |ai| {
                    @memset(sr_traces[ai], ' ');
                    sr_valid[ai] = false;
                    sr_degen[ai] = false;
                    sr_hop_cnt[ai] = 0;
                    vis_cnt[ai] = 0;
                    sr_gen_s[ai] = .{ 0, 0, 0 };
                    sr_gen_e[ai] = .{ 0, 0, 0 };
                    sr_mem_lift[ai] = 0.0;
                    sr_trace_lens[ai] = 0;
                    if (is_rat_sr) {
                        if (probe_q_lens[ai] > 0) {
                            sr_res[sri].probes_with_cue += 1;
                            cur_cue_lens[ai] = 1; // sentinel: active rationale probe
                        } else {
                            cur_cue_lens[ai] = 0;
                        }
                    } else if (probe_n_cues[ai] > 0) {
                        sr_res[sri].probes_with_cue += 1;
                        cur_cue_lens[ai] = probe_cue_lens[ai][0];
                        @memcpy(cur_cues[ai][0..cur_cue_lens[ai]], probe_cues[ai][0][0..cur_cue_lens[ai]]);
                    } else {
                        cur_cue_lens[ai] = 0;
                    }
                }

                const hop_gen_buf = try gpa.alloc(u8, b_gen * sr_gen_len);
                defer gpa.free(hop_gen_buf);
                var active_ids = try arena.alloc(usize, n_ap);
                var sr_rng = Rng.derive(o.seed, 0x5352_4543, sri);

                for (0..sr_hops) |hop_i| {
                    var n_act_sr: usize = 0;
                    for (0..n_ap) |ai| {
                        const ready = if (is_rat_sr) (probe_q_lens[ai] > 0) else (cur_cue_lens[ai] >= 3);
                        if (ready) {
                            active_ids[n_act_sr] = ai;
                            n_act_sr += 1;
                        }
                    }
                    if (n_act_sr == 0) break;

                    var a0: usize = 0;
                    while (a0 < n_act_sr) {
                        const bc = @min(b_gen, n_act_sr - a0);
                        // N41b prose mode: `#000000\nTitle: <Cue>\n<Cue> `
                        // N42 rationale mode: `#000000\nQuestion: <Q>\nRecall: ` (100% aligned with `--sleep-rationale`)
                        var max_p: usize = 0;
                        var p_bufs: [64][192]u8 = undefined;
                        var p_lens: [64]usize = undefined;
                        for (0..bc) |b| {
                            const ai = active_ids[a0 + b];
                            if (is_rat_sr) {
                                const ql = @min(probe_q_lens[ai], p_bufs[b].len);
                                @memcpy(p_bufs[b][0..ql], probe_q_prompts[ai][0..ql]);
                                p_lens[b] = ql;
                            } else {
                                const cl = @min(cur_cue_lens[ai], 44);
                                const pfx = "#000000\nTitle: ";
                                var pp: usize = 0;
                                @memcpy(p_bufs[b][pp .. pp + pfx.len], pfx);
                                pp += pfx.len;
                                @memcpy(p_bufs[b][pp .. pp + cl], cur_cues[ai][0..cl]);
                                pp += cl;
                                p_bufs[b][pp] = '\n';
                                pp += 1;
                                @memcpy(p_bufs[b][pp .. pp + cl], cur_cues[ai][0..cl]);
                                pp += cl;
                                p_bufs[b][pp] = ' ';
                                pp += 1;
                                p_lens[b] = pp;
                            }
                            if (p_lens[b] > max_p) max_p = p_lens[b];
                        }
                        const L_dec_sr = @min(L_kv_max, max_p + sr_gen_len);
                        const eff_gen = L_dec_sr -| max_p;
                        if (eff_gen < 16) break;
                        var pos_start_sr: usize = 0;
                        if (comptime M == bdet.Model) {
                            if (max_p > 1 and max_p <= model.max_t) {
                                for (0..bc) |b| {
                                    const pad_left = max_p - p_lens[b];
                                    prefill_toks_h[b * max_p] = @intCast(cfgmod.bos);
                                    for (1..max_p) |p| {
                                        prefill_toks_h[b * max_p + p] = if (p <= pad_left) ' ' else p_bufs[b][p - pad_left - 1];
                                    }
                                }
                                try model.forwardPrefillKv(&kv, bc, max_p, prefill_toks_h[0 .. bc * max_p], use_mem_sr);
                                pos_start_sr = max_p;
                            }
                        }
                        for (pos_start_sr..L_dec_sr) |pos| {
                            for (0..bc) |b| {
                                const pad_left = max_p - p_lens[b];
                                step_toks[b] = if (pos == 0)
                                    @intCast(cfgmod.bos)
                                else if (pos <= pad_left)
                                    ' '
                                else if (pos <= max_p)
                                    p_bufs[b][pos - pad_left - 1]
                                else
                                    hop_gen_buf[b * sr_gen_len + (pos - max_p - 1)];
                            }
                            try model.forwardDecodeStep(&kv, bc, pos, step_toks[0..bc], use_mem_sr);
                            if (pos >= max_p) {
                                try dev.download(f32, step_logits_h[0 .. bc * 256], model.logits.slice(0, bc * 256));
                                for (0..bc) |b| {
                                    hop_gen_buf[b * sr_gen_len + (pos - max_p)] = sampleLogits(step_logits_h[b * 256 ..][0..256], 0.0, &sr_rng);
                                }
                            }
                        }

                        for (0..bc) |b| {
                            const ai = active_ids[a0 + b];
                            var gtxt = hop_gen_buf[b * sr_gen_len ..][0..eff_gen];
                            if (is_rat_sr) {
                                if (std.mem.indexOf(u8, gtxt, "\nAnswer:")) |ap| gtxt = gtxt[0..ap];
                                if (std.mem.indexOf(u8, gtxt, "\nQuestion:")) |qp| gtxt = gtxt[0..qp];
                                if (std.mem.indexOfScalar(u8, gtxt, '\n')) |nl| gtxt = gtxt[0..nl];
                            } else {
                                if (std.mem.indexOf(u8, gtxt, "\nQuestion:")) |qp| gtxt = gtxt[0..qp];
                                if (std.mem.indexOf(u8, gtxt, "\n\n")) |np| gtxt = gtxt[0..np];
                            }
                            const slot_base = hop_i * sr_slot_len;
                            const slot_dst = sr_traces[ai][slot_base..][0..sr_slot_len];
                            const hdr_src = if (is_rat_sr) p_bufs[b][0..p_lens[b]] else p_bufs[b][ws.tag_len..p_lens[b]];
                            const hc = @min(hdr_src.len, sr_slot_len -| 16);
                            @memcpy(slot_dst[0..hc], hdr_src[0..hc]);
                            const gc = @min(gtxt.len, sr_slot_len -| hc);
                            @memcpy(slot_dst[hc .. hc + gc], gtxt[0..gc]);
                            sr_gen_s[ai][hop_i] = slot_base + hc;
                            sr_gen_e[ai][hop_i] = slot_base + hc + gc;
                            sr_trace_lens[ai] = slot_base + hc + gc;

                            if (!is_rat_sr and vis_cnt[ai] < 3) {
                                vis_lens[ai][vis_cnt[ai]] = cur_cue_lens[ai];
                                @memcpy(vis_cues[ai][vis_cnt[ai]][0..cur_cue_lens[ai]], cur_cues[ai][0..cur_cue_lens[ai]]);
                                vis_cnt[ai] += 1;
                            }
                            sr_hop_cnt[ai] += 1;
                            sr_res[sri].hops_sum += 1;
                            if (gc < 12 or isDegenerateRecall(gtxt[0..gc])) sr_degen[ai] = true;
                            sr_valid[ai] = true;

                            // Prepare next hop cue (prose mode only)
                            cur_cue_lens[ai] = 0;
                            if (!is_rat_sr and hop_i + 1 < sr_hops) {
                                if (hop_i == 0 and probe_n_cues[ai] >= 2) {
                                    cur_cue_lens[ai] = probe_cue_lens[ai][1];
                                    @memcpy(cur_cues[ai][0..cur_cue_lens[ai]], probe_cues[ai][1][0..cur_cue_lens[ai]]);
                                } else {
                                    var vis_slices: [3][]const u8 = undefined;
                                    for (0..vis_cnt[ai]) |vi| vis_slices[vi] = vis_cues[ai][vi][0..vis_lens[ai][vi]];
                                    if (extractNextHopEntity(gtxt[0..gc], vis_slices[0..vis_cnt[ai]], &cur_cues[ai])) |nlen| {
                                        cur_cue_lens[ai] = nlen;
                                    }
                                }
                            }
                        }
                        a0 += bc;
                    }
                }

                // N41b/N43 Strictly Causal Parametric Familiarity Gate (`Δ_mem = bpb(trace; θ_0) - bpb(trace; θ_end)`):
                // Scores ONLY the model's self-recalled bytes strictly before the question (zero answer peeking!)
                // to reject generic pretraining hallucinations (`Δ_mem < self_recall_min_lift`) or feed `MemController`.
                if ((o.self_recall_min_lift > 0.0 or (sri == 0 and need_blend_cache)) and L_sr_tot >= 32) {
                    const b_ver: usize = @max(@as(usize, 1), @min(b_probe, model.max_n / L_sr_tot));
                    const bpb_end_arr = try arena.alloc(f64, n_ap);
                    const bpb_base_arr = try arena.alloc(f64, n_ap);
                    @memset(bpb_end_arr, 0.0);
                    @memset(bpb_base_arr, 0.0);
                    const inv_ln2_sr: f64 = 1.0 / @log(@as(f64, 2.0));
                    for (0..2) |vp| {
                        const is_base_vp = (vp == 1);
                        try model.setParams(if (is_base_vp) p0 else p_end);
                        if (comptime M == bdet.Model) {
                            model.setAddonActive(!is_base_vp);
                            model.setChunkUtf8Active(!is_base_vp);
                        }
                        var v0: usize = 0;
                        while (v0 < n_ap) {
                            const bn = @min(b_ver, n_ap - v0);
                            if (!is_base_vp and use_mem_sr) {
                                const mb = m_end_dev.?;
                                const se = mb.len;
                                for (0..bn) |b| try dev.copy(f32, model.fm.m_init.slice(b * se, se), mb);
                            } else if (c.mem.enabled()) {
                                try model.resetMem();
                            }
                            model.setShape(bn, L_sr_tot);
                            if (c.mem.enabled()) model.setMemMode(bn, L_sr_tot, false);
                            for (0..bn) |b| {
                                const ai = v0 + b;
                                const tr = sr_traces[ai];
                                const in_b = inputs_h[b * L_sr_tot ..][0..L_sr_tot];
                                const tg_b = targets_h[b * L_sr_tot ..][0..L_sr_tot];
                                in_b[0] = @intCast(cfgmod.bos);
                                for (0..L_sr_tot) |t| {
                                    var in_gen = false;
                                    for (0..sr_hops) |hi| {
                                        if (t >= sr_gen_s[ai][hi] and t < sr_gen_e[ai][hi]) {
                                            in_gen = true;
                                            break;
                                        }
                                    }
                                    tg_b[t] = if (in_gen) tr[t] else -1;
                                    if (t + 1 < L_sr_tot) in_b[t + 1] = tr[t];
                                }
                            }
                            try model.setBatch(inputs_h[0 .. bn * L_sr_tot], targets_h[0 .. bn * L_sr_tot]);
                            try model.forward(false);
                            try model.getLosses(losses_h[0 .. bn * L_sr_tot]);
                            for (0..bn) |b| {
                                const ai = v0 + b;
                                var sum_l: f64 = 0;
                                var cnt_l: u64 = 0;
                                for (0..sr_hops) |hi| {
                                    for (sr_gen_s[ai][hi]..sr_gen_e[ai][hi]) |t| {
                                        sum_l += @as(f64, losses_h[b * L_sr_tot + t]);
                                        cnt_l += 1;
                                    }
                                }
                                const bpb_v = if (cnt_l > 0) (sum_l / @as(f64, @floatFromInt(cnt_l))) * inv_ln2_sr else 0.0;
                                if (is_base_vp) bpb_base_arr[ai] = bpb_v else bpb_end_arr[ai] = bpb_v;
                            }
                            v0 += bn;
                        }
                    }
                    // Restore `p_end` for Task B scoring
                    try model.setParams(p_end);
                    if (comptime M == bdet.Model) {
                        model.setAddonActive(true);
                        model.setChunkUtf8Active(true);
                    }
                    for (0..n_ap) |ai| {
                        if (sr_valid[ai] and !sr_degen[ai]) {
                            sr_mem_lift[ai] = bpb_base_arr[ai] - bpb_end_arr[ai];
                            sr_res[sri].mem_lift_sum += sr_mem_lift[ai];
                            sr_res[sri].mem_lift_n += 1;
                            if (sri == 0 and need_blend_cache) {
                                bc_sr_lift[ai] = @floatCast(std.math.clamp(sr_mem_lift[ai], -2.0, 6.0));
                                bc_sr_bpb[ai] = @floatCast(std.math.clamp(bpb_end_arr[ai], 0.0, 8.0));
                            }
                        }
                    }
                }

                // Save up to 6 showcase `slow_sr` self-recall traces for `_samples.txt`
                if (sri == 0) {
                    const stride_s = @max(@as(usize, 1), n_ap / 6);
                    var si: usize = 0;
                    while (si < n_ap and n_sr_samples < 6) : (si += stride_s) {
                        if (!sr_valid[si]) continue;
                        const pi = after_probe_ids.items[si];
                        const doc_b = probe[pi * T + N ..][0..N];
                        sr_sample_q[n_sr_samples] = try arena.dupe(u8, doc_b[0..@min(@as(usize, 160), N)]);
                        sr_sample_trace[n_sr_samples] = try arena.dupe(u8, sr_traces[si]);
                        n_sr_samples += 1;
                    }
                }

                // Score Task B `after` probes: plain closed-book vs `[sr_trace, doc_b]` + Bayesian mixture
                const L_tot_sr = L_sr_tot + N;
                const b_sr_ev: usize = @max(@as(usize, 1), @min(b_probe, model.max_n / L_tot_sr));
                const w_blend: f64 = std.math.clamp(@as(f64, o.self_recall_blend), 0.0, 1.0);
                var p0_sr: usize = 0;
                while (p0_sr < n_ap) {
                    const bn = @min(b_sr_ev, n_ap - p0_sr);
                    // Pass 1: plain closed-book `[doc_b (N)]`
                    if (use_mem_sr) {
                        const mb = m_end_dev.?;
                        const se = mb.len;
                        for (0..bn) |b| try dev.copy(f32, model.fm.m_init.slice(b * se, se), mb);
                    } else if (c.mem.enabled()) {
                        try model.resetMem();
                    }
                    model.setShape(bn, N);
                    if (c.mem.enabled()) model.setMemMode(bn, N, false);
                    for (0..bn) |b| {
                        const pi = after_probe_ids.items[p0_sr + b];
                        const doc_b = probe[pi * T + N ..][0..N];
                        const in_b = inputs_h[b * N ..][0..N];
                        const tg_b = targets_h[b * N ..][0..N];
                        in_b[0] = @intCast(cfgmod.bos);
                        for (0..N) |t| {
                            tg_b[t] = doc_b[t];
                            if (t + 1 < N) in_b[t + 1] = doc_b[t];
                        }
                    }
                    try model.setBatch(inputs_h[0 .. bn * N], targets_h[0 .. bn * N]);
                    try model.forward(false);
                    try dev.download(f32, sr_plain_logits_h[0 .. bn * N * 256], model.logits.slice(0, bn * N * 256));

                    // Pass 2: self-recall conditioned `[sr_trace (L_sr_tot), doc_b (N)]`
                    if (use_mem_sr) {
                        const mb = m_end_dev.?;
                        const se = mb.len;
                        for (0..bn) |b| try dev.copy(f32, model.fm.m_init.slice(b * se, se), mb);
                    } else if (c.mem.enabled()) {
                        try model.resetMem();
                    }
                    model.setShape(bn, L_tot_sr);
                    if (c.mem.enabled()) model.setMemMode(bn, L_tot_sr, false);
                    for (0..bn) |b| {
                        const ai = p0_sr + b;
                        const pi = after_probe_ids.items[ai];
                        const doc_b = probe[pi * T + N ..][0..N];
                        const tr_b = sr_traces[ai];
                        const in_b = inputs_h[b * L_tot_sr ..][0..L_tot_sr];
                        const tg_b = targets_h[b * L_tot_sr ..][0..L_tot_sr];
                        in_b[0] = @intCast(cfgmod.bos);
                        const a_pos = probe_ans_marker[ai];
                        const t_len = sr_trace_lens[ai];
                        if (is_rat_sr and a_pos < N and t_len > 0 and t_len <= L_sr_tot + a_pos) {
                            // N42 exact train/test format alignment: left-pad so `#000000\nQuestion: <Q>\nRecall: <trace>`
                            // sits immediately before `doc_b[a_pos..N]` (`\nAnswer: <A>`), preserving exact `L_sr_tot + pos` indexing!
                            const pfx_end = L_sr_tot + a_pos;
                            const pad_n = pfx_end - t_len;
                            for (0..L_tot_sr) |t| {
                                const x: u8 = if (t < pad_n)
                                    ' '
                                else if (t < pfx_end)
                                    tr_b[t - pad_n]
                                else
                                    doc_b[t - L_sr_tot];
                                tg_b[t] = if (t < pfx_end) -1 else x;
                                if (t + 1 < L_tot_sr) in_b[t + 1] = x;
                            }
                        } else {
                            for (0..L_tot_sr) |t| {
                                const x: u8 = if (t < L_sr_tot) tr_b[t] else doc_b[t - L_sr_tot];
                                tg_b[t] = if (t < L_sr_tot) -1 else x;
                                if (t + 1 < L_tot_sr) in_b[t + 1] = x;
                            }
                        }
                    }
                    try model.setBatch(inputs_h[0 .. bn * L_tot_sr], targets_h[0 .. bn * L_tot_sr]);
                    try model.forward(false);
                    for (0..bn) |b| {
                        try dev.download(f32, probe_logits_h[b * N * 256 ..][0 .. N * 256], model.logits.slice((b * L_tot_sr + L_sr_tot) * 256, N * 256));
                    }

                    for (0..bn) |b| {
                        const ai = p0_sr + b;
                        const pi = after_probe_ids.items[ai];
                        const q = after_probe_q.items[ai];
                        const cls_b = probe_cls[pi * T + N ..][0..N];
                        const doc_b = probe[pi * T + N ..][0..N];
                        const lift_ok = (o.self_recall_min_lift <= 0.0 or sr_mem_lift[ai] >= @as(f64, o.self_recall_min_lift));
                        const use_sr_row = sr_valid[ai] and !sr_degen[ai] and lift_ok;
                        if (sr_degen[ai]) sr_res[sri].probes_degen += 1 else if (sr_valid[ai] and !lift_ok) sr_res[sri].probes_lift_rej += 1;
                        if (use_sr_row) sr_res[sri].probes_active += 1;
                        const w_eff: f64 = if (use_sr_row) w_blend else 0.0;
                        const w_raw: f64 = if (use_sr_row) 1.0 else 0.0;

                        // N43 record self-recall pathway into BlendCache (regardless of hardcoded `min_lift`,
                        // so `MemController` learns its own smooth lift gate end-to-end!)
                        if (sri == 0 and need_blend_cache and sr_valid[ai] and !sr_degen[ai]) {
                            const f_pos = ap_first_bf1[ai];
                            if (f_pos < N) {
                                const pm: usize = @intFromEnum(ctrlmod.Path.sr);
                                bc_h_a0[ai][pm] = ctrlmod.logitEntropyBits(probe_logits_h[(b * N + f_pos) * 256 ..][0..256]);
                                bc_avail[ai] |= (@as(u8, 1) << @intCast(pm));
                                var off_i = ap_bf1_off[ai];
                                var p_tmp: [256]f32 = undefined;
                                for (1..N) |bt| {
                                    if ((cls_b[bt] & 15) != @intFromEnum(ws.Class.body_first)) continue;
                                    ctrlmod.softmax256(probe_logits_h[(b * N + bt) * 256 ..][0..256], &p_tmp);
                                    if (bc_target_p.len > 0) bc_target_p[off_i][pm] = p_tmp[doc_b[bt]];
                                    if (bc_probs_full[pm].len > 0) @memcpy(bc_probs_full[pm][off_i * 256 ..][0..256], &p_tmp);
                                    off_i += 1;
                                }
                            }
                        }

                        var t: usize = 1;
                        while (t < N) {
                            if ((cls_b[t] & 15) != @intFromEnum(ws.Class.body_first)) {
                                t += 1;
                                continue;
                            }
                            const w_start = t;
                            while (t < N and (cls_b[t] & 15) == @intFromEnum(ws.Class.body_first)) : (t += 1) {}
                            const w_end = t;
                            var mix_exact = true;
                            var raw_exact = true;
                            for (w_start..w_end) |pos| {
                                const tgt: usize = doc_b[pos];
                                const lp = sr_plain_logits_h[(b * N + pos) * 256 ..][0..256];
                                const ls = probe_logits_h[(b * N + pos) * 256 ..][0..256];
                                const sm = scoreMixtureBf1Row(lp, ls, w_eff, tgt);
                                const srw = scoreMixtureBf1Row(lp, ls, w_raw, tgt);
                                sr_res[sri].bf1_mix.bytes += 1;
                                sr_res[sri].bf1_mix.bits += sm.bits;
                                if (sm.is_top1) sr_res[sri].bf1_mix.top1 += 1;
                                if (sm.is_top5) sr_res[sri].bf1_mix.top5 += 1;
                                sr_res[sri].bf1_mix_q[q].bytes += 1;
                                sr_res[sri].bf1_mix_q[q].bits += sm.bits;
                                if (sm.is_top1) sr_res[sri].bf1_mix_q[q].top1 += 1;
                                if (sm.is_top5) sr_res[sri].bf1_mix_q[q].top5 += 1;
                                if (pos > w_start and !sm.is_top1) mix_exact = false;

                                sr_res[sri].bf1_raw.bytes += 1;
                                sr_res[sri].bf1_raw.bits += srw.bits;
                                if (srw.is_top1) sr_res[sri].bf1_raw.top1 += 1;
                                if (srw.is_top5) sr_res[sri].bf1_raw.top5 += 1;
                                sr_res[sri].bf1_raw_q[q].bytes += 1;
                                sr_res[sri].bf1_raw_q[q].bits += srw.bits;
                                if (srw.is_top1) sr_res[sri].bf1_raw_q[q].top1 += 1;
                                if (srw.is_top5) sr_res[sri].bf1_raw_q[q].top5 += 1;
                                if (pos > w_start and !srw.is_top1) raw_exact = false;
                            }
                            if (w_end - w_start >= 4) {
                                sr_res[sri].bf1_mix.words_total += 1;
                                sr_res[sri].bf1_mix_q[q].words_total += 1;
                                if (mix_exact) {
                                    sr_res[sri].bf1_mix.words_exact += 1;
                                    sr_res[sri].bf1_mix_q[q].words_exact += 1;
                                }
                                sr_res[sri].bf1_raw.words_total += 1;
                                sr_res[sri].bf1_raw_q[q].words_total += 1;
                                if (raw_exact) {
                                    sr_res[sri].bf1_raw.words_exact += 1;
                                    sr_res[sri].bf1_raw_q[q].words_exact += 1;
                                }
                            }
                        }
                    }
                    p0_sr += bn;
                }
            }
        }
    }

    // ---- N43 Unified 3-Timescale Memory Controller Evaluation & Trace Dump ----
    const CtrlEvalResult = struct {
        active: bool = false,
        cb_active: bool = false,
        bf1_all: Bf1Agg = .{},
        bf1_q: [4]Bf1Agg = @splat(.{}),
        cb_bf1_all: Bf1Agg = .{},
        cb_bf1_q: [4]Bf1Agg = @splat(.{}),
        mean_w: [ctrlmod.n_blend_paths]f64 = @splat(0.0),
        cb_mean_w: [ctrlmod.n_blend_paths]f64 = @splat(0.0),
        n_probes: usize = 0,
        n_cb_probes: usize = 0,
    };
    var ctrl_eval: CtrlEvalResult = .{};
    if (need_blend_cache) {
        const inv_ln2_c: f64 = 1.0 / @log(@as(f64, 2.0));
        var w_sum_open: [ctrlmod.n_blend_paths]f64 = @splat(0.0);
        var w_sum_cb: [ctrlmod.n_blend_paths]f64 = @splat(0.0);
        var mix_p: [256]f32 = undefined;

        for (0..n_ap_all) |ai| {
            const cnt = ap_bf1_cnt[ai];
            if (cnt == 0) continue;
            const av_m = bc_avail[ai];
            const has_e = ((av_m & 1) != 0) or ((av_m & 2) != 0);
            const has_f = (av_m & 8) != 0;
            const has_s = (av_m & 16) != 0;
            const js_es: f32 = if (((av_m & 1) != 0) and ((av_m & 4) != 0))
                ctrlmod.probJsBits(bc_p_a0_epi[ai * 256 ..][0..256], bc_p_a0_slow[ai * 256 ..][0..256])
            else
                0.0;
            const d_slow_cue: f32 = if (bc_cue_bpb_base[ai] > 0.0 and bc_cue_bpb_slow[ai] > 0.0)
                std.math.clamp(bc_cue_bpb_base[ai] - bc_cue_bpb_slow[ai], -4.0, 4.0)
            else
                0.0;
            const d_fast_cue: f32 = if (has_f and bc_cue_bpb_slow[ai] > 0.0 and bc_cue_bpb_fast[ai] > 0.0)
                std.math.clamp(bc_cue_bpb_slow[ai] - bc_cue_bpb_fast[ai], -4.0, 4.0)
            else
                0.0;
            const d_epi_cue: f32 = if (has_e and bc_cue_bpb_base[ai] > 0.0 and bc_cue_bpb_epi[ai] > 0.0)
                std.math.clamp(bc_cue_bpb_base[ai] - bc_cue_bpb_epi[ai], -4.0, 4.0)
            else
                0.0;
            const feat: [ctrlmod.d_blend]f32 = .{
                if (has_e) 1.0 else 0.0,
                if (has_e) ap_p_admit[ai] else 0.0,
                if (has_e) @as(f32, @floatFromInt(@min(ap_n_hops[ai], 3))) / 3.0 else 0.0,
                if (has_e) ap_min_hop_p[ai] else 0.0,
                if (has_f) 1.0 else 0.0,
                if (has_s) 1.0 else 0.0,
                if (has_s) bc_sr_lift[ai] else 0.0,
                if (has_s) bc_sr_bpb[ai] else 0.0,
                d_slow_cue,
                d_fast_cue,
                d_epi_cue,
                bc_h_a0[ai][2],
                if (has_e) bc_h_a0[ai][0] else 0.0,
                if (has_f) bc_h_a0[ai][3] else 0.0,
                if (has_s) bc_h_a0[ai][4] else 0.0,
                js_es,
            };
            const off_start = ap_bf1_off[ai];
            if (trace_writer) |*tw| {
                if (av_m != 0 and bc_target_p.len > 0) {
                    try tw.writeBlend(&feat, av_m, bc_target_p[off_start..][0..cnt]);
                }
            }
            if (mem_ctrl_opt) |*mc| {
                if ((mc.trained_mask & 4) != 0 and av_m != 0 and bc_probs_full[2].len > 0) {
                    const pi = after_probe_ids.items[ai];
                    const q = after_probe_q.items[ai];
                    const cls_b = probe_cls[pi * T + N ..][0..N];
                    const doc_b = probe[pi * T + N ..][0..N];
                    var avail_arr: [ctrlmod.n_blend_paths]bool = undefined;
                    for (0..ctrlmod.n_blend_paths) |pm| avail_arr[pm] = ((av_m >> @intCast(pm)) & 1) != 0;

                    // Mode 1: Open-book unified 3-timescale controller (`ctrl`)
                    ctrl_eval.active = true;
                    const w_open = mc.predictBlend(&feat, avail_arr);
                    for (0..ctrlmod.n_blend_paths) |pm| w_sum_open[pm] += w_open[pm];
                    ctrl_eval.n_probes += 1;

                    // Mode 2: Closed-book unified controller (`ctrl_cb`: masks epi & slow_epi)
                    var avail_cb = avail_arr;
                    avail_cb[0] = false;
                    avail_cb[1] = false;
                    const do_cb = avail_cb[2] or avail_cb[3] or avail_cb[4];
                    var w_cb: [ctrlmod.n_blend_paths]f32 = @splat(0.0);
                    if (do_cb) {
                        var feat_cb = feat;
                        feat_cb[0] = 0.0;
                        feat_cb[1] = 0.0;
                        feat_cb[2] = 0.0;
                        feat_cb[3] = 0.0;
                        feat_cb[10] = 0.0;
                        feat_cb[12] = 0.0;
                        feat_cb[15] = 0.0;
                        w_cb = mc.predictBlend(&feat_cb, avail_cb);
                        for (0..ctrlmod.n_blend_paths) |pm| w_sum_cb[pm] += w_cb[pm];
                        ctrl_eval.cb_active = true;
                        ctrl_eval.n_cb_probes += 1;
                    }

                    // Score exact 256-way byte probability mixtures across all `body_first` spans
                    var off_i = off_start;
                    var t: usize = 1;
                    while (t < N) {
                        if ((cls_b[t] & 15) != @intFromEnum(ws.Class.body_first)) {
                            t += 1;
                            continue;
                        }
                        const w_start = t;
                        while (t < N and (cls_b[t] & 15) == @intFromEnum(ws.Class.body_first)) : (t += 1) {}
                        const w_end = t;
                        var open_exact = true;
                        var cb_exact = true;
                        for (w_start..w_end) |pos| {
                            const tgt: usize = doc_b[pos];
                            // Open-book mixture
                            @memset(&mix_p, 0.0);
                            for (0..ctrlmod.n_blend_paths) |pm| {
                                const wm = w_open[pm];
                                if (wm <= 0.0) continue;
                                const src = bc_probs_full[pm][off_i * 256 ..][0..256];
                                for (0..256) |v| mix_p[v] += wm * src[v];
                            }
                            const pt_o = @max(@as(f64, mix_p[tgt]), 1e-12);
                            const bits_o = -@log(pt_o) * inv_ln2_c;
                            var bet_o: usize = 0;
                            for (mix_p) |v| if (v > mix_p[tgt]) {
                                bet_o += 1;
                            };
                            const top1_o = (bet_o == 0);
                            const top5_o = (bet_o < 5);
                            ctrl_eval.bf1_all.bytes += 1;
                            ctrl_eval.bf1_all.bits += bits_o;
                            if (top1_o) ctrl_eval.bf1_all.top1 += 1;
                            if (top5_o) ctrl_eval.bf1_all.top5 += 1;
                            ctrl_eval.bf1_q[q].bytes += 1;
                            ctrl_eval.bf1_q[q].bits += bits_o;
                            if (top1_o) ctrl_eval.bf1_q[q].top1 += 1;
                            if (top5_o) ctrl_eval.bf1_q[q].top5 += 1;
                            if (pos > w_start and !top1_o) open_exact = false;

                            // Closed-book mixture
                            if (do_cb) {
                                @memset(&mix_p, 0.0);
                                for (2..ctrlmod.n_blend_paths) |pm| {
                                    const wm = w_cb[pm];
                                    if (wm <= 0.0) continue;
                                    const src = bc_probs_full[pm][off_i * 256 ..][0..256];
                                    for (0..256) |v| mix_p[v] += wm * src[v];
                                }
                                const pt_c = @max(@as(f64, mix_p[tgt]), 1e-12);
                                const bits_c = -@log(pt_c) * inv_ln2_c;
                                var bet_c: usize = 0;
                                for (mix_p) |v| if (v > mix_p[tgt]) {
                                    bet_c += 1;
                                };
                                const top1_c = (bet_c == 0);
                                const top5_c = (bet_c < 5);
                                ctrl_eval.cb_bf1_all.bytes += 1;
                                ctrl_eval.cb_bf1_all.bits += bits_c;
                                if (top1_c) ctrl_eval.cb_bf1_all.top1 += 1;
                                if (top5_c) ctrl_eval.cb_bf1_all.top5 += 1;
                                ctrl_eval.cb_bf1_q[q].bytes += 1;
                                ctrl_eval.cb_bf1_q[q].bits += bits_c;
                                if (top1_c) ctrl_eval.cb_bf1_q[q].top1 += 1;
                                if (top5_c) ctrl_eval.cb_bf1_q[q].top5 += 1;
                                if (pos > w_start and !top1_c) cb_exact = false;
                            }
                            off_i += 1;
                        }
                        if (w_end - w_start >= 4) {
                            ctrl_eval.bf1_all.words_total += 1;
                            ctrl_eval.bf1_q[q].words_total += 1;
                            if (open_exact) {
                                ctrl_eval.bf1_all.words_exact += 1;
                                ctrl_eval.bf1_q[q].words_exact += 1;
                            }
                            if (do_cb) {
                                ctrl_eval.cb_bf1_all.words_total += 1;
                                ctrl_eval.cb_bf1_q[q].words_total += 1;
                                if (cb_exact) {
                                    ctrl_eval.cb_bf1_all.words_exact += 1;
                                    ctrl_eval.cb_bf1_q[q].words_exact += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (ctrl_eval.n_probes > 0) {
            const inv_p = 1.0 / @as(f64, @floatFromInt(ctrl_eval.n_probes));
            for (0..ctrlmod.n_blend_paths) |pm| ctrl_eval.mean_w[pm] = w_sum_open[pm] * inv_p;
        }
        if (ctrl_eval.n_cb_probes > 0) {
            const inv_c = 1.0 / @as(f64, @floatFromInt(ctrl_eval.n_cb_probes));
            for (0..ctrlmod.n_blend_paths) |pm| ctrl_eval.cb_mean_w[pm] = w_sum_cb[pm] * inv_c;
        }
    }
    if (trace_writer) |*tw| {
        if (o.ctrl_dump) |dp| {
            try tw.save(io, dp);
            try log.print("ctrl-dump saved {s}: rerank={d} hop={d} blend={d} evict={d} ({d} B)\n", .{
                dp, tw.n_rerank, tw.n_hop, tw.n_blend, tw.n_evict, tw.buf.items.len,
            });
            try log.flush();
        }
    }

    // ---- Task C: Optional cross-domain forgetting check (`--eval-data DIR`) ----
    var ef: EvalForgetting = .{};
    if (o.eval_data) |ed| {
        const val_bytes = try readFile(arena, io, "{s}/val.bytes", .{ed});
        const val_cls = try readFile(arena, io, "{s}/val.cls", .{ed});
        const n_val = @min(@as(usize, 128), val_bytes.len / T);
        if (n_val > 0 and val_cls.len >= n_val * T) {
            ef.active = true;
            ef.data_dir = ed;
            ef.windows = n_val;
            const b_ev: usize = @max(@as(usize, 1), @min(B_alloc, model.max_n / T));
            const inv_ln2: f64 = 1.0 / @log(@as(f64, 2.0));
            for (0..2) |pass| {
                try model.setParams(if (pass == 0) p0 else p_end);
                if (comptime M == bdet.Model) {
                    model.setAddonActive(pass == 1);
                    model.setChunkUtf8Active(pass == 1);
                }
                if (c.mem.enabled()) try model.resetMem();
                var all_bits: f64 = 0;
                var all_n: u64 = 0;
                var ctx_bits: f64 = 0;
                var ctx_n: u64 = 0;
                var nev_bits: f64 = 0;
                var nev_n: u64 = 0;
                var wi: usize = 0;
                while (wi < n_val) {
                    const bn = @min(b_ev, n_val - wi);
                    model.setShape(bn, T);
                    if (c.mem.enabled()) model.setMemMode(bn, T, false);
                    for (0..bn) |b| {
                        const win = val_bytes[(wi + b) * T ..][0..T];
                        const in_b = inputs_h[b * T ..][0..T];
                        const tg_b = targets_h[b * T ..][0..T];
                        in_b[0] = @intCast(cfgmod.bos);
                        for (0..T) |t| {
                            tg_b[t] = win[t];
                            if (t + 1 < T) in_b[t + 1] = win[t];
                        }
                    }
                    try model.setBatch(inputs_h[0 .. bn * T], targets_h[0 .. bn * T]);
                    try model.forward(false);
                    try model.getLosses(losses_h[0 .. bn * T]);
                    for (0..bn) |b| {
                        const cls_w = val_cls[(wi + b) * T ..][0..T];
                        const los_w = losses_h[b * T ..][0..T];
                        for (N..T) |t| {
                            const cl = cls_w[t] & 15;
                            if (cl != @intFromEnum(ws.Class.body_shared) and cl != @intFromEnum(ws.Class.body_first) and cl != @intFromEnum(ws.Class.body_recur)) continue;
                            const role = cls_w[t] >> 4;
                            const bits = @as(f64, los_w[t]) * inv_ln2;
                            all_bits += bits;
                            all_n += 1;
                            if (role == @intFromEnum(ws.Role.ctx)) {
                                ctx_bits += bits;
                                ctx_n += 1;
                            } else if (role == @intFromEnum(ws.Role.never)) {
                                nev_bits += bits;
                                nev_n += 1;
                            }
                        }
                    }
                    wi += bn;
                }
                const ab = if (all_n > 0) all_bits / @as(f64, @floatFromInt(all_n)) else 0;
                const cb = if (ctx_n > 0) ctx_bits / @as(f64, @floatFromInt(ctx_n)) else 0;
                const nb = if (nev_n > 0) nev_bits / @as(f64, @floatFromInt(nev_n)) else 0;
                if (pass == 0) {
                    ef.bpb_before = ab;
                    ef.ctx_before = cb;
                    ef.never_before = nb;
                } else {
                    ef.bpb_after = ab;
                    ef.ctx_after = cb;
                    ef.never_after = nb;
                }
            }
        }
    }

    const secs = @as(f64, @floatFromInt(t_start.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;

    // ---- Write JSON report & human-readable side-by-side samples ----
    var pbuf: [512]u8 = undefined;
    const run_dir = try std.fmt.bufPrint(&pbuf, "runs/{s}", .{o.online_run});
    var dir = try Io.Dir.cwd().openDir(io, run_dir, .{});
    defer dir.close(io);

    {
        var jname_buf: [256]u8 = undefined;
        const jname = try std.fmt.bufPrint(&jname_buf, "{s}.json", .{o.out_name});
        const f = try dir.createFile(io, jname, .{});
        defer f.close(io);
        var wb: [1 << 16]u8 = undefined;
        var fw = f.writer(io, &wb);
        var j: Json = .{ .w = &fw.interface };
        try j.beginObject();
        try j.fieldStr("online_run", o.online_run);
        try j.fieldStr("meta_run", meta_run);
        try j.fieldStr("data_dir", data_dir);
        try j.fieldStr("schedule", sch);
        try j.fieldInt("recurring_worlds", W_rec);
        try j.fieldInt("control_worlds", W_ctrl);
        try j.fieldInt("cue_bytes", o.cue_bytes);
        try j.fieldInt("gen_bytes", o.gen_bytes);
        try j.fieldFloat("temp", o.temp);
        try j.fieldInt("samples", o.samples);
        try j.fieldFloat("mean_target_words", @as(f64, @floatFromInt(total_tgt_words)) / @as(f64, @floatFromInt(W_rec)));
        try j.fieldFloat("seconds", secs);

        try j.key("regimes");
        try j.beginObject();
        for (stats) |st| {
            if (!st.active) continue;
            try j.key(st.name);
            try j.beginObject();
            try writeGenJson(&j, "gen_all", st.gen_all);
            try writeGenJson(&j, "gen_q1", st.gen_q[0]);
            try writeGenJson(&j, "gen_q2", st.gen_q[1]);
            try writeGenJson(&j, "gen_q3", st.gen_q[2]);
            try writeGenJson(&j, "gen_q4", st.gen_q[3]);
            try writeGenJson(&j, "gen_ctrl", st.gen_ctrl);
            try writeBf1Json(&j, "bf1_all", st.bf1_all);
            try writeBf1Json(&j, "bf1_q1", st.bf1_q[0]);
            try writeBf1Json(&j, "bf1_q2", st.bf1_q[1]);
            try writeBf1Json(&j, "bf1_q3", st.bf1_q[2]);
            try writeBf1Json(&j, "bf1_q4", st.bf1_q[3]);
            try j.endObject();
        }
        try j.endObject();

        if (epi_store) |*es| {
            try j.key("episodic");
            try j.beginObject();
            try j.fieldInt("cap", es.cap);
            try j.fieldInt("epi_bytes", es.epi_bytes);
            try j.fieldStr("policy", @tagName(es.policy));
            try j.fieldStr("key_mode", @tagName(es.key_mode));
            try j.fieldInt("stored_slots", es.n);
            try j.fieldInt("stored_bytes", es.storedBytes());
            try j.fieldFloat("task_a_rec_hit_rate", @as(f64, @floatFromInt(epi_rec_hits)) / @as(f64, @floatFromInt(W_rec)));
            try j.fieldFloat("task_a_rec_precision", if (epi_rec_hits > 0) @as(f64, @floatFromInt(epi_rec_correct)) / @as(f64, @floatFromInt(epi_rec_hits)) else 0.0);
            try j.fieldFloat("task_a_ctrl_fp_rate", if (W_ctrl > 0) @as(f64, @floatFromInt(epi_ctrl_hits)) / @as(f64, @floatFromInt(W_ctrl)) else 0.0);
            try j.fieldFloat("task_b_hit_rate", if (after_probe_ids.items.len > 0) @as(f64, @floatFromInt(ap_hit_idx.items.len)) / @as(f64, @floatFromInt(after_probe_ids.items.len)) else 0.0);
            try j.fieldFloat("task_b_precision", if (ap_hit_idx.items.len > 0) @as(f64, @floatFromInt(task_b_correct)) / @as(f64, @floatFromInt(ap_hit_idx.items.len)) else 0.0);
            try j.fieldBool("task_b_tagfree", o.epi_task_b_tagfree);
            try j.fieldFloat("epi_moe_scale", o.epi_moe_scale);
            try j.fieldFloat("epi_delta_alpha", o.epi_delta_alpha);
            try j.fieldFloat("min_embed_sim", es.min_embed_sim);
            try j.fieldFloat("min_ent_strong", es.min_ent_strong);
            try j.fieldFloat("min_ent_cos", es.min_ent_cos);
            try j.fieldFloat("min_mv_sim", es.min_mv_sim);
            try j.fieldFloat("min_mv_margin", es.min_mv_margin);
            try j.fieldBool("z_fusion", es.z_fusion);
            try j.fieldFloat("z_admit", es.z_admit);
            try j.fieldBool("rerank", es.rerank);
            try j.fieldFloat("evt_scale", es.evt_scale);
            try j.fieldInt("ivf_clusters", es.ivf_clusters);
            try j.fieldInt("ivf_nprobe", es.ivf_nprobe);
            try j.fieldFloat("ivf_build_s", ivf_build_s);
            try j.fieldInt("epi_hops", epi_hops);
            try j.fieldBool("epi_hops_adaptive", o.epi_hops_adaptive);
            try j.fieldFloat("task_b_mean_hops", if (ap_hit_idx.items.len > 0) @as(f64, @floatFromInt(task_b_hops_sum)) / @as(f64, @floatFromInt(ap_hit_idx.items.len)) else 0.0);
            if (epi_hops > 1) {
                try j.fieldFloat("task_b_hop2_hit_rate", if (after_probe_ids.items.len > 0) @as(f64, @floatFromInt(task_b_hop2_hits)) / @as(f64, @floatFromInt(after_probe_ids.items.len)) else 0.0);
                try j.fieldFloat("task_b_hop2_precision", if (task_b_hop2_hits > 0) @as(f64, @floatFromInt(task_b_hop2_correct)) / @as(f64, @floatFromInt(task_b_hop2_hits)) else 0.0);
                try j.fieldFloat("task_b_joint2_recall", if (after_probe_ids.items.len > 0) @as(f64, @floatFromInt(task_b_joint2_correct)) / @as(f64, @floatFromInt(after_probe_ids.items.len)) else 0.0);
                if (epi_hops >= 3) {
                    try j.fieldFloat("task_b_hop3_hit_rate", if (after_probe_ids.items.len > 0) @as(f64, @floatFromInt(task_b_hop3_hits)) / @as(f64, @floatFromInt(after_probe_ids.items.len)) else 0.0);
                    try j.fieldFloat("task_b_hop3_precision", if (task_b_hop3_hits > 0) @as(f64, @floatFromInt(task_b_hop3_correct)) / @as(f64, @floatFromInt(task_b_hop3_hits)) else 0.0);
                }
                try j.fieldFloat("task_b_joint_all_recall", if (after_probe_ids.items.len > 0) @as(f64, @floatFromInt(task_b_joint_all_correct)) / @as(f64, @floatFromInt(after_probe_ids.items.len)) else 0.0);
            }
            if (o.epi_keyer) |kp| try j.fieldStr("epi_keyer", kp);
            if (o.epi_mv_keyer) |kp| try j.fieldStr("epi_mv_keyer", kp);
            if (sem_keyer) |*sk| {
                try j.fieldInt("keyer_embed_mode", sk.embed_mode);
                try j.fieldBool("keyer_strip_templates", sk.strip_templates);
            }
            try j.endObject();
        }
        if (addon_moe) |*am| {
            try j.key("addon");
            try j.beginObject();
            try j.fieldInt("experts", am.c.experts);
            try j.fieldInt("rank", am.c.rank);
            try j.fieldInt("n_claimed", am.n_claimed);
            try j.fieldInt("params", am.paramCount());
            try j.endObject();
        }
        if (n_revised_worlds > 0) {
            try j.key("belief_revision");
            try j.beginObject();
            try j.fieldInt("revised_worlds", n_revised_worlds);
            try j.fieldInt("stable_worlds", W_rec - n_revised_worlds);
            try j.key("regimes");
            try j.beginObject();
            for (stats) |st| {
                if (!st.active) continue;
                try j.key(st.name);
                try j.beginObject();
                try j.fieldFloat("new_hits", st.rev.newHits());
                try j.fieldFloat("stale_hits", st.rev.staleHits());
                try j.fieldFloat("override_win_rate", st.rev.winNewRate());
                try j.fieldFloat("stale_win_rate", st.rev.winStaleRate());
                try j.fieldFloat("stable_hits", st.rev.stableHits());
                try j.endObject();
            }
            try j.endObject();
            try j.endObject();
        }
        if (sem_bench_active) {
            const mnames = [10][]const u8{ "content", "embed", "sem_lex", "entity", "ent_sem", "mv_embed", "mv_ent_sem", "z_mv_sem", "rerank", "ctrl" };
            const has_ctrl_ret = (mem_ctrl_opt != null and (mem_ctrl_opt.?.trained_mask & 1) != 0);
            const n_m: usize = if (epi_store != null and epi_store.?.mv_k > 0) (if (has_ctrl_ret) 10 else 9) else 5;
            try j.key("sem_bench");
            try j.beginObject();
            inline for (.{ .{ "literal_cue", sem_lit }, .{ "cross_para", sem_xpara } }) |pair| {
                try j.key(pair[0]);
                try j.beginObject();
                for (mnames[0..n_m], 0..) |mn, k_i| {
                    const st = pair[1][k_i];
                    try j.key(mn);
                    try j.beginObject();
                    try j.fieldInt("rec_n", st.rec_n);
                    try j.fieldFloat("hit_rate", st.hitRate());
                    try j.fieldFloat("precision", st.prec());
                    try j.fieldFloat("exact_recall", st.recallExact());
                    try j.fieldFloat("ctrl_fp_rate", st.fpRate());
                    if (std.mem.eql(u8, pair[0], "cross_para")) {
                        const ms_q: f64 = if (sem_q_n[k_i] > 0) (@as(f64, @floatFromInt(sem_q_ns[k_i])) * 1e-6) / @as(f64, @floatFromInt(sem_q_n[k_i])) else 0.0;
                        try j.fieldFloat("ms_per_query", ms_q);
                    }
                    try j.endObject();
                }
                try j.endObject();
            }
            try j.endObject();
        }
        if (ctrl_eval.active or ctrl_eval.cb_active or mem_ctrl_opt != null) {
            try j.key("mem_controller");
            try j.beginObject();
            if (o.mem_ctrl) |cp| try j.fieldStr("path", cp);
            if (mem_ctrl_opt) |mc| {
                try j.fieldInt("trained_mask", mc.trained_mask);
                try j.fieldFloat("admit_thresh", o.ctrl_admit_thresh orelse mc.cal_admit_thresh);
                try j.fieldFloat("hop_thresh", o.ctrl_hop_thresh orelse mc.cal_hop_thresh);
            }
            if (ctrl_eval.active) {
                try j.key("ctrl");
                try j.beginObject();
                try j.fieldFloat("w_epi", ctrl_eval.mean_w[0]);
                try j.fieldFloat("w_slow_epi", ctrl_eval.mean_w[1]);
                try j.fieldFloat("w_slow", ctrl_eval.mean_w[2]);
                try j.fieldFloat("w_fast", ctrl_eval.mean_w[3]);
                try j.fieldFloat("w_sr", ctrl_eval.mean_w[4]);
                try writeBf1Json(&j, "bf1_all", ctrl_eval.bf1_all);
                try writeBf1Json(&j, "bf1_q1", ctrl_eval.bf1_q[0]);
                try writeBf1Json(&j, "bf1_q2", ctrl_eval.bf1_q[1]);
                try writeBf1Json(&j, "bf1_q3", ctrl_eval.bf1_q[2]);
                try writeBf1Json(&j, "bf1_q4", ctrl_eval.bf1_q[3]);
                try j.endObject();
            }
            if (ctrl_eval.cb_active) {
                try j.key("ctrl_cb");
                try j.beginObject();
                try j.fieldFloat("w_slow", ctrl_eval.cb_mean_w[2]);
                try j.fieldFloat("w_fast", ctrl_eval.cb_mean_w[3]);
                try j.fieldFloat("w_sr", ctrl_eval.cb_mean_w[4]);
                try writeBf1Json(&j, "bf1_all", ctrl_eval.cb_bf1_all);
                try writeBf1Json(&j, "bf1_q1", ctrl_eval.cb_bf1_q[0]);
                try writeBf1Json(&j, "bf1_q2", ctrl_eval.cb_bf1_q[1]);
                try writeBf1Json(&j, "bf1_q3", ctrl_eval.cb_bf1_q[2]);
                try writeBf1Json(&j, "bf1_q4", ctrl_eval.cb_bf1_q[3]);
                try j.endObject();
            }
            try j.endObject();
        }
        if (ef.active) {
            try j.key("cross_domain_forgetting");
            try j.beginObject();
            try j.fieldStr("eval_data", ef.data_dir);
            try j.fieldInt("windows", ef.windows);
            try j.fieldFloat("bpb_before", ef.bpb_before);
            try j.fieldFloat("bpb_after", ef.bpb_after);
            try j.fieldFloat("bpb_delta", ef.bpb_after - ef.bpb_before);
            try j.fieldFloat("ctx_before", ef.ctx_before);
            try j.fieldFloat("ctx_after", ef.ctx_after);
            try j.fieldFloat("ctx_delta", ef.ctx_after - ef.ctx_before);
            try j.fieldFloat("never_before", ef.never_before);
            try j.fieldFloat("never_after", ef.never_after);
            try j.fieldFloat("never_delta", ef.never_after - ef.never_before);
            try j.endObject();
        }
        if (sr_res[0].active or sr_res[1].active) {
            try j.key("self_recall");
            try j.beginObject();
            try j.fieldStr("mode", @tagName(o.self_recall_mode));
            try j.fieldInt("hops", o.self_recall_hops);
            try j.fieldInt("bytes_per_hop", o.self_recall_bytes);
            try j.fieldFloat("blend", o.self_recall_blend);
            try j.fieldFloat("min_lift_bpb", o.self_recall_min_lift);
            try j.key("regimes");
            try j.beginObject();
            for (sr_res) |sr| {
                if (!sr.active) continue;
                try j.key(sr.name);
                try j.beginObject();
                try j.fieldInt("probes_with_cue", sr.probes_with_cue);
                try j.fieldInt("probes_active", sr.probes_active);
                try j.fieldInt("probes_degen", sr.probes_degen);
                try j.fieldInt("probes_lift_rej", sr.probes_lift_rej);
                try j.fieldFloat("mean_mem_lift_bpb", if (sr.mem_lift_n > 0) sr.mem_lift_sum / @as(f64, @floatFromInt(sr.mem_lift_n)) else 0.0);
                try j.fieldFloat("mean_hops", if (sr.probes_with_cue > 0) @as(f64, @floatFromInt(sr.hops_sum)) / @as(f64, @floatFromInt(sr.probes_with_cue)) else 0.0);
                try writeBf1Json(&j, "bf1_mix_all", sr.bf1_mix);
                try writeBf1Json(&j, "bf1_mix_q1", sr.bf1_mix_q[0]);
                try writeBf1Json(&j, "bf1_mix_q2", sr.bf1_mix_q[1]);
                try writeBf1Json(&j, "bf1_mix_q3", sr.bf1_mix_q[2]);
                try writeBf1Json(&j, "bf1_mix_q4", sr.bf1_mix_q[3]);
                try writeBf1Json(&j, "bf1_raw_all", sr.bf1_raw);
                try writeBf1Json(&j, "bf1_raw_q1", sr.bf1_raw_q[0]);
                try writeBf1Json(&j, "bf1_raw_q2", sr.bf1_raw_q[1]);
                try writeBf1Json(&j, "bf1_raw_q3", sr.bf1_raw_q[2]);
                try writeBf1Json(&j, "bf1_raw_q4", sr.bf1_raw_q[3]);
                try j.endObject();
            }
            try j.endObject();
            try j.endObject();
        }
        try j.endObject();
        try fw.interface.flush();
    }

    {
        var sname_buf: [256]u8 = undefined;
        const sname = try std.fmt.bufPrint(&sname_buf, "{s}_samples.txt", .{o.out_name});
        const f = try dir.createFile(io, sname, .{});
        defer f.close(io);
        var wb: [1 << 16]u8 = undefined;
        var fw = f.writer(io, &wb);
        var w = &fw.interface;
        var fmt_buf: [512]u8 = undefined;
        try w.print("# Generative Recall Samples — {s} (cue={d} B, gen={d} B, temp={d:.2})\n\n", .{ o.online_run, o.cue_bytes, o.gen_bytes, o.temp });
        for (0..n_show) |si| {
            const wi = sample_worlds[si];
            const wr = &world_refs[wi];
            try w.print("=== World #{d} (wid={d}, Q{d}, |V(w)|={d}) ===\n", .{ wi, wr.wid, wr.quartile + 1, wr.target_words.count() });
            try w.print("CUE  : {s}\n", .{formatReadable(&fmt_buf, wr.cue)});
            const ref_show = wr.unseen_ref[0..@min(@as(usize, 192), wr.unseen_ref.len)];
            try w.print("TRUTH: {s}\n", .{formatReadable(&fmt_buf, ref_show)});
            for (stats, 0..) |st, ri| {
                if (!st.active or show_gens[si][ri].len == 0) continue;
                var matched: std.ArrayList([]const u8) = .empty;
                const nh = try countWordHits(show_gens[si][ri], &wr.target_words, &matched, arena);
                const lcs = longestCommonSubstr(show_gens[si][ri], wr.unseen_ref, &wr.ref_4grams);
                try w.print("{s:<5} (hits={d}, lcs={d}B): {s}\n", .{ st.name, nh, lcs, formatReadable(&fmt_buf, show_gens[si][ri]) });
                if (matched.items.len > 0) {
                    try w.writeAll("      recalled words: ");
                    for (matched.items, 0..) |mw, k| {
                        if (k > 0) try w.writeAll(", ");
                        try w.writeAll(mw);
                    }
                    try w.writeAll("\n");
                }
            }
            try w.writeAll("\n");
        }
        if (n_sr_samples > 0) {
            try w.print("# N41 Closed-Book Parametric Self-Recall Traces (M=0, 0 B external store, hops={d})\n\n", .{o.self_recall_hops});
            for (0..n_sr_samples) |si| {
                try w.print("=== Self-Recall Sample #{d} ===\n", .{si + 1});
                try w.print("PROBE: {s}\n", .{formatReadable(&fmt_buf, sr_sample_q[si])});
                try w.print("TRACE: {s}\n\n", .{formatReadable(&fmt_buf, sr_sample_trace[si])});
            }
        }
        try w.flush();
    }

    // ---- Console summary table ----
    try log.print("done in {d:.1} s — wrote runs/{s}/{s}.json & {s}_samples.txt\n", .{ secs, o.online_run, o.out_name, o.out_name });
    try log.writeAll("regime  gen_hits(ctrl)  net_rec%   any_hit%(ctrl)  lcs(ctrl)  g4%(ctrl)  | bf1_bpb  top1%   top5%   word_exact%  [Q1..Q4 top1%]\n");
    for (stats) |st| {
        if (!st.active) continue;
        try log.print("{s:<6}  {d:5.2}({d:4.2})      {d:6.2}%   {d:5.1}%({d:4.1}%)   {d:4.1}({d:4.1})  {d:4.1}({d:4.1}) | {d:6.4}   {d:5.2}%  {d:5.2}%  {d:6.2}%      [{d:4.1}/{d:4.1}/{d:4.1}/{d:4.1}]\n", .{
            st.name,
            st.gen_all.wordHits(),
            st.gen_all.wrongWordHits(),
            st.gen_all.netWordRecall() * 100.0,
            st.gen_all.anyHitRate() * 100.0,
            st.gen_all.wrongAnyHitRate() * 100.0,
            st.gen_all.meanLcs(),
            st.gen_all.meanWrongLcs(),
            st.gen_all.meanG4() * 100.0,
            st.gen_all.meanWrongG4() * 100.0,
            st.bf1_all.bpb(),
            st.bf1_all.top1Acc() * 100.0,
            st.bf1_all.top5Acc() * 100.0,
            st.bf1_all.wordExact() * 100.0,
            st.bf1_q[0].top1Acc() * 100.0,
            st.bf1_q[1].top1Acc() * 100.0,
            st.bf1_q[2].top1Acc() * 100.0,
            st.bf1_q[3].top1Acc() * 100.0,
        });
    }
    if (n_revised_worlds > 0) {
        try log.print("Belief revision override ({d} revised worlds, {d} unchanged stable worlds):\n", .{ n_revised_worlds, W_rec - n_revised_worlds });
        try log.writeAll("  regime   new_hits  stale_hits  override_win%  stale_win%  stable_hits\n");
        for (stats) |st| {
            if (!st.active) continue;
            try log.print("  {s:<6}   {d:6.2}    {d:6.2}       {d:5.1}%         {d:5.1}%      {d:6.2}\n", .{
                st.name, st.rev.newHits(), st.rev.staleHits(), st.rev.winNewRate() * 100.0, st.rev.winStaleRate() * 100.0, st.rev.stableHits(),
            });
        }
    }
    if (sem_bench_active) {
        const mnames = [10][]const u8{ "content", "embed", "sem_lex", "entity", "ent_sem", "mv_embed", "mv_ent_sem", "z_mv_sem", "rerank", "ctrl" };
        const has_ctrl_ret = (mem_ctrl_opt != null and (mem_ctrl_opt.?.trained_mask & 1) != 0);
        const n_m: usize = if (epi_store != null and epi_store.?.mv_k > 0) (if (has_ctrl_ret) 10 else 9) else 5;
        if (epi_store) |*es| {
            if (es.ivf_clusters > 0) {
                try log.print("Task D tag-free retrieval benchmark (IVF C={d} P={d}, build={d:.2}s; lit 48B | xpara 96B):\n", .{ es.ivf_clusters, es.ivf_nprobe, ivf_build_s });
            } else {
                try log.writeAll("Task D tag-free retrieval benchmark (literal 48B cue | cross-paragraph unseen 96B probe):\n");
            }
        }
        for (mnames[0..n_m], 0..) |mn, k_i| {
            const sl = sem_lit[k_i];
            const sx = sem_xpara[k_i];
            const ms_q: f64 = if (sem_q_n[k_i] > 0) (@as(f64, @floatFromInt(sem_q_ns[k_i])) * 1e-6) / @as(f64, @floatFromInt(sem_q_n[k_i])) else 0.0;
            try log.print("  {s:<10}: lit hit={d:5.1}% exact={d:5.1}% prec={d:5.1}% fp={d:4.1}%  |  xpara hit={d:5.1}% exact={d:5.1}% prec={d:5.1}% fp={d:4.1}%  ({d:.2} ms/q)\n", .{
                mn,
                sl.hitRate() * 100.0,
                sl.recallExact() * 100.0,
                sl.prec() * 100.0,
                sl.fpRate() * 100.0,
                sx.hitRate() * 100.0,
                sx.recallExact() * 100.0,
                sx.prec() * 100.0,
                sx.fpRate() * 100.0,
                ms_q,
            });
        }
    }
    if (epi_store != null and epi_hops > 1 and after_probe_ids.items.len > 0) {
        const na_f: f64 = @floatFromInt(after_probe_ids.items.len);
        const h1_hit = @as(f64, @floatFromInt(ap_hit_idx.items.len)) / na_f * 100.0;
        const h1_prec = if (ap_hit_idx.items.len > 0) @as(f64, @floatFromInt(task_b_correct)) / @as(f64, @floatFromInt(ap_hit_idx.items.len)) * 100.0 else 0.0;
        const h2_hit = @as(f64, @floatFromInt(task_b_hop2_hits)) / na_f * 100.0;
        const h2_prec = if (task_b_hop2_hits > 0) @as(f64, @floatFromInt(task_b_hop2_correct)) / @as(f64, @floatFromInt(task_b_hop2_hits)) * 100.0 else 0.0;
        const j2_rec = @as(f64, @floatFromInt(task_b_joint2_correct)) / na_f * 100.0;
        const jall_rec = @as(f64, @floatFromInt(task_b_joint_all_correct)) / na_f * 100.0;
        const mean_h = if (ap_hit_idx.items.len > 0) @as(f64, @floatFromInt(task_b_hops_sum)) / @as(f64, @floatFromInt(ap_hit_idx.items.len)) else 0.0;
        if (epi_hops >= 3) {
            const h3_hit = @as(f64, @floatFromInt(task_b_hop3_hits)) / na_f * 100.0;
            const h3_prec = if (task_b_hop3_hits > 0) @as(f64, @floatFromInt(task_b_hop3_correct)) / @as(f64, @floatFromInt(task_b_hop3_hits)) * 100.0 else 0.0;
            try log.print("Multi-hop Task B ({d} hops{s}, mean={d:.2}, {d} probes): hop1 hit={d:.1}% prec={d:.1}% | hop2 hit={d:.1}% prec={d:.1}% | hop3 hit={d:.1}% prec={d:.1}% | joint_all={d:.1}%\n", .{
                epi_hops, if (o.epi_hops_adaptive) " adaptive" else "", mean_h, after_probe_ids.items.len, h1_hit, h1_prec, h2_hit, h2_prec, h3_hit, h3_prec, jall_rec,
            });
        } else {
            try log.print("Multi-hop Task B ({d} hops{s}, mean={d:.2}, {d} probes): hop1 hit={d:.1}% prec={d:.1}% | hop2 hit={d:.1}% prec={d:.1}% | joint2_exact={d:.1}%\n", .{
                epi_hops, if (o.epi_hops_adaptive) " adaptive" else "", mean_h, after_probe_ids.items.len, h1_hit, h1_prec, h2_hit, h2_prec, j2_rec,
            });
        }
    }
    if (ef.active) {
        try log.print("cross-domain forgetting ({s}, {d} val windows, M=0): all {d:.4} -> {d:.4} (delta {d:.4}), ctx {d:.4} -> {d:.4} (delta {d:.4}), never {d:.4} -> {d:.4} (delta {d:.4})\n", .{
            ef.data_dir, ef.windows, ef.bpb_before, ef.bpb_after, ef.bpb_after - ef.bpb_before, ef.ctx_before, ef.ctx_after, ef.ctx_after - ef.ctx_before, ef.never_before, ef.never_after, ef.never_after - ef.never_before,
        });
    }
    if (sr_res[0].active or sr_res[1].active) {
        try log.print("Test-time parametric self-recall (mode={s}, hops={d}, {d} B/hop, blend={d:.2}, min_lift={d:.2} bpb, 0 B external store):\n", .{ @tagName(o.self_recall_mode), o.self_recall_hops, o.self_recall_bytes, o.self_recall_blend, o.self_recall_min_lift });
        for (sr_res) |sr| {
            if (!sr.active) continue;
            const mh = if (sr.probes_with_cue > 0) @as(f64, @floatFromInt(sr.hops_sum)) / @as(f64, @floatFromInt(sr.probes_with_cue)) else 0.0;
            const ml = if (sr.mem_lift_n > 0) sr.mem_lift_sum / @as(f64, @floatFromInt(sr.mem_lift_n)) else 0.0;
            try log.print("  {s:<7} (active={d}/{d}, degen={d}, lift_rej={d}, lift={d:.2}bpb, hops={d:.2}): mix bf1={d:6.4} top1={d:5.2}% EM={d:6.2}% [{d:4.1}/{d:4.1}/{d:4.1}/{d:4.1}] | raw bf1={d:6.4} EM={d:6.2}%\n", .{
                sr.name,
                sr.probes_active,
                sr.probes_with_cue,
                sr.probes_degen,
                sr.probes_lift_rej,
                ml,
                mh,
                sr.bf1_mix.bpb(),
                sr.bf1_mix.top1Acc() * 100.0,
                sr.bf1_mix.wordExact() * 100.0,
                sr.bf1_mix_q[0].top1Acc() * 100.0,
                sr.bf1_mix_q[1].top1Acc() * 100.0,
                sr.bf1_mix_q[2].top1Acc() * 100.0,
                sr.bf1_mix_q[3].top1Acc() * 100.0,
                sr.bf1_raw.bpb(),
                sr.bf1_raw.wordExact() * 100.0,
            });
        }
    }
    if (ctrl_eval.active or ctrl_eval.cb_active) {
        try log.writeAll("Unified Learned Memory Controller (N43 3-timescale blend):\n");
        if (ctrl_eval.active) {
            try log.print("  ctrl    (w=[epi:{d:.2} sepi:{d:.2} slow:{d:.2} fast:{d:.2} sr:{d:.2}]): bf1={d:6.4} top1={d:5.2}% EM={d:6.2}% [{d:4.1}/{d:4.1}/{d:4.1}/{d:4.1}]\n", .{
                ctrl_eval.mean_w[0],
                ctrl_eval.mean_w[1],
                ctrl_eval.mean_w[2],
                ctrl_eval.mean_w[3],
                ctrl_eval.mean_w[4],
                ctrl_eval.bf1_all.bpb(),
                ctrl_eval.bf1_all.top1Acc() * 100.0,
                ctrl_eval.bf1_all.wordExact() * 100.0,
                ctrl_eval.bf1_q[0].top1Acc() * 100.0,
                ctrl_eval.bf1_q[1].top1Acc() * 100.0,
                ctrl_eval.bf1_q[2].top1Acc() * 100.0,
                ctrl_eval.bf1_q[3].top1Acc() * 100.0,
            });
        }
        if (ctrl_eval.cb_active) {
            try log.print("  ctrl_cb (w=[slow:{d:.2} fast:{d:.2} sr:{d:.2}], 0 B external):   bf1={d:6.4} top1={d:5.2}% EM={d:6.2}% [{d:4.1}/{d:4.1}/{d:4.1}/{d:4.1}]\n", .{
                ctrl_eval.cb_mean_w[2],
                ctrl_eval.cb_mean_w[3],
                ctrl_eval.cb_mean_w[4],
                ctrl_eval.cb_bf1_all.bpb(),
                ctrl_eval.cb_bf1_all.top1Acc() * 100.0,
                ctrl_eval.cb_bf1_all.wordExact() * 100.0,
                ctrl_eval.cb_bf1_q[0].top1Acc() * 100.0,
                ctrl_eval.cb_bf1_q[1].top1Acc() * 100.0,
                ctrl_eval.cb_bf1_q[2].top1Acc() * 100.0,
                ctrl_eval.cb_bf1_q[3].top1Acc() * 100.0,
            });
        }
    }
    try log.flush();
}

fn writeGenJson(j: *Json, name: []const u8, a: GenAgg) !void {
    try j.key(name);
    try j.beginObject();
    try j.fieldInt("n", a.n);
    try j.fieldFloat("word_hits", a.wordHits());
    try j.fieldFloat("wrong_word_hits", a.wrongWordHits());
    try j.fieldFloat("word_recall", a.wordRecall());
    try j.fieldFloat("wrong_word_recall", a.wrongWordRecall());
    try j.fieldFloat("net_word_recall", a.netWordRecall());
    try j.fieldFloat("any_hit_rate", a.anyHitRate());
    try j.fieldFloat("wrong_any_hit_rate", a.wrongAnyHitRate());
    try j.fieldFloat("lcs_bytes", a.meanLcs());
    try j.fieldFloat("wrong_lcs_bytes", a.meanWrongLcs());
    try j.fieldFloat("gram4_prec", a.meanG4());
    try j.fieldFloat("wrong_gram4_prec", a.meanWrongG4());
    try j.endObject();
}

fn writeBf1Json(j: *Json, name: []const u8, a: Bf1Agg) !void {
    try j.key(name);
    try j.beginObject();
    try j.fieldInt("bytes", a.bytes);
    try j.fieldFloat("bpb", a.bpb());
    try j.fieldFloat("top1", a.top1Acc());
    try j.fieldFloat("top5", a.top5Acc());
    try j.fieldInt("words_total", a.words_total);
    try j.fieldFloat("word_exact", a.wordExact());
    try j.endObject();
}

test "recall word extraction, distinctive matching, LCS, and 4-gram scoring" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tgt = std.StringHashMap(void).init(arena);
    try extractWords(arena, "Quantum entanglement in Perovskite superconductors produces Majorana fermions.", 5, &tgt);
    try std.testing.expect(tgt.contains("perovskite"));
    try std.testing.expect(tgt.contains("majorana"));
    try std.testing.expect(!tgt.contains("in"));

    const gen = "The experiment observed Perovskite crystals hosting majorana modes and perovskite films.";
    const hits = try countWordHits(gen, &tgt, null, null);
    try std.testing.expectEqual(@as(usize, 2), hits); // deduplicated: perovskite + majorana

    const ref = "We study Perovskite crystals hosting majorana modes at low temperature.";
    var g4 = std.AutoHashMap(u32, void).init(arena);
    for (0..ref.len - 3) |i| try g4.put(pack4(ref[i..][0..4]), {});
    const lcs = longestCommonSubstr(gen, ref, &g4);
    try std.testing.expect(lcs >= 30);
    const p4 = gram4Precision(gen, &g4);
    try std.testing.expect(p4 > 0.3);
}

test "recall N41: strictly causal cue extraction, multi-hop entity chaining, repetition filter, and Bayesian mixture" {
    var cues: [2][96]u8 = undefined;
    var lens: [2]usize = undefined;

    // 1. Titled probe (SQuAD / Ripple-3)
    const p_ttl = "Title: Alderbrook Institute\nQuestion: In which country is the university of the director?\nAnswer: ";
    const n1 = extractProbeCues(p_ttl, &cues, &lens);
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqualStrings("Alderbrook Institute", cues[0][0..lens[0]]);

    // 2. Title-free comparison HotpotQA probe
    const p_hp = "Question: Which magazine was started first Arthur's Magazine or First for Women?\nAnswer: ";
    const n2 = extractProbeCues(p_hp, &cues, &lens);
    try std.testing.expectEqual(@as(usize, 2), n2);
    const c0 = cues[0][0..lens[0]];
    const c1 = cues[1][0..lens[1]];
    try std.testing.expect(std.mem.eql(u8, c0, "Arthur's Magazine") or std.mem.eql(u8, c1, "Arthur's Magazine"));
    try std.testing.expect(std.mem.eql(u8, c0, "First for Women") or std.mem.eql(u8, c1, "First for Women"));

    // 3. Hop-2 entity extraction skips boilerplate, visited cues, AND never crosses sentence periods (`New York. It` bug)
    var next_e: [96]u8 = undefined;
    const hop1_txt = "Official Record: Alderbrook Institute is directed by Dr. Marcus Thorne, a renowned scientist.";
    const vis = [_][]const u8{"Alderbrook Institute"};
    const nlen = extractNextHopEntity(hop1_txt, &vis, &next_e).?;
    try std.testing.expectEqualStrings("Dr. Marcus Thorne", next_e[0..nlen]);

    const period_txt = "It is a public institution in Alderbrook, New York. It is located in the valley.";
    try std.testing.expectEqual(@as(?usize, null), extractNextHopEntity(period_txt, &vis, &next_e));

    // SQuAD `(Part N)` stripped from titled cue
    const sq_ttl = "Title: Protestantism (Part 9)\nQuestion: Who wrote the theses?\nAnswer: ";
    const n_sq = extractProbeCues(sq_ttl, &cues, &lens);
    try std.testing.expectEqual(@as(usize, 1), n_sq);
    try std.testing.expectEqualStrings("Protestantism", cues[0][0..lens[0]]);

    // 4. Degenerate repetition filter
    try std.testing.expect(isDegenerateRecall("based in the city of La Plata, in the city of La Plata, in the city of La Plata."));
    try std.testing.expect(!isDegenerateRecall("Dato Lee Chong Wei is a Malaysian professional badminton player ranked first worldwide."));

    // 5. Bayesian mixture lifts recalled target sharply without catastrophic blowup on misses
    var lp: [256]f32 = @splat(0.0);
    var ls: [256]f32 = @splat(0.0);
    lp['A'] = 2.0; // plain prefers wrong byte 'A'
    lp['P'] = -2.0; // plain assigns tiny prob to true byte 'P'
    ls['P'] = 8.0; // self-recall nails true byte 'P'!
    const plain_only = scoreMixtureBf1Row(&lp, &ls, 0.0, 'P');
    const mixed = scoreMixtureBf1Row(&lp, &ls, 0.5, 'P');
    try std.testing.expect(!plain_only.is_top1);
    try std.testing.expect(mixed.is_top1);
    try std.testing.expect(mixed.bits < plain_only.bits - 4.0);
}

test "recall N42: rationale prompt extraction is strictly causal and tag-free" {
    var out: [256]u8 = undefined;
    const doc_qa = "#000123\nTitle: Alderbrook Institute\nQuestion: Where did the director study?\nAnswer: University of Graz\n";
    const bf1 = std.mem.indexOf(u8, doc_qa, "University").?;
    const n1 = extractTagFreeQuestionPrompt(doc_qa, bf1, &out).?;
    try std.testing.expectEqualStrings("#000000\nQuestion: Where did the director study?\nRecall: ", out[0..n1]);

    // Strictly causal: answer bytes never appear in prompt
    try std.testing.expect(std.mem.indexOf(u8, out[0..n1], "Graz") == null);

    // Non-QA prose returns null
    const doc_prose = "#000123\nTitle: Alderbrook Institute\nAlderbrook Institute is a research center in Vienna.";
    try std.testing.expectEqual(@as(?usize, null), extractTagFreeQuestionPrompt(doc_prose, doc_prose.len, &out));
}
