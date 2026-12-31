//! Online-learning driver for WorldStream evaluation streams (persistent-learning plan v0.1,
//! Section 5.1 baselines, experiments L2 and L3).
//!
//! A meta-trained flat run (`train` on a WorldStream package) reads one evaluation stream
//! once, in order:
//!
//! - **Prequential scoring.** Document i is scored in the window [document i-1, document i]
//!   *before* the learner updates on it (document 0: the window [0, 1], scored on the first
//!   half). The code lengths of later documents give plasticity Π, and in-stream adaptation.
//! - **Update** (method): `frozen` (no update; the η = 0 reference), `ogd` (B0: `--steps-per-doc`
//!   AdamW steps on the current window, loss on document i only, constant learning rate), or
//!   `replay` (B2: as ogd, plus `--replay-batch` windows of two documents drawn from a reservoir
//!   buffer of `--replay-docs` stream documents, loss on both halves), or `retrieve` (document
//!   retrieval, no update: a buffer of `--replay-docs` stream documents, the last ones or the
//!   introductions of the most recently used worlds (`--retrieve-policy fifo|intros`); a document
//!   is read with the oldest stored document of the same tag as its prefix, in prequential
//!   scoring and in the `after` probes; the introduction while it is still stored).
//! - **Events** (`events_<schedule>.csv`): after stream document `after_doc` the probes are
//!   scored without updating. A checkpoint scores every probe of the worlds introduced so far and
//!   all control probes; a delay or pre event the probes of its episodic world and the controls'
//!   never probes. All probes are also scored once before the stream (the meta-trained weights).
//!   Probe results are cached while the weights do not change.
//! - **Metrics**: η(d) paired and drift-corrected (etaPaired; the v0.1 unpaired form is kept for
//!   comparison), retention η and drift-corrected forgetting F of the recurring worlds, the
//!   change of Δctx (damage to the use of the context) and of the controls' Δnever (drift).
//!
//! Every Δ is model minus exact bits per byte over the body bytes of a test document (classes
//! body_shared, body_first, body_recur), byte-weighted over the probes of a set.
//!
//! Training context (`--train-context`): the first half of the training window is the previous
//! stream document, the same world's previous document, or per document either one (`mixed`,
//! same world with probability `--ctx-prob`, as in meta-training).
//!
//! Outputs in runs/<out>/: stream.csv (prequential bits per document and class), probes.csv
//! (per event and probe), summary.json (η(d), forgetting, plasticity, costs), log.txt.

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
const train = @import("train.zig");
const perf = @import("../core/perf.zig");
const Json = @import("../core/json.zig").Writer;
const Rng = @import("../core/rng.zig").Rng;
const ws = @import("../synth/worldstream.zig");
const doclex = @import("../synth/doclex.zig");
const Config = cfgmod.Config;

pub const Method = enum { frozen, ogd, replay, retrieve, fastmem, consolidate };

/// Which slow parameters N5/N7 consolidation updates (FastMem parameters are always frozen).
pub const ConsolidateScope = enum {
    /// All slow Transformer weights (emb, all blocks, gf, wout); FastMem projections stay frozen.
    all,
    /// Only layers strictly above FastMem (stack_hi/main_hi, dec, gf, wout): zero shift into FastMem.
    upper,
    /// Only FFN weights (g2, w1, w2) strictly above FastMem (`main_hi` + `dec` in B-det; `stack_hi` in Flat).
    /// Freezes all attention projections, lower layers, router, FastMem, gf, and wout.
    upper_ffn,
    /// Only chunk-level FFN weights (g2, w1, w2) in `main_hi` strictly above FastMem (B-det);
    /// also freezes the byte-level decoder `dec`, `gf`, and `wout`.
    main_ffn,
    /// Only routed SlowMoE expert weights (`w1`, `w2`) in `main_hi` (B-det); freezes 100% of
    /// the shared dense backbone (including shared FFNs, attention, FastMem, dec) and MoE routers.
    main_moe,
    /// N22: only the zero-initialized prototype-routed additive LoRA-MoE domain bank (`AddonMoE`);
    /// keeps 100% of pretrained `θ_0` (including dense backbone and SlowMoE) frozen.
    addon_only,
};

/// How FastMem state M is released after a consolidation cycle (plan Section 5.3 step 3).
pub const ReleaseMode = enum {
    /// Keep M untouched (isolates slow-weight consolidation on top of M).
    none,
    /// Scale entire M by `release_decay` (0.0 = full clear after consolidation).
    uniform,
    /// Per-bank selective release: scale bank h by `1 - (1 - release_decay) * r_h`, where
    /// `r_h = clamp(1 - KL_after_h / KL_before_h, 0, 1)` measures slow-weight absorption.
    selective,
    /// N12 live-doc-only selective release: restricts per-bank absorption measurement strictly
    /// to the consolidated live-document slices (never random BOS dreams), using CE loss drop
    /// when `distill_alpha > 0` or KL drop when `distill_alpha == 0` so untouched episodic banks
    /// stay at `keep = 1.0`.
    selective_cur,
};

/// Source of consolidation replay sequences.
pub const ReplayMode = enum {
    /// Pure generative replay from f(·; θ, M) prompted with seen world tags/cues (zero raw docs stored).
    gen,
    /// Generative replay plus the current stream document in slot 0 (still zero extra persistent raw docs).
    gen_cur,
    /// Current stream document only (pure live-doc distillation, zero generative rollouts, zero stored past docs).
    cur,
    /// N9 true unconditional/contrastive dreaming from BOS (zero stored raw docs, zero stored cues or tags).
    dream,
    /// N9 live current document in slot 0 + pure zero-storage dreaming from BOS in remaining slots.
    dream_cur,
};

/// Reference distribution for N9 contrastive / memory-guided dreaming (`--dream-ref`).
pub const DreamRef = enum {
    /// Pure hippocampal differential: p_act = f(θ, M) vs p_ref = f(θ, 0).
    slow,
    /// Unified hippocampal + neocortical differential: p_act = f(θ, M) vs p_ref = f(θ_0, 0).
    init,
    /// Biphasic sleep: half NREM hippocampal (f(θ, M) vs f(θ, 0)) + half REM neocortical (f(θ, 0) vs f(θ_0, 0)).
    mix,
};

pub const max_cue_bytes: usize = 64;

const SeenWorld = struct {
    tag: u32,
    count: u32,
    last_doc: u32,
    cue_len: u8 = ws.tag_len,
    cue: [max_cue_bytes]u8 = @splat(0),
};

fn isHeaderSep(b: u8) bool {
    return b == doclex.sep_variant or b == doclex.sep_slot or b == doclex.sep_motif or b == doclex.header_end;
}

fn sampleLogits(logits: []const f32, temp: f32, no_sep: bool, rng: *Rng) u8 {
    if (temp <= 1e-4) {
        var best: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (logits, 0..) |x, i| {
            if (no_sep and isHeaderSep(@intCast(i))) continue;
            if (x > best_v) {
                best_v = x;
                best = i;
            }
        }
        return @intCast(best);
    }
    const inv_t: f64 = 1.0 / @as(f64, temp);
    var m: f64 = -std.math.inf(f64);
    for (logits, 0..) |x, i| {
        if (no_sep and isHeaderSep(@intCast(i))) continue;
        m = @max(m, @as(f64, x) * inv_t);
    }
    var probs: [256]f64 = @splat(0);
    var s: f64 = 0;
    for (logits, 0..) |x, i| {
        if (no_sep and isHeaderSep(@intCast(i))) continue;
        const p = @exp(@as(f64, x) * inv_t - m);
        probs[i] = p;
        s += p;
    }
    var u = rng.uniform() * s;
    for (probs, 0..) |p, i| {
        u -= p;
        if (u <= 0) return @intCast(i);
    }
    return 'a';
}

/// Plausibility-masked contrastive / PMI-tilted byte sampling for N9 dreaming:
///   score(v) = log p_act(v) + cfg * (log p_act(v) - log p_ref(v))
/// restricted to plausible bytes with log p_act(v) >= max_u log p_act(u) + log(0.01).
/// Reduces identically to `sampleLogits(act_logits, temp, no_sep, rng)` when `cfg <= 0`.
fn sampleContrastive(act_logits: []const f32, ref_logits: []const f32, cfg: f32, temp: f32, no_sep: bool, rng: *Rng) u8 {
    if (cfg <= 0.0) return sampleLogits(act_logits, temp, no_sep, rng);
    var ma: f64 = -std.math.inf(f64);
    var mr: f64 = -std.math.inf(f64);
    for (act_logits, ref_logits, 0..) |xa, xr, i| {
        if (no_sep and isHeaderSep(@intCast(i))) continue;
        ma = @max(ma, @as(f64, xa));
        mr = @max(mr, @as(f64, xr));
    }
    var sa: f64 = 0;
    var sr: f64 = 0;
    for (act_logits, ref_logits, 0..) |xa, xr, i| {
        if (no_sep and isHeaderSep(@intCast(i))) continue;
        sa += @exp(@as(f64, xa) - ma);
        sr += @exp(@as(f64, xr) - mr);
    }
    const lza = ma + @log(sa);
    const lzr = mr + @log(sr);
    const plaus_floor = (ma - lza) + @log(@as(f64, 0.01));
    const cfg_d: f64 = cfg;

    var scores: [256]f64 = @splat(-std.math.inf(f64));
    var ms: f64 = -std.math.inf(f64);
    var best: usize = 0;
    for (act_logits, ref_logits, 0..) |xa, xr, i| {
        if (no_sep and isHeaderSep(@intCast(i))) continue;
        const lpa = @as(f64, xa) - lza;
        if (lpa < plaus_floor) continue;
        const lpr = @as(f64, xr) - lzr;
        const sc = lpa + cfg_d * (lpa - lpr);
        scores[i] = sc;
        if (sc > ms) {
            ms = sc;
            best = i;
        }
    }
    if (temp <= 1e-4) return @intCast(best);
    const inv_t: f64 = 1.0 / @as(f64, temp);
    var probs: [256]f64 = @splat(0);
    var s: f64 = 0;
    for (scores, 0..) |sc, i| {
        if (sc == -std.math.inf(f64)) continue;
        const p = @exp((sc - ms) * inv_t);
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

test "online sampleContrastive: boosts memory-elevated token and masks implausible noise" {
    var act: [256]f32 = @splat(-20.0);
    var ref: [256]f32 = @splat(-20.0);
    // Token 'A' (65) is base leader; token 'B' (66) is plausible and boosted by FastMem;
    // token 'G' (71) is implausible (< 0.01 * max_p) with tiny ref logit (must be masked out).
    act['A'] = 0.0;
    ref['A'] = 0.0;
    act['B'] = -1.5; // exp(-1.5) = 0.223 >= 0.01 -> plausible
    ref['B'] = -5.0; // delta = +3.5 nats -> huge contrastive lift
    act['G'] = -8.0; // exp(-8.0) = 0.00033 < 0.01 -> implausible!
    ref['G'] = -40.0; // delta = +32 nats if unmasked!
    var rng = Rng.init(42);
    // Greedy (temp=0): at cfg=0 picks 'A'; at cfg=2 picks 'B' (never 'G').
    try std.testing.expectEqual(@as(u8, 'A'), sampleContrastive(&act, &ref, 0.0, 0.0, false, &rng));
    try std.testing.expectEqual(@as(u8, 'B'), sampleContrastive(&act, &ref, 2.0, 0.0, false, &rng));
    // Stochastic sampling at cfg=2: 'G' must never be sampled in 200 draws, and 'B' dominates 'A'.
    var nb_hits: usize = 0;
    for (0..200) |_| {
        const b = sampleContrastive(&act, &ref, 2.0, 1.0, false, &rng);
        try std.testing.expect(b != 'G');
        if (b == 'B') nb_hits += 1;
    }
    try std.testing.expect(nb_hits > 170);
}

/// Fill `n_slices` evenly spaced `L_rep`-byte live-document slices into `rep_bytes[0 .. n_slices * L_rep]`,
/// each prefixed with `cue_prefix` (default: the document's 8-byte `#tag\n`; or up to `48 B` `#tag\n<Title>`
/// under N18 `--cur-title-cue` so every slice binds facts directly to the world's title cue).
/// When `cue_prefix.len == ws.tag_len` and `n_slices == 1`, matches N5–N17 byte-for-byte.
fn fillCurSlices(cur_doc_bytes: []const u8, cur_is_intro: bool, cue_prefix: []const u8, L_rep: usize, n_slices: usize, is_dream: bool, rep_bytes: []u8, rep_prompt_lens: []usize) void {
    const plen_cue = @min(cue_prefix.len, L_rep - 1);
    const body_need = L_rep - plen_cue;
    var body0: usize = if (cur_is_intro and plen_cue > ws.tag_len) plen_cue else ws.tag_len;
    if (cur_is_intro and plen_cue == ws.tag_len) {
        if (std.mem.indexOfScalarPos(u8, cur_doc_bytes, ws.tag_len, doclex.header_end)) |hend| {
            if (hend + 1 + body_need <= cur_doc_bytes.len) body0 = hend + 1;
        }
    }
    const avail = cur_doc_bytes.len -| body0;
    const max_off = if (avail > body_need) avail - body_need else 0;
    const p_len: usize = if (plen_cue > ws.tag_len) plen_cue else (if (is_dream) 0 else ws.tag_len);
    for (0..n_slices) |s| {
        const dst = rep_bytes[s * L_rep ..][0..L_rep];
        const off = if (n_slices <= 1 or max_off == 0)
            body0
        else
            body0 + (s * max_off) / (n_slices - 1);
        if (s == 0 and cur_is_intro and L_rep <= cur_doc_bytes.len and off == plen_cue) {
            @memcpy(dst, cur_doc_bytes[0..L_rep]);
        } else if (off == ws.tag_len and plen_cue == ws.tag_len and L_rep <= cur_doc_bytes.len) {
            @memcpy(dst, cur_doc_bytes[0..L_rep]);
        } else {
            @memcpy(dst[0..plen_cue], cue_prefix[0..plen_cue]);
            @memcpy(dst[plen_cue..L_rep], cur_doc_bytes[off..][0..body_need]);
        }
        rep_prompt_lens[s] = p_len;
    }
}

/// N37 sleep-time bridge-dreaming slice synthesizer: binds `src_doc`'s `#tag\nTitle: ...` cue directly
/// to its tag-free forward-linked bridge episode `bridge1` (and optional 3-hop `bridge2`) inside an
/// exact `L_rep`-byte window so `SlowMoE`'s source-world experts consolidate multi-hop facts (or unlearn
/// stale multi-hop chains on belief revision). Returns the prompt length (end of `src_doc`'s header cue).
fn fillBridgeSlice(src_doc: []const u8, bridge1: []const u8, bridge2: ?[]const u8, L_rep: usize, dst: []u8) usize {
    @memset(dst[0..L_rep], ' ');
    var pos: usize = 0;
    // Copy `#tag\n` + first line (`Title: <A>\n`) of `src_doc`
    const max_head: usize = @max(ws.tag_len, @min(src_doc.len, L_rep / 3));
    var head_end: usize = @min(ws.tag_len, src_doc.len);
    if (head_end < max_head) {
        if (std.mem.indexOfScalarPos(u8, src_doc[0..max_head], head_end, '\n')) |nl| {
            head_end = nl + 1;
        } else {
            head_end = max_head;
        }
    }
    const hc = @min(head_end, L_rep -| 2);
    @memcpy(dst[0..hc], src_doc[0..hc]);
    pos = hc;
    if (pos > 0 and dst[pos - 1] != '\n' and pos < L_rep) {
        dst[pos] = '\n';
        pos += 1;
    }
    const prompt_len = pos;

    const b1_body = if (bridge1.len > ws.tag_len) bridge1[ws.tag_len..] else bridge1;
    if (bridge2) |b2| {
        // 3-hop bridge: append `bridge1` title line + `bridge2` body, then any remaining `bridge1` body
        const b1_max: usize = @min(b1_body.len, (L_rep -| pos) / 3);
        const b1_line_end: usize = if (std.mem.indexOfScalar(u8, b1_body[0..b1_max], '\n')) |nl| nl + 1 else b1_max;
        const c1 = @min(b1_line_end, L_rep -| pos);
        @memcpy(dst[pos .. pos + c1], b1_body[0..c1]);
        pos += c1;
        if (pos > prompt_len and dst[pos - 1] != '\n' and pos < L_rep) {
            dst[pos] = '\n';
            pos += 1;
        }
        const b2_body = if (b2.len > ws.tag_len) b2[ws.tag_len..] else b2;
        const c2 = @min(b2_body.len, L_rep -| pos);
        @memcpy(dst[pos .. pos + c2], b2_body[0..c2]);
        pos += c2;
        if (pos < L_rep and b1_line_end < b1_body.len) {
            if (dst[pos - 1] != '\n') {
                dst[pos] = '\n';
                pos += 1;
            }
            const rem = @min(b1_body.len - b1_line_end, L_rep -| pos);
            @memcpy(dst[pos .. pos + rem], b1_body[b1_line_end .. b1_line_end + rem]);
        }
    } else {
        const c1 = @min(b1_body.len, L_rep -| pos);
        @memcpy(dst[pos .. pos + c1], b1_body[0..c1]);
    }
    return prompt_len;
}

/// Compute per-bank FastMem retention scales for selective release from `n_slots` replay slots.
/// For each bank `g`, `ratio_g = clamp(1 - after[g] / before[g], 0, 1)` and
/// `scales_out[g] = 1 - (1 - release_decay) * ratio_g`. Untouched banks stay at `1.0`.
/// Returns the mean bank keep across `0..G_b`.
fn computeSelectiveBankScales(
    G_b: usize,
    topk_u: usize,
    n_slots: usize,
    L_rep: usize,
    prompt_lens: []const usize,
    tok_banks: []const i32,
    tok_weights: []const f32,
    loss_before: []const f32,
    loss_after: []const f32,
    release_decay: f32,
    scales_out: []f32,
) f64 {
    var kb: [256]f64 = @splat(0);
    var ka: [256]f64 = @splat(0);
    var wh: [256]f64 = @splat(0);
    for (0..n_slots) |r| for (prompt_lens[r]..L_rep) |t| {
        const tok = r * L_rep + t;
        const bef: f64 = loss_before[tok];
        const aft: f64 = loss_after[tok];
        for (0..topk_u) |a| {
            const g_raw = tok_banks[tok * topk_u + a];
            if (g_raw < 0) continue;
            const g_id: usize = @intCast(g_raw);
            if (g_id >= G_b) continue;
            const w_a: f64 = tok_weights[tok * topk_u + a];
            kb[g_id] += w_a * bef;
            ka[g_id] += w_a * aft;
            wh[g_id] += w_a;
        }
    };
    var mean_keep: f64 = 0;
    for (0..G_b) |g_id| {
        var keep: f64 = 1.0;
        if (wh[g_id] > 0 and kb[g_id] > 1e-6) {
            const ratio = std.math.clamp(1.0 - ka[g_id] / kb[g_id], 0.0, 1.0);
            keep = 1.0 - (1.0 - @as(f64, release_decay)) * ratio;
        }
        scales_out[g_id] = @floatCast(keep);
        mean_keep += keep;
    }
    return mean_keep / @as(f64, @floatFromInt(G_b));
}

test "online fillCurSlices: tags preserved and non-overlapping evenly spaced slices" {
    var doc: [64]u8 = undefined;
    @memcpy(doc[0..8], "#123456\n");
    for (8..64) |i| doc[i] = @intCast('a' + ((i - 8) % 26));
    var rep: [3 * 16]u8 = @splat(0);
    var plens: [3]usize = @splat(99);
    fillCurSlices(&doc, false, doc[0..8], 16, 3, true, &rep, &plens);
    // All 3 slices begin with #123456\n and prompt_len == 0 in dream mode.
    for (0..3) |s| {
        try std.testing.expectEqualStrings("#123456\n", rep[s * 16 ..][0..8]);
        try std.testing.expectEqual(@as(usize, 0), plens[s]);
    }
    // Slice 0 starts at offset 8, slice 1 at midpoint 32, slice 2 at end 56.
    try std.testing.expectEqualSlices(u8, doc[8..16], rep[8..16]);
    try std.testing.expectEqualSlices(u8, doc[32..40], rep[16 + 8 .. 32]);
    try std.testing.expectEqualSlices(u8, doc[56..64], rep[32 + 8 .. 48]);

    // N18 title-cue mode: 12-byte cue prefixed to every slice, prompt_len == 12.
    const cue = "#123456\nTtl\n";
    var rep2: [3 * 20]u8 = @splat(0);
    fillCurSlices(&doc, false, cue, 20, 3, true, &rep2, &plens);
    for (0..3) |s| {
        try std.testing.expectEqualStrings(cue, rep2[s * 20 ..][0..12]);
        try std.testing.expectEqual(@as(usize, 12), plens[s]);
    }
    try std.testing.expectEqualSlices(u8, doc[8..16], rep2[12..20]);
    try std.testing.expectEqualSlices(u8, doc[56..64], rep2[40 + 12 .. 60]);
}

test "online fillBridgeSlice: stitches 2-hop and 3-hop bridge sequences under source tag and title" {
    const src = "#100001\nTitle: Alderbrook Institute\nOfficial Record: directed by Dr. Marcus Thorne.";
    const b1 = "#200002\nTitle: Dr. Marcus Thorne\nBiographical Record: doctorate at University of Coimbra.";
    const b2 = "#300002\nTitle: University of Coimbra\nUniversity Archive: located in Portugal, Chancellor Mateo Ferreira.";

    var buf2: [160]u8 = undefined;
    const p2 = fillBridgeSlice(src, b1, null, 160, &buf2);
    try std.testing.expectEqualStrings("#100001\nTitle: Alderbrook Institute\n", buf2[0..p2]);
    try std.testing.expect(std.mem.indexOf(u8, buf2[p2..], "Dr. Marcus Thorne") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf2[p2..], "University of Coimbra") != null);

    var buf3: [224]u8 = undefined;
    const p3 = fillBridgeSlice(src, b1, b2, 224, &buf3);
    try std.testing.expectEqualStrings("#100001\nTitle: Alderbrook Institute\n", buf3[0..p3]);
    try std.testing.expect(std.mem.indexOf(u8, buf3[p3..], "Title: Dr. Marcus Thorne\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf3[p3..], "Mateo Ferreira") != null);
}

test "online computeSelectiveBankScales: decays only absorbed live-doc banks and preserves untouched banks" {
    // 4 banks, topk=1, 2 slots of len 2: slot 0 (live doc) touches bank 0 (50% loss drop) and bank 1 (no drop);
    // slot 1 (dream) touches bank 2 (90% loss drop) and must be ignored when n_slots == 1.
    const plens = [_]usize{ 0, 0 };
    const banks = [_]i32{ 0, 1, 2, 2 };
    const weights = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const bef = [_]f32{ 2.0, 2.0, 1.0, 1.0 };
    const aft = [_]f32{ 1.0, 2.4, 0.1, 0.1 };
    var scales: [4]f32 = @splat(0);
    const mean_cur = computeSelectiveBankScales(4, 1, 1, 2, &plens, &banks, &weights, &bef, &aft, 0.5, &scales);
    // Bank 0: ratio = 0.5 -> keep = 1 - 0.5*0.5 = 0.75; banks 1, 2, 3 stay at 1.0.
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), scales[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), scales[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), scales[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), scales[3], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9375), mean_cur, 1e-6);
}

/// Select `out.len` world tags for a consolidation cycle: half from the most recently seen eligible
/// worlds (hot in FastMem) and half uniformly from all eligible seen worlds (generative self-replay
/// protecting previously consolidated worlds in slow weights). Returns number of selected tags (0 if none).
fn selectReplayTags(seen: []const SeenWorld, min_docs: u32, recent_cap: usize, rng: *Rng, out: []u32, scratch: []usize) usize {
    var n_elig: usize = 0;
    for (seen, 0..) |w, idx| {
        if (w.count >= min_docs) {
            scratch[n_elig] = idx;
            n_elig += 1;
        }
    }
    if (n_elig == 0 or out.len == 0) return 0;
    // Sort eligible indices by last_doc descending (most recent first).
    const elig = scratch[0..n_elig];
    const Ctx = struct {
        s: []const SeenWorld,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            if (ctx.s[a].last_doc != ctx.s[b].last_doc) return ctx.s[a].last_doc > ctx.s[b].last_doc;
            return ctx.s[a].tag < ctx.s[b].tag;
        }
    };
    std.sort.pdq(usize, elig, Ctx{ .s = seen }, Ctx.lessThan);
    const want_recent = if (recent_cap > 0) @min(recent_cap, out.len) else out.len / 2;
    const n_recent = @min(want_recent, n_elig);
    for (0..n_recent) |k| out[k] = seen[elig[k]].tag;
    for (n_recent..out.len) |k| {
        out[k] = seen[elig[rng.below(n_elig)]].tag;
    }
    return out.len;
}

test "online selectReplayTags: stratified recent + uniform self-replay and min_docs filter" {
    const worlds = [_]SeenWorld{
        .{ .tag = 10, .count = 2, .last_doc = 5 },
        .{ .tag = 20, .count = 1, .last_doc = 9 },
        .{ .tag = 30, .count = 4, .last_doc = 20 },
        .{ .tag = 40, .count = 3, .last_doc = 15 },
    };
    var scratch: [8]usize = undefined;
    var out: [4]u32 = undefined;
    var rng = Rng.init(7);
    const n = selectReplayTags(&worlds, 2, 0, &rng, &out, &scratch);
    try std.testing.expectEqual(@as(usize, 4), n);
    // First 2 slots are the 2 most recent worlds with count >= 2: tag 30 (doc 20) and tag 40 (doc 15).
    try std.testing.expectEqual(@as(u32, 30), out[0]);
    try std.testing.expectEqual(@as(u32, 40), out[1]);
    // Never selects tag 20 (count == 1 < min_docs).
    for (out) |tag| try std.testing.expect(tag != 20);
}

/// What `retrieve` keeps (`--retrieve-policy`).
pub const RetrievePolicy = enum {
    /// the last `cap` stream documents
    fifo,
    /// introductions only (documents with a header), the `cap` most recently used worlds: a later
    /// document of a stored world refreshes it, a new introduction replaces the least recently
    /// used one. The strongest use of raw storage on these streams.
    intros,
};

/// Buffer of raw stream documents for `retrieve`.
const DocBuffer = struct {
    idx: []usize,
    tags: []u32,
    used: []u64,
    policy: RetrievePolicy = .fifo,
    n: usize = 0,
    next: usize = 0,
    clock: u64 = 0,

    fn add(self: *DocBuffer, doc: usize, tag: u32, is_intro: bool) void {
        const cap = self.idx.len;
        if (cap == 0) return;
        self.clock += 1;
        const slot = switch (self.policy) {
            .fifo => blk: {
                const s_ = self.next;
                self.next = (self.next + 1) % cap;
                self.n = @min(self.n + 1, cap);
                break :blk s_;
            },
            .intros => blk: {
                for (self.tags[0..self.n], 0..) |t, s_| if (t == tag) {
                    self.used[s_] = self.clock;
                    if (!is_intro) return;
                    break :blk s_;
                };
                if (!is_intro) return;
                if (self.n < cap) {
                    self.n += 1;
                    break :blk self.n - 1;
                }
                var lru: usize = 0;
                for (self.used[0..self.n], 0..) |u, s_| if (u < self.used[lru]) {
                    lru = s_;
                };
                break :blk lru;
            },
        };
        self.idx[slot] = doc;
        self.tags[slot] = tag;
        self.used[slot] = self.clock;
    }

    /// The oldest stored document with `tag`: the world's introduction while it is still stored.
    fn oldest(self: *const DocBuffer, tag: u32) ?usize {
        var best: ?usize = null;
        for (self.idx[0..self.n], self.tags[0..self.n]) |d, t| {
            if (t == tag and (best == null or d < best.?)) best = d;
        }
        return best;
    }
};

test "online DocBuffer: FIFO eviction, oldest document of a tag" {
    var idx: [3]usize = undefined;
    var tags: [3]u32 = undefined;
    var used: [3]u64 = undefined;
    var b: DocBuffer = .{ .idx = &idx, .tags = &tags, .used = &used };
    try std.testing.expectEqual(@as(?usize, null), b.oldest(7));
    b.add(0, 7, true);
    b.add(1, 8, true);
    b.add(2, 7, false);
    try std.testing.expectEqual(@as(?usize, 0), b.oldest(7));
    b.add(3, 9, true); // evicts document 0
    try std.testing.expectEqual(@as(?usize, 2), b.oldest(7));
    b.add(4, 9, false);
    b.add(5, 9, false); // evicts 1 and 2
    try std.testing.expectEqual(@as(?usize, null), b.oldest(7));
    try std.testing.expectEqual(@as(?usize, 3), b.oldest(9));
}

test "online DocBuffer: introductions of the most recently used worlds" {
    var idx: [2]usize = undefined;
    var tags: [2]u32 = undefined;
    var used: [2]u64 = undefined;
    var b: DocBuffer = .{ .idx = &idx, .tags = &tags, .used = &used, .policy = .intros };
    b.add(0, 7, true);
    b.add(1, 7, false); // not stored, refreshes world 7
    b.add(2, 8, true);
    b.add(3, 5, false); // world 5 was never introduced here: ignored
    try std.testing.expectEqual(@as(?usize, 0), b.oldest(7));
    try std.testing.expectEqual(@as(?usize, 2), b.oldest(8));
    b.add(4, 7, false); // world 8 is now the least recently used
    b.add(5, 9, true); // replaces world 8
    try std.testing.expectEqual(@as(?usize, null), b.oldest(8));
    try std.testing.expectEqual(@as(?usize, 0), b.oldest(7));
    try std.testing.expectEqual(@as(?usize, 5), b.oldest(9));
}

/// Whether a stream document starts with a header after its tag (an introduction), from its
/// byte classes.
fn hasHeader(cls: []const u8) bool {
    const c = cls[ws.tag_len] & 15;
    return c == @intFromEnum(ws.Class.header_known) or c == @intFromEnum(ws.Class.header_world);
}

/// First half of the training window of stream document i (prequential scoring always uses
/// [i-1, i]).
pub const TrainContext = enum {
    /// the previous stream document (the v0.1 driver; under `interleaved` an unrelated world)
    previous,
    /// the same world's most recent earlier document; an introduction is trained alone (first
    /// half of the window, no prefix). Keeps one document per world (counted as stored bytes).
    same_world,
    /// per document, `same_world` with probability `ctx_prob`, else `previous` (the meta-training
    /// mix of windows with and without the test world's introduction as prefix)
    mixed,
};

pub const Options = struct {
    meta_run: []const u8,
    out_run: []const u8,
    schedule: []const u8,
    method: Method = .ogd,
    lr: f32 = 1e-4,
    weight_decay: f32 = 0,
    clip: f32 = 1.0,
    steps_per_doc: u32 = 1,
    /// Replay buffer capacity in stream documents (stored bytes = capacity * doc_len).
    replay_docs: usize = 64,
    replay_batch: usize = 1,
    /// Linear learning-rate warm-up over the first N updates (0: constant). The optimiser state
    /// starts at zero, so without warm-up the first AdamW steps move every weight by about lr.
    warmup_docs: u32 = 0,
    train_context: TrainContext = .previous,
    retrieve_policy: RetrievePolicy = .fifo,
    /// Share of same-world training windows under `mixed`.
    ctx_prob: f64 = 0.5,
    /// Optional parameter filename inside `runs/<meta_run>/` (default `"params.bin"`, e.g. `"best_params.bin"`).
    params_file: ?[]const u8 = null,
    /// Package with the evaluation stream (default: the meta run's package). A package with another
    /// data seed has other stream worlds: learning rates are tuned there, not on the reported stream.
    data_dir: ?[]const u8 = null,
    seed: u64 = 1,
    tf32: bool = true,
    fp16: bool = false,
    // N5/N7 Consolidation options (`--method consolidate`)
    consolidate_every: usize = 8,
    consolidate_steps: u32 = 4,
    replay_seqs: usize = 8,
    replay_len: usize = 512,
    replay_temp: f32 = 1.0,
    replay_mode: ReplayMode = .gen,
    distill_alpha: f32 = 0.0,
    distill_temp: f32 = 1.0,
    consolidate_scope: ConsolidateScope = .all,
    release_mode: ReleaseMode = .none,
    release_decay: f32 = 0.5,
    consolidate_min_docs: u32 = 1,
    anchor_wd: f32 = 0.0,
    replay_no_sep: bool = false,
    /// Number of θ_0 functional-anchor sequences mixed into every distillation mini-batch (0 = off).
    /// Generated once at t = 0 from the immutable meta-trained θ_0 (M = 0) using random unseen tags.
    anchor_seqs: usize = 0,
    /// Relative gradient weight on θ_0 functional-anchor sequences (1.0 = equal to replay seqs).
    anchor_weight: f32 = 1.0,
    /// Extra L2 weight decay toward θ_0 applied strictly to layers below FastMem (scope=all).
    lower_anchor_wd: f32 = 0.0,
    /// Number of most-recently-seen worlds placed at the front of each replay batch (0 = R / 2).
    replay_recent: usize = 0,
    /// In `gen_cur` mode, pin slot 0 of every distillation mini-batch to the current stream doc
    /// while remaining replay slots cycle through generated self-replay sequences (0 stored bytes).
    cur_per_step: bool = false,
    /// Surgical KL-surprise threshold (nats): zero distillation gradients on non-anchor tokens whose
    /// raw KL(teacher || student) < kl_thresh (0 = off). Anchor rows are never masked.
    kl_thresh: f32 = 0.0,
    /// Prompt cue bytes stored per seen world from its intro doc (default 8 = tag only; max 64).
    /// Honestly counted in `stored_bytes` (unused and 0 B in `dream` / `dream_cur` / `cur`).
    cue_bytes: usize = ws.tag_len,
    /// N9 contrastive guidance strength γ >= 0 during dream/replay generation (0 = standard sampling).
    dream_cfg: f32 = 0.0,
    /// N9 contrastive reference mode (`slow`, `init`, or biphasic `mix`).
    dream_ref: DreamRef = .slow,
    /// N26 dream-pool amortization cadence: refresh the rolling dream pool every N consolidation
    /// cycles (1 = regenerate every cycle; e.g. 8 or 16 = reuse pool across intermediate cycles
    /// while still scoring under the fresh live FastMem teacher).
    dream_refresh: u64 = 1,
    /// N12 number of evenly spaced live-document slices (each prefixed with `#tag\n`) placed
    /// in slots `0..cur_slices-1` during `cur` / `gen_cur` / `dream_cur` consolidation (default 1).
    cur_slices: usize = 1,
    /// N14 hard L_inf trust-region radius around θ_0 (`|p - p0| <= anchor_clip`, 0 = off).
    anchor_clip: f32 = 0.0,
    /// N14 active-only sparse AdamW (skip zero-gradient parameters so idle SlowMoE experts do not coast).
    sparse_adamw: bool = false,
    /// N14 refresh θ_0 functional anchor pool every N consolidation cycles (0 = static t=0 pool).
    anchor_refresh: u64 = 0,
    /// N17 save final consolidated slow weights (`params_final.bin`) and FastMem state (`m_final.bin`)
    /// in `runs/<out>/` for downstream generative recall & cross-domain forgetting evaluation.
    save_final: bool = false,
    /// N18 surprise-gated consolidation threshold (nats): zero CE gradient on live-doc tokens whose
    /// student surprisal `ce < surp_thresh` (0 = off). Anchors are never masked.
    surp_thresh: f32 = 0.0,
    /// N18 trigger consolidation immediately whenever a brand-new world's intro doc arrives (0 B stored;
    /// fixes blocked-schedule parity where `consolidate_every = 2` skipped 100% of `k == 0` intro docs).
    consolidate_on_intro: bool = false,
    /// N18 cue-to-fact consolidation: store each world's `cue_bytes`-byte opening title cue (honestly
    /// counted in `stored_bytes`) and prefix all live-doc slices with it so body facts bind to the title.
    cur_title_cue: bool = false,
    /// N19 dual-anchor self-distillation: fraction of refreshed anchor pool drawn from current θ_self
    /// (M = 0, contrastively guided against θ_0) to prevent OOD-to-OOD backward forgetting (0 = θ_0 only).
    self_anchor_frac: f32 = 0.0,
    /// N19 contrastive guidance strength γ for θ_self REM anchor dreams (`f(θ_self, 0)` vs `f(θ_0, 0)`).
    self_anchor_cfg: f32 = 1.5,
    /// N19/N20 EWC-lite per-expert stiffness λ >= 0 (`scope=main_moe`): scales expert e's LR by
    /// `1 / (1 + λ * max(0, rms_e/ref - thresh)^power)` so specialized experts resist overwriting.
    expert_stiff: f32 = 0.0,
    /// N20 dead-zone threshold `r_0 >= 0` below which lightly-touched experts keep 1.0x plasticity.
    expert_stiff_thresh: f32 = 0.0,
    /// N20 stiffness wall exponent `p > 0` (default 2.0 = quadratic; 4.0 = sharp quartic wall).
    expert_stiff_power: f32 = 2.0,
    /// N19 hybrid episodic memory capacity in episode slots (0 = off; honestly counted in `stored_bytes`).
    epi_cap: usize = 0,
    /// N19 bytes stored per episode in the hybrid episodic store (`ws.tag_len .. N`, default 256).
    epi_bytes: usize = 256,
    /// N19 episodic eviction policy (`intros` LRU per world, or `fifo` ring buffer).
    epi_policy: episodic.Policy = .intros,
    /// N19/N20 episodic retrieval key mode (`tag`, `content`, `tag_or_content`, `embed`, `sem_lex`).
    epi_key: episodic.KeyMode = .tag,
    /// N20 gate FastMem off (`M = 0`) whenever an episodic prefix hits (prevents saturated M interference).
    epi_gate_fm: bool = false,
    /// N21 scale SlowMoE residual output on episodic prefix hits (`1.0` = full, `0.0..0.5` = damped).
    epi_moe_scale: f32 = 1.0,
    /// N21 consolidation-time episodic copy preservation: include an `[ep, cur_doc]` slice scored under θ_0.
    epi_copy_anchor: bool = false,
    /// N21 unfreeze SlowMoE causal topic router `W_{r,topic}` during `main-moe` consolidation (keeps W_r frozen).
    router_adapt: bool = false,
    /// N21 stiffness-aware free-expert repulsion strength β >= 0 on live consolidation slices (`0` = off).
    router_free_reg: f32 = 0.0,
    /// N21 LR multiplier for `W_{r,topic}` relative to expert LR `lr` when `--router-adapt` is enabled.
    router_lr_scale: f32 = 0.5,
    /// N21 optional separate L_inf trust-region clip around θ_0 for `W_{r,topic}` (`0` = use `anchor_clip`).
    router_clip: f32 = 0.0,
    /// N21 belief-revision unstiffening in `[0, 1]`: when a seen world receives a revision intro,
    /// blend stiffness `s_eff = s + revision_unstiff * (1 - s)` for that consolidation cycle.
    revision_unstiff: f32 = 0.0,
    /// N22 delta-interpolated SlowMoE on episodic prefix hits: evaluate with `θ_epi = θ_0 + α(θ_end − θ_0)`
    /// (`1.0` = full `θ_end`, `0.0` = pure pretrained `θ_0`, preserving pretrained MoE capacity).
    epi_delta_alpha: f32 = 1.0,
    /// N22 active parametric unlearning weight on belief revisions (`0` = off): when a seen world
    /// receives a revision intro, distill stale `v1` (`old_ep` or `0 B` contrastive self-dream) back to `θ_0`.
    revision_unlearn: f32 = 0.0,
    /// N42 Autonomous, 100% tag-free contradiction detection: at ingestion, query `EpisodicStore` by subject/title/entity
    /// (ignoring world tags), filter duplicates via factual token divergence, verify conflict via causal in-context
    /// surprisal `topQ_bpb(new | old; θ_0) >= auto_contradict_surp`, and automatically supersede + trigger belief revision.
    auto_contradict: bool = false,
    /// N42 strict ablation flag: disable world-ID (`seen_world_idx`) revision detection altogether so 100% of revisions
    /// must be discovered autonomously from content alone.
    auto_contradict_ignore_tag: bool = false,
    /// N42 minimum symmetric factual token divergence in `[0, 1]` to separate updates from duplicates (default `0.18`).
    auto_contradict_div: f32 = 0.18,
    /// N42 minimum causal in-context top-quartile surprisal `topQ_bpb(new | old; θ_0)` confirming conflict (default `0.65`, `0` = lexical only).
    auto_contradict_surp: f32 = 0.65,
    /// N46c scale-adaptive relative surprisal fraction (`0` = off): when `> 0`, clamps effective surprisal threshold to
    /// `clamp(auto_contradict_surp_rel * topQ_bpb(old; θ_0), 0.55, auto_contradict_surp)` so stronger bases don't miss genuine revisions.
    auto_contradict_surp_rel: f32 = 0.0,
    /// N37 sleep-time parametric bridge-dreaming consolidation & ripple unlearning: during consolidation
    /// with `EpisodicStore`, link `cur` (and superseded `old_ep` on revisions) to tag-free forward-bridged
    /// episodes (`A -> B` and `A -> B -> C`) so `SlowMoE` consolidates & revises multi-hop facts parametrically.
    bridge_consolidate: bool = false,
    /// N39 extend `--bridge-consolidate` with Tier-3 high-precision entity + Z-verified neural semantic bridges
    /// (requires `--epi-keyer` and/or `--epi-mv-keyer` for neural embeddings; entity bridge works without keyers).
    bridge_semantic: bool = false,
    /// N39 optional doc-mean contrastive keyer (`keyer.bin`) for online semantic bridge consolidation.
    epi_keyer: ?[]const u8 = null,
    /// N39 optional multi-vector ColBERT MaxSim chunk keyer (`keyer.bin`) for online semantic bridge consolidation.
    epi_mv_keyer: ?[]const u8 = null,
    /// N39 optional chunk count `K` for online `mv_embed` extraction (`0` = keyer default / `6`).
    epi_mv_k: usize = 0,
    /// N39 Z-score admission threshold for Tier-3 semantic bridge consolidation (`0.0` = default `5.0`).
    epi_z_admit: f32 = 0.0,
    /// N40 2-level spherical IVF cluster count for EpisodicStore (`0` = off; e.g. `128`).
    epi_ivf_clusters: usize = 0,
    /// N40 IVF clusters probed per query (`0` = auto `max(4, C/8)`).
    epi_ivf_nprobe: usize = 0,
    /// N40 enable EVT top-K cross-retriever reranker + negative-rejection gate.
    epi_rerank: bool = false,
    /// N40 EVT Z-threshold scale factor (default `0.85`).
    epi_evt_scale: f32 = 0.85,
    /// N40 Eviction-Triggered Sleep Consolidation: score about-to-be-evicted episodes under
    /// `SlowMoE (M = 0)`, skip already-absorbed (`< evict_surp_thresh`) or low-utility episodes,
    /// and consolidate high-surprisal evicted episodes (+ their bridges) before they leave the buffer.
    evict_consolidate: bool = false,
    /// N40 minimum `SlowMoE (M = 0)` top-quartile factual surprisal (bits/byte) required to consolidate an evicted episode (`0` = all).
    evict_surp_thresh: f32 = 1.5,
    /// N40 eviction queue batch size triggering a dedicated eviction-flush consolidation pass (default `4`).
    evict_batch: usize = 4,
    /// N40 optional minimum episodic access count required to consolidate an evicted episode (`0` = all).
    evict_min_hits: u32 = 0,
    /// N40b optional SlowMoE unstiffening in `[0, 1]` applied during dedicated eviction-flush passes (`0` = full stiffness).
    evict_unstiff: f32 = 0.0,
    /// N41 Sleep-Time Grounded QA Synthesis & In-Context Distillation into closed-book SlowMoE (M = 0).
    sleep_synth: bool = false,
    /// N41 number of candidate QA views synthesized per consolidated intro/bridge/evicted episode (1..2, default 2).
    sleep_synth_seqs: usize = 2,
    /// N41 relative gradient weight on verified synthesized Answer tokens during Context Distillation (default 2.5).
    sleep_synth_weight: f32 = 2.5,
    /// N41 minimum Context Information Gain `bpb(Ans|Q,empty) - bpb(Ans|Q,Ctx)` to accept a synthesized QA (default 0.25).
    sleep_synth_gain: f32 = 0.25,
    /// N41 CE-vs-KL blend alpha on verified synthesized Answer tokens (0.50 = 50% CE + 50% in-context soft KL).
    sleep_synth_alpha: f32 = 0.50,
    /// N41 pin all real + bridge + synthesized slots (`n_pin = min(bn_rep, gen_start)`) across consolidation steps.
    sleep_pin_all: bool = false,
    /// N41 also context-distill declarative bridge slices (`fillBridgeSlice`) from in-context `θ_0([A, B, (C)])`.
    ctx_distill_bridge: bool = false,
    /// N41b compile tag-free (`#000000\nTitle: <A>\n`) full deductive multi-hop chains `<A_s1> <B_s1> <C_s1>`
    /// (and tag-free single-episode views on unbridged intros) into `SlowMoE` so tag-free test-time self-recall hits consolidated experts.
    sleep_tagfree_chain: bool = false,
    /// N42 Sleep-Time Grounded Rationale Distillation: rewrite verified synthesized QAs into tag-free
    /// `#000000\nQuestion: <Q>\nRecall: <Fact A; Fact B[; Fact C]>\nAnswer: <A>\n` traces distilled from the
    /// in-context teacher so closed-book `--self-recall-mode rationale` emits high-lift associative traces.
    sleep_rationale: bool = false,
    /// N42 KL- & calibration-governed self-regulating meta-plasticity controller: monitors live
    /// anchor-row KL (`A_anc > 0`) at zero extra forward cost and automatically adapts per-cycle
    /// consolidation LR (`[auto_lr_min, auto_lr_max]`) and step count across short & long streams.
    auto_plasticity: bool = false,
    /// N42 target live anchor KL (nats/byte) governing meta-plasticity damping vs boost (default `0.018`).
    auto_kl_target: f32 = 0.004,
    /// N42 minimum adaptive LR multiplier when anchor KL exceeds target (default `0.45`).
    auto_lr_min: f32 = 0.45,
    /// N42 maximum adaptive LR multiplier when anchor KL has headroom (default `1.50`).
    auto_lr_max: f32 = 1.50,
    /// N42 script-adaptive online byte chunking (`16 x 16` UTF-8 byte-class transition logit adapter,
    /// pure-ASCII quadrant permanently locked at `0.0` -> zero English drift).
    chunk_utf8_adapt: bool = false,
    /// N42 learning rate for `ChunkUtf8Adapter` AdamW updates (default `0.02`).
    chunk_utf8_lr: f32 = 0.004,
    /// N42 ratio-loss regularization weight toward `target_ratio` on non-Latin UTF-8 bytes (default `0.03`).
    chunk_utf8_ratio_weight: f32 = 0.03,
    /// N43 optional unified learned `MemController` binary (`controller.bin`) governing pre-eviction
    /// consolidation selection and adaptive `FastMem` release decay.
    mem_ctrl: ?[]const u8 = null,
    /// N43 optional output path to dump online eviction consolidation traces (`AHLT01`) for `ctrl-train`.
    ctrl_dump: ?[]const u8 = null,
    /// N22 zero-initialized prototype-routed additive LoRA-MoE domain bank (`AddonMoE`, `experts = 0` = off).
    addon: addonmod.AddonConfig = .{},
};

const max_evict_bytes: usize = 512;

const EvictItem = struct {
    tag: u32 = 0,
    len: u16 = 0,
    bridge_len: u16 = 0,
    bridge2_len: u16 = 0,
    surp_bpb: f32 = 0.0,
    ctrl_feat: [ctrlmod.d_evict]f32 = @splat(0.0),
    data: [max_evict_bytes]u8 = @splat(0),
    bridge: [max_evict_bytes]u8 = @splat(0),
    bridge2: [max_evict_bytes]u8 = @splat(0),
};

const EvictDecision = enum { accept, skip_low_hits, skip_low_surp };

/// N42 Self-Regulating Meta-Plasticity Controller: tracks live anchor KL divergence across
/// consolidation cycles and dynamically modulates `(lr_mult, eff_steps)` to maximize plasticity
/// on high-value novel/multi-hop/revision cycles while automatically throttling long streams
/// whenever anchor drift pressure rises above `kl_target`.
const MetaPlasticityController = struct {
    kl_ema: f64 = 0.0,
    lr_mult: f32 = 1.0,
    lr_mult_min_seen: f32 = 1.0,
    lr_mult_max_seen: f32 = 1.0,
    lr_mult_sum: f64 = 0.0,
    steps_sum: u64 = 0,
    n_cycles: u64 = 0,
    n_obs: u64 = 0,

    const Plan = struct { lr_mult: f32, steps: usize };

    fn planCycle(self: *MetaPlasticityController, base_steps: usize, high_value: bool, is_evict: bool, kl_target: f32, lr_min: f32, lr_max: f32, stiff_free_frac: f64) Plan {
        var mult = std.math.clamp(self.lr_mult, lr_min, lr_max);
        // Gentle saturation relief when almost all SlowMoE experts are stiffened yet anchor KL has headroom
        if (self.n_obs >= 4 and stiff_free_frac < 0.05 and self.kl_ema < @as(f64, kl_target) * 0.70) {
            mult = @min(lr_max, mult * 1.08);
        }
        var eff_steps = base_steps;
        if (self.n_obs >= 2 and kl_target > 0.0) {
            const ratio = self.kl_ema / @as(f64, kl_target);
            if (ratio > 1.25 and !is_evict) {
                const min_s = @max(@as(usize, 2), base_steps / 2);
                const scaled: usize = @intFromFloat(@round(@as(f64, @floatFromInt(base_steps)) / @min(ratio, 2.0)));
                eff_steps = std.math.clamp(scaled, min_s, base_steps);
            } else if (high_value and ratio < 0.60) {
                eff_steps = @min(base_steps + 2, @as(usize, 10));
            }
        }
        self.lr_mult_min_seen = @min(self.lr_mult_min_seen, mult);
        self.lr_mult_max_seen = @max(self.lr_mult_max_seen, mult);
        self.lr_mult_sum += mult;
        self.steps_sum += eff_steps;
        self.n_cycles += 1;
        return .{ .lr_mult = mult, .steps = @max(@as(usize, 1), eff_steps) };
    }

    fn observeAnchorKl(self: *MetaPlasticityController, kl_anc: f64, kl_target: f32, lr_min: f32, lr_max: f32) void {
        if (!std.math.isFinite(kl_anc) or kl_anc < 0.0 or kl_target <= 0.0) return;
        if (self.n_obs == 0) {
            self.kl_ema = kl_anc;
        } else {
            self.kl_ema = 0.85 * self.kl_ema + 0.15 * kl_anc;
        }
        self.n_obs += 1;
        const tgt: f64 = kl_target;
        if (self.kl_ema > tgt) {
            const damp: f32 = @floatCast(std.math.clamp(tgt / self.kl_ema, 0.86, 0.98));
            self.lr_mult = std.math.clamp(self.lr_mult * damp, lr_min, lr_max);
        } else if (self.kl_ema < 0.75 * tgt) {
            self.lr_mult = std.math.clamp(self.lr_mult * 1.04, lr_min, lr_max);
        }
    }
};

fn decideEvictConsolidation(access_hits: u32, min_hits: u32, surp_bpb: f32, surp_thresh: f32) EvictDecision {
    if (min_hits > 0 and access_hits < min_hits) return .skip_low_hits;
    if (surp_thresh > 0.0 and surp_bpb < surp_thresh) return .skip_low_surp;
    return .accept;
}

fn fillEvictSlice(item: *const EvictItem, L_rep: usize, dst: []u8) usize {
    @memset(dst[0..L_rep], ' ');
    const cp = @min(@as(usize, item.len), L_rep);
    @memcpy(dst[0..cp], item.data[0..cp]);
    return @min(ws.tag_len, L_rep -| 1);
}

/// N40b compute top-quartile (hardest 25% of bytes) surprisal in bits/byte from per-byte NLL (nats).
/// Isolates unmemorized factual tokens (entities, numbers, dates) inside otherwise low-BPB in-domain prose.
fn computeTopQuartileBpb(nlls: []const f32) f32 {
    if (nlls.len == 0) return 0.0;
    var buf: [max_evict_bytes]f32 = undefined;
    const n = @min(nlls.len, buf.len);
    @memcpy(buf[0..n], nlls[0..n]);
    std.sort.pdq(f32, buf[0..n], {}, std.sort.desc(f32));
    const k_top = @max(@as(usize, 1), n / 4);
    var sum: f64 = 0;
    for (buf[0..k_top]) |v| sum += @as(f64, v);
    return @floatCast((sum / @as(f64, @floatFromInt(k_top))) / @log(@as(f64, 2.0)));
}

test "online N40: eviction consolidation surprisal + hit gating and slice formatting" {
    try std.testing.expectEqual(EvictDecision.skip_low_hits, decideEvictConsolidation(0, 1, 3.2, 1.5));
    try std.testing.expectEqual(EvictDecision.skip_low_surp, decideEvictConsolidation(2, 1, 1.1, 1.5));
    try std.testing.expectEqual(EvictDecision.accept, decideEvictConsolidation(2, 1, 2.4, 1.5));
    try std.testing.expectEqual(EvictDecision.accept, decideEvictConsolidation(0, 0, 1.5, 1.5));

    // Top-quartile factual BPB isolates unmemorized entities inside low-mean English prose
    var prose_nll: [16]f32 = @splat(0.2); // easy syntax (~0.29 bpb)
    prose_nll[2] = 2.8;
    prose_nll[5] = 2.8;
    prose_nll[9] = 2.8;
    prose_nll[13] = 2.8; // 25% unmemorized factual bytes (~4.04 bpb), whole-doc mean is only ~1.23 bpb!
    const topq_unmem = computeTopQuartileBpb(&prose_nll);
    try std.testing.expect(topq_unmem > 3.9 and topq_unmem < 4.1);
    const absorbed_nll: [16]f32 = @splat(0.35); // memorized everywhere (~0.50 bpb)
    try std.testing.expect(computeTopQuartileBpb(&absorbed_nll) < 0.6);

    var item: EvictItem = .{ .tag = 123456, .len = 24, .surp_bpb = 2.5 };
    @memcpy(item.data[0..24], "#123456\nTitle: AlphaDoc\n");
    var dst: [32]u8 = undefined;
    const plen = fillEvictSlice(&item, 32, &dst);
    try std.testing.expectEqual(ws.tag_len, plen);
    try std.testing.expectEqualStrings("#123456\nTitle: AlphaDoc\n        ", &dst);
}

// ------------------------------------------------------------------ N41 Sleep-Time QA Synthesis helpers

fn stripTagPrefix(doc: []const u8) []const u8 {
    if (doc.len >= ws.tag_len and doc[0] == '#' and doc[ws.tag_len - 1] == '\n') {
        return doc[ws.tag_len..];
    }
    return doc;
}

fn trimRightWs(s: []const u8) []const u8 {
    var end = s.len;
    while (end > 0 and (s[end - 1] == ' ' or s[end - 1] == '\r' or s[end - 1] == '\n' or s[end - 1] == '\t')) : (end -= 1) {}
    return s[0..end];
}

fn stripPartSuffix(line: []const u8) []const u8 {
    // Strip SQuAD section suffixes like ` (Part 9)` or ` (Part 34)` so QA synthesis never leaks `Part N` as an answer.
    if (std.mem.lastIndexOf(u8, line, " (Part ")) |idx| {
        if (line.len > idx + 8 and line[line.len - 1] == ')') {
            var all_digits = true;
            for (line[idx + 7 .. line.len - 1]) |ch| {
                if (ch < '0' or ch > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) return trimRightWs(line[0..idx]);
        }
    }
    return line;
}

fn extractDocTitleLine(doc: []const u8) ?[]const u8 {
    const body = stripTagPrefix(doc);
    if (!std.mem.startsWith(u8, body, "Title: ")) return null;
    const nl = std.mem.indexOfScalar(u8, body, '\n') orelse body.len;
    const line = stripPartSuffix(trimRightWs(body[0..nl]));
    if (line.len <= 8 or line.len > 96) return null;
    return line;
}

/// Extract clean body text strictly after the leading `#tag\n` and optional `Title: ...\n` line.
fn extractBodyAfterTitle(doc: []const u8) []const u8 {
    const b = trimRightWs(stripTagPrefix(doc));
    if (std.mem.startsWith(u8, b, "Title: ")) {
        if (std.mem.indexOfScalar(u8, b, '\n')) |nl| {
            return trimRightWs(b[nl + 1 ..]);
        }
    }
    return b;
}

/// Extract the first complete sentence (up to `max_len` bytes) from `text`.
fn extractFirstSentence(text: []const u8, max_len: usize) []const u8 {
    const lim = @min(text.len, max_len);
    if (lim == 0) return text[0..0];
    var i: usize = 0;
    while (i < lim) : (i += 1) {
        if (text[i] == '\n') return trimRightWs(text[0..i]);
        if (text[i] == '.' and i >= 16 and (i + 1 >= lim or text[i + 1] == ' ' or text[i + 1] == '\n')) {
            // Do not break after honorific `Dr.` / `Prof.` / `Mr.` / `St.`
            const is_dr = (i >= 2 and text[i - 2] == 'D' and text[i - 1] == 'r');
            const is_prof = (i >= 4 and std.mem.eql(u8, text[i - 4 .. i], "Prof"));
            if (!is_dr and !is_prof) return trimRightWs(text[0 .. i + 1]);
        }
    }
    return trimRightWs(text[0..lim]);
}

/// Copy tag-free passage body into `out`, stripping SQuAD `(Part N)` from its `Title:` line if present.
fn copyCleanPassage(doc: []const u8, out: []u8) usize {
    if (out.len == 0) return 0;
    const body = trimRightWs(stripTagPrefix(doc));
    if (std.mem.startsWith(u8, body, "Title: ")) {
        if (std.mem.indexOfScalar(u8, body, '\n')) |nl| {
            const clean_hdr = stripPartSuffix(trimRightWs(body[0..nl]));
            var pos: usize = 0;
            const nh = @min(clean_hdr.len, out.len);
            @memcpy(out[0..nh], clean_hdr[0..nh]);
            pos += nh;
            if (pos < out.len) {
                out[pos] = '\n';
                pos += 1;
            }
            const rest = body[nl + 1 ..];
            const nr = @min(rest.len, out.len -| pos);
            @memcpy(out[pos .. pos + nr], rest[0..nr]);
            return pos + nr;
        }
    }
    const n = @min(body.len, out.len);
    @memcpy(out[0..n], body[0..n]);
    return n;
}

/// N41b Tag-free deductive multi-hop chain synthesizer: writes `#000000\nTitle: <CleanTitle(A)>\n`
/// followed by `<A_sent1> <B_sent1> <C_body>` (or clean `A_body` when unbridged) into `dst[0..L_rep]`.
/// Returns `prompt_len` (end of `#000000\nTitle: <A>\n`).
fn fillTagFreeDeductiveSlice(src_a: []const u8, opt_b1: ?[]const u8, opt_b2: ?[]const u8, L_rep: usize, dst: []u8) usize {
    @memset(dst[0..L_rep], ' ');
    var pos: usize = 0;
    const tf_tag = "#000000\n";
    const nt = @min(tf_tag.len, L_rep);
    @memcpy(dst[0..nt], tf_tag[0..nt]);
    pos = nt;
    if (extractDocTitleLine(src_a)) |ttl| {
        const c = @min(ttl.len, L_rep -| (pos + 1));
        @memcpy(dst[pos .. pos + c], ttl[0..c]);
        pos += c;
        if (pos < L_rep) {
            dst[pos] = '\n';
            pos += 1;
        }
    }
    const prompt_len = pos;
    const a_body = extractBodyAfterTitle(src_a);
    if (opt_b1 == null) {
        const na = @min(a_body.len, L_rep -| pos);
        @memcpy(dst[pos .. pos + na], a_body[0..na]);
        return prompt_len;
    }
    const b1_body = extractBodyAfterTitle(opt_b1.?);
    if (opt_b2) |b2| {
        const b2_body = extractBodyAfterTitle(b2);
        const s_a = extractFirstSentence(a_body, @min(@as(usize, 76), (L_rep -| pos) / 3));
        const ca = @min(s_a.len, L_rep -| pos);
        @memcpy(dst[pos .. pos + ca], s_a[0..ca]);
        pos += ca;
        if (pos < L_rep and ca > 0) {
            dst[pos] = ' ';
            pos += 1;
        }
        const s_b = extractFirstSentence(b1_body, @min(@as(usize, 76), (L_rep -| pos) / 2));
        const cb = @min(s_b.len, L_rep -| pos);
        @memcpy(dst[pos .. pos + cb], s_b[0..cb]);
        pos += cb;
        if (pos < L_rep and cb > 0) {
            dst[pos] = ' ';
            pos += 1;
        }
        const cc = @min(b2_body.len, L_rep -| pos);
        @memcpy(dst[pos .. pos + cc], b2_body[0..cc]);
        return prompt_len;
    }
    const s_a = extractFirstSentence(a_body, @min(@as(usize, 96), (L_rep -| pos) / 2));
    const ca = @min(s_a.len, L_rep -| pos);
    @memcpy(dst[pos .. pos + ca], s_a[0..ca]);
    pos += ca;
    if (pos < L_rep and ca > 0) {
        dst[pos] = ' ';
        pos += 1;
    }
    const cb = @min(b1_body.len, L_rep -| pos);
    @memcpy(dst[pos .. pos + cb], b1_body[0..cb]);
    return prompt_len;
}

/// N42 build a concise single-line grounded associative rationale `<A_s1>[; <B_s1>[; <C_s1>]]`
/// from source passage(s) for Sleep-Time Rationale Distillation (`--sleep-rationale`).
fn buildGroundedRationale(src_a: []const u8, opt_b1: ?[]const u8, opt_b2: ?[]const u8, out: []u8) usize {
    if (out.len < 16) return 0;
    const copySingleLine = struct {
        fn run(src: []const u8, dst: []u8) usize {
            var n: usize = 0;
            var prev_sp = true;
            for (src) |ch| {
                if (n >= dst.len) break;
                const c: u8 = if (ch == '\n' or ch == '\r' or ch == '\t') ' ' else ch;
                if (c == ' ') {
                    if (prev_sp) continue;
                    prev_sp = true;
                } else {
                    prev_sp = false;
                }
                dst[n] = c;
                n += 1;
            }
            while (n > 0 and dst[n - 1] == ' ') n -= 1;
            return n;
        }
    }.run;

    var pos: usize = 0;
    const a_body = extractBodyAfterTitle(src_a);
    if (opt_b1 == null) {
        const s_a = extractFirstSentence(a_body, out.len);
        return copySingleLine(s_a, out);
    }
    const b1_body = extractBodyAfterTitle(opt_b1.?);
    if (opt_b2) |b2| {
        const b2_body = extractBodyAfterTitle(b2);
        const cap_each = @max(@as(usize, 24), (out.len -| 4) / 3);
        pos += copySingleLine(extractFirstSentence(a_body, cap_each), out[pos .. pos + @min(cap_each, out.len -| pos)]);
        if (pos + 2 < out.len and pos > 0) {
            out[pos] = ';';
            out[pos + 1] = ' ';
            pos += 2;
        }
        pos += copySingleLine(extractFirstSentence(b1_body, cap_each), out[pos .. pos + @min(cap_each, out.len -| pos)]);
        if (pos + 2 < out.len and pos > 0) {
            out[pos] = ';';
            out[pos + 1] = ' ';
            pos += 2;
        }
        pos += copySingleLine(extractFirstSentence(b2_body, out.len -| pos), out[pos..out.len]);
        return pos;
    }
    const cap_half = @max(@as(usize, 28), (out.len -| 2) / 2);
    pos += copySingleLine(extractFirstSentence(a_body, cap_half), out[pos .. pos + @min(cap_half, out.len -| pos)]);
    if (pos + 2 < out.len and pos > 0) {
        out[pos] = ';';
        out[pos + 1] = ' ';
        pos += 2;
    }
    pos += copySingleLine(extractFirstSentence(b1_body, out.len -| pos), out[pos..out.len]);
    return pos;
}

const RationaleSpans = struct {
    recall_start: usize,
    ans_start: usize,
    ans_end: usize,
};

/// N42 rewrite a verified synthesized QA into a tag-free aligned rationale sequence:
///   `#000000\nQuestion: <Q>\nRecall: <rationale>\nAnswer: <A>\n`
/// padded to `L_rep` bytes, returning `{ recall_start, ans_start, ans_end }`.
fn buildRationaleSeq(cand_qa: []const u8, ans_start: usize, ans_end: usize, rationale: []const u8, L_rep: usize, out_seq: []u8) ?RationaleSpans {
    if (rationale.len < 8 or ans_end <= ans_start or ans_end > cand_qa.len) return null;
    const q_pos = std.mem.indexOf(u8, cand_qa[0..ans_start], "Question: ") orelse return null;
    const q_start = q_pos + "Question: ".len;
    const a_rel = std.mem.indexOfPos(u8, cand_qa[0..ans_start], q_start, "\nAnswer: ") orelse return null;
    const q_text = trimRightWs(cand_qa[q_start..a_rel]);
    const ans_text = trimRightWs(cand_qa[ans_start..ans_end]);
    if (q_text.len < 8 or ans_text.len < 2) return null;

    const pfx = "#000000\nQuestion: ";
    const mid_r = "\nRecall: ";
    const mid_a = "\nAnswer: ";
    const fixed_len = pfx.len + q_text.len + mid_r.len + mid_a.len + ans_text.len + 1;
    if (fixed_len + 20 > L_rep or L_rep > out_seq.len) return null;

    const max_rat = L_rep - fixed_len;
    var r_len = @min(rationale.len, max_rat);
    if (r_len < rationale.len) {
        var sp = r_len;
        while (sp > 20 and rationale[sp - 1] != ' ') : (sp -= 1) {}
        if (sp > 20) r_len = sp - 1;
    }
    if (r_len < 12) return null;

    @memset(out_seq[0..L_rep], ' ');
    var p: usize = 0;
    @memcpy(out_seq[p .. p + pfx.len], pfx);
    p += pfx.len;
    @memcpy(out_seq[p .. p + q_text.len], q_text);
    p += q_text.len;
    @memcpy(out_seq[p .. p + mid_r.len], mid_r);
    p += mid_r.len;
    const recall_start = p;
    @memcpy(out_seq[p .. p + r_len], rationale[0..r_len]);
    p += r_len;
    @memcpy(out_seq[p .. p + mid_a.len], mid_a);
    p += mid_a.len;
    const new_ans_start = p;
    @memcpy(out_seq[p .. p + ans_text.len], ans_text);
    p += ans_text.len;
    const new_ans_end = p;
    if (p < L_rep) out_seq[p] = '\n';
    return .{ .recall_start = recall_start, .ans_start = new_ans_start, .ans_end = new_ans_end };
}

/// Build compact tag-free in-context teacher prefix `[A]`, `[A\n\nB]`, or `[A\n\nB\n\nC]` into `out` (stripping `(Part N)`).
fn buildTeacherContext(a_doc: []const u8, b_doc: ?[]const u8, c_doc: ?[]const u8, out: []u8) usize {
    if (out.len == 0) return 0;
    if (b_doc == null) {
        return copyCleanPassage(a_doc, out);
    }
    var pos: usize = 0;
    if (c_doc) |cd| {
        const cap_a = out.len / 3;
        pos += copyCleanPassage(a_doc, out[pos .. pos + cap_a]);
        if (pos + 2 < out.len) {
            out[pos] = '\n';
            out[pos + 1] = '\n';
            pos += 2;
        }
        const cap_b = @min(out.len / 3, out.len -| pos);
        pos += copyCleanPassage(b_doc.?, out[pos .. pos + cap_b]);
        if (pos + 2 < out.len) {
            out[pos] = '\n';
            out[pos + 1] = '\n';
            pos += 2;
        }
        pos += copyCleanPassage(cd, out[pos..out.len]);
        return pos;
    }
    const cap_a = (out.len -| 2) / 2;
    pos += copyCleanPassage(a_doc, out[pos .. pos + cap_a]);
    if (pos + 2 < out.len) {
        out[pos] = '\n';
        out[pos + 1] = '\n';
        pos += 2;
    }
    pos += copyCleanPassage(b_doc.?, out[pos..out.len]);
    return pos;
}

fn asciiLowerByte(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    const end = haystack.len - needle.len + 1;
    for (0..end) |i| {
        var eq = true;
        for (0..needle.len) |j| {
            if (asciiLowerByte(haystack[i + j]) != asciiLowerByte(needle[j])) {
                eq = false;
                break;
            }
        }
        if (eq) return true;
    }
    return false;
}

fn isSynthStopword(tok: []const u8) bool {
    const stops = [_][]const u8{
        "this", "that", "with", "from", "were", "been", "have", "they", "their", "them",
        "which", "where", "when", "what", "into", "over", "under", "about", "after", "before",
        "between", "during", "through", "first", "second", "third", "also", "more", "most",
        "some", "such", "than", "then", "there", "these", "those", "very", "well", "will",
        "would", "could", "should", "known", "called", "named", "both", "each", "other",
        "only", "many", "much", "same", "none", "unknown", "answer", "question", "title",
    };
    var low: [24]u8 = undefined;
    if (tok.len > low.len) return false;
    for (tok, 0..) |c, i| low[i] = asciiLowerByte(c);
    const s = low[0..tok.len];
    for (stops) |w| {
        if (std.mem.eql(u8, s, w)) return true;
    }
    return false;
}

const SynthReject = enum { none, fmt, echo, ground };

const SynthQaVerdict = struct {
    ok: bool = false,
    ans_start: usize = 0,
    ans_end: usize = 0,
    target_hop_hit: bool = false,
    reject: SynthReject = .none,
};

/// Parse and lexically self-verify a synthesized `Question: ...\nAnswer: ...\n` candidate against `ctx_text`.
/// Rejects malformed QA pairs, trivial yes/no/echo tautologies, and answers ungrounded in `ctx_text`.
fn parseAndVerifySynthQa(seq: []const u8, ctx_text: []const u8, target_hop_text: ?[]const u8) SynthQaVerdict {
    const q_pos = std.mem.indexOf(u8, seq, "Question: ") orelse return .{ .reject = .fmt };
    const q_body_start = q_pos + "Question: ".len;
    const ans_marker = "\nAnswer: ";
    const a_rel = std.mem.indexOfPos(u8, seq, q_body_start, ans_marker) orelse return .{ .reject = .fmt };
    const q_text = trimRightWs(seq[q_body_start..a_rel]);
    if (q_text.len < 12) return .{ .reject = .fmt };

    const ans_start = a_rel + ans_marker.len;
    if (ans_start >= seq.len) return .{ .reject = .fmt };
    const nl_after = std.mem.indexOfScalarPos(u8, seq, ans_start, '\n') orelse seq.len;
    const ans_trimmed = trimRightWs(seq[ans_start..nl_after]);
    if (ans_trimmed.len < 3 or ans_trimmed.len > 64) return .{ .reject = .fmt };
    const ans_end = ans_start + ans_trimmed.len;

    // Reject trivial yes/no/none, SQuAD section-marker leaks (`Part 9`), repetitive degenerate questions, or verbatim question-echo tautologies
    if (ans_trimmed.len <= 8) {
        var low: [8]u8 = undefined;
        for (ans_trimmed, 0..) |c, i| low[i] = asciiLowerByte(c);
        const s = low[0..ans_trimmed.len];
        if (std.mem.eql(u8, s, "yes") or std.mem.eql(u8, s, "no") or std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "unknown") or std.mem.eql(u8, s, "n/a")) {
            return .{ .reject = .echo };
        }
    }
    if (containsIgnoreCase(ans_trimmed, "part ") or containsIgnoreCase(ans_trimmed, "chapter ") or containsIgnoreCase(ans_trimmed, "section ")) {
        return .{ .reject = .echo };
    }
    if (q_text.len >= 32) {
        var qi: usize = 0;
        while (qi + 16 <= q_text.len) : (qi += 4) {
            if (std.mem.indexOfPos(u8, q_text, qi + 16, q_text[qi..][0..16]) != null) {
                return .{ .reject = .echo };
            }
        }
    }
    if (ans_trimmed.len >= 5 and containsIgnoreCase(q_text, ans_trimmed)) {
        return .{ .reject = .echo };
    }

    // Require at least one salient alphabetic (>=4 chars, non-stopword) or numeric (>=2 digits) token in `ctx_text`
    var grounded = false;
    var hop_hit = false;
    var i: usize = 0;
    while (i < ans_trimmed.len) {
        const c = ans_trimmed[i];
        if ((c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z')) {
            const s0 = i;
            while (i < ans_trimmed.len and ((ans_trimmed[i] >= 'A' and ans_trimmed[i] <= 'Z') or (ans_trimmed[i] >= 'a' and ans_trimmed[i] <= 'z'))) : (i += 1) {}
            const tok = ans_trimmed[s0..i];
            if (tok.len >= 4 and !isSynthStopword(tok)) {
                if (containsIgnoreCase(ctx_text, tok)) grounded = true;
                if (target_hop_text) |th| {
                    if (containsIgnoreCase(th, tok)) hop_hit = true;
                }
            }
        } else if (c >= '0' and c <= '9') {
            const s0 = i;
            while (i < ans_trimmed.len and (ans_trimmed[i] >= '0' and ans_trimmed[i] <= '9')) : (i += 1) {}
            const tok = ans_trimmed[s0..i];
            if (tok.len >= 2) {
                if (std.mem.indexOf(u8, ctx_text, tok) != null) grounded = true;
                if (target_hop_text) |th| {
                    if (std.mem.indexOf(u8, th, tok) != null) hop_hit = true;
                }
            }
        } else {
            i += 1;
        }
    }
    if (!grounded) return .{ .reject = .ground };
    return .{ .ok = true, .ans_start = ans_start, .ans_end = ans_end, .target_hop_hit = hop_hit, .reject = .none };
}

test "online N41: sleep-time QA context builder and lexical/echo self-verification" {
    const a = "#100001\nTitle: Alderbrook Institute\nOfficial Record: directed by Dr. Marcus Thorne.   ";
    const b = "#200002\nTitle: Dr. Marcus Thorne\nBiographical Record: doctorate at University of Coimbra.   ";
    const c = "#300003\nTitle: University of Coimbra\nUniversity Archive: located in Portugal, founded in 1290.   ";
    var ctx: [320]u8 = undefined;
    const clen = buildTeacherContext(a, b, c, &ctx);
    const ctx_s = ctx[0..clen];
    try std.testing.expect(std.mem.indexOf(u8, ctx_s, "Alderbrook Institute") != null);
    try std.testing.expect(std.mem.indexOf(u8, ctx_s, "Dr. Marcus Thorne") != null);
    try std.testing.expect(std.mem.indexOf(u8, ctx_s, "Portugal") != null);
    try std.testing.expectEqualStrings("Title: Alderbrook Institute", extractDocTitleLine(a).?);

    // Valid grounded 3-hop QA passes and sets target_hop_hit
    const good = "#100001\nTitle: Alderbrook Institute\nQuestion: In which country is the university of Alderbrook Institute's director located?\nAnswer: Portugal\n";
    const v_good = parseAndVerifySynthQa(good, ctx_s, stripTagPrefix(c));
    try std.testing.expect(v_good.ok);
    try std.testing.expect(v_good.target_hop_hit);
    try std.testing.expectEqualStrings("Portugal", good[v_good.ans_start..v_good.ans_end]);

    // Tautological question-echo rejected
    const echo = "#100001\nQuestion: What was the primary reason for the development of Roman religion?\nAnswer: the development of Roman religion\n";
    try std.testing.expectEqual(SynthReject.echo, parseAndVerifySynthQa(echo, "Roman religion developed in Italy", null).reject);

    // Hallucinated answer not in context rejected
    const hall = "#100001\nQuestion: In which country is the university located?\nAnswer: Antarctica\n";
    try std.testing.expectEqual(SynthReject.ground, parseAndVerifySynthQa(hall, ctx_s, null).reject);

    // Malformed missing Answer marker rejected
    const bad = "#100001\nQuestion: Who is the director of Alderbrook Institute?\n";
    try std.testing.expectEqual(SynthReject.fmt, parseAndVerifySynthQa(bad, ctx_s, null).reject);

    // N41b: SQuAD `(Part N)` stripped from title & `Part N` answers + repetitive questions rejected
    const sq = "#100001\nTitle: Protestantism (Part 9)\nMartin Luther published the Ninety-five Theses in 1517.";
    try std.testing.expectEqualStrings("Title: Protestantism", extractDocTitleLine(sq).?);
    const part_ans = "#100001\nQuestion: What was the first Protestant church?\nAnswer: Part 9\n";
    try std.testing.expectEqual(SynthReject.echo, parseAndVerifySynthQa(part_ans, sq, null).reject);
    const rep_q = "#100001\nQuestion: What is the film that was filmed in 1995 in which the film was filmed in 1995?\nAnswer: Portugal\n";
    try std.testing.expectEqual(SynthReject.echo, parseAndVerifySynthQa(rep_q, ctx_s, null).reject);

    // N41b: tag-free deductive chain packs A_s1 + B_s1 + C_body cleanly under `#000000\nTitle: <A>\n`
    var chain: [256]u8 = undefined;
    const p_ch = fillTagFreeDeductiveSlice(a, b, c, 256, &chain);
    try std.testing.expectEqualStrings("#000000\nTitle: Alderbrook Institute\n", chain[0..p_ch]);
    try std.testing.expect(std.mem.indexOf(u8, chain[p_ch..], "Dr. Marcus Thorne") != null);
    try std.testing.expect(std.mem.indexOf(u8, chain[p_ch..], "University of Coimbra") != null);
    try std.testing.expect(std.mem.indexOf(u8, chain[p_ch..], "Portugal") != null);
}

/// Body classes in which Δ is measured (index into the per-probe arrays).
const body_classes = [_]ws.Class{ .body_shared, .body_first, .body_recur };
const nb = body_classes.len;

fn bodyIndex(c: u8) ?usize {
    for (body_classes, 0..) |bc, i| if (c & 15 == @intFromEnum(bc)) return i;
    return null;
}

const StreamDoc = struct { world: u64, kind: ws.WorldKind, k: u64, gap: u64 };
const ProbeInfo = struct { world: u64, kind: ws.WorldKind, variant: ws.ProbeVariant, intro_doc: ?u64 };
const EventInfo = struct { after_doc: u64, kind: ws.EventKind, world: ?u64, delay: u32 };

/// Bits of one document half by body class: model, exact, bytes.
const Tally = struct {
    model: [nb]f64 = @splat(0),
    exact: [nb]f64 = @splat(0),
    count: [nb]u64 = @splat(0),

    fn add(self: *Tally, o: Tally) void {
        for (0..nb) |i| {
            self.model[i] += o.model[i];
            self.exact[i] += o.exact[i];
            self.count[i] += o.count[i];
        }
    }

    fn delta(self: Tally) f64 {
        var d: f64 = 0;
        var n: u64 = 0;
        for (0..nb) |i| {
            d += self.model[i] - self.exact[i];
            n += self.count[i];
        }
        return if (n > 0) d / @as(f64, @floatFromInt(n)) else std.math.nan(f64);
    }

    fn deltaClass(self: Tally, i: usize) f64 {
        return if (self.count[i] > 0) (self.model[i] - self.exact[i]) / @as(f64, @floatFromInt(self.count[i])) else std.math.nan(f64);
    }
};

/// One probe result at one event.
const Rec = struct { event: usize, probe: usize, t: Tally };

/// Sum of the results in `rs` of probes with `variant`, of `world` only if given.
fn sumOf(rs: []const Rec, probes: []const ProbeInfo, world: ?u64, variant: ws.ProbeVariant) Tally {
    var t: Tally = .{};
    for (rs) |r| {
        const p = probes[r.probe];
        if (p.variant != variant) continue;
        if (world) |w| if (p.world != w) continue;
        t.add(r.t);
    }
    return t;
}

/// Sum of the start scores (meta-trained weights, before the stream) of probes with `variant`.
fn baseOf(base: []const Tally, probes: []const ProbeInfo, world: ?u64, variant: ws.ProbeVariant) Tally {
    var t: Tally = .{};
    for (probes, base) |p, b| {
        if (p.variant != variant) continue;
        if (world) |w| if (p.world != w) continue;
        t.add(b);
    }
    return t;
}

/// Paired, drift-corrected share of the in-context benefit kept in the weights:
///   η = [(A_pre − A) − (N_pre − N)] / (A_0 − C_0)
/// A = Δafter of the world's own test documents, N = Δnever of the controls, C = Δctx; "pre" = an
/// earlier time (before the introduction, or τ), 0 = the meta-trained weights. The numerator is
/// the world-specific improvement minus the general drift over the same span; the denominator is
/// the meta-trained model's in-context benefit on the same test documents, fixed, so that updates
/// that damage the use of the context do not inflate η.
fn etaPaired(a_pre: Tally, a: Tally, n_pre: Tally, n: Tally, a0: Tally, c0: Tally) f64 {
    return ((a_pre.delta() - a.delta()) - (n_pre.delta() - n.delta())) / (a0.delta() - c0.delta());
}

// ------------------------------------------------------------------ files

fn readFile(gpa: std.mem.Allocator, io: Io, comptime fmt: []const u8, args: anytype) ![]u8 {
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, fmt, args);
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |e| {
        std.log.err("cannot read {s}: {s}", .{ path, @errorName(e) });
        return e;
    };
}

/// Rows of a CSV file with a header line; fields split at ','.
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

fn int(f: []const u8) !u64 {
    return std.fmt.parseInt(u64, f, 10);
}

fn kindOf(f: []const u8) !ws.WorldKind {
    return std.meta.stringToEnum(ws.WorldKind, f) orelse error.BadDataFile;
}

// ------------------------------------------------------------------ driver

fn Driver(comptime M: type) type {
    return struct {
        const Self = @This();
        gpa: std.mem.Allocator,
        model: *M,
        B: usize,
        T: usize,
        N: usize,
        inputs: []i32,
        targets: []i32,
        losses: []f32,
        stream: []const u8,
        stream_nll: []const f32,
        stream_cls: []const u8,
        probe: []const u8,
        probe_nll: []const f32,
        probe_cls: []const u8,
        /// Model version: incremented by every state/weight update (probe cache key).
        version: u64 = 0,
        /// Slow-weight version: incremented only when θ changes (ctx probes only depend on θ).
        theta_version: u64 = 0,
        bytes_trained: u64 = 0,
        bytes_scored: u64 = 0,
        gen_bytes: u64 = 0,
        /// N22 delta-interpolated episodic parameters (`θ_epi = θ_0 + α(θ − θ_0)`), lazily refreshed on `theta_version`.
        params_0: ?ops.Buf = null,
        params_epi: ?ops.Buf = null,
        params_epi_f16: gpu.Buffer(u16) = .{},
        params_epi_ver: u64 = std.math.maxInt(u64),
        epi_delta_alpha: f32 = 1.0,
        rat_toggle: bool = true,

        fn syncEpiParams(self: *Self) !bool {
            if (self.epi_delta_alpha >= 1.0) return false;
            const p0 = self.params_0 orelse return false;
            const pe = self.params_epi orelse return false;
            if (self.params_epi_ver != self.theta_version) {
                const n = self.model.paramTotal();
                try self.model.dev.launch(self.model.k.lerp_params, ops.grid1(n, 256), .{ 256, 1, 1 }, 0, .{
                    pe.ptr, self.params_epi_f16.ptr, p0.ptr, self.model.params.ptr, @as(i64, @intCast(n)), self.epi_delta_alpha,
                });
                self.params_epi_ver = self.theta_version;
            }
            return true;
        }

        /// Fill batch slot b with a window of two documents; `train_first` / `train_second` select
        /// which halves have targets (the other positions are masked).
        fn setSlot(self: *Self, b: usize, first: []const u8, second: []const u8, train_first: bool, train_second: bool) void {
            const T = self.T;
            const N = self.N;
            const in = self.inputs[b * T ..][0..T];
            const tg = self.targets[b * T ..][0..T];
            in[0] = @intCast(cfgmod.bos);
            for (0..T) |t| {
                const x: u8 = if (t < N) first[t] else second[t - N];
                tg[t] = if ((t < N and train_first) or (t >= N and train_second)) x else -1;
                if (t + 1 < T) in[t + 1] = x;
            }
        }

        fn maskSlot(self: *Self, b: usize) void {
            @memset(self.targets[b * self.T ..][0..self.T], -1);
            @memset(self.inputs[b * self.T ..][0..self.T], 0);
            self.inputs[b * self.T] = @intCast(cfgmod.bos);
        }

        fn streamDoc(self: *const Self, i: usize) []const u8 {
            return self.stream[i * self.N ..][0..self.N];
        }

        /// Tally `N` losses starting at `loss_off` against exact bits and classes.
        fn tallyAt(self: *const Self, loss_off: usize, nll: []const f32, cls: []const u8) Tally {
            var r: Tally = .{};
            const l = self.losses[loss_off..][0..self.N];
            for (l, nll[0..self.N], cls[0..self.N]) |x, e, c| {
                const i = bodyIndex(c) orelse continue;
                r.model[i] += x / std.math.ln2;
                r.exact[i] += e;
                r.count[i] += 1;
            }
            return r;
        }

        /// Tally the losses of batch slot b, half `h` (0 or 1), against exact bits and classes.
        fn tally(self: *const Self, b: usize, h: usize, nll: []const f32, cls: []const u8) Tally {
            return self.tallyAt(b * self.T + h * self.N, nll, cls);
        }

        /// Fill single-document slot `b` (stride `N`) for fastmem/consolidate evaluation.
        fn setSingleDocSlot(self: *Self, b: usize, doc: []const u8) void {
            const N = self.N;
            const in = self.inputs[b * N ..][0..N];
            const tg = self.targets[b * N ..][0..N];
            in[0] = @intCast(cfgmod.bos);
            for (0..N) |t| {
                tg[t] = doc[t];
                if (t + 1 < N) in[t + 1] = doc[t];
            }
        }

        /// Fill single-document slot 0 (length N) for fastmem stream/probe evaluation.
        fn setSingleDoc(self: *Self, doc: []const u8) void {
            self.setSingleDocSlot(0, doc);
        }

        /// Fill batch slot `b` (stride `L_tot = prefix.len + N`) with `[prefix, doc]`, masking `prefix` targets.
        fn setPrefixDocSlot(self: *Self, b: usize, prefix: []const u8, doc: []const u8) void {
            const L_ep = prefix.len;
            const L_tot = L_ep + self.N;
            const in = self.inputs[b * L_tot ..][0..L_tot];
            const tg = self.targets[b * L_tot ..][0..L_tot];
            in[0] = @intCast(cfgmod.bos);
            for (0..L_tot) |t| {
                const x: u8 = if (t < L_ep) prefix[t] else doc[t - L_ep];
                tg[t] = if (t < L_ep) -1 else x;
                if (t + 1 < L_tot) in[t + 1] = x;
            }
        }

        /// Replicate a single FastMem state `ms` across `n_streams` slots in `model.fm.m_init`.
        fn replicateMem(self: *Self, ms: ops.Buf, n_streams: usize) !void {
            const se = ms.len;
            for (0..n_streams) |s| {
                try self.model.dev.copy(f32, self.model.fm.m_init.slice(s * se, se), ms);
            }
        }

        const KvCache = if (M == bdet.Model) bdet.KvCache else stackmod.KvCache;

        /// Autoregressively generate `n_seqs` replay/dream sequences of length `L` from `f(·; θ, act_ms)`
        /// continuing from pre-filled prompts in `out_bytes[r * L ..][0..prompt_len]` (`do_write = false`).
        /// Supports `prompt_len = 0` (BOS-only dreaming), `act_ms = null` (REM neocortical dreaming with
        /// `M = 0`), and contrastive guidance `cfg > 0` against `f(·; ref_params orelse θ, M = 0)`.
        fn generateReplay(
            self: *Self,
            n_seqs: usize,
            prompt_len: usize,
            L: usize,
            temp: f32,
            no_sep: bool,
            act_ms: ?ops.Buf,
            cfg: f32,
            ref_params: ?ops.Buf,
            ref_params_f16: gpu.Buffer(u16),
            kv: ?*KvCache,
            kv_ref: ?*KvCache,
            rng: *Rng,
            out_bytes: []u8,
            step_logits: []f32,
            ref_logits: []f32,
        ) !void {
            return self.generateReplayEx(
                n_seqs,
                prompt_len,
                L,
                temp,
                if (no_sep) n_seqs else 0,
                act_ms,
                cfg,
                ref_params,
                ref_params_f16,
                kv,
                kv_ref,
                rng,
                out_bytes,
                step_logits,
                ref_logits,
            );
        }

        /// N27 generalized batched generator where slots `0..no_sep_count` suppress `\n` (body-only)
        /// and slots `no_sep_count..n_seqs` allow `\n` (header+body) in a single batched GPU pass.
        fn generateReplayEx(
            self: *Self,
            n_seqs: usize,
            prompt_len: usize,
            L: usize,
            temp: f32,
            no_sep_count: usize,
            act_ms: ?ops.Buf,
            cfg: f32,
            ref_params: ?ops.Buf,
            ref_params_f16: gpu.Buffer(u16),
            kv: ?*KvCache,
            kv_ref: ?*KvCache,
            rng: *Rng,
            out_bytes: []u8,
            step_logits: []f32,
            ref_logits: []f32,
        ) !void {
            const R = n_seqs;
            if (R == 0) return;
            const V: usize = 256;
            const max_b_model: usize = if (comptime M == bdet.Model) self.model.max_b else self.model.fm.max_streams;
            const b_cap = @min(@min(self.model.fm.max_streams, max_b_model), @min(self.model.max_n / L, step_logits.len / V));
            const use_kv = kv != null and (cfg <= 0.0 or kv_ref != null);
            const b_gen_max = @max(@as(usize, 1), if (use_kv) @min(b_cap, kv.?.B_max) else b_cap);

            var start: usize = 0;
            while (start < R) {
                const bc = @min(b_gen_max, R - start);
                if (use_kv) {
                    const use_mem = act_ms != null;
                    if (act_ms) |ams| {
                        if (comptime M == bdet.Model) {
                            try self.model.dev.copy(f32, self.model.fm.m_init.slice(0, ams.len), ams);
                        } else {
                            try self.replicateMem(ams, bc);
                        }
                    }
                    const kvp = kv.?;
                    var step_toks: [64]i32 = undefined;
                    std.debug.assert(bc <= step_toks.len);
                    for (0..L) |pos| {
                        for (0..bc) |b| {
                            step_toks[b] = if (pos == 0) @intCast(cfgmod.bos) else out_bytes[(start + b) * L + pos - 1];
                        }
                        try self.model.forwardDecodeStep(kvp, bc, pos, step_toks[0..bc], use_mem);
                        if (pos >= prompt_len) {
                            try self.model.dev.download(f32, step_logits[0 .. bc * V], self.model.logits.slice(0, bc * V));
                        }
                        if (cfg > 0.0) {
                            const saved_p = self.model.params;
                            const saved_p16 = self.model.opt.params_f16;
                            const saved_ad = if (comptime M == bdet.Model) (if (self.model.moe) |*mo| (if (mo.addon) |ad| ad.active else false) else false) else false;
                            const saved_cu = if (comptime M == bdet.Model) (if (self.model.chunk_utf8) |ca| ca.active else false) else false;
                            if (ref_params) |rp| {
                                self.model.params = rp;
                                self.model.opt.params_f16 = ref_params_f16;
                                if (ref_params_f16.ptr != 0) self.model.dev.bindParamsShadow(rp, ref_params_f16);
                                if (comptime M == bdet.Model) {
                                    self.model.setAddonActive(false);
                                    self.model.setChunkUtf8Active(false);
                                }
                            }
                            defer if (ref_params != null) {
                                self.model.params = saved_p;
                                self.model.opt.params_f16 = saved_p16;
                                if (saved_p16.ptr != 0) self.model.dev.bindParamsShadow(saved_p, saved_p16);
                                if (comptime M == bdet.Model) {
                                    self.model.setAddonActive(saved_ad);
                                    self.model.setChunkUtf8Active(saved_cu);
                                }
                            };
                            try self.model.forwardDecodeStep(kv_ref.?, bc, pos, step_toks[0..bc], false);
                            if (pos >= prompt_len) {
                                try self.model.dev.download(f32, ref_logits[0 .. bc * V], self.model.logits.slice(0, bc * V));
                            }
                        }
                        if (pos >= prompt_len) {
                            if (cfg > 0.0) {
                                for (0..bc) |b| {
                                    const slot_no_sep = (start + b) < no_sep_count;
                                    out_bytes[(start + b) * L + pos] = sampleContrastive(step_logits[b * V ..][0..V], ref_logits[b * V ..][0..V], cfg, temp, slot_no_sep, rng);
                                }
                            } else {
                                for (0..bc) |b| {
                                    const slot_no_sep = (start + b) < no_sep_count;
                                    out_bytes[(start + b) * L + pos] = sampleLogits(step_logits[b * V ..][0..V], temp, slot_no_sep, rng);
                                }
                            }
                        }
                    }
                    self.gen_bytes += bc * L * (if (cfg > 0.0) @as(usize, 2) else 1);
                } else {
                    for (prompt_len..L) |pos| {
                        const seq = pos + 1;
                        self.model.setShape(bc, seq);
                        for (0..bc) |b| {
                            const in = self.inputs[b * seq ..][0..seq];
                            const tg = self.targets[b * seq ..][0..seq];
                            in[0] = @intCast(cfgmod.bos);
                            for (0..pos) |p| in[p + 1] = out_bytes[(start + b) * L + p];
                            @memset(tg, -1);
                        }
                        try self.model.setBatch(self.inputs[0 .. bc * seq], self.targets[0 .. bc * seq]);
                        if (act_ms) |ams| {
                            try self.replicateMem(ams, bc);
                        } else {
                            try self.model.resetMem();
                        }
                        self.model.setMemMode(bc, seq, false);
                        try self.model.forward(false);
                        for (0..bc) |b| {
                            try self.model.dev.download(f32, step_logits[b * V ..][0..V], self.model.logits.slice((b * seq + pos) * V, V));
                        }
                        self.gen_bytes += bc * seq;

                        if (cfg > 0.0) {
                            const saved_p = self.model.params;
                            const saved_p16 = self.model.opt.params_f16;
                            const saved_ad = if (comptime M == bdet.Model) (if (self.model.moe) |*mo| (if (mo.addon) |ad| ad.active else false) else false) else false;
                            const saved_cu = if (comptime M == bdet.Model) (if (self.model.chunk_utf8) |ca| ca.active else false) else false;
                            if (ref_params) |rp| {
                                self.model.params = rp;
                                self.model.opt.params_f16 = ref_params_f16;
                                if (ref_params_f16.ptr != 0) self.model.dev.bindParamsShadow(rp, ref_params_f16);
                                if (comptime M == bdet.Model) {
                                    self.model.setAddonActive(false);
                                    self.model.setChunkUtf8Active(false);
                                }
                            }
                            defer if (ref_params != null) {
                                self.model.params = saved_p;
                                self.model.opt.params_f16 = saved_p16;
                                if (saved_p16.ptr != 0) self.model.dev.bindParamsShadow(saved_p, saved_p16);
                                if (comptime M == bdet.Model) {
                                    self.model.setAddonActive(saved_ad);
                                    self.model.setChunkUtf8Active(saved_cu);
                                }
                            };
                            try self.model.resetMem();
                            self.model.setMemMode(bc, seq, false);
                            try self.model.forward(false);
                            for (0..bc) |b| {
                                try self.model.dev.download(f32, ref_logits[b * V ..][0..V], self.model.logits.slice((b * seq + pos) * V, V));
                            }
                            self.gen_bytes += bc * seq;
                            for (0..bc) |b| {
                                const slot_no_sep = (start + b) < no_sep_count;
                                out_bytes[(start + b) * L + pos] = sampleContrastive(step_logits[b * V ..][0..V], ref_logits[b * V ..][0..V], cfg, temp, slot_no_sep, rng);
                            }
                        } else {
                            for (0..bc) |b| {
                                const slot_no_sep = (start + b) < no_sep_count;
                                out_bytes[(start + b) * L + pos] = sampleLogits(step_logits[b * V ..][0..V], temp, slot_no_sep, rng);
                            }
                        }
                    }
                }
                start += bc;
            }
        }

        const SynthOut = struct {
            n_tried: usize = 0,
            n_accepted: usize = 0,
            n_rej_fmt: usize = 0,
            n_rej_echo: usize = 0,
            n_rej_ground: usize = 0,
            n_rej_conf: usize = 0,
            n_rej_gain: usize = 0,
            n_bridge_grounded: usize = 0,
            n_rationales: usize = 0,
            gain_sum: f64 = 0.0,
            sample_len: usize = 0,
            sample_buf: [160]u8 = @splat(0),
        };

        /// N41 Sleep-Time Grounded QA Synthesis & In-Context Teacher Distillation (`params_0`, `M = 0`).
        /// Prompts immutable `θ_0` with `[A (, B (, C))]` to synthesize up to `max_out` (<= 2) grounded
        /// `Question: ...\nAnswer: ...\n` sequences, filters via format + non-echo + lexical grounding +
        /// in-context confidence (`bpb_ctx <= 1.8`) + Context Information Gain (`bpb_no_ctx - bpb_ctx >= min_gain_bpb`),
        /// and writes accepted student sequences + exact teacher logits (`in-context` when `!is_unlearn`,
        /// or `no-context θ_0` when `is_unlearn`) into `dst_*`.
        fn synthesizeContextQa(
            self: *Self,
            src_a: []const u8,
            opt_b1: ?[]const u8,
            opt_b2: ?[]const u8,
            tag_prefix: []const u8,
            L_rep: usize,
            max_out: usize,
            min_gain_bpb: f32,
            is_unlearn: bool,
            use_rationale: bool,
            p0: ops.Buf,
            p0_f16: gpu.Buffer(u16),
            kv: *KvCache,
            rng: *Rng,
            step_logits: []f32,
            dst_bytes: []u8,
            dst_plens: []usize,
            dst_tends: []usize,
            dst_tl: ops.Buf,
        ) !SynthOut {
            var res: SynthOut = .{};
            if (max_out == 0 or L_rep < 96 or tag_prefix.len < ws.tag_len) return res;
            const L_ctx_cap: usize = @min(@as(usize, 464), @min(self.N, self.T -| L_rep));
            if (L_ctx_cap < 64) return res;

            var ctx_raw: [512]u8 = undefined;
            const ctx_len = buildTeacherContext(src_a, opt_b1, opt_b2, ctx_raw[0..L_ctx_cap]);
            if (ctx_len < 24) return res;
            const target_hop_text: ?[]const u8 = if (opt_b2) |b2| stripTagPrefix(b2) else if (opt_b1) |b1| stripTagPrefix(b1) else null;

            const K_syn: usize = @min(max_out, @min(@as(usize, 2), @min(kv.B_max, step_logits.len / 256)));
            if (K_syn == 0) return res;

            var hdrs: [2][128]u8 = undefined;
            var hdr_lens: [2]usize = .{ 0, 0 };
            const ttl_opt = extractDocTitleLine(src_a);
            // View 0: `#TAG\n[Title: ...\n]Question: ` (canonical titled view); View 1: `#TAG\nQuestion: ` (title-free view)
            for (0..K_syn) |k| {
                var hp: usize = 0;
                @memcpy(hdrs[k][0..ws.tag_len], tag_prefix[0..ws.tag_len]);
                hp += ws.tag_len;
                if (k == 0) {
                    if (ttl_opt) |ttl| {
                        if (hp + ttl.len + 1 + "Question: ".len + 48 <= L_rep and hp + ttl.len + 1 + "Question: ".len <= hdrs[k].len) {
                            @memcpy(hdrs[k][hp .. hp + ttl.len], ttl);
                            hp += ttl.len;
                            hdrs[k][hp] = '\n';
                            hp += 1;
                        }
                    }
                }
                const q_lit = "Question: ";
                @memcpy(hdrs[k][hp .. hp + q_lit.len], q_lit);
                hp += q_lit.len;
                hdr_lens[k] = hp;
            }

            const max_hdr: usize = if (K_syn == 2) @max(hdr_lens[0], hdr_lens[1]) else hdr_lens[0];
            if (max_hdr + 48 > L_rep) return res;
            const max_ctx_for_kv: usize = kv.T_max -| (max_hdr + 2 + 64);
            const ctx_use: usize = @min(ctx_len, @min(L_ctx_cap, max_ctx_for_kv));
            if (ctx_use < 24) return res;

            const L_pfx: usize = ctx_use + 2 + max_hdr;
            const L_gen: usize = @min(@as(usize, 144), @min(L_rep -| max_hdr, kv.T_max -| L_pfx));
            if (L_gen < 48) return res;
            const L_dec: usize = L_pfx + L_gen;
            if (L_dec > 1024) return res;

            var dec_buf: [2 * 1024]u8 = undefined;
            for (0..K_syn) |k| {
                const row = dec_buf[k * L_dec ..][0..L_dec];
                const ctx_k_len = L_pfx - 2 - hdr_lens[k];
                const cp_c = @min(ctx_use, ctx_k_len);
                @memcpy(row[0..cp_c], ctx_raw[0..cp_c]);
                if (ctx_k_len > cp_c) @memset(row[cp_c..ctx_k_len], ' ');
                row[ctx_k_len] = '\n';
                row[ctx_k_len + 1] = '\n';
                @memcpy(row[ctx_k_len + 2 .. L_pfx], hdrs[k][0..hdr_lens[k]]);
            }

            // Temporarily switch to immutable θ_0 (M = 0, AddonMoE off)
            const saved_p = self.model.params;
            const saved_p16 = self.model.opt.params_f16;
            const saved_ad = if (comptime M == bdet.Model) (if (self.model.moe) |*mo| (if (mo.addon) |ad| ad.active else false) else false) else false;
            const saved_cu = if (comptime M == bdet.Model) (if (self.model.chunk_utf8) |ca| ca.active else false) else false;
            self.model.params = p0;
            self.model.opt.params_f16 = p0_f16;
            if (p0_f16.ptr != 0) self.model.dev.bindParamsShadow(p0, p0_f16);
            if (comptime M == bdet.Model) {
                self.model.setAddonActive(false);
                self.model.setChunkUtf8Active(false);
            }
            defer {
                self.model.params = saved_p;
                self.model.opt.params_f16 = saved_p16;
                if (saved_p16.ptr != 0) self.model.dev.bindParamsShadow(saved_p, saved_p16);
                if (comptime M == bdet.Model) {
                    self.model.setAddonActive(saved_ad);
                    self.model.setChunkUtf8Active(saved_cu);
                }
            }

            try self.model.resetMem();
            var done: [2]bool = .{ false, false };
            var gen_lens: [2]usize = .{ L_gen, L_gen };
            var step_toks: [2]i32 = undefined;
            var pos_start: usize = 0;
            if (comptime M == bdet.Model) {
                if (L_pfx > 1 and L_pfx <= self.model.max_t) {
                    var pfx_toks: [2 * 1024]i32 = undefined;
                    for (0..K_syn) |k| {
                        pfx_toks[k * L_pfx] = @intCast(cfgmod.bos);
                        for (1..L_pfx) |p| pfx_toks[k * L_pfx + p] = dec_buf[k * L_dec + p - 1];
                    }
                    try self.model.forwardPrefillKv(kv, K_syn, L_pfx, pfx_toks[0 .. K_syn * L_pfx], false);
                    pos_start = L_pfx;
                }
            }
            for (pos_start..L_dec) |pos| {
                for (0..K_syn) |k| {
                    step_toks[k] = if (pos == 0) @intCast(cfgmod.bos) else dec_buf[k * L_dec + pos - 1];
                }
                try self.model.forwardDecodeStep(kv, K_syn, pos, step_toks[0..K_syn], false);
                if (pos >= L_pfx) {
                    try self.model.dev.download(f32, step_logits[0 .. K_syn * 256], self.model.logits.slice(0, K_syn * 256));
                    var all_done = true;
                    for (0..K_syn) |k| {
                        const t_k: f32 = if (k == 0) 0.0 else 0.55;
                        const b_out = sampleLogits(step_logits[k * 256 ..][0..256], t_k, false, rng);
                        dec_buf[k * L_dec + pos] = b_out;
                        if (!done[k]) {
                            const gl = pos - L_pfx + 1;
                            const gslice = dec_buf[k * L_dec + L_pfx ..][0..gl];
                            if (std.mem.indexOf(u8, gslice, "\nAnswer: ")) |am| {
                                const a0 = am + "\nAnswer: ".len;
                                if (gl > a0 + 3 and b_out == '\n') {
                                    done[k] = true;
                                    gen_lens[k] = gl;
                                }
                            }
                        }
                        if (!done[k]) all_done = false;
                    }
                    if (all_done) break;
                }
            }
            self.gen_bytes += K_syn * L_dec;

            var cand_seqs: [2][512]u8 = undefined;
            var verdicts: [2]SynthQaVerdict = undefined;
            var pass_idx: [2]usize = undefined;
            var n_pass: usize = 0;
            for (0..K_syn) |k| {
                res.n_tried += 1;
                const gl = @min(gen_lens[k], L_rep -| hdr_lens[k]);
                const slen = hdr_lens[k] + gl;
                @memset(cand_seqs[k][0..L_rep], ' ');
                @memcpy(cand_seqs[k][0..hdr_lens[k]], hdrs[k][0..hdr_lens[k]]);
                @memcpy(cand_seqs[k][hdr_lens[k]..slen], dec_buf[k * L_dec + L_pfx ..][0..gl]);
                const v = parseAndVerifySynthQa(cand_seqs[k][0..slen], ctx_raw[0..ctx_len], target_hop_text);
                verdicts[k] = v;
                if (!v.ok or v.ans_end > L_rep) {
                    switch (v.reject) {
                        .fmt, .none => res.n_rej_fmt += 1,
                        .echo => res.n_rej_echo += 1,
                        .ground => res.n_rej_ground += 1,
                    }
                    continue;
                }
                pass_idx[n_pass] = k;
                n_pass += 1;
            }
            if (n_pass == 0) return res;

            // Step A: In-context teacher forward pass `[ctx_pad (L_ctx_pad), cand_seq (L_rep)]` under θ_0 (M = 0)
            const L_ctx_pad: usize = ctx_use + 2;
            const L_tot: usize = L_ctx_pad + L_rep;
            if (n_pass * L_tot > self.inputs.len or n_pass * L_tot > self.model.max_n) return res;

            try self.model.resetMem();
            self.model.setShape(n_pass, L_tot);
            self.model.setMemMode(n_pass, L_tot, false);
            for (0..n_pass) |p| {
                const k = pass_idx[p];
                const v = verdicts[k];
                const t_end = @min(L_rep, v.ans_end + 1);
                const in_b = self.inputs[p * L_tot ..][0..L_tot];
                const tg_b = self.targets[p * L_tot ..][0..L_tot];
                in_b[0] = @intCast(cfgmod.bos);
                for (0..L_tot) |t| {
                    const ch: u8 = if (t < ctx_use)
                        ctx_raw[t]
                    else if (t < L_ctx_pad)
                        '\n'
                    else
                        cand_seqs[k][t - L_ctx_pad];
                    if (t >= L_ctx_pad) {
                        const rt = t - L_ctx_pad;
                        tg_b[t] = if (rt >= v.ans_start and rt < t_end) ch else -1;
                    } else {
                        tg_b[t] = -1;
                    }
                    if (t + 1 < L_tot) in_b[t + 1] = ch;
                }
            }
            try self.model.setBatch(self.inputs[0 .. n_pass * L_tot], self.targets[0 .. n_pass * L_tot]);
            try self.model.forward(false);
            try self.model.getLosses(self.losses[0 .. n_pass * L_tot]);

            const inv_ln2: f64 = 1.0 / @log(@as(f64, 2.0));
            var bpb_ctx: [2]f64 = .{ 99.0, 99.0 };
            for (0..n_pass) |p| {
                const k = pass_idx[p];
                const v = verdicts[k];
                var s_nll: f64 = 0;
                const an = v.ans_end - v.ans_start;
                for (v.ans_start..v.ans_end) |rt| s_nll += @as(f64, self.losses[p * L_tot + L_ctx_pad + rt]);
                bpb_ctx[p] = if (an > 0) (s_nll / @as(f64, @floatFromInt(an))) * inv_ln2 else 99.0;
                if (!is_unlearn) {
                    try self.model.dev.copy(f32, dst_tl.slice(p * L_rep * 256, L_rep * 256), self.model.logits.slice((p * L_tot + L_ctx_pad) * 256, L_rep * 256));
                }
            }

            // Step B: No-context baseline forward pass `[cand_seq (L_rep)]` under θ_0 (M = 0) -> Context Information Gain
            try self.model.resetMem();
            self.model.setShape(n_pass, L_rep);
            self.model.setMemMode(n_pass, L_rep, false);
            for (0..n_pass) |p| {
                const k = pass_idx[p];
                const v = verdicts[k];
                const t_end = @min(L_rep, v.ans_end + 1);
                const in_b = self.inputs[p * L_rep ..][0..L_rep];
                const tg_b = self.targets[p * L_rep ..][0..L_rep];
                in_b[0] = @intCast(cfgmod.bos);
                for (0..L_rep) |t| {
                    const ch = cand_seqs[k][t];
                    tg_b[t] = if (t >= v.ans_start and t < t_end) ch else -1;
                    if (t + 1 < L_rep) in_b[t + 1] = ch;
                }
            }
            try self.model.setBatch(self.inputs[0 .. n_pass * L_rep], self.targets[0 .. n_pass * L_rep]);
            try self.model.forward(false);
            try self.model.getLosses(self.losses[0 .. n_pass * L_rep]);

            var acc: usize = 0;
            for (0..n_pass) |p| {
                const k = pass_idx[p];
                const v = verdicts[k];
                var s_nll: f64 = 0;
                const an = v.ans_end - v.ans_start;
                for (v.ans_start..v.ans_end) |rt| s_nll += @as(f64, self.losses[p * L_rep + rt]);
                const bpb_no = if (an > 0) (s_nll / @as(f64, @floatFromInt(an))) * inv_ln2 else 0.0;
                if (bpb_ctx[p] > 1.8) {
                    res.n_rej_conf += 1;
                    continue;
                }
                const gain = bpb_no - bpb_ctx[p];
                if (gain < @as(f64, min_gain_bpb)) {
                    res.n_rej_gain += 1;
                    continue;
                }
                @memcpy(dst_bytes[acc * L_rep ..][0..L_rep], cand_seqs[k][0..L_rep]);
                dst_plens[acc] = v.ans_start;
                dst_tends[acc] = @min(L_rep, v.ans_end + 1);
                if (is_unlearn) {
                    try self.model.dev.copy(f32, dst_tl.slice(acc * L_rep * 256, L_rep * 256), self.model.logits.slice(p * L_rep * 256, L_rep * 256));
                } else if (acc != p) {
                    try self.model.dev.copy(f32, dst_tl.slice(acc * L_rep * 256, L_rep * 256), dst_tl.slice(p * L_rep * 256, L_rep * 256));
                }
                // N42/N42b Sleep-Time Rationale Distillation (exact 50/50 direct + rationale mix):
                // Strictly alternate accepted QA pairs between `#000000\nQuestion: <Q>\nRecall: <Facts>\nAnswer: <A>\n`
                // and direct `#000000\nQuestion: <Q>\nAnswer: <A>\n` so SlowMoE stays fluent in BOTH!
                var sample_src: []const u8 = cand_seqs[k][0..@min(L_rep, v.ans_end)];
                const make_rat: bool = use_rationale and self.rat_toggle;
                if (use_rationale) self.rat_toggle = !self.rat_toggle;
                if (make_rat) {
                    var rat_buf: [192]u8 = undefined;
                    const rat_len = buildGroundedRationale(src_a, opt_b1, opt_b2, &rat_buf);
                    var rat_seq: [512]u8 = undefined;
                    if (buildRationaleSeq(cand_seqs[k][0..L_rep], v.ans_start, v.ans_end, rat_buf[0..rat_len], L_rep, &rat_seq)) |rsp| {
                        const L_rt_tot: usize = if (is_unlearn) L_rep else L_ctx_pad + L_rep;
                        if (L_rt_tot <= self.inputs.len and L_rt_tot <= self.model.max_n) {
                            try self.model.resetMem();
                            self.model.setShape(1, L_rt_tot);
                            self.model.setMemMode(1, L_rt_tot, false);
                            self.inputs[0] = @intCast(cfgmod.bos);
                            const off_r: usize = if (is_unlearn) 0 else L_ctx_pad;
                            for (0..L_rt_tot) |t| {
                                const ch: u8 = if (t < off_r) (if (t < ctx_use) ctx_raw[t] else '\n') else rat_seq[t - off_r];
                                if (t >= off_r) {
                                    const rt = t - off_r;
                                    self.targets[t] = if (rt >= rsp.recall_start and rt < @min(L_rep, rsp.ans_end + 1)) ch else -1;
                                } else {
                                    self.targets[t] = -1;
                                }
                                if (t + 1 < L_rt_tot) self.inputs[t + 1] = ch;
                            }
                            try self.model.setBatch(self.inputs[0..L_rt_tot], self.targets[0..L_rt_tot]);
                            try self.model.forward(false);
                            try self.model.dev.copy(f32, dst_tl.slice(acc * L_rep * 256, L_rep * 256), self.model.logits.slice(off_r * 256, L_rep * 256));
                            @memcpy(dst_bytes[acc * L_rep ..][0..L_rep], rat_seq[0..L_rep]);
                            dst_plens[acc] = rsp.recall_start;
                            dst_tends[acc] = @min(L_rep, rsp.ans_end + 1);
                            res.n_rationales += 1;
                            sample_src = dst_bytes[acc * L_rep ..][0..@min(L_rep, rsp.ans_end)];
                        }
                    }
                }
                res.gain_sum += gain;
                if (v.target_hop_hit) res.n_bridge_grounded += 1;
                if (acc == 0) {
                    const sl = @min(res.sample_buf.len, sample_src.len);
                    @memcpy(res.sample_buf[0..sl], sample_src[0..sl]);
                    res.sample_len = sl;
                }
                acc += 1;
            }
            res.n_accepted = acc;
            return res;
        }

        /// N41 compute in-context teacher logits `f(student_seq | [A, B, (C)]; θ_0, M = 0)` for a declarative bridge slice.
        fn computeCtxTeacherLogits(
            self: *Self,
            src_a: []const u8,
            opt_b1: ?[]const u8,
            opt_b2: ?[]const u8,
            student_seq: []const u8,
            p_len: usize,
            p0: ops.Buf,
            p0_f16: gpu.Buffer(u16),
            dst_tl: ops.Buf,
        ) !bool {
            const L_rep = student_seq.len;
            const L_ctx_cap: usize = @min(@as(usize, 464), @min(self.N, self.T -| L_rep));
            if (L_ctx_cap < 64) return false;
            var ctx_raw: [512]u8 = undefined;
            const ctx_len = buildTeacherContext(src_a, opt_b1, opt_b2, ctx_raw[0..L_ctx_cap]);
            if (ctx_len < 24) return false;
            const L_ctx_pad = ctx_len + 2;
            const L_tot = L_ctx_pad + L_rep;
            if (L_tot > self.inputs.len or L_tot > self.model.max_n) return false;

            const saved_p = self.model.params;
            const saved_p16 = self.model.opt.params_f16;
            const saved_ad = if (comptime M == bdet.Model) (if (self.model.moe) |*mo| (if (mo.addon) |ad| ad.active else false) else false) else false;
            const saved_cu = if (comptime M == bdet.Model) (if (self.model.chunk_utf8) |ca| ca.active else false) else false;
            self.model.params = p0;
            self.model.opt.params_f16 = p0_f16;
            if (p0_f16.ptr != 0) self.model.dev.bindParamsShadow(p0, p0_f16);
            if (comptime M == bdet.Model) {
                self.model.setAddonActive(false);
                self.model.setChunkUtf8Active(false);
            }
            defer {
                self.model.params = saved_p;
                self.model.opt.params_f16 = saved_p16;
                if (saved_p16.ptr != 0) self.model.dev.bindParamsShadow(saved_p, saved_p16);
                if (comptime M == bdet.Model) {
                    self.model.setAddonActive(saved_ad);
                    self.model.setChunkUtf8Active(saved_cu);
                }
            }

            try self.model.resetMem();
            self.model.setShape(1, L_tot);
            self.model.setMemMode(1, L_tot, false);
            self.inputs[0] = @intCast(cfgmod.bos);
            for (0..L_tot) |t| {
                const ch: u8 = if (t < ctx_len) ctx_raw[t] else if (t < L_ctx_pad) '\n' else student_seq[t - L_ctx_pad];
                if (t >= L_ctx_pad) {
                    const rt = t - L_ctx_pad;
                    self.targets[t] = if (rt < p_len) -1 else ch;
                } else {
                    self.targets[t] = -1;
                }
                if (t + 1 < L_tot) self.inputs[t + 1] = ch;
            }
            try self.model.setBatch(self.inputs[0..L_tot], self.targets[0..L_tot]);
            try self.model.forward(false);
            try self.model.dev.copy(f32, dst_tl.slice(0, L_rep * 256), self.model.logits.slice(L_ctx_pad * 256, L_rep * 256));
            return true;
        }

        /// Score probes (forward only) in batches of B; results into `out`. `prefix[x]`, if given and
        /// not null, replaces the first half of probe ids[x] by that stream document (`retrieve`).
        fn scoreProbes(self: *Self, ids: []const usize, results: []Tally, prefix: ?[]const ?usize, fm_state: ?ops.Buf, probes_info: []const ProbeInfo, epi_store: ?*const episodic.Store, epi_gate_fm: bool, epi_moe_scale: f32) !void {
            const W = 2 * self.N;
            if (fm_state) |ms| {
                const max_b_model: usize = if (comptime M == bdet.Model) self.model.max_b else self.model.fm.max_streams;
                const b_ctx_max: usize = @min(@as(usize, 64), @min(max_b_model, self.model.max_n / self.T));
                const b_mem_max: usize = @min(@as(usize, 64), @min(@min(self.model.fm.max_streams, max_b_model), self.model.max_n / self.N));
                var batch_idx: [64]usize = undefined;

                // Pass 1: batched ctx / ctx_control probes (M = 0, length T = 2*N)
                var pos: usize = 0;
                while (pos < ids.len) {
                    var n: usize = 0;
                    while (pos < ids.len and n < b_ctx_max) : (pos += 1) {
                        const p = ids[pos];
                        if (probes_info[p].variant == .ctx or probes_info[p].variant == .ctx_control) {
                            batch_idx[n] = pos;
                            n += 1;
                        }
                    }
                    if (n == 0) break;
                    try self.model.resetMem();
                    self.model.setShape(n, self.T);
                    self.model.setMemMode(n, self.T, false);
                    for (0..n) |b| {
                        const p = ids[batch_idx[b]];
                        self.setSlot(b, self.probe[p * W ..][0..self.N], self.probe[p * W + self.N ..][0..self.N], false, true);
                    }
                    try self.model.setBatch(self.inputs[0 .. n * self.T], self.targets[0 .. n * self.T]);
                    try self.model.forward(false);
                    try self.model.getLosses(self.losses[0 .. n * self.T]);
                    for (0..n) |b| {
                        const orig = batch_idx[b];
                        const p = ids[orig];
                        results[orig] = self.tally(b, 1, self.probe_nll[p * W + self.N ..], self.probe_cls[p * W + self.N ..]);
                    }
                    self.bytes_scored += n * self.N;
                }

                // Pass 2a: batched after / never probes WITHOUT episodic prefix (replicated M = ms, length N)
                pos = 0;
                while (pos < ids.len) {
                    var n: usize = 0;
                    while (pos < ids.len and n < b_mem_max) : (pos += 1) {
                        const p = ids[pos];
                        if (probes_info[p].variant == .ctx or probes_info[p].variant == .ctx_control) continue;
                        if (epi_store) |es| {
                            const tg = ws.parseTag(self.probe[p * W + self.N ..][0..self.N]) catch null;
                            if (tg != null and es.queryTag(tg.?) != null) continue;
                        }
                        batch_idx[n] = pos;
                        n += 1;
                    }
                    if (n == 0) break;
                    try self.replicateMem(ms, n);
                    self.model.setShape(n, self.N);
                    self.model.setMemMode(n, self.N, false);
                    for (0..n) |b| {
                        const p = ids[batch_idx[b]];
                        self.setSingleDocSlot(b, self.probe[p * W + self.N ..][0..self.N]);
                    }
                    try self.model.setBatch(self.inputs[0 .. n * self.N], self.targets[0 .. n * self.N]);
                    try self.model.forward(false);
                    try self.model.getLosses(self.losses[0 .. n * self.N]);
                    for (0..n) |b| {
                        const orig = batch_idx[b];
                        const p = ids[orig];
                        results[orig] = self.tallyAt(b * self.N, self.probe_nll[p * W + self.N ..], self.probe_cls[p * W + self.N ..]);
                    }
                    self.bytes_scored += n * self.N;
                }

                // Pass 2b: batched after / never probes WITH strictly causal episodic prefix (replicated M = ms, length L_ep + N)
                if (epi_store) |es| {
                    const L_ep = es.epi_bytes;
                    const L_tot = L_ep + self.N;
                    const b_epi_max: usize = @max(@as(usize, 1), @min(@as(usize, 64), @min(@min(self.model.fm.max_streams, max_b_model), self.model.max_n / L_tot)));
                    var ep_slices: [64][]const u8 = undefined;
                    pos = 0;
                    while (pos < ids.len) {
                        var n: usize = 0;
                        while (pos < ids.len and n < b_epi_max) : (pos += 1) {
                            const p = ids[pos];
                            if (probes_info[p].variant == .ctx or probes_info[p].variant == .ctx_control) continue;
                            const tg = ws.parseTag(self.probe[p * W + self.N ..][0..self.N]) catch null;
                            const m_ep = if (tg) |t_id| es.queryTag(t_id) else null;
                            if (m_ep) |hit| {
                                if (hit.data.len == L_ep) {
                                    batch_idx[n] = pos;
                                    ep_slices[n] = hit.data;
                                    n += 1;
                                }
                            }
                        }
                        if (n == 0) break;
                        if (epi_gate_fm) try self.model.resetMem() else try self.replicateMem(ms, n);
                        self.model.setShape(n, L_tot);
                        self.model.setMemMode(n, L_tot, false);
                        for (0..n) |b| {
                            const p = ids[batch_idx[b]];
                            self.setPrefixDocSlot(b, ep_slices[b], self.probe[p * W + self.N ..][0..self.N]);
                        }
                        try self.model.setBatch(self.inputs[0 .. n * L_tot], self.targets[0 .. n * L_tot]);
                        const use_lerp = try self.syncEpiParams();
                        const saved_p = self.model.params;
                        const saved_p16 = self.model.opt.params_f16;
                        if (use_lerp) {
                            self.model.params = self.params_epi.?;
                            self.model.opt.params_f16 = self.params_epi_f16;
                            if (self.params_epi_f16.ptr != 0) self.model.dev.bindParamsShadow(self.params_epi.?, self.params_epi_f16);
                            if (comptime M == bdet.Model) if (self.epi_delta_alpha == 0.0) self.model.setAddonActive(false);
                        }
                        if (comptime M == bdet.Model) self.model.setMoeScale(epi_moe_scale);
                        defer {
                            if (comptime M == bdet.Model) self.model.setMoeScale(1.0);
                            if (use_lerp) {
                                self.model.params = saved_p;
                                self.model.opt.params_f16 = saved_p16;
                                if (saved_p16.ptr != 0) self.model.dev.bindParamsShadow(saved_p, saved_p16);
                                if (comptime M == bdet.Model) if (self.epi_delta_alpha == 0.0) self.model.setAddonActive(true);
                            }
                        }
                        try self.model.forward(false);
                        try self.model.getLosses(self.losses[0 .. n * L_tot]);
                        for (0..n) |b| {
                            const orig = batch_idx[b];
                            const p = ids[orig];
                            results[orig] = self.tallyAt(b * L_tot + L_ep, self.probe_nll[p * W + self.N ..], self.probe_cls[p * W + self.N ..]);
                        }
                        self.bytes_scored += n * self.N;
                    }
                }
                return;
            }
            var out = results;
            var i: usize = 0;
            while (i < ids.len) {
                const n = @min(self.B, ids.len - i);
                for (0..self.B) |b| {
                    if (b < n) {
                        const p = ids[i + b];
                        const pre = if (prefix) |px| px[i + b] else null;
                        const first = if (pre) |d| self.streamDoc(d) else self.probe[p * W ..][0..self.N];
                        self.setSlot(b, first, self.probe[p * W + self.N ..][0..self.N], false, true);
                    } else self.maskSlot(b);
                }
                try self.model.setBatch(self.inputs, self.targets);
                try self.model.forward(false);
                try self.model.getLosses(self.losses);
                for (0..n) |b| {
                    const p = ids[i + b];
                    out[b] = self.tally(b, 1, self.probe_nll[p * W + self.N ..], self.probe_cls[p * W + self.N ..]);
                }
                self.bytes_scored += n * self.N;
                i += n;
                out = out[n..];
            }
        }
    };
}

pub fn run(gpa: std.mem.Allocator, io: Io, o: Options, log: *Io.Writer) !void {
    // ---- meta-trained run ----
    const Summary = struct {
        data_dir: []const u8,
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
            bytes_per_chunk: f64 = 4,
            chunks1_per_chunk2: f64 = 4,
            aux: ?auxmod.SummaryAux = null,
            mem: ?fastmem.SummaryMem = null,
            moe: ?slowmoe.SummaryMoe = null,
        },
    };
    const sum_text = try readFile(gpa, io, "runs/{s}/summary.json", .{o.meta_run});
    defer gpa.free(sum_text);
    const parsed = try std.json.parseFromSlice(Summary, gpa, sum_text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const m = parsed.value.model;
    const data = o.data_dir orelse parsed.value.data_dir;
    if (std.mem.eql(u8, m.arch, "flat")) {
        var c: Config = .{ .d_model = m.d_model, .n_layers = m.n_layers, .n_heads = m.n_heads, .d_ff = m.d_ff, .seq_len = m.seq_len, .aux = try auxmod.SummaryAux.config(m.aux), .mem = fastmem.SummaryMem.toConfig(m.mem) };
        c.context = switch (m.context) {
            .integer => |w| @intCast(w),
            else => null,
        };
        try c.validate();
        try runWithModel(gpt.Model, c, train.forwardFlopsPerByte(c), c.n_layers, gpa, io, o, data, log);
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
        const bpc = if (m.bytes_per_chunk > 1.0) m.bytes_per_chunk else @as(f64, c.target_ratio);
        const c1c2 = if (m.chunks1_per_chunk2 > 1.0) m.chunks1_per_chunk2 else @as(f64, c.target_ratio2);
        try runWithModel(bdet.Model, c, bdet_cfg.forwardFlopsPerByte2(c, bpc, c1c2), c.main_layers, gpa, io, o, data, log);
    } else return error.NotFlat;
}

fn runWithModel(comptime M: type, c: anytype, fwd: f64, mem_stack_layers: u32, gpa: std.mem.Allocator, io: Io, o: Options, data: []const u8, log: *Io.Writer) !void {
    const uses_mem = o.method == .fastmem or o.method == .consolidate;
    if (uses_mem and !c.mem.enabled()) {
        std.log.err("online --method {s} requires a meta run trained with --mem-heads > 0", .{@tagName(o.method)});
        return error.InvalidConfig;
    }
    const T: usize = c.seq_len;
    if (T % 2 != 0) return error.BadDataFile;
    const N = T / 2;
    const is_dream = (o.replay_mode == .dream or o.replay_mode == .dream_cur);
    const has_cur = (o.replay_mode == .cur or o.replay_mode == .gen_cur or o.replay_mode == .dream_cur);
    const uses_world_store = (o.replay_mode == .gen or o.replay_mode == .gen_cur or o.cur_title_cue or (o.revision_unlearn > 0 and o.cue_bytes > ws.tag_len));
    const cue_len_cfg: usize = if (uses_world_store) @max(ws.tag_len, @min(o.cue_bytes, max_cue_bytes)) else 0;
    if (o.method == .consolidate) {
        try o.addon.validate();
        const min_rep_len = if (uses_world_store) cue_len_cfg else ws.tag_len;
        const moe_ok = if (comptime M == bdet.Model) c.moe.enabled() else false;
        const addon_ok = if (comptime M == bdet.Model) (o.addon.enabled() and c.moe.enabled() and c.moe.topic_ema > 0.0) else false;
        if (o.replay_len <= min_rep_len or o.replay_len > N or o.replay_seqs == 0 or o.cur_slices == 0 or o.consolidate_every == 0 or o.dream_refresh == 0 or o.distill_temp <= 0 or o.distill_alpha < 0 or o.distill_alpha > 1 or o.release_decay < 0 or o.release_decay > 1 or o.kl_thresh < 0 or o.surp_thresh < 0 or o.dream_cfg < 0 or o.anchor_clip < 0 or o.self_anchor_frac < 0 or o.self_anchor_frac > 1 or o.self_anchor_cfg < 0 or o.expert_stiff < 0 or o.expert_stiff_thresh < 0 or o.expert_stiff_power <= 0 or (o.expert_stiff > 0 and (o.consolidate_scope != .main_moe or !moe_ok)) or o.router_free_reg < 0 or o.router_lr_scale <= 0 or o.router_clip < 0 or o.epi_moe_scale < 0 or o.epi_delta_alpha < 0 or o.epi_delta_alpha > 1 or o.revision_unstiff < 0 or o.revision_unstiff > 1 or o.evict_unstiff < 0 or o.evict_unstiff > 1 or o.revision_unlearn < 0 or (o.router_adapt and (o.consolidate_scope != .main_moe or !moe_ok)) or (o.addon.enabled() and !addon_ok) or (o.consolidate_scope == .addon_only and !addon_ok) or (uses_world_store and (o.cue_bytes < ws.tag_len or o.cue_bytes > max_cue_bytes))) {
            std.log.err("invalid consolidation parameters", .{});
            return error.InvalidConfig;
        }
    }
    if (o.epi_cap > 0 and (o.epi_bytes < ws.tag_len or o.epi_bytes > N)) {
        std.log.err("invalid episodic store parameters: epi_bytes={d} (must be in [{d}, {d}])", .{ o.epi_bytes, ws.tag_len, N });
        return error.InvalidConfig;
    }
    const sch = o.schedule;

    // ---- stream, probes, events ----
    const stream = try readFile(gpa, io, "{s}/stream_{s}.bytes", .{ data, sch });
    defer gpa.free(stream);
    const stream_nll_raw = try readFile(gpa, io, "{s}/stream_{s}.nll", .{ data, sch });
    defer gpa.free(stream_nll_raw);
    const stream_cls = try readFile(gpa, io, "{s}/stream_{s}.cls", .{ data, sch });
    defer gpa.free(stream_cls);
    const probe = try readFile(gpa, io, "{s}/probe_{s}.bytes", .{ data, sch });
    defer gpa.free(probe);
    const probe_nll_raw = try readFile(gpa, io, "{s}/probe_{s}.nll", .{ data, sch });
    defer gpa.free(probe_nll_raw);
    const probe_cls = try readFile(gpa, io, "{s}/probe_{s}.cls", .{ data, sch });
    defer gpa.free(probe_cls);
    if (stream.len % N != 0 or probe.len % T != 0 or stream_nll_raw.len != 4 * stream.len or stream_cls.len != stream.len or probe_nll_raw.len != 4 * probe.len or probe_cls.len != probe.len) return error.BadDataFile;
    const stream_nll = try gpa.alloc(f32, stream.len);
    defer gpa.free(stream_nll);
    @memcpy(std.mem.sliceAsBytes(stream_nll), stream_nll_raw);
    const probe_nll = try gpa.alloc(f32, probe.len);
    defer gpa.free(probe_nll);
    @memcpy(std.mem.sliceAsBytes(probe_nll), probe_nll_raw);

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const docs_rows = try csvRows(arena, try readFile(arena, io, "{s}/stream_{s}.docs.csv", .{ data, sch }));
    const probe_rows = try csvRows(arena, try readFile(arena, io, "{s}/probe_{s}.csv", .{ data, sch }));
    const event_rows = try csvRows(arena, try readFile(arena, io, "{s}/events_{s}.csv", .{ data, sch }));
    const S = stream.len / N;
    const P = probe.len / T;
    if (docs_rows.len != S or probe_rows.len != P) return error.BadDataFile;
    const docs = try arena.alloc(StreamDoc, S);
    for (docs_rows, docs) |r, *d| d.* = .{ .world = try int(r[1]), .kind = try kindOf(r[2]), .k = try int(r[3]), .gap = try int(r[5]) };
    const probes = try arena.alloc(ProbeInfo, P);
    for (probe_rows, probes) |r, *p| p.* = .{
        .world = try int(r[1]),
        .kind = try kindOf(r[2]),
        .variant = std.meta.stringToEnum(ws.ProbeVariant, r[3]) orelse return error.BadDataFile,
        .intro_doc = if (r[6].len > 0) try int(r[6]) else null,
    };
    const events = try arena.alloc(EventInfo, event_rows.len);
    for (event_rows, events) |r, *e| e.* = .{
        .after_doc = try int(r[1]),
        .kind = std.meta.stringToEnum(ws.EventKind, r[2]) orelse return error.BadDataFile,
        .world = if (r[3].len > 0) try int(r[3]) else null,
        .delay = if (r[4].len > 0) @intCast(try int(r[4])) else 0,
    };

    // ---- device and model ----
    const B: usize = if (o.method == .replay) 1 + o.replay_batch else if (o.method == .consolidate) 2 else 1;
    var dev = try gpu.Device.init(gpa, io);
    defer dev.deinit();
    if (!o.tf32) try dev.setTf32(false) else if (o.fp16) try dev.setFp16Tc(true);
    const B_alloc: usize = blk: {
        if (uses_mem and comptime M == bdet.Model) {
            if (dev.memInfo()) |mi| {
                // N28 exact architecture-aware VRAM budget so both 145M (d=384) and 340M+ (d=512)
                // auto-size safely on L4/A100/T4 while keeping training `b_step_max <= 2*B` bit-identical.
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
                const fixed_b: u64 = (p_dense + p_moe + 500_000) * 30 + 3_500_000_000;
                const n1: u64 = T;
                const st_b: u64 = (l_tot + 4) * n1 * d_u * 4 + l_tot * n1 * (28 * d_u + 6 * ff_u + 4 * h_u + 8);
                const ws_b: u64 = n1 * (54 * d_u + 6 * ff_u + 4 * h_u + 1060);
                const moe_b: u64 = if (c.moe.enabled()) l_hi * n1 * (4 * e_u + 12 * k_u + 8 * k_u * de_u + 4 * k_u * d_u) + n1 * (8 * e_u + 8 * d_u + 12 * k_u * d_u + 4 * k_u * de_u + 4 * k_u) else 0;
                const fm_b: u64 = if (c.mem.enabled()) n1 * (8 * d_u + 12 * @as(u64, c.mem.heads) + 4096) else 0;
                const act_per_b: u64 = @max(@as(u64, 1), st_b + ws_b + moe_b + fm_b);
                if (mi.free > fixed_b) {
                    const fit: usize = @intCast((mi.free - fixed_b) / act_per_b);
                    break :blk @max(B, @min(@as(usize, 12), fit));
                }
            } else |_| {}
        }
        break :blk B;
    };
    var model = try M.init(gpa, &dev, c, B_alloc);
    defer model.deinit();
    const params_name = o.params_file orelse "params.bin";
    const params_raw = try readFile(gpa, io, "runs/{s}/{s}", .{ o.meta_run, params_name });
    defer gpa.free(params_raw);
    if (params_raw.len != model.paramTotal() * @sizeOf(f32)) return error.ParamMismatch;
    const params = try gpa.alloc(f32, model.paramTotal());
    defer gpa.free(params);
    @memcpy(std.mem.sliceAsBytes(params), params_raw);
    try model.setParams(params);

    const inputs = try gpa.alloc(i32, B_alloc * T);
    defer gpa.free(inputs);
    const targets = try gpa.alloc(i32, B_alloc * T);
    defer gpa.free(targets);
    const losses = try gpa.alloc(f32, B_alloc * T);
    defer gpa.free(losses);
    var drv: Driver(M) = .{
        .gpa = gpa,
        .model = &model,
        .B = B,
        .T = T,
        .N = N,
        .inputs = inputs,
        .targets = targets,
        .losses = losses,
        .stream = stream,
        .stream_nll = stream_nll,
        .stream_cls = stream_cls,
        .probe = probe,
        .probe_nll = probe_nll,
        .probe_cls = probe_cls,
    };
    var hp: ops.AdamW = .{ .lr = o.lr, .weight_decay = o.weight_decay, .clip = o.clip, .sparse = o.sparse_adamw };
    var updates: u64 = 0;
    const learn = o.method == .ogd or o.method == .replay;
    var m_stream: ?ops.Buf = null;
    defer if (m_stream) |ms| dev.free(ms);
    if (uses_mem) {
        m_stream = try dev.alloc(f32, c.mem.stateElems());
        try dev.zero(f32, m_stream.?);
    }

    // ---- N5/N7/N9/N12 consolidation buffers & diagnostics ----
    const R_rep: usize = if (o.method == .consolidate) (if (o.replay_mode == .cur) @max(@as(usize, 1), o.cur_slices) else o.replay_seqs) else 0;
    const L_rep: usize = if (o.method == .consolidate) o.replay_len else 0;
    const max_b_model: usize = if (comptime M == bdet.Model) model.max_b else model.fm.max_streams;
    // Keep distillation mini-batch capped at 2*B (=4) so replay:anchor ratio matches N7/N8 exactly,
    // while allowing generateReplay to batch up to max_b_model (=8 on B-det) dreams in one GPU pass.
    const b_gen_cap: usize = if (o.method == .consolidate) @max(@as(usize, 1), @min(max_b_model, @min(model.fm.max_streams, model.max_n / L_rep))) else 1;
    const b_step_max: usize = if (o.method == .consolidate) @min(2 * B, b_gen_cap) else 1;
    const A_anc: usize = if (o.method == .consolidate and o.anchor_seqs > 0) @min(o.anchor_seqs, if (b_step_max > 1) b_step_max - 1 else 0) else 0;
    const P_anc: usize = if (A_anc > 0) @max(@as(usize, 16), A_anc * 8) else 0;
    const KvCacheT = if (comptime M == bdet.Model) bdet.KvCache else stackmod.KvCache;
    var kv_cache: ?KvCacheT = null;
    defer if (kv_cache) |*kv| kv.deinit();
    var kv_ref_cache: ?KvCacheT = null;
    defer if (kv_ref_cache) |*kv| kv.deinit();
    const n_self_anc: usize = if (P_anc > 0 and o.self_anchor_frac > 0.0)
        @min(P_anc, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(P_anc)) * @as(f64, o.self_anchor_frac)))))
    else
        0;
    const n_base_anc: usize = P_anc - n_self_anc;
    const n_init_anc: usize = P_anc;
    if (o.method == .consolidate) {
        const kv_b_max: usize = @max(@as(usize, 1), @min(@as(usize, 16), @min(b_gen_cap, @max(R_rep, P_anc))));
        var kv_t_max: usize = if (comptime M == bdet.Model) (if (o.addon.enabled() and o.addon.center) @max(L_rep, @min(@as(usize, 512) + ws.tag_len, N)) else L_rep) else L_rep;
        if (o.sleep_synth) kv_t_max = @max(kv_t_max, @min(T, @as(usize, 512) + L_rep));
        kv_cache = try model.initKvCache(kv_b_max, kv_t_max);
        if (o.dream_cfg > 0.0 or (n_self_anc > 0 and o.self_anchor_cfg > 0.0) or o.revision_unlearn > 0.0) {
            kv_ref_cache = try model.initKvCache(kv_b_max, L_rep);
        }
    }
    const need_p0 = o.method == .consolidate and (o.anchor_wd > 0 or o.lower_anchor_wd > 0 or o.anchor_clip > 0 or o.router_clip > 0 or o.expert_stiff > 0 or o.epi_copy_anchor or (o.epi_cap > 0 and o.epi_delta_alpha < 1.0) or o.revision_unlearn > 0 or o.auto_contradict or (o.bridge_consolidate and o.bridge_semantic) or o.sleep_synth or o.ctx_distill_bridge or o.mem_ctrl != null or o.ctrl_dump != null or (o.anchor_refresh > 0 and P_anc > 0) or (o.dream_cfg > 0 and (o.dream_ref == .init or o.dream_ref == .mix)));
    var params_0: ?ops.Buf = null;
    defer if (params_0) |p0| dev.free(p0);
    var params_0_f16: gpu.Buffer(u16) = .{};
    defer if (params_0_f16.ptr != 0) dev.free(params_0_f16);
    var params_epi: ?ops.Buf = null;
    defer if (params_epi) |pe| dev.free(pe);
    var params_epi_f16: gpu.Buffer(u16) = .{};
    defer if (params_epi_f16.ptr != 0) dev.free(params_epi_f16);
    if (need_p0) {
        params_0 = try dev.alloc(f32, model.paramTotal());
        try dev.upload(f32, params_0.?, params);
        if (model.opt.params_f16.ptr != 0) {
            params_0_f16 = try dev.alloc(u16, model.paramTotal());
            try dev.copy(u16, params_0_f16, model.opt.params_f16);
        }
        if (o.epi_cap > 0 and o.epi_delta_alpha < 1.0) {
            params_epi = try dev.alloc(f32, model.paramTotal());
            if (model.opt.params_f16.ptr != 0) {
                params_epi_f16 = try dev.alloc(u16, model.paramTotal());
            }
            drv.params_0 = params_0;
            drv.params_epi = params_epi;
            drv.params_epi_f16 = params_epi_f16;
            drv.epi_delta_alpha = o.epi_delta_alpha;
        }
    }

    // N22 zero-initialized prototype-routed additive LoRA-MoE domain bank (`AddonMoE`)
    var addon_moe: ?addonmod.AddonMoE = null;
    defer if (addon_moe) |*am| am.deinit();
    var addon_topics_h: [][]f32 = &.{};
    if (comptime M == bdet.Model) {
        if (o.method == .consolidate and o.addon.enabled()) {
            addon_moe = try addonmod.AddonMoE.init(gpa, &dev, o.addon, model.lay.moe.len, c.d_model, model.max_n, o.seed);
            model.attachAddon(&addon_moe.?);
            addon_topics_h = try arena.alloc([]f32, model.lay.moe.len);
            for (addon_topics_h) |*sl| sl.* = try arena.alloc(f32, c.d_model);
        }
    }
    // N42 script-adaptive UTF-8 byte-chunking transition adapter (`ChunkUtf8Adapter`, 1 KB, ASCII locked to 0)
    var chunk_utf8: ?bdet.ChunkUtf8Adapter = null;
    defer if (chunk_utf8) |*ca| ca.deinit();
    if (comptime M == bdet.Model) {
        if (o.method == .consolidate and o.chunk_utf8_adapt) {
            chunk_utf8 = try bdet.ChunkUtf8Adapter.init(&dev, o.chunk_utf8_lr, 0.6, o.chunk_utf8_ratio_weight);
            model.setChunkUtf8Adapter(&chunk_utf8.?);
        }
    }
    var con_rev_unlearn_cycles: u64 = 0;
    // N42 autonomous tag-free contradiction detection diagnostics
    var auto_contra_cands: u64 = 0;
    var auto_contra_dups: u64 = 0;
    var auto_contra_low_surp: u64 = 0;
    var auto_contra_confirmed: u64 = 0;
    var auto_contra_superseded: u64 = 0;
    var auto_contra_tp: u64 = 0;
    var auto_contra_fp: u64 = 0;
    var auto_contra_fn: u64 = 0;
    var auto_contra_surp_sum: f64 = 0;
    var con_bridge_links: u64 = 0;
    var con_bridge_hop3: u64 = 0;
    var con_bridge_rev_links: u64 = 0;
    var con_bridge_sem_links: u64 = 0;
    var con_bridge_unlearns: u64 = 0;
    var con_bridge_ctx_distilled: u64 = 0;
    // N41 sleep-time QA synthesis diagnostics
    var synth_tried: u64 = 0;
    var synth_accepted: u64 = 0;
    var synth_rej_fmt: u64 = 0;
    var synth_rej_echo: u64 = 0;
    var synth_rej_ground: u64 = 0;
    var synth_rej_conf: u64 = 0;
    var synth_rej_gain: u64 = 0;
    var synth_bridge_grounded: u64 = 0;
    var synth_rationales: u64 = 0;
    var synth_evict_accepted: u64 = 0;
    var synth_rev_unlearns: u64 = 0;
    var synth_gain_sum: f64 = 0;
    var synth_logged_samples: u64 = 0;
    var addon_id_skips: u64 = 0;
    var moe_stiff_d: ?ops.Buf = null;
    defer if (moe_stiff_d) |sb| dev.free(sb);
    const moe_stiff_len: usize = if (comptime M == bdet.Model) (if (o.method == .consolidate and o.expert_stiff > 0 and c.moe.enabled()) model.lay.moe.len * @as(usize, c.moe.experts) else 0) else 0;
    const moe_stiff_h = try arena.alloc(f32, moe_stiff_len);
    if (moe_stiff_len > 0) {
        moe_stiff_d = try dev.alloc(f32, moe_stiff_len);
    }
    var con_stiff_mean_last: f64 = 1.0;
    var con_stiff_min_last: f64 = 1.0;
    var con_stiff_free_last: f64 = 1.0;
    var meta_plast: MetaPlasticityController = .{};
    const anc_kl_h = try arena.alloc(f32, if (o.auto_plasticity and A_anc > 0) A_anc * L_rep else 0);

    // N19 hybrid episodic store (optional; strictly causal, honestly counted in stored_bytes).
    var epi_store: ?episodic.Store = null;
    defer if (epi_store) |*es| es.deinit();
    if (uses_mem and o.epi_cap > 0) {
        epi_store = try episodic.Store.init(gpa, o.epi_cap, o.epi_bytes, o.epi_policy, o.epi_key);
    }
    // N39 optional frozen-θ_0 contrastive keyers for Z-verified semantic sleep-time bridge consolidation
    var sem_keyer: ?keyer.Keyer = if (o.bridge_consolidate and o.bridge_semantic and epi_store != null and o.epi_keyer != null)
        try keyer.Keyer.load(gpa, io, o.epi_keyer.?)
    else
        null;
    defer if (sem_keyer) |*sk| sk.deinit();
    var mv_keyer_opt: ?keyer.Keyer = if (o.bridge_consolidate and o.bridge_semantic and epi_store != null and o.epi_mv_keyer != null)
        try keyer.Keyer.load(gpa, io, o.epi_mv_keyer.?)
    else
        null;
    defer if (mv_keyer_opt) |*mk| mk.deinit();
    const bridge_mv_sk: ?*const keyer.Keyer = if (mv_keyer_opt) |*mk| mk else if (sem_keyer) |*sk| sk else null;
    const bridge_doc_strip: bool = if (sem_keyer) |*sk| sk.strip_templates else false;
    const bridge_mv_strip: bool = if (bridge_mv_sk) |mk| mk.strip_templates else bridge_doc_strip;
    const bridge_emode: u8 = if (sem_keyer) |*sk| sk.embed_mode else 0;
    const bridge_raw_dim: usize = if (bridge_emode == 2 and (comptime M == bdet.Model) and c.mem.enabled()) 2 * @as(usize, c.d_model) else c.d_model;
    const bridge_emb_dim: usize = if (sem_keyer) |*sk| blk: {
        if (sk.d_in != bridge_raw_dim) return error.ParamMismatch;
        break :blk sk.d_out;
    } else 0;
    const bridge_mv_emode: u8 = if (bridge_mv_sk) |mk| mk.embed_mode else bridge_emode;
    const bridge_mv_raw_dim: usize = if (bridge_mv_emode == 2 and (comptime M == bdet.Model) and c.mem.enabled()) 2 * @as(usize, c.d_model) else c.d_model;
    const bridge_mv_dim: usize = if (bridge_mv_sk) |mk| blk: {
        if (mk.d_in != bridge_mv_raw_dim) return error.ParamMismatch;
        break :blk mk.d_out;
    } else 0;
    const bridge_mv_k: usize = if ((comptime M == bdet.Model) and bridge_mv_dim > 0)
        (if (o.epi_mv_k > 0) o.epi_mv_k else (if (bridge_mv_sk != null and bridge_mv_sk.?.mv_k > 0) @as(usize, bridge_mv_sk.?.mv_k) else 6))
    else
        0;
    const bridge_raw_emb_h: []f32 = if (bridge_emb_dim > 0) try gpa.alloc(f32, bridge_raw_dim) else &.{};
    defer if (bridge_emb_dim > 0) gpa.free(bridge_raw_emb_h);
    const bridge_proj_emb_h: []f32 = if (bridge_emb_dim > 0) try gpa.alloc(f32, bridge_emb_dim) else &.{};
    defer if (bridge_emb_dim > 0) gpa.free(bridge_proj_emb_h);
    const bridge_mv_raw_h: []f32 = if (bridge_mv_k > 0) try gpa.alloc(f32, bridge_mv_k * bridge_mv_raw_dim) else &.{};
    defer if (bridge_mv_k > 0) gpa.free(bridge_mv_raw_h);
    const bridge_mv_proj_h: []f32 = if (bridge_mv_k > 0) try gpa.alloc(f32, bridge_mv_k * bridge_mv_dim) else &.{};
    defer if (bridge_mv_k > 0) gpa.free(bridge_mv_proj_h);
    if (epi_store) |*es| {
        if (bridge_emb_dim > 0) {
            try es.initEmbeddings(bridge_emb_dim);
            es.emb_precentered = true;
            if (sem_keyer) |*sk| es.min_embed_sim = sk.cal_thresh;
        }
        if (bridge_mv_k > 0) {
            try es.initMultiVec(bridge_mv_k, bridge_mv_dim);
            if (bridge_mv_sk) |mk| if (mk.mv_k > 0) {
                es.min_mv_sim = mk.cal_thresh;
            };
        }
        if (o.bridge_consolidate and o.bridge_semantic) {
            es.z_fusion = true;
            es.z_admit = if (o.epi_z_admit > 0.0) o.epi_z_admit else 5.0;
        }
        es.rerank = o.epi_rerank;
        es.evt_scale = o.epi_evt_scale;
        if (o.epi_ivf_clusters > 0) {
            try es.initIvf(o.epi_ivf_clusters, o.epi_ivf_nprobe);
        }
    }
    // N40 eviction-triggered sleep consolidation queue & diagnostics
    var evict_queue: std.ArrayList(EvictItem) = .empty;
    defer evict_queue.deinit(gpa);
    var evict_total: u64 = 0;
    var evict_queued: u64 = 0;
    var evict_consolidated: u64 = 0;
    var evict_bridges_consolidated: u64 = 0;
    var evict_skipped_low_surp: u64 = 0;
    var evict_skipped_low_hits: u64 = 0;
    var evict_flushes: u64 = 0;
    var evict_surp_sum: f64 = 0;
    var evict_surp_n: u64 = 0;
    // N43 Unified Learned Memory Controller (`MemController` Head 4 + online eviction trace writer)
    var mem_ctrl_opt: ?ctrlmod.MemController = if (o.mem_ctrl) |cp| try ctrlmod.MemController.load(gpa, io, cp) else null;
    var online_trace_writer: ?ctrlmod.TraceWriter = if (o.ctrl_dump != null) try ctrlmod.TraceWriter.init(gpa) else null;
    defer if (online_trace_writer) |*tw| tw.deinit();
    var ctrl_evict_p_sum: f64 = 0;
    var ctrl_evict_n: u64 = 0;
    var ctrl_evict_accept: u64 = 0;
    var ctrl_release_sum: f64 = 0;
    var ctrl_release_n: u64 = 0;
    var ctrl_last_release_decay: f32 = o.release_decay;
    var bridge_st_buf1: [512]u8 = undefined;
    var bridge_st_buf2: [512]u8 = undefined;
    var epi_preq_hits: u64 = 0;
    var epi_preq_later: u64 = 0;
    var epi_probe_hits: u64 = 0;
    var epi_probe_queries: u64 = 0;
    var teacher_logits_all: ?ops.Buf = null;
    defer if (teacher_logits_all) |tl| dev.free(tl);
    var anc_logits_pool: ?ops.Buf = null;
    defer if (anc_logits_pool) |al| dev.free(al);
    var step_tl_buf: ?ops.Buf = null;
    defer if (step_tl_buf) |st| dev.free(st);
    if (o.method == .consolidate) {
        teacher_logits_all = try dev.alloc(f32, R_rep * L_rep * 256);
        if (P_anc > 0) {
            anc_logits_pool = try dev.alloc(f32, P_anc * L_rep * 256);
            step_tl_buf = try dev.alloc(f32, b_step_max * L_rep * 256);
        }
    }
    const anc_bytes = try arena.alloc(u8, P_anc * L_rep);
    const anc_tags = try arena.alloc(u32, P_anc);
    var anc_cursor_body: usize = 0;
    var anc_cursor_ctx: usize = 0;
    var anc_cursor_self: usize = 0;
    var anc_self_acc: f64 = 0;
    var anc_has_self_pool: bool = false;
    var anc_rng = Rng.derive(o.seed, 0x414E_4348_504F, 0);
    var con_anc_refreshes: u64 = 0;
    const is_sel = (o.release_mode == .selective or o.release_mode == .selective_cur);
    const bank_scales_d: ?ops.Buf = if (o.method == .consolidate and is_sel and c.mem.isRouted()) try dev.alloc(f32, c.mem.heads) else null;
    defer if (bank_scales_d) |bs| dev.free(bs);

    var seen_worlds: std.ArrayList(SeenWorld) = .empty;
    var seen_world_idx = std.AutoHashMap(u32, usize).init(arena);
    const rep_tags = try arena.alloc(u32, R_rep);
    const rep_scratch = try arena.alloc(usize, S + 1);
    const rep_bytes = try arena.alloc(u8, R_rep * L_rep);
    const rep_prompt_lens = try arena.alloc(usize, R_rep);
    const rep_target_ends = try arena.alloc(usize, R_rep);
    const P_dream: usize = if (o.method == .consolidate and is_dream and o.dream_refresh > 1) @max(R_rep, @min(@as(usize, 8), b_gen_cap)) else 0;
    const dream_pool_bytes = try arena.alloc(u8, P_dream * L_rep);
    var dream_pool_valid: bool = false;
    var dream_pool_cursor: usize = 0;
    var con_dream_refreshes: u64 = 0;
    const step_logits_h = try arena.alloc(f32, @max(@as(usize, 1), b_gen_cap) * 256);
    const ref_logits_h = try arena.alloc(f32, @max(@as(usize, 1), b_gen_cap) * 256);
    const kl_before_h = try arena.alloc(f32, R_rep * L_rep);
    const kl_after_h = try arena.alloc(f32, R_rep * L_rep);
    const sel_active = o.method == .consolidate and is_sel and c.mem.isRouted();
    const sel_use_ce = sel_active and o.release_mode == .selective_cur and has_cur and o.distill_alpha > 0.0;
    const ce_before_h = try arena.alloc(f32, if (sel_use_ce) R_rep * L_rep else 0);
    const ce_after_h = try arena.alloc(f32, if (sel_use_ce) R_rep * L_rep else 0);
    const topk_u: usize = if (sel_active) c.mem.topk else 0;
    const tok_banks_h = try arena.alloc(i32, if (sel_active) R_rep * L_rep * topk_u else 0);
    const tok_weights_h = try arena.alloc(f32, if (sel_active) R_rep * L_rep * topk_u else 0);
    const tmp_cid_h = try arena.alloc(i32, if (sel_active and comptime M == bdet.Model) b_step_max * L_rep else 0);
    const tmp_cid2_h = try arena.alloc(i32, if (sel_active and comptime M == bdet.Model) b_step_max * L_rep else 0);
    const tmp_idx_h = try arena.alloc(i32, if (sel_active and comptime M == bdet.Model) b_step_max * L_rep * topk_u else 0);
    const tmp_w_h = try arena.alloc(f32, if (sel_active and comptime M == bdet.Model) b_step_max * L_rep * topk_u else 0);
    var con_cycles: u64 = 0;
    var con_gen_seqs: u64 = 0;
    var con_sep_bytes: u64 = 0;
    var con_body_bytes: u64 = 0;
    var con_teacher_bytes: u64 = 0;
    var con_kl_before_sum: f64 = 0;
    var con_kl_after_sum: f64 = 0;
    var con_kl_tokens: u64 = 0;
    var con_kl_active_tokens: u64 = 0;
    var con_bank_keep_sum: f64 = 0;
    var con_bank_keep_n: u64 = 0;
    // N9 read-only dream diagnostics (never fed back into dream generation)
    var con_dream_seqs: u64 = 0;
    var con_dream_tag_valid: u64 = 0;
    var con_dream_tag_hits: u64 = 0;
    var dream_unique_tags = std.AutoHashMap(u32, void).init(arena);

    // a separate prequential forward when the training window differs from [i-1, i]
    const own_preq = learn and o.train_context != .previous;
    var last_of = std.AutoHashMap(u64, usize).init(arena);
    var ctx_rng = Rng.derive(o.seed, 0x4354_5850, 0);
    var same_world_windows: u64 = 0;

    var buf: [512]u8 = undefined;
    const run_dir = try std.fmt.bufPrint(&buf, "runs/{s}", .{o.out_run});
    try Io.Dir.cwd().createDirPath(io, run_dir);
    var dir = try Io.Dir.cwd().openDir(io, run_dir, .{});
    defer dir.close(io);

    try log.print("online '{s}' on {s}/stream_{s}: {d} documents, {d} probes, {d} events; method {s}, lr {e:.2} (warm-up {d} updates), wd {d}, {d} step(s)/doc", .{
        o.meta_run, data, sch, S, P, events.len, @tagName(o.method), o.lr, o.warmup_docs, o.weight_decay, o.steps_per_doc,
    });
    if (o.train_context == .same_world) try log.print(", training context same_world", .{});
    if (o.train_context == .mixed) try log.print(", training context mixed (same world with p = {d:.2})", .{o.ctx_prob});
    if (o.data_dir != null) try log.print(", stream from {s}", .{data});
    if (o.method == .retrieve) try log.print(", document buffer ({s}) {d} docs ({d} B), prefix = oldest stored document with the test document's tag", .{ @tagName(o.retrieve_policy), o.replay_docs, o.replay_docs * N });
    if (uses_mem) try log.print(", FastMem ({s} L={d} H={d} dk={d} dv={d} topk={d} {d}b{s}, {d} B state)", .{ if (c.mem.isRouted()) "routed" else "dense", c.mem.insertAfter(mem_stack_layers), c.mem.heads, c.mem.d_k, c.mem.d_v, c.mem.topk, c.mem.effectiveStateBits(), if (c.mem.soft_norm) " sn" else "", c.mem.storedBytes() });
    if (o.method == .consolidate) {
        try log.print(", consolidate every={d}{s} steps={d} seqs={d}x{d}(cs={d},rec={d},anc={d}@{d:.2}/ref={d}/self={d:.2}@cfg{d:.1},dref={d},cue={d}B{s}) mode={s}{s}{s} dream_cfg={d:.2}({s}) scope={s}", .{
            o.consolidate_every, if (o.consolidate_on_intro) "+intro" else "", o.consolidate_steps, R_rep, o.replay_len, o.cur_slices, o.replay_recent, A_anc, o.anchor_weight, o.anchor_refresh, o.self_anchor_frac, o.self_anchor_cfg, o.dream_refresh, cue_len_cfg, if (o.cur_title_cue) "+tcue" else "", @tagName(o.replay_mode), if (o.cur_per_step) "+cps" else "", if (o.replay_no_sep) "+nosep" else "", o.dream_cfg, @tagName(o.dream_ref), @tagName(o.consolidate_scope),
        });
        try log.print(" alpha={d:.2} temp={d:.2} kl_thr={d:.3} surp_thr={d:.2} release={s}({d:.2}) min_docs={d} anchor_wd={e:.1}/{e:.1} clip={e:.1} stiff={d:.1}(t={d:.2},p={d:.1}){s}", .{
            o.distill_alpha, o.distill_temp, o.kl_thresh, o.surp_thresh, @tagName(o.release_mode), o.release_decay, o.consolidate_min_docs, o.anchor_wd, o.lower_anchor_wd, o.anchor_clip, o.expert_stiff, o.expert_stiff_thresh, o.expert_stiff_power, if (o.sparse_adamw) " sparse-adamw" else "",
        });
    }
    if (epi_store) |*es| try log.print(", EpisodicStore(cap={d}x{d}B {s}/{s}{s}{s} moe={d:.2} da={d:.2}, {d} B)", .{ es.cap, es.epi_bytes, @tagName(es.policy), @tagName(es.key_mode), if (o.epi_gate_fm) "+gateFM" else "", if (o.epi_copy_anchor) "+copyAnc" else "", o.epi_moe_scale, o.epi_delta_alpha, es.storedBytes() });
    if (o.router_adapt) try log.print(", RouterAdapt(free_reg={d:.3} lr_sc={d:.2} clip={d:.4})", .{ o.router_free_reg, o.router_lr_scale, if (o.router_clip > 0) o.router_clip else o.anchor_clip });
    if (o.revision_unstiff > 0 or o.revision_unlearn > 0) try log.print(", Rev(unstiff={d:.2}, unlearn={d:.2})", .{ o.revision_unstiff, o.revision_unlearn });
    if (o.auto_contradict) try log.print(", AutoContradict(div>={d:.2}, surp>={d:.2}{s}{s})", .{
        o.auto_contradict_div,
        o.auto_contradict_surp,
        if (o.auto_contradict_surp_rel > 0.0) " rel" else "",
        if (o.auto_contradict_ignore_tag) ", ignore-tag" else "",
    });
    if (o.bridge_consolidate) try log.print(", BridgeConsolidate{s}", .{if (o.bridge_semantic) "+Semantic" else ""});
    if (o.evict_consolidate) try log.print(", EvictConsolidate(topQ_surp>={d:.2}, batch={d}, min_hits={d}, unstiff={d:.2})", .{ o.evict_surp_thresh, o.evict_batch, o.evict_min_hits, o.evict_unstiff });
    if (o.sleep_synth or o.sleep_pin_all or o.ctx_distill_bridge or o.sleep_tagfree_chain or o.sleep_rationale) try log.print(", SleepSynth(qa={s} k={d} w={d:.1} a={d:.2} gain>={d:.2}{s}{s}{s}{s})", .{
        if (o.sleep_synth) "on" else "off", o.sleep_synth_seqs, o.sleep_synth_weight, o.sleep_synth_alpha, o.sleep_synth_gain,
        if (o.sleep_pin_all) "+pinAll" else "", if (o.ctx_distill_bridge) "+ctxBridge" else "", if (o.sleep_tagfree_chain) "+tfChain" else "", if (o.sleep_rationale) "+rationale" else "",
    });
    if (o.auto_plasticity) try log.print(", AutoPlasticity(kl_tgt={d:.3}, lr_mult=[{d:.2},{d:.2}])", .{ o.auto_kl_target, o.auto_lr_min, o.auto_lr_max });
    if (chunk_utf8 != null) try log.print(", ChunkUtf8Adapt(lr={d:.3}, rw={d:.3})", .{ o.chunk_utf8_lr, o.chunk_utf8_ratio_weight });
    if (addon_moe) |*am| try log.print(", AddonMoE(M={d} r={d} nov={d:.2} gate=[{d:.2},{d:.2}] ctr={s} zsc={s} idn={d:.2} rid={d:.2} sigp={d:.1} cbpb={d:.2} fbpb={d:.2} stf={d:.1} lr_sc={d:.1} clip={d:.3}{s}, {d} params)", .{ o.addon.experts, o.addon.rank, o.addon.nov_thresh, o.addon.gate_lo, o.addon.gate_hi, if (o.addon.center) "on" else "off", if (o.addon.zscore) "on" else "off", o.addon.id_norm, o.addon.effectiveRouteIdNorm(), o.addon.sig_power, o.addon.claim_bpb, o.addon.fork_bpb, o.addon.slot_stiff, o.addon.lr_scale, o.addon.clip, if (o.addon.dynamic_slots) " dyn" else "", am.paramCount() });
    if (o.method == .replay) try log.print(", replay buffer {d} docs ({d} B), {d} replay window(s)/step", .{ o.replay_docs, o.replay_docs * N, o.replay_batch });
    try log.print("\ndevice {s}{s}, model {d} params, {d:.1} MFLOP/byte forward\n", .{ dev.deviceName(), if (dev.fp16_tc) " (fp16)" else "", model.paramCount(), fwd * 1e-6 });
    try log.flush();

    // ---- the stream ----
    const t_start = Io.Clock.awake.now(io);
    var t_preq_s: f64 = 0;
    var t_probe_s: f64 = 0;
    var t_dream_s: f64 = 0;
    var t_anc_s: f64 = 0;
    var t_train_s: f64 = 0;
    const preq = try arena.alloc(Tally, S);
    var cache = try arena.alloc(Tally, P);
    const cache_version = try arena.alloc(u64, P);
    @memset(cache_version, std.math.maxInt(u64));
    const cache_theta_version = try arena.alloc(u64, P);
    @memset(cache_theta_version, std.math.maxInt(u64));
    var recs: std.ArrayList(Rec) = .empty;
    const Range = struct { a: usize = 0, b: usize = 0 };
    const ev_range = try arena.alloc(Range, events.len);
    @memset(ev_range, .{});
    var reservoir: std.ArrayList(usize) = .empty;
    const cap = if (o.method == .retrieve) o.replay_docs else 0;
    var fifo: DocBuffer = .{ .idx = try arena.alloc(usize, cap), .tags = try arena.alloc(u32, cap), .used = try arena.alloc(u64, cap), .policy = o.retrieve_policy };
    // retrieve: the stream document used as a probe's prefix (null: the probe's own), and the
    // prefix a cached result was scored with
    const cache_pre = try arena.alloc(?usize, P);
    @memset(cache_pre, null);
    const cache_epi_gen = try arena.alloc(u64, P);
    @memset(cache_epi_gen, 0);
    var pre_ids: std.ArrayList(?usize) = .empty;
    var rng = Rng.derive(o.seed, 0x4F4E_4C49_4E45, 0);
    var seen: usize = 0;
    var ev_i: usize = 0;
    var ids: std.ArrayList(usize) = .empty;
    var pending: std.ArrayList(usize) = .empty;
    const tmp = try arena.alloc(Tally, P);
    var eval_flops_bytes: u64 = 0;

    // start: every probe with the meta-trained weights (η's fixed denominator, the baseline of
    // the recurring worlds' retention); version 0, so a frozen learner reuses these scores
    const base = try arena.alloc(Tally, P);
    {
        const tp0 = Io.Clock.awake.now(io);
        for (0..P) |j| try ids.append(arena, j);
        try drv.scoreProbes(ids.items, base, null, m_stream, probes, null, false, 1.0);
        t_probe_s += secondsSince(io, tp0);
        eval_flops_bytes += P * T;
        @memcpy(cache, base);
        @memset(cache_version, drv.version);
        @memset(cache_theta_version, drv.theta_version);
        var b: [4]Tally = @splat(.{});
        for (probes, base) |p, t| b[@intFromEnum(p.variant)].add(t);
        try log.print("start     {d} probes  Δctx {d:.4}  Δafter {d:.4}  Δnever {d:.4}  Δctx_control {d:.4}\n", .{ P, b[0].delta(), b[1].delta(), b[2].delta(), b[3].delta() });
        try log.flush();
    }

    // Pre-generate immutable θ_0 functional-anchor pool at t = 0 (zero stream data, M = 0):
    // first half body-only (pins Δnever) and second half unconstrained header+body (pins Δctx),
    // generated in two batched calls for 4x faster startup.
    const anc_mask_len: usize = if (is_dream) 0 else ws.tag_len;
    if (n_init_anc > 0) {
        const ta0 = Io.Clock.awake.now(io);
        for (anc_tags[0..n_init_anc]) |*tg| tg.* = @intCast(anc_rng.below(ws.tag_space));
        for (anc_tags[0..n_init_anc], 0..) |tg, r| ws.writeTag(tg, anc_bytes[r * L_rep ..][0..ws.tag_len], null);
        const half_anc = n_init_anc / 2;
        try drv.generateReplayEx(n_init_anc, ws.tag_len, L_rep, o.replay_temp, half_anc, null, 0.0, null, .{}, if (kv_cache != null) &kv_cache.? else null, null, &anc_rng, anc_bytes[0 .. n_init_anc * L_rep], step_logits_h, ref_logits_h);
        const al_pool = anc_logits_pool.?;
        const b_anc_eval: usize = @max(@as(usize, 1), @min(b_gen_cap, n_init_anc));
        const anc_mbs = (n_init_anc + b_anc_eval - 1) / b_anc_eval;
        try model.resetMem();
        for (0..anc_mbs) |mb| {
            const s0 = mb * b_anc_eval;
            const bn = @min(b_anc_eval, n_init_anc - s0);
            model.setShape(bn, L_rep);
            model.setMemMode(bn, L_rep, false);
            for (0..bn) |b| {
                const seq_b = anc_bytes[(s0 + b) * L_rep ..][0..L_rep];
                const in_b = inputs[b * L_rep ..][0..L_rep];
                const tg_b = targets[b * L_rep ..][0..L_rep];
                in_b[0] = @intCast(cfgmod.bos);
                for (0..L_rep) |t| {
                    tg_b[t] = if (t < anc_mask_len) -1 else seq_b[t];
                    if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                }
            }
            try model.setBatch(inputs[0 .. bn * L_rep], targets[0 .. bn * L_rep]);
            try model.forward(false);
            con_teacher_bytes += bn * L_rep;
            try dev.copy(f32, al_pool.slice(s0 * L_rep * 256, bn * L_rep * 256), model.logits.slice(0, bn * L_rep * 256));
        }
        t_anc_s += secondsSince(io, ta0);
        try log.print("anchor    pre-generated {d} θ_0 anchor seqs x {d} B (body + header/ctx)\n", .{ n_init_anc, L_rep });
        try log.flush();
    }
    // N23/N24/N30 calibrate AddonMoE pretrained EnWiki topic mean `mu_0`, centered RMS norm `sigma_0`,
    // and optional diagonal Mahalanobis whitening `inv_std` on t=0 θ_0 anchor rollouts at matched 512 B body length.
    if (comptime M == bdet.Model) {
        if (addon_moe) |*am| if (o.addon.center) {
            const ta_cal = Io.Clock.awake.now(io);
            const n_cal: usize = if (o.addon.zscore) 32 else 16;
            const L_cal: usize = @min(@as(usize, 512) + ws.tag_len, N);
            const cal_bytes = try gpa.alloc(u8, n_cal * L_cal);
            defer gpa.free(cal_bytes);
            for (0..n_cal) |ri| {
                const tg: u32 = @intCast(anc_rng.below(ws.tag_space));
                ws.writeTag(tg, cal_bytes[ri * L_cal ..][0..ws.tag_len], null);
            }
            try drv.generateReplay(n_cal, ws.tag_len, L_cal, o.replay_temp, true, null, 0.0, null, .{}, if (kv_cache != null) &kv_cache.? else null, null, &anc_rng, cal_bytes, step_logits_h, ref_logits_h);
            const L_hi = model.lay.moe.len;
            const d_m: usize = c.d_model;
            const cal_vecs = try arena.alloc([][]f32, n_cal);
            const mu_acc = try arena.alloc([]f32, L_hi);
            const inv_std_acc = try arena.alloc([]f32, L_hi);
            const sig_h = try arena.alloc(f32, L_hi);
            for (0..L_hi) |l| {
                mu_acc[l] = try arena.alloc(f32, d_m);
                @memset(mu_acc[l], 0);
                inv_std_acc[l] = try arena.alloc(f32, d_m);
                @memset(inv_std_acc[l], 1.0);
            }
            var bpb_sum: f64 = 0;
            for (0..n_cal) |ri| {
                cal_vecs[ri] = try arena.alloc([]f32, L_hi);
                for (0..L_hi) |l| cal_vecs[ri][l] = try arena.alloc(f32, d_m);
                const seq_r = cal_bytes[ri * L_cal ..][0..L_cal];
                const bpb_r = try model.extractTopicMeans(seq_r[ws.tag_len..], cal_vecs[ri]);
                bpb_sum += bpb_r;
                for (0..L_hi) |l| {
                    for (0..d_m) |ci_i| mu_acc[l][ci_i] += cal_vecs[ri][l][ci_i];
                }
            }
            const inv_cal: f32 = 1.0 / @as(f32, @floatFromInt(n_cal));
            const inv_cal64: f64 = 1.0 / @as(f64, @floatFromInt(n_cal));
            var l0_std_min: f64 = 1e9;
            var l0_std_max: f64 = 0.0;
            for (0..L_hi) |l| {
                for (0..d_m) |ci_i| mu_acc[l][ci_i] *= inv_cal;
                var sum_sq: f64 = 0;
                const var_c = try arena.alloc(f64, d_m);
                @memset(var_c, 0);
                for (0..n_cal) |ri| {
                    var nsq: f64 = 0;
                    for (0..d_m) |ci_i| {
                        const dv: f64 = @as(f64, cal_vecs[ri][l][ci_i]) - @as(f64, mu_acc[l][ci_i]);
                        const dv2 = dv * dv;
                        var_c[ci_i] += dv2;
                        nsq += dv2;
                    }
                    sum_sq += nsq;
                }
                sig_h[l] = @floatCast(@sqrt(sum_sq * inv_cal64));
                if (o.addon.zscore) {
                    var mean_var: f64 = 0;
                    for (0..d_m) |ci_i| {
                        var_c[ci_i] *= inv_cal64;
                        mean_var += var_c[ci_i];
                    }
                    mean_var = @max(mean_var / @as(f64, @floatFromInt(d_m)), 1e-6);
                    // 25% shrinkage toward isotropic mean variance prevents small-sample blowup
                    const shrink: f64 = 0.25;
                    var z_sq_sum: f64 = 0;
                    for (0..n_cal) |ri| {
                        var z_nsq: f64 = 0;
                        for (0..d_m) |ci_i| {
                            const v_reg = (1.0 - shrink) * var_c[ci_i] + shrink * mean_var;
                            const dv: f64 = @as(f64, cal_vecs[ri][l][ci_i]) - @as(f64, mu_acc[l][ci_i]);
                            z_nsq += (dv * dv) / v_reg;
                        }
                        z_sq_sum += z_nsq / @as(f64, @floatFromInt(d_m));
                    }
                    const z_cal_rms = @max(@sqrt(z_sq_sum * inv_cal64), 1e-4);
                    for (0..d_m) |ci_i| {
                        const v_reg = (1.0 - shrink) * var_c[ci_i] + shrink * mean_var;
                        const s_reg = @sqrt(v_reg) * z_cal_rms;
                        if (l == 0) {
                            l0_std_min = @min(l0_std_min, s_reg);
                            l0_std_max = @max(l0_std_max, s_reg);
                        }
                        inv_std_acc[l][ci_i] = @floatCast(1.0 / s_reg);
                    }
                }
            }
            var mu_ptrs: [16][]const f32 = undefined;
            var is_ptrs: [16][]const f32 = undefined;
            for (0..L_hi) |l| {
                mu_ptrs[l] = mu_acc[l];
                is_ptrs[l] = inv_std_acc[l];
            }
            try am.setBaselineMean(mu_ptrs[0..L_hi], sig_h);
            if (o.addon.zscore) try am.setBaselineInvStd(is_ptrs[0..L_hi]);
            t_anc_s += secondsSince(io, ta_cal);
            if (o.addon.zscore) {
                try log.print("addon     calibrated t=0 EnWiki {d}B baseline μ_0 + zscore on {d} θ_0 anchors (layer0 σ_0={d:.3}, std_ratio={d:.2}x, mean bpb_0={d:.3})\n", .{
                    L_cal - ws.tag_len, n_cal, sig_h[0], l0_std_max / @max(l0_std_min, 1e-9), bpb_sum * inv_cal64,
                });
            } else {
                try log.print("addon     calibrated t=0 EnWiki {d}B baseline μ_0 on {d} θ_0 anchors (layer0 σ_0={d:.3}, mean bpb_0={d:.3})\n", .{ L_cal - ws.tag_len, n_cal, sig_h[0], bpb_sum * inv_cal64 });
            }
            try log.flush();
        };
    }

    for (0..S) |i| {
        if (uses_mem) {
            // Strictly causal prequential scoring + persistent fast-memory write on document i (length N).
            const t_pq0 = Io.Clock.awake.now(io);
            const ms = m_stream.?;
            const cur_doc_bytes_pre = drv.streamDoc(i);
            const cur_tag_pre = try ws.parseTag(cur_doc_bytes_pre);
            const cur_is_intro_pre = hasHeader(stream_cls[i * N ..][0..N]);
            const preq_epi_hit: ?episodic.SlotMatch = if (epi_store) |*es| blk: {
                if (docs[i].k > 0) epi_preq_later += 1;
                const hm = es.queryTag(cur_tag_pre);
                if (hm != null and docs[i].k > 0) epi_preq_hits += 1;
                break :blk hm;
            } else null;
            if (preq_epi_hit) |hit| {
                // Strictly causal episodic-assisted prequential score on [ep, doc_i] (do_write = false),
                // followed by standard single-doc FastMem write on doc_i so FastMem M stays invariant.
                const L_ep = hit.data.len;
                const L_tot = L_ep + N;
                if (o.epi_gate_fm) try model.resetMem() else try dev.copy(f32, model.fm.m_init.slice(0, ms.len), ms);
                model.setShape(1, L_tot);
                model.setMemMode(1, L_tot, false);
                drv.setPrefixDocSlot(0, hit.data, cur_doc_bytes_pre);
                try model.setBatch(inputs[0..L_tot], targets[0..L_tot]);
                const use_lerp_pre = try drv.syncEpiParams();
                const saved_p_pre = model.params;
                const saved_p16_pre = model.opt.params_f16;
                if (use_lerp_pre) {
                    model.params = drv.params_epi.?;
                    model.opt.params_f16 = drv.params_epi_f16;
                    if (drv.params_epi_f16.ptr != 0) dev.bindParamsShadow(drv.params_epi.?, drv.params_epi_f16);
                    if (comptime M == bdet.Model) if (o.epi_delta_alpha == 0.0) model.setAddonActive(false);
                }
                if (comptime M == bdet.Model) model.setMoeScale(o.epi_moe_scale);
                try model.forward(false);
                if (comptime M == bdet.Model) model.setMoeScale(1.0);
                if (use_lerp_pre) {
                    model.params = saved_p_pre;
                    model.opt.params_f16 = saved_p16_pre;
                    if (saved_p16_pre.ptr != 0) dev.bindParamsShadow(saved_p_pre, saved_p16_pre);
                    if (comptime M == bdet.Model) if (o.epi_delta_alpha == 0.0) model.setAddonActive(true);
                }
                try model.getLosses(losses[0..L_tot]);
                preq[i] = drv.tallyAt(L_ep, stream_nll[i * N ..], stream_cls[i * N ..]);

                try dev.copy(f32, model.fm.m_init.slice(0, ms.len), ms);
                model.setShape(1, N);
                model.setMemMode(1, N, true);
                drv.setSingleDoc(cur_doc_bytes_pre);
                try model.setBatch(inputs[0..N], targets[0..N]);
                try model.forward(false);
                try model.commitMem(1);
                try dev.copy(f32, ms, model.fm.m_init.slice(0, ms.len));
            } else {
                try dev.copy(f32, model.fm.m_init.slice(0, ms.len), ms);
                model.setShape(1, N);
                model.setMemMode(1, N, true);
                drv.setSingleDoc(cur_doc_bytes_pre);
                try model.setBatch(inputs[0..N], targets[0..N]);
                try model.forward(false);
                try model.getLosses(losses[0..N]);
                preq[i] = drv.tallyAt(0, stream_nll[i * N ..], stream_cls[i * N ..]);
                try model.commitMem(1);
                try dev.copy(f32, ms, model.fm.m_init.slice(0, ms.len));
            }
            var stale_ep_buf: [512]u8 = undefined;
            var stale_ep_len: usize = 0;
            var auto_contra_hit = false;
            var auto_contra_slot: ?usize = null;
            if (o.auto_contradict and cur_is_intro_pre) {
                if (epi_store) |*es| {
                    if (es.querySameSubject(cur_doc_bytes_pre, 2.2)) |sm| {
                        auto_contra_cands += 1;
                        const div = episodic.computeFactualDivergence(sm.data, cur_doc_bytes_pre);
                        if (div < o.auto_contradict_div) {
                            auto_contra_dups += 1;
                        } else {
                            var conflict_ok = true;
                            var conf_surp: f32 = 0.0;
                            if (o.auto_contradict_surp > 0.0 and params_0 != null) {
                                const old_body = if (sm.data.len > ws.tag_len) sm.data[ws.tag_len..] else sm.data;
                                const new_body = if (cur_doc_bytes_pre.len > ws.tag_len) cur_doc_bytes_pre[ws.tag_len..] else cur_doc_bytes_pre;
                                const cap_old = @min(old_body.len, @min(@as(usize, 240), T / 2));
                                const cap_new = @min(new_body.len, @min(@as(usize, 240), T -| (cap_old + 2)));
                                if (cap_old >= 16 and cap_new >= 24) {
                                    const L_cc = cap_old + 2 + cap_new;
                                    const saved_p = model.params;
                                    const saved_p16 = model.opt.params_f16;
                                    model.params = params_0.?;
                                    model.opt.params_f16 = params_0_f16;
                                    if (params_0_f16.ptr != 0) dev.bindParamsShadow(params_0.?, params_0_f16);
                                    if (comptime M == bdet.Model) {
                                        model.setAddonActive(false);
                                        model.setChunkUtf8Active(false);
                                    }
                                    defer {
                                        model.params = saved_p;
                                        model.opt.params_f16 = saved_p16;
                                        if (saved_p16.ptr != 0) dev.bindParamsShadow(saved_p, saved_p16);
                                        if (comptime M == bdet.Model) {
                                            model.setAddonActive(true);
                                            model.setChunkUtf8Active(true);
                                        }
                                    }
                                    try model.resetMem();
                                    model.setShape(1, L_cc);
                                    model.setMemMode(1, L_cc, false);
                                    inputs[0] = @intCast(cfgmod.bos);
                                    const new_off = cap_old + 2;
                                    var old_score_start: usize = 0;
                                    if (std.mem.startsWith(u8, old_body[0..cap_old], "Title:")) {
                                        if (std.mem.indexOfScalar(u8, old_body[0..cap_old], '\n')) |nl| {
                                            if (nl + 8 < cap_old) old_score_start = nl + 1;
                                        }
                                    }
                                    var score_start: usize = new_off;
                                    if (std.mem.startsWith(u8, new_body[0..cap_new], "Title:")) {
                                        if (std.mem.indexOfScalar(u8, new_body[0..cap_new], '\n')) |nl| {
                                            if (nl + 8 < cap_new) score_start = new_off + nl + 1;
                                        }
                                    }
                                    for (0..L_cc) |t| {
                                        const ch: u8 = if (t < cap_old)
                                            old_body[t]
                                        else if (t < new_off)
                                            '\n'
                                        else
                                            new_body[t - new_off];
                                        targets[t] = if (t >= score_start or (o.auto_contradict_surp_rel > 0.0 and t >= old_score_start and t < cap_old)) ch else -1;
                                        if (t + 1 < L_cc) inputs[t + 1] = ch;
                                    }
                                    try model.setBatch(inputs[0..L_cc], targets[0..L_cc]);
                                    try model.forward(false);
                                    try model.getLosses(losses[0..L_cc]);
                                    conf_surp = computeTopQuartileBpb(losses[score_start..L_cc]);
                                    var eff_surp_thr: f32 = o.auto_contradict_surp;
                                    if (o.auto_contradict_surp_rel > 0.0 and cap_old > old_score_start + 8) {
                                        const old_surp = computeTopQuartileBpb(losses[old_score_start..cap_old]);
                                        if (old_surp > 0.1) {
                                            eff_surp_thr = std.math.clamp(o.auto_contradict_surp_rel * old_surp, 0.55, o.auto_contradict_surp);
                                        }
                                    }
                                    if (conf_surp < eff_surp_thr) conflict_ok = false;
                                }
                            }
                            if (conflict_ok) {
                                auto_contra_hit = true;
                                auto_contra_slot = sm.slot;
                                auto_contra_confirmed += 1;
                                auto_contra_surp_sum += conf_surp;
                                stale_ep_len = @min(sm.data.len, stale_ep_buf.len);
                                @memcpy(stale_ep_buf[0..stale_ep_len], sm.data[0..stale_ep_len]);
                            } else {
                                auto_contra_low_surp += 1;
                            }
                        }
                    }
                }
            }
            if (!o.auto_contradict_ignore_tag and stale_ep_len == 0 and cur_is_intro_pre and seen_world_idx.contains(cur_tag_pre)) {
                if (preq_epi_hit) |hit| {
                    stale_ep_len = @min(hit.data.len, stale_ep_buf.len);
                    @memcpy(stale_ep_buf[0..stale_ep_len], hit.data[0..stale_ep_len]);
                }
            }
            if (epi_store) |*es| {
                if (preq_epi_hit != null) es.recordAccess(cur_tag_pre);
                // N40 Eviction-Triggered Sleep Consolidation: before LRU/FIFO evicts an episode,
                // score its parametric surprisal under SlowMoE (M = 0, do_write = false) and queue
                // high-surprisal episodes (plus their structural/semantic bridges) for consolidation.
                if (o.method == .consolidate and o.evict_consolidate and auto_contra_slot == null) {
                    if (es.peekEvictionVictim(cur_tag_pre, cur_is_intro_pre)) |vic| {
                        evict_total += 1;
                        const v_hits = es.slotAccessCount(vic);
                        const v_data = es.slotData(vic);
                        const v_tag = es.slotTag(vic);
                        if (o.evict_min_hits > 0 and v_hits < o.evict_min_hits) {
                            evict_skipped_low_hits += 1;
                        } else if (v_data.len > ws.tag_len + 4) {
                            const L_ev: usize = @min(v_data.len, L_rep);
                            try model.resetMem();
                            model.setShape(1, L_ev);
                            model.setMemMode(1, L_ev, false);
                            inputs[0] = @intCast(cfgmod.bos);
                            for (0..L_ev) |t| {
                                targets[t] = if (t < ws.tag_len) -1 else v_data[t];
                                if (t + 1 < L_ev) inputs[t + 1] = v_data[t];
                            }
                            try model.setBatch(inputs[0..L_ev], targets[0..L_ev]);
                            try model.forward(false);
                            try model.getLosses(losses[0..L_ev]);
                            const surp_bpb: f32 = if (L_ev > ws.tag_len) computeTopQuartileBpb(losses[ws.tag_len..L_ev]) else 0.0;
                            var mean_surp_slow: f32 = 0.0;
                            if (L_ev > ws.tag_len) {
                                var sl_sum: f64 = 0.0;
                                for (losses[ws.tag_len..L_ev]) |lv| sl_sum += @as(f64, lv);
                                mean_surp_slow = @floatCast((sl_sum / @as(f64, @floatFromInt(L_ev - ws.tag_len))) / @log(@as(f64, 2.0)));
                            }
                            var ev_feat: [ctrlmod.d_evict]f32 = @splat(0.0);
                            const use_ctrl_ev = (mem_ctrl_opt != null and (mem_ctrl_opt.?.trained_mask & 8) != 0);
                            if (use_ctrl_ev or online_trace_writer != null) {
                                var surp_base: f32 = surp_bpb;
                                if (params_0) |p0_ev| {
                                    const saved_pe = model.params;
                                    const saved_pe16 = model.opt.params_f16;
                                    model.params = p0_ev;
                                    model.opt.params_f16 = params_0_f16;
                                    if (params_0_f16.ptr != 0) dev.bindParamsShadow(p0_ev, params_0_f16);
                                    if (comptime M == bdet.Model) {
                                        model.setAddonActive(false);
                                        model.setChunkUtf8Active(false);
                                    }
                                    try model.forward(false);
                                    try model.getLosses(losses[0..L_ev]);
                                    surp_base = if (L_ev > ws.tag_len) computeTopQuartileBpb(losses[ws.tag_len..L_ev]) else 0.0;
                                    model.params = saved_pe;
                                    model.opt.params_f16 = saved_pe16;
                                    if (saved_pe16.ptr != 0) dev.bindParamsShadow(saved_pe, saved_pe16);
                                    if (comptime M == bdet.Model) {
                                        model.setAddonActive(true);
                                        model.setChunkUtf8Active(true);
                                    }
                                }
                                const has_br: f32 = if (es.queryForwardBridge(v_data, &.{v_tag}) != null or es.queryReverseBridge(v_data, &.{v_tag}) != null) 1.0 else 0.0;
                                const age_f: f32 = std.math.clamp(@as(f32, @floatFromInt(es.slotAge(vic))) / @as(f32, @floatFromInt(@max(es.cap, 1))), 0.0, 4.0);
                                ev_feat = .{
                                    surp_bpb,
                                    mean_surp_slow,
                                    surp_base,
                                    surp_base - surp_bpb,
                                    surp_bpb / @max(surp_base, 0.5),
                                    @log(1.0 + @as(f32, @floatFromInt(v_hits))),
                                    age_f,
                                    has_br,
                                    @floatCast(con_stiff_free_last),
                                    @floatCast(std.math.clamp(meta_plast.kl_ema / 0.004, 0.0, 4.0)),
                                };
                            }
                            evict_surp_sum += surp_bpb;
                            evict_surp_n += 1;
                            const ev_dec: EvictDecision = if (use_ctrl_ev) blk_ce: {
                                const cd = mem_ctrl_opt.?.predictEvict(&ev_feat);
                                ctrl_evict_p_sum += cd.p_consolidate;
                                ctrl_evict_n += 1;
                                ctrl_last_release_decay = cd.release_decay;
                                if (cd.should_consolidate) {
                                    ctrl_evict_accept += 1;
                                    break :blk_ce .accept;
                                }
                                break :blk_ce .skip_low_surp;
                            } else if (online_trace_writer != null)
                                (if (surp_bpb >= 0.40) .accept else .skip_low_surp)
                            else
                                decideEvictConsolidation(v_hits, o.evict_min_hits, surp_bpb, o.evict_surp_thresh);
                            switch (ev_dec) {
                                .skip_low_hits => evict_skipped_low_hits += 1,
                                .skip_low_surp => evict_skipped_low_surp += 1,
                                .accept => {
                                    var item: EvictItem = .{
                                        .tag = v_tag,
                                        .len = @intCast(@min(v_data.len, max_evict_bytes)),
                                        .surp_bpb = surp_bpb,
                                        .ctrl_feat = ev_feat,
                                    };
                                    @memcpy(item.data[0..item.len], v_data[0..item.len]);
                                    if (o.bridge_consolidate) {
                                        var is_rev_ev = false;
                                        var is_sem_ev = false;
                                        const eb1_opt: ?episodic.SlotMatch = es.queryForwardBridge(v_data, &.{v_tag}) orelse blk_efb: {
                                            if (es.queryReverseBridge(v_data, &.{v_tag})) |rb| {
                                                is_rev_ev = true;
                                                break :blk_efb rb;
                                            }
                                            if (o.bridge_semantic) {
                                                var q_vec_opt: ?[]const f32 = null;
                                                var q_mv_opt: ?[]const f32 = null;
                                                var q_mv_n: usize = 0;
                                                if (bridge_emb_dim > 0 and es.dequantSlotEmbed(vic, bridge_proj_emb_h)) q_vec_opt = bridge_proj_emb_h;
                                                if (bridge_mv_k > 0) {
                                                    q_mv_n = es.dequantSlotMultiVec(vic, bridge_mv_proj_h);
                                                    if (q_mv_n > 0) q_mv_opt = bridge_mv_proj_h;
                                                }
                                                const z_req: f32 = if (o.epi_z_admit > 0.0) o.epi_z_admit else 5.0;
                                                if (es.querySemanticBridge(v_data, q_vec_opt, q_mv_opt, q_mv_n, &.{v_tag}, z_req)) |sb| {
                                                    is_sem_ev = true;
                                                    break :blk_efb sb;
                                                }
                                            }
                                            break :blk_efb null;
                                        };
                                        if (eb1_opt) |eb1| {
                                            item.bridge_len = @intCast(@min(eb1.data.len, max_evict_bytes));
                                            @memcpy(item.bridge[0..item.bridge_len], eb1.data[0..item.bridge_len]);
                                            if (!is_rev_ev and !is_sem_ev) {
                                                if (es.queryForwardBridge(eb1.data, &.{ v_tag, eb1.tag })) |eb2| {
                                                    item.bridge2_len = @intCast(@min(eb2.data.len, max_evict_bytes));
                                                    @memcpy(item.bridge2[0..item.bridge2_len], eb2.data[0..item.bridge2_len]);
                                                }
                                            }
                                        }
                                    }
                                    try evict_queue.append(gpa, item);
                                    evict_queued += 1;
                                },
                            }
                        }
                    }
                }
                if (auto_contra_slot) |cs| {
                    try es.supersedeSlot(cs, cur_doc_bytes_pre, cur_tag_pre);
                    auto_contra_superseded += 1;
                } else {
                    try es.add(cur_doc_bytes_pre, cur_tag_pre, cur_is_intro_pre);
                }
                // N39 populate drift-free frozen θ_0 neural embeddings for newly stored intro episodes
                if (cur_is_intro_pre and o.bridge_consolidate and o.bridge_semantic and (bridge_emb_dim > 0 or bridge_mv_k > 0) and params_0 != null) {
                    if (es.slotOfTag(cur_tag_pre)) |slot_i| {
                        const saved_p = model.params;
                        const saved_p16 = model.opt.params_f16;
                        model.params = params_0.?;
                        model.opt.params_f16 = params_0_f16;
                        if (params_0_f16.ptr != 0) dev.bindParamsShadow(params_0.?, params_0_f16);
                        if (comptime M == bdet.Model) {
                            model.setAddonActive(false);
                            model.setChunkUtf8Active(false);
                        }
                        defer {
                            model.params = saved_p;
                            model.opt.params_f16 = saved_p16;
                            if (saved_p16.ptr != 0) dev.bindParamsShadow(saved_p, saved_p16);
                            if (comptime M == bdet.Model) {
                                model.setAddonActive(true);
                                model.setChunkUtf8Active(true);
                            }
                        }
                        const sb_full = es.slotBody(slot_i);
                        const sb_emb = sb_full[0..@min(sb_full.len, 248)];
                        if (bridge_emb_dim > 0) {
                            const sb_doc = keyer.prepareEmbedText(sb_emb, bridge_doc_strip, &bridge_st_buf1);
                            if (comptime M == bdet.Model) try model.extractEmbedMode(sb_doc, bridge_emode, bridge_raw_emb_h) else try model.extractEmbed(sb_doc, bridge_raw_emb_h);
                            sem_keyer.?.project(bridge_raw_emb_h, bridge_proj_emb_h);
                            es.setSlotEmbed(slot_i, bridge_proj_emb_h);
                        }
                        if (comptime M == bdet.Model) if (bridge_mv_k > 0) {
                            const sb_mv = keyer.prepareEmbedText(sb_emb, bridge_mv_strip, &bridge_st_buf2);
                            const n_ch = try model.extractTopChunkEmbeds(sb_mv, bridge_mv_emode, bridge_mv_k, bridge_mv_raw_h);
                            const mk = bridge_mv_sk.?;
                            for (0..n_ch) |ci_k| mk.project(bridge_mv_raw_h[ci_k * bridge_mv_raw_dim ..][0..bridge_mv_raw_dim], bridge_mv_proj_h[ci_k * bridge_mv_dim ..][0..bridge_mv_dim]);
                            es.setSlotMultiVec(slot_i, bridge_mv_proj_h, n_ch);
                        };
                        if (o.epi_ivf_clusters > 0) {
                            const reb_thr = @max(@as(usize, 512), es.n / 2);
                            if (es.emb_ivf.inserts_since_rebuild >= reb_thr or es.mv_ivf.inserts_since_rebuild >= reb_thr) {
                                try es.rebuildIvf(2, o.seed ^ i);
                            }
                        }
                    }
                }
            }
            drv.version += 1;
            t_preq_s += secondsSince(io, t_pq0);

            if (o.method == .consolidate) {
                const cur_doc_bytes = drv.streamDoc(i);
                const tag = try ws.parseTag(cur_doc_bytes);
                var is_new_world = false;
                var old_cue_buf: [max_cue_bytes]u8 = @splat(0);
                var old_cue_len: usize = 0;
                if (seen_world_idx.get(tag)) |idx| {
                    seen_worlds.items[idx].count += 1;
                    seen_worlds.items[idx].last_doc = @intCast(i);
                    if (cur_is_intro_pre and seen_worlds.items[idx].cue_len > ws.tag_len) {
                        old_cue_len = seen_worlds.items[idx].cue_len;
                        @memcpy(old_cue_buf[0..old_cue_len], seen_worlds.items[idx].cue[0..old_cue_len]);
                        const new_cl: usize = @min(cue_len_cfg, cur_doc_bytes.len);
                        seen_worlds.items[idx].cue_len = @intCast(new_cl);
                        @memcpy(seen_worlds.items[idx].cue[0..new_cl], cur_doc_bytes[0..new_cl]);
                    }
                } else {
                    is_new_world = true;
                    var sw: SeenWorld = .{ .tag = tag, .count = 1, .last_doc = @intCast(i), .cue_len = @intCast(@min(cue_len_cfg, cur_doc_bytes.len)) };
                    @memcpy(sw.cue[0..sw.cue_len], cur_doc_bytes[0..sw.cue_len]);
                    try seen_world_idx.put(tag, seen_worlds.items.len);
                    try seen_worlds.append(arena, sw);
                }

                const gt_is_revision = cur_is_intro_pre and !is_new_world;
                if (o.auto_contradict and cur_is_intro_pre) {
                    if (auto_contra_hit and gt_is_revision) auto_contra_tp += 1 else if (auto_contra_hit and !gt_is_revision) auto_contra_fp += 1 else if (!auto_contra_hit and gt_is_revision) auto_contra_fn += 1;
                }
                const is_revision = if (o.auto_contradict_ignore_tag) auto_contra_hit else (gt_is_revision or auto_contra_hit);
                const reg_con = (i + 1) % o.consolidate_every == 0 or (o.consolidate_on_intro and (is_new_world or is_revision));
                const evict_batch_sz: usize = @max(@as(usize, 1), o.evict_batch);
                // N40b 2-pass consolidation:
                //   pass 0: regular live/dream consolidation cycle (leaves `evict_queue` untouched so it batches cleanly)
                //   pass 1: dedicated anchor-protected eviction-flush pass once `evict_queue >= evict_batch` (or end-of-stream)
                var con_pass: usize = 0;
                while (con_pass < 2) : (con_pass += 1) {
                    const is_evict_pass = (con_pass == 1);
                    if (!is_evict_pass and !reg_con) continue;
                    const evict_flush = o.evict_consolidate and (evict_queue.items.len >= evict_batch_sz or (i + 1 == S and evict_queue.items.len > 0));
                    if (is_evict_pass and !evict_flush) continue;
                    const is_rev_pass = (!is_evict_pass and is_revision);
                    var n_sel: usize = if (is_evict_pass)
                        R_rep
                    else if (o.replay_mode == .cur)
                        (if (seen_worlds.items[seen_world_idx.get(tag).?].count >= o.consolidate_min_docs) R_rep else 0)
                    else if (is_dream)
                        R_rep
                    else
                        selectReplayTags(seen_worlds.items, o.consolidate_min_docs, o.replay_recent, &rng, rep_tags, rep_scratch);
                    if (n_sel > 0) {
                        con_cycles += 1;
                        if (is_evict_pass) evict_flushes += 1;
                        // N22–N31 observe centered/z-scored causal topic vector + UTF-8 byte-lead signature + base/addon surprisal,
                        // claim or fork a new AddonMoE domain slot if OOD & novel, and update slot stiffness
                        if (comptime M == bdet.Model) {
                            if (!is_evict_pass) if (addon_moe) |*am| {
                                const t_ad0 = Io.Clock.awake.now(io);
                                const doc_body = cur_doc_bytes[ws.tag_len..];
                                const doc_bpb = try model.extractTopicMeans(doc_body, addon_topics_h);
                                var doc_sig: [addonmod.sig_dim]f32 = undefined;
                                var doc_sig_ptr: ?*const [addonmod.sig_dim]f32 = null;
                                if (o.addon.sig_power > 0.0) {
                                    addonmod.computeDocByteSig(doc_body, &doc_sig);
                                    doc_sig_ptr = &doc_sig;
                                }
                                const doc_bpb_addon: f32 = if (o.addon.fork_bpb > 0.0 and am.n_claimed > 0 and (o.addon.claim_bpb <= 0.0 or doc_bpb >= o.addon.claim_bpb))
                                    try model.evalDocBpbWithAddon(doc_body)
                                else
                                    0.0;
                                var t_ptrs: [16][]const f32 = undefined;
                                std.debug.assert(addon_topics_h.len <= t_ptrs.len);
                                for (addon_topics_h, 0..) |sl, l| t_ptrs[l] = sl;
                                const obs = try am.observeAndMaybeClaimEx(t_ptrs[0..addon_topics_h.len], doc_sig_ptr, doc_bpb, doc_bpb_addon);
                                if (obs.in_dist_skip) {
                                    addon_id_skips += 1;
                                } else if (obs.claimed_new) {
                                    if (obs.merged_into) |mi| {
                                        try log.print("  addon MERGE slot #{d} -> #{d} & claim at doc {d} (max_cos={d:.3}, bpb={d:.2})\n", .{
                                            obs.slot + 1, mi + 1, i + 1, obs.cos, doc_bpb,
                                        });
                                    } else if (obs.recycled) {
                                        try log.print("  addon RECYCLE slot #{d}/{d} at doc {d} (max_cos={d:.3}, bpb={d:.2})\n", .{
                                            obs.slot + 1, o.addon.experts, i + 1, obs.cos, doc_bpb,
                                        });
                                    } else if (obs.forked) {
                                        try log.print("  addon FORK  slot #{d}/{d} at doc {d} (max_sim={d:.3}, rel_norm={d:.2}, bpb={d:.2}, bpb_ad={d:.2})\n", .{
                                            obs.slot + 1, o.addon.experts, i + 1, obs.cos, obs.rel_norm, doc_bpb, doc_bpb_addon,
                                        });
                                    } else {
                                        try log.print("  addon claim slot #{d}/{d} at doc {d} (max_cos={d:.3}, rel_norm={d:.2}, bpb={d:.2})\n", .{
                                            obs.slot + 1, o.addon.experts, i + 1, obs.cos, obs.rel_norm, doc_bpb,
                                        });
                                    }
                                    try log.flush();
                                }
                                if (o.addon.slot_stiff > 0.0) try am.updateSlotStiffness(&model.k);
                                t_train_s += secondsSince(io, t_ad0);
                            };
                        }
                        // N14/N19/N28 periodic single-batch refresh of functional anchor pool:
                        //   [0 .. n_base_anc)     : fresh θ_0 (M = 0) Wikipedia anchors (1 batched pass -> prevents anchor overfitting)
                        //   [n_base_anc .. P_anc) : rolling θ_self (M = 0, contrastively guided vs θ_0, 1 batched CFG pass)
                        if (P_anc > 0 and o.anchor_refresh > 0 and con_cycles > 1 and (con_cycles - 1) % o.anchor_refresh == 0) {
                            const t_ar0 = Io.Clock.awake.now(io);
                            const kv_ptr_anc = if (kv_cache != null) &kv_cache.? else null;
                            const kv_ref_anc = if (kv_ref_cache != null) &kv_ref_cache.? else null;
                            const al_pool = anc_logits_pool.?;
                            for (anc_tags, 0..) |*tg, r| {
                                tg.* = @intCast(anc_rng.below(ws.tag_space));
                                ws.writeTag(tg.*, anc_bytes[r * L_rep ..][0..ws.tag_len], null);
                            }

                            if (n_base_anc > 0) {
                                const saved_p = model.params;
                                const saved_p16 = model.opt.params_f16;
                                model.params = params_0.?;
                                model.opt.params_f16 = params_0_f16;
                                if (params_0_f16.ptr != 0) dev.bindParamsShadow(params_0.?, params_0_f16);
                                if (comptime M == bdet.Model) {
                                    model.setAddonActive(false);
                                    model.setChunkUtf8Active(false);
                                }
                                defer {
                                    model.params = saved_p;
                                    model.opt.params_f16 = saved_p16;
                                    if (saved_p16.ptr != 0) dev.bindParamsShadow(saved_p, saved_p16);
                                    if (comptime M == bdet.Model) {
                                        model.setAddonActive(true);
                                        model.setChunkUtf8Active(true);
                                    }
                                }
                                const half_base = n_base_anc / 2;
                                try drv.generateReplayEx(n_base_anc, ws.tag_len, L_rep, o.replay_temp, half_base, null, 0.0, null, .{}, kv_ptr_anc, null, &anc_rng, anc_bytes[0 .. n_base_anc * L_rep], step_logits_h, ref_logits_h);
                                const b_base_eval: usize = @max(@as(usize, 1), @min(b_gen_cap, n_base_anc));
                                const base_mbs = (n_base_anc + b_base_eval - 1) / b_base_eval;
                                try model.resetMem();
                                for (0..base_mbs) |mb| {
                                    const s0 = mb * b_base_eval;
                                    const bn = @min(b_base_eval, n_base_anc - s0);
                                    model.setShape(bn, L_rep);
                                    model.setMemMode(bn, L_rep, false);
                                    for (0..bn) |b| {
                                        const seq_b = anc_bytes[(s0 + b) * L_rep ..][0..L_rep];
                                        const in_b = inputs[b * L_rep ..][0..L_rep];
                                        const tg_b = targets[b * L_rep ..][0..L_rep];
                                        in_b[0] = @intCast(cfgmod.bos);
                                        for (0..L_rep) |t| {
                                            tg_b[t] = if (t < anc_mask_len) -1 else seq_b[t];
                                            if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                        }
                                    }
                                    try model.setBatch(inputs[0 .. bn * L_rep], targets[0 .. bn * L_rep]);
                                    try model.forward(false);
                                    con_teacher_bytes += bn * L_rep;
                                    try dev.copy(f32, al_pool.slice(s0 * L_rep * 256, bn * L_rep * 256), model.logits.slice(0, bn * L_rep * 256));
                                }
                            }

                            if (n_self_anc > 0) {
                                const half_self = n_self_anc / 2;
                                const ref_p = if (o.self_anchor_cfg > 0.0) params_0 else null;
                                const ref_p16 = if (o.self_anchor_cfg > 0.0) params_0_f16 else gpu.Buffer(u16){};
                                // N32/N33: disable AddonMoE across BOTH self-REM CFG sampling AND self-REM
                                // teacher logit recording (except addon-only) so self-REM protects SlowMoE(θ_self)
                                // cleanly without triggering CFG garbage or poisoning Latin AddonMoE slots.
                                const mute_addon_anc = (comptime M == bdet.Model) and o.consolidate_scope != .addon_only;
                                if (mute_addon_anc) model.setAddonActive(false);
                                defer if (mute_addon_anc) model.setAddonActive(true);
                                try drv.generateReplayEx(n_self_anc, ws.tag_len, L_rep, o.replay_temp, half_self, null, o.self_anchor_cfg, ref_p, ref_p16, kv_ptr_anc, kv_ref_anc, &anc_rng, anc_bytes[n_base_anc * L_rep .. P_anc * L_rep], step_logits_h, ref_logits_h);

                                const b_self_eval: usize = @max(@as(usize, 1), @min(b_gen_cap, n_self_anc));
                                const self_mbs = (n_self_anc + b_self_eval - 1) / b_self_eval;
                                try model.resetMem();
                                for (0..self_mbs) |mb| {
                                    const rel0 = mb * b_self_eval;
                                    const s0 = n_base_anc + rel0;
                                    const bn = @min(b_self_eval, n_self_anc - rel0);
                                    model.setShape(bn, L_rep);
                                    model.setMemMode(bn, L_rep, false);
                                    for (0..bn) |b| {
                                        const seq_b = anc_bytes[(s0 + b) * L_rep ..][0..L_rep];
                                        const in_b = inputs[b * L_rep ..][0..L_rep];
                                        const tg_b = targets[b * L_rep ..][0..L_rep];
                                        in_b[0] = @intCast(cfgmod.bos);
                                        for (0..L_rep) |t| {
                                            tg_b[t] = if (t < anc_mask_len) -1 else seq_b[t];
                                            if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                        }
                                    }
                                    try model.setBatch(inputs[0 .. bn * L_rep], targets[0 .. bn * L_rep]);
                                    try model.forward(false);
                                    con_teacher_bytes += bn * L_rep;
                                    try dev.copy(f32, al_pool.slice(s0 * L_rep * 256, bn * L_rep * 256), model.logits.slice(0, bn * L_rep * 256));
                                }
                                anc_has_self_pool = true;
                            }
                            anc_cursor_body = 0;
                            anc_cursor_ctx = 0;
                            anc_cursor_self = 0;
                            con_anc_refreshes += 1;
                            if (n_self_anc > 0 and (con_anc_refreshes <= 4 or con_anc_refreshes % 8 == 0)) {
                                var rem_txt: [56]u8 = undefined;
                                const rlen = @min(rem_txt.len, L_rep);
                                for (0..rlen) |ri| {
                                    const ch = anc_bytes[n_base_anc * L_rep + ri];
                                    rem_txt[ri] = if (ch >= 32 and ch < 127) ch else if (ch == '\n') '|' else '?';
                                }
                                try log.print("  anchor refresh #{d} (doc {d}, base={d}, self={d}): self_rem=\"{s}\"\n", .{
                                    con_anc_refreshes, i + 1, n_base_anc, n_self_anc, rem_txt[0..rlen],
                                });
                                try log.flush();
                            }
                            t_anc_s += secondsSince(io, t_ar0);
                        }
                        // 1. Build replay batch: current doc slices OR N40b dedicated evicted-episode flush slices + cue-prompted replay / BOS dreaming.
                        const t_dr0 = Io.Clock.awake.now(io);
                        @memset(rep_target_ends, L_rep);
                        var rep_is_synth: [32]bool = @splat(false);
                        var rep_has_ctx_teacher: [32]bool = @splat(false);
                        const tl_all = teacher_logits_all.?;
                        const cur_base: usize = if (has_cur and !is_evict_pass) @min(@max(@as(usize, 1), o.cur_slices), n_sel) else 0;
                        var gen_start: usize = cur_base;
                        var bridge_slot: ?usize = null;
                        var found_b1_data: ?[]const u8 = null;
                        var found_b2_data: ?[]const u8 = null;
                        if (cur_base > 0) {
                            const cur_is_intro = hasHeader(stream_cls[i * N ..][0..N]);
                            const cur_cue: []const u8 = if (o.cur_title_cue) blk: {
                                const w_idx = seen_world_idx.get(tag).?;
                                const sw = &seen_worlds.items[w_idx];
                                break :blk sw.cue[0..sw.cue_len];
                            } else cur_doc_bytes[0..ws.tag_len];
                            fillCurSlices(cur_doc_bytes, cur_is_intro, cur_cue, L_rep, cur_base, is_dream, rep_bytes, rep_prompt_lens);
                            // N37–N39 Sleep-Time Bidirectional + Z-Verified Semantic Bridge-Dreaming Consolidation:
                            //   Tier 1: Strict Forward Title Bridge (`cur` mentions `Title(B)`, optionally 3-hop `B -> C`)
                            //   Tier 2: Strict Reverse Title Bridge (`B` mentions `Title(cur)`, `len >= 8`)
                            //   Tier 3 (`--bridge-semantic`): High-Salience Entity / Z-Verified Neural Bridge (`z >= 5.0`)
                            // Stitches `[#tag\nTitle(cur)\n + B (+ C)]` into the final live `cur` slot so `SlowMoE`
                            // consolidates multi-hop facts parametrically without losing single-doc coverage.
                            if (o.bridge_consolidate) {
                                if (epi_store) |*es| {
                                    var is_rev_bridge = false;
                                    var is_sem_bridge = false;
                                    const b1_opt: ?episodic.SlotMatch = es.queryForwardBridge(cur_doc_bytes, &.{tag}) orelse blk_fb: {
                                        if (es.queryReverseBridge(cur_doc_bytes, &.{tag})) |rb| {
                                            is_rev_bridge = true;
                                            break :blk_fb rb;
                                        }
                                        if (o.bridge_semantic) {
                                            const sem_frontier: []const u8 = if (es.queryTag(tag)) |qm| qm.data else cur_doc_bytes;
                                            var q_vec_opt: ?[]const f32 = null;
                                            var q_mv_opt: ?[]const f32 = null;
                                            var q_mv_n: usize = 0;
                                            if (es.slotOfTag(tag)) |cur_s| {
                                                if (bridge_emb_dim > 0 and es.dequantSlotEmbed(cur_s, bridge_proj_emb_h)) q_vec_opt = bridge_proj_emb_h;
                                                if (bridge_mv_k > 0) {
                                                    q_mv_n = es.dequantSlotMultiVec(cur_s, bridge_mv_proj_h);
                                                    if (q_mv_n > 0) q_mv_opt = bridge_mv_proj_h;
                                                }
                                            }
                                            const z_req: f32 = if (o.epi_z_admit > 0.0) o.epi_z_admit else 5.0;
                                            if (es.querySemanticBridge(sem_frontier, q_vec_opt, q_mv_opt, q_mv_n, &.{tag}, z_req)) |sb| {
                                                is_sem_bridge = true;
                                                break :blk_fb sb;
                                            }
                                        }
                                        break :blk_fb null;
                                    };
                                    if (b1_opt) |b1| {
                                        const b2_opt = if (!is_rev_bridge and !is_sem_bridge) es.queryForwardBridge(b1.data, &.{ tag, b1.tag }) else null;
                                        found_b1_data = b1.data;
                                        found_b2_data = if (b2_opt) |b2| b2.data else null;
                                        const target_bs: ?usize = if (cur_base >= 2) (cur_base - 1) else if (n_sel >= 2) @as(usize, 1) else null;
                                        if (target_bs) |bs| {
                                            rep_prompt_lens[bs] = if (o.sleep_tagfree_chain)
                                                fillTagFreeDeductiveSlice(cur_doc_bytes, b1.data, found_b2_data, L_rep, rep_bytes[bs * L_rep ..][0..L_rep])
                                            else
                                                fillBridgeSlice(cur_doc_bytes, b1.data, found_b2_data, L_rep, rep_bytes[bs * L_rep ..][0..L_rep]);
                                            bridge_slot = bs;
                                            if (bs >= gen_start) gen_start = bs + 1;
                                            con_bridge_links += 1;
                                            if (is_rev_bridge) con_bridge_rev_links += 1;
                                            if (is_sem_bridge) con_bridge_sem_links += 1;
                                            if (b2_opt != null) con_bridge_hop3 += 1;
                                            if (o.ctx_distill_bridge and params_0 != null) {
                                                if (try drv.computeCtxTeacherLogits(cur_doc_bytes, b1.data, found_b2_data, rep_bytes[bs * L_rep ..][0..L_rep], rep_prompt_lens[bs], params_0.?, params_0_f16, tl_all.slice(bs * L_rep * 256, L_rep * 256))) {
                                                    rep_has_ctx_teacher[bs] = true;
                                                    con_bridge_ctx_distilled += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            // N41b: on unbridged intros, replace the secondary `cur` slice with a tag-free `#000000\nTitle: <A>\n<A_body>`
                            // view so single-episode entities are also directly accessible to tag-free test-time self-recall!
                            if (o.sleep_tagfree_chain and bridge_slot == null and cur_base >= 2 and (is_new_world or is_rev_pass)) {
                                const tf_s = cur_base - 1;
                                rep_prompt_lens[tf_s] = fillTagFreeDeductiveSlice(cur_doc_bytes, null, null, L_rep, rep_bytes[tf_s * L_rep ..][0..L_rep]);
                            }
                            // N41/N41b Sleep-Time Grounded QA Synthesis & In-Context Distillation strictly on unique intros & revisions
                            // (skips redundant `k=1` duplicate passage docs -> ~2x faster synthesis!).
                            const rev_reserve: usize = if (is_rev_pass and o.revision_unlearn > 0.0) 3 else 0;
                            if (o.sleep_synth and o.sleep_synth_seqs > 0 and params_0 != null and kv_cache != null and (is_new_world or is_rev_pass)) {
                                const avail_syn = (n_sel -| rev_reserve) -| gen_start;
                                const want_syn = @min(o.sleep_synth_seqs, avail_syn);
                                if (want_syn > 0) {
                                    const sres = try drv.synthesizeContextQa(
                                        cur_doc_bytes,
                                        found_b1_data,
                                        found_b2_data,
                                        cur_doc_bytes[0..ws.tag_len],
                                        L_rep,
                                        want_syn,
                                        o.sleep_synth_gain,
                                        false,
                                        o.sleep_rationale,
                                        params_0.?,
                                        params_0_f16,
                                        &kv_cache.?,
                                        &rng,
                                        step_logits_h,
                                        rep_bytes[gen_start * L_rep .. (gen_start + want_syn) * L_rep],
                                        rep_prompt_lens[gen_start .. gen_start + want_syn],
                                        rep_target_ends[gen_start .. gen_start + want_syn],
                                        tl_all.slice(gen_start * L_rep * 256, want_syn * L_rep * 256),
                                    );
                                    synth_tried += sres.n_tried;
                                    synth_accepted += sres.n_accepted;
                                    synth_rej_fmt += sres.n_rej_fmt;
                                    synth_rej_echo += sres.n_rej_echo;
                                    synth_rej_ground += sres.n_rej_ground;
                                    synth_rej_conf += sres.n_rej_conf;
                                    synth_rej_gain += sres.n_rej_gain;
                                    synth_bridge_grounded += sres.n_bridge_grounded;
                                    synth_rationales += sres.n_rationales;
                                    synth_gain_sum += sres.gain_sum;
                                    for (0..sres.n_accepted) |si| {
                                        rep_is_synth[gen_start + si] = true;
                                        rep_has_ctx_teacher[gen_start + si] = true;
                                    }
                                    gen_start += sres.n_accepted;
                                    if (sres.n_accepted > 0 and sres.sample_len > 0 and (synth_logged_samples < 8 or synth_accepted % 64 == 0)) {
                                        synth_logged_samples += 1;
                                        var s_txt: [160]u8 = undefined;
                                        const sl = @min(s_txt.len, sres.sample_len);
                                        for (0..sl) |ci_s| {
                                            const ch = sres.sample_buf[ci_s];
                                            s_txt[ci_s] = if (ch >= 32 and ch < 127) ch else if (ch == '\n') '|' else '?';
                                        }
                                        try log.print("  sleep-synth #{d} (doc {d}, gain={d:.2} bpb{s}): \"{s}\"\n", .{
                                            synth_accepted, i + 1, sres.gain_sum / @as(f64, @floatFromInt(sres.n_accepted)),
                                            if (sres.n_bridge_grounded > 0) ", bridge-hit" else "", s_txt[0..sl],
                                        });
                                        try log.flush();
                                    }
                                }
                            }
                        }
                        // N40b dedicated eviction-flush pass: drain queued high-surprisal evicted episodes (+ their bridges
                        // and optional N41 sleep-time grounded QAs) with zero dream-rollout overhead, protected by `A_anc` anchors.
                        const ev_slot_start: usize = gen_start;
                        var n_ev_slots: usize = 0;
                        var ev_popped_items: [8]EvictItem = undefined;
                        var n_ev_popped: usize = 0;
                        if (is_evict_pass and evict_queue.items.len > 0) {
                            const max_ev_slots = n_sel -| gen_start;
                            for (evict_queue.items) |*item| {
                                if (n_ev_slots >= max_ev_slots) break;
                                const s_ev = gen_start + n_ev_slots;
                                rep_prompt_lens[s_ev] = fillEvictSlice(item, L_rep, rep_bytes[s_ev * L_rep ..][0..L_rep]);
                                if (n_ev_popped < ev_popped_items.len) ev_popped_items[n_ev_popped] = item.*;
                                n_ev_slots += 1;
                                n_ev_popped += 1;
                                evict_consolidated += 1;
                                if (item.bridge_len > ws.tag_len and n_ev_slots < max_ev_slots) {
                                    const s_eb = gen_start + n_ev_slots;
                                    const b2_opt: ?[]const u8 = if (item.bridge2_len > ws.tag_len) item.bridge2[0..item.bridge2_len] else null;
                                    rep_prompt_lens[s_eb] = if (o.sleep_tagfree_chain)
                                        fillTagFreeDeductiveSlice(item.data[0..item.len], item.bridge[0..item.bridge_len], b2_opt, L_rep, rep_bytes[s_eb * L_rep ..][0..L_rep])
                                    else
                                        fillBridgeSlice(item.data[0..item.len], item.bridge[0..item.bridge_len], b2_opt, L_rep, rep_bytes[s_eb * L_rep ..][0..L_rep]);
                                    if (o.ctx_distill_bridge and params_0 != null) {
                                        if (try drv.computeCtxTeacherLogits(item.data[0..item.len], item.bridge[0..item.bridge_len], b2_opt, rep_bytes[s_eb * L_rep ..][0..L_rep], rep_prompt_lens[s_eb], params_0.?, params_0_f16, tl_all.slice(s_eb * L_rep * 256, L_rep * 256))) {
                                            rep_has_ctx_teacher[s_eb] = true;
                                            con_bridge_ctx_distilled += 1;
                                        }
                                    }
                                    n_ev_slots += 1;
                                    evict_bridges_consolidated += 1;
                                }
                            }
                            if (n_ev_popped > 0) {
                                try evict_queue.replaceRange(gpa, 0, n_ev_popped, &.{});
                            }
                            gen_start += n_ev_slots;
                            // N41 synthesize 1 grounded QA per evicted victim into remaining free flush slots before eviction!
                            if (o.sleep_synth and o.sleep_synth_seqs > 0 and params_0 != null and kv_cache != null and gen_start < n_sel) {
                                for (0..@min(n_ev_popped, ev_popped_items.len)) |ei| {
                                    if (gen_start >= n_sel) break;
                                    const it_e = &ev_popped_items[ei];
                                    if (it_e.len <= ws.tag_len + 8) continue;
                                    const eb1: ?[]const u8 = if (it_e.bridge_len > ws.tag_len) it_e.bridge[0..it_e.bridge_len] else null;
                                    const eb2: ?[]const u8 = if (it_e.bridge2_len > ws.tag_len) it_e.bridge2[0..it_e.bridge2_len] else null;
                                    const sres = try drv.synthesizeContextQa(
                                        it_e.data[0..it_e.len],
                                        eb1,
                                        eb2,
                                        it_e.data[0..ws.tag_len],
                                        L_rep,
                                        1,
                                        o.sleep_synth_gain,
                                        false,
                                        o.sleep_rationale,
                                        params_0.?,
                                        params_0_f16,
                                        &kv_cache.?,
                                        &rng,
                                        step_logits_h,
                                        rep_bytes[gen_start * L_rep .. (gen_start + 1) * L_rep],
                                        rep_prompt_lens[gen_start .. gen_start + 1],
                                        rep_target_ends[gen_start .. gen_start + 1],
                                        tl_all.slice(gen_start * L_rep * 256, L_rep * 256),
                                    );
                                    synth_tried += sres.n_tried;
                                    synth_accepted += sres.n_accepted;
                                    synth_evict_accepted += sres.n_accepted;
                                    synth_rej_fmt += sres.n_rej_fmt;
                                    synth_rej_echo += sres.n_rej_echo;
                                    synth_rej_ground += sres.n_rej_ground;
                                    synth_rej_conf += sres.n_rej_conf;
                                    synth_rej_gain += sres.n_rej_gain;
                                    synth_bridge_grounded += sres.n_bridge_grounded;
                                    synth_rationales += sres.n_rationales;
                                    synth_gain_sum += sres.gain_sum;
                                    if (sres.n_accepted > 0) {
                                        rep_is_synth[gen_start] = true;
                                        rep_has_ctx_teacher[gen_start] = true;
                                        gen_start += 1;
                                    }
                                }
                            }
                            n_sel = gen_start;
                        }
                        if (n_sel == 0) continue;
                        const ev_slot_end: usize = ev_slot_start + n_ev_slots;
                        const has_real_slots = (gen_start > 0);
                        // N34: in joint SlowMoE+AddonMoE consolidation (`has_cur` + `consolidate_scope != .addon_only`),
                        // keep AddonMoE OFF on self-generated dream sequences (generation, teacher, and student) so
                        // Latin AddonMoE slots train strictly on real live `cur` docs (`b < n_lead_cur`), preventing
                        // dream-loop model collapse while matching `ru/el/ar/ja`'s 94-100% dream-free isolation.
                        const mute_addon_dream = (comptime M == bdet.Model) and has_real_slots and o.consolidate_scope != .addon_only;
                        if (gen_start < n_sel) {
                            if (mute_addon_dream) model.setAddonActive(false);
                            defer if (mute_addon_dream) model.setAddonActive(true);
                            const n_gen = n_sel - gen_start;
                            const gen_prompt_len: usize = if (is_dream) 0 else cue_len_cfg;
                            const kv_ptr = if (kv_cache != null) &kv_cache.? else null;
                            const kv_ref_ptr = if (kv_ref_cache != null) &kv_ref_cache.? else null;
                            if (is_dream and o.dream_refresh > 1 and P_dream > 0) {
                                // N26 dream-pool amortization: refresh P_dream dreams every `dream_refresh` cycles
                                // and rotate `n_gen` dreams on intermediate cycles (still distilled under live FastMem M).
                                if (!dream_pool_valid or (con_cycles - 1) % o.dream_refresh == 0) {
                                    if (o.dream_ref == .mix and P_dream > 1) {
                                        const n_nrem = (P_dream + 1) / 2;
                                        const n_rem = P_dream - n_nrem;
                                        try drv.generateReplay(n_nrem, 0, L_rep, o.replay_temp, o.replay_no_sep, ms, o.dream_cfg, null, .{}, kv_ptr, kv_ref_ptr, &rng, dream_pool_bytes[0 .. n_nrem * L_rep], step_logits_h, ref_logits_h);
                                        try drv.generateReplay(n_rem, 0, L_rep, o.replay_temp, o.replay_no_sep, null, o.dream_cfg, params_0, params_0_f16, kv_ptr, kv_ref_ptr, &rng, dream_pool_bytes[n_nrem * L_rep .. P_dream * L_rep], step_logits_h, ref_logits_h);
                                    } else {
                                        const ref_p = if (o.dream_ref == .init) params_0 else null;
                                        const ref_p16 = if (o.dream_ref == .init) params_0_f16 else gpu.Buffer(u16){};
                                        try drv.generateReplay(P_dream, 0, L_rep, o.replay_temp, o.replay_no_sep, ms, o.dream_cfg, ref_p, ref_p16, kv_ptr, kv_ref_ptr, &rng, dream_pool_bytes[0 .. P_dream * L_rep], step_logits_h, ref_logits_h);
                                    }
                                    dream_pool_valid = true;
                                    dream_pool_cursor = 0;
                                    con_dream_refreshes += 1;
                                    con_gen_seqs += P_dream;
                                    for (0..P_dream) |r| {
                                        const seq_r = dream_pool_bytes[r * L_rep ..][0..L_rep];
                                        for (seq_r) |ch| {
                                            con_body_bytes += 1;
                                            if (isHeaderSep(ch)) con_sep_bytes += 1;
                                        }
                                        con_dream_seqs += 1;
                                        if (ws.parseTag(seq_r)) |dtag| {
                                            con_dream_tag_valid += 1;
                                            if (seen_world_idx.contains(dtag)) {
                                                con_dream_tag_hits += 1;
                                                try dream_unique_tags.put(dtag, {});
                                            }
                                        } else |_| {}
                                    }
                                }
                                for (gen_start..n_sel) |r| {
                                    const p_idx = dream_pool_cursor % P_dream;
                                    dream_pool_cursor += 1;
                                    @memcpy(rep_bytes[r * L_rep ..][0..L_rep], dream_pool_bytes[p_idx * L_rep ..][0..L_rep]);
                                    rep_prompt_lens[r] = 0;
                                }
                            } else {
                                if (is_dream) {
                                    for (gen_start..n_sel) |r| rep_prompt_lens[r] = 0;
                                } else {
                                    for (gen_start..n_sel) |r| {
                                        const w_idx = seen_world_idx.get(rep_tags[r]).?;
                                        const sw = &seen_worlds.items[w_idx];
                                        @memcpy(rep_bytes[r * L_rep ..][0..sw.cue_len], sw.cue[0..sw.cue_len]);
                                        rep_prompt_lens[r] = sw.cue_len;
                                    }
                                }
                                if (o.dream_ref == .mix and n_gen > 1) {
                                    const n_nrem = (n_gen + 1) / 2;
                                    const n_rem = n_gen - n_nrem;
                                    // NREM hippocampal dreams: f(θ, M) contrastively guided against f(θ, 0).
                                    try drv.generateReplay(n_nrem, gen_prompt_len, L_rep, o.replay_temp, o.replay_no_sep, ms, o.dream_cfg, null, .{}, kv_ptr, kv_ref_ptr, &rng, rep_bytes[gen_start * L_rep .. (gen_start + n_nrem) * L_rep], step_logits_h, ref_logits_h);
                                    // REM neocortical dreams: f(θ, 0) contrastively guided against f(θ_0, 0).
                                    try drv.generateReplay(n_rem, gen_prompt_len, L_rep, o.replay_temp, o.replay_no_sep, null, o.dream_cfg, params_0, params_0_f16, kv_ptr, kv_ref_ptr, &rng, rep_bytes[(gen_start + n_nrem) * L_rep .. n_sel * L_rep], step_logits_h, ref_logits_h);
                                } else {
                                    const ref_p = if (o.dream_ref == .init) params_0 else null;
                                    const ref_p16 = if (o.dream_ref == .init) params_0_f16 else gpu.Buffer(u16){};
                                    try drv.generateReplay(n_gen, gen_prompt_len, L_rep, o.replay_temp, o.replay_no_sep, ms, o.dream_cfg, ref_p, ref_p16, kv_ptr, kv_ref_ptr, &rng, rep_bytes[gen_start * L_rep .. n_sel * L_rep], step_logits_h, ref_logits_h);
                                }
                                con_gen_seqs += n_gen;
                                for (gen_start..n_sel) |r| {
                                    const seq_r = rep_bytes[r * L_rep ..][0..L_rep];
                                    for (seq_r[rep_prompt_lens[r]..L_rep]) |ch| {
                                        con_body_bytes += 1;
                                        if (isHeaderSep(ch)) con_sep_bytes += 1;
                                    }
                                    if (is_dream) {
                                        con_dream_seqs += 1;
                                        if (ws.parseTag(seq_r)) |dtag| {
                                            con_dream_tag_valid += 1;
                                            if (seen_world_idx.contains(dtag)) {
                                                con_dream_tag_hits += 1;
                                                try dream_unique_tags.put(dtag, {});
                                            }
                                        } else |_| {}
                                    }
                                }
                            }
                        }

                        // N21 consolidation-time episodic-copy preservation (`--epi-copy-anchor`):
                        // when an episodic hit exists for the current doc (and NOT a belief revision),
                        // overwrite the final dream slot with `[ep(half_l), cur_doc(L_rep - half_l)]`
                        // scored under immutable θ_0 (M = 0) so SlowMoE preserves θ_0's verbatim copy behavior.
                        const has_epi_copy = (!is_evict_pass and o.epi_copy_anchor and preq_epi_hit != null and !is_rev_pass and n_sel > gen_start and params_0 != null);
                        if (has_epi_copy) {
                            const ep = preq_epi_hit.?.data;
                            const half_l: usize = @min(ep.len, L_rep / 2);
                            const doc_part: usize = L_rep - half_l;
                            if (half_l > 0 and doc_part > ws.tag_len) {
                                const dst_s = rep_bytes[(n_sel - 1) * L_rep ..][0..L_rep];
                                @memcpy(dst_s[0..half_l], ep[0..half_l]);
                                @memcpy(dst_s[half_l..L_rep], cur_doc_bytes[0..doc_part]);
                                rep_prompt_lens[n_sel - 1] = half_l + ws.tag_len;
                            }
                        }

                        // N22 active parametric unlearning on belief revisions (`--revision-unlearn <w>`):
                        // when a seen world receives a revision intro (`is_revision`), populate slot `u_slot`
                        // with stale v1 text (either the superseded `old_ep` snapshot + contrastive continuation,
                        // or a 0 B self-dreamed contrastive `f(θ, 0)` vs `f(θ_0, 0)` rollout prompted with `#tag\n`)
                        // and distill it back to immutable `θ_0 (M = 0)` via soft KL scaled by `o.revision_unlearn`.
                        const has_rev_unlearn = (is_rev_pass and o.revision_unlearn > 0.0 and n_sel > gen_start and params_0 != null);
                        const u_slot: usize = if (n_sel > 0) n_sel - 1 else 0;
                        var has_rev_unlearn2 = false;
                        const u_slot2: usize = if (n_sel >= 2) n_sel - 2 else 0;
                        var has_rev_unlearn3 = false;
                        const u_slot3: usize = if (n_sel >= 3) n_sel - 3 else 0;
                        if (has_rev_unlearn) {
                            con_rev_unlearn_cycles += 1;
                            const dst_u = rep_bytes[u_slot * L_rep ..][0..L_rep];
                            const kv_ptr_u = if (kv_cache != null) &kv_cache.? else null;
                            const kv_ref_u = if (kv_ref_cache != null) &kv_ref_cache.? else null;
                            if (stale_ep_len > ws.tag_len) {
                                const cp = @min(stale_ep_len, L_rep);
                                @memcpy(dst_u[0..cp], stale_ep_buf[0..cp]);
                                if (cp < L_rep) {
                                    try drv.generateReplay(1, cp, L_rep, o.replay_temp, true, null, 1.5, params_0, params_0_f16, kv_ptr_u, kv_ref_u, &rng, dst_u, step_logits_h, ref_logits_h);
                                }
                                // N37 Sleep-Time Ripple Unlearning: trace the stale bridge chain from superseded `old_ep`
                                // (`Org_v1 -> Dir_v1 [-> Uni_v1]`) and distill it back to `θ_0 (M = 0)` as well!
                                var stale_b1_data: ?[]const u8 = null;
                                var stale_b2_data: ?[]const u8 = null;
                                if (o.bridge_consolidate) {
                                    if (epi_store) |*es| {
                                        if (es.queryForwardBridge(stale_ep_buf[0..stale_ep_len], &.{tag})) |old_b1| {
                                            const old_b2_opt = es.queryForwardBridge(old_b1.data, &.{ tag, old_b1.tag });
                                            stale_b1_data = old_b1.data;
                                            stale_b2_data = if (old_b2_opt) |b2| b2.data else null;
                                            if (n_sel >= gen_start + 2 and (bridge_slot == null or u_slot2 != bridge_slot.?)) {
                                                rep_prompt_lens[u_slot2] = if (o.sleep_tagfree_chain)
                                                    fillTagFreeDeductiveSlice(stale_ep_buf[0..stale_ep_len], old_b1.data, stale_b2_data, L_rep, rep_bytes[u_slot2 * L_rep ..][0..L_rep])
                                                else
                                                    fillBridgeSlice(stale_ep_buf[0..stale_ep_len], old_b1.data, stale_b2_data, L_rep, rep_bytes[u_slot2 * L_rep ..][0..L_rep]);
                                                has_rev_unlearn2 = true;
                                                con_bridge_unlearns += 1;
                                            } else {
                                                rep_prompt_lens[u_slot] = if (o.sleep_tagfree_chain)
                                                    fillTagFreeDeductiveSlice(stale_ep_buf[0..stale_ep_len], old_b1.data, stale_b2_data, L_rep, dst_u)
                                                else
                                                    fillBridgeSlice(stale_ep_buf[0..stale_ep_len], old_b1.data, stale_b2_data, L_rep, dst_u);
                                                con_bridge_unlearns += 1;
                                            }
                                        }
                                    }
                                }
                                // N41 Counterfactual Revision QA Unlearning: synthesize a stale v1 QA from `[old_ep, old_b1, (old_b2)]`
                                // and distill its Answer_v1 span back to no-context `θ_0 (M = 0)` to surgically erase stale QA mappings!
                                if (o.sleep_synth and kv_cache != null and n_sel >= gen_start + 3 and u_slot3 >= gen_start) {
                                    const ures = try drv.synthesizeContextQa(
                                        stale_ep_buf[0..stale_ep_len],
                                        stale_b1_data,
                                        stale_b2_data,
                                        stale_ep_buf[0..ws.tag_len],
                                        L_rep,
                                        1,
                                        o.sleep_synth_gain,
                                        true,
                                        o.sleep_rationale,
                                        params_0.?,
                                        params_0_f16,
                                        &kv_cache.?,
                                        &rng,
                                        step_logits_h,
                                        rep_bytes[u_slot3 * L_rep .. (u_slot3 + 1) * L_rep],
                                        rep_prompt_lens[u_slot3 .. u_slot3 + 1],
                                        rep_target_ends[u_slot3 .. u_slot3 + 1],
                                        tl_all.slice(u_slot3 * L_rep * 256, L_rep * 256),
                                    );
                                    if (ures.n_accepted > 0) {
                                        has_rev_unlearn3 = true;
                                        rep_has_ctx_teacher[u_slot3] = true;
                                        synth_rev_unlearns += 1;
                                    }
                                }
                            } else if (old_cue_len > ws.tag_len) {
                                // N23 title-cue prompted counterfactual unlearning (10 KB cue storage vs 66 KB EpisodicStore)
                                const cp = @min(old_cue_len, L_rep - 1);
                                @memcpy(dst_u[0..cp], old_cue_buf[0..cp]);
                                try drv.generateReplay(1, cp, L_rep, o.replay_temp, true, null, 2.0, params_0, params_0_f16, kv_ptr_u, kv_ref_u, &rng, dst_u, step_logits_h, ref_logits_h);
                            } else {
                                @memcpy(dst_u[0..ws.tag_len], cur_doc_bytes[0..ws.tag_len]);
                                try drv.generateReplay(1, ws.tag_len, L_rep, o.replay_temp, true, null, 1.5, params_0, params_0_f16, kv_ptr_u, kv_ref_u, &rng, dst_u, step_logits_h, ref_logits_h);
                            }
                            if (rep_prompt_lens[u_slot] == 0 or rep_prompt_lens[u_slot] >= L_rep) rep_prompt_lens[u_slot] = ws.tag_len;
                        }

                        t_dream_s += secondsSince(io, t_dr0);

                        // 2. Teacher forward pass (θ_snap, M active, do_write = false) -> teacher_logits_all
                        const t_tr0 = Io.Clock.awake.now(io);
                        const n_mbs = (n_sel + b_step_max - 1) / b_step_max;
                        for (0..n_mbs) |mb| {
                            const s0 = mb * b_step_max;
                            const bn = @min(b_step_max, n_sel - s0);
                            var need_fm_mb = sel_active;
                            for (0..bn) |b| {
                                if (!rep_has_ctx_teacher[s0 + b]) need_fm_mb = true;
                            }
                            if (!need_fm_mb) continue;
                            try drv.replicateMem(ms, bn);
                            model.setShape(bn, L_rep);
                            model.setMemMode(bn, L_rep, false);
                            for (0..bn) |b| {
                                const seq_b = rep_bytes[(s0 + b) * L_rep ..][0..L_rep];
                                const p_len = rep_prompt_lens[s0 + b];
                                const t_end = rep_target_ends[s0 + b];
                                const in_b = inputs[b * L_rep ..][0..L_rep];
                                const tg_b = targets[b * L_rep ..][0..L_rep];
                                in_b[0] = @intCast(cfgmod.bos);
                                for (0..L_rep) |t| {
                                    tg_b[t] = if (t < p_len or t >= t_end) -1 else seq_b[t];
                                    if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                }
                            }
                            try model.setBatch(inputs[0 .. bn * L_rep], targets[0 .. bn * L_rep]);
                            if (mute_addon_dream) {
                                const cur_in_mb: usize = if (s0 < gen_start) @min(bn, gen_start - s0) else 0;
                                if (cur_in_mb == 0) {
                                    model.setAddonActive(false);
                                } else if (cur_in_mb < bn) {
                                    if (addon_moe) |*am| am.active_batch_limit = cur_in_mb;
                                }
                            }
                            defer if (mute_addon_dream) {
                                model.setAddonActive(true);
                                if (addon_moe) |*am| am.active_batch_limit = 0;
                            };
                            try model.forward(false);
                            con_teacher_bytes += bn * L_rep;
                            for (0..bn) |b| {
                                if (!rep_has_ctx_teacher[s0 + b]) {
                                    try dev.copy(f32, tl_all.slice((s0 + b) * L_rep * 256, L_rep * 256), model.logits.slice(b * L_rep * 256, L_rep * 256));
                                }
                            }
                            if (sel_active) {
                                if (comptime M == gpt.Model) {
                                    try dev.download(i32, tok_banks_h[s0 * L_rep * topk_u ..][0 .. bn * L_rep * topk_u], model.fm.topk_idx.slice(0, bn * L_rep * topk_u));
                                    try dev.download(f32, tok_weights_h[s0 * L_rep * topk_u ..][0 .. bn * L_rep * topk_u], model.fm.topk_w.slice(0, bn * L_rep * topk_u));
                                } else {
                                    const is_l2_cls = model.c.hasL2MainCls();
                                    const Tc_m = if (is_l2_cls) model.Tc2 else model.Tc;
                                    try dev.download(i32, tmp_cid_h[0 .. bn * L_rep], model.cid.slice(0, bn * L_rep));
                                    if (is_l2_cls) try dev.download(i32, tmp_cid2_h[0 .. bn * model.Tc], model.cid2.slice(0, bn * model.Tc));
                                    try dev.download(i32, tmp_idx_h[0 .. bn * Tc_m * topk_u], model.fm.topk_idx.slice(0, bn * Tc_m * topk_u));
                                    try dev.download(f32, tmp_w_h[0 .. bn * Tc_m * topk_u], model.fm.topk_w.slice(0, bn * Tc_m * topk_u));
                                    for (0..bn) |b| for (0..L_rep) |t| {
                                        const c1_id: usize = @intCast(tmp_cid_h[b * L_rep + t]);
                                        const c_id: usize = if (is_l2_cls) @intCast(tmp_cid2_h[b * model.Tc + c1_id]) else c1_id;
                                        const dst_tok = (s0 + b) * L_rep + t;
                                        const src_tok = b * Tc_m + c_id;
                                        for (0..topk_u) |a| {
                                            tok_banks_h[dst_tok * topk_u + a] = tmp_idx_h[src_tok * topk_u + a];
                                            tok_weights_h[dst_tok * topk_u + a] = tmp_w_h[src_tok * topk_u + a];
                                        }
                                    };
                                }
                            }
                        }

                        if (has_epi_copy or has_rev_unlearn) {
                            // Overwrite the episodic-copy or revision-unlearn slot(s)' teacher logits with immutable θ_0 (M = 0)
                            var t_slots: [2]usize = undefined;
                            var n_ts: usize = 1;
                            t_slots[0] = if (has_rev_unlearn) u_slot else (n_sel - 1);
                            if (has_rev_unlearn2) {
                                t_slots[1] = u_slot2;
                                n_ts = 2;
                            }
                            const saved_p = model.params;
                            const saved_p16 = model.opt.params_f16;
                            model.params = params_0.?;
                            model.opt.params_f16 = params_0_f16;
                            if (params_0_f16.ptr != 0) dev.bindParamsShadow(params_0.?, params_0_f16);
                            if (comptime M == bdet.Model) {
                                model.setAddonActive(false);
                                model.setChunkUtf8Active(false);
                            }
                            defer {
                                model.params = saved_p;
                                model.opt.params_f16 = saved_p16;
                                if (saved_p16.ptr != 0) dev.bindParamsShadow(saved_p, saved_p16);
                                if (comptime M == bdet.Model) {
                                    model.setAddonActive(true);
                                    model.setChunkUtf8Active(true);
                                }
                            }
                            for (t_slots[0..n_ts]) |target_slot| {
                                try model.resetMem();
                                model.setShape(1, L_rep);
                                model.setMemMode(1, L_rep, false);
                                const seq_b = rep_bytes[target_slot * L_rep ..][0..L_rep];
                                const p_len = rep_prompt_lens[target_slot];
                                inputs[0] = @intCast(cfgmod.bos);
                                for (0..L_rep) |t| {
                                    targets[t] = if (t < p_len) -1 else seq_b[t];
                                    if (t + 1 < L_rep) inputs[t + 1] = seq_b[t];
                                }
                                try model.setBatch(inputs[0..L_rep], targets[0..L_rep]);
                                try model.forward(false);
                                try dev.copy(f32, tl_all.slice(target_slot * L_rep * 256, L_rep * 256), model.logits.slice(0, L_rep * 256));
                            }
                        }

                        // Pre-consolidation KL diagnostic (M = 0) — skipped on non-logged cycles when kl_thresh == 0 and !sel_active (N25 exact speedup)
                        const inv_temp: f32 = 1.0 / o.distill_temp;
                        const want_con_log = (con_cycles <= 5 or con_cycles % 16 == 0);
                        const need_kl_diag = (sel_active or o.kl_thresh > 0.0 or want_con_log);
                        if (need_kl_diag) {
                            try model.resetMem();
                            for (0..n_mbs) |mb| {
                                const s0 = mb * b_step_max;
                                const bn = @min(b_step_max, n_sel - s0);
                                model.setShape(bn, L_rep);
                                model.setMemMode(bn, L_rep, false);
                                for (0..bn) |b| {
                                    const seq_b = rep_bytes[(s0 + b) * L_rep ..][0..L_rep];
                                    const p_len = rep_prompt_lens[s0 + b];
                                    const t_end = rep_target_ends[s0 + b];
                                    const in_b = inputs[b * L_rep ..][0..L_rep];
                                    const tg_b = targets[b * L_rep ..][0..L_rep];
                                    in_b[0] = @intCast(cfgmod.bos);
                                    for (0..L_rep) |t| {
                                        tg_b[t] = if (t < p_len or t >= t_end) -1 else seq_b[t];
                                        if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                    }
                                }
                                try model.setBatch(inputs[0 .. bn * L_rep], targets[0 .. bn * L_rep]);
                                try model.forward(false);
                                const n_tok = bn * L_rep;
                                if (sel_use_ce) try model.getLosses(ce_before_h[s0 * L_rep ..][0..n_tok]);
                                try dev.launch(model.k.kl_distill, ops.grid1(n_tok * 32, 256), .{ 256, 1, 1 }, 0, .{
                                    model.logits.ptr, tl_all.slice(s0 * L_rep * 256, n_tok * 256).ptr, model.targets.ptr, model.loss_tok.ptr,
                                    ops.ci(n_tok),    ops.ci(256),                                     @as(f32, 0.0),     @as(f32, 1.0),
                                    @as(f32, 0.0),    @as(f32, 0.0),                                   @as(f32, 0.0),
                                });
                                try model.getLosses(kl_before_h[s0 * L_rep ..][0..n_tok]);
                            }
                            for (0..n_sel) |r| for (rep_prompt_lens[r]..rep_target_ends[r]) |t| {
                                const kl_v = kl_before_h[r * L_rep + t];
                                con_kl_before_sum += kl_v;
                                con_kl_tokens += 1;
                                if (o.kl_thresh <= 0.0 or kl_v >= o.kl_thresh) con_kl_active_tokens += 1;
                            };
                        }

                        // 3. Slow-weight distillation steps (M = 0, FastMem params frozen).
                        // When A_anc > 0, each mini-batch mixes b_rep replay sequences with A_anc
                        // functional-anchor sequences (θ_0, or dual θ_0 + θ_self REM when self_anchor_frac > 0).
                        if (comptime M == bdet.Model) {
                            if (moe_stiff_d) |sb| {
                                const ref_sc: f32 = if (o.anchor_clip > 0) o.anchor_clip * 0.5 else 0.0025;
                                const cur_unstiff: f32 = if (is_rev_pass) o.revision_unstiff else if (is_evict_pass) o.evict_unstiff else 0.0;
                                try model.computeMoeStiffnessEx(params_0.?, sb, o.expert_stiff, ref_sc, o.expert_stiff_thresh, o.expert_stiff_power, cur_unstiff);
                                if (con_cycles <= 5 or con_cycles % 16 == 0) {
                                    try dev.download(f32, moe_stiff_h, sb);
                                    var sm: f64 = 0;
                                    var smin: f64 = 1.0;
                                    var n_free: usize = 0;
                                    for (moe_stiff_h) |v| {
                                        sm += v;
                                        smin = @min(smin, @as(f64, v));
                                        if (v >= 0.90) n_free += 1;
                                    }
                                    con_stiff_mean_last = sm / @as(f64, @floatFromInt(moe_stiff_h.len));
                                    con_stiff_min_last = smin;
                                    con_stiff_free_last = @as(f64, @floatFromInt(n_free)) / @as(f64, @floatFromInt(moe_stiff_h.len));
                                }
                            }
                        }
                        var last_gn: f32 = 0;
                        const b_rep_step = @max(@as(usize, 1), b_step_max - A_anc);
                        var rep_cursor: usize = 0;
                        var cur_cursor: usize = 0;
                        const cycle_plan: MetaPlasticityController.Plan = if (o.auto_plasticity)
                            meta_plast.planCycle(
                                o.consolidate_steps,
                                is_rev_pass or bridge_slot != null,
                                is_evict_pass,
                                o.auto_kl_target,
                                o.auto_lr_min,
                                o.auto_lr_max,
                                con_stiff_free_last,
                            )
                        else
                            .{ .lr_mult = 1.0, .steps = o.consolidate_steps };
                        const eff_con_steps = cycle_plan.steps;
                        for (0..eff_con_steps) |step| {
                            const bn_rep = if (A_anc > 0) @min(b_rep_step, n_sel) else blk: {
                                const mb = step % n_mbs;
                                const s0 = mb * b_step_max;
                                break :blk @min(b_step_max, n_sel - s0);
                            };
                            const bn = bn_rep + A_anc;
                            const n_tok = bn * L_rep;
                            var n_act: usize = 0;
                            try model.resetMem();
                            model.setShape(bn, L_rep);
                            model.setMemMode(bn, L_rep, false);
                            var tl_step_buf_cur: ops.Buf = undefined;
                            var slot_is_cur: [32]bool = @splat(false);
                            var slot_is_evict: [32]bool = @splat(false);
                            var slot_is_synth: [32]bool = @splat(false);
                            var slot_is_ctx_bridge: [32]bool = @splat(false);
                            var slot_is_unlearn: [32]bool = @splat(false);
                            if (A_anc == 0) {
                                const mb = step % n_mbs;
                                const s0 = mb * b_step_max;
                                for (0..bn_rep) |b| {
                                    const s_idx = s0 + b;
                                    slot_is_cur[b] = (has_real_slots and (s_idx < gen_start or (bridge_slot != null and s_idx == bridge_slot.?)));
                                    slot_is_evict[b] = (n_ev_slots > 0 and s_idx >= ev_slot_start and s_idx < ev_slot_end);
                                    slot_is_synth[b] = rep_is_synth[s_idx];
                                    slot_is_ctx_bridge[b] = (!rep_is_synth[s_idx] and rep_has_ctx_teacher[s_idx]);
                                    slot_is_unlearn[b] = (has_rev_unlearn and s_idx == u_slot) or (has_rev_unlearn2 and s_idx == u_slot2) or (has_rev_unlearn3 and s_idx == u_slot3);
                                    const seq_b = rep_bytes[s_idx * L_rep ..][0..L_rep];
                                    const p_len = rep_prompt_lens[s_idx];
                                    const t_end = rep_target_ends[s_idx];
                                    const in_b = inputs[b * L_rep ..][0..L_rep];
                                    const tg_b = targets[b * L_rep ..][0..L_rep];
                                    in_b[0] = @intCast(cfgmod.bos);
                                    for (0..L_rep) |t| {
                                        tg_b[t] = if (t < p_len or t >= t_end) -1 else seq_b[t];
                                        if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                    }
                                    n_act += t_end -| p_len;
                                }
                                tl_step_buf_cur = tl_all.slice(s0 * L_rep * 256, n_tok * 256);
                            } else {
                                const st_buf = step_tl_buf.?;
                                const al_pool = anc_logits_pool.?;
                                const seq_elems = L_rep * 256;
                                const pin_cur = (((o.replay_mode == .gen_cur or o.replay_mode == .dream_cur) and o.cur_per_step) or is_evict_pass) and gen_start > 0;
                                const unl_res_b: usize = if (has_rev_unlearn and bn_rep > 1) 1 else 0;
                                const n_pin: usize = if (is_evict_pass or o.sleep_pin_all) @min(bn_rep -| unl_res_b, gen_start) else 1;
                                const n_unl_slots: usize = @as(usize, @intFromBool(has_rev_unlearn)) + @as(usize, @intFromBool(has_rev_unlearn2)) + @as(usize, @intFromBool(has_rev_unlearn3));
                                for (0..bn_rep) |b| {
                                    const r_idx: usize = if (pin_cur and b < n_pin) blk: {
                                        const idx = cur_cursor % gen_start;
                                        cur_cursor += 1;
                                        break :blk idx;
                                    } else if (has_rev_unlearn and pin_cur and b == n_pin) blk_u: {
                                        const ui = step % @max(@as(usize, 1), n_unl_slots);
                                        if (ui == 2 and has_rev_unlearn3) break :blk_u u_slot3;
                                        if (ui == 1 and has_rev_unlearn2) break :blk_u u_slot2;
                                        if (ui == 1 and !has_rev_unlearn2 and has_rev_unlearn3) break :blk_u u_slot3;
                                        break :blk_u u_slot;
                                    } else if (pin_cur and n_sel > gen_start) blk: {
                                        const idx = gen_start + (rep_cursor % (n_sel - gen_start));
                                        rep_cursor += 1;
                                        break :blk idx;
                                    } else blk: {
                                        const idx = rep_cursor % n_sel;
                                        rep_cursor += 1;
                                        break :blk idx;
                                    };
                                    slot_is_cur[b] = (has_real_slots and (r_idx < gen_start or (bridge_slot != null and r_idx == bridge_slot.?)));
                                    slot_is_evict[b] = (n_ev_slots > 0 and r_idx >= ev_slot_start and r_idx < ev_slot_end);
                                    slot_is_synth[b] = rep_is_synth[r_idx];
                                    slot_is_ctx_bridge[b] = (!rep_is_synth[r_idx] and rep_has_ctx_teacher[r_idx]);
                                    slot_is_unlearn[b] = (has_rev_unlearn and r_idx == u_slot) or (has_rev_unlearn2 and r_idx == u_slot2) or (has_rev_unlearn3 and r_idx == u_slot3);
                                    const seq_b = rep_bytes[r_idx * L_rep ..][0..L_rep];
                                    const p_len = rep_prompt_lens[r_idx];
                                    const t_end = rep_target_ends[r_idx];
                                    const in_b = inputs[b * L_rep ..][0..L_rep];
                                    const tg_b = targets[b * L_rep ..][0..L_rep];
                                    in_b[0] = @intCast(cfgmod.bos);
                                    for (0..L_rep) |t| {
                                        tg_b[t] = if (t < p_len or t >= t_end) -1 else seq_b[t];
                                        if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                    }
                                    n_act += t_end -| p_len;
                                    try dev.copy(f32, st_buf.slice(b * seq_elems, seq_elems), tl_all.slice(r_idx * seq_elems, seq_elems));
                                }
                                const base_pool_len = if (anc_has_self_pool and n_self_anc > 0) n_base_anc else n_init_anc;
                                const half_base_pool = base_pool_len / 2;
                                for (0..A_anc) |a| {
                                    const b = bn_rep + a;
                                    var a_idx: usize = 0;
                                    const use_self: bool = if (anc_has_self_pool and n_self_anc > 0) (if (n_base_anc == 0) true else blk: {
                                        anc_self_acc += @as(f64, o.self_anchor_frac);
                                        if (anc_self_acc >= 1.0) {
                                            anc_self_acc -= 1.0;
                                            break :blk true;
                                        }
                                        break :blk false;
                                    }) else false;
                                    if (use_self) {
                                        const pool_off: usize = n_base_anc;
                                        const pool_len: usize = n_self_anc;
                                        a_idx = pool_off + (anc_cursor_self % pool_len);
                                        anc_cursor_self += 1;
                                        var tries: usize = 1;
                                        while (seen_world_idx.contains(anc_tags[a_idx]) and tries < pool_len) : (tries += 1) {
                                            a_idx = pool_off + (anc_cursor_self % pool_len);
                                            anc_cursor_self += 1;
                                        }
                                    } else {
                                        // Alternate body-only [0..half_base_pool) and header+body [half_base_pool..base_pool_len)
                                        // across the θ_0 pool, skipping any tag already seen in the stream.
                                        const use_body = ((a + step) % 2 == 0);
                                        const pool_off: usize = if (use_body) 0 else half_base_pool;
                                        const pool_len: usize = if (use_body) half_base_pool else base_pool_len - half_base_pool;
                                        const cur_ptr = if (use_body) &anc_cursor_body else &anc_cursor_ctx;
                                        a_idx = pool_off + (cur_ptr.* % pool_len);
                                        cur_ptr.* += 1;
                                        var tries: usize = 1;
                                        while (seen_world_idx.contains(anc_tags[a_idx]) and tries < pool_len) : (tries += 1) {
                                            a_idx = pool_off + (cur_ptr.* % pool_len);
                                            cur_ptr.* += 1;
                                        }
                                    }
                                    const seq_b = anc_bytes[a_idx * L_rep ..][0..L_rep];
                                    const in_b = inputs[b * L_rep ..][0..L_rep];
                                    const tg_b = targets[b * L_rep ..][0..L_rep];
                                    in_b[0] = @intCast(cfgmod.bos);
                                    for (0..L_rep) |t| {
                                        tg_b[t] = if (t < anc_mask_len) -1 else seq_b[t];
                                        if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                    }
                                    n_act += L_rep - anc_mask_len;
                                    try dev.copy(f32, st_buf.slice(b * seq_elems, seq_elems), al_pool.slice(a_idx * seq_elems, seq_elems));
                                }
                                tl_step_buf_cur = st_buf.slice(0, n_tok * 256);
                            }
                            try model.setBatch(inputs[0..n_tok], targets[0..n_tok]);
                            // N34: isolate AddonMoE strictly to leading live `cur` doc slices (`b < n_lead_cur`)
                            // during joint SlowMoE+AddonMoE consolidation so dream & anchor rows train SlowMoE
                            // cleanly without exposing Latin AddonMoE slots to dream-loop model collapse.
                            var n_lead_cur: usize = 0;
                            while (n_lead_cur < bn_rep and slot_is_cur[n_lead_cur]) : (n_lead_cur += 1) {}
                            if (mute_addon_dream) {
                                if (n_lead_cur == 0) {
                                    model.setAddonActive(false);
                                } else if (n_lead_cur < bn) {
                                    if (addon_moe) |*am| am.active_batch_limit = n_lead_cur;
                                }
                            } else if (comptime M == bdet.Model) {
                                if (addon_moe) |*am| {
                                    if (A_anc > 0 and o.consolidate_scope != .addon_only) am.active_batch_limit = bn_rep;
                                }
                            }
                            if (comptime M == bdet.Model) if (chunk_utf8) |*ca| {
                                // N42b: isolate ChunkUtf8Adapter backward strictly to leading live `cur` rows
                                // so self-generated dream & anchor rows never corrupt script chunking transitions.
                                if (has_real_slots) {
                                    if (n_lead_cur == 0) {
                                        ca.active = false;
                                    } else {
                                        ca.active_batch_limit = n_lead_cur;
                                    }
                                } else if (A_anc > 0) {
                                    ca.active_batch_limit = bn_rep;
                                }
                            };
                            defer if (comptime M == bdet.Model) {
                                if (mute_addon_dream) model.setAddonActive(true);
                                if (addon_moe) |*am| am.active_batch_limit = 0;
                                if (chunk_utf8) |*ca| {
                                    ca.active = true;
                                    ca.active_batch_limit = 0;
                                }
                            };
                            try model.forward(false);
                            const gscale: f32 = 1.0 / @as(f32, @floatFromInt(@max(@as(usize, 1), n_act)));
                            const mixed_cur_gen = (o.replay_mode == .gen_cur or o.replay_mode == .dream_cur or n_ev_slots > 0 or o.sleep_synth or o.ctx_distill_bridge);
                            if (A_anc == 0 and !mixed_cur_gen and !has_rev_unlearn) {
                                try dev.launch(model.k.kl_distill, ops.grid1(n_tok * 32, 256), .{ 256, 1, 1 }, 0, .{
                                    model.logits.ptr, tl_step_buf_cur.ptr, model.targets.ptr, model.loss_tok.ptr,
                                    ops.ci(n_tok),    ops.ci(256),         o.distill_alpha,   inv_temp,
                                    gscale,           o.kl_thresh,         o.surp_thresh,
                                });
                            } else {
                                if (mixed_cur_gen or has_rev_unlearn) {
                                    // Apply distill_alpha & surp_thresh only to real current/evicted docs; pure soft KL on generated/dreamed replay;
                                    // N41 sleep-synth slots use in-context soft KL + CE (`sleep_synth_alpha`) weighted by `sleep_synth_weight`;
                                    // N41 ctx-distilled bridge slots blend in-context teacher KL + CE (`sleep_synth_alpha`);
                                    // revision-unlearn slots use pure soft KL to θ_0 weighted by `o.revision_unlearn` (never masked).
                                    for (0..bn_rep) |b| {
                                        const row0 = b * L_rep;
                                        const is_unl = slot_is_unlearn[b];
                                        const is_syn = slot_is_synth[b];
                                        const is_cb = slot_is_ctx_bridge[b];
                                        const a_b: f32 = if (is_unl) 0.0 else if (is_syn or is_cb) o.sleep_synth_alpha else if (slot_is_evict[b]) @max(o.distill_alpha, 0.5) else if (slot_is_cur[b] or !mixed_cur_gen) o.distill_alpha else 0.0;
                                        const s_b: f32 = if (is_unl or is_syn or is_cb) 0.0 else if (slot_is_cur[b] or !mixed_cur_gen) o.surp_thresh else 0.0;
                                        const kl_b: f32 = if (is_unl or is_syn or is_cb) 0.0 else o.kl_thresh;
                                        const gs_b: f32 = if (is_unl) gscale * o.revision_unlearn else if (is_syn) gscale * o.sleep_synth_weight else gscale;
                                        try dev.launch(model.k.kl_distill, ops.grid1(L_rep * 32, 256), .{ 256, 1, 1 }, 0, .{
                                            model.logits.slice(row0 * 256, L_rep * 256).ptr,
                                            tl_step_buf_cur.slice(row0 * 256, L_rep * 256).ptr,
                                            model.targets.slice(row0, L_rep).ptr,
                                            model.loss_tok.slice(row0, L_rep).ptr,
                                            ops.ci(L_rep), ops.ci(256), a_b, inv_temp, gs_b, kl_b, s_b,
                                        });
                                    }
                                } else {
                                    const n_rep_tok = bn_rep * L_rep;
                                    try dev.launch(model.k.kl_distill, ops.grid1(n_rep_tok * 32, 256), .{ 256, 1, 1 }, 0, .{
                                        model.logits.slice(0, n_rep_tok * 256).ptr,
                                        tl_step_buf_cur.slice(0, n_rep_tok * 256).ptr,
                                        model.targets.slice(0, n_rep_tok).ptr,
                                        model.loss_tok.slice(0, n_rep_tok).ptr,
                                        ops.ci(n_rep_tok), ops.ci(256), o.distill_alpha, inv_temp, gscale, o.kl_thresh, o.surp_thresh,
                                    });
                                }
                                if (A_anc > 0) {
                                    // Anchor rows always use pure soft KL (alpha = 0, kl_thresh = 0, surp_thresh = 0) weighted by anchor_weight.
                                    const row0 = bn_rep * L_rep;
                                    const n_anc_tok = A_anc * L_rep;
                                    const gscale_anc: f32 = gscale * o.anchor_weight;
                                    try dev.launch(model.k.kl_distill, ops.grid1(n_anc_tok * 32, 256), .{ 256, 1, 1 }, 0, .{
                                        model.logits.slice(row0 * 256, n_anc_tok * 256).ptr,
                                        tl_step_buf_cur.slice(row0 * 256, n_anc_tok * 256).ptr,
                                        model.targets.slice(row0, n_anc_tok).ptr,
                                        model.loss_tok.slice(row0, n_anc_tok).ptr,
                                        ops.ci(n_anc_tok), ops.ci(256), @as(f32, 0.0), inv_temp, gscale_anc, @as(f32, 0.0), @as(f32, 0.0),
                                    });
                                    if (o.auto_plasticity and step + 1 == eff_con_steps and anc_kl_h.len == n_anc_tok) {
                                        try dev.download(f32, anc_kl_h, model.loss_tok.slice(row0, n_anc_tok));
                                        var ak_s: f64 = 0;
                                        var ak_n: usize = 0;
                                        for (0..n_anc_tok) |at| {
                                            if (targets[row0 + at] >= 0) {
                                                ak_s += @as(f64, anc_kl_h[at]);
                                                ak_n += 1;
                                            }
                                        }
                                        if (ak_n > 0) meta_plast.observeAnchorKl(ak_s / @as(f64, @floatFromInt(ak_n)), o.auto_kl_target, o.auto_lr_min, o.auto_lr_max);
                                    }
                                }
                            }
                            if (comptime M == bdet.Model) {
                                if (addon_moe) |*am| try am.zeroGrads();
                                if (chunk_utf8) |*ca| try ca.zeroGrads();
                                if (o.router_adapt and o.router_free_reg > 0 and moe_stiff_d != null) {
                                    const pin_cur_b = ((o.replay_mode == .gen_cur or o.replay_mode == .dream_cur) and o.cur_per_step);
                                    model.setMoeFreeReg(o.router_free_reg, moe_stiff_d, if (pin_cur_b) 1 else bn_rep);
                                }
                            }
                            if (comptime M == bdet.Model) {
                                const bwd_scope: bdet.Model.BackwardScope = switch (o.consolidate_scope) {
                                    .main_moe => .main_moe,
                                    .addon_only => .addon_only,
                                    else => .full,
                                };
                                try model.backwardEx(bwd_scope, o.router_adapt);
                                if (o.router_adapt and o.router_free_reg > 0) model.setMoeFreeReg(0.0, null, 0);
                            } else {
                                try model.backward();
                            }
                            switch (o.consolidate_scope) {
                                .all => try model.zeroMemGrads(),
                                .upper => try model.zeroLowerGrads(),
                                .upper_ffn => try model.zeroUpperNonFfnGrads(true),
                                .main_ffn => try model.zeroUpperNonFfnGrads(false),
                                .main_moe => if (comptime M != bdet.Model) try model.zeroNonMoeGrads(),
                                .addon_only => {},
                            }
                            updates += 1;
                            const base_lr_step: f32 = if (updates < o.warmup_docs) o.lr * @as(f32, @floatFromInt(updates)) / @as(f32, @floatFromInt(o.warmup_docs)) else o.lr;
                            hp.lr = base_lr_step * cycle_plan.lr_mult;
                            hp.async_norm = !(want_con_log and step + 1 == eff_con_steps);
                            if (o.consolidate_scope == .addon_only) {
                                last_gn = 0;
                                if (comptime M == bdet.Model) {
                                    if (addon_moe) |*am| try am.optimizerStep(&model.k, hp);
                                    if (chunk_utf8) |*ca| try ca.optimizerStep();
                                }
                            } else {
                                const fused_moe_clip = (comptime M == bdet.Model) and o.consolidate_scope == .main_moe and params_0 != null and o.anchor_wd == 0.0;
                                const rc_eff_opt: f32 = if (o.router_adapt) (if (o.router_clip > 0) o.router_clip else o.anchor_clip) else 0.0;
                                last_gn = if (comptime M == bdet.Model)
                                    (if (o.consolidate_scope == .main_moe)
                                        try model.optimizerStepMoeStiffClipEx(
                                            hp,
                                            moe_stiff_d,
                                            o.router_adapt,
                                            o.router_lr_scale,
                                            if (fused_moe_clip) params_0 else null,
                                            if (fused_moe_clip) o.anchor_clip else 0.0,
                                            if (fused_moe_clip) rc_eff_opt else 0.0,
                                        )
                                    else
                                        try model.optimizerStep(hp))
                                else
                                    try model.optimizerStep(hp);
                                if (comptime M == bdet.Model) {
                                    if (addon_moe) |*am| try am.optimizerStep(&model.k, hp);
                                    if (chunk_utf8) |*ca| try ca.optimizerStep();
                                }
                                // N13 decoupled post-AdamW anchor decay toward θ_0 (preserves idle SlowMoE experts).
                                if (params_0) |p0| {
                                    if (o.anchor_wd > 0) {
                                        const n_tot = model.paramTotal();
                                        try dev.launch(model.k.anchor_decay, ops.grid1(n_tot, 256), .{ 256, 1, 1 }, 0, .{
                                            model.params.ptr, model.opt.params_f16.ptr, p0.ptr, @as(i64, @intCast(n_tot)), hp.lr * o.anchor_wd,
                                        });
                                    }
                                    if (o.lower_anchor_wd > 0 and o.consolidate_scope == .all) {
                                        const lower_end = model.lowerParamEnd();
                                        if (lower_end > 0) {
                                            try dev.launch(model.k.anchor_decay, ops.grid1(lower_end, 256), .{ 256, 1, 1 }, 0, .{
                                                model.params.ptr, model.opt.params_f16.ptr, p0.ptr, @as(i64, @intCast(lower_end)), hp.lr * o.lower_anchor_wd,
                                            });
                                        }
                                    }
                                    // N14/N21/N25/N46d hard L_inf trust-region projection around θ_0 (fused into active-expert AdamW for main_moe when anchor_wd == 0).
                                    if (!fused_moe_clip) {
                                        if (comptime M == bdet.Model) {
                                            if (o.consolidate_scope == .main_moe and (o.anchor_clip > 0 or (o.router_adapt and o.router_clip > 0))) {
                                                try model.clipMoeParams(p0, o.anchor_clip, rc_eff_opt);
                                            } else if (o.anchor_clip > 0) {
                                                const n_tot = model.paramTotal();
                                                try dev.launch(model.k.anchor_clip, ops.grid1(n_tot, 256), .{ 256, 1, 1 }, 0, .{
                                                    model.params.ptr, model.opt.params_f16.ptr, p0.ptr, @as(i64, @intCast(n_tot)), o.anchor_clip,
                                                });
                                            }
                                        } else if (o.anchor_clip > 0) {
                                            const n_tot = model.paramTotal();
                                            try dev.launch(model.k.anchor_clip, ops.grid1(n_tot, 256), .{ 256, 1, 1 }, 0, .{
                                                model.params.ptr, model.opt.params_f16.ptr, p0.ptr, @as(i64, @intCast(n_tot)), o.anchor_clip,
                                            });
                                        }
                                    }
                                }
                            }
                            hp.async_norm = false;
                            drv.version += 1;
                            drv.theta_version += 1;
                            drv.bytes_trained += n_act;
                        }

                        // Post-consolidation KL diagnostic (M = 0) — skipped on non-logged cycles when !need_kl_diag
                        if (need_kl_diag) {
                            try model.resetMem();
                            for (0..n_mbs) |mb| {
                                const s0 = mb * b_step_max;
                                const bn = @min(b_step_max, n_sel - s0);
                                const n_tok = bn * L_rep;
                                model.setShape(bn, L_rep);
                                model.setMemMode(bn, L_rep, false);
                                for (0..bn) |b| {
                                    const seq_b = rep_bytes[(s0 + b) * L_rep ..][0..L_rep];
                                    const p_len = rep_prompt_lens[s0 + b];
                                    const t_end = rep_target_ends[s0 + b];
                                    const in_b = inputs[b * L_rep ..][0..L_rep];
                                    const tg_b = targets[b * L_rep ..][0..L_rep];
                                    in_b[0] = @intCast(cfgmod.bos);
                                    for (0..L_rep) |t| {
                                        tg_b[t] = if (t < p_len or t >= t_end) -1 else seq_b[t];
                                        if (t + 1 < L_rep) in_b[t + 1] = seq_b[t];
                                    }
                                }
                                try model.setBatch(inputs[0..n_tok], targets[0..n_tok]);
                                try model.forward(false);
                                if (sel_use_ce) try model.getLosses(ce_after_h[s0 * L_rep ..][0..n_tok]);
                                try dev.launch(model.k.kl_distill, ops.grid1(n_tok * 32, 256), .{ 256, 1, 1 }, 0, .{
                                    model.logits.ptr, tl_all.slice(s0 * L_rep * 256, n_tok * 256).ptr, model.targets.ptr, model.loss_tok.ptr,
                                    ops.ci(n_tok),    ops.ci(256),                                     @as(f32, 0.0),     @as(f32, 1.0),
                                    @as(f32, 0.0),    @as(f32, 0.0),                                   @as(f32, 0.0),
                                });
                                try model.getLosses(kl_after_h[s0 * L_rep ..][0..n_tok]);
                            }
                            var cyc_kb: f64 = 0;
                            var cyc_ka: f64 = 0;
                            var cyc_sep: usize = 0;
                            var cyc_ntok: usize = 0;
                            for (0..n_sel) |r| for (rep_prompt_lens[r]..rep_target_ends[r]) |t| {
                                cyc_kb += kl_before_h[r * L_rep + t];
                                cyc_ka += kl_after_h[r * L_rep + t];
                                con_kl_after_sum += kl_after_h[r * L_rep + t];
                                if (isHeaderSep(rep_bytes[r * L_rep + t])) cyc_sep += 1;
                                cyc_ntok += 1;
                            };
                            if (want_con_log) {
                                const prev_slot: usize = if (gen_start < n_sel) gen_start else 0;
                                var prev_txt: [56]u8 = undefined;
                                const plen = @min(prev_txt.len, L_rep);
                                for (0..plen) |pi| {
                                    const ch = rep_bytes[prev_slot * L_rep + pi];
                                    prev_txt[pi] = if (ch >= 32 and ch < 127) ch else if (ch == '\n') '|' else '?';
                                }
                                try log.print("  consolidate #{d} (doc {d}): kl {d:.4} -> {d:.4}, |g| {d:.3}, sep {d:.3}, {s}=\"{s}\"\n", .{
                                    con_cycles, i + 1, cyc_kb / @as(f64, @floatFromInt(cyc_ntok)), cyc_ka / @as(f64, @floatFromInt(cyc_ntok)), last_gn, @as(f64, @floatFromInt(cyc_sep)) / @as(f64, @floatFromInt(cyc_ntok)), if (is_dream) "dream" else "sample", prev_txt[0..plen],
                                });
                                try log.flush();
                            }
                        }

                        // N43 measure real post-flush parametric consolidation yield for `--ctrl-dump` Head 4 training
                        if (is_evict_pass and online_trace_writer != null and n_ev_popped > 0) {
                            for (0..@min(n_ev_popped, ev_popped_items.len)) |ei| {
                                const it_e = &ev_popped_items[ei];
                                const L_ev2: usize = @min(@as(usize, it_e.len), L_rep);
                                if (L_ev2 <= ws.tag_len + 4) continue;
                                try model.resetMem();
                                model.setShape(1, L_ev2);
                                model.setMemMode(1, L_ev2, false);
                                inputs[0] = @intCast(cfgmod.bos);
                                for (0..L_ev2) |t_ev| {
                                    targets[t_ev] = if (t_ev < ws.tag_len) -1 else it_e.data[t_ev];
                                    if (t_ev + 1 < L_ev2) inputs[t_ev + 1] = it_e.data[t_ev];
                                }
                                try model.setBatch(inputs[0..L_ev2], targets[0..L_ev2]);
                                try model.forward(false);
                                try model.getLosses(losses[0..L_ev2]);
                                const surp_after = computeTopQuartileBpb(losses[ws.tag_len..L_ev2]);
                                const yield_bpb = it_e.surp_bpb - surp_after;
                                const y_con: u8 = if (yield_bpb >= 0.15 and (it_e.surp_bpb >= 1.50 or it_e.bridge_len > ws.tag_len)) 1 else 0;
                                const y_rel: f32 = std.math.clamp(0.98 - 0.10 * @min(@max(yield_bpb / 1.5, 0.0), 1.0), 0.86, 0.98);
                                var erec: ctrlmod.EvictRec = .{
                                    .feat = it_e.ctrl_feat,
                                    .surp_before = it_e.surp_bpb,
                                    .surp_after = surp_after,
                                    .target_consolidate = y_con,
                                    .target_release = y_rel,
                                };
                                try online_trace_writer.?.writeEvict(&erec);
                            }
                        }

                        // 4. Release FastMem state M (regular consolidation cycles only; eviction flushes consolidate old store slots)
                        if (!is_evict_pass) {
                            const eff_rel_decay: f32 = blk_rel: {
                                if (mem_ctrl_opt) |*mc| {
                                    if ((mc.trained_mask & 8) != 0 and ctrl_evict_n > 0) {
                                        ctrl_release_sum += ctrl_last_release_decay;
                                        ctrl_release_n += 1;
                                        break :blk_rel ctrl_last_release_decay;
                                    }
                                }
                                break :blk_rel o.release_decay;
                            };
                            switch (o.release_mode) {
                            .none => {
                                con_bank_keep_sum += 1.0;
                                con_bank_keep_n += 1;
                            },
                            .uniform => {
                                if (eff_rel_decay == 0.0) {
                                    try dev.zero(f32, ms);
                                } else if (eff_rel_decay < 1.0) {
                                    try dev.launch(model.k.scale_buf, ops.grid1(ms.len, 256), .{ 256, 1, 1 }, 0, .{
                                        ms.ptr, @as(i64, @intCast(ms.len)), eff_rel_decay,
                                    });
                                    switch (c.mem.effectiveStateBits()) {
                                        8 => try dev.launch(model.k.fm_quant_i8, ops.grid1(@as(usize, c.mem.heads) * 32, 256), .{ 256, 1, 1 }, 0, .{
                                            ms.ptr, ops.ci(c.mem.heads), ops.ci(@as(usize, c.mem.d_k) * c.mem.d_v),
                                        }),
                                        16 => try dev.launch(model.k.fm_quant_f16, ops.grid1(ms.len, 256), .{ 256, 1, 1 }, 0, .{ ms.ptr, ops.ci(ms.len) }),
                                        else => {},
                                    }
                                }
                                drv.version += 1;
                                con_bank_keep_sum += eff_rel_decay;
                                con_bank_keep_n += 1;
                            },
                            .selective, .selective_cur => {
                                if (sel_active) {
                                    const G_b: usize = c.mem.heads;
                                    const n_rel_slots: usize = if (o.release_mode == .selective_cur and has_cur) gen_start else n_sel;
                                    const bef_arr = if (sel_use_ce) ce_before_h else kl_before_h;
                                    const aft_arr = if (sel_use_ce) ce_after_h else kl_after_h;
                                    var scales_h: [256]f32 = @splat(1.0);
                                    const mean_keep = computeSelectiveBankScales(
                                        G_b,
                                        topk_u,
                                        n_rel_slots,
                                        L_rep,
                                        rep_prompt_lens,
                                        tok_banks_h,
                                        tok_weights_h,
                                        bef_arr,
                                        aft_arr,
                                        o.release_decay,
                                        scales_h[0..G_b],
                                    );
                                    try dev.upload(f32, bank_scales_d.?, scales_h[0..G_b]);
                                    const bank_elems: usize = @as(usize, c.mem.d_k) * c.mem.d_v;
                                    try dev.launch(model.k.fm_scale_banks, ops.grid1(ms.len, 256), .{ 256, 1, 1 }, 0, .{
                                        ms.ptr, bank_scales_d.?.ptr, ops.ci(G_b), ops.ci(bank_elems),
                                    });
                                    switch (c.mem.effectiveStateBits()) {
                                        8 => try dev.launch(model.k.fm_quant_i8, ops.grid1(G_b * 32, 256), .{ 256, 1, 1 }, 0, .{ ms.ptr, ops.ci(G_b), ops.ci(bank_elems) }),
                                        16 => try dev.launch(model.k.fm_quant_f16, ops.grid1(ms.len, 256), .{ 256, 1, 1 }, 0, .{ ms.ptr, ops.ci(ms.len) }),
                                        else => {},
                                    }
                                    drv.version += 1;
                                    con_bank_keep_sum += mean_keep;
                                    con_bank_keep_n += 1;
                                } else {
                                    if (o.release_decay == 0.0) {
                                        try dev.zero(f32, ms);
                                    } else {
                                        try dev.launch(model.k.scale_buf, ops.grid1(ms.len, 256), .{ 256, 1, 1 }, 0, .{
                                            ms.ptr, @as(i64, @intCast(ms.len)), o.release_decay,
                                        });
                                    }
                                    drv.version += 1;
                                    con_bank_keep_sum += o.release_decay;
                                    con_bank_keep_n += 1;
                                }
                            },
                        }
                        }
                        t_train_s += secondsSince(io, t_tr0);
                    }
                }
            }
        } else {
            // prequential window [i-1, i] (document 0: [0, 1], first half)
            const retrieved: ?usize = if (o.method == .retrieve) fifo.oldest(try ws.parseTag(drv.streamDoc(i))) else null;
            const first = if (i == 0) drv.streamDoc(0) else if (retrieved) |r| drv.streamDoc(r) else drv.streamDoc(i - 1);
            const second = if (i == 0) drv.streamDoc(@min(1, S - 1)) else drv.streamDoc(i);
            const half: usize = if (i == 0) 0 else 1;
            if (own_preq) {
                drv.setSlot(0, first, second, half == 0, half == 1);
                for (1..B) |b| drv.maskSlot(b);
                try model.setBatch(inputs, targets);
                try model.forward(false);
                try model.getLosses(losses);
                preq[i] = drv.tally(0, half, stream_nll[i * N ..], stream_cls[i * N ..]);
            }
            // training window: [i-1, i], or [the world's previous document, i] / [i alone]
            var t_first = first;
            var t_second = second;
            var t_half = half;
            const same = switch (o.train_context) {
                .previous => false,
                .same_world => true,
                .mixed => ctx_rng.bernoulli(o.ctx_prob),
            };
            if (learn and same) same_world_windows += 1;
            if (same) {
                if (last_of.get(docs[i].world)) |prev| {
                    t_first = drv.streamDoc(prev);
                    t_second = drv.streamDoc(i);
                    t_half = 1;
                } else {
                    t_first = drv.streamDoc(i);
                    t_second = drv.streamDoc(i);
                    t_half = 0;
                }
            }
            try last_of.put(docs[i].world, i);
            const steps: u32 = if (learn) o.steps_per_doc else 1;
            for (0..steps) |s| {
                drv.setSlot(0, t_first, t_second, t_half == 0, t_half == 1);
                for (1..B) |b| {
                    if (reservoir.items.len >= 2) {
                        const a = reservoir.items[rng.below(reservoir.items.len)];
                        const bb = reservoir.items[rng.below(reservoir.items.len)];
                        drv.setSlot(b, drv.streamDoc(a), drv.streamDoc(bb), false, true);
                    } else drv.maskSlot(b);
                }
                try model.setBatch(inputs, targets);
                try model.forward(learn);
                if (s == 0 and !own_preq) {
                    try model.getLosses(losses);
                    preq[i] = drv.tally(0, half, stream_nll[i * N ..], stream_cls[i * N ..]);
                }
                if (learn) {
                    try model.backward();
                    updates += 1;
                    hp.lr = if (updates < o.warmup_docs) o.lr * @as(f32, @floatFromInt(updates)) / @as(f32, @floatFromInt(o.warmup_docs)) else o.lr;
                    _ = try model.optimizerStep(hp);
                    drv.version += 1;
                    for (0..B) |b| {
                        for (targets[b * T ..][0..T]) |x| drv.bytes_trained += @intFromBool(x >= 0);
                    }
                }
            }
            if (o.method == .retrieve) {
                const is_intro = hasHeader(stream_cls[i * N ..][0..N]);
                if (is_intro != (docs[i].k == 0)) return error.BadDataFile;
                fifo.add(i, try ws.parseTag(drv.streamDoc(i)), is_intro);
            }
            // reservoir sampling over the stream documents (replay)
            if (o.method == .replay and o.replay_docs > 0) {
                seen += 1;
                if (reservoir.items.len < o.replay_docs) {
                    try reservoir.append(arena, i);
                } else {
                    const j = rng.below(seen);
                    if (j < o.replay_docs) reservoir.items[j] = i;
                }
            }
        }

        // events after document i
        const t_pr0 = Io.Clock.awake.now(io);
        while (ev_i < events.len and events[ev_i].after_doc == i) : (ev_i += 1) {
            const e = events[ev_i];
            ids.clearRetainingCapacity();
            for (probes, 0..) |p, j| {
                // delay and pre events need only Δnever from the controls (η(d)); checkpoints
                // also score the controls' paired ctx probes
                const take = switch (p.kind) {
                    .control => e.kind == .checkpoint or p.variant == .never,
                    else => if (e.kind == .checkpoint) p.intro_doc.? <= i else p.world == e.world.?,
                };
                if (take) try ids.append(arena, j);
            }
            pending.clearRetainingCapacity();
            pre_ids.clearRetainingCapacity();
            for (ids.items) |j| {
                // retrieve: an `after` probe reads the oldest stored document of its world
                const pre: ?usize = if (o.method == .retrieve and probes[j].variant == .after)
                    fifo.oldest(try ws.parseTag(probe[j * T + N ..][0..N]))
                else
                    null;
                // fastmem / consolidate: ctx / ctx_control probes use M=0, so they only invalidate when θ changes
                const is_ctx_probe = uses_mem and (probes[j].variant == .ctx or probes[j].variant == .ctx_control);
                const epi_gen: u64 = if (!is_ctx_probe and epi_store != null) blk: {
                    const tg = ws.parseTag(probe[j * T + N ..][0..N]) catch null;
                    const hm = if (tg) |t_id| epi_store.?.queryTag(t_id) else null;
                    if (probes[j].variant == .after) {
                        epi_probe_queries += 1;
                        if (hm != null) epi_probe_hits += 1;
                    }
                    break :blk if (hm) |m_hit| m_hit.gen else 0;
                } else 0;
                const stale = if (is_ctx_probe)
                    cache_theta_version[j] != drv.theta_version
                else
                    (cache_version[j] != drv.version or !std.meta.eql(cache_pre[j], pre) or cache_epi_gen[j] != epi_gen);
                if (stale) {
                    try pending.append(arena, j);
                    try pre_ids.append(arena, pre);
                    cache_pre[j] = pre;
                    cache_epi_gen[j] = epi_gen;
                }
            }
            const epi_ptr: ?*const episodic.Store = if (epi_store) |*es| es else null;
            try drv.scoreProbes(pending.items, tmp[0..pending.items.len], if (o.method == .retrieve) pre_ids.items else null, m_stream, probes, epi_ptr, o.epi_gate_fm, o.epi_moe_scale);
            eval_flops_bytes += pending.items.len * T;
            for (pending.items, 0..) |j, x| {
                cache[j] = tmp[x];
                cache_version[j] = drv.version;
                cache_theta_version[j] = drv.theta_version;
            }
            ev_range[ev_i].a = recs.items.len;
            for (ids.items) |j| try recs.append(arena, .{ .event = ev_i, .probe = j, .t = cache[j] });
            ev_range[ev_i].b = recs.items.len;
            if (e.kind == .checkpoint) {
                var agg: [4]Tally = @splat(.{});
                for (ids.items) |j| agg[@intFromEnum(probes[j].variant)].add(cache[j]);
                try log.print("doc {d:>5}/{d}  checkpoint  Δctx {d:.4}  Δafter {d:.4}  Δnever {d:.4}  Δctx_control {d:.4}  ({d:.0} s)\n", .{
                    i + 1, S, agg[0].delta(), agg[1].delta(), agg[2].delta(), agg[3].delta(), secondsSince(io, t_start),
                });
                try log.flush();
            }
        }
        t_probe_s += secondsSince(io, t_pr0);
    }
    const secs = secondsSince(io, t_start);

    // ---- outputs ----
    var fbuf: [1 << 16]u8 = undefined;
    {
        var f = try dir.createFile(io, "stream.csv", .{});
        defer f.close(io);
        var fw = f.writer(io, &fbuf);
        const w = &fw.interface;
        try w.writeAll("doc,world,world_kind,k,gap");
        for (body_classes) |bc| try w.print(",{s}_bytes,{s}_model,{s}_exact", .{ @tagName(bc), @tagName(bc), @tagName(bc) });
        try w.writeAll("\n");
        for (docs, preq, 0..) |d, t, i| {
            try w.print("{d},{d},{s},{d},{d}", .{ i, d.world, @tagName(d.kind), d.k, d.gap });
            for (0..nb) |x| try w.print(",{d},{d:.4},{d:.4}", .{ t.count[x], t.model[x], t.exact[x] });
            try w.writeAll("\n");
        }
        try w.flush();
    }
    {
        var f = try dir.createFile(io, "probes.csv", .{});
        defer f.close(io);
        var fw = f.writer(io, &fbuf);
        const w = &fw.interface;
        try w.writeAll("event,after_doc,event_kind,delay,probe,world,world_kind,variant");
        for (body_classes) |bc| try w.print(",{s}_bytes,{s}_model,{s}_exact", .{ @tagName(bc), @tagName(bc), @tagName(bc) });
        try w.writeAll("\n");
        // start scores (meta-trained weights): event -1
        for (probes, base, 0..) |p, t, j| {
            try w.print("-1,-1,start,0,{d},{d},{s},{s}", .{ j, p.world, @tagName(p.kind), @tagName(p.variant) });
            for (0..nb) |x| try w.print(",{d},{d:.4},{d:.4}", .{ t.count[x], t.model[x], t.exact[x] });
            try w.writeAll("\n");
        }
        for (recs.items) |r| {
            const e = events[r.event];
            const p = probes[r.probe];
            try w.print("{d},{d},{s},{d},{d},{d},{s},{s}", .{ r.event, e.after_doc, @tagName(e.kind), e.delay, r.probe, p.world, @tagName(p.kind), @tagName(p.variant) });
            for (0..nb) |x| try w.print(",{d},{d:.4},{d:.4}", .{ r.t.count[x], r.t.model[x], r.t.exact[x] });
            try w.writeAll("\n");
        }
        try w.flush();
    }

    // η(d) from delay events. Unpaired (v0.1): the episodic world's after and ctx probes against
    // the controls' never probes at the same event. Paired: see etaPaired, with the world's pre
    // event (right before its introduction) as the earlier time.
    var delays: std.ArrayList(u32) = .empty;
    for (events) |e| if (e.kind == .delay and std.mem.indexOfScalar(u32, delays.items, e.delay) == null) try delays.append(arena, e.delay);
    std.sort.pdq(u32, delays.items, {}, std.sort.asc(u32));
    var pre_of = std.AutoHashMap(u64, usize).init(arena);
    for (events, 0..) |e, x| if (e.kind == .pre) try pre_of.put(e.world.?, x);
    const EtaRow = struct {
        delay: u32,
        events: u32 = 0,
        paired: u32 = 0,
        // unpaired, all delay events
        after: Tally = .{},
        ctx: Tally = .{},
        never: Tally = .{},
        // paired (worlds with a pre event)
        p_after: Tally = .{},
        p_ctx: Tally = .{},
        p_never: Tally = .{},
        p_after_pre: Tally = .{},
        p_never_pre: Tally = .{},
        p_after0: Tally = .{},
        p_ctx0: Tally = .{},

        fn etaUnpaired(r: @This()) f64 {
            const dn = r.never.delta();
            return (dn - r.after.delta()) / (dn - r.ctx.delta());
        }
        fn eta(r: @This()) f64 {
            return etaPaired(r.p_after_pre, r.p_after, r.p_never_pre, r.p_never, r.p_after0, r.p_ctx0);
        }
    };
    const eta = try arena.alloc(EtaRow, delays.items.len);
    for (eta, delays.items) |*row, d| row.* = .{ .delay = d };
    for (events, ev_range) |e, rg| {
        if (e.kind != .delay) continue;
        const row = &eta[std.mem.indexOfScalar(u32, delays.items, e.delay).?];
        const w = e.world.?;
        const rs = recs.items[rg.a..rg.b];
        row.events += 1;
        row.after.add(sumOf(rs, probes, w, .after));
        row.ctx.add(sumOf(rs, probes, w, .ctx));
        row.never.add(sumOf(rs, probes, null, .never));
        const px = pre_of.get(w) orelse continue;
        const rp = recs.items[ev_range[px].a..ev_range[px].b];
        row.paired += 1;
        row.p_after.add(sumOf(rs, probes, w, .after));
        row.p_ctx.add(sumOf(rs, probes, w, .ctx));
        row.p_never.add(sumOf(rs, probes, null, .never));
        row.p_after_pre.add(sumOf(rp, probes, w, .after));
        row.p_never_pre.add(sumOf(rp, probes, null, .never));
        row.p_after0.add(baseOf(base, probes, w, .after));
        row.p_ctx0.add(baseOf(base, probes, w, .ctx));
    }

    // forgetting and retention of the recurring worlds: Δafter at the first checkpoint after the
    // world's last document (τ_j) and at the final checkpoint. F_j raw = A(end) − A(τ); F_j =
    // raw − the controls' Δnever change over the same span. Retention η at τ and at the end:
    // etaPaired with the meta-trained weights as the earlier time.
    var last_doc = std.AutoHashMap(u64, usize).init(arena);
    for (docs, 0..) |d, i| if (d.kind == .recurring) try last_doc.put(d.world, i);
    var final_ev: usize = 0;
    for (events, 0..) |e, x| if (e.kind == .checkpoint) {
        final_ev = x;
    };
    const fin_rs = recs.items[ev_range[final_ev].a..ev_range[final_ev].b];
    const n_end = sumOf(fin_rs, probes, null, .never);
    const n_0 = baseOf(base, probes, null, .never);
    var f_raw_sum: f64 = 0;
    var f_sum: f64 = 0;
    var f_n: usize = 0;
    // per world: after at τ / end / start, ctx at start, controls' never at τ / end / start
    // all_* covers every recurring world at the final checkpoint (for Gate G6 capacity η̄,
    // without dropping worlds whose last document falls in the final checkpoint interval).
    var r_tau: Tally = .{};
    var r_end: Tally = .{};
    var r_a0: Tally = .{};
    var r_c0: Tally = .{};
    var r_ntau: Tally = .{};
    var r_nend: Tally = .{};
    var r_n0: Tally = .{};
    var all_r_end: Tally = .{};
    var all_r_a0: Tally = .{};
    var all_r_c0: Tally = .{};
    var all_r_n: usize = 0;
    {
        var it = last_doc.iterator();
        while (it.next()) |kv| {
            const w = kv.key_ptr.*;
            const z = sumOf(fin_rs, probes, w, .after);
            const a0_w = baseOf(base, probes, w, .after);
            const c0_w = baseOf(base, probes, w, .ctx);
            all_r_end.add(z);
            all_r_a0.add(a0_w);
            all_r_c0.add(c0_w);
            all_r_n += 1;

            var tau_ev: ?usize = null;
            for (events, 0..) |e, x| if (e.kind == .checkpoint and e.after_doc >= kv.value_ptr.*) {
                tau_ev = x;
                break;
            };
            const te = tau_ev orelse continue;
            if (te == final_ev) continue;
            const tau_rs = recs.items[ev_range[te].a..ev_range[te].b];
            const a = sumOf(tau_rs, probes, w, .after);
            const n_tau = sumOf(tau_rs, probes, null, .never);
            f_raw_sum += z.delta() - a.delta();
            f_sum += (z.delta() - a.delta()) - (n_end.delta() - n_tau.delta());
            f_n += 1;
            r_tau.add(a);
            r_end.add(z);
            r_a0.add(a0_w);
            r_c0.add(c0_w);
            r_ntau.add(n_tau);
            r_nend.add(n_end);
            r_n0.add(n_0);
        }
    }
    const fn_ = @as(f64, @floatFromInt(@max(1, f_n)));
    const nan = std.math.nan(f64);
    const mean_f = if (f_n > 0) f_sum / fn_ else nan;
    const mean_f_raw = if (f_n > 0) f_raw_sum / fn_ else nan;
    const eta_rec_tau = etaPaired(r_a0, r_tau, r_n0, r_ntau, r_a0, r_c0);
    const eta_rec_end = etaPaired(r_a0, r_end, r_n0, r_nend, r_a0, r_c0);
    const eta_rec_all_end = etaPaired(all_r_a0, all_r_end, n_0, n_end, all_r_a0, all_r_c0);
    var eta_bar: f64 = nan;
    for (eta) |row| if (row.delay == 64) {
        eta_bar = 0.5 * (row.eta() + eta_rec_all_end);
        break;
    };
    // share of the retention at τ lost by the end (G5 forgetting, restated 2026-12-04)
    const forget_share = 1 - eta_rec_end / eta_rec_tau;
    // damage to the use of the context: Δctx of all stream worlds at the end minus at the start
    const ctx_end = sumOf(fin_rs, probes, null, .ctx);
    var ctx_0: Tally = .{};
    for (fin_rs) |r| if (probes[r.probe].variant == .ctx) ctx_0.add(base[r.probe]);
    const ctx_damage_end = ctx_end.delta() - ctx_0.delta();
    const drift_end = n_end.delta() - n_0.delta();

    // final checkpoint by variant and world kind
    var fin: [4][3]Tally = @splat(@splat(.{}));
    for (recs.items) |r| if (r.event == final_ev) fin[@intFromEnum(probes[r.probe].variant)][@intFromEnum(probes[r.probe].kind)].add(r.t);

    // plasticity: prequential Δ of later documents by their index k in the world, for worlds
    // introduced in the first and the last third of the stream
    const max_k = 16;
    var plast: [2][max_k]Tally = @splat(@splat(.{}));
    {
        var intro_at = std.AutoHashMap(u64, usize).init(arena);
        for (docs, 0..) |d, i| if (d.k == 0) try intro_at.put(d.world, i);
        for (docs, preq) |d, t| {
            if (d.k == 0 or d.k >= max_k or d.kind != .recurring) continue;
            const at = intro_at.get(d.world).?;
            if (at < S / 3) plast[0][d.k].add(t) else if (at >= 2 * S / 3) plast[1][d.k].add(t);
        }
    }
    var preq_all: [2]Tally = @splat(.{});
    for (docs, preq) |d, t| preq_all[@intFromBool(d.k > 0)].add(t);
    var plast_early_all: Tally = .{};
    var plast_late_all: Tally = .{};
    for (1..max_k) |k| {
        plast_early_all.add(plast[0][k]);
        plast_late_all.add(plast[1][k]);
    }
    const plasticity_pi = plast_late_all.delta() - plast_early_all.delta();

    // N5 slow-only end-of-stream diagnostic: re-score final-checkpoint non-ctx probes with M = 0
    // to directly measure how much world knowledge transferred from FastMem M into slow weights θ.
    var slow_eta_end: f64 = nan;
    var slow_eta_all_end: f64 = nan;
    var slow_eta_early: f64 = nan;
    var slow_eta_late: f64 = nan;
    var slow_mean_f: f64 = nan;
    var slow_drift_end: f64 = nan;
    if (o.method == .consolidate) {
        const m_zero = try dev.allocZero(f32, c.mem.stateElems());
        defer dev.free(m_zero);
        var slow_ids: std.ArrayList(usize) = .empty;
        for (fin_rs) |r| {
            const pv = probes[r.probe].variant;
            if (pv == .after or pv == .never) try slow_ids.append(arena, r.probe);
        }
        const slow_res = try arena.alloc(Tally, slow_ids.items.len);
        try drv.scoreProbes(slow_ids.items, slow_res, null, m_zero, probes, null, false, 1.0);
        var slow_recs: std.ArrayList(Rec) = .empty;
        for (slow_ids.items, slow_res) |pid, t| try slow_recs.append(arena, .{ .event = final_ev, .probe = pid, .t = t });
        const sn_end = sumOf(slow_recs.items, probes, null, .never);
        slow_drift_end = sn_end.delta() - n_0.delta();
        var sr_end: Tally = .{};
        var sr_all_end: Tally = .{};
        var sr_nend: Tally = .{};
        var sr_early_a0: Tally = .{};
        var sr_early_c0: Tally = .{};
        var sr_early_end: Tally = .{};
        var sr_early_n0: Tally = .{};
        var sr_early_nend: Tally = .{};
        var sr_late_a0: Tally = .{};
        var sr_late_c0: Tally = .{};
        var sr_late_end: Tally = .{};
        var sr_late_n0: Tally = .{};
        var sr_late_nend: Tally = .{};
        var sf_sum: f64 = 0;
        var sf_n: usize = 0;
        var it = last_doc.iterator();
        while (it.next()) |kv| {
            const w = kv.key_ptr.*;
            const ld = kv.value_ptr.*;
            const z = sumOf(slow_recs.items, probes, w, .after);
            sr_all_end.add(z);
            var tau_ev: ?usize = null;
            for (events, 0..) |e, x| if (e.kind == .checkpoint and e.after_doc >= ld) {
                tau_ev = x;
                break;
            };
            const te = tau_ev orelse continue;
            if (te == final_ev) continue;
            const tau_rs = recs.items[ev_range[te].a..ev_range[te].b];
            const a = sumOf(tau_rs, probes, w, .after);
            const n_tau = sumOf(tau_rs, probes, null, .never);
            sf_sum += (z.delta() - a.delta()) - (sn_end.delta() - n_tau.delta());
            sf_n += 1;
            sr_end.add(z);
            sr_nend.add(sn_end);
            const wa0 = baseOf(base, probes, w, .after);
            const wc0 = baseOf(base, probes, w, .ctx);
            if (ld < S / 2) {
                sr_early_a0.add(wa0);
                sr_early_c0.add(wc0);
                sr_early_end.add(z);
                sr_early_n0.add(n_0);
                sr_early_nend.add(sn_end);
            } else {
                sr_late_a0.add(wa0);
                sr_late_c0.add(wc0);
                sr_late_end.add(z);
                sr_late_n0.add(n_0);
                sr_late_nend.add(sn_end);
            }
        }
        slow_eta_end = etaPaired(r_a0, sr_end, r_n0, sr_nend, r_a0, r_c0);
        slow_eta_all_end = etaPaired(all_r_a0, sr_all_end, n_0, sn_end, all_r_a0, all_r_c0);
        slow_eta_early = etaPaired(sr_early_a0, sr_early_end, sr_early_n0, sr_early_nend, sr_early_a0, sr_early_c0);
        slow_eta_late = etaPaired(sr_late_a0, sr_late_end, sr_late_n0, sr_late_nend, sr_late_a0, sr_late_c0);
        if (sf_n > 0) slow_mean_f = sf_sum / @as(f64, @floatFromInt(sf_n));
    }

    const gen_sep_frac: f64 = if (con_body_bytes > 0) @as(f64, @floatFromInt(con_sep_bytes)) / @as(f64, @floatFromInt(con_body_bytes)) else 0;
    const kl_before_mean: f64 = if (con_kl_tokens > 0) con_kl_before_sum / @as(f64, @floatFromInt(con_kl_tokens)) else nan;
    const kl_after_mean: f64 = if (con_kl_tokens > 0) con_kl_after_sum / @as(f64, @floatFromInt(con_kl_tokens)) else nan;
    const kl_active_frac: f64 = if (con_kl_tokens > 0) @as(f64, @floatFromInt(con_kl_active_tokens)) / @as(f64, @floatFromInt(con_kl_tokens)) else 1.0;
    const mean_bank_keep: f64 = if (con_bank_keep_n > 0) con_bank_keep_sum / @as(f64, @floatFromInt(con_bank_keep_n)) else 1.0;
    const dream_tag_valid_frac: f64 = if (con_dream_seqs > 0) @as(f64, @floatFromInt(con_dream_tag_valid)) / @as(f64, @floatFromInt(con_dream_seqs)) else 0.0;
    const dream_tag_hit_frac: f64 = if (con_dream_seqs > 0) @as(f64, @floatFromInt(con_dream_tag_hits)) / @as(f64, @floatFromInt(con_dream_seqs)) else 0.0;

    {
        var f = try dir.createFile(io, "summary.json", .{});
        defer f.close(io);
        var fw = f.writer(io, &fbuf);
        var j: Json = .{ .w = &fw.interface };
        try j.beginObject();
        try j.fieldStr("run", o.out_run);
        try j.fieldStr("kind", "online");
        try j.fieldStr("meta_run", o.meta_run);
        try j.fieldStr("data_dir", data);
        try j.fieldStr("schedule", sch);
        try j.fieldStr("method", @tagName(o.method));
        try j.fieldFloat("lr", o.lr);
        try j.fieldFloat("weight_decay", o.weight_decay);
        try j.fieldFloat("clip", o.clip);
        try j.fieldInt("steps_per_doc", o.steps_per_doc);
        try j.fieldInt("warmup_docs", o.warmup_docs);
        try j.fieldStr("train_context", @tagName(o.train_context));
        try j.fieldFloat("ctx_prob", if (o.train_context == .mixed) o.ctx_prob else @as(f64, if (o.train_context == .same_world) 1 else 0));
        try j.fieldInt("same_world_windows", same_world_windows);
        try j.fieldInt("replay_docs", if (o.method == .replay or o.method == .retrieve) o.replay_docs else 0);
        if (o.method == .retrieve) try j.fieldStr("retrieve_policy", @tagName(o.retrieve_policy));
        try j.fieldInt("replay_batch", if (o.method == .replay) o.replay_batch else 0);
        try j.fieldInt("seed", o.seed);
        try j.fieldInt("stream_docs", S);
        try j.fieldInt("probes", P);
        try j.fieldInt("events", events.len);
        try j.key("cost");
        try j.beginObject();
        try j.fieldFloat("forward_flops_per_byte", fwd);
        try j.fieldInt("bytes_trained", drv.bytes_trained);
        try j.fieldFloat("train_flops", 3 * fwd * @as(f64, @floatFromInt(drv.bytes_trained)));
        if (o.method == .consolidate) {
            try j.fieldInt("consolidation_gen_bytes", drv.gen_bytes);
            try j.fieldFloat("consolidation_gen_flops", fwd * @as(f64, @floatFromInt(drv.gen_bytes)));
            try j.fieldFloat("consolidation_teacher_flops", fwd * @as(f64, @floatFromInt(con_teacher_bytes)));
        }
        try j.fieldFloat("prequential_flops", fwd * @as(f64, @floatFromInt(S * T)));
        try j.fieldFloat("probe_eval_flops", fwd * @as(f64, @floatFromInt(eval_flops_bytes)));
        // replay buffer, fast memory persistent state (+ tag/cue tracker only for gen/gen_cur), episodic store, plus same-world buffer
        const world_meta_bytes: usize = if (uses_world_store) 12 + (cue_len_cfg - ws.tag_len) else 0;
        const epi_stored: usize = if (epi_store) |*es| es.storedBytes() else 0;
        const stored = (if (uses_mem) c.mem.storedBytes() else 0) +
            (if (o.method == .consolidate and uses_world_store) seen_worlds.items.len * world_meta_bytes else 0) +
            epi_stored +
            (if (o.method == .replay or o.method == .retrieve) o.replay_docs * N else 0) +
            (if (own_preq) last_of.count() * N else 0);
        try j.fieldInt("stored_bytes", stored);
        try j.fieldFloat("seconds", secs);
        try j.fieldFloat("preq_seconds", t_preq_s);
        try j.fieldFloat("probe_seconds", t_probe_s);
        try j.fieldFloat("dream_seconds", t_dream_s);
        try j.fieldFloat("anchor_seconds", t_anc_s);
        try j.fieldFloat("train_seconds", t_train_s);
        try j.endObject();

        if (o.method == .consolidate) {
            try j.key("consolidation");
            try j.beginObject();
            try j.fieldInt("every", o.consolidate_every);
            try j.fieldInt("steps", o.consolidate_steps);
            try j.fieldInt("replay_seqs", o.replay_seqs);
            try j.fieldInt("replay_len", o.replay_len);
            try j.fieldFloat("replay_temp", o.replay_temp);
            try j.fieldStr("replay_mode", @tagName(o.replay_mode));
            try j.fieldFloat("distill_alpha", o.distill_alpha);
            try j.fieldFloat("distill_temp", o.distill_temp);
            try j.fieldStr("scope", @tagName(o.consolidate_scope));
            try j.fieldStr("release_mode", @tagName(o.release_mode));
            try j.fieldFloat("release_decay", o.release_decay);
            try j.fieldInt("min_docs", o.consolidate_min_docs);
            try j.fieldFloat("anchor_wd", o.anchor_wd);
            try j.fieldFloat("lower_anchor_wd", o.lower_anchor_wd);
            try j.fieldFloat("anchor_clip", o.anchor_clip);
            try j.fieldBool("sparse_adamw", o.sparse_adamw);
            try j.fieldInt("anchor_refresh", o.anchor_refresh);
            try j.fieldInt("anchor_refreshes", con_anc_refreshes);
            try j.fieldBool("replay_no_sep", o.replay_no_sep);
            try j.fieldBool("cur_per_step", o.cur_per_step);
            try j.fieldInt("cur_slices", o.cur_slices);
            try j.fieldInt("anchor_seqs", A_anc);
            try j.fieldFloat("anchor_weight", o.anchor_weight);
            try j.fieldInt("replay_recent", o.replay_recent);
            try j.fieldFloat("kl_thresh", o.kl_thresh);
            try j.fieldFloat("surp_thresh", o.surp_thresh);
            try j.fieldBool("consolidate_on_intro", o.consolidate_on_intro);
            try j.fieldBool("cur_title_cue", o.cur_title_cue);
            try j.fieldFloat("self_anchor_frac", o.self_anchor_frac);
            try j.fieldFloat("self_anchor_cfg", o.self_anchor_cfg);
            try j.fieldFloat("expert_stiff", o.expert_stiff);
            try j.fieldFloat("expert_stiff_thresh", o.expert_stiff_thresh);
            try j.fieldFloat("expert_stiff_power", o.expert_stiff_power);
            try j.fieldFloat("expert_stiff_mean_scale", con_stiff_mean_last);
            try j.fieldFloat("expert_stiff_min_scale", con_stiff_min_last);
            try j.fieldFloat("expert_stiff_free_frac", con_stiff_free_last);
            try j.fieldBool("router_adapt", o.router_adapt);
            try j.fieldFloat("router_free_reg", o.router_free_reg);
            try j.fieldFloat("router_lr_scale", o.router_lr_scale);
            try j.fieldFloat("router_clip", o.router_clip);
            try j.fieldFloat("revision_unstiff", o.revision_unstiff);
            try j.fieldFloat("revision_unlearn", o.revision_unlearn);
            try j.fieldInt("revision_unlearn_cycles", con_rev_unlearn_cycles);
            try j.fieldBool("auto_contradict", o.auto_contradict);
            try j.fieldBool("auto_contradict_ignore_tag", o.auto_contradict_ignore_tag);
            try j.fieldInt("auto_contradict_cands", auto_contra_cands);
            try j.fieldInt("auto_contradict_confirmed", auto_contra_confirmed);
            try j.fieldInt("auto_contradict_dups", auto_contra_dups);
            try j.fieldInt("auto_contradict_low_surp", auto_contra_low_surp);
            try j.fieldInt("auto_contradict_superseded", auto_contra_superseded);
            try j.fieldInt("auto_contradict_tp", auto_contra_tp);
            try j.fieldInt("auto_contradict_fp", auto_contra_fp);
            try j.fieldInt("auto_contradict_fn", auto_contra_fn);
            try j.fieldFloat("auto_contradict_mean_surp", if (auto_contra_confirmed > 0) auto_contra_surp_sum / @as(f64, @floatFromInt(auto_contra_confirmed)) else 0.0);
            try j.fieldBool("bridge_consolidate", o.bridge_consolidate);
            try j.fieldBool("bridge_semantic", o.bridge_semantic);
            try j.fieldInt("bridge_links_consolidated", con_bridge_links);
            try j.fieldInt("bridge_hop3_links", con_bridge_hop3);
            try j.fieldInt("bridge_rev_links", con_bridge_rev_links);
            try j.fieldInt("bridge_sem_links", con_bridge_sem_links);
            try j.fieldInt("bridge_unlearns", con_bridge_unlearns);
            try j.fieldBool("evict_consolidate", o.evict_consolidate);
            try j.fieldFloat("evict_surp_thresh", o.evict_surp_thresh);
            try j.fieldInt("evict_batch", o.evict_batch);
            try j.fieldInt("evict_min_hits", o.evict_min_hits);
            try j.fieldInt("evict_total", evict_total);
            try j.fieldInt("evict_queued", evict_queued);
            try j.fieldInt("evict_consolidated", evict_consolidated);
            try j.fieldInt("evict_bridges_consolidated", evict_bridges_consolidated);
            try j.fieldInt("evict_skipped_low_surp", evict_skipped_low_surp);
            try j.fieldInt("evict_skipped_low_hits", evict_skipped_low_hits);
            try j.fieldInt("evict_flushes", evict_flushes);
            try j.fieldFloat("evict_mean_surp_bpb", if (evict_surp_n > 0) evict_surp_sum / @as(f64, @floatFromInt(evict_surp_n)) else 0.0);
            if (o.mem_ctrl) |cp| {
                try j.fieldStr("mem_ctrl", cp);
                try j.fieldInt("ctrl_evict_n", ctrl_evict_n);
                try j.fieldInt("ctrl_evict_accept", ctrl_evict_accept);
                try j.fieldFloat("ctrl_evict_mean_p", if (ctrl_evict_n > 0) ctrl_evict_p_sum / @as(f64, @floatFromInt(ctrl_evict_n)) else 0.0);
                try j.fieldFloat("ctrl_release_mean", if (ctrl_release_n > 0) ctrl_release_sum / @as(f64, @floatFromInt(ctrl_release_n)) else @as(f64, o.release_decay));
            }
            try j.fieldBool("auto_plasticity", o.auto_plasticity);
            if (o.auto_plasticity) {
                try j.fieldFloat("auto_kl_target", o.auto_kl_target);
                try j.fieldFloat("auto_plast_kl_ema", meta_plast.kl_ema);
                try j.fieldFloat("auto_plast_lr_mult_mean", if (meta_plast.n_cycles > 0) meta_plast.lr_mult_sum / @as(f64, @floatFromInt(meta_plast.n_cycles)) else 1.0);
                try j.fieldFloat("auto_plast_lr_mult_min", meta_plast.lr_mult_min_seen);
                try j.fieldFloat("auto_plast_lr_mult_max", meta_plast.lr_mult_max_seen);
                try j.fieldFloat("auto_plast_steps_mean", if (meta_plast.n_cycles > 0) @as(f64, @floatFromInt(meta_plast.steps_sum)) / @as(f64, @floatFromInt(meta_plast.n_cycles)) else @as(f64, @floatFromInt(o.consolidate_steps)));
            }
            if (comptime M == bdet.Model) {
                try j.fieldBool("chunk_utf8_adapt", o.chunk_utf8_adapt);
                if (chunk_utf8) |*ca| {
                    try j.fieldInt("chunk_utf8_steps", ca.step);
                    try j.fieldFloat("chunk_utf8_max_abs_bias", ca.maxAbsBias());
                }
            }
            try j.fieldBool("sleep_synth", o.sleep_synth);
            try j.fieldInt("sleep_synth_seqs", o.sleep_synth_seqs);
            try j.fieldFloat("sleep_synth_weight", o.sleep_synth_weight);
            try j.fieldFloat("sleep_synth_gain", o.sleep_synth_gain);
            try j.fieldFloat("sleep_synth_alpha", o.sleep_synth_alpha);
            try j.fieldBool("sleep_pin_all", o.sleep_pin_all);
            try j.fieldBool("ctx_distill_bridge", o.ctx_distill_bridge);
            try j.fieldBool("sleep_tagfree_chain", o.sleep_tagfree_chain);
            try j.fieldBool("sleep_rationale", o.sleep_rationale);
            try j.fieldInt("bridge_ctx_distilled", con_bridge_ctx_distilled);
            try j.fieldInt("synth_tried", synth_tried);
            try j.fieldInt("synth_accepted", synth_accepted);
            try j.fieldInt("synth_rationales", synth_rationales);
            try j.fieldInt("synth_rej_fmt", synth_rej_fmt);
            try j.fieldInt("synth_rej_echo", synth_rej_echo);
            try j.fieldInt("synth_rej_ground", synth_rej_ground);
            try j.fieldInt("synth_rej_conf", synth_rej_conf);
            try j.fieldInt("synth_rej_gain", synth_rej_gain);
            try j.fieldInt("synth_bridge_grounded", synth_bridge_grounded);
            try j.fieldInt("synth_evict_accepted", synth_evict_accepted);
            try j.fieldInt("synth_rev_unlearns", synth_rev_unlearns);
            try j.fieldFloat("synth_mean_gain_bpb", if (synth_accepted > 0) synth_gain_sum / @as(f64, @floatFromInt(synth_accepted)) else 0.0);
            try j.fieldBool("epi_copy_anchor", o.epi_copy_anchor);
            try j.fieldInt("cue_bytes", cue_len_cfg);
            try j.fieldFloat("dream_cfg", o.dream_cfg);
            try j.fieldStr("dream_ref", @tagName(o.dream_ref));
            try j.fieldInt("dream_refresh", o.dream_refresh);
            try j.fieldInt("dream_refreshes", con_dream_refreshes);
            try j.fieldFloat("dream_tag_valid_frac", dream_tag_valid_frac);
            try j.fieldFloat("dream_tag_hit_frac", dream_tag_hit_frac);
            try j.fieldInt("dream_unique_tags", dream_unique_tags.count());
            try j.fieldInt("cycles", con_cycles);
            try j.fieldInt("gen_seqs", con_gen_seqs);
            try j.fieldInt("seen_worlds", seen_worlds.items.len);
            try j.fieldFloat("gen_sep_frac", gen_sep_frac);
            try j.fieldFloat("kl_before_mean", kl_before_mean);
            try j.fieldFloat("kl_after_mean", kl_after_mean);
            try j.fieldFloat("kl_active_frac", kl_active_frac);
            try j.fieldFloat("mean_bank_keep", mean_bank_keep);
            try j.fieldFloat("slow_only_eta_recurring_at_end", slow_eta_end);
            try j.fieldFloat("slow_only_eta_recurring_all_at_end", slow_eta_all_end);
            try j.fieldFloat("slow_only_eta_early_half", slow_eta_early);
            try j.fieldFloat("slow_only_eta_late_half", slow_eta_late);
            try j.fieldFloat("slow_only_mean_F", slow_mean_f);
            try j.fieldFloat("slow_only_never_drift_end", slow_drift_end);
            try j.endObject();
        }
        if (epi_store) |*es| {
            try j.key("episodic");
            try j.beginObject();
            try j.fieldInt("cap", es.cap);
            try j.fieldInt("epi_bytes", es.epi_bytes);
            try j.fieldStr("policy", @tagName(es.policy));
            try j.fieldStr("key_mode", @tagName(es.key_mode));
            try j.fieldBool("gate_fm", o.epi_gate_fm);
            try j.fieldFloat("moe_scale", o.epi_moe_scale);
            try j.fieldFloat("delta_alpha", o.epi_delta_alpha);
            try j.fieldInt("stored_slots", es.n);
            try j.fieldInt("stored_bytes", es.storedBytes());
            try j.fieldFloat("preq_hit_rate", if (epi_preq_later > 0) @as(f64, @floatFromInt(epi_preq_hits)) / @as(f64, @floatFromInt(epi_preq_later)) else 0.0);
            try j.fieldFloat("probe_hit_rate", if (epi_probe_queries > 0) @as(f64, @floatFromInt(epi_probe_hits)) / @as(f64, @floatFromInt(epi_probe_queries)) else 0.0);
            try j.endObject();
        }

        if (comptime M == bdet.Model) if (chunk_utf8) |*ca| {
            try log.print("chunk_utf8_adapt: steps={d} max_abs_bias={d:.3}\n", .{ ca.step, ca.maxAbsBias() });
        };
        if (addon_moe) |*am| {
            try am.syncSlotScalesToHost();
            try j.key("addon");
            try j.beginObject();
            try j.fieldInt("experts", o.addon.experts);
            try j.fieldInt("rank", o.addon.rank);
            try j.fieldInt("n_claimed", am.n_claimed);
            try j.fieldInt("params", am.paramCount());
            try j.fieldFloat("nov_thresh", o.addon.nov_thresh);
            try j.fieldFloat("gate_lo", o.addon.gate_lo);
            try j.fieldFloat("gate_hi", o.addon.gate_hi);
            try j.fieldFloat("clip", o.addon.clip);
            try j.fieldFloat("lr_scale", o.addon.lr_scale);
            try j.fieldBool("center", o.addon.center);
            try j.fieldBool("zscore", o.addon.zscore);
            try j.fieldFloat("id_norm", o.addon.id_norm);
            try j.fieldFloat("route_id_norm", o.addon.effectiveRouteIdNorm());
            try j.fieldFloat("sig_power", o.addon.sig_power);
            try j.fieldFloat("claim_bpb", o.addon.claim_bpb);
            try j.fieldFloat("fork_bpb", o.addon.fork_bpb);
            try j.fieldFloat("slot_stiff", o.addon.slot_stiff);
            try j.fieldInt("in_dist_skips", addon_id_skips);
            try j.key("slot_uses");
            try j.beginArray();
            for (am.slot_uses[0..am.n_claimed]) |su| try j.int(su);
            try j.endArray();
            try j.key("slot_scales");
            try j.beginArray();
            for (am.slot_scales_h[0..am.n_claimed]) |sc| try j.float(sc);
            try j.endArray();
            try j.endObject();
        }

        try j.key("eta");
        try j.beginArray();
        for (eta) |row| {
            try j.beginObject();
            try j.fieldInt("delay", row.delay);
            try j.fieldInt("events", row.events);
            try j.fieldInt("paired_events", row.paired);
            try j.fieldFloat("eta", row.eta());
            try j.fieldFloat("eta_unpaired", row.etaUnpaired());
            // paired terms: gain on the world's own test documents since before its introduction,
            // drift of the controls over the same span, the meta-trained in-context benefit
            try j.fieldFloat("gain", row.p_after_pre.delta() - row.p_after.delta());
            try j.fieldFloat("drift", row.p_never_pre.delta() - row.p_never.delta());
            try j.fieldFloat("benefit_0", row.p_after0.delta() - row.p_ctx0.delta());
            try j.fieldFloat("ctx_damage", row.p_ctx.delta() - row.p_ctx0.delta());
            try j.fieldFloat("delta_ctx", row.ctx.delta());
            try j.fieldFloat("delta_after", row.after.delta());
            try j.fieldFloat("delta_never", row.never.delta());
            try j.fieldFloat("delta_after_body_first", row.after.deltaClass(1));
            try j.fieldFloat("delta_never_body_first", row.never.deltaClass(1));
            try j.endObject();
        }
        try j.endArray();

        try j.key("forgetting");
        try j.beginObject();
        try j.fieldInt("worlds", f_n);
        try j.fieldInt("recurring_worlds_all", all_r_n);
        try j.fieldFloat("mean_F", mean_f);
        try j.fieldFloat("mean_F_raw", mean_f_raw);
        try j.fieldFloat("eta_recurring_at_tau", eta_rec_tau);
        try j.fieldFloat("eta_recurring_at_end", eta_rec_end);
        try j.fieldFloat("eta_recurring_all_at_end", eta_rec_all_end);
        try j.fieldFloat("eta_bar", eta_bar);
        try j.fieldFloat("forgetting_share", forget_share);
        try j.fieldFloat("benefit_0", r_a0.delta() - r_c0.delta());
        try j.fieldFloat("delta_after_at_tau", r_tau.delta());
        try j.fieldFloat("delta_after_at_end", r_end.delta());
        try j.endObject();

        try j.key("context");
        try j.beginObject();
        try j.fieldFloat("ctx_damage_end", ctx_damage_end);
        try j.fieldFloat("never_drift_end", drift_end);
        try j.endObject();

        try j.key("final_checkpoint");
        try j.beginObject();
        for (0..4) |v| for (0..3) |k| {
            if (fin[v][k].count[0] + fin[v][k].count[1] + fin[v][k].count[2] == 0) continue;
            var kb: [64]u8 = undefined;
            try j.fieldFloat(try std.fmt.bufPrint(&kb, "delta_{s}_{s}", .{ ws.probe_variant_names[v], ws.world_kind_names[k] }), fin[v][k].delta());
        };
        try j.endObject();

        try j.key("prequential");
        try j.beginObject();
        try j.fieldFloat("delta_intro_docs", preq_all[0].delta());
        try j.fieldFloat("delta_later_docs", preq_all[1].delta());
        try j.fieldFloat("delta_later_docs_body_first", preq_all[1].deltaClass(1));
        try j.fieldFloat("plasticity_pi", plasticity_pi);
        for (0..2) |g| {
            try j.key(if (g == 0) "delta_by_k_early_worlds" else "delta_by_k_late_worlds");
            var vals: [max_k]f64 = undefined;
            var nk: usize = 0;
            for (1..max_k) |k| {
                if (plast[g][k].count[0] + plast[g][k].count[1] + plast[g][k].count[2] == 0) break;
                vals[nk] = plast[g][k].delta();
                nk += 1;
            }
            try j.floatArray(vals[0..nk]);
        }
        try j.endObject();
        try j.endObject();
        try fw.interface.flush();
    }

    if (o.save_final) {
        try model.getParams(params);
        {
            const f = try dir.createFile(io, "params_final.bin", .{});
            defer f.close(io);
            var wb: [1 << 16]u8 = undefined;
            var fw = f.writer(io, &wb);
            try fw.interface.writeAll(std.mem.sliceAsBytes(params));
            try fw.interface.flush();
        }
        if (m_stream) |ms| {
            const mh = try gpa.alloc(f32, ms.len);
            defer gpa.free(mh);
            try dev.download(f32, mh, ms);
            const f = try dir.createFile(io, "m_final.bin", .{});
            defer f.close(io);
            var wb: [1 << 16]u8 = undefined;
            var fw = f.writer(io, &wb);
            try fw.interface.writeAll(std.mem.sliceAsBytes(mh));
            try fw.interface.flush();
        }
        if (epi_store) |*es| {
            try es.save(io, dir, "episodic_final.bin");
        }
        if (comptime M == bdet.Model) {
            if (addon_moe) |*am| try am.save(io, dir, "addon_final.bin");
            if (chunk_utf8) |*ca| try ca.save(io, dir, "chunk_utf8_final.bin");
        }
    }

    try log.print("done in {d:.1} s: {d} B trained, {d} probe windows scored\n", .{ secs, drv.bytes_trained, drv.bytes_scored / N });
    try log.print("timing    preq {d:.1}s, probes {d:.1}s, dream {d:.1}s, anchor {d:.1}s, train {d:.1}s\n", .{ t_preq_s, t_probe_s, t_dream_s, t_anc_s, t_train_s });
    try log.writeAll("η(d), paired:");
    for (eta) |row| try log.print("  d={d} {d:.3}", .{ row.delay, row.eta() });
    try log.writeAll("\nη(d), unpaired (v0.1):");
    for (eta) |row| try log.print("  d={d} {d:.3}", .{ row.delay, row.etaUnpaired() });
    if (eta.len > 0) try log.print("\nη terms at d={d}: gain {d:.4}, control drift {d:.4}, meta-trained benefit {d:.4}, Δctx change {d:.4}", .{
        eta[0].delay, eta[0].p_after_pre.delta() - eta[0].p_after.delta(), eta[0].p_never_pre.delta() - eta[0].p_never.delta(),
        eta[0].p_after0.delta() - eta[0].p_ctx0.delta(), eta[0].p_ctx.delta() - eta[0].p_ctx0.delta(),
    });
    try log.print("\nrecurring worlds ({d} for F, {d} all): retention η at τ {d:.3}, at end {d:.3} (all {d:.3}, η̄ {d:.3}; share lost {d:.2}); forgetting F {d:.4} (drift-corrected), {d:.4} raw\n", .{
        f_n, all_r_n, eta_rec_tau, eta_rec_end, eta_rec_all_end, eta_bar, forget_share, mean_f, mean_f_raw,
    });
    if (o.method == .consolidate) {
        try log.print("consolidation ({d} cycles, {d} gen seqs, sep {d:.3}, active {d:.3}): KL {d:.4} -> {d:.4}, mean bank keep {d:.3}; slow-only (M=0): η_end {d:.3} (all {d:.3}, early {d:.3}, late {d:.3}), F {d:.4}, drift {d:.4}\n", .{
            con_cycles, con_gen_seqs, gen_sep_frac, kl_active_frac, kl_before_mean, kl_after_mean, mean_bank_keep, slow_eta_end, slow_eta_all_end, slow_eta_early, slow_eta_late, slow_mean_f, slow_drift_end,
        });
        if (is_dream) {
            try log.print("dreaming ({d} dream seqs, cfg {d:.2}, ref {s}): valid_tag {d:.3}, seen_tag_hit {d:.3}, unique_seen_tags {d}\n", .{
                con_dream_seqs, o.dream_cfg, @tagName(o.dream_ref), dream_tag_valid_frac, dream_tag_hit_frac, dream_unique_tags.count(),
            });
        }
        if (o.bridge_consolidate) {
            try log.print("bridge_consolidate: links={d} (hop3={d}, rev={d}, sem={d}), ripple_unlearns={d}\n", .{
                con_bridge_links, con_bridge_hop3, con_bridge_rev_links, con_bridge_sem_links, con_bridge_unlearns,
            });
        }
        if (o.auto_contradict) {
            const p_ac = if (auto_contra_tp + auto_contra_fp > 0) @as(f64, @floatFromInt(auto_contra_tp)) / @as(f64, @floatFromInt(auto_contra_tp + auto_contra_fp)) * 100.0 else 0.0;
            const r_ac = if (auto_contra_tp + auto_contra_fn > 0) @as(f64, @floatFromInt(auto_contra_tp)) / @as(f64, @floatFromInt(auto_contra_tp + auto_contra_fn)) * 100.0 else 0.0;
            try log.print("auto_contradict: cands={d} confirmed={d} (superseded={d}, dups={d}, low_surp={d}, mean_surp={d:.2} bpb) vs_tag(tp={d} fp={d} fn={d} P={d:.1}% R={d:.1}%)\n", .{
                auto_contra_cands, auto_contra_confirmed, auto_contra_superseded, auto_contra_dups, auto_contra_low_surp,
                if (auto_contra_confirmed > 0) auto_contra_surp_sum / @as(f64, @floatFromInt(auto_contra_confirmed)) else 0.0,
                auto_contra_tp, auto_contra_fp, auto_contra_fn, p_ac, r_ac,
            });
        }
        if (o.evict_consolidate) {
            try log.print("evict_consolidate: total={d} queued={d} consolidated={d} (bridges={d}, flushes={d}) skipped_surp={d} skipped_hits={d} mean_surp={d:.3} bpb\n", .{
                evict_total, evict_queued, evict_consolidated, evict_bridges_consolidated, evict_flushes, evict_skipped_low_surp, evict_skipped_low_hits,
                if (evict_surp_n > 0) evict_surp_sum / @as(f64, @floatFromInt(evict_surp_n)) else 0.0,
            });
        }
        if (mem_ctrl_opt != null and (ctrl_evict_n > 0 or ctrl_release_n > 0)) {
            try log.print("mem_controller (online): evict_accept={d}/{d} (mean_p={d:.3}) release_decay_mean={d:.3}\n", .{
                ctrl_evict_accept,
                ctrl_evict_n,
                if (ctrl_evict_n > 0) ctrl_evict_p_sum / @as(f64, @floatFromInt(ctrl_evict_n)) else 0.0,
                if (ctrl_release_n > 0) ctrl_release_sum / @as(f64, @floatFromInt(ctrl_release_n)) else @as(f64, o.release_decay),
            });
        }
        if (online_trace_writer) |*tw| {
            if (o.ctrl_dump) |dp| {
                try tw.save(io, dp);
                try log.print("ctrl-dump (online) saved {s}: evict={d} ({d} B)\n", .{ dp, tw.n_evict, tw.buf.items.len });
            }
        }
        if (o.sleep_synth or o.ctx_distill_bridge) {
            try log.print("sleep_synth: tried={d} accepted={d} (rationales={d}, bridge_hit={d}, evict={d}, rev_unlearn={d}, ctx_bridges={d}) rej(fmt={d}, echo={d}, ground={d}, conf={d}, gain={d}) mean_gain={d:.3} bpb\n", .{
                synth_tried, synth_accepted, synth_rationales, synth_bridge_grounded, synth_evict_accepted, synth_rev_unlearns, con_bridge_ctx_distilled,
                synth_rej_fmt, synth_rej_echo, synth_rej_ground, synth_rej_conf, synth_rej_gain,
                if (synth_accepted > 0) synth_gain_sum / @as(f64, @floatFromInt(synth_accepted)) else 0.0,
            });
        }
        if (o.auto_plasticity and meta_plast.n_cycles > 0) {
            try log.print("auto_plasticity: kl_ema={d:.4} (tgt={d:.4}) lr_mult mean={d:.2} [{d:.2}..{d:.2}] steps_mean={d:.2}\n", .{
                meta_plast.kl_ema, o.auto_kl_target,
                meta_plast.lr_mult_sum / @as(f64, @floatFromInt(meta_plast.n_cycles)),
                meta_plast.lr_mult_min_seen, meta_plast.lr_mult_max_seen,
                @as(f64, @floatFromInt(meta_plast.steps_sum)) / @as(f64, @floatFromInt(meta_plast.n_cycles)),
            });
        }
        if (comptime M == bdet.Model) if (chunk_utf8) |*ca| {
            try log.print("chunk_utf8_adapt: steps={d} max_abs_bias={d:.3}\n", .{ ca.step, ca.maxAbsBias() });
        };
        if (addon_moe) |*am| {
            try log.print("addon_moe: claimed {d}/{d} domain slots (rank={d}, merges={d}, recycles={d}, {d} params), uses=", .{
                am.n_claimed, o.addon.experts, o.addon.rank, am.n_merges, am.n_recycles, am.paramCount(),
            });
            for (am.slot_uses[0..am.n_claimed], 0..) |su, si| {
                if (si > 0) try log.writeAll(",");
                try log.print("{d}", .{su});
            }
            try log.writeAll("\n");
        }
    }
    try log.print("end of stream: Δctx change {d:.4} (use of the context), controls' Δnever change {d:.4} (drift), plasticity Π {d:.4}\n", .{ ctx_damage_end, drift_end, plasticity_pi });
    try log.print("prequential Δ: introductions {d:.4}, later documents {d:.4}; wrote {s}/summary.json\n", .{ preq_all[0].delta(), preq_all[1].delta(), run_dir });
}

fn secondsSince(io: Io, t: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
}

test "online N42: rationale distillation formatting and MetaPlasticityController self-regulation" {
    // 1. Grounded rationale construction (1-hop, 2-hop, 3-hop)
    var rat_buf: [256]u8 = undefined;
    const p1 = "#000101\nTitle: Alderbrook Institute\nAlderbrook Institute is directed by Dr. Marcus Thorne. It was founded in 1920.";
    const p2 = "#000102\nTitle: Dr. Marcus Thorne\nDr. Marcus Thorne studied at University of Graz. He won a medal.";
    const p3 = "#000103\nTitle: University of Graz\nUniversity of Graz is located in Austria. It is very old.";

    const r1 = buildGroundedRationale(p1, null, null, &rat_buf);
    try std.testing.expect(r1 > 20);
    try std.testing.expect(std.mem.indexOf(u8, rat_buf[0..r1], "Dr. Marcus Thorne") != null);

    const r3 = buildGroundedRationale(p1, p2, p3, &rat_buf);
    try std.testing.expect(r3 > 40);
    try std.testing.expect(std.mem.indexOf(u8, rat_buf[0..r3], "; ") != null);
    try std.testing.expect(std.mem.indexOf(u8, rat_buf[0..r3], "Austria") != null);

    // 2. Rationale sequence rewrite preserves exact tag-free Question -> Recall -> Answer alignment
    const qa = "#000101\nQuestion: In which country did the director of Alderbrook Institute study?\nAnswer: Austria\n";
    const ans_s = std.mem.indexOf(u8, qa, "Answer: ").? + "Answer: ".len;
    const ans_e = std.mem.indexOfPos(u8, qa, ans_s, "\n").?;
    var seq_buf: [256]u8 = undefined;
    const sp = buildRationaleSeq(qa, ans_s, ans_e, rat_buf[0..r3], 256, &seq_buf).?;
    try std.testing.expect(std.mem.startsWith(u8, seq_buf[0..256], "#000000\nQuestion: In which country did the director of Alderbrook Institute study?\nRecall: "));
    try std.testing.expectEqualStrings("Austria", seq_buf[sp.ans_start..sp.ans_end]);
    try std.testing.expect(sp.recall_start < sp.ans_start);

    // 3. MetaPlasticityController damps above kl_target, boosts below, and relieves saturation
    var mp: MetaPlasticityController = .{};
    for (0..6) |_| mp.observeAnchorKl(0.040, 0.015, 0.25, 1.5);
    const damped = mp.planCycle(8, false, false, 0.015, 0.25, 1.5, 0.50);
    try std.testing.expect(damped.lr_mult < 0.90);
    try std.testing.expect(damped.steps < 8);

    var mp_lo: MetaPlasticityController = .{};
    for (0..6) |_| mp_lo.observeAnchorKl(0.004, 0.015, 0.25, 1.5);
    const boosted = mp_lo.planCycle(6, true, false, 0.015, 0.25, 1.5, 0.02);
    try std.testing.expect(boosted.lr_mult > 1.15);
    try std.testing.expect(boosted.steps == 8);
}
