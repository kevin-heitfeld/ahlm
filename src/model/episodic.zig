//! N19 Compact Content-Addressable & Tag-Indexed Episodic Memory (`EpisodicStore`).
//!
//! Pairs with `SlowMoE` (`0 B` semantic/domain consolidation) and `FastMem` (fixed working memory)
//! to form a 3-timescale Complementary Learning Systems (CLS) hierarchy:
//!   - `SlowMoE`       : permanent parametric domain & semantic consolidation (`0 B` extra stream storage)
//!   - `FastMem`       : fast online working memory (`131 KB` fixed state)
//!   - `EpisodicStore` : bounded LRU episodic buffer (`cap * epi_bytes`, honestly counted in `stored_bytes`)
//!                       for exact single-exposure verbatim recall without distorting slow weights.
//!
//! Supports two strictly causal retrieval keys:
//!   - `tag`            : exact `#XXXXXX\n` world tag lookup (causal from byte 8).
//!   - `content`        : 100% tag-free content-addressable retrieval using online IDF-weighted
//!                        lowercased 4-gram overlap over body/title bytes (strictly skipping bytes `0..8`),
//!                        accelerated by a 256-bit per-slot Bloom filter.
//!   - `tag_or_content` : exact tag lookup first, falling back to IDF-weighted content match.

const std = @import("std");
const Io = std.Io;
const ws = @import("../synth/worldstream.zig");

pub const Policy = enum(u8) {
    /// Keep introductions of the `cap` most recently used worlds (LRU eviction).
    intros = 0,
    /// FIFO ring buffer of the last `cap` stream documents.
    fifo = 1,
};

pub const KeyMode = enum(u8) {
    /// Exact `#XXXXXX\n` tag lookup only.
    tag = 0,
    /// Strictly tag-free IDF-weighted 4-gram content-addressable lookup (skips bytes `0..8`).
    content = 1,
    /// Exact tag lookup first, falling back to content-addressable lookup.
    tag_or_content = 2,
    /// N20 strictly tag-free frozen neural chunk-embedding lookup (int8 centered-cosine similarity).
    embed = 3,
    /// N20 strictly tag-free fused lexical 4-gram + neural embedding lookup.
    sem_lex = 4,
    /// N23 strictly tag-free salient-entity inverted index + lexical 4-gram + neural `lo_hi` fusion.
    ent_sem = 5,
    /// N31 strictly tag-free multi-vector high-surprisal chunk late interaction (MaxSim) + entity + lexical fusion.
    mv_sem = 6,
    /// N33 strictly tag-free pure neural multi-vector chunk MaxSim lookup (no lexical/entity cascade).
    mv_embed = 7,
};

pub const SlotMatch = struct {
    data: []const u8,
    tag: u32,
    gen: u64,
    sim: f32,
};

fn toLowerAscii(b: u8) u8 {
    return if (b >= 'A' and b <= 'Z') b + 32 else b;
}

fn isControlOrWs(b: u8) bool {
    return b <= ' ';
}

fn hash32(x0: u32) u32 {
    var x = x0;
    x ^= x >> 16;
    x *%= 0x7feb352d;
    x ^= x >> 15;
    x *%= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

fn bloomSet(bloom: *[4]u64, g: u32) void {
    const h = hash32(g);
    const b0: u8 = @intCast(h & 255);
    const b1: u8 = @intCast((h >> 8) & 255);
    bloom[b0 >> 6] |= @as(u64, 1) << @intCast(b0 & 63);
    bloom[b1 >> 6] |= @as(u64, 1) << @intCast(b1 & 63);
}

fn bloomHas(bloom: *const [4]u64, g: u32) bool {
    const h = hash32(g);
    const b0: u8 = @intCast(h & 255);
    const b1: u8 = @intCast((h >> 8) & 255);
    const m0 = (bloom[b0 >> 6] >> @intCast(b0 & 63)) & 1;
    const m1 = (bloom[b1 >> 6] >> @intCast(b1 & 63)) & 1;
    return (m0 & m1) != 0;
}

fn pack4Lower(s: []const u8) ?u32 {
    const b0 = toLowerAscii(s[0]);
    const b1 = toLowerAscii(s[1]);
    const b2 = toLowerAscii(s[2]);
    const b3 = toLowerAscii(s[3]);
    // Skip pure whitespace/control 4-grams so formatting does not inflate similarity.
    if (isControlOrWs(b0) and isControlOrWs(b1) and isControlOrWs(b2) and isControlOrWs(b3)) return null;
    return @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
}

fn extractSortedGrams(gpa: std.mem.Allocator, body: []const u8, bloom_out: *[4]u64) ![]u32 {
    bloom_out.* = @splat(0);
    if (body.len < 4) return gpa.alloc(u32, 0);
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(gpa);
    try list.ensureTotalCapacity(gpa, body.len - 3);
    for (0..body.len - 3) |i| {
        if (pack4Lower(body[i..][0..4])) |g| {
            list.appendAssumeCapacity(g);
        }
    }
    if (list.items.len == 0) {
        list.deinit(gpa);
        return gpa.alloc(u32, 0);
    }
    std.sort.pdq(u32, list.items, {}, std.sort.asc(u32));
    var w: usize = 0;
    for (list.items) |g| {
        if (w == 0 or list.items[w - 1] != g) {
            list.items[w] = g;
            bloomSet(bloom_out, g);
            w += 1;
        }
    }
    list.shrinkRetainingCapacity(w);
    return list.toOwnedSlice(gpa);
}

fn containsSorted(haystack: []const u32, needle: u32) bool {
    var lo: usize = 0;
    var hi: usize = haystack.len;
    while (lo < hi) {
        const mid = lo + ((hi - lo) >> 1);
        const v = haystack[mid];
        if (v == needle) return true;
        if (v < needle) lo = mid + 1 else hi = mid;
    }
    return false;
}

fn isAsciiAlpha(b: u8) bool {
    return (b >= 'A' and b <= 'Z') or (b >= 'a' and b <= 'z');
}

fn isAsciiUpper(b: u8) bool {
    return b >= 'A' and b <= 'Z';
}

/// 32-bit FNV-1a hash of lowercased ASCII alphabetic word `w`.
fn hashWordLower(w: []const u8) u32 {
    var h: u32 = 2166136261;
    for (w) |b| {
        h ^= toLowerAscii(b);
        h *%= 16777619;
    }
    return if (h == 0) 1 else h;
}

pub const max_slot_words: usize = 32;

const file_magic_v1 = "AHLEPI01";
const file_magic_v2 = "AHLEPI02";

pub const Store = struct {
    gpa: std.mem.Allocator,
    cap: usize,
    epi_bytes: usize,
    policy: Policy,
    key_mode: KeyMode,
    min_sim: f32 = 0.45,
    min_embed_sim: f32 = 0.25,
    /// N24 strong multi-entity threshold (normalized by `single_rare = log((N+2)/2)`).
    min_ent_strong: f32 = 1.75,
    /// N24 neural `lo_hi` cosine corroboration threshold for single rare entity in `queryEntSem` Tier 3.
    min_ent_cos: f32 = 0.35,
    n: usize = 0,
    next: usize = 0,
    clock: u64 = 0,
    gen_counter: u64 = 0,
    data_buf: []u8,
    tags: []u32,
    lens: []u16,
    used: []u64,
    gens: []u64,
    blooms: [][4]u64,
    grams: [][]u32,
    gram_df: std.AutoHashMap(u32, u32),
    tag_map: std.AutoHashMap(u32, usize),
    // N23 compact salient-entity inverted index (up to `max_slot_words` rare u32 word hashes/slot)
    words: [][max_slot_words]u32,
    word_lens: []u8,
    word_df: std.AutoHashMap(u32, u32),
    // N20/N21 optional int8-quantized neural embeddings + online corpus mean for anisotropy removal
    emb_dim: usize = 0,
    /// When true (N21 trained contrastive SemanticKeyer), vectors are already standardized & unit-norm;
    /// skip online mean-subtraction and use calibrated threshold directly in `querySemLex`.
    emb_precentered: bool = false,
    emb_q: []i8 = &.{},
    emb_scale: []f32 = &.{},
    emb_valid: []bool = &.{},
    emb_sum: []f64 = &.{},
    emb_count: usize = 0,
    // N31 optional multi-vector high-surprisal chunk late interaction (ColBERT-style MaxSim, int8 quantized)
    mv_k: usize = 0,
    mv_dim: usize = 0,
    mv_q: []i8 = &.{},
    mv_scale: []f32 = &.{},
    mv_count: []u8 = &.{},
    min_mv_sim: f32 = 0.55,
    min_mv_margin: f32 = 0.03,
    /// N35 scale-invariant query-time background Z-calibrated multi-retriever fusion in `queryMvEntSem`.
    z_fusion: bool = false,
    /// N35b optional query-time Z-score admission threshold (`0.0` = off; e.g. `4.5`): admits high-Z
    /// sharp matches (`z >= z_admit`, `z_margin >= 1.25`, `sim >= 0.35`) even below inflated raw `cal_thresh`.
    z_admit: f32 = 0.0,

    pub fn init(gpa: std.mem.Allocator, cap: usize, epi_bytes: usize, policy: Policy, key_mode: KeyMode) !Store {
        const data_buf = try gpa.alloc(u8, cap * epi_bytes);
        errdefer gpa.free(data_buf);
        const tags = try gpa.alloc(u32, cap);
        errdefer gpa.free(tags);
        const lens = try gpa.alloc(u16, cap);
        errdefer gpa.free(lens);
        const used = try gpa.alloc(u64, cap);
        errdefer gpa.free(used);
        const gens = try gpa.alloc(u64, cap);
        errdefer gpa.free(gens);
        const blooms = try gpa.alloc([4]u64, cap);
        errdefer gpa.free(blooms);
        const grams = try gpa.alloc([]u32, cap);
        errdefer gpa.free(grams);
        const words = try gpa.alloc([max_slot_words]u32, cap);
        errdefer gpa.free(words);
        const word_lens = try gpa.alloc(u8, cap);
        errdefer gpa.free(word_lens);
        @memset(lens, 0);
        @memset(gens, 0);
        @memset(word_lens, 0);
        for (grams) |*g| g.* = &.{};
        for (words) |*w| w.* = @splat(0);
        return .{
            .gpa = gpa,
            .cap = cap,
            .epi_bytes = epi_bytes,
            .policy = policy,
            .key_mode = key_mode,
            .data_buf = data_buf,
            .tags = tags,
            .lens = lens,
            .used = used,
            .gens = gens,
            .blooms = blooms,
            .grams = grams,
            .gram_df = std.AutoHashMap(u32, u32).init(gpa),
            .tag_map = std.AutoHashMap(u32, usize).init(gpa),
            .words = words,
            .word_lens = word_lens,
            .word_df = std.AutoHashMap(u32, u32).init(gpa),
        };
    }

    pub fn deinit(self: *Store) void {
        if (self.emb_dim > 0) {
            self.gpa.free(self.emb_q);
            self.gpa.free(self.emb_scale);
            self.gpa.free(self.emb_valid);
            self.gpa.free(self.emb_sum);
        }
        if (self.mv_k > 0 and self.mv_dim > 0) {
            self.gpa.free(self.mv_q);
            self.gpa.free(self.mv_scale);
            self.gpa.free(self.mv_count);
        }
        for (self.grams[0..self.n]) |g| {
            if (g.len > 0) self.gpa.free(g);
        }
        self.word_df.deinit();
        self.gram_df.deinit();
        self.tag_map.deinit();
        self.gpa.free(self.word_lens);
        self.gpa.free(self.words);
        self.gpa.free(self.grams);
        self.gpa.free(self.blooms);
        self.gpa.free(self.gens);
        self.gpa.free(self.used);
        self.gpa.free(self.lens);
        self.gpa.free(self.tags);
        self.gpa.free(self.data_buf);
    }

    /// Allocate optional int8-quantized neural embedding table (`cap * dim` int8 + `cap` f32 scales).
    pub fn initEmbeddings(self: *Store, dim: usize) !void {
        if (dim == 0 or self.emb_dim == dim) return;
        if (self.emb_dim > 0) {
            self.gpa.free(self.emb_q);
            self.gpa.free(self.emb_scale);
            self.gpa.free(self.emb_valid);
            self.gpa.free(self.emb_sum);
        }
        const eq = try self.gpa.alloc(i8, self.cap * dim);
        errdefer self.gpa.free(eq);
        const es = try self.gpa.alloc(f32, self.cap);
        errdefer self.gpa.free(es);
        const ev = try self.gpa.alloc(bool, self.cap);
        errdefer self.gpa.free(ev);
        const esum = try self.gpa.alloc(f64, dim);
        errdefer self.gpa.free(esum);
        @memset(eq, 0);
        @memset(es, 0);
        @memset(ev, false);
        @memset(esum, 0);
        self.emb_dim = dim;
        self.emb_q = eq;
        self.emb_scale = es;
        self.emb_valid = ev;
        self.emb_sum = esum;
        self.emb_count = 0;
    }

    /// Quantize `vec[0..emb_dim]` to int8 in slot `slot` and maintain exact online corpus mean `emb_sum`.
    pub fn setSlotEmbed(self: *Store, slot: usize, vec: []const f32) void {
        const d = self.emb_dim;
        std.debug.assert(d > 0 and vec.len == d and slot < self.cap);
        if (self.emb_valid[slot]) {
            const old_sc: f64 = self.emb_scale[slot];
            const old_q = self.emb_q[slot * d ..][0..d];
            for (0..d) |j| self.emb_sum[j] -= @as(f64, @floatFromInt(old_q[j])) * old_sc;
            self.emb_count -= 1;
            self.emb_valid[slot] = false;
        }
        var mx: f32 = 0;
        for (vec) |v| mx = @max(mx, @abs(v));
        const sc: f32 = if (mx > 1e-12) mx / 127.0 else 0.0;
        const inv_sc: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
        const dst_q = self.emb_q[slot * d ..][0..d];
        for (0..d) |j| {
            const qf = std.math.clamp(@round(vec[j] * inv_sc), -127.0, 127.0);
            const qi: i8 = @intFromFloat(qf);
            dst_q[j] = qi;
            self.emb_sum[j] += @as(f64, @floatFromInt(qi)) * @as(f64, sc);
        }
        self.emb_scale[slot] = sc;
        self.emb_valid[slot] = true;
        self.emb_count += 1;
    }

    /// N31 allocate compact int8 multi-vector chunk storage (`cap * k_max * dim` bytes).
    pub fn initMultiVec(self: *Store, k_max: usize, dim: usize) !void {
        if (k_max == 0 or dim == 0 or (self.mv_k == k_max and self.mv_dim == dim)) return;
        if (self.mv_k > 0 and self.mv_dim > 0) {
            self.gpa.free(self.mv_q);
            self.gpa.free(self.mv_scale);
            self.gpa.free(self.mv_count);
        }
        const mq = try self.gpa.alloc(i8, self.cap * k_max * dim);
        errdefer self.gpa.free(mq);
        const ms = try self.gpa.alloc(f32, self.cap * k_max);
        errdefer self.gpa.free(ms);
        const mc = try self.gpa.alloc(u8, self.cap);
        errdefer self.gpa.free(mc);
        @memset(mq, 0);
        @memset(ms, 0);
        @memset(mc, 0);
        self.mv_k = k_max;
        self.mv_dim = dim;
        self.mv_q = mq;
        self.mv_scale = ms;
        self.mv_count = mc;
    }

    /// N31 store up to `mv_k` unit-normalized int8-quantized high-surprisal chunk vectors for `slot`.
    pub fn setSlotMultiVec(self: *Store, slot: usize, vecs: []const f32, n_vecs: usize) void {
        const d = self.mv_dim;
        const K = self.mv_k;
        std.debug.assert(d > 0 and K > 0 and slot < self.cap);
        const n_use = @min(n_vecs, K);
        self.mv_count[slot] = @intCast(n_use);
        for (0..n_use) |ki| {
            const src = vecs[ki * d ..][0..d];
            var nsq: f64 = 0;
            for (src) |v| nsq += @as(f64, v) * @as(f64, v);
            const inv_n: f32 = if (nsq > 1e-12) @floatCast(1.0 / @sqrt(nsq)) else 0.0;
            var mx: f32 = 0;
            for (src) |v| mx = @max(mx, @abs(v * inv_n));
            const sc: f32 = if (mx > 1e-12) mx / 127.0 else 0.0;
            const inv_sc: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
            const dst_q = self.mv_q[(slot * K + ki) * d ..][0..d];
            for (0..d) |j| {
                const q = @round((src[j] * inv_n) * inv_sc);
                dst_q[j] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
            }
            self.mv_scale[slot * K + ki] = sc;
        }
    }

    /// N35 per-retriever detailed similarity & query-time background Z-score statistics.
    pub const ScoreDetail = struct {
        slot: usize,
        sim: f32,
        second_sim: f32,
        bg_mean: f32,
        bg_std: f32,
        z_score: f32,
        z_margin: f32,
    };

    fn makeMatch(self: *const Store, s: usize, sim: f32) SlotMatch {
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = sim };
    }

    fn finalizeScoreDetail(best_slot: usize, best_sim: f32, second_sim: f32, valid_n: usize, sum: f64, sumsq: f64) ScoreDetail {
        var bg_mean: f32 = 0.0;
        var bg_std: f32 = 0.25;
        if (valid_n >= 3) {
            const bg_n: f64 = @floatFromInt(valid_n - 1);
            const b_f: f64 = best_sim;
            const mu = (sum - b_f) / bg_n;
            const var_raw = (sumsq - b_f * b_f) / bg_n - mu * mu;
            bg_mean = @floatCast(mu);
            bg_std = @max(@as(f32, @floatCast(@sqrt(@max(0.0, var_raw)))), 0.02);
        }
        const z_score: f32 = (best_sim - bg_mean) / bg_std;
        const z_margin: f32 = if (valid_n >= 2) (best_sim - second_sim) / bg_std else z_score;
        return .{
            .slot = best_slot,
            .sim = best_sim,
            .second_sim = second_sim,
            .bg_mean = bg_mean,
            .bg_std = bg_std,
            .z_score = z_score,
            .z_margin = z_margin,
        };
    }

    /// N35 compute doc-mean centered cosine of `q_vec` against a single slot `s`.
    fn evalEmbedAtSlot(self: *const Store, q_vec: []const f32, s: usize) ?f32 {
        const d = self.emb_dim;
        if (d == 0 or self.emb_count == 0 or q_vec.len != d or s >= self.n or !self.emb_valid[s]) return null;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
        var mu_buf: [1024]f32 = undefined;
        var qc_buf: [1024]f32 = undefined;
        std.debug.assert(d <= mu_buf.len);
        const mu = mu_buf[0..d];
        const qc = qc_buf[0..d];
        var q_norm_sq: f64 = 0;
        for (0..d) |j| {
            const mj: f32 = if (self.emb_precentered) 0.0 else @floatCast(self.emb_sum[j] * inv_n);
            mu[j] = mj;
            const c = q_vec[j] - mj;
            qc[j] = c;
            q_norm_sq += @as(f64, c) * @as(f64, c);
        }
        if (q_norm_sq <= 1e-12) return null;
        const inv_qn: f64 = 1.0 / @sqrt(q_norm_sq);
        const sc: f32 = self.emb_scale[s];
        const sq = self.emb_q[s * d ..][0..d];
        var dot: f64 = 0;
        var s_norm_sq: f64 = 0;
        for (0..d) |j| {
            const vc = @as(f32, @floatFromInt(sq[j])) * sc - mu[j];
            dot += @as(f64, qc[j]) * @as(f64, vc);
            s_norm_sq += @as(f64, vc) * @as(f64, vc);
        }
        if (s_norm_sq <= 1e-12) return null;
        return @floatCast(dot * inv_qn / @sqrt(s_norm_sq));
    }

    /// N35 scan all valid doc-mean embeddings and return top-1, top-2, and background-excluded Z statistics.
    pub fn scoreEmbedDetailed(self: *const Store, q_vec: []const f32) ?ScoreDetail {
        const d = self.emb_dim;
        if (d == 0 or self.emb_count == 0 or q_vec.len != d) return null;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
        var mu_buf: [1024]f32 = undefined;
        var qc_buf: [1024]f32 = undefined;
        std.debug.assert(d <= mu_buf.len);
        const mu = mu_buf[0..d];
        const qc = qc_buf[0..d];
        var q_norm_sq: f64 = 0;
        for (0..d) |j| {
            const mj: f32 = if (self.emb_precentered) 0.0 else @floatCast(self.emb_sum[j] * inv_n);
            mu[j] = mj;
            const c = q_vec[j] - mj;
            qc[j] = c;
            q_norm_sq += @as(f64, c) * @as(f64, c);
        }
        if (q_norm_sq <= 1e-12) return null;
        const inv_qn: f64 = 1.0 / @sqrt(q_norm_sq);

        var best_slot: ?usize = null;
        var best_sim: f32 = -2.0;
        var second_sim: f32 = -2.0;
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        var valid_n: usize = 0;
        for (0..self.n) |s| {
            if (!self.emb_valid[s]) continue;
            const sc: f32 = self.emb_scale[s];
            const sq = self.emb_q[s * d ..][0..d];
            var dot: f64 = 0;
            var s_norm_sq: f64 = 0;
            for (0..d) |j| {
                const vc = @as(f32, @floatFromInt(sq[j])) * sc - mu[j];
                dot += @as(f64, qc[j]) * @as(f64, vc);
                s_norm_sq += @as(f64, vc) * @as(f64, vc);
            }
            if (s_norm_sq <= 1e-12) continue;
            const cos: f32 = @floatCast(dot * inv_qn / @sqrt(s_norm_sq));
            const cf: f64 = cos;
            sum += cf;
            sumsq += cf * cf;
            valid_n += 1;
            if (cos > best_sim) {
                second_sim = best_sim;
                best_sim = cos;
                best_slot = s;
            } else if (cos > second_sim) {
                second_sim = cos;
            }
        }
        const s = best_slot orelse return null;
        return finalizeScoreDetail(s, best_sim, second_sim, valid_n, sum, sumsq);
    }

    /// N35 compute ColBERT MaxSim of `q_vecs` against a single slot `s`.
    fn evalMultiVecAtSlot(self: *const Store, q_vecs: []const f32, n_q: usize, s: usize) ?f32 {
        const d = self.mv_dim;
        const K = self.mv_k;
        if (s >= self.n or d == 0 or K == 0 or n_q == 0) return null;
        const ks: usize = self.mv_count[s];
        if (ks == 0) return null;
        const nq = @min(n_q, 16);
        var q_norm: [16 * 1024]f32 = undefined;
        std.debug.assert(d <= 1024);
        var q_valid: usize = 0;
        for (0..nq) |i| {
            const src = q_vecs[i * d ..][0..d];
            var nsq: f64 = 0;
            for (src) |v| nsq += @as(f64, v) * @as(f64, v);
            if (nsq <= 1e-12) continue;
            const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
            const dst = q_norm[q_valid * d ..][0..d];
            for (0..d) |j| dst[j] = src[j] * inv_n;
            q_valid += 1;
        }
        if (q_valid == 0) return null;
        var sum_max: f32 = 0;
        for (0..q_valid) |qi| {
            const qv = q_norm[qi * d ..][0..d];
            var mx: f32 = -2.0;
            for (0..ks) |kj| {
                const sc = self.mv_scale[s * K + kj];
                if (sc <= 0.0) continue;
                const dq = self.mv_q[(s * K + kj) * d ..][0..d];
                var dot: f32 = 0;
                for (0..d) |j| dot += qv[j] * @as(f32, @floatFromInt(dq[j]));
                dot *= sc;
                if (dot > mx) mx = dot;
            }
            if (mx > -1.5) sum_max += mx;
        }
        return sum_max / @as(f32, @floatFromInt(q_valid));
    }

    /// N35 scan all valid multi-vector slots and return top-1, top-2, and background-excluded Z statistics.
    pub fn scoreMultiVecDetailed(self: *const Store, q_vecs: []const f32, n_q: usize) ?ScoreDetail {
        const d = self.mv_dim;
        const K = self.mv_k;
        if (self.n == 0 or d == 0 or K == 0 or n_q == 0) return null;
        const nq = @min(n_q, 16);
        var q_norm: [16 * 1024]f32 = undefined;
        std.debug.assert(d <= 1024);
        var q_valid: usize = 0;
        for (0..nq) |i| {
            const src = q_vecs[i * d ..][0..d];
            var nsq: f64 = 0;
            for (src) |v| nsq += @as(f64, v) * @as(f64, v);
            if (nsq <= 1e-12) continue;
            const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
            const dst = q_norm[q_valid * d ..][0..d];
            for (0..d) |j| dst[j] = src[j] * inv_n;
            q_valid += 1;
        }
        if (q_valid == 0) return null;

        var best_slot: ?usize = null;
        var best_sim: f32 = -2.0;
        var second_sim: f32 = -2.0;
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        var valid_n: usize = 0;
        const inv_q: f32 = 1.0 / @as(f32, @floatFromInt(q_valid));
        for (0..self.n) |s| {
            const ks: usize = self.mv_count[s];
            if (ks == 0) continue;
            var sum_max: f32 = 0;
            for (0..q_valid) |qi| {
                const qv = q_norm[qi * d ..][0..d];
                var mx: f32 = -2.0;
                for (0..ks) |kj| {
                    const sc = self.mv_scale[s * K + kj];
                    if (sc <= 0.0) continue;
                    const dq = self.mv_q[(s * K + kj) * d ..][0..d];
                    var dot: f32 = 0;
                    for (0..d) |j| dot += qv[j] * @as(f32, @floatFromInt(dq[j]));
                    dot *= sc;
                    if (dot > mx) mx = dot;
                }
                if (mx > -1.5) sum_max += mx;
            }
            const sim = sum_max * inv_q;
            const sf: f64 = sim;
            sum += sf;
            sumsq += sf * sf;
            valid_n += 1;
            if (sim > best_sim) {
                second_sim = best_sim;
                best_sim = sim;
                best_slot = s;
            } else if (sim > second_sim) {
                second_sim = sim;
            }
        }
        const s = best_slot orelse return null;
        return finalizeScoreDetail(s, best_sim, second_sim, valid_n, sum, sumsq);
    }

    /// N31 ColBERT-style MaxSim late interaction over high-surprisal chunk vectors with top-2 margin gating.
    pub fn queryMultiVec(self: *const Store, q_vecs: []const f32, n_q: usize) ?SlotMatch {
        const det = self.scoreMultiVecDetailed(q_vecs, n_q) orelse return null;
        if (det.sim < self.min_mv_sim) return null;
        if (self.n >= 2 and (det.sim - det.second_sim) < self.min_mv_margin) return null;
        return self.makeMatch(det.slot, det.sim);
    }

    /// N34 raw-excess confidence-ordered multi-vector MaxSim / doc-mean neural lookup (baseline).
    pub fn queryMvEntSemRaw(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) ?SlotMatch {
        if (self.queryContent(cue)) |m| return m;
        if (self.queryEntity(cue)) |m| return m;
        const m_mv: ?SlotMatch = if (q_mv) |qm| self.queryMultiVec(qm, n_q_mv) else null;
        if (m_mv) |mv| {
            // N34: when doc-mean `embed` also fires with high excess confidence above its calibrated
            // threshold (`exc_emb >= 0.08` and strictly higher excess than `mv_embed`), prefer `embed`
            // so a weak chunk collision cannot override a decisive whole-document semantic match.
            if (q_vec) |qv| {
                if (self.queryEmbed(qv, null)) |em| {
                    if (em.tag != mv.tag) {
                        const exc_emb = em.sim - self.min_embed_sim;
                        const exc_mv = mv.sim - self.min_mv_sim;
                        if (exc_emb >= 0.08 and exc_emb > exc_mv) return em;
                    }
                }
            }
            return mv;
        }
        return self.queryEntSem(cue, q_vec);
    }

    /// N35 scale-invariant query-time background Z-calibrated multi-retriever fusion:
    ///   1. Literal 4-gram overlap (`queryContent`) & strong multi-entity IDF (`queryEntity`)
    ///   2. Joint Z-calibrated resolution when `mv_embed` and doc-mean `embed` disagree:
    ///      `score(s) = z_own(s) + 0.25 * z_margin_own + clamp(z_other(s), -2, 12)`
    ///   3. Unanimous Z-verified cross-retriever agreement boost when both pick the exact same
    ///      slot slightly below solo calibrated thresholds (`z_mv >= 3, z_emb >= 3, sum >= 7, z_margin >= 0.75`).
    pub fn queryMvEntSemZ(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) ?SlotMatch {
        if (self.queryContent(cue)) |m| return m;
        if (self.queryEntity(cue)) |m| return m;

        const dmv_opt: ?ScoreDetail = if (q_mv) |qm| self.scoreMultiVecDetailed(qm, n_q_mv) else null;
        const demb_opt: ?ScoreDetail = if (q_vec) |qv| self.scoreEmbedDetailed(qv) else null;

        const z_admit_on = (self.z_admit > 0.0 and self.n >= 16);
        const mv_raw_pass = if (dmv_opt) |dmv|
            (dmv.sim >= self.min_mv_sim and (self.n < 2 or (dmv.sim - dmv.second_sim) >= self.min_mv_margin))
        else
            false;
        const mv_z_pass = if (dmv_opt) |dmv|
            (z_admit_on and dmv.sim >= 0.35 and dmv.z_score >= self.z_admit and dmv.z_margin >= 1.25)
        else
            false;
        const mv_pass = mv_raw_pass or mv_z_pass;

        const emb_raw_pass = if (demb_opt) |demb| (demb.sim >= self.min_embed_sim) else false;
        const emb_z_pass = if (demb_opt) |demb|
            (z_admit_on and demb.sim >= 0.35 and demb.z_score >= self.z_admit and demb.z_margin >= 1.25)
        else
            false;
        const emb_pass = emb_raw_pass or emb_z_pass;

        if (mv_pass and emb_pass) {
            const dmv = dmv_opt.?;
            const demb = demb_opt.?;
            if (dmv.slot == demb.slot) return self.makeMatch(dmv.slot, dmv.sim);
            const sim_emb_at_mv = self.evalEmbedAtSlot(q_vec.?, dmv.slot) orelse demb.bg_mean;
            const sim_mv_at_emb = self.evalMultiVecAtSlot(q_mv.?, n_q_mv, demb.slot) orelse dmv.bg_mean;
            const z_emb_at_mv = std.math.clamp((sim_emb_at_mv - demb.bg_mean) / demb.bg_std, -2.0, 12.0);
            const z_mv_at_emb = std.math.clamp((sim_mv_at_emb - dmv.bg_mean) / dmv.bg_std, -2.0, 12.0);
            const score_mv = dmv.z_score + 0.25 * dmv.z_margin + z_emb_at_mv;
            const score_emb = demb.z_score + 0.25 * demb.z_margin + z_mv_at_emb;
            if (score_emb > score_mv) return self.makeMatch(demb.slot, demb.sim);
            return self.makeMatch(dmv.slot, dmv.sim);
        }

        if (mv_pass) {
            const dmv = dmv_opt.?;
            if (demb_opt) |demb| {
                const emb_near = demb.sim >= self.min_embed_sim - 0.05 or (z_admit_on and demb.sim >= 0.35);
                if (demb.slot != dmv.slot and emb_near and demb.z_score >= 3.5) {
                    const sim_emb_at_mv = self.evalEmbedAtSlot(q_vec.?, dmv.slot) orelse demb.bg_mean;
                    const sim_mv_at_emb = self.evalMultiVecAtSlot(q_mv.?, n_q_mv, demb.slot) orelse dmv.bg_mean;
                    const z_emb_at_mv = std.math.clamp((sim_emb_at_mv - demb.bg_mean) / demb.bg_std, -2.0, 12.0);
                    const z_mv_at_emb = std.math.clamp((sim_mv_at_emb - dmv.bg_mean) / dmv.bg_std, -2.0, 12.0);
                    const score_mv = dmv.z_score + 0.25 * dmv.z_margin + z_emb_at_mv;
                    const score_emb = demb.z_score + 0.25 * demb.z_margin + z_mv_at_emb;
                    if (score_emb > score_mv + 1.5) return self.makeMatch(demb.slot, demb.sim);
                }
            }
            return self.makeMatch(dmv.slot, dmv.sim);
        }

        if (emb_pass) {
            const demb = demb_opt.?;
            if (emb_raw_pass) return self.queryEntSem(cue, q_vec);
            return self.queryEntSem(cue, q_vec) orelse self.makeMatch(demb.slot, demb.sim);
        }

        // Unanimous Z-verified cross-retriever agreement boost for near-threshold true positives
        if (dmv_opt != null and demb_opt != null and self.n >= 8) {
            const dmv = dmv_opt.?;
            const demb = demb_opt.?;
            const agree_ok = if (z_admit_on)
                (dmv.slot == demb.slot and
                    dmv.sim >= 0.35 and
                    demb.sim >= 0.35 and
                    dmv.z_score >= 3.2 and
                    demb.z_score >= 3.2 and
                    (dmv.z_score + demb.z_score) >= 7.5 and
                    dmv.z_margin >= 0.75 and
                    demb.z_margin >= 0.75)
            else
                (dmv.slot == demb.slot and
                    dmv.sim >= self.min_mv_sim - 0.05 and
                    demb.sim >= self.min_embed_sim - 0.05 and
                    dmv.z_score >= 3.0 and
                    demb.z_score >= 3.0 and
                    (dmv.z_score + demb.z_score) >= 7.0 and
                    dmv.z_margin >= 0.75 and
                    demb.z_margin >= 0.75);
            if (agree_ok) {
                return self.makeMatch(dmv.slot, 0.5 * (dmv.sim + demb.sim));
            }
        }

        return self.queryEntSem(cue, q_vec);
    }

    /// N31/N34/N35 fused literal + calibrated salient entity + multi-vector MaxSim / doc-mean neural lookup.
    pub fn queryMvEntSem(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) ?SlotMatch {
        if (self.z_fusion) return self.queryMvEntSemZ(cue, q_vec, q_mv, n_q_mv);
        return self.queryMvEntSemRaw(cue, q_vec, q_mv, n_q_mv);
    }

    // ---- N36 Multi-Hop Iterative Episodic Chaining (`queryHop1`, `queryHop2`) ----

    fn isAsciiAlphaNum(c: u8) bool {
        return isAsciiAlpha(c) or (c >= '0' and c <= '9');
    }

    fn toLower(c: u8) u8 {
        return if (c >= 'A' and c <= 'Z') c + 32 else c;
    }

    fn extractSlotTitle(body: []const u8) ?[]const u8 {
        const prefix = "Title: ";
        if (!std.mem.startsWith(u8, body, prefix)) return null;
        const rest = body[prefix.len..];
        const nl = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
        var title = std.mem.trim(u8, rest[0..nl], " \t\r");
        if (std.mem.indexOf(u8, title, " (Part ")) |p_idx| {
            title = std.mem.trimEnd(u8, title[0..p_idx], " \t");
        }
        return if (title.len >= 4) title else null;
    }

    fn asciiEqIgnoreCase(a: []const u8, b: []const u8) bool {
        if (a.len != b.len) return false;
        for (a, b) |ca, cb| {
            if (toLower(ca) != toLower(cb)) return false;
        }
        return true;
    }

    fn containsTitleBoundary(haystack: []const u8, needle: []const u8) bool {
        if (needle.len < 4 or needle.len > haystack.len) return false;
        // Skip very short single-word titles that are generic English stopwords
        if (needle.len < 6 and std.mem.indexOfScalar(u8, needle, ' ') == null) {
            const stop_short = [_][]const u8{ "title", "about", "there", "their", "where", "which", "world", "state", "group", "music", "films", "books", "water", "light", "sound", "power", "house", "place", "story", "union" };
            for (stop_short) |sw| {
                if (asciiEqIgnoreCase(needle, sw)) return false;
            }
        }
        const first_lc = toLower(needle[0]);
        var i: usize = 0;
        const limit = haystack.len - needle.len + 1;
        while (i < limit) : (i += 1) {
            if (toLower(haystack[i]) != first_lc) continue;
            if (i > 0 and isAsciiAlphaNum(haystack[i - 1])) continue;
            const end = i + needle.len;
            if (end < haystack.len and isAsciiAlphaNum(haystack[end])) continue;
            var ok = true;
            for (1..needle.len) |k| {
                if (toLower(haystack[i + k]) != toLower(needle[k])) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
        return false;
    }

    fn isQueryStopword(word: []const u8) bool {
        const stops = [_][]const u8{
            "title", "question", "answer", "which", "where", "about", "their", "there",
            "these", "those", "would", "could", "should", "being", "other", "after",
            "first", "under", "between", "currently", "official", "record", "known",
        };
        for (stops) |sw| {
            if (asciiEqIgnoreCase(word, sw)) return true;
        }
        return false;
    }

    fn questionWordOverlap(q_body: []const u8, s_body: []const u8) f32 {
        var q_hashes: [32]u32 = undefined;
        var q_n: usize = 0;
        var i: usize = 0;
        while (i < q_body.len and q_n < q_hashes.len) {
            while (i < q_body.len and !isAsciiAlpha(q_body[i])) : (i += 1) {}
            const st = i;
            while (i < q_body.len and isAsciiAlpha(q_body[i])) : (i += 1) {}
            const len = i - st;
            if (len < 5 or len > 48) continue;
            if (isQueryStopword(q_body[st..i])) continue;
            const h = hashWordLower(q_body[st..i]);
            var dup = false;
            for (q_hashes[0..q_n]) |ph| {
                if (ph == h) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                q_hashes[q_n] = h;
                q_n += 1;
            }
        }
        if (q_n == 0) return 0.0;
        var hit_mask: u32 = 0;
        var j: usize = 0;
        const s_lim = @min(s_body.len, 512);
        while (j < s_lim) {
            while (j < s_lim and !isAsciiAlpha(s_body[j])) : (j += 1) {}
            const st = j;
            while (j < s_lim and isAsciiAlpha(s_body[j])) : (j += 1) {}
            const len = j - st;
            if (len < 5 or len > 48) continue;
            const h = hashWordLower(s_body[st..j]);
            for (q_hashes[0..q_n], 0..) |qh, qi| {
                if (qh == h) {
                    hit_mask |= (@as(u32, 1) << @intCast(qi));
                    break;
                }
            }
        }
        return @floatFromInt(@popCount(hit_mask));
    }

    fn tagInSlice(tag: u32, excl: []const u32) bool {
        for (excl) |et| {
            if (et == tag) return true;
        }
        return false;
    }

    fn slotTitleMatchesExcluded(self: *const Store, title: []const u8, excl: []const u32) bool {
        for (0..self.n) |s| {
            if (!tagInSlice(self.tags[s], excl)) continue;
            if (extractSlotTitle(self.slotBody(s))) |et| {
                if (asciiEqIgnoreCase(et, title)) return true;
            }
        }
        return false;
    }

    /// N36/N37 match stored episodes whose canonical `Title:` appears at a word boundary inside `cue`,
    /// excluding any tag in `exclude_tags` and any slot sharing a canonical title with an excluded tag.
    pub fn queryTitleMentionEx(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize, exclude_tags: []const u32) ?SlotMatch {
        if (self.n == 0 or cue.len <= ws.tag_len + 4) return null;
        const body = cue[ws.tag_len..];
        var best_slot: ?usize = null;
        var best_sc: f32 = -1e9;
        for (0..self.n) |s| {
            if (tagInSlice(self.tags[s], exclude_tags)) continue;
            const sb = self.slotBody(s);
            const st = extractSlotTitle(sb) orelse continue;
            if (st.len < 5) continue;
            if (exclude_tags.len > 0 and self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
            if (!containsTitleBoundary(body, st)) continue;
            const len_b: f32 = @min(@as(f32, @floatFromInt(st.len)), 40.0) * 0.03;
            const q_lex: f32 = questionWordOverlap(body, sb) * 0.25;
            const q_emb: f32 = if (q_vec) |qv| (self.evalEmbedAtSlot(qv, s) orelse 0.0) else 0.0;
            const q_mvs: f32 = if (q_mv) |qm| (self.evalMultiVecAtSlot(qm, n_q_mv, s) orelse 0.0) else 0.0;
            const sc: f32 = 1.0 + len_b + q_lex + 1.25 * q_emb + 1.25 * q_mvs;
            if (best_slot == null or sc > best_sc) {
                best_sc = sc;
                best_slot = s;
            }
        }
        const s = best_slot orelse return null;
        return self.makeMatch(s, best_sc);
    }

    /// N36 match stored episodes whose canonical `Title:` appears at a word boundary inside `cue`.
    /// Disambiguates multiple title mentions using title specificity + question lexical/neural alignment.
    pub fn queryTitleMention(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize, exclude_tag: ?u32) ?SlotMatch {
        if (exclude_tag) |et| {
            const excl = [_]u32{et};
            return self.queryTitleMentionEx(cue, q_vec, q_mv, n_q_mv, &excl);
        }
        return self.queryTitleMentionEx(cue, q_vec, q_mv, n_q_mv, &.{});
    }

    /// N37 strict structural forward bridge (`frontier_data` explicitly mentions `Title(s)` at a word
    /// boundary, excluding `exclude_tags` and same-title slots). Used by sleep-time bridge consolidation
    /// and ripple unlearning with zero false positives.
    pub fn queryForwardBridge(self: *const Store, frontier_data: []const u8, exclude_tags: []const u32) ?SlotMatch {
        if (self.n < 2 or frontier_data.len <= ws.tag_len + 4) return null;
        const body = frontier_data[ws.tag_len..];
        const f_title = extractSlotTitle(body);
        var best_s: ?usize = null;
        var best_sc: f32 = -1e9;
        for (0..self.n) |s| {
            if (tagInSlice(self.tags[s], exclude_tags)) continue;
            const sb = self.slotBody(s);
            const st = extractSlotTitle(sb) orelse continue;
            if (st.len < 5) continue;
            if (f_title) |ft| {
                if (asciiEqIgnoreCase(ft, st)) continue;
            }
            if (exclude_tags.len > 0 and self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
            if (!containsTitleBoundary(body, st)) continue;
            const sc: f32 = @floatFromInt(st.len);
            if (best_s == null or sc > best_sc) {
                best_sc = sc;
                best_s = s;
            }
        }
        const s = best_s orelse return null;
        return self.makeMatch(s, best_sc);
    }

    /// N38/N39 strict structural reverse bridge (`slotBody(s)` explicitly mentions `Title(frontier)` at a word
    /// boundary, requiring `Title(frontier).len >= 8` and distinct canonical titles to block generic 6-letter
    /// hub titles like "London"/"France"). Complements `queryForwardBridge` during sleep-time consolidation.
    pub fn queryReverseBridge(self: *const Store, frontier_data: []const u8, exclude_tags: []const u32) ?SlotMatch {
        if (self.n < 2 or frontier_data.len <= ws.tag_len + 8) return null;
        const body = frontier_data[ws.tag_len..];
        const f_title = extractSlotTitle(body) orelse return null;
        if (f_title.len < 8) return null;
        var best_s: ?usize = null;
        var best_sc: f32 = -1e9;
        for (0..self.n) |s| {
            if (tagInSlice(self.tags[s], exclude_tags)) continue;
            const sb = self.slotBody(s);
            const st = extractSlotTitle(sb) orelse continue;
            if (st.len < 5 or asciiEqIgnoreCase(f_title, st)) continue;
            if (exclude_tags.len > 0 and self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
            if (!containsTitleBoundary(sb, f_title)) continue;
            const sc: f32 = @floatFromInt(st.len);
            if (best_s == null or sc > best_sc) {
                best_sc = sc;
                best_s = s;
            }
        }
        const s = best_s orelse return null;
        return self.makeMatch(s, best_sc);
    }

    /// N39 look up the stored slot index for `tag` (if currently cached in the LRU store).
    pub fn slotOfTag(self: *const Store, tag: u32) ?usize {
        return self.tag_map.get(tag);
    }

    /// N39 dequantize slot `slot`'s int8 doc embedding into `out[0..emb_dim]`. Returns `false` if unavailable.
    pub fn dequantSlotEmbed(self: *const Store, slot: usize, out: []f32) bool {
        const d = self.emb_dim;
        if (d == 0 or slot >= self.n or !self.emb_valid[slot] or out.len < d) return false;
        const sc = self.emb_scale[slot];
        const sq = self.emb_q[slot * d ..][0..d];
        for (0..d) |j| out[j] = @as(f32, @floatFromInt(sq[j])) * sc;
        return true;
    }

    /// N39 dequantize slot `slot`'s `mv_count[slot]` int8 chunk vectors into `out`. Returns count written.
    pub fn dequantSlotMultiVec(self: *const Store, slot: usize, out: []f32) usize {
        const d = self.mv_dim;
        const K = self.mv_k;
        if (d == 0 or K == 0 or slot >= self.n) return 0;
        const ks: usize = self.mv_count[slot];
        if (ks == 0 or out.len < ks * d) return 0;
        for (0..ks) |ki| {
            const sc = self.mv_scale[slot * K + ki];
            const dq = self.mv_q[(slot * K + ki) * d ..][0..d];
            const dst = out[ki * d ..][0..d];
            for (0..d) |j| dst[j] = @as(f32, @floatFromInt(dq[j])) * sc;
        }
        return ks;
    }

    /// N39 strictly causal, 100% tag-free Tier-3 semantic bridge for sleep-time consolidation
    /// when neither forward nor reverse literal title links exist (e.g., comparison pairs or
    /// surname/alias links across separated Wikipedia articles). Distinct canonical titles are
    /// always enforced.
    ///   Tier 3a: High-salience rare multi-entity IDF bridge (`>= 2.25` rare corpus-specific words)
    ///   Tier 3b: Strict Z-verified neural bridge (dual `mv_embed`+`embed` consensus, or sharp `z >= max(z_req, 5.0)` spike)
    pub fn querySemanticBridge(
        self: *const Store,
        frontier_data: []const u8,
        q_vec: ?[]const f32,
        q_mv: ?[]const f32,
        n_q_mv: usize,
        exclude_tags: []const u32,
        z_admit_req: f32,
    ) ?SlotMatch {
        if (self.n <= exclude_tags.len + 1) return null;
        // Tier 3a: Strict salient multi-entity IDF overlap (requires >= 2.25 rare words + distinct canonical title)
        if (self.queryEntityExcluding(frontier_data, "", exclude_tags, true)) |m| return m;

        // Tier 3b: High-precision Z-verified neural semantic bridge
        const dmv_opt: ?ScoreDetail = if (q_mv) |qm| self.scoreMultiVecDetailedExcluding(qm, n_q_mv, exclude_tags, true) else null;
        const demb_opt: ?ScoreDetail = if (q_vec) |qv| self.scoreEmbedDetailedExcluding(qv, exclude_tags, true) else null;
        const z_req: f32 = @max(z_admit_req, 5.0);
        if (dmv_opt != null and demb_opt != null and self.n >= 8) {
            const dmv = dmv_opt.?;
            const demb = demb_opt.?;
            if (dmv.slot == demb.slot and dmv.sim >= 0.45 and demb.sim >= 0.45 and dmv.z_score >= 4.0 and demb.z_score >= 4.0 and dmv.z_margin >= 1.25 and demb.z_margin >= 1.25) {
                return self.makeMatch(dmv.slot, 0.5 * (dmv.sim + demb.sim));
            }
        }
        if (dmv_opt) |dmv| {
            if (self.n >= 16 and dmv.sim >= 0.50 and dmv.z_score >= z_req and dmv.z_margin >= 1.75) {
                return self.makeMatch(dmv.slot, dmv.sim);
            }
        }
        if (demb_opt) |demb| {
            if (self.n >= 16 and demb.sim >= 0.50 and demb.z_score >= z_req and demb.z_margin >= 1.75) {
                return self.makeMatch(demb.slot, demb.sim);
            }
        }
        return null;
    }

    /// N36 strictly tag-free Hop-1 retrieval for multi-hop questions:
    /// literal 4-gram -> salient entity -> explicit stored-title mention -> Z-calibrated `mv_sem`.
    pub fn queryHop1(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) ?SlotMatch {
        if (self.queryContent(cue)) |m| return m;
        if (self.queryEntity(cue)) |m| return m;
        if (self.queryTitleMention(cue, q_vec, q_mv, n_q_mv, null)) |m| return m;
        return self.queryMvEntSem(cue, q_vec, q_mv, n_q_mv);
    }

    fn scoreEmbedDetailedExcluding(self: *const Store, q_vec: []const f32, exclude_tags: []const u32, skip_same_title: bool) ?ScoreDetail {
        const d = self.emb_dim;
        if (d == 0 or self.emb_count == 0 or q_vec.len != d) return null;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
        var mu_buf: [1024]f32 = undefined;
        var qc_buf: [1024]f32 = undefined;
        std.debug.assert(d <= mu_buf.len);
        const mu = mu_buf[0..d];
        const qc = qc_buf[0..d];
        var q_norm_sq: f64 = 0;
        for (0..d) |j| {
            const mj: f32 = if (self.emb_precentered) 0.0 else @floatCast(self.emb_sum[j] * inv_n);
            mu[j] = mj;
            const c = q_vec[j] - mj;
            qc[j] = c;
            q_norm_sq += @as(f64, c) * @as(f64, c);
        }
        if (q_norm_sq <= 1e-12) return null;
        const inv_qn: f64 = 1.0 / @sqrt(q_norm_sq);

        var best_slot: ?usize = null;
        var best_sim: f32 = -2.0;
        var second_sim: f32 = -2.0;
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        var valid_n: usize = 0;
        for (0..self.n) |s| {
            if (tagInSlice(self.tags[s], exclude_tags) or !self.emb_valid[s]) continue;
            if (skip_same_title and exclude_tags.len > 0) {
                if (extractSlotTitle(self.slotBody(s))) |st| {
                    if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                }
            }
            const sc: f32 = self.emb_scale[s];
            const sq = self.emb_q[s * d ..][0..d];
            var dot: f64 = 0;
            var s_norm_sq: f64 = 0;
            for (0..d) |j| {
                const vc = @as(f32, @floatFromInt(sq[j])) * sc - mu[j];
                dot += @as(f64, qc[j]) * @as(f64, vc);
                s_norm_sq += @as(f64, vc) * @as(f64, vc);
            }
            if (s_norm_sq <= 1e-12) continue;
            const cos: f32 = @floatCast(dot * inv_qn / @sqrt(s_norm_sq));
            const cf: f64 = cos;
            sum += cf;
            sumsq += cf * cf;
            valid_n += 1;
            if (cos > best_sim) {
                second_sim = best_sim;
                best_sim = cos;
                best_slot = s;
            } else if (cos > second_sim) {
                second_sim = cos;
            }
        }
        const s = best_slot orelse return null;
        return finalizeScoreDetail(s, best_sim, second_sim, valid_n, sum, sumsq);
    }

    fn scoreMultiVecDetailedExcluding(self: *const Store, q_vecs: []const f32, n_q: usize, exclude_tags: []const u32, skip_same_title: bool) ?ScoreDetail {
        const d = self.mv_dim;
        const K = self.mv_k;
        if (self.n == 0 or d == 0 or K == 0 or n_q == 0) return null;
        const nq = @min(n_q, 16);
        var q_norm: [16 * 1024]f32 = undefined;
        std.debug.assert(d <= 1024);
        var q_valid: usize = 0;
        for (0..nq) |i| {
            const src = q_vecs[i * d ..][0..d];
            var nsq: f64 = 0;
            for (src) |v| nsq += @as(f64, v) * @as(f64, v);
            if (nsq <= 1e-12) continue;
            const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
            const dst = q_norm[q_valid * d ..][0..d];
            for (0..d) |j| dst[j] = src[j] * inv_n;
            q_valid += 1;
        }
        if (q_valid == 0) return null;

        var best_slot: ?usize = null;
        var best_sim: f32 = -2.0;
        var second_sim: f32 = -2.0;
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        var valid_n: usize = 0;
        const inv_q: f32 = 1.0 / @as(f32, @floatFromInt(q_valid));
        for (0..self.n) |s| {
            if (tagInSlice(self.tags[s], exclude_tags)) continue;
            if (skip_same_title and exclude_tags.len > 0) {
                if (extractSlotTitle(self.slotBody(s))) |st| {
                    if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                }
            }
            const ks: usize = self.mv_count[s];
            if (ks == 0) continue;
            var sum_max: f32 = 0;
            for (0..q_valid) |qi| {
                const qv = q_norm[qi * d ..][0..d];
                var mx: f32 = -2.0;
                for (0..ks) |kj| {
                    const sc = self.mv_scale[s * K + kj];
                    if (sc <= 0.0) continue;
                    const dq = self.mv_q[(s * K + kj) * d ..][0..d];
                    var dot: f32 = 0;
                    for (0..d) |j| dot += qv[j] * @as(f32, @floatFromInt(dq[j]));
                    dot *= sc;
                    if (dot > mx) mx = dot;
                }
                if (mx > -1.5) sum_max += mx;
            }
            const sim = sum_max * inv_q;
            const sf: f64 = sim;
            sum += sf;
            sumsq += sf * sf;
            valid_n += 1;
            if (sim > best_sim) {
                second_sim = best_sim;
                best_sim = sim;
                best_slot = s;
            } else if (sim > second_sim) {
                second_sim = sim;
            }
        }
        const s = best_slot orelse return null;
        return finalizeScoreDetail(s, best_sim, second_sim, valid_n, sum, sumsq);
    }

    fn queryEntityExcluding(self: *const Store, cue: []const u8, q_body: []const u8, exclude_tags: []const u32, adaptive_strict: bool) ?SlotMatch {
        if (self.n < 2 or cue.len < ws.tag_len + 5) return null;
        const body = cue[ws.tag_len..];
        var qw_h: [48]u32 = undefined;
        var qw_w: [48]f32 = undefined;
        var q_n: usize = 0;
        const max_df: u32 = if (self.n >= 20) @max(@as(u32, 3), @as(u32, @intCast(self.n / 20))) else @as(u32, @intCast(self.n));
        const n_docs_f: f64 = @floatFromInt(self.n + 2);
        var i: usize = 0;
        while (i < body.len and q_n < qw_h.len) {
            while (i < body.len and !isAsciiAlpha(body[i])) : (i += 1) {}
            const st = i;
            while (i < body.len and isAsciiAlpha(body[i])) : (i += 1) {}
            const len = i - st;
            if (len < 5 or len > 48) continue;
            const h = hashWordLower(body[st..i]);
            const df = self.word_df.get(h) orelse continue;
            if (df == 0 or df > max_df) continue;
            var dup = false;
            for (qw_h[0..q_n]) |prev| {
                if (prev == h) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const idf: f32 = @floatCast(@log(n_docs_f / @as(f64, @floatFromInt(df + 1))));
            const lbonus: f32 = 1.0 + 0.02 * @as(f32, @floatFromInt(@min(len - 5, 7)));
            qw_h[q_n] = h;
            qw_w[q_n] = idf * lbonus;
            q_n += 1;
        }
        if (q_n == 0) return null;

        const single_rare: f32 = @floatCast(@log(n_docs_f / 2.0));
        const base_thresh: f32 = self.min_ent_strong * single_rare;
        const strict_thresh: f32 = @max(base_thresh, 2.25 * single_rare);
        var best_slot: ?usize = null;
        var best_sc: f32 = base_thresh;
        for (0..self.n) |s| {
            if (tagInSlice(self.tags[s], exclude_tags)) continue;
            const sb = self.slotBody(s);
            if (adaptive_strict and exclude_tags.len > 0) {
                if (extractSlotTitle(sb)) |st| {
                    if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                }
            }
            const wl: usize = self.word_lens[s];
            if (wl == 0) continue;
            const sw = self.words[s][0..wl];
            var sc: f32 = 0;
            for (0..q_n) |k| {
                for (sw) |wh| {
                    if (wh == qw_h[k]) {
                        sc += qw_w[k];
                        break;
                    }
                }
            }
            if (sc >= base_thresh) {
                const q_ov = questionWordOverlap(q_body, sb);
                if (adaptive_strict and sc < strict_thresh and q_ov < 1.0) continue;
                const sc_aug = sc + 0.15 * single_rare * q_ov;
                if (best_slot == null or sc_aug > best_sc) {
                    best_sc = sc_aug;
                    best_slot = s;
                }
            }
        }
        const s = best_slot orelse return null;
        return self.makeMatch(s, best_sc / @max(@as(f32, 1e-4), single_rare));
    }

    /// N37 generalized strictly causal, 100% tag-free iterative bridge retrieval for hop `k >= 2`
    /// (excluding all previously visited tags in `exclude_tags`):
    ///   Tier 1a: Forward bridge — `frontier_data` mentions `Title(s)` (disambiguated by `Q` lexical + neural score)
    ///   Tier 1b: Comparison bridge — `q_cue` mentions another distinct `Title(s)`
    ///   Tier 1c: Reverse bridge — `slot(s)` mentions `Title(frontier)` (Hop 2 only when `adaptive_strict`)
    ///   Tier 2 : Salient multi-entity IDF bridge from `frontier_data` (Hop 2 only when `adaptive_strict`)
    ///   Tier 3 : Z-calibrated neural bridge (`h_vec` / `h_mv` over `[frontier + Q]`; Hop 2 only + high-confidence when `adaptive_strict`)
    pub fn queryHopNext(
        self: *const Store,
        frontier_data: []const u8,
        q_cue: []const u8,
        q_vec: ?[]const f32,
        q_mv: ?[]const f32,
        n_q_mv: usize,
        h_vec: ?[]const f32,
        h_mv: ?[]const f32,
        n_h_mv: usize,
        exclude_tags: []const u32,
        adaptive_strict: bool,
    ) ?SlotMatch {
        if (self.n <= exclude_tags.len) return null;
        const e1_body = if (frontier_data.len > ws.tag_len) frontier_data[ws.tag_len..] else frontier_data[0..0];
        const q_body = if (q_cue.len > ws.tag_len) q_cue[ws.tag_len..] else q_cue[0..0];
        const e1_title = extractSlotTitle(e1_body);
        const min_fwd_len: usize = if (adaptive_strict) 5 else 4;

        // Tier 1a: Strict Forward Bridge (`e1_body` contains `Title(s)`, `s` not visited)
        {
            var best_s: ?usize = null;
            var best_sc: f32 = -1e9;
            for (0..self.n) |s| {
                if (tagInSlice(self.tags[s], exclude_tags)) continue;
                const sb = self.slotBody(s);
                const st = extractSlotTitle(sb) orelse continue;
                if (st.len < min_fwd_len) continue;
                if (e1_title) |et| {
                    if (asciiEqIgnoreCase(et, st)) continue;
                }
                if (exclude_tags.len > 0 and self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                if (!containsTitleBoundary(e1_body, st)) continue;
                const len_b: f32 = @min(@as(f32, @floatFromInt(st.len)), 40.0) * 0.02;
                const q_lex: f32 = questionWordOverlap(q_body, sb) * 0.35;
                const q_emb: f32 = if (q_vec) |qv| (self.evalEmbedAtSlot(qv, s) orelse 0.0) else 0.0;
                const q_mvs: f32 = if (q_mv) |qm| (self.evalMultiVecAtSlot(qm, n_q_mv, s) orelse 0.0) else 0.0;
                const sc: f32 = 1.0 + len_b + q_lex + 1.5 * q_emb + 1.5 * q_mvs;
                if (best_s == null or sc > best_sc) {
                    best_sc = sc;
                    best_s = s;
                }
            }
            if (best_s) |s| return self.makeMatch(s, best_sc);
        }

        // Tier 1b: Comparison Bridge (`q_cue` mentions another stored title distinct from `exclude_tags`)
        if (self.queryTitleMentionEx(q_cue, q_vec, q_mv, n_q_mv, exclude_tags)) |m| return m;

        // Under adaptive stopping on Hop 3+ (`exclude_tags.len >= 2`), stop cleanly unless an explicit
        // structural Forward or Comparison title bridge exists (prevents hub reverse-chaining & noise!).
        if (adaptive_strict and exclude_tags.len >= 2) return null;

        // Tier 1c: Reverse Bridge (`slotBody(s)` mentions `Title(frontier)`)
        if (e1_title) |et| {
            if (et.len >= 5) {
                var best_s: ?usize = null;
                var best_sc: f32 = -1e9;
                for (0..self.n) |s| {
                    if (tagInSlice(self.tags[s], exclude_tags)) continue;
                    const sb = self.slotBody(s);
                    if (extractSlotTitle(sb)) |st| {
                        if (asciiEqIgnoreCase(et, st)) continue;
                        if (exclude_tags.len > 0 and self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                    }
                    if (!containsTitleBoundary(sb, et)) continue;
                    const q_ov: f32 = questionWordOverlap(q_body, sb);
                    const q_emb: f32 = if (q_vec) |qv| (self.evalEmbedAtSlot(qv, s) orelse 0.0) else 0.0;
                    const q_mvs: f32 = if (q_mv) |qm| (self.evalMultiVecAtSlot(qm, n_q_mv, s) orelse 0.0) else 0.0;
                    if (adaptive_strict and q_ov < 1.0 and q_emb < 0.30 and q_mvs < 0.45) continue;
                    const sc: f32 = 1.0 + q_ov * 0.35 + 1.5 * q_emb + 1.5 * q_mvs;
                    if (best_s == null or sc > best_sc) {
                        best_sc = sc;
                        best_s = s;
                    }
                }
                if (best_s) |s| return self.makeMatch(s, best_sc);
            }
        }

        // Tier 2: Salient multi-entity IDF bridge from `frontier_data`
        if (self.queryEntityExcluding(frontier_data, q_body, exclude_tags, adaptive_strict)) |m| return m;

        // Tier 3: Z-calibrated neural bridge (`[frontier + Q]` embeddings)
        const dmv_opt: ?ScoreDetail = if (h_mv) |qm| self.scoreMultiVecDetailedExcluding(qm, n_h_mv, exclude_tags, adaptive_strict) else null;
        const demb_opt: ?ScoreDetail = if (h_vec) |qv| self.scoreEmbedDetailedExcluding(qv, exclude_tags, adaptive_strict) else null;
        if (adaptive_strict) {
            const z_req: f32 = @max(self.z_admit, 4.5);
            if (dmv_opt != null and demb_opt != null and self.n >= 8) {
                const dmv = dmv_opt.?;
                const demb = demb_opt.?;
                if (dmv.slot == demb.slot and dmv.sim >= 0.40 and demb.sim >= 0.40 and dmv.z_score >= 3.5 and demb.z_score >= 3.5 and (dmv.z_score + demb.z_score) >= 8.0 and dmv.z_margin >= 0.90 and demb.z_margin >= 0.90) {
                    return self.makeMatch(dmv.slot, 0.5 * (dmv.sim + demb.sim));
                }
            }
            if (dmv_opt) |dmv| {
                if (self.n >= 16 and dmv.sim >= 0.45 and dmv.z_score >= z_req and dmv.z_margin >= 1.50) {
                    return self.makeMatch(dmv.slot, dmv.sim);
                }
            }
            if (demb_opt) |demb| {
                if (self.n >= 16 and demb.sim >= 0.45 and demb.z_score >= z_req and demb.z_margin >= 1.50) {
                    return self.makeMatch(demb.slot, demb.sim);
                }
            }
            return null;
        }

        const z_admit_on = (self.z_admit > 0.0 and self.n >= 16);
        const mv_pass = if (dmv_opt) |dmv|
            ((dmv.sim >= self.min_mv_sim and (self.n < 3 or (dmv.sim - dmv.second_sim) >= self.min_mv_margin)) or
                (z_admit_on and dmv.sim >= 0.35 and dmv.z_score >= self.z_admit and dmv.z_margin >= 1.25))
        else
            false;
        const emb_pass = if (demb_opt) |demb|
            (demb.sim >= self.min_embed_sim or
                (z_admit_on and demb.sim >= 0.35 and demb.z_score >= self.z_admit and demb.z_margin >= 1.25))
        else
            false;
        if (mv_pass and emb_pass) {
            const dmv = dmv_opt.?;
            const demb = demb_opt.?;
            if (dmv.slot == demb.slot) return self.makeMatch(dmv.slot, dmv.sim);
            const sim_emb_at_mv = self.evalEmbedAtSlot(h_vec.?, dmv.slot) orelse demb.bg_mean;
            const sim_mv_at_emb = self.evalMultiVecAtSlot(h_mv.?, n_h_mv, demb.slot) orelse dmv.bg_mean;
            const z_emb_at_mv = std.math.clamp((sim_emb_at_mv - demb.bg_mean) / demb.bg_std, -2.0, 12.0);
            const z_mv_at_emb = std.math.clamp((sim_mv_at_emb - dmv.bg_mean) / dmv.bg_std, -2.0, 12.0);
            if (demb.z_score + 0.25 * demb.z_margin + z_mv_at_emb > dmv.z_score + 0.25 * dmv.z_margin + z_emb_at_mv) {
                return self.makeMatch(demb.slot, demb.sim);
            }
            return self.makeMatch(dmv.slot, dmv.sim);
        }
        if (mv_pass) return self.makeMatch(dmv_opt.?.slot, dmv_opt.?.sim);
        if (emb_pass) return self.makeMatch(demb_opt.?.slot, demb_opt.?.sim);
        if (dmv_opt != null and demb_opt != null and self.n >= 8) {
            const dmv = dmv_opt.?;
            const demb = demb_opt.?;
            if (dmv.slot == demb.slot and dmv.sim >= 0.35 and demb.sim >= 0.35 and dmv.z_score >= 3.2 and demb.z_score >= 3.2 and (dmv.z_score + demb.z_score) >= 7.5 and dmv.z_margin >= 0.75 and demb.z_margin >= 0.75) {
                return self.makeMatch(dmv.slot, 0.5 * (dmv.sim + demb.sim));
            }
        }
        return null;
    }

    /// N36 strictly causal, 100% tag-free Hop-2 bridge retrieval (compatibility wrapper around `queryHopNext`).
    pub fn queryHop2(
        self: *const Store,
        e1_data: []const u8,
        q_cue: []const u8,
        q_vec: ?[]const f32,
        q_mv: ?[]const f32,
        n_q_mv: usize,
        h2_vec: ?[]const f32,
        h2_mv: ?[]const f32,
        n_h2_mv: usize,
        exclude_tag: u32,
    ) ?SlotMatch {
        const excl = [_]u32{exclude_tag};
        return self.queryHopNext(e1_data, q_cue, q_vec, q_mv, n_q_mv, h2_vec, h2_mv, n_h2_mv, &excl, false);
    }

    pub fn slotBody(self: *const Store, s: usize) []const u8 {
        const sl = self.slotSlice(s);
        return if (sl.len > ws.tag_len) sl[ws.tag_len..] else sl[0..0];
    }

    /// Conservative persistent storage cost (bytes): raw episode payload + index metadata + int8 embeddings.
    pub fn storedBytes(self: *const Store) usize {
        if (self.cap == 0) return 0;
        const meta: usize = switch (self.key_mode) {
            .tag => 4,
            .content => 32,
            .tag_or_content => 36,
            .embed => self.emb_dim + 4,
            .sem_lex => 32 + self.emb_dim + 4,
            .ent_sem => 32 + self.emb_dim + 4 + max_slot_words * @sizeOf(u32),
            .mv_sem => 32 + self.emb_dim + 4 + max_slot_words * @sizeOf(u32) + self.mv_k * (self.mv_dim + 4),
            .mv_embed => self.mv_k * (self.mv_dim + 4),
        };
        const extra_emb: usize = if ((self.key_mode == .tag or self.key_mode == .content or self.key_mode == .tag_or_content) and self.emb_dim > 0) self.emb_dim + 4 else 0;
        const extra_mv: usize = if (self.key_mode != .mv_sem and self.key_mode != .mv_embed and self.mv_k > 0) self.mv_k * (self.mv_dim + 4) else 0;
        return self.cap * (self.epi_bytes + meta + extra_emb + extra_mv);
    }

    fn slotHasWord(self: *const Store, slot: usize, h: u32) bool {
        const wl: usize = self.word_lens[slot];
        for (self.words[slot][0..wl]) |w| {
            if (w == h) return true;
        }
        return false;
    }

    fn appendSlotWord(self: *Store, slot: usize, h: u32) !void {
        const wl: usize = self.word_lens[slot];
        if (wl >= max_slot_words or self.slotHasWord(slot, h)) return;
        self.words[slot][wl] = h;
        self.word_lens[slot] = @intCast(wl + 1);
        const gop = try self.word_df.getOrPut(h);
        if (!gop.found_existing) gop.value_ptr.* = 1 else gop.value_ptr.* += 1;
    }

    /// Extract salient words from a document body into `slot` (intro: first 16 words len >= 5;
    /// later seen docs of the same world: up to remaining capacity of rare, capitalized or repeated words len >= 6).
    fn indexSlotWords(self: *Store, slot: usize, body: []const u8, is_intro: bool) !void {
        const cap_target: usize = if (is_intro) @min(@as(usize, 18), max_slot_words) else max_slot_words;
        if (self.word_lens[slot] >= cap_target or body.len < 5) return;
        if (is_intro) {
            var i: usize = 0;
            while (i < body.len and self.word_lens[slot] < cap_target) {
                while (i < body.len and !isAsciiAlpha(body[i])) : (i += 1) {}
                const st = i;
                while (i < body.len and isAsciiAlpha(body[i])) : (i += 1) {}
                const len = i - st;
                if (len >= 5 and len <= 48) {
                    try self.appendSlotWord(slot, hashWordLower(body[st..i]));
                }
            }
            return;
        }
        // Later doc of an already-stored world: harvest rare proper nouns / recurring entities (len >= 6, df <= 1).
        // N33: ALSO track true document frequency of already-indexed words seen across later docs so
        // shared template boilerplate ("Question", "Answer", "Summary") does NOT freeze at df == 2 on
        // the first two worlds and hijack queryEntity across the entire stream!
        const Cand = struct { h: u32, count: u16, bonus: u8 };
        var cands: [64]Cand = undefined;
        var n_c: usize = 0;
        var seen_df: [96]u32 = undefined;
        var n_seen_df: usize = 0;
        var i: usize = 0;
        while (i < body.len) {
            while (i < body.len and !isAsciiAlpha(body[i])) : (i += 1) {}
            const st = i;
            while (i < body.len and isAsciiAlpha(body[i])) : (i += 1) {}
            const len = i - st;
            if (len < 5 or len > 48) continue;
            const h = hashWordLower(body[st..i]);
            if (self.slotHasWord(slot, h)) continue;
            if (self.word_df.getPtr(h)) |cnt| {
                if (cnt.* > 1) {
                    // Increment true DF once per later doc so common later-doc words exceed max_df
                    var already = false;
                    for (seen_df[0..n_seen_df]) |sh| {
                        if (sh == h) {
                            already = true;
                            break;
                        }
                    }
                    if (!already and n_seen_df < seen_df.len) {
                        seen_df[n_seen_df] = h;
                        n_seen_df += 1;
                        cnt.* +|= 1;
                    }
                    continue;
                }
            }
            if (len < 6) continue;
            const cap_b: u8 = if (isAsciiUpper(body[st])) 1 else 0;
            var found = false;
            for (cands[0..n_c]) |*c| {
                if (c.h == h) {
                    c.count +|= 1;
                    c.bonus |= cap_b;
                    found = true;
                    break;
                }
            }
            if (!found and n_c < cands.len) {
                cands[n_c] = .{ .h = h, .count = 1, .bonus = cap_b };
                n_c += 1;
            }
        }
        // First add repeated or capitalized entities (highest world-specificity)
        for (cands[0..n_c]) |c| {
            if (self.word_lens[slot] >= cap_target) break;
            if (c.count >= 2 or c.bonus != 0) try self.appendSlotWord(slot, c.h);
        }
    }

    fn slotSlice(self: *const Store, s: usize) []const u8 {
        return self.data_buf[s * self.epi_bytes ..][0..self.lens[s]];
    }

    fn writeSlot(self: *Store, slot: usize, is_occupied: bool, doc: []const u8, tag: u32) !void {
        if (is_occupied) {
            if (self.emb_dim > 0 and self.emb_valid[slot]) {
                const d = self.emb_dim;
                const old_sc: f64 = self.emb_scale[slot];
                const old_q = self.emb_q[slot * d ..][0..d];
                for (0..d) |j| self.emb_sum[j] -= @as(f64, @floatFromInt(old_q[j])) * old_sc;
                self.emb_count -= 1;
                self.emb_valid[slot] = false;
            }
            // Decrement DF of evicted slot's 4-grams and salient words, and remove stale tag_map entry.
            for (self.grams[slot]) |g| {
                if (self.gram_df.getPtr(g)) |cnt| {
                    if (cnt.* <= 1) _ = self.gram_df.remove(g) else cnt.* -= 1;
                }
            }
            if (self.grams[slot].len > 0) self.gpa.free(self.grams[slot]);
            self.grams[slot] = &.{};
            const old_wl: usize = self.word_lens[slot];
            for (self.words[slot][0..old_wl]) |wh| {
                if (self.word_df.getPtr(wh)) |cnt| {
                    if (cnt.* <= 1) _ = self.word_df.remove(wh) else cnt.* -= 1;
                }
            }
            self.word_lens[slot] = 0;
            if (self.tag_map.get(self.tags[slot])) |cur_s| {
                if (cur_s == slot) _ = self.tag_map.remove(self.tags[slot]);
            }
        }
        const copy_len = @min(doc.len, self.epi_bytes);
        const dst = self.data_buf[slot * self.epi_bytes ..][0..copy_len];
        @memcpy(dst, doc[0..copy_len]);
        self.tags[slot] = tag;
        self.lens[slot] = @intCast(copy_len);
        self.used[slot] = self.clock;
        self.gen_counter += 1;
        self.gens[slot] = self.gen_counter;
        try self.tag_map.put(tag, slot);

        const body = if (copy_len > ws.tag_len) dst[ws.tag_len..copy_len] else dst[0..0];
        const gs = try extractSortedGrams(self.gpa, body, &self.blooms[slot]);
        self.grams[slot] = gs;
        for (gs) |g| {
            const gop = try self.gram_df.getOrPut(g);
            if (!gop.found_existing) gop.value_ptr.* = 1 else gop.value_ptr.* += 1;
        }
        try self.indexSlotWords(slot, body, true);
    }

    /// Insert a stream document strictly AFTER prequential scoring.
    pub fn add(self: *Store, doc: []const u8, tag: u32, is_intro: bool) !void {
        if (self.cap == 0) return;
        self.clock += 1;
        switch (self.policy) {
            .fifo => {
                const slot = self.next;
                const occ = self.n == self.cap;
                self.next = (self.next + 1) % self.cap;
                if (!occ) self.n += 1;
                try self.writeSlot(slot, occ, doc, tag);
            },
            .intros => {
                if (self.tag_map.get(tag)) |existing| {
                    self.used[existing] = self.clock;
                    if (!is_intro) {
                        if (doc.len > ws.tag_len) try self.indexSlotWords(existing, doc[ws.tag_len..], false);
                        return;
                    }
                    try self.writeSlot(existing, true, doc, tag);
                    return;
                }
                if (!is_intro) return;
                if (self.n < self.cap) {
                    const slot = self.n;
                    self.n += 1;
                    try self.writeSlot(slot, false, doc, tag);
                } else {
                    var lru: usize = 0;
                    for (1..self.n) |s| {
                        if (self.used[s] < self.used[lru]) lru = s;
                    }
                    try self.writeSlot(lru, true, doc, tag);
                }
            },
        }
    }

    /// O(1) exact tag lookup (causal from byte 8).
    pub fn queryTag(self: *const Store, tag: u32) ?SlotMatch {
        const s = self.tag_map.get(tag) orelse return null;
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = 1.0 };
    }

    /// Strictly tag-free content-addressable lookup over `cue[ws.tag_len..]` using online IDF-weighted 4-grams.
    pub fn queryContent(self: *const Store, cue: []const u8) ?SlotMatch {
        if (self.n == 0 or cue.len < ws.tag_len + 4) return null;
        const body = cue[ws.tag_len..];
        var q_grams: [128]u32 = undefined;
        var q_n: usize = 0;
        for (0..body.len - 3) |i| {
            if (q_n >= q_grams.len) break;
            if (pack4Lower(body[i..][0..4])) |g| {
                q_grams[q_n] = g;
                q_n += 1;
            }
        }
        if (q_n == 0) return null;
        std.sort.pdq(u32, q_grams[0..q_n], {}, std.sort.asc(u32));
        var u_n: usize = 0;
        for (q_grams[0..q_n]) |g| {
            if (u_n == 0 or q_grams[u_n - 1] != g) {
                q_grams[u_n] = g;
                u_n += 1;
            }
        }
        var q_w: [128]f32 = undefined;
        const n_docs_f: f64 = @floatFromInt(self.n + 2);
        // N33: exclude high-DF template boilerplate 4-grams (> 25% of stored docs when n >= 20)
        // so shared headers ("Title: ", "Official Directory") cannot trigger false positives.
        const max_gram_df: u32 = if (self.n >= 20) @max(@as(u32, 4), @as(u32, @intCast(self.n / 4))) else @as(u32, @intCast(self.n + 1));
        var total_w: f32 = 0;
        for (0..u_n) |k| {
            const raw_df: u32 = self.gram_df.get(q_grams[k]) orelse 0;
            if (raw_df > max_gram_df) {
                q_w[k] = 0.0;
                continue;
            }
            const df: f64 = @floatFromInt(raw_df + 1);
            const w: f32 = @floatCast(@log(n_docs_f / df));
            q_w[k] = w;
            total_w += w;
        }
        if (total_w <= 1e-6) return null;

        var best_slot: ?usize = null;
        var best_w: f32 = self.min_sim * total_w;
        for (0..self.n) |s| {
            const bl = &self.blooms[s];
            var ub: f32 = 0;
            for (0..u_n) |k| {
                if (bloomHas(bl, q_grams[k])) ub += q_w[k];
            }
            if (ub < best_w) continue;
            const sg = self.grams[s];
            var matched: f32 = 0;
            for (0..u_n) |k| {
                if (bloomHas(bl, q_grams[k]) and containsSorted(sg, q_grams[k])) {
                    matched += q_w[k];
                }
            }
            if (matched >= best_w and (best_slot == null or matched > best_w)) {
                best_w = matched;
                best_slot = s;
            }
        }
        const s = best_slot orelse return null;
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = best_w / total_w };
    }

    /// Strictly tag-free neural chunk-embedding lookup using online mean-centered cosine similarity.
    pub fn queryEmbed(self: *const Store, q_vec: []const f32, thresh_override: ?f32) ?SlotMatch {
        const d = self.emb_dim;
        if (d == 0 or self.emb_count == 0 or q_vec.len != d) return null;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
        var mu_buf: [1024]f32 = undefined;
        var qc_buf: [1024]f32 = undefined;
        std.debug.assert(d <= mu_buf.len);
        const mu = mu_buf[0..d];
        const qc = qc_buf[0..d];
        var q_norm_sq: f64 = 0;
        for (0..d) |j| {
            const mj: f32 = if (self.emb_precentered) 0.0 else @floatCast(self.emb_sum[j] * inv_n);
            mu[j] = mj;
            const c = q_vec[j] - mj;
            qc[j] = c;
            q_norm_sq += @as(f64, c) * @as(f64, c);
        }
        if (q_norm_sq <= 1e-12) return null;
        const inv_qn: f64 = 1.0 / @sqrt(q_norm_sq);

        const thresh: f32 = thresh_override orelse self.min_embed_sim;
        var best_slot: ?usize = null;
        var best_sim: f32 = thresh;
        for (0..self.n) |s| {
            if (!self.emb_valid[s]) continue;
            const sc: f32 = self.emb_scale[s];
            const sq = self.emb_q[s * d ..][0..d];
            var dot: f64 = 0;
            var s_norm_sq: f64 = 0;
            for (0..d) |j| {
                const vc = @as(f32, @floatFromInt(sq[j])) * sc - mu[j];
                dot += @as(f64, qc[j]) * @as(f64, vc);
                s_norm_sq += @as(f64, vc) * @as(f64, vc);
            }
            if (s_norm_sq <= 1e-12) continue;
            const cos: f32 = @floatCast(dot * inv_qn / @sqrt(s_norm_sq));
            if (cos >= best_sim and (best_slot == null or cos > best_sim)) {
                best_sim = cos;
                best_slot = s;
            }
        }
        const s = best_slot orelse return null;
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = best_sim };
    }

    /// Strictly tag-free fused lexical 4-gram + centered-cosine neural embedding lookup.
    pub fn querySemLex(self: *const Store, cue: []const u8, q_vec: ?[]const f32) ?SlotMatch {
        if (self.n == 0) return null;
        const d = self.emb_dim;
        const has_emb = (d > 0 and self.emb_count > 0 and q_vec != null and q_vec.?.len == d);
        if (!has_emb) return self.queryContent(cue);

        // Prepare query 4-grams + IDF weights
        var q_grams: [128]u32 = undefined;
        var q_w: [128]f32 = undefined;
        var u_n: usize = 0;
        var total_w: f32 = 0;
        if (cue.len >= ws.tag_len + 4) {
            const body = cue[ws.tag_len..];
            var q_n: usize = 0;
            for (0..body.len - 3) |i| {
                if (q_n >= q_grams.len) break;
                if (pack4Lower(body[i..][0..4])) |g| {
                    q_grams[q_n] = g;
                    q_n += 1;
                }
            }
            if (q_n > 0) {
                std.sort.pdq(u32, q_grams[0..q_n], {}, std.sort.asc(u32));
                for (q_grams[0..q_n]) |g| {
                    if (u_n == 0 or q_grams[u_n - 1] != g) {
                        q_grams[u_n] = g;
                        u_n += 1;
                    }
                }
                const n_docs_f: f64 = @floatFromInt(self.n + 2);
                for (0..u_n) |k| {
                    const df: f64 = @floatFromInt((self.gram_df.get(q_grams[k]) orelse 0) + 1);
                    const w: f32 = @floatCast(@log(n_docs_f / df));
                    q_w[k] = w;
                    total_w += w;
                }
            }
        }

        // Prepare query embedding (mean-centered for raw LM embeddings; unit-norm direct for trained keyer)
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
        var mu_buf: [1024]f32 = undefined;
        var qc_buf: [1024]f32 = undefined;
        const mu = mu_buf[0..d];
        const qc = qc_buf[0..d];
        var q_norm_sq: f64 = 0;
        const qv = q_vec.?;
        for (0..d) |j| {
            const mj: f32 = if (self.emb_precentered) 0.0 else @floatCast(self.emb_sum[j] * inv_n);
            mu[j] = mj;
            const c = qv[j] - mj;
            qc[j] = c;
            q_norm_sq += @as(f64, c) * @as(f64, c);
        }
        const inv_qn: f64 = if (q_norm_sq > 1e-12) 1.0 / @sqrt(q_norm_sq) else 0.0;

        var best_slot: ?usize = null;
        var best_score: f32 = 0.0;
        for (0..self.n) |s| {
            var lex_sim: f32 = 0.0;
            if (u_n > 0 and total_w > 1e-6) {
                const bl = &self.blooms[s];
                const sg = self.grams[s];
                var matched: f32 = 0;
                for (0..u_n) |k| {
                    if (bloomHas(bl, q_grams[k]) and containsSorted(sg, q_grams[k])) matched += q_w[k];
                }
                lex_sim = matched / total_w;
            }
            var cos_pos: f32 = 0.0;
            if (self.emb_valid[s] and inv_qn > 0.0) {
                const sc: f32 = self.emb_scale[s];
                const sq = self.emb_q[s * d ..][0..d];
                var dot: f64 = 0;
                var s_norm_sq: f64 = 0;
                for (0..d) |j| {
                    const vc = @as(f32, @floatFromInt(sq[j])) * sc - mu[j];
                    dot += @as(f64, qc[j]) * @as(f64, vc);
                    s_norm_sq += @as(f64, vc) * @as(f64, vc);
                }
                if (s_norm_sq > 1e-12) {
                    const cos: f32 = @floatCast(dot * inv_qn / @sqrt(s_norm_sq));
                    if (cos > 0.0) cos_pos = cos;
                }
            }
            const passes = if (self.emb_precentered)
                (lex_sim >= self.min_sim) or (cos_pos >= self.min_embed_sim)
            else
                (lex_sim >= self.min_sim) or (cos_pos >= self.min_embed_sim + 0.05) or (0.60 * lex_sim + 0.40 * cos_pos >= 0.30);
            const score: f32 = if (self.emb_precentered)
                (if (lex_sim >= self.min_sim) 1.0 + lex_sim + 0.25 * cos_pos else cos_pos)
            else
                0.60 * lex_sim + 0.40 * cos_pos;
            if (passes and (best_slot == null or score > best_score)) {
                best_score = score;
                best_slot = s;
            }
        }
        const s = best_slot orelse return null;
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = best_score };
    }

    /// N23 strictly tag-free salient-entity inverted-index lookup over rare words (`len >= 5`, `df <= max(3, N/20)`).
    pub fn queryEntity(self: *const Store, cue: []const u8) ?SlotMatch {
        if (self.n == 0 or cue.len < ws.tag_len + 5) return null;
        const body = cue[ws.tag_len..];
        var qw_h: [48]u32 = undefined;
        var qw_w: [48]f32 = undefined;
        var q_n: usize = 0;
        const max_df: u32 = if (self.n >= 20) @max(@as(u32, 3), @as(u32, @intCast(self.n / 20))) else @as(u32, @intCast(self.n));
        const n_docs_f: f64 = @floatFromInt(self.n + 2);
        var i: usize = 0;
        while (i < body.len and q_n < qw_h.len) {
            while (i < body.len and !isAsciiAlpha(body[i])) : (i += 1) {}
            const st = i;
            while (i < body.len and isAsciiAlpha(body[i])) : (i += 1) {}
            const len = i - st;
            if (len < 5 or len > 48) continue;
            const h = hashWordLower(body[st..i]);
            const df = self.word_df.get(h) orelse continue;
            if (df == 0 or df > max_df) continue;
            var dup = false;
            for (qw_h[0..q_n]) |prev| {
                if (prev == h) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const idf: f32 = @floatCast(@log(n_docs_f / @as(f64, @floatFromInt(df + 1))));
            const lbonus: f32 = 1.0 + 0.02 * @as(f32, @floatFromInt(@min(len - 5, 7)));
            qw_h[q_n] = h;
            qw_w[q_n] = idf * lbonus;
            q_n += 1;
        }
        if (q_n == 0) return null;

        const single_rare: f32 = @floatCast(@log(n_docs_f / 2.0));
        const thresh: f32 = self.min_ent_strong * single_rare;
        var best_slot: ?usize = null;
        var best_sc: f32 = thresh;
        for (0..self.n) |s| {
            const wl: usize = self.word_lens[s];
            if (wl == 0) continue;
            const sw = self.words[s][0..wl];
            var sc: f32 = 0;
            for (0..q_n) |k| {
                for (sw) |wh| {
                    if (wh == qw_h[k]) {
                        sc += qw_w[k];
                        break;
                    }
                }
            }
            if (sc >= best_sc and (best_slot == null or sc > best_sc)) {
                best_sc = sc;
                best_slot = s;
            }
        }
        const s = best_slot orelse return null;
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = best_sc / @max(@as(f32, 1e-4), single_rare) };
    }

    /// N23/N24 strictly tag-free 4-tier fusion:
    ///   1. Literal 4-gram overlap (`lex_sim >= min_sim`)
    ///   2. Strong multi-entity match (`ent_norm >= min_ent_strong`, default 1.75 -> >= 2 rare entities)
    ///   3. Entity × Neural cross-corroboration (`ent_norm >= 0.85` AND `cos_lo_hi >= min_ent_cos`, default 0.35)
    ///   4. Pure `lo_hi` contrastive neural fallback (`cos_lo_hi >= min_embed_sim`)
    pub fn queryEntSem(self: *const Store, cue: []const u8, q_vec: ?[]const f32) ?SlotMatch {
        if (self.n == 0) return null;
        // Tier 1: literal 4-gram match
        if (self.queryContent(cue)) |m_lit| return m_lit;

        // Extract rare query words
        var qw_h: [48]u32 = undefined;
        var qw_w: [48]f32 = undefined;
        var q_n: usize = 0;
        const max_df: u32 = if (self.n >= 20) @max(@as(u32, 3), @as(u32, @intCast(self.n / 20))) else @as(u32, @intCast(self.n));
        const n_docs_f: f64 = @floatFromInt(self.n + 2);
        const single_rare: f32 = @floatCast(@log(n_docs_f / 2.0));
        if (cue.len >= ws.tag_len + 5) {
            const body = cue[ws.tag_len..];
            var i: usize = 0;
            while (i < body.len and q_n < qw_h.len) {
                while (i < body.len and !isAsciiAlpha(body[i])) : (i += 1) {}
                const st = i;
                while (i < body.len and isAsciiAlpha(body[i])) : (i += 1) {}
                const len = i - st;
                if (len < 5 or len > 48) continue;
                const h = hashWordLower(body[st..i]);
                const df = self.word_df.get(h) orelse continue;
                if (df == 0 or df > max_df) continue;
                var dup = false;
                for (qw_h[0..q_n]) |prev| {
                    if (prev == h) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const idf: f32 = @floatCast(@log(n_docs_f / @as(f64, @floatFromInt(df + 1))));
                const lbonus: f32 = 1.0 + 0.02 * @as(f32, @floatFromInt(@min(len - 5, 7)));
                qw_h[q_n] = h;
                qw_w[q_n] = idf * lbonus;
                q_n += 1;
            }
        }

        // Prepare query embedding if available
        const d = self.emb_dim;
        const has_emb = (d > 0 and self.emb_count > 0 and q_vec != null and q_vec.?.len == d);
        var mu_buf: [1024]f32 = undefined;
        var qc_buf: [1024]f32 = undefined;
        var inv_qn: f64 = 0;
        if (has_emb) {
            const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
            const qv = q_vec.?;
            var q_nsq: f64 = 0;
            for (0..d) |j| {
                const mj: f32 = if (self.emb_precentered) 0.0 else @floatCast(self.emb_sum[j] * inv_n);
                mu_buf[j] = mj;
                const c = qv[j] - mj;
                qc_buf[j] = c;
                q_nsq += @as(f64, c) * @as(f64, c);
            }
            if (q_nsq > 1e-12) inv_qn = 1.0 / @sqrt(q_nsq);
        }

        var best_slot: ?usize = null;
        var best_score: f32 = 0.0;
        const inv_sr: f32 = 1.0 / @max(@as(f32, 1e-4), single_rare);
        for (0..self.n) |s| {
            var ent_idf: f32 = 0;
            if (q_n > 0) {
                const wl: usize = self.word_lens[s];
                const sw = self.words[s][0..wl];
                for (0..q_n) |k| {
                    for (sw) |wh| {
                        if (wh == qw_h[k]) {
                            ent_idf += qw_w[k];
                            break;
                        }
                    }
                }
            }
            var cos_v: f32 = 0;
            if (has_emb and self.emb_valid[s] and inv_qn > 0.0) {
                const sc: f32 = self.emb_scale[s];
                const sq = self.emb_q[s * d ..][0..d];
                var dot: f64 = 0;
                var s_nsq: f64 = 0;
                for (0..d) |j| {
                    const vc = @as(f32, @floatFromInt(sq[j])) * sc - mu_buf[j];
                    dot += @as(f64, qc_buf[j]) * @as(f64, vc);
                    s_nsq += @as(f64, vc) * @as(f64, vc);
                }
                if (s_nsq > 1e-12) cos_v = @floatCast(dot * inv_qn / @sqrt(s_nsq));
            }
            const ent_norm = ent_idf * inv_sr;
            const pass_strong_ent = (ent_norm >= self.min_ent_strong);
            const pass_corrob = (ent_norm >= 0.85 and (!has_emb or cos_v >= self.min_ent_cos));
            const pass_sem = (has_emb and cos_v >= self.min_embed_sim);
            if (!pass_strong_ent and !pass_corrob and !pass_sem) continue;
            const score: f32 = if (pass_strong_ent or pass_corrob)
                (1.0 + ent_norm + 0.50 * @max(@as(f32, 0.0), cos_v))
            else
                cos_v;
            if (best_slot == null or score > best_score) {
                best_score = score;
                best_slot = s;
            }
        }
        const s = best_slot orelse return null;
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = best_score };
    }

    /// Dispatch query according to `self.key_mode` (when `.content`/`.embed`/`.sem_lex`/`.ent_sem`, `tag` is ignored).
    pub fn queryWithEmbed(self: *const Store, cue: []const u8, tag: ?u32, q_vec: ?[]const f32) ?SlotMatch {
        return switch (self.key_mode) {
            .tag => if (tag) |tg| self.queryTag(tg) else null,
            .content => self.queryContent(cue),
            .tag_or_content => (if (tag) |tg| self.queryTag(tg) else null) orelse self.queryContent(cue),
            .embed => if (q_vec) |qv| self.queryEmbed(qv, null) else null,
            .sem_lex => self.querySemLex(cue, q_vec),
            .ent_sem => self.queryEntSem(cue, q_vec),
            .mv_sem => self.queryEntSem(cue, q_vec),
            .mv_embed => null,
        };
    }

    /// N31/N33 dispatch query with optional multi-vector high-surprisal chunk embeddings.
    pub fn queryWithMultiVec(self: *const Store, cue: []const u8, tag: ?u32, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) ?SlotMatch {
        return switch (self.key_mode) {
            .mv_sem => self.queryMvEntSem(cue, q_vec, q_mv, n_q_mv),
            .mv_embed => if (q_mv) |qm| self.queryMultiVec(qm, n_q_mv) else null,
            else => self.queryWithEmbed(cue, tag, q_vec),
        };
    }

    /// Convenience dispatch without neural embedding vector.
    pub fn query(self: *const Store, cue: []const u8, tag: ?u32) ?SlotMatch {
        return self.queryWithEmbed(cue, tag, null);
    }

    pub fn save(self: *const Store, io: Io, dir: Io.Dir, filename: []const u8) !void {
        var f = try dir.createFile(io, filename, .{});
        defer f.close(io);
        var buf: [1 << 15]u8 = undefined;
        var fw = f.writer(io, &buf);
        const w = &fw.interface;
        try w.writeAll(file_magic_v2);
        var hdr: [16]u8 = @splat(0);
        std.mem.writeInt(u32, hdr[0..4], @intCast(self.cap), .little);
        std.mem.writeInt(u32, hdr[4..8], @intCast(self.epi_bytes), .little);
        std.mem.writeInt(u32, hdr[8..12], @intCast(self.n), .little);
        hdr[12] = @intFromEnum(self.policy);
        hdr[13] = @intFromEnum(self.key_mode);
        try w.writeAll(&hdr);
        var rec: [8]u8 = @splat(0);
        // N33: prune high-DF boilerplate words (> max_df) on save so later-doc template words
        // ("Question", "Answer") never survive save->load with artificially low df == 2!
        const save_max_df: u32 = if (self.n >= 20) @max(@as(u32, 3), @as(u32, @intCast(self.n / 20))) else @as(u32, @intCast(self.n + 1));
        var kept_words: [max_slot_words]u32 = undefined;
        for (0..self.n) |s| {
            const wl: usize = self.word_lens[s];
            var n_kept: usize = 0;
            for (self.words[s][0..wl]) |wh| {
                if ((self.word_df.get(wh) orelse 0) <= save_max_df) {
                    kept_words[n_kept] = wh;
                    n_kept += 1;
                }
            }
            std.mem.writeInt(u32, rec[0..4], self.tags[s], .little);
            std.mem.writeInt(u16, rec[4..6], self.lens[s], .little);
            rec[6] = @intCast(n_kept);
            rec[7] = 0;
            try w.writeAll(&rec);
            try w.writeAll(self.slotSlice(s));
            if (n_kept > 0) try w.writeAll(std.mem.sliceAsBytes(kept_words[0..n_kept]));
        }
        try w.flush();
    }

    pub fn load(gpa: std.mem.Allocator, io: Io, path: []const u8, override_key_mode: ?KeyMode) !Store {
        const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(raw);
        const is_v2 = raw.len >= 24 and std.mem.eql(u8, raw[0..8], file_magic_v2);
        const is_v1 = !is_v2 and raw.len >= 24 and std.mem.eql(u8, raw[0..8], file_magic_v1);
        if (!is_v2 and !is_v1) return error.BadDataFile;
        const cap = std.mem.readInt(u32, raw[8..12], .little);
        const epi_bytes = std.mem.readInt(u32, raw[12..16], .little);
        const n = std.mem.readInt(u32, raw[16..20], .little);
        const policy: Policy = switch (raw[20]) {
            0 => .intros,
            1 => .fifo,
            else => return error.BadDataFile,
        };
        const file_km: KeyMode = switch (raw[21]) {
            0 => .tag,
            1 => .content,
            2 => .tag_or_content,
            3 => .embed,
            4 => .sem_lex,
            5 => .ent_sem,
            6 => .mv_sem,
            7 => .mv_embed,
            else => return error.BadDataFile,
        };
        if (n > cap or epi_bytes < ws.tag_len) return error.BadDataFile;
        var st = try Store.init(gpa, cap, epi_bytes, policy, override_key_mode orelse file_km);
        errdefer st.deinit();
        var off: usize = 24;
        for (0..n) |_| {
            if (off + 8 > raw.len) return error.BadDataFile;
            const tag = std.mem.readInt(u32, raw[off..][0..4], .little);
            const len = std.mem.readInt(u16, raw[off + 4 ..][0..2], .little);
            const saved_wl: usize = if (is_v2) raw[off + 6] else 0;
            off += 8;
            if (len > epi_bytes or saved_wl > max_slot_words or off + len + saved_wl * 4 > raw.len) return error.BadDataFile;
            const slot = st.n;
            st.n += 1;
            st.clock += 1;
            try st.writeSlot(slot, false, raw[off..][0..len], tag);
            off += len;
            if (is_v2 and saved_wl > 0) {
                for (0..saved_wl) |wi| {
                    const wh = std.mem.readInt(u32, raw[off + wi * 4 ..][0..4], .little);
                    try st.appendSlotWord(slot, wh);
                }
                off += saved_wl * 4;
            }
        }
        return st;
    }
};

test "episodic Store: LRU intros eviction, tag lookup, and tag-free content retrieval" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 2, 128, .intros, .content);
    defer st.deinit();

    const doc1 = "#111111\nZephaniah Quasar is an astrophysics phenomenon observed in Andromeda.";
    const doc2 = "#222222\nPyTorch tensor contraction kernel for sparse matrix multiplication.";
    const doc3 = "#333333\nMedieval architecture of Carcassonne fortifications in southern France.";

    try st.add(doc1, 111111, true);
    try st.add(doc2, 222222, true);

    // Tag-free content query with a completely different fake tag must still retrieve doc1!
    const cue1 = "#999999\nZephaniah Quasar is an astrophysics";
    const m1 = st.query(cue1, 999999);
    try std.testing.expect(m1 != null);
    try std.testing.expectEqual(@as(u32, 111111), m1.?.tag);
    try std.testing.expect(m1.?.sim > 0.9);

    // Unseen control cue must return null (zero false positive).
    const ctrl = "#888888\nBioluminescent jellyfish swim deep beneath Pacific trenches.";
    try std.testing.expectEqual(@as(?SlotMatch, null), st.query(ctrl, 888888));

    // Refresh doc1 with a non-intro doc, then insert doc3 -> evicts LRU doc2, keeps doc1!
    try st.add("#111111\nlater doc", 111111, false);
    try st.add(doc3, 333333, true);
    try std.testing.expect(st.queryTag(111111) != null);
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryTag(222222));
    try std.testing.expect(st.queryTag(333333) != null);
    try std.testing.expectEqual(@as(usize, 2 * (128 + 32)), st.storedBytes());

    // N20 int8 centered-cosine embedding test (with huge anisotropic common mean offset = +10.0!)
    try st.initEmbeddings(8);
    const e1 = [_]f32{ 11.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
    const e3 = [_]f32{ 10.0, 11.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
    const q1 = [_]f32{ 10.9, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
    const q_orth = [_]f32{ 10.0, 10.0, 11.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
    const s1 = st.tag_map.get(111111).?;
    const s3 = st.tag_map.get(333333).?;
    st.setSlotEmbed(s1, &e1);
    st.setSlotEmbed(s3, &e3);
    const em1 = st.queryEmbed(&q1, 0.25);
    try std.testing.expect(em1 != null);
    try std.testing.expectEqual(@as(u32, 111111), em1.?.tag);
    try std.testing.expect(em1.?.sim > 0.9);
    // Orthogonal query (same +10 anisotropic mean!) must be rejected after mean-centering!
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryEmbed(&q_orth, 0.25));
}

test "episodic Store N23: salient-entity accumulation and entity x neural cross-paragraph corroboration" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 8, 128, .intros, .ent_sem);
    defer st.deinit();

    // Populate 6 distinct worlds so IDF is meaningful
    try st.add("#100001\nZephaniah Quasar is an astrophysics phenomenon observed in Andromeda.", 100001, true);
    try st.add("#100001\nLater observations confirmed Majorana oscillations near Zephaniah.", 100001, false);
    try st.add("#100002\nPyTorch tensor contraction kernel for sparse matrix multiplication.", 100002, true);
    try st.add("#100003\nMedieval architecture of Carcassonne fortifications in southern France.", 100003, true);
    try st.add("#100004\nPerovskite solar cells achieve record photovoltaic conversion efficiency.", 100004, true);
    try st.add("#100005\nRiemannian geometry studies smooth manifolds equipped with metric tensors.", 100005, true);
    try st.add("#100006\nBioluminescent jellyfish inhabit abyssal Pacific hydrothermal vents.", 100006, true);

    try st.initEmbeddings(8);
    st.emb_precentered = true;
    st.min_embed_sim = 0.65;
    st.setSlotEmbed(st.tag_map.get(100001).?, &.{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 });
    st.setSlotEmbed(st.tag_map.get(100002).?, &.{ 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 });
    st.setSlotEmbed(st.tag_map.get(100003).?, &.{ 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 });
    st.setSlotEmbed(st.tag_map.get(100004).?, &.{ 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0 });
    st.setSlotEmbed(st.tag_map.get(100005).?, &.{ 0.7, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 });
    st.setSlotEmbed(st.tag_map.get(100006).?, &.{ 0.0, 0.0, 0.7, 0.7, 0.0, 0.0, 0.0, 0.0 });

    // Disjoint cross-paragraph probe mentioning entity from later doc ("Majorana") + "Zephaniah"
    const xpara_multi = "#999999\nRecent spectra show Majorana signatures around Zephaniah clusters.";
    // Literal 4-gram queryContent must miss (different phrasing < 45% overlap)
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryContent(xpara_multi));
    // Salient-entity queryEntity must retrieve world 100001!
    const m_ent = st.queryEntity(xpara_multi);
    try std.testing.expect(m_ent != null);
    try std.testing.expectEqual(@as(u32, 100001), m_ent.?.tag);

    // Single rare entity alone must NOT pass strong multi-entity queryEntity (lbonus <= 1.14 < 1.75)
    const xpara_one = "#999999\nThe telescope detected faint Perovskite dust bands in orbit.";
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryEntity(xpara_one));
    // Weak neural cosine (+0.15 < min_ent_cos 0.35) must be rejected by calibrated ent_sem!
    const q_weak = [_]f32{ 0.0, 0.0, 0.0, 0.15, 0.9887, 0.0, 0.0, 0.0 };
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryEntSem(xpara_one, &q_weak));
    // Single rare entity + strong neural cosine (+0.40 >= 0.35, < cal_thresh 0.65): corroborated by ent_sem!
    const q_good = [_]f32{ 0.0, 0.0, 0.0, 0.40, 0.9165, 0.0, 0.0, 0.0 }; // cos with slot 100004 = 0.40 >= 0.35
    const m_ok = st.queryEntSem(xpara_one, &q_good);
    try std.testing.expect(m_ok != null);
    try std.testing.expectEqual(@as(u32, 100004), m_ok.?.tag);

    // Accidental single-word homonym on an unrelated control with zero neural cosine to all slots: rejected!
    const xpara_fp = "#999999\nA completely unrelated essay mentioning the word france once in passing.";
    const q_bad = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 }; // cos = 0.0 against all 6 slots!
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryEntSem(xpara_fp, &q_bad));
}

test "episodic Store N31: multi-vector high-surprisal chunk MaxSim recovers buried concept and rejects unseen control" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 8, 128, .intros, .mv_sem);
    defer st.deinit();
    try st.add("#200001\nEpisode one with buried rare concept on axis 3.", 200001, true);
    try st.add("#200002\nEpisode two with background vectors only.", 200002, true);
    try st.add("#200003\nEpisode three with unrelated concepts.", 200003, true);

    try st.initMultiVec(4, 8);
    st.min_mv_sim = 0.65;
    st.min_mv_margin = 0.08;

    // Slot 0 has 3 generic chunks along axis 0 + 1 rare concept chunk along axis 3
    const s0_chunks = [_]f32{
        1, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 0,
    };
    // Slot 1 has 4 generic chunks along axis 0
    const s1_chunks = [_]f32{
        1, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 0,
    };
    // Slot 2 along axes 4..7
    const s2_chunks = [_]f32{
        0, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0, 1, 0,
        0, 0, 0, 0, 0, 0, 0, 1,
    };
    st.setSlotMultiVec(st.tag_map.get(200001).?, &s0_chunks, 4);
    st.setSlotMultiVec(st.tag_map.get(200002).?, &s1_chunks, 4);
    st.setSlotMultiVec(st.tag_map.get(200003).?, &s2_chunks, 4);

    // Query contains the rare concept (axis 3) + 1 generic chunk (axis 0) -> MaxSim(slot 0) = 1.0 vs slot 1 = 0.5!
    const q_hit = [_]f32{
        0, 0, 0, 1, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,
    };
    const m = st.queryMultiVec(&q_hit, 2);
    try std.testing.expect(m != null);
    try std.testing.expectEqual(@as(u32, 200001), m.?.tag);

    // Unseen control query with generic axis-0 chunks only -> ties between slot 0 and slot 1 (margin 0.0 < 0.08 -> rejected!)
    const q_ctrl = [_]f32{
        1, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,
    };
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMultiVec(&q_ctrl, 2));
}

test "episodic Store N33: later-doc boilerplate words do not hijack queryEntity after save/load and mv_embed dispatches" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var st = try Store.init(gpa, 32, 160, .intros, .mv_sem);
    defer st.deinit();

    // Insert 25 worlds whose intros have shared boilerplate + unique names, and whose later docs
    // ALL contain "Question" and "Answer" (which previously froze at df=2 on slots 0 and 1!).
    var ibuf: [160]u8 = undefined;
    var lbuf: [160]u8 = undefined;
    for (0..25) |w| {
        const tg: u32 = @intCast(300000 + w);
        const intro = try std.fmt.bufPrint(&ibuf, "#{d:0>6}\nTitle: Entity{d:0>2}x Institute\nOfficial Directory Record for Entity{d:0>2}x.", .{ tg, w, w });
        try st.add(intro, tg, true);
        const later = try std.fmt.bufPrint(&lbuf, "#{d:0>6}\nQuestion: Who directs Entity{d:0>2}x?\nAnswer: Director{d:0>2}x\n", .{ tg, w, w });
        try st.add(later, tg, false);
    }

    // Live queryEntity on a QA prefix for world 20 must NOT hijack to world 0 or 1 via "Question"+"Answer"!
    const qa_q = "#999999\nTitle: Entity20x Institute\nQuestion: Who currently heads Entity20x Institute?\nAnswer: ";
    if (st.queryEntity(qa_q)) |m| {
        try std.testing.expectEqual(@as(u32, 300020), m.tag);
    }

    // Save and reload: boilerplate "Question"/"Answer" must be pruned on save so they never revive with df=2!
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try st.save(io, tmp.dir, "epi_n33.bin");
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/epi_n33.bin", .{tmp.sub_path});
    defer gpa.free(path);
    var st2 = try Store.load(gpa, io, path, .mv_sem);
    defer st2.deinit();
    if (st2.queryEntity(qa_q)) |m| {
        try std.testing.expectEqual(@as(u32, 300020), m.tag);
    }

    // Unseen control sharing only template boilerplate ("Title:", "Official Directory Record") must be rejected by queryContent!
    const ctrl_q = "#999999\nTitle: Unseen99z\nOfficial Directory Record for Unseen99z";
    try std.testing.expectEqual(@as(?SlotMatch, null), st2.queryContent(ctrl_q));

    // Pure neural mv_embed mode dispatches directly to queryMultiVec
    st2.key_mode = .mv_embed;
    try st2.initMultiVec(2, 4);
    st2.min_mv_sim = 0.80;
    st2.min_mv_margin = 0.10;
    const v_other = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0 };
    const v_w20 = [_]f32{ 0, 0, 0, 1, 0, 0, 1, 0 };
    for (0..st2.n) |s| st2.setSlotMultiVec(s, if (st2.tags[s] == 300020) &v_w20 else &v_other, 2);
    const m_mv = st2.queryWithMultiVec(qa_q, null, null, &v_w20, 2);
    try std.testing.expect(m_mv != null);
    try std.testing.expectEqual(@as(u32, 300020), m_mv.?.tag);

    // N34 confidence-ordered mv_sem cascade: high-confidence embed overrides low-excess mv_embed disagreement,
    // while strong mv_embed still wins when embed is weak/borderline.
    st2.key_mode = .mv_sem;
    try st2.initEmbeddings(4);
    st2.emb_precentered = true;
    st2.min_embed_sim = 0.60;
    st2.min_mv_sim = 0.80;
    st2.min_mv_margin = 0.05;
    const e_other = [_]f32{ 1, 0, 0, 0 };
    const e_w20 = [_]f32{ 0, 1, 0, 0 };
    const e_w21 = [_]f32{ 0, 0, 1, 0 };
    for (0..st2.n) |s| {
        const tg = st2.tags[s];
        st2.setSlotEmbed(s, if (tg == 300020) &e_w20 else if (tg == 300021) &e_w21 else &e_other);
        const mv_v = if (tg == 300021) [_]f32{ 0, 0, 0, 1, 0, 0, 1, 0 } else [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0 };
        st2.setSlotMultiVec(s, &mv_v, 2);
    }
    // Weak mv_embed match to w21 (sim ~ 0.85, exc = 0.05) vs strong embed match to w20 (sim = 1.0, exc = 0.40) -> w20 wins!
    const q_mv_weak_w21 = [_]f32{ 0, 0.5268, 0, 0.85, 0, 0.5268, 0.85, 0 };
    const q_emb_strong_w20 = [_]f32{ 0, 1, 0, 0 };
    const m_conf1 = st2.queryMvEntSem("#999999\nNo literal overlap here at all.", &q_emb_strong_w20, &q_mv_weak_w21, 2);
    try std.testing.expect(m_conf1 != null);
    try std.testing.expectEqual(@as(u32, 300020), m_conf1.?.tag);

    // Borderline embed match to w20 (sim = 0.65, exc = 0.05 < 0.08) vs strong mv_embed match to w21 (sim = 1.0, exc = 0.20) -> w21 wins!
    const q_mv_strong_w21 = [_]f32{ 0, 0, 0, 1, 0, 0, 1, 0 };
    const q_emb_weak_w20 = [_]f32{ 0, 0.65, 0, 0.76 };
    const m_conf2 = st2.queryMvEntSem("#999999\nNo literal overlap here at all.", &q_emb_weak_w20, &q_mv_strong_w21, 2);
    try std.testing.expect(m_conf2 != null);
    try std.testing.expectEqual(@as(u32, 300021), m_conf2.?.tag);
}

test "episodic Store N35: Z-calibrated fusion fixes scale mismatch, preserves buried-chunk wins, and boosts unanimous agreement" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 24, 128, .intros, .mv_sem);
    defer st.deinit();
    var buf: [128]u8 = undefined;
    for (0..20) |w| {
        const tg: u32 = @intCast(400000 + w);
        const txt = try std.fmt.bufPrint(&buf, "#{d:0>6}\nEpisode alpha{d:0>2}x beta{d:0>2}y.", .{ tg, w, w });
        try st.add(txt, tg, true);
    }
    try st.initEmbeddings(8);
    try st.initMultiVec(2, 8);
    st.emb_precentered = true;
    st.min_embed_sim = 0.55;
    st.min_mv_sim = 0.70;
    st.min_mv_margin = 0.03;

    // Populate background slots:
    // - doc-mean embed background has small spread around ~0.0..0.15 along axis 0/1
    // - mv_embed background has wide high-cosine boilerplate spread (~0.55..0.80 along axis 0/1)
    for (0..20) |s| {
        const phase: f32 = @as(f32, @floatFromInt(s % 5)) * 0.04;
        var ev = [8]f32{ 0.10 + phase, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.98 };
        var mv = [16]f32{
            0.70 + phase, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45,
            0.65 + phase, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50,
        };
        if (s == 10) {
            // World 10: true sharp whole-doc match on axis 2, moderate mv support
            ev = .{ 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            mv = .{ 0.65, 0.25, 0.60, 0.0, 0.0, 0.0, 0.0, 0.38, 0.63, 0.25, 0.58, 0.0, 0.0, 0.0, 0.0, 0.42 };
        } else if (s == 11) {
            // World 11: noisy boilerplate chunk match on axis 0 (sim ~ 0.88 vs bg 0.75 +/- 0.06)
            ev = .{ 0.12, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.98 };
            mv = .{ 0.93, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.20, 0.90, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25 };
        } else if (s == 12) {
            // World 12: sharp buried-fact chunk match on axis 3, weak doc-mean
            ev = .{ 0.15, 0.05, 0.0, 0.45, 0.0, 0.0, 0.0, 0.88 };
            mv = .{ 0.65, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0 };
        } else if (s == 13) {
            // World 13: slightly-below-threshold unanimous match on axis 4
            ev = .{ 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
            mv = .{ 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
        }
        st.setSlotEmbed(s, &ev);
        st.setSlotMultiVec(s, &mv, 2);
    }

    const no_lex = "#999999\nCompletely paraphrased question with zero literal words.";

    // Case 1 (Scale mismatch — N34 mutable-QA failure mode):
    //   embed hits world 10 with sim=0.65 (exc=0.10, bg~0.00 +/- 0.03 -> huge z > 15!)
    //   mv    hits world 11 with sim=0.90 (exc=0.20 > 0.10, bg~0.76 +/- 0.06 -> modest z ~ 2.3)
    // Raw N34 picks world 11 (exc_mv 0.20 > exc_emb 0.10), whereas N35 Z-fusion decisively picks world 10!
    const q1_emb = [_]f32{ 0.0, 0.0, 0.65, 0.0, 0.0, 0.76, 0.0, 0.0 };
    const q1_mv = [_]f32{
        0.92, 0.25, 0.28, 0.0, 0.0, 0.0, 0.0, 0.10,
        0.90, 0.25, 0.32, 0.0, 0.0, 0.0, 0.0, 0.12,
    };
    const m1_raw = st.queryMvEntSemRaw(no_lex, &q1_emb, &q1_mv, 2);
    try std.testing.expect(m1_raw != null);
    try std.testing.expectEqual(@as(u32, 400011), m1_raw.?.tag);

    st.z_fusion = true;
    const m1_z = st.queryMvEntSem(no_lex, &q1_emb, &q1_mv, 2);
    try std.testing.expect(m1_z != null);
    try std.testing.expectEqual(@as(u32, 400010), m1_z.?.tag);

    // Case 2 (Buried fact — SQuAD val):
    //   mv sharply hits world 12 (axis 3 buried chunk), while embed weakly favors world 10.
    //   Z-fusion preserves mv's sharp win on world 12!
    const q2_emb = [_]f32{ 0.0, 0.0, 0.58, 0.35, 0.0, 0.73, 0.0, 0.0 };
    const q2_mv = [_]f32{
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.95, 0.0, 0.31, 0.0, 0.0,
    };
    const m2_z = st.queryMvEntSemZ(no_lex, &q2_emb, &q2_mv, 2);
    try std.testing.expect(m2_z != null);
    try std.testing.expectEqual(@as(u32, 400012), m2_z.?.tag);

    // Case 3 (Unanimous Z-verified agreement boost):
    //   World 13 sits slightly below BOTH solo thresholds (emb=0.52 < 0.55, mv=0.67 < 0.70)
    //   but has huge Z-score & margin on both -> raw misses, Z-fusion recovers world 13!
    const q3_emb = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.52, 0.854, 0.0, 0.0 };
    const q3_mv = [_]f32{
        0.0, 0.0, 0.0, 0.0, 0.67, 0.742, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.67, 0.742, 0.0, 0.0,
    };
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMvEntSemRaw(no_lex, &q3_emb, &q3_mv, 2));
    const m3_z = st.queryMvEntSemZ(no_lex, &q3_emb, &q3_mv, 2);
    try std.testing.expect(m3_z != null);
    try std.testing.expectEqual(@as(u32, 400013), m3_z.?.tag);

    // Case 4 (Unseen control on orthogonal axis 6 -> rejected cleanly!)
    const q_ctrl = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0 };
    const q_ctrl_mv = [_]f32{ 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0 };
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMvEntSemZ(no_lex, &q_ctrl, &q_ctrl_mv, 2));

    // Case 5 (N35b Z-admission rescues a sharp true match even under inflated raw thresholds 0.80 / 0.90,
    // while still rejecting a low-margin unseen control!)
    st.min_embed_sim = 0.80;
    st.min_mv_sim = 0.90;
    // Without z_admit, q3 (sim=0.52 / 0.67 on world 13) misses under inflated thresholds 0.80 / 0.90
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMvEntSemZ(no_lex, &q3_emb, &q3_mv, 2));
    // With z_admit = 4.5, world 13 (z > 10, z_margin > 8, sim >= 0.35) is rescued cleanly!
    st.z_admit = 4.5;
    const m5 = st.queryMvEntSemZ(no_lex, &q3_emb, &q3_mv, 2);
    try std.testing.expect(m5 != null);
    try std.testing.expectEqual(@as(u32, 400013), m5.?.tag);
    // Orthogonal unseen control is STILL rejected cleanly even with z_admit = 4.5!
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMvEntSemZ(no_lex, &q_ctrl, &q_ctrl_mv, 2));
}

test "episodic Store N36: 2-hop iterative chaining (ripple revision, question-guided disambiguation, comparison, reverse bridge)" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 16, 256, .intros, .mv_sem);
    defer st.deinit();

    // 1. Ripple-effect belief revision: Org A initially led by Dr. Helena Vance (Uppsala),
    //    then revised in-place to Dr. Marcus Thorne (ETH Zurich) without touching either biography.
    try st.add("#200001\nTitle: Dr. Helena Vance\nBiographical Record: Dr. Helena Vance earned her doctorate at University of Uppsala.", 200001, true);
    try st.add("#200002\nTitle: Dr. Marcus Thorne\nBiographical Record: Dr. Marcus Thorne earned his doctorate at ETH Zurich.", 200002, true);
    try st.add("#100001\nTitle: Alderbrook Hydrological Institute\nOfficial Directory Record: Alderbrook Hydrological Institute is currently led by Dr. Helena Vance.", 100001, true);
    // Phase 2 revision: ONLY Org A (#100001) updated to Dr. Marcus Thorne!
    try st.add("#100001\nTitle: Alderbrook Hydrological Institute\nUpdated Official Record: Alderbrook Hydrological Institute is currently led by Dr. Marcus Thorne.", 100001, true);

    const q_ripple = "#999999\nTitle: Alderbrook Hydrological Institute\nQuestion: At which university did the director of Alderbrook Hydrological Institute earn their doctorate?\nAnswer: ";
    const h1 = st.queryHop1(q_ripple, null, null, 0);
    try std.testing.expect(h1 != null);
    try std.testing.expectEqual(@as(u32, 100001), h1.?.tag);
    const h2 = st.queryHop2(h1.?.data, q_ripple, null, null, 0, null, null, 0, h1.?.tag);
    try std.testing.expect(h2 != null);
    try std.testing.expectEqual(@as(u32, 200002), h2.?.tag); // chains automatically to Dr. Marcus Thorne (ETH Zurich), ZERO stale Vance!

    // 2. Question-guided disambiguation when E1 mentions TWO stored bridge titles (director vs composer)
    try st.add("#300001\nTitle: Inception\nInception is a 2010 science fiction film directed by Christopher Nolan with music composed by Hans Zimmer.", 300001, true);
    try st.add("#300002\nTitle: Christopher Nolan\nChristopher Nolan is a British-American film director and screenwriter born in London.", 300002, true);
    try st.add("#300003\nTitle: Hans Zimmer\nHans Zimmer is a German film score composer and music producer born in Frankfurt.", 300003, true);

    const q_dir = "#999999\nQuestion: Where was the director of Inception born?\nAnswer: ";
    const q_comp = "#999999\nQuestion: Where was the composer of Inception born?\nAnswer: ";
    const m_inc = st.queryHop1(q_dir, null, null, 0);
    try std.testing.expect(m_inc != null);
    try std.testing.expectEqual(@as(u32, 300001), m_inc.?.tag);
    const m_dir = st.queryHop2(m_inc.?.data, q_dir, null, null, 0, null, null, 0, m_inc.?.tag);
    try std.testing.expect(m_dir != null);
    try std.testing.expectEqual(@as(u32, 300002), m_dir.?.tag);
    const m_comp = st.queryHop2(m_inc.?.data, q_comp, null, null, 0, null, null, 0, m_inc.?.tag);
    try std.testing.expect(m_comp != null);
    try std.testing.expectEqual(@as(u32, 300003), m_comp.?.tag);

    // 3. HotpotQA comparison 2-hop (question mentions BOTH titles, neither doc mentions the other)
    try st.add("#400001\nTitle: Scott Derrickson\nScott Derrickson is an American film director and screenwriter.", 400001, true);
    try st.add("#400002\nTitle: Ed Wood\nEdward Davis Wood Jr. was an American filmmaker, actor, and writer.", 400002, true);
    const q_cmp = "#999999\nQuestion: Were Scott Derrickson and Ed Wood of the same nationality?\nAnswer: ";
    const c1 = st.queryHop1(q_cmp, null, null, 0);
    try std.testing.expect(c1 != null);
    try std.testing.expect(c1.?.tag == 400001 or c1.?.tag == 400002);
    const c2 = st.queryHop2(c1.?.data, q_cmp, null, null, 0, null, null, 0, c1.?.tag);
    try std.testing.expect(c2 != null);
    try std.testing.expect(c2.?.tag != c1.?.tag);
    try std.testing.expect(c2.?.tag == 400001 or c2.?.tag == 400002);

    // 4. Reverse bridge (E1 does not mention E2, but E2 mentions Title(E1))
    try st.add("#500001\nTitle: Arthur Pendelton\nArthur Pendelton is a stage actor born in 1972 in Bristol.", 500001, true);
    try st.add("#500002\nTitle: Midnight Horizon\nMidnight Horizon is a 2005 drama starring Arthur Pendelton and filmed in Iceland.", 500002, true);
    const q_rev = "#999999\nQuestion: Where was the work featuring Arthur Pendelton filmed?\nAnswer: ";
    const e1_arthur = st.queryTag(500001).?;
    const r2 = st.queryHop2(e1_arthur.data, q_rev, null, null, 0, null, null, 0, e1_arthur.tag);
    try std.testing.expect(r2 != null);
    try std.testing.expectEqual(@as(u32, 500002), r2.?.tag);
}

test "episodic Store N37: 3-hop ripple chaining and adaptive stopping (1-hop, 2-hop, 3-hop)" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 24, 256, .intros, .mv_sem);
    defer st.deinit();

    // 3-hop ripple chain: Org -> Director -> University (revised Org -> Director_v2 -> University_v2)
    try st.add("#300001\nTitle: University of Uppsala\nUniversity Archive: University of Uppsala is located in Sweden, led by Chancellor Astrid Lindholm, and was founded in 1477.", 300001, true);
    try st.add("#300002\nTitle: University of Coimbra\nUniversity Archive: University of Coimbra is located in Portugal, led by Chancellor Mateo Ferreira, and was founded in 1290.", 300002, true);
    try st.add("#200001\nTitle: Dr. Helena Vance\nBiographical Record: Dr. Helena Vance earned a doctorate at University of Uppsala and invented the Cryo-Sonar Array.", 200001, true);
    try st.add("#200002\nTitle: Dr. Marcus Thorne\nBiographical Record: Dr. Marcus Thorne earned a doctorate at University of Coimbra and invented the Quantum Gravimeter.", 200002, true);
    try st.add("#200003\nTitle: Dr. Nadia Solberg\nBiographical Record: Dr. Nadia Solberg earned a doctorate at University of Coimbra and invented the Lidar Spectrometer.", 200003, true);
    try st.add("#100001\nTitle: Alderbrook Hydrological Institute\nOfficial Directory Record: Alderbrook Hydrological Institute is currently directed by Dr. Helena Vance.", 100001, true);
    // Revise ONLY Org #100001 to Dr. Marcus Thorne!
    try st.add("#100001\nTitle: Alderbrook Hydrological Institute\nUpdated Official Record: Alderbrook Hydrological Institute is now directed by Dr. Marcus Thorne.", 100001, true);

    // Self-contained 1-hop SQuAD-style episode (2 parts of the same Wikipedia article)
    try st.add("#600001\nTitle: Super Bowl 50 (Part 1)\nSuper Bowl 50 was an American football game to determine the champion of the National Football League.", 600001, true);
    try st.add("#600002\nTitle: Super Bowl 50 (Part 2)\nSuper Bowl 50 was played on February 7, 2016 at Levi's Stadium in Santa Clara, California.", 600002, true);

    // 1. 3-hop chain Org_v2 -> Director_v2 -> University_v2, then adaptive stop at Hop 4 (does NOT reverse-hop to Dr. Nadia Solberg!)
    const q3 = "#999999\nTitle: Alderbrook Hydrological Institute\nQuestion: Who is the chancellor of the university where the current director of Alderbrook Hydrological Institute earned a doctorate?\nAnswer: ";
    const h1 = st.queryHop1(q3, null, null, 0).?;
    try std.testing.expectEqual(@as(u32, 100001), h1.tag);
    const h2 = st.queryHopNext(h1.data, q3, null, null, 0, null, null, 0, &.{h1.tag}, true).?;
    try std.testing.expectEqual(@as(u32, 200002), h2.tag);
    const h3 = st.queryHopNext(h2.data, q3, null, null, 0, null, null, 0, &.{ h1.tag, h2.tag }, true).?;
    try std.testing.expectEqual(@as(u32, 300002), h3.tag);
    const h4 = st.queryHopNext(h3.data, q3, null, null, 0, null, null, 0, &.{ h1.tag, h2.tag, h3.tag }, true);
    try std.testing.expectEqual(@as(?SlotMatch, null), h4);

    // 2. Forward bridge helper used by sleep-time bridge consolidation
    const fb1 = st.queryForwardBridge(h1.data, &.{h1.tag}).?;
    try std.testing.expectEqual(@as(u32, 200002), fb1.tag);
    const fb2 = st.queryForwardBridge(fb1.data, &.{ h1.tag, fb1.tag }).?;
    try std.testing.expectEqual(@as(u32, 300002), fb2.tag);
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryForwardBridge(fb2.data, &.{ h1.tag, fb1.tag, fb2.tag }));

    // 3. 1-hop SQuAD article stops cleanly at 1 hop under adaptive_strict (never hops to Part 2!)
    const q1 = "#999999\nTitle: Super Bowl 50 (Part 1)\nQuestion: What league champion did Super Bowl 50 determine?\nAnswer: ";
    const s1 = st.queryHop1(q1, null, null, 0).?;
    try std.testing.expectEqual(@as(u32, 600001), s1.tag);
    const s2 = st.queryHopNext(s1.data, q1, null, null, 0, null, null, 0, &.{s1.tag}, true);
    try std.testing.expectEqual(@as(?SlotMatch, null), s2);

    // 4. N38/N39 reverse structural bridge catches asymmetric Actor <- Film link without false-triggering on SQuAD parts or 6-letter hubs
    try st.add("#700001\nTitle: Midnight Horizon\nMidnight Horizon is a 2005 film starring Arthur Pendelton and shot in London.", 700001, true);
    try st.add("#700002\nTitle: Arthur Pendelton\nArthur Pendelton is a stage actor born in Bristol in 1972.", 700002, true);
    try st.add("#700003\nTitle: London\nLondon is the capital city of the United Kingdom.", 700003, true);
    const arthur = st.queryTag(700002).?;
    const london = st.queryTag(700003).?;
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryForwardBridge(arthur.data, &.{arthur.tag}));
    const rev_m = st.queryReverseBridge(arthur.data, &.{arthur.tag}).?;
    try std.testing.expectEqual(@as(u32, 700001), rev_m.tag);
    // 6-letter generic hub "London" must be blocked by N39 len >= 8 guard!
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryReverseBridge(london.data, &.{london.tag}));
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryReverseBridge(s1.data, &.{s1.tag}));
}

test "episodic Store N39: Z-verified semantic bridge consolidation (entity + neural consensus, distractor rejection)" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 32, 256, .intros, .tag);
    defer st.deinit();
    try st.initEmbeddings(8);
    try st.initMultiVec(2, 8);
    st.emb_precentered = true;

    // 18 background Wikipedia articles with orthogonal/low-sim embeddings
    var b_doc: [128]u8 = undefined;
    for (0..18) |i| {
        const tg: u32 = @intCast(800001 + i);
        const txt = try std.fmt.bufPrint(&b_doc, "#{d:0>6}\nTitle: Background Article {d}\nOrdinary encyclopedia text about topic number {d}.", .{ tg, i, i });
        try st.add(txt, tg, true);
        const s_i = st.slotOfTag(tg).?;
        var v: [8]f32 = @splat(0);
        v[i % 4] = 1.0;
        st.setSlotEmbed(s_i, &v);
        const mv = [_]f32{ v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7] };
        st.setSlotMultiVec(s_i, &mv, 2);
    }

    // Two semantically linked articles with ZERO title overlap (comparison / implicit link on axis 5)
    try st.add("#900001\nTitle: Krzysztof Kieslowski\nPolish art-house director known for the Three Colours trilogy and Dekalog.", 900001, true);
    try st.add("#900002\nTitle: Zbigniew Preisner\nPolish film score composer famous for scoring the Three Colours trilogy and Dekalog.", 900002, true);
    const s1 = st.slotOfTag(900001).?;
    const s2 = st.slotOfTag(900002).?;
    const v_link = [_]f32{ 0, 0, 0, 0, 0, 1.0, 0, 0 };
    const mv_link = [_]f32{ 0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0.9, 0.435, 0 };
    st.setSlotEmbed(s1, &v_link);
    st.setSlotMultiVec(s1, &mv_link, 2);
    st.setSlotEmbed(s2, &v_link);
    st.setSlotMultiVec(s2, &mv_link, 2);

    // Unrelated article on orthogonal axis 6 -> must NOT falsely bridge
    try st.add("#900003\nTitle: Deep Ocean Trenches\nBathymetric studies of abyssal plains and tectonic subduction zones.", 900003, true);
    const s3 = st.slotOfTag(900003).?;
    const v_orth = [_]f32{ 0, 0, 0, 0, 0, 0, 1.0, 0 };
    const mv_orth = [_]f32{ 0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0, 0, 0, 1.0, 0 };
    st.setSlotEmbed(s3, &v_orth);
    st.setSlotMultiVec(s3, &mv_orth, 2);

    // Neither forward nor reverse literal title link exists between 900001 and 900002
    const m2_data = st.queryTag(900002).?.data;
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryForwardBridge(m2_data, &.{900002}));
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryReverseBridge(m2_data, &.{900002}));

    // Dequantize slot s2's cached embeddings and verify Tier-3 semantic bridge resolves cleanly to 900001!
    var dq_e: [8]f32 = undefined;
    var dq_mv: [16]f32 = undefined;
    try std.testing.expect(st.dequantSlotEmbed(s2, &dq_e));
    const n_dq = st.dequantSlotMultiVec(s2, &dq_mv);
    try std.testing.expectEqual(@as(usize, 2), n_dq);
    const sem_m = st.querySemanticBridge(m2_data, &dq_e, &dq_mv, n_dq, &.{900002}, 5.0).?;
    try std.testing.expectEqual(@as(u32, 900001), sem_m.tag);

    // Pure neural bridge (even with zero shared entities in text) still matches cleanly via Z-verified dual consensus
    const neutral_text = "#900002\nTitle: Zbigniew Preisner\nShort neutral stub with no overlapping keywords.";
    const sem_neural = st.querySemanticBridge(neutral_text, &dq_e, &dq_mv, n_dq, &.{900002}, 5.0).?;
    try std.testing.expectEqual(@as(u32, 900001), sem_neural.tag);

    // Unrelated orthogonal article 900003 returns null (zero false bridge!)
    const m3_data = st.queryTag(900003).?.data;
    var dq_e3: [8]f32 = undefined;
    var dq_mv3: [16]f32 = undefined;
    try std.testing.expect(st.dequantSlotEmbed(s3, &dq_e3));
    const n_dq3 = st.dequantSlotMultiVec(s3, &dq_mv3);
    try std.testing.expectEqual(@as(?SlotMatch, null), st.querySemanticBridge(m3_data, &dq_e3, &dq_mv3, n_dq3, &.{900003}, 5.0));
}
