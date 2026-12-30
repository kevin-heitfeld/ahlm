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
const Rng = @import("../core/rng.zig").Rng;
const ctrlmod = @import("controller.zig");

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
    /// N43 calibrated confidence `p_admit` / `p_hop` in `(0, 1]` (`1.0` for exact/tag/hand-tuned hits).
    conf: f32 = 1.0,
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

/// N40 SIMD-accelerated dot product `dot(qv, dq) * sc` for unit-normalized float query & int8 slot vector.
fn dotF32I8(qv: []const f32, dq: []const i8, sc: f32) f32 {
    const d = qv.len;
    const V = @Vector(8, f32);
    const VI = @Vector(8, i8);
    var vacc: V = @splat(0);
    var j: usize = 0;
    while (j + 8 <= d) : (j += 8) {
        const q8: V = qv[j..][0..8].*;
        const d8: VI = dq[j..][0..8].*;
        vacc += q8 * @as(V, @floatFromInt(d8));
    }
    var sum: f32 = @reduce(.Add, vacc);
    while (j < d) : (j += 1) sum += qv[j] * @as(f32, @floatFromInt(dq[j]));
    return sum * sc;
}

/// N40 SIMD-accelerated float32 dot product (for IVF centroid probing).
fn dotF32F32(a: []const f32, b: []const f32) f32 {
    const d = a.len;
    const V = @Vector(8, f32);
    var vacc: V = @splat(0);
    var j: usize = 0;
    while (j + 8 <= d) : (j += 8) {
        const va: V = a[j..][0..8].*;
        const vb: V = b[j..][0..8].*;
        vacc += va * vb;
    }
    var sum: f32 = @reduce(.Add, vacc);
    while (j < d) : (j += 1) sum += a[j] * b[j];
    return sum;
}

/// N40 SIMD-accelerated centered dot product and squared norm for int8 doc embeddings.
fn dotAndNormSqI8(qc: []const f32, mu: []const f32, sq: []const i8, sc: f32, precentered: bool) struct { dot: f64, nsq: f64 } {
    const d = qc.len;
    const V = @Vector(8, f32);
    const VI = @Vector(8, i8);
    var vdot: V = @splat(0);
    var vnsq: V = @splat(0);
    const vsc: V = @splat(sc);
    var j: usize = 0;
    if (precentered) {
        while (j + 8 <= d) : (j += 8) {
            const qv: V = qc[j..][0..8].*;
            const sv_i: VI = sq[j..][0..8].*;
            const sv: V = @as(V, @floatFromInt(sv_i)) * vsc;
            vdot += qv * sv;
            vnsq += sv * sv;
        }
    } else {
        while (j + 8 <= d) : (j += 8) {
            const qv: V = qc[j..][0..8].*;
            const mv: V = mu[j..][0..8].*;
            const sv_i: VI = sq[j..][0..8].*;
            const sv: V = @as(V, @floatFromInt(sv_i)) * vsc - mv;
            vdot += qv * sv;
            vnsq += sv * sv;
        }
    }
    var dot: f64 = @reduce(.Add, vdot);
    var nsq: f64 = @reduce(.Add, vnsq);
    while (j < d) : (j += 1) {
        const vc = @as(f32, @floatFromInt(sq[j])) * sc - (if (precentered) @as(f32, 0.0) else mu[j]);
        dot += @as(f64, qc[j]) * @as(f64, vc);
        nsq += @as(f64, vc) * @as(f64, vc);
    }
    return .{ .dot = dot, .nsq = nsq };
}

/// N40 scale-aware Extreme-Value-Theory Z-score bonus: accounts for `max_{i=1..N} Z_i ~ sqrt(2 ln N)`
/// so large `10K+`-episode stores automatically suppress extreme-value noise spikes.
pub fn evtZBonus(n: usize, evt_scale: f32) f32 {
    if (n <= 256 or evt_scale <= 0.0) return 0.0;
    const base = @sqrt(2.0 * @log(@as(f64, 256.0)));
    const cur = @sqrt(2.0 * @log(@as(f64, @floatFromInt(n))));
    return evt_scale * @as(f32, @floatCast(@max(0.0, cur - base)));
}

/// N40 Zero-Allocation Intrusive Doubly-Linked Spherical IVF Index (`O(1)` insert/evict, sublinear query).
pub const IvfIndex = struct {
    dim: usize = 0,
    n_clusters: usize = 0,
    n_active: usize = 0,
    item_cap: usize = 0,
    centroids: []f32 = &.{},
    centroid_counts: []u32 = &.{},
    head: []i32 = &.{},
    list_len: []u32 = &.{},
    item_cluster: []i32 = &.{},
    prev_item: []i32 = &.{},
    next_item: []i32 = &.{},
    n_indexed: usize = 0,
    inserts_since_rebuild: usize = 0,

    pub fn init(gpa: std.mem.Allocator, n_clusters: usize, dim: usize, item_cap: usize) !IvfIndex {
        if (n_clusters == 0 or dim == 0 or item_cap == 0) return .{};
        const centroids = try gpa.alloc(f32, n_clusters * dim);
        errdefer gpa.free(centroids);
        const centroid_counts = try gpa.alloc(u32, n_clusters);
        errdefer gpa.free(centroid_counts);
        const head = try gpa.alloc(i32, n_clusters);
        errdefer gpa.free(head);
        const list_len = try gpa.alloc(u32, n_clusters);
        errdefer gpa.free(list_len);
        const item_cluster = try gpa.alloc(i32, item_cap);
        errdefer gpa.free(item_cluster);
        const prev_item = try gpa.alloc(i32, item_cap);
        errdefer gpa.free(prev_item);
        const next_item = try gpa.alloc(i32, item_cap);
        errdefer gpa.free(next_item);
        @memset(centroids, 0);
        @memset(centroid_counts, 0);
        @memset(head, -1);
        @memset(list_len, 0);
        @memset(item_cluster, -1);
        @memset(prev_item, -1);
        @memset(next_item, -1);
        return .{
            .dim = dim,
            .n_clusters = n_clusters,
            .item_cap = item_cap,
            .centroids = centroids,
            .centroid_counts = centroid_counts,
            .head = head,
            .list_len = list_len,
            .item_cluster = item_cluster,
            .prev_item = prev_item,
            .next_item = next_item,
        };
    }

    pub fn deinit(self: *IvfIndex, gpa: std.mem.Allocator) void {
        if (self.n_clusters == 0) return;
        gpa.free(self.next_item);
        gpa.free(self.prev_item);
        gpa.free(self.item_cluster);
        gpa.free(self.list_len);
        gpa.free(self.head);
        gpa.free(self.centroid_counts);
        gpa.free(self.centroids);
        self.* = .{};
    }

    pub fn enabled(self: *const IvfIndex) bool {
        return self.n_clusters > 0 and self.dim > 0 and self.item_cap > 0;
    }

    pub fn storedBytes(self: *const IvfIndex) usize {
        if (!self.enabled()) return 0;
        return self.n_clusters * self.dim * @sizeOf(f32) + self.n_clusters * 12 + self.item_cap * 12;
    }

    pub fn removeItem(self: *IvfIndex, item_id: usize) void {
        if (!self.enabled() or item_id >= self.item_cap) return;
        const c_raw = self.item_cluster[item_id];
        if (c_raw < 0) return;
        const c: usize = @intCast(c_raw);
        const p = self.prev_item[item_id];
        const nx = self.next_item[item_id];
        if (p >= 0) {
            self.next_item[@intCast(p)] = nx;
        } else {
            self.head[c] = nx;
        }
        if (nx >= 0) {
            self.prev_item[@intCast(nx)] = p;
        }
        self.prev_item[item_id] = -1;
        self.next_item[item_id] = -1;
        self.item_cluster[item_id] = -1;
        if (self.list_len[c] > 0) self.list_len[c] -= 1;
        if (self.n_indexed > 0) self.n_indexed -= 1;
    }

    pub fn linkItem(self: *IvfIndex, item_id: usize, c: usize) void {
        const old_h = self.head[c];
        const id_i: i32 = @intCast(item_id);
        self.prev_item[item_id] = -1;
        self.next_item[item_id] = old_h;
        if (old_h >= 0) self.prev_item[@intCast(old_h)] = id_i;
        self.head[c] = id_i;
        self.item_cluster[item_id] = @intCast(c);
        self.list_len[c] += 1;
        self.n_indexed += 1;
    }

    /// Online spherical leader-follower insert (zero heap allocations, `O(C * d)`).
    pub fn insertUnitVec(self: *IvfIndex, item_id: usize, unit_vec: []const f32) void {
        if (!self.enabled() or item_id >= self.item_cap or unit_vec.len != self.dim) return;
        self.removeItem(item_id);
        const d = self.dim;
        var best_c: usize = 0;
        var best_sim: f32 = -2.0;
        for (0..self.n_active) |c| {
            const sim = dotF32F32(unit_vec, self.centroids[c * d ..][0..d]);
            if (sim > best_sim) {
                best_sim = sim;
                best_c = c;
            }
        }
        const need_new = (self.n_active < self.n_clusters) and
            (self.n_active == 0 or best_sim < 0.72 or self.n_active * 4 <= self.n_indexed);
        if (need_new) {
            const c = self.n_active;
            @memcpy(self.centroids[c * d ..][0..d], unit_vec);
            self.centroid_counts[c] = 1;
            self.n_active += 1;
            self.linkItem(item_id, c);
        } else {
            const c = best_c;
            self.centroid_counts[c] +|= 1;
            const alpha: f32 = 1.0 / @as(f32, @floatFromInt(@min(self.centroid_counts[c], 64)));
            const cent = self.centroids[c * d ..][0..d];
            var nsq: f64 = 0;
            for (0..d) |j| {
                cent[j] += alpha * (unit_vec[j] - cent[j]);
                nsq += @as(f64, cent[j]) * @as(f64, cent[j]);
            }
            if (nsq > 1e-12) {
                const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
                for (0..d) |j| cent[j] *= inv_n;
            }
            self.linkItem(item_id, c);
        }
        self.inserts_since_rebuild += 1;
    }

    /// Select top-`nprobe` nearest cluster indices and their cosine similarities into `out_c[0..k]` / `out_sim[0..k]`.
    pub fn topProbesWithSims(self: *const IvfIndex, q_unit: []const f32, nprobe: usize, out_c: []usize, out_sim: []f32) usize {
        if (!self.enabled() or self.n_active == 0 or nprobe == 0) return 0;
        const k_want = @min(@min(@min(nprobe, out_c.len), out_sim.len), self.n_active);
        const d = self.dim;
        var n_found: usize = 0;
        for (0..self.n_active) |c| {
            if (self.list_len[c] == 0) continue;
            const sim = dotF32F32(q_unit, self.centroids[c * d ..][0..d]);
            if (n_found < k_want) {
                var pos = n_found;
                while (pos > 0 and sim > out_sim[pos - 1]) : (pos -= 1) {
                    out_sim[pos] = out_sim[pos - 1];
                    out_c[pos] = out_c[pos - 1];
                }
                out_sim[pos] = sim;
                out_c[pos] = c;
                n_found += 1;
            } else if (sim > out_sim[k_want - 1]) {
                var pos = k_want - 1;
                while (pos > 0 and sim > out_sim[pos - 1]) : (pos -= 1) {
                    out_sim[pos] = out_sim[pos - 1];
                    out_c[pos] = out_c[pos - 1];
                }
                out_sim[pos] = sim;
                out_c[pos] = c;
            }
        }
        return n_found;
    }

    /// Select top-`nprobe` nearest cluster indices into `out[0..k]` (returns `k <= nprobe`).
    pub fn topProbes(self: *const IvfIndex, q_unit: []const f32, nprobe: usize, out: []usize) usize {
        var sims: [64]f32 = undefined;
        const lim = @min(out.len, sims.len);
        return self.topProbesWithSims(q_unit, nprobe, out[0..lim], sims[0..lim]);
    }
};

fn extractTitleAnchorWord(title: []const u8) u32 {
    var best_len: usize = 0;
    var best_h: u32 = 0;
    var i: usize = 0;
    while (i < title.len) {
        while (i < title.len and !isAsciiAlpha(title[i])) : (i += 1) {}
        const st = i;
        while (i < title.len and isAsciiAlpha(title[i])) : (i += 1) {}
        const len = i - st;
        if (len >= 4 and len <= 48 and len > best_len) {
            best_len = len;
            best_h = hashWordLower(title[st..i]);
        }
    }
    return best_h;
}

fn swapRemoveU32(list: *std.ArrayList(u32), val: u32) void {
    for (list.items, 0..) |x, idx| {
        if (x == val) {
            _ = list.swapRemove(idx);
            return;
        }
    }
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
    // N40/N40b exact sublinear inverted indices (4-gram -> slots, word -> slots, canonical title anchor -> slots) + access counter
    gram_postings: std.AutoHashMap(u32, std.ArrayList(u32)),
    word_postings: std.AutoHashMap(u32, std.ArrayList(u32)),
    title_word_postings: std.AutoHashMap(u32, std.ArrayList(u32)),
    title_fallback_slots: std.ArrayList(u32),
    slot_title_anchor: []u32,
    slot_title_fallback: []bool,
    access_counts: []u32,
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
    // N40 2-level coarse-to-fine spherical IVF index + EVT cross-retriever reranker / negative-rejection gate
    ivf_clusters: usize = 0,
    ivf_nprobe: usize = 0,
    emb_ivf: IvfIndex = .{},
    mv_ivf: IvfIndex = .{},
    /// N40 enable top-K cross-retriever reranking + EVT scale-aware negative-rejection gate in `queryMvEntSem`.
    rerank: bool = false,
    /// N40 EVT Z-threshold scale factor (`0.85` default; adds `evt_scale * (sqrt(2 ln N) - sqrt(2 ln 256))`).
    evt_scale: f32 = 0.85,
    /// N43 optional unified learned `MemController` replacing hand-tuned rerank/admit/hop thresholds.
    ctrl: ?*const ctrlmod.MemController = null,
    ctrl_admit_thresh_override: ?f32 = null,
    ctrl_hop_thresh_override: ?f32 = null,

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
        const slot_title_anchor = try gpa.alloc(u32, cap);
        errdefer gpa.free(slot_title_anchor);
        const slot_title_fallback = try gpa.alloc(bool, cap);
        errdefer gpa.free(slot_title_fallback);
        const access_counts = try gpa.alloc(u32, cap);
        errdefer gpa.free(access_counts);
        @memset(lens, 0);
        @memset(gens, 0);
        @memset(word_lens, 0);
        @memset(slot_title_anchor, 0);
        @memset(slot_title_fallback, false);
        @memset(access_counts, 0);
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
            .gram_postings = std.AutoHashMap(u32, std.ArrayList(u32)).init(gpa),
            .word_postings = std.AutoHashMap(u32, std.ArrayList(u32)).init(gpa),
            .title_word_postings = std.AutoHashMap(u32, std.ArrayList(u32)).init(gpa),
            .title_fallback_slots = .empty,
            .slot_title_anchor = slot_title_anchor,
            .slot_title_fallback = slot_title_fallback,
            .access_counts = access_counts,
        };
    }

    pub fn deinit(self: *Store) void {
        self.emb_ivf.deinit(self.gpa);
        self.mv_ivf.deinit(self.gpa);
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
        {
            var git = self.gram_postings.valueIterator();
            while (git.next()) |lst| lst.deinit(self.gpa);
            self.gram_postings.deinit();
        }
        {
            var wit = self.word_postings.valueIterator();
            while (wit.next()) |lst| lst.deinit(self.gpa);
            self.word_postings.deinit();
        }
        {
            var tit = self.title_word_postings.valueIterator();
            while (tit.next()) |lst| lst.deinit(self.gpa);
            self.title_word_postings.deinit();
        }
        self.title_fallback_slots.deinit(self.gpa);
        self.gpa.free(self.access_counts);
        self.gpa.free(self.slot_title_fallback);
        self.gpa.free(self.slot_title_anchor);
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

    /// N40 configure 2-level coarse-to-fine spherical IVF index (`n_clusters` centroids, `n_probe` probed per query).
    pub fn initIvf(self: *Store, n_clusters: usize, n_probe: usize) !void {
        self.emb_ivf.deinit(self.gpa);
        self.mv_ivf.deinit(self.gpa);
        self.ivf_clusters = n_clusters;
        self.ivf_nprobe = if (n_clusters == 0) 0 else (if (n_probe > 0) @min(n_probe, n_clusters) else @max(@as(usize, 4), @min(n_clusters, (n_clusters + 7) / 8)));
        if (n_clusters == 0) return;
        if (self.emb_dim > 0) {
            self.emb_ivf = try IvfIndex.init(self.gpa, n_clusters, self.emb_dim, self.cap);
        }
        if (self.mv_k > 0 and self.mv_dim > 0) {
            self.mv_ivf = try IvfIndex.init(self.gpa, n_clusters, self.mv_dim, self.cap * self.mv_k);
        }
        try self.rebuildIvf(3, 40);
    }

    /// N40 fast deterministic spherical k-means++ rebuild of `emb_ivf` and `mv_ivf` over all valid int8 vectors.
    pub fn rebuildIvf(self: *Store, iters: usize, seed: u64) !void {
        if (self.ivf_clusters == 0) return;
        var rng = Rng.init(seed);

        // 1. Rebuild doc-mean embedding IVF
        if (self.emb_ivf.enabled() and self.emb_dim > 0 and self.emb_count > 0) {
            const d = self.emb_dim;
            const C = @min(self.emb_ivf.n_clusters, self.emb_count);
            var valid_slots: std.ArrayList(usize) = .empty;
            defer valid_slots.deinit(self.gpa);
            try valid_slots.ensureTotalCapacity(self.gpa, self.emb_count);
            for (0..self.n) |s| {
                if (self.emb_valid[s]) valid_slots.appendAssumeCapacity(s);
            }
            const nv = valid_slots.items.len;
            if (nv > 0) {
                // Reset links
                @memset(self.emb_ivf.head, -1);
                @memset(self.emb_ivf.list_len, 0);
                @memset(self.emb_ivf.item_cluster, -1);
                @memset(self.emb_ivf.prev_item, -1);
                @memset(self.emb_ivf.next_item, -1);
                self.emb_ivf.n_indexed = 0;
                self.emb_ivf.n_active = C;

                // Sample up to 2048 slots for fast k-means++ seeding
                const n_seed = @min(nv, 2048);
                const seed_slots = try self.gpa.alloc(usize, n_seed);
                defer self.gpa.free(seed_slots);
                const stride = @max(@as(usize, 1), nv / n_seed);
                for (0..n_seed) |si| seed_slots[si] = valid_slots.items[(si * stride) % nv];

                const min_dist = try self.gpa.alloc(f32, n_seed);
                defer self.gpa.free(min_dist);
                @memset(min_dist, 2.0);
                var tmp_v: [2048]f32 = undefined;
                const tv = tmp_v[0..d];

                // First centroid uniformly from seed_slots
                var pick_idx: usize = @intCast(rng.below(n_seed));
                for (0..C) |ci| {
                    const s_pick = seed_slots[pick_idx];
                    self.dequantUnitEmbed(s_pick, tv);
                    @memcpy(self.emb_ivf.centroids[ci * d ..][0..d], tv);
                    self.emb_ivf.centroid_counts[ci] = 1;
                    if (ci + 1 < C) {
                        var sum_d: f64 = 0;
                        const cent = self.emb_ivf.centroids[ci * d ..][0..d];
                        for (seed_slots, 0..) |ss, si| {
                            const sc = self.emb_scale[ss];
                            const sq = self.emb_q[ss * d ..][0..d];
                            const cos = dotF32I8(cent, sq, sc);
                            const dist = @max(@as(f32, 0.0), 1.0 - cos);
                            if (dist < min_dist[si]) min_dist[si] = dist;
                            sum_d += @as(f64, min_dist[si]);
                        }
                        if (sum_d <= 1e-12) {
                            pick_idx = (pick_idx + 1) % n_seed;
                        } else {
                            var u = rng.uniform() * sum_d;
                            pick_idx = n_seed - 1;
                            for (min_dist, 0..) |md, si| {
                                u -= @as(f64, md);
                                if (u <= 0.0) {
                                    pick_idx = si;
                                    break;
                                }
                            }
                        }
                    }
                }

                // Lloyd's refinement passes
                const sums = try self.gpa.alloc(f32, C * d);
                defer self.gpa.free(sums);
                const cnts = try self.gpa.alloc(u32, C);
                defer self.gpa.free(cnts);
                const assign = try self.gpa.alloc(u32, nv);
                defer self.gpa.free(assign);
                const n_it = @max(@as(usize, 1), iters);
                for (0..n_it) |it| {
                    @memset(sums, 0);
                    @memset(cnts, 0);
                    for (valid_slots.items, 0..) |s, vi| {
                        const sc = self.emb_scale[s];
                        const sq = self.emb_q[s * d ..][0..d];
                        var bc: usize = 0;
                        var bsim: f32 = -2.0;
                        for (0..C) |c| {
                            const sim = dotF32I8(self.emb_ivf.centroids[c * d ..][0..d], sq, sc);
                            if (sim > bsim) {
                                bsim = sim;
                                bc = c;
                            }
                        }
                        assign[vi] = @intCast(bc);
                        cnts[bc] += 1;
                        if (it + 1 < n_it) {
                            const acc = sums[bc * d ..][0..d];
                            for (0..d) |j| acc[j] += @as(f32, @floatFromInt(sq[j])) * sc;
                        }
                    }
                    if (it + 1 < n_it) {
                        for (0..C) |c| {
                            if (cnts[c] == 0) continue;
                            const acc = sums[c * d ..][0..d];
                            var nsq: f64 = 0;
                            for (acc) |v| nsq += @as(f64, v) * @as(f64, v);
                            if (nsq > 1e-12) {
                                const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
                                const dst = self.emb_ivf.centroids[c * d ..][0..d];
                                for (0..d) |j| dst[j] = acc[j] * inv_n;
                            }
                            self.emb_ivf.centroid_counts[c] = cnts[c];
                        }
                    }
                }
                for (valid_slots.items, 0..) |s, vi| {
                    self.emb_ivf.linkItem(s, assign[vi]);
                }
                for (0..C) |c| self.emb_ivf.centroid_counts[c] = cnts[c];
                self.emb_ivf.inserts_since_rebuild = 0;
            }
        }

        // 2. Rebuild multi-vector chunk IVF
        if (self.mv_ivf.enabled() and self.mv_k > 0 and self.mv_dim > 0) {
            const d = self.mv_dim;
            const K = self.mv_k;
            var valid_items: std.ArrayList(usize) = .empty;
            defer valid_items.deinit(self.gpa);
            for (0..self.n) |s| {
                const ks: usize = self.mv_count[s];
                for (0..ks) |ki| {
                    if (self.mv_scale[s * K + ki] > 0.0) try valid_items.append(self.gpa, s * K + ki);
                }
            }
            const nv = valid_items.items.len;
            if (nv > 0) {
                const C = @min(self.mv_ivf.n_clusters, nv);
                @memset(self.mv_ivf.head, -1);
                @memset(self.mv_ivf.list_len, 0);
                @memset(self.mv_ivf.item_cluster, -1);
                @memset(self.mv_ivf.prev_item, -1);
                @memset(self.mv_ivf.next_item, -1);
                self.mv_ivf.n_indexed = 0;
                self.mv_ivf.n_active = C;

                const n_seed = @min(nv, 2048);
                const seed_items = try self.gpa.alloc(usize, n_seed);
                defer self.gpa.free(seed_items);
                const stride = @max(@as(usize, 1), nv / n_seed);
                for (0..n_seed) |si| seed_items[si] = valid_items.items[(si * stride) % nv];

                const min_dist = try self.gpa.alloc(f32, n_seed);
                defer self.gpa.free(min_dist);
                @memset(min_dist, 2.0);
                var tmp_v: [2048]f32 = undefined;
                const tv = tmp_v[0..d];

                var pick_idx: usize = @intCast(rng.below(n_seed));
                for (0..C) |ci| {
                    const it_pick = seed_items[pick_idx];
                    self.dequantUnitMv(it_pick, tv);
                    @memcpy(self.mv_ivf.centroids[ci * d ..][0..d], tv);
                    self.mv_ivf.centroid_counts[ci] = 1;
                    if (ci + 1 < C) {
                        var sum_d: f64 = 0;
                        const cent = self.mv_ivf.centroids[ci * d ..][0..d];
                        for (seed_items, 0..) |it_s, si| {
                            const sc = self.mv_scale[it_s];
                            const dq = self.mv_q[it_s * d ..][0..d];
                            const cos = dotF32I8(cent, dq, sc);
                            const dist = @max(@as(f32, 0.0), 1.0 - cos);
                            if (dist < min_dist[si]) min_dist[si] = dist;
                            sum_d += @as(f64, min_dist[si]);
                        }
                        if (sum_d <= 1e-12) {
                            pick_idx = (pick_idx + 1) % n_seed;
                        } else {
                            var u = rng.uniform() * sum_d;
                            pick_idx = n_seed - 1;
                            for (min_dist, 0..) |md, si| {
                                u -= @as(f64, md);
                                if (u <= 0.0) {
                                    pick_idx = si;
                                    break;
                                }
                            }
                        }
                    }
                }

                const sums = try self.gpa.alloc(f32, C * d);
                defer self.gpa.free(sums);
                const cnts = try self.gpa.alloc(u32, C);
                defer self.gpa.free(cnts);
                const assign = try self.gpa.alloc(u32, nv);
                defer self.gpa.free(assign);
                const n_it = @max(@as(usize, 1), iters);
                for (0..n_it) |it| {
                    @memset(sums, 0);
                    @memset(cnts, 0);
                    for (valid_items.items, 0..) |item_id, vi| {
                        const sc = self.mv_scale[item_id];
                        const dq = self.mv_q[item_id * d ..][0..d];
                        var bc: usize = 0;
                        var bsim: f32 = -2.0;
                        for (0..C) |c| {
                            const sim = dotF32I8(self.mv_ivf.centroids[c * d ..][0..d], dq, sc);
                            if (sim > bsim) {
                                bsim = sim;
                                bc = c;
                            }
                        }
                        assign[vi] = @intCast(bc);
                        cnts[bc] += 1;
                        if (it + 1 < n_it) {
                            const acc = sums[bc * d ..][0..d];
                            for (0..d) |j| acc[j] += @as(f32, @floatFromInt(dq[j])) * sc;
                        }
                    }
                    if (it + 1 < n_it) {
                        for (0..C) |c| {
                            if (cnts[c] == 0) continue;
                            const acc = sums[c * d ..][0..d];
                            var nsq: f64 = 0;
                            for (acc) |v| nsq += @as(f64, v) * @as(f64, v);
                            if (nsq > 1e-12) {
                                const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
                                const dst = self.mv_ivf.centroids[c * d ..][0..d];
                                for (0..d) |j| dst[j] = acc[j] * inv_n;
                            }
                            self.mv_ivf.centroid_counts[c] = cnts[c];
                        }
                    }
                }
                for (valid_items.items, 0..) |item_id, vi| {
                    self.mv_ivf.linkItem(item_id, assign[vi]);
                }
                for (0..C) |c| self.mv_ivf.centroid_counts[c] = cnts[c];
                self.mv_ivf.inserts_since_rebuild = 0;
            }
        }
    }

    fn dequantUnitEmbed(self: *const Store, slot: usize, out: []f32) void {
        const d = self.emb_dim;
        const sc = self.emb_scale[slot];
        const sq = self.emb_q[slot * d ..][0..d];
        var nsq: f64 = 0;
        for (0..d) |j| {
            const v = @as(f32, @floatFromInt(sq[j])) * sc;
            out[j] = v;
            nsq += @as(f64, v) * @as(f64, v);
        }
        if (nsq > 1e-12) {
            const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
            for (0..d) |j| out[j] *= inv_n;
        }
    }

    fn dequantUnitMv(self: *const Store, item_id: usize, out: []f32) void {
        const d = self.mv_dim;
        const sc = self.mv_scale[item_id];
        const dq = self.mv_q[item_id * d ..][0..d];
        var nsq: f64 = 0;
        for (0..d) |j| {
            const v = @as(f32, @floatFromInt(dq[j])) * sc;
            out[j] = v;
            nsq += @as(f64, v) * @as(f64, v);
        }
        if (nsq > 1e-12) {
            const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
            for (0..d) |j| out[j] *= inv_n;
        }
    }

    /// N40 inspect which slot (if any) will be evicted when calling `add(doc, tag, is_intro)`.
    /// Returns `null` if no existing episode will be evicted (free capacity, same-world refresh, or non-intro).
    pub fn peekEvictionVictim(self: *const Store, tag: u32, is_intro: bool) ?usize {
        if (self.cap == 0) return null;
        return switch (self.policy) {
            .fifo => if (self.n == self.cap) self.next else null,
            .intros => blk: {
                if (self.tag_map.contains(tag) or !is_intro or self.n < self.cap) break :blk null;
                var lru: usize = 0;
                for (1..self.n) |s| {
                    if (self.used[s] < self.used[lru]) lru = s;
                }
                break :blk lru;
            },
        };
    }

    /// N40 record a retrieval/reference hit on `tag` for utility-aware eviction tracking.
    pub fn recordAccess(self: *Store, tag: u32) void {
        if (self.tag_map.get(tag)) |s| {
            self.access_counts[s] +|= 1;
        }
    }

    pub fn slotAccessCount(self: *const Store, s: usize) u32 {
        return if (s < self.n) self.access_counts[s] else 0;
    }

    pub fn slotAge(self: *const Store, s: usize) u64 {
        return if (s < self.n) self.gen_counter -| self.gens[s] else 0;
    }

    pub fn slotData(self: *const Store, s: usize) []const u8 {
        return self.slotSlice(s);
    }

    pub fn slotTag(self: *const Store, s: usize) u32 {
        return self.tags[s];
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
        if (self.ivf_clusters > 0) {
            self.emb_ivf.deinit(self.gpa);
            self.emb_ivf = try IvfIndex.init(self.gpa, self.ivf_clusters, dim, self.cap);
        }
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
            if (self.emb_ivf.enabled()) self.emb_ivf.removeItem(slot);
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
        if (self.emb_ivf.enabled() and sc > 0.0) {
            var u_buf: [2048]f32 = undefined;
            self.dequantUnitEmbed(slot, u_buf[0..d]);
            self.emb_ivf.insertUnitVec(slot, u_buf[0..d]);
        }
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
        if (self.ivf_clusters > 0) {
            self.mv_ivf.deinit(self.gpa);
            self.mv_ivf = try IvfIndex.init(self.gpa, self.ivf_clusters, dim, self.cap * k_max);
        }
    }

    /// N31 store up to `mv_k` unit-normalized int8-quantized high-surprisal chunk vectors for `slot`.
    pub fn setSlotMultiVec(self: *Store, slot: usize, vecs: []const f32, n_vecs: usize) void {
        const d = self.mv_dim;
        const K = self.mv_k;
        std.debug.assert(d > 0 and K > 0 and slot < self.cap);
        if (self.mv_ivf.enabled()) {
            const old_ks: usize = self.mv_count[slot];
            for (0..old_ks) |ki| self.mv_ivf.removeItem(slot * K + ki);
        }
        const n_use = @min(n_vecs, K);
        self.mv_count[slot] = @intCast(n_use);
        var u_buf: [2048]f32 = undefined;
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
            if (self.mv_ivf.enabled() and sc > 0.0) {
                self.dequantUnitMv(slot * K + ki, u_buf[0..d]);
                self.mv_ivf.insertUnitVec(slot * K + ki, u_buf[0..d]);
            }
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

    /// N40 top-K candidate entry returned by sublinear IVF / SIMD scans for cross-retriever reranking.
    pub const Cand = struct {
        slot: usize,
        sim: f32,
    };

    /// N40 top-8 candidates + unbiased corpus background statistics.
    pub const TopKResult = struct {
        detail: ScoreDetail,
        top: [8]Cand,
        top_n: usize,
    };

    fn insertTopK(top: *[8]Cand, top_n: *usize, slot: usize, sim: f32) void {
        const n_cur = top_n.*;
        for (top[0..n_cur]) |c| {
            if (c.slot == slot) return;
        }
        if (n_cur < 8) {
            var pos = n_cur;
            while (pos > 0 and (sim > top[pos - 1].sim or (sim == top[pos - 1].sim and slot < top[pos - 1].slot))) : (pos -= 1) {
                top[pos] = top[pos - 1];
            }
            top[pos] = .{ .slot = slot, .sim = sim };
            top_n.* = n_cur + 1;
        } else if (sim > top[7].sim or (sim == top[7].sim and slot < top[7].slot)) {
            var pos: usize = 7;
            while (pos > 0 and (sim > top[pos - 1].sim or (sim == top[pos - 1].sim and slot < top[pos - 1].slot))) : (pos -= 1) {
                top[pos] = top[pos - 1];
            }
            top[pos] = .{ .slot = slot, .sim = sim };
        }
    }

    fn makeMatch(self: *const Store, s: usize, sim: f32) SlotMatch {
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = sim, .conf = 1.0 };
    }

    fn makeMatchConf(self: *const Store, s: usize, sim: f32, conf: f32) SlotMatch {
        return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = sim, .conf = conf };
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

    fn finalizeScoreDetailBg(best_slot: usize, best_sim: f32, second_sim: f32, bg_samps: []const Cand) ScoreDetail {
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        var cnt: usize = 0;
        for (bg_samps) |c| {
            if (c.slot == best_slot) continue;
            const v: f64 = c.sim;
            sum += v;
            sumsq += v * v;
            cnt += 1;
        }
        var bg_mean: f32 = 0.0;
        var bg_std: f32 = 0.25;
        if (cnt >= 2) {
            const nf: f64 = @floatFromInt(cnt);
            const mu = sum / nf;
            const var_raw = sumsq / nf - mu * mu;
            bg_mean = @floatCast(mu);
            bg_std = @max(@as(f32, @floatCast(@sqrt(@max(0.0, var_raw)))), 0.02);
        }
        const z_score: f32 = (best_sim - bg_mean) / bg_std;
        const z_margin: f32 = if (second_sim > -1.5) (best_sim - second_sim) / bg_std else z_score;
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

    /// N35/N40 compute doc-mean centered cosine of `q_vec` against a single slot `s` (SIMD-accelerated).
    fn evalEmbedAtSlot(self: *const Store, q_vec: []const f32, s: usize) ?f32 {
        const d = self.emb_dim;
        if (d == 0 or self.emb_count == 0 or q_vec.len != d or s >= self.n or !self.emb_valid[s]) return null;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
        var mu_buf: [2048]f32 = undefined;
        var qc_buf: [2048]f32 = undefined;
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
        const dn = dotAndNormSqI8(qc, mu, self.emb_q[s * d ..][0..d], self.emb_scale[s], self.emb_precentered);
        if (dn.nsq <= 1e-12) return null;
        return @floatCast(dn.dot * inv_qn / @sqrt(dn.nsq));
    }

    /// N40 SIMD + optional 2-level IVF top-8 doc-mean embedding scorer with unbiased corpus background stats.
    pub fn scoreEmbedTopKExcluding(self: *const Store, q_vec: []const f32, exclude_tags: []const u32, skip_same_title: bool) ?TopKResult {
        const d = self.emb_dim;
        if (d == 0 or self.emb_count == 0 or q_vec.len != d) return null;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(self.emb_count));
        var mu_buf: [2048]f32 = undefined;
        var qc_buf: [2048]f32 = undefined;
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

        var top: [8]Cand = @splat(.{ .slot = 0, .sim = -2.0 });
        var top_n: usize = 0;

        // Sublinear 2-level IVF path (only when precentered unit-sphere geometry matches IVF centroids)
        if (self.emb_precentered and self.emb_ivf.enabled() and self.ivf_nprobe > 0 and self.emb_ivf.n_active > self.ivf_nprobe and self.n >= 128) {
            var q_unit_buf: [2048]f32 = undefined;
            const q_unit = q_unit_buf[0..d];
            const inv_qn32: f32 = @floatCast(inv_qn);
            for (0..d) |j| q_unit[j] = qc[j] * inv_qn32;
            var probes: [64]usize = undefined;
            const np = self.emb_ivf.topProbes(q_unit, self.ivf_nprobe, &probes);
            for (probes[0..np]) |c| {
                var cur = self.emb_ivf.head[c];
                while (cur >= 0) {
                    const s: usize = @intCast(cur);
                    cur = self.emb_ivf.next_item[s];
                    if (s >= self.n or !self.emb_valid[s]) continue;
                    if (exclude_tags.len > 0 and tagInSlice(self.tags[s], exclude_tags)) continue;
                    if (skip_same_title and exclude_tags.len > 0) {
                        if (extractSlotTitle(self.slotBody(s))) |st| {
                            if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                        }
                    }
                    const dn = dotAndNormSqI8(qc, mu, self.emb_q[s * d ..][0..d], self.emb_scale[s], true);
                    if (dn.nsq <= 1e-12) continue;
                    const cos: f32 = @floatCast(dn.dot * inv_qn / @sqrt(dn.nsq));
                    insertTopK(&top, &top_n, s, cos);
                }
            }
            // Unbiased corpus background sample (strided across 0..self.n so bg_mean/bg_std are never probe-biased)
            var bg_samps: [128]Cand = undefined;
            var n_bg: usize = 0;
            const step = @max(@as(usize, 1), self.n / bg_samps.len);
            var s_bg: usize = 0;
            while (s_bg < self.n and n_bg < bg_samps.len) : (s_bg += step) {
                if (!self.emb_valid[s_bg]) continue;
                if (exclude_tags.len > 0 and tagInSlice(self.tags[s_bg], exclude_tags)) continue;
                if (skip_same_title and exclude_tags.len > 0) {
                    if (extractSlotTitle(self.slotBody(s_bg))) |st| {
                        if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                    }
                }
                const dn = dotAndNormSqI8(qc, mu, self.emb_q[s_bg * d ..][0..d], self.emb_scale[s_bg], true);
                if (dn.nsq <= 1e-12) continue;
                const cos: f32 = @floatCast(dn.dot * inv_qn / @sqrt(dn.nsq));
                bg_samps[n_bg] = .{ .slot = s_bg, .sim = cos };
                n_bg += 1;
                insertTopK(&top, &top_n, s_bg, cos);
            }
            if (top_n == 0) return null;
            const second_sim: f32 = if (top_n >= 2) top[1].sim else -2.0;
            return .{
                .detail = finalizeScoreDetailBg(top[0].slot, top[0].sim, second_sim, bg_samps[0..n_bg]),
                .top = top,
                .top_n = top_n,
            };
        }

        // Exact SIMD full scan
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        var valid_n: usize = 0;
        for (0..self.n) |s| {
            if (!self.emb_valid[s]) continue;
            if (exclude_tags.len > 0 and tagInSlice(self.tags[s], exclude_tags)) continue;
            if (skip_same_title and exclude_tags.len > 0) {
                if (extractSlotTitle(self.slotBody(s))) |st| {
                    if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                }
            }
            const dn = dotAndNormSqI8(qc, mu, self.emb_q[s * d ..][0..d], self.emb_scale[s], self.emb_precentered);
            if (dn.nsq <= 1e-12) continue;
            const cos: f32 = @floatCast(dn.dot * inv_qn / @sqrt(dn.nsq));
            const cf: f64 = cos;
            sum += cf;
            sumsq += cf * cf;
            valid_n += 1;
            insertTopK(&top, &top_n, s, cos);
        }
        if (top_n == 0) return null;
        const second_sim: f32 = if (top_n >= 2) top[1].sim else -2.0;
        return .{
            .detail = finalizeScoreDetail(top[0].slot, top[0].sim, second_sim, valid_n, sum, sumsq),
            .top = top,
            .top_n = top_n,
        };
    }

    /// N35 scan valid doc-mean embeddings (SIMD + optional IVF) and return top-1, top-2, and background-excluded Z statistics.
    pub fn scoreEmbedDetailed(self: *const Store, q_vec: []const f32) ?ScoreDetail {
        const res = self.scoreEmbedTopKExcluding(q_vec, &.{}, false) orelse return null;
        return res.detail;
    }

    fn evalMultiVecNormSlot(self: *const Store, q_norm: []const f32, q_valid: usize, s: usize) f32 {
        const d = self.mv_dim;
        const K = self.mv_k;
        const ks: usize = self.mv_count[s];
        if (ks == 0) return -2.0;
        var sum_max: f32 = 0;
        for (0..q_valid) |qi| {
            const qv = q_norm[qi * d ..][0..d];
            var mx: f32 = -2.0;
            for (0..ks) |kj| {
                const sc = self.mv_scale[s * K + kj];
                if (sc <= 0.0) continue;
                const dot = dotF32I8(qv, self.mv_q[(s * K + kj) * d ..][0..d], sc);
                if (dot > mx) mx = dot;
            }
            if (mx > -1.5) sum_max += mx;
        }
        return sum_max / @as(f32, @floatFromInt(q_valid));
    }

    /// N40 fraction of query chunks matching slot `s` above `thresh` (multi-chunk consistency guard).
    fn evalMultiVecChunkCov(self: *const Store, q_vecs: []const f32, n_q: usize, s: usize, thresh: f32) f32 {
        const d = self.mv_dim;
        const K = self.mv_k;
        if (s >= self.n or d == 0 or K == 0 or n_q == 0) return 0.0;
        const ks: usize = self.mv_count[s];
        if (ks == 0) return 0.0;
        const nq = @min(n_q, 16);
        var q_buf: [2048]f32 = undefined;
        std.debug.assert(d <= q_buf.len);
        var q_valid: usize = 0;
        var hits: usize = 0;
        for (0..nq) |i| {
            const src = q_vecs[i * d ..][0..d];
            var nsq: f64 = 0;
            for (src) |v| nsq += @as(f64, v) * @as(f64, v);
            if (nsq <= 1e-12) continue;
            const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
            const qv = q_buf[0..d];
            for (0..d) |j| qv[j] = src[j] * inv_n;
            q_valid += 1;
            var mx: f32 = -2.0;
            for (0..ks) |kj| {
                const sc = self.mv_scale[s * K + kj];
                if (sc <= 0.0) continue;
                const dot = dotF32I8(qv, self.mv_q[(s * K + kj) * d ..][0..d], sc);
                if (dot > mx) mx = dot;
            }
            if (mx >= thresh) hits += 1;
        }
        return if (q_valid > 0) @as(f32, @floatFromInt(hits)) / @as(f32, @floatFromInt(q_valid)) else 0.0;
    }

    /// N35/N40 compute ColBERT MaxSim of `q_vecs` against a single slot `s` (SIMD-accelerated).
    fn evalMultiVecAtSlot(self: *const Store, q_vecs: []const f32, n_q: usize, s: usize) ?f32 {
        const d = self.mv_dim;
        const K = self.mv_k;
        if (s >= self.n or d == 0 or K == 0 or n_q == 0) return null;
        if (self.mv_count[s] == 0) return null;
        const nq = @min(n_q, 16);
        var q_norm: [16 * 2048]f32 = undefined;
        std.debug.assert(d <= 2048);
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
        return self.evalMultiVecNormSlot(q_norm[0 .. q_valid * d], q_valid, s);
    }

    /// N40 SIMD + optional 2-level IVF top-8 multi-vector MaxSim scorer with unbiased corpus background stats.
    pub fn scoreMultiVecTopKExcluding(
        self: *const Store,
        q_vecs: []const f32,
        n_q: usize,
        q_vec_opt: ?[]const f32,
        exclude_tags: []const u32,
        skip_same_title: bool,
    ) ?TopKResult {
        const d = self.mv_dim;
        const K = self.mv_k;
        if (self.n == 0 or d == 0 or K == 0 or n_q == 0) return null;
        const nq = @min(n_q, 16);
        var q_norm: [16 * 2048]f32 = undefined;
        std.debug.assert(d <= 2048);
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

        var top: [8]Cand = @splat(.{ .slot = 0, .sim = -2.0 });
        var top_n: usize = 0;

        // Sublinear 2-level PLAID/ColBERT centroid-MaxSim IVF path (bitset deduplication covers up to 65,536 episodes)
        if (self.mv_ivf.enabled() and self.ivf_nprobe > 0 and self.mv_ivf.n_active > self.ivf_nprobe and self.n >= 128 and self.n <= 65536) {
            const p_ch: usize = @max(@as(usize, 2), (self.ivf_nprobe + q_valid - 1) / q_valid);
            var probes: [64]usize = undefined;
            var probe_sims: [64]f32 = undefined;

            // Stage 1: Accumulate zero-dot-product centroid-MaxSim approximate scores over probed chunk clusters
            const HTCap: usize = 8192;
            var ht_slot: [HTCap]u32 = @splat(0xFFFFFFFF);
            var ht_sum: [HTCap]f32 = @splat(0);
            var ht_qmax: [HTCap]f32 = @splat(0);
            var ht_last_q: [HTCap]u8 = @splat(0xFF);
            var touched: [6144]u16 = undefined;
            var n_touched: usize = 0;

            for (0..q_valid) |qi| {
                const qv = q_norm[qi * d ..][0..d];
                const np = self.mv_ivf.topProbesWithSims(qv, p_ch, &probes, &probe_sims);
                const qi_u8: u8 = @intCast(qi);
                for (0..np) |pi| {
                    const c = probes[pi];
                    const csim: f32 = @max(@as(f32, 0.0), probe_sims[pi]);
                    var cur = self.mv_ivf.head[c];
                    while (cur >= 0) {
                        const item_id: usize = @intCast(cur);
                        cur = self.mv_ivf.next_item[item_id];
                        const s = item_id / K;
                        if (s >= self.n or self.mv_count[s] == 0) continue;
                        const s_u32: u32 = @intCast(s);
                        var pos: usize = @intCast((s_u32 *% 2654435761) & (HTCap - 1));
                        var pr: usize = 0;
                        while (pr < 64) : (pr += 1) {
                            const cur_s = ht_slot[pos];
                            if (cur_s == s_u32) {
                                if (ht_last_q[pos] == qi_u8) {
                                    if (csim > ht_qmax[pos]) {
                                        ht_sum[pos] += (csim - ht_qmax[pos]);
                                        ht_qmax[pos] = csim;
                                    }
                                } else {
                                    ht_last_q[pos] = qi_u8;
                                    ht_qmax[pos] = csim;
                                    ht_sum[pos] += csim;
                                }
                                break;
                            }
                            if (cur_s == 0xFFFFFFFF) {
                                if (n_touched < touched.len) {
                                    ht_slot[pos] = s_u32;
                                    ht_last_q[pos] = qi_u8;
                                    ht_qmax[pos] = csim;
                                    ht_sum[pos] = csim;
                                    touched[n_touched] = @intCast(pos);
                                    n_touched += 1;
                                }
                                break;
                            }
                            pos = (pos + 1) & (HTCap - 1);
                        }
                    }
                }
            }

            // Stage 2: Exact SIMD MaxSim evaluation on the top-384 centroid-MaxSim shortlist
            var approx_buf: [6144]Cand = undefined;
            for (0..n_touched) |ti| {
                const pos: usize = touched[ti];
                approx_buf[ti] = .{ .slot = ht_slot[pos], .sim = ht_sum[pos] };
            }
            const shortlist_budget: usize = 384;
            if (n_touched > shortlist_budget) {
                const approx_slice = approx_buf[0..n_touched];
                std.sort.pdq(Cand, approx_slice, {}, struct {
                    fn gt(_: void, a: Cand, b: Cand) bool {
                        return a.sim > b.sim or (a.sim == b.sim and a.slot < b.slot);
                    }
                }.gt);
            }
            var visited: [1024]u64 = @splat(0);
            var n_eval: usize = 0;
            for (approx_buf[0..n_touched]) |cand| {
                if (n_eval >= shortlist_budget) break;
                const s = cand.slot;
                const w_idx = s >> 6;
                const bit = @as(u64, 1) << @intCast(s & 63);
                if ((visited[w_idx] & bit) != 0) continue;
                visited[w_idx] |= bit;
                if (exclude_tags.len > 0 and tagInSlice(self.tags[s], exclude_tags)) continue;
                if (skip_same_title and exclude_tags.len > 0) {
                    if (extractSlotTitle(self.slotBody(s))) |st| {
                        if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                    }
                }
                const sim = self.evalMultiVecNormSlot(q_norm[0 .. q_valid * d], q_valid, s);
                insertTopK(&top, &top_n, s, sim);
                n_eval += 1;
            }
            // Cross-index recall boost: evaluate up to 128 unvisited slots from top doc-embed IVF clusters
            if (q_vec_opt) |qv_doc| {
                if (self.emb_precentered and self.emb_ivf.enabled() and self.emb_dim == qv_doc.len and self.emb_ivf.n_active > 0) {
                    var q_u: [2048]f32 = undefined;
                    var nsq: f64 = 0;
                    for (qv_doc) |v| nsq += @as(f64, v) * @as(f64, v);
                    if (nsq > 1e-12) {
                        const inv_n: f32 = @floatCast(1.0 / @sqrt(nsq));
                        for (0..qv_doc.len) |j| q_u[j] = qv_doc[j] * inv_n;
                        const p_doc = @min(@as(usize, 4), p_ch);
                        const np = self.emb_ivf.topProbes(q_u[0..qv_doc.len], p_doc, &probes);
                        var n_doc_eval: usize = 0;
                        for (probes[0..np]) |c| {
                            if (n_doc_eval >= 128) break;
                            var cur = self.emb_ivf.head[c];
                            while (cur >= 0 and n_doc_eval < 128) {
                                const s: usize = @intCast(cur);
                                cur = self.emb_ivf.next_item[s];
                                if (s >= self.n or self.mv_count[s] == 0) continue;
                                const w_idx = s >> 6;
                                const bit = @as(u64, 1) << @intCast(s & 63);
                                if ((visited[w_idx] & bit) != 0) continue;
                                visited[w_idx] |= bit;
                                if (exclude_tags.len > 0 and tagInSlice(self.tags[s], exclude_tags)) continue;
                                if (skip_same_title and exclude_tags.len > 0) {
                                    if (extractSlotTitle(self.slotBody(s))) |st| {
                                        if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                                    }
                                }
                                const sim = self.evalMultiVecNormSlot(q_norm[0 .. q_valid * d], q_valid, s);
                                insertTopK(&top, &top_n, s, sim);
                                n_doc_eval += 1;
                            }
                        }
                    }
                }
            }
            // Unbiased corpus background sample (strided across 0..self.n)
            var bg_samps: [96]Cand = undefined;
            var n_bg: usize = 0;
            const step = @max(@as(usize, 1), self.n / bg_samps.len);
            var s_bg: usize = 0;
            while (s_bg < self.n and n_bg < bg_samps.len) : (s_bg += step) {
                if (self.mv_count[s_bg] == 0) continue;
                if (exclude_tags.len > 0 and tagInSlice(self.tags[s_bg], exclude_tags)) continue;
                if (skip_same_title and exclude_tags.len > 0) {
                    if (extractSlotTitle(self.slotBody(s_bg))) |st| {
                        if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                    }
                }
                const sim = self.evalMultiVecNormSlot(q_norm[0 .. q_valid * d], q_valid, s_bg);
                bg_samps[n_bg] = .{ .slot = s_bg, .sim = sim };
                n_bg += 1;
                insertTopK(&top, &top_n, s_bg, sim);
            }
            if (top_n == 0) return null;
            const second_sim: f32 = if (top_n >= 2) top[1].sim else -2.0;
            return .{
                .detail = finalizeScoreDetailBg(top[0].slot, top[0].sim, second_sim, bg_samps[0..n_bg]),
                .top = top,
                .top_n = top_n,
            };
        }

        // Exact SIMD full scan
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        var valid_n: usize = 0;
        for (0..self.n) |s| {
            if (self.mv_count[s] == 0) continue;
            if (exclude_tags.len > 0 and tagInSlice(self.tags[s], exclude_tags)) continue;
            if (skip_same_title and exclude_tags.len > 0) {
                if (extractSlotTitle(self.slotBody(s))) |st| {
                    if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                }
            }
            const sim = self.evalMultiVecNormSlot(q_norm[0 .. q_valid * d], q_valid, s);
            const sf: f64 = sim;
            sum += sf;
            sumsq += sf * sf;
            valid_n += 1;
            insertTopK(&top, &top_n, s, sim);
        }
        if (top_n == 0) return null;
        const second_sim: f32 = if (top_n >= 2) top[1].sim else -2.0;
        return .{
            .detail = finalizeScoreDetail(top[0].slot, top[0].sim, second_sim, valid_n, sum, sumsq),
            .top = top,
            .top_n = top_n,
        };
    }

    /// N35 scan valid multi-vector slots (SIMD + optional IVF) and return top-1, top-2, and background-excluded Z statistics.
    pub fn scoreMultiVecDetailed(self: *const Store, q_vecs: []const f32, n_q: usize) ?ScoreDetail {
        const res = self.scoreMultiVecTopKExcluding(q_vecs, n_q, null, &.{}, false) orelse return null;
        return res.detail;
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

    /// N40 EVT-calibrated top-K cross-retriever reranker + negative-rejection gate:
    ///   1. Literal 4-gram (`queryContent`) & strong multi-entity IDF (`queryEntity`)
    ///   2. Merge top-8 `mv_embed` + top-8 `embed` candidates into a compact `<= 16` pool
    ///   3. Re-score every candidate jointly with `z_emb + z_mv + 1.5 * chunk_cov + 2.5 * min(ent_norm, 2.5)`
    ///   4. Admit only via EVT scale-aware (`sqrt(2 ln N)`) dual-consensus, entity-corroborated,
    ///      or cross-checked / chunk-covered extreme-spike gates -> cuts FP dramatically at 512..10K+ episodes!
    pub fn queryMvEntSemRerank(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) ?SlotMatch {
        if (self.n == 0) return null;
        if (self.queryContent(cue)) |m| return m;
        if (self.queryEntity(cue)) |m| return m;
        if (self.n < 8) return self.queryMvEntSemZ(cue, q_vec, q_mv, n_q_mv);

        const rmv_opt: ?TopKResult = if (q_mv) |qm| self.scoreMultiVecTopKExcluding(qm, n_q_mv, q_vec, &.{}, false) else null;
        const remb_opt: ?TopKResult = if (q_vec) |qv| self.scoreEmbedTopKExcluding(qv, &.{}, false) else null;
        if (rmv_opt == null and remb_opt == null) return self.queryEntSem(cue, q_vec);

        var pool: [16]usize = undefined;
        var pool_n: usize = 0;
        if (rmv_opt) |rmv| {
            for (rmv.top[0..rmv.top_n]) |c| {
                if (pool_n < pool.len) {
                    pool[pool_n] = c.slot;
                    pool_n += 1;
                }
            }
        }
        if (remb_opt) |remb| {
            for (remb.top[0..remb.top_n]) |c| {
                var dup = false;
                for (pool[0..pool_n]) |ps| {
                    if (ps == c.slot) {
                        dup = true;
                        break;
                    }
                }
                if (!dup and pool_n < pool.len) {
                    pool[pool_n] = c.slot;
                    pool_n += 1;
                }
            }
        }
        if (pool_n == 0) return null;

        // Extract rare query words once for cheap candidate-level entity corroboration
        var qw_h: [48]u32 = undefined;
        var qw_w: [48]f32 = undefined;
        var q_n: usize = 0;
        const max_df: u32 = if (self.n >= 20) @max(@as(u32, 3), @as(u32, @intCast(self.n / 20))) else @as(u32, @intCast(self.n));
        const n_docs_f: f64 = @floatFromInt(self.n + 2);
        const single_rare: f32 = @floatCast(@log(n_docs_f / 2.0));
        const inv_sr: f32 = 1.0 / @max(@as(f32, 1e-4), single_rare);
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

        const RerankRow = struct {
            slot: usize,
            sim_emb: f32,
            sim_mv: f32,
            z_emb: f32,
            z_mv: f32,
            cov: f32,
            ent_norm: f32,
            joint: f32,
        };
        var best: RerankRow = .{ .slot = 0, .sim_emb = 0, .sim_mv = 0, .z_emb = -10, .z_mv = -10, .cov = 0, .ent_norm = 0, .joint = -1e9 };
        var second_joint: f32 = -1e9;

        for (pool[0..pool_n]) |s| {
            const sim_emb: f32 = if (remb_opt) |re| (self.evalEmbedAtSlot(q_vec.?, s) orelse re.detail.bg_mean) else 0.0;
            const sim_mv: f32 = if (rmv_opt) |rm| (self.evalMultiVecAtSlot(q_mv.?, n_q_mv, s) orelse rm.detail.bg_mean) else 0.0;
            const z_emb: f32 = if (remb_opt) |re| (sim_emb - re.detail.bg_mean) / re.detail.bg_std else 0.0;
            const z_mv: f32 = if (rmv_opt) |rm| (sim_mv - rm.detail.bg_mean) / rm.detail.bg_std else 0.0;
            const cov: f32 = if (rmv_opt) |rm| self.evalMultiVecChunkCov(q_mv.?, n_q_mv, s, rm.detail.bg_mean + 2.0 * rm.detail.bg_std) else 0.0;
            var ent_idf: f32 = 0;
            if (q_n > 0) {
                const sw = self.words[s][0..self.word_lens[s]];
                for (0..q_n) |k| {
                    for (sw) |wh| {
                        if (wh == qw_h[k]) {
                            ent_idf += qw_w[k];
                            break;
                        }
                    }
                }
            }
            const ent_norm = ent_idf * inv_sr;
            const joint: f32 = std.math.clamp(z_emb, -2.0, 16.0) +
                std.math.clamp(z_mv, -2.0, 16.0) +
                1.5 * cov +
                2.5 * @min(ent_norm, 2.5);
            if (joint > best.joint) {
                second_joint = best.joint;
                best = .{
                    .slot = s,
                    .sim_emb = sim_emb,
                    .sim_mv = sim_mv,
                    .z_emb = z_emb,
                    .z_mv = z_mv,
                    .cov = cov,
                    .ent_norm = ent_norm,
                    .joint = joint,
                };
            } else if (joint > second_joint) {
                second_joint = joint;
            }
        }
        const joint_margin: f32 = if (pool_n >= 2) (best.joint - second_joint) else best.joint;
        const evt_b: f32 = evtZBonus(self.n, self.evt_scale);
        const z_base: f32 = if (self.z_admit > 0.0) self.z_admit else 4.5;
        const z_req: f32 = z_base + evt_b;

        // Gate (A): Dual-retriever consensus (both embed & mv_embed corroborate the same slot above EVT floor)
        const dual_ok = (remb_opt != null and rmv_opt != null) and
            best.z_emb >= (2.9 + 0.55 * evt_b) and
            best.z_mv >= (2.9 + 0.55 * evt_b) and
            (best.z_emb + best.z_mv) >= (7.4 + 1.3 * evt_b) and
            best.sim_emb >= 0.38 and
            best.sim_mv >= 0.38 and
            joint_margin >= 1.50;

        // Gate (B): Rare entity corroboration + solid neural match (respects `--epi-ent-cos > 1.0` single-entity guard!)
        const ent_ok = if (self.min_ent_cos > 1.0)
            (best.ent_norm >= 1.50 and
                @max(best.z_emb, best.z_mv) >= (3.2 + 0.6 * evt_b) and
                @max(best.sim_emb, best.sim_mv) >= 0.42 and
                joint_margin >= 1.50)
        else
            (best.ent_norm >= 0.85 and
                ((remb_opt != null and best.sim_emb >= self.min_ent_cos) or
                    (@max(best.z_emb, best.z_mv) >= (3.0 + 0.6 * evt_b) and @min(best.z_emb, best.z_mv) >= 1.0)) and
                @max(best.sim_emb, best.sim_mv) >= 0.38 and
                joint_margin >= 1.25);

        // Gate (C): Solo extreme-spike admission with cross-check & multi-chunk consistency guard
        var solo_emb_ok = false;
        if (remb_opt) |re| {
            if (best.slot == re.detail.slot) {
                const raw_hi = best.sim_emb >= self.min_embed_sim + 0.05 * evt_b;
                const z_hi = best.z_emb >= z_req + 1.25 and re.detail.z_margin >= 1.60 and best.sim_emb >= 0.48;
                const cross_ok = (rmv_opt == null) or best.z_mv >= 1.0 or best.z_emb >= z_req + 2.5;
                solo_emb_ok = (z_hi or (raw_hi and best.z_emb >= 3.8 + evt_b and re.detail.z_margin >= 1.40)) and cross_ok and joint_margin >= 1.35;
            }
        }
        var solo_mv_ok = false;
        if (rmv_opt) |rm| {
            if (best.slot == rm.detail.slot) {
                const raw_hi = best.sim_mv >= self.min_mv_sim + 0.05 * evt_b and (rm.detail.sim - rm.detail.second_sim) >= self.min_mv_margin;
                const z_hi = best.z_mv >= z_req + 1.25 and rm.detail.z_margin >= 1.60 and best.sim_mv >= 0.48;
                const cross_ok = (remb_opt == null) or best.z_emb >= 1.0 or best.z_mv >= z_req + 2.5;
                const cov_ok = (remb_opt != null and best.z_emb >= 1.5) or best.cov >= 0.50;
                solo_mv_ok = (z_hi or (raw_hi and best.z_mv >= 3.8 + evt_b and rm.detail.z_margin >= 1.40)) and cross_ok and cov_ok and joint_margin >= 1.35;
            }
        }

        if (dual_ok or ent_ok or solo_emb_ok or solo_mv_ok) {
            const rep_sim: f32 = if (remb_opt != null and rmv_opt != null)
                0.5 * (best.sim_emb + best.sim_mv)
            else
                @max(best.sim_emb, best.sim_mv);
            return self.makeMatch(best.slot, rep_sim);
        }
        return null;
    }

    /// N43 candidate pool with standardized 12-dim cross-retriever features shared between
    /// `--ctrl-dump` trace collection and `queryMvEntSemCtrl` inference.
    pub const RerankPool = struct {
        n: usize = 0,
        slots: [ctrlmod.max_rerank_cands]usize = @splat(0),
        feats: [ctrlmod.max_rerank_cands][ctrlmod.d_rerank]f32 = @splat(@splat(0.0)),
        dual: [ctrlmod.max_rerank_cands]f32 = @splat(0.0),
        sim_emb: [ctrlmod.max_rerank_cands]f32 = @splat(0.0),
        sim_mv: [ctrlmod.max_rerank_cands]f32 = @splat(0.0),
        has_emb: bool = false,
        has_mv: bool = false,
    };

    pub fn collectRerankPool(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) RerankPool {
        var out: RerankPool = .{};
        if (self.n == 0) return out;
        const rmv_opt: ?TopKResult = if (q_mv) |qm| self.scoreMultiVecTopKExcluding(qm, n_q_mv, q_vec, &.{}, false) else null;
        const remb_opt: ?TopKResult = if (q_vec) |qv| self.scoreEmbedTopKExcluding(qv, &.{}, false) else null;
        out.has_emb = remb_opt != null;
        out.has_mv = rmv_opt != null;

        const addSlot = struct {
            fn f(p: *RerankPool, s: usize) void {
                if (p.n >= ctrlmod.max_rerank_cands) return;
                for (p.slots[0..p.n]) |ps| {
                    if (ps == s) return;
                }
                p.slots[p.n] = s;
                p.n += 1;
            }
        }.f;

        if (rmv_opt) |rmv| {
            for (rmv.top[0..rmv.top_n]) |c| addSlot(&out, c.slot);
        }
        if (remb_opt) |remb| {
            for (remb.top[0..remb.top_n]) |c| addSlot(&out, c.slot);
        }
        if (self.queryEntity(cue)) |em| {
            if (self.tag_map.get(em.tag)) |eslot| addSlot(&out, eslot);
        }
        if (out.n == 0) return out;

        // Extract rare query words once for candidate-level entity corroboration
        var qw_h: [48]u32 = undefined;
        var qw_w: [48]f32 = undefined;
        var q_n: usize = 0;
        const max_df: u32 = if (self.n >= 20) @max(@as(u32, 3), @as(u32, @intCast(self.n / 20))) else @as(u32, @intCast(self.n));
        const n_docs_f: f64 = @floatFromInt(self.n + 2);
        const single_rare: f32 = @floatCast(@log(n_docs_f / 2.0));
        const inv_sr: f32 = 1.0 / @max(@as(f32, 1e-4), single_rare);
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

        const evt_log: f32 = evtZBonus(self.n, 1.0);
        const strict_ent: f32 = if (self.min_ent_cos > 1.0) 1.0 else 0.0;
        var z_emb_arr: [ctrlmod.max_rerank_cands]f32 = @splat(0.0);
        var z_mv_arr: [ctrlmod.max_rerank_cands]f32 = @splat(0.0);

        for (0..out.n) |ci| {
            const s = out.slots[ci];
            const sim_emb: f32 = if (remb_opt) |re| (self.evalEmbedAtSlot(q_vec.?, s) orelse re.detail.bg_mean) else 0.0;
            const sim_mv: f32 = if (rmv_opt) |rm| (self.evalMultiVecAtSlot(q_mv.?, n_q_mv, s) orelse rm.detail.bg_mean) else 0.0;
            const z_emb: f32 = if (remb_opt) |re| std.math.clamp((sim_emb - re.detail.bg_mean) / re.detail.bg_std, -3.0, 18.0) else 0.0;
            const z_mv: f32 = if (rmv_opt) |rm| std.math.clamp((sim_mv - rm.detail.bg_mean) / rm.detail.bg_std, -3.0, 18.0) else 0.0;
            out.sim_emb[ci] = sim_emb;
            out.sim_mv[ci] = sim_mv;
            z_emb_arr[ci] = z_emb;
            z_mv_arr[ci] = z_mv;

            const cov: f32 = if (rmv_opt) |rm| self.evalMultiVecChunkCov(q_mv.?, n_q_mv, s, rm.detail.bg_mean + 2.0 * rm.detail.bg_std) else 0.0;
            var ent_idf: f32 = 0;
            if (q_n > 0) {
                const sw = self.words[s][0..self.word_lens[s]];
                for (0..q_n) |k| {
                    for (sw) |wh| {
                        if (wh == qw_h[k]) {
                            ent_idf += qw_w[k];
                            break;
                        }
                    }
                }
            }
            const ent_norm = @min(ent_idf * inv_sr, 4.0);

            var dual_v: f32 = 0.0;
            if (remb_opt != null and rmv_opt != null) {
                const re = remb_opt.?;
                const rm = rmv_opt.?;
                const top1_e = (s == re.detail.slot);
                const top1_m = (s == rm.detail.slot);
                if (top1_e and top1_m) {
                    dual_v = 1.0;
                } else {
                    var in_e3 = false;
                    var in_m3 = false;
                    for (re.top[0..@min(re.top_n, 3)]) |c| if (c.slot == s) {
                        in_e3 = true;
                        break;
                    };
                    for (rm.top[0..@min(rm.top_n, 3)]) |c| if (c.slot == s) {
                        in_m3 = true;
                        break;
                    };
                    if ((top1_e and in_m3) or (top1_m and in_e3)) dual_v = 0.5;
                }
            }
            out.dual[ci] = dual_v;
            out.feats[ci] = .{
                sim_emb,
                sim_mv,
                z_emb,
                z_mv,
                0.0, // z_emb_margin filled below
                0.0, // z_mv_margin filled below
                cov,
                ent_norm,
                if (remb_opt != null) 1.0 else 0.0,
                if (rmv_opt != null) 1.0 else 0.0,
                evt_log,
                strict_ent,
            };
        }

        // Fill per-candidate z margins relative to best OTHER candidate in pool
        for (0..out.n) |ci| {
            var best_oe: f32 = -3.0;
            var best_om: f32 = -3.0;
            for (0..out.n) |cj| {
                if (cj == ci) continue;
                if (z_emb_arr[cj] > best_oe) best_oe = z_emb_arr[cj];
                if (z_mv_arr[cj] > best_om) best_om = z_mv_arr[cj];
            }
            if (out.n == 1) {
                best_oe = 0.0;
                best_om = 0.0;
            }
            out.feats[ci][4] = if (remb_opt != null) std.math.clamp(z_emb_arr[ci] - best_oe, -6.0, 12.0) else 0.0;
            out.feats[ci][5] = if (rmv_opt != null) std.math.clamp(z_mv_arr[ci] - best_om, -6.0, 12.0) else 0.0;
        }
        return out;
    }

    /// N43 Learned Memory Controller cross-retriever reranker + calibrated admission/abstention gate.
    pub fn queryMvEntSemCtrl(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize, ctrl: *const ctrlmod.MemController) ?SlotMatch {
        if (self.n == 0) return null;
        if (self.queryContent(cue)) |m| return .{ .data = m.data, .tag = m.tag, .gen = m.gen, .sim = m.sim, .conf = 0.995 };
        if (q_vec == null and q_mv == null) return self.queryEntity(cue);

        const pool = self.collectRerankPool(cue, q_vec, q_mv, n_q_mv);
        if (pool.n == 0) return null;

        var best_i: usize = 0;
        var best_s: f32 = -1e30;
        var sec_s: f32 = -1e30;
        for (0..pool.n) |ci| {
            const sc = ctrl.scoreRerankCand(&pool.feats[ci]);
            if (sc > best_s) {
                sec_s = best_s;
                best_s = sc;
                best_i = ci;
            } else if (sc > sec_s) {
                sec_s = sc;
            }
        }
        const margin: f32 = if (pool.n >= 2) (best_s - sec_s) else best_s;
        const af = ctrlmod.MemController.buildAdmitFeat(&pool.feats[best_i], margin, pool.dual[best_i]);
        const p_admit = ctrl.predictAdmit(&af);
        const th = self.ctrl_admit_thresh_override orelse ctrl.cal_admit_thresh;
        if (p_admit >= th) {
            const rep_sim: f32 = if (pool.has_emb and pool.has_mv)
                0.5 * (pool.sim_emb[best_i] + pool.sim_mv[best_i])
            else
                @max(pool.sim_emb[best_i], pool.sim_mv[best_i]);
            return self.makeMatchConf(pool.slots[best_i], rep_sim, p_admit);
        }
        return null;
    }

    /// N31/N34/N35/N40/N43 fused literal + calibrated salient entity + multi-vector MaxSim / doc-mean neural lookup.
    pub fn queryMvEntSem(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize) ?SlotMatch {
        if (self.ctrl) |c| {
            if ((c.trained_mask & 1) != 0) return self.queryMvEntSemCtrl(cue, q_vec, q_mv, n_q_mv, c);
        }
        if (self.rerank) return self.queryMvEntSemRerank(cue, q_vec, q_mv, n_q_mv);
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

    /// N40 collect exact candidate slots whose canonical `Title:` anchor word appears in `text` (plus fallback titles).
    /// Returns `null` if candidate set overflows `out`, signaling caller to fall back cleanly to linear scan.
    fn collectTitleCandidates(self: *const Store, text: []const u8, out: []u32) ?usize {
        var seen_w: [128]u32 = undefined;
        var n_sw: usize = 0;
        const STCap: usize = 1024;
        var seen_s: [STCap]u32 = @splat(0xFFFFFFFF);
        var n_out: usize = 0;

        var i: usize = 0;
        while (i < text.len) {
            while (i < text.len and !isAsciiAlpha(text[i])) : (i += 1) {}
            const st = i;
            while (i < text.len and isAsciiAlpha(text[i])) : (i += 1) {}
            const len = i - st;
            if (len < 4 or len > 48) continue;
            const h = hashWordLower(text[st..i]);
            var wdup = false;
            for (seen_w[0..n_sw]) |pw| {
                if (pw == h) {
                    wdup = true;
                    break;
                }
            }
            if (wdup) continue;
            if (n_sw < seen_w.len) {
                seen_w[n_sw] = h;
                n_sw += 1;
            }
            if (self.title_word_postings.get(h)) |lst| {
                for (lst.items) |slot_u32| {
                    var pos: usize = @intCast((slot_u32 *% 2654435761) & (STCap - 1));
                    var inserted = false;
                    var probes: usize = 0;
                    while (probes < STCap) : (probes += 1) {
                        const cur = seen_s[pos];
                        if (cur == slot_u32) {
                            inserted = true;
                            break;
                        }
                        if (cur == 0xFFFFFFFF) {
                            seen_s[pos] = slot_u32;
                            if (n_out >= out.len) return null;
                            out[n_out] = slot_u32;
                            n_out += 1;
                            inserted = true;
                            break;
                        }
                        pos = (pos + 1) & (STCap - 1);
                    }
                    if (!inserted) return null;
                }
            }
        }
        for (self.title_fallback_slots.items) |slot_u32| {
            var pos: usize = @intCast((slot_u32 *% 2654435761) & (STCap - 1));
            var inserted = false;
            var probes: usize = 0;
            while (probes < STCap) : (probes += 1) {
                const cur = seen_s[pos];
                if (cur == slot_u32) {
                    inserted = true;
                    break;
                }
                if (cur == 0xFFFFFFFF) {
                    seen_s[pos] = slot_u32;
                    if (n_out >= out.len) return null;
                    out[n_out] = slot_u32;
                    n_out += 1;
                    inserted = true;
                    break;
                }
                pos = (pos + 1) & (STCap - 1);
            }
            if (!inserted) return null;
        }
        return n_out;
    }

    /// N36/N37/N40 match stored episodes whose canonical `Title:` appears at a word boundary inside `cue`,
    /// accelerated by exact `title_word_postings` inverted index.
    pub fn queryTitleMentionEx(self: *const Store, cue: []const u8, q_vec: ?[]const f32, q_mv: ?[]const f32, n_q_mv: usize, exclude_tags: []const u32) ?SlotMatch {
        if (self.n == 0 or cue.len <= ws.tag_len + 4) return null;
        const body = cue[ws.tag_len..];
        var best_slot: ?usize = null;
        var best_sc: f32 = -1e9;
        var cand_buf: [512]u32 = undefined;
        if (self.collectTitleCandidates(body, &cand_buf)) |nc| {
            for (cand_buf[0..nc]) |s_u32| {
                const s: usize = @intCast(s_u32);
                if (s >= self.n or tagInSlice(self.tags[s], exclude_tags)) continue;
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
                if (best_slot == null or sc > best_sc or (sc == best_sc and s < best_slot.?)) {
                    best_sc = sc;
                    best_slot = s;
                }
            }
            const s = best_slot orelse return null;
            return self.makeMatch(s, best_sc);
        }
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

    /// N37/N40 strict structural forward bridge (`frontier_data` explicitly mentions `Title(s)` at a word
    /// boundary, accelerated by exact `title_word_postings` inverted index).
    pub fn queryForwardBridge(self: *const Store, frontier_data: []const u8, exclude_tags: []const u32) ?SlotMatch {
        if (self.n < 2 or frontier_data.len <= ws.tag_len + 4) return null;
        const body = frontier_data[ws.tag_len..];
        const f_title = extractSlotTitle(body);
        var best_s: ?usize = null;
        var best_sc: f32 = -1e9;
        var cand_buf: [512]u32 = undefined;
        if (self.collectTitleCandidates(body, &cand_buf)) |nc| {
            for (cand_buf[0..nc]) |s_u32| {
                const s: usize = @intCast(s_u32);
                if (s >= self.n or tagInSlice(self.tags[s], exclude_tags)) continue;
                const sb = self.slotBody(s);
                const st = extractSlotTitle(sb) orelse continue;
                if (st.len < 5) continue;
                if (f_title) |ft| {
                    if (asciiEqIgnoreCase(ft, st)) continue;
                }
                if (exclude_tags.len > 0 and self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                if (!containsTitleBoundary(body, st)) continue;
                const sc: f32 = @floatFromInt(st.len);
                if (best_s == null or sc > best_sc or (sc == best_sc and s < best_s.?)) {
                    best_sc = sc;
                    best_s = s;
                }
            }
            const s = best_s orelse return null;
            return self.makeMatch(s, best_sc);
        }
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

    /// N42 subject match returned by 100% tag-free `querySameSubject` for autonomous contradiction detection.
    pub const SubjectMatch = struct {
        slot: usize,
        tag: u32,
        data: []const u8,
        score: f32,
        via_title: bool,
    };

    /// N42/N42b 100% tag-free subject overlap lookup: finds an existing episode describing the same subject
    /// WITHOUT consulting `doc`'s world tag (`tag_map`).
    ///   - Skips QA probe/follow-up documents (`\nQuestion:`) so follow-up QAs never supersede declarative intros.
    ///   - Tier 1: O(1) exact canonical `Title:` match via `title_word_postings` + `title_fallback_slots`.
    ///   - Tier 2: High-salience entity overlap (`queryEntity >= min_ent_score`), strictly blocked from
    ///     matching two documents with distinct explicit `Title:` headers (eliminating boilerplate FPs).
    pub fn querySameSubject(self: *const Store, doc: []const u8, min_ent_score: f32) ?SubjectMatch {
        if (self.n == 0 or doc.len <= ws.tag_len + 4) return null;
        const body = doc[ws.tag_len..];
        if (std.mem.indexOf(u8, body[0..@min(body.len, 512)], "\nQuestion:") != null) return null;
        const f_title_opt = extractSlotTitle(body);
        if (f_title_opt) |f_title| {
            if (f_title.len >= 4) {
                const ah = extractTitleAnchorWord(f_title);
                if (ah != 0) {
                    if (self.title_word_postings.get(ah)) |lst| {
                        for (lst.items) |s_u32| {
                            const s: usize = @intCast(s_u32);
                            if (s >= self.n) continue;
                            const st = extractSlotTitle(self.slotBody(s)) orelse continue;
                            if (asciiEqIgnoreCase(f_title, st)) {
                                return .{ .slot = s, .tag = self.tags[s], .data = self.slotSlice(s), .score = 10.0, .via_title = true };
                            }
                        }
                    }
                }
                for (self.title_fallback_slots.items) |s_u32| {
                    const s: usize = @intCast(s_u32);
                    if (s >= self.n) continue;
                    const st = extractSlotTitle(self.slotBody(s)) orelse continue;
                    if (asciiEqIgnoreCase(f_title, st)) {
                        return .{ .slot = s, .tag = self.tags[s], .data = self.slotSlice(s), .score = 10.0, .via_title = true };
                    }
                }
            }
        }
        if (min_ent_score > 0.0) {
            if (self.queryEntity(doc)) |em| {
                if (em.sim >= min_ent_score) {
                    if (self.tag_map.get(em.tag)) |s| {
                        // Two documents with explicit non-matching titles are distinct subjects (never conflate boilerplate).
                        if (f_title_opt != null and extractSlotTitle(self.slotBody(s)) != null) return null;
                        return .{ .slot = s, .tag = em.tag, .data = em.data, .score = em.sim, .via_title = false };
                    }
                }
            }
        }
        return null;
    }

    /// N42 atomically supersede an existing episode at `slot` with updated `doc` (even under a brand-new `tag`),
    /// cleanly removing old tag/word/4-gram/title postings so stale facts never leak via tag-free retrieval.
    pub fn supersedeSlot(self: *Store, slot: usize, doc: []const u8, tag: u32) !void {
        if (self.cap == 0 or slot >= self.n) return;
        self.clock += 1;
        try self.writeSlot(slot, true, doc, tag);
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
        const res = self.scoreEmbedTopKExcluding(q_vec, exclude_tags, skip_same_title) orelse return null;
        return res.detail;
    }

    fn scoreMultiVecDetailedExcluding(self: *const Store, q_vecs: []const f32, n_q: usize, exclude_tags: []const u32, skip_same_title: bool) ?ScoreDetail {
        const res = self.scoreMultiVecTopKExcluding(q_vecs, n_q, null, exclude_tags, skip_same_title) orelse return null;
        return res.detail;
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

        // N40 exact sublinear postings-list accumulation
        const TCap: usize = 4096;
        var t_slot: [TCap]u32 = @splat(0xFFFFFFFF);
        var t_sc: [TCap]f32 = @splat(0);
        var touched: [3072]u32 = undefined;
        var n_touched: usize = 0;
        var overflow = false;
        for (0..q_n) |k| {
            const lst = self.word_postings.get(qw_h[k]) orelse continue;
            const w = qw_w[k];
            for (lst.items) |slot_u32| {
                var pos: usize = @intCast((slot_u32 *% 2654435761) & (TCap - 1));
                var probes: usize = 0;
                while (probes < TCap) : (probes += 1) {
                    const cur = t_slot[pos];
                    if (cur == slot_u32) {
                        t_sc[pos] += w;
                        break;
                    }
                    if (cur == 0xFFFFFFFF) {
                        if (n_touched >= touched.len) {
                            overflow = true;
                            break;
                        }
                        t_slot[pos] = slot_u32;
                        t_sc[pos] = w;
                        touched[n_touched] = @intCast(pos);
                        n_touched += 1;
                        break;
                    }
                    pos = (pos + 1) & (TCap - 1);
                }
                if (overflow) break;
            }
            if (overflow) break;
        }
        if (!overflow) {
            for (touched[0..n_touched]) |pos_u32| {
                const pos: usize = @intCast(pos_u32);
                const s: usize = @intCast(t_slot[pos]);
                const sc = t_sc[pos];
                if (s >= self.n or sc < base_thresh) continue;
                if (tagInSlice(self.tags[s], exclude_tags)) continue;
                const sb = self.slotBody(s);
                if (adaptive_strict and exclude_tags.len > 0) {
                    if (extractSlotTitle(sb)) |st| {
                        if (self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                    }
                }
                const q_ov = questionWordOverlap(q_body, sb);
                if (adaptive_strict and sc < strict_thresh and q_ov < 1.0) continue;
                const sc_aug = sc + 0.15 * single_rare * q_ov;
                if (best_slot == null or sc_aug > best_sc or (sc_aug == best_sc and s < best_slot.?)) {
                    best_sc = sc_aug;
                    best_slot = s;
                }
            }
            const s = best_slot orelse return null;
            return self.makeMatch(s, best_sc / @max(@as(f32, 1e-4), single_rare));
        }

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
    /// N43 diverse multi-tier next-hop candidate pool with 14-dim features shared between
    /// `--ctrl-dump` trace collection and `queryHopNextCtrl` learned hop continuation/stopping.
    pub const HopPool = struct {
        n: usize = 0,
        slots: [ctrlmod.max_hop_cands]usize = @splat(0),
        feats: [ctrlmod.max_hop_cands][ctrlmod.d_hop]f32 = @splat(@splat(0.0)),
    };

    pub fn collectHopPool(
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
    ) HopPool {
        var out: HopPool = .{};
        if (self.n <= exclude_tags.len) return out;
        const e1_body = if (frontier_data.len > ws.tag_len) frontier_data[ws.tag_len..] else frontier_data[0..0];
        const q_body = if (q_cue.len > ws.tag_len) q_cue[ws.tag_len..] else q_cue[0..0];
        const e1_title = extractSlotTitle(e1_body);

        const addSlot = struct {
            fn f(p: *HopPool, s: usize) void {
                if (p.n >= ctrlmod.max_hop_cands) return;
                for (p.slots[0..p.n]) |ps| {
                    if (ps == s) return;
                }
                p.slots[p.n] = s;
                p.n += 1;
            }
        }.f;

        // 1. Top-2 Forward Title Bridge candidates (`e1_body` mentions `Title(s)`)
        {
            var top_s: [2]?usize = .{ null, null };
            var top_sc: [2]f32 = .{ -1e9, -1e9 };
            var cand_buf: [512]u32 = undefined;
            const use_inv = self.collectTitleCandidates(e1_body, &cand_buf);
            const total_iter = if (use_inv) |nc| nc else self.n;
            for (0..total_iter) |ii| {
                const s: usize = if (use_inv != null) @intCast(cand_buf[ii]) else ii;
                if (s >= self.n or tagInSlice(self.tags[s], exclude_tags)) continue;
                const sb = self.slotBody(s);
                const st = extractSlotTitle(sb) orelse continue;
                if (st.len < 4) continue;
                if (e1_title) |et| if (asciiEqIgnoreCase(et, st)) continue;
                if (exclude_tags.len > 0 and self.slotTitleMatchesExcluded(st, exclude_tags)) continue;
                if (!containsTitleBoundary(e1_body, st)) continue;
                const len_b: f32 = @min(@as(f32, @floatFromInt(st.len)), 40.0) * 0.02;
                const q_lex: f32 = questionWordOverlap(q_body, sb) * 0.35;
                const q_emb: f32 = if (q_vec) |qv| (self.evalEmbedAtSlot(qv, s) orelse 0.0) else 0.0;
                const q_mvs: f32 = if (q_mv) |qm| (self.evalMultiVecAtSlot(qm, n_q_mv, s) orelse 0.0) else 0.0;
                const sc: f32 = 1.0 + len_b + q_lex + 1.5 * q_emb + 1.5 * q_mvs;
                if (sc > top_sc[0]) {
                    top_sc[1] = top_sc[0];
                    top_s[1] = top_s[0];
                    top_sc[0] = sc;
                    top_s[0] = s;
                } else if (sc > top_sc[1]) {
                    top_sc[1] = sc;
                    top_s[1] = s;
                }
            }
            for (top_s) |opt_s| if (opt_s) |s| addSlot(&out, s);
        }

        // 2. Comparison Title Bridge (`q_cue` mentions another stored title)
        if (self.queryTitleMentionEx(q_cue, q_vec, q_mv, n_q_mv, exclude_tags)) |m| {
            if (self.tag_map.get(m.tag)) |s| addSlot(&out, s);
        }

        // 3. Top-2 Reverse Title Bridge (`slotBody(s)` mentions `Title(frontier)`)
        if (e1_title) |et| {
            if (et.len >= 5) {
                var top_s: [2]?usize = .{ null, null };
                var top_sc: [2]f32 = .{ -1e9, -1e9 };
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
                    const sc: f32 = 1.0 + q_ov * 0.35 + 1.5 * q_emb + 1.5 * q_mvs;
                    if (sc > top_sc[0]) {
                        top_sc[1] = top_sc[0];
                        top_s[1] = top_s[0];
                        top_sc[0] = sc;
                        top_s[0] = s;
                    } else if (sc > top_sc[1]) {
                        top_sc[1] = sc;
                        top_s[1] = s;
                    }
                }
                for (top_s) |opt_s| if (opt_s) |s| addSlot(&out, s);
            }
        }

        // 4. Salient Entity Bridge (`queryEntityExcluding`)
        if (self.queryEntityExcluding(frontier_data, q_body, exclude_tags, false)) |m| {
            if (self.tag_map.get(m.tag)) |s| addSlot(&out, s);
        }

        // 5. Neural Bridge top-K (`scoreMultiVecTopKExcluding` + `scoreEmbedTopKExcluding`)
        const rmv_opt: ?TopKResult = if (h_mv) |qm| self.scoreMultiVecTopKExcluding(qm, n_h_mv, h_vec, exclude_tags, true) else null;
        const remb_opt: ?TopKResult = if (h_vec) |qv| self.scoreEmbedTopKExcluding(qv, exclude_tags, true) else null;
        if (rmv_opt) |rmv| {
            for (rmv.top[0..@min(rmv.top_n, 4)]) |c| addSlot(&out, c.slot);
        }
        if (remb_opt) |remb| {
            for (remb.top[0..@min(remb.top_n, 4)]) |c| addSlot(&out, c.slot);
        }
        if (out.n == 0) return out;

        // Rare frontier words for exact `ent_bridge_norm` feature on every hop candidate
        var fw_h: [48]u32 = undefined;
        var fw_w: [48]f32 = undefined;
        var f_n: usize = 0;
        const max_df: u32 = if (self.n >= 20) @max(@as(u32, 3), @as(u32, @intCast(self.n / 20))) else @as(u32, @intCast(self.n));
        const n_docs_f: f64 = @floatFromInt(self.n + 2);
        const single_rare: f32 = @floatCast(@log(n_docs_f / 2.0));
        const inv_sr: f32 = 1.0 / @max(@as(f32, 1e-4), single_rare);
        {
            var i: usize = 0;
            while (i < e1_body.len and f_n < fw_h.len) {
                while (i < e1_body.len and !isAsciiAlpha(e1_body[i])) : (i += 1) {}
                const st = i;
                while (i < e1_body.len and isAsciiAlpha(e1_body[i])) : (i += 1) {}
                const len = i - st;
                if (len < 5 or len > 48) continue;
                const h = hashWordLower(e1_body[st..i]);
                const df = self.word_df.get(h) orelse continue;
                if (df == 0 or df > max_df) continue;
                var dup = false;
                for (fw_h[0..f_n]) |prev| if (prev == h) {
                    dup = true;
                    break;
                };
                if (dup) continue;
                fw_h[f_n] = h;
                fw_w[f_n] = @floatCast(@log(n_docs_f / @as(f64, @floatFromInt(df + 1))));
                f_n += 1;
            }
        }

        const hop_idx_norm: f32 = @as(f32, @floatFromInt(@min(exclude_tags.len, 3))) / 3.0;
        const evt_log: f32 = evtZBonus(self.n, 1.0);

        for (0..out.n) |ci| {
            const s = out.slots[ci];
            const sb = self.slotBody(s);
            const st_opt = extractSlotTitle(sb);
            const is_fwd: f32 = if (st_opt) |st|
                (if (st.len >= 4 and (e1_title == null or !asciiEqIgnoreCase(e1_title.?, st)) and containsTitleBoundary(e1_body, st)) 1.0 else 0.0)
            else
                0.0;
            const is_cmp: f32 = if (st_opt) |st|
                (if (st.len >= 4 and containsTitleBoundary(q_body, st)) 1.0 else 0.0)
            else
                0.0;
            const is_rev: f32 = if (e1_title) |et|
                (if (et.len >= 5 and (st_opt == null or !asciiEqIgnoreCase(et, st_opt.?)) and containsTitleBoundary(sb, et)) 1.0 else 0.0)
            else
                0.0;
            const tlen_norm: f32 = if (st_opt) |st| @min(@as(f32, @floatFromInt(st.len)), 40.0) / 40.0 else 0.0;
            const q_ov: f32 = @min(questionWordOverlap(q_body, sb), 5.0) / 5.0;
            const q_emb: f32 = if (q_vec) |qv| (self.evalEmbedAtSlot(qv, s) orelse 0.0) else 0.0;
            const q_mvs: f32 = if (q_mv) |qm| (self.evalMultiVecAtSlot(qm, n_q_mv, s) orelse 0.0) else 0.0;
            const h_emb: f32 = if (remb_opt) |re| (self.evalEmbedAtSlot(h_vec.?, s) orelse re.detail.bg_mean) else 0.0;
            const h_mvs: f32 = if (rmv_opt) |rm| (self.evalMultiVecAtSlot(h_mv.?, n_h_mv, s) orelse rm.detail.bg_mean) else 0.0;
            const h_z_emb: f32 = if (remb_opt) |re| std.math.clamp((h_emb - re.detail.bg_mean) / re.detail.bg_std, -3.0, 18.0) else 0.0;
            const h_z_mv: f32 = if (rmv_opt) |rm| std.math.clamp((h_mvs - rm.detail.bg_mean) / rm.detail.bg_std, -3.0, 18.0) else 0.0;
            var ent_idf: f32 = 0.0;
            if (f_n > 0) {
                const sw = self.words[s][0..self.word_lens[s]];
                for (0..f_n) |k| {
                    for (sw) |wh| {
                        if (wh == fw_h[k]) {
                            ent_idf += fw_w[k];
                            break;
                        }
                    }
                }
            }
            const ent_norm = @min(ent_idf * inv_sr, 4.0);
            out.feats[ci] = .{
                hop_idx_norm,
                is_fwd,
                is_cmp,
                is_rev,
                tlen_norm,
                q_ov,
                q_emb,
                q_mvs,
                h_emb,
                h_mvs,
                h_z_emb,
                h_z_mv,
                ent_norm,
                evt_log,
            };
        }
        return out;
    }

    /// N43 Learned Memory Controller next-hop selection & adaptive stopping policy.
    pub fn queryHopNextCtrl(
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
        ctrl: *const ctrlmod.MemController,
    ) ?SlotMatch {
        const pool = self.collectHopPool(frontier_data, q_cue, q_vec, q_mv, n_q_mv, h_vec, h_mv, n_h_mv, exclude_tags);
        if (pool.n == 0) return null;
        var best_i: usize = 0;
        var best_p: f32 = -1.0;
        for (0..pool.n) |ci| {
            const p = ctrl.predictHop(&pool.feats[ci]);
            if (p > best_p) {
                best_p = p;
                best_i = ci;
            }
        }
        const th = self.ctrl_hop_thresh_override orelse ctrl.cal_hop_thresh;
        if (best_p >= th) {
            return self.makeMatchConf(pool.slots[best_i], best_p, best_p);
        }
        return null;
    }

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
        if (self.ctrl) |c| {
            if ((c.trained_mask & 2) != 0) {
                return self.queryHopNextCtrl(frontier_data, q_cue, q_vec, q_mv, n_q_mv, h_vec, h_mv, n_h_mv, exclude_tags, c);
            }
        }
        if (self.n <= exclude_tags.len) return null;
        const e1_body = if (frontier_data.len > ws.tag_len) frontier_data[ws.tag_len..] else frontier_data[0..0];
        const q_body = if (q_cue.len > ws.tag_len) q_cue[ws.tag_len..] else q_cue[0..0];
        const e1_title = extractSlotTitle(e1_body);
        const min_fwd_len: usize = if (adaptive_strict) 5 else 4;

        // Tier 1a: Strict Forward Bridge (`e1_body` contains `Title(s)`, `s` not visited; N40 inverted-index accelerated)
        {
            var best_s: ?usize = null;
            var best_sc: f32 = -1e9;
            var cand_buf: [512]u32 = undefined;
            if (self.collectTitleCandidates(e1_body, &cand_buf)) |nc| {
                for (cand_buf[0..nc]) |s_u32| {
                    const s: usize = @intCast(s_u32);
                    if (s >= self.n or tagInSlice(self.tags[s], exclude_tags)) continue;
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
                    if (best_s == null or sc > best_sc or (sc == best_sc and s < best_s.?)) {
                        best_sc = sc;
                        best_s = s;
                    }
                }
            } else {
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

    /// Conservative persistent storage cost (bytes): raw episode payload + index metadata + int8 embeddings + IVF.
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
        return self.cap * (self.epi_bytes + meta + extra_emb + extra_mv) + self.emb_ivf.storedBytes() + self.mv_ivf.storedBytes();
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
        const pgop = try self.word_postings.getOrPut(h);
        if (!pgop.found_existing) pgop.value_ptr.* = .empty;
        try pgop.value_ptr.append(self.gpa, @intCast(slot));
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
        const WordCand = struct { h: u32, count: u16, bonus: u8 };
        var cands: [64]WordCand = undefined;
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
                if (self.emb_ivf.enabled()) self.emb_ivf.removeItem(slot);
            }
            if (self.mv_k > 0 and self.mv_dim > 0) {
                const old_ks: usize = self.mv_count[slot];
                if (self.mv_ivf.enabled()) {
                    for (0..old_ks) |ki| self.mv_ivf.removeItem(slot * self.mv_k + ki);
                }
                self.mv_count[slot] = 0;
            }
            // Decrement DF of evicted slot's 4-grams and salient words, remove from inverted indices & tag_map.
            for (self.grams[slot]) |g| {
                if (self.gram_df.getPtr(g)) |cnt| {
                    if (cnt.* <= 1) _ = self.gram_df.remove(g) else cnt.* -= 1;
                }
                if (self.gram_postings.getPtr(g)) |lst| {
                    swapRemoveU32(lst, @intCast(slot));
                    if (lst.items.len == 0) {
                        lst.deinit(self.gpa);
                        _ = self.gram_postings.remove(g);
                    }
                }
            }
            if (self.grams[slot].len > 0) self.gpa.free(self.grams[slot]);
            self.grams[slot] = &.{};
            const old_wl: usize = self.word_lens[slot];
            for (self.words[slot][0..old_wl]) |wh| {
                if (self.word_df.getPtr(wh)) |cnt| {
                    if (cnt.* <= 1) _ = self.word_df.remove(wh) else cnt.* -= 1;
                }
                if (self.word_postings.getPtr(wh)) |lst| {
                    swapRemoveU32(lst, @intCast(slot));
                    if (lst.items.len == 0) {
                        lst.deinit(self.gpa);
                        _ = self.word_postings.remove(wh);
                    }
                }
            }
            self.word_lens[slot] = 0;
            const old_ah = self.slot_title_anchor[slot];
            if (old_ah != 0) {
                if (self.title_word_postings.getPtr(old_ah)) |lst| {
                    swapRemoveU32(lst, @intCast(slot));
                    if (lst.items.len == 0) {
                        lst.deinit(self.gpa);
                        _ = self.title_word_postings.remove(old_ah);
                    }
                }
                self.slot_title_anchor[slot] = 0;
            }
            if (self.slot_title_fallback[slot]) {
                swapRemoveU32(&self.title_fallback_slots, @intCast(slot));
                self.slot_title_fallback[slot] = false;
            }
            if (self.tag_map.get(self.tags[slot])) |cur_s| {
                if (cur_s == slot) _ = self.tag_map.remove(self.tags[slot]);
            }
        }
        self.access_counts[slot] = 0;
        self.slot_title_anchor[slot] = 0;
        self.slot_title_fallback[slot] = false;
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
        if (extractSlotTitle(body)) |st| {
            const ah = extractTitleAnchorWord(st);
            if (ah != 0) {
                self.slot_title_anchor[slot] = ah;
                const gop = try self.title_word_postings.getOrPut(ah);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                try gop.value_ptr.append(self.gpa, @intCast(slot));
            } else {
                self.slot_title_fallback[slot] = true;
                try self.title_fallback_slots.append(self.gpa, @intCast(slot));
            }
        }
        const gs = try extractSortedGrams(self.gpa, body, &self.blooms[slot]);
        self.grams[slot] = gs;
        for (gs) |g| {
            const gop = try self.gram_df.getOrPut(g);
            if (!gop.found_existing) gop.value_ptr.* = 1 else gop.value_ptr.* += 1;
            const pgop = try self.gram_postings.getOrPut(g);
            if (!pgop.found_existing) pgop.value_ptr.* = .empty;
            try pgop.value_ptr.append(self.gpa, @intCast(slot));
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
                        self.access_counts[existing] +|= 1;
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
        const ActGram = struct { g: u32, w: f32, df: u32 };
        var act: [128]ActGram = undefined;
        var act_n: usize = 0;
        var avail_w: f32 = 0;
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
            if (raw_df > 0) {
                act[act_n] = .{ .g = q_grams[k], .w = w, .df = raw_df };
                act_n += 1;
                avail_w += w;
            }
        }
        if (total_w <= 1e-6) return null;

        var best_slot: ?usize = null;
        var best_w: f32 = self.min_sim * total_w;
        // Exact early exit: even if a slot matched every in-corpus query 4-gram, it cannot reach `best_w`!
        if (avail_w + 1e-5 < best_w) return null;

        // N40b exact sublinear prefix-filtered 4-gram inverted-index path (100% mathematically equivalent to linear scan!)
        if (self.n >= 64 and self.n <= 65536 and act_n > 0) {
            std.sort.pdq(ActGram, act[0..act_n], {}, struct {
                fn lt(_: void, a: ActGram, b: ActGram) bool {
                    return a.df < b.df or (a.df == b.df and a.w > b.w);
                }
            }.lt);
            var pref_n: usize = 0;
            var pref_w: f32 = 0;
            while (pref_n < act_n) {
                pref_w += act[pref_n].w;
                pref_n += 1;
                if (avail_w - pref_w + 1e-5 < best_w) break;
            }
            var visited: [1024]u64 = @splat(0);
            var cands: [2048]u32 = undefined;
            var n_cands: usize = 0;
            var overflow = false;
            for (act[0..pref_n]) |ag| {
                const lst = self.gram_postings.get(ag.g) orelse continue;
                for (lst.items) |slot_u32| {
                    const s: usize = @intCast(slot_u32);
                    if (s >= self.n) continue;
                    const w_idx = s >> 6;
                    const bit = @as(u64, 1) << @intCast(s & 63);
                    if ((visited[w_idx] & bit) != 0) continue;
                    visited[w_idx] |= bit;
                    if (n_cands >= cands.len) {
                        overflow = true;
                        break;
                    }
                    cands[n_cands] = slot_u32;
                    n_cands += 1;
                }
                if (overflow) break;
            }
            if (!overflow) {
                for (cands[0..n_cands]) |slot_u32| {
                    const s: usize = @intCast(slot_u32);
                    const bl = &self.blooms[s];
                    var ub: f32 = 0;
                    for (0..u_n) |k| {
                        if (q_w[k] > 0.0 and bloomHas(bl, q_grams[k])) ub += q_w[k];
                    }
                    if (ub < best_w) continue;
                    const sg = self.grams[s];
                    var matched: f32 = 0;
                    for (0..u_n) |k| {
                        if (q_w[k] > 0.0 and bloomHas(bl, q_grams[k]) and containsSorted(sg, q_grams[k])) {
                            matched += q_w[k];
                        }
                    }
                    if (matched >= best_w and (best_slot == null or matched > best_w or (matched == best_w and s < best_slot.?))) {
                        best_w = matched;
                        best_slot = s;
                    }
                }
                const s = best_slot orelse return null;
                return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = best_w / total_w };
            }
        }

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

    /// Strictly tag-free neural chunk-embedding lookup using online mean-centered cosine similarity (SIMD + IVF).
    pub fn queryEmbed(self: *const Store, q_vec: []const f32, thresh_override: ?f32) ?SlotMatch {
        const det = self.scoreEmbedDetailed(q_vec) orelse return null;
        const thresh: f32 = thresh_override orelse self.min_embed_sim;
        if (det.sim < thresh) return null;
        return self.makeMatch(det.slot, det.sim);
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
        var mu_buf: [2048]f32 = undefined;
        var qc_buf: [2048]f32 = undefined;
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

    /// N23/N40 strictly tag-free salient-entity inverted-index lookup over rare words (`len >= 5`, `df <= max(3, N/20)`).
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

        const TCap: usize = 4096;
        var t_slot: [TCap]u32 = @splat(0xFFFFFFFF);
        var t_sc: [TCap]f32 = @splat(0);
        var touched: [3072]u32 = undefined;
        var n_touched: usize = 0;
        var overflow = false;
        for (0..q_n) |k| {
            const lst = self.word_postings.get(qw_h[k]) orelse continue;
            const w = qw_w[k];
            for (lst.items) |slot_u32| {
                var pos: usize = @intCast((slot_u32 *% 2654435761) & (TCap - 1));
                var probes: usize = 0;
                while (probes < TCap) : (probes += 1) {
                    const cur = t_slot[pos];
                    if (cur == slot_u32) {
                        t_sc[pos] += w;
                        break;
                    }
                    if (cur == 0xFFFFFFFF) {
                        if (n_touched >= touched.len) {
                            overflow = true;
                            break;
                        }
                        t_slot[pos] = slot_u32;
                        t_sc[pos] = w;
                        touched[n_touched] = @intCast(pos);
                        n_touched += 1;
                        break;
                    }
                    pos = (pos + 1) & (TCap - 1);
                }
                if (overflow) break;
            }
            if (overflow) break;
        }
        if (!overflow) {
            for (touched[0..n_touched]) |pos_u32| {
                const pos: usize = @intCast(pos_u32);
                const s: usize = @intCast(t_slot[pos]);
                const sc = t_sc[pos];
                if (s >= self.n or sc < thresh) continue;
                if (best_slot == null or sc > best_sc or (sc == best_sc and s < best_slot.?)) {
                    best_sc = sc;
                    best_slot = s;
                }
            }
            const s = best_slot orelse return null;
            return .{ .data = self.slotSlice(s), .tag = self.tags[s], .gen = self.gens[s], .sim = best_sc / @max(@as(f32, 1e-4), single_rare) };
        }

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
        var mu_buf: [2048]f32 = undefined;
        var qc_buf: [2048]f32 = undefined;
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

/// N42 symmetric salient factual token divergence in `[0, 1]` between two passages (ignoring tags and
/// `Title:` lines). Returns `~0` for identical/duplicate restatements and `>= 0.20` when salient entities,
/// roles, places, or numbers differ (candidate factual contradiction/update).
pub fn computeFactualDivergence(old_doc: []const u8, new_doc: []const u8) f32 {
    const stripToBody = struct {
        fn run(doc: []const u8) []const u8 {
            var s = if (doc.len > ws.tag_len and doc[0] == '#') doc[ws.tag_len..] else doc;
            if (std.mem.startsWith(u8, s, "Title:")) {
                if (std.mem.indexOfScalar(u8, s, '\n')) |nl| {
                    s = s[nl + 1 ..];
                }
            }
            return s;
        }
    }.run;
    const collectTokens = struct {
        fn run(body: []const u8, out: *[64]u64) usize {
            var n: usize = 0;
            var i: usize = 0;
            while (i < body.len and n < out.len) {
                const c = body[i];
                const is_alpha = (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
                const is_digit = (c >= '0' and c <= '9');
                if (is_alpha) {
                    const s0 = i;
                    while (i < body.len and ((body[i] >= 'A' and body[i] <= 'Z') or (body[i] >= 'a' and body[i] <= 'z'))) : (i += 1) {}
                    const tok = body[s0..i];
                    if (tok.len >= 4) {
                        var h: u64 = 0xcbf29ce484222325;
                        for (tok) |ch| {
                            const lc: u8 = if (ch >= 'A' and ch <= 'Z') ch + 32 else ch;
                            h ^= lc;
                            h *%= 0x100000001b3;
                        }
                        var dup = false;
                        for (out[0..n]) |ex| {
                            if (ex == h) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            out[n] = h;
                            n += 1;
                        }
                    }
                } else if (is_digit) {
                    const s0 = i;
                    while (i < body.len and (body[i] >= '0' and body[i] <= '9')) : (i += 1) {}
                    const tok = body[s0..i];
                    if (tok.len >= 2) {
                        var h: u64 = 0x84222325cbf29ce4;
                        for (tok) |ch| {
                            h ^= ch;
                            h *%= 0x100000001b3;
                        }
                        var dup = false;
                        for (out[0..n]) |ex| {
                            if (ex == h) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            out[n] = h;
                            n += 1;
                        }
                    }
                } else {
                    i += 1;
                }
            }
            return n;
        }
    }.run;

    var old_toks: [64]u64 = undefined;
    var new_toks: [64]u64 = undefined;
    const n_old = collectTokens(stripToBody(old_doc), &old_toks);
    const n_new = collectTokens(stripToBody(new_doc), &new_toks);
    if (n_old == 0 or n_new == 0) return 0.0;
    var shared: usize = 0;
    for (new_toks[0..n_new]) |nt| {
        for (old_toks[0..n_old]) |ot| {
            if (nt == ot) {
                shared += 1;
                break;
            }
        }
    }
    const novel_frac = @as(f32, @floatFromInt(n_new - shared)) / @as(f32, @floatFromInt(n_new));
    const dropped_frac = @as(f32, @floatFromInt(n_old - shared)) / @as(f32, @floatFromInt(n_old));
    return 0.5 * (novel_frac + dropped_frac);
}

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

test "episodic Store N40: inverted indices (entity + title + fallback) and peekEvictionVictim" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 3, 256, .intros, .mv_sem);
    defer st.deinit();

    // No eviction while buffer has free capacity
    try std.testing.expectEqual(@as(?usize, null), st.peekEvictionVictim(100001, true));
    try st.add("#100001\nTitle: 1984\nDystopian novel set in Oceania under surveillance.", 100001, true);
    try st.add("#100002\nTitle: Christopher Nolan\nDirector of Inception and Interstellar.", 100002, true);
    try st.add("#100003\nTitle: Aldous Huxley\nAuthor of Brave New World in 1932.", 100003, true);

    // Numeric-only title ("1984") must be indexed via title_fallback_slots; queryTitleMention still requires len >= 5,
    // so test a 5-digit numeric fallback title as well after eviction!
    try std.testing.expectEqual(@as(usize, 1), st.title_fallback_slots.items.len);

    // Access count tracking + LRU refresh
    st.recordAccess(100001);
    st.recordAccess(100001);
    const s1 = st.slotOfTag(100001).?;
    try std.testing.expectEqual(@as(u32, 2), st.slotAccessCount(s1));
    // Refresh 100001 via non-intro doc -> 100002 becomes LRU victim!
    try st.add("#100001\nLater commentary discussing Winston and Oceania.", 100001, false);
    try std.testing.expectEqual(@as(u32, 3), st.slotAccessCount(s1));
    try std.testing.expectEqual(@as(?usize, null), st.peekEvictionVictim(100001, true)); // same-world update, not eviction
    try std.testing.expectEqual(@as(?usize, null), st.peekEvictionVictim(100004, false)); // non-intro ignored
    const vic = st.peekEvictionVictim(100004, true).?;
    try std.testing.expectEqual(@as(u32, 100002), st.slotTag(vic));

    // Insert 100004 (evicts Christopher Nolan = slot vic); stale title & word postings must be cleanly removed!
    try st.add("#100004\nTitle: 20010\nNumeric fallback title episode referencing Aldous Huxley.", 100004, true);
    try std.testing.expectEqual(@as(u32, 0), st.slotAccessCount(vic));
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryTitleMention("#999999\nWho is Christopher Nolan?", null, null, 0, null));
    const fb = st.queryForwardBridge(st.queryTag(100004).?.data, &.{100004}).?;
    try std.testing.expectEqual(@as(u32, 100003), fb.tag);
    // Numeric fallback title "20010" (len 5, no 4-letter alpha word) must match via title_fallback_slots!
    const num_m = st.queryTitleMention("#999999\nTell me about 20010 right now.", null, null, 0, null).?;
    try std.testing.expectEqual(@as(u32, 100004), num_m.tag);
}

test "episodic Store N40: 2-level spherical IVF sublinear recall, unbiased Z-score, and eviction safety" {
    const gpa = std.testing.allocator;
    const N_ep: usize = 512;
    const D: usize = 32;
    const K: usize = 2;
    var st = try Store.init(gpa, N_ep, 96, .intros, .mv_sem);
    defer st.deinit();
    try st.initEmbeddings(D);
    try st.initMultiVec(K, D);
    st.emb_precentered = true;

    var rng = Rng.init(4040);
    // 16 cluster centers on the unit sphere in R^32
    var centers: [16][D]f32 = undefined;
    for (0..16) |c| {
        var nsq: f64 = 0;
        for (0..D) |j| {
            const v: f32 = @floatCast(rng.uniform() * 2.0 - 1.0);
            centers[c][j] = v;
            nsq += @as(f64, v) * @as(f64, v);
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(nsq));
        for (0..D) |j| centers[c][j] *= inv;
    }

    var doc_buf: [96]u8 = undefined;
    var stored_e: [N_ep][D]f32 = undefined;
    var stored_mv: [N_ep][K * D]f32 = undefined;
    for (0..N_ep) |i| {
        const tg: u32 = @intCast(500000 + i);
        const txt = try std.fmt.bufPrint(&doc_buf, "#{d:0>6}\nTitle: Topic{d:0>4}x\nEpisode content {d}.", .{ tg, i, i });
        try st.add(txt, tg, true);
        const c = i % 16;
        var nsq: f64 = 0;
        for (0..D) |j| {
            const noise: f32 = @floatCast((rng.uniform() * 2.0 - 1.0) * 0.28);
            const v = centers[c][j] + noise;
            stored_e[i][j] = v;
            nsq += @as(f64, v) * @as(f64, v);
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(nsq));
        for (0..D) |j| stored_e[i][j] *= inv;
        st.setSlotEmbed(i, &stored_e[i]);

        for (0..K) |ki| {
            var mnsq: f64 = 0;
            for (0..D) |j| {
                const noise: f32 = @floatCast((rng.uniform() * 2.0 - 1.0) * 0.15);
                const v = stored_e[i][j] + noise;
                stored_mv[i][ki * D + j] = v;
                mnsq += @as(f64, v) * @as(f64, v);
            }
            const minv: f32 = @floatCast(1.0 / @sqrt(mnsq));
            for (0..D) |j| stored_mv[i][ki * D + j] *= minv;
        }
        st.setSlotMultiVec(i, &stored_mv[i], K);
    }

    const bytes_no_ivf = st.storedBytes();
    try st.initIvf(32, 8);
    try std.testing.expect(st.storedBytes() > bytes_no_ivf);

    // Check top-1 recall parity and unbiased Z-score over 32 perturbed queries
    var emb_hits: usize = 0;
    var mv_hits: usize = 0;
    for (0..32) |qi| {
        const target = qi * 15;
        var qv: [D]f32 = undefined;
        var qmv: [K * D]f32 = undefined;
        for (0..D) |j| {
            const eps: f32 = @floatCast((rng.uniform() * 2.0 - 1.0) * 0.05);
            qv[j] = stored_e[target][j] + eps;
            qmv[j] = stored_mv[target][j] + eps;
            qmv[D + j] = stored_mv[target][D + j] + eps;
        }
        const de = st.scoreEmbedDetailed(&qv).?;
        const dm = st.scoreMultiVecDetailed(&qmv, K).?;
        if (de.slot == target) emb_hits += 1;
        if (dm.slot == target) mv_hits += 1;
        try std.testing.expect(de.z_score > 2.0);
        try std.testing.expect(dm.z_score > 2.0);
    }
    try std.testing.expect(emb_hits >= 30);
    try std.testing.expect(mv_hits >= 30);

    // Evict 16 episodes after IVF is active and verify linked-list integrity + clean removal
    for (0..16) |k| {
        const tg: u32 = @intCast(600000 + k);
        const txt = try std.fmt.bufPrint(&doc_buf, "#{d:0>6}\nTitle: Fresh{d:0>4}x\nEvicting older slot {d}.", .{ tg, k, k });
        try st.add(txt, tg, true);
        const slot = st.slotOfTag(tg).?;
        st.setSlotEmbed(slot, &centers[k % 16]);
        var mv2: [K * D]f32 = undefined;
        @memcpy(mv2[0..D], &centers[k % 16]);
        @memcpy(mv2[D .. 2 * D], &centers[(k + 1) % 16]);
        st.setSlotMultiVec(slot, &mv2, K);
    }
    try std.testing.expectEqual(N_ep, st.emb_ivf.n_indexed);
    try std.testing.expectEqual(N_ep * K, st.mv_ivf.n_indexed);
}

test "episodic Store N40: EVT cross-retriever reranker promotes dual-consensus rank-2 and rejects solo noise spike" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 32, 128, .intros, .mv_sem);
    defer st.deinit();
    var buf: [128]u8 = undefined;
    for (0..28) |w| {
        const tg: u32 = @intCast(700000 + w);
        const txt = try std.fmt.bufPrint(&buf, "#{d:0>6}\nBackground episode gamma{d:0>2}x delta{d:0>2}y.", .{ tg, w, w });
        try st.add(txt, tg, true);
    }
    try st.initEmbeddings(8);
    try st.initMultiVec(4, 8);
    st.emb_precentered = true;
    st.min_embed_sim = 0.65;
    st.min_mv_sim = 0.72;
    st.min_mv_margin = 0.03;
    st.z_fusion = true;
    st.z_admit = 4.5;
    st.rerank = true;

    // Background slots cluster near axis 0 with tiny variance
    for (0..28) |s| {
        const p: f32 = @as(f32, @floatFromInt(s % 7)) * 0.02;
        const ev = [_]f32{ 0.96 - p, 0.20 + p, 0, 0, 0, 0, 0, 0 };
        const mv = [_]f32{
            0.96 - p, 0.20 + p, 0, 0, 0, 0, 0, 0,
            0.95 - p, 0.22 + p, 0, 0, 0, 0, 0, 0,
            0.94 - p, 0.24 + p, 0, 0, 0, 0, 0, 0,
            0.93 - p, 0.26 + p, 0, 0, 0, 0, 0, 0,
        };
        st.setSlotEmbed(s, &ev);
        st.setSlotMultiVec(s, &mv, 4);
    }

    // Slot 10: True target — strong dual consensus across embed + all 4 chunks on axis 3
    st.setSlotEmbed(10, &.{ 0, 0, 0, 1, 0, 0, 0, 0 });
    st.setSlotMultiVec(10, &.{
        0, 0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 0,
    }, 4);

    // Slot 11: Noisy single-chunk false-positive trap (1 chunk on axis 4, doc-mean orthogonal on axis 0)
    st.setSlotEmbed(11, &.{ 0.95, 0.22, 0, 0, 0, 0, 0, 0 });
    st.setSlotMultiVec(11, &.{
        0, 0, 0, 0, 1, 0, 0, 0,
        0.95, 0.22, 0, 0, 0, 0, 0, 0,
        0.95, 0.22, 0, 0, 0, 0, 0, 0,
        0.95, 0.22, 0, 0, 0, 0, 0, 0,
    }, 4);

    const no_lex = "#999999\nZero literal overlap query text here.";

    // Case 1: Dual consensus on slot 10 beats noisy single-chunk spike on slot 11 even when mv_embed prefers slot 11!
    const q_e1 = [_]f32{ 0, 0, 0, 0.62, 0, 0.78, 0, 0 };
    const q_mv1 = [_]f32{
        0, 0, 0, 0.65, 0.76, 0, 0, 0,
        0, 0, 0, 0.65, 0.76, 0, 0, 0,
        0, 0, 0, 0.65, 0.76, 0, 0, 0,
        0, 0, 0, 0.65, 0.76, 0, 0, 0,
    };
    const m_rr = st.queryMvEntSem(no_lex, &q_e1, &q_mv1, 4);
    try std.testing.expect(m_rr != null);
    try std.testing.expectEqual(@as(u32, 700010), m_rr.?.tag);

    // Case 2: Unseen control hitting ONLY 1 of 4 chunks on slot 11 (cov = 0.25 < 0.50, z_emb ~ 0) -> rejected cleanly!
    const q_e_fp = [_]f32{ 0, 0, 0, 0, 0, 0, 1, 0 };
    const q_mv_fp = [_]f32{
        0, 0, 0, 0, 0.90, 0, 0.43, 0,
        0, 0, 0, 0, 0,    0, 1,    0,
        0, 0, 0, 0, 0,    0, 1,    0,
        0, 0, 0, 0, 0,    0, 1,    0,
    };
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMvEntSem(no_lex, &q_e_fp, &q_mv_fp, 4));
    // Verify EVT bonus increases strictly with N > 256
    try std.testing.expectEqual(@as(f32, 0.0), evtZBonus(128, 0.85));
    try std.testing.expect(evtZBonus(10000, 0.85) > evtZBonus(512, 0.85));

    // N40b Gate (B) single-entity guard: when min_ent_cos > 1.0 (e.g. 1.01 on SQuAD), a single rare word
    // + moderate neural cosine (~0.40, z ~ 2.7) must NOT trigger Gate (B) false positives!
    st.min_ent_cos = 1.01;
    const single_ent_fp = "#999999\nUnrelated question mentioning gamma10x once.";
    const q_e_mod = [_]f32{ 0.90, 0.20, 0, 0.39, 0, 0, 0, 0 }; // modest cos=0.39 with slot 10
    const q_mv_mod = [_]f32{
        0.92, 0.20, 0, 0.34, 0, 0, 0, 0,
        0.92, 0.20, 0, 0.34, 0, 0, 0, 0,
        0.92, 0.20, 0, 0.34, 0, 0, 0, 0,
        0.92, 0.20, 0, 0.34, 0, 0, 0, 0,
    };
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMvEntSem(single_ent_fp, &q_e_mod, &q_mv_mod, 4));
}

test "episodic Store N40b: prefix-filtered sublinear queryContent matches exact hits, rejects unseen, and survives evictions" {
    const gpa = std.testing.allocator;
    const N_ep: usize = 128;
    var st = try Store.init(gpa, N_ep, 128, .intros, .content);
    defer st.deinit();

    var buf: [128]u8 = undefined;
    for (0..N_ep) |i| {
        const tg: u32 = @intCast(800000 + i);
        const txt = try std.fmt.bufPrint(&buf, "#{d:0>6}\nTitle: Subject{d:0>3}k\nUnique chronicle alpha{d:0>3}m beta{d:0>3}n gamma{d:0>3}p.", .{ tg, i, i, i, i });
        try st.add(txt, tg, true);
    }

    // Exact prefix-filtered queryContent hits every stored episode across N >= 64
    for (0..16) |k| {
        const idx = k * 7;
        const cue = try std.fmt.bufPrint(&buf, "#999999\nUnique chronicle alpha{d:0>3}m beta{d:0>3}n", .{ idx, idx });
        const m = st.queryContent(cue);
        try std.testing.expect(m != null);
        try std.testing.expectEqual(@as(u32, @intCast(800000 + idx)), m.?.tag);
    }
    // Completely unseen 4-grams exit early cleanly as null
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryContent("#999999\nXenomorphic quartz prism refracts ultraviolet."));

    // Evict slot 0 via LRU overflow and verify old gram_postings are cleaned up and new doc is retrievable
    try st.add("#950000\nTitle: ReplacementZero\nReplacement unique chronicle zzz999q yyy888r.", 950000, true);
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryContent("#999999\nUnique chronicle alpha000m beta000n"));
    const m_new = st.queryContent("#999999\nReplacement unique chronicle zzz999q");
    try std.testing.expect(m_new != null);
    try std.testing.expectEqual(@as(u32, 950000), m_new.?.tag);
}

test "episodic Store N42: tag-free querySameSubject, factual divergence, and supersedeSlot" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 16, 256, .intros, .content);
    defer st.deinit();

    const old_doc = "#000101\nTitle: Alderbrook Observatory\nOfficial Directory Record: Alderbrook Observatory is directed by Dr. Helena Vance in Bern since 1998.";
    const dup_doc = "#000901\nTitle: Alderbrook Observatory\nOfficial Directory Record: Alderbrook Observatory is directed by Dr. Helena Vance in Bern since 1998.";
    const rev_doc = "#000902\nTitle: Alderbrook Observatory\nUpdated Official Record: Alderbrook Observatory is now led by Prof. Kenji Sato in Kyoto after 2024.";
    const qa_doc = "#000903\nTitle: Alderbrook Observatory\nQuestion: Who directs Alderbrook Observatory?\nAnswer: Dr. Helena Vance\n";
    const diff_title_boilerplate = "#000904\nTitle: Quarryhill Observatory\nOfficial Directory Record: Quarryhill Observatory is directed by Dr. Maria Chen in Oslo since 2005.";
    const oth_doc = "#000102\nTitle: Zephyr Harbor\nZephyr Harbor handles freight vessels along the northern coastline.";

    try st.add(old_doc, 101, true);
    try st.add(oth_doc, 102, true);

    // N42b: QA follow-ups and distinct-title boilerplate docs MUST NOT trigger false-positive contradictions!
    try std.testing.expectEqual(@as(?Store.SubjectMatch, null), st.querySameSubject(qa_doc, 1.5));
    try std.testing.expectEqual(@as(?Store.SubjectMatch, null), st.querySameSubject(diff_title_boilerplate, 1.5));

    // Tier-1 title match finds slot 0 regardless of different world tag (#000902 vs #000101)
    const sm = st.querySameSubject(rev_doc, 1.5).?;
    try std.testing.expectEqual(@as(usize, 0), sm.slot);
    try std.testing.expectEqual(@as(u32, 101), sm.tag);
    try std.testing.expect(sm.via_title);

    // Factual divergence separates duplicate (~0) from genuine belief revision (>= 0.35)
    try std.testing.expect(computeFactualDivergence(old_doc, dup_doc) < 0.05);
    try std.testing.expect(computeFactualDivergence(old_doc, rev_doc) >= 0.35);

    // Supersede slot 0 in place: count stays 2, old tag/facts removed, new tag/facts retrievable
    try st.supersedeSlot(sm.slot, rev_doc, 902);
    try std.testing.expectEqual(@as(usize, 2), st.n);
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryTag(101));
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryContent("#999999\ndirected by Dr. Helena Vance"));
    const m_tag = st.queryTag(902).?;
    try std.testing.expectEqual(@as(u32, 902), m_tag.tag);
    const m_cnt = st.queryContent("#999999\nled by Prof. Kenji Sato").?;
    try std.testing.expectEqual(@as(u32, 902), m_cnt.tag);
}

test "episodic Store N43: MemController rerank/admit and adaptive hop integration" {
    const gpa = std.testing.allocator;
    var st = try Store.init(gpa, 16, 256, .intros, .mv_sem);
    defer st.deinit();
    try st.initEmbeddings(8);

    const d0 = "#000001\nTitle: Northwind Institute\nNorthwind Institute is directed by Dr. Clara Lin since 2019.";
    const d1 = "#000002\nTitle: Dr. Clara Lin\nDr. Clara Lin graduated from Zurich Polytechnic in physics.";
    const d2 = "#000003\nTitle: Harbor Museum\nHarbor Museum displays maritime instruments from Bergen.";
    const d3 = "#000004\nTitle: Solar Orchard\nSolar Orchard grows citrus near Valencia.";
    try st.add(d0, 1, true);
    try st.add(d1, 2, true);
    try st.add(d2, 3, true);
    try st.add(d3, 4, true);

    const e0 = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    const e1 = [_]f32{ 0, 1, 0, 0, 0, 0, 0, 0 };
    const e2 = [_]f32{ 0, 0, 1, 0, 0, 0, 0, 0 };
    const e3 = [_]f32{ 0, 0, 0, 1, 0, 0, 0, 0 };
    st.setSlotEmbed(0, &e0);
    st.setSlotEmbed(1, &e1);
    st.setSlotEmbed(2, &e2);
    st.setSlotEmbed(3, &e3);

    // Collect rerank pool for positive query (aligned with d0) and unseen control query (orthogonal)
    const q_pos = "#000000\nQuestion: Where did Northwind Institute director study?";
    const q_ctrl = "#000000\nQuestion: What telescope orbits Ganymede?";
    const v_pos = [_]f32{ 0.96, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const v_ctrl = [_]f32{ 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
    const pool_pos = st.collectRerankPool(q_pos, &v_pos, null, 0);
    const pool_ctrl = st.collectRerankPool(q_ctrl, &v_ctrl, null, 0);
    try std.testing.expect(pool_pos.n >= 2);
    try std.testing.expect(pool_ctrl.n >= 2);

    // Collect hop pool from d0 (should find d1 via forward title bridge "Dr. Clara Lin")
    const h_pos = [_]f32{ 0.1, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const hpool_cont = st.collectHopPool(d0, q_pos, &v_pos, null, 0, &h_pos, null, 0, &.{1});
    try std.testing.expect(hpool_cont.n >= 1);
    var gold_h: i8 = -1;
    for (0..hpool_cont.n) |ci| {
        if (st.slotTag(hpool_cont.slots[ci]) == 2) {
            gold_h = @intCast(ci);
            break;
        }
    }
    try std.testing.expect(gold_h >= 0);

    // Train a MemController directly on these real Store-extracted pools + negative stop hop from d2
    const hpool_stop = st.collectHopPool(d2, "#000000\nQuestion: Where is Harbor Museum?", &e2, null, 0, &e2, null, 0, &.{3});
    var ds = ctrlmod.TraceDataset.init(gpa);
    defer ds.deinit();
    var g_pos_i: i8 = -1;
    for (0..pool_pos.n) |ci| if (st.slotTag(pool_pos.slots[ci]) == 1) {
        g_pos_i = @intCast(ci);
        break;
    };
    try std.testing.expect(g_pos_i >= 0);
    for (0..24) |_| {
        try ds.rerank.append(gpa, .{
            .n_cands = @intCast(pool_pos.n),
            .gold_idx = g_pos_i,
            .is_ctrl = 0,
            .dual_agree_top = pool_pos.dual[0],
            .cands = pool_pos.feats,
            .cand_dual = pool_pos.dual,
        });
        try ds.rerank.append(gpa, .{
            .n_cands = @intCast(pool_ctrl.n),
            .gold_idx = -1,
            .is_ctrl = 1,
            .dual_agree_top = pool_ctrl.dual[0],
            .cands = pool_ctrl.feats,
            .cand_dual = pool_ctrl.dual,
        });
        try ds.hop.append(gpa, .{
            .n_cands = @intCast(hpool_cont.n),
            .gold_idx = gold_h,
            .hop_idx = 1,
            .cands = hpool_cont.feats,
        });
        if (hpool_stop.n > 0) {
            try ds.hop.append(gpa, .{
                .n_cands = @intCast(hpool_stop.n),
                .gold_idx = -1,
                .hop_idx = 1,
                .cands = hpool_stop.feats,
            });
        }
    }

    var ctrl: ctrlmod.MemController = undefined;
    _ = try ctrlmod.trainFromTraces(gpa, &ds, 200, 5e-3, 1e-3, 1.5, 0.05, 9, &ctrl);
    st.ctrl = &ctrl;

    // Positive query admitted with exact tag 1 and conf >= thresh; unseen control cleanly abstained!
    const m_pos = st.queryMvEntSem(q_pos, &v_pos, null, 0);
    try std.testing.expect(m_pos != null);
    try std.testing.expectEqual(@as(u32, 1), m_pos.?.tag);
    try std.testing.expect(m_pos.?.conf >= ctrl.cal_admit_thresh);
    try std.testing.expectEqual(@as(?SlotMatch, null), st.queryMvEntSem(q_ctrl, &v_ctrl, null, 0));

    // Hop-2 query continues cleanly to tag 2 on 2-hop chain and stops cleanly (null) on 1-hop Harbor Museum!
    const mh_cont = st.queryHopNext(d0, q_pos, &v_pos, null, 0, &h_pos, null, 0, &.{1}, true);
    try std.testing.expect(mh_cont != null);
    try std.testing.expectEqual(@as(u32, 2), mh_cont.?.tag);
    const mh_stop = st.queryHopNext(d2, "#000000\nQuestion: Where is Harbor Museum?", &e2, null, 0, &e2, null, 0, &.{3}, true);
    try std.testing.expectEqual(@as(?SlotMatch, null), mh_stop);
}

test "episodic Store N46b: 1536d doc-mean and multi-vector scoring without overflow" {
    const gpa = std.testing.allocator;
    const dim: usize = 1536;
    var st = try Store.init(gpa, 8, 256, .intros, .mv_sem);
    defer st.deinit();
    try st.initEmbeddings(dim);
    try st.initMultiVec(2, dim);

    try st.add("#000001\nTitle: Alpha Station\nAlpha Station sits in orbit.", 1, true);
    try st.add("#000002\nTitle: Beta Station\nBeta Station sits underwater.", 2, true);
    try st.add("#000003\nTitle: Gamma Station\nGamma Station sits on Mars.", 3, true);

    const v0 = try gpa.alloc(f32, dim);
    defer gpa.free(v0);
    const v1 = try gpa.alloc(f32, dim);
    defer gpa.free(v1);
    const v2 = try gpa.alloc(f32, dim);
    defer gpa.free(v2);
    @memset(v0, 0);
    @memset(v1, 0);
    @memset(v2, 0);
    // Put signal in high indices (> 1024) specifically to prove full 1536d handling
    v0[1200] = 1.0;
    v0[1535] = 0.5;
    v1[1300] = 1.0;
    v2[1400] = 1.0;
    st.setSlotEmbed(0, v0);
    st.setSlotEmbed(1, v1);
    st.setSlotEmbed(2, v2);
    st.setSlotMultiVec(0, v0, 1);
    st.setSlotMultiVec(1, v1, 1);
    st.setSlotMultiVec(2, v2, 1);

    const d_emb = st.scoreEmbedDetailed(v0).?;
    try std.testing.expectEqual(@as(usize, 0), d_emb.slot);
    try std.testing.expect(d_emb.sim > 0.95);

    const d_mv = st.scoreMultiVecDetailed(v0, 1).?;
    try std.testing.expectEqual(@as(usize, 0), d_mv.slot);
    try std.testing.expect(d_mv.sim > 0.95);
}
