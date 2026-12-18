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

const file_magic = "AHLEPI01";

pub const Store = struct {
    gpa: std.mem.Allocator,
    cap: usize,
    epi_bytes: usize,
    policy: Policy,
    key_mode: KeyMode,
    min_sim: f32 = 0.45,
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
        @memset(lens, 0);
        @memset(gens, 0);
        for (grams) |*g| g.* = &.{};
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
        };
    }

    pub fn deinit(self: *Store) void {
        for (self.grams[0..self.n]) |g| {
            if (g.len > 0) self.gpa.free(g);
        }
        self.gram_df.deinit();
        self.tag_map.deinit();
        self.gpa.free(self.grams);
        self.gpa.free(self.blooms);
        self.gpa.free(self.gens);
        self.gpa.free(self.used);
        self.gpa.free(self.lens);
        self.gpa.free(self.tags);
        self.gpa.free(self.data_buf);
    }

    /// Conservative persistent storage cost (bytes): raw episode payload + tag/Bloom index metadata.
    pub fn storedBytes(self: *const Store) usize {
        if (self.cap == 0) return 0;
        const meta: usize = switch (self.key_mode) {
            .tag => 4,
            .content => 32,
            .tag_or_content => 36,
        };
        return self.cap * (self.epi_bytes + meta);
    }

    fn slotSlice(self: *const Store, s: usize) []const u8 {
        return self.data_buf[s * self.epi_bytes ..][0..self.lens[s]];
    }

    fn writeSlot(self: *Store, slot: usize, is_occupied: bool, doc: []const u8, tag: u32) !void {
        if (is_occupied) {
            // Decrement DF of evicted slot's 4-grams and remove stale tag_map entry if it still points here.
            for (self.grams[slot]) |g| {
                if (self.gram_df.getPtr(g)) |cnt| {
                    if (cnt.* <= 1) _ = self.gram_df.remove(g) else cnt.* -= 1;
                }
            }
            if (self.grams[slot].len > 0) self.gpa.free(self.grams[slot]);
            self.grams[slot] = &.{};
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
                    if (!is_intro) return;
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
        var total_w: f32 = 0;
        for (0..u_n) |k| {
            const df: f64 = @floatFromInt((self.gram_df.get(q_grams[k]) orelse 0) + 1);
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

    /// Dispatch query according to `self.key_mode` (when `.content`, `tag` is ignored completely).
    pub fn query(self: *const Store, cue: []const u8, tag: ?u32) ?SlotMatch {
        return switch (self.key_mode) {
            .tag => if (tag) |tg| self.queryTag(tg) else null,
            .content => self.queryContent(cue),
            .tag_or_content => (if (tag) |tg| self.queryTag(tg) else null) orelse self.queryContent(cue),
        };
    }

    pub fn save(self: *const Store, io: Io, dir: Io.Dir, filename: []const u8) !void {
        var f = try dir.createFile(io, filename, .{});
        defer f.close(io);
        var buf: [1 << 15]u8 = undefined;
        var fw = f.writer(io, &buf);
        const w = &fw.interface;
        try w.writeAll(file_magic);
        var hdr: [16]u8 = @splat(0);
        std.mem.writeInt(u32, hdr[0..4], @intCast(self.cap), .little);
        std.mem.writeInt(u32, hdr[4..8], @intCast(self.epi_bytes), .little);
        std.mem.writeInt(u32, hdr[8..12], @intCast(self.n), .little);
        hdr[12] = @intFromEnum(self.policy);
        hdr[13] = @intFromEnum(self.key_mode);
        try w.writeAll(&hdr);
        var rec: [8]u8 = @splat(0);
        for (0..self.n) |s| {
            std.mem.writeInt(u32, rec[0..4], self.tags[s], .little);
            std.mem.writeInt(u16, rec[4..6], self.lens[s], .little);
            try w.writeAll(&rec);
            try w.writeAll(self.slotSlice(s));
        }
        try w.flush();
    }

    pub fn load(gpa: std.mem.Allocator, io: Io, path: []const u8, override_key_mode: ?KeyMode) !Store {
        const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(raw);
        if (raw.len < 24 or !std.mem.eql(u8, raw[0..8], file_magic)) return error.BadDataFile;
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
            off += 8;
            if (len > epi_bytes or off + len > raw.len) return error.BadDataFile;
            const slot = st.n;
            st.n += 1;
            st.clock += 1;
            try st.writeSlot(slot, false, raw[off..][0..len], tag);
            off += len;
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
}
