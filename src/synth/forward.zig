//! Exact likelihood of a byte string under the synthetic source: log p(b_1:N) and the
//! exact per-byte predictive code lengths -log2 p(b_t | b_<t).
//!
//! Algorithm: segment-level (semi-Markov) forward recursion over motif boundaries, with a
//! small motif-internal DP over syllable positions.
//!
//!   Context  c = (regime r, key slot k, motifs completed in the regime n) = R*Lx*n_max values.
//!   S_s(c)   mass of "a motif starts at byte s+1 in context c", jointly with b_1:s.
//!   Row s    motif-internal forward variables for a motif that starts at byte s+1, for all
//!            motifs at once (flattened over motif/slot/variant/char positions). It does not
//!            depend on the context, because the motif choice factorises:
//!              P(m | r, k) = rep*[m = key(r,k)] + (1-rep)*P_r(m).
//!            Hence per row only the per-motif prefix/complete sums are needed, contracted
//!            with the regime lexicons (R*Lx numbers), instead of one row per context.
//!
//! At most W = max motif length rows are alive. The cost per byte is
//! O(W * (positions + R*Lx*n_max)), about 3e4 flops for the default preset, with all state in
//! L1/L2. Everything runs in f64 with per-byte normalisation (the normaliser is the
//! predictive probability q_t), so the result is exact up to double rounding.
//!
//! Normalisation: rows hold motif-internal masses divided by prod_{u=s+1}^{t-1} q_u and the
//! start masses hold S_s / p(b_1:s). Then
//!   q_t = Sum_s Sum_{r,k} Sbar_s(r,k) * [rep*Pre_key + (1-rep)*Sum_m P_r(m) Pre_m](s, t)
//! where Pre_m is the probability that motif m emits b_{s+1..t} as a (possibly complete)
//! prefix. Motif ends at t (Cmp_m) feed the hazard and regime transitions that produce S_t.

const std = @import("std");
const source = @import("source.zig");
const Source = source.Source;
const perf = @import("../core/perf.zig");

const V = @Vector(4, f64);
const vlen = 4;

const Entry = struct {
    pos: u32,
    weight: f64,
};

/// Transition from the end of slot i to the start of slot i+1 of one motif.
const SlotTransition = struct {
    ends_off: u32,
    ends_len: u32,
    entries_off: u32,
    entries_len: u32,
};

pub const PosInfo = struct {
    motif: u32 = 0,
    off_min: u16 = 0,
    off_max: u16 = 0,
    rem_min: u16 = 0,
    rem_max: u16 = 0,
};

/// Static, source-dependent tables for the forward pass (shared read-only by all threads).
pub const Layout = struct {
    arena: std.heap.ArenaAllocator,
    src: *const Source,
    n_pos: usize,
    /// Row length in f64 (index 0 is a zero pad, positions are 1..n_pos, then pad to vlen).
    stride: usize,
    /// Max motif length in bytes = number of live rows.
    window: usize,
    /// Number of padded regime-duration counters per (r, k).
    n_cnt: usize,
    /// [A * stride] e(a | char at j) * [j continues a syllable]
    kshift: []f64,
    /// [A * stride] e(a | char at j)
    emis: []f64,
    /// [M] position range [start, end) of each motif within a row
    motif_range: [][2]u32,
    /// end positions of the final slot of motif m: final_ends[final_off[m]..final_off[m+1]]
    final_ends: []u32,
    final_off: []u32,
    transitions: []SlotTransition,
    trans_ends: []u32,
    trans_entries: []Entry,
    /// First-slot entries for every motif (used to initialise a fresh row).
    first_entries: []Entry,
    /// [R * n_cnt] hazard after the (c+1)-th motif, h_r(c+1), zero for c >= n_max.
    haz_v: []f64,
    /// [R * n_cnt] survival into counter c, 1 - h_r(c), for 1 <= c < n_max, else zero.
    surv_v: []f64,
    /// [R] self-loop of the last counter, 1 - h_r(n_max): zero for a capped duration (the
    /// regime must end at the cap), 1 - 1/mean for geometric durations.
    loop_v: []f64,
    /// Per position (index 0 unused): owning motif, min/max bytes of the motif consumed up to
    /// and including the position, min/max bytes remaining until the motif ends.
    pos_info: []PosInfo,
    /// All positions that end a syllable (level-1 boundary candidates).
    syl_ends: []u32,

    pub fn init(gpa: std.mem.Allocator, src: *const Source) !Layout {
        var self: Layout = undefined;
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.src = src;
        const M = src.cfg.n_motifs;
        const A = src.alphabetSize();

        // Count positions.
        var n_pos: usize = 0;
        for (0..M) |m| for (src.motifSlots(@intCast(m))) |slot| for (src.slotVariants(slot)) |v| {
            n_pos += src.syllables[v.syllable].len;
        };
        self.n_pos = n_pos;
        self.stride = std.mem.alignForward(usize, n_pos + 1, vlen);
        self.window = src.max_motif_len;
        self.n_cnt = std.mem.alignForward(usize, src.cfg.regime_len_max, vlen);

        const char_at = try a.alloc(u8, self.stride);
        const cont = try a.alloc(bool, self.stride);
        @memset(char_at, 0);
        @memset(cont, false);
        self.motif_range = try a.alloc([2]u32, M);
        self.final_off = try a.alloc(u32, M + 1);

        var final_ends: std.ArrayList(u32) = .empty;
        var transitions: std.ArrayList(SlotTransition) = .empty;
        var trans_ends: std.ArrayList(u32) = .empty;
        var trans_entries: std.ArrayList(Entry) = .empty;
        var first_entries: std.ArrayList(Entry) = .empty;

        // Assign positions: entry[m][i][v] and end[m][i][v].
        var j: u32 = 1;
        var slot_ends: std.ArrayList(u32) = .empty; // per motif, flattened over (slot, variant)
        var slot_entries: std.ArrayList(u32) = .empty;
        for (0..M) |mi| {
            const m: u32 = @intCast(mi);
            const start = j;
            slot_ends.clearRetainingCapacity();
            slot_entries.clearRetainingCapacity();
            const slots = src.motifSlots(m);
            for (slots) |slot| {
                for (src.slotVariants(slot)) |v| {
                    const chars = src.syllableChars(v.syllable);
                    try slot_entries.append(a, j);
                    for (chars, 0..) |c, ci| {
                        char_at[j] = c;
                        cont[j] = ci > 0;
                        j += 1;
                    }
                    try slot_ends.append(a, j - 1);
                }
            }
            self.motif_range[m] = .{ start, j };

            // first-slot entries, transitions, final ends
            var off: usize = 0;
            for (slots, 0..) |slot, i| {
                const vars = src.slotVariants(slot);
                if (i == 0) {
                    for (vars, 0..) |v, vi| try first_entries.append(a, .{ .pos = slot_entries.items[off + vi], .weight = v.weight });
                }
                if (i + 1 < slots.len) {
                    const next_vars = src.slotVariants(slots[i + 1]);
                    const next_off = off + vars.len;
                    const tr: SlotTransition = .{
                        .ends_off = @intCast(trans_ends.items.len),
                        .ends_len = @intCast(vars.len),
                        .entries_off = @intCast(trans_entries.items.len),
                        .entries_len = @intCast(next_vars.len),
                    };
                    for (0..vars.len) |vi| try trans_ends.append(a, slot_ends.items[off + vi]);
                    for (next_vars, 0..) |v, vi| try trans_entries.append(a, .{ .pos = slot_entries.items[next_off + vi], .weight = v.weight });
                    try transitions.append(a, tr);
                } else {
                    self.final_off[m] = @intCast(final_ends.items.len);
                    for (0..vars.len) |vi| try final_ends.append(a, slot_ends.items[off + vi]);
                }
                off += vars.len;
            }
        }
        self.final_off[M] = @intCast(final_ends.items.len);
        std.debug.assert(j == n_pos + 1);
        self.final_ends = final_ends.items;
        self.transitions = transitions.items;
        self.trans_ends = trans_ends.items;
        self.trans_entries = trans_entries.items;
        self.first_entries = first_entries.items;

        // Row A (one past the alphabet) is the "unobserved byte": emissions summed over all
        // bytes, i.e. 1. Stepping with it propagates the prior state marginal.
        self.kshift = try a.alloc(f64, (A + 1) * self.stride);
        self.emis = try a.alloc(f64, (A + 1) * self.stride);
        for (0..A + 1) |ai| {
            for (0..self.stride) |p| {
                const real = p >= 1 and p <= n_pos;
                const e = if (!real) 0 else if (ai == A) 1 else src.emission(src.cfg.alphabet[ai], char_at[p]);
                self.emis[ai * self.stride + p] = e;
                self.kshift[ai * self.stride + p] = if (real and cont[p]) e else 0;
            }
        }

        const R = src.n_states;
        const NC = self.n_cnt;
        const n_max = src.cfg.regime_len_max;
        self.haz_v = try a.alloc(f64, R * NC);
        self.surv_v = try a.alloc(f64, R * NC);
        self.loop_v = try a.alloc(f64, R);
        for (0..R) |r| {
            self.loop_v[r] = 1 - src.hazardAt(@intCast(r), n_max);
            for (0..NC) |c| {
                self.haz_v[r * NC + c] = if (c < n_max) src.hazardAt(@intCast(r), @intCast(c + 1)) else 0;
                self.surv_v[r * NC + c] = if (c >= 1 and c < n_max) 1 - src.hazardAt(@intCast(r), @intCast(c)) else 0;
            }
        }

        // Position metadata, in the same order as the position assignment above.
        self.pos_info = try a.alloc(PosInfo, self.stride);
        @memset(self.pos_info, .{});
        var syl_ends: std.ArrayList(u32) = .empty;
        {
            var p: u32 = 1;
            for (0..M) |mi| {
                const slots = src.motifSlots(@intCast(mi));
                for (slots, 0..) |slot, i| {
                    var pmin: u16 = 0;
                    var pmax: u16 = 0;
                    for (slots[0..i]) |sl| {
                        pmin += slotLen(src, sl, .min);
                        pmax += slotLen(src, sl, .max);
                    }
                    var smin: u16 = 0;
                    var smax: u16 = 0;
                    for (slots[i + 1 ..]) |sl| {
                        smin += slotLen(src, sl, .min);
                        smax += slotLen(src, sl, .max);
                    }
                    for (src.slotVariants(slot)) |v| {
                        const len: u16 = @intCast(src.syllables[v.syllable].len);
                        for (0..len) |jj| {
                            const ci: u16 = @intCast(jj);
                            self.pos_info[p] = .{
                                .motif = @intCast(mi),
                                .off_min = pmin + ci + 1,
                                .off_max = pmax + ci + 1,
                                .rem_min = len - ci - 1 + smin,
                                .rem_max = len - ci - 1 + smax,
                            };
                            if (ci + 1 == len) try syl_ends.append(a, p);
                            p += 1;
                        }
                    }
                }
            }
            std.debug.assert(p == n_pos + 1);
        }
        self.syl_ends = syl_ends.items;
        return self;
    }

    pub fn deinit(self: *Layout) void {
        self.arena.deinit();
    }
};

fn slotLen(src: *const Source, slot: source.Slot, comptime which: enum { min, max }) u16 {
    var r: u16 = if (which == .min) std.math.maxInt(u16) else 0;
    for (src.slotVariants(slot)) |v| {
        const len: u16 = @intCast(src.syllables[v.syllable].len);
        r = if (which == .min) @min(r, len) else @max(r, len);
    }
    return r;
}

pub const Result = struct {
    /// -log2 p(b_1:N); +inf if the string is impossible under the source.
    bits: f64,
};

/// Largest supported max motif length (= number of live rows / SIMD lanes).
pub const max_window = 64;
/// Largest supported (padded) number of regime-duration counters, kept in registers.
pub const max_cnt = 128;

/// Per-thread workspace. Reusable across documents of any length.
///
/// State layout is lane-transposed: the W live rows (one per motif start s, lane = s mod W)
/// are SIMD lanes, so `st[p]` holds motif position p of all rows as `nv` vectors of 4 doubles.
/// All rows consume the same byte, so every shift, slot transition and motif sum costs one
/// vector operation per position instead of one scalar operation per position and row.
///
/// All arrays live in one 64-byte aligned block and each array is padded to whole cache
/// lines, so workspaces of different threads never share a cache line (no false sharing).
pub const Forward = struct {
    gpa: std.mem.Allocator,
    lay: *const Layout,
    block: []align(64) f64,
    /// Vectors per position: lanes = nv * vlen >= window.
    nv: usize,
    /// [(n_pos + 1) * lanes] motif-internal forward variables (position 0 is a zero pad).
    st: []f64,
    /// [window][R*Lx][n_cnt] normalised start masses, lane-indexed by s mod window.
    s_ring: []f64,
    /// [R*Lx][lanes] Sum over duration counters of s_ring.
    ssum: []f64,
    /// [M][lanes] per-motif prefix (pre) and complete (cmp) masses.
    pre: []f64,
    cmp: []f64,
    /// [transitions][lanes] slot-end masses.
    xt: []f64,
    /// [R*Lx][lanes] motif-complete mass contracted with P(m | r, k).
    acmp: []f64,
    regime_end: []f64,
    /// Streaming state (see begin/step): current time and 1 / q_{t}.
    t: usize = 0,
    inv_q_prev: f64 = 1,

    const line = 64 / @sizeOf(f64);

    pub fn init(gpa: std.mem.Allocator, lay: *const Layout) !Forward {
        if (lay.window > max_window) return error.MotifTooLong;
        const src = lay.src;
        const RK = src.n_states * src.cfg.lexicon_size;
        const lanes = std.mem.alignForward(usize, lay.window, vlen);
        const sizes = [_]usize{
            (lay.n_pos + 1) * lanes,
            lay.window * RK * lay.n_cnt,
            RK * lanes,
            src.cfg.n_motifs * lanes,
            src.cfg.n_motifs * lanes,
            @max(1, lay.transitions.len) * lanes,
            RK * lanes,
            src.n_states,
        };
        var total: usize = 0;
        for (sizes) |n| total += std.mem.alignForward(usize, n, line);
        var self: Forward = undefined;
        self.gpa = gpa;
        self.lay = lay;
        self.nv = lanes / vlen;
        self.t = 0;
        self.inv_q_prev = 1;
        self.block = try gpa.alignedAlloc(f64, .@"64", total);
        @memset(self.block, 0);
        var off: usize = 0;
        const fields = [_]*[]f64{ &self.st, &self.s_ring, &self.ssum, &self.pre, &self.cmp, &self.xt, &self.acmp, &self.regime_end };
        for (fields, sizes) |f, n| {
            f.* = self.block[off..][0..n];
            off += std.mem.alignForward(usize, n, line);
        }
        return self;
    }

    pub fn deinit(self: *Forward) void {
        self.gpa.free(self.block);
    }

    /// Compute -log2 p(bytes). If `nll` is given (same length as `bytes`), it receives the
    /// exact per-byte predictive code lengths -log2 p(b_t | b_<t) in bits.
    pub fn run(self: *Forward, bytes: []const u8, nll: ?[]f32) Result {
        return self.runRecord(bytes, nll, null);
    }

    /// Quantities of the forward pass kept for the backward pass (posterior.zig).
    pub const Record = struct {
        /// [N * R*Lx*n_cnt] normalised start masses S~_s for s = 0..N-1.
        s_tilde: []f64,
        /// [N + 1] predictive probabilities q_t = p(b_t | b_<t) (index 0 unused).
        q: []f64,
    };

    pub fn runRecord(self: *Forward, bytes: []const u8, nll: ?[]f32, rec: ?Record) Result {
        const z = perf.zone("synth.forward_doc");
        defer z.end();
        perf.count("synth.forward_bytes", bytes.len);
        if (nll) |v| std.debug.assert(v.len == bytes.len);
        if (bytes.len == 0) return .{ .bits = 0 };
        return switch (self.nv) {
            inline 1...max_window / vlen => |n| self.runLanes(n, bytes, nll, rec),
            else => unreachable,
        };
    }

    pub inline fn vecs(buf: []f64) [*]V {
        return @ptrCast(@alignCast(buf.ptr));
    }

    /// Clear the motif-internal rows (used before recomputing rows from an arbitrary time).
    pub fn resetRows(self: *Forward) void {
        @memset(self.st, 0);
    }

    /// Step 1 of the forward recursion: advance all motif-internal rows by the byte with
    /// alphabet index `ai` at time t. Rows hold masses normalised up to t-1 afterwards
    /// (`inv_q_prev` = 1 / q_{t-1}); the lane of start s = t-1 is (re)initialised.
    pub fn stepRows(self: *Forward, comptime n: usize, t: usize, ai: u8, inv_q_prev: f64) void {
        const lay = self.lay;
        const lanes = n * vlen;
        const zero: V = @splat(0);
        const kshift = lay.kshift[@as(usize, ai) * lay.stride ..][0..lay.stride];
        const emis = lay.emis[@as(usize, ai) * lay.stride ..][0..lay.stride];
        const st = vecs(self.st);
        const xt = vecs(self.xt);

        // The lane of start s = t-1 held the expired row s = t-1-W: clear it via the
        // scale vector and initialise it with the first-slot entries below.
        const lane_f = (t - 1) % lay.window;
        var sc: [n]V = @splat(@as(V, @splat(inv_q_prev)));
        @as(*[lanes]f64, @ptrCast(&sc))[lane_f] = 0;

        for (lay.transitions, 0..) |tr, ti| {
            var x: [n]V = @splat(zero);
            for (lay.trans_ends[tr.ends_off..][0..tr.ends_len]) |p| {
                inline for (0..n) |i| x[i] += st[p * n + i];
            }
            inline for (0..n) |i| xt[ti * n + i] = x[i] * sc[i];
        }
        {
            var p: usize = lay.n_pos;
            while (p >= 1) : (p -= 1) {
                const k: V = @splat(kshift[p]);
                inline for (0..n) |i| st[p * n + i] = st[(p - 1) * n + i] * sc[i] * k;
            }
        }
        for (lay.transitions, 0..) |tr, ti| {
            for (lay.trans_entries[tr.entries_off..][0..tr.entries_len]) |e| {
                const f: V = @splat(e.weight * emis[e.pos]);
                inline for (0..n) |i| st[e.pos * n + i] = xt[ti * n + i] * f;
            }
        }
        for (lay.first_entries) |e| self.st[e.pos * lanes + lane_f] = e.weight * emis[e.pos];
    }

    /// Steps 2 and 3: per-motif prefix/complete masses, contracted with P(m | r, k) into
    /// `acmp` (complete) and, if requested, `apre_out` (prefix). Returns the unnormalised
    /// predictive Sum_s Sum_rk ssum * apre (= q_t during a normal forward pass).
    pub fn contractRows(self: *Forward, comptime n: usize, apre_out: ?[]f64) f64 {
        const lay = self.lay;
        const src = lay.src;
        const R = src.n_states;
        const Lx = src.cfg.lexicon_size;
        const zero: V = @splat(0);
        const rep: V = @splat(src.cfg.repeat_prob);
        const not_rep: V = @splat(1 - src.cfg.repeat_prob);
        const st = vecs(self.st);
        const ssum = vecs(self.ssum);
        const pre = vecs(self.pre);
        const cmp = vecs(self.cmp);
        const acmp = vecs(self.acmp);
        const apre: ?[*]V = if (apre_out) |a| vecs(a) else null;

        for (lay.motif_range, 0..) |rg, m| {
            var acc: [n]V = @splat(zero);
            for (rg[0]..rg[1]) |p| {
                inline for (0..n) |i| acc[i] += st[p * n + i];
            }
            var c: [n]V = @splat(zero);
            for (lay.final_ends[lay.final_off[m]..lay.final_off[m + 1]]) |p| {
                inline for (0..n) |i| c[i] += st[p * n + i];
            }
            inline for (0..n) |i| {
                pre[m * n + i] = acc[i];
                cmp[m * n + i] = c[i];
            }
        }

        // The lexicon tables of a state are those of its regime: contract once per regime and
        // reuse the result for every topic.
        const Rb = src.cfg.n_regimes;
        const T = src.cfg.n_topics;
        std.debug.assert(R == Rb * T);
        var qv: [n]V = @splat(zero);
        for (0..Rb) |r| {
            var pr: [n]V = @splat(zero);
            var cr: [n]V = @splat(zero);
            for (0..Lx) |k| {
                const m = src.lexicon[r * Lx + k];
                const w: V = @splat(src.lexicon_prob[r * Lx + k]);
                inline for (0..n) |i| {
                    pr[i] += w * pre[m * n + i];
                    cr[i] += w * cmp[m * n + i];
                }
            }
            for (0..Lx) |k| {
                const key = src.lexicon[r * Lx + k];
                var ap: [n]V = undefined;
                var ac: [n]V = undefined;
                inline for (0..n) |i| {
                    ap[i] = rep * pre[key * n + i] + not_rep * pr[i];
                    ac[i] = rep * cmp[key * n + i] + not_rep * cr[i];
                }
                for (0..T) |tp| {
                    const rk = (tp * Rb + r) * Lx + k;
                    inline for (0..n) |i| {
                        qv[i] += ssum[rk * n + i] * ap[i];
                        acmp[rk * n + i] = ac[i];
                        if (apre) |a| a[rk * n + i] = ap[i];
                    }
                }
            }
        }
        var q: f64 = 0;
        inline for (0..n) |i| q += @reduce(.Add, qv[i]);
        return q;
    }

    // ------------------------------------------------------------ streaming interface
    // begin() followed by step() per byte. step(unobserved()) advances without observing a
    // byte (prior propagation). copyFrom() clones the complete state, so a prefix can be
    // shared by several continuations.

    /// Alphabet index of the "unobserved byte" for `step`.
    pub fn unobserved(self: *const Forward) u8 {
        return @intCast(self.lay.src.alphabetSize());
    }

    pub fn begin(self: *Forward) void {
        const src = self.lay.src;
        const Lx = src.cfg.lexicon_size;
        const RK = src.n_states * Lx;
        const NC = self.lay.n_cnt;
        const lanes = self.nv * vlen;
        @memset(self.st, 0);
        @memset(self.ssum, 0);
        @memset(self.s_ring, 0);
        for (0..RK) |rk| {
            const v = src.regime_init[rk / Lx] * src.key_prob[rk];
            self.s_ring[rk * NC] = v;
            self.ssum[rk * lanes] = v;
        }
        self.t = 0;
        self.inv_q_prev = 1;
    }

    /// Advance by one byte (alphabet index, or `unobserved()`); returns q_t = p(b_t | past),
    /// which is 1 for an unobserved byte and 0 for an impossible one.
    pub fn step(self: *Forward, ai: u8) f64 {
        return switch (self.nv) {
            inline 1...max_window / vlen => |n| self.stepLanes(n, ai),
            else => unreachable,
        };
    }

    fn stepLanes(self: *Forward, comptime n: usize, ai: u8) f64 {
        const lay = self.lay;
        self.t += 1;
        self.stepRows(n, self.t, ai, self.inv_q_prev);
        const q = self.contractRows(n, null);
        if (!(q > 0)) return 0;
        const inv_q = 1.0 / q;
        switch (lay.n_cnt / vlen) {
            inline 1...max_cnt / vlen => |ncv| self.contextStep(ncv, self.t % lay.window, inv_q),
            else => unreachable,
        }
        self.inv_q_prev = inv_q;
        return q;
    }

    /// Copy the complete state of `other` (same layout).
    pub fn copyFrom(self: *Forward, other: *const Forward) void {
        @memcpy(self.block, other.block);
        self.t = other.t;
        self.inv_q_prev = other.inv_q_prev;
    }

    fn runLanes(self: *Forward, comptime n: usize, bytes: []const u8, nll: ?[]f32, rec: ?Record) Result {
        const lay = self.lay;
        const src = lay.src;
        const cfg = src.cfg;
        const R = src.n_states;
        const Lx = cfg.lexicon_size;
        const RK = R * Lx;
        const NC = lay.n_cnt;
        const W = lay.window;
        const lanes = n * vlen;
        const N = bytes.len;
        const ctx_len = RK * NC;

        @memset(self.st, 0);
        @memset(self.ssum, 0);
        @memset(self.s_ring, 0);

        // S_0 (lane 0): a regime and its key are drawn, then the first motif starts at byte 1.
        for (0..RK) |rk| {
            const v = src.regime_init[rk / Lx] * src.key_prob[rk];
            self.s_ring[rk * NC] = v;
            self.ssum[rk * lanes] = v;
        }
        if (rec) |r| {
            std.debug.assert(r.s_tilde.len >= N * ctx_len and r.q.len >= N + 1);
            @memcpy(r.s_tilde[0..ctx_len], self.s_ring[0..ctx_len]);
            r.q[0] = 1;
        }

        var inv_q_prev: f64 = 1;
        var total_ln: f64 = 0;

        for (1..N + 1) |t| {
            const ai = src.alpha_index[bytes[t - 1]];
            if (ai == source.not_in_alphabet) return impossible(nll, t);

            // ---- 1. advance all rows by byte b_t ----
            self.stepRows(n, t, ai, inv_q_prev);
            // ---- 2.+3. contract with P(m | r, k): predictive q_t, per-context completion ----
            const q = self.contractRows(n, null);
            if (!(q > 0)) return impossible(nll, t);
            const inv_q = 1.0 / q;
            total_ln += @log(q);
            if (nll) |v| v[t - 1] = @floatCast(-@log2(q));
            if (rec) |r| r.q[t] = q;
            inv_q_prev = inv_q;
            if (t == N) break;

            // ---- 4.+5. motif ends per context, hazards, regime switches -> S_t ----
            switch (NC / vlen) {
                inline 1...max_cnt / vlen => |ncv| self.contextStep(ncv, t % W, inv_q),
                else => unreachable,
            }
            if (rec) |r| @memcpy(r.s_tilde[t * ctx_len ..][0..ctx_len], self.s_ring[(t % W) * ctx_len ..][0..ctx_len]);
        }
        return .{ .bits = -total_ln / std.math.ln2 };
    }

    /// For every context (r, k): motif-end masses E(c) = Sum_lanes S_lane(r, k, c) * acmp
    /// accumulated in registers, then the duration hazard: continue to counter c+1 with
    /// 1 - h(c+1) or end the regime with h(c+1). Writes S_t into lane `lane_n`.
    fn contextStep(self: *Forward, comptime ncv: usize, lane_n: usize, inv_q: f64) void {
        const lay = self.lay;
        const src = lay.src;
        const R = src.n_states;
        const Lx = src.cfg.lexicon_size;
        const RK = R * Lx;
        const NC = ncv * vlen;
        const W = lay.window;
        const lanes = self.nv * vlen;
        const zero: V = @splat(0);
        const scale: V = @splat(inv_q);
        const snew = self.s_ring[lane_n * RK * NC ..][0 .. RK * NC];

        for (0..R) |r| {
            const hz = lay.haz_v[r * NC ..][0..NC];
            const sv = lay.surv_v[r * NC ..][0..NC];
            var re: V = zero;
            for (0..Lx) |k| {
                const rk = r * Lx + k;
                var e: [ncv]V = @splat(zero);
                for (self.acmp[rk * lanes ..][0..W], 0..) |a, lane| {
                    if (a == 0) continue;
                    const av: V = @splat(a);
                    const s = self.s_ring[(lane * RK + rk) * NC ..][0..NC];
                    inline for (0..ncv) |j| e[j] += @as(V, s[j * vlen ..][0..vlen].*) * av;
                }
                // out[c] = (1 - h(c)) * E(c-1): shift E by one counter across vectors.
                // (E is fully computed above before lane_n's old values are overwritten.)
                const out = snew[rk * NC ..][0..NC];
                var prev: V = zero;
                var sum: V = zero;
                inline for (0..ncv) |j| {
                    const ej = e[j] * scale;
                    re += @as(V, hz[j * vlen ..][0..vlen].*) * ej;
                    const shifted = @shuffle(f64, prev, ej, [4]i32{ 3, -1, -2, -3 });
                    const o = @as(V, sv[j * vlen ..][0..vlen].*) * shifted;
                    out[j * vlen ..][0..vlen].* = o;
                    sum += o;
                    prev = ej;
                }
                var total = @reduce(.Add, sum);
                const loop = lay.loop_v[r];
                if (loop != 0) {
                    // saturating last counter: stay there with 1 - h(n_max)
                    const last = lay.src.cfg.regime_len_max - 1;
                    const add = loop * @as([NC]f64, @bitCast(e))[last] * inv_q;
                    out[last] += add;
                    total += add;
                }
                self.ssum[rk * lanes + lane_n] = total;
            }
            self.regime_end[r] = @reduce(.Add, re);
        }
        // Regime ended: switch regime (and possibly topic), draw a new key, counter 0.
        var into_buf: [256]f64 = undefined;
        src.transInto(self.regime_end, into_buf[0..R]);
        for (0..R) |r2| {
            const into = into_buf[r2];
            for (0..Lx) |k| {
                const rk = r2 * Lx + k;
                const v = into * src.key_prob[rk];
                snew[rk * NC] += v; // counter 0 may hold the saturating self-loop (n_max = 1)
                self.ssum[rk * lanes + lane_n] += v;
            }
        }
    }

    fn impossible(nll: ?[]f32, t: usize) Result {
        if (nll) |v| @memset(v[t - 1 ..], std.math.inf(f32));
        return .{ .bits = std.math.inf(f64) };
    }
};

// ------------------------------------------------------------------------------------
// Verification: independent brute-force enumeration of the generative process.
// ------------------------------------------------------------------------------------

/// p(b_1:N) by exhaustive recursion over all latent paths (tiny sources only).
pub fn bruteForceProb(src: *const Source, bytes: []const u8) f64 {
    const B = Brute{ .src = src, .b = bytes };
    var total: f64 = 0;
    for (0..src.n_states) |r| {
        for (0..src.cfg.lexicon_size) |k| {
            const p = src.regime_init[r] * src.keyProb(@intCast(r), @intCast(k));
            total += B.motifStart(@intCast(r), @intCast(k), 0, 0, p);
        }
    }
    return total;
}

const Brute = struct {
    src: *const Source,
    b: []const u8,

    fn motifStart(B: Brute, r: u32, k: u32, completed: u32, t: usize, p: f64) f64 {
        if (t == B.b.len) return p;
        var total: f64 = 0;
        for (0..B.src.cfg.n_motifs) |mi| {
            const m: u32 = @intCast(mi);
            const pm = B.src.motifChoiceProb(r, k, m);
            if (pm == 0) continue;
            total += B.slot(r, k, completed, m, 0, t, p * pm);
        }
        return total;
    }

    fn slot(B: Brute, r: u32, k: u32, completed: u32, m: u32, i: usize, t0: usize, p0: f64) f64 {
        if (t0 == B.b.len) return p0;
        const slots = B.src.motifSlots(m);
        var total: f64 = 0;
        for (B.src.slotVariants(slots[i])) |v| {
            var p = p0 * v.weight;
            var t = t0;
            var horizon = false;
            for (B.src.syllableChars(v.syllable)) |c| {
                if (t == B.b.len) {
                    horizon = true;
                    break;
                }
                p *= B.src.emission(B.b[t], c);
                t += 1;
            }
            if (horizon) {
                total += p;
            } else if (i + 1 < slots.len) {
                total += B.slot(r, k, completed, m, i + 1, t, p);
            } else {
                total += B.motifEnd(r, k, completed, t, p);
            }
        }
        return total;
    }

    fn motifEnd(B: Brute, r: u32, k: u32, completed0: u32, t: usize, p: f64) f64 {
        if (t == B.b.len) return p;
        const completed = completed0 + 1;
        const h = B.src.hazardAt(r, completed);
        var total: f64 = 0;
        if (h < 1) total += B.motifStart(r, k, completed, t, p * (1 - h));
        if (h > 0) {
            const R = B.src.n_states;
            for (0..R) |r2| {
                const tr = B.src.regime_trans[r * R + r2];
                if (tr == 0) continue;
                for (0..B.src.cfg.lexicon_size) |k2| {
                    total += B.motifStart(@intCast(r2), @intCast(k2), 0, t, p * h * tr * B.src.keyProb(@intCast(r2), @intCast(k2)));
                }
            }
        }
        return total;
    }
};

const testing = std.testing;
const Rng = @import("../core/rng.zig").Rng;
const sampler = @import("sampler.zig");

test "forward matches brute-force enumeration on the tiny sources" {
    const gpa = testing.allocator;
    for ([_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 }) |seed| {
        // seeds 4 to 6: tiny source with a topic level (3x the states, so shorter strings
        // keep the enumeration small); 7 and 8: topics with geometric regime durations
        const cfg: source.Config = if (seed <= 3) .tiny else if (seed <= 6) .tiny_topics else .tiny_geometric;
        var src = try Source.build(gpa, cfg, seed);
        defer src.deinit();
        var lay = try Layout.init(gpa, &src);
        defer lay.deinit();
        var fw = try Forward.init(gpa, &lay);
        defer fw.deinit();

        var rng = Rng.init(seed);
        for (0..20) |_| {
            var buf: [9]u8 = undefined;
            const n = 1 + rng.below(if (seed <= 3) buf.len else if (seed <= 6) 7 else 6);
            for (buf[0..n]) |*x| x.* = src.cfg.alphabet[@intCast(rng.below(src.alphabetSize()))];
            const exact = bruteForceProb(&src, buf[0..n]);
            const got = fw.run(buf[0..n], null).bits;
            try testing.expectApproxEqRel(-@log2(exact), got, 1e-12);
        }
    }
}

test "forward distribution is normalised over all strings of length N" {
    const gpa = testing.allocator;
    for ([_]source.Config{ .tiny, .tiny_topics, .tiny_geometric }) |cfg| {
        var src = try Source.build(gpa, cfg, 7);
        defer src.deinit();
        var lay = try Layout.init(gpa, &src);
        defer lay.deinit();
        var fw = try Forward.init(gpa, &lay);
        defer fw.deinit();

        const N = 8;
        var total: f64 = 0;
        var buf: [N]u8 = undefined;
        for (0..(@as(usize, 1) << N)) |code| {
            for (0..N) |i| buf[i] = src.cfg.alphabet[(code >> @intCast(i)) & 1];
            total += std.math.exp2(-fw.run(&buf, null).bits);
        }
        try testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);
    }
}

test "sampler and forward describe the same distribution (tiny sources, empirical)" {
    // Frequencies of all 2^N strings over many sampled documents must match the exact
    // probabilities within sampling noise; this ties the sampler's topic/regime draws to the
    // transition matrix used by the forward pass.
    const gpa = testing.allocator;
    for ([_]source.Config{ .tiny, .tiny_topics, .tiny_geometric }) |cfg| {
        var src = try Source.build(gpa, cfg, 2);
        defer src.deinit();
        var lay = try Layout.init(gpa, &src);
        defer lay.deinit();
        var fw = try Forward.init(gpa, &lay);
        defer fw.deinit();
        const N = 7;
        const n_docs = 200_000;
        var counts: [1 << N]u32 = @splat(0);
        var bytes: [N]u8 = undefined;
        var labels: [N]sampler.Label = undefined;
        var rng = Rng.init(123);
        for (0..n_docs) |_| {
            _ = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
            var code: usize = 0;
            for (bytes, 0..) |b, i| code |= @as(usize, src.alpha_index[b]) << @intCast(i);
            counts[code] += 1;
        }
        var worst: f64 = 0;
        for (0..(1 << N)) |code| {
            for (0..N) |i| bytes[i] = src.cfg.alphabet[(code >> @intCast(i)) & 1];
            const p = std.math.exp2(-fw.run(&bytes, null).bits);
            const sd = @sqrt(p * (1 - p) / n_docs);
            const z = @abs(@as(f64, @floatFromInt(counts[code])) / n_docs - p) / @max(sd, 1e-12);
            worst = @max(worst, z);
        }
        // 128 cells: the largest |z| of a correct sampler stays well below 5
        try testing.expect(worst < 5);
    }
}

test "per-byte predictive is causal and sums to the total" {
    const gpa = testing.allocator;
    var src = try Source.build(gpa, .ambiguous, 11);
    defer src.deinit();
    var lay = try Layout.init(gpa, &src);
    defer lay.deinit();
    var fw = try Forward.init(gpa, &lay);
    defer fw.deinit();

    const N = 600;
    var bytes: [N]u8 = undefined;
    var labels: [N]sampler.Label = undefined;
    var rng = Rng.init(99);
    _ = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);

    var nll_a: [N]f32 = undefined;
    var nll_b: [N]f32 = undefined;
    const ra = fw.run(&bytes, &nll_a);
    var sum: f64 = 0;
    for (nll_a) |x| sum += x;
    try testing.expectApproxEqRel(ra.bits, sum, 1e-5); // f32 per-byte storage

    // Perturb the suffix from position u on: predictions before u must not change.
    const u = 300;
    for (bytes[u..]) |*x| x.* = src.cfg.alphabet[0];
    _ = fw.run(&bytes, &nll_b);
    try testing.expectEqualSlices(f32, nll_a[0..u], nll_b[0..u]);
}

test "joint code length along the true path upper-bounds the marginal" {
    const gpa = testing.allocator;
    var src = try Source.build(gpa, .distinct, 5);
    defer src.deinit();
    var lay = try Layout.init(gpa, &src);
    defer lay.deinit();
    var fw = try Forward.init(gpa, &lay);
    defer fw.deinit();

    var bytes: [1024]u8 = undefined;
    var labels: [1024]sampler.Label = undefined;
    for (0..8) |d| {
        var rng = Rng.derive(1, 2, d);
        const res = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
        const marginal = fw.run(&bytes, null).bits;
        try testing.expect(std.math.isFinite(marginal));
        // -log p(b) <= -log p(b, z)  <=>  H(z | b) contribution >= 0
        try testing.expect(marginal <= res.bitsJoint() + 1e-9);
    }
}

test "joint probability of the tiny sampler matches its brute-force marginal bound" {
    // Sampled documents from the tiny source are scored with both implementations.
    const gpa = testing.allocator;
    var src = try Source.build(gpa, .tiny, 4);
    defer src.deinit();
    var lay = try Layout.init(gpa, &src);
    defer lay.deinit();
    var fw = try Forward.init(gpa, &lay);
    defer fw.deinit();
    var bytes: [10]u8 = undefined;
    var labels: [10]sampler.Label = undefined;
    for (0..10) |d| {
        var rng = Rng.derive(3, 0, d);
        const res = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
        const exact = -@log2(bruteForceProb(&src, &bytes));
        try testing.expectApproxEqRel(exact, fw.run(&bytes, null).bits, 1e-12);
        try testing.expect(exact <= res.bitsJoint() + 1e-9);
    }
}
