//! Exact posterior boundary marginals of the synthetic source:
//!   P(a syllable / motif / regime / topic ends with byte t | b_1:N)  for every t.
//! These are the oracle answers for boundary recovery (experiment E0): an exact posterior is
//! the best possible boundary predictor given the bytes, and is calibrated by construction.
//!
//! Method: forward-backward in the factorised form of forward.zig.
//!
//!   Forward (forward.zig, recorded):   S~_s(ctx)  start masses,  q_t  predictive normalisers.
//!   Segment backward:                   B^_e(ctx) = p(b_{e+1:N} | motif ended at e in ctx)
//!     B^_e(r,k,c) = (1-h_r(c+1)) T^_e(r,k,c+1) + h_r(c+1) Sum_{r'} T(r,r') Sum_k' key(r',k') T^_e(r',k',0)
//!     T^_e(rk,c)  = Sum_{e'} acmp_{e,e'}(rk) B^_{e'}(rk,c)   (+ apre_{e,N} for motifs open at N)
//!   Motif and regime boundaries at t follow from the motif-end masses E^_t(ctx):
//!     P(L2 at t) = Sum_ctx E^_t B^_t,   P(L3 at t) = Sum_ctx E^_t h(c+1) Rnew_t(r).
//!   A topic ends where a regime ends into a state of another topic (Rnew restricted to those
//!   states): P(L4 at t) = Sum_ctx E^_t h(c+1) Rnew4_t(r).
//!   Syllable boundaries need motif-internal posteriors. Inner backward rows Bin_e (one per
//!   motif end e, lane-transposed like the forward rows) are combined with the forward rows
//!   A_s through the context-contracted weight
//!     G_{s,m}(e) = Sum_ctx S~_s(ctx) P(m | ctx) B^_e(ctx),
//!     P(pos at t) = Sum_{s,e} A_s(t,pos) G_{s,m(pos)}(e) Bin_e(t,pos).
//!
//! All quantities are normalised by the forward normalisers, so the products are posterior
//! probabilities without a final division. The inner forward rows do not depend on the
//! context, so they are recomputed block-wise during the backward sweep instead of being
//! stored; only S~ and q are stored per document (O(N * contexts)).

const std = @import("std");
const source = @import("source.zig");
const Source = source.Source;
const forward = @import("forward.zig");
const Layout = forward.Layout;
const Forward = forward.Forward;
const perf = @import("../core/perf.zig");

const V = @Vector(4, f64);
const vlen = 4;

/// Backward-sweep block length (number of forward row slices kept in memory).
pub const block_len = 32;

/// Posterior probabilities that a level-1/2/3/4 segment ends with this byte.
pub const Marginals = [4]f32;

pub const Posterior = struct {
    gpa: std.mem.Allocator,
    lay: *const Layout,
    fw: Forward,
    lanes: usize,
    ctx_len: usize,

    cap_n: usize = 0,
    s_tilde: []f64 = &.{},
    q: []f64 = &.{},
    /// [N][R*Lx] H_s(rk) = Sum_c S~_s(rk, c) h_r(c+1): regime-end weight of a motif started at s.
    hs: []f64 = &.{},

    block: []align(64) f64,
    /// [block_len][syl_ends][lanes] forward rows at syllable-end positions, normalised by q_t.
    a_slices: []f64,
    /// [block_len + W][R*Lx][lanes] acmp normalised by q_t.
    acmp_slices: []f64,
    /// [R*Lx][lanes] apre at t = N normalised by q_N.
    apre_n: []f64,
    /// [(n_pos + 1)][lanes] inner backward rows, lane = motif end e mod W.
    bin: []f64,
    /// [transitions][lanes]
    ybuf: []f64,
    /// [W][R*Lx*NC] ring of B^_e, slot = e mod W.
    bhat: []f64,
    /// [R*Lx*NC + vlen] T^_t (padded for the shifted vector load).
    that: []f64,
    /// [R][NC] continuation weights 1 - h_r(c+1) for c + 1 < n_max, else 0.
    cont_v: []f64,
    /// [W (s mod W)][W (e - s - 1)][M] context-contracted segment weights G_{s,m}(e).
    gring: []f64,
    dvec: []f64,
    rnew: []f64,
    /// [R] like rnew, restricted to transitions into another topic.
    rnew4: []f64,

    /// Debug aid: largest |P(L2) via segments - P(L2) via motif-internal posteriors| seen.
    max_l2_discrepancy: f64 = 0,

    const line = 64 / @sizeOf(f64);

    pub fn init(gpa: std.mem.Allocator, lay: *const Layout) !Posterior {
        var fw = try Forward.init(gpa, lay);
        errdefer fw.deinit();
        const src = lay.src;
        const RK = src.n_states * src.cfg.lexicon_size;
        const NC = lay.n_cnt;
        const W = lay.window;
        const lanes = fw.nv * vlen;
        const sizes = [_]usize{
            block_len * lay.syl_ends.len * lanes,
            (block_len + W) * RK * lanes,
            RK * lanes,
            (lay.n_pos + 1) * lanes,
            @max(1, lay.transitions.len) * lanes,
            W * RK * NC,
            RK * NC + vlen,
            src.n_states * NC,
            W * W * src.cfg.n_motifs,
            RK,
            src.n_states,
            src.n_states,
        };
        var total: usize = 0;
        for (sizes) |n| total += std.mem.alignForward(usize, n, line);
        var self: Posterior = .{
            .gpa = gpa,
            .lay = lay,
            .fw = fw,
            .lanes = lanes,
            .ctx_len = RK * NC,
            .block = try gpa.alignedAlloc(f64, .@"64", total),
            .a_slices = undefined,
            .acmp_slices = undefined,
            .apre_n = undefined,
            .bin = undefined,
            .ybuf = undefined,
            .bhat = undefined,
            .that = undefined,
            .cont_v = undefined,
            .gring = undefined,
            .dvec = undefined,
            .rnew = undefined,
            .rnew4 = undefined,
        };
        @memset(self.block, 0);
        var off: usize = 0;
        const fields = [_]*[]f64{ &self.a_slices, &self.acmp_slices, &self.apre_n, &self.bin, &self.ybuf, &self.bhat, &self.that, &self.cont_v, &self.gring, &self.dvec, &self.rnew, &self.rnew4 };
        for (fields, sizes) |f, n| {
            f.* = self.block[off..][0..n];
            off += std.mem.alignForward(usize, n, line);
        }
        const n_max = src.cfg.regime_len_max;
        for (0..src.n_states) |r| {
            for (0..NC) |c| {
                self.cont_v[r * NC + c] = if (c + 1 < n_max) 1 - lay.haz_v[r * NC + c] else 0;
            }
        }
        return self;
    }

    pub fn deinit(self: *Posterior) void {
        self.fw.deinit();
        self.gpa.free(self.block);
        self.freeDocBuffers();
    }

    fn freeDocBuffers(self: *Posterior) void {
        if (self.cap_n == 0) return;
        self.gpa.free(self.s_tilde);
        self.gpa.free(self.q);
        self.gpa.free(self.hs);
        self.cap_n = 0;
    }

    pub fn ensureCapacity(self: *Posterior, n: usize) !void {
        if (n <= self.cap_n) return;
        self.freeDocBuffers();
        const RK = self.lay.src.n_states * self.lay.src.cfg.lexicon_size;
        self.s_tilde = try self.gpa.alloc(f64, n * self.ctx_len);
        errdefer self.gpa.free(self.s_tilde);
        self.q = try self.gpa.alloc(f64, n + 1);
        errdefer self.gpa.free(self.q);
        self.hs = try self.gpa.alloc(f64, n * RK);
        self.cap_n = n;
    }

    /// Exact forward pass (optionally writing per-byte code lengths to `nll`) followed by
    /// the backward pass writing boundary marginals to `out` (one entry per byte).
    pub fn run(self: *Posterior, bytes: []const u8, nll: ?[]f32, out: []Marginals) !forward.Result {
        std.debug.assert(out.len == bytes.len);
        const N = bytes.len;
        if (N == 0) return .{ .bits = 0 };
        try self.ensureCapacity(N);
        const res = self.fw.runRecord(bytes, nll, .{ .s_tilde = self.s_tilde, .q = self.q });
        if (!std.math.isFinite(res.bits)) {
            @memset(out, @splat(std.math.nan(f32)));
            return res;
        }
        const z = perf.zone("synth.posterior_backward_doc");
        defer z.end();
        {
            const lay = self.lay;
            const Lx = lay.src.cfg.lexicon_size;
            const RK = lay.src.n_states * Lx;
            const NC = lay.n_cnt;
            for (0..N) |s| {
                for (0..RK) |rk| {
                    const r = rk / Lx;
                    self.hs[s * RK + rk] = dot(self.s_tilde[s * self.ctx_len + rk * NC ..][0..NC], lay.haz_v[r * NC ..][0..NC]);
                }
            }
        }
        switch (self.fw.nv) {
            inline 1...forward.max_window / vlen => |n| self.backward(n, bytes, out),
            else => unreachable,
        }
        return res;
    }

    fn backward(self: *Posterior, comptime n: usize, bytes: []const u8, out: []Marginals) void {
        const N = bytes.len;
        @memset(self.bin, 0);
        @memset(self.bhat, 0);
        @memset(self.gring, 0);
        var b_end: usize = N + 1; // block covers t in [a, b_end)
        while (b_end > 1) {
            const a = if (b_end > block_len + 1) b_end - block_len else 1;
            self.recompute(n, bytes, a, b_end);
            var t = b_end - 1;
            while (true) : (t -= 1) {
                self.backStep(n, bytes, t, a, out);
                if (t == a) break;
            }
            b_end = a;
        }
    }

    /// Recompute the context-free forward rows for the block t in [a, b): keep the rows at
    /// syllable ends for t in [a, b) and acmp for t in [a, b - 1 + W].
    fn recompute(self: *Posterior, comptime n: usize, bytes: []const u8, a: usize, b: usize) void {
        const lay = self.lay;
        const src = lay.src;
        const W = lay.window;
        const N = bytes.len;
        const lanes = self.lanes;
        const RK = src.n_states * src.cfg.lexicon_size;
        const n_se = lay.syl_ends.len;
        const lo = if (a > W) a - W + 1 else 1;
        const hi = @min(N, b - 1 + W);
        const fw = &self.fw;
        fw.resetRows();
        for (lo..hi + 1) |t| {
            const ai = src.alpha_index[bytes[t - 1]];
            fw.stepRows(n, t, ai, 1.0 / self.q[t - 1]);
            const want_apre = t == N;
            _ = fw.contractRows(n, if (want_apre) self.apre_n else null);
            const inv_q = 1.0 / self.q[t];
            if (t >= a and t < b) {
                const dst = self.a_slices[(t - a) * n_se * lanes ..][0 .. n_se * lanes];
                for (lay.syl_ends, 0..) |p, i| {
                    for (0..lanes) |l| dst[i * lanes + l] = fw.st[p * lanes + l] * inv_q;
                }
            }
            if (t >= a) {
                const dst = self.acmp_slices[(t - a) * RK * lanes ..][0 .. RK * lanes];
                for (dst, fw.acmp[0 .. RK * lanes]) |*d, s| d.* = s * inv_q;
            }
            if (want_apre) {
                for (self.apre_n) |*x| x.* *= inv_q;
            }
        }
    }

    fn backStep(self: *Posterior, comptime n: usize, bytes: []const u8, t: usize, a: usize, out: []Marginals) void {
        const lay = self.lay;
        const src = lay.src;
        const cfg = src.cfg;
        const R = src.n_states;
        const Lx = cfg.lexicon_size;
        const RK = R * Lx;
        const NC = lay.n_cnt;
        const W = lay.window;
        const N = bytes.len;
        const lanes = n * vlen;
        const ctx_len = self.ctx_len;
        const n_pos = lay.n_pos;
        const zero: V = @splat(0);
        const bin = Forward.vecs(self.bin);
        const ybuf = Forward.vecs(self.ybuf);

        // ---- 1. inner backward rows: Bin_e(t, pos), lane = e mod W ----
        const lane_e = t % W;
        if (t == N) {
            // Lane e = N covers motifs complete at N and motifs still open at N.
            @memset(self.bin, 0);
            for (1..n_pos + 1) |p| self.bin[p * lanes + lane_e] = 1;
        } else {
            const ai = src.alpha_index[bytes[t]]; // b_{t+1}
            const kshift = lay.kshift[@as(usize, ai) * lay.stride ..][0..lay.stride];
            const emis = lay.emis[@as(usize, ai) * lay.stride ..][0..lay.stride];
            var sc: [n]V = @splat(@as(V, @splat(1.0 / self.q[t + 1])));
            @as(*[lanes]f64, @ptrCast(&sc))[lane_e] = 0; // lane held the dead end e = t + W

            for (lay.transitions, 0..) |tr, ti| {
                var y: [n]V = @splat(zero);
                for (lay.trans_entries[tr.entries_off..][0..tr.entries_len]) |e| {
                    const f: V = @splat(e.weight * emis[e.pos]);
                    inline for (0..n) |i| y[i] += f * bin[e.pos * n + i];
                }
                inline for (0..n) |i| ybuf[ti * n + i] = y[i] * sc[i];
            }
            for (1..n_pos) |p| {
                const k: V = @splat(kshift[p + 1]); // zero unless p+1 continues p's syllable
                inline for (0..n) |i| bin[p * n + i] = bin[(p + 1) * n + i] * k * sc[i];
            }
            inline for (0..n) |i| bin[n_pos * n + i] = zero;
            for (lay.transitions, 0..) |tr, ti| {
                for (lay.trans_ends[tr.ends_off..][0..tr.ends_len]) |p| {
                    inline for (0..n) |i| bin[p * n + i] = ybuf[ti * n + i];
                }
            }
            for (lay.final_ends) |p| self.bin[p * lanes + lane_e] = 1;
        }

        // ---- 2. segment backward: T^_t and B^_t ----
        const bh_t = self.bhat[(t % W) * ctx_len ..][0..ctx_len];
        if (t == N) {
            @memset(bh_t, 1);
            @memset(self.rnew, 1); // hazard after the last byte: probability it fires
            // ... and the probability that the switch it would cause changes the topic
            for (0..R) |r| {
                var v: f64 = 0;
                for (0..R) |r2| {
                    if (src.topicOf(@intCast(r2)) != src.topicOf(@intCast(r))) v += src.regime_trans[r * R + r2];
                }
                self.rnew4[r] = v;
            }
        } else {
            @memset(self.that, 0);
            const lane_s = t % W;
            const e_hi = @min(t + W, N);
            for (t + 1..e_hi + 1) |e2| {
                const coef = if (e2 == N) self.apre_n else self.acmp_slices[(e2 - a) * RK * lanes ..][0 .. RK * lanes];
                const bh = self.bhat[(e2 % W) * ctx_len ..][0..ctx_len];
                for (0..RK) |rk| {
                    const c0 = coef[rk * lanes + lane_s];
                    if (c0 == 0) continue;
                    axpy(self.that[rk * NC ..][0..NC], bh[rk * NC ..][0..NC], c0);
                }
            }
            // new-regime value of every state: Sum_k key(r2, k) T^_t(r2, k, 0)
            var sval: [256]f64 = undefined;
            for (0..R) |r2| {
                var s: f64 = 0;
                for (0..Lx) |k| s += src.key_prob[r2 * Lx + k] * self.that[(r2 * Lx + k) * NC];
                sval[r2] = s;
            }
            src.transBack(sval[0..R], self.rnew, self.rnew4);
            // B^_t(rk, c) = (1 - h(c+1)) T^_t(rk, c+1) + h(c+1) Rnew(r); zero for c >= n_max
            // (haz_v and cont_v are zero there). T^ is read shifted by one counter.
            for (0..RK) |rk| {
                const r = rk / Lx;
                const rn: V = @splat(self.rnew[r]);
                const hz = lay.haz_v[r * NC ..][0..NC];
                const cv = self.cont_v[r * NC ..][0..NC];
                const th = self.that[rk * NC ..];
                const o = bh_t[rk * NC ..][0..NC];
                var c: usize = 0;
                while (c < NC) : (c += vlen) {
                    const shifted: V = th[c + 1 ..][0..vlen].*;
                    o[c..][0..vlen].* = @as(V, cv[c..][0..vlen].*) * shifted + @as(V, hz[c..][0..vlen].*) * rn;
                }
                // saturating last counter (geometric durations): stay with 1 - h(n_max)
                const loop = lay.loop_v[r];
                if (loop != 0) {
                    const last = cfg.regime_len_max - 1;
                    o[last] += loop * th[last];
                }
            }
        }

        // ---- 3a. per start s of a motif ending at t: D_{s,t}(rk) = Sum_c S~_s B^_t, then
        //   P(L2 at t) = Sum_{s,rk} acmp_{s,t}(rk) D_{s,t}(rk)
        //   P(L3 at t) = Sum_{s,rk} acmp_{s,t}(rk) H_s(rk) Rnew_t(r)
        //   G_{s,m}(t) = Sum_rk P(m | rk) D_{s,t}(rk)   (segment weights for 3b) ----
        const s_lo = if (t > W) t - W else 0;
        const acmp_t = self.acmp_slices[(t - a) * RK * lanes ..][0 .. RK * lanes];
        const M = cfg.n_motifs;
        const rep = cfg.repeat_prob;
        var l2: f64 = 0;
        var l3: f64 = 0;
        var l4: f64 = 0;
        for (s_lo..t) |s| {
            const st_s = self.s_tilde[s * ctx_len ..][0..ctx_len];
            const lane = s % W;
            const hs_s = self.hs[s * RK ..][0..RK];
            for (0..R) |r| {
                var l3_r: f64 = 0;
                for (r * Lx..(r + 1) * Lx) |rk| {
                    const d = dot(st_s[rk * NC ..][0..NC], bh_t[rk * NC ..][0..NC]);
                    self.dvec[rk] = d;
                    const c0 = acmp_t[rk * lanes + lane];
                    l2 += c0 * d;
                    l3_r += c0 * hs_s[rk];
                }
                l3 += l3_r * self.rnew[r];
                l4 += l3_r * self.rnew4[r];
            }
            const g = self.gring[((s % W) * W + (t - s - 1)) * M ..][0..M];
            @memset(g, 0);
            for (0..R) |r| {
                var dsum: f64 = 0;
                for (0..Lx) |k| dsum += self.dvec[r * Lx + k];
                for (0..Lx) |k| {
                    const rk = r * Lx + k;
                    const m = src.lexicon[rk];
                    g[m] += rep * self.dvec[rk] + (1 - rep) * src.lexicon_prob[rk] * dsum;
                }
            }
        }

        // ---- 3b. syllable boundaries: Sum_{s,e} A_s(t,pos) G_{s,m}(e) Bin_e(t,pos) ----
        const n_se = lay.syl_ends.len;
        const a_t = self.a_slices[(t - a) * n_se * lanes ..][0 .. n_se * lanes];
        var l1: f64 = 0;
        var l2_inner: f64 = 0;
        for (lay.syl_ends, 0..) |p, i| {
            const info = lay.pos_info[p];
            const m = info.motif;
            // starts s in [t - off_max, t - off_min], s >= max(0, t - W)
            if (t < info.off_min) continue;
            const s_a = @max(s_lo, t -| info.off_max);
            const s_b = t - info.off_min; // inclusive
            var val: f64 = 0;
            var s = s_a;
            while (s <= s_b) : (s += 1) {
                const av = a_t[i * lanes + s % W];
                if (av == 0) continue;
                const g_s = (s % W) * W;
                var inner: f64 = 0;
                // complete ends e < N with e - t in [rem_min, rem_max]
                var e = t + info.rem_min;
                const e_b = @min(t + info.rem_max, N - 1);
                while (e <= e_b) : (e += 1) {
                    inner += self.gring[(g_s + (e - s - 1)) * M + m] * self.bin[p * lanes + e % W];
                }
                // end lane e = N: motif complete at N or still open
                if (N <= t + info.rem_max) {
                    inner += self.gring[(g_s + (N - s - 1)) * M + m] * self.bin[p * lanes + N % W];
                }
                val += av * inner;
            }
            l1 += val;
            if (info.rem_max == 0) l2_inner += val;
        }
        self.max_l2_discrepancy = @max(self.max_l2_discrepancy, @abs(l2 - l2_inner));

        out[t - 1] = .{ @floatCast(l1), @floatCast(l2), @floatCast(l3), @floatCast(l4) };
    }
};

inline fn axpy(dst: []f64, x: []const f64, alpha: f64) void {
    const av: V = @splat(alpha);
    var c: usize = 0;
    while (c + vlen <= dst.len) : (c += vlen) {
        dst[c..][0..vlen].* = @as(V, dst[c..][0..vlen].*) + @as(V, x[c..][0..vlen].*) * av;
    }
    while (c < dst.len) : (c += 1) dst[c] += x[c] * alpha;
}

inline fn dot(x: []const f64, y: []const f64) f64 {
    var acc: V = @splat(0);
    var c: usize = 0;
    while (c + vlen <= x.len) : (c += vlen) acc += @as(V, x[c..][0..vlen].*) * @as(V, y[c..][0..vlen].*);
    var s = @reduce(.Add, acc);
    while (c < x.len) : (c += 1) s += x[c] * y[c];
    return s;
}

// ------------------------------------------------------------------------------------
// Verification: brute-force boundary marginals by enumerating all latent paths.
// ------------------------------------------------------------------------------------

const max_brute_n = 16;

/// Exact marginals by exhaustive enumeration (tiny sources and N <= 16 only).
pub fn bruteForceMarginals(src: *const Source, bytes: []const u8, out: [][4]f64) f64 {
    std.debug.assert(bytes.len <= max_brute_n and out.len == bytes.len);
    var B: Brute = .{ .src = src, .b = bytes };
    for (0..src.n_states) |r| {
        for (0..src.cfg.lexicon_size) |k| {
            const p = src.regime_init[r] * src.keyProb(@intCast(r), @intCast(k));
            if (p > 0) B.motifStart(@intCast(r), @intCast(k), 0, 0, p);
        }
    }
    for (out, 0..) |*o, i| {
        for (0..4) |l| o[l] = B.acc[i][l] / (B.total + B.total_c);
    }
    return B.total + B.total_c;
}

const Brute = struct {
    src: *const Source,
    b: []const u8,
    flags: [max_brute_n][4]bool = @splat(@splat(false)),
    acc: [max_brute_n][4]f64 = @splat(@splat(0)),
    total: f64 = 0,
    /// Neumaier compensation of `total` (the topic sources sum very many tiny paths).
    total_c: f64 = 0,

    fn leaf(B: *Brute, p: f64, extra_l3_last: f64, extra_l4_last: f64) void {
        const sum = B.total + p;
        B.total_c += if (@abs(B.total) >= @abs(p)) (B.total - sum) + p else (p - sum) + B.total;
        B.total = sum;
        for (0..B.b.len) |i| {
            for (0..4) |l| {
                if (B.flags[i][l]) B.acc[i][l] += p;
            }
        }
        B.acc[B.b.len - 1][2] += extra_l3_last;
        B.acc[B.b.len - 1][3] += extra_l4_last;
    }

    fn motifStart(B: *Brute, r: u32, k: u32, completed: u32, t: usize, p: f64) void {
        if (t == B.b.len) return B.leaf(p, 0, 0);
        for (0..B.src.cfg.n_motifs) |mi| {
            const m: u32 = @intCast(mi);
            const pm = B.src.motifChoiceProb(r, k, m);
            if (pm == 0) continue;
            B.slot(r, k, completed, m, 0, t, p * pm);
        }
    }

    fn slot(B: *Brute, r: u32, k: u32, completed: u32, m: u32, i: usize, t0: usize, p0: f64) void {
        if (t0 == B.b.len) return B.leaf(p0, 0, 0);
        const slots = B.src.motifSlots(m);
        const last_slot = i + 1 == slots.len;
        for (B.src.slotVariants(slots[i])) |v| {
            var p = p0 * v.weight;
            var t = t0;
            const chars = B.src.syllableChars(v.syllable);
            var horizon = false;
            for (chars) |c| {
                if (t == B.b.len) {
                    horizon = true;
                    break;
                }
                p *= B.src.emission(B.b[t], c);
                t += 1;
            }
            if (horizon) {
                B.leaf(p, 0, 0);
                continue;
            }
            B.flags[t - 1][0] = true;
            B.flags[t - 1][1] = last_slot;
            if (!last_slot) {
                B.slot(r, k, completed, m, i + 1, t, p);
            } else {
                B.motifEnd(r, k, completed, t, p);
            }
            B.flags[t - 1][0] = false;
            B.flags[t - 1][1] = false;
        }
    }

    fn motifEnd(B: *Brute, r: u32, k: u32, completed0: u32, t: usize, p: f64) void {
        const completed = completed0 + 1;
        const h = B.src.hazardAt(r, completed);
        const R = B.src.n_states;
        // At the horizon the hazard is not decided; its marginal is the firing probability
        // (times the probability that the switch changes the topic, for level 4).
        if (t == B.b.len) {
            var sw: f64 = 0;
            for (0..R) |r2| {
                if (B.src.topicOf(@intCast(r2)) != B.src.topicOf(r)) sw += B.src.regime_trans[r * R + r2];
            }
            return B.leaf(p, p * h, p * h * sw);
        }
        if (h < 1) B.motifStart(r, k, completed, t, p * (1 - h));
        if (h > 0) {
            B.flags[t - 1][2] = true;
            for (0..R) |r2| {
                const tr = B.src.regime_trans[r * R + r2];
                if (tr == 0) continue;
                B.flags[t - 1][3] = B.src.topicOf(@intCast(r2)) != B.src.topicOf(r);
                for (0..B.src.cfg.lexicon_size) |k2| {
                    const pk = B.src.keyProb(@intCast(r2), @intCast(k2));
                    if (pk == 0) continue;
                    B.motifStart(@intCast(r2), @intCast(k2), 0, t, p * h * tr * pk);
                }
            }
            B.flags[t - 1][2] = false;
            B.flags[t - 1][3] = false;
        }
    }
};

const testing = std.testing;
const Rng = @import("../core/rng.zig").Rng;
const sampler = @import("sampler.zig");

test "posterior marginals match brute-force enumeration on the tiny sources" {
    const gpa = testing.allocator;
    for ([_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 }) |seed| {
        // seeds 5 and 6: tiny source with a topic level; 7 and 8: plus geometric durations
        const cfg: source.Config = if (seed <= 4) .tiny else if (seed <= 6) .tiny_topics else .tiny_geometric;
        var src = try Source.build(gpa, cfg, seed);
        defer src.deinit();
        var lay = try Layout.init(gpa, &src);
        defer lay.deinit();
        var post = try Posterior.init(gpa, &lay);
        defer post.deinit();

        var rng = Rng.init(seed * 17);
        for (0..12) |_| {
            var buf: [9]u8 = undefined;
            // the topic source has 3x the states: shorter strings keep the enumeration small
            const n_max: usize = if (src.cfg.regime_geometric) 6 else if (src.cfg.n_topics > 1) 7 else buf.len;
            const n: usize = 1 + @as(usize, @intCast(rng.below(n_max)));
            for (buf[0..n]) |*x| x.* = src.cfg.alphabet[@intCast(rng.below(src.alphabetSize()))];
            var exact: [9][4]f64 = undefined;
            const p = bruteForceMarginals(&src, buf[0..n], exact[0..n]);
            var got: [9]Marginals = undefined;
            const res = try post.run(buf[0..n], null, got[0..n]);
            try testing.expectApproxEqRel(-@log2(p), res.bits, 1e-12);
            for (0..n) |t| for (0..4) |l| {
                try testing.expectApproxEqAbs(exact[t][l], got[t][l], 1e-6);
            };
        }
    }
}

test "posterior marginals on long documents: block boundaries, consistency, range" {
    const gpa = testing.allocator;
    var src = try Source.build(gpa, .ambiguous, 2);
    defer src.deinit();
    var lay = try Layout.init(gpa, &src);
    defer lay.deinit();
    var post = try Posterior.init(gpa, &lay);
    defer post.deinit();

    const N = 3 * block_len + 17; // several blocks plus a partial one
    var bytes: [N]u8 = undefined;
    var labels: [N]sampler.Label = undefined;
    var out: [N]Marginals = undefined;
    var rng = Rng.init(5);
    _ = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
    const res = try post.run(&bytes, null, &out);
    try testing.expect(std.math.isFinite(res.bits));
    // Two independent routes to P(motif ends at t) must agree.
    try testing.expect(post.max_l2_discrepancy < 1e-9);
    for (out) |m| {
        // nesting: P(L3) <= P(L2) <= P(L1) <= 1
        try testing.expect(m[0] <= 1 + 1e-5 and m[0] >= -1e-6);
        try testing.expect(m[1] <= m[0] + 1e-5);
        try testing.expect(m[2] <= m[1] + 1e-5);
        try testing.expect(m[3] <= m[2] + 1e-5);
    }
}

test "every preset builds, scores and yields consistent posteriors" {
    const gpa = testing.allocator;
    for (source.Config.presets) |p| {
        var src = try Source.build(gpa, p.cfg, 1);
        defer src.deinit();
        var lay = try Layout.init(gpa, &src);
        defer lay.deinit();
        var post = try Posterior.init(gpa, &lay);
        defer post.deinit();
        const N = 200;
        var bytes: [N]u8 = undefined;
        var labels: [N]sampler.Label = undefined;
        var out: [N]Marginals = undefined;
        var rng = Rng.init(9);
        const truth = sampler.sampleDoc(&src, &rng, &bytes, &labels, null);
        const res = try post.run(&bytes, null, &out);
        try testing.expect(std.math.isFinite(res.bits));
        try testing.expect(res.bits <= truth.bitsJoint() + 1e-9);
        try testing.expect(post.max_l2_discrepancy < 1e-9);
    }
}
