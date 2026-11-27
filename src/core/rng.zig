//! Deterministic pseudo-random number generation.
//!
//! The benchmark must be bit-for-bit reproducible across machines, thread counts and
//! future Zig releases, so the generators are implemented here instead of relying on
//! the (evolving) std.Random implementations.
//!
//! - SplitMix64 (Steele, Lea, Flood 2014) for seeding and stream derivation.
//! - xoshiro256** (Blackman, Vigna 2018; public-domain reference algorithm) as the
//!   main generator.

const std = @import("std");

pub const SplitMix64 = struct {
    state: u64,

    pub fn next(self: *SplitMix64) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }
};

/// Stateless 64-bit mixer (SplitMix64 finaliser), used to derive independent streams.
pub fn mix64(x: u64) u64 {
    var sm = SplitMix64{ .state = x };
    return sm.next();
}

pub const Rng = struct {
    s: [4]u64,

    pub fn init(seed: u64) Rng {
        var sm = SplitMix64{ .state = seed };
        return .{ .s = .{ sm.next(), sm.next(), sm.next(), sm.next() } };
    }

    /// Independent stream for (seed, a, b), e.g. (data_seed, split, document index).
    /// The result does not depend on the order in which streams are created, which keeps
    /// multithreaded generation deterministic.
    pub fn derive(seed: u64, a: u64, b: u64) Rng {
        return init(mix64(mix64(seed ^ 0x6A09E667F3BCC909) ^ mix64(a +% 0xBB67AE8584CAA73B) ^ mix64(b +% 0x3C6EF372FE94F82B)));
    }

    pub fn next(self: *Rng) u64 {
        const s = &self.s;
        const result = std.math.rotl(u64, s[1] *% 5, 7) *% 9;
        const t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = std.math.rotl(u64, s[3], 45);
        return result;
    }

    /// Uniform double in [0, 1) with 53 random bits.
    pub fn uniform(self: *Rng) f64 {
        return @as(f64, @floatFromInt(self.next() >> 11)) * 0x1.0p-53;
    }

    /// Uniform integer in [0, n). Unbiased (Lemire's multiply-shift with rejection).
    pub fn below(self: *Rng, n: u64) u64 {
        std.debug.assert(n > 0);
        var m: u128 = @as(u128, self.next()) * n;
        var lo: u64 = @truncate(m);
        if (lo < n) {
            const threshold = (0 -% n) % n;
            while (lo < threshold) {
                m = @as(u128, self.next()) * n;
                lo = @truncate(m);
            }
        }
        return @intCast(m >> 64);
    }

    pub fn bernoulli(self: *Rng, p: f64) bool {
        return self.uniform() < p;
    }

    /// Sample an index from non-negative weights that sum to (approximately) `total`.
    /// Never returns an index whose weight is zero.
    pub fn categorical(self: *Rng, weights: []const f64, total: f64) usize {
        std.debug.assert(weights.len > 0);
        const u = self.uniform() * total;
        var acc: f64 = 0;
        var last_nonzero: usize = 0;
        for (weights, 0..) |w, i| {
            if (w <= 0) continue;
            acc += w;
            last_nonzero = i;
            if (u < acc) return i;
        }
        return last_nonzero; // rounding: u landed beyond the accumulated sum
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle(self: *Rng, comptime T: type, items: []T) void {
        var i = items.len;
        while (i > 1) {
            i -= 1;
            const j: usize = @intCast(self.below(i + 1));
            std.mem.swap(T, &items[i], &items[j]);
        }
    }
};

test "rng is deterministic and streams differ" {
    var a = Rng.init(42);
    var b = Rng.init(42);
    for (0..100) |_| try std.testing.expectEqual(a.next(), b.next());

    var c = Rng.derive(1, 0, 0);
    var d = Rng.derive(1, 0, 1);
    try std.testing.expect(c.next() != d.next());
}

test "below is in range and roughly uniform" {
    var r = Rng.init(7);
    var counts: [5]u32 = @splat(0);
    for (0..50_000) |_| counts[@intCast(r.below(5))] += 1;
    for (counts) |cnt| try std.testing.expect(cnt > 9_000 and cnt < 11_000);
}

test "categorical skips zero weights" {
    var r = Rng.init(3);
    const w = [_]f64{ 0, 0.5, 0, 0.5, 0 };
    for (0..1000) |_| {
        const i = r.categorical(&w, 1.0);
        try std.testing.expect(i == 1 or i == 3);
    }
}
