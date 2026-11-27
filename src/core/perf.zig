//! Lightweight performance instrumentation.
//!
//! Usage:
//!     const z = perf.zone("synth.forward_doc");
//!     defer z.end();
//!     perf.count("synth.bytes_scored", n);
//!
//! Each distinct zone/counter name owns one static `Stat` that is registered lazily in a
//! lock-free list on first use. Zone statistics (calls, total, min, max) are kept with
//! atomics, so zones are thread-safe but should be placed at coarse granularity
//! (per document, per phase), never inside per-byte inner loops.
//!
//! Timestamps use the invariant TSC (rdtsc). The TSC frequency is calibrated against
//! the monotonic clock between `begin()` and `report()`, so no sleep is needed.
//! Build with `-Dperf=false` to compile all zones out.
//!
//! For deeper analysis use external profilers (VTune, WPR/WPA) on a ReleaseFast build;
//! see README.md.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");

pub const enabled = build_options.perf and builtin.cpu.arch == .x86_64;

pub inline fn ticks() u64 {
    if (comptime builtin.cpu.arch == .x86_64) {
        var lo: u32 = undefined;
        var hi: u32 = undefined;
        asm volatile ("rdtsc"
            : [lo] "={eax}" (lo),
              [hi] "={edx}" (hi),
        );
        return (@as(u64, hi) << 32) | lo;
    } else {
        return 0;
    }
}

const Kind = enum { zone, counter };

pub const Stat = struct {
    name: []const u8,
    kind: Kind,
    calls: std.atomic.Value(u64) = .init(0),
    total: std.atomic.Value(u64) = .init(0),
    min: std.atomic.Value(u64) = .init(std.math.maxInt(u64)),
    max: std.atomic.Value(u64) = .init(0),
    registered: std.atomic.Value(bool) = .init(false),
    next: ?*Stat = null,
};

var head: std.atomic.Value(?*Stat) = .init(null);

fn register(s: *Stat) void {
    if (s.registered.load(.acquire)) return;
    if (s.registered.swap(true, .acq_rel)) return;
    var h = head.load(.acquire);
    while (true) {
        s.next = h;
        h = head.cmpxchgWeak(h, s, .acq_rel, .acquire) orelse return;
    }
}

fn atomicMin(v: *std.atomic.Value(u64), x: u64) void {
    var cur = v.load(.monotonic);
    while (x < cur) cur = v.cmpxchgWeak(cur, x, .monotonic, .monotonic) orelse return;
}

fn atomicMax(v: *std.atomic.Value(u64), x: u64) void {
    var cur = v.load(.monotonic);
    while (x > cur) cur = v.cmpxchgWeak(cur, x, .monotonic, .monotonic) orelse return;
}

pub const Scope = if (enabled) struct {
    stat: *Stat,
    start: u64,

    pub inline fn end(self: @This()) void {
        const d = ticks() -% self.start;
        _ = self.stat.calls.fetchAdd(1, .monotonic);
        _ = self.stat.total.fetchAdd(d, .monotonic);
        atomicMin(&self.stat.min, d);
        atomicMax(&self.stat.max, d);
    }
} else struct {
    pub inline fn end(_: @This()) void {}
};

/// Start a named timing zone. Call `.end()` on the result (typically via `defer`).
pub inline fn zone(comptime name: []const u8) Scope {
    if (comptime !enabled) return .{};
    const S = struct {
        var stat: Stat = .{ .name = name, .kind = .zone };
    };
    register(&S.stat);
    return .{ .stat = &S.stat, .start = ticks() };
}

/// Add `n` to a named event counter (bytes processed, states updated, ...).
pub inline fn count(comptime name: []const u8, n: u64) void {
    if (comptime !enabled) return;
    const S = struct {
        var stat: Stat = .{ .name = name, .kind = .counter };
    };
    register(&S.stat);
    _ = S.stat.calls.fetchAdd(1, .monotonic);
    _ = S.stat.total.fetchAdd(n, .monotonic);
}

var t0_clock: std.Io.Timestamp = undefined;
var t0_ticks: u64 = 0;

/// Mark the start of the measured run (used for TSC calibration and wall-time shares).
pub fn begin(io: std.Io) void {
    t0_clock = std.Io.Clock.awake.now(io);
    t0_ticks = ticks();
}

/// Print all zones and counters, sorted by total time. Must be called after all worker
/// threads have been joined.
pub fn report(io: std.Io, w: *std.Io.Writer) !void {
    if (comptime !enabled) return;
    const wall_ns: f64 = @floatFromInt(t0_clock.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
    const dt: f64 = @floatFromInt(ticks() -% t0_ticks);
    if (wall_ns <= 0 or dt <= 0) return;
    const ns_per_tick = wall_ns / dt;

    var buf: [128]*Stat = undefined;
    var n: usize = 0;
    var it = head.load(.acquire);
    while (it) |s| : (it = s.next) {
        if (n < buf.len) {
            buf[n] = s;
            n += 1;
        }
    }
    const stats = buf[0..n];
    std.mem.sort(*Stat, stats, {}, struct {
        fn lt(_: void, a: *Stat, b: *Stat) bool {
            if (a.kind != b.kind) return a.kind == .zone;
            return a.total.load(.monotonic) > b.total.load(.monotonic);
        }
    }.lt);

    try w.print("\n== perf (wall {d:.3} s, TSC {d:.3} GHz) ==\n", .{ wall_ns * 1e-9, 1.0 / ns_per_tick });
    try w.print("{s:<34} {s:>10} {s:>12} {s:>11} {s:>11} {s:>11} {s:>7}\n", .{ "zone", "calls", "total ms", "mean us", "min us", "max us", "%wall" });
    for (stats) |s| {
        if (s.kind != .zone) continue;
        const calls = s.calls.load(.monotonic);
        if (calls == 0) continue;
        const total_ns = @as(f64, @floatFromInt(s.total.load(.monotonic))) * ns_per_tick;
        try w.print("{s:<34} {d:>10} {d:>12.2} {d:>11.2} {d:>11.2} {d:>11.2} {d:>6.1}%\n", .{
            s.name,
            calls,
            total_ns * 1e-6,
            total_ns * 1e-3 / @as(f64, @floatFromInt(calls)),
            @as(f64, @floatFromInt(s.min.load(.monotonic))) * ns_per_tick * 1e-3,
            @as(f64, @floatFromInt(s.max.load(.monotonic))) * ns_per_tick * 1e-3,
            100.0 * total_ns / wall_ns,
        });
    }
    var any_counter = false;
    for (stats) |s| {
        if (s.kind != .counter) continue;
        if (!any_counter) {
            try w.print("{s:<34} {s:>16} {s:>16}\n", .{ "counter", "total", "per wall s" });
            any_counter = true;
        }
        const total: f64 = @floatFromInt(s.total.load(.monotonic));
        try w.print("{s:<34} {d:>16.0} {e:>16.3}\n", .{ s.name, total, total / (wall_ns * 1e-9) });
    }
}
