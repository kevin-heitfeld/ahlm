//! Minimal data-parallel loop: `forEach` distributes item indices over a fixed number of
//! threads with an atomic work counter (dynamic scheduling, good for uneven item costs).
//! The calling thread participates as worker 0. Item functions receive the worker index
//! so that callers can use preallocated per-thread scratch memory and accumulators.

const std = @import("std");

pub fn defaultThreadCount() usize {
    return std.Thread.getCpuCount() catch 1;
}

pub fn forEach(
    n_threads_requested: usize,
    n_items: usize,
    context: anytype,
    comptime func: fn (@TypeOf(context), item: usize, worker: usize) void,
) !void {
    const Ctx = @TypeOf(context);
    const n_threads = @max(1, @min(n_threads_requested, n_items));

    const Shared = struct {
        next: std.atomic.Value(usize) = .init(0),
        n_items: usize,
        ctx: Ctx,

        fn run(shared: *@This(), worker: usize) void {
            while (true) {
                const i = shared.next.fetchAdd(1, .monotonic);
                if (i >= shared.n_items) break;
                func(shared.ctx, i, worker);
            }
        }
    };

    var shared: Shared = .{ .n_items = n_items, .ctx = context };
    if (n_threads == 1) {
        shared.run(0);
        return;
    }

    var threads: [256]std.Thread = undefined;
    const n_spawn = @min(n_threads - 1, threads.len);
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();
    while (spawned < n_spawn) : (spawned += 1) {
        threads[spawned] = try std.Thread.spawn(.{}, Shared.run, .{ &shared, spawned + 1 });
    }
    shared.run(0);
}

test "forEach visits every item exactly once" {
    var hits: [1000]std.atomic.Value(u32) = undefined;
    for (&hits) |*h| h.* = .init(0);
    const Ctx = struct {
        hits: *[1000]std.atomic.Value(u32),
        fn f(ctx: @This(), i: usize, _: usize) void {
            _ = ctx.hits[i].fetchAdd(1, .monotonic);
        }
    };
    try forEach(8, hits.len, Ctx{ .hits = &hits }, Ctx.f);
    for (&hits) |*h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
}
