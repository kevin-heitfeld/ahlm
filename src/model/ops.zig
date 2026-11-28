//! Shared GPU building blocks for the byte models: the kernel table (kernels.cu) and a small
//! owner for device buffers.

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const Device = gpu.Device;
const Kernel = gpu.Kernel;
pub const Buf = gpu.Buffer(f32);
pub const IBuf = gpu.Buffer(i32);

const kernels_src = @embedFile("kernels.cu");

pub const Kernels = struct {
    embed_fwd: Kernel,
    embed_bwd: Kernel,
    rmsnorm_fwd: Kernel,
    rmsnorm_bwd: Kernel,
    rope: Kernel,
    attn_fwd: Kernel,
    attn_bwd_pre: Kernel,
    attn_bwd_dq: Kernel,
    attn_bwd_dkv: Kernel,
    gelu_fwd: Kernel,
    gelu_bwd: Kernel,
    xent: Kernel,
    sumsq: Kernel,
    adamw: Kernel,
    // B-det (hierarchy) kernels
    route_fwd: Kernel,
    route_bwd: Kernel,
    segment_scan: Kernel,
    gather_rows: Kernel,
    scatter_add_rows: Kernel,
    ema_fwd: Kernel,
    ema_bwd: Kernel,
    dechunk_fwd: Kernel,
    dechunk_bwd: Kernel,

    pub fn load(dev: *Device, head_dim: u32) !Kernels {
        const m = try dev.compile("models", kernels_src);
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| {
            if (comptime std.mem.startsWith(u8, name, "attn_") and !std.mem.eql(u8, name, "attn_bwd_pre")) continue;
            @field(k, name) = try m.get(dev, name);
        }
        if (head_dim == 32) {
            k.attn_fwd = try m.get(dev, "attn_fwd_32");
            k.attn_bwd_dq = try m.get(dev, "attn_bwd_dq_32");
            k.attn_bwd_dkv = try m.get(dev, "attn_bwd_dkv_32");
        } else {
            k.attn_fwd = try m.get(dev, "attn_fwd_64");
            k.attn_bwd_dq = try m.get(dev, "attn_bwd_dq_64");
            k.attn_bwd_dkv = try m.get(dev, "attn_bwd_dkv_64");
        }
        return k;
    }
};

/// Owns device buffers; everything is freed at once.
pub const DevArena = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    bufs: std.ArrayList(Buf) = .empty,
    ibufs: std.ArrayList(IBuf) = .empty,

    pub fn f32s(self: *DevArena, n: usize) !Buf {
        const b = try self.dev.alloc(f32, n);
        errdefer self.dev.free(b);
        try self.bufs.append(self.gpa, b);
        return b;
    }

    pub fn i32s(self: *DevArena, n: usize) !IBuf {
        const b = try self.dev.alloc(i32, n);
        errdefer self.dev.free(b);
        try self.ibufs.append(self.gpa, b);
        return b;
    }

    pub fn deinit(self: *DevArena) void {
        for (self.bufs.items) |b| self.dev.free(b);
        for (self.ibufs.items) |b| self.dev.free(b);
        self.bufs.deinit(self.gpa);
        self.ibufs.deinit(self.gpa);
    }

    pub fn bytes(self: *const DevArena) usize {
        var n: usize = 0;
        for (self.bufs.items) |b| n += b.bytes();
        for (self.ibufs.items) |b| n += b.bytes();
        return n;
    }
};

pub fn grid1(n: usize, block: usize) [3]u32 {
    return .{ @intCast(@max(1, (n + block - 1) / block)), 1, 1 };
}

pub fn ci(x: usize) c_int {
    return @intCast(x);
}

pub const AdamW = struct {
    lr: f32 = 1e-3,
    beta1: f32 = 0.9,
    beta2: f32 = 0.95,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.1,
    /// Global gradient-norm clipping threshold (0 = off).
    clip: f32 = 1.0,
};

const Tensor = @import("config.zig").Tensor;

/// One AdamW update over all `tensors` (weight decay where `tensor.decay`), with global-norm
/// clipping over the whole gradient buffer. `step` is the 1-based step count after this update.
/// Returns the gradient norm before clipping.
pub fn adamwStep(dev: *Device, k: *const Kernels, tensors: []const Tensor, params: Buf, grads: Buf, m: Buf, v: Buf, scalar: Buf, step: u64, hp: AdamW) !f32 {
    try dev.zero(f32, scalar);
    try dev.launch(k.sumsq, .{ dev.sm_count * 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ grads.ptr, @as(i64, @intCast(grads.len)), scalar.ptr });
    var sq: [1]f32 = undefined;
    try dev.download(f32, &sq, scalar);
    const norm = @sqrt(sq[0]);
    const gscale: f32 = if (hp.clip > 0 and norm > hp.clip) hp.clip / norm else 1;
    const s: f32 = @floatFromInt(step);
    const bc1 = 1 - std.math.pow(f32, hp.beta1, s);
    const bc2 = 1 - std.math.pow(f32, hp.beta2, s);
    for (tensors) |t| {
        const n = t.len();
        const wd: f32 = if (t.decay) hp.weight_decay else 0;
        try dev.launch(k.adamw, grid1(n, 256), .{ 256, 1, 1 }, 0, .{
            params.slice(t.off, n).ptr, grads.slice(t.off, n).ptr, m.slice(t.off, n).ptr, v.slice(t.off, n).ptr,
            @as(i64, @intCast(n)),      hp.lr,                     hp.beta1,              hp.beta2,
            hp.eps,                     wd,                        bc1,                   bc2,
            gscale,
        });
    }
    return norm;
}
