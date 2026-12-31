//! Shared GPU building blocks for the byte models: the kernel table (kernels.cu) and a small
//! owner for device buffers.

const std = @import("std");
const gpu = @import("../gpu/device.zig");
const Device = gpu.Device;
const Kernel = gpu.Kernel;
pub const Buf = gpu.Buffer(f32);
pub const Buf16 = gpu.Buffer(u16);
pub const IBuf = gpu.Buffer(i32);

const kernels_src = @embedFile("kernels.cu");

pub const Kernels = struct {
    embed_fwd: Kernel,
    embed_bwd: Kernel,
    rmsnorm_fwd: Kernel,
    rmsnorm_fwd_f16: Kernel,
    rmsnorm_res_fwd: Kernel,
    rmsnorm_res_fwd_f16: Kernel,
    rmsnorm_res_fwd_dual: Kernel,
    rmsnorm_bwd: Kernel,
    rope: Kernel,
    rope_bwd_f16: Kernel,
    attn_fwd: Kernel,
    attn_bwd_pre: Kernel,
    attn_bwd_dq: Kernel,
    attn_bwd_dkv: Kernel,
    /// Tensor-core (TF32 mma) forward, used when dev.tf32 is set; block of 128 threads.
    attn_fwd_tc: Kernel,
    attn_bwd_dq_tc: Kernel,
    attn_bwd_dkv_tc: Kernel,
    /// FP16-input / FP32-accum tensor-core attention (sm_75+, T4 default); block of 128 threads.
    attn_fwd_f16: Kernel,
    attn_bwd_dq_f16: Kernel,
    attn_bwd_dkv_f16: Kernel,
    gelu_fwd: Kernel,
    gelu_fwd_f16: Kernel,
    gelu_bwd: Kernel,
    gelu_bwd_f16: Kernel,
    xent: Kernel,
    row_entropy: Kernel,
    sumsq: Kernel,
    sum_f32: Kernel,
    adamw: Kernel,
    adamw_fused: Kernel,
    f32_to_f16_buf: Kernel,
    axpy: Kernel,
    // B-det (hierarchy) kernels
    route_fwd: Kernel,
    route_utf8_fwd: Kernel,
    route_utf8_bwd: Kernel,
    route_bwd: Kernel,
    route_bwd_var: Kernel,
    segment_scan: Kernel,
    segment_scan_var: Kernel,
    gather_rows: Kernel,
    scatter_add_rows: Kernel,
    pool_rows_fwd: Kernel,
    pool_rows_bwd: Kernel,
    pool_gate_rows_fwd: Kernel,
    pool_gate_rows_bwd: Kernel,
    ema_fwd: Kernel,
    ema_bwd: Kernel,
    dechunk_fwd: Kernel,
    dechunk_fwd_var: Kernel,
    dechunk_bwd: Kernel,
    dechunk_bwd_var: Kernel,
    // HPGM (one latent level) kernels
    hpgm_noise: Kernel,
    hpgm_noise_cat: Kernel,
    hpgm_shift_rows: Kernel,
    hpgm_shift_rows_bwd: Kernel,
    hpgm_add_shift: Kernel,
    hpgm_add_inplace: Kernel,
    hpgm_scan: Kernel,
    hpgm_zhat_fwd: Kernel,
    hpgm_zhat_cat_fwd: Kernel,
    hpgm_zbar_fwd: Kernel,
    hpgm_zbar_bwd: Kernel,
    hpgm_kl_fwd: Kernel,
    hpgm_kl_cat_fwd: Kernel,
    hpgm_kl_bwd: Kernel,
    hpgm_kl_cat_bwd: Kernel,
    hpgm_zhat_bwd: Kernel,
    hpgm_zhat_cat_bwd: Kernel,
    hpgm_zcat_marg: Kernel,
    hpgm_zcat_bal_bwd: Kernel,
    hpgm_boundary: Kernel,
    hpgm_st_bwd: Kernel,
    hpgm_count_bias_grad: Kernel,
    hpgm_seg_bcast: Kernel,
    hpgm_seg_sum: Kernel,
    hpgm_pool_main_fwd: Kernel,
    hpgm_pool_main_bwd: Kernel,
    hpgm_pool_z_fwd: Kernel,
    hpgm_pool_z_bwd: Kernel,
    hpgm_code_len: Kernel,
    hpgm_train_cost: Kernel,
    hpgm_pos_add: Kernel,
    hpgm_pos_bwd: Kernel,
    hpgm_imitate: Kernel,
    hpgm_mix_grad: Kernel,
    hpgm_sf_reward: Kernel,
    hpgm_sf_baseline: Kernel,
    hpgm_sf_apply: Kernel,
    // N47 Fast parallel & segment-packed HPGM + KV-decode kernels
    hpgm_scan_blocks: Kernel,
    hpgm_scan_prefix: Kernel,
    hpgm_scan_emit: Kernel,
    hpgm_gather_shift_fwd: Kernel,
    hpgm_gather_shift_bwd: Kernel,
    hpgm_pool_z_seg_fwd: Kernel,
    hpgm_pool_z_seg_bwd: Kernel,
    hpgm_zhat_seg_fwd: Kernel,
    hpgm_zhat_seg_bwd: Kernel,
    hpgm_zhat_cat_seg_fwd: Kernel,
    hpgm_zhat_cat_seg_bwd: Kernel,
    hpgm_zprev_seg_fwd: Kernel,
    hpgm_zprev_seg_bwd: Kernel,
    hpgm_gather_add_rows: Kernel,
    hpgm_scatter_seg_rows: Kernel,
    hpgm_kl_seg_fwd: Kernel,
    hpgm_kl_seg_bwd: Kernel,
    hpgm_kl_cat_seg_fwd: Kernel,
    hpgm_kl_cat_seg_bwd: Kernel,
    hpgm_zcat_marg_seg: Kernel,
    hpgm_zcat_bal_seg_bwd: Kernel,
    hpgm_dec_in_fwd: Kernel,
    hpgm_haz_in_fwd: Kernel,
    hpgm_expected_rate: Kernel,
    hpgm_kv_dec_in: Kernel,
    hpgm_kv_haz_in: Kernel,
    hpgm_kv_gather_main_in: Kernel,
    hpgm_kv_scatter_rows: Kernel,
    // auxiliary latent prediction (auxpred.zig)
    aux_cos: Kernel,
    aux_nsum: Kernel,
    // FastMem (N4, fastmem.zig)
    fm_l2norm_fwd: Kernel,
    fm_l2norm_bwd: Kernel,
    fm_gate_fwd: Kernel,
    fm_gate_bwd: Kernel,
    fm_quant_f16: Kernel,
    fm_quant_i8: Kernel,
    fm_route_fwd: Kernel,
    fm_route_bwd: Kernel,
    fm_dense_fwd: Kernel,
    fm_dense_bwd: Kernel,
    fm_csr_count: Kernel,
    fm_csr_scan: Kernel,
    fm_csr_scatter: Kernel,
    fm_routed_fwd: Kernel,
    fm_routed_combine_fwd: Kernel,
    fm_routed_bwd: Kernel,
    fm_routed_reduce_bwd: Kernel,
    fm_ema_update: Kernel,
    // N5 Consolidation (online.zig, stack.zig)
    kl_distill: Kernel,
    attn_decode_step: Kernel,
    anchor_grad: Kernel,
    anchor_decay: Kernel,
    anchor_clip: Kernel,
    adamw_sparse_fused: Kernel,
    scale_buf: Kernel,
    fm_scale_banks: Kernel,
    // N7 SlowMoE (slowmoe.zig)
    moe_count: Kernel,
    moe_prefix_sum: Kernel,
    moe_assign_pos: Kernel,
    moe_gather_rows: Kernel,
    moe_combine_fwd: Kernel,
    moe_combine_bwd: Kernel,
    moe_scatter_bwd: Kernel,
    moe_topic_ema_fwd: Kernel,
    moe_topic_ema_bwd: Kernel,
    moe_schedule: Kernel,
    moe_gelu_fwd: Kernel,
    moe_gelu_bwd: Kernel,
    moe_grouped_nn_f32: Kernel,
    moe_grouped_nt_f32: Kernel,
    moe_grouped_tn_f32: Kernel,
    moe_grouped_nn_f16: Kernel,
    moe_grouped_nt_f16: Kernel,
    moe_grouped_tn_f16: Kernel,
    // N17 B-det O(L) KV-cached decode
    attn_decode_step_var: Kernel,
    bdet_route_step: Kernel,
    bdet_pack_active: Kernel,
    bdet_gather_act: Kernel,
    bdet_pool_gather_act: Kernel,
    bdet_pool_update_step: Kernel,
    bdet_ema_step: Kernel,
    bdet_dechunk_step: Kernel,
    bdet_route_step_var: Kernel,
    bdet_pack_active_var: Kernel,
    bdet_pool_gather_act_var: Kernel,
    bdet_pool_update_step_var: Kernel,
    bdet_dechunk_step_var: Kernel,
    addon_byte_sig_chunks_l2: Kernel,
    moe_topic_ema_step: Kernel,
    // N46c Parallel KV-cache prefill
    kv_prefill_copy: Kernel,
    bdet_prefill_kv_state: Kernel,
    moe_topic_ema_last: Kernel,
    // N19–N22 Per-expert stiffness, topic-router adaptation, delta-lerp & AddonMoE domain bank
    moe_expert_stiffness: Kernel,
    moe_adamw_stiff: Kernel,
    moe_sumsq_active: Kernel,
    moe_adamw_stiff_active: Kernel,
    moe_router_free_bwd: Kernel,
    moe_wrt_adamw: Kernel,
    lerp_params: Kernel,
    addon_byte_sig_chunks: Kernel,
    addon_route_fwd: Kernel,
    addon_ffn_fwd: Kernel,
    addon_ffn_bwd: Kernel,
    addon_adamw_sparse: Kernel,
    addon_slot_sq_accum: Kernel,
    addon_slot_scales_finalize: Kernel,
    moe_decode_w1_gelu_f16: Kernel,
    moe_decode_w2_combine_f16: Kernel,
    moe_decode_w1_gelu_f32: Kernel,
    moe_decode_w2_combine_f32: Kernel,
    // N48 L2-Routed L1 Sparse Global Attention
    l2_route_topk: Kernel,
    l2_span_step: Kernel,
    l2_route_topk_step: Kernel,
    sparse_attn_fwd: Kernel,
    sparse_attn_bwd_routed: Kernel,
    sparse_attn_decode_step_var: Kernel,
    // N48b Per-L1-Query Compressed-Key Routing (NSA-style)
    l1_kcmp_pool: Kernel,
    l1_route_topk: Kernel,
    l1_kcmp_update_step: Kernel,
    sparse_attn_decode_step_var_l1: Kernel,

    pub fn load(dev: *Device, head_dim: u32) !Kernels {
        const m = try dev.compile("models", kernels_src);
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| {
            if (comptime std.mem.startsWith(u8, name, "attn_") and !std.mem.eql(u8, name, "attn_bwd_pre") and !std.mem.eql(u8, name, "attn_decode_step") and !std.mem.eql(u8, name, "attn_decode_step_var")) continue;
            @field(k, name) = try m.get(dev, name);
        }
        if (head_dim == 32) {
            k.attn_fwd = try m.get(dev, "attn_fwd_32");
            k.attn_bwd_dq = try m.get(dev, "attn_bwd_dq_32");
            k.attn_bwd_dkv = try m.get(dev, "attn_bwd_dkv_32");
            k.attn_fwd_tc = try m.get(dev, "attn_fwd_tc_32");
            k.attn_bwd_dq_tc = try m.get(dev, "attn_bwd_dq_tc_32");
            k.attn_bwd_dkv_tc = try m.get(dev, "attn_bwd_dkv_tc_32");
            k.attn_fwd_f16 = try m.get(dev, "attn_fwd_f16_32");
            k.attn_bwd_dq_f16 = try m.get(dev, "attn_bwd_dq_f16_32");
            k.attn_bwd_dkv_f16 = try m.get(dev, "attn_bwd_dkv_f16_32");
        } else {
            k.attn_fwd = try m.get(dev, "attn_fwd_64");
            k.attn_bwd_dq = try m.get(dev, "attn_bwd_dq_64");
            k.attn_bwd_dkv = try m.get(dev, "attn_bwd_dkv_64");
            k.attn_fwd_tc = try m.get(dev, "attn_fwd_tc_64");
            k.attn_bwd_dq_tc = try m.get(dev, "attn_bwd_dq_tc_64");
            k.attn_bwd_dkv_tc = try m.get(dev, "attn_bwd_dkv_tc_64");
            k.attn_fwd_f16 = try m.get(dev, "attn_fwd_f16_64");
            k.attn_bwd_dq_f16 = try m.get(dev, "attn_bwd_dq_f16_64");
            k.attn_bwd_dkv_f16 = try m.get(dev, "attn_bwd_dkv_f16_64");
        }
        return k;
    }
};

/// Owns device buffers; everything is freed at once.
pub const DevArena = struct {
    gpa: std.mem.Allocator,
    dev: *Device,
    bufs: std.ArrayList(Buf) = .empty,
    buf16s: std.ArrayList(Buf16) = .empty,
    ibufs: std.ArrayList(IBuf) = .empty,

    pub fn f32s(self: *DevArena, n: usize) !Buf {
        const b = try self.dev.alloc(f32, n);
        errdefer self.dev.free(b);
        try self.bufs.append(self.gpa, b);
        return b;
    }

    pub fn u16s(self: *DevArena, n: usize) !Buf16 {
        const b = try self.dev.alloc(u16, n);
        errdefer self.dev.free(b);
        try self.buf16s.append(self.gpa, b);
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
        for (self.buf16s.items) |b| self.dev.free(b);
        for (self.ibufs.items) |b| self.dev.free(b);
        self.bufs.deinit(self.gpa);
        self.buf16s.deinit(self.gpa);
        self.ibufs.deinit(self.gpa);
    }

    pub fn bytes(self: *const DevArena) usize {
        var n: usize = 0;
        for (self.bufs.items) |b| n += b.bytes();
        for (self.buf16s.items) |b| n += b.bytes();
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
    /// The clipping norm covers the first `norm_len` gradient entries (0 = all). Models set it to
    /// leave out auxiliary probe heads, so that they do not change the model's own updates.
    norm_len: usize = 0,
    /// When true, `OptimState.step` skips the synchronous grad-norm download (norm is accumulated
    /// on GPU into `gn_acc` and retrieved once per log interval via `takeGradNormSum`).
    async_norm: bool = false,
    /// Active-only sparse AdamW (N14): skip parameters whose gradient is identically 0.
    sparse: bool = false,
};

const Tensor = @import("config.zig").Tensor;

/// Single-kernel device-side AdamW state: per-float4 weight-decay bitmask, optional persistent
/// FP16 shadow weights (eliminates weight casts in fp16_tc GEMMs), and device grad-norm accumulator.
pub const OptimState = struct {
    dev: *Device,
    total: usize,
    decay_mask: gpu.Buffer(u32) = .{},
    params_f16: gpu.Buffer(u16) = .{},
    gn_acc: Buf = .{},

    pub fn init(gpa: std.mem.Allocator, dev: *Device, tensors: []const Tensor, total: usize) !OptimState {
        std.debug.assert(total % 4 == 0);
        const n4 = total >> 2;
        const words = @max(@as(usize, 1), (n4 + 31) >> 5);
        const host = try gpa.alloc(u32, words);
        defer gpa.free(host);
        @memset(host, 0);
        for (tensors) |t| {
            if (!t.decay) continue;
            const q0 = t.off >> 2;
            const q1 = (t.off + std.mem.alignForward(usize, t.len(), 4)) >> 2;
            for (q0..q1) |idx| host[idx >> 5] |= @as(u32, 1) << @intCast(idx & 31);
        }
        const mask = try dev.alloc(u32, words);
        errdefer dev.free(mask);
        try dev.upload(u32, mask, host);
        const gn_acc = try dev.allocZero(f32, 1);
        errdefer dev.free(gn_acc);
        const p16: gpu.Buffer(u16) = if (dev.fp16_tc) try dev.alloc(u16, total) else .{};
        return .{ .dev = dev, .total = total, .decay_mask = mask, .params_f16 = p16, .gn_acc = gn_acc };
    }

    pub fn deinit(self: *OptimState) void {
        if (self.dev.shadow_f16_base == self.params_f16.ptr and self.params_f16.ptr != 0) {
            self.dev.bindParamsShadow(.{}, .{});
        }
        self.dev.free(self.decay_mask);
        self.dev.free(self.params_f16);
        self.dev.free(self.gn_acc);
    }

    pub fn bytes(self: *const OptimState) usize {
        return self.decay_mask.bytes() + self.params_f16.bytes() + self.gn_acc.bytes();
    }

    /// Refresh FP16 shadow weights after `setParams` (no-op when `fp16_tc` is off).
    pub fn syncParamsF16(self: *OptimState, k: *const Kernels, params: Buf) !void {
        if (self.params_f16.ptr == 0) return;
        const n4 = self.total >> 2;
        try self.dev.launch(k.f32_to_f16_buf, grid1(n4, 256), .{ 256, 1, 1 }, 0, .{ params.ptr, self.params_f16.ptr, @as(i64, @intCast(self.total)) });
        self.dev.bindParamsShadow(params, self.params_f16);
    }

    /// Download and reset the GPU-accumulated gradient norm sum (called once per log interval).
    pub fn takeGradNormSum(self: *OptimState) !f64 {
        var v: [1]f32 = undefined;
        try self.dev.download(f32, &v, self.gn_acc);
        try self.dev.zero(f32, self.gn_acc);
        return v[0];
    }

    /// Single-kernel AdamW update with device-side clipping and in-place FP16 shadow weight update.
    /// Returns the pre-clip gradient norm when `!hp.async_norm`, or `0` (accumulated in `gn_acc`) when `hp.async_norm`.
    pub fn step(self: *OptimState, k: *const Kernels, params: Buf, grads: Buf, m: Buf, v: Buf, scalar: Buf, step_n: u64, hp: AdamW) !f32 {
        const dev = self.dev;
        if (self.params_f16.ptr != 0) dev.bindParamsShadow(params, self.params_f16);
        try dev.zero(f32, scalar);
        const nl = if (hp.norm_len > 0) @min(hp.norm_len, grads.len) else grads.len;
        try dev.launch(k.sumsq, .{ dev.sm_count * 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ grads.ptr, @as(i64, @intCast(nl)), scalar.ptr });
        const s: f32 = @floatFromInt(step_n);
        const bc1 = 1 - std.math.pow(f32, hp.beta1, s);
        const bc2 = 1 - std.math.pow(f32, hp.beta2, s);
        const gn_ptr: u64 = if (hp.async_norm) self.gn_acc.ptr else 0;
        const n4 = self.total >> 2;
        const kern = if (hp.sparse) k.adamw_sparse_fused else k.adamw_fused;
        try dev.launch(kern, grid1(n4, 256), .{ 256, 1, 1 }, 0, .{
            params.ptr,          self.params_f16.ptr, grads.ptr, m.ptr,
            v.ptr,               self.decay_mask.ptr, scalar.ptr, gn_ptr,
            @as(i64, @intCast(self.total)), hp.lr,    hp.beta1,  hp.beta2,
            hp.eps,              hp.weight_decay,     bc1,       bc2,
            hp.clip,
        });
        if (hp.async_norm) return 0;
        var sq: [1]f32 = undefined;
        try dev.download(f32, &sq, scalar);
        return @sqrt(sq[0]);
    }
};

/// One AdamW update over all `tensors` (weight decay where `tensor.decay`), with global-norm
/// clipping over the gradient buffer (or its first `hp.norm_len` entries). `step` is the 1-based step count after this update.
/// Returns the gradient norm before clipping.
pub fn adamwStep(dev: *Device, k: *const Kernels, tensors: []const Tensor, params: Buf, grads: Buf, m: Buf, v: Buf, scalar: Buf, step: u64, hp: AdamW) !f32 {
    try dev.zero(f32, scalar);
    const nl = if (hp.norm_len > 0) @min(hp.norm_len, grads.len) else grads.len;
    try dev.launch(k.sumsq, .{ dev.sm_count * 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ grads.ptr, @as(i64, @intCast(nl)), scalar.ptr });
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
        try dev.launch(k.adamw, grid1((n >> 2) + (n & 3), 256), .{ 256, 1, 1 }, 0, .{
            params.slice(t.off, n).ptr, grads.slice(t.off, n).ptr, m.slice(t.off, n).ptr, v.slice(t.off, n).ptr,
            @as(i64, @intCast(n)),      hp.lr,                     hp.beta1,              hp.beta2,
            hp.eps,                     wd,                        bc1,                   bc2,
            gscale,
        });
    }
    return norm;
}

const testing = std.testing;

/// Runs the f32 and the tensor-core attention kernels (forward and backward) on the same random
/// qkv and dO. Returns the largest absolute differences of o and lse, and of dq and dk/dv
/// relative to the largest f32 gradient entry (at least 1: with window 0 the true dq is 0).
fn attnDiff(dev: *Device, k: *const Kernels, B: usize, T: usize, H: usize, D: usize, window: usize, with_lo: bool, use_f16: bool, do_scale: f32, seed: u64) ![4]f32 {
    const gpa = testing.allocator;
    const d = H * D;
    const N = B * T;
    var rng = std.Random.DefaultPrng.init(seed);
    const h_qkv = try gpa.alloc(f32, N * 3 * d);
    defer gpa.free(h_qkv);
    for (h_qkv) |*x| x.* = rng.random().floatNorm(f32);
    const h_do = try gpa.alloc(f32, N * d);
    defer gpa.free(h_do);
    for (h_do) |*x| x.* = rng.random().floatNorm(f32) * do_scale;

    var a = DevArena{ .gpa = gpa, .dev = dev };
    defer a.deinit();
    const qkv = try a.f32s(N * 3 * d);
    try dev.upload(f32, qkv, h_qkv);
    const dO = try a.f32s(N * d);
    try dev.upload(f32, dO, h_do);
    const grid = [3]u32{ @intCast((T + 63) / 64), @intCast(H), @intCast(B) };
    const w = ci(@min(window, T));
    // optional per-query lower bound: random segment starts (runs of 1..12 positions)
    var lo_ptr: u64 = 0;
    if (with_lo) {
        const h_lo = try gpa.alloc(i32, N);
        defer gpa.free(h_lo);
        for (0..B) |b| {
            var s: usize = 0;
            var left: usize = 0;
            for (0..T) |t| {
                if (left == 0) {
                    s = t;
                    left = 1 + rng.random().uintLessThan(usize, 12);
                }
                left -= 1;
                h_lo[b * T + t] = @intCast(s -| 3);
            }
        }
        const lo_b = try a.i32s(N);
        try dev.upload(i32, lo_b, h_lo);
        lo_ptr = lo_b.ptr;
    }

    var o: [2][]f32 = undefined;
    var lse: [2][]f32 = undefined;
    var dqkv: [2][]f32 = undefined;
    for (0..2) |v| {
        o[v] = try gpa.alloc(f32, N * d);
        lse[v] = try gpa.alloc(f32, B * H * T);
        dqkv[v] = try gpa.alloc(f32, N * 3 * d);
    }
    defer for (0..2) |v| {
        gpa.free(o[v]);
        gpa.free(lse[v]);
        gpa.free(dqkv[v]);
    };
    for (0..2) |v| {
        const ob = try a.f32s(N * d);
        const lb = try a.f32s(B * H * T);
        const dv = try a.f32s(B * H * T);
        const gb = try a.f32s(N * 3 * d);
        try dev.zero(f32, gb);
        const tc = v == 1;
        const k_fwd = if (!tc) k.attn_fwd else if (use_f16) k.attn_fwd_f16 else k.attn_fwd_tc;
        const k_dq = if (!tc) k.attn_bwd_dq else if (use_f16) k.attn_bwd_dq_f16 else k.attn_bwd_dq_tc;
        const k_dkv = if (!tc) k.attn_bwd_dkv else if (use_f16) k.attn_bwd_dkv_f16 else k.attn_bwd_dkv_tc;
        try dev.launch(k_fwd, grid, .{ if (tc) 128 else 64, 1, 1 }, 0, .{ qkv.ptr, ob.ptr, lb.ptr, ci(T), ci(H), w, lo_ptr });
        try dev.launch(k.attn_bwd_pre, grid1(N * H * 32, 256), .{ 256, 1, 1 }, 0, .{ ob.ptr, dO.ptr, dv.ptr, ci(N), ci(T), ci(H), ci(D) });
        const args = .{ qkv.ptr, dO.ptr, lb.ptr, dv.ptr, gb.ptr, ci(T), ci(H), w, lo_ptr };
        try dev.launch(k_dq, grid, .{ if (tc) 128 else 64, 1, 1 }, 0, args);
        try dev.launch(k_dkv, grid, .{ if (tc) 128 else 64, 1, 1 }, 0, args);
        try dev.download(f32, o[v], ob);
        try dev.download(f32, lse[v], lb);
        try dev.download(f32, dqkv[v], gb);
    }
    var res: [4]f32 = @splat(0);
    for (o[0], o[1]) |x, y| res[0] = @max(res[0], @abs(x - y));
    for (lse[0], lse[1]) |x, y| res[1] = @max(res[1], @abs(x - y));
    var max_ref: [2]f32 = @splat(0);
    for (0..N) |n| for (0..3 * d) |c| {
        const part: usize = if (c < d) 0 else 1;
        const i = n * 3 * d + c;
        max_ref[part] = @max(max_ref[part], @abs(dqkv[0][i]));
        res[2 + part] = @max(res[2 + part], @abs(dqkv[0][i] - dqkv[1][i]));
    };
    res[2] /= @max(max_ref[0], do_scale);
    res[3] /= @max(max_ref[1], do_scale);
    return res;
}

test "tensor-core attention matches the f32 kernels (forward and backward)" {
    var dev = try gpu.testDevice();
    defer dev.deinit();
    if (!dev.hasTf32()) return error.SkipZigTest; // mma.sync TF32 needs sm_80+
    const cases = [_]struct { D: usize, T: usize, window: usize, lo: bool = false, do_scale: f32 = 1.0 }{
        .{ .D = 32, .T = 200, .window = 1 << 30, .lo = true },
        .{ .D = 64, .T = 333, .window = 31, .lo = true },
        .{ .D = 32, .T = 200, .window = 1 << 30 },
        .{ .D = 64, .T = 200, .window = 1 << 30 },
        .{ .D = 32, .T = 333, .window = 31 },
        .{ .D = 64, .T = 256, .window = 70 },
        .{ .D = 64, .T = 37, .window = 1 << 30 },
        .{ .D = 32, .T = 130, .window = 0 },
        .{ .D = 32, .T = 1024, .window = 1 << 30 },
        .{ .D = 32, .T = 4096, .window = 1 << 30, .do_scale = 3e-5 },
    };
    var ks: [2]Kernels = .{ try Kernels.load(&dev, 32), try Kernels.load(&dev, 64) };
    for (cases, 0..) |c, i| {
        const k = &ks[if (c.D == 32) 0 else 1];
        const diff = try attnDiff(&dev, k, 2, c.T, 3, c.D, c.window, c.lo, false, c.do_scale, 100 + i);
        // TF32 rounding of the mma inputs: errors of order 1e-3 on unit-scale data.
        if (diff[0] > 5e-3 or diff[1] > 5e-3 or diff[2] > 5e-3 or diff[3] > 5e-3) {
            std.debug.print("case {d} (D={d} T={d} window={d}): |do| {e}, |dlse| {e}, rel |ddq| {e}, rel |ddkv| {e}\n", .{ i, c.D, c.T, c.window, diff[0], diff[1], diff[2], diff[3] });
            return error.TestUnexpectedResult;
        }
    }
}

test "FP16 tensor-core attention matches the f32 kernels (forward and backward)" {
    var dev = try gpu.testDevice();
    defer dev.deinit();
    if (!dev.hasFp16Tc()) return error.SkipZigTest; // mma.sync f16 needs sm_75+
    const cases = [_]struct { D: usize, T: usize, window: usize, lo: bool = false, do_scale: f32 = 1e-4 }{
        .{ .D = 32, .T = 200, .window = 1 << 30, .lo = true },
        .{ .D = 64, .T = 333, .window = 31, .lo = true },
        .{ .D = 32, .T = 200, .window = 1 << 30, .do_scale = 1.0 },
        .{ .D = 64, .T = 200, .window = 1 << 30 },
        .{ .D = 32, .T = 333, .window = 31 },
        .{ .D = 64, .T = 256, .window = 70 },
        .{ .D = 64, .T = 37, .window = 1 << 30 },
        .{ .D = 32, .T = 130, .window = 0 },
        .{ .D = 32, .T = 1024, .window = 1 << 30 },
        .{ .D = 32, .T = 4096, .window = 1 << 30, .do_scale = 3e-5 },
    };
    var ks: [2]Kernels = .{ try Kernels.load(&dev, 32), try Kernels.load(&dev, 64) };
    for (cases, 0..) |c, i| {
        const k = &ks[if (c.D == 32) 0 else 1];
        const diff = try attnDiff(&dev, k, 2, c.T, 3, c.D, c.window, c.lo, true, c.do_scale, 200 + i);
        // FP16 rounding of inputs (10-bit mantissa): errors of order 1e-3, even at do_scale=1e-4.
        if (diff[0] > 5e-3 or diff[1] > 5e-3 or diff[2] > 5e-3 or diff[3] > 5e-3) {
            std.debug.print("f16 case {d} (D={d} T={d} window={d}): |do| {e}, |dlse| {e}, rel |ddq| {e}, rel |ddkv| {e}\n", .{ i, c.D, c.T, c.window, diff[0], diff[1], diff[2], diff[3] });
            return error.TestUnexpectedResult;
        }
    }
}

test "FP16 tensor-core GEMM matches f32 GEMM (forward and backward)" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    if (!dev.hasFp16Tc()) return error.SkipZigTest;
    var a = DevArena{ .gpa = gpa, .dev = &dev };
    defer a.deinit();
    const M: usize = 128;
    const N: usize = 96;
    const K: usize = 64;
    var rng = std.Random.DefaultPrng.init(55);
    const ha = try gpa.alloc(f32, M * K);
    defer gpa.free(ha);
    const hb = try gpa.alloc(f32, K * N);
    defer gpa.free(hb);
    const hc0 = try gpa.alloc(f32, M * N);
    defer gpa.free(hc0);
    const hc1 = try gpa.alloc(f32, M * N);
    defer gpa.free(hc1);
    // Test backward-style 1e-4 gradient scaling (tb = true and ta = true) as well as forward.
    const modes = [_]struct { ta: bool, tb: bool, sa: f32, sb: f32 }{
        .{ .ta = false, .tb = false, .sa = 1.0, .sb = 1.0 },
        .{ .ta = false, .tb = true, .sa = 1e-4, .sb = 1.0 },
        .{ .ta = true, .tb = false, .sa = 1.0, .sb = 1e-4 },
    };
    const da = try a.f32s(M * K);
    const db = try a.f32s(K * N);
    const dc = try a.f32s(M * N);
    for (modes) |m| {
        for (ha) |*x| x.* = rng.random().floatNorm(f32) * m.sa;
        for (hb) |*x| x.* = rng.random().floatNorm(f32) * m.sb;
        try dev.upload(f32, da, ha);
        try dev.upload(f32, db, hb);
        try dev.setTf32(false);
        try dev.gemm(m.ta, m.tb, M, N, K, 1, da, db, 0, dc);
        try dev.download(f32, hc0, dc);
        try dev.setFp16Tc(true);
        try dev.gemm(m.ta, m.tb, M, N, K, 1, da, db, 0, dc);
        try dev.download(f32, hc1, dc);
        var mx: f32 = 0;
        var diff: f32 = 0;
        for (hc0, hc1) |x, y| {
            mx = @max(mx, @abs(x));
            diff = @max(diff, @abs(x - y));
        }
        try testing.expect(diff <= 3e-3 * @max(mx, 1e-6));
    }
}

test "FP16 kernels compile cleanly for sm_75 (Tesla T4)" {
    var dev = try gpu.testDevice();
    defer dev.deinit();
    try dev.compileCheckArch("models_sm75", kernels_src, 7, 5);
    try dev.compileCheckArch("f32_to_f16_sm75", gpu.Device.f32_to_f16_src, 7, 5);
}

test "row_entropy matches a CPU computation" {
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const k = try Kernels.load(&dev, 32);
    const N = 7;
    const V = 256;
    var logits: [N * V]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    const r = prng.random();
    for (&logits, 0..) |*x, i| x.* = (r.float(f32) - 0.5) * @as(f32, @floatFromInt(1 + 2 * (i / V))); // sharper rows later
    logits[3 * V + 17] = 30; // a nearly deterministic row
    const dl = try dev.alloc(f32, N * V);
    defer dev.free(dl);
    const dh = try dev.alloc(f32, N);
    defer dev.free(dh);
    try dev.upload(f32, dl, &logits);
    try dev.launch(k.row_entropy, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dl.ptr, dh.ptr, @as(c_int, N), @as(c_int, V) });
    var h: [N]f32 = undefined;
    try dev.download(f32, &h, dh);
    for (0..N) |n| {
        const row = logits[n * V ..][0..V];
        var m: f64 = -std.math.inf(f64);
        for (row) |x| m = @max(m, x);
        var s: f64 = 0;
        for (row) |x| s += @exp(x - m);
        var want: f64 = 0;
        for (row) |x| {
            const p = @exp(x - m) / s;
            if (p > 0) want -= p * @log(p);
        }
        try std.testing.expectApproxEqAbs(want, h[n], 1e-4);
    }
}

test "OptimState fused AdamW matches adamwStep and updates shadow FP16 weights" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    if (dev.hasFp16Tc()) try dev.setFp16Tc(true);
    const k = try Kernels.load(&dev, 32);

    const tensors = [_]Tensor{
        .{ .off = 0, .rows = 1, .cols = 64, .decay = false },
        .{ .off = 64, .rows = 16, .cols = 16, .decay = true },
        .{ .off = 320, .rows = 1, .cols = 12, .decay = false },
        .{ .off = 332, .rows = 8, .cols = 16, .decay = true },
    };
    const total: usize = 332 + 128;

    var prng = std.Random.DefaultPrng.init(99);
    const r = prng.random();
    const p0 = try gpa.alloc(f32, total);
    defer gpa.free(p0);
    const g0 = try gpa.alloc(f32, total);
    defer gpa.free(g0);
    for (p0, g0) |*p, *g| {
        p.* = (r.float(f32) - 0.5) * 2.0;
        g.* = (r.float(f32) - 0.5) * 3.0;
    }

    var a = DevArena{ .gpa = gpa, .dev = &dev };
    defer a.deinit();
    const dp_ref = try a.f32s(total);
    const dm_ref = try a.f32s(total);
    const dv_ref = try a.f32s(total);
    const dp_fus = try a.f32s(total);
    const dm_fus = try a.f32s(total);
    const dv_fus = try a.f32s(total);
    const dg = try a.f32s(total);
    const sc = try a.f32s(1);

    try dev.upload(f32, dp_ref, p0);
    try dev.upload(f32, dp_fus, p0);
    try dev.upload(f32, dg, g0);
    try dev.zero(f32, dm_ref);
    try dev.zero(f32, dv_ref);
    try dev.zero(f32, dm_fus);
    try dev.zero(f32, dv_fus);

    var opt = try OptimState.init(gpa, &dev, &tensors, total);
    defer opt.deinit();
    try opt.syncParamsF16(&k, dp_fus);

    var sum_ref: f64 = 0;
    for (1..5) |s| {
        const hp_ref: AdamW = .{ .lr = 2e-3, .weight_decay = 0.1, .clip = if (s % 2 == 1) 1.0 else 0.0 };
        var hp_fus = hp_ref;
        hp_fus.async_norm = true;
        sum_ref += try adamwStep(&dev, &k, &tensors, dp_ref, dg, dm_ref, dv_ref, sc, s, hp_ref);
        _ = try opt.step(&k, dp_fus, dg, dm_fus, dv_fus, sc, s, hp_fus);
    }
    const sum_fus = try opt.takeGradNormSum();
    try testing.expectApproxEqRel(sum_ref, sum_fus, 1e-6);

    const hp1 = try gpa.alloc(f32, total);
    defer gpa.free(hp1);
    const hp2 = try gpa.alloc(f32, total);
    defer gpa.free(hp2);
    try dev.download(f32, hp1, dp_ref);
    try dev.download(f32, hp2, dp_fus);
    for (hp1, hp2) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6);

    if (opt.params_f16.ptr != 0) {
        const h16 = try gpa.alloc(u16, total);
        defer gpa.free(h16);
        try dev.download(u16, h16, opt.params_f16);
        for (hp2, h16) |x, b| {
            const f: f32 = @floatCast(@as(f16, @bitCast(b)));
            try testing.expectApproxEqAbs(x, f, 2e-3);
        }
    }
}

test "anchor_decay applies decoupled decay toward p0 and syncs fp16 shadow" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const k = try Kernels.load(&dev, 64);

    const n: usize = 8;
    var a: DevArena = .{ .gpa = gpa, .dev = &dev };
    defer a.deinit();
    const dp = try a.f32s(n);
    const dp0 = try a.f32s(n);
    const dp16 = try a.u16s(n);

    const h_p0 = [_]f32{ 1.0, -2.0, 0.5, 0.0, 3.0, -0.25, 0.125, -4.0 };
    const h_p = [_]f32{ 1.0, -1.0, 1.5, 0.0, 3.0, 0.75, 0.125, -3.5 };
    try dev.upload(f32, dp0, &h_p0);
    try dev.upload(f32, dp, &h_p);
    try dev.launch(k.f32_to_f16_buf, grid1(n, 256), .{ 256, 1, 1 }, 0, .{ dp.ptr, dp16.ptr, @as(i64, @intCast(n)) });

    const scale: f32 = 0.1;
    try dev.launch(k.anchor_decay, grid1(n, 256), .{ 256, 1, 1 }, 0, .{ dp.ptr, dp16.ptr, dp0.ptr, @as(i64, @intCast(n)), scale });

    var out: [n]f32 = undefined;
    var out16: [n]u16 = undefined;
    try dev.download(f32, &out, dp);
    try dev.download(u16, &out16, dp16);
    for (0..n) |i| {
        const expected = h_p[i] - scale * (h_p[i] - h_p0[i]);
        try testing.expectApproxEqAbs(expected, out[i], 1e-6);
        if (h_p[i] == h_p0[i]) try testing.expectEqual(h_p0[i], out[i]);
        const f: f32 = @floatCast(@as(f16, @bitCast(out16[i])));
        try testing.expectApproxEqAbs(expected, f, 2e-3);
    }
}

test "anchor_clip clamps parameters to [p0 - delta, p0 + delta] without touching interior weights" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const k = try Kernels.load(&dev, 64);

    const n: usize = 8;
    var a: DevArena = .{ .gpa = gpa, .dev = &dev };
    defer a.deinit();
    const dp = try a.f32s(n);
    const dp0 = try a.f32s(n);
    const dp16 = try a.u16s(n);

    const h_p0 = [_]f32{ 1.0, -2.0, 0.5, 0.0, 3.0, -0.25, 0.125, -4.0 };
    const h_p = [_]f32{ 1.003, -2.02, 0.52, -0.004, 3.0, -0.249, 0.10, -3.995 };
    try dev.upload(f32, dp0, &h_p0);
    try dev.upload(f32, dp, &h_p);
    try dev.launch(k.f32_to_f16_buf, grid1(n, 256), .{ 256, 1, 1 }, 0, .{ dp.ptr, dp16.ptr, @as(i64, @intCast(n)) });

    const delta: f32 = 0.005;
    try dev.launch(k.anchor_clip, grid1(n, 256), .{ 256, 1, 1 }, 0, .{ dp.ptr, dp16.ptr, dp0.ptr, @as(i64, @intCast(n)), delta });

    var out: [n]f32 = undefined;
    var out16: [n]u16 = undefined;
    try dev.download(f32, &out, dp);
    try dev.download(u16, &out16, dp16);
    for (0..n) |i| {
        const expected = @min(h_p0[i] + delta, @max(h_p0[i] - delta, h_p[i]));
        try testing.expectApproxEqAbs(expected, out[i], 1e-6);
        // Interior weights must be bit-for-bit untouched
        if (@abs(h_p[i] - h_p0[i]) <= delta) try testing.expectEqual(h_p[i], out[i]);
        const f: f32 = @floatCast(@as(f16, @bitCast(out16[i])));
        try testing.expectApproxEqAbs(expected, f, 3e-3);
    }
}

test "adamw_sparse_fused freezes zero-gradient parameters even with non-zero momentum" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const k = try Kernels.load(&dev, 64);

    const total: usize = 8;
    const tensors = [_]Tensor{.{ .off = 0, .rows = 2, .cols = 4, .decay = true }};
    var opt = try OptimState.init(gpa, &dev, &tensors, total);
    defer opt.deinit();

    var a: DevArena = .{ .gpa = gpa, .dev = &dev };
    defer a.deinit();
    const dp = try a.f32s(total);
    const dg = try a.f32s(total);
    const dm = try a.f32s(total);
    const dv = try a.f32s(total);
    const sc = try a.f32s(1);

    const p_init = [_]f32{ 0.5, -0.5, 0.25, -0.25, 1.0, -1.0, 0.1, -0.1 };
    const m_init = [_]f32{ 0.2, -0.3, 0.4, -0.1, 0.5, -0.5, 0.2, -0.2 };
    const v_init = [_]f32{ 0.04, 0.09, 0.16, 0.01, 0.25, 0.25, 0.04, 0.04 };
    // First 4 elements have zero grad (whole float4 idle); lane 4 & 6 active, lane 5 & 7 zero grad.
    const g_vals = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, -0.2, 0.0 };
    try dev.upload(f32, dp, &p_init);
    try dev.upload(f32, dm, &m_init);
    try dev.upload(f32, dv, &v_init);
    try dev.upload(f32, dg, &g_vals);
    try opt.syncParamsF16(&k, dp);

    const hp: AdamW = .{ .lr = 1e-2, .weight_decay = 0.0, .clip = 0.0, .sparse = true };
    _ = try opt.step(&k, dp, dg, dm, dv, sc, 10, hp);

    var p_out: [total]f32 = undefined;
    var m_out: [total]f32 = undefined;
    var v_out: [total]f32 = undefined;
    try dev.download(f32, &p_out, dp);
    try dev.download(f32, &m_out, dm);
    try dev.download(f32, &v_out, dv);
    for (0..total) |i| {
        if (g_vals[i] == 0.0) {
            try testing.expectEqual(p_init[i], p_out[i]);
            try testing.expectEqual(m_init[i], m_out[i]);
            try testing.expectEqual(v_init[i], v_out[i]);
        } else {
            try testing.expect(p_out[i] != p_init[i]);
        }
    }
}

test "moe_grouped_{nn,nt,tn}_{f32,f16} match exact reference with zero DtoH sync" {
    const gpa = testing.allocator;
    var dev = try gpu.testDevice();
    defer dev.deinit();
    const k = try Kernels.load(&dev, 64);

    const E: usize = 6;
    const K_in: usize = 48; // intentionally not a multiple of 32/64 to exercise edge guards
    const N_out: usize = 36;
    const counts_h = [_]i32{ 0, 3, 19, 0, 16, 1 }; // mix of empty, <16, ==16, >16 buckets
    var tot: usize = 0;
    for (counts_h) |c| tot += @intCast(c);
    const max_tiles = E + (tot + 15) / 16;

    var a: DevArena = .{ .gpa = gpa, .dev = &dev };
    defer a.deinit();
    const d_counts = try a.i32s(E);
    const d_offsets = try a.i32s(E + 1);
    const d_cursor = try a.i32s(E);
    const d_texp = try a.i32s(max_tiles);
    const d_trow0 = try a.i32s(max_tiles);
    const d_trows = try a.i32s(max_tiles);
    const d_ntiles = try a.i32s(1);
    try dev.upload(i32, d_counts, &counts_h);
    try dev.launch(k.moe_schedule, .{ 1, 1, 1 }, .{ 1, 1, 1 }, 0, .{
        d_counts.ptr, d_offsets.ptr, d_cursor.ptr, d_texp.ptr, d_trow0.ptr, d_trows.ptr, d_ntiles.ptr, ci(E),
    });

    const h_A = try gpa.alloc(f32, tot * K_in);
    defer gpa.free(h_A);
    const h_W = try gpa.alloc(f32, E * K_in * N_out);
    defer gpa.free(h_W);
    const h_dC = try gpa.alloc(f32, tot * N_out);
    defer gpa.free(h_dC);
    const Rng = @import("../core/rng.zig").Rng;
    var rng = Rng.init(42);
    for (h_A) |*x| x.* = @floatCast((rng.uniform() - 0.5) * 1.2);
    for (h_W) |*x| x.* = @floatCast((rng.uniform() - 0.5) * 0.5);
    for (h_dC) |*x| x.* = @floatCast((rng.uniform() - 0.5) * 2e-3); // small gradient scale to test 512x FP16 scaling

    const d_A = try a.f32s(h_A.len);
    const d_W = try a.f32s(h_W.len);
    const d_W16 = try a.u16s(h_W.len);
    const d_dC = try a.f32s(h_dC.len);
    const d_C32 = try a.f32s(tot * N_out);
    const d_C16 = try a.f32s(tot * N_out);
    const d_dA32 = try a.f32s(tot * K_in);
    const d_dA16 = try a.f32s(tot * K_in);
    const d_dW32 = try a.f32s(h_W.len);
    const d_dW16 = try a.f32s(h_W.len);
    try dev.upload(f32, d_A, h_A);
    try dev.upload(f32, d_W, h_W);
    try dev.upload(f32, d_dC, h_dC);
    try dev.launch(k.f32_to_f16_buf, grid1((h_W.len >> 2) + (h_W.len & 3), 256), .{ 256, 1, 1 }, 0, .{ d_W.ptr, d_W16.ptr, @as(i64, @intCast(h_W.len)) });
    try dev.zero(f32, d_dW32);
    try dev.zero(f32, d_dW16);

    // NN: C = A @ W
    try dev.launch(k.moe_grouped_nn_f32, .{ @intCast((N_out + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
        d_A.ptr, d_W.ptr, d_C32.ptr, d_texp.ptr, d_trow0.ptr, d_trows.ptr, d_ntiles.ptr, ci(K_in), ci(N_out),
    });
    try dev.launch(k.moe_grouped_nn_f16, .{ @intCast((N_out + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
        d_A.ptr, d_W16.ptr, d_C16.ptr, d_texp.ptr, d_trow0.ptr, d_trows.ptr, d_ntiles.ptr, ci(K_in), ci(N_out),
    });
    // NT: dA = dC @ W^T (W has shape [E, K_in, N_out], so W^T maps N_out -> K_in)
    try dev.launch(k.moe_grouped_nt_f32, .{ @intCast((K_in + 31) / 32), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
        d_dC.ptr, d_W.ptr, d_dA32.ptr, d_texp.ptr, d_trow0.ptr, d_trows.ptr, d_ntiles.ptr, ci(N_out), ci(K_in),
    });
    try dev.launch(k.moe_grouped_nt_f16, .{ @intCast((K_in + 63) / 64), @intCast(max_tiles), 1 }, .{ 128, 1, 1 }, 0, .{
        d_dC.ptr, d_W16.ptr, d_dA16.ptr, d_texp.ptr, d_trow0.ptr, d_trows.ptr, d_ntiles.ptr, ci(N_out), ci(K_in),
    });
    // TN: dW = A^T @ dC
    try dev.launch(k.moe_grouped_tn_f32, .{ @intCast((N_out + 31) / 32), @intCast((K_in + 15) / 16), @intCast(E) }, .{ 128, 1, 1 }, 0, .{
        d_A.ptr, d_dC.ptr, d_dW32.ptr, d_offsets.ptr, ci(K_in), ci(N_out),
    });
    try dev.launch(k.moe_grouped_tn_f16, .{ @intCast((N_out + 63) / 64), @intCast((K_in + 15) / 16), @intCast(E) }, .{ 128, 1, 1 }, 0, .{
        d_A.ptr, d_dC.ptr, d_dW16.ptr, d_offsets.ptr, ci(K_in), ci(N_out),
    });

    const out_C32 = try gpa.alloc(f32, tot * N_out);
    defer gpa.free(out_C32);
    const out_C16 = try gpa.alloc(f32, tot * N_out);
    defer gpa.free(out_C16);
    const out_dA32 = try gpa.alloc(f32, tot * K_in);
    defer gpa.free(out_dA32);
    const out_dA16 = try gpa.alloc(f32, tot * K_in);
    defer gpa.free(out_dA16);
    const out_dW32 = try gpa.alloc(f32, h_W.len);
    defer gpa.free(out_dW32);
    const out_dW16 = try gpa.alloc(f32, h_W.len);
    defer gpa.free(out_dW16);
    try dev.download(f32, out_C32, d_C32);
    try dev.download(f32, out_C16, d_C16);
    try dev.download(f32, out_dA32, d_dA32);
    try dev.download(f32, out_dA16, d_dA16);
    try dev.download(f32, out_dW32, d_dW32);
    try dev.download(f32, out_dW16, d_dW16);

    var off: usize = 0;
    for (0..E) |e| {
        const cnt: usize = @intCast(counts_h[e]);
        const we = h_W[e * K_in * N_out ..][0 .. K_in * N_out];
        for (0..cnt) |r| {
            const row = off + r;
            for (0..N_out) |n| {
                var ref: f64 = 0;
                for (0..K_in) |kk| ref += @as(f64, h_A[row * K_in + kk]) * @as(f64, we[kk * N_out + n]);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_C32[row * N_out + n], 1e-5);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_C16[row * N_out + n], 3e-3);
            }
            for (0..K_in) |kk| {
                var ref: f64 = 0;
                for (0..N_out) |n| ref += @as(f64, h_dC[row * N_out + n]) * @as(f64, we[kk * N_out + n]);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_dA32[row * K_in + kk], 1e-6);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_dA16[row * K_in + kk], 3e-5);
            }
        }
        for (0..K_in) |kk| for (0..N_out) |n| {
            var ref: f64 = 0;
            for (0..cnt) |r| ref += @as(f64, h_A[(off + r) * K_in + kk]) * @as(f64, h_dC[(off + r) * N_out + n]);
            const idx = (e * K_in + kk) * N_out + n;
            if (cnt == 0) {
                try testing.expectEqual(@as(f32, 0.0), out_dW32[idx]);
                try testing.expectEqual(@as(f32, 0.0), out_dW16[idx]);
            } else {
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_dW32[idx], 1e-6);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_dW16[idx], 5e-5);
            }
        };
        off += cnt;
    }
}
