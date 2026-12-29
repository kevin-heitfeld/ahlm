//! Byte-level Transformer configuration and parameter layout (shared by the GPU model and
//! the CPU reference implementation).
//!
//! Architecture (E1 baseline, HPGM v0.2 Section 8.2): input symbols are the 256 byte values
//! plus BOS; the sequence [BOS, b_1, ..., b_{N-1}] predicts [b_1, ..., b_N], so every byte of
//! a document is scored, exactly like the source's true BPB. Pre-norm blocks:
//!   x += Wo * Attn(RoPE(Wqkv * RMSNorm(x)))        (causal, per-layer window)
//!   x += W2 * GELU(W1 * RMSNorm(x))
//!   logits = Wout * RMSNorm(x)
//! No biases. All parameters live in one flat f32 buffer (see `Layout`).
//!
//! Context limit (windowed baseline for the BPB(W) curve): with `context = W` the prediction
//! of b_{t+1} may depend only on the last W bytes b_{t-W+1..t}. Stacked sliding windows add
//! up, so the layer windows w_l (keys t-w_l..t) are chosen with Sum_l w_l = W - 1; a plain
//! per-layer window of W would leak up to L*W bytes of context.

const std = @import("std");
const auxmod = @import("auxpred.zig");
const fastmem = @import("fastmem.zig");

pub const bos: u32 = 256;

pub const Config = struct {
    vocab_in: u32 = 257,
    vocab_out: u32 = 256,
    d_model: u32 = 256,
    n_layers: u32 = 4,
    n_heads: u32 = 8,
    d_ff: u32 = 1024,
    seq_len: u32 = 4096,
    /// Number of most recent bytes a prediction may depend on; null = unlimited (causal).
    context: ?u32 = null,
    /// Probe only (`ahlm-bench eval`): every layer gets this window instead of the split of
    /// `context`. Direct attention then reaches w bytes, multi-hop paths up to L*w.
    layer_window: ?u32 = null,
    rope_base: f32 = 10000,
    eps: f32 = 1e-5,
    /// Auxiliary latent prediction (Architecture A / C probes, auxpred.zig) over patches of
    /// `aux.stride` bytes: the top-layer state predicts the layer-1 state k patches ahead.
    aux: auxmod.AuxConfig = .{},
    /// Persistent fast associative memory layer (N4, fastmem.zig), inserted after layer L/2.
    mem: fastmem.MemConfig = .{},

    pub fn headDim(c: Config) u32 {
        return c.d_model / c.n_heads;
    }

    /// Attention window of layer l: keys t - w .. t. maxInt(u32) means unlimited.
    pub fn layerWindow(c: Config, l: u32) u32 {
        if (c.layer_window) |w| return w;
        const W = c.context orelse return std.math.maxInt(u32);
        const total = W - 1;
        return total / c.n_layers + @as(u32, if (l < total % c.n_layers) 1 else 0);
    }

    pub fn validate(c: Config) error{InvalidConfig}!void {
        const D = c.headDim();
        const ok = c.n_heads > 0 and c.d_model % c.n_heads == 0 and (D == 32 or D == 64) and
            c.n_layers > 0 and c.d_ff > 0 and c.seq_len > 0 and c.vocab_in == 257 and c.vocab_out == 256 and
            (c.context == null or c.context.? >= 1) and (c.layer_window == null or c.layer_window.? >= 1) and c.d_model % 4 == 0;
        if (!ok) return error.InvalidConfig;
        try c.aux.validate();
        if (c.aux.enabled() and (c.n_layers < 2 or c.d_model > 1024)) return error.InvalidConfig;
        try c.mem.validate();
        if (c.mem.enabled() and (c.n_layers < 2 or c.d_model > 1024 or c.mem.insertAfter(c.n_layers) == 0 or c.mem.insertAfter(c.n_layers) >= c.n_layers)) return error.InvalidConfig;
    }
};

/// One named tensor inside the flat parameter buffer.
pub const Tensor = struct {
    off: usize,
    rows: usize,
    cols: usize,
    /// Weight decay applies to matrices only (not to norms or the embedding).
    decay: bool,

    pub fn len(t: Tensor) usize {
        return t.rows * t.cols;
    }
};

pub const LayerParams = struct {
    g1: Tensor, // [d]
    wqkv: Tensor, // [d, 3d]
    wo: Tensor, // [d, d]
    g2: Tensor, // [d]
    w1: Tensor, // [d, d_ff]
    w2: Tensor, // [d_ff, d]
};

pub const Layout = struct {
    emb: Tensor, // [vocab_in, d]
    layers: []LayerParams,
    gf: Tensor, // [d]
    wout: Tensor, // [d, vocab_out]
    /// Fast memory layer parameters (after wout, before aux heads; empty when disabled).
    mem: fastmem.MemParams,
    /// Auxiliary prediction heads [d, d] (first `aux_n`), after all model tensors.
    aux: [auxmod.max_horizons]Tensor,
    aux_n: usize,
    /// Offset of the first auxiliary head (= total without heads).
    aux_off: usize,
    total: usize,

    pub fn init(gpa: std.mem.Allocator, c: Config) !Layout {
        var off: usize = 0;
        const T = struct {
            fn t(o: *usize, rows: usize, cols: usize, decay: bool) Tensor {
                const r: Tensor = .{ .off = o.*, .rows = rows, .cols = cols, .decay = decay };
                // keep every tensor 16-byte aligned for vectorised kernels
                o.* += std.mem.alignForward(usize, rows * cols, 4);
                return r;
            }
        }.t;
        const d = c.d_model;
        var self: Layout = undefined;
        self.emb = T(&off, c.vocab_in, d, false);
        self.layers = try gpa.alloc(LayerParams, c.n_layers);
        for (self.layers) |*lp| {
            lp.* = .{
                .g1 = T(&off, 1, d, false),
                .wqkv = T(&off, d, 3 * d, true),
                .wo = T(&off, d, d, true),
                .g2 = T(&off, 1, d, false),
                .w1 = T(&off, d, c.d_ff, true),
                .w2 = T(&off, c.d_ff, d, true),
            };
        }
        self.gf = T(&off, 1, d, false);
        self.wout = T(&off, d, c.vocab_out, true);
        self.mem = fastmem.MemParams.init(&off, d, c.mem);
        self.aux_off = off;
        self.aux_n = c.aux.count();
        self.aux = @splat(.{ .off = off, .rows = 0, .cols = 0, .decay = false });
        for (self.aux[0..self.aux_n]) |*h| h.* = T(&off, d, d, false);
        self.total = off;
        return self;
    }

    pub fn deinit(self: *Layout, gpa: std.mem.Allocator) void {
        gpa.free(self.layers);
    }

    /// Call `f(ctx, tensor)` for every tensor.
    pub fn forEach(self: *const Layout, ctx: anytype, comptime f: anytype) !void {
        try f(ctx, self.emb);
        for (self.layers) |lp| {
            inline for (@typeInfo(LayerParams).@"struct".field_names) |name| try f(ctx, @field(lp, name));
        }
        try f(ctx, self.gf);
        try f(ctx, self.wout);
        try self.mem.forEach(ctx, f);
        for (self.aux[0..self.aux_n]) |h| try f(ctx, h);
    }

    /// Parameter count (without alignment padding).
    pub fn count(self: *const Layout) usize {
        var n: usize = self.emb.len() + self.gf.len() + self.wout.len() + self.mem.count();
        for (self.layers) |lp| n += lp.g1.len() + lp.wqkv.len() + lp.wo.len() + lp.g2.len() + lp.w1.len() + lp.w2.len();
        for (self.aux[0..self.aux_n]) |h| n += h.len();
        return n;
    }
};

/// GPT-2 style initialisation: N(0, 0.02) for matrices and embedding, residual output
/// projections scaled by 1/sqrt(2L), norm gains 1, unused padding 0.
pub fn initParams(lay: *const Layout, c: Config, params: []f32, seed: u64) void {
    const Rng = @import("../core/rng.zig").Rng;
    var rng = Rng.init(seed);
    @memset(params, 0);
    const resid_scale = 1.0 / @sqrt(2.0 * @as(f64, @floatFromInt(c.n_layers)));
    const Ctx = struct {
        p: []f32,
        rng: *Rng,
        lay: *const Layout,
        rs: f64,
        fn f(ctx: @This(), t: Tensor) !void {
            const dst = ctx.p[t.off..][0..t.len()];
            if (t.rows == 1) {
                @memset(dst, 1); // norm gains
                return;
            }
            var std_dev: f64 = 0.02;
            for (ctx.lay.layers) |lp| {
                if (t.off == lp.wo.off or t.off == lp.w2.off) std_dev *= ctx.rs;
            }
            for (dst) |*x| x.* = @floatCast(gaussian(ctx.rng) * std_dev);
        }
    };
    lay.forEach(Ctx{ .p = params, .rng = &rng, .lay = lay, .rs = resid_scale }, Ctx.f) catch unreachable;
    lay.mem.initSpecial(c.mem, params, resid_scale);
}

fn gaussian(rng: anytype) f64 {
    // Box-Muller
    const u_1 = @max(rng.uniform(), 1e-300);
    const u_2 = rng.uniform();
    return @sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2);
}

test "layer windows sum to context - 1" {
    const c: Config = .{ .n_layers = 4, .context = 11 };
    var s: u32 = 0;
    for (0..4) |l| s += c.layerWindow(@intCast(l));
    try std.testing.expectEqual(@as(u32, 10), s);
    const full: Config = .{};
    try std.testing.expectEqual(std.math.maxInt(u32), full.layerWindow(0));
}
