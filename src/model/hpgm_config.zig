//! HPGM with one latent level (M4, experiments E0/E3/E4): Architecture B, variant B-res, of
//! docs/planning/ahlm_hpgm_architecture_b_v0.2.html with L = 1. It shares the encoder / main
//! network / decoder structure of B-det (bdet_config.zig), so that B-res vs. B-det isolates the
//! stochastic segment latents and the stochastic boundaries.
//!
//! Positions t = 0..T-1 of one document: input x_t (BOS, b_0 .. b_{T-2}), target b_t. A
//! level-1 segment is a run of target bytes; m_t = 1 means "a segment ends with byte t", and
//! s_t = m_{t-1} (s_0 = 1) means "a segment starts at byte t". The last byte (t = T-1) and a
//! segment reaching n_max bytes end by force, under the prior and the posterior alike.
//!
//! Generative model p (theta):
//!   h        = Enc(Emb(x))                         local causal layers, h_t sees b_<t
//!   main     X_j = h_{a_j} + W_zm z_{j-1}           a_j = first byte of segment j, z_{-1} = 0
//!            (B-strict, `strict`: X_j = W_zm z_{j-1}; the past beyond the local windows then
//!            reaches the main network only through the latents)
//!            u_j = Main(X_0..X_j)                   causal over segments: u_j uses bytes < a_j
//!   latent   z_j ~ N(mu_p, sigma_p | u_j)            (mu_p, log sigma_p) = W_pz RMSNorm(u_j) + b_pz
//!   decoder  g_t = Dec(h_t + u_{k_t} + W_zd zbar_t + E_d[c_t]) -> RMSNorm -> logits; zbar_t = z_{k_t}
//!   hazard   lambda_t = sigmoid(w_h2 . GELU(W_h1 RMSNorm(h_{t+1} + u_{k_t} + W_zh zbar_t + E_h[c_t])) + b_p[c_t])
//!            c_t = bytes of the current segment up to and including t; h_{t+1} has seen b_t.
//!            E_d, E_h: learned position-in-segment embeddings (the v0.2 decoder sees "the current
//!            segment plus W earlier bytes", which tells it the offset; ours sees a plain window).
//!
//! Posterior q (phi), segment-causal with lookahead:
//!   xi       = RMSNorm(Post(h))                    extra local causal layers on top of h
//!   boundary q(m_t = 1) = sigmoid(w_qb . xi_{t+1+kappa} + b_q[c_t])   sees bytes <= t + kappa
//!   latent   q(z_j) = N(mu_q, sigma_q),  (mu_q, log sigma_q) = W_qz xi_{a_j + kappa_z} + b_qz
//!            sees the bytes before a_j and the first kappa_z bytes from the segment start.
//! (Indices beyond the document end are clamped to T-1.) Under q the boundaries are sampled
//! first, left to right; a segment's latent depends only on where the segment starts.
//!
//! Deviation from v0.2, Eq. (7): there z_j is inferred from its whole segment (up to its end
//! + kappa); here from a fixed kappa_z bytes after its start. The ELBO is valid for any q. The
//! gain: zbar_t and c_t depend on m_<t only, never on m_t, so the per-step Bernoulli KL
//! between q(m_t) and the hazard is exact in expectation (v0.2 Section 3.2 needed the sampled
//! log-ratio because its zbar_t descends from m_t), and candidate latents exist at every
//! position, which the straight-through boundary gradient needs.
//!
//! Objective (nats, per document; reported with beta = 1, the true bound):
//!   -ELBO = sum_t CE_t + beta_M sum_{t free} KL(Bern q_t || Bern lambda_t) + beta_z sum_j KL_j
//! with the analytic Gaussian KL_j per segment.
//!
//! Gradients: reparameterisation for z (one sample per position, eps_t; z_j = zhat_{a_j});
//! boundaries are hard samples with a straight-through Concrete gradient. The start
//! indicator enters differentiably in two places:
//!   zbar_t = s_t zhat_t + (1 - s_t) zbar_{t-1}       (VTA-style copy / update)
//!   sum_j KL_j = sum_t s_t KL_t                        (KL_t: candidate zhat_t vs. u_{k_t})
//! and the backward pass uses ds_t / d logit q_{t-1} = y (1 - y) / tau with the relaxed sample
//! y = sigmoid((logit + logistic noise) / tau). In `relaxed` mode (CPU reference only) the
//! forward pass uses y itself in these two places, which makes the loss a smooth function of
//! all parameters for fixed hard segments, so the gradients are checkable by finite
//! differences; the straight-through pass uses the same derivative formulas at the hard values.

const std = @import("std");
const cfgmod = @import("config.zig");
const fastmem = @import("fastmem.zig");
const slowmoe = @import("slowmoe.zig");
const Tensor = cfgmod.Tensor;
const LayerParams = cfgmod.LayerParams;

pub const HpgmConfig = struct {
    d_model: u32 = 256,
    n_heads: u32 = 8,
    d_ff: u32 = 1024,
    enc_layers: u32 = 1,
    post_layers: u32 = 1,
    main_layers: u32 = 2,
    dec_layers: u32 = 1,
    /// Attention windows (keys t-w..t) of the local stacks.
    enc_window: u32 = 31,
    post_window: u32 = 31,
    dec_window: u32 = 31,
    /// Latent dimension d_1 (or number of discrete codes K when `z_cat` is true).
    d_z: u32 = 32,
    /// Discrete categorical segment latent c_j in {0..d_z-1} trained with Gumbel-Softmax ST
    /// and exact Categorical KL / IWAE weights (anti-collapse alternative to Gaussian z_j).
    z_cat: bool = false,
    /// Hidden width of the hazard MLP.
    d_hazard: u32 = 256,
    /// Maximum segment length in bytes (forced boundary).
    n_max: u32 = 16,
    /// Boundary lookahead kappa (bytes after t that q(m_t) may see).
    lookahead: u32 = 1,
    /// Bytes from the segment start that q(z_j) may see (>= 1).
    z_lookahead: u32 = 8,
    /// Segment-masked decoder (v0.2 Eq. 3): decoder position t attends only to positions
    /// a(t) - W .. t, a(t) = first byte of the segment of t, W = dec_segment (null = off; the
    /// decoder window applies as well). Position a(t) holds the last byte of the previous
    /// segment, so the decoder sees the current segment plus W + 1 earlier bytes (plus what the
    /// encoder window adds).
    dec_segment: ?u32 = null,
    /// false: the decoder input carries no byte content (y_t = u_{k_t} + W_zd zbar_t + E_d[c_t]),
    /// so a segment's bytes are predicted from its latent, its context and the position only
    /// (non-autoregressive within the segment; with dec_window 0 the decoder cannot mix
    /// positions either). The hazard, main network and posterior still see the bytes via h.
    dec_bytes: bool = true,
    /// B-strict (v0.2 Section 2.5): no deterministic byte summary in the main network input.
    strict: bool = false,
    /// Segment-pooled main input (v0.2 Section 2.5): X_j uses the mean of encoder states over
    /// segment j-1 (h_{a_{j-1}+1 .. a_j}, strictly causal) instead of the single state h_{a_j}.
    pool_main: bool = false,
    /// Segment-pooled latent posterior (v0.2 Eq. 7 & Section 3.2): q(z_j) reads the mean of
    /// posterior states over segment j (xi_{a_j+1 .. e_j+1}, clamped to T-1) instead of a fixed
    /// z_lookahead offset, and uses the exact unbiased sampled boundary log-ratio (-lwb).
    pool_z: bool = false,
    /// Initial boundary probability of the count biases (prior and posterior).
    init_boundary_prob: f32 = 0.25,
    seq_len: u32 = 4096,
    rope_base: f32 = 10000,
    eps: f32 = 1e-5,
    /// CPU reference only: relaxed forward pass (see the file comment).
    relaxed: bool = false,
    /// Optional segment-level associative FastMem inserted after `main_layers / 2` (or `mem.layer`).
    mem: fastmem.MemConfig = .{},
    /// Optional sparse SlowMoE replacing the FFN of upper main layers (`main[mid..main_layers]`).
    moe: slowmoe.MoeConfig = .{},

    pub fn zParamDim(c: HpgmConfig) u32 {
        return if (c.z_cat) c.d_z else 2 * c.d_z;
    }

    pub fn headDim(c: HpgmConfig) u32 {
        return c.d_model / c.n_heads;
    }

    pub fn validate(c: HpgmConfig) error{InvalidConfig}!void {
        const D = c.headDim();
        const dz_min: u32 = if (c.z_cat) 2 else 1;
        const ok = c.n_heads > 0 and c.d_model % c.n_heads == 0 and (D == 32 or D == 64) and c.d_model <= 1024 and
            c.enc_layers > 0 and c.post_layers > 0 and c.main_layers > 0 and c.dec_layers > 0 and
            c.enc_layers + c.post_layers + c.main_layers + c.dec_layers <= 64 and
            c.n_max >= 2 and c.n_max <= 256 and c.z_lookahead >= 1 and c.d_z >= dz_min and c.d_z <= 256 and c.d_hazard >= 1 and
            c.init_boundary_prob > 0 and c.init_boundary_prob < 1;
        if (!ok) return error.InvalidConfig;
        try c.mem.validate();
        try c.moe.validate();
        if (c.moe.enabled()) {
            if (!c.mem.enabled()) return error.InvalidConfig;
            if (c.mem.insertAfter(c.main_layers) >= c.main_layers) return error.InvalidConfig;
        }
    }
};

/// Per-step objective weights and estimator settings (set by the trainer).
pub const Schedule = struct {
    /// Weight of the boundary KL and of the latent KL (1 = the true bound).
    beta_m: f32 = 1,
    beta_z: f32 = 1,
    /// Free bits per segment in nats (0 = off): KL_j below this gets no gradient.
    free_bits: f32 = 0,
    /// Concrete temperature of the straight-through boundary gradient.
    tau: f32 = 1,
    /// Multiplier of the segment-rate term mu * (1/N) sum_{t free} q(m_t = 1) added to the
    /// training loss (0 = off). The trainer adapts it by dual ascent towards a target rate.
    rate_mu: f32 = 0,
    /// N47b smooth quadratic target-rate penalty: adds
    ///   `0.5 * rate_weight * (G - target_rate)^2 / (target_rate * (1 - target_rate))`
    /// where `G` is the batch expected boundary rate (`expectedRate()`). Provides an instantaneous,
    /// bounded, zero-windup proportional restoring force on `lq` (eliminating dual-ascent limit cycles).
    target_rate: f32 = 0,
    rate_weight: f32 = 0,
    /// Warm start: no gradient into the posterior boundary logits (they stay at their initial
    /// near-constant rate) while the rest of the model adapts.
    freeze_boundaries: bool = false,
    /// With an oracle segmentation (Model.setFixedEnds): train the posterior boundary logits to
    /// imitate the oracle ends (cross-entropy) instead of freezing them. Diagnostic only.
    imitate: bool = false,
    /// Gradual release of an oracle segmentation: the posterior boundary logit is
    /// (1 - oracle_mix) * oracle + oracle_mix * own (0 = pure oracle). With imitate and
    /// oracle_mix > 0, the boundary gradient flows into the own logit with weight oracle_mix
    /// and the imitation gradient with weight 1 - oracle_mix.
    oracle_mix: f32 = 0,
    /// Boundary gradient: 0 = straight-through (default); H > 0 = score function with the
    /// code length of the next H bytes as the reward and a per-segment-length baseline.
    sf_horizon: u32 = 0,
    /// N42 exclude the free-bits floor slack `max(0, free_bits - kl)` from the score-function
    /// boundary reward `hpgm_train_cost` (while keeping `free_bits` active on `q(z)/p(z)` KL gradients),
    /// preventing the per-segment floor tax from pushing segments to `n_max` on long-range `doclex16`.
    sf_no_fb_tax: bool = false,
    /// N44b batch-marginal codebook load-balancing weight for `--z-cat` (0 = off): adds
    /// `z_cat_bal * (segments / N) * sum_k (q_bar_k + eps) log(K * (q_bar_k + eps))` into `dQZ`
    /// only (boundary-neutral, excluded from reported ELBO and SF boundary reward).
    z_cat_bal: f32 = 0,
};

pub const Layout = struct {
    // generative model (theta)
    emb: Tensor,
    enc: []LayerParams,
    w_zm: Tensor, // [d_z, d]
    main: []LayerParams,
    g_u: Tensor, // [d]
    w_pz: Tensor, // [d, 2 d_z]
    b_pz: Tensor, // [2 d_z]
    w_zd: Tensor, // [d_z, d]
    dec: []LayerParams,
    gf: Tensor,
    wout: Tensor,
    w_zh: Tensor, // [d_z, d]
    e_dpos: Tensor, // [n_max, d] decoder position-in-segment embedding (index c_t - 1)
    e_hpos: Tensor, // [n_max, d] hazard position-in-segment embedding
    g_h: Tensor, // [d]
    w_h1: Tensor, // [d, d_hazard]
    w_h2: Tensor, // [d_hazard, 1]
    b_p: Tensor, // [n_max] hazard bias by segment length c_t (index c_t - 1)
    // posterior (phi)
    post: []LayerParams,
    g_xi: Tensor, // [d]
    w_qb: Tensor, // [d, 1]
    b_q: Tensor, // [n_max]
    w_qz: Tensor, // [d, 2 d_z]
    b_qz: Tensor, // [2 d_z]
    mem: fastmem.MemParams,
    moe_off: usize,
    moe: []slowmoe.MoeLayerParams,
    total: usize,
    tensors: []Tensor,

    pub fn init(gpa: std.mem.Allocator, c: HpgmConfig) !Layout {
        var off: usize = 0;
        var list: std.ArrayList(Tensor) = .empty;
        errdefer list.deinit(gpa);
        const d: usize = c.d_model;
        const dz: usize = c.d_z;
        const zpd: usize = c.zParamDim();
        const T = struct {
            fn t(o: *usize, l: *std.ArrayList(Tensor), a: std.mem.Allocator, rows: usize, cols: usize, decay: bool) !Tensor {
                const r: Tensor = .{ .off = o.*, .rows = rows, .cols = cols, .decay = decay };
                o.* += std.mem.alignForward(usize, rows * cols, 4);
                try l.append(a, r);
                return r;
            }
            fn layers(o: *usize, l: *std.ArrayList(Tensor), a: std.mem.Allocator, n: usize, dd: usize, ff: usize) ![]LayerParams {
                const out = try a.alloc(LayerParams, n);
                for (out) |*lp| lp.* = .{
                    .g1 = try t(o, l, a, 1, dd, false),
                    .wqkv = try t(o, l, a, dd, 3 * dd, true),
                    .wo = try t(o, l, a, dd, dd, true),
                    .g2 = try t(o, l, a, 1, dd, false),
                    .w1 = try t(o, l, a, dd, ff, true),
                    .w2 = try t(o, l, a, ff, dd, true),
                };
                return out;
            }
        };
        var self: Layout = undefined;
        self.emb = try T.t(&off, &list, gpa, 257, d, false);
        self.enc = try T.layers(&off, &list, gpa, c.enc_layers, d, c.d_ff);
        errdefer gpa.free(self.enc);
        self.w_zm = try T.t(&off, &list, gpa, dz, d, true);
        self.main = try T.layers(&off, &list, gpa, c.main_layers, d, c.d_ff);
        errdefer gpa.free(self.main);
        self.g_u = try T.t(&off, &list, gpa, 1, d, false);
        self.w_pz = try T.t(&off, &list, gpa, d, zpd, true);
        self.b_pz = try T.t(&off, &list, gpa, 1, zpd, false);
        self.w_zd = try T.t(&off, &list, gpa, dz, d, true);
        self.dec = try T.layers(&off, &list, gpa, c.dec_layers, d, c.d_ff);
        errdefer gpa.free(self.dec);
        self.gf = try T.t(&off, &list, gpa, 1, d, false);
        self.wout = try T.t(&off, &list, gpa, d, 256, true);
        self.w_zh = try T.t(&off, &list, gpa, dz, d, true);
        self.e_dpos = try T.t(&off, &list, gpa, c.n_max, d, false);
        self.e_hpos = try T.t(&off, &list, gpa, c.n_max, d, false);
        self.g_h = try T.t(&off, &list, gpa, 1, d, false);
        self.w_h1 = try T.t(&off, &list, gpa, d, c.d_hazard, true);
        self.w_h2 = try T.t(&off, &list, gpa, c.d_hazard, 1, true);
        self.b_p = try T.t(&off, &list, gpa, 1, c.n_max, false);
        self.post = try T.layers(&off, &list, gpa, c.post_layers, d, c.d_ff);
        errdefer gpa.free(self.post);
        self.g_xi = try T.t(&off, &list, gpa, 1, d, false);
        self.w_qb = try T.t(&off, &list, gpa, d, 1, true);
        self.b_q = try T.t(&off, &list, gpa, 1, c.n_max, false);
        self.w_qz = try T.t(&off, &list, gpa, d, zpd, true);
        self.b_qz = try T.t(&off, &list, gpa, 1, zpd, false);
        self.mem = fastmem.MemParams.init(&off, d, c.mem);
        const MemCtx = struct { l: *std.ArrayList(Tensor), a: std.mem.Allocator };
        try self.mem.forEach(MemCtx{ .l = &list, .a = gpa }, struct {
            fn add(ctx: MemCtx, tensor: Tensor) !void {
                try ctx.l.append(ctx.a, tensor);
            }
        }.add);
        self.moe_off = off;
        const n_hi: usize = if (c.moe.enabled()) c.main_layers - c.mem.insertAfter(c.main_layers) else 0;
        self.moe = try slowmoe.initLayout(gpa, &off, &list, n_hi, d, c.moe);
        errdefer if (self.moe.len > 0) gpa.free(self.moe);
        self.total = off;
        self.tensors = try list.toOwnedSlice(gpa);
        return self;
    }

    pub fn deinit(self: *Layout, gpa: std.mem.Allocator) void {
        gpa.free(self.enc);
        gpa.free(self.main);
        gpa.free(self.dec);
        gpa.free(self.post);
        if (self.moe.len > 0) gpa.free(self.moe);
        gpa.free(self.tensors);
    }

    pub fn count(self: *const Layout) usize {
        var n: usize = 0;
        for (self.tensors) |t| n += t.len();
        return n;
    }

    /// Parameters of the posterior only (not needed for generation).
    pub fn countPosterior(self: *const Layout) usize {
        var n: usize = self.g_xi.len() + self.w_qb.len() + self.b_q.len() + self.w_qz.len() + self.b_qz.len();
        for (self.post) |lp| n += lp.g1.len() + lp.wqkv.len() + lp.wo.len() + lp.g2.len() + lp.w1.len() + lp.w2.len();
        return n;
    }
};

pub fn logit(p: f64) f64 {
    return @log(p / (1 - p));
}

/// Initialisation: N(0, 0.02) matrices and embedding, residual output projections scaled by
/// 1/sqrt(2 L_total), norm gains 1, latent-head biases 0 (so q = p = N(0, I) up to small
/// terms), count biases logit(init_boundary_prob).
pub fn initParams(lay: *const Layout, c: HpgmConfig, params: []f32, seed: u64) void {
    const Rng = @import("../core/rng.zig").Rng;
    var rng = Rng.init(seed);
    @memset(params, 0);
    const L: f64 = @floatFromInt(c.enc_layers + c.post_layers + c.main_layers + c.dec_layers);
    const rs = 1.0 / @sqrt(2.0 * L);
    const b0: f32 = @floatCast(logit(c.init_boundary_prob));
    for (lay.tensors) |t| {
        const dst = params[t.off..][0..t.len()];
        if (t.off == lay.b_p.off or t.off == lay.b_q.off) {
            @memset(dst, b0);
        } else if (t.off == lay.b_pz.off or t.off == lay.b_qz.off) {
            @memset(dst, 0);
        } else if (t.rows == 1) {
            @memset(dst, 1); // norm gains
        } else {
            var sd: f64 = 0.02;
            for ([_][]LayerParams{ lay.enc, lay.post, lay.main, lay.dec }) |group| for (group) |lp| {
                if (t.off == lp.wo.off or t.off == lp.w2.off) sd *= rs;
            };
            for (dst) |*x| {
                const u_1 = @max(rng.uniform(), 1e-300);
                const u_2 = rng.uniform();
                x.* = @floatCast(@sqrt(-2.0 * @log(u_1)) * @cos(2.0 * std.math.pi * u_2) * sd);
            }
        }
    }
    lay.mem.initSpecial(c.mem, params, rs);
    if (lay.moe.len > 0) slowmoe.scaleInitParams(lay.moe, params, rs);
}

fn layerMat(c: HpgmConfig) f64 {
    const d: f64 = @floatFromInt(c.d_model);
    const ff: f64 = @floatFromInt(c.d_ff);
    return 2 * (d * 3 * d + d * d + 2 * d * ff);
}

fn localStack(c: HpgmConfig, layers: u32, window: u32) f64 {
    const d: f64 = @floatFromInt(c.d_model);
    const T: f64 = @floatFromInt(c.seq_len);
    return @as(f64, @floatFromInt(layers)) * (layerMat(c) + 4 * d * @min(@as(f64, @floatFromInt(window)) + 1, T / 2));
}

/// Analytic forward FLOPs per byte of the generative model (what generation costs), given the
/// mean segment length in bytes. Matmuls and attention only, as for the baselines.
pub fn generativeFlopsPerByte(c: HpgmConfig, bytes_per_segment: f64) f64 {
    const d: f64 = @floatFromInt(c.d_model);
    const dz: f64 = @floatFromInt(c.d_z);
    const zpd: f64 = @floatFromInt(c.zParamDim());
    const dh: f64 = @floatFromInt(c.d_hazard);
    const T: f64 = @floatFromInt(c.seq_len);
    const K = T / bytes_per_segment;
    const per_seg = @as(f64, @floatFromInt(c.main_layers)) * (layerMat(c) + 4 * d * (K + 1) / 2) + 2 * dz * d + 2 * d * zpd;
    const mem_f = c.mem.flopsPerByte(c.d_model) / bytes_per_segment;
    const n_hi: f64 = if (c.moe.enabled()) @floatFromInt(c.main_layers - c.mem.insertAfter(c.main_layers)) else 0;
    const moe_f = n_hi * c.moe.flopsPerChunk(c.d_model) / bytes_per_segment;
    const per_byte = localStack(c, c.enc_layers, c.enc_window) + localStack(c, c.dec_layers, c.dec_window) +
        2 * d * 256 + 2 * dz * d + // head, W_zd
        2 * dz * d + 2 * d * dh + 2 * dh; // hazard
    return per_byte + per_seg / bytes_per_segment + mem_f + moe_f;
}

/// Forward FLOPs per byte in training: generative model plus the posterior.
pub fn trainingForwardFlopsPerByte(c: HpgmConfig, bytes_per_segment: f64) f64 {
    const d: f64 = @floatFromInt(c.d_model);
    const zpd: f64 = @floatFromInt(c.zParamDim());
    return generativeFlopsPerByte(c, bytes_per_segment) + localStack(c, c.post_layers, c.post_window) + 2 * d + 2 * d * zpd;
}
