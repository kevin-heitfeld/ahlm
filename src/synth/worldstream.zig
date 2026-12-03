//! WorldStream (persistent-learning plan v0.1, Section 3): documents from many synthetic
//! "worlds" on top of the exact doclex machinery.
//!
//! - Global structure (syllables, regimes, Zipf lexicons over motif ids, durations, noise) comes
//!   from the base source (a `doc_lexicon` preset, model seed).
//! - A world is a motif pool drawn by the doclex construction. Motif ids [0, n_shared) keep the
//!   base source's spelling in every world (stable knowledge); the others are world-specific.
//! - Introduction document of a world: tag, header (the whole pool, doclex serialisation), body.
//! - Later document: tag, body. The spellings must come from context, memory or weights.
//! - Tag: '#', six decimal digits, '\n'. Tags are distinct for all worlds of a package (a
//!   bijection of the global world number), are not scored, and identify the world.
//!
//! Exact reference (Section 3.2): the learner p* that knows the generative process and the
//! pools of the introductions it has read. Header bytes are coded conditionally on the shared
//! spellings (0 bits for them); a body is scored by the forward algorithm with its world's pool.
//! For a document whose introduction is not available (a "never" control), the reference is the
//! same forward pass with the world's own pool: the control's own introduction, which the model
//! never sees. Δ = model − p* is then comparable across all scoring variants.
//!
//! Windows. The flat-model splits are windows of two documents, [prefix, test]: the prefix is
//! an introduction document, the test a later document. In a `ctx` window the prefix introduces
//! the test document's world; in a `never` window it introduces an unrelated world. The val
//! split pairs them: window 2j is ctx, window 2j+1 never, with the same test document.

const std = @import("std");
const Rng = @import("../core/rng.zig").Rng;
const mix64 = @import("../core/rng.zig").mix64;
const source = @import("source.zig");
const Source = source.Source;
const sampler = @import("sampler.zig");
const forward = @import("forward.zig");
const doclex = @import("doclex.zig");

pub const tag_start: u8 = '#';
pub const tag_end: u8 = '\n';
pub const tag_digits = 6;
pub const tag_len = tag_digits + 2;
pub const tag_space: u64 = 1_000_000;
/// Multiplier of the tag bijection (coprime to 10^6).
const tag_mul: u64 = 654_321;

/// Label `syllable` / `motif` of tag bytes.
pub const no_id: u16 = 0xFFFF;

pub const Config = struct {
    /// Motif ids [0, n_shared) have the shared (base) spelling in every world.
    n_shared: u32 = 0,
    /// Bytes per document (tag + header + body for introductions, tag + body otherwise).
    doc_len: usize = 2048,

    pub fn validate(c: Config, base: source.Config) error{InvalidConfig}!void {
        if (!base.doc_lexicon or c.n_shared > base.n_motifs or c.doc_len <= tag_len) return error.InvalidConfig;
        for (base.alphabet) |ch| if (ch == tag_start or ch == tag_end or (ch >= '0' and ch <= '9')) return error.InvalidConfig;
    }
};

/// Disjoint ranges of global world numbers, so that tags never collide within a package.
pub const WorldSet = enum(u32) { train = 0, val = 1, test_ = 2, stream = 3, control = 4 };
pub const set_size: u64 = tag_space / 5;

pub const World = struct {
    /// Global world number set * set_size + index, < tag_space.
    id: u64,

    pub fn init(set: WorldSet, index: u64) error{TooManyWorlds}!World {
        if (index >= set_size) return error.TooManyWorlds;
        return .{ .id = @as(u64, @intFromEnum(set)) * set_size + index };
    }

    pub fn tag(w: World, data_seed: u64) u32 {
        const off = mix64(data_seed ^ 0x5441_4753) % tag_space;
        return @intCast((w.id * tag_mul + off) % tag_space);
    }

    fn stream(w: World) u64 {
        return 0x5753_0000_0000_0000 | w.id;
    }

    pub fn poolRng(w: World, data_seed: u64) Rng {
        return Rng.derive(data_seed, w.stream(), 0);
    }

    /// Document k of the world (k = 0 is its introduction).
    pub fn docRng(w: World, data_seed: u64, k: u64) Rng {
        return Rng.derive(data_seed, w.stream(), 1 + k);
    }

    pub fn samplePool(w: World, base: *const Source, gpa: std.mem.Allocator, data_seed: u64, n_shared: u32) !doclex.DocSource {
        var rng = w.poolRng(data_seed);
        return doclex.samplePoolShared(base, gpa, &rng, n_shared);
    }
};

pub fn writeTag(tag: u32, out: []u8, labels: ?[]sampler.Label) void {
    std.debug.assert(tag < tag_space and out.len >= tag_len);
    out[0] = tag_start;
    var x = tag;
    var i: usize = tag_digits;
    while (i > 0) : (i -= 1) {
        out[i] = '0' + @as(u8, @intCast(x % 10));
        x /= 10;
    }
    out[tag_len - 1] = tag_end;
    if (labels) |l| for (l[0..tag_len]) |*x_| {
        x_.* = .{ .syllable = no_id, .motif = no_id, .regime = 0, .flags = sampler.flag_header };
    };
}

pub fn parseTag(bytes: []const u8) error{InvalidTag}!u32 {
    if (bytes.len < tag_len or bytes[0] != tag_start or bytes[tag_len - 1] != tag_end) return error.InvalidTag;
    var x: u32 = 0;
    for (bytes[1 .. tag_len - 1]) |c| {
        if (c < '0' or c > '9') return error.InvalidTag;
        x = x * 10 + (c - '0');
    }
    return x;
}

pub const DocKind = enum(u8) { intro = 0, later = 1 };

pub const Sampled = struct {
    /// Header length in bytes (after the tag); 0 for later documents.
    header_len: usize,
    /// Joint code length -log2 p(bytes, z) of the document's choices (pool bits for an
    /// introduction plus the body's choice bits; the tag is not part of it).
    joint_bits: f64,
};

/// Sample one document of a world with pool `pool` into `bytes` (all of it): tag, header
/// (introductions only), body.
pub fn sampleDoc(pool: *const doclex.DocSource, tag: u32, kind: DocKind, rng: *Rng, bytes: []u8, labels: []sampler.Label) !Sampled {
    std.debug.assert(bytes.len == labels.len);
    writeTag(tag, bytes, labels);
    var t: usize = tag_len;
    var joint: f64 = 0;
    if (kind == .intro) {
        t += try doclex.writeHeader(&pool.src, bytes[t..], labels[t..]);
        joint += pool.bits;
    }
    if (t >= bytes.len) return error.HeaderTooLong;
    const res = sampler.sampleDoc(&pool.src, rng, bytes[t..], labels[t..], null);
    for (res.choice_bits) |b| joint += b;
    return .{ .header_len = if (kind == .intro) t - tag_len else 0, .joint_bits = joint };
}

pub const Scored = struct {
    tag: u32,
    header_len: usize,
    header_bits: f64,
    body_bits: f64,

    pub fn bits(s: Scored) f64 {
        return s.header_bits + s.body_bits;
    }
};

/// Exact code lengths of one document under p*. An introduction is scored from its own bytes
/// (tag masked, header by the shared-conditioned coder, body with the parsed pool); the parsed
/// pool is returned in `parsed` when given (caller deinits), so that later documents of the
/// world can be scored with what the exact learner read. A later document is scored with `pool`.
/// Tag bytes get 0 in `nll`.
pub fn scoreDoc(
    base: *const Source,
    gpa: std.mem.Allocator,
    n_shared: u32,
    bytes: []const u8,
    kind: DocKind,
    pool: ?*const Source,
    nll: ?[]f32,
    parsed: ?*doclex.DocSource,
) !Scored {
    const tag = try parseTag(bytes);
    if (nll) |v| @memset(v[0..tag_len], 0);
    var res: Scored = .{ .tag = tag, .header_len = 0, .header_bits = 0, .body_bits = 0 };
    var own: ?doclex.DocSource = null;
    defer if (own) |*o| o.deinit();
    var body_src: *const Source = undefined;
    if (kind == .intro) {
        const p = try doclex.parseHeaderShared(base, gpa, bytes[tag_len..], if (nll) |v| v[tag_len..] else null, n_shared);
        own = p.doc;
        res.header_len = p.len;
        res.header_bits = p.doc.bits;
        body_src = &own.?.src;
    } else {
        body_src = pool orelse return error.MissingPool;
    }
    const off = tag_len + res.header_len;
    var lay = try forward.Layout.init(gpa, body_src);
    defer lay.deinit();
    var fw = try forward.Forward.init(gpa, &lay);
    defer fw.deinit();
    res.body_bits = fw.run(bytes[off..], if (nll) |v| v[off..] else null).bits;
    if (parsed) |out| {
        if (own) |o| {
            out.* = o;
            own = null;
        } else return error.MissingPool;
    }
    return res;
}

// ------------------------------------------------------------------ byte classes

/// Byte classes (low 4 bits of `<split>.cls`).
pub const Class = enum(u8) {
    /// tag bytes: not scored (their cost depends on the schedule)
    tag = 0,
    /// header bytes of shared motifs and the header end: known to p* (0 bits)
    header_known = 1,
    /// header bytes of world-specific motifs
    header_world = 2,
    /// body bytes of shared motifs
    body_shared = 3,
    /// body bytes of a world-specific motif's first occurrence in the document body
    body_first = 4,
    /// body bytes of a world-specific motif that occurred earlier in the document body
    body_recur = 5,
};
pub const n_classes = 6;
pub const class_names = [n_classes][]const u8{ "tag", "header_known", "header_world", "body_shared", "body_first", "body_recur" };

/// Role of a document (high 4 bits of `<split>.cls`).
pub const Role = enum(u8) {
    /// first document of a window: an introduction
    prefix = 0,
    /// test document whose world's introduction is the window's prefix
    ctx = 1,
    /// test document of a world not introduced in the window (a never-introduced control world
    /// in stream probes)
    never = 2,
    /// stream probe: test document of a world introduced earlier in the stream, not in the window
    after = 3,
    /// evaluation stream: introduction document
    stream_intro = 4,
    /// evaluation stream: later document
    stream_later = 5,
};
pub const n_roles = 6;
pub const role_names = [n_roles][]const u8{ "prefix", "ctx", "never", "after", "stream_intro", "stream_later" };

/// Gate G4, in-context part (restated 2026-12-03). The plan's form Δctx ≤ ½ Δnever mixes the
/// use of the context with the model's general gap to p*, which sits in both terms (the first
/// meta runs: Δctx 0.37 on first and recurring motif bytes alike, ratio 0.88). The restated gate
/// measures the use of the introduction on the paired val windows (same test document in ctx
/// and never, so the exact bits cancel):
///
/// - gain = Δnever − Δctx on body_first bytes (a world motif's first occurrence in the test
///   body: only the introduction can tell its spelling);
/// - headroom = Δnever(body_first) − Δctx(body_recur): the gain of a model that predicts a first
///   occurrence as well as a motif it has already seen in the same document, with the
///   introduction in context (its residual Δ is the model's general gap);
/// - share = gain / headroom.
///
/// G4 holds when share ≥ `g4_min_share` and gain ≥ `g4_min_gain` bits per byte (an in-context
/// effect large enough for η's denominator).
pub const g4_min_share: f64 = 0.8;
pub const g4_min_gain: f64 = 0.05;

pub const G4 = struct {
    gain: f64,
    headroom: f64,
    share: f64,
    met: bool,

    pub fn of(d_ctx_first: f64, d_never_first: f64, d_ctx_recur: f64) G4 {
        const gain = d_never_first - d_ctx_first;
        const headroom = d_never_first - d_ctx_recur;
        const share = if (headroom > 0) gain / headroom else std.math.nan(f64);
        return .{ .gain = gain, .headroom = headroom, .share = share, .met = share >= g4_min_share and gain >= g4_min_gain };
    }
};

pub fn clsByte(role: Role, class: Class) u8 {
    return @intFromEnum(class) | (@as(u8, @intFromEnum(role)) << 4);
}

/// Classify the bytes of one document from its labels.
pub fn classify(n_shared: u32, bytes: []const u8, labels: []const sampler.Label, header_len: usize, role: Role, out: []u8) void {
    @memset(out[0..tag_len], clsByte(role, .tag));
    const H = tag_len + header_len;
    for (tag_len..H) |t| {
        const known = bytes[t] == doclex.header_end or labels[t].motif < n_shared;
        out[t] = clsByte(role, if (known) .header_known else .header_world);
    }
    var seen: [65536 / 64]u64 = @splat(0);
    var t = H;
    while (t < bytes.len) {
        // one motif instance: from t to the next motif end (or the document end)
        const m = labels[t].motif;
        var e = t;
        while (e + 1 < bytes.len and labels[e].flags & sampler.flag_end_l2 == 0) e += 1;
        const bit = @as(u64, 1) << @intCast(m % 64);
        const c: Class = if (m < n_shared) .body_shared else if (seen[m / 64] & bit != 0) .body_recur else .body_first;
        seen[m / 64] |= bit;
        @memset(out[t .. e + 1], clsByte(role, c));
        t = e + 1;
    }
}

/// Known answers: bytes and exact bits per (role, class).
pub const Accum = struct {
    count: [n_roles][n_classes]u64 = @splat(@splat(0)),
    bits: [n_roles][n_classes]f64 = @splat(@splat(0)),
    windows: u64 = 0,
    ctx_windows: u64 = 0,
    header_bytes: u64 = 0,
    intro_docs: u64 = 0,
    pool_bits: f64 = 0,
    joint_bits: f64 = 0,
    bytes: u64 = 0,

    pub fn addBytes(self: *Accum, cls: []const u8, nll: ?[]const f32) void {
        for (cls, 0..) |c, i| {
            const r = c >> 4;
            const k = c & 15;
            self.count[r][k] += 1;
            if (nll) |v| self.bits[r][k] += v[i];
        }
        self.bytes += cls.len;
    }

    pub fn merge(self: *Accum, o: *const Accum) void {
        for (0..n_roles) |r| for (0..n_classes) |k| {
            self.count[r][k] += o.count[r][k];
            self.bits[r][k] += o.bits[r][k];
        };
        self.windows += o.windows;
        self.ctx_windows += o.ctx_windows;
        self.header_bytes += o.header_bytes;
        self.intro_docs += o.intro_docs;
        self.pool_bits += o.pool_bits;
        self.joint_bits += o.joint_bits;
        self.bytes += o.bytes;
    }
};

// ------------------------------------------------------------------ windows

pub const WindowSpec = struct {
    /// World of the test document.
    test_world: World,
    /// World introduced by the prefix (= test_world in a ctx window).
    prefix_world: World,
    /// Document index of the test document within its world (>= 1).
    test_doc: u64 = 1,

    pub fn ctx(s: WindowSpec) bool {
        return s.test_world.id == s.prefix_world.id;
    }
};

/// Window i of a split. val/test: pairs (2j ctx, 2j+1 never) with the same test document;
/// train: independent windows, ctx with probability `ctx_prob`.
pub fn windowSpec(set: WorldSet, paired: bool, data_seed: u64, i: u64, ctx_prob: f64) !WindowSpec {
    if (paired) {
        const j = i / 2;
        const w = try World.init(set, 2 * j);
        const u = try World.init(set, 2 * j + 1);
        return .{ .test_world = w, .prefix_world = if (i % 2 == 0) w else u };
    }
    var rng = Rng.derive(data_seed, 0x5753_574E_0000_0000 | @as(u64, @intFromEnum(set)), i);
    const w = try World.init(set, 2 * i);
    const u = try World.init(set, 2 * i + 1);
    return .{ .test_world = w, .prefix_world = if (rng.bernoulli(ctx_prob)) w else u };
}

pub const WindowResult = struct {
    prefix_tag: u32,
    test_tag: u32,
    ctx: bool,
    prefix_header_len: usize,
    /// Exact bits of the prefix and test document (NaN when not scored).
    prefix_bits: f64 = std.math.nan(f64),
    test_bits: f64 = std.math.nan(f64),
    joint_bits: f64,
    pool_bits: f64,
};

/// Generate (and optionally score) one window of two documents into `bytes` (2 * doc_len).
pub fn makeWindow(
    base: *const Source,
    gpa: std.mem.Allocator,
    cfg: Config,
    data_seed: u64,
    spec: WindowSpec,
    bytes: []u8,
    labels: []sampler.Label,
    nll: ?[]f32,
    cls: []u8,
    acc: ?*Accum,
) !WindowResult {
    const N = cfg.doc_len;
    std.debug.assert(bytes.len == 2 * N);
    var pool_w = try spec.test_world.samplePool(base, gpa, data_seed, cfg.n_shared);
    defer pool_w.deinit();
    var pool_u: ?doclex.DocSource = null;
    defer if (pool_u) |*p| p.deinit();
    const ctx = spec.ctx();
    if (!ctx) pool_u = try spec.prefix_world.samplePool(base, gpa, data_seed, cfg.n_shared);
    const pool_p: *const doclex.DocSource = if (pool_u) |*p| p else &pool_w;

    var rng1 = spec.prefix_world.docRng(data_seed, 0);
    const s1 = try sampleDoc(pool_p, spec.prefix_world.tag(data_seed), .intro, &rng1, bytes[0..N], labels[0..N]);
    var rng2 = spec.test_world.docRng(data_seed, spec.test_doc);
    const s2 = try sampleDoc(&pool_w, spec.test_world.tag(data_seed), .later, &rng2, bytes[N..], labels[N..]);
    classify(cfg.n_shared, bytes[0..N], labels[0..N], s1.header_len, .prefix, cls[0..N]);
    classify(cfg.n_shared, bytes[N..], labels[N..], 0, if (ctx) .ctx else .never, cls[N..]);

    var res: WindowResult = .{
        .prefix_tag = spec.prefix_world.tag(data_seed),
        .test_tag = spec.test_world.tag(data_seed),
        .ctx = ctx,
        .prefix_header_len = s1.header_len,
        .joint_bits = s1.joint_bits + s2.joint_bits,
        .pool_bits = pool_p.bits,
    };
    if (nll) |v| {
        // p* reads the prefix, keeps the pool it parsed, and scores the test document with it
        // when the tags agree; otherwise with the test world's own pool (the never reference).
        var parsed: doclex.DocSource = undefined;
        const sc1 = try scoreDoc(base, gpa, cfg.n_shared, bytes[0..N], .intro, null, v[0..N], &parsed);
        defer parsed.deinit();
        if (sc1.header_len != s1.header_len) return error.HeaderMismatch;
        const known: *const Source = if (try parseTag(bytes[N..]) == sc1.tag) &parsed.src else &pool_w.src;
        const sc2 = try scoreDoc(base, gpa, cfg.n_shared, bytes[N..], .later, known, v[N..], null);
        res.prefix_bits = sc1.bits();
        res.test_bits = sc2.bits();
    }
    if (acc) |a| {
        a.addBytes(cls, nll);
        a.windows += 1;
        a.ctx_windows += @intFromBool(ctx);
        a.header_bytes += s1.header_len;
        a.intro_docs += 1;
        a.pool_bits += pool_p.bits;
        a.joint_bits += res.joint_bits;
    }
    return res;
}

// ------------------------------------------------------------------ evaluation streams (Section 3.3)

pub const Schedule = enum {
    /// all documents of world 1, then world 2, ...: forgetting and plasticity
    blocked,
    /// documents of all worlds mixed uniformly (each world's first document is its introduction)
    interleaved,
    /// introductions every `spacing` slots, recurrences after expanding gaps spacing * 2^k
    spaced,
};

pub const default_delays = [_]u32{ 1, 2, 4, 8, 16, 32, 64 };

pub const StreamConfig = struct {
    schedule: Schedule = .interleaved,
    /// Recurring worlds and documents per recurring world (including its introduction).
    worlds: u32 = 64,
    docs_per_world: u32 = 8,
    /// Episodic worlds: introduced once, probed right before the introduction and after each
    /// delay (documents after the introduction). 32 and 4 test documents per world (v0.1 of
    /// the package: 16 and 2) for the paired η, whose effects are a few thousandths of a bit.
    episodic: u32 = 32,
    delays: []const u32 = &default_delays,
    /// Never-introduced control worlds: the Δnever reference and the drift correction.
    controls: u32 = 16,
    /// Held-out test documents per world (never part of the stream).
    tests_per_world: u32 = 4,
    /// Evenly spaced checkpoints (blocked: one at the end of every block instead).
    checkpoints: u32 = 16,
    spacing: u32 = 4,
};

pub const WorldKind = enum(u8) { recurring, episodic, control };
pub const world_kind_names = [_][]const u8{ "recurring", "episodic", "control" };

/// Document index of the first held-out test document of a world.
pub const test_doc_base: u64 = 1 << 32;

pub const StreamDoc = struct {
    world: World,
    world_kind: WorldKind,
    /// Index of the document within its world (0 = introduction).
    k: u64,
    /// Stream index of the world's introduction.
    intro_doc: u64,
    /// Documents since the world's previous document (0 for an introduction).
    gap: u64,
};

pub const EventKind = enum(u8) { checkpoint, delay, pre };

/// Evaluate after the learner has processed stream documents [0, after_doc]. A checkpoint
/// evaluates every probe of the worlds introduced so far and all control probes; a delay event
/// the probes of its episodic world and the controls' never probes; a pre event (right before
/// an episodic world's introduction, `after_doc` = introduction − 1) the same set as a delay
/// event. Pre and delay events give the paired, drift-corrected η: the episodic world's own test
/// documents before and after its introduction, and the change of the controls over that span.
pub const Event = struct {
    after_doc: u64,
    kind: EventKind,
    world: ?World = null,
    delay: u32 = 0,
};

pub const ProbeVariant = enum(u8) {
    /// [stream introduction of w (the same bytes), test(w)]
    ctx,
    /// [introduction of an unrelated filler world, test(w)], w introduced earlier in the stream
    after,
    /// [introduction of a filler world, test(c)], c a control world never introduced
    never,
    /// [the control's own introduction (not in the stream), test(c)]: paired ctx for controls
    ctx_control,
};
pub const probe_variant_names = [_][]const u8{ "ctx", "after", "never", "ctx_control" };

pub const Probe = struct {
    world: World,
    world_kind: WorldKind,
    variant: ProbeVariant,
    test_k: u64,
    prefix_world: World,
    /// Stream index of the world's introduction (stream worlds only).
    intro_doc: ?u64,

    pub fn role(p: Probe) Role {
        return switch (p.variant) {
            .ctx, .ctx_control => .ctx,
            .after => .after,
            .never => .never,
        };
    }
};

pub const Stream = struct {
    docs: []StreamDoc,
    events: []Event,
    probes: []Probe,

    pub fn deinit(self: *Stream, gpa: std.mem.Allocator) void {
        gpa.free(self.docs);
        gpa.free(self.events);
        gpa.free(self.probes);
    }
};

const Slot = struct { time: u64, w: u32, k: u32 };

/// Lay out the stream: recurring worlds by the schedule, episodic introductions inserted at
/// evenly spaced positions (early enough for the largest delay where the stream allows), then
/// the events and the probes.
pub fn buildStream(gpa: std.mem.Allocator, cfg: StreamConfig, data_seed: u64) !Stream {
    if (cfg.worlds == 0 or cfg.docs_per_world == 0) return error.InvalidConfig;
    if (@as(u64, cfg.worlds) + cfg.episodic > set_size or @as(u64, cfg.controls) * (1 + 2 * cfg.tests_per_world) + (@as(u64, cfg.worlds) + cfg.episodic) * cfg.tests_per_world > set_size) return error.TooManyWorlds;
    const K = cfg.worlds;
    const n = cfg.docs_per_world;
    var slots = try gpa.alloc(Slot, K * n);
    defer gpa.free(slots);
    for (0..K) |w| for (0..n) |k| {
        slots[w * n + k] = .{ .time = 0, .w = @intCast(w), .k = @intCast(k) };
    };
    switch (cfg.schedule) {
        .blocked => {},
        .interleaved => {
            // uniform shuffle of all slots; a world's documents keep their order, so its first
            // slot in the stream is its introduction
            var rng = Rng.derive(data_seed, 0x5753_5348_0000_0000, 0);
            rng.shuffle(Slot, slots);
            var next = try gpa.alloc(u32, K);
            defer gpa.free(next);
            @memset(next, 0);
            for (slots) |*s| {
                s.k = next[s.w];
                next[s.w] += 1;
            }
        },
        .spaced => {
            const g: u64 = @max(1, cfg.spacing);
            for (slots) |*s| s.time = s.w * g + g * ((@as(u64, 1) << @intCast(@min(s.k, 40))) - 1);
            std.sort.pdq(Slot, slots, {}, struct {
                fn lt(_: void, a: Slot, b: Slot) bool {
                    if (a.time != b.time) return a.time < b.time;
                    if (a.w != b.w) return a.w < b.w;
                    return a.k < b.k;
                }
            }.lt);
        },
    }

    // episodic introductions, inserted before base position pos_e
    const S0: u64 = slots.len;
    const E: u64 = cfg.episodic;
    var dmax: u64 = 0;
    for (cfg.delays) |d| dmax = @max(dmax, d);
    const span: u64 = if (S0 > dmax) S0 - dmax else S0;
    const S = S0 + E;
    const docs = try gpa.alloc(StreamDoc, S);
    errdefer gpa.free(docs);
    var last = std.AutoHashMap(u64, u64).init(gpa);
    defer last.deinit();
    var intro_of = std.AutoHashMap(u64, u64).init(gpa);
    defer intro_of.deinit();
    {
        var e: u64 = 0;
        var i: u64 = 0;
        for (0..S0 + 1) |b| {
            while (e < E and (2 * e + 1) * span / (2 * E) <= b) : (e += 1) {
                docs[i] = .{ .world = try World.init(.stream, K + e), .world_kind = .episodic, .k = 0, .intro_doc = i, .gap = 0 };
                i += 1;
            }
            if (b == S0) break;
            const s = slots[b];
            const w = try World.init(.stream, s.w);
            docs[i] = .{ .world = w, .world_kind = .recurring, .k = s.k, .intro_doc = 0, .gap = 0 };
            i += 1;
        }
        std.debug.assert(i == S);
    }
    for (docs, 0..) |*d, i| {
        if (d.k == 0) try intro_of.put(d.world.id, i);
        d.intro_doc = intro_of.get(d.world.id) orelse return error.LaterBeforeIntro;
        if (last.get(d.world.id)) |l| d.gap = i - l;
        try last.put(d.world.id, i);
    }

    // events
    var events: std.ArrayList(Event) = .empty;
    errdefer events.deinit(gpa);
    if (cfg.schedule == .blocked) {
        for (docs, 0..) |d, i| {
            const end = i + 1 == S or (d.world_kind == .recurring and d.k + 1 == n);
            if (end) try events.append(gpa, .{ .after_doc = i, .kind = .checkpoint });
        }
    } else {
        const C: u64 = @max(1, cfg.checkpoints);
        for (0..C) |c| try events.append(gpa, .{ .after_doc = (c + 1) * S / C - 1, .kind = .checkpoint });
    }
    for (docs, 0..) |d, i| {
        if (d.world_kind != .episodic) continue;
        // an episodic world introduced by document 0 has no pre event (and no paired η)
        if (i > 0) try events.append(gpa, .{ .after_doc = i - 1, .kind = .pre, .world = d.world });
        for (cfg.delays) |dl| if (i + dl < S) try events.append(gpa, .{ .after_doc = i + dl, .kind = .delay, .world = d.world, .delay = dl });
    }
    std.sort.pdq(Event, events.items, {}, struct {
        fn lt(_: void, a: Event, b: Event) bool {
            if (a.after_doc != b.after_doc) return a.after_doc < b.after_doc;
            return @intFromEnum(a.kind) < @intFromEnum(b.kind);
        }
    }.lt);
    // remove duplicate checkpoints (blocked: an episodic world can end the stream)
    var ev_n: usize = 0;
    for (events.items) |e| {
        if (ev_n > 0 and e.kind == .checkpoint and events.items[ev_n - 1].kind == .checkpoint and events.items[ev_n - 1].after_doc == e.after_doc) continue;
        events.items[ev_n] = e;
        ev_n += 1;
    }
    events.shrinkRetainingCapacity(ev_n);

    // probes: stream worlds in order of introduction, then the controls; each after/never probe
    // gets its own filler world from the control set
    var probes: std.ArrayList(Probe) = .empty;
    errdefer probes.deinit(gpa);
    var filler: u64 = cfg.controls;
    for (docs, 0..) |d, i| {
        if (d.k != 0) continue;
        for (0..cfg.tests_per_world) |j| {
            const tk = test_doc_base + j;
            try probes.append(gpa, .{ .world = d.world, .world_kind = d.world_kind, .variant = .ctx, .test_k = tk, .prefix_world = d.world, .intro_doc = i });
            try probes.append(gpa, .{ .world = d.world, .world_kind = d.world_kind, .variant = .after, .test_k = tk, .prefix_world = try World.init(.control, filler), .intro_doc = i });
            filler += 1;
        }
    }
    for (0..cfg.controls) |c| {
        const w = try World.init(.control, c);
        for (0..cfg.tests_per_world) |j| {
            const tk = test_doc_base + j;
            try probes.append(gpa, .{ .world = w, .world_kind = .control, .variant = .ctx_control, .test_k = tk, .prefix_world = w, .intro_doc = null });
            try probes.append(gpa, .{ .world = w, .world_kind = .control, .variant = .never, .test_k = tk, .prefix_world = try World.init(.control, filler), .intro_doc = null });
            filler += 1;
        }
    }
    return .{ .docs = docs, .events = try events.toOwnedSlice(gpa), .probes = try probes.toOwnedSlice(gpa) };
}

/// Generate stream document `i` (bytes of one document).
pub fn sampleStreamDoc(base: *const Source, gpa: std.mem.Allocator, cfg: Config, data_seed: u64, d: StreamDoc, bytes: []u8, labels: []sampler.Label, cls: []u8) !Sampled {
    var pool = try d.world.samplePool(base, gpa, data_seed, cfg.n_shared);
    defer pool.deinit();
    var rng = d.world.docRng(data_seed, d.k);
    const kind: DocKind = if (d.k == 0) .intro else .later;
    const s = try sampleDoc(&pool, d.world.tag(data_seed), kind, &rng, bytes, labels);
    classify(cfg.n_shared, bytes, labels, s.header_len, if (kind == .intro) .stream_intro else .stream_later, cls);
    return s;
}

/// Exact code lengths of stream document `i` given the whole stream's bytes: p* has read the
/// world's introduction earlier in the stream, and scores a later document with the pool it
/// parsed from there.
pub fn scoreStreamDoc(base: *const Source, gpa: std.mem.Allocator, cfg: Config, stream_bytes: []const u8, docs: []const StreamDoc, i: usize, nll: []f32) !Scored {
    const N = cfg.doc_len;
    const d = docs[i];
    const bytes = stream_bytes[i * N ..][0..N];
    if (d.k == 0) return scoreDoc(base, gpa, cfg.n_shared, bytes, .intro, null, nll, null);
    var intro = try parseIntro(base, gpa, cfg, stream_bytes[d.intro_doc * N ..][0..N]);
    defer intro.doc.deinit();
    if (intro.tag != try parseTag(bytes)) return error.TagMismatch;
    return scoreDoc(base, gpa, cfg.n_shared, bytes, .later, &intro.doc.src, nll, null);
}

const Intro = struct { doc: doclex.DocSource, tag: u32 };

fn parseIntro(base: *const Source, gpa: std.mem.Allocator, cfg: Config, bytes: []const u8) !Intro {
    const tag = try parseTag(bytes);
    const p = try doclex.parseHeaderShared(base, gpa, bytes[tag_len..], null, cfg.n_shared);
    return .{ .doc = p.doc, .tag = tag };
}

/// Generate and score one probe window [prefix, test] (2 * doc_len). The test document is scored
/// with the pool p* holds: the prefix's (ctx), the stream introduction's (after), or the control
/// world's own (never: the reference the model cannot know).
pub fn makeProbe(
    base: *const Source,
    gpa: std.mem.Allocator,
    cfg: Config,
    data_seed: u64,
    p: Probe,
    stream_bytes: []const u8,
    bytes: []u8,
    labels: []sampler.Label,
    nll: []f32,
    cls: []u8,
) !WindowResult {
    const N = cfg.doc_len;
    var pool_w = try p.world.samplePool(base, gpa, data_seed, cfg.n_shared);
    defer pool_w.deinit();
    var pool_f: ?doclex.DocSource = null;
    defer if (pool_f) |*x| x.deinit();
    if (p.prefix_world.id != p.world.id) pool_f = try p.prefix_world.samplePool(base, gpa, data_seed, cfg.n_shared);
    const pool_p: *const doclex.DocSource = if (pool_f) |*x| x else &pool_w;

    var rng1 = p.prefix_world.docRng(data_seed, 0);
    const s1 = try sampleDoc(pool_p, p.prefix_world.tag(data_seed), .intro, &rng1, bytes[0..N], labels[0..N]);
    var rng2 = p.world.docRng(data_seed, p.test_k);
    const s2 = try sampleDoc(&pool_w, p.world.tag(data_seed), .later, &rng2, bytes[N..], labels[N..]);
    classify(cfg.n_shared, bytes[0..N], labels[0..N], s1.header_len, .prefix, cls[0..N]);
    classify(cfg.n_shared, bytes[N..], labels[N..], 0, p.role(), cls[N..]);
    if (p.variant == .ctx) {
        // the prefix is the stream's introduction, byte for byte
        const i = p.intro_doc orelse return error.MissingIntro;
        if (!std.mem.eql(u8, bytes[0..N], stream_bytes[i * N ..][0..N])) return error.IntroMismatch;
    }

    var parsed: doclex.DocSource = undefined;
    const sc1 = try scoreDoc(base, gpa, cfg.n_shared, bytes[0..N], .intro, null, nll[0..N], &parsed);
    defer parsed.deinit();
    var intro: ?Intro = null;
    defer if (intro) |*x| x.doc.deinit();
    const known: *const Source = switch (p.variant) {
        .ctx, .ctx_control => &parsed.src,
        .after => blk: {
            intro = try parseIntro(base, gpa, cfg, stream_bytes[p.intro_doc.? * N ..][0..N]);
            if (intro.?.tag != p.world.tag(data_seed)) return error.TagMismatch;
            break :blk &intro.?.doc.src;
        },
        .never => &pool_w.src,
    };
    if ((p.variant == .ctx or p.variant == .ctx_control) and sc1.tag != p.world.tag(data_seed)) return error.TagMismatch;
    const sc2 = try scoreDoc(base, gpa, cfg.n_shared, bytes[N..], .later, known, nll[N..], null);
    return .{
        .prefix_tag = sc1.tag,
        .test_tag = sc2.tag,
        .ctx = p.prefix_world.id == p.world.id,
        .prefix_header_len = s1.header_len,
        .prefix_bits = sc1.bits(),
        .test_bits = sc2.bits(),
        .joint_bits = s1.joint_bits + s2.joint_bits,
        .pool_bits = pool_p.bits,
    };
}

// ------------------------------------------------------------------ tests

const testing = std.testing;

test "worldstream schedules: introductions first, every slot once, events and probes" {
    const gpa = testing.allocator;
    for ([_]Schedule{ .blocked, .interleaved, .spaced }) |sch| {
        const cfg: StreamConfig = .{ .schedule = sch, .worlds = 6, .docs_per_world = 4, .episodic = 3, .controls = 2, .tests_per_world = 2, .checkpoints = 4, .delays = &.{ 1, 4, 100 } };
        var s = try buildStream(gpa, cfg, 7);
        defer s.deinit(gpa);
        try testing.expectEqual(@as(usize, 6 * 4 + 3), s.docs.len);
        var count: [9]u32 = @splat(0);
        for (s.docs, 0..) |d, i| {
            const w = d.world.id - @as(u64, @intFromEnum(WorldSet.stream)) * set_size;
            try testing.expectEqual(count[w], d.k); // documents of a world in order, introduction first
            count[w] += 1;
            try testing.expect(d.intro_doc <= i);
            try testing.expectEqual(d.world.id, s.docs[d.intro_doc].world.id);
            try testing.expectEqual(@as(u64, 0), s.docs[d.intro_doc].k);
            try testing.expectEqual(d.world_kind == .episodic, w >= 6);
        }
        for (count[0..6]) |c| try testing.expectEqual(@as(u32, 4), c);
        for (count[6..9]) |c| try testing.expectEqual(@as(u32, 1), c);
        if (sch == .blocked) for (1..s.docs.len) |i| {
            const a = s.docs[i - 1];
            const b = s.docs[i];
            if (a.world_kind == .recurring and b.world_kind == .recurring and a.world.id != b.world.id) try testing.expect(a.k == 3 and b.k == 0);
        };
        // delay 100 never fits; delays 1 and 4 fit for every episodic world
        var delays: u32 = 0;
        var pres: u32 = 0;
        for (s.events, 0..) |e, i| {
            if (i > 0) try testing.expect(s.events[i - 1].after_doc <= e.after_doc);
            try testing.expect(e.after_doc < s.docs.len);
            if (e.kind == .delay) {
                delays += 1;
                try testing.expect(e.delay != 100);
                try testing.expectEqual(e.after_doc - e.delay, s.docs[e.after_doc - e.delay].intro_doc);
            }
            if (e.kind == .pre) {
                // right before the episodic world's introduction
                pres += 1;
                const d = s.docs[e.after_doc + 1];
                try testing.expect(d.world_kind == .episodic and d.k == 0 and d.world.id == e.world.?.id);
            }
        }
        try testing.expectEqual(@as(u32, 6), delays);
        try testing.expectEqual(@as(u32, 3), pres);
        try testing.expectEqual(s.docs.len - 1, s.events[s.events.len - 1].after_doc);
        // probes: 2 per test document, stream worlds and controls
        try testing.expectEqual(@as(usize, (9 + 2) * 2 * 2), s.probes.len);
    }
}

test "worldstream G4: share of the first-occurrence headroom used in context" {
    // the first meta run on ws-doclex-s0: first 0.3687 / 0.4822, recur (ctx) 0.3681
    const g = G4.of(0.3687, 0.4822, 0.3681);
    try testing.expectApproxEqAbs(@as(f64, 0.1135), g.gain, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.1141), g.headroom, 1e-9);
    try testing.expect(g.met);
    // a model that ignores the introduction: no gain
    try testing.expect(!G4.of(0.48, 0.48, 0.37).met);
    // most of the headroom, but too small an effect
    try testing.expect(!G4.of(0.40, 0.44, 0.39).met);
    // no headroom: share undefined, not met
    try testing.expect(!G4.of(0.40, 0.38, 0.39).met);
}

test "worldstream stream: exact scoring from the stream's introductions; probes" {
    const gpa = testing.allocator;
    var base = try Source.build(gpa, .doclex, 1);
    defer base.deinit();
    const cfg: Config = .{ .n_shared = 6, .doc_len = 1024 };
    const scfg: StreamConfig = .{ .schedule = .interleaved, .worlds = 3, .docs_per_world = 3, .episodic = 1, .controls = 1, .tests_per_world = 1, .checkpoints = 2 };
    var s = try buildStream(gpa, scfg, 4);
    defer s.deinit(gpa);
    const N = cfg.doc_len;
    const S = s.docs.len;
    const bytes = try gpa.alloc(u8, S * N);
    defer gpa.free(bytes);
    const labels = try gpa.alloc(sampler.Label, S * N);
    defer gpa.free(labels);
    const nll = try gpa.alloc(f32, S * N);
    defer gpa.free(nll);
    const cls = try gpa.alloc(u8, S * N);
    defer gpa.free(cls);
    var joint: [16]f64 = undefined;
    for (s.docs, 0..) |d, i| joint[i] = (try sampleStreamDoc(&base, gpa, cfg, 4, d, bytes[i * N ..][0..N], labels[i * N ..][0..N], cls[i * N ..][0..N])).joint_bits;
    for (s.docs, 0..) |d, i| {
        const sc = try scoreStreamDoc(&base, gpa, cfg, bytes, s.docs, i, nll[i * N ..][0..N]);
        // the same as scoring with the generator's pool
        var pool = try d.world.samplePool(&base, gpa, 4, cfg.n_shared);
        defer pool.deinit();
        const ref = try scoreDoc(&base, gpa, cfg.n_shared, bytes[i * N ..][0..N], if (d.k == 0) .intro else .later, if (d.k == 0) null else &pool.src, null, null);
        try testing.expectApproxEqRel(ref.bits(), sc.bits(), 1e-12);
        var sum: f64 = 0;
        for (nll[i * N ..][0..N]) |x| sum += x;
        try testing.expectApproxEqRel(sc.bits(), sum, 1e-5);
        try testing.expect(joint[i] >= sc.bits() - 1e-6); // joint >= marginal code length
        const role: Role = if (d.k == 0) .stream_intro else .stream_later;
        try testing.expectEqual(@as(u8, @intFromEnum(role)), cls[i * N] >> 4);
    }
    var pb: [2048]u8 = undefined;
    var pl: [2048]sampler.Label = undefined;
    var pn: [2048]f32 = undefined;
    var pc: [2048]u8 = undefined;
    var test_bits: [4]f64 = undefined;
    for (s.probes, 0..) |p, j| {
        const r = try makeProbe(&base, gpa, cfg, 4, p, bytes, &pb, &pl, &pn, &pc);
        try testing.expectEqual(@as(u8, @intFromEnum(p.role())), pc[N] >> 4);
        // ctx and after probes of a world share the test document and its exact bits
        test_bits[j % 2] = r.test_bits;
        if (j % 2 == 1) try testing.expectApproxEqRel(test_bits[0], test_bits[1], 1e-12);
    }
}


test "worldstream tags: format, round trip, distinct within a set range" {
    var buf: [tag_len]u8 = undefined;
    var seen = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen.deinit();
    for ([_]WorldSet{ .train, .val, .stream }) |set| for (0..2000) |i| {
        const w = try World.init(set, i * 97);
        const tg = w.tag(5);
        writeTag(tg, &buf, null);
        try testing.expectEqual(tg, try parseTag(&buf));
        try testing.expect(!(try seen.getOrPut(tg)).found_existing);
    };
    try testing.expectError(error.TooManyWorlds, World.init(.train, set_size));
    writeTag(42, &buf, null);
    try testing.expectEqualStrings("#000042\n", &buf);
}

test "worldstream window: exact bits = pool bits + forward bodies, classes, paired val windows" {
    const gpa = testing.allocator;
    var base = try Source.build(gpa, .doclex, 1);
    defer base.deinit();
    const cfg: Config = .{ .n_shared = 12, .doc_len = 1024 };
    try cfg.validate(base.cfg);
    var bytes: [2][2048]u8 = undefined;
    var labels: [2][2048]sampler.Label = undefined;
    var nll: [2][2048]f32 = undefined;
    var cls: [2][2048]u8 = undefined;
    for (0..3) |j| {
        var res: [2]WindowResult = undefined;
        for (0..2) |k| {
            const spec = try windowSpec(.val, true, 3, 2 * j + k, 0.5);
            try testing.expectEqual(k == 0, spec.ctx());
            res[k] = try makeWindow(&base, gpa, cfg, 3, spec, &bytes[k], &labels[k], &nll[k], &cls[k], null);
            // tags are masked, shared header bytes are free
            for (0..2) |d| for (nll[k][d * 1024 ..][0..tag_len]) |x| try testing.expectEqual(@as(f32, 0), x);
            var s: f64 = 0;
            for (nll[k], cls[k]) |x, c| {
                s += x;
                if (c & 15 == @intFromEnum(Class.header_known)) try testing.expectEqual(@as(f32, 0), x);
                if (c & 15 == @intFromEnum(Class.tag)) try testing.expectEqual(@as(f32, 0), x);
            }
            try testing.expectApproxEqRel(res[k].prefix_bits + res[k].test_bits, s, 1e-5);
            // the prefix header's exact bits are the pool's choice bits
            var hb: f64 = 0;
            for (nll[k][tag_len..][0..res[k].prefix_header_len]) |x| hb += x;
            try testing.expectApproxEqRel(res[k].pool_bits, hb, 1e-5);
        }
        // the pair shares the test document, and its exact bits (same pool, same bytes)
        try testing.expectEqualSlices(u8, bytes[0][1024..], bytes[1][1024..]);
        try testing.expectEqual(res[0].test_tag, res[1].test_tag);
        try testing.expect(res[0].prefix_tag == res[0].test_tag and res[1].prefix_tag != res[1].test_tag);
        try testing.expectApproxEqRel(res[0].test_bits, res[1].test_bits, 1e-12);
        try testing.expectEqualSlices(f32, nll[0][1024..], nll[1][1024..]);
        for (cls[0][1024..], cls[1][1024..]) |a, b| {
            try testing.expectEqual(a & 15, b & 15);
            try testing.expectEqual(@as(u8, @intFromEnum(Role.ctx)), a >> 4);
            try testing.expectEqual(@as(u8, @intFromEnum(Role.never)), b >> 4);
        }
        // body classes: shared ids only in body_shared, first occurrences precede recurrences
        var first: [48]bool = @splat(false);
        for (1024 + tag_len..2048) |t| {
            const m = labels[0][t].motif;
            const c: Class = @enumFromInt(cls[0][t] & 15);
            if (m < cfg.n_shared) try testing.expectEqual(Class.body_shared, c) else if (c == .body_first) {
                first[m] = true;
            } else {
                try testing.expectEqual(Class.body_recur, c);
                try testing.expect(first[m]);
            }
        }
    }
}

test "worldstream window: brute force over all pools of the tiny source (with and without shared spellings)" {
    // P(window) for a ctx window marginalises the world's pool: the header selects one pool,
    // and both bodies are generated from it. Every header (pool) is enumerated to check that
    // exactly one matches; the probability uses the sampler's pool bits and brute-force body
    // probabilities, independently of the parser's code lengths and the forward pass.
    const gpa = testing.allocator;
    var base = try Source.build(gpa, .tiny_doclex, 2);
    defer base.deinit();
    for ([_]u32{ 0, 1 }) |n_shared| {
        var headers: std.ArrayList([]u8) = .empty;
        defer {
            for (headers.items) |h| gpa.free(h);
            headers.deinit(gpa);
        }
        var prefix: std.ArrayList(u8) = .empty;
        defer prefix.deinit(gpa);
        var total: f64 = 0;
        try doclex.enumerate(&base, gpa, &prefix, 0, &total, n_shared, &headers);
        try testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);

        var checked: usize = 0;
        var i: u64 = 0;
        while (checked < 6) : (i += 1) {
            try testing.expect(i < 500);
            const spec = try windowSpec(.val, true, 11, 2 * i, 0.5); // ctx windows
            var pool = try spec.test_world.samplePool(&base, gpa, 11, n_shared);
            defer pool.deinit();
            var hbuf: [64]u8 = undefined;
            const H = doclex.writeHeader(&pool.src, &hbuf, null) catch continue;
            const N = tag_len + H + 4; // 4 body bytes in the introduction
            const cfg: Config = .{ .n_shared = n_shared, .doc_len = N };
            var bytes: [128]u8 = undefined;
            var labels: [128]sampler.Label = undefined;
            var nll: [128]f32 = undefined;
            var cls: [128]u8 = undefined;
            _ = try makeWindow(&base, gpa, cfg, 11, spec, bytes[0 .. 2 * N], labels[0 .. 2 * N], nll[0 .. 2 * N], cls[0 .. 2 * N], null);
            const hdr = bytes[tag_len..][0..H];
            const body1 = bytes[tag_len + H .. N];
            // brute force is exponential in the body length: a prefix of the test body (the
            // forward code lengths are causal, so their partial sum is the prefix's code length)
            const k = @min(6, N - tag_len);
            const body2 = bytes[N + tag_len ..][0..k];
            // the header identifies the pool: exactly one enumerated header matches
            var matches: usize = 0;
            for (headers.items) |h| matches += @intFromBool(std.mem.eql(u8, h, hdr));
            try testing.expectEqual(@as(usize, 1), matches);
            // sampler-side pool bits and brute-force bodies with the sampled pool
            const p = std.math.exp2(-pool.bits) * forward.bruteForceProb(&pool.src, body1) * forward.bruteForceProb(&pool.src, body2);
            var s: f64 = 0;
            for (nll[0 .. N + tag_len + k]) |x| s += x;
            try testing.expectApproxEqRel(-@log2(p), s, 1e-5);
            checked += 1;
        }
    }
}
