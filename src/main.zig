//! ahlm-bench: command-line entry point for AHLM synthetic benchmarks (M2), byte-model
//! baselines / HPGM (M3–M4), and 3-timescale CLS continual learning & recall (N2–N20).

const std = @import("std");
const Io = std.Io;
const perf = @import("core/perf.zig");
const parallel = @import("core/parallel.zig");
const Rng = @import("core/rng.zig").Rng;
const source = @import("synth/source.zig");
const doclex = @import("synth/doclex.zig");
const sampler = @import("synth/sampler.zig");
const forward = @import("synth/forward.zig");
const bench = @import("synth/bench.zig");
const wsbench = @import("synth/wsbench.zig");
const worldstream = @import("synth/worldstream.zig");
const train = @import("model/train.zig");
const window = @import("synth/window.zig");
const chunks = @import("model/chunks.zig");
const lagoracle = @import("synth/lagoracle.zig");
const segments = @import("model/segments.zig");
const generate = @import("model/generate.zig");
const gradbias = @import("model/gradbias.zig");
const entropy = @import("model/entropy.zig");
const online = @import("model/online.zig");
const recall = @import("model/recall.zig");
const episodic = @import("model/episodic.zig");
const keyer = @import("model/keyer.zig");
const controller = @import("model/controller.zig");

const usage =
    \\usage: ahlm-bench <command> [options]
    \\
    \\commands:
    \\  gen      generate the benchmark package (train/val/test + exact likelihoods)
    \\  wsgen    generate a WorldStream package (persistent learning, L0): window splits of two
    \\           documents [introduction, later document] with exact code lengths and byte classes
    \\           options: --preset doclex  --doc-len N (per document, default 2048)  --shared F
    \\           (fraction of motif ids with a shared spelling, default 0)  --ctx-prob X (train
    \\           windows whose prefix introduces the test world, default 0.5)  --train-docs /
    \\           --val-docs / --test-docs N (windows; val and test are ctx/never pairs)
    \\           --score-train  --out DIR (default data/ws-<preset>-s<n_shared>)
    \\           evaluation streams (Section 3.3), the same worlds in every schedule:
    \\           --schedule blocked,interleaved,spaced  --worlds K (recurring, 64)
    \\           --docs-per-world N (8)  --episodic E (introduced once, 32)  --delays LIST
    \\           (1,2,4,8,16,32,64)  --controls C (never introduced, 16)  --tests-per-world P (4)
    \\           --checkpoints C (16)  --spacing S (spaced schedule, 4)
    \\  sample   print a few documents with their true segmentation
    \\  score    exact -log2 p of a byte file under the source (e.g. model samples)
    \\  perf     throughput microbenchmark of sampler and forward algorithm
    \\  presets  list the source presets with their main parameters
    \\  train    train a byte Transformer baseline on a benchmark package (GPU)
    \\  online   online learning on a WorldStream evaluation stream (GPU): --run META (flat or B-det run
    \\           trained on the package)  --schedule S (interleaved)  --method frozen|ogd|replay|retrieve|fastmem|consolidate
    \\           --lr X (1e-4)  --wd X (0)  --steps-per-doc N (1)  --warmup-docs N (linear lr
    \\           warm-up over the first N updates, 0)  --replay-docs N (64; replay: reservoir,
    \\           retrieve: buffer of raw documents)  --replay-batch N (1)
    \\           --retrieve-policy fifo|intros (the last documents, or the introductions of the
    \\           most recently used worlds)
    \\           --train-context previous|same-world|mixed (first half of the training window: the
    \\           previous stream document, the same world's previous document, or per document
    \\           the same world with probability --ctx-prob, 0.5)  --data DIR (stream package,
    \\           default the meta run's; another data seed gives tuning worlds)
    \\           N5–N20 consolidation (--method consolidate, 3-timescale CLS replay, stiffness & EpisodicStore):
    \\           --consolidate-every C (8)  --consolidate-on-intro  --consolidate-steps K (4)
    \\           --replay-seqs R (8)  --replay-len L (512)  --replay-temp T (1.0)
    \\           --replay-mode gen|gen-cur|cur|dream|dream-cur (gen)  --cue-bytes N (8)
    \\           --dream-cfg X (0.0)  --dream-ref slow|init|mix (slow)  --dream-refresh N (1)  --replay-no-sep
    \\           --distill-alpha A (0.0: pure KL, 1.0: pure CE)  --distill-temp T (1.0)
    \\           --kl-thresh X (0.0)  --surp-thresh X (0.0)  --cur-title-cue
    \\           --consolidate-scope all|upper|upper-ffn|main-ffn|main-moe|addon-only (all; FastMem always frozen)
    \\           --release-mode none|uniform|selective|selective-cur (none)  --release-decay G (0.5)
    \\           --consolidate-min-docs M (1)  --anchor-wd L (0.0)  --anchor-clip D (0.0)  --sparse-adamw
    \\           --anchor-seqs A (0: θ_0 anchor seqs/step)  --anchor-weight W (1.0)  --anchor-refresh N (0: static)
    \\           --self-anchor-frac F (0.0: contrastive REM anchor fraction)  --self-anchor-cfg X (1.5)
    \\           --expert-stiff S (0.0: EWC-lite SlowMoE stiffness)  --expert-stiff-thresh T (0.0)
    \\           --expert-stiff-power P (2.0)  --lower-anchor-wd L (0.0)
    \\           --replay-recent N (0: auto R/2)  --cur-per-step  --cur-slices N (1)  --save-final
    \\           --epi-cap N (0: off)  --epi-bytes B (256)  --epi-policy intros|fifo (intros)
    \\           --epi-key tag|content|tag_or_content|embed|sem_lex|ent_sem (tag)  --epi-gate-fm
    \\           --epi-moe-scale X (1.0)  --epi-delta-alpha X (1.0)  --epi-copy-anchor
    \\           --revision-unstiff X (0.0)  --revision-unlearn X (0.0)  --bridge-consolidate  --sleep-rationale
    \\           --auto-contradict  --auto-contradict-ignore-tag  --auto-contradict-div X (0.20)  --auto-contradict-surp X (1.5)
    \\           --auto-plasticity  --auto-kl-target X (0.004)  --auto-lr-min X (0.25)  --auto-lr-max X (1.5)
    \\           --mem-ctrl PATH  --ctrl-dump PATH
    \\           --addon-experts M (0: off)  --addon-rank R (64)  --addon-nov-thresh T (0.45)  --addon-dynamic  --addon-merge-sim S (0.55)  --addon-recycle-max N (2)
    \\           --chunk-utf8-adapt  --chunk-utf8-lr X (0.004)  --chunk-utf8-ratio-weight X (0.03)
    \\           --addon-gate-lo L (0.35)  --addon-gate-hi H (0.60)  --addon-clip C (0.05)  --addon-lr-scale S (4.0)
    \\           --addon-no-center  --addon-zscore  --addon-id-norm X (0.0)  --addon-route-id-norm X (-1: inherit)
    \\           --addon-sig-power P (0.0)  --addon-claim-bpb B (0.0)  --addon-fork-bpb B (0.0)  --addon-slot-stiff X (0.0)
    \\           --router-adapt  --router-free-reg X (0.0)  --router-lr-scale X (0.5)  --router-clip X (0.0)
    \\           --out NAME (default META-S-METHOD)
    \\  recall   7-regime generative recall, Task D & belief-revision evaluator (N17–N24, GPU):
    \\           --run ONLINE_RUN  [--params FILE]  [--out NAME (recall)]  [--cue-bytes N (48)]
    \\           [--gen-bytes N (192)]  [--temp T (0.0: greedy)]  [--samples N (1)]  [--eval-data DIR]
    \\           [--epi-cap N]  [--epi-bytes B (256)]  [--epi-policy intros|fifo]
    \\           [--epi-key tag|content|tag_or_content|embed|sem_lex|ent_sem|mv_sem|mv_embed]  [--epi-keyer PATH]  [--epi-mv-keyer PATH]
    \\           [--epi-embed-thresh X]  [--epi-ent-thresh X (1.75)]  [--epi-ent-cos X (0.35)]
    \\           [--epi-mv-k K (0: off, e.g. 8)]  [--epi-mv-thresh X (0.55)]  [--epi-mv-margin X (0.03)]  [--epi-z-fusion]  [--epi-z-admit X (0.0)]  [--epi-hops K (1..4)]  [--epi-hops-adaptive]
    \\           [--epi-task-b-tagfree]  [--epi-moe-scale X (1.0)]  [--epi-delta-alpha X (1.0)]  [--task-d-only]  [--seed S]
    \\           [--self-recall-bytes N (0: off)]  [--self-recall-mode prose|rationale (prose)]  [--self-recall-min-lift X (0.0)]
    \\           [--mem-ctrl PATH]  [--ctrl-dump PATH]  [--ctrl-admit-thresh X]  [--ctrl-hop-thresh X]
    \\  ctrl-train   train N43 unified 4-head MemController on dumped traces (CPU, ~1-3s):
    \\           --traces PATH[,PATH...]  --out DIR  [--steps N (1200)]  [--lr X (3e-3)]  [--wd X (1e-2)]
    \\           [--ctrl-fp-weight X (1.5)]  [--target-fp X (0.08)]  [--seed S (1)]
    \\  keyer-train  train N21/N22/N32/N35 lightweight contrastive InfoNCE semantic keyer on frozen B-det embeddings:
    \\           --run META  [--params FILE]  --data DIR[,DIR...]  --out DIR  [--schedule S (blocked)]
    \\           [--embed-mode lo|hi|lo_hi (lo_hi)]  [--keyer-chunks K (0: doc-mean, >0: MaxSim chunks)]  [--keyer-no-qa-views]  [--keyer-strip-templates]
    \\           [--keyer-hid N (256)]  [--keyer-out N (128)]
    \\           [--keyer-dropout X (0.15)]  [--steps N (1500)]  [--batch N (128)]
    \\           [--lr X (1e-3)]  [--wd X (1e-2)]  [--keyer-tau X (0.07)]  [--target-fp X (0.03)]
    \\  runs     table of all training runs in runs/ (val BPB vs. context, size, FLOPs)
    \\  bpbw     exact BPB(W) of the source for context-limited predictors (val docs)
    \\           options: --contexts 1,4,16,64,256,1024  --docs N (default 64)  --stride S (score every S-th byte, default 1)  --out DIR
    \\  lagoracle  fixed-lag oracle boundary F1: P(end at j | b_0..b_j+k), the causal upper bound
    \\           options: --lags 0,1,2,3,4,8,16,64  --docs N (default 64)  --stride S (default 16)  --out DIR
    \\  chunks   B-det run: learned chunk boundaries vs. true syllable/motif/regime ends (GPU)
    \\           options: --run NAME  --batch N; writes runs/NAME/chunks.json
    \\  segments HPGM run: learned segment ends (posterior and prior hazard) vs. true ends (GPU)
    \\           options: --run NAME  --batch N; writes runs/NAME/segments.json
    \\  ends     HPGM run: thresholded posterior ends on train and val -> runs/OUT/{train,val}.ends
    \\           (self-training: `train --ends-from OUT`); options: --run NAME --out OUT --batch N
    \\  iwae     HPGM run: importance-weighted bounds BPB_IWAE(K) on val (GPU)
    \\           options: --run NAME  --samples 1,16,128 (each must divide the largest)  --docs N  --doc-len L
    \\  probe    HPGM run: latent ablation Delta_1^z (posterior vs prior-sample / prior-mean / zero z)
    \\           options: --run NAME  --docs N  --batch N
    \\  generate unconditional autoregressive samples from a trained run (flat, B-det, or HPGM prior)
    \\           options: --run NAME  --docs N (default 16)  --doc-len L (default 512)  --batch N  --seed S  --out FILE
    \\  gradbias HPGM run: straight-through boundary gradient vs. finite differences of the bound
    \\           options: --run NAME  --params FILE (in runs/NAME, default params.bin)
    \\                    --samples K (default 64)  --tau X (default 0.7)
    \\  entropy  flat run: segment ends where the predictive entropy of the next byte is high (M4
    \\           warm start); scores rules on val vs. true ends, writes runs/NAME/val.{entropy,surprisal}.f32
    \\           options: --run NAME  [--rule abs|rise --rate R: also write runs/NAME/{train,val}.ends]
    \\  eval     re-evaluate a trained flat run on val with another window (how far back does it look?)
    \\           options: --run NAME  --context W (total, split over layers) | --layer-window W (each layer)
    \\  help     show this text
    \\
    \\common options:
    \\  --preset NAME       source preset, see `presets`         (default: ambiguous)
    \\  --set K=V[,K=V]     override numeric source parameters of the preset
    \\                      (e.g. --set n_topics=8,topic_switch_prob=0.02); recorded in source.json
    \\  --model-seed N      seed of the source definition        (default: 1)
    \\  --data-seed N       seed of the sampled documents        (default: 1)
    \\  --doc-len N         bytes per document                   (default: 4096)
    \\  --threads N         worker threads                       (default: all CPUs)
    \\
    \\gen options:
    \\  --out DIR           output directory                     (default: data/synth-<preset>)
    \\  --train-docs N      (default: 2048)   --val-docs N (default: 256)   --test-docs N (default: 256)
    \\  --score-train       also run the exact forward algorithm on the training split
    \\  --no-posterior      skip the exact posterior boundary marginals (<split>.post)
    \\
    \\sample options:      --docs N (default: 3), --doc-len defaults to 400 here
    \\score options:       --bytes FILE (required); the file is split into --doc-len chunks
    \\perf options:        --docs N (default: 64)
    \\
    \\train options:
    \\  --data DIR          benchmark package                    (default: data/synth-ambiguous)
    \\  --run NAME          output in runs/NAME                  (default: e1)
    \\  --d-model N --layers N --heads N --d-ff N                (default: 256 4 8 1024)
    \\  --context W         prediction may only use the last W bytes (default: unlimited)
    \\  --batch N           documents per step                   (default: 4)
    \\  --grad-accum N      gradient accumulation micro-steps    (default: 1)
    \\  --steps N --warmup N --lr X --wd X --clip X               (default: 2000 100 1e-3 0.1 1.0)
    \\  --eval-every N --log-every N --seed N                    (default: 250 25 1)
    \\  --no-tf32           strict f32 GEMMs and attention (disables TF32 and FP16 tensor cores)
    \\  --fp16              force FP16-input / FP32-accum tensor cores on sm_75+ (default on T4)
    \\  --save-every N      also write runs/NAME/params_step<N>.bin every N steps
    \\  --ckpt-every N      write the resumable checkpoint runs/NAME/ckpt.bin every N steps
    \\                      (weights, AdamW state, step; default 1000, 0 = off; deleted at the end)
    \\  --resume            continue from runs/NAME/ckpt.bin if it exists (same options required)
    \\  --init-from FILE    warm-start model weights from an existing params.bin / best_params.bin (SFT)
    \\  --arch flat|bdet|hpgm  E1 flat Transformer (default), E2 B-det (learned chunking) or
    \\                      M4 HPGM with one latent level (B-res)
    \\  B-det: --enc-layers N --main-layers N --dec-layers N     (default: 1 2 1)
    \\         --window W (encoder/decoder attention window, default 31) --n-max N (default 16)
    \\         --target-ratio R (bytes per chunk, default 4) --ratio-weight X (default 0.03)
    \\         Level-2 recursive hierarchy (optional, L=2 when --enc2-layers > 0 and --dec2-layers > 0):
    \\         --enc2-layers N --dec2-layers N (default: 0 0) --mid-window W (L1-chunk window, default 31) --dec2-window W (0: inherit --mid-window)
    \\         --n-max2 N (max L1 chunks per L2 chunk, default 16) --target-ratio2 R (4) --ratio-weight2 X (0.03)
    \\  Auxiliary latent prediction (Architecture A, flat and B-det; auxpred.zig):
    \\         --aux-horizons LIST (e.g. 1,2,4: rows ahead; B-det rows are chunks, flat rows
    \\           patches of --aux-stride bytes, default 4) --aux-weight X (weight of the loss)
    \\         --aux-probe (C: heads trained as probes, no gradient into the model)
    \\  FastMem (N4 persistent associative memory, flat and B-det; fastmem.zig):
    \\         --mem-heads N (0 = off; dense heads or routed banks) --mem-dk N (32) --mem-dv N (16)
    \\         --mem-topk R (0 = dense, 1..4 = sparse top-r routed) --mem-f32 / --mem-int8 (state bits, def 16)
    \\         --mem-decay (enable learned decay gamma in (0.5, 1)) --mem-bal X (0.01)
    \\         --mem-bal-ema X (EMA decay for routed bank usage, default 0.01)
    \\         --mem-write-l1 X (L1 sparsity penalty on write gate beta, default 0)
    \\         --mem-wl1-warmup F (hold write_l1=0 for first F of training, ramp over +0.40, def 0)
    \\         --mem-soft-norm (readout soft-RMSNorm eps=1.0: fixes M=0 jump & write_l1 scale-cheating)
    \\         --mem-layer N (insert after layer N, 0 = L/2) --mem-bb X (write-gate bias init, -2.0)
    \\         --mem-reset N (WorldStream mini-stream reset docs, default 96; 2 = Rung-1 pairs)
    \\         --mem-reset-sched LIST (curriculum of reset horizons, e.g. 2,4,8,16,32,96)
    \\  SlowMoE (N7–N20 sparse routed slow FFN experts in B-det main_hi; slowmoe.zig):
    \\         --moe-experts E (0 = off; e.g. 32, 64, 128, 256)  --moe-topk K (2)  --moe-dff D (192)
    \\         --moe-bal X (0.01)  --moe-bal-ema X (0.01)  --moe-topic-ema L (0 = local only; e.g. 0.02)
    \\         --moe-topic-only (disable local routing term)
    \\  HPGM:  --enc-layers --main-layers --dec-layers --window --n-max as for B-det, and
    \\         --post-layers N (posterior encoder, default 1) --post-window W (default: --window)
    \\         --d-z N (latent dimension, 32) --d-hazard N (hazard MLP width, 256)
    \\         --lookahead K (boundary posterior lookahead, 1) --z-lookahead K (latent posterior, 8)
    \\         --kl-warmup F (fraction of steps, 0.1) --free-bits X (nats per segment in warm-up, 0)
    \\         --free-bits-end X (persistent minimum-rate floor after kl-warmup, default 0)
    \\         --z-cat (discrete categorical segment latent of size --d-z via Gumbel-Softmax ST)  --z-cat-bal W (marginal codebook balance, 0)
    \\         --tau-start X --tau-end X (Concrete temperature, 1.0 -> 0.3) --beta-m X (1) --beta-z X (1)
    \\         --boundary-warmup F (fraction of steps over which beta_m rises from 0, default 0)
    \\         --boundary-freeze F (warm start: posterior boundaries frozen for this fraction, 0)
    \\         --strict (B-strict: the main network sees the past only through the latents)
    \\         --pool-main (v0.2 Section 2.5: segment-pooled encoder summary into the main network)
    \\         --pool-gate (B-det N45b: learned per-channel sigmoid gate blending pooled summary and boundary state)
    \\         --l1-cls (B-det N47b: place FastMem+SlowMoE at L1 dec2 while keeping L2 global attention in main)
    \\         --l2-route-k K (B-det N48: L2-routed top-K L1 sparse global attention in dec2, 0..32, default 0)
    \\         --l2-route-l1 (B-det N48b: per-head per-L1-query compressed-key routing in dec2, zero L2 lag)
    \\         --pool-z (v0.2 Eq. 7 & Section 3.2: segment-pooled q(z) with sampled boundary log-ratio)
    \\         --dec-window W (decoder window, default: --window)
    \\         --no-dec-bytes (decoder input without byte content: bytes of a segment are
    \\           predicted from its latent, context and position only)
    \\         --dec-segment W (segment-masked decoder: current segment plus W earlier positions)
    \\         --oracle-level L (diagnostic: posterior boundaries = true ends of level L, 1-3)
    \\         --sf-horizon H (boundary gradient: score function with an H-byte reward; 0 = ST)  --sf-no-fb-tax (exclude free-bits floor slack from SF reward)
    \\         --oracle-until F (oracle for this fraction of steps while q imitates it, then free)
    \\         --ends-from RUN (like --oracle-level, but the ends of runs/RUN/{train,val}.ends,
    \\           e.g. from `entropy`: unsupervised warm start with --oracle-until F)
    \\         --release-over R (with --oracle-until F: move q from the oracle to its own logits
    \\           linearly over the fraction R of the steps after F, instead of at once)
    \\         --target-rate R (segment ends per byte, signed rate constraint, 0 = off) --rate-lr X (0.02) --rate-weight W (N47b smooth quadratic penalty, 0 = off)
    \\
;

const Args = struct {
    command: []const u8 = "help",
    preset: []const u8 = "ambiguous",
    set: ?[]const u8 = null,
    model_seed: u64 = 1,
    data_seed: u64 = 1,
    doc_len: ?usize = null,
    threads: usize = 0,
    out: ?[]const u8 = null,
    train_docs: usize = 2048,
    val_docs: usize = 256,
    test_docs: usize = 256,
    score_train: bool = false,
    posterior: bool = true,
    docs: ?usize = null,
    bytes_path: ?[]const u8 = null,
    // train
    data: []const u8 = "data/synth-ambiguous",
    data_given: bool = false,
    run: []const u8 = "e1",
    d_model: u32 = 256,
    layers: u32 = 4,
    heads: u32 = 8,
    d_ff: u32 = 1024,
    context: ?u32 = null,
    layer_window: ?u32 = null,
    batch: usize = 4,
    grad_accum: usize = 1,
    steps: usize = 2000,
    warmup: usize = 100,
    lr: f32 = 1e-3,
    wd: f32 = 0.1,
    clip: f32 = 1.0,
    eval_every: usize = 250,
    log_every: usize = 25,
    seed: u64 = 1,
    tf32: bool = true,
    fp16: bool = false,
    profile: usize = 0,
    save_every: usize = 0,
    resume_run: bool = false,
    init_from: ?[]const u8 = null,
    ckpt_every: usize = 1000,
    params_file: ?[]const u8 = null,
    tau: f32 = 0.7,
    arch: []const u8 = "flat",
    enc_layers: u32 = 1,
    enc2_layers: u32 = 0,
    main_layers: u32 = 2,
    dec2_layers: u32 = 0,
    dec_layers: u32 = 1,
    window: u32 = 31,
    mid_window: u32 = 31,
    dec2_window: u32 = 0,
    n_max: u32 = 16,
    n_max2: u32 = 16,
    target_ratio: f32 = 4,
    target_ratio2: f32 = 4,
    ratio_weight: f32 = 0.03,
    ratio_weight2: f32 = 0.03,
    aux_horizons: [4]u8 = @splat(0),
    aux_weight: f32 = 0,
    aux_probe: bool = false,
    aux_stride: u32 = 4,
    post_layers: u32 = 1,
    post_window: ?u32 = null,
    d_z: u32 = 32,
    d_hazard: u32 = 256,
    lookahead: u32 = 1,
    z_lookahead: u32 = 8,
    kl_warmup: f32 = 0.1,
    free_bits: f32 = 0,
    free_bits_end: f32 = 0,
    z_cat: bool = false,
    z_cat_bal: f32 = 0,
    tau_start: f32 = 1.0,
    tau_end: f32 = 0.3,
    beta_m: f32 = 1,
    beta_z: f32 = 1,
    boundary_warmup: f32 = 0,
    boundary_freeze: f32 = 0,
    strict: bool = false,
    pool_main: bool = false,
    pool_gate: bool = false,
    l1_cls: bool = false,
    l2_route_k: u32 = 0,
    l2_route_l1: bool = false,
    pool_z: bool = false,
    target_rate: f32 = 0,
    rate_lr: f32 = 0.02,
    rate_weight: f32 = 0,
    dec_segment: ?u32 = null,
    dec_window: ?u32 = null,
    dec_bytes: bool = true,
    oracle_level: u8 = 0,
    oracle_until: f32 = 0,
    sf_horizon: u32 = 0,
    sf_no_fb_tax: bool = false,
    contexts: []const u8 = "1,4,16,64,256,1024",
    lags: []const u8 = "0,1,2,3,4,8,16,64",
    samples: []const u8 = "1,16,128",
    stride: ?usize = null,
    rule: []const u8 = "abs",
    rate: ?f64 = null,
    ends_from: ?[]const u8 = null,
    release_over: f32 = 0,
    shared: f32 = 0,
    ctx_prob: f32 = 0.5,
    schedules: ?[]const u8 = null,
    stream: worldstream.StreamConfig = .{},
    delays: ?[]const u8 = null,
    lr_given: bool = false,
    wd_given: bool = false,
    method: []const u8 = "ogd",
    steps_per_doc: u32 = 1,
    replay_docs: usize = 64,
    replay_batch: usize = 1,
    warmup_docs: u32 = 0,
    train_context: []const u8 = "previous",
    retrieve_policy: []const u8 = "fifo",
    mem_heads: u32 = 0,
    mem_dk: u32 = 32,
    mem_dv: u32 = 16,
    mem_topk: u32 = 0,
    mem_fp16: bool = true,
    mem_state_bits: u8 = 16,
    mem_decay: bool = false,
    mem_bal: f32 = 0.01,
    mem_bal_ema: f32 = 0.01,
    mem_write_l1: f32 = 0.0,
    mem_wl1_warmup: f32 = 0.0,
    mem_soft_norm: bool = false,
    mem_layer: u32 = 0,
    mem_bb: f32 = -2.0,
    mem_reset: usize = 96,
    mem_reset_sched: ?[]const u8 = null,
    // N5 consolidation
    consolidate_every: usize = 8,
    consolidate_steps: u32 = 4,
    replay_seqs: usize = 8,
    replay_len: usize = 512,
    replay_temp: f32 = 1.0,
    replay_mode: []const u8 = "gen",
    distill_alpha: f32 = 0.0,
    distill_temp: f32 = 1.0,
    consolidate_scope: []const u8 = "all",
    release_mode: []const u8 = "none",
    release_decay: f32 = 0.5,
    consolidate_min_docs: u32 = 1,
    anchor_wd: f32 = 0.0,
    anchor_clip: f32 = 0.0,
    sparse_adamw: bool = false,
    replay_no_sep: bool = false,
    anchor_seqs: usize = 0,
    anchor_weight: f32 = 1.0,
    anchor_refresh: u64 = 0,
    lower_anchor_wd: f32 = 0.0,
    replay_recent: usize = 0,
    cur_per_step: bool = false,
    cur_slices: usize = 1,
    kl_thresh: f32 = 0.0,
    cue_bytes: usize = 8,
    dream_cfg: f32 = 0.0,
    dream_ref: []const u8 = "slow",
    dream_refresh: u64 = 1,
    // N7 SlowMoE (sparse routed slow FFN experts in B-det main_hi)
    moe_experts: u32 = 0,
    moe_topk: u32 = 2,
    moe_dff: u32 = 192,
    moe_bal: f32 = 0.01,
    moe_bal_ema: f32 = 0.01,
    moe_topic_ema: f32 = 0.0,
    moe_topic_only: bool = false,
    // N17/N18/N19 weight export, generative recall, dual-anchor, expert stiffness, hybrid episodic
    save_final: bool = false,
    surp_thresh: f32 = 0.0,
    consolidate_on_intro: bool = false,
    cur_title_cue: bool = false,
    self_anchor_frac: f32 = 0.0,
    self_anchor_cfg: f32 = 1.5,
    expert_stiff: f32 = 0.0,
    expert_stiff_thresh: f32 = 0.0,
    expert_stiff_power: f32 = 2.0,
    epi_cap: usize = 0,
    epi_bytes: usize = 256,
    epi_policy: []const u8 = "intros",
    epi_key: ?[]const u8 = null,
    epi_gate_fm: bool = false,
    epi_moe_scale: f32 = 1.0,
    epi_delta_alpha: f32 = 1.0,
    epi_copy_anchor: bool = false,
    epi_keyer: ?[]const u8 = null,
    epi_mv_keyer: ?[]const u8 = null,
    epi_task_b_tagfree: bool = false,
    epi_embed_thresh: ?f32 = null,
    epi_ent_thresh: ?f32 = null,
    epi_ent_cos: ?f32 = null,
    epi_mv_k: usize = 0,
    epi_mv_thresh: ?f32 = null,
    epi_mv_margin: ?f32 = null,
    epi_z_fusion: bool = false,
    epi_z_admit: f32 = 0.0,
    epi_ivf_clusters: usize = 0,
    epi_ivf_nprobe: usize = 0,
    epi_rerank: bool = false,
    epi_evt_scale: f32 = 0.85,
    evict_consolidate: bool = false,
    evict_surp_thresh: f32 = 1.5,
    evict_batch: usize = 4,
    evict_min_hits: u32 = 0,
    evict_unstiff: f32 = 0.0,
    sleep_synth: bool = false,
    sleep_synth_seqs: usize = 2,
    sleep_synth_weight: f32 = 2.5,
    sleep_synth_gain: f32 = 0.25,
    sleep_synth_alpha: f32 = 0.50,
    sleep_pin_all: bool = false,
    ctx_distill_bridge: bool = false,
    sleep_tagfree_chain: bool = false,
    sleep_rationale: bool = false,
    self_recall_hops: usize = 0,
    self_recall_bytes: usize = 128,
    self_recall_blend: f32 = 0.5,
    self_recall_min_lift: f32 = 0.0,
    self_recall_mode: []const u8 = "prose",
    auto_contradict: bool = false,
    auto_contradict_ignore_tag: bool = false,
    auto_contradict_div: f32 = 0.18,
    auto_contradict_surp: f32 = 0.65,
    auto_contradict_surp_rel: f32 = 0.0,
    auto_plasticity: bool = false,
    auto_kl_target: f32 = 0.004,
    auto_lr_min: f32 = 0.45,
    auto_lr_max: f32 = 1.50,
    chunk_utf8_adapt: bool = false,
    chunk_utf8_lr: f32 = 0.004,
    chunk_utf8_ratio_weight: f32 = 0.03,
    mem_ctrl: ?[]const u8 = null,
    ctrl_dump: ?[]const u8 = null,
    ctrl_admit_thresh: ?f32 = null,
    ctrl_hop_thresh: ?f32 = null,
    ctrl_traces: ?[]const u8 = null,
    ctrl_fp_weight: f32 = 1.5,
    epi_hops: usize = 1,
    epi_hops_adaptive: bool = false,
    bridge_consolidate: bool = false,
    bridge_semantic: bool = false,
    init_anchor_wd: f32 = 0.0,
    init_anchor_clip: f32 = 0.0,
    task_d_only: bool = false,
    router_adapt: bool = false,
    router_free_reg: f32 = 0.0,
    router_lr_scale: f32 = 0.5,
    router_clip: f32 = 0.0,
    revision_unstiff: f32 = 0.0,
    revision_unlearn: f32 = 0.0,
    embed_mode: []const u8 = "lo_hi",
    keyer_chunks: usize = 0,
    keyer_qa_views: bool = true,
    keyer_strip_templates: bool = false,
    keyer_hid: usize = 256,
    keyer_out: usize = 128,
    keyer_tau: f32 = 0.07,
    keyer_dropout: f32 = 0.15,
    keyer_in_dropout: f32 = 0.0,
    target_fp: f32 = 0.03,
    addon_experts: u32 = 0,
    addon_rank: u32 = 64,
    addon_nov_thresh: f32 = 0.45,
    addon_gate_lo: f32 = 0.35,
    addon_gate_hi: f32 = 0.60,
    addon_clip: f32 = 0.05,
    addon_lr_scale: f32 = 4.0,
    addon_center: bool = true,
    addon_id_norm: f32 = 0.0,
    addon_route_id_norm: f32 = -1.0,
    addon_zscore: bool = false,
    addon_sig_power: f32 = 0.0,
    addon_claim_bpb: f32 = 0.0,
    addon_fork_bpb: f32 = 0.0,
    addon_slot_stiff: f32 = 0.0,
    addon_dynamic: bool = false,
    addon_merge_sim: f32 = 0.65,
    addon_recycle_max: u32 = 6,
    batch_given: bool = false,
    steps_given: bool = false,
    cue_bytes_given: bool = false,
    gen_bytes: usize = 192,
    recall_temp: f32 = 0.0,
    eval_data: ?[]const u8 = null,
};

/// Parse a comma-separated list of non-negative integers into `buf`.
fn parseList(name: []const u8, text: []const u8, buf: []usize) ![]usize {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |tok| {
        if (n == buf.len) return error.InvalidArgs;
        buf[n] = try parseInt(usize, name, std.mem.trim(u8, tok, " "));
        n += 1;
    }
    return buf[0..n];
}

fn parseArgs(argv: []const [:0]const u8) !Args {
    var a: Args = .{};
    if (argv.len < 2) return a;
    a.command = argv[1];
    var i: usize = 2;
    while (i < argv.len) : (i += 1) {
        const opt = argv[i];
        if (std.mem.eql(u8, opt, "--score-train")) {
            a.score_train = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--no-posterior")) {
            a.posterior = false;
            continue;
        }
        if (std.mem.eql(u8, opt, "--no-tf32")) {
            a.tf32 = false;
            continue;
        }
        if (std.mem.eql(u8, opt, "--fp16")) {
            a.fp16 = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--resume")) {
            a.resume_run = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--strict")) {
            a.strict = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--pool-main")) {
            a.pool_main = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--pool-gate")) {
            a.pool_gate = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--l1-cls")) {
            a.l1_cls = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--l2-route-l1")) {
            a.l2_route_l1 = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--pool-z")) {
            a.pool_z = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--z-cat")) {
            a.z_cat = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--aux-probe")) {
            a.aux_probe = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--no-dec-bytes")) {
            a.dec_bytes = false;
            continue;
        }
        if (std.mem.eql(u8, opt, "--mem-f32")) {
            a.mem_fp16 = false;
            a.mem_state_bits = 32;
            continue;
        }
        if (std.mem.eql(u8, opt, "--mem-int8")) {
            a.mem_fp16 = false;
            a.mem_state_bits = 8;
            continue;
        }
        if (std.mem.eql(u8, opt, "--mem-decay")) {
            a.mem_decay = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--mem-soft-norm")) {
            a.mem_soft_norm = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--replay-no-sep")) {
            a.replay_no_sep = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--cur-per-step")) {
            a.cur_per_step = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--sparse-adamw")) {
            a.sparse_adamw = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--moe-topic-only")) {
            a.moe_topic_only = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--save-final")) {
            a.save_final = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--consolidate-on-intro")) {
            a.consolidate_on_intro = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--cur-title-cue")) {
            a.cur_title_cue = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--epi-gate-fm")) {
            a.epi_gate_fm = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--epi-copy-anchor")) {
            a.epi_copy_anchor = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--router-adapt")) {
            a.router_adapt = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--addon-no-center")) {
            a.addon_center = false;
            continue;
        }
        if (std.mem.eql(u8, opt, "--addon-zscore")) {
            a.addon_zscore = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--task-d-only")) {
            a.task_d_only = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--epi-task-b-tagfree")) {
            a.epi_task_b_tagfree = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--epi-z-fusion")) {
            a.epi_z_fusion = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--epi-rerank")) {
            a.epi_rerank = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--evict-consolidate")) {
            a.evict_consolidate = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--sleep-synth")) {
            a.sleep_synth = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--sleep-pin-all")) {
            a.sleep_pin_all = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--ctx-distill-bridge")) {
            a.ctx_distill_bridge = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--sleep-tagfree-chain")) {
            a.sleep_tagfree_chain = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--sleep-rationale")) {
            a.sleep_rationale = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--auto-contradict")) {
            a.auto_contradict = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--auto-contradict-ignore-tag")) {
            a.auto_contradict_ignore_tag = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--auto-plasticity")) {
            a.auto_plasticity = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--addon-dynamic")) {
            a.addon_dynamic = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--sf-no-fb-tax")) {
            a.sf_no_fb_tax = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--chunk-utf8-adapt")) {
            a.chunk_utf8_adapt = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--epi-hops-adaptive")) {
            a.epi_hops_adaptive = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--bridge-consolidate")) {
            a.bridge_consolidate = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--bridge-semantic")) {
            a.bridge_semantic = true;
            continue;
        }
        if (std.mem.eql(u8, opt, "--keyer-no-qa-views")) {
            a.keyer_qa_views = false;
            continue;
        }
        if (std.mem.eql(u8, opt, "--keyer-strip-templates")) {
            a.keyer_strip_templates = true;
            continue;
        }
        if (i + 1 >= argv.len) {
            std.log.err("missing value for option '{s}'", .{opt});
            return error.InvalidArgs;
        }
        const val = argv[i + 1];
        i += 1;
        if (std.mem.eql(u8, opt, "--preset")) {
            a.preset = val;
        } else if (std.mem.eql(u8, opt, "--set")) {
            a.set = val;
        } else if (std.mem.eql(u8, opt, "--model-seed")) {
            a.model_seed = try parseInt(u64, opt, val);
        } else if (std.mem.eql(u8, opt, "--data-seed")) {
            a.data_seed = try parseInt(u64, opt, val);
        } else if (std.mem.eql(u8, opt, "--doc-len")) {
            a.doc_len = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--threads")) {
            a.threads = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--out")) {
            a.out = val;
        } else if (std.mem.eql(u8, opt, "--train-docs")) {
            a.train_docs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--val-docs")) {
            a.val_docs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--test-docs")) {
            a.test_docs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--docs")) {
            a.docs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--bytes")) {
            a.bytes_path = val;
        } else if (std.mem.eql(u8, opt, "--data")) {
            a.data = val;
            a.data_given = true;
        } else if (std.mem.eql(u8, opt, "--run")) {
            a.run = val;
        } else if (std.mem.eql(u8, opt, "--d-model")) {
            a.d_model = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--layers")) {
            a.layers = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--heads")) {
            a.heads = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--d-ff")) {
            a.d_ff = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--l2-route-k")) {
            a.l2_route_k = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--context")) {
            a.context = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--layer-window")) {
            a.layer_window = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--batch")) {
            a.batch = try parseInt(usize, opt, val);
            a.batch_given = true;
        } else if (std.mem.eql(u8, opt, "--grad-accum")) {
            a.grad_accum = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--steps")) {
            a.steps = try parseInt(usize, opt, val);
            a.steps_given = true;
        } else if (std.mem.eql(u8, opt, "--warmup")) {
            a.warmup = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--lr")) {
            a.lr = try parseFloat(opt, val);
            a.lr_given = true;
        } else if (std.mem.eql(u8, opt, "--wd")) {
            a.wd = try parseFloat(opt, val);
            a.wd_given = true;
        } else if (std.mem.eql(u8, opt, "--method")) {
            a.method = val;
        } else if (std.mem.eql(u8, opt, "--steps-per-doc")) {
            a.steps_per_doc = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--replay-docs")) {
            a.replay_docs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--replay-batch")) {
            a.replay_batch = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--warmup-docs")) {
            a.warmup_docs = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--train-context")) {
            a.train_context = val;
        } else if (std.mem.eql(u8, opt, "--retrieve-policy")) {
            a.retrieve_policy = val;
        } else if (std.mem.eql(u8, opt, "--clip")) {
            a.clip = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--eval-every")) {
            a.eval_every = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--log-every")) {
            a.log_every = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--arch")) {
            a.arch = val;
        } else if (std.mem.eql(u8, opt, "--enc-layers")) {
            a.enc_layers = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--enc2-layers")) {
            a.enc2_layers = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--main-layers")) {
            a.main_layers = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--dec2-layers")) {
            a.dec2_layers = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--dec-layers")) {
            a.dec_layers = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--window")) {
            a.window = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--mid-window")) {
            a.mid_window = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--dec2-window")) {
            a.dec2_window = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--n-max")) {
            a.n_max = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--n-max2")) {
            a.n_max2 = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--target-ratio")) {
            a.target_ratio = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--target-ratio2")) {
            a.target_ratio2 = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--ratio-weight")) {
            a.ratio_weight = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--ratio-weight2")) {
            a.ratio_weight2 = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--aux-horizons")) {
            a.aux_horizons = @import("model/auxpred.zig").AuxConfig.parseHorizons(val) catch {
                std.log.err("--aux-horizons: comma-separated list of up to 4 positive horizons, got '{s}'", .{val});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, opt, "--aux-weight")) {
            a.aux_weight = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--aux-stride")) {
            a.aux_stride = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--post-layers")) {
            a.post_layers = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--post-window")) {
            a.post_window = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--d-z")) {
            a.d_z = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--d-hazard")) {
            a.d_hazard = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--lookahead")) {
            a.lookahead = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--z-lookahead")) {
            a.z_lookahead = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--kl-warmup")) {
            a.kl_warmup = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--free-bits")) {
            a.free_bits = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--free-bits-end")) {
            a.free_bits_end = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--tau-start")) {
            a.tau_start = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--tau-end")) {
            a.tau_end = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--beta-m")) {
            a.beta_m = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--beta-z")) {
            a.beta_z = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--boundary-warmup")) {
            a.boundary_warmup = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--sf-horizon")) {
            a.sf_horizon = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--z-cat-bal")) {
            a.z_cat_bal = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--oracle-until")) {
            a.oracle_until = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--oracle-level")) {
            a.oracle_level = try parseInt(u8, opt, val);
        } else if (std.mem.eql(u8, opt, "--dec-window")) {
            a.dec_window = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--dec-segment")) {
            a.dec_segment = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--target-rate")) {
            a.target_rate = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--rate-lr")) {
            a.rate_lr = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--rate-weight")) {
            a.rate_weight = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--boundary-freeze")) {
            a.boundary_freeze = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--contexts")) {
            a.contexts = val;
        } else if (std.mem.eql(u8, opt, "--samples")) {
            a.samples = val;
        } else if (std.mem.eql(u8, opt, "--lags")) {
            a.lags = val;
        } else if (std.mem.eql(u8, opt, "--stride")) {
            a.stride = try parseInt(usize, opt, val);
            if (a.stride == 0) return error.InvalidArgs;
        } else if (std.mem.eql(u8, opt, "--rule")) {
            a.rule = val;
        } else if (std.mem.eql(u8, opt, "--rate")) {
            a.rate = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--schedule")) {
            a.schedules = val;
        } else if (std.mem.eql(u8, opt, "--worlds")) {
            a.stream.worlds = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--docs-per-world")) {
            a.stream.docs_per_world = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--episodic")) {
            a.stream.episodic = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--controls")) {
            a.stream.controls = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--tests-per-world")) {
            a.stream.tests_per_world = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--checkpoints")) {
            a.stream.checkpoints = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--spacing")) {
            a.stream.spacing = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--delays")) {
            a.delays = val;
        } else if (std.mem.eql(u8, opt, "--shared")) {
            a.shared = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--ctx-prob")) {
            a.ctx_prob = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--release-over")) {
            a.release_over = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-heads")) {
            a.mem_heads = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-dk")) {
            a.mem_dk = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-dv")) {
            a.mem_dv = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-topk")) {
            a.mem_topk = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-bal")) {
            a.mem_bal = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-bal-ema")) {
            a.mem_bal_ema = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-write-l1")) {
            a.mem_write_l1 = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-wl1-warmup")) {
            a.mem_wl1_warmup = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-layer")) {
            a.mem_layer = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-bb")) {
            a.mem_bb = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-reset")) {
            a.mem_reset = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-reset-sched")) {
            a.mem_reset_sched = val;
        } else if (std.mem.eql(u8, opt, "--consolidate-every")) {
            a.consolidate_every = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--consolidate-steps")) {
            a.consolidate_steps = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--replay-seqs")) {
            a.replay_seqs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--replay-len")) {
            a.replay_len = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--replay-temp")) {
            a.replay_temp = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--replay-mode")) {
            a.replay_mode = val;
        } else if (std.mem.eql(u8, opt, "--distill-alpha")) {
            a.distill_alpha = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--distill-temp")) {
            a.distill_temp = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--consolidate-scope")) {
            a.consolidate_scope = val;
        } else if (std.mem.eql(u8, opt, "--release-mode")) {
            a.release_mode = val;
        } else if (std.mem.eql(u8, opt, "--release-decay")) {
            a.release_decay = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--consolidate-min-docs")) {
            a.consolidate_min_docs = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--anchor-wd")) {
            a.anchor_wd = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--anchor-clip")) {
            a.anchor_clip = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--anchor-seqs")) {
            a.anchor_seqs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--anchor-weight")) {
            a.anchor_weight = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--anchor-refresh")) {
            a.anchor_refresh = try parseInt(u64, opt, val);
        } else if (std.mem.eql(u8, opt, "--lower-anchor-wd")) {
            a.lower_anchor_wd = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--replay-recent")) {
            a.replay_recent = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--cur-slices")) {
            a.cur_slices = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--kl-thresh")) {
            a.kl_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--surp-thresh")) {
            a.surp_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--self-anchor-frac")) {
            a.self_anchor_frac = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--self-anchor-cfg")) {
            a.self_anchor_cfg = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--expert-stiff")) {
            a.expert_stiff = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--expert-stiff-thresh")) {
            a.expert_stiff_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--expert-stiff-power")) {
            a.expert_stiff_power = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-cap")) {
            a.epi_cap = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-bytes")) {
            a.epi_bytes = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-policy")) {
            a.epi_policy = val;
        } else if (std.mem.eql(u8, opt, "--epi-key")) {
            a.epi_key = val;
        } else if (std.mem.eql(u8, opt, "--epi-keyer")) {
            a.epi_keyer = val;
        } else if (std.mem.eql(u8, opt, "--epi-mv-keyer")) {
            a.epi_mv_keyer = val;
        } else if (std.mem.eql(u8, opt, "--epi-embed-thresh")) {
            a.epi_embed_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-ent-thresh")) {
            a.epi_ent_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-ent-cos")) {
            a.epi_ent_cos = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-mv-k")) {
            a.epi_mv_k = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-mv-thresh")) {
            a.epi_mv_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-mv-margin")) {
            a.epi_mv_margin = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-z-admit")) {
            a.epi_z_admit = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-ivf-clusters")) {
            a.epi_ivf_clusters = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-ivf-nprobe")) {
            a.epi_ivf_nprobe = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-evt-scale")) {
            a.epi_evt_scale = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--evict-surp-thresh")) {
            a.evict_surp_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--evict-batch")) {
            a.evict_batch = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--evict-min-hits")) {
            a.evict_min_hits = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--evict-unstiff")) {
            a.evict_unstiff = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--sleep-synth-seqs")) {
            a.sleep_synth_seqs = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--sleep-synth-weight")) {
            a.sleep_synth_weight = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--sleep-synth-gain")) {
            a.sleep_synth_gain = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--sleep-synth-alpha")) {
            a.sleep_synth_alpha = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--self-recall-hops")) {
            a.self_recall_hops = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--self-recall-bytes")) {
            a.self_recall_bytes = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--self-recall-blend")) {
            a.self_recall_blend = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--self-recall-min-lift")) {
            a.self_recall_min_lift = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--self-recall-mode")) {
            a.self_recall_mode = val;
        } else if (std.mem.eql(u8, opt, "--auto-contradict-div")) {
            a.auto_contradict_div = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--auto-contradict-surp")) {
            a.auto_contradict_surp = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--auto-contradict-surp-rel")) {
            a.auto_contradict_surp_rel = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--auto-kl-target")) {
            a.auto_kl_target = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--auto-lr-min")) {
            a.auto_lr_min = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--auto-lr-max")) {
            a.auto_lr_max = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--chunk-utf8-lr")) {
            a.chunk_utf8_lr = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--chunk-utf8-ratio-weight")) {
            a.chunk_utf8_ratio_weight = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--mem-ctrl")) {
            a.mem_ctrl = val;
        } else if (std.mem.eql(u8, opt, "--ctrl-dump")) {
            a.ctrl_dump = val;
        } else if (std.mem.eql(u8, opt, "--ctrl-admit-thresh")) {
            a.ctrl_admit_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--ctrl-hop-thresh")) {
            a.ctrl_hop_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--traces")) {
            a.ctrl_traces = val;
        } else if (std.mem.eql(u8, opt, "--ctrl-fp-weight")) {
            a.ctrl_fp_weight = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-hops")) {
            a.epi_hops = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-moe-scale")) {
            a.epi_moe_scale = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--epi-delta-alpha")) {
            a.epi_delta_alpha = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--router-free-reg")) {
            a.router_free_reg = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--router-lr-scale")) {
            a.router_lr_scale = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--router-clip")) {
            a.router_clip = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--revision-unstiff")) {
            a.revision_unstiff = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--revision-unlearn")) {
            a.revision_unlearn = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--embed-mode")) {
            a.embed_mode = val;
        } else if (std.mem.eql(u8, opt, "--keyer-chunks")) {
            a.keyer_chunks = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--keyer-hid")) {
            a.keyer_hid = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--keyer-out")) {
            a.keyer_out = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--keyer-tau")) {
            a.keyer_tau = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--keyer-dropout")) {
            a.keyer_dropout = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--keyer-in-dropout")) {
            a.keyer_in_dropout = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--target-fp")) {
            a.target_fp = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-experts")) {
            a.addon_experts = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-rank")) {
            a.addon_rank = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-nov-thresh")) {
            a.addon_nov_thresh = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-gate-lo")) {
            a.addon_gate_lo = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-gate-hi")) {
            a.addon_gate_hi = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-clip")) {
            a.addon_clip = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-lr-scale")) {
            a.addon_lr_scale = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-id-norm")) {
            a.addon_id_norm = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-route-id-norm")) {
            a.addon_route_id_norm = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-sig-power")) {
            a.addon_sig_power = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-claim-bpb")) {
            a.addon_claim_bpb = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-fork-bpb")) {
            a.addon_fork_bpb = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-slot-stiff")) {
            a.addon_slot_stiff = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-merge-sim")) {
            a.addon_merge_sim = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--addon-recycle-max")) {
            a.addon_recycle_max = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--cue-bytes")) {
            a.cue_bytes = try parseInt(usize, opt, val);
            a.cue_bytes_given = true;
        } else if (std.mem.eql(u8, opt, "--gen-bytes")) {
            a.gen_bytes = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--temp")) {
            a.recall_temp = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--eval-data")) {
            a.eval_data = val;
        } else if (std.mem.eql(u8, opt, "--dream-cfg")) {
            a.dream_cfg = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--dream-ref")) {
            a.dream_ref = val;
        } else if (std.mem.eql(u8, opt, "--dream-refresh")) {
            a.dream_refresh = try parseInt(u64, opt, val);
        } else if (std.mem.eql(u8, opt, "--moe-experts")) {
            a.moe_experts = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--moe-topk")) {
            a.moe_topk = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--moe-dff")) {
            a.moe_dff = try parseInt(u32, opt, val);
        } else if (std.mem.eql(u8, opt, "--moe-bal")) {
            a.moe_bal = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--moe-bal-ema")) {
            a.moe_bal_ema = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--moe-topic-ema")) {
            a.moe_topic_ema = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--ends-from")) {
            a.ends_from = val;
        } else if (std.mem.eql(u8, opt, "--params")) {
            a.params_file = val;
        } else if (std.mem.eql(u8, opt, "--init-from")) {
            a.init_from = val;
        } else if (std.mem.eql(u8, opt, "--init-anchor-wd")) {
            a.init_anchor_wd = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--init-anchor-clip")) {
            a.init_anchor_clip = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--tau")) {
            a.tau = try parseFloat(opt, val);
        } else if (std.mem.eql(u8, opt, "--save-every")) {
            a.save_every = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--ckpt-every")) {
            a.ckpt_every = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--profile")) {
            a.profile = try parseInt(usize, opt, val);
        } else if (std.mem.eql(u8, opt, "--seed")) {
            a.seed = try parseInt(u64, opt, val);
        } else {
            std.log.err("unknown option '{s}'", .{opt});
            return error.InvalidArgs;
        }
    }
    return a;
}

fn parseFloat(opt: []const u8, val: []const u8) !f32 {
    return std.fmt.parseFloat(f32, val) catch {
        std.log.err("invalid number '{s}' for option '{s}'", .{ val, opt });
        return error.InvalidArgs;
    };
}

fn parseInt(comptime T: type, opt: []const u8, val: []const u8) !T {
    return std.fmt.parseInt(T, val, 10) catch {
        std.log.err("invalid integer '{s}' for option '{s}'", .{ val, opt });
        return error.InvalidArgs;
    };
}

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const gpa = init.gpa;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var out_buf: [8192]u8 = undefined;
    var stdout_w = Io.File.stdout().writer(io, &out_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    const args = parseArgs(argv) catch {
        try out.writeAll(usage);
        return 2;
    };
    var cfg = source.Config.preset(args.preset) orelse {
        std.log.err("unknown preset '{s}'", .{args.preset});
        return 2;
    };
    if (args.set) |s| applyOverrides(&cfg, s) catch return 2;
    cfg.validate() catch {
        std.log.err("invalid source parameters", .{});
        return 2;
    };
    const threads = if (args.threads == 0) parallel.defaultThreadCount() else args.threads;
    if (args.doc_len) |n| if (n == 0) {
        std.log.err("--doc-len must be positive", .{});
        return 2;
    };

    perf.begin(io);
    if (std.mem.eql(u8, args.command, "gen")) {
        var out_name_buf: [256]u8 = undefined;
        const out_dir = args.out orelse try std.fmt.bufPrint(&out_name_buf, "data/synth-{s}", .{args.preset});
        const splits = [_]bench.SplitSpec{
            .{ .name = "train", .id = 0, .docs = args.train_docs, .score = args.score_train },
            .{ .name = "val", .id = 1, .docs = args.val_docs, .score = true },
            .{ .name = "test", .id = 2, .docs = args.test_docs, .score = true },
        };
        try bench.generate(gpa, io, .{
            .preset_name = args.preset,
            .cfg = cfg,
            .model_seed = args.model_seed,
            .data_seed = args.data_seed,
            .doc_len = args.doc_len orelse 4096,
            .splits = &splits,
            .threads = threads,
            .out_dir = out_dir,
            .posterior = args.posterior,
        }, out);
    } else if (std.mem.eql(u8, args.command, "wsgen")) {
        if (!(args.shared >= 0 and args.shared <= 1) or !(args.ctx_prob >= 0 and args.ctx_prob <= 1)) {
            std.log.err("--shared and --ctx-prob must lie in [0, 1]", .{});
            return 2;
        }
        const n_shared: u32 = @intFromFloat(@round(args.shared * @as(f32, @floatFromInt(cfg.n_motifs))));
        const ws_cfg: worldstream.Config = .{ .n_shared = n_shared, .doc_len = args.doc_len orelse 2048 };
        ws_cfg.validate(cfg) catch {
            std.log.err("wsgen needs a doc_lexicon preset (e.g. doclex) and --doc-len > {d}", .{worldstream.tag_len});
            return 2;
        };
        var out_name_buf: [256]u8 = undefined;
        const out_dir = args.out orelse try std.fmt.bufPrint(&out_name_buf, "data/ws-{s}-s{d}", .{ args.preset, n_shared });
        const splits = [_]wsbench.SplitSpec{
            .{ .name = "train", .set = .train, .windows = args.train_docs, .paired = false, .score = args.score_train },
            .{ .name = "val", .set = .val, .windows = args.val_docs, .paired = true, .score = true },
            .{ .name = "test", .set = .test_, .windows = args.test_docs, .paired = true, .score = true },
        };
        var sched_buf: [8]worldstream.Schedule = undefined;
        var n_sched: usize = 0;
        if (args.schedules) |list| {
            var it = std.mem.splitScalar(u8, list, ',');
            while (it.next()) |tok| {
                const sch = std.meta.stringToEnum(worldstream.Schedule, std.mem.trim(u8, tok, " ")) orelse {
                    std.log.err("--schedule: blocked, interleaved or spaced (comma-separated), got '{s}'", .{tok});
                    return 2;
                };
                if (n_sched == sched_buf.len) return 2;
                sched_buf[n_sched] = sch;
                n_sched += 1;
            }
        }
        var stream_cfg = args.stream;
        var delay_buf: [32]usize = undefined;
        var delay_u32: [32]u32 = undefined;
        if (args.delays) |d| {
            const ds = parseList("--delays", d, &delay_buf) catch return 2;
            for (ds, 0..) |x, i| delay_u32[i] = @intCast(x);
            stream_cfg.delays = delay_u32[0..ds.len];
        }
        try wsbench.generate(gpa, io, .{
            .preset_name = args.preset,
            .cfg = cfg,
            .ws = ws_cfg,
            .model_seed = args.model_seed,
            .data_seed = args.data_seed,
            .ctx_prob = args.ctx_prob,
            .splits = &splits,
            .threads = threads,
            .out_dir = out_dir,
            .schedules = sched_buf[0..n_sched],
            .stream = stream_cfg,
        }, out);
    } else if (std.mem.eql(u8, args.command, "train")) {
        if (args.context) |w| if (w == 0) {
            std.log.err("--context must be at least 1", .{});
            return 2;
        };
        const aux_cfg: @import("model/auxpred.zig").AuxConfig = .{ .weight = args.aux_weight, .horizons = args.aux_horizons, .probe = args.aux_probe, .stride = args.aux_stride };
        aux_cfg.validate() catch {
            std.log.err("auxiliary prediction: --aux-horizons needs --aux-weight > 0 or --aux-probe (and vice versa)", .{});
            return 2;
        };
        if (aux_cfg.enabled() and std.mem.eql(u8, args.arch, "hpgm")) {
            std.log.err("--aux-* applies to --arch flat and bdet only", .{});
            return 2;
        }
        var mem_sched_buf: [16]usize = undefined;
        const mem_sched: []const usize = if (args.mem_reset_sched) |s|
            parseList("--mem-reset-sched", s, &mem_sched_buf) catch return 2
        else
            &.{};
        const mem_cfg: @import("model/fastmem.zig").MemConfig = .{
            .heads = args.mem_heads,
            .d_k = args.mem_dk,
            .d_v = args.mem_dv,
            .topk = args.mem_topk,
            .fp16_state = args.mem_state_bits == 16,
            .state_bits = args.mem_state_bits,
            .decay = args.mem_decay,
            .balance_weight = args.mem_bal,
            .bal_ema = args.mem_bal_ema,
            .write_l1 = args.mem_write_l1,
            .soft_norm = args.mem_soft_norm,
            .layer = args.mem_layer,
            .beta_bias_init = args.mem_bb,
        };
        try train.run(gpa, io, .{
            .data_dir = args.data,
            .run_name = args.run,
            .arch = if (std.mem.eql(u8, args.arch, "bdet")) .{ .bdet = .{
                .d_model = args.d_model,
                .n_heads = args.heads,
                .d_ff = args.d_ff,
                .enc_layers = args.enc_layers,
                .enc2_layers = args.enc2_layers,
                .main_layers = args.main_layers,
                .dec2_layers = args.dec2_layers,
                .dec_layers = args.dec_layers,
                .enc_window = args.window,
                .mid_window = args.mid_window,
                .dec2_window = args.dec2_window,
                .dec_window = args.dec_window orelse args.window,
                .n_max = args.n_max,
                .n_max2 = args.n_max2,
                .target_ratio = args.target_ratio,
                .target_ratio2 = args.target_ratio2,
                .ratio_weight = args.ratio_weight,
                .ratio_weight2 = args.ratio_weight2,
                .pool_main = args.pool_main,
                .pool_gate = args.pool_gate,
                .l1_cls = args.l1_cls,
                .l2_route_k = args.l2_route_k,
                .l2_route_l1 = args.l2_route_l1,
                .aux = aux_cfg,
                .mem = mem_cfg,
                .moe = .{
                    .experts = args.moe_experts,
                    .topk = args.moe_topk,
                    .d_exp = args.moe_dff,
                    .balance_weight = args.moe_bal,
                    .bal_ema = args.moe_bal_ema,
                    .topic_ema = args.moe_topic_ema,
                    .topic_only = args.moe_topic_only,
                },
            } } else if (std.mem.eql(u8, args.arch, "hpgm")) .{ .hpgm = .{
                .d_model = args.d_model,
                .n_heads = args.heads,
                .d_ff = args.d_ff,
                .enc_layers = args.enc_layers,
                .post_layers = args.post_layers,
                .main_layers = args.main_layers,
                .dec_layers = args.dec_layers,
                .enc_window = args.window,
                .post_window = args.post_window orelse args.window,
                .dec_window = args.dec_window orelse args.window,
                .d_z = args.d_z,
                .d_hazard = args.d_hazard,
                .n_max = args.n_max,
                .lookahead = args.lookahead,
                .z_lookahead = args.z_lookahead,
                .strict = args.strict,
                .pool_main = args.pool_main,
                .pool_z = args.pool_z,
                .z_cat = args.z_cat,
                .dec_segment = args.dec_segment,
                .dec_bytes = args.dec_bytes,
                .mem = mem_cfg,
                .moe = .{
                    .experts = args.moe_experts,
                    .topk = args.moe_topk,
                    .d_exp = args.moe_dff,
                    .balance_weight = args.moe_bal,
                    .bal_ema = args.moe_bal_ema,
                    .topic_ema = args.moe_topic_ema,
                    .topic_only = args.moe_topic_only,
                },
            } } else if (std.mem.eql(u8, args.arch, "flat")) .{ .flat = .{
                .d_model = args.d_model,
                .n_layers = args.layers,
                .n_heads = args.heads,
                .d_ff = args.d_ff,
                .context = args.context,
                .aux = aux_cfg,
                .mem = mem_cfg,
            } } else {
                std.log.err("unknown --arch '{s}' (flat | bdet | hpgm)", .{args.arch});
                return 2;
            },
            .batch = args.batch,
            .grad_accum = args.grad_accum,
            .steps = args.steps,
            .warmup = args.warmup,
            .lr = args.lr,
            .weight_decay = args.wd,
            .clip = args.clip,
            .eval_every = args.eval_every,
            .log_every = args.log_every,
            .seed = args.seed,
            .tf32 = args.tf32,
            .fp16 = args.fp16,
            .profile_steps = args.profile,
            .save_every = args.save_every,
            .resume_run = args.resume_run,
            .init_from = args.init_from,
            .init_anchor_wd = args.init_anchor_wd,
            .init_anchor_clip = args.init_anchor_clip,
            .ckpt_every = args.ckpt_every,
            .mem_reset_docs = args.mem_reset,
            .mem_reset_sched = mem_sched,
            .mem_wl1_warmup = args.mem_wl1_warmup,
            .hpgm = .{
                .kl_warmup = args.kl_warmup,
                .free_bits = args.free_bits,
                .free_bits_end = args.free_bits_end,
                .tau_start = args.tau_start,
                .tau_end = args.tau_end,
                .beta_m = args.beta_m,
                .boundary_warmup = args.boundary_warmup,
                .boundary_freeze = args.boundary_freeze,
                .target_rate = args.target_rate,
                .rate_lr = args.rate_lr,
                .rate_weight = args.rate_weight,
                .oracle_level = args.oracle_level,
                .oracle_until = args.oracle_until,
                .ends_from = args.ends_from,
                .release_over = args.release_over,
                .sf_horizon = args.sf_horizon,
                .sf_no_fb_tax = args.sf_no_fb_tax,
                .z_cat_bal = args.z_cat_bal,
                .beta_z = args.beta_z,
            },
        }, out);
    } else if (std.mem.eql(u8, args.command, "bpbw")) {
        if (cfg.doc_lexicon) {
            std.log.err("bpbw: the context-limited BPB of a per-document lexicon source is not exactly computable (a window without the header would have to marginalise the pool)", .{});
            return 2;
        }
        var list: [32]usize = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, args.contexts, ',');
        while (it.next()) |tok| {
            if (n == list.len) return error.TooManyContexts;
            list[n] = parseInt(usize, "--contexts", std.mem.trim(u8, tok, " ")) catch return 2;
            if (list[n] == 0) {
                std.log.err("contexts must be >= 1", .{});
                return 2;
            }
            n += 1;
        }
        var out_name_buf: [256]u8 = undefined;
        const out_dir = args.out orelse try std.fmt.bufPrint(&out_name_buf, "data/synth-{s}", .{args.preset});
        try window.report(gpa, io, .{
            .preset_name = args.preset,
            .cfg = cfg,
            .model_seed = args.model_seed,
            .data_seed = args.data_seed,
            .doc_len = args.doc_len orelse 4096,
            .docs = args.docs orelse 64,
            .contexts = list[0..n],
            .threads = threads,
            .out_dir = out_dir,
            .stride = @max(1, args.stride orelse 1),
        }, out);
    } else if (std.mem.eql(u8, args.command, "lagoracle")) {
        var list: [32]usize = undefined;
        const lags = parseList("--lags", args.lags, &list) catch return 2;
        var out_name_buf: [256]u8 = undefined;
        const out_dir = args.out orelse try std.fmt.bufPrint(&out_name_buf, "data/synth-{s}", .{args.preset});
        try lagoracle.report(gpa, io, .{
            .preset_name = args.preset,
            .cfg = cfg,
            .model_seed = args.model_seed,
            .data_seed = args.data_seed,
            .doc_len = args.doc_len orelse 4096,
            .docs = args.docs orelse 64,
            .lags = lags,
            .stride = args.stride orelse 16,
            .threads = threads,
            .out_dir = out_dir,
        }, out);
    } else if (std.mem.eql(u8, args.command, "chunks")) {
        try chunks.run(gpa, io, args.run, args.batch, args.fp16, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "segments")) {
        try segments.segments(gpa, io, args.run, args.batch, args.fp16, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "online")) {
        const method = std.meta.stringToEnum(online.Method, args.method) orelse {
            std.log.err("--method: frozen, ogd, replay, retrieve, fastmem or consolidate, got '{s}'", .{args.method});
            return 2;
        };
        const replay_mode: online.ReplayMode = if (std.mem.eql(u8, args.replay_mode, "gen"))
            .gen
        else if (std.mem.eql(u8, args.replay_mode, "gen-cur") or std.mem.eql(u8, args.replay_mode, "gen_cur"))
            .gen_cur
        else if (std.mem.eql(u8, args.replay_mode, "cur"))
            .cur
        else if (std.mem.eql(u8, args.replay_mode, "dream"))
            .dream
        else if (std.mem.eql(u8, args.replay_mode, "dream-cur") or std.mem.eql(u8, args.replay_mode, "dream_cur"))
            .dream_cur
        else {
            std.log.err("--replay-mode: gen, gen-cur, cur, dream, or dream-cur, got '{s}'", .{args.replay_mode});
            return 2;
        };
        const dream_ref = std.meta.stringToEnum(online.DreamRef, args.dream_ref) orelse {
            std.log.err("--dream-ref: slow, init, or mix, got '{s}'", .{args.dream_ref});
            return 2;
        };
        const consolidate_scope: online.ConsolidateScope = if (std.mem.eql(u8, args.consolidate_scope, "all"))
            .all
        else if (std.mem.eql(u8, args.consolidate_scope, "upper"))
            .upper
        else if (std.mem.eql(u8, args.consolidate_scope, "upper-ffn") or std.mem.eql(u8, args.consolidate_scope, "upper_ffn"))
            .upper_ffn
        else if (std.mem.eql(u8, args.consolidate_scope, "main-ffn") or std.mem.eql(u8, args.consolidate_scope, "main_ffn"))
            .main_ffn
        else if (std.mem.eql(u8, args.consolidate_scope, "main-moe") or std.mem.eql(u8, args.consolidate_scope, "main_moe"))
            .main_moe
        else if (std.mem.eql(u8, args.consolidate_scope, "addon-only") or std.mem.eql(u8, args.consolidate_scope, "addon_only"))
            .addon_only
        else {
            std.log.err("--consolidate-scope: all, upper, upper-ffn, main-ffn, main-moe, or addon-only, got '{s}'", .{args.consolidate_scope});
            return 2;
        };
        const release_mode: online.ReleaseMode = if (std.mem.eql(u8, args.release_mode, "none"))
            .none
        else if (std.mem.eql(u8, args.release_mode, "uniform"))
            .uniform
        else if (std.mem.eql(u8, args.release_mode, "selective"))
            .selective
        else if (std.mem.eql(u8, args.release_mode, "selective-cur") or std.mem.eql(u8, args.release_mode, "selective_cur"))
            .selective_cur
        else {
            std.log.err("--release-mode: none, uniform, selective, or selective-cur, got '{s}'", .{args.release_mode});
            return 2;
        };
        const train_context: online.TrainContext = if (std.mem.eql(u8, args.train_context, "previous"))
            .previous
        else if (std.mem.eql(u8, args.train_context, "same-world"))
            .same_world
        else if (std.mem.eql(u8, args.train_context, "mixed"))
            .mixed
        else {
            std.log.err("--train-context: previous, same-world or mixed, got '{s}'", .{args.train_context});
            return 2;
        };
        const retrieve_policy = std.meta.stringToEnum(online.RetrievePolicy, args.retrieve_policy) orelse {
            std.log.err("--retrieve-policy: fifo or intros, got '{s}'", .{args.retrieve_policy});
            return 2;
        };
        if (!(args.ctx_prob >= 0 and args.ctx_prob <= 1)) {
            std.log.err("--ctx-prob must lie in [0, 1]", .{});
            return 2;
        }
        const sch = args.schedules orelse "interleaved";
        var name_buf: [256]u8 = undefined;
        const out_run = args.out orelse try std.fmt.bufPrint(&name_buf, "{s}-{s}-{s}", .{ args.run, sch, args.method });
        try online.run(gpa, io, .{
            .meta_run = args.run,
            .out_run = out_run,
            .schedule = sch,
            .method = method,
            .lr = if (args.lr_given) args.lr else 1e-4,
            .weight_decay = if (args.wd_given) args.wd else 0,
            .clip = args.clip,
            .steps_per_doc = args.steps_per_doc,
            .replay_docs = args.replay_docs,
            .replay_batch = args.replay_batch,
            .warmup_docs = args.warmup_docs,
            .train_context = train_context,
            .ctx_prob = args.ctx_prob,
            .retrieve_policy = retrieve_policy,
            .params_file = args.params_file,
            .data_dir = if (args.data_given) args.data else null,
            .seed = args.seed,
            .tf32 = args.tf32,
            .fp16 = args.fp16,
            .consolidate_every = args.consolidate_every,
            .consolidate_steps = args.consolidate_steps,
            .replay_seqs = args.replay_seqs,
            .replay_len = args.replay_len,
            .replay_temp = args.replay_temp,
            .replay_mode = replay_mode,
            .distill_alpha = args.distill_alpha,
            .distill_temp = args.distill_temp,
            .consolidate_scope = consolidate_scope,
            .release_mode = release_mode,
            .release_decay = args.release_decay,
            .consolidate_min_docs = args.consolidate_min_docs,
            .anchor_wd = args.anchor_wd,
            .anchor_clip = args.anchor_clip,
            .sparse_adamw = args.sparse_adamw,
            .replay_no_sep = args.replay_no_sep,
            .anchor_seqs = args.anchor_seqs,
            .anchor_weight = args.anchor_weight,
            .anchor_refresh = args.anchor_refresh,
            .lower_anchor_wd = args.lower_anchor_wd,
            .replay_recent = args.replay_recent,
            .cur_per_step = args.cur_per_step,
            .cur_slices = args.cur_slices,
            .kl_thresh = args.kl_thresh,
            .cue_bytes = args.cue_bytes,
            .dream_cfg = args.dream_cfg,
            .dream_ref = dream_ref,
            .dream_refresh = args.dream_refresh,
            .save_final = args.save_final,
            .surp_thresh = args.surp_thresh,
            .consolidate_on_intro = args.consolidate_on_intro,
            .cur_title_cue = args.cur_title_cue,
            .self_anchor_frac = args.self_anchor_frac,
            .self_anchor_cfg = args.self_anchor_cfg,
            .expert_stiff = args.expert_stiff,
            .expert_stiff_thresh = args.expert_stiff_thresh,
            .expert_stiff_power = args.expert_stiff_power,
            .epi_cap = args.epi_cap,
            .epi_bytes = args.epi_bytes,
            .epi_policy = std.meta.stringToEnum(episodic.Policy, args.epi_policy) orelse {
                std.log.err("unknown --epi-policy '{s}' (intros | fifo)", .{args.epi_policy});
                return 2;
            },
            .epi_key = if (args.epi_key) |ek| std.meta.stringToEnum(episodic.KeyMode, ek) orelse {
                std.log.err("unknown --epi-key '{s}' (tag | content | tag_or_content | embed | sem_lex | ent_sem)", .{ek});
                return 2;
            } else .tag,
            .epi_gate_fm = args.epi_gate_fm,
            .epi_moe_scale = args.epi_moe_scale,
            .epi_delta_alpha = args.epi_delta_alpha,
            .epi_copy_anchor = args.epi_copy_anchor,
            .router_adapt = args.router_adapt,
            .router_free_reg = args.router_free_reg,
            .router_lr_scale = args.router_lr_scale,
            .router_clip = args.router_clip,
            .revision_unstiff = args.revision_unstiff,
            .revision_unlearn = args.revision_unlearn,
            .auto_contradict = args.auto_contradict,
            .auto_contradict_ignore_tag = args.auto_contradict_ignore_tag,
            .auto_contradict_div = args.auto_contradict_div,
            .auto_contradict_surp = args.auto_contradict_surp,
            .auto_contradict_surp_rel = args.auto_contradict_surp_rel,
            .bridge_consolidate = args.bridge_consolidate,
            .bridge_semantic = args.bridge_semantic,
            .epi_keyer = args.epi_keyer,
            .epi_mv_keyer = args.epi_mv_keyer,
            .epi_mv_k = args.epi_mv_k,
            .epi_z_admit = args.epi_z_admit,
            .epi_ivf_clusters = args.epi_ivf_clusters,
            .epi_ivf_nprobe = args.epi_ivf_nprobe,
            .epi_rerank = args.epi_rerank,
            .epi_evt_scale = args.epi_evt_scale,
            .evict_consolidate = args.evict_consolidate,
            .evict_surp_thresh = args.evict_surp_thresh,
            .evict_batch = args.evict_batch,
            .evict_min_hits = args.evict_min_hits,
            .evict_unstiff = args.evict_unstiff,
            .sleep_synth = args.sleep_synth,
            .sleep_synth_seqs = args.sleep_synth_seqs,
            .sleep_synth_weight = args.sleep_synth_weight,
            .sleep_synth_gain = args.sleep_synth_gain,
            .sleep_synth_alpha = args.sleep_synth_alpha,
            .sleep_pin_all = args.sleep_pin_all,
            .ctx_distill_bridge = args.ctx_distill_bridge,
            .sleep_tagfree_chain = args.sleep_tagfree_chain,
            .sleep_rationale = args.sleep_rationale,
            .auto_plasticity = args.auto_plasticity,
            .auto_kl_target = args.auto_kl_target,
            .auto_lr_min = args.auto_lr_min,
            .auto_lr_max = args.auto_lr_max,
            .chunk_utf8_adapt = args.chunk_utf8_adapt,
            .chunk_utf8_lr = args.chunk_utf8_lr,
            .chunk_utf8_ratio_weight = args.chunk_utf8_ratio_weight,
            .mem_ctrl = args.mem_ctrl,
            .ctrl_dump = args.ctrl_dump,
            .addon = .{
                .experts = args.addon_experts,
                .rank = args.addon_rank,
                .nov_thresh = args.addon_nov_thresh,
                .gate_lo = args.addon_gate_lo,
                .gate_hi = args.addon_gate_hi,
                .clip = args.addon_clip,
                .lr_scale = args.addon_lr_scale,
                .center = args.addon_center,
                .id_norm = args.addon_id_norm,
                .route_id_norm = args.addon_route_id_norm,
                .zscore = args.addon_zscore,
                .sig_power = args.addon_sig_power,
                .claim_bpb = args.addon_claim_bpb,
                .fork_bpb = args.addon_fork_bpb,
                .slot_stiff = args.addon_slot_stiff,
                .dynamic_slots = args.addon_dynamic,
                .merge_sim = args.addon_merge_sim,
                .recycle_max_uses = args.addon_recycle_max,
            },
        }, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "recall")) {
        const n_samp: usize = if (std.mem.eql(u8, args.samples, "1,16,128")) 1 else parseInt(usize, "--samples", args.samples) catch return 2;
        const epi_pol = std.meta.stringToEnum(episodic.Policy, args.epi_policy) orelse {
            std.log.err("unknown --epi-policy '{s}' (intros | fifo)", .{args.epi_policy});
            return 2;
        };
        const epi_km: ?episodic.KeyMode = if (args.epi_key) |ek| std.meta.stringToEnum(episodic.KeyMode, ek) orelse {
            std.log.err("unknown --epi-key '{s}' (tag | content | tag_or_content | embed | sem_lex | ent_sem | mv_sem | mv_embed)", .{ek});
            return 2;
        } else null;
        try recall.run(gpa, io, .{
            .online_run = args.run,
            .params_file = args.params_file,
            .out_name = args.out orelse "recall",
            .cue_bytes = if (args.cue_bytes_given) args.cue_bytes else 48,
            .gen_bytes = args.gen_bytes,
            .temp = args.recall_temp,
            .samples = n_samp,
            .eval_data = args.eval_data,
            .epi_cap = args.epi_cap,
            .epi_bytes = args.epi_bytes,
            .epi_policy = epi_pol,
            .epi_key = epi_km,
            .epi_keyer = args.epi_keyer,
            .epi_mv_keyer = args.epi_mv_keyer,
            .epi_task_b_tagfree = args.epi_task_b_tagfree,
            .epi_embed_thresh = args.epi_embed_thresh,
            .epi_ent_thresh = args.epi_ent_thresh,
            .epi_ent_cos = args.epi_ent_cos,
            .epi_mv_k = args.epi_mv_k,
            .epi_mv_thresh = args.epi_mv_thresh,
            .epi_mv_margin = args.epi_mv_margin,
            .epi_z_fusion = args.epi_z_fusion,
            .epi_z_admit = args.epi_z_admit,
            .epi_ivf_clusters = args.epi_ivf_clusters,
            .epi_ivf_nprobe = args.epi_ivf_nprobe,
            .epi_rerank = args.epi_rerank,
            .epi_evt_scale = args.epi_evt_scale,
            .epi_hops = args.epi_hops,
            .epi_hops_adaptive = args.epi_hops_adaptive,
            .epi_moe_scale = args.epi_moe_scale,
            .epi_delta_alpha = args.epi_delta_alpha,
            .task_d_only = args.task_d_only,
            .self_recall_hops = args.self_recall_hops,
            .self_recall_bytes = args.self_recall_bytes,
            .self_recall_blend = args.self_recall_blend,
            .self_recall_min_lift = args.self_recall_min_lift,
            .self_recall_mode = std.meta.stringToEnum(recall.SelfRecallMode, args.self_recall_mode) orelse {
                std.log.err("unknown --self-recall-mode '{s}' (prose | rationale)", .{args.self_recall_mode});
                return 2;
            },
            .mem_ctrl = args.mem_ctrl,
            .ctrl_dump = args.ctrl_dump,
            .ctrl_admit_thresh = args.ctrl_admit_thresh,
            .ctrl_hop_thresh = args.ctrl_hop_thresh,
            .seed = args.seed,
            .tf32 = args.tf32,
            .fp16 = args.fp16,
        }, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "ctrl-train")) {
        const traces = args.ctrl_traces orelse {
            std.log.err("ctrl-train requires --traces PATH[,PATH...]", .{});
            return 2;
        };
        const out_dir = args.out orelse "runs/n43-mem-ctrl";
        try controller.runTrain(gpa, io, .{
            .traces = traces,
            .out_dir = out_dir,
            .steps = if (args.steps_given) args.steps else 1200,
            .lr = if (args.lr_given) args.lr else 3e-3,
            .wd = args.wd,
            .fp_weight = args.ctrl_fp_weight,
            .target_fp = if (args.target_fp != 0.03) args.target_fp else 0.08,
            .seed = args.seed,
        }, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "keyer-train")) {
        const out_dir = args.out orelse "runs/n22-keyer";
        const emode = std.meta.stringToEnum(keyer.EmbedMode, args.embed_mode) orelse {
            std.log.err("unknown --embed-mode '{s}' (lo | hi | lo_hi)", .{args.embed_mode});
            return 2;
        };
        try keyer.runCli(gpa, io, .{
            .meta_run = args.run,
            .params_file = args.params_file,
            .data_dirs = args.data,
            .schedule = args.schedules orelse "blocked",
            .out_dir = out_dir,
            .d_hid = args.keyer_hid,
            .d_out = args.keyer_out,
            .embed_mode = emode,
            .keyer_chunks = args.keyer_chunks,
            .qa_views = args.keyer_qa_views,
            .strip_templates = args.keyer_strip_templates,
            .epi_bytes = args.epi_bytes,
            .steps = if (args.steps_given) args.steps else 1500,
            .batch_size = if (args.batch_given) args.batch else 128,
            .lr = args.lr,
            .wd = args.wd,
            .tau = args.keyer_tau,
            .dropout = args.keyer_dropout,
            .in_dropout = args.keyer_in_dropout,
            .target_fp = args.target_fp,
            .seed = args.seed,
            .tf32 = args.tf32,
            .fp16 = args.fp16,
        });
        return 0;
    } else if (std.mem.eql(u8, args.command, "ends")) {
        const out_run = args.out orelse {
            std.log.err("ends needs --out RUN (writes runs/RUN/{{train,val}}.ends)", .{});
            return 2;
        };
        try segments.writeEnds(gpa, io, args.run, out_run, args.batch, args.fp16, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "gradbias")) {
        const k = if (std.mem.eql(u8, args.samples, "1,16,128")) 64 else parseInt(usize, "--samples", args.samples) catch return 2;
        try gradbias.run(gpa, io, args.run, args.params_file, k, args.tau, args.sf_horizon, args.beta_m, args.beta_z, args.free_bits, args.batch, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "iwae")) {
        var list: [16]usize = undefined;
        const ks = parseList("--samples", args.samples, &list) catch return 2;
        try segments.iwae(gpa, io, args.run, ks, args.docs, args.doc_len, args.batch, args.fp16, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "probe")) {
        try segments.probe(gpa, io, args.run, args.docs, args.batch, args.fp16, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "generate")) {
        var out_buf2: [256]u8 = undefined;
        const doc_len = args.doc_len orelse 512;
        const out_path = args.out orelse try std.fmt.bufPrint(&out_buf2, "runs/{s}/gen_{d}.bytes", .{ args.run, doc_len });
        try generate.run(gpa, io, args.run, args.docs orelse 16, doc_len, args.batch, args.seed, args.fp16, out_path, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "entropy")) {
        const rule = std.meta.stringToEnum(entropy.Rule, args.rule) orelse {
            std.log.err("unknown --rule '{s}' (abs | rise)", .{args.rule});
            return 2;
        };
        try entropy.run(gpa, io, args.run, rule, args.rate, args.batch, args.fp16, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "eval")) {
        try train.evalRun(gpa, io, args.run, args.context, args.layer_window, args.bytes_path, args.doc_len, args.batch, args.fp16, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "runs")) {
        try train.listRuns(gpa, io, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "presets")) {
        try cmdPresets(gpa, out);
        return 0;
    } else if (std.mem.eql(u8, args.command, "sample")) {
        try cmdSample(gpa, out, cfg, args);
    } else if (std.mem.eql(u8, args.command, "score")) {
        const rc = try cmdScore(gpa, io, out, cfg, args, threads);
        if (rc != 0) return rc;
    } else if (std.mem.eql(u8, args.command, "perf")) {
        if (cfg.doc_lexicon) {
            std.log.err("perf: not supported for per-document lexicon sources", .{});
            return 2;
        }
        try cmdPerf(gpa, io, out, cfg, args, threads);
    } else {
        try out.writeAll(usage);
        return if (std.mem.eql(u8, args.command, "help")) 0 else 2;
    }
    try perf.report(io, out);
    return 0;
}

/// Apply `name=value` pairs (comma-separated) to the numeric fields of a source config.
fn applyOverrides(cfg: *source.Config, text: []const u8) !void {
    var it = std.mem.splitScalar(u8, text, ',');
    outer: while (it.next()) |tok| {
        const eq = std.mem.indexOfScalar(u8, tok, '=') orelse {
            std.log.err("--set: expected name=value, got '{s}'", .{tok});
            return error.InvalidArgs;
        };
        const name = std.mem.trim(u8, tok[0..eq], " ");
        const val = std.mem.trim(u8, tok[eq + 1 ..], " ");
        const info = @typeInfo(source.Config).@"struct";
        inline for (info.field_names, info.field_types) |fname, T| {
            switch (@typeInfo(T)) {
                .int => if (std.mem.eql(u8, name, fname)) {
                    @field(cfg, fname) = try parseInt(T, "--set", val);
                    continue :outer;
                },
                .bool => if (std.mem.eql(u8, name, fname)) {
                    @field(cfg, fname) = std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
                    if (!@field(cfg, fname) and !std.mem.eql(u8, val, "0") and !std.mem.eql(u8, val, "false")) {
                        std.log.err("--set: {s} expects true/false", .{fname});
                        return error.InvalidArgs;
                    }
                    continue :outer;
                },
                .float => if (std.mem.eql(u8, name, fname)) {
                    @field(cfg, fname) = std.fmt.parseFloat(T, val) catch {
                        std.log.err("--set: invalid number '{s}' for {s}", .{ val, fname });
                        return error.InvalidArgs;
                    };
                    continue :outer;
                },
                else => {},
            }
        }
        std.log.err("--set: unknown numeric source parameter '{s}'", .{name});
        return error.InvalidArgs;
    }
}

fn cmdPresets(gpa: std.mem.Allocator, out: *Io.Writer) !void {
    try out.print("{s:<14} {s:>3} {s:>3} {s:>4} {s:>5} {s:>6} {s:>7} {s:>8} {s:>6} {s:>6}  {s}\n", .{
        "preset", "R", "T", "lex", "rep", "noise", "len3", "syl len", "slots", "window", "description",
    });
    for (source.Config.presets) |p| {
        const c = p.cfg;
        var src = try source.Source.build(gpa, c, 1);
        defer src.deinit();
        var len3_buf: [16]u8 = undefined;
        var syl_buf: [16]u8 = undefined;
        var slot_buf: [16]u8 = undefined;
        try out.print("{s:<14} {d:>3} {d:>3} {d:>4} {d:>5.2} {d:>6.2} {s:>7} {s:>8} {s:>6} {d:>6}  {s}\n", .{
            p.name,
            c.n_regimes,
            c.n_topics,
            c.lexicon_size,
            c.repeat_prob,
            c.noise_prob,
            try std.fmt.bufPrint(&len3_buf, "{d}-{d}", .{ @as(u32, @intFromFloat(c.regime_len_mean_min)), @as(u32, @intFromFloat(c.regime_len_mean_max)) }),
            try std.fmt.bufPrint(&syl_buf, "{d}-{d}", .{ c.syllable_len_min, c.syllable_len_max }),
            try std.fmt.bufPrint(&slot_buf, "{d}-{d}", .{ c.motif_slots_min, c.motif_slots_max }),
            src.max_motif_len,
            p.description,
        });
    }
    try out.writeAll("\nR = regimes, T = topics, lex = lexicon size, rep = key repeat probability, len3 = mean regime length\n" ++
        "range in motifs, window = max motif length in bytes (model seed 1).\n");
}

/// Print documents with the true hierarchy: '.' syllable boundary, ' ' motif boundary,
/// new line + [Rr] regime boundary. Noise bytes are upper-cased, repeated key motifs get '*'.
fn cmdSample(gpa: std.mem.Allocator, out: *Io.Writer, cfg: source.Config, args: Args) !void {
    var src = try source.Source.build(gpa, cfg, args.model_seed);
    defer src.deinit();
    const n_docs = args.docs orelse 3;
    const N = args.doc_len orelse 400;
    const bytes = try gpa.alloc(u8, N);
    defer gpa.free(bytes);
    const labels = try gpa.alloc(sampler.Label, N);
    defer gpa.free(labels);
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();
    var fw = try forward.Forward.init(gpa, &lay);
    defer fw.deinit();

    for (0..n_docs) |d| {
        var rng = Rng.derive(args.data_seed, 1, d); // same documents as the val split
        const res = if (cfg.doc_lexicon) try doclex.sampleDoc(&src, gpa, &rng, bytes, labels, null) else sampler.sampleDoc(&src, &rng, bytes, labels, null);
        const exact = if (cfg.doc_lexicon) (try doclex.score(&src, gpa, bytes, null, null)).bits else fw.run(bytes, null).bits;
        const nf: f64 = @floatFromInt(N);
        try out.print("--- doc {d}: true {d:.4} bits/byte, joint {d:.4} bits/byte\n", .{ d, exact / nf, res.bitsJoint() / nf });
        for (bytes, labels, 0..) |b, l, i| {
            if (l.flags & sampler.flag_regime_start != 0) {
                if (src.cfg.n_topics > 1) {
                    if (i > 0 and labels[i - 1].flags & sampler.flag_end_l4 != 0) try out.writeAll("\n--- topic switch");
                    try out.print("\n[T{d} R{d}] ", .{ src.topicOf(l.regime), src.regimeOf(l.regime) });
                } else try out.print("\n[R{d}] ", .{l.regime});
            }
            const c = if (l.flags & sampler.flag_noise != 0) std.ascii.toUpper(b) else b;
            try out.writeByte(c);
            if (l.flags & sampler.flag_end_l2 != 0) {
                if (l.flags & sampler.flag_repeat != 0) try out.writeByte('*');
                try out.writeByte(' ');
            } else if (l.flags & sampler.flag_end_l1 != 0) {
                try out.writeByte('.');
            }
        }
        try out.writeAll("\n\n");
    }
}

fn cmdScore(gpa: std.mem.Allocator, io: Io, out: *Io.Writer, cfg: source.Config, args: Args, threads: usize) !u8 {
    const path = args.bytes_path orelse {
        std.log.err("score requires --bytes FILE", .{});
        return 2;
    };
    const data = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(data);
    var src = try source.Source.build(gpa, cfg, args.model_seed);
    defer src.deinit();
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();

    const N = args.doc_len orelse 4096;
    const n_docs = std.math.divCeil(usize, data.len, N) catch 0;
    const bits = try gpa.alloc(f64, n_docs);
    defer gpa.free(bits);
    const fws = try gpa.alloc(forward.Forward, threads);
    defer gpa.free(fws);
    var n_fw: usize = 0;
    defer for (fws[0..n_fw]) |*f| f.deinit();
    while (n_fw < threads) : (n_fw += 1) fws[n_fw] = try forward.Forward.init(gpa, &lay);

    const Ctx = struct {
        data: []const u8,
        n: usize,
        bits: []f64,
        fws: []forward.Forward,
        src: *const source.Source,
        fn run(c: *const @This(), i: usize, w: usize) void {
            const lo = i * c.n;
            const hi = @min(c.data.len, lo + c.n);
            c.bits[i] = if (c.src.cfg.doc_lexicon)
                (doclex.score(c.src, std.heap.smp_allocator, c.data[lo..hi], null, null) catch {
                    c.bits[i] = std.math.nan(f64);
                    return;
                }).bits
            else
                c.fws[w].run(c.data[lo..hi], null).bits;
        }
    };
    const ctx: Ctx = .{ .data = data, .n = N, .bits = bits, .fws = fws, .src = &src };
    try parallel.forEach(threads, n_docs, &ctx, Ctx.run);

    try out.writeAll("doc,bytes,bits,bits_per_byte\n");
    var total: f64 = 0;
    for (bits, 0..) |b, i| {
        const len = @min(data.len, (i + 1) * N) - i * N;
        try out.print("{d},{d},{d:.6},{d:.6}\n", .{ i, len, b, b / @as(f64, @floatFromInt(len)) });
        total += b;
    }
    try out.print("# total: {d} bytes, {d:.6} bits/byte (exact, under source '{s}' model seed {d})\n", .{
        data.len, total / @as(f64, @floatFromInt(@max(1, data.len))), args.preset, args.model_seed,
    });
    return 0;
}

fn cmdPerf(gpa: std.mem.Allocator, io: Io, out: *Io.Writer, cfg: source.Config, args: Args, threads: usize) !void {
    var src = try source.Source.build(gpa, cfg, args.model_seed);
    defer src.deinit();
    var lay = try forward.Layout.init(gpa, &src);
    defer lay.deinit();
    const n_docs = args.docs orelse 64;
    const N = args.doc_len orelse 4096;
    const bytes = try gpa.alloc(u8, n_docs * N);
    defer gpa.free(bytes);
    const labels = try gpa.alloc(sampler.Label, n_docs * N);
    defer gpa.free(labels);

    const t0 = Io.Clock.awake.now(io);
    for (0..n_docs) |d| {
        var rng = Rng.derive(args.data_seed, 1, d);
        _ = sampler.sampleDoc(&src, &rng, bytes[d * N ..][0..N], labels[d * N ..][0..N], null);
    }
    const t_sample = secondsSince(io, t0);

    const fws = try gpa.alloc(forward.Forward, threads);
    defer gpa.free(fws);
    var n_fw: usize = 0;
    defer for (fws[0..n_fw]) |*f| f.deinit();
    while (n_fw < threads) : (n_fw += 1) fws[n_fw] = try forward.Forward.init(gpa, &lay);
    const bits = try gpa.alloc(f64, n_docs);
    defer gpa.free(bits);

    const Ctx = struct {
        bytes: []const u8,
        n: usize,
        bits: []f64,
        fws: []forward.Forward,
        fn run(c: *const @This(), i: usize, w: usize) void {
            c.bits[i] = c.fws[w].run(c.bytes[i * c.n ..][0..c.n], null).bits;
        }
    };
    const ctx: Ctx = .{ .bytes = bytes, .n = N, .bits = bits, .fws = fws };

    const total: f64 = @floatFromInt(n_docs * N);
    try out.print("source '{s}': {d} motif positions, window {d}, {d} contexts\n", .{
        args.preset, lay.n_pos, lay.window, src.n_states * src.cfg.lexicon_size * src.cfg.regime_len_max,
    });
    try out.print("sampler (1 thread):  {d:>9.2} MB/s\n", .{total / t_sample * 1e-6});
    for ([_]usize{ 1, threads }) |nt| {
        const t1 = Io.Clock.awake.now(io);
        try parallel.forEach(nt, n_docs, &ctx, Ctx.run);
        const dt = secondsSince(io, t1);
        try out.print("forward ({d:>2} threads): {d:>9.3} MB/s  ({d:.1} ns/byte/thread)\n", .{ nt, total / dt * 1e-6, dt * 1e9 * @as(f64, @floatFromInt(nt)) / total });
    }
    var sum: f64 = 0;
    for (bits) |b| sum += b;
    try out.print("mean true BPB over {d} docs: {d:.5}\n", .{ n_docs, sum / total });
}

fn secondsSince(io: Io, t: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) * 1e-9;
}

test {
    _ = @import("core/rng.zig");
    _ = @import("core/parallel.zig");
    _ = @import("core/json.zig");
    _ = @import("synth/source.zig");
    _ = @import("synth/doclex.zig");
    _ = @import("synth/worldstream.zig");
    _ = @import("synth/wsbench.zig");
    _ = @import("synth/sampler.zig");
    _ = @import("synth/forward.zig");
    _ = @import("synth/posterior.zig");
    _ = @import("synth/window.zig");
    _ = @import("gpu/device.zig");
    _ = @import("model/config.zig");
    _ = @import("model/ref.zig");
    _ = @import("model/gpt.zig");
    _ = @import("model/chunks.zig");
    _ = @import("model/ops.zig");
    _ = @import("synth/lagoracle.zig");
    _ = @import("model/stack.zig");
    _ = @import("model/fastmem.zig");
    _ = @import("model/auxpred.zig");
    _ = @import("model/bdet_config.zig");
    _ = @import("model/ref_bdet.zig");
    _ = @import("model/bdet.zig");
    _ = @import("model/hpgm_config.zig");
    _ = @import("model/ref_hpgm.zig");
    _ = @import("model/hpgm.zig");
    _ = @import("model/segments.zig");
    _ = @import("model/gradbias.zig");
    _ = @import("model/train.zig");
    _ = @import("model/episodic.zig");
    _ = @import("model/keyer.zig");
    _ = @import("model/controller.zig");
    _ = @import("model/addon.zig");
    _ = @import("model/online.zig");
    _ = @import("model/recall.zig");
}
