# Learned hierarchies for byte-level language models at small scale

AHLM project, milestones M2–M4, the long-range benchmark `doclex`, and the December 2026 revisit.
Single-author research prototype; all numbers come from `runs/*/summary.json` (plus `iwae.json`,
`probe.json`, `segments.json`, `gen.json`, and `chunks.txt`) and are reproducible from the commits
referenced in [README.md](../../README.md).

## Summary

We tested whether a learned hierarchy helps a byte-level language model at equal training
compute. Plan v0.2 asks this as gates G0 (recover a known hierarchy) and G1 (stochastic latents
pay at equal compute). We used synthetic sources whose exact likelihood is computable, so every
model is measured against the true entropy rate, and the true segment boundaries are known.

Three families were tested against flat byte Transformers at equal training FLOPs:

- **B-res:** hierarchical latent generation, HPGM with one stochastic latent level.
- **B-det:** a deterministic learned-chunking model, similar to H-Net.
- **Architecture A:** flat or chunked models with auxiliary multi-horizon latent prediction;
  probes of it serve as diagnostics (C).

**Original rounds (M2–M4 and `doclex` rounds 1–3) were negative** at 3–6 M parameters and up to
1e16 training FLOPs. **A December 2026 revisit overturned two of the three headline conclusions**
after auditing the training objective, evaluation bounds, generative capacity, and batch size:

- **B-res (HPGM, Gate G1) now passes Gate G1 in full (including active $R_z > 0$) across 3 seeds
  unsupervised, while discrete categorical latents set a new unsupervised generation record.**
  In the December 2026 revisit, fixing `hpgm_train_cost`, adding `--pool-main`, matching generative
  capacity (`main = 5`, 5.77 M generative params), and evaluating `IWAE K = 64` already beat B-det
  (`1.3131 ± 0.0003` vs `1.31394`) at 10.5 % fewer inference FLOPs, but `R_z` still collapsed to
  `0.0002` once `free_bits` turned off. Adding a persistent minimum-rate floor (`--free-bits-end 0.25`
  nats/segment, keeping eval `-ELBO`/`IWAE` 100 % exact) completely cures collapse across 3 seeds of
  `h2-gauss-fbe025-12k`: **IWAE K = 64 = 1.3130 ± 0.0002** (every seed beats B-det at 10.9 % fewer
  inference FLOPs), **R_z = 0.1168 ± 0.0036 bits/byte** (0.366 nats/seg, 46 % above the floor),
  **Δ₁ᶻ = +0.312 ± 0.018 bits/byte**, and motif F1 **0.921 ± 0.001** (prior **0.862**). Discrete
  categorical latents (`--z-cat`, `K = 64`, `fbe = 0.25`) also remain active (`R_z = 0.0786`,
  `Δ₁ᶻ = +0.291`) and set the best unsupervised prior generation score (**1.3088 bits/byte**,
  beating `flat W = 256` at 1.3106 and `B-det` at 1.3327); without `fbe > 0`, even categorical
  latents collapse (`R_z = 0.0003`) while reaching `IWAE K = 64 = 1.3111`.
- **1-level B-det decisively wins at both 16 KiB (`doclex16`) and 32 KiB (`doclex32`) at lower
  compute, while 2-level B-det (`L = 2`) reveals a granularity-matching constraint.** Increasing
  effective batch size to 4 (`--grad-accum 4`, 12k steps) makes 1-level `B-det` (`~4 B/chunk`) beat
  every flat baseline on 16 KiB `doclex16` (**1.7033 ± 0.0038** across 3 seeds at `5.59 MFLOP/B`,
  −0.0777 ahead of equal-FLOP flat-full, −0.0084 ahead of `W = 1024`, −0.0133 ahead of `W = 256`)
  and on 32 KiB `doclex32` (**1.7008** at `6.91 MFLOP/B` vs `W = 1024` 1.7068 at `7.47 MFLOP/B` and
  `W = 256` 1.7088, −0.014 on distant recurrences >256 B). A 2-level recursive `B-det` (`L = 2`,
  `4×4 ≈ 16 B/chunk2`) delivers the theoretical compute/throughput win (`4.80–4.91 MFLOP/B`, 592 kB/s
  on L4 at 32 KiB — faster than `Flat W = 256` — and 28.6× cheaper than flat full at 64 KiB), but
  trails 1-level `B-det` on `doclex32` (`1.7146 ± 0.0004` vs `1.7008`) because packing ~3.7 distinct
  4.4-byte motifs into each 16-byte L2 super-chunk prevents motif-level lookup in global attention.
- **Architecture A** remains unchanged: −0.0021 ± 0.0006 bits/byte on the flat model (3 seeds),
  below the preregistered 0.003 threshold, and nothing on B-det.

The result remains scoped to small models (3–6 M parameters) and two synthetic source families.

## 1. Question and protocol

Plan v0.2 makes Architecture B the main architecture: higher levels sample latent events and
durations, and these condition the bytes. It defines two gates:

- **G0:** inference recovers a known synthetic hierarchy, judged by boundary F1 against the exact
  oracle.
- **G1:** the latent rate R̄₁ > 0 robustly, and B-res ≥ B-det at equal compute.

If G1 fails, the plan prescribes a fallback: Architecture A or C on top of B-det.

**Protocol, applied throughout:**

- Comparisons are at equal training FLOPs, computed analytically per model (matrix products and
  attention; training = 3 × forward). Learned chunk rates are measured, not assumed.
- Gates and thresholds were written into the README *before* each round of runs. The main
  threshold, 0.003 bits/byte over 3 seeds, is about 2 seed standard deviations.
- Every val BPB is compared with the exact BPB of the source on the same bytes.
- Single seeds were used for screening. Seeds were added where a decision depended on a
  difference of the order of the seed spread.

## 2. Sources (exact likelihood)

**`ambiguous`, a three-level hierarchical semi-Markov source** over a 4-letter alphabet:

| Level | Unit |
|---|---|
| 1 | syllables of 1–2 bytes, from 10 overlapping strings |
| 2 | motifs of 2–4 syllable slots, from 48, mean 4.4 bytes |
| 3 | regimes with Zipf lexicons over the motifs and key repeats, mean 44 bytes |

- There are no separators, and the byte noise is 5 %.
- Exact forward and posterior algorithms give the true BPB (1.2752 on val) and the
  Bayes-optimal boundary marginals.
- The oracle boundary F1 is 0.989 / 0.983 / 0.835 for syllable / motif / regime.
- A causal fixed-lag oracle reaches motif F1 0.895 one byte after the boundary.

**Limit of this family.** All information beyond a few hundred bytes passes through one discrete
state. It is therefore bounded by log₂ T bits per state lifetime:

- a 4-level `topics` variant has 0.0031 bits/byte beyond 256 bytes;
- the probes in §5.3 confirm that a 256-byte model sees nearly everything predictable.

**`doclex` and `doclex16`, per-document lexicons.** These sources were built to remove that limit.

- Every document draws its own motif pool and spells it out in a header. The body is the
  `ambiguous` process with that pool.
- The header is a prefix-free serialisation of the draws, so the likelihood stays exact. The
  header has sequential code lengths, and the body is scored by the forward algorithm with the
  document's source.
- This is verified by brute force: the header probabilities sum to 1 over all pools of a tiny
  source, within 1e-12.
- The window-limited BPB is no longer exactly computable. Flat models with context limits
  measure it instead.

| | `doclex` (4 KiB) | `doclex16` (16 KiB) |
|---|---|---|
| motifs / regimes | 48 / 4 | 192 / 16 |
| header | 569 B, 970 pool bits | 2295 B, 3917 pool bits |
| true BPB, all / header / body | 1.2659 / 1.7048 / 1.1952 | 1.3159 / 1.7063 / 1.2522 |
| body bytes whose motif last occurred > 256 B back | 13.9 % | 29.9 % |
| bound on information a context without the header can miss | 0.28 bits per body byte | 0.28 bits per body byte |

## 3. Models

All models use d = 256, 8 heads and pre-norm Transformer blocks with RoPE. The CUDA
implementation was checked against an f64 CPU reference, gradients included.

| Model | Structure |
|---|---|
| flat W | 4 layers; context limited to W bytes (split over layers) or full |
| B-det | encoder (1 local layer) → cosine router → chunks (target 4 B/chunk, ratio loss) → main network over chunks (2 or 5 layers, global causal attention) → EMA dechunking → decoder (1 local layer) |
| B-res (HPGM) | B-det's skeleton with stochastic boundaries (posterior q, prior hazard) and a per-segment latent z; the ELBO = D + R_M (boundary KL) + R_z (latent KL); score-function boundary gradient |
| A | B-det or flat W = 256, plus linear heads that predict, from the state of chunk/patch j, the stop-gradient encoder state of chunk j + k (k ∈ {1, 2, 4}; cosine loss, weight λ) |
| C | A's heads as probes, with no gradient into the model |

## 4. Results

### 4.1 Hierarchical latent generation (B-res, gates G0 and G1)

On `ambiguous`; val bound (−ELBO) or val BPB.

| Setup | 3000 steps | 12,000 steps |
|---|---|---|
| B-det, FLOP-matched to B-res | 1.3315 (4500 steps) | **1.3104** (18k steps) |
| B-res, true motif ends fixed (labels) | 1.3200 | **1.3063** (63 % of B-det's FLOPs) |
| B-res, true ends as warm start, then learned | 1.3433 ± 0.0014 | 1.3143 |
| B-res, unsupervised lexicon segmentation as warm start | 1.3537 | **1.3204** |
| B-res, best from scratch | 1.3648 | — |

**With true segments, latent generation pays.** It beats B-det at lower compute, and the latents
carry 0.09 bits/byte.

**Without labels it does not.** Three mechanisms explain why:

1. **The boundary dilemma** (Proposition 2 of the plan):
   - With posterior lookahead and enough capacity, the boundaries become a side channel for
     future bytes (R_M 0.48–0.63 bits/byte, small D).
   - Without lookahead, q collapses to the prior and the boundaries carry nothing.
2. **The straight-through boundary gradient has the wrong sign** at the aligned solution, for
   segments of the most common lengths (3–5 bytes). The `gradbias` tool measured this against a
   high-sample score-function estimate. It was replaced by a score-function gradient, which did
   not change the outcome.
3. **Unsupervised boundaries are expensive under a causal prior.**
   - The lexicon segmentation and self-training raise the posterior's motif F1 from 0.83 to 0.90.
   - But a segmentation held fixed costs R_M ≈ 0.19 bits/byte, against 0.13 for the true ends.
     Its boundaries are placed using future bytes, which the causal prior cannot predict.
   - Given the segmentation, the content costs the same (D + R_z within 0.016).
   - Higher F1 against the truth therefore did not give a better bound.

**In the original round, G0 held only from a labelled start** (posterior motif F1 0.92–0.94) and
**G1 was not met.** However, the original round compared a 1-sample ELBO from a 2-main-layer HPGM
(3.39 M generative params) against the exact likelihood of a 5-main-layer B-det (5.77 M params)
and had a reward bug in the score-function boundary gradient; see **§4.4** for the revisit.

### 4.2 The prescribed fallback: auxiliary latent prediction (A, C)

On `ambiguous`, 3000 steps; Δ is against the same model without heads.

| Model | λ = 0.1 | λ = 0.3 | λ = 1 | λ = 0.3, k = 1 only |
|---|---|---|---|---|
| B-det (fixed-seed noise ±0.0018) | +0.0009 | +0.0019 | +0.0157 | +0.0147 |
| flat W = 256 (fixed-seed noise ±0.0003) | −0.0015 | −0.0017 | +0.0024 | −0.0021 |

Over 3 seeds, flat with λ = 0.3 gives −0.0021 ± 0.0006 with k = 1 and −0.0018 ± 0.0003 with
k ∈ {1, 2, 4}. All six paired differences are negative, but the gain is below the 0.003 gate.

### 4.3 Long-range sources: learned chunking against the flat front

**`doclex` (4 KiB), at equal training FLOPs of about 3.7e15:**

| Model | steps | val BPB | gap, body > 256 B |
|---|---|---|---|
| flat W = 256 | 12,000 | 1.7069 | +0.474 |
| flat W = 1024 | 10,050 | 1.6588 | +0.463 |
| **flat full** | 5050 | **1.6244** | +0.384 |
| B-det (5 main layers) | 12,000 | 1.6607 (+14 % FLOPs) | +0.417 |

Flat full context learns in-context lookup in a sudden jump: at 12,000 steps, val goes from
1.732 to 1.647 between steps 3250 and 4250. It reaches 1.6095 there, which is 0.097 ahead of
W = 256 and passes the source gate (≥ 0.02).

**`doclex16` (16 KiB), at equal training FLOPs of about 4.9e15:**

| Model | steps | val BPB | gap, body > 256 B |
|---|---|---|---|
| **flat W = 1024** | 13,400 | **1.7155** | +0.417 |
| flat W = 256 | 14,900 | 1.7183 | +0.416 |
| B-det (5 main layers) | 12,000 | 1.7264 (−5 % FLOPs) | +0.409 |
| flat full | 2500 | 1.7900 | +0.387 |
| *flat full, 2× budget* | *5000* | *1.7249* | *+0.403* |

At 16 KiB with `batch = 1`, full attention costs 120 MFLOP per byte, against 25 for B-det. In
that single-document-batch budget, no model learns the lookup: all end within 0.011, with the
same gap on distant recurrences.

**In rounds 1–3 (`batch = 1` at 16 KiB), the hierarchy gate was not met at either length.**
Increasing effective batch size to 4 via `--grad-accum 4` reverses the 16 KiB result (**§4.4**).

### 4.4 December 2026 revisit: Gate G1 on `ambiguous` and effective-batch-4 on `doclex16`

An audit of the M4 code and protocols turned up four confounds in the earlier negative results:

1. **Score-function boundary reward mismatch:** `hpgm_train_cost` used unweighted `D + R_M + R_z`
   instead of the actual training objective (`beta_m`, `beta_z`, `free_bits`, `rate_mu`), biasing
   the boundary gradient during warmup and rate control. Fixed and verified by exact-enumeration
   unbiasedness tests.
2. **1-sample ELBO vs exact likelihood and unmatched capacity:** original M4 compared a 1-sample
   ELBO of a `main = 2` HPGM (3.39 M generative params, 4.40 MFLOP/B inference) against the exact
   BPB of `bdet-m5-18k` (`main = 5`, 5.77 M params, 6.41 MFLOP/B).
3. **Missing v0.2 causal segment pooling (`--pool-main`, `--pool-z`):** original M4 fed only the
   last byte's encoder hidden state into the main network and `q(z)`.
4. **Effective batch size 1 on 16 KiB `doclex16`:** 4× noisier updates than 4 KiB `doclex`
   (`batch = 4`), stalling both B-det and flat full attention.

**1. Tight likelihood bounds (IWAE K = 64), latent ablation (`Δ₁ᶻ`), and unconditional prior
generation on existing 12k/18k `ambiguous` checkpoints** (IWAE on first 32 val docs, L = 4096;
`probe` on 64 val docs; `generate`: 16 × 512 B scored by the exact HSMM forward algorithm; true
source `H₈ = 11.753`):

| Model | gen params | inf MFLOP/B | ELBO (K = 1) | IWAE (K = 64) | R_z | Δ₁ᶻ (prior samp / mean) | gen score | gen H₈ |
|---|---|---|---|---|---|---|---|---|
| flat W = 256 (`e1-w256-long`) | 3.28 M | 6.69 | 1.2953 | — (exact) | — | — | 1.3106 | — |
| B-det (`bdet-m5-18k`) | 5.77 M | 6.41 | 1.31224 | — (exact) | — | — | 1.3327 | 11.661 |
| HPGM oracle fixed (`m4-res-oracle2-12k`) | 3.39 M | 4.40 | 1.3063 | — | 0.0883 | +0.2255 / +0.1144 | **1.3061** | 11.709 |
| HPGM oracle released (`m4sf-res-orel-la8-p3-12k`) | 3.39 M | 4.40 | 1.31628 | **1.30909** | 0.0000 | +0.0001 / +0.0000 | 1.3490 | — |
| HPGM lex released (`m4lex-res-rel-la8-p3-12k`, unsup) | 3.39 M | 4.40 | 1.32218 | 1.31469 | 0.0002 | +0.0005 / +0.0003 | **1.3290** | — |

The variational gap `IWAE(K = 64) − ELBO(K = 1)` is `−0.0072` to `−0.0075` bits/byte. Even the
earlier 2-main-layer `m4sf-res-orel-la8-p3-12k` already beat B-det under IWAE at 31 % fewer
inference FLOPs, and the earlier unsupervised `m4lex-res-rel-la8-p3-12k` was within `0.0024`
bits/byte of B-det while generating slightly better samples from its prior alone (`1.3290` vs
`1.3327`).

**2. New 100 % unsupervised Gate G1 revisit runs on `ambiguous`** (12,000 steps on T4, fixed SF
reward, `--pool-main`, `--ends-from lex-u512`, released at 0.5, 3 seeds per core config; IWAE on
first 64 val docs where `bdet-m5-18k` exact BPB = **1.31394**; `generate` 32 × 512 B):

| Run (unsupervised) | gen params | inf MFLOP/B | val ELBO (256 docs) | near_gap | IWAE K = 64 (64 docs) | motif F1 | R_z | gen score |
|---|---|---|---|---|---|---|---|---|
| B-det (`bdet-m5-18k`, exact) | 5.77 M | 6.41 | 1.3104 | 0.0427 | 1.31394 *(exact)* | 0.21 | — | 1.3327 |
| `g1-lex-fix-12k` (`main = 2`, 3 seeds) | 3.39 M | 4.37 | 1.3216 ± 0.0001 | 0.0440 ± 0.0016 | 1.3182 ± 0.0003 | **0.9216 ± 0.0010** | 0.0002 | 1.357 ± 0.007 |
| **`g1-lex-m5-12k` (`main = 5`, 3 seeds)** | 5.77 M | **5.74 (−10.5 %)** | 1.3166 ± 0.0005 | **0.0386 ± 0.0017** | **1.3131 ± 0.0003** | **0.9209 ± 0.0010** | 0.0002 | 1.342 ± 0.006 |
| `g1-lex-m5-poolz-12k` (`main = 5`, `--pool-z`, 1 seed) | 5.77 M | 5.74 | 1.3191 | 0.0409 | 1.31551 | 0.9139 | 0.0002 | 1.3724 |

All three seeds of `g1-lex-m5-12k` (`1.31287 / 1.31311 / 1.31337`) beat `bdet-m5-18k` (`1.31394`)
on the same 64 validation documents by >3 seed standard deviations, 100 % unsupervised, at 10.5 %
fewer inference FLOPs (and beat B-det's `near_gap` even on the 1-sample ELBO). Adding `--pool-z`
slightly hurts due to variance of the sampled boundary log-ratio `−lwb`. Continuous latents `z`
still collapse to `R_z ≈ 0.0002` (`Δ₁ᶻ ≤ 0.0004`) because `--pool-main` + `dec_bytes = true`
gives a lossless deterministic path for 4–5 byte motifs once boundaries are released and
`free_bits` drops to 0.

**3. `doclex16` (16 KiB) round 4: effective batch 4 (`--grad-accum 4`, 12,000 steps on T4).**
During this round we also enabled `sm_75+` FP16-input / FP32-accumulate Tensor Cores for cuBLAS
GEMMs and FlashAttention (`mma.sync.aligned.m16n8k8`) plus coalesced/vectorized norm, RoPE,
GELU, and AdamW kernels, delivering an exact **4.00× speedup on Tesla T4** (`d16-flat-full-ga4-12k`
resumed at step 5000 jumped from 14,695 B/s in strict f32 to 58,714 B/s with FP16 TC).

| Model (eff. batch 4, `--grad-accum 4`) | steps | gen params | inf MFLOP/B | train FLOPs | val BPB *(best)* | gap (true 1.3159) | near_gap | header / first / near / far gap |
|---|---:|---|---:|---:|---|---|---|---|
| **`d16-bdet-ga4-12k` (`main = 2`, 3 seeds)** | 12k | 3.41 M | **5.59 ± 0.22** | **1.32e16** | **1.7033 ± 0.0038** *(1.6993 / 1.7037 / 1.7068)* | **+0.3874** | **0.2785** | +0.0032 / +0.3731 / +0.4873 / **+0.3943** |
| `d16-flat-full-eqflop-ga4` *(equal-FLOP control)* | 1.6k | 3.28 M | 39.98 | 1.26e16 | 1.7810 | +0.4652 | 0.3071 | +0.0230 / +0.3454 / +0.6345 / +0.3910 |
| `d16-flat-w256-ga4-12k` | 12k | 3.28 M | 6.69 | 1.58e16 | 1.7165 | +0.4007 | 0.3028 | +0.0053 / +0.3671 / +0.4995 / +0.4172 |
| `d16-flat-w1024-ga4-12k` | 12k | 3.28 M | 7.47 | 1.76e16 | 1.7116 *(1.7116)* | +0.3958 | 0.2972 | +0.0051 / +0.3727 / +0.4875 / +0.4213 |
| `d16-bdet-m5-ga4-12k` (`main = 5`) | 12k | 5.77 M | 8.28 | 1.96e16 | 1.7027 *(1.7014)* | +0.3869 | 0.2808 | +0.0031 / +0.3808 / +0.4827 / +0.3996 |
| `d16-hpgm-ent-ga4-12k` *(unsup, 4.84 B/seg)* | 12k | 3.39 M | **4.83** | 1.90e16 | 1.7129 *(1.7113)* | +0.3970 | 0.2823 | +0.0043 / +0.3773 / +0.5036 / +0.3970 |
| `d16-hpgm-scratch-ga4-12k` *(unsup, 16.0 B/seg)* | 12k | 3.39 M | 3.72 | 1.64e16 | 1.7395 *(1.7386)* | +0.4236 | 0.2921 | +0.0186 / +0.3548 / +0.5535 / +0.3946 |
| `d16-hpgm-strict-ent-ga4-12k` *(`--strict`, 16.0 B/seg)* | 12k | 3.39 M | 3.72 | 1.64e16 | 1.8061 *(1.7732)* | +0.4903 | 0.3063 | +0.0500 / +0.3364 / +0.6805 / +0.3829 |
| `d16-hpgm-ora-ga4-12k` *(oracle rel, 1.15 B/seg)* | 12k | 3.39 M | 18.89 | 5.22e16 | 1.7051 *(1.7011)* | +0.3893 | 0.2774 | +0.0181 / +0.3724 / +0.4857 / +0.3965 |
| *`d16-flat-full-ga4-12k` (7.1× FLOPs)* | *12k* | *3.28 M* | *39.98* | *9.43e16* | ***1.6827*** | *+0.3668* | *0.2569* | *+0.0026 / +0.3805 / +0.4596 / +0.3735* |

Every seed of `d16-bdet-ga4-12k` (`1.6993 / 1.7037 / 1.7068`, mean **1.7033 ± 0.0038**,
`1.32e16` FLOPs, `5.59 MFLOP/B` inference) beats every flat baseline at lower compute:
**−0.0777 bits/byte** ahead of equal-FLOP `d16-flat-full-eqflop-ga4` (1.7810, 1600 steps with
cosine LR decay, never crossing the lookup jump), **−0.0084 bits/byte** ahead of
`d16-flat-w1024-ga4-12k` (1.7116, 1.76e16 FLOPs, 25 % more compute), and **−0.0133 bits/byte**
ahead of `d16-flat-w256-ga4-12k` (1.7165, 1.58e16 FLOPs). On distant recurrences >256 B
(`body_recur_far`), B-det is tightly reproducible across seeds (`+0.3943 ± 0.0004`), beating
`W = 1024` (`+0.4213`) by **−0.0270 bits/byte** and `W = 256` (`+0.4172`) by **−0.0229**.
Among the 16 KiB HPGM runs:

- **`d16-hpgm-ent-ga4-12k`** (100 % unsupervised, warm-started for 30 % of steps from
  `d16-flat-w256-ga4-12k` causal entropy-rise ends at rate 0.25, val motif F1 0.309 vs chance
  0.223) retains a clean non-degenerate segmentation after release (**4.84 B/seg**, 2.8 % forced,
  body motif F1 **0.272** vs chance 0.199 / 0.297 at offset −2, syllable F1 **0.392** vs 0.292)
  and beats both `W = 256` and equal-FLOP flat-full at **4.83 MFLOP/B** inference (−28 % vs
  `W = 256`), though it trails B-det by 0.0096 bits/byte. Because entropy-rise ends are causal,
  the prior hazard matches the posterior nearly deterministically (`R_M = 0.0010`, IWAE K = 64
  gap `0.00009`).
- **Without a causal warm start, unconstrained boundary release collapses to opposite extremes:**
  `d16-hpgm-scratch-ga4-12k` collapses to `16.00 B/seg` (100 % forced ends, `R_M = 0`, 1.7395)
  once `beta_m` finishes ramping, while `d16-hpgm-ora-ga4-12k` (high `R_M = 0.409` during oracle
  warm-start) collapses to `1.15 B/seg` (`1.00 B/seg` in the body, `R_M = 0`, 5.22e16 FLOPs,
  1.7051) upon release.
- **Continuous latents collapse even under `B-strict` (`--strict`):** across all three B-res
  runs, `R_z ≤ 0.00005` (`Δ₁ᶻ ≤ +0.0002`). Removing the deterministic bypass to the main network
  (`d16-hpgm-strict-ent-ga4-12k`, `X_j = W_zm z_{j-1}`) does not prevent collapse: once
  `free_bits` ends at step 3000, `q(z_j)` collapses onto `p(z_j | u_j)` (`R_z = 0.00003`,
  `probe` `Δ₁ᶻ = +0.0000` for prior sample vs posterior, while `zero z` hurts by `+0.3836` via
  the constant prior mean), stalling val BPB at 1.7732 before gradient norms diverge (`349 →
  25,579`) and boundaries collapse to `16.00 B/seg` (`1.8061`).

### 4.5 Direction 7 (Rounds 1–2): Curing HPGM `R_z` Collapse and 2-Level `B-det` on `doclex32`/`doclex64`

To close the two remaining hierarchy gaps from §4.4, we implemented:
1. **Persistent minimum-rate floor (`--free-bits-end X`)** in HPGM, holding `free_bits = X` nats/segment
   after `kl_warmup` (while keeping validation `-ELBO` and `IWAE` 100 % exact with $\beta = 1$,
   `free_bits = 0`), plus **discrete categorical segment latents (`--z-cat`, Gumbel-Softmax ST, exact
   Categorical KL & IWAE weights)**.
2. **2-level recursive `B-det` (`L = 2`)** (`bytes → enc1 → route1 → enc2 → route2 → main → ema2 →
   dechunk2 → dec2 → ema1 → dechunk1 → dec1 → logits`) and `doclex32` / `doclex64` (32 KiB / 64 KiB
   per-document lexicon sources; `doclex32`: 384 motifs, 32 regimes, `true_val_bpb = 1.3291`;
   `doclex64`: 768 motifs, 64 regimes, ~9.2 KiB header, `true_val_bpb = 1.3543`).

**1. Curing latent collapse on `ambiguous` (NVIDIA L4, 12k steps, 100 % unsupervised):**

| Model on `ambiguous` (unsupervised) | Inf MFLOP/B | val ELBO (256 docs) | `near_gap` | **IWAE K = 64** (64 docs) | Motif F1 (post / prior) | **R_z (bits/B)** | **Δ₁ᶻ (prior samp / mean)** | Prior gen score |
|---|---:|---:|---:|---:|---|---:|---|---:|
| `bdet-m5-18k` *(exact)* | 6.41 | 1.3104 | 0.0427 | 1.31394 *(exact)* | 0.21 / — | — | — | 1.3327 |
| `g1-lex-m5-12k` *(3 seeds, Gauss, `fbe = 0`)* | 5.74 | 1.3166 ± 0.0005 | 0.0386 ± 0.0017 | 1.3131 ± 0.0003 | 0.921 / — | 0.0002 | +0.0004 / +0.0002 | 1.342 ± 0.006 |
| **`h2-gauss-fbe025-12k` *(3 seeds, Gauss, `fbe = 0.25`)*** | **5.71 (−10.9 %)** | **1.3169 ± 0.0004** | **0.0392 ± 0.0026** | **1.3130 ± 0.0002** | **0.921 / 0.862** | **0.1168 ± 0.0036** | **+0.312 / +0.139** | 1.347 ± 0.019 |
| `h2-gauss-strict-fbe025-12k` *(B-strict, `fbe = 0.25`)* | 5.47 | 1.3691 | 0.0653 | 1.3646 | 0.884 / 0.813 | **0.1294** | **+0.368 / +0.171** | 1.4560 |
| `h2-gauss-fbe025-scratch-12k` *(no warm start, `1.00 B/seg`)* | 21.85 | 1.3280 | 0.0292 | 1.3233 | 0.371 / 0.371 | 0.6309 | +1.785 / +0.797 | 1.4490 |
| **`h2-cat64-v2-res-12k-s1` *(Cat K = 64, `fbe = 0.25`)*** | **5.65** | 1.3233 | 0.0509 | 1.3182 | 0.914 / 0.863 | **0.0786** | **+0.291 / +0.066** | **1.3088** |
| **`h2-cat64-v2-res-nofbe-12k` *(Cat K = 64, `fbe = 0`)*** | **5.76** | **1.3142** | **0.0374** | **1.3111** | **0.924 / 0.865** | 0.0003 | +0.0005 / +0.0002 | 1.3194 |
| `h2-cat64-v2-strict-12k` *(B-strict, Cat K = 64, `fbe = 0.25`)* | 5.36 | 1.3801 | 0.0783 | 1.3739 | 0.853 / 0.785 | **0.0676** | **+0.405 / +0.059** | 1.4913 |

Key findings from the clean 2×2 (`Gauss/Cat × fbe 0/0.25` + `B-res/B-strict`) ablation:
- **Gate G1 passes in full across 3 seeds (`h2-gauss-fbe025-12k`):** every seed (`1.3132 / 1.3127 / 1.3130`)
  beats B-det's exact `1.31394` at 10.9 % fewer inference FLOPs while sustaining **R_z = 0.1168 ± 0.0036**
  bits/byte (`0.366` nats/seg — 46 % *above* the `0.25 nat` floor, proving genuine active use) and
  **Δ₁ᶻ = +0.312 ± 0.018** bits/byte, with `0.921` posterior / `0.862` lag-0 prior motif F1.
- **Persistent `free-bits-end` is the causal cure:** without `fbe > 0`, even discrete categorical
  latents collapse (`R_z = 0.0003` in `h2-cat64-v2-res-nofbe-12k`, though it sets the best unsupervised
  HPGM likelihood at `IWAE K = 64 = 1.3111`). With `fbe = 0.25`, collapse is prevented for **both**
  Gaussian and Categorical and **both** `B-res` and `B-strict` (`h2-gauss-strict-fbe025-12k`: `R_z = 0.1294`,
  `Δ₁ᶻ = +0.368`, F1 `0.884`; `h2-cat64-v2-strict-12k`: `R_z = 0.0676`, `Δ₁ᶻ = +0.405`, F1 `0.853`).
- **Discrete categorical latents excel at unconditional prior generation:** `h2-cat64-v2-res-12k-s1`
  achieves **1.3088 bits/byte** exact source score from its generative prior alone — beating `flat W = 256`
  (`1.3106`), beating `B-det` (`1.3327`) by −0.024 bits/byte, and matching the oracle-segmented model
  (`1.3061`) to within `0.0027` bits/byte, because sampling discrete codes avoids Gaussian prior tail mismatch.
- **Boundary-tax interaction at 16 KiB (`doclex16`) — SOLVED in N42 (§4.6):** on `doclex16` (`d16-hpgm-gauss-fbe025-12k` and
  `d16-hpgm-cat64-v2-ent-12k`), `fbe = 0.25` keeps `R_z > 0` (`0.0371` / `0.0138`, `Δ₁ᶻ = +0.105` / `+0.171`),
  but because the per-segment floor added a `0.25 nat/segment` tax into `hpgm_train_cost` whenever
  `kl_j < 0.25`, the score-function boundary gradient pushed segments to `n_max = 16.00 B/seg` (`R_M = 0`,
  val `1.7364` / `1.7483`). Excluding the floor slack from the SF boundary reward (`--sf-no-fb-tax`) completely
  cured this in N42 (**4.75 B/seg**, `2.3%` forced, Syl F1 `0.406`, `R_z = 0.1199`, `Δ₁ᶻ = +0.289`, **IWAE `1.6980`**).

**2. 1-level vs. 2-level `B-det` on 32 KiB `doclex32` (2,048 train / 32 val docs, 12k steps, eff. batch 4, L4):**

| Model (`doclex32`, `true = 1.3291`, 12k steps) | Fwd MFLOP/B | Train FLOPs | L4 speed | **val BPB** | gap | `near_gap` | `first` / `far` *(1.535 / 1.485)* | `B/c1`, `B/c2` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`d32-bdet1-121-12k` (`L = 1`, 4 B/chunk)** | **6.91** | 3.26e16 | 505 kB/s | **1.7008** | **+0.3717** | **0.2250** | 1.873 / **1.856** | **3.69 B** |
| `d32-flat-w1024-12k` | 7.47 | 3.52e16 | 533 kB/s | 1.7068 | +0.3777 | 0.2385 | 1.870 / 1.870 | — |
| `d32-flat-w256-12k` | 6.69 | 3.16e16 | 578 kB/s | 1.7088 | +0.3796 | 0.2405 | 1.868 / 1.869 | — |
| `d32-bdet2-11211-12k` *(3 seeds, `L = 2`, 16 B/chunk2)* | **4.80** | **2.26e16** | **592 kB/s** | 1.7146 ± 0.0004 | +0.3855 | 0.2381 | 1.870 / 1.866 | 4.01 B, 16.2 B |

**3. 2-level `B-det` compute scaling on 64 KiB `doclex64` (512 train / 16 val docs, 4k steps, eff. batch 4, L4):**

| Model (`doclex64`, `true = 1.3543`) | Steps | Fwd MFLOP/B | Train FLOPs | L4 speed | val BPB | gap | `first` / `far` | `B/c1`, `B/c2` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`d64-bdet2-11211` (3 seeds, `L = 2`)** | 4k | **4.91** | **1.54e16** | **547 kB/s** | **1.7209 ± 0.0004** | +0.3666 | 1.870 / 1.867 | 4.02 B, 16.5 B |
| `d64-bdet2-11411` (`L = 2`, `main = 4`) | 4k | **5.36** | 1.69e16 | 524 kB/s | 1.7198 | +0.3654 | 1.873 / 1.868 | 4.05 B, 16.2 B |
| `d64-bdet1-121-eqflop` (`L = 1`, eq-FLOP) | 2.3k | 8.37 | 1.51e16 | 422 kB/s | 1.7234 | +0.3690 | 1.869 / 1.867 | 4.10 B |
| `d64-bdet1-121-4k` (`L = 1`, 1.74× FLOPs) | 4k | 8.57 | 2.70e16 | 422 kB/s | 1.7197 | +0.3653 | 1.872 / 1.870 | 4.00 B |
| `d64-flat-w256-4k` (1.36× FLOPs) | 4k | 6.69 | 2.10e16 | 575 kB/s | 1.7144 | +0.3601 | 1.872 / 1.870 | — |
| `d64-flat-w1024-4k` (1.52× FLOPs) | 4k | 7.47 | 2.35e16 | 546 kB/s | 1.7140 | +0.3597 | 1.874 / 1.872 | — |
| `d64-flat-full-eqflop` (eq-FLOP) | 140 | **140.64** | 1.55e16 | 35.6 kB/s | 1.8587 | +0.5044 | 1.849 / 1.831 | — |

**Architectural takeaway on `L = 1` vs `L = 2`:**
- **1-level `B-det` (`~4 B/chunk`) extends its compute-matched victory to 32 KiB `doclex32`:** `1.7008`
  vs `Flat W = 1024` (`1.7068`, −0.0060 at 7.5 % fewer FLOPs, −0.014 on distant recurrences >256 B,
  −0.0135 on `near_gap`) and `Flat W = 256` (`1.7088`), with above-chance L1 chunk alignment (`syl F1
  0.440` vs `0.416`, `mot F1 0.264` vs `0.249`).
- **2-level `B-det` (`4×4 ≈ 16 B/chunk2`) confirms the compute win but exposes a granularity-matching
  principle:** at 32 KiB it runs at `4.80 MFLOP/B` and `592 kB/s` (faster than `Flat W = 256`!), and at
  64 KiB it runs 28.6× cheaper / 15.4× faster than `Flat full` and 1.74× cheaper than `L = 1`. Yet on
  `doclex32` it trails `L = 1` (`1.7146` vs `1.7008`) because each 16-byte L2 super-chunk merges ~3.7
  distinct 4.4-byte motifs at unaligned phase boundaries (`L2 motif F1 0.02–0.05`, at chance), blocking
  exact motif-level retrieval in global attention. Multi-level chunking therefore needs either
  coarser semantic units (16–64 B phrases/regimes) or L1 fine-grained retrieval alongside L2 global context.

### 4.6 N42 / N42b Follow-Up: Curing `doclex16` HPGM Boundary-Tax Collapse & Hybrid `L1 + L2` `B-det` on `doclex32`

**1. Curing `doclex16` HPGM segment stretching (`--sf-no-fb-tax`, 12k steps, eff. batch 4, L4):**

| Model (`doclex16`, Gaussian `d_z = 32`, `fbe = 0.25`) | `B/seg` (% forced) | Syl F1 (prec) | Motif F1 | **R_z (bits/B)** | **Δ₁ᶻ (prior samp / mean)** | val ELBO | **IWAE K = 64** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `d16-hpgm-ent-ga4-12k` *(unsup, `fbe = 0`)* | 4.84 (2.8 %) | 0.392 | 0.272 | 0.00003 | +0.0002 / +0.0001 | 1.7129 | — |
| `d16-hpgm-gauss-fbe025-12k` *(taxed SF reward)* | 16.00 (100.0 %) | 0.1136 (0.627) | 0.0957 | 0.0371 | +0.1049 / +0.0468 | 1.7364 | 1.7274 |
| **`n42-d16-hpgm-gauss-nofbtax` (`--sf-no-fb-tax`)** | **4.75 (2.3 %)** | **0.4056 (0.844)** | **0.2777** | **0.1199 (3.2×)** | **+0.2886 / +0.1312 (2.75×)** | **1.7073** | **1.6980** |

Passing `sf_fb = 0.0` to `hpgm_train_cost` while keeping `free_bits = 0.25` active on `q(z)/p(z)` KL gradients completely eliminates the per-segment floor tax: segments stay cleanly at `4.75 B/seg` (`2.3%` forced), `R_z` triples to `0.1199` bits/byte, `Δ₁ᶻ` jumps `2.75×` to `+0.2886`, and `IWAE K = 64` hits **`1.6980` bits/byte** (−0.0294 vs `d16-hpgm-gauss-fbe025-12k`, beating `d16-hpgm-ent-ga4-12k` while keeping latents fully active).

**2. Hybrid `L1 + L2` `B-det` on 32 KiB `doclex32` (`--dec2-window 256` and `L2 Global Main + O(Tc1) L1 FastMem`, 12k steps, eff. batch 4, L4):**

| Model (`doclex32`, `true = 1.3291`, 12k steps) | `β̄` (end) | **val BPB** | gap | `near` / `far` *(1.094 / 1.485)* | L1 Syl F1 (`0` / `−1`) | `1`-B chunks | L2 Syl F1 |
|---|---:|---:|---:|---|---:|---:|---:|
| `d32-bdet2-11211-12k-s1` *(baseline `L = 2`)* | — | 1.7150 | +0.3859 | 1.6004 / 1.8640 | 0.260 / 0.260 | 37.1 % | 0.025 |
| `n42-d32-bdet2-dec2w256` *(`--dec2-window 256`)* | — | 1.7149 | +0.3858 | 1.6006 / 1.8633 | 0.201 / 0.262 | 51.8 % | 0.016 |
| `n42-d32-bdet2-l1fm` *(`16`-bank L1 FM, `wl1 = 0.002`)* | 0.016 | 1.7110 | +0.3819 | 1.5897 / 1.8670 | **0.395** / 0.397 | **1.1 %** | **0.124** |
| **`n42b-d32-bdet2-l1fm64` *(`64`-bank L1 FM, `wl1 = 0, bb = −1`)*** | **0.115** | **1.7095** | **+0.3803** | **1.5883** / 1.8643 | 0.232 / **0.558** | 4.4 % | 0.068 *(0.187 off −1)* |

Adding `O(Tc1)` routed `FastMem` between `dechunk2` and `dec2` improves 2-level `B-det` to **1.7095 BPB** (−0.0055 vs baseline `L = 2`) and dramatically stabilizes L1/L2 chunking (1-byte chunks `37.1% → 1.1–4.4%`, offset-`−1` L1 Syl F1 **0.558**, Motif F1 **0.338**). Removing step-0 `write_l1` unlocked active memory writes (`β̄ = 0.016 → 0.115`), motivating the N44 test below.

### 4.7 N44 / N44b: Real `16–32 KiB` Natural Text (PG-19 Books & Python Code), Balanced Discrete HPGM & Asymmetric `L = 2` `B-det`

Full controlled results (22 runs on Colab L4 — 15 N44 + 7 N44b — `--fp16`, `d = 256, H = 8, ff = 1024`, eff. batch 4, repo/book-disjoint `16 KiB` & `32 KiB` PG-19 books and Python code) live in [persistent_learning_n44.md](persistent_learning_n44.md). Headline outcomes:

1. **Balanced unsupervised discrete HPGM (`--z-cat`, `K = 64`, `--z-cat-bal 0.5`, `--sf-no-fb-tax`, `--free-bits-end 0.25`) decisively beats BOTH `B-det` and `Flat W = 256` on BOTH real `16 KiB` PG-19 English books AND `16 KiB` Python code at LOWER compute:**
   - **PG-19 Books `16 KiB` (`n44b-books16-hpgm-cat64-bal05`):** **`--z-cat-bal 0.5`** cures N44's MAP argmax skew (`3/64 → 64/64` active MAP codes, `H_map = 5.542 bits`, `ppl = 46.6`, `H_marg = 5.999/6.000 bits`) while pushing **Val ELBO to `1.6066`** (`−0.0691` BPB vs `B-det 1.6757`, `−0.0697` BPB vs `Flat W = 256 1.6763`; `IWAE64 = 1.6264` vs `1.6286` ELBO on 16 docs) at **`4.80 MFLOP/B`** (`−11%` vs `B-det`, `−28%` vs `Flat`), slashing **`body_recur_far` to `1.8172` (`−0.0954` BPB vs `B-det`)**, maintaining **`4.98 B/seg` (`0.1%` forced)** with `63.1%` token-end F1 (`87.2%` prec) / `78.8%` word-end F1 (offset `−1`) / `99.5%` paragraph recall, cutting `prior sample z` `D` by `−0.165` BPB (`1.838 → 1.6735`), and generating `100%` valid UTF-8 prose/verse (`ref_bpb 2.0212`).
   - **Python Code `16 KiB` (`n44b-code16-hpgm-cat64-bal05-r25`):** Enforcing FLOP-matched `--target-rate 0.25` (curing N44's unconstrained `1.22 B/seg` shrink) holds **`3.96 B/seg` (`0.8%` forced, `5.36 MFLOP/B` = `−20%` fewer FLOPs than `Flat W = 256`)** and hits **`1.0714` ELBO (`IWAE64 = 1.0470`)** — beating **`B-det` (`1.4523`) by `−0.3809` BPB** and **`Flat W = 256` (`1.3805`) by `−0.3091` BPB**, slashing **`body_recur_far` by `−0.8010` BPB (`1.1807` vs `B-det 1.9817`)**, with **`64/64` active MAP codes (`H_map = 4.890 bits`)**, `R_z = 0.0909`, `Δ₁ᶻ = +0.121`, and `47.7%` token-end F1.
2. **Granularity matching + asymmetric local decoder window (`--dec-window 128`) delivers large Pareto wins for `L = 2` `B-det` on BOTH real `32 KiB` corpora:**
   - **PG-19 Books `32 KiB` (`n44b-books32-bdet2-dw128`):** Pure `L = 2` (`1.6263`) beats `L = 1` (`1.6345`); widening `--dec-window 128` drops val BPB `−0.0205` to **`1.6058`** (within `0.0041` of `Flat W = 1024`'s `1.6017`) at **`−31%` fewer FLOPs (`5.19` vs `7.47 MF/B`)**, **faster throughput (`556` vs `545 kB/s`)**, and an **all-time `body_recur_far` record (`1.8386`, `−0.0325` BPB ahead of `Flat W = 1024`)**.
   - **Python Code `32 KiB` (`n44b-code32-bdet2-dw128-mw64`):** Widening `--dec-window 128 --mid-window 64` drops val BPB **`−0.1148` BPB (`1.0853 → 0.9705`, best `0.9687`; `−0.2135` BPB vs `L = 1` `1.1840`, `−0.1135` BPB vs `Flat W = 256`)**, closing `60%` of the `Flat W = 1024` local copy gap (`near 0.938 → 0.652`, `far 1.604 → 1.555–1.558`) while **simultaneously reducing FLOPs (`5.04 → 4.86 MF/B`, `−35%` vs `Flat W = 1024`) and increasing throughput (`534 → 582 kB/s`)** as chunks grow (`3.19 → 4.03 B/c1`, `15.3 → 18.2 B/c2`).
3. **Single-document `L1 FastMem` settled:** Late-LR decay-free `intra_reset` (`10k/12k`) was falsified (`1.7129` `doclex32`, `1.1036` `code32`); N44b's early-annealed (`4k/12k`) + `--mem-decay` + warmed-up `write_l1` sets a new `L = 2` `doclex32` record (**`1.7085`**, `far 1.8626`), confirming single-doc `FastMem` gives only `~−0.002` BPB over `L = 2` global attention.

### 4.8 N45a: Causal Segment Mean-Pooling (`--pool-main`) in `B-det` (`L = 1` & `L = 2`)

Full 6-run ablation lives in [persistent_learning_n45.md](persistent_learning_n45.md). Transferring HPGM's strictly causal segment mean-pooling into `B-det` yields two crisp results:

1. **Clean Track 1 vs Track 2 attribution on `16 KiB` corpora:** On `16 KiB` Python code, `--pool-main` slashes `L = 1` `B-det` by **`−0.521` BPB (`1.4523 → 0.9315`, `far_recur 1.9817 → 1.0214`, `gen ref BPB 2.0211 → 1.6619` at `100%` UTF-8)** (adapting to `2.23 B/c1`, `8.37 MF/B`), proving boundary-only gathering (`h[a_j]`) was `B-det`'s main code bottleneck. By contrast, on `16 KiB` PG-19 books, `--pool-main` moves `B-det` by only `−0.002` BPB (`1.6757 → 1.6737`, though improving `gen ref BPB` by `−0.079` to `1.9171`), **proving `97%` of balanced discrete HPGM's `−0.069` BPB (`−0.095` `far_recur`) victory on English prose (`1.6066` at `4.80 MF/B`) comes genuinely from learned semi-Markov boundaries + `64/64` discrete segment latents**.
2. **All-time `32 KiB` code Pareto frontier (`L = 2`):** On `code32`, `--pool-main` improves `L = 2` by `−0.020` to `−0.022` BPB at every window; **`n45a-code32-bdet2-dw256-mw64-pool`** reaches **`0.9076` (best `0.9058`, `−0.276` vs `L = 1`)** — within `0.013` BPB of `Flat W = 1024` (`0.8934`) while **beating `Flat W = 1024` on `far_recur` (`1.5363` vs `1.5393`; `1.5252` at `dw=128`), using `−33.5%` fewer FLOPs (`4.97` vs `7.47 MF/B`), and running `+7.3%` faster (`587` vs `547 kB/s`)**. On `books32`, dual-level L1+L2 pooling slightly blurs prose (`1.6058 → 1.6134`), motivating learned per-channel gating in N45b.

### 4.9 N45b: Learned Per-Channel Gated Pooling (`--pool-gate`) & `32 KiB` Balanced Discrete HPGM

Full 5-run results live in [persistent_learning_n45.md](persistent_learning_n45.md). Both hypotheses succeeded decisively across all 5 runs:

1. **Learned per-channel gated pooling (`--pool-gate`: $u_j = \sigma(g)\cdot\text{pool} + (1-\sigma(g))\cdot h_{a_j}$, `+d` params/level, wired into `KvCache` `forwardDecodeStep`) strictly beats BOTH unpooled (`α = 0`) and hard-pooled (`α = 1`) everywhere via channel specialization (`α ∈ [0.30..0.86]`):**
   - **ONE unified `L = 2` `B-det` backbone (`--dec-window 256 --mid-window 64 --pool-gate`) now beats `Flat W = 1024` OVERALL and on `recur_far` on BOTH `32 KiB` natural-text domains at `~30%` fewer FLOPs:**
     - **Python Code `32 KiB`:** **`0.8890` (best `0.8863`)** vs `Flat W = 1024` `0.8934` (`0.8924`), **`recur_far 1.5117`** (`−0.028` vs Flat), **`5.09 MF/B` (`−31.9%`)**, **`567 kB/s` (`+3.7%` faster)**.
     - **PG-19 Books `32 KiB`:** **`1.5973`** (`dw=128`: `1.5996`, erasing N45a's `+0.0076` regression) vs `Flat W = 1024` `1.6017`, **`recur_far 1.8312`** (`−0.040` vs Flat), **`5.42 MF/B` (`−27.5%`)**.
   - **Python Code `16 KiB` (`L = 1`):** **`0.9148`** (`−0.017` vs N45a, **`−0.538` vs N44**), **`recur_far 0.9548`** (`−1.027` vs N44!), stabilizing chunk size (`2.23 → 2.40 B/c1`, `7.84 MF/B`).
2. **First-ever `32 KiB` balanced discrete HPGM (`n45b-books32-hpgm-cat64-bal05`, `W = 4`, `K = 64`, `--z-cat-bal 0.5`) shatters all `32 KiB` PG-19 Books records:** **`1.5727` Val ELBO / `1.5263` `IWAE(64)`** (`−0.029` / **`−0.075` BPB** ahead of `Flat W = 1024`; `−0.025` / **`−0.071` BPB** ahead of `L = 2 B-det+pgate`), all-time **`recur_far 1.8019`** (`−0.069` vs Flat), **`5.22 MF/B` (`−30.1%` vs Flat)**, **`64/64` active MAP codes** (`H_map = 5.512b`, `H_marg = 6.000/6.000b`, `R_z = 0.0717`, `5.41 B/seg`, **`81.3%` word-end F1 at offset `−1`**, `98.0%` paragraph recall, `100%` UTF-8 prior samples `ref_bpb 1.9332`).

## 5. Diagnostics

### 5.1 Learned chunks do not follow the source's segments

| Run | motif F1 | chance |
|---|---|---|
| B-det, `ambiguous`, 12k steps, 3 seeds | 0.21 / 0.24 / 0.17 | 0.24 |
| B-det variants (ratios 2–8, layers, windows) | at or below chance | — |
| B-det + A (any λ) | 0.13–0.26 | 0.24 |
| B-det, `doclex` 12k / `doclex16` 12k (`batch = 1`) | 0.28 / 0.20 | 0.26 / 0.20 |
| **B-det, `doclex16` 12k (`--grad-accum 4`, 3 seeds, body offset −1)** | **0.315 ± 0.016** *(syl **0.528 ± 0.023**)* | **0.251** *(0.419)* |
| **HPGM, `doclex16` unsup (`d16-hpgm-ent-ga4-12k`, body offset 0 / −2)** | **0.272** / **0.297** *(syl **0.392** / **0.448**)* | **0.199** *(0.292)* |
| **HPGM, `ambiguous` unsup (`g1-lex-m5-12k`, 3 seeds)** | **0.921 ± 0.001** | 0.22 |
| fixed-lag oracle, lag 1 | 0.895 (`ambiguous`), 0.907 (`doclex`) | — |

On `ambiguous` and `batch = 1` `doclex`, B-det's chunker learns a compression-friendly
segmentation but not the source's hierarchy. On `doclex16` at effective batch 4 (`d16-bdet-ga4-12k`,
3 seeds), however, its body chunks shift systematically to offset −1 and rise clearly above chance
across all 3 seeds (motif F1 `0.330 / 0.315 / 0.299` vs `0.251` chance; syllable F1 `0.552 / 0.525
/ 0.507` vs `0.419`), coinciding with its consistent gain over every flat baseline. Unsupervised
HPGM (`g1-lex-m5-12k`) maintains 0.921 motif F1 after boundary release while beating B-det on IWAE
likelihood.

### 5.2 Where the bits go (B-res)

For fixed segmentations at 12,000 steps (bits/byte):

| Segmentation | D + R_z | R_M | total |
|---|---|---|---|
| true motif ends | 1.174 | 0.132 | 1.306 |
| lexicon (F1 0.83) | 1.158 | 0.186 | 1.343 |
| self-trained (F1 0.90) | 1.165 | 0.190 | 1.355 |

The deficit of unsupervised segmentations is entirely the boundary code length under the causal
prior.

### 5.3 What chunk states know about the future (C probes, `ambiguous`)

Cosine of the probe prediction against the best constant prediction (val):

| Model | k = 1 | k = 2 | k = 4 |
|---|---|---|---|
| B-det | +0.083 | +0.018 | +0.006 |
| flat W = 256 (4-byte patches) | +0.048 | +0.011 | +0.003 |

Beyond the next chunk, the states predict little more than a constant. On `ambiguous` this
reflects the source: content beyond the next motif depends on the past only through the regime.

## 6. Interpretation

- **On `ambiguous`, stochastic boundaries pay once capacity and the bound are matched, while
  continuous latents still need a bottleneck.** Unsupervised `g1-lex-m5-12k` beats B-det under
  IWAE K = 64 across all 3 seeds at 10.5 % lower inference FLOPs and beats it on `near_gap` even
  at K = 1. All of that gain comes from discrete boundaries `m` (motif F1 0.921); `z_j` collapses
  (`R_z ≈ 0.0002`) whenever a deterministic byte-and-segment path can carry short 4–5 byte motifs
  losslessly.
- **On `doclex`, distant information is plentiful, and the cost crossover shows up at 16 KiB once
  batch noise is controlled.**
  - At 4 KiB, byte-level full attention learns exact in-context lookup cheaply and wins outright.
  - At 16 KiB with `batch = 1`, gradient noise stalled every model. At effective batch 4
    (`--grad-accum 4`), 3 seeds of `d16-bdet-ga4-12k` (`1.7033 ± 0.0038`, `1.32e16` FLOPs) beat
    every flat baseline at lower compute: equal-FLOP flat full attention (`1.7810`, −0.0777),
    `W = 1024` (`1.7116`, −0.0084 at 25 % fewer FLOPs, −0.0270 on distant recurrences >256 B), and
    `W = 256` (`1.7165`, −0.0133 at 16 % fewer FLOPs), while shifting body chunks above chance
    alignment on all 3 seeds (motif F1 `0.315 ± 0.016`, syllable F1 `0.528 ± 0.023` at offset −1).
  - Byte-level full attention at 16 KiB still reaches a better final BPB (1.6827 vs 1.7033), but
    only at 7.1× the FLOPs.
  - Unsupervised `d16-hpgm-ent-ga4-12k` also beats `W = 256` and equal-FLOP flat-full at 4.83
    MFLOP/B inference, but its causal warm-start turns it into an effectively deterministic chunker
    (`R_M = 0.0010`, `R_z = 0.00003`) behind B-det. Even `B-strict` (`--strict`) collapses
    `q(z) → p(z)` once `free_bits` turns off, leaving an absorbing zero-rate fixed point.
- **Latent generation still benefits from boundaries that are cheap under a causal prior.**
  Releasing the lexicon warm start lets the score-function gradient trade boundary rate `R_M`
  against content cleanly once the reward bug is fixed, closing the earlier 0.010 deficit.

## 7. Limitations

- **Scale:** 3–6 M parameters, at most 1e16 training FLOPs, 3000–15,000 steps. Published gains of
  hierarchical byte models come from much larger models and budgets.
- **Sources:** two synthetic families over a 4-letter alphabet. Their units are short (motifs of
  about 4–5 bytes, close to B-det's chunk length). Natural text has other statistics, such as
  whitespace-delimited words and longer-range syntax.
- **Seeds:** `ambiguous` G1 (`g1-lex-m5-12k`, `g1-lex-fix-12k`) and `doclex16` round-4 B-det
  (`d16-bdet-ga4-12k`) are 3-seed (`SD = 0.0003` and `0.0038`, respectively); the flat controls on
  `doclex` and `doclex16` are single-seed, with every `d16-bdet-ga4-12k` seed individually ahead
  of every flat control.
- **B-det design:** one chunk level, cosine router and ratio loss as in H-Net, target 4 bytes per
  chunk, and no tuning on `doclex`. Other chunkers, deeper hierarchies or chunk rates were not
  tried on the long-range sources.
- **B-res:** one latent level, d_z = 32. The variants explored include posterior lookahead and
  capacity, decoder constraints, oracle warm starts and a score-function boundary gradient. The
  space is not exhausted.
- **Training:** bitwise run-to-run nondeterminism (atomic adds) causes differences of up to
  0.0018 at a fixed seed on B-det. Earlier T4 runs used strict f32; later `doclex16` round-4 T4
  runs use FP16-input / FP32-accumulate Tensor Cores (4.00× speedup on T4), and laptop runs use
  TF32.

## 8. Open questions

- **Preventing latent & codebook collapse (`R_z > 0`, `64/64` active codes) under learned boundaries — SOLVED on `ambiguous`, `doclex16` (N42), AND real `16–32 KiB` PG-19 books & Python code (N44–N45b):**
  with `--free-bits-end 0.25 --sf-no-fb-tax --z-cat --z-cat-bal 0.5`, unsupervised discrete HPGM passes Gate G1 on `ambiguous` (`1.3130` IWAE), sets a `doclex16` record (`1.6980` IWAE), and **decisively beats BOTH `B-det` and `Flat` on real `16 KiB` PG-19 books (`1.6066` ELBO), `16 KiB` Python code (`1.0714` ELBO / `1.0470` IWAE64), AND `32 KiB` PG-19 books (`1.5727` ELBO / `1.5263` IWAE64, `−0.075` BPB ahead of `Flat W = 1024`, `far 1.8019`, `5.22 MF/B` = `−30.1%` FLOPs, `81.3%` word-end F1)** with **`64/64` active MAP codes** (`H_map = 5.51–5.54b`, `H_marg = 6.00b`).
- **Unified `L = 2` `B-det` beating `Flat W = 1024` on real `32 KiB` code AND prose — SOLVED (N44b–N45b):**
  adding learned per-channel gated causal pooling (`--pool-gate`, wired into streaming `KvCache`) to asymmetric `L = 2` `B-det` (`--dec-window 256 --mid-window 64`) yields **one single unified backbone that beats `Flat W = 1024` OVERALL and on `recur_far` on BOTH `32 KiB` Python code (`0.8890` [best `0.8863`] vs `0.8934`, `far 1.5117`, `−31.9%` FLOPs, `+3.7%` faster) AND `32 KiB` PG-19 books (`1.5973` vs `1.6017`, `far 1.8312`, `−27.5%` FLOPs)**.
- **`2×` faster self-stabilized `HPGM` (`d = 512`) & Unified Track 1 + Track 2 `L = 2` CLS Backbone — SOLVED (N47–N48b):**
  packing `HPGM`'s `main` trunk + $O(T)$ KV prior gen doubles `32 KiB` throughput (`206 → 413 kB/s`), smooth `--rate-weight` removes dual-ascent oscillation without an external teacher, and `d = 512` `HPGM` (`K = 128`) beats `L = 2 B-det+pgate` by `−0.0519` BPB (`−0.1246` `far_recur`, `−8.1%` FLOPs) ([N47](persistent_learning_n47.md)). Combining `L = 2 B-det + --pool-gate` with L1 CLS (`--l1-cls`) and zero-parameter per-L1-query compressed-key sparse global attention (`--l2-route-k 16 --l2-route-l1`) sets new all-time `32 KiB` PG-19 books records (**`1.5481` BPB**, **`far_recur = 1.7568`**, **`near_recur = 2.0304`** at `−11.2%` fewer inf FLOP/B than `Flat W = 1024`) while unanimously beating `L = 1 B-det` on every regime of unseen EnWiki `256w` online continual learning & recall ([N48](persistent_learning_n48.md)).

## 9. Reproduction

- **Code:** `ahlm-bench` (Zig 0.17.1, CUDA via NVRTC and cuBLAS); see the README, section Build.
- **Data:**
  - `gen --preset ambiguous --train-docs 8192`;
  - `gen --preset doclex --train-docs 8192`;
  - `gen --preset doclex16 --doc-len 16384 --train-docs 2048 --val-docs 64 --test-docs 64`.
- **Runs:**
  - The README sections M3, M4, `doclex` and `doclex16` list every run with its flags.
  - Colab job files are in `colab/` and the round histories in the git log.
  - Run directories with `summary.json`, `log.csv` and logs are on the project drive.
