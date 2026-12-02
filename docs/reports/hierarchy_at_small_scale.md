# Learned hierarchies for byte-level language models at small scale: a negative result

AHLM project, milestones M2–M4 and the long-range benchmark `doclex`. December 2026.
Single-author research prototype; all numbers come from `runs/*/summary.json` and are
reproducible from the commits referenced in [README.md](../../README.md).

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

**No form of hierarchy paid at this scale** (3–6 M parameters, up to 1e16 training FLOPs, a T4 or
a laptop GPU):

- **B-res** beats B-det only when the true segment ends are supplied. Learned from scratch, its
  boundaries become a side channel or carry no information. The best unsupervised variant is
  0.010 bits/byte behind B-det at equal compute.
- **A** gives 0.0021 ± 0.0006 bits/byte on the flat model (3 seeds), below the preregistered
  0.003, and nothing on B-det.
- **B-det** is behind the flat compute front on every source:
  - 0.015–0.026 on the three-level source;
  - 0.036 at 4 KiB on the long-range source, where flat full attention learns in-context lookup;
  - 0.011 at 16 KiB, where no model learns the lookup within the budget.
- **Learned chunk boundaries never align with the source's segments.** B-det's motif F1 equals
  that of random boundaries in every run, while a causal fixed-lag oracle reaches 0.9.

The result is limited to small models and two synthetic source families. It does not contradict
reported gains of hierarchical byte models at much larger scale. It does show that the inductive
bias alone does not produce those gains in this regime, even when distant context carries a lot
of information.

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

**G0 held only from a labelled start** (posterior motif F1 0.92–0.94). **G1 was not met.**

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

At 16 KiB, full attention costs 120 MFLOP per byte, against 25 for B-det. In this budget, no model
learns the lookup: all end within 0.011, with the same gap on distant recurrences.

**The hierarchy gate was not met at either length.**

## 5. Diagnostics

### 5.1 Learned chunks do not follow the source's segments

| Run | motif F1 | chance |
|---|---|---|
| B-det, `ambiguous`, 12k steps, 3 seeds | 0.21 / 0.24 / 0.17 | 0.24 |
| B-det variants (ratios 2–8, layers, windows) | at or below chance | — |
| B-det + A (any λ) | 0.13–0.26 | 0.24 |
| B-det, `doclex` 12k / `doclex16` 12k | 0.28 / 0.20 | 0.26 / 0.20 |
| fixed-lag oracle, lag 1 | 0.895 (`ambiguous`), 0.907 (`doclex`) | — |

The chunker learns a compression-friendly segmentation (quality depends on the chunk rate and
capacity), but not the hierarchy. Its main network therefore attends over arbitrary 3–4-byte
pieces.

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

- **On `ambiguous`, there is little for a hierarchy to carry.** A 256-byte flat model already has
  nearly all predictable information. Any hierarchy must win on efficiency alone, and the flat
  front is hard to beat there.
- **On `doclex`, distant information is plentiful, but using it is a retrieval problem.** You
  have to find the spelling of the current motif in the header or in an earlier occurrence.
  - Byte-level full attention does this directly once it has learned the lookup. At 4 KiB this
    is affordable.
  - B-det offers cheaper global access over chunks, but its chunks are misaligned with the units
    to be retrieved. Within the budget it learns the lookup no better than local models.
  - At 16 KiB, the lookup is not learned by anyone within about 5e15–1e16 FLOPs.
- **Latent generation needs good segment boundaries that are cheap under a causal prior.**
  Learning them jointly runs into the boundary dilemma, and learning them separately produces
  boundaries that depend on the future.

## 7. Limitations

- **Scale:** 3–6 M parameters, at most 1e16 training FLOPs, 3000–15,000 steps. Published gains of
  hierarchical byte models come from much larger models and budgets.
- **Sources:** two synthetic families over a 4-letter alphabet. Their units are short (motifs of
  about 4–5 bytes, close to B-det's chunk length). Natural text has other statistics, such as
  whitespace-delimited words and longer-range syntax.
- **Seeds:** the long-range comparisons are single-seed. The deciding gaps (0.011–0.046) are 5–20×
  the measured seed spread (0.0004–0.0016 on `ambiguous`), but that spread was not re-measured on
  `doclex`.
- **B-det design:** one chunk level, cosine router and ratio loss as in H-Net, target 4 bytes per
  chunk, and no tuning on `doclex`. Other chunkers, deeper hierarchies or chunk rates were not
  tried on the long-range sources.
- **B-res:** one latent level, d_z = 32. The variants explored include posterior lookahead and
  capacity, decoder constraints, oracle warm starts and a score-function boundary gradient. The
  space is not exhausted.
- **Training:** bitwise run-to-run nondeterminism (atomic adds) causes differences of up to
  0.0018 at a fixed seed on B-det. The T4 runs use strict f32, the laptop runs TF32.

## 8. What would change the conclusion

- **A larger scale,** where full attention over long documents becomes the dominant cost and
  models learn in-context lookup early, possibly together with tuned chunk rates.
- **A source or corpus whose retrieval units are longer than a chunk and marked by cheap,
  causal cues**, as words are by whitespace. There a learned chunker could align with the units.
- **A segmentation objective that rewards boundaries which are predictable from the past.** The
  §5.2 analysis identifies this as the missing ingredient for latent generation.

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
