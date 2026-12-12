# Slow-weight consolidation from fast memory without raw documents (N5)

*AHLM research report — December 2026 (N5, Phases 1–5; 85 Colab L4 runs; commits `1a58585` through `0a421b3`)*

---

## Summary

Following N4 ([persistent_learning_n4.md](persistent_learning_n4.md)), which showed that a sparse
top-2 routed gated delta-rule fast memory (`FastMem`) beats online weight updates (`B0 OGD`) by
`3–8×` at `0` test-time training FLOPs, milestone **N5** tested **Hypothesis H4 (Consolidation
without raw data)** and **Gate G7**:

> Can periodic consolidation of `FastMem` (`M`) into the slow Transformer weights (`θ`)—via
> generative replay from `f(·; θ, M)`, soft-target KL distillation with `M = 0`, and optional memory
> release, storing **zero raw documents**—cut forgetting on blocked streams to at most half that of
> `B0 OGD`, match or beat experience replay (`B2`) at equal stored bytes `S` and equal training
> FLOPs, and preserve plasticity `Π`?

Across **five experimental phases (85 runs on NVIDIA L4)** covering `ws-doclex-s0` (`ρ = 0`, 64
completely disjoint worlds, `16 KiB` and `64 KiB` flat models) and `ws-doclex-s12` (`ρ = 0.25`,
`128 KiB` hierarchical `B-det 2/3/2`), together with matched `B0`, `B2` (`16 / 64 / 128 KiB`, `1×–4×`),
0-FLOP `FastMem`, and a full-buffer `B1` multitask oracle (`1,088 KiB`, `790 T` FLOPs):

**Bottom-line verdict on Gate G7:**

| Gate | Criterion | Result | Status |
|---|---|---|---|
| **G7** (Consolidation) | Blocked forgetting `≤ ½ B0` (`lost ≤ 0.46`, `F ≤ +0.0187` on `s0`), no worse than `B2` at equal `S` and FLOPs, and `Π ≤ B2` | Unconfounded low-drift N5 runs stay at `lost = 0.81–0.90`, `F = +0.023..+0.049` on `s0`; on `s12` `B-det` (`lost = 0.32`, `F = +0.0043`), `97 %` of `η(end)` comes from 128 KiB `FastMem` itself (`0.206` vs `0.213`). | **Not met (mechanistic ceiling diagnosed)** |

**Key empirical findings:**

1. **Zero-raw-document consolidation genuinely transfers world knowledge from `M` into slow weights `θ` (`M = 0`):**
   - Pure generative replay (`mode = gen`, **0 raw stored documents, 0 real documents in distillation**)
     reaches end-of-stream slow-only retention **`slowEnd = +0.032`** on `ws-doclex-s0` (`64 KiB` Flat,
     `58 T` FLOPs—matching `B0 OGD`'s `0.028` at `3.4×` fewer FLOPs) and **`slowEnd = +0.062`**
     (`early = +0.079 > late = +0.046`) on `ws-doclex-s12` (`128 KiB` `B-det`).
   - Interleaving the current stream document (`mode = gen-cur --cur-per-step`, Plan v0.1 §5.3,
     **still 0 stored raw documents**) at spike-free `lr = 1e-4` on `16 KiB` Flat transfers
     `slowEnd = +0.020..+0.029` (`early +0.03..+0.04 > late +0.00..+0.02`), lifting `η(τ)` from
     `0.348 → 0.511` and `η(end)` from `0.048 → 0.063` with `4–5×` less in-context damage than
     FLOP-matched `B2-16K-2x` (`ctxD +0.017..+0.020` vs `+0.081`) and better plasticity
     (`Π +0.017` vs `+0.028`).
2. **Generative self-replay actively reverses temporal forgetting inside slow weights (`early > late`):**
   - Unlike `B0 OGD` (which erases `92.4 %` of early worlds), stratified self-replay retains the
     **first half** of the blocked stream *more* strongly than the second half in `M = 0` slow
     weights (`+0.079 vs +0.046` on `s12 B-det`; `+0.036 vs +0.009` on clean `s0 16 KiB`;
     `+0.106 vs +0.040` on aggressive `s0 16 KiB`).
3. **Functional `θ_0` anchoring (`--anchor-seqs`) solves online drift and plasticity loss without raw data:**
   - Pre-generating 16 immutable sequences from `θ_0` (`M = 0`, half body-only, half header+body)
     and mixing pure-KL anchor rows into every distillation step cuts `Δctx` damage by `8–10×`
     (`+0.045 → +0.004`), slow-only `Δnever` drift by `15–25×` (`+0.047 → −0.002`), and plasticity
     loss `Π` by `10×` (`+0.068 → +0.002`). Combined with `M` release, short-lag retention jumps
     from pure `FastMem`'s `η(1) = 0.718, η(τ) = 0.627` to **`η(1) = 0.95–0.99, η(τ) = 0.85–0.93`**.
4. **Why Gate G7 cannot be met at this scale — the `B1` slow-weight capacity ceiling:**
   - Our full-buffer **`B1` multitask oracle** (`n5p5-s0-b1-ceil-int`: all 544 raw stream documents
     stored = `1,088 KiB`, interleaved order, `4×4` batch = `790 T` FLOPs ≈ 8 epochs over the stream)
     reaches only **`η(end) = 0.129 (all 0.145)`** in the 4-layer `3.3M`-parameter model's slow
     weights on the 64 disjoint random worlds of `ws-doclex-s0`.
   - Because `FastMem` gives high initial retention (`η(τ) = 0.35–0.90`), even a hypothetical
     consolidation algorithm that achieved **100 % of the `B1` oracle (`0.145`)** with zero replay
     loss would still suffer `forgetting_share = 1 − 0.145 / 0.70 = 0.79` (`F ≈ +0.043`).
   - Conversely, `B2` achieves low `forgetting_share` (`0.23–0.38`) and low `F` (`+0.0012..+0.0064`)
     *because* without `FastMem` it learns very little at `τ` (`η(τ) = 0.05–0.16`), while suffering
     severe in-context damage (`ctxD = +0.055..+0.100` on `B2-16K-2x`) and collapsing completely at
     higher compute (`B2-16K-4x`: `η(end) = −0.345`, `lost = 2.29`).

---

## 1. Architecture, implementation, and accounting

All N5 machinery lives in [src/model/online.zig](../../src/model/online.zig),
[src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig),
[src/model/stack.zig](../../src/model/stack.zig), [src/model/gpt.zig](../../src/model/gpt.zig),
[src/model/bdet.zig](../../src/model/bdet.zig), and [src/main.zig](../../src/main.zig):

- **Fast `O(L)` KV-cached generative replay:** `Stack.KvCache`, `attn_decode_step`, and
  `gpt.Model.forwardDecodeStep` autoregressively sample `R` sequences of length `L` from
  `f(·; θ_snap, M)` (`do_write = false`) prompted by seen 8-byte tags `#NNNNNN\n`. A `--replay-no-sep`
  mask suppresses header delimiter bytes (`/ . ; \n`) so replay stays in-distribution body text
  (`sep = 0.000`), lifting cycle-1 distillation KL by `6.2×` (`0.0057 → 0.0356`).
- **Stratified tag selection (`selectReplayTags`):** Reserves `--replay-recent` slots for the most
  recently seen eligible worlds (hot in `M`) and samples the remaining slots uniformly from all
  previously seen worlds (generative self-replay protecting earlier consolidated worlds).
- **Soft-target KL distillation (`kl_distill`):** Matches student `f(·; θ, M = 0)` to teacher
  `f(·; θ_snap, M)` with FastMem parameters always frozen (`zeroMemGrads()`), supporting
  `--consolidate-scope upper|all`, optional `--anchor-wd` / `--lower-anchor-wd` (`anchor_grad`),
  and immutable `θ_0` functional anchors (`--anchor-seqs A --anchor-weight W`, pure soft KL with a
  strictly causal tag-collision guard against `seen_worlds`).
- **Clean `gen-cur` (`--replay-mode gen-cur --cur-per-step`):** Strips the header if the current
  stream document `i` is an introduction so slot 0 is always `#tag + real body` (zero stored past
  documents), applies `--distill-alpha` hard CE only to slot 0, and keeps pure soft KL (`α = 0`)
  on all generated replay and anchor rows.
- **FastMem release (`--release-mode none|uniform|selective`):** `selective` decays each routed
  bank `h` proportionally to its per-bank KL drop `1 − KL_after_h / KL_before_h` (weighted by
  top-k routing weights).
- **Slow-only diagnostic (`M = 0`):** At the end of the stream, all final-checkpoint `after` and
  `never` probes are re-scored with `M = 0` (`slow_only_eta_recurring_at_end`, `early_half`,
  `late_half`, `slow_only_never_drift_end`) to directly isolate what transferred into `θ`.
- **Honest cost accounting:** `stored_bytes` counts both `FastMem` state `M` and the `SeenWorld`
  tag tracker (`~1.1 KiB` for 96 worlds); `cost` logs `train_flops`, `consolidation_gen_flops`, and
  `consolidation_teacher_flops` separately.

---

## 2. Iterative findings across Phases 1–5

### Phase 1 (24 runs): Proof of zero-raw-document transfer & release trade-off
- Established matched `B2` baselines (`16 / 64 / 128 KiB` `1×`, `64 KiB` `4×`, `interleaved`) on
  `ws0-l1-36k`.
- Proved pure generative replay (`49–58 T` FLOPs, 0 raw docs) transfers **`slowEnd = +0.032`** into
  `upper` slow weights on held-out `ws-doclex-s0` (`n5-s0-c64-up-blk`) and **`+0.025`** on
  `ws-doclex-s12` `B-det 128 KiB`.
- Showed releasing `M` (`uniform 0.5` / `selective 0.0`) lifts `η(1)` from `0.716 → 0.885` and
  flips `slowEnd` from `−0.013` (`release = none`) to `+0.031`, but revealed two bottlenecks:
  (a) `8` steps only cut KL by `12 %` (`0.0166 → 0.0147`), while raising LR to `3e-4` drifted
  `drf = +0.124`, `ctxD = +0.107`; (b) unanchored `scope = all` drifted lower-layer representations
  feeding `FastMem` (`drf = +0.078..+0.307`, `slowEnd = −0.079..−0.177`).

### Phase 2 (15 runs): Functional `θ_0` anchoring & World-63 forgetting decomposition
- Adding `--anchor-seqs 1..2` eliminated drift completely: `ctxD` dropped `8–10×`
  (`+0.0445 → +0.0040`), slow-only `Δnever` drift dropped `15–25×` (`+0.0470 → −0.0026` even at
  `lr = 1e-3`), `Π` dropped `10×` (`+0.0683 → +0.0021`), and short-lag retention peaked at
  **`η(1) = 0.991`** (`uni05`) and **`η(1) = 0.949, η(τ) = 0.904`** (`gencur`).
- Decomposing World 63 (just consolidated on cycle 68) vs. Worlds 0–62 revealed the next bottleneck:
  **`slow(w63) = +0.123` (`gen`) / `+0.208` (`gen-cur`)**, while **`slow(0..62) = +0.009..+0.038`**—
  showing strong single-cycle transfer followed by slow-weight forgetting under 1-layer
  `scope = upper` (`0.85M` trainable params), strong `anc = 2` pullback (`anc=1 > anc=2`), and
  premature `selective(0.0)` release (`0.87^30 ≈ 0.015`, wiping `FastMem` faster than slow weights
  absorbed it, especially on `interleaved`).

### Phase 3 (16 runs): Full-scope (`scope = all`) & `early > late` self-replay
- Unlocking all layers with `--lower-anchor-wd 0.2` and non-destructive `release = none` produced
  two major jumps:
  - `n5p3-s12-bdet128-all-blk` (`128 KiB` `B-det`, **pure `gen`**, `375 T`): `η(end) = 0.213`,
    `lost = 0.32`, `F = +0.0043`, **`slowEnd = +0.062`** with **`early = +0.079 > late = +0.046`**.
  - `n5p3-s0-c16-all-gencur-blk` (`16 KiB` Flat, `gen-cur`, `230 T`): `η(τ) = 0.635`,
    `η(end) = 0.106`, **`slowEnd = +0.075`** with **`early = +0.106 > late = +0.040`**, `Π = +0.0062`.
- Meanwhile `64 KiB` Flat `scope = all` without `--lower-anchor-wd` drifted immediately (`kl_before`
  was `3×` larger than on `16 KiB`, pushing layers 0–2 out of `FastMem`'s 248-bank routing subspace),
  whereas `--lower-anchor-wd 0.2` kept `ctxD = +0.015`, `sdrf = +0.0058`, `Π = −0.0074`.

### Phase 4 (16 runs): `--cur-per-step` & matched `ws-doclex-s12` controls
- Running the 0-FLOP `n5p4-s12-bdet128-fm-base-blk` control on `ws-doclex-s12` showed that 128 KiB
  `B-det FastMem` **alone** already gets `η(end) = 0.206, lost = 0.29, F = +0.0036`; pure-gen
  consolidation genuinely transferred `+0.062` into slow weights and nudged `η(end)` to `0.213`,
  accounting for `+0.007` net on top of `FastMem`.
- Stabilized `64 KiB` Flat (`anc=1@1.0 + lwd=0.1`) reached `slowEnd = +0.048`, `η(end) = 0.120`
  (matching pure 64 KiB `FastMem`'s `0.128`).
- `16 KiB` Flat `--cur-per-step` at `lr = 2e-4` (`n5p4-s0-c16-cps-e2-blk`) posted `η(end) = 0.121`,
  `slowEnd = +0.078`, `lost = 0.32`, `F = +0.0028`, but log inspection caught transient mid-stream
  gradient spikes (`|g| ≈ 2.0`) that depressed `η(τ)` from `0.348 → 0.165`.

### Phase 5 (14 runs): Spike-free verification, FLOP-matched `B2-16K` (3 seeds), and `B1` oracle
- **Raw-metric drift audit:** On `n5p5-s0-c16-gen-lr1e4-blk`, drift-corrected metrics looked strong
  (`lost = 0.21, F = +0.0031, slowEnd = +0.147`), but raw log inspection caught `+0.0815` control
  drift (`Δafter` actually worsened by `+0.0689`, `F_raw = +0.0585`)—confirming the N3 rule that
  high-drift `η` must be rejected.
- **Spike-free `16 KiB` Flat (`lr = 1e-4 / 1.5e-4`, `lwd = 0.05 / 0.1`, 2 RNG seeds):** Completely
  smooth (`|g| = 0.07–0.17`, `F_raw ≈ F_corr`, prequential `Δ_later = 0.3982 < frozen`), giving
  reproducible `η(τ) = 0.493–0.511`, `η(end) = 0.057–0.063`, `slowEnd = +0.020..+0.029`
  (`early +0.03..+0.04 > late +0.00..+0.02`), `lost = 0.89–0.90`, `F = +0.0228..+0.0239`,
  `ctxD = +0.016..+0.020`, `Π = +0.017`.
- **FLOP-matched `B2-16K-2x` (`198 T`, 3 seeds) & `B2-16K-4x` (`395 T`):** 3-seed `B2-16K-2x`
  reaches `η(τ) = 0.153`, `η(end) = 0.093 (0.095)`, `lost = 0.38`, `F = +0.0064`, but inflicts
  heavy in-context damage (`ctxD = +0.0812 ± 0.0235`) and higher plasticity loss (`Π = +0.0276`);
  at `4×` (`395 T`), `B2-16K-4x` collapses (`η(end) = −0.345`, `lost = 2.29`, `ctxD = +0.1586`).
- **`B1` slow-weight ceiling (`1,088 KiB`, `790 T`, interleaved):** Caps at **`η(end) = 0.129
  (all 0.145)`** (`Δafter: 0.4601 → 0.4252`, `lost = 0.36`, `F = +0.0073`, `ctxD = +0.0662`).

---

## 3. Master comparison table (held-out `blocked` streams, plus `B1` ceiling)

| Stream & Budget | Method / Run | Stored | FLOPs | `η(1)` | `η(64)` | `η(τ)` | `η(end)` (`all`) | `lost` | `F` (`raw`) | `η̄` | **`slowEnd` (`e/l`)** | `ctxD` | `drf` | `Π` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s0`, Oracle** | **`B1` ceiling** (`n5p5-s0-b1-ceil-int`, `int`) | **1088 K** | **790 T** | 0.039 | 0.032 | 0.203 | **0.129 (0.145)** | 0.36 | +0.0073 (+0.0008) | 0.088 | — | +0.0662 | −0.0253 | — |
| **`s0`, B0** | `B0 OGD` (3-seed mean, `4×`) | 192 K | 198 T | 0.052 | 0.037 | 0.361 | 0.028 (0.030) | 0.92 | +0.0374 | 0.033 | — | −0.003 | +0.030 | — |
| **`s0`, 16 KiB** | `B2-16K` (`1×`, `n5-b2-16k-blk`) | 16 K | 99 T | 0.005 | 0.006 | 0.050 | 0.028 (0.029) | 0.45 | +0.0023 | 0.018 | — | +0.0124 | −0.0125 | +0.0302 |
| **`s0`, 16 KiB** | `B2-16K` (`2×`, 3-seed mean) | 16 K | 198 T | 0.016 | 0.030 | 0.153 | 0.093 (0.095) | 0.38 | +0.0064 | 0.063 | — | +0.0812 | +0.0146 | +0.0276 |
| **`s0`, 16 KiB** | `B2-16K` (`4×`, collapsed) | 16 K | 395 T | 0.080 | −0.034 | 0.269 | −0.345 (−0.336) | 2.29 | +0.0632 | −0.185 | — | +0.1586 | +0.0455 | +0.0783 |
| **`s0`, 16 KiB** | Pure `FastMem` (`n5p4-s0-fm16`) | 16 K | 0 T | 0.384 | 0.154 | 0.348 | 0.044 (0.048) | 0.87 | +0.0159 | 0.101 | 0.000 | +0.0000 | −0.0013 | +0.0206 |
| **`s0`, 16 KiB** | N5 `cps` clean (`lr=1e-4`, `n5p5-s0-c16`) | 17 K | 230 T | 0.340 | 0.119 | 0.511 | 0.054 (0.061) | 0.89 | +0.0239 (+0.0236) | 0.090 | +0.022 (`+0.04/+0.01`) | +0.0198 | +0.0155 | +0.0167 |
| **`s0`, 16 KiB** | N5 `cps` clean (`lr=1.5e-4, lwd=0.1`) | 17 K | 230 T | 0.338 | 0.118 | 0.493 | 0.056 (0.063) | 0.89 | +0.0228 | 0.090 | +0.025 (`+0.03/+0.02`) | +0.0168 | +0.0128 | +0.0166 |
| **`s0`, 16 KiB** | N5 `gen-cur` (`n5p3-s0-c16`, `lr=3e-4`) | 17 K | 230 T | 0.303 | 0.139 | 0.635 | 0.100 (0.106) | 0.84 | +0.0279 (−0.0030) | 0.122 | +0.072 (`+0.11/+0.04`) | +0.0144 | +0.0218 | +0.0062 |
| **`s0`, 64 KiB** | `B2-64K` (`1×`, `n5-b2-64k-blk`) | 64 K | 99 T | 0.005 | 0.010 | 0.049 | 0.037 (0.038) | 0.23 | +0.0012 | 0.024 | — | −0.0048 | −0.0301 | +0.0008 |
| **`s0`, 64 KiB** | `B2-64K` (`4×`, `n5-b2-64k-4x-blk`) | 64 K | 395 T | 0.035 | 0.031 | 0.275 | 0.093 (0.095) | 0.66 | +0.0187 | 0.063 | — | +0.0311 | −0.0084 | +0.0336 |
| **`s0`, 64 KiB** | Pure `FastMem` (`n5p3-s0-fm64`) | 62 K | 0 T | 0.718 | 0.357 | 0.627 | 0.121 (0.128) | 0.81 | +0.0392 | 0.243 | 0.000 | +0.0000 | +0.0021 | +0.0268 |
| **`s0`, 64 KiB** | N5 pure `gen` (`n5-s0-c64-up-blk`) | 65 K | 58 T | 0.737 | 0.250 | 0.706 | 0.103 (0.116) | 0.85 | +0.0466 | 0.183 | +0.032 | +0.0445 | +0.0615 | +0.0683 |
| **`s0`, 64 KiB** | N5 anchored `gen-cur` (`n5p2-s0-c64`) | 64 K | 214 T | **0.949** | 0.240 | **0.904** | 0.077 (0.094) | 0.91 | +0.0640 | 0.167 | +0.015 (`w63: +0.208`) | **+0.0080** | +0.0276 | +0.0202 |
| **`s0`, 64 KiB** | N5 `cps` clean (`n5p5-s0-c64-cps-lr1e4`) | 64 K | 231 T | 0.645 | 0.287 | 0.746 | 0.116 (0.127) | 0.84 | +0.0487 | 0.207 | +0.036 (`+0.02/+0.05`) | +0.0341 | +0.0188 | +0.0172 |
| **`s12`, 128 KiB** | `B0 OGD` (`n5p4-s12-b0-blk`, `4×`) | 192 K | 198 T | 0.137 | 0.050 | 0.778 | 0.086 (0.099) | 0.89 | +0.0440 | 0.075 | — | +0.0080 | +0.0415 | −0.0043 |
| **`s12`, 128 KiB** | `B2-128K` (`4×`, `n5p4-s12-b2-128k-4x`) | 128 K | 395 T | 0.076 | 0.029 | 0.595 | **0.226 (0.235)** | 0.62 | +0.0235 | 0.132 | — | +0.0212 | +0.0000 | +0.0038 |
| **`s12`, 128 KiB** | Pure `FastMem` (`n5p4-s12-bdet128-fm`) | 124 K | 0 T | 0.266 | 0.231 | 0.290 | 0.206 (0.206) | **0.29** | **+0.0036** | **0.219** | 0.000 | +0.0000 | −0.0036 | +0.0083 |
| **`s12`, 128 KiB** | N5 pure `gen` (`n5p3-s12-bdet128-all`) | 126 K | 375 T | 0.225 | 0.201 | 0.313 | 0.213 (0.213) | 0.32 | +0.0043 (−0.0007) | 0.207 | **+0.062 (`+0.08/+0.05`)** | +0.0150 | +0.0151 | +0.0238 |

---

## 4. Mechanistic diagnosis and conclusion

Three structural constraints explain why N5 proves the **existence** of zero-raw-document
consolidation (`slowEnd = +0.02..+0.07`, `early > late` self-replay, `η(1) → 0.99`) yet closes
**negative on Gate G7** at the `3.3M`-parameter scale:

1. **Slow-weight capacity ceiling (`B1 = 0.145`):** Storing 64 arbitrary, mutually disjoint
   6-digit tags `#NNNNNN → 48-motif lexicon` (`~7.8 KiB` of incompressible random associations)
   inside a 4-layer `3.3M`-parameter Transformer tops out at `η(end) = 0.145` even for the
   full-buffer `B1` oracle (`790 T` FLOPs). Because `FastMem` already gives `η(τ) = 0.35–0.90`,
   the relative forgetting share `1 − η(end)/η(τ)` cannot reach `≤ 0.46` unless slow weights can
   hold `≥ 0.35–0.45`—roughly `3×` the `B1` ceiling of this model.
2. **Upper-layer capacity vs. FastMem representation coupling:** Freezing lower layers (`scope = upper`)
   leaves only 1 Transformer layer (`0.85M` params) above `FastMem`. Unfreezing all 4 layers
   (`scope = all`) requires `--anchor-seqs` + `--lower-anchor-wd` to keep layers 0–2 aligned with
   `FastMem`'s frozen routing projections, which simultaneously bounds how fast slow weights can
   reorganize to memorize tags.
3. **Meta-training objective mismatch:** During N4 meta-training, `θ_0` is optimized exclusively to
   write/read `FastMem` on one-time worlds, never to memorize recurring tags in slow FFN weights.

**Implications for next milestones:**
- At this model scale (`~3.3M` params), **sparse routed `FastMem` (N4)**—especially paired with
  hierarchical chunk thinning (`B-det 2/3/2`)—is strictly stronger per byte and per FLOP than
  slow-weight consolidation (`0` test-time training FLOPs, `0.0000` context damage, `η(end) = 0.206`
  and `lost = 0.29` on `s12`).
- Making slow-weight consolidation pass Gate G7 would require either (a) a larger/deeper slow
  backbone above `FastMem` (raising the `B1` slow-weight ceiling well past `0.40`), (b)
  meta-training with explicit slow-weight tag-recall / consolidation objectives, or (c) moving to
  natural-text / structured continual-learning tasks (**N6**) where new facts share compositional
  structure with slow weights rather than being arbitrary random 6-digit hash tables.
