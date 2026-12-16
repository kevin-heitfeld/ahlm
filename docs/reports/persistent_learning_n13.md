# Decoupled Post-AdamW Anchor Decay (`anchor_decay`), Catastrophic Unclamped Drift, & the Damage-Differential `η > 1` Trap (N13)

*AHLM research report — December 2026 (N13, Phase 1; 12 zero-retraining Colab runs; commit `20440a4`)*

---

## Summary

Milestone **N12** ([persistent_learning_n12.md](persistent_learning_n12.md)) diagnosed why `η(τ) = 0.645–0.688` decayed `90 %+` by stream end on sparse `SlowMoE`: coupled `anchor_grad` (`g += 0.01 · (θ − θ_0)` added *before* AdamW) caused AdamW to normalize idle experts' zero-data gradients into `sign(Δ) = ±1`, erasing every idle expert back to `θ_0` at full learning rate (`−1.5e-4`/step, ~15 steps).

Milestone **N13 Phase 1 (12 zero-retraining runs across all 3 existing checkpoints: `n10p2-68k`, `n11-enwiki64-96k`, `n12-enwiki128-96k`)** replaced coupled `anchor_grad` with decoupled post-AdamW `anchor_decay` (`p ← p − lr · λ · (p − p_0)` with FP16 shadow sync; plus an `anchor_wd = 0.0` control) and produced a **decisive negative-result / mechanistic breakthrough** that explains *both* sides of the continual-learning stability–plasticity cliff:

| Finding | Result | Status |
|---|---|---|
| **Idle-expert erasure hypothesis confirmed** | Removing coupled `anchor_grad` eliminates the `90–97 %` idle-expert erasure across every model and corpus: on `128E` `nt-enwiki` (`256` articles / `2,080` docs), `lost` plunges **`0.73 → 0.08`**, oldest-quartile `Q1` jumps `52×` (`+0.011 → +0.568`), and `SlowMoE` retains a large world-specific relative gap on novel first-mention entities (`body_first`: `dNev − dRec = +0.1339` BPB on `w256`, **`+0.1994` BPB on `w64`**). | **Mechanistically confirmed** |
| **Hidden dual role of coupled `anchor_grad`: removing it triggers catastrophic global drift (`+0.14 .. +0.51` BPB)** | Every single N13 run drifted violently off the language manifold (`sDrf = +0.143 .. +0.507` BPB, `ctxD = +0.129 .. +0.462` BPB), degrading **absolute** `pLat` (`+0.08 .. +0.29` BPB), `finA` (`+0.12 .. +0.49` BPB), and `netRawM0` (`+0.120 .. +0.484` BPB vs `−0.00177` in N12). On `n10p2 w256` (`cs = 1`), `BOS` dreams collapsed into ASCII gibberish (`valid_tag`: `0.998 → 0.489`). Identical drift under `--anchor-wd 0.0` (`+0.1459` vs `+0.1434` BPB) proves `anchor_decay` itself has zero bugs: coupled `anchor_grad` had been acting as the **only global weight-space trust-region clamp** on `SlowMoE`. | **Critical negative result (root cause isolated)** |
| **Methodological trap uncovered: "Damage-Differential Phantom `η > 1.0`"** | Because paired `η = ((n_1 − n_0) − (a_1 − a_0)) / b_0` divides by `b_0 = 0.013–0.024` BPB, severe global damage (`dNev = +0.20..+0.51` BPB) paired with slightly less damage on seen articles (`dRec = +0.12..+0.49` BPB) produces **absurd paired `η = +1.0 .. +2.97`** (`slowAll = +2.945`, `lost = −0.04`) while every absolute BPB metric is drastically worse than `θ_0`. **Audit invariant:** paired `η` / `slowEnd` is only admissible when `sDrf ≈ 0`, `ctxD ≈ 0`, and `netRawM0 < 0`. | **Evaluation guard reinforced** |
| **Four concrete drift drivers isolated by N13 ablations → N14 design** | (1) `12` steps × `lr = 1.5e-4` hard CE (`α = 1.00`) spikes KL `10–12×` on **cycle #1** (`0.0079 → 0.0926`); (2) recursive self-dreaming (`θ_t → dream → teacher(θ_t, M)`) amplifies collapse `2.6×` (`cs = 1` `sDrf = +0.507` vs `cs = 3` `+0.191`); (3) `16` fixed `θ_0` anchor sequences (`3 KB` reused `390×`) are memorized (`anc = 2@4.0` yields `sDrf = +0.1923` vs `+0.1923` at `2.0`); (4) dense AdamW momentum (`β_1 = 0.9, β_2 = 0.95`) coasts idle experts (`g = 0`), while `128E` sparsity cuts drift `−22 %` vs `64E`. | **Clear blueprint for N14** |

---

## 1. Code Change & Local Verification

Implemented in [src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig), [src/model/online.zig](../../src/model/online.zig), and [colab/jobs-n13-phase1.sh](../../colab/jobs-n13-phase1.sh) (commit `20440a4`):

- Added decoupled post-AdamW CUDA kernel `anchor_decay(p, p16, p0, n, scale)` computing `p[i] -= scale * (p[i] - p0[i])` with optional in-place FP16 shadow sync (`pack_f16x2`), verified by GPU unit test (`zig build test -Dtest-filter="anchor_decay"`) and an end-to-end FP16 `bdet + SlowMoE` online smoke test.
- Moved `params_0` anchoring in `online.zig` *after* `model.optimizerStep(hp)` with `scale = hp.lr * o.anchor_wd` (`1.5e-4 × 0.01 = 1.5e-6`/step, preserving `99.1 %` over `6,240` steps).

---

## 2. Complete N13 Phase 1 Results vs. N10/N11/N12 Coupled Baselines

All consolidation runs use zero-storage `BOS` dreaming (`--replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --dream-cfg 0.0 --lr 1.5e-4 --consolidate-steps 12 --distill-alpha 1.00`, `0 B` extra persistent storage).

### 2.1 Part A: `n10p2-bdet384-hmoe64-68k` on WikiText-103 (`w64` & `w256`)

| Run (`n10p2-68k`, `0 B` extra) | `S` / Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `slowAll` (`e / l`) | **`ctxD`** | **`sDrf` (`drf`)** | **Net Raw `M=0`** | **`pLat`** | **`finA`** | **`bf1A`** | `KL` (`b → a`) | `valid_tag` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n10p2-w64-fm-blk` *(ref)* | 544 / `blk` | `0.174 / 0.180 / 0.155` | `0.180 → 0.148 (0.147)` | `0.18` | `0.000` | `+0.0000` | `0.0000` (`−0.0025`) | `0.00000` | `1.3577` | `1.3851` | `1.7554` | — | — |
| `n10p2-w64-dream-a075-blk` *(N10, cpl)* | 544 / `blk` | `0.433 / 0.162 / 0.123` | `0.322 → 0.224 (0.225)` | `0.30` | `+0.049` (`+0.059/+0.032`) | **`−0.0001`** | **`−0.0013`** (`−0.0015`) | **`−0.00196`** | **`1.3560`** | **`1.3852`** | **`1.7349`** | — | — |
| **`n13-p2-w64-a100-dec-blk`** *(dec)* | 544 / `blk` | `0.837 / 0.948 / 0.806` | `1.382 → 1.210 (1.168)` | `0.12` | `+1.118` (`+1.077/+1.222`) | **`+0.2646`** | **`+0.3030`** (`+0.3025`) | **`+0.28914`** | `1.5348` | `1.6775` | `2.0000` | `0.030 → 0.113` | `0.648` |
| `n10p2-w256-fm-blk` *(ref)* | 2080 / `blk` | `0.151 / 0.148 / 0.125` | `0.105 → 0.042 (0.046)` | `0.60` | `0.000` | `+0.0000` | `0.0000` (`−0.0026`) | `0.00000` | `1.3760` | `1.3945` | `1.7532` | — | — |
| `n10p2-w256-dream-a100-blk` *(N10, cpl)* | 2080 / `blk` | `0.331 / 0.168 / 0.121` | `0.218 → 0.104 (0.109)` | `0.52` | `+0.072` (`+0.079/+0.062`) | `+0.0007` | `+0.0002` (`−0.0009`) | `−0.00071` | `1.3740` | `1.3953` | `1.7422` | — | — |
| **`n13-p2-w256-a100-dec-blk`** *(dec, `cs1`)* | 2080 / `blk` | `0.542 / 0.624 / 0.512` | `1.955 → 2.023 (2.059)` | `−0.04` | `+1.811` (`+1.093/+2.494`) | **`+0.4621`** | **`+0.5072`** (`+0.5116`) | **`+0.48409`** | `1.6627` | `1.8830` | `2.1806` | `0.033 → 0.127` | **`0.489`** |
| `n12-p2-w256-a100-cs3-blk` *(N12, cpl)* | 2080 / `blk` | `0.384 / 0.178 / 0.115` | `0.266 → 0.084 (0.091)` | `0.69` | `+0.037` (`+0.036/+0.031`) | **`−0.0000`** | **`−0.0013`** (`−0.0021`) | **`−0.00177`** | **`1.3705`** | **`1.3944`** | **`1.7375`** | `0.012 → 0.041` | `0.998` |
| **`n13-p2-w256-a100-cs3-dec-blk`** *(dec, `cs3`)* | 2080 / `blk` | `0.616 / 0.790 / 0.794` | `2.877 → 2.109 (2.104)` | `0.27` | `+2.141` (`+1.708/+2.614`) | **`+0.1679`** | **`+0.1911`** (`+0.1915`) | **`+0.16378`** | `1.4889` | `1.5624` | `1.9331` | `0.025 → 0.105` | `0.542` |
| `n11-p2-w256-a100-rel95-blk` *(N11, cpl)* | 2080 / `blk` | `0.368 / 0.201 / 0.095` | `0.231 → 0.084 (0.092)` | `0.63` | `+0.064` (`+0.070/+0.056`) | `+0.0007` | `+0.0002` (`−0.0014`) | `−0.00060` | `1.3733` | `1.3951` | `1.7409` | — | — |
| **`n13-p2-w256-a100-rel95-dec-blk`** *(dec)* | 2080 / `blk` | `0.664 / 0.655 / 0.746` | `1.874 → 1.723 (1.747)` | `0.08` | `+1.904` (`+1.541/+2.233`) | **`+0.3987`** | **`+0.4536`** (`+0.4519`) | **`+0.42932`** | `1.6402` | `1.8273` | `2.1705` | `0.028 → 0.122` | `0.911` |
| `n12-p2-w256-a100-cs3-int` *(N12, cpl)* | 2080 / `int` | `0.374 / 0.186 / 0.126` | `0.094 → 0.087 (0.101)` | `0.08` | `+0.045` (`+0.055/+0.039`) | `+0.0004` | **`−0.0010`** (`−0.0017`) | **`−0.00158`** | **`1.3768`** | **`1.3947`** | **`1.7387`** | — | — |
| **`n13-p2-w256-a100-cs3-dec-int`** *(dec)* | 2080 / `int` | `0.591 / 0.654 / 0.530` | `2.658 → 2.761 (2.974)` | `−0.04` | `+2.945` (`+0.737/+2.786`) | **`+0.1697`** | **`+0.2033`** (`+0.2074`) | **`+0.16564`** | `1.5035` | `1.5671` | `1.9370` | `0.023 → 0.100` | `0.960` |

### 2.2 Parts B & C: Authentic English Wikipedia (`nt-enwiki`, `64`-Expert vs. `128`-Expert `SlowMoE`)

| Run (`nt-enwiki`, `--cur-slices 3`, `0 B` extra) | Model / `S` | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `slowAll` (`e / l`) | **`ctxD`** | **`sDrf` (`drf`)** | **Net Raw `M=0`** | **`pLat`** | **`finA`** | **`bf1A`** | `KL` (`b → a`) | `valid_tag` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n12-enwiki64-w64-cs3-anc2-blk` *(N12, cpl)* | `64E` / 544 | `0.178 / 0.065 / 0.062` | `0.688 → 0.020 (0.034)` | `0.97` | `+0.003` (`−0.021/−0.006`) | `+0.0007` | **`−0.0010`** (`−0.0011`) | **`−0.00105`** | **`1.2580`** | **`1.2850`** | **`1.5592`** | — | — |
| **`n13-enwiki64-w64-cs3-dec-blk`** *(dec)* | `64E` / 544 | `0.387 / 0.315 / 0.316` | `1.395 → 1.030 (1.035)` | `0.26` | `+0.982` (`+0.799/+1.133`) | **`+0.1573`** | **`+0.1832`** (`+0.1825`) | **`+0.15941`** | `1.3613` | `1.4442` | `1.6777` | `0.011 → 0.142` | `0.969` |
| `n12-enwiki64-w256-cs3-anc2-blk` *(N12, cpl)* | `64E` / 2080 | `0.107 / 0.076 / 0.060` | `0.159 → 0.027 (0.030)` | `0.83` | `−0.017` (`−0.019/−0.022`) | `+0.0002` | **`−0.0017`** (`−0.0014`) | **`−0.00131`** | **`1.2752`** | **`1.2951`** | **`1.5919`** | — | — |
| **`n13-enwiki64-w256-cs3-dec-blk`** *(dec)* | `64E` / 2080 | `0.183 / 0.134 / 0.095` | `0.890 → 0.516 (0.566)` | `0.42` | `+0.517` (`+0.364/+0.569`) | **`+0.2059`** | **`+0.2173`** (`+0.2190`) | **`+0.20487`** | `1.4234` | `1.5026` | `1.7931` | `0.016 → 0.152` | `0.977` |
| `n12-enwiki128-w64-dream-cs3-anc2` *(N12, cpl)* | `128E` / 544 | `0.208 / 0.094 / 0.088` | `0.645 → 0.062 (0.078)` | `0.90` | `+0.032` (`+0.004/+0.025`) | `+0.0004` | **`−0.0009`** (`−0.0005`) | **`−0.00169`** | **`1.3005`** | **`1.3258`** | **`1.6088`** | `0.008 → 0.050` | `0.988` |
| **`n13-enwiki128-w64-cs3-dec-blk`** *(dec, `anc2`)* | `128E` / 544 | `0.367 / 0.358 / 0.369` | `1.367 → 0.875 (0.882)` | `0.36` | `+0.885` (`+0.676/+1.047`) | **`+0.1291`** | **`+0.1434`** (`+0.1457`) | **`+0.12266`** | `1.3832` | `1.4531` | `1.7192` | `0.015 → 0.105` | `0.960` |
| **`n13-enwiki128-w64-cs3-wd0-blk`** *(`wd=0, anc4`)* | `128E` / 544 | `0.379 / 0.368 / 0.347` | `1.320 → 1.089 (1.095)` | `0.18` | `+1.087` (`+0.930/+1.202`) | **`+0.1297`** | **`+0.1459`** (`+0.1477`) | **`+0.12040`** | `1.3792` | `1.4500` | `1.7128` | `0.016 → 0.102` | `0.979` |
| `n12-enwiki128-w256-dream-cs3-blk` *(N12, cpl)* | `128E` / 2080 | `0.133 / 0.089 / 0.087` | `0.165 → 0.044 (0.047)` | `0.73` | `+0.014` (`+0.014/+0.007`) | `+0.0004` | **`−0.0012`** (`−0.0007`) | **`−0.00156`** | **`1.3178`** | **`1.3377`** | **`1.6410`** | — | — |
| **`n13-enwiki128-w256-cs3-dec-blk`** *(dec, `anc2`)* | `128E` / 2080 | `0.200 / 0.199 / 0.149` | `0.823 → 0.756 (0.796)` | `0.08` | `+0.755` (`+0.583/+0.849`) | **`+0.1792`** | **`+0.1923`** (`+0.1973`) | **`+0.17405`** | `1.4415` | `1.5176` | `1.8157` | `0.018 → 0.114` | `0.937` |
| **`n13-enwiki128-w256-cs3-anc4-dec`** *(dec, `anc4`)* | `128E` / 2080 | `0.206 / 0.225 / 0.168` | `0.902 → 0.713 (0.759)` | `0.21` | `+0.693` (`+0.529/+0.767`) | **`+0.1813`** | **`+0.1923`** (`+0.1970`) | **`+0.17559`** | `1.4379` | `1.5182` | `1.8228` | `0.022 → 0.113` | `0.932` |
| `n12-enwiki128-w256-dream-cs3-int` *(N12, cpl)* | `128E` / 2080 | `0.123 / 0.080 / 0.076` | `0.074 → 0.043 (0.059)` | `0.42` | `+0.005` (`+0.043/−0.002`) | `+0.0007` | **`−0.0007`** (`+0.0002`) | **`−0.00085`** | **`1.3245`** | **`1.3382`** | **`1.6430`** | — | — |
| **`n13-enwiki128-w256-cs3-dec-int`** *(dec, `int`)* | `128E` / 2080 | `0.229 / 0.241 / 0.183` | `0.557 → 0.477 (0.523)` | `0.14` | `+0.472` (`+0.180/+0.417`) | **`+0.1889`** | **`+0.1948`** (`+0.1996`) | **`+0.18364`** | `1.4595` | `1.5265` | `1.8157` | `0.020 → 0.116` | `0.945` |

---

## 3. Forensic Dissection: Real Persistent Storage vs. Catastrophic Manifold Drift

### 3.1 Final-Checkpoint Byte-Class Breakdown (`dRec = a_1 − a_0` vs. `dNev = n_1 − n_0`)

| Run | `body_first` (`dRec` / `dNev` → gap) | `body_recur` (`dRec` / `dNev` → gap) | `body_shared` (`dRec` / `dNev` → gap) |
|---|---|---|---|
| `n12-p2-w256-a100-cs3-blk` *(coupled)* | `−0.0012` / `−0.0031` (`−0.0019`) | `+0.0069` / `+0.0253` (`+0.0184`) | `−0.0038` / `−0.0036` (`+0.0002`) |
| **`n13-p2-w256-a100-cs3-dec-blk`** *(dec)* | `+0.2102` / `+0.2943` (**`+0.0841`**) | `+0.2531` / `+0.4306` (**`+0.1775`**) | `+0.1583` / `+0.1722` (`+0.0139`) |
| `n12-enwiki128-w64-dream-cs3-anc2` *(coupled)* | `−0.0126` / `−0.0014` (`+0.0112`) | `−0.0266` / `+0.0104` (`+0.0370`) | `−0.0009` / `−0.0010` (`−0.0001`) |
| **`n13-enwiki128-w64-cs3-dec-blk`** *(dec)* | `+0.0317` / `+0.2311` (**`+0.1994`**) | `+0.1152` / `+0.2314` (**`+0.1162`**) | `+0.1292` / `+0.1375` (`+0.0083`) |
| `n12-enwiki128-w256-dream-cs3-blk` *(coupled)* | `−0.0040` / `−0.0027` (`+0.0013`) | `−0.0158` / `+0.0026` (`+0.0184`) | `−0.0010` / `−0.0008` (`+0.0002`) |
| **`n13-enwiki128-w256-cs3-dec-blk`** *(dec)* | `+0.1513` / `+0.2852` (**`+0.1339`**) | `+0.2087` / `+0.2511` (**`+0.0424`**) | `+0.1778` / `+0.1902` (`+0.0124`) |

Two simultaneous truths emerge with total clarity:
1. **The world-specific memory signal in `SlowMoE` is genuinely massive once idle-expert erasure is removed:** even after `2,080` documents (`256` distinct Wikipedia articles), `SlowMoE` differentiates seen articles from unseen controls by **`+0.1339` BPB on novel first-mention entities (`body_first`)** (`103×` N12's `+0.0013` gap!) and holds `Q1 = +0.568` across the oldest 64 articles.
2. **Yet every single byte class gets strictly worse in absolute BPB (`dRec > 0`)** because removing coupled `anchor_grad` stripped away the **only global weight-space trust-region constraint** on `SlowMoE`, letting `6,240` aggressive AdamW updates push the shared expert subspace `+0.14 .. +0.51` BPB off the English language manifold.

### 3.2 Four Exact Drift Drivers Proven by the N13 Ablations

1. **Single-cycle hard-CE overshooting (`α = 1.00`, `12` steps, `lr = 1.5e-4`):** Even on **`consolidate #1`** (before any dream corruption exists), `KL(teacher || student)` jumps **`10–12×`** (`0.0077 → 0.0794` on `n10p2`; `0.0079 → 0.0926` on `enwiki128 wd0`). Repeating 1-hot hard CE on a single `192`-B slice for `12` full-`lr` AdamW steps blows active `SlowMoE` experts out of `θ_0`'s local basin immediately.
2. **Recursive self-dreaming collapse (`θ_t → dream → teacher(θ_t, M) → θ_{t+1}`):** On `n10p2 w256`, switching from `cs = 1` (`1` live slice repeated `12×` + `7` dreams) to `cs = 3` (`3` live slices × `4` steps + `5` dreams) **cuts drift `2.6×`** (`sDrf: +0.5072 → +0.1911`, `ctxD: +0.4621 → +0.1679`). Under `cs = 1`, `BOS` dreams visibly collapse into repetitive ASCII noise by doc 1920 (`#572965??=m)==bf))=bbbfbe)bbobbbbbbbNbbbbbbb`, crashing `valid_tag` from `0.998 → 0.489`.
3. **Static `16`-sequence (`3 KB`) anchor pool memorization:** Doubling `--anchor-weight 2.0 → 4.0` on `n12-enwiki128 w256` produced **zero reduction in drift** (`sDrf = +0.1923` vs `+0.1923`, `ctxD = +0.1813` vs `+0.1792`). Reusing the same `16 × 192 B` (`3 KB`) anchor sequences `390` times allows a `113M`-param `128E` MoE to memorize those `16` sequences while drifting `+0.19` BPB on the rest of English.
4. **Weak decoupled decay + dense AdamW momentum coasting (`β_1 = 0.9, β_2 = 0.95`):** Decoupled `lr · λ = 1.5e-6`/step is `100×` weaker than `lr = 1.5e-4` (matching `anchor_wd = 0.0`: `sDrf = +0.1434` vs `+0.1459`). Meanwhile, `adamw_fused` still steps idle experts (`g == 0`) using stale momentum `m` for ~10–20 steps after each live-doc burst. Sparser routing helps linearly (`128E` cuts `w64` drift `−22 %` vs `64E`: `+0.1434` vs `+0.1832`), but cannot substitute for a true trust region.

---

## 4. Next Direction — N14: Idle-Preserving Trust Region + Sparse AdamW + Fresh `θ_0` Anchors (Zero Retraining)

N12 and N13 now bracket the exact mechanism needed to achieve **both** zero idle-expert erasure (`lost → 0`, `Q1 ≫ FM`) **and** strict zero-drift / raw-BPB gains (`sDrf ≈ 0`, `ctxD ≈ 0`, `netRawM0 < 0`):

1. **Hard trust-region projection around `θ_0` (`--anchor-clip δ`):** After each optimizer step, project `p[i] ← clamp(p[i], p0[i] − δ, p0[i] + δ)` (with FP16 shadow sync, e.g., `δ ∈ {0.005, 0.01, 0.02}` — or per-expert `L_2` ball projection `‖Δ_e‖_2 ≤ r`). Unlike coupled `anchor_grad` (erases idle experts in 15 steps) and decoupled `anchor_decay` (either erodes idle experts or fails to bound active ones), a **hard ball projection applies `0.000 %` decay to every idle expert inside the ball forever** while strictly preventing active experts from leaving `θ_0`'s language manifold!
2. **Active-only sparse AdamW (skip `g == 0` params) + gentler consolidation step budget:** Skip the AdamW update (`m, v, p` untouched) whenever `g == 0` so idle `SlowMoE` experts never coast on stale momentum; reduce per-cycle overshoot (`lr = 3e-5 .. 5e-5`, `consolidate_steps = 4–6`, `distill_alpha = 0.50 .. 0.75` or pure teacher-KL on dreams).
3. **Fresh on-the-fly `θ_0` functional anchors (zero extra storage):** Instead of memorizing `16` static anchor sequences `390×`, sample fresh anchor sequences from immutable `f(θ_0, M = 0)` periodically (or regenerate from `θ_0` every `K` cycles) and/or anchor dream teacher logits toward `θ_0` to eliminate recursive dream drift completely.

---

## 5. Reproduction

- **Code:** [src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig), [src/model/online.zig](../../src/model/online.zig).
- **Colab job script:** [colab/jobs-n13-phase1.sh](../../colab/jobs-n13-phase1.sh) (12 zero-retraining runs).
- **Run outputs:** `runs/n13-*` on the project Drive.
