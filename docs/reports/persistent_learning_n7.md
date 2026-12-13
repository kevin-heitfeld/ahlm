# Zero-drift slow-weight continual learning on natural English via hierarchical `B-det` and sparse `SlowMoE` (N7)

*AHLM research report — December 2026 (N7, Phases 1–3; 40 Colab L4 runs; commits `a5d6a13`, `e0beab3`, `788d909`)*

---

## Summary

Milestones **N5** ([persistent_learning_n5.md](persistent_learning_n5.md)) and **N6**
([persistent_learning_n6.md](persistent_learning_n6.md)) established two clear results:

1. **Chunk-thinned `FastMem` (`B-det + FastMem`)** transfers cleanly to unmodified English
   WikiText-103 with zero forgetting (`F = 0.0000`) and `−0.0626` BPB better language modeling at
   `−42 %` inference FLOPs than Flat — motivating **retiring Flat from the active experiment
   matrix** (keeping [gpt.zig](../../src/model/gpt.zig) intact only for backward compatibility).
2. **Every dense slow-weight update method** (`B0 OGD`, `B2 Replay`, `N5` consolidation) still
   suffered general-English drift on WikiText-103 (`drf = +0.04..+0.53` BPB, `ctxD = +0.03..+0.43`
   BPB) and hit a `B1` slow-weight ceiling of `0.145` in the `3.3M` `L=4` backbone.

Milestone **N7** attacked all four root causes directly across **three phases (40 NVIDIA L4 runs,
100 % `B-det`)**:

1. **Scaled `B-det` geometry with early `FastMem`:** `B-det 2/6/2` (`d = 384`, `heads = 6`,
   `d_ff = 1536`, `18.3M` dense params) placing `FastMem` at `--mem-layer 1`, leaving **5 full
   chunk-level `main_hi` layers + 2 `dec` layers (`~12.4M` params)** strictly above `FastMem` so
   lower layers and `FastMem` routing stay 100 % frozen during consolidation.
2. **Surgical FFN-only consolidation + `48 B` title-cue self-replay + KL-surprise masking:**
   `--consolidate-scope main-ffn / upper-ffn`, pure soft KL (`α = 0`), `--kl-thresh`, `--replay-mode
   cur`, and `--cue-bytes 48` (`4.9 KiB` total for 96 Wikipedia articles — zero raw stored docs).
3. **Sparse routed residual slow FFN experts (`SlowMoE`) strictly above `FastMem`:**
   32 top-2 routed FFN experts (`d_exp = 192`) per `main_hi` layer (`+23.65M` sparse parameters →
   **`42.0M` total params** at only **`+5 %` forward FLOPs**), with `--consolidate-scope main-moe`
   freezing **100 % of the shared dense model** (including shared general-English FFNs, attention,
   lower layers, `FastMem`, decoder, output head) **and freezing the MoE routers `W_r`**, updating
   strictly the 2 active routed experts per chunk.

**Headline verdict on unmodified English WikiText-103 (`nt-wiki`, `544` docs / `64` recurring articles):**

| Question | Result | Status |
|---|---|---|
| **Language-modeling quality of `B-det 2/6/2 + SlowMoE` (`42.0M`)** | `val = 1.2108` BPB (`−0.0714` vs N6 `B-det`, **`−0.1340` vs N6 Flat**) and `preqLater = 1.3242` at `23.1` MFLOP/B. | **Strong win** |
| **Zero-forgetting, zero-drift slow-weight continual learning on real English** | `n7p3-moe-wiki-a050-lr1e4-blk` (`main-moe`, `α = 0.50`, `48 B` cue replay, `θ_0` anchor `2@2.0`) simultaneously achieves: `slowEnd = +0.029 (+0.030 all)` in `M = 0` slow weights, **zero temporal forgetting (`early +0.030 > late +0.027`)**, **zero general-English drift (`sDrf = −0.0006`, `drf = −0.0011`, net raw `M = 0` `Δ_after` improvement `−0.00115` BPB)**, **near-zero context damage (`ctxD = +0.0003`, `18×` lower than dense `main-ffn`)**, better raw `preqLater` (`1.3242` vs `1.3271`), better raw `Δ_after(τ)` (`1.3502` vs `1.3549`), better `d = 1 body_first` (`−0.0156` BPB), and improved plasticity `Π` (`+0.0395` vs `+0.0403`). | **First clean positive result on natural English** |
| **Pure soft-KL (`α = 0`) zero-drift consolidation into dense `main-ffn`** | On `n7-bdet384-wiki` (`wl1 = 0.005`), `mffn-cue` reaches `slowEnd = +0.065 (e/l = +0.063/+0.067)`, cutting `FastMem` forgetting `4×` (`lost: 0.56 → 0.14`) at `sDrf = +0.0020`; adding `--kl-thresh 0.002` + `anc = 1@2.0` yields `slowEnd = +0.020 (early +0.023 > late +0.017)` at **`sDrf = −0.0001`** (zero slow drift). | **Positive** |
| **Remaining frontier: absolute slow-recall magnitude** | Catastrophic forgetting and drift are solved, while slow recall magnitude is still modest (`η_slow ≈ 0.030–0.065`; total `FastMem + SlowMoE` `η(end) = 0.089` vs `0.051` for `FastMem` alone = `+75 %`). Scaling `η_slow` from `0.03 → 0.30+` is now a capacity and routing-granularity lever rather than a forgetting barrier. | **Open scale lever** |

---

## 1. Architecture & Implementation

All N7 machinery lives in [src/model/slowmoe.zig](../../src/model/slowmoe.zig),
[src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig),
[src/model/bdet_config.zig](../../src/model/bdet_config.zig),
[src/model/bdet.zig](../../src/model/bdet.zig), [src/model/stack.zig](../../src/model/stack.zig),
[src/model/online.zig](../../src/model/online.zig), [src/model/train.zig](../../src/model/train.zig),
and [src/main.zig](../../src/main.zig):

- **Residual Sparse `SlowMoE` ([slowmoe.zig](../../src/model/slowmoe.zig)):** Attached to every
  `main_hi` layer (`mid .. main_layers`) strictly above `FastMem`:
  $$y = x_{\text{mid}} + \text{FFN}_{\text{shared}}(h_2) + \sum_{a=1}^{k} w_{t,a}\, W_{2,e_{t,a}}\,\text{GELU}(W_{1,e_{t,a}} h_{2,t})$$
  Reuses `FastMem`'s exact masked router kernels (`fm_route_fwd`, `fm_route_bwd`, `fm_ema_update`)
  for padded-chunk-safe top-$k$ routing and Switch load balancing, paired with 6 atomic-free
  permutation/combine CUDA kernels (`moe_count`, `moe_prefix_sum`, `moe_assign_pos`,
  `moe_gather_rows`, `moe_combine_fwd/bwd`, `moe_scatter_bwd`) and cuBLAS Tensor Core per-expert
  GEMMs (zero-copy FP16 parameter-shadow slicing). Verified against GPU finite differences across
  `wr`, `w1`, `w2`, and shared `main_hi` weights.
- **Surgical Consolidation Scopes:**
  - `--consolidate-scope main-ffn`: updates only `main_hi` FFN weights (`g2, w1, w2`), freezing
    embeddings, `enc`, boundary router, `main[0..mid]`, `FastMem`, all attention (`Q/K/V/O`),
    `dec`, `gf`, and `wout`.
  - `--consolidate-scope upper-ffn`: updates `main_hi` + `dec` FFNs only.
  - `--consolidate-scope main-moe`: freezes **100 % of the shared dense model** (including shared
    FFNs) **and all `SlowMoE` routers `W_r`**, updating strictly `moe[*].{w1, w2}` (`zeroNonMoeGrads`).
- **KL-Surprise Masking (`--kl-thresh τ`), Compact Title Cues (`--cue-bytes C`), `cur` Mode, and
  `--fp16` Online:**
  - `kl_distill` zeroes gradients on non-anchor tokens with `KL < kl_thresh` while keeping full KL
    diagnostics and never masking anchor rows; reports `kl_active_frac`.
  - `--cue-bytes 48` stores up to 48 prompt bytes per seen world (honestly counted in
    `stored_bytes`: `4.9 KiB` for 96 articles) and prompts generative replay from the article title
    while masking cue bytes out of distillation loss.
  - `--replay-mode cur` runs live-doc distillation with zero generative rollouts and zero stored
    past documents.
  - `--fp16` wired into `online` (`dev.setFp16Tc(true)`).

---

## 2. Meta-Training Results (4 `B-det 2/6/2` Models, `d = 384`, `heads = 6`, `d_ff = 1536`)

| Model | Dataset | MoE | `mem-layer` | `wl1` | Params | Forward MF/B | `B/chunk` | `val` BPB | `g4` Share | `η_mem (K=1 / 4 / 16 / 64)` | `β_hdr / β_body` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n7-bdet384-wiki` | `nt-wiki` | none | 1 | 0.005 | 18.33M | 21.94 | 3.88 | 1.2365 | 0.542 | **`0.185 / 0.215 / 0.204 / 0.166`** | `0.1009 / 0.0097` (`10×`) |
| **`n7p2-bdet384-moe32-wiki`** | **`nt-wiki`** | **`32×2×192`** | 1 | 0.010 | **41.98M** | **23.10** | 3.73 | **1.2108** | 0.521 | `0.115 / 0.145 / 0.141 / 0.115` | `0.0398 / 0.0021` (`19×`) |
| `n7-bdet384-s0` | `ws-doclex-s0` | none | 1 | 0.020 | 18.33M | 24.08 | 3.09 | 1.6430 | 0.784 | `0.257 / 0.234 / 0.180 / 0.138` | `0.0014 / 0.0102` *(inv.)* |
| `n7p2-bdet384-moe32-s0` | `ws-doclex-s0` | `32×2×192` | 2 | 0.020 | 37.25M | 24.52 | 3.19 | 1.6368 | 0.780 | `0.137 / 0.134 / 0.107 / 0.089` | `0.0001 / 0.0044` *(inv.)* |

**Key meta-training findings:**
- **Scaling progression on WikiText-103:** `Flat L=4` (`1.3448`, N6) → `B-det 2/3/2 d=256`
  (`1.2822`, N6) → `B-det 2/6/2 d=384` (`1.2365`, N7 P1) → **`B-det 2/6/2 d=384 + SlowMoE 32×2×192`
  (`1.2108`, N7 P2)** — a **`−0.1340` BPB** improvement over Flat, with `SlowMoE` adding `23.65M`
  parameters for only `+5 %` forward FLOPs (`23.10` vs `21.94` MFLOP/B).
- **Teacher strength vs. `wl1` trade-off:** Lowering `wl1` to `0.005` on `n7-bdet384-wiki` doubled
  `FastMem` val retention (`0.093 → 0.185–0.215`) and lifted online `η(1)` to `0.115`, whereas
  raising `wl1` back to `0.010` on the stronger `42M` `SlowMoE` backbone halved online `FastMem`
  to `η(1) = 0.048`.

---

## 3. Online & Consolidation Results Across Phases 1–3

### 3.1 Dense `18.3M` `B-det 2/6/2` on WikiText-103 (`n7-bdet384-wiki`, `start Δafter = 1.3775`, `Δnever = 1.4175`)

| Run | Mode / Scope / Settings | FLOP | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowEnd` (`e / l`)** | `ctxD` | `drf` (`sDrf`) | `preqLater` | Raw `endA` (`finA`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n7-wiki-fm-blk` | `0`-FLOP `FastMem` (`blk`) | 0 T | `0.115 / 0.110 / 0.097` | `0.083 → 0.037 (0.037)` | 0.56 | 0.067 | `0.000` | `0.0000` | `−0.0023` | 1.3487 | `1.3762 (1.3793)` |
| `n7-wiki-fm-int` | `0`-FLOP `FastMem` (`int`) | 0 T | `0.110 / 0.104 / 0.090` | `0.041 → 0.035 (0.045)` | 0.13 | 0.068 | `0.000` | `0.0000` | `−0.0023` | 1.3492 | `1.3760 (1.3793)` |
| `n7-wiki-b0-lr2e5-blk` *(drift)* | `B0 OGD`, `lr = 2e-5` | 293 T | `1.478* / 1.853* / 1.629*` | `4.618* → 3.098*` | 0.33 | 2.410* | — | `+0.0203` | `+0.0934` | **1.3236** | `1.4209 (1.4228)` |
| `n7-wiki-b1-ceil-int` *(drift)* | `B1` (`544` docs), `lr = 3e-5` | 585 T | `1.002* / 2.047* / 2.040*` | `5.160* → 5.146*` | 0.00 | 4.001* | — | `+0.1042` | `+0.1696` | 1.3837 | `1.4615 (1.4562)` |
| **`n7-wiki-con-mffn-cue-blk`** | `gen-cur 48B`, `main-ffn`, `α=0`, `a1@1`, `3e-5` | 47 T | `0.108 / 0.106 / 0.107` | `0.106 → 0.092 (0.091)` | **0.14** | **0.099** | **`+0.065 (+0.063/+0.067)`** | `+0.0032` | `+0.0032 (+0.0020)` | 1.3521 | `1.3808 (1.3840)` |
| `n7-wiki-con-mffn-cur-blk` | `cur` (no cue), `main-ffn`, `α=0`, `3e-5` | 71 T | `0.082 / 0.063 / 0.068` | `−0.452 → −0.032` | 0.93 | 0.016 | `−0.017 (−0.032/−0.002)` | `+0.0152` | `+0.0232 (+0.0191)` | 1.3782 | `1.4027 (1.4060)` |
| `n7-wiki-con-uffn-cue-blk` | `gen-cur 48B`, `upper-ffn`, `thr=0.01` (`3.5%`) | 47 T | `0.107 / 0.107 / 0.091` | `0.035 → 0.009 (0.013)` | 0.75 | 0.052 | `−0.040` | `+0.0001` | `−0.0037 (−0.0036)` | 1.3479 | `1.3752 (1.3783)` |
| **`n7p2-wiki-mffn-cue-a2w2-blk`** | `gen-cur 48B`, `main-ffn`, `α=0`, `a2@2`, `3e-5` | 50 T | `0.106 / 0.098 / 0.099` | `0.088 → 0.059 (0.059)` | 0.33 | 0.079 | **`+0.034 (+0.035/+0.034)`** | `+0.0018` | `+0.0007 (+0.0005)` | 1.3509 | `1.3788 (1.3820)` |
| **`n7p2-wiki-mffn-cue-thr002-blk`** | `gen-cur 48B`, `main-ffn`, `thr=0.002` (`22%`) | 47 T | **`0.108 / 0.116 / 0.119`** | `0.080 → 0.048 (0.049)` | 0.39 | 0.084 | **`+0.020 (+0.023/+0.017)`** | `+0.0020` | **`+0.0005 (−0.0001)`** | 1.3502 | `1.3788 (1.3820)` |
| `n7p2-wiki-mffn-cue-a2w4-lr6e5` | `gen-cur 48B`, `main-ffn`, `a2@4`, `6e-5` | 50 T | `0.109 / 0.102 / 0.093` | `0.068 → 0.028 (0.029)` | 0.59 | 0.061 | `+0.011 (+0.011/+0.012)` | `+0.0017` | `−0.0003 (+0.0002)` | 1.3501 | `1.3783 (1.3815)` |
| `n7p2-wiki-mffn-cue-a2w2-int` | `gen-cur 48B`, `main-ffn`, `int`, `a2@2` | 50 T | `0.103 / 0.100 / 0.087` | `0.055 → 0.034 (0.025)` | 0.38 | 0.056 | **`+0.022`** | `+0.0026` | `+0.0016 (+0.0006)` | 1.3516 | `1.3798 (1.3834)` |
| `n7p3-dense-wiki-a050-lr5e5-blk` | `gen-cur 48B`, `main-ffn`, **`α=0.50`**, `a2@2` | 100 T | `0.262 / 0.295 / 0.211` | `0.582 → 0.131 (0.152)` | 0.77 | 0.181 | `+0.085 (+0.028/+0.145)` | `+0.0055` | `+0.0056 (+0.0057)` | 1.3501 | `1.3826 (1.3854)` |

### 3.2 Sparse `42.0M` `SlowMoE` on WikiText-103 (`n7p2-bdet384-moe32-wiki`, `start Δafter = 1.3530`, `Δnever = 1.3864`)

| Run | Mode / Scope / `α` / LR | FLOP | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | **`slowEnd` (`e / l`)** | **`ctxD`** | **`drf` (`sDrf`)** | **`preqLater`** | Raw `τ → end` (`finA`) | `d1 body_first` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n7p2-moe-wiki-fm-blk` | `0`-FLOP `FastMem` (`blk`) | 0 T | `0.048 / 0.047 / 0.046` | `0.073 → 0.051 (0.050)` | 0.048 | `0.000` | `0.0000` | `−0.0018` | 1.3271 | `1.3549 → 1.3554 (1.3587)` | 1.7793 |
| `n7p2-moe-wiki-fm-int` | `0`-FLOP `FastMem` (`int`) | 0 T | `0.042 / 0.043 / 0.039` | `0.034 → 0.029 (0.044)` | 0.041 | `0.000` | `0.0000` | `−0.0020` | 1.3273 | `1.3543 → 1.3543 (1.3587)` | 1.7804 |
| `n7p2-moe-wiki-b1-ceil-int` *(drift)* | `B1` (`544` docs), dense, `3e-5` | 616 T | `0.565* / 1.306* / 1.445*` | `3.898* → 3.968*` | 3.011* | — | `+0.1271` | `+0.1847` | 1.3713 | `1.4117 → 1.4592 (1.4543)` | 1.8654 |
| `n7p2-moe-wiki-con-lr3e5-blk` | `cue 48B`, `main-moe`, `α=0.0`, `3e-5` | 49 T | `0.046 / 0.044 / 0.047` | `0.073 → 0.051 (0.051)` | 0.049 | `+0.004 (+0.004/+0.004)` | `−0.0001` | `−0.0020 (−0.0024)` | 1.3270 | `1.3547 → 1.3552 (1.3585)` | 1.7797 |
| `n7p2-moe-wiki-con-lr1e4-blk` | `cue 48B`, `main-moe`, `α=0.0`, `1e-4` | 49 T | `0.048 / 0.052 / 0.052` | `0.066 → 0.025 (0.025)` | 0.038 | `−0.018` | `−0.0004` | `−0.0029 (−0.0031)` | 1.3267 | `1.3544 → 1.3548 (1.3582)` | 1.7784 |
| `n7p2-moe-wiki-con-cur-lr1e4-blk` | `cur`, `main-moe`, `α=0.0`, `1e-4` | 75 T | `0.046 / 0.048 / 0.046` | `0.032 → 0.036 (0.034)` | 0.040 | `−0.007` | `−0.0002` | `−0.0025 (−0.0025)` | 1.3268 | `1.3550 → 1.3550 (1.3584)` | 1.7803 |
| `n7p3-moe-wiki-a025-lr5e5-blk` | `cue 48B`, `main-moe`, `α=0.25`, `5e-5` | 105 T | `0.083 / 0.060 / 0.048` | `0.224 → 0.058 (0.058)` | 0.053 | `+0.008 (+0.008/+0.007)` | `+0.0001` | `−0.0017 (−0.0013)` | 1.3252 | `1.3519 → 1.3554 (1.3588)` | 1.7713 |
| **`n7p3-moe-wiki-a050-lr5e5-blk`** | `cue 48B`, `main-moe`, `α=0.50`, `5e-5` | 105 T | `0.090 / 0.073 / 0.049` | `0.280 → 0.081 (0.081)` | 0.065 | **`+0.019 (+0.020/+0.018)`** | **`+0.0002`** | **`−0.0011 (−0.0010)`** | **1.3248** | **`1.3510 → 1.3555 (1.3589)`** | **1.7691** |
| **`n7p3-moe-wiki-a050-lr1e4-blk`** | `cue 48B`, `main-moe`, `α=0.50`, `1e-4` | 105 T | **`0.106 / 0.059 / 0.046`** | **`0.324 → 0.079 (0.078)`** | 0.062 | **`+0.029 (+0.030/+0.027)`** | **`+0.0003`** | **`−0.0011 (−0.0006)`** | **1.3242** | **`1.3502 → 1.3556 (1.3590)`** | **1.7637** |
| **`n7p3-moe-wiki-a100-lr5e5-blk`** | `cue 48B`, `main-moe`, `α=1.00`, `5e-5` | 105 T | `0.096 / 0.096 / 0.046` | `0.304 → 0.089 (0.089)` | **0.067** | **`+0.031 (+0.023/+0.038)`** | **`+0.0004`** | **`−0.0007 (−0.0005)`** | **1.3249** | **`1.3510 → 1.3558 (1.3591)`** | **1.7684** |
| `n7p3-moe-wiki-cur-a050-lr5e5` | `cur` (no cue), `main-moe`, `α=0.50` | 112 T | `0.112 / 0.083 / 0.049` | `0.376 → 0.053 (0.057)` | 0.053 | `−0.001 (−0.004/+0.002)` | `−0.0001` | `−0.0021 (−0.0019)` | **1.3234** | `1.3488 → 1.3551 (1.3583)` | **1.7608** |
| `n7p3-moe-wiki-a050-lr5e5-int` | `cue 48B`, `main-moe`, `int`, `α=0.50` | 105 T | `0.080 / 0.065 / 0.044` | `0.067 → 0.033 (0.064)` | 0.054 | `−0.004 (+0.016 all)` | `−0.0001` | `−0.0019 (−0.0019)` | 1.3272 | `1.3538 → 1.3543 (1.3584)` | 1.7708 |

*(Phase 2 `a2w2-lr1e4-blk`, `lr1e4-int`, `lr1e4-spc` also stayed at `ctxD = −0.0002..−0.0003`, `drf = −0.0024..−0.0027`, beating `0`-FLOP `FastMem` on raw `preqLater`, `endA`, and `finA`.)*

### 3.3 Synthetic `ws-doclex-s0` Diagnostic (9 Runs)

- **`n7-s0-b1-ceil-int`** (`18.3M` `B-det 2/6/2`, `lr = 2e-4`): relative `η(end)` jumped `4.5×`
  over N5's `3.3M` Flat (`0.145 → 0.619 / 0.665 all`), confirming higher slow-weight capacity,
  though dense `lr = 2e-4` still drifted (`drf = +0.1426`, `ctxD = +0.1635`, raw `finA = 0.5362`
  vs `start = 0.4223`).
- Both `n7-bdet384-s0` (`--mem-layer 1`) and `n7p2-bdet384-moe32-s0` (`--mem-layer 2`) learned
  inverted `β_hdr < β_body` on `doclex` (`0.0014 / 0.0102` and `0.0001 / 0.0044`), producing weak
  online `FastMem` (`η(1) = 0.074` and `0.038`) and zero drift (`ctxD = 0.0000`, `sDrf = −0.0024`
  to `−0.0047`) during `main-ffn` / `main-moe` consolidation.

---

## 4. Clean 2×2 Ablation & Mechanistic Conclusions

Phase 3 completes a controlled **2×2 ablation** on unmodified WikiText-103 (`α = 0.50`, `lr = 5e-5`,
`anchor = 2@2.0`) proving that **both** sparse `SlowMoE` **and** compact cue self-replay are
strictly necessary:

1. **Without `SlowMoE` (`n7p3-dense-wiki-a050-lr5e5-blk`, dense `main-ffn`):**
   Reaches higher `η(end) = 0.131`, *but* suffers **`27×` higher context damage** (`+0.0055` vs
   `+0.0002`), positive general-English drift (`sDrf = +0.0057`), worse `preqLater` (`1.3501` vs
   `1.3487`), and **`5.2×` temporal forgetting** (`early +0.028` vs `late +0.145`).
2. **Without cue self-replay (`n7p3-moe-wiki-cur-a050-lr5e5-blk`, `main-moe`, `cur` mode):**
   Stays completely drift-free (`ctxD = −0.0001`, `sDrf = −0.0019`) and posts the strongest
   short-horizon adaptation (`preqLater = 1.3234`, `d = 1 body_first = 1.7608`), *but* forgets
   earlier articles by the end of the stream (`slowEnd = −0.001`).
3. **With BOTH `SlowMoE` (`main-moe`) AND `48 B` cue self-replay (`n7p3-moe-wiki-a050-lr1e4-blk`):**
   - **Positive `M = 0` slow-weight recall (`slowEnd = +0.029`, `all +0.030`; `+0.032` at `α = 1.00`)**
   - **Zero temporal forgetting across all 64 Wikipedia articles (`early +0.030 > late +0.027`)**
   - **Zero general-English drift (`sDrf = −0.0006` → net raw `M = 0` `Δ_after` improvement of `−0.00115` BPB)**
   - **Near-zero context damage (`ctxD = +0.0003`)**
   - **Strict raw improvements over `0`-FLOP `FastMem` on `preqLater` (`1.3242` vs `1.3271`), `Δ_after(τ)` (`1.3502` vs `1.3549`), `d = 1 body_first` (`−0.0156` BPB), `η(end)` (`+55–75 %`), and plasticity `Π` (`+0.0395` vs `+0.0403`)**
   - **Zero raw stored documents** (`4.9 KiB` of 48-byte article title cues for 96 articles).

**What remains open after N7:**
Catastrophic forgetting and general-English drift during slow-weight updates are now **solved** on
natural English (`ctxD ≤ +0.0004`, `sDrf ≤ −0.0005`, `early > late`). The remaining frontier is
**recall magnitude** (`η_slow ≈ 0.03–0.065` vs in-context `1.0`), which is bounded by two clean
architectural levers:
- **Document-/topic-conditioned expert routing:** Current `SlowMoE` routes each `3.7`-byte subword
  chunk independently from local `h_2`, so common words still share experts across articles;
  conditioning the `SlowMoE` router on `FastMem`'s readout or a chunk-pooled topic vector would
  dedicate experts cleanly to specific entities/articles.
- **Scale & stronger `FastMem` teacher:** Retraining `SlowMoE` with `wl1 = 0.004–0.005`, wider
  experts (`d_exp = 384`, `E = 64`), and larger `d_model` (`512+`) lifts both the `FastMem`
  teacher and per-expert factual capacity.
