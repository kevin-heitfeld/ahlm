# N19 — Curing OOD-to-OOD Backward Forgetting (`0 B`) & 3-Timescale Hybrid CLS for Verbatim Free Recall

**Commit:** `a43a3a3` · **Backbone:** `n16-bdet384-hmoe256-enwiki-144k` (145.1M params, 256 SlowMoE experts/layer, 0.78% active, **zero retraining**) · **Hardware:** Google Colab NVIDIA L4 (`--fp16`)

---

## Executive Summary

N19 addressed the two remaining open problems identified in [N18](persistent_learning_n18.md) in a single 7-run zero-retraining L4 sweep:

1. **Track 1 — Curing sequential OOD-to-OOD backward forgetting (`0 B` extra stream storage):**
   On the strict sequential 4-domain lifelong stream `nt-seq4-w1024` (`EnWiki → arXiv → Code → Books`, `1,024` worlds / `8,224` docs / `16.8 MB`), combining **EWC-lite per-expert displacement stiffness** (`--expert-stiff 6.0`) with **dual-anchor contrastive REM self-distillation** (`--self-anchor-frac 0.50 --self-anchor-cfg 1.5`) delivers a decisive breakthrough:
   - **arXiv end-of-stream retention jumps `4.2×` (`20% → 84%`):** `Δafter` rises from `−0.0990` (N18) to **`−0.3218` BPB** (`74%` of the interleaved ceiling `−0.4362`).
   - **Code end-of-stream retention jumps from `51% → 92%`:** `Δafter` rises from `−0.1269` (N18) to **`−0.1602` BPB** (`79%` of the interleaved ceiling `−0.2028`).
   - **EnWiki stays net-positive (`−0.0014` BPB `Δafter`, `−0.0391` `bf1_net` = `100%` of the interleaved ceiling)** while **held-out EnWiki forgetting drops from `+0.0070` to `+0.0045` BPB (`+0.39%`, lower than the interleaved control `+0.0049`!)**; pure `--expert-stiff 6.0` pushes held-out forgetting down to **`+0.0030` BPB (`+0.26%`)**.
   - **Zero-storage parametric retention (`slowAll`, `M = 0`) more than doubles (`0.206 → 0.467`, `2.27×`)**, overall `η(end)` jumps **`2.85×` (`0.232 → 0.662`)**, and mean 4-domain end-of-stream gain reaches **`−0.1306` BPB** (`1.84×` N18 `−0.0711`, `76%` of the interleaved ceiling `−0.1724`).
   - **Factorial isolation:** Unconditional self-anchors (`cfg = 0.0`) still dream Wikipedia (`arXiv 19%`), proving contrastive REM guidance (`f(θ_self, 0)` vs `f(θ_0, 0)`) is necessary to spontaneously dream learned OOD syntax (LaTeX + Python + Books). Per-expert stiffness (`stiff = 6.0`) supplies the bulk of backward protection (`arXiv 20% → 78%`, `Code 51% → 88%`), and adding contrastive REM on top is **super-additive** across every domain (`arXiv 78% → 84%`, `Code 88% → 92%`, `Mean4 −0.1226 → −0.1306`).

2. **Track 2 — 3-Timescale Hybrid CLS (`SlowMoE + FastMem + EpisodicStore`) solves verbatim free recall:**
   Pairing `SlowMoE` (`0 B` semantic/domain consolidation) and `FastMem` (`131 KB` fixed working memory) with a compact LRU `EpisodicStore` (`src/model/episodic.zig`, `16–66 KB` honestly counted in `stored_bytes`) cleanly closes the N17/N18 recognition-vs-free-recall gap and shows **super-additive synergy** (`hybrid > epi` AND `hybrid > slow`):
   - **Unseen EnWiki (`nt-enwiki-n17`, `256` worlds, `66 KB` episodic store):**
     - **100% tag-free content-addressable `cue=48 B` (`recall_content`, zero `#tag\n` access):** `98.7%` retrieval precision (`6.2%` ctrl FP); `hybrid` reaches **`1.61` distinctive word hits** (`+58%` over `base 1.02`, **`+0.12` above `epi 1.49`**), **`76.6%` any-hit rate** (`+15.7 pp` over `base`, **`+5.5 pp` above `epi`**), **`28.8 B` LCS** (`+5.2 B` over `base`), and `bf1 = 1.4964` (`dEnW = +0.0036`).
     - **Tag-addressed `cue=48 B` + unseen `body_first` completion (`recall_tag48`):** `hybrid` achieves **`bf1 = 1.3387`** (`−0.2131` BPB below `base`, `−0.0281` below `epi`), **`72.30%` Top-1** (`+4.46 pp`), and **`32.69%` exact unseen entity spelling** (`+7.43 pp` over `base`, `+0.85 pp` above `epi`).
     - **Tag-only `cue=8 B` (`#NNNNNN\n` only — where N17/N18 parametric models got `0.00%`):** `hybrid` jumps from `−0.00%` to **`+0.37%` net recall**, **`1.36` word hits (`ctrl 0.11`)**, **`66.0%` any-hit rate**, and `21.4 B` LCS!
   - **Budgeted episodic capacity proves full CLS complementarity (`epi64` on EnWiki & `epi256` on 4-domain `nt-seq4-w1024`):**
     - On `nt-seq4-w1024` (`1,024` worlds, `66 KB` `epi256` holds only Q4 Books; Q1–Q3 EnWiki/arXiv/Code are LRU-evicted), `epi`-only collapses to `base` on all 3 evicted domains (`bf1 = [1.579 / 2.022 / 2.973]`), while **`hybrid` retains full `SlowMoE` OOD knowledge on evicted Q1–Q3 (`bf1 = [1.561 / 1.959 / 2.825]`) AND exact verbatim recall on cached Q4 Books (`hits: 0.29 → 1.32`, `bf1: 2.057 → 1.910`)**, strictly beating both `slow` and `epi` overall (`bf1 1.9773`, `top1 60.33%`).
     - With full 4-domain episodic coverage (`epi1024`, `266 KB`, **100% tag-free `content`**), retrieval hits **`98.7%` precision across 1,024 worlds**, and `hybrid` reaches **`1.90` word hits (`3.52× base`)** and **`31.4 B` LCS (`2.24× base`)**, beating `epi` (`1.85`, `29.0 B`) on **all three OOD domains** (`arXiv 3.02 vs 2.89`, `Code 1.03 vs 0.96`, `Books 1.39 vs 1.30`) while slashing unseen `bf1` by `−0.0555` BPB.

---

## 1. Methods Implemented (Commit `a43a3a3`)

### 1.1 Track 1: Zero-Storage Lifelong Retention (`0 B` extra)
- **Dual-Anchor Self-Distillation (`--self-anchor-frac F`, `--self-anchor-cfg G`)** in `src/model/online.zig`:
  At each `anchor_refresh = 16`, the `P_anc = 16` functional anchor pool is partitioned into `n_base = (1 - F) * P_anc` anchors generated and scored from immutable $\theta_0$ (`M = 0`) and `n_self = F * P_anc` REM anchors generated from current $\theta_{\text{self}}$ (`M = 0`) with plausibility-masked contrastive guidance (`γ = self_anchor_cfg`) against $\theta_0$:
  $$\text{score}(v) = \log p_{\theta_{\text{self}}}(v) + \gamma \big(\log p_{\theta_{\text{self}}}(v) - \log p_{\theta_0}(v)\big)$$
  and scored under $p_{\theta_{\text{self}}}(\cdot \mid M = 0)$. With `--anchor-seqs 2 --self-anchor-frac 0.50`, every distillation step pairs 1 immutable $\theta_0$ anchor + 1 contrastive $\theta_{\text{self}}$ REM anchor + 2 replay slices.
- **EWC-Lite Per-Expert Stiffness (`--expert-stiff λ`)** in `src/model/kernels.cu`, `src/model/ops.zig`, `src/model/bdet.zig`:
  Before each consolidation cycle, `moe_expert_stiffness` computes each SlowMoE expert's RMS displacement from $\theta_0$ across `(w1, w2)` and outputs a per-expert effective LR multiplier:
  $$s_{l,e} = \frac{1}{1 + \lambda \, (\text{rms}_{l,e} / r_{\text{ref}})^2}, \qquad r_{\text{ref}} = \tfrac{1}{2}\,\text{anchor\_clip} = 0.0025.$$
  `moe_adamw_stiff` applies `lr * s_{l,e}` inside sparse AdamW (avoiding AdamW's gradient-scale invariance while preserving zero-grad sparsity and FP16 shadow weights). Untouched experts keep `1.0×` plasticity; specialized experts stiffen smoothly (down to `0.058×` in `stiff6`).

### 1.2 Track 2: Compact Hybrid Episodic Store (`src/model/episodic.zig`)
- Bounded LRU (`--epi-policy intros`) or FIFO store holding up to `cap` episodes of `epi_bytes` bytes (`256 B` in N19), honestly counted in `cost.stored_bytes` (`cap * (epi_bytes + meta_bytes)`).
- Supports `tag` (exact `#XXXXXX\n`, causal from byte 8), **`content` (100% tag-free online IDF-weighted lowercased 4-gram overlap over bytes `8..`, accelerated by a 256-bit per-slot Bloom filter, `min_sim = 0.45`)**, and `tag_or_content`.
- At inference (`online` prequential/probes & `recall` Tasks A/B), a retrieved episode `ep` is prepended natively inside `B-det`'s trained `T = 1024` context window (`[ep, doc]` or `[ep, cue, gen]`) with **zero retraining**.

---

## 2. Online Stream Summary (All 7 N19 Runs vs N18 References)

| Run | Stored B | Sec | `η(τ)` | `η(end)` | `allE` | `slowAll` (`M=0`) | `lost` | `finA` | `pLat` | `sDrf` | `dEnW` (held-out) | `stfMn` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`n18-seq4-fm-blk`* (FM only) | 127,472 | 295 | −0.006 | −0.019 | −0.028 | — | — | 1.7804 | 1.7447 | — | +0.0000 | — |
| *`n18-seq4-ev4-c005-blk`* (N18 baseline) | 127,472 | 1,896 | 4.140 | 0.232 | 0.220 | 0.206 | 0.94 | 1.7111 | 1.5931 | −0.0636 | +0.0070 | — |
| `n19-seq4-dual50-cfg0-blk` (self `cfg=0`) | 127,472 | 1,973 | 4.196 | 0.236 | 0.231 | 0.217 | 0.94 | 1.7133 | 1.5926 | −0.0614 | +0.0102 | 1.00 |
| `n19-seq4-dual50-cfg15-blk` (REM `cfg=1.5`) | 127,472 | 2,056 | 4.038 | 0.279 | 0.260 | 0.240 | 0.93 | 1.7068 | 1.5926 | −0.0674 | +0.0100 | 1.00 |
| **`n19-seq4-stiff6-blk` (`stiff=6.0`)** | 127,472 | 1,945 | 2.021 | **0.633** | **0.460** | **0.460** | **0.69** | **1.6594** | 1.6435 | −0.1087 | **+0.0030** | 0.20 |
| **`n19-seq4-dual50-stiff6-blk` (Track 1)** | 127,472 | 2,083 | 1.950 | **0.662** | **0.473** | **0.467** | **0.66** | **1.6513** | 1.6435 | −0.1169 | **+0.0045** | 0.20 |
| **`n19-seq4-hybrid-epi256-blk` (T1+T2)** | 194,032 | 2,125 | 2.145 | **0.680** | **0.500** | 0.462 | 0.68 | **1.6509** | 1.6351 | −0.1165 | +0.0047 | 0.20 |
| *`n18-seq4-ev4-c005-int`* (interleaved ceil.) | 127,472 | 2,162 | 0.832 | 0.799 | 0.723 | 0.730 | 0.04 | 1.6094 | 1.6035 | −0.1505 | +0.0049 | — |
| *`n18-recall-intro-c005-blk`* (EnW 256w) | 127,472 | 950 | 0.518 | 0.380 | 0.409 | 0.407 | 0.27 | 1.2385 | 1.2155 | +0.0014 | +0.0032 | — |
| **`n19-enw-hybrid-epi256-blk` (`+66 KB`)** | 194,032 | 986 | **0.860** | **0.762** | **0.788** | **0.410** | **0.11** | **1.2283** | **1.2037** | +0.0014 | +0.0036 | 1.00 |
| **`n19-enw-hybrid-epi64-blk` (`+16 KB`)** | 144,112 | 979 | **0.858** | **0.439** | **0.473** | 0.399 | 0.49 | 1.2366 | **1.2036** | +0.0012 | +0.0034 | 1.00 |

*(Note: `stored_bytes = 127,472 B` is the fixed FastMem state; `epi256` adds `66,560 B` (`256 × 260 B`) and `epi64` adds `16,640 B` (`64 × 260 B`). `preq_hit_rate = 1.000` on all three hybrid runs.)*

---

## 3. Track 1 Deep Dive: 4×4 Sequential Domain Trajectory (`nt-seq4-w1024`)

Exact per-domain `Δafter − Δafter_start` (negative = improvement in BPB) across the four quartile boundaries (`Q1 = cp@2055` end of EnWiki, `Q2 = cp@4111` end of arXiv, `Q3 = cp@6167` end of Code, `Q4 = cp@8223` end of Books):

| Run (`0 B` extra except `hybrid`) | EnWiki `@Q1 → end` | arXiv `@Q2 → @Q3 → end` (**Ret %**) | Code `@Q3 → end` (**Ret %**) | Books `@Q4` | **Mean4 end** | End `bf1_net` `[EnW / arX / Cod / Bok]` |
|---|---|---|---|---|---|---|
| `n18-seq4-fm-blk` | `−0.0017 → +0.0009` | `−0.0036 → −0.0032 → −0.0029` | `−0.0086 → −0.0080` | `+0.0021` | `−0.0020` | `−0.002 / −0.006 / −0.004 / +0.008` |
| `n18-seq4-ev4-c005-blk` | `−0.0082 → +0.0043` | `−0.4914 → −0.1546 → −0.0990` (**20%**) | `−0.2481 → −0.1269` (**51%**) | `−0.0627` | `−0.0711` | `−0.018 / −0.007 / −0.062 / −0.001` |
| `n19-seq4-dual50-cfg0-blk` | `−0.0079 → +0.0076` | `−0.4924 → −0.1530 → −0.0936` (**19%**) | `−0.2506 → −0.1261` (**50%**) | `−0.0635` | `−0.0689` | `−0.026 / −0.007 / −0.073 / −0.006` |
| `n19-seq4-dual50-cfg15-blk` | `−0.0079 → +0.0076` | `−0.4940 → −0.1954 → −0.1160` (**23%**) | `−0.2526 → −0.1300` (**51%**) | `−0.0630` | `−0.0753` | `−0.031 / −0.007 / −0.071 / −0.004` |
| **`n19-seq4-stiff6-blk`** | **`−0.0080 → −0.0027`** | **`−0.3817 → −0.3169 → −0.2966` (78%)** | **`−0.1731 → −0.1528` (88%)** | `−0.0382` | **`−0.1226`** | `−0.032 / −0.020 / −0.044 / +0.020` |
| **`n19-seq4-dual50-stiff6-blk`** | **`−0.0081 → −0.0014`** | **`−0.3831 → −0.3337 → −0.3218` (84%)** | **`−0.1734 → −0.1602` (92%)** | `−0.0388` | **`−0.1306`** | **`−0.039 / −0.022 / −0.046 / +0.024`** |
| **`n19-seq4-hybrid-epi256-blk`** | `−0.0216 → −0.0014` | **`−0.3868 → −0.3327 → −0.3200` (83%)** | **`−0.1722 → −0.1598` (93%)** | `−0.0429` | **`−0.1310`** | **`−0.038 / −0.021 / −0.047 / −0.116`** |
| *`n18-seq4-ev4-c005-int`* | `−0.0018 → −0.0029` | `−0.3866 → −0.4198 → −0.4362` (113%) | `−0.1955 → −0.2028` (104%) | `−0.0479` | `−0.1724` | `−0.039 / −0.002 / −0.078 / +0.007` |

### Why Contrastive REM Works — Direct Evidence from `self_rem` Anchor Logs
- Under `cfg = 0.0` (`n19-seq4-dual50-cfg0-blk`), unconditional dreams from `f(θ_self, 0)` stay **100% Wikipedia prose** across all 8,224 docs (e.g. `doc 4764: "Portuguese destroyer..."`, `doc 6276: "Claudio Pinderelli (criminologist)..."`), explaining why `cfg = 0.0` gave zero backward-retention lift (`arXiv 19%`).
- Under `cfg = 1.5` (`n19-seq4-dual50-stiff6-blk`), subtracting `log p(θ_0)` automatically extracts **previously acquired OOD syntax with zero stored bytes**:
  - Phase 2 (arXiv, `doc 4072`): `"is valid for the scalar fields, with first-or"`
  - Phase 3 (Code, `doc 5173–6276`): `"function point = $??<{,$}$ in terms x_{,$,$,$)"`, `"self]:<_env>{'chlorgribial2}'$ T} a return "` (**simultaneously dreaming Python + LaTeX!**)
  - Phase 4 (Books, `doc 6616–8140`): `"\"Update: \"Daisy Linkl"`, `"voyaged on radio on his way back to the caravan "`

### Honest Tradeoff Noted for N20
- Under `stiff = 6.0` (`ref_scale = 0.0025`), `expert_stiff_mean_scale` drops to **`0.198`** (`min = 0.0585`) by end of stream. That cuts backward forgetting dramatically (`arXiv 80% → 16%`, `Code 49% → 8%`, `EnWiki forgetting −57%`) at a modest late-phase plasticity cost (`Books@Q4: −0.0627 → −0.0388`, `pLat: 1.5931 → 1.6435`, still `81%` of interleaved Books `−0.0479`). A higher-order / thresholded stiffness curve (protecting only strongly displaced experts while leaving lightly-touched experts at `1.0×`) is the natural N20 refinement.

---

## 4. Track 2 Deep Dive: 6-Regime Hybrid Free Recall & Forced Completion

### 4.1 Unseen EnWiki (`nt-enwiki-n17`, `256` worlds, greedy `t = 0.0`)

| Run & Recall Suite | Regime | `hits(ctrl)` | `netRec%` | `any_hit%` | `lcs` | `g4%` | `bf1_bpb` | `top1%` | `word_exact%` | Q1..Q4 `hits` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`epi256` (`66 KB`) — `cue=48 B` TAG-FREE (`content`)** | `base` | 1.02 (0.12) | +0.25% | 60.9% | 23.6 B | 76.4% | 1.5518 | 67.84% | 25.26% | `[0.92/1.14/1.17/0.86]` |
| *(`hit=90.2%`, **`prec=98.7%`**, `ctrl_fp=6.2%`)* | `slow` (`0 B`) | 1.13 (0.15) | +0.28% | 65.6% | 24.5 B | 76.7% | 1.4964 | 68.97% | 26.04% | `[1.02/1.17/1.22/1.11]` |
| | `epi` (`θ_0+E`) | 1.49 (0.14) | +0.41% | 71.1% | 27.1 B | 81.4% | 1.5518 | 67.84% | 25.26% | `[1.23/1.72/1.58/1.42]` |
| | **`hybrid`** | **1.61 (0.14)** | **+0.45%** | **76.6%** | **28.8 B** | **82.4%** | **1.4964** | **68.90%** | **25.91%** | **`[1.34/1.92/1.66/1.53]`** |
| **`epi256` (`66 KB`) — `cue=48 B` (`tag`)** | `epi` (`θ_0+E`) | 1.49 (0.14) | +0.41% | 71.1% | 27.2 B | 81.5% | 1.3668 | 71.74% | 31.84% | `[1.27/1.72/1.56/1.42]` |
| *(`hit=89.1%`, `prec=100%`, `ctrl_fp=0.0%`)* | **`hybrid`** | **1.62 (0.14)** | **+0.45%** | **77.0%** | **28.9 B** | **82.5%** | **1.3387** | **72.30%** | **32.69%** | **`[1.36/1.94/1.66/1.53]`** |
| **`epi256` (`66 KB`) — `cue=8 B` TAG-ONLY (`tag`)** | `slow` (`0 B`) | 0.07 (0.08) | −0.00% | 5.9% | 14.1 B | 61.9% | 1.4964 | 68.97% | 26.04% | `[0.05/0.12/0.06/0.05]` |
| *(solves N17/N18 `0.00%` barrier!)* | `epi` (`θ_0+E`) | 1.33 (0.14) | +0.35% | 66.4% | 21.3 B | 78.6% | 1.3668 | 71.74% | 31.84% | `[0.81/1.48/1.56/1.45]` |
| | **`hybrid`** | **1.36 (0.11)** | **+0.37%** | **66.0%** | **21.4 B** | **80.4%** | **1.3387** | **72.30%** | **32.69%** | **`[0.78/1.41/1.81/1.42]`** |
| **`epi64` (`16 KB`, Q1–Q3 evicted!) — `tag48`** | `slow` (`0 B`) | 1.11 (0.15) | +0.27% | 64.5% | 25.4 B | 77.0% | 1.4963 | 69.01% | 26.11% | `[1.05/1.19/1.09/1.12]` |
| *(`hit=22.7%`, Q4 only in episodic store)* | `epi` (`θ_0+E`) | 1.14 (0.13) | +0.29% | 64.8% | 24.3 B | 77.9% | 1.5086 | 68.72% | 26.93% | `[0.92/1.14/1.17/1.33]` |
| | **`hybrid`** | **1.27 (0.14)** | **+0.34%** | **69.9%** | **25.8 B** | **78.7%** | **1.4613** | **69.69%** | **27.77%** | **`[0.98/1.20/1.33/1.55]`** |

### 4.2 4-Domain Lifelong CLS (`n19-seq4-hybrid-epi256-blk`, `1,024` worlds, greedy `t = 0.0`)

| Recall Suite | Regime | `hits(ctrl)` | `netRec%` | `any_hit%` | `lcs` | `bf1_bpb` | `top1%` | Q1..Q4 `hits` `[EnW/arX/Cod/Bok]` | Q1..Q4 `bf1` `[EnW/arX/Cod/Bok]` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Budgeted `epi256` (`66 KB`, `tag`)** | `base` | 0.54 (0.06) | +0.12% | 30.8% | 14.0 B | 2.0532 | 59.02% | `[1.59/0.21/0.06/0.29]` | `[1.579/2.022/2.973/2.057]` |
| *(Q1–Q3 evicted; only Q4 Books cached)* | `slow` (`0 B`) | 0.53 (0.05) | +0.13% | 29.3% | 14.7 B | 1.9968 | 59.88% | `[1.65/0.19/0.08/0.21]` | `[1.560/1.958/2.825/2.048]` |
| | `epi` (`θ_0+E`) | 0.77 (0.05) | +0.18% | 40.1% | 16.3 B | 2.0311 | 59.52% | `[1.59/0.21/0.06/1.23]` | `[1.579/2.022/2.973/1.906]` |
| | **`hybrid`** | **0.79 (0.04)** | **+0.18%** | **39.2%** | **17.1 B** | **1.9773** | **60.33%** | **`[1.61/0.18/0.05/1.32]`** | **`[1.561/1.959/2.825/1.910]`** |
| **Full `epi1024` (`266 KB`, TAG-FREE `content`)** | `epi` (`θ_0+E`) | 1.85 (0.04) | +0.73% | 73.0% | 29.0 B | 2.0532 | 59.02% | `[2.25/2.89/0.96/1.30]` | `[1.579/2.022/2.973/2.057]` |
| *(`hit=97.6%`, **`prec=98.7%`**, `ctrl_fp=12.5%`)* | **`hybrid`** | **1.90 (0.05)** | **+0.74%** | **72.9%** | **31.4 B** | **1.9977** | **59.87%** | **`[2.17/3.02/1.03/1.39]`** | **`[1.561/1.959/2.825/2.050]`** |
| **Full `epi1024` (`266 KB`, `cue=8 B` `tag`)** | `epi` (`θ_0+E`) | **1.01 (0.05)** | **+0.33%** | **44.2%** | **18.2 B** | 1.8553 | 62.99% | `[2.05/1.07/0.38/0.53]` | `[1.371/1.839/2.744/1.903]` |
| *(honest finding: `M_end` interferes on 8 B tag)* | `hybrid` (`+M`) | 0.75 (0.05) | +0.22% | 33.7% | 16.8 B | **1.8184** | **63.52%** | `[1.97/0.25/0.33/0.43]` | **`[1.364/1.799/2.625/1.907]`** |

### Selected Verbatim Free-Recall Transcripts (100% Tag-Free `cue=48 B`)
- **EnWiki `#309441` (`Eega`):** `base` hallucinates `"romantic drama film written and directed by Sanjay Saran"` (`lcs=31 B`); `epi` recalls `"S. S. Rajamouli ... Sai Korrapati Vaaraahi"` (`hits=6, lcs=30 B`); **`hybrid`** recalls **`"fantasy action film written and directed by S. S. Rajamouli. The film stars Sai Korrapati Vaaraahi Chalana Chitram"` (`hits=8, lcs=76 B`)**.
- **arXiv `#593394` (`Inelastic Neutron Scattering Studies...`):** `base` hallucinates `"State of Michigan"`; **`hybrid`** recalls **`"f the Spin and Lattice Dynamics in\nArgonne"` (`hits=3, lcs=35 B`)**.
- **Python Code `#790928` (`# vivianli32/TravelConnect/flask/lib/pyt`):** `base`/`slow` hallucinate prose (`lcs=8 B`); **`hybrid`** recalls **`"hon3.4/site-packages/... # Redistribution and use in source and binary forms"` (`hits=3, lcs=63 B`)**.
- **PG-19 Books `#605746` (`The Flood by Anonymous\n\nProduced by Inte`):** `base` guesses `"International Productions Inc."`; **`hybrid`** recalls verbatim **`"rnet Archive; University of Florida, Christine De Ryck"` (`hits=3, lcs=55 B`)**.

### Honest Diagnostic on `cue=8 B` (`recall_epi1024_tag8`)
On `nt-seq4-w1024`, `hybrid` (`θ_end + M_end + Epi`) beats `epi` (`θ_0 + Epi`) on `bf1` across every domain (`1.8184` vs `1.8553`, `top1 63.52%` vs `62.99%`), yet trails `epi` on greedy `cue=8 B` arXiv free generation (`hits 0.25` vs `1.07`). Root cause: at end of stream `M_end` is saturated with Phase-4 Books; with only 8 tag bytes after `[ep]` to anchor attention, `M_end` pulls greedy decoding toward Books prose, whereas with `cue=48 B` attention locks onto `ep` and `hybrid` beats `epi` on **all three OOD domains**. Gating off `FastMem` (`M = 0`) whenever an episodic prefix is retrieved (`slow + epi`) is an immediate zero-cost fix for N20.

---

## 5. Recommended N20 Next Steps

1. **Close the final gap to the interleaved ceiling (`−0.1306 → −0.1724` BPB, `0 B` stored):**
   - Replace quadratic stiffness $1 / (1 + \lambda r^2)$ with **thresholded / sharper per-expert stiffness** (e.g., $\lambda \cdot \max(0, r - r_0)^2$ or higher power $r^4$) so lightly-touched experts keep **`1.0×` full plasticity** on Phase 3/4 (Code & Books) while specialized Phase-2 experts stay locked (`85–95%` retention).
   - Add **explicit `slow_epi` (`θ_end, M=0, +Epi`) regime** (gating `FastMem` off on episodic hits) to eliminate Books-saturated `M_end` interference on `cue=8 B` tag recall.
2. **Scale test — longer lifelong horizon & real-world episodic queries:**
   - Test **multi-pass / revisit streams** (`EnWiki → arXiv → Code → Books → arXiv₂ → EnWiki₂`) to measure forward transfer & rapid relearning, and benchmark **semantic/embedding-keyed episodic retrieval** (using `B-det`'s own mean-pooled chunk encoder state `h` quantized to `int8`) for paraphrased queries where literal 4-gram overlap is low.
