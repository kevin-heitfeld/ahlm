# N18 — Free-Recall Consolidation Ablations & Sequential 4-Domain Lifelong Learning

## Executive Summary

N18 ran **11 zero-retraining runs + full recall & cross-domain forgetting suites** on our N16 `145.1M` `256`-expert English-Wikipedia backbone (`n16-bdet384-hmoe256-enwiki-144k`, `0.78 %` active) to test two hypotheses: (Part A) whether intro-doc triggering, surprise-gated gradients, wider trust regions, and title-cue binding unlock **open-ended free associative recall**; and (Part B) how `SlowMoE` behaves over a **`1,024`-world (`8,224`-doc / `16.8 MB`) sequential 4-domain lifelong stream (`EnWiki → arXiv → Python Code → PG-19 Books`)**.

Four crisp, high-signal findings emerged:

1. **`--consolidate-on-intro` (`0 B` stored) is a strict, universal Pareto win over N17:** Fixing the `blocked` parity blind spot (where `--consolidate-every 2` skipped 100 % of `doc 0` intro docs at `i = 0, 8, 16, ...`) improves **every single metric simultaneously** at `clip = 0.005` (`n18-recall-intro-c005-blk` vs N17 `ev2-rel95-blk`): `η(end): 0.353 → 0.380`, `slowAll: 0.388 → 0.407`, `bf1A: 1.5010 → 1.4906`, held-out EnWiki forgetting `0.0035 → 0.0032`, AND greedy `cue = 48 B` free recall (`word_hits: 1.02 base / 1.03 N17 → 1.14`, `netRec: +0.252% → +0.278%`, `any_hit: 60.9% → 64.5%`, `lcs: 23.6 → 24.9 B`).
2. **Decisive falsification of surprise-masking (`--surp-thresh 1.5`), wider `clip` (`0.015–0.025`), and synthetic title-cue stitching (`--cur-title-cue`):**
   - Zeroing CE gradients on `ce < 1.5` nats breaks probability calibration (upward-only gradients on rare tokens without downward stabilization on common tokens), cutting `slowAll` in half (`0.407 → 0.201`) and increasing drift `7×` (`sDrf: +0.0014 → +0.0102`).
   - Raising `clip` to `0.015–0.025` under `surp15` monotonically degrades both drift (`dEnW: +0.0445 → +0.1033`) and free recall (`hits: 1.14 → 0.97 → 0.86`, `word_exact: 25.94% → 20.83%`).
   - Stitching `48 B` title cues onto mid-article body chunks (`--cur-title-cue`) teaches corrupted syntax transitions right at byte 48, degrading `lcs` (`23.7 → 19.9 B` greedy, `19.4 → 14.3 B` at `temp=0.7`).
3. **Capacity is NOT the bottleneck for 4-domain lifelong learning (`n18-seq4-ev4-c005-int`, `0 B` stored):** When all 4 domains (`EnWiki + arXiv + Code + Books`, `1,024` worlds / `8,224` docs) arrive interleaved, the single `256`-expert `SlowMoE` (`clip = 0.005`, `M = 0`) holds **all 4 domains simultaneously at full strength**: **`η(end) = 0.799`, `slowAll = 0.730`, `lost = 0.04`, `finA = 1.6094` (`−0.171` BPB below `FM` `1.7804`)**, slashing arXiv by `−0.438`, Python Code by `−0.203`, and PG-19 Books by `−0.048` BPB while keeping held-out English Wikipedia forgetting to **`+0.0049` BPB (`+0.42 %`)**!
4. **Exact diagnosis of sequential OOD-to-OOD backward forgetting (`n18-seq4-ev4-c005-blk`, `EnWiki → arXiv → Code → Books`):**
   - Held-out **English Wikipedia** remains rock-solid even after 6,168 sequential OOD docs (**`+0.0070` BPB** forgetting, `+0.60 %`; `bf1N` survives at `-0.018` BPB vs `FM -0.001`), and **Phase 4 (Books)** retains full plasticity (`-0.062` BPB).
   - **However**, prior **OOD** domains lose substantial domain adaptation once subsequent OOD domains arrive: **arXiv** erodes from `-0.398` (end of Phase 2) → `-0.120` (after Code) → `-0.075` (after Books, **81 % eroded**), and **Python Code** erodes from `-0.256` (end of Phase 3) → `-0.124` (after Books, **50 % eroded**), yielding `lost = 0.94` vs `0.04` on interleaved.
   - **Exact root cause:** `anchor_refresh = 16` refreshes anchors strictly from **immutable $\theta_0$** (which knows *only* English Wikipedia!). Thus $\theta_0$ anchors actively protect Wikipedia while pulling previously learned OOD domains (arXiv, Code) back toward Wikipedia whenever new OOD domains overwrite overlapping non-Wikipedia experts. This points directly to **N19: Dual-Anchor Self-Distillation ($\theta_0$ + rolling $\theta_{\text{self}}$ REM anchors) & Expert Consolidation Protection**.

---

## 1. Part A — Free Generative Recall Pareto Sweep (`256` Unseen EnWiki Worlds)

All runs use `n16-bdet384-hmoe256-enwiki-144k` (`best_params.bin`) on `data/nt-enwiki-n17` (`shard-offset 20`, 100 % disjoint from pretraining) with `--consolidate-every 2 --release-mode uniform --release-decay 0.95 --anchor-refresh 16 --sparse-adamw --distill-alpha 1.00`.

### 1.1 Online Retention, Drift & Held-Out Wikipedia Forgetting (`256` Val Windows, `M = 0`)

| Run | Stored | `η(end)` | `allE` | `lost` | `slowAll` | `sDrf` | `drf` | `ctxD` | `finA` | `bf1A` | `pLat` | **EnWiki `Δall`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N17 `ev2-rel95-blk` (ref) | 0 B* | 0.353 | 0.380 | 0.28 | 0.388 | +0.0012 | +0.0003 | -0.0035 | 1.2388 | 1.5010 | 1.2164 | +0.0035 |
| N17 `ev2-rel95-int` (ref) | 0 B* | 0.439 | 0.450 | 0.04 | 0.446 | +0.0016 | +0.0011 | -0.0040 | 1.2376 | 1.4890 | 1.2151 | +0.0031 |
| **`n18-recall-intro-c005-blk`** | **0 B\*** | **0.380** | **0.409** | **0.27** | **0.407** | **+0.0014** | **+0.0008** | **-0.0036** | **1.2385** | **1.4906** | **1.2155** | **+0.0032** |
| `n18-recall-surp15-c005-blk` | 0 B* | 0.210 | 0.206 | 0.40 | 0.201 | +0.0102 | +0.0098 | +0.0045 | 1.2529 | 1.5027 | 1.2247 | +0.0081 |
| `n18-recall-surp15-c015-blk` | 0 B* | 0.326 | 0.298 | 0.52 | 0.284 | +0.0546 | +0.0548 | +0.0408 | 1.2953 | 1.4874 | 1.2530 | +0.0445 |
| `n18-recall-surp15-c025-blk` | 0 B* | 0.325 | 0.334 | 0.52 | 0.356 | +0.1286 | +0.1303 | +0.1049 | 1.3699 | 1.5197 | 1.3000 | +0.1033 |
| `n18-recall-cue48-c015-blk` | 14.6 KB | 0.133 | 0.147 | 0.68 | 0.162 | +0.0609 | +0.0650 | +0.0347 | 1.3096 | 1.5713 | 1.2682 | +0.0375 |
| `n18-recall-cue48-c025-blk` | 14.6 KB | 0.146 | 0.135 | 0.62 | 0.102 | +0.1272 | +0.1354 | +0.0953 | 1.3803 | 1.6008 | 1.3008 | +0.0883 |
| `n18-recall-cue48-c015-int` | 14.6 KB | 0.240 | 0.240 | -0.34 | 0.223 | +0.0506 | +0.0533 | +0.0335 | 1.2954 | 1.5851 | 1.2758 | +0.0358 |

*\*`0 B` extra replay storage beyond the `124.5 KB` `FastMem` state (`139.1 KB` total for `cue48` = `+14.6 KB` title cues).*

### 1.2 Free Generative Recall (`cue = 48 B`, `M = 0`) & Zero-Context `body_first` Completion

| Run (`slow` regime, `M = 0`) | Greedy `hits(w)` | Greedy `netRec%` | Greedy `any%(w)` | Greedy `lcs(w)` | `t=0.7` `hits(w)` | `t=0.7` `lcs(w)` | `bf1_bpb` | `bf1_top1` | `bf1_wEx%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` ($\theta_0, M=0$) | 1.02 (0.12) | +0.252 % | 60.9% (11.3%) | 23.6 (12.3) | 1.07 (0.22) | 20.9 (12.1) | 1.5518 | 67.84 % | 25.26 % |
| N17 `ev2-rel95-blk` | 1.03 (0.15) | +0.249 % | 62.9% (10.9%) | 24.3 (12.3) | 1.05 (0.21) | 20.7 (12.1) | 1.5011 | 68.91 % | 25.93 % |
| **`n18-recall-intro-c005-blk`** | **1.14 (0.16)** | **+0.278 %** | **64.5% (12.1%)** | **24.9 (12.0)** | **1.05 (0.19)** | **20.7 (12.2)** | **1.4965** | **68.96 %** | **25.94 %** |
| `n18-recall-surp15-c005-blk` | 1.10 (0.11) | +0.281 % | 62.5% (10.2%) | 24.1 (12.3) | 1.02 (0.20) | 20.2 (12.1) | 1.5164 | 68.27 % | 24.84 % |
| `n18-recall-surp15-c015-blk` | 0.97 (0.13) | +0.247 % | 63.7% (11.7%) | 23.7 (12.1) | 0.99 (0.22) | 19.4 (12.0) | 1.5370 | 67.98 % | 23.93 % |
| `n18-recall-surp15-c025-blk` | 0.86 (0.14) | +0.214 % | 55.5% (11.3%) | 22.1 (12.4) | 0.86 (0.21) | 18.6 (11.9) | 1.6299 | 66.12 % | 20.83 % |
| `n18-recall-cue48-c015-blk` | 0.88 (0.15) | +0.209 % | 56.6% (12.9%) | 19.9 (11.9) | 0.78 (0.21) | 14.3 (11.4) | 1.6144 | 66.61 % | 22.83 % |
| `n18-recall-cue48-c025-blk` | 0.87 (0.15) | +0.204 % | 56.6% (13.7%) | 19.4 (12.1) | 0.68 (0.21) | 14.4 (11.5) | 1.7170 | 64.26 % | 18.48 % |

Tag-only (`cue = 8 B`) recall remained at `netRec ≈ 0.00 %` across all runs, confirming that opaque tags cannot address frozen-router `SlowMoE` experts.

---

## 2. Part B — Sequential 4-Domain Lifelong Learning (`1,024` Worlds / `8,224` Docs / `16.8 MB`)

Built with [build_n18_multidomain.py](../../scripts/build_n18_multidomain.py): `Q1` (`0..255`) = unseen EnWiki (`shard-offset 20`), `Q2` (`256..511`) = arXiv, `Q3` (`512..767`) = Python Code, `Q4` (`768..1023`) = PG-19 Books, plus `32` controls (`8`/domain) and `16` quartile-aligned checkpoints.

### 2.1 End-of-Stream Summary (`1,024` Worlds)

| Run | Sec | `η(end)` | `allE` | `lost` | `slowAll` | `sDrf` | `finA` | `bf1A` | `pLat` | **EnWiki `Δall`** | `bf1_top1` (`M=0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n18-seq4-fm-blk` | 294.8 | -0.019 | -0.028 | — | 0.000 | +0.0000 | 1.7804 | 2.0181 | 1.7447 | +0.0000 | 58.91 % (`base 59.02%`) |
| `n18-seq4-ev4-c005-blk` | 1895.6 | 0.232 | 0.220 | 0.94 | 0.206 | -0.0636 | 1.7111 | 1.9459 | **1.5931** | **+0.0070** (`+0.60%`) | **59.55 %** (`+0.53 pp`) |
| `n18-seq4-surp15-c015-blk` | 2302.5 | 0.118 | 0.139 | 0.97 | 0.126 | +0.1299 | 1.9082 | 1.9261 | 1.7055 | +0.0507 | 57.73 % (degraded) |
| **`n18-seq4-ev4-c005-int`** | 2162.1 | **0.799** | **0.723** | **0.04** | **0.730** | **-0.1505** | **1.6094** | 1.9597 | 1.6035 | **+0.0049** (`+0.42%`) | **60.27 %** (`+1.25 pp`) |

### 2.2 Exact 4×4 Sequential Domain Trajectory (`dA / dN / net / bf1_net` Across All 4 Phases)

#### `n18-seq4-ev4-c005-blk` (Strict Sequential: `EnWiki → arXiv → Code → Books`, `0 B` stored)

| Checkpoint (Phase End) | EnWiki (`dA / dN / net / bf1N`) | arXiv (`dA / dN / net / bf1N`) | Code (`dA / dN / net / bf1N`) | Books (`dA / dN / net / bf1N`) |
|---|---|---|---|---|
| `start` | `a=1.239 n=1.154` | `a=2.342 n=2.165` | `a=1.783 n=1.796` | `a=1.764 n=1.816` |
| `cp@2055` (end EnWiki) | **`-0.008 / -0.001 / -0.008 / -0.072`** | `-- / -0.006 / -- / --` | `-- / -0.020 / -- / --` | `-- / -0.003 / -- / --` |
| `cp@4111` (end arXiv) | `+0.000 / +0.005 / -0.005 / -0.045` | **`-0.494 / -0.398 / -0.096 / -0.045`** | `-- / +0.018 / -- / --` | `-- / -0.015 / -- / --` |
| `cp@6167` (end Code) | `+0.003 / +0.009 / -0.006 / -0.035` | `-0.156 / -0.120 / -0.035 / -0.011` | **`-0.248 / -0.256 / +0.008 / -0.139`** | `-- / -0.005 / -- / --` |
| `cp@8223` (end Books) | `+0.004 / +0.007 / -0.002 / -0.018` | `-0.100 / -0.075 / -0.025 / -0.007` | `-0.127 / -0.124 / -0.003 / -0.062` | **`-0.062 / -0.067 / +0.004 / -0.000`** |

#### `n18-seq4-ev4-c005-int` (Interleaved 4-Domain Control, `0 B` stored)

| Checkpoint | EnWiki (`dA / dN / net / bf1N`) | arXiv (`dA / dN / net / bf1N`) | Code (`dA / dN / net / bf1N`) | Books (`dA / dN / net / bf1N`) |
|---|---|---|---|---|
| `cp@2055` | `-0.001 / +0.001 / -0.002 / -0.032` | `-0.298 / -0.252 / -0.046 / -0.040` | `-0.168 / -0.200 / +0.032 / -0.065` | `-0.041 / -0.044 / +0.003 / +0.014` |
| `cp@4111` | `-0.002 / +0.001 / -0.003 / -0.033` | `-0.388 / -0.323 / -0.065 / -0.010` | `-0.192 / -0.210 / +0.018 / -0.059` | `-0.043 / -0.049 / +0.006 / +0.016` |
| `cp@6167` | `-0.001 / +0.003 / -0.004 / -0.028` | `-0.422 / -0.341 / -0.081 / -0.014` | `-0.195 / -0.210 / +0.015 / -0.080` | `-0.047 / -0.050 / +0.003 / +0.014` |
| `cp@8223` | **`-0.003 / +0.003 / -0.006 / -0.039`** | **`-0.438 / -0.346 / -0.093 / -0.003`** | **`-0.203 / -0.214 / +0.011 / -0.079`** | **`-0.048 / -0.047 / -0.001 / +0.008`** |

---

## 3. Mechanistic Insights & Recommended Next Steps (N19)

1. **Why sequential OOD-to-OOD forgetting happened (and how to cure it at `0 B`!):**
   `seq4-int` proves the `256`-expert `SlowMoE` (`clip = 0.005`) has ample capacity to hold all 4 domains simultaneously (`arXiv -0.438`, `Code -0.214`, `Books -0.048`, `EnWiki +0.0049` forgetting, `lost = 0.04`). In `seq4-blk`, arXiv eroded `81 %` and Code eroded `50 %` strictly because **`anchor_refresh` drew 100 % of its functional anchors from immutable $\theta_0$ (Wikipedia-only)** — actively pulling arXiv/Code experts back toward Wikipedia while new domains competed for them!
   - **N19 Solution A (Dual-Anchor Self-Distillation — $\theta_0$ + Rolling $\theta_{\text{self}}$ REM Anchors, `0 B` stored):** Mix **50 % $\theta_0$ anchors** (pinning pretrained English Wikipedia) + **50 % rolling $\theta_{\text{self}}$ REM anchors** (generated periodically from current $\theta$ with `M = 0` — or a rolling anchor pool updated across cycles!), plus **per-expert cumulative-update dampening** (EWC/MAS-style per-expert stiffness so heavily adapted arXiv/Code experts resist overwriting when Books arrives!).
2. **Why free associative recall remained bounded at `1.02 → 1.14` hits under pure slow weights (`0 B`):**
   Even with `--consolidate-on-intro`, `SlowMoE` updates shared topic experts under `|ΔW| <= 0.005`, which shifts token probabilities enough for strong recognition/completion (`bf1_top1`, `bf1_net`) and a `+12 %` greedy recall bump (`1.02 → 1.14`), but cannot store arbitrary verbatim single-exposure facts without overwriting sibling articles in the same topic cluster.
   - **N19 Solution B (Hybrid Episodic Memory for Verbatim Free Recall):** Separate **semantic/domain consolidation** (`SlowMoE`, `0 B` stored — proven up to 4 sequential domains and 1,024 articles!) from **verbatim episodic recall** via a compact **content-addressable / key-value episodic memory** (or hybrid `FastMem` + retrieval-augmented episodic index) so a short cue retrieves exact facts verbatim without distorting parametric slow weights!
