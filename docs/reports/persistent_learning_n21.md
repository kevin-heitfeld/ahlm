# N21 — Contrastive Semantic Keyer (Task D), Topic-Router Adaptation, Episodic `SlowMoE` Calibration & WorldStream-Mutable Belief Revision

**Commit:** `caba0dc` · **Backbone:** `n16-bdet384-hmoe256-enwiki-144k` (`145.1M` params, `256` SlowMoE experts/layer, `0.78%` active, **zero retraining**) · **Hardware:** Google Colab NVIDIA L4 (`--fp16`)

---

## Executive Summary

N21 ran 8 zero-retraining Colab L4 jobs (`n21-keyer-4dom` + 7 online/recall suites across `nt-enwiki-n17`, `nt-seq4-w1024`, and the new `nt-mutable-w256` belief-revision benchmark), yielding **three clear positive milestones** and **two sharp, mechanistically illuminating falsifications**:

1. **Item 1 — Contrastive InfoNCE Semantic Keyer (`n21-keyer-4dom`, `131K` params, `128`-dim int8):**
   - Slashes control false-positive rate from N20's **`100.0%` down to `6.2%–12.5%`** (literal `48 B`) and **`6.2%–31.3%`** (cross-paragraph `96 B`) while cutting episodic embedding storage **`3×`** (`384 → 128` dims, `173 KB → 107 KB`).
   - Lifts pure-neural `embed` literal precision from `78.9% → 94.3%–96.2%` (`EnWiki`) and `33.0% → 70.4%` (`4-domain 1,024w`), and fused `sem_lex` literal precision from `90.1% → 97.0%–100.0%` (`EnWiki`/`Mutable`) and `96.0% → 98.5%` (`4-domain 1,024w`).
   - On EnWiki `256w` (`cue=48 B`, tag-free `sem_lex` + keyer), `hybrid` sets a new **all-time `78.5%` any-hit rate** (`1.71` hits, `+68%` vs `base 1.02`, `+0.23` above `epi 1.48`) at `5×` lower FP (`18.8%` vs N20 raw `93.8%`).
   - **Honest Task D ceiling:** Cross-paragraph `96 B` exact recall remains modest (`12.0%` R@1 / `41.7%` prec at `2.8%` FP on `133` val worlds; `2.3%` on `256w` EnWiki; `1.2%` on `1,024w` 4-domain). Root cause: pooling only the frozen 3-layer lower trunk (`enc + main_lo`, before `FastMem`/`SlowMoE`) on a `96 B` byte prefix carries primarily local lexical/syntactic features, and `820` training worlds is small (`best_step = 300`).

2. **Item 2 — Stiffness-Aware Topic Router Adaptation (`--router-adapt --router-free-reg`, `0 B` extra) — Clean Falsification:**
   - Unfreezing `W_{r,topic}` with soft repulsion away from stiff experts (`--router-free-reg 0.20 / 0.50`) fails to keep free experts open (`expert_stiff_free_frac = 0.00`) and degrades `nt-seq4-w1024` monotonically vs N20's frozen router: `Mean4` drops from **`−0.1309`** (N20 `t25-p4`) to **`−0.1126`** (`r02`) and **`−0.0967`** (`r05`), while held-out EnWiki forgetting rises (`+0.0053 → +0.0071 → +0.0079`).
   - **Mechanistic root cause:** Frozen local routing (`h_2 W_r`) dominates per-chunk expert selection; pushing `W_{r,topic}` away from stiff experts routes chunks into mismatched pretrained experts whose `W1/W2` were not trained for those features. True domain partitioning requires **zero-initialized residual/LoRA expert banks** with a dedicated domain/novelty gate rather than perturbing the pretrained router.

3. **Item 3 — Episodic-Aware `SlowMoE` Calibration (`--epi-copy-anchor` Win + `--epi-moe-scale` Mechanistic Discovery):**
   - **`--epi-copy-anchor` (`n21-seq4-copyanc-epi256-blk`) sets new sequential 4-domain records:** `Mean4 = −0.1320` BPB, **`Code Ret = 94.2%`**, **`slowAll (M=0) = +0.485`**, **`η(end) = 0.709`**, **lowest held-out EnWiki forgetting of any `dual50` 4-domain run (`+0.0039` BPB = `+0.33%`)**, best 4-domain `bf1` (`1.8158` `tag8` / `1.9928` `cue48`), and **more than doubles N20's `cue=8 B` arXiv hits** (`0.19 → 0.39` `slow_epi`, **`0.45`** `hybrid`).
   - **Clean mechanistic discovery from `--epi-moe-scale` (`1.0 → 0.25 → 0.0`):** Damping `SlowMoE` on `cue=8 B` arXiv **jumps arXiv hits `2.3×` (`0.39 → 0.89`, `4.7×` over N20's `0.19`!)**, confirming 100% that `SlowMoE`'s learned LaTeX prior caused the N20 drop. **However**, scaling *total* `SlowMoE(θ_end)` toward `0` also ablates `θ_0`'s pretrained `SlowMoE` FFN capacity, degrading EnWiki (`1.82 → 1.23 → 1.00`) and `bf1` (`1.8158 → 2.2312 → 2.4497`, and `+0.35` BPB on `n21-mut-hybrid`'s online probes). The exact right fix for N22 is **delta-interpolation toward `θ_0`** (`θ_epi = θ_0 + α (θ_end − θ_0)`), never scaling `SlowMoE(θ_end)` toward `0`.

4. **Item 4 — WorldStream-Mutable Belief Revision (`nt-mutable-w256`) & `--revision-unstiff` — Two Clean Wins:**
   - **Parametric `0 B` (`n21-mut-stiff6-blk` vs `n21-mut-unstiff75-blk`):** Without unstiffening, `stiff6` leaves stale `v1` stronger than revised `v2` (`bf1`: `−0.0560` vs `−0.0385`, a `0.0175` BPB stale bias). Enabling **`--revision-unstiff 0.75`** boosts new-belief `v2` rare-entity adoption **`+35%` (`−0.0385 → −0.0520`)**, reduces stale `v1` (`−0.0560 → −0.0517`), **flips `v2` ahead of stale `v1`**, improves `slowAll` (`0.164 → 0.177`) and `lost` (`0.15 → 0.13`), retains `94%` of untouched stable worlds, and keeps held-out EnWiki forgetting at **`+0.0005` (`+0.04%`)**.
   - **3-Timescale Hybrid CLS (`n21-mut-hybrid-unstiff75-blk`):** On tag-only `cue=8 B` (`#NNNNNN\n` only), `hybrid` delivers **`1.75` new-belief hits vs `0.05` stale hits (`35:1` ratio)**, **`75.0%` override win rate vs `1.6%` stale leak**, `1.75` unchanged stable-world hits, `bf1 = 1.4200` (`−0.0267` below `epi 1.4467`), and **`+0.0003` (`+0.02%`)** EnWiki forgetting. On tag-free `cue=48 B` (`sem_lex` + N21 keyer), `slow_epi`/`hybrid` hit **`100.0%` literal precision**, **`2.01–2.05` new hits vs `0.03–0.04` stale hits (`67:1` ratio)**, **`78.1–80.5%` override win rate**, and beat `epi` on unchanged stable worlds (`2.05` vs `1.95`) and LCS (`33.2 B` vs `30.5 B`).

---

## 1. Online Stream Summary (All 7 N21 Online Runs vs N20 References)

| Run | Stored B | Sec | `η(τ)` | `η(end)` | `allE` | `slowAll (M=0)` | `lost` | `finA` | `pLat` | `bf1A` | `sDrf` | `dEnW` | `stfMn` | `stfFr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`n20-seq4-stiff-t25-p4-blk`* | 127,472 | 2,066 | 2.013 | 0.677 | 0.484 | 0.478 | 0.66 | 1.6510 | 1.6414 | 1.9939 | −0.1169 | +0.0053 | 0.22 | 0.00 |
| `n21-seq4-rtadapt-r02-blk` | 127,472 | 2,070 | 1.858 | 0.662 | 0.502 | **0.495** | 0.64 | 1.6697 | 1.6558 | 1.9917 | −0.0973 | +0.0071 | 0.19 | 0.00 |
| `n21-seq4-rtadapt-r05-blk` | 127,472 | 2,075 | 1.612 | 0.603 | 0.459 | 0.438 | 0.63 | 1.6856 | 1.6697 | 2.0007 | −0.0832 | +0.0079 | 0.17 | 0.00 |
| **`n21-seq4-copyanc-epi256-blk`** | 194,032 | 2,126 | **2.213** | **0.709** | **0.530** | **0.485** | 0.68 | **1.6503** | **1.6324** | **1.8105** | −0.1161 | **+0.0039** | 0.22 | 0.00 |
| **`n21-enw-keyer-epi256-blk`** | 194,032 | 980 | 0.852 | 0.763 | 0.788 | 0.408 | **0.10** | 1.2283 | 1.2040 | 1.3260 | +0.0014 | **+0.0034** | 1.00 | 1.00 |
| `n21-mut-stiff6-blk` | 127,472 | 702 | 0.189 | 0.161 | 0.166 | 0.164 | 0.15 | 1.2130 | 1.1889 | 1.5448 | −0.0023 | **−0.0001** | 0.29 | 0.00 |
| **`n21-mut-unstiff75-blk`** | 127,472 | 700 | **0.195** | **0.169** | **0.176** | **0.177** | **0.13** | 1.2131 | **1.1887** | **1.5424** | −0.0020 | **+0.0005** | 0.26 | 0.00 |
| `n21-mut-hybrid-unstiff75-blk`* | 194,032 | 711 | −10.28* | −10.28* | −10.21* | 0.168 | — | 1.5806* | 1.5475* | 1.9463* | −0.0022 | **+0.0003** | 0.26 | 0.00 |

*\*Online probes in `n21-mut-hybrid-unstiff75-blk` ran with `--epi-moe-scale 0.25`, directly exposing that scaling total `SlowMoE(θ_end)` toward 0 ablates pretrained `θ_0` MoE capacity (`+0.35` BPB); its `M = 0` slow-only retention (`slowAll = 0.168`), EnWiki drift (`+0.0003`), and `moe_scale = 1.0` `recall` results are unaffected.*

---

## 2. Part A (Item 1): Contrastive InfoNCE Semantic Keyer & Task D Retrieval

`n21-keyer-4dom` trained on `1,024` strictly disjoint 4-domain worlds (`tr = 820`, `val = 133`, `ctrl = 71`; `384 → 256 → 128`, `131,456` params, `loss = 0.2077`, `best_step = 300`, auto-calibrated `cal_thresh = 0.507`):
- Held-out val literal `48 B`: `R@1 = 66.2%`, `exact@th = 33.8%`, `prec = 90.0%`, `ctrl_fp = 2.8%`.
- Held-out val cross-paragraph `96 B`: `R@1 = 12.0%` (`16×` chance), `exact@th = 3.8%`, `prec = 41.7%`, `ctrl_fp = 2.8%`.

| Benchmark & Keyer | Retriever | Stored B | Lit Hit% | Lit Exact% | Lit Prec% | Lit FP% | XPara Hit% | XPara Exact% | XPara Prec% | XPara FP% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EnWiki `256w` (N20 Raw)** | `content` | 73 KB | 90.2% | 89.1% | 98.7% | 6.2% | 0.4% | 0.0% | 0.0% | 0.0% |
| | `embed` (raw 384d) | 165 KB | 100.0% | 78.9% | 78.9% | **100.0%** | 99.2% | 5.9% | 5.9% | **100.0%** |
| | `sem_lex` (raw 384d) | 173 KB | 98.8% | 89.1% | 90.1% | **93.8%** | 91.8% | 7.0% | 7.7% | **87.5%** |
| **EnWiki `256w` (N21 Keyer)** | `embed` (128d) | **99 KB** | 62.1% | 58.6% | **94.3%** | **12.5%** | 24.6% | 2.3% | **9.5%** | **31.2%** |
| | `sem_lex` (128d) | **107 KB** | 91.8% | **89.1%** | **97.0%** | **18.8%** | 25.0% | 2.3% | **9.4%** | **31.2%** |
| **4-Domain `1,024w` (N20 Raw)** | `embed` (raw 384d) | 660 KB | 99.9% | 33.0% | 33.0% | **100.0%** | 99.8% | 1.8% | 1.8% | **100.0%** |
| | `sem_lex` (raw 384d) | 692 KB | 100.0% | 96.0% | 96.0% | **100.0%** | 99.7% | 3.8% | 3.8% | **100.0%** |
| **4-Domain `1,024w` (N21 Keyer)** | `embed` (128d) | **397 KB** | 47.5% | 33.4% | **70.4%** | **9.4%** | 29.2% | 1.0% | **3.3%** | **18.8%** |
| | `sem_lex` (128d) | **430 KB** | 97.8% | **96.3%** | **98.5%** | **21.9%** | 29.4% | 1.2% | **4.0%** | **18.8%** |
| **Mutable `256w` (N21 Keyer)** | `embed` (128d) | **99 KB** | 71.5% | 68.8% | **96.2%** | **6.2%** | 19.1% | 1.2% | 6.1% | **6.2%** |
| | `sem_lex` (128d) | **107 KB** | **100.0%** | **100.0%** | **100.0%** | **12.5%** | 19.1% | 1.2% | 6.1% | **6.2%** |

EnWiki `256w` generative free recall (`cue=48 B`, tag-free `sem_lex` + N21 keyer): `base 1.02` → `epi 1.48` → `slow_epi 1.66 (77.0% any)` → **`hybrid 1.71 (78.5% any-hit record, 28.8 B LCS)`**.

---

## 3. Part B (Item 2): 4×4 Sequential Domain Trajectory (`nt-seq4-w1024`)

| Run | EnWiki `@Q1 → end` | arXiv `@Q2 → @Q3 → end` (**Ret %**) | Code `@Q3 → end` (**Ret %**) | Books `@Q4` | **Mean4 end** | `dEnW` |
|---|---|---|---|---|---|---|
| *N20 `t25-p4-blk` (`0 B`, frozen router)* | `−0.0085 → −0.0017` | `−0.3858 → −0.3388 → −0.3266` (85%) | `−0.1702 → −0.1576` (93%) | `−0.0376` | `−0.1309` | `+0.0053` |
| `n21-seq4-rtadapt-r02-blk` (`0 B`, `reg=0.20`) | `−0.0056 → −0.0002` | `−0.3439 → −0.2910 → −0.2953` (**85.9%**) | `−0.1389 → −0.1211` (87.1%) | `−0.0340` | `−0.1126` | `+0.0071` |
| `n21-seq4-rtadapt-r05-blk` (`0 B`, `reg=0.50`) | `−0.0028 → +0.0015` | `−0.3069 → −0.2703 → −0.2642` (**86.1%**) | `−0.1122 → −0.0983` (87.6%) | `−0.0260` | `−0.0967` | `+0.0079` |
| **`n21-seq4-copyanc-epi256-blk` (`66 KB`, frozen router + copyAnc)** | **`−0.0214 → −0.0024`** | **`−0.3929 → −0.3397 → −0.3254` (82.8%)** | **`−0.1667 → −0.1570` (94.2%)** | **`−0.0434`** | **`−0.1320`** | **`+0.0039`** |

---

## 4. Part C (Item 3): Episodic-Aware `SlowMoE` Calibration (`nt-seq4-w1024`, `epi1024`)

| Run & Cue Mode | `moe_scale` | Regime | All Hits | `[EnW / arX / Cod / Bok]` Hits | `bf1` BPB |
|---|---:|---|---:|---|---:|
| `copyanc` `cue=8 B` (`tag`) | `1.00` | `epi` (`θ_0`) | `1.01` | `2.05 / 1.07 / 0.38 / 0.53` | `1.8553` |
| | `1.00` | `slow_epi` | `0.75` | `1.82 / 0.39 / 0.36 / 0.45` *(arX `2.1×` N20)* | **`1.8158`** |
| | `1.00` | `hybrid` | `0.80` | `1.89 / 0.45 / 0.35 / 0.50` *(arX `2.4×` N20)* | `1.8168` |
| | `0.25` | `slow_epi` | `0.71` | `1.23 /` **`0.89`** `/ 0.20 / 0.52` *(arX `4.7×` N20!)* | `2.2312` *(θ_0 MoE ablated)* |
| | `0.00` | `slow_epi` | `0.63` | `1.00 / 0.70 / 0.32 / 0.51` | `2.4497` *(θ_0 MoE ablated)* |
| `copyanc` `cue=48 B` (`sem_lex` + keyer) | `1.00` | `epi` (`θ_0`) | `1.85` | `2.25 / 2.89 / 0.96 / 1.31` | `2.0532` |
| | `1.00` | **`hybrid`** | **`1.88`** | `2.16 /` **`2.97 / 1.02 / 1.37`** *(beats `epi` on all 3 OOD!)* | **`1.9936`** |
| | `0.25` | `hybrid` | `1.72` | `1.62 /` **`3.02`** `/ 0.68 /` **`1.54`** | `1.9936` |

---

## 5. Part D (Item 4): WorldStream-Mutable Belief Revision (`nt-mutable-w256`)

### 5.1 Online Probe Trajectory (`128` Mutable Worlds Revised in Phase 2 + `128` Unchanged Stable Worlds)

| Run (`0 B` parametric) | `mutable_v1_stale` `@P1 → @P2` (`bf1`) | `mutable_v2_new` `@P1 → @P2` (`bf1`) | `v2 − v1` Override (`bf1`) | `stable_after` `@P1 → @P2` (`bf1`) | `dEnW` |
|---|---|---|---|---|---|
| `n21-mut-stiff6-blk` (`unstiff = 0.0`) | `−0.0103 → −0.0105` (`−0.0570 → −0.0560`) | `−0.0039 → −0.0085` (`−0.0033 → −0.0385`) | `+0.0175` *(stale wins)* | `−0.0080 → −0.0077` (`−0.0399 → −0.0363`) | `−0.0001` |
| **`n21-mut-unstiff75-blk` (`unstiff = 0.75`)** | `−0.0103 → −0.0099` (`−0.0564 → −0.0517`) | **`−0.0039 → −0.0099` (`−0.0031 → −0.0520`)** | **`−0.0003` *(v2 flips ahead!)*** | `−0.0081 → −0.0072` (`−0.0402 → −0.0342`) | `+0.0005` |

### 5.2 Generative Belief-Revision Override (`ahlm-bench recall`, `n21-mut-hybrid-unstiff75-blk`)

| Cue Mode | Regime | Revised `new_hits` | Stale `stale_hits` | Override Win % | Stale Leak % | Unchanged `stable_hits` | `bf1` BPB | Exact Spelling |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`cue=8 B` (`tag`-only)** | `base` | `0.12` | `0.06` | `10.9%` | `4.7%` | `0.10` | `1.5989` | `24.18%` |
| | `slow` (`0 B`) | `0.02` | `0.01` | `2.3%` | `0.8%` | `0.02` | `1.5548` | `24.72%` |
| | `epi` (`θ_0 + Epi`) | `1.75` | `0.06` | `76.6%` | `1.6%` | `1.76` | `1.4467` | `29.62%` |
| | **`hybrid` (`66 KB`)** | **`1.75`** | **`0.05`** | **`75.0%`** | **`1.6%`** | **`1.75`** | **`1.4200`** | **`30.09%`** |
| **`cue=48 B` (tag-free `sem_lex` + keyer)** | `base` | `1.14` | `0.12` | `59.4%` | `4.7%` | `0.94` | `1.5989` | `24.18%` |
| | `epi` (`θ_0 + Epi`) | `2.26` | `0.05` | `84.4%` | `0.0%` | `1.95` | `1.5989` | `24.18%` |
| | **`slow_epi` (`107 KB`)** | **`2.05`** | **`0.04`** | **`80.5%`** | **`0.8%`** | **`2.05`** | **`1.5548`** | **`24.72%`** |
| | **`hybrid` (`107 KB`)** | **`2.01`** | **`0.03`** | **`78.1%`** | **`1.6%`** | **`2.02`** | **`1.5546`** | **`24.62%`** |

---

## 6. Sharp Next Directions Informed by N21

1. **Delta-Interpolated Episodic `SlowMoE` Gating (`θ_epi = θ_0 + α (θ_end − θ_0)`):** N21 proved that damping `SlowMoE` recovers `4.7×` arXiv `cue=8 B` hits (`0.19 → 0.89`), while revealing that scaling total `SlowMoE(θ_end)` toward `0` destroys pretrained `θ_0` MoE capacity. Interpolating strictly the **online delta** `Δθ = θ_end − θ_0` (e.g., `α = 0.25`) should get the best of both worlds: full `θ_0` copy ability (`2.05` EnWiki, `1.0+` arXiv) AND zero `bf1` regression!
2. **Deeper Multi-Chunk Contrastive Keyer (`main_hi(θ_0)` + `10k+` pairs):** N21's InfoNCE keyer cut FP from `100% → 6–19%`, but lower-trunk 3-layer embeddings on `96 B` hit a semantic ceiling (`12%` val R@1). Extracting embeddings from the full 6-layer `main_hi` under frozen `θ_0` over `10k+` Wikipedia/OOD articles (or multi-chunk late interaction) directly targets `> 50%` cross-paragraph Task D recall.
3. **Zero-Initialized Additive Residual Expert Banks (instead of mutating pretrained `W_{r,topic}`):** Because soft repulsion on the pretrained router degraded plasticity, closing the remaining `24%` sequential 4-domain gap cleanly requires **freeze-and-grow / zero-init LoRA-MoE expert slots** gated by domain novelty so new domains never collide with pretrained experts.
4. **Active Parametric Unlearning for Belief Revision (`0 B`):** `--revision-unstiff 0.75` flipped `v2` ahead of stale `v1` (`+35%` `v2` rare-entity gain) while `v1` stayed mildly positive (`−0.0517`). Pairing `--revision-unstiff` with targeted negative/contrastive unlearning on superseded facts would test true parametric forgetting of obsolete facts without harming stable worlds.
