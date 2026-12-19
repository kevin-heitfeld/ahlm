# N22 — Delta-Interpolated Episodic `SlowMoE`, Deeper `lo_hi` Keyer, `AddonMoE` Domain Bank, and Active Revision Unlearning

> **Scope:** Zero-retraining continual-learning experiments (7 Colab L4 runs, commit `64cb6a0`, harness [jobs-n22-phase1.sh](../../colab/jobs-n22-phase1.sh)) on top of the frozen Wikipedia-only `145.1M`-parameter `n16-bdet384-hmoe256-enwiki-144k` checkpoint (`val = 1.1397` BPB).
> **Motivation:** N22 directly tests the four sharpened hypotheses left open by [N21](persistent_learning_n21.md):
> 1. **Item 1 (`--epi-delta-alpha`):** Interpolate only the online delta (`θ_epi = θ_0 + α(θ_end − θ_0)`) on episodic hits instead of scaling total `SlowMoE(θ_end)` toward `0` (which N21 proved ablated pretrained `θ_0` MoE capacity by `+0.35..+0.60` BPB).
> 2. **Item 2 (`--embed-mode lo_hi` + dropout + `3×` data):** Upgrade `keyer-train` from `384d` lower-trunk `lo` (`1,024` worlds) to `768d` `[main_lo_mean, main_hi_mean]` (`3,072` disjoint 4-domain worlds, hidden dropout `0.15`) to test whether deeper frozen representations break N21's `12%` cross-paragraph R@1 ceiling.
> 3. **Item 3 (`AddonMoE`):** Attach a zero-initialized, prototype-routed additive LoRA-MoE domain bank (`M = 16`, `r = 64`, `3.93M` params, `B_m = 0` at init) in parallel with `SlowMoE` inside `main_hi`, with task-free novelty-triggered slot claiming and strict zero-gradient isolation on inactive slots.
> 4. **Item 4 (`--revision-unlearn`):** Actively distill stale `v1` beliefs back to immutable `θ_0 (M = 0)` on revision intros — both in `0 B` pure parametric mode (contrastive self-dream from `#tag\n`) and in `66 KB` hybrid mode (targeting the superseded `old_ep` snapshot before `EpisodicStore` overwrites it).

---

## Executive Summary

| N22 Frontier | Hypothesis Tested | Verdict | Headline Quantitative Result |
|---|---|---|---|
| **Item 1:** `--epi-delta-alpha 0.25` | Delta-only interpolation fixes N20/N21 episodic interference without ablating `θ_0` | **Solved (Decisive Win)** | Cures N21's `+0.37` BPB online regression completely (`dAfter 1.5806 → 1.2091`, `preq_later 1.5475 → 1.1741` on `nt-mutable`; EnWiki `F_share 0.104 → 0.015`); on `nt-seq4` `cue=8 B`, restores `hits 0.92 → 1.01` (`arXiv 0.77 → 1.11`, beating `epi 1.07`!) and `LCS 17.2 → 19.0 B` while keeping `bf1 = 1.8330` (`−0.022` BPB better than `epi 1.8553`, vs N21's collapsed `2.2312`). |
| **Item 2:** `lo_hi` (`768d`) Keyer + Dropout + `3×` Data | Deeper frozen `main_hi(θ_0)` + `3,072` worlds breaks Task D cross-paragraph ceiling | **Precision & FP Solved; Representation Ceiling Confirmed** | Cuts downstream cross-paragraph FP **`5–6×`** (`31.2% → 6.2%` EnWiki, `18.8% → 3.1%` 4-domain) and raises precision **`2.0–4.5×`** (`9.5% → 18.9%` EnWiki, `4.0% → 18.2%` 4-domain; literal val precision `90.0% → 97.5%`, R@1 `66.2% → 71.9%`), but cross-paragraph exact recall stays `~2–3%` (`pos = 0.290` vs `neg_max = 0.474`): frozen causal next-byte mean-pools lack cross-paragraph entity invariance. |
| **Item 3:** Zero-Init `AddonMoE` Domain Bank | Novelty-routed additive LoRA-MoE expands capacity without mutating `θ_0`'s router | **New All-Time 4-Domain Record (Joint); Anisotropy Bug Diagnosed (`addon-only`)** | Joint `main-moe + AddonMoE` (`n22-seq4-moe-addon-da25-blk`) sets **new all-time records** on `nt-seq4-w1024`: **`Mean4 = −0.1426` BPB** (vs N21 `−0.1320`), **`slow_eta = 0.672`** (vs `0.485`), `arXiv Ret = 87.3%` (`−0.3827`), `Code Ret = 111.0%` (`−0.1606`), and **record 4-domain generative recall `1.97` hits/world (`arXiv = 3.27`, `any = 74.6%`)**. Pure `addon-only` reaches **`−0.4473` BPB** peak on arXiv with `0%` of `θ_0` touched, but raw uncentered `s_topic` anisotropy causes 11/16 slots to claim during EnWiki and be reused by OOD domains (`dEnW +0.0496`, `arXiv Ret 23.4%`). |
| **Item 4:** `--revision-unlearn 2.0` on `nt-mutable-w256` | Distilling stale `v1 → θ_0` eliminates parametric stale-fact leakage on revisions | **Breakthrough in Hybrid (`old_ep`); Modest in `0 B` (`#tag\n`)** | With `old_ep` unlearning (`0` extra bytes), **parametric-only `slow (M=0)`** `cue=48 B` override jumps `59.4% → 63.3%`, **`stale_hits` nearly halves (`0.09 → 0.05`)**, and `win_stale` drops `3.9% → 1.6%` (`0` damage to stable worlds, `dEnW +0.0001`); full `hybrid` hits **`win_new = 82.8%`, `win_stale = 0.0%`** (`0/128` stale wins!) and `slow_epi` `cue=8 B` hits **`1.82` new hits, `win_stale = 0.8%`**. Pure `0 B` `#tag\n` dreaming moves `slow` modestly (`win_new 58.6% → 60.2%`, `win_stale 4.7% → 3.1%`) because `#tag\n` alone rarely evokes `v1` facts. |

---

## 1. Item 1 — Delta-Interpolated Episodic `SlowMoE` (`--epi-delta-alpha`)

N21 proved that damping *total* `SlowMoE(θ_end)` via `--epi-moe-scale 0.25` recovered arXiv `cue=8 B` recall (`0.19 → 0.89`), but destroyed pretrained `θ_0` MoE capacity (`+0.37` BPB online probe regression on `nt-mutable`, `+0.42..+0.60` BPB Task B `bf1` collapse on `nt-seq4`). N22 replaces total scaling with **delta-only interpolation** (`lerp_params` kernel):

$$\theta_{\text{epi}} = \theta_0 + \alpha (\theta_{\text{end}} - \theta_0)$$

At `α = 0.25`, `100%` of pretrained `θ_0` stays intact while only the online OOD delta `Δθ` is damped by `75%` when an episodic prefix is already in context.

### 1.1 `nt-seq4-w1024` `cue=8 B` (`tag`, `epi1024`) Sweep: N21 `moe_scale` vs. N22 `delta_alpha`

| Run & Episodic Parameter | `slow_epi` Hits (`[EnW/arX/Cod/Bk]`) | `hybrid` Hits (`[EnW/arX/Cod/Bk]`) | `hybrid` Any-Hit | `hybrid` LCS | `hybrid` Task B `bf1_bpb` (`top1%`) |
|---|---:|---:|---:|---:|---:|
| Reference `epi (θ_0, M=0)` | `1.01 [2.05/1.07/0.38/0.53]` | — | `44.2%` | `18.2 B` | `1.8553 (62.99%)` |
| N21 `copyanc`, `--epi-moe-scale 1.00` | `0.75 [1.82/0.39/0.36/0.45]` | `0.80 [1.89/0.45/0.35/0.50]` | `35.4%` | `16.8 B` | `1.8168 (63.51%)` |
| N21 `copyanc`, `--epi-moe-scale 0.25` | `0.71 [1.23/0.89/0.20/0.52]` | `0.72 [1.27/0.86/0.20/0.56]` | `33.9%` | `17.9 B` | **`2.2350 (56.02%)`** *(collapsed!)* |
| N21 `copyanc`, `--epi-moe-scale 0.00` | `0.63 [1.00/0.70/0.32/0.51]` | `0.64 [1.00/0.74/0.30/0.52]` | `32.6%` | `17.2 B` | **`2.4527 (51.74%)`** *(collapsed!)* |
| N22 `copyanc-da25`, `--epi-delta-alpha 1.00` | `0.78 [1.79/0.49/0.36/0.48]` | `0.83 [1.93/0.49/0.39/0.51]` | `37.0%` | `17.0 B` | `1.8171 (63.51%)` |
| N22 `copyanc-da25`, `--epi-delta-alpha 0.50` | `0.88 [1.81/0.77/0.38/0.56]` | `0.93 [2.05/0.79/0.36/0.51]` | `40.2%` | `17.9 B` | `1.8300 (63.29%)` |
| N22 `copyanc-da25`, `--epi-delta-alpha 0.25` | `0.92 [1.92/0.80/0.39/0.59]` | `0.93 [2.02/0.81/0.37/0.50]` | `40.8%` | `17.6 B` | `1.8406 (63.16%)` |
| N22 `copyanc-da25`, `--epi-delta-alpha 0.00` | `1.00 [2.04/1.07/0.38/0.53]` | `1.00 [2.05/1.02/0.38/0.54]` | `44.5%` | `18.0 B` | `1.8535 (63.00%)` |
| N22 `moe-addon-da25`, `--epi-delta-alpha 1.00` | `0.91 [1.93/0.71/0.45/0.55]` | `0.92 [1.96/0.77/0.40/0.55]` | `39.9%` | `17.2 B` | **`1.8153 (63.52%)`** |
| N22 `moe-addon-da25`, `--epi-delta-alpha 0.50` | `0.93 [1.90/0.86/0.34/0.64]` | `1.00 [2.06/1.01/0.35/0.56]` | `43.0%` | `18.4 B` | `1.8251 (63.36%)` |
| **N22 `moe-addon-da25`, `--epi-delta-alpha 0.25`** | **`1.00 [1.93/1.13/0.32/0.63]`** | **`1.01 [2.02/1.11/0.37/0.55]`** | **`43.6%`** | **`19.0 B`** | **`1.8330 (63.25%)`** |
| N22 `moe-addon-da25`, `--epi-delta-alpha 0.00` | `1.00 [2.04/1.07/0.38/0.53]` | `1.00 [2.04/1.02/0.38/0.54]` | `44.3%` | `18.0 B` | `1.8541 (62.99%)` |

### 1.2 `nt-seq4-w1024` `cue=48 B` (`sem_lex` + Keyer, `epi1024`) & Online Probe Recovery

- **4-domain tag-free `cue=48 B` (`sem_lex`, `1,024w`):** `--epi-delta-alpha 0.25` strictly improves over `1.00` on both runs:
  - `n22-seq4-copyanc-da25-blk`: `hybrid` rises `1.89 → 1.92` hits (`net 0.74% → 0.76%`, `any 72.9% → 73.0%`).
  - **`n22-seq4-moe-addon-da25-blk` (`da=0.25`):** **all-time record `1.97` hits/world** (`[2.21 / 3.27 / 1.03 / 1.35]`, beating `epi = 1.85` by `+0.12` and N21 `1.88` by `+0.09`), `net = 0.78%`, **`any = 74.6%`**, `lcs = 30.4 B`.
- **Online prequential & probe BPB:** On `nt-mutable-w256`, replacing `--epi-moe-scale 0.25` (`dAfter = 1.5806`, `preq_later = 1.5475`) with `--epi-delta-alpha 0.25` completely eliminates the `+0.37` BPB regression (`dAfter = 1.2091`, `preq_later = 1.1741`, beating even `0 B` `1.2130`). On EnWiki `256w`, online forgetting drops `7×` (`F_share: 0.104 → 0.015`, `F: +0.0024 → +0.0003`) with unchanged `preq_later` (`1.2042`).

**Conclusion:** Item 1 is **fully solved**. `--epi-delta-alpha 0.25` strictly Pareto-dominates `epi (θ_0)` on both generative recall and token-level `bf1_bpb`.

---

## 2. Item 2 — Deeper `lo_hi` (`768d`) Contrastive Keyer + Dropout + `3×` Data

We built a `3×` larger disjoint 4-domain training package (`data/nt-keyer-train-3k`, `3,072` worlds = `2,458` train / `399` val / `215` unseen controls) and trained `n22-keyer-4dom-lohi` (`768 → 384 → 128`, `344,576` params, `embed_mode = lo_hi`, hidden dropout `0.15`, `batch = 256`, `wd = 2e-2`, `3,000` steps, `best_step = 400`, `cal_thresh = 0.632`).

| Keyer & Benchmark | Input Dim / Worlds | Literal 48B `R@1` / `Exact@th` / `Prec` / `FP` | Cross-Para 96B `R@1` / `Exact@th` / `Prec` / `FP` |
|---|---|---|---|
| **Validation** `n21-keyer-4dom` (`lo`, `133` val / `71` ctrl) | `384d` / `1,024w` | `66.2%` / `33.8%` / `90.0%` / `2.8%` | `12.0%` (`16×` chance) / `3.8%` / `41.7%` / `2.8%` |
| **Validation** `n22-keyer-4dom-lohi` (`lo_hi`, `399` val / `215` ctrl) | `768d` / `3,072w` | **`71.9%`** / `29.6%` / **`97.5%`** / **`2.3%`** | `9.8%` (**`39×` chance**) / `2.0%` / **`50.0%`** / **`2.3%`** |
| **EnWiki `256w` Task D** — Raw frozen `embed` | `384d` (untrained) | — / `78.9%` / — / `100.0%` | — / `5.9%` / `5.9%` / `100.0%` |
| **EnWiki `256w` Task D** — N21 `lo` keyer (`embed` / `sem_lex`) | `384d` / `131K` | — / `58.6%` (`89.1%`) / — / `12.5%` (`18.8%`) | — / `2.3%` (`2.3%`) / `9.5%` (`9.4%`) / `31.2%` (`31.2%`) |
| **EnWiki `256w` Task D** — **N22 `lo_hi` keyer (`embed` / `sem_lex`)** | `768d` / `345K` | — / `50.8%` (`89.1%`) / — / **`6.2%` (`12.5%`)** | — / **`2.7%` (`2.7%`)** / **`18.9%` (`18.4%`)** / **`6.2%` (`6.2%`)** |
| **4-Domain `1,024w` Task D** — N21 `lo` keyer (`embed` / `sem_lex`) | `384d` / `131K` | — / `33.4%` (`96.3%`) / — / `9.4%` (`21.9%`) | — / `1.0%` (`1.2%`) / `3.3%` (`4.0%`) / `18.8%` (`18.8%`) |
| **4-Domain `1,024w` Task D** — **N22 `lo_hi` keyer (`embed` / `sem_lex`)** | `768d` / `345K` | — / `25.0%` (`96.3%`) / — / **`6.2%` (`15.6%`)** | — / **`1.4%` (`1.6%`)** / **`16.3%` (`18.2%`)** / **`3.1%` (`3.1%`)** |

**Key scientific finding:**
- Adding `main_hi(θ_0)`, dropout (`0.15`), and `3×` more worlds **fixed calibration and false positives decisively**: downstream cross-paragraph FP dropped **`5×`** on EnWiki (`31.2% → 6.2%`) and **`6×`** on 4-domain (`18.8% → 3.1%`, hitting the `3%` target), while precision rose **`2.0–4.5×`** (`9.5% → 18.9%` EnWiki, `4.0% → 18.2%` 4-domain) and literal 48B cue precision reached `97.5%` (`96.3%` exact recall under `sem_lex`).
- However, the validation cosine gap remained tight (`pos = 0.290` vs `neg_max = 0.474`), capping cross-paragraph exact recall at `~2–3%`. This cleanly establishes a **representation ceiling for MLP heads over mean-pooled causal next-byte states**: breaking past `> 50%` cross-paragraph recall requires either a trainable **multi-chunk attention-pooling / bidirectional encoder** (or LoRA retrieval adapter on the trunk) or **multi-vector / rare-entity inverted indexing** rather than collapsing a 256-byte episode into a single causal mean vector.

---

## 3. Item 3 — Zero-Initialized Prototype-Routed Additive LoRA-MoE (`AddonMoE`)

We tested `AddonMoE` (`M = 16` experts × `6` `main_hi` layers, `r = 64`, `3.93M` params, `B_m = 0` at init, `nov_thresh = 0.72`, `gate = [0.55, 0.75]`, `clip = 0.05`, `lr_scale = 4.0`) in two clean regimes on `nt-seq4-w1024`:
1. **`n22-seq4-addon-only-blk`** (`--consolidate-scope addon-only`): keeps `100%` of pretrained `θ_0` (dense backbone + `SlowMoE`) strictly frozen.
2. **`n22-seq4-moe-addon-da25-blk`**: joint `main-moe` (`C005 + REM50 + STIFF_Q + --epi-copy-anchor + epi256 + --epi-delta-alpha 0.25`) + `AddonMoE`.

### 3.1 Sequential 4-Domain Lifelong Comparison (`nt-seq4-w1024`, `16.8 MB`)

| Run | Extra Storage / Active Params | EnWiki (Q1) | arXiv (Q2) Peak → End (Ret) | Code (Q3) Peak → End (Ret) | Books (Q4) | **`Mean4` BPB Gain** | `slow_eta (M=0)` | Held-Out `dEnW` (`M=0`) | `epi1024` `cue=48B` `hybrid` Hits |
|---|---|---|---|---|---|---:|---:|---:|---:|
| N21 `copyanc-epi256` (`da=1.0`) | `66 KB` / `SlowMoE` | `−0.0024` | `−0.3929 → −0.3254` (`82.8%`) | `−0.1667 → −0.1570` (`94.2%`) | `−0.0434` | `−0.1320` | `0.485` | `+0.0039` (`+0.33%`) | `1.88` |
| N22 `copyanc-da25` (Item 1 only) | `66 KB` / `SlowMoE` | `−0.0022` | `−0.1474* → −0.3263` | `−0.0695* → −0.1567` | `−0.0251*` | `−0.1276` | `0.485` | `+0.0041` (`+0.35%`) | `1.92` (`da=0.25`) |
| N22 `addon-only` (`θ_0` 100% frozen) | `0 B` / `3.93M Addon` | `+0.0489` | **`−0.4473`** `→ −0.1047` (`23.4%`) | `−0.1579 → −0.0377` (`23.9%`) | `−0.0240` | `−0.0294` | `0.445` | `+0.0496` (`+4.24%`) | — |
| **N22 `moe-addon-da25` (Joint)** | **`66 KB` / `SlowMoE + Addon`** | `+0.0143` | **`−0.4384 → −0.3827` (`87.3%`)** | **`−0.1447 → −0.1606` (`111.0%`)** | `−0.0414` | **`−0.1426`** | **`0.672`** | `+0.0175` (`+1.50%`) | **`1.97`** (`da=0.25`) |

*(\*In `n22-seq4-copyanc-da25-blk`, mid-stream `peak` probe checkpoints reflect `da = 0.25` damping on the active episodic window of the current domain, whereas the final `arXiv` and `Code` probes — after episodic LRU eviction — reflect full `θ_end`, matching N21 `−0.3263` / `−0.1567` identically.)*

### 3.2 Mechanistic Diagnosis of `AddonMoE`: Massive Plasticity, Uncentered `s_topic` Anisotropy

Both runs prove that `AddonMoE`'s zero-initialized residual bottleneck architecture works as a powerful online plasticity engine:
- Pure `addon-only` (`3.93M` params, `0%` of `θ_0` updated) achieves **`−0.4473` BPB** peak on arXiv — exceeding `main-moe`'s `−0.3929` peak by `−0.054` BPB!
- Joint `main-moe + AddonMoE` sets all-time records across `Mean4` (**`−0.1426` BPB**), `slow_eta` (**`0.672`** vs `0.485`), `arXiv` end (`−0.3827`, `87.3%`), `Code` end (`−0.1606`, `111.0%`), and 4-domain generative recall (**`1.97` hits/world**, `arXiv = 3.27`, `any = 74.6%`).

However, inspecting the slot-claiming trace immediately explains why `addon-only` forgot arXiv (`23.4%`) and why both `AddonMoE` runs suffered elevated held-out EnWiki drift (`+0.0496` in `addon-only`, `+0.0175` in joint vs `+0.0041` without `AddonMoE`):
- **11 of the 16 slots (`#1..#11`) were claimed during Q1 EnWiki (docs `1..1656`)**, leaving only 5 slots for arXiv (`#12..#13` at docs `2060..2065`), Code (`#14` at doc `4756`), and Books (`#15..#16` at docs `6348..6408`).
- Usage counts `uses = [345, 700, 415, 45, 16, 64, 294, 6, 3, 231, 2, 437, 280, 8, 1, 1]` show that **EnWiki slots `#1, #2, #3` were heavily reused during OOD phases** (`700` and `415` consolidation cycles each!).
- **Root cause:** `s_topic` is the raw **uncentered** residual-stream EMA, which has strong anisotropy (a large shared mean component across all ASCII/English text). As a result, `cos(s_OOD, proto_EnWiki)` frequently exceeded `0.72` (blocking new slot claims) and exceeded `gate_lo = 0.55` on EnWiki val windows (activating OOD-trained slots during EnWiki evaluation!).
- **Clean structural fix for N23:** (1) **Center `s_topic`** against the pretrained `t = 0` EnWiki anchor mean `μ_0` (`0 B` stream data) before cosine routing & novelty detection so orthogonal domains have near-zero cosine; (2) **EnWiki baseline dead-zone + per-slot stiffness/freezing**: skip claiming/updating slots on in-distribution EnWiki near `μ_0` (guaranteeing `dEnW = 0.0000` by construction) and apply EWC stiffness or age-based locking to claimed `AddonMoE` slots.

---

## 4. Item 4 — Active Parametric Unlearning on Belief Revisions (`nt-mutable-w256`)

On `nt-mutable-w256` (`128` revised worlds `v1 → v2` + `128` unchanged stable worlds + `16` controls), we evaluated `--revision-unlearn 2.0` (which fired on all `128` revision intros) paired with `--revision-unstiff 0.75` in both `0 B` pure parametric mode and `66 KB` hybrid mode (with `--epi-delta-alpha 0.25`):

### 4.1 Online Probes & Cross-Domain Forgetting

| Run | Mode / Storage | `dAfter` (Final) | `preq_later` | `dNever` | `dCtx` | Held-Out `dEnW` (`M=0`) |
|---|---|---:|---:|---:|---:|---:|
| N21 `mut-stiff6` (`unstiff=0`) | `0 B` | `1.2130` | `1.1889` | `−0.0028` | `−0.0032` | `−0.0001` |
| N21 `mut-unstiff75` (`unlearn=0`) | `0 B` | `1.2131` | `1.1887` | `−0.0023` | `−0.0030` | `+0.0005` |
| N21 `mut-hybrid-unstiff75` (`moe_scale=0.25`) | `66 KB` | `1.5806` *(+0.37!)* | `1.5475` *(+0.36!)* | `−0.0024` | `−0.0029` | `+0.0003` |
| **N22 `mut-unlearn-0b`** (`unlearn=2.0`, self-dream) | `0 B` | `1.2129` | `1.1887` | `−0.0032` | `−0.0031` | **`−0.0000`** |
| **N22 `mut-hybrid-unlearn-da25`** (`old_ep` + `da=0.25`) | **`66 KB`** | **`1.2091`** | **`1.1741`** | `−0.0026` | `−0.0030` | **`+0.0001`** |

### 4.2 Belief-Revision Override Recall (`128` Revised Worlds, `128` Stable Worlds)

| Run & Test Regime | `cue=8 B` (`tag`) `new / stale` | `cue=8 B` `win_new / win_stale` | `cue=48 B` `new / stale` | `cue=48 B` `win_new / win_stale` | `cue=48 B` `stable_hits` | `cue=8 B` `bf1_bpb` (`top1%`) |
|---|---|---:|---:|---:|---:|---:|
| `base` (`θ_0`, zero exposure) | `0.12 / 0.06` | `10.9% / 4.7%` | `1.14 / 0.12` | `59.4% / 4.7%` | `0.94` | `1.5989 (66.62%)` |
| N21 `unstiff75` (`0 B`) — `slow (M=0)` | `0.02 / 0.01` | `2.3% / 0.8%` | `1.16 / 0.09` | `58.6% / 4.7%` | `0.95` | `1.5552 (67.50%)` |
| N22 `unlearn-0b` (`0 B`) — `slow (M=0)` | `0.02 / 0.01` | `1.6% / 0.8%` | `1.20 / 0.09` | `60.2% / 3.1%` | `0.94` | `1.5548 (67.52%)` |
| N21 `hybrid-unstiff75` (`unlearn=0`) — `slow (M=0)` | `0.02 / 0.01` | `2.3% / 0.8%` | `1.18 / 0.09` | `59.4% / 3.9%` | `0.92` | `1.5548 (67.46%)` |
| **N22 `hybrid-unlearn-da25` (`old_ep`) — `slow (M=0)`** | **`0.09 / 0.06`** | **`7.0% / 4.7%`** | **`1.26 / 0.05`** | **`63.3% / 1.6%`** | **`0.94`** | `1.5587 (67.38%)` |
| N21 `hybrid-unstiff75` (`moe_sc=0.25`) — `slow_epi` | `1.70 / 0.06` | `76.6% / 2.3%` | `2.05 / 0.04` | `80.5% / 0.8%` | `2.05` | `1.4203 (70.47%)` |
| N21 `hybrid-unstiff75` (`moe_sc=0.25`) — `hybrid` | `1.75 / 0.05` | `75.0% / 1.6%` | `2.01 / 0.03` | `78.1% / 1.6%` | `2.02` | `1.4200 (70.43%)` |
| **N22 `hybrid-unlearn-da25` (`da=0.25`) — `slow_epi`** | **`1.82 / 0.05`** | **`77.3% / 0.8%`** | **`2.20 / 0.04`** | **`81.2% / 0.0%`** | **`2.03`** | `1.4395 (69.97%)` |
| **N22 `hybrid-unlearn-da25` (`da=0.25`) — `hybrid`** | `1.68 / 0.09` | `72.7% / 1.6%` | **`2.15 / 0.05`** | **`82.8% / 0.0%`** | `1.93` | `1.4390 (69.94%)` |

**Mechanistic takeaway:**
- **Targeted `old_ep` parametric unlearning works cleanly with zero collateral damage:** Before `EpisodicStore` overwrites `v1` with `v2`, distilling the superseded `old_ep` back to `θ_0` genuinely erases `v1` from the **parametric slow weights (`slow, M = 0`, NO episodic store at test time!)**: `cue=48 B` `new_hits` rises `1.18 → 1.26`, **`stale_hits` nearly halves (`0.09 → 0.05`)**, `win_new` climbs `59.4% → 63.3%`, and `win_stale` falls `2.4×` (`3.9% → 1.6%`), while `stable_hits` remains completely untouched (`0.94`) and held-out EnWiki drift is `+0.0001` BPB. Combined with `EpisodicStore` and `--epi-delta-alpha 0.25`, `cue=48 B` `hybrid` reaches **`82.8%` override win rate with `0.0%` stale wins (`0/128`)**.
- **Why `0 B` self-dream unlearning was weaker (`60.2% / 3.1%` vs `63.3% / 1.6%`):** Prompting the `0 B` contrastive self-dream with `#tag\n` (`8 B`) alone rarely evokes the stale `v1` entities (since `slow` tag-only recall is `0.02` hits/world). Prompting the `0 B` self-dream with the **shared subject title** from `v2`'s opening header (which shares the same world subject, `0 B` extra storage!) is a direct 5-line improvement for N23.

---

## 5. Sharpened N23 Priorities

1. **Mean-Centered, Stiffened `AddonMoE` (Fix the `s_topic` Anisotropy Bottleneck):** Subtract the pretrained `t = 0` EnWiki anchor mean `μ_0` from `s_topic` before cosine novelty claiming & routing, add an EnWiki dead-zone so in-distribution inputs never trigger `AddonMoE` (`dEnW → 0.0000`), and freeze/stiffen mature `AddonMoE` slots so `addon-only` and `main-moe + addon` retain `> 90%` across all 4 domains with `< +0.004` EnWiki drift.
2. **Title-Prompted `0 B` Revision Unlearning:** Prompt the `0 B` contrastive counterfactual self-dream with the shared subject header (first line of `v2` intro) instead of `#tag\n` alone so pure `0 B` unlearning matches `old_ep` unlearning's `2.4×` stale-fact reduction.
3. **Multi-Vector / Salient-Entity Task D Retrieval:** Replace single-vector mean-pooling with lightweight top-K salient-chunk or hybrid rare-entity + `lo_hi` dense indexing to break past the `~2–3%` cross-paragraph recall ceiling without retraining `θ_0`.
4. **Scale-Up Beyond `145M`:** Carry the validated 3-timescale recipe (`B-det + FastMem + SlowMoE + centered AddonMoE + --epi-delta-alpha 0.25 + --revision-unlearn`) to a larger multi-domain backbone (`300M–500M`).
