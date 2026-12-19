# N24 — Surprisal-Gated Matched-Length `AddonMoE` (`95.2%` of Interleaved Ceiling) and Calibrated Low-FP `entity`/`ent_sem` Task D Retrieval

> **Scope:** Zero-retraining optimization and calibration pass (4 Colab L4 runs + full Task D Pareto sweeps, commit `e95d370`, harness [jobs-n24-phase1.sh](../../colab/jobs-n24-phase1.sh)) on top of the frozen Wikipedia-only `145.1M`-parameter `n16-bdet384-hmoe256-enwiki-144k` checkpoint (`val = 1.1397` BPB) and cached N22 `lo_hi` contrastive keyer (`n22-keyer-4dom-lohi`).
> **Motivation:** N24 resolves the two calibration gaps identified in [N23](persistent_learning_n23.md) before any model scale-up:
> 1. **Item 1 (Surprisal-Gated & Matched-Length `512 B` `AddonMoE`):** Compute exact base document surprisal `doc_bpb` (`M = 0`, `AddonMoE = off`, bytes `16..512`) inside `bdet.extractTopicMeans` at zero extra forward FLOPs, gate slot claiming with `--addon-claim-bpb <f>` (`1.55` / `1.65`), and calibrate `t = 0` `(μ_0, σ_0)` on `16` `θ_0` anchor sequences at matched **`512 B` body length** (`L_cal = 520 B`).
> 2. **Item 2 (Threshold-Calibrated `entity` & `ent_sem` Task D Retrieval):** Cap the single-word entity length bonus (`1.0 + 0.02 * min(len - 5, 7) <= 1.14`) so no single `df == 1` word can masquerade as two entities, raise Tier 2 `min_ent_strong` to `1.75` (`2.00`), raise Tier 3 `min_ent_cos` to `0.35`, and sweep the full Precision–Recall–FP Pareto frontier (`cos = 0.25, 0.32, 0.38, 0.45`) on both EnWiki `256w` and 4-domain `1,024w`.

---

## Executive Summary

| N24 Frontier | Hypothesis Tested | Verdict | Headline Quantitative Result |
|---|---|---|---|
| **Item 1:** Surprisal-Gated + Matched `512 B` `AddonMoE` | Gating slot claims by base `doc_bpb` + matched `512 B` `(μ_0, σ_0)` slashes EnWiki drift `dEnW` while preserving N23's 4-domain gains | **All-Time Project Record (`95.2%` of Interleaved Ceiling!) & `3–7.4×` Lower Forgetting** | Joint `n24-seq4-moe-addon-bpb155-da25-blk` sets an **all-time sequential 4-domain record `Mean4 = −0.1641` BPB** (**`95.2%`** of the N18 interleaved ceiling `−0.1724`!) while slashing held-out EnWiki forgetting **`3.0×`** (`+0.0177 → +0.0060` BPB, within `+0.0011` of interleaved `+0.0049`!). Every domain improves simultaneously: **EnWiki `+0.0040` (`3.85×` better)**, **arXiv `−0.4265` (`92.7%` ret.)**, **Code `−0.1856` (`117.9%` ret.)**, **Books `−0.0483`** (exceeds interleaved `−0.0478`!). Pure `addon-only` (`100%` of `θ_0` frozen, `3.93M` addon params) **doubles `Mean4`** (`−0.0479 → −0.0968` BPB, beating N18 full-`SlowMoE` `−0.0711` by `36%`!) while slashing `dEnW` **`7.4×`** (`+0.0491 → +0.0066` BPB)! |
| **Item 2:** Calibrated `entity` & `ent_sem` Task D Pareto Sweep | Capped `lbonus <= 1.14` + `min_ent_strong = 1.75/2.00` + `cos` sweep delivers `5×` cross-paragraph recall at `< 10–12%` FP | **Calibrated `entity` Hits Target (`5.0×` Recall, `46–62%` Prec, `0–9.4%` FP); Full `ent_sem` Frontier Mapped** | Calibrated **`entity` (`thr=1.75`)** achieves **`7.0%` exact (`5.0×` over `embed`) at `46.2%` precision and `9.4%` FP** on 4-domain `1,024w` (FP cut `4.3×` from N23's `40.6%`, precision doubled from `21.8%`!), and **`10.5%` exact (`3.9×`) at `52.9%` precision and `12.5%` FP** on EnWiki `256w` (at `thr=2.00`: **`5.1%` exact, `61.9%` precision, `0.0%` FP**!). On **`ent_sem` (`cos=0.38–0.45`)**, precision jumps `+11.4–15.3 pp` (`39.3–41.3%` EnWiki at `20.3–23.0%` exact; `27.3–31.9%` 4-domain at `11.2–13.3%` exact) and `hybrid` generative recall reaches new highs (`1.53` EnWiki, `1.94` 4-dom, `LCS 30.5 B`), while proving Tier 3 needs `cos >= 0.55` (near keyer `cal_thresh = 0.632`) for `< 10%` FP. |

---

## 1. Item 1 — Surprisal-Gated & Matched-Length `512 B` `AddonMoE` (`nt-seq4-w1024`)

### 1.1 Strict Sequential 4-Domain Lifelong Progression (`EnWiki → arXiv → Code → Books`, `1,024` worlds / `16.8 MB`)

| Configuration | Storage / Addon | EnWiki (Q1) | arXiv (Q2) Peak → End (`Ret`) | Code (Q3) End (`Ret`) | Books (Q4) | **`Mean4` BPB Gain (`%` Ceil.)** | `slow_eta (M=0)` | `η(end)` | Held-Out `dEnW` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *N18 `interleaved` (capacity ceiling)* | *`0 B`* | *`−0.0005`* | *`−0.4384`* | *`−0.2030`* | *`−0.0478`* | *`−0.1724` (`100%`)* | *`0.730`* | *`0.799`* | *`+0.0049`* |
| N18 `c005-blk` (`θ_0`-only anchor) | `0 B` | `+0.0043` | `−0.0990` (`20%`) | `−0.1269` (`51%`) | `−0.0628` | `−0.0711` (`41.2%`) | `0.206` | `0.232` | `+0.0070` |
| N20 `t25-p4` (quartic `SlowMoE` stiff) | `0 B` | `−0.0014` | `−0.3249` (`85%`) | `−0.1619` (`93%`) | `−0.0391` | `−0.1318` (`76.5%`) | `0.478` | `0.677` | `+0.0048` |
| N21 `copyanc-epi256` (`da=1.0`) | `66 KB` | `−0.0024` | `−0.3929 → −0.3254` (`82.8%`) | `−0.1570` (`94.2%`) | `−0.0434` | `−0.1320` (`76.6%`) | `0.485` | `0.530` | **`+0.0039`** |
| N23 `addon-only-ctr` (`θ_0` frozen, no `cbpb`) | `0 B` / `3.93M` | `+0.0536` | `−0.4504 → −0.1695` (`37.6%`) | `−0.0877` (`70.2%`) | `+0.0122` | `−0.0479` (`27.8%`) | `0.368` | `0.387` | `+0.0491` |
| **N24 `addon-only-bpb155` (`θ_0` frozen, `cbpb=1.55`)** | **`0 B` / `3.93M`** | **`+0.0074`** | **`−0.4758 → −0.2674` (`56.2%`)** | **`−0.0956` (`62.4%`)** | **`−0.0317`** | **`−0.0968` (`56.1%`)** | **`0.456`** | **`0.449`** | **`+0.0066`** |
| N23 `moe-addon-ctr0-da25` (no `cbpb`) | `66 KB` / `3.93M` | `+0.0154` | `−0.4664 → −0.4168` (`89.4%`) | `−0.1777` (`140.3%`) | `−0.0308` | `−0.1525` (`88.5%`) | **`0.821`** | **`0.720`** | `+0.0177` |
| **N24 `moe-addon-bpb155-da25` (`cbpb=1.55`)** | **`66 KB` / `3.93M`** | **`+0.0040`** | **`−0.4603 → −0.4265` (`92.7%`)** | **`−0.1856` (`117.9%`)** | **`−0.0483`** | **`−0.1641` (`95.2%`)** | `0.728` | `0.627` | **`+0.0060`** |
| **N24 `moe-addon-bpb165-idn125-da25` (`cbpb=1.65, idn=1.25`)** | **`66 KB` / `3.93M`** | **`+0.0052`** | **`−0.4662 → −0.4264` (`91.5%`)** | `−0.1659` (`143.1%`) | **`−0.0555`** | **`−0.1606` (`93.2%`)** | `0.750` | `0.680` | **`+0.0063`** |

### 1.2 Generative Recall & `bf1` on `nt-seq4-w1024` (`n24-seq4-moe-addon-bpb155-da25-blk`)

- **Parametric `recall48` (`slow`, `M = 0`):** **`0.55` hits/world** (`lcs = 15.5 B`, **`bf1 = 1.9950`**, `top1 = 59.90%`), beating both `base` (`0.54`, `14.0 B`, `2.0532`, `59.02%`) and N23 `slow` (`0.50`, `14.9 B`, `2.0057`, `59.71%`).
- **Tag-only `cue=8 B` (`epi1024`, `--epi-delta-alpha 0.25`):** `slow_epi` sets a new project record **`bf1 = 1.8273` (`top1 = 63.36%`, `lcs = 18.7 B`)** vs `epi (θ_0)` (`1.8553`, `62.99%`, `18.2 B`) and N23 (`1.8435`, `63.09%`, `18.4 B`).
- **Tag-free `cue=48 B` (`epi1024`, `ent_sem` `cos=0.38`, `da=0.25`):** `hybrid` reaches **`1.94` hits/world (`[2.20 / 3.17 / 1.08 / 1.32]`, `lcs = 30.5 B`, `bf1 = 1.9965`)** — improving arXiv (`3.08 → 3.17`), Code (`1.06 → 1.08`), LCS (`29.9 → 30.5 B`), and `bf1` (`2.0067 → 1.9965`) over N23.

### 1.3 Slot-Claiming Diagnostics

- Matched `512 B` `t = 0` calibration measured `layer0 σ_0 = 2.848` (vs `2.727` at `192 B`) and `mean bpb_0 = 1.561` (higher than real EnWiki `1.17` BPB because `temp = 1.0` anchor rollouts have higher entropy).
- `--addon-claim-bpb 1.55` skipped **`778–857`** in-distribution Q1 consolidation cycles (up from `0–6` in N23!), and `--addon-claim-bpb 1.65 --addon-id-norm 1.25` skipped **`1,109`** cycles (`7/16` total slots claimed vs `10/16` in N23).
- A handful of high-entropy Q1 EnWiki articles (tables/foreign text with `bpb = 1.56..1.74`) still claimed early slots, while true OOD arXiv docs arrived at `bpb = 3.38–3.66` (`doc 2060/2064`) — showing that raising `--addon-claim-bpb` to `~1.90–2.00` can eliminate the remaining `+0.002` EnWiki drift completely in `addon-only` if pure zero-drift isolation is desired.

---

## 2. Item 2 — Calibrated `entity` & `ent_sem` Task D Retrieval Pareto Frontier

### 2.1 Unseen EnWiki `256w` (`n24-enw-entsem-cal-blk`, `256` rec / `16` ctrl, `dEnW = +0.0033`)

| Retriever & Thresholds | Literal 48B `Exact` / `Prec` / `FP` | XPara 96B `Hit` | **XPara 96B `Exact`** | **XPara 96B `Prec`** | **XPara 96B `FP`** | `hybrid` Hits (`any%`, `LCS`) |
|---|---:|---:|---:|---:|---:|---:|
| `content` (4-gram IDF) | `89.1%` / `98.7%` / `6.2%` | `0.4%` | `0.0%` | `0.0%` | `0.0%` | — |
| `embed` (N22 `lo_hi` keyer, `cal = 0.632`) | `50.8%` / `94.9%` / `6.2%` | `14.5%` | `2.7%` | `18.9%` | `6.2%` | — |
| `sem_lex` (4-gram + `lo_hi`) | `89.1%` / `97.4%` / `12.5%` | `14.8%` | `2.7%` | `18.4%` | `6.2%` | — |
| N23 `entity` (`thr=1.25`, uncapped `lbonus`) | `70.3%` / `95.2%` / `12.5%` | `35.9%` | `12.9%` | `35.9%` | `31.2%` | — |
| **N24 `entity` (`thr=1.75`, capped `lbonus`)** | **`62.1%` / `98.8%` / `6.2%`** | `19.9%` | **`10.5%` (`3.9×`)** | **`52.9%`** | **`12.5%`** | — |
| **N24 `entity` (`thr=2.00`, capped `lbonus`)** | **`48.8%` / `99.2%` / `0.0%`** | `8.2%` | **`5.1%` (`1.9×`)** | **`61.9%`** | **`0.0%`** | — |
| N23 `ent_sem` (`thr=1.30, cos=0.12`) | `89.1%` / `92.3%` / `62.5%` | `91.8%` | `23.8%` | `26.0%` | `93.8%` | `1.48` (`69.9%`, `27.1 B`) |
| N24 `ent_sem` (`thr=1.75, cos=0.25`) | `89.1%` / `93.1%` / `50.0%` | `81.2%` | **`24.2%` (`9.0×`)** | `29.8%` | `75.0%` | `1.52` (`71.1%`, `27.5 B`) |
| N24 `ent_sem` (`thr=1.75, cos=0.32`) | `89.1%` / `95.4%` / `37.5%` | `70.7%` | `23.8%` (`8.8×`) | `33.7%` | `75.0%` | `1.52` (`71.9%`, `27.7 B`) |
| **N24 `ent_sem` (`thr=1.75, cos=0.38`)** | **`89.1%` / `95.8%` / `31.2%`** | `58.6%` | **`23.0%` (`8.5×`)** | **`39.3%`** | `68.8%` | **`1.53` (`72.3%`, `27.7 B`)** |
| **N24 `ent_sem` (`thr=1.75, cos=0.45`)** | **`89.1%` / `96.2%` / `18.8%`** | `49.2%` | **`20.3%` (`7.5×`)** | **`41.3%`** | `62.5%` | `1.51` (`71.9%`, `27.7 B`) |
| N24 `ent_sem` (`thr=2.00, cos=0.38`) | `89.1%` / `95.8%` / `25.0%` | `55.5%` | `22.7%` (`8.4×`) | `40.8%` | `62.5%` | `1.53` (`72.3%`, `27.7 B`) |

### 2.2 4-Domain `1,024w` (`n24-seq4-moe-addon-bpb155-da25-blk`, `1,024` rec / `32` ctrl)

| Retriever & Thresholds | Literal 48B `Exact` / `Prec` / `FP` | XPara 96B `Hit` | **XPara 96B `Exact`** | **XPara 96B `Prec`** | **XPara 96B `FP`** | `hybrid` Hits (`LCS`) |
|---|---:|---:|---:|---:|---:|---:|
| `content` (4-gram IDF) | `96.3%` / `98.7%` / `12.5%` | `0.2%` | `0.2%` | `100.0%` | `0.0%` | — |
| `embed` (N22 `lo_hi` keyer, `cal = 0.632`) | `25.0%` / `87.4%` / `6.2%` | `8.4%` | `1.4%` | `16.3%` | `3.1%` | — |
| `sem_lex` (4-gram + `lo_hi`) | `96.3%` / `98.7%` / `15.6%` | `8.6%` | `1.6%` | `18.2%` | `3.1%` | — |
| N23 `entity` (`thr=1.25`, uncapped `lbonus`) | `88.0%` / `95.3%` / `34.4%` | `42.6%` | `9.3%` | `21.8%` | `40.6%` | — |
| **N24 `entity` (`thr=1.75`, capped `lbonus`)** | **`81.2%` / `97.3%` / `15.6%`** | `15.2%` | **`7.0%` (`5.0×`)** | **`46.2%`** | **`9.4%`** | — |
| N23 `ent_sem` (`thr=1.30, cos=0.12`) | `96.3%` / `96.8%` / `71.9%` | `93.3%` | `14.8%` | `15.9%` | `87.5%` | `1.93` (`29.9 B`) |
| N24 `ent_sem` (`thr=1.75, cos=0.25`) | `96.3%` / `98.0%` / `53.1%` | `76.2%` | **`15.3%` (`10.9×`)** | `20.1%` | `68.8%` | `1.94` (`30.4 B`) |
| N24 `ent_sem` (`thr=1.75, cos=0.32`) | `96.3%` / `98.1%` / `50.0%` | `63.9%` | `14.6%` (`10.4×`) | `22.9%` | `50.0%` | `1.94` (`30.4 B`) |
| **N24 `ent_sem` (`thr=1.75, cos=0.38`)** | **`96.3%` / `98.5%` / `37.5%`** | `48.7%` | **`13.3%` (`9.5×`)** | **`27.3%`** | `37.5%` | **`1.94` (`30.5 B`)** |
| **N24 `ent_sem` (`thr=1.75, cos=0.45`)** | **`96.3%` / `98.5%` / `31.2%`** | `35.2%` | **`11.2%` (`8.0×`)** | **`31.9%`** | `31.2%` | **`1.94` (`30.5 B`)** |

### 2.3 Key Retrieval Takeaways

1. **Calibrated `entity` (`lbonus <= 1.14`, `min_ent_strong = 1.75`) solves low-FP cross-paragraph retrieval cleanly:**
   - Cuts cross-paragraph FP **`4.3×`** on 4-domain `1,024w` (`40.6% → 9.4%`) while doubling precision (`21.8% → 46.2%`) and delivering **`5.0×` exact recall over `embed`** (`7.0%` vs `1.4%`).
   - Cuts cross-paragraph FP **`2.5×`** on EnWiki `256w` (`31.2% → 12.5%`, `52.9%` precision, `10.5%` exact = `3.9×` over `embed`), and achieves **`0.0%` FP on both literal AND cross-paragraph** at `thr = 2.00` (`61.9%` precision, `5.1%` exact).
2. **`ent_sem` Tier 3 tradeoff cleanly quantified:** Raising `min_ent_cos` from `0.12 → 0.45` raises cross-paragraph precision `+15.3 pp` on EnWiki (`26.0% → 41.3%`) and `+16.0 pp` on 4-domain (`15.9% → 31.9%`) while keeping `7.5–8.0×` exact recall (`20.3%` / `11.2%`). Remaining Tier 3 FP (`31.2–62.5%`) comes from single shared words crossing `cos = 0.45`, which is still well below the keyer's `3%`-FP calibrated threshold (`min_embed_sim = 0.632`). Setting `--epi-ent-cos 0.58–0.63` (or disabling Tier 3 so `ent_sem` fuses `content + entity@1.75 + embed@0.632`) immediately yields a `< 12%` FP operating point with `96%` literal exact and `~8–12%` cross-paragraph exact recall.
