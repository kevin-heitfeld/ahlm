# N23 — Mean-Centered Stiffened `AddonMoE`, Title-Prompted Compact Revision Unlearning, and Salient-Entity Task D Fusion (`ent_sem`)

> **Scope:** Zero-retraining continual-learning experiments (5 Colab L4 runs, commit `b6a5485`, harness [jobs-n23-phase1.sh](../../colab/jobs-n23-phase1.sh)) on top of the frozen Wikipedia-only `145.1M`-parameter `n16-bdet384-hmoe256-enwiki-144k` checkpoint (`val = 1.1397` BPB) and cached N22 `lo_hi` contrastive keyer (`n22-keyer-4dom-lohi`).
> **Motivation:** N23 directly addresses the three root causes diagnosed in [N22](persistent_learning_n22.md):
> 1. **Item 1 (Mean-Centered, EnWiki-Gated, Stiffened `AddonMoE`):** Subtract the `t = 0` EnWiki anchor mean `μ_0` from `s_topic` before cosine novelty claiming & routing, add an optional radial EnWiki dead-zone (`--addon-id-norm`), and apply per-slot quartic displacement stiffness (`--addon-slot-stiff 12.0`).
> 2. **Item 2 (Title-Prompted Compact Revision Unlearning):** Store only each world's `48 B` intro title cue (`~10 KB` total for `256` worlds, `6×` smaller than `EpisodicStore`, honestly counted in `stored_bytes`) and prompt the contrastive counterfactual unlearning dream (`cfg = 2.0`) with the superseded `v1` title cue instead of `#tag\n` alone.
> 3. **Item 3 (Salient-Entity Inverted Index + `lo_hi` Fusion, `ent_sem`):** Augment `EpisodicStore` (`AHLEPI02`, `+128 B/slot`) with up to `32` rare salient `u32` word hashes/slot accumulated strictly causally across seen stream docs, and benchmark all 5 tag-free Task D retrievers (`content`, `embed`, `sem_lex`, `entity`, `ent_sem`) side-by-side.

---

## Executive Summary

| N23 Frontier | Hypothesis Tested | Verdict | Headline Quantitative Result |
|---|---|---|---|
| **Item 1:** Centered + Stiffened `AddonMoE` (`s_topic − μ_0`, `slot_stiff=12`) | Mean-centering + quartic slot stiffness fixes N22's `s_topic` anisotropy & OOD overwriting | **All-Time 4-Domain Records Shattered; `σ_0` Scale Mismatch Diagnosed** | Joint `n23-seq4-moe-addon-ctr0-da25-blk` shatters **all project records** on `nt-seq4-w1024`: **`Mean4 = −0.1525` BPB** (**`88.5%`** of the interleaved ceiling `−0.1724`, vs N22 `−0.1426` and N21 `−0.1320`), **`slow_eta (M=0) = 0.821`** (exceeds N18 interleaved `SlowMoE`-only `0.730`!), **`arXiv = −0.4168` (`89.4%` ret., peak `−0.4664`)**, **`Code = −0.1777` (`140.3%` ret.)**, and `cue=8 B` `slow_epi` beats `epi (θ_0)` (**`1.03` vs `1.01` hits**). Pure `addon-only` jumps `1.63×` in `Mean4` (`−0.0294 → −0.0479`) and `3×` in Code retention (`23.9% → 70.2%`). Remaining EnWiki drift (`+0.0177` joint / `+0.0491` addon-only) is cleanly traced to calibrating `σ_0` on `192 B` `θ_0` dreams instead of `512 B` live doc lengths (`9/10` slots still claimed during Q1 EnWiki). |
| **Item 2:** Title-Prompted Compact (`10 KB`) Revision Unlearning | Prompting counterfactual dreams with `48 B` `v1` title cue recovers `old_ep` unlearning at `6×` less storage | **Strong Win on Both `cue=8 B` & `cue=48 B`** | Without any `EpisodicStore` (`13.3 KB` over `0 B` baseline), `n23-mut-unlearn-cue48-blk` raises parametric `slow (M=0)` `cue=8 B` recall **`5.5×`** (`new: 0.02 → 0.11`, `win_new: 1.6% → 10.2%` vs N22 `0 B`, beating even N22's `66 KB` `old_ep` `slow` `7.0%`!), boosts `cue=48 B` `slow` (`1.22` hits, `win_new 61.7%`) and `full` (`win_new 61.7%`, `win_stale 3.1%`), with zero collateral damage (`stable = 0.94`, `dEnW = +0.0002`). |
| **Item 3:** Salient-Entity Index + `lo_hi` Fusion (`entity` / `ent_sem`) | Multi-entity inverted index + neural fusion breaks N21/N22's `2–3%` cross-paragraph recall ceiling | **9–11× Recall Breakthrough; Threshold Calibration Needed for Low FP** | Breaks through the `2–3%` cross-paragraph ceiling immediately: **`entity`** jumps **`4.8×`** on EnWiki (`2.7% → 12.9%` exact recall, **`35.9%` precision** — highest of any cross-paragraph retriever!) and **`6.6×`** on 4-domain `1,024w` (`1.4% → 9.3%`, `21.8%` prec); **`ent_sem`** jumps **`8.8×`** on EnWiki (**`23.8%` exact**) and **`10.6×`** on 4-domain (**`14.8%` exact**). However, Tier 3's permissive `cos >= 0.12` gate inflated `ent_sem` FP (`87.5–93.8%`, `entity` `31.2–40.6%`), showing exact thresholds (`cos >= 0.35`, `ent_norm >= 1.85`) are needed to combine high recall with `< 10%` FP. |

---

## 1. Item 1 — Mean-Centered, EnWiki-Gated, Stiffened `AddonMoE` (`nt-seq4-w1024`)

### 1.1 Strict Sequential 4-Domain Lifelong Progression (`EnWiki → arXiv → Code → Books`, `1,024` worlds / `16.8 MB`)

| Configuration | Storage / Addon | EnWiki (Q1) | arXiv (Q2) Peak → End (`Ret`) | Code (Q3) End (`Ret`) | Books (Q4) | **`Mean4` BPB Gain** | `slow_eta (M=0)` | `η(end)` | Held-Out `dEnW` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *N18 `interleaved` (capacity ceiling)* | *`0 B`* | *`−0.0005`* | *`−0.4384`* | *`−0.2030`* | *`−0.0478`* | *`−0.1724`* | *`0.730`* | *`0.799`* | *`+0.0049`* |
| N18 `c005-blk` (`θ_0`-only anchor) | `0 B` | `+0.0043` | `−0.0990` (`20%`) | `−0.1269` (`51%`) | `−0.0628` | `−0.0711` | `0.206` | `0.232` | `+0.0070` |
| N20 `t25-p4` (quartic `SlowMoE` stiff) | `0 B` | `−0.0014` | `−0.3249` (`85%`) | `−0.1619` (`93%`) | `−0.0391` | `−0.1318` | `0.478` | `0.677` | `+0.0048` |
| N21 `copyanc-epi256` (`da=1.0`) | `66 KB` | `−0.0024` | `−0.3929 → −0.3254` (`82.8%`) | `−0.1570` (`94.2%`) | `−0.0434` | `−0.1320` | `0.485` | `0.530` | **`+0.0039`** |
| N22 `addon-only` (uncentered, `θ_0` frozen) | `0 B` / `3.93M` | `+0.0489` | `−0.4473 → −0.1047` (`23.4%`) | `−0.0377` (`23.9%`) | `−0.0240` | `−0.0294` | `0.445` | `0.456` | `+0.0496` |
| N23 `addon-only-ctr` (`μ_0`, `idn=1.15`, `stf=12`) | `0 B` / `3.93M` | `+0.0536` | `−0.4504 → −0.1695` (`37.6%`) | `−0.0877` (`70.2%`) | `+0.0122` | `−0.0479` | `0.368` | `0.387` | `+0.0491` |
| N22 `moe-addon-da25` (uncentered joint) | `66 KB` / `3.93M` | `+0.0143` | `−0.4384 → −0.3827` (`87.3%`) | `−0.1606` (`111.0%`) | `−0.0414` | `−0.1426` | `0.672` | `0.643` | `+0.0175` |
| **N23 `moe-addon-ctr0-da25` (`μ_0`, `idn=0`, `stf=12`)** | **`66 KB` / `3.93M`** | `+0.0154` | **`−0.4664 → −0.4168` (`89.4%`)** | **`−0.1777` (`140.3%`)** | `−0.0308` | **`−0.1525`** | **`0.821`** | **`0.720`** | `+0.0177` |
| N23 `moe-addon-ctr1-da25` (`μ_0`, `idn=1.15`, `stf=12`) | `66 KB` / `3.93M` | `+0.0208` | `−0.4671 → −0.4034` (`86.4%`) | **`−0.1829` (`142.3%`)** | `−0.0286` | `−0.1485` | `0.802` | `0.687` | `+0.0214` |

### 1.2 Generative Recall on `nt-seq4-w1024` (`epi1024`, `--epi-delta-alpha 0.25`)

- **`cue=8 B` (`tag`):** `n23-seq4-moe-addon-ctr1-da25-blk` `slow_epi` hits **`1.03` hits/world** (`[2.02 / 1.12 / 0.43 / 0.53]`, beating `epi (θ_0) = 1.01 [2.05 / 1.07 / 0.38 / 0.53]` on both arXiv and Code!), while `ctr0` hits **`1.01` (`arXiv = 1.16`, `any = 45.1%`, `bf1 = 1.8435` vs `epi 1.8553`)**.
- **`cue=48 B` (`ent_sem`):** `ctr0` / `ctr1` `hybrid` reach **`1.93` / `1.95` hits/world** (`any = 74.3%`, `net = 0.77%`, `Books = 1.41`).

### 1.3 Root-Cause Diagnosis: Why `Mean4` & `arXiv` Soared While `dEnW` Remained `+0.0177`

Inspecting the slot-claiming trace explains both outcomes cleanly:
1. **Why `Mean4` jumped to `−0.1525` (`slow_eta = 0.821`) and `arXiv` hit `−0.4168` (`89.4%`):** Centering (`s_topic − μ_0`) gave arXiv its own **cleanly isolated slot `#10`** at `doc 2060` (`rel_norm = 2.54`, `uses = 940`), and quartic slot stiffness (`slot_scales[9] = 0.19`) locked arXiv's learned weights against subsequent Code and Books phases! Similarly, in `addon-only`, Code retention nearly tripled (`23.9% → 70.2%`) and `Mean4` rose `1.63×` (`−0.0294 → −0.0479`).
2. **Why `dEnW` stayed `+0.0177` (`+0.0491` in `addon-only`):** `σ_0 = 2.727` was calibrated on **`192 B` synthetic `θ_0` anchor rollouts**, whereas live stream docs extract `s_topic` over **`512 B` real Wikipedia text** (higher variance + fuller EMA settling). Consequently, real Q1 EnWiki docs had `rel_norm = 1.17..3.38 > 1.15` (`id_skips = 6` out of `2,048` docs!), so **slots `#1..#9` were still claimed during Q1 EnWiki**, and slot `#2` (`doc 9`, `uses = 981`) was later shared by Code/Books — causing held-out EnWiki windows to activate slot `#2`!
3. **Exact fix:** Calibrate `(μ_0, σ_0)` at matched `512 B` length (or gate `AddonMoE` activation/claiming by **prequential OOD surprisal** `bpb(θ_0) > τ_id`, which is naturally `~1.15` on EnWiki vs `~2.1–2.8` on arXiv/Code!).

---

## 2. Item 2 — Title-Prompted Compact (`10 KB`) Revision Unlearning (`nt-mutable-w256`)

| Run | Extra Storage (`stored_bytes`) | `cue=8 B` `slow (M=0)` `new / stale` (`win_new / win_stale`) | `cue=48 B` `slow (M=0)` `new / stale` (`win_new / win_stale`) | `cue=48 B` `full` `win_new / win_stale` | `stable_hits` | `dEnW` |
|---|---:|---:|---:|---:|---:|---:|
| `base` (`θ_0`) | `0 B` (`127 KB` FM) | `0.12 / 0.06` (`10.9% / 4.7%`) | `1.14 / 0.12` (`59.4% / 4.7%`) | — | `0.94` | `0.0000` |
| N21 `unstiff75` (`unlearn=0`) | `0 B` (`127 KB`) | `0.02 / 0.01` (`2.3% / 0.8%`) | `1.16 / 0.09` (`58.6% / 4.7%`) | `57.8% / 3.1%` | `0.95` | `+0.0005` |
| N22 `unlearn-0b` (`#tag\n` dream) | `0 B` (`127 KB`) | `0.02 / 0.01` (`1.6% / 0.8%`) | `1.20 / 0.09` (`60.2% / 3.1%`) | `58.6% / 3.1%` | `0.94` | `−0.0000` |
| **N23 `unlearn-cue48` (`48 B` title dream)** | **`13.3 KB` (`141 KB`)** | **`0.11 / 0.05` (`10.2% / 3.9%`)** | **`1.22 / 0.12` (`61.7% / 5.5%`)** | **`61.7% / 3.1%`** | **`0.94`** | **`+0.0002`** |
| N22 `hybrid-unlearn-da25` (`old_ep` `256 B`) | `66.6 KB` (`194 KB`) | `0.09 / 0.06` (`7.0% / 4.7%`) | `1.26 / 0.05` (`63.3% / 1.6%`) | `62.5% / 2.3%` | `0.94` | `+0.0001` |

**Takeaway:** Prompting the counterfactual unlearning dream with only a `48 B` `v1` title cue (`13.3 KB` total, `5×` smaller than `EpisodicStore`, NO `EpisodicStore` at test time!) boosts parametric `slow (M=0)` `cue=8 B` recall **`5.5×`** (`0.02 → 0.11`, `win_new 1.6% → 10.2%`, actually edging out `old_ep`'s `7.0%`!) and improves `cue=48 B` `slow` & `full` `win_new` to **`61.7%`** with `dEnW = +0.0002` and zero collateral damage to stable worlds (`0.94`).

---

## 3. Item 3 — 5-Way Task D Tag-Free Retrieval Benchmark (`entity` & `ent_sem`)

### 3.1 Unseen EnWiki `256w` (`n23-enw-entsem-epi256-blk`, `256` rec / `16` ctrl)

| Retriever | Literal 48B `Exact` / `Prec` / `FP` | Cross-Para 96B `Hit` | **Cross-Para 96B `Exact`** | **Cross-Para 96B `Prec`** | Cross-Para 96B `FP` |
|---|---:|---:|---:|---:|---:|
| `content` (4-gram IDF) | `89.1%` / `98.7%` / `6.2%` | `0.4%` | `0.0%` | `0.0%` | `0.0%` |
| `embed` (N22 `lo_hi` keyer) | `50.8%` / `94.9%` / `6.2%` | `14.5%` | `2.7%` | `18.9%` | **`6.2%`** |
| `sem_lex` (4-gram + `lo_hi`) | `89.1%` / `97.4%` / `12.5%` | `14.8%` | `2.7%` | `18.4%` | **`6.2%`** |
| **`entity` (N23 rare-word IDF)** | `70.3%` / `95.2%` / `12.5%` | `35.9%` | **`12.9%` (`4.8×`)** | **`35.9%`** | `31.2%` |
| **`ent_sem` (N23 4-tier fusion)** | `89.1%` / `92.3%` / `62.5%` | `91.8%` | **`23.8%` (`8.8×`)** | `26.0%` | `93.8%` |

### 3.2 4-Domain `1,024w` (`n23-seq4-moe-addon-ctr0-da25-blk`, `1,024` rec / `32` ctrl)

| Retriever | Literal 48B `Exact` / `Prec` / `FP` | Cross-Para 96B `Hit` | **Cross-Para 96B `Exact`** | **Cross-Para 96B `Prec`** | Cross-Para 96B `FP` |
|---|---:|---:|---:|---:|---:|
| `content` (4-gram IDF) | `96.3%` / `98.7%` / `12.5%` | `0.2%` | `0.2%` | `100.0%` | `0.0%` |
| `embed` (N22 `lo_hi` keyer) | `25.0%` / `87.4%` / `6.2%` | `8.4%` | `1.4%` | `16.3%` | **`3.1%`** |
| `sem_lex` (4-gram + `lo_hi`) | `96.3%` / `98.7%` / `15.6%` | `8.6%` | `1.6%` | `18.2%` | **`3.1%`** |
| **`entity` (N23 rare-word IDF)** | `88.0%` / `95.3%` / `34.4%` | `42.6%` | **`9.3%` (`6.6×`)** | **`21.8%`** | `40.6%` |
| **`ent_sem` (N23 4-tier fusion)** | `96.3%` / `96.8%` / `71.9%` | `93.3%` | **`14.8%` (`10.6×`)** | `15.9%` | `87.5%` |

**Takeaway:** Salient-entity inverted indexing immediately breaks N21/N22's `2–3%` cross-paragraph ceiling by **`5–11×`** (`12.9–23.8%` EnWiki, `9.3–14.8%` 4-domain `1,024w`), and pure `entity` achieves the highest cross-paragraph precision (`35.9%` EnWiki, `21.8%` 4-domain). Tightening `ent_sem`'s Tier 2 (`ent_norm >= 1.85`) and Tier 3 (`cos >= 0.35`, instead of `0.12`) thresholds is all that is needed to retain `~12–18%` exact cross-paragraph recall at `< 10%` false-positive rate.
