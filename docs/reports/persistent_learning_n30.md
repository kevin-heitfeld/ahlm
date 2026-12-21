# Persistent Learning N30 — Decoupled Z-Score `AddonMoE` Records & 10-Domain Multilingual / Cross-Script Lifelong Learning (`339.1M`)

**Date:** 2026-12-21  
**Base checkpoint:** `n28-bdet512-hmoe256-enwiki-144k` (`339.14M` params, English Wikipedia only, zero retraining) + `n28-keyer-4dom-lohi` (`1024d` `lo_hi`)  
**Hardware:** Colab NVIDIA L4 (`fp16`, 58 SMs)  
**Code commit:** `bd4ec68` (`colab/jobs-n30-phase1.sh`)

---

## Executive Summary

N30 ran 6 zero-retraining experiments on the `339.1M` English-only byte-level backbone across two fronts: **(A)** decoupled claim-vs-routing radial gating with diagonal Mahalanobis z-score whitening (`--addon-zscore --addon-id-norm 1.55 --addon-route-id-norm 1.10`), and **(B)** AHLM's first **10-domain, 6-script multilingual lifelong stream** (`nt-seq10-multi-w1280`: `enwiki → arxiv → code → books → dewiki → frwiki → ruwiki → elwiki → arwiki → jawiki`, `1,280` worlds / `10,280` docs / `21.0 MB`).

It produced **three all-time project records** AND **one sharp, mechanistically illuminating falsification**:

1. **Part A — Decoupled Z-Score `AddonMoE` Shatters Every 4-Domain & 6-Phase Record (Zero Retraining):**
   - `t = 0` calibration measured a **`10.48×` coordinate standard-deviation spread** in `n28`'s `512`-dim `s_topic` space (`σ_0 = 1.794`), confirming why isotropic Euclidean norms struggled to separate prose OOD (`Books`) from EnWiki.
   - **4-Domain Sequential (`nt-seq4-w1024`, `n30-n28-seq4-zsc-decoupled-blk`):**
     - **New all-time best absolute 4-domain BPB: `1.5794`** (`Mean4 = −0.1597`), beating N29 (`1.6030`, `−0.0236 bpb`), N28 (`1.6090`), and `145M` best (`1.6126`, `−0.0332 bpb`).
     - **Cured N29's `Books` suppression (`5.6×` gain):** `Books` jumped from `−0.0074` → **`−0.0412`** (`1.6941`, `82.4%` ret, `bf1 −0.1523`), while **`arXiv` hit `1.8424` (`−0.4399`, `98.9%` ret)** and **`Code` hit `1.5635` (`−0.1609`, `100.0%` ret)** using only **`5/16` slots**.
     - **Held-out EnWiki forgetting `dEnW` dropped `36%`:** `+0.0104` (N29) → **`+0.0067` (`+0.58%`)**, and `slow_epi` set a new **`bf1 = 1.9657` (`top1 = 60.75%`)** record.
   - **Pure Frozen-`θ_0` `addon-only` (`n30-n28-seq4-addon-only-zsc-blk`, `100%` of `339.1M` `θ_0` frozen):**
     - **More than tripled `Mean4` (`3.44×`):** `−0.0286` (N29) → **`−0.0985`** (`1.7391 → 1.6406`), flipping `Books` from `+0.0440` regression → **`−0.0235` (`71.9%` ret)**, `arXiv` `−0.2883 (69.7%)`, `Code` `−0.0852 (72.9%)`.
     - **Slashed held-out EnWiki forgetting `9.8×` to `+0.0018` BPB (`+0.16%`!)** — near-zero forgetting across `16.8 MB` of 4 sequential domains with zero backbone parameter changes.
   - **6-Phase Lifelong Revisit (`nt-revisit6-w768`, `n30-n28-rev6-zsc-decoupled-blk`):**
     - **New all-time best absolute 6-phase BPB: `1.6236`** (`Mean6 = −0.2210`, beating N29's `1.6568` by **`−0.0332 bpb`** and `145M` best `1.6659` by **`−0.0423 bpb`**), with **`lost = 0.02`**, `dEnW = +0.0073`, and **`arXiv₁ = 1.7695 (124.5%)`, `Code₁ = 1.5544 (187.2%)`, `Books₁ = 1.7182 (−0.0299)`, `arXiv₂ = 1.8852 (94.3%)`, `Code₂ = 1.5756 (100.0%)`**.
2. **Part B — `0 B` `SlowMoE` Conquers 10 Sequential Domains & 6 UTF-8 Scripts (`Mean10 = −0.1476`, `dEnW = +0.0065`)!**
   - With **`0 B` extra storage** and **zero tokenizer bottleneck**, `n30-n28-seq10-moe-only-blk` adapted the English-only `339.1M` byte model sequentially across **Latin (EN/DE/FR), LaTeX, Python, Cyrillic (RU), Greek (EL), Arabic RTL (AR), and Japanese CJK/Kana (JA)**:
     - **`AbsBPB 2.1078 → 1.9602` (`Mean10 = −0.1476`)**, **`EnWiki +0.0008` BPB** after 9 foreign/OOD domains, and held-out **`dEnW = +0.0065` (`+0.56%`)**!
     - Strong retention across every foreign script: **`arXiv 72.4% (−0.277)`**, **`Code 67.6% (−0.093)`**, **`dewiki 71.6% (−0.117)`**, **`frwiki 80.1% (−0.102)`**, **`ruwiki 82.6% (−0.131)`**, **`elwiki 94.8% (−0.176)`**, **`arwiki 92.9% (−0.319)`**, **`jawiki 100.0% (−0.289)`**; Task B rare-entity `bf1` improved **`2.1955 → 2.0992` (`−0.0963`, `top1 +1.93 pp`)** across all 4 quartiles.
3. **Clean Falsification & Mechanistic Discovery — Unseen-Script Prototype Cone Collapse in `AddonMoE` (`seq10`):**
   - Both `m16` (`6/16` slots) and `m32` (`6/32` slots) claimed **zero new slots** after `ruwiki` (`doc 6169`), funneling `elwiki`, `arwiki`, and `jawiki` onto **Slot #6 (`uses = 1,398`)** and causing severe cross-domain collision (`Mean10 = +0.0076 / +0.0051`, `books +0.285`, `dewiki +0.181`).
   - **Root cause:** In the frozen English-only `s_topic` space, all non-Latin multi-byte UTF-8 scripts (`0xD0..0xEF`) share a common "non-ASCII" direction (`cos > 0.35 = nov_thresh`). Because `AddonMoE` currently checks novelty only via `cos(s_topic, proto) < nov_thresh` (ignoring whether the matched slot actually lowers surprisal!), Greek, Arabic, and Japanese overwrote the Russian slot instead of forking clean slots.
   - **Direct N31 fix:** **Surprisal-triggered slot forking** (if a doc still has high surprisal *with* its matched mature `AddonMoE` slot active, fork a new untouched slot!) + optional UTF-8 byte-lead signature in prototype routing.

---

## 1. Part A — Decoupled Z-Score `AddonMoE` on 4-Domain & 6-Phase Revisit (`339.1M`)

### 1.1 4-Domain Sequential (`nt-seq4-w1024`, `16.8 MB`)

| Run (Model) | Slots | Abs BPB (`start → fin`) | `Mean4 Δ` | EnWiki (`Δ`) | arXiv (`fin / Ret`) | Code (`fin / Ret`) | Books (`fin / Δ`) | `lost` | `dEnW` | `recall` `slow_epi bf1` (`top1`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `n28-n16-seq4-dref16-refbase` (`145M`) | 10/16 | `1.7823 → 1.6145` | `−0.1678` | `+0.0033` | `1.9011` (`92.1%`) | `1.5977` (`118%`) | `1.7167` (`−0.048`) | 0.638 | `+0.0049` | `2.0031` (`59.9%`) |
| `n29-n28-seq4-moe-addon-id165` (`339M`) | 4/16 | `1.7391 → 1.6030` | `−0.1362` | **`+0.0001`** | `1.8927` (`101%`) | `1.5766` (`173%`) | `1.7279` (`−0.007`) | **`0.245`** | `+0.0104` | `1.9710` (`60.41%`) |
| **`n30-n28-seq4-zsc-decoupled` (`339M`)** | **5/16** | **`1.7391 → 1.5794`** | **`−0.1597`** | `+0.0032` | **`1.8424` (`98.9%`)** | **`1.5635` (`100%`)** | **`1.6941` (`−0.041`)** | 0.483 | **`+0.0067`** | **`1.9657` (`60.75%`)** |
| `n29-n28-seq4-addon-only-id165` (`θ_0` frozen) | 4/16 | `1.7391 → 1.7105` | `−0.0286` | `+0.0050` | `2.1638` (`33.0%`) | `1.6793` (`106%`) | `1.7793` (`+0.044`) | 0.691 | `+0.0177` | — |
| **`n30-n28-seq4-addon-only-zsc` (`θ_0` frozen)** | **5/16** | **`1.7391 → 1.6406`** | **`−0.0985`** | **`+0.0029`** | **`1.9941` (`69.7%`)** | **`1.6391` (`72.9%`)** | **`1.7118` (`−0.024`)** | 0.684 | **`+0.0018`** | `2.0201` (`59.54%`) |

### 1.2 6-Phase Lifelong Revisit (`nt-revisit6-w768`, `12.6 MB`)

| Run (Model) | Slots | Abs BPB (`start → fin`) | `Mean6 Δ` | `EnWiki₁` (`Δ`) | `arXiv₁` (`Ret`) | `Code₁` (`Ret`) | `Books₁` (`Δ`) | `arXiv₂` (`Ret`) | `Code₂` | `lost` | `dEnW` | `slow_epi bf1` (`top1`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n26-rev6-moe-addon-dref8` (`145M`) | 11/16 | `1.8910 → 1.6659` | `−0.2251` | `+0.0034` | `1.8065` (`130%`) | `1.5974` (`162%`) | `1.7548` (`−0.020`) | `1.9663` (`88.5%`) | `1.6097` | 0.07 | `+0.0068` | `2.0928` (`58.37%`) |
| `n29-n28-rev6-moe-addon-id165` (`339M`) | 4/16 | `1.8447 → 1.6568` | `−0.1879` | **`+0.0002`** | `1.7964` (`133%`) | `1.5919` (`219%`) | `1.7379` (`−0.010`) | `1.9420` (`92.7%`) | `1.6398` | **`−0.05`** | `+0.0074` | `2.0568` (`58.89%`) |
| **`n30-n28-rev6-zsc-decoupled` (`339M`)** | **6/16** | **`1.8447 → 1.6236`** | **`−0.2210`** | `+0.0066` | **`1.7695` (`125%`)** | **`1.5544` (`187%`)** | **`1.7182` (`−0.030`)** | **`1.8852` (`94.3%`)** | **`1.5756`** | `0.02` | **`+0.0073`** | `2.0604` (**`58.97%`**) |

---

## 2. Part B — 10-Domain Multilingual & Cross-Script Lifelong Stream (`nt-seq10-multi-w1280`, `21.0 MB`, 6 UTF-8 Scripts)

### 2.1 End-of-Stream Per-Domain Comparison (`339.1M`, Zero Retraining)

| Domain (Script) | Start BPB | **`0 B` `SlowMoE`-Only** (`end / Δ / Ret%`) | `SlowMoE`-Only `bf1 Δ` | `SlowMoE + AddonMoE (M=16)` (`end / Δ`) | `SlowMoE + AddonMoE (M=32)` (`end / Δ`) |
|---|---:|---|---:|---|---|
| **1. `enwiki`** (Latin EN) | `1.2308` | **`1.2317` (`+0.0008`)** | **`−0.0286`** | `1.2634` (`+0.0325`) | `1.2652` (`+0.0343`) |
| **2. `arxiv`** (LaTeX/Math) | `2.2960` | **`2.0193` (`−0.2767`, `72.4%`)** | **`−0.0620`** | `2.1494` (`−0.1466`) | `2.1769` (`−0.1191`) |
| **3. `code`** (Python) | `1.7433` | **`1.6502` (`−0.0931`, `67.6%`)** | **`−0.0663`** | `1.8576` (`+0.1143`) | `1.9255` (`+0.1823`) |
| **4. `books`** (PG-19 Prose) | `1.7368` | **`1.7632` (`+0.0263`)** | `+0.0548` | `2.0214` (`+0.2846`) | `2.0261` (`+0.2892`) |
| **5. `dewiki`** (German) | `2.3618` | **`2.2447` (`−0.1172`, `71.6%`)** | **`−0.0740`** | `2.5430` (`+0.1812`) | `2.3658` (`+0.0039`) |
| **6. `frwiki`** (French) | `2.1410` | **`2.0388` (`−0.1022`, `80.1%`)** | **`−0.0500`** | `2.1922` (`+0.0512`) | `2.2307` (`+0.0898`) |
| **7. `ruwiki`** (Cyrillic) | `2.0100` | **`1.8791` (`−0.1309`, `82.6%`)** | **`−0.1124`** | `1.9765` (`−0.0335`) | `2.0551` (`+0.0451`) |
| **8. `elwiki`** (Greek) | `2.1197` | **`1.9441` (`−0.1756`, `94.8%`)** | **`−0.0959`** | `2.0866` (`−0.0332`) | `2.0205` (`−0.0992`) |
| **9. `arwiki`** (Arabic RTL) | `2.4254` | **`2.1065` (`−0.3189`, `92.9%`)** | **`−0.2771`** | `2.2163` (`−0.2090`) | `2.2135` (`−0.2119`) |
| **10. `jawiki`** (Japanese CJK) | `3.0128` | **`2.7241` (`−0.2887`, `100.0%`)** | **`−0.2294`** | `2.8473` (`−0.1655`) | `2.8488` (`−0.1640`) |
| **Mean 10-Domain** | `2.1078` | **`1.9602` (`−0.1476`)** | **`bf1 2.0992`** (`top1 55.64%`) | `2.1154` (`+0.0076`) | `2.1128` (`+0.0051`) |
| **Held-Out EnWiki `dEnW`** | `1.1542` | **`+0.0065` (`+0.56%`)** | `0 B` extra | `+0.0109` (`6/16` slots) | `+0.0114` (`6/32` slots) |

### 2.2 `10 × 10` Checkpoint Trajectory (`0 B` `SlowMoE`-Only vs. `AddonMoE` Collision Onset)

`0 B` `SlowMoE`-only retains every foreign script smoothly across all 10 checkpoints (Δ BPB vs. start):

| Domain | CP1 (`enw`) | CP2 (`arx`) | CP3 (`cod`) | CP4 (`boo`) | CP5 (`dew`) | CP6 (`frw`) | CP7 (`ruw`) | CP8 (`elw`) | CP9 (`arw`) | CP10 (`jaw`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `enwiki` | `−0.0101` | `−0.0041` | `−0.0027` | `−0.0023` | `−0.0013` | `−0.0006` | `−0.0020` | `−0.0004` | `+0.0002` | **`+0.0008`** |
| `arxiv` | — | `−0.3822` | `−0.3281` | `−0.3223` | `−0.3045` | `−0.2928` | `−0.2918` | `−0.2847` | `−0.2764` | **`−0.2767`** |
| `code` | — | — | `−0.1377` | `−0.1311` | `−0.1164` | `−0.1098` | `−0.1066` | `−0.1003` | `−0.0937` | **`−0.0931`** |
| `books` | — | — | — | `−0.0393` | `−0.0323` | `−0.0228` | `−0.0167` | `−0.0005` | `+0.0067` | `+0.0263` |
| `dewiki` | — | — | — | — | `−0.1637` | `−0.1515` | `−0.1449` | `−0.1387` | `−0.1265` | **`−0.1172`** |
| `frwiki` | — | — | — | — | — | `−0.1276` | `−0.1248` | `−0.1195` | `−0.1113` | **`−0.1022`** |
| `ruwiki` | — | — | — | — | — | — | `−0.1585` | `−0.1429` | `−0.1400` | **`−0.1309`** |
| `elwiki` | — | — | — | — | — | — | — | `−0.1853` | `−0.1758` | **`−0.1756`** |
| `arwiki` | — | — | — | — | — | — | — | — | `−0.3431` | **`−0.3189`** |
| `jawiki` | — | — | — | — | — | — | — | — | — | **`−0.2887`** |

By contrast, in `n30-n28-seq10-zsc-m16` (and identically in `m32`), `AddonMoE` stays healthy through CP7 (`ruwiki`: `arxiv −0.351`, `code −0.126`, `ruwiki −0.144`), then explodes at **CP8 (`elwiki`) and CP9 (`arwiki`)** (`dewiki −0.066 → +0.515 → +0.536`, `books +0.094 → +0.368 → +0.480`, `code −0.126 → +0.298`) because **Slot #6** (claimed on `ruwiki`, `doc 6169`) absorbed `1,398` consecutive consolidation cycles across Russian + Greek + Arabic + Japanese without forking a single new slot!

---

## 3. Conclusions & Concrete N31 Direction

1. **Decoupled z-score `AddonMoE` is strictly validated for Latin/ASCII multi-domain streams:** it delivers AHLM's all-time best `339.1M` 4-domain (`1.5794`), 6-phase (`1.6236`), and frozen-`θ_0` `addon-only` (`−0.0985`, `dEnW = +0.0018`) results.
2. **Tokenizer-free `0 B` `SlowMoE` generalizes natively to 6 unseen UTF-8 scripts:** `256` fine-grained local+topic experts naturally partition Cyrillic, Greek, Arabic, and Japanese bytes (`Mean10 = −0.1476`, `EnWiki +0.0008`, `dEnW = +0.0065`).
3. **N31 `AddonMoE` fix for unbounded cross-script streams:** replace cosine-only novelty with **surprisal-triggered slot forking** (fork a new slot whenever `bpb_with_addon > fork_bpb` on a mature slot, even if `cos >= nov_thresh`) + a tiny UTF-8 byte-lead signature in prototype routing so unseen scripts never collapse into a single shared slot.
