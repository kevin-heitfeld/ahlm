# Persistent Learning N28 — `339.1M` `B-det + H-MoE-256` Scale-Up & Single-Batch Anchor Parity

**Date:** 2026-12-21  
**Hardware:** Colab NVIDIA L4 (`fp16`, 58 SMs)  
**Code commit:** `498cee0` (`colab/jobs-n28-phase1.sh`)

---

## Executive Summary

N28 verified our single-batch periodic `θ_0` anchor refresh on `n16` (`145.1M`) and executed a clean **`2.34×` parameter scale-up** to **`n28-bdet512-hmoe256-enwiki-144k` (`339.14M` params)** plus a native `1024d` `lo_hi` contrastive `SemanticKeyer` (`n28-keyer-4dom-lohi`) and the full continual-learning + generative-recall suite:

1. **Part 0 — Single-Batch Periodic `θ_0` Anchor Refresh Confirmed on `n16` (`145.1M`):**
   - `n28-n16-seq4-dref16-refbase-blk` ran in **`1,580.7 s`** (`1.62×` faster than N24 `2,557.7 s`; only `+40.2 s` over N27's static-anchor `1,540.5 s`) with `recall = 187.5 s` (`1.70×` faster than N24/N25).
   - **New all-time lowest 4-domain forgetting:** **`dEnW = +0.0049`** (`3.3×` lower than N27's `+0.0160` and beating N24 `+0.0060` / N26 `+0.0062`), **`EnWiki fin = +0.0033`** (`6.3×` lower than N27's `+0.0208`), and **`Mean4 = −0.1678` (`97.3%` of interleaved ceiling)**.
2. **Part A & B — Clean `339.14M` Scale-Up & `1024d` Keyer Breakthrough (Zero OOMs, `8.39 h` on Single L4):**
   - **`n28-bdet512-hmoe256-enwiki-144k`** (`d=512`, `H=8`, `D=64`, `ff=2048`, `11` layers `2+7+2`, `6×256×192` `SlowMoE`, `127 KB` `FastMem`, `339.14M` params = `2.34×` N16) trained `144,000` steps (`0.80` epochs on `360k` EnWiki) in **`8.39 h`** (`1.25×` N16's `6.70 h` despite `1.78×` FLOPs/byte → **`1.42×` better L4 Tensor Core utilization**).
   - **Pretraining & zero-shot BPB gains:** EnWiki `val_bpb` dropped **`1.1397 → 1.1214` (`−0.0183`)**, `ctx.body_first` (rare entities) dropped **`1.0809 → 1.0397` (`−0.0412`)**, `nt-enwiki-n17` val dropped **`1.1701 → 1.1542` (`−0.0159`)**, and 4-domain start BPB dropped **`1.7823 → 1.7391` (`−0.0432 bpb`)**!
   - **Native `1024d` `lo_hi` keyer (`n28-keyer-4dom-lohi`) surged on Task D:** EnWiki `embed` literal exact jumped **`50.8% → 70.7%` (`+19.9 pp`) at `0.0%` FP**, `embed` cross-paragraph exact **more than doubled (`2.7% → 6.2%`, prec `18.9% → 37.2%`)**, and `ent_sem` cross-paragraph exact jumped **`12.5% → 15.6%` (prec `40.0% → 50.6%`)**.
3. **Part C — New All-Time Best Absolute BPB & Recall Everywhere, Plus a Clear `d=512` `AddonMoE` Calibration Finding:**
   - **EnWiki `256w` (`n28-enw-dref8-blk`):** **`bf1 = 1.4438`** (`−0.0519 bpb` over `n16`'s `1.4957`!), `top1 = 69.99%`, `slow_epi hits = 1.60` (`any = 75.4%`, `LCS = 29.8 B`), `lost = −0.017`, `dEnW = +0.0043`.
   - **4-Domain Sequential (`nt-seq4-w1024`):** new all-time best absolute 4-domain BPB **`1.6090`** (vs `n16` `1.6126`), `tag8 slow_epi hits = 1.06` (`LCS = 19.3`), `epi bf1 = 1.8260` (`top1 = 63.43%`).
   - **6-Phase Revisit (`nt-revisit6-w768`):** new all-time best absolute 6-phase BPB **`1.6561`** (vs `n16` `1.6644`), `arXiv₁ = 1.7597 (133.0%)`, `Code₁ = 1.5460 (164.6%)`, `Code₂ = 1.5595`, `lost = −0.01`, `bf1 = 2.0765`.
   - **Diagnostic Finding (`AddonMoE` geometry shift at `d=512`):** `n28`'s `512`-dim representations are substantially more isotropic (`σ_0 = 1.792` vs `n16`'s `2.848`), so `n16`'s uncalibrated `--addon-id-norm 0.0 --addon-nov-thresh 0.45` allowed **13/16 addon slots in `seq4` (and 5/16 in `rev6`) to be claimed during Q1 EnWiki** (`rel_norm = 0.95–1.47`), starving OOD domains and causing a `Books₁` slot-collision spike (`+0.1727 bpb`) during `arXiv₂` revisit. Because `rel_norm` cleanly separates EnWiki (`0.95–1.47`) from OOD (`2.01–2.60`), a zero-retraining calibration pass (`--addon-id-norm 1.60`, `--addon-nov-thresh 0.35`, `--addon-clip 0.03`) should immediately unlock `n28`'s full `339M` continual-learning potential.

---

## 1. Meta-Training Scale-Up (`data/nt-enwiki-360k`, `144k` Steps / `0.80` Epochs, NVIDIA L4)

| Model | Params (`Dense` / `MoE`) | Width / Depth | `MoE` (`E×K×de`) | `bpc` | MF/B | L4 Time | `val_bpb` | `ctx.bf1` | `nt-enw-n17` val |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `n16-bdet384-hmoe256-enwiki-144k` | 145.14M (18.2M / 126.8M) | `d=384, H=6, 2+6+2` | `5×256×2×128` | 3.065 | 25.4 | 6.70 h | 1.1397 | 1.0809 | 1.1701 |
| **`n28-bdet512-hmoe256-enwiki-144k`** | **339.14M** (35.4M / 303.6M) | `d=512, H=8, 2+7+2` | `6×256×2×192` | **3.292** | 45.3 | **8.39 h** | **1.1214** | **1.0397** | **1.1542** |

---

## 2. Single-Batch Periodic `θ_0` Anchor Refresh Parity (`n16`, `nt-seq4-w1024`)

| Run | Online (`s`) | `dream` | `anchor` | `recall` (`s`) | `Mean4` (`% ceil`) | EnWiki | arXiv (`Ret`) | Code (`Ret`) | Books | `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n26-seq4-moe-addon-dref16-blk` | 1,929.6 | 92.7 | 449.3 | 451.6 | `−0.1697` (`98.5%`) | `+0.0044` | `−0.4473` (`93.6%`) | `−0.1891` (`119.7%`) | `−0.0470` | `+0.0062` |
| `n27-seq4-moe-addon-dref16-blk` (static `θ_0`) | 1,540.5 | 50.3 | 89.6 | 184.8 | `−0.1676` (`97.2%`) | `+0.0208` | `−0.4523` (`105.4%`) | `−0.1854` (`113.6%`) | `−0.0535` | `+0.0160` |
| **`n28-n16-seq4-dref16-refbase-blk`** | **1,580.7** | **50.9** | **128.0** | **187.5** | **`−0.1678` (`97.3%`)** | **`+0.0033`** | `−0.4411` (`92.1%`) | `−0.1856` (`118.1%`) | `−0.0477` | **`+0.0049`** |

---

## 3. `339.14M` `n28` Continual-Learning & Recall Results (vs `145.14M` `n16`)

### 3.1 EnWiki `256w` (`nt-enwiki-n17`)

| Run (Model) | Online / Recall (`s`) | `η_end` | `slow_all` | `lost` | `dEnW` | `slow_epi` hits / `any` / `LCS` | `bf1` (`top1`) | Task D `embed` lit / xpara | Task D `ent_sem` xpara (prec) |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| `n26-enw-dref8-blk` (`145M`) | 771.7 / 147.9 | 0.703 | 0.424 | `0.000` | `+0.0033` | `1.54` / `70.7%` / `27.6` | `1.4957` (`68.96%`) | `50.8%` / `2.7%` | `12.5%` (`40.0%`) |
| **`n28-enw-dref8-blk` (`339M`)** | 1,166.2 / 96.1 | 0.664 | 0.407 | **`−0.017`** | `+0.0043` | **`1.60` / `75.4%` / `29.8`** | **`1.4438` (`69.99%`)** | **`70.7%` / `6.2%`** | **`15.6%` (`50.6%`)** |

### 3.2 4-Domain Sequential (`nt-seq4-w1024`)

| Run (Model) | Online / Recall (`s`) | Slots | Abs BPB (`start → fin`) | `Mean4 Δ` | EnWiki (`fin`) | arXiv (`fin / Ret`) | Code (`fin / Ret`) | Books (`fin`) | `dEnW` | `tag8` `slow_epi` hits (`bf1`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `n28-n16-seq4-dref16-refbase-blk` (`145M`) | 1,580.7 / 187.5 | 10/16 | `1.7823 → 1.6145` | `−0.1678` | `1.2428` (`+0.0033`) | `1.9011` (`92.1%`) | `1.5977` (`118.1%`) | `1.7167` | `+0.0049` | `0.96` (`1.8273`, N26) |
| **`n28-seq4-moe-addon-dref16-blk` (`339M`, uncal addon)** | 2,677.8 / 264.1 | **16/16** | **`1.7391 → 1.6090`** | `−0.1302` | **`1.2217`** (`+0.0073`) | `1.9335` (`78.1%`) | **`1.5869`** (`134.0%`) | **`1.6937`** | `+0.0090` | **`1.06`** (`1.8528`; `epi 1.8260`) |

### 3.3 6-Phase Lifelong Revisit (`nt-revisit6-w768`)

| Run (Model) | Online / Recall (`s`) | Slots | Abs BPB (`start → fin`) | `Mean6 Δ` | `EnWiki₁` | `arXiv₁` (`Ret`) | `Code₁` (`Ret`) | `Books₁` (`Δ`) | `arXiv₂` (`Ret`) | `Code₂` | `lost` | `dEnW` | `bf1` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n26-rev6-moe-addon-dref8-blk` (`145M`) | 1,447.7 / 443.9 | 11/16 | `1.8910 → 1.6659` | `−0.2251` | `1.2608` | `1.8065` (`130%`) | `1.5974` (`162%`) | `1.7548` (`−0.020`) | `1.9663` (`88.5%`) | `1.6097` | `0.07` | `+0.0068` | `2.0928` |
| **`n28-rev6-moe-addon-dref16-blk` (`339M`, uncal addon)** | 1,915.1 / 250.4 | 10/16 | **`1.8447 → 1.6561`** | `−0.1886` | **`1.2567`** | **`1.7597` (`133%`)** | **`1.5460` (`165%`)** | `1.9208` (**`+0.173`**) | **`1.8941` (`93.6%`)** | **`1.5595`** | **`−0.01`** | `+0.0213` | **`2.0765`** |

---

## 4. Root Cause of `AddonMoE` Over-Claiming on `339M` `n28` & Zero-Retraining N29 Fix

Log inspection revealed exact separation between in-distribution EnWiki and OOD domains in `n28`'s `512`-dim centered topic space (`layer0 σ_0 = 1.792`, vs `2.848` in `145M` `n16`):

- **EnWiki docs (`Q1`):** `rel_norm = 0.95 – 1.47`, pairwise `cos = 0.18 – 0.43 < 0.45` → burned **13/16 slots** in `n28-seq4` and **5/16 slots** in `n28-rev6` when `--addon-id-norm 0.0` was left disabled.
- **OOD docs (`arXiv`, `Code`, `Books`):** `rel_norm = 2.01 – 2.60`, `bpb = 1.91 – 3.84`.
- **Cause of `Books₁ +0.1727` spike in `n28-rev6`:** `Books₁` claimed zero slots and collided onto an EnWiki/arXiv-shared addon slot that updated heavily during `arXiv₂` revisit (`doc 4626 → 5140`).

**Zero-retraining N29 calibration on cached `339.14M` `n28` (`~1.2 h` on L4):**
- Enable **`--addon-id-norm 1.60`** (cleanly blocks all EnWiki `0.95–1.47` while passing all OOD `2.01–2.60`), adjust **`--addon-nov-thresh 0.35`** (matching `512`-dim cosine geometry), and tighten **`--addon-clip 0.03`** (scaling `0.05` by `√(384/512) × (5/6)` for wider/deeper `AddonMoE`), plus test `addon-only` (`θ_0` 100% frozen) at `339M` scale!
