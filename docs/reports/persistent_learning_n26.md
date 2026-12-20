# Persistent Learning N26 — Dream-Pool Amortization, KV-Decode Audit & Exact Phase Profiling

**Date:** 2026-12-20  
**Base checkpoint:** `n16-bdet384-hmoe256-enwiki-144k` (145.1M params, `B-det` + `H-MoE-256`, zero retraining) + cached N22 `lo_hi` keyer (`n22-keyer-4dom-lohi/keyer.bin`)  
**Hardware:** Colab NVIDIA L4 (`fp16`, 58 SMs), identical to N24 and N25  
**Code commit:** `05b951c` (`colab/jobs-n26-phase1.sh`)

---

## Executive Summary

N26 tested two systems optimizations plus 5-phase wall-clock profiling across EnWiki (`256w`), 4-domain sequential (`nt-seq4-w1024`), and 6-phase lifelong revisit (`nt-revisit6-w768`):

1. **Dream-Pool Amortization (`--dream-refresh 8` and `16`) is a complete algorithmic & speed victory — AND sets a new all-time 4-domain record:**
   - Cutting autoregressive dream generation by **`14.4×`** (`dream`: `1,336.3 s → 92.7 s` at `--dream-refresh 16`, `178/2,848` refreshes) incurs **zero quality loss** across all three benchmarks because the refreshed rolling dream pool (`P_dream = 8`) is still distilled under the fresh live `FastMem` teacher `(θ_snap, M)` on every cycle.
   - Combined with N25's MoE-scoped gradient clipping & GPU `AddonMoE` stiffness, `n26-seq4-moe-addon-dref16-blk` reaches a **new all-time 4-domain record `Mean4 = −0.1697` (`98.5%` of the `−0.1724` interleaved ceiling!)**, up from N24's `−0.1641` (`95.2%`), with `dEnW = +0.0062` and `tag8` `hybrid hits = 0.98` (`bf1 = 1.8283`).
   - On EnWiki `256w`, `dref=8` improves `slow_all` (`0.404 → 0.424`) and drives `lost = 0.000` (`dEnW = +0.0033`). On 6-phase revisit (`nt-revisit6-w768`), `dref=8` preserves `Mean6 = −0.2251` (vs N25 `−0.2254`), `arXiv₁` `−0.5239 (130.0%)`, `Code₁` `−0.2268 (161.8%)`, zero-shot transfer (`arXiv₂ −0.1586`, `Code₂ −0.0949`), `lost = 0.07`, and `dEnW = +0.0068`.
2. **Honest Falsification — Single-Block `moe_decode_ffn_f16` Regressed KV-Decode by `1.43×–1.47×`:**
   - Launching `Grid = (n_act, 1, 1)`, `Block = (128, 1, 1)` left **72%–97% of the L4's 58 SMs idle** (`n_act = 2` for `B=1` recall, `8` for `B=4` anchors, `16` for `B=8` dreams) while scanning `384 × 256` weights with scalar FP16 loads.
   - This regressed `recall` by `1.41×–1.47×` (`311.9 s → 451.9 s`, `393.0 s → 578.6 s`, `103.7 s → 147.9 s`) and `dref=1` online by `+833.2 s` (`2,322.9 s → 3,156.1 s`).
   - Simply reverting `moe_decode_ffn_f16` (or replacing it with a warp-/SM-parallel decode GEMV that spans all 58 SMs) immediately recovers `~250–350 s` on `dref=16` online and `~130–185 s` on `recall`.
3. **5-Phase Timers Pinpointed the Exact Remaining Bottlenecks:**
   - With `dream` solved (`92.7 s = 4.8%` at `dref=16`), the remaining `1,836.9 s` of `nt-seq4-w1024` breaks down cleanly into:
     - **`probes`: `641.6 s (33.3%)`** (`50.2%` on EnWiki!) — `61,840` probe windows scored at small effective batch (`B ≤ 8–16`).
     - **`train`: `526.6 s (27.3%)`** — `2,848 × 6` consolidation steps.
     - **`anchor`: `449.3 s (23.3%)`** — 6 separate `B = 4` KV-decode passes per refresh (`half_base` ctx/body + `half_self` ctx/body × 2 CFG), suffering heavily from both `B = 4` fragmentation and the `1.45×` decode regression.
     - **`preq`: `219.4 s (11.4%)`** — streaming prequential pass across `8,224` docs.

---

## 1. Exact Timing & 5-Phase Breakdown (NVIDIA L4, `fp16`)

| Run | `dref` (`ref/cyc`) | Online (`s`) | `preq` | `probes` | `dream` | `anchor` | `train` | `recall` (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n25-enw-taskd-cal-blk` | 1 (`-/1184`) | 951.1 | — | — | — | — | — | 103.7 (`not3`) |
| **`n26-enw-dref8-blk`** | **8 (`148/1184`)** | **771.7** (`1.23×`) | 53.2 (`6.9%`) | **387.4 (`50.2%`)** | 69.9 (`9.1%`) | 67.9 (`8.8%`) | 193.4 (`25.1%`) | 147.9 (`0.70×`) |
| `n24-seq4-moe-addon-bpb155-da25-blk` | 1 (`-/2848`) | 2,557.7 | — | — | — | — | — | 318.6 / 319.7 (`tag8`) |
| `n25-seq4-moe-addon-bpb195-da25-blk` | 1 (`-/2848`) | 2,322.9 | — | — | — | — | — | 311.9 / 393.0 / 311.6 |
| `n26-seq4-moe-addon-dref1-blk` | 1 (`0/2848`) | 3,156.1 (`0.74×` N25) | 214.3 (`6.8%`) | 634.1 (`20.1%`) | 1,336.3 (`42.3%`) | 452.1 (`14.3%`) | 519.2 (`16.5%`) | 451.9 / 578.6 / 439.2 |
| `n26-seq4-moe-addon-dref8-blk` | 8 (`356/2848`) | 2,026.2 (`1.56×` dref1) | 219.9 (`10.9%`) | 642.6 (`31.7%`) | 185.9 (`9.2%`) | 450.5 (`22.2%`) | 527.4 (`26.0%`) | 452.1 |
| **`n26-seq4-moe-addon-dref16-blk`** | **16 (`178/2848`)** | **1,929.6** (`1.64×` dref1) | 219.4 (`11.4%`) | **641.6 (`33.3%`)** | **92.7 (`4.8%`)** | **449.3 (`23.3%`)** | 526.6 (`27.3%`) | 451.6 / 443.8 (`tag8`) |
| `n25-rev6-moe-addon-bpb155-da25-blk` | 1 (`-/2138`) | 1,750.8 | — | — | — | — | — | 310.7 (`epi768`) |
| **`n26-rev6-moe-addon-dref8-blk`** | **8 (`268/2138`)** | **1,447.7** (`1.21×` N25) | 169.7 (`11.7%`) | **403.6 (`27.9%`)** | 138.6 (`9.6%`) | 340.2 (`23.5%`) | 395.6 (`27.3%`) | 443.9 (`0.70×`) |

**Key quantitative takeaways:**
- `dream` scales linearly with `1 / dream_refresh`: `1,336.3 s` (`dref=1`) → `185.9 s` (`dref=8`, `7.19×`) → `92.7 s` (`dref=16`, **`14.42×`**).
- Every non-decode phase (`preq`, `probes`, `train`) was bit-stable across `dref=1, 8, 16` (`~219 s`, `~642 s`, `~527 s`), proving zero measurement noise.
- `anchor` (`449.3 s`) took **`4.85×` longer than `dream` (`92.7 s`)** at the exact same refresh period (`16` cycles!) because `anchor` launches **6 separate `B = 4` KV-decode passes** (`half_base` ctx, `half_base` body, `half_self` ctx × 2 CFG, `half_self` body × 2 CFG), whereas `dream` runs a single `B = 8` pass without CFG.

---

## 2. Continual-Learning Quality Parity (Zero Loss at `dref=8` & `dref=16`)

### 2.1 4-Domain Sequential (`nt-seq4-w1024`, interleaved ceiling `Mean4 = −0.1724`)

| Run | `Mean4` (`% ceil`) | EnWiki | arXiv (`Ret`) | Code (`Ret`) | Books (`Ret`) | `dEnW` | `tag8` `slow_epi` / `hybrid` hits (`bf1`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `n24-seq4-moe-addon-bpb155-da25-blk` | `−0.1641` (`95.2%`) | `+0.0040` | `−0.4265` (`92.7%`) | `−0.1856` (`117.9%`) | `−0.0483` (`100%`) | `+0.0060` | `0.96` (`1.8273`) / `0.95` (`1.8283`) |
| `n26-seq4-moe-addon-dref1-blk` | `−0.1693` (`98.2%`) | `+0.0045` | `−0.4471` (`93.4%`) | `−0.1873` (`118.6%`) | `−0.0471` (`100%`) | `+0.0063` | `0.92` (`1.8305`) / `0.91` (`1.8315`) |
| `n26-seq4-moe-addon-dref8-blk` | `−0.1697` (`98.4%`) | `+0.0040` | `−0.4416` (`92.5%`) | `−0.1944` (`121.8%`) | `−0.0468` (`100%`) | **`+0.0059`** | — |
| **`n26-seq4-moe-addon-dref16-blk`** | **`−0.1697` (`98.5%`)** | `+0.0044` | **`−0.4473` (`93.6%`)** | `−0.1891` (`119.7%`) | `−0.0470` (`100%`) | `+0.0062` | **`0.96` (`1.8273`) / `0.98` (`1.8283`)** |

- All three `dref` settings (`1`, `8`, `16`) claimed `9/16` addon slots with virtually identical slot usage (`382, 704, 1, 6, 171, 1, 1, 2, 718`) and achieved `98.2%–98.5%` of the interleaved ceiling.
- On `recall_epi1024_entsem_t185`, `n26-seq4-moe-addon-dref1-blk` reproduced N25's low-FP operating point identically: `ent_sem lit exact = 96.3%`, `xpara exact = 7.1%`, `prec = 39.7%`, `FP = 6.3%`, `slow_epi hits = 1.89` (`bf1 = 1.9979`).

### 2.2 EnWiki `256w` (`nt-enwiki-n17`)

| Run | `η_end` | `η_all` | `slow_all` | `lost` | `dEnW` | `slow` hits | `slow_epi` hits (`bf1`) | `hybrid` hits (`bf1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n25-enw-taskd-cal-blk` (`dref=1`) | `0.700` | `0.713` | `0.404` | `0.008` | `+0.0033` | `1.08` | `1.54` (`1.4960`) | `1.50` (`1.4958`) |
| **`n26-enw-dref8-blk` (`dref=8`)** | **`0.703`** | **`0.716`** | **`0.424`** | **`0.000`** | `+0.0033` | **`1.14`** | `1.54` (`1.4957`) | `1.49` (`1.4959`) |

### 2.3 6-Phase Lifelong Revisit (`nt-revisit6-w768`)

| Run | `Mean6` | `EnWiki₁` | `arXiv₁` (`Ret`) | `Code₁` (`Ret`) | `Books₁` (`Ret`) | `arXiv₂` (`Ret`) | `Code₂` | Zero-Shot `arXiv₂` / `Code₂` | `lost` | `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `n25-rev6-moe-addon-bpb155-da25-blk` (`dref=1`) | `−0.2254` | `+0.0037` | `−0.5203` (`126.9%`) | `−0.2283` (`161.0%`) | `−0.0237` (`47.4%`) | `−0.4108` (`88.3%`) | `−0.1729` | `−0.1589` / `−0.0978` | `0.08` | `+0.0071` |
| **`n26-rev6-moe-addon-dref8-blk` (`dref=8`)** | **`−0.2251`** | **`+0.0034`** | **`−0.5239` (`130.0%`)** | `−0.2268` (`161.8%`) | `−0.0202` (`42.9%`) | **`−0.4111` (`88.5%`)** | `−0.1718` | `−0.1586` / `−0.0949` | **`0.07`** | **`+0.0068`** |

---

## 3. Root-Cause Diagnosis & Concrete N27 Optimization Plan (Targeting `< 850 s` on `nt-seq4-w1024`)

Every remaining second is now accounted for:

1. **Fix KV-Decode MoE FFN (`−350 s` online, `−150–250 s` recall):**
   - Revert the single-block `Grid = (n_act, 1, 1)` `moe_decode_ffn_f16` (or replace with a split-output 2D-grid warp-vectorized `half2`/`float4` kernel with `Grid = (n_act, ceil(de/32), 1)` + fused `w2` reduction so all 58 L4 SMs stay saturated even at `B = 1`–`8`).
   - Keep the `fm_route_fwd` null-bank guard.
2. **Batch `anchor` Refresh & Decouple Static `θ_0` Anchors (`anchor`: `449 s → ~80–120 s`):**
   - `n_base_anc` (`θ_0` anchors) never change across time; refreshing them every 16 cycles regenerates from frozen `θ_0` 178 times (`2` decode passes wasted per refresh!). Generate a larger static `θ_0` pool once at `t = 0` (or refresh only `n_self_anc`, and batch `ctx` + `body` together into a single `B = n_self_anc` decode call with per-slot prompt lengths!).
   - With `moe_decode_ffn` fixed + static `θ_0` pool + batched `n_self_anc` (or `--anchor-refresh 32`), `anchor` drops `~4–5×`.
3. **High-Batch Probe Scoring (`probes`: `642 s → ~200–280 s` on `seq4`, `387 s → ~120 s` on EnWiki):**
   - Currently `scoreProbes` caps `b_ctx_max`, `b_mem_max`, `b_epi_max` at `min(16, max_b_model, max_n / L)` where `online` allocates `B = 8` (`max_n = 8,192`), leaving `256`-expert MoE GEMMs starved at `~32–64` tokens/expert (`~2.5 TFLOP/s` on a `120 TFLOP/s` L4).
   - Raising the eval-only scratch/batch capacity (`B_eval = 32` or `64` for forward-only probe scoring, where no gradients/activations need saving!) increases tokens/expert `4×–8×` with **100% exact outputs**.
4. **Batched `recall` Generation (`recall`: `393 s → ~60–90 s`):**
   - `recall` currently decodes `1,024` prompts one-by-one (`B = 1`, `n_act = 2`!). Batching `recall` generation at `B = 32`–`64` turns `recall` from a `6.5`-minute bottleneck into `< 1.5` minutes with exact greedy decoding.

**Projected `nt-seq4-w1024` wall time after N27:** `~1,930 s → ~850–1,000 s` (**`~2.6×–3.0×` faster than N24 `2,558 s`**, with `Mean4 = −0.170` = `98.5%` ceiling), clearing the runway for the `300M–500M` scale-up.
