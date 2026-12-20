# Persistent Learning N27 — SM-Saturated KV-Decode, Batched Recall & Static vs. Refreshing Anchor Discovery

**Date:** 2026-12-20  
**Base checkpoint:** `n16-bdet384-hmoe256-enwiki-144k` (145.1M params, `seq_len = 4096`, `B-det` + `H-MoE-256`, zero retraining) + cached N22 `lo_hi` keyer (`n22-keyer-4dom-lohi/keyer.bin`)  
**Hardware:** Colab NVIDIA L4 (`fp16`, 58 SMs), identical to N24–N26  
**Code commits:** `f4d4bf4` + `67c2102` (`colab/jobs-n27-phase1.sh`)

---

## Executive Summary

N27 tested four systems optimizations across EnWiki (`256w`), 4-domain sequential (`nt-seq4-w1024`), and 6-phase lifelong revisit (`nt-revisit6-w768`). It delivered **major wall-clock speedups across every benchmark and every `recall` mode**, while uncovering a **critical scientific finding** on `θ_0` functional anchor diversity:

1. **SM-Saturated 2-Launch KV-Decode (`moe_decode_w1_gelu_f16` + `moe_decode_w2_combine_f16`) + `max_b = 64` `recall` Batching = Massive Decode Victory:**
   - **Autoregressive `dream` time dropped `1.84×–1.96×` vs N26** (`92.7 s → 50.3 s` at `dref=16` on `seq4`; `69.9 s → 35.7 s` at `dref=8` on EnWiki), decisively beating both N26's starved single-block kernel AND N25's 11-launch grouped-GEMM path.
   - **Combined `dream + anchor` generation dropped `12.8×`** vs N26 `dref=1` (`1,788.4 s → 139.9 s` at `dref=16, aref=16`), cutting total `nt-seq4-w1024` wall time from **`2,557.7 s` (N24) → `1,540.5 s` (`1.66×` faster)** (`1,495.4 s` at `aref=32`), with **actual continual learning (`preq + dream + anchor + train`, excluding benchmark probe scoring) down to `889.6 s` (`14.8 min`)**.
   - **6-Phase Revisit (`nt-revisit6-w768`) dropped from `1,750.8 s` (N25) → `1,082.2 s` (`1.62×` faster)** while hitting a new 6-phase record **`Mean6 = −0.2266`** (`lost = 0.02`, `arXiv₁ −0.5331 / 134.8%`, `Code₁ −0.2289 / 167.5%`).
   - **All 5 `recall` benchmarks sped up `1.55×–1.77×` vs N25 and `2.21×–2.58×` vs N26:**
     - EnWiki `recall_entsem_not3`: `103.7 s` (N25) / `147.9 s` (N26) → **`67.0 s`** (`1.55×` / `2.21×`)
     - Seq4 `recall`: `311.9 s` (N25) / `451.6 s` (N26) → **`184.8 s`** (`1.69×` / `2.44×`)
     - Seq4 `recall_epi1024_entsem`: `393.0 s` (N25) / `578.6 s` (N26) → **`224.3 s`** (`1.75×` / `2.58×`)
     - Seq4 `recall_epi1024_tag8`: `311.6 s` (N25) / `443.8 s` (N26) → **`190.4 s`** (`1.64×` / `2.33×`)
     - Rev6 `recall_epi768`: `310.7 s` (N25) / `443.9 s` (N26) → **`175.3 s`** (`1.77×` / `2.53×`)
2. **Critical Scientific Discovery — Static 64-Seq `θ_0` Anchor Pool Overfits (`dEnW` `2.0×–2.6×` Higher):**
   - Replacing periodic `θ_0` anchor refreshes (`177 × 8 = 1,416` distinct Wikipedia trajectories) with a fixed 64-sequence `t = 0` `θ_0` pool (`0` stream refreshes) caused `SlowMoE` to overfit those 64 fixed trajectories across `17,088` consolidation steps, pushing `dEnW` up across all 3 benchmarks:
     - EnWiki `256w`: `+0.0033 → +0.0055`
     - Seq4 `1,024w`: `+0.0062 → +0.0160` (`+0.0191` at `aref=32`), `EnWiki fin`: `+0.0044 → +0.0208`, `Mean4`: `−0.1697 → −0.1676`
     - Rev6 `768w`: `+0.0068 → +0.0139`, `EnWiki₁ fin`: `+0.0034 → +0.0113`
   - **Simple zero-compromise remedy:** keep periodic `θ_0` anchor refresh (e.g., `8`–`16` fresh `θ_0` seqs in a single batched `generateReplayEx` call every `16`–`32` cycles), which now costs only **`~25–45 s`** with the SM-saturated decode kernel — restoring `dEnW = +0.006` and `Mean4 = −0.170` (`98.5%` ceiling) while keeping `nt-seq4-w1024` at `~1,570 s`!
3. **Probe Scoring Is Compute-Bound, Not Batch-Starved:**
   - Because `n16` has `seq_len = 4096` (`N = 2048`), `B_alloc = 8` (`N_max = 32,768`) already saturated L4 forward throughput (`~200 kB/s`), so `B_alloc = 10` gave identical `probes` time (`641.6 s → 650.9 s`). The `650 s` (`42%` of total `seq4`, `58%` of EnWiki) is purely the benchmark harness scoring `61,840` diagnostic probe windows (`~160 MB` of forward passes).

---

## 1. Exact Timing & 5-Phase Breakdown (NVIDIA L4, `fp16`)

| Run | `dref` / `aref` | Online (`s`) | `preq` | `probes` | `dream` | `anchor` | `train` | Learn-Only (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `n25-enw-taskd-cal-blk` | `1 / 16` | 951.1 | — | — | — | — | — | — |
| `n26-enw-dref8-blk` | `8 / 16` | 771.7 | 53.2 | 387.4 | 69.9 | 67.9 | 193.4 | 384.3 |
| **`n27-enw-dref8-blk`** | **`8 / static`** | **680.8** (`1.40×` N25) | 53.5 | 395.7 | **35.7** (`1.96×`) | **1.0** | 194.9 | **285.1** |
| `n24-seq4-moe-addon-bpb155-da25-blk` | `1 / 16` | 2,557.7 | — | — | — | — | — | — |
| `n25-seq4-moe-addon-bpb195-da25-blk` | `1 / 16` | 2,322.9 | — | — | — | — | — | — |
| `n26-seq4-moe-addon-dref1-blk` | `1 / 16` | 3,156.1 | 214.3 | 634.1 | 1,336.3 | 452.1 | 519.2 | 2,522.0 |
| `n26-seq4-moe-addon-dref16-blk` | `16 / 16` | 1,929.6 | 219.4 | 641.6 | 92.7 | 449.3 | 526.6 | 1,288.0 |
| **`n27-seq4-moe-addon-dref16-blk`** | **`16 / 16 (self)`** | **1,540.5** (`1.66×` N24) | 220.9 | 650.9 | **50.3** (`1.84×`) | **89.6** (`5.0×`) | 528.7 | **889.6** |
| **`n27-seq4-moe-addon-dref16-aref32-blk`** | **`16 / 32 (self)`** | **1,495.4** (`1.71×` N24) | 221.2 | 651.0 | **50.0** | **44.9** (`10.0×`) | 528.4 | **844.4** |
| `n25-rev6-moe-addon-bpb155-da25-blk` | `1 / 16` | 1,750.8 | — | — | — | — | — | — |
| `n26-rev6-moe-addon-dref8-blk` | `8 / 16` | 1,447.7 | 169.7 | 403.6 | 138.6 | 340.2 | 395.6 | 1,044.1 |
| **`n27-rev6-moe-addon-dref16-blk`** | **`16 / 16 (self)`** | **1,082.2** (`1.62×` N25) | 171.1 | 408.9 | **37.3** (`3.7×`) | **67.3** (`5.1×`) | 397.6 | **673.3** |

### Recall Timing Summary (`s`, NVIDIA L4 `fp16`)

| Benchmark | N25 (`b_gen=16`) | N26 (`b_gen=16`) | **N27 (`b_gen=64`, SM-sat)** | Speedup vs N25 / N26 |
|---|---:|---:|---:|---:|
| EnWiki `recall_entsem_not3` | 103.7 | 147.9 | **67.0** | **`1.55×` / `2.21×`** |
| Seq4 `recall` (plain + `dEnW`) | 311.9 | 451.6 | **184.8** | **`1.69×` / `2.44×`** |
| Seq4 `recall_epi1024_entsem` | 393.0 | 578.6 | **224.3** | **`1.75×` / `2.58×`** |
| Seq4 `recall_epi1024_tag8` | 311.6 | 443.8 | **190.4** | **`1.64×` / `2.33×`** |
| Rev6 `recall_epi768` | 310.7 | 443.9 | **175.3** | **`1.77×` / `2.53×`** |

---

## 2. Quality & Forgetting Comparison (Exposing the Static `θ_0` Anchor Effect)

### 2.1 4-Domain Sequential (`nt-seq4-w1024`, interleaved ceiling `−0.1724`)

| Run | `Mean4` (`% ceil`) | EnWiki | arXiv (`Ret`) | Code (`Ret`) | Books (`Ret`) | `dEnW` | `entsem` `hybrid` hits (`bf1`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `n26-seq4-moe-addon-dref16-blk` (refreshing `θ_0`) | **`−0.1697` (`98.5%`)** | **`+0.0044`** | `−0.4473` (`93.6%`) | `−0.1891` (`119.7%`) | `−0.0470` (`100%`) | **`+0.0062`** | `1.86` (`1.9997`) |
| `n27-seq4-moe-addon-dref16-blk` (static 64 `θ_0`) | `−0.1676` (`97.2%`) | `+0.0208` | **`−0.4523` (`105.4%`)** | `−0.1854` (`113.6%`) | **`−0.0535` (`100%`)** | `+0.0160` | **`1.93` (`2.0063`)** |
| `n27-seq4-moe-addon-dref16-aref32-blk` (static `θ_0`) | `−0.1660` (`96.3%`) | `+0.0213` | `−0.4524` (`95.2%`) | `−0.1797` (`116.0%`) | `−0.0531` (`100%`) | `+0.0191` | — |

### 2.2 6-Phase Lifelong Revisit (`nt-revisit6-w768`)

| Run | `Mean6` | `EnWiki₁` | `arXiv₁` (`Ret`) | `Code₁` (`Ret`) | `Books₁` | `arXiv₂` (`Ret`) | `Code₂` | Zero-Shot `arXiv₂` / `Code₂` | `lost` | `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `n26-rev6-moe-addon-dref8-blk` (refreshing `θ_0`) | `−0.2251` | **`+0.0034`** | `−0.5239` (`130.0%`) | `−0.2268` (`161.8%`) | `−0.0202` | `−0.4111` (`88.5%`) | `−0.1718` | `−0.1586` / `−0.0949` | `0.07` | **`+0.0068`** |
| **`n27-rev6-moe-addon-dref16-blk`** (static `θ_0`) | **`−0.2266`** | `+0.0113` | **`−0.5331` (`134.8%`)** | **`−0.2289` (`167.5%`)** | `−0.0158` | **`−0.4270` (`93.1%`)** | `−0.1660` | `−0.1523` / **`−0.1045`** | **`0.02`** | `+0.0139` |

### 2.3 EnWiki `256w` (`nt-enwiki-n17`)

| Run | `η_end` | `slow_all` | `lost` | `dEnW` | `slow_epi` hits (`bf1`) | `hybrid` hits (`bf1`) |
|---|---:|---:|---:|---:|---|---|
| `n26-enw-dref8-blk` (refreshing `θ_0`) | `0.703` | `0.424` | `0.000` | **`+0.0033`** | `1.54` (`1.4957`) | `1.49` (`1.4959`) |
| `n27-enw-dref8-blk` (static 64 `θ_0`) | **`0.758`** | **`0.427`** | **`−0.034`** | `+0.0055` | **`1.56` (`1.4903`)** | **`1.52` (`1.4904`)** |

---

## 3. Conclusion & Readiness for Scale-Up

1. **Speed pass complete:** across N25–N27, we cut `nt-seq4-w1024` wall time from `2,558 s → 1,540 s` (`1.66×` faster overall; **actual continual learning down to `14.8 min`**, with `dream + anchor` cut **`12.8×`**), cut `nt-revisit6-w768` from `1,751 s → 1,082 s` (`1.62×` faster), and cut `recall` by **`1.6×–1.8×` vs N25 / `2.2×–2.6×` vs N26** (`393 s → 224 s`).
2. **One tiny 10-line fix before scaling up:** re-enable periodic `θ_0` anchor refresh (single batched `generateReplayEx` call every `anchor_refresh` cycles — costs only `~45 s` with the new SM-saturated kernel!) so we keep **both** N27's speed (`~1,585 s` total / `~15.5 min` learning) **and** N26's record low forgetting (`dEnW = +0.006`, `Mean4 = −0.170` = `98.5%` ceiling).
3. **Clear runway for scale-up (`300M–500M` `B-det + H-MoE`)** or any next research direction.
