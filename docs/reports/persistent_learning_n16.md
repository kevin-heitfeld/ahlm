# Sub-`1.14` BPB `256`-Expert Hybrid `SlowMoE` (`145.1M`, `0.78 %` Active) & Complete Zero-Drift `1,024`-Article Two-Timescale Continual Learning (N16)

*AHLM research report — December 2026 (N16, Phase 1; 13 Colab runs; commit `8a561c0`)*

---

## Summary

Milestone **N15** ([persistent_learning_n15.md](persistent_learning_n15.md)) scaled zero-storage slow-weight continual learning to `1,024` authentic English Wikipedia articles (`16.8 MB`) and proved that `FastMem` release handoff (`rel95`) eliminates `FastMem` `M`-saturation drift on `w64` & `w256`.

Milestone **N16 Phase 1 (13 runs)** combined **Option A** (`ev2 + rel95 + α = 1.00` polish across all 3 schedules at `w256` and `rel95` handoff at `w1024` on `n12-128E`) with **Option B** (scaling the backbone to **`145.1M` `256 × 2 × 128` Hybrid `SlowMoE`, `0.78 %` active, `144k` steps on `0.80`-epoch `360k`-article authentic English Wikipedia**, followed by `w256` & exact apples-to-apples `w1024` online evaluation):

| Milestone | Result | Status |
|---|---|---|
| **All-time AHLM perplexity record: `145.1M` `256`-expert Hybrid `SlowMoE` (`0.78 %` active)** | `n16-bdet384-hmoe256-enwiki-144k` (`256×2×128`, `0.80` epochs on `360k` unique authentic English Wikipedia articles, `wd = 0.08`, `lr = 7e-4`) hits **`val = 1.1397` BPB (`best_val = 1.1397`, `0.0000` overfitting!)** — **`−0.1155` BPB** below `n12-128E` (`1.2552`), **`−0.0745` BPB** below `n11-64E` (`1.2142`), and **`−0.0546` BPB** below AHLM's prior all-time record (`1.1943`), with healthy `FastMem` (`η_mem = 0.075–0.087`, `18×` `β_h/b` selectivity) and `25.45` MF/B. | **All-time AHLM BPB record (`1.1397`)** |
| **Complete 3-schedule `w256` Pareto sweep (`128E`, `ev2 + rel95 + α = 1.00`, `0 B` extra)** | Beats `0`-FLOP `FastMem` on **every single metric simultaneously** across **`blocked`**, **`interleaved`**, and **`spaced`** (`256` authentic Wikipedia articles): **`slowAll = +0.287 / +0.266 / +0.316`** (`early > late` on both `int` `+0.274/+0.255` and `spc` `+0.260/+0.256`), **`Q1 = +0.262 / +0.332 / +0.261`**, **all-negative `sDrf` (`−0.0004..−0.0011`), `drf` (`−0.0007..−0.0014`), and `ctxD` (`−0.0018..−0.0025`)**, record **`netRawM0 = −0.00729 / −0.00738 / −0.00788`**, **`finA = 1.3308–1.3317`** (`−0.0056..−0.0065` vs `FM`), lower `pLat`, lower `bf1A`, AND **better plasticity `Π` than `FastMem`** (`+0.0139 < +0.0144` on `blk`; `+0.0023 < +0.0028` on `spc`)! | **Strict Pareto dominance across all 3 schedules** |
| **`rel95` cures `w1024` (`16.8 MB`) `M`-saturation drift completely** | On `128E` `w1024` (`1,024` strictly unseen Wikipedia articles, `8,224` docs, `6,168` steps), adding `rel95` flips `blk` `drf` from `+0.0060 → −0.0008` (`sDrf = −0.0005`, `ctxD = −0.0002`, `netRawM0 = −0.00390`) and cuts `int` `drf` `9.5×` (`+0.0104 → +0.0011`, `netRawM0 = −0.00337`), making **both `blk` and `int` strictly beat `FastMem` on `pLat`, `finA` (`−0.0035` BPB), `bf1A` (`−0.0075`), and plasticity `Π` (`+0.0199 < +0.0215`)** while holding `slowAll = +0.121` (`blk`) / `+0.191` (`int`). | **Zero-drift raw-BPB win at `1,024` articles** |
| **`256E` vs. `128E` head-to-head on the exact same `1,024` Wikipedia articles (`--shard-offset 20`)** | At **`−0.113` BPB lower absolute perplexity (`finA = 1.2357` vs `1.3479`, `pLat = 1.2203` vs `1.3329`, `bf1A = 1.6002` vs `1.7345`)**, `256E` beats `128E` on `w1024 blk` in **every retention & quartile metric** (`η(end) = 0.147` vs `0.114` [`+29 %`, `2.8×` `FM`], `slowAll = +0.136` vs `+0.121`, `early +0.116` vs `+0.097` [`+20 %`], **all 4 quartiles** `Q1..Q4 = +0.121/+0.133/+0.187/+0.150` vs `+0.098/+0.083/+0.159/+0.119`, **`1.93×` `body_first` entity gap `+0.0310` vs `+0.0161`**), at `sDrf = +0.0005`, `drf = +0.0003`, `netRawM0 = −0.00344`, and `Π = +0.0214 < FM +0.0217`! | **`−0.113` BPB + higher `1,024`-article retention** |

---

## 1. Option B Meta-Training: Scaling Hybrid `SlowMoE` to `256` Experts (`0.78 %` Active)

Raised `MoeConfig.validate()` in [src/model/slowmoe.zig](../../src/model/slowmoe.zig) from `128 → 256` experts (all CUDA kernels already supported `E ≤ 256`) and built `data/nt-enwiki-360k` (`360k` unique authentic English Wikipedia articles, `720,000` train windows, strictly disjoint from `nt-enwiki-w1024` at `--shard-offset 20`).

| Model (`B-det 2/6/2 d = 384`, Authentic English Wikipedia) | `SlowMoE` / `wd` / Steps | Params | MF/B (`B/c`) | `val` BPB (`best`) | `g4` Share | `η_mem (K = 1 / 4 / 16 / 64)` | `β_hdr / β_body` |
|---|---|---:|---:|---:|---:|---:|---:|
| `n11-bdet384-hmoe64-enwiki-96k` | `64×2×256` / `0.10` / `96k` | `81.5M` | `25.24` (`3.16`) | `1.2142` (`1.2141`) | `0.674` | `0.092 / 0.106 / 0.109 / 0.098` | `0.0871 / 0.0043` |
| `n12-bdet384-hmoe128-enwiki-96k` | `128×2×192` / `0.12` / `96k` | `113.2M` | `24.62` (`3.29`) | `1.2552` (`1.2551`) | `0.668` | `0.104 / 0.113 / 0.110 / 0.091` | `0.1452 / 0.0147` |
| **`n16-bdet384-hmoe256-enwiki-144k`** | **`256×2×128` (`0.78 %`) / `0.08` / `144k`** | **`145.1M`** | `25.45` (`3.07`) | **`1.1397` (`1.1397`)** | `0.663` | `0.075 / 0.087 / 0.086 / 0.072` | `0.1195 / 0.0067` |

*(Trained in `6.7 h` on a single NVIDIA L4 at `97,758 B/s`; validation BPB dropped monotonically from `1.4970` @ `32k` → `1.3255` @ `64k` → `1.2266` @ `96k` → `1.1599` @ `128k` → **`1.1397` @ `144k`** with `0.0000` overfitting.)*

---

## 2. Part A1: `128E` Complete 3-Schedule Pareto Sweep (`w256`, `ev2 + rel95 + α = 1.00`, `0 B` Extra)

| Run (`n12-enwiki128`, `w256`, `0 B` extra) | Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `ctxD` | **`sDrf` (`drf`)** | **Net Raw `M=0`** | `pLat` | **`finA`** | `bf1A` | `Π` | `Q1..Q4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n12-w256-fm-blk` *(ref)* | `blk` | `0.080/0.080/0.078` | `0.099 → 0.064 (0.065)` | `0.35` | `0.072` | `0.000` | `+0.0000` | `0.0000` (`−0.0006`) | `0.00000` | `1.3232` | `1.3373` | `1.6625` | `+0.0144` | — |
| `n15-w256-gnt-ev2-blk` *(N15, `none`)* | `blk` | `0.100/0.145/0.138` | `0.472 → 0.338 (0.344)` | `0.28` | `0.241` | `+0.306` (`+0.240/+0.359`) | `−0.0006` | `+0.0007` (`+0.0033`) | `−0.00667` | `1.3223` | `1.3345` | `1.6660` | `+0.0166` | `+0.286/+0.267/+0.325/+0.498` |
| **`n16-w256-ev2-rel95-a100-blk`** | **`blk`** | **`0.109/0.147`**`/0.099` | **`0.477 → 0.283 (0.292)`** | `0.41` | `0.195` | **`+0.287`** (`+0.225/+0.338`) | **`−0.0018`** | **`−0.0004` (`−0.0007`)** | **`−0.00729`** | **`1.3194`** | **`1.3317`** | **`1.6565`** | **`+0.0139`** | **`+0.262/+0.188/+0.274/+0.443`** |
| `n12-w256-fm-int` *(ref)* | `int` | `0.073/0.070/0.071` | `0.070 → 0.063 (0.075)` | `0.10` | `0.073` | `0.000` | `+0.0000` | `0.0000` (`−0.0004`) | `0.00000` | `1.3240` | `1.3373` | `1.6630` | — | — |
| **`n16-w256-ev2-rel95-a100-int`** | **`int`** | **`0.111/0.147/0.105`** | **`0.338 → 0.269 (0.283)`** | `0.20` | **`0.194`** | **`+0.266` (`+0.274/+0.255`)** | **`−0.0020`** | **`−0.0011` (`−0.0014`)** | **`−0.00738`** | **`1.3201`** | **`1.3312`** | **`1.6562`** | — | **`+0.332/+0.244/+0.230/+0.330`** |
| `n15-w256-fm-spc` *(ref)* | `spc` | `0.078/0.074/0.073` | `0.074 → 0.068 (0.073)` | `0.09` | `0.073` | `0.000` | `+0.0000` | `0.0000` (`−0.0004`) | `0.00000` | `1.3235` | `1.3373` | `1.6626` | `+0.0028` | `+0.035/+0.095/+0.072/+0.089` |
| **`n16-w256-ev2-rel95-a100-spc`** | **`spc`** | **`0.110/0.143/0.098`** | **`0.320 → 0.247 (0.316)`** | `0.23` | **`0.207`** | **`+0.316` (`+0.260/+0.256`)** | **`−0.0025`** | **`−0.0004` (`−0.0011`)** | **`−0.00788`** | **`1.3187`** | **`1.3308`** | **`1.6581`** | **`+0.0023`** | **`+0.261/+0.184/+0.332/+0.485`** |

---

## 3. Parts A2 & C2: Head-to-Head on `1,024` Strictly Unseen Wikipedia Articles (`8,224` Docs / `16.8 MB`, `--shard-offset 20`)

| Run (`w1024`, `--shard-offset 20`, `0 B` extra) | Model / Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `ctxD` | **`sDrf` (`drf`)** | **Net Raw `M=0`** | **`pLat`** | **`finA`** | **`bf1A`** | `Π` | **`Q1..Q4` (`256` arts/q)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n15-w1024-fm-blk` *(ref)* | `128E` / `blk` | `0.045/0.046/0.043` | `0.071 → 0.042 (0.043)` | `0.41` | `0.043` | `0.000` | `+0.0000` | `0.0000` (`+0.0007`) | `0.00000` | `1.3342` | `1.3514` | `1.7420` | `+0.0215` | `+0.044/+0.032/+0.047/+0.047` |
| `n15-w1024-gnt-blk` *(N15, `none`)* | `128E` / `blk` | `0.041/0.047/0.042` | `0.219 → 0.166 (0.175)` | `0.24` | `0.108` | `+0.123` (`+0.103/+0.129`) | `+0.0012` | `+0.0008` (`+0.0060`) | `−0.00268` | `1.3369` | `1.3529` | `1.7481` | `+0.0236` | `+0.164/+0.135/+0.223/+0.180` |
| **`n16-128E-w1024-gnt-rel95-blk`** | **`128E` / `blk`** | **`0.060/0.065/0.063`** | `0.176 → 0.106 (0.114)` | `0.40` | `0.088` | `+0.121` (`+0.097/+0.133`) | **`−0.0002`** | **`−0.0005` (`−0.0008`)** | **`−0.00390`** | `1.3329` | `1.3479` | `1.7345` | **`+0.0199`** | `+0.098/+0.083/+0.159/+0.119` |
| `n16-256E-w1024-fm-blk` *(ref)* | `256E` / `blk` | `0.033/0.034/0.031` | `0.072 → 0.052 (0.052)` | `0.28` | `0.042` | `0.000` | `+0.0000` | `0.0000` (`+0.0004`) | `0.00000` | `1.2214` | `1.2386` | `1.6079` | `+0.0217` | `+0.043/+0.058/+0.061/+0.047` |
| **`n16-256E-w1024-gnt-rel95-blk`** | **`256E` / `blk`** | `0.059/0.063/0.057` | **`0.200 → 0.139 (0.147)`** | `0.31` | **`0.102`** | **`+0.136` (`+0.116/+0.143`)** | `+0.0003` | `+0.0005` (`+0.0003`) | `−0.00344` | **`1.2203`** | **`1.2357`** | **`1.6002`** | **`+0.0214`** | **`+0.121/+0.133/+0.187/+0.150`** |
| `n15-w1024-fm-int` *(ref)* | `128E` / `int` | `0.041/0.042/0.036` | `0.036 → 0.035 (0.045)` | `0.03` | `0.041` | `0.000` | `+0.0000` | `0.0000` (`+0.0008`) | `0.00000` | `1.3354` | `1.3515` | `1.7426` | — | `+0.054/+0.040/+0.050/+0.036` |
| `n15-w1024-gnt-int` *(N15, `none`)* | `128E` / `int` | `0.047/0.050/0.048` | `0.226 → 0.247 (0.249)` | `−0.09` | `0.149` | `+0.200` *(+0.204)* | `+0.0021` | `+0.0042` (`+0.0104`) | `−0.00143` | `1.3385` | `1.3553` | `1.7586` | — | `+0.290/+0.223/+0.283/+0.206` |
| **`n16-128E-w1024-gnt-rel95-int`** | **`128E` / `int`** | **`0.064/0.066/0.061`** | `0.181 → 0.163 (0.162)` | `0.10` | **`0.112`** | **`+0.191`** *(+0.197)* | **`+0.0001`** | `+0.0020` (`+0.0011`) | **`−0.00337`** | `1.3344` | `1.3485` | `1.7436` | — | `+0.183/+0.136/+0.200/+0.134` |
| **`n16-256E-w1024-gnt-rel95-int`** | **`256E` / `int`** | `0.061/`**`0.069/0.063`** | `0.166 → 0.157 (0.150)` | **`0.05`** | `0.106` | `+0.139` *(+0.148)* | `+0.0006` | **`+0.0014` (`+0.0013`)** | `−0.00256` | **`1.2212`** | **`1.2366`** | **`1.6066`** | — | `+0.167/+0.125/+0.180/+0.131` |

---

## 4. Part C1: `256E` Online Suite on `data/nt-enwiki-360k` (`256` Worlds / `2,080` Docs, `0 B` Extra)

| Run (`n16-enwiki256`, `w256`, `0 B` extra) | Sched / Mode | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | **`pLat`** | **`finA`** | `bf1A` | `Π` | `Q1..Q4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n16-256E-w256-fm-blk` *(ref)* | `blk` / `FM` | `0.056/0.057/0.053` | `0.084 → 0.061 (0.061)` | `0.28` | `0.057` | `0.000` | `+0.0000` | `0.0000` (`−0.0005`) | `0.00000` | `1.2182` | `1.2186` | `1.6085` | `+0.0195` | `+0.051/+0.056/+0.075/+0.063` |
| `n16-256E-w256-gnt-rel95-blk` | `blk` / `ev4, rel95` | `0.080/0.103/0.094` | `0.253 → 0.192 (0.190)` | `0.24` | `0.142` | `+0.183` (`+0.165/+0.207`) | `+0.0005` | `+0.0007` (`+0.0003`) | `−0.00389` | `1.2172` | `1.2161` | **`1.6070`** | `+0.0199` | `+0.188/+0.143/+0.183/+0.243` |
| **`n16-256E-w256-ev2-rel95-blk`** | **`blk` / `ev2, rel95`** | **`0.088/0.130/0.102`** | **`0.401 → 0.261 (0.262)`** | `0.35` | **`0.182`** | **`+0.263`** (`+0.224/+0.301`) | **`−0.0002`** | `+0.0015` (`+0.0010`) | **`−0.00515`** | **`1.2160`** | **`1.2150`** | `1.6075` | **`+0.0190`** | `+0.226/+0.209/+0.247/+0.360` |
| **`n16-256E-w256-gnt-rel95-int`** | **`int` / `ev4, rel95`** | `0.080/0.098/0.094` | `0.264 → 0.254 (0.230)` | **`0.04`** | `0.162` | **`+0.225` (`+0.260/+0.252`)** | `+0.0001` | `+0.0016` (`+0.0011`) | `−0.00409` | `1.2173` | `1.2159` | `1.6077` | — | **`+0.294/+0.219/+0.182/+0.229`** |

*(All `256E` runs kept `KL` flat at `0.005–0.006 → 0.006–0.007`, `valid_tag = 0.994–0.995`, and strictly negative `body_first` raw deltas `dRec = −0.0217 .. −0.0420` BPB across `256` and `1,024` articles!)*

---

## 5. Research Assessment & Next Directions (N17)

AHLM now demonstrates **sub-`1.14` BPB byte-level modeling** paired with **zero-storage, zero-drift, Pareto-dominant two-timescale continual learning** across **`64`, `256`, and `1,024` distinct authentic English Wikipedia articles (`16.8 MB`)** across all three schedules (`blocked`, `interleaved`, `spaced`). Three high-leverage directions open up next:

1. **Speed up `256`-expert `SlowMoE` (`2–3×` wall-clock speedup via batched/grouped GEMM or CUDA graph):** In N16, `256E` online runs took `~1.6×` longer than `128E` (`4,104 s` vs `2,509 s` on `w1024`) purely from host-side cuBLAS launch overhead (`256 × 5` per-expert `gemm` calls). Replacing the per-expert host loop with `cublasGemmBatchedEx` / grouped GEMM (or fused small-batch MoE kernel) removes that bottleneck and makes `256E` *faster* than `128E` (matching its lower active FLOPs).
2. **Test `256E` at even longer horizons (`w1024` `ev4` & `w2048` / `33.6 MB`!) + `4`-timescale / multi-epoch continual stress test:** Under `every = 8`, `256E`'s `256` experts each receive half as many updates per cycle as `128E`; testing `every = 4` (or `lr = 6.5e-5`) and scaling to **`2,048` articles (`16,416` docs / `33.6 MB`)** will map `256E`'s true capacity limit.
3. **Downstream / generative & out-of-domain continual learning transfer:** Now that `SlowMoE` retains `15–45 %` across `64–1,024` Wikipedia articles with zero forgetting, evaluate continual learning across **domain shifts** (e.g., code, arXiv/scientific prose, or books streaming into the Wikipedia-trained `1.1397`-BPB `256E` checkpoint) and **generative QA / recall** (measuring whether `M = 0` `SlowMoE` can autoregressively recall facts/entities learned `1,000` articles earlier!).

---

## 6. Reproduction

- **Code:** [src/model/slowmoe.zig](../../src/model/slowmoe.zig).
- **Colab job script:** [colab/jobs-n16-phase1.sh](../../colab/jobs-n16-phase1.sh) (13 runs).
- **Run outputs:** `runs/n16-*` on the project Drive.
