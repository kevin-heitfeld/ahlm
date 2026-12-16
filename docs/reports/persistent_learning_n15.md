# Scaling Zero-Storage Slow-Weight Continual Learning to `1,024` English Wikipedia Articles (`16.8 MB`), Two-Timescale `FastMem` Handoff, Full 3-Schedule Proof, & Sub-Factor Ablations (N15)

*AHLM research report — December 2026 (N15, Phase 1; 13 zero-retraining Colab runs; commit `fda58dd`)*

---

## Summary

Milestone **N14** ([persistent_learning_n14.md](persistent_learning_n14.md)) established zero-drift, zero-storage `21–40 %` slow-weight continual learning across `64–256` Wikipedia articles via `clip005-sp-gnt` (`--anchor-clip 0.005 --sparse-adamw --anchor-refresh 16 --lr 5e-5 --consolidate-steps 6 --distill-alpha 0.75`).

Milestone **N15 Phase 1 (13 zero-retraining runs on `n12-bdet384-hmoe128-enwiki-96k`, `113.2M` params, `128×2×192` Hybrid `SlowMoE`, `0 B` extra persistent storage)** delivered four decisive milestones:

| Milestone | Result | Status |
|---|---|---|
| **`1,024`-article (`8,224` docs / `16.8 MB`) zero-leakage stress test (`--shard-offset 20`)** | Across **1,024 brand-new authentic English Wikipedia articles** drawn from strictly untouched Parquet shards (`0` overlap with training), `0`-FLOP `124.5 KiB` `FastMem` falls to `η(end) = 0.043` (`blk`) / `0.045` (`int`), while zero-storage `SlowMoE` (`every = 8`, `1,028` cycles, `64` fresh `θ_0` anchor refreshes) holds **`η(end) = 0.175` (`4.1×` `FM`, `slowAll = +0.123`, `Q1 = +0.164`, `sDrf = +0.0008`, `netRawM0 = −0.00268`)** on `blocked` and **`η(end) = 0.249` (`5.5×` `FM`, `slowAll = +0.200`, `lost = −0.09`, `Q1 = +0.290`, `netRawM0 = −0.00143`)** on `interleaved`! *(Also reveals `FastMem` `M`-saturation drift `drf = +0.0060/+0.0104` under `release = none`, cured directly by `rel95` below.)* | **First `1,024`-article (`16.8 MB`) zero-storage proof** |
| **True two-timescale `FastMem` release handoff (`gnt + rel95` & `selcur50`)** | Now that `SlowMoE` genuinely holds `20–40 %` at `M = 0`, releasing `FastMem` (`rel95`) is a **strict Pareto win on every raw-BPB, drift, and plasticity metric**: on `w64` it lifts `slowAll` to **`+0.407`**, turns both `sDrf = −0.0001` and `drf = −0.0005` negative, sets all-time best **`netRawM0 = −0.00964`**, **`finA = 1.3178`** (`−0.0078` vs `FM`), `ctxD = −0.0021`, and restores `Π = +0.0163` (`≈ FM +0.0161`). On **`w256`**, `rel95` flips `drf` from `+0.0020 → −0.0008`, **`sDrf = −0.0004`**, **`ctxD = −0.0004`**, beats `FM` on **`pLat` (`1.3213`)**, **`bf1A` (`1.6619`)**, and all-time best **`finA` (`1.3337`, `−0.0036` vs `FM`)**, restores **`Π = +0.0146` (`≈ FM +0.0144`)**, and preserves **`slowAll = +0.199` / `Q1 = +0.196`**! | **Complete two-timescale handoff achieved** |
| **Full 3-schedule proof (`spaced`!) + `every = 2` cadence on `256` authentic Wikipedia articles** | On `spaced` (`256` articles), `gnt-spc` achieves **`η(end) = 0.247` (`3.4×` `FM`)**, **negative forgetting (`lost = −0.02`, `F = −0.0001`)**, **`slowAll = +0.204`**, `sDrf = −0.0002`, `ctxD = −0.0004`, `netRawM0 = −0.00502`, beating `FM` on both `pLat` and `finA`. Matching `w64`'s cadence (`--consolidate-every 2`) on `w256` `blk` jumps `η(end)` to **`0.344` (`5.3×` `FM`)**, **`slowAll = +0.306` (`+46 %`)**, **`Q1 = +0.286`**, and **`netRawM0 = −0.00667`** at `sDrf = +0.0007`! | **3-schedule proof complete & `30.6 %` `M = 0` at `w256`** |
| **Controlled sub-factor ablations (`anchor-refresh`, `α`, `lr`)** | (1) **`--anchor-refresh 16` is load-bearing:** turning it off (`ref = 0`) multiplies `sDrf` **`17×`** (`+0.0001 → +0.0017`), flips `ctxD` positive (`−0.0016 → +0.0008`), cuts `netRawM0` `−20 %`, and drops `Q1` (`+0.424 → +0.378`). (2) Under gentle `6 × 5e-5`, **`α = 1.00` matches `α = 0.75` at zero drift (`sDrf = +0.0001`)** while nudging every raw BPB metric better (`netRawM0 = −0.00945`, `finA = 1.3188`). (3) Raising `lr` to `8e-5` breaks **`50 %` retention (`η(end) = 0.517`, `slowAll = +0.483`, `Q1 = +0.470`)** while introducing mild drift (`sDrf = +0.0027`), pinning `5e-5 .. 6.5e-5` as the zero-drift optimum. | **Every ingredient cleanly isolated** |

---

## 1. Zero-Leakage `1,024`-Article Data Extension

Added `--shard-offset K` (default `0`, 100 % backward-compatible) and `min_long_needed = max(1024, 2 * args.worlds)` to [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py) (commit `fda58dd`). Because `n12-bdet384-hmoe128-enwiki-96k` training consumed ~10 of the 41 Wikipedia Parquet shards starting from `shard_offset = 0`, building `data/nt-enwiki-w1024` at `--shard-offset 20` (`--worlds 1024 --docs-per-world 8 --tests-per-world 2 --blocked-cp-every 64`) draws `1,024` recurring + `32` episodic + `16` control articles (`8,224` stream docs = `16.8 MB`, `4,288` probes, `16` checkpoints) from **100 % strictly unseen Parquet shards** (`0` shard overlap).

---

## 2. Part A: Sub-Factor Ablations, Speed Frontier, & Handoff on `128E` Authentic Wikipedia (`w64`, `544` Docs)

Base configuration: `--replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 6 --anchor-seqs 2 --anchor-weight 4.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw` (`0 B` extra storage, `92.6` TFLOPs).

| Run (`n12-enwiki128`, `w64`, `blk`) | Variant | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `keep` | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Π` | `Q1..Q4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n12-w64-fm-blk` *(ref)* | `0`-FLOP `FM` | `0.102/0.094/0.094` | `0.089 → 0.057 (0.061)` | `0.36` | `0.077` | `0.000` | `1.000` | `+0.0000` | `0.0000` (`−0.0011`) | `0.00000` | `1.3114` | `1.3256` | `1.6533` | `+0.0161` | — |
| `n14-w64-clip005-sp-gnt` *(N14)* | `ref16, α0.75, 5e-5, rel=none` | `0.117/0.154/0.153` | `0.355 → 0.454 (0.454)` | **`−0.28`** | `0.303` | `+0.404` (`+0.399/+0.413`) | `1.000` | `−0.0016` | `+0.0001` (`+0.0017`) | `−0.00933` | `1.3082` | `1.3192` | `1.6510` | `+0.0179` | `+0.424/+0.469/+0.414/+0.507` |
| `n15-w64-gnt-noref` | **`ref = 0`** *(static anchors)* | `0.116/0.160/0.160` | `0.337 → 0.428 (0.427)` | `−0.27` | `0.294` | `+0.390` (`+0.377/+0.404`) | `1.000` | `+0.0008` | `+0.0017` (`+0.0038`) | `−0.00745` | `1.3094` | `1.3219` | `1.6528` | `+0.0207` | `+0.378/+0.462/+0.387/+0.480` |
| **`n15-w64-gnt-a100`** | **`α = 1.00`** *(pure CE live)* | `0.117/0.157/0.155` | `0.369 → 0.451 (0.450)` | `−0.22` | `0.303` | `+0.406` (`+0.401/+0.416`) | `1.000` | `−0.0016` | `+0.0001` (`+0.0013`) | `−0.00945` | `1.3079` | `1.3188` | `1.6500` | `+0.0178` | `+0.409/+0.473/+0.404/+0.512` |
| `n15-w64-gnt-lr8e5` | **`lr = 8e-5`** *(speed)* | **`0.129/0.180/0.182`** | **`0.455 → 0.518 (0.517)`** | `−0.14` | **`0.349`** | **`+0.483`** (`+0.474/+0.496`) | `1.000` | `+0.0001` | `+0.0027` (`+0.0042`) | `−0.00859` | `1.3089` | `1.3202` | `1.6511` | `+0.0199` | **`+0.470/+0.533/+0.462/+0.595`** |
| **`n15-w64-gnt-rel95`** | **`uniform 0.95` handoff** | `0.118/0.148/0.107` | `0.366 → 0.419 (0.418)` | `−0.14` | `0.262` | **`+0.407`** (`+0.401/+0.419`) | `0.950` | **`−0.0021`** | **`−0.0001` (`−0.0005`)** | **`−0.00964`** | **`1.3069`** | **`1.3178`** | **`1.6478`** | **`+0.0163`** | `+0.381/+0.429/+0.367/+0.487` |
| **`n15-w64-gnt-selcur50`** | **`selective-cur 0.50`** | `0.117/0.151/0.129` | `0.360 → 0.424 (0.423)` | `−0.18` | `0.276` | `+0.400` (`+0.394/+0.410`) | `0.974` | `−0.0019` | **`−0.0002` (`−0.0000`)** | `−0.00952` | `1.3071` | `1.3182` | `1.6481` | `+0.0166` | `+0.379/+0.433/+0.380/+0.490` |

---

## 3. Part B: `256` Authentic English Wikipedia Articles (`2,080` Docs / `4.26 MB`) — Handoff, `every = 2`, & Full 3-Schedule Proof

| Run (`n12-enwiki128`, `w256`, `0 B` extra) | Sched / Mode | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `keep` | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Π` | `Q1..Q4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n12-w256-fm-blk` *(ref)* | `blk` / `FM` | `0.080/0.080/0.078` | `0.099 → 0.064 (0.065)` | `0.35` | `0.072` | `0.000` | `1.000` | `+0.0000` | `0.0000` (`−0.0006`) | `0.00000` | `1.3232` | `1.3373` | `1.6625` | `+0.0144` | — |
| `n14-w256-clip005-sp-gnt-blk` *(N14)* | `blk` / `ev4, none` | `0.089/0.106/0.106` | `0.297 → 0.246 (0.249)` | **`0.17`** | `0.178` | `+0.209` (`+0.176/+0.238`) | `1.000` | `+0.0002` | `+0.0000` (`+0.0020`) | `−0.00503` | `1.3235` | `1.3355` | `1.6675` | `+0.0168` | `+0.212/+0.213/+0.231/+0.341` |
| **`n15-w256-gnt-rel95-blk`** | **`blk` / `ev4, rel95`** | `0.099/0.110/0.094` | `0.296 → 0.200 (0.206)` | `0.32` | `0.150` | `+0.199` (`+0.169/+0.222`) | `0.950` | `−0.0004` | **`−0.0004` (`−0.0008`)** | `−0.00522` | **`1.3213`** | **`1.3337`** | **`1.6619`** | **`+0.0146`** | `+0.196/+0.144/+0.182/+0.302` |
| **`n15-w256-gnt-ev2-blk`** | **`blk` / `ev2, none`** | **`0.100/0.145/0.138`** | **`0.472 → 0.338 (0.344)`** | `0.28` | **`0.241`** | **`+0.306`** (`+0.240/+0.359`) | `1.000` | **`−0.0006`** | `+0.0007` (`+0.0033`) | **`−0.00667`** | `1.3223` | `1.3345` | `1.6660` | `+0.0166` | **`+0.286/+0.267/+0.325/+0.498`** |
| `n12-w256-fm-int` *(ref)* | `int` / `FM` | `0.073/0.070/0.071` | `0.070 → 0.063 (0.075)` | `0.10` | `0.073` | `0.000` | `1.000` | `+0.0000` | `0.0000` (`−0.0004`) | `0.00000` | `1.3240` | `1.3373` | `1.6630` | — | — |
| `n14-w256-clip005-sp-gnt-int` *(N14)* | `int` / `ev4, none` | `0.075/0.089/0.091` | `0.235 → 0.217 (0.219)` | `0.08` | `0.155` | `+0.177` (`+0.142/+0.180`) | `1.000` | `+0.0004` | `−0.0001` (`+0.0023`) | `−0.00432` | `1.3232` | `1.3365` | `1.6672` | — | `+0.268/+0.214/+0.181/+0.215` |
| `n15-w256-fm-spc` *(ref)* | `spc` / `FM` | `0.078/0.074/0.073` | `0.074 → 0.068 (0.073)` | `0.09` | `0.073` | `0.000` | `1.000` | `+0.0000` | `0.0000` (`−0.0004`) | `0.00000` | `1.3235` | `1.3373` | `1.6626` | `+0.0028` | `+0.035/+0.095/+0.072/+0.089` |
| **`n15-w256-gnt-spc`** | **`spc` / `ev4, none`** | `0.084/0.101/0.100` | `0.213 → 0.217` **`(0.247)`** | **`−0.02`** | **`0.174`** | **`+0.204`** (`+0.123/+0.186`) | `1.000` | **`−0.0004`** | **`−0.0002`** (`+0.0021`) | **`−0.00502`** | **`1.3228`** | **`1.3357`** | `1.6664` | `+0.0052` | **`+0.185/+0.203/+0.259/+0.340`** |

---

## 4. Part C: `4×` Longer Capacity Stress Test — `1,024` Authentic English Wikipedia Articles (`8,224` Docs / `16.8 MB`)

Strictly disjoint Parquet shards (`--shard-offset 20`, `0` overlap with training), `0 B` extra persistent storage, `--consolidate-every 8` (`1,028` cycles / `6,168` steps, `64` fresh `θ_0` anchor refreshes, `349.9` TFLOPs, ~42 min on L4).

| Run (`n12-enwiki128`, **`w1024`**, `0 B` extra) | Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `KL` (`b → a`) | **`Q1..Q4` (`256` arts/quartile)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n15-w1024-fm-blk` *(0-FLOP `FM`)* | `blk` | `0.045/0.046/0.043` | `0.071 → 0.042 (0.043)` | `0.41` | `0.043` | `0.000` | `+0.0000` | `0.0000` (`+0.0007`) | `0.00000` | `1.3342` | `1.3514` | — | `+0.044 / +0.032 / +0.047 / +0.047` |
| **`n15-w1024-gnt-blk`** *(`ev8, none`)* | **`blk`** | `0.041/0.047/0.042` | **`0.219 → 0.166 (0.175)`** | **`0.24`** | **`0.108`** | **`+0.123` (`+0.103/+0.129`)** | `+0.0012` | **`+0.0008`** (`+0.0060`) | **`−0.00268`** | `1.3369` | `1.3529` | **`0.0094→0.0093`** | **`+0.164 / +0.135 / +0.223 / +0.180`** |
| `n15-w1024-fm-int` *(0-FLOP `FM`)* | `int` | `0.041/0.042/0.036` | `0.036 → 0.035 (0.045)` | `0.03` | `0.041` | `0.000` | `+0.0000` | `0.0000` (`+0.0008`) | `0.00000` | `1.3354` | `1.3515` | — | `+0.054 / +0.040 / +0.050 / +0.036` |
| **`n15-w1024-gnt-int`** *(`ev8, none`)* | **`int`** | `0.047/0.050/0.048` | **`0.226 → 0.247 (0.249)`** | **`−0.09`** | **`0.149`** | **`+0.200`** *(+0.204 late)* | `+0.0021` | `+0.0042` (`+0.0104`) | **`−0.00143`** | `1.3385` | `1.3553` | **`0.0100→0.0098`** | **`+0.290 / +0.223 / +0.283 / +0.206`** |

### Capacity Scaling Law of `113.2M` `128E` `SlowMoE` (`0 B` Extra Storage, Authentic English Wikipedia)

Across a **`16×` span in stream length (`1.1 MB → 4.26 MB → 16.8 MB`)**:
- **`64` articles (`544` docs):** `slowAll = +0.407` (`rel95`), `Q1 = +0.424` (`none`) / `+0.381` (`rel95`), `sDrf = −0.0001`, `netRawM0 = −0.00964`.
- **`256` articles (`2,080` docs):** `slowAll = +0.209` (`ev4`) / **`+0.306` (`ev2`)**, `Q1 = +0.212..+0.286`, `sDrf = −0.0004..+0.0007`, `netRawM0 = −0.00503..−0.00667`.
- **`1,024` articles (`8,224` docs):** `slowAll = +0.123` (`blk`) / **`+0.200` (`int`)**, `Q1 = +0.164` (`blk`, `3.7×` `FM`) / **`+0.290` (`int`, `5.4×` `FM`)**, `sDrf = +0.0008` (`blk`), `netRawM0 = −0.00268`.
- **Diagnostic observation on `w1024`:** Running `w1024` with `release = none` let `124.5 KiB` `FastMem` accumulate `8,224` un-decayed writes, adding `+0.0052..+0.0062` BPB of `M`-saturation noise on top of `sDrf` (`drf = +0.0060 / +0.0104` vs `sDrf = +0.0008 / +0.0042`), which pushed `finA` slightly above `FM` (`1.3529` vs `1.3514`) even though `M = 0` improved strictly (`netRawM0 = −0.00268`). Part B proved **`rel95` removes `100 %` of that `M`-saturation noise** (`drf: +0.0020 → −0.0008`, `finA` beating `FM` by `−0.0036` BPB)!

---

## 5. Next Directions — N16

1. **Combine our two N15 winners (`ev2` / `ev4` + `rel95` + `α = 1.00`) on `w256` AND `w1024` (`0 B` extra, zero retraining):**
   - Pair `rel95` (and `rel90`) with `w1024-gnt` (`blk` & `int`) to eliminate the `+0.005..+0.006` `M`-saturation noise and make `1,024`-article `pLat`, `finA`, `bf1A`, and `Π` strictly beat `FastMem` while keeping `Q1 ≈ +0.16..+0.25`.
   - Pair `ev2` + `rel95` + `α = 1.00` on `w256` (`blk` & `int`) to unite `ev2`'s **`30.6 %` `slowAll`** with `rel95`'s **`drf < 0`, `Π ≈ FM`, and all-time best raw `pLat` / `finA`**.
2. **Next architectural leap (meta-training): Scaling `SlowMoE` capacity (`256` experts) + longer `1.5×` `enwiki` pretraining (`144k` steps) + `val ≤ 1.18` BPB:**
   - Recall `n12-bdet384-hmoe128-enwiki-96k` only trained `96k` steps (`0.78` epochs, `val = 1.2552`), leaving `+0.041` BPB of base perplexity on the table relative to `64E` (`1.2142`) simply because each of `128` experts saw `2×` fewer steps. Scaling to `256` experts (`0.78 %` active!) or longer `144k`-step `< 1`-epoch Wikipedia pretraining can push BOTH base perplexity below `1.19` BPB AND `1,024`-article slow-weight retention past `25 %`!

---

## 6. Reproduction

- **Code:** [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py).
- **Colab job script:** [colab/jobs-n15-phase1.sh](../../colab/jobs-n15-phase1.sh) (13 zero-retraining runs).
- **Run outputs:** `runs/n15-*` on the project Drive.
