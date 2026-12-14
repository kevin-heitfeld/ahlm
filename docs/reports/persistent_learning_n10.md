# Long-horizon continual learning across 256 English Wikipedia articles & sub-1.20 BPB scaling (N10)

*AHLM research report — December 2026 (N10, Phases 1–2; 18 Colab L4 runs; commits `4244508`, `3ce0be1`)*

---

## Summary

Milestones **N7–N9** ([persistent_learning_n7.md](persistent_learning_n7.md),
[persistent_learning_n8.md](persistent_learning_n8.md),
[persistent_learning_n9.md](persistent_learning_n9.md)) established zero-storage, zero-forgetting,
net-raw-positive slow-weight continual learning past `20 %` (`slowEnd = +0.160 / +0.197 / +0.223`,
`0 B` extra storage) on `64` recurring Wikipedia articles (`544` docs) using `B-det 2/6/2 (d = 384)`
+ `81.5M` Hybrid Topic + Local `SlowMoE 64×2×256`. Two major questions remained:

1. **Base perplexity vs. `FastMem` strength:** At `48k` steps, `hmoe64` was under-trained
   (`val = 1.2470` vs N7's `32`-expert `1.2108`). Can longer pretraining reclaim `val ≤ 1.20` BPB
   without sacrificing `FastMem`?
2. **`4×` long-horizon stress test (`256` Wikipedia articles / `2,080` documents, `4.26 MB` of
   unmodified real English):** On `64` articles, `124.5 KiB` `FastMem` alone still held
   `η(end) = 0.190`. Over **`4×` more articles (`256` recurring worlds, `2,080` docs)**, does
   `FastMem` saturate while zero-storage `SlowMoE` dream consolidation preserves the oldest
   articles without forgetting or drift — and does `FastMem` release handoff (`--release-mode
   uniform`) improve plasticity and short-range recall?

Milestone **N10** answered all of these across **two phases (18 NVIDIA L4 runs)** on a strictly
disjoint `nt-wiki-long` package (`196,608` train windows strictly disjoint from **both** `256`-world
`nt-wiki-long` and `64`-world `nt-wiki`):

| Question | Result | Status |
|---|---|---|
| **Sub-`1.20` BPB scaling of `B-det 2/6/2 + Hybrid SlowMoE 64×2×256`** | `n10-bdet384-hmoe64-96k` (`81.5M`, `23.26` MFLOP/B) hits **`best_val = 1.1943` BPB** (first model in AHLM below `1.20` BPB, `−0.1505` BPB vs Flat!) and `g4_share = 0.714`, with **`val = 1.1991` BPB AND `η_mem(1..64) = 0.202–0.221`** simultaneously at step `78k`. | **New AHLM BPB record** |
| **Meta-training overfitting & `FastMem`-atrophy boundary** | Continuing `wd = 0.10` from `78k → 96k` steps causes training-article memorization (`train 0.84` vs `val 1.2080`), atrophying online `FastMem` `7×` (`0.209 → 0.029`). Raising `wd = 0.15` over `68k` steps + automatic `best_params.bin` (`n10p2-bdet384-hmoe64-68k`) eliminates overfitting (`val = best_val = 1.2468`) and achieves an **all-time high long-range `FastMem` (`η_mem(K = 4/16/64) = 0.306 / 0.289 / 0.253`, `+59 %` at `K = 64` vs N8!)**. | **Root cause identified & cured** |
| **Core two-timescale proof across `256` Wikipedia articles (`2,080` docs, `0 B` extra)** | On `n10p2-68k`, `0`-FLOP `124.5 KiB` `FastMem` **saturates `7.5×`** from newest to oldest quartile (`Q4 +0.098 → Q1 +0.013`). Zero-storage **`dream-a100`** (`0 B` stored docs/cues/tags) holds **completely flat retention across the first 192 articles (`Q1 = +0.099, Q2 = +0.093, Q3 = +0.099` — `7.6×` `FastMem` on `Q1`!)**, **`slowEnd = +0.072` with zero temporal forgetting (`early +0.079 > late +0.062`)**, **`sDrf = +0.0002`** after **6,240 gradient steps**, strict net raw `M = 0` improvement (`−0.00071` BPB), `ctxD = +0.0007`, and **better plasticity `Π` (`+0.0244` vs `+0.0258`)**. | **Decisive `4×` long-horizon proof** |
| **`FastMem` release handoff (`rel90`: `keep = 0.90` every 4 docs) across `2,080` docs** | Across **both** `96k` and `68k` checkpoints, releasing `FastMem` smoothly wins **every raw BPB metric (`pLat`, `tauA`, `endA`, `finA`, `bf1A`), best plasticity `Π` (`+0.0239` vs `+0.0258`), and highest short/mid-range episodic recall (`η(1) = 0.405` = `2.7×` `FastMem`, `η(16) = 0.200`)** at `ctxD = +0.0000`, `drf = −0.0029`, while trading off `Q1..Q3` under `a075` (pointing to pairing `a100 + rel90`). | **Strong raw-BPB & plasticity win** |

---

## 1. Infrastructure Additions

Implemented in [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py),
[src/model/train.zig](../../src/model/train.zig), [src/model/online.zig](../../src/model/online.zig),
and [src/main.zig](../../src/main.zig) (commits `4244508`, `3ce0be1`):

- **Zero-leakage `nt-wiki-long` (`256` recurring worlds / `2,080` docs):** Added `--blocked-cp-every 8`
  to emit `32` evenly spaced blocked checkpoints across `256` recurring articles (`1,024` recurring
  held-out probes, ~2.5 min probe eval on L4). Because `nt-wiki-long` reserves `2 × 256 = 512` long
  articles + episodic/control/filler pools before building `train_pool` (`196,608` windows) under
  deterministic master seed `42`, its training set is **100 % strictly disjoint** from **both**
  `nt-wiki-long` (`256` worlds) and standard `nt-wiki` (`64` worlds).
- **Automatic `best_params.bin` checkpointing & `online --params`:** `train.zig` writes
  `runs/<name>/best_params.bin` whenever `val_bpb < best_val_bpb` (synced to Drive during auto-resume),
  and `online` accepts `--params FILE` to evaluate directly from peak validation weights.

---

## 2. Meta-Training Results & the Overfitting / `FastMem`-Atrophy Boundary

| Model (`81.49M` Hybrid `SlowMoE 64×2×256`) | Steps / `wd` | MF/B (`B/c`) | `val` BPB (`best`) | `g4` Share | **`η_mem (K = 1 / 4 / 16 / 64)`** | `β_hdr / β_body` | Online `w64` `FM` `η(1)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `n8-bdet384-hmoe64-wiki` *(N8)* | `48k` / `0.10` | `23.31` (`3.78`) | `1.2470` (`1.2451`) | `0.627` | `0.263 / 0.258 / 0.225 / 0.159` | `0.1064 / 0.0096` | `0.209` |
| `n10-bdet384-hmoe64-96k` *(at step `78k`)* | `78k` / `0.10` | `23.26` (`3.83`) | **`1.1991`** | **`0.772`** | `0.202 / 0.221 / 0.218 / 0.191` | `0.1408 / 0.0198` | — |
| `n10-bdet384-hmoe64-96k` *(final `96k`)* | `96k` / `0.10` | `23.26` (`3.81`) | `1.2080` (**`1.1943`**) | `0.714` | `0.101 / 0.118 / 0.108 / 0.098` | `0.1034 / 0.0070` | `0.029` |
| **`n10p2-bdet384-hmoe64-68k`** *(N10 P2)* | **`68k` / `0.15`** | **`22.99`** (`3.92`) | `1.2468` (`1.2468`) | — | **`0.222 / 0.306 / 0.289 / 0.253`** | **`0.1323 / 0.0113`** | **`0.174`** |

**Mechanistic finding:** During steps `80k–96k` of `n10-96k` (`~3` passes over the `~16k` unique
training articles), `train_bpb` fell to `0.84` vs `val = 1.2080` (`+0.0137` BPB rebound past
`best_val = 1.1943`). As `SlowMoE` memorized training articles directly, it stopped relying on
`FastMem`, halving `val η_mem` (`0.202 → 0.101`) and cutting online `FastMem` `7×` (`0.209 → 0.029`).
Raising weight decay to `wd = 0.15` over `68k` steps (`n10p2-68k`) eliminated overfitting completely
and achieved our **strongest-ever long-range `FastMem` (`η_mem(K = 64) = 0.253`, `+59 %` over N8)**
— while trading off base-perplexity convergence speed (`1.2468` vs `1.1991` at `78k` with `wd = 0.10`).

---

## 3. Phase 2 Online Results: Clean `68k` (`wd = 0.15`, `best_params.bin`) on `w64` & `w256`

All consolidation runs use zero-storage `BOS` dreaming (`--replay-mode dream-cur --cur-per-step
--consolidate-scope main-moe --dream-cfg 0.0`, `stored_bytes == 124.5 KiB` `FastMem` only, `+0 B`
extra; `every = 2` on `w64`, `every = 4` on `w256`).

### 3.1 `256`-Article Quartile Retention Curve (`2,080` Docs, `M + θ` at Final Checkpoint)

| Run (`n10p2-bdet384-hmoe64-68k`, `0 B` extra) | **`Q1` (oldest 1–64)** | `Q2` (65–128) | `Q3` (129–192) | `Q4` (newest 193–256) | **`slowEnd` (`e / l`)** | **`sDrf`** | **Net Raw `M=0`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w256-fm-blk` (`0`-FLOP `124.5 KiB` `FastMem`) | `+0.013` *(7.5× decay)* | `+0.030` | `+0.042` | `+0.098` | `0.000` | `0.0000` | `0.00000` |
| `w256-dream-a075-blk` (`a075, anc=2@4`) | **`+0.069`** (`5.3×` FM) | `+0.052` | `+0.070` | `+0.139` | `+0.011` (`+0.016/+0.006`) | **`−0.0018`** | **`−0.00192`** |
| `w256-dream-noanc-blk` (`a075, 0` anchors!) | **`+0.071`** (`5.5×` FM) | `+0.077` | `+0.078` | `+0.133` | `+0.005` (`+0.015/−0.006`) | **`−0.0025`** | **`−0.00252`** |
| **`w256-dream-a100-blk`** (`a100, anc=2@4`) | **`+0.099`** (**`7.6×` FM!**) | **`+0.093`** | **`+0.099`** | **`+0.145`** | **`+0.072` (`+0.079/+0.062`)** | **`+0.0002`** | **`−0.00071`** |
| `w256-dream-rel90-blk` (`a075 + FM release 0.90`) | `+0.049` (`3.8×` FM) | `+0.016` | `+0.016` | `+0.084` | `−0.026` (`−0.020/−0.034`) | **`−0.0022`** | **`−0.00188`** |

### 3.2 Complete Phase 2 Online Metrics (`w64` & `w256`)

| Run (`n10p2-bdet384-hmoe64-68k`) | `S` | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | `slowEnd` (`e / l`) | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Π` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w64-fm-blk` (`0`-FLOP `FM`) | 544 | `0.174 / 0.180 / 0.155` | `0.180 → 0.147` | 0.151 | `0.000` | `+0.0000` | `0.0000` (`−0.0025`) | `0.00000` | 1.3577 | 1.3851 | 1.7554 | `+0.0326` |
| **`w64-dream-a075-blk`** | 544 | **`0.433`** `/ 0.162 / 0.123` | **`0.322 → 0.225`** | **0.174** | **`+0.049`** (`+0.059/+0.032`) | **`−0.0001`** | **`−0.0013`** (`−0.0015`) | **`−0.00196`** | 1.3560 | 1.3852 | 1.7349 | `+0.0340` |
| `w64-dream-noanc-blk` (`0` anc) | 544 | **`0.434`** `/ 0.143 / 0.118` | `0.354 → 0.215` | 0.166 | `+0.039` (`+0.049/+0.025`) | `+0.0003` | **`−0.0019`** (`−0.0012`) | **`−0.00241`** | **1.3559** | 1.3856 | **1.7340** | `+0.0341` |
| `w256-fm-blk` (`0`-FLOP `FM`) | 2080 | `0.151 / 0.148 / 0.125` | `0.105 → 0.046` | 0.085 | `0.000` | `+0.0000` | `0.0000` (`−0.0026`) | `0.00000` | 1.3760 | 1.3945 | 1.7532 | `+0.0258` |
| `w256-dream-a075-blk` | 2080 | `0.345 / 0.156 / 0.134` | `0.180 → 0.083` | 0.108 | `+0.011` (`+0.016/+0.006`) | **`−0.0000`** | **`−0.0018`** (`−0.0020`) | **`−0.00192`** | 1.3734 | 1.3946 | 1.7415 | `+0.0245` |
| `w256-dream-noanc-blk` (`0` anc) | 2080 | `0.336 / 0.151 / 0.123` | `0.188 → 0.090` | 0.106 | `+0.005` (`+0.015/−0.006`) | `+0.0003` | **`−0.0025`** (`−0.0017`) | **`−0.00252`** | 1.3735 | 1.3948 | 1.7421 | `+0.0249` |
| **`w256-dream-a100-blk`** | 2080 | `0.331 / 0.168 / 0.121` | **`0.218 → 0.109`** | **0.115** | **`+0.072`** (`+0.079/+0.062`) | `+0.0007` | **`+0.0002`** (`−0.0009`) | **`−0.00071`** | 1.3740 | 1.3953 | 1.7422 | `+0.0244` |
| **`w256-dream-rel90-blk`** *(handoff)* | 2080 | **`0.405 / 0.200`** `/ 0.066` | `0.186 → 0.042` | 0.054 | `−0.026` (`−0.020/−0.034`) | **`+0.0000`** | **`−0.0022`** (`−0.0029`) | **`−0.00188`** | **1.3726** | **1.3943** | **1.7402** | **`+0.0239`** |

---

## 4. Phase 1 Online Results: Sub-`1.20` BPB `96k` Checkpoint (`wd = 0.10`, Final Weights)

Because final `96k` weights carried `+0.0137` BPB late-epoch overfitting (`1.1943 → 1.2080`), online
regularization at `a075` smoothed away general-English overfitting (`sDrf = −0.0043..−0.0051` BPB),
producing **massive raw-BPB gains** (`pLat = 1.2945`, `bf1A = 1.6943 = −0.0279` BPB vs `FM`,
`w256 rel90 pLat = 1.3128`, `Π = +0.0270`) while masking paired `slowEnd` behind the large `never`
improvement (`sDrf = −0.0051` vs raw `M = 0` gain `−0.00393`):

| Run (`n10-bdet384-hmoe64-96k`) | `S` | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | `slowEnd` (`e / l`) | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Π` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w64-fm-blk` | 544 | `0.029 / 0.032 / 0.036` | `0.109 → 0.090` | 0.063 | `0.000` | `+0.0000` | `0.0000` (`−0.0012`) | `0.00000` | 1.2992 | 1.3292 | 1.7222 | `+0.0371` |
| **`w64-dream-a075-blk`** | 544 | **`0.154`** `/ 0.066 / 0.045` | `0.165 → 0.074` | 0.060 | `−0.045` (`−0.041/−0.047`) | **`−0.0015`** | **`−0.0043`** (`−0.0041`) | **`−0.00353`** | **1.2945** | **1.3265** | **1.6943** | `+0.0371` |
| `w64-dream-noanc-blk` | 544 | `0.153 / 0.035 / 0.034` | `0.245 → 0.202` | **0.118** | `+0.106` (`+0.149/+0.056`) | `+0.0040` | `+0.0085` (`+0.0095`) | `+0.00667` | 1.3027 | 1.3379 | 1.7022 | `+0.0404` |
| `w256-fm-blk` | 2080 | `0.025 / 0.023 / 0.018` | `0.103 → 0.075` | 0.046 | `0.000` | `+0.0000` | `0.0000` (`−0.0010`) | `0.00000` | 1.3178 | 1.3377 | 1.7207 | `+0.0282` |
| `w256-dream-a075-blk` | 2080 | `0.112 / 0.067 / 0.033` | `0.117 → 0.040` | 0.037 | `−0.062` (`−0.068/−0.057`) | **`−0.0013`** | **`−0.0051`** (`−0.0040`) | **`−0.00393`** | 1.3138 | 1.3354 | **1.7035** | `+0.0278` |
| **`w256-dream-rel90-blk`** | 2080 | **`0.120 / 0.084 / 0.034`** | `0.075 → −0.030` | 0.002 | `−0.065` (`−0.072/−0.059`) | **`−0.0012`** | **`−0.0047`** (`−0.0055`) | **`−0.00348`** | **1.3128** | **1.3352** | **1.7035** | **`+0.0270`** |
| `w256-dream-noanc-blk` | 2080 | `0.109 / 0.024 / 0.010` | `0.215 → 0.167` | 0.088 | `+0.068` (`+0.064/+0.075`) | `+0.0030` | `+0.0058` (`+0.0078`) | `+0.00454` | 1.3232 | 1.3447 | 1.7141 | `+0.0297` |
| `w256-dream-a100-blk` | 2080 | `0.096 / 0.075 / 0.026` | `0.155 → 0.205` | **0.116** | `+0.123` (`+0.111/+0.141`) | `+0.0047` | `+0.0133` (`+0.0131`) | `+0.01099` | 1.3278 | 1.3494 | 1.7172 | `+0.0293` |

---

## 5. Complete Natural-Text Continual Learning Arc (N6 → N10)

| Milestone | Model & Extra Storage | Stream (`S` docs) | `val` BPB | Clean `slowEnd` (`M=0`) | `early / late` | `ctxD` | `sDrf` | Net Raw `M=0` | `η(end)` (`M+θ`) | `bf1A` vs `FM` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **N6** | `B-det 2/3/2` (`3.5M`, dense, `8 B` tags) | `64` arts (`544`) | `1.4254` | `0.000` | `0.00 / 0.00` | `+0.0008` | `+0.0023` | `+0.00230` | `0.078` | `−0.0020` |
| **N7** | `B-det 2/6/2` (`42.0M`, `32×2×192`, `48 B` cues) | `64` arts (`544`) | `1.2108` | `+0.030` | `+0.030 / +0.027` | `+0.0003` | `−0.0006` | `−0.00100` | `0.078` | `−0.0156` |
| **N8** | `B-det 2/6/2` (`81.5M`, Hybrid `64×2×256`, `48 B` cues) | `64` arts (`544`) | `1.2470` | `+0.114` | `+0.129 / +0.096` | `+0.0004` | `+0.0009` | `−0.00078` | `0.289` | `−0.0227` |
| **N9** | `dream-cur` (`a075 / noanc / a100`, **`0 B` extra**) | `64` arts (`544`) | `1.2470` | **`+0.160 / +0.197 / +0.223`** | **`+0.246 / +0.200`** | `+0.0006` | `+0.0003` | **`−0.00206`** | **`0.363`** | **`−0.0251`** |
| **N10 (Scale)** | `96k` `hmoe64` (`dream-a075`, **`0 B` extra**) | `64` arts (`544`) | **`1.1943`** *(best)* | — *(de-overfit)* | — | **`−0.0015`** | **`−0.0043`** | **`−0.00353`** | `0.074` | **`−0.0279`** |
| **N10 (`4×` Horizon)** | `68k` `hmoe64` (`dream-a100`, **`0 B` extra**) | **`256` arts (`2,080`)** | `1.2468` | **`+0.072`** (`Q1 = 7.6×` FM!) | **`+0.079 / +0.062`** | `+0.0007` | **`+0.0002`** | **`−0.00071`** | **`0.109`** | `−0.0110` |
| **N10 (`4×` Handoff)** | `68k` `hmoe64` (`dream-rel90`, **`0 B` extra**) | **`256` arts (`2,080`)** | `1.2468` | `−0.026` *(FM `η(1)=0.405`)* | — | **`+0.0000`** | **`−0.0022`** | **`−0.00188`** | `0.042` | **`−0.0130`** |

---

## 6. Reproduction

- **Code:** [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py),
  [src/model/train.zig](../../src/model/train.zig), [src/model/online.zig](../../src/model/online.zig),
  [src/main.zig](../../src/main.zig).
- **Colab job scripts:**
  [colab/jobs-n10-phase1.sh](../../colab/jobs-n10-phase1.sh) (`96k` meta-train + 8 online runs),
  [colab/jobs-n10-phase2.sh](../../colab/jobs-n10-phase2.sh) (`68k` `wd = 0.15` `best_params.bin` + 8 online runs).
- **Run outputs:** `runs/n10-*` and `runs/n10p2-*` on the project Drive.
