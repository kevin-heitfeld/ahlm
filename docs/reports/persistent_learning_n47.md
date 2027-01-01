# Persistent Learning N47 / N47b — `2×` Faster & Self-Stabilized `HPGM` and Track 1 + Track 2 CLS Backbone Unification (`--l1-cls`)

> **Date:** 2026-12-31 – 2027-01-01
> **Commits:**
> - `d54d7c2` (**N47**): `2×` faster `HPGM` (parallel intra-segment scan, segment-packed `main`, $O(T)$ KV-cached prior generation), `HPGM + FastMem + SlowMoE` CLS wiring, and `L = 2 B-det + FastMem + SlowMoE` baseline.
> - `f2a4b45` (**N47b**): Smooth self-stabilizing `HPGM` boundary rate penalty (`--rate-weight`, zero dual-ascent bang-bang oscillation, no external `--ends-from`) and Hybrid L1-CLS + L2-Global `B-det` (`--l1-cls`: L2 global attention in `main`, L1 `FastMem` before `dec2`, L1 `SlowMoE` inside `dec2`).
> **Job scripts:** [colab/jobs-n47-track12-merge.sh](../../colab/jobs-n47-track12-merge.sh), [colab/jobs-n47b-unified-cls.sh](../../colab/jobs-n47b-unified-cls.sh).
> **Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores.

---

## 1. Motivation: Merging Track 1 (Hierarchies) and Track 2 (3-Timescale CLS)

Prior to N47, AHLM's two tracks lived in separate backbones:

- **Track 1 (Hierarchies, N44–N45b):** Balanced discrete `HPGM` (`1.5727` ELBO / `1.5263` `IWAE64` on `32 KiB` books) and `L = 2` `B-det` (`--pool-gate`, `--dec-window 256`, `--mid-window 64`) beat `Flat W = 1024` on `32 KiB` books and Python code at `~30%` fewer FLOPs, but ran **without** `FastMem` or `SlowMoE`, and `HPGM` ran at half the throughput of `B-det` (`206 kB/s` vs `541 kB/s`) with $O(T^2)$ prior generation and external `--ends-from` teacher boundaries.
- **Track 2 (3-Timescale CLS, N16–N46d):** `FastMem`, `SlowMoE`, `AddonMoE`, `EpisodicStore`, and `MemController` achieved all-time continual-learning records on `L = 1` `B-det` (`459.6M` `n46`), where global attention still scales quadratically over `~T / 4` L1 chunks (`~8,192` tokens at `32 KiB`).

N47 and N47b execute **Direction 2 (Merge Track 1 and Track 2 into One Next-Gen Backbone)** in two phases:
1. **N47:** Eliminate `HPGM`'s throughput bottleneck (`2×` faster GPU training + $O(T)$ KV-cached prior generation), test `HPGM` scaling to `d = 512` (`K = 128`), and build the first apples-to-apples multi-domain `WorldStream` (`nt-n47-multimix-120k`, `d = 384`, `FastMem + SlowMoE`) shootout between `L = 1 B-det`, `L = 2 B-det`, and `HPGM`.
2. **N47b:** Fix both root-cause bottlenecks discovered in N47 — (a) `HPGM`'s undamped boundary dual-ascent oscillation via a smooth quadratic rate penalty (`--rate-weight`), and (b) `L = 2 B-det`'s `~16–27 B` L2 super-chunk entity bottleneck via **Hybrid L1-CLS + L2-Global (`--l1-cls`)** — and verify online continual learning + recall on unseen EnWiki `256w` and long-context `32 KiB` Books.

---

## 2. Engineering & Algorithmic Changes

### 2.1 `2×` Faster `HPGM` & $O(T)$ KV-Cached Prior Generation (N47, `d54d7c2`)

1. **Segment-Packed `main` Trunk (`hpgm_pack_segments` / `hpgm_unpack_segments`):**
   - Previously, `HPGM`'s `main` transformer ran over the full byte sequence length `T` with masked padding positions. Packing active segment ends into a contiguous `[B, S_max, d]` buffer (`S_max ≈ T / 4..5`) cuts `main` GEMM and attention compute by `~4×` while keeping exact `segment_scan` causality.
2. **Parallel Prefix Scan & Batched Segment Operations:**
   - Replaced serial per-position segment indexing with warp/block-parallel scans in [kernels.cu](../../src/model/kernels.cu) and wired `FastMem` + `SlowMoE` cleanly into `HPGM`'s packed `main` stack ([hpgm.zig](../../src/model/hpgm.zig), [hpgm_config.zig](../../src/model/hpgm_config.zig)).
3. **$O(T)$ KV-Cached Unconditional Prior Sampling:**
   - Added `HpgmKvCache` and `generatePriorKv` in [hpgm.zig](../../src/model/hpgm.zig) so unconditional prior sampling (`ahlm-bench generate`) caches `enc`, `main`, and `dec` K/V states incrementally instead of recomputing $O(T^2)$ full prefixes. Verified exact logit parity against the full forward pass locally on RTX 3050 Ti.

### 2.2 Smooth Self-Stabilizing `HPGM` Rate Control (N47b, `f2a4b45`)

- **N47 Failure Mode:** Without an external `--ends-from` teacher checkpoint on `WorldStream`, `HPGM`'s integral dual ascent (`rate_lr = 0.02`, `mu += rate_lr * (rate - target_rate)`) exhibited severe **bang-bang limit cycles**: `mu` oscillated between `-11.5` and `+8.7`, slamming mean segment length back and forth between `1.00 B/seg` and `16.00 B/seg` and destroying `val_bpb` (`1.7313`).
- **N47b Fix (`--rate-weight`, `--rate-lr 0.0`, `--boundary-freeze 0.10`):**
  - Replaced undamped integral dual ascent with a smooth, stateless quadratic rate penalty $\frac{\lambda_r}{2}(\bar{m} - r_{\text{target}})^2$ whose exact analytical per-boundary derivative $\mu_{\text{eff}} = \lambda_r (\bar{m} - r_{\text{target}})$ feeds directly into `hpgm_train_cost` without any laggy accumulator state.
  - Combined with `--boundary-freeze 0.10` (short initial uniform-rate warmup so `enc`/`main`/`dec` stabilize before boundaries move) and `--dec-window 8`, this requires **zero external teacher checkpoint** (`--ends-from ""`).

### 2.3 Hybrid L1-CLS + L2-Global `B-det` (`--l1-cls`, N47b, `f2a4b45`)

- **N47 Failure Mode:** Standard `L = 2 B-det` (`n47-cls-bdet2-d384-pgate-fm-moe64`) ran `FastMem` and `SlowMoE` inside the `main` L2 trunk (`~26.6 B/chunk2`). Because a single `26.6 B` L2 super-chunk merges `~5–6` words, `FastMem` could not isolate individual entity keys (`β_hdr/body = 0.0006/0.0007`, `0.8×`, `η_mem ≈ 0.000`), and `G4` in-context entity gain collapsed (`+0.0758` vs `L = 1` `+0.7773`).
- **N47b Fix (`--l1-cls` in [bdet.zig](../../src/model/bdet.zig), [bdet_config.zig](../../src/model/bdet_config.zig), [stack.zig](../../src/model/stack.zig), [online.zig](../../src/model/online.zig)):**
  - **L2 `main` trunk** handles ultra-cheap **global long-range context** over `~T / 16` L2 super-chunks (`O((T/16)^2)` attention, `16×` fewer global tokens than `L = 1`).
  - **L1 `dec2` trunk** (operating at word/morpheme granularity, `~4.4 B/chunk1`, with local window `--dec2-window 128`) hosts **both CLS memory timescales**:
    1. **L1 `FastMem`** runs immediately before `dec2` (`l1_mem`), reading/writing entity keys at `~4 B` resolution.
    2. **L1 `SlowMoE`** replaces the FFN inside `dec2` (`dec2_layers`), with full `KvCache`, `forwardPrefillKv`, `online` `--consolidate-scope main-moe`, and active-expert fused AdamW support.

---

## 3. Experimental Results

### 3.1 `2×` Faster `HPGM` on `32 KiB` PG-19 Books & `d = 512` Scaling (`16 KiB` Books)

#### A. `32 KiB` PG-19 Books Throughput & Parity (`nt-long32-books`, `d = 256`, `12k` steps, `K = 64`)

| Run | Arch | Params | Inf `MF/B` | Wall Time (`kB/s`) | Val ELBO | **`IWAE(64)`** | `far_recur` | `B/seg` | Active Codes (`H_map / H_max`) | Prior Gen (`Ref BPB` / UTF-8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `n45b-books32-hpgm-cat64-bal05` | Unpacked `HPGM` | `5.01M` | `5.22` | `7,633 s` (`206.1 kB/s`) | `1.5727` | `1.5263` | `1.8019` | `5.32` | `64/64` (`5.51 / 6.00 b`) | `1.9332` / `100%` ($O(T^2)$) |
| **`n47-books32-hpgm-fast-d256-k64`** | **Fast Packed `HPGM`** | `5.01M` | `5.22` | **`3,810 s` (`412.8 kB/s`, `2.00×`!)** | `1.5779` | **`1.5342`** | `1.8071` | `5.42` | **`64/64` (`5.36 / 6.00 b`)** | **`1.9640` / `100%` ($O(T)$ KV)** |

- Steady-state training throughput reaches **`428 kB/s`** (`2.00×` end-to-end speedup over N45b: `7,633 s → 3,810 s`) while matching N45b's `5.22 MF/B`, `64/64` active discrete codes, `~1.53` `IWAE(64)`, and `100%` valid UTF-8 $O(T)$ KV-cached prior samples.

#### B. First `d = 512` `HPGM` vs `L = 2 B-det+pgate` (`nt-long16-books`, `10k` steps, `20M` params)

| Run | Arch | Params | Inf `MF/B` | Wall Time (`kB/s`) | Val BPB (Best) | `near_recur` | **`far_recur`** | `near_start` | Units / Codes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `n47-books16-bdet2-d512-pgate` | `L = 2 B-det + pgate` (`dw=128, mw=64`) | `20.19M` | `18.62` | `2,243 s` (`292.2 kB/s`) | `1.6719` (`1.6122`) | `2.1287` | `1.9289` | `1.8504` | `3.96 B/c1`, `16.53 B/c2` |
| **`n47-books16-hpgm-d512-k128`** | **Fast `HPGM` (`K = 128`, `bal=0.5`)** | **`19.62M`** | **`17.11` (`−8.1%`)** | `3,399 s` (`192.8 kB/s`) | **`1.6200` (`1.5889`)** (**`−0.0519`!**) | **`2.0296`** | **`1.8042` (`−0.1246`!)** | **`1.7697`** | `5.20 B/seg`, `124/128` codes (`R_z = 0.0719`) |

- Scaling `HPGM` `4×` in parameters (`5M → 19.62M`, `d = 512, K = 128`) **widens its lead** over `L = 2 B-det+pgate`: **`−0.0519` BPB** overall (`−0.0234` at best checkpoint), **`−0.1246` BPB** on distant recurrences (`> 256 B`), and **`−8.1%` fewer inference FLOPs/byte** (`17.11` vs `18.62 MF/B`) with `124/128` active codes.

---

### 3.2 Multi-Domain `WorldStream` CLS Shootout (`nt-n47-multimix-120k`, `d = 384`, `24k` steps)

All models share `d = 384, H = 6, ff = 1536`, `127 KB` `int8` `FastMem` (`248H × 32 × 16`, top-2), and `64E × top-2 × 128` hybrid-topic `SlowMoE`, trained for `24,000` steps (`0.80` epochs, `393 MB`) on leak-free multi-domain `WorldStream` (`seed = 47`):

| Run | Arch / CLS Placement | Params | Inf `MF/B` | `kB/s` | **Val BPB** | `prefix.hdr` | `prefix.sh` | `ctx.first` | `ctx.recur` | `never.first` | **`G4` Gain** | `β_hdr / β_body` | `η_mem (1/4/16/64)` | Granularity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `n47-cls-bdet1-d384-pgate-fm-moe64` | `L = 1 B-det` (`pgate`, CLS on L1) | `30.27M` | `12.20` | `248` | **`1.2998`** | `1.4396` | **`1.2765`** | **`1.3687`** | **`0.7930`** | `2.1460` | **`+0.7773`** | `0.0432 / 0.0075` (`5.8×`) | `.008 / .013 / .019 / .018` | `4.57 B/c1` |
| `n47-cls-hpgm-d384-cat64-fm-moe64` | `HPGM` (undamped `rate_lr=0.02`, `dw=31`) | `33.75M` | `8.68` | `197` | `1.7313` *(IWAE `1.9265`*)* | — | — | — | — | — | `+0.0614` | `0.0030 / 0.0007` (`4.4×`) | `— / — / — / .081` | oscillating `1 ↔ 16 B` |
| **`n47b-cls-hpgm-stable-d384-cat64-fm-moe64`** | **`HPGM` (`--rate-weight 0.5`, `dw=8`, 0 teacher)** | `33.75M` | `13.00` | `213` | **`1.5518`** *(IWAE `1.7049`*)* | `1.7008` | `1.5240` | `1.9582` | `1.5780` | `2.2934` | **`+0.3352`** (`5.5×`) | `0.0014 / 0.0011` (`1.3×`) | `.002 / .031 / -.053 / -.002` | **stable `3.60 B/seg`** (`64/64` codes) |
| `n47-cls-bdet2-d384-pgate-fm-moe64` | `L = 2 B-det` (CLS on L2 `main`) | `34.10M` | `10.09` | `337` | `1.5363` | `1.6406` | `1.5177` | `2.1675` | `1.6951` | `2.2432` | `+0.0758` | `0.0006 / 0.0007` (`0.8×`) | `.000 / .000 / .001 / .001` | `5.75 B/c1` (`26.6 B/c2`) |
| **`n47b-cls-bdet2-l1cls-d384-pgate-fm-moe64`** | **`L = 2 B-det + --l1-cls` (`dw2=128`)** | `34.10M` | `12.34` | `252` | **`1.3498`** (**`−0.1865`!**) | **`1.4330`** | `1.3305` | `1.9294` | `1.2050` | **`2.0928`** | `+0.1634` (`2.2×`) | **`0.1202 / 0.0255` (`4.7×`)** | **`.062 / .063 / .057 / .048`** (**`3.4×` `bdet1`!**) | `4.60 B/c1` (`15.3 B/c2`) |

*\*16-doc validation subset IWAE(64).*

#### Key Findings from N47 → N47b

1. **Smooth `--rate-weight 0.5` completely cures `HPGM` boundary oscillation with zero teacher checkpoint:**
   - Across all `24,000` steps, `eff_mu` stayed strictly bounded in `[-0.18, +0.29]` with rock-solid `3.60 B/seg`, slashing ELBO by **`−0.1795` BPB** (`1.7313 → 1.5518`, 16-doc `IWAE(64)` `−0.2216`), jumping `G4` entity gain **`5.5×`** (`+0.0614 → +0.3352`), and activating **64/64 discrete codes (`H_map = 5.551 b`, `H_marg = 6.000 b / 6.000 b`, perplexity `63.98`, `R_z = 0.0997`, `Δ₁ᶻ = +0.1529 b/B`)**.
   - **Fundamental bottleneck diagnosed for `HPGM` on CLS / rare-entity copying:** A `64`-code discrete latent carries at most `6 bits / 3.6 B = 1.67 b/B` across each segment, which is ample for smooth prose (`books32`!) but fundamentally throttles exact verbatim copying of arbitrary novel proper nouns (`ctx.first 1.9582` vs `B-det 1.3687`) and starves `FastMem` (`β_hdr/body = 0.0014 / 0.0011`).
2. **`--l1-cls` recovers `−0.1865` BPB on `L = 2 B-det`, beats `L = 1` on `prefix.hdr` & `never.first`, and unlocks `3.4×` stronger `FastMem`:**
   - Moving `FastMem` and `SlowMoE` from `~26.6 B` L2 super-chunks to `~4.6 B` L1 chunks (`--l1-cls`) cuts `val_bpb` from `1.5363 → 1.3498` (`−0.1865` BPB), **beats `L = 1 B-det` on both `prefix.hdr` (`1.4330` vs `1.4396`) and `never.first` (`2.0928` vs `2.1460`)**, and activates selective `FastMem` (`β_hdr/body = 0.1202 / 0.0255 = 4.7×`, `η_mem = 0.062 / 0.063 / 0.057 / 0.048` — `3.4×` higher than `L = 1 B-det`!).
   - **Online EnWiki `256w` Continual Learning Proof (`nt-enwiki-n17`, blocked schedule):**
     - `n47b-cls-bdet2-l1cls` **beats `L = 1 bdet1` on pure closed-book parametric `base` (`2.0631` vs `2.0774`, `any_hit 32.4%` vs `27.0%`) and `slow (M = 0)` (`2.0244` vs `2.0424`, `top1 57.85%` vs `57.71%`, `any_hit 30.1%` vs `26.2%`)** with lower EnWiki drift (`+0.0020` vs `+0.0026`) and `5.7×` higher `η_end` (`1.391` vs `0.243`).
     - However, on **in-context copying** (`ctx.first 1.9294` vs `1.3687`, `epi` recall `1.9729` vs `1.8435`, `word_exact 11.77%` vs `16.70%`), `L = 2 + --l1-cls` still trailed `L = 1 B-det` because long-range copying beyond `dec2`'s `128`-chunk (`~590 B`) local window had to squeeze through `~15.3 B` L2 super-chunks.
3. **First `L = 2 + --l1-cls` Run on `32 KiB` PG-19 Books (`n47b-books32-bdet2-l1cls-pgate`):**
   - Combining `L = 2 B-det + --l1-cls` (`32E` L1 `SlowMoE` + `64H` L1 `FastMem`, `10.17M` sparse params, `6.14 MF/B`, `343 kB/s`) smashed all prior `32 KiB` `B-det` and `HPGM` ELBO records: **`1.5507` BPB** (vs `n45b` `B-det` `1.5973`, `Flat W = 1024` `1.6017`, `HPGM` ELBO `1.5779`) and **`far_recur = 1.7817`** (`−0.0495` ahead of `n45b` `B-det` and `−0.0254` ahead of `HPGM`).

---

## 4. Clean Diagnostic Conclusion → Motivation for N48

N47b proved that **`L = 2 B-det + --l1-cls`** is already superior to `L = 1 B-det` on:
- Long-context `32 KiB` language modeling (`1.5507` BPB, `far_recur 1.7817`),
- Unseen closed-book `SlowMoE` continual learning (`base 2.0631`, `slow 2.0244`, `dEnW +0.0020`), and
- `FastMem` associative retention (`η_mem = 0.048–0.063`, `3.4×` `bdet1`).

The **sole remaining gap** (`+0.050` BPB on `WorldStream`, `ctx.first 1.9294` vs `1.3687`, `epi` recall `1.9729` vs `1.8435`) has one exact, surgical cause: **L1 `dec2` only attends locally (`W = 128` L1 chunks), so copying an exact rare entity `> 600 B` back must pass through a compressed `~15 B` L2 super-chunk.**

This directly motivated **N48 / N48b**: using the L2 hierarchy to **route exact L1 sparse global attention** directly to the top-`K` relevant past L2 spans, giving `L = 2` full verbatim L1 entity copying at sub-quadratic cost. See [persistent_learning_n48.md](persistent_learning_n48.md).
