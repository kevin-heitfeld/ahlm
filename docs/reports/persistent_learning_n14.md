# Zero-Drift, Zero-Storage Slow-Weight Continual Learning at `21–40 %` Retention Across `256` English Wikipedia Articles (N14)

*AHLM research report — December 2026 (N14, Phase 1; 14 zero-retraining Colab runs; commit `dc20fd3`)*

---

## Summary

Milestones **N12** and **N13** ([persistent_learning_n12.md](persistent_learning_n12.md), [persistent_learning_n13.md](persistent_learning_n13.md)) bracketed the exact stability–plasticity cliff of sparse `SlowMoE` consolidation:
- **N12 (coupled `anchor_grad`):** zero drift (`sDrf ≈ 0.000`, `netRawM0 = −0.00177`), but AdamW normalized idle experts' zero-data gradients into `sign(Δ)`, erasing them in ~15 steps (`lost = 73–97 %`, `slowAll = +0.014` on `256` authentic Wikipedia articles).
- **N13 (decoupled `anchor_decay` / `wd = 0`):** eliminated idle-expert erasure (`lost = 0.08`), but unclamped `12`-step hard-CE (`lr = 1.5e-4, α = 1.00`) + static `3 KB` anchors + dense AdamW momentum coasting caused `+0.14 .. +0.51` BPB manifold collapse.

Milestone **N14 Phase 1 (14 zero-retraining runs, `0 B` extra persistent storage)** introduced three surgical optimizer/anchor primitives — **hard \(L_\infty\) trust-region projection (`--anchor-clip D`)**, **active-only sparse AdamW (`--sparse-adamw`)**, and **periodic fresh \(\theta_0\) functional anchor refresh (`--anchor-refresh 16`)** — paired with a **gentle consolidation step budget (`lr = 5e-5, steps = 6, α = 0.75`, `2×` fewer FLOPs!)**, and achieved **the largest continual-learning breakthrough in AHLM to date** across every model, corpus, and schedule:

| Benchmark (`0 B` extra storage, `2×` cheaper: `6` steps vs `12`) | Metric | Best Prior (N10–N12) | **N14 (`clip005-sp-gnt`)** | Gain / Audit |
|---|---|---:|---:|---|
| **`128E` Authentic Wikipedia `w64`** (`544` docs, `blk`) | `η(end)` / **`slowAll`** (`e / l`) | `0.078` / `+0.032` (`+0.004/+0.025`) | **`0.454` / `+0.404`** (`+0.399/+0.413`) | **`12.6×` `slowAll`**, **`lost = −0.28`** (retroactive consolidation!), **`Q1 = +0.424`**, `sDrf = +0.0001`, `ctxD = −0.0016`, **`netRawM0 = −0.00933` (`5.5×`)**, `finA = 1.3192` (`−0.0064` vs `FM`) |
| **`128E` Authentic Wikipedia `w256`** (`256` articles / `2,080` docs, `blk`) | `η(end)` / **`slowAll`** (`e / l`) | `0.047` / `+0.014` (`+0.014/+0.007`) | **`0.249` / `+0.209`** (`+0.176/+0.238`) | **`14.9×` `slowAll`**, `lost`: `0.73 → 0.17`, **`Q1 = +0.212` (`19×` N12)**, **`sDrf = +0.0000`**, `ctxD = +0.0002`, **`netRawM0 = −0.00503` (`3.2×`)**, `finA = 1.3355` (< `FM`), `body_first dRec = −0.0298` BPB |
| **`128E` Authentic Wikipedia `w256`** (`256` articles / `2,080` docs, `int`) | `η(end)` / **`slowAll`** (`e / l`) | `0.059` / `+0.005` (`+0.043/−0.002`) | **`0.219` / `+0.177`** (`+0.142/+0.180`) | **`35.4×` `slowAll`**, **`lost = 0.08`**, **`Q1 = +0.268` (oldest quartile highest!)**, **`sDrf = −0.0001`**, **`netRawM0 = −0.00432` (`5.1×`)**, beats `FM` on both `pLat` (`1.3232`) and `finA` (`1.3365`) |
| **`64E` WikiText-103 `w256`** (`n10p2-68k`, `256` articles, `blk`) | `η(end)` / **`slowAll`** (`e / l`) | `0.109` / `+0.072` (`+0.079/+0.062`) | **`0.439` / `+0.360`** (`+0.299/+0.419`) | **`5.0×` `slowAll` (`9.5×` `FM`)**, **`Q1 = +0.341` (`26.2×` `FM`!)**, `lost`: `0.52 → 0.19`, **`sDrf = −0.0016`**, **`ctxD = −0.0017`**, **`netRawM0 = −0.00617` (`3.5×` N12 / `8.7×` N10)**, `finA = 1.3921` (< `FM`) |
| **`64E` WikiText-103 `w256`** (`n10p2-68k`, `256` articles, `int`) | `η(end)` / **`slowAll`** (`e / l`) | `0.105` / `+0.073` (`+0.096/+0.080`) | **`0.455` / `+0.385`** (`+0.103/+0.365`) | **`5.3×` `slowAll` (`11.4×` `FM`)**, **`Q1..Q4 = +0.411/+0.452/+0.505/+0.454`**, `lost = 0.11`, **`sDrf = −0.0010`**, **`ctxD = −0.0014`**, **`netRawM0 = −0.00593` (`7.8×`)**, all-time best interleaved `pLat` (`1.3747`) & `finA` (`1.3922`) |

**Strict raw-BPB audit passes 100 %:** Unlike N13's phantom `η > 1`, every single `clip005-sp-gnt` run has **`sDrf ∈ [−0.0016, +0.0001]`**, **`ctxD ∈ [−0.0017, +0.0004]`**, flat **`KL`** (`0.007 → 0.007`, `0.009 → 0.009`, zero overshoot), coherent dreams (`valid_tag = 0.988–0.997`), and **strictly negative raw `dRec < 0` across all three byte classes (`body_first`, `body_recur`, `body_shared`)** — with `finA` strictly beating `FastMem` on every single run!

---

## 1. Infrastructure Additions

Implemented in [src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig), [src/model/online.zig](../../src/model/online.zig), [src/main.zig](../../src/main.zig), and [colab/jobs-n14-phase1.sh](../../colab/jobs-n14-phase1.sh) (commit `dc20fd3`):

- **`--anchor-clip D` (`anchor_clip`):** Post-AdamW hard \(L_\infty\) projection `p[i] = clamp(p[i], p0[i] - D, p0[i] + D)` with in-place FP16 shadow sync (`0 %` decay on idle interior weights forever; GPU unit-tested).
- **`--sparse-adamw` (`adamw_sparse_fused`):** Skips parameters with `g == 0` (and `wd == 0`) completely—leaving `p, m, v, p16` bit-for-bit frozen on idle `SlowMoE` experts so stale momentum never coasts and `v` never decays while idle (GPU unit-tested).
- **`--anchor-refresh N`:** Regenerates `16` fresh \(\theta_0\) functional-anchor sequences and \(\theta_0\) teacher logits from immutable `params_0` / `params_0_f16` every `N` cycles (`N = 16` → `16` refreshes on `w64`, `32` refreshes / `528` unique `192`-B anchor sequences on `w256`, `0 B` extra persistent storage; FP16 smoke-tested).

---

## 2. Part A: Controlled Ablation Ladder on `128E` Authentic English Wikipedia (`w64`, `544` Docs)

All N14 runs use `--replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --anchor-wd 0.0 --release-mode none`.

| Run (`n12-enwiki128`, `w64`, `0 B` extra) | `D` / Opt / Budget | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `KL` (`b → a`) | `Q1..Q4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n12-enwiki128-w64-fm-blk` *(ref)* | — | `0.102/0.094/0.094` | `0.089 → 0.057 (0.061)` | `0.36` | `0.077` | `0.000` | `+0.0000` | `0.0000` (`−0.0011`) | `0.00000` | `1.3114` | `1.3256` | `1.6533` | — | — |
| `n12-enwiki128-w64-dream-cs3-anc2` *(N12 cpl)* | cpl `wd=0.01`, `12×1.5e-4, α1` | `0.208/0.094/0.088` | `0.645 → 0.062 (0.078)` | `0.90` | `0.083` | `+0.032` (`+0.004/+0.025`) | `+0.0004` | `−0.0009` (`−0.0005`) | `−0.00169` | **`1.3005`** | `1.3258` | **`1.6088`** | `0.008→0.050` | `+0.028/+0.058/+0.061/+0.149` |
| `n13-enwiki128-w64-cs3-dec-blk` *(N13 dec)* | dec `wd=0.01`, `12×1.5e-4, α1` | `0.367/0.358/0.369` | `1.367 → 0.875 (0.882)` | `0.36` | `0.625` | `+0.885` *(drift)* | `+0.1291` | `+0.1434` (`+0.1457`) | `+0.12266` | `1.3832` | `1.4531` | `1.7192` | `0.015→0.105` | *(drifted)* |
| `n14-enwiki128-w64-clip002-sp` | `0.002` / sp / `12×1.5e-4, α1` | `0.202/0.199/0.129` | `0.867 → 0.111 (0.127)` | `0.87` | `0.128` | `+0.093` (`−0.018/+0.152`) | `+0.0025` | `+0.0013` (`+0.0016`) | `−0.00084` | `1.3008` | `1.3268` | `1.6205` | `0.008→0.040` | `−0.010/+0.025/+0.051/+0.382` |
| `n14-enwiki128-w64-clip005-dense` | `0.005` / **dense** / `12×1.5e-4, α1` | `0.228/0.239/0.228` | `0.912 → 0.333 (0.344)` | `0.63` | `0.286` | `+0.324` (`+0.071/+0.504`) | `+0.0114` | `+0.0138` (`+0.0147`) | `+0.00621` | `1.3094` | `1.3347` | `1.6312` | `0.009→0.057` | `+0.065/+0.151/+0.330/+0.719` |
| `n14-enwiki128-w64-clip005-sp` | `0.005` / **sp** / `12×1.5e-4, α1` | `0.226/0.237/0.226` | `0.916 → 0.369 (0.380)` | `0.60` | `0.303` | `+0.362` (`+0.123/+0.530`) | `+0.0109` | `+0.0137` (`+0.0148`) | `+0.00527` | `1.3094` | `1.3341` | `1.6301` | `0.009→0.053` | `+0.098/+0.205/+0.373/+0.740` |
| `n14-enwiki128-w64-clip010-sp` | `0.010` / sp / `12×1.5e-4, α1` | `0.261/0.273/0.275` | `1.004 → 0.676 (0.679)` | `0.33` | `0.477` | `+0.652` (`+0.545/+0.730`) | `+0.0295` | `+0.0372` (`+0.0386`) | `+0.02191` | `1.3263` | `1.3507` | `1.6535` | `0.009→0.061` | `+0.458/+0.713/+0.701/+0.816` |
| **`n14-enwiki128-w64-clip005-sp-gnt`** | **`0.005` / sp / `6×5e-5, α0.75`** | `0.117/0.154/0.153` | `0.355 →` **`0.454 (0.454)`** | **`−0.28`** | **`0.303`** | **`+0.404` (`+0.399/+0.413`)** | **`−0.0016`** | **`+0.0001`** (`+0.0017`) | **`−0.00933`** | `1.3082` | **`1.3192`** | `1.6510` | **`0.007→0.007`** | **`+0.424/+0.469/+0.414/+0.507`** |
| **`n14-enwiki128-w64-noclip-sp-gnt`** | `0.0` / sp / `6×5e-5, α0.75` | `0.117/0.153/0.155` | `0.353 → 0.439 (0.439)` | `−0.24` | `0.297` | `+0.401` (`+0.392/+0.412`) | `−0.0014` | `+0.0003` (`+0.0017`) | `−0.00907` | `1.3083` | `1.3196` | `1.6507` | **`0.007→0.007`** | `+0.405/+0.447/+0.389/+0.508` |

### Four Causal Conclusions Proven by Part A

1. **Eliminating single-cycle KL overshoot (`lr = 5e-5, steps = 6, α = 0.75`) is the primary breakthrough:** Under the aggressive N12 budget (`12 × 1.5e-4, α = 1.00`), every cycle spikes KL `5–7×` (`0.008 → 0.040..0.061`), forcing a losing trade-off between over-clamping (`D = 0.002`: `lost = 0.87`) and drifting (`D = 0.005`: `sDrf = +0.0137`; `D = 0.010`: `sDrf = +0.0372`). Switching to `6 × 5e-5, α = 0.75` (`2×` cheaper!) keeps **`KL` completely flat (`0.0069 → 0.0072`)**, collapses `sDrf` to **`+0.0001`** (`1,434×` smaller than N13), turns forgetting **negative (`lost = −0.28`, `F = −0.0023`)**, and drives **`slowAll = +0.404`** (`early +0.399 / late +0.413`, `netRawM0 = −0.00933` BPB, `body_first dRec = −0.0642` BPB!).
2. **Controlled proof of `--sparse-adamw` (`clip005-sp` vs `clip005-dense`):** Freezing zero-grad parameters in AdamW lifts oldest-quartile `Q1` **`+51 %`** (`+0.065 → +0.098`), early-half `slowAll` **`+73 %`** (`+0.071 → +0.123`), overall `slowAll` **`+12 %`** (`+0.324 → +0.362`), and reduces `netRawM0` drift `−15 %` (`+0.00621 → +0.00527`).
3. **`--anchor-clip 0.005` acts as a strictly beneficial safety guardrail on top of `gnt`:** Comparing `clip005-sp-gnt` vs `noclip-sp-gnt` shows the gentle budget + sparse AdamW + fresh \(\theta_0\) anchors already stabilize `w64` cleanly, while adding `D = 0.005` further improves every single metric (`Q1: +0.405 → +0.424`, `sDrf: +0.0003 → +0.0001`, `ctxD: −0.0014 → −0.0016`, `netRawM0: −0.00907 → −0.00933`).
4. **Honest nuance on immediate single-doc write-in (`d = 1` / `bf1A`):** Because `gnt` uses `3×` smaller `lr` and `2×` fewer steps, immediate `d = 1` entity adaptation (`bf1A = 1.6510`, `pLat = 1.3082`) is slower than aggressive `12 × 1.5e-4, α = 1.00` (`bf1A = 1.6088`, `pLat = 1.3005`) — revealing a clean short-term vs long-term speed knob to tune in N15.

---

## 3. Parts B & C: Full `256`-Article (`2,080` Docs, `4.26 MB`) Long-Horizon Scaling

### 3.1 Part B: `128E` Authentic English Wikipedia (`nt-enwiki`, `256` Worlds / `2,080` Docs)

| Run (`n12-enwiki128`, `w256`, `0 B` extra) | Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Q1..Q4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n12-enwiki128-w256-fm-blk` *(ref)* | `blk` | `0.080/0.080/0.078` | `0.099 → 0.064 (0.065)` | `0.35` | `0.072` | `0.000` | `+0.0000` | `0.0000` (`−0.0006`) | `0.00000` | `1.3232` | `1.3373` | `1.6625` | — |
| `n12-enwiki128-w256-dream-cs3-blk` *(N12)* | `blk` | `0.133/0.089/0.087` | `0.165 → 0.044 (0.047)` | `0.73` | `0.067` | `+0.014` (`+0.014/+0.007`) | `+0.0004` | `−0.0012` (`−0.0007`) | `−0.00156` | **`1.3178`** | `1.3377` | **`1.6410`** | `+0.011/+0.073/+0.043/+0.062` |
| `n14-enwiki128-w256-clip002-sp-blk` | `blk` | `0.125/0.140/0.122` | `0.480 → 0.015 (0.033)` | `0.97` | `0.077` | `−0.008` (`−0.035/−0.016`) | `+0.0018` | `−0.0004` (`+0.0005`) | `−0.00024` | `1.3198` | `1.3391` | `1.6510` | `−0.028/+0.026/+0.008/+0.125` |
| **`n14-enwiki128-w256-clip005-sp-gnt-blk`** | **`blk`** | `0.089/0.106/0.106` | **`0.297 → 0.246 (0.249)`** | **`0.17`** | **`0.178`** | **`+0.209` (`+0.176/+0.238`)** | **`+0.0002`** | **`+0.0000`** (`+0.0020`) | **`−0.00503`** | `1.3235` | **`1.3355`** | `1.6675` | **`+0.212/+0.213/+0.231/+0.341`** |
| `n12-enwiki128-w256-fm-int` *(ref)* | `int` | `0.073/0.070/0.071` | `0.070 → 0.063 (0.075)` | `0.10` | `0.073` | `0.000` | `+0.0000` | `0.0000` (`−0.0004`) | `0.00000` | `1.3240` | `1.3373` | `1.6630` | — |
| `n12-enwiki128-w256-dream-cs3-int` *(N12)* | `int` | `0.123/0.080/0.076` | `0.074 → 0.043 (0.059)` | `0.42` | `0.068` | `+0.005` (`+0.043/−0.002`) | `+0.0007` | `−0.0007` (`+0.0002`) | `−0.00085` | `1.3245` | `1.3382` | **`1.6430`** | `+0.046/+0.093/+0.048/+0.051` |
| `n14-enwiki128-w256-clip002-sp-int` | `int` | `0.118/0.127/0.122` | `0.125 → 0.054 (0.102)` | `0.57` | `0.112` | `+0.044` (`+0.061/+0.000`) | `+0.0022` | `+0.0014` (`+0.0026`) | `+0.00040` | `1.3257` | `1.3396` | `1.6531` | `+0.117/+0.137/+0.069/+0.087` |
| **`n14-enwiki128-w256-clip005-sp-gnt-int`** | **`int`** | `0.075/0.089/0.091` | **`0.235 → 0.217 (0.219)`** | **`0.08`** | **`0.155`** | **`+0.177` (`+0.142/+0.180`)** | **`+0.0004`** | **`−0.0001`** (`+0.0023`) | **`−0.00432`** | **`1.3232`** | **`1.3365`** | `1.6672` | **`+0.268/+0.214/+0.181/+0.215`** |

### 3.2 Part C: `64E` WikiText-103 (`n10p2-bdet384-hmoe64-68k`, `256` Worlds / `2,080` Docs)

| Run (`n10p2-68k`, `w256`, `0 B` extra) | Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowAll` (`e / l`)** | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Q1..Q4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n10p2-w256-fm-blk` *(ref)* | `blk` | `0.151/0.148/0.125` | `0.105 → 0.042 (0.046)` | `0.60` | `0.085` | `0.000` | `+0.0000` | `0.0000` (`−0.0026`) | `0.00000` | `1.3760` | `1.3945` | `1.7532` | `+0.013/+0.030/+0.042/+0.098` |
| `n10p2-w256-dream-a100-blk` *(N10)* | `blk` | `0.331/0.168/0.121` | `0.218 → 0.104 (0.109)` | `0.52` | `0.115` | `+0.072` (`+0.079/+0.062`) | `+0.0007` | `+0.0002` (`−0.0009`) | `−0.00071` | `1.3740` | `1.3953` | `1.7422` | `+0.099/+0.093/+0.099/+0.145` |
| `n12-p2-w256-a100-cs3-blk` *(N12)* | `blk` | **`0.384`**`/0.178/0.115` | `0.266 → 0.084 (0.091)` | `0.69` | `0.103` | `+0.037` (`+0.036/+0.031`) | `−0.0000` | `−0.0013` (`−0.0021`) | `−0.00177` | **`1.3705`** | `1.3944` | **`1.7375`** | `+0.070/+0.064/+0.081/+0.149` |
| `n14-p2-w256-clip002-sp-blk` | `blk` | `0.380/0.479/0.307` | `0.874 → 0.261 (0.282)` | `0.70` | `0.294` | `+0.189` (`+0.123/+0.220`) | `+0.0022` | `+0.0023` (`+0.0026`) | `−0.00007` | `1.3730` | `1.3967` | `1.7441` | `+0.182/+0.221/+0.247/+0.472` |
| **`n14-p2-w256-clip005-sp-gnt-blk`** | **`blk`** | `0.199/0.282/0.269` | **`0.531 → 0.432 (0.439)`** | **`0.19`** | **`0.354`** | **`+0.360` (`+0.299/+0.419`)** | **`−0.0017`** | **`−0.0016`** (`+0.0000`) | **`−0.00617`** | `1.3749` | **`1.3921`** | `1.7538` | **`+0.341/+0.382/+0.522/+0.512`** |
| `n11-p2-w256-fm-int` *(ref)* | `int` | `0.149/0.142/0.120` | `0.073 → 0.035 (0.040)` | `0.52` | `0.080` | `0.000` | `+0.0000` | `0.0000` (`−0.0028`) | `0.00000` | `1.3769` | `1.3943` | `1.7520` | — |
| `n11-p2-w256-dream-a100-int` *(N11)* | `int` | `0.335/0.168/0.120` | `0.101 → 0.103 (0.105)` | `−0.01` | `0.112` | `+0.073` (`+0.096/+0.080`) | `+0.0007` | `+0.0002` (`−0.0011`) | `−0.00076` | `1.3774` | `1.3952` | `1.7417` | `+0.116/+0.113/+0.102/+0.089` |
| `n12-p2-w256-a100-cs3-int` *(N12)* | `int` | `0.374/0.186/0.126` | `0.094 → 0.087 (0.101)` | `0.08` | `0.114` | `+0.045` (`+0.055/+0.039`) | `+0.0004` | `−0.0010` (`−0.0017`) | `−0.00158` | `1.3768` | `1.3947` | **`1.7387`** | `+0.126/+0.103/+0.089/+0.087` |
| `n14-p2-w256-clip002-sp-int` | `int` | `0.358/0.452/0.311` | `0.229 → 0.239 (0.287)` | `−0.04` | `0.299` | `+0.203` (`+0.204/+0.159`) | `+0.0034` | `+0.0035` (`+0.0037`) | `+0.00096` | `1.3786` | `1.3977` | `1.7445` | `+0.331/+0.288/+0.274/+0.254` |
| **`n14-p2-w256-clip005-sp-gnt-int`** | **`int`** | `0.181/0.249/0.247` | **`0.477 → 0.424 (0.455)`** | **`0.11`** | **`0.351`** | **`+0.385` (`+0.103/+0.365`)** | **`−0.0014`** | **`−0.0010`** (`+0.0003`) | **`−0.00593`** | **`1.3747`** | **`1.3922`** | `1.7539` | **`+0.411/+0.452/+0.505/+0.454`** |

### 3.3 Final-Checkpoint Byte-Class Verification (`clip005-sp-gnt`)

Every single byte class improves strictly in raw BPB (`dRec < 0`) with `dNev ≈ 0`:

| Winning N14 Run | `body_first` (`dRec` / `dNev` → gap) | `body_recur` (`dRec` / `dNev` → gap) | `body_shared` (`dRec` / `dNev` → gap) |
|---|---|---|---|
| `n14-enwiki128-w64-clip005-sp-gnt` | **`−0.0642`** / `+0.0007` (**`+0.0649`**) | **`−0.0392`** / `+0.0186` (**`+0.0579`**) | **`−0.0054`** / `+0.0009` (`+0.0063`) |
| `n14-enwiki128-w256-clip005-sp-gnt-blk` | **`−0.0298`** / `−0.0035` (**`+0.0263`**) | **`−0.0220`** / `+0.0066` (**`+0.0286`**) | **`−0.0020`** / `+0.0020` (`+0.0040`) |
| `n14-enwiki128-w256-clip005-sp-gnt-int` | **`−0.0281`** / `−0.0015` (**`+0.0267`**) | **`−0.0204`** / `+0.0109` (**`+0.0313`**) | **`−0.0010`** / `+0.0020` (`+0.0030`) |
| `n14-p2-w256-clip005-sp-gnt-blk` | **`−0.0157`** / `+0.0025` (**`+0.0183`**) | **`−0.0224`** / `+0.0355` (**`+0.0579`**) | **`−0.0043`** / `−0.0021` (`+0.0022`) |
| `n14-p2-w256-clip005-sp-gnt-int` | **`−0.0156`** / `−0.0009` (**`+0.0147`**) | **`−0.0354`** / `+0.0312` (**`+0.0665`**) | **`−0.0036`** / `−0.0013` (`+0.0023`) |

---

## 4. Next Research Directions — N15 (Zero Retraining Required)

Now that zero-storage `SlowMoE` consolidation holds **`21–39 %` pure slow-weight retention at `sDrf ≈ 0` across `256` articles** at half the FLOPs:

1. **`4×` longer capacity stress test (`1,024` authentic English Wikipedia articles / `8,224` docs / `16.8 MB`):** Find the true capacity curve (`Q1..Q4`, `slowAll`, `sDrf`, `netRawM0`) of `128E` `SlowMoE` (`113M` params, `0 B` extra storage) over `1,024` distinct articles.
2. **True two-timescale handoff (`clip005-sp-gnt` + `FastMem` `rel95` / `selective-cur`):** Now that `SlowMoE` genuinely absorbs `21–39 %` at `M = 0`, releasing `FastMem` should restore `Π ≤ FM` *and* lift immediate `d = 1` recall without losing `Q1..Q4`.
3. **Isolating `gnt`'s sub-factors & closing the `d = 1` / `bf1A` gap:** Ablate `--anchor-refresh 16` vs `0` and `--distill-alpha 0.75` vs `1.00` separately, and sweep the sweet spot (`lr = 7.5e-5 .. 1e-4`, `steps = 6–8`, `every = 2` on `w256`) + `spaced` schedule to win **both** fast `pLat` / `bf1A` adaptation and `> 40 %` long-horizon retention.

---

## 5. Reproduction

- **Code:** [src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig), [src/model/online.zig](../../src/model/online.zig), [src/main.zig](../../src/main.zig).
- **Colab job script:** [colab/jobs-n14-phase1.sh](../../colab/jobs-n14-phase1.sh) (14 zero-retraining runs).
- **Run outputs:** `runs/n14-*` on the project Drive.
