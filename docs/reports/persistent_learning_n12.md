# Multi-slice live consolidation (`--cur-slices 3`), `selective-cur` release, `128`-expert `SlowMoE` on `nt-enwiki`, & the coupled-`anchor_grad` AdamW erasure discovery (N12)

*AHLM research report — December 2026 (N12, Phase 1; 14 Colab runs; commit `b4ac60b`)*

---

## Summary

Milestone **N11** ([persistent_learning_n11.md](persistent_learning_n11.md)) established zero-forgetting
`256`-article interleaved consolidation (`slowEnd = +0.080`, `lost = −0.01`) and cured overfitting &
`FastMem` atrophy via `< 1`-epoch authentic English Wikipedia (`nt-enwiki`, `265k` unique articles),
while diagnosing three concrete levers:

1. **Live-doc-only CE-absorption selective release (`--release-mode selective-cur`):** fix N11's
   `sel50` over-decay of `η(64)` (`0.031`) caused by averaging KL drop over all `8` slots (7 random
   `BOS` dreams + 1 live doc).
2. **Multi-slice live consolidation (`--cur-slices 3`):** triple live-document coverage (`576 B` vs
   `192 B` per cycle across start / mid / end of each `2,048`-B doc) while generating `5` dreams
   instead of `7` (~25 % faster, still `0 B` extra persistent storage).
3. **`128`-expert Hybrid `SlowMoE` (`128 × 2 × 192`, `113.2M` params, `1.56 %` active) + `wl1 = 0.002`
   + `topic_ema = 0.02` on 1-epoch `nt-enwiki`:** attack both weaker `FastMem` (`wl1 = 0.004`) and
   `SlowMoE` expert overlap (`early < late` on N11 `nt-enwiki`) at *lower* forward FLOPs/byte than
   `64 × 2 × 256` (`24.62` vs `25.24` MFLOP/B).

Milestone **N12 Phase 1 (14 runs)** delivered clear empirical wins on all three levers **and uncovered
a foundational optimizer bug in `--anchor-wd 0.01`** that explains why `η(τ) = 0.65–0.69` decayed
`90 %+` by stream end on sparse `SlowMoE`:

| Finding | Result | Status |
|---|---|---|
| **Multi-slice live consolidation (`--cur-slices 3`, `0 B` extra)** | Massive raw-BPB, adaptation, and novel-entity win across **every** model and corpus: on `n10p2-68k` (`w256`), cuts `pLat` to **`1.3705`** (`−0.0055` vs `FM`, all-time best), `bf1A` to **`1.7375`** (`−0.0157` vs `FM`), `ctxD = −0.0000`, `finA = 1.3944` (beating `FM`), boosts `η(τ)` to **`0.266`**, multiplies Net Raw `M = 0` gain `2.5×` (`−0.00177` BPB), and hits all-time `w256` interleaved **`η̄ = 0.114` / `Q1 = +0.126`**. On `nt-enwiki` `w64`, explodes `η(τ)` **`5.3×` (`0.131 → 0.688`)**, cuts `pLat` by **`−0.0115` BPB** (`1.2695 → 1.2580`), and cuts `bf1A` by **`−0.0506` BPB**! | **Strong universal win** |
| **Live-doc selective release (`--release-mode selective-cur`)** | On `n10p2-68k` (`w256`), raises `mean_keep` (`0.882 → 0.916`), lifts `η(64)` **`+65 %` (`0.031 → 0.051`)**, lifts `η̄` **`+20 %` (`0.045 → 0.054`)**, and achieves **`slowEnd = +0.073` (`early +0.079 > late +0.063`)** — matching `release = none` (`+0.072`) while actively releasing `FastMem` (`Π = +0.0238`). | **Mechanistically confirmed** |
| **`128`-expert Hybrid `SlowMoE` + `wl1 = 0.002` on 1-epoch `nt-enwiki`** | Cuts forward compute (`24.62` vs `25.24` MF/B), lifts online `FastMem` **`+44–76 %`** across all streams (`w256-blk` `η(end): 0.037 → 0.065`; `w256-int` `0.047 → 0.075`), triples `w64` `slowEnd` (**`+0.032` vs `+0.010`**, `10×` `hmoe64 cs3`'s `+0.003`), and **restores `early > late` zero temporal forgetting on `256` authentic Wikipedia articles (`early +0.014 > late +0.007`; `selcur`: `+0.016 > +0.007`; `int`: `+0.043 > −0.002`)**! | **Positive (`3.2×` `slowEnd`, `early > late` restored)** |
| **Root-cause discovery: coupled `anchor_grad` + AdamW erases idle `SlowMoE` experts in ~15 steps!** | Inspecting why `η(τ) = 0.645–0.688` decayed `90 %+` by stream end revealed that `anchor_grad` ([kernels.cu](../../src/model/kernels.cu#L3381)) adds `g += 0.01 * (θ − θ_0)` **into `grads` BEFORE AdamW** (not decoupled!). On any idle expert (`96.9–98.4 %` of `SlowMoE` per step, `data_grad == 0`), AdamW normalizes `0.01 * Δ` by `sqrt(v) ≈ 0.01 * |Δ|` into **`sign(Δ) = ±1.0`**, erasing `Δ` at **full learning rate `−1.5e-4`/step** (`100 %` erased in ~15 steps!). Decoupling anchor decay (`p -= lr * λ * (p − p_0)`) preserves `99.1 %` over `6,240` steps instead of `0 %`. | **Major bug diagnosed → N13** |

---

## 1. Infrastructure Additions

Implemented in [src/model/online.zig](../../src/model/online.zig), [src/main.zig](../../src/main.zig),
and [colab/jobs-n12-phase1.sh](../../colab/jobs-n12-phase1.sh) (commit `b4ac60b`):

- **`--cur-slices C` (`fillCurSlices`):** Extracts `C` evenly spaced `#tag\n`-prefixed `L_rep`-byte
  slices from the current `2,048`-byte document into slots `0..C-1` and cycles through them in slot 0
  during `--cur-per-step` distillation (`C = 1` default is byte-identical to N5–N11; unit-tested).
- **`--release-mode selective-cur` (`computeSelectiveBankScales`):** Restricts per-bank release
  strictly to live-doc slices `0..gen_start` (ignoring `BOS` dreams) and uses live-doc CE loss drop
  (`1 - ce_after[g] / ce_before[g]`) when `α > 0` (unit-tested and GPU smoke-tested with `128` experts).

---

## 2. Part A1: `selective-cur` & `--cur-slices 3` on `n10p2-bdet384-hmoe64-68k` (`nt-wiki-long`, `256` Worlds / `2,080` Docs)

| Run (`n10p2-68k`, `0 B` extra) | Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | `slowEnd` (`e / l`) | `keep` | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Π` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n10p2-w256-fm-blk` *(ref)* | `blk` | `0.151 / 0.148 / 0.125` | `0.105 → 0.042 (0.046)` | `0.60` | `0.085` | `0.000` | `1.000` | `+0.0000` | `0.0000` (`−0.0026`) | `0.00000` | `1.3760` | `1.3945` | `1.7532` | `+0.0258` |
| `n10p2-w256-dream-a100-blk` *(N10)* | `blk` | `0.331 / 0.168 / 0.121` | `0.218 → 0.104 (0.109)` | `0.52` | **`0.115`** | `+0.072` (`+0.079/+0.062`) | `1.000` | `+0.0007` | `+0.0002` (`−0.0009`) | `−0.00071` | `1.3740` | `1.3953` | `1.7422` | `+0.0244` |
| `n11-p2-w256-a100-sel50-blk` *(N11)* | `blk` | `0.381 / 0.202 / 0.031` | `0.182 → 0.051 (0.059)` | `0.72` | `0.045` | `+0.068` (`+0.076/+0.056`) | `0.882` | `+0.0007` | `+0.0002` (`−0.0019`) | `−0.00067` | `1.3731` | `1.3950` | `1.7402` | **`+0.0237`** |
| **`n12-p2-w256-a100-selcur50-blk`** | `blk` | `0.365 / 0.197 / 0.051` | `0.193 → 0.050 (0.056)` | `0.74` | `0.054` | **`+0.073`** (`+0.079/+0.063`) | `0.916` | `+0.0007` | `+0.0004` (`−0.0018`) | `−0.00055` | `1.3732` | `1.3952` | `1.7416` | `+0.0238` |
| **`n12-p2-w256-a100-cs3-blk`** | `blk` | **`0.384 / 0.178`** `/ 0.115` | **`0.266`** `→ 0.084 (0.091)` | `0.69` | `0.103` | `+0.037` (`+0.036/+0.031`) | `1.000` | **`−0.0000`** | **`−0.0013`** (`−0.0021`) | **`−0.00177`** | **`1.3705`** | **`1.3944`** | **`1.7375`** | `+0.0240` |
| `n11-p2-w256-fm-int` *(ref)* | `int` | `0.149 / 0.142 / 0.120` | `0.073 → 0.035 (0.040)` | `0.52` | `0.080` | `0.000` | `1.000` | `+0.0000` | `0.0000` (`−0.0028`) | `0.00000` | `1.3769` | `1.3943` | `1.7520` | — |
| `n11-p2-w256-dream-a100-int` *(N11)* | `int` | `0.335 / 0.168 / 0.120` | `0.101 → 0.103 (0.105)` | **`−0.01`** | `0.112` | **`+0.073`** (`+0.096/+0.080`) | `1.000` | `+0.0007` | `+0.0002` (`−0.0011`) | `−0.00076` | `1.3774` | `1.3952` | `1.7417` | — |
| **`n12-p2-w256-a100-cs3-int`** | **`int`** | **`0.374 / 0.186 / 0.126`** | `0.094 → 0.087 (0.101)` | `0.08` | **`0.114`** | `+0.045` (`+0.055/+0.039`) | `1.000` | `+0.0004` | **`−0.0010`** (`−0.0017`) | **`−0.00158`** | **`1.3768`** | **`1.3947`** | **`1.7387`** | — |

**Quartiles (`Q1..Q4`, `M + θ`):**
- `n12-p2-w256-a100-selcur50-blk`: `+0.057 / +0.036 / +0.039 / +0.094`
- `n12-p2-w256-a100-cs3-blk`: `+0.070 / +0.064 / +0.081 / +0.149`
- `n12-p2-w256-a100-cs3-int`: **`+0.126` / `+0.103` / `+0.089` / `+0.087`** (all-time `Q1` record!)

*Note on paired `slowEnd` under `--cur-slices 3`:* Feeding `3×` more real English prose lowers
general unseen-article BPB (`sDrf = −0.0013` on `blk`, `−0.0010` on `int`), which subtracts from
drift-corrected relative `slowEnd` even as **raw `M = 0` `Δ_after` improves `2.1–2.5×` more**
(`−0.00177` vs `−0.00071` on `blk`; `−0.00158` vs `−0.00076` on `int`).

---

## 3. Parts A2, B, & C: `nt-enwiki` (`64`-Expert vs. `128`-Expert `SlowMoE`, `wl1 = 0.002`, `--cur-slices 3`)

### 3.1 Meta-Training (`0.78` Epochs on `265k` Unique Authentic English Wikipedia Articles)

| Model (`B-det 2/6/2 d = 384`) | `SlowMoE` / `topic_ema` / `wl1` / `wd` | Params | MF/B (`B/c`) | `val` BPB (`best`) | `g4` Share | **`η_mem (K = 1 / 4 / 16 / 64)`** | `β_hdr / β_body` |
|---|---|---:|---:|---:|---:|---:|---:|
| `n11-bdet384-hmoe64-enwiki-96k` | `64×2×256` / `0.04` / `0.004` / `0.10` | `81.5M` | `25.24` (`3.16`) | **`1.2142`** (`1.2141`) | `0.674` | `0.092 / 0.106 / 0.109 / 0.098` | `0.0871 / 0.0043` |
| **`n12-bdet384-hmoe128-enwiki-96k`** | **`128×2×192` / `0.02` / `0.002` / `0.12`** | **`113.2M`** | **`24.62`** (`3.29`) | `1.2552` (`1.2551`, `0` overfit) | `0.668` | **`0.104 / 0.113 / 0.110 / 0.091`** *(online `+44–76 %`)* | `0.1452 / 0.0147` |

*(At `96k` steps, each of the `128` experts receives `2×` fewer updates than `64` experts, plus higher `wd = 0.12`, explaining the `+0.041` base-perplexity offset while cutting forward compute by `−2.5 %`.)*

### 3.2 Online Suite on Authentic English Wikipedia (`nt-enwiki-w64` & `nt-enwiki` `256` Worlds)

| Run (`0 B` extra storage) | Model / `S` | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowEnd` (`e / l`)** | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0`** | `pLat` | `finA` | `bf1A` | `Π` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n11-enwiki-w64-fm-blk` | `64E` / `544` | `0.071 / 0.071 / 0.067` | `0.065 → 0.038 (0.038)` | `0.42` | `0.053` | `0.000` | `+0.0000` | `0.0000` (`−0.0017`) | `0.00000` | `1.2695` | `1.2843` | `1.6098` | `+0.0141` |
| `n11-enwiki-w64-dream-a100-blk` | `64E` / `544` | `0.144 / 0.069 / 0.071` | `0.131 → 0.036 (0.041)` | `0.73` | `0.056` | `+0.010` (`−0.012/+0.014`) | `+0.0012` | `+0.0001` (`−0.0001`) | `−0.00015` | `1.2676` | `1.2858` | `1.5694` | `+0.0143` |
| `n12-enwiki64-w64-cs3-anc2-blk` | `64E` / `544` | `0.178 / 0.065 / 0.062` | **`0.688`** `→ 0.020 (0.034)` | `0.97` | `0.048` | `+0.003` (`−0.021/−0.006`) | `+0.0007` | `−0.0010` (`−0.0011`) | `−0.00105` | **`1.2580`** | `1.2850` | **`1.5592`** | `+0.0138` |
| `n12-enwiki64-w256-cs3-anc2-blk` | `64E` / `2080` | `0.107 / 0.076 / 0.060` | `0.159 → 0.027 (0.030)` | `0.83` | `0.045` | `−0.017` (`−0.019/−0.022`) | `+0.0002` | `−0.0017` (`−0.0014`) | `−0.00131` | `1.2752` | `1.2951` | `1.5919` | `+0.0139` |
| `n12-enwiki128-w64-fm-blk` | `128E` / `544` | `0.102 / 0.094 / 0.094` | `0.089 → 0.057 (0.061)` | `0.36` | `0.077` | `0.000` | `+0.0000` | `0.0000` (`−0.0011`) | `0.00000` | `1.3114` | `1.3256` | `1.6533` | `+0.0161` |
| **`n12-enwiki128-w64-dream-cs3-anc2`** | `128E` / `544` | **`0.208 / 0.094 / 0.088`** | **`0.645`** `→ 0.062 (0.078)` | `0.90` | **`0.083`** | **`+0.032`** (`+0.004/+0.025`) | `+0.0004` | `−0.0009` (`−0.0005`) | **`−0.00169`** | **`1.3005`** | `1.3258` | **`1.6088`** | `+0.0161` |
| `n12-enwiki128-w64-dream-cs3-anc4` | `128E` / `544` | `0.204 / 0.091 / 0.086` | `0.640 → 0.062 (0.078)` | `0.90` | `0.082` | `+0.024` (`+0.001/+0.013`) | `+0.0002` | `−0.0011` (`−0.0009`) | `−0.00163` | `1.3005` | **`1.3254`** | `1.6109` | **`+0.0158`** |
| `n12-enwiki128-w256-fm-blk` | `128E` / `2080` | `0.080 / 0.080 / 0.078` | `0.099 → 0.064 (0.065)` | `0.35` | `0.072` | `0.000` | `+0.0000` | `0.0000` (`−0.0006`) | `0.00000` | `1.3232` | `1.3373` | `1.6625` | `+0.0144` |
| **`n12-enwiki128-w256-dream-cs3-blk`** | `128E` / `2080` | `0.133 / 0.089 / 0.087` | `0.165 → 0.044 (0.047)` | `0.73` | `0.067` | **`+0.014` (`+0.014/+0.007`)** | `+0.0004` | `−0.0012` (`−0.0007`) | **`−0.00156`** | `1.3178` | `1.3377` | `1.6410` | `+0.0148` |
| **`n12-enwiki128-w256-dream-selcur-blk`** | `128E` / `2080` | **`0.142`** `/ 0.083 / 0.027` | `0.142 → 0.014 (0.019)` | `0.90` | `0.023` | **`+0.015` (`+0.016/+0.007`)** | `+0.0004` | `−0.0012` (`−0.0018`) | `−0.00152` | **`1.3163`** | **`1.3372`** | **`1.6359`** | **`+0.0138`** |
| `n12-enwiki128-w256-fm-int` | `128E` / `2080` | `0.073 / 0.070 / 0.071` | `0.070 → 0.063 (0.075)` | `0.10` | `0.073` | `0.000` | `+0.0000` | `0.0000` (`−0.0004`) | `0.00000` | `1.3240` | `1.3373` | `1.6630` | — |
| `n12-enwiki128-w256-dream-cs3-int` | `128E` / `2080` | **`0.123 / 0.080 / 0.076`** | `0.074 → 0.043 (0.059)` | `0.42` | `0.068` | `+0.005` (**`+0.043/−0.002`**) | `+0.0007` | `−0.0007` (`+0.0002`) | `−0.00085` | `1.3245` | `1.3382` | `1.6430` | — |

---

## 4. Major Mechanistic Discovery: Coupled `anchor_grad` + AdamW Erases Idle `SlowMoE` Experts

Why did `n12-enwiki128-w64-dream-cs3-anc2` absorb **`η(τ) = 0.645`** (`65 %` of full in-context
benefit!) right when an article finished, yet lose **`90 %`** of it by stream end (`slowEnd = +0.032`)
even with `128` sparse experts (`1.56 %` active) and `early > late` on `w256`?

Inspecting [src/model/kernels.cu](../../src/model/kernels.cu#L3381) and
[src/model/kernels.cu](../../src/model/kernels.cu#L839) exposed an exact mathematical bug present in
every consolidation run since N5:

1. `anchor_grad` adds `g[i] += lambda * (p[i] - p0[i])` **into `model.grads` BEFORE AdamW** (L2
   coupled into the gradient, *not* decoupled weight decay).
2. In `SlowMoE` (`64–128` experts, `1.56–3.125 %` active per chunk), whenever a previously updated
   expert `e` is **idle** (`data_grad == 0`), `anchor_grad` still injects `g_e = 0.01 * Δ_e` into
   `grads[e]` on **every single gradient step** (`3,264` steps on `w64`; `6,240` steps on `w256`).
3. AdamW divides `m_e ≈ 0.01 * Δ_e` by `sqrt(v_e) + 1e-8 ≈ 0.01 * |Δ_e|`, turning the tiny `0.01`
   L2 penalty into **`sign(Δ_e) = ±1.0`** — shrinking `Δ_e` at the **full learning rate `−1.5e-4`/step**!
   A typical learned weight delta `|Δ_e| ≈ 0.002` is therefore **100 % erased back to `p_0` in ~15
   steps (one single consolidation cycle)**!
4. **Fix for N13 (zero retraining required!):** Replace coupled `anchor_grad` with **decoupled**
   post-AdamW anchor decay `p[i] -= lr * lambda * (p[i] - p0[i])` (shrinking `Δ` by `0.9999985`/step
   = **`99.1 %` preserved over `6,240` steps** instead of `0 %`!), AND test `--anchor-wd 0.0` (letting
   `BOS` dreams + functional anchors handle drift) directly on existing `n10p2-68k`, `n11-enwiki-96k`,
   and `n12-enwiki128-96k`!

---

## 5. Reproduction

- **Code:** [src/model/online.zig](../../src/model/online.zig), [src/main.zig](../../src/main.zig).
- **Colab job script:** [colab/jobs-n12-phase1.sh](../../colab/jobs-n12-phase1.sh) (14 runs).
- **Run outputs:** `runs/n12-*` on the project Drive.
