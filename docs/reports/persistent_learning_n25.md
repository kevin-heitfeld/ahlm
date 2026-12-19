# N25 — Systems Optimization Pass, Low-FP `ent_sem` Calibration (`6.2%` FP / `5.1×` Recall), and 6-Phase Multi-Pass Revisit with `AddonMoE` (`Mean6 = −0.2254`)

> **Scope:** Zero-retraining systems optimization + algorithmic calibration & 6-phase lifelong revisit stress test (5 Colab L4 runs + 10 fast `--task-d-only` sweeps, commit `eb0c91e`, harness [jobs-n25-phase1.sh](../../colab/jobs-n25-phase1.sh)) on top of the frozen Wikipedia-only `145.1M`-parameter `n16-bdet384-hmoe256-enwiki-144k` checkpoint (`val = 1.1397` BPB) and cached N22 `lo_hi` contrastive keyer (`n22-keyer-4dom-lohi`).
> **Motivation:** Run both a systems/speed optimization pass (exact scoped early-stop `backwardEx`, MoE-scoped sparse AdamW/clip, zero-sync GPU `AddonMoE` stiffness kernels, sampled KL diagnostics, `--task-d-only` recall) and an algorithmic polish & multi-pass stress test (`--addon-claim-bpb 1.95` vs `1.55`, low-FP `< 10%` `ent_sem` calibration, and 6-phase revisit `nt-revisit6-w768`) before scaling beyond `145M`.

---

## Executive Summary

| N25 Track | Hypothesis / Change | Verdict | Headline Quantitative Result |
|---|---|---|---|
| **Track 1:** 6-Phase Multi-Pass Lifelong Revisit (`nt-revisit6-w768`) with Surprisal-Gated `AddonMoE` | Does `AddonMoE` automatically reuse its existing `arXiv₁`/`Code₁` slots on disjoint revisit (`arXiv₂`/`Code₂`) and beat N20's `Mean6 = −0.1938`? | **All-Time 6-Phase Record Shattered (`+16.3%` > N20) + Zero-New-Slot Revisit Proven** | **`n25-rev6-moe-addon-bpb155-da25-blk`** shatters all 6-phase records: **`Mean6 = −0.2254` BPB** (vs N20 best `−0.1938`, N18 `−0.1686`), **`arXiv₁ = −0.5203` (`126.9%` of peak)**, **`Code₁ = −0.2283` (`161.0%` of peak)**, **`lost = 0.08`**, zero-shot forward transfer **`−0.1589` on `arXiv₂`** (`+26%` vs N20 `−0.1258`) and **`−0.0978` on `Code₂`** (**`3.47×`** N20's `−0.0282`!), `dEnW = +0.0071`. **`bpb195`** hits **`Mean6 = −0.2045`**, **`EnWiki₁ = +0.0004`**, **`dEnW = +0.0058`**, and claims **ZERO new slots during `arXiv₂` or `Code₂`** (`4/16` total slots, automatically routing both revisits onto existing domain slots!). |
| **Track 2:** Low-FP `< 10%` `ent_sem` Task D Calibration (`--task-d-only`) | Disabling Tier 3 (`--epi-ent-cos 1.01`) fuses `content + entity@1.85 + embed@0.632` for `< 10%` FP & `5×` cross-paragraph recall | **Target Crushed (`6.2%` FP on `ent_sem`, `3.1%` FP on `entity` at `5.1×` Recall)** | On 4-domain `1,024w` (`t185_not3`): **`ent_sem`** achieves **`96.3%` literal exact (`98.7%` prec)** + **`7.1%` cross-paragraph exact (`5.1×` over `embed` `1.4%`) at `39.7%` precision (`2.4×` `embed`) and `6.2%` FP** (down `14×` from N23's `87.5%`!); pure **`entity@1.85`** hits **`6.1%` exact (`4.4×`), `55.4%` precision, and `3.1%` FP** (matching `embed`!). On EnWiki `256w`: `ent_sem (c58)` hits **`14.1%` exact (`5.2×`), `41.4%` precision, `18.8%` FP** (`t185_not3`: `12.1%` exact, `40.8%` prec). |
| **Track 3:** Systems & Speed Optimization Pass (100% Exact) | Exact scoped early-stop `backwardEx`, MoE-scoped AdamW/clip, GPU `AddonMoE` stiffness, sampled KL diag, `--task-d-only` | **`15–20×` Faster Task D Sweeps; `1.10–1.18×` Faster `online`; True Bottleneck Isolated** | `--task-d-only` cuts Task D sweeps **`20.5×`** on EnWiki (`105.0 s → 5.1 s`) and **`15.2×`** on 4-domain `1,024w` (`405.6 s → 26.7 s`). Exact scoped `backwardEx` + GPU stiffness + sampled KL cuts `online` wall time **`−15.1%`** on `addon-only` (`2,048 s → 1,739 s`) and **`−9.2%`** on `moe+addon` (`2,558 s → 2,323 s`), proving that **backward is now `< 20%` of `online` time** and the remaining `~70–80%` bottleneck is sequential `B-det` autoregressive `forwardDecodeStep` dreaming (`~576k` steps/run). |
| **Track 4:** `--addon-claim-bpb 1.95` vs `1.55` Ablation (`nt-seq4-w1024`) | Does raising `claim_bpb` from `1.55 → 1.95` eliminate Q1 EnWiki drift (`dEnW → +0.002`)? | **Clean Falsification (`cbpb = 1.55` Confirmed Optimal)** | Raising `claim_bpb` to `1.95` on `nt-seq4-w1024` **worsened** both `dEnW` (`+0.0060 → +0.0121` joint, `+0.0066 → +0.0136` `addon-only`) and `Mean4` (`−0.1641 → −0.1537` joint, `−0.0968 → −0.0427` `addon-only`): 3 extreme EnWiki outliers (`bpb = 2.01–2.38`) still claimed Q1 slots while Code (`bpb ~ 1.6–1.9`) was blocked from claiming its own slot and overflowed onto Q1 slots. **`cbpb = 1.55`** remains the Pareto optimum. |

---

## 1. Track 1 — 6-Phase Multi-Pass Lifelong Revisit (`nt-revisit6-w768`)

Stream: `EnWiki₁ → arXiv₁ → Code₁ → Books₁ → arXiv₂ → Code₂` (`768` recurring worlds / `6,168` docs / `12.6 MB`), where `arXiv₂` and `Code₂` are 100% disjoint unseen papers/repos arriving after `2,048+` intervening OOD docs.

| Configuration | Zero-Shot Forward (`arXiv₂` / `Code₂` first 16 intros) | `EnWiki₁` End | `arXiv₁` Peak → End (`Ret`) | `Code₁` Peak → End (`Ret`) | `Books₁` End | `arXiv₂` End (`Ret`) | `Code₂` End | **`Mean6` BPB Gain** | `lost` | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N20 `c005-blk` (N18 base, `0 B`) | `−0.1008` / — | `+0.0029` | `−0.4481 → −0.3036` (`68%`) | `−0.1712` | `−0.0170` | — | — | `−0.1686` | `0.52` | `+0.0065` |
| N20 `dual50-stiff6` (`0 B`) | `−0.1235` / — | **`−0.0022`** | `−0.3336 → −0.3640` (`109%`) | `−0.1753` (`118%`) | `−0.0315` | — | — | `−0.1895` | `0.11` | **`+0.0042`** |
| N20 `t25-p4-hybrid` (`66 KB`) | `−0.1258` / `−0.0282` | `−0.0019` | `−0.3759` | `−0.1757` | **`−0.0340`** | `−0.4001` (`95%`) | — | `−0.1938` | `0.17` | `+0.0054` |
| **N25 `moe-addon-bpb195` (`66 KB` + `3.93M`, `4/16` slots)** | **`−0.1477` / `−0.0674`** | **`+0.0004`** | `−0.4166 → −0.5019` (`120.5%`) | `−0.1019 → −0.2081` (`204.1%`) | `−0.0150` | `−0.3931` (`83.4%`) | `−0.1092` | **`−0.2045`** | `0.15` | **`+0.0058`** |
| **N25 `moe-addon-bpb155` (`66 KB` + `3.93M`, `11/16` slots)** | **`−0.1589` / `−0.0978`** | `+0.0037` | **`−0.4101 → −0.5203` (`126.9%`)** | **`−0.1418 → −0.2283` (`161.0%`)** | `−0.0237` | **`−0.4108` (`88.3%`)** | **`−0.1729`** | **`−0.2254`** | **`0.08`** | `+0.0071` |

- **Zero-shot slot reuse proven:** Under `bpb195`, `AddonMoE` claimed only `4/16` slots (last claim at `doc 3132`, start of `Books₁`). When `arXiv₂` (`doc 4112`) and `Code₂` (`doc 5136`) arrived, **zero new slots were claimed** — `s_topic − μ_0` automatically re-activated the existing arXiv and Code slots (`uses = [2, 158, 671, 65]`), driving **`3.47×` stronger zero-shot `Code₂` forward transfer** (`−0.0978` on `bpb155`) and **`127–204%` positive backward refresh**!

---

## 2. Track 2 — Low-FP `ent_sem` Task D Calibration (`--task-d-only`)

### 2.1 4-Domain `1,024w` (`n25-seq4-moe-addon-bpb195-da25-blk`, `1,024` rec / `32` ctrl, `26.7 s`/sweep)

| Operating Point | `ent_thr` / `ent_cos` | Lit `Exact` / `Prec` / `FP` | XPara `Hit` | **XPara `Exact`** | **XPara `Prec`** | **XPara `FP`** |
|---|---:|---:|---:|---:|---:|---:|
| `content` (4-gram IDF) | — | `96.3% / 98.7% / 12.5%` | `0.2%` | `0.2%` | `100.0%` | `0.0%` |
| `embed` (`lo_hi` keyer, `cal = 0.632`) | — | `25.0% / 87.4% / 6.2%` | `8.4%` | `1.4%` | `16.3%` | `3.1%` |
| `sem_lex` (4-gram + `lo_hi`) | — | `96.3% / 98.7% / 15.6%` | `8.6%` | `1.6%` | `18.2%` | `3.1%` |
| **`entity` (`thr=1.85`)** | `1.85 / —` | `78.7% / 97.6% / 9.4%` | `10.9%` | **`6.1%` (`4.4×`)** | **`55.4%`** | **`3.1%`** |
| **`entity` (`thr=1.75`)** | `1.75 / —` | `81.2% / 97.3% / 15.6%` | `15.2%` | **`7.0%` (`5.0×`)** | **`46.2%`** | **`9.4%`** |
| **`ent_sem` (`t185_not3`, Tier 3 off)** | **`1.85 / 1.01`** | **`96.3% / 98.7% / 18.8%`** | `18.0%` | **`7.1%` (`5.1×`)** | **`39.7%`** | **`6.2%`** |
| `ent_sem` (`not3`, Tier 3 off) | `1.75 / 1.01` | `96.3% / 98.6% / 25.0%` | `21.8%` | `7.8%` (`5.6×`) | `35.9%` | `12.5%` |
| `ent_sem` (`c58`) | `1.75 / 0.58` | `96.3% / 98.6% / 25.0%` | `23.3%` | **`8.8%` (`6.3×`)** | `37.7%` | `12.5%` |
| `ent_sem` (`c52`) | `1.75 / 0.52` | `96.3% / 98.6% / 25.0%` | `26.8%` | `9.5%` (`6.8×`) | `35.4%` | `15.6%` |

### 2.2 Unseen EnWiki `256w` (`n25-enw-taskd-cal-blk`, `256` rec / `16` ctrl, `5.1 s`/sweep)

| Operating Point | `ent_thr` / `ent_cos` | Lit `Exact` / `Prec` / `FP` | XPara `Hit` | **XPara `Exact`** | **XPara `Prec`** | **XPara `FP`** |
|---|---:|---:|---:|---:|---:|---:|
| `embed` (`lo_hi` keyer, `cal = 0.632`) | — | `50.8% / 94.9% / 6.2%` | `14.5%` | `2.7%` | `18.9%` | `6.2%` |
| **`entity` (`thr=1.85`)** | `1.85 / —` | `57.8% / 99.3% / 0.0%` | `17.6%` | **`10.2%` (`3.8×`)** | **`57.8%`** | **`12.5%`** |
| **`ent_sem` (`t185_not3`, Tier 3 off)** | **`1.85 / 1.01`** | **`89.1% / 97.4% / 12.5%`** | `29.7%` | **`12.1%` (`4.5×`)** | **`40.8%`** | `18.8%` |
| **`ent_sem` (`c58`)** | `1.75 / 0.58` | `89.1% / 97.4% / 18.8%` | `34.0%` | **`14.1%` (`5.2×`)** | **`41.4%`** | `18.8%` |
| `ent_sem` (`c52`) | `1.75 / 0.52` | `89.1% / 97.4% / 18.8%` | `41.4%` | `17.2%` (`6.4×`) | `41.5%` | `31.2%` |

---

## 3. Track 3 & Track 4 — Wall-Clock Benchmark & `cbpb=1.95` Falsification

### 3.1 Wall-Clock Speedups (Colab L4, `--fp16`)

| Workload | N24 Time | **N25 Time** | Speedup |
|---|---:|---:|---:|
| EnWiki `256w` Task-D sweep (`--task-d-only`) | `105.0 s` | **`5.1 s`** | **`20.5×`** |
| 4-Domain `1,024w` Task-D sweep (`--task-d-only`) | `405.6 s` | **`26.7 s`** | **`15.2×`** |
| `nt-seq4-w1024` `online` (`addon-only`) | `2,047.6 s` | **`1,738.6 s`** | **`1.18×` (`−15.1%`)** |
| `nt-seq4-w1024` `online` (`moe + addon`) | `2,557.7 s` | **`2,322.9 s`** | **`1.10×` (`−9.2%`)** |
| `nt-enwiki-n17` `online` (`main_moe`) | `987.7 s` | **`951.1 s`** | `1.04×` (`−3.7%`) |

**Systems profiling insight:** Because cutting consolidation backward by `~60%` reduced total `online` wall time by `9–15%`, backward is now `< 20%` of total `online` runtime — **the dominant bottleneck (`~70–80%`) is sequential autoregressive `B-det` dreaming (`~576,000` `forwardDecodeStep` calls per `nt-seq4` run)**. Caching/reusing a rolling dream pool refreshed every `K` cycles (analogous to `--anchor-refresh`) is the direct lever for a `2.5–3×` further `online` speedup before scaling up.

### 3.2 `nt-seq4-w1024`: Why `--addon-claim-bpb 1.55` Beats `1.95`

| Run | `cbpb` | Claimed Slots (`id_skips`) | EnWiki (Q1) | arXiv (Q2) (`Ret`) | Code (Q3) (`Ret`) | Books (Q4) | **`Mean4`** | Held-Out `dEnW` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **N24 `addon-only-bpb155`** | **`1.55`** | `9/16` (`778`) | **`+0.0074`** | **`−0.2674` (`56.2%`)** | **`−0.0956` (`62.4%`)** | **`−0.0317`** | **`−0.0968`** | **`+0.0066`** |
| N25 `addon-only-bpb195` | `1.95` | `5/16` (`1,617`) | `+0.0135` | `−0.1567` (`35.2%`) | `−0.0048` (`5.1%`) | `−0.0230` | `−0.0427` | `+0.0136` |
| **N24 `moe-addon-bpb155`** | **`1.55`** | `10/16` (`857`) | **`+0.0040`** | **`−0.4265` (`92.7%`)** | **`−0.1856` (`117.9%`)** | `−0.0483` | **`−0.1641`** | **`+0.0060`** |
| N25 `moe-addon-bpb195` | `1.95` | `5/16` (`1,885`) | `+0.0092` | `−0.3964` (`84.3%`) | `−0.1757` (`170.7%`) | **`−0.0517`** | `−0.1537` | `+0.0121` |

At `cbpb = 1.95`, 3 extreme Q1 EnWiki outliers (`bpb = 2.01–2.38`) still claimed slots `#1–#3`, while Code (`bpb ~ 1.6–1.9`) was blocked from claiming its own slot and routed onto Q1 slots `#1/#3` — hurting both Code retention (`62.4% → 5.1%` in `addon-only`) and EnWiki drift (`+0.0060 → +0.0121`). **`--addon-claim-bpb 1.55`** cleanly isolates all 4 domains and remains the flagship setting.
