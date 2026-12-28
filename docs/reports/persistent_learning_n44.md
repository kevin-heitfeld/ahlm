# AHLM Track 1 + Track 2 Unification — N44 / N44b: Real Long-Context Natural Text (`16–32 KiB` PG-19 Books & Python Code), Balanced Discrete HPGM, Asymmetric `L = 2` `B-det` & Intra-Document `FastMem`

> **Scope:** Unifies Track 1 (discrete latent hierarchy HPGM) and Track 2 (`L = 2` `B-det` + `FastMem`) on **real repo/book-disjoint long-context natural UTF-8 corpora (`16 KiB` & `32 KiB` PG-19 Books and Python Code)** plus the `doclex32` control across 22 controlled NVIDIA L4 runs (15 N44 + 7 N44b):
> 1. **Unsupervised Balanced Discrete Categorical HPGM (`--z-cat`, `K = 64`, `--z-cat-bal 0.5`, `--sf-no-fb-tax`, `--free-bits-end 0.25`, `--pool-main`) on real `16 KiB` natural UTF-8 books & code** — curing discrete codebook MAP collapse (`3/64 → 64/64` active codes) and validating FLOP-matched (`--target-rate 0.25`) discrete HPGM against `B-det` and `Flat`, with IWAE (`K = 64`), latent ablation (`Δ₁ᶻ`), codebook entropy (`H_map / H_marg`), and cross-model scored unconditional prior generation.
> 2. **2-Level `B-det` (`L = 2`) with Asymmetric Local Windows (`--dec-window 128`, `--mid-window 64`) on real `32 KiB` documents** — validating granularity matching (`L = 2` vs `L = 1`) and closing the local byte-copy gap vs `Flat W = 1024` at `−30%..−35%` fewer FLOPs and faster wall-clock throughput.
> 3. **Exact Intra-Document `FastMem` Reset Curriculum (`--mem-reset-sched`, late-LR decay-free vs early-annealed + `--mem-decay`) on `doclex32` & `32 KiB` natural corpora** — settling the single-document `FastMem` credit-assignment question cleanly.
>
> **Commits:** `8fb26b3` (N44: exact `intra_reset` `FastMem` kernels & tests, FP16/natural-text analysis tools, `build_n44_longctx.py`, `eval_n44_longctx.py`), `c0059d3` (N44b: exact batch-marginal codebook load-balancing `hpgm_zcat_marg`/`hpgm_zcat_bal_bwd` + FD/GPU parity tests, `B-det --dec-window` wiring, warm-start `--target-rate` freeze fix, `H_marg` codebook telemetry).
> **Job scripts:** [colab/jobs-n44-track12.sh](../../colab/jobs-n44-track12.sh), [colab/jobs-n44b-track12.sh](../../colab/jobs-n44b-track12.sh) (NVIDIA L4, `--fp16`, `d = 256, H = 8, ff = 1024`, effective batch `4`, `12,000` steps except `6,000`-step `16 KiB` entropy teachers).

---

## 1. Benchmarks & Mechanisms

- **Real Long-Context Benchmarks ([scripts/build_n44_longctx.py](../../scripts/build_n44_longctx.py)):**
  - `nt-long16-books` / `nt-long32-books`: book-disjoint `16 KiB` / `32 KiB` PG-19 English book excerpts (`2,048` train / `32` val docs; `33.6 MB` / `67.1 MB`).
  - `nt-long16-code` / `nt-long32-code`: repo-disjoint `16 KiB` / `32 KiB` Python source files (`codeparrot-clean`, `2,048` train / `32` val docs).
  - Diagnostic `val.labels` (never seen during training): `L1` = word/identifier ends, `L2` = syntactic token ends, `L3` = paragraph / `def` / `class` block boundaries; per-doc content-word/identifier IDs (`len >= 4`, excluding top-64 stopwords) isolate `body_recur_near` (`≤ 256 B`) and `body_recur_far` (`> 256 B` up to `32 KiB`) strictly to repeating identifiers and content words.
- **Batch-Marginal Discrete Codebook Load-Balancing (`--z-cat-bal`, N44b, [kernels.cu](../../src/model/kernels.cu), [hpgm.zig](../../src/model/hpgm.zig), [ref_hpgm.zig](../../src/model/ref_hpgm.zig)):**
  - Let $\bar{q}_k = \frac{1}{M}\sum_{n \in S} q(z_n = k \mid x)$ be the batch-marginal posterior probability across all $M$ segment starts $S$ in the batch. Minimizing $\lambda_{\text{bal}}\frac{M}{N}\sum_{k=0}^{K-1}(\bar{q}_k + \epsilon)\log(K(\bar{q}_k + \epsilon))$ ($\epsilon = 10^{-7}$) yields the exact, zero-variance gradient $\Delta g_{n,k} = \frac{\lambda_{\text{bal}}}{N} q_{n,k}(\log(\bar{q}_k + \epsilon) - \sum_j q_{n,j}\log(\bar{q}_j + \epsilon))$ added strictly into `dQZ` (boundary-neutral, excluded from reported ELBO and SF boundary reward; verified by `f64` finite-difference and GPU-vs-CPU parity unit tests).
- **Exact Intra-Document `FastMem` Reset (`intra_reset`, N44, [kernels.cu](../../src/model/kernels.cu), [fastmem.zig](../../src/model/fastmem.zig)):**
  - Resets `M = 0` at every `intra_reset` chunk boundary in forward and zeros `dM = 0` across reset boundaries in backward, verified by `f64` FD and GPU-vs-CPU parity tests; validation always sets `intra_reset = 0` (full `32 KiB` document).

---

## 2. Controlled Experimental Results (Colab L4, All 22 Runs)

### 2.1 Real `16 KiB` Natural Text — Balanced Discrete HPGM (`--z-cat`, `K = 64`) vs `B-det` & `Flat`

All models use `d = 256, H = 8, ff = 1024`, `--fp16`, eff. batch `4`. `Flat W = 256` ran `6,000` steps (serving as baseline, entropy-rise warm-start teacher for the first `30%` of HPGM, and cross-model sample scorer); `B-det` and `HPGM` ran `12,000` steps (`786 MB` seen). HPGM has `3.42M` generative/inference params (`5.01M` total including `1.59M` training-only posterior encoder) vs `B-det` `3.41M` and `Flat` `3.28M`.

| Corpus & Run | Arch | Inf MFLOP/B | `kB/s` | **Val BPB** (IWAE64 on 16d) | `header` (`12.5%`) | `body_first` | `recur_near` (`≤256 B`) | **`recur_far` (`>256 B`)** | `B/seg` (% forced) | Latent / Codebook (`MAP` / `Marg`) / Prior Gen |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **PG-19 Books `16 KiB`** | | | | | | | | | | |
| `n44-books16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `640` | `1.6763` | `1.6997` | `1.6216` | `2.1642` | `1.9217` | — | Gen ref BPB **`1.7851`** (`100%` UTF-8) |
| `n44-books16-bdet1` (`12k`) | `bdet L=1` | `5.41` | `639` | `1.6757` | `1.7076` | `1.6202` | `2.1743` | `1.9126` | `4.05` | Gen ref BPB `1.9957` (`100%` UTF-8) |
| `n44-books16-hpgm-cat64` (N44) | `hpgm-cat64` | `4.93` | `233` | `1.6148` (`1.6339`, gap `−0.0032`) | `1.6411` | `1.5622` | `2.0588` | `1.8525` | `4.69` (`0.0%`) | `R_z=0.0810`, `Δ₁ᶻ=+0.305`, `prior D 1.838`; MAP `3/64` (`H 0.03b`); Gen ref `2.0689` (`100%`) |
| **`n44b-books16-hpgm-cat64-bal05`** (N44b) | **`hpgm-cat64` (`bal=0.5`)** | **`4.80`** (`−11%`) | `237` | **`1.6066`** (`1.6264`, gap `−0.0025`) | **`1.6409`** | **`1.5568`** | **`2.0394`** | **`1.8172`** (`−0.0954`!) | **`4.98` (`0.1%`)** | `R_z=0.0753`, `Δ₁ᶻ=+0.145`, **`prior D 1.6735`**; **`64/64` MAP (`H 5.54b` / `Hm 6.00b`)**; Gen ref **`2.0212`** (`100%`) |
| **Python Code `16 KiB`** | | | | | | | | | | |
| `n44-code16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `641` | `1.3805` | `1.3536` | `1.2669` | `1.3982` | `1.9451` | — | Gen ref BPB **`1.6650`** (`87.5%` UTF-8) |
| `n44-code16-bdet1` (`12k`) | `bdet L=1` | `4.85` | `656` | `1.4523` (`1.4506`) | `1.4138` | `1.3132` | `1.6309` | `1.9817` | `5.14` | Gen ref BPB `2.0211` (`100%` UTF-8) |
| `n44-code16-hpgm-cat64` *(N44, unconstrained)* | `hpgm-cat64` | `17.39` *(3.6×)* | `166` | `1.0322` (`1.0010`) | `1.1984` | `1.0497` | `0.6820` | `1.1565` | `1.22` (`0.0%`) | `R_z=0.2615`, `Δ₁ᶻ=+0.757`; MAP `6/64`; Gen ref `2.5256` (`87.5%`) |
| **`n44b-code16-hpgm-cat64-bal05-r25`** (N44b) | **`hpgm-cat64` (`bal=0.5, r=0.25`)** | **`5.36`** (`−20%` vs Flat) | `231` | **`1.0714`** (**`1.0470`**, gap `−0.0051`) | **`1.2429`** | **`1.0775`** | **`0.7820`** | **`1.1807`** (`−0.8010`!) | **`3.96` (`0.8%`)** | `R_z=0.0909`, `Δ₁ᶻ=+0.121`, **`prior D 1.0850`**; **`64/64` MAP (`H 4.89b` / `Hm 6.00b`)**; Gen ref **`2.3509`** (`93.8%`) |

**Key Breakthroughs on `16 KiB` Real Natural Text (N44 → N44b):**
1. **`--z-cat-bal 0.5` completely cures discrete codebook collapse (`3/64 → 64/64` active MAP codes) and improves EVERY metric simultaneously:**
   - On **PG-19 Books `16 KiB`**, `H_map` jumps from `0.031 → 5.542 bits` (`ppl 1.02 → 46.58`, `H_marg = 5.999 / 6.000 bits`, **`64/64` active MAP codes**). Emergent unsupervised codes cleanly cluster English morphology and word classes (`code 35`: `"all " | "animal " | "a " | "and " | "at "`; `code 24`: `"the " | "I " | "The " | "THE "`; `code 18`: `"life-" | "least " | "little " | "light "`; `code 58`: `"want " | "was " | "wake " | "floated "`; `code 39`: `"de" | "De" | "below " | "un"`).
   - Simultaneously, **Val ELBO improves `1.6148 → 1.6066`** (**`−0.0691` BPB ahead of `B-det`**, **`−0.0697` BPB ahead of `Flat W = 256`**) at **even lower compute (`4.80 MFLOP/B`, `−11.3%` vs `B-det`, `−28.3%` vs `Flat`)**, **`body_recur_far` drops another `−0.0353` to `1.8172`** (`−0.0954` BPB ahead of `B-det`), **`prior sample z` `D` improves `−0.165` BPB (`1.838 → 1.6735`)**, and unconditional prior generation `ref_bpb` improves `2.0689 → 2.0212` (`100%` valid UTF-8, `100%` printable prose and verse). Segment alignment reaches `63.05%` token-end F1 (`87.2%` precision), `78.8%` word-end F1 (offset `−1`), and `99.49%` paragraph-break recall (`4.98 B/seg`, `0.1%` forced).
2. **FLOP-matched discrete HPGM (`--target-rate 0.25`) CRUSHES both `B-det` (`−0.381` BPB) and `Flat W = 256` (`−0.309` BPB) on real `16 KiB` Python code:**
   - Holding `3.96 B/seg` (`0.8%` forced, **`5.36 MFLOP/B` = `−20%` fewer FLOPs than `Flat W = 256`**), `n44b-code16-hpgm-cat64-bal05-r25` reaches **`1.0714` ELBO** (`IWAE64 = 1.0470` vs `1.0518` ELBO on 16-doc subset), slashing **`body_recur_far` by `−0.8010` BPB vs `B-det` (`1.1807` vs `1.9817`)** and `−0.7644` BPB vs `Flat W = 256` (`1.9451`), with **`64/64` active MAP codes (`H_map = 4.890 bits`, `ppl = 29.64`)**, `R_z = 0.0909`, `Δ₁ᶻ = +0.1210`, `prior sample z` `D = 1.0850`, and `47.74%` token-end F1 (`2.14×` chance).
   - **Architectural explanation:** `B-det` passes only the **single first byte's encoder state `h_{a_j}`** into global `main`, losing bytes `2..L` of multi-byte Python identifiers, whereas `HPGM (--pool-main --z-cat)` feeds `main` both the **mean-pooled encoder representation of the entire previous segment** and its **64-way discrete latent `W_zm z_{j-1}`**. Adding segment mean-pooling to `B-det` itself is an immediate high-leverage carryover for Track 2!

---

### 2.2 Real `32 KiB` Natural Text & `doclex32` — Asymmetric `L = 2` `B-det` (`--dec-window 128`) & Intra-Doc `FastMem`

All runs use `d = 256, H = 8, ff = 1024`, `--fp16`, eff. batch `4`, `12,000` steps (`1.57 GB` seen).

| Corpus & Run | Arch | Params | Inf MFLOP/B | `kB/s` | **Val BPB** (Best) | `header` | `body_first` | `recur_near` (`≤256 B`) | **`recur_far` (`>256 B`)** | `B/c1` (`B/c2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **PG-19 Books `32 KiB`** | | | | | | | | | | |
| `n44-books32-flat-w1024` | `flat W=1024` | `3.28M` | `7.47` | `545` | **`1.6017`** | **`1.6329`** | **`1.5212`** | **`2.0916`** | `1.8711` | — |
| `n44-books32-bdet1` | `bdet L=1` | `3.41M` | `6.82` | `519` | `1.6345` | `1.6694` | `1.5546` | `2.2853` | `1.8600` | `3.76` |
| `n44b-books32-bdet2` (N44b, no FM) | `bdet L=2 (dw=31)` | `5.12M` | `5.07` | `571` | `1.6263` | `1.6608` | `1.5444` | `2.2850` | `1.8609` | `3.36` (`13.3`) |
| `n44-books32-bdet2-l1fm64-curric` (N44) | `bdet L=2 + L1 FM` | `5.16M` | `5.13` | `487` | `1.6240` | `1.6624` | `1.5444` | `2.2437` | `1.8522` | `3.32` (`12.8`) |
| **`n44b-books32-bdet2-dw128`** (N44b) | **`bdet L=2 (dw=128)`** | `5.12M` | **`5.19`** (`−31%`) | **`556`** | **`1.6058`** (`−0.0205`!) | `1.6386` | `1.5251` | `2.2511` | **`1.8386`** (`−0.0325` vs Flat!) | `3.36` (`12.8`) |
| **Python Code `32 KiB`** | | | | | | | | | | |
| `n44-code32-flat-w256` | `flat W=256` | `3.28M` | `6.69` | `591` | `1.0840` (`1.0817`) | `1.1168` | `0.9670` | `1.0265` | `1.6116` | — |
| `n44-code32-flat-w1024` | `flat W=1024` | `3.28M` | `7.47` | `547` | **`0.8934`** (`0.8924`) | **`0.9653`** | **`0.8461`** | **`0.4050`** | **`1.5393`** | — |
| `n44-code32-bdet1` | `bdet L=1` | `3.41M` | `5.83` | `551` | `1.1840` (`1.1795`) | `1.2422` | `1.0492` | `1.2244` | `1.6619` | `4.65` |
| `n44-code32-bdet2` (N44) | `bdet L=2 (dw=31)` | `5.12M` | `5.04` | `534` | `1.0853` (`1.0837`) | `1.1346` | `0.9890` | `0.9375` | `1.6041` | `3.19` (`15.3`) |
| `n44-code32-bdet2-l1fm64-curric` (N44) | `bdet L=2 + L1 FM` | `5.16M` | `5.12` | `455` | `1.1036` (`1.0941`) | `1.1595` | `0.9947` | `0.9921` | `1.6322` | `3.16` (`14.2`) |
| `n44b-code32-bdet2-dw128` (N44b) | `bdet L=2 (dw=128)` | `5.12M` | **`4.82`** (`−35%`) | **`585`** | `0.9842` (`0.9832`) | `1.0364` | `0.9137` | `0.6789` | **`1.5550`** | `4.08` (`18.6`) |
| **`n44b-code32-bdet2-dw128-mw64`** (N44b) | **`bdet L=2 (dw=128, mw=64)`** | `5.12M` | **`4.86`** (`−35%`) | **`582`** | **`0.9705`** (`0.9687`, `−0.115`!) | `1.0269` | `0.8986` | **`0.6516`** | `1.5583` | `4.03` (`18.2`) |
| **Synthetic `doclex32` (`true = 1.3291`)** | | | | | | | | | | |
| `n42b-d32-bdet2-l1fm64` *(N42b, no curric)* | `L2 + 64b L1 FM` | `5.16M` | `4.80` | — | `1.7095` | — | — | `1.5883` | `1.8643` (`ex 1.485`) | `~4.0` (`~16`) |
| `n44-d32-bdet2-l1fm64-curric` *(N44, late 10k:0)* | `L2 + 64b L1 FM` | `5.16M` | `4.78` | `486` | `1.7129` | `1.7083` | `1.8718` | `1.5924` | `1.8685` (`ex 1.485`) | `4.14` (`16.4`) |
| **`n44b-d32-bdet2-l1fm64-early-dec`** *(N44b, 4k:0 + decay)* | **`L2 + 64b dec L1 FM`** | `5.16M` | `4.90` | `480` | **`1.7085`** *(L2 record)* | `1.7083` | `1.8695` | **`1.5876`** | **`1.8626`** (`ex 1.485`) | `3.77` (`15.1`) |

**Key Findings on `32 KiB` Natural Text & `doclex32` (N44 → N44b):**
1. **Granularity matching + asymmetric decoder window (`--dec-window 128`) yields massive Pareto wins on BOTH `32 KiB` corpora:**
   - **PG-19 Books `32 KiB`:** Pure `L = 2` (`1.6263`) beats `L = 1` (`1.6345`) at `−26%` FLOPs; adding `--dec-window 128` drops val BPB another **`−0.0205` to `1.6058`** (within `0.0041` of `Flat W = 1024`'s `1.6017` overall) while **running faster (`556` vs `545 kB/s`), using `−30.5%` fewer FLOPs (`5.19` vs `7.47 MF/B`), and setting an all-time `body_recur_far` record (`1.8386`, `−0.0325` BPB ahead of `Flat W = 1024`)**.
   - **Python Code `32 KiB`:** Widening `--dec-window 128` (+ `--mid-window 64`) cuts val BPB by **`−0.1148` BPB (`1.0853 → 0.9705`, best `0.9687`)** — **`−0.2135` BPB ahead of `L = 1` `bdet1`** and **`−0.1135` BPB ahead of `Flat W = 256`**, closing `60%` of the `Flat W = 1024` gap (`near 0.9375 → 0.6516`, `far 1.6041 → 1.5550–1.5583`). Remarkably, relieving `L1`/`L2` of local copy duty lets chunks grow (`3.19 → 4.03 B/c1`, `15.3 → 18.2 B/c2`), **simultaneously REDUCING total FLOPs (`5.04 → 4.86 MF/B`, `−35%` vs `Flat W = 1024`) and increasing L4 throughput (`534 → 582 kB/s`, faster than `Flat W = 1024`'s `547 kB/s`)**!
2. **Single-document `L1 FastMem` definitively settled:**
   - N44 cleanly falsified late-LR decay-free `intra_reset` (`10k/12k`, `1.7129` on `doclex32`, `1.1036` on `code32`).
   - N44b's early-annealed (`4k/12k` at `75%` peak LR) + `--mem-decay` + warmed-up `write_l1 = 0.002` fixes the transition cleanly (`β̄` settles at `0.0235`) and sets a new `L = 2` `doclex32` record (`1.7085`, `far 1.8626`), while establishing that single-doc `L1 FastMem` yields only `~−0.002` BPB over pure `L = 2` (and `−0.0023 / −0.0087` on `books32`). **Architectural takeaway:** global `L2` attention + `EpisodicStore` handles within-document/long-range lookup far better than single-doc `FastMem`, whereas `FastMem` excels in its original cross-document online `WorldStream` role (`18–20×` lead selectivity).

---

## 3. Cleanly Falsified Hypotheses & Carryover Principles

- **Unconstrained (`--target-rate 0`) HPGM on low-entropy code (N44 → solved N44b):** Without rate control, HPGM shrinks to `1.22 B/seg` (`17.39 MF/B`) on repetitive Python syntax; adding `--target-rate 0.25` (frozen during warm start) holds `3.96 B/seg` (`5.36 MF/B`) and delivers **`−0.381` BPB over `B-det`** and **`−0.309` BPB over `Flat W = 256`**.
- **Unbalanced discrete `--z-cat` codebook (N44 → solved N44b):** Without `--z-cat-bal`, MAP mode collapses `99.7%` onto 1 code (`3/64` active); `--z-cat-bal 0.5` unlocks **`64/64` active MAP codes** on both books (`H_map = 5.54b`) and code (`H_map = 4.89b`), improving ELBO, `far_recur`, and prior-sampled likelihood simultaneously.
- **Late-LR decay-free single-doc `FastMem` curriculum (N44 → bounded N44b):** Single-doc `L1 FastMem` is at best a `−0.002` BPB refinement over `L = 2` global attention; `B-det` gains orders of magnitude more (`−0.021` to `−0.115` BPB at lower FLOPs) from `--dec-window 128` + `--mid-window 64`, and HPGM's `−0.381` BPB win on Python code points directly to **adding segment mean-pooling (`pool_main`) to `B-det`** for the next `1B` / scaled backbone.
