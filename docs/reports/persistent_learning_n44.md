# AHLM Track 1 + Track 2 Unification — N44: Real Long-Context Natural Text (`16–32 KiB` PG-19 Books & Python Code), Discrete HPGM & Intra-Document `FastMem` Curriculum

> **Scope:** Tests the two Track 1 / Track 2 unification frontiers on **real repo/book-disjoint long-context natural UTF-8 corpora (`16 KiB` & `32 KiB` PG-19 Books and Python Code)** plus the `doclex32` control:
> 1. **Unsupervised Discrete Categorical HPGM (`--z-cat`, `K = 64`, `--sf-no-fb-tax`, `--free-bits-end 0.25`, `--pool-main`) on real `16 KiB` natural UTF-8 text** — testing whether N42's boundary-tax cure transfers from 4-letter synthetic `doclex16` to real English books and Python code, with IWAE (`K = 64`), latent ablation (`Δ₁ᶻ`), discrete codebook entropy diagnostics, and unconditional prior generation scored by cross-model reference BPB.
> 2. **2-Level `B-det` (`L = 2`) & Exact Intra-Document `FastMem` Reset Curriculum (`--mem-reset-sched`) on real `32 KiB` documents and `doclex32`** — testing whether granularity matching (`~3–4 B` words/tokens at L1, `~13–15 B` phrases/statements at L2) pays off on real `32 KiB` natural data and whether short-to-long intra-document `FastMem` resets unlock `> 256 B` associative lookup inside a single document.
>
> **Commit:** `8fb26b3` (exact `intra_reset` CUDA + CPU `FastMem` kernels & FD/GPU tests, FP16/natural-text upgrades for `entropy`/`chunks`/`segments`/`iwae`/`probe`/`generate`/`eval --bytes`, discrete codebook analytics, `scripts/build_n44_longctx.py`, `scripts/eval_n44_longctx.py`).
> **Job script:** [colab/jobs-n44-track12.sh](../../colab/jobs-n44-track12.sh) (15 runs on NVIDIA L4, `--fp16`, `d = 256, H = 8, ff = 1024`, effective batch `4`, `12,000` steps except `6,000`-step `16 KiB` entropy teachers).

---

## 1. Benchmark & Implementation Summary

- **Real Long-Context Benchmarks ([scripts/build_n44_longctx.py](../../scripts/build_n44_longctx.py)):**
  - `nt-long16-books` / `nt-long32-books`: book-disjoint `16 KiB` / `32 KiB` PG-19 English book excerpts (`2,048` train / `32` val docs; `33.6 MB` / `67.1 MB`).
  - `nt-long16-code` / `nt-long32-code`: repo-disjoint `16 KiB` / `32 KiB` Python source files (`codeparrot-clean`, `2,048` train / `32` val docs).
  - Structural diagnostic labels (`val.labels`, never seen during training): `L1` = word/identifier ends, `L2` = syntactic token ends, `L3` = paragraph / `def` / `class` block boundaries; per-document content-word/identifier IDs (`len >= 4`, excluding top-64 stopwords) emit `motif` IDs `1..32767` for repeating identifiers/content words vs unique non-repeating IDs `32768..65534` for non-content bytes so `body_recur_near` (`≤ 256 B`) and `body_recur_far` (`> 256 B` up to `32 KiB`) strictly measure content-word/identifier recurrences.
- **Exact Intra-Document `FastMem` Reset (`intra_reset` in [kernels.cu](../../src/model/kernels.cu), [fastmem.zig](../../src/model/fastmem.zig), [bdet.zig](../../src/model/bdet.zig), [train.zig](../../src/model/train.zig)):**
  - Resets `M = 0` at every `intra_reset` chunk boundary in forward, zeros `dM = 0` across reset boundaries in backward (with exact `m_final` alignment when a routed bank is idle in the final block), verified by `f64` finite-difference and GPU-vs-CPU parity unit tests. Single-document validation (`evaluate` / `final_ev`) always sets `intra_reset = 0` (full `32 KiB` document).
- **Natural-Text & Codebook Diagnostics ([segments.zig](../../src/model/segments.zig), [generate.zig](../../src/model/generate.zig), [train.zig](../../src/model/train.zig)):**
  - Optional `val.labels` + `--fp16` across all analysis subcommands; discrete `--z-cat` codebook utilization (`active_codes`, `entropy_bits`, `perplexity`, top-8 codes + UTF-8 examples); `eval --bytes FILE --doc-len L` for cross-model reference BPB scoring of generated `.bytes` files.

---

## 2. Controlled Experimental Results (Colab L4, All 15 Runs)

### 2.1 Real `16 KiB` Natural Text — Unsupervised Discrete HPGM (`--z-cat`, `K = 64`) vs `B-det` & `Flat`

All models use `d = 256, H = 8, ff = 1024`, `--fp16`, eff. batch `4`. `Flat W = 256` ran `6,000` steps (also serving as the causal entropy-rise warm-start teacher for the first `30%` of HPGM training); `B-det` and `HPGM` ran `12,000` steps (`786 MB` seen). HPGM has `3.42M` generative/inference params (`5.01M` total including `1.59M` training-only posterior encoder) vs `B-det` `3.41M` and `Flat` `3.28M`.

| Corpus & Run | Arch | Inf MFLOP/B | `kB/s` | **Val BPB** | `header` (`12.5%`) | `body_first` | `recur_near` (`≤256 B`) | **`recur_far` (`>256 B`)** | `B/seg` (% forced) | Latent / Codebook / Gen Ref BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **PG-19 Books `16 KiB`** | | | | | | | | | | |
| `n44-books16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `640` | `1.6763` | `1.6997` | `1.6216` | `2.1642` | `1.9217` | — | Gen ref BPB **`1.7851`** (`100%` UTF-8) |
| `n44-books16-bdet1` (`12k`) | `bdet L=1` | `5.41` | `639` | `1.6757` | `1.7076` | `1.6202` | `2.1743` | `1.9126` | `4.05` | Gen ref BPB `1.9957` (`100%` UTF-8) |
| **`n44-books16-hpgm-cat64`** (`12k`) | **`hpgm-cat64`** | **`4.93`** (`−9%`) | `233` | **`1.6148`** (`−0.0609`) | **`1.6411`** | **`1.5622`** | **`2.0588`** | **`1.8525`** (`−0.0601`) | **`4.69` (`0.0%`)** | `IWAE64 = 1.6339` (`−0.00315` vs `1.6363` on 16 docs); **`R_z = 0.0810`**, **`Δ₁ᶻ = +0.3053`**; Word F1 **`0.843`** (`−1`); MAP `cb = 3/64`; Gen ref `2.0689` (`100%` UTF-8) |
| **Python Code `16 KiB`** | | | | | | | | | | |
| `n44-code16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `641` | `1.3805` | `1.3536` | `1.2669` | `1.3982` | `1.9451` | — | Gen ref BPB **`1.6650`** (`87.5%` UTF-8) |
| `n44-code16-bdet1` (`12k`) | `bdet L=1` | **`4.85`** | `656` | `1.4523` (`1.4506`) | `1.4138` | `1.3132` | `1.6309` | `1.9817` | `5.14` | Gen ref BPB `2.0211` (`100%` UTF-8) |
| `n44-code16-hpgm-cat64` *(unconstrained)* | `hpgm-cat64` | `17.39` *(3.6×!)* | `166` | `1.0322` *(not FLOP-matched)* | `1.1984` | `1.0497` | `0.6820` | `1.1565` | `1.22` (`0.0%`) | `IWAE64 = 1.0010` (`−0.00888`); `R_z = 0.2615`, `Δ₁ᶻ = +0.7570`; MAP `cb = 6/64`; Gen ref `2.5256` (`87.5%`) |

**Key Findings on `16 KiB` Real Natural Text:**
1. **Breakthrough — Unsupervised discrete HPGM decisively beats both `B-det` and `Flat` on real `16 KiB` PG-19 English books at LOWER compute:**
   - `n44-books16-hpgm-cat64` achieves **`1.6148` ELBO** (`−0.0609` BPB better than `B-det`'s `1.6757` and `−0.0615` BPB better than `Flat W = 256`'s `1.6763`) at **`4.93 MFLOP/B`** (`−8.9%` fewer inference FLOPs than `B-det`, `−26.3%` fewer than `Flat`), winning on **every single byte class** (`header −0.0665`, `body_first −0.0580`, `body_recur_near −0.1156`, `body_recur_far −0.0601`).
   - On the 16-doc IWAE subset (`--docs 16`), `ELBO(sample 0) = 1.6363` and `IWAE(K = 1) = 1.6370` tighten to **`IWAE(K = 64) = 1.6339`** (`−0.00315` BPB gap).
   - **Emergent English word segmentation (`84.3%` F1):** After releasing the entropy-rise warm start at step `3,601`, HPGM naturally holds **`4.69 B/seg` (`0.0%` forced)** and discovers clean whitespace-delimited English word boundaries (`84.3%` word-end F1 at offset `−1`; segments literally read `"At " | "Last " | "by " | "Charles " | "Kingsley\n"`).
   - **Active latents + fluent unconditional prior samples:** Stochastic latents stay genuinely informative (`R_z = 0.0810` bits/B, `~0.38` bits/seg; `Δ₁ᶻ = +0.3053` prior-sampled / `+0.3651` zeroed), and unconditional prior generation (`16 × 512 B`) produces **`100.0%` valid UTF-8, `100.0%` printable** Victorian prose and verse (`H₈ = 12.93`, `distinct₈ = 0.974`).
2. **Sharp Diagnostic #1 — Discrete codebook MAP concentration (`3/64` codes in argmax mode):**
   - Although stochastic `q(z)` carries `0.38` bits/seg and `Δ₁ᶻ = +0.3053`, in argmax `mean` mode `code 53` wins `99.69%` of segments (`H = 0.031` bits, `ppl = 1.02`) — meaning `q(z)` concentrates its mode on one default code while placing calibrated tail mass across alternative codes during sampling. This explains why prior-sampled generation (`ref_bpb = 2.0689`) trails `B-det` (`1.9957`) and `Flat` (`1.7851`) slightly and points directly to an explicit **batch-marginal codebook entropy / load-balancing regularizer** in N44b.
3. **Sharp Diagnostic #2 — Unconstrained HPGM shrinks to `1.22 B/seg` on low-entropy Python code:**
   - Because `--target-rate` was left at `0`, releasing boundaries at step `3,601` on repetitive Python syntax caused `n44-code16-hpgm-cat64` to shrink segment length from `3.94 → 1.22 B/seg`, turning `main` into near-byte-level full `16 KiB` attention (`17.39 MFLOP/B`, `3.6×` `B-det`). Its `1.0322` ELBO / `1.0010` IWAE(64) is therefore **not FLOP-matched**; enforcing `--target-rate 0.25` (already implemented in `train.zig`) is required for a fair `~4 B/seg` comparison on code.

---

### 2.2 Real `32 KiB` Natural Text & `doclex32` — 2-Level `B-det` (`L = 2`) & Intra-Document `FastMem` Curriculum

All runs use `d = 256, H = 8, ff = 1024`, `--fp16`, eff. batch `4`, `12,000` steps (`1.57 GB` seen). The `curric` runs used `--mem-reset-sched 0:256,2000:512,4000:1024,6000:2048,8000:4096,10000:0` with `64`-bank top-2 L1 `FastMem` (`d_k=32, d_v=16`, `write_l1=0`, `beta_bias=-1`, no decay).

| Corpus & Run | Arch | Params | Inf MFLOP/B | `kB/s` | **Val BPB** (Best) | `header` | `body_first` | `recur_near` (`≤256 B`) | **`recur_far` (`>256 B`)** | `B/c1` (`B/c2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **PG-19 Books `32 KiB`** | | | | | | | | | | |
| `n44-books32-flat-w1024` | `flat W=1024` | `3.28M` | `7.47` | `545` | **`1.6017`** | **`1.6329`** | **`1.5212`** | **`2.0916`** | `1.8711` | — |
| `n44-books32-bdet1` | `bdet L=1` | `3.41M` | `6.82` | `519` | `1.6345` | `1.6694` | `1.5546` | `2.2853` | `1.8600` | `3.76` |
| **`n44-books32-bdet2-l1fm64-curric`** | **`bdet L=2 + L1 FM`** | `5.16M` | **`5.13`** (`−31%`) | `487` | **`1.6240`** (`−0.0105` vs L1) | `1.6624` | `1.5444` | `2.2437` | **`1.8522`** (`−0.0189` vs Flat!) | `3.32` (`12.8`) |
| **Python Code `32 KiB`** | | | | | | | | | | |
| `n44-code32-flat-w256` | `flat W=256` | `3.28M` | `6.69` | `591` | `1.0840` (`1.0817`) | `1.1168` | `0.9670` | `1.0265` | `1.6116` | — |
| `n44-code32-flat-w1024` | `flat W=1024` | `3.28M` | `7.47` | `547` | **`0.8934`** (`0.8924`) | **`0.9653`** | **`0.8461`** | **`0.4050`** | **`1.5393`** | — |
| `n44-code32-bdet1` | `bdet L=1` | `3.41M` | `5.83` | `551` | `1.1840` (`1.1795`) | `1.2422` | `1.0492` | `1.2244` | `1.6619` | `4.65` |
| **`n44-code32-bdet2`** | **`bdet L=2`** | `5.12M` | **`5.04`** (`−25%`) | `534` | **`1.0853`** (`1.0837`) | `1.1346` | `0.9890` | **`0.9375`** *(beats W256!)* | **`1.6041`** *(beats W256!)* | `3.19` (`15.3`) |
| `n44-code32-bdet2-l1fm64-curric` | `bdet L=2 + L1 FM` | `5.16M` | `5.12` | `455` | `1.1036` (`1.0941`) | `1.1595` | `0.9947` | `0.9921` | `1.6322` | `3.16` (`14.2`) |
| **Synthetic `doclex32` (`true = 1.3291`)** | | | | | | | | | | |
| `n42b-d32-bdet2-l1fm64` *(N42b, no curric)* | `bdet L=2 + L1 FM` | `5.16M` | `4.80` | — | **`1.7095`** | — | — | **`1.5883`** | **`1.8643`** (`ex 1.485`) | `~4.0` (`~16`) |
| `n44-d32-bdet2-l1fm64-curric` *(N44)* | `bdet L=2 + L1 FM` | `5.16M` | `4.78` | `486` | `1.7129` | `1.7083` | `1.8718` | `1.5924` | `1.8685` (`ex 1.485`) | `4.14` (`16.4`) |

**Key Findings on `32 KiB` Real Natural Text & `doclex32`:**
1. **Breakthrough — Granularity matching confirmed on BOTH real `32 KiB` natural corpora (`L = 2` beats `L = 1` at lower compute!):**
   - Unlike synthetic `doclex32` (whose true motifs are only `~4.4 B`, favoring `L = 1`), real `32 KiB` documents have genuine multi-scale structure (`3–5 B` words/tokens, `12–16 B` phrases/statements, paragraphs/`def` blocks).
   - On **`books32`**, `n44-books32-bdet2-l1fm64-curric` (`5.13 MFLOP/B`, `3.32 B/c1`, `12.8 B/c2`) beats `L = 1` `bdet1` (`6.82 MFLOP/B`) on overall BPB (`1.6240` vs `1.6345`, `−0.0105` BPB at `−25%` FLOPs) and **beats `Flat W = 1024` (`7.47 MFLOP/B`) on distant content-word recurrences `body_recur_far` (`1.8522` vs `1.8711`, `−0.0189` BPB) at `−31%` fewer FLOPs**, while `L2` spontaneously aligns with paragraph breaks (`16.3%` F1 at offset `−1` = **`8.6×` chance**) and `L1` reaches `56.1%` token-end F1 at offset `−2`.
   - On **`code32`**, pure `n44-code32-bdet2` (`5.04 MFLOP/B`, `3.19 B/c1`, `15.3 B/c2`) **crushes `L = 1` `bdet1` by `−0.0987` BPB (`1.0853` vs `1.1840`)** and matches `Flat W = 256` (`1.0840`) while beating `Flat W = 256` on BOTH `body_recur_near` (`0.9375` vs `1.0265`, `−0.089` BPB) and `body_recur_far` (`1.6041` vs `1.6116`) at **`−25%` fewer FLOPs**. Its `L1` chunker achieves **`58.9%` (`62.2%` with FM) token-end F1 (`87.4%` word/identifier recall)** vs `bdet1`'s `19.1%`, and `L2` achieves **`59.4%` recall on `def`/`class` block boundaries (`8.2×` chance)**.
2. **Clean Diagnosis of `Flat W = 1024` (`0.8934`) vs `bdet2` (`1.0853`) on Python Code:**
   - The class breakdown pinpoints the gap cleanly: `body_recur_near` (`14.5%` of Python code bytes — local variable names, `self.foo`, indented blocks within `32–256 B`) drops a massive **`−0.62` BPB** from `Flat W = 256` (`1.0265`) to `Flat W = 1024` (`0.4050`, `256 B/layer` direct byte-level KV copy). By contrast, `bdet2` used `enc_window = dec_window = 31` (`8×` narrower at the byte level!), forcing `32–256 B` local copies through the chunk bottlenecks. On `books32`, where `body_recur_near` is only `3.2%`, `bdet2` beats `Flat W = 1024` on `far_recur` and loses only on local `dec_window = 31`. Widening `dec_window` (`31 → 128`, only `~+0.25 MFLOP/B`) is the clean architectural fix.
3. **Cleanly Falsified — Late-LR Intra-Document `FastMem` Reset Curriculum (`0:256 → 10k:0`):**
   - On `doclex32`, `n44-d32-bdet2-l1fm64-curric` (`1.7129`, `far = 1.8685`) slightly trailed N42b's no-curriculum `n42b-d32-bdet2-l1fm64` (`1.7095`, `far = 1.8643`). On `code32`, `n44-code32-bdet2-l1fm64-curric` (`1.1036`, best `1.0941`, `far = 1.6322`) trailed pure `n44-code32-bdet2` (`1.0853`, `far = 1.6041`) by `+0.0183` BPB.
   - **Root cause (from training logs):** (i) The schedule waited until step `10,000 / 12,000` to reach `reset = 0`, when cosine LR had already decayed to `1.63e-4` (`16%` of peak); (ii) during short-block phases (`reset = 256..2048`), with `write_l1 = 0` and no decay (`--mem-decay`), `β̄` climbed to `0.35–0.55` (dense noisy writes that only work inside short blocks) and then collapsed (`0.51 → 0.131`) upon hitting full-doc `reset = 0` at low LR. Any follow-up curriculum must finish annealing to `reset = 0` by `30–40%` of training (while LR is still near peak) AND pair with `--mem-decay` or light write selectivity so `M` learns selective long-horizon retention rather than short-block overwriting.

---

## 3. Concrete Next Follow-Ups (N44b)

1. **Codebook Load-Balancing + Rate-Controlled Natural-Text HPGM:** Add a lightweight batch-marginal entropy/load-balancing loss on `q(z)` (so all 64 discrete codes share MAP assignments instead of `code 53 = 99.7%`, improving prior-sampled generation) and run `--target-rate 0.25` on `nt-long16-code` for a FLOP-matched `~4 B/seg` comparison against `B-det`.
2. **Wider Local Decoder Window (`--dec-window 128`) on `32 KiB` `L = 2` `B-det`:** Close the `body_recur_near` byte-copy gap vs `Flat W = 1024` on `code32` and `books32` at minimal FLOP overhead (`~+0.25 MFLOP/B`), plus a pure `n44b-books32-bdet2` (no FM) ablation to cleanly separate `L = 2` from `L1 FastMem` on `books32`.
3. **Early-Annealed + Decaying Intra-Doc `FastMem` (`--mem-decay`, `reset → 0` by step `4,000`):** Test whether finishing the reset schedule at peak LR with forgetting gates fixes the `doclex32` / `code32` `FastMem` transition, or confirm that global `L2` attention + `EpisodicStore` already dominates single-document `FastMem`.
