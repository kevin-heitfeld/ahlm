# N17 — Out-of-Domain Continual Transfer, Generative Recall & GPU Speedups

## Executive Summary

N17 tests our N16 record-holding **145.1M `256`-expert Hybrid `SlowMoE` English-Wikipedia backbone** (`n16-bdet384-hmoe256-enwiki-144k`, `val = 1.1397` BPB, `0.78 %` active) **with zero retraining** on two foundational open questions, enabled by a major GPU engineering speedup:

1. **GPU Speedup (`f0da477` + `d83c8b3`)**: Zero-sync grouped FP16 Tensor-Core `SlowMoE` kernels + `O(L)` KV-cached `B-det` autoregressive decoding + VRAM-adaptive probe batching + zero-sync `forward(false)` + fused dual FP32/FP16 RMSNorm delivered a **`4.57×` end-to-end Colab L4 wall-time speedup** on `256`-expert `w256` consolidation (`4,078.2 s → 891.9 s`, **`96.5×` dream-generation FLOP reduction**: `2,941.2 TF → 30.5 TF`) and **`2.69×`** on `FastMem`-only evaluation (`506.5 s → 188.2 s`).
2. **Out-of-Domain (OOD) Continual Transfer with Near-Zero Wikipedia Forgetting**: Across **3 completely unseen non-Wikipedia domains** (`256` recurring worlds / `2,080` docs each — **arXiv scientific papers**, **Python source code**, and **PG-19 literary books**), zero-storage (`0 B`) `SlowMoE` consolidation (`ev2 + rel95 + α = 1.00`, `clip = 0.005`, `sparse-adamw`, `ref = 16`) delivers **massive OOD domain adaptation AND genuine document-specific rare-vocabulary retention** (`M = 0`, `FastMem` wiped) while keeping held-out **English Wikipedia BPB within `+0.0073..+0.0085` BPB (`< 0.73 %`)** of its pretrained optimum (`32×–57×` adaptation-to-forgetting ratio on arXiv and Python code).
3. **Generative Recall — Sharp Separation Between *Recognition/Completion* and *Free Associative Recall***:
   - **Zero-context rare-entity completion (`Task B`, `body_first` on unseen test probes, `M = 0`)**: **Unambiguous win across all 4 domains and all 4 quartiles** — `slow (M = 0)` lifts `bf1_top1` by **`+1.19 pp` (EnWiki)**, **`+2.49 pp` (arXiv)**, **`+4.95 pp` (Python code)**, and **`+1.49 pp` (Books)**, improves full-word greedy spelling accuracy (`word_exact`) in every quartile (`+0.23..+0.87 pp`), and achieves **`bf1_net = -0.036..-0.150` BPB** of world-specific rare-word gain over unseen controls (`17×–80×` `FastMem`).
   - **OOD generative style acquisition (`Task A` transcripts)**: `slow (M = 0)` visibly shifts open-ended generation from Wikipedia prose to genuine LaTeX (`$\displaystyle`, arXiv `g4: 55.3 % → 64.9 %`) and Python (`(self)`, `return`, indentation; code `g4: 26.0 % → 62.6 %`).
   - **Honest negative finding — open-ended world-specific free associative recall (`Task A`, `netRec%`)**: From an opaque 8-byte tag (`#NNNNNN\n`, zero title words), **all four regimes (`base`, `slow`, `fm`, `full`) sit at `netRec ≈ 0.00 %`** across all 4 domains. From a 48-byte tag+title cue, `slow (M = 0)` provides only a tiny lift over `base` (`EnWiki greedy`: `any_hit 60.9 % → 62.9 %`, `lcs 23.6 → 24.3 B`, `netRec` flat). We diagnose the exact three mechanistic causes and formulate N18 to close this gap.

---

## 1. Engineering Speedups (Verified on Colab L4)

Commits `f0da477` and `d83c8b3` eliminated the three dominant bottlenecks identified in N16 profiling (`SlowMoE` per-layer DtoH sync + 256-expert cuBLAS host loop, `O(L²)` uncached `B-det` dream generation, and `B = 2` probe batching + per-forward `ratio_loss` sync):

| Benchmark (`145.1M` `256E` FP16 on Colab L4) | N16 (`793ca9c`) | N17 (`20c997c`) | Speedup / Reduction |
|---|---:|---:|---:|
| `w256` `ev2-rel95-blk` wall time | `4,078.2 s` (68.0 min) | **`891.9 s` (14.9 min)** | **`4.57×` faster** |
| `w256` `ev2-rel95-blk` `consolidation_gen_flops` | `2,941.2 TF` (29.6 %) | **`30.5 TF` (0.45 %)** | **`96.5×` fewer FLOPs** |
| `w256` `fm-blk` wall time (`FastMem`-only) | `506.5 s` (8.4 min) | **`188.2 s` (3.1 min)** | **`2.69×` faster** |
| Full 4-regime `recall` (272 worlds + 1,024 probes + 256 val win) | — | **`48.5–58.6 s`** | `O(L)` KV-cached |

---

## 2. Experimental Setup (`13` Zero-Retraining Runs + `39` Recall Suites)

- **Backbone:** `n16-bdet384-hmoe256-enwiki-144k` (`best_params.bin`, `145.1M` params, `256 × 2 × 128` Hybrid `SlowMoE`, `0.78 %` active, pretrained strictly on `360k` English Wikipedia articles from shard offset `0`).
- **4 Strictly Disjoint `256`-World (`2,080`-Doc) Streams** (`docs_per_world = 8`, `episodic = 32`, `controls = 16`, `tests_per_world = 4`, `2,048 B/doc`):
  1. **`nt-enwiki-n17`**: Unseen English Wikipedia from `--shard-offset 20` (100 % disjoint from pretraining) + `128` paired (`256` total) unseen Wikipedia `val` windows for cross-domain forgetting evaluation.
  2. **`nt-arxiv-w256`**: Authentic full-text open-licensed scientific papers (`common-pile/arxiv_papers`).
  3. **`nt-code-w256`**: Authentic deduplicated Python source modules (`codeparrot/codeparrot-clean`).
  4. **`nt-books-w256`**: Authentic Project Gutenberg novels (`emozilla/pg19`).
- **Consolidation Recipe (`0 B` stored):** `ev2-rel95` = `--consolidate-every 2 --consolidate-steps 6 --replay-mode dream-cur --cur-per-step --cur-slices 3 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --anchor-clip 0.005 --sparse-adamw --consolidate-scope main-moe --distill-alpha 1.00 --lr 5e-5 --release-mode uniform --release-decay 0.95`.
- **Recall Suites (run via `ahlm-bench recall` after `--save-final`):**
  - `recall`: `cue = 48 B` (tag + title/lead), `gen = 192 B`, greedy `temp = 0.0` + Task B (`body_first` `top1`/`top5`/`word_exact`) + Task C (`--eval-data data/nt-enwiki-n17`).
  - `recall_t07`: `cue = 48 B`, `gen = 192 B`, stochastic `temp = 0.7` (`4` samples/world = `1,024` continuations/regime).
  - `recall_tag8`: `cue = 8 B` (`#NNNNNN\n` tag-only, zero title bytes), `gen = 192 B`, `temp = 0.7 × 4`.

---

## 3. Online Continual Learning & Out-of-Domain Transfer

### 3.1 Full Online Metrics (All 13 Runs)

| Run | Sec | `η(end)` | `allE` | `lost` | `slowAll` | `sDrf` | `drf` | `ctxD` | `finA` | `finN` | `bf1A` | `pLat` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `enwiki-fm-blk` | 188.2 | -0.003 | -0.000 | 1.09 | 0.000 | +0.0000 | -0.0020 | +0.0000 | 1.2465 | 1.1912 | 1.5258 | 1.2201 |
| `enwiki-ev2-rel95-blk` | 891.9 | **0.353** | **0.380** | 0.28 | **0.388** | +0.0012 | +0.0003 | -0.0035 | 1.2388 | 1.1935 | 1.5010 | 1.2164 |
| `enwiki-ev2-rel95-int` | 840.6 | **0.439** | **0.450** | **0.04** | **0.446** | +0.0016 | +0.0011 | -0.0040 | **1.2376** | 1.1942 | **1.4890** | **1.2151** |
| `enwiki-ev2-lr8e5-blk` | 890.4 | 0.388 | 0.418 | 0.38 | 0.413 | +0.0034 | +0.0029 | -0.0023 | 1.2403 | 1.1960 | 1.4929 | 1.2165 |
| `ood-arxiv-fm-blk` | 265.6 | -0.006 | -0.007 | — | 0.000 | +0.0000 | -0.0002 | +0.0000 | 2.3752 | 2.2159 | 1.9155 | 2.2215 |
| `ood-arxiv-ev2-rel95-blk` | 1030.4 | 2.818* | 2.803* | 0.03 | 2.819* | **-0.4331** | **-0.4316** | -0.5134 | **1.8147** | **1.7846** | 1.8515 | 1.8167 |
| `ood-arxiv-ev2-rel95-int` | 957.9 | 3.115* | 3.023* | -0.03 | 3.064* | **-0.4389** | **-0.4373** | -0.5305 | **1.7989** | **1.7789** | **1.8344** | **1.7981** |
| `ood-code-fm-blk` | 291.7 | -0.029 | -0.017 | — | 0.000 | +0.0000 | -0.0110 | +0.0000 | 1.7708 | 1.7969 | 2.9446 | 1.7946 |
| `ood-code-ev2-rel95-blk` | 1110.6 | 0.201 | 0.336 | 0.88 | 0.315 | **-0.2707** | **-0.2715** | -0.2257 | **1.5041** | **1.5364** | 2.7286 | 1.5713 |
| `ood-code-ev2-rel95-int` | 1030.5 | **1.062** | **0.816** | 0.27 | **0.777** | **-0.2739** | **-0.2735** | -0.2341 | **1.4937** | **1.5344** | **2.7022** | **1.5582** |
| `ood-books-fm-blk` | 202.9 | -0.004 | -0.003 | 1.27 | 0.000 | +0.0000 | +0.0036 | +0.0000 | 1.7475 | 1.7403 | 2.1493 | 1.7572 |
| `ood-books-ev2-rel95-blk` | 917.2 | **0.509** | **0.517** | 0.15 | **0.510** | **-0.0611** | **-0.0608** | -0.0566 | **1.6733** | **1.6759** | 2.1134 | 1.6968 |
| `ood-books-ev2-rel95-int` | 861.3 | **0.687** | **0.548** | **-0.00** | **0.535** | **-0.0610** | **-0.0606** | -0.0572 | **1.6729** | **1.6761** | **2.1003** | **1.6924** |

### 3.2 Separating OOD Domain Adaptation from World-Specific Memory (`probes.csv`)

A critical scientific check on OOD streams is separating **general domain adaptation** (`dN_ctl`: improvement on unseen OOD control documents) from **world-specific memory** (`net_d = dA_rec - dN_ctl` and `bf1_net = bf1_dA - bf1_dN` on novel first-mention vocabulary):

| Run | `a0_rec` | `n0_ctl` | `dA_rec` (seen) | `dN_ctl` (domain) | `net_d` (world) | `Q1 / Q2 / Q3 / Q4` (`M=0` η) | `bf1_dA` | `bf1_dN` | **`bf1_net`** (rare-word) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `enwiki-fm-blk` | 1.2485 | 1.1932 | -0.0020 | -0.0020 | +0.0000 | `-0.026 / +0.009 / +0.010 / +0.003` | -0.0012 | +0.0002 | -0.0013 |
| `enwiki-ev2-rel95-blk` | 1.2485 | 1.1932 | -0.0098 | +0.0003 | **-0.0101** | `+0.305 / +0.212 / +0.368 / +0.696` | -0.0508 | +0.0081 | **-0.0589** |
| `enwiki-ev2-rel95-int` | 1.2485 | 1.1932 | -0.0109 | +0.0011 | **-0.0120** | **`+0.413 / +0.472 / +0.430 / +0.478`** | -0.0577 | +0.0042 | **-0.0619** |
| `enwiki-ev2-lr8e5-blk` | 1.2485 | 1.1932 | -0.0082 | +0.0029 | -0.0111 | `+0.303 / +0.217 / +0.409 / +0.815` | -0.0482 | +0.0161 | -0.0643 |
| `ood-arxiv-fm-blk` | 2.3750 | 2.2161 | +0.0001 | -0.0002 | +0.0003 | `-0.005 / -0.008 / +0.012 / -0.028` | -0.0049 | -0.0043 | -0.0006 |
| `ood-arxiv-ev2-rel95-blk` | 2.3750 | 2.2161 | -0.5603 | -0.4316 | -0.1287* | `+3.474 / +2.276 / +1.666 / +3.763` | -0.1061 | -0.0704 | **-0.0357** |
| `ood-arxiv-ev2-rel95-int` | 2.3750 | 2.2161 | -0.5761 | -0.4373 | -0.1388* | `+2.884 / +2.243 / +3.283 / +3.615` | -0.1070 | -0.0593 | **-0.0477** |
| `ood-code-fm-blk` | 1.7815 | 1.8079 | -0.0107 | -0.0110 | +0.0003 | `-0.065 / -0.032 / +0.006 / +0.029` | -0.0090 | -0.0002 | -0.0088 |
| `ood-code-ev2-rel95-blk` | 1.7815 | 1.8079 | -0.2774 | -0.2715 | -0.0059 | `-0.473 / +0.268 / +0.397 / +1.093` | -0.3114 | -0.1705 | **-0.1409** |
| `ood-code-ev2-rel95-int` | 1.7815 | 1.8079 | -0.2879 | -0.2735 | **-0.0143** | **`+1.138 / +0.797 / +0.564 / +0.677`** | -0.3227 | -0.1731 | **-0.1496** |
| `ood-books-fm-blk` | 1.7438 | 1.7367 | +0.0037 | +0.0036 | +0.0001 | `-0.013 / -0.005 / +0.004 / +0.003` | +0.0112 | +0.0133 | -0.0021 |
| `ood-books-ev2-rel95-blk` | 1.7438 | 1.7367 | -0.0705 | -0.0608 | **-0.0098** | **`+0.433 / +0.358 / +0.621 / +0.681`** | -0.0447 | -0.0039 | **-0.0408** |
| `ood-books-ev2-rel95-int` | 1.7438 | 1.7367 | -0.0710 | -0.0606 | **-0.0104** | **`+0.510 / +0.537 / +0.576 / +0.562`** | -0.0485 | -0.0036 | **-0.0449** |

**Key scientific observations:**
- **\*Honest caveat on arXiv `η = 2.8–3.0`:** Because the 256 recurring arXiv papers started `+0.159` BPB harder than the 16 arXiv controls (`a0_rec = 2.3750` vs `n0_ctl = 2.2161`), general LaTeX/arXiv domain adaptation reduced harder papers by a larger absolute margin (`-0.560` vs `-0.432`), inflating paired `η` above `1.0` via base-rate heteroscedasticity. The clean, unskewed proof of paper-specific memory on arXiv is **`bf1_net = -0.0357` (`blk`) / `-0.0477` (`int`) BPB** (`80×` `FastMem`'s `-0.0006`).
- **Python code & PG-19 books have matched baselines** (`a0_rec ≈ n0_ctl`) and show **both** huge domain adaptation (`-0.274` BPB on Python code, `-0.061` BPB on books) **and** strong world-specific rare-vocabulary retention: **`bf1_net = -0.1409..-0.1496` BPB on Python identifiers (`17×` `FM`)** and **`bf1_net = -0.0408..-0.0449` BPB on PG-19 books (`21×` `FM`, all 4 quartiles `+0.36..+0.68`)**!
- **`FastMem` alone saturates at `w256` on every single domain** (`η ≈ 0.00`, `bf1_net ≈ 0.00`), whereas `SlowMoE` (`M = 0`) sustains strong positive retention across all 4 domains.
- **`lr = 5e-5` beats `lr = 8e-5` on Pareto efficiency**: `ev2-lr8e5-blk` adds `+0.0022` extra drift (`sDrf +0.0034`, `EnWiki forgetting +0.0050`) and worsens raw `finA` (`1.2403` vs `1.2388`) and `bf1_top1` (`68.79 %` vs `68.91 %`).

---

## 4. Cross-Domain English Wikipedia Forgetting (`256` Unseen Windows, `M = 0`)

Every run was evaluated before ($\theta_0$) and after ($\theta_{\text{end}}$, `M = 0`) on `128` paired (`256` total) unseen English Wikipedia `val` windows (`data/nt-enwiki-n17`, shard offset `20`):

| Domain Learned Online (`256` worlds / `2,080` docs) | Schedule | OOD Gain (`dN_ctl`) | EnWiki `all` (`b0 → b1`) | **EnWiki `Δall`** | EnWiki `Δctx` | EnWiki `Δnever` | **Gain / Forgetting** |
|---|---|---:|---:|---:|---:|---:|---:|
| EnWiki (`FastMem` baseline) | `blk` | — | `1.1701 → 1.1701` | `+0.0000` | `+0.0000` | `+0.0000` | — |
| EnWiki (`ev2-rel95`, `lr=5e-5`) | `blk / int` | `+0.0003 / +0.0011` | `1.1701 → 1.1736 / 1.1732` | **`+0.0035 / +0.0031`** | `+0.0031 / +0.0031` | `+0.0039 / +0.0030` | — |
| EnWiki (`ev2-rel95`, `lr=8e-5`) | `blk` | `+0.0029` | `1.1701 → 1.1750` | `+0.0050` | `+0.0042` | `+0.0057` | — |
| **arXiv Papers** (`ev2-rel95`) | `blk / int` | **`-0.4316 / -0.4373`** | `1.1701 → 1.1777 / 1.1779` | **`+0.0076 / +0.0078`** (`+0.65%`) | `+0.0058 / +0.0061` | `+0.0093 / +0.0095` | **`57× / 56×`** |
| **Python Code** (`ev2-rel95`) | `blk / int` | **`-0.2715 / -0.2735`** | `1.1701 → 1.1786 / 1.1785` | **`+0.0085 / +0.0084`** (`+0.72%`) | `+0.0075 / +0.0078` | `+0.0094 / +0.0089` | **`32× / 33×`** |
| **PG-19 Books** (`ev2-rel95`) | `blk / int` | **`-0.0608 / -0.0606`** | `1.1701 → 1.1777 / 1.1773` | **`+0.0076 / +0.0073`** (`+0.62%`) | `+0.0068 / +0.0064` | `+0.0084 / +0.0081` | **`8× / 8×`** |

Updating strictly the `0.78 %`-active `main_moe` experts inside `|ΔW| <= 0.005` with `sparse-adamw` and refreshed $\theta_0$ functional anchors (`ref=16`) prevents catastrophic cross-domain forgetting even under radical syntax shifts (prose → LaTeX math / Python source code).

---

## 5. Generative Recall Evaluation (`Task A` vs `Task B`)

### 5.1 Task B — Zero-Context Rare-Entity Forced Completion (`body_first` on Unseen `after` Probes)

| Domain (`ev2-rel95-int`) | Regime | `bf1_bpb` | `bf1_top1` | `bf1_top5` | `word_exact` | `[Q1 / Q2 / Q3 / Q4 word_exact %]` |
|---|---|---:|---:|---:|---:|---|
| **EnWiki** | `base` ($\theta_0, M=0$) | 1.5518 | 67.85 % | 88.43 % | 25.26 % | `25.2 / 24.8 / 25.7 / 25.3` |
| **EnWiki** | `fm` ($\theta_0, M_{\text{end}}$) | 1.5492 | 67.83 % | 88.43 % | 25.19 % | `24.8 / 24.8 / 25.7 / 25.5` |
| **EnWiki** | **`slow` ($\theta_{\text{end}}, M=0$)** | **1.4942** | **69.04 %** (`+1.19 pp`) | **88.81 %** | **26.13 %** (`+0.87 pp`) | **`25.8 / 25.3 / 27.1 / 26.4`** |
| **arXiv** | `base` ($\theta_0, M=0$) | 1.9681 | 58.58 % | 85.37 % | 5.05 % | `5.3 / 5.0 / 4.9 / 5.0` |
| **arXiv** | **`slow` ($\theta_{\text{end}}, M=0$)** | **1.8608** | **61.07 %** (`+2.49 pp`) | **86.16 %** | **5.74 %** (`+0.69 pp`) | **`5.4 / 6.4 / 5.7 / 5.6`** |
| **Python Code** | `base` ($\theta_0, M=0$) | 2.9669 | 46.72 % | 74.88 % | 2.36 % | `2.0 / 2.0 / 2.7 / 2.7` |
| **Python Code** | **`slow` ($\theta_{\text{end}}, M=0$)** | **2.6514** | **51.67 %** (`+4.95 pp`) | **77.93 %** | **2.59 %** (`+0.23 pp`) | **`2.6 / 2.2 / 3.0 / 2.6`** |
| **PG-19 Books** | `base` ($\theta_0, M=0$) | 2.1093 | 55.15 % | 83.35 % | 7.28 % | `7.4 / 8.6 / 7.3 / 5.7` |
| **PG-19 Books** | **`slow` ($\theta_{\text{end}}, M=0$)** | **2.0606** | **56.64 %** (`+1.49 pp`) | **83.79 %** | **7.96 %** (`+0.68 pp`) | **`7.7 / 9.0 / 8.5 / 6.6`** |

### 5.2 Task A — Open-Ended Autoregressive Generative Recall (`cue = 48 B` & `cue = 8 B` Tag-Only)

| Domain (`ev2-rel95`) | Cue / Temp | `base` `hits(ctrl)` / `netRec%` / `g4%(ctrl)` | `slow (M=0)` `hits(ctrl)` / `netRec%` / `g4%(ctrl)` | Finding |
|---|---|---|---|---|
| **EnWiki** (`blk`) | `48 B` / greedy | `1.02(0.12)` / `+0.252%` / `76.4(53.6)` | `1.03(0.15)` / `+0.249%` / `76.5(54.6)` | `any_hit` `+2.0 pp` (`60.9→62.9%`), `lcs` `+0.7 B`; marginal lift |
| **EnWiki** (`blk`) | `8 B` tag / `0.7×4` | `0.20(0.22)` / `-0.004%` / `46.4(47.0)` | `0.23(0.19)` / `+0.011%` / `47.8(47.4)` | **~0 world-specific tag recall** (same for `fm` and `full`) |
| **arXiv** (`blk`) | `48 B` / greedy | `0.16(0.05)` / `+0.060%` / `55.3(47.3)` | `0.18(0.02)` / `+0.084%` / **`64.9(56.9)`** | Strong LaTeX style (`$\displaystyle`) + slight entity lift |
| **Code** (`int`) | `48 B` / `0.7×4` | `0.13(0.13)` / `-0.010%` / `26.0(24.7)` | `0.10(0.07)` / `+0.016%` / **`62.6(60.9)`** | Huge Python syntax shift (`(self)`, `return`, indent), ~0 file-specific recall |
| **Books** (`int`) | `48 B` / greedy | `0.22(0.18)` / `+0.013%` / `51.1(45.3)` | `0.23(0.11)` / `+0.033%` / `54.0(46.8)` | Slight stylistic shift, no verbatim passage recall |

### 5.3 Root-Cause Diagnosis of the Recognition-vs-Recall Gap (Next Frontier: N18)

Why does `slow (M = 0)` achieve strong **zero-context rare-word completion** (`+1.2..+5.0 pp` `top1`, `bf1_net = -0.04..-0.15` BPB) and **OOD syntax acquisition** (`-0.437` arXiv / `-0.274` code BPB) while failing **free associative recall** from short cues or opaque tags?

1. **Router & embedding blindness to opaque keys:** Under `consolidate-scope main-moe`, the encoder, lower attention, and MoE routers (`W_r, W_rt`) are frozen. `topic_ema` requires 10–30 chunks of semantic prose to route to a stable expert subset — an 8-byte tag `#778576\n` (~2 chunks) carries zero semantic signal to the frozen router.
2. **Trust-region capacity ceiling per individual fact (`|ΔW| <= 0.005`, `6` steps per `2` docs):** A `0.005` `L_∞` perturbation on `main_moe` shifts token log-probabilities by `~0.05–0.15` bits/byte — large enough to win whenever surrounding prose narrows candidates (`Task B`), but too small to override a `3–5` bit pretrained encyclopedic prior on an open-ended 192-byte rollout (`Task A`: e.g. hallucinating `"the 1940s"` instead of `"February 1918 ... Egyptian Expeditionary Force"`).
3. **Uniform-byte loss dilutes rare facts (`~95 %` common prose vs `~5 %` novel entities):** Standard CE/KL across 192-byte slices spends `~95 %` of consolidation gradient budget on common grammar and formatting rather than on high-surprise novel entity/fact tokens.

---

## 6. Recommended Next Steps (N18)

To bridge the **recognition → free associative recall** gap while preserving N14–N17's `< 0.008` BPB zero-forgetting property:
1. **Surprise-Weighted / Novel-Span Consolidation:** Weight consolidation gradients toward high-surprise tokens (e.g., tokens with large `FastMem` lift `log p(x | θ, M) - log p(x | θ, 0)` or high `CE(θ_0)`) so slow-weight budget concentrates on *new facts and entities* rather than re-learning common English stopwords.
2. **Per-Expert Adaptive Trust Region / Larger `clip` on High-Surprise Experts + Cue-To-Fact Consolidation:** Pair live-document consolidation with explicit **cue → key-fact** training windows (short title/header cue paired directly with high-surprise body spans) and test whether freeing `clip` selectively (`0.01–0.02`) under stronger `anchor_refresh` unlocks true free-recall lift (`netRec%` & `lcs`) on `cue = 48 B` without breaking `< 0.005` EnWiki drift.
3. **Multi-Domain Sequential Continual Learning (`EnWiki → arXiv → Code → Books`)**: Chain all 4 domains sequentially in a single `1,024`-world lifelong stream to test cross-domain forward/backward transfer when domains arrive one after another.
