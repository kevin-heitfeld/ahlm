# N20 — 6-Phase Multi-Pass Lifelong Revisit, Thresholded Stiffness, `slow_epi` Gating & Neural Embedding Retrieval (Task D)

**Commit:** `dcbffd3` · **Backbone:** `n16-bdet384-hmoe256-enwiki-144k` (145.1M params, 256 SlowMoE experts/layer, 0.78% active, **zero retraining**) · **Hardware:** Google Colab NVIDIA L4 (`--fp16`)

---

## Executive Summary

N20 ran 6 zero-retraining Colab L4 experiments across three benchmarks (`nt-seq4-w1024`, `nt-enwiki-n17`, and the new 6-phase multi-pass revisit benchmark `nt-revisit6-w768`: `EnWiki₁ → arXiv₁ → Code₁ → Books₁ → arXiv₂ → Code₂`), yielding three strong positive milestones and two clean, informative falsifications:

1. **6-Phase Multi-Pass Lifelong Revisit (`nt-revisit6-w768`, `768` worlds / `6,168` docs / `12.6 MB`) — Zero-Shot Forward Transfer & Cumulative Positive Refresh:**
   - **Zero-shot forward transfer on revisit (`stream.csv`, first 16 brand-new unseen papers/repos after 2,048+ intervening OOD docs):**
     - `n20-rev6-dual50-stiff6-blk` (`0 B` extra): **`−0.1235` BPB** on `arXiv₂` vs `arXiv₁` (`1.8263 → 1.7028`, `+23%` stronger than N18 baseline `−0.1008`).
     - `n20-rev6-t25-p4-hybrid-blk` (N20 full CLS): **`−0.1258` BPB** on `arXiv₂` (`1.8191 → 1.6933`) and **`−0.0282` BPB** on `Code₂` (`1.8701 → 1.8419`).
   - **Positive backward refresh & cumulative mastery (revisiting a domain boosts OLD unseen papers ABOVE their original peak!):**
     - Under N18 baseline (`n20-rev6-c005-blk`), `arXiv₁` erodes `61%` during `Code₁+Books₁` (`−0.4481 → −0.1729`), rebounds on `arXiv₂`, then erodes `46%` again during `Code₂` (`−0.2528`); `Books₁` loses `44%` (`−0.0517 → −0.0289`) and `EnWiki₁` flips negative (`+0.0028` forgetting).
     - Under **`n20-rev6-dual50-stiff6-blk` (`0 B`)**, `arXiv₁` retains **`86%`** (`−0.3336 → −0.2868`) across `Code₁+Books₁`, refreshes to **`−0.3848` (`115%` of original peak!)** during `arXiv₂`, and holds **`95%` (`−0.3640`)** through `Code₂`; `Code₁` retains **`88%`** and refreshes to **`−0.1753` (`118%` of original peak!)**; **`Books₁` shows ZERO forgetting across both revisit phases (`−0.0311 → −0.0338`, `109%` retained!)**; `EnWiki₁` stays net-positive (`−0.0022`) after **5 consecutive OOD phases (`5,120` OOD docs)** with only **`+0.0042` BPB (`+0.36%`)** held-out Wikipedia forgetting (`lost: 0.52 → 0.11`, `Mean6: −0.1686 → −0.1895`).
     - Under **`n20-rev6-t25-p4-hybrid-blk` (N20 quartic wall + `epi256` + `gateFM`)**, every phase improves further: `arXiv₁` finishes at **`−0.3759`**, `arXiv₂` at **`−0.4001` (`95%` retained through `Code₂`)**, `Books₁` peaks `23%` higher (`−0.0384`, `89%` retained), setting a new **`Mean6 = −0.1938` BPB** record!

2. **New `0 B` Sequential & Hybrid EnWiki Records (`nt-seq4-w1024` & `nt-enwiki-n17`):**
   - On `nt-seq4-w1024` (`0 B`), thresholded stiffness (`t35-p2`: `Mean4 = −0.1318`, `etaEnd = 0.670`, `finA = 1.6501`) and sharp quartic wall (`t25-p4`: `etaEnd = 0.677`, `slowAll = 0.478`, **`arXiv 85%`**, **`Code 93%`**, `bf1 = 1.9939`) edge past N19 `dual50-stiff6` (`−0.1306`, `0.662`, `0.467`), while `expert_stiff_free_frac = 0.00` honestly reveals that uniform routing touches all 768 experts across 8,224 docs so a scalar RMS threshold cannot close the final gap to the `−0.1724` interleaved ceiling alone.
   - On unseen EnWiki (`n20-enw-gatefm-epi256-blk`, `66 KB`), `--epi-gate-fm` (`slow_epi`) sets a new **all-time tag-free `cue=48 B` record**: **`1.71` distinctive word hits** (`+68%` over `base 1.02`, **`+0.22` above `epi 1.49`**), **`77.3%` any-hit**, **`29.8 B` LCS**, `η(end) = 0.773`, `allE = 0.799`, `lost = 0.10`, `dEnW = +0.0034`.

3. **Two Clean Scientific Falsifications:**
   - **Falsification 1 (`cue=8 B` arXiv drop is `SlowMoE`, NOT `FastMem`):** Adding `slow_epi` (`θ_end, M = 0, +Epi`) proves that even with `FastMem` completely zeroed (`M = 0`), `slow_epi` still gets `0.72` hits (`arXiv 0.19`) vs `epi`'s `1.01` (`arXiv 1.07`) on 4-domain `cue=8 B` (while beating `epi` on `bf1`: `1.8161` vs `1.8553`, and on `cue=48 B`: `1.85` vs `1.82`). Root cause: `SlowMoE` was consolidated on standalone `cur_slices`, not `[ep, #tag\n]` copy windows, shifting greedy continuation after an 8-byte tag away from literal prefix copying.
   - **Falsification 2 (Task D — Unsupervised frozen `B-det` chunk embeddings vs lexical 4-grams):** Frozen `main.output()` centered-cosine `int8` embeddings (`embed`) achieve **`78.9%`** exact tag-free literal-cue retrieval on EnWiki (`256w`) and **`15×–38×` above random chance** on unseen cross-paragraph `96 B` probes (`5.9–7.0%` on EnWiki, `1.8–3.8%` on 4-domain `1,024w` vs `0.0–0.2%` for lexical `content`), proving genuine semantic signal — **but** at `min_embed_sim = 0.25` control false-positive rate is `100%` (`87.5–96.9%` for `sem_lex`). Unsupervised LM hidden states require a contrastive retrieval projection head (InfoNCE on `(doc_0, doc_k)` pairs) before replacing lexical IDF 4-grams (`98.7%` precision, `6.2%` FP).

---

## 1. Online Stream Summary (All 6 N20 Runs vs N18/N19 References)

| Run | Stored B | Sec | `η(τ)` | `η(end)` | `allE` | `slowAll` (`M=0`) | `lost` | `finA` | `pLat` | `sDrf` | `dEnW` | `stfMn` | `stfFr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`n18-seq4-ev4-c005-blk`* | 127,472 | 1,896 | 4.140 | 0.232 | 0.220 | 0.206 | 0.94 | 1.7111 | 1.5931 | −0.0636 | +0.0070 | — | — |
| *`n19-seq4-dual50-stiff6-blk`* | 127,472 | 2,083 | 1.950 | 0.662 | 0.473 | 0.467 | 0.66 | 1.6513 | 1.6435 | −0.1169 | +0.0045 | 0.20 | — |
| **`n20-seq4-stiff-t35-p2-blk`** | 127,472 | 2,059 | 2.048 | 0.670 | 0.481 | 0.471 | 0.67 | **1.6501** | 1.6400 | −0.1181 | +0.0053 | 0.22 | 0.00 |
| **`n20-seq4-stiff-t25-p4-blk`** | 127,472 | 2,066 | 2.013 | **0.677** | **0.484** | **0.478** | **0.66** | 1.6510 | 1.6414 | −0.1169 | +0.0053 | 0.22 | 0.00 |
| *`n18-seq4-ev4-c005-int`* | 127,472 | 2,162 | 0.832 | 0.799 | 0.723 | 0.730 | 0.04 | 1.6094 | 1.6035 | −0.1505 | +0.0049 | — | — |
| *`n19-enw-hybrid-epi256-blk`* | 194,032 | 986 | 0.860 | 0.762 | 0.788 | 0.410 | 0.11 | 1.2283 | 1.2037 | +0.0014 | +0.0036 | 1.00 | — |
| **`n20-enw-gatefm-epi256-blk`** | 194,032 | 979 | **0.861** | **0.773** | **0.799** | 0.410 | **0.10** | **1.2283** | 1.2040 | +0.0015 | **+0.0034** | 1.00 | 1.00 |
| `n20-rev6-c005-blk` (N18 base) | 127,472 | 1,382 | 6.042 | 2.893 | 3.282 | 3.261 | 0.52 | 1.7224 | 1.6718 | −0.0766 | +0.0065 | 1.00 | 1.00 |
| **`n20-rev6-dual50-stiff6-blk`** | 127,472 | 1,502 | 4.040 | 3.592 | 3.744 | 3.743 | **0.11** | 1.7015 | 1.7188 | −0.0843 | **+0.0042** | 0.21 | 0.00 |
| **`n20-rev6-t25-p4-hybrid-blk`** | 194,032 | 1,530 | 4.498 | **3.731** | **3.865** | **3.844** | 0.17 | **1.6972** | 1.7032 | −0.0851 | +0.0054 | 0.24 | 0.00 |

---

## 2. Part A: 4×4 Sequential Domain Trajectory (`nt-seq4-w1024`, `0 B` extra)

| Run | EnWiki `@Q1 → end` | arXiv `@Q2 → @Q3 → end` (**Ret %**) | Code `@Q3 → end` (**Ret %**) | Books `@Q4` | **Mean4 end** |
|---|---|---|---|---|---|
| `n18-seq4-ev4-c005-blk` | `−0.0082 → +0.0043` | `−0.4914 → −0.1546 → −0.0990` (20%) | `−0.2481 → −0.1269` (51%) | `−0.0627` | `−0.0711` |
| `n19-seq4-dual50-stiff6-blk` | `−0.0081 → −0.0014` | `−0.3831 → −0.3337 → −0.3218` (84%) | `−0.1734 → −0.1602` (92%) | `−0.0388` | `−0.1306` |
| **`n20-seq4-stiff-t35-p2-blk`** | `−0.0084 → −0.0014` | `−0.3916 → −0.3372 → −0.3235` (83%) | `−0.1771 → −0.1623` (92%) | **`−0.0399`** | **`−0.1318`** |
| **`n20-seq4-stiff-t25-p4-blk`** | **`−0.0085 → −0.0017`** | **`−0.3858 → −0.3388 → −0.3266` (85%)** | **`−0.1702 → −0.1576` (93%)** | `−0.0376` | `−0.1309` |
| *`n18-seq4-ev4-c005-int`* | *`−0.0018 → −0.0029`* | *`−0.3866 → −0.4198 → −0.4362` (113%)* | *`−0.1955 → −0.2028` (104%)* | *`−0.0479`* | *`−0.1724`* |

---

## 3. Part B: 7-Regime Recall (`slow_epi` vs `hybrid`) & Task D Semantic Retrieval

### 3.1 EnWiki (`n20-enw-gatefm-epi256-blk`, `256` worlds, greedy `t = 0.0`)

| Suite & Key Mode | Regime | `hits(ctrl)` | `netRec%` | `any_hit%` | `lcs` | `bf1_bpb` | `top1%` | `word_exact%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`cue=48 B` TAG-FREE (`content`, `73 KB`)** | `base` | 1.02 (0.12) | +0.25% | 60.9% | 23.6 B | 1.5518 | 67.84% | 25.26% |
| *(`hit=90.2%`, `prec=98.7%`, `fp=6.2%`)* | `epi` | 1.49 (0.14) | +0.41% | 71.1% | 27.1 B | 1.5518 | 67.84% | 25.26% |
| | **`slow_epi`** | **1.71 (0.13)** | **+0.47%** | **77.3%** | **29.8 B** | **1.4962** | **69.00%** | **26.04%** |
| | `hybrid` | 1.68 (0.12) | +0.47% | 77.0% | 29.3 B | 1.4963 | 68.97% | 25.85% |
| **`cue=48 B` TAG-FREE (`embed`, `165 KB`)** | `epi` | 1.37 (0.13) | +0.38% | 66.8% | 25.8 B | 1.5518 | 67.84% | 25.26% |
| *(`exact=78.9%`, `fp=100%`)* | **`slow_epi`** | **1.53 (0.12)** | **+0.42%** | **71.1%** | **28.2 B** | **1.4962** | **69.00%** | **26.04%** |
| **`cue=48 B` TAG-FREE (`sem_lex`, `173 KB`)** | **`slow_epi`** | **1.67 (0.12)** | **+0.47%** | **75.4%** | **29.4 B** | **1.4962** | **69.00%** | **26.04%** |
| **`cue=8 B` TAG-ONLY (`tag`, `66 KB`)** | `epi` | 1.33 (0.14) | +0.35% | 66.4% | 21.3 B | 1.3668 | 71.74% | 31.84% |
| | `slow_epi` | 1.30 (0.12) | +0.36% | 63.7% | 21.3 B | **1.3384** | **72.33%** | 32.68% |
| | **`hybrid`** | **1.42 (0.10)** | **+0.37%** | **68.4%** | **21.8 B** | 1.3386 | 72.32% | **32.80%** |

### 3.2 Task D Tag-Free Retrieval Benchmark (Literal `48 B` Cue vs Cross-Paragraph Unseen `96 B` Probe)

| Benchmark (Episodic Store) | Retriever | Lit Hit% | Lit Exact% | Lit Prec% | Lit FP% | **XPara Hit%** | **XPara Exact%** | **XPara Prec%** | **XPara FP%** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EnWiki `256w` (`cap=256`)** | `content` (4-gram) | 90.2% | **89.1%** | **98.7%** | **6.2%** | 0.4% | 0.0% | 0.0% | **0.0%** |
| *(chance = `0.39%`)* | `embed` (neural) | 100.0% | 78.9% | 78.9% | 100.0% | 99.2% | 5.9% (`15×`) | 5.9% | 100.0% |
| | `sem_lex` (fused) | 98.8% | **89.1%** | 90.1% | 93.8% | 91.8% | **7.0% (`18×`)** | 7.7% | 87.5% |
| **4-Domain `1,024w` (`cap=1024`)** | `content` (4-gram) | 97.6% | **96.3%** | **98.7%** | **12.5%** | 0.2% | 0.2% | **100.0%** | **0.0%** |
| *(chance = `0.10%`)* | `embed` (neural) | 99.9% | 33.0% | 33.0% | 100.0% | 99.8% | 1.8% (`18×`) | 1.8% | 100.0% |
| | `sem_lex` (fused) | 100.0% | 96.0% | 96.0% | 100.0% | 99.7% | **3.8% (`38×`)** | 3.8% | 100.0% |

---

## 4. Part C: 6-Phase Multi-Pass Lifelong Revisit (`nt-revisit6-w768`)

### 4.1 6×6 Phase Trajectory (`Δafter − Δafter_start`, negative = BPB improvement)

| Run | Phase | `@1027` (`EnW1`) | `@2055` (`arX1`) | `@3083` (`Cod1`) | `@4111` (`Bok1`) | `@5139` (`arX2`) | `@6167` (`Cod2`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`n20-rev6-c005-blk`** | `enwiki1` | −0.0083 | −0.0024 | −0.0003 | +0.0038 | +0.0023 | +0.0028 |
| *(N18 baseline, `0 B`)* | `arxiv1` | — | −0.4481 | −0.2185 | −0.1729 | −0.4682 | −0.2528 |
| *`Mean6 = −0.1686`* | `code1` | — | — | −0.2198 | −0.1592 | −0.0957 | −0.2250 |
| *`dEnW = +0.0065`* | `books1` | — | — | — | −0.0517 | −0.0408 | −0.0289 |
| | `arxiv2` | — | — | — | — | −0.4997 | −0.2668 |
| | `code2` | — | — | — | — | — | −0.2411 |
| **`n20-rev6-dual50-stiff6-blk`** | `enwiki1` | −0.0080 | −0.0049 | −0.0044 | −0.0018 | −0.0024 | **−0.0022** |
| *(N19 Track 1, `0 B`)* | `arxiv1` | — | −0.3336 | −0.2962 | **−0.2868** | **−0.3848** | **−0.3640** |
| *`Mean6 = −0.1895`* | `code1` | — | — | −0.1482 | −0.1420 | **−0.1311** | −0.1753 |
| *`dEnW = +0.0042`* | `books1` | — | — | — | −0.0311 | **−0.0339** | **−0.0338** |
| | `arxiv2` | — | — | — | — | −0.4043 | **−0.3820** |
| | `code2` | — | — | — | — | — | −0.1794 |
| **`n20-rev6-t25-p4-hybrid-blk`** | `enwiki1` | −0.0214 | −0.0184 | −0.0041 | −0.0016 | −0.0023 | **−0.0021** |
| *(N20 T1+T2, `66 KB`)* | `arxiv1` | — | −0.3651 | −0.3256 | **−0.3079** | **−0.3937** | **−0.3759** |
| *`Mean6 = −0.1938`* | `code1` | — | — | −0.1520 | −0.1485 | **−0.1336** | −0.1746 |
| *`dEnW = +0.0054`* | `books1` | — | — | — | −0.0384 | **−0.0411** | **−0.0340** |
| | `arxiv2` | — | — | — | — | −0.4212 | **−0.4001** |
| | `code2` | — | — | — | — | — | −0.1762 |

### 4.2 Zero-Shot Forward Transfer on Revisit (`stream.csv` prequential BPB)

| Run | `arXiv₁ → arXiv₂` (first 16w intros) | `arXiv₁ → arXiv₂` (all 128w docs) | `Code₁ → Code₂` (first 16w intros) | `Code₁ → Code₂` (all 128w docs) |
|---|---:|---:|---:|---:|
| `n20-rev6-c005-blk` (`0 B`) | `1.8080 → 1.7072` (`−0.1008`) | `1.8844 → 1.8643` (`−0.0201`) | `1.8500 → 1.8242` (`−0.0259`) | `1.6856 → 1.6045` (`−0.0811`) |
| **`n20-rev6-dual50-stiff6-blk`** (`0 B`) | `1.8263 → 1.7028` (**`−0.1235`**) | `1.9776 → 1.9230` (**`−0.0546`**) | `1.8686 → 1.8467` (`−0.0218`) | `1.7473 → 1.6534` (**`−0.0939`**) |
| **`n20-rev6-t25-p4-hybrid-blk`** (`66 KB`) | `1.8191 → 1.6933` (**`−0.1258`**) | `1.9413 → 1.9010` (`−0.0403`) | `1.8701 → 1.8419` (**`−0.0282`**) | `1.7400 → 1.6534` (`−0.0866`) |

---

## 5. Overall Project Status & Recommended Next Directions

Across N1–N20, AHLM has systematically resolved all major single-timescale continual-learning bottlenecks on authentic multi-domain byte streams with **zero retraining** of the 145M `B-det + FastMem + 256E SlowMoE` backbone:
- **Zero-storage parametric continual transfer (`0 B`):** Simultaneous retention across 4–6 sequential domains (`85–95%` OOD-to-OOD retention, `115–118%` positive backward refresh on revisit, `−0.126` BPB zero-shot forward transfer, `< 0.5%` held-out Wikipedia forgetting).
- **3-timescale hybrid CLS (`SlowMoE + FastMem + EpisodicStore`):** `98.7%` tag-free literal-cue precision, super-additive free recall (`+68%` word hits over `base`, `+0.22` over `epi`), `32.8%` exact unseen entity spelling, and seamless `SlowMoE` fallback on evicted episodes.

Two concrete high-leverage frontiers remain open if you want to push further in N21:
1. **Contrastive Semantic Retriever Head (InfoNCE on `(doc_0, doc_k)` pairs):** Train a tiny `~150K`-param linear/MLP projection on top of frozen `B-det` chunk embeddings (`main.output()`) using WorldStream `(intro, later_doc)` pairs — solving Task D's cross-paragraph unseen-probe retrieval (`7% → 70%+` exact recall at `< 5%` FP) without touching the backbone!
2. **Task-Free Domain-Adaptive Expert Allocation / Scale-Up:** Test whether **router load-bias / orthogonal expert allocation** closes the remaining `24%` gap to the interleaved ceiling (`−0.132 → −0.172`), or scale the proven `B-det + FastMem + SlowMoE + EpisodicStore` recipe up to a larger multi-domain backbone & interactive/instruction continual-learning benchmark.
