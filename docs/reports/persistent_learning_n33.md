# Persistent Learning N33 — 4×-Scale Tag-Free Continual QA (`512` SQuAD / `256` Mutable), Boilerplate-Clean `mv_sem` & `AddonMoE` Dream-Loop Forensics

**Date:** 2026-12-22
**Checkpoint:** `n28-bdet512-hmoe256-enwiki-144k` (`339.1M`, `val = 1.1214` BPB) & `n31-n28-qa-sft` (`339.1M` QA-adapted, `val = 0.3037`, `dEnW = +0.0049`)
**Code commits:** `d5df840` (`src/model/addon.zig`, `src/model/online.zig`, `src/model/episodic.zig`, `src/model/recall.zig`, `src/main.zig`, `scripts/build_n31_qa.py`, `colab/jobs-n33-phase1.sh`)
**Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores, 5 runs (~2.2 h total)

---

## 1. Goals & Architectural Changes

N33 executed three targeted directions from [N32](persistent_learning_n32.md):

1. **Direction 1 — Anchor-Row `AddonMoE` Masking Test (`addon.zig`, `online.zig`):**
   - Added `AddonMoE.active_batch_limit` (verified with GPU unit test) to mask `AddonMoE` off on trailing `θ_0`/`self_rem` anchor rows (`b >= bn_rep`) during consolidation while keeping `AddonMoE` off during `self_rem` teacher-logit recording.
   - Tested on `nt-seq10-multi-w1280` (`10` domains / `6` UTF-8 scripts) and `nt-seq4-w1024` (`4` domains) to test whether anchor-row gradients caused N32's `books +0.81` drift.
2. **Direction 2 — Fix Later-Doc Boilerplate DF Freeze + IDF `queryContent` + `--epi-key mv_embed` (`episodic.zig`, `recall.zig`, `main.zig`):**
   - N32 forensics uncovered a subtle bug in `episodic.zig:indexSlotWords(..., is_intro=false)`: skipping words with `word_df > 1` without incrementing `word_df` froze common later-doc words (`"Question"`, `"Answer"`) permanently at `df == 2` on slots 0 & 1, hijacking `100%` of `mv_sem` Task B probes (`1.6%` prec).
   - Fixed `indexSlotWords` to increment true `word_df` on later docs, pruned `df > max_df` words on `Store.save`, excluded high-DF (`> 25%`) boilerplate 4-grams in `queryContent`, and exposed pure neural `--epi-key mv_embed`.
3. **Direction 3 — 4×-Scale Continual SQuAD `val` QA (`512` Worlds) & 2×-Scale Paraphrased Belief Revision (`256` Worlds) (`build_n31_qa.py`):**
   - Scaled unseen SQuAD `val` continual QA from `128 → 512` worlds (`2,048` docs, `--epi-cap 512`) and paraphrased `v1 → v2` QA belief revision from `128 → 256` worlds (`128` mutable + `128` stable, `1,536` docs, `--epi-cap 512`) with strictly causal 100% tag-free Task B evaluation.

---

## 2. Headline Breakthroughs — Boilerplate-Clean `mv_sem` & 4×-Scale Tag-Free Continual QA

### 2.1 Boilerplate DF Fix Head-to-Head (`n33-qa-mutable-clean`, `128` worlds, `dEnW = −0.0006`)

Parametric override margin remained rock-solid at **`+0.9658` BPB** (`v1_stale` `2.002 → 0.838 → 1.774`, `v2_new` `1.974 → 1.762 → 0.809`, `99.6%` stable retention, **`dEnW = −0.0006`**):

| Recall Mode | Tag-Free? | Task A Hit / Prec | Task B Hit / Prec | `slow_epi` Ans BPB | `slow_epi` EM | `epi` / `slow_epi` Override (Stale) |
|---|---|---|---|---:|---:|---|
| `base` (`θ_0`) | — | — | — | `1.9781` | `0.39%` | `0.0% / 0.0%` |
| `recall_tag` (oracle `#tag`) | No | `100% / 100%` | `100% / 100%` | `1.0660` | `40.72%` | `62.5% (0.0%)` / `57.8% (0.0%)` |
| `recall_embed_tfb` (`embed`) | 100% | `56.2% / 94.4%` | **`90.6% / 94.8%`** | **`1.1265`** | **`35.84%`** | `43.8% (0.0%)` / `45.3% (0.0%)` |
| `recall_mvembed_tfb` (`mv_embed`) | 100% | `75.0% / 67.7%` | `60.9% / 61.5%` | `1.3656` | `16.21%` | `43.8% (1.6%)` / `34.4% (1.6%)` |
| **`recall_mvsem_tfb` (`mv_sem`, N33)** | **100%** | **`100% / 100%`** | **`94.5% / 73.6%`** *(N32: `1.6%`)* | **`1.2544`** *(N32: `1.7416`)* | **`28.81%`** *(N32: `1.66%`)* | **`62.5% (0.0%)` / `57.8% (0.0%)`** |

- **Bullseye:** Fixing the later-doc `word_df` freeze raised `mv_sem` Task B precision **`47×` (`1.6% → 73.6%`, `+72.0 pp`)** and `slow_epi` EM **`17.4×` (`1.66% → 28.81%`, `73.9×` base)** while matching oracle `#tag` on Task A (`62.5%` / `57.8%` override, **`0.0%` stale leak**, `97.7 B` LCS).
- **Clean ablation insight (`mv_embed` vs `embed`):** On synthetic mutable dossiers, `mv_embed` alone gets `61.5%` Task B prec vs `embed`'s `94.8%`, explaining why `mv_sem` (which cascades `mv_embed` before `embed`) gets `73.6%` vs `embed`'s `94.8%`. On real SQuAD Wikipedia paragraphs (below), the ordering flips dramatically in favor of `mv_sem`.
- On `seq4` (`1,024` worlds, `taskd_clean_mvsem`), the `word_df` fix also boosted `entity` cross-paragraph precision **`+27.5 pp` (`55.4% → 82.9%` at `3.1%` FP)** and lowered literal `entity` FP `9.4% → 6.2%` (`98.6%` prec).

### 2.2 4×-Scale Unseen SQuAD `val` Continual QA (`n33-qa-eval-w512`, `512` worlds, `2,048` docs, `13.3 min`, `dEnW = +0.0003`)

Scaling `4×` from `128 → 512` unseen SQuAD `val` worlds **improved** parametric answer BPB (`1.3283 → 1.2029`, **`−0.1253` BPB** vs `−0.1130` at `128w`) with **`dEnW = +0.0003`** (`never_delta = −0.0006`):

| Recall Mode (`cap=512`) | Tag-Free? | Task A Hit / Prec | Task B Hit / Prec | `slow_epi` Ans BPB | `slow_epi` EM | `hybrid` Hits / LCS |
|---|---|---|---|---:|---:|---|
| `base` (`θ_0`) | — | — | — | `1.3283` | `8.02%` | `0.94 / 16.0 B` |
| `slow` (`0 B` param only) | — | — | — | `1.2971` | `8.48%` | `1.01 / 16.3 B` |
| `recall_tag` (oracle `#tag`) | No | `100% / 100%` | `100% / 100%` | `1.2030` | `11.61%` | `2.75 / 34.3 B` |
| `recall_embed_tfb` (`embed`) | 100% | `94.3% / 53.6%` | `93.3% / 50.4%` | `1.2661` | `9.51%` | `1.69 / 24.4 B` |
| **`recall_mvsem_tfb` (`mv_sem`)** | **100%** | **`100% / 96.9%`** | **`98.0% / 72.7%`** | **`1.2271`** | **`10.89%`** | **`2.75 / 34.3 B`** |

- At **`512` unseen SQuAD worlds**, `mv_sem` (100% tag-free) decisively beats single-vector `embed` on every metric (**`+22.3 pp` Task B prec `72.7%` vs `50.4%`**, **`+26.2 pp` xpara exact `70.51%` vs `44.34%`**, `mv_embed` `2.6×` lower FP `31.2%` vs `81.2%`), matching oracle `#tag` on Task A (`2.75` hits, `34.26 B` vs `34.27 B` LCS) and recovering **`80%` of the oracle `#tag` `slow_epi` EM gain (`8.02% → 10.89%`)** at `dEnW = +0.0003`!

### 2.3 2×-Scale Paraphrased QA Belief Revision (`n33-qa-mutable-w256`, `128` mut + `128` stable, `1,536` docs, `9.6 min`, `dEnW = +0.0004`)

- **All-Time Record Parametric Override Margin:** **`+1.0022` BPB** (`v1_stale` `2.021 → 0.847 → 1.800`, `v2_new` `1.975 → 1.759 → 0.798`, `stable_after` `1.945 → 0.700 → 0.704` = **`99.7%` stable retention**), **`dEnW = +0.0004`** (`never_delta = −0.0011`).

| Recall Mode (`cap=512`) | Tag-Free? | Task A Hit / Prec | Task B Hit / Prec | `slow_epi` Ans BPB | `slow_epi` EM | `epi` / `slow_epi` Override (Stale) |
|---|---|---|---|---:|---:|---|
| `base` (`θ_0`) | — | — | — | `1.9774` | `0.63%` | `0.0% / 0.0%` |
| `recall_tag` (oracle `#tag`) | No | `100% / 100%` | `100% / 100%` | `1.0683` | `40.19%` | `64.1% (0.0%)` / `44.5% (0.0%)` |
| **`recall_embed_tfb` (`embed`)** | **100%** | `57.4% / 89.8%` | **`92.6% / 89.9%`** | **`1.1523`** | **`34.28%`** | `46.1% (0.0%)` / `33.6% (0.8%)` |
| **`recall_mvsem_tfb` (`mv_sem`)** | **100%** | **`100% / 100%`** | **`96.5% / 74.7%`** | **`1.2427`** | **`30.08%`** | **`64.1% (0.0%)` / `44.5% (0.0%)`** |

---

## 3. Direction 1 — Anchor-Row `AddonMoE` Masking: Clean Falsification & True `seq10` Dream-Loop Root Cause

Masking `AddonMoE` off on anchor rows (`b >= bn_rep`) while leaving it active on the `7` self-dreamed replay rows (`b = 1..7`) **falsified the anchor-poisoning hypothesis** and exposed the exact true mechanism:

| Run (`nt-seq10-multi-w1280`) | `enwiki` | `arxiv` | `code` | `books` | `dewiki` | `frwiki` | `ru/el/ar/ja` Ret | `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `SlowMoE` only (N30) | `1.23` | `2.02` | `1.65` | `1.76` | `2.24` | `2.04` | `83–100%` | `+0.0065` |
| `AddonMoE` N32 (anchors ON) | `1.28` | `2.13` | `1.73` | `2.55` | `2.26` | `2.08` | `90–100%` | `+0.0110` |
| **`AddonMoE` N33 (anchors OFF, dreams ON)** | **`4.02`** | **`3.62`** | **`2.40`** | **`5.57`** | **`5.05`** | **`3.78`** | **`94–100%`** | **`+2.2948`** |

On `seq4` (`n33-n28-seq4-ancmask-blk`), masking anchors also hurt `Mean4` (`−0.1353 → −0.1118`) and `dEnW` (`+0.0062 → +0.0104`).

### Exact Root Cause Unlocked by This Falsification
1. Look at the contrast in N33: **`ruwiki` (`93.9%`), `elwiki` (`100%`), `arwiki` (`99.3%`), and `jawiki` (`100%`) stayed completely immune** even while ALL 6 Latin domains exploded to `2.40–5.57` BPB (`dEnW +2.29`) and `self_rem` samples stayed clean through `doc 8137`!
2. Why were non-Latin slots (`#10–#13`) 100% immune while Latin slots (`#1, #2, #9`) suffered catastrophic model collapse?
   - Because **`dream_pool` (`b = 1..7`, `dream_cfg = 0.0`) dreams in pretrained English/Latin**!
   - Under `--addon-sig-power 1.0`, ASCII/Latin dreams have `sig_sim ≈ 0` against Cyrillic/Greek/Arabic/Japanese slots (`#10–#13`), so non-Latin slots **only trained on real live `cur` doc slices (`b = 0`)** and NEVER trained on self-generated dreams!
   - Meanwhile, Latin slots (`#1, #2, #9`) were trained on **`7` unanchored self-generated English dreams on every consolidation step for 10,000 docs** (at `lr_scale = 3.0`, `clip = 0.02`). In N32, the `θ_0` anchor rows barely held `enwiki/dewiki/frwiki` down while `books` still bled `+0.81`; removing those `θ_0` anchor rows in N33 unleashed pure dream-loop model collapse across all 6 Latin domains!
3. **Exact N34 Fix (`AddonMoE` strictly on `cur` rows only, `b = 0`):**
   - Keep `AddonMoE` **OFF** during both `dream` generation/teacher-scoring AND `dream`+`anchor` student rows (`active_batch_limit = 1` when `cur_per_step` pins the live `cur` doc at `b = 0`), so **`AddonMoE` trains ONLY on genuine live stream documents (`b = 0`)** — giving Latin slots the exact same `94–100%` dream-free isolation that `ru/el/ar/ja` already proved works, while `SlowMoE` retains its exact `0 B` dream+REM+anchor consolidation (`enwiki 1.23`, `books 1.76`, `dEnW +0.0065`)!

---

## 4. Next Frontiers (N34)

1. **`cur`-Only `AddonMoE` Isolation (`active_batch_limit = 1` + dream-pass `AddonMoE` off):** Restrict `AddonMoE` forward/backward during consolidation strictly to real live `cur` doc slices (`b = 0`) while keeping `AddonMoE` off on all self-generated `dream` and `anchor` rows — targeting a clean all-10-domain / 6-script beat over `SlowMoE`-only (`Mean10 < −0.17`, `enwiki ≈ 1.23`, `books < 1.72`, `dEnW < +0.007`) and improved `seq4` (`Mean4 < −0.16`).
2. **Confidence-Ordered `mv_sem` Cascade (or Margin-Gated `mv_embed`):** Raise `mv_embed` margin/threshold (or let high-confidence `embed` take priority when `cos_embed >= cal_thresh + 0.08`) so a single `mv_sem` retriever achieves BOTH `73%` Task B precision on `512`-world SQuAD `val` AND `90–95%` Task B precision (`35%+` EM) on templated mutable QA!
3. **Multi-Hop / Cross-Document Continual QA:** Combine two-step retrieval or `1,024`-world continual QA to test compositional factual updating.
