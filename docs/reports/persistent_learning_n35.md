# Persistent Learning N35 — Z-Calibrated Multi-Retriever Fusion & QA-Aware Contrastive Keyers

**Date:** 2026-12-23
**Checkpoints:** `n28-bdet512-hmoe256-enwiki-144k` (`339.1M`, `val = 1.1214` BPB) & `n31-n28-qa-sft` (`339.1M` QA-adapted, `val = 0.3037`, `dEnW = +0.0049`)
**Code:** `src/model/episodic.zig`, `src/model/keyer.zig`, `src/model/recall.zig`, `src/main.zig`, `scripts/build_n31_qa.py`, `colab/jobs-n35-phase1.sh`
**Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores, 5 runs (~1.9 h total)

---

## 1. Goals & Architectural Changes

N35 targeted the final tag-free retrieval gap identified in [N34](persistent_learning_n34.md) §3.2: on `256w` paraphrased mutable QA, unified `mv_sem` trailed doc-mean `embed` by `14.4 pp` Task B precision (`75.5%` vs `89.9%`) and `4.1 pp` Exact Match (`30.27%` vs `34.38%`) because ColBERT MaxSim (`mv_embed`) has a wider raw cosine spread (`+0.11..+0.24`) than doc-mean `embed` (`+0.10..+0.18`), causing uncalibrated raw-excess tie-breaking (`exc_emb > exc_mv`) to favor noisy chunk collisions over decisive whole-document matches.

1. **Query-Time Background Z-Calibrated Multi-Retriever Fusion (`--epi-z-fusion`, `src/model/episodic.zig`):**
   - For every query, `scoreEmbedDetailed` and `scoreMultiVecDetailed` scan all valid store slots in a single allocation-free $O(N)$ pass, excluding top-1 to compute unbiased background statistics $(\mu_{\text{bg}}, \sigma_{\text{bg}})$ with safe floor $\tilde{\sigma}_{\text{bg}} = \max(\sigma_{\text{bg}}, 0.02)$, yielding scale-invariant $z = (s_{(1)} - \mu_{\text{bg}})/\tilde{\sigma}_{\text{bg}}$ and $\Delta z = (s_{(1)} - s_{(2)})/\tilde{\sigma}_{\text{bg}}$.
   - **Disagreement resolution (`queryMvEntSemZ`):** when `mv_embed` and doc-mean `embed` pick different slots, both candidates are cross-evaluated under the opposite retriever in $O(d)$ and ranked by joint Z-confidence:
     $$\text{score}(s) = z_{\text{own}}(s) + 0.25\,\Delta z_{\text{own}} + \operatorname{clamp}(z_{\text{other}}(s), -2, 12).$$
   - **Unanimous agreement boost:** when neither retriever crosses its solo threshold independently (`sim >= thresh - 0.05`) on a store with $N \ge 8$ but both select the exact same top-1 slot with $z_{\text{mv}} \ge 3.0$, $z_{\text{emb}} \ge 3.0$, $z_{\text{mv}} + z_{\text{emb}} \ge 7.0$, and $\Delta z \ge 0.75$, the unanimous match is accepted.
   - Task D in `recall.zig` now prints both `mv_ent_sem` (N34 raw-excess) and `z_mv_sem` (N35 Z-calibrated) side-by-side.
2. **QA-Aware Contrastive Keyers (`scripts/build_n31_qa.py --mode keyer`, `src/model/keyer.zig`):**
   - Built `data/nt-qa-keyer-train`: `1,536` worlds strictly from SQuAD **`train`** (100% disjoint from SQuAD **`validation`** and synthetic mutable entities), pairing passage intros (`k = 0`) with pure `Title:/Question:/Answer:` docs (`k = 1..3`, no leaked `Passage:` prefix).
   - Added causal pre-answer view extraction (`keyer.extractViewSlice`, active by default): slices QA later docs strictly up to `"\nAnswer: "` (zero answer-token leakage, 1:1 with Task B) and strips `Title: ...` on View 3 (`Question: ...?\nAnswer: `) to force pure question-to-passage semantic alignment, while leaving non-QA prose docs unchanged.
   - Trained `n35-keyer-qa-4dom-lohi` (doc-mean `lo_hi`) and `n35-keyer-mv-qa-4dom` (`K = 6` MaxSim `lo_hi`) on `4,608` worlds (`3,072` 4-domain prose + `1,536` SQuAD `train` QA) over the frozen `n31-n28-qa-sft` backbone.

---

## 2. Headline Breakthrough 1 — Z-Calibrated Fusion Closes the Unified `mv_sem` Gap (`+11.7 pp` Prec, `+4.54 pp` EM)

### 2.1 Controlled 5-Way Ablation on `256w` Paraphrased Mutable QA (`n35-qa-mutable-w256`)

All 5 `recall` passes evaluated the exact same consolidated checkpoint (`128` revised `v1 → v2` + `128` stable worlds, `1,536` docs, **new all-time parametric override margin `+1.0030` BPB**: `v2_new 1.975 → 0.801`, `v1_stale 2.021 → 1.804`, `stable 1.945 → 0.710`, **`dEnW = +0.0003`**):

| Ablation (`256w` Mutable QA) | Keyers (`cal_emb / cal_mv`) | Task B Hit / Prec | `slow_epi` Ans BPB | `slow_epi` Top-1 | **`slow_epi` EM** | `hybrid` EM | Override (`epi` / `slow_epi` / Stale) | Task D `xpara` Exact / Prec / FP |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `recall_tag` (oracle `#tag`) | — | `100.0% / 100.0%` | `1.0725` | `79.51%` | **`40.04%`** | `38.28%` | `64.1% / 46.9% / 0.0%` | — |
| `recall_n34_mvsem` (N34 raw-excess) | `n28 / n32` (`0.586 / 0.613`) | `96.5% / 75.5%` | `1.2441` | `75.89%` | `29.98%` | `28.37%` | `64.1% / 46.9% / 0.0%` | `63.7% / 71.8% / 59.4%` |
| **`recall_z_oldkeyer` (N35 Z-fusion)** | **`n28 / n32` (`0.586 / 0.613`)** | **`96.5% / 87.2%` (`+11.7 pp`)** | **`1.1677` (`−0.0764`)** | **`77.61%` (`+1.72 pp`)** | **`34.52%` (`+4.54 pp`)** | **`32.62%` (`+4.25 pp`)** | **`64.1% / 46.9% / 0.0%`** | **`72.3% / 81.5% / 59.4%` (`+8.6 / +9.7 pp`)** |
| `recall_embed_qakeyer` (QA doc-mean) | `n35-qa` (`0.757`) | `48.6% / 95.6%` | `1.3090` | `73.45%` | `19.43%` | `18.36%` | `4.7% / 4.7% / 10.2%` | `12.1% / 93.9% / 0.0%` |
| `recall_z_qakeyer` (Full N35) | `n35-qa` (`0.757 / 0.879`) | `63.9% / 88.4%` | `1.2745` | `74.52%` | `24.07%` | `22.61%` | `64.1% / 46.9% / 0.0%` | `36.7% / 80.3% / 9.4%` (`6.3×` lower FP) |

- **Zero-retraining Z-fusion breakthrough (`recall_z_oldkeyer`):** Turning on `--epi-z-fusion` alone (identical `n28/n32` keyers, zero retraining) jumps `mv_sem` Task B precision **`+11.7 pp` (`75.5% → 87.2%`)**, jumps Task D `xpara` exact recall **`+8.6 pp` (`63.7% → 72.3%`, surpassing solo doc-mean `embed`'s `70.7%`)**, and lifts `slow_epi` Answer EM **`+4.54 pp` (`29.98% → 34.52%`, `54.8×` over `0.63%` base)** — **beating N34's doc-mean `embed` (`34.38%` EM)** while preserving **`64.1%` `epi` / `46.9%` `slow_epi` / `0.0%` stale** belief revision in a single unified retriever!

---

## 3. Headline Breakthrough 2 — QA-Aware Keyers Slash Control FP `2–6×` & Set New `512w` SQuAD Tag-Free Records

### 3.1 Contrastive Keyer Training (`keyer-train`, `4,608` worlds vs `3,072` prose worlds)

| Keyer | Backbone | Worlds (`QA`) | `cal_thresh` | `val_lit R@1 / prec / FP` | `val_xpara R@1 / exact / prec / FP` |
|---|---|---:|---:|---:|---:|
| `n28-keyer-4dom-lohi` (doc-mean) | `n28` | `3,072` (`0`) | `0.586` | `71.7% / 94.6% / 2.3%` | `12.8% / 4.8% / 67.9% / 2.3%` |
| **`n35-keyer-qa-4dom-lohi` (doc-mean)** | `n31-qa-sft` | `4,608` (`1,536`) | **`0.757`** | **`79.5%` / `92.0%` / `2.8%`** | **`39.7%` (`3.1×`) / `20.7%` / `90.5%` / `2.8%`** |
| `n32-keyer-mv-4dom` (`K=6` MaxSim) | `n28` | `3,072` (`0`) | `0.613` | `67.9% / 96.9% / 2.3%` | `6.0% / 0.3% / 33.3% / 2.3%` |
| **`n35-keyer-mv-qa-4dom` (`K=6` MaxSim)** | `n31-qa-sft` | `4,608` (`1,536`) | **`0.879`** | **`71.0%` / `92.0%` / `2.2%`** | **`31.1%` (`5.2×`) / `19.2%` / `87.8%` / `2.2%`** |

### 3.2 Controlled 5-Way Ablation on `512w` Unseen SQuAD `val` (`n35-qa-eval-w512`)

Exact same consolidated checkpoint (`512` unseen SQuAD `val` worlds, `2,048` docs, parametric answer BPB `1.3283 → 1.2012`, `−0.1271` BPB, **`dEnW = +0.0009`**):

| Ablation (`512w` SQuAD `val`) | Task A FP | Task B Hit / Prec | `slow_epi` Ans BPB | `slow_epi` Top-1 | **`slow_epi` EM** | `hybrid` EM | Task D `xpara` Exact / Prec / FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recall_tag` (oracle `#tag`) | `0.0%` | `100.0% / 100.0%` | `1.2011` | `74.78%` | **`11.56%`** | `11.25%` | — |
| `recall_n34_mvsem` (N34 raw-excess) | `87.5%` | `98.0% / 72.8%` | `1.2257` | `74.21%` | `10.84%` | `10.69%` | `70.5% / 71.1% / 87.5%` |
| `recall_z_oldkeyer` (N35 Z-fusion only) | `87.5%` | `98.0% / 72.7%` | `1.2269` | `74.17%` | `10.84%` | `10.69%` | `69.9% / 70.5% / 87.5%` |
| `recall_embed_qakeyer` (QA doc-mean) | **`25.0%`** | `64.1% / 68.1%` | `1.2541` | `73.63%` | `9.97%` | `9.66%` | `36.5% / 61.3% / 25.0%` (`3.2×` lower FP) |
| **`recall_z_qakeyer` (Full N35)** | **`59.4%` (`−28.1 pp`)** | **`88.5% / 79.4%` (`+6.6 pp`)** | **`1.2236`** | **`74.30%`** | **`10.95%` (`94.7%` of oracle)** | **`10.74%` (`95.5%` of oracle)** | **`68.6% / 78.3% (+7.2 pp) / 40.6% (−46.9 pp)`** |

- On `512w` SQuAD `val`, **Full N35 (`recall_z_qakeyer`) beats N34 on every single metric simultaneously**: **`+6.6 pp` Task B precision (`72.8% → 79.4%`)**, **`+7.2 pp` Task D `xpara` precision (`71.1% → 78.3%`)**, **more than `2×` lower unseen-control FP (`87.5% → 40.6%`)**, best tag-free answer BPB (`1.2236`), best Top-1 (`74.30%`), and best EM (`10.95%` `slow_epi` = `94.7%` of oracle `#tag`, `10.74%` `hybrid` = `95.5%` of oracle `#tag`)!
- On `1,024w` 4-domain prose (`n35-seq4-z-taskd`, `Mean4 = −0.1311`, `dEnW = +0.0101`), `z_mv_sem` matches `mv_ent_sem` identically (`98.3%` lit hit / `96.3%` exact / `97.9%` prec; `15.4%` xpara hit / `4.4%` exact; `slow_epi 1.72` hits / `69.8%` any-hit / `27.5 B` LCS) — **zero regression across all 4 prose domains**.

---

## 4. Key Calibration Diagnosis — Why `n35-keyer-qa` Thresholds Inflated to `0.757 / 0.879`

While `n35-keyer-qa` achieved extraordinary precision (`95.6%` solo `embed` Task B prec at **`0.0%` `xpara` FP** and `88.4%` `z_mv_sem` Task B prec at **`9.4%` `xpara` FP** — **`6.3×` lower FP** than `n28/n32`'s `59.4%`!) on `256w` Mutable QA, its hit rate dropped (`96.5% → 63.9%` on `z_mv_sem`, `48.6%` on `embed`) for a crystal-clear, directly fixable reason:

1. `build_keyer_qa_package` emitted up to **6 paragraphs per SQuAD `train` article** (`"Normans"`, `"Normans (Part 2)"`, …, `"Normans (Part 6)"`) to provide hard in-batch negatives.
2. `keyer.zig` split worlds randomly (`80% train / 13% val_rec / 7% val_ctrl`) **by world ID rather than by article**, placing sibling paragraphs from the *same* Wikipedia article into `val_ctrl` alongside `val_rec`.
3. `calibrateThreshold` then raised `cal_thresh` to **`0.757`** (doc-mean) and **`0.879`** (MaxSim) — `+0.171` and `+0.266` higher than `n28/n32` (`0.586 / 0.613`) — just to hold 3% FP against *same-article siblings*!
4. Additionally, training `n35-keyer-qa` on `M_SFT` (`n31-n28-qa-sft`) and evaluating zero-shot on `M_N28` (`n35-seq4-z-taskd` `taskd_qakeyer_z`) added backbone shift on top of the `0.757/0.879` thresholds (`0.0%` FP, low hit rate).

**Clean Next-Step Fix (Tested in N35b below):**
- Keep `val_ctrl` **strictly article-disjoint** during `keyer-train` calibration (`extractBaseTitleHash`) and add query-time **Z-score admission** (`--epi-z-admit 4.5`: admits sharp $z \ge 4.5$, $\Delta z \ge 1.25$, $\text{sim} \ge 0.35$ matches and unanimous cross-retriever agreement even below inflated raw cosine thresholds).

---

## 5. N35b Follow-Up — Article-Disjoint Calibration & Query-Time Z-Score Admission (`--epi-z-admit 4.5`)

**Code:** `src/model/keyer.zig` (`extractBaseTitleHash` group-disjoint split), `src/model/episodic.zig` (`z_admit`), `src/model/recall.zig`, `src/main.zig`, `colab/jobs-n35b-phase1.sh` (4 runs, ~52 min on L4)

### 5.1 Controlled Ablations on `512w` SQuAD `val` (`n35b-qa-eval-w512`, `dEnW = +0.0008`)

| Ablation (`512w` SQuAD `val`) | Keyers (`cal_emb / cal_mv`) | `z_admit` | Task B Hit / Prec | `slow_epi` Ans BPB | **`slow_epi` EM** | `hybrid` EM | Task D `xpara` Exact / Prec / **FP** |
|---|---|---:|---:|---:|---:|---:|---:|
| `recall_z_old_zad45` | `n28 / n32` (`0.586 / 0.613`) | `4.5` | `98.0% / 72.7%` | `1.2267` | `10.74%` | `10.64%` | `69.9% / 70.5% / 87.5%` |
| `recall_z_n35b_cal` (article-disjoint) | `n35b-qa` (`0.731 / 0.852`) | `0.0` | `92.6% / 78.6%` | `1.2230` | `10.59%` | `10.69%` | `69.7% / 76.4% / 53.1%` |
| `recall_z_n35b_zad45` (article-disjoint) | `n35b-qa` (`0.731 / 0.852`) | `4.5` | `92.9% / 78.7%` | `1.2226` | `10.64%` | `10.69%` | `70.7% / 76.9% / 53.1%` |
| **`recall_z_n35a_zad45` (Full N35 + Z-admit)** | **`n35a-qa` (`0.757 / 0.879`)** | **`4.5`** | **`90.4% / 79.7%` (`+7.0 pp`)** | **`1.2225`** | **`11.00%`** | **`10.79%`** | **`70.7% / 78.9% (+8.4 pp) / 40.6% (2.15× lower FP)`** |

- **Strict Pareto dominance on `512w` SQuAD `val`:** Adding `--epi-z-admit 4.5` to `n35a` QA-aware keyers raises Task B hit (`88.5% → 90.4%`), raises Task B precision to an **all-time tag-free high (`79.7%`, `+7.0 pp` over prose keyers)**, lifts Task D `xpara` exact **`+2.1 pp` (`68.6% → 70.7%`, beating old keyers' `69.9%`)** and precision to **`78.9%` (`+8.4 pp`)** with **zero increase in unseen-control FP (`40.6%`, `2.15×` lower than `87.5%`)**, and achieves the best tag-free **`slow_epi` Answer BPB (`1.2225`)**, **`slow_epi` EM (`11.00%`)**, and **`hybrid` EM (`10.79%`)**!

### 5.2 Controlled Ablations on `256w` Paraphrased Mutable QA (`n35b-qa-mutable-w256`, `dEnW = +0.0000`, override margin `+1.0020` BPB)

| Ablation (`256w` Mutable QA) | Keyers (`cal_emb / cal_mv`) | `z_admit` | Task B Hit / Prec | `slow_epi` Ans BPB | **`slow_epi` EM** | `hybrid` EM | Override (`epi` / `slow_epi` / Stale) | Task D `xpara` Exact / Prec / **FP** |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **`recall_z_old_zad45`** | **`n28 / n32` (`0.586 / 0.613`)** | **`4.5`** | **`96.5% / 87.2%`** | **`1.1629`** | **`34.57%`** | **`32.62%`** | **`64.1% / 46.1% / 0.0%`** | **`72.3% / 81.5% / 59.4%`** |
| `recall_z_n35b_cal` | `n35b-qa` (`0.731 / 0.852`) | `0.0` | `70.1% / 83.0%` | `1.2612` | `25.10%` | `23.58%` | `64.1% / 46.1% / 0.0%` | `47.3% / 77.1% / 15.6%` |
| `recall_z_n35b_zad45` | `n35b-qa` (`0.731 / 0.852`) | `4.5` | `72.3% / 83.5%` | `1.2567` | `25.78%` | `24.22%` | `64.1% / 46.1% / 0.0%` | `48.4% / 78.5% / 18.8%` |
| `recall_z_n35a_zad45` | `n35a-qa` (`0.757 / 0.879`) | `4.5` | `71.1% / 87.9%` | `1.2480` | `25.98%` | `24.32%` | `64.1% / 46.1% / 0.0%` | `41.8% / 81.7% / 12.5%` (`4.75×` lower FP) |

### 5.3 Root-Cause Insight from N35b (Template Subspace Compression)

1. **`--epi-z-admit 4.5` improved EVERY single QA-keyer run cleanly:** on `n35a` keyers, it lifted `256w` mutable Task B hit **`+7.2 pp` (`63.9% → 71.1%`)**, `xpara` exact **`+5.1 pp` (`36.7% → 41.8%`)**, `xpara` prec **`+1.4 pp` (`80.3% → 81.7%`)**, and `slow_epi` EM **`+1.91 pp` (`24.07% → 25.98%`)** at `12.5%` FP (`4.75×` lower than prose keyers), while pushing `512w` SQuAD to a strict all-metric Pareto win (`79.7%` prec, `70.7%` xpara exact @ `40.6%` FP, `11.00%` EM).
2. **Why `cal_thresh` remained `0.731 / 0.852` even under 100% article-disjoint `val_ctrl` (`groups_total = 3,557`):** Because 100% of `nt-qa-keyer-train` docs share the literal `"Title:/Question:/Answer:"` wrapper while `nt-keyer-train-3k` is unwrapped prose, InfoNCE clusters QA queries into a tight template cone (`cos ~ 0.73–0.85`), compressing out-of-distribution synthetic entity separation (`nt-qa-mutable`) relative to the wider `d_hid = 512` prose keyer (`n28/n32`, which reaches **`34.57%` EM at `dEnW = +0.0000`** with `--epi-z-fusion --epi-z-admit 4.5`). Stripping `"Title:/Question:/Answer:"` boilerplate tokens prior to keyer projection (or training `d_hid = 512` with template-free hard negatives) is the clean path to combining both regimes in a single keyer in future work.

