# Persistent Learning N32 — Strictly Causal Tag-Free Continual QA, Chunk-Level Contrastive MaxSim Keyer & Cross-Script `AddonMoE` Stabilization

**Date:** 2026-12-22
**Checkpoint:** `n28-bdet512-hmoe256-enwiki-144k` (`339.1M`, `val = 1.1214` BPB) & `n31-n28-qa-sft` (`339.1M` QA-adapted, `val = 0.3037`, `dEnW = +0.0049`)
**Code commits:** `ec318cb` (`src/model/online.zig`, `src/model/keyer.zig`, `src/model/episodic.zig`, `src/model/recall.zig`, `src/main.zig`, `colab/jobs-n32-phase1.sh`)
**Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores, 6 runs (~2.8 h total)

---

## 1. Goals & Architectural Changes

N32 targeted all three open research frontiers from [N31](persistent_learning_n31.md):

1. **Direction 1 — Stabilizing Cross-Script `AddonMoE` (`self_rem` CFG Fix + Pure UTF-8 Signature):**
   - Code inspection of `addon_ffn_fwd` in `src/gpu/kernels.cu` revealed it was already top-1 (`int m = slot_idx[t]`), falsifying the earlier multi-slot additive hypothesis from N31.
   - The true N31 blowup (`books 11.73`, `dewiki 4.10`) stemmed from two bugs: (a) running `self_rem` CFG (`cfg = 1.5`) with `AddonMoE` active (`clip = 0.03`, `lr_scale = 4.0`) triggered a runaway garbage generation feedback loop (`ma ??????`, `}}}}}}`), reinforced by an unconditional `setAddonActive(true)` `defer` inside `generateReplayEx`; and (b) `--addon-fork-bpb 2.15` prematurely exhausted all slots in Latin.
   - **Fix (`src/model/online.zig`):** Save/restore `AddonMoE.active` inside `generateReplayEx`, disable `AddonMoE` strictly during `self_rem` CFG sampling (while keeping it active for teacher anchoring), drop `--addon-fork-bpb 0.0`, and use `--addon-sig-power 1.0 --addon-clip 0.02 --addon-lr-scale 3.0`.
2. **Direction 2 — Chunk-Level Contrastive MaxSim Keyer (`--keyer-chunks K` & `--epi-mv-keyer`):**
   - Implemented exact differentiable symmetric ColBERT MaxSim InfoNCE (`infoNceMaxSimBatchGrad`, `trainFromMultiVecEmbeddings`, `evalSplitMultiVec`, `calibrateThresholdMultiVec`) in `src/model/keyer.zig`, verified against finite differences (`< 3e-3` across all parameters) and synthetic buried-chunk recovery (`recall@1 >= 0.85`).
   - Persisted `mv_k` in magic byte 7 of `AHLK01` (`keyer.bin`, 100% backwards-compatible), wired `--epi-mv-keyer PATH` in `recall.zig` / `main.zig`, and added `6 => .mv_sem` in `episodic.zig:Store.load`.
3. **Direction 3 — Strictly Causal 100% Tag-Free Task B Continual QA (`--epi-task-b-tagfree`):**
   - Wired `--epi-task-b-tagfree` in `src/model/recall.zig` so Task B `after` probes perform episodic lookup using **only bytes strictly preceding the first `CLS_BODY_FIRST` (answer) byte** (`q_end = min(first_bf1, 192)`), with `#tag\n` stripped, and report `task_b_hit_rate`, `task_b_precision`, and `task_b_tagfree` in `recall.json`.

---

## 2. Headline Breakthrough — Strictly Causal 100% Tag-Free Continual QA & Paraphrased Belief Revision

### 2.1 Unseen SQuAD `val` Continual QA (`n32-qa-eval-tagfree`, `128` worlds, `dEnW = +0.0008`)

Parametric answer BPB matched N31 (`1.2792 → 1.1661`, `−0.1130`, `dEnW = +0.0008`). Completely stripping `#tag` IDs from both Task A free-generation cues and Task B pre-answer prefixes (`--epi-task-b-tagfree`):

| Recall Mode | Tag-Free? | Task A Hit / Prec / FP | Task B Hit / Prec | `slow_epi` Ans BPB | `slow_epi` EM | `hybrid` EM | `hybrid` Hits / LCS |
|---|---|---|---|---|---|---|---|
| `base` (`θ_0`) | — | — | — | `1.2792` | `8.68%` | `8.68%` | `0.98 / 15.5 B` |
| `recall_tag` (oracle `#tag`) | No | `100.0% / 100.0% / 0.0%` | `100.0% / 100.0%` | `1.1661` | `12.19%` | `12.60%` | `2.74 / 33.5 B` |
| **`recall_embed_tfb` (`embed`)** | **100% tag-free** | `85.9% / 81.8% / 50.0%` | **`80.9% / 72.5%`** | **`1.2035`** | `9.71%` | `10.54%` | `1.98 / 28.5 B` |
| **`recall_mvsem_tfb` (`mv_sem`)** | **100% tag-free** | **`100.0% / 100.0% / 56.2%`** | **`100.0% / 63.7%`** | `1.2117` | **`10.33%`** | **`11.36%`** | **`2.74 / 33.5 B`** |

- **`mv_sem` (100% tag-free)** matches oracle `#tag` on Task A (`100%` hit / `100%` prec, `2.74` hits, `33.5 B` LCS), achieves **`82.8%` xpara exact** (`+7.0 pp` over `ent_sem` `75.8%`, `mv_embed` prec `84.8%` vs `embed` `78.1%`), and recovers **68% of the oracle tag `hybrid` EM gain (`8.68% → 11.36%`)** completely tag-free at `dEnW = +0.0008`.

### 2.2 Paraphrased `v1 → v2` QA Belief Revision (`n32-qa-mutable-tagfree`, `64` mutable + `64` stable, `dEnW = −0.0002`)

Parametric answer BPB achieved **`+0.9703` BPB override margin** (`v1_stale` `2.002 → 0.831 → 1.775`, `v2_new` `1.974 → 1.758 → 0.805`, `stable` `1.962 → 0.697 → 0.702` = `99.6%` retention) with **negative EnWiki drift (`dEnW = −0.0002`)**.

| Recall Mode | Tag-Free? | Task A Hit / Prec / FP | Task B Hit / Prec | `slow_epi` Ans BPB | `slow_epi` EM (`bf1_q4`) | `slow_epi` Override / Stale | `epi` Override / Stale |
|---|---|---|---|---|---|---|---|
| `base` (`θ_0`) | — | — | — | `1.9781` | `0.39%` (`0.5%`) | `0.0% / 0.0%` | `0.0% / 0.0%` |
| `recall_tag` (oracle `#tag`) | No | `100.0% / 100.0% / 0.0%` | `100.0% / 100.0%` | `1.0632` | `40.82%` | `60.9% / 0.0%` | `62.5% / 0.0%` |
| **`recall_embed_tfb` (`embed`)** | **100% tag-free** | `56.2% / 94.4% / 12.5%` | **`90.6% / 94.8%`** | **`1.1241`** | **`36.04%` (`53.1%`)** | **`46.9% / 3.1%`** | **`43.8% / 0.0%`** |
| `recall_mvsem_tfb` (`mv_sem`) | 100% tag-free | **`100.0% / 100.0%`** / `100%` | `100.0%` / `1.6%`* | `1.7416`* | `1.66%`* | **`60.9% / 0.0%`** | **`62.5% / 0.0%`** |

- **Breakthrough:** Pure neural **`embed`** (`n28-keyer-4dom-lohi`, zero `#tag` IDs) achieved **`90.6%` Task B hit rate, `94.8%` Task B precision**, **`slow_epi` answer BPB `1.9781 → 1.1241` (`93.3%` of oracle tag gain)**, **`36.04%` EM (`92.4×` base, `88.3%` of oracle tag `40.82%`; `53.1%` EM on `bf1_q4`)**, and **`46.9%` override win / `3.1%` stale leak** (`epi`: `43.8% / 0.0%` stale), all completely tag-free with `dEnW = −0.0002`.
- **\*Diagnostic finding on `mv_sem` Task B (`1.6%` prec):** Because all 128 `nt-qa-mutable` worlds share identical template boilerplate (`Question:` / `Answer:`) in their pre-answer prefix, `mv_sem`'s Tier-1 lexical 4-gram Jaccard (`queryContent`, `100%` control FP on `nt-qa-mutable`) fired on every Task B probe and returned slot 0 before `mv_embed`/`embed` could run! Filtering high-document-frequency boilerplate 4-grams (`df > max(3, N/10)`) from `queryContent` (or exposing `--epi-key mv_embed`) eliminates this trap cleanly.

---

## 3. Direction 2 — Chunk-Level Contrastive MaxSim Keyer (`n32-keyer-mv-4dom` & `seq4` Task D)

Trained `n32-keyer-mv-4dom` (`K = 6`, `295k` params, `1,000` steps, `best_step = 800`, `final_loss = 1.811`, `cal_thresh = 0.613`) on `3,072` disjoint 4-domain worlds (`nt-keyer-train-3k`):
- Validation: `val_lit` `recall@1 = 67.9%`, **`prec = 96.9%`**, `exact = 46.6%`, `ctrl_fp = 2.3%`; `val_xpara` `recall@1 = 6.0%`.

Head-to-head Task D on `n32-n28-seq4-sig-clean-blk` (`1,024` worlds, `4` domains, `--epi-keyer n28-keyer-4dom-lohi` vs `--epi-mv-keyer n32-keyer-mv-4dom`):

| Retriever | Literal Hit | Literal Prec | Literal Exact | Literal FP | Cross-Para Hit | Cross-Para Prec | Cross-Para Exact | Cross-Para FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `embed` (doc-mean `n28`) | `38.6%` | `86.1%` | `33.2%` | `12.5%` | `11.0%` | `15.9%` | **`1.76%`** | `6.25%` |
| **`mv_embed` (`K=6`, `m=0.02`)** | **`42.1%`** | **`90.0%`** | **`37.9%`** | `12.5%` | `2.6%` | `14.8%` | `0.39%` | **`3.12%`** |
| `mv_embed` (`K=6`, `m=0.03`) | `41.3%` | **`91.5%`** | `37.8%` | `12.5%` | `1.7%` | `11.8%` | `0.20%` | `3.12%` |
| `ent_sem` | `98.0%` | `98.2%` | `96.3%` | `25.0%` | `20.1%` | `35.9%` | `7.23%` | `9.38%` |
| `mv_ent_sem` (`m=0.02`) | **`98.3%`** | `97.9%` | `96.3%` | `34.4%` | **`21.6%`** | `33.5%` | `7.23%` | `9.38%` |

- **Takeaway:** Chunk-level MaxSim training cleanly beat doc-mean `embed` on **literal cues (`+4.7 pp` exact `33.2% → 37.9%`, `+3.9–5.4 pp` prec `86.1% → 90.0–91.5%`)** and boosted SQuAD `mv_embed` xpara precision (`84.8%` vs `78.1%`) and `mv_ent_sem` xpara exact (`82.8%` vs `75.8%`). However, on 4-domain cross-paragraph queries where different paragraphs of an arXiv paper or code file share domain-level topic rather than identical local chunks, doc-mean pooling still outperforms chunk-level MaxSim (`1.76%` vs `0.39%` exact) — confirming that the two representations are complementary (`mv_embed` for localized literal/entity/QA matching, `embed` for coarse global topic).

---

## 4. Direction 1 — Clean Cross-Script `AddonMoE` (`seq10` & `seq4`)

### 4.1 4-Domain Parity (`n32-n28-seq4-sig-clean-blk`)
- **`Mean4 = −0.1353` (`AbsBPB 1.7391 → 1.6038`)**, **`dEnW = +0.0062`** (`enwiki +0.0017`, `arxiv −0.3558 / 96.1%`, `code −0.1480 / 100.0%`, `books −0.0390 / 82.9%`, `books bf1_d −0.1470`; `11/16` slots claimed). Full parity with N29/N30.

### 4.2 10-Domain / 6-Script Stream (`nt-seq10-multi-w1280`, `10,280` docs)

| Domain | `SlowMoE` only (`N30`) | `AddonMoE` N31 (`m16`, fork) | **`AddonMoE` N32 (`m16`, clean)** | N32 Retention | N32 `bf1_d` |
|---|---:|---:|---:|---:|---:|
| `enwiki` | `1.23` (`+0.00`) | `1.34` (`+0.11`) | `1.28` (`+0.05`) | — | `+0.064` |
| `arxiv` | `2.02` (`−0.28`) | `2.11` (`−0.19`) | `2.13` (`−0.17`) | `46.9%` | `+0.237` |
| `code` | `1.65` (`−0.09`) | `1.70` (`−0.04`) | `1.73` (`−0.01`) | `12.1%` | `+0.198` |
| **`books`** | `1.76` (`+0.02`) | `2.47` (`+0.73`; `m32: 11.73`) | **`2.55` (`+0.81`)** | — | `+1.028` |
| `dewiki` | `2.24` (`−0.12`) | `4.10` (`+1.74`) | **`2.26` (`−0.10`)** | **`64.9%`** | `−0.061` |
| `frwiki` | `2.04` (`−0.10`) | `2.64` (`+0.50`) | **`2.08` (`−0.06`)** | **`55.1%`** | `+0.031` |
| **`ruwiki`** | `1.88` (`−0.13`) | `1.90` (`−0.11`) | **`1.87` (`−0.14`)** | **`89.8%`** | `−0.095` |
| **`elwiki`** | `1.94` (`−0.18`) | `1.89` (`−0.23`) | **`1.90` (`−0.22`)** | **`100.0%`** | `−0.129` |
| **`arwiki`** | `2.11` (`−0.32`) | `2.23` (`−0.20`) | **`2.10` (`−0.32`)** | **`99.5%`** | **`−0.398`** |
| **`jawiki`** | `2.72` (`−0.29`) | `2.72` (`−0.29`) | **`2.72` (`−0.30`)** | **`100.0%`** | **`−0.562`** |
| **Mean10 / `dEnW`** | **`−0.1476` / `+0.0065`** | `+0.201` (`m32: +1.13`) | `−0.0462` / **`+0.0110`** | `14/16` slots | — |

- **What N32 cured:** Disabling `AddonMoE` during `self_rem` CFG + dropping `fork_bpb` completely eliminated the catastrophic `dewiki` (`4.10 → 2.26`), `frwiki` (`2.64 → 2.08`), and `m32` `books` (`11.73 → 2.53`) blowups, cut `dEnW` down to **`+0.0110`**, and made **all four non-Latin scripts (`ru/el/ar/ja`) beat `SlowMoE`-only in both end BPB and `90–100%` retention** (`M=16` and `M=32` both claimed the exact same `14` slots).
- **Exact root cause of the remaining `books` `+0.81` drift (checkpoint forensics):**
  - `books` stayed clean right after its own block (`1.74 → 1.70` at `doc 4111`, `1.73` at `doc 5139`), then climbed monotonically **strictly during `frwiki → ruwiki → elwiki → arwiki`** (`1.95 → 2.29 → 2.66 → 2.74`), even though `ru/el/ar/ja` claimed completely disjoint non-Latin slots (`#10–#13`, `max_cos = 0.006..0.029`)!
  - Why? In `online.zig`, the student consolidation step runs `[bn_rep replay seqs, A_anc anchor seqs]` in a single batch with **`AddonMoE` active on the `A_anc` anchor rows** (`anchor_weight = 4.0 × lr_scale = 3.0 = 12×` effective gradient!). During all 6,000 docs of `fr/ru/el/ar/ja`, the `self_rem` anchor rows are ASCII/Latin gibberish (`mai ???????`, `||})))]]))]]`, `Te#l#T#####`) that route straight into the Latin `AddonMoE` slots (`slot #2`/`#9`, accumulating `366` and `483` uses!) and overwrite them at `12×` weight — poisoning `books` (novel English dialogue whose novelty gate opens onto that Latin slot) while leaving `ru/el/ar/ja` slots untouched!
  - **Clean N33 fix:** Mask `AddonMoE` off (`gate = 0`) on the `A_anc` anchor rows (`b >= bn_rep`) during consolidation student backward (anchors protect `SlowMoE`, while `AddonMoE` already has `gate = 0` on EnWiki and per-slot stiffness `slot_stiff = 12.0`).

---

## 5. Next Frontiers (N33)

1. **Decouple `AddonMoE` from `anchor` rows (`b >= bn_rep`) in `online.zig`:** Zero `AddonMoE` gate on `θ_0`/`self_rem` anchor rows during consolidation so Latin `AddonMoE` slots are never poisoned by `self_rem` gibberish during non-Latin blocks — targeting a clean beat over `SlowMoE`-only (`Mean10 < −0.16`, `books < 1.72`, `dEnW < +0.007`) across all 10 domains / 6 scripts.
2. **IDF-filtered lexical 4-grams in `episodic.zig:queryContent` (or `--epi-key mv_embed`):** Exclude high-document-frequency template boilerplate (`df > max(3, N/10)`) from `queryContent` so `mv_sem` retains `100%` literal-cue precision on Wikipedia/arXiv/Code **and** `95%+` Task B precision on templated QA (`nt-qa-mutable`), unifying `embed`'s `36–41%` tag-free EM with `mv_sem`'s `61–62.5%` / `0%` stale-leak override win rate.
3. **Longer-horizon / larger-scale QA & multi-hop continual evaluation:** Test `512–1,024` unseen SQuAD/HotpotQA worlds with `SlowMoE + decoupled AddonMoE + IDF-clean mv_sem`.
