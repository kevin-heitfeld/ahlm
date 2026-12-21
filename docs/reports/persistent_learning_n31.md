# N31 — Downstream Continual Factual QA & Paraphrased Belief Revision, Multi-Vector Chunk Retrieval, and Cross-Script `AddonMoE` Analysis (`339.1M` `n28`)

> **Date:** 2026-12-21 · **Backbone:** `n28-bdet512-hmoe256-enwiki-144k` (`339.1M` params, `val = 1.1214` BPB) + warm-start QA SFT `n31-n28-qa-sft` (`2,000` steps / `15.0 min` on 1×L4) · **Job script:** [colab/jobs-n31-phase1.sh](../../colab/jobs-n31-phase1.sh)

---

## 1. Executive Summary

N31 tackled the two main open frontiers identified after N30 across 6 Colab L4 runs:

1. **Downstream Continual Factual QA & Paraphrased Belief Revision (Breakthrough):**
   - **Warm-start QA SFT (`n31-n28-qa-sft`):** Using `--init-from` for just `2,000` steps (`15.0 min` on L4, `16k` SQuAD `train` + 25% EnWiki fluency windows) taught `339.1M` `n28` exact `Question: / Answer:` extraction (`ctx.bf1 = 0.574` vs `never.bf1 = 1.350`, a `−0.776` BPB in-context QA margin) while preserving held-out EnWiki BPB within **`+0.0049` BPB** (`1.1542 → 1.1591`).
   - **Continual Factual QA on `128` strictly unseen SQuAD `validation` worlds (`n31-qa-eval-cls`):** Closed-book/memory-backed unseen-question gold-answer BPB dropped **`1.2792 → 1.1661` (`−0.1131` BPB)** while unseen controls stayed flat (`1.2726 → 1.3018`), with **zero EnWiki forgetting (`dEnW = +0.0007` BPB)**. Full 3-timescale `hybrid` (`SlowMoE + FastMem + EpisodicStore`) beat every standalone regime on exact match (**`EM 13.22%`** = `1.52×` `base`), word hits (**`2.66`** = `2.71×` `base`), and LCS (**`34.3 B`** = `2.21×` `base`).
   - **Paraphrased Continual QA Belief Revision (`n31-qa-mutable-cls`, `64` mutable $v_1 \to v_2$ + `64` stable entities):** Online paraphrased answer BPB achieved a **`+0.9660` BPB revision override margin** (`v2_new`: `1.9743 → 0.8041`, `v1_stale`: `0.8326 → 1.7701`) with **99.7% collateral stability** on untouched entities (`stable`: `0.6957 → 0.6999`) and **zero EnWiki forgetting (`dEnW = −0.0005` BPB)**. In `recall_tag`, **`slow_epi` surged from `0.39% → 40.63%` exact answer match (`104×` `base`, `top1 79.67%`, `ans_bpb 1.0607`)** with **`56.3%–62.5%` generative override win rate and `0.0%` stale-fact leakage**!

2. **Multi-Vector High-Surprisal Chunk Retrieval for Task D (`mv_embed` / `mv_ent_sem`, `K = 8`):**
   - **Strong win on natural QA (`nt-qa-eval`):** `mv_embed` beat single-vector `embed` on cross-paragraph QA retrieval with **`65.6%` exact (`89.4%` precision, `+11.3 pp`) and `3.0×` lower FP (`18.8%` vs `56.3%`)**, while `mv_ent_sem` jumped `ent_sem` from `75.8% → 82.8%` exact cross-paragraph recall (`+7.0 pp`, `97.7%` hit rate).
   - **Mixed on 4-domain `1,024w` (`nt-seq4-w1024`):** On literal 48B cues (`thresh=0.45`), `mv_embed` beat single-vector `embed` on all metrics (**`44.0%` vs `33.2%` exact**, `90.7%` vs `86.1%` prec, `9.4%` vs `12.5%` FP). On cross-paragraph 96B probes, however, `mv_embed` fell to `0.0–0.3%` because `n28-keyer-4dom-lohi` was trained on **document-mean** embeddings rather than chunk-level embeddings (causing chunk-to-chunk projected MaxSim to fall below `0.45`).

3. **Cross-Script `AddonMoE` (`--addon-sig-power 1.0 --addon-fork-bpb 2.15`) — Key Mechanistic Falsification:**
   - **Causal UTF-8 signature gating (`--addon-sig-power 1.0`) worked on non-Latin scripts:** In `n31-n28-seq10-sig-fork-m32-blk`, `ruwiki` jumped from N30 `+0.0451 → −0.1563` (`93.3%` ret), `elwiki` jumped `−0.0992 → −0.2213` (`100%` ret, beating `SlowMoE`-only `−0.1756`), `arwiki` improved `−0.2119 → −0.2590` (`97.6%` ret), and `jawiki` reached `−0.2876` (`100%` ret, `bf1_d −0.5730` = `2.5×` `SlowMoE`-only).
   - **Surprisal slot forking (`--addon-fork-bpb 2.15`) + unnormalized multi-slot summation blew up Latin domains:** Aggressive forking exhausted all `16/16` slots by doc `2,194` (and `32/32` by doc `5,141`) with overlapping Latin prototypes (`max_sim = 0.65–0.75`). Because `addon_route_fwd` sums independent gates $\sum_{m=0}^{M-1} g_m \Delta_m(x)$ **without** top-1 or sum-to-1 normalization, `books` (`11.73 BPB` in `m32`) and `dewiki` (`4.10 BPB` in `m16`) suffered catastrophic multi-slot residual amplification.
   - **Exact N32 fix:** Cap/normalize `addon_route_fwd` routing so $\sum_m w_m \le 1$ (e.g. top-1 or capped top-2) and disable `--addon-fork-bpb` (keep only `--addon-sig-power 1.0`).

---

## 2. Part C — Downstream Continual Factual QA & Paraphrased Belief Revision (`339.1M`)

### 2.1 Warm-Start QA SFT (`n31-n28-qa-sft`)
- Initialized from `runs/n28-bdet512-hmoe256-enwiki-144k/best_params.bin` via `--init-from`.
- `2,000` steps (`batch=4, grad_accum=2`, `16,000` SQuAD `train` + 25% EnWiki windows, `--lr 1.0e-4`, `--mem-reset 8`, `899.2 s` on L4).
- Validation progression: `val 0.3148 (step 400) → 0.3037 (step 2000)`, exact gold-answer `ctx.body_first 0.647 → 0.574` vs `never.body_first 1.411 → 1.350` (`−0.776` BPB in-context QA margin).
- Held-out EnWiki baseline moved only `1.1542 → 1.1591` (`+0.0049` BPB).

### 2.2 Continual Factual QA (`n31-qa-eval-cls` on `data/nt-qa-eval`, `128` unseen SQuAD `validation` worlds)
- Online checkpoint exact gold-answer (`body_first`) BPB (`scripts/eval_qa.py`):
  - **`after` (unseen questions, memory-backed):** `1.2792 → 1.1661` (**`−0.1131` BPB**)
  - **`ctx` (open-book oracle):** `0.6395 → 0.6529`
  - **`ctrl_never` (unseen control articles):** `1.2726 → 1.3018` (`+0.0292`)
  - **Held-out EnWiki forgetting (`M=0`):** `1.1591 → 1.1597` (**`dEnW = +0.0007` BPB**, `never` `−0.0002` BPB!)

| Regime (`recall_tag`, `256` slots) | Word Hits (ctrl) | Any-Hit % (ctrl) | Mean LCS (ctrl) | Exact Answer BPB (`bf1`) | Answer Top-1 % | Answer Top-5 % | **Answer Exact Match (`word_exact`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` ($\theta_0$, $M=0$) | `0.98` (`0.16`) | `59.4%` (`10.9%`) | `15.5` (`9.9`) | `1.2792` | `72.96%` | `91.39%` | `8.68%` |
| `slow` ($\theta_{\text{end}}$, $M=0$, `0 B`) | `1.11` (`0.13`) | `60.2%` (`11.7%`) | `17.4` (`11.0`) | `1.2399` | `73.61%` | `91.76%` | `9.09%` |
| `fm` ($\theta_0$, $M_{\text{end}}$) | `0.82` (`0.17`) | `55.5%` (`14.8%`) | `15.3` (`10.9`) | `1.2827` | `72.81%` | `91.13%` | `9.09%` |
| `full` ($\theta_{\text{end}}$, $M_{\text{end}}$) | `1.04` (`0.15`) | `58.6%` (`13.3%`) | `16.7` (`10.5`) | `1.2433` | `73.85%` | `91.60%` | `8.88%` |
| `epi` ($\theta_0$ + `EpisodicStore`) | `2.50` (`0.20`) | `82.0%` (`18.8%`) | `32.1` (`11.5`) | `1.1708` | `75.42%` | `92.01%` | `11.98%` |
| **`slow_epi`** (`SlowMoE + Epi`, `da=0.25`) | `2.55` (`0.21`) | **`84.4%`** (`18.8%`) | `32.5` (`11.5`) | **`1.1660`** | **`75.49%`** | **`92.12%`** | `12.81%` |
| **`hybrid`** (all 3 timescales) | **`2.66` (`0.13`)** | **`84.4%` (`10.2%`)** | **`34.3` (`11.8`)** | `1.1697` | **`75.49%`** | `92.10%` | **`13.22%` (`1.52×`)** |

### 2.3 Paraphrased Continual QA Belief Revision (`n31-qa-mutable-cls` on `data/nt-qa-mutable`)
- `64` mutable entities revised $v_1 \to v_2$ in Phase 2 + `64` untouched `stable` entities + `16` unseen controls, queried with **strictly paraphrased** `Question: / Answer:` probes (`--revision-unstiff 0.75 --revision-unlearn 2.0 --epi-delta-alpha 0.25`):
  - **Phase 1 (`mid_cp`):** `v1_stale` `2.0016 → 0.8326` (`−1.169` BPB); `stable` `1.9623 → 0.6957` (`−1.267` BPB).
  - **Phase 2 (`end_cp`):** `v2_new` **`1.9743 → 0.8041` (`−1.170` BPB)**; `v1_stale` bounced back **`0.8326 → 1.7701` (`+0.938` BPB unlearning)**; **override margin `v1 − v2 = +0.9660` BPB**; untouched `stable` held **`0.6999` (`99.7%` retention)**; **EnWiki `dEnW = −0.0005` BPB** (`1.1591 → 1.1586`)!

| Regime (`recall_tag`) | Answer BPB (`bf1`) | Answer Top-1 % | **Answer Exact Match (`EM`)** | Rev `new_hits` | Rev `stale_hits` | **Override Win %** | **Stale Leak %** | Stable Hits | Mean LCS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `1.9781` | `57.91%` | `0.39%` | `0.00` | `0.00` | `0.0%` | `0.0%` | `0.14` | `26.4` |
| `slow` (`0 B`, `M=0`) | `1.4204` (`−0.558`) | `69.70%` | `1.56%` | `0.06` | `0.08` | `6.3%` | `7.8%` | `0.16` | `36.1` |
| `epi` | `1.1346` | `78.08%` | `39.94%` | **`1.58`** | **`0.00`** | **`62.5%`** | **`0.0%`** | **`2.38`** | **`101.0`** |
| **`slow_epi` (`da=0.25`)** | **`1.0607` (`−0.917`)** | **`79.67%`** | **`40.63%` (`104×`)** | `1.25` | **`0.00`** | `56.3%` | **`0.0%`** | `2.22` | `91.9` |
| `hybrid` | `1.0657` | `79.26%` | `38.38%` | `0.55` | **`0.00`** | `26.6%` | **`0.0%`** | `1.42` | `69.6` |

---

## 3. Part B — Multi-Vector High-Surprisal Chunk Retrieval (`Task D`, `K = 8`)

| Benchmark | Retriever | Literal 48B Exact % | Literal Prec % | Literal FP % | **X-Para 96B Exact %** | **X-Para Prec %** | **X-Para FP %** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`nt-qa-eval`** (`128w`, `t=0.50`) | `embed` (single-vec) | `70.3%` | `81.8%` | `50.0%` | `64.1%` | `78.1%` | `56.3%` |
| **`nt-qa-eval`** (`128w`, `t=0.50`) | **`mv_embed` (`K=8`)** | `57.8%` | **`88.1%`** | `43.8%` | **`65.6%`** | **`89.4%` (`+11.3`)** | **`18.8%` (`3.0×` ↓)** |
| **`nt-qa-eval`** (`128w`, `t=0.50`) | `ent_sem` | `100.0%` | `100.0%` | `50.0%` | `75.8%` | `81.5%` | `56.3%` |
| **`nt-qa-eval`** (`128w`, `t=0.50`) | **`mv_ent_sem` (`K=8`)** | `100.0%` | `100.0%` | `75.0%` | **`82.8%` (`+7.0`)** | **`84.8%`** | `75.0%` |
| **`nt-seq4-w1024`** (`1,024w`, `t=0.45`) | `embed` (single-vec) | `33.2%` | `86.1%` | `12.5%` | `1.8%` | `15.9%` | `6.3%` |
| **`nt-seq4-w1024`** (`1,024w`, `t=0.45`) | **`mv_embed` (`K=8`)** | **`44.0%` (`+10.8`)** | **`90.7%`** | **`9.4%`** | `0.3%` | `17.6%` | `3.1%` |
| **`nt-seq4-w1024`** (`1,024w`, `t=0.55`) | `mv_embed` (`K=8`) | `30.8%` | `93.8%` | `6.3%` | `0.0%` | `0.0%` | `3.1%` |
| **`nt-seq4-w1024`** (`1,024w`, `t=0.65`) | `mv_embed` (`K=8`) | `15.3%` | `98.1%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **`nt-qa-mutable`** (`128w`) | `content` / `entity` | `100%` / `0%` | — | `100%` / `0%` | `0.0%` / `0.0%` | — | `0.0%` |
| **`nt-qa-mutable`** (`128w`) | **`embed`** (neural) | `53.1%` | `94.4%` | `12.5%` | **`75.8%`** | **`89.0%`** | `25.0%` |

**Diagnosis:** Multi-vector MaxSim (`mv_embed`) strongly outperforms single-vector `embed` on both `nt-qa-eval` cross-paragraph QA (`+11.3 pp` precision, `3.0×` lower FP) and `nt-seq4-w1024` literal 48B cues (`+10.8 pp` exact, lower FP). Its drop on `nt-seq4-w1024` cross-paragraph probes is a clear projection mismatch: `n28-keyer-4dom-lohi` was trained on **document-mean** embeddings rather than chunk embeddings, compressing chunk-level cross-paragraph similarities below `0.45`.

---

## 4. Part A — Cross-Script `AddonMoE` on `nt-seq10-multi-w1280` & Parity on `nt-seq4-w1024`

### 4.1 10-Domain / 6-Script Stream (`nt-seq10-multi-w1280`)

| Run | Slots Claimed | `AbsBPB` End (`Mean10`) | `dEnW` | `books` End | `dewiki` End | `ruwiki` Δ (ret) | `elwiki` Δ (ret) | `arwiki` Δ (ret) | `jawiki` Δ (ret, `bf1_d`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N30 `SlowMoE`-only (`0 B`) | `0` | **`1.9602` (`−0.1476`)** | **`+0.0065`** | `1.7632` | **`2.2447`** | `−0.1309` (`83%`) | `−0.1756` (`95%`) | **`−0.3189` (`93%`)** | `−0.2887` (`100%`, `−0.23`) |
| N30 `Addon m16` | `6/16` | `2.1154` (`+0.0076`) | `+0.0325`* | `2.0214` | `2.5430` | `−0.0335` (`23%`) | `−0.0332` (`25%`) | `−0.2090` (`91%`) | `−0.1655` (`100%`, `−0.46`) |
| N30 `Addon m32` | `6/32` | `2.1128` (`+0.0051`) | `+0.0343`* | `2.0261` | `2.3658` | `+0.0451` (`−31%`) | `−0.0992` (`77%`) | `−0.2119` (`91%`) | `−0.1640` (`100%`, `−0.46`) |
| N31 `Sig+Fork m16` | `16/16` *(by doc 2194)* | `2.3104` (`+0.2026`) | `+0.0185` | `2.4719` | `4.0993` | `−0.1129` (`85%`) | **`−0.2295` (`100%`)** | `−0.1947` (`100%`) | **`−0.2892` (`100%`, `−0.58`)** |
| N31 `Sig+Fork m32` | `32/32` *(by doc 5141)* | `3.3102` (`+1.2024`) | `+0.5474` | **`11.7292`** | `2.3783` | **`−0.1563` (`93%`)** | `−0.2213` (`100%`) | `−0.2590` (`98%`) | `−0.2876` (`100%`, `−0.57`) |

*\*N30 `seq10` `enwiki` in-stream end drift shown where `recall` `dEnW` was similar; N31 `dEnW` is exact held-out `nt-enwiki-n17` `recall` delta.*

### 4.2 Root-Cause Diagnosis & 4-Domain Parity (`n31-n28-seq4-sig-fork-blk`)
- On `nt-seq4-w1024`, N31 hit `AbsBPB 1.5830` (`Mean4 −0.1561`, `dEnW +0.0069`) vs N30's `1.5794` (`Mean4 −0.1597`), setting new single-domain records on **`arXiv 1.8075` (`−0.4748`, `99.8%` ret)** and **`Books 1.6929` (`−0.0424`)**, while slipping slightly on `Code` (`1.6119` vs `1.5635`) because `--addon-fork-bpb 2.15` prematurely exhausted all `16/16` slots by doc `4,153` (`10` spurious forks).
- On `nt-seq10-multi-w1280`, the exact two-part root cause is crystal clear:
  1. **`--addon-sig-power 1.0` solved cross-script separation:** Non-Latin scripts (`ruwiki`, `elwiki`, `arwiki`, `jawiki`) stopped colliding and beat `SlowMoE`-only on `ruwiki`, `elwiki`, and `jawiki` (`2.5×` better `jawiki` `bf1_d`!).
  2. **`--addon-fork-bpb 2.15` + unnormalized additive routing in `addon_route_fwd` caused residual explosion on Latin domains:** Forking created 10–24 overlapping Latin slots (`max_sim = 0.65–0.75`), and summing unnormalized gates $\sum_{m=0}^{M-1} g_m \Delta_m(x)$ across all matching slots amplified residuals by $O(K_{\text{active}})$, blowing `books` to `11.73 BPB` in `m32` and `dewiki` to `4.10 BPB` in `m16`.

---

## 5. Clear Next Steps (N32)

1. **Bounded Top-1 / Normalized `AddonMoE` Routing (`Σ w_m ≤ 1`) + Pure UTF-8 Signature (`sig_power = 1.0`, `fork_bpb = 0.0`):**
   - Modify `addon_route_fwd` (and backward) to normalize active gates by `max(1.0, sum_m g_m)` (or strict top-2 normalized), making multi-slot residual explosion mathematically impossible for any `M`.
   - Re-run `nt-seq10-multi-w1280` (`M=16` & `M=32`) with `--addon-sig-power 1.0 --addon-fork-bpb 0.0` so `AddonMoE` combines its non-Latin wins (`ru/el/ar/ja`) with clean Latin stability and beats `SlowMoE`-only (`1.9602`) across all 10 domains!
2. **Chunk-Level Contrastive Keyer for Multi-Vector Task D:**
   - Train a chunk-level `keyer-train` mode (sampling top-`K` high-surprisal chunk pairs rather than document means) so `mv_embed` / `mv_ent_sem` brings its `nt-qa-eval` win (`+11.3 pp` precision, `3×` lower FP, `82.8%` xpara exact) to the 1,024-world cross-domain `nt-seq4-w1024` benchmark.
3. **Tag-Free Episodic Retrieval inside Task B QA & Longer QA SFT / Open-Ended Generation:**
   - Wire tag-free `mv_ent_sem` prefix lookup into Task B (using the question prefix before `Answer: `) so `slow_epi` / `hybrid` deliver their `40.6%` exact match and `0.0%` stale-fact belief revision completely **without `#tag` IDs**.
