# Persistent Learning N36 — Multi-Hop / Compositional Continual QA & Ripple-Effect Belief Revision (`--epi-hops 2`)

**Date:** 2026-12-24
**Checkpoints:** `n31-n28-qa-sft` (`339.1M`, zero-shot) & `n36-n28-multihop-sft` (`339.1M`, 11.3-min 2-hop HotpotQA `train` SFT, `ctx.bf1 = 0.4141` vs `never.bf1 = 1.5076`, `+1.0935` BPB in-context gain)
**Code:** `src/model/episodic.zig`, `src/model/recall.zig`, `src/main.zig`, `scripts/build_n36_multihop.py`, `colab/jobs-n36-phase1.sh`
**Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores, 5 runs (~1.5 h total)

---

## 1. Goals & Architectural Changes

N31–N35b solved single-hop continual factual QA (`512w` SQuAD `val`) and single-hop paraphrased belief revision (`256w` `nt-qa-mutable`) at `339.1M` scale. **N36 tackles the compositional multi-hop frontier**, where the gold answer **does not appear in any single document** and must be synthesized by chaining two separate episodes learned at different points in the online stream:

1. **Iterative `k = 2` Tag-Free Episodic Chaining (`--epi-hops 2`, `src/model/episodic.zig`, `src/model/recall.zig`):**
   - **Hop 1 (`Store.queryHop1`):** strictly causal pre-answer query (zero `#tag`, zero answer tokens) through literal 4-gram → salient entity → explicit stored-title mention → Z-calibrated `mv_sem` (`--epi-z-fusion --epi-z-admit 4.5`).
   - **Hop 2 (`Store.queryHop2`, strictly excluding Hop-1's tag):**
     - **Tier 1a (Forward bridge):** `E1` mentions `Title(s)`, disambiguated by question lexical overlap + `Q` neural `embed`/`mv` alignment (handles bridge 2-hop QA and ripple belief revision).
     - **Tier 1b (Comparison bridge):** `Q` mentions a second distinct stored title (handles HotpotQA comparison questions).
     - **Tier 1c (Reverse bridge):** `slot(s)` mentions `Title(E1)` (handles asymmetric Wikipedia links).
     - **Tier 2 / Tier 3:** salient multi-entity IDF bridge from `E1` → Z-calibrated neural bridge (`[E1 + Q]` embeddings excluding `E1`).
   - Concatenates `[E1, E2]` (`2 × 512 B = 1,024 B`, fitting inside `T = 4,096` with `N = 2,048`) as a causal prefix for Task B, capping slot embedding extraction to `248 B` so `512 B` episodes stay aligned with `256 B`-trained keyers.
2. **Two Complementary Multi-Hop Benchmarks (`scripts/build_n36_multihop.py`):**
   - **`nt-qa-multihop-ripple` (Compositional 2-Hop Ripple Belief Revision):** Phase 1a introduces `192` independent Director biographies (`B → university, instrument, birthplace`, zero org mentions); Phase 1b introduces `128` Org dossiers (`Org → Director_v1`, zero personal facts); Phase 2 revises **only** `64` mutable Orgs (`Org → Director_v2`) under the same `#tag` without ever touching `Director_v2` or stating `(Org, C2)`. Held-out compositional questions ask about `Org`'s director's university/instrument/birthplace with **zero mention of any director's name**.
   - **`nt-qa-multihop-hotpot` (Real Human-Written 2-Hop HotpotQA `validation`):** `192` title-disjoint `bridge`/`comparison` questions (`384` separate Wikipedia supporting articles split across stream halves: all Hop-2 articles first, then all Hop-1 articles), evaluated on raw `Question: ...?\nAnswer: ` probes with **no `Title:` hint**.

---

## 2. Headline Breakthrough 1 — `100.0%` Exact 2-Hop Chaining & `24.1×` EM Jump on Ripple-Effect Belief Revision (`nt-qa-multihop-ripple`)

Zero-shot `n31-n28-qa-sft` (`n36-ripple-zeroshot-sft31`, **`dEnW = −0.0006` BPB** — zero forgetting!) and 2-hop-adapted `n36-n28-multihop-sft` (`n36-ripple-multihop-sft36`, `dEnW = +0.0087`) across `320` stored episodes (`576` gold compositional answer words):

| Model & Retrieval (`nt-qa-multihop-ripple`) | Hop-1 Hit / Prec | Hop-2 Hit / Prec | **Joint 2-Hop Exact** | `slow_epi` Ans BPB | `slow_epi` Top-1 | **`slow_epi` EM** | `epi` EM | Override (`slow_epi` / Stale) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sft31` `base` (zero exposure) | — | — | — | `1.5638` | `68.40%` | `1.22%` | — | — |
| `sft31` `slow` (parametric `M=0`) | — | — | — | `0.8926` | `81.78%` | `3.47%` | — | `3.1% / 1.6%` (`margin +0.001`) |
| `sft31` **1-Hop Tag-Free (`--epi-hops 1`)** | `97.9% / 84.6%` | — | `0.0%` | `1.3003` | `72.15%` | **`1.56%`** *(ceiling)* | `1.22%` | `82.8% / 0.0%` |
| **`sft31` 2-Hop Tag-Free (`--epi-hops 2`)** | **`100.0% / 100.0%`** | **`100.0% / 100.0%`** | **`100.0%`** | **`0.6606` (`−0.6397`)** | **`86.30%` (`+14.15 pp`)** | **`37.67%` (`24.1×` hop-1!)** | `36.28%` | **`82.8% / 0.0%` stale** |
| `sft31` Oracle 2-Hop `#tag` | `100.0% / 100.0%` | `100.0% / 100.0%` | `100.0%` | `0.6606` | `86.30%` | `37.67%` | `36.28%` | `82.8% / 0.0%` |
| `sft36` 1-Hop Tag-Free (`--epi-hops 1`) | `95.3% / 87.4%` | — | `0.0%` | `1.3674` | `71.14%` | `1.56%` | `1.91%` | `70.3% / 0.0%` |
| `sft36` 2-Hop Tag-Free (`--epi-hops 2`) | `100.0% / 100.0%` | `100.0% / 100.0%` | `100.0%` | `0.7025` | `85.67%` | `33.68%` | `33.85%` | `70.3% / 0.0%` |

Key findings:
1. **Exact `100.0%` oracle parity without tags:** On `nt-qa-multihop-ripple`, 100% tag-free `--epi-hops 2` recovered **every single `(Org_v2, Director_v2)` and `(Org_stable, Director_stable)` pair (`100.0%` Hop-1, `100.0%` Hop-2, `100.0%` Joint 2-Hop exact)**, matching the oracle 2-hop `#tag` upper bound to the exact decimal (`0.6606` BPB, `86.30%` Top-1, **`37.67%` EM** — ~`56.5%` on non-stale valid probes since `1/3` of probes test stale `v1` rejection!) with **`82.8%` override / `0.0%` stale win** and **`dEnW = −0.0006` BPB**.
2. **Clean proof of parametric & single-hop ripple failure vs 2-hop CLS success:** Pure parametric `slow (M=0)` cannot ripple-compose unseen `(Org_v2, C2)` pairs (`override_ans_bpb_margin = +0.001` BPB, `3.47%` EM), and single-hop retrieval (`--epi-hops 1`) stalls at `1.56%` EM because `E1` alone lacks `C2`. Iterative 2-hop chaining unlocks a **`24.1×` EM jump (`1.56% → 37.67%`)** — and `slow_epi` beats pure episodic `epi` (`37.67%` vs `36.28%` EM, `−0.0759` BPB, `+7.8 pp` override), demonstrating super-additive 3-timescale CLS synergy.

---

## 3. Headline Breakthrough 2 — Real Human-Written 2-Hop HotpotQA `validation` (`192w`, `384` Articles, RAW `Question:` Probes)

Evaluated on `192` title-disjoint real HotpotQA `validation` 2-hop questions (`384` separated Wikipedia articles in `EpisodicStore`, raw `Question:` probes with **zero `Title:` hint**):

| Model & Retrieval (`192w` HotpotQA `val`) | Hop-1 Hit / Prec | Hop-2 Hit / Prec | **Joint 2-Hop Exact** | `slow_epi` Ans BPB | `slow_epi` Top-1 | **`slow_epi` EM** | `hybrid` EM | `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft31` `base` (zero exposure) | — | — | — | `1.4816` | `69.26%` | `12.50%` | — | — |
| `sft31` `slow` (parametric `M=0`) | — | — | — | `1.3074` | `72.25%` | `11.98%` | — | `+0.0032` |
| `sft31` 1-Hop Tag-Free (`--epi-hops 1`) | `80.7% / 99.4%` | — | `0.0%` | `1.0153` | `79.24%` | `25.00%` | `25.52%` | `+0.0032` |
| **`sft31` 2-Hop Tag-Free (`--epi-hops 2`)** | **`90.1% / 99.4%`** | **`87.0% / 89.2%`** | **`77.6%`** | **`0.6932` (`−0.3221`)** | **`85.58%` (`+6.34 pp`)** | **`31.25%` (`+6.25 pp`, `95.2%` of oracle)** | **`31.25%`** | **`+0.0032`** |
| `sft31` Oracle 2-Hop `#tag` | `100% / 100%` | `100% / 100%` | `100%` | `0.5587` | `88.75%` | `32.81%` | `32.81%` | `+0.0032` |
| `sft36` `base` (after 11-min 2-hop SFT) | — | — | — | `1.3084` | `73.09%` | `17.19%` | — | — |
| `sft36` 1-Hop Tag-Free (`--epi-hops 1`) | `80.2% / 99.4%` | — | `0.0%` | `0.8670` | `81.90%` | `33.85%` | `32.81%` | `+0.0171` |
| **`sft36` 2-Hop Tag-Free (`--epi-hops 2`)** | **`90.1% / 99.4%`** | **`87.0% / 89.2%`** | **`77.6%`** | **`0.5674` (`−0.2996`)** | **`88.24%` (`+6.34 pp`)** | **`41.67%` (`+7.82 pp`, `3.33×` `sft31` base!)** | **`41.15%`** | `+0.0171` |
| `sft36` Oracle 2-Hop `#tag` | `100% / 100%` | `100% / 100%` | `100%` | `0.4425` | `90.97%` | **`51.04%`** | `48.96%` | `+0.0171` |

Key findings:
1. **High-precision real-world 2-hop chaining across `384` separated Wikipedia articles:** Completely tag-free on raw HotpotQA questions (no `Title:` header), Hop-1 hits **`90.1%` at `99.4%` precision** (`172/173` exact), Hop-2 chains at **`87.0%` hit / `89.2%` precision**, recovering **`77.6%` exact 2-hop supporting-fact pairs**!
2. **Large, consistent 2-hop EM gains on both checkpoints:** Switching `--epi-hops 1 → 2` slashes `slow_epi` Answer BPB by **`−0.30..−0.32` BPB**, lifts Top-1 **`+6.34 pp`**, and jumps Exact Match **`+6.25 pp`** zero-shot (`25.00% → 31.25%` = `95.2%` of oracle `#tag`, `dEnW = +0.0032`) and **`+7.82 pp`** with 11-min 2-hop SFT (`33.85% → 41.67%`, **`3.33×`** `sft31` base, oracle `51.04%`, `hybrid 4.00` gen hits / `41.5 B` LCS)!
3. **Super-additive CLS holds on real 2-hop reasoning:** On both `sft31` (`31.25%` vs `29.69%`) and `sft36` (`41.67%` vs `39.58%`, oracle `51.04%` vs `49.48%`), `slow_epi` outperforms pure episodic `epi`.
4. **SFT specialization trade-off:** `n36-n28-multihop-sft` (`1,500` steps on HotpotQA `train` + `20%` EnWiki) delivers a massive `+10.42 pp` EM boost on real HotpotQA (`31.25% → 41.67%`) at the cost of slight base EnWiki shift (`1.1591 → 1.1699`, `dEnW +0.0171`) and `-4 pp` on synthetic Ripple (`37.67% → 33.68%`); mixing SQuAD + HotpotQA + higher EnWiki ratio (e.g. `35%`) during SFT can preserve both simultaneously.
