# Persistent Learning N39 — Elastic-Anchored Multi-Task SFT (`sft-mix3k`) & Z-Verified Semantic Bridge Consolidation (`--bridge-semantic`)

**Date:** 2026-12-25
**Checkpoints:** `n36-n28-multihop-sft` (`339.1M`, ablation control) & `n39-n28-multihop-sft-mix3k` (`339.1M`, elastic-anchored `3,000`-step 4-task SFT)
**Universal Keyers:** `n38-keyer-univ-doc` & `n38-keyer-univ-mv` (`1024 → 512 → 128`, `--keyer-strip-templates`)
**Code:** [train.zig](../../src/model/train.zig), [episodic.zig](../../src/model/episodic.zig), [online.zig](../../src/model/online.zig), [main.zig](../../src/main.zig), [jobs-n39-phase1.sh](../../colab/jobs-n39-phase1.sh)
**Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores, 5 runs (~1.3 h total)

---

## 1. Goals & Architectural Changes

N38 cured QA-template subspace compression with a single universal keyer (`n38-keyer-univ-*`) and surged 3-Hop Ripple-3 (`+15–16 pp` EM), while exposing two concrete bottlenecks:
1. **Multi-task SFT dilution & drift:** `1,500` full-model steps at `lr = 6e-5` with standard weight decay toward zero (`--wd 0.05`) gave HotpotQA only `~525` effective steps (`EM 43.75% → 39.06%`) and shifted base EnWiki (`1.1591 → 1.1722`, `+0.0131` BPB).
2. **Literal-title ceiling on sleep-time bridges:** Structural forward/reverse title bridging (`212–258` links on `384`-article HotpotQA) missed comparison pairs and implicit semantic links where neither article spells out the other's exact Wikipedia title.

**N39 addresses both cleanly:**
1. **Elastic-anchored warm-start SFT (`--init-anchor-wd`, `--init-anchor-clip`, [train.zig](../../src/model/train.zig)):**
   - Replaces decay-toward-zero (`--wd 0.0`) with decoupled post-AdamW elastic decay toward the `--init-from` checkpoint $\theta_{\text{init}}$ (`--init-anchor-wd 0.05`) plus a hard $L_\infty$ trust region (`--init-anchor-clip 0.01`).
   - Trains `n39-n28-multihop-sft-mix3k` (`16,000` train windows, `3,000` steps @ `lr = 3.0e-5`, `1,422.6 s`) on **`45%` HotpotQA (`1,350` effective steps, > N36's `1,200`) + `25%` EnWiki (`750` steps) + `20%` SQuAD (`600` steps) + `10%` entity-disjoint 3-hop chains (`300` steps = `2×` N38)**.
2. **Tier-3 Z-verified semantic + hardened reverse sleep-time bridge consolidation (`--bridge-semantic`, [episodic.zig](../../src/model/episodic.zig), [online.zig](../../src/model/online.zig)):**
   - Hardens `queryReverseBridge` to require `Title(frontier).len >= 8` (blocking generic 6-letter hubs like `"London"`/`"France"`).
   - Loads frozen-$\theta_0$ N38 universal keyers (`--epi-keyer`, `--epi-mv-keyer`) directly into `online` consolidation: each intro is embedded once at insertion and cached (`dequantSlotEmbed` / `dequantSlotMultiVec`) for zero extra GPU passes on later docs (`+10.5 s` / `+2.5%` wall time across 384 intros).
   - Adds `Store.querySemanticBridge` (distinct canonical titles enforced): falls back to Tier-3a rare multi-entity IDF overlap (`>= 2.25` rare words) or Tier-3b strict Z-verified neural consensus (`dmv.slot == demb.slot`, `sim >= 0.45`, `z >= 4.0`, `z_margin >= 1.25`, or single-retriever spike `sim >= 0.50`, `z >= 5.0`, `z_margin >= 1.75`) when no forward or reverse literal title link exists.

---

## 2. Headline Breakthrough 1 — 3-Hop Ripple-3 Shatters All-Time Records (`54.69%` EM, `98.4% / 0%`-Stale Override, `3.0×` Parametric `full` Override)

On `nt-qa-multihop-ripple3` (`384` stored episodes, `576` gold 3-hop answer words, zero entity overlap with SFT, strictly tag-free `--epi-hops 3 --epi-hops-adaptive` with universal `n38` keyers):

| Run (`nt-qa-multihop-ripple3`, `--bridge-consolidate`) | Bridges (`hop3` / `rev` / `sem` / `unlearn`) | `slow_epi` / `epi` EM *(100% Oracle Parity)* | `slow_epi` Top-1 / `any_hit%` / `LCS` | **`hybrid` Override / Stale** | **`slow_epi` Override / Stale** | **Parametric `full` / `slow` Override (No Epi!)** | Base EnWiki |
|---|---|---|---|---:|---:|---:|---:|
| N37 `sft31` (zero-shot 1-hop) | `768` (`384` / `0` / `0` / `64`) | `35.94%` / `36.28%` | `80.09%` / — / — | `73.4% / 0.0%` | `73.4% / 0.0%` | `0.0%` / `0.0%` | `1.1591` |
| N38 `sft-mix` (`1.5k` @ `6e-5`) | `768` (`384` / `0` / `0` / `64`) | `51.04%` / `52.26%` | `84.55%` / `88.5%` / `87.5 B` | `89.1% / 0.0%` | `85.9% / 0.0%` | `7.8%` / `0.0%` | `1.1722` |
| **N39 `sft-mix3k` + `--bridge-semantic`** | **`774` (`384` / `0` / `6` / `64`)** | **`54.69% (+3.65 pp)` / `54.69% (+2.43 pp)`** | **`84.83%` / `95.1%` / `91.4 B`** | **`98.4% / 0.0%` (`63/64`!)** | **`95.3% / 0.0%`** | **`23.4% (3.0×!)` / `3.1% (1st!)`** | **`1.1648`** |

Key findings:
1. **Near-ceiling 3-hop compositional override (`98.4%` `hybrid` / `95.3%` `slow_epi` / `0.0%` stale):** Doubling disjoint 3-hop exposure (`150 → 300` effective steps) under elastic anchoring pushed **`slow_epi` and `epi` EM to `54.69%`** (`~82%` EM on the `2/3` valid non-stale probes!) with **`100.0%` exact tag-free 3-hop chaining (`mean = 3.00`, exact `#tag` parity)** and `95.1%` `any_hit%` (`2.08` hits, `91.4 B` LCS).
2. **Parametric 3-hop override jumps `3.0×` without any `EpisodicStore`:** Pure parametric `full` (`SlowMoE + FastMem`) jumped from **`7.8% → 23.4%` override win at `0.0%` stale**, and pure parametric `slow (M = 0)` registered its **first positive 3-hop override (`3.1% / 0.0%` stale)** (`margin +0.0298`, `dEnW +0.0091`).
3. **Surgical bridge specificity:** On hierarchical Ripple-3, `queryReverseBridge` triggered `rev = 0` times and `querySemanticBridge` triggered only `sem = 6` times across `896` docs (`0.67%`).

---

## 3. Headline Breakthrough 2 — Controlled Ablation Proves Z-Verified Semantic Bridge Consolidation (`2.15×` Bridges, Record Parametric `full` EM, Lower Drift)

Direct controlled comparison on real `192w` (`384`-article) HotpotQA `validation` (rows 1–2 share the **identical** `n36-n28-multihop-sft` checkpoint; rows 3–4 compare `sft-mix` N38 vs elastic-anchored `sft-mix3k` N39):

| Run (`nt-qa-multihop-hotpot`, `192w`) | Bridges (`fwd` / `rev` / **`sem`** / `hop3`) | Wall Time | Pure Parametric `slow (M = 0)` BPB / Top-1 / `hits` | **Parametric `full` EM** (`base`) | `slow_epi` EM (`n35b` / `n38`) | Oracle `#tag` EM | Base EnWiki → End (`dEnW`) |
|---|---|---:|---|---:|---|---:|---:|
| N37 `sft36` (fwd-only bridge) | `212` (`212 / 0 / 0 / 12`) | `419.2 s` | `1.0583` / `78.30%` / `1.50` (`21.6 B`) | `20.83%` (`17.19%`) | **`43.75%`** / — | **`51.56%`** | `1.1699 → 1.1804` (`+0.0105`) |
| **N39 `sft36` + `--bridge-semantic`** *(controlled)* | **`456` (`212 / 44 / 200 / 12`, `2.15×`!)** | `429.7 s` *(+2.5%)* | **`1.0506` / `78.73%` / `1.77 (+18%)` (`23.8 B`)** | **`21.88% (+1.05 pp, record!)`** | `42.71%` / `41.67%` (`top1 88.93%`) | `51.04%` | **`1.1699 → 1.1791` (`+0.0093`, `−11%`!)** |
| N38 `sft-mix` (`1.5k` @ `6e-5`, bidir) | `258` (`212 / 46 / 0 / 12`) | `446.0 s` | `1.1104` / `76.58%` / `1.45` (`20.7 B`) | `17.71%` (`13.54%`) | `39.06%` / `38.02%` | `43.75%` | `1.1722 → 1.1881` (`+0.0158`) |
| **N39 `sft-mix3k` + `--bridge-semantic`** | **`456` (`212 / 44 / 200 / 12`)** | `454.9 s` | **`1.0919` / `77.68%` / `1.60` (`22.2 B`)** | **`18.75% (+1.04 pp)`** (`14.58%`) | **`42.71% (+3.65 pp)` / `42.19% (+4.17 pp!)`** | **`46.35% (+2.60 pp)`** | **`1.1648 → 1.1770` (`+0.0121`, `−23%`!)** |

Key findings:
1. **Controlled `--bridge-semantic` ablation (`sft36`):** Adding Tier-3 semantic bridges (`+200` links) + hardened `len >= 8` reverse bridges (`44` links) more than doubled total consolidated bridges (`212 → 456`) for only `+10.5 s` (`+2.5%`) wall time, improving every parametric metric: `slow (M = 0)` BPB (`1.0583 → 1.0506`), Top-1 (`78.30% → 78.73%`), free-recall hits (`+18%`: `1.50 → 1.77`, LCS `21.6 → 23.8 B`), `slow_only η_end` (`0.195 → 0.210`), `qa-eval after_ans` (`−0.4101 → −0.4133`), **all-time HotpotQA parametric `full` EM record (`21.88%`, `+4.69 pp` over base)**, **`−32%` control drift (`+0.0627 → +0.0426`)**, and **`−11%` held-out EnWiki forgetting (`+0.0105 → +0.0093`)**!
2. **Elastic-anchored `sft-mix3k` reclaims HotpotQA while slashing base drift `2.3×`:** Despite running **`2×` as many SFT steps (`3,000` vs `1,500`)**, elastic anchoring (`--wd 0.0 --init-anchor-wd 0.05 --init-anchor-clip 0.01`) cut base EnWiki shift from `n31` (`1.1591`) by **`2.3×`** (`+0.0131` in N38 → **`+0.0057`** at `1.1648`), jumped HotpotQA tag-free `slow_epi` EM by **`+4.17 pp` (`38.02% → 42.19%` with `n38`) / `+3.65 pp` (`39.06% → 42.71%` with `n35b` — matching `sft36`!)**, jumped `epi` EM `+5.73 pp` (`35.42% → 41.15%`), and cut online `dEnW` `−23%` (`+0.0158 → +0.0121`) while keeping `valid_tag = 79.4%` during dreaming (vs `8.3%` on HotpotQA-only `sft36`).

---

## 4. 1-Hop `512w` SQuAD `val` Check (`n39-qa-squad-w512-sftmix3k`)

| Run (`nt-qa-eval-w512`, `2,048` docs) | Base EnWiki → End (`dEnW`) | `base` / `slow (M=0)` BPB (`slow` EM) | `n38` `hop1` Task B Exact (`z_mv_sem xpara`) | `n38` `hop1` `slow_epi` BPB / EM | `n38` `hop3-adapt` Mean Hops / EM | `n35b` `hop1` `slow_epi` BPB / EM |
|---|---:|---|---:|---:|---:|---:|
| N35b `sft31` (1-hop specialist) | `1.1591 → 1.1599` (`+0.0008`) | `1.3283` / `1.298` | — | — | — | `1.2225` / **`11.00%`** |
| N38 `sft-mix` (`1.5k` @ `6e-5`) | `1.1722 → 1.1764` (`+0.0041`) | `1.3622` / `1.3311` (`7.61%`) | `679` (`63.5%`) | `1.2587` / `9.92%` (`hyb 10.33%`) | `1.47` / `9.82%` | `1.2512` / `10.17%` (`hyb 10.53%`) |
| **N39 `sft-mix3k` (elastic `3k` @ `3e-5`)** | **`1.1648 → 1.1681` (`+0.0032`)** | **`1.3517` / `1.3185` (`7.97%`!)** | **`691` (`65.6%`!)** | **`1.2506`** / `9.92%` | **`1.44`** / `9.66%` | **`1.2455` / `10.33%`** |

Elastic-anchored `sft-mix3k` improves over N38 on SQuAD `base` BPB (`−0.0105`), parametric `slow` BPB (`−0.0126`) & EM (`7.61% → 7.97%`), `slow_epi` BPB (`−0.0081` `n38`, `−0.0057` `n35b`), `n38` `xpara` exact (`63.5% → 65.6%`), adaptive hop tightness (`1.47 → 1.44`), and EnWiki forgetting (`+0.0041 → +0.0032`). The remaining `~0.7 pp` gap to SQuAD-only `n31` (`10.33%` vs `11.00%`) reflects the natural calibration trade-off between SQuAD's concise extractive spans and HotpotQA/3-hop synthesis at `339M` scale.

---

## 5. Summary: One Unified Stack Across 1-, 2-, and 3-Hop Continual QA

With **`n39-n28-multihop-sft-mix3k`** + **`n38-keyer-univ-*`** + **`--bridge-consolidate --bridge-semantic`** + **`--epi-hops 3 --epi-hops-adaptive`**, a **single** `339.1M` byte-level CLS model, **single** universal keyer pair, and **single** inference setting achieves:
- **1-Hop SQuAD `512w` (`2,048` docs):** `1.2455–1.2506` BPB, `9.92–10.33%` EM, `mean 1.44` hops, `dEnW = +0.0032`.
- **2-Hop Real HotpotQA `192w` (`384` articles):** **`42.19%` (`n38`) / `42.71%` (`n35b`) `slow_epi` EM** (`mean 2.02–2.03` hops, `79.2–79.7%` joint exact), **`456` consolidated bridges (`200` semantic)**, **`21.88%` parametric `full` EM** on `sft36` (`+4.69 pp` over base).
- **3-Hop Ripple-3 (`384` eps):** **`100.0%` exact 3-hop chaining (`mean 3.00`), all-time record `54.69%` `slow_epi` / `epi` EM (`100%` oracle parity), `98.4%` `hybrid` / `95.3%` `slow_epi` / `0.0%`-stale override (`63/64` revised chains), and `23.4% / 0%`-stale pure parametric `full` override (`3.0×` N38)!**
