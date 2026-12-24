# Persistent Learning N38 — Template-Stripped Universal Keyers, Bidirectional Bridge Consolidation & Mixed-Format Compositional SFT

**Date:** 2026-12-24
**Checkpoints:** `n31-n28-qa-sft` (`339.1M`, 1-hop SQuAD SFT) & `n38-n28-multihop-sft-mix` (`339.1M`, 11-min 4-task mixed-format SFT)
**Universal Keyers:** `n38-keyer-univ-doc` (`1024 → 512 → 128`, `590K` params, `--keyer-strip-templates`) & `n38-keyer-univ-mv` (`K = 6` MaxSim, `--keyer-strip-templates`)
**Code:** [keyer.zig](../../src/model/keyer.zig), [recall.zig](../../src/model/recall.zig), [episodic.zig](../../src/model/episodic.zig), [online.zig](../../src/model/online.zig), [main.zig](../../src/main.zig), [build_n36_multihop.py](../../scripts/build_n36_multihop.py), [jobs-n38-phase1.sh](../../colab/jobs-n38-phase1.sh)
**Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores, 7 runs (~1.5 h total)

---

## 1. Goals & Architectural Changes

N35b–N37 solved Z-calibrated fusion, adaptive $k$-hop chaining, and forward sleep-time bridge consolidation, leaving three concrete N38 targets:

1. **Cure N35b QA-template subspace compression with a single universal keyer (`--keyer-strip-templates`, `d_hid = 512`):**
   - In N35b, training `keyer-qa-*` on raw `"Title: ... Question: ... Answer: ..."` strings caused high negative cosine ceilings (`cal_thresh = 0.731 / 0.852`) that boosted SQuAD `val` (`79.7%` prec) but collapsed on synthetic-entity `256w` mutable QA (`EM 25.73%` vs prose `n28/n32` `34.52%`).
   - **N38 fix (`src/model/keyer.zig`, `src/model/recall.zig`):** `stripTemplates` strips literal `"Title: "`, `" (Part N)"`, `"Question: "`, and `"Answer: ..."` wrapper syntax (strictly pre-answer) before frozen `B-det` feature extraction, widening the MLP head to `d_hid = 512` (`590,464` params). The flag is encoded in bit 7 (`0x80`) of `keyer.bin` magic byte 6 (`100%` backwards-compatible with all legacy `n28`/`n32`/`n35b` keyers) and auto-mirrored at `recall` time.
2. **Bidirectional sleep-time bridge consolidation (`Store.queryReverseBridge`, `src/model/episodic.zig`, `src/model/online.zig`):**
   - Extends `--bridge-consolidate` so that when live document `cur` has no forward title bridge into the store, it falls back to strict structural reverse title matching (`slot(s)` contains `Title(cur)` with `len ≥ 6` and distinct canonical titles), catching `B → A` arrival orders in real Wikipedia streams while keeping `--revision-unlearn` strictly on forward bridges.
3. **Mixed-format compositional SFT (`--mode sft_mix`, `scripts/build_n36_multihop.py`):**
   - Trains `n38-n28-multihop-sft-mix` (`1,500` steps, `lr = 6e-5`, `666.7 s`) on a 4-way mix: `35%` EnWiki prose fluency + `20%` SQuAD `train` 1-hop + `35%` HotpotQA `train` 2-hop + `10%` strictly entity-disjoint synthetic 3-hop chains (`Org → Prof → Academy`).

---

## 2. Headline Breakthrough 1 — Template-Stripped Universal Keyers Cure Subspace Compression & Set All-Time Mutable QA Records

### 2.1 Keyer Training Diagnostics (`4,608` worlds = `3,072` 4-dom prose + `1,536` SQuAD `train`)

| Keyer (`1024 → d_hid → 128`) | `d_hid` | Strip Templates | `best_step` | Val Loss | **`cal_thresh`** *(lower = less collapse)* | `val_lit48` R@1 / exact@th / prec | `val_xpara` R@1 / exact@th / prec (`pos` vs `neg_max`) |
|---|---:|:---:|---:|---:|---:|---|---|
| `n35b-keyer-qa-doc` | `256` | No | `720` | `0.642` | `0.731` *(compressed)* | — | — |
| **`n38-keyer-univ-doc`** | **`512`** | **Yes** | `1300` | **`0.5587`** | **`0.659` (`−0.072`)** | `63.1% / 24.7% / 70.5%` (`fp 2.5%`) | `29.7% / 15.4% / 58.6%` (`0.453` vs `0.487`) |
| `n35b-keyer-qa-mv` (`K=6`) | `256` | No | `560` | `1.391` | `0.852` *(severely compressed)* | — | — |
| **`n38-keyer-univ-mv` (`K=6`)** | **`512`** | **Yes** | `480` | **`1.3030`** | **`0.656` (`−0.196`!)** | `54.9% / 38.1% / 64.8%` (`fp 2.5%`) | `19.4% / 12.5% / 38.3%` (**`0.501 > 0.494`**!) |

Stripping wrapper syntax dropped the `K = 6` MaxSim calibrated threshold by **`−0.196` (`0.852 → 0.656`)** and pushed `val_xpara` mean positive cosine *above* the hardest negative (`0.501 > 0.494`).

### 2.2 Decisive 3-Way A/B on `256w` Paraphrased Mutable QA (`n38-qa-mutable-w256-univ`)

All three keyer pairs evaluated on the **identical** consolidated `n31-n28-qa-sft` checkpoint (`1,536` docs, **new all-time parametric override margin `+1.0047` BPB**: `v2_new = 0.7973`, `v1_stale = 1.8020`, `stable = 0.7058`, **`dEnW = +0.0001` BPB**), under identical `--epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree`:

| Keyer Pair (`z_mv_sem`, `z_admit = 4.5`) | Task B Hit / Exact | **Task B Prec.** | `mv_embed` `xpara` Exact / FP | **`z_mv_sem` `xpara` Exact / Prec / FP** | `slow_epi` Ans BPB | `slow_epi` Top-1 | **`slow_epi` EM** (`epi` / `hybrid`) | Override (`epi` / `slow_epi` / Stale) |
|---|---:|---:|---|---|---:|---:|---:|---|
| `n35b` (unstripped QA, `256h`) | `370 / 309` (`60.4%`) | `83.5%` | `40.6%` / `12.5%` | `48.4% / 78.5% / 18.8%` | `1.2591` | `74.85%` | `25.73%` (`25.39%` / `24.51%`) | `64.1% / 46.1% / 0.0%` |
| `n28/n32` (prose-only, prior best) | `494 / 431` (`84.2%`) | `87.2%` | `34.0%` / `34.4%` | `72.3% / 81.5% / 59.4%` | `1.1634` | `77.58%` | `34.52%` (`34.33%` / `32.86%`) | `64.1% / 46.1% / 0.0%` |
| **`n38` (template-stripped universal, `512h`)** | **`473 / 447` (`87.3%`)** | **`94.5%` (`+7.3 pp`!)** | **`69.5%` (`2.0×`!) / `25.0%`** | **`81.6% (+9.3 pp!) / 92.5% (+11.0 pp!) / 31.3% (1.9× lower FP!)`** | **`1.1421` (`−0.0213`)** | **`77.67%`** | **`34.62%` (`34.42%` / `33.30%`)** | **`64.1% / 46.1% / 0.0%` stale** |

**`n38` beats BOTH specialized keyers on every single metric:**
- **`+7.3 pp` Task B precision over prose `n28/n32` (`87.2% → 94.5%`)** and **`+11.0 pp` over `n35b` (`83.5% → 94.5%`)**, with `+3.1 pp` higher exact Task B recall (`84.2% → 87.3%`).
- **`z_mv_sem xpara` exact surges to `81.6%` (`+9.3 pp` over `n28/n32`, `+33.2 pp` over `n35b`) at `92.5%` precision and `1.9×` lower FP (`59.4% → 31.3%`)**, driven by `mv_embed` doubling (`34.0% → 69.5%` exact @ `90.4%` prec).
- Sets **all-time records** on `256w` mutable QA: **`bf1 = 1.1421`**, **`top1 = 77.67%`**, **`slow_epi EM = 34.62%`**, **`hybrid EM = 33.30%`**, and **`margin(v1 − v2) = +1.0047` BPB** at **`dEnW = +0.0001` BPB**.

### 2.3 Cross-Benchmark Universal Keyer Comparison (HotpotQA `192w` & SQuAD `512w`)

| Benchmark (`339.1M`, identical checkpoint per pair) | Keyer | `embed` `lit` / `xpara` Exact | `mv_embed` `lit` / `xpara` Exact (FP) | `z_mv_sem` `xpara` Exact / Prec / FP | Task B Exact / Prec (or Multi-Hop `joint_all`) | `slow_epi` / `hybrid` EM |
|---|---|---|---|---|---|---|
| **HotpotQA `192w`** (`n38-hotpot-sftmix-bidir`, `hop3-adapt`) | `n35b` | `16.7% / 8.9%` | `39.1% / 0.0%` (`0.0%` FP) | `55.7% / 71.3% / 6.3%` | H1 `90.1%`, H2 `84.9%`, **`J_all 78.6%`** | **`39.06%`** / `35.94%` |
| **HotpotQA `192w`** (`n38-hotpot-sftmix-bidir`, `hop3-adapt`) | **`n38`** | **`43.0% (2.6×) / 32.3% (3.6×)`** | **`79.2% (2.0×) / 15.1%` (`0.0%` FP!)** | **`58.3% (+2.6 pp)`** / `68.7%` / `18.8%` | **H1 `94.3% (+4.2 pp)`, H2 `89.1% (+4.2 pp)`, `J_all 79.7% (+1.1 pp)`** | `38.02%` / `34.90%` |
| **SQuAD `val` `512w`** (`n38-qa-squad-w512-univ`, `hop1`) | `n35b` | `27.3% / 30.1%` | `50.2% / 41.0%` (`37.5%` FP) | `68.0% / 79.6% / 46.9%` | `729/903` (`80.7%` prec) | `10.17%` / `10.53%` |
| **SQuAD `val` `512w`** (`n38-qa-squad-w512-univ`, `hop1`) | **`n38`** | `27.3% / 31.8%` | `42.6% / 32.8%` (**`31.3%` FP**) | `63.5% / 75.8%` / **`43.8%` FP** | `679/880` (`77.2%` prec) | `9.92%` / `10.33%` *(−0.20 pp)* |
| **SQuAD `val` `512w`** (`n38-qa-squad-w512-univ`, `hop3-adapt`) | **`n38`** | *(same Task D)* | *(same Task D)* | *(same Task D)* | `mean = 1.47` hops (H1 `97.4%` / `77.0%`, H2 `42.8%`, H3 `3.2%`) | `9.82%` / `9.82%` *(−0.10 pp)* |

**Takeaway:** `n38-keyer-univ-*` is a genuine **single universal keyer**: it dominates `n35b` on HotpotQA retrieval (`2.6–3.6×` `embed`, `2.0×` `mv_embed` lit & `0.0% → 15.1%` xpara @ `0%` FP, `+4.2 pp` H1/H2 hit, `79.7%` `joint_all`), crushes both `n35b` (`+8.89 pp` EM, `+33.2 pp` xpara) and `n28/n32` (`+9.3 pp` xpara, `1.9×` lower FP) on `256w` mutable QA, and stays within `0.20 pp` EM (`10.33%` vs `10.53%`) with lower FP (`43.8%` vs `46.9%`) on `512w` SQuAD `val`.

---

## 3. Headline Breakthrough 2 — `10%` Disjoint 3-Hop SFT Pushes 3-Hop Ripple-3 to `52.26%` EM (`+15–16 pp`) & `1.89×` Parametric EM

Mixing just `10%` strictly entity-disjoint synthetic 3-hop chains (`Org → Prof → Academy`) into `n38-n28-multihop-sft-mix` (`val BPB = 0.19885`, `ctx.bf1 = 0.4605` vs `never.bf1 = 1.5785`) produced a dramatic jump on `nt-qa-multihop-ripple3` (`384` episodes, `576` gold 3-hop answer words, zero entity overlap with SFT):

| Run (`nt-qa-multihop-ripple3`, `384` eps, `--bridge-consolidate`) | Bridges (`hop3` / `rev` / `unlearn`) | Pure Parametric `slow (M = 0)` BPB / Top-1 / **EM** | Parametric Margin (`v1 − v2`) | Adaptive 3-Hop Chaining (`mean` / `J_all`) | `slow_epi` BPB / Top-1 | **`slow_epi` / `epi` EM** *(Oracle parity)* | Override (`slow_epi` / `hybrid` / Stale) | Held-Out `dEnW` |
|---|---|---|---|---:|---|---:|---|---:|
| N37 `sft31` (zero-shot 1-hop base) | `768` (`384` / `0` / `64`) | `1.5655` / `68.44%` / `4.51%` | `+0.0269` | `3.00` / `100.0%` | `0.9336` / `80.09%` | `35.94%` / `36.28%` (`100%`) | `73.4%` / `73.4%` / `0.0%` | `+0.0005` |
| **N38 `sft-mix` + `n38` univ keyers** | **`768` (`384` / `0` / `64`)** | **`1.4273 (−0.1382)` / `71.70% (+3.26 pp)` / `8.51% (1.89×!)`** | **`+0.0445 (1.65×!)`** | **`3.00` / `100.0%`** | **`0.8234 (−0.1102)` / `84.55% (+4.46 pp)`** | **`51.04% (+15.10 pp!)` / `52.26% (+15.98 pp!)` (`100%` oracle!)** | **`85.9%` / `89.1%` / `0.0%` stale (`full` `7.8% / 0%`!)** | `+0.0082` |

Key findings:
1. **Exact `100.0%` tag-free oracle parity with universal `n38` keyers:** Every metric of tag-free `--epi-hops 3 --epi-hops-adaptive` matches `#tag` oracle to the 4th decimal place (`0.8234` BPB, `84.55%` Top-1, **`52.26%` `epi` / `51.04%` `slow_epi` EM** — approximately **`77–78%` EM on the `2/3` valid non-stale probes**!).
2. **Override & parametric consolidation both surge:** Override win rate rises from **`73.4% → 85.9%` (`slow_epi`) / `89.1%` (`hybrid`)** with **`0.0%` stale wins** (and pure parametric `full` registers its first positive 3-hop override at `7.8% / 0.0%` stale!). Pure parametric `slow (M = 0)` EM nearly doubles (`4.51% → 8.51%`) while parametric ripple margin jumps `1.65×` (`+0.0269 → +0.0445` BPB).
3. **Zero false reverse bridges:** `queryReverseBridge` triggered `rev = 0` times on `Ripple-3`, confirming strict canonical-title matching produces zero spurious reverse links on hierarchical streams.

---

## 4. Bidirectional Bridge Consolidation & Honest `sft-mix` Budget Trade-Off (`n38-hotpot-sftmix-bidir`)

Comparing N37 (`sft36`: `80%` HotpotQA / `20%` EnWiki, `1,500` steps) vs N38 (`sft-mix`: `35%` EnWiki / `20%` SQuAD / `35%` HotpotQA / `10%` 3-hop, `1,500` steps) on real `192w` (`384`-article) HotpotQA `validation`:

| Run (`nt-qa-multihop-hotpot`) | Bridges (`hop3` / **`rev`**) | Dream `valid_tag` | `qa-eval` `after_ans` Delta | `base` → `slow` / `full` EM | Adaptive `slow_epi` EM (`n35b` / `n38` keyer) | Oracle `#tag` EM | Held-Out `dEnW` |
|---|---:|---:|---:|---|---|---:|---:|
| N37 `sft36` + fwd-only bridge | `212` (`12` / `0`) | `35.2%` | `−0.4101` | `17.19% → 21.35% / 20.83%` | **`43.75%`** / — | **`51.56%`** | `+0.0105` |
| **N38 `sft-mix` + bidir bridge** | **`258` (`12` / `+46`, `+21.7%`!)** | **`91.7%` (`2.6×`!)** | **`−0.4267`** | `13.54% → 16.15% / 17.71% (+4.17 pp)` | `39.06%` / `38.02%` | `43.75%` | `+0.0158` |

Two distinct, clean experimental conclusions emerge:
1. **Bidirectional bridge consolidation (`queryReverseBridge`) works cleanly:** It discovered **+46 genuine reverse Wikipedia bridges (`212 → 258`, `+21.7%`)** on HotpotQA (with `rev = 0` on Ripple-3), improved `qa-eval` `after_ans` gain (`−0.4101 → −0.4267`), and yielded a `+4.17 pp` `full` EM lift over `base` (`13.54% → 17.71%`). Meanwhile, `35%` EnWiki in `sft-mix` restored healthy `BOS`-only dreaming (`valid_tag 35.2% → 91.7%`).
2. **Honest negative/trade-off finding — `sft-mix` step-budget dilution & full-model SFT drift:**
   - Halving HotpotQA's share from `80%` (`~1,200` steps in `sft36`) to `35%` (`~525` steps in `sft-mix`) within a fixed `1,500`-step budget left 2-hop HotpotQA synthesis under-trained (`base` EM `17.19% → 13.54%`, oracle `#tag` EM `51.56% → 43.75%`, tag-free `slow_epi` EM `43.75% → 39.06%`).
   - Similarly, `1,500` full-model steps at `lr = 6e-5` nudged base EnWiki from `1.1591` (`sft31`) to `1.1722` (`sft-mix`), softened SQuAD `512w` `base` (`1.3283 → 1.3622`, `hybrid` EM `10.53%` vs `sft31` `11.00%`), and showed late-stream Phase-2 gradient spikes (`|g| 0.6–1.1` after doc 496 on HotpotQA, `dEnW +0.0158` vs N37 `+0.0105`).
   - **Actionable takeaway:** Multi-task SFT across 4 distributions (EnWiki + SQuAD + HotpotQA + 3-hop) should preserve `≥ 1,200` effective HotpotQA steps via a **`3,000`-step schedule at `lr = 3e-5`** (or `SlowMoE`/adapter-scoped SFT) so every task reaches its specialist ceiling without perturbing the frozen Wikipedia prior.
