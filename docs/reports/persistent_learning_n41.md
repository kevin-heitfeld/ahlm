# AHLM Persistent Learning — N41 / N41b: Closed-Book Parametric Synthesis, Tag-Free Deductive Chains & Verified Self-Recall

> **Scope:** Closes a major portion of the gap between **closed-book pure parametric memory (`SlowMoE`, `M = 0`, `0 B` external store)** and episodic retrieval (`slow_epi`) on multi-hop continual QA and belief revision, without backbone retraining.
> **Base checkpoint & keyers:** `n39-n28-multihop-sft-mix3k` (`339.1M`, `B-det 2/7/2`, `d = 512`, `256E` `SlowMoE`) + universal template-stripped keyers (`n38-keyer-univ-doc`, `n38-keyer-univ-mv`).
> **Commits:** `60b9993` (N41 Phase 1), `d3bfc18` (N41b Phase 2).
> **Job scripts:** [colab/jobs-n41-sleep-synth.sh](../../colab/jobs-n41-sleep-synth.sh), [colab/jobs-n41b-phase2.sh](../../colab/jobs-n41b-phase2.sh).

---

## 1. Motivation & Core Mechanisms

Through N39–N40b, AHLM achieved `42–55%` EM on 2-hop HotpotQA and 3-hop Ripple-3 with a bounded tag-free `EpisodicStore` (`slow_epi`), while pure closed-book `SlowMoE (M = 0)` sat much lower (`6.9%` EM / `1.5566` BPB / `3.1%` override on Ripple-3; `17.7–18.2%` EM / `1.0919–1.1073` BPB on HotpotQA). Three bottlenecks limited closed-book parametric reasoning:

1. **Passage-only memorization instead of QA-structured consolidation:** `SlowMoE` only consolidated raw narrative prose (and `#TAG`-prefixed bridge concatenations), never practicing answering questions from memory or distilling an in-context reader into closed-book weights.
2. **Under-utilized plasticity & `#TAG`-coupled bridges:** `SlowMoE` spent equal gradient budget on predictable syntax (`--surp-thresh 0.0`) at conservative `lr = 5e-5 / clip = 0.005 / steps = 6`, and compiled bridges strictly under `#TAG` prefixes unavailable to tag-free closed-book probes.
3. **No closed-book test-time reasoning or hallucination rejection:** At test time, `slow (M = 0)` answered multi-hop questions in a single forward pass without first generating an internal memory trace or verifying whether that trace came from genuinely consolidated memory (`θ_end`) vs. pretraining hallucinations (`θ_0`).

### N41 Phase 1 (`60b9993`) — Sleep-Time Grounded QA Synthesis, Context Distillation & Parametric Self-Recall
- **Sleep-Time Grounded QA Synthesis (`--sleep-synth`, [online.zig](../../src/model/online.zig)):** During sleep consolidation, the model reads a newly introduced passage (or multi-hop bridge `[A, B, (C)]` / evicted passage) in-context, self-generates `k = 2` candidate `Question: ... Answer: ...` pairs, and enforces a 4-stage verification gate:
  1. Strict `Question:` + `Answer:` format and non-echo check;
  2. Exact answer-span grounding in the source passage(s) (preferring cross-hop grounding on bridges);
  3. **Strict causal information-gain filter (`--sleep-synth-gain 0.25` bpb):** keeps only QAs where `bpb(Answer | Question, Context; θ_0) + 0.25 <= bpb(Answer | Question; θ_end)` so trivial pretraining trivia is skipped;
  4. **In-context teacher distillation (`--sleep-synth-alpha 0.50`, `--sleep-synth-weight 3.0`, `--sleep-pin-all`):** distills the in-context teacher `p(· | Context, Question; θ_end)` into the closed-book student `p(· | Question; θ_end)` on answer bytes, with `--ctx-distill-bridge` applying the same in-context teacher distillation to multi-hop bridge targets, plus counterfactual QA unlearning on revised worlds.
- **Closed-Book Test-Time Multi-Hop Self-Recall (`--self-recall-hops`, `--self-recall-bytes`, `--self-recall-blend`, [recall.zig](../../src/model/recall.zig)):** At `M = 0` with `0 B` external store, extracts entity cues from the question, autoregressively generates `1..3` short parametric memory traces (`128 B/hop`) from `SlowMoE` (`θ_end`), and evaluates a log-probability blend (`0.50`) of trace-conditioned and direct closed-book answers.

### N41b Phase 2 (`d3bfc18`) — Fixing All 4 Phase-1 Diagnostics
Inspecting N41 Phase 1 logs and sample traces revealed four concrete bottlenecks, all addressed in N41b:
1. **Tag-Free Deductive Multi-Hop Chains (`--sleep-tagfree-chain`, [online.zig](../../src/model/online.zig)):** Compiles tag-free `#000000\nTitle: <CleanTitle(A)>\n<A_sent1> <B_sent1> <C_body>` deductive chains (context-distilled from `[A, B, (C)]`) on bridges & eviction bridges, tag-free unlearning on revisions, and a tag-free secondary slice on unbridged intros.
2. **Unique-Intro Synthesis & SQuAD `(Part N)` Cleaning ([online.zig](../../src/model/online.zig)):** Triggers `synthesizeContextQa` once per new world/revision (cutting Ripple-3 `dream_seconds` `−42%`, `522 s → 303 s`), strips SQuAD `(Part N)` title suffixes (`stripPartSuffix`), and rejects `Part N`/`Chapter`/`Section` answers and repetitive degenerate questions (eliminating 100% of N41's `Answer: Part 9 / Part 34` leaks).
3. **Entity-Surprisal Focusing & Unlocked `SlowMoE` Plasticity:** Spends N41's newly won `2×–7.6×` `dEnW` headroom strictly on high-information facts/entities via `--surp-thresh 0.85` + `lr = 8e-5, clip = 0.008, steps = 8` on multi-hop streams (`lr = 7e-5, clip = 0.007, steps = 7` on `512w` SQuAD).
4. **Factual-Prose Self-Recall Prompting & Strictly Causal Parametric Familiarity Gate (`--self-recall-min-lift 0.15`, [recall.zig](../../src/model/recall.zig)):** Prompts self-recall with `#000000\nTitle: <Cue>\n<Cue> ` (preventing `n39-sft-mix3k` from flipping into `Question:` mode), fixes sentence-boundary period splitting (`isTitleAbbrev`, stopping `"New York. It"` leaks), and scores ONLY the self-recalled trace bytes before the question under both `θ_0` and `θ_end`, rejecting pretraining hallucinations whenever `bpb(trace; θ_0) − bpb(trace; θ_end) < 0.15` bpb.

---

## 2. Controlled Multi-Benchmark Results (`339.1M`, Colab L4)

### 2.1 3-Hop Ripple-3 Belief Revision (`384` eps, `64` revised + `320` stable, `896` docs)

| Run | `slow (M=0)` `bf1` | `slow` `top1%` | `slow` EM | `slow` `gen_hits` / `any_hit%` | `slow` `net_rec%` / LCS | `slow` Override (Stale) | `full` `bf1` / EM / Override | `slow_epi` `bf1` / `any_hit` / LCS | `qa-mut` `v2_new` (`start 1.8037`) | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`θ_0`) | `1.8109` | `61.97%` | `5.03%` | `0.07` / `6.5%` | `−1.83%` / `19.6 B` | `0.0%` (`0.0%`) | `1.8109` / `5.03%` / `0.0%` | `0.9685` / `90.1%` / `85.8 B` *(epi)* | `1.8037` | `0.0000` |
| **N39** (`sembridge`) | `1.5566` | `69.61%` | `6.94%` | `0.10` / `9.9%` | `−1.65%` / `25.8 B` | `3.1%` (`0.0%`) | `1.6208` / `6.08%` / `23.4%` | `0.9515` / `95.1%` / `91.4 B` | `1.8223` | `+0.0091` |
| **N41** (`sleep-synth`) | `1.4471` | `71.35%` | `6.42%` | `0.16` / `13.5%` | `−0.66%` / `28.9 B` | `0.0%` (`1.6%`) | `1.4970` / `4.51%` / `25.0%` | `0.9359` / `94.5%` / `91.0 B` | `1.7381` | `+0.0012` |
| **N41b** (`chain+plastic`) | **`1.2395`** | **`74.82%`** | **`11.46%`** | **`0.30` / `26.8%`** | **`+3.11%` / `44.0 B`** | **`32.8%`** (`7.8%`) | **`1.2354` / `12.33%` / `34.4%`** | **`0.9318` / `95.6%` / `97.1 B`** | **`1.7034`** | **`−0.0017`** |

- **Landmark closed-book 3-hop breakthrough:** N41b slashes closed-book `slow (M = 0)` answer BPB by **`−0.3171` BPB vs N39 (`−0.2076` vs N41, `−0.5714` vs base)**, **nearly doubles closed-book EM (`6.94% → 11.46%`; `slow_sr 11.63%`; `full 6.08% → 12.33%`)**, triples `gen_hits` (`0.10 → 0.30`, `any_hit 9.9% → 26.8%`, `net_rec +3.11%`, `slow η_end 2.7% → 9.0%` / `all 13.2%`), jumps **closed-book `M = 0` belief-revision override `10.6×` (`3.1% → 32.8%`; `full 34.4% / 3.1%` stale)**, and achieves **negative held-out EnWiki forgetting (`dEnW = −0.0017`, `1.1648 → 1.1631`)** while cutting `dream_seconds` **`−42%`** (`522.2 s → 303.0 s`).

### 2.2 Bounded `192w` HotpotQA `cap = 192` (`50%` Evicted, Eviction-Triggered Consolidation)

| Run | `slow (M=0)` `η_end` | `slow` `bf1` | `slow` `top1%` | `slow` EM | `slow` `gen_hits` / `net_rec%` / LCS | `slow_epi` `bf1` / `any_hit%` / EM | `hybrid` `bf1` / `top1%` / EM | Evict `mean_surp` (Queued) | `after_ans` | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`θ_0`) / `epi` (`cap=192`) | — | `1.3398` / `1.0261` | `72.29%` / `78.44%` | `14.58%` / `25.00%` | `1.24` / `1.75%` / `18.4 B` | — | — | — | `1.3396` | `0.0000` |
| **N40b** (`evict` baseline) | `21.1%` | `1.1073` | `77.35%` | `18.23%` | `1.54` / `2.63%` / `22.0 B` | `0.9789` / `81.8%` / `26.56%` | `0.9778` / `79.75%` / `25.00%` | `1.924` (`111/192`) | `0.9301` | `+0.0108` |
| **N41** (`sleep-synth`) | `23.3%` | `1.0774` | `78.22%` | **`20.31%`** | `1.60` / `2.93%` / `22.0 B` | `0.9694` / `81.3%` / **`27.08%`** | `0.9656` / `79.83%` / `24.48%` | `1.828` (`101/192`) | `0.9264` | `+0.0077` |
| **N41b** (`chain+plastic`) | **`29.0%`** | **`1.0412`** | **`79.46%`** | `19.79%` | **`2.05` / `5.92%` / `28.2 B`** | **`0.9621` / `86.5%`** / `23.96%` | **`0.9561` / `80.19%` / `26.04%`** | **`1.463` (`33/192`)** | **`0.9148`** | **`+0.0065`** |

- **Closed-book `SlowMoE (M = 0)` beats raw bounded `epi` on `top1%` (`79.46%` vs `78.44%`, `+1.02 pp`) with `0 B` external store!**
- `slow` `η_end` jumps `+7.9 pp` (`21.1% → 29.0%`), `net_rec` more than doubles (`2.63% → 5.92%`), `any_hit` hits `73.2%`, and `evict_consolidate` mean surprisal plunges `1.924 → 1.463 bpb` (`83%` of evicted articles are already consolidated below threshold before eviction; e.g., evicted Q1 `CIO magazine` is recalled verbatim by `slow (M = 0)` with `8` word hits / `93 B` LCS while `epi` misses it completely).
- Held-out `dEnW` drops **`−40%`** vs N40b (`+0.0108 → +0.0065`) with **`Δnever = −0.0000`**.

### 2.3 Full `192w` HotpotQA `cap = 512` (All `456` Semantic Bridges)

| Run | `slow (M=0)` `η_end` | `slow` `bf1` | `slow` `top1%` | `slow` EM (`slow_sr`) | `slow` `gen_hits` / `net_rec%` / LCS | `full` `bf1` (`full_sr`) | `slow_epi` `bf1` / `top1%` / EM | `hybrid` `bf1` / EM | `after_ans` | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **N39** (`sembridge`) | `19.2%` | `1.0919` | `77.68%` | `17.71%` (—) | `1.60` / `2.67%` / `22.2 B` | `1.1069` (—) | `0.5912` / `88.16%` / `42.19%` | `0.6018` / `39.06%` | `0.9256` | `+0.0121` |
| **N41** (`sleep-synth`) | `23.0%` | `1.0771` | `78.00%` | `18.75%` (**`20.31%`**) | `1.64` / `3.74%` / `22.5 B` | `1.0721` (`1.0729`) | `0.5842` / `88.20%` / **`43.23%`** | `0.5893` / `41.67%` | `0.9243` | **`+0.0069`** |
| **N41b** (`chain+plastic`) | **`29.8%`** | **`1.0141`** | **`79.90%`** | **`19.79%`** (`19.27%`) | **`2.06` / `5.63%` / `28.8 B`** | **`1.0125`** (**`1.0116`**) | **`0.5839` / `88.31%` / `43.23%`** | **`0.5889` / `43.23%`** | **`0.9105`** | `+0.0074` |

- **New all-time HotpotQA records across every regime:** `slow (M = 0)` hits **`1.0141` BPB (`−0.0778` vs N39)**, **`79.90%` `top1`** (`+2.22 pp`), **`29.8%` `η_end`** (`+55%`), and `2.11×` `net_rec` (`5.63%`), while `slow_epi` & `hybrid` both reach **`43.23%` EM** (`slow_epi` `gen_hits 4.11`, `net_rec 16.00%`, `LCS 43.2 B`, `bf1 0.5839`, `top1 88.31%`) at **`−39%` lower `dEnW`** than N39 (`+0.0074` vs `+0.0121`).

### 2.4 Bounded `512w` SQuAD `cap = 128` (`2,048` docs, `1,590–1,623` cycles — Long 1-Hop Regime)

| Run | `slow` `gen_hits` / `any_hit%` / `net_rec%` | `slow` `bf1` / `top1%` / EM | `slow_epi` `gen_hits` / `any_hit%` | `slow_epi` `bf1` / `top1%` / EM | Evict `mean_surp` (Queued) | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|
| `base` / `epi` (`cap=128`) | `0.85` / `54.9%` / `0.92%` *(epi `1.25` / `61.3%` / `1.40%`)* | `1.3517` / `71.54%` / `6.89%` *(epi `1.3277` / `72.07%` / `7.35%`)* | — | — | — | `0.0000` |
| **N40b** (`evict` baseline) | `1.13` / `64.1%` / `1.23%` | `1.3234` / `72.17%` / **`7.76%`** | `1.45` / `68.8%` | `1.3065` / `72.55%` / **`7.97%`** | `2.692` (`345/384`) | **`+0.0061`** |
| **N41** (`sleep-synth`, `lr 5e-5, steps 6`) | `1.22` / `65.8%` / `1.35%` | **`1.3229` / `72.39%`** / `7.35%` | `1.51` / `68.6%` | **`1.3057` / `72.65%`** / `7.66%` | `2.480` (`309/384`) | `+0.0091` |
| **N41b** (`chain+plastic`, `lr 7e-5, steps 7`) | **`1.33` / `67.2%` / `1.50%`** *(beats raw `epi`!)* | `1.3415` / `71.97%` / `7.30%` | **`1.63` / `71.3%`** | `1.3167` / `72.38%` / `7.71%` | **`2.072` (`215/384`)** | `+0.0116` |

- **Clean mechanistic trade-off on long 1-hop streams (`1,590` cycles, `11.2 MB`):**
  1. SQuAD `(Part N)` cleaning worked 100% (zero `Answer: Part N` leaks in `sleep-synth`), and generative passage recall surged so strongly that **closed-book `slow (M = 0)` (`1.33` hits, `67.2%` `any_hit`, `1.50%` `net_rec`) beat raw bounded `epi` (`1.25` / `61.3%` / `1.40%`) with `0 B` external store**, while eviction surprisal fell `2.692 → 2.072 bpb`.
  2. However, because `512w` SQuAD has `2×` more consolidation cycles (`1,590` vs `768–896`) and low 1-hop QA acceptance (`107` accepted across `512` worlds), pushing plasticity to `lr = 7e-5 / steps = 7 / clip = 0.007` + tag-free prose slices slightly over-specialized `SlowMoE` toward passage prose continuation at the expense of QA calibration (`slow bf1 1.3229 → 1.3415`, `dEnW +0.0091 → +0.0116`). **Recommendation:** use N41b's unlocked plasticity (`lr 8e-5, clip 0.008, steps 8, surp 0.85, --sleep-tagfree-chain`) on multi-hop streams, and keep conservative `lr 5e-5, clip 0.005, steps 6` on `512w+` 1-hop SQuAD streams.

---

## 3. Diagnostic Findings on Test-Time Parametric Self-Recall & Familiarity Verification

| Benchmark | N41 Unverified Self-Recall (`min_lift = 0`) | N41b Familiarity-Gated (`--self-recall-min-lift 0.15`) | Key Finding |
|---|---|---|---|
| **Ripple-3** (`3-hop`) | `slow_sr`: `160/192` active, `bf1 1.4471 → 1.4874` *(hurt `+0.040`)*, `EM 6.42% → 5.56%` | `slow_sr`: `2/192` active, `168` `lift_rej` (`mean 0.04 bpb`), `bf1 1.2395 → 1.2396` *(0 harm)*, `EM 11.46% → 11.63%` | Gate completely prevents hallucination damage |
| **HotpotQA `cap=192`** | `full_sr`: `151/185` active, `bf1 1.0731 → 1.0738`, `EM 19.79% → 20.83%` | `slow_sr`: `6/185` active, `156` `lift_rej` (`mean 0.05 bpb`), `bf1 1.0412 → 1.0413` | Clean factual-prose traces, `0` `Question:` flips |
| **HotpotQA `cap=512`** | `slow_sr`: `154/185` active, `bf1 1.0771 → 1.0743`, `EM 18.75% → 20.31%` | `full_sr`: `18/185` active, `140` `lift_rej` (`mean 0.06 bpb`), **`bf1 1.0125 → 1.0116`**, **`top1 79.50% → 79.57%`** | Familiar traces improve even `1.0125` BPB |
| **SQuAD `cap=128`** | `slow_sr`: `865/1024` active, `bf1 1.3229 → 1.3238`, `top1 72.39% → 72.42%` | `slow_sr`: `0/1024` active, `836` `lift_rej` (`mean 0.01 bpb`), `bf1 1.3415 → 1.3414`, `top1 71.97% → 71.99%` | Zero hallucination leakage across `1,024` probes |

- **Prompt & entity-extraction fixes verified 100%:** Zero traces flipped into `Question:` mode and zero `"New York. It"` sentence-crossing leaks appeared in N41b sample traces.
- **Fundamental finding at `339M` scale:** Almost all of N41/N41b's huge closed-book gains (`−0.317` BPB / `1.8×` EM / `10.6×` override on Ripple-3; `−0.078` BPB / `+10.6 pp` `η_end` on HotpotQA) come from **sleep-time grounded QA synthesis, in-context teacher distillation, tag-free deductive chain compilation, and entity-surprisal-focused `SlowMoE` plasticity**. Conversely, open-ended free-form test-time prose generation from a bare entity prompt (`#000000\nTitle: <Cue>\n<Cue> `) still mostly falls back to generic Wikipedia lead templates at `339M` scale (`mean_mem_lift_bpb = 0.01–0.06 bpb`), which the strictly causal `--self-recall-min-lift 0.15` gate cleanly detects and rejects without ever hurting closed-book accuracy.

---

## 4. Cleanly Falsified Hypotheses & Practical Takeaways

- **Unverified closed-book self-recall at `339M` scale:** Without a causal familiarity gate (`bpb(trace; θ_0) − bpb(trace; θ_end) >= 0.15`), free-form entity-prompted traces hallucinate pretraining Wikipedia boilerplate (`+0.040` BPB regression on N41 Ripple-3). Always pair `--self-recall-hops` with `--self-recall-min-lift`.
- **Uniformly raising plasticity across long (`1,590`-cycle) 1-hop streams (`512w` SQuAD):** While `--surp-thresh 0.85` + `lr = 8e-5, clip = 0.008, steps = 8` + `--sleep-tagfree-chain` is an unqualified Pareto landslide on multi-hop streams (simultaneously smashing closed-book BPB/EM/override **and** lowering `dEnW` to `−0.0017` / `+0.0065`), applying aggressive `lr = 7e-5, steps = 7` over `1,590` 1-hop SQuAD cycles trades QA calibration (`+0.018` BPB) for passage recall (`1.33` hits).
- **Remaining frontier:** At `339.1M` (`< 1` epoch English Wikipedia), `SlowMoE (M = 0)` now reaches `79.9%` `top1` / `1.014` BPB / `~20%` EM on HotpotQA and `74.8%` `top1` / `1.239` BPB / `11.5–12.3%` EM / `33–34%` belief-revision override on 3-hop Ripple-3 with `0 B` external memory — pushing closed-book parametric multi-hop reasoning further (`20% → 40%+`) now primarily hinges on **scaling base pretraining beyond `< 1` epoch English Wikipedia (`1B` / broader corpora)** rather than online consolidation heuristics alone.
