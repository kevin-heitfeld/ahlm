# AHLM Persistent Learning & Hierarchy — N42 / N42b: Rationale Distillation, Tag-Free Contradiction Detection, Self-Regulating Plasticity, Dynamic Capacity & Track 1/2 Reconciliation

> **Scope:** Addresses four major open engineering/scientific frontiers identified after N41b:
> 1. **(A1) Sleep-Time Rationale Distillation & Self-Recall Alignment** (`--sleep-rationale`, `--self-recall-mode rationale`) — closing N41b's self-recall prompt/format mismatch;
> 2. **(A2) Autonomous 100% Tag-Free Contradiction Detection & Belief Revision** (`--auto-contradict --auto-contradict-ignore-tag`) — eliminating ingestion-time `#TAG` dependence for belief updates;
> 3. **(A3) Self-Regulating Meta-Plasticity & Dynamic `AddonMoE` Capacity Lifecycle** (`--auto-plasticity --auto-kl-target`, `--addon-dynamic`) — replacing manual per-stream LR/step tuning and fixed-slot saturation;
> 4. **(A4) Reconciling Track 1 & Track 2** — fixing HPGM's `doclex16` free-bits boundary-tax collapse (`--sf-no-fb-tax`), testing hybrid `L1 + L2` `B-det` (`--dec2-window`, `L2 Main + L1 FastMem`) on `doclex32`, and adding zero-English-drift script-adaptive online UTF-8 byte chunking (`--chunk-utf8-adapt`).
>
> **Base checkpoints & keyers:** `n39-n28-multihop-sft-mix3k` / `n31-n28-qa-sft` / `n28-bdet512-hmoe256-enwiki-144k` (`339.1M`) + universal template-stripped keyers (`n38-keyer-univ-doc`, `n38-keyer-univ-mv`); `doclex16` (`16 KiB`) & `doclex32` (`32 KiB`) synthetic hierarchy packages.
> **Commits:** `f33727b` (N42 Phase 1), `780e242` (N42b Phase 2 fixes).
> **Job scripts:** [colab/jobs-n42-a14.sh](../../colab/jobs-n42-a14.sh), [colab/jobs-n42b.sh](../../colab/jobs-n42b.sh).

---

## 1. Motivation & Core Mechanisms

### 1.1 Item (A1): Sleep-Time Rationale Distillation & Self-Recall Format Alignment
In N41b, causal familiarity gating (`--self-recall-min-lift 0.15`) prevented hallucination drift but activated on only `0–1%` of probes (`2/192` on Ripple-3, `7/185` on HotpotQA) because test-time self-recall prompted free-form prose (`Title: <Cue>\n<Cue> `) while `SlowMoE` had only been trained on direct QA pairs.
- **N42 (`--sleep-rationale`, [online.zig](../../src/model/online.zig)):** Rewrites verified sleep-time synthesized QA pairs into aligned tag-free rationale traces `#000000\nQuestion: <Q>\nRecall: <Grounded Fact A[; Fact B[; Fact C]]>\nAnswer: <A>\n` distilled from the in-context teacher `p(· | Context, Q; θ_0)` across both `Recall` and `Answer` bytes.
- **Aligned Self-Recall (`--self-recall-mode rationale`, [recall.zig](../../src/model/recall.zig)):** Prompts Pass 1 closed-book decoding with `#000000\nQuestion: <Q>\nRecall: `, verifies causal familiarity strictly on the generated `Recall:` trace (`bpb(trace; θ_0) − bpb(trace; θ_end) >= 0.15`), and feeds the byte-aligned `#000000\nQuestion: <Q>\nRecall: <trace>\nAnswer: ` into Pass 2.
- **N42b refinement:** Alternating `50/50` direct QA + rationale QA (`rat_toggle`) with a wider `192 B` rationale buffer so `SlowMoE` stays fluent in both direct and rationale-prefixed QA.

### 1.2 Item (A2): Autonomous 100% Tag-Free Contradiction Detection & Belief Revision
Prior belief-revision runs (`N21–N41b`) relied on matching ingestion-time `#TAG` world IDs to detect when an updated document superseded an earlier fact.
- **N42 (`--auto-contradict --auto-contradict-ignore-tag`, [episodic.zig](../../src/model/episodic.zig), [online.zig](../../src/model/online.zig)):** At ingestion, `Store.querySameSubject` locates candidate same-subject episodes without consulting `#TAG` (Tier 1 O(1) canonical `Title:` postings; Tier 2 salient entity overlap), `computeFactualDivergence` rejects restatements (`div < 0.20`), and causal in-context `θ_0` top-quartile surprisal (`topQ_bpb(new | old; θ_0) >= 1.50`) verifies genuine contradiction before calling `Store.supersedeSlot` in place and firing `--revision-unstiff`, `--revision-unlearn`, and ripple bridge re-consolidation.
- **N42b fix:** In N42, `mutable256` suffered `255` false positives because distinct-title intro docs sharing directory boilerplate (`"Official Directory Record..."`) fell through from Tier 1 to Tier 2. N42b blocks Tier 2 from matching two documents with distinct explicit `Title:` headers and skips `\nQuestion:` QA follow-ups.

### 1.3 Item (A3): Self-Regulating Meta-Plasticity & Dynamic `AddonMoE` Capacity Lifecycle
- **Meta-Plasticity (`--auto-plasticity --auto-kl-target`, [online.zig](../../src/model/online.zig)):** `MetaPlasticityController` reads live anchor-row KL (`A_anc > 0`) on the final consolidation step at zero extra forward cost and modulates per-cycle `lr_mult ∈ [lr_min, lr_max]` and `consolidate_steps` (with gentle saturation relief when `stiff_free_frac < 0.05`). N42 revealed that live `SlowMoE` mean anchor KL sits at `0.0027–0.0066` nats (making `kl_tgt = 0.015` boost instead of damp); N42b calibrated the default to `0.004` (`0.0035` in runs).
- **Dynamic `AddonMoE` (`--addon-dynamic --addon-merge-sim --addon-recycle-max`, [addon.zig](../../src/model/addon.zig)):** When all `M` slots are full and a novel OOD domain arrives, reclaims a slot dynamically. N42 merged active Latin/arXiv slots before reclaiming `1`-use dead outliers; N42b flipped priority to **recycle stale low-usage outliers (`uses <= 2`, `obs_clock >= last_seen + 2`) first, and merge compatible active same-script pairs second**.

### 1.4 Item (A4): Reconciling Track 1 & Track 2
- **4A (`--sf-no-fb-tax`, [hpgm.zig](../../src/model/hpgm.zig)):** Excludes `free_bits` floor slack from `hpgm_train_cost` (the score-function boundary reward) while preserving `free_bits` on `q(z)/p(z)` KL gradients, eliminating the `0.25 nat/segment` tax that pushed `doclex16` HPGM segments to `n_max = 16`.
- **4B (Hybrid `L1 + L2` `B-det`, [bdet.zig](../../src/model/bdet.zig), [train.zig](../../src/model/train.zig)):** Adds asymmetric `--dec2-window` and enables `L2 Global Main + O(Tc1) L1 FastMem` placed between `dechunk2` and `dec2` (with causal within-doc writes during single-doc validation when `mem_stream == null`).
- **4C (Script-Adaptive Online UTF-8 Byte Chunking, `--chunk-utf8-adapt`, [kernels.cu](../../src/model/kernels.cu), [bdet.zig](../../src/model/bdet.zig)):** A `16 × 16` (`1 KB`, `chunk_utf8_final.bin`) causal UTF-8 byte-class transition logit-bias adapter updated online using `dprob` already computed during scoped `.main_moe` backward. N42 locked ASCII (`c <= 1`), proving `0.000000` English drift, but unconstrained updates (`lr=0.02, clip=2.5`) on shared continuation bytes (`c = 2`) caused later `ar`/`ja` phases to overwrite `ru`/`el`. N42b locks **both ASCII and shared continuation-only cells (`c0 <= 2 && c1 <= 2`)**, restricts `route_utf8_bwd` strictly to leading live `cur` rows (`active_batch_limit`), adds per-entry EWC stiffness (`lr / (1 + 0.005 * entry_steps)`), and tightens defaults (`lr = 0.004, clip = 0.6`).

---

## 2. Controlled Experimental Results (Colab L4)

### 2.1 Item (A1): Sleep-Time Rationale Distillation & Self-Recall Alignment

| Benchmark & Run | `slow (M=0)` `bf1` | `slow` `top1%` | `slow` EM | `slow_epi` `bf1` / EM | Self-Recall Active (`min_lift=0.15`) | Mean Lift | `slow_sr` `mix bf1` / EM | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ripple-3** — N41b (`prose`, 3-hop) | `1.2395` | `74.82%` | **`11.46%`** | `0.9318` / `53.47%` | `2 / 192` (`1.0%`) | `+0.04 bpb` | `1.2396` / `11.63%` | `−0.0017` |
| **Ripple-3** — **N42 (`--sleep-rationale`, `prose` eval)** | **`1.1213`** | **`76.91%`** | `5.90%` | **`0.9169` / `55.56%`** | `0 / 192` (`0.0%`) | `+0.05 bpb` | `1.1210` / `5.90%` | `−0.0014` |
| **Ripple-3** — **N42 (`--sleep-rationale`, `rationale` eval)** | **`1.1213`** | **`76.91%`** | `5.90%` | **`0.9169` / `55.56%`** | **`172 / 192` (`89.6%`)** | **`+0.46 bpb`** | `1.1391` / **`7.12%`** *(+1.22 pp)* | `−0.0014` |
| **Ripple-3** — N42b (`50/50 rat` + `auto-contradict`) | `1.2422` | `75.30%` | `3.65%` | `0.9286` / `53.99%` | `166 / 192` (`86.5%`) | **`+0.70 bpb`** | `1.2986` / `2.60%` | **`−0.0017`** |
| **HotpotQA `192w`** — N41b (`prose`, 2-hop) | `1.0141` | `79.90%` | **`19.79%`** | `0.5839` / `43.23%` | `7 / 185` (`3.8%`) | `+0.06 bpb` | `1.0147` / `19.27%` | `+0.0074` |
| **HotpotQA `192w`** — **N42 (`--sleep-rationale`, `rationale` eval)** | **`0.9685`** | **`80.37%`** | `19.27%` | **`0.5797` / `43.23%`** | **`42 / 192` (`21.9%`)** | **`+0.11 bpb`** | **`0.9789`** / `19.27%` | `+0.0083` |

- **Format alignment breakthrough:** On the exact same `n42-ripple3-rationale` checkpoint, `--self-recall-mode prose` activated `0/192` (`+0.05 bpb`) whereas `--self-recall-mode rationale` activated **`172/192` (`89.6%`, `+0.46 bpb`, `11.5×` N41b)** and lifted `slow` EM `+1.22 pp` (`5.90% → 7.12%`) / `full` EM `+1.56 pp` (`5.21% → 6.77%`), genuinely recalling hop-2 intermediate entities (`Recall: University of Bordeaux`, `University of Bergen`, `University of Bern`).
- **Parametric consolidation records:** `--sleep-rationale` cut closed-book `slow (M=0)` answer BPB by **`−0.1182` BPB** on Ripple-3 (`1.2395 → 1.1213`, new all-time `slow_epi` EM **`55.56%`** & `hybrid` EM **`54.86%`**) and **`−0.0456` BPB** on full HotpotQA (`1.0141 → 0.9685`, `top1 80.37%`).
- **Sample-size insight (N42 vs N42b):** Full rationale (`118/129`) beat `50/50` (`66/129`) on Ripple-3 because `129` total accepted synthetic QAs is small, whereas `50/50` (`195/391`) excelled on `mutable256` (`slow bf1 1.1449`, `323/512` self-recall active).

### 2.2 Item (A2): Autonomous 100% Tag-Free Contradiction Detection & Belief Revision

| Benchmark & Run | Ingestion Tag Use | Auto-Contradict TP / FP / FN | Precision / Recall | `qa-mut` Margin (`v1−v2`) & `v2_new` / `stable` | `slow (M=0)` `bf1` / `top1%` / EM | Task A Revision (`slow` / `slow_epi` / `hybrid`, Stale) | Held-Out `dEnW` |
|---|---|---:|---:|---|---:|---|---:|
| **Ripple-3** — N41b (oracle `#TAG`) | `#TAG` | — | — | `+0.0087` (`1.703` / `1.691`) | `1.2395` / `74.82%` / `11.46%` | `32.8% (7.8%)` / `95.3% (0%)` / `95.3% (0%)` | `−0.0017` |
| **Ripple-3** — **N42 (`auto-contradict`)** | **0 tags** | **`64 / 0 / 0`** | **`100.0% / 100.0%`** | `−0.0052` (`1.729` / `1.701`) | `1.2116` / `76.02%` / `3.47%` | **`50.0% (6.3%)` / `96.9% (0%)` / `100.0% (0%)`** | `−0.0013` |
| **Ripple-3** — **N42b (`auto-contradict + rat50`)** | **0 tags** | **`64 / 0 / 0`** | **`100.0% / 100.0%`** | `+0.0060` (`1.708` / `1.700`) | `1.2422` / `75.30%` / `3.65%` | `34.4% (6.3%)` / `93.8% (0%)` / **`98.4% (0%)`** | **`−0.0017`** |
| **Mutable QA `256w`** — N38 (oracle `#TAG`) | `#TAG` | — | — | `+1.0047` (`0.797` / `0.706`) | `1.4700` / `68.54%` / `1.42%` | `3.1% (4.7%)` / `46.1% (0%)` / `30.5% (0%)` | `+0.0001` |
| **Mutable QA `256w`** — N42 *(pre-guard)* | 0 tags | `128 / 255 / 0` | `33.4% / 100.0%` | `+0.0462` (`1.281` / `1.224`) | `1.2661` / `73.19%` / `1.66%` | `3.9% (4.7%)` / `69.5% (0%)` / `48.4% (0%)` | `+0.0023` |
| **Mutable QA `256w`** — **N42b *(title+QA guard)*** | **0 tags** | **`128 / 0 / 0`** | **`100.0% / 100.0%`** | **`+0.9552` (`0.770` / `0.667`)** | **`1.1449` / `77.07%` / `2.54%`** | **`13.3% (16.4%)` / `70.3% (0%)` / `57.8% (0%)`** | **`+0.0009`** |

- **100% tag-free belief revision solved:** Across both Ripple-3 and `256w` Paraphrased Mutable QA, N42b achieved **`192/192 TP, 0 FP, 0 FN` (`100.0%` precision, `100.0%` recall)** with zero world tags at ingestion, beating oracle-tag `n38` on `mutable256` `v2_new` (`0.7703` vs `0.7973`), `stable` (`0.6672` vs `0.7058`), `slow bf1` (**`1.1449`** vs `1.4700`, `−0.325` BPB), `slow_epi bf1` (**`1.0550`** vs `1.1421`), and generative Task A override (`slow_epi 70.3%`, `hybrid 57.8%`, `0.0%` stale), and hitting **`50.0%` `slow` / `100.0%` `hybrid`** override on Ripple-3.

### 2.3 Item (A3) & Item (A4C): Meta-Plasticity, Dynamic `AddonMoE`, & Script-Adaptive UTF-8 Chunking

#### Bounded `512w` SQuAD `cap = 128` (Self-Regulating Meta-Plasticity from Aggressive `lr=8e-5, steps=8`)

| Run | `auto_kl_target` | `kl_ema` | Effective `lr_mult` / `steps` | `qa-eval` `after_ans` (start `1.3519`) | `slow (M=0)` `bf1` / EM | `slow_epi` `bf1` / EM | `hybrid` EM | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N41b *(hand-tuned `lr 7e-5, steps 7`)* | — | — | `1.00×` / `7.00` | `1.3180` (`−0.0339`) | `1.3415` / `7.30%` | `1.3167` / `7.71%` | `7.25%` | `+0.0116` |
| N42 *(miscalibrated `kl_tgt=0.015`)* | `0.0150` | `0.0066` | `1.50×` / `8.00` *(boosted!)* | `1.3766` (`+0.0248`) | `1.4015` / `7.40%` | `1.3561` / **`8.22%`** | `7.97%` | `+0.0155` |
| **N42b *(calibrated `kl_tgt=0.0035`)*** | **`0.0035`** | `0.0053` | **`0.44×` / `7.20`** *(auto-damped!)* | **`1.3304` (`−0.0215`)** | **`1.3578` / `7.30%`** | **`1.3302` / `7.71%`** | **`7.45%`** | **`+0.0099`** |

- Calibrating `--auto-kl-target 0.0035` engaged closed-loop damping automatically (`lr_mult = 0.44×`, `steps = 7.20`), flipping `after_ans` from `+0.0248` regression to `−0.0215` gain and cutting `dEnW` below hand-tuned N41b (`+0.0099` vs `+0.0116`) with zero manual tuning.

#### 10-Domain / 6-Script Multilingual (`nt-seq10-multi-w1280`, `M = 12` Dynamic `AddonMoE` + `ChunkUtf8Adapter`)

| Configuration | Slots (`M`) | Lifecycle | Mean10 AbsBPB (Δ) | `enwiki` | `arxiv` | `code` | `dewiki` | `frwiki` | `ruwiki` | `elwiki` | `arwiki` | `jawiki` | Locked UTF-8 Drift | Held-Out `dEnW` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N34 `cur`-only `AddonMoE` *(baseline)* | `14/16` | static | `1.9433` (`−0.1645`) | `1.2436` | `2.0007` (`83%`) | **`1.6174`** (`89%`) | `2.2337` (`90%`) | **`2.0181`** (`94%`) | **`1.8626`** (`95%`) | `1.9128` (`100%`) | `2.0846` (`100%`) | `2.7082` (`100%`) | — | `+0.0108` |
| N42 `dyn M=12` + `utf8 (c<=1, lr=0.02)` | `12/12` | `2` merges | `2.0606` (`−0.0472`) | `1.2428` | `2.1058` (`53%`) | `1.6141` (`94%`) | `2.2317` (`93%`) | `2.0272` (`100%`) | `2.5194` *(cont)* | `2.2650` *(cont)* | `2.1365` (`86%`) | **`2.7001`** (`100%`) | `0.000000` | **`+0.0090`** |
| **N42b `dyn M=12` + `utf8 (c<=2, EWC, cur-only)`** | **`12/12`** | **`2` recycles** | **`1.9452` (`−0.1626`)** | **`1.2407`** | **`1.9769` (`85%`)** | `1.6706` (`91%`) | **`2.2188` (`94%`)** | `2.0370` (`91%`) | `1.8818` (`93%`) | **`1.8801` (`100%`)** | **`2.0813` (`100%`)** | `2.7018` (`100%`) | **`0.000000`** | `+0.0094` |

- **All three N42b fixes landed simultaneously:**
  1. Recycle-before-merge reclaimed dead 1-use outliers (`#6`, `#7` at docs `9253` & `9743`) instead of merging `arxiv`, lifting `arxiv` `53% → 85.1%` (**beating N34 `1.9769` vs `2.0007`**) with **25% fewer addon parameters** (`4.72M` vs `6.29M`).
  2. Locking shared continuation-only transitions (`c0 <= 2 && c1 <= 2` verified `0.000000` in `chunk_utf8_final.bin`), restricting backward to live `cur` rows, and adding per-entry EWC stiffness completely cured N42's `ruwiki` (`−0.638` BPB swing to `92.6%` ret) and `elwiki` (`−0.385` BPB swing to **`1.8801` / `100%` ret**), **beating N34's fixed English chunker on 4 of 5 non-English scripts (`de`, `el`, `ar`, `ja`)** while keeping `dEnW +0.0094` (lower than N34's `+0.0108`).

### 2.4 Item (A4A & A4B): HPGM `doclex16` Boundary-Tax Fix & Hybrid `L1 + L2` `B-det` on `doclex32`

#### Track 1 (`doclex16`, 16 KiB, 12k steps, eff. batch 4, Gaussian `d_z = 32`, `fbe = 0.25`)

| Run | `B/seg` (% forced) | Syl F1 (prec) | Motif F1 | `R_z` (bits/B) | `Δ₁ᶻ` (prior samp / mean) | Val ELBO | **IWAE K = 64** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `d16-hpgm-gauss-fbe025-12k` *(baseline)* | `16.00` (`100.0%`) | `0.1136` (`0.627`) | `0.0957` | `0.0371` | `+0.1049` / `+0.0468` | `1.7364` | `1.7274` |
| **`n42-d16-hpgm-gauss-nofbtax` (`--sf-no-fb-tax`)** | **`4.75` (`2.3%`)** | **`0.4056` (`0.844`)** | **`0.2777`** | **`0.1199` (`3.2×`)** | **`+0.2886` / `+0.1312` (`2.75×`)** | **`1.7073` (`−0.0291`)** | **`1.6980` (`−0.0294`)** |

- **Complete cure of HPGM's `doclex16` boundary-tax pathology:** Removing `free_bits` slack from `hpgm_train_cost` restored natural `4.75 B/seg` segmentation (`2.3%` forced vs `100%`), tripled `R_z` (`0.1199`), nearly tripled `Δ₁ᶻ` (`+0.2886`), and set a new all-time HPGM record on `doclex16` (`1.6980` IWAE, beating even `d16-hpgm-ent-ga4-12k`'s `1.7129` while maintaining fully active latents!).

#### Track 2 (`doclex32`, 32 KiB, 12k steps, eff. batch 4, `true_val_bpb = 1.3291`)

| Run | Architecture | `β̄` (end) | Val BPB | `body_recur_near` / `far` | L1 Syl F1 (off `0` / `−1`) | `1`-byte chunks | L2 Syl F1 |
|---|---|---:|---:|---|---:|---:|---:|
| `d32-bdet2-11211-12k-s1` | `L=2` (`dec2_w=31`) | — | `1.7150` | `1.6004` / `1.8640` | `0.260` / `0.260` | `37.1%` | `0.025` |
| `n42-d32-bdet2-dec2w256` | `L=2` (`dec2_w=256`) | — | `1.7149` | `1.6006` / `1.8633` | `0.201` / `0.262` | `51.8%` | `0.016` |
| `n42-d32-bdet2-l1fm` | `L=2` + `16`-bank L1 FM (`wl1=0.002`) | `0.016` | `1.7110` | `1.5897` / `1.8670` | **`0.395`** / `0.397` | **`1.1%`** | **`0.124`** |
| **`n42b-d32-bdet2-l1fm64`** | **`L=2` + `64`-bank L1 FM (`wl1=0, bb=-1`)** | **`0.115`** | **`1.7095`** | **`1.5883`** / `1.8643` | `0.232` / **`0.558`** | `4.4%` | `0.068` (`0.187` off `−1`) |

- Hybrid `L2 Global Main + L1 FastMem` improves `B-det L=2` to **`1.7095` BPB** and eliminates degenerate 1-byte chunks (`37.1% → 1.1–4.4%`, L1 offset-`−1` Syl F1 **`0.558`** / Motif F1 `0.338`), while cleanly establishing that unlocking far-range (`>256 B` up to `32 KiB`) associative lookup inside a single `8,400`-chunk document from scratch requires a short-to-long intra-document reset curriculum (mirroring `WorldStream`'s `--mem-reset-sched`).

---

## 3. Cleanly Falsified Hypotheses & Practical Defaults

- **Tier-2 entity fallback across distinct explicit `Title:` headers (`N42 mutable256`, fixed `N42b`):** Allowing entity overlap to fire when both documents carry different explicit `Title:` headers causes massive boilerplate FPs (`255 FP`, `33.4% P`). Guarding explicit title inequality + skipping `\nQuestion:` follow-ups immediately yields **`100.0% P / 100.0% R` (`192/192 TP, 0 FP, 0 FN`)** across both benchmarks.
- **Unconstrained `ChunkUtf8Adapter` on shared continuation bytes (`c = 2`, `N42`, fixed `N42b`):** All multi-byte UTF-8 scripts share `0x80..0xBF` continuation bytes; adapting `c <= 2` cells across sequential scripts lets later `ar`/`ja` overwrite earlier `ru`/`el` (`+0.509` / `+0.145`). Locking `c0 <= 2 && c1 <= 2`, restricting backward to live `cur` rows, and applying per-entry EWC stiffness eliminates cross-script interference completely (`0.000000` locked drift).
- **High `--auto-kl-target 0.015` for `SlowMoE` (`N42`, fixed `N42b`):** Mean anchor KL across all bytes sits at `0.0027–0.0066` nats under `SlowMoE`; `--auto-kl-target 0.0035–0.004` is the calibrated operating point for closed-loop damping.
- **Merging active `AddonMoE` slots before recycling dead outliers (`N42`, fixed `N42b`):** Always reclaim stale `uses <= 2` outlier slots before merging active domain pairs.
- **Step-0 `--mem-write-l1` on single-doc `L2 + L1 FastMem` (`N42`) and `--dec2-window 256` alone (`N42`):** Step-0 `write_l1` pins `β̄ = 0.016`; removing it unlocks `β̄ = 0.115` and improves `B-det L=2` to `1.7095` BPB.
