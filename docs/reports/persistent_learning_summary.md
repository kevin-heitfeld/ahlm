# AHLM Persistent Learning & Continual Adaptation Synthesis (N1–N31)

> **Scope:** Consolidated capstone summary of the AHLM continual-learning research arc (N1–N31), following the M2–M4 hierarchical byte-modeling study ([hierarchy_at_small_scale.md](hierarchy_at_small_scale.md)).
> **Primary backbones:**
> - **N16–N28 (`145.1M`):** `n16-bdet384-hmoe256-enwiki-144k` — `B-det 2/6/2` (`d = 384`, `127 KB` routed `FastMem`, `5×256×2×128` hybrid-topic `SlowMoE`, `0.78%` active), trained `< 1` epoch (`144k` steps, `360k` EnWiki articles) to `val = 1.1397` BPB.
> - **N28–N30 (`339.1M`):** `n28-bdet512-hmoe256-enwiki-144k` — `B-det 2/7/2` (`d = 512`, `H = 8`, `ff = 2048`, `127 KB` `FastMem`, `6×256×2×192` `SlowMoE`), trained `0.80` epochs (`144k` steps, `8.39 h` on a single L4) to **`val = 1.1214` BPB** (`ctx.bf1 = 1.0397`), paired with a native `1024d` `lo_hi` contrastive `SemanticKeyer`. Every N17–N30 continual-learning run executes **zero retraining**.

---

## 1. Architecture: 3-Timescale Complementary Learning Systems (CLS)

AHLM operates directly on raw UTF-8 bytes (`V = 256`, no tokenizer) and separates memory across three complementary timescales inspired by neuroscience's Complementary Learning Systems (CLS) theory:

```mermaid
flowchart LR
    B["Raw UTF-8 Bytes (V=256)"] --> ENC["B-det Byte Encoder (2L, W=31) + Learned Chunking"]
    ENC --> MAINLO["Main Trunk Lo (3L)"]
    MAINLO --> FM["Timescale 1: FastMem (127 KB)\nSparse Top-2 Gated Delta-Rule\n0-FLOP One-Shot Online State M"]
    FM --> MAINHI["Main Trunk Hi (3L) + Timescale 2: SlowMoE (256E, top-2)\nHybrid Local+Topic Routing, 0.78% Active\nParametric Lifelong Consolidation (0 B Stored)"]
    MAINHI --> DEC["B-det Byte Decoder (2L, W=31)"]
    B -. "Optional Timescale 3 (16-66 KB)\nTag / Tag-Free IDF 4-Gram / Embed" .-> EPI["EpisodicStore (Compact LRU)\nVerbatim Prefix Conditioning"]
    EPI -. "Exact Cue-Matched Context" .-> ENC
```

| Timescale / Module | Implementation | State / Storage | Update Mechanism | Role |
|---|---|---|---|---|
| **Byte Hierarchy (`B-det`)** | [bdet.zig](../../src/model/bdet.zig), [bdet_config.zig](../../src/model/bdet_config.zig) | Frozen backbone weights (`θ_0`) | Pretrained only (frozen during online adaptation) | Learned dynamic byte chunking (`~3.7–4.2 B/chunk`), `O(L)` KV-cached autoregressive decoding |
| **1. Fast Working Memory (`FastMem`)** | [fastmem.zig](../../src/model/fastmem.zig) | `127 KB` fixed associative matrix `M` (`fp16`) | Test-time gated delta-rule (`0` backprop FLOPs) | Immediate 1-shot entity/world absorption (`18–20×` lead-vs-body write selectivity); gradually released via `rel95` once consolidated |
| **2. Slow Parametric Memory (`SlowMoE`)** | [slowmoe.zig](../../src/model/slowmoe.zig), [online.zig](../../src/model/online.zig) | **`0 B` extra storage** (`256E × 2 × 128` sparse FFN experts in `main_hi`) | Online CLS consolidation (`--consolidate-scope main-moe`): live-doc + `FastMem`-teacher replay + `L_∞` trust region (`--anchor-clip`) + active-only `--sparse-adamw` + dual-anchor contrastive REM + per-expert stiffness | Durable cross-domain & lifelong adaptation (`1,024+` docs, 4–6 sequential domains) with `< 0.45%` held-out Wikipedia forgetting |
| **3. Compact Episodic Index (`EpisodicStore`)** | [episodic.zig](../../src/model/episodic.zig), [recall.zig](../../src/model/recall.zig) | Optional **`16–66 KB`** bounded LRU (`64–256` slots × `256 B`, honestly counted in `stored_bytes`) | Online LRU insertion (`intros`), tag or 100% tag-free IDF 4-gram + 256-bit Bloom lookup | Exact verbatim entity spelling & open-ended free recall (`98.7%` retrieval precision), super-additive with `SlowMoE` (`slow_epi`) |

---

## 2. Research Arc: N4 → N31 Progression

| Phase | Focus & Core Mechanism | Key Quantitative Breakthrough | Report |
|---|---|---|---|
| **N2–N4** | `WorldStream` benchmark (`doclex`, exact oracle) + sparse routed gated delta-rule `FastMem` | `3–8×` over B0 OGD (`η̄ = 0.20–0.24`, `91.9%` 64-doc retention, `0` online train FLOPs, `F ≤ 0.0003`) | [N4](persistent_learning_n4.md) |
| **N5** | First CLS generative replay + soft-KL consolidation into slow weights | Proved `FastMem → slow` transfer without raw docs + functional `θ_0` anchoring (`10–25×` less drift); exposed dense-capacity ceiling | [N5](persistent_learning_n5.md) |
| **N6** | Natural-text transfer on unmodified WikiText-103 (`nt-wiki`) | `B-det + FastMem` beats Flat by `−0.0626` BPB at `−42%` FLOPs, `100%` 64-doc retention, `15×` write selectivity; dense OGD drifts `+0.06..+0.44` BPB | [N6](persistent_learning_n6.md) |
| **N7** | `SlowMoE` (`32E`, `42M`) + frozen-backbone `--consolidate-scope main-moe` | First **zero-forgetting, zero-drift, raw-BPB-improving** slow-weight continual learning on natural English (`slowEnd +0.032`, `sDrf −0.0006`) | [N7](persistent_learning_n7.md) |
| **N8** | Hybrid Local+Topic routing (`64E`, `81.5M`, `3.1%` active) | `3.3–4.2×` over pure topic routing; `slowEnd +0.113..+0.136`, `early > late`, `ctxD +0.0004`, beats `FastMem` on all 3 schedules | [N8](persistent_learning_n8.md) |
| **N9** | Zero-storage `BOS`-only dreaming (`--replay-mode dream-cur`, `0 B` cues) | Removed all stored text cues; `slowEnd +0.223`, `lost = −0.17`, `netRawM0 −0.00206` BPB even with `--anchor-seqs 0` | [N9](persistent_learning_n9.md) |
| **N10** | Sub-`1.20` BPB scaling (`1.1943`), `256`-article (`2,080`-doc) stress test, `FastMem` release | Diagnosed late-epoch `FastMem` atrophy; on `256` articles `SlowMoE` holds `Q1 = 7.6× FastMem` (`sDrf +0.0002`) | [N10](persistent_learning_n10.md) |
| **N11** | `a100 + release` handoff & `< 1`-epoch authentic English Wikipedia (`265k` articles) | Interleaved `w256` `2.6× FastMem` (`lost = −0.01`); 1-epoch `nt-enwiki` cures overfitting & `FastMem` atrophy (`20×` selectivity) | [N11](persistent_learning_n11.md) |
| **N12** | Multi-slice live consolidation (`--cur-slices 3`) + `128E` `SlowMoE` (`113.2M`) | `3×` `slowEnd`, `5.3×` `η(τ)`; **key root-cause discovery**: coupled `--anchor-wd` before AdamW erases idle experts at full `lr` | [N12](persistent_learning_n12.md) |
| **N13** | Decoupled post-AdamW `anchor_decay` diagnostic | Confirmed idle-expert erasure (`lost: 0.73 → 0.08`), while proving coupled `anchor_wd` had been acting as an accidental trust-region clamp | [N13](persistent_learning_n13.md) |
| **N14** | Hard `L_∞` `--anchor-clip 0.005` + `--sparse-adamw` + `--anchor-refresh 16` | Eliminated N13 drift (`sDrf = 0.0000`) while unlocking **`12–35×` higher `SlowMoE` retention** (`w64` `slowAll +0.404`, `w256` `blk/int +0.209/+0.177`) | [N14](persistent_learning_n14.md) |
| **N15** | `1,024`-article (`16.8 MB`) zero-leakage stream + `rel95` handoff + 3-schedule proof | Beats `FastMem` `4.1×` (`blk`) & `5.5×` (`int`) over `8,224` docs; `rel95` cures `M`-saturation drift (`drf −0.0008`), beats `FM` on every raw metric | [N15](persistent_learning_n15.md) |
| **N16** | `256E` `SlowMoE` (`145.1M`, `0.78%` active) trained to **`val = 1.1397` BPB** | All-time perplexity record (`−0.1155` BPB vs `128E`); strict Pareto dominance over `FM` on all 3 schedules & `1,024` unseen articles | [N16](persistent_learning_n16.md) |
| **N17** | `4.57×` GPU speedup (`O(L)` KV-cache + grouped FP16 `SlowMoE`) + OOD transfer + `recall` | **`−0.437` arXiv, `−0.274` Python code, `−0.061` Books** (`0 B`, `< +0.0085` EnWiki forgetting); exposed recognition-vs-free-recall gap (`Task A`) | [N17](persistent_learning_n17.md) |
| **N18** | `--consolidate-on-intro` + free-recall ablations + 4-domain `nt-seq4-w1024` (`16.8 MB`) | Strict Pareto win from intro-parity fix; interleaved proves 4-domain capacity (`η 0.799`); sequential exposes OOD-to-OOD backward forgetting (`arXiv 20%`) | [N18](persistent_learning_n18.md) |
| **N19** | Dual-anchor contrastive REM (`cfg=1.5`) + EWC-lite `--expert-stiff` + LRU `EpisodicStore` | **Cures sequential OOD forgetting (`0 B`)**: arXiv `20% → 84%`, Code `51% → 92%`, `dEnW +0.0045`; tag-free `EpisodicStore` (`66 KB`) achieves `98.7%` precision & super-additive free recall | [N19](persistent_learning_n19.md) |
| **N20** | 6-phase multi-pass revisit (`nt-revisit6-w768`) + quartic stiffness + `slow_epi` + Task D embed | **Zero-shot forward transfer (`−0.1258`)** & **cumulative backward refresh (`arXiv₁ 115%`, `Code₁ 118%`, `Books₁ 109%`)**; `slow_epi` record **`1.71` hits (`+68%`)**; Task D neural embed diagnostic | [N20](persistent_learning_n20.md) |
| **N21** | Contrastive InfoNCE keyer (`131K`), `--router-adapt`, `--epi-copy-anchor` / `--epi-moe-scale`, `WorldStream-Mutable` + `--revision-unstiff` | **InfoNCE keyer cuts FP `100% → 6–19%`** (`78.5%` EnWiki any-hit, `3×` smaller keys); **`--epi-copy-anchor`** sets 4-dom record (`Mean4 −0.1320`, `Code 94.2%`, `dEnW +0.33%`); **`--revision-unstiff 0.75`** boosts revised `v2` `+35%` & flips `v2 > v1` (`35:1–67:1` hybrid override); falsified soft router repulsion & total-MoE damping | [N21](persistent_learning_n21.md) |
| **N22** | `--epi-delta-alpha` (`θ_0 + α Δθ`), `lo_hi` (`768d`) dropout keyer (`3k` worlds), zero-init `AddonMoE` (`16×r64`), `--revision-unlearn` | **`--epi-delta-alpha 0.25` solves episodic interference completely** (cures N21 `+0.37` BPB regression; beats `epi` on both `hits 1.01`/`arXiv 1.11`/`LCS 19.0 B` and `bf1 1.8330`); **joint `main-moe + AddonMoE` sets all-time 4-domain records (`Mean4 −0.1426`, `slow_eta 0.672`, `Code 111%`, `1.97` recall hits)** while exposing uncentered `s_topic` anisotropy; **`lo_hi` keyer cuts xpara FP `5–6×` (`3.1–6.2%`) & boosts precision `2–4.5×`**; **`--revision-unlearn` (`old_ep`) halves parametric `stale_hits` (`0.09 → 0.05`) & achieves `82.8% / 0.0%` hybrid override (`dEnW +0.0001`)** | [N22](persistent_learning_n22.md) |
| **N23** | Mean-centered (`s_topic − μ_0`) + quartic-stiffened `AddonMoE`, `10 KB` title-prompted revision unlearning, salient-entity `ent_sem` Task D fusion | **Shatters all-time 4-domain lifelong records (`Mean4 −0.1525` = `88.5%` of interleaved ceiling, `slow_eta 0.821` > interleaved `SlowMoE` `0.730`, `arXiv −0.4168 / 89.4%`, `Code 140%`, `cue=8 B` `slow_epi 1.03` > `epi`)**; **`entity`/`ent_sem` breaks Task D cross-paragraph ceiling `5–11×` (`12.9–23.8%` EnWiki, `9.3–14.8%` 4-domain `1,024w`)**; **`13 KB` title-cue unlearning boosts parametric `cue=8 B` `5.5×` (`10.2%`) & `cue=48 B` `61.7%` (`dEnW +0.0002`)** | [N23](persistent_learning_n23.md) |
| **N24** | Surprisal-gated (`--addon-claim-bpb`) + matched `512 B` `μ_0`/`σ_0` `AddonMoE`, calibrated `entity`/`ent_sem` Task D Pareto sweep | **All-time sequential 4-domain record `Mean4 −0.1641` (`95.2%` of interleaved ceiling `−0.1724`!)** while cutting held-out `dEnW` **`3.0×` (`+0.0177 → +0.0060`)** (`arXiv −0.4265 / 92.7%`, `Code −0.1856 / 118%`, `Books −0.0483` > ceiling, `cue=8 B` record `bf1 1.8273`); pure `addon-only` (`θ_0` 100% frozen) **doubles `Mean4` (`−0.0479 → −0.0968`) & cuts `dEnW` `7.4×` (`+0.0066`)**; calibrated **`entity` (`thr=1.75`)** hits **`5.0×` xpara recall (`7.0%` 4-dom, `46.2%` prec, `9.4%` FP; `10.5%` EnWiki, `52.9%` prec; `0.0%` FP at `thr=2.0`)** | [N24](persistent_learning_n24.md) |
| **N25** | Exact scoped early-stop `backwardEx`, GPU `AddonMoE` stiffness, `--task-d-only` (`15–20×`), low-FP `ent_sem` (`not3`), 6-phase revisit with `AddonMoE` | **Shatters 6-phase multi-pass revisit (`Mean6 −0.2254` vs N20 `−0.1938`, `arXiv₁ −0.5203 / 127%`, `Code₁ −0.2283 / 161%`, `lost 0.08`, zero-shot forward `arXiv₂ −0.1589` & `Code₂ −0.0978` = `3.47×` N20!)** with **zero new slots claimed on revisit (`bpb195`: `4/16` slots, `EnWiki₁ +0.0004`, `dEnW +0.0058`)**; **`ent_sem (t185_not3)` hits `6.2%` FP & `5.1×` xpara recall (`7.1%`, `39.7%` prec; `96.3%` lit exact)** (`entity@1.85`: `3.1%` FP, `55.4%` prec); **`15–20×` faster Task D sweeps**, **`−15%` `addon-only` time**, isolating dreaming as the remaining `online` bottleneck; confirms `cbpb = 1.55` optimal over `1.95` | [N25](persistent_learning_n25.md) |
| **N26** | Dream-pool amortization (`--dream-refresh 8/16`), KV-decode audit & 5-phase profiling | **Cuts dreaming `14.4×`** (`1,336 s → 93 s`) with **zero quality loss** and sets **`145M` all-time 4-domain record `Mean4 = −0.1697` (`98.5%` of interleaved ceiling!)** (`dEnW +0.0062`); falsifies starved single-block KV-decode kernel and isolates remaining `probes` / `anchor` / `train` breakdown | [N26](persistent_learning_n26.md) |
| **N27** | SM-saturated 2-launch KV-decode, `b_gen = 64` batched `recall`, static vs refreshing `θ_0` anchor discovery | **Cuts `dream + anchor` `12.8×`** (`1,788 s → 140 s`; `nt-seq4` learn-only **`14.8 min`**), speeds up all `recall` suites **`1.6–2.6×`**, hits `145M` **`Mean6 = −0.2266`** (`lost = 0.02`); proves static 64-seq `θ_0` anchor pool overfits (`dEnW` `2.0–2.6×` higher) → periodic `θ_0` refresh is essential | [N27](persistent_learning_n27.md) |
| **N28** | Single-batch periodic base anchor parity + **`339.1M` `B-det + H-MoE-256` scale-up** + `1024d` `lo_hi` keyer | `145M` hits **lowest 4-domain `dEnW = +0.0049`** (`1,581 s`, `97.3%` ceiling); **`339.1M` `n28`** reaches **`val = 1.1214` BPB** in `8.39 h` on 1×L4; **`1024d` keyer jumps EnWiki `embed` lit `50.8% → 70.7% @ 0% FP`**, xpara `2.7% → 6.2%`, `ent_sem` **`15.6%` (`50.6%` prec)**; EnWiki **`bf1 = 1.4438` (`top1 69.99%`)**; diagnoses `d=512` `AddonMoE` isotropy shift (`σ_0 = 1.792`) | [N28](persistent_learning_n28.md) |
| **N29** | Zero-retraining `339.1M` `AddonMoE` geometry calibration (`id_norm=1.65`, `nov=0.35`, `clip=0.03`) | **All-time best multi-domain AbsBPB (`1.6030` 4-dom, `1.6568` 6-phase)**, **zero EnWiki stream drift (`+0.0001` / `+0.0002`)**, **lowest `lost` (`0.245` 4-dom, `−0.05` 6-phase)**, super-100% OOD retention (`arXiv 101–133%`, `Code 173–219%`, `Books₁ 268%`), **`bf1 = 1.9710` / `tag8 1.8230`**, `4/16` clean slots; exposes `id_norm` coupling trade-off on prose `Books` (`−0.0074`) | [N29](persistent_learning_n29.md) |
| **N30** | Decoupled z-score `AddonMoE` (`--addon-zscore`, `--addon-route-id-norm 1.10`) + **10-domain 6-script multilingual lifelong stream (`nt-seq10-multi-w1280`)** | **Shatters `339M` 4-domain (`AbsBPB 1.5794`, `Mean4 −0.1597`, `Books 5.6×` to `−0.0412`, `arXiv 98.9%`, `Code 100%`, `dEnW +0.0067`, `bf1 1.9657`) & 6-phase (`AbsBPB 1.6236`, `Mean6 −0.2210`, `lost 0.02`)**; **`θ_0`-frozen `addon-only` triples `Mean4` (`−0.0985`) & cuts `dEnW` `9.8×` to `+0.0018`**; **`0 B` `SlowMoE` conquers all 10 domains & 6 UTF-8 scripts (`Mean10 −0.1476`, `EnWiki +0.0008`, `dEnW +0.0065`, Cyrillic `83%`, Greek `95%`, Arabic `93%`, Japanese `100%`)**; exposes cross-script prototype cone collapse in `AddonMoE` | [N30](persistent_learning_n30.md) |
| **N31** | Warm-start QA SFT (`--init-from`), **downstream continual factual QA & paraphrased belief revision (`nt-qa-eval`, `nt-qa-mutable`)**, multi-vector high-surprisal chunk retrieval (`mv_sem`), causal UTF-8 `AddonMoE` gating + slot forking | **Continual SQuAD `val` QA (`128w`)**: answer BPB `1.2792 → 1.1661` (`−0.1131`), `hybrid` **`EM 13.22%` (`1.52×`)**, `dEnW +0.0007`, `mv_embed` `3×` lower FP (`18.8%`, `89.4%` prec) & `mv_ent_sem` **`82.8%` xpara exact**; **Paraphrased QA belief revision**: **`+0.9660` BPB override margin**, `99.7%` stable retention, `slow_epi` **`EM 0.39% → 40.63%` (`104×`)**, **`56.3–62.5%` win / `0.0%` stale leak**, **`dEnW −0.0005`**; UTF-8 `--addon-sig-power 1.0` unlocks `ru/el/ar/ja` (`93–100%` ret, beating `SlowMoE`-only on `ru/el/ja`) while cleanly falsifying `--addon-fork-bpb` + unnormalized multi-slot summation | [N31](persistent_learning_n31.md) |

---

## 3. Verified Headline Results

All results below use the frozen Wikipedia-pretrained `n16-bdet384-hmoe256-enwiki-144k` checkpoint (`145.1M` params) with **zero retraining**.

### 3.1 Single-Domain Zero-Storage OOD Continual Transfer (N17, `0 B` extra)

Each stream contains `256` unseen worlds (`2,080` docs, `~4.2 MB`) from a completely non-Wikipedia domain:

| Target Domain | Control BPB Gain (`dCtrl`) | Rare Entity Net (`bf1_net`, `M=0`) | Ratio vs `FastMem` | Held-Out EnWiki Forgetting (`256` unseen windows, `M=0`) | Gain / Forgetting Ratio | Task B `bf1_top1` Gain (`M=0`) |
|---|---:|---:|---:|---:|---:|---:|
| **arXiv (LaTeX/Math)** | **`−0.437` BPB** | **`−0.150` BPB** | `80×` | `+0.0077` BPB (`+0.67%`) | **`57×`** | `+2.49 pp` |
| **Python Code** | **`−0.274` BPB** | **`−0.075` BPB** | `35×` | `+0.0085` BPB (`+0.73%`) | **`32×`** | `+4.95 pp` |
| **PG-19 Books** | **`−0.061` BPB** | **`−0.036` BPB** | `17×` | `+0.0073` BPB (`+0.63%`) | `8.4×` | `+1.49 pp` |
| **Unseen EnWiki (N18)** | `−0.003` BPB | **`−0.039` BPB** | `8×` | `+0.0032` BPB (`+0.28%`) | — | `+1.19 pp` |

### 3.2 Strict Sequential 4-Domain Lifelong Learning (`nt-seq4-w1024`, `EnWiki → arXiv → Code → Books`, `1,024` worlds / `8,224` docs / `16.8 MB`)

| Configuration | Extra Storage | EnWiki (P1) | arXiv (P2) Ret. | Code (P3) Ret. | Books (P4) | Mean 4-Dom Gain | `slowAll (M=0)` | `η(end)` | Held-Out EnWiki Drift (`dEnW`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `interleaved` (capacity ceiling, N18) | `0 B` | `−0.0005` | `−0.4384` | `−0.2030` | `−0.0478` | `−0.1724` | `0.730` | `0.799` | `+0.0049` (`+0.42%`) |
| N18 baseline (`c005-blk`, `θ_0`-only anchor) | `0 B` | `+0.0043` | `−0.0990` (`20%`) | `−0.1269` (`51%`) | `−0.0628` | `−0.0711` | `0.206` | `0.232` | `+0.0070` (`+0.60%`) |
| N19 `stiff6` (`--expert-stiff 6`) | `0 B` | `−0.0030` | `−0.2968` (`78%`) | `−0.1531` (`88%`) | `−0.0376` | `−0.1226` | `0.433` | `0.620` | **`+0.0030` (`+0.26%`)** |
| N19 `dual50-stiff6` (50% REM `cfg=1.5` + `stiff=6`) | `0 B` | `−0.0014` | `−0.3218` (`84%`) | `−0.1602` (`92%`) | `−0.0389` | `−0.1306` | `0.467` | `0.662` | `+0.0045` (`+0.39%`) |
| **N20 `t35-p2` / `t25-p4` (thresholded/quartic wall)** | **`0 B`** | **`−0.0014`** | **`−0.3249` (`85%`)** | **`−0.1619` (`93%`)** | **`−0.0391`** | **`−0.1318`** | **`0.478`** | **`0.677`** | **`+0.0048` (`+0.41%`)** |
| **N21 `copyanc-epi256`** (`--epi-copy-anchor`) | `66 KB` | `−0.0024` | `−0.3254` (`83%`) | `−0.1570` (`94%`) | `−0.0434` | `−0.1320` | `0.485` | `0.530` | **`+0.0039` (`+0.33%`)** |
| **N22 `moe-addon-da25` (Joint `SlowMoE + AddonMoE`)** | `66 KB` (`+3.93M` addon) | `+0.0143` | `−0.3827` (`87%`) | `−0.1606` (`111%`) | `−0.0414` | `−0.1426` | `0.672` | `0.643` | `+0.0175` (`+1.50%`) |
| **N23 `moe-addon-ctr0-da25` (Centered + Stiff `AddonMoE`)** | `66 KB` (`+3.93M` addon) | `+0.0154` | `−0.4168` (`89.4%`) | `−0.1777` (`140%`) | `−0.0308` | `−0.1525` | **`0.821`** | **`0.720`** | `+0.0177` (`+1.51%`) |
| **N24 `addon-only-bpb155` (`θ_0` 100% frozen, `cbpb=1.55`)** | `0 B` (`+3.93M` addon) | `+0.0074` | `−0.2674` (`56.2%`) | `−0.0956` (`62.4%`) | `−0.0317` | `−0.0968` | `0.456` | `0.449` | `+0.0066` (`+0.56%`) |
| **N24 `moe-addon-bpb155-da25` (`145M`, `cbpb=1.55`)** | `66 KB` (`+3.93M`) | `+0.0040` | `−0.4265` (`92.7%`) | `−0.1856` (`118%`) | `−0.0483` | `−0.1641` (`95.2%`) | `0.728` | `0.627` | `+0.0060` (`+0.51%`) |
| **N26/N28 `dref16-refbase` (`145M`, `dref=16`)** | **`66 KB` (`+3.93M`)** | **`+0.0033`** | **`−0.4473` (`93.6%`)** | **`−0.1891` (`120%`)** | **`−0.0477`** | **`−0.1697` (`98.5%`)** | `0.761` | `0.665` | **`+0.0049` (`+0.42%`)** |
| **N29 `n28-id165-c03` (`339M`, `4/16` slots)** | `66 KB` (`+6.29M`) | **`+0.0001`** | `1.8927` (`101.1%`) | `1.5766` (`172.6%`) | `1.7279` (`−0.007`) | Abs `1.6030` (`Δ −0.1362`) | **`lost 0.245`** | `bf1 1.9710` | `+0.0104` (`+0.90%`) |
| **N30 `n28-addon-only-zsc` (`339M`, `θ_0` frozen)** | `0 B` (`+6.29M`) | `+0.0029` | `1.9941` (`69.7%`) | `1.6391` (`72.9%`) | `1.7118` (`−0.024`) | Abs `1.6406` (`Δ −0.0985`) | `0.576` | `0.686` | **`+0.0018` (`+0.16%`)** |
| **N30 `n28-zsc-decoupled` (`339M`, `5/16` slots)** | **`66 KB` (`+6.29M`)** | `+0.0032` | **`1.8424` (`98.9%`)** | **`1.5635` (`100%`)** | **`1.6941` (`−0.041`)** | **Abs `1.5794`** (`Δ −0.1597`) | `0.794` | **`bf1 1.9657`** | `+0.0067` (`+0.58%`) |

### 3.3 6-Phase Multi-Pass Lifelong Revisit (`nt-revisit6-w768`, `EnWiki₁ → arXiv₁ → Code₁ → Books₁ → arXiv₂ → Code₂`, `768` worlds / `6,168` docs / `12.6 MB`)

`arXiv₂` and `Code₂` are 100% disjoint unseen papers/repositories introduced after `2,048+` docs of intervening domains:

| Configuration | Extra Storage | Zero-Shot Forward (`arXiv₂` first 16 intros) | `arXiv₁` End Ret. (Refresh on `arXiv₂`) | `Code₁` End Refresh | `Books₁` Ret. (Across 2 Revisits) | `EnWiki₁` End | `Mean6` BPB Gain | `lost` | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N18 baseline (`c005`) | `0 B` | `−0.1008` | `−0.3036` | `−0.1712` | `−0.0170` (`44%`) | `+0.0029` | `−0.1686` | `0.52` | `+0.0071` |
| **N20 `dual50-stiff6`** | **`0 B`** | **`−0.1235`** | **`−0.3640` (`95%` / `115%` peak)** | **`−0.1753` (`118%`)** | **`−0.0315` (`109%`)** | **`−0.0022`** | **`−0.1895`** | **`0.11`** | **`+0.0042` (`+0.36%`)** |
| **N20 `t25-p4-hybrid` (`epi256 + gate-fm`)** | `66 KB` | `−0.1258` | `−0.3759` | `−0.1757` | **`−0.0340` (`115%`)** | `−0.0019` | `−0.1938` | `0.10` | `+0.0046` (`+0.40%`) |
| **N25 `moe-addon-bpb195` (`4/16` slots, `0` new on revisit)** | `66 KB` (`+3.93M`) | `−0.1477` (`Code₂ −0.0674`) | `−0.5019` (`120.5%`) | `−0.2081` (`204%`) | `−0.0150` | **`+0.0004`** | `−0.2045` | `0.15` | `+0.0058` (`+0.50%`) |
| **N25 `moe-addon-bpb155` (`145M`, `11/16` slots)** | `66 KB` (`+3.93M`) | `−0.1589` (`Code₂ −0.0978`, `3.47×`) | `−0.5203` (`126.9%`) | `−0.2283` (`161%`) | `−0.0237` | `+0.0037` | `−0.2254` | `0.08` | `+0.0071` |
| **N27 `dref16` (`145M`, SM-sat decode, `1,082 s`)** | `66 KB` (`+3.93M`) | `−0.1523` (`Code₂ −0.1045`) | `−0.5331` (`134.8%`) | `−0.2289` (`167.5%`) | `−0.0158` | `+0.0113` | **`−0.2266`** | `0.02` | `+0.0139` *(static `θ_0`)* |
| **N29 `n28-id165-c03` (`339M`, `4/16` slots)** | `66 KB` (`+6.29M`) | Abs `1.6568` (`bf1 2.0568`) | `1.7964` (`133%`) | `1.5919` (`219%`) | `1.7379` (`268%`) | **`+0.0002`** | `Δ −0.1879` | **`−0.05`** | `+0.0074` |
| **N30 `n28-zsc-decoupled` (`339M`, `6/16` slots)** | **`66 KB` (`+6.29M`)** | **Abs `1.6236`** (`top1 58.97%`) | **`1.7695` (`125%`)** | **`1.5544` (`187%`)** | **`1.7182` (`−0.030`)** | `+0.0066` | **`Δ −0.2210`** | `0.02` | `+0.0073` |

### 3.4 3-Timescale Hybrid CLS & Verbatim Free Recall (`ahlm-bench recall`, N19–N20)

| Benchmark & Cue Mode | Regime | Extra Storage | Retrieval Prec. / FP | Word Hits (vs `base`) | Any-Hit % | Mean LCS | Notable Milestone |
|---|---|---:|---:|---:|---:|---:|---|
| EnWiki `w256`, **100% tag-free `cue=48 B`** (`content`) | `base` | `0 B` | — | `1.02` | `60.9%` | `23.6 B` | Pretrained baseline |
| EnWiki `w256`, **100% tag-free `cue=48 B`** (`content`) | `epi` (`θ_0 + Epi`) | `66 KB` | `98.7%` / `6.2%` | `1.49` (`+46%`) | `71.1%` | `27.8 B` | Pure episodic RAG |
| EnWiki `w256`, **100% tag-free `cue=48 B`** (`content`) | `hybrid` (`θ_end + M + Epi`) | `66 KB` | `98.7%` / `6.2%` | `1.61` (`+58%`) | `76.6%` | `28.8 B` | Super-additive CLS (`+0.12` > `epi`) |
| EnWiki `w256`, **100% tag-free `cue=48 B`** (`content`) | **`slow_epi` (`--epi-gate-fm`, `M=0`)** | **`66 KB`** | **`98.7%` / `6.2%`** | **`1.71` (`+68%`)** | **`77.3%`** | **`29.8 B`** | **All-time record (`+0.22` > `epi`, `η(end)=0.773`, `lost=0.10`)** |
| EnWiki `w256`, tag-only `cue=8 B` (`#NNNNNN\n`) | `slow_epi` (`M=0`) | `66 KB` | `100.0%` / `0.0%` | **`1.42`** (ctrl `0.10`) | **`68.4%`** | `24.6 B` | Breaks N17/N18 `0.00%` tag-only barrier (`+0.37%` netRec) |
| EnWiki `w256`, Task B rare-entity (`body_first`) | `slow_epi` (`M=0`) | `66 KB` | `100.0%` / `0.0%` | `bf1 1.3384` | `top1 72.33%` | — | **`32.80%` exact unseen entity spelling (`+7.54 pp` vs `base`)** |
| `nt-seq4-w1024`, **100% tag-free `cue=48 B`** (`epi1024`) | `hybrid` (`θ_end + M + Epi`) | `262 KB` | `98.7%` / `2.4%` | `1.90` (`3.52× base`) | `74.3%` | **`31.4 B`** | Beats `epi` on all 3 OOD domains (`arXiv`, `Code`, `Books`) |
| `nt-seq4-w1024`, **100% tag-free `cue=48 B`** (`epi1024`, N22 `da=0.25`) | **`hybrid` (`SlowMoE + AddonMoE + lo_hi` keyer)** | `262 KB` | `96.3%` / `15.6%` (`3.1%` xpara FP) | **`1.97` (`3.65× base`)** | **`74.6%`** | `30.4 B` | **All-time 4-domain record (`arXiv = 3.27` hits/world; `cue=8 B`: `1.01` hits, `LCS 19.0 B`, `bf1 1.8330`)** |
| `nt-mutable-w256`, belief revision (`128` revised + `128` stable, N22) | **`hybrid` (`--revision-unlearn 2.0 + da=0.25`)** | `66 KB` | `100%` (`tag`) / `sem_lex` | **`2.15` new / `0.05` stale** | **`82.8%` win / `0.0%` stale** | — | **Parametric `slow (M=0)` halves `stale_hits` (`0.09 → 0.05`, `win_new 63.3% / win_stale 1.6%`); `dEnW = +0.0001`** |

---

## 4. Scientific Scorecard: Solved, Cleanly Falsified, and Open Frontiers

### Solved
1. **Zero-forgetting parametric continual learning on real natural language (`0 B` extra storage):** Sparse `SlowMoE` (`256E`, `0.78%` active) + frozen backbone (`main-moe`) + `L_∞` `--anchor-clip` + `--sparse-adamw` + fresh `--anchor-refresh` retains knowledge over `1,024` unseen Wikipedia articles (`16.8 MB`) with `≤ 0.0008` BPB drift (`< 0.1%`).
2. **True zero-storage OOD continual adaptation:** A Wikipedia-only byte model adapts on-the-fly to LaTeX/arXiv (`−0.437` BPB), Python code (`−0.274` BPB), and PG-19 books (`−0.061` BPB) with `< 0.73%` held-out Wikipedia forgetting.
3. **Sequential OOD-to-OOD backward forgetting & lifelong multi-pass revisit (`0 B`):** Combining EWC-lite per-expert displacement stiffness (`--expert-stiff`) with dual-anchor contrastive REM self-distillation (`--self-anchor-frac 0.50 --self-anchor-cfg 1.5`) raises sequential 4-domain arXiv retention `4.2×` (`20% → 85%`) and Code `51% → 93%`, and produces zero-shot forward transfer (`−0.1258`) plus positive backward refresh (`arXiv₁ 115%`, `Code₁ 118%`, `Books₁ 109%`, `dEnW +0.36%`) across 6 sequential phases.
4. **Two-timescale `FastMem → SlowMoE` handoff:** `FastMem` absorbs 1-shot facts at `0` backprop FLOPs while `rel95` prevents `M`-saturation drift once `SlowMoE` consolidates them.
5. **Verbatim free recall & 3-timescale CLS complementarity:** Pairing `SlowMoE` with a bounded `16–66 KB` tag-free `EpisodicStore` yields `98.7%` retrieval precision and super-additive free recall (`slow_epi > hybrid > epi > slow > base`) while preserving evicted domains parametrically in `SlowMoE`.
6. **Practical GPU efficiency from scratch (Zig + CUDA/NVRTC):** Zero-sync grouped FP16 Tensor-Core `SlowMoE` + exact `O(L)` KV-cached `B-det` decoding cut end-to-end consolidation wall time **`4.57×`** (`96.5×` fewer dream FLOPs).
7. **Interference-free episodic delta interpolation & belief revision (N22–N23):** `--epi-delta-alpha 0.25` (`θ_epi = θ_0 + α Δθ`) completely cures N20/N21 episodic interference without ablating pretrained `θ_0` capacity; `--revision-unlearn 2.0` on superseded `old_ep` halves parametric stale-fact leakage (`0.09 → 0.05`) and achieves `82.8%` override win rate with `0.0%` stale wins (`dEnW +0.0001`), while `13 KB` title-prompted unlearning recovers `5.5×` parametric `cue=8 B` recall without an `EpisodicStore`.
8. **Near-ceiling sequential 4-domain & 6-phase revisit lifelong learning + `< 10%`-FP Task D fusion (N24–N29):** Surprisal-gated (`--addon-claim-bpb 1.55`) + length-matched `512 B` `μ_0` centered/stiffened `AddonMoE` with dream-pool amortization (`--dream-refresh 16`, `14.4×` fewer dream steps) and SM-saturated KV-decode pushes `145M` strict sequential 4-domain learning to **`98.5%` of the interleaved ceiling (`Mean4 = −0.1697`, `dEnW = +0.0049` with single-batch base anchor refresh)** and `Mean6 = −0.2266` on 6-phase revisit. Scaling `2.34×` to **`339.1M` (`n28`, `val = 1.1214`)** sets all-time best absolute BPB (`1.6030` 4-domain, `1.6568` 6-phase), zero EnWiki stream forgetting (`+0.0001` / `+0.0002`), lowest forgetting share (`lost = 0.245` / `−0.05`), `bf1 = 1.4438` (EnWiki) / `1.9710` (4-dom) / `2.0568` (6-phase), and `1024d` `lo_hi` keyer gains (`embed` lit `70.7% @ 0% FP`, `ent_sem` xpara `15.6% / 50.6% prec` on EnWiki; `96.3%` lit + `5.1×` xpara at `6.2%` FP on 4-dom `1,024w`).

### Cleanly Falsified (Do Not Retry Without a Structural Change)
- **Unsupervised single-level HPGM beating matched-compute `B-det` on short synthetic benchmarks (M4):** Causal boundary priors make unsupervised boundary discovery expensive, and `R_z` collapses after boundary release ([hierarchy_at_small_scale.md](hierarchy_at_small_scale.md)).
- **Coupled `--anchor-wd` inside AdamW (N12) vs. unclamped decoupled decay (N13):** Coupled weight decay erases idle `SlowMoE` experts at full `lr`; removing it without a hard trust region causes catastrophic manifold drift (`+0.14..+0.51` BPB) and fake `η > 1` artifacts. Hard `--anchor-clip` + `--sparse-adamw` is strictly superior to both.
- **Hard surprise-thresholded consolidation (`--surp-thresh 1.5`, N18):** Breaks token-level probability calibration, halving `slowAll` and raising drift `7×`.
- **Wider trust-region clips (`--anchor-clip 0.015–0.025`, N18) & synthetic title-cue stitching (`--cur-title-cue`, N18):** Wider clips raise drift and hurt free recall; spliced title cues corrupt byte-48 syntax transitions.
- **Uncontrasted self-anchors (`--self-anchor-cfg 0.0`, N19):** Without contrastive guidance against `θ_0`, `θ_self` dreams `100%` Wikipedia and fails to protect OOD domains (`arXiv` stays eroded); `cfg = 1.5` spontaneously dreams LaTeX + Python + Books.
- **Purely unsupervised frozen `B-det` chunk embeddings for Task D cross-paragraph retrieval (N20):** Frozen `embed` (`int8` centered cosine) carries real semantic signal (`15×–38×` above chance: `5.9–7.0%` EnWiki, `1.8–3.8%` 4-domain vs `0.0–0.2%` lexical) but suffers `100%` false-positive rate on unaligned queries without a contrastive InfoNCE projection head.
- **`FastMem`-blaming hypothesis for 4-domain `cue=8 B` arXiv drop (N20) & total-MoE scaling (N21):** `slow_epi (M=0)` proved the arXiv `cue=8 B` drop (`0.19` vs `epi 1.07`) comes from `SlowMoE` (`θ_end`); N21 `--epi-moe-scale 0.25` confirmed `4.7×` arXiv recovery (`0.89`), while proving scaling *total* `SlowMoE(θ_end)` toward `0` ablates pretrained `θ_0` capacity (`+0.35..+0.60` BPB) — delta-interpolation `θ_0 + α(θ_end − θ_0)` is required instead.
- **Soft free-expert repulsion on the pretrained `W_{r,topic}` router (`--router-adapt --router-free-reg`, N21):** Frozen local routing (`h_2 W_r`) still fills all 768 experts (`stfFr = 0.00`), while pushing `W_{r,topic}` degrades 4-domain `Mean4` (`−0.1309 → −0.1126 → −0.0967`) and raises EnWiki drift (`+0.0053 → +0.0079`).
- **Single-vector MLP keyer over frozen causal next-byte mean-pools for high-recall Task D (N22):** Upgrading to `lo_hi` (`768d`), dropout `0.15`, and `3,072` worlds cut cross-paragraph FP `5–6×` (`3.1–6.2%`) and boosted precision `2–4.5×` (`18.2–18.9%`), but confirmed a hard representation ceiling (`~2–3%` exact cross-paragraph recall, `pos = 0.290` vs `neg_max = 0.474`).
- **Uncentered `s_topic` prototype routing in `AddonMoE` (N22):** Raw residual-stream `s_topic` anisotropy caused 11/16 slots to claim during EnWiki and be reused by OOD domains (`dEnW +0.0496` in `addon-only`, `+0.0175` in joint), proving `μ_0` mean-centering + in-distribution dead-zone gating is required for zero-drift additive isolation.

- **Static `t = 0` `θ_0` anchor pool without periodic refresh (N27):** Replacing periodic `θ_0` anchor refresh with a static 64-sequence `t = 0` pool caused `SlowMoE` to overfit those 64 trajectories across `17k` steps, raising `dEnW` `2.0–2.6×` (`+0.0062 → +0.0160`); N28 single-batch periodic base anchor refresh cures this completely (`dEnW = +0.0049`) for only `+40 s`.
- **Single-block KV-decode FFN (`Grid = (n_act, 1, 1)`, N26):** Left 72–97% of L4 SMs idle at small batch sizes (`1.45×` decode regression); replaced in N27 by a 2-launch SM-saturated decode GEMV (`1.84–2.58×` speedup).

- **Cosine-only `AddonMoE` novelty routing across unseen non-Latin UTF-8 scripts (N30), `self_rem` CFG runaway (N31), and training `AddonMoE` on self-generated English `dream` rows during non-Latin blocks (N32–N33, solved N34):** Causal 16-bin UTF-8 byte-lead gating (`--addon-sig-power 1.0`) + disabling `AddonMoE` during `self_rem` CFG + `fork_bpb = 0` cured `dewiki`/`frwiki`/`m32` blowups. N33 proved Latin `AddonMoE` drift came from dream-loop model collapse on the `7` self-generated English `dream` rows (`enwiki 4.02, books 5.57` when unanchored, while `ru/el/ar/ja` stayed `94–100%` because UTF-8 gating kept them off English dreams). **N34 solved this completely** by isolating `AddonMoE` strictly to real live `cur` doc slices (`b = 0`) and OFF on all `dream`/`anchor` rows — setting all-time records on 10-domain / 6-script (`AbsBPB 1.9433`, `Mean10 −0.1645`, beating `SlowMoE`-only on all `9/9` OOD domains with `83–100%` ret on `8/9` domains, `dEnW +0.0108`) and 6-phase revisit (`AbsBPB 1.6059`).
- **Frozen `word_df` on later-doc boilerplate in `episodic.zig:indexSlotWords` (N32, fixed N33):** Skipping `word_df > 1` without incrementing true DF froze `"Question"`/`"Answer"` at `df == 2` on slots 0 & 1 (`1.6%` `mv_sem` Task B prec on `nt-qa-mutable`); tracking true later-doc DF + pruning `df > max_df` on `Store.save` raised `mv_sem` Task B precision **`47×` (`1.6% → 73.6–75.5%`)** and `slow_epi` EM **`17–18×` (`1.66% → 28.8–30.3%`)** while boosting `seq4` `entity` cross-para precision **`+27.5 pp` (`55.4% → 82.9%`)**.

### Open Research Frontiers (N35+)
1. **Z-calibrated multi-retriever score fusion & neural keyer trained on SQuAD + 4-domain:** Normalize `embed` and `mv_embed` confidence by control-score spread (and include QA/entity pairs in `keyer-train`) to push `512–1,024`-world tag-free Task B precision above `90%` across both heterogeneous SQuAD and templated dossiers.
2. **Multi-hop / compositional continual QA & reasoning (`HotpotQA` / multi-fact chaining):** Extend 3-timescale CLS from single-passage factual lookup to multi-document chaining (`k = 2` episodic hops + parametric synthesis).
3. **Scaling base pretraining beyond `< 1` epoch English Wikipedia (`1B` / multilingual pretraining):** Test `SlowMoE + cur-only AddonMoE + EpisodicStore` on a richer multilingual / instruction-tuned base where closed-book parametric EM and open-ended generation scale sharply.

---

## 5. Recommended CLI Recipes (Zero Retraining)

All commands assume the `ReleaseFast` binary (`zig build -Doptimize=ReleaseFast`) and the pretrained `n16-bdet384-hmoe256-enwiki-144k` checkpoint.

### A. Flagship `0 B` Zero-Storage Parametric Lifelong Consolidation (N19/N20)
```sh
ahlm-bench online \
  --run n16-bdet384-hmoe256-enwiki-144k \
  --data data/nt-seq4-w1024 --schedule blocked \
  --method consolidate --consolidate-scope main-moe \
  --consolidate-every 2 --consolidate-on-intro --consolidate-steps 6 \
  --replay-mode dream-cur --cur-per-step --cur-slices 3 --replay-seqs 4 --replay-len 192 \
  --distill-alpha 1.0 --lr 5e-5 --anchor-clip 0.005 --sparse-adamw \
  --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 \
  --self-anchor-frac 0.50 --self-anchor-cfg 1.5 \
  --expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0 \
  --release-mode uniform --release-decay 0.95 --save-final \
  --out my-lifelong-0b
```

### B. Flagship `66 KB` 3-Timescale Hybrid CLS (`SlowMoE + FastMem + Tag-Free EpisodicStore`)
Add the following flags to Recipe A (and evaluate generative recall afterward):
```sh
  --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key content --epi-gate-fm
```
```sh
ahlm-bench recall \
  --run my-lifelong-hybrid --data data/nt-seq4-w1024 --schedule blocked \
  --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
  --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key content
```

### Dataset Builders & Colab Harness
- Single-domain Wikipedia + OOD (`arXiv`, `code`, `books`): [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py)
- Sequential 4-domain `nt-seq4-w1024`: [scripts/build_n18_multidomain.py](../../scripts/build_n18_multidomain.py)
- 6-phase multi-pass revisit `nt-revisit6-w768`: [scripts/build_n20_revisit.py](../../scripts/build_n20_revisit.py)
- Belief revision `nt-mutable-w256`: [scripts/build_n21_mutable.py](../../scripts/build_n21_mutable.py)
- 10-domain multilingual & cross-script `nt-seq10-multi-w1280`: [scripts/build_n30_multilingual.py](../../scripts/build_n30_multilingual.py) · Per-domain matrix analyzer: [scripts/eval_domains.py](../../scripts/eval_domains.py)
- Downstream continual factual QA & paraphrased belief revision (`nt-qa-sft`, `nt-qa-eval`, `nt-qa-mutable`): [scripts/build_n31_qa.py](../../scripts/build_n31_qa.py) · QA checkpoint analyzer: [scripts/eval_qa.py](../../scripts/eval_qa.py)
- Google Colab L4 runner & packaging: [colab/ahlm.ipynb](../../colab/ahlm.ipynb), [colab/README.md](../../colab/README.md)

---

## 6. Complete Report & Design Index

### Research Planning Documents ([docs/planning/](../planning/))
- [ahlm_research_roadmap_and_mathematical_foundation.html](../planning/ahlm_research_roadmap_and_mathematical_foundation.html) — Problem statement, causality rules, metrics
- [ahlm_hpgm_architecture_b_v0.2.html](../planning/ahlm_hpgm_architecture_b_v0.2.html) — HPGM latent-hierarchy specification
- [ahlm_persistent_learning_v0.1.html](../planning/ahlm_persistent_learning_v0.1.html) — Persistent learning problem, WorldStream spec, gates G4–G7

### Experimental Reports ([docs/reports/](.))
- **Hierarchy (M2–M4):** [hierarchy_at_small_scale.md](hierarchy_at_small_scale.md) — Learned byte hierarchies at small scale (negative HPGM result + `doclex16` `B-det` win)
- **FastMem (N2–N4):** [persistent_learning_n4.md](persistent_learning_n4.md) — WorldStream, OGD/retrieval baselines, sparse routed gated delta-rule `FastMem`
- **CLS Consolidation & Natural Text (N5–N9):** [N5](persistent_learning_n5.md) (generative replay) · [N6](persistent_learning_n6.md) (WikiText-103 transfer) · [N7](persistent_learning_n7.md) (`SlowMoE` zero-drift) · [N8](persistent_learning_n8.md) (hybrid topic `64E`) · [N9](persistent_learning_n9.md) (zero-storage dreaming)
- **Long-Horizon Scaling & Trust-Region Discovery (N10–N16):** [N10](persistent_learning_n10.md) (`256`-article stress test) · [N11](persistent_learning_n11.md) (1-epoch EnWiki + handoff) · [N12](persistent_learning_n12.md) (`128E` + coupled-`anchor_wd` discovery) · [N13](persistent_learning_n13.md) (decoupled decay diagnostic) · [N14](persistent_learning_n14.md) (`--anchor-clip` + `--sparse-adamw`) · [N15](persistent_learning_n15.md) (`1,024`-article `16.8 MB` proof) · [N16](persistent_learning_n16.md) (`256E` `1.1397` BPB record)
- **OOD Lifelong Transfer, Multi-Pass Revisit, Belief Revision & 3-Timescale Hybrid CLS (N17–N25):** [N17](persistent_learning_n17.md) (`4.57×` speedup + OOD + `recall`) · [N18](persistent_learning_n18.md) (`--consolidate-on-intro` + `nt-seq4-w1024`) · [N19](persistent_learning_n19.md) (dual-anchor REM + stiffness + `EpisodicStore`) · [N20](persistent_learning_n20.md) (6-phase revisit + quartic stiffness + `slow_epi` + Task D embed) · [N21](persistent_learning_n21.md) (InfoNCE keyer + router adapt + `--epi-copy-anchor` + `WorldStream-Mutable` belief revision) · [N22](persistent_learning_n22.md) (`--epi-delta-alpha` + `lo_hi` keyer + `AddonMoE` + `--revision-unlearn`) · [N23](persistent_learning_n23.md) (centered stiffened `AddonMoE` `Mean4 −0.1525` + `10 KB` cue unlearning + `ent_sem` `9–11×` Task D) · [N24](persistent_learning_n24.md) (surprisal-gated `512 B` `AddonMoE` `Mean4 −0.1641` / `95.2%` of ceiling / `dEnW +0.0060` + calibrated `entity` `5×` recall at `9.4%` FP) · [N25](persistent_learning_n25.md) (exact scoped `backwardEx` + `15–20×` `--task-d-only` + `ent_sem` `6.2%` FP / `5.1×` recall + 6-phase revisit record `Mean6 −0.2254` / `3.47×` zero-shot `Code₂`)
- **Dream Amortization, SM-Saturated Decode, `339.1M` Scale-Up, 10-Domain Multilingual & Downstream Continual QA (N26–N34):** [N26](persistent_learning_n26.md) (`--dream-refresh 16`, `14.4×` faster dreaming, `145M` `98.5%` ceiling) · [N27](persistent_learning_n27.md) (SM-saturated KV-decode, `1.6–2.6×` batched `recall`, static `θ_0` anchor overfitting finding) · [N28](persistent_learning_n28.md) (single-batch base anchor `dEnW +0.0049` + `339.1M` `n28` scale-up `val 1.1214` + `1024d` keyer `70.7%` lit @ `0%` FP) · [N29](persistent_learning_n29.md) (calibrated `339.1M` `AddonMoE` `AbsBPB 1.6030`, zero EnWiki drift `+0.0001`, `lost 0.245 / −0.05`, `bf1 1.9710`) · [N30](persistent_learning_n30.md) (decoupled z-score `AddonMoE` records `AbsBPB 1.5794` 4-dom / `1.6236` 6-phase, `addon-only dEnW +0.0018`, `0 B` `SlowMoE` 10-domain 6-script `Mean10 −0.1476` / `dEnW +0.0065`) · [N31](persistent_learning_n31.md) (downstream continual SQuAD `val` QA `EM 13.22%` / `dEnW +0.0007`, paraphrased QA belief revision `+0.966 BPB` / `slow_epi EM 40.63%` / `0.0%` stale leak / `dEnW −0.0005`, `mv_sem` `3×` lower QA FP / `82.8%` xpara exact) · [N32](persistent_learning_n32.md) (100% tag-free strictly causal Task B QA, chunk-level MaxSim keyer `+4.7 pp` `seq4` lit exact, `self_rem` CFG fix) · [N33](persistent_learning_n33.md) (4×-scale `512`-world SQuAD `val` QA & 2×-scale `256`-world mutable QA, later-doc `word_df` fix `47×` `mv_sem` Task B prec, dream-loop forensics) · [N34](persistent_learning_n34.md) (**`cur`-only `AddonMoE` all-time records: 10-domain 6-script `AbsBPB 1.9433` (`Mean10 −0.1645`, beats `SlowMoE`-only on all `9/9` OOD domains, `83–100%` ret on `8/9` domains, `dEnW +0.0108`), 6-phase revisit `AbsBPB 1.6059`, `seq4` `code 1.5575`, `512w` SQuAD `−0.1275` BPB / `11.05%` tag-free EM (`86.8%` of oracle) / `dEnW +0.0003`, `256w` mutable `+1.0025` BPB margin / `34.38%` tag-free `embed` EM / `64.1%` / `0%`-stale `mv_sem` / `dEnW +0.0005`**)
