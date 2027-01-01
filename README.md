# AHLM — Adaptive Hierarchical Language Modeling

AHLM is a from-scratch Zig + CUDA research project studying two open problems of modern
Transformers on **raw UTF-8 bytes** (`V = 256`, no tokenizer):

1. **Learned multi-level byte hierarchies (M2–M4, N44–N48b):** deterministic dynamic chunking
   (`B-det` `L = 1` & unified `L = 2` with `--pool-gate`, `--l1-cls`, and zero-parameter
   per-L1-query compressed-key sparse global attention `--l2-route-l1`) vs. `2×` faster
   self-stabilized causal semi-Markov latent hierarchies (`HPGM` with `--z-cat-bal`,
   `--rate-weight`, and $O(T)$ KV-cached prior generation).
2. **Lifelong continual & one-shot learning without catastrophic forgetting (N1–N48b):** a
   **3-timescale Complementary Learning Systems (CLS)** architecture combining `B-det` dynamic
   chunking (scaled to **`459.6M` params** with `--pool-gate` & `--dec-window 128` pretrained on 12 domains / 6 scripts, and unified into `L = 2` `--l1-cls --l2-route-l1` + optional `1 KB` zero-English-drift script-adaptive UTF-8
   chunking `--chunk-utf8-adapt`), `0`-FLOP routed gated delta-rule **`FastMem`**, sparse
   hybrid-topic **`SlowMoE`** (`256` experts, `0.78%` active) + optional surprisal-gated
   centered/z-scored/UTF-8-signature-gated **`cur`-only dynamic `AddonMoE`** (`--addon-dynamic`
   recycle-before-merge) with dream-pool amortization, trust-region/stiffness/contrastive-REM,
   closed-loop anchor-KL meta-plasticity (`--auto-plasticity`), bidirectional + Z-verified semantic
   sleep-time bridge consolidation (`--bridge-consolidate --bridge-semantic`) + ripple unlearning,
   **sleep-time grounded QA & rationale distillation** (`--sleep-synth --ctx-distill-bridge
   --sleep-tagfree-chain --sleep-rationale`), and **dedicated eviction-triggered sleep
   consolidation** (`--evict-consolidate --evict-unstiff`), paired with an optional bounded LRU
   **`EpisodicStore`** (`16 KB – 14.9 MB`, up to **`10,240+` episodes**) with **100% tag-free
   autonomous contradiction detection & in-place supersession (`--auto-contradict`)**, SIMD 2-level
   spherical IVF / PLAID centroid-MaxSim (`--epi-ivf-clusters`), exact prefix-filtered 4-gram &
   salient-word postings, template-stripped universal QA+prose MaxSim keyers, adaptive `k`-hop
   chaining, causal familiarity-gated rationale self-recall, and a **unified `~11 KB` learned
   end-to-end `MemController` (`--mem-ctrl`, `ahlm-bench ctrl-train`)** replacing 25+ hand-tuned
   routing, abstention, hop-depth, 3-timescale blending, and eviction/release thresholds.

> **Start here — Consolidated Research Reports:**
> - **Persistent Learning & Continual Adaptation Synthesis (N1–N48b):**
>   [docs/reports/persistent_learning_summary.md](docs/reports/persistent_learning_summary.md)
>   *(architecture, master results table, solved vs. cleanly falsified hypotheses, CLI recipes, and complete N4–N48b report index)*
> - **Learned Hierarchies at Small Scale (M2–M4, `doclex16` & `doclex32`):**
>   [docs/reports/hierarchy_at_small_scale.md](docs/reports/hierarchy_at_small_scale.md)

## Headline Results (N16–N48b, Zero Retraining + Lightweight QA SFT)

All continual-learning results below run **zero retraining** on a single Wikipedia-only byte-level
checkpoint (`n16-bdet384-hmoe256-enwiki-144k`: `145.1M` params, `val = 1.1397` BPB; and scaled
**`n28-bdet512-hmoe256-enwiki-144k`**: `339.1M` params, `B-det 2/7/2`, `d = 512`, `6×256×2×192`
`SlowMoE`, `< 1` epoch English Wikipedia, **`val = 1.1214` BPB**):

| Capability / Benchmark | Mechanism & Extra Storage | Verified Headline Result | Report |
|---|---|---|---|
| **Long-horizon Wikipedia** (`1,024` unseen articles, `16.8 MB`) | `SlowMoE` + `rel95` (`0 B` extra) | `4.1–5.5×` `FastMem` (`finA = 1.2357`), zero drift (`sDrf ≤ +0.0008`), beats `FM` on all 3 schedules; `339M` `256w` hits **`bf1 1.4438` (`top1 69.99%`)**, `slow_epi 1.60` hits | [N15](docs/reports/persistent_learning_n15.md) · [N16](docs/reports/persistent_learning_n16.md) · [N28](docs/reports/persistent_learning_n28.md) |
| **Zero-storage OOD & 10-domain 6-script transfer** (`arXiv`, `Code`, `Books`, `DE/FR/RU/EL/AR/JA`) | `SlowMoE` (`0 B`) + **`cur`-only UTF-8 `AddonMoE`** (`M=16`, N34) | Single OOD: `−0.437` arXiv, `−0.274` code, `−0.061` books (`< 0.73%` `dEnW`); **10-domain 6-script sequential (`10,280` docs)**: `0 B` `SlowMoE` (N30) `1.9602` (`Mean10 −0.1476`, `dEnW +0.0065`); **`cur`-only `AddonMoE` (N34) all-time record `AbsBPB 2.1078 → 1.9433` (`Mean10 −0.1645`)**, **beats `SlowMoE`-only on all `9/9` OOD domains** (`arXiv 83%`, `Code 89%`, `DE 90%`, `FR 94%`, `RU 95%`, `EL/AR/JA 100%`, `dEnW +0.0108`)! | [N17](docs/reports/persistent_learning_n17.md) · [N30](docs/reports/persistent_learning_n30.md) · [N34](docs/reports/persistent_learning_n34.md) |
| **Strict sequential 4-domain** (`EnWiki → arXiv → Code → Books`, `16.8 MB`) | `SlowMoE` REM + quartic stiffness + decoupled z-score `AddonMoE` (`--addon-zscore`, `--addon-route-id-norm`) | `145M` (N26/N28): **`Mean4 = −0.1697` (`98.5%` ceiling)**, `dEnW = +0.0049`; **`339M` (N30)**: all-time record **AbsBPB `1.5794`** (`Mean4 −0.1597`), `arXiv 1.8424 (98.9%)`, `Code 1.5635 (100%)`, `Books 1.6941 (−0.041)`, `dEnW +0.0067`, **`bf1 1.9657` (`60.75%`)** (`5/16` slots); pure frozen-`θ_0` `addon-only`: **`Mean4 −0.0985` at `dEnW = +0.0018`**! | [N19](docs/reports/persistent_learning_n19.md) · [N26](docs/reports/persistent_learning_n26.md) · [N29](docs/reports/persistent_learning_n29.md) · [N30](docs/reports/persistent_learning_n30.md) |
| **6-phase multi-pass revisit** (`EnWiki₁ → arXiv₁ → Code₁ → Books₁ → arXiv₂ → Code₂`) | `SlowMoE` + `cur`-only z-score `AddonMoE` (`66 KB` + `6.29M`, `--dream-refresh 16`) | `145M` (N25–N27): `Mean6 = −0.2266`; `339M` (N30): `AbsBPB 1.6236` (`Mean6 −0.2210`, `lost 0.02`, `dEnW +0.0073`); **`339M` `cur`-only `AddonMoE` (N34)**: all-time record **`AbsBPB 1.6059`** (`arXiv 1.8855 / 88%`, `Code 1.5751 / 100% / bf1_d −0.224`, `Books 1.7201`, `dEnW +0.0113`)! | [N20](docs/reports/persistent_learning_n20.md) · [N25](docs/reports/persistent_learning_n25.md) · [N30](docs/reports/persistent_learning_n30.md) · [N34](docs/reports/persistent_learning_n34.md) |
| **Verbatim free recall, Task D & belief revision** (`EnWiki`, `4-domain`, `WorldStream-Mutable`) | 3-timescale CLS (`13–66 KB`, `--epi-delta-alpha 0.25`, `1024d` `lo_hi` keyer, `ent_sem`/`mv_sem`, `--revision-unlearn`) | **`339M` `1024d` keyer (N28/N31)**: EnWiki `embed` lit **`70.7% @ 0% FP`**, `ent_sem` xpara **`15.6%` (`50.6%` prec)**; `4-dom 1,024w` **`96.3%` lit + `5.1×` xpara (`7.2%`) at `6.2–9.4%` FP** (`mv_embed` lit **`44.0%`**, `9.4%` FP); **`1.94–1.97` 4-dom hits**, **`LCS 30.5 B`**; **belief override `82.8% / 0.0%` stale** (`dEnW +0.0001`); SM-saturated batched `recall` `1.6–2.6×` faster | [N21](docs/reports/persistent_learning_n21.md)–[N25](docs/reports/persistent_learning_n25.md) · [N27](docs/reports/persistent_learning_n27.md) · [N28](docs/reports/persistent_learning_n28.md) · [N31](docs/reports/persistent_learning_n31.md) |
| **Downstream continual factual QA & paraphrased belief revision** (`SQuAD val` up to `512w`, `nt-qa-mutable` up to `256w`) | `339M` `--init-from` 15-min QA SFT + 3-timescale CLS (`SlowMoE + FastMem + EpisodicStore`, `--epi-task-b-tagfree`, `--epi-z-fusion --epi-z-admit 4.5`, template-stripped universal `mv_sem`) | **4×-scale Unseen SQuAD `val` (`512w`, `2,048` docs, N34–N38)**: answer BPB **`1.3283 → 1.2008` (`−0.1275`)**, **`dEnW +0.0003–0.0008`**, **100% tag-free `z_mv_sem`** `79.7%` Task B prec, **`70.7%` `xpara` exact @ `40.6%` FP**, **`11.00%` `slow_epi` / `10.79%` `hybrid` EM** (`n38` universal within `0.20 pp` at lower FP); **2×-scale Paraphrased QA belief revision (`256w`, N38 universal keyer)**: all-time record **`+1.0047` BPB override margin**, `99.7%` stable, **`dEnW +0.0001`**, **100% tag-free `z_mv_sem` `94.5%` Task B prec (`+7.3 pp`), `81.6%` `xpara` exact (`+9.3 pp`) @ `92.5%` prec & `31.3%` FP (`1.9×` lower), `bf1 1.1421`, `EM 34.62%` & `64.1%` `epi` / `46.1%` `slow_epi` / `0.0%` stale override**! | [N31](docs/reports/persistent_learning_n31.md)–[N35](docs/reports/persistent_learning_n35.md) · [N38](docs/reports/persistent_learning_n38.md) |
| **Multi-hop compositional continual QA, 3-hop ripple revision & semantic bridge consolidation** (`HotpotQA val` `192w`/`384` articles, `Ripple-2` `320` eps, `Ripple-3` `384` eps) | `339M` 3-timescale CLS + **adaptive `k`-hop tag-free chaining (`--epi-hops 1..4 --epi-hops-adaptive`)** + **bidirectional + Z-verified semantic sleep-time bridge consolidation (`--bridge-consolidate --bridge-semantic`)** + `n38` universal keyers + elastic `sft-mix3k` | **Real `192w` (`384`-article) HotpotQA `val` (raw `Question:`, N36–N39)**: `--bridge-semantic` **`2.15×` consolidated bridges (`212 → 456`, `+200` semantic)**, setting all-time **parametric `full` EM `21.88%` (`+4.69 pp` over base, `+18%` `slow` hits, `dEnW +0.0093`)** and adaptive `k = 3` hits **`43.75%` (`sft36`) / `42.71%` (`sft-mix3k`) `slow_epi` EM** (`79.2–79.7%` joint exact, `mean 2.02` hops); **2-Hop Ripple (N36–N37)**: **`111×` parametric override margin (`+0.1076` BPB)**, **`100.0%` exact chaining**, **`40.45%` `slow_epi` EM @ `dEnW = 0.0000`**; **3-Hop Ripple-3 (`Org → Dir → Uni`, N37–N39)**: **`100.0%` exact tag-free 3-hop chaining (`mean 3.00`), all-time record `54.69%` `slow_epi` & `epi` EM (`100%` oracle parity), `98.4%` `hybrid` (`63/64`) / `95.3%` `slow_epi` / `0%`-stale override, and `23.4%` pure parametric `full` override (`3.0×` N38)**! | [N36](docs/reports/persistent_learning_n36.md)–[N39](docs/reports/persistent_learning_n39.md) |
| **Sublinear `10K+`-episode retrieval, EVT reranking & eviction-triggered consolidation** (`10,240` eps, bounded `SQuAD`/`HotpotQA`/`seq4`) | `EpisodicStore` (`14.85 MB` IVF `C=256`, PLAID `mv_ivf`, exact 4-gram/word postings, `--epi-rerank`) + **`--evict-consolidate` (`topQ` surprisal, 2-pass flush, `--evict-unstiff 0.35`)** | **`10,240`-episode scale test (N40/N40b)**: **`2.12 ms/q` end-to-end (`23.7×` faster than linear `z_mv_sem`, `entity 9 µs`, `embed 0.12 ms`, `mv_embed 1.14 ms [11.6×, 99.6% ret]`, exact `content 1.90 ms [19.8×]`)**, **`2.44×` lower FP (`34.4% → 14.1%`)** at **`88.6%` prec (`+4.4 pp`)**, flat Q1–Q4 Task B QA (**`97.2%` hit / `93.1%` prec, `bf1 −0.4395`, `20.7%` EM = `2.63×` base**); `rerank` cuts `512w` SQuAD FP `−15.6 pp` (`+9.3 pp` prec) & hits **`100%` prec / `6.25%` FP (`0%` `lit` FP)** on HotpotQA; **eviction consolidation (`+4–6%` wall time)** lifts pure parametric `SlowMoE (M = 0)` on **all 3 bounded benchmarks** (**`+31%` SQuAD `slow η`**, **`−0.0245` BPB / `2.10×` Q1 recall** on HotpotQA, **`1.74×` arXiv & `6.83×` Code evicted recall** on `seq4`, `dEnW ≤ +0.0108`)! | [N40](docs/reports/persistent_learning_n40.md) |
| **Closed-book multi-hop sleep synthesis, tag-free deductive chains & verified self-recall** (`Ripple-3`, bounded/full `HotpotQA`, bounded `SQuAD`) | `0 B` `SlowMoE` + **`--sleep-synth --ctx-distill-bridge --sleep-tagfree-chain --surp-thresh 0.85`** + **`--self-recall-min-lift 0.15`** | **3-Hop Ripple-3 (N41b)**: closed-book `slow (M = 0)` slashes **`bf1 1.5566 → 1.2395` (`−0.317` vs N39)**, nearly doubles **EM (`6.94% → 11.46%`; `full 12.33%`)**, jumps **closed-book belief-revision override `10.6×` (`3.1% → 32.8%`; `full 34.4%`)**, and hits **negative EnWiki forgetting (`dEnW = −0.0017`)**; **HotpotQA `cap=192` & full**: `slow (M = 0)` hits **`29.0–29.8%` `η_end`, `1.0141` BPB, `79.90%` `top1`** (**beating raw bounded `epi 78.44%` with `0 B`!**), `19.79–20.31%` EM, **`slow_epi & hybrid 43.23%` EM**, `83%` of evicted articles already consolidated, and **`−39%..−40%` lower `dEnW` (`+0.0065–0.0074`)**; causal `--self-recall-min-lift 0.15` eliminates hallucination drift across all 4 suites! | [N41](docs/reports/persistent_learning_n41.md) |
| **Closed-book rationale distillation, 100% tag-free belief revision, auto-plasticity, dynamic `AddonMoE` & script-adaptive UTF-8 chunking** (`Ripple-3`, `HotpotQA`, `Mutable 256w`, `SQuAD 512w`, `10-domain 6-script`, `doclex16/32`) | `--sleep-rationale`, `--self-recall-mode rationale`, `--auto-contradict`, `--auto-plasticity`, `--addon-dynamic`, `--chunk-utf8-adapt`, `--sf-no-fb-tax`, `L2 + L1 FastMem` | **Rationale distillation (N42)**: `slow (M=0)` hits **`1.1213`** (`slow_epi` EM **`55.56%`**, `dEnW −0.0014`) on Ripple-3 & **`0.9685`** (`top1 80.37%`) on HotpotQA, jumping verified self-recall activation to **`89.6%` (`172/192`, `+0.46 bpb` lift, `+1.22–1.56 pp` EM)**; **100% tag-free `--auto-contradict` (N42b)**: **`192/192 TP, 0 FP, 0 FN` (`100.0% P/R`)** across Ripple-3 (`slow 50.0%` / `hybrid 100.0%`) & `256w` Mutable QA (`slow bf1 1.1449`, `slow_epi 70.3% / 0%` stale, `dEnW +0.0009`); **Self-regulation & dynamic capacity (N42b)**: calibrated `--auto-plasticity` cuts SQuAD `dEnW` to **`+0.0099`** (`0.44×` LR), and recycle-first `M=12` `AddonMoE` + `c<=2`-locked `ChunkUtf8Adapter` matches N34 (`Mean10 −0.1626`, `25%` fewer params, `0.000000` English drift, beats fixed chunker on `de/el/ar/ja`); **Hierarchy (N42/N42b)**: `--sf-no-fb-tax` cures `doclex16` HPGM (`4.75 B/seg`, Syl F1 `0.406`, `R_z 3.2×`, IWAE **`1.6980`**), `L2 + 64`-bank L1 FM hits **`1.7095`** on `doclex32`! | [N42](docs/reports/persistent_learning_n42.md) · [hierarchy](docs/reports/hierarchy_at_small_scale.md) |
| **Unified learned end-to-end `MemController`** (`Ripple-3`, `HotpotQA`, `Mutable 256w`, `SQuAD 512w`, `10,240`-episode scale) | **ONE `2,602`-param (`~11 KB`) 4-head controller** (`--mem-ctrl`, `ctrl-train`, `6.3 s` CPU, uniform `--epi-hops 3`, zero hand-tuned thresholds!) | **Zero-shot across all 5 held-out benchmarks (N43/N43b)**: auto-calibrates hop depth (**`1.00` Mutable / `1.09` SQuAD / `1.93` HotpotQA [`81.2%` H2 @ `95.5%` P] / `3.00` Ripple-3 [`100%` H1/2/3 @ `100%` P]**); **beats every single pathway on BPB everywhere** & sets all-time records: **Ripple-3 `CTRL 0.8740` (`86.18%` top1, `54.17%` EM, `slow 51.6%` override, `dEnW −0.0017`)**, **HotpotQA `CTRL 0.5759` (`88.31%` top1, `41.67%` EM) & all-time closed-book `CTRL_CB 20.83%` EM**, **Mutable `256w` `xpara 88.3% @ 100% P` (`39.31%` EM N43, `94.5% / 0%`-stale Task A N43b)**, **bounded SQuAD `cap=128` `1.3251` / `8.17%` EM (`dEnW +0.0097`)**, and **`10,240`-episode scale (`0.8667` BPB / `21.68%` EM / `93.9%` P / `1.6–6.2%` FP = `2.3–8.8×` lower than EVT `rerank`)**! | [N43](docs/reports/persistent_learning_n43.md) |
| **Real long-context byte hierarchies (`16–32 KiB` PG-19 Books & Python Code)** | Balanced discrete `--z-cat` (`K=64`, `--z-cat-bal 0.5`, `--sf-no-fb-tax`) HPGM & unified gated `L = 2` `B-det` (`--dec-window 256 --mid-window 64 --pool-gate`, streaming `KvCache`) | **Unified `L = 2` `B-det` beats `Flat W=1024` on BOTH `32 KiB` domains at `~30%` fewer FLOPs, and `32 KiB` discrete HPGM shatters prose records (N44–N45b)**: **ONE unified `L = 2` `B-det+pgate` (`dw=256, mw=64`)** beats `Flat W=1024` overall & on `far_recur` on BOTH **`32 KiB` Python code (`0.8890` [best `0.8863`] vs `0.8934`, `far 1.5117`, `−31.9%` FLOPs `5.09 MF/B`, `+3.7%` faster `567 kB/s`)** AND **`32 KiB` PG-19 books (`1.5973` vs `1.6017`, `far 1.8312`, `−27.5%` FLOPs `5.42 MF/B`)** (`16 KiB` `L=1` code `0.9148`, `far 0.9548`); **`32 KiB` balanced discrete HPGM (`64/64` codes, `W=4`)** shatters `books32` at **`1.5727` ELBO / `1.5263` `IWAE64`** (`−0.075` vs `Flat W=1024`, **`far 1.8019`**, `5.22 MF/B` = `−30.1%` FLOPs, `81.3%` word-end F1, `100%` UTF-8 prior samples `ref_bpb 1.9332`)! | [N44](docs/reports/persistent_learning_n44.md) · [N45](docs/reports/persistent_learning_n45.md) · [hierarchy](docs/reports/hierarchy_at_small_scale.md) |
| **Unified `460M` Next-Gen Multi-Domain Base + GPU Speedups & FP-Calibrated `MemController` (`d=768`, `--pool-gate`, `--dec-window 128`, 12 domains / 6 scripts)** | `n46-bdet768-pgate-hmoe256-multimix-144k` (`val = 0.9870`, `14.0 h` on 1×L4) + elastic SFT (`val = 0.19995`, `+0.0001` drift) + `1536d` `n46b` keyers + `n46d-mem-ctrl` + `forwardPrefillKv` (`2.8–3.1×` faster `dream`, `1.7–1.9×` faster `recall`) + active-expert fused SlowMoE optimizer (`19–23%` faster `train`, **`1.44–1.62×` total `online` speedup!**) | **Shatters `n28` across every major continual benchmark at `0.0%` `xpara` `ctrl_FP` on 4/5 suites (N46–N46d)**: **10-dom / 6-script `seq10`** plunges **`AbsBPB 1.9433 → 1.1676` (`−0.776` BPB, `dEnW +0.0025`)**; **real `192w` HotpotQA `val` (100% tag-free)** hits **`59.90%` `epi` / `58.85%` `CTRL` EM (`bf1 0.4665`, `81.8%` J2, N46c)** and **`0.0%` `ctrl_FP` / `57.81%` `CTRL` / `LCS 81.3 B` + all-time closed-book `21.35%` `CTRL_CB` & bounded `cap=192` `34.90%` `slow_epi` EM (N46d)** (`42.71%` zero-SFT); **Mutable `256w`** shatters records at **`50.78%` `slow_epi` / `50.73%` `CTRL` / `50.44%` `hybrid` EM (`512/512` `100%` hit, `128/128` `100%` P/R, margin `+1.0326`, `0.0%` `ctrl_FP` @ `99.2%` P, Task A `83.6% / 0%`-stale, `slow 1.0965`)**; **`10,240`-episode scale** hits **`29.74%` `CTRL` EM (`3.14×` base, `+8.06 pp` vs `n28`, `bf1 0.8284`, `2.52 ms/q`, `0.0%` `ctrl_FP` @ `95.1%` P)**; **512w SQuAD `val`** hits **record `CTRL bf1 1.2450` / `CTRL_CB 1.3356` (`ctrl_FP 15.6%` = `4×` lower, `12.23%` N46b EM)**; **Ripple-3** hits **`64/64` (`100%` P/R), `slow_epi 48.78%` / `CTRL 48.61%` EM (`LCS 130.6 B`, `0.0%` `ctrl_FP`) & record closed-book `slow 15.10%` / `slow_sr 15.45%` EM**! | [N46](docs/reports/persistent_learning_n46.md) |
| **Unified Track 1 + Track 2 Backbone (`L = 2` CLS + Sparse Global L1 Attn) & `2×` Faster Self-Stabilized `HPGM`** (`WorldStream`, unseen EnWiki `256w`, `16–32 KiB` Books) | `L = 2 B-det` (`--pool-gate --l1-cls --l2-route-k 16 --l2-route-l1`, zero new params, $O((T/16)^2)$ global + per-L1-query compressed-key sparse global attn) & packed `HPGM` (`--rate-weight`, $O(T)$ KV prior gen) | **Merges Track 1 & Track 2 into ONE superior backbone (N47–N48b)**: **N48b (`--l1-cls --l2-route-l1`) unanimously beats `L = 1 B-det` across EVERY SINGLE REGIME of unseen EnWiki `256w` online continual learning & 7-regime recall (`base 2.0607`, `slow 2.0236`, `epi 1.8262 / 50.8% hit / 25.2 B LCS`, `slow_epi 1.8052 / 62.64% top1 / 16.97% WE`, `hybrid 1.8047`, prequential `later_bf1 1.7756`, `2.64×` `η_end`, `dEnW +0.0028`)**, closes `89%` of `4 KiB` `WorldStream` (`1.3055` vs `1.2998`), and sets **new all-time `32 KiB` Books records (`1.5481` BPB, `far_recur 1.7568`, `near_recur 2.0304`) at `−11.2%` fewer inf FLOP/B than `Flat W = 1024` (`6.63` vs `7.47 MF/B`)**; **`2×` faster `HPGM`** (`413 kB/s` on `32 KiB` books, `1.5342` `IWAE64`, `0`-teacher `--rate-weight`) beats `L = 2 B-det+pgate` at `d = 512` by **`−0.0519` BPB (`−0.1246` `far_recur`, `−8.1%` FLOPs)**! | [N47](docs/reports/persistent_learning_n47.md) · [N48](docs/reports/persistent_learning_n48.md) |

The original design and research plans live in [docs/planning/](docs/planning/):

- [ahlm_research_roadmap_and_mathematical_foundation.html](docs/planning/ahlm_research_roadmap_and_mathematical_foundation.html) (v0.1: problem definition, positioning, causality rules, metrics)
- [ahlm_hpgm_architecture_b_v0.2.html](docs/planning/ahlm_hpgm_architecture_b_v0.2.html) (v0.2: HPGM model, ELBO, compute-aware objective, experiment plan and roadmap; supersedes the architecture and roadmap parts of v0.1)
- [ahlm_persistent_learning_v0.1.html](docs/planning/ahlm_persistent_learning_v0.1.html) (persistent learning line: one-shot and continual learning without forgetting, WorldStream benchmark with exact references, fast memory + consolidation, gates G4–G7); benchmark built: [WorldStream](#persistent-learning-the-worldstream-benchmark-n2)

## Engineering constraints

- Everything is implemented from scratch in **Zig 0.17.1** (see [.zigversion](.zigversion)).
  The only external dependency allowed is **CUDA** for GPU acceleration (driver API, NVRTC and
  cuBLAS; all loaded at runtime, so the build itself needs no CUDA SDK). There are no other
  libraries; only the Zig standard library is used.
- Performance is considered from the start. CPU code uses SIMD (`@Vector`) and multithreading,
  GPU code uses CUDA kernels (grouped FP16 Tensor-Core `SlowMoE`, `O(L)` KV-cached `B-det`
  decoding, TF32/FP16 Flash-style attention) and cuBLAS, and the code is instrumented
  ([src/core/perf.zig](src/core/perf.zig)) and profiled with VTune / WPR+WPA.
- Results must be reproducible. All randomness comes from our own seeded generators
  ([src/core/rng.zig](src/core/rng.zig)), not from `std.Random`, so data stays identical
  across thread counts, machines and Zig releases.

## Roadmap & Status

| Track / Milestone | Content | Status |
|---|---|---|
| **M2** | Synthetic HSMM benchmark (`ambiguous`, `topics`, `doclex`, exact likelihood & oracle posteriors) | **complete** |
| **M3** | Byte-model baselines: flat windowed Transformers and deterministic chunking (`B-det`) | **complete** (`B-det` beats flat on `doclex16` & natural English at `−42%` FLOPs) |
| **M4 / H2 / N42** | HPGM (`B-res` / `B-strict`, gates G0–G1, `--free-bits-end`, `--z-cat`, `--sf-no-fb-tax`) & 2-level `B-det` + L1 `FastMem` (`doclex16/32/64`) | **complete** (Gate G1 + `R_z > 0` passed on `ambiguous` & `doclex16` [`1.6980` IWAE, `4.75 B/seg`]; [hierarchy report](docs/reports/hierarchy_at_small_scale.md)) |
| **N2–N4** | `WorldStream` benchmark + sparse routed gated delta-rule `FastMem` (`0` online train FLOPs) | **complete** (`3–8×` over OGD, `91.9%` 64-doc retention; [N4](docs/reports/persistent_learning_n4.md)) |
| **N5–N16** | Natural-text transfer (`WikiText-103` → 1-epoch English Wikipedia), `256E` hybrid `SlowMoE` (`1.1397` BPB), zero-storage dream consolidation, `L_∞` `--anchor-clip` + `--sparse-adamw`, `1,024`-article (`16.8 MB`) handoff | **complete** ([N5](docs/reports/persistent_learning_n5.md)–[N16](docs/reports/persistent_learning_n16.md)) |
| **N17–N25** | `4.57×` GPU speedups, exact scoped `backwardEx`, `15–20×` `--task-d-only`, OOD transfer, 4-domain (`95.2%` of ceiling) & 6-phase revisit (`Mean6 −0.2254`), `EpisodicStore`, calibrated `entity`/`ent_sem` (`6.2%` FP), `--epi-delta-alpha`, surprisal-gated `AddonMoE`, `WorldStream-Mutable` + `--revision-unlearn` | **complete** ([synthesis](docs/reports/persistent_learning_summary.md), [N17](docs/reports/persistent_learning_n17.md)–[N25](docs/reports/persistent_learning_n25.md)) |
| **N26–N30** | Dream-pool amortization (`--dream-refresh 16`, `14.4×` faster), SM-saturated KV-decode & batched `recall`, **`339.1M` `d=512` scale-up** (`val 1.1214`), decoupled z-score `AddonMoE` (**`AbsBPB 1.5794` 4-dom / `1.6236` 6-phase**, `addon-only dEnW +0.0018`), and **`0 B` `SlowMoE` 10-domain 6-script multilingual lifelong stream (`Mean10 −0.1476`, `dEnW +0.0065`)** | **complete** ([N26](docs/reports/persistent_learning_n26.md)–[N30](docs/reports/persistent_learning_n30.md)) |
| **N31** | Warm-start QA SFT (`--init-from`), **downstream continual factual QA (`SQuAD val`, `EM 13.22%`, `dEnW +0.0007`) & paraphrased belief revision (`+0.966 BPB` margin, `slow_epi EM 40.63%`, `0.0%` stale leak, `dEnW −0.0005`)**, multi-vector `mv_sem` Task D (`3×` lower QA FP, `82.8%` xpara exact), causal UTF-8 `AddonMoE` script gating (`ru/el/ar/ja` `93–100%` ret) & additive-gate blowup falsification | **complete** ([N31](docs/reports/persistent_learning_n31.md)) |
| **N32** | **100% tag-free strictly causal Task B continual QA (`SQuAD` `hybrid EM 11.36%`, `nt-qa-mutable` pure-neural `embed` `94.8%` prec / `slow_epi EM 36.04%` (`92.4×` base) / `dEnW −0.0002`)**, chunk-level contrastive MaxSim keyer (`--keyer-chunks 6`, `+4.7 pp` `seq4` lit exact & `90.0–91.5%` prec), `self_rem` CFG fix curing `seq10` `dewiki`/`frwiki`/`m32` blowups (`ru/el/ar/ja` `90–100%` ret beating `SlowMoE`-only) & isolating remaining `books` drift to anchor-row `AddonMoE` grads | **complete** ([N32](docs/reports/persistent_learning_n32.md)) |
| **N33** | **4×-scale `512`-world SQuAD `val` QA (`−0.1253` BPB, `dEnW +0.0003`, 100% tag-free `mv_sem` `EM 10.89%` / `72.7%` Task B prec)**, **2×-scale `256`-world mutable QA (record `+1.0022` BPB margin, `99.7%` stable, `34.28%` tag-free `embed` EM, `64.1%` / `0%`-stale `mv_sem`, `dEnW +0.0004`)**, later-doc `word_df` fix (`47×` `mv_sem` Task B prec & `+27.5 pp` `seq4` `entity` xpara prec), and falsification proving Latin `AddonMoE` `seq10` drift is dream-loop collapse (`ru/el/ar/ja` stayed `94–100%`) | **complete** ([N33](docs/reports/persistent_learning_n33.md)) |
| **N34** | **`cur`-only `AddonMoE` isolation curing dream-loop collapse**: all-time records on **10-domain / 6-script (`AbsBPB 1.9433`, `Mean10 −0.1645`, beats `SlowMoE`-only on all `9/9` OOD domains, `83–100%` ret on `8/9` domains, `dEnW +0.0108`)**, **6-phase revisit (`AbsBPB 1.6059`)**, `seq4` `code` (`1.5575`), **`512w` SQuAD (`−0.1275` BPB, `11.05%` tag-free EM = `86.8%` of oracle, `dEnW +0.0003`)**, and **`256w` mutable QA (`+1.0025` BPB margin, `34.38%` `embed` / `30.27%` `mv_sem` tag-free EM, `64.1%` / `0%`-stale, `dEnW +0.0005`)** | **complete** ([N34](docs/reports/persistent_learning_n34.md)) |
| **N35 / N35b** | **Query-time background Z-calibrated multi-retriever fusion (`--epi-z-fusion`) + Z-score admission (`--epi-z-admit 4.5`)** + **QA-aware causal contrastive keyers (`--mode keyer`, pre-answer + title-stripped views, article-disjoint split)** | **Unifies `mv_sem` with strict Pareto wins**: on `256w` mutable QA (`n28/n32` keyers), `--epi-z-fusion --epi-z-admit 4.5` lifts Task B prec **`+11.7 pp` (`75.5% → 87.2%`)**, `xpara` exact **`+8.6 pp` (`63.7% → 72.3%`)**, and `slow_epi` EM **`+4.59 pp` (`29.98% → 34.57%`, beats `embed`, `64.1% / 46.9% / 0%`-stale override, record `+1.0030` BPB margin, `dEnW +0.0000`)**; on `512w` SQuAD `val`, **QA-aware keyers + Z-fusion + `--epi-z-admit 4.5`** strictly Pareto-dominate every metric: **`79.7%` Task B prec (`+7.0 pp`)**, **`70.7%` `xpara` exact @ `40.6%` FP (`2.15×` lower)**, best tag-free BPB **`1.2225`**, and **`11.00%` / `10.79%` EM** | **complete** ([N35](docs/reports/persistent_learning_n35.md)) |
| **N36** | **Iterative `k = 2` tag-free episodic bridge chaining (`--epi-hops 2`)** + **Multi-Hop Compositional QA (`HotpotQA val` & 2-Hop Ripple Belief Revision)** + 11-min 2-hop SFT | **Breaks single-hop ceiling & solves compositional ripple revision**: **`100.0%` exact 2-hop chaining (`24.1×` EM jump `1.56% → 37.67%`, `100%` of oracle `#tag`, `82.8% / 0%`-stale, `dEnW −0.0006`)** on `nt-qa-multihop-ripple`, and **`90.1% / 99.4%` H1, `87.0% / 89.2%` H2 (`77.6%` exact 2-hop pairs)** on real `192w` (`384`-article) HotpotQA `validation` (`31.25%` zero-shot EM = `95.2%` of oracle @ `dEnW +0.0032`; **`41.67%` EM** with 11-min 2-hop SFT, oracle `51.04%`) | **complete** ([N36](docs/reports/persistent_learning_n36.md)) |
| **N37** | **Adaptive `k`-hop episodic chaining (`--epi-hops 1..4 --epi-hops-adaptive`)** + **Sleep-time parametric bridge consolidation & ripple unlearning (`--bridge-consolidate`)** + **3-Hop Ripple Belief Revision (`Org → Dir → Uni`)** | **Unlocks parametric multi-hop consolidation (`M = 0`) & unifies 1/2/3-hop adaptive chaining**: on real `192w` HotpotQA `val`, `--bridge-consolidate` jumps pure parametric **`slow (M = 0)` EM `+5.72 pp` (`15.63% → 21.35%`)** at `−39%` `dEnW` (`+0.0105`) and adaptive `k = 3` hits all-time **`43.75%` `slow_epi` EM (`79.7%` joint exact, `mean 2.02` hops)**; Ripple-2 parametric margin jumps **`111×` (`+0.1076` BPB)** & EM **`40.45%` @ `dEnW = 0.0000`**; **3-Hop Ripple-3** hits **`100.0%` exact tag-free 3-hop chaining (`mean 3.00`, `35.94%` `slow_epi` / `36.28%` `epi` EM = `100%` oracle, `10.4×` H1, `6.5×` H2, `0%` stale, `dEnW +0.0005`)** while stopping at **`1.14` hops** on 1-hop SQuAD `val` | **complete** ([N37](docs/reports/persistent_learning_n37.md)) |
| **N38** | **Template-stripped universal QA+prose keyers (`--keyer-strip-templates`, `d_hid = 512`)**, **bidirectional bridge consolidation (`queryReverseBridge`)** & **4-task mixed-format SFT (`--mode sft_mix`)** | **Cures N35b subspace compression (`cal_thresh 0.659/0.656`)**: universal `n38` keyer **beats both `n35b` & `n28/n32` on `256w` mutable QA (`94.5%` Task B prec, `81.6%` `xpara` exact @ `92.5%` prec & `31.3%` FP, record `bf1 1.1421` / `34.62%` EM / `+1.0047` BPB margin / `dEnW +0.0001`)**, boosts HotpotQA retrieval (`79.7%` `joint_all`, `2.6–3.6×` `embed`), stays within `0.20 pp` of `n35b` on `512w` SQuAD (`10.33%` vs `10.53%`); **`10%` disjoint 3-hop SFT surges Ripple-3 to `52.26%` `epi` / `51.04%` `slow_epi` EM (`+15–16 pp`, `100%` oracle, `89.1% / 0%`-stale, `1.89×` parametric `slow` EM `8.51%`)**; bidirectional bridges add `+46` reverse Wikipedia links (`212 → 258`, `+21.7%`) while diagnosing `1,500`-step `sft-mix` budget dilution | **complete** ([N38](docs/reports/persistent_learning_n38.md)) |
| **N39** | **Elastic-anchored multi-task SFT (`--init-anchor-wd 0.05 --init-anchor-clip 0.01`, `3,000` steps @ `3e-5`)** & **Tier-3 Z-verified semantic sleep-time bridge consolidation (`--bridge-semantic` + hardened `len >= 8` reverse bridges)** | **Unifies 1/2/3-hop continual QA & shatters 3-hop and parametric records**: cuts base EnWiki drift **`2.3×`** vs N38 despite `2×` SFT steps; **3-Hop Ripple-3** hits all-time **`54.69%` `slow_epi` & `epi` EM (`100%` oracle parity)**, **`98.4%` `hybrid` (`63/64`) / `95.3%` `slow_epi` / `0%`-stale override**, and **`23.4%` pure parametric `full` override (`3.0×` N38; first `slow` override `3.1%`)**; controlled HotpotQA ablation proves `--bridge-semantic` **`2.15×` bridges (`212 → 456`, `+200` semantic)**, setting all-time **parametric `full` EM `21.88%` (`+4.69 pp` over base, `+18%` `slow` hits, `dEnW +0.0093`)**, while unified `sft-mix3k` reclaims **`42.19–42.71%` HotpotQA `slow_epi` EM (`+4.17 pp` vs N38)** | **complete** ([N39](docs/reports/persistent_learning_n39.md)) |
| **N40 / N40b** | **Sublinear `10K+`-episode store (`--epi-ivf-clusters 256`, PLAID centroid-MaxSim `mv_ivf`, exact prefix-filtered 4-gram & word postings)**, **EVT cross-retriever reranker (`--epi-rerank --epi-evt-scale 0.85`)** & **dedicated 2-pass eviction-triggered sleep consolidation (`--evict-consolidate`, top-quartile factual surprisal, `--evict-unstiff 0.35`)** | **`23.7×` faster `10,240`-episode queries (`2.12 ms/q`, `14.85 MB`, `1.56 s` IVF build), `2.44×` lower `10K` FP (`14.1%` @ `88.6%` prec), flat Q1–Q4 `10K` Task B QA (`97.2%` hit / `93.1%` prec, `20.7%` EM = `2.63×` base)**; `rerank` cuts `512w` SQuAD FP `−15.6 pp` (`+9.3 pp` prec) & hits **`100.0%` prec / `6.25%` FP (`0%` `lit` FP)** on HotpotQA; dedicated eviction flushes (`+4–6%` wall time) lift pure parametric `SlowMoE (M = 0)` across **all 3 bounded benchmarks** (`+31%` SQuAD `slow η`, `−0.0245` BPB / `2.10×` Q1 recall on HotpotQA, **`1.74×` arXiv & `6.83×` Code** evicted recall on `seq4`, `dEnW ≤ +0.0108`) | **complete** ([N40](docs/reports/persistent_learning_n40.md)) |
| **N41 / N41b** | **Sleep-time grounded QA synthesis & in-context teacher distillation (`--sleep-synth --ctx-distill-bridge`)**, **tag-free deductive multi-hop chains (`--sleep-tagfree-chain`)**, **entity-surprisal-focused `SlowMoE` plasticity (`--surp-thresh 0.85`)** & **causal familiarity-gated test-time self-recall (`--self-recall-min-lift 0.15`)** | **Shatters closed-book `SlowMoE (M = 0, 0 B)` multi-hop records while cutting `dEnW`**: Ripple-3 `slow (M = 0)` **`bf1 1.5566 → 1.2395` (`−0.317`)**, **`11.46%` / `full 12.33%` EM (`~2×`)**, **`10.6×` closed-book belief-revision override (`32.8%`; `full 34.4%`)**, **negative forgetting (`dEnW −0.0017`)**; HotpotQA `slow (M = 0)` **`29.0–29.8%` `η_end`, `1.0141` BPB, `79.90%` `top1`** (beating raw bounded `epi 78.44%` on `cap=192`!), `19.79–20.31%` EM, **`slow_epi & hybrid 43.23%` EM**, `dEnW +0.0065–0.0074` (`−39%..−40%`); bounded SQuAD `slow` beats raw `epi` on generative recall (`1.33` hits / `67.2%` `any_hit`), while confirming `lr 5e-5, steps 6` (`N41`) is optimal for 1-hop QA BPB (`1.3229`) | **complete** ([N41](docs/reports/persistent_learning_n41.md)) |
| **N42 / N42b** | **Sleep-time rationale distillation & aligned self-recall (`--sleep-rationale`, `--self-recall-mode rationale`)**, **100% tag-free autonomous contradiction detection (`--auto-contradict`)**, **closed-loop anchor-KL meta-plasticity (`--auto-plasticity`)**, **recycle-before-merge dynamic `AddonMoE` (`--addon-dynamic`)**, **script-isolated EWC `cur`-only UTF-8 chunking (`--chunk-utf8-adapt`)**, **HPGM `--sf-no-fb-tax`**, & **hybrid `L2 B-det + L1 FastMem`** | **complete** (`89.6%` verified self-recall / Ripple-3 `slow 1.121` & `slow_epi 55.56%` EM / HotpotQA `slow 0.969`; **`100.0% P / 100.0% R` (`192/192`)** tag-free contradiction detection; `dEnW +0.0099` auto-damped SQuAD; `M=12` dynamic + `0.000000`-ASCII-drift UTF-8 chunking beating fixed chunker on `de/el/ar/ja`; `doclex16` HPGM `1.6980` IWAE at `4.75 B/seg`; [N42](docs/reports/persistent_learning_n42.md)) |
| **N43 / N43b** | **Unified Learned End-to-End Memory Controller (`MemController`, `2,602` params, `~11 KB`, `ctrl-train`, `--mem-ctrl`)** unifying `FastMem`, `EpisodicStore`, `SlowMoE`, & Self-Recall (rerank+admit, balanced hard-neg $F_{1.5}$ multi-hop, exact byte-NLL 5-pathway blend, eviction+adaptive release) | **complete** (zero-shot uniform `--epi-hops 3` auto-depth `1.00/1.09/1.93/3.00`; beats all single pathways across all 5 benchmarks: Ripple-3 `0.8740` / `54.17%` EM, HotpotQA `0.5759` & closed-book `CTRL_CB 20.83%` EM, Mutable `39.31%` EM / `88.3%` xpara @ `100%` P / `94.5%` Task A, bounded SQuAD `1.3251` / `8.17%` EM @ `dEnW +0.0097`, `10K` `0.8667` / `93.9%` P / `1.6–6.2%` FP; [N43](docs/reports/persistent_learning_n43.md)) |
| **N44 / N44b** | **Track 1 + Track 2 Unification on Real `16–32 KiB` Natural Text (`PG-19 Books`, `Python Code`) & `doclex32`**: balanced discrete `--z-cat-bal 0.5` HPGM, asymmetric `L = 2` `B-det` (`--dec-window 128`, `--mid-window 64`), & exact intra-doc `FastMem` curriculum | **complete** (`64/64` active MAP codes; `books16` HPGM **`1.6066` ELBO** [`−0.069` vs `B-det`, `far 1.8172`, `4.80 MF/B`]; FLOP-matched `code16` HPGM **`1.0714` ELBO / `1.0470` IWAE64** [`−0.381` vs `B-det`, `−0.309` vs `Flat`, `far 1.1807`, `5.36 MF/B`]; `L=2 dw128` hits **`1.6058` / `far 1.8386`** on `books32` & **`0.9705`** on `code32` at `−31%..−35%` FLOPs vs `Flat W=1024`; `doclex32` `L=2` record **`1.7085`**; [N44](docs/reports/persistent_learning_n44.md)) |
| **N45a / N45b** | **Causal Segment Pooling (`--pool-main`) → Learned Per-Channel Gated Pooling (`--pool-gate`, streaming `KvCache`) in `B-det` (`L = 1` & `L = 2`) & First `32 KiB` Balanced Discrete HPGM** | **complete** (N45a proves `97%` of HPGM's `16 KiB` prose win is discrete latents + semi-Markov boundaries; N45b `--pool-gate` strictly beats unpooled & hard-pooled everywhere: **ONE unified `L=2` `B-det` (`dw=256, mw=64, --pool-gate`) beats `Flat W=1024` OVERALL & on `far_recur` on BOTH `32 KiB` code [`0.8890`/`0.8863`, `far 1.5117`, `−31.9%` FLOPs, `+3.7%` faster] AND `32 KiB` books [`1.5973`, `far 1.8312`, `−27.5%` FLOPs]**; `16 KiB` `L=1` code `0.9148` [`far 0.9548`]; and **`32 KiB` balanced discrete HPGM (`64/64` codes, `W=4`)** shatters `books32` at **`1.5727` ELBO / `1.5263` `IWAE64`** [`−0.075` vs `Flat W=1024`, `far 1.8019`, `−30.1%` FLOPs, `81.3%` word-end F1]; [N45](docs/reports/persistent_learning_n45.md)) |
| **N46–N46d** | **Unified `459.6M` Next-Gen Multi-Domain Base (`d = 768`, `--pool-gate`, `--dec-window 128`, `H-MoE-256`, `12` domains / `6` scripts)** + elastic SFT + `1536d` `n46b` keyers + **N46c parallel `KvCache` prefill (`2.8–3.1×` faster `dream`, `1.7–1.9×` faster `recall`)** + **N46d active-expert fused SlowMoE optimizer (`19–23%` faster `train`, `1.44–1.62×` total `online` speedup) & FP-calibrated `n46d-mem-ctrl`** | **complete** (`val 0.9870`, `seq10 AbsBPB 1.1676` [`−0.776` BPB, `dEnW +0.0025`], real HotpotQA **`59.90%` `epi` / `58.85%` `CTRL` EM (N46c) & `0.0%` `ctrl_FP` / `21.35%` closed-book `CTRL_CB` / `34.90%` bounded `cap=192` / `LCS 81.3 B` (N46d)**, Mutable `256w` **`50.78%` `slow_epi` / `50.73%` `CTRL` EM (`128/128`, `512/512`, margin `+1.0326`, `0.0%` `ctrl_FP`, Task A `83.6% / 0%`-stale)**, `10K` scale **`29.74%` `CTRL` EM (`+8.06 pp` vs `n28`, `bf1 0.8284`, `2.52 ms/q`, `0.0%` `ctrl_FP` @ `95.1%` P)**, 512w SQuAD **record `CTRL bf1 1.2450` / `ctrl_FP 15.6%` / `12.23%` N46b EM**, Ripple-3 **`64/64` (`100%` P/R), `slow_epi 48.78%` / `CTRL 48.61%` EM (`0.0%` `ctrl_FP`), record closed-book `slow 15.10%` / `slow_sr 15.45%` EM**; [N46](docs/reports/persistent_learning_n46.md)) |
| **N47–N48b** | **Direction 2 — Unified Track 1 + Track 2 Next-Gen Backbone (`L = 2 B-det + --pool-gate + --l1-cls + --l2-route-k 16 --l2-route-l1`) & `2×` Faster Self-Stabilized `HPGM` (`--rate-weight`, $O(T)$ KV prior gen, `d = 512`)** | **complete** (**`2.00×` faster `HPGM`** [`413 kB/s`, `1.5342` `IWAE64`, `d = 512` `−0.0519` BPB / `−0.1246` `far_recur` vs `L = 2 B-det+pgate` at `−8.1%` FLOPs, `--rate-weight 0.5` cures oscillation teacher-free]; **unified N48b `L = 2 + --l1-cls --l2-route-l1` unanimously beats `L = 1 B-det` across EVERY regime of unseen EnWiki `256w` online continual learning & recall [`base 2.0607`, `slow 2.0236`, `epi 1.8262 / 50.8% hit / 25.2 B LCS`, `slow_epi 1.8052`, `hybrid 1.8047`, `2.64×` `η_end`, `dEnW +0.0028`]**, closes `89%` of `4 KiB` `WorldStream` [`1.3055`], and sets **all-time `32 KiB` Books records [`1.5481` BPB, `far_recur 1.7568`] at `−11.2%` fewer inf FLOP/B than `Flat W = 1024`**; [N47](docs/reports/persistent_learning_n47.md) · [N48](docs/reports/persistent_learning_n48.md)) |
| **Next** | Scaling unified `N48b` (`L = 2 + --pool-gate + --l1-cls + --l2-route-l1`) to `500M–1B` on `16–32 KiB` multi-domain pretraining, `100K+`-episode continual memory, and online verifiable-reward RL over consolidated `SlowMoE` | **planned** |

## Build and test

```sh
zig build test                          # unit tests (CPU; GPU tests run when a CUDA device is present)
zig build test -Dtest-filter="boundary"  # only tests whose name contains the text
zig build -Doptimize=ReleaseFast        # optimised binary: zig-out/bin/ahlm-bench(.exe)
zig build run -Doptimize=ReleaseFast -- help
```

GPU support: Windows (nvcuda.dll; NVRTC and cuBLAS from `%CUDA_PATH%\bin\x64`) and Linux
(libcuda.so.1; NVRTC and cuBLAS from `$CUDA_PATH/lib64`, default `/usr/local/cuda`). TF32
tensor cores are used on sm_80+; older GPUs use strict f32. Training and online sweeps on Google
Colab: [colab/README.md](colab/README.md) and [colab/ahlm.ipynb](colab/ahlm.ipynb).

Build options:

| Option | Default | Meaning |
|---|---|---|
| `-Doptimize=` | `Debug` | Use `ReleaseFast` for any data generation or measurement |
| `-Dperf=` | `true` | Compile the instrumentation zones in or out |
| `-Dtarget=` / `-Dcpu=` | native | Defaults to the host CPU (AVX2 on the development machine) |

GPU code needs an NVIDIA driver and the CUDA toolkit at runtime (`CUDA_PATH` must point to it;
NVRTC and cuBLAS are loaded from `%CUDA_PATH%\bin\x64`). Kernels are compiled on first use with
NVRTC and cached as cubins in `.kcache/` (ignored by git). `nvcc` is not used: on the
development machine its MSVC host compiler is too new for CUDA 13.2.

## Repository layout

```
build.zig
src/
  main.zig              CLI (ahlm-bench): gen | wsgen | train | online | recall | eval | generate | ...
  core/
    rng.zig             SplitMix64 + xoshiro256**, deterministic stream derivation
    parallel.zig        parallel-for over items with dynamic scheduling
    perf.zig            TSC-based instrumentation zones and counters
    json.zig            minimal JSON writer
  synth/                M2 / N2 synthetic benchmarks & exact references
    source.zig          HSMM source definition (single source of truth for all probabilities)
    sampler.zig         ancestral sampler + per-byte ground-truth labels
    doclex.zig          per-document lexicon source: pool, header code, exact scoring
    worldstream.zig     WorldStream: worlds, tags, windows, streams, probes, exact scoring
    wsbench.zig         WorldStream package generation (`wsgen`)
    forward.zig         exact likelihood (semi-Markov forward), brute-force verifier
    posterior.zig       exact posterior boundary marginals (forward-backward), brute-force verifier
    window.zig          exact context-limited BPB(W) reference
    lagoracle.zig       fixed-lag causal oracle boundary F1
    stats.zig           per-level statistics, histograms, oracle boundary metrics
    bench.zig           split generation, scoring and file output
  gpu/                  CUDA runtime layer
    api.zig             dynamic bindings: driver API, NVRTC, cuBLAS (Windows/Linux)
    device.zig          context, memory, NVRTC compile + cubin cache, launches, GEMM, GPU profiler
  model/                Byte Transformers, B-det, HPGM, FastMem, SlowMoE, CLS & EpisodicStore
    config.zig          flat Transformer config, parameter layout, initialisation
    bdet_config.zig     B-det learned byte-chunking config (with FastMem & SlowMoE)
    hpgm_config.zig     M4 HPGM (one latent level) config, parameter layout, FLOPs
    kernels.cu          CUDA kernels (attention, RoPE, RMSNorm, grouped FP16 SlowMoE, active-expert AdamW, sparse routed L1 attn, packed HPGM)
    ops.zig             shared GPU tensor ops & block primitives
    stack.zig           transformer layer stack with optional FastMem, SlowMoE, & L1/L2 sparse global attention
    fastmem.zig         N4 sparse routed gated delta-rule associative memory (fp16/f32/int8)
    slowmoe.zig         N7–N48b hybrid local+topic sparse SlowMoE FFN experts (up to 256E)
    addon.zig           N22–N42b zero-init z-score + UTF-8 script-gated dynamic AddonMoE (`cur`-only, recycle-before-merge)
    episodic.zig        N19–N46d compact LRU EpisodicStore (IVF/PLAID, prefix-filtered 4-gram/word, EVT rerank, tag-free `querySameSubject`/`supersedeSlot`, MemController pools)
    keyer.zig           N21–N46b contrastive InfoNCE semantic keyer (`<= 2048d lo_hi`, `K`-chunk MaxSim, `--keyer-strip-templates`)
    controller.zig      N43–N46d unified 4-head learned MemController (`~11 KB`, `ctrl-train`, `--mem-ctrl`, `--ctrl-dump`)
    gpt.zig             flat GPU model + O(L) KV-cache + chunk embedding extraction
    bdet.zig            B-det GPU model (`L=1/2`, `--pool-gate`, `--l1-cls`, `--l2-route-k`, `--l2-route-l1`, `ChunkUtf8Adapter`, `O(L)` KV-cached decode & parallel prefill)
    hpgm.zig            HPGM GPU model (segment-packed `main`, $O(T)$ KV prior gen, `--z-cat-bal`, `--rate-weight`, `FastMem` + `SlowMoE`)
    auxpred.zig         Architecture A auxiliary multi-horizon latent prediction
    ref.zig / ref_bdet.zig / ref_hpgm.zig   f64 CPU references & finite-difference verifiers
    train.zig           pretraining & warm-start SFT driver (`--init-from`, `--init-anchor-wd/clip`), resumable checkpoints, evaluation
    online.zig          N2–N43b online learning & CLS consolidation (REM, stiffness, dynamic AddonMoE, auto-plasticity, auto-contradict, rationale synth, UTF-8 chunking, MemController Head 4)
    recall.zig          N17–N43b 7-regime generative recall, Task A/B/D, adaptive multi-hop QA, rationale self-recall & MemController (`ahlm-bench recall`)
    generate.zig / chunks.zig / segments.zig / entropy.zig / gradbias.zig   analysis & sampling tools
scripts/
  build_n6_wiki.py          natural-text WorldStream builder (WikiText-103, EnWiki, arXiv, code, PG-19 books)
  build_n18_multidomain.py  4-domain lifelong stream builder (`nt-seq4-w1024`)
  build_n20_revisit.py      6-phase multi-pass revisit stream builder (`nt-revisit6-w768`)
  build_n21_mutable.py      belief-revision stream builder (`nt-mutable-w256`)
  build_n30_multilingual.py 10-domain multilingual & cross-script stream builder (`nt-seq10-multi-w1280`)
  build_n31_qa.py           downstream continual SQuAD QA & paraphrased belief-revision stream builder
  eval_domains.py           per-domain sequential transfer, forgetting & `bf1` table analyzer
  eval_qa.py                continual QA & belief-revision checkpoint analyzer
colab/
  ahlm.ipynb / pack.sh / jobs-*.sh   Colab L4 training & online-sweep harness
docs/
  planning/             original v0.1–v0.2 research planning documents
  reports/              consolidated synthesis (`persistent_learning_summary.md`) + M2–M4 & N4–N48b reports
```

## M2: synthetic HSMM benchmark

Before natural language is used, HPGM must show that it can recover a **known** hierarchy
(experiment E0, gate G0). The benchmark therefore samples data from a three-level discrete
hierarchical semi-Markov source. Its exact likelihood is computable, so it provides answers that
no natural corpus can: the true entropy rate, true boundaries, true timescales and the true
information per level.

### Source definition

Bytes are level 0. Segments are strictly nested (a level-ℓ boundary is always a level-(ℓ−1)
boundary), and the bytes contain no separators.

| Level | Unit | Generative choice | Duration |
|---|---|---|---|
| 4 | **topic** (`topics` preset only) | at each regime end: keep the topic or switch to another one; the topic sets each regime's preferred successor | geometric in regimes (switch probability `topic_switch_prob`) |
| 3 | **regime** | next regime (no self-transition); a *key motif* from the regime lexicon | semi-Markov: shifted-Poisson number of motifs per regime (mean 6–14 by regime), capped at `regime_len_max` = 24 and expressed as a hazard |
| 2 | **motif** | key motif with probability `repeat_prob` = 0.25 (long-range repeat within the regime), otherwise Zipf draw from the regime lexicon (12 of 48 motifs; lexicons overlap) | content-dependent: 2–4 syllable slots |
| 1 | **syllable** | variant per slot (35 % of slots have 2–3 alternatives) from an inventory of 10 short, overlapping syllables | content-dependent: 1–2 bytes |
| 0 | **byte** | substitution noise, `noise_prob` = 0.05, uniform over the 4-letter alphabet `abcd` | — |

The table shows the **primary E0 source, `ambiguous`** (the CLI default). Because every motif
is built from the same few short syllables over 4 letters, many segmentations compete at every
level, and even the exact posterior cannot recover all boundaries (oracle F1 < 1 at all levels).
See [Presets](#presets) for the study variants, which all derive from it, and for `distinct`,
the original 16-letter source with near-deterministic low-level boundaries.

The source tables (syllable inventory, motifs, lexicons, hazards) are derived from
`--model-seed`. The documents are derived from `--data-seed`, and each document `i` of split
`s` has its own random stream `derive(data_seed, s, i)`. A document never depends on the size
of any split or on the thread count. A document is the first `doc_len` bytes of a stream that
starts in the initial state. Latent decisions that would only affect later bytes are never
taken, so Σ_z p(b, z) = p(b₁:N) holds exactly.

### Exact likelihood

[src/synth/forward.zig](src/synth/forward.zig) computes log p(b₁:N) and the exact per-byte
predictive code lengths −log₂ p(b_t | b_<t). The algorithm is a semi-Markov forward recursion
over motif boundaries:

- The context is (regime, key, motifs completed in the regime): 4 · 12 · 24 = 1,152 values.
- Motif-internal progress is tracked in "rows", one per possible motif start. Rows do not depend
  on the context, because the motif choice factorises:
  P(m | r, k) = rep·[m = key] + (1−rep)·P_r(m).
- At most W rows are alive, where W is the maximum motif length (8 bytes for `ambiguous`). The rows are the SIMD lanes of a
  transposed state (`state[position][row]`), so every shift, slot transition and motif sum is a
  single vector operation.
- The context contraction and the duration hazard are fused and register-blocked.
- Everything runs in f64 with per-byte normalisation.

Verification in `zig build test`:

- equality with an **independent brute-force enumeration** of the generative process on a tiny
  source (relative error ≤ 1e-12);
- **normalisation**: Σ over all 2⁸ strings of p(b) = 1 to 1e-12;
- **causality**: changing bytes from position u on leaves all predictions before u unchanged;
- −log p(b) ≤ −log p(b, z) along the sampled path.

A deliberately injected 10 % error in one probability is caught by the brute-force tests.

### Oracle boundary posteriors

[src/synth/posterior.zig](src/synth/posterior.zig) computes, for every byte t, the exact
posterior probabilities P(a syllable / motif / regime ends with b_t | b₁:N). An exact posterior
is the Bayes-optimal boundary detector given the bytes, so these marginals are the *oracle*
targets for boundary recovery in E0 (gate G0). A model's boundary F1 should be compared with the
oracle's F1, not with 1.

Method: forward-backward in the same factorised form as the forward pass.

- **Segment level:** a backward recursion B̂_e(context) over motif ends gives the motif and
  regime boundary posteriors directly.
- **Syllable level:** syllable boundaries need motif-internal posteriors. Inner backward rows
  (one per motif end, lane-transposed) are combined with the forward rows through a
  context-contracted segment weight G_{s,m}(e).
- **Memory:** the inner forward rows do not depend on the context, so they are recomputed
  block-wise during the backward sweep. Only the start masses and normalisers are stored per
  document (≈ 38 MB per thread for 4 KiB documents).
- **At the last byte,** the regime posterior is the probability that the not-yet-decided hazard
  fires. The oracle metrics exclude that position.

Verification:

- equality with brute-force path enumeration on the tiny source;
- two independent routes to P(motif boundary) agree to 1e-9;
- nesting P(L3) ≤ P(L2) ≤ P(L1);
- all presets run.
- **At scale, the marginals are calibrated:** in every 0.1-wide probability bin, the observed
  boundary frequency matches the mean posterior within sampling noise. Expected boundary counts
  match true counts to ~0.01 % (e.g. 331,791 vs. 331,774 syllable boundaries on 128 `ambiguous`
  documents).

### Presets

`ahlm-bench presets` lists them. `ambiguous` is the primary E0 source; the study variants derive
from it and change one aspect each (constraint and control studies E5–E7). `distinct` is the
original 16-letter source. The values below are the val split at model seed 1 (`ambiguous`: 256
documents of 4 KiB, others: 128), with F1 at threshold 0.5.

| Preset | Purpose | true BPB | H(z\|b) bits/B | τ₁ / τ₂ / τ₃ (bytes) | oracle F1 syllable / motif / regime |
|---|---|---|---|---|---|
| **`ambiguous`** | **primary E0 source** (table above) | 1.275 | 0.082 | 1.6 / 4.4 / 44 | 0.989 / 0.983 / 0.835 |
| `long-range` | + 6 regimes, larger overlapping lexicons, key repeat 0.5, regimes of 15–30 motifs | 1.150 | 0.052 | 1.5 / 4.3 / 96 | 0.992 / 0.992 / 0.825 |
| `clean` | without byte noise | 1.031 | 0.040 | 1.6 / 4.4 / 44 | 0.998 / 0.997 / 0.905 |
| `no-regime` | control: 1 regime, no key repeats, so level 3 does not affect the bytes | 1.196 | 0.128 | 1.5 / 4.4 / 44 | 0.994 / 0.994 / 0.000 |
| `wide` | syllables 2–4 B (16 of them), motifs 3–6 slots, window 24 B | 0.651 | 0.013 | 3.3 / 15 / 145 | 1.000 / 1.000 / 0.924 |
| `distinct` | original source: 16 letters, 40 distinct syllables of 1–4 B, noise 0.03 | 0.926 | 0.023 | 2.6 / 7.1 / 71 | 1.000 / 1.000 / 0.925 |
| `topics` | four levels: 30 topics over 8 geometric regimes, see [below](#topic-level-and-the-long-range-bound) | 1.180 | 0.044 | 1.6 / 4.4 / 141 (τ₄ 1713) | 0.992 / 0.989 / 0.805 (topic 0.218) |
| `tiny`, `tiny-topics`, `tiny-geometric` | exhaustive verification in unit tests only | — | — | — | — |

Observations:

- With distinct multi-letter syllables (`distinct`, and also `wide`), syllable and motif
  boundaries are almost deterministic given the bytes; only the regime level is uncertain. This
  is why `ambiguous` is the primary E0 source: there, low-level boundary inference itself is
  non-trivial, and the oracle F1 is below 1 at every level.
- In `no-regime`, the regime boundaries are a renewal process with no effect on the bytes. They
  are not identifiable (oracle F1 0), and their duration bits show up entirely as posterior
  entropy. A learned hierarchy should not need, or should prune, a third level here.
- When `repeat_prob` = 0 the key motif is not drawn at all (`key_p` in `source.json`), so it adds
  no unidentifiable choice bits.

### Topic level and the long-range bound

The `topics` preset adds a fourth level to give the source structure at the kilobyte scale.

**Definition:**

- **Topics:** there are T = 30. Each topic prefers one successor for every regime (a random
  derangement of the 8 regimes, distinct per topic).
- **Regime transitions:** when a regime ends, the next one is the topic's preferred successor
  with probability 0.7, otherwise uniform over the other regimes.
- **Topic switches:** at every regime end the topic switches with probability 0.05, to a
  uniformly chosen other topic. A topic therefore lasts about 20 regimes.
- **Regime durations:** geometric (`regime_geometric`), with means of 25–40 motifs (110–180 B).

**Exactness:**

- **How it stays exact:** the level-3 state is the pair (topic, regime), with T·R = 240 states.
  The forward pass, the posterior (including P(topic ends at t)) and BPB(W) stay exact.
- **What makes it affordable:**
  - Geometric durations need one saturating duration counter instead of 24–48.
  - Lexicons are contracted once per regime, not once per state.
  - Transitions factorise as P(topic) × P_topic(regime), which costs O(T·R²) per byte instead of
    O((T·R)²).
- **Speed:** the exact forward runs at about 35 µs/byte (`ambiguous`: 2 µs/byte). Scoring val and test
  with posteriors takes 2 minutes.
- **Verification:** two tiny topic sources (`tiny-topics`, `tiny-geometric`) are checked against
  brute-force enumeration for the likelihood and all four posterior levels. Sampled transition
  frequencies are checked against the transition matrix.

**Known answers** (val, 256 docs):

| Quantity | Value |
|---|---|
| true BPB | 1.1801 ± 0.0020 |
| H(z \| b) | 0.044 bits/byte |
| choice bits/byte: bytes / syllable / motif / regime / topic | 0.290 / 0.208 / 0.645 / 0.077 / **0.0048** |
| τ₁ … τ₄ | 1.6 / 4.4 / 141 / 1713 bytes |
| oracle boundary F1: syllable / motif / regime / topic | 0.992 / 0.989 / 0.805 / 0.218 |

**Exact BPB(W)** (256 val docs, every 16th byte scored, `bpbw --stride 16`). The excess is
relative to full context on the same positions. "Near" averages over the first 16 bytes after a
true regime start (10.8 % of positions), where the topic's successor preference pays off.

| W | 16 | 64 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| excess, all bytes | 0.0739 | 0.0120 | **0.0031** ± 0.0004 | 0.0012 | 0.0004 | 0.0000 |
| excess, near regime starts | 0.010 | 0.036 | **0.025** ± 0.003 | 0.010 | 0.004 | 0.000 |

On the near positions the curve is not monotone in W: conditioning on a label-defined subset can
favour a shorter window, while the all-bytes average cannot.

**The bound:**

- **No source in this family can do much better.** All information that a predictor can only
  get from far back has to pass through the topic. Over its lifetime a topic tells a predictor
  at most log₂ T bits.
- **What that allows:** the topic's choice rate is 0.0048 bits/byte, and the 256-byte window
  loses 0.0031 of it.
- **Raising it is expensive:**
  - More topics raise it only logarithmically, while the exact forward's cost grows linearly in
    T.
  - Shorter topics raise it, but then the structure is no longer kilobyte-scale.
- **Candidates tried** (64 docs, excess at W = 256):

  | Candidate | Excess |
  |---|---|
  | 8 topics × 6 regimes, Poisson durations | 0.0013–0.0017 |
  | 32 × 6 | 0.0010–0.0013 |
  | 40 × 6 with longer regimes | 0.0007 |
  | **30 × 8 (the preset)** | **0.0024** |

- **Measuring it on models:** the overall effect is about two model-seed standard deviations
  (sd ≈ 0.0015). On the bytes after regime starts it is about ten times larger, so model
  comparisons on this preset should report that targeted average too.

### Usage

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/ahlm-bench gen                          # primary source (ambiguous) -> data/synth-ambiguous/
./zig-out/bin/ahlm-bench gen --preset long-range      # -> data/synth-long-range/
./zig-out/bin/ahlm-bench gen --train-docs 16384 --score-train --out data/synth-big
./zig-out/bin/ahlm-bench gen --no-posterior           # skip oracle posteriors (faster)
./zig-out/bin/ahlm-bench presets                      # list source presets
./zig-out/bin/ahlm-bench sample --docs 2              # show documents with true segmentation
./zig-out/bin/ahlm-bench score --bytes samples.bin    # exact BPB of any byte file (e.g. model samples)
./zig-out/bin/ahlm-bench perf --docs 200              # throughput microbenchmark
./zig-out/bin/ahlm-bench gen --preset topics --set topic_switch_prob=0.1 --out data/x  # override parameters
./zig-out/bin/ahlm-bench bpbw --preset topics --docs 256 --stride 16 --contexts 64,256,1024
```

`--set name=value[,name=value]` overrides any numeric or boolean source parameter of the preset
(recorded in `source.json`). `bpbw --stride S` scores every S-th byte only; all contexts are
evaluated on the same positions, so the excess over full context stays a paired estimate.

In `sample` output, `.` marks a syllable boundary, a space a motif boundary, `[Rr]` a new
regime (`[Tt Rr]` with topics, plus a `--- topic switch` line), upper case a noise byte and `*` a motif produced by the key-repeat branch.

`score` uses the same source definition (`--preset`, `--model-seed`). It can therefore score
samples generated by trained models against the true distribution.

### Output files

All files go to `--out` (default `data/synth-<preset>/`, ignored by git) and are little-endian.

| File | Content |
|---|---|
| `source.json` | full source definition: config, syllables, motifs with slot variants, lexicons, hazards |
| `summary.json` | known answers per split (see below) |
| `<split>.bytes` | raw bytes, documents concatenated, each exactly `doc_len` bytes |
| `<split>.labels` | 6 bytes per byte: `u16 syllable, u16 motif, u8 regime, u8 flags` |
| `<split>.nll` | `f32` per byte: exact −log₂ p(b_t \| b_<t) (scored splits: val, test; train with `--score-train`) |
| `<split>.post` | 4 × `f32` per byte: exact posterior P(syllable / motif / regime / topic ends at t \| document) (scored splits, unless `--no-posterior`; the topic entry is 0 for sources without topics) |
| `<split>.docs.csv` | per document: exact bits, joint bits per level, segment counts |

Label flags: `1` syllable ends, `2` motif ends, `4` regime ends, `8` noise byte, `16` repeated
key motif, `32` first byte of a regime, `64` topic ends. With topics, the `u8` regime label holds
the level-3 state topic × R + regime. The level-3 flag of a document's last byte is left at 0
because that decision lies beyond the horizon. Apply the forced end-of-sequence boundary when a
model requires one.

Known answers in `summary.json` (per split):

- `true_bpb` ± `true_bpb_stderr`: exact entropy of the documents in bits per byte (the target
  for IWAE-BPB), plus `true_bpb_second_half` and `true_bits_by_position`.
- `choice_bits_per_byte` per level and `joint_bpb`: the bits committed at each level along the
  true latent path (the source's own rate decomposition, cf. Eq. (9) of v0.2).
- `posterior_entropy_bpb` = joint − marginal = H(z | b) per byte: how ambiguous the hierarchy is
  given the bytes.
- `levels[]`: segment counts, timescale τℓ = bytes / segments, `choice_bits_per_segment` (the
  event information ιℓ), and histograms of children per segment and bytes per segment.
- `oracle_boundaries[]` (scored splits): per level, the oracle's precision / recall / F1 at
  threshold 0.5, log loss and Brier score of the marginals, expected vs. true boundary counts,
  and a 10-bin calibration table.

### Reference values (`ambiguous`, model seed 1, data seed 1, val split)

Measured with this implementation. These are known answers of the synthetic source, not model
results.

| Quantity | Value |
|---|---|
| true BPB | 1.2752 ± 0.0015 (test split: 1.2768) |
| joint BPB along the true path | 1.3573 |
| posterior entropy H(z \| b) | 0.0821 bits/byte |
| choice bits/byte: bytes (noise) / syllable / motif / regime | 0.289 / 0.237 / 0.643 / 0.189 |
| τ₁ syllable / τ₂ motif / τ₃ regime | 1.6 / 4.4 / 43.5 bytes |
| information per event ι₁ / ι₂ / ι₃ | 0.37 / 2.82 / 8.20 bits |
| mean children per segment (levels 1/2/3) | 1.58 bytes / 2.77 syllables / 9.96 motifs |
| oracle boundary F1 syllable / motif / regime | 0.989 / 0.983 / 0.835 |

### Per-document lexicon source (`doclex`)

**Why.** M4 closed negative on `ambiguous`. The probes showed the reason: beyond the next motif,
a 256-byte flat model already sees nearly everything that is predictable. The `topics` preset
could not change that. In this family, all far-back information passes through one long-lived
discrete state, so it is bounded by log₂ T bits per lifetime (0.0031 bits/byte at W = 256). A
hierarchy can only show its claimed advantage, cheap access to distant context, on a source
where distant context carries much more information. That source should still be exact, and
keep the three-level structure and the M2 tools.

**Idea:** a high-entropy latent that lives for the whole document, made observable so that the
likelihood stays exact.

- Every document gets its own motif pool. Motif id i has a new spelling in every document.
- The regime lexicons (which ids a regime uses, with which Zipf weights), the syllable
  inventory, durations and noise stay global, as in `ambiguous`. A model can learn them in its
  weights.
- A header at the start of the document spells out the pool. The body then follows the
  `ambiguous` process with that pool.
- To predict a motif in the body, a model must therefore know its spelling. That spelling is in
  the header or in an earlier occurrence, often thousands of bytes back.

**Generative process** (per document, from its own random stream):

1. **Pool.** For i = 1..M (M = 48), motif i is drawn by the `ambiguous` construction:
   - 2–4 slots (uniform);
   - per slot 1 variant (p = 0.65), or 2–3;
   - variant syllables distinct within a slot, from the global inventory of 10;
   - main-variant weight 0.7.

   Unlike the global build, duplicate motifs are *not* rejected. They are rare, and rejection
   would make the header probabilities non-local.
2. **Header.** It serialises the pool in id order with separator bytes outside the alphabet
   `abcd`:
   - `/` between the variants of a slot, `.` between slots, `;` after each motif, `\n` after
     the last one;
   - main variant first; no noise.

   Example: `ab/c.d;ca.b.dd;…\n`. The serialisation is prefix-free and in the order of the
   draws, so every header byte reveals one step of the construction.
3. **Body:** the `ambiguous` process (regimes, key repeats, Zipf lexicons, variants, 5 %
   noise) with the document's pool, until the document reaches `doc_len` = 4096 bytes. The body
   never contains separators.

**Known answers** (`gen --preset doclex --train-docs 8192`, model seed 1, data seed 1; val,
256 documents of 4 KiB):

| Quantity | Value |
|---|---|
| header | 569 B per document (13.9 % of the bytes), 970 pool bits (design estimate: 550 B, 975 bits) |
| true BPB: all / header / body | **1.2659** ± 0.0035 / 1.7048 / 1.1952 (test: 1.2705 / 1.7031 / 1.2000) |
| H(z \| b) | 0.062 bits/byte |
| oracle boundary F1, body: syllable / motif / regime | 0.991 / 0.985 / 0.857 (`ambiguous`: 0.989 / 0.983 / 0.835) |
| fixed-lag oracle motif F1, lag 0 / 1 / 4 / 8 | 0.875 / 0.907 / 0.955 / 0.977 (64 docs) |
| long-range bound | 970 bits over 3527 body bytes: at most 0.28 bits per body byte for a context without the header (`topics`: 0.0048) |

Val bytes by class (`train` reports a model's bits per class; "recurrence" means the motif occurred
earlier in the body, measured from start to start):

| class | share of bytes | exact bits/byte |
|---|---|---|
| header | 13.9 % | 1.705 |
| body, first occurrence of the motif (spelling only in the header) | 4.1 % | 1.407 |
| body, recurrence ≤ 256 B back | 68.1 % | 1.138 |
| body, recurrence > 256 B back | 13.9 % | 1.411 |

A model limited to 256 bytes can only lose information in the body classes "first occurrence"
and "recurrence > 256 B" (18 % of the bytes). The header's motifs are drawn independently, so the
header needs no distant context. The exact model pays more on these classes too, because rarer
motifs cost more choice bits. The measure is therefore the model-minus-exact gap per class.

**What stays exact:**

| Quantity | How |
|---|---|
| log p(b), per-byte code lengths (header) | sequential: each header byte's probability follows from the construction step it reveals (slot count, variant count, syllable without replacement, prefix sums over syllables sharing a prefix) |
| log p(b), per-byte code lengths (body) | the existing forward algorithm with a per-document `Source` (pool tables rebuilt per document; the other tables are shared) |
| oracle boundary posteriors, lag oracle | the same, per document; body positions only |
| labels | as now for the body; header positions are marked, and `{split}.hdr` stores each header length |
| true BPB | reported for all bytes, the header, and the body |
| exact BPB(W) | **not computable**: a window that excludes the header would have to marginalise the pool, which couples all motif occurrences. `bpbw` refuses this preset. |

**Verification** (as for the other presets):

- **Tiny source** (`tiny-doclex`: 2 regimes, 2 motifs of 1–2 slots, 3 syllables):
  - the header probabilities sum to 1 over all 8100 pools, to 1e-12 (every valid header is
    enumerated byte by byte);
  - exact document bits equal the header bits plus a brute-force enumeration of the body.
- **`doclex`:**
  - sampled headers parse back to the sampled pool;
  - the per-byte header code lengths sum to the pool's choice bits.
- **Calibration** of the body posteriors is part of `summary.json`, as for the other presets.

**Measuring the realised long-range effect.** Since BPB(W) is not exact, models measure it:

- flat W ∈ {64, 256, 1024, full} at 3000 and 12,000 steps (Colab);
- the curve minus the exact full-context BPB shows how much far-back information models can
  actually use at this scale;
- body bits split by the distance since the motif's last occurrence: header only, or > 256
  bytes, against ≤ 256 bytes. This uses the labels.

**Gate for using the source (fixed before the runs):**

- **Long-range effect:** at 12,000 steps, flat full must beat flat W = 256 by at least 0.02
  bits/byte. That is 6× the `topics` excess and about 15 model-seed standard deviations.
- **If not:** adjust once (M = 96 with documents of 8 KiB, or a longer body), otherwise drop
  the source.

**Then the comparison it is built for**, at equal training FLOPs against the flat compute front:

- B-det, whose main network attends globally over chunks, and therefore over the header, at
  roughly the cost of a W = 256 flat model;
- B-det + A, and flat + A.
- **Claim under test:** a learned chunk level gives cheap access to distant context.
- **Gate:** some hierarchical variant is ≥ 0.003 better than the flat front at equal FLOPs, over
  3 seeds.
- **Diagnostics:** boundary F1 (body), and bits per body byte split by recurrence distance. The
  advantage should show where the spelling lies more than 256 bytes back.

**Alternatives considered:**

- **More topics or shorter topics:** bounded by log₂ T per topic lifetime; already measured
  (above).
- **A per-document lexicon spelled at first use, without a header:** the most natural form, but
  the exact likelihood would have to marginalise the pool over all occurrences and
  segmentations. Not tractable.
- **A header with main variants only:** the unrevealed variants couple all occurrences, so not
  exact either.
- **Plain copy tasks (random strings repeated verbatim):** exact, but without a hierarchy, so
  boundary recovery and the level structure could not be studied.

**Implementation** ([src/synth/doclex.zig](src/synth/doclex.zig)):

- `samplePool`: a document's source, sharing all tables of the base source except the motif
  pool (own arena).
- `writeHeader` and `parseHeader`. The parser rebuilds the document source and gives the exact
  per-byte code lengths of the header.
- `sampleDoc`: pool, header, then the body with `sampler.sampleDoc`. `score`: the header code
  lengths, plus the body with the forward pass, or forward-backward for posteriors. Both use a
  per-document layout and workspace.
- `gen` writes `{split}.hdr` and the summary fields `true_bpb_header`, `true_bpb_body`,
  `header_bytes_per_doc` and `pool_bits_per_doc`.
  - Header bytes carry the label flag `header` (bit 7), with `motif` = the id being spelled.
  - Oracle metrics cover the body only.
- `lagoracle`, `sample` and `score` support the preset; `bpbw` and `perf` refuse it.
- `train`: `val_bpb_by_class` in the summary and the log, with model and exact bits per class.
  Model code is unchanged: the separators are ordinary bytes.

### `doclex`, round 1: flat models and the source gate (Colab, T4)

Flat models (d = 256, 4 layers) with a context limit W, and B-det (5 main layers). Single seed,
warm-up 150. Gaps are model minus exact, in bits per byte, per byte class.

| Run | steps | train MFLOP/B | val BPB | gap | header | body first | body ≤ 256 B | body > 256 B |
|---|---|---|---|---|---|---|---|---|
| flat W = 64 | 3000 | 19.5 | 1.7452 | 0.479 | +0.023 | +0.452 | +0.580 | +0.452 |
| flat W = 256 | 3000 | 20.1 | 1.7348 | 0.469 | +0.022 | +0.462 | +0.561 | +0.463 |
| flat W = 1024 | 3000 | 22.3 | **1.7075** | 0.442 | +0.023 | +0.479 | +0.515 | +0.489 |
| flat full | 3000 | 44.4 | 1.7539 | 0.488 | +0.021 | +0.457 | +0.595 | +0.440 |
| B-det | 3000 | 18.7 | 1.7571 | 0.491 | +0.018 | +0.449 | +0.600 | +0.442 |
| flat W = 256 | 12,000 | 20.1 | 1.7069 | 0.441 | +0.013 | +0.469 | +0.520 | +0.474 |
| flat full | 12,000 | 44.4 | **1.6095** | 0.344 | +0.004 | +0.494 | +0.398 | +0.373 |

Reading:

- **The source gate is met.** At 12,000 steps flat full context beats W = 256 by 0.097
  bits/byte, against the required 0.02. That is 30× the `topics` excess. Distant context carries
  information that models of this size can use.
- **The gain appears in a jump.**
  - Full context: val 1.732 at step 3250, then 1.647 at step 4250. The model learns in-context
    lookup.
  - W = 1024: the same jump between steps 2000 and 2250.
  - W = 256: a small one around step 2750.

  At 3000 steps the full-context model has not jumped yet, so it is still behind W = 256 and W =
  1024. Comparisons on this source need runs past the jump.
- **Even full context gains on the body bytes within 256 bytes** (gap 0.520 → 0.398), while
  `body_first` (which can only come from the header) actually worsens slightly (+0.469 → +0.494).
  The jump on `doclex` therefore comes from body-to-body motif copying across the document
  (`body_recur_near` +0.520 → +0.398 and `body_recur_far` +0.474 → +0.373), not from header lookup.
- **The models are far from the exact source.** Even the best is 0.34 bits/byte away, against
  0.02 on `ambiguous`. The remaining gap is in the body (about 0.4 per class): reading
  spellings from the header and earlier occurrences is far from solved at this scale. That
  leaves plenty of room for an architecture that makes distant context cheaper to use.
- **B-det at 3000 steps** is where flat full context is before its jump (1.757).

**Next (round 2): the hierarchy comparison at equal training FLOPs.** The budget is that of B-det
at 12,000 steps (3.7e15):

| Run | model | steps |
|---|---|---|
| dl-bdet-12k | B-det | 12,000 |
| dl-flat-full-5k | flat full | 5050 |
| dl-flat-w1024-10k | flat W = 1024 | 10,050 |

flat W = 256 at 12,000 steps (3.9e15) is already there. The `chunks` tool now scores B-det
boundaries on the body only, without the header.

### `doclex`, round 2: hierarchy vs flat at equal training FLOPs (Colab, T4)

Single seed, warm-up 150. Gaps are model minus exact per byte class.

| Run | steps | train FLOP | val BPB | body first | body ≤ 256 B | body > 256 B |
|---|---|---|---|---|---|---|
| flat W = 256 | 12,000 | 3.9e15 | 1.7069 | +0.469 | +0.520 | +0.474 |
| flat W = 1024 | 10,050 | 3.7e15 | 1.6588 | +0.483 | +0.452 | +0.463 |
| **flat full** | 5050 | 3.7e15 | **1.6244** | +0.493 | +0.416 | +0.384 |
| B-det (5 main layers) | 12,000 | 4.2e15 | 1.6607 | +0.485 | +0.463 | +0.417 |
| *flat full* | *12,000* | *8.7e15* | *1.6095* | *+0.494* | *+0.398* | *+0.373* |

B-det's chunk boundaries (body only, `chunks`): motif F1 0.280 against chance 0.264; at 3000
steps 0.233 against 0.184. Its chunk rate drifted to 3.19 bytes per chunk (target 4), which is
why its FLOPs are 14 % above the budget.

Reading:

- **The hierarchy does not beat the flat front.**
  - B-det clearly beats the 256-byte window at about equal FLOPs (−0.046). It can use distant
    context, which the window cannot.
  - It only ties W = 1024 (+0.002 with 14 % more FLOPs).
  - It is 0.036 behind flat full context with 12 % fewer FLOPs for flat full. That gap is far
    larger than any seed variation, so seeds would not change the conclusion. The gate (a
    hierarchical variant ≥ 0.003 better than the flat front) is not met.
- **Learning dynamics differ.**
  - Flat full context makes the in-context lookup jump early in a shorter schedule: 1.774 at step
    2000, 1.667 at step 3000.
  - B-det has no jump. It improves steadily and is still improving at 12,000 steps (−0.003 per
    500 steps), but it is far behind at every equal-FLOP point.
  - Its chunks still do not follow the motifs (F1 at chance), so its main network looks up
    spellings through arbitrary 3-byte chunks.
- **Why flat full context wins here:**
  - At 4096 bytes, full attention costs only 2.2× the training FLOPs of W = 256 (44 vs 20 MFLOP
    per byte). The hierarchy's main advantage, cheaper attention over long contexts, is small at
    this length.
  - The task (look up a spelling given the context) is what attention does directly at the byte
    level.
- **Where the comparison could turn:** attention cost grows with the document length, while
  B-det's chunk-level attention grows 4× more slowly. With 16–64 KiB documents (with the header
  correspondingly further back), flat full context becomes expensive, and windowed models lose
  the header.

### `doclex16`: 16 KiB documents (setup)

At 4 KiB, full attention costs only 2.2× a 256-byte window, and flat full context won. The
hierarchy's cost advantage grows with the document length. `doclex16` scales `doclex` by 4 so
that per-byte statistics stay comparable:

- `gen --preset doclex16 --doc-len 16384 --train-docs 2048 --val-docs 64 --test-docs 64`
  - the same bytes per split as before (32 MB train, 1 MB val);
  - training uses one 16 KiB sequence per step (`--batch 1`), the same bytes and GPU memory per
    step as 4 × 4 KiB.
- 192 motifs per document and 16 regimes with lexicons of 12. Each regime's lexicon recurs 4×
  less often, so motif recurrence distances grow with the document.

**Known answers** (val, 64 documents):

- **Header:** 2295 B per document (14.0 %), 3917 pool bits.
- **True BPB, all / header / body:** **1.3159** / 1.7063 / 1.2522. H(z | b) = 0.061 bits/byte.
- **Oracle boundary F1, body (syllable / motif / regime):** 0.990 / 0.984 / 0.896.
- **Byte classes:**

  | Class | Share of bytes |
  |---|---|
  | header | 14.0 % |
  | body first occurrence | 3.8 % |
  | recurrence ≤ 256 B | 52.3 % |
  | **recurrence > 256 B** | **29.9 %** (4 KiB: 13.9 %) |

**Training FLOPs per byte at 16 KiB** (analytic):

| Model | MFLOP/byte | at 4 KiB |
|---|---|---|
| flat W = 256 | 20.1 | 20.1 |
| flat W = 1024 | 22.4 | 22.3 |
| flat full | **119.9** | 44.4 |
| B-det, 5 main layers, 4 B/chunk | about 25 (rises if chunks get shorter) | 18.7 |

Full attention now costs 4.9× B-det per byte (2.4× at 4 KiB).

**Round 3 (Colab):** equal training FLOPs with a budget of 12,000 steps × 16 KiB × 25 MFLOP/byte
(4.9e15). B-det's actual FLOPs are reported, since they depend on its learned chunk rate.

| Run | model | steps |
|---|---|---|
| d16-bdet-12k | B-det | 12,000 |
| d16-flat-w256 | flat W = 256 | 14,900 |
| d16-flat-w1024 | flat W = 1024 | 13,400 |
| d16-flat-full | flat full | 2500 |
| d16-flat-full-2x | flat full, reference at twice the budget (capability, not part of the gate) | 5000 |

**Gate, as at 4 KiB:** a hierarchical variant at least 0.003 better than the best flat model at
equal FLOPs. Single seed first; if B-det leads, seeds 2 and 3.

### `doclex16`, round 3: equal FLOPs at 16 KiB (Colab, T4); hierarchy gate not met

Single seed, budget 4.9e15 training FLOPs. Gaps are model minus exact per byte class.

| Run | steps | train FLOP | val BPB | header | body first | body ≤ 256 B | body > 256 B |
|---|---|---|---|---|---|---|---|
| **flat W = 1024** | 13,400 | 4.9e15 | **1.7155** | +0.006 | +0.368 | +0.497 | +0.417 |
| flat W = 256 | 14,900 | 4.9e15 | 1.7183 | +0.005 | +0.367 | +0.503 | +0.416 |
| B-det (5 main layers, 4.15 B/chunk) | 12,000 | 4.7e15 | 1.7264 | +0.004 | +0.362 | +0.524 | +0.409 |
| flat full | 2500 | 4.9e15 | 1.7900 | +0.028 | +0.339 | +0.653 | +0.387 |
| *flat full, twice the budget* | *5000* | *9.8e15* | *1.7249* | *+0.011* | *+0.376* | *+0.522* | *+0.403* |

B-det's chunks: motif F1 0.199 against chance 0.200.

Reading:

- **The gate is not met.** B-det is 0.011 behind flat W = 1024. Its 5 % smaller FLOP budget does
  not explain that: W = 1024 is at 1.7151–1.7155 from step 12,500 on.
- **At 16 KiB, no model uses the distant information.**
  - W = 256, W = 1024, B-det and flat full at twice the budget all end within 0.011 of each
    other, with the same gap of about 0.41 on recurrences more than 256 bytes back.
  - The in-context lookup jump of the 4 KiB runs does not happen within these budgets: flat full
    shows no jump up to step 5000.
  - B-det has the cheap global access the claim is about, but does not learn to use it either.
- **Flat full context, the winner at 4 KiB, is now too expensive.** At the budget it gets 2500
  steps, and even with twice the budget it only reaches W = 1024.

**Conclusion of rounds 1–3 (`batch = 1` at 16 KiB):**

- On `doclex` (4 KiB), flat full context learns the lookup cheaply and wins by 0.036.
- On `doclex16` (16 KiB) with `batch = 1`, nobody learned the lookup within the budget, and local
  models won by 0.011.

**`doclex16`, round 4: effective batch 4 (`--grad-accum 4`) and FP16 Tensor Cores on T4**

Round 3 used `batch = 1` at 16 KiB (4× noisier updates than 4 KiB `doclex`, which ran `batch = 4`).
Adding `--grad-accum 4` restores effective batch 4 (65,536 bytes/step, 12,000 steps = 24 epochs
over the 2,048 training documents). Mid-round we also enabled `sm_75+` FP16-input / FP32-accumulate
Tensor Cores for cuBLAS GEMMs (with automatic 512× backward gradient scaling) and FlashAttention
(`mma.sync.aligned.m16n8k8`), plus coalesced/vectorized norm, RoPE, GELU, and AdamW kernels. On
Tesla T4, resuming `d16-flat-full-ga4-12k` at step 5000 jumped throughput from **14,695 B/s**
(strict f32) to **58,714 B/s** — an exact **4.00× speedup**.

| run (`--batch 1 --grad-accum 4`) | steps | gen params | inf MFLOP/B | train FLOPs | val BPB *(best)* | gap (true 1.3159) | near_gap | header / first / near / far gap |
|---|---:|---|---:|---:|---|---|---|---|
| **`d16-bdet-ga4-12k` (`main = 2`, 3 seeds)** | 12k | 3.41 M | **5.59 ± 0.22** | **1.32e16** | **1.7033 ± 0.0038** *(1.6993 / 1.7037 / 1.7068)* | **+0.3874** | **0.2785** | +0.0032 / +0.3731 / +0.4873 / **+0.3943** |
| `d16-flat-full-eqflop-ga4` *(equal-FLOP control)* | 1.6k | 3.28 M | 39.98 | 1.26e16 | 1.7810 | +0.4652 | 0.3071 | +0.0230 / +0.3454 / +0.6345 / +0.3910 |
| `d16-flat-w256-ga4-12k` | 12k | 3.28 M | 6.69 | 1.58e16 | 1.7165 | +0.4007 | 0.3028 | +0.0053 / +0.3671 / +0.4995 / +0.4172 |
| `d16-flat-w1024-ga4-12k` | 12k | 3.28 M | 7.47 | 1.76e16 | 1.7116 *(1.7116)* | +0.3958 | 0.2972 | +0.0051 / +0.3727 / +0.4875 / +0.4213 |
| `d16-bdet-m5-ga4-12k` (`main = 5`) | 12k | 5.77 M | 8.28 | 1.96e16 | 1.7027 *(1.7014 @ 10k)* | +0.3869 | 0.2808 | +0.0031 / +0.3808 / +0.4827 / +0.3996 |
| `d16-hpgm-ent-ga4-12k` *(unsup, 4.84 B/seg)* | 12k | 3.39 M | **4.83** | 1.90e16 | 1.7129 *(1.7113)* | +0.3970 | 0.2823 | +0.0043 / +0.3773 / +0.5036 / +0.3970 |
| `d16-hpgm-scratch-ga4-12k` *(unsup, 16.0 B/seg)* | 12k | 3.39 M | 3.72 | 1.64e16 | 1.7395 *(1.7386)* | +0.4236 | 0.2921 | +0.0186 / +0.3548 / +0.5535 / +0.3946 |
| `d16-hpgm-strict-ent-ga4-12k` *(`--strict`, 16.0 B/seg)* | 12k | 3.39 M | 3.72 | 1.64e16 | 1.8061 *(1.7732)* | +0.4903 | 0.3063 | +0.0500 / +0.3364 / +0.6805 / +0.3829 |
| `d16-hpgm-ora-ga4-12k` *(oracle rel, 1.15 B/seg)* | 12k | 3.39 M | 18.89 | 5.22e16 | 1.7051 *(1.7011)* | +0.3893 | 0.2774 | +0.0181 / +0.3724 / +0.4857 / +0.3965 |
| *`d16-flat-full-ga4-12k` (7.1× FLOPs)* | *12k* | *3.28 M* | *39.98* | *9.43e16* | ***1.6827*** | *+0.3668* | *0.2569* | *+0.0026 / +0.3805 / +0.4596 / +0.3735* |

Reading:

- **B-det decisively wins the equal-FLOP hierarchy test on 16 KiB `doclex16` across all 3 seeds.**
  Every seed of `d16-bdet-ga4-12k` (`1.6993 / 1.7037 / 1.7068`, mean **1.7033 ± 0.0038**,
  `1.32 ± 0.05e16` FLOPs, `5.59 ± 0.22 MFLOP/B` inference) beats every flat baseline at lower
  compute: **−0.0777 bits/byte** ahead of the equal-FLOP cosine-decayed `d16-flat-full-eqflop-ga4`
  control (**1.7810**, 1,600 steps, never crossing the lookup jump) at 7.1× lower inference FLOPs,
  **−0.0084 bits/byte** ahead of `d16-flat-w1024-ga4-12k` (**1.7116**, 1.76e16 FLOPs, 25 % more
  compute), and **−0.0133 bits/byte** ahead of `d16-flat-w256-ga4-12k` (**1.7165**, 1.58e16
  FLOPs). On distant recurrences (`body_recur_far`, >256 B), all 3 seeds cluster at
  **+0.3943 ± 0.0004**, beating `W = 1024` (`+0.4213`) by **−0.0270 bits/byte**.
- **Half of full attention's long-range gain at ~1/7th the FLOPs.** At 7.1× the FLOPs (12k steps,
  9.43e16 FLOPs), `d16-flat-full-ga4-12k` crosses the lookup jump between steps 1,000 and 2,000
  and reaches 1.6827. `d16-bdet-m5-ga4-12k` slightly overfits the 2,048 training docs after
  step 10k.
- **Learned chunk boundaries rise above chance on the body across all 3 seeds.** On
  `d16-bdet-ga4-12k` (`chunks.txt`, 3.56–3.60 B/chunk), body chunks align consistently at
  offset −1 with **syllable F1 0.528 ± 0.023** (`0.552 / 0.525 / 0.507` vs chance `0.419`) and
  **motif F1 0.315 ± 0.016** (`0.330 / 0.315 / 0.299` vs chance `0.251`), beating chance on every
  seed.
- **Unsupervised 16 KiB HPGM (`colab/jobs-d16-hpgm.sh`, `colab/jobs-d16-confirm.sh`) beats
  `W = 256` and equal-FLOP flat-full when warm-started causally, but trails B-det and collapses
  `R_z` even under `B-strict`:**
  - `d16-hpgm-ent-ga4-12k` (causal entropy-rise warm start from `d16-flat-w256-ga4-12k` at rate
    0.25, val motif F1 0.309 vs chance 0.223, released at 30 %) holds **4.84 B/seg** (2.8 % forced,
    body motif F1 **0.272** vs chance 0.199 / 0.297 at offset −2; syllable F1 **0.392** / 0.448)
    and reaches **1.7129** (best 1.7113) at **4.83 MFLOP/B** inference (−28 % vs `W = 256`,
    `body_recur_far` −0.0202 vs `W = 256`), with `R_M = 0.0010` (IWAE K = 64 gap `0.00009`) and
    `R_z = 0.00003` (`Δ₁ᶻ = +0.0001`).
  - Without a causal warm start, unconstrained boundary release collapses to opposite extremes:
    `d16-hpgm-scratch-ga4-12k` collapses to `16.00 B/seg` (100 % forced, 1.7395), while
    `d16-hpgm-ora-ga4-12k` (`R_M = 0.409` during oracle warm-start) collapses to `1.15 B/seg`
    (`1.00 B/seg` in the body, 5.22e16 FLOPs, 1.7051).
  - Forcing **`B-strict`** (`d16-hpgm-strict-ent-ga4-12k`, `X_j = W_zm z_{j-1}`) still collapses
    `q(z_j) → p(z_j | u_j)` once `free_bits` turns off at step 3,000 (`R_z = 0.00003`, `probe`
    `Δ₁ᶻ = +0.0000` for prior sample vs posterior; `zero z` degrades by `+0.3836` via the constant
    prior mean), stalling at 1.7732 before gradient norms diverge (`349 → 25,579`) and boundaries
    collapse to `16.00 B/seg` (`1.8061`).

## M3: byte-model baselines

M3 provides the reference points HPGM has to beat (E1, E2): flat and context-limited byte
Transformers, and later B-det (the deterministic learned hierarchy).

### E1 model

A pre-norm decoder-only byte Transformer ([src/model/config.zig](src/model/config.zig)):

- **Inputs and loss:** 256 byte symbols plus BOS. A document of N bytes is the sequence
  [BOS, b₁ … b_{N−1}] with targets [b₁ … b_N]. Every byte is scored, exactly as in the source's
  `true_bpb`, so the gap to the entropy is measured directly.
- **Blocks:** `x += Wo·Attn(RoPE(Wqkv·RMSNorm(x)))`, `x += W2·GELU(W1·RMSNorm(x))`. The output
  head is untied and there are no biases. Defaults: d = 256, 4 layers, 8 heads of 32, FFN 1024
  (3.3 M parameters).
- **E2, B-det** (`--arch bdet`, [src/model/bdet_config.zig](src/model/bdet_config.zig)): the
  deterministic learned-chunking control of HPGM, H-Net-like.
  - *Pipeline:* local causal encoder → cosine routing p_t = ½(1 − cos(W_q h_t, W_k h_{t−1})) →
    chunk starts where p_t ≥ 0.5 (forced at t = 0 and after `n_max` bytes) → causal main
    Transformer over chunk vectors (the state at each chunk's first byte) → EMA smoothing over
    chunks → dechunk with a straight-through confidence factor → local decoder → head.
  - *Loss:* H-Net's ratio loss steers the chunk rate to `--target-ratio` bytes per chunk.
  - *Causality:* boundaries use bytes ≤ t only, and a chunk's vector comes from its first byte.
  - *Defaults:* 1 encoder / 2 main / 1 decoder layer, windows 31, n_max 16, target 4 B/chunk
    (3.4 M parameters).
  - *Verification:* an f64 reference ([src/model/ref_bdet.zig](src/model/ref_bdet.zig)) is
    checked by finite differences in an exact-confidence mode (all parameters, including the
    routing). The GPU loss, chunk count and all gradients match the reference in
    straight-through mode. Injected errors in the EMA gradient and the straight-through sign are
    caught.
- **Context-limited variant (for the BPB(W) curve):** with `--context W` a prediction may depend
  only on the last W bytes. Stacked sliding windows add up, so the per-layer windows w_ℓ satisfy
  Σ w_ℓ = W − 1. A per-layer window of W would leak up to L·W bytes.

### GPU implementation and verification

- **Matrix products:** cuBLAS with TF32 tensor cores; residual additions are fused as `beta = 1`.
- **Everything else:** custom kernels ([src/model/kernels.cu](src/model/kernels.cu)). Attention
  is a fused flash-style kernel with online softmax (one thread per query row, K/V tiles in
  shared memory, chunked key processing), a separate dQ / dK-dV backward, and causal and window
  masking that only visits tiles inside the window.
- **Verification:**
  - an f64 CPU reference implementation ([src/model/ref.zig](src/model/ref.zig)), itself checked
    against finite differences;
  - the GPU loss and **all parameter gradients** agree with the reference (strict f32 GEMMs) for
    full and windowed attention, head dims 32 and 64, and sequences spanning several attention
    tiles. At the real initialisation scale the error is ≤ 4·10⁻⁷ of each tensor's largest
    gradient;
  - an injected off-by-one in the attention window is caught.

### Training

```sh
./zig-out/bin/ahlm-bench gen --train-docs 8192         # primary source with 32 MB of training data
./zig-out/bin/ahlm-bench train --run e1-full --steps 3000
./zig-out/bin/ahlm-bench train --run e1-w64 --context 64 --steps 3000
./zig-out/bin/ahlm-bench train --run prof --steps 16 --profile 10   # GPU time per operation
```

- **Training loop:** one whole document per sequence, epoch-shuffled batches, AdamW (β = 0.9 /
  0.95, weight decay 0.1 on matrices only), linear warmup then cosine decay to 10 %, global-norm
  clipping at 1.0. The full validation split is evaluated periodically.
- **Outputs** in `runs/<name>/` (ignored by git):
  - `log.csv` with train BPB, gradient norm, throughput and val BPB;
  - `summary.json` with the config, parameter count, analytic forward FLOPs per byte, training
    time, final and best val BPB, true val BPB, the gap, and val bits by position;
  - with labels in the data: the BPB on the 16 bytes after each true regime start, next to the
    source's exact value there (`near_gap_bpb`, also shown in the log and in `runs`);
  - `params.bin`;
  - `val_nll.f32`: the final per-byte code lengths in bits, in the same layout as `val.nll`, for
    paired comparisons with the exact source.
- **Window probe:** `ahlm-bench eval --run NAME --layer-window w` (or `--context W`) evaluates a
  trained flat run with a shorter attention window. It writes `val_nll_lw<w>.f32` (or
  `val_nll_c<W>.f32`).

### Exact BPB(W) reference

`ahlm-bench bpbw` computes the source's exact code length for a predictor that sees only the last
W bytes ([src/synth/window.zig](src/synth/window.zig)):

- **Windows reaching the document start:** the reference is the ordinary exact predictive, since
  such a model also sees BOS.
- **All other windows:** the latent state at the window start is drawn from its prior marginal,
  obtained by running the forward recursion with "unobserved" bytes (emissions summed over all
  bytes). The window is then observed and the next byte scored.
- **Verification:** against brute force over all unobserved prefixes on the tiny source.
- **Cost:** N·(W+1) forward steps per document.

Results on 64 validation documents (standard error ≈ 0.003):

| W | `ambiguous` BPB(W) | excess over full context | `long-range` BPB(W) | excess over full context |
|---|---|---|---|---|
| 1 | 1.776 | 0.498 | 1.806 | 0.659 |
| 4 | 1.587 | 0.308 | — | — |
| 16 | 1.314 | 0.035 | 1.245 | 0.097 |
| 64 | 1.279 | **0.001** | 1.156 | 0.009 |
| 256 | 1.278 | 0.000 | 1.147 | 0.000 |
| 1024 / full | 1.278 | — | 1.147 | — |

**Finding (relevant for M1/E7):** in both sources practically all predictive information lies
within 64 (`ambiguous`) or 256 (`long-range`) bytes. Beyond a 16-byte window there are only 0.035
(`ambiguous`) or 0.097 (`long-range`) bits/byte to carry. A hierarchy can therefore win on these
sources only through *efficiency* (cheaper access to context within ~64–256 bytes), not through
information beyond a few hundred bytes. Testing claims about long-range planning would need a
source with dependencies at the kilobyte scale, e.g. a fourth level or regimes of hundreds of
motifs.

### E1 results (`ambiguous`, 8192 train docs, single seed)

All runs use the default model (d = 256, 4 layers, 3.3 M parameters), batches of 4 documents and
lr 1e-3. The short runs take 3000 steps (49 MB seen, ≈ 1.5 epochs), the long runs 12,000 steps
(197 MB, ≈ 6 epochs). `ahlm-bench runs` regenerates the raw table.

| Context W (bytes) | exact BPB(W) | val BPB, 3000 steps | gap | val BPB, 12,000 steps | gap | fwd MFLOP/byte | train bytes/s |
|---|---|---|---|---|---|---|---|
| 1 (bigram) | 1.7762 | 1.7765 | 0.000 | — | — | 6.4 | 135k |
| 4 | 1.5848 | 1.5855 | 0.001 | — | — | 6.4 | 124k |
| 16 | 1.3106 | 1.3354 | 0.025 | 1.3246 | 0.014 | 6.4 | 118k |
| 64 | 1.2762 | 1.3210 | 0.045 | 1.2982 | 0.022 | 6.5 | 118k |
| 256 | 1.2752 | **1.3138** | **0.039** | **1.2952** | **0.020** | 6.7 | 107k |
| full (4096) | 1.2752 | 1.3302 | 0.055 | 1.3006 | 0.025 | 14.8 | 38k |

All columns use the same 256 validation documents: `bpbw --docs 256`, standard error 0.0015, in
`data/synth-ambiguous/bpbw_256docs.json`. Training throughput is with f32 attention. With the
tensor-core kernels the same 3000-step runs give 1.3142 (W = 256, 140k bytes/s) and 1.3312 (full,
74k bytes/s): the same quality within 0.001, at 1.3× / 2.0× the throughput.

Reading:

- **Short contexts are solved:** with W ≤ 4 the models match the exact BPB(W).
- **For W ≥ 16 the remaining gap is a model gap, not missing context:** capacity and
  optimisation. The exact curve is flat beyond 64 bytes, so the full-context model's worse
  number (1.330 vs 1.314 for W = 256) is purely an optimisation effect: full attention over
  4096 bytes trains slower. A higher learning rate helps only slightly (lr 2e-3: 1.3256).
- **Training time is the main lever:** 4× the steps halves every gap (W = 256: 0.039 → 0.020),
  and the models are still improving at 12,000 steps. The ranking is unchanged: W = 256 is best,
  full context worst among W ≥ 64, now at 2.5× lower throughput as well.

### Model-size sweep and first compute/quality points (`ambiguous`, context 256)

The size sweep uses 6000 steps (98 MB seen) at context W = 256, with exact BPB(256) = 1.2752 (256 val docs). Training
FLOPs are 3 × the forward FLOPs per byte × the bytes seen. All runs use f32 attention (the
tensor-core kernels came later) and a single seed.

| Run | d | layers | params | steps | train FLOP | val BPB | gap to BPB(256) | wall-clock |
|---|---|---|---|---|---|---|---|---|
| size-d128-L2 | 128 | 2 | 0.46 M | 6000 | 2.9e14 | 1.3639 | 0.089 | 210 s |
| size-d128-L4 | 128 | 4 | 0.85 M | 6000 | 5.2e14 | 1.3153 | 0.040 | 387 s |
| e1-w256 | 256 | 4 | 3.3 M | 3000 | 9.9e14 | 1.3138 | 0.039 | 461 s |
| size-d256-L2 | 256 | 2 | 1.7 M | 6000 | 1.0e15 | 1.3364 | 0.061 | 506 s |
| size-d256-L4 | 256 | 4 | 3.3 M | 6000 | 2.0e15 | 1.3019 | 0.027 | 909 s |
| e1-w256-long | 256 | 4 | 3.3 M | 12,000 | 3.9e15 | **1.2952** | **0.020** | 2110 s |
| size-d384-L4 | 384 | 4 | 7.3 M | 6000 | 4.4e15 | 1.2968 | 0.022 | 1658 s |
| *B-det (r4)* | 256 | 1/2/1 | 3.4 M | 3000 / 12,000 | 6.9e14 / 2.7e15 | 1.3428 / 1.3169 | 0.068 / 0.042 | 282 / 1317 s |
| *flat full context* | 256 | 4 | 3.3 M | 3000 / 12,000 | 2.2e15 / 8.7e15 | 1.3302 / 1.3006 | 0.055 / 0.025 | 1291 / 5128 s |

Reading:

- **Depth matters more than width:** at equal steps, 4 layers of d = 128 (0.85 M parameters)
  beat 2 layers of d = 256 (1.7 M) by 0.021 bits/byte at half the FLOPs. Going from 2 to 4 layers
  helps at both widths (0.049 at d = 128, 0.035 at d = 256).
- **Width saturates early:** d = 384 gains only 0.005 over d = 256 for 2.2× the FLOPs. At equal
  FLOPs, training d = 256 for longer is better (1.2952 vs 1.2968).
- **First compute/quality front** (confirmed over 3 seeds below): d128-L4 → e1-w256 → d256-L4 → e1-w256-long.
  Both B-det runs and the full-context runs are clearly behind it: the B-det at 2.7e15 FLOP
  (1.3169) is worse than d256-L4 at 2.0e15 (1.3019).
- **All remaining gaps are optimisation and capacity:** the best model is still 0.020 above the
  exact BPB(256) and is still improving.

### Seed variation (3 model seeds, same data)

Seeds 2 and 3 of the configurations on or near the front. Seed 1 used f32 attention and seeds 2–3
tensor-core attention; that changes val BPB by about 0.001 (see the TF32 check). Gaps are to the
exact BPB(256) = 1.2752 on the same 256 val docs; sd is the sample standard deviation over the 3 seeds.

| Config | steps | train FLOP | seed 1 | seed 2 | seed 3 | mean ± sd | gap (mean) |
|---|---|---|---|---|---|---|---|
| size-d128-L4 | 6000 | 5.2e14 | 1.3153 | 1.3167 | 1.3136 | 1.3152 ± 0.0016 | 0.040 |
| size-d256-L4 | 6000 | 2.0e15 | 1.3019 | 1.2999 | 1.3001 | 1.3006 ± 0.0011 | 0.025 |
| e1-w256-long | 12,000 | 3.9e15 | 1.2952 | 1.2958 | 1.2950 | **1.2953 ± 0.0004** | **0.020** |
| bdet-r4-long | 12,000 | 2.7e15 | 1.3169 | 1.3148 | 1.3171 | 1.3163 ± 0.0013 | 0.041 |

B-det boundaries per seed (`chunks`, motif level, offset 0): F1 0.210 / 0.240 / 0.174 against
chance 0.237 / 0.238 / 0.237; the best F1 at any offset −2..+2 is 0.315 / 0.280 / 0.302. The
fixed-lag oracle reaches 0.895 at lag 1.

Reading:

- **Seed noise is small:** sd 0.0004–0.0016 bits/byte. Every step along the front is larger than
  the seed spread, and the seed ranges do not overlap. The smallest step, d256-L4 → e1-w256-long,
  is 0.0053; the ranges are 1.2999–1.3019 and 1.2950–1.2958.
- **The front holds:** d128-L4 → d256-L4 → e1-w256-long, with e1-w256 (3000 steps, single seed)
  between the first two.
- **B-det stays behind it:** the 12,000-step B-det (1.3163) is 0.016 worse than d256-L4 at less
  FLOPs (2.0e15 vs 2.7e15). It is level with d128-L4, which needs 5× fewer FLOPs.
- **The boundary failure is not a seed artefact:** motif F1 is at or below chance in all three seeds.

### E2 B-det results, first pass (same data and training as E1)

Default B-det (1 encoder / 2 main / 1 decoder layer, windows 31, target 4 bytes/chunk, 3.4 M
parameters), compared with the flat models at equal steps. Wall-clock includes evaluation.

| Model | steps | val BPB | gap to true | bytes/chunk | fwd MFLOP/byte | train bytes/s | wall-clock |
|---|---|---|---|---|---|---|---|
| B-det | 3000 | 1.3428 | 0.068 | 3.98 | 4.7 | 174k | 282 s |
| B-det | 12,000 | 1.3169 | 0.042 | 4.07 | 4.6 | 149k | 1317 s |
| flat W = 16 | 3000 / 12,000 | 1.3354 / 1.3246 | 0.060 / 0.049 | — | 6.4 | 118k | 417 / 1722 s |
| flat W = 256 | 3000 / 12,000 | 1.3138 / 1.2952 | 0.039 / 0.020 | — | 6.7 | 107k | 461 / 2110 s |
| flat full | 3000 / 12,000 | 1.3302 / 1.3006 | 0.055 / 0.025 | — | 14.8 | 38k | 1291 / 5128 s |

Reading:

- **The chunk rate is controlled:** the ratio loss holds 4.0 ± 0.1 bytes/chunk throughout.
- **B-det is cheaper but not better:** it needs 30 % fewer FLOPs and runs 1.4× faster than flat
  W = 256, yet it is behind at equal steps (0.029 at 3000, 0.022 at 12,000). Per wall-clock it is
  behind too: flat W = 256 reaches 1.3138 in 461 s, B-det 1.3169 in 1317 s.
- **It beats flat full context per wall-clock** (1.3169 in 1317 s vs 1.3302 in 1291 s), but that
  comparison mainly reflects the cost of unrestricted attention, not the hierarchy.
- **Not yet explained (open questions, not findings):** whether this is capacity (only 2 layers on
  the byte path vs 4 in flat) and how sensitive the result is to target ratio and window sizes.

**Do the learned chunks match the source's segments?** `ahlm-bench chunks --run NAME`
([src/model/chunks.zig](src/model/chunks.zig)) reruns a B-det model on the validation split and
compares its chunk boundaries with the true segment ends from the labels. It also writes
`runs/NAME/chunks.json`.

- **Alignment:** a chunk starting at input position t begins with byte t−1, so the predicted
  segment end is byte t−2.
- **Shifts:** F1 is also reported against labels shifted by −2..+2 bytes.
- **Chance:** the F1 of random boundaries at the same rate.
- **Verification:** the stored val BPB is reproduced exactly. A unit test, which fails when the
  alignment is mutated, covers alignment, shifts and the chance value.

`bdet-r4-long` (4.04 bytes/chunk, 1 % of chunks forced by n_max):

| Level | true end rate | P | R | F1 | chance F1 | oracle F1 | best shifted F1 |
|---|---|---|---|---|---|---|---|
| syllable | 0.633 | 0.661 | 0.259 | 0.372 | 0.356 | 0.989 | 0.397 (−2) |
| motif | 0.228 | 0.202 | 0.219 | **0.210** | **0.237** | 0.983 | 0.315 (−2) |
| regime | 0.023 | 0.021 | 0.232 | 0.039 | 0.042 | 0.835 | 0.056 (−2) |

The 3000-step run gives almost the same picture (motif F1 0.236, chance 0.239).

- **Finding: the learned boundaries do not track the source's hierarchy.** Motif and regime F1
  are at chance level, even though the target rate (4 bytes/chunk) is close to the true motif
  rate (1 end per 4.4 bytes). Syllable F1 is only slightly above chance. Longer training does not
  move the boundaries towards the true segments.
- **Shifted labels give only weak signal:** comparing with labels two bytes earlier gives motif
  F1 0.315 here. In the variants below, however, the best shift is mostly +1, and shifted F1 stays
  only 0.03–0.08 above chance. There is no consistent lagged alignment with the motifs.
- **The gap is real, not a causality artefact.** The oracle column uses the whole document, while
  the router decides after seeing one byte past the predicted end (lag 1). The fair bound is the
  fixed-lag oracle below: at lag 1 it reaches motif F1 0.895, against B-det's 0.210.

**Fixed-lag oracle** (`ahlm-bench lagoracle`, [src/synth/lagoracle.zig](src/synth/lagoracle.zig)).

- **What it computes:** P(segment ends at j | b_0..b_{j+k}), the best possible boundary predictor
  that may look k bytes past the boundary.
- **Method:** the posterior treats the end of its input as an open cut, so one run on the prefix
  b_0..b_{L−1} gives every lag at j = L−1−k. Prefix lengths are sampled with stride 16.
- **Verification:** with a single full-length prefix it reproduces the full oracle exactly, and
  with stride 1 it matches direct per-position prefix runs. An off-by-one mutation is caught.
- **Cost:** 64 val docs take ≈ 6 min on 4 threads.

F1 at threshold 0.5, `ambiguous`, 64 val docs (16,384 sampled positions per lag):

| Lag k (bytes after the end) | syllable | motif | regime |
|---|---|---|---|
| 0 | 0.887 | 0.863 | 0.026 |
| **1 (B-det's decision point)** | **0.936** | **0.895** | **0.084** |
| 2 | 0.953 | 0.911 | 0.313 |
| 3 | 0.965 | 0.924 | 0.485 |
| 4 | 0.969 | 0.944 | 0.610 |
| 8 | 0.981 | 0.967 | 0.739 |
| 16 | 0.988 | 0.980 | 0.810 |
| 64 | 0.990 | 0.984 | 0.826 |
| full document | 0.989 | 0.982 | 0.830 |

Reading:

- **Motif boundaries are causally recoverable:** a causal predictor can reach F1 ≈ 0.9 at lag 1.
  B-det's learned chunking (0.21, below chance) is therefore far from what the data allows.
  E2 B-det as configured does not discover the source's mid-level structure. This is the
  comparison point for M4, where a learned latent segmentation must beat chance clearly and
  move towards this bound.
- **Regime boundaries need look-ahead:** F1 is 0.08 at lag 1 and reaches 0.6 only at lag 4. A
  causal chunker cannot place regime boundaries in time even in principle, so a top level has to
  revise or delay its boundaries (or infer them retrospectively) to recover them.

**B-det variants** (3000 steps each, compared with `bdet-r4`; `chunks` for every run):

| Run | change | val BPB | bytes/chunk | motif F1 | chance | best shifted motif F1 | syllable F1 (chance) | wall-clock |
|---|---|---|---|---|---|---|---|---|
| bdet-r4 | default | 1.3428 | 3.99 | 0.236 | 0.239 | 0.316 (−2) | 0.399 (0.359) | 282 s |
| bdet-r2 | target 2 B/chunk | 1.3301 | 2.06 | 0.288 | 0.310 | 0.389 (+1) | 0.513 (0.550) | 407 s |
| bdet-r8 | target 8 B/chunk | 1.3459 | 7.99 | 0.158 | 0.161 | 0.264 (+1) | 0.168 (0.209) | 281 s |
| bdet-r4-rw0.3 | ratio weight 0.3 | 1.3407 | 3.90 | 0.134 | 0.241 | 0.284 (+1) | 0.331 (0.365) | 334 s |
| bdet-r4-L242 | layers 2/4/2 (6.6 M params) | **1.3136** | 4.10 | 0.118 | 0.236 | 0.316 (+1) | 0.317 (0.352) | 618 s |
| bdet-r4-w8 | encoder/decoder window 8 | 1.3438 | 4.01 | 0.212 | 0.238 | 0.307 (+1) | 0.329 (0.358) | 309 s |

- **No setting finds the motifs:** in every variant, motif F1 at offset 0 is at or below chance,
  syllable F1 too. The fixed-lag bound is 0.895. A stronger ratio loss and more capacity even
  push motif F1 *below* chance (0.13 and 0.12): the boundaries actively avoid motif ends.
- **Quality comes from capacity and chunk rate, not from structure:** more chunks (r2) and more
  layers (L242) lower BPB. L242 matches flat W = 256 at equal steps (1.3136 vs 1.3138), but with
  33 % more FLOPs and 1.3× the wall-clock, so it is still off the compute/quality front.
- **Conclusion for E2:** with the cosine router and the ratio loss, B-det learns *some*
  compression-friendly segmentation, but not the source's hierarchy. That is the baseline the
  latent-segmentation model of M4 has to beat on boundary F1, not only on BPB.

### Results on `topics` (single seed, 12,000 steps)

Do the models use the kilobyte-scale information of the
[topic level](#topic-level-and-the-long-range-bound)? The source has 0.0031 bits/byte beyond
256 bytes, and 0.025 on the 16 bytes after a regime start ("near"). All runs use d256 L4, the
default training, and 8192 train docs (196.6 MB seen). True val BPB is 1.1801; on the near
bytes it is 1.5814.

| Run | context | val BPB | gap | near-start gap | train B/s |
|---|---|---|---|---|---|
| topics-w64 | 64 | 1.2290 | 0.0489 | **0.0659** | 123,491 |
| topics-w256 | 256 | 1.2187 | 0.0386 | 0.0742 | 102,878 |
| topics-w1024 | 1024 | **1.2143** | **0.0342** | 0.0731 | 36,460 |
| topics-full | full | 1.2192 | 0.0391 | 0.0708 | 39,543 |
| topics-bdet | full (B-det r4) | 1.2372 | 0.0571 | 0.0909 | 76,222 |

**Between models** (paired differences on the `bpbw --stride 16` positions, ± per-document
stderr, from `runs/<name>/val_nll.f32` against `val.nll`):

| Comparison | model difference | exact source difference |
|---|---|---|
| W = 64 minus W = 256 | 0.0098 ± 0.0011 | 0.0089 |
| W = 256 minus full | 0.0001 ± 0.0009 | 0.0031 |
| W = 256 minus W = 1024 | 0.0048 ± 0.0010 | 0.0027 |

- **64 → 256 bytes:** the gain is what the source allows.
- **256 bytes → full:** no gain, although the source offers 0.0031.
- **W = 1024 is the best run,** but it beats W = 256 by more than the source allows and also
  beats the full-context model. That is training variance, not context: one seed cannot rank
  differences of this size.

**Within one model: shortening the window at evaluation** (`ahlm-bench eval --run NAME
--layer-window w | --context W`). The same weights are evaluated with a shorter attention window.
There is no seed noise. A model that uses the far context must lose at least about what the
exact source loses at that reach.

| Evaluation of topics-full | reach | Δ all bytes | Δ near | exact excess at that reach: all / near |
|---|---|---|---|---|
| each layer 16 | ≤ 64 | +0.0608 ± 0.0016 | **−0.0343** ± 0.0054 | — |
| each layer 64 (≈ `--context 256`) | 256 | +0.0047 ± 0.0005 | −0.0046 ± 0.0016 | 0.0031 / 0.025 |
| each layer 128 (≈ `--context 512`) | 512 | +0.0012 ± 0.0002 | −0.0004 ± 0.0007 | 0.0012 / 0.010 |
| each layer 256 (≈ `--context 1024`) | 1024 | +0.0003 ± 0.0001 | +0.0001 ± 0.0004 | 0.0004 / 0.004 |

topics-w1024 behaves the same way. Evaluated at context 256 it costs +0.0043 ± 0.0004 overall
and −0.0045 ± 0.0015 near; at context 512, +0.0006 ± 0.0002 and −0.0007 ± 0.0005.

**Conclusions:**

- **No model uses the topic information.** Almost all of the source's information beyond
  512 bytes is in the near bytes (10.8 % × 0.0104 = 0.0011 of 0.0012). There the full-context
  model loses nothing when cut to 512 bytes: −0.0004 ± 0.0007 against the 0.010 that use of the
  topic would cost. Its +0.0012 overall cost therefore falls on positions where the source has
  ≈ 0.0001 to give. It reflects distortion from an unfamiliar window, not lost information.
- **The gap is elsewhere.** Every model is 0.034–0.057 bits/byte above the source, which is ten
  times the total long-range information. Even a perfect topic memory would not change the
  ranking.
- **Regime starts are the weak spot, and long context hurts there:**
  - All models are 0.066–0.091 above the source on the bytes after a regime start.
  - Shortening the window *improves* these bytes. With 16 keys per layer, topics-full gains
    0.035 near, although the exact source at W = 16 is 0.010 *worse* there.
  - The models react too slowly to a regime change: the long history of the old regime outweighs
    the new evidence.
  - W = 64 has the best near-start gap of all runs for the same reason.
- **For M4:** on this preset the gain lies in switching state fast at segment boundaries, not in
  remembering further back. A latent-segmentation model with an explicit regime state should be
  measured on the near-start gap (best so far 0.0659; a perfect W = 16 predictor reaches 0.010).

### GPU performance (E1 default, batch 4 × 4096 bytes, RTX 3050 Ti Laptop)

Per training step (16,384 predicted bytes), full context, from `--profile` (6 steps). Strict f32
(`--no-tf32`) is compared with the default TF32 mode, which uses the tensor-core attention
kernels and TF32 cuBLAS GEMMs:

| Operation | strict f32 (ms/step) | TF32 + tensor-core attention (ms/step) | speed-up |
|---|---|---|---|
| attention backward dK/dV | 107.5 | 45.8 | 2.3× |
| attention backward dQ | 80.6 | 32.2 | 2.5× |
| attention forward | 61.7 | 22.8 | 2.7× |
| GEMMs (forward, input and weight grads) | 75.6 | 55.8 | 1.4× |
| norms, RoPE, GELU, embedding, loss, AdamW, attention pre | 26.7 | 26.1 | — |
| **total** | **352** | **183** | **1.9×** |

**Tensor-core attention** ([src/model/kernels.cu](src/model/kernels.cu), `attn_*_tc`):

- **Structure:** FlashAttention-2 style on `mma.sync.m16n8k8` TF32 (inline PTX; NVRTC needs no
  headers). A block of 4 warps owns 64 rows, each warp 16. Q/dO/K/V fragments, accumulators and
  the online-softmax state live in registers; K/V (or Q/dO) tiles of 64 rows live in padded
  shared memory, rounded to TF32 once at load. Score tiles go from the accumulator to the
  A-operand layout with warp shuffles.
- **Backward:** dQ per query block; dK/dV per key block with transposed scores. Tiles that lie
  entirely outside a warp's causal/window range are skipped.
- **Selection:** the kernels run when `dev.tf32` is set (the default). Strict f32 (tests,
  `--no-tf32`) keeps the f32 kernels; `Device.setTf32` switches cuBLAS and attention together.
- **Verification:** o, lse, dq, dk and dv agree with the f32 kernels to ≈ 1e-3 (TF32 rounding)
  for head dims 32/64, T not a multiple of 64, and windows 0/31/70/full. Mutations of the mask,
  the lse index and Dv are caught. Training curves match the f32 run (step 14: val 2.1265 vs
  2.1266).
- **Earlier result for reference:** with TF32 GEMMs and f32 attention a step took 309 ms.
  Attention is still 55 % of the step. The forward kernel reaches ≈ 6 TFLOP/s on causal FLOPs
  (4 layers × 4 docs × 8 heads × 2·T²·D ≈ 1.4e11 FLOP in 22.8 ms). Its distance to the device's
  TF32 peak has not been measured (Nsight Compute). Context-limited models only visit tiles
  inside their window and are much cheaper.

## M4: HPGM with one latent level

M4 implements Architecture B of v0.2 with L = 1 (variant B-res, with B-strict as a flag) and
the tools to judge it: the rate decomposition of the bound, importance-weighted bounds and a
boundary analysis against the true segments. The model shares B-det's encoder / main network /
decoder structure, so B-res vs. B-det isolates the stochastic segment latents and boundaries.

### Model (`--arch hpgm`, [src/model/hpgm_config.zig](src/model/hpgm_config.zig))

Position t predicts byte b_t from inputs [BOS, b_0 .. b_{t-1}]. m_t = 1 means "a segment ends
with byte t". The last byte and segments of n_max bytes end by force, under prior and posterior.

| Part | Definition |
|---|---|
| encoder | h = local causal layers over the bytes (window `--window`); h_t sees b_<t |
| main network (context u) | causal Transformer over segments, input X_j = h_{a_j} + W_zm z_{j-1} (a_j: first byte of segment j); u_j uses bytes before a_j only. B-strict (`--strict`): X_j = W_zm z_{j-1} |
| latent prior | z_j ~ N(mu_p, sigma_p) from RMSNorm(u_j); d_z = 32 |
| decoder | local causal layers on h_t + u_{k_t} + W_zd z_{k_t} + E_d[c_t] → byte logits |
| hazard (prior boundary) | sigmoid(MLP(h_{t+1} + u_{k_t} + W_zh z_{k_t} + E_h[c_t]) + b_p[c_t]); h_{t+1} has seen b_t |
| boundary posterior | q(m_t = 1) = sigmoid(w · xi_{t+1+κ} + b_q[c_t]), lookahead κ = `--lookahead` (1) |
| latent posterior | q(z_j) = N(mu_q, sigma_q) from xi_{a_j + κ_z}, κ_z = `--z-lookahead` (8) |

xi = extra local causal layers on top of h (`--post-layers`, `--post-window`). c_t is the
number of bytes of the current segment up to t; E_d and E_h are position-in-segment embeddings.
log sigma is soft-bounded to ±4.

**Objective (nats; reported with β = 1, the true bound):**
−ELBO = Σ_t CE_t + β_M Σ_{t free} KL(Bern q_t ‖ Bern λ_t) + β_z Σ_j KL(q(z_j) ‖ p(z_j | u_j)).
Divided by N ln 2 this is D + R_M + R_1 (Eq. 9 of v0.2), logged as `D/R_M/R_z`.

**Deviations from v0.2, and why:**

- **The latent posterior reads a fixed κ_z bytes from the segment start**, not the whole
  segment (Eq. 7). Then z̄_t and c_t depend on m_<t only, never on m_t. The per-step Bernoulli
  KL between q(m_t) and the hazard is therefore exact in expectation (v0.2 §3.2 needed the
  sampled log-ratio because there z̄_t descends from m_t). Candidate latents also exist at every
  position, which the boundary gradient needs. The ELBO stays a valid bound for any q.
- **Position-in-segment embeddings.** The v0.2 decoder sees "the current segment plus W earlier
  bytes", which tells it the offset inside the segment; a plain sliding window does not.
- **The context u_j is the main network at the segment start**, fed by the encoder state at
  that byte (as in B-det), instead of an aggregate over the decoder states of segment j − 1.

**Estimators.** Latents: reparameterisation (one sample per position). Boundaries: hard samples
in the forward pass, straight-through Concrete gradient (temperature τ annealed 1.0 → 0.3) in
the backward pass. The start indicator s_t = m_{t−1} enters differentiably in the copy/update
z̄_t = s_t ẑ_t + (1 − s_t) z̄_{t−1} (VTA-style) and in the latent price Σ_t s_t KL_t.

Training options: `--kl-warmup F` (β_z rises from 0 over a fraction F of the steps, default
0.1), `--free-bits X` (nats per segment, warm-up only), `--boundary-warmup F` (same for β_M),
`--boundary-freeze F` (warm start: posterior boundaries get no gradient for a fraction F),
`--tau-start/--tau-end`, `--beta-m`.

### Verification

- **f64 reference** ([src/model/ref_hpgm.zig](src/model/ref_hpgm.zig)). In `relaxed` mode the
  forward pass uses the relaxed sample where the straight-through pass uses the hard one. The
  loss is then smooth for a fixed hard segmentation, and all parameter gradients are checked by
  finite differences, for B-res and B-strict. Injected errors in the latent-KL gradient and in
  the straight-through term are caught.
- **Straight-through vs. relaxed:** with saturated relaxed samples (τ → 0) both modes give the
  same loss.
- **Causality:** with fixed segments and latents, changing bytes from position u on leaves the
  logits before u and the hazard before u − 1 unchanged. The posterior boundary logits and
  latent means change only within their lookahead.
- **GPU** ([src/model/hpgm.zig](src/model/hpgm.zig), kernels `hpgm_*` in
  [src/model/kernels.cu](src/model/kernels.cu)): segmentation, CE, both KL terms, the
  per-position code lengths and all gradients match the reference in straight-through mode
  (strict f32). This holds for B-res, and for B-strict with frozen boundaries.
- **Noise:** the counter-based generator is reproducible and has the right first two moments.

### Evaluation tools

```sh
./zig-out/bin/ahlm-bench train --arch hpgm --run NAME --steps 3000 [options above]
./zig-out/bin/ahlm-bench segments --run NAME      # segment ends vs. true ends -> runs/NAME/segments.json
./zig-out/bin/ahlm-bench iwae --run NAME --samples 1,16,128   # -> runs/NAME/iwae.json
./zig-out/bin/ahlm-bench entropy --run FLAT [--rule abs --rate 0.25]  # entropy ends -> runs/FLAT/{train,val}.ends
./zig-out/bin/ahlm-bench ends --run NAME --out OUT     # q's thresholded ends -> runs/OUT/{train,val}.ends
python tools/lexseg.py data/synth-ambiguous --write OUT  # unsupervised lexicon ends -> runs/OUT/{train,val}.ends
```

- **Validation BPB of an HPGM run** is the negative ELBO with one posterior sample per document.
  Evaluation noise seeds are fixed per batch, so runs are comparable. It is an upper bound on
  the model's code length; `iwae` tightens it (BPB_IWAE(K), non-increasing in K). The
  per-position code lengths (`val_nll.f32`, near-start BPB) put each segment's latent KL on its
  first byte.
- **`segments`** scores two boundary predictors with zero noise:
  - the thresholded posterior q > 1/2, whose bound is the fixed-lag oracle at lag κ;
  - the prior hazard along that segmentation, whose bound is the lag-0 oracle.

  It reports P/R/F1 per level, chance F1 at the same rate, F1 at label offsets −2..+2, and the
  segment-length histogram.

### First diagnostics (`ambiguous`, 300–600 steps, single seed)

Short runs, to see whether the latents and boundaries are used at all. They are not
comparable in BPB with the 3000-step baselines. All runs use the defaults above unless listed;
"window" is the encoder and decoder window, and the posterior window is 31 throughout.

| Run | steps | window | variant | schedule | val −ELBO | D | R_M | R_z | bytes/segment |
|---|---|---|---|---|---|---|---|---|---|
| m4-smoke¹ | 300 | 31 | B-res | KL warm-up 10 % | 1.5617 | 1.5611 | 0.0000 | 0.0006 | 15.99 |
| m4-w4¹ | 600 | 4 | B-res | KL warm-up 10 % | 1.4693 | 1.4689 | 0.0000 | 0.0004 | 16.00 |
| m4-w4-fb¹ | 600 | 4 | B-res | KL warm-up 30 %, free bits 0.5 | 1.4729 | 1.4726 | 0.0000 | 0.0003 | 16.00 |
| m4p-w31 | 600 | 31 | B-res | KL + boundary warm-up 30 % | 1.4695 | 1.4691 | 0.0000 | 0.0004 | 16.00 |
| m4p-w4 | 600 | 4 | B-res | KL + boundary warm-up 30 % | 1.4666 | 1.4663 | 0.0000 | 0.0004 | 16.00 |
| m4f-w4 | 600 | 4 | B-res | + boundary freeze 30 % | 1.4786 | 1.4783 | 0.0000 | 0.0003 | 16.00 |
| m4s-w4 | 600 | 4 | B-strict | KL + boundary warm-up 30 % | 1.4567 | 1.4565 | 0.0000 | 0.0001 | 16.00 |
| m4sf-w4 | 600 | 4 | B-strict | + boundary freeze 30 % | 1.4730 | 1.4728 | 0.0000 | 0.0002 | 16.00 |
| m4diag-b0² | 400 | 4 | B-res | β_z = 0, boundaries frozen | (45.5) | **0.2045** | 0.0010 | 45.3 | 3.81 |

¹ before the position-in-segment embeddings. ² diagnostic only: free latents, not a bound.

Reading:

- **Every run reaches the same degenerate solution** (v0.2 §3.5, "boundaries only when
  forced"). The latent rate goes to zero, and all segments end by force at n_max = 16. Boundary
  bits are then zero, because forced ends cost nothing under either distribution.
- **This happens in the first ~200 steps,** before the latents become informative, and it
  survives:
  - every remedy of the spec tried: KL warm-up, free bits, boundary warm-up, and a warm start
    with boundaries frozen at the initial rate (1 per 4 bytes);
  - a 4-byte window, where the decoder sees only ~9 bytes;
  - B-strict, where the main network learns about the past only through the latents.
- **The latent channel itself works:** with β_z = 0 (latents free), D falls to 0.20 bits/byte,
  far below the source entropy (1.275), because z sees 8 bytes ahead.
- **So the collapse is the identification problem of Proposition 2,** not a broken path.
  - Information sent through z costs as much KL as it saves in byte bits. An autoregressive
    path that is merely good enough wins the optimisation.
  - A new segment start initially only injects noise (σ_q ≈ 1), so the straight-through
    signal favours fewer starts.
  - Nothing in the objective rewards aligning segments with motifs until z is in use.
- **Tools check:** `segments` on m4f-w4 reports F1 equal to chance at every level (all
  segments forced). IWAE with K = 16 tightens the bound by only 0.0007 bits/byte, as expected
  for unused latents.

### 3000-step runs with the latent-friendly schedule

Both runs: window 4, KL warm-up over 50 % of the steps, free bits 1 nat per segment during
warm-up, boundaries frozen for the first 30 %, then boundary warm-up over 20 %. Same data and
step count as `bdet-r4` (val 1.3428).

| step | B-res: D / R_z (bits/byte), bytes/segment | B-strict: D / R_z, bytes/segment | β_z |
|---|---|---|---|
| 300 | 0.603 / 2.013, 3.4 | 0.639 / 2.165, 3.5 | 0.2 |
| 900 (release) | 0.692 / 1.015, 3.3 | 0.827 / 0.864, 3.3 | 0.6 |
| 1200 | 1.160 / 0.324, 16.0 | 1.169 / 0.316, 16.0 | 0.8 |
| 1500 | 1.315 / 0.126, 16.0 | 1.316 / 0.126, 16.0 | 1.0 |
| 3000 | 1.378 / 0.0003, 16.0 | 1.386 / 0.0001, 16.0 | 1.0 |
| **val −ELBO** | **1.3982** | **1.4061** | |

- **While β_z < 1 the latents are heavily used** (R_z ≈ 2 bits/byte). As β_z approaches 1,
  the rate drains back into the autoregressive path, and the final bound is worse than B-det
  at equal steps.
- **Boundaries collapse to forced within ~300 steps of their release,** even though z then
  still carries ~1 bit/byte. So the collapse is not only "z unused, boundaries irrelevant".
  The boundary gradient itself pushes towards fewer, forced segments.
  - A likely contributor is the latent price in the straight-through term: at a non-start
    position t it is KL_t of the candidate ẑ_t against the *current* segment's context, an
    approximation of the counterfactual.
- **Segments:** F1 equals chance at every level for both runs (motif 0.098 vs. chance 0.098;
  lag-1 oracle 0.895).
- **Gates:** neither G0 (recover the hierarchy) nor G1 (R̄₁ > 0 robustly, B-res ≥ B-det) is
  met by M4 in its current form.

### Is the collapse an estimator artefact? (`gradbias`)

`ahlm-bench gradbias --run NAME --params params_step<N>.bin --samples K --tau X`
([src/model/gradbias.zig](src/model/gradbias.zig)) compares two estimates of the directional
derivative of the per-byte bound:

- **ST:** the straight-through gradient the trainer uses (β = 1).
- **FD:** central differences of the sampled bound with common random numbers (same
  documents, same noise on both sides). Averaged over samples, FD converges to the derivative
  of the expected bound up to O(δ²). It includes the effect of boundaries that flip, which is
  exactly what straight-through approximates.

It needs no score-function estimator: with thousands of boundary decisions per document,
REINFORCE/VIMCO is far noisier. A pathwise direction (the output head, which no boundary
depends on) serves as the control, where ST and FD must agree. `--save-every N` writes the
checkpoints.

Checkpoint: step 900 of a rerun of the B-res 3000-step run above. This is the moment the
boundaries are released (3.5 bytes/segment, R_z ≈ 1 bit/byte; the rerun reproduces the final
bound, 1.3984 vs. 1.3982). 64 samples of 4 val documents, τ = 0.697, strict f32. Derivative of
the per-byte −ELBO in nats per unit step; positive = the bound gets worse as the parameter
grows.

| Direction | ST | FD, δ = 0.05 | FD, δ = 0.2 |
|---|---|---|---|
| control: output head (pathwise) | 0.153 ± 0.004 | 0.160 ± 0.004 | 0.244 ± 0.004 |
| all count biases b_q (boundary rate) | 0.0991 ± 0.0002 | **0.0266 ± 0.0012** | 0.0271 ± 0.0006 |
| b_q[c = 1] | 0.0709 | 0.0390 ± 0.0012 | 0.0402 |
| b_q[c = 2] | 0.0680 | 0.0248 ± 0.0010 | 0.0237 |
| b_q[c = 3] | 0.0603 | 0.0141 ± 0.0008 | 0.0148 |
| b_q[c = 4] | 0.0512 | 0.0091 ± 0.0008 | 0.0091 |
| b_q[c = 6] | 0.0300 | 0.0042 ± 0.0006 | 0.0040 |
| mean ST direction on (w_qb, b_q) | 5.02 | 1.81 | 3.13 |

- **The control agrees** at δ = 0.05; at δ = 0.2 curvature dominates, so δ = 0.05 is the
  reference.
- **Straight-through has the right sign but overstates the push towards fewer boundaries,**
  by 3.7× for the overall rate and by 2× (one-byte segments) up to 7× (six-byte segments).
- **The true derivative is positive too:** at this point, fewer boundaries genuinely improve
  the bound. The collapse to forced segments is therefore a property of the objective for
  this model, not an estimator artefact, and an unbiased estimator would not prevent it. The
  remedies have to be constraints: the rate constraint and the segment-masked decoder below.


### Constraints against the collapse

New options:

- **`--target-rate R --rate-lr η`:** a signed segment-rate constraint. It adds
  μ · (1/N) Σ_t q(m_t = 1) to the training loss, and μ follows dual ascent,
  μ ← μ + η (rate − R), from the end of the boundary freeze.
  - It deviates from v0.2: the compute price of §5 is a one-sided budget and pushes towards
    *fewer* segments, the direction of the collapse.
- **`--dec-segment W`:** a segment-masked decoder. Decoder position t attends only to positions
  a(t) − W … t, where a(t) is the first byte of the segment of t. This gives the "current
  segment plus W earlier bytes" decoder of v0.2 Eq. 3.
  - All six attention kernels (f32 and tensor-core, forward and backward) take an optional
    per-query lower key bound.
  - The f64 reference has the same bound. Finite differences, the GPU-vs-reference check and
    a tensor-core-vs-f32 check cover it.
- **`--dec-window`:** sets the decoder window separately from the encoder window.

All runs: 3000 steps with the schedule of the 3000-step runs above (KL warm-up 50 %, free
bits 1 nat, boundary freeze 30 %, boundary warm-up 20 %); single seed. The laptop GPU was
power- and thermally throttled during this batch, so wall-clock times are not comparable.

| Run | change against `m4-res-w4-long` | val −ELBO | R_z at the end | bytes/segment | motif F1 (chance) |
|---|---|---|---|---|---|
| m4-res-w4-long | — | 1.3982 | 0.0003 | 16 (all forced) | 0.098 (0.098) |
| m4-nmax64 | n_max = 64 | 1.4039 | 0.00004 | 64 (all forced) | — |
| m4-rate23 | target rate 0.23 (true motif rate), η = 0.02 | stopped at step 1600 | 0.024 | 16 (all forced) from step 1000 | — |
| m4-rate23-fast | target rate 0.23, η = 0.5 | stopped at step 1200 | — | oscillates: 1.0 ↔ 16 | — |
| m4-segdec | B-strict, encoder window 2, decoder: segment + 1 byte (`--dec-segment 0`, decoder window 31) | 1.4614 | 0.0003 | 16 (all forced) | 0.098 (0.098) |
| m4-segdec-rate23 | m4-segdec + target rate 0.23, η = 0.05 | stopped at step 1300 | 0.22 (falling) | 16 (all forced) from step 1000 | — |

Reading:

- **Forced ends are an attractor.** With n_max = 64 the segments pile up at 64 instead of 16.
- **The rate constraint cannot place boundaries; it only moves their overall level.**
  - With a slow multiplier (η = 0.02 or 0.05) the posterior saturates (q ≈ 0) within ~100
    steps of the release. After that the constraint gradient μ q (1 − q) vanishes: μ grows to
    −3.3 while the rate stays at the forced 0.063.
  - With a fast multiplier (η = 0.5) the rate oscillates between "every byte ends a segment"
    and "forced only".
  - At no point does the posterior prefer some positions over others. This matches the
    gradient diagnostic: the bound gives no position-specific reason for a boundary.
- **The segment-masked decoder does not change the outcome.** Inside a segment the decoder is
  still autoregressive over the segment's own bytes. Long forced segments give it the most
  context, and the segment content is not needed in z (R_z → 0.0003).

### Option 1: a decoder without byte content, oracle segments, and a corrected boundary gradient

New options:

- **`--no-dec-bytes`:** the decoder input is u_{k_t} + W_zd z̄_t + E_d[c_t]. The bytes of a
  segment are predicted from its latent, its context and the position only; with
  `--dec-window 0` the decoder cannot mix positions either. The hazard, main network and
  posterior still see the bytes.
- **`--oracle-level L`** (diagnostic): the posterior boundaries are the true level-L ends,
  as a point mass (q-logits ±12), so the bound stays valid. `--oracle-until F` uses the oracle
  only for a fraction F of the steps; meanwhile the posterior's own boundary logits are trained
  to imitate it (cross-entropy), and then they are released.
- **`--sf-horizon H`:** a score-function boundary gradient instead of straight-through. The
  update is (m_t − q_t)(R_t − b_c), where R_t is the code length of the next H bytes after
  decision t and b_c the mean of R over positions with the same segment length c. It keeps the
  exact gradient of the analytic boundary KL. Truncating to H bytes ignores longer effects
  through the main network.

All options are covered by finite differences and GPU-vs-reference tests (the
score-function kernels by a CPU comparison).

All runs: 3000 steps, window 4, KL warm-up 50 %, free bits 1 nat; boundary freeze 30 % and
boundary warm-up 20 % unless an oracle is used.

| Run | decoder | boundaries | gradient | val −ELBO | D / R_M / R_z | bytes/seg | motif F1 (chance) |
|---|---|---|---|---|---|---|---|
| m4n-nar-long | no bytes | learned | ST | 1.8019 | 1.613 / 0.000 / 0.189 | 16 (forced) | 0.098 (0.098) |
| m4n-nar-oracle2 | no bytes | **true motif ends** | — | 1.4437 | 0.558 / 0.124 / 0.762 | 4.38 | (1) |
| m4-res-oracle2 | with bytes (B-res) | **true motif ends** | — | **1.3200** | 1.111 / 0.136 / 0.073 | 4.38 | (1) |
| m4n-nar-orel (ST) | no bytes | oracle 50 %, then learned | ST | — | collapses within 100 steps of the release (1.489 → 1.886) | 16 | — |
| m4sf-nar-orel | no bytes | oracle 50 %, then learned | SF, H = 16 | 1.5032 | 0.890 / 0.018 / 0.596 | 3.97 | **0.658** (0.239) |
| m4sf-nar | no bytes | learned | SF, H = 16 | 1.4645 | 0.686 / 0.424 / 0.354 | 3.92 | 0.262 (0.241) |
| m4sf-res | with bytes (B-res) | learned | SF, H = 16 | 1.3848 | 1.384 / 0.000 / 0.000 | 2.38 (q < ½ everywhere) | — |

References at 3000 steps: B-det 1.3428, flat W = 256 1.3138, B-res with straight-through
1.3982. In the 600-step runs with the short schedule, the no-bytes decoder and a decoder
seeing one byte stay at the unigram / bigram level (1.875 / 1.776), with unused latents.

**The straight-through gradient has the wrong sign at the aligned solution.** `gradbias` on
m4n-nar-orel at step 1500: the oracle phase is over, the imitating posterior is free and makes
segments of 4.3 bytes, τ = 0.548, 64 samples.

| Direction | ST | SF, H = 16 | FD, δ = 0.05 |
|---|---|---|---|
| control: output head | 0.2085 | 0.2085 | 0.2052 |
| b_q, all counts | 0.0574 | 0.0166 ± 0.0008 | 0.0146 ± 0.0036 |
| b_q[c = 1] | 0.110 | 0.113 | 0.111 |
| b_q[c = 2] | 0.071 | 0.064 | 0.062 |
| **b_q[c = 3]** | **+0.037** | −0.025 ± 0.002 | −0.026 ± 0.003 |
| **b_q[c = 4]** | **+0.017** | −0.019 ± 0.001 | −0.023 ± 0.003 |
| **b_q[c = 5]** | **+0.011** | −0.010 ± 0.001 | −0.010 ± 0.002 |
| b_q[c = 6] | −0.008 | −0.034 ± 0.001 | −0.034 ± 0.002 |

Reading:

- **The generative model is good when the segments are right.** With the true motif ends,
  B-res reaches 1.3200 at 3000 steps: better than B-det (1.3428) and close to the best flat
  model (1.3138), with the smallest near-regime-start gap of any model on this source (0.046).
  The bound is valid for any q, so this is an upper bound on the model's own code length.
  Inference is what fails.
- **Without byte content in the decoder, the latents become necessary,** and with true
  segments the rate decomposition resembles the source's own: R_z 0.76 bits/byte, against the
  source's choice bits of 0.643 (motif) + 0.237 (syllable).
- **Straight-through was the reason the hierarchy could not survive.**
  - For segments of 3–5 bytes, the most common motif lengths, it has the wrong sign.
  - It sees the effect of a boundary only through z̄ and the latent price. It misses the reset
    of the position in the segment, the new context u and the hazard counts.
  - Released from the oracle, straight-through destroys the aligned solution within 100
    steps. The score-function gradient matches the finite differences in every direction and
    keeps it: motif F1 0.658 against chance 0.239 (B-det: 0.21–0.24; lag-1 oracle 0.895).
- **From scratch, the score-function gradient avoids the collapse but does not find the
  motifs.**
  - With the no-bytes decoder it settles on its own segmentation: 3.9 bytes per segment,
    motif F1 0.262 (chance 0.241), large boundary bits (R_M 0.42). That gives 1.4645, close to
    the oracle's 1.4437, so alignment buys little in this model.
  - With bytes in the decoder (B-res), posterior and prior boundaries become the same
    uninformative random process (R_M ≈ R_z ≈ 0, q < ½ everywhere). The bound is 1.3848,
    against 1.3200 with true segments.
- **Gates:** G1 (R̄₁ > 0 robustly) holds only for the no-bytes decoder, and then BPB is worse
  than B-det. G0 (recover the hierarchy) holds only when the aligned solution is reached from
  the oracle.

### Warm start from an entropy segmentation, and the posterior lookahead

New tools:

- **`ahlm-bench entropy --run FLAT`** ([src/model/entropy.zig](src/model/entropy.zig)): a
  trained flat model gives, per byte, the predictive entropy H_t = H(b_t | b_<t) and the
  surprisal. The command scores boundary rules on val against the true ends. With
  `--rule abs --rate R` it writes `runs/FLAT/{train,val}.ends`, where a segment ends at byte j
  if H_{j+1} exceeds the val quantile that gives R ends per byte. The rule depends on
  b_0..b_j only.
- **`train --ends-from FLAT`:** these ends replace the true ends of `--oracle-level`. With
  `--oracle-until F`, the posterior imitates them for a fraction F of the steps and is then
  released. This is a warm start without labels.

The flat model is e1-w256-long (val BPB 1.295; mean entropy 1.287, so it is calibrated). Its
motif F1 on val:

| signal | ends / byte | motif F1 | chance |
|---|---|---|---|
| entropy, abs | 0.20 / **0.25** / 0.30 | 0.684 / **0.741** / 0.738 | 0.213 / 0.239 / 0.259 |
| entropy, rise (H_{j+1} − H_j) | 0.20 | 0.692 | 0.213 |
| surprisal, abs | 0.50 (best) | 0.584 | 0.313 |

Surprisal is a poor detector, even the source's exact surprisal (`val.nll`): best motif F1
0.59, at 0.48 ends per byte. The largest surprisals are mostly not at motif starts. The
warm-start runs use entropy, abs, 0.25 ends per byte.

Runs: 3000 steps, window 4, posterior window 31, free bits 1 nat, score-function gradient
(H = 16) after the release, KL warm-up 50 % unless noted. κ is the boundary lookahead of the
posterior.

| Run | decoder, κ | boundaries | val −ELBO | D / R_M / R_z | bytes/seg | motif F1 (chance) |
|---|---|---|---|---|---|---|
| m4e-res-fixed | B-res, 1 | entropy ends, fixed | 1.5453 | 1.308 / 0.218 / 0.019 | 3.97 | (0.741) |
| m4e-res | B-res, 1 | entropy ends 50 %, then learned | 1.3813 | 1.380 / 0.001 / 0.000 | 8.80 | 0.422 (0.152) |
| m4e-nar | no bytes, 1 | entropy ends 50 %, then learned | 1.4111 | 1.032 / 0.002 / 0.377 | 2.12 | 0.514 (0.308) |
| m4sf-res-orel | B-res, 1 | true motif ends 50 %, then learned | 1.3699 | 1.360 / 0.009 / 0.000 | 3.70 | 0.597 (0.247) |
| m4sf-res-orel-kw | B-res, 1; KL warm-up 25 % | true motif ends 50 %, then learned | 1.3637 | 1.355 / 0.009 / 0.000 | 3.97 | 0.613 (0.239) |
| m4sf-res-orel-la8 | B-res, **8**; KL warm-up 25 % | true motif ends 50 %, then learned | 1.3595 | 1.211 / 0.148 / 0.000 | 4.85 | **0.887** (0.217) |
| m4sf-res-la8 | B-res, **8** | learned (boundary freeze 30 %) | 1.3763 | 0.695 / 0.679 / 0.002 | 3.25 | 0.313 (0.262) |

References: B-res with the true motif ends throughout 1.3200, B-res from scratch with κ = 1
1.3848, B-det 1.3428, no-bytes decoder from scratch 1.4645. The motif F1 is that of the
thresholded posterior. For m4e-res-fixed the posterior is not trained, so the F1 in brackets
is that of the entropy ends themselves.

Reading:

- **The entropy ends find motifs, but B-res cannot use them.**
  - As a fixed segmentation they give B-res only 1.545, worse than learning from scratch.
  - The boundaries cost 0.22 bits/byte (true ends: 0.14), so the prior hazard predicts them
    poorly.
  - The latents barely help (D 1.31 against 1.11 with true ends).
  - After the release, B-res drops them: 1.381, the same as from scratch.
- **For the no-bytes decoder the warm start helps:** 1.411, below both its from-scratch
  result (1.465) and its result with fixed true motif ends (1.444). It uses its latents
  (R_z 0.38) on short, roughly syllable-sized segments (2.1 bytes; syllable F1 0.65 against
  chance 0.54). It is still worse than B-det.
- **With lookahead 1, B-res loses even a true-motif start.**
  - At the release the boundary rate falls to ~0.01 bits/byte, so the posterior moves towards
    the prior. Motif F1 drops to 0.6, and the bound to 1.36–1.37 instead of the 1.32 of the
    run with the oracle throughout.
  - The KL schedule is not the cause. With the KL warm-up finished by 25 %, the latents are
    already unused before the release (R_z < 0.01 at step 1000), and the result is the same.
  - With true ends and unused latents, D is 1.18. The gain over the released model (1.36)
    comes from the segment structure itself: the position in the segment, the segment
    context and the hazard.
- **Lookahead 8 keeps the true-motif segmentation after the release.**
  - With lookahead 1, q cannot be sure where a motif ends; the lag-1 oracle reaches F1 0.895.
    With lookahead 8 the lag-8 oracle reaches 0.967.
  - Released from the true ends, κ = 8 keeps the boundaries (motif F1 0.887, R_M 0.148). This
    is the first B-res run whose posterior stays aligned without labels.
  - The bound still rises at the release (1.334 → 1.401) and only recovers to 1.360. The
    sampled boundaries of a q that is not a point mass cost D (1.18 → 1.21).
- **From scratch, lookahead 8 turns the boundaries into a side channel.**
  - The boundary rate rises to 0.68 bits/byte and D falls to 0.70: q places ends according
    to the next 8 bytes, and the decoder reads them back.
  - The sum (1.376) is no better than the other runs from scratch, and the segments are not
    motifs (F1 0.31).
  - This is Proposition 2 in practice: the bound does not prefer information in z, in m or in
    D.
- **Gates:** unchanged. G0 holds only from a labelled start, now also for B-res with κ = 8.
  G1 is not met.

### Gradual release, side channel, short-context entropy ends, SF horizon

New flag: **`train --release-over R`** (with `--oracle-until F`). Between F and F + R, the
posterior boundary logit is (1 − α) · oracle + α · own, with α rising linearly from 0 to 1.
The own logit gets α times the boundary gradient plus (1 − α) times the imitation gradient
(kernel `hpgm_mix_grad`). The bound stays valid throughout.

Same setup as above: 3000 steps, `ambiguous`, one seed each.

| Run | change against the reference run | val −ELBO | D / R_M / R_z | bytes/seg | motif F1 (chance) |
|---|---|---|---|---|---|
| m4sf-res-orel-la8-ramp | m4sf-res-orel-la8 + gradual release 50 → 70 % | 1.3592 | 1.186 / 0.155 / 0.000 | 4.67 | 0.904 (0.221) |
| m4sf-res-orel-la8-p3 | m4sf-res-orel-la8 + 3-layer posterior (5.77 M params) | **1.3433** | 1.201 / 0.142 / 0.000 | 4.54 | **0.926** (0.225) |
| m4sf-res-la8-bm2 | m4sf-res-la8 + β_m = 2 | 1.4011 | 1.382 / 0.000 / 0.000 | 16.0 (all forced) | 0.098 (0.098) |
| m4e16-res-fixed | m4e-res-fixed with ends from e1-w16-long | 1.5251 | 1.303 / 0.180 / 0.014 | 3.92 | (0.734) |
| m4sf-res-h4 | m4sf-res with H = 4 | 1.3988 | 1.380 / 0.000 / 0.000 | 16.0 (all forced) | 0.098 (0.098) |
| m4sf-res-h32 | m4sf-res with H = 32 | 1.3978 | 1.380 / 0.000 / 0.000 | 15.0 (all forced) | 0.098 (0.098) |

The reference runs: m4sf-res-orel-la8 1.3595 (F1 0.887), m4sf-res-la8 1.3763, m4e-res-fixed
1.5453, and m4sf-res (H = 16) 1.3848. Other references: B-det 1.3428, and B-res with the true
motif ends throughout 1.3200.

Reading:

- **A gradual release does not help.**
  - The final bound is unchanged (1.3592 against 1.3595 for the abrupt release).
  - The val bound rises as α goes to 1: 1.334 at 50 %, 1.331 at 58 %, 1.361 at 67 %, and
    1.382 at 75 %. It then recovers to 1.359.
  - So the problem is not how abrupt the switch is. q's own boundaries are worse than the
    oracle's.
- **A larger posterior closes most of the gap after the release.**
  - With 3 posterior layers instead of 1, the bound rises less at the release (1.336 → 1.380)
    and recovers to 1.3433. It was still falling at step 3000.
  - Motif F1 is 0.926, close to the lag-8 oracle (0.967).
  - This is level with B-det (1.3428). But the run starts from labels and has more
    parameters, so it says nothing about G1.
  - Reading: the 1-layer posterior (window 31) is too small to reproduce the motif ends
    sharply. Its uncertain q pays for sampled wrong boundaries in D.
- **β_m = 2 does not close the side channel at κ = 8 in a useful way.**
  - The boundary rate briefly rises to 0.6 bits/byte at 1000 steps. Then q stops placing
    ends: every segment is forced at n_max = 16, and R_M = 0.
  - The bound is 1.401, worse than with β_m = 1 (1.376). A single weight on R_M has no
    setting between a side channel and no boundaries.
- **Short-context entropy ends are only slightly cheaper for the hazard.**
  - The flat model with W = 16 finds motifs as well as W = 256 (F1 0.734 against 0.741 at
    0.25 ends/byte).
  - As a fixed segmentation, the boundaries cost 0.18 bits/byte instead of 0.22, and the
    bound is 1.525 instead of 1.545. Both are far from the true ends (R_M 0.14, 1.320).
  - So the hazard's cost is not mainly a matter of context length. The entropy ends differ
    from the true ends in ways the hazard cannot predict (motif P 0.70, so 30 % false ends).
    Their segments do not help D either (1.30 against 1.18 with the true ends).
- **The score-function horizon is not the bottleneck.**
  - With H = 4 and H = 32, B-res from scratch collapses to no boundaries at all. All segments
    are forced at 16 bytes, and the bound is 1.399 / 1.398.
  - With H = 16, m4sf-res reached an uninformative random segmentation (1.385, 2.4 bytes per
    sampled segment). The difference is the collapse mode, and with one seed per run it is
    likely noise. No horizon finds the segments.
- **Gates:** unchanged.
  - G0 holds from a labelled start, and best with the 3-layer posterior (motif F1 0.93).
  - G1 is not met. No run from scratch keeps informative boundaries.

### Posterior capacity from scratch, matched B-det, target rate, seeds

Same setup: 3000 steps, `ambiguous`. "p3" means 3 posterior layers (5.77 M parameters; the
1-layer HPGM has 4.20 M). "From scratch" uses the schedule of m4sf-res: KL warm-up 50 %,
boundary freeze 30 %, boundary warm-up 20 %, score-function gradient with H = 16.

| Run | setup | val −ELBO | D / R_M / R_z | bytes/seg | motif F1 (chance) | train FLOP/byte |
|---|---|---|---|---|---|---|
| m4p3-res | p3, κ = 1, from scratch | 1.3675 | 0.888 / 0.478 / 0.002 | 3.92 | 0.262 (0.241) | 28.2 M |
| m4p3-res-la8 | p3, κ = 8, from scratch | 1.3648 | 0.728 / 0.634 / 0.002 | 3.35 | 0.250 (0.259) | 28.9 M |
| m4p3-res-tr23 | m4p3-res + target rate 0.23 | 1.4084 | 1.408 / 0.000 / 0.000 | 16 (all forced) | 0.098 (0.098) | 25.6 M |
| m4p3-res-la8-tr23 | m4p3-res-la8 + target rate 0.23 | 1.3801 | 0.850 / 0.528 / 0.002 | 4.89 | 0.175 (0.216) | 27.4 M |
| **bdet-m5** | B-det, 5 main layers (5.77 M params) | **1.3395** | — | 3.93 | — | 18.9 M |

Release runs (κ = 8, true motif ends for 50 %, then learned), seeds 1 / 2 / 3:

| posterior | val −ELBO | mean ± sd | motif F1 |
|---|---|---|---|
| 1 layer | 1.3595 / 1.3577 / 1.3611 | 1.3594 ± 0.0017 | 0.887 / 0.897 / 0.888 |
| 3 layers | 1.3433 / 1.3419 / 1.3446 | 1.3433 ± 0.0014 | 0.926 / 0.927 / 0.921 |

Reading:

- **The 3-layer posterior's gain is real.** It is 0.016 bits/byte better across three
  seeds, about ten times the seed-to-seed standard deviation. Its motif F1 is 0.92–0.93
  against 0.89–0.90.
- **From scratch, a stronger posterior builds a side channel instead of finding segments.**
  - With κ = 1 the bound improves from 1.3848 (1 layer) to 1.3675, and with κ = 8 from
    1.3763 to 1.3648. In both, R_M is large (0.48 / 0.63 bits/byte), D is small, and motif F1
    is at chance.
  - Even one byte of lookahead is enough: the 3-layer posterior places ends from the next byte,
    and the decoder reads them back. The 1-layer posterior did not manage this at κ = 1.
- **The target rate holds the number of boundaries, not their position.**
  - κ = 8: the rate stays at 0.21 (target 0.23), but R_M stays at 0.53 and motif F1 is below
    chance (0.18). The side channel adapts to the given rate.
  - κ = 1: q collapses to no ends at all and the constraint does not bring it back. The
    multiplier reaches μ = −2.0 at step 3000 with the rate at 0.063 (the n_max floor).
- **B-det is ahead at equal parameters.** bdet-m5 (1.3395) beats every B-res run, including
  the labelled-start p3 runs (1.3433 ± 0.0014), at two thirds of the training FLOPs per byte.
  Only B-res with the true motif ends throughout (1.3200, 1-layer posterior) is better.
- **Gates:**
  - G0 holds from a labelled start (motif F1 0.92 with p3).
  - G1 is further away than it looked. At matched parameters, B-det beats even the
    labelled-start B-res. From scratch, B-res learns either no boundaries or a side channel.

### Boundary lookahead 0, and B-det at matched FLOPs (Colab, T4)

These runs used Google Colab on a Tesla T4 (sm_75). It runs strict f32, without TF32 tensor
cores ([colab/README.md](colab/README.md)), at 70–150 kB/s against 10–25 kB/s on the
throttled laptop. The B-det reference reproduces on it: colab-bdet-r4 reaches 1.3408, and
bdet-r4 reached 1.3428 locally with TF32.

| Run | setup | val −ELBO | D / R_M / R_z | bytes/seg | motif F1 (chance) |
|---|---|---|---|---|---|
| m4sf-res-la0 | 1-layer posterior, κ = 0, from scratch | 1.3847 | 1.384 / 0.000 / 0.000 | 2.37 (q < ½ everywhere) | 0.098 (0.098) |
| m4p3-res-la0 | p3, κ = 0, from scratch | 1.3966 | 1.396 / 0.001 / 0.000 | 9.02 | 0.141 (0.143) |
| m4sf-res-orel-la0-p3 | p3, κ = 0, true motif ends 50 %, then learned | 1.3684 | 1.368 / 0.000 / 0.000 | 3.72 | 0.595 (0.247) |
| **bdet-m5-4500** | B-det, 5 main layers, 4500 steps | **1.3315** | — | — | — |

bdet-m5-4500 has the parameters of the p3 HPGM (5.77 M). It also has the same training FLOPs:
19.0 M FLOP/byte × 4500 steps against 28.2 M × 3000.

Reading:

- **Without lookahead the boundaries carry no information.** R_M falls to ≈ 0 in all three
  runs, so q copies the prior hazard.
  - This is expected, not a training failure. At κ = 0, q(m_t) and the prior both condition
    on b_0..b_t. The bound-optimal q is then the prior's own conditional, and R_M = 0.
  - From scratch, the 1-layer run lands in the same uninformative random segmentation as
    m4sf-res (1.3848). The p3 run nearly stops placing ends (9 bytes/segment, 29 % forced).
  - Released from the true ends, the segments stay roughly motif-like: F1 0.595, the same as
    the κ = 1 release, carried by the hazard that learned them during the oracle phase. But
    the bound degrades from 1.337 (end of the oracle phase) to 1.368.
- **The boundary dilemma.**
  - Informative boundaries (R_M > 0) need lookahead.
  - With lookahead and enough posterior capacity, the boundaries become a side channel to the
    decoder (R_M 0.48–0.63 at κ = 1 and 8 with p3).
  - Across all runs, the bound never prefers the source's segmentation from scratch. This is
    Proposition 2 in its sharpest form.
- **B-det at matched compute.** With equal parameters and equal training FLOPs, B-det
  (1.3315) is:
  - 0.012 better than B-res with a labelled start (p3, κ = 8: 1.3433 ± 0.0014);
  - 0.033 better than the best B-res from scratch (1.3648).
  - Only B-res with the true motif ends throughout (1.3200) beats it, and those ends are not
    available without labels.
- **The latents z stay unused in every B-res run** (R_z < 0.01). The decoder predicts from
  the bytes and the segment structure alone. In this setup the stochastic latents contribute
  nothing to the bound.

### G1 decision point

G1 asks that R̄₁ > 0 robustly and that B-res ≥ B-det at equal compute. It is **not met**:

- R_M > 0 only as a side channel or from a labelled start;
- R_z ≈ 0 throughout;
- B-det is better at equal parameters and FLOPs.

All this comes from about 50 M4 runs, at 3000 steps on `ambiguous`, mostly with a single seed.
The release runs had 3 seeds, with a seed-to-seed sd of about 0.0015.

Plan v0.2 prescribes the fallback for this case: *"stochastic latents do not pay; fall back to
Architecture A/C on top of B-det"*.

- **A:** byte output, with multiscale latent prediction as an auxiliary loss.
- **C:** independent predictive heads per level.

Before falling back, the remaining open question is whether the result depends on scale. All
runs are 3000-step, 4–6 M-parameter models on one synthetic source. Options:

1. **Accept G1 as failed and move to the fallback** (recommended). The mechanism is
   understood (boundary dilemma, Proposition 2), and the comparisons are at matched compute.
   - M4 then ends as a documented negative result for Architecture B at this scale.
   - Its tools carry over to A/C on top of B-det: oracle segmentations, the entropy ends,
     `segments` and the lag oracles.
2. **One scale check first.** Rerun the key comparison with 12,000 steps on Colab: B-det-m5
   against B-res p3 with κ = 8 and a labelled start. This shows whether the 0.012 gap closes
   with training.

### Scale check: 12,000 steps (Colab, T4)

This is the check of option 2 above. The B-res runs train for 12,000 steps instead of 3000.
B-det gets the same training FLOPs: 18,000 steps, because a B-det step costs 19.2 M FLOP per
byte against 27.7 M for the p3 HPGM. Schedule fractions are unchanged, so the release comes at
step 6000. One seed each. At 3000 steps the seed-to-seed sd of the release runs was 0.0015.
The runs see the 32 MB of training data 6–9 times. Train and val BPB stay within 0.01 of each
other, so there is no clear overfitting.

| Run | setup | steps | train FLOP (rel.) | val BPB / −ELBO | D / R_M / R_z | motif F1 |
|---|---|---|---|---|---|---|
| bdet-m5-18k | B-det, 5 main layers (5.77 M params) | 18,000 | 1.00 | **1.3104** | — | — |
| m4sf-res-orel-la8-p3-12k | B-res p3, κ = 8, true motif ends 50 %, then learned | 12,000 | 0.96 | 1.3143 | 1.191 / 0.124 / 0.000 | 0.936 |
| m4-res-oracle2-12k | B-res, 1-layer posterior, true motif ends throughout | 12,000 | 0.63 | **1.3063** | 1.086 / 0.132 / 0.088 | (true ends) |

The same runs at 3000 steps: bdet-m5-4500 1.3315, the p3 release 1.3433 ± 0.0014 over 3
seeds, and m4-res-oracle2 1.3200.

The val bound of the p3 release run:

| step | 3000 | 4500 | 6000 (release) | 7500 | 9000 | 10,500 | 12,000 |
|---|---|---|---|---|---|---|---|
| val −ELBO | 1.3600 | 1.3212 | 1.3145 | 1.3316 | 1.3241 | 1.3169 | 1.3143 |

Reading:

- **The gap to B-det shrinks with training but does not close.**
  - B-res with a labelled start is 0.004 behind B-det at equal compute. At 3000 steps it was
    0.012 behind.
  - With one seed per run, 0.004 is about 2.5 seed-to-seed sds, so it is probably real but
    small.
  - The released run ends exactly where its oracle phase ended (1.3145 at step 6000). The
    whole second half only recovers the cost of the release (+0.017).
- **With the true segments, B-res beats B-det.**
  - m4-res-oracle2-12k reaches 1.3063, 0.004 better than B-det, with 63 % of B-det's training
    FLOPs and fewer parameters (4.20 M against 5.77 M).
  - It is the only B-res run in which the latents are used: R_z 0.087 bits/byte, and R_z
    stays at that level from step 7500 to the end.
- **The posterior keeps the segmentation after the release.** Motif F1 is 0.936, close to the
  lag-8 oracle (0.967). But q is not a point mass, so the sampled boundaries cost D. The
  latents are dead again (R_z < 0.0001).
- **G1 at this scale:**
  - Not met without labels: B-res is 0.004 behind B-det at equal compute, and R_z ≈ 0.
  - Met with the true segments: B-res is better at less compute, and R_z > 0.
  - So the hierarchy pays off. What fails is learning the segmentation without labels, and
    keeping a sharp q after a labelled start.

### Option 2: unsupervised lexicon segmentation (Colab, T4)

After the scale check, M4 continues with a fixed, limited effort on learning the segmentation
without labels. The runs so far show that the bound strongly prefers the true segmentation
(1.3200 against 1.365 for the best side channel). But approximate segmentations are much
worse: the entropy ends (F1 0.74, 30 % false ends) give 1.545 when held fixed. So the good
optimum is narrow, and gradient training of q does not reach it.

**Lexicon segmenter** ([tools/lexseg.py](tools/lexseg.py), Python prototype, no labels):
- A unigram language model over substrings of up to 8 bytes, trained with variational-Bayes EM
  (sparse Dirichlet prior, α = 10⁻⁴) on 512 training documents, then Viterbi decoding.
- It converges after about 25 iterations, at a lexicon of about 2400 strings.
- Val motif F1 0.827 (P 0.927, R 0.746); train 0.825.
- Its errors are mostly missing ends: adjacent motifs, often a repeated one (`dbbdbb`), merge
  into one lexicon entry. A copy-previous-unit transition does not change this (F1 0.829; the
  learned copy probability stays at 0.03).

**`ahlm-bench ends --run NAME --out OUT`** writes an HPGM run's thresholded posterior ends for
train and val to `runs/OUT/{train,val}.ends`, for self-training with `--ends-from OUT`.

| Run | boundaries | steps | val −ELBO | D / R_M / R_z | bytes/seg | motif F1 (chance) |
|---|---|---|---|---|---|---|
| m4lex-res-fixed | lexicon ends, fixed | 3000 | 1.3682 | 1.145 / 0.199 / 0.024 | 5.44 | (0.827) |
| m4lex-res-rel-la8-p3 | lexicon ends 50 %, then learned (p3, κ = 8) | 3000 | **1.3537** | 1.211 / 0.143 / 0.000 | 5.06 | **0.887** (0.214) |
| m4lex-res-fixed-12k | lexicon ends, fixed | 12,000 | 1.3434 | 0.954 / 0.186 / 0.203 | 5.44 | (0.827) |

References:

| setup | 3000 steps | 12,000 steps |
|---|---|---|
| true ends, fixed | 1.3200 | 1.3063 |
| true ends 50 %, then learned (p3, κ = 8) | 1.3433 | 1.3143 |
| entropy ends, fixed | 1.5453 | — |
| best B-res from scratch | 1.3648 | — |
| B-det at the FLOPs of the p3 HPGM | 1.3315 | 1.3104 |

Reading:

- **The lexicon segmentation is the first unsupervised one that B-res can use.**
  - Held fixed, it gives 1.368, against 1.545 for the entropy ends. It is still 0.048 worse
    than the true ends: missing ends leave segments too long (5.4 bytes against 4.4).
  - At 12,000 steps the latents carry 0.20 bits/byte, more than with the true ends (0.09).
    The merged segments leave more for z. The bound (1.343) is 0.037 worse than with the true
    ends and 0.033 worse than B-det.
- **Released, the posterior improves on the lexicon.**
  - q's thresholded ends reach motif F1 0.887 (P 0.946, R 0.836), above the lexicon's 0.827.
    Recall rises: q splits merged motifs.
  - The bound, 1.3537, is the best B-res without labels so far. It is 0.010 behind the
    true-ends start (1.3433) and 0.022 behind B-det at the same FLOPs (1.3315).
- **Next: self-training.** q's ends are better than the ends it started from, so iterate:
  1. write q's ends (`ends`);
  2. warm-start a new run from them, then release;
  3. repeat.

  Round 2 (on Colab) runs two such iterations, plus the lexicon start at 12,000 steps for the
  G1 comparison.

### Option 2, round 2: self-training (Colab, T4)

Each round writes the previous run's thresholded posterior ends (`ends`). A fresh model is then
warm-started from them: 50 % with these ends fixed, then released (p3, κ = 8, 3000 steps). No
labels are used at any point.

| Run | start segmentation (val motif F1) | val −ELBO | D / R_M / R_z | q's motif F1 after the release |
|---|---|---|---|---|
| m4lex-res-rel-la8-p3 | lexicon (0.827) | 1.3537 | 1.211 / 0.143 / 0.000 | 0.887 |
| m4self1-res-rel-la8-p3 | ends of the run above (0.887) | 1.3494 | 1.200 / 0.149 / 0.000 | 0.896 |
| m4self2-res-rel-la8-p3 | ends of the run above (0.896) | 1.3484 | 1.199 / 0.149 / 0.000 | 0.903 |
| *m4sf-res-orel-la8-p3* | *true ends (1.0), labels* | *1.3433 ± 0.0014* | | *0.92–0.93* |

The lexicon start at 12,000 steps:

| Run | val −ELBO | D / R_M / R_z | motif F1 |
|---|---|---|---|
| m4lex-res-rel-la8-p3-12k | 1.3204 | 1.193 / 0.127 / 0.000 | 0.923 |
| *true-ends start, 12k (labels)* | *1.3143* | *1.191 / 0.124 / 0.000* | *0.936* |
| *B-det, equal FLOPs (18k steps)* | *1.3104* | | |

Reading:

- **Self-training converges.** The F1 of the posterior ends goes 0.827 → 0.887 → 0.896 →
  0.903, and the bound goes 1.3537 → 1.3494 → 1.3484. The steps shrink each round.
  - At 3000 steps, the unsupervised start is 0.005 behind the true-ends start, about three
    seed standard deviations.
  - At 12,000 steps, the lexicon start alone (without self-training) reaches F1 0.923 and is
    0.006 behind.
- **Without labels, B-res is now 0.010 behind B-det at equal compute** (1.3204 against
  1.3104). Before option 2, the best unsupervised B-res was 0.033 behind (1.3648 against
  1.3315 at 3000 steps).
- **The remaining gap is now mostly the release, not the segmentation.**
  - Even from the true ends, the released B-res is 0.004 behind B-det.
  - With the true ends fixed throughout, it is 0.004 ahead, and its latents are used (R_z
    0.087).
  - Note: in `m4sf-res-orel-la8-p3-12k` and `m4lex-res-rel-la8-p3-12k`, `R_z` had already collapsed
    to ~0.0003 *before* the step-6000 boundary release because `--kl-warmup 0.25` ended at step 3000
    (whereas `m4-res-oracle2-12k` used `--kl-warmup 0.5`). Furthermore, 1-sample ELBO overstates
    the true marginal code length: on 32 val docs, `iwae --samples 1,16,64` lowers
    `m4sf-res-orel-la8-p3-12k` from 1.3163 to **1.3091** (already ahead of `bdet-m5-18k`'s 1.3122
    on the same 32 docs, at 31% fewer inference FLOPs) and `m4lex-res-rel-la8-p3-12k` from 1.3222
    to **1.3147**.
- **Round 3 (last) tests this configuration without labels.** The self-trained segmentation
  (the ends of m4self2, val F1 ≈ 0.90) is held fixed as a point mass, at 3000 and 12,000 steps.
  - For reference: the lexicon ends held fixed (F1 0.83) gave 1.3434 at 12k.
  - Stop criterion for option 2: if the fixed self-trained ends do not beat B-det at 12k
    (1.3104), close option 2 and take the v0.2 fallback.

### Option 2, round 3: self-trained ends held fixed; option 2 closed (Colab, T4)

The ends of m4self2-res-rel-la8-p3 (`ends --out self3`) are held fixed as a point mass
throughout, with the same B-res setup as the lexicon and true-ends fixed runs (1-layer posterior,
κ = 1, no release). Val motif F1 of these ends: 0.903 (P 0.940, R 0.868), 4.75 bytes per segment.

| boundaries, fixed | motif F1 | bytes/seg | 3000 steps | 12,000 steps | D / R_M / R_z at 12k | D + R_z at 12k |
|---|---|---|---|---|---|---|
| lexicon (m4lex-res-fixed) | 0.827 | 5.44 | 1.3682 | 1.3434 | 0.954 / 0.186 / 0.203 | 1.158 |
| self-trained (m4self3-res-fixed) | 0.903 | 4.75 | 1.3727 | 1.3550 | 1.164 / 0.190 / 0.001 | 1.165 |
| *true motif ends (m4-res-oracle2), labels* | *1.0* | *4.38* | *1.3200* | *1.3063* | *1.086 / 0.132 / 0.088* | *1.174* |
| *B-det at equal FLOPs* | | | *1.3315* | *1.3104* | | |

Reading:

- **The stop criterion is met: option 2 is closed.** The self-trained ends give 1.3550 at 12k,
  0.045 behind B-det. They are even worse than the lexicon ends they descend from, although
  their F1 is higher.
- **The whole deficit is the boundary rate R_M, not the content.**
  - Given the segmentation, the content costs about the same for all three (D + R_z 1.158 /
    1.165 / 1.174). The unsupervised ones are even slightly cheaper.
  - But their boundaries cost 0.19 bits/byte under the causal prior hazard, against 0.13 for
    the true ends.
  - The true motif ends are what the source generates, so they are predictable from the past.
    The lexicon (Viterbi over the whole document) and q (lookahead κ = 8) place their ends
    using future bytes, and the causal prior cannot predict those ends.
- **Motif F1 against the truth is therefore the wrong target for the segmenter.** What the
  bound needs is a segmentation that is good for the content *and* cheap under a causal prior.
  Optimising exactly this is what training q does. Done jointly, it falls into the boundary
  dilemma (side channel with lookahead, R_M → 0 without; Proposition 2).
- **Original M4 numbers without labels:** the best B-res was the lexicon start, released, at 12k:
  1.3204, 0.010 behind B-det (1.3104) at equal compute. Its latents were unused (R_z ≈ 0).
  - With labels, B-res won: true ends held fixed gave 1.3063 at 63 % of B-det's FLOPs.
  - On those numbers, M4 moved to the fallback (Architecture A/C below), before the December 2026
    audit and revisit.

### M4 Gate G1 revisit: SF reward fix, causal pooling, matched capacity, and tight bounds

Auditing the M4 implementation and evaluation protocol revealed three issues in the original G1
verdict:

1. **Score-function boundary reward bug (`hpgm_train_cost`):** the SF boundary reward accumulated
   unweighted `D + R_M + R_z` instead of the actual training objective (including `beta_m`,
   `beta_z`, `free_bits`, and `rate_mu`), biasing the boundary gradient whenever schedules or rate
   penalties were active. Fixed in `src/model/kernels.cu` / `src/model/hpgm.zig` and verified by
   exact-enumeration unbiasedness tests (`src/model/ops.zig`).
2. **Missing v0.2 causal segment pooling:** added `--pool-main` (v0.2 §2.5 causal segment-pooled
   encoder summary into the main network) and `--pool-z` (v0.2 Eq. 7 & §3.2 segment-pooled `q(z)`
   with unbiased sampled boundary log-ratio `−lwb` and segment-inclusive SF reward), checked by
   f64 finite differences, GPU-vs-CPU reference tests, and exact enumeration.
3. **Evaluation and capacity mismatches:** original M4 compared a 1-sample ELBO of a 2-main-layer
   HPGM (3.39 M generative params, 4.40 MFLOP/B inference) against the exact likelihood of a
   5-main-layer B-det (5.77 M params, 6.41 MFLOP/B), without running Gate G1's IWAE bound,
   latent-ablation probe (`probe`), or unconditional prior generation (`generate`).

**1. Existing 12k/18k `ambiguous` checkpoints under IWAE (K = 64, first 32 val docs, L = 4096),
`probe` (64 val docs), and unconditional `generate` (16 × 512 B, exact HSMM score; true H₈ =
11.753):**

| run | gen params | inf MFLOP/B | ELBO (K = 1) | IWAE (K = 64) | R_z | Δ₁ᶻ (prior samp / mean) | gen score | gen H₈ |
|---|---|---|---|---|---|---|---|---|
| `e1-w256-long` (flat W = 256) | 3.28 M | 6.69 | 1.2953 | — (exact) | — | — | 1.3106 | — |
| `bdet-m5-18k` (B-det, `main = 5`) | 5.77 M | 6.41 | 1.31224 | — (exact) | — | — | 1.3327 | 11.661 |
| `m4-res-oracle2-12k` (true ends fixed) | 3.39 M | 4.40 | 1.3063 | — | 0.0883 | +0.2255 / +0.1144 | **1.3061** | 11.709 |
| `m4sf-res-orel-la8-p3-12k` (oracle rel.) | 3.39 M | 4.40 | 1.31628 | **1.30909** | 0.0000 | +0.0001 / +0.0000 | 1.3490 | — |
| `m4lex-res-rel-la8-p3-12k` (lex rel., unsup) | 3.39 M | 4.40 | 1.32218 | 1.31469 | 0.0002 | +0.0005 / +0.0003 | **1.3290** | — |

The IWAE K = 64 tightness gain over the 1-sample ELBO is −0.0072 to −0.0075 bits/byte. With fixed
true ends (`m4-res-oracle2-12k`), `z_j` is genuinely used (`Δ₁ᶻ = +0.2255`) and unconditional
generation from the prior alone beats both B-det and flat W = 256 without under-dispersion.

**2. New 100 % unsupervised Gate G1 revisit runs on `ambiguous`** (Colab T4, 12,000 steps, fixed
SF reward, `--pool-main`, `--ends-from lex-u512`, `--oracle-until 0.5`, `--sf-horizon 16`,
`--lookahead 8 --post-layers 3`; IWAE K = 64 on first 64 val docs where `bdet-m5-18k` exact BPB =
**1.31394**; `generate` 32 × 512 B):

| run (`colab/jobs-g1-revisit.sh`) | gen params | inf MFLOP/B | val ELBO (256 docs) | near_gap | IWAE K = 64 (64 docs) | motif F1 | R_z | gen score |
|---|---|---|---|---|---|---|---|---|
| `bdet-m5-18k` *(exact control)* | 5.77 M | 6.41 | 1.3104 | 0.0427 | 1.31394 *(exact)* | 0.21 | — | 1.3327 |
| `g1-lex-fix-12k-s1..3` (`main = 2`, 3 seeds) | 3.39 M | 4.37 | 1.3216 ± 0.0001 | 0.0440 ± 0.0016 | 1.3182 ± 0.0003 | **0.9216 ± 0.0010** | 0.0002 | 1.357 ± 0.007 |
| **`g1-lex-m5-12k-s1..3` (`main = 5`, 3 seeds)** | 5.77 M | **5.74 (−10.5 %)** | 1.3166 ± 0.0005 | **0.0386 ± 0.0017** | **1.31312 ± 0.00025** | **0.9209 ± 0.0010** | 0.0002 | 1.342 ± 0.006 |
| `g1-lex-m5-poolz-12k` (`main = 5`, `--pool-z`) | 5.77 M | 5.74 | 1.3191 | 0.0409 | 1.31551 | 0.9139 | 0.0002 | 1.3724 |

Reading:

- **Unsupervised B-res beats B-det at lower inference FLOPs.** Every seed of `g1-lex-m5-12k`
  (`1.31287 / 1.31311 / 1.31337`) beats `bdet-m5-18k` (`1.31394`) on the same 64 validation
  documents (>3 seed standard deviations) at 10.5 % lower inference FLOPs, beats B-det on
  `near_gap` (`0.0386 ± 0.0017` vs `0.0427`) even on the 1-sample ELBO, and preserves **0.921**
  unsupervised motif F1 after release.
- **`--pool-z` does not help on `ambiguous`.** Including the sampled boundary log-ratio `−lwb`
  raises variance slightly (`1.31551` IWAE, motif F1 `0.9139`) without lifting `R_z`.
- **Continuous latents `z_j` still collapse after release (`R_z ≈ 0.0002`, `Δ₁ᶻ ≤ 0.0004`).**
  With `--pool-main` and `dec_bytes = true`, the deterministic encoder–main–decoder path already
  carries short 4–5 byte `ambiguous` motifs losslessly once `free_bits` hits 0 at step 6000; all
  of HPGM's stochastic gain here comes from discrete boundaries `m`. Testing `d16-hpgm` on 16 KiB
  `doclex16` will test whether longer-range, per-document-lexicon content engages `z_j` as well.


### Fallback: Architecture A on top of B-det and of the flat model

Plan v0.2 defines the fallback only in one table row each:

- **A:** byte output, multiscale internal prediction. Latent predictions are auxiliary; only the
  byte head generates.
- **C:** independent predictive heads. Each level predicts its own future latent; a separate
  byte head. Marked in the plan as a diagnostic tool and ablation.

This section makes both concrete for B-det, which has one chunk level.

**Baselines, and what A has to show.**

| model | steps | train FLOP | val BPB |
|---|---|---|---|
| flat W = 256 (e1-w256-long, 3 seeds) | 12,000 | 3.9e15 | 1.2953 ± 0.0004 |
| B-det, 5 main layers (bdet-m5-18k) | 18,000 | 5.7e15 | 1.3104 |
| B-det, 5 main layers (bdet-m5, local, TF32) | 3000 | 0.9e15 | 1.3395 |

B-det itself is off the compute/quality front: the flat model with a 256-byte window is 0.015
better with 30 % less compute. The two models cost about the same per byte (19–20 MFLOP
training), so equal steps are close to equal FLOPs. A is therefore judged on two questions:

1. **Q1 (gate):** does the auxiliary prediction make B-det better? Compare A against B-det with
   the same configuration and steps. The heads cost about 1 % of the training FLOPs and nothing at
   inference.
2. **Q2 (reported):** does it bring B-det to the flat front? Compare against flat W = 256 at
   equal FLOPs.

**Model A.**

- **Prediction:** the main network's output ẑ_j for chunk j, before smoothing, passes through
  one linear head W_k (d × d) per horizon k.
- **Target:** x_{j+k}, the main network's input for chunk j + k. That is the encoder state at
  the chunk's first byte, with the gradient stopped.
- **Horizons:** k ∈ {1, 2, 4} by default.
  - x_{j+1} summarises the bytes of chunk j (encoder window 31), which the byte loss already
    asks ẑ_j to predict. So k = 1 mostly duplicates the byte loss.
  - k ≥ 2 asks ẑ_j about content the byte loss never asks it about.
- **Loss:** L_aux = mean over horizons k of the mean, over all chunk pairs (j, j + k) inside a
  sequence, of 1 − cos(W_k ẑ_j, sg(x_{j+k})).
- **Total:** cross-entropy + w · ratio loss + λ · L_aux. λ is swept.
- **Why a cosine with a stopped target:** the auxiliary loss cannot move the target, so it cannot
  collapse the representations. The cosine is scale-free.
  - To read the numbers, the cosine of the best constant prediction (the mean target direction)
    is reported alongside.
  - If that baseline is already high, the targets share a common direction, and the fallback is a
    contrastive loss (InfoNCE over the chunks of the batch).
- **Gradient path:** the auxiliary gradient flows into the main network, and through the chunk
  inputs into the encoder. It reaches the router only indirectly.
- **Causality:** ẑ_j depends only on chunks ≤ j. Future chunks appear only as loss targets, so
  generation is unchanged and the heads are dropped.

**A on the flat model.** Since the flat model is the stronger baseline, A is tested on it too,
with the same loss.

- The rows are fixed patches of 4 bytes (B-det's mean chunk length): row j starts at byte 4j.
- ẑ_j is the top-layer state at the patch's first byte.
- The target x_j is the state after layer 1 at that byte. That matches B-det's 1-layer encoder.
- Horizons k ∈ {1, 2, 4} patches correspond to 4, 8 and 16 bytes ahead.
- The context limit is unchanged, because ẑ_j only sees what the byte head at that position sees.

**C (diagnostic):** the same heads, trained as probes with the gradient into ẑ stopped.

- The heads are left out of the clipping norm, so the model trains exactly as without them.
  - Training is not bitwise deterministic: two identical runs differ after about 50 steps, at
    the fourth decimal.
  - A probe run matches the plain run to the same level (tested on the flat model, 60 steps).
- The probes measure how much the chunk or patch states know about the rows 1, 2 and 4 ahead.

**Metrics:**

- val BPB;
- val cosine per horizon, with its constant-prediction baseline;
- chunk motif F1 (`chunks`, B-det);
- FLOPs (the heads add about 0.19 MFLOP per byte to training, about 1 %).

**Runs** (Colab T4, 3000 steps, seed 1, warm-up 150 as in the baselines), for each of B-det
(5 main layers) and flat W = 256:

1. the baseline on the T4;
2. C probes on it;
3. A with λ ∈ {0.1, 0.3, 1}, horizons {1, 2, 4};
4. A with λ = 0.3 and horizon {1} only: does the long horizon matter?

Then, for an arm that improves: the best A and its baseline with seeds 2 and 3, and if the
gate is met, 12,000 steps.

**Gate (fixed before the runs).**

- A pays on a model if, over 3 seeds at 3000 steps, its val BPB is at least 0.003 (about 2 seed
  standard deviations) better than the same model without heads, and the gain holds at 12,000
  steps.
- Q2 compares the best B-det variant with the best flat variant at equal FLOPs.
- If A pays on neither model, then on this source and at this scale neither latent generation
  nor auxiliary latent prediction helps. M4 then closes with that negative result, and the
  next decision is about the benchmark and scale (M8), not about another architecture variant.

**Implementation** ([src/model/auxpred.zig](src/model/auxpred.zig)):

- `AuxConfig` in `BdetConfig` and in the flat `Config`. The heads W_k are appended after all
  model tensors, so the initialisation of the model itself is unchanged. They have no weight
  decay, since the cosine is scale-invariant.
- Kernel `aux_cos`: one warp per row, which gives the loss and dP in place. Then GEMMs for dW_k
  and, unless probing, dẑ.
  - B-det works on the packed [B, Tc, d] chunk tensor.
  - The flat model gathers the patch rows (`gather_rows`) and scatters dẑ back.
- `aux_nsum` sums the normalised targets for the constant baseline, which is
  |mean of the normalised targets|.
- f64 references in `ref.zig` and `ref_bdet.zig`:
  - Finite-difference tests hold the stop-gradient targets fixed.
  - GPU-against-CPU tests for A and C on both models.
- `train`:
  - flags `--aux-horizons 1,2,4`, `--aux-weight X`, `--aux-probe`, `--aux-stride S` (flat);
  - `aux_loss` (the mean 1 − cos) in the log and CSV;
  - `aux_val_cos` and `aux_val_cos_const` in the summary, together with the head FLOPs.
- `chunks`, `entropy` and `eval` reload runs with heads.

### Architecture A and C, round 1 (Colab, T4)

3000 steps, seed 1, warm-up 150. A uses horizons {1, 2, 4} unless noted. The baselines reproduce
the local runs: B-det 1.3394 (local 1.3395), flat 1.3137 (local 1.3138).

The probe runs train exactly like the baseline, only not bitwise reproducibly. Their difference
to the baseline therefore measures the run-to-run noise at a fixed seed: 0.0018 for B-det (its
discrete chunk boundaries amplify small differences) and 0.0003 for flat.

| Run | val BPB | Δ to baseline | val cos k = 1 / 2 / 4 | const | motif F1 (chance) |
|---|---|---|---|---|---|
| a-bdet (B-det, 5 main layers) | 1.3394 | — | — | — | 0.136 (0.242) |
| a-bdet-probe (C) | 1.3412 | +0.0018 (noise) | 0.457 / 0.392 / 0.380 | 0.374 | 0.233 (0.240) |
| a-bdet-w0.1 | 1.3403 | +0.0009 | 0.525 / 0.456 / 0.437 | 0.424 | 0.156 (0.243) |
| a-bdet-w0.3 | 1.3413 | +0.0019 | 0.528 / 0.442 / 0.423 | 0.413 | 0.167 (0.242) |
| a-bdet-w1 | 1.3551 | +0.0157 | 0.559 / 0.479 / 0.462 | 0.453 | 0.130 (0.241) |
| a-bdet-w0.3-k1 (k = 1 only) | 1.3541 | +0.0147 | 0.536 | 0.438 | 0.262 (0.236) |
| a-flat (W = 256) | 1.3137 | — | — | — | — |
| a-flat-probe (C) | 1.3134 | −0.0003 (noise) | 0.614 / 0.577 / 0.569 | 0.566 | — |
| a-flat-w0.1 | 1.3122 | −0.0015 | 0.612 / 0.567 / 0.559 | 0.556 | — |
| a-flat-w0.3 | 1.3120 | −0.0017 | 0.598 / 0.544 / 0.532 | 0.529 | — |
| a-flat-w1 | 1.3161 | +0.0024 | 0.627 / 0.577 / 0.569 | 0.574 | — |
| a-flat-w0.3-k1 (k = 1 only) | 1.3115 | **−0.0022** | 0.607 | 0.527 | — |

Training FLOPs per byte: B-det 18.9 (with heads 19.3–19.5), flat 20.1 (with heads 20.2–20.4).

Reading:

- **A does not help B-det.** With weights 0.1 and 0.3 the result is within the noise. With weight
  1, or with all of the weight on k = 1, it is 0.015 worse. The chunk boundaries stay at chance
  against the motifs.
- **On the flat model, A gives a small gain at moderate weight.**
  - The gain is 0.0015–0.0022 for weights 0.1–0.3, the largest with k = 1 only. That is 5–7
    times the fixed-seed noise, but below the gate's 0.003, and it is one seed.
  - Selecting the best of 4 variants on one seed also favours a lucky draw.
- **There is little to predict beyond the next row.** The probes, and A as well, beat the
  constant baseline clearly only at k = 1:
  - B-det probe: +0.083 at k = 1, +0.018 at k = 2, +0.006 at k = 4;
  - flat probe: +0.048, +0.011 and +0.003.

  This matches the source. Beyond the next motif, its content depends on the past only through
  the regime, so there is almost nothing for a longer horizon to learn. The auxiliary loss mostly
  asks for the next chunk, and the byte loss already asks for that.
- **Q2:** B-det stays 0.026 behind the flat model at about equal FLOPs (1.3394 against 1.3115–1.3137).
- **Round 2:** seeds 2 and 3 for a-flat, a-flat-w0.3-k1 and a-flat-w0.3, for the gate (see
  below). The B-det arm is closed: no variant is outside the noise in the good direction.

### Architecture A, round 2: seeds (Colab, T4); gate not met, M4 closed

Flat W = 256, 3000 steps, seeds 1–3. Paired differences are against the baseline with the same
seed.

| Config | seed 1 | seed 2 | seed 3 | mean ± sd | paired Δ, mean ± sd |
|---|---|---|---|---|---|
| a-flat (baseline) | 1.3137 | 1.3130 | 1.3125 | 1.3131 ± 0.0007 | — |
| a-flat-w0.3-k1 (k = 1) | 1.3115 | 1.3104 | 1.3111 | 1.3110 ± 0.0006 | **−0.0021 ± 0.0006** |
| a-flat-w0.3 (k = 1, 2, 4) | 1.3120 | 1.3108 | 1.3108 | 1.3112 ± 0.0007 | −0.0018 ± 0.0003 |

Reading:

- **The gain is real, but small.**
  - All six paired differences are negative (−0.0014 to −0.0026).
  - The heads cost about 1 % more training FLOPs. On the flat front that would buy about
    0.0002, so the gain is not a compute artefact.
  - It is about 6 % of the remaining gap to the exact BPB(256) (0.036).
- **The gate is not met.** The preregistered threshold was 0.003. The best variant reaches
  0.0021; the long horizons add nothing over k = 1.
- **Conclusion of M4 (gates G0/G1 and the v0.2 fallback):** on this source and at this scale, no
  form of hierarchy tested pays.
  - **Latent generation (B-res):** beats B-det only with labelled segment ends.
  - **Learned deterministic chunking (B-det):** 0.026 behind the flat model at equal FLOPs.
  - **Auxiliary latent prediction (A):** no gain on B-det, and 0.002 on the flat model.
  - The probes (C) show why there is little for a hierarchy to carry. Beyond the next chunk, the
    states' predictive content is close to that of a constant: the source's structure beyond
    the next motif is mostly the regime, which a 256-byte flat model already tracks.
- The next decision concerns the benchmark and scale (M8), not another architecture variant.

## Persistent learning: the WorldStream benchmark (N2)

Plan: [ahlm_persistent_learning_v0.1.html](docs/planning/ahlm_persistent_learning_v0.1.html).
That plan studies one-shot and continual learning in the flat byte model against exact references.
This section covers its benchmark (milestone N2, experiment L0): the generator, the exact scoring,
the verification and the known answers, the in-context reference (L1, gate G4, restated below)
and the online-learning driver (L2/L3).

The N1 specification review has not taken place, so the parameters below are proposals. Where they
differ from the plan, the reason is given.

### Design (as built)

- **Base source:** a `doc_lexicon` preset (`doclex`: 48 motif ids, 4 regimes, 10 syllables, 5 %
  noise). Syllables, regimes, Zipf lexicons over motif ids, durations and noise are global, as in
  `doclex`.
- **World:** a motif pool drawn by the doclex construction from the world's own random stream.
  - Motif ids `[0, n_shared)` keep the base source's spelling in every world. This is the stable
    knowledge, and the weights can learn it.
  - The other ids get world-specific spellings. `--shared ρ` sets n_shared = round(ρ M).
- **Introduction document:** tag, then a header spelling out the whole pool (the doclex
  serialisation, shared motifs included), then a body generated with the pool.
- **Later document:** tag, then a body. No header.
- **Tag:** `#`, six decimal digits, `\n` (8 bytes).
  - Tags are a bijection of the global world number, so they are distinct for every world of a
    package (train, val, test, stream and control worlds come from disjoint ranges).
  - Tags are not scored: their exact code length is stored as 0, and they have their own class.
- **Document length 2048 bytes** (plan: 4 KiB). With this length, a window [introduction, later
  document] is 4 KiB long. The header-to-use distances then stay at most ~3.5 KiB, the range where
  the in-context lookup emerged on `doclex` (plan, Section 1).

**Exact reference p\*** (plan, Section 3.2). p\* knows the generative process and the pools of the
introductions it has read.

- **Header bytes** are coded conditionally on the shared spellings: shared motifs cost 0 bits, and
  a deviation from a shared spelling has probability 0 (`doclex.parseHeaderShared`).
- **A body** is scored by the forward algorithm with its world's pool. For a later document, that
  is the pool p\* parsed from the world's introduction, earlier in the window or stream.
- **A control (never-introduced) world** is scored with its own pool: the control's own
  introduction, which the model never sees.
- All Δ = model − p\* therefore share one reference, so η (see the online driver) needs no other
  oracle.

**Byte classes** (`<split>.cls`, u8 = class | role << 4):

| class | bytes |
|---|---|
| `tag` | tag bytes (exact code length 0, not scored) |
| `header_known` | header bytes of shared motifs, and the header end (0 bits for p\*) |
| `header_world` | header bytes of world-specific motifs |
| `body_shared` | body bytes of shared motifs |
| `body_first` | body bytes of a world-specific motif's first occurrence in the document body |
| `body_recur` | body bytes of a world-specific motif that occurred earlier in the body |

Roles: `prefix` (first document of a window), `ctx` (test document whose world's introduction is
the window's prefix), `never` (test document of a world not introduced, neither in the window nor
in the stream), `after` (stream probe: world introduced earlier in the stream, not in the
window), `stream_intro`, `stream_later`.

### Window splits (flat model; meta-training and L1)

Each window has two documents: [introduction of world p, later document of world w], 4096 bytes.

- **train** (world set A): independent windows. With probability `--ctx-prob` (0.5), p = w
  (`ctx`); otherwise p is an unrelated world (`never`). The model has to learn to use a header
  only when the tags agree.
- **val, test** (world sets B and C): **paired** windows. Window 2j is ctx and window 2j+1 is
  never, with the *same* test document. Δctx and Δnever are therefore measured on identical bytes
  with identical exact bits.
- Only scored splits get `labels`, `nll` and `cls` files (`--score-train` for train): `train`
  reads only the train bytes, and the labels would be six times their size.
- A window uses two worlds, and a world set has 200,000 (six-digit tags, five sets), so a split
  has at most 100,000 windows.
- The files are train-compatible (`doc_len` in `summary.json` is the window length). `train`
  reads `val.cls` and reports bits per role.class. At every evaluation it also logs Δctx and Δnever
  on the test documents' bodies, total and on `body_first`, and the G4 share. The run summary has
  a `worldstream` block (`delta_ctx`, `delta_never`, `delta_ratio`, per class, `g4_gain_first`,
  `g4_headroom_first`, `g4_share`, `g4_in_context_met`, `g4_ratio_form_met`).

**Gate G4, in-context part, restated** (`ws.G4`). The plan's form, Δctx ≤ ½ Δnever on the test
bodies, does not measure the use of the context alone. The model's general gap to p\* sits in both
terms: in the first meta runs, Δ with the introduction in context was 0.37 on first and on recurring
motif bytes alike, and the ratio stayed at 0.88. The restated gate uses the paired val windows
(same test document in ctx and never, so the exact bits cancel):

- gain = Δnever − Δctx on `body_first` bytes (a world motif's first occurrence in the test body:
  only the introduction tells its spelling);
- headroom = Δnever(`body_first`) − Δctx(`body_recur`): the gain of a model that predicts a first
  occurrence as well as a motif it has already seen in the same document, introduction in context;
- share = gain / headroom.

G4 holds when share ≥ 0.8 and gain ≥ 0.05 bit/byte (an effect large enough for η's denominator).
The thresholds are set here, not in the plan, and are to be confirmed at the N1 review. The general
gap (Δctx on `body_recur`) is reported next to it; closing it is a matter of model size and
training, not of the in-context mechanism.

First meta runs (Colab T4, d = 256, 4 layers, 12k steps of 4 windows, about 1 epoch of 49,152
windows; not converged, Δ still falling):

| package | Δctx / Δnever | ratio (plan form) | `body_first` ctx / never | `body_recur` ctx | gain | share | G4 |
|---|---|---|---|---|---|---|---|
| ws-doclex-s0 | 0.368 / 0.418 | 0.88 | 0.369 / 0.482 | 0.368 | 0.114 | 0.99 | met |
| ws-doclex-s12 | 0.327 / 0.372 | 0.88 | 0.361 / 0.506 | 0.352 | 0.145 | 0.94 | met |
| ws-doclex-s0, 36k steps (v0.2 package, 1.5 epochs of 98,304) | 0.323 / 0.405 | 0.80 | 0.302 / 0.478 | 0.325 | 0.176 | 1.15 | met |
| ws-doclex-s12, 36k steps (v0.2 package) | 0.305 / 0.361 | 0.84 | 0.339 / 0.503 | 0.333 | 0.164 | 0.96 | met |

At 36k steps the val gap to p\* is 0.319 on s0 (12k: 0.364) and 0.299 on s12 (12k: 0.317). On s0
the share exceeds 1: with the introduction in context, first occurrences are now predicted better
than recurrences in the same document. On s12 it stays below 1 (0.96). The headroom reference is
therefore a proxy, not a ceiling. The gain criterion (0.176 and 0.164 ≥ 0.05) carries the gate;
how to normalise the share is a question for the N1 review.

### Evaluation streams (L2 and later)

`--schedule blocked,interleaved,spaced` writes one stream per schedule. All schedules use the same
worlds and the same documents, in a different order.

- **Recurring worlds:** K = 64 worlds with n = 8 documents each, the introduction first.
  - `blocked`: world after world.
  - `interleaved`: a uniform shuffle of all documents (a world's first document is its
    introduction).
  - `spaced`: introductions every s = 4 slots, recurrences after expanding gaps s·2^k. The realised
    gaps of world 0 are 1, 4, 13, 33, 83 and 198 documents; they compress at the end of the stream.
- **Episodic worlds:** E = 32 worlds, introduced once each and placed evenly early enough for the
  largest delay. They are probed right before their introduction and after d ∈ {1, 2, 4, 8, 16,
  32, 64} documents.
- **Control worlds:** C = 16, never introduced.
- **Probes:** held-out test documents (4 per world), as windows [prefix, test]:
  - `ctx`: the stream's introduction, byte for byte, then the test document;
  - `after`: the introduction of an unrelated filler world, then the same test document;
  - for controls, `ctx_control` and `never` the same way.
- **Events** (`events_<schedule>.csv`): evaluate after stream document `after_doc` has been
  processed.
  - Checkpoints (16, evenly spaced; `blocked`: the end of every block, for Fj = Δj(T) − Δj(τj))
    evaluate every probe of the worlds introduced so far, plus all control probes.
  - Delay events evaluate the episodic world's probes and the controls' never probes.
  - Pre events (after the document right before an episodic world's introduction) evaluate the
    same set: the baseline for the paired η.
- Package v0.2 (2026-12-03): E = 32, 4 test documents per world, pre events. v0.1 had E = 16, 2
  test documents and no pre events; its probe counts were too small for effects of a few
  thousandths of a bit.
- **Files:** `stream_<s>.{bytes,labels,nll,cls,docs.csv}`, `probe_<s>.{bytes,labels,nll,cls,csv}`,
  `events_<s>.csv`.

### Online-learning driver (`online`, N3: L2 and L3)

[src/model/online.zig](src/model/online.zig) takes a meta-trained flat run (`train` on a
WorldStream package) through one evaluation stream of that package, once, in order:

```sh
./zig-out/bin/ahlm-bench online --run META --schedule blocked --method replay --lr 1e-4 --replay-docs 64 [--out NAME]
```

- **Prequential scoring:** document i is scored in the window [document i−1, document i]
  *before* the learner updates on it. These are the in-stream code lengths. They also give
  plasticity: Δ on a world's k-th document, for worlds introduced early and late in the stream.
- **Methods:**
  - `frozen`: no update, the η = 0 reference.
  - `ogd` (B0): `--steps-per-doc` AdamW steps on the current window. The loss is on document i
    only: the cross-entropy kernel masks negative targets. Constant learning rate (default 1e-4),
    optionally warmed up linearly over the first `--warmup-docs` updates; no weight decay, fresh
    optimiser state.
  - `replay` (B2): as `ogd`, plus `--replay-batch` windows of two documents from a reservoir buffer
    of `--replay-docs` stream documents. Stored bytes = 2048 × capacity.
  - `retrieve` (document retrieval, a cheap form of B6): no update. A buffer keeps
    `--replay-docs` raw stream documents: the last ones (`--retrieve-policy fifo`), or the
    introductions of the most recently used worlds (`intros`: a later document of a stored world
    refreshes it, a new introduction replaces the least recently used one; an introduction is
    recognised by the header after its tag). A document is read with the oldest stored document that
    has the same tag as its prefix: the world's introduction while it is still stored. This
    applies to prequential scoring and to the `after` probes; ctx, never and control probes keep
    their own prefixes. Stored bytes = 2048 × capacity, as for replay. The plan's B6 stores
    activations instead (about 1 KiB per byte at d = 256) and is not built.
- **Training context** (`--train-context`):
  - `previous` (default): the update's window is the prequential window [i−1, i].
  - `same-world`: the window is [the same world's most recent earlier document, i]. An
    introduction is trained alone, as the first half of a window without a prefix. Prequential
    scoring stays on [i−1, i] with a separate forward pass. This mode keeps one document per
    world, which is counted in the stored bytes.
  - `mixed`: per document, `same-world` with probability `--ctx-prob` (0.5), else `previous`. This
    is the meta-training mix of windows with and without the test world's introduction as the
    prefix, so the update should not shift the model's ctx/never balance (see the round-2 result
    below). Stored bytes as `same-world`.
- **Tuning stream** (`--data DIR`): the stream, probes and events come from another package. A
  package generated with another `--data-seed` has other stream, episodic and control worlds.
  Learning rates and steps are tuned there, and the reported runs use the meta run's own package
  (plan, Section 9: tuning on seed set A only).
- **Events:** every probe is scored once before the stream (the meta-trained weights, "start").
  After each event's document, the probes are scored without an update.
  - A checkpoint scores every probe of the worlds introduced so far, plus all control probes.
  - A delay or pre event scores its episodic world's ctx and after probes, plus the controls'
    never probes.
  - Results are cached while the weights do not change, so `frozen` scores every probe once.
- **Metrics** (v0.2, 2026-12-03). Notation: A = Δafter on a world's own test documents, C = Δctx
  on them, N = Δnever of the controls, subscript 0 = the meta-trained weights.
  - **η(d), paired and drift-corrected:** η = [(A_pre − A_d) − (N_pre − N_d)] / (A_0 − C_0).
    "pre" is the episodic world's pre event, right before its introduction. The numerator is the
    world-specific improvement on its own test documents minus the controls' drift over the same
    span. The denominator, the meta-trained in-context benefit on the same documents, is fixed:
    an update that damages the use of the context no longer inflates η. `frozen` gives exactly 0.
  - The v0.1 form, (N − A) / (N − C) at the delay event, is kept as `eta_unpaired`. It compares
    different worlds (episodic vs control) and uses the current, possibly damaged, Δctx: `frozen`
    gives 0.09–0.15 instead of 0.
  - **Recurring worlds:** retention η at τj and at the end (the same form with the meta-trained
    weights as the earlier time), and forgetting Fj = [A_j(end) − A_j(τj)] − [N(end) − N(τj)],
    τj being the first checkpoint after world j's last document (raw F kept as `mean_F_raw`).
    The forgetting share, 1 − η(end) / η(τ), is the part of the retention at τ lost by the end
    (`forgetting_share`; G5 restated, below).
  - **Context:** the change of Δctx of all stream worlds from the start to the end (damage to the
    use of the context) and of the controls' Δnever (drift).
- **Outputs** in `runs/NAME/`:
  - `stream.csv`: prequential model and exact bits per document and body class.
  - `probes.csv`: per event and probe (event −1: the start scores).
  - `summary.json`: η(d) with its terms (gain, drift, benefit_0, ctx_damage) and the unpaired Δs;
    forgetting and retention; context; Δ at the final checkpoint by probe variant and world kind;
    prequential Δ by k for early and late worlds; costs (bytes trained, training, prequential and
    probe FLOPs, stored bytes).

Smoke test (a 300-step, 2-layer meta run that has not yet learned to use headers; not a result):

- **`ogd` on `blocked`:** mean F = 0.012 over 63 worlds (Δafter 0.607 at τ, 0.619 at the end).
- **Cost:** probe evaluation dominates. That is why delay events score only the never probes of
  the controls.
- **Caveat:** η is not meaningful while Δnever − Δctx is near 0, as it is for a model that does not
  use the header.

First Colab round (2026-12-02, package v0.1, meta run `ws0-l1-12k`, metrics v0.1), averaged over
the delays:

| run | Δctx | Δafter | Δnever | after − never | η (v0.1) |
|---|---|---|---|---|---|
| frozen, interleaved | 0.386 | 0.441 | 0.447 | −0.0056 | 0.09 |
| ogd 1e-4, interleaved | 0.408 | 0.418 | 0.427 | −0.008 | 0.43–0.51 |
| ogd 3e-4, interleaved | 0.417 | 0.423 | 0.433 | −0.010 | 0.58–0.63 |
| ogd 1e-4, blocked | 0.378 | 0.452 | 0.455 | −0.003 | 0.04 |
| replay 1e-4, blocked | 0.396 | 0.429 | 0.436 | −0.007 | 0.16–0.19 |

These numbers led to metrics v0.2. Three effects dominated the v0.1 η:

- the frozen offset: episodic and control worlds differ;
- Δctx damage under interleaved OGD (+0.022 and +0.030), which shrinks the denominator;
- drift of the controls' Δnever.

Beyond the frozen offset, no method kept more than about 0.004 bit/byte of world-specific
knowledge. Interleaved OGD damages the use of the context, blocked OGD does not. Two candidate
causes, both untested:

- interleaved training windows pair unrelated documents;
- the fresh optimiser state makes the first updates large (`--warmup-docs` tests this).

The same meta run measured again with package v0.2 and metrics v0.2 (local, RTX 3050 Ti; ogd
1e-4, interleaved, 32 paired episodic worlds):

- paired η(d) is 0.014, 0.019, 0.026, 0.035, 0.030, 0.011 and 0.024 for d = 1 … 64. The
  unpaired form gives 0.53–0.66 on the same run.
- η's terms at d = 1: gain 0.0009, control drift 0.0001, meta-trained benefit 0.057.
- Recurring worlds: retention η 0.091 at τ and 0.060 at the end; F 0.0017 drift-corrected (0.0010
  raw).
- Δctx rises by +0.010 over the first 34 documents, reaches +0.025 by about document 100 and
  stays there. The controls' Δnever falls by 0.025 over the stream: OGD on the stream improves
  general prediction, and trades away part of the use of the context.
- `frozen` gives exactly 0 for every paired quantity; its unpaired η is 0.146.
- 500 s for 544 documents and 25,240 probe windows.

Round 2 (Colab T4, package v0.2, meta run `ws0-l1-36k`, metrics v0.2). Retention is for the
recurring worlds; τ is the first checkpoint after a world's last document.

| run | paired η (d = 1 … 64) | retention at τ / end | F | Δctx change | controls' Δnever change |
|---|---|---|---|---|---|
| frozen (interleaved, blocked) | 0 | 0 / 0 | 0 | 0 | 0 |
| ogd 1e-4, interleaved | 0.004–0.013 | 0.041 / 0.026 | 0.0014 | +0.039 | −0.057 |
| ogd 3e-5, interleaved | 0.000–0.003 | 0.020 / 0.012 | 0.0009 | +0.040 | −0.057 |
| ogd 1e-4, warm-up 64, interleaved | 0.002–0.012 | 0.041 / 0.026 | 0.0015 | +0.039 | −0.057 |
| ogd 1e-4, blocked | −0.004–0.007 | 0.073 / 0.031 | 0.0043 | −0.017 | −0.004 |
| replay 1e-4 (64 docs), blocked | 0.000–0.004 | 0.050 / 0.049 | 0.0001 | +0.013 | −0.047 |

- No method keeps more than about 1 % of the in-context benefit for episodic worlds, or 5 % for
  recurring worlds at the end of the stream.
- The damage to the use of the context does not come from the fresh optimiser state: warm-up
  changes nothing. It does not scale with the learning rate either: 3e-5 gives the same
  equilibrium.
- It is absent when the training windows pair documents of the same world (blocked).
- `--train-context same-world` on the interleaved stream (local, RTX 3050 Ti; ogd 1e-4) confirms
  that the pairing is the cause, and shows that the effect runs both ways:

  | training window | Δctx change | controls' Δnever change | prequential Δ, later docs | Δafter at end | paired η | retention at end |
  |---|---|---|---|---|---|---|
  | none (frozen) | 0 | 0 | 0.432 | 0.463 | 0 | 0 |
  | [previous stream doc, i] | +0.039 | −0.057 | 0.402 | 0.403 | 0.004–0.013 | 0.026 |
  | [same world's previous doc, i] | −0.022 | +0.045 | 0.481 | 0.507 | 0.005–0.027 | 0.009 |

  - Unrelated prefixes teach the model to predict without its context. Same-world prefixes teach
    it to rely on the context and to predict worse without it.
  - The meta-training mix was 50 % each (`--ctx-prob 0.5`). An online learner that sees only one
    kind of window shifts that balance.
  - Neither mode stores world-specific knowledge: the paired η stays at a few hundredths.
  - With drift this large (±0.05), the drift correction carries most of the paired numbers. Their
    uncertainty is larger than in the frozen-referenced terms.
  - The Colab T4 rerun (`ws0-36k-int-ogd-1e-4-sw`) agrees: Δctx −0.023, Δnever +0.046, paired
    η 0.005–0.017, retention 0.029 at τ and 0.011 at the end.

Not built yet: B3 (EWC), B4 (dynamic evaluation within a document), B6 (retrieval), and
learning-rate tuning on seed set A.

**Gate G5, restated (2026-12-04, before the N3 runs that decide it).** The plan's forgetting
criterion, blocked training without replay forgets Fj ≥ 0.05 bit/byte, cannot be met by a learner
that stores less than that in the first place. In round 2, blocked OGD kept retention η 0.073 at τ
of a meta-trained benefit of 0.103 bit/byte, so about 0.0075 bit/byte to lose, and it lost more
than half of it (η 0.031 at the end, F = 0.0043). Forgetting is therefore measured relative to what was
stored:

- **G5a (one-shot learning in the weights is hard; gates N4):** the best weight-update baseline
  keeps η(d = 16) < 0.5 on the interleaved stream. "Best" is the B0 setting with the highest
  η(16) on the tuning stream (data seed 2): learning rate 1e-4 … 3e-3 × 1, 4 or 16 AdamW steps per
  document, `mixed` training context. It is then measured on the package's own stream.
  *Added 2026-12-05, after the tuning grid and before the package-stream results were read:*
  only settings whose prequential Δ on later documents of the tuning stream is not worse than
  frozen's are eligible. The highest-η(16) setting overall (3e-4 × 16) doubles the prequential
  code length, and at its drift the paired η is mostly the drift correction.
- **G5b (forgetting is real; gates N5):** on the blocked stream, B0 in that setting loses at least
  half of its retention, 1 − η(end) / η(τ) ≥ 0.5, provided η(τ) ≥ 0.05 (below that the ratio
  measures noise). If no weight-update setting stores η(τ) ≥ 0.05, G5b is undecided and is tested
  again with the first method that does. The absolute F stays in the tables.
- As in the plan, the method stage stops only if both fail.
- Seeds: a result more than a factor 2 away from its threshold is decided on one meta run;
  otherwise on 3 seeds.

Round 3 (2026-12-04, in progress). The B0 grid (lr 1e-4, 3e-4, 1e-3, 3e-3 × 1, 4, 16 steps per
document, `mixed`) runs on Colab: on the tuning stream `data/ws-doclex-s0-tune` (`wsgen
--data-seed 2`), then on the package's own interleaved and blocked streams. A local run takes
about 37 min (the laptop GPU at its 20 W limit; package v0.2 has four times the probe windows of
v0.1), a T4 run about 12 min.

Document retrieval on the tuning stream (local, `retrieve`, 64-document FIFO buffer = B2's
131,072 stored bytes, no update):

| run | η(1 … 32) | η(64) | recurring retention at τ / end | forgetting share | prequential Δ, later docs |
|---|---|---|---|---|---|
| frozen | 0 | 0 | 0 / 0 | – | 0.443 |
| retrieve 64 | 1.000 | 0.000 | 0.454 / 0.195 | 0.57 | 0.423 |

- While the introduction is in the buffer, the probe window is the ctx window, byte for byte, and
  η is exactly 1. At d = 64 it has been evicted.
- Recurring worlds keep a later document of the world when the introduction is gone, which carries
  the spellings it happens to use but no header: part of the benefit.
- **Consequence for G6.** The plan asks the fast memory for twice the η(16) of the best N3
  baseline at no more stored bytes than B2's buffer. At that budget raw-document retrieval already
  gives η(16) = 1, so G6 as written cannot be met, and it also does not measure what a memory
  adds. What a memory can add is compression: a world's pool is about 975 bits (122 bytes), its
  header 572 bytes, its introduction 2,048 bytes. G6 is therefore restated (below).

**Gate G6, restated (2026-12-04, before any N4 run).** The fast memory is compared with raw-storage
retrieval at the same number of persistent bytes, on a budget where raw introductions do not fit
for every world. Retrieval at several budgets on the tuning stream (local, `retrieve`, no update):

| policy, documents | stored | η(1, 2, 4, 8, 16, 32, 64) | recurring retention at end | η̄ |
|---|---|---|---|---|
| `intros`, 2 | 4 KiB | 1.00 0.95 0.83 0.77 0.64 0.07 0.07 | 0.000 | 0.04 |
| `intros`, 4 | 8 KiB | 1.00 1.00 1.00 0.87 0.68 0.60 0.13 | 0.000 | 0.07 |
| `intros`, 8 | 16 KiB | 1.00 1.00 1.00 0.98 0.83 0.70 0.55 | 0.019 | 0.28 |
| `intros`, 16 | 32 KiB | 1.00 1.00 1.00 1.00 1.00 0.86 0.75 | 0.112 | 0.43 |
| `fifo`, 16 | 32 KiB | 1.00 1.00 1.00 1.00 0.00 0.00 0.00 | 0.000 | 0.00 |
| `fifo`, 64 | 128 KiB | 1.00 1.00 1.00 1.00 1.00 1.00 0.00 | 0.195 | 0.10 |

Short delays measure recency: keeping introductions gives η(16) ≥ 0.64 from 4 KiB on. What raw
storage cannot do is hold many worlds at once (η(64), and the 64 recurring worlds at the end of
the stream). That is where a compressing memory could win, so the gate scores capacity:

- **Budget S = 16 KiB** of persistent state: memory matrix or slots at the precision the model
  reads them, plus any raw buffer. That is 8 raw introductions, or about 170 bytes per world for
  the 96 worlds of a stream: enough for every world's pool (about 122 bytes of information), not
  for its header (572 bytes) or introduction (2,048).
- **Score:** η̄ = mean of η(64) (episodic worlds) and the recurring worlds' retention η at the end
  of the interleaved stream. η(1 … 32) are reported, not scored.
- **Reference R(S):** the best `retrieve` policy at the same budget, measured on the package's own
  stream (tuning stream: `intros` 8, η̄ = 0.28).
- **G6 holds** when the fast memory's η̄ ≥ 1.5 × R(S) and ≥ R(S) + 0.15, and ≥ twice the best
  B0's η̄, at ≤ 1.2× inference FLOPs of the flat model, over 3 seeds.
- Reported besides: η̄ against S = 4, 8, 16, 32 and 128 KiB for the memory and for retrieval.
- A raw header store would hold 3.6 times as many worlds as introductions, but the meta-trained
  model reads only whole introductions; a header store would be a trained method, not a baseline.

Round 3, first Colab session (T4, 2026-12-04/05; 23 of 46 jobs, the session ended at the first
run of the package-stream grid). B0 on the tuning stream (data seed 2, interleaved, `mixed`):

| lr × steps per doc | η(1) | η(16) | η(64) | retention at τ / end | η̄ | Δctx change | drift | prequential Δ, later docs |
|---|---|---|---|---|---|---|---|---|
| frozen | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0.443 |
| 1e-4 × 1 | 0.007 | 0.013 | 0.002 | 0.032 / 0.022 | 0.012 | +0.001 | −0.037 | 0.432 |
| 3e-4 × 1 | 0.020 | 0.013 | −0.001 | 0.058 / 0.035 | 0.017 | +0.011 | −0.041 | 0.434 |
| 1e-3 × 1 | 0.043 | 0.014 | 0.001 | 0.072 / 0.035 | 0.018 | +0.022 | −0.021 | 0.446 |
| 3e-3 × 1 | 0.092 | 0.019 | −0.006 | 0.061 / 0.040 | 0.017 | +0.060 | +0.010 | 0.486 |
| 1e-4 × 4 | 0.051 | 0.022 | 0.013 | 0.083 / 0.051 | 0.032 | +0.022 | −0.041 | 0.438 |
| 3e-4 × 4 | 0.096 | 0.030 | −0.014 | 0.106 / 0.049 | 0.017 | +0.039 | −0.022 | 0.454 |
| 1e-3 × 4 | 0.130 | −0.012 | −0.038 | 0.039 / 0.042 | 0.002 | +0.077 | +0.009 | 0.497 |
| 3e-3 × 4 | 0.262 | 0.063 | −0.003 | −0.097 / −0.001 | −0.002 | +0.299 | +0.194 | 0.628 |
| 1e-4 × 16 | 0.154 | 0.016 | −0.029 | 0.147 / 0.094 | 0.033 | +0.086 | +0.030 | 0.504 |
| 3e-4 × 16 | 0.269 | **0.100** | 0.047 | 0.158 / 0.227 | 0.137 | +0.509 | +0.424 | 0.880 |
| 1e-3 × 16 | 0.420 | −0.040 | 0.103 | 0.140 / 0.044 | 0.073 | +0.514 | +0.413 | 1.192 |
| 3e-3 × 16 | 0.204 | 0.029 | 0.039 | −0.030 / −0.057 | −0.009 | +0.277 | +0.167 | 0.685 |

- **G5a holds on every setting:** no setting stores more than η(16) = 0.10, a factor 5 below 0.5.
  More steps and larger rates raise η(1) to 0.42, but it decays within a few documents.
- **The selection rule needs a damage bound.** The preregistered rule picks 3e-4 × 16. That
  setting wrecks the model: prequential Δ 0.880 against 0.443 frozen, Δctx +0.51, drift +0.42.
  At drift that large the drift correction carries η, and its η(16) and retention are not
  trustworthy. Among settings that do not make prequential coding worse than frozen, the best is
  1e-4 × 4 (η(16) 0.022, η̄ 0.032). Both run first in the next session, on both schedules.
- The `mixed` context reduces the damage to the use of the context: on the package stream at
  1e-4 × 1, Δctx +0.011 against +0.039 with `previous`, at the same η.

Retrieval on the package's own interleaved stream (no update):

| policy, documents | stored | η(1, 2, 4, 8, 16, 32, 64) | recurring retention at τ / end | η̄ |
|---|---|---|---|---|
| `fifo` 4 | 8 KiB | 1.00 1.00 0.00 0.00 0.00 0.00 0.00 | 0.064 / 0.000 | 0.00 |
| `fifo` 16 | 32 KiB | 1.00 1.00 1.00 1.00 0.00 0.00 0.00 | 0.251 / 0.000 | 0.00 |
| `fifo` 64 | 128 KiB | 1.00 1.00 1.00 1.00 1.00 1.00 0.00 | 0.467 / 0.232 | 0.12 |
| `intros` 2 | 4 KiB | 1.00 0.96 0.86 0.80 0.51 0.06 0.06 | 0 / 0 | 0.03 |
| `intros` 4 | 8 KiB | 1.00 1.00 0.96 0.91 0.80 0.49 0.13 | 0 / 0 | 0.07 |
| **`intros` 8** | **16 KiB** | 1.00 1.00 1.00 0.96 0.83 0.77 0.57 | 0.015 / 0.015 | **0.29** |
| `intros` 16 | 32 KiB | 1.00 1.00 1.00 1.00 1.00 0.88 0.77 | 0.110 / 0.110 | 0.44 |
| `intros` 64 | 128 KiB | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 | 0.758 / 0.758 | 0.88 |

- **R(16 KiB) = 0.291** (tuning stream 0.284). G6 therefore asks the fast memory for η̄ ≥ 0.44
  (1.5 × 0.291 = 0.437; 0.291 + 0.15 = 0.441) on this stream.
- `fifo` 64 on the blocked stream: retention 1.000 at τ, 0.123 at the end (share lost 0.88).
- *Audit note (2026-12-07):* on `interleaved`, the forgetting loop (`online.zig`) skips the 27 of
  64 recurring worlds whose last document falls in the final checkpoint interval (`te == final_ev`),
  so the `eta_recurring_at_end` column above averages over 37 older recurring worlds. Recomputing
  over all 64 recurring worlds from `probes.csv` leaves `intros 8` almost unchanged (`0.0086` vs
  `0.0154`, η̄ = `0.287` vs `0.291`, since late episodic intros fill the 8-slot LRU cache), raises
  `fifo 64` (`0.337` vs `0.232`, η̄ = `0.169` vs `0.116`), and raises B0 `1e-4 × 4` (`0.049` vs
  `0.033`, η̄ = `0.040` vs `0.032`). `online.zig` now reports `eta_recurring_all_at_end` (all 64
  worlds) and `eta_bar` directly for G6 alongside the forgetting subset, and gives `replay` 1:1
  token weighting with slot 0. Note also that `--train-context mixed` stores 196,608 B (`last_of`,
  logged in `summary.json`), making B0 stronger for G5a/G6.

**G5 on meta seed 1 (second Colab session, 2026-12-05).** Best B0 by the amended rule: 1e-4 × 4
(tuning stream: η(16) 0.022, prequential Δ 0.438 against 0.443 frozen). On the package's streams:

| B0 setting | schedule | η(1, 2, 4, 8, 16, 32, 64) | retention at τ / end | share lost | F | Δctx change | drift | prequential Δ (frozen) |
|---|---|---|---|---|---|---|---|---|
| 1e-4 × 1 | interleaved | 0.004 0.006 0.008 0.010 0.011 0.003 0.011 | 0.030 / 0.020 | 0.32 | 0.0009 | +0.011 | −0.049 | 0.419 (0.432) |
| 3e-4 × 1 | interleaved | 0.019 0.025 0.033 0.037 0.022 0.013 0.022 | 0.056 / 0.048 | 0.15 | 0.0008 | +0.008 | −0.040 | 0.423 |
| 1e-3 × 1 | interleaved | 0.039 0.044 0.038 0.033 0.017 0.013 0.010 | 0.068 / 0.045 | 0.34 | 0.0023 | +0.025 | −0.026 | 0.435 |
| 3e-3 × 1 | interleaved | 0.080 0.064 0.032 0.029 0.028 0.031 0.011 | 0.084 / 0.011 | 0.87 | 0.0073 | +0.062 | −0.002 | 0.472 |
| **1e-4 × 4** | interleaved | 0.047 0.044 0.032 0.025 **0.017** 0.017 0.031 | 0.075 / 0.033 | 0.56 | 0.0041 | +0.015 | −0.039 | 0.426 |
| 3e-4 × 16 | interleaved | 0.277 0.180 0.132 0.076 0.005 0.022 0.087 | 0.236 / 0.062 | 0.74 | 0.0173 | +0.361 | +0.275 | 0.774 |
| 1e-4 × 1 | blocked | 0.007 0.009 0.012 0.009 0.001 0.008 −0.003 | 0.073 / 0.029 | 0.60 | 0.0045 | −0.025 | +0.017 | 0.353 (0.410) |
| 3e-4 × 1 | blocked | 0.016 0.020 0.020 0.005 0.018 0.005 0.007 | 0.190 / 0.029 | 0.85 | 0.0166 | −0.010 | +0.016 | 0.357 |
| 1e-3 × 1 | blocked | 0.039 0.047 0.048 0.031 0.044 0.025 0.060 | 0.389 / 0.009 | 0.98 | 0.0391 | +0.026 | +0.031 | 0.383 |
| 3e-3 × 1 | blocked | 0.115 0.120 0.112 0.102 0.054 0.002 0.098 | 0.652 / −0.007 | 1.01 | 0.0679 | +0.077 | +0.059 | 0.472 |
| **1e-4 × 4** | blocked | 0.052 0.056 0.046 0.029 0.043 0.027 0.037 | **0.372 / 0.029** | **0.92** | 0.0354 | −0.004 | +0.030 | 0.354 |
| 3e-4 × 16 | blocked | 0.458 0.246 0.227 0.142 0.083 0.079 0.181 | 2.043 / −0.120 | 1.06 | 0.2228 | +0.688 | +0.568 | 0.833 |

- **G5a holds:** η(16) = 0.017 for the best B0, a factor 30 below 0.5. No setting, damaged or
  not, exceeds 0.10 on either stream.
- **G5b holds across all 3 seeds (confirmed 2026-12-08):** on the blocked stream the best B0
  (`ogd --train-context mixed --lr 1e-4 --steps-per-doc 4`) stores a world while it reads the
  world's 8 consecutive documents and loses **92.4 % ± 0.2 %** of it by the end:

  | Meta run | Precision | Val BPB | G4 gain / share | `blk` η(τ) / η(end) | `blk` share lost | `blk` F (drift-corr.) | `blk` Δctx dmg | `int` η(end) / η̄ |
  |---|---|---|---|---|---|---|---|---|
  | `ws0-l1-36k` (s1) | strict f32 | 1.59324 | 0.1764 / 1.149 | 0.372 / 0.029 | **0.923** | +0.0354 | −0.004 | 0.033 / 0.032 |
  | `ws0-l1-36k-s2` | FP16 TC (scaled `dS`) | 1.58047 | 0.1894 / 1.125 | 0.349 / 0.026 | **0.926** | +0.0362 | −0.001 | 0.016 / 0.022 |
  | `ws0-l1-36k-s3` | FP16 TC (scaled `dS`) | 1.57199 | 0.2021 / 1.171 | 0.363 / 0.028 | **0.923** | +0.0407 | +0.005 | 0.040 / 0.037 |

  An earlier FP16 TC attempt on `s2`/`s3` (fixed `dO * 512` scaling) destabilised at 20k–26k steps
  because `dS = p(dP − D)` underflowed FP16 subnormals at `T = 4096`; dynamic per-warp tile
  scaling (`f16_mm_pn_scaled` in `kernels.cu`, tested at `T = 4096, do_scale = 3e-5`) resolved it
  and matched/beat strict f32 at 3× speed (`1.26 h` vs `3.74 h`).
- The best B0's η̄ (interleaved, 3-seed mean) is `0.030 ± 0.008`, so G6's retrieval floor
  (`η̄ ≥ 0.44` at `S = 16 KiB`) remains the binding threshold.
- With G5a and G5b confirmed on 3 seeds, N4 (fast memory) and N5 (consolidation) are both open.

### N4 Fast Memory — Phase 2 (Colab T4, exact S = 16 KiB, 2026-12-08)

First gated delta-rule test (`fastmem.zig`, `fp16`-quantized `S = 16,384 B` state at layer `L/2 = 2`,
`bb = −2.0`, 75 % stateful 8-doc mini-streams reset every 96 docs + 25 % in-context windows, 36k steps):

| Run | Geometry | Params | Val BPB | G4 share | Online `int` / `blk` / `spc` η(1..64) | η̄ (int) | Δctx dmg |
|---|---|---|---|---|---|---|---|
| `ws0-fm-routed-16k` | routed `G=64, dk=16, dv=8, topk=2, bal=0.01` | 3.31 M | 1.58570 | 1.169 | 0.000 | −0.001 | 0.0000 |
| `ws0-fm-dense-16k` | dense `H=16, dk=32, dv=16` | 3.68 M | 1.61804 | 0.896 | 0.000 | −0.001 | 0.0000 |

**Diagnosis of the `η = 0.000` negative:** both models met G4 with healthy, non-collapsed weights
and nonzero control drift (−0.0018 / −0.0047), confirming `M` was written and read, but learned
zero world-specific retention due to three coupled bottlenecks: (1) **step-0 self-erasure** — at
`bb = −2.0` (β ≈ 0.12), `intro(w)`'s own 1,500 body bytes attenuate the 550-byte header by
`(1 − 0.12/32)^1500 = 0.0036` before `intro(w)` finishes, vanishing BPTT gradients from `later(w)`;
(2) **per-segment Switch penalty** (`bal = 0.01` over 8 docs ≈ 5 worlds) penalises world-level bank
routing by `+0.092 bits/B` (> the entire `0.072` possible gain), forcing uniform per-token bank
scattering (`bal = 0.010`); (3) **shallow placement (`L/2 = 2`)** leaves only 2 layers below memory
to bind `#tag` with delimiter-stripped motifs.

**Phase 2b — Ladder-of-Complexity diagnostic (`L = 3`, `bb = −4.5`, EMA `bal_ema = 0.01`, `S = 16 KiB`, 2026-12-09):**

| Run | Mode / Reset | Steps | Val BPB | G4 share | Val `Δmem` vs `M=0` (`T=2048`) | `η_mem0` (peak) | `body_first` gain (`η_first`) | Online `blk` τ / `int` η̄ |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ws0-fm-r1-routed-16k` | routed `G=64, dk=16, dv=8, topk=2` / `reset=2` | 18k | 1.63433 | 0.798 | **0.3885 / 0.4252** (−0.0367) | **+0.699** (**+0.774** @ 8k) | **−0.0881** (**0.615**) | — (Rung-1) |
| `ws0-fm-r1-dense-16k` | dense `H=16, dk=32, dv=16` / `reset=2` | 18k | 1.61613 | 1.051 | 0.4027 / 0.4170 (−0.0142) | +0.228 (+0.238 @ 17k) | −0.0787 (0.347) | — (Rung-1) |
| `ws0-fm-r2-routed-16k` | routed `G=64` / `reset=96` from step 0 | 36k | 1.59287 | 1.219 | 0.4054 / 0.4054 (0.0000) | +0.000 | −0.0176 (0.089) | +0.011 / +0.001 |
| `ws0-fm-r2-dense-16k` | dense `H=16` / `reset=96` from step 0 | 36k | 1.61655 | 0.928 | 0.4016 / 0.4049 (−0.0033) | +0.057 | −0.0450 (0.255) | −0.006 / −0.003 |

- **Rung 1 confirms sparse top-2 routed FastMem:** `ws0-fm-r1-routed-16k` recovers **70–77 %** of
  full in-context benefit (`−0.0881 bits/B` on `body_first`) through `fp16` `S = 16 KiB` state
  alone (3.3× dense, 1.4× faster, +29K params).
- **Rung 2 cold-start trap:** starting directly at `reset = 96` fills `M` with ~50 unrelated worlds
  before the write/read circuit forms (`go` shrinks to `0.59` vs `2.19` in Rung 1).

**Phase 2c — Horizon curriculum (`2→4→8→16→32→96`, 48k steps, `L = 3`, `bb = −4.5`, `bal = 0.002`, `bal_ema = 0.01`, exact `S = 16 KiB`, 2026-12-09):**

| Run (`S = 16,384 B`, `0` test train FLOPs) | Val BPB (G4 share) | Val `η(K=1/4/16)` | Sched | `η(1)` | `η(4)` | `η(8)` | `η(16)` | `η(32)` | `η(64)` | `τ` / `end` | `η̄` | `Δctx` dmg |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ws0-fm-cur-routed64-16k`** (`G=64, dk=16, dv=8`) | **1.57173** (1.178) | 0.433 / 0.281 / 0.171 | `int` | 0.521 | 0.471 | 0.406 | **0.288** | **0.163** | **0.066** | 0.018 / 0.004 | **0.034** | 0.0000 |
| `ws0-fm-cur-routed64-16k` | | | `blk` | 0.556 | 0.489 | 0.426 | **0.299** | 0.157 | 0.057 | **0.285 / 0.048** | 0.055 | 0.0000 |
| `ws0-fm-cur-routed64-16k` | | | `spc` | 0.517 | 0.467 | 0.404 | 0.270 | 0.148 | 0.061 | 0.024 / 0.021 | 0.034 | 0.0000 |
| `ws0-fm-cur-routed128-16k` (`G=128, dk=8, dv=8`) | 1.58541 (1.184) | 0.474 / 0.287 / 0.125 | `int` | 0.524 | 0.453 | 0.383 | 0.236 | 0.119 | 0.031 | −0.040 / −0.011 | 0.005 | 0.0000 |
| `ws0-fm-cur-routed64-dec-16k` (`G=64 + decay`) | 1.58220 (1.181) | 0.400 / 0.234 / 0.104 | `int` | **0.719** | **0.616** | 0.414 | 0.073 | 0.004 | −0.007 | 0.009 / 0.001 | −0.006 | 0.0000 |

- **Curriculum breaks the cold-start trap:** `ws0-fm-cur-routed64-16k` achieves our best val BPB on
  `ws0` (`1.57173`, beating baseline `ws0-l1-36k`) and jumps from `η = 0.000` to **`η(1) = 0.521`**,
  **`η(16) = 0.288`** (17× B0 OGD `0.017`) at `0.0000` context damage; `routed64 + decay` confirms
  the BPTT-horizon mechanism by tuning `γ` to the 8-doc BPTT window (`η(1) = 0.719`, `η(4) = 0.616`,
  then dropping at `d ≥ 16`).
- **Remaining gap to Gate G6 (`η̄ ≥ 0.44` at `d = 64` & `end`):** without decay, `routed64` still
  decays with half-life ~20 docs (`η(64) = 0.066`, `end = 0.004`) due to (1) unnecessary writes on
  body-only `later(w)` docs (`448/544` of the stream) and (2) linear key-space crowding (`G·d_k = 1,024`
  for `96 × 48 = 4,608` motifs).

**Phase 3 — Write-L1 sparsity, `d_v = 4`, per-bank `int8` state, `256`-doc horizon, and `S = 16 / 64 KiB` scaling (`L = 3`, `bb = −4.5`, curriculum `2→4→8→16→64→256`, 48k steps, 2026-12-09):**

| Run (`0` test train FLOPs, `0.0000` Δctx dmg) | State / `wl1` | `β̄` | Val BPB (G4) | Val `η(1/4/16/64)` | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end` | `int` `F` | `int` `η̄` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `ws0-fm-p3-r128-dv4-16k` (`G=128, dk=16, dv=4`) | fp16 `16,384 B` / `0.05` | 0.0020 | 1.58147 (1.198) | 0.103 / 0.067 / 0.042 / 0.029 | 0.041 | 0.039 | 0.033 | **0.028** | **+0.0001** | 0.030 |
| `ws0-fm-p3-r248-i8-16k` (`G=248, dk=16, dv=4`) | int8 `16,368 B` / `0.05` | 0.0012 | 1.58364 (1.187) | 0.076 / 0.073 / 0.056 / 0.046 | 0.021 | 0.019 | 0.017 | 0.013 | +0.0000 | 0.015 |
| `ws0-fm-p3-r64-dk32-16k` (`G=64, dk=32, dv=4`) | fp16 `16,384 B` / `0.15` | 0.0002 | 1.58576 (1.189) | 0.033 / 0.028 / 0.022 / 0.019 | 0.008 | 0.008 | 0.006 | 0.009 | +0.0000 | 0.006 |
| `ws0-fm-p3-r256-64k` (`G=256, dk=32, dv=4`) | fp16 `65,536 B` / `0.05` | 0.0015 | 1.58012 (1.178) | 0.084 / 0.063 / 0.040 / 0.026 | 0.034 | 0.031 | 0.028 | 0.022 | +0.0001 | 0.023 |

- **Half-life solved (> 200 docs, near-zero forgetting `F = +0.0001`), but `wl1 = 0.05` over-damped `β`:**
  `r128-dv4-16k` kept **80 %** of `η(1)` at `d = 64` and **68 %** all the way to the end of the
  544-doc stream (`7×` Phase 2c's `end`), and `S = 64 KiB` matched `16 KiB` — proving `wl1 = 0.05`
  exceeded the `~0.02 nats/B` memory gain and throttled `β̄` to `0.001–0.002` from step 0 (crushing
  `η(1)` from `0.52` to `0.04`).

**Phase 4 — `B-det + FastMem` (combining Track 1 chunking with Track 2 persistent memory) & gentle `wl1 = 0.003` (`S = 16,384 B` fp16, `bb = −4.5`, curriculum `2→4→8→16→64→256`, 48k steps, 2026-12-10):**

| Run (`0` test train FLOPs, `0.0000` Δctx dmg) | Arch (`MF/B`, `B/chunk`) | `wl1` | `β̄` | Val BPB (G4) | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `η(64)/η(1)` | `int` `end` | `int` `F` | `drift_end` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws0-fm-flat-wl3-16k` (`G=64, dk=16, dv=8`) | Flat (`14.87`, —) | `0.003` | `0.0806` | `1.58472` (`1.185`) | `0.282` | `0.101` | `0.026` | `9.2%` | `-0.001` | `+0.0003` | `-0.0038` |
| `ws0-fm-bdet-16k` (`G=64, dk=16, dv=8`) | B-det (`5.98`, `2.92`) | `0` | `0.1478` | `1.64629` (`0.778`) | `0.155` | `0.110` | `0.043` | **27.7%** | `0.001` | `+0.0005` | `-0.0038` |
| `ws0-fm-bdet-wl3-16k` (`G=64, dk=16, dv=8`) | B-det (`5.54`, `3.41`) | `0.003` | `0.0381` | `1.67042` (`1.334`) | `0.083` | `0.062` | `0.034` | **41.0%** | `0.007` | **+0.0000** | `-0.0119` |
| `ws0-fm-bdet-dv4-wl3-16k` (`G=128, dk=16, dv=4`) | B-det (`5.29`, `3.83`) | `0.003` | `0.0058` | `1.67457` (`1.141`) | `0.013` | `0.010` | `0.007` | `53.8%` | `0.005` | `-0.0001` | `-0.0033` |

- **Chunk-rate FastMem (`B-det`) multiplies retention half-life by 3–4.5× at 2.7× fewer FLOPs/byte:**
  `ws0-fm-bdet-16k` (`wl1 = 0`) ran `2×` faster (`1,717 s` vs `3,398 s`) at `5.98 MF/B` (vs Flat
  `14.87 MF/B`), retained `27.7 %` of `η(1)` at `d = 64` (vs Flat `wl1 = 0`'s `12.7 %`), and beat
  `ws0-fm-flat-wl3-16k` at `d = 16` (`0.110` vs `0.101`) and `d = 64` (`0.043` vs `0.026`). Adding
  `wl1 = 0.003` raised `η(64)/η(1)` to `41.0 %` (`F = +0.0000`, spaced `end = 0.023`). Base `val_bpb`
  is higher (`1.646` vs `1.585`) because `enc=1, dec=1` compresses multi-byte motif spellings through a
  single local layer.
- **Root cause of the Phase 3–4 `write_l1` collapse — readout `RMSNorm(y)` scale-cheating + FP16 cliff:**
  During steps `1k–24k` (`reset = 2, 4, 8`, no inter-segment `fp16` quantization), `ws0-fm-flat-wl3-16k`
  drove `β̄` to `0.0001` while scale-invariant readout `RMSNorm(y)` amplified `1e-5`-scale `y = M^T q`
  back to unit norm (also causing the `M = 0` vs `M != 0` discontinuity and `-0.0119` control drift).
  The moment `reset = 16` triggered `fm_quant_f16` at step `24k`, those `1e-5` entries underflowed in
  FP16 (`|g|` spiked to `0.943`), forcing `β̄` to jump `350×` (`0.0001 → 0.0806`) and collapsing `η(1)`.

**Phase 5 — Readout soft-RMSNorm (`--mem-soft-norm`, `eps = 1.0`) & `B-det (2/3/2) + FastMem` (`S = 16,384 B` fp16, `bb = −3.5`, curriculum `2→4→8→16→64→256`, 48k steps, 2026-12-10):**

| Run (`0` test train FLOPs, `0.0000` Δctx dmg) | Arch (`MF/B`) | `wl1` | `β_hdr / β_body` | Val BPB (G4) | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `η(64)/η(1)` | `int` `η̄` | `blk` `end` / `η̄` | `drift_end` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws0-fm-flat-sn-wl5-16k` (`G=64, dv=8`) | Flat (`14.87`) | `0.005` | `0.0013 / 0.0268` (`0.05×`) | `1.57613` (`1.136`) | `0.089` | `0.066` | `0.036` | `40.4%` | `0.023` | `0.021` / `0.029` | `-0.0050` |
| **`ws0-fm-flat-sn-wl15-16k`** (`G=64, dv=8`) | Flat (`14.87`) | `0.015` | **`0.0555 / 0.0050` (`11.1×`)** | `1.58838` (`1.182`) | **0.286** | `0.198` | `0.074` | `25.9%` | `0.034` | `0.036` / `0.044` | **`-0.0022`** |
| `ws0-fm-flat-sn-dv4-16k` (`G=128, dv=4`) | Flat (`14.90`) | `0.010` | `0.0009 / 0.0179` (`0.05×`) | `1.58562` (`1.178`) | `0.083` | `0.074` | `0.062` | **74.7%** | `0.023` | `-0.003` / `0.015` | **`+0.0015`** |
| **`ws0-fm-bdet2-sn-wl5-16k`** (`G=64, dv=8`) | **B-det 2/3/2 (`9.06`)** | `0.005` | `0.0045 / 0.0741` (`0.06×`) | `1.63881` (`0.665`) | `0.244` | **0.205** | **0.145** | **59.4%** | **0.076** | `0.030` / **0.076** | **`-0.0021`** |

- **`--mem-soft-norm` eliminated the FP16 cliff and unlocked spontaneous `11.1×` header selectivity:**
  Every run crossed `reset = 8 → 16 → 64 → 256` smoothly (`|g| ≈ 0.20–0.30`, `drift` `-0.002` to `+0.0015`).
  At `wl1 = 0.015`, `ws0-fm-flat-sn-wl15-16k` underwent a clean phase transition at step 16k: `β_hdr / β_body`
  flipped from `0.1×` to **`11.1×` (`0.0555` on headers vs `0.0050` on bodies)**, tripling `η(1)` (`0.286` vs
  `0.089`) and doubling `η(64)` (`0.074` vs `0.036`) over `wl1 = 0.005`.
- **`B-det (2/3/2) + FastMem` set a new all-time long-horizon record at 39% fewer FLOPs/byte:**
  `ws0-fm-bdet2-sn-wl5-16k` (`9.06 MF/B`, `3.05 B/chunk`) hit **`η(64) = 0.145`** (`+0.0066` bit gain —
  **2.5× Phase 2c Flat** and **1.8× `flat-sn-wl15`**), retained **59.4 %** across 64 distractor docs, beat
  every Flat run on `body_first` (`Δ = +0.0202 → +0.0173`), and hit **`η̄ = 0.076` across all 3 schedules**
  (`2.2×` prior record) — *before* even crossing the `wl1 ≥ 0.015` header-selectivity threshold.
- **2× banks (`G = 128, d_v = 4`) nearly doubled half-life at `S = 16 KiB`:**
  `ws0-fm-flat-sn-dv4-16k` retained **74.7 %** of `η(1)` at `d = 64` even below the selectivity threshold.

**Phase 6 — `B-det 2/3/2` + `soft-norm` + `wl1 = 0.015–0.020`, `2×` banks, and `64 KiB` (`bb = −3.5`, curriculum `2→4→8→16→64→256`, 2026-12-10):**

| Run (`B-det`: 64k steps; `Flat`: 48k steps; `0` test train FLOPs) | Arch (`S`, `wl1`) | `β̄` (`β_hdr / β_body`) | Val BPB (G4) | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end` | `int` `F` (`loss%`) | `int` `η̄` | `blk` `end` / `η̄` | `spc` `end` / `η̄` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ws0-fm-bdet2-sn-wl15-16k`** (`G=64, dv=8`) | **B-det (`16K`, `0.015`)** | `0.0093` (`0.0005/0.0196`) | `1.63919` (`0.785`) | `0.099` | `0.088` | `0.073` | **0.065** | **-0.0000 (`0.0%`)** | `0.066` | **0.064** / `0.068` | **0.054** / `0.064` |
| `ws0-fm-bdet2-sn-dv4-wl15-16k` (`G=128, dv=4`) | B-det (`16K`, `0.015`) | `0.0000` (dead gate) | `1.63387` (`0.761`) | `0.000` | `0.000` | `0.000` | `0.000` | `+0.0000` | `0.000` | `0.000` / `0.000` | `0.000` / `0.000` |
| `ws0-fm-bdet2-sn-64k` (`G=256, dk=32, dv=4`) | B-det (`64K`, `0.015`) | `0.0012` (throttled) | `1.63952` (`0.775`) | `0.007` | `0.006` | `0.005` | `0.003` | `+0.0000` | `0.003` | `0.001` / `0.004` | `-0.003` / `0.004` |
| `ws0-fm-flat-sn-dv4-wl20-16k` (`G=128, dv=4`) | Flat (`16K`, `0.020`) | `0.0037` (**`16.1×` hdr**) | `1.58809` (`1.208`) | `0.038` | `0.036` | `0.029` | `0.010` | `+0.0000` (`6.7%`) | `0.017` | `0.015` / `0.024` | `-0.005` / `0.020` |

- **Zero forgetting across 544 documents (~1.1 MB) inside `16 KiB`:**
  `ws0-fm-bdet2-sn-wl15-16k` (`8.77 MF/B`, **41% fewer FLOPs/byte than Flat**) set all-time records
  on `end` across every schedule: `interleaved end = 0.065` (`tau = 0.065`, `F = -0.0000`, **`0.0%` lost**,
  `16×` Phase 2c Flat), `blocked end = 0.064`, and `spaced end = 0.054` (`F = +0.0000`, `0.2%` lost),
  retaining **73.7 %** at `d = 64` and **65.7 %** to end of stream with `0.0000` ctx damage.
- **Step-0 dead-gate trap on high-bank / `d_v = 4` geometries:**
  Applying `write_l1 = 0.015–0.020` from step 0 killed `bdet2-sn-dv4` (`β̄ → 0.0000`) and choked
  `bdet2-sn-64k` (`0.0012`) before the read/write circuit formed, and damped `flat-sn-dv4-wl20`'s
  `η(1)` to `0.038` despite achieving `16.1×` header selectivity (`0.0208 / 0.0013`) and `76.3%`
  retention at `d = 64`.

**Phase 7 — `--mem-wl1-warmup 0.25` (form circuit first at `wl1 = 0`, then ramp over `25%→65%`, `soft-norm`, `bb = −3.5`, `reset 2→256`, 2026-12-10):**

| Run (`Flat`: 48k steps; `B-det`: 64k steps; `0` test train FLOPs) | Arch (`S`, `wl1`) | `β̄` (`β_hdr / β_body`) | Val BPB (G4) | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end` / `all` | `int` `F` | `int` `η̄` | `blk` `end` / `η̄` | `spc` `end` / `η̄` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws0-fm-flat-wu-wl15-16k` (`G=64, dv=8`) | Flat (`16K`, `0.015`) | `0.0133` (`4.2×` hdr) | `1.57991` (`1.139`) | `0.204` | `0.146` | `0.064` | `-0.009` / `-0.006` | `-0.0000` | `0.029` | `0.019` / `0.043` | `-0.008` / `0.027` |
| **`ws0-fm-flat-wu-dv4-16k`** (`G=128, dv=4`) | **Flat (`16K`, `0.015`)** | `0.0335` (`0.0012/0.0447`) | **1.57577 (`1.197`)** | **0.339** | **0.263** | **0.149** | `0.014` / `0.022` | **-0.0005** | **0.086** | `0.031` / **0.091** | `0.035` / **0.088** |
| `ws0-fm-bdet2-wu-dv4-16k` (`G=128, dv=4`) | B-det (`16K`, `0.010`) | `0.0092` (`0.0010/0.0194`) | `1.63588` (`0.780`) | `0.055` | `0.051` | `0.044` | `0.031` / `0.030` | `+0.0000` | `0.037` | `0.037` / `0.043` | `0.026` / `0.041` |
| **`ws0-fm-bdet2-wu-64k`** (`G=256, dk=32, dv=4`) | **B-det (`64K`, `0.010`)** | `0.0122` (`0.0023/0.0248`) | `1.63372` (`0.705`) | `0.072` | `0.070` | `0.063` | `0.052` / `0.049` | `+0.0001` | `0.056` | `0.048` / `0.063` | `0.044` / `0.059` |

- **New all-time champion at `S = 16 KiB` (`ws0-fm-flat-wu-dv4-16k`):** passes G4 by +50% (`val 1.57577`,
  `G4 1.197`), hits **`η(64) = 0.149`** (`+0.0085` bit/B, `2.3×` Phase 2c Flat, `8.8×` B0 OGD), **`η̄ = 0.086`
  (`interleaved`) / `0.091` (`blocked`) / `0.088` (`spaced`)** (`2.9×` best B0 OGD `0.030`), `F = -0.0005`,
  and `0.0000` ctx damage. Doubling banks (`G=64, dv=8 → G=128, dv=4`) at identical `16 KiB` jumped
  `η(64)` by **+133%** and `η̄` by **+197%**.
- **`--mem-wl1-warmup 0.25` solved the dead-gate trap and unlocked clean `16 → 64 KiB` scaling:**
  `bdet2-wu-dv4-16k` revived from `0.000` to `η(64) = 0.044` (`80.0%` retention), and scaling `16 → 64 KiB`
  boosted every metric monotonically by ~50% (`η(64): 0.044 → 0.063`, `87.5%` retention; `end: 0.031 → 0.052`;
  `η̄: 0.037 → 0.056`).
- **Next (Phase 8):** build directly on the winning `flat-wu-dv4` recipe to test **`G = 248` per-bank `int8`
  (`16,368 B ≤ 16 KiB`)** and complete the Flat Gate G6 capacity curve across **`S = 16 → 32 → 64 → 128 KiB`**.

**Phase 8 — Flat FastMem capacity curve (`S = 16 KiB int8 → 32 → 64 → 128 KiB fp16`, `48k` steps, `soft-norm`, `wl1 = 0.015` with `0.25` warmup, `bb = −3.5`, `reset 2→256`, 2026-12-10/11, Colab L4):**

| Run (`Flat`, `48k` steps, `0` test train FLOPs) | State (`S`, geometry) | `β̄` (`β_hdr / β_body`) | Val BPB (G4) | `val bf η` | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end` / `all` | `int` `F` | `int` `η̄` | `blk` `end` / `η̄` | `spc` `end` / `η̄` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws0-fm-flat-wu-i8-16k` | `16 KiB` (`8b`, `G=248, dk=16, dv=4`) | `0.0242` (`0.0579/0.0236`, `2.4×`) | **1.57124** (`1.171`) | `+0.090` | `0.090` | `0.069` | `0.043` | `+0.010` / `+0.012` | `-0.0000` | `0.028` | `+0.028` / `0.032` | `+0.015` / `0.031` |
| `ws0-fm-flat-wu-32k` | `32 KiB` (`16b`, `G=256, dk=16, dv=4`) | `0.0054` (`0.0270/0.0003`, **`85×`**) | `1.57515` (`1.172`) | `+0.017` | `0.036` | `0.032` | `0.028` | `+0.014` / `+0.015` | `+0.0001` | `0.021` | `+0.010` / `0.023` | `-0.010` / `0.020` |
| `ws0-fm-flat-wu-64k` | `64 KiB` (`16b`, `G=256, dk=32, dv=4`) | `0.0597` (`0.1223/0.0453`, `2.7×`) | `1.57974` (`1.208`) | `+0.077` | `0.177` | `0.117` | `0.062` | `+0.030` / `+0.027` | `-0.0000` | `0.045` | `+0.059` / `0.063` | `+0.032` / `0.044` |
| **`ws0-fm-flat-wu-128k`** | **`128 KiB` (`16b`, `G=256, dk=32, dv=8`)** | `0.0542` (`0.0544/0.0674`, `0.8×`) | `1.57525` (`1.015`) | **`+0.388`** | **`0.486`** | **`0.398`** | **`0.274`** | `-0.010` / `-0.004` | `-0.0011` | **`0.135`** | `+0.047` / **`0.169`** | `+0.005` / **`0.134`** |

- **New all-time persistent-learning record (`ws0-fm-flat-wu-128k`, `dv = 8`):** Changing *only* `dv = 4 → 8`
  at `G = 256, dk = 32` (`64k → 128k`) multiplied every recall metric 3–5×: `val body_first η` jumped
  **`+0.077 → +0.388`**, `interleaved η(64)` jumped **`0.062 → 0.274`** (`1.84×` Phase 7's `16 KiB` champ
  and `~16×` B0 OGD), and `η̄` jumped to **`0.135` (`interleaved`) / `0.169` (`blocked`) / `0.134` (`spaced`)**
  (`4.5–5.6×` B0 OGD), with `val η(1/4/16/64) = 0.666 / 0.500 / 0.283 / 0.105` and Gate G4 met (`1.015`).
- **`dv = 8` grokking threshold vs `G = 256, dv = 4`:** Step-8k trajectories (before `wl1` warmup ends at step
  12k) show both `dv4-16k` (`G=128, dv=4`) and `128k` (`G=256, dv=8`) crossed the retrieval grokking jump
  (`val η(1) = 1.356` and `1.174`), whereas all three `G = 256, dv = 4` runs stayed at `0.45–0.53` before
  `write_l1` clamped `β` down.
- **Per-bank `int8` has zero quality loss (free 2× capacity):** At matched `G ≈ 256, dk = 16, dv = 4`,
  `i8-16k` (`16 KiB`) beat `32k` (`32 KiB` fp16) on `val BPB` (`1.57124` vs `1.57515`), `η(64)` (`0.043` vs
  `0.028`), and `η̄` (`0.028` vs `0.021`).
- **Remaining gap on `128k`:** Stronger `dv = 8` write gradients kept `β_body = 0.0674` under `wl1 = 0.015`,
  causing `+0.0058` control drift over 544 stream docs and pulling `interleaved end` to `-0.004`.
- **Next (Phase 9, [colab/jobs-n4-phase9.sh](colab/jobs-n4-phase9.sh)):** Combine the `dv = 8` breakthrough,
  `int8` 2× state packing, stronger post-warmup `wl1 = 0.025–0.030`, and `B-det 2/3/2` chunking (plus the
  Pass 1–2 GPU speedups `4d61455` + `a462506` with `--fp16`): `flat-wu-dv8-i8-16k` (`G=124, dk=16, dv=8`,
  `16,120 B`), `flat-wu-dv8-i8-64k` (`G=248, dk=32, dv=8`, `63,984 B`), `flat-wu-dv8-wl30-128k` (`wl1 = 0.030`
  ablation), and `bdet2-wu-dv8-i8-64k` (`B-det 2/3/2`, `G=248, dk=32, dv=8`, `63,984 B`).

**Phase 9 — `dv = 8` + per-bank `int8` + Pass 1–2 GPU optimizations (`--fp16`, `soft-norm`, `wl1-warmup 0.25`, `bb = −3.5`, `reset 2→256`, 2026-12-11, Colab L4):**

- **Real-world Colab speedup (`4d61455` + `a462506`):** Compacted per-bank CSR `FastMem`, fused single-kernel
  AdamW with persistent FP16 shadow weights and 2-slot activation cast cache, direct FP16 activation pipeline
  (`rmsnorm`/`gelu`/`rope_bwd` → `gemmF16In`), coalesced `embed_bwd`, and batched/replicated-state val probes
  cut `48k`-step Flat L4 wall time from **`59.9 min` (`218.9 kB/s`) → `42.7 min` (`307.2 kB/s`, `1.403×` faster)**
  and ran `64k`-step B-det 2/3/2 in **`45.5 min` (`383.9 kB/s`)**.

| Run (`Flat`: 48k steps; `B-det`: 64k steps; `0` test train FLOPs) | Arch (`S`, `wl1`) | `β̄` (`β_hdr / β_body`) | Val BPB (G4) | `val bf η` | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end` / `all` | `int` `F` | `int` `η̄` | `blk` `end` / `η̄` | `spc` `end` / `η̄` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ws0-fm-flat-wu-dv8-i8-16k`** (`G=124, dk=16, dv=8`, `8b`) | **Flat (`16K`, `0.025`)** | `0.0329` (`0.0005/0.0338`) | `1.58744` (`1.148`) | `+0.259` | `0.340` | `0.281` | **`0.182`** | `-0.007` / `+0.002` | `+0.0003` | **`0.092`** | `+0.044` / **`0.101`** | `-0.001` / **`0.089`** |
| **`ws0-fm-flat-wu-dv8-i8-64k`** (`G=248, dk=32, dv=8`, `8b`) | **Flat (`64K`, `0.030`)** | `0.0375` (`0.0006/0.0684`) | **`1.54318` (`1.126`)** | **`+0.354`** | **`0.578`** | **`0.494`** | **`0.350`** | **`+0.058` / `+0.060`** | **`+0.0003`** | **`0.205`** | **`+0.121` / `0.243`** | **`+0.046` / `0.218`** |
| `ws0-fm-flat-wu-dv8-wl30-128k` (`G=256, dk=32, dv=8`, `16b`) | Flat (`128K`, `0.030`) | `0.0043` (`0.0003/0.0077`) | `1.59561` (`1.164`) | `-0.035` | `0.046` | `0.041` | `0.034` | `+0.004` / `+0.004` | `+0.0000` | `0.019` | `+0.010` / `0.021` | `-0.017` / `0.017` |
| **`ws0-fm-bdet2-wu-dv8-i8-64k`** (`G=248, dk=32, dv=8`, `8b`) | **B-det (`64K`, `0.020`)** | `0.0099` (`0.0005/0.0184`) | `1.63379` (`0.762`) | `+0.152` | `0.110` | `0.105` | **`0.096`** | **`+0.069` / `+0.065`** | **`+0.0001`** | **`0.080`** | **`+0.068` / `0.090`** | **`+0.054` / `0.085`** |

- **New all-time champion (`ws0-fm-flat-wu-dv8-i8-64k`, `S = 63,984 B ≤ 64 KiB`):**
  Hits **`val BPB = 1.54318`** (−0.028 bits/byte better than any prior run on `ws-doclex-s0`, `G4 = 1.126`),
  **`η(1) = 0.578` (`int`) / `0.718` (`blk`) / `0.647` (`spc`)**, **`η(64) = 0.350 / 0.357 / 0.348`**
  (**~21× B0 OGD**), **`η̄ = 0.205 / 0.243 / 0.218`** (**6.8–8.1× B0 OGD**), and positive **`end = +0.060 /
  +0.129 / +0.087`** across all 544 stream documents with `F = +0.0003`, `+0.0011` control drift, and `0.0000`
  ctx damage — beating Phase 8's `128 KiB` run by +52% on `η̄` at half the memory budget.
- **New `16 KiB` and hierarchical `B-det` champions:**
  - `flat-wu-dv8-i8-16k` (`16,120 B`) beats Phase 7's `16 KiB` champion across every horizon (`η(64): 0.149 →
    0.182`, +22%; `η̄: 0.086/0.091/0.088 → 0.092/0.101/0.089`), yielding clean `16 → 64 KiB` scaling (`η(64):
    0.182 → 0.350` [1.92×], `η̄: 0.092 → 0.205` [2.23×]).
  - `bdet2-wu-dv8-i8-64k` (`63,984 B`, `9.0 MF/B`) lifts B-det +45–53% on every metric (`η(64): 0.063 → 0.096`,
    87.3% retention; `η̄: 0.056 → 0.080/0.090/0.085`; `G4: 0.705 → 0.762`) and sets the highest `interleaved`
    end-of-stream recall (`+0.069` recurring / `+0.065` all, `F = +0.0001`).
- **Why `wl30-128k` missed grokking:** Step 4k–8k logs (while `wl1 = 0`) show `wl30-128k` never crossed the
  retrieval jump (`β_body = 0.07–0.09`, `η_val(1) = 0.61`) before `wl1` turned on at step 12k, because
  `--mem-bb -3.5` (`sigmoid = 0.029`) leaves step-4k grokking seed-sensitive; relaxing to `--mem-bb -2.0`
  (`sigmoid = 0.119`) while keeping `--mem-wl1-warmup 0.25` removes this failure mode.
- **Next (Phase 10, [colab/jobs-n4-phase10.sh](colab/jobs-n4-phase10.sh)):** 3-seed confirmation of the `64 KiB`
  champion (`seeds 2 & 3` with `--mem-bb -2.0`) plus `dv = 16, int8` (`G = 248, dk = 32, dv = 16`, `127,472 B ≤
  128 KiB`) on both Flat and B-det `2/3/2` to complete the `16 → 64 → 128 KiB` `int8` capacity curve.

**Phase 10 — Multi-seed `64 KiB` check + `128 KiB` `dv = 16, int8` scaling (`--fp16`, `soft-norm`, `wl1-warmup 0.25`, `bb = −2.0`, `reset 2→256`, 2026-12-11, Colab Tesla T4):**

- **T4 speedup confirmed (`4d61455` + `a462506`):** `48k`-step Flat dropped `94.4 → 77.9 min` (`138.8 → 168.4 kB/s`,
  **`1.21×` faster**); `64k`-step B-det `2/3/2` dropped `99.3 → 74.1 min` (`176.0 → 235.8 kB/s`, **`1.34×` faster**).

| Run (`Flat`: 48k steps; `B-det`: 64k steps; `0` test train FLOPs) | Arch (`S`, `wl1`) | `β̄` (`β_hdr / β_body`) | Val BPB (G4) | `val bf η` | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end` / `all` | `int` `F` | `int` `η̄` | `blk` `end` / `η̄` | `spc` `end` / `η̄` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws0-fm-flat-wu-dv8-i8-64k-s2` (`G=248, dv=8`, `8b`) | Flat (`64K`, `0.030`) | `0.0037` (`0.0004/0.0077`) | `1.59007` (`1.208`) | `-0.007` | `0.043` | `0.038` | `0.030` | `+0.003` / `+0.008` | `+0.0001` | `0.019` | `+0.006` / `0.014` | `-0.012` / `0.018` |
| **`ws0-fm-flat-wu-dv8-i8-64k-s3`** (`G=248, dv=8`, `8b`) | **Flat (`64K`, `0.030`)** | `0.0129` (`0.0004/0.0175`) | `1.57450` (`1.163`) | `+0.135` | `0.229` | `0.213` | **`0.178`** | **`+0.092` / `+0.091`** | `+0.0001` | **`0.134`** | `+0.105` / **`0.146`** | `+0.072` / **`0.138`** |
| **`ws0-fm-flat-wu-dv16-i8-128k`** (`G=248, dv=16`, `8b`) | **Flat (`128K`, `0.030`)** | `0.0346` (`0.0006/0.0474`) | `1.57108` (`1.198`) | **`+0.291`** | **`0.488`** | **`0.408`** | **`0.284`** | `+0.034` / `+0.036` | **`-0.0000`** | **`0.160`** | `+0.081` / **`0.181`** | `+0.013` / **`0.160`** |
| **`ws0-fm-bdet2-wu-dv16-i8-128k`** (`G=248, dv=16`, `8b`) | **B-det (`128K`, `0.020`)** | `0.0169` (`0.0003/0.0271`) | `1.63956` (`0.739`) | `+0.208` | `0.148` | `0.143` | **`0.131`** | **`+0.095` / `+0.101`** | **`+0.0001`** | **`0.116`** | **`+0.106` / `0.127`** | **`+0.098` / `0.117`** |

- **Perfect monotonic `16 → 64 → 128 KiB` scaling on hierarchical `B-det 2/3/2` (`9.0 MF/B`, 4/4 runs with zero collapse):**
  Across `16 → 64 → 128 KiB`, `η(64)` climbs `0.044 → 0.096 →` **`0.131`** (**88.5 % retention** at `d = 64`),
  `η̄` climbs `0.037 → 0.080 →` **`0.116 / 0.127 / 0.117`** (`3.9–4.2×` B0 OGD), and `end` climbs `+0.030 → +0.065 →`
  **`+0.101 / +0.106 / +0.102`** (**all-time highest `interleaved` and `spaced` end-of-stream recall across all
  models**) at `F = +0.0001` and `val η(K = 64) = 0.219`.
- **Flat `128 KiB` (`dv = 16, int8`) resolves Phase 8 `128k`'s drift/saturation cleanly:** beats Phase 8 `128k`
  on every metric (`val 1.57108` vs `1.57525`, `G4 1.198` vs `1.015`, `η(64) 0.284` vs `0.274`, `η̄ 0.160 / 0.181 /
  0.160` vs `0.135 / 0.169 / 0.134`, `end +0.036 / +0.087 / +0.051` vs `-0.004 / +0.051 / +0.007`, `F = -0.0000`,
  `drift = -0.0012` vs `+0.0058`).
- **Diagnosis of Flat `64 KiB` seed variance (`wl1 = 0.030` too aggressive):** `64k-s3` grokked at step 4k
  (`val η(1) = 1.367`) and reached `η(64) = 0.178`, `η̄ = 0.134 / 0.146 / 0.138`, and a new Flat record `end =
  +0.091 / +0.108 / +0.097` (`+0.0002` drift), but `wl1 = 0.030` over-pruned `β_body` in steps 40k–48k
  (`0.0349 → 0.0175`, dropping `val η(1) 0.479 → 0.247`), and crushed `64k-s2` (`β̄ → 0.0037`).
- **Next (Phase 11, [colab/jobs-n4-phase11.sh](colab/jobs-n4-phase11.sh)):** 3-seed confirmation of the `64 KiB`
  Flat champion at the safer **`wl1 = 0.020`** (`seeds 1, 2, 3`, `bb = -2.0`) plus cross-regime generalization on
  **`ws-doclex-s12` (`ρ = 0.25` shared motifs)** for both Flat `64 KiB` (`dv=8, int8`) and hierarchical B-det
  `2/3/2` `128 KiB` (`dv=16, int8`).

**Phase 11 — 3-seed `64 KiB` `wl1 = 0.020` confirmation & `ws-doclex-s12` (`ρ = 0.25`) generalization (`--fp16`, `soft-norm`, `wl1-warmup 0.25`, `bb = −2.0`, `reset 2→256`, 2026-12-11, Colab Tesla T4):**

| Run (`Flat`: 48k steps; `B-det`: 64k steps; `0` test train FLOPs) | Data / Arch (`S`, `wl1`) | `β̄` (`β_hdr / β_body`) | Val BPB (G4) | `val bf η` | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end` / `all` | `int` `F` | `int` `η̄` | `blk` `end` / `η̄` | `spc` `end` / `η̄` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws0-fm-flat-wu-dv8-i8-64k-wl20-s1` (`G=248, dv=8`, `8b`) | `s0` / Flat (`64K`, `0.020`) | `0.0054` (**`178×`** hdr) | `1.58496` (`1.163`) | `+0.047` | `0.111` | `0.094` | `0.073` | `+0.037` / `+0.037` | `-0.0000` | `0.055` | `+0.045` / `0.057` | `+0.015` / `0.058` |
| `ws0-fm-flat-wu-dv8-i8-64k-wl20-s2` (`G=248, dv=8`, `8b`) | `s0` / Flat (`64K`, `0.020`) | `0.0036` (**`51×`** hdr) | `1.58453` (`1.205`) | `+0.065` | `0.062` | `0.056` | `0.046` | `+0.011` / `+0.011` | `+0.0001` | `0.029` | `+0.016` / `0.032` | `-0.002` / `0.030` |
| `ws0-fm-flat-wu-dv8-i8-64k-wl20-s3` (`G=248, dv=8`, `8b`) | `s0` / Flat (`64K`, `0.020`) | `0.0132` (`0.0004/0.0188`) | `1.58341` (`1.182`) | `+0.124` | `0.197` | `0.181` | `0.146` | `+0.042` / `+0.052` | `+0.0002` | `0.099` | `+0.066` / `0.105` | `+0.038` / `0.095` |
| *3-seed mean ± sd (`ws0` Flat `64K`, `wl1 = 0.020`)* | `s0` / Flat (`64K`, `0.020`) | — | `1.5843 ± 0.0008` (`1.183`) | — | `0.123 ± 0.068` | `0.110 ± 0.064` | `0.088 ± 0.052` | `+0.030` / `+0.033 ± 0.021` | `+0.0001` | `0.061 ± 0.035` | `+0.042` / `0.065 ± 0.037` | `+0.017` / `0.061 ± 0.033` |
| `ws12-fm-flat-wu-dv8-i8-64k-wl20` (`G=248, dv=8`, `8b`) | `s12` / Flat (`64K`, `0.020`) | `0.0081` (`0.0008/0.0127`) | `1.50799` (`1.182`) | `-0.010` | `0.161` | `0.134` | `0.098` | `-0.038` / `-0.033` | `-0.0001` | `0.033` | `+0.014` / `0.045` | `-0.014` / `0.028` |
| **`ws12-fm-bdet2-wu-dv16-i8-128k`** (`G=248, dv=16`, `8b`) | **`s12` / B-det (`128K`, `0.020`)** | `0.0149` (`0.0016/0.0269`) | **`1.53506` (`0.921`, G4 met)** | `+0.136` | **`0.223`** | **`0.216`** | **`0.205`** | **`+0.183` / `+0.196`** | **`+0.0001`** | **`0.200`** | **`+0.206` / `0.219`** | **`+0.205` / `0.208`** |

- **Cross-regime breakthrough — Hierarchical `B-det 2/3/2 + FastMem` dominates `ws-doclex-s12` (`ρ = 0.25`):**
  With 25 % shared motifs (`ws-doclex-s12`), `ws12-fm-bdet2-wu-dv16-i8-128k` (`9.0 MF/B`, `71.2 min` on T4,
  `245.3 kB/s`) **meets Gate G4 (`0.921`) for the first time on `B-det 2/3/2`** and achieves **6× higher
  `η̄` than Flat `64 KiB` (`0.200` vs `0.033`)**: **`η(1/4/16/64) = 0.223 / 0.221 / 0.216 / 0.205`**
  (**91.9 % retention** across 64 distractors; `body_first` `99.7 %` retention `0.0350 → 0.0349`),
  **all-time record end-of-stream recall across every schedule (`end_all = +0.196` `int` / `+0.206` `blk` /
  `+0.200` `spc`)**, and **`η̄ = 0.200 / 0.219 / 0.208`** (`F = +0.0001`, `drift = -0.0036`, `0.0000` ctx
  damage) — beating `fifo 64` (`128 KiB` raw FIFO buffer) at the same `128 KiB` byte budget while using
  **40 % fewer inference FLOPs than Flat**.
- **Flat `64 KiB` (`wl1 = 0.020`) reveals two distinct basins across seeds:** `s1` and `s2` converged to the
  ultra-selective **header-only basin** (`β_hdr / β_body = 178×` and `51×`, `η̄ = 0.055 / 0.029`, near-zero
  drift `-0.002 / -0.004`), whereas `s3` converged to the **body-indexed basin** (`η(64) = 0.146`, `η̄ = 0.099
  / 0.105 / 0.095`, `end_all = +0.052 / +0.068 / +0.060`). Across all 3 seeds, `wl1 = 0.020` gave positive
  `η̄` and `end_all` on every seed and schedule (`3-seed mean η̄ = 0.061 ± 0.035` `int` / `0.065 ± 0.037` `blk`
  / `0.061 ± 0.033` `spc`, ~2× B0 OGD with `F = +0.0001`), while confirming that `ws0-fm-flat-wu-dv8-i8-64k`
  (`η̄ = 0.205 / 0.243 / 0.218`, `val = 1.54318`) represents the high-performing body-indexed basin rather than
  a seed-invariant mean.
- **Consolidated N4 report:** [Persistent learning without forgetting via sparse routed fast memory (N4)](docs/reports/persistent_learning_n4.md).

### Known answers (`wsgen --preset doclex`, model seed 1, data seed 1, val split, 512 windows)

| n_shared (ρ) | header B / intro | pool bits / intro | true BPB (excl. tags) | test body BPB | `body_first` share of test bodies |
|---|---|---|---|---|---|
| 0 (0) | 572 | 976 | 1.2794 | 1.2111 | 8.1 % |
| 12 (0.25) | 552 | 730 | 1.2349 | 1.2226 | 6.2 % |
| 24 (0.5) | 547 | 488 | 1.1544 | 1.1942 | 3.9 % |

Exact bits per byte by class (val, ρ = 0): header (world motifs) 1.709, prefix body first
occurrence 1.415, prefix body recurrence 1.183, test body first occurrence 1.423, test body
recurrence 1.192. With ρ = 0.5, shared motifs are 44 % of the test-body bytes (1.227 bits/byte).

The streams (528 documents, 1.08 MB) have the same exact BPB under every schedule: 1.2389 at ρ = 0.
That is a check, not a coincidence: once each introduction precedes its world's documents, p\*'s
code length does not depend on the order.

### Verification

- **Shared-spelling header coder** (tiny source): the header probabilities sum to 1 with 0, 1 and
  2 of the 2 motifs shared. On `doclex`, with 0, 12, 24 and 48 shared:
  - pools round-trip through headers;
  - shared header bytes cost 0 bits;
  - a changed shared byte has probability 0.
- **Windows:**
  - the per-byte code lengths sum to the pool bits plus the forward bodies;
  - tags and known header bytes are 0;
  - the paired windows share test bytes and exact bits;
  - the body classes are consistent with the labels.
- **Brute force** (tiny source, with and without a shared motif): every header is enumerated, and
  exactly one matches the window's. The window's exact code length (introduction plus a test-body
  prefix) equals the sampler's pool bits plus brute-force body probabilities. This check is
  independent of the header parser and the forward pass.
- **Streams:**
  - every schedule keeps each world's documents in order, introduction first;
  - events fit the stream, and delay events point at their world's introduction;
  - scoring from the stream's introductions equals scoring with the generator's pools;
  - ctx/after probe pairs share their test bits.

### Usage

```sh
zig build -Doptimize=ReleaseFast
# windows (train 98304, the most that fits two worlds per window; val/test 512 paired) and the
# three evaluation streams, rho = 0.25
./zig-out/bin/ahlm-bench wsgen --preset doclex --shared 0.25 --train-docs 98304 --val-docs 512 --test-docs 512 \
    --schedule blocked,interleaved,spaced            # -> data/ws-doclex-s12
# in-context reference (L1): a flat model on the windows
./zig-out/bin/ahlm-bench train --data data/ws-doclex-s12 --run ws-l1 --steps 36000
# online learning (L2/L3) on one stream of the meta run's package
./zig-out/bin/ahlm-bench online --run ws-l1 --schedule interleaved --method ogd --lr 1e-4
```

### Open (for the N1 review)

- Fix ρ for L1 (0 is the cleanest in-context test, 0.25 the plan's middle value), the train window
  mix (`--ctx-prob`), and confirm the restated G4 and its thresholds (share ≥ 0.8, gain ≥ 0.05).
- Probe prefixes for `after`/`never` are introductions of unrelated worlds. This keeps the three
  variants identical in layout, but a memory model also reads a foreign header there.
- The plan's 4 KiB documents would need 8 KiB windows, beyond the distances at which in-context
  lookup has been seen to emerge at this scale.

## Performance

### Instrumentation

[src/core/perf.zig](src/core/perf.zig) provides named zones (`perf.zone("name")` … `.end()`)
and counters. Timing uses the invariant TSC, calibrated against the monotonic clock over the run,
and accumulation is thread-safe with atomics. Zones are meant for per-document and per-phase
granularity, not for inner loops. Every command prints a table at the end (calls, total, mean,
min, max, % of wall time). Build with `-Dperf=false` to remove the zones completely.

### Current numbers

Development machine: Intel Alder Lake laptop, 20 logical CPUs, AVX2; ReleaseFast build.

| Component | Throughput |
|---|---|
| Component | `ambiguous` (W = 8) | `distinct` (W = 13) |
|---|---|---|
| sampler, 1 thread | ~35 MB/s | ~40 MB/s |
| exact forward algorithm, 1 thread | 1.7 µs/byte | 3.7 µs/byte |
| exact forward algorithm, 20 threads | ~3.3 MB/s | ~1.5 MB/s |
| oracle posterior backward pass, 1 thread | ~9 µs/byte (37 ms per 4 KiB doc) | ~18 µs/byte (72 ms per doc) |
| `gen` with defaults (2048 train docs + scored 256 val + 256 test docs of 4 KiB) | ~5 s (~0.8 s with `--no-posterior`) | ~8 s (~1.5 s) |

The posterior backward pass costs about 4× the forward pass. Its cost grows with the window
squared (`wide`, W = 24, is several times slower) and with the number of contexts (`long-range`:
~4×). Two
VTune-guided changes made it scale to 20 threads: dropping one full context pass (motif and regime
posteriors reuse the segment-weight dot products), and halving the block of recomputed rows.
Together they reduced the per-document time under full load from 760 ms to 240 ms, because
before them the per-thread working set overflowed L2/L3.

History of the forward kernel (`distinct` source), measured with VTune hotspots:

1. Row-per-start layout: 10.9 µs/byte. About half the time was scalar and indirect work done
   once per row.
2. Lane-transposed state (rows become SIMD lanes): 5.8 µs/byte.
3. Register-blocked, fused context contraction and hazard: 3.7 µs/byte.

Multithreaded scaling is currently ≈ 5.5× on 20 logical CPUs. Likely causes are the laptop's
all-core turbo limits and the P-/E-core mix; this has not been profiled yet.

### Profiling

VTune (hardware event sampling needs administrator rights or the sampling driver; without them,
use user-mode sampling):

```sh
"C:\Program Files (x86)\Intel\oneAPI\vtune\2026.4\bin64\vtune.exe" -collect hotspots -knob sampling-mode=sw ^
    -result-dir vtune_hot -- zig-out\bin\ahlm-bench.exe perf --docs 24 --threads 1
"C:\Program Files (x86)\Intel\oneAPI\vtune\2026.4\bin64\vtune.exe" -report hotspots -result-dir vtune_hot -group-by source-line
```

ReleaseFast builds emit a `.pdb`, so functions and source lines resolve.

Windows Performance Recorder / Analyzer (needs an elevated prompt):

```sh
"C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpr.exe" -start CPU
zig-out\bin\ahlm-bench.exe gen
"C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpr.exe" -stop ahlm.etl
"C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpa.exe" ahlm.etl
```

## Next steps

M2 is complete. What remains from it:

- The preregistered gate thresholds (M1) still have to be fixed against these known answers.
- Model-vs-benchmark evaluation (IWAE-BPB, boundary F1 against the oracle, τℓ, depth) is built
  together with the first models in M3.

M3 is complete:

- Done: exact BPB(W) reference (`bpbw`), E2 B-det model.
- Done: E1 long runs (12,000 steps; W = 16, 64, 256, full).
- Done: B-det first pass (3000 and 12,000 steps), see above.
- Done: boundary analysis of the learned chunks (`chunks`): motif/regime F1 at chance level.
- Done: fixed-lag oracle (`lagoracle`): motif F1 0.895 is attainable at lag 1, so B-det's
  chance-level boundaries are a real failure to find the structure.
- Done: model-size sweep (context 256; d ∈ {128, 256, 384}, 2–4 layers) → first compute/quality front.
- Done: B-det variants (target ratio 2/8, ratio weight 0.3, layers 2/4/2, window 8): no setting finds the motifs.
- Done: 3 seeds for d128-L4, d256-L4, W = 256 long and B-det long: sd ≤ 0.0016, the front and
  the B-det conclusions hold.
- Done: tensor-core (TF32 mma) attention, 2.5× faster attention, 1.9× faster full-context step.

Open after M3:

- Done: preset with kilobyte-scale structure (`topics`, a fourth level). It stays exact, but the
  information beyond 256 bytes is only 0.0031 bits/byte, and this is close to the limit for an
  exact source of affordable size (log₂ T bits per topic lifetime). On the bytes after a regime
  start it is 0.025.
- Done: flat W = 64 / 256 / 1024 / full and B-det trained on `topics`. No model uses the topic
  information (window probe, see above). The models' main deficit is slow adaptation after
  regime starts (near-start gap 0.066–0.091).
- Open: a larger long-range effect needs a source whose exact BPB(W) is not computable (e.g. a
  document header that fixes per-document lexicons).
- M4: the latent-segmentation model, judged against B-det on boundary F1 (bound: the fixed-lag
  oracle) as well as on BPB. Originally closed negative (with fallback Architecture A at −0.0021
  on flat, below 0.003); a December 2026 revisit (SF reward fix, `--pool-main`, matched `main = 5`,
  IWAE K = 64) found 3-seed unsupervised `g1-lex-m5-12k` beats `bdet-m5-18k` (`1.3131 ± 0.0003`
  vs `1.3139` at −10.5 % inference FLOPs, motif F1 `0.921`), while `R_z` still collapses after
  boundary release; see [the M4 Gate G1 revisit](#m4-gate-g1-revisit-sf-reward-fix-causal-pooling-matched-capacity-and-tight-bounds).
- Open: the benchmark and scale decision (M8). On the per-document-lexicon source
  ([`doclex`](#per-document-lexicon-source-doclex)): at 4 KiB, flat full attention wins cheaply;
  at 16 KiB (`doclex16`, effective batch 4 via `--grad-accum 4`), 3-seed `d16-bdet-ga4-12k`
  (`1.7033 ± 0.0038`) decisively beats every flat baseline at lower compute (`W = 1024` `1.7116`,
  `W = 256` `1.7165`, equal-FLOP `flat-full` `1.7810`) with above-chance body chunk alignment;
  see [round 4](#doclex16-round-4-effective-batch-4---grad-accum-4-and-fp16-tensor-cores-on-t4)
  and [the hierarchy report](docs/reports/hierarchy_at_small_scale.md).
- N4 (persistent learning via sparse routed gated delta-rule `FastMem`): across Phases 2–11, `FastMem`
  beats 3-seed B0 OGD (`η̄ = 0.030 ± 0.008`, `92.4 %` blocked forgetting) by **3–8×** (`η̄ = 0.092` at `16 KiB`,
  up to `0.205 / 0.243 / 0.218` at `64 KiB` Flat, and `0.200 / 0.219 / 0.208` with `91.9 %` 64-doc retention
  and `end = +0.196 / +0.206 / +0.200` on `ws-doclex-s12` with hierarchical `B-det 2/3/2` `128 KiB`) at **0 test-time
  training FLOPs**, `0.0000` context damage, and `F ≤ 0.0003` forgetting, while Gate G6's strict `16 KiB`
  retrieval floor (`η̄ ≥ 0.44` vs `intros 8` `0.291`) remains open; see
  [the N4 persistent learning report](docs/reports/persistent_learning_n4.md).
- N5 (slow-weight consolidation from `FastMem` without raw documents, Gate G7): across 5 phases (85 L4 runs),
  pure generative replay + soft-KL distillation (`--method consolidate`) genuinely transfers world knowledge
  into `M = 0` slow weights (`slowEnd = +0.032` on `s0 64 KiB` Flat, `+0.062` with `early +0.079 > late +0.046`
  on `s12 128 KiB` `B-det`), functional `θ_0` anchoring (`--anchor-seqs`) cuts drift `10–25×` and lifts
  short-lag retention to `η(1) = 0.95–0.99`, and clean `gen-cur` (`--cur-per-step`, 0 stored raw docs) adds
  `+0.020..+0.029` slow retention on `s0 16 KiB` with `4–5×` less context damage than FLOP-matched `B2-16K-2x`.
  However, **Gate G7 is not met** (`lost = 0.84–0.90` on unconfounded `s0` runs): a full-buffer `B1` multitask
  oracle (`1,088 KiB`, `790 T` FLOPs) caps at `η(end) = 0.145` in this `3.3M`-parameter model's slow weights,
  far below `FastMem`'s `η(τ) = 0.35–0.90`; see
  [the N5 consolidation report](docs/reports/persistent_learning_n5.md).
- N6 (natural-text transfer check on unmodified WikiText-103, Experiment L6): across 25 L4 runs (`nt-wiki`,
  strictly disjoint Wikipedia articles, 98k train windows, 544-doc `blocked`/`interleaved`/`spaced` streams),
  **Track 1 + Track 2 (`B-det 2/3/2 + FastMem`, `124.5 KiB`) transfers cleanly to real English**: it beats
  Flat by `−0.0626` BPB (`1.2822` vs `1.3448`) at `−42 %` inference FLOPs (`8.59` vs `14.81` MFLOP/B,
  `3.72` B/chunk), cuts held-out novel entity `body_first` BPB by `−0.0209` via `FastMem` alone (`15×`
  lead-vs-body write selectivity), holds `η(1/16/64) = 0.079/0.079/0.079` (`100 %` 64-doc retention on
  `blocked`) and `η(end) = 0.106–0.109` across all 3 schedules with `F = 0.0000`, `ctxD = 0.0000`, `0 T`
  online train FLOPs, and achieves the best prequential `Δ_later = 1.3907` BPB of all 21 runs. By contrast,
  byte-level `Flat + FastMem` over-prunes at synthetic `wl1 = 0.020` (`η̄ = 0.002–0.007`), standard online
  gradient updates (`B0`, `B2` at `lr = 1e-4`) degrade raw `Δ_after` by `+0.06..+0.44` BPB (`preqLater = 1.46–1.56`
  vs frozen `1.4155`) while creating drift-inflated `η > 1.0`, and N5's functional `θ_0` anchor cuts drift
  `5–6×` vs `B0`/`B2` (`preqLater = 1.4346`) yet still trails `0`-FLOP `B-det + FastMem`; see
  [the N6 natural-text transfer report](docs/reports/persistent_learning_n6.md).
- N7 (zero-drift slow-weight continual learning on natural English via hierarchical `B-det 2/6/2` and sparse
  `SlowMoE`): across 3 phases (40 L4 runs, 100 % `B-det`, Flat retired from active experiments), scaling to
  `42.0M` `B-det 2/6/2` (`d = 384`) + 32 top-2 routed residual slow FFN experts (`SlowMoE`, `+5 %` forward
  FLOPs) lowers WikiText-103 `val` BPB to `1.2108` (`−0.134` BPB vs Flat). Combining frozen-backbone
  `--consolidate-scope main-moe` (updating only the 2 active experts per chunk while keeping 100 % of the
  shared dense model and routers frozen), `48 B` title-cue self-replay (`4.9 KiB` total, 0 raw docs), and
  `θ_0` functional anchors achieves the first **zero-forgetting, zero-drift, raw-BPB-improving slow-weight
  continual learning on unmodified English WikiText-103**: `slowEnd = +0.029 (+0.030 all)` in `M = 0` slow
  weights (`+0.032` at `α = 1.00`), **zero temporal forgetting (`early +0.030 > late +0.027`)**, zero
  general-English drift (`sDrf = −0.0006`), `ctxD = +0.0003` (`18–27×` lower than dense `main-ffn`), and
  strict raw gains over `0`-FLOP `FastMem` on `preqLater` (`1.3242` vs `1.3271`), `Δ_after(τ)`, `body_first`
  (`−0.0156` BPB), and plasticity `Π`; see [the N7 SlowMoE consolidation report](docs/reports/persistent_learning_n7.md).
- N8 (hybrid topic-conditioned 64-expert `SlowMoE` + stronger `FastMem` teacher on natural English): across
  2 phases (21 L4 runs on unmodified WikiText-103 `nt-wiki`, `81.5M` `B-det 2/6/2 d = 384`, `SlowMoE 64×2×256`
  at `3.125 %` active per chunk and flat `23.3` MFLOP/B forward compute), **Hybrid Topic + Local routing**
  ($r_t = h_{2,t} W_r + s_t W_{r,\text{topic}}$ via causal sequence-level EMA `λ = 0.04`) beats Pure Topic
  routing by **`3.3–4.2×`** on both `FastMem` (`η(1) = 0.209` vs `0.049`, `val η_mem = 0.263`) and slow-weight
  consolidation (`slowEnd = +0.142` vs `+0.043`). At the clean sweet spot (`n8p2-hmoe64-a075-lr15e4-blk`,
  `α = 0.75, lr = 1.5e-4, anc = 2@4.0`), `main-moe` consolidation reaches **`slowEnd = +0.113 (+0.114 all)`**
  (`3.8×` N7; up to `+0.136` at `α = 1.00, anc = 2@6.0`) with **zero temporal forgetting (`early +0.129 > late
  +0.096`)**, **`ctxD = +0.0004`**, **strict net raw `M = 0` `Δ_after` improvement (`−0.0008` BPB below `θ_0`)**,
  `η(1) = 0.368`, `η(τ → end) = 0.399 → 0.289`, `η̄ = 0.235` (`0.240` at `a100-anc6`), `−0.0227` BPB on novel
  entity `d = 1 body_first`, and strict raw BPB wins over `0`-FLOP `FastMem` across all 3 schedules (`blocked`,
  `interleaved`, `spaced`); see [the N8 hybrid topic SlowMoE report](docs/reports/persistent_learning_n8.md).
- N9 (zero-storage true generative / dream consolidation past 20 % slow recall on natural English): across 2
  phases (13 L4 runs on `n8-bdet384-hmoe64-wiki`, zero retraining), removing **every byte of stored text cues
  and world tags** (`--replay-mode dream-cur`, `BOS`-only dreaming, `stored_bytes == 124.5 KiB` `FastMem` only)
  beats N8's `48 B` cue champion by `+40 %` on slow recall and `2.6×` on net raw `M = 0` BPB gain. At `a075,
  lr = 2e-4` (`0 B` extra), `dream-cur` reaches **`slowEnd = +0.161 (+0.160 all)`**, **`early +0.178 > late
  +0.143`**, **`lost = 0.02`**, **`sDrf = +0.0003`**, **`netRawM0 = −0.00206` BPB**, and `bf1A = −0.0251` BPB
  vs `FastMem`; at `a100, lr = 1.5e-4` (`0 B` extra), it breaks **`slowEnd = +0.223 (+0.218 all)`** (`early
  +0.246 > late +0.200`, `lost = −0.17`, `η(end) = 0.363`, `η̄ = 0.259`, net raw `M = 0 = −0.00060` BPB). Even
  removing the static `t = 0` anchor pool (`--anchor-seqs 0`, `[1 live doc + 3 live BOS dreams]/step`) reaches
  **`slowEnd = +0.197`**, `lost = −0.02`, `sDrf = +0.0010`, and **`netRawM0 = −0.00193` BPB** — proving fully
  self-contained, zero-storage continual learning across all 3 schedules (`interleaved`: `slowEnd = +0.084`,
  `η̄ = 0.192 > FM 0.172`; `spaced`: `slowEnd = +0.060`, `netRawM0 = −0.00214` BPB); see
  [the N9 zero-storage dream consolidation report](docs/reports/persistent_learning_n9.md).
- N10 (sub-1.20 BPB scaling, `4×` long-horizon stress test across 256 Wikipedia articles, & `FastMem`
  release handoff): across 2 phases (18 L4 runs on strictly disjoint `nt-wiki-long`), `n10-bdet384-hmoe64-96k`
  (`81.5M`, `23.26` MFLOP/B) reaches an all-time AHLM WikiText-103 record of **`best_val = 1.1943` BPB**
  (`−0.1505` BPB vs Flat, `g4 = 0.714`), while diagnosing late-epoch training-article memorization (`80k–96k`,
  `7×` online `FastMem` atrophy) and curing it via `wd = 0.15` over `68k` steps + automatic `best_params.bin`
  (`η_mem(K = 4/16/64) = 0.306 / 0.289 / 0.253`, `+59 %` at `K = 64` vs N8). On the **`4×` longer stream
  (`256` recurring Wikipedia articles / `2,080` docs)**, `0`-FLOP `124.5 KiB` `FastMem` saturates `7.5×` from
  newest to oldest quartile (`Q4 +0.098 → Q1 +0.013`), whereas zero-storage `dream-a100` (`0 B` extra) holds
  **flat `Q1..Q3` retention (`+0.099 / +0.093 / +0.099` — `7.6×` `FastMem` on `Q1`!)**, **`slowEnd = +0.072`**
  with zero temporal forgetting (`early +0.079 > late +0.062`), **`sDrf = +0.0002`** after 6,240 gradient steps,
  strict net raw `M = 0` gain (`−0.00071` BPB), and better plasticity `Π` (`+0.0244` vs `+0.0258`); adding
  `FastMem` release handoff (`rel90`) wins best raw `pLat`, `finA`, `bf1A`, plasticity `Π` (`+0.0239`), and
  episodic recall (`η(1) = 0.405`, `η(16) = 0.200`) across all 2,080 docs; see
  [the N10 long-horizon report](docs/reports/persistent_learning_n10.md).
- N11 (two-timescale handoff `a100 + release`, 256-article interleaved retention, & 1-epoch authentic English
  Wikipedia `nt-enwiki` scaling): across 15 runs (commit `6b44990`), on `n10p2-68k` (`256` WikiText-103
  articles / `2,080` docs, `0 B` extra), **zero-storage `dream-a100` on `interleaved`** beats `0`-FLOP `FastMem`
  by `2.6×` at stream end (`η(end) = 0.105` vs `0.040`, `η̄ = 0.112` vs `0.080`, `2.1–3.2×` in every quartile
  `Q1..Q4 = +0.116 / +0.113 / +0.102 / +0.089`) with **zero forgetting (`lost = −0.01`, `F = −0.0000`)** and
  **`slowEnd = +0.080` (`+0.073` all, `early +0.096 > late +0.080`, `sDrf = +0.0002`, `netRawM0 = −0.00076` BPB)**;
  pairing `a100` with `FastMem` release cures N10's `a075 + rel90` `slowEnd` collapse (`−0.026 → +0.061..+0.068`,
  `early > late`), with `a100 + rel95` hitting the balanced Pareto point (`Q1 = +0.080` = `6.2×` FM, peak
  `η(τ) = 0.231`, `Π = +0.0238`) and `a100 + sel50` (`mean_keep = 0.882`) winning `slowEnd = +0.068`, `Π = +0.0237`,
  `pLat`, `finA`, and `bf1A`. On strictly `< 1`-epoch authentic English Wikipedia (`wikimedia/wikipedia`
  `20231101.en`, `265k` unique articles, `491,520` unique-ctx windows, `wd = 0.10`, `96k` steps),
  `n11-bdet384-hmoe64-enwiki-96k` **100 % cures overfitting and `FastMem` atrophy** (`best_val = 1.2141`,
  `final = 1.2142`, flat `η_mem(K=1..64) = 0.092–0.109`, `20×` `β_h/b` selectivity) and delivers `−0.0404` BPB
  on `d = 1` novel entities (`w64`), while diagnosing weaker `SlowMoE` expert isolation (`slowEnd = +0.008..+0.017`,
  `early < late`) under `< 1`-epoch `265k`-article training; see
  [the N11 handoff & 1-epoch Wikipedia report](docs/reports/persistent_learning_n11.md).
- N12 (multi-slice live consolidation `--cur-slices 3`, live-doc `selective-cur` release, `128`-expert
  `SlowMoE` on 1-epoch `nt-enwiki`, & coupled-`anchor_grad` AdamW erasure discovery): across 14 runs
  (commit `b4ac60b`), `--cur-slices 3` (`576 B` vs `192 B` live doc/cycle, `0 B` extra) delivers major
  raw-BPB and adaptation wins everywhere — on `n10p2-68k` (`256` worlds) cutting `pLat` to `1.3705`
  (`−0.0055` vs `FM`), `bf1A` to `1.7375`, `ctxD = −0.0000`, `finA = 1.3944` (< `FM`), `η(τ) = 0.266`,
  `2.5×` Net Raw `M = 0` (`−0.00177` BPB), and all-time `w256` interleaved `η̄ = 0.114` / `Q1 = +0.126`;
  on `nt-enwiki` `w64` lifting `η(τ)` `5.3×` (`0.131 → 0.688`), `pLat −0.0115` BPB, and `bf1A −0.0506` BPB.
  Live-doc `selective-cur(0.50)` lifts `η(64)` `+65 %` over `sel50` (`0.031 → 0.051`) and hits `slowEnd = +0.073`
  (`early +0.079 > late +0.063`). Scaling `nt-enwiki` to `113.2M` `128×2×192` Hybrid `SlowMoE` (`1.56 %` active,
  `24.62` MF/B < `64E`, `wl1 = 0.002`, `topic_ema = 0.02`) lifts online `FastMem` `+44–76 %`, triples `w64`
  `slowEnd` (`+0.032` vs `+0.010`), and restores `early > late` zero temporal forgetting on `256` authentic
  Wikipedia articles (`+0.014/+0.007`; `selcur` `+0.016/+0.007`; `int` `+0.043/−0.002`). Crucially, diagnosing
  why `η(τ) = 0.65–0.69` decayed `90 %+` by stream end uncovered that `anchor_grad` (`--anchor-wd 0.01`) adds
  `λ (θ − θ_0)` **before AdamW**, so AdamW normalizes idle experts' zero-data gradients into `sign(Δ)` and
  erases every idle `SlowMoE` expert at full `lr = 1.5e-4`/step (~15 steps) — directly motivating decoupled
  anchor decay in N13; see [the N12 multi-slice & 128-expert report](docs/reports/persistent_learning_n12.md).
- N13 (decoupled post-AdamW `anchor_decay`, unclamped drift diagnosis, & the damage-differential `η > 1`
  trap): across 12 zero-retraining runs on all 3 existing checkpoints (`n10p2-68k`, `n11-enwiki64-96k`,
  `n12-enwiki128-96k`, commit `20440a4`), replacing coupled `anchor_grad` with decoupled post-AdamW
  `anchor_decay` (`lr · λ = 1.5e-6`/step, plus `--anchor-wd 0.0`) **confirms the idle-expert erasure
  hypothesis** — on `128E` `nt-enwiki` `w256`, `lost` drops `0.73 → 0.08` and novel first-mention entities
  (`body_first`) open a `+0.1339` BPB relative gap (`+0.1994` BPB on `w64`, `103×` N12) — **while exposing
  coupled `anchor_grad`'s hidden dual role as the only weight-space trust-region clamp**: without it, all 12
  runs suffer catastrophic manifold drift (`sDrf = +0.143..+0.507` BPB, `ctxD = +0.129..+0.462` BPB,
  `netRawM0 = +0.120..+0.484` BPB, `pLat +0.08..+0.29` BPB worse), which in turn creates misleading paired
  `η > 1.0` (`+1.0..+2.97`) from `dNev > dRec > 0`. Ablations isolate four concrete drivers (12-step
  `α = 1.00` hard-CE `10×` KL overshoot on cycle #1, `2.6×` recursive self-dreaming collapse under `cs = 1`
  vs `cs = 3`, memorization of the `16`-sequence `3 KB` static anchor pool, and dense AdamW momentum coasting
  on idle experts) — pointing directly to N14: hard per-parameter / per-expert trust-region projection around
  `θ_0` (`0 %` idle decay + strict active bound), active-only sparse AdamW, gentler `lr`/steps, and fresh
  `θ_0` functional anchors; see [the N13 decoupled anchor decay report](docs/reports/persistent_learning_n13.md).
- N14 (hard \(L_\infty\) trust-region `--anchor-clip`, active-only `--sparse-adamw`, periodic fresh \(\theta_0\)
  `--anchor-refresh`, & gentle step budget — zero-drift `21–40 %` slow-weight retention across `256` Wikipedia
  articles): across 14 zero-retraining runs (`0 B` extra storage, commit `dc20fd3`), combining `--anchor-clip
  0.005`, `--sparse-adamw` (alone lifting `Q1 +51 %` and early-half `slowAll +73 %` over dense AdamW),
  `--anchor-refresh 16`, and a `2×`-cheaper gentle budget (`lr = 5e-5, steps = 6, α = 0.75`, flat `KL =
  0.007 → 0.007`) eliminates N13's drift completely while unlocking massive persistent `SlowMoE` memory
  everywhere. On `128E` authentic English Wikipedia (`nt-enwiki`), `w64` reaches **`η(end) = 0.454` /
  `slowAll = +0.404` (`12.6×` N12)** with negative forgetting (**`lost = −0.28`**, `Q1..Q4 = +0.424/+0.469/
  +0.414/+0.507`), `sDrf = +0.0001`, `ctxD = −0.0016`, `netRawM0 = −0.00933` BPB (`5.5×` N12), and `body_first
  dRec = −0.0642` BPB; over **`256` authentic Wikipedia articles (`2,080` docs)**, `blk` hits **`η(end) =
  0.249` / `slowAll = +0.209` (`14.9×` N12)**, `Q1 = +0.212` (`19×` N12), `sDrf = +0.0000`, `netRawM0 =
  −0.00503` (`finA < FM`), and `int` hits **`η(end) = 0.219` / `slowAll = +0.177` (`35×` N12)**, `lost = 0.08`,
  `Q1 = +0.268` (oldest quartile highest!), `sDrf = −0.0001`, beating `FM` on both `pLat` and `finA`. On
  `64E` WikiText-103 (`256` articles), `blk` / `int` reach **`η(end) = 0.439 / 0.455`** (`9.5× / 11.4×` `FM`),
  **`slowAll = +0.360 / +0.385`**, **`Q1 = +0.341 / +0.411` (`26×` `FM`)**, `sDrf = −0.0016 / −0.0010`,
  `ctxD = −0.0017 / −0.0014`, and `netRawM0 = −0.00617 / −0.00593` BPB (all-time best `finA` and interleaved
  `pLat`); see [the N14 trust-region & sparse-AdamW report](docs/reports/persistent_learning_n14.md).
- N15 (`1,024`-article / `16.8 MB` zero-leakage stress test, two-timescale `FastMem` handoff `gnt + rel95`,
  full 3-schedule proof, & sub-factor ablations): across 13 zero-retraining runs on `128E` authentic English
  Wikipedia (`0 B` extra storage, commit `fda58dd`), **scaling `4×` further to `1,024` strictly unseen Wikipedia
  articles (`8,224` docs / `16.8 MB`, `--shard-offset 20`)** beats `0`-FLOP `FastMem` **`4.1×` on `blk`
  (`η(end) = 0.175` vs `0.043`, `slowAll = +0.123`, `Q1 = +0.164`, `sDrf = +0.0008`, `netRawM0 = −0.00268`)**
  and **`5.5×` on `int` (`η(end) = 0.249` vs `0.045`, `slowAll = +0.200`, `lost = −0.09`, `Q1 = +0.290`,
  `netRawM0 = −0.00143`)**. Pairing `clip005-sp-gnt` with **`FastMem` release handoff (`rel95`)** achieves a
  strict Pareto win on every raw-BPB, drift, and plasticity metric — lifting `w64` `slowAll` to `+0.407`,
  `netRawM0 = −0.00964`, `finA = 1.3178` (`−0.0078` vs `FM`), `sDrf = −0.0001`, `drf = −0.0005`, `Π = +0.0163`;
  and on `w256` eliminating `M`-saturation drift (`drf: +0.0020 → −0.0008`, `sDrf = −0.0004`, `ctxD = −0.0004`),
  beating `FM` on `pLat` (`1.3213`), `bf1A` (`1.6619`), and all-time best `finA` (`1.3337`), restoring `Π =
  +0.0146` (`≈ FM`), while holding `slowAll = +0.199`. Completing the 3-schedule proof on `w256`, **`spaced`**
  hits `η(end) = 0.247` (`3.4×` `FM`), `lost = −0.02`, `slowAll = +0.204`, `sDrf = −0.0002`, and doubling
  cadence (`--consolidate-every 2`) lifts `w256` `blk` to **`η(end) = 0.344` / `slowAll = +0.306` / `Q1 =
  +0.286` / `netRawM0 = −0.00667`**. Controlled `w64` ablations prove `--anchor-refresh 16` cuts `sDrf` `17×`
  (`+0.0017 → +0.0001`), `α = 1.00` matches `α = 0.75` at zero drift (`netRawM0 = −0.00945`), and `lr = 8e-5`
  breaks `50 %` retention (`η(end) = 0.517`, `slowAll = +0.483`) at mild drift (`sDrf = +0.0027`); see
  [the N15 1,024-article & handoff report](docs/reports/persistent_learning_n15.md).
- N16 (sub-`1.14` BPB `256`-expert Hybrid `SlowMoE` & zero-drift `1,024`-article two-timescale continual
  learning): across 13 runs (commit `8a561c0`), scaling `SlowMoE` to **`256 × 2 × 128` (`145.1M` params,
  `0.78 %` active)** over `144k` steps (`0.80` epochs on `360k` unique authentic English Wikipedia articles,
  `wd = 0.08`, `lr = 7e-4`) sets an **all-time AHLM perplexity record of `val = 1.1397` BPB (`best_val =
  1.1397`, zero overfitting, `−0.1155` BPB below `n12-128E`, `−0.0546` BPB below prior all-time record)**
  with healthy `FastMem` (`18×` `β_h/b` selectivity). On `n12-128E` (`w256`, `0 B` extra), combining
  `ev2 + rel95 + α = 1.00` achieves **strict Pareto dominance over `FastMem` across all 3 schedules
  (`blk` / `int` / `spc`)**: `slowAll = +0.287 / +0.266 / +0.316`, `Q1 = +0.262 / +0.332 / +0.261`,
  all-negative `sDrf` (`−0.0004..−0.0011`), `drf` (`−0.0007..−0.0014`), and `ctxD` (`−0.0018..−0.0025`),
  record `netRawM0 = −0.00729..−0.00788`, `finA = 1.3308–1.3317` (`−0.0056..−0.0065` vs `FM`), and better
  plasticity `Π` than `FM`. Across **`1,024` strictly unseen Wikipedia articles (`8,224` docs / `16.8 MB`,
  `--shard-offset 20`)**, `rel95` cures N15's `M`-saturation drift (`128E` `blk` `drf: +0.0060 → −0.0008`,
  `sDrf = −0.0005`, `netRawM0 = −0.00390`, strictly beating `FM` on `pLat`, `finA`, `bf1A`, and `Π`), while
  **`256E` beats `128E` on the exact same `1,024` articles at `−0.113` BPB lower absolute perplexity
  (`finA = 1.2357` vs `1.3479`) AND higher retention in all 4 quartiles (`η(end) = 0.147` vs `0.114`,
  `slowAll = +0.136` vs `+0.121`, `Q1 = +0.121` vs `+0.098`, `1.93×` `body_first` gap `+0.0310` vs
  `+0.0161`)**; see [the N16 256-expert & 1,024-article handoff report](docs/reports/persistent_learning_n16.md).
- N17 (GPU speedups, out-of-domain continual transfer across arXiv/code/books with `< 0.0085` BPB Wikipedia
  forgetting, & generative recall evaluation): commits `f0da477`, `d83c8b3`, and `20c997c` add zero-sync
  grouped FP16 Tensor-Core `SlowMoE` kernels, `O(L)` KV-cached `B-det` decoding (`96.5×` fewer dream-generation
  FLOPs: `2,941.2 TF → 30.5 TF`), VRAM-adaptive probe batching, and fused dual RMSNorm — cutting Colab L4
  `256E` `w256` consolidation wall time **`4.57×`** (`4,078 s → 892 s`) and `FastMem` eval **`2.69×`**
  (`507 s → 188 s`). Across **13 zero-retraining runs + 39 recall suites** on `n16-bdet384-hmoe256-enwiki-144k`
  (`0 B` stored), `SlowMoE` consolidation (`ev2 + rel95 + α = 1.00`, `clip = 0.005`, `sparse-adamw`) transfers
  directly to **3 completely unseen non-Wikipedia domains (`256` worlds / `2,080` docs each)**: slashing OOD
  control BPB by **`−0.437` on arXiv**, **`−0.274` on Python code**, and **`−0.061` on PG-19 books** while
  holding **held-out English Wikipedia forgetting (`256` unseen windows, `M = 0`) to `+0.0073..+0.0085` BPB
  (`< 0.73 %`, `32×–57×` adaptation-to-forgetting ratio)**, AND delivering strong world-specific rare-entity
  retention (`bf1_net = −0.036..−0.150` BPB, `17×–80×` `FastMem`, while `FastMem`-only saturates to `η ≈ 0`
  on every domain). In `ahlm-bench recall` (`M = 0`, `FastMem` wiped), `slow` consistently wins **zero-context
  rare-word completion (`Task B`)** across all 4 domains and all 4 quartiles (`bf1_top1`: `+1.19 pp` EnWiki,
  `+2.49 pp` arXiv, `+4.95 pp` code, `+1.49 pp` books; `word_exact`: `+0.23..+0.87 pp`) and acquires OOD
  generative syntax (LaTeX `$\displaystyle`, Python `(self)`/`return`, code `g4: 26.0 % → 62.6 %`), while
  honestly exposing the **recognition-vs-free-recall gap (`Task A`)**: open-ended world-specific recall from
  8-byte opaque tags (`#NNNNNN\n`) sits at `netRec ≈ 0.00 %` across all regimes and title-cued (`48 B`) recall
  shows only marginal lift above `base` — identifying surprise-weighted / fact-focused consolidation and
  content-addressable cue binding as the N18 frontier; see
  [the N17 OOD transfer & generative recall report](docs/reports/persistent_learning_n17.md).
- N18 (free-recall ablations & sequential 4-domain lifelong learning `EnWiki → arXiv → Code → Books` over
  `1,024` worlds / `8,224` docs): across 11 zero-retraining runs on `n16-bdet384-hmoe256-enwiki-144k` (commit
  `f6085d6`), adding **`--consolidate-on-intro` (`0 B` stored)** fixes the `blocked` parity blind spot (where
  `--consolidate-every 2` skipped 100 % of `doc 0` intro docs) and achieves a **strict universal Pareto win**
  over N17 (`η(end): 0.353 → 0.380`, `slowAll: 0.388 → 0.407`, `bf1A: 1.5010 → 1.4906`, EnWiki forgetting
  `+0.0035 → +0.0032`, greedy `48 B` recall `hits: 1.02 base / 1.03 N17 → 1.14`, `any_hit: 60.9 % → 64.5 %`,
  `lcs: 23.6 → 24.9 B`). Controlled ablations decisively falsify surprise-thresholding (`--surp-thresh 1.5`
  breaks probability calibration, halving `slowAll` to `0.201` and raising drift `7×`), wider `clip`
  (`0.015–0.025` degrades both drift and free recall), and synthetic title-cue stitching (`--cur-title-cue`
  corrupts byte-48 syntax transitions). On the **`1,024`-world (`16.8 MB`) 4-domain lifelong stream**
  ([build_n18_multidomain.py](scripts/build_n18_multidomain.py)), **`0 B` interleaved `SlowMoE`** proves the
  `256`-expert model has full capacity to hold **all 4 domains simultaneously** (`η(end) = 0.799`, `slowAll =
  0.730`, `lost = 0.04`, `finA = 1.6094` vs `FM 1.7804`, `arXiv −0.438`, `Code −0.203`, `Books −0.048` BPB,
  held-out EnWiki forgetting only **`+0.0049` BPB = `+0.42 %`**), while **strict sequential `EnWiki → arXiv →
  Code → Books`** preserves EnWiki (`+0.0070` BPB forgetting) and Phase-4 Books plasticity (`−0.062`) but
  reveals **OOD-to-OOD backward forgetting** (`arXiv` erodes `−0.398 → −0.075` = `81 %`, `Code` erodes `−0.256 →
  −0.124` = `50 %`, `lost = 0.94`) caused by `anchor_refresh` drawing 100 % of anchors from Wikipedia-only
  $\theta_0$ — pointing directly to N19 dual-anchor self-distillation ($\theta_0$ + rolling $\theta_{\text{self}}$
  REM anchors) and per-expert stiffness; see
  [the N18 free-recall & 4-domain lifelong report](docs/reports/persistent_learning_n18.md).
- N19 (curing sequential OOD-to-OOD backward forgetting at `0 B` + 3-timescale hybrid CLS for verbatim free
  recall): across 7 zero-retraining L4 runs on `n16-bdet384-hmoe256-enwiki-144k` (commit `a43a3a3`), combining
  **EWC-lite per-expert displacement stiffness** (`--expert-stiff 6.0`, GPU kernels `moe_expert_stiffness` +
  `moe_adamw_stiff`) with **dual-anchor contrastive REM self-distillation** (`--self-anchor-frac 0.50
  --self-anchor-cfg 1.5`, drawing 50 % immutable $\theta_0$ anchors + 50 % contrastive `f(θ_self,0)` vs
  `f(θ_0,0)` REM dreams that spontaneously dream LaTeX + Python + Books at `0 B` stored) **cures sequential
  OOD-to-OOD backward forgetting on `nt-seq4-w1024` (`EnWiki → arXiv → Code → Books`, `1,024` worlds / `16.8 MB`)**:
  **arXiv end-of-stream retention jumps `4.2×` (`20 % → 84 %`, `−0.0990 → −0.3218` BPB)**, **Code retention jumps
  `51 % → 92 %` (`−0.1269 → −0.1602` BPB)**, EnWiki stays net-positive (`−0.0014` BPB, `bf1_net = −0.0391` =
  `100 %` of interleaved ceiling), **held-out EnWiki forgetting drops to `+0.0045` BPB (`+0.39 %`; `+0.0030`
  under `stiff6` alone — lower than the interleaved control `+0.0049`!)**, `slowAll (M=0)` more than doubles
  (`0.206 → 0.467`), `η(end)` jumps `2.85×` (`0.232 → 0.662`), and mean 4-domain gain reaches `−0.1306` BPB
  (`76 %` of the interleaved ceiling `−0.1724`). Pairing `SlowMoE + FastMem` with a compact LRU
  **`EpisodicStore`** ([episodic.zig](src/model/episodic.zig), `16–66 KB` honestly counted in `stored_bytes`)
  solves verbatim free recall with **super-additive synergy (`hybrid > epi` and `hybrid > slow`)**: on unseen
  EnWiki (`66 KB`), **100 % tag-free content-addressable `cue=48 B`** hits **`98.7 %` retrieval precision** and
  lifts `hybrid` to **`1.61` word hits (`+58 %` over `base`, `+0.12` above `epi`)**, **`76.6 %` any-hit**
  (`+5.5 pp` above `epi`), and `28.8 B` LCS; tag-addressed `body_first` reaches **`bf1 = 1.3387`, `72.30 %`
  Top-1, `32.69 %` exact unseen entity spelling (`+7.43 pp` over `base`)**; and **tag-only `cue=8 B`** breaks the
  N17/N18 `0.00 %` barrier (`+0.37 %` net recall, `1.36` hits, `66.0 %` any-hit). On `nt-seq4-w1024`, budgeted
  `epi256` (`66 KB`, Q1–Q3 evicted) proves full 3-timescale CLS complementarity (`hybrid` retains `SlowMoE` on
  evicted EnWiki/arXiv/Code + exact recall on cached Books, beating both `slow` and `epi`), while full tag-free
  `epi1024` (`98.7 %` precision across 1,024 worlds) reaches **`1.90` hits (`3.52× base`)** and **`31.4 B` LCS**,
  beating `epi` on all three OOD domains; see
  [the N19 lifelong retention & hybrid CLS report](docs/reports/persistent_learning_n19.md).
- N20 (6-phase multi-pass lifelong revisit, thresholded/quartic stiffness, `slow_epi` gating & neural embedding
  retrieval Task D): across 6 zero-retraining L4 runs on `n16-bdet384-hmoe256-enwiki-144k` (commit `dcbffd3`),
  the new **6-phase multi-pass revisit benchmark `nt-revisit6-w768`** ([build_n20_revisit.py](scripts/build_n20_revisit.py):
  `EnWiki₁ → arXiv₁ → Code₁ → Books₁ → arXiv₂ → Code₂`, `768` worlds / `6,168` docs, with `arXiv₂`/`Code₂`
  100 % disjoint unseen papers/repos) proves **zero-shot forward transfer (`−0.1235..−0.1258` BPB on `arXiv₂`
  opening intros after 2,048+ non-arXiv docs)** and **cumulative positive backward refresh**: under `0 B`
  `dual50-stiff6`, `arXiv₁` retains `86 %` through `Code₁+Books₁`, jumps to **`−0.3848` (`115 %` of its original
  peak!)** on `arXiv₂`, and holds **`95 %` (`−0.3640`)** through `Code₂`, `Code₁` refreshes to **`118 %`
  (`−0.1753`)**, **`Books₁` shows zero forgetting across both revisit phases (`109 %` retained)**, and `EnWiki₁`
  stays net-positive (`−0.0022`, held-out EnWiki forgetting only **`+0.0042` BPB = `+0.36 %`**) after 5 OOD
  phases (`lost: 0.52 → 0.11`, `Mean6: −0.1686 → −0.1895`); combining the N20 sharp quartic wall
  (`--expert-stiff 12 --expert-stiff-thresh 0.25 --expert-stiff-power 4`) + `epi256` + `--epi-gate-fm` reaches a
  new **`Mean6 = −0.1938` BPB** record (`arXiv₁ −0.3759`, `arXiv₂ −0.4001`, `Books₁ −0.0340`). On `nt-seq4-w1024`,
  thresholded/quartic stiffness sets new `0 B` records (`Mean4 = −0.1318`, `arXiv 85 %`, `Code 93 %`, `slowAll =
  0.478`), while `expert_stiff_free_frac = 0.00` shows all 768 experts receive traffic over 8,224 docs. On unseen
  EnWiki (`66 KB`), `--epi-gate-fm` (`slow_epi`) hits a new **tag-free `cue=48 B` record (`1.71` word hits,
  `+68 %` over `base`, `+0.22` above `epi`, `77.3 %` any-hit, `29.8 B` LCS, `η(end) = 0.773`, `lost = 0.10`)**.
  Two clean falsifications guide future work: (i) `slow_epi (M=0)` proves the 4-domain `cue=8 B` arXiv drop
  (`0.19` vs `epi 1.07`) stems from `SlowMoE` (`θ_end`) rather than `FastMem` `M_end`; (ii) Task D proves frozen
  `B-det` chunk embeddings (`embed`, `int8` centered cosine) carry `15×–38×` above-chance cross-paragraph semantic
  signal (`5.9–7.0 %` EnWiki, `1.8–3.8 %` 4-domain) but need a contrastive InfoNCE projection head to control
  false positives (`fp = 100 %` vs lexical `content` `98.7 %` precision / `6.2 %` FP); see
  [the N20 multi-pass revisit & semantic retrieval report](docs/reports/persistent_learning_n20.md).
- N21–N34 (contrastive & chunk MaxSim keyers, `AddonMoE`, `14.4×` dream amortization, `339.1M` scale-up,
  10-domain / 6-script multilingual adaptation, and 100% tag-free continual QA & belief revision):
  - **Interference-free episodic interpolation & belief revision (N21–N23):** `--epi-delta-alpha 0.25`
    (`θ_0 + α Δθ`) cures episodic interference completely; `--revision-unstiff 0.75 --revision-unlearn 2.0`
    suppresses superseded stale facts (`0.0 %` stale win rate, `dEnW +0.0001`); `ent_sem` and `1024d`
    `lo_hi` + `K = 6` ColBERT MaxSim chunk keyers lift cross-paragraph Task D recall `5–11×` (`< 10 %` FP).
  - **Near-ceiling 4-domain / 6-phase scaling & GPU efficiency (N24–N30):** Surprisal-gated z-score
    `AddonMoE` + `--dream-refresh 16` (`14.4×` faster dreaming) + SM-saturated KV-decode pushes `145M`
    sequential 4-domain learning to **`98.5 %` of the interleaved ceiling (`Mean4 = −0.1697`,
    `dEnW +0.0049`)** and scales `2.34×` to **`339.1M` `n28` (`val = 1.1214` BPB in `8.39 h` on 1×L4)**,
    reaching `AbsBPB 1.5794` on 4-domain and proving `0 B` `SlowMoE` across **10 domains and 6 UTF-8
    scripts** (`AbsBPB 1.9602`, `dEnW +0.0065`).
  - **`cur`-only UTF-8 `AddonMoE` & 100% tag-free `512w`/`256w` continual QA (N31–N34):** Isolating
    UTF-8-gated `AddonMoE` strictly to live `cur` doc slices (OFF on self-generated `dream`/`anchor` rows)
    eliminates Latin dream-loop collapse (`dEnW` drops `51×` to `+0.0108`) and sets all-time records on
    **10-domain / 6-script (`AbsBPB 1.9433`, `Mean10 −0.1645`, beating `SlowMoE`-only on all `9/9` OOD
    domains with `83–100 %` ret on `8/9` domains)** and **6-phase revisit (`AbsBPB 1.6059`)**. On
    downstream continual QA (`n31-n28-qa-sft`), `512` unseen SQuAD `val` worlds achieve `−0.1275` BPB at
    `dEnW +0.0003` with strictly causal 100% tag-free `mv_sem` reaching **`EM 11.05 %` (`86.8 %` of oracle
    `#tag` gain)**, and `256`-world paraphrased belief revision achieves **`+1.0025` BPB override margin**
    (`99.7 %` stable, `dEnW +0.0005`, `34.38 %` tag-free `embed` EM, `64.1 % / 0.0 %`-stale `mv_sem`).
    See the consolidated synthesis ([persistent_learning_summary.md](docs/reports/persistent_learning_summary.md))
    and individual reports:
    [N21](docs/reports/persistent_learning_n21.md) · [N22](docs/reports/persistent_learning_n22.md) ·
    [N23](docs/reports/persistent_learning_n23.md) · [N24](docs/reports/persistent_learning_n24.md) ·
    [N25](docs/reports/persistent_learning_n25.md) · [N26](docs/reports/persistent_learning_n26.md) ·
    [N27](docs/reports/persistent_learning_n27.md) · [N28](docs/reports/persistent_learning_n28.md) ·
    [N29](docs/reports/persistent_learning_n29.md) · [N30](docs/reports/persistent_learning_n30.md) ·
    [N31](docs/reports/persistent_learning_n31.md) · [N32](docs/reports/persistent_learning_n32.md) ·
    [N33](docs/reports/persistent_learning_n33.md) · [N34](docs/reports/persistent_learning_n34.md).
- Open research frontiers (N35+): (1) z-calibrated multi-retriever score fusion + QA-trained neural keyer
  for `> 90 %` tag-free Task B precision at `512–1,024` worlds; (2) multi-hop / compositional continual QA
  (`HotpotQA` / multi-fact chaining); (3) scaling base pretraining beyond `< 1` epoch English Wikipedia
  (`1B` / multilingual / instruction-tuned base).
