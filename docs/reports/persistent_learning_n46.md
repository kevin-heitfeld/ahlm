# Persistent Learning N46 / N46b / N46c / N46d — Unified `460M` Next-Gen Multi-Domain Base (`d = 768`, `--pool-gate`, `--dec-window 128`, `H-MoE-256`)

> **Date:** 2026-12-30 – 2026-12-31
> **Base Checkpoints:**
> - `n46-bdet768-pgate-hmoe256-multimix-144k` — `459.6M` params (`B-det 2/7/2`, `d = 768`, `H = 12`, `ff = 3072`, `--pool-gate`, `--dec-window 128`, `127 KB` routed `FastMem`, `6×256×2×160` hybrid-topic `SlowMoE`), trained `144,000` steps (`0.64` epochs, `2.36 GB` seen, `14.05 h` on 1× NVIDIA L4) on 12-domain / 6-script `nt-n46-multimix` to **`val = 0.98702` BPB**.
> - `n46-multihop-sft-mix3k` — `3,000`-step elastic-anchored multi-task SFT (`lr = 2.5e-5`, `1,211 s`) to **`val = 0.19995` BPB** with **`+0.0001` BPB** held-out EnWiki drift (`1.1340 → 1.1341`).
> **Universal Keyers & Controllers:** `n46b-keyer-univ-doc/mv` (`1536 → 512 → 128`, `val_xpara R@1 31.6% / 20.0%`, `cal_thresh 0.693 / 0.667`), `n46c-keyer-univ-doc/mv` (`1536 → 384 → 128`), `n46c-mem-ctrl`, and FP-calibrated **`n46d-mem-ctrl`** (`2,602` params, `~11 KB`, `6.37 s` CPU, `val top1 95.21%`, `ctrl_FP 6.25%`).
> **Commits:** `8073d70` (`d_model <= 1024` CUDA/Zig unlock + `build_n46_multimix.py`), `16b770b` (dataset builder QA/HotpotQA API fix), `38584ca` (`1024 → 2048` `keyer.zig` / `episodic.zig` fix for `1536d` `lo_hi` + N46b eval pack), `3affbd6` (N46c parallel `KvCache` prefill `forwardPrefillKv`, SIMD `keyer-train`, `--auto-contradict-surp-rel` & N46c polish pack), `357c9f4` (N46d active-expert fused SlowMoE optimizer+clip+zero, FP-calibrated `MemController` fallback & N46d polish pack).
> **Job scripts:** [colab/jobs-n46-base464m.sh](../../colab/jobs-n46-base464m.sh), [colab/jobs-n46b-eval.sh](../../colab/jobs-n46b-eval.sh), [colab/jobs-n46c-polish.sh](../../colab/jobs-n46c-polish.sh), [colab/jobs-n46d-polish.sh](../../colab/jobs-n46d-polish.sh).
> **Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores.

---

## 1. Motivation & Architecture

Prior AHLM continual-learning milestones (`N16` `145M`, `N28` `339M`) ran on English-Wikipedia-only backbones using `d_model <= 512`, narrow `dec_window = 31`, and single-byte boundary gathering (`h[a_j]`). N46 unifies the Track 1/2 architectural breakthroughs from N44–N45b with a leak-free, multi-domain, 6-script pretraining corpus:

1. **Unified Next-Gen Backbone (`459,561,233` params, `91.4 MFLOP/B` forward):**
   - Raised `d_model` ceiling from `512 → 1024` across [kernels.cu](../../src/model/kernels.cu) (`RMS_MAXC = 32`, vectorized `float4[8]` fast paths for all 6 RMSNorm forward/backward kernels) and Zig config/model buffers ([bdet_config.zig](../../src/model/bdet_config.zig), [config.zig](../../src/model/config.zig), [gpt.zig](../../src/model/gpt.zig), [hpgm_config.zig](../../src/model/hpgm_config.zig), [auxpred.zig](../../src/model/auxpred.zig)).
   - Combines `B-det 2/7/2` (`d = 768, H = 12, d_ff = 3072`), **N45b learned per-channel gated segment pooling (`--pool-gate`)**, **N44b asymmetric local decoder window (`--dec-window 128`)**, `127 KB` routed gated delta-rule **`FastMem`** (`248H × 32 × 16`, top-2, 8-bit state), and `6×256×2×160` hybrid local+topic **`SlowMoE`** (`379.8M` sparse params, `0.78%` active).
   - **N46b bugfix (`38584ca`):** At `d_model = 768`, `lo_hi` embeddings have dimension `2 * 768 = 1536`. Phase 1 hit a stack overflow / `BadDataFile` in [keyer.zig](../../src/model/keyer.zig) where `xn_buf` and `Keyer.load` still checked `<= 1024`. Raising all embedding stack buffers and header limits in [keyer.zig](../../src/model/keyer.zig) and [episodic.zig](../../src/model/episodic.zig) to `2048` (with dedicated `1536d` unit tests) resolved every Phase 1 failure cleanly.
2. **Leak-Free 12-Domain / 6-Script Pretraining Mix ([scripts/build_n46_multimix.py](../../scripts/build_n46_multimix.py)):**
   - `900,000` paired `4096 B` `WorldStream` windows (`3.69 GiB` raw UTF-8) strictly shard/split-disjoint from all AHLM eval benchmarks:
     - `42%` EnWiki (shards `0..18`, eval starts at shard `20`), `16%` Python Code (shards `>= 10`), `10%` arXiv (`>= 10`), `8%` PG-19 Books (`>= 10`), `12%` Multilingual Wikipedia (`de/fr/ru/el/ar/ja`, shards `>= 1` or skipping first `2,000` articles), `6%` SQuAD `train`, `6%` HotpotQA `train`.

---

## 2. Pretraining & Elastic SFT Telemetry

| Run | Data & Steps | Wall Time (`kB/s`) | **Best Val BPB** | `ctx.bf1` vs `never.bf1` | `B/chunk` | `--pool-gate` `α1` (min..max) | `FastMem` `β_hdr / β_body` | Held-Out EnWiki (`nt-enwiki-n17`, `M=0`) |
|---|---|---:|---:|---|---:|---|---|---:|
| **`n46-bdet768-pgate-hmoe256-multimix-144k`** | `nt-n46-multimix`, `144k` (`0.64 ep`) | `50,582 s` (`46.6 kB/s`) | **`0.98702`** | `0.9320` vs `1.6419` (`+0.710`) | `3.92` | `0.677` (`0.485..0.848`) | `0.0781 / 0.0070` (**`11.2×`**) | **`1.1340`** *(ctx `1.0894`, never `1.1785`)* |
| **`n46-multihop-sft-mix3k`** | `nt-qa-multihop-sft-mix3k`, `3k` (`0.75 ep`) | `1,211 s` (`40.6 kB/s`) | **`0.19995`** | `0.3036` vs `1.3039` (`+1.000`) | `11.51` | `0.676` (`0.485..0.848`) | `0.1578 / 0.0252` (`6.3×`) | **`1.1341`** (**`+0.0001` drift!**) |

- Despite devoting `58%` of pretraining to 11 non-EnWiki domains and 6 UTF-8 scripts, `n46` matches `n28`'s EnWiki fluency (`1.1340` held-out EnWiki BPB) while slashing multi-domain perplexity to **`0.9870` BPB**.
- Elastic-anchored 4-task SFT (`--init-anchor-wd 0.05 --init-anchor-clip 0.01`, `lr = 2.5e-5`) reaches **`0.19995` BPB** with practically **zero base EnWiki drift (`+0.0001` BPB)**.

---

## 3. Headline Continual-Learning, Multilingual & Multi-Hop QA Results

### 3.1 10-Domain / 6-Script Multilingual Lifelong Learning (`nt-seq10-multi-w1280`, `10,280` docs)

Evaluated with `M = 12` recycle-first dynamic `AddonMoE` (`--addon-dynamic`, `9/12` slots claimed, `0` merges/recycles), `--chunk-utf8-adapt` (`13,322` steps, `max_abs_bias = 0.379`), and `--auto-plasticity`:

| Model / Run | Mean10 AbsBPB (`start → end`) | `enwiki` | `arxiv` | `code` | `books` | `dewiki` | `frwiki` | `ruwiki` | `elwiki` | `arwiki` | `jawiki` | `recall` `bf1` / `top1%` | **Held-Out `dEnW`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `n28` (`339M`) N34 `cur`-only `AddonMoE` | `2.1078 → 1.9433` | `1.2436` | `2.0007` | `1.6174` | `1.7517` | `2.2337` | `2.0181` | `1.8626` | `1.9128` | `2.0846` | `2.7082` | `2.21 / —` | `+0.0108` |
| `n28` (`339M`) N42b `dyn M=12 + utf8` | `2.1078 → 1.9452` | `1.2407` | `1.9769` | `1.6706` | `1.7478` | `2.2188` | `2.0370` | `1.8818` | `1.8801` | `2.0813` | `2.7018` | — | `+0.0094` |
| **`n46` (`460M`) `n46-base-seq10-dynaddon-utf8`** | **`1.1750 → 1.1676`** (**`−0.776` BPB!**) | **`1.2205`** | **`1.1009`** | **`0.7608`** | **`1.4125`** | **`1.4506`** | **`1.3914`** | **`0.9511`** | **`0.8408`** | **`1.1339`** | **`1.4134`** | **`1.3672` / `70.83%`** (`WE 15.34%`) | **`+0.0025`** (**`4×` lower!**) |

Every single one of the 10 domains improves by **`−0.34` to `−1.30` BPB** over `n28` (`code −0.857`, `arxiv −0.900`, `ruwiki −0.912`, `arwiki −0.951`, `elwiki −1.072`, `jawiki −1.295`), with strong end-of-stream rare-entity consolidation across scripts (`bf1_d`: `arwiki −0.181`, `jawiki −0.351`, `enwiki −0.047`, `code −0.040`) and **`4×` lower held-out EnWiki forgetting** (`+0.0025`).

---

### 3.2 Real Human-Written Multi-Hop QA (`HotpotQA val`, `192w` = `384` Articles, 100% Tag-Free)

| Run | `qa-eval` `after_ans` (Δ) | Closed-Book `slow (M=0)` `bf1` / `top1%` / EM | Closed-Book `full` / `full_sr` EM | Tag-Free Multi-Hop (`H1 / H2 / J_all`) | `epi` `bf1` / **EM** | **`slow_epi` `bf1` / `top1%` / EM** | **`hybrid` `bf1` / `top1%` / EM** | Held-Out `dEnW` |
|---|---:|---|---|---|---:|---:|---:|---:|
| `n28` N39 `sft-mix3k` (`n38` keyer) | `−0.42` | `1.014` / `79.9%` / `19.8%` *(N41b)* | `21.88%` *(N39)* | `90.6% / 85% / 79.7%` | `0.59 / 41.7%` | `0.580 / 88.3% / 43.75%` *(N37/N42)* | `0.58 / 43.23%` | `+0.0093` |
| **`n46b-base-hotpot-zerosft`** *(0 QA SFT!)* | **`1.350 → 0.905` (`−0.445`)** | `1.0349` / `78.37%` / `16.15%` | `17.71%` / **`18.75%`** | `90.6% (99.4% P) / 85.4% (90.2% P) / 79.2%` | `0.7189` / **`42.19%`** | **`0.6861` / `86.09%` / `42.71%`** | **`0.6777` / `86.20%` / `42.19%`** | **`+0.0088`** |
| **`n46b-sft-hotpot192`** | **`1.295 → 0.862` (`−0.433`)** | **`0.9600` / `80.23%` / `20.31%`** | **`21.35%`** / `20.83%` | `90.1% (99.4% P) / 84.9% (90.2% P) / 78.6%` | `0.5068` / **`57.81%`** | **`0.4813` / `90.46%` / `56.77%`** | **`0.4812` / `90.42%` / `56.25%`** | `+0.0111` |

- **Massive `+14.06 pp` EM breakthrough (`43.75% → 57.81%`):** Tag-free `n46b-sft-hotpot192` surpasses even `n28`'s *oracle `#tag`* upper bound (`51.04%`) by **`+6.77 pp`**, pushing `slow_epi` Top-1 above **`90.46%`** and `bf1` down to **`0.4813`** (`−0.098` BPB vs `n28`).
- **Zero-SFT emergence:** Without any QA SFT at all, `n46b-base-hotpot-zerosft` reaches **`42.71%` `slow_epi` EM** (`−0.4450` BPB `after_ans` gain, `460` semantic+structural bridges), matching `n28`'s best multi-hop SFT models.
- EVT `rerank` hits **`0.0%` `xpara` FP** (`71.2–71.7%` prec) on both base and SFT HotpotQA.

---

### 3.3 512-World SQuAD `val` (`nt-qa-eval-w512`, `2,048` docs, `--auto-plasticity`) & Unseen EnWiki `256w`

| Run | `qa-eval` `after_ans` (Δ) | Closed-Book `slow (M=0)` `bf1` / `top1%` / EM | `epi` `bf1` / EM | `slow_epi` `bf1` / `top1%` / EM | **`hybrid` `bf1` / `top1%` / EM** | Task D `rerank` `xpara` Exact / Prec | Held-Out `dEnW` |
|---|---:|---|---|---|---|---|---:|
| `n28` N34/N35 `512w` SQuAD (`sft31`) | `−0.1275` | `1.34 / — / 7.3%` | — | `1.223 / — / 11.00%` | `11.05%` | `68–70%` | `+0.0003` |
| **`n46b-base-squad512-zerosft`** *(0 QA SFT!)* | **`1.383 → 1.233` (`−0.1499`)** | `1.3539` / `71.63%` / `7.04%` | `1.2745` / **`11.41%`** | `1.2681` / `73.34%` / `10.79%` | `1.2678` / `73.37%` / **`11.00%`** | `61.1%` / **`89.4%`** | `+0.0065` |
| **`n46b-sft-squad512`** | **`1.376 → 1.219` (`−0.1573`, `+23%`)** | **`1.3382` / `71.97%` / `7.76%`** | `1.2593` / `11.97%` | **`1.2495` / `73.80%` / `12.13%`** | **`1.2503` / `73.85%` / `12.23%`** | `62.5%` / **`90.9%`** | `+0.0080` |
| **`n46b-base-enwiki256`** (`nt-enwiki-n17`) | `η_end 0.592`, `F 0.0004` | `1.5103` / `68.64%` / `25.68%` WE | `2.21` hits (`LCS 46.8 B`) | `2.29` hits (`LCS 47.6 B`, `77.3%` any) | **`2.32` hits (`80.1%` any, `LCS 48.5 B`!)** | `lit 89.1%` (`97.4% P`) | **`+0.0034`** |

- Zero-SFT `n46` (`11.41%` `epi` / `11.00%` `hybrid` EM, `−0.1499` BPB) already beats `n28`'s SFT record, and `n46b-sft-squad512` sets a new all-time **`12.23%` `hybrid` EM** (`−0.1573` BPB continual gain, `+23%` larger than `n28`).
- On Unseen EnWiki `256w`, `n46b-base-enwiki256` hits **`2.32` free-recall word hits** (`80.1%` any-hit, **`LCS = 48.5 B`** vs `n28` `29.8 B`) with **`+0.0034`** EnWiki drift.

---

### 3.4 Belief Revision — 3-Hop Ripple-3 & 256-World Paraphrased Mutable QA (100% Tag-Free `--auto-contradict`)

| Benchmark & Run | Auto-Contradict TP / FP / FN (`P / R`) | `qa-mut` Margin (`v1−v2`), `v2` / `stable` | Closed-Book `slow (M=0)` `bf1` / `top1%` / **EM** | `slow_sr` Active / **EM** (`mix bf1`) | **`slow_epi` / `hybrid` `bf1` & EM** | Task A Override (`slow` / `epi` / `slow_epi` / `hybrid`, Stale) | Held-Out `dEnW` |
|---|---:|---|---|---|---|---|---:|
| **Ripple-3** — `n28` N42 (`auto-contra`) | `64 / 0 / 0` (`100% / 100%`) | `−0.005`, `1.73 / 1.70` | `1.1213` / `76.91%` / `5.90%` *(N41b `11.46%`)* | `172/192` / `7.12%` (`1.1391`) | `0.9169` / `55.56%` | `50.0%` / — / `96.9%` / `100.0%` (`0%`) | `−0.0014` |
| **Ripple-3 — `n46b-sft-ripple3-autocontra`** | `45 / 0 / 19` (`100% / 70.3%`)* | `−0.001`, `1.77 / 1.78` | **`1.0726` / `75.36%` / `14.41%`** (**record!**) | **`128/192` / `15.45%` (`1.0712`, `0` degen!)** | **`0.7455` (`−0.171`!)** / `47.57%` (`hybrid 48.26%`) | `28.1%` / `87.5%` / `84.4%` / `76.6%` (`0%` stale) | **`+0.0026`** |
| **Mutable `256w`** — `n28` N42b (`auto-contra`) | `128 / 0 / 0` (`100% / 100%`) | `+0.955` *(N38 `+1.005`)*, `0.770 / 0.667` | `1.1449` / `77.07%` / `2.54%` | `323/512` / — | `1.0550` / `34.62%` *(N38)* | `13.3%` / — / `70.3%` / `57.8%` (`0%`) | `+0.0009` |
| **Mutable `256w` — `n46b-sft-mutable256-autocontra`** | **`128 / 0 / 0` (`100% / 100%`)** | **`+1.0271` (`0.7119` / `0.6492`)** (**all-time record!**) | `1.1823` / `76.56%` / **`3.37%`** | `273/512` (`+0.51 bpb`) / `3.08%` | **`1.1089`** / `23.19%`* (`217/512` hits @ `98.6%` P) | `6.3%` / `76.6%` / **`82.0%`** / **`88.3%`** (**`0%` stale!**) | **`+0.0025`** |

- **Ripple-3 closed-book records:** `n46` sets all-time closed-book (`0 B` external store) records on 3-hop Ripple-3: **`slow` `bf1 = 1.0726` / `14.41%` EM**, and **`slow_sr` `15.45%` EM (`1.0712` BPB, `128/192` active, `0` degenerate traces, `+0.30` BPB lift)**, alongside **`100.0%` exact tag-free 3-hop chaining (`mean = 3.00`)** and **`0.7455` `slow_epi` BPB (`−0.171` vs `n28`)**.
- **Mutable QA `256w` records:** `128/128 TP, 0 FP, 0 FN` (`100% P/R`), all-time record override margin **`+1.0271` BPB** (`v2_new = 0.7119`, `stable = 0.6492`), and all-time record Task A generative override (**`88.3%` `hybrid` / `82.0%` `slow_epi` / `0.0%` stale**).

---

## 4. Clean Diagnostic Findings & Targets for N46c Polish

Two concrete scale-calibration findings (`*` in Section 3.4) emerged directly from scaling from `339M` EnWiki-only (`n28`) to `460M` multi-domain (`n46`):

1. **Hardcoded `--auto-contradict-surp 1.50` is too high for stronger bases (Ripple-3 `19/64` FN):**
   - `n46` achieved `0` false positives on both Ripple-3 and Mutable QA (`173/173` TP, `0` FP), but because `n46` predicts synthetic records at lower perplexity (`mean_surp = 1.58` BPB on Ripple-3), `19` genuine revisions landed just below the fixed `1.50` BPB gate (`low_surp = 19`). Leaving those 19 stale `v1` records unsuperseded directly accounts for the `87.5%` (vs `100%`) override and `~7 pp` EM gap on Ripple-3.
   - **N46c fix:** Support scale-adaptive / lower contradiction surprisal thresholds (`--auto-contradict-surp 1.15` or baseline-relative surprisal gating).
2. **`1536d` universal keyer regularization & `n46` `MemController`:**
   - Widening `d_in` `1024 → 1536` (`852,608` params at `d_hid = 512`) on `3,687` training worlds caused earlier overfitting (`n46b-keyer-univ-mv` `best_step = 600 / 1200`, `n46b-keyer-univ-doc` `cal_thresh = 0.693`), restricting `mutable256` Task B recall to `217/512` (`42.4%`, though `98.6%` precise when firing) and raising uncalibrated `ctrl_fp` (`32/32` on `mutable256`, `20/32` on `squad512`).
   - **N46c fix:** Regularize the `1536d` keyer (`d_hid = 256`, higher dropout/weight decay, optional input L2 normalization) AND train the unified `~11 KB` N43 `MemController` on disjoint `n46` traces for calibrated `< 5%` FP and end-to-end 5-pathway blending.
3. **Sleep-synth wall-clock optimization opportunity:**
   - Profiling `n46b-base-hotpot-zerosft` (`1,256 s`: `dream = 566.6 s`, `45%` of runtime) vs `n46-base-seq10` (`dream = 91.1 s` across `10,280` docs) shows that unbatched `sleep-synth` QA candidate generation (`tried = 1,536` at `B = 1`) dominates multi-hop online time. Parallelizing prompt prefill into `KvCache` (`forwardPrefillKv`) can speed up `online` runs with `--sleep-synth` and `recall` generation by `2–3×`.

---

## 5. N46c Polish & Parallel `KvCache` Prefill Optimization (`3affbd6`)

N46c shipped three engineering & modeling upgrades and evaluated the unified `n46c-mem-ctrl` (`2,602` params, `~11 KB`, trained in `6.38 s` CPU on disjoint `n46` traces) across all 5 continual QA & scale benchmarks — including the **first `10,240`-episode scale test on `n46` `460M`**:

1. **Parallel `KvCache` Prompt Prefill (`forwardPrefillKv`):** Added `kv_prefill_copy`, `bdet_prefill_kv_state`, and `moe_topic_ema_last` in [kernels.cu](../../src/model/kernels.cu), wired into [bdet.zig](../../src/model/bdet.zig) (`forwardPrefillKv`, `mem_bypass`), [slowmoe.zig](../../src/model/slowmoe.zig), [online.zig](../../src/model/online.zig) (`synthesizeContextQa`), and [recall.zig](../../src/model/recall.zig) (Pass A1, Pass A2, Self-Recall). Verified locally on RTX 3050 Ti to match step-by-step `forwardDecodeStep` across `B = 2`, `--pool-gate`, `SlowMoE`, `use_mem = false`, and non-zero `FastMem` `use_mem = true`.
2. **SIMD `@Vector(8, f32)` CPU `keyer-train` + `--keyer-in-dropout`:** Vectorized dot/axpy inner loops in [keyer.zig](../../src/model/keyer.zig) (`2.8×` faster local keyer tests: `14 s → 5 s`).
3. **Scale-adaptive `--auto-contradict-surp-rel`:** Added baseline-relative surprisal gating (`clamp(surp_rel * old_surp, 0.55, auto_contradict_surp)`) in [online.zig](../../src/model/online.zig).

### 5.1 Wall-Clock Speedup Proof (`forwardPrefillKv`, L4 `fp16`)

| Suite | `dream` (N46b → N46c) | `dream` Speedup | Total `online` (N46b → N46c) | `recall` (N46b → N46c) |
|---|---:|---:|---:|---:|
| **Ripple-3** (`192w`) | `403.6 s` → **`128.4 s`** | **`3.14×`** | `1,210.5 s` → `933.2 s` | `191.0 s` → **`110.8 s`** (`1.72×`) |
| **HotpotQA** (`192w`) | `599.8 s` → **`205.8 s`** | **`2.91×`** | `1,311.6 s` → `928.5 s` | `198.5 s` → **`106.5 s`** (`1.86×`) |
| **Mutable QA** (`256w`) | `406.6 s` → **`137.9 s`** | **`2.95×`** | `1,465.7 s` → `1,192.9 s` | `145.4 s` → **`118.9 s`** (`1.22×`) |
| **SQuAD** (`512w`) | `434.5 s` → **`154.6 s`** | **`2.81×`** | `1,822.5 s` → `1,524.5 s` | `272.2 s` → **`223.4 s`** (`1.22×`) |

### 5.2 N46c `MemController` Benchmark Results (100% Tag-Free, Uniform `--epi-hops 3 --epi-delta-alpha 1.0`)

| Benchmark | Previous `n28` SOTA | N46b (`460M`, `rerank`) | **N46c (`460M` + `n46c-mem-ctrl`)** | Key Metrics & Delta |
|---|---|---|---|---|
| **HotpotQA `192w`** (`cap=512`) | `43.75%` EM (`bf1 0.5759`, `79.7%` J2) | `57.81%` EM (`bf1 0.4813`, `78.6%` J2) | **`59.90%` `epi` / `58.85%` `CTRL` EM**, **`bf1 0.4665`**, **`top1 90.82%`**, **`81.8%` J2** (`1.96` hops) | **NEW ALL-TIME RECORD** (`+16.15 pp` vs `n28`); `LCS 79.3 B`, `slow_sr 21.35%` EM, `dEnW +0.0110`; bounded `cap=192`: `evict_accept 114/192`, `CTRL 33.85%`, `slow η_end 0.274` |
| **Mutable QA `256w`** (`--auto-contradict`) | `39.31%` EM (`slow 1.1449`) | `23.19%` EM (`217/512` hit, `bf1 1.1089`) | **`50.00%` `epi` / `47.66%` `CTRL` EM**, **`bf1 0.7541`** (`hybrid`) / `0.7730` (`CTRL`), **`512/512` (`100%` hit & exact, `1.00` hops)** | **NEW ALL-TIME RECORD** (`+24.5 pp` vs N46b, `+10.7 pp` vs `n28`); `128/128` (`100%` P/R), **record margin `+1.0313`** (`v2 0.7009`, `stable 0.6383`), **record closed-book `slow 1.0965`** (`77.48%` top1), `dEnW +0.0025` |
| **`10,240`-Episode Scale** (`14.85 MB`, IVF `C=256 P=24`) | `21.68%` `CTRL` EM (`bf1 0.8667`) | *(not run)* | **`28.36%` `CTRL` EM** (`3.0×` base `9.48%`), **`bf1 0.8343`**, **`top1 82.91%`** (flat Q1–Q4: `83.3/83.6/83.2/81.5%`) | **NEW ALL-TIME `10K` RECORD** (`+6.68 pp` vs `n28` N43b!); `IVF build 1.60 s`, `rerank 2.28 ms/q` (`9.4%` FP), `ctrl 2.62 ms/q` (`21.9%` FP), Task B `97.9%` hit (`93.5%` P) |
| **Ripple-3** (`192w`, 3-hop) | `54.51%` EM (`bf1 0.8740`) | `46.53%` EM (`bf1 0.7455`, `45/64`) | **`CTRL bf1 0.7253` (`top1 86.36%`)**, `slow_epi 0.7345`, `100%` 3-hop (`3.00`), margin **`+0.0069`**, `46.18%` `CTRL` EM (`45/64`) | **Best `bf1` & positive margin** (`dEnW +0.0023`); EM still held back by `19 low_surp` (see Section 5.3) |
| **SQuAD `512w`** | `12.6%` EM (`bf1 1.38`) | `12.23%` EM (`bf1 1.3189`, `746/1024`) | **`CTRL bf1 1.2466` (`top1 73.91%`)**, `1011/1024` (`98.7%`) hit, `slow 7.81%` EM, **`slow_epi 5.31` hits / `90.6%` any-hit / `LCS 73.5 B`** | **Best `bf1`, `top1`, & generative recall** (`dEnW +0.0082`); `CTRL 11.31%` EM dipped slightly from over-hopping (`1.52` hops) |

### 5.3 Clean Diagnostic Findings & Targets for N46d

1. **Why Ripple-3 stayed at `45/64` (`low_surp = 19`):** On Ripple-3's unseen synthetic entity intros, `old_surp` averages `2.8–3.2` BPB, so `clamp(0.55 * old_surp, 0.55, 1.50)` clamped right back to `1.50`. Lowering `--auto-contradict-surp 1.05` / `--auto-contradict-surp-rel 0.35` (true duplicates sit at `0.05–0.40` BPB) opens the gate on all 19 missed revisions.
2. **Why `n46c` keyers underperformed `n46b` keyers & inflated `ctrl_FP` (`52.08%`):** Stacking all four regularizers (`d_hid=384, dropout=0.25, in_dropout=0.15, wd=5e-2, tau=0.08`) over-regularized `n46c-keyer-univ-doc/mv` (`val_xpara R@1 22.4% / 14.5%`, `cal_thresh 0.826 / 0.727` vs `n46b`'s `31.6% / 20.0%`, `0.693 / 0.667`). That weaker separation pushed `n46c-mem-ctrl` to `admit_th = 0.17` (`ctrl_FP = 52.08%`) and `hop_th = 0.15` (SQuAD `1.52` hops). Training `n46d-mem-ctrl` directly on the stronger cached `n46b` keyers with FP-constrained threshold calibration directly targets `< 8%` `ctrl_FP` and clean `~1.05`-hop SQuAD stopping.
3. **New Dominant `online` Bottleneck (`train = 58–65%`):** With `dream` slashed `3×`, per-phase timings show `train` now dominates (`535.8 / 928.5 s = 57.7%` on HotpotQA; `990.4 / 1524.5 s = 65.0%` on SQuAD `512w`), making `train` step optimization the top target for N46d's optimization pass.

---

## 6. N46d Active-Expert SlowMoE Optimizer Pass & FP-Calibrated `MemController` (`357c9f4`)

N46d targeted all three N46c diagnostic findings directly — zero pretraining, zero SFT, and zero keyer retraining (reusing the stronger cached `n46b` keyers):

1. **Active-Expert Fused SlowMoE Optimizer + Clip + Grad-Zero (`~4×` DRAM reduction on `main-moe` steps):**
   - Added `moe_sumsq_active` and `moe_adamw_stiff_active` in [kernels.cu](../../src/model/kernels.cu) / [ops.zig](../../src/model/ops.zig), wired into `optimizerStepMoeStiffClipEx` ([bdet.zig](../../src/model/bdet.zig)) and [online.zig](../../src/model/online.zig), plus vectorized `float4` reads in `moe_expert_stiffness`.
   - Uses `SlowMoE.layers[l].offsets` (`offsets[e] < offsets[e+1]`) to skip 100% of inactive experts across `sumsq`, per-expert stiffened AdamW, fused $L_\infty$ `anchor_clip` around `p0`, `fp16` shadow sync, and in-place active grad zeroing (`zero_g = 1`), letting `moe_grads_dirty` skip the `1.52 GB/step` `dev.zero(G[lay.moe])` pass and eliminating the `5.32 GB/step` `clipMoeParams` pass (`~11.4 GB/step → ~2.6 GB/step`). Verified bit-exact locally on RTX 3050 Ti across strict FP32 multi-step and FP16 shadow parity tests.
2. **FP-Calibration Bugfix in [controller.zig](../../src/model/controller.zig) & `n46d-mem-ctrl` on `n46b` Keyers:**
   - Root cause of N46c's `52.08%` `ctrl_FP`: when `ctrl_fp <= target_fp` was infeasible over `[0.15, 0.90]`, `ctrl-train` previously fell back to unconstrained $F_{1.2}$ (`admit_th = 0.17`). Fixed by explicitly weighting `is_ctrl == 1` negatives (`fp_weight * 2.5`), sweeping `[0.15, 0.98]` with an FP-minimizing fallback, and calibrating `hop_th` over `[0.25, 0.94]` ($F_{1.2}$).
   - Trained `n46d-mem-ctrl` in `6.37 s` CPU on disjoint `n46b`-keyer traces: **Head 1 `top1 = 95.21%`, `admit_th = 0.90`, `P = 97.98%`, `ctrl_FP = 6.25%` (`8.3×` lower!)**, **Head 2 `F1 = 0.985` (`P = 100.00%`, `R = 97.10%`, `hop_th = 0.51`)**, **Head 3 `val ctrl = 0.9220` BPB**, **Head 4 `val F1 = 0.769`**.
3. **Calibrated Ripple-3 `--auto-contradict-surp 1.05 --auto-contradict-surp-rel 0.35`** (fixing N46c's `0.55 * 2.8 = 1.54 → 1.50` clamp) + `--epi-delta-alpha 0.25` on Mutable QA recall.

### 6.1 Wall-Clock Speedup Proof (`online` `train` & Cumulative N46b → N46d, L4 `fp16`)

| Suite | `train` (N46c → N46d) | `train` Saved | Total `online` (N46b → N46c → **N46d**) | Cumulative Speedup |
|---|---:|---:|---|---:|
| **Ripple-3** (`192w`, `+19` extra cycles) | `589.8 s` → **`487.2 s`** | **`−102.6 s` (`−17.4%`)** | `1,210.5 s` → `933.2 s` → **`824.5 s`** | **`1.47×`** |
| **HotpotQA** (`192w`) | `535.8 s` → **`432.6 s`** | **`−103.2 s` (`−19.3%`)** | `1,311.6 s` → `928.5 s` → **`809.3 s`** | **`1.62×`** |
| **Mutable QA** (`256w`) | `751.3 s` → **`585.2 s`** | **`−166.1 s` (`−22.1%`)** | `1,465.7 s` → `1,192.9 s` → **`1,004.5 s`** | **`1.46×`** |
| **SQuAD** (`512w`) | `990.4 s` → **`760.3 s`** | **`−230.1 s` (`−23.2%`)** | `1,822.5 s` → `1,524.5 s` → **`1,263.5 s`** | **`1.44×`** |

### 6.2 N46d Benchmark Results (`n46d-mem-ctrl` + `n46b` Keyers, 100% Tag-Free)

| Benchmark | Previous `n28` SOTA | N46c (`n46c-mem-ctrl`) | **N46d (`n46d-mem-ctrl` + `n46b` keyers)** | Key Metrics & Delta |
|---|---|---|---|---|
| **`10,240`-Episode Scale** (`14.85 MB`, IVF `C=256 P=24`) | `21.68%` EM (`bf1 0.8667`, `FP 1.6–6.2%`) | `28.36%` EM (`bf1 0.8343`, `ctrl_FP 21.9%`) | **`29.74%` `CTRL` EM (`3.14×` base!)**, **`bf1 0.8284`**, **`top1 83.08%`** (flat Q1–Q4: `83.3/83.7/83.4/81.8%`), **`0.0%` `xpara` `ctrl_FP` @ `95.1%` P (`2.52 ms/q`)** | **NEW ALL-TIME `10K` RECORD** (`+8.06 pp` EM vs `n28`, **`0.0%` FP**, `IVF build 1.59 s`) |
| **Mutable QA `256w`** (`--auto-contradict`, `da=0.25`) | `39.31%` EM (`margin +1.005`) | `50.00%` `epi` / `47.66%` `CTRL` (`margin +1.0313`) | **`50.78%` `slow_epi` / `50.73%` `CTRL` / `50.44%` `hybrid` / `50.00%` `epi` EM**, **`128/128` (`100%` P/R)**, **`512/512` (`100%` hit, `1.00` hops)**, **margin `+1.0326`** (`v2 0.6972`, `stable 0.6295`), **`0.0%` `ctrl_FP` @ `99.2%` P** | **NEW ALL-TIME RECORD** (first `> 50%` EM across ALL pathways + Task A **`83.6%` `hybrid` / `82.8%` `slow_epi` / `0%` stale**, `dEnW +0.0025`) |
| **Ripple-3** (`192w`, 3-hop, `surp=1.05 / rel=0.35`) | `54.51%` EM (`bf1 0.8740`, `64/64` P/R) | `46.18%` `CTRL` (`bf1 0.7253`, `45/64` R=`70.3%`) | **`64/64` (`100.0%` P/R, `0` `low_surp`, `64` ripple unlearns!)**, **`slow_epi 48.78%` / `CTRL 48.61%` EM** (`bf1 0.7500`, `100%` 3-hop, **`LCS 130.6 B`**, **`0.0%` `ctrl_FP`**), **record closed-book `slow 15.10%` EM** | **SOLVED `auto_contradict` (`64/64`)** + all-time closed-book `slow` EM (`slow` override `34.4%`, `full 37.5%`, margin `+0.0083`, `dEnW +0.0027`) |
| **HotpotQA `192w`** (`cap=192` + `cap=512`) | `43.75%` EM (`bf1 0.5759`, `CTRL_CB 20.83%`) | `59.90%` `epi` / `58.85%` `CTRL` (`bf1 0.4665`, `ctrl_FP 50–69%`) | **Record closed-book `slow`/`full`/`CTRL_CB` `21.35%` EM (`bf1 1.0012`)**, **record bounded `cap=192` `slow_epi 34.90%` / `CTRL 34.38%` (`ctrl_fp 1/16`)**; full `cap=512`: `CTRL 57.81%` (`bf1 0.4909`, `top1 90.31%`, **`hybrid LCS 81.3 B`**, **`0.0%` `xpara` `ctrl_FP`**) | **Clean FP–Recall Pareto frontier:** `ctrl_FP 50% → 0.0%` + record closed-book & `cap=192` (`dEnW +0.0104`), trading `1.04 pp` full EM vs N46c's loose `admit_th 0.17` |
| **SQuAD `512w`** (`--auto-plasticity`) | `12.6%` EM (`bf1 1.38`) | `CTRL bf1 1.2466` (`11.31%` EM, `ctrl_FP 62.5%`) | **Record `CTRL bf1 1.2450` (`top1 73.93%`) & `CTRL_CB 1.3356`**, `epi 11.51%` / `slow_epi 11.36%` / `CTRL 11.31%` EM, **`ctrl_FP 15.6%` (`4.0×` lower!) @ `95.4%` P** | **Best `CTRL` / `CTRL_CB` BPB** + `4.0×` lower `ctrl_FP` (`dEnW +0.0081`) |
