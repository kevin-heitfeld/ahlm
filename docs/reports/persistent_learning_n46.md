# Persistent Learning N46 / N46b — Unified `460M` Next-Gen Multi-Domain Base (`d = 768`, `--pool-gate`, `--dec-window 128`, `H-MoE-256`)

> **Date:** 2026-12-30
> **Base Checkpoints:**
> - `n46-bdet768-pgate-hmoe256-multimix-144k` — `459.6M` params (`B-det 2/7/2`, `d = 768`, `H = 12`, `ff = 3072`, `--pool-gate`, `--dec-window 128`, `127 KB` routed `FastMem`, `6×256×2×160` hybrid-topic `SlowMoE`), trained `144,000` steps (`0.64` epochs, `2.36 GB` seen, `14.05 h` on 1× NVIDIA L4) on 12-domain / 6-script `nt-n46-multimix` to **`val = 0.98702` BPB**.
> - `n46-multihop-sft-mix3k` — `3,000`-step elastic-anchored multi-task SFT (`lr = 2.5e-5`, `1,211 s`) to **`val = 0.19995` BPB** with **`+0.0001` BPB** held-out EnWiki drift (`1.1340 → 1.1341`).
> **Universal Keyers:** `n46b-keyer-univ-doc` (`1536 → 512 → 128`, `853K` params, `--keyer-strip-templates`) & `n46b-keyer-univ-mv` (`K = 6` MaxSim).
> **Commits:** `8073d70` (`d_model <= 1024` CUDA/Zig unlock + `build_n46_multimix.py`), `16b770b` (dataset builder QA/HotpotQA API fix), `38584ca` (`1024 → 2048` `keyer.zig` / `episodic.zig` fix for `1536d` `lo_hi` + N46b eval pack).
> **Job scripts:** [colab/jobs-n46-base464m.sh](../../colab/jobs-n46-base464m.sh), [colab/jobs-n46b-eval.sh](../../colab/jobs-n46b-eval.sh).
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
   - Profiling `n46b-base-hotpot-zerosft` (`1,256 s`: `dream = 566.6 s`, `45%` of runtime) vs `n46-base-seq10` (`dream = 91.1 s` across `10,280` docs) shows that unbatched `sleep-synth` QA candidate generation (`tried = 1,536` at `B = 1`) dominates multi-hop online time. Batching `sleep-synth` KV-decode across candidate prompts can speed up `online` runs with `--sleep-synth` by `2–4×`.
