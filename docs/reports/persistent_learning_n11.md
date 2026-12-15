# Two-timescale handoff (`a100 + release`), 256-article interleaved retention, & 1-epoch English Wikipedia scaling (N11)

*AHLM research report — December 2026 (N11, Phase 1; 15 Colab runs; commit `6b44990`)*

---

## Summary

Milestone **N10** ([persistent_learning_n10.md](persistent_learning_n10.md)) established the first
`4×` long-horizon two-timescale proof across `256` recurring WikiText-103 articles (`2,080` docs):
`124.5 KiB` `FastMem` saturated `7.5×` from newest to oldest quartile (`Q4 +0.098 → Q1 +0.013`),
whereas zero-storage `SlowMoE` `dream-a100` held completely flat retention across the oldest 192
articles (`Q1..Q3 = +0.099 / +0.093 / +0.099`, `7.6×` `FastMem` on `Q1`). Three concrete open
questions remained:

1. **256-article `interleaved` stress test:** N10 only tested `blocked` on `256` articles. Does
   zero-storage `dream-a100` also beat saturating `FastMem` across `2,080` randomly interleaved
   Wikipedia documents?
2. **True hippocampal-to-neocortical handoff (`a100 + release`):** In N10, uniform `FastMem` release
   (`rel90`) under weaker `a075` won every raw BPB metric, plasticity `Π`, and `η(1) = 0.405`, but
   collapsed `slowEnd` (`−0.026`) and `Q2..Q3` (`+0.016`). Does pairing `a100` with uniform
   (`rel90`, `rel95`) or per-bank KL-gated selective (`sel50`) release preserve flat slow-weight
   retention while retaining release's short-range and plasticity wins?
3. **Breaking the overfitting vs. `FastMem`-atrophy boundary via 1-epoch diverse pretraining:** N10's
   `96k` run (`wd = 0.10`) overfit WikiText-103's `~16k` unique articles past step `78k` and atrophied
   `FastMem` `7×` (`0.209 → 0.029`). Does training the exact same `81.5M` `hmoe64` (`96k` steps,
   `wd = 0.10`) for `< 1` epoch on `265k` unique authentic English Wikipedia articles (`wikimedia/wikipedia`,
   `20231101.en`, `nt-enwiki`) eliminate both overfitting and `FastMem` atrophy?

Milestone **N11 Phase 1 (15 runs)** answered all three cleanly — delivering two decisive wins and
uncovering an important new mechanistic bottleneck on 1-epoch untokenized Wikipedia:

| Question | Result | Status |
|---|---|---|
| **256-article (`2,080`-doc) `interleaved` stress test (`n10p2-68k`, `0 B` extra)** | **`n11-p2-w256-dream-a100-int`** beats `0`-FLOP `FastMem` by **`2.6×` at stream end (`η(end) = 0.105` vs `0.040`)**, **`2.25×` at `d = 1` (`0.335` vs `0.149`)**, **`+40 %` on `η̄` (`0.112` vs `0.080`)**, **literally zero forgetting (`lost = −0.01`, `F = −0.0000`)**, and **`2.1–3.2×` in every quartile (`Q1..Q4 = +0.116 / +0.113 / +0.102 / +0.089`)**. Pure `M = 0` slow weights reach **`slowEnd = +0.080` (`+0.073` all, `early +0.096 > late +0.080`)** — *stronger* than on `blocked` (`+0.072`) — at `sDrf = +0.0002`, `ctxD = +0.0007`, and net raw `M = 0` improvement **`−0.00076` BPB**! | **Decisive win (`0 B` extra)** |
| **True two-timescale handoff (`a100 + release`) on `256` blocked articles (`n10p2-68k`)** | Pairing `a100` with release **completely cures N10's `slowEnd = −0.026` collapse**: all three release modes preserve **`85–94 %` of `a100`'s `M = 0` slow recall (`slowEnd = +0.061 / +0.064 / +0.068`, `early > late`, `sDrf = +0.0002`)** while lifting `η(1) = 0.368–0.388`, `η(16) = 0.201–0.213`, raw `pLat` (`1.3731`), `bf1A` (`1.7402`), and plasticity `Π` (`+0.0237` vs `+0.0258` `FM`). **`a100 + rel95`** gives the best balanced Pareto point (`Q1..Q4 = +0.080 / +0.080 / +0.066 / +0.139` — **`6.2×` `FM` on `Q1`**, all-time `w256` peak **`η(τ) = 0.231`**, `η(64) = 0.095`); **`a100 + sel50`** (`mean_keep = 0.882`) wins `slowEnd = +0.068`, `Π = +0.0237`, `pLat`, `finA`, and `bf1A`. | **Clean Pareto win** |
| **1-epoch authentic English Wikipedia (`nt-enwiki`, `265k` unique articles, `wd = 0.10`, `96k` steps)** | **Overfitting and late-epoch `FastMem` atrophy are 100 % cured:** `n11-bdet384-hmoe64-enwiki-96k` (`0.78` epochs, `491,520` unique-ctx windows) descends monotonically to **`best_val = 1.2141` (`final = 1.2142`, `0.0001` gap)** on harder untokenized English (`G4 gain = 0.637` BPB on `body_first`, `share = 0.674`), holding steady `FastMem` (`η_mem(K=1..64) = 0.092 / 0.106 / 0.109 / 0.098`, `20×` `β_h/b` selectivity, flat online `η(1..64)`) all the way to step `96k`. | **Overfitting & atrophy cured** |
| **Honest new bottleneck on 1-epoch `nt-enwiki` slow consolidation** | On `nt-enwiki`, `dream-cur` produces **`1.6–2×` larger raw novel-entity BPB gains** (`d = 1 bf1A`: **`−0.0404` BPB** on `w64`, **`−0.0203` BPB** on `w256`), better `pLat` (`−0.0038` on `w64`), better `Π` (`+0.0122`), and near-zero drift (`sDrf = −0.0003..+0.0006`). Yet end-of-stream `M = 0` `slowEnd` drops to `+0.008..+0.017` (`early < late`), diagnosing a **new two-part domain/scale bottleneck**: `2×` larger `benefit_0` (`0.024–0.026` vs `0.013`), plus broader/less-isolated `SlowMoE` expert routing and weaker `FastMem` teacher (`KL_before = 0.0005` vs `0.0077` at cycle 1) under `< 1`-epoch `265k`-article training. | **New bottleneck diagnosed → N12** |

---

## 1. Infrastructure Additions

Implemented in [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py) and
[colab/jobs-n11-phase1.sh](../../colab/jobs-n11-phase1.sh) (commit `6b44990`):

- **1-Epoch Authentic English Wikipedia Builder (`--source enwiki`):** Streams `wikimedia/wikipedia`
  (`20231101.en`) Parquet shards in deterministic coprime-strided order (`(i * 7) % 41`) into
  memory-bounded chunks until `--target-articles 265000` unique multi-chunk prose articles are
  collected (filtering disambiguations, `List of ...`, duplicates, and table/bullet stubs).
- **Without-Replacement Unique-Article Training (`--unique-train`):** Auto-enabled for `enwiki`,
  cycling through a shuffled permutation of `train_pool` so all `~245,760` `ctx` windows in
  `train.bytes` (`491,520` windows = `1.875 GiB`, `15.3×` WikiText-103) come from distinct articles
  while keeping `--source wikitext103` byte-for-byte identical to N6–N10.
- **Archive-Aware `fetch_meta`:** Automatically locates archived checkpoints (`MyDrive/ahlm/archive/runs/`),
  enabling zero-retraining Part A experiments directly on `n10p2-bdet384-hmoe64-68k/best_params.bin`.

---

## 2. Part A: Two-Timescale Handoff & 256-Article Interleaved Suite (`n10p2-bdet384-hmoe64-68k`, `nt-wiki-long`)

All consolidation runs use zero-storage `BOS` dreaming (`--replay-mode dream-cur --cur-per-step
--consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-len 192
--dream-cfg 0.0`, `stored_bytes == 124.5 KiB` `FastMem` only, `+0 B` extra; `a100`: `α = 1.00,
lr = 1.5e-4, anc = 2@4.0`).

### 2.1 `256`-Article Quartile Retention Curve (`2,080` Docs, `M + θ` at Final Checkpoint)

| Run (`n10p2-68k`, `0 B` extra) | Sched | `Q1` (oldest 1–64) | `Q2` (65–128) | `Q3` (129–192) | `Q4` (newest 193–256) | `slowEnd` (`e / l`) | `keep` | `sDrf` | Net Raw `M=0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n10p2-w256-fm-blk` *(N10 ref)* | `blk` | `+0.013` | `+0.030` | `+0.042` | `+0.098` | `0.000` | `1.000` | `0.0000` | `0.00000` |
| `n10p2-w256-dream-rel90-blk` *(N10 `a075`)* | `blk` | `+0.049` | `+0.016` | `+0.016` | `+0.084` | `−0.026` (`−0.020/−0.034`) | `0.900` | `−0.0022` | `−0.00188` |
| `n10p2-w256-dream-a100-blk` *(N10 `a100`)* | `blk` | **`+0.099`** | **`+0.093`** | **`+0.099`** | **`+0.145`** | **`+0.072`** (`+0.079/+0.062`) | `1.000` | `+0.0002` | `−0.00071` |
| **`n11-p2-w256-a100-rel95-blk`** | `blk` | **`+0.080`** (`6.2×` FM) | **`+0.080`** | `+0.066` | **`+0.139`** | **`+0.064`** (`+0.070/+0.056`) | `0.950` | `+0.0002` | `−0.00060` |
| `n11-p2-w256-a100-rel90-blk` | `blk` | `+0.076` (`5.8×` FM) | `+0.061` | `+0.037` | `+0.098` | `+0.061` (`+0.069/+0.052`) | `0.900` | `+0.0002` | `−0.00059` |
| **`n11-p2-w256-a100-sel50-blk`** | `blk` | `+0.074` (`5.7×` FM) | `+0.047` | `+0.026` | `+0.087` | **`+0.068`** (`+0.076/+0.056`) | `0.882` | `+0.0002` | `−0.00067` |
| `n11-p2-w256-fm-int` (`0`-FLOP `FM`) | `int` | `+0.055` | `+0.035` | `+0.033` | `+0.035` | `0.000` | `1.000` | `0.0000` | `0.00000` |
| **`n11-p2-w256-dream-a100-int`** | **`int`** | **`+0.116`** (`2.1×` FM) | **`+0.113`** (`3.2×`) | **`+0.102`** (`3.1×`) | **`+0.089`** (`2.5×`) | **`+0.073`** (`+0.096/+0.080`) | `1.000` | **`+0.0002`** | **`−0.00076`** |

### 2.2 Complete Part A Online Metrics (`256` Worlds / `2,080` Docs)

| Run (`n10p2-bdet384-hmoe64-68k`) | Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | `slowEnd` (`e / l`) | `ctxD` | `sDrf` (`drf`) | `pLat` | `finA` | `bf1A` | `Π` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n10p2-w256-fm-blk` | `blk` | `0.151 / 0.148 / 0.125` | `0.105 → 0.042 (0.046)` | `0.60` | `0.085` | `0.000` | `+0.0000` | `0.0000` (`−0.0026`) | `1.3760` | `1.3945` | `1.7532` | `+0.0258` |
| `n10p2-w256-dream-a100-blk` | `blk` | `0.331 / 0.168 / 0.121` | `0.218 → 0.104 (0.109)` | `0.52` | **`0.115`** | **`+0.072`** (`+0.079/+0.062`) | `+0.0007` | `+0.0002` (`−0.0009`) | `1.3740` | `1.3953` | `1.7422` | `+0.0244` |
| **`n11-p2-w256-a100-rel95-blk`** | `blk` | `0.368 / 0.201 / 0.095` | **`0.231`** `→ 0.084 (0.092)` | `0.63` | `0.093` | `+0.064` (`+0.070/+0.056`) | `+0.0007` | `+0.0002` (`−0.0014`) | `1.3733` | `1.3951` | `1.7409` | `+0.0238` |
| `n11-p2-w256-a100-rel90-blk` | `blk` | **`0.388 / 0.213`** `/ 0.053` | `0.199 → 0.061 (0.068)` | `0.69` | `0.061` | `+0.061` (`+0.069/+0.052`) | `+0.0007` | `+0.0002` (`−0.0017`) | `1.3732` | `1.3951` | `1.7407` | `+0.0238` |
| **`n11-p2-w256-a100-sel50-blk`** | `blk` | `0.381 / 0.202 / 0.031` | `0.182 → 0.051 (0.059)` | `0.72` | `0.045` | **`+0.068`** (`+0.076/+0.056`) | `+0.0007` | `+0.0002` (`−0.0019`) | **`1.3731`** | **`1.3950`** | **`1.7402`** | **`+0.0237`** |
| `n11-p2-w256-fm-int` | `int` | `0.149 / 0.142 / 0.120` | `0.073 → 0.035 (0.040)` | `0.52` | `0.080` | `0.000` | `+0.0000` | `0.0000` (`−0.0028`) | `1.3769` | `1.3943` | `1.7520` | — |
| **`n11-p2-w256-dream-a100-int`** | **`int`** | **`0.335 / 0.168 / 0.120`** | **`0.101 → 0.103 (0.105)`** | **`−0.01`** | **`0.112`** | **`+0.073`** (`+0.096/+0.080`) | `+0.0007` | **`+0.0002`** (`−0.0011`) | `1.3774` | `1.3952` | **`1.7417`** | — |

**Key Part A takeaways:**
- **Interleaved long-horizon resilience:** Across `256` randomly interleaved articles (`2,080` docs),
  zero-storage `dream-a100` achieves **zero forgetting (`lost = −0.01`, `F = −0.0000`)**, `2.6×`
  `FastMem` end-of-stream retention (`0.105` vs `0.040`), and **`slowEnd = +0.080` (`+0.073` all,
  `early +0.096 > late +0.080`)** — stronger than `blocked` (`+0.072`)!
- **Handoff Pareto front & `sel50` diagnostic:** Pairing `a100` with `rel95` achieves the best
  balance between long-range `Q1..Q3` retention (`+0.080 / +0.080 / +0.066`), peak `η(τ) = 0.231`,
  `η(64) = 0.095`, and improved plasticity `Π = +0.0238`. Meanwhile `sel50` (`mean_keep = 0.882`)
  wins `slowEnd` (`+0.068`), `Π` (`+0.0237`), `pLat`, `finA`, and `bf1A`, but over-decays `η(64)`
  (`0.031`) because `online.zig` computes per-bank KL reduction across all `8` replay slots (7 random
  `BOS` dreams + 1 live doc) rather than restricting bank release to slot 0 (the consolidated live
  document).

---

## 3. Parts B & C: 1-Epoch Authentic English Wikipedia (`nt-enwiki`, `265k` Unique Articles)

### 3.1 Meta-Training (`n11-bdet384-hmoe64-enwiki-96k`, `81.5M`, `wd = 0.10`, `0.78` Epochs)

| Model (`81.5M` Hybrid `SlowMoE 64×2×256`) | Corpus (`Unique Arts`) | Steps / `wd` | MF/B (`B/c`) | `val` BPB (`best`) | `g4` Gain (`Share`) | **`η_mem (K = 1 / 4 / 16 / 64)`** | `β_hdr / β_body` |
|---|---|---|---:|---:|---:|---:|---:|
| `n10-bdet384-hmoe64-96k` *(N10 P1)* | WikiText-103 (`~16k`) | `96k` / `0.10` | `23.26` (`3.81`) | `1.2080` (`1.1943`, *overfit*) | `0.714` | `0.101 / 0.118 / 0.108 / 0.098` *(online `0.029`)* | `0.1034 / 0.0070` |
| `n10p2-bdet384-hmoe64-68k` *(N10 P2)* | WikiText-103 (`~16k`) | `68k` / `0.15` | `22.99` (`3.92`) | `1.2468` (`1.2468`) | — | `0.222 / 0.306 / 0.289 / 0.253` | `0.1323 / 0.0113` |
| **`n11-bdet384-hmoe64-enwiki-96k`** | **enwiki 2023 (`265k`)** | **`96k` / `0.10`** | `25.24` (`3.16`) | **`1.2142` (`1.2141`, `0` overfit)** | **`0.637` BPB (`0.674`)** | **`0.092 / 0.106 / 0.109 / 0.098`** *(flat `68k→96k`)* | **`0.0871 / 0.0043`** (`20×`) |

- **Zero overfitting across `96,000` steps at `wd = 0.10`:** Validation BPB fell monotonically
  (`2.1494` at `2k` → `1.4405` at `40k` → `1.2492` at `80k` → `1.2141` at `94k` → `1.2142` at `96k`),
  completely eliminating N10 Phase 1's `+0.0137` BPB memorization rebound and `7×` online `FastMem`
  atrophy. (Note: authentic untokenized `enwiki` lacks WikiText-103's extra predictable spaces around
  punctuation, giving higher per-byte entropy and tighter `3.16` B/chunk.)

### 3.2 Online Suite on `nt-enwiki-w64` (`544` Docs) & `nt-enwiki` (`2,080` Docs)

| Run (`n11-enwiki-96k`, `best_params.bin`) | `S` / Sched | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | `slowEnd` (`e / l`) | `ctxD` | `sDrf` (`drf`) | Net Raw `M=0` | `pLat` | `finA` | `bf1A` | `Π` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n11-enwiki-w64-fm-blk` | `544` / `blk` | `0.071 / 0.071 / 0.067` | `0.065 → 0.038 (0.038)` | `0.053` | `0.000` | `+0.0000` | `0.0000` (`−0.0017`) | `0.00000` | `1.2695` | `1.2843` | `1.6098` | `+0.0141` |
| **`n11-enwiki-w64-dream-a075-blk`** | `544` / `blk` | `0.140 / 0.074 / 0.068` | **`0.247`** `→ 0.037 (0.043)` | `0.055` | `+0.011` (`+0.003/+0.003`) | `+0.0005` | **`−0.0009`** (`−0.0009`) | **`−0.00120`** | **`1.2657`** | `1.2849` | `1.5709` | `+0.0142` |
| `n11-enwiki-w64-dream-a100-blk` | `544` / `blk` | **`0.144`** `/ 0.069 / 0.071` | `0.131 → 0.036 (0.041)` | `0.056` | `+0.010` (`−0.012/+0.014`) | `+0.0012` | `+0.0001` (`−0.0001`) | `−0.00015` | `1.2676` | `1.2858` | **`1.5694`** | `+0.0143` |
| `n11-enwiki-w256-fm-blk` | `2080` / `blk` | `0.059 / 0.060 / 0.055` | `0.065 → 0.037 (0.037)` | `0.046` | `0.000` | `+0.0000` | `0.0000` (`−0.0015`) | `0.00000` | `1.2810` | `1.2947` | `1.6178` | `+0.0135` |
| **`n11-enwiki-w256-dream-a100-blk`** | `2080` / `blk` | `0.083 / 0.085 / 0.070` | `0.100 → 0.046 (0.047)` | **`0.058`** | `+0.008` (`+0.003/+0.009`) | `+0.0008` | **`−0.0003`** (`−0.0002`) | **`−0.00049`** | `1.2798` | `1.2958` | `1.5995` | `+0.0132` |
| `n11-enwiki-w256-dream-a100-rel95-blk` | `2080` / `blk` | `0.094 / 0.093 / 0.063` | `0.107 → 0.006 (0.010)` | `0.036` | `+0.007` (`+0.003/+0.008`) | `+0.0008` | `−0.0003` (`−0.0011`) | `−0.00043` | `1.2788` | `1.2958` | **`1.5975`** | `+0.0123` |
| `n11-enwiki-w256-dream-a100-sel50-blk` | `2080` / `blk` | **`0.096 / 0.091`** `/ 0.048` | `0.096 → 0.003 (0.006)` | `0.027` | `+0.005` (`−0.001/+0.007`) | `+0.0009` | `−0.0003` (`−0.0009`) | `−0.00039` | **`1.2787`** | `1.2960` | **`1.5975`** | **`+0.0122`** |
| `n11-enwiki-w256-fm-int` | `2080` / `int` | `0.049 / 0.049 / 0.050` | `0.046 → 0.044 (0.047)` | `0.048` | `0.000` | `+0.0000` | `0.0000` (`−0.0013`) | `0.00000` | `1.2814` | `1.2947` | `1.6186` | — |
| `n11-enwiki-w256-dream-a100-int` | `2080` / `int` | **`0.074 / 0.073 / 0.058`** | `0.025 → 0.054 (0.060)` | **`0.059`** | **`+0.017`** (`−0.004/+0.015`) | `+0.0011` | `+0.0006` (`+0.0006`) | `+0.00019` | `1.2827` | `1.2963` | **`1.6016`** | — |

### 3.3 Mechanistic Diagnosis: Why `nt-enwiki` Showed Stronger Raw `bf1A` (`−0.040` BPB) Yet Weaker `slowEnd` (`+0.010`)

Comparing raw BPB gains and consolidation logs on `nt-enwiki` vs. `nt-wiki` exposes three concrete
mechanisms:

1. **`2×` larger `benefit_0` denominator:** On `nt-enwiki`, `benefit_0 = Δ_after(0) − Δ_ctx(0)` is
   **`0.0242–0.0264` BPB** (vs `0.0124–0.0128` on `nt-wiki`). At `τ`, `n11-enwiki-w64-dream-a075`
   actually delivers a **`+49 %` larger raw BPB gain (`0.00597` vs `0.00400` BPB)** and a **`2×`
   larger novel-entity `bf1A` drop (`−0.0404` vs `−0.0205` BPB)**!
2. **Higher `SlowMoE` expert overlap under `< 1`-epoch `265k`-article pretraining:** Unlike `nt-wiki`
   (where `SlowMoE` always preserved `early > late`), `n11-enwiki-96k` exhibits `early < late`
   (`−0.012 / +0.014` on `w64`, `+0.003 / +0.009` on `w256`, `KL_after = 0.062` vs `0.048`): after
   only `0.78` epochs across `265k` diverse topics, the 64 experts are less sharply partitioned into
   isolated topic clusters, so subsequent consolidation cycles + `anchor_weight = 4.0` overwrite
   earlier articles' expert deltas.
3. **Weaker `FastMem` teacher (`KL_before = 0.0005` vs `0.0077` at cycle 1) & short `192`-B live
   window:** With `B/chunk = 3.16` and `wl1 = 0.004`, `β_body` tightened to `0.0043` and cycle-1
   `KL_before` started `15×` lower than on `nt-wiki`; meanwhile `replay_len = 192` covers only
   `2.3 %` (`384 B / 16,384 B`) of each `8`-doc article during `consolidate-every = 4`.

**Direct pointers for N12:**
1. **Slot-0-only selective `FastMem` release** (restricting per-bank KL drop measurement to the
   consolidated live document so dream-routed banks are never prematurely erased).
2. **Longer live-doc coverage (`replay_len = 512`) & lower `wl1 = 0.002` + topic-routing
   sharpness / hippocampal-cued dreaming** on `nt-enwiki` to restore `early > late` isolation and
   push `enwiki` `slowEnd` past `+0.10–0.20` alongside `−0.04` BPB `bf1A` gains.

---

## 4. Reproduction

- **Code:** [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py) (`--source enwiki`),
  [src/model/online.zig](../../src/model/online.zig), [src/model/train.zig](../../src/model/train.zig).
- **Colab job script:** [colab/jobs-n11-phase1.sh](../../colab/jobs-n11-phase1.sh) (15 runs: 5 Part A
  handoff + interleaved runs on `n10p2-68k`, 1 Part B `96k`-step `enwiki` meta-train, 9 Part C
  `enwiki` online runs).
- **Run outputs:** `runs/n11-*` on the project Drive.
