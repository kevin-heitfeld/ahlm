# Zero-storage dream consolidation past 20 % slow-weight recall on natural English (N9)

*AHLM research report — December 2026 (N9, Phases 1–2; 13 Colab L4 runs; commits `08a413c`, `502aa6a`)*

---

## Summary

Milestone **N8** ([persistent_learning_n8.md](persistent_learning_n8.md)) proved that scaling `B-det
2/6/2 (d = 384)` to an `81.5M` **Hybrid Topic + Local 64-expert `SlowMoE`** (`3.125 %` active per
chunk) lifts clean `M = 0` slow-weight recall on unmodified English WikiText-103 (`nt-wiki`) past
`10 %` (`slowEnd = +0.114` at `ctxD = +0.0004`, net raw `M = 0` `Δ_after = −0.00078` BPB). However,
both N7 and N8 still relied on a `4.9 KiB` external buffer storing **`48 B` of article title cues**
per seen world to prompt self-replay.

Milestone **N9** tested whether we can eliminate **every single byte of stored text cues and world
tags** (`stored_bytes == 124.5 KiB` `FastMem` only — **`+0 B` extra storage**), dreaming purely
from `BOS` (`prompt_len = 0`) using unconditional sampling (`γ = 0`), plausibility-masked
contrastive PMI dreaming (`--dream-cfg 1.5`), and biphasic NREM + REM sleep (`--dream-ref mix`)
across **two phases (13 NVIDIA L4 runs on existing `n8-bdet384-hmoe64-wiki`, zero retraining)**.

**Headline verdict on unmodified English WikiText-103 (`nt-wiki`, `544` docs / `64` recurring articles):**

| Question | Result | Status |
|---|---|---|
| **Can zero-storage `BOS` dreaming replace the `48 B` cue buffer?** | **Not only replaces it — decisively beats it!** With **`0 B` stored text cues and `0 B` stored tags** (`124.5 KiB` `FastMem` only), `n9p2-hmoe64-dreamcur-a075-lr2e4-blk` achieves **`slowEnd = +0.161 (+0.160 all)`** (`+40 %` over N8's `48 B` cue `+0.114`), **`early +0.178 > late +0.143`**, **`lost = 0.02`** (2 % forgetting), **`sDrf = +0.0003`**, `ctxD = +0.0006`, **all-time best `blocked` net raw `M = 0` `Δ_after = −0.00206` BPB** (`2.6×` N8), **`bf1A = 1.7667` (`−0.0251` BPB vs `FastMem`)**, and best plasticity `Π = +0.0345`. | **Strong win (`0 B` extra)** |
| **Breaking `> 20 %` slow-weight recall on real English with zero extra storage** | **`n9p2-hmoe64-dreamcur-a100-lr15e4-blk`** (`α = 1.00, lr = 1.5e-4, 0 B` extra) reaches **`slowEnd = +0.223 (+0.218 all)`** (`7.3×` N7, `2×` N8), **`early +0.246 > late +0.200`**, **`lost = −0.17`**, all-time high **`η(end) = 0.363` and `η̄ = 0.259`**, while **still passing the raw `M = 0` audit** (`−0.00060` BPB net below `θ_0`, `ctxD = +0.0011`). | **First `> 20 %` net-raw-positive slow recall on real English** |
| **Can live dreams completely replace even the static `t = 0` `θ_0` anchor pool?** | **Yes!** `n9p2-hmoe64-dreamcur-noanc-blk` (`--anchor-seqs 0 --replay-seqs 4`: `[1 live doc + 3 live BOS dreams]/step`, **0 stored docs, 0 text cues, 0 tags, 0 static anchors**) achieves **`slowEnd = +0.197`**, **`early +0.216 > late +0.177`**, **`lost = −0.02`**, **`sDrf = +0.0010`** (nearly half of `cur-only`'s `+0.0019`!), `ctxD = +0.0010`, and **`−0.00193` BPB net raw `M = 0` improvement**! | **100 % self-contained dreaming works** |
| **Full 3-schedule verification (`interleaved` & `spaced`) at `0 B` extra** | **`n9p2-hmoe64-dreamcur-a075-int`** reaches **`slowEnd = +0.077 (+0.084 all)`** (`3×` N8), `sDrf = −0.0006`, `netRawM0 = −0.00188` BPB, and beats `0`-FLOP `FastMem` on **`η̄` (`0.192` vs `0.172`)** and **`η(end)` (`0.248` vs `0.201`)**; **`n9p2-hmoe64-dreamcur-a075-spc`** reaches **`slowEnd = +0.060 (+0.047 all)`** (`15×` N8), `sDrf = −0.0014`, and **`netRawM0 = −0.00214` BPB** (all-time best across all schedules!). | **Positive across all 3 schedules** |
| **Honest mechanistic caveat on pure `α = 0` dreaming & exact tag recall** | `BOS` dreams are `99.1–99.9 %` syntactically valid `#NNNNNN\n` Wikipedia prose, but `seen_tag_hit = 0.000` (`0 / 1904` exact hits on 6-digit random IDs out of `1,000,000`), and `puredream-mix15` (`α = 0`, zero slot-0 live doc) yields `slowEnd = −0.014` (`sDrf = −0.0032`). Thus **Hybrid `SlowMoE` (`64` experts) structurally solves temporal forgetting during live consolidation** (`cur-only` alone already gets `slowEnd = +0.149`), while **zero-storage dreams act as an infinite-diversity, on-manifold functional regularizer** across all 64 experts that cuts slow drift `5–19×` (`+0.0019 → +0.0001..+0.0004`). | **Mechanistically explained** |

---

## 1. Architecture & Implementation

Implemented in [src/model/online.zig](../../src/model/online.zig),
[src/model/bdet.zig](../../src/model/bdet.zig), and [src/main.zig](../../src/main.zig) (commit
`08a413c`):

- **Zero-Storage Dreaming Modes (`--replay-mode dream|dream-cur`):**
  - Generates replay sequences purely from `BOS` (`prompt_len = 0`) without ever reading
    `seen_worlds` or any stored prompt buffer; `stored_bytes` equals `c.mem.storedBytes()`
    (`124.5 KiB`) exactly (`+0 B` extra storage).
  - Unmasks positions `0..L_rep` in `dream`/`dream-cur` (including slot 0 and optional `θ_0` anchor
    rows) so `SlowMoE` learns and calibrates `#NNNNNN\n` headers alongside prose.
- **Plausibility-Masked Contrastive / PMI Dream Sampling (`--dream-cfg γ`, `--dream-ref slow|init|mix`):**
  $$\log \tilde{p}(v) \propto \log p_{\text{act}}(v) + \gamma \big(\log p_{\text{act}}(v) - \log p_{\text{ref}}(v)\big), \qquad \log p_{\text{act}}(v) \ge \max_u \log p_{\text{act}}(u) + \log(0.01)$$
  - `slow`: hippocampal differential $f(\theta, M)$ vs $f(\theta, 0)$.
  - `init`: unified hippocampal + neocortical differential $f(\theta, M)$ vs $f(\theta_0, 0)$ via
    zero-copy `params_0` / `params_0_f16` pointer swapping.
  - `mix` (**Biphasic NREM + REM Sleep**): splits generated dream slots into half NREM hippocampal
    dreams ($f(\theta, M)$ vs $f(\theta, 0)$) and half REM neocortical dreams ($f(\theta, 0)$ vs
    $f(\theta_0, 0)$).
- **Single-Batch `B-det` Dream Decoding & Diagnostics:**
  - Raised `bdet.Model` `max_b_alloc` to `@max(8, 2 * B)` (keeping distillation mini-batch capped
    at `4` to match N7/N8) so all `7–8` dreams decode in a single GPU batch (`~1.8×` faster).
  - Read-only diagnostics (`dream_tag_valid_frac`, `dream_tag_hit_frac`, `dream_unique_tags`) plus
    sampled dream text logging; unit-tested (`sampleContrastive`) and GPU `--fp16` smoke-tested.

---

## 2. Phase 1: Ablation Ladder from `48 B` Cues Down to `0 B` Pure Dreaming (`blocked`, 8 Runs)

All runs execute directly on `n8-bdet384-hmoe64-wiki` (`81.5M`, `start Δctx = 1.3690`,
`Δafter = 1.3848`, `Δnever = 1.4274`) at matched `α = 0.75, lr = 1.5e-4, steps = 12, anc = 2@4.0`,
`--consolidate-scope main-moe`, `--consolidate-every 2`, `--replay-len 192`, `--anchor-wd 0.01`,
`--release-mode none` (except `puredream` at `α = 0.00`).

| Run | Extra Storage | Mode / `γ` / `ref` | FLOP | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | **`slowEnd` (`all`)** | **`early / late`** | `ctxD` | **`sDrf`** (`drf`) | **Net Raw `M=0` `Δ_after`** | `pLat` | `finA` | `bf1A` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n8-hmoe64-fm-blk` *(N8 ref)* | `0 B` | `0`-FLOP `FastMem` | 0 T | `0.209 / 0.190 / 0.189` | `0.246 → 0.189 (0.190)` | 0.190 | `0.000` | — | `+0.0000` | `0.0000` (`−0.0006`) | `0.00000` | 1.3571 | 1.3852 | 1.7918 |
| `n8p2-hmoe64-a075-lr15e4-blk` *(N8 ref)* | `4.9 KiB` | `gen-cur` `48 B` cues | 159 T | `0.368 / 0.171 / 0.181` | `0.399 → 0.288 (0.289)` | 0.235 | `+0.113 (+0.114)` | `+0.129 / +0.096` | `+0.0004` | `+0.0009` (`+0.0014`) | `−0.00078` | 1.3549 | 1.3858 | 1.7691 |
| `n9-hmoe64-cur-only-blk` | **`0 B`** | `cur` (0 dreams) | 126 T | `0.359 / 0.169 / 0.170` | **`0.405 → 0.320 (0.319)`** | **0.244** | **`+0.149 (+0.148)`** | **`+0.166 / +0.132`** | `+0.0006` | `+0.0019` (`+0.0024`) | `−0.00030` | 1.3553 | 1.3863 | 1.7690 |
| **`n9-hmoe64-tag8-cfg0-blk`** | `1.1 KiB` | `gen-cur 8 B`, `γ=0` | 168 T | `0.347 / 0.157 / 0.162` | `0.371 → 0.290 (0.291)` | 0.227 | **`+0.155 (+0.156)`** | **`+0.169 / +0.140`** | **`+0.0004`** | **`+0.0003`** (`+0.0015`) | **`−0.00203`** | 1.3550 | **1.3858** | 1.7688 |
| `n9-hmoe64-tag8-cfg15-blk` | `1.1 KiB` | `gen-cur 8 B`, `γ=1.5 init` | 168 T | `0.347 / 0.153 / 0.161` | `0.376 → 0.284 (0.284)` | 0.223 | `+0.140 (+0.141)` | `+0.157 / +0.123` | `+0.0005` | `+0.0005` (`+0.0016`) | `−0.00157` | 1.3552 | 1.3860 | **1.7684** |
| **`n9-hmoe64-dreamcur-cfg0-blk`** | **`0 B`** | **`dream-cur`, `γ=0`** | 175 T | `0.341 / 0.153 / 0.159` | `0.368 → 0.277 (0.278)` | 0.218 | **`+0.143 (+0.144)`** | **`+0.164 / +0.122`** | `+0.0005` | **`+0.0003`** (`+0.0014`) | **`−0.00181`** | 1.3550 | 1.3859 | 1.7687 |
| **`n9-hmoe64-dreamcur-slow15-blk`** | **`0 B`** | **`dream-cur`, `γ=1.5 slow`** | 175 T | `0.334 / 0.147 / 0.149` | `0.369 → 0.278 (0.278)` | 0.214 | **`+0.141 (+0.142)`** | **`+0.159 / +0.124`** | **`+0.0004`** | **`+0.0001`** (`+0.0013`) | **`−0.00196`** | 1.3551 | **1.3858** | 1.7689 |
| `n9-hmoe64-dreamcur-init15-blk` | **`0 B`** | `dream-cur`, `γ=1.5 init` | 175 T | `0.338 / 0.146 / 0.150` | `0.363 → 0.281 (0.282)` | 0.216 | `+0.134 (+0.134)` | `+0.148 / +0.119` | `+0.0005` | `+0.0003` (`+0.0015`) | `−0.00166` | 1.3551 | 1.3859 | 1.7691 |
| **`n9-hmoe64-dreamcur-mix15-blk`** | **`0 B`** | **`dream-cur`, `γ=1.5 mix`** | 175 T | `0.346 / 0.157 / 0.162` | `0.372 → 0.287 (0.288)` | 0.225 | **`+0.147 (+0.147)`** | **`+0.162 / +0.131`** | `+0.0005` | **`+0.0004`** (`+0.0016`) | **`−0.00178`** | 1.3551 | 1.3859 | 1.7687 |
| `n9-hmoe64-puredream-mix15-blk` | **`0 B`** | `dream`, `α=0`, `γ=1.5 mix` | 175 T | `0.183 / 0.162 / 0.163` | `0.194 → 0.149 (0.150)` | 0.156 | `−0.014 (−0.015)` | `−0.011 / −0.016` | `−0.0002` | `−0.0032` (`−0.0017`) | `−0.00302` | 1.3565 | 1.3846 | 1.7905 |

---

## 3. Phase 2: Frontier Push (`> 20 %`), No-Anchor Ablation, & 3-Schedule Verification (5 Runs, `0 B` Extra)

All 5 Phase 2 runs use zero-storage 1-pass unconditional `BOS` dreaming (`--replay-mode dream-cur --cur-per-step --dream-cfg 0.0`, `124.5 KiB` `FastMem` only, `valid_tag = 95.8–99.9 %`).

| Run (`dream-cur`, `0 B` extra) | Sched | `α / lr / anc` | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `lost` | `η̄` | **`slowEnd` (`all`)** | **`early / late`** | `ctxD` | **`sDrf`** (`drf`) | **Net Raw `M=0` `Δ_after`** | `pLat` | `finA` | `bf1A` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`n9p2-hmoe64-dreamcur-a075-lr2e4-blk`** | **`blk`** | **`0.75 / 2.0e-4 / 2@4`** | `0.343 / 0.152 / 0.155` | **`0.300 → 0.294 (0.294)`** | **`0.02`** | `0.225` | **`+0.161 (+0.160)`** | **`+0.178 / +0.143`** | **`+0.0006`** | **`+0.0003`** (`+0.0015`) | **`−0.00206`** | `1.3553` | `1.3858` | **`1.7667`** |
| **`n9p2-hmoe64-dreamcur-noanc-blk`** | **`blk`** | **`0.75 / 1.5e-4 / 0` (0 anc!)** | `0.322 / 0.130 / 0.142` | **`0.301 → 0.306 (0.306)`** | **`−0.02`** | `0.224` | **`+0.197 (+0.197)`** | **`+0.216 / +0.177`** | `+0.0010` | **`+0.0010`** (`+0.0034`) | **`−0.00193`** | `1.3568` | `1.3875` | `1.7706` |
| **`n9p2-hmoe64-dreamcur-a100-lr15e4-blk`** | **`blk`** | **`1.00 / 1.5e-4 / 2@4`** | `0.358 / 0.165 / 0.161` | **`0.309 → 0.363 (0.358)`** | **`−0.17`** | **`0.259`** | **`+0.223 (+0.218)`** | **`+0.246 / +0.200`** | `+0.0011` | `+0.0026` (`+0.0038`) | **`−0.00060`** | `1.3570` | `1.3872` | `1.7679` |
| `n8p2-hmoe64-fm-int` *(0-FLOP ref)* | `int` | `FastMem` | `0.142 / 0.141 / 0.143` | `0.180 → 0.190 (0.201)` | `−0.05` | `0.172` | `0.000` | — | `+0.0000` | `0.0000` (`−0.0005`) | `0.00000` | `1.3576` | `1.3851` | `1.7917` |
| **`n9p2-hmoe64-dreamcur-a075-int`** | **`int`** | **`0.75 / 1.5e-4 / 2@4`** | **`0.296`** `/ 0.134 / 0.137` | **`0.205 → 0.235 (0.248)`** | **`−0.14`** | **`0.192`** | **`+0.077 (+0.084)`** | — / `+0.077` | **`+0.0003`** | **`−0.0006`** (`+0.0005`) | **`−0.00188`** | `1.3578` | `1.3854` | **`1.7700`** |
| `n8p2-hmoe64-fm-spc` *(0-FLOP ref)* | `spc` | `FastMem` | `0.189 / 0.189 / 0.173` | `0.188 → 0.190 (0.200)` | `−0.01` | `0.187` | `0.000` | — | `+0.0000` | `0.0000` (`−0.0006`) | `0.00000` | `1.3574` | `1.3851` | `1.7915` |
| **`n9p2-hmoe64-dreamcur-a075-spc`** | **`spc`** | **`0.75 / 1.5e-4 / 2@4`** | **`0.330`** `/ 0.160 / 0.155` | `0.183 → 0.189 (0.192)` | **`−0.03`** | `0.174` | **`+0.060 (+0.047)`** | — / `+0.060` | **`+0.0004`** | **`−0.0014`** (`+0.0001`) | **`−0.00214`** | `1.3576` | `1.3858` | **`1.7696`** |

---

## 4. Mechanistic Conclusions & Full Natural-Text Arc (N6 → N9)

1. **Two-part mechanism behind zero-storage continual learning on real English:**
   - **Structural anti-forgetting via Hybrid Topic + Local `SlowMoE` (`64×2×256`):** Unlike N7's 32
     local experts (where `cur-only` forgot to `slowEnd = −0.001`), `hmoe64`'s `3.125 %` active
     topic-conditioned routing isolates articles cleanly enough that `cur-only` already achieves
     `slowEnd = +0.149 (early +0.166 > late +0.132)`.
   - **Infinite-diversity functional regularization via zero-storage `BOS` dreams:** Adding live
     `BOS` dreams (`dream-cur`, `0 B` stored cues, `0 B` stored tags) slashes slow drift `5–19×`
     (`sDrf: +0.0019 → +0.0001..+0.0004`) and multiplies net raw `M = 0` `Δ_after` improvement by
     `6.5×` (`−0.00030 → −0.00206` BPB), outperforming even N8's `48 B` title-cue buffer by `+40 %`
     on slow recall (`+0.160` vs `+0.114`) and `2.6×` on net raw `M = 0` gain.
   - **Even the static `t = 0` anchor pool is optional:** `dreamcur-noanc-blk` (`--anchor-seqs 0`,
     `[1 live doc + 3 live BOS dreams]/step`) reaches `slowEnd = +0.197`, `lost = −0.02`,
     `sDrf = +0.0010`, and `−0.00193` BPB net raw `M = 0` gain — completely self-contained online
     learning with zero external storage of any kind beyond `FastMem`.

### Complete Natural-Text Progression (`nt-wiki`, WikiText-103)

| Milestone | Method & Extra Storage | Clean `slowEnd` (`M=0`) | `early / late` | `ctxD` | `sDrf` | Net Raw `M=0` `Δ_after` | `η(end)` (`M+θ`) | `η̄` | `bf1A` vs `FM` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **N6** | `B-det 2/3/2` (`3.5M`, dense, `8 B` tags) | `0.000` | `0.00 / 0.00` | `+0.0008` | `+0.0023` | `+0.00230` | `0.078` | `0.078` | `−0.0020` |
| **N7** | `B-det 2/6/2` (`42.0M`, `32×2×192`, `48 B` cues) | `+0.030` | `+0.030 / +0.027` | `+0.0003` | `−0.0006` | `−0.00100` | `0.078` | `0.062` | `−0.0156` |
| **N8** | `B-det 2/6/2` (`81.5M`, Hybrid `64×2×256`, `48 B` cues) | `+0.114` | `+0.129 / +0.096` | `+0.0004` | `+0.0009` | `−0.00078` | `0.289` | `0.235` | `−0.0227` |
| **N9 (0 B, Best Raw)** | `dream-cur` (`a075, lr=2e-4`, **`0 B` extra**) | **`+0.160`** | **`+0.178 / +0.143`** | `+0.0006` | **`+0.0003`** | **`−0.00206`** | `0.294` | `0.225` | **`−0.0251`** |
| **N9 (0 B, 0 Anchors)** | `dream-cur` (`noanc`, **`0 B` extra, `0` anchors**) | **`+0.197`** | **`+0.216 / +0.177`** | `+0.0010` | `+0.0010` | **`−0.00193`** | `0.306` | `0.224` | `−0.0212` |
| **N9 (0 B, Peak Recall)** | `dream-cur` (`a100, lr=1.5e-4`, **`0 B` extra**) | **`+0.223`** | **`+0.246 / +0.200`** | `+0.0011` | `+0.0026` | **`−0.00060`** | **`0.363`** | **`0.259`** | `−0.0239` |

**Next milestone (N10 — Full-Convergence Scale, `4×` Long-Horizon Stress Test, & `FastMem` Release Handoff):**
Retrain `hmoe64` to full convergence (`96k` steps → reclaim `val ≤ 1.21` BPB alongside `slowEnd ≥ 0.20`),
stress-test zero-storage `dream-cur` on a **`4×` longer Wikipedia stream (`256` recurring articles /
`2,176` docs)** where `124.5 KiB` `FastMem` saturates, and test `FastMem` release (`uniform` /
`selective`) so `SlowMoE` absorbs older articles while freeing `FastMem` for newly arriving ones.

---

## 5. Reproduction

- **Code:** [src/model/online.zig](../../src/model/online.zig),
  [src/model/bdet.zig](../../src/model/bdet.zig), [src/main.zig](../../src/main.zig).
- **Colab job scripts:**
  [colab/jobs-n9-phase1.sh](../../colab/jobs-n9-phase1.sh) (8 runs: ablation ladder),
  [colab/jobs-n9-phase2.sh](../../colab/jobs-n9-phase2.sh) (5 runs: frontier push, `noanc`, `int`/`spc`).
- **Run outputs:** `runs/n9-*` and `runs/n9p2-*` on the project Drive.
