# Natural-text transfer check on WikiText-103 (N6 / Experiment L6)

*AHLM research report — December 2026 (N6 Phase 1; 25 Colab L4 runs; commit `b00ba9a`)*

---

## Summary

Milestones **N2–N5** ([N4 report](persistent_learning_n4.md), [N5 report](persistent_learning_n5.md))
developed and evaluated AHLM's persistent-learning architecture on the controlled synthetic
`WorldStream` (`doclex`) benchmark. Milestone **N6** (**Experiment L6** in the persistent-learning
plan) asks the decisive transfer question:

> Do Track 2 (`FastMem`), Track 1 + Track 2 (`B-det 2/3/2 + FastMem`), and N5 consolidation
> transfer from synthetic `WorldStream` to **unmodified real English text** (`WikiText-103`), and
> how do they compare against raw retrieval (`intros`) and online weight updates (`B0 OGD`,
> `B2 Replay`) on held-out Wikipedia articles?

Across **25 runs on NVIDIA L4** (4 models meta-trained from scratch on strictly disjoint
WikiText-103 article splits + 21 online stream evaluations across `blocked`, `interleaved`, and
`spaced` schedules):

**Bottom-line transfer verdict:**

| Component | Transfer Question | Empirical Outcome on WikiText-103 (`nt-wiki`) | Verdict |
|---|---|---|---|
| **Track 1 + Track 2 (`B-det 2/3/2 + FastMem`, `124.5 KiB`)** | Does chunk-thinned routed `FastMem` transfer to real English? | Beats Flat by **`−0.0626` BPB** at **`−42 %` inference FLOPs** (`8.59` vs `14.81` MFLOP/B); holds **`η(1/16/64) = 0.079/0.079/0.079`** (`100 %` 64-doc retention on `blocked`), **`η(end) = 0.106–0.109`** across all 3 schedules, **`F = 0.0000`**, **`ctxD = 0.0000`**, **`0 T`** online train FLOPs, and the **best `preqLater = 1.3907` BPB** of all 21 runs. | **Clear positive transfer** |
| **Track 2 alone (`Flat + FastMem`, `16 / 64 KiB`, `wl1 = 0.020`)** | Does byte-level `FastMem` transfer at the synthetic `wl1 = 0.020`? | Over-prunes byte-level writes (`β_body = 0.0005`, `Δ_mem` on `body_first ≈ 0`), collapsing to `η̄ = 0.002–0.007`—**20–30× lower** than `B-det + FastMem`. | **Negative at synthetic `wl1` (chunking decisive)** |
| **Online weight updates (`B0 OGD`, `B2 Replay`, `lr = 1e-4`)** | Do standard gradient updates improve raw BPB on real English streams? | Severe topic/unigram drift (`drf = +0.083..+0.531`, `ctxD = +0.060..+0.432`): raw `Δ_after` worsens by **`+0.073..+0.433` BPB** and `preqLater` degrades to `1.4627–1.5620` (worse than frozen `1.4155`), while small `benefit_0` (`0.024–0.038`) inflates drift-corrected `η` above `1.0` (`1.08–3.04`). | **Degraded raw BPB (drift-inflated `η` mirage)** |
| **N5 Consolidation (`--method consolidate`)** | Does zero-raw-doc consolidation help on real English? | Functional `θ_0` anchoring cuts drift **`5–6×`** vs `B0`/`B2` (`drf = +0.040`, `ctxD = +0.033`, `preqLater = 1.4346`, `Π = 0.0307` vs `0.0612`), confirming anchor transfer, but raw `Δ_after` still worsens `+0.032` and trails `0`-FLOP `B-det + FastMem`. | **Anchor transfers; trails `0`-FLOP `FastMem`** |

---

## 1. Natural-Text WorldStream Construction (`nt-wiki`)

To test unmodified real English with **zero changes to the Zig training or online evaluation
code**, [scripts/build_n6_wiki.py](../../scripts/build_n6_wiki.py) converts `Salesforce/wikitext`
(`wikitext-103-raw-v1`) directly into standard WorldStream v1 binary packages:

- **Strict article-level disjointness:** Long Wikipedia articles (`≥ 10` non-empty segments) are
  partitioned deterministically into strictly disjoint sets for `train`, `val`, `stream`
  (eval `data_seed = 1` and tuning `data_seed = 2`), `controls` (never-seen worlds for drift
  measurement), and `fillers`. No article ever crosses splits.
- **Document format (`2,048` B per doc, `4,096` B windows):** Each document starts with an
  8-byte world tag `#NNNNNN\n` followed by unmodified English prose from that article. `doc 0`
  (the introduction) carries the article title and opening lead (`header_world` class on the title
  and opening section); subsequent `2,048`-byte chunks (`doc 1..k`) form later documents of the
  same world.
- **Natural entity-term byte classes:** Article-specific non-stopword terms (`len ≥ 4`, excluding
  the top-500 training-split words) that appear in `doc 0` are marked `body_first` on their first
  occurrence in a later document (`5.38 %` of val test body bytes) and `body_recur` on subsequent
  occurrences (`5.32 %`), giving a natural-text analogue of WorldStream's novel-lexicon classes.
- **Exact cancellation of unknown `p*`:** `*.nll` files are written as `0.0f32` (`true_bpb = 0.0`).
  Because every online metric (`benefit_0`, `gain`, `drift`, `η(d)`, `F`, `ctxD`, `drf`, `Π`) is a
  paired difference between model BPBs on matched probes, the unknown true entropy `H(p*)` cancels
  identically.
- **Corpus scale (`nt-wiki`, `data_seed = 1`):**
  - `train`: `98,304` 4-KiB windows (`402.7 MB`, `50.1 %` paired-context windows).
  - `val`: `256` paired 4-KiB windows (`1.05 MB`, `128` paired worlds).
  - `streams` (`blocked`, `interleaved`, `spaced`): `544` docs (`~1.1 MB`, `96` worlds: `64`
    recurring + `32` episodic) with `896` probes (`320` events on `blocked`, `272` on
    `interleaved`/`spaced`). Sample held-out stream articles: *Castle Rising (castle)*, *Hedley
    Verity*, *Angolan Civil War*, *Cross of Gold speech*, *American Beauty (1999 film)*,
    *Backmasking*, *James Milner*, *Death Valley National Park*.

---

## 2. Meta-Training Results on Unmodified WikiText-103

Four models were trained from scratch on `data/nt-wiki` (FP16 tensor cores, NVIDIA L4,
[colab/jobs-n6-phase1.sh](../../colab/jobs-n6-phase1.sh)):

| Model | Arch | Steps | Params | Forward MF/B | Mem | `B/chunk` | `val` BPB | `Δ_ctx` | `Δ_never` | `g4` Gain (`Share`) | `η_mem(d=0 / k=64)` | `Δ_mem` `body_first` (`M` vs `M=0`) | `β_hdr / β_body` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n6-flat-base` | Flat `L=4` | 36k | 3.28M | 14.81 | 0.0 K | 1.00 | 1.3448 | 1.3694 | 1.4102 | `0.4036` (`0.367`) | — | — | — |
| `n6-flat-fm16` | Flat + FM | 48k | 3.32M | 14.90 | 15.7 K | 1.00 | 1.3326 | 1.3658 | 1.4069 | `0.3255` (`0.307`) | `0.028 / 0.035` | `−0.0002` (`2.0043 / 2.0045`) | `0.0105 / 0.0017` |
| `n6-flat-fm64` | Flat + FM | 48k | 3.36M | 14.99 | 62.5 K | 1.00 | 1.3269 | 1.3607 | 1.3988 | `0.3133` (`0.299`) | `0.018 / 0.040` | `+0.0006` (`1.9895 / 1.9888`) | `0.0125 / 0.0005` |
| **`n6-bdet-fm128`** | **`B-det 2/3/2` + FM** | 64k | 5.86M | **8.59 (`−42 %`)** | 124.5 K | **3.72** | **1.2822** | **1.3170** | **1.3529** | `0.3105` (**`0.514`**) | **`0.093 / 0.100`** | **`−0.0209`** (`1.7868 / 1.8077`) | **`0.0268 / 0.0018`** (`15×`) |

**Key meta-training observations:**

1. **Hierarchical chunking (`B-det 2/3/2`) delivers a massive real-English quality-and-compute win:**
   Compressing raw UTF-8 bytes into `3.72`-byte learned subword chunks (`target-ratio = 4`,
   `ratio-weight = 0.03`) lowers validation BPB by **`−0.0626` BPB** vs `n6-flat-base` (`−0.0447`
   vs `n6-flat-fm64`) while cutting forward inference FLOPs by **`42 %`** (`8.59` vs `14.81`
   MFLOP/byte) and raising in-context `g4` share from `0.367 → 0.514`.
2. **FastMem actually learns natural-text entity recall inside `B-det`, but not inside `Flat` at
   `wl1 = 0.020`:**
   - On `n6-bdet-fm128`, the zero-vs-populated `FastMem` val probe cuts `body_first` BPB by
     **`−0.0209` BPB** (`1.8077 → 1.7868`, `η_first = 0.071`), reaches `η_mem = 0.093 / 0.099 /
     0.110 / 0.100` across `K = 1 / 4 / 16 / 64` interleaved worlds with **zero decay up to 64
     worlds**, and self-organizes **`15×` write selectivity** onto article leads
     (`β_hdr = 0.0268` vs `β_body = 0.0018`).
   - On `n6-flat-fm64`, the identical `wl1 = 0.020` penalty over-regularized byte-level writes
     (`β_body = 0.00046`), leaving `body_first` completely unchanged (`1.9895` vs `1.9888`) and
     `η_mem(d=0) = 0.018`.

---

## 3. Complete Online Stream Results (21 Runs on `nt-wiki`)

All 21 online evaluations on held-out `nt-wiki` (`544` stream docs, `96` unseen Wikipedia articles;
`η*` marks drift-inflated values where raw `Δ_after` and `preqLater` degraded worse than frozen):

| Run | Schedule | Mem | Train TFLOP | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | `lost` | `F` (`F_raw`) | `ctxD` | `drf` | `Π` | `preqIntro` | **`preqLater`** | Raw `Δ_after` (`τ → end`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n6-base-frozen-blk` | `blk` | 0 K | 0 | `0.000 / 0.000 / 0.000` | `0.000 → 0.000 (0.000)` | 0.000 | — | `+0.0000 (+0.0000)` | `0.0000` | `0.0000` | 0.0201 | 1.3342 | 1.4155 | `1.4807 → 1.4807` |
| `n6-base-ret16-blk` | `blk` | 16 K | 0 | `1.000 / 1.000 / 0.000` | `1.000 → 0.114 (0.127)` | 0.064 | 0.89 | `+0.0270 (+0.0270)` | `0.0000` | `0.0000` | 0.0228 | 1.3342 | 1.4228 | `1.4503 → 1.4773` |
| `n6-base-ret16-int` | `int` | 16 K | 0 | `1.000 / 0.841 / 0.528` | `0.000 → 0.000 (0.000)` | 0.264 | — | `+0.0000 (+0.0000)` | `0.0000` | `0.0000` | — | 1.3341 | 1.4497 | `1.4830 → 1.4830` |
| `n6-base-ret64-int` | `int` | 64 K | 0 | `1.000 / 1.000 / 0.873` | `0.362 → 0.362 (0.289)` | 0.581 | 0.00 | `+0.0000 (+0.0000)` | `0.0000` | `0.0000` | — | 1.3341 | 1.4404 | `1.4711 → 1.4711` |
| `n6-flat-fm16-blocked` | `blk` | 15.7 K | 0 | `0.005 / 0.005 / 0.005` | `0.049 → 0.006 (0.008)` | 0.007 | 0.87 | `+0.0008 (+0.0009)` | `0.0000` | `−0.0007` | 0.0281 | 1.3003 | 1.4328 | `1.4604 → 1.4613` |
| `n6-flat-fm16-interleaved` | `int` | 15.7 K | 0 | `0.002 / −0.001 / −0.000` | `0.010 → 0.005 (0.008)` | 0.004 | 0.54 | `+0.0001 (+0.0002)` | `0.0000` | `−0.0007` | — | 1.3003 | 1.4331 | `1.4621 → 1.4623` |
| `n6-flat-fm16-spaced` | `spc` | 15.7 K | 0 | `−0.002 / 0.001 / −0.001` | `0.019 → 0.006 (0.010)` | 0.004 | 0.69 | `+0.0003 (+0.0002)` | `0.0000` | `−0.0007` | — | 1.3002 | 1.4331 | `1.4528 → 1.4531` |
| `n6-flat-fm64-blocked` | `blk` | 62.5 K | 0 | `0.005 / 0.004 / 0.003` | `0.004 → 0.001 (0.003)` | 0.003 | 0.84 | `+0.0001 (+0.0002)` | `0.0000` | `−0.0007` | 0.0255 | 1.2971 | 1.4294 | `1.4570 → 1.4573` |
| `n6-flat-fm64-interleaved` | `int` | 62.5 K | 0 | `0.005 / 0.005 / 0.004` | `0.000 → −0.001 (0.006)` | 0.005 | — | `+0.0000 (+0.0000)` | `0.0000` | `−0.0006` | — | 1.2969 | 1.4295 | `1.4582 → 1.4582` |
| `n6-flat-fm64-spaced` | `spc` | 62.5 K | 0 | `0.005 / 0.004 / 0.003` | `0.012 → 0.010 (0.001)` | 0.002 | 0.16 | `+0.0000 (+0.0000)` | `0.0000` | `−0.0007` | — | 1.2969 | 1.4295 | `1.4492 → 1.4492` |
| **`n6-bdet-fm128-blocked`** | `blk` | **124.5 K** | **0** | **`0.079 / 0.079 / 0.079`** | **`0.107 → 0.104 (0.106)`** | **0.093** | **0.03** | **`+0.0001 (+0.0007)`** | **`0.0000`** | **`+0.0002`** | 0.0430 | **1.2428** | **1.3907** | **`1.4154 → 1.4161`** |
| **`n6-bdet-fm128-interleaved`** | `int` | **124.5 K** | **0** | **`0.074 / 0.070 / 0.071`** | **`0.099 → 0.102 (0.108)`** | **0.090** | **−0.02** | **`−0.0000 (+0.0000)`** | **`0.0000`** | **`+0.0003`** | — | **1.2428** | **1.3911** | **`1.4191 → 1.4191`** |
| **`n6-bdet-fm128-spaced`** | `spc` | **124.5 K** | **0** | **`0.076 / 0.072 / 0.072`** | **`0.126 → 0.126 (0.109)`** | **0.090** | **0.00** | **`−0.0000 (+0.0000)`** | **`0.0000`** | **`+0.0003`** | — | **1.2428** | **1.3909** | **`1.4078 → 1.4078`** |
| `n6-base-b0-blk` *(drift)* | `blk` | 192.0 K | 198 | `1.593* / 1.384* / 0.974*` | `5.095* → 1.881* (1.972*)` | 1.473* | 0.63 | `+0.0978 (+0.1212)` | `+0.1892` | `+0.2355` | 0.0612 | 1.5393 | 1.5101 | `1.5377 → 1.6589` *(worse)* |
| `n6-base-b0-int` *(drift)* | `int` | 192.0 K | 198 | `1.361* / 1.260* / 0.906*` | `2.227* → 1.538* (2.116*)` | 1.511* | 0.31 | `+0.0226 (+0.0267)` | `+0.1424` | `+0.1900` | — | 1.4608 | 1.5620 | `1.5957 → 1.6224` *(worse)* |
| `n6-base-b2-16k-2x-blk` *(drift)* | `blk` | 16.0 K | 198 | `0.719* / 1.126* / 0.886*` | `3.418* → 1.767* (1.813*)` | 1.349* | 0.48 | `+0.0503 (+0.0864)` | `+0.1809` | `+0.2341` | 0.0590 | 1.5039 | 1.5226 | `1.5746 → 1.6611` *(worse)* |
| `n6-base-b2-64k-1x-blk` *(drift)* | `blk` | 64.0 K | 99 | `0.178* / 0.522* / 0.482*` | `1.340* → 1.316* (1.330*)` | 0.906* | 0.02 | `+0.0007 (+0.0259)` | `+0.0603` | `+0.1051` | 0.0509 | 1.3962 | 1.4627 | `1.5199 → 1.5458` *(worse)* |
| `n6-base-b2-64k-1x-int` *(drift)* | `int` | 64.0 K | 99 | `0.171* / 0.515* / 0.465*` | `1.266* → 1.081* (1.296*)` | 0.880* | 0.15 | `+0.0061 (+0.0061)` | `+0.0738` | `+0.0831` | — | 1.3666 | 1.4795 | `1.5243 → 1.5305` *(worse)* |
| `n6-base-b2-64k-4x-blk` *(drift)* | `blk` | 64.0 K | 395 | `1.768* / 1.755* / 1.500*` | `6.574* → 3.041* (3.198*)` | 2.349* | 0.54 | `+0.1075 (+0.2974)` | `+0.4317` | `+0.5308` | 0.1101 | 1.6045 | 1.5578 | `1.6215 → 1.9189` *(catastrophic)* |
| `n6-con-fm64-cps-blk` | `blk` | 63.6 K | 197 | `0.417* / 0.230* / 0.015` | `1.820* → 0.437* (0.465*)` | 0.240* | 0.76 | `+0.0260 (+0.0323)` | `+0.0328` | `+0.0401` | 0.0307 | 1.3271 | 1.4346 | `1.4575 → 1.4898` *(worse)* |
| `n6-con-bdet128-gen-blk` | `blk` | 125.6 K | 42 | `0.052 / 0.105 / 0.243` | `−0.068 → −0.026 (−0.009)` | 0.117 | 0.61 | `−0.0007 (−0.0016)` | `+0.0976` | `+0.0969` | 0.0717 | 1.3265 | 1.4925 | `1.5166 → 1.5150` *(worse)* |

---

## 4. Mechanistic Analysis

### 4.1 Why `B-det 2/3/2 + FastMem` transferred cleanly while `Flat + FastMem` collapsed

On synthetic `doclex` (`ws-doclex-s0`), world-specific lexicon bindings live in a compact `~120`-byte
header where byte-level `FastMem` (`wl1 = 0.020`) easily isolates the few informative bytes. On real
`2,048`-byte English Wikipedia documents, however, informative proper nouns and domain phrases are
spread across multi-byte words inside a much larger prose lead:

- **In `Flat + FastMem`**, `FastMem` operates at every raw byte (`2,048` steps/doc). Under the same
  `wl1 = 0.020` penalty tuned on `doclex`, byte-level write gates collapsed to `β_body = 0.0005`
  and `β_hdr = 0.0125`, writing almost no usable signal (`η̄ = 0.002–0.007`).
- **In `B-det 2/3/2 + FastMem`**, the boundary detector first groups English into `3.72`-byte
  subword chunks (`~550` chunks/doc)—cutting write volume nearly `4×` and presenting coherent
  subword/entity representations to `FastMem`. As a result, `FastMem` learned `15×` lead-vs-body
  selectivity (`β_hdr = 0.0268 / β_body = 0.0018`), achieved `20–30×` higher stream retention than
  `Flat + FastMem`, and held **`η(1) = 0.079 → η(64) = 0.079` (`100 %` 64-doc retention)** and
  **`η(end) = 0.106–0.109`** across all three stream schedules with **`0.0000` context damage**,
  **`0.0000` forgetting**, and **`0` online training FLOPs**.

Notice also that `n6-bdet-fm128` beats even raw retrieval (`ret16-blk` `1.4228`, `ret64-int`
`1.4404`) on `preqLater` (`1.3907–1.3911`) because its hierarchical backbone starts `−0.06` BPB
stronger while `FastMem` adds drift-free cross-document memory at `0` context-window overhead
(whereas `ret16/ret64` retrieve on `Flat` and achieve exact `η = 1.000` only for articles still in
the raw intro buffer, dropping to `0.000` upon eviction).

### 4.2 Why standard online gradient updates (`B0`, `B2`) failed on real English — and why `η` alone hid it

Every weight-update baseline (`B0 OGD`, `B2 Replay`, and both N5 runs) produced **worse raw BPB**
on held-out Wikipedia articles than the frozen model (`n6-base-frozen-blk`: `finAfter = 1.4839`,
`preqLater = 1.4155`):

- `n6-base-b0-blk` (`lr = 1e-4`, `4×`): `finAfter = 1.6594` (**`+0.1755` BPB worse**),
  `preqLater = 1.5101` (`+0.0946` worse), `ctxD = +0.1892`, `drf = +0.2355`.
- `n6-base-b2-64k-1x-blk` (`lr = 1e-4`, `1×`, lowest-drift `B2`): `finAfter = 1.5485`
  (**`+0.0646` worse**), `preqLater = 1.4627` (`+0.0472` worse), `ctxD = +0.0603`, `drf = +0.1051`.
- `n6-base-b2-64k-4x-blk`: catastrophic collapse (`finAfter = 1.9174`, `drf = +0.5308`,
  `ctxD = +0.4317`).

**Why drift-corrected `η` printed `1.32–3.04` despite catastrophic raw BPB loss:**
On synthetic `doclex`, `benefit_0 = Δ_never(θ_0) − Δ_ctx(θ_0)` is large (`~0.11–0.14` BPB). On
unmodified 2-KiB English prose, most bytes are shared English (`~89 %` `body_shared`), so
`benefit_0` over the full body is only **`0.024–0.038` BPB**. When online gradient updates push the
model off general English onto the narrow topic/unigram distribution of the 96 stream articles,
unseen control articles (`Δ_never`) degrade by `+0.235` BPB while stream articles (`Δ_after`)
degrade by `+0.175` BPB. The drift-corrected numerator `(Δ_after(θ_0) − Δ_after(θ)) + (Δ_never(θ) −
Δ_never(θ_0)) = −0.175 + 0.235 = +0.060` BPB is positive—and dividing by `benefit_0 = 0.038`
yields **`η > 1.5` even though the model got `+0.175` BPB worse on the target articles!**

This establishes a crucial evaluation rule for natural-text continual learning: **paired `η` is
only interpretable when control drift `|drf|` and context damage `|ctxD|` are small relative to
`benefit_0`**, and must always be audited alongside **raw `Δ_after`** and **prequential
`Δ_later`**.

### 4.3 N5 consolidation on natural text

- **`n6-con-fm64-cps-blk` (`gen-cur --cur-per-step`, `θ_0` anchor):** Functional `θ_0` anchoring
  transferred directly to English—cutting `drf` by **`5.9×`** (`+0.2355 → +0.0401`), `ctxD` by
  **`5.8×`** (`+0.1892 → +0.0328`), `Π` by **`2×`** (`0.0612 → 0.0307`), and `preqLater` from
  `1.5101 → 1.4346` compared to FLOP-matched `B0` / `B2-16K-2x` (`198 T`). However, because
  `n6-flat-fm64`'s `FastMem` teacher was nearly silent (`KL_before = 0.0008`), the `gen-cur`
  updates still degraded raw `Δ_after` by `+0.032` (`1.4575 → 1.4898`).
- **`n6-con-bdet128-gen-blk` (pure `gen`, `lr = 3e-4`, `24` steps):** `lr = 3e-4` overshot the
  subtle English `FastMem` teacher (`KL 0.0008 → 0.0200`), causing `+0.097` drift and negative
  slow-only retention (`slowEnd = −0.128`).

---

## 5. Persistent-Learning Program Synthesis (N2–N6)

Together, N2–N6 answer the four core hypotheses of `ahlm_persistent_learning_v0.1`:

1. **Benchmark & online-update baselines (N2–N3):** Built `WorldStream` (`doclex`) with paired
   counterfactual evaluation (`η`, `F`, `ctxD`, `drf`, `Π`) and showed standard online gradient
   descent (`B0 OGD`) forgets `92.4 %` of early worlds on blocked synthetic streams and degrades raw
   general-English BPB by `+0.18` BPB on WikiText-103.
2. **Sparse routed gated delta-rule `FastMem` (N4):** Beat `B0 OGD` by **`3–8×`** on synthetic
   `WorldStream` at **`0` test-time training FLOPs** and `0.0000` context damage (`η̄ = 0.205–0.243`
   at `64 KiB` Flat; `91.9 %` 64-doc retention and `η(end) = 0.206` at `128 KiB` `B-det 2/3/2`),
   while leaving Gate G6's strict `16 KiB` raw-retrieval floor (`η̄ ≥ 0.44`) unmet.
3. **Zero-raw-document consolidation (N5):** Proved generative self-replay + soft-KL distillation
   genuinely transfers knowledge from `FastMem` into `M = 0` slow weights (`slowEnd = +0.032..+0.062`,
   `early > late` forgetting reversal) and invented functional `θ_0` anchoring (`10–25×` drift
   reduction, `η(1) → 0.99`), while diagnosing why Gate G7 cannot pass at `3.3M` params (the full-buffer
   `B1` multitask oracle itself caps at `η(end) = 0.145` in slow weights).
4. **Natural-text transfer (N6):** Confirmed that **Track 1 + Track 2 (`B-det 2/3/2 + FastMem`)**
   is the clear winning architecture on unmodified English WikiText-103—combining `−0.0626` BPB
   better language modeling, `−42 %` lower inference FLOPs, `100 %` 64-doc retention (`η = 0.079`,
   `η(end) = 0.106–0.109`), `0.0000` forgetting/context damage, and the best prequential BPB of
   every method tested.

**Clear next directions if continuing beyond N6:**
- **Natural-text `wl1` & ablation sweep:** Train `n6-bdet-base` (no `FastMem`) to separate
  chunking vs `FastMem` on prequential BPB, and sweep lower `wl1 ∈ {0.002, 0.005}` on both `B-det`
  and `Flat` (testing whether relaxing write sparsity lifts `B-det + FastMem` well above `η = 0.10`
  and revives byte-level `Flat + FastMem`).
- **Low-LR online weight updates:** Sweep `lr ∈ {1e-5, 2e-5}` for `B0`/`B2` on `nt-wiki` to find
  whether a non-degrading online-SGD regime exists on real English.
- **Scale the slow backbone:** Raising slow capacity above `3.3M` parameters (both deeper layers
  above `FastMem` and higher `d_model`) is the primary lever to lift the `B1` slow-weight ceiling
  needed for Gate G7 consolidation.
