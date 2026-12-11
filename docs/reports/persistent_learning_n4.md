# Persistent learning without forgetting via sparse routed fast memory (N4)

*AHLM research report — December 2026 (N2–N4, Phases 2–11; commits `9203f9b` through `462cd1e`)*

---

## Summary

Following the small-scale hierarchy study ([hierarchy_at_small_scale.md](hierarchy_at_small_scale.md)),
AHLM opened a second research line on **persistent learning without catastrophic forgetting**:
can a small byte-level Transformer (`~3.3M` parameters) absorb novel per-world lexicons from a
single introduction and retain them across hundreds of intervening documents, under a strict
persistent-state byte budget and zero test-time gradient updates?

To measure this without guesswork, we built **WorldStream** (`N2`), a synthetic stream benchmark
with exact Bayesian reference code lengths `p*`, paired drift-corrected retention metrics `η(d)`,
and three ordering schedules (`interleaved`, `blocked`, `spaced`). We then established online
weight-update (`B0 OGD`) and raw-storage retrieval (`retrieve`) baselines (`N3`), and designed,
debugged, and scaled a **sparse top-2 routed gated delta-rule fast memory** (`FastMem`, `N4`) in
both a flat 4-layer byte Transformer and a hierarchical `B-det (2/3/2)` chunked model across ten
experimental phases (Phases 2–11).

**Bottom-line verdict on the preregistered gates:**

| Gate | Criterion | Result | Status |
|---|---|---|---|
| **G4** (in-context baseline) | `share ≥ 0.80` and `gain ≥ 0.05` bit/B on paired `body_first` | Flat `1.12–1.21` (`gain 0.17–0.20`); `B-det` on `s12`: `0.921` | **Met** |
| **G5a** (weight updates struggle one-shot) | Best damage-bounded B0 OGD `η(16) < 0.50` on `interleaved` | Best B0 (`1e-4 × 4`, `mixed`): `η(16) = 0.017` (`30×` below threshold) | **Met** |
| **G5b** (forgetting is real) | Best B0 OGD loses `≥ 50 %` of `η(τ)` on `blocked` (3 seeds) | **`92.4 % ± 0.2 %`** lost (`η(τ) 0.36 → η(end) 0.028`, `F = +0.037`) | **Met** |
| **G6** (restated, `S = 16 KiB`) | `η̄ ≥ 2× B0` (`0.060`) **and** `η̄ ≥ 1.5 × R(16 KiB)` (`0.44` vs `intros 8` `0.291`) at `≤ 1.2×` FLOPs | Beats `2× B0` (`0.092` `int` / `0.101` `blk`, **3× B0**); trails `intros 8` (`0.32× R(16 KiB)`) | **Partially met (retrieval floor open)** |

**Key empirical findings:**

1. **Sparse routed `FastMem` decisively outperforms online gradient updates (`B0 OGD`) at `0`
   test-time training FLOPs, `0.0000` context damage, and near-zero forgetting (`F ≤ 0.0003`):**
   - At the strict **`S = 16 KiB`** budget (`16,120 B`, `int8`, `830×` smaller than `B0`'s `13.4 MB`
     weights), `ws0-fm-flat-wu-dv8-i8-16k` reaches **`η(64) = 0.182`** (`10.7×` B0's `η(16)`),
     **`η̄ = 0.092 / 0.101 / 0.089`** (`3.1–3.4×` 3-seed B0 OGD `0.030 ± 0.008`), and `F = +0.0003`.
   - At **`S = 64 KiB`** (`63,984 B`, `int8`), our single-seed Flat champion
     `ws0-fm-flat-wu-dv8-i8-64k` reaches **`val BPB = 1.54318`** (`−0.028` better than any baseline
     on `ws-doclex-s0`), **`η(1) = 0.578 / 0.718 / 0.647`**, **`η(64) = 0.350 / 0.357 / 0.348`**,
     **`η̄ = 0.205 / 0.243 / 0.218`** (**6.8–8.1× B0 OGD**), and positive end-of-stream recall
     (`end_all = +0.060 / +0.129 / +0.087`) across all 544 documents (~1.1 MB).
   - At **`S = 16 KiB`**, `FastMem` already beats raw-introduction LRU retrieval (`intros 8`,
     `end = +0.015`) on **64-world end-of-stream capacity by `4.3×`** (`B-det 16 KiB`:
     `end = +0.065`, `F = 0.0000`, `0.0 %` lost). At **`S = 64–128 KiB`**, `FastMem` beats a
     `128 KiB` raw FIFO document buffer (`fifo 64`, `η(64) = 0.000`, `η̄ = 0.12` / `0.169` all-64).
2. **Track 1 hierarchy (`B-det 2/3/2`) unexpectedly becomes a major stabilizer and capacity
   multiplier for Track 2 `FastMem`:**
   - Flat `FastMem` exhibits **seed-level basin bi-modality** at `64 KiB` (`3-seed` confirmation at
     `wl1 = 0.020`: `η̄ = 0.061 ± 0.035`, splitting between an ultra-selective header-only basin
     with `51–178×` header/body write ratio and a higher-recall body-indexed basin).
   - Hierarchical `B-det 2/3/2 + FastMem` (`~9.0 MF/B`, **40 % fewer inference FLOPs than Flat**)
     compresses the memory write stream `~3–4×` via learned chunks, producing **zero collapses
     across 5/5 runs** and strict monotonic scaling from `16 → 64 → 128 KiB` on `ws-doclex-s0`
     (`η(64): 0.044 → 0.096 → 0.131`; `end_all: +0.030 → +0.065 → +0.101`).
   - On **`ws-doclex-s12` (`ρ = 0.25` shared motifs)**, `ws12-fm-bdet2-wu-dv16-i8-128k` meets
     Gate G4 (`0.921`) and **beats Flat `64 KiB` by `6×`** (`η̄ = 0.200 / 0.219 / 0.208` vs
     `0.033 / 0.045 / 0.028`), keeping **`91.9 %`** of its `d = 1` gain at `d = 64`
     (`η(1/4/16/64) = 0.223 / 0.221 / 0.216 / 0.205`, `body_first` `99.7 %` retention) and setting
     an all-time end-of-stream record (`end_all = +0.196 / +0.206 / +0.200`, `F = +0.0001`).
3. **Six mechanistic bugs and architectural discoveries drove the gain from `η = 0.000` to
   `η(64) = 0.350`:** step-0 self-erasure and the cold-start horizon trap; readout `RMSNorm(y)`
   scale-cheating and the FP16 quantization cliff (fixed by `--mem-soft-norm`); the step-0
   dead-gate trap (fixed by `--mem-wl1-warmup 0.25`); the `d_v` readout bottleneck (`d_v = 4 → 8`
   gives a `3–5×` jump); lossless `2×` state packing via per-bank symmetric `int8`; and chunk-rate
   write thinning via `B-det`.

---

## 1. Question, gates, and protocol

### 1.1 Research question

Standard Transformers adapt rapidly *in context* (when a document's lexicon fits inside the
attention window), but lose that knowledge the moment the document leaves the window. Conversely,
standard gradient-based online learning (`B0 OGD`) updates millions of weights, damages in-context
abilities, and suffers catastrophic forgetting across unrelated intervening documents.

N4 tests whether a **small, fixed-byte, associative fast memory (`FastMem`)** meta-trained end-to-end
inside a byte-level Transformer can bridge this gap:

- **One-shot retention:** absorb a world's novel lexicon from a single 2 KiB introduction and
  retain it after `d ∈ {1, 2, 4, 8, 16, 32, 64}` unrelated distractor documents.
- **Multi-world capacity without forgetting:** hold dozens of worlds concurrently over a 544-document
  stream (`~1.11 MB`) with `0` test-time gradient steps and `0.0000` degradation of in-context skill.
- **Honest byte accounting:** beat both gradient-based weight updates (`B0 OGD`) and raw-storage
  retrieval (`retrieve`) at the *same* persistent byte budget `S`.

### 1.2 Paired drift-corrected metrics (v0.2)

Early N3 measurements (v0.1) showed that unpaired metrics are easily distorted by world-set offsets,
global stream drift, and context damage (`Δctx` degradation shrinks the denominator and spuriously
inflates `η`). All N3/N4 results use **metrics v0.2** (`src/model/online.zig`):

Let `Δ = model_bpb − exact_p*_bpb` be the excess bits/byte on held-out test documents of a world
(`4` test docs per world). For any world `w`, let `A` denote `Δafter` (test doc prefixed with an
unrelated filler introduction), `C` denote `Δctx` (test doc prefixed with `w`'s own true
introduction), `N` denote `Δnever` averaged over the `C = 16` never-introduced control worlds, and
subscript `0` denote the frozen meta-trained model before the stream begins.

- **Episodic retention at delay `d`:**
  $$\eta(d) = \frac{(A_{\text{pre}} - A_d) - (N_{\text{pre}} - N_d)}{A_0 - C_0}$$
  where `pre` is evaluated immediately before `w`'s introduction. The denominator `A_0 − C_0` is
  fixed at the frozen meta-trained in-context benefit (`frozen` yields exactly `0.000` on every
  paired quantity).
- **Recurring-world retention and forgetting:** for each of the `K = 64` recurring worlds `j`, let
  `τ_j` be the first checkpoint after `j`'s last document and `end` be the final checkpoint.
  Retention `η_j(t)` uses the same paired drift-corrected formula relative to `t = 0`. Forgetting is:
  $$F_j = \bigl(A_j(\text{end}) - A_j(\tau_j)\bigr) - \bigl(N(\text{end}) - N(\tau_j)\bigr), \qquad \text{forgetting share} = 1 - \frac{\eta(\text{end})}{\eta(\tau)}$$
- **Capacity summary score `η̄`:** mean of `η(64)` (episodic retention after 64 distractors) and
  recurring-world `η(end)` at the end of the stream.
  - *Audit note (2026-12-07, `9203f9b`):* on `interleaved`, 27 of the 64 recurring worlds finish in
    the final checkpoint interval (`τ_j = end`), so the forgetting subset averages over the 37 older
    worlds (`end`), while `end_all` averages over all 64 recurring worlds. Both are logged in
    `summary.json`, and `η̄` uses `end_all` (`(η(64) + η_all(end)) / 2`) in all Phase 3–11 runs.
- **Safety diagnostics:** `Δctx` damage (`C_end − C_0`, identically `0.0000` for any method with
  frozen slow weights and reset-clean `ctx` probes) and control drift (`N_end − N_0`).

### 1.3 Preregistered gates (restated prior to deciding runs)

- **G4 (in-context baseline, restated):** on paired validation windows, `gain = Δnever − Δctx ≥ 0.05`
  bits/byte on `body_first` bytes (the first occurrence of a world motif in a test body, where only
  the introduction reveals its spelling) and `share = gain / (Δnever(body_first) − Δctx(body_recur)) ≥ 0.80`.
- **G5a (one-shot weight learning is hard; gates N4):** the best damage-bounded `B0 OGD` setting
  (prequential `Δ` no worse than `frozen` on the tuning stream) satisfies `η(16) < 0.50` on `interleaved`.
- **G5b (forgetting is real; gates N5):** on `blocked`, that `B0` setting loses at least half of
  what it stored (`1 − η(end)/η(τ) ≥ 0.50`, with `η(τ) ≥ 0.05`).
- **G6 (fast memory capacity, restated 2026-12-04 before any N4 run):** at persistent budget
  **`S = 16 KiB`** (enough for 8 raw 2 KiB introductions, or `~170 B/world` across 96 worlds —
  larger than each world's `122 B` pool entropy, smaller than its `572 B` header or `2,048 B` intro),
  a fast memory passes G6 when on the `interleaved` stream (3 seeds, `≤ 1.2×` flat inference FLOPs):
  $$\bar{\eta} \ge 2 \times \bar{\eta}_{\text{B0}}, \qquad \bar{\eta} \ge 1.5 \times R(16\,\text{KiB}), \qquad \bar{\eta} \ge R(16\,\text{KiB}) + 0.15$$
  where `R(S)` is the best raw-document retrieval policy at budget `S`. Why restated from the v0.1
  `128 KiB` replay budget? At `128 KiB`, `fifo 64` already achieves `η(16) = 1.000` verbatim, so
  `S = 16 KiB` is where raw storage runs out of slots and genuine compression can win.

---

## 2. The WorldStream benchmark (N2) and baselines (N3)

### 2.1 WorldStream (`doclex`) specification

Generated deterministically by `ahlm-bench wsgen --preset doclex` (`src/synth/worldstream.zig`):

- Each **world** has a unique 6-digit `#tag` and a lexicon pool of 48 per-world motif spellings
  drawn over a byte alphabet (`~976 bits ≈ 122 B` of world-specific information at `ρ = 0`, or
  `730 bits ≈ 91 B` at `ρ = 0.25` where 12 of 48 motifs are shared across all worlds).
- A world's **introduction** (`2,048 B`) opens with a `~552–572 B` delimiter-structured header
  listing its motif spellings, followed by a `~1,480 B` body. Subsequent documents (`later(w)`,
  `2,048 B`) contain only the `#tag` and a body drawn from that world's lexicon (no header).
- **Exact reference `p*`:** exact forward-algorithm code lengths are computed for every byte:
  - `ws-doclex-s0` (`ρ = 0`): val exact BPB `1.2794` (test body `1.2111`, `body_first` `8.1 %` of
    test body bytes); stream exact BPB `1.2389` across all three schedules.
  - `ws-doclex-s12` (`ρ = 0.25`): val exact BPB `1.2349` (test body `1.2226`, `body_first` `6.2 %`).
- **Meta-training windows (`T = 4096`):** `98,304` paired 2-document windows (`50 %` `[intro(w), doc(w)]`,
  `50 %` `[unrelated, doc(w)]`).
- **Evaluation streams (`544` documents, `1.11 MB`):** `K = 64` recurring worlds (`8` docs each) +
  `E = 32` episodic worlds (`1` intro each, probed at `d ∈ {1, 2, 4, 8, 16, 32, 64}`), plus `C = 16`
  never-introduced control worlds, evaluated under three orderings of the *same* documents:
  - `interleaved`: uniform random shuffle (each world's intro first);
  - `blocked`: all 8 documents of each recurring world consecutively;
  - `spaced`: introductions every 4 slots, recurrences at expanding gaps `4 · 2^k`.

### 2.2 N3 baselines: `B0 OGD` and raw retrieval (`ws-doclex-s0`)

**B0 OGD tuning & 3-seed G5a / G5b confirmation.** A 12-point grid (`lr ∈ {1e-4, 3e-4, 1e-3, 3e-3}
× {1, 4, 16}` AdamW steps/doc, `mixed` context) on the separate tuning stream (`data-seed 2`) showed
that aggressive updates (`3e-4 × 16`) wreck prequential coding (`0.880` vs `0.443` frozen, `Δctx +0.51`).
The best damage-bounded setting (`1e-4 × 4`, `mixed`, `13.4 MB` weights + `196,608 B` `last_of`
context buffer, `~45 MF/B` test training FLOPs) confirmed **G5a** and **G5b** across 3 seeds:

| Meta run (`ws-doclex-s0`, `d=256, L=4`, `3.28M` params) | Val BPB (G4 share) | `int` `η(16)` | `int` `η(64)` | `int` `end` / `η̄` | `blk` `η(τ)` / `η(end)` | `blk` share lost | `blk` `F` | `int` `Δctx` dmg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws0-l1-36k` (s1, strict f32) | `1.59324` (`1.149`) | `0.017` | `0.031` | `0.033` / `0.032` | `0.372` / `0.029` | **92.3 %** | `+0.0354` | `+0.015` |
| `ws0-l1-36k-s2` (FP16 TC) | `1.58047` (`1.125`) | — | — | `0.016` / `0.022` | `0.349` / `0.026` | **92.6 %** | `+0.0362` | — |
| `ws0-l1-36k-s3` (FP16 TC) | `1.57199` (`1.171`) | — | — | `0.040` / `0.037` | `0.363` / `0.028` | **92.3 %** | `+0.0407` | — |
| **3-seed B0 OGD mean ± sd** | `1.5819 ± 0.0107` | `0.017` | `0.031` | `0.030` / **`0.030 ± 0.008`** | `0.361` / `0.028` | **`92.4 % ± 0.2 %`** | `+0.0374` | `+0.015` |

*Note:* on `ws0-l1-36k` (s1), recomputing `interleaved` `end` over all 64 recurring worlds raises
B0 `1e-4 × 4` slightly (`end_all = 0.049`, `η̄ = 0.040`).

**Raw-document retrieval reference `R(S)` (`ws-doclex-s0`, `0` test train FLOPs):**

| Policy, slots | Stored `S` | `η(1)` | `η(8)` | `η(16)` | `η(32)` | `η(64)` | `end` (37 / all-64) | `η̄` (37 / all-64) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fifo` 4 | `8 KiB` | `1.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.000` / — | `0.00` |
| `fifo` 16 | `32 KiB` | `1.00` | `1.00` | `0.00` | `0.00` | `0.00` | `0.000` / — | `0.00` |
| `fifo` 64 | `128 KiB` | `1.00` | `1.00` | `1.00` | `1.00` | `0.00` | `0.232` / `0.337` | `0.12` / `0.169` |
| `intros` 2 | `4 KiB` | `1.00` | `0.80` | `0.51` | `0.06` | `0.06` | `0.000` / — | `0.03` |
| `intros` 4 | `8 KiB` | `1.00` | `0.91` | `0.80` | `0.49` | `0.13` | `0.000` / — | `0.07` |
| **`intros` 8 (G6 ref)** | **`16 KiB`** | `1.00` | `0.96` | `0.83` | `0.77` | `0.57` | **`0.015`** / **`0.009`** | **`0.291`** / `0.287` |
| `intros` 16 | `32 KiB` | `1.00` | `1.00` | `1.00` | `0.88` | `0.77` | `0.110` / — | `0.44` |
| `intros` 64 | `128 KiB` | `1.00` | `1.00` | `1.00` | `1.00` | `1.00` | `0.758` / — | `0.88` |

`R(16 KiB) = 0.291` sets the binding G6 floor at **`η̄ ≥ 0.44`** (`1.5 × 0.291 = 0.437`;
`0.291 + 0.15 = 0.441`). Notice how `intros 8` achieves its score: it keeps **8 recent introductions
verbatim** (`η(64) = 0.57`), while holding almost none of the 64 recurring worlds at stream end
(`end = 0.015` / `0.009`).

---

## 3. Architecture: sparse routed gated delta-rule `FastMem`

`FastMem` (`src/model/fastmem.zig`, CUDA kernels in `src/model/kernels.cu`) is a single associative
memory layer inserted between Transformer blocks that maintains a persistent state tensor
`M ∈ R^{G × d_k × d_v}` across documents in a stream while all slow weights stay frozen at test time.

### 3.1 Sparse top-`r` routed gated delta rule

At each memory step `t` (every byte in Flat, or every chunk boundary in `B-det`), given the
RMS-normalized residual state `x_t ∈ R^d`:

1. **Shared projections and L2-normalized keys/queries:**
   $$q_t = \frac{W_q x_t}{\|W_q x_t\|_2 + \epsilon}, \qquad k_t = \frac{W_k x_t}{\|W_k x_t\|_2 + \epsilon}, \qquad v_t = W_v x_t, \qquad \beta_t = \sigma(w_\beta^\top x_t + b_\beta)$$
   with optional decay `γ_t = 0.5 + 0.5 σ(w_γ^\top x_t + b_γ)` (disabled by default: `γ_t ≡ 1`
   so unused banks never decay).
2. **Sparse top-`r` bank routing (`r = 2` throughout Phases 2–11):**
   a linear router `W_r ∈ R^{G × d}` selects the top-`r` banks `I_t = topk(W_r x_t, r)` with softmax
   weights `w_{t,j} = softmax(logits_{I_t})_j`. Only the `r` active banks are read and updated at
   step `t`; the remaining `G − r` banks experience **zero interference**.
3. **Read-before-write delta rule on each active bank `h ∈ I_t`:**
   $$y_t = \sum_{j=1}^{r} w_{t,j} \, \bigl(M_{t-1}^{(h_j)\top} q_t\bigr), \qquad e_{t,j} = v_t - M_{t-1}^{(h_j)\top} k_t, \qquad M_t^{(h_j)} = \gamma_t M_{t-1}^{(h_j)} + (w_{t,j} \beta_t) \, k_t e_{t,j}^\top$$
4. **Soft-normalized residual readout (`--mem-soft-norm`, introduced in Phase 5):**
   $$\Delta x_t = W_o \left( g_o \odot \frac{y_t}{\sqrt{\frac{1}{d_v}\|y_t\|_2^2 + 1.0}} \right)$$
   Using `eps = 1.0` instead of standard `1e-5` RMSNorm ensures `Δx_t → 0` smoothly as `M → 0`,
   closing both the `M = 0` discontinuity and the `write_l1` scale-cheating loophole (Section 5.2).

### 3.2 Exact BPTT, quantization, regularization, and training curriculum

- **Exact chunked-replay backward:** `M` is checkpointed every `ckpt_stride = 16` steps during
  forward and replayed forward in shared memory during backward using saved `e_t`, avoiding
  division by `γ_t` and remaining exact to `fp32` for arbitrary sequence lengths.
- **Honest persistent byte accounting (`S`):** between segments/documents, `M` is quantized to the
  exact precision it is stored and read in:
  - `fp16` (`16b`): `S = 2 · G · d_k · d_v` bytes (e.g., `G = 64, d_k = 16, d_v = 8` → `16,384 B = 16 KiB`).
  - Per-bank symmetric `int8` + `fp16` scale (`8b`): `S = G · (d_k · d_v + 2)` bytes
    (e.g., `G = 124, d_k = 16, d_v = 8` → `16,120 B ≤ 16 KiB`; `G = 248, d_k = 32, d_v = 8` →
    `63,984 B ≤ 64 KiB`; `G = 248, d_k = 32, d_v = 16` → `127,472 B ≤ 128 KiB`).
- **Auxiliary regularizers:**
  - **EMA Switch load balancing (`bal = 0.002`, `bal_ema = 0.01`):** tracks long-horizon bank usage
    across batches instead of penalizing single-segment specialization.
  - **Write-gate L1 sparsity with warmup (`--mem-wl1-warmup 0.25`):** adds `write_l1 · mean(β_t)`
    (nats) during writes, held at `0` for the first `25 %` of training so the retrieval circuit forms
    first, then ramped linearly over the next `40 %` of training.
- **Stateful mini-stream training & horizon curriculum (`--mem-reset-sched`):** `75 %` of training
  steps run `8`-document stateful mini-streams (`T = 2048` per doc, carrying `M` across segments in
  a `512`-document ring buffer) and `25 %` run standard `T = 4096` paired in-context windows (with
  `M = 0` so in-context skill stays intact). The reset interval grows smoothly on a curriculum
  **`2 → 4 → 8 → 16 → 64 → 256` documents** across training.

### 3.3 Integration into Flat vs Hierarchical `B-det (2/3/2)`

- **Flat (`d = 256, L = 4`, `~3.31–3.40M` params, `~14.9 MF/B`):** `FastMem` is inserted after
  layer `3` (`--mem-layer 3`), giving 3 self-attention layers below memory to bind `#tag` and
  multi-byte motifs before querying/writing, and 1 layer above to decode memory readouts into byte
  logits.
- **Hierarchical `B-det (2/3/2)` (`d = 256`, `enc = 2, main = 3, dec = 2`, `~9.0 MF/B`):** `FastMem`
  sits inside the chunk-rate main trunk after main layer `2` (`--mem-layer 2`, `40 %` fewer total
  FLOPs/byte than Flat). A causal boundary mask skips memory writes on non-boundary bytes, updating
  `M` only at chunk transitions (`~3–4×` fewer write steps per document).

---

## 4. Experimental progression (Phases 2–11)

All runs below use **zero test-time training FLOPs** and incur **`0.0000` `Δctx` damage**. Unless
noted, `ws-doclex-s0` (`ρ = 0`) is used; Flat runs train for `48k` steps (`36k` in Phase 2) and
`B-det 2/3/2` runs train for `64k` steps (at lower total FLOPs and shorter wall time than Flat).

### 4.1 Milestone progression (Phases 2 → 11)

| Phase | Representative run | Key change | `S` (prec) | Val BPB (G4) | `int` `η(1)` | `int` `η(16)` | `int` `η(64)` | `int` `end_all` | `int` `F` | `int` `η̄` | `blk` `η̄` | `spc` `η̄` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N3 ref | `B0 OGD 1e-4 × 4` (3-seed mean) | Online AdamW (`45 MF/B`) | `13.4 MB` | `1.5819` (`1.15`) | `0.047` | `0.017` | `0.031` | `0.030` | `+0.0041` | `0.030` | — | — |
| **P2** | `ws0-fm-routed-16k` | First test (`L=2, bb=-2, reset=96`) | `16K` (`16b`) | `1.5857` (`1.17`) | `0.000` | `0.000` | `0.000` | `-0.001` | — | `-0.001` | `0.000` | `0.000` |
| **P2c** | `ws0-fm-cur-routed64-16k` | `L=3, bb=-4.5`, EMA bal, curriculum | `16K` (`16b`) | `1.5717` (`1.18`) | `0.521` | `0.288` | `0.066` | `0.004` | — | `0.034` | `0.055` | `0.034` |
| **P3** | `ws0-fm-p3-r128-dv4-16k` | `wl1=0.05`, `G=128, dv=4`, `reset→256` | `16K` (`16b`) | `1.5815` (`1.20`) | `0.041` | `0.039` | `0.033` | `0.028` | `+0.0001` | `0.030` | — | — |
| **P5** | `ws0-fm-flat-sn-wl15-16k` | `--mem-soft-norm` (`11.1×` hdr sel.) | `16K` (`16b`) | `1.5884` (`1.18`) | `0.286` | `0.198` | `0.074` | `0.000` | — | `0.034` | `0.044` | — |
| **P5** | `ws0-fm-bdet2-sn-wl5-16k` | `B-det 2/3/2` + `soft-norm` | `16K` (`16b`) | `1.6388` (`0.67`) | `0.244` | `0.205` | `0.145` | `0.007` | — | `0.076` | `0.076` | `0.076` |
| **P6** | `ws0-fm-bdet2-sn-wl15-16k` | `B-det` `wl1=0.015` (**`0.0 %` lost**) | `16K` (`16b`) | `1.6392` (`0.79`) | `0.099` | `0.088` | `0.073` | **`0.065`** | **`-0.0000`** | `0.066` | `0.068` | `0.064` |
| **P7** | `ws0-fm-flat-wu-dv4-16k` | `--mem-wl1-warmup 0.25` (`G=128`) | `16K` (`16b`) | `1.5758` (`1.20`) | `0.339` | `0.263` | `0.149` | `0.022` | `-0.0005` | `0.086` | `0.091` | `0.088` |
| **P8** | `ws0-fm-flat-wu-128k` | `dv=4 → 8` jump (`G=256, dk=32`) | `128K` (`16b`) | `1.5753` (`1.02`) | `0.486` | `0.398` | `0.274` | `-0.004` | `-0.0011` | `0.135` | `0.169` | `0.134` |
| **P9** | `ws0-fm-flat-wu-dv8-i8-16k` | `dv=8` + `int8` (**`16 KiB` champ**) | **`16K` (`8b`)** | `1.5874` (`1.15`) | `0.340` | `0.281` | **`0.182`** | `+0.002` | `+0.0003` | **`0.092`** | **`0.101`** | **`0.089`** |
| **P9** | **`ws0-fm-flat-wu-dv8-i8-64k`** | `dv=8` + `int8` (**Flat all-time peak**) | **`64K` (`8b`)** | **`1.5432` (`1.13`)** | **`0.578`** | **`0.494`** | **`0.350`** | **`+0.060`** | **`+0.0003`** | **`0.205`** | **`0.243`** | **`0.218`** |
| **P10** | `ws0-fm-flat-wu-dv16-i8-128k` | `dv=16` + `int8` (`bb=-2.0`, drift-free) | `128K` (`8b`) | `1.5711` (`1.20`) | `0.488` | `0.408` | `0.284` | `+0.036` | `-0.0000` | `0.160` | `0.181` | `0.160` |
| **P10** | **`ws0-fm-bdet2-wu-dv16-i8-128k`** | `B-det` `dv=16` + `int8` (`s0` `end` record) | **`128K` (`8b`)** | `1.6396` (`0.74`) | `0.148` | `0.143` | `0.131` | **`+0.101`** | **`+0.0001`** | `0.116` | `0.127` | `0.117` |
| **P11** | `ws0-fm-flat-wu-dv8-i8-64k-wl20` | **3-seed** Flat `64K` (`wl1=0.020`) | `64K` (`8b`) | `1.5843 ± 0.0008` | `0.123` | `0.110` | `0.088` | `+0.033` | `+0.0001` | `0.061 ± 0.035` | `0.065` | `0.061` |
| **P11** | **`ws12-fm-bdet2-wu-dv16-i8-128k`** | **`s12` (`ρ=0.25`) `B-det` breakthrough** | **`128K` (`8b`)** | **`1.5351` (`0.92`)** | **`0.223`** | **`0.216`** | **`0.205`** | **`+0.196`** | **`+0.0001`** | **`0.200`** | **`0.219`** | **`0.208`** |

### 4.2 Capacity scaling (`S = 16 → 64 → 128 KiB`, `ws-doclex-s0`)

Comparing the best matched `int8` / `soft-norm` + `wl1-warmup` models against `B0 OGD` and raw
retrieval (`intros` and `fifo`) at identical persistent-state byte budgets:

| Budget `S` | `B-det 2/3/2` `FastMem` (`9.0 MF/B`) `η(64)` / `end_all` / `η̄` (`int`) | Flat `FastMem` (`14.9 MF/B`) `η(64)` / `end_all` / `η̄` (`int`) | `retrieve intros` `η(64)` / `end` / `η̄` | `retrieve fifo` `η(64)` / `end_all` / `η̄` |
|---|---|---|---|---|
| **`16 KiB`** | `0.044` / `+0.030` / `0.037` (`dv=4`)<br>*(`wl15` fp16: `0.073` / **`+0.065`** / `0.066`)* | **`0.182`** / `+0.002` / **`0.092`** (`dv=8, i8`) | `0.57` / `+0.015` (`+0.009` all) / `0.291` | `0.00` / `0.000` / `0.00` *(at 32 KiB)* |
| **`64 KiB`** | `0.096` / `+0.065` / `0.080` (`dv=8, i8`) | **`0.350`** / **`+0.060`** / **`0.205`** *(peak s1)*<br>*(`wl20` 3-seed: `0.088` / `+0.033` / `0.061 ± 0.035`)* | *(32K: `0.77` / `+0.110` / `0.44`)* | — |
| **`128 KiB`** | **`0.131`** / **`+0.101`** / **`0.116`** (`dv=16, i8`)<br>*(on `s12`: **`0.205`** / **`+0.196`** / **`0.200`**)* | `0.284` / `+0.036` / `0.160` (`dv=16, i8`) | `1.00` / `+0.758` / `0.88` | `0.00` / `+0.337` / `0.169` *(37-w: `0.12`)* |

Two structural contrasts stand out:
1. **`B-det 2/3/2` scales strictly monotonically across every budget with zero collapse (5/5 runs):**
   from `16 → 64 → 128 KiB`, `η(64)` rises `0.044 → 0.096 → 0.131` (`80 % → 87 % → 88.5 %`
   retention of `η(1)`), `end_all` rises `+0.030 → +0.065 → +0.101`, and `η̄` rises `0.037 → 0.080 →
   0.116` (`blocked: 0.043 → 0.090 → 0.127`).
2. **Flat reaches higher peak `η(64)` (`0.350`) when it enters the body-indexed basin, while `B-det`
   reaches higher long-horizon `end` (`+0.101` on `s0`, `+0.196` on `s12`)** because chunking reduces
   per-document overwrite pressure by `3–4×`.

### 4.3 Cross-regime generalization: `ws-doclex-s0` (`ρ = 0`) vs `ws-doclex-s12` (`ρ = 0.25`)

Phase 11 tested whether the Phase 9–10 recipes transfer unchanged to `ws-doclex-s12` (`25 %` shared
motifs across all worlds, `~25 %` lower per-world entropy):

| Run (`ws-doclex-s12`, `ρ = 0.25`) | Arch (`MF/B`, `S`) | Val BPB (G4) | `val η(1/4/16/64)` | `int` `η(1/4/16/64)` | `int` `bf(1→64)` | `int` `end_all` | `int` `F` | `int` `η̄` | `blk` `end_all` / `η̄` | `spc` `end_all` / `η̄` |
|---|---|---:|---|---|---|---|---:|---:|---|---|
| `ws12-fm-flat-wu-dv8-i8-64k-wl20` | Flat (`14.9`, `64K`) | `1.50799` (`1.182`) | `0.228/0.203/0.163/0.146` | `0.161/0.156/0.134/0.098` | `+0.0270→+0.0278` | `-0.033` | `-0.0001` | `0.033` | `+0.015` / `0.045` | `-0.024` / `0.028` |
| **`ws12-fm-bdet2-wu-dv16-i8-128k`** | **B-det (`9.0`, `128K`)** | **`1.53506` (`0.921`)** | **`0.327/0.336/0.271/0.196`** | **`0.223/0.221/0.216/0.205`** | **`+0.0350→+0.0349`** | **`+0.196`** | **`+0.0001`** | **`0.200`** | **`+0.206` / `0.219`** | **`+0.200` / `0.208`** |

On `ws-doclex-s12`, `B-det 2/3/2` jumped `+0.18` in G4 share (`0.739 → 0.921`, **passing Gate G4**)
and nearly doubled its `s0` persistent-learning score (`η̄: 0.116 → 0.200`, `end_all: +0.101 → +0.196`),
keeping **`91.9 %`** of its `d = 1` gain at `d = 64` and **`99.7 %`** of its `body_first` gain across
64 distractor documents. By contrast, Flat `64 KiB` suffered `+0.0061` control drift on `s12` that
pushed `interleaved end_all` negative (`-0.033`), leaving `B-det` ahead by **`6.1×`** on `η̄`.

---

## 5. Six mechanistic discoveries

Every major jump in N4 came from diagnosing a specific failure mode in training logs and probe
trajectories rather than blind hyperparameter search:

### 5.1 Step-0 self-erasure, per-segment Switch penalty, and the cold-start trap (Phases 2–2c)

Phase 2 produced exact `η = 0.000` despite healthy weights and non-zero drift (`-0.0018 / -0.0047`).
Ladder-of-complexity diagnostics (Phase 2b) isolated four coupled causes:
1. **Step-0 self-erasure:** initializing `b_β = −2.0` (`β ≈ 0.12`) caused the `1,500` body bytes of
   `intro(w)` to attenuate its own `550`-byte header by `(1 − 0.12/32)^{1500} ≈ 0.0036` before the
   introduction even ended.
2. **Per-segment Switch penalty:** penalizing bank imbalance over an 8-document segment (`~5` worlds)
   cost `+0.092 bits/B` (> the entire `0.072` possible memory gain), forcing per-token scattering.
   Switching to EMA usage (`bal_ema = 0.01`, `bal = 0.002`) fixed routing immediately.
3. **Shallow placement (`L = 2`):** moving `FastMem` to `L = 3` gave the lower layers enough depth
   to bind `#tag` with delimiter-stripped motifs.
4. **Cold-start horizon trap:** at `reset = 2` (Rung 1), sparse top-2 routed `FastMem` recovered
   **`70–77 %`** of full in-context benefit (`3.3×` dense multi-head at `1.4×` higher speed); yet
   starting directly at `reset = 96` (Rung 2) buried the nascent circuit in `~50` distractor worlds
   (`g_o` shrank `2.19 → 0.59`, `η = 0.000`). A smooth **horizon curriculum (`2→4→8→16→64→256`)**
   broke the trap in Phase 2c (`η(1) = 0.521, η(16) = 0.288`).
5. **Decay (`γ`) tracks BPTT horizon:** adding learned decay `γ` boosted `η(1) = 0.719` and
   `η(4) = 0.616` inside the 8-doc BPTT window, then collapsed to `0.004` at `d = 32`. Fixing
   `γ ≡ 1` is essential for long-horizon retention beyond the BPTT unroll length.

### 5.2 Readout `RMSNorm(y)` scale-cheating and the FP16 cliff (Phases 3–5)

When `write_l1` was added in Phases 3–4 to stop body-only overwrites, models drove `β̄ → 0.0001`
during steps `1k–24k` (while `reset ≤ 8` had no inter-segment `fp16` quantization), relying on
scale-invariant readout `RMSNorm(y)` (`eps = 1e-5`) to amplify `1e-5`-magnitude `M^T q` vectors back
to unit norm. At step `24k`, `reset = 16` triggered inter-segment `fp16` quantization, which
underflowed `M` to zero, spiked `|g| → 0.943`, forced `β̄` to jump `350×` (`0.0001 → 0.0806`), and
collapsed `η(1)`.

Replacing readout `RMSNorm(y)` with **soft-norm (`eps = 1.0`, `--mem-soft-norm`)** in Phase 5 made
signal amplitude scale linearly with `‖y‖` for small `M`. That single 1-line change eliminated the
FP16 cliff, cut control drift by `5×` (`-0.0119 → -0.0022`), and unlocked **spontaneous header
selectivity** — the gate learned on its own to write `11.1×` (`Phase 5`), `16.1×` (`Phase 6`),
`85×` (`Phase 8`), and up to **`178×`** (`Phase 11`) more strongly on world headers than on bodies.

### 5.3 The step-0 dead-gate trap (Phases 6–7)

With `soft-norm` active, applying `write_l1 ≥ 0.015` from step 0 killed high-bank / small-`d_v`
geometries (`bdet2-sn-dv4-16k` hit `β̄ = 0.0000`, `η = 0.000`) because at initialization `∂L/∂β` is
smaller than `write_l1`. Adding **`--mem-wl1-warmup 0.25`** (hold `write_l1 = 0` for the first 25 %
of training, then ramp linearly over `+40 %`) completely resolved the dead-gate trap, reviving
`bdet2-wu-dv4-16k` (`0.000 → 0.044`, `80 %` retention) and lifting Flat `16 KiB` to `η̄ = 0.086`.

### 5.4 The `d_v` readout bottleneck and free `2×` capacity from per-bank `int8` (Phases 8–9)

Phase 8's capacity sweep revealed a striking asymmetry between key dimension `d_k` and value
dimension `d_v`:
- Holding `G = 256, d_k = 32` fixed and changing **only `d_v = 4 → 8`** (`64K → 128K` fp16) jumped
  `val body_first η` by **`5.0×`** (`+0.077 → +0.388`), `η(64)` by **`4.4×`** (`0.062 → 0.274`),
  and `η̄` by **`3.0×`** (`0.045 → 0.135`). Step-8k logs confirmed that `d_v = 4` at `G = 256`
  failed to cross the retrieval grokking jump before `write_l1` turned on (`val η(1) = 0.45–0.53`
  vs `1.17–1.36` at `d_v = 8`).
- Meanwhile, **per-bank symmetric `int8` + `fp16` scale** suffered **zero quality loss** relative to
  `fp16`: at matched `G ≈ 256, d_k = 16, d_v = 4`, `int8 16 KiB` beat `fp16 32 KiB` on every metric
  (`val 1.57124` vs `1.57515`, `η(64) 0.043` vs `0.028`, `η̄ 0.028` vs `0.021`). Combining `d_v = 8`
  with `int8` immediately produced our all-time `16 KiB` (`η̄ = 0.092`) and `64 KiB` (`η̄ = 0.205`)
  champions in Phase 9.

### 5.5 Flat basin bi-modality across seeds (Phases 9–11)

Multi-seed checks on Flat `64 KiB` (`dv = 8, int8`) in Phases 10–11 uncovered **two distinct
training basins** separated by the step-4k–12k grokking transition before `write_l1` ramps up:

| Flat `64 KiB` (`G=248, dk=32, dv=8, int8`) run | `wl1` / `bb` | Basin | `β_hdr / β_body` | Val BPB | `int` `η(64)` | `int` `end_all` | `int` `η̄` | `blk` `η̄` |
|---|---|---|---|---:|---:|---:|---:|---:|
| `ws0-fm-flat-wu-dv8-i8-64k` (P9, s1) | `0.030` / `-3.5` | **Body-indexed** | `0.0006 / 0.0684` | **`1.54318`** | **`0.350`** | **`+0.060`** | **`0.205`** | **`0.243`** |
| `ws0-fm-flat-wu-dv8-i8-64k-s3` (P10, s3) | `0.030` / `-2.0` | **Body-indexed** | `0.0004 / 0.0175` | `1.57450` | `0.178` | `+0.091` | `0.134` | `0.146` |
| `ws0-fm-flat-wu-dv8-i8-64k-wl20-s3` (P11, s3) | `0.020` / `-2.0` | **Body-indexed** | `0.0004 / 0.0188` | `1.58341` | `0.146` | `+0.052` | `0.099` | `0.105` |
| `ws0-fm-flat-wu-dv8-i8-64k-wl20-s1` (P11, s1) | `0.020` / `-2.0` | **Header-only** | **`0.0355 / 0.0002` (`178×`)** | `1.58496` | `0.073` | `+0.037` | `0.055` | `0.057` |
| `ws0-fm-flat-wu-dv8-i8-64k-wl20-s2` (P11, s2) | `0.020` / `-2.0` | **Header-only** | **`0.0253 / 0.0005` (`51×`)** | `1.58453` | `0.046` | `+0.011` | `0.029` | `0.032` |
| `ws0-fm-flat-wu-dv8-i8-64k-s2` (P10, s2) | `0.030` / `-2.0` | Over-pruned | `0.0004 / 0.0077` | `1.59007` | `0.030` | `+0.008` | `0.019` | `0.014` |

In the **header-only basin**, the model writes *exclusively* on header bytes (`51–178×` selectivity)
with near-zero drift (`-0.002`), yielding clean but modest `η̄ ≈ 0.03–0.06`. In the **body-indexed
basin**, the model stores motif representations during body bytes as well (`β_body ≈ 0.02–0.07`),
unlocking much higher recall (`η̄ ≈ 0.10–0.21`, `val = 1.543`), because body-indexed keys match
body queries identically at test time. Lowering `wl1` to `0.020` eliminated over-pruning (`3/3`
seeds positive across every schedule, `mean η̄ = 0.061 ± 0.035`), but did not deterministically select
the body-indexed basin.

### 5.6 Why hierarchical chunking (`B-det 2/3/2`) stabilizes persistence and wins on `ρ = 0.25`

In Track 1 ([hierarchy_at_small_scale.md](hierarchy_at_small_scale.md)), `B-det` only beat flat
models at `16 KiB` context (`doclex16`), not at short windows. Inside `FastMem`, however, `B-det
2/3/2` brings three structural advantages:
1. **3–4× write thinning:** each document produces `~530–670` chunk steps instead of `2,048` byte
   steps, directly multiplying memory half-life (`80–92 %` retention at `d = 64`, `F ≤ 0.0001`).
2. **Zero collapse across seeds and capacities:** `5/5` `wl1-warmup` `B-det` runs converged cleanly
   with strict monotonic scaling from `16 → 64 → 128 KiB`.
3. **Synergy with shared motifs (`ρ = 0.25`):** on `ws-doclex-s0` (`ρ = 0`), every motif spelling
   is novel to every world, stressing `B-det`'s 2-layer local encoder (`G4 ≈ 0.74`). With `25 %`
   shared motifs (`ws-doclex-s12`), local chunks align with stable cross-world sub-motifs, lifting
   `B-det` past Gate G4 (`0.921`) and multiplying `end_all` nearly `2×` (`+0.101 → +0.196`) while
   running at `9.0 MF/B` (`40 %` fewer inference FLOPs than Flat).

---

## 6. GPU and evaluation engineering

Long-horizon `FastMem` training (`48k–64k` steps of `T = 2048–4096` sequences with multi-horizon
`K ∈ {1, 4, 16, 64}` validation probes) initially took `~3.7 h` (strict f32) and later `~60 min` on
L4 / `~95–99 min` on T4. Three targeted GPU engineering passes cut wall time dramatically while
preserving bit-for-bit test parity (all 25–26 GPU unit tests passing):

1. **Dynamic per-warp `dS` scaling for FP16 Tensor Core attention (`9565d8e`, `f16_mm_pn_scaled`):**
   fixed `dO × 512` scaling underflowed FP16 subnormals at `T = 4096`; dynamic per-warp tile scaling
   stabilized `T = 4096` FP16 training and matched/beat strict f32 at **`3×` speed** (`3.74 h → 1.26 h`
   on T4).
2. **Performance Pass 1 (`4d61455`):** compacted per-bank CSR state checkpointing for `FastMem`
   (cutting `m_ckpt` footprint up to `64×` at `G = 256, r = 2`), fused single-kernel `adamw_fused`
   with persistent FP16 shadow weights + 2-slot activation cast cache (eliminating `80 %` / `50 %`
   optimizer bottlenecks in `gpt.optimizer` / `bflat.optimizer`), GPU `sum_f32`, and SFU `rope`.
3. **Performance Pass 2 (`a462506`):** direct FP16 activation pipeline (`rmsnorm_fwd_f16`,
   `rmsnorm_res_fwd_f16`, `gelu_fwd_f16`, `gelu_bwd_f16`, `rope_bwd_f16` feeding `gemmF16In`
   directly), coalesced `embed_bwd`, `float4` `hpgm_add_inplace`, bank-conflict-free `fm_routed`,
   double-batched + replicated-state `FastMem` validation probes (`K = 1/4/16/64`), and final-eval
   deduplication.

| Platform / workload | Before (`e6a3d76`) | After Pass 1 + Pass 2 (`a462506`) | Speedup |
|---|---:|---:|---:|
| Local RTX 3050 Ti — Flat `FastMem` step | `716.4 ms` | `502.0 ms` | **`1.427×`** |
| Local RTX 3050 Ti — `B-det FastMem` step | `647.4 ms` | `491.8 ms` | **`1.317×`** |
| Colab L4 — Flat `48k` full run | `59.9 min` (`218.9 kB/s`) | `42.7 min` (`307.2 kB/s`) | **`1.403×`** |
| Colab T4 — Flat `48k` full run | `94.4 min` (`138.8 kB/s`) | `77.9 min` (`168.4 kB/s`) | **`1.21×`** |
| Colab T4 — `B-det 2/3/2` `64k` full run | `99.3 min` (`176.0 kB/s`) | `74.1 min` (`235.8 kB/s`) | **`1.34×`** |

---

## 7. Interpretation

1. **Associative fast memory solves the catastrophic-forgetting and context-damage failure modes of
   online gradient descent.** Where `B0 OGD` updates `3.28M` slow weights (`13.4 MB`), spends
   `45 MF/B` on test-time backprop, damages in-context skill (`+0.015`), and loses **`92.4 %`** of
   what it learns on `blocked`, sparse top-2 routed `FastMem` freezes every slow weight (`0` test
   training FLOPs, `0.0000` context damage), compresses state by `105–830×`, forgets **`~0.0 %`**
   (`F ≤ 0.0003`), and beats `B0 OGD` by **`3–8×`** on `η̄`.
2. **Why `FastMem` beats `intros 8` on `end` at `16 KiB` yet trails it on `η(64)` (the compression
   vs verbatim-recall tradeoff):** `intros 8` stores 8 exact 2 KiB documents verbatim (`100 %`
   fidelity for those 8 worlds, `0 %` for the other 88 worlds → `η(64) = 0.57`, `end = 0.015`).
   Linear outer-product `FastMem` distributes capacity across *all 96 worlds simultaneously* —
   already beating `intros 8` by `4.3×` on 64-world `end` at `16 KiB` (`+0.065` vs `+0.015`) and
   beating `fifo 64` at `64–128 KiB` — but suffers signal-to-noise dilution per world because a
   single linear matrix `M^{(h)} ∈ R^{d_k × d_v}` can only store `≤ d_k` orthogonal associations
   cleanly before cross-talk degrades `η(1)` below `1.0`.
3. **Hierarchy and fast memory reinforce each other.** Chunking (`B-det`) was originally developed
   for long-context compute efficiency (Track 1); paired with `FastMem`, it simultaneously cuts
   inference FLOPs by `40 %`, stabilizes training across every seed, and boosts long-horizon
   retention up to `91.9 %` at `d = 64` and `+0.206` at stream end.

---

## 8. Limitations

1. **Gate G6's strict `16 KiB` retrieval floor (`η̄ ≥ 0.44`) is not yet met:** our best `16 KiB`
   model reaches `η̄ = 0.092` (`interleaved`) / `0.101` (`blocked`), a `4.8×` gap to `0.44`.
2. **Single-seed headline records & Flat seed variance:** the peak Flat `64 KiB` run
   (`ws0-fm-flat-wu-dv8-i8-64k`, `η̄ = 0.205`) and the `ws-doclex-s12` `B-det 128 KiB` breakthrough
   (`η̄ = 0.200`) are single-seed runs. Three-seed confirmation of Flat `64 KiB` at `wl1 = 0.020`
   (`η̄ = 0.061 ± 0.035`) showed large variance driven by header-only vs body-indexed basin selection.
3. **Missing `ws-doclex-s12` N3 baselines:** `B0 OGD` and `retrieve` (`intros 8`, `fifo 64`) have
   been run on `ws-doclex-s0` (`ρ = 0`), not yet on `ws-doclex-s12` (`ρ = 0.25`).
4. **Synthetic benchmark scope:** `WorldStream` uses fixed `2,048 B` documents and explicit `#tag`
   headers. Transfer to unstructured natural text without explicit entity/document headers remains
   untested.
5. **Single-layer `FastMem` only:** all experiments inserted one `FastMem` layer (`L = 3` in Flat,
   `main = 2` in `B-det`).

---

## 9. Open questions and next steps

1. **Multi-seed & baseline confirmation on `ws-doclex-s12`:** run 3 seeds of `ws12-fm-bdet2-wu-dv16-i8-128k`
   (plus `B-det 16 KiB` and `64 KiB` on `s12`) alongside `B0 OGD` and `retrieve` (`intros 8`,
   `fifo 64`) on `ws-doclex-s12` to lock down the cross-regime comparison.
2. **Closing the `16 KiB` gap toward `R(16 KiB)` (Gate G6):**
   - **Nonlinear / softmax slot memory or multi-head routed `FastMem`:** replacing linear outer-product
     readout with low-rank attention over compressed per-world slots could eliminate linear
     cross-talk and lift `η(1)` toward `0.9+` while preserving `int8` compression.
   - **Stabilizing Flat's body-indexed basin:** understand why `s1/s2` at `wl1 = 0.020` collapsed to
     header-only (`178×` selectivity) while `s3` entered the body-indexed basin, or explicitly pair
     header-selective writes with a shared world-tag key projector.
   - **Hierarchical `B-det` with stronger local decoder (`enc=2, main=3, dec=2` + `d_v = 8/16` at
     `16 KiB`):** test `B-det` `G = 124, d_k = 16, d_v = 8, int8` (`16,120 B`) on both `s0` and `s12`.
3. **N5 (slow-weight consolidation):** with **G5b** confirmed (`92.4 %` blocked forgetting) and N4
   `FastMem` reliably holding `~64` worlds with `F ≈ 0`, the next milestone is transferring
   fast-memory associations into slow weights during offline/replay consolidation so fast memory can
   be cleared without losing old worlds.

---

## 10. Reproduction

Everything is implemented from scratch in Zig `0.17.1` with runtime-loaded CUDA (driver API, NVRTC,
cuBLAS) and deterministic seeded RNG (`src/core/rng.zig`).

### 10.1 Build and dataset generation

```sh
zig build test                          # CPU + GPU unit tests (incl. FastMem gradcheck & int8)
zig build -Doptimize=ReleaseFast        # -> zig-out/bin/ahlm-bench

# WorldStream packages (deterministic)
./zig-out/bin/ahlm-bench wsgen --preset doclex --shared 0    --train-docs 98304 --val-docs 512 --test-docs 512 \
    --schedule blocked,interleaved,spaced   # -> data/ws-doclex-s0
./zig-out/bin/ahlm-bench wsgen --preset doclex --shared 0.25 --train-docs 98304 --val-docs 512 --test-docs 512 \
    --schedule blocked,interleaved,spaced   # -> data/ws-doclex-s12
```

### 10.2 Key runs and Colab job scripts

- **Flat `64 KiB` champion (`ws0-fm-flat-wu-dv8-i8-64k`, Phase 9):**
  ```sh
  ./zig-out/bin/ahlm-bench train --data data/ws-doclex-s0 --run ws0-fm-flat-wu-dv8-i8-64k \
      --arch flat --layers 4 --batch 4 --steps 48000 --warmup 300 --eval-every 1000 --seed 1 --fp16 \
      --mem-heads 248 --mem-dk 32 --mem-dv 8 --mem-topk 2 --mem-layer 3 --mem-int8 \
      --mem-soft-norm --mem-bb -3.5 --mem-bal 0.002 --mem-bal-ema 0.01 \
      --mem-write-l1 0.030 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256
  ./zig-out/bin/ahlm-bench online --run ws0-fm-flat-wu-dv8-i8-64k --schedule interleaved --method fastmem
  ```
- **Hierarchical `B-det 2/3/2` `128 KiB` breakthrough (`ws12-fm-bdet2-wu-dv16-i8-128k`, Phase 11):**
  ```sh
  ./zig-out/bin/ahlm-bench train --data data/ws-doclex-s12 --run ws12-fm-bdet2-wu-dv16-i8-128k \
      --arch bdet --enc-layers 2 --main-layers 3 --dec-layers 2 --window 31 --n-max 16 \
      --target-ratio 4 --ratio-weight 0.03 --batch 4 --steps 64000 --warmup 300 --eval-every 1000 \
      --seed 1 --fp16 --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 2 --mem-int8 \
      --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
      --mem-write-l1 0.020 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256
  ./zig-out/bin/ahlm-bench online --run ws12-fm-bdet2-wu-dv16-i8-128k --schedule interleaved --method fastmem
  ```

### 10.3 Code and job script map

- **Core implementation:**
  [src/model/fastmem.zig](../../src/model/fastmem.zig),
  [src/model/online.zig](../../src/model/online.zig),
  [src/model/train.zig](../../src/model/train.zig),
  [src/model/gpt.zig](../../src/model/gpt.zig),
  [src/model/bdet.zig](../../src/model/bdet.zig),
  [src/model/kernels.cu](../../src/model/kernels.cu),
  [src/synth/worldstream.zig](../../src/synth/worldstream.zig),
  [src/synth/wsbench.zig](../../src/synth/wsbench.zig).
- **Phase-by-phase Colab job scripts:**
  N3 G5b confirmation ([jobs-g5b-confirm.sh](../../colab/jobs-g5b-confirm.sh)),
  Phase 2 ([jobs-n4-phase2.sh](../../colab/jobs-n4-phase2.sh)),
  Phase 2b ([jobs-n4-phase2b.sh](../../colab/jobs-n4-phase2b.sh)),
  Phase 2c ([jobs-n4-phase2c.sh](../../colab/jobs-n4-phase2c.sh)),
  Phase 3 ([jobs-n4-phase3.sh](../../colab/jobs-n4-phase3.sh)),
  Phase 4 `B-det` ([jobs-n4-bdet.sh](../../colab/jobs-n4-bdet.sh)),
  Phase 5 ([jobs-n4-phase5.sh](../../colab/jobs-n4-phase5.sh)),
  Phase 6 ([jobs-n4-phase6.sh](../../colab/jobs-n4-phase6.sh)),
  Phase 7 ([jobs-n4-phase7.sh](../../colab/jobs-n4-phase7.sh)),
  Phase 8 ([jobs-n4-phase8.sh](../../colab/jobs-n4-phase8.sh)),
  Phase 9 ([jobs-n4-phase9.sh](../../colab/jobs-n4-phase9.sh)),
  Phase 10 ([jobs-n4-phase10.sh](../../colab/jobs-n4-phase10.sh)),
  Phase 11 ([jobs-n4-phase11.sh](../../colab/jobs-n4-phase11.sh)).
- **Full phase tables and raw run logs:** [README.md](../../README.md) (sections *WorldStream*, *Online-learning driver*, and *N4 Fast Memory — Phases 2–11*).
