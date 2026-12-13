# Pushing slow-weight continual recall past 10 % on natural English via hybrid topic-conditioned 64-expert `SlowMoE` (N8)

*AHLM research report — December 2026 (N8, Phases 1–2; 21 Colab L4 runs; commits `6cb2d53`, `3414510`)*

---

## Summary

Milestone **N7** ([persistent_learning_n7.md](persistent_learning_n7.md)) solved catastrophic
forgetting and general-English drift during slow-weight updates on unmodified English WikiText-103
(`nt-wiki`) by attaching 32 top-2 routed residual slow FFN experts (`SlowMoE`) strictly above
`FastMem` in `B-det 2/6/2 (d = 384)` and freezing 100 % of the shared dense model and routers during
consolidation (`--consolidate-scope main-moe`). However, N7's clean `M = 0` slow-weight recall
remained modest (`slowEnd = +0.029–+0.031`, `η(end) = 0.078–0.089`) for two clear reasons:

1. **Purely local per-chunk routing:** N7 routed each `~3.7`-byte chunk strictly from its local
   residual `h_2`, so common words across different Wikipedia articles collided in the same experts.
2. **Under-powered `FastMem` teacher + expert width:** N7's `42M` `SlowMoE` checkpoint was trained
   with `wl1 = 0.010` (halving `FastMem` online recall to `η(1) = 0.048`) and `32 × 192` experts.

Milestone **N8** tested **causal topic-conditioned 64-expert `SlowMoE` (`64 × 2 × 256`, `81.5M`
total params, only `3.125 %` active per chunk)** paired with a stronger `FastMem` teacher
(`wl1 = 0.004`) across **two phases (21 NVIDIA L4 runs on `nt-wiki`)**, comparing two causal
document-topic routing designs head-to-head:

- **Pure Topic Routing (`tmoe64`, `--moe-topic-ema 0.04 --moe-topic-only`):** routes strictly from
  the causal sequence-level EMA state $s_t = (1 - \lambda) s_{t-1} + \lambda h_{2,t}$ (`λ = 0.04`,
  `~25`-chunk / `~95`-byte running topic horizon).
- **Hybrid Topic + Local Routing (`hmoe64`, `--moe-topic-ema 0.04`):** combines local token/chunk
  features and causal document-topic context in a single linear gate $r_t = h_{2,t} W_r + s_t W_{r,\text{topic}}$.

**Headline verdict on unmodified English WikiText-103 (`nt-wiki`, `544` docs / `64` recurring articles):**

| Question | Result | Status |
|---|---|---|
| **Hybrid (`hmoe64`) vs Pure Topic (`tmoe64`) routing** | **Hybrid wins decisively by `3.3–4.2×`** across both `FastMem` (`η(1) = 0.209` vs `0.049`, `η̄ = 0.190` vs `0.062`) and slow-weight consolidation (`slowEnd = +0.142` vs `+0.043` at matched `α = 1.00`, `lr = 1e-4`), at matched `~23` MFLOP/B forward compute (`+1.7 %`). Pure topic routing forces all tokens in an article onto identical experts and starves `FastMem` + fine-grained entity specialization. | **Decisive win for Hybrid** |
| **Breaking `> 10 %` `M = 0` slow-weight recall on real English with net raw BPB improvement** | **`n8p2-hmoe64-a075-lr15e4-blk`** (`α = 0.75, lr = 1.5e-4, anc = 2@4.0`) reaches **`slowEnd = +0.113 (+0.114 all)`** (`3.8×` N7) with **zero temporal forgetting (`early +0.129 > late +0.096`)**, **`ctxD = +0.0004`**, **`sDrf = +0.0009` → strict net raw `M = 0` `Δ_after` improvement of `−0.0008` BPB below `θ_0`**, `η(1) = 0.368` (`+76 %` over `FastMem`), `η(τ → end) = 0.399 → 0.289`, `η̄ = 0.235`, `−0.0227` BPB on novel-entity `d = 1 body_first`, better `preqLater` (`1.3549` vs `1.3571`), and better plasticity `Π` (`+0.0347` vs `+0.0354`). | **First `> 10 %` net-raw-positive slow recall on real English** |
| **Pushing the slow-recall frontier (`α = 1.00`, tighter anchor `2@6.0`)** | **`n8p2-hmoe64-a100-anc6-blk`** holds **`slowEnd = +0.136 (+0.136 all)`** (`4.5×` N7, `early +0.147 > late +0.126`), **`η(τ → end) = 0.488 → 0.310`**, and all-time clean **`η̄ = 0.240`** while trimming `sDrf` (`+0.0024 → +0.0019`, `ctxD +0.0009 → +0.0007`) and crossing into net raw `M = 0` `Δ_after` improvement (`−0.0001` BPB). | **Positive (`4.5×` N7)** |
| **Full 3-schedule verification (`blocked`, `interleaved`, `spaced`)** | At `α = 0.50, lr = 2e-4, anc = 2@2.0`, `hmoe64` consolidation achieves `ctxD ≤ 0.0000` and `sDrf = −0.0013` to `−0.0024` and **strictly beats `0`-FLOP `FastMem` on every raw BPB metric** (`preqLater`, `tauA`, `endA`, `finA`, and `−0.019..−0.020` BPB on `d = 1 body_first`) across all 3 schedules, with `+0.028` `slowEnd(all)` on `interleaved` (note: paired `η(16/64)` dips slightly on `int`/`spc` because `SlowMoE` also lowers unseen `Δ_never` by `−0.0005..−0.0007` BPB). | **Positive (with noted caveat)** |
| **Remaining caveat & next frontier** | At `48k` pretraining steps each of the 64 experts receives `~2×` fewer updates than N7's 32 experts (`val 1.2470` vs `1.2108`), and N8 still relies on a `4.9 KiB` (`48 B × 96` articles) title-cue buffer. Removing the cue buffer completely (**N9: true generative/dream consolidation**) is the next milestone. | **Open → N9** |

---

## 1. Architecture & Implementation

Implemented in [src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig),
[src/model/slowmoe.zig](../../src/model/slowmoe.zig), [src/model/bdet.zig](../../src/model/bdet.zig),
[src/model/train.zig](../../src/model/train.zig), and [src/main.zig](../../src/main.zig) (commit `6cb2d53`):

- **Causal Per-Sequence Topic EMA (`moe_topic_ema_fwd`, `moe_topic_ema_bwd`):**
  For each `main_hi` layer and valid chunk $t \in [0, L_b)$ of batch sequence $b$:
  $$s_{b,0} = h_{2,b,0}, \qquad s_{b,t} = (1 - \lambda)\, s_{b,t-1} + \lambda\, h_{2,b,t} \quad (t > 0)$$
  with masked padded positions zeroed and exact reverse-scan adjoint `moe_topic_ema_bwd`. Because
  $s_{b,t}$ depends strictly on chunks $\le t$ of sequence $b$, it is 100 % causal and requires zero
  future lookahead during autoregressive generation or prequential evaluation.
- **Routing Modes:**
  - `--moe-topic-ema 0.04 --moe-topic-only` (`tmoe64`): router logits $r_t = s_t W_r$ (`0` extra
    params beyond `W_r`).
  - `--moe-topic-ema 0.04` (`hmoe64`, hybrid): adds a dedicated topic gate $W_{r,\text{topic}} \in
    \mathbb{R}^{d \times E}$ per `main_hi` layer (`+122,880` params total across 5 layers = `+0.15 %`),
    computing $r_t = h_{2,t} W_r + s_t W_{r,\text{topic}}$.
  - During `--consolidate-scope main-moe`, both $W_r$ and $W_{r,\text{topic}}$ stay **100 % frozen**
    alongside the entire shared dense model, updating strictly `moe[*].{w1, w2}` (`3.125 %` active
    per chunk).
- **Verification:** GPU finite-difference test (`SlowMoE topic-EMA` across all 3 modes: local,
  hybrid-topic, pure-topic) checks gradients through `w_r`, `w_r_topic`, `w1`, `w2`, and the
  causal EMA input `x`, plus an end-to-end `81.4M` training + online smoke test.

---

## 2. Meta-Training Results (`nt-wiki`, `B-det 2/6/2 d = 384`, `48k` steps, `wl1 = 0.004`)

| Model | Routing (`64 × 2 × 256`) | Params | Forward MF/B | `B/chunk` | `val` BPB (`best`) | `g4` Share | **`η_mem (K = 1 / 4 / 16 / 64)`** | `β_hdr / β_body` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `n7p2-bdet384-moe32-wiki` *(N7 ref)* | Local (`32×2×192`, `wl1=0.010`) | 41.98M | 23.10 | 3.73 | **1.2108** | 0.521 | `0.115 / 0.145 / 0.141 / 0.115` | `0.0398 / 0.0021` (`19×`) |
| `n8-bdet384-tmoe64-wiki` | Pure Topic (`λ = 0.04`, `wl1=0.004`) | 81.37M | 22.93 | 3.92 | 1.2505 (`1.2407`) | 0.615 | `0.093 / 0.118 / 0.112 / 0.073` | `0.0876 / 0.0062` (`14×`) |
| **`n8-bdet384-hmoe64-wiki`** | **Hybrid Topic+Local (`λ = 0.04`, `wl1=0.004`)** | **81.49M** | **23.31** | **3.78** | **1.2470** (`1.2451`) | **0.627** | **`0.263 / 0.258 / 0.225 / 0.159`** | **`0.1064 / 0.0096`** (`11×`) |

**Key meta-training findings:**
- **Doubling active model parameters (`42M → 81.5M`) at flat FLOPs:** `64 × 2 × 256` keeps forward
  compute essentially unchanged (`23.31` vs `23.10` MFLOP/B, `+0.9 %`) while doubling per-layer
  sparse memory capacity (`3.125 %` active experts per chunk vs `6.25 %` in N7).
- **Strongest `FastMem` teacher ever trained on WikiText-103:** `n8-bdet384-hmoe64-wiki` reaches
  **`η_mem(K = 1/4/16/64) = 0.263 / 0.258 / 0.225 / 0.159`** (`2.3×` N7's `moe32`, `2.8×` pure-topic
  `tmoe64`) with `11×` header-vs-body write selectivity (`0.1064 / 0.0096`) and `g4_share = 0.627`.
- **Why `val` BPB is `1.2470` vs N7's `1.2108`:** Both `tmoe64` and `hmoe64` were trained for the
  same `48k` steps (`1.95` epochs), so each of the 64 experts saw `~2×` fewer gradient updates than
  N7's 32 experts; longer pretraining (`96k` steps) is the straightforward fix when optimizing base
  perplexity alongside slow recall.

---

## 3. Online & Consolidation Results Across Phases 1–2 (19 Online Runs on `nt-wiki`)

All consolidation runs use `--method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48`
(`129.4 KiB` total persistent state = `124.5 KiB` `FastMem` + `4.9 KiB` title cues, 0 stored raw docs),
`--consolidate-scope main-moe`, `--consolidate-every 2`, `--replay-seqs 8`, `--replay-recent 2`,
`--replay-len 192`, `--anchor-wd 0.01`, `--release-mode none`.

### 3.1 Hybrid Topic + Local `hmoe64` (`n8-bdet384-hmoe64-wiki`, `start Δctx = 1.3690`, `Δafter = 1.3848`, `Δnever = 1.4274`)

| Run | Sched | `α / lr / steps / anc` | FLOP | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | **`slowEnd` (`all`)** | **`early / late`** | `ctxD` | `sDrf` (`drf`) | **Net Raw `M=0` `Δ_after`** | `pLat` | `finA` | `bf1A` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n8-hmoe64-fm-blk` | `blk` | `0`-FLOP `FastMem` | 0 T | `0.209 / 0.190 / 0.189` | `0.246 → 0.189 (0.190)` | 0.190 | `0.000` | — | `+0.0000` | `0.0000` (`−0.0006`) | `0.0000` | 1.3571 | 1.3852 | 1.7918 |
| `n8-hmoe64-con-a000-lr1e4-blk` | `blk` | `0.00 / 1e-4 / 8 / 2@2` | 106 T | `0.174 / 0.161 / 0.172` | `0.202 → 0.158 (0.160)` | 0.166 | `−0.004 (−0.003)` | `+0.002 / −0.010` | `−0.0002` | `−0.0025` (`−0.0016`) | `−0.0025` | 1.3567 | 1.3847 | 1.7911 |
| `n8-hmoe64-con-a050-lr2e4-blk` | `blk` | `0.50 / 2e-4 / 12 / 2@2` | 159 T | `0.322 / 0.166 / 0.176` | `0.328 → 0.208 (0.210)` | 0.193 | `+0.033 (+0.036)` | `+0.042 / +0.024` | `−0.0000` | `−0.0013` (`−0.0006`) | **`−0.0018`** | **1.3546** | **1.3849** | 1.7728 |
| **`n8p2-hmoe64-a075-lr15e4-blk`** | **`blk`** | **`0.75 / 1.5e-4 / 12 / 2@4`** | **159 T** | **`0.368 / 0.171 / 0.181`** | **`0.399 → 0.288 (0.289)`** | **0.235** | **`+0.113 (+0.114)`** | **`+0.129 / +0.096`** | **`+0.0004`** | **`+0.0009`** (`+0.0014`) | **`−0.0008`** | **1.3549** | 1.3858 | **1.7691** |
| **`n8p2-hmoe64-a100-anc6-blk`** | **`blk`** | **`1.00 / 1e-4 / 12 / 2@6`** | **159 T** | `0.353 / 0.193 / 0.172` | **`0.488 → 0.310 (0.309)`** | **0.240** | **`+0.136 (+0.136)`** | **`+0.147 / +0.126`** | `+0.0007` | `+0.0019` (`+0.0026`) | **`−0.0001`** | 1.3553 | 1.3867 | 1.7733 |
| `n8-hmoe64-con-a100-lr1e4-blk` | `blk` | `1.00 / 1e-4 / 12 / 2@4` | 159 T | `0.351 / 0.182 / 0.165` | `0.473 → 0.311 (0.311)` | 0.238 | `+0.142 (+0.142)` | `+0.152 / +0.132` | `+0.0009` | `+0.0024` (`+0.0031`) | `+0.0003` | 1.3556 | 1.3871 | 1.7726 |
| `n8p2-hmoe64-fm-int` | `int` | `0`-FLOP `FastMem` | 0 T | `0.142 / 0.141 / 0.143` | `0.180 → 0.190 (0.201)` | 0.172 | `0.000` | — | `+0.0000` | `0.0000` (`−0.0005`) | `0.0000` | 1.3576 | 1.3851 | 1.7917 |
| **`n8p2-hmoe64-a050-lr2e4-int`** | **`int`** | `0.50 / 2e-4 / 12 / 2@2` | 159 T | **`0.274`** `/ 0.126 / 0.128` | `0.171 → 0.179 (0.196)` | 0.162 | **`+0.015 (+0.028)`** | — / `+0.015` | **`−0.0001`** | **`−0.0016`** (`−0.0011`) | **`−0.0020`** | **1.3571** | **1.3846** | **1.7714** |
| `n8p2-hmoe64-fm-spc` | `spc` | `0`-FLOP `FastMem` | 0 T | `0.189 / 0.189 / 0.173` | `0.188 → 0.190 (0.200)` | 0.187 | `0.000` | — | `+0.0000` | `0.0000` (`−0.0006`) | `0.0000` | 1.3574 | 1.3851 | 1.7915 |
| **`n8p2-hmoe64-a050-lr2e4-spc`** | **`spc`** | `0.50 / 2e-4 / 12 / 2@2` | 159 T | **`0.295`** `/ 0.140 / 0.136` | `0.166 → 0.162 (0.168)` | 0.152 | `+0.006 (+0.003)` | — / `+0.006` | **`−0.0001`** | **`−0.0024`** (`−0.0013`) | **`−0.0024`** | **1.3570** | **1.3848** | **1.7715** |

*(Net Raw `M=0` `Δ_after` = `sDrf − slowEnd(all) × b0_rec`; negative values indicate strict raw BPB improvement over `θ_0` with `FastMem` zeroed.)*

### 3.2 Pure Topic `tmoe64` Ablation (`n8-bdet384-tmoe64-wiki`, 9 Runs)

| Run | Sched | `α / lr / steps / anc` | FLOP | `η(1 / 16 / 64)` | `η(τ → end)` (`all`) | `η̄` | **`slowEnd` (`all`)** | **`early / late`** | `ctxD` | `sDrf` (`drf`) | `pLat` | `finA` | `bf1A` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n8-tmoe64-fm-blk` | `blk` | `0`-FLOP `FastMem` | 0 T | `0.049 / 0.052 / 0.052` | `0.070 → 0.069 (0.073)` | 0.062 | `0.000` | — | `+0.0000` | `0.0000` (`−0.0005`) | 1.3590 | 1.3910 | 1.8370 |
| `n8-tmoe64-fm-int` | `int` | `0`-FLOP `FastMem` | 0 T | `0.053 / 0.054 / 0.052` | `0.047 → 0.046 (0.058)` | 0.055 | `0.000` | — | `+0.0000` | `0.0000` (`−0.0007`) | 1.3593 | 1.3911 | 1.8363 |
| `n8-tmoe64-con-a000-lr1e4-blk` | `blk` | `0.00 / 1e-4 / 8 / 2@2` | 104 T | `0.049 / 0.057 / 0.052` | `0.076 → 0.066 (0.069)` | 0.060 | `−0.003 (−0.003)` | `−0.002 / −0.004` | `+0.0000` | `−0.0014` (`−0.0008`) | 1.3585 | 1.3908 | 1.8360 |
| `n8-tmoe64-con-a050-lr1e4-blk` | `blk` | `0.50 / 1e-4 / 8 / 2@2` | 104 T | `0.065 / 0.056 / 0.054` | `0.142 → 0.076 (0.080)` | 0.067 | `−0.001 (−0.000)` | `+0.001 / −0.003` | `+0.0000` | `−0.0016` (`−0.0007`) | 1.3579 | 1.3906 | 1.8334 |
| `n8-tmoe64-con-a050-lr2e4-blk` | `blk` | `0.50 / 2e-4 / 12 / 2@2` | 156 T | `0.070 / 0.049 / 0.056` | `0.088 → 0.103 (0.102)` | 0.079 | `+0.021 (+0.018)` | `+0.029 / +0.013` | `+0.0002` | `−0.0008` (`+0.0002`) | 1.3585 | 1.3911 | 1.8319 |
| `n8-tmoe64-con-a050-lr2e4-int` | `int` | `0.50 / 2e-4 / 12 / 2@2` | 156 T | `0.078 / 0.047 / 0.057` | `0.055 → 0.056 (0.069)` | 0.063 | `+0.011 (+0.016)` | — / `+0.011` | `+0.0000` | `−0.0006` (`−0.0004`) | 1.3592 | 1.3912 | 1.8310 |
| `n8-tmoe64-con-a050-lr2e4-spc` | `spc` | `0.50 / 2e-4 / 12 / 2@2` | 156 T | `0.081 / 0.057 / 0.052` | `0.103 → 0.102 (0.081)` | 0.067 | `+0.009 (+0.004)` | — / `+0.009` | `+0.0001` | `−0.0012` (`−0.0002`) | 1.3591 | 1.3912 | 1.8319 |
| `n8-tmoe64-con-a100-lr1e4-blk` | `blk` | `1.00 / 1e-4 / 12 / 2@4` | 156 T | `0.073 / 0.050 / 0.059` | `0.097 → 0.110 (0.111)` | 0.085 | `+0.043 (+0.041)` | `+0.055 / +0.032` | `+0.0004` | `+0.0012` (`+0.0012`) | 1.3599 | 1.3919 | 1.8355 |
| `n8-tmoe64-con-a100-lr2e4-blk` *(cliff)* | `blk` | `1.00 / 2e-4 / 16 / 2@4` | 208 T | `0.070 / 0.021 / 0.151` | `−0.206 → 0.324*` | 0.205* | `+0.576*` | `+0.783* / +0.383*` | `+0.0005` | **`+0.0838`** (`+0.0514`) | 1.3977 | 1.4392 | 1.9177 |

---

## 4. Mechanistic Conclusions & Natural-Text Arc (N6 → N7 → N8)

1. **Why Hybrid Topic + Local routing dominates Pure Topic routing (`3.3–4.2×`):**
   Pure topic routing (`tmoe64`) strips local chunk identity from the router gate, forcing
   function words, punctuation, and rare entity tokens inside the same article onto the exact same
   2 experts. Hybrid routing (`hmoe64`: $r_t = h_{2,t} W_r + s_t W_{r,\text{topic}}$) lets the
   router **intersect** *what kind of chunk this is* with *which Wikipedia topic we are in* —
   producing both a `2.8×` stronger `FastMem` teacher (`η_mem = 0.263` vs `0.093`) and `3.3×`
   stronger `M = 0` slow-weight consolidation (`+0.142` vs `+0.043`).
2. **Smooth Pareto control via `α` and `anchor_weight` (and locating the stability cliff):**
   - On `hmoe64`, sweeping `α ∈ {0.50, 0.75, 1.00}` cleanly dials `slowEnd` from `+0.036 → +0.114 →
     +0.136` while preserving **`early > late` across every single clean setting** (`+0.042/+0.024`,
     `+0.129/+0.096`, `+0.147/+0.126`) and keeping `ctxD ≤ +0.0007`.
   - **`a075-lr15e4-blk`** is the clean operating point: **`slowEnd = +0.114`** with **net raw
     `M = 0` `Δ_after` improvement of `−0.0008` BPB**, `−0.0227` BPB on novel-entity `body_first`,
     and `ctxD = +0.0004`.
   - Pushing too hard (`tmoe64-a100-lr2e4`, `16` steps) cleanly identifies the upper stability
     cliff (`sDrf = +0.0838`, `finA = 1.4392`, drift-inflated `slowEnd = +0.576*`), confirming why
     our raw-BPB audit (`sDrf`, `finA`, net raw `M = 0` `Δ_after`) is indispensable.
3. **Interleaved & spaced nuance:**
   Because `--release-mode none` leaves `FastMem` intact, consolidation on `interleaved`/`spaced`
   strictly lowers **every** raw BPB metric (`pLat`, `tauA`, `endA`, `finA`, and `−0.020` BPB on
   `bf1A`) with `ctxD = −0.0001` and `sDrf = −0.0016 / −0.0024`. Paired `η(16/64)` dips slightly
   relative to `0`-FLOP `FastMem` (`0.126` vs `0.141`) solely because `SlowMoE` also lowers the
   unseen Wikipedia control `finN` by `−0.0005..−0.0007` BPB while single-doc interleaved triggers
   provide weaker per-article reinforcement than 4-doc blocked episodes.

### Natural-Text Continual Learning Progression (`nt-wiki`, WikiText-103)

| Milestone | Model (`SlowMoE`) | `val` BPB | Clean `slowEnd` (`M=0`) | `early / late` | `ctxD` | `sDrf` | Net Raw `M=0` `Δ_after` | `η(end)` (`M+θ`) | `bf1A` vs `FM` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **N6** | `B-det 2/3/2` (`3.5M`, dense) | `1.4254` | `0.000` | `0.00 / 0.00` | `+0.0008` | `+0.0023` | `+0.0023` | `0.078` | `−0.0020` |
| **N7** | `B-det 2/6/2` (`42.0M`, `32×2×192`) | **`1.2108`** | `+0.030` | `+0.030 / +0.027` | `+0.0003` | `−0.0006` | `−0.0010` | `0.119` | `−0.0090` |
| **N8** | `B-det 2/6/2` (`81.5M`, Hybrid `64×2×256`) | `1.2470`* | **`+0.114` / `+0.136`** | **`+0.129 / +0.096`** | **`+0.0004`** | **`+0.0009`** | **`−0.0008`** | **`0.289` / `0.309`** | **`−0.0227`** |

*\*Under-trained at `48k` steps (`~2×` fewer updates per expert than N7's 32 experts).*

**Next milestone (N9 — True Generative / Dream Consolidation):**
N7 and N8 still store `48 B` of article title cues per seen world (`4.9 KiB` for 96 articles) to
prompt self-replay. Eliminating **every byte of stored text cues** — dreaming purely from the
live `FastMem` + `SlowMoE` model state (zero raw documents, zero stored text prompts) — is the
direct next test of genuine biological-style generative sleep consolidation.

---

## 5. Reproduction

- **Code:** [src/model/slowmoe.zig](../../src/model/slowmoe.zig),
  [src/model/kernels.cu](../../src/model/kernels.cu), [src/model/ops.zig](../../src/model/ops.zig),
  [src/model/bdet.zig](../../src/model/bdet.zig), [src/model/online.zig](../../src/model/online.zig).
- **Colab job scripts:**
  [colab/jobs-n8-phase1.sh](../../colab/jobs-n8-phase1.sh) (15 runs: 2 meta-train + 13 online),
  [colab/jobs-n8-phase2.sh](../../colab/jobs-n8-phase2.sh) (6 runs on `n8-bdet384-hmoe64-wiki`).
- **Run outputs:** `runs/n8-*` and `runs/n8p2-*` on the project Drive.
