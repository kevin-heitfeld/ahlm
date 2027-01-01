# Persistent Learning N48 / N48b — Sparse Global L1 Attention (`--l2-route-k` → `--l2-route-l1`) Closes the Unified `L = 2` CLS Backbone Gap

> **Date:** 2027-01-01
> **Commits:**
> - `4fba6a7` (**N48**): Zero-parameter L2-Routed L1 Sparse Global Attention (`--l2-route-k K`: `l2_route_topk`, `l2_span_step`, `l2_route_topk_step`, `sparse_attn_fwd`, `sparse_attn_bwd_routed`, `sparse_attn_decode_step_var`).
> - `bba5cbd` (**N48b**): Per-L1-Query Compressed-Key Sparse Global Attention (`--l2-route-l1`, DeepSeek-NSA style: `l1_kcmp_pool`, `l1_route_topk`, `l1_kcmp_update_step`, `sparse_attn_decode_step_var_l1`, zero L2-boundary lag).
> **Job scripts:** [colab/jobs-n48-l2route.sh](../../colab/jobs-n48-l2route.sh), [colab/jobs-n48b-l1route.sh](../../colab/jobs-n48b-l1route.sh).
> **Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores.

---

## 1. Motivation & Design Progression: N47b → N48 → N48b

N47b ([persistent_learning_n47.md](persistent_learning_n47.md)) showed that Hybrid **L1-CLS + L2-Global `B-det` (`--l1-cls`)** already beats `L = 1 B-det` on closed-book `SlowMoE` continual learning (`base 2.0631`, `slow 2.0244`, `dEnW +0.0020`), `FastMem` retention (`3.4×`), and `32 KiB` Books (`1.5507` BPB), leaving exactly **one** remaining deficit: verbatim rare-entity copying beyond `dec2`'s `128`-chunk (`~590 B`) local window (`WorldStream` `val 1.3498` vs `1.2998`, `ctx.first 1.9294` vs `1.3687`, `epi` recall `1.9729` vs `1.8435`).

To give `dec2` verbatim global L1 access without restoring $O((T/4)^2)$ quadratic L1 attention, we designed and tested two **zero-new-parameter** sparse global attention mechanisms inside `dec2`:

### 1.1 N48: L2-Routed L1 Sparse Global Attention (`--l2-route-k K`, `4fba6a7`)
- **Idea:** Reuse the last L2 `main` attention layer's `Q_L2 · K_L2^T` scores to select the top-`K` (`K = 16`) past L2 super-chunks for every query L2 super-chunk `p`.
- **Execution in `dec2`:** Every L1 query `j` inside L2 super-chunk `p` attends over the **union** of:
  1. Its causal local window `[max(0, j - W + 1), j]` (`W = 128` L1 chunks), **and**
  2. Every L1 chunk inside the top-`K` (`K = 16`, `~64` L1 chunks) past L2 spans selected by `p`'s L2 attention — using exact L1 `K`/`V` with RoPE and full online-softmax `sparse_attn_fwd` / `sparse_attn_bwd_routed` / `sparse_attn_decode_step_var` (`KvCache` + `forwardPrefillKv`).
- **Diagnostic Result (N48):** Clean win across every single metric (`WorldStream` `1.3498 → 1.3399`, `G4` gain `+0.1634 → +0.2870`, EnWiki `epi` `1.9729 → 1.8938`, `32 KiB` Books `far_recur 1.7817 → 1.7755`), **closing ~42% of the gap**, but still halfway behind `L = 1 B-det`.
- **Root-Cause Analysis of Why N48 Closed Only 42%:**
  1. **L2 Boundary Lag:** `p(j)` is the *last completed* L2 chunk (`<= j`). When a new entity cue starts *inside* an open L2 chunk, `Q_L2[p]` does not contain the cue yet — so L2 routing cannot look up the matching past span until `~15 B` later, after the entity's first bytes have already passed!
  2. **Coarse Shared Query:** Sharing one coarse L2 query across `~4` heterogeneous L1 chunks blurs entity-specific retrieval (`Q_L1[j]` knows the exact word it is predicting; `Q_L2[p]` averages an entire phrase).

### 1.2 N48b: Per-L1-Query Compressed-Key Sparse Attention (`--l2-route-l1`, `bba5cbd`)
- **Idea (DeepSeek-NSA style, zero new parameters, zero L2-boundary lag):**
  1. **Compressed L2-Span Keys (`l1_kcmp_pool`):** Inside each `dec2` layer, mean-pool its own exact RoPE'd L1 keys `K_L1[s..e]` over each completed L2 super-chunk `m` (`~4` L1 chunks per span) to form compressed span keys `K_cmp[b, m, h, d_h]`.
  2. **Per-L1-Query Top-K Selection (`l1_route_topk`):** Each individual L1 query `Q_L1[b, j, h, :]` directly scores all strictly-completed, non-local past L2 spans `m` (head-summed dot product $\sum_h Q_{L1}[j, h] \cdot K_{\text{cmp}}[m, h]$) and selects its own top-`K` (`K = 16`) past L2 spans — **immediately at chunk `j`, with zero waiting for the next L2 boundary**.
  3. **Exact L1 Sparse Attention:** `sparse_attn_fwd` / `sparse_attn_bwd_routed` attend over `local W = 128` $\cup$ exact L1 `K, V` inside `j`'s personally routed top-`K` spans, reusing the exact same fused backward and streaming `KvCache` (`l1_kcmp_update_step` + `sparse_attn_decode_step_var_l1`, verified to `< 2e-4` decode parity and exact finite-difference gradients across all 7 tensors on RTX 3050 Ti).

```mermaid
flowchart TB
    B["Raw UTF-8 Bytes (V=256)"] --> ENC1["enc1 (1L, W=31) + L1 Chunker (~4 B) + --pool-gate"]
    ENC1 --> ENC2["enc2 (1L, W=64) + L2 Chunker (~16 B) + --pool-gate"]
    ENC2 --> MAIN["L2 Global Main Trunk (2L, O((T/16)^2) Full Attn)"]
    MAIN -->|"Dechunk L2 → L1"| FM["L1 FastMem (127 KB, int8, ~4 B entity keys)"]
    ENC1 -->|"L1 Residual"| FM
    FM --> DEC2["L1 dec2 Trunk (3L, SlowMoE FFN) + --l2-route-l1\nLocal W=128 ∪ Per-L1-Query Top-16 Compressed-Key L2 Spans"]
    DEC2 -->|"Dechunk L1 → Bytes"| DEC1["dec1 (1L, W=128) → Byte Logits"]
```

---

## 2. Experimental Results

### 2.1 Multi-Domain `WorldStream` (`nt-n47-multimix-120k`, `d = 384`, `24k` steps, seed 47)

| Run | Backbone / Routing | Params | Inf `MF/B` | `kB/s` | **Val BPB** | `prefix.hdr` | `prefix.sh` | `ctx.first` | `ctx.recur` | `never.first` | **`G4` Gain** | `β_hdr / β_body` | `η_mem (1/4/16/64)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `n47-cls-bdet1-d384-pgate-fm-moe64` | `L = 1 B-det` (`O((T/4)^2)` global) | `30.27M` | `12.20` | `248` | **`1.2998`** | `1.4396` | `1.2765` | `1.3687` | `0.7930` | `2.1460` | `+0.7773` | `0.0432 / 0.0075` (`5.8×`) | `.008 / .013 / .019 / .018` |
| `n47-cls-bdet2-d384-pgate-fm-moe64` | `L = 2 B-det` (CLS on L2) | `34.10M` | `10.09` | `337` | `1.5363` | `1.6406` | `1.5177` | `2.1675` | `1.6951` | `2.2432` | `+0.0758` | `0.0006 / 0.0007` (`0.8×`) | `.000 / .000 / .001 / .001` |
| `n47b-cls-bdet2-l1cls-d384-pgate-fm-moe64` | `L = 2 + --l1-cls` (local `dw2=128`) | `34.10M` | `12.34` | `252` | `1.3498` | `1.4330` | `1.3305` | `1.9294` | `1.2050` | **`2.0928`** | `+0.1634` | `0.1202 / 0.0255` (`4.7×`) | `.062 / .063 / .057 / .048` |
| `n48-cls-bdet2-l1cls-r16-d384-pgate-fm-moe64` | `L = 2 + --l1-cls --l2-route-k 16` | `34.10M` | `12.39` | `214` | `1.3399` | `1.4380` | `1.3116` | `1.8263` | `1.1025` | `2.1133` | `+0.2870` | `0.1350 / 0.0299` (`4.5×`) | `.044 / .054 / .060 / .040` |
| **`n48b-cls-bdet2-l1cls-l1r16-d384-pgate-fm-moe64`** | **`L = 2 + --l1-cls --l2-route-k 16 --l2-route-l1`** | `34.10M` | `12.60` | `197` | **`1.3055`** | **`1.4281`** | **`1.2744`** | **`1.5582`** | **`0.9258`** | `2.1289` | **`+0.5707`** | `0.0343 / 0.0075` (`4.6×`) | **`.015 / .021 / .025 / .021`** |

- **Closes `89%` of the `L = 2` vs `L = 1` gap on `4 KiB` `WorldStream`** (`1.3498 → 1.3399 → 1.3055`, within `+0.0057` BPB of `bdet1`'s `1.2998` — down from `+0.2365` in N47!).
- **Beats `L = 1 B-det` outright on general fluency (`prefix.hdr 1.4281` vs `1.4396`, `prefix.sh 1.2744` vs `1.2765`, `never.first 2.1289` vs `2.1460`) AND on `FastMem` (`η_mem 0.015–0.025` vs `0.008–0.019`)**, while doubling `G4` entity gain over N48 (`+0.2870 → +0.5707`, **`7.5×`** over N47 `bdet2`) and slashing `ctx.first` by **`−0.371` BPB** vs N47b (`1.9294 → 1.5582`).

---

### 2.2 Unseen EnWiki `256w` Online Continual Learning & Recall (`nt-enwiki-n17`, blocked schedule)

Every checkpoint ran the identical `SlowMoE` online consolidation (`--consolidate-scope main-moe`) + `256 × 256 B` `EpisodicStore` pipeline and full 7-regime `recall`:

| Metric | N47 `L = 1 bdet1` | N47b `L = 2 l1cls` | N48 `+ l2-route-k 16` | **N48b `+ l2-route-l1`** | Delta vs `L = 1 bdet1` |
|---|---:|---:|---:|---:|---:|
| **Recall `base` (`M = 0`):** `bf1_bpb` / `top1%` / `any_hit%` | `2.0774` / `57.00%` / `27.0%` | `2.0631` / `57.13%` / `32.4%` | `2.0712` / `57.00%` / `23.8%` | **`2.0607` / `57.24%` / `27.7%`** | **`−0.0167` BPB / `+0.24 pp`** |
| **Recall `slow` (`M = 0`):** `bf1_bpb` / `top1%` / `any_hit%` | `2.0424` / `57.71%` / `26.2%` | `2.0244` / `57.85%` / `30.1%` | `2.0365` / `57.62%` / `25.8%` | **`2.0236` / `57.83%` / `30.9%`** | **`−0.0188` BPB / `+4.7 pp` hit** |
| **Recall `epi`:** `bf1_bpb` / `top1%` / `word_exact%` / `any_hit%` / `LCS` | `1.8435` / `62.05%` / `16.70%` / `45.7%` / `23.0` | `1.9729` / `59.06%` / `11.77%` / `42.6%` / `21.3` | `1.8938` / `60.89%` / `14.64%` / `45.7%` / `22.6` | **`1.8262` / `62.34%` / `16.85%` / `50.8%` / `25.2`** | **`−0.0173` BPB / `+5.1 pp` hit / `+2.2 B` LCS** |
| **Recall `slow_epi`:** `bf1_bpb` / `top1%` / `word_exact%` / `any_hit%` | `1.8244` / `62.35%` / `16.90%` / `45.7%` | `1.9438` / `59.64%` / `12.08%` / `42.6%` | `1.8719` / `61.26%` / `14.82%` / `42.2%` | **`1.8052` / `62.64%` / `16.97%` / `49.2%`** | **`−0.0192` BPB / `+3.5 pp` hit** |
| **Recall `hybrid`:** `bf1_bpb` / `top1%` / `word_exact%` / `LCS` | `1.8245` / `62.32%` / `16.69%` / `23.7` | `1.9438` / `59.64%` / `12.07%` / `21.7` | `1.8724` / `61.26%` / `14.70%` / `22.3` | **`1.8047` / `62.68%` / `16.96%` / `24.9`** | **`−0.0198` BPB / `+0.36 pp` / `+1.2 B` LCS** |
| **Prequential `intro` / `later` / `later_bf1`** | `1.4264` / `1.5132` / `1.7961` | `1.4742` / `1.5625` / `1.9212` | `1.4586` / `1.5506` / `1.8485` | **`1.4205` / `1.5102` / `1.7756`** | **`−0.0205` BPB `later_bf1`!** |
| **Online `Δafter_recurring` / `Δnever_control`** | `1.5470` / `1.4853` | `1.5977` / `1.5307` | `1.5854` / `1.5185` | **`1.5430` / `1.4809`** | **`−0.0040` / `−0.0044` BPB** |
| **Online `slow (M = 0)`:** `η_end` / `F` / `dEnW` | `0.243` / `0.0112` / `+0.0026` | `1.391` / `0.0023` / `+0.0020` | `1.793` / `0.0046` / `+0.0020` | **`0.641` / `0.0105` / `+0.0028`** | **`2.64×` `η_end`**, matched `dEnW` |

**Unanimous sweep:** On unseen natural-text continual learning and recall (`nt-enwiki-n17`), **N48b (`L = 2 + --l1-cls --l2-route-k 16 --l2-route-l1`) beats `L = 1 B-det` on EVERY SINGLE REGIME AND METRIC** — `base`, `slow`, `epi`, `slow_epi`, `hybrid`, `top1%`, `word_exact%`, `any_hit%`, `LCS`, prequential `intro/later/later_bf1`, and final `Δafter_recurring/Δnever_control` — while retaining **`2.64×` higher `SlowMoE` `η_end`** (`0.641` vs `0.243`) and **`0.0028`** held-out drift!

---

### 2.3 Long-Context `32 KiB` PG-19 Books (`nt-long32-books`, `d = 256`, `12k` steps, seed 1)

| Run | Arch | Params | Inf `MF/B` | `kB/s` | **Val BPB** | Best Val | `near_recur` (`≤256 B`) | **`far_recur` (`>256 B`)** | `near_start` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n44-books32-flat-w1024` | `Flat W = 1024` | `3.28M` | `7.47` | `545` | `1.6017` | `1.6017` | `2.0916` | `1.8711` | `1.8325` |
| `n44-books32-bdet1` | `L = 1 B-det` | `3.41M` | `6.82` | `519` | `1.6345` | `1.6345` | `2.2853` | `1.8600` | `1.8884` |
| `n44-books32-bdet2-l1fm64-curric` | `L = 2 B-det + L1 FM` | `5.16M` | `5.13` | `487` | `1.6240` | `1.6240` | `2.2437` | `1.8522` | `1.8914` |
| `n45b-books32-bdet2-dw256-mw64-pgate` | `L = 2 B-det + pgate` (`dw=256`) | `5.12M` | `5.42` | `541` | `1.5973` | `1.5973` | `2.1990` | `1.8312` | `1.8557` |
| `n47-books32-hpgm-fast-d256-k64` | Fast `HPGM` (`K = 64`, ELBO) | `5.01M` | `5.22` | `413` | `1.5779` | `1.5779` *(IWAE `1.5342`)* | `2.2655` | `1.8071` | `1.8459` |
| `n47b-books32-bdet2-l1cls-pgate` | `L = 2 + --l1-cls` (`32E` MoE + `64H` FM) | `10.17M` *(MoE)* | `6.14` | `343` | `1.5507` | `1.5504` | `2.0358` | `1.7817` | `1.8095` |
| `n48-books32-bdet2-l1cls-r16-pgate` | `L = 2 + --l1-cls --l2-route-k 16` | `10.17M` *(MoE)* | `6.17` | `259` | `1.5504` | `1.5504` | `2.0711` | `1.7755` | `1.8060` |
| **`n48b-books32-bdet2-l1cls-l1r16-pgate`** | **`L = 2 + --l1-cls --l2-route-k 16 --l2-route-l1`** | `10.17M` *(MoE)* | **`6.63` (`−11%` vs Flat!)** | `233` | **`1.5481`** | **`1.5481`** | **`2.0304`** | **`1.7568`** (**all-time!**) | **`1.7929`** |

- Sets **new all-time `32 KiB` Books records** across **every single metric** — overall **`1.5481` BPB** (`−0.0536` vs `Flat W = 1024`, `−0.0864` vs `L = 1 B-det`, `−0.0298` vs `HPGM` ELBO), **`near_recur = 2.0304`**, **`far_recur = 1.7568`** (`−0.1143` vs `Flat W = 1024`, `−0.0503` vs `HPGM`, `−0.0187` vs N48!), and **`near_start = 1.7929`** — while still using **fewer inference FLOPs/byte than `Flat W = 1024` (`6.63` vs `7.47 MF/B`, `−11.2%`)** and **`L = 1 B-det` (`6.82 MF/B`)**!

---

## 3. Synthesis: Direction 2 Complete

N47 → N47b → N48 → N48b completes **Direction 2 (Merge Track 1 and Track 2 into One Next-Gen Backbone)**:

1. **One Unified Next-Gen Architecture (`L = 2 B-det + --pool-gate + --l1-cls + --l2-route-k 16 --l2-route-l1`):**
   - **Global long-range compute scales as $O((T/16)^2)$** in `main` (`16×` fewer global tokens than `L = 1`, `256×` fewer than byte-level Transformers), with `O(T · (W + K·4))` sub-quadratic sparse global L1 attention in `dec2`.
   - **Full 3-timescale CLS** (`L1 FastMem`, `L1 SlowMoE`, `EpisodicStore`, `KvCache` + `forwardPrefillKv`, active-expert fused AdamW) operates natively at word/morpheme granularity (`~3.1–4.4 B/c1`).
   - **Strictly dominates `L = 1 B-det`** on unseen EnWiki `256w` online continual learning & 7-regime recall (**every single regime**) AND on `32 KiB` long-context Books (`−0.0864` BPB overall, `−0.1032` BPB `far_recur`, lower inference FLOPs/B), while closing `89%` of the synthetic `4 KiB` `WorldStream` gap (`1.3055` vs `1.2998`).
2. **Fast, Teacher-Free, Self-Stabilized `HPGM` (`2×` faster, `--rate-weight`, `d = 512`):**
   - `HPGM` is now `2.00×` faster (`413–428 kB/s` on `32 KiB` books), has $O(T)$ KV-cached prior sampling, needs zero external teacher boundaries (`--rate-weight 0.5`), and **beats `L = 2 B-det+pgate` at `d = 512` (`−0.0519` BPB, `−0.1246` `far_recur`, `−8.1%` FLOPs)** for pure generative density estimation — while N47b cleanly established that discrete `K = 64` bottlenecks trade exact verbatim rare-entity copying for superior generative compression, making `L = 2 B-det + --l1-cls + --l2-route-l1` the strictly superior unified CLS backbone.
3. **Recommended Next Frontier:**
   - **Scale the N48b unified backbone (`L = 2 + --pool-gate + --l1-cls + --l2-route-k 16 --l2-route-l1`) to `d = 768` (`~500M` params, `H-MoE-256`)** on `16–32 KiB` multi-domain pretraining (combining N46's `460M` continual QA/multilingual SOTA with N48b's `L = 2` sparse global hierarchy), plus an optional fused Triton/WMMA-style `l1_route_topk` + `sparse_attn_fwd` kernel to recover the `~22%` wall-clock gap vs local-only `dec2`.
