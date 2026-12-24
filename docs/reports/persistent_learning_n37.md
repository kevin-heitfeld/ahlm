# Persistent Learning N37 — Adaptive $k$-Hop Episodic Chaining & Sleep-Time Parametric Bridge Consolidation (`--epi-hops-adaptive`, `--bridge-consolidate`)

**Date:** 2026-12-24
**Checkpoints:** `n31-n28-qa-sft` (`339.1M`, zero-shot) & `n36-n28-multihop-sft` (`339.1M`, 11-min 2-hop HotpotQA `train` SFT)
**Code:** `src/model/episodic.zig`, `src/model/recall.zig`, `src/model/online.zig`, `src/main.zig`, `scripts/build_n36_multihop.py`, `colab/jobs-n37-phase1.sh`
**Hardware:** Google Colab NVIDIA L4 (24 GB), `fp16` Tensor Cores, 4 runs (~1.1 h total)

---

## 1. Goals & Architectural Changes

N36 solved fixed 2-hop tag-free episodic chaining (`--epi-hops 2`) while exposing two open frontiers:
1. **Parametric compositional barrier:** Pure parametric `SlowMoE (M = 0)` could not perform compositional ripple revision (`+0.001` BPB margin on `nt-qa-multihop-ripple`) and degraded on real 2-hop HotpotQA (`17.19% → 15.63%` EM) because `SlowMoE` never saw linked `(A, B)` episodes inside the same consolidation window.
2. **Fixed hop depth:** `--epi-hops 2` cannot traverse 3-hop compositional chains (`Org → Director → University`) and wastes hops when left enabled on 1-hop tasks like SQuAD.

**N37 solves both with zero architecture changes and zero extra pretrained parameters:**

1. **Sleep-Time Parametric Bridge-Dreaming Consolidation & Ripple Unlearning (`--bridge-consolidate`, `src/model/online.zig`, `src/model/episodic.zig`):**
   - During consolidation (`--method consolidate` with `EpisodicStore` active, `L_rep = 256`, `cur_slices = 2`), whenever live document `cur` explicitly forward-bridges (`Store.queryForwardBridge`, 100% tag-free) to a stored episode `B` (and optionally `B → C` for 3-hop chains), `fillBridgeSlice` synthesizes a `256 B` sleep-replay trajectory `[#tag\nTitle(cur)\n + B (+ C)]` in the second live `cur` slot — teaching `SlowMoE`'s `A`-topic experts to directly internalize `B`/`C`'s facts.
   - **Sleep-Time Ripple Unlearning:** On belief revisions (`is_revision` with `--revision-unlearn > 0`), `online.zig` also traces the superseded v1 snapshot `old_ep` through `queryForwardBridge` (`Org_v1 → Dir_v1 [→ Uni_v1]`) and distills the stale multi-hop chain back to immutable $\theta_0$ ($M = 0$) in `u_slot2`, alternating 1-hop and multi-hop unlearning across consolidation steps.
2. **Generalized Adaptive $k$-Hop Iterative Chaining (`--epi-hops 1..4` + `--epi-hops-adaptive`, `src/model/episodic.zig`, `src/model/recall.zig`):**
   - Generalized visited-tag exclusion to arbitrary `exclude_tags: []const u32` with same-canonical-title cycle protection (`queryHopNext`) and generalized `multihop_map.json` (`hop_tags: []u32`).
   - Under `--epi-hops-adaptive`, Hop 2 requires structural title bridges, strong cross-article entity bridges, or high-confidence Z-verified neural spikes (`z ≥ 4.5, z_margin ≥ 1.5`), while Hop 3+ restricts strictly to explicit structural Forward/Comparison title bridges — preventing hub reverse-chaining and automatically terminating at the true reasoning depth.
   - Variable-length retrieved chains `[E_1, …, E_used]` are right-aligned inside `epi_hops × hop_bytes` (`3 × 512 B = 1,536 B`, fitting within `T = 4,096` alongside `N = 2,048` with zero truncation).
3. **3-Hop Compositional + Ripple Belief Revision Benchmark (`--mode ripple3`, `data/nt-qa-multihop-ripple3`):**
   - `384` stored episodes across 3 strictly separated layers: `64` University Archives (`country`, `chancellor`, `founded`) → `192` Director Biographies (`alma_mater`, `instrument`) → `128` Organization Dossiers (`64` mutable + `64` stable). Phase 2 revises **only** the `64` mutable Organizations (`Org → Director_v2`) in place, never touching Directors or Universities. Held-out probes ask about the university's country, chancellor, and founding year with **zero mention of Director or University**.

---

## 2. Headline Breakthrough 1 — Sleep-Time Bridge Consolidation Unlocks Parametric Multi-Hop Learning & Ripple Revision (`M = 0`)

Direct apples-to-apples comparison of N36 (no `--bridge-consolidate`) vs N37 (`--bridge-consolidate`, `L_rep = 256`, `cur_slices = 2`):

| Benchmark & Run | Bridges Consolidated (`hop3` / `unlearns`) | Pure Parametric `slow (M = 0)` Ans BPB | `slow (M = 0)` Top-1 | **`slow (M = 0)` EM** | Parametric Ripple Margin (`v1 − v2`) | `slow_epi` EM (Tag-Free) | Held-Out `dEnW` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HotpotQA `192w`** `sft36` `base` (zero exposure) | — | `1.3084` | `73.09%` | `17.19%` | — | — | — |
| HotpotQA `192w` **N36** (no bridge) | `0` | `1.1749` | `75.89%` | `15.63%` *(−1.56)* | — | `41.67%` (`hop2`) | `+0.0171` |
| **HotpotQA `192w` N37 (`--bridge-consolidate`)** | **`212` (`12` / `0`)** | **`1.0583` (`−0.1166`)** | **`78.30%` (`+2.41 pp`)** | **`21.35%` (`+5.72 pp` vs N36, `+4.16 pp` vs base!)** | — | **`43.75%` (`hop3-adapt`, `+2.08 pp`!)** | **`+0.0105` (`−39%`!)** |
| **Ripple-2 `320` eps** **N36** (no bridge) | `0` | `0.8926` | `81.78%` | `3.47%` | `+0.0010` *(flat zero)* | `37.67%` (`hop2`) | `−0.0006` |
| **Ripple-2 `320` eps N37 (`--bridge-consolidate`)** | **`384` (`0` / `64`)** | `1.0787` | `77.50%` | `2.60%` (`0%` stale!) | **`+0.1076` (`111×` N36!)** | **`40.45%` (`+2.78 pp`!)** | **`0.0000` (exact zero!)** |
| **Ripple-3 `384` eps N37 (`--bridge-consolidate`)** | **`768` (`384` / `64`)** | **`1.5655` (`−0.3302` vs base `1.8957`)** | **`68.44%` (`+10.34 pp`)** | `4.51%` (`+1.21 pp`) | **`+0.0269`** | **`35.94%` (`epi 36.28%`, `100%` oracle)** | **`+0.0005`** |

Key findings:
1. **First parametric multi-hop EM gain on real HotpotQA (`M = 0`):** Without bridge consolidation, consolidating `384` separate Wikipedia articles into `SlowMoE` actually degraded parametric `slow (M = 0)` HotpotQA EM (`17.19% → 15.63%`) and caused `+0.2338` control drift (`dEnW +0.0171`). Enabling `--bridge-consolidate` (`212` real Wikipedia bridges consolidated) reversed this completely: pure parametric `slow (M = 0)` jumped **`+5.72 pp` EM (`15.63% → 21.35%`)**, cut BPB **`−0.1166` (`1.1749 → 1.0583`)**, cut control drift **`3.7×` (`+0.2338 → +0.0627`)**, cut held-out `dEnW` **`39%` (`+0.0171 → +0.0105`)**, and simultaneously lifted `slow_epi` / `hybrid` EM to a new all-time record (**`43.75%` / `42.71%`**, oracle **`51.56%`**)!
2. **First parametric compositional ripple revision (`111×` margin jump on Ripple-2, positive margin on Ripple-3):** Sleep-time bridge consolidation + ripple unlearning (`64/64` stale bridges unlearned) lifted the Ripple-2 parametric override margin from N36's flat **`+0.0010` → `+0.1076` BPB** (`v1_stale` pushed up `mid 1.3149 → end 1.3775`, `v2_new` consolidated down `start 1.4996 → end 1.2698`), eliminated `slow` stale wins (`1.6% → 0.0%`), boosted `slow_epi` EM **`+2.78 pp` (`37.67% → 40.45%`)**, and held **`dEnW = 0.0000` BPB**! Even across 3 hops (`Ripple-3`, `384` full 3-hop bridges + `64` 3-hop unlearns), parametric `SlowMoE` achieved a positive `+0.0269` BPB ripple margin and **`−0.3302` BPB / `+10.34 pp` Top-1** over `base` at `dEnW = +0.0005`.

---

## 3. Headline Breakthrough 2 — `100.0%` Exact 3-Hop Compositional Ripple Revision (`nt-qa-multihop-ripple3`)

Zero-shot `n31-n28-qa-sft` (`n37-ripple3-bridge-sft31`, `384` stored episodes, `576` gold 3-hop answer words, **`dEnW = +0.0005` BPB**):

| Retrieval Depth (`nt-qa-multihop-ripple3`) | Mean Hops | Hop-1 / Hop-2 / Hop-3 Exact | **Joint 3-Hop Exact** | `slow_epi` Ans BPB | `slow_epi` Top-1 | **`slow_epi` EM** | `epi` EM | Override (`slow_epi` / Stale) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `base` (zero exposure) | — | — | — | `1.8957` | `58.10%` | `3.30%` | — | — |
| `slow` (parametric `M = 0`, `--bridge-consolidate`) | — | — | — | `1.5655` | `68.44%` | `4.51%` | — | `0.0% / 0.0%` (`margin +0.0269`) |
| 1-Hop Tag-Free (`--epi-hops 1`) | `1.00` | `94.8% / 82.4%` H1 | `0.0%` | `1.8378` | `61.15%` | **`3.47%`** *(fails)* | `4.51%` | `73.4% / 0.0%` |
| 2-Hop Tag-Free (`--epi-hops 2`) | `2.00` | `100% / 100%` H1–H2 | `0.0%` | `1.8062` | `60.41%` | **`5.56%`** *(fails)* | `5.38%` | `73.4% / 0.0%` |
| **3-Hop Adaptive Tag-Free (`--epi-hops 3 --epi-hops-adaptive`)** | **`3.00`** | **`100% / 100% / 100%`** | **`100.0%`** | **`0.9336` (`−0.9042`)** | **`80.09%` (`+18.94 pp`)** | **`35.94%` (`10.4×` H1, `6.5×` H2!)** | **`36.28%`** | **`73.4% / 0.0%` stale** |
| Oracle 3-Hop `#tag` (`--epi-key tag --epi-hops 3`) | `3.00` | `100% / 100% / 100%` | `100.0%` | `0.9336` | `80.09%` | `35.94%` | `36.28%` | `73.4% / 0.0%` stale |

Both 1-hop (`3.47%` EM) and 2-hop (`5.56%` EM) fail completely because the answer resides only in the untouched Hop-3 University Archive. Strictly tag-free `--epi-hops 3 --epi-hops-adaptive` chains `Org_v2 → Director_v2 → University_v2` with **`100.0%` exact 3-hop accuracy**, matching the oracle `#tag` upper bound to the 4th decimal place (`0.9336` BPB, `80.09%` Top-1, `35.94%` `slow_epi` / `36.28%` `epi` EM — `~54%` on non-stale probes!) with **`0.0%` stale leakage**.

---

## 4. Headline Breakthrough 3 — One Unified Adaptive Setting Across 1-Hop, 2-Hop, and 3-Hop Benchmarks

Evaluated with the **exact same unified flags** (`--epi-hops 3 --epi-hops-adaptive --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree`, zero per-task tuning!):

| Benchmark (True Depth) | Fixed-Depth Baseline (`slow_epi` / `epi` EM) | **Unified `--epi-hops 3 --epi-hops-adaptive` Mean Hops** | Adaptive Hop-1 / Hop-2 / Hop-3 Hit | **Joint All Exact** | **Adaptive `slow_epi` / `epi` EM** | Delta vs Fixed Depth | `dEnW` |
|---|---|---:|---|---:|---:|---:|---:|
| **1-Hop SQuAD `128w` `val`** (`1` hop) | `12.60% / 11.57%` (`hop1`) | **`1.14`** *(86.3% stop at H1!)* | `99.2% / 13.7% / 0.4%` | — | **`12.19% / 12.40%`** | `−0.41 / +0.83 pp` | `+0.0014` |
| **2-Hop Ripple-2** (`2` hops) | `40.45% / 39.58%` (`hop2`) | **`2.00`** *(0.0% false H3!)* | `100.0% / 100.0% / 0.0%` | **`100.0%`** | **`40.28% / 40.45%`** | `−0.17 / +0.87 pp` | **`0.0000`** |
| **2-Hop Real HotpotQA `192w`** (`2` hops) | `42.19% / 40.63%` (`hop2`) | **`2.02`** *(93.2% stop at H2!)* | `91.1% / 85.9% / 6.8%` | **`79.7%`** *(+1.1 pp)* | **`43.75% / 39.58%`** | **`+1.56 pp` `slow_epi`!** | `+0.0105` |
| **3-Hop Ripple-3** (`3` hops) | `5.56% / 5.38%` (`hop2`) | **`3.00`** *(100% full 3-hop!)* | `100.0% / 100.0% / 100.0%` | **`100.0%`** | **`35.94% / 36.28%`** | **`+30.38 pp` (`6.5×`)!** | `+0.0005` |

One unified inference setting automatically adapts its retrieval depth (`1.14 → 2.00 → 2.02 → 3.00` hops), achieves **100.0% oracle parity** on 2-hop and 3-hop ripple revision, **beats fixed 2-hop by `+1.56 pp` EM (`43.75%`)** on real HotpotQA (rescuing 4 multi-bridge items via explicit Hop-3 forward links with `30.8%` precision on the 6.8% tail), and avoids degrading 1-hop SQuAD.
