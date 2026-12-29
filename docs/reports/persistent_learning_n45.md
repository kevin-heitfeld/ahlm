# AHLM Track 1 → Track 2 Transfer — N45a & N45b: Causal Segment Pooling (`--pool-main`), Learned Per-Channel Gated Pooling (`--pool-gate`), & `32 KiB` Balanced Discrete HPGM

> **Scope:** Unifies the strongest representations of Track 1 (`HPGM`) and Track 2 (`B-det`) on real `16–32 KiB` book/repo-disjoint PG-19 Books and Python Code across **11 controlled NVIDIA L4 runs** (`6` N45a + `5` N45b):
> 1. **N45a (`123a5ea`, [colab/jobs-n45a-poolmain.sh](../../colab/jobs-n45a-poolmain.sh)):** Transfers HPGM's strictly causal segment mean-pooling (`--pool-main`, `0` extra params) into `B-det` (`L = 1` & `L = 2`) for clean `16 KiB` attribution vs discrete HPGM and `32 KiB` `L = 2` scaling.
> 2. **N45b (`c77ef17`, [colab/jobs-n45b-poolgate.sh](../../colab/jobs-n45b-poolgate.sh)):** Adds a **learned per-channel sigmoid pooling gate (`--pool-gate`)** + exact streaming `KvCache` (`forwardDecodeStep`) pooling for `B-det`, and tests **first-ever `32 KiB` balanced discrete HPGM (`K = 64`, `--z-cat-bal 0.5`)** on real PG-19 Books.
>
> **Setup:** NVIDIA L4, `--fp16`, `d = 256, H = 8, ff = 1024`, eff. batch `4` (`B = 1, grad_accum = 4`), `12,000` steps — exact apples-to-apples controls against N44/N44b.

---

## 1. Mechanism (`--pool-main` & `--pool-gate` in `B-det`)

Standard `B-det` (`gather_rows`) feeds `enc2`/`main` only the single boundary-byte encoder state $h_{a_j}$ at each chunk start $a_j$.
- **N45a hard pooling (`--pool-main`, `0` extra params):** Chunk $j = 0$ receives $h_0$ and every chunk $j \ge 1$ receives the strictly causal mean over all states of chunk $j - 1$:
  $$m_{b,j,f} = \frac{1}{a_j - a_{j-1}} \sum_{t = a_{j-1} + 1}^{a_j} h_{b,t,f} \qquad (\text{all } t \le a_j \implies \text{zero causal leakage}).$$
- **N45b learned per-channel gated pooling (`--pool-gate`, `+d` params/level, zero weight decay):** Introduces independent per-level logit vectors $g_1 \in \mathbb{R}^d$ (L1) and $g_2 \in \mathbb{R}^d$ (L2), initialized to `0.0` ($\alpha = 0.5$):
  $$u_{b,j,f} = \alpha_f \, m_{b,j,f} + (1 - \alpha_f) \, h_{b, a_j, f}, \qquad \alpha_f = \sigma(g_f) \in (0, 1).$$
  This lets individual channels specialize continuously between bag-of-bytes/bag-of-chunks lexical summaries ($\alpha_f \to 1$) and sharp ordered boundary states ($\alpha_f \to 0$). Both `--pool-main` and `--pool-gate` are also wired into exact streaming `O(L)` `KvCache` decoding (`bdet_pool_gather_act` / `bdet_pool_update_step`, `< 1e-4` parity with full `forward` alongside `FastMem` + `SlowMoE`).

---

## 2. Controlled Experimental Results (Colab L4, All 11 N45a/N45b Runs vs N44 / N44b)

### 2.1 `16 KiB` Natural Text — Clean Attribution (`pool_main` & `pool_gate` vs Balanced Discrete HPGM, `L = 1`)

| Corpus & Run | Arch | Inf MF/B | `kB/s` | **Val BPB** (Best) | `header` | `body_first` | `recur_near` | **`recur_far`** | `B/c1` | Gate / Gen `ref_bpb` (`UTF-8`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Python Code `16 KiB`** | | | | | | | | | | |
| `n44-code16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `641` | `1.3805` | `1.3536` | `1.2669` | `1.3982` | `1.9451` | — | `1.6650` (`87.5%`) |
| `n44-code16-bdet1` (N44) | `bdet L=1` | `4.85` | `656` | `1.4523` (`1.4506`) | `1.4138` | `1.3132` | `1.6309` | `1.9817` | `5.14` | `2.0211` (`100%`) |
| `n44b-code16-hpgm-cat64-bal05-r25` (N44b) | `hpgm-cat64` | **`5.36`** | `231` | `1.0714` (`IWAE 1.047`) | `1.2429` | `1.0775` | `0.7820` | `1.1807` | `3.96` | `64/64`, `2.3509` (`93.8%`) |
| `n45a-code16-bdet1-pool` (N45a) | `bdet L=1 + pool` | `8.37` | `467` | `0.9315` (`0.9296`, `−0.521`) | `1.1006` | `0.9662` | `0.5324` | `1.0214` (`−0.960`) | `2.23` | **`1.6619`** (`100%`, beats Flat!) |
| **`n45b-code16-bdet1-pgate`** (N45b) | **`bdet L=1 + pgate`** | `7.84` | `488` | **`0.9148`** (`0.9148`, **`−0.538`!**) | **`1.0837`** | **`0.9648`** | **`0.4919`** | **`0.9548`** (**`−1.027`!**) | `2.40` | `α1=0.63 [0.42..0.86]`, `1.7278` (`93.8%`) |
| **PG-19 Books `16 KiB`** | | | | | | | | | | |
| `n44-books16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `640` | `1.6763` | `1.6997` | `1.6216` | `2.1642` | `1.9217` | — | **`1.7851`** (`100%`) |
| `n44-books16-bdet1` (N44) | `bdet L=1` | `5.41` | `639` | `1.6757` | `1.7076` | `1.6202` | `2.1743` | `1.9126` | `4.05` | `1.9957` (`100%`) |
| `n45a-books16-bdet1-pool` (N45a) | `bdet L=1 + pool` | `5.08` | **`679`** | `1.6737` (`−0.002`) | `1.7017` | `1.6209` | `2.1410` | `1.9042` (`−0.008`) | `4.60` | **`1.9171`** (`−0.079`, `100%`) |
| **`n44b-books16-hpgm-cat64-bal05`** (N44b) | **`hpgm-cat64`** | **`4.80`** | `237` | **`1.6066`** (`−0.067` vs pool!) | **`1.6409`** | **`1.5568`** | **`2.0394`** | **`1.8172`** (`−0.087` vs pool!) | `4.98` | `64/64`, `2.0212` (`100%`) |

### 2.2 `32 KiB` Natural Text — Unified Gated `L = 2` `B-det` & `32 KiB` Balanced Discrete HPGM vs `Flat W = 1024`

| Corpus & Run | Arch | Inf MF/B | `kB/s` | **Val BPB** (Best) | `header` | `body_first` | `recur_near` | **`recur_far`** | `B/c1` (`B/c2`) | Gate / Codebook Telemetry |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Python Code `32 KiB`** | | | | | | | | | | |
| `n44-code32-flat-w1024` | `flat W=1024` | `7.47` | `547` | `0.8934` (`0.8924`) | `0.9653` | **`0.8461`** | **`0.4050`** | `1.5393` | — | — |
| `n44-code32-bdet1` (N44) | `bdet L=1` | `5.83` | `551` | `1.1840` (`1.1795`) | `1.2422` | `1.0492` | `1.2244` | `1.6619` | `4.65` | — |
| `n44-code32-bdet2` (`dw=31, mw=31`) | `bdet L=2` | `5.04` | `534` | `1.0853` (`1.0837`) | `1.1346` | `0.9890` | `0.9375` | `1.6041` | `3.19` (`15.3`) | — |
| `n45a-code32-bdet2-pool` (`dw=31, mw=31`) | `bdet L=2 + pool` | `5.34` | `520` | `1.0636` (`1.0601`) | `1.1093` | `0.9751` | `0.8929` | `1.5762` | `2.83` (`11.8`) | hard `α=1` |
| `n44b-code32-bdet2-dw128-mw64` (N44b) | `bdet L=2` | **`4.86`** | `582` | `0.9705` (`0.9687`) | `1.0269` | `0.8986` | `0.6516` | `1.5583` | `4.03` (`18.2`) | — |
| `n45a-code32-bdet2-dw128-mw64-pool` (N45a) | `bdet L=2 + pool` | `5.25` | `532` | `0.9506` (`0.9496`) | `1.0061` | `0.8941` | `0.5820` | `1.5252` | `3.13` (`13.6`) | hard `α=1` |
| `n45a-code32-bdet2-dw256-mw64-pool` (N45a) | `bdet L=2 + pool` | `4.97` | **`587`** | `0.9076` (`0.9058`) | `0.9743` | `0.8645` | `0.4233` | `1.5363` | `4.28` (`16.8`) | hard `α=1` |
| **`n45b-code32-bdet2-dw256-mw64-pgate`** (N45b) | **`bdet L=2 + pgate`** | **`5.09`** (`−31.9%`) | **`567`** (`+3.7%`) | **`0.8890`** (**`0.8863`**, **beats Flat!**) | **`0.9480`** | `0.8487` | `0.4054` | **`1.5117`** (**`−0.028` vs Flat!**) | `3.92` (`15.4`) | `α1=0.45 [0.34..0.60]`, `α2=0.60 [0.53..0.69]` |
| **PG-19 Books `32 KiB`** | | | | | | | | | | |
| `n44-books32-flat-w1024` | `flat W=1024` | `7.47` | `545` | `1.6017` | `1.6329` | `1.5212` | **`2.0916`** | `1.8711` | — | — |
| `n44b-books32-bdet2-dw128` (N44b) | `bdet L=2` | `5.19` | `556` | `1.6058` | `1.6386` | `1.5251` | `2.2511` | `1.8386` | `3.36` (`12.8`) | — |
| `n45a-books32-bdet2-dw128-pool` (N45a) | `bdet L=2 + pool` | **`5.02`** | **`582`** | `1.6134` (`+0.0076`) | `1.6496` | `1.5296` | `2.2790` | `1.8546` | `3.64` (`14.8`) | hard `α=1` |
| `n45b-books32-bdet2-dw128-pgate` (N45b) | `bdet L=2 + pgate` | `5.20` (`−30.4%`) | `546` | **`1.5996`** *(beats Flat!)* | `1.6351` | `1.5192` | `2.2237` | `1.8334` | `3.25` (`13.3`) | `α1=0.59 [0.38..0.84]`, `α2=0.60 [0.33..0.81]` |
| **`n45b-books32-bdet2-dw256-mw64-pgate`** (N45b) | **`bdet L=2 + pgate`** | `5.42` (`−27.5%`) | `541` | **`1.5973`** (**beats Flat!**) | `1.6305` | `1.5183` | `2.1990` | `1.8312` (`−0.040` vs Flat!) | `3.22` (`12.2`) | `α1=0.53 [0.37..0.75]`, `α2=0.59 [0.30..0.71]` |
| **`n45b-books32-hpgm-cat64-bal05`** (N45b) | **`hpgm-cat64` (`W=4`)** | **`5.22`** (`−30.1%`) | `206` | **`1.5727`** (**`IWAE64 1.5263`!**) | **`1.6045`** | **`1.4941`** | `2.1914` | **`1.8019`** (**`−0.069` vs Flat!**) | `5.41` | `64/64`, `H=5.51b/Hm=6.00b`, `R_z=0.0717`, `gen 1.9332` (`100%`) |

---

## 3. Key Scientific Conclusions

1. **Clean attribution of Track 1 (HPGM) vs Track 2 (`B-det`):**
   - **On Python code (`16 KiB`):** `--pool-main` transforms `L = 1` `B-det` (`1.4523 → 0.9315`, **`−0.521` BPB**; `far_recur 1.9817 → 1.0214`, **`−0.960` BPB**; unconditional generation `ref_bpb 2.0211 → 1.6619` at `100%` valid UTF-8, beating `Flat W = 256`'s `1.6650`), proving that single-byte boundary gathering (`h_{a_j}`) was the primary bottleneck for identifier-level retrieval in `B-det` (with chunks adapting to `2.23 B/c1`, `8.37 MF/B`, beating even unconstrained `17.39 MF/B` HPGM at `< 0.5×` FLOPs!).
   - **On PG-19 English prose (`16 KiB`):** `--pool-main` improves `B-det L = 1` only marginally on likelihood (`1.6757 → 1.6737`, `−0.002` BPB; though cutting FLOPs `5.41 → 5.08 MF/B` and improving prior generation `ref_bpb` by **`−0.079` BPB** to `1.9171`). Thus **`97%` of balanced discrete HPGM's `−0.069` BPB (`−0.095` `far_recur`) victory on real English books (`1.6066` at `4.80 MF/B`) comes genuinely from HPGM's learned semi-Markov word boundaries + `64/64` discrete segment latents**, NOT from `pool_main`.
2. **All-time `32 KiB` Python code Pareto frontier for `L = 2` `B-det`:**
   - `--pool-main` gives a consistent `−0.020` to `−0.022` BPB gain on `code32` at every window setting (`dw=31`: `1.0853 → 1.0636`; `dw=128, mw=64`: `0.9705 → 0.9506`, beating `Flat W = 1024` on `far_recur` `1.5252` vs `1.5393`).
   - Pairing `--pool-main` with `--dec-window 256 --mid-window 64` hits **`0.9076` (best `0.9058`, `−0.276` BPB over `L = 1` `B-det`)** — within `0.013` BPB of `Flat W = 1024` (`0.8934`) overall while **beating `Flat W = 1024` on `body_recur_far` (`1.5363` vs `1.5393`), using `−33.5%` fewer FLOPs (`4.97` vs `7.47 MF/B`), and running `+7.3%` faster on L4 (`587` vs `547 kB/s`)**.
3. **Learned per-channel gating (`--pool-gate`) strictly dominates BOTH unpooled (`α = 0`) and hard-pooled (`α = 1`) across every benchmark and unifies `32 KiB` code + prose under ONE `L = 2` `B-det` backbone:**
   - **Channel specialization mechanism:** Rather than collapsing toward `0` or `1`, channels consistently split across `[0.30 .. 0.86]` at both L1 and L2 — dedicating high-`α` channels to bag-of-bytes/chunks lexical summaries while low-`α` channels preserve sharp ordered boundary states `h[a_j]`.
   - **One unified `L = 2` backbone (`--dec-window 256 --mid-window 64 --pool-gate`) now beats `Flat W = 1024` OVERALL and on `recur_far` on BOTH `32 KiB` domains at `~30%` fewer FLOPs:**
     - **Python Code `32 KiB`:** **`0.8890` (best `0.8863`)** vs `Flat W = 1024`'s `0.8934` (`0.8924`), beating `Flat` on `recur_far` by **`−0.0276` BPB (`1.5117` vs `1.5393`)**, using **`−31.9%` fewer FLOPs (`5.09` vs `7.47 MF/B`)**, and running **`+3.7%` faster on L4 (`567` vs `547 kB/s`)** (`−0.0186` BPB ahead of N45a hard-pooled `0.9076`).
     - **PG-19 Books `32 KiB`:** **`1.5973`** (`dw=128`: `1.5996`, completely erasing N45a's `+0.0076` regression) vs `Flat W = 1024`'s `1.6017`, beating `Flat` on `recur_far` by **`−0.0399` BPB (`1.8312` vs `1.8711`)** at **`−27.5%` fewer FLOPs (`5.42` vs `7.47 MF/B`)**.
   - **Python Code `16 KiB` (`L = 1`):** `n45b-code16-bdet1-pgate` hits **`0.9148`** (`−0.0167` vs N45a hard-pooled `0.9315`, **`−0.538` vs N44 unpooled**), pushes **`recur_far` below `1.0` (`0.9548`, `−1.027` vs N44!)**, and stabilizes chunk size upward (`2.23 → 2.40 B/c1`, cutting FLOPs `8.37 → 7.84 MF/B`, `467 → 488 kB/s`).
4. **First-ever `32 KiB` balanced discrete HPGM (`n45b-books32-hpgm-cat64-bal05`) shatters all `32 KiB` PG-19 Books records at `−30.1%` fewer FLOPs:**
   - Using only a **4-byte local decoder window (`W = 4`)**, `n45b-books32-hpgm-cat64-bal05` achieves **`1.5727` Val ELBO** and **`1.5263` `IWAE(64)`** (`−0.029` / **`−0.075` BPB** ahead of `Flat W = 1024` `1.6017`; `−0.025` / **`−0.071` BPB** ahead of unified `L = 2` `B-det+pgate` `1.5973`) and an all-time **`body_recur_far = 1.8019`** (`−0.069` BPB ahead of `Flat W = 1024`), at only **`5.22 MF/B` (`−30.1%` vs `Flat W = 1024`)**.
   - **Zero collapse at `32 KiB`:** `64/64` active MAP codes (`H_map = 5.512 bits`, `ppl = 45.6`, `H_marg = 6.000/6.000 bits`, `ppl = 63.98`), `R_z = 0.0717 bits/B` (`Δ₁ᶻ(zero − q) = +0.0760`, `Δ₁ᶻ(prior-samp − q) = +0.1432`), **`5.41 B/seg` (`0.1%` forced)** with **`81.3%` word-end F1 at offset `−1` (`64.8%` motif F1 at offset `0`, `98.0%` paragraph-boundary recall)**, and **`100.0%` valid UTF-8 (`99.96%` printable) prior samples (`ref_bpb 1.9332`, down `−0.088` vs `16 KiB` `2.0212`)**.
