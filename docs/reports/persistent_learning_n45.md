# AHLM Track 1 → Track 2 Transfer — N45a: Causal Segment Mean-Pooling (`--pool-main`) in `B-det` (`L = 1` & `L = 2`) on Real `16–32 KiB` Natural Text

> **Scope:** Tests transferring HPGM's strictly causal segment mean-pooling (`--pool-main`) into `B-det` (`L = 1` and `L = 2`) across 6 controlled NVIDIA L4 runs on the exact same `16 KiB` & `32 KiB` repo/book-disjoint PG-19 Books and Python Code benchmarks as N44/N44b:
> 1. **Clean Track 1 vs Track 2 attribution (`16 KiB` Code & Books, `L = 1`):** Isolates how much of N44b balanced discrete HPGM's advantage over `B-det` (`−0.381` BPB on Python code, `−0.069` BPB on PG-19 books) came from `pool_main` vs discrete latent `z` + learned semi-Markov boundaries.
> 2. **Pooled asymmetric `L = 2` `B-det` (`32 KiB` Code & Books):** Combines `--pool-main` with wider decoder/mid windows (`--dec-window 128/256`, `--mid-window 64`) to test closing the remaining `Flat W = 1024` gap on `32 KiB` Python code and PG-19 books at `−30%..−34%` fewer FLOPs.
>
> **Commit:** `123a5ea` (race-free 64-bit CUDA `pool_rows_fwd`/`pool_rows_bwd`, `ref_bdet.zig` `L = 1` & `L = 2` `f64` FD tests, `bdet.zig` GPU parity tests, CLI/JSON/chunks/generate wiring).
> **Job script:** [colab/jobs-n45a-poolmain.sh](../../colab/jobs-n45a-poolmain.sh) (NVIDIA L4, `--fp16`, `d = 256, H = 8, ff = 1024`, eff. batch `4`, `12,000` steps).

---

## 1. Mechanism (`--pool-main` in `B-det`)

Standard `B-det` (`gather_rows`) feeds `enc2`/`main` only the single boundary-byte encoder state $h_{a_j}$ at each chunk start $a_j$. With `--pool-main` (`pool_rows_fwd`/`pool_rows_bwd` in [kernels.cu](../../src/model/kernels.cu), [bdet.zig](../../src/model/bdet.zig)), chunk $j = 0$ receives $h_0$ and every chunk $j \ge 1$ receives the strictly causal mean over all states of chunk $j - 1$:
$$x_j^{\text{pool}} = \frac{1}{a_j - a_{j-1}} \sum_{t = a_{j-1} + 1}^{a_j} h_t \qquad (\text{all } t \le a_j \implies \text{zero causal leakage}).$$
In `L = 2`, the identical operation applies at both L1 ($h \to \text{enc2}$) and L2 ($h_2 \to \text{main}$), adding **0 extra parameters** and negligible FLOPs ($\sim d$ additions/byte).

---

## 2. Controlled Experimental Results (Colab L4, All 6 Runs vs N44 / N44b)

### 2.1 `16 KiB` Natural Text — Clean Attribution: `pool_main` vs Balanced Discrete HPGM (`L = 1`)

| Corpus & Run | Arch | Inf MF/B | `kB/s` | **Val BPB** (Best) | `header` | `body_first` | `recur_near` | **`recur_far`** | `B/c1` | Gen `ref_bpb` (`UTF-8`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Python Code `16 KiB`** | | | | | | | | | | |
| `n44-code16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `641` | `1.3805` | `1.3536` | `1.2669` | `1.3982` | `1.9451` | — | `1.6650` (`87.5%`) |
| `n44-code16-bdet1` (N44) | `bdet L=1` | `4.85` | `656` | `1.4523` (`1.4506`) | `1.4138` | `1.3132` | `1.6309` | `1.9817` | `5.14` | `2.0211` (`100%`) |
| `n44b-code16-hpgm-cat64-bal05-r25` (N44b) | `hpgm-cat64` | **`5.36`** | `231` | `1.0714` (`IWAE 1.047`) | `1.2429` | `1.0775` | `0.7820` | `1.1807` | `3.96` | `2.3509` (`93.8%`) |
| **`n45a-code16-bdet1-pool`** (N45a) | **`bdet L=1 + pool`** | `8.37` | `467` | **`0.9315`** (`0.9296`, `−0.521`!) | **`1.1006`** | **`0.9662`** | **`0.5324`** | **`1.0214`** (`−0.960`!) | `2.23` | **`1.6619`** (`100%`, beats Flat!) |
| **PG-19 Books `16 KiB`** | | | | | | | | | | |
| `n44-books16-flat-w256` (`6k`) | `flat W=256` | `6.69` | `640` | `1.6763` | `1.6997` | `1.6216` | `2.1642` | `1.9217` | — | **`1.7851`** (`100%`) |
| `n44-books16-bdet1` (N44) | `bdet L=1` | `5.41` | `639` | `1.6757` | `1.7076` | `1.6202` | `2.1743` | `1.9126` | `4.05` | `1.9957` (`100%`) |
| `n45a-books16-bdet1-pool` (N45a) | `bdet L=1 + pool` | `5.08` | **`679`** | `1.6737` (`−0.002`) | `1.7017` | `1.6209` | `2.1410` | `1.9042` (`−0.008`) | `4.60` | **`1.9171`** (`−0.079`!, `100%`) |
| **`n44b-books16-hpgm-cat64-bal05`** (N44b) | **`hpgm-cat64`** | **`4.80`** | `237` | **`1.6066`** (`−0.067` vs pool!) | **`1.6409`** | **`1.5568`** | **`2.0394`** | **`1.8172`** (`−0.087` vs pool!) | `4.98` | `2.0212` (`100%`) |

### 2.2 `32 KiB` Natural Text — Pooled Asymmetric `L = 2` `B-det` vs `Flat W = 1024`

| Corpus & Run | Arch | Inf MF/B | `kB/s` | **Val BPB** (Best) | `header` | `body_first` | `recur_near` | **`recur_far`** | `B/c1` (`B/c2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Python Code `32 KiB`** | | | | | | | | | |
| `n44-code32-flat-w1024` | `flat W=1024` | `7.47` | `547` | **`0.8934`** (`0.8924`) | **`0.9653`** | **`0.8461`** | **`0.4050`** | `1.5393` | — |
| `n44-code32-bdet1` (N44) | `bdet L=1` | `5.83` | `551` | `1.1840` (`1.1795`) | `1.2422` | `1.0492` | `1.2244` | `1.6619` | `4.65` |
| `n44-code32-bdet2` (`dw=31, mw=31`) | `bdet L=2` | `5.04` | `534` | `1.0853` (`1.0837`) | `1.1346` | `0.9890` | `0.9375` | `1.6041` | `3.19` (`15.3`) |
| `n45a-code32-bdet2-pool` (`dw=31, mw=31`) | `bdet L=2 + pool` | `5.34` | `520` | `1.0636` (`1.0601`, `−0.022`) | `1.1093` | `0.9751` | `0.8929` | `1.5762` (`−0.028`) | `2.83` (`11.8`) |
| `n44b-code32-bdet2-dw128-mw64` (N44b) | `bdet L=2` | **`4.86`** | `582` | `0.9705` (`0.9687`) | `1.0269` | `0.8986` | `0.6516` | `1.5583` | `4.03` (`18.2`) |
| `n45a-code32-bdet2-dw128-mw64-pool` (N45a) | `bdet L=2 + pool` | `5.25` | `532` | `0.9506` (`0.9496`, `−0.020`) | `1.0061` | `0.8941` | `0.5820` | **`1.5252`** *(beats Flat!)* | `3.13` (`13.6`) |
| **`n45a-code32-bdet2-dw256-mw64-pool`** (N45a) | **`bdet L=2 + pool`** | **`4.97`** (`−33.5%`) | **`587`** (`+7.3%`) | **`0.9076`** (`0.9058`, **`−0.276` vs L1!**) | `0.9743` | `0.8645` | **`0.4233`** | **`1.5363`** *(beats Flat!)* | `4.28` (`16.8`) |
| **PG-19 Books `32 KiB`** | | | | | | | | | |
| `n44-books32-flat-w1024` | `flat W=1024` | `7.47` | `545` | **`1.6017`** | **`1.6329`** | **`1.5212`** | **`2.0916`** | `1.8711` | — |
| **`n44b-books32-bdet2-dw128`** (N44b) | **`bdet L=2`** | `5.19` (`−31%`) | `556` | **`1.6058`** | `1.6386` | `1.5251` | `2.2511` | **`1.8386`** (`−0.033` vs Flat!) | `3.36` (`12.8`) |
| `n45a-books32-bdet2-dw128-pool` (N45a) | `bdet L=2 + pool` | **`5.02`** (`−33%`) | **`582`** | `1.6134` (`+0.0076`) | `1.6496` | `1.5296` | `2.2790` | `1.8546` (`−0.017` vs Flat) | `3.64` (`14.8`) |

---

## 3. Key Scientific Conclusions

1. **Clean attribution of Track 1 (HPGM) vs Track 2 (`B-det`):**
   - **On Python code (`16 KiB`):** `--pool-main` transforms `L = 1` `B-det` (`1.4523 → 0.9315`, **`−0.521` BPB**; `far_recur 1.9817 → 1.0214`, **`−0.960` BPB**; unconditional generation `ref_bpb 2.0211 → 1.6619` at `100%` valid UTF-8, beating `Flat W = 256`'s `1.6650`), proving that single-byte boundary gathering (`h_{a_j}`) was the primary bottleneck for identifier-level retrieval in `B-det` (with chunks adapting to `2.23 B/c1`, `8.37 MF/B`, beating even unconstrained `17.39 MF/B` HPGM at `< 0.5×` FLOPs!).
   - **On PG-19 English prose (`16 KiB`):** `--pool-main` improves `B-det L = 1` only marginally on likelihood (`1.6757 → 1.6737`, `−0.002` BPB; though cutting FLOPs `5.41 → 5.08 MF/B` and improving prior generation `ref_bpb` by **`−0.079` BPB** to `1.9171`). Thus **`97%` of balanced discrete HPGM's `−0.069` BPB (`−0.095` `far_recur`) victory on real English books (`1.6066` at `4.80 MF/B`) comes genuinely from HPGM's learned semi-Markov word boundaries + `64/64` discrete segment latents**, NOT from `pool_main`.
2. **All-time `32 KiB` Python code Pareto frontier for `L = 2` `B-det`:**
   - `--pool-main` gives a consistent `−0.020` to `−0.022` BPB gain on `code32` at every window setting (`dw=31`: `1.0853 → 1.0636`; `dw=128, mw=64`: `0.9705 → 0.9506`, beating `Flat W = 1024` on `far_recur` `1.5252` vs `1.5393`).
   - Pairing `--pool-main` with `--dec-window 256 --mid-window 64` hits **`0.9076` (best `0.9058`, `−0.276` BPB over `L = 1` `B-det`)** — within `0.013` BPB of `Flat W = 1024` (`0.8934`) overall while **beating `Flat W = 1024` on `body_recur_far` (`1.5363` vs `1.5393`), using `−33.5%` fewer FLOPs (`4.97` vs `7.47 MF/B`), and running `+7.3%` faster on L4 (`587` vs `547 kB/s`)**.
3. **Domain-dependent pooling nuance at `L = 2`:**
   - On `books32` (`L = 2`), pooling across both L1 and L2 slightly blurred phrase-level prose (`1.6058 → 1.6134`, `+0.0076` BPB) while running slightly faster (`582` vs `556 kB/s`, `5.02` vs `5.19 MF/B`). For a unified multilingual+code `1B` backbone, **L1-only pooling (or learned gated pool + boundary residual `α·pool + (1−α)·h[a_j]`)** paired with `--dec-window 128..256` combines the best of both worlds.
