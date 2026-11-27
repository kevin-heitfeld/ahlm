# AHLM — Adaptive Hierarchical Language Modeling

AHLM is a research project on language models that start from raw bytes and learn their own
variable-length, multi-level representations. The current model family is **HPGM**
(Hierarchical Predictive Generative Model, "Architecture B"). It is a causal hierarchical
semi-Markov latent-variable model: coarse latent events are generated first and condition
finer ones, every level learns its own durations, and bytes are only the final realisation.

> Status: research prototype. Nothing in this repository is a validated result yet.

The design and the research plan live in [docs/planning/](docs/planning/):

- [ahlm_research_roadmap_and_mathematical_foundation.html](docs/planning/ahlm_research_roadmap_and_mathematical_foundation.html) (v0.1: problem definition, positioning, causality rules, metrics)
- [ahlm_hpgm_architecture_b_v0.2.html](docs/planning/ahlm_hpgm_architecture_b_v0.2.html) (v0.2: HPGM model, ELBO, compute-aware objective, experiment plan and roadmap; supersedes the architecture and roadmap parts of v0.1)

## Engineering constraints

- Everything is implemented from scratch in **Zig 0.17.1** (see [.zigversion](.zigversion)).
  The only external dependency allowed is **CUDA** for GPU acceleration. There are no other
  libraries; only the Zig standard library is used.
- Performance is considered from the start. CPU code uses SIMD (`@Vector`) and multithreading,
  GPU code will use CUDA, and the code is instrumented
  ([src/core/perf.zig](src/core/perf.zig)) and profiled with VTune / WPR+WPA.
- Results must be reproducible. All randomness comes from our own seeded generators
  ([src/core/rng.zig](src/core/rng.zig)), not from `std.Random`, so data stays identical
  across thread counts, machines and Zig releases.

## Roadmap (v0.2)

| Milestone | Content | Status |
|---|---|---|
| M1 | Formal specification review (Propositions 1–3, estimators, preregistered gates) | open |
| **M2** | **Synthetic HSMM benchmark: generator, exact forward algorithm, ground truth** | **first implementation (this branch)** |
| M3 | Baselines: flat and windowed byte models, B-det (E1, E2) | — |
| M4 | HPGM with one latent level (E0, E3, E4; gates G0, G1) | — |
| M5 | Multilevel and adaptive depth (E5, E6; gate G2) | — |
| M6 | Constraint study: decoder window, B-strict/B-res, compute price (E7) | — |
| M7 | Generation and prompting (E8; gate G3) | — |
| M8 | Scaling and comparison with BLT / H-Net | — |
| M9 | Publication | — |

## Build and test

```sh
zig build test                          # unit tests (incl. exact verification of the forward algorithm)
zig build -Doptimize=ReleaseFast        # optimised binary: zig-out/bin/ahlm-bench(.exe)
zig build run -Doptimize=ReleaseFast -- help
```

Build options:

| Option | Default | Meaning |
|---|---|---|
| `-Doptimize=` | `Debug` | Use `ReleaseFast` for any data generation or measurement |
| `-Dperf=` | `true` | Compile the instrumentation zones in or out |
| `-Dtarget=` / `-Dcpu=` | native | Defaults to the host CPU (AVX2 on the development machine) |

## Repository layout

```
build.zig
src/
  main.zig              CLI (ahlm-bench): gen | sample | score | perf
  core/
    rng.zig             SplitMix64 + xoshiro256**, deterministic stream derivation
    parallel.zig        parallel-for over items with dynamic scheduling
    perf.zig            TSC-based instrumentation zones and counters
    json.zig            minimal JSON writer
  synth/                M2 synthetic benchmark
    source.zig          source definition (single source of truth for all probabilities)
    sampler.zig         ancestral sampler + per-byte ground-truth labels
    forward.zig         exact likelihood (semi-Markov forward), brute-force verifier
    stats.zig           per-level statistics and histograms
    bench.zig           split generation, scoring and file output
docs/planning/          research planning documents
```

## M2: synthetic HSMM benchmark

Before natural language is used, HPGM must show that it can recover a **known** hierarchy
(experiment E0, gate G0). The benchmark therefore samples data from a three-level discrete
hierarchical semi-Markov source. Its exact likelihood is computable, so it provides answers that
no natural corpus can: the true entropy rate, true boundaries, true timescales and the true
information per level.

### Source definition

Bytes are level 0. Segments are strictly nested (a level-ℓ boundary is always a level-(ℓ−1)
boundary), and the bytes contain no separators.

| Level | Unit | Generative choice | Duration |
|---|---|---|---|
| 3 | **regime** | next regime (no self-transition); a *key motif* from the regime lexicon | semi-Markov: shifted-Poisson number of motifs per regime (mean 6–14 by regime), capped at `regime_len_max` = 24 and expressed as a hazard |
| 2 | **motif** | key motif with probability `repeat_prob` = 0.25 (long-range repeat within the regime), otherwise Zipf draw from the regime lexicon (12 of 48 motifs; lexicons overlap) | content-dependent: 2–4 syllable slots |
| 1 | **syllable** | variant per slot (35 % of slots have 2–3 alternatives) | content-dependent: 1–4 bytes |
| 0 | **byte** | substitution noise, `noise_prob` = 0.03, uniform over the 16-letter alphabet | — |

The source tables (syllable inventory, motifs, lexicons, hazards) are derived from
`--model-seed`. The documents are derived from `--data-seed`, and each document `i` of split
`s` has its own random stream `derive(data_seed, s, i)`. A document never depends on the size
of any split or on the thread count. A document is the first `doc_len` bytes of a stream that
starts in the initial state. Latent decisions that would only affect later bytes are never
taken, so Σ_z p(b, z) = p(b₁:N) holds exactly.

### Exact likelihood

[src/synth/forward.zig](src/synth/forward.zig) computes log p(b₁:N) and the exact per-byte
predictive code lengths −log₂ p(b_t | b_<t). The algorithm is a semi-Markov forward recursion
over motif boundaries:

- The context is (regime, key, motifs completed in the regime): 1,152 values.
- Motif-internal progress is tracked in "rows", one per possible motif start. Rows do not depend
  on the context, because the motif choice factorises:
  P(m | r, k) = rep·[m = key] + (1−rep)·P_r(m).
- At most 13 rows (the maximum motif length) are alive. The rows are the SIMD lanes of a
  transposed state (`state[position][row]`), so every shift, slot transition and motif sum is a
  single vector operation.
- The context contraction and the duration hazard are fused and register-blocked.
- Everything runs in f64 with per-byte normalisation.

Verification in `zig build test`:

- equality with an **independent brute-force enumeration** of the generative process on a tiny
  source (relative error ≤ 1e-12);
- **normalisation**: Σ over all 2⁸ strings of p(b) = 1 to 1e-12;
- **causality**: changing bytes from position u on leaves all predictions before u unchanged;
- −log p(b) ≤ −log p(b, z) along the sampled path.

A deliberately injected 10 % error in one probability is caught by the brute-force tests.

### Usage

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/ahlm-bench gen                          # default preset -> data/synth-default/
./zig-out/bin/ahlm-bench gen --train-docs 16384 --score-train --out data/synth-big
./zig-out/bin/ahlm-bench sample --docs 2              # show documents with true segmentation
./zig-out/bin/ahlm-bench score --bytes samples.bin    # exact BPB of any byte file (e.g. model samples)
./zig-out/bin/ahlm-bench perf --docs 200              # throughput microbenchmark
```

In `sample` output, `.` marks a syllable boundary, a space a motif boundary, `[Rr]` a new
regime, upper case a noise byte and `*` a motif produced by the key-repeat branch.

`score` uses the same source definition (`--preset`, `--model-seed`). It can therefore score
samples generated by trained models against the true distribution.

### Output files

All files go to `--out` (default `data/synth-<preset>/`, ignored by git) and are little-endian.

| File | Content |
|---|---|
| `source.json` | full source definition: config, syllables, motifs with slot variants, lexicons, hazards |
| `summary.json` | known answers per split (see below) |
| `<split>.bytes` | raw bytes, documents concatenated, each exactly `doc_len` bytes |
| `<split>.labels` | 6 bytes per byte: `u16 syllable, u16 motif, u8 regime, u8 flags` |
| `<split>.nll` | `f32` per byte: exact −log₂ p(b_t \| b_<t) (scored splits: val, test; train with `--score-train`) |
| `<split>.docs.csv` | per document: exact bits, joint bits per level, segment counts |

Label flags: `1` syllable ends, `2` motif ends, `4` regime ends, `8` noise byte, `16` repeated
key motif, `32` first byte of a regime. The level-3 flag of a document's last byte is left at 0
because that decision lies beyond the horizon. Apply the forced end-of-sequence boundary when a
model requires one.

Known answers in `summary.json` (per split):

- `true_bpb` ± `true_bpb_stderr`: exact entropy of the documents in bits per byte (the target
  for IWAE-BPB), plus `true_bpb_second_half` and `true_bits_by_position`.
- `choice_bits_per_byte` per level and `joint_bpb`: the bits committed at each level along the
  true latent path (the source's own rate decomposition, cf. Eq. (9) of v0.2).
- `posterior_entropy_bpb` = joint − marginal = H(z | b) per byte: how ambiguous the hierarchy is
  given the bytes.
- `levels[]`: segment counts, timescale τℓ = bytes / segments, `choice_bits_per_segment` (the
  event information ιℓ), and histograms of children per segment and bytes per segment.

### Reference values (default preset, model seed 1, data seed 1, val split)

Measured with this implementation. These are known answers of the synthetic source, not model
results.

| Quantity | Value |
|---|---|
| true BPB | 0.9291 ± 0.0020 |
| joint BPB along the true path | 0.9525 |
| posterior entropy H(z \| b) | 0.0234 bits/byte |
| choice bits/byte: bytes (noise) / syllable / motif / regime | 0.292 / 0.147 / 0.397 / 0.117 |
| τ₁ syllable / τ₂ motif / τ₃ regime | 2.56 / 7.09 / 70.1 bytes |
| information per event ι₁ / ι₂ / ι₃ | 0.38 / 2.82 / 8.20 bits |
| mean children per segment (levels 1/2/3) | 2.56 bytes / 2.77 syllables / 9.95 motifs |

## Performance

### Instrumentation

[src/core/perf.zig](src/core/perf.zig) provides named zones (`perf.zone("name")` … `.end()`)
and counters. Timing uses the invariant TSC, calibrated against the monotonic clock over the run,
and accumulation is thread-safe with atomics. Zones are meant for per-document and per-phase
granularity, not for inner loops. Every command prints a table at the end (calls, total, mean,
min, max, % of wall time). Build with `-Dperf=false` to remove the zones completely.

### Current numbers

Development machine: Intel Alder Lake laptop, 20 logical CPUs, AVX2; ReleaseFast build.

| Component | Throughput |
|---|---|
| sampler, 1 thread | ~40 MB/s |
| exact forward algorithm, 1 thread | 3.7 µs/byte (0.27 MB/s) |
| exact forward algorithm, 20 threads | ~1.5 MB/s |
| `gen` with defaults (2048 train docs + scored 256 val + 256 test docs of 4 KiB) | ~1.5 s in total |

History of the forward kernel, measured with VTune hotspots:

1. Row-per-start layout: 10.9 µs/byte. About half the time was scalar and indirect work done
   once per row.
2. Lane-transposed state (rows become SIMD lanes): 5.8 µs/byte.
3. Register-blocked, fused context contraction and hazard: 3.7 µs/byte.

Multithreaded scaling is currently ≈ 5.5× on 20 logical CPUs. Likely causes are the laptop's
all-core turbo limits and the P-/E-core mix; this has not been profiled yet.

### Profiling

VTune (hardware event sampling needs administrator rights or the sampling driver; without them,
use user-mode sampling):

```sh
"C:\Program Files (x86)\Intel\oneAPI\vtune\2026.4\bin64\vtune.exe" -collect hotspots -knob sampling-mode=sw ^
    -result-dir vtune_hot -- zig-out\bin\ahlm-bench.exe perf --docs 24 --threads 1
"C:\Program Files (x86)\Intel\oneAPI\vtune\2026.4\bin64\vtune.exe" -report hotspots -result-dir vtune_hot -group-by source-line
```

ReleaseFast builds emit a `.pdb`, so functions and source lines resolve.

Windows Performance Recorder / Analyzer (needs an elevated prompt):

```sh
"C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpr.exe" -start CPU
zig-out\bin\ahlm-bench.exe gen
"C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpr.exe" -stop ahlm.etl
"C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\wpa.exe" ahlm.etl
```

## Next steps

To complete M2:

- Posterior boundary marginals p(m_t^(ℓ) = 1 | b) via a backward pass, giving an *oracle*
  boundary F1 and calibration target for E0 (currently only the true sampled boundaries are
  provided).
- Additional presets for the constraint studies, e.g. longer regimes, a stronger long-range key
  dependency, and a no-noise variant.
- A small analysis script that checks a model's IWAE-BPB, τℓ and depth against `summary.json`.

For M3 onwards:

- Byte-model baselines (E1, E2) with training kernels on CUDA (CUDA 13.2 / RTX 3050 Laptop,
  4 GB on the development machine).
- If scoring throughput ever becomes a bottleneck, batch the forward algorithm across documents
  on the GPU.
