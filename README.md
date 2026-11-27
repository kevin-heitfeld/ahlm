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
| **M2** | **Synthetic HSMM benchmark: generator, exact likelihood, ground truth, oracle posteriors, presets** | **implemented; pending review** |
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
  main.zig              CLI (ahlm-bench): gen | sample | score | perf | presets
  core/
    rng.zig             SplitMix64 + xoshiro256**, deterministic stream derivation
    parallel.zig        parallel-for over items with dynamic scheduling
    perf.zig            TSC-based instrumentation zones and counters
    json.zig            minimal JSON writer
  synth/                M2 synthetic benchmark
    source.zig          source definition (single source of truth for all probabilities)
    sampler.zig         ancestral sampler + per-byte ground-truth labels
    forward.zig         exact likelihood (semi-Markov forward), brute-force verifier
    posterior.zig       exact posterior boundary marginals (forward-backward), brute-force verifier
    stats.zig           per-level statistics, histograms, oracle boundary metrics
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

The table shows the `default` preset; see [Presets](#presets) for the other sources.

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

### Oracle boundary posteriors

[src/synth/posterior.zig](src/synth/posterior.zig) computes, for every byte t, the exact
posterior probabilities P(a syllable / motif / regime ends with b_t | b₁:N). An exact posterior
is the Bayes-optimal boundary detector given the bytes, so these marginals are the *oracle*
targets for boundary recovery in E0 (gate G0). A model's boundary F1 should be compared with the
oracle's F1, not with 1.

Method: forward-backward in the same factorised form as the forward pass.

- **Segment level:** a backward recursion B̂_e(context) over motif ends gives the motif and
  regime boundary posteriors directly.
- **Syllable level:** syllable boundaries need motif-internal posteriors. Inner backward rows
  (one per motif end, lane-transposed) are combined with the forward rows through a
  context-contracted segment weight G_{s,m}(e).
- **Memory:** the inner forward rows do not depend on the context, so they are recomputed
  block-wise during the backward sweep. Only the start masses and normalisers are stored per
  document (≈ 38 MB per thread for 4 KiB documents).
- **At the last byte,** the regime posterior is the probability that the not-yet-decided hazard
  fires. The oracle metrics exclude that position.

Verification:

- equality with brute-force path enumeration on the tiny source;
- two independent routes to P(motif boundary) agree to 1e-9;
- nesting P(L3) ≤ P(L2) ≤ P(L1);
- all presets run.
- **At scale, the marginals are calibrated:** in every 0.1-wide probability bin, the observed
  boundary frequency matches the mean posterior within sampling noise. Expected boundary counts
  match true counts to ~0.01 % (e.g. 331,791 vs. 331,774 syllable boundaries in the `ambiguous`
  preset).

### Presets

`ahlm-bench presets` lists them. All share the structure above; the variants support the
constraint and control studies (E0, E5–E7). The values below are the val split (128 docs of
4 KiB; `default`: 256 docs) at model seed 1, with F1 at threshold 0.5.

| Preset | Purpose | true BPB | H(z\|b) bits/B | τ₁ / τ₂ / τ₃ (bytes) | oracle F1 syllable / motif / regime |
|---|---|---|---|---|---|
| `default` | reference source | 0.929 | 0.023 | 2.6 / 7.1 / 70 | 1.000 / 1.000 / 0.926 |
| `long-range` | 6 regimes, larger overlapping lexicons, key repeat 0.5, regimes of 15–30 motifs | 0.805 | 0.003 | 2.7 / 7.6 / 168 | 1.000 / 1.000 / 0.905 |
| `clean` | default without byte noise | 0.640 | 0.023 | 2.6 / 7.1 / 70 | 1.000 / 1.000 / 0.929 |
| `no-regime` | control: 1 regime, no key repeats, so level 3 does not affect the bytes | 0.826 | 0.046 | 2.6 / 7.8 / 78 | 1.000 / 1.000 / 0.000 |
| `ambiguous` | 4-letter alphabet, 10 short overlapping syllables, noise 0.05 | 1.276 | 0.082 | 1.6 / 4.4 / 44 | 0.989 / 0.983 / 0.835 |
| `wide` | syllables 2–6 B, motifs 3–6 slots (window up to 36 B) | 0.566 | 0.009 | 4.3 / 19 / 188 | 1.000 / 1.000 / 0.929 |
| `tiny` | exhaustive verification in unit tests only | — | — | — | — |

Observations:

- In all presets except `ambiguous`, syllable and motif boundaries are almost deterministic given
  the bytes. Distinct multi-letter syllables and motifs make the parse essentially unique; only
  the regime level is uncertain. `ambiguous` is the preset to use when low-level boundary
  inference itself should be hard.
- In `no-regime`, the regime boundaries are a renewal process with no effect on the bytes. They
  are not identifiable (oracle F1 0) and their duration bits show up entirely as posterior
  entropy. A learned hierarchy should not need, or should prune, a third level here.
- When `repeat_prob` = 0 the key motif is not drawn at all (`key_p` in `source.json`), so it adds
  no unidentifiable choice bits.

### Usage

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/ahlm-bench gen                          # default preset -> data/synth-default/
./zig-out/bin/ahlm-bench gen --preset ambiguous             # -> data/synth-ambiguous/
./zig-out/bin/ahlm-bench gen --train-docs 16384 --score-train --out data/synth-big
./zig-out/bin/ahlm-bench gen --no-posterior           # skip oracle posteriors (faster)
./zig-out/bin/ahlm-bench presets                      # list source presets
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
| `<split>.post` | 3 × `f32` per byte: exact posterior P(syllable / motif / regime ends at t \| document) (scored splits, unless `--no-posterior`) |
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
- `oracle_boundaries[]` (scored splits): per level, the oracle's precision / recall / F1 at
  threshold 0.5, log loss and Brier score of the marginals, expected vs. true boundary counts,
  and a 10-bin calibration table.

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
| oracle boundary F1 syllable / motif / regime | 1.0000 / 1.0000 / 0.926 |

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
| oracle posterior backward pass, 1 thread (default preset) | ~18 µs/byte (72 ms per 4 KiB document) |
| `gen` with defaults (2048 train docs + scored 256 val + 256 test docs of 4 KiB, incl. posteriors) | ~8 s in total (~1.5 s with `--no-posterior`) |

The posterior backward pass costs about 4× the forward pass. Its cost grows with the window
squared (`wide`: ~10× the default) and with the number of contexts (`long-range`: ~4×). Two
VTune-guided changes made it scale to 20 threads: dropping one full context pass (motif and regime
posteriors reuse the segment-weight dot products), and halving the block of recomputed rows.
Together they reduced the per-document time under full load from 760 ms to 240 ms, because
before them the per-thread working set overflowed L2/L3.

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

Before closing M2:

- Review the source design and the presets against the preregistered gate thresholds (M1). In
  particular, decide whether `ambiguous` (rather than `default`) should be the primary E0 source.
- An evaluation command that checks a model's IWAE-BPB, boundary posteriors (F1 against the
  oracle), τℓ and depth against `summary.json`. This is most useful once M3/M4 produce model
  outputs.

For M3 onwards:

- Byte-model baselines (E1, E2) with training kernels on CUDA (CUDA 13.2 / RTX 3050 Laptop,
  4 GB on the development machine).
- If scoring throughput ever becomes a bottleneck, batch the forward algorithm across documents
  on the GPU.
