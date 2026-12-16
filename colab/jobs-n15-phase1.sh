#!/bin/sh
# N15 Phase 1 — Sub-Factor Ablations, Two-Timescale Handoff (`rel95`/`selective-cur`), Full 3-Schedule
# Proof (`spaced`), & `1,024`-Article (`8,224`-Doc / `16.8 MB`) Zero-Leakage Capacity Stress Test
#
# Motivation from N14:
#   `clip005-sp-gnt` (`--anchor-clip 0.005 --sparse-adamw --anchor-refresh 16 --lr 5e-5 --consolidate-steps 6
#   --distill-alpha 0.75 --anchor-wd 0.0`, 0 B extra storage, 2x cheaper than N10-N13) shattered every
#   continual-learning record with strict zero drift (`sDrf = -0.0016..+0.0001`, `netRawM0 = -0.0043..-0.0093`):
#     - `128E` authentic Wikipedia `w64`:  `eta(end) = 0.454`, `slowAll = +0.404`, `lost = -0.28`, `Q1 = +0.424`
#     - `128E` authentic Wikipedia `w256`: `eta(end) = 0.249 (blk) / 0.219 (int)`, `slowAll = +0.209 / +0.177`, `sDrf = 0.0000`
#     - `64E`  WikiText-103 `w256`:        `eta(end) = 0.439 (blk) / 0.455 (int)`, `slowAll = +0.360 / +0.385`, `Q1 = +0.341 / +0.411`
#
# Structure (13 zero-retraining online runs on `n12-bdet384-hmoe128-enwiki-96k`, 0 B extra storage):
#   Part A (5 runs, `nt-enwiki-w64` blocked — isolate `gnt` sub-factors, speed frontier, & FM handoff):
#     - `gnt-noref`:    `--anchor-refresh 0` (static t=0 anchors vs `ref=16`)
#     - `gnt-a100`:     `--distill-alpha 1.00` (pure hard CE vs `alpha=0.75` at `6 x 5e-5`)
#     - `gnt-lr8e5`:    `--lr 8e-5` (speed frontier: faster `d=1`/`bf1A`/`pLat` at zero drift?)
#     - `gnt-rel95`:    `--release-mode uniform --release-decay 0.95` (two-timescale FM handoff)
#     - `gnt-selcur50`: `--release-mode selective-cur --release-decay 0.50` (selective CE-drop handoff)
#   Part B (4 runs, `nt-enwiki` 256 worlds / 2,080 docs — handoff, `every=2`, & `spaced` schedule):
#     - `gnt-rel95-blk`: `blocked` + `rel95` handoff
#     - `gnt-ev2-blk`:   `blocked` + `--consolidate-every 2` (2x cycles matching w64 cadence)
#     - `fm-spc`:        `spaced` 0-FLOP `FastMem` baseline
#     - `gnt-spc`:       `spaced` `clip005-sp-gnt` (completes blocked + interleaved + spaced proof!)
#   Part C (4 runs, `nt-enwiki-w1024` 1,024 worlds / 8,224 docs / 16.8 MB, strictly unseen `--shard-offset 20`):
#     - `w1024-fm-blk`:  0-FLOP `FastMem` saturation baseline across 1,024 Wikipedia articles (blocked)
#     - `w1024-gnt-blk`: `blocked` `clip005-sp-gnt` (`every=8`, 1,028 cycles, 0 B extra storage)
#     - `w1024-fm-int`:  0-FLOP `FastMem` baseline across 1,024 Wikipedia articles (interleaved)
#     - `w1024-gnt-int`: `interleaved` `clip005-sp-gnt` (`every=8`, 1,028 cycles, 0 B extra storage)
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
if [ -L runs ]; then rm runs; fi
mkdir -p runs
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

copy_run() {
    mkdir -p "$DRIVE_RUNS/$1" || return 1
    for f in runs/$1/*; do
        case "$f" in */summary.json) ;; *) cp -r "$f" "$DRIVE_RUNS/$1/" || return 1 ;; esac
    done
    cp "runs/$1.log" "$DRIVE_RUNS/" && cp "runs/$1/summary.json" "$DRIVE_RUNS/$1/"
}

save() {
    for i in 1 2 3; do
        if copy_run "$1"; then return 0; fi
        echo "save $1: copy to Drive failed (try $i of 3)"; sleep 60
    done
    echo "SAVE FAILED $1"
    failed="$failed save:$1"
    return 1
}

begin() {
    if ! drive_ok; then
        echo "Drive not reachable ($DRIVE_RUNS): stopping."
        exit 1
    fi
    if [ -f "$DRIVE_RUNS/$1/summary.json" ]; then echo "skip $1"; return 1; fi
    echo "start $1 $(date +%H:%M:%S)"
    return 0
}

fail() {
    echo "FAIL $1 (runs/$1.log)"; tail -8 "runs/$1.log"
    cp "runs/$1.log" "$DRIVE_RUNS/" 2>/dev/null
    failed="$failed $1"
}

fetch_meta() {
    meta=$1
    [ -f "runs/$meta/best_params.bin" ] && return 0
    src=""
    if [ -f "$DRIVE_RUNS/$meta/best_params.bin" ]; then
        src="$DRIVE_RUNS/$meta"
    elif [ -f "$DRIVE_ARCHIVE_RUNS/$meta/best_params.bin" ]; then
        src="$DRIVE_ARCHIVE_RUNS/$meta"
    else
        return 1
    fi
    mkdir -p "runs/$meta" && cp "$src/summary.json" "$src/params.bin" "$src/best_params.bin" "runs/$meta/"
}

online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then
        echo "FAIL $name: meta run $meta (best_params.bin) not in runs/ or archive/runs/"
        failed="$failed $name"
        return 0
    fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|consolidation|dreaming|end of stream|prequential)' "runs/$name.log" | tr '\n' ' ')"
}

M_N12=n12-bdet384-hmoe128-enwiki-96k

# ==============================================================================
# Step 0a: Stream-only Authentic English Wikipedia (`nt-enwiki-w64` & `nt-enwiki` 256w)
# ==============================================================================
if [ ! -f data/nt-enwiki-w64/summary.json ]; then
    echo "building data/nt-enwiki-w64 (stream-only, 64 worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-w64 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 64 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --schedules blocked,interleaved,spaced || exit 1
fi

if [ ! -f data/nt-enwiki/summary.json ]; then
    echo "building data/nt-enwiki (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part A: Sub-Factor Ablations, Speed Frontier, & Handoff on `nt-enwiki-w64`
# ==============================================================================
BASE_A="--data data/nt-enwiki-w64 --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 6 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --dream-cfg 0.0"

online n15-enwiki128-w64-gnt-noref    $M_N12 $BASE_A --anchor-refresh 0  --distill-alpha 0.75 --lr 5.0e-5 --release-mode none
online n15-enwiki128-w64-gnt-a100     $M_N12 $BASE_A --anchor-refresh 16 --distill-alpha 1.00 --lr 5.0e-5 --release-mode none
online n15-enwiki128-w64-gnt-lr8e5    $M_N12 $BASE_A --anchor-refresh 16 --distill-alpha 0.75 --lr 8.0e-5 --release-mode none
online n15-enwiki128-w64-gnt-rel95    $M_N12 $BASE_A --anchor-refresh 16 --distill-alpha 0.75 --lr 5.0e-5 --release-mode uniform --release-decay 0.95
online n15-enwiki128-w64-gnt-selcur50 $M_N12 $BASE_A --anchor-refresh 16 --distill-alpha 0.75 --lr 5.0e-5 --release-mode selective-cur --release-decay 0.50

# ==============================================================================
# Part B: `256` Worlds (`2,080` Docs) — Handoff, `every=2`, & `spaced` Schedule
# ==============================================================================
BASE_B="--data data/nt-enwiki --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-steps 6 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 0.75 --lr 5.0e-5 --dream-cfg 0.0"

online n15-enwiki128-w256-gnt-rel95-blk $M_N12 $BASE_B --schedule blocked --consolidate-every 4 --release-mode uniform --release-decay 0.95
online n15-enwiki128-w256-gnt-ev2-blk   $M_N12 $BASE_B --schedule blocked --consolidate-every 2 --release-mode none
online n15-enwiki128-w256-fm-spc        $M_N12 --data data/nt-enwiki --schedule spaced --method fastmem
online n15-enwiki128-w256-gnt-spc       $M_N12 $BASE_B --schedule spaced  --consolidate-every 4 --release-mode none

# ==============================================================================
# Step 0b: Strictly Disjoint `1,024`-Article Authentic English Wikipedia (`--shard-offset 20`)
# ==============================================================================
# Training (`n12-bdet384-hmoe128-enwiki-96k`) consumed ~10 shards starting from shard-offset 0.
# Starting at `--shard-offset 20` draws from completely untouched Parquet shards (0% overlap).
if [ ! -f data/nt-enwiki-w1024/summary.json ]; then
    echo "building data/nt-enwiki-w1024 (stream-only, 1,024 worlds / 8,224 docs, shard-offset 20) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-w1024 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --shard-offset 20 --target-articles 35000 \
        --worlds 1024 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 2 \
        --blocked-cp-every 64 --schedules blocked,interleaved || exit 1
fi

# ==============================================================================
# Part C: `4x` Longer Capacity Stress Test (`1,024` Articles / `8,224` Docs / `16.8 MB`)
# ==============================================================================
BASE_C="--data data/nt-enwiki-w1024 --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 8 --consolidate-steps 6 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 0.75 --lr 5.0e-5 --release-mode none --dream-cfg 0.0"

online n15-enwiki128-w1024-fm-blk  $M_N12 --data data/nt-enwiki-w1024 --schedule blocked     --method fastmem
online n15-enwiki128-w1024-gnt-blk $M_N12 $BASE_C --schedule blocked
online n15-enwiki128-w1024-fm-int  $M_N12 --data data/nt-enwiki-w1024 --schedule interleaved --method fastmem
online n15-enwiki128-w1024-gnt-int $M_N12 $BASE_C --schedule interleaved

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
