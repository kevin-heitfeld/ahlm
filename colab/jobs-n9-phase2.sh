#!/bin/sh
# N9 Phase 2 — Zero-Storage Dream Consolidation Frontier Push & 3-Schedule Confirmation
# Zero retraining, zero code changes: runs directly on existing `n8-bdet384-hmoe64-wiki` (81.5M)
# with existing `ahlm-src.tar.gz` (08a413c) already on Drive.
#
# 5 runs (~45 min total on L4, all 124.5 KiB FastMem only -> 0 B stored text cues & 0 B stored tags):
#   1. `dreamcur-a100-lr15e4-blk`: push alpha 0.75 -> 1.00 (Phase 1 had sDrf=+0.0003 headroom!)
#   2. `dreamcur-a075-lr2e4-blk` : push lr 1.5e-4 -> 2.0e-4 at alpha=0.75
#   3. `dreamcur-noanc-blk`      : anchor_seqs=0, replay_seqs=4 -> exact batch-matched [1 live + 3 dreams]
#                                  test of whether live dreams completely replace static t=0 anchors
#   4. `dreamcur-a075-int`       : zero-storage dream-cur at a075 on `interleaved`
#   5. `dreamcur-a075-spc`       : zero-storage dream-cur at a075 on `spaced`
#
# Copy this file to MyDrive/ahlm/jobs.sh (ahlm-src.tar.gz unchanged at 08a413c).
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
WT_CACHE=$DRIVE_ROOT/cache_wt103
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

online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if [ ! -f "runs/$meta/params.bin" ]; then
        mkdir -p "runs/$meta" && cp "$DRIVE_RUNS/$meta/summary.json" "$DRIVE_RUNS/$meta/params.bin" "runs/$meta/" \
            || { echo "FAIL $name: meta run $meta not on Drive"; failed="$failed $name"; return 0; }
    fi
    if ! $X online --run "$meta" --out "$name" --fp16 "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|consolidation|dreaming|end of stream|prequential)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Ensure `data/nt-wiki` (WikiText-103) exists
# ==============================================================================
if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki from WikiText-103 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 --train-windows 98304 --val-pairs 128 --schedules blocked,interleaved,spaced || exit 1
fi

M_HMOE=n8-bdet384-hmoe64-wiki
BASE="--method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0"

# Frontier push on blocked (0 B extra storage)
online n9p2-hmoe64-dreamcur-a100-lr15e4-blk $M_HMOE --schedule blocked     $BASE --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4
online n9p2-hmoe64-dreamcur-a075-lr2e4-blk  $M_HMOE --schedule blocked     $BASE --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4

# Pure live-dream regularizer test (ZERO static t=0 anchors: [1 live doc + 3 live dreams]/step)
online n9p2-hmoe64-dreamcur-noanc-blk       $M_HMOE --schedule blocked     $BASE --replay-seqs 4 --anchor-seqs 0                     --distill-alpha 0.75 --lr 1.5e-4

# Full 3-schedule verification at a075 (interleaved & spaced, 0 B extra storage)
online n9p2-hmoe64-dreamcur-a075-int        $M_HMOE --schedule interleaved $BASE --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 1.5e-4
online n9p2-hmoe64-dreamcur-a075-spc        $M_HMOE --schedule spaced      $BASE --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 1.5e-4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
