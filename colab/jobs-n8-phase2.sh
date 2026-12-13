#!/bin/sh
# N8 Phase 2 — Hybrid Topic+Local 64-Expert `SlowMoE` (`n8-bdet384-hmoe64-wiki`) Confirmation Suite
# Zero retraining, zero code changes: runs directly on existing `n8-bdet384-hmoe64-wiki` (81.5M) from Drive.
#
# Runs (6 total, ~60 min on L4):
#   1-2. `0`-FLOP `FastMem` controls on `interleaved` and `spaced` (~3 min each)
#   3.   `a100-anc6-blk`: `alpha=1.00, lr=1e-4, anc=2@6.0` — crush Phase 1's `+0.0024` slow drift to <= 0
#        while keeping `slowEnd >= +0.10` and `early > late`
#   4.   `a075-lr15e4-blk`: `alpha=0.75, lr=1.5e-4, anc=2@4.0` — sweet spot between `a050` and `a100`
#   5-6. `a050-lr2e4` on `interleaved` and `spaced` — full 3-schedule verification of `hmoe64` consolidation
#
# Copy this file to MyDrive/ahlm/jobs.sh (ahlm-src.tar.gz unchanged at 6cb2d53).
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
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|consolidation|end of stream|prequential)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Ensure `data/nt-wiki` (WikiText-103) exists
# ==============================================================================
if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki from WikiText-103 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 --train-windows 98304 --val-pairs 128 --schedules blocked,interleaved,spaced || exit 1
fi

M_HMOE=n8-bdet384-hmoe64-wiki
CON_BASE="--method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-seqs 8 --replay-recent 2 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none"

# 0-FLOP FastMem baselines for interleaved & spaced
online n8p2-hmoe64-fm-int           $M_HMOE --schedule interleaved --method fastmem
online n8p2-hmoe64-fm-spc           $M_HMOE --schedule spaced      --method fastmem

# Zero-drift high-recall tuning on blocked
online n8p2-hmoe64-a100-anc6-blk    $M_HMOE --schedule blocked     $CON_BASE --distill-alpha 1.00 --anchor-seqs 2 --anchor-weight 6.0 --lr 1e-4
online n8p2-hmoe64-a075-lr15e4-blk  $M_HMOE --schedule blocked     $CON_BASE --distill-alpha 0.75 --anchor-seqs 2 --anchor-weight 4.0 --lr 1.5e-4

# Full 3-schedule verification (`interleaved` & `spaced`)
online n8p2-hmoe64-a050-lr2e4-int   $M_HMOE --schedule interleaved $CON_BASE --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 2e-4
online n8p2-hmoe64-a050-lr2e4-spc   $M_HMOE --schedule spaced      $CON_BASE --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 2e-4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
