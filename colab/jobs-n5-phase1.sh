#!/bin/sh
# N5 Phase 1 — Complementary Learning Systems Consolidation (Gate G7)
# 1. Matched B2 experience-replay baselines at S = 16 / 64 / 128 KiB on ws-doclex-s0 (blocked & interleaved).
# 2. N5 consolidation mechanism & release ablations on the separate tuning stream ws-doclex-s0-tune (blocked):
#    - pure generative replay (`gen` vs `gen --replay-no-sep` vs `gen-cur`)
#    - scope (`upper` vs `all`), LR (`1e-5`, `3e-5`, `1e-4`, `3e-4`), anchor L2 (`0.01`, `0.05`)
#    - soft KL distillation (`alpha=0`) vs KL+CE (`0.25`) vs hard CE (`1.0`)
#    - FastMem release (`none`, `uniform 0.5`, `uniform 0.0` full wipe, `selective 0.0`, `min-docs 2`)
# 3. Held-out ws-doclex-s0 (16 KiB & 64 KiB Flat) and ws-doclex-s12 (128 KiB B-det 2/3/2) checks.
#
# Upload ahlm-src.tar.gz and copy this file to MyDrive/ahlm/jobs.sh.
# Meta checkpoints are fetched automatically from MyDrive/ahlm/runs/ or MyDrive/ahlm/archive/runs/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE=$DRIVE_ROOT/archive/runs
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
    [ -f "runs/$meta/params.bin" ] && return 0
    for src in "$DRIVE_RUNS/$meta" "$DRIVE_ARCHIVE/$meta"; do
        if [ -f "$src/params.bin" ] && [ -f "$src/summary.json" ]; then
            mkdir -p "runs/$meta" && cp "$src/summary.json" "$src/params.bin" "runs/$meta/" && return 0
        fi
    done
    return 1
}

online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then
        echo "FAIL $name: meta run $meta not found in $DRIVE_RUNS or $DRIVE_ARCHIVE"
        failed="$failed $name"
        return 0
    fi
    if ! $X online --run "$meta" --out "$name" "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|consolidation|end of stream)' "runs/$name.log" | tr '\n' ' ')"
}

# Generate deterministic tuning stream (data-seed 2) and s12 stream on the fly if absent (~10-20s total)
if [ ! -f data/ws-doclex-s0-tune/summary.json ]; then
    echo "generating data/ws-doclex-s0-tune $(date +%H:%M:%S)"
    $X wsgen --preset doclex --shared 0 --data-seed 2 --train-docs 8 --val-docs 8 --test-docs 8 --schedule blocked,interleaved --out data/ws-doclex-s0-tune || exit 1
fi
if [ ! -f data/ws-doclex-s12/summary.json ]; then
    echo "generating data/ws-doclex-s12 $(date +%H:%M:%S)"
    $X wsgen --preset doclex --shared 0.25 --train-docs 8 --val-docs 8 --test-docs 8 --schedule blocked,interleaved,spaced --out data/ws-doclex-s12 || exit 1
fi

M_B0=ws0-l1-36k
M_FM16=ws0-fm-flat-wu-dv8-i8-16k
M_FM64=ws0-fm-flat-wu-dv8-i8-64k
M_BDET128=ws12-fm-bdet2-wu-dv16-i8-128k

# ==============================================================================
# Part A: Matched B2 Experience Replay baselines on ws-doclex-s0 (Gate G7 ref)
# ==============================================================================
online n5-b2-16k-blk    $M_B0 --schedule blocked     --method replay --replay-docs 8  --replay-batch 1 --lr 1e-4 --steps-per-doc 1
online n5-b2-64k-blk    $M_B0 --schedule blocked     --method replay --replay-docs 32 --replay-batch 1 --lr 1e-4 --steps-per-doc 1
online n5-b2-64k-4x-blk $M_B0 --schedule blocked     --method replay --replay-docs 32 --replay-batch 1 --lr 1e-4 --steps-per-doc 4
online n5-b2-128k-blk   $M_B0 --schedule blocked     --method replay --replay-docs 64 --replay-batch 1 --lr 1e-4 --steps-per-doc 1
online n5-b2-64k-int    $M_B0 --schedule interleaved --method replay --replay-docs 32 --replay-batch 1 --lr 1e-4 --steps-per-doc 1

# ==============================================================================
# Part B: N5 Consolidation tuning & mechanism ablation on ws-doclex-s0-tune (blocked)
# ==============================================================================
TUNE="--data data/ws-doclex-s0-tune --schedule blocked"
CON_BASE="--method consolidate --consolidate-every 8 --consolidate-steps 8 --replay-seqs 8 --replay-len 512"

# Pure FastMem reference on tuning stream
online n5-tune-fm64-base $M_FM64 $TUNE --method fastmem

# B1. Scope, LR, and anchor sweep (pure generative replay, body-only --replay-no-sep, release=none)
online n5-tune-c64-up-lr3e5   $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 3e-5 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode none
online n5-tune-c64-up-lr1e4   $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode none
online n5-tune-c64-up-lr3e4   $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 3e-4 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode none
online n5-tune-c64-all-lr1e5  $M_FM64 $TUNE $CON_BASE --consolidate-scope all   --lr 1e-5 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode none
online n5-tune-c64-all-lr3e5  $M_FM64 $TUNE $CON_BASE --consolidate-scope all   --lr 3e-5 --anchor-wd 0.05 --distill-alpha 0.0 --replay-no-sep --release-mode none

# B2. Replay source & distillation objective ablations
online n5-tune-c64-up-rawgen  $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0 --release-mode none
online n5-tune-c64-up-gencur  $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.25 --replay-mode gen-cur --replay-no-sep --release-mode none
online n5-tune-c64-up-ce      $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 1.0 --replay-no-sep --release-mode none

# B3. FastMem Release ablations (Section 5.3 step 3: uniform decay, full wipe, selective per-bank, min-docs=2)
online n5-tune-c64-rel-uni05  $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode uniform   --release-decay 0.5
online n5-tune-c64-rel-uni00  $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode uniform   --release-decay 0.0
online n5-tune-c64-rel-sel00  $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode selective --release-decay 0.0
online n5-tune-c64-rel-sel02m $M_FM64 $TUNE $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode selective --release-decay 0.2 --consolidate-min-docs 2

# ==============================================================================
# Part C: Held-out ws-doclex-s0 (16 KiB & 64 KiB Flat) + ws-doclex-s12 (B-det 128 KiB)
# ==============================================================================
online n5-s0-c16-up-blk       $M_FM16    --schedule blocked     $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0  --replay-no-sep --release-mode selective --release-decay 0.0
online n5-s0-c16-gencur-blk   $M_FM16    --schedule blocked     $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.25 --replay-mode gen-cur --replay-no-sep --release-mode selective --release-decay 0.0
online n5-s0-c64-up-blk       $M_FM64    --schedule blocked     $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0  --replay-no-sep --release-mode selective --release-decay 0.0
online n5-s0-c64-gencur-blk   $M_FM64    --schedule blocked     $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.25 --replay-mode gen-cur --replay-no-sep --release-mode selective --release-decay 0.0
online n5-s0-c64-up-int       $M_FM64    --schedule interleaved $CON_BASE --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0  --replay-no-sep --release-mode selective --release-decay 0.0
online n5-s12-bdet128-up-blk  $M_BDET128 --schedule blocked     --method consolidate --consolidate-every 8 --consolidate-steps 8 --replay-seqs 4 --replay-len 256 --consolidate-scope upper --lr 1e-4 --anchor-wd 0.01 --distill-alpha 0.0 --replay-no-sep --release-mode selective --release-decay 0.0

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
