#!/bin/sh
# N5 Phase 5 — Decisive Gate G7 Verification Pack:
#   - Stabilized 16 KiB & 64 KiB Flat consolidation (`lr=1e-4 / 1.5e-4`, `lwd=0.05 / 0.1`, spike-free)
#   - Pure-gen 16 KiB Flat ablation (0 real docs in distillation) + interleaved 16 KiB check
#   - Exact FLOP- & budget-matched B2-16K-2x (3 meta seeds, 198 T) + B2-16K-4x (395 T) + B2-16K-2x interleaved
#   - B1 slow-weight capacity ceiling (100% buffer, 4x4=16 docs/step, ~790 T FLOPs, interleaved)
#
# Upload ahlm-src.tar.gz and copy this file to MyDrive/ahlm/jobs.sh.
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

# Generate deterministic tuning stream (data-seed 2) if absent
if [ ! -f data/ws-doclex-s0-tune/summary.json ]; then
    echo "generating data/ws-doclex-s0-tune $(date +%H:%M:%S)"
    $X wsgen --preset doclex --shared 0 --data-seed 2 --train-docs 8 --val-docs 8 --test-docs 8 --schedule blocked,interleaved --out data/ws-doclex-s0-tune || exit 1
fi

M_FM16=ws0-fm-flat-wu-dv8-i8-16k
M_FM64=ws0-fm-flat-wu-dv8-i8-64k
M_BASE1=ws0-l1-36k
M_BASE2=ws0-l1-36k-s2
M_BASE3=ws0-l1-36k-s3

TUNE="--data data/ws-doclex-s0-tune --schedule blocked"
ANC1="--anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --replay-no-sep"
CPS="--method consolidate --consolidate-scope all --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 512 $ANC1 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none"

# ==============================================================================
# Part A: Stabilized 16 KiB & 64 KiB Flat Consolidation (Tuning + Held-Out `ws-doclex-s0`)
# ==============================================================================
online n5p5-tune-c16-cps-lr1e4        $M_FM16 $TUNE $CPS --lower-anchor-wd 0.05 --lr 1e-4
online n5p5-tune-c16-cps-lr15e4-lwd01 $M_FM16 $TUNE $CPS --lower-anchor-wd 0.1  --lr 1.5e-4
online n5p5-s0-c16-cps-lr1e4-blk      $M_FM16 --schedule blocked     $CPS --lower-anchor-wd 0.05 --lr 1e-4
online n5p5-s0-c16-cps-lr1e4-s2-blk   $M_FM16 --schedule blocked     $CPS --lower-anchor-wd 0.05 --lr 1e-4 --seed 2
online n5p5-s0-c16-cps-lr15e4-lwd01-blk $M_FM16 --schedule blocked   $CPS --lower-anchor-wd 0.1  --lr 1.5e-4
online n5p5-s0-c16-gen-lr1e4-blk      $M_FM16 --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC1 --lower-anchor-wd 0.05 --lr 1e-4 --release-mode none
online n5p5-s0-c16-cps-lr1e4-int      $M_FM16 --schedule interleaved $CPS --lower-anchor-wd 0.05 --lr 1e-4
online n5p5-s0-c64-cps-lr1e4-blk      $M_FM64 --schedule blocked     $CPS --lower-anchor-wd 0.05 --lr 1e-4

# ==============================================================================
# Part B: Exact FLOP-Matched B2-16K (3 seeds + 4x + int) & B1 Slow-Weight Ceiling
# ==============================================================================
online n5p5-s0-b2-16k-2x-blk    $M_BASE1 --schedule blocked     --method replay --replay-docs 8   --replay-batch 1 --lr 1e-4 --steps-per-doc 2
online n5p5-s0-b2-16k-2x-s2-blk $M_BASE2 --schedule blocked     --method replay --replay-docs 8   --replay-batch 1 --lr 1e-4 --steps-per-doc 2
online n5p5-s0-b2-16k-2x-s3-blk $M_BASE3 --schedule blocked     --method replay --replay-docs 8   --replay-batch 1 --lr 1e-4 --steps-per-doc 2
online n5p5-s0-b2-16k-4x-blk    $M_BASE1 --schedule blocked     --method replay --replay-docs 8   --replay-batch 1 --lr 1e-4 --steps-per-doc 4
online n5p5-s0-b2-16k-2x-int    $M_BASE1 --schedule interleaved --method replay --replay-docs 8   --replay-batch 1 --lr 1e-4 --steps-per-doc 2
online n5p5-s0-b1-ceil-int      $M_BASE1 --schedule interleaved --method replay --replay-docs 544 --replay-batch 3 --lr 3e-4 --steps-per-doc 4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
