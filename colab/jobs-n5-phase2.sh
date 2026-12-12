#!/bin/sh
# N5 Phase 2 — Functional θ_0 Anchor Distillation, Step/LR Scaling, and Stratified Self-Replay (Gate G7)
# Builds on Phase 1 findings:
#   - Phase 1 proved pure generative replay moves world knowledge into slow weights (`slowEnd = +0.032` at 49T FLOPs,
#     0 raw docs) and releasing M lifts η(1) to 0.885 and η(τ) to 0.755, but `kl` only dropped 12% (0.0166->0.0147)
#     and raising LR drifted Δnever/Δctx (+0.045..+0.124).
#   - Phase 2 adds `--anchor-seqs A` (immutable θ_0 body + header/ctx anchor sequences mixed into every gradient step,
#     0 raw stream data, 0 stored bytes) to pin Δnever/Δctx near 0, unlocking `steps=16..32`, `lr=3e-4..1e-3` (matching
#     B2/B0 compute), and denser old-world self-replay (`--replay-seqs 16 --replay-recent 4`).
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

# Generate deterministic tuning stream (data-seed 2) and s12 stream on the fly if absent
if [ ! -f data/ws-doclex-s0-tune/summary.json ]; then
    echo "generating data/ws-doclex-s0-tune $(date +%H:%M:%S)"
    $X wsgen --preset doclex --shared 0 --data-seed 2 --train-docs 8 --val-docs 8 --test-docs 8 --schedule blocked,interleaved --out data/ws-doclex-s0-tune || exit 1
fi
if [ ! -f data/ws-doclex-s12/summary.json ]; then
    echo "generating data/ws-doclex-s12 $(date +%H:%M:%S)"
    $X wsgen --preset doclex --shared 0.25 --train-docs 8 --val-docs 8 --test-docs 8 --schedule blocked,interleaved,spaced --out data/ws-doclex-s12 || exit 1
fi

M_FM16=ws0-fm-flat-wu-dv8-i8-16k
M_FM64=ws0-fm-flat-wu-dv8-i8-64k
M_BDET128=ws12-fm-bdet2-wu-dv16-i8-128k

TUNE="--data data/ws-doclex-s0-tune --schedule blocked"
CORE="--method consolidate --consolidate-every 8 --replay-len 512 --replay-no-sep"

# ==============================================================================
# Part A: Functional θ_0 Anchor, LR/Step Scaling, Self-Replay & Release on ws-doclex-s0-tune (blocked)
# ==============================================================================
# A1. Anchor ratio (1 vs 2) & step/LR scaling on upper scope (selective release)
online n5p2-tune-anc1-lr3e4-s16 $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 1 --consolidate-steps 16 --replay-seqs 12 --replay-recent 3 --lr 3e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0
online n5p2-tune-anc2-lr3e4-s16 $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 16 --replay-seqs 12 --replay-recent 3 --lr 3e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0
online n5p2-tune-anc2-lr3e4-s32 $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0
online n5p2-tune-anc2-lr5e4-s32 $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 5e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0
online n5p2-tune-anc2-lr1e3-s32 $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 1e-3 --anchor-wd 0.01 --release-mode selective --release-decay 0.0

# A2. Lower-noise generation (temp 0.8), release modes (uni05 / uni00 full wipe), gen-cur, and anchored full-scope (all)
online n5p2-tune-anc2-t08-s32   $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --replay-temp 0.8 --release-mode selective --release-decay 0.0
online n5p2-tune-anc2-uni05-s32 $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --release-mode uniform   --release-decay 0.5
online n5p2-tune-anc2-uni00-s32 $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --release-mode uniform   --release-decay 0.0
online n5p2-tune-anc2-gencur    $M_FM64 $TUNE $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --replay-mode gen-cur --distill-alpha 0.25 --release-mode selective --release-decay 0.0
online n5p2-tune-anc2-all-lr3e5 $M_FM64 $TUNE $CORE --consolidate-scope all   --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-5 --anchor-wd 1.0  --release-mode selective --release-decay 0.0

# ==============================================================================
# Part B: Held-out ws-doclex-s0 (16 KiB & 64 KiB Flat) + ws-doclex-s12 (B-det 128 KiB)
# ==============================================================================
online n5p2-s0-c64-anc2-s32-blk    $M_FM64    --schedule blocked     $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0
online n5p2-s0-c64-anc2-gencur-blk $M_FM64    --schedule blocked     $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --replay-mode gen-cur --distill-alpha 0.25 --release-mode selective --release-decay 0.0
online n5p2-s0-c16-anc2-s32-blk    $M_FM16    --schedule blocked     $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0
online n5p2-s0-c64-anc2-s32-int    $M_FM64    --schedule interleaved $CORE --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --lr 3e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0
online n5p2-s12-bdet128-anc2-blk   $M_BDET128 --schedule blocked     --method consolidate --consolidate-every 8 --replay-len 256 --replay-no-sep --consolidate-scope upper --anchor-seqs 2 --consolidate-steps 24 --replay-seqs 8 --replay-recent 2 --lr 3e-4 --anchor-wd 0.01 --release-mode selective --release-decay 0.0

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
