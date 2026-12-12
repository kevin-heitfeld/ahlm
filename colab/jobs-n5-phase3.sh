#!/bin/sh
# N5 Phase 3 — Anchored Full-Model Consolidation (`scope=all`), Low-Pullback Anchors, Additive Release & Clean `gen-cur` (Gate G7)
# Builds on Phase 2 findings:
#   - Phase 2 proved functional θ_0 anchoring eliminates drift (`ctxD +0.004`, `sdrf -0.002`, `Π +0.002`)
#     and lifts short-lag retention (`η(1) 0.95-0.99`, `η(τ) 0.85-0.93`).
#   - World-63 diagnostic showed `slow(w63) = 0.12-0.21` right after consolidation, but `slow(0..62)` dropped to `0.01-0.04`
#     due to (1) 1-layer `scope=upper` capacity ceiling, (2) `anc=2@1.0` pulling non-replayed worlds back toward θ_0,
#     and (3) premature `selective(0.0)` release (`kp=0.87^68`) wiping FastMem faster than slow weights absorbed it.
#   - Phase 3 unlocks `scope=all` (all 4 layers) with `--anchor-seqs 1 --anchor-weight 0.25` (pure-KL anchor),
#     optional `--lower-anchor-wd`, non-destructive `release=none` / gentle `selective(0.5)`, denser `32x256` replay,
#     and clean body-only `gen-cur` (hard CE only on current real doc, 0 stored raw docs).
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
ANC="--anchor-seqs 1 --anchor-weight 0.25 --anchor-wd 0.01 --replay-no-sep"

# ==============================================================================
# Part A: Tuning Stream (`ws-doclex-s0-tune`, blocked) — Full Scope, Anchor Weight, Release, Density, Clean gen-cur
# ==============================================================================
# A1. Unlocking all 4 layers (scope=all) vs 1-layer (scope=upper), with non-destructive release=none
online n5p3-tune-all-lr1e4-none  $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 8 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 1e-4 --release-mode none
online n5p3-tune-all-lr3e4-none  $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 8 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --release-mode none
online n5p3-tune-all-lr3e4-lwd02 $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 8 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --lower-anchor-wd 0.2 --release-mode none
online n5p3-tune-all-lr3e4-sel05 $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 8 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --release-mode selective --release-decay 0.5
online n5p3-tune-all-lr3e4-s32   $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 8 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --release-mode none
online n5p3-tune-up-lr3e4-none   $M_FM64 $TUNE --method consolidate --consolidate-scope upper --consolidate-every 8 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --release-mode none

# A2. Denser old-world self-replay (32x256, 2x worlds/cycle at same FLOPs) & clean body-only gen-cur
online n5p3-tune-all-32x256      $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 8 --consolidate-steps 32 --replay-seqs 32 --replay-recent 4 --replay-len 256 $ANC --lr 3e-4 --release-mode none
online n5p3-tune-all-gencur-e8   $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 8 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none
online n5p3-tune-all-gencur-e4   $M_FM64 $TUNE --method consolidate --consolidate-scope all   --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none
online n5p3-tune-up-gencur-e4    $M_FM64 $TUNE --method consolidate --consolidate-scope upper --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none

# ==============================================================================
# Part B: Held-Out Evaluation (`ws-doclex-s0` & `ws-doclex-s12`)
# ==============================================================================
online n5p3-s0-fm64-base-blk      $M_FM64    --schedule blocked     --method fastmem
online n5p3-s0-c64-all-gen-blk    $M_FM64    --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 8 --consolidate-steps 32 --replay-seqs 32 --replay-recent 4 --replay-len 256 $ANC --lr 3e-4 --release-mode none
online n5p3-s0-c64-all-gencur-blk $M_FM64    --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none
online n5p3-s0-c64-all-gencur-int $M_FM64    --schedule interleaved --method consolidate --consolidate-scope all --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none
online n5p3-s0-c16-all-gencur-blk $M_FM16    --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC --lr 3e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none
online n5p3-s12-bdet128-all-blk   $M_BDET128 --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 8 --consolidate-steps 24 --replay-seqs 16 --replay-recent 4 --replay-len 256 $ANC --lr 3e-4 --lower-anchor-wd 0.2 --release-mode none

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
