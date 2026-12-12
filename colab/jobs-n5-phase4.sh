#!/bin/sh
# N5 Phase 4 — Stabilized Full-Scope CLS (`anc=1@1.0 + lower-anchor-wd`), Current-Doc-Per-Step (`--cur-per-step`),
# and Complete Matched `ws-doclex-s12` Suite (Gate G7)
# Builds on Phase 3 findings:
#   - `n5p3-s12-bdet128-all-blk` (126 KiB B-det, pure gen, scope=all, lower-anchor-wd=0.2, release=none) jumped to:
#     η(τ)=0.313 -> η(end)=0.213, lost=0.32, F=+0.0043, slow=+0.062 (early=+0.079 > late=+0.046!).
#   - `n5p3-s0-c16-all-gencur-blk` (17 KiB Flat, scope=all, gen-cur, release=none) hit:
#     η(end)=0.106 (3.7x B2-16K), slow=+0.075 (early=+0.106 > late=+0.040!), Π=+0.0062.
#   - On 64 KiB Flat `scope=all`, weak `anc=1@0.25` with `lwd=0` drifted layers 0-2, whereas `lwd=0.2` locked drift
#     (`ctxD=+0.015, sdrf=+0.006, Π=-0.007`).
#   - Phase 4 stabilizes 64 KiB & 16 KiB Flat `scope=all` (`anc=1@1.0 + lwd=0.05..0.1 + lr=1e-4..2e-4`), adds
#     `--cur-per-step` (pinning current real doc in slot 0 of every step, 1:2:1 mix with gen replay + anchor, 0 stored raw docs),
#     and adds exact matched `ws-doclex-s12` baselines (`fastmem`, `B0`, `B2-128K-4x`) + `s0` 16 KiB `fastmem`.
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
M_S12_BASE=ws12-l1-36k

TUNE="--data data/ws-doclex-s0-tune --schedule blocked"
ANC1="--anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --replay-no-sep"

# ==============================================================================
# Part A: Stabilized Full-Scope 64 KiB Flat & `--cur-per-step` Tuning (`ws-doclex-s0-tune`, blocked)
# ==============================================================================
online n5p4-tune-all-gencur-w1-lwd01  $M_FM64 $TUNE --method consolidate --consolidate-scope all --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 2e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none
online n5p4-tune-all-gencur-w1-lwd005 $M_FM64 $TUNE --method consolidate --consolidate-scope all --consolidate-every 4 --consolidate-steps 16 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC1 --lower-anchor-wd 0.05 --lr 2e-4 --replay-mode gen-cur --distill-alpha 0.5 --release-mode none
online n5p4-tune-all-cps-e2-lr2e4     $M_FM64 $TUNE --method consolidate --consolidate-scope all --consolidate-every 2 --consolidate-steps 8  --replay-seqs 8  --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 2e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none
online n5p4-tune-all-cps-e2-a1        $M_FM64 $TUNE --method consolidate --consolidate-scope all --consolidate-every 2 --consolidate-steps 8  --replay-seqs 8  --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 2e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 1.0 --release-mode none
online n5p4-tune-all-cps-e1-lr1e4     $M_FM64 $TUNE --method consolidate --consolidate-scope all --consolidate-every 1 --consolidate-steps 4  --replay-seqs 8  --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 1e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none
online n5p4-tune-all-cps-e1-a1        $M_FM64 $TUNE --method consolidate --consolidate-scope all --consolidate-every 1 --consolidate-steps 4  --replay-seqs 8  --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 2e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 1.0 --release-mode none
online n5p4-tune-all-gen-w1-lwd005    $M_FM64 $TUNE --method consolidate --consolidate-scope all --consolidate-every 8 --consolidate-steps 32 --replay-seqs 16 --replay-recent 4 --replay-len 512 $ANC1 --lower-anchor-wd 0.05 --lr 2e-4 --release-mode none

# ==============================================================================
# Part B: Held-Out `ws-doclex-s0` (16 KiB & 64 KiB Flat)
# ==============================================================================
online n5p4-s0-fm16-base-blk      $M_FM16 --schedule blocked     --method fastmem
online n5p4-s0-c16-cps-e2-blk     $M_FM16 --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.05 --lr 2e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none
online n5p4-s0-c64-cps-e2-blk     $M_FM64 --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 2e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none
online n5p4-s0-c64-cps-e1-a1-blk  $M_FM64 --schedule blocked     --method consolidate --consolidate-scope all --consolidate-every 1 --consolidate-steps 4 --replay-seqs 8 --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 2e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 1.0 --release-mode none
online n5p4-s0-c64-cps-e2-int     $M_FM64 --schedule interleaved --method consolidate --consolidate-scope all --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 512 $ANC1 --lower-anchor-wd 0.1  --lr 2e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none

# ==============================================================================
# Part C: Complete Matched `ws-doclex-s12` Suite (FastMem, B0, B2-128K-4x, N5 B-det 128 KiB)
# ==============================================================================
online n5p4-s12-bdet128-fm-base-blk $M_BDET128  --schedule blocked --method fastmem
online n5p4-s12-bdet128-cps-e4-blk  $M_BDET128  --schedule blocked --method consolidate --consolidate-scope all --consolidate-every 4 --consolidate-steps 12 --replay-seqs 8 --replay-recent 2 --replay-len 256 --anchor-seqs 1 --anchor-weight 0.5 --anchor-wd 0.01 --lower-anchor-wd 0.2 --replay-no-sep --lr 3e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none
online n5p4-s12-b0-blk              $M_S12_BASE --schedule blocked --method ogd --train-context mixed --lr 1e-4 --steps-per-doc 4
online n5p4-s12-b2-128k-4x-blk      $M_S12_BASE --schedule blocked --method replay --replay-docs 64 --replay-batch 1 --lr 1e-4 --steps-per-doc 4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
