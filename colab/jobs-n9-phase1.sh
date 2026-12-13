#!/bin/sh
# N9 Phase 1 — True Generative / Dream Consolidation on Natural English (WikiText-103 `nt-wiki`)
# Zero retraining: runs directly on existing `n8-bdet384-hmoe64-wiki` (81.5M Hybrid Topic+Local SlowMoE 64x2x256).
# Direct head-to-head against N8 Phase 2's 48 B cue champion `n8p2-hmoe64-a075-lr15e4-blk`
# (slowEnd = +0.114, early +0.129 > late +0.096, ctxD = +0.0004, net raw M=0 = -0.0008 BPB, 129.4 KiB).
#
# 8-run ladder (~90 min total on L4):
#   1. `cur-only`        : live-doc only control (0 dreams, 0 cues, 124.5 KiB)
#   2. `tag8-cfg0`       : tag-only (8 B IDs, 0 B text), standard sampling (gamma=0)
#   3. `tag8-cfg15`      : tag-only (8 B IDs, 0 B text), contrastive PMI dreaming (gamma=1.5, ref=init)
#   4. `dreamcur-cfg0`   : ZERO stored cues & ZERO stored tags (124.5 KiB), unconditional BOS dreaming (gamma=0)
#   5. `dreamcur-slow15` : ZERO extra bytes, hippocampal contrastive BOS dreaming (f(theta,M) vs f(theta,0), gamma=1.5)
#   6. `dreamcur-init15` : ZERO extra bytes, unified hipp+neo contrastive BOS dreaming (f(theta,M) vs f(theta_0,0), gamma=1.5)
#   7. `dreamcur-mix15`  : ZERO extra bytes, biphasic NREM+REM sleep (4 hipp + 3 neo BOS dreams, gamma=1.5)
#   8. `puredream-mix15` : ZERO extra bytes + ZERO live-doc supervised steps (alpha=0 pure soft KL, 8 biphasic BOS dreams)
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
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
BASE="--schedule blocked --method consolidate --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-seqs 8 --replay-recent 2 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --anchor-seqs 2 --anchor-weight 4.0 --lr 1.5e-4"

# Rung 0 control: live-doc only (0 dreams, 0 cues, 124.5 KiB)
online n9-hmoe64-cur-only-blk         $M_HMOE $BASE --replay-mode cur       --distill-alpha 0.75

# Rung 1: tag-only (8 B IDs, 0 B document text stored)
online n9-hmoe64-tag8-cfg0-blk        $M_HMOE $BASE --replay-mode gen-cur   --cur-per-step --cue-bytes 8 --distill-alpha 0.75 --dream-cfg 0.0
online n9-hmoe64-tag8-cfg15-blk       $M_HMOE $BASE --replay-mode gen-cur   --cur-per-step --cue-bytes 8 --distill-alpha 0.75 --dream-cfg 1.5 --dream-ref init

# Rung 2: TRUE ZERO-STORAGE DREAMING (0 B text cues, 0 B tag IDs -> stored_bytes == 124.5 KiB FastMem ONLY!)
online n9-hmoe64-dreamcur-cfg0-blk    $M_HMOE $BASE --replay-mode dream-cur --cur-per-step --distill-alpha 0.75 --dream-cfg 0.0
online n9-hmoe64-dreamcur-slow15-blk  $M_HMOE $BASE --replay-mode dream-cur --cur-per-step --distill-alpha 0.75 --dream-cfg 1.5 --dream-ref slow
online n9-hmoe64-dreamcur-init15-blk  $M_HMOE $BASE --replay-mode dream-cur --cur-per-step --distill-alpha 0.75 --dream-cfg 1.5 --dream-ref init
online n9-hmoe64-dreamcur-mix15-blk   $M_HMOE $BASE --replay-mode dream-cur --cur-per-step --distill-alpha 0.75 --dream-cfg 1.5 --dream-ref mix

# Rung 3: 100% pure sleep (0 B extra storage + 0 live-doc steps; pure soft KL on 8 biphasic BOS dreams)
online n9-hmoe64-puredream-mix15-blk  $M_HMOE $BASE --replay-mode dream     --distill-alpha 0.00 --dream-cfg 1.5 --dream-ref mix

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
