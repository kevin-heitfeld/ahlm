#!/bin/sh
# N7 Phase 3 — Breaking the Teacher Ceiling inside Frozen-Backbone `SlowMoE` (`--consolidate-scope main-moe`)
# Zero retraining: runs directly on existing Phase 1/2 checkpoints from Drive:
#   - `n7p2-bdet384-moe32-wiki` (42.0M B-det 2/6/2 d=384 + SlowMoE 32x2x192)
#   - `n7-bdet384-wiki`         (18.3M dense B-det 2/6/2 d=384, apples-to-apples control)
#   - `n7p2-bdet384-moe32-s0`   (37.3M B-det 2/6/2 d=384 + SlowMoE on ws-doclex-s0)
#
# Tests supervised live-doc CE (`--distill-alpha 0.25 / 0.50 / 1.00`) on slot 0 of `gen-cur`
# (pure soft KL on cue-replayed old articles + strong θ_0 functional anchors `2@2.0..4.0`)
# strictly inside the 2 routed `SlowMoE` experts (`main-moe`), leaving 100% of the shared dense
# backbone, attention, FastMem, decoder, and MoE routers frozen.
#
# Copy this file to MyDrive/ahlm/jobs.sh (ahlm-src.tar.gz unchanged from Phase 2).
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
# Step 0: Ensure `data/nt-wiki` (WikiText-103) and `data/ws-doclex-s0` exist
# ==============================================================================
if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki from WikiText-103 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 --train-windows 98304 --val-pairs 128 --schedules blocked,interleaved,spaced || exit 1
fi
if [ ! -f data/ws-doclex-s0/summary.json ]; then
    echo "ERROR: data/ws-doclex-s0 missing (expected data-ws-doclex-s0.tar.gz in $DRIVE_ROOT)"
    exit 1
fi

M_WIKI_MOE=n7p2-bdet384-moe32-wiki
M_WIKI_DENSE=n7-bdet384-wiki
M_S0_MOE=n7p2-bdet384-moe32-s0

# ==============================================================================
# Part A: Supervised Live-Doc + Cue Self-Replay + θ_0 Anchor inside Sparse `main-moe` (`nt-wiki`)
# ==============================================================================
MOE_SUP="--method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none"

online n7p3-moe-wiki-a025-lr5e5-blk     $M_WIKI_MOE   --schedule blocked     $MOE_SUP --distill-alpha 0.25 --anchor-seqs 2 --anchor-weight 2.0 --lr 5e-5
online n7p3-moe-wiki-a050-lr5e5-blk     $M_WIKI_MOE   --schedule blocked     $MOE_SUP --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 5e-5
online n7p3-moe-wiki-a050-lr1e4-blk     $M_WIKI_MOE   --schedule blocked     $MOE_SUP --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 1e-4
online n7p3-moe-wiki-a100-lr5e5-blk     $M_WIKI_MOE   --schedule blocked     $MOE_SUP --distill-alpha 1.00 --anchor-seqs 2 --anchor-weight 4.0 --lr 5e-5
online n7p3-moe-wiki-cur-a050-lr5e5-blk $M_WIKI_MOE   --schedule blocked     --method consolidate --replay-mode cur --consolidate-scope main-moe --consolidate-every 1 --consolidate-steps 4 --replay-len 256 --distill-alpha 0.50 --kl-thresh 0.0 --anchor-seqs 2 --anchor-weight 2.0 --anchor-wd 0.01 --lr 5e-5 --release-mode none
online n7p3-moe-wiki-a050-lr5e5-int     $M_WIKI_MOE   --schedule interleaved $MOE_SUP --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 5e-5

# ==============================================================================
# Part B: Apples-to-Apples Dense `main-ffn` Control (`nt-wiki`) + Synthetic `ws-doclex-s0` Check
# ==============================================================================
online n7p3-dense-wiki-a050-lr5e5-blk   $M_WIKI_DENSE --schedule blocked     --method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope main-ffn --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 192 --distill-alpha 0.50 --kl-thresh 0.0 --anchor-seqs 2 --anchor-weight 2.0 --anchor-wd 0.01 --lr 5e-5 --release-mode none
online n7p3-moe-s0-a050-lr2e4-blk       $M_S0_MOE     --schedule blocked     --method consolidate --replay-mode gen-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 192 --distill-alpha 0.50 --kl-thresh 0.0 --anchor-seqs 2 --anchor-weight 2.0 --anchor-wd 0.01 --replay-no-sep --lr 2e-4 --release-mode none

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
