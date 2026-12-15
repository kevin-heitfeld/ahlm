#!/bin/sh
# N13 Phase 1 — Decoupled Post-AdamW Anchor Decay (`anchor_decay`) Zero-Retraining Verification Suite
#
# Motivation from N12:
#   In N5-N12, `--anchor-wd 0.01` called `anchor_grad` (`g += 0.01 * (p - p0)`) BEFORE AdamW. On any idle
#   SlowMoE expert (`96.9-98.4%` of experts per step, `data_grad == 0`), AdamW normalized `0.01 * Delta` by
#   `sqrt(v) ~ 0.01 * |Delta|` into `sign(Delta) = +/- 1`, erasing learned expert weights at FULL learning
#   rate `-lr` per step (`100%` erased in ~15 steps!). That directly explained why `eta(tau) = 0.645-0.688`
#   collapsed 90-97% by stream end on `nt-enwiki`.
#   Replacing coupled `anchor_grad` with decoupled post-AdamW `anchor_decay` (`p -= lr * lambda * (p - p0)`
#   with in-place FP16 shadow sync) preserves `99.1%` of idle expert weights over 6,240 steps instead of `0%`.
#
# Structure (12 zero-retraining online runs across 3 existing checkpoints, 0 B extra storage):
#   Part A (5 runs on `n10p2-bdet384-hmoe64-68k`, WikiText-103 `w64` & `w256`):
#     - `w64`: `a100-dec-blk`
#     - `w256`: `a100-dec-blk`, `a100-cs3-dec-blk`, `a100-cs3-dec-int`, `a100-rel95-dec-blk`
#   Part B (2 runs on `n11-bdet384-hmoe64-enwiki-96k`, authentic `nt-enwiki` `w64` & `w256`):
#     - `w64` & `w256`: `cs3-dec-blk` (`anc=2@2.0`, decoupled `anchor_wd=0.01`)
#   Part C (5 runs on `n12-bdet384-hmoe128-enwiki-96k`, `128` experts, authentic `nt-enwiki` `w64` & `w256`):
#     - `w64`: `cs3-dec-blk` (`anc=2@2.0`, decoupled `0.01`), `cs3-wd0-blk` (`anc=2@4.0`, `anchor_wd=0.0`)
#     - `w256`: `cs3-dec-blk` (`anc=2@2.0`), `cs3-anc4-dec-blk` (`anc=2@4.0`), `cs3-dec-int` (`interleaved`)
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
WT_CACHE=$DRIVE_ROOT/cache_wt103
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

# ==============================================================================
# Step 0a: Stream-only WikiText-103 (`nt-wiki` 64w & `nt-wiki-long` 256w)
# ==============================================================================
if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki (stream-only, 64 worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 \
        --stream-only --worlds 64 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --schedules blocked,interleaved,spaced || exit 1
fi

if [ ! -f data/nt-wiki-long/summary.json ]; then
    echo "building data/nt-wiki-long (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki-long --cache-dir "$WT_CACHE" --data-seed 1 \
        --stream-only --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part A: Decoupled `anchor_decay` on `n10p2-bdet384-hmoe64-68k` (WikiText-103)
# ==============================================================================
M_N10P2=n10p2-bdet384-hmoe64-68k
BASE_WT64="--data data/nt-wiki --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4"
BASE_WT256="--data data/nt-wiki-long --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4"

online n13-p2-w64-a100-dec-blk        $M_N10P2 $BASE_WT64  --cur-slices 1 --release-mode none
online n13-p2-w256-a100-dec-blk       $M_N10P2 $BASE_WT256 --schedule blocked     --cur-slices 1 --release-mode none
online n13-p2-w256-a100-cs3-dec-blk   $M_N10P2 $BASE_WT256 --schedule blocked     --cur-slices 3 --release-mode none
online n13-p2-w256-a100-cs3-dec-int   $M_N10P2 $BASE_WT256 --schedule interleaved --cur-slices 3 --release-mode none
online n13-p2-w256-a100-rel95-dec-blk $M_N10P2 $BASE_WT256 --schedule blocked     --cur-slices 1 --release-mode uniform --release-decay 0.95

# ==============================================================================
# Step 0b: Stream-only Authentic English Wikipedia (`nt-enwiki` 256w & `nt-enwiki-w64` 64w)
# ==============================================================================
if [ ! -f data/nt-enwiki/summary.json ]; then
    echo "building data/nt-enwiki (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

if [ ! -f data/nt-enwiki-w64/summary.json ]; then
    echo "building data/nt-enwiki-w64 (stream-only, 64 worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-w64 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 64 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part B: Decoupled `anchor_decay` on `n11-bdet384-hmoe64-enwiki-96k` (`64` experts)
# ==============================================================================
M_N11=n11-bdet384-hmoe64-enwiki-96k
online n13-enwiki64-w64-cs3-dec-blk  $M_N11 --data data/nt-enwiki-w64 --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 2.0 --distill-alpha 1.00 --lr 1.5e-4 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0
online n13-enwiki64-w256-cs3-dec-blk $M_N11 --data data/nt-enwiki     --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 2.0 --distill-alpha 1.00 --lr 1.5e-4 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0

# ==============================================================================
# Part C: Decoupled `anchor_decay` & `anchor_wd=0` on `n12-bdet384-hmoe128-enwiki-96k` (`128` experts)
# ==============================================================================
M_N12=n12-bdet384-hmoe128-enwiki-96k
BASE_N13_W64="--data data/nt-enwiki-w64 --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --kl-thresh 0.0 --release-mode none --dream-cfg 0.0 --distill-alpha 1.00 --lr 1.5e-4"
BASE_N13_W256="--data data/nt-enwiki --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0 --distill-alpha 1.00 --lr 1.5e-4"

online n13-enwiki128-w64-cs3-dec-blk      $M_N12 $BASE_N13_W64  --anchor-seqs 2 --anchor-weight 2.0 --anchor-wd 0.01
online n13-enwiki128-w64-cs3-wd0-blk      $M_N12 $BASE_N13_W64  --anchor-seqs 2 --anchor-weight 4.0 --anchor-wd 0.0
online n13-enwiki128-w256-cs3-dec-blk     $M_N12 $BASE_N13_W256 --schedule blocked     --anchor-seqs 2 --anchor-weight 2.0
online n13-enwiki128-w256-cs3-anc4-dec    $M_N12 $BASE_N13_W256 --schedule blocked     --anchor-seqs 2 --anchor-weight 4.0
online n13-enwiki128-w256-cs3-dec-int     $M_N12 $BASE_N13_W256 --schedule interleaved --anchor-seqs 2 --anchor-weight 2.0

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
