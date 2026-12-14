#!/bin/sh
# N11 Phase 1 — True Two-Timescale Handoff (`a100 + release`) + 256-World Interleaved Test
#               + 1-Epoch Authentic English Wikipedia Scaling (`nt-enwiki`, 265k Unique Articles)
#
# Motivation from N10:
#   1. On `256` Wikipedia articles (`2,080` docs), `dream-a100` held completely flat retention across
#      the oldest 192 articles (`Q1..Q3 = +0.099 / +0.093 / +0.099`, 7.6x FastMem on Q1, `sDrf = +0.0002`),
#      while `rel90` (under weaker `a075`) won every raw BPB metric, plasticity Pi, and `eta(1) = 0.405`.
#      Part A tests pairing `a100` with uniform (`0.90`, `0.95`) and per-bank KL-gated selective (`0.50`)
#      FastMem release + `256`-article `interleaved` streams on existing `n10p2-bdet384-hmoe64-68k`.
#   2. N10's `96k` run (`wd = 0.10`) hit `best_val = 1.1943` BPB but memorized the ~16k unique WikiText-103
#      articles past step 78k, atrophying `FastMem` 7x (`0.209 -> 0.029`); `wd = 0.15` cured atrophy
#      (`eta_mem(64) = 0.253`) at the cost of base BPB (`1.2468`).
#      Part B trains the exact same `81.5M` `hmoe64` (`96k` steps, `wd = 0.10`) on strictly 1-epoch
#      authentic English Wikipedia (`wikimedia/wikipedia` `20231101.en`, `491,520` windows = `~246k` unique
#      ctx articles, `15.3x` WikiText-103, zero repeats in `train.bytes`) to break BOTH base BPB and
#      `FastMem` / `SlowMoE` consolidation records simultaneously.
#
# Structure (15 runs total; crash-safe 8k-step Drive checkpointing + auto-resume):
#   Part A (5 online runs on archived `n10p2-bdet384-hmoe64-68k`, 0 pretraining cost):
#     - `w256` blocked handoff: `a100+rel90`, `a100+rel95`, `a100+sel50`
#     - `w256` interleaved stress test: `fm-int`, `dream-a100-int`
#   Part B (1 meta-train on 1-epoch `data/nt-enwiki`, ~2.4 h on L4):
#     - `n11-bdet384-hmoe64-enwiki-96k` (`81.5M`, `96k` steps, `wd=0.10`, automatic `best_params.bin`)
#   Part C (9 online runs on `n11-bdet384-hmoe64-enwiki-96k`, `best_params.bin`, 0 B extra storage):
#     - `w64` (`nt-enwiki-w64`, 64 articles): `fm`, `dream-a075`, `dream-a100`
#     - `w256` (`nt-enwiki`, 256 articles): `fm-blk`, `dream-a100-blk`, `dream-a100-rel95-blk`,
#       `dream-a100-sel50-blk`, `fm-int`, `dream-a100-int`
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

sync_ckpt() {
    n=$1
    [ -f "runs/$n/ckpt.bin" ] || return 0
    if [ -f "runs/$n/.synced" ] && [ ! "runs/$n/ckpt.bin" -nt "runs/$n/.synced" ]; then return 0; fi
    touch "runs/$n/.synced.new"
    if mkdir -p "$DRIVE_RUNS/$n" && cp "runs/$n/ckpt.bin" "$DRIVE_RUNS/$n/ckpt.tmp" && mv "$DRIVE_RUNS/$n/ckpt.tmp" "$DRIVE_RUNS/$n/ckpt.bin" \
        && cp "runs/$n/log.csv" "$DRIVE_RUNS/$n/" && cp "runs/$n.log" "$DRIVE_RUNS/"; then
        if [ -f "runs/$n/best_params.bin" ]; then
            cp "runs/$n/best_params.bin" "$DRIVE_RUNS/$n/best_params.tmp" && mv "$DRIVE_RUNS/$n/best_params.tmp" "$DRIVE_RUNS/$n/best_params.bin"
        fi
        mv "runs/$n/.synced.new" "runs/$n/.synced"
    fi
}

run_meta() {
    name=$1; shift
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
            cp "$DRIVE_RUNS/$name/best_params.bin" "runs/$name/" 2>/dev/null
            cp "$DRIVE_RUNS/$name/log.csv" "runs/$name/" 2>/dev/null
            cp "$DRIVE_RUNS/$name.log" runs/ 2>/dev/null
            resume=1
        fi
    fi
    if [ -n "$resume" ]; then
        $X train --run "$name" --resume "$@" >> "runs/$name.log" 2>&1 &
    else
        $X train --run "$name" --resume "$@" > "runs/$name.log" 2>&1 &
    fi
    pid=$!
    while kill -0 $pid 2>/dev/null; do
        sleep 60
        sync_ckpt "$name"
    done
    wait $pid
    if [ $? -ne 0 ]; then fail "$name"; return 0; fi
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done |worldstream|fastmem)' "runs/$name.log" | tr '\n' ' ')"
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
# Part A: Handoff (`a100 + release`) & 256-World Interleaved Test on N10P2 (`68k`)
# ==============================================================================
if [ ! -f data/nt-wiki-long/summary.json ]; then
    echo "building data/nt-wiki-long (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki-long --cache-dir "$WT_CACHE" --data-seed 1 \
        --stream-only --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

M_N10P2=n10p2-bdet384-hmoe64-68k
BASE_WT256="--data data/nt-wiki-long --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4"

# 1-3. Pairing N10's flat-retention champion (`a100`) with uniform (`0.90`, `0.95`) and KL-gated selective (`0.50`) release
online n11-p2-w256-a100-rel90-blk $M_N10P2 $BASE_WT256 --schedule blocked --release-mode uniform   --release-decay 0.90
online n11-p2-w256-a100-rel95-blk $M_N10P2 $BASE_WT256 --schedule blocked --release-mode uniform   --release-decay 0.95
online n11-p2-w256-a100-sel50-blk $M_N10P2 $BASE_WT256 --schedule blocked --release-mode selective --release-decay 0.50

# 4-5. 256-article (2,080-doc) interleaved stress test: 0-FLOP FastMem vs 0-B dream-a100
online n11-p2-w256-fm-int         $M_N10P2 --data data/nt-wiki-long --schedule interleaved --method fastmem
online n11-p2-w256-dream-a100-int $M_N10P2 $BASE_WT256 --schedule interleaved --release-mode none

# ==============================================================================
# Step 0b: Build 1-Epoch Authentic English Wikipedia (`nt-enwiki` & `nt-enwiki-w64`)
# ==============================================================================
if [ ! -f data/nt-enwiki/summary.json ]; then
    echo "building data/nt-enwiki (265k unique enwiki articles, 491,520 train windows, 256 eval worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --target-articles 265000 --train-windows 491520 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

if [ ! -f data/nt-enwiki-w64/summary.json ]; then
    echo "building data/nt-enwiki-w64 (64-world standard eval stream from cached enwiki) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-w64 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 64 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part B: 1-Epoch Authentic English Wikipedia 96k-Step `hmoe64` (`81.5M`, `wd=0.10`)
# ==============================================================================
M_N11=n11-bdet384-hmoe64-enwiki-96k
run_meta $M_N11 \
    --data data/nt-enwiki --arch bdet \
    --d-model 384 --heads 6 --d-ff 1536 \
    --enc-layers 2 --main-layers 6 --dec-layers 2 \
    --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
    --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 \
    --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
    --mem-write-l1 0.004 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256 \
    --moe-experts 64 --moe-topk 2 --moe-dff 256 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.04 \
    --batch 4 --steps 96000 --warmup 600 --lr 6e-4 --wd 0.10 \
    --eval-every 2000 --ckpt-every 8000 --log-every 200 --seed 1 --fp16

# ==============================================================================
# Part C: Online Suite on 1-Epoch `n11-bdet384-hmoe64-enwiki-96k` (`best_params.bin`)
# ==============================================================================
BASE_EW64="--data data/nt-enwiki-w64 --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0"

# 64-article authentic English Wikipedia (`544` docs)
online n11-enwiki-w64-fm-blk         $M_N11 --data data/nt-enwiki-w64 --schedule blocked --method fastmem
online n11-enwiki-w64-dream-a075-blk $M_N11 $BASE_EW64 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4
online n11-enwiki-w64-dream-a100-blk $M_N11 $BASE_EW64 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4

BASE_EW256="--data data/nt-enwiki --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0"

# 256-article authentic English Wikipedia (`2,080` docs): blocked handoff + interleaved
online n11-enwiki-w256-fm-blk               $M_N11 --data data/nt-enwiki --schedule blocked     --method fastmem
online n11-enwiki-w256-dream-a100-blk       $M_N11 $BASE_EW256 --schedule blocked     --release-mode none      --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4
online n11-enwiki-w256-dream-a100-rel95-blk $M_N11 $BASE_EW256 --schedule blocked     --release-mode uniform   --release-decay 0.95 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4
online n11-enwiki-w256-dream-a100-sel50-blk $M_N11 $BASE_EW256 --schedule blocked     --release-mode selective --release-decay 0.50 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4
online n11-enwiki-w256-fm-int               $M_N11 --data data/nt-enwiki --schedule interleaved --method fastmem
online n11-enwiki-w256-dream-a100-int       $M_N11 $BASE_EW256 --schedule interleaved --release-mode none      --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
