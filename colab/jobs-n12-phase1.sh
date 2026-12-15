#!/bin/sh
# N12 Phase 1 — Live-Doc Selective Release (`selective-cur`), Multi-Slice Live Consolidation (`--cur-slices 3`),
#               & 128-Expert Hybrid `SlowMoE` (`1.56%` active) + Stronger `FastMem` (`wl1=0.002`) on 1-Epoch `nt-enwiki`
#
# Motivation from N11:
#   1. In N11 Part A, `sel50` won `slowEnd (+0.068)`, `Pi (+0.0237)`, `pLat`, `finA`, and `bf1A`, but over-decayed
#      `eta(64)` (`0.031`) because `selective` averaged KL drop over all 8 slots (7 random BOS dreams + 1 live doc).
#      `--release-mode selective-cur` restricts per-bank absorption measurement strictly to the live consolidated
#      slices using CE loss drop when `alpha > 0`, leaving untouched episodic banks at `keep = 1.0`.
#   2. `--cur-slices 3` triples live-article consolidation coverage (`576 B` vs `192 B` per cycle, covering start /
#      mid / end of each 2-KiB doc) while generating 5 dreams instead of 7 (~25% faster, still 0 B extra storage).
#   3. In N11 Parts B-C, 1-epoch `nt-enwiki` (`265k` unique articles) 100% cured overfitting & `FastMem` atrophy,
#      delivering `-0.0404` BPB on `d=1` novel entities, yet `slowEnd` dropped to `+0.008..+0.017` (`early < late`)
#      due to `2x` larger `benefit_0`, `wl1=0.004` thinning `FastMem` (`KL_before = 0.0005`), and broader 64-expert
#      routing overlap under <1-epoch training. Part B scales to `128x2x192` Hybrid `SlowMoE` (`112.7M` params,
#      `1.56%` active, LOWER forward FLOPs/B than `64x2x256`) + `--mem-write-l1 0.002` + `--moe-topic-ema 0.02`.
#
# Structure (14 runs total; crash-safe 8k-step Drive checkpointing + auto-resume):
#   Part A (5 zero-retraining runs on archived `n10p2-68k` and `n11-enwiki-96k`):
#     - `n10p2-68k` (`nt-wiki-long`, 256 worlds): `a100 + selective-cur(0.50)` blk, `a100 + cur-slices=3` blk & int
#     - `n11-enwiki-96k` (`nt-enwiki`, 64 & 256 worlds): `a100 + cur-slices=3 + anc=2@2.0` blk
#   Part B (1 meta-train on 1-epoch `data/nt-enwiki`):
#     - `n12-bdet384-hmoe128-enwiki-96k` (`112.7M`, `128x2x192`, `wl1=0.002`, `topic_ema=0.02`, `wd=0.12`, `96k` steps)
#   Part C (8 online runs on `n12-bdet384-hmoe128-enwiki-96k` `best_params.bin`, 0 B extra storage):
#     - `w64` (`nt-enwiki-w64`): `fm-blk`, `dream-a100-cs3-anc2-blk`, `dream-a100-cs3-anc4-blk`
#     - `w256` (`nt-enwiki`): `fm-blk`, `dream-a100-cs3-anc2-blk`, `dream-a100-cs3-selcur50-blk`, `fm-int`, `dream-a100-cs3-int`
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
# Step 0a: Build `data/nt-wiki-long` (stream-only) for Part A on `n10p2-68k`
# ==============================================================================
if [ ! -f data/nt-wiki-long/summary.json ]; then
    echo "building data/nt-wiki-long (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki-long --cache-dir "$WT_CACHE" --data-seed 1 \
        --stream-only --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part A1: Fixed `selective-cur` & `--cur-slices 3` on N10P2 (`68k`, `nt-wiki-long`)
# ==============================================================================
M_N10P2=n10p2-bdet384-hmoe64-68k
BASE_WT256="--data data/nt-wiki-long --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4"

online n12-p2-w256-a100-selcur50-blk $M_N10P2 $BASE_WT256 --schedule blocked     --cur-slices 1 --release-mode selective-cur --release-decay 0.50
online n12-p2-w256-a100-cs3-blk      $M_N10P2 $BASE_WT256 --schedule blocked     --cur-slices 3 --release-mode none
online n12-p2-w256-a100-cs3-int      $M_N10P2 $BASE_WT256 --schedule interleaved --cur-slices 3 --release-mode none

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
# Part A2: `--cur-slices 3` + Lighter Anchor (`2.0`) on Existing N11 `hmoe64` (`nt-enwiki`)
# ==============================================================================
M_N11=n11-bdet384-hmoe64-enwiki-96k
online n12-enwiki64-w64-cs3-anc2-blk  $M_N11 --data data/nt-enwiki-w64 --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 2.0 --distill-alpha 1.00 --lr 1.5e-4 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0
online n12-enwiki64-w256-cs3-anc2-blk $M_N11 --data data/nt-enwiki     --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 2.0 --distill-alpha 1.00 --lr 1.5e-4 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0

# ==============================================================================
# Part B: 128-Expert Hybrid `SlowMoE` (`128x2x192`, `1.56%` active) + `wl1=0.002` + `topic_ema=0.02`
# ==============================================================================
M_N12=n12-bdet384-hmoe128-enwiki-96k
run_meta $M_N12 \
    --data data/nt-enwiki --arch bdet \
    --d-model 384 --heads 6 --d-ff 1536 \
    --enc-layers 2 --main-layers 6 --dec-layers 2 \
    --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
    --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 \
    --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
    --mem-write-l1 0.002 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256 \
    --moe-experts 128 --moe-topk 2 --moe-dff 192 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.02 \
    --batch 4 --steps 96000 --warmup 600 --lr 6e-4 --wd 0.12 \
    --eval-every 2000 --ckpt-every 8000 --log-every 200 --seed 1 --fp16

# ==============================================================================
# Part C: Online Suite on `n12-bdet384-hmoe128-enwiki-96k` (`best_params.bin`, 0 B extra)
# ==============================================================================
BASE_N12_W64="--data data/nt-enwiki-w64 --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0 --distill-alpha 1.00 --lr 1.5e-4"

online n12-enwiki128-w64-fm-blk            $M_N12 --data data/nt-enwiki-w64 --schedule blocked --method fastmem
online n12-enwiki128-w64-dream-cs3-anc2    $M_N12 $BASE_N12_W64 --anchor-seqs 2 --anchor-weight 2.0
online n12-enwiki128-w64-dream-cs3-anc4    $M_N12 $BASE_N12_W64 --anchor-seqs 2 --anchor-weight 4.0

BASE_N12_W256="--data data/nt-enwiki --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-seqs 8 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0 --anchor-seqs 2 --anchor-weight 2.0 --distill-alpha 1.00 --lr 1.5e-4"

online n12-enwiki128-w256-fm-blk           $M_N12 --data data/nt-enwiki --schedule blocked     --method fastmem
online n12-enwiki128-w256-dream-cs3-blk    $M_N12 $BASE_N12_W256 --schedule blocked     --release-mode none
online n12-enwiki128-w256-dream-selcur-blk $M_N12 $BASE_N12_W256 --schedule blocked     --release-mode selective-cur --release-decay 0.50
online n12-enwiki128-w256-fm-int           $M_N12 --data data/nt-enwiki --schedule interleaved --method fastmem
online n12-enwiki128-w256-dream-cs3-int    $M_N12 $BASE_N12_W256 --schedule interleaved --release-mode none

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
