#!/bin/sh
# N10 Phase 1 — Full-Convergence 96k-Step `hmoe64` + 4x Long-Horizon Stress Test (256 Articles / 2,080 Docs)
#               + Zero-Storage Dream Consolidation & FastMem Release Handoff
#
# Strict zero-leakage design:
#   - `data/nt-wiki-long` reserves 256 recurring + 32 episodic + 16 control worlds (2 disjoint eval slots)
#     BEFORE constructing `train_pool` (`196,608` 2-doc train windows). Because `master_rng` seed=42 is
#     deterministic and `nt-wiki` (64 worlds) is a strict subset of `nt-wiki-long`'s reserved eval pool,
#     `n10-bdet384-hmoe64-96k` is 100% strictly disjoint from BOTH `nt-wiki` (64 worlds) AND `nt-wiki-long` (256 worlds)!
#
# Structure (9 runs total; crash-safe 8k-step Drive checkpointing + auto-resume):
#   Part A (1 meta-train): `n10-bdet384-hmoe64-96k` (81.5M Hybrid SlowMoE 64x2x256, 96k steps -> val <= 1.21 BPB)
#   Part B (3 runs on 64-world `nt-wiki`): apples-to-apples vs N6-N9 (`fm`, `dream a075`, `dream noanc`)
#   Part C (5 runs on 256-world `nt-wiki-long`, 2,080 docs): `FastMem` saturation vs zero-storage `dream-cur`
#          (`a075`, `noanc`, `rel90` FastMem release handoff, and `a100` peak capacity)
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

sync_ckpt() {
    n=$1
    [ -f "runs/$n/ckpt.bin" ] || return 0
    if [ -f "runs/$n/.synced" ] && [ ! "runs/$n/ckpt.bin" -nt "runs/$n/.synced" ]; then return 0; fi
    touch "runs/$n/.synced.new"
    if mkdir -p "$DRIVE_RUNS/$n" && cp "runs/$n/ckpt.bin" "$DRIVE_RUNS/$n/ckpt.tmp" && mv "$DRIVE_RUNS/$n/ckpt.tmp" "$DRIVE_RUNS/$n/ckpt.bin" \
        && cp "runs/$n/log.csv" "$DRIVE_RUNS/$n/" && cp "runs/$n.log" "$DRIVE_RUNS/"; then
        mv "runs/$n/.synced.new" "runs/$n/.synced"
    fi
}

run_meta() {
    name=$1; shift
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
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
# Step 0: Build `data/nt-wiki-long` (256 worlds, 196k train) & `data/nt-wiki` (64 worlds stream)
# ==============================================================================
if [ ! -f data/nt-wiki-long/summary.json ]; then
    echo "building data/nt-wiki-long (256 worlds / 2,080 docs, 196k train windows) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki-long --cache-dir "$WT_CACHE" --data-seed 1 \
        --train-windows 196608 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki (64-world standard eval stream) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 \
        --stream-only --worlds 64 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part A: Full-Convergence 96k-Step Hybrid Topic+Local 64-Expert `SlowMoE` (81.5M)
# ==============================================================================
M_N10=n10-bdet384-hmoe64-96k
run_meta $M_N10 \
    --data data/nt-wiki-long --arch bdet \
    --d-model 384 --heads 6 --d-ff 1536 \
    --enc-layers 2 --main-layers 6 --dec-layers 2 \
    --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
    --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 \
    --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
    --mem-write-l1 0.004 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256 \
    --moe-experts 64 --moe-topk 2 --moe-dff 256 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.04 \
    --batch 4 --steps 96000 --warmup 600 --lr 6e-4 --wd 0.1 \
    --eval-every 2000 --ckpt-every 8000 --log-every 200 --seed 1 --fp16

# ==============================================================================
# Part B: Standard 64-World `nt-wiki` Apples-to-Apples Check (0 B extra storage)
# ==============================================================================
BASE_W64="--data data/nt-wiki --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0"

online n10-hmoe64-96k-w64-fm-blk          $M_N10 --data data/nt-wiki --schedule blocked --method fastmem
online n10-hmoe64-96k-w64-dream-a075-blk  $M_N10 $BASE_W64 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4
online n10-hmoe64-96k-w64-dream-noanc-blk $M_N10 $BASE_W64 --replay-seqs 4 --anchor-seqs 0                     --distill-alpha 0.75 --lr 1.5e-4

# ==============================================================================
# Part C: 4x Long-Horizon Stress Test (`nt-wiki-long`: 256 Articles / 2,080 Docs!)
# ==============================================================================
BASE_W256="--data data/nt-wiki-long --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0"

# 1. 0-FLOP FastMem saturation baseline (124.5 KiB across 256 Wikipedia articles)
online n10-hmoe64-96k-w256-fm-blk          $M_N10 --data data/nt-wiki-long --schedule blocked --method fastmem

# 2. Zero-storage dream consolidation (a075, 0 B extra storage)
online n10-hmoe64-96k-w256-dream-a075-blk  $M_N10 $BASE_W256 --release-mode none    --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4

# 3. Zero-storage, zero-anchor dream consolidation (0 B extra, 0 static t=0 anchors!)
online n10-hmoe64-96k-w256-dream-noanc-blk $M_N10 $BASE_W256 --release-mode none    --replay-seqs 4 --anchor-seqs 0                     --distill-alpha 0.75 --lr 1.5e-4

# 4. Zero-storage dream consolidation + FastMem Release Handoff (uniform decay 0.90 every 4 docs)
online n10-hmoe64-96k-w256-dream-rel90-blk $M_N10 $BASE_W256 --release-mode uniform --release-decay 0.90 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4

# 5. Peak slow-weight capacity push across 256 articles (a100, 0 B extra)
online n10-hmoe64-96k-w256-dream-a100-blk  $M_N10 $BASE_W256 --release-mode none    --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
