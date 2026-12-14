#!/bin/sh
# N10 Phase 2 — Anti-Overfitting 68k-Step `hmoe64` (wd=0.15, automatic `best_params.bin`)
#               + Clean 64-World & 4x Long-Horizon 256-Article (2,080-Doc) Zero-Storage Dream Suite
#
# Motivation from N10 Phase 1:
#   `n10-bdet384-hmoe64-96k` hit an all-time record `best_val = 1.1943` BPB (`eta_mem(1..64) = 0.20..0.22`
#   at step 78k), then memorized training articles during steps 80k-96k (`train 0.84` vs `val 1.2080`),
#   atrophying `FastMem` 7x online (`0.209 -> 0.029`).
#   Here we anneal cosine LR cleanly to `68k` steps with `--wd 0.15` and evaluate strictly from `best_params.bin`
#   to combine `val ~ 1.20` BPB WITH strong `FastMem` (`eta_mem ~ 0.20-0.25`) across BOTH 64 and 256 articles!
#
# 9 runs total (~3.7 h on L4; crash-safe 8k-step Drive checkpointing + auto-resume):
#   Part A (1 meta-train, ~1.9 h): `n10p2-bdet384-hmoe64-68k` (81.5M Hybrid SlowMoE 64x2x256, 68k steps, wd=0.15)
#   Part B (3 runs on 64-world `nt-wiki`): `fm`, `dream-a075`, `dream-noanc` (all `--params best_params.bin`, 0 B extra)
#   Part C (5 runs on 256-world `nt-wiki-long`, 2,080 docs): `fm`, `dream-a075`, `dream-noanc`, `dream-rel90`, `dream-a100`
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

online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if [ ! -f "runs/$meta/best_params.bin" ]; then
        mkdir -p "runs/$meta" && cp "$DRIVE_RUNS/$meta/summary.json" "$DRIVE_RUNS/$meta/params.bin" "$DRIVE_RUNS/$meta/best_params.bin" "runs/$meta/" \
            || { echo "FAIL $name: meta run $meta (best_params.bin) not on Drive"; failed="$failed $name"; return 0; }
    fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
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
# Part A: Clean 68k-Step Hybrid Topic+Local 64-Expert `SlowMoE` (`wd=0.15`, `best_params.bin`)
# ==============================================================================
M_N10P2=n10p2-bdet384-hmoe64-68k
run_meta $M_N10P2 \
    --data data/nt-wiki-long --arch bdet \
    --d-model 384 --heads 6 --d-ff 1536 \
    --enc-layers 2 --main-layers 6 --dec-layers 2 \
    --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
    --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 \
    --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
    --mem-write-l1 0.004 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256 \
    --moe-experts 64 --moe-topk 2 --moe-dff 256 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.04 \
    --batch 4 --steps 68000 --warmup 500 --lr 6e-4 --wd 0.15 \
    --eval-every 2000 --ckpt-every 8000 --log-every 200 --seed 1 --fp16

# ==============================================================================
# Part B: Standard 64-World `nt-wiki` Apples-to-Apples (`best_params.bin`, 0 B extra)
# ==============================================================================
BASE_W64="--data data/nt-wiki --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none --dream-cfg 0.0"

online n10p2-hmoe64-68k-w64-fm-blk          $M_N10P2 --data data/nt-wiki --schedule blocked --method fastmem
online n10p2-hmoe64-68k-w64-dream-a075-blk  $M_N10P2 $BASE_W64 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4
online n10p2-hmoe64-68k-w64-dream-noanc-blk $M_N10P2 $BASE_W64 --replay-seqs 4 --anchor-seqs 0                     --distill-alpha 0.75 --lr 1.5e-4

# ==============================================================================
# Part C: 4x Long-Horizon Stress Test (`nt-wiki-long`: 256 Articles / 2,080 Docs!)
# ==============================================================================
BASE_W256="--data data/nt-wiki-long --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 12 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --dream-cfg 0.0"

online n10p2-hmoe64-68k-w256-fm-blk          $M_N10P2 --data data/nt-wiki-long --schedule blocked --method fastmem
online n10p2-hmoe64-68k-w256-dream-a075-blk  $M_N10P2 $BASE_W256 --release-mode none    --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4
online n10p2-hmoe64-68k-w256-dream-noanc-blk $M_N10P2 $BASE_W256 --release-mode none    --replay-seqs 4 --anchor-seqs 0                     --distill-alpha 0.75 --lr 1.5e-4
online n10p2-hmoe64-68k-w256-dream-rel90-blk $M_N10P2 $BASE_W256 --release-mode uniform --release-decay 0.90 --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 0.75 --lr 2.0e-4
online n10p2-hmoe64-68k-w256-dream-a100-blk  $M_N10P2 $BASE_W256 --release-mode none    --replay-seqs 8 --anchor-seqs 2 --anchor-weight 4.0 --distill-alpha 1.00 --lr 1.5e-4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
