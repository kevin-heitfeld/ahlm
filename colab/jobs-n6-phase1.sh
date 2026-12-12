#!/bin/sh
# N6 Phase 1 — Natural-Text Transfer Check on WikiText-103 (`nt-wiki`, Experiment L6)
# Tests whether Track 2 FastMem, Track 1+2 B-det+FastMem synergy, and N5 consolidation
# transfer from synthetic WorldStream to unmodified English Wikipedia articles.
#
# Models trained from scratch on `data/nt-wiki` (98,304 4-KiB windows, strictly disjoint
# article splits for train / val / eval stream / tuning stream):
#   1. n6-flat-base   (Flat L=4, 36k steps) -> B0 OGD, B2 Replay (16K/64K), Retrieve (16K/64K)
#   2. n6-flat-fm64   (Flat L=4 + 64 KiB routed int8 FastMem, 48k steps) -> FastMem + N5 check
#   3. n6-bdet-fm128  (B-det 2/3/2 + 128 KiB routed int8 FastMem, 64k steps) -> FastMem + N5 check
#   4. n6-flat-fm16   (Flat L=4 + 16 KiB routed int8 FastMem, 48k steps) -> FastMem (16 KiB budget)
#
# Upload ahlm-src.tar.gz and copy this file to MyDrive/ahlm/jobs.sh.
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
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' "runs/$name/summary.json" | head -1) $(grep -oE '"(g4_gain_first|g4_share|eta_mem_d0|eta_mem_k4|eta_mem_k16|eta_mem_k64|beta_hdr|beta_body)": [0-9a-z.-]*' "runs/$name/summary.json" | tr '\n' ' ')"
}

online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if [ ! -f "runs/$meta/params.bin" ]; then
        mkdir -p "runs/$meta" && cp "$DRIVE_RUNS/$meta/summary.json" "$DRIVE_RUNS/$meta/params.bin" "runs/$meta/" \
            || { echo "FAIL $name: meta run $meta not on Drive"; failed="$failed $name"; return 0; }
    fi
    if ! $X online --run "$meta" --out "$name" "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|consolidation|end of stream)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Build WikiText-103 Natural-Text WorldStream Packages (`nt-wiki` & `nt-wiki-tune`)
# ==============================================================================
if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki from WikiText-103 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 --train-windows 98304 --val-pairs 128 --schedules blocked,interleaved,spaced || exit 1
    cp data/nt-wiki/summary.json "$DRIVE_RUNS/nt-wiki-summary.json" 2>/dev/null
fi
if [ ! -f data/nt-wiki-tune/summary.json ]; then
    echo "building data/nt-wiki-tune $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki-tune --cache-dir "$WT_CACHE" --data-seed 2 --stream-only --schedules blocked,interleaved || exit 1
fi

DATA="--data data/nt-wiki"
FLAT_FM="$DATA --arch flat --layers 4 --batch 4 --steps 48000 --warmup 300 --eval-every 1000 --fp16 --mem-layer 3 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256"
BDET_FM="$DATA --arch bdet --enc-layers 2 --main-layers 3 --dec-layers 2 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 --batch 4 --steps 64000 --warmup 300 --eval-every 1000 --fp16 --mem-layer 2 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256"

# ==============================================================================
# Step 1: Flat Baseline (`n6-flat-base`) + B0 OGD, B2 Replay, and Retrieve Baselines
# ==============================================================================
M_BASE=n6-flat-base
run_meta $M_BASE $DATA --arch flat --layers 4 --batch 4 --steps 36000 --warmup 300 --eval-every 1000 --fp16 --seed 1

online n6-base-frozen-blk      $M_BASE --schedule blocked     --method frozen
online n6-base-ret16-int       $M_BASE --schedule interleaved --method retrieve --retrieve-policy intros --replay-docs 8
online n6-base-ret64-int       $M_BASE --schedule interleaved --method retrieve --retrieve-policy intros --replay-docs 32
online n6-base-ret16-blk       $M_BASE --schedule blocked     --method retrieve --retrieve-policy intros --replay-docs 8
online n6-base-b0-int          $M_BASE --schedule interleaved --method ogd --train-context mixed --lr 1e-4 --steps-per-doc 4
online n6-base-b0-blk          $M_BASE --schedule blocked     --method ogd --train-context mixed --lr 1e-4 --steps-per-doc 4
online n6-base-b2-16k-2x-blk   $M_BASE --schedule blocked     --method replay --replay-docs 8  --replay-batch 1 --lr 1e-4 --steps-per-doc 2
online n6-base-b2-64k-1x-blk   $M_BASE --schedule blocked     --method replay --replay-docs 32 --replay-batch 1 --lr 1e-4 --steps-per-doc 1
online n6-base-b2-64k-4x-blk   $M_BASE --schedule blocked     --method replay --replay-docs 32 --replay-batch 1 --lr 1e-4 --steps-per-doc 4
online n6-base-b2-64k-1x-int   $M_BASE --schedule interleaved --method replay --replay-docs 32 --replay-batch 1 --lr 1e-4 --steps-per-doc 1

# ==============================================================================
# Step 2: Flat + 64 KiB Routed int8 FastMem (`n6-flat-fm64`) + N5 Consolidation Check
# ==============================================================================
M_FM64=n6-flat-fm64
run_meta $M_FM64 $FLAT_FM --seed 1 --mem-heads 248 --mem-dk 32 --mem-dv 8 --mem-topk 2 --mem-int8 --mem-write-l1 0.020
for sch in interleaved blocked spaced; do
    online $M_FM64-$sch $M_FM64 --schedule $sch --method fastmem
done
# N5 consolidation check on natural text (NO --replay-no-sep so English periods & newlines are preserved)
online n6-con-fm64-cps-blk $M_FM64 --schedule blocked --method consolidate --consolidate-scope all --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 512 --anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --lower-anchor-wd 0.1 --lr 1e-4 --replay-mode gen-cur --cur-per-step --distill-alpha 0.5 --release-mode none

# ==============================================================================
# Step 3: Hierarchical B-det 2/3/2 + 128 KiB Routed int8 FastMem (`n6-bdet-fm128`) + N5 Check
# ==============================================================================
M_BDET=n6-bdet-fm128
run_meta $M_BDET $BDET_FM --seed 1 --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-write-l1 0.020
for sch in interleaved blocked spaced; do
    online $M_BDET-$sch $M_BDET --schedule $sch --method fastmem
done
online n6-con-bdet128-gen-blk $M_BDET --schedule blocked --method consolidate --consolidate-scope all --consolidate-every 8 --consolidate-steps 24 --replay-seqs 16 --replay-recent 4 --replay-len 256 --anchor-seqs 1 --anchor-weight 0.5 --anchor-wd 0.01 --lower-anchor-wd 0.2 --lr 3e-4 --release-mode none

# ==============================================================================
# Step 4: Flat + 16 KiB Routed int8 FastMem (`n6-flat-fm16`, strict 16 KiB budget)
# ==============================================================================
M_FM16=n6-flat-fm16
run_meta $M_FM16 $FLAT_FM --seed 1 --mem-heads 124 --mem-dk 16 --mem-dv 8 --mem-topk 2 --mem-int8 --mem-write-l1 0.020
for sch in interleaved blocked spaced; do
    online $M_FM16-$sch $M_FM16 --schedule $sch --method fastmem
done

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
