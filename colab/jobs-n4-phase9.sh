#!/bin/sh
# N4 Phase 9 — Combining Phase 8's dv=8 breakthrough + per-bank int8 (free 2x capacity) + stronger post-warmup write_l1
# to push 16 KiB, 64 KiB, 128 KiB Flat AND 64 KiB B-det 2/3/2 (with Pass 1+2 direct FP16 pipeline active via --fp16).
# Copy to MyDrive/ahlm/jobs.sh and ensure MyDrive/ahlm/ahlm-src.tar.gz and data-ws-doclex-s0.tar.gz exist.
X=./zig-out/bin/ahlm-bench
DRIVE_RUNS=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}/runs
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
    echo "FAIL $1 (runs/$1.log)"; tail -5 "runs/$1.log"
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
            cp "runs/$name/log.csv" "runs/$name/" 2>/dev/null
            cp "runs/$name.log" runs/ 2>/dev/null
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
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' "runs/$name/summary.json" | head -1) $(grep -oE '"(g4_share|eta_mem_d0|eta_mem_k4|eta_mem_k16|eta_mem_k64|beta_hdr|beta_body)": [0-9a-z.-]*' "runs/$name/summary.json" | tr '\n' ' ')"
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
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|end of stream)' "runs/$name.log" | tr '\n' ' ')"
}

FLAT="--data data/ws-doclex-s0 --arch flat --layers 4 --batch 4 --steps 48000 --warmup 300 --eval-every 1000 --seed 1 --fp16 --mem-layer 3 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -3.5 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256"
BDET="--data data/ws-doclex-s0 --arch bdet --enc-layers 2 --main-layers 3 --dec-layers 2 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 --batch 4 --steps 64000 --warmup 300 --eval-every 1000 --seed 1 --fp16 --mem-layer 2 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -3.5 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256"

# 1. Exact S = 16,120 B <= 16 KiB (per-bank int8 + dv=8): G=124, dk=16, dv=8, wl1=0.025
M=ws0-fm-flat-wu-dv8-i8-16k
run_meta $M $FLAT --mem-heads 124 --mem-dk 16 --mem-dv 8 --mem-topk 2 --mem-int8 --mem-write-l1 0.025
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

# 2. Exact S = 63,984 B <= 64 KiB (per-bank int8 + dv=8): G=248, dk=32, dv=8, wl1=0.030
M=ws0-fm-flat-wu-dv8-i8-64k
run_meta $M $FLAT --mem-heads 248 --mem-dk 32 --mem-dv 8 --mem-topk 2 --mem-int8 --mem-write-l1 0.030
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

# 3. Exact S = 131,072 B (128 KiB fp16 + dv=8): controlled wl1=0.030 ablation vs Phase 8's wl1=0.015
M=ws0-fm-flat-wu-dv8-wl30-128k
run_meta $M $FLAT --mem-heads 256 --mem-dk 32 --mem-dv 8 --mem-topk 2 --mem-write-l1 0.030
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

# 4. Hierarchical B-det 2/3/2 at S = 63,984 B <= 64 KiB (int8 + dv=8): combines 4x chunked writes + dv=8 recall
M=ws0-fm-bdet2-wu-dv8-i8-64k
run_meta $M $BDET --mem-heads 248 --mem-dk 32 --mem-dv 8 --mem-topk 2 --mem-int8 --mem-write-l1 0.020
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
