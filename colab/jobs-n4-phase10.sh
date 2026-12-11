#!/bin/sh
# N4 Phase 10 — Multi-seed confirmation (seeds 2 & 3, bb=-2.0) of the 64 KiB champion (ws0-fm-flat-wu-dv8-i8-64k)
# + 128 KiB dv=16 int8 scaling on both Flat and hierarchical B-det 2/3/2 (S = 127,472 B <= 128 KiB).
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

FLAT="--data data/ws-doclex-s0 --arch flat --layers 4 --batch 4 --steps 48000 --warmup 300 --eval-every 1000 --fp16 --mem-layer 3 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256"
BDET="--data data/ws-doclex-s0 --arch bdet --enc-layers 2 --main-layers 3 --dec-layers 2 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 --batch 4 --steps 64000 --warmup 300 --eval-every 1000 --fp16 --mem-layer 2 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256"

# 1. Seed 2 of 64 KiB champion (G=248, dk=32, dv=8, int8, S = 63,984 B, bb=-2.0)
M=ws0-fm-flat-wu-dv8-i8-64k-s2
run_meta $M $FLAT --seed 2 --mem-heads 248 --mem-dk 32 --mem-dv 8 --mem-topk 2 --mem-int8 --mem-write-l1 0.030
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

# 2. Seed 3 of 64 KiB champion (G=248, dk=32, dv=8, int8, S = 63,984 B, bb=-2.0)
M=ws0-fm-flat-wu-dv8-i8-64k-s3
run_meta $M $FLAT --seed 3 --mem-heads 248 --mem-dk 32 --mem-dv 8 --mem-topk 2 --mem-int8 --mem-write-l1 0.030
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

# 3. Flat 128 KiB (G=248, dk=32, dv=16, int8, S = 127,472 B <= 128 KiB, bb=-2.0) — completes 16 -> 64 -> 128 KiB int8 curve
M=ws0-fm-flat-wu-dv16-i8-128k
run_meta $M $FLAT --seed 1 --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-write-l1 0.030
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

# 4. Hierarchical B-det 2/3/2 128 KiB (G=248, dk=32, dv=16, int8, S = 127,472 B <= 128 KiB, bb=-2.0)
M=ws0-fm-bdet2-wu-dv16-i8-128k
run_meta $M $BDET --seed 1 --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-write-l1 0.020
for sch in interleaved blocked spaced; do
    online $M-$sch $M --schedule $sch --method fastmem
done

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
