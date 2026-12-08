#!/bin/sh
# N4 Phase 2 (Fast Memory at exact S = 16 KiB, Gate G6) + fixed G5b 3-seed confirmation on Colab.
# Copy to MyDrive/ahlm/jobs.sh and ensure MyDrive/ahlm/data-ws-doclex-s0.tar.gz exists.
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
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' "runs/$name/summary.json" | head -1) $(grep -oE '"(delta_ctx|delta_never|g4_share|g4_in_context_met)": [0-9a-z.-]*' "runs/$name/summary.json" | tr '\n' ' ')"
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

L1="--data data/ws-doclex-s0 --batch 4 --steps 36000 --warmup 300 --eval-every 1000"

# ==============================================================================
# Part A: N4 Phase 2 — Fast Memory at exact S = 16 KiB (16,384 B, fp16 state)
# Same 4-layer d=256 backbone & 36k budget as ws0-l1-36k; evaluated on all 3 schedules.
# ==============================================================================

# Mode 2: sparse top-2 routed banked gated delta rule (G=64, dk=16, dv=8, topk=2 -> 16,384 B)
M=ws0-fm-routed-16k
run_meta $M $L1 --seed 1 --mem-heads 64 --mem-dk 16 --mem-dv 8 --mem-topk 2 --mem-bal 0.01 --mem-reset 96
for sch in interleaved blocked spaced; do
    online ws0-fm-routed-16k-$sch $M --schedule $sch --method fastmem
done

# Mode 1: dense multi-head gated delta rule (H=16, dk=32, dv=16, topk=0 -> 16,384 B)
M=ws0-fm-dense-16k
run_meta $M $L1 --seed 1 --mem-heads 16 --mem-dk 32 --mem-dv 16 --mem-topk 0 --mem-reset 96
for sch in interleaved blocked spaced; do
    online ws0-fm-dense-16k-$sch $M --schedule $sch --method fastmem
done

# ==============================================================================
# Part B: Fixed Gate G5b 3-seed confirmation (seeds 2 & 3 with scaled FP16 attn bwd)
# ==============================================================================
for sd in 2 3; do
    M=ws0-l1-36k-s$sd
    run_meta $M $L1 --seed $sd
    online ws0-36k-s$sd-blk-mx-1e-4-k4 $M --schedule blocked     --method ogd --train-context mixed --lr 1e-4 --steps-per-doc 4
    online ws0-36k-s$sd-int-mx-1e-4-k4 $M --schedule interleaved --method ogd --train-context mixed --lr 1e-4 --steps-per-doc 4
    online ws0-36k-s$sd-blk-frozen     $M --schedule blocked     --method frozen
    online ws0-36k-s$sd-int-frozen     $M --schedule interleaved --method frozen
done

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
