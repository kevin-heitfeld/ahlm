#!/bin/sh
# doclex16 (16 KiB, effective batch 4): equal-FLOP flat-full control + HPGM runs for Colab.
# Copy to MyDrive/ahlm/jobs.sh (or set AHLM_JOBS) and run in the Colab notebook.
# Requires a binary built with FP16 Tensor Core support, --grad-accum, --pool-main,
# fixed SF reward (hpgm_train_cost), `entropy`, `segments`, `probe`, and `iwae`.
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

# Ensure runs/d16-flat-w256-ga4-12k/{train,val}.ends exists locally
# (causal predictive-entropy-rise segmentation at rate 0.25 from the trained flat W=256 model).
ensure_d16_ent_ends() {
    ENT_RUN=d16-flat-w256-ga4-12k
    if [ -f "runs/$ENT_RUN/train.ends" ] && [ -f "runs/$ENT_RUN/val.ends" ]; then return 0; fi
    mkdir -p "runs/$ENT_RUN"
    if [ -f "$DRIVE_RUNS/$ENT_RUN/train.ends" ] && [ -f "$DRIVE_RUNS/$ENT_RUN/val.ends" ]; then
        cp "$DRIVE_RUNS/$ENT_RUN/train.ends" "$DRIVE_RUNS/$ENT_RUN/val.ends" "runs/$ENT_RUN/"
        return 0
    fi
    if [ ! -f "$DRIVE_RUNS/$ENT_RUN/summary.json" ] || [ ! -f "$DRIVE_RUNS/$ENT_RUN/params.bin" ]; then
        echo "MISSING $DRIVE_RUNS/$ENT_RUN/{summary.json,params.bin} for entropy warm start"
        return 1
    fi
    cp "$DRIVE_RUNS/$ENT_RUN/summary.json" "$DRIVE_RUNS/$ENT_RUN/params.bin" "runs/$ENT_RUN/" || return 1
    echo "computing causal entropy-rise ends from $ENT_RUN $(date +%H:%M:%S)"
    $X entropy --run "$ENT_RUN" --rule rise --rate 0.25 --batch 1 > "runs/$ENT_RUN/entropy.txt" 2>&1 || return 1
    cp "runs/$ENT_RUN/train.ends" "runs/$ENT_RUN/val.ends" "runs/$ENT_RUN/entropy.txt" "$DRIVE_RUNS/$ENT_RUN/" || true
    echo "done entropy ends $(date +%H:%M:%S)"
}

run_std() {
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
    echo "done $name $(date +%H:%M:%S)"
}

run_d16_hpgm() {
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
    # Gate G1 / doclex16 evaluation: segmentation, Delta_1^z latent probe, IWAE (K=64 on 16 val docs).
    $X segments --run "$name" --batch 1 > "runs/$name/segments.txt" 2>&1 || true
    $X probe    --run "$name" --docs 16 --batch 1 > "runs/$name/probe.txt" 2>&1 || true
    $X iwae     --run "$name" --samples 1,16,64 --docs 16 --batch 1 > "runs/$name/iwae.txt" 2>&1 || true
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

# ==============================================================================
# 1. Equal-FLOP flat-full control on doclex16 (1.26e16 FLOPs = d16-bdet-ga4-12k)
#    Cosine LR decays cleanly over 1,600 steps (~30 min on T4 with FP16 TC).
# ==============================================================================
run_std d16-flat-full-eqflop-ga4 --arch flat --layers 4 --data data/synth-doclex16 \
    --batch 1 --grad-accum 4 --steps 1600 --warmup 100 --eval-every 400 --log-every 100 --seed 1

# ==============================================================================
# 2. HPGM on doclex16 (16 KiB, effective batch 4, 3.39M gen params matching d16-bdet-ga4-12k)
# ==============================================================================
D16_HPGM="--arch hpgm --data data/synth-doclex16 \
    --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 \
    --window 4 --post-window 31 --dec-window 4 --lookahead 8 --pool-main \
    --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 \
    --batch 1 --grad-accum 4 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100"

# 2a. 100% unsupervised HPGM: causal entropy-rise warm start (rate 0.25, released at 30%).
if [ ! -f "$DRIVE_RUNS/d16-hpgm-ent-ga4-12k/summary.json" ]; then
    if ensure_d16_ent_ends; then
        run_d16_hpgm d16-hpgm-ent-ga4-12k $D16_HPGM --ends-from d16-flat-w256-ga4-12k --oracle-until 0.3 --seed 1
    else
        failed="$failed d16-hpgm-ent-ga4-12k"
    fi
else
    echo "skip d16-hpgm-ent-ga4-12k"
fi

# 2b. Pure from-scratch unsupervised HPGM (no external warm start; fixed SF + rate target 0.25).
run_d16_hpgm d16-hpgm-scratch-ga4-12k $D16_HPGM \
    --boundary-freeze 0.15 --boundary-warmup 0.15 --target-rate 0.25 --seed 1

# 2c. Oracle-warm-started diagnostic (motif ends for first 30%, then released) to isolate
#     segmentation quality vs long-range modeling and R_z retention on doclex16.
run_d16_hpgm d16-hpgm-ora-ga4-12k $D16_HPGM --oracle-level 2 --oracle-until 0.3 --seed 1

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
