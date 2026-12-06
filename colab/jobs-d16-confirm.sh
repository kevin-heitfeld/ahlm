#!/bin/sh
# doclex16 (16 KiB, effective batch 4):
#   1) 3-seed confirmation of d16-bdet-ga4-12k (seeds 2 & 3)
#   2) flat W=1024 control at effective batch 4
#   3) B-strict (--strict) HPGM on doclex16 to test non-collapsing continuous latents (R_z > 0)
# Copy to MyDrive/ahlm/jobs.sh (or set AHLM_JOBS) and run in the Colab notebook.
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
    $X entropy --run "$ENT_RUN" --rule rise --rate 0.25 --batch 1 > "runs/$ENT_RUN/entropy.txt" 2>&1 || return 1
    cp "runs/$ENT_RUN/train.ends" "runs/$ENT_RUN/val.ends" "runs/$ENT_RUN/entropy.txt" "$DRIVE_RUNS/$ENT_RUN/" || true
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
    case " $* " in *" --arch bdet "*) $X chunks --run "$name" --batch 1 > "runs/$name/chunks.txt" 2>&1 || true ;; esac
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
    $X segments --run "$name" --batch 1 > "runs/$name/segments.txt" 2>&1 || true
    $X probe    --run "$name" --docs 16 --batch 1 > "runs/$name/probe.txt" 2>&1 || true
    $X iwae     --run "$name" --samples 1,16,64 --docs 16 --batch 1 > "runs/$name/iwae.txt" 2>&1 || true
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

# ==============================================================================
# 1. 3-seed confirmation of d16-bdet-ga4-12k (seed 1 already done: val 1.6993)
# ==============================================================================
D16_COMMON="--data data/synth-doclex16 --batch 1 --grad-accum 4 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100"
D16_BDET="--arch bdet --enc-layers 1 --main-layers 2 --dec-layers 1 --window 31 --target-ratio 4 --ratio-weight 0.03"

for sd in 2 3; do
    run_std d16-bdet-ga4-12k-s$sd $D16_BDET $D16_COMMON --seed $sd
done

# ==============================================================================
# 2. Flat W=1024 control at effective batch 4 (closes W=256 / W=1024 / full set)
# ==============================================================================
run_std d16-flat-w1024-ga4-12k --arch flat --layers 4 --context 1024 $D16_COMMON --seed 1

# ==============================================================================
# 3. B-strict (--strict) HPGM on doclex16: forces all >4 B context through z_j
# ==============================================================================
if [ ! -f "$DRIVE_RUNS/d16-hpgm-strict-ent-ga4-12k/summary.json" ]; then
    if ensure_d16_ent_ends; then
        run_d16_hpgm d16-hpgm-strict-ent-ga4-12k \
            --arch hpgm --strict --data data/synth-doclex16 \
            --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 \
            --window 4 --post-window 31 --dec-window 4 --lookahead 8 \
            --ends-from d16-flat-w256-ga4-12k --oracle-until 0.3 \
            --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 \
            --batch 1 --grad-accum 4 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --seed 1
    else
        failed="$failed d16-hpgm-strict-ent-ga4-12k"
    fi
else
    echo "skip d16-hpgm-strict-ent-ga4-12k"
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
