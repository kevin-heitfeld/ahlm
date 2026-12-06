#!/bin/sh
# Fair Gate G1 revisit (HPGM vs B-det) and batch-4 doclex16 runs for Colab.
# Copy to MyDrive/ahlm/jobs.sh (or set AHLM_JOBS) and run in the Colab notebook.
# Requires a binary built after the SF reward fix, --pool-main, --pool-z, --grad-accum,
# `probe`, `generate`, and `iwae` updates.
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

# Ensure runs/lex-u512/{train,val}.ends exists locally (copy from Drive or compute via tools/lexseg.py).
ensure_lex_ends() {
    if [ -f runs/lex-u512/train.ends ] && [ -f runs/lex-u512/val.ends ]; then return 0; fi
    mkdir -p runs/lex-u512
    if [ -f "$DRIVE_RUNS/lex-u512/train.ends" ] && [ -f "$DRIVE_RUNS/lex-u512/val.ends" ]; then
        cp "$DRIVE_RUNS/lex-u512/train.ends" "$DRIVE_RUNS/lex-u512/val.ends" runs/lex-u512/
    else
        python3 tools/lexseg.py data/synth-ambiguous --train-docs 512 --write lex-u512
        mkdir -p "$DRIVE_RUNS/lex-u512" && cp runs/lex-u512/train.ends runs/lex-u512/val.ends "$DRIVE_RUNS/lex-u512/" || true
    fi
}

run_hpgm() {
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
    # Full v0.2 Gate G1 evaluation suite: segmentation, Delta_1^z probe, IWAE (K=64), prior generation + exact score.
    $X segments --run "$name" > "runs/$name/segments.txt" 2>&1 || true
    $X probe    --run "$name" --docs 64 --batch 2 > "runs/$name/probe.txt" 2>&1 || true
    $X iwae     --run "$name" --samples 1,16,64 --docs 64 --batch 2 > "runs/$name/iwae.txt" 2>&1 || true
    $X generate --run "$name" --docs 32 --doc-len 512 --batch 16 --seed 1 > "runs/$name/gen.txt" 2>&1 \
        && $X score --preset ambiguous --doc-len 512 --bytes "runs/$name/gen_512.bytes" > "runs/$name/gen_score.txt" 2>&1 || true
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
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
    case " $* " in *" --arch bdet "*) $X chunks --run "$name" > "runs/$name/chunks.txt" 2>&1 || true ;; esac
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

# =============================================================================================
# Part 1: Fair, unconfounded Gate G1 revisit on data/synth-ambiguous (12,000 steps, unsupervised)
# Fixes vs. original runs:
#   (1) Weighted SF reward (hpgm_train_cost) matching beta_m/beta_z/free_bits/rate_mu
#   (2) --kl-warmup 0.5 (instead of 0.25, which killed R_z before step-6000 boundary release)
#   (3) --pool-main (v0.2 Section 2.5) and --pool-z (v0.2 Eq. 7 & Section 3.2)
#   (4) Matched generative capacity (main-layers 5 -> 5.77M gen params, ~5.8 MFLOP/B inference,
#       still cheaper at inference than bdet-m5-18k's 6.41 MFLOP/B)
#   (5) Evaluated with IWAE (K=64), Delta_1^z probe, and prior generation quality (exact score)
# =============================================================================================
ensure_lex_ends

COMMON_HPGM="--arch hpgm --data data/synth-ambiguous --enc-layers 1 --post-layers 3 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 --lookahead 8 --ends-from lex-u512 --oracle-until 0.5 --sf-horizon 16 --kl-warmup 0.5 --free-bits 1.0 --batch 4 --steps 12000 --warmup 200 --eval-every 1000 --log-every 100"

# 1A. Same 2-main-layer generative size (3.39M gen params, 4.4 MFLOP/B inference) with fixes:
for sd in 1 2 3; do
    run_hpgm g1-lex-fix-12k-s$sd   $COMMON_HPGM --main-layers 2 --pool-main --seed $sd
done

# 1B. Matched generative capacity (5 main layers, 5.77M gen params, ~5.8 MFLOP/B inference):
for sd in 1 2 3; do
    run_hpgm g1-lex-m5-12k-s$sd    $COMMON_HPGM --main-layers 5 --pool-main --seed $sd
done

# 1C. Full v0.2 (Eq. 7 --pool-z + Section 2.5 --pool-main) at matched generative capacity:
run_hpgm g1-lex-m5-poolz-12k       $COMMON_HPGM --main-layers 5 --pool-main --pool-z --seed 1

# =============================================================================================
# Part 2: Solvable-regime doclex16 comparison (effective batch 4 via --grad-accum 4)
# Previous doclex16 runs used batch 1 and only 2500 steps for flat-full (no model learned lookup).
# =============================================================================================
D16="--data data/synth-doclex16 --batch 1 --grad-accum 4 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --seed 1"
run_std d16-flat-w256-ga4-12k  --arch flat --layers 4 --context 256 $D16
run_std d16-bdet-ga4-12k       --arch bdet --enc-layers 1 --main-layers 2 --dec-layers 1 --window 31 --target-ratio 4 --ratio-weight 0.03 $D16
run_std d16-bdet-m5-ga4-12k    --arch bdet --enc-layers 1 --main-layers 5 --dec-layers 1 --window 31 --target-ratio 4 --ratio-weight 0.03 $D16
run_std d16-flat-full-ga4-12k  --arch flat --layers 4               $D16

if [ -n "$failed" ]; then echo "FAILED:$failed"; exit 1; fi
echo "all jobs done"
