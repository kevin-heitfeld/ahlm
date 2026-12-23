#!/bin/sh
# Direction 7 — Round 2 (H2 Follow-Up):
#   Stage 1: 3-seed confirmation + extensions of the h2-gauss-fbe025 Gate G1 breakthrough on ambiguous
#            (seeds 2 & 3 of B-res fbe=0.25, B-strict fbe=0.25, and from-scratch fbe=0.25).
#   Stage 2: Fixed discrete categorical HPGM (--z-cat v2, after hpgm_uniform u=1.0f clamp fix)
#            on ambiguous (B-res fbe=0.25, B-res fbe=0, B-strict fbe=0.25).
#   Stage 3: Non-collapsing HPGM on doclex16 (16 KiB): Gaussian fbe=0.25 and fixed cat64 v2.
#   Stage 4: Crossing the long-range lookup transition with 2-level B-det (L=2) on doclex32
#            (32 KiB, 2048 train docs = 64 MiB, 32 val docs = 1 MiB, 12,000 steps, eff. batch 4)
#            vs 1-level B-det, Flat W=1024, Flat W=256, and 3-seed confirmation of B-det L=2.
#
# Copy to MyDrive/ahlm/jobs.sh and run via colab/ahlm.ipynb.

X=./zig-out/bin/ahlm-bench
DRIVE=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE/runs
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
    echo "FAIL $1 (runs/$1.log)"; tail -10 "runs/$1.log"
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

# Generate data/synth-doclex32 once (2048 train = 64 MiB, 32 val = 1 MiB, 32 test = 1 MiB)
# and cache data-synth-doclex32.tar.gz on Drive for future Colab sessions.
ensure_doclex32() {
    if [ -f data/synth-doclex32/summary.json ]; then return 0; fi
    if [ -f "$DRIVE/data-synth-doclex32.tar.gz" ]; then
        echo "unpacking cached $DRIVE/data-synth-doclex32.tar.gz"
        tar xzf "$DRIVE/data-synth-doclex32.tar.gz" -C data && return 0
    fi
    echo "generating data/synth-doclex32 (32 KiB x 2048 train / 32 val / 32 test) $(date +%H:%M:%S)"
    $X gen --preset doclex32 --doc-len 32768 --train-docs 2048 --val-docs 32 --test-docs 32 --no-posterior --out data/synth-doclex32 || return 1
    echo "caching data-synth-doclex32.tar.gz to Drive $(date +%H:%M:%S)"
    tar czf /tmp/data-synth-doclex32.tar.gz -C data synth-doclex32 \
        && cp /tmp/data-synth-doclex32.tar.gz "$DRIVE/data-synth-doclex32.tar.gz" \
        && rm -f /tmp/data-synth-doclex32.tar.gz || true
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

# Ensure causal entropy warm-start ends exist for doclex16 if d16-flat-w256-ga4-12k is on Drive.
ensure_d16_ent_ends() {
    ENT_RUN=d16-flat-w256-ga4-12k
    if [ -f "runs/$ENT_RUN/train.ends" ] && [ -f "runs/$ENT_RUN/val.ends" ]; then return 0; fi
    mkdir -p "runs/$ENT_RUN"
    if [ -f "$DRIVE_RUNS/$ENT_RUN/train.ends" ] && [ -f "$DRIVE_RUNS/$ENT_RUN/val.ends" ]; then
        cp "$DRIVE_RUNS/$ENT_RUN/train.ends" "$DRIVE_RUNS/$ENT_RUN/val.ends" "runs/$ENT_RUN/"
        return 0
    fi
    if [ -f "$DRIVE_RUNS/$ENT_RUN/summary.json" ] && [ -f "$DRIVE_RUNS/$ENT_RUN/params.bin" ]; then
        cp "$DRIVE_RUNS/$ENT_RUN/summary.json" "$DRIVE_RUNS/$ENT_RUN/params.bin" "runs/$ENT_RUN/" || return 1
        $X entropy --run "$ENT_RUN" --rule rise --rate 0.25 --batch 1 > "runs/$ENT_RUN/entropy.txt" 2>&1 || return 1
        cp "runs/$ENT_RUN/train.ends" "runs/$ENT_RUN/val.ends" "runs/$ENT_RUN/entropy.txt" "$DRIVE_RUNS/$ENT_RUN/" || true
        return 0
    fi
    return 1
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

run_hpgm_amb() {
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
    $X segments --run "$name" > "runs/$name/segments.txt" 2>&1 || true
    $X probe    --run "$name" --docs 64 --batch 2 > "runs/$name/probe.txt" 2>&1 || true
    $X iwae     --run "$name" --samples 1,16,64 --docs 64 --batch 2 > "runs/$name/iwae.txt" 2>&1 || true
    $X generate --run "$name" --docs 32 --doc-len 512 --batch 16 --seed 1 > "runs/$name/gen.txt" 2>&1 \
        && $X score --preset ambiguous --doc-len 512 --bytes "runs/$name/gen_512.bytes" > "runs/$name/gen_score.txt" 2>&1 || true
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

run_hpgm_d16() {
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
# STAGE 1: 3-Seed Confirmation & Extensions of h2-gauss-fbe025 (Gate G1 Breakthrough)
#   Seed 1 already done: val ELBO 1.3167, IWAE K=64 1.3132, R_z 0.1199, Delta_1^z +0.3251, F1 0.920
# ==============================================================================
ensure_lex_ends

AMB_HPGM="--arch hpgm --data data/synth-ambiguous --enc-layers 1 --post-layers 3 --main-layers 5 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 --lookahead 8 --ends-from lex-u512 --oracle-until 0.5 --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 --tau-start 1.0 --tau-end 0.3 --batch 4 --fp16 --steps 12000 --warmup 200 --eval-every 1000 --log-every 100"

# 1A. Seeds 2 & 3 of h2-gauss-fbe025-12k (completes 3-seed Gate G1 proof with active R_z > 0)
for sd in 2 3; do
    run_hpgm_amb h2-gauss-fbe025-12k-s$sd $AMB_HPGM --d-z 32 --pool-main --free-bits-end 0.25 --seed $sd
done

# 1B. B-strict with persistent free-bits floor (tests whether fbe=0.25 unlocks B-strict without collapse)
run_hpgm_amb h2-gauss-strict-fbe025-12k $AMB_HPGM --d-z 32 --strict --free-bits-end 0.25 --seed 1

# 1C. From-scratch Gaussian B-res with persistent free-bits floor (no warm-start ends)
run_hpgm_amb h2-gauss-fbe025-scratch-12k --arch hpgm --data data/synth-ambiguous --d-z 32 --pool-main \
    --enc-layers 1 --post-layers 3 --main-layers 5 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 \
    --lookahead 8 --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25 --tau-start 1.0 --tau-end 0.3 \
    --batch 4 --fp16 --steps 12000 --warmup 200 --eval-every 1000 --log-every 100 --seed 1

# ==============================================================================
# STAGE 2: Fixed Discrete Categorical HPGM (--z-cat v2, hpgm_uniform u=1.0f fix)
#   Fresh run names (*-v2-*) so Drive skips don't collide with Round 1 NaN runs.
# ==============================================================================
run_hpgm_amb h2-cat64-v2-res-12k-s1    $AMB_HPGM --z-cat --d-z 64 --pool-main --free-bits-end 0.25 --seed 1
run_hpgm_amb h2-cat64-v2-res-nofbe-12k $AMB_HPGM --z-cat --d-z 64 --pool-main --free-bits-end 0    --seed 1
run_hpgm_amb h2-cat64-v2-strict-12k    $AMB_HPGM --z-cat --d-z 64 --strict    --free-bits-end 0.25 --seed 1

# ==============================================================================
# STAGE 3: Non-Collapsing HPGM on doclex16 (16 KiB, effective batch 4)
# ==============================================================================
D16_HPGM_BASE="--arch hpgm --data data/synth-doclex16 --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 --lookahead 8 --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25 --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --seed 1"
D16_ENT_OPT=""
if ensure_d16_ent_ends; then
    D16_ENT_OPT="--ends-from d16-flat-w256-ga4-12k --oracle-until 0.3"
else
    echo "note: d16-flat-w256-ga4-12k ends unavailable; running doclex16 HPGM from scratch"
fi

run_hpgm_d16 d16-hpgm-gauss-fbe025-12k $D16_HPGM_BASE $D16_ENT_OPT --d-z 32 --pool-main
run_hpgm_d16 d16-hpgm-cat64-v2-ent-12k $D16_HPGM_BASE $D16_ENT_OPT --z-cat --d-z 64 --pool-main

# ==============================================================================
# STAGE 4: 2-Level B-det (L=2) Lookup Crossover on doclex32 (32 KiB, 2048 docs, 12k steps)
#   Matches doclex16's 2048 unique train docs and 12,000 optimizer updates while pushing to 32 KiB:
#     B-det L=2 (1/1/2/1/1): ~4.74 MFLOP/B fwd (36% cheaper than Flat W=1024, 15x cheaper than Flat full)
#     B-det L=1 (1/2/1)    : ~6.44 MFLOP/B fwd
#     Flat W=256 / W=1024  : 6.69 / 7.47 MFLOP/B fwd
# ==============================================================================
ensure_doclex32 || { echo "FAILED: doclex32 generation"; exit 1; }

D32_BASE="--data data/synth-doclex32 --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
D32_BDET2="--arch bdet --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 1 --dec-layers 1 --window 31 --mid-window 31 --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03"
D32_BDET1="--arch bdet --enc-layers 1 --main-layers 2 --dec-layers 1 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03"

run_std d32-bdet2-11211-12k-s1 $D32_BDET2 $D32_BASE --seed 1
run_std d32-flat-w1024-12k     --arch flat --layers 4 --context 1024 $D32_BASE --seed 1
run_std d32-flat-w256-12k      --arch flat --layers 4 --context 256  $D32_BASE --seed 1
run_std d32-bdet1-121-12k      $D32_BDET1 $D32_BASE --seed 1

# 3-seed confirmation of 2-level B-det on doclex32
for sd in 2 3; do
    run_std d32-bdet2-11211-12k-s$sd $D32_BDET2 $D32_BASE --seed $sd
done

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all H2 round-2 jobs done"
