#!/bin/sh
# Direction 7 — Re-Opening the Hierarchy Frontier (H2):
#   Track 7A: 2-level recursive B-det (L=2: bytes -> L1 chunks -> L2 super-chunks -> global main)
#             on doclex64 (64 KiB documents, exact likelihood benchmark), vs 1-level B-det,
#             flat local (W=256, W=1024), and equal-FLOP flat full controls.
#   Track 7B: Curing HPGM continuous-latent collapse (R_z -> 0) via:
#             (1) Discrete Categorical segment latents (--z-cat, Gumbel-Softmax ST, exact KL & IWAE)
#             (2) Persistent minimum-rate floor (--free-bits-end X, exact eval ELBO/IWAE)
#             plus clean 2x2 ablations on ambiguous (B-res, B-strict, from-scratch) and doclex16.
#
# Copy to MyDrive/ahlm/jobs.sh and run via colab/ahlm.ipynb.
# Ordered highest scientific signal first: Stage 1 (doclex64 core), Stage 2 (HPGM R_z cure core),
# Stage 3 (depth, equal-bytes, from-scratch, doclex16, and 3-seed confirmations).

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

# Generate data/synth-doclex64 once (512 train = 32 MiB, 16 val = 1 MiB, 16 test = 1 MiB,
# matching doclex16 total byte sizes) and cache data-synth-doclex64.tar.gz on Drive.
ensure_doclex64() {
    if [ -f data/synth-doclex64/summary.json ]; then return 0; fi
    if [ -f "$DRIVE/data-synth-doclex64.tar.gz" ]; then
        echo "unpacking cached $DRIVE/data-synth-doclex64.tar.gz"
        tar xzf "$DRIVE/data-synth-doclex64.tar.gz" -C data && return 0
    fi
    echo "generating data/synth-doclex64 (64 KiB x 512 train / 16 val / 16 test) $(date +%H:%M:%S)"
    $X gen --preset doclex64 --doc-len 65536 --train-docs 512 --val-docs 16 --test-docs 16 --no-posterior --out data/synth-doclex64 || return 1
    echo "caching data-synth-doclex64.tar.gz to Drive $(date +%H:%M:%S)"
    tar czf /tmp/data-synth-doclex64.tar.gz -C data synth-doclex64 \
        && cp /tmp/data-synth-doclex64.tar.gz "$DRIVE/data-synth-doclex64.tar.gz" \
        && rm -f /tmp/data-synth-doclex64.tar.gz || true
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
    # Full Gate G1 diagnostic suite: segmentation, Delta_1^z probe, exact IWAE (K=64), prior generation + exact score.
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
# STAGE 1: Track 7A Core — 2-level B-det (L=2) on doclex64 (64 KiB, 1 GiB seen)
#   Effective batch = 4 docs x 64 KiB = 256 KiB/step -> 4000 steps = 1 GiB (32 epochs).
#   FLOPs/B (fwd): B-det L=2 (1/1/2/1/1) ~4.93M | Flat W=256 ~6.69M | B-det L=1 (1/2/1) ~8.58M
#                  Flat W=1024 ~7.47M | Flat full ~140.5M (28.5x B-det L=2).
# ==============================================================================
ensure_doclex64 || { echo "FAILED: doclex64 generation"; exit 1; }

D64_BASE="--data data/synth-doclex64 --batch 1 --grad-accum 4 --fp16 --warmup 200 --eval-every 500 --log-every 50 --ckpt-every 500"
D64_BDET2="--arch bdet --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 1 --dec-layers 1 --window 31 --mid-window 31 --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03"
D64_BDET1="--arch bdet --enc-layers 1 --main-layers 2 --dec-layers 1 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03"

# 1. Headline 2-level B-det (seed 1): ~4.93 MFLOP/B fwd, global attention over full 64 KiB
run_std d64-bdet2-11211-s1 $D64_BDET2 $D64_BASE --steps 4000 --seed 1

# 2. Local flat W=256 control (~6.69 MFLOP/B, 1.36x MORE expensive than B-det L=2)
run_std d64-flat-w256-4k --arch flat --layers 4 --context 256 $D64_BASE --steps 4000 --seed 1

# 3. 1-level B-det equal-FLOP control (2300 steps x 8.58 MFLOP/B ~= 4000 steps x 4.93 MFLOP/B)
run_std d64-bdet1-121-eqflop $D64_BDET1 $D64_BASE --steps 2300 --seed 1

# 4. Flat full equal-FLOP control (140 steps x 140.5 MFLOP/B ~= 4000 steps x 4.93 MFLOP/B)
run_std d64-flat-full-eqflop --arch flat --layers 4 --data data/synth-doclex64 --batch 1 --grad-accum 4 --fp16 --steps 140 --warmup 20 --eval-every 70 --log-every 10 --ckpt-every 70 --seed 1

# ==============================================================================
# STAGE 2: Track 7B Core — Curing HPGM R_z Collapse on ambiguous (4 KiB, 12k steps)
#   2x2 ablation isolating discrete categorical codes (--z-cat) and persistent floor (--free-bits-end):
#     h2-cat64-res-12k-s1    : categorical K=64 + free_bits_end=0.25 (B-res)
#     h2-cat64-res-nofbe-12k : categorical K=64 + free_bits_end=0    (pure exact ELBO after warmup)
#     h2-gauss-fbe025-12k    : Gaussian d_z=32  + free_bits_end=0.25 (floor-only ablation)
#     h2-cat64-strict-12k    : categorical K=64 + free_bits_end=0.25 (B-strict bottleneck)
# ==============================================================================
ensure_lex_ends

AMB_HPGM="--arch hpgm --data data/synth-ambiguous --enc-layers 1 --post-layers 3 --main-layers 5 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 --lookahead 8 --ends-from lex-u512 --oracle-until 0.5 --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 --tau-start 1.0 --tau-end 0.3 --batch 4 --fp16 --steps 12000 --warmup 200 --eval-every 1000 --log-every 100"

run_hpgm_amb h2-cat64-res-12k-s1    $AMB_HPGM --z-cat --d-z 64 --pool-main --free-bits-end 0.25 --seed 1
run_hpgm_amb h2-cat64-res-nofbe-12k $AMB_HPGM --z-cat --d-z 64 --pool-main --free-bits-end 0    --seed 1
run_hpgm_amb h2-gauss-fbe025-12k    $AMB_HPGM         --d-z 32 --pool-main --free-bits-end 0.25 --seed 1
run_hpgm_amb h2-cat64-strict-12k    $AMB_HPGM --z-cat --d-z 64 --strict    --free-bits-end 0.25 --seed 1

# ==============================================================================
# STAGE 3: Depth, Equal-Bytes, From-Scratch, doclex16 HPGM, & 3-Seed Confirmations
# ==============================================================================
# 3A. Deeper global L2 stack (main=4 on L2 super-chunks, ~5.39 MFLOP/B)
run_std d64-bdet2-11411-s1 --arch bdet --enc-layers 1 --enc2-layers 1 --main-layers 4 --dec2-layers 1 --dec-layers 1 --window 31 --mid-window 31 --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03 $D64_BASE --steps 4000 --seed 1

# 3B. Equal-bytes (4000 steps) 1-level B-det and Flat W=1024 controls on doclex64
run_std d64-bdet1-121-4k   $D64_BDET1 $D64_BASE --steps 4000 --seed 1
run_std d64-flat-w1024-4k  --arch flat --layers 4 --context 1024 $D64_BASE --steps 4000 --seed 1

# 3C. Categorical HPGM from scratch (no warm-start ends) on ambiguous
run_hpgm_amb h2-cat64-scratch-12k --arch hpgm --data data/synth-ambiguous --z-cat --d-z 64 --pool-main \
    --enc-layers 1 --post-layers 3 --main-layers 5 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 \
    --lookahead 8 --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25 --tau-start 1.0 --tau-end 0.3 \
    --batch 4 --fp16 --steps 12000 --warmup 200 --eval-every 1000 --log-every 100 --seed 1

# 3D. Categorical HPGM on doclex16 (16 KiB, effective batch 4)
if [ ! -f "$DRIVE_RUNS/d16-hpgm-cat64-ent-12k/summary.json" ]; then
    if ensure_d16_ent_ends; then
        run_hpgm_d16 d16-hpgm-cat64-ent-12k \
            --arch hpgm --z-cat --d-z 64 --pool-main --data data/synth-doclex16 \
            --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 \
            --window 4 --post-window 31 --dec-window 4 --lookahead 8 \
            --ends-from d16-flat-w256-ga4-12k --oracle-until 0.3 \
            --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25 \
            --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --seed 1
    else
        echo "note: d16-flat-w256-ga4-12k not on Drive; running d16-hpgm-cat64-ent-12k from scratch"
        run_hpgm_d16 d16-hpgm-cat64-ent-12k \
            --arch hpgm --z-cat --d-z 64 --pool-main --data data/synth-doclex16 \
            --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 \
            --window 4 --post-window 31 --dec-window 4 --lookahead 8 \
            --sf-horizon 16 --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25 \
            --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --seed 1
    fi
else
    echo "skip d16-hpgm-cat64-ent-12k"
fi

# 3E. 3-seed confirmations of the two headline architectures
for sd in 2 3; do
    run_std d64-bdet2-11211-s$sd $D64_BDET2 $D64_BASE --steps 4000 --seed $sd
done
for sd in 2 3; do
    run_hpgm_amb h2-cat64-res-12k-s$sd $AMB_HPGM --z-cat --d-z 64 --pool-main --free-bits-end 0.25 --seed $sd
done

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all H2 frontier jobs done"
