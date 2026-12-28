#!/bin/sh
# N45a — Causal Segment Mean-Pooling (`--pool-main`) in B-det (L=1 & L=2) on Real 16-32 KiB Natural Text
#
# Tests transferring HPGM's causal segment mean-pooling into B-det across 6 focused Colab L4 runs
# (apples-to-apples against N44/N44b on the exact same 16 KiB & 32 KiB PG-19 Books and Python Code corpora):
#   Part 1 — Clean Track 1 vs Track 2 Attribution (`16 KiB` Code & Books, L=1 B-det + `--pool-main`):
#     1. `n45a-code16-bdet1-pool`             : L=1 B-det + `--pool-main` (isolates pooling vs discrete z against N44 bdet1 1.4523 & N44b HPGM 1.0714)
#     2. `n45a-books16-bdet1-pool`            : L=1 B-det + `--pool-main` (isolates pooling vs discrete z against N44 bdet1 1.6757 & N44b HPGM 1.6066)
#   Part 2 — Pooled Asymmetric L=2 B-det on Real `32 KiB` PG-19 Books & Python Code:
#     3. `n45a-books32-bdet2-dw128-pool`      : L=2 B-det + `--dec-window 128 --pool-main` (~5.2 MF/B; beats Flat W=1024 1.6017 overall?)
#     4. `n45a-code32-bdet2-pool`             : L=2 B-det + `--pool-main` (pure pooling ablation vs N44 bdet2 1.0853)
#     5. `n45a-code32-bdet2-dw128-mw64-pool`  : L=2 B-det + `--dec-window 128 --mid-window 64 --pool-main` (~4.9 MF/B; vs N44b 0.9705)
#     6. `n45a-code32-bdet2-dw256-mw64-pool`  : L=2 B-det + `--dec-window 256 --mid-window 64 --pool-main` (~5.1 MF/B, -32% vs Flat W=1024 0.8934!)
#
# Every run auto-skips if `$DRIVE_RUNS/$name/summary.json` exists and auto-resumes from `ckpt.bin` on Drive.
# Copy `ahlm-src.tar.gz` and this file (as `jobs.sh`) to `MyDrive/ahlm/` and run `colab/ahlm.ipynb`.

X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
OOD_CACHE=/content/cache_ood
if [ -L runs ]; then rm runs; fi
mkdir -p runs data "$OOD_CACHE"
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

copy_run() {
    mkdir -p "$DRIVE_RUNS/$1" || return 1
    for f in runs/$1/*; do
        case "$f" in
            */summary.json|*/ckpt.bin|*/.synced*|*/train.ends) ;;
            *) cp -r "$f" "$DRIVE_RUNS/$1/" || return 1 ;;
        esac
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
    echo "FAIL $1 (runs/$1.log)"; tail -25 "runs/$1.log"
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

fetch_run_params() {
    r=$1
    [ -f "runs/$r/params.bin" ] && [ -f "runs/$r/summary.json" ] && return 0
    if [ -f "$DRIVE_RUNS/$r/params.bin" ] && [ -f "$DRIVE_RUNS/$r/summary.json" ]; then
        mkdir -p "runs/$r" && cp "$DRIVE_RUNS/$r/params.bin" "$DRIVE_RUNS/$r/summary.json" "runs/$r/"
        return 0
    fi
    return 1
}

ensure_long_data() {
    src=$1; dlen=$2; hdr=$3; out=$4
    if [ -f "$out/summary.json" ]; then return 0; fi
    echo "building $out (source=$src, doc_len=$dlen) $(date +%H:%M:%S)"
    python3 scripts/build_n44_longctx.py --source "$src" --out "$out" --cache-dir "$OOD_CACHE" \
        --doc-len "$dlen" --header-bytes "$hdr" --train-docs 2048 --val-docs 32 --test-docs 32 --data-seed 1
}

run_train_std() {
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
    case " $* " in *" --arch bdet "*) $X chunks --run "$name" --batch 1 --fp16 > "runs/$name/chunks.txt" 2>&1 || true ;; esac
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

eval_gen_vs_ref() {
    name=$1; ref_flat=$2
    fetch_run_params "$name" || return 0
    if [ ! -f "$DRIVE_RUNS/$name/gen_512.bytes" ]; then
        $X generate --run "$name" --docs 16 --doc-len 512 --batch 4 --seed 1 --fp16 --out "runs/$name/gen_512.bytes" >> "runs/$name.log" 2>&1 || true
        if [ -n "$ref_flat" ] && fetch_run_params "$ref_flat" && [ -f "runs/$name/gen_512.bytes" ]; then
            $X eval --run "$ref_flat" --bytes "runs/$name/gen_512.bytes" --doc-len 512 --batch 4 --fp16 >> "runs/$name.log" 2>&1 || true
        fi
        cp "runs/$name/gen_512.bytes" "$DRIVE_RUNS/$name/" 2>/dev/null || true
        cp "runs/$name.log" "$DRIVE_RUNS/" 2>/dev/null || true
    fi
}

# Shared presets (d=256, H=8, ff=1024; exact apples-to-apples match to N44/N44b)
BDET1_CFG="--arch bdet --enc-layers 1 --main-layers 2 --dec-layers 1 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03"
BDET2_CFG="--arch bdet --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 1 --dec-layers 1 --window 31 --mid-window 31 --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03"

# ==============================================================================
# PART 1: Clean Pooling Attribution on 16 KiB Code & Books (L=1 B-det + pool_main)
# ==============================================================================
if ensure_long_data code 16384 2048 data/nt-long16-code; then
    C16_BASE="--data data/nt-long16-code --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n45a-code16-bdet1-pool $BDET1_CFG --pool-main $C16_BASE --seed 1
    eval_gen_vs_ref n45a-code16-bdet1-pool n44-code16-flat-w256
else
    failed="$failed nt-long16-code"
fi

if ensure_long_data books 16384 2048 data/nt-long16-books; then
    B16_BASE="--data data/nt-long16-books --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n45a-books16-bdet1-pool $BDET1_CFG --pool-main $B16_BASE --seed 1
    eval_gen_vs_ref n45a-books16-bdet1-pool n44-books16-flat-w256
else
    failed="$failed nt-long16-books"
fi

# ==============================================================================
# PART 2: Pooled Asymmetric L=2 B-det on Real 32 KiB PG-19 Books & Python Code
# ==============================================================================
if ensure_long_data books 32768 4096 data/nt-long32-books; then
    B32_BASE="--data data/nt-long32-books --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n45a-books32-bdet2-dw128-pool $BDET2_CFG --dec-window 128 --pool-main $B32_BASE --seed 1
else
    failed="$failed nt-long32-books"
fi

if ensure_long_data code 32768 4096 data/nt-long32-code; then
    C32_BASE="--data data/nt-long32-code --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n45a-code32-bdet2-pool            $BDET2_CFG --pool-main $C32_BASE --seed 1
    run_train_std n45a-code32-bdet2-dw128-mw64-pool $BDET2_CFG --dec-window 128 --mid-window 64 --pool-main $C32_BASE --seed 1
    run_train_std n45a-code32-bdet2-dw256-mw64-pool $BDET2_CFG --dec-window 256 --mid-window 64 --pool-main $C32_BASE --seed 1
else
    failed="$failed nt-long32-code"
fi

# ==============================================================================
# Final Consolidated Reports
# ==============================================================================
python3 scripts/eval_n44_longctx.py --runs-dir "$DRIVE_RUNS" --prefix n45a- --json "$DRIVE_RUNS/n45a_summary.json" | tee "$DRIVE_RUNS/n45a_summary.md" || true

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N45a pooled B-det jobs done!"
