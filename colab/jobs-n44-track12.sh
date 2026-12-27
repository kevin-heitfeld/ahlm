#!/bin/sh
# N44 — Unifying Track 1 & Track 2 on Real Long-Context Data
#
# Tests both pillars of Direction 2 with controlled equal-budget comparisons on Colab L4:
#   Part 1 — Closing `doclex32` L2 + L1 FastMem credit-assignment gap (~25 min):
#     1. `n44-d32-bdet2-l1fm64-curric`    : L2 B-det + 64-bank L1 FastMem + intra-doc reset curriculum (`256->512->1024->2048->4096->0`)
#   Part 2 — Discrete `--z-cat` HPGM on Real Natural UTF-8 Code (`16 KiB`, ~35 min):
#     2. `n44-code16-flat-w256`           : Flat W=256 baseline + causal entropy-rise warm-start ends + reference sample scorer
#     3. `n44-code16-bdet1`               : Matched 1-level B-det baseline + prior sample generation
#     4. `n44-code16-hpgm-cat64`          : Discrete `--z-cat` K=64 HPGM (`--free-bits-end 0.25 --sf-no-fb-tax --pool-main`) + segments/codebook/probe/IWAE/generate
#   Part 3 — Real 32 KiB Long-Context Python Code (`data/nt-long32-code`, ~90 min):
#     5. `n44-code32-flat-w256`           : Flat W=256 (6.69 MF/B)
#     6. `n44-code32-flat-w1024`          : Flat W=1024 (7.47 MF/B)
#     7. `n44-code32-bdet1`               : 1-level B-det (~4 B/c1, ~6.9 MF/B)
#     8. `n44-code32-bdet2`               : 2-level B-det (4x4 ~16 B/c2, ~4.8 MF/B)
#     9. `n44-code32-bdet2-l1fm64-curric` : Flagship L2 Global + 64-bank L1 FastMem + intra-doc reset curriculum
#   Part 4 — Real 32 KiB Long-Context PG-19 Books (`data/nt-long32-books`, ~60 min):
#    10. `n44-books32-flat-w1024`         : Flat W=1024
#    11. `n44-books32-bdet1`              : 1-level B-det
#    12. `n44-books32-bdet2-l1fm64-curric`: Flagship L2 Global + 64-bank L1 FastMem + intra-doc reset curriculum
#   Part 5 — Discrete `--z-cat` HPGM on Real Natural UTF-8 PG-19 Books (`16 KiB`, ~35 min):
#    13. `n44-books16-flat-w256`          : Flat W=256 + entropy-rise ends + reference sample scorer
#    14. `n44-books16-bdet1`              : Matched 1-level B-det baseline + prior sample generation
#    15. `n44-books16-hpgm-cat64`         : Discrete `--z-cat` K=64 HPGM + segments/codebook/probe/IWAE/generate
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

ensure_doclex32() {
    if [ -f data/synth-doclex32/summary.json ]; then return 0; fi
    if [ -f "$DRIVE_ROOT/data-synth-doclex32.tar.gz" ]; then
        echo "unpacking cached $DRIVE_ROOT/data-synth-doclex32.tar.gz"
        tar xzf "$DRIVE_ROOT/data-synth-doclex32.tar.gz" -C data && return 0
    fi
    echo "generating data/synth-doclex32 $(date +%H:%M:%S)"
    $X gen --preset doclex32 --doc-len 32768 --train-docs 2048 --val-docs 32 --test-docs 32 --no-posterior --out data/synth-doclex32
}

ensure_long_data() {
    src=$1; dlen=$2; hdr=$3; out=$4
    if [ -f "$out/summary.json" ]; then return 0; fi
    echo "building $out (source=$src, doc_len=$dlen) $(date +%H:%M:%S)"
    python3 scripts/build_n44_longctx.py --source "$src" --out "$out" --cache-dir "$OOD_CACHE" \
        --doc-len "$dlen" --header-bytes "$hdr" --train-docs 2048 --val-docs 32 --test-docs 32 --data-seed 1
}

ensure_ent_ends() {
    flat_run=$1
    [ -f "runs/$flat_run/train.ends" ] && [ -f "runs/$flat_run/val.ends" ] && return 0
    fetch_run_params "$flat_run" || return 1
    echo "computing entropy-rise ends from $flat_run $(date +%H:%M:%S)"
    $X entropy --run "$flat_run" --rule rise --rate 0.25 --batch 1 --fp16 >> "runs/$flat_run.log" 2>&1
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

run_train_hpgm() {
    name=$1; ref_flat=$2; shift 2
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
    $X segments --run "$name" --batch 1 --fp16 > "runs/$name/segments.txt" 2>&1 || true
    $X probe --run "$name" --batch 1 --fp16 > "runs/$name/probe.txt" 2>&1 || true
    $X iwae --run "$name" --samples 1,16,64 --docs 16 --batch 1 --fp16 >> "runs/$name.log" 2>&1 || true
    $X generate --run "$name" --docs 16 --doc-len 512 --batch 4 --seed 1 --fp16 --out "runs/$name/gen_512.bytes" >> "runs/$name.log" 2>&1 || true
    if [ -n "$ref_flat" ] && fetch_run_params "$ref_flat" && [ -f "runs/$name/gen_512.bytes" ]; then
        $X eval --run "$ref_flat" --bytes "runs/$name/gen_512.bytes" --doc-len 512 --batch 4 --fp16 >> "runs/$name.log" 2>&1 || true
    fi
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

# Shared architecture presets (d=256, H=8, ff=1024; exact match to doclex16/32 benchmarks)
BDET1_CFG="--arch bdet --enc-layers 1 --main-layers 2 --dec-layers 1 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03"
BDET2_CFG="--arch bdet --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 1 --dec-layers 1 --window 31 --mid-window 31 --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03"
L1FM64_CURRIC="--mem-heads 64 --mem-topk 2 --mem-dk 32 --mem-dv 16 --mem-soft-norm --mem-bal 0.005 --mem-write-l1 0.0 --mem-bb -1.0 --mem-reset-sched 256,512,1024,2048,4096,0"
HPGM_CAT64="--arch hpgm --z-cat --d-z 64 --pool-main --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 --lookahead 8 --sf-horizon 16 --sf-no-fb-tax --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25"

# ==============================================================================
# PART 1 (~25 min): Closing doclex32 L2 B-det + L1 FastMem Intra-Doc Reset Curriculum
# ==============================================================================
if ensure_doclex32; then
    D32_BASE="--data data/synth-doclex32 --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n44-d32-bdet2-l1fm64-curric $BDET2_CFG $L1FM64_CURRIC $D32_BASE --seed 1
else
    failed="$failed doclex32"
fi

# ==============================================================================
# PART 2 (~35 min): Discrete `--z-cat` HPGM vs B-det vs Flat on Real 16 KiB Python Code
# ==============================================================================
if ensure_long_data code 16384 2048 data/nt-long16-code; then
    C16_BASE="--data data/nt-long16-code --batch 1 --grad-accum 4 --fp16 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n44-code16-flat-w256 --arch flat --context 256 $C16_BASE --steps 6000 --seed 1
    run_train_std n44-code16-bdet1 $BDET1_CFG $C16_BASE --steps 12000 --seed 1
    eval_gen_vs_ref n44-code16-bdet1 n44-code16-flat-w256
    eval_gen_vs_ref n44-code16-flat-w256 n44-code16-flat-w256
    if ensure_ent_ends n44-code16-flat-w256; then
        run_train_hpgm n44-code16-hpgm-cat64 n44-code16-flat-w256 \
            $HPGM_CAT64 --ends-from n44-code16-flat-w256 --oracle-until 0.3 $C16_BASE --steps 12000 --seed 1
    else
        echo "warn: entropy ends unavailable for code16; skipping HPGM"
        failed="$failed code16-ends"
    fi
else
    failed="$failed nt-long16-code"
fi

# ==============================================================================
# PART 3 (~90 min): Real 32 KiB Long-Context Python Code — Flat vs L1 vs L2 vs L2+L1FM
# ==============================================================================
if ensure_long_data code 32768 4096 data/nt-long32-code; then
    C32_BASE="--data data/nt-long32-code --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n44-code32-flat-w256  --arch flat --context 256  $C32_BASE --seed 1
    run_train_std n44-code32-flat-w1024 --arch flat --context 1024 $C32_BASE --seed 1
    run_train_std n44-code32-bdet1      $BDET1_CFG $C32_BASE --seed 1
    run_train_std n44-code32-bdet2      $BDET2_CFG $C32_BASE --seed 1
    run_train_std n44-code32-bdet2-l1fm64-curric $BDET2_CFG $L1FM64_CURRIC $C32_BASE --seed 1
else
    failed="$failed nt-long32-code"
fi

# ==============================================================================
# PART 4 (~60 min): Real 32 KiB Long-Context PG-19 Books — Flat vs L1 vs L2+L1FM
# ==============================================================================
if ensure_long_data books 32768 4096 data/nt-long32-books; then
    B32_BASE="--data data/nt-long32-books --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n44-books32-flat-w1024 --arch flat --context 1024 $B32_BASE --seed 1
    run_train_std n44-books32-bdet1      $BDET1_CFG $B32_BASE --seed 1
    run_train_std n44-books32-bdet2-l1fm64-curric $BDET2_CFG $L1FM64_CURRIC $B32_BASE --seed 1
else
    failed="$failed nt-long32-books"
fi

# ==============================================================================
# PART 5 (~35 min): Discrete `--z-cat` HPGM vs B-det vs Flat on Real 16 KiB PG-19 Books
# ==============================================================================
if ensure_long_data books 16384 2048 data/nt-long16-books; then
    B16_BASE="--data data/nt-long16-books --batch 1 --grad-accum 4 --fp16 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n44-books16-flat-w256 --arch flat --context 256 $B16_BASE --steps 6000 --seed 1
    run_train_std n44-books16-bdet1 $BDET1_CFG $B16_BASE --steps 12000 --seed 1
    eval_gen_vs_ref n44-books16-bdet1 n44-books16-flat-w256
    eval_gen_vs_ref n44-books16-flat-w256 n44-books16-flat-w256
    if ensure_ent_ends n44-books16-flat-w256; then
        run_train_hpgm n44-books16-hpgm-cat64 n44-books16-flat-w256 \
            $HPGM_CAT64 --ends-from n44-books16-flat-w256 --oracle-until 0.3 $B16_BASE --steps 12000 --seed 1
    else
        echo "warn: entropy ends unavailable for books16; skipping HPGM"
        failed="$failed books16-ends"
    fi
else
    failed="$failed nt-long16-books"
fi

# ==============================================================================
# Final Consolidated Report
# ==============================================================================
python3 scripts/eval_n44_longctx.py --runs-dir "$DRIVE_RUNS" --prefix n44- --json "$DRIVE_RUNS/n44_summary.json" | tee "$DRIVE_RUNS/n44_summary.md" || true

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N44 Track 1+2 jobs done!"
