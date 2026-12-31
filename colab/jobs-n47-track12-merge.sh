#!/bin/sh
# N47 — Track 1 + Track 2 Backbone Merge & Fast HPGM Throughput/Scale Suite
#
# Tests two decisive milestones on 1x Colab L4 (every stage auto-skips if `$DRIVE_RUNS/$name/summary.json`
# exists and auto-resumes via Drive `ckpt.bin`):
#
#   Part 1 — Fast HPGM Throughput & Scale Verification (Real 32 KiB & 16 KiB PG-19 Books):
#     1. `n47-books32-hpgm-fast-d256-k64`  : Exact apples-to-apples 32 KiB PG-19 Books run vs N45b
#        (`n45b-books32-hpgm-cat64-bal05`: 206 kB/s, 1.5727 ELBO) with N47 parallel chunked scan,
#        segment-packed forward/backward, and O(T) KV-cached prior generation (+ `--profile 5`).
#     2. `n47-books16-bdet2-d512-pgate`    : Scaled `d=512` L=2 `B-det+pgate` control on 16 KiB PG-19 Books.
#     3. `n47-books16-hpgm-d512-k128`      : Scaled `d=512` balanced discrete `HPGM` (`K=128` codes, `bal=0.5`)
#        on 16 KiB PG-19 Books — tests if discrete HPGM keeps its prose advantage at 2x width.
#
#   Part 2 — Unified Track 1 + Track 2 Head-to-Head on Multi-Domain WorldStream (`FastMem` + `SlowMoE`):
#     All 3 backbones matched at `d=384, H=6 (D=64), ff=1536`, `127 KB` routed int8 `FastMem` (`248H, top2`),
#     `3 x 64E x top2 x 128` `SlowMoE` (`topic_ema=0.02`), trained for `24,000` steps on the exact same
#     leak-free 10-domain WorldStream package (`nt-n47-multimix-120k`, `120k` paired `4,096 B` windows):
#     4. `n47-cls-bdet1-d384-pgate-fm-moe64` : Control (L=1 `B-det+pgate` + L1 `FastMem` + L1 `SlowMoE`, N46 arch).
#     5. `n47-cls-bdet2-d384-pgate-fm-moe64` : Unification A (L=2 `B-det+pgate` + L2 phrase-level `FastMem` + `SlowMoE`).
#     6. `n47-cls-hpgm-d384-cat64-fm-moe64`  : Unification B (`HPGM` `z_cat K=64` + segment `FastMem` + `SlowMoE`).
#
#   Part 3 — Online Continual-Learning & Recall Verification (Unseen EnWiki 256w `nt-enwiki-n17`):
#     7. `n47-online-bdet1-enwiki256`        : L1 `B-det+pgate` CLS online consolidation + recall control.
#     8. `n47-online-bdet2-enwiki256`        : L2 `B-det+pgate` phrase-level CLS online consolidation + recall.
#
# Copy `ahlm-src.tar.gz` and this file (as `jobs.sh`) to `MyDrive/ahlm/` and run `colab/ahlm.ipynb`.

X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
if [ -L runs ]; then rm runs; fi
mkdir -p runs data "$ENWIKI_CACHE" "$OOD_CACHE"
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

copy_run() {
    mkdir -p "$DRIVE_RUNS/$1" || return 1
    for f in runs/$1/*; do
        case "$f" in
            */summary.json|*/params_final.bin|*/m_final.bin|*/addon_final.bin|*/ckpt.bin|*/.synced*|*/train.ends) ;;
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
        if [ -f "runs/$n/best_params.bin" ]; then
            cp "runs/$n/best_params.bin" "$DRIVE_RUNS/$n/best_params.tmp" && mv "$DRIVE_RUNS/$n/best_params.tmp" "$DRIVE_RUNS/$n/best_params.bin"
        fi
        mv "runs/$n/.synced.new" "runs/$n/.synced"
    fi
}

fetch_run_params() {
    r=$1
    [ -f "runs/$r/params.bin" ] && [ -f "runs/$r/summary.json" ] && return 0
    for root in "$DRIVE_RUNS" "$DRIVE_ARCHIVE_RUNS"; do
        if [ -f "$root/$r/params.bin" ] && [ -f "$root/$r/summary.json" ]; then
            mkdir -p "runs/$r" && cp "$root/$r/params.bin" "$root/$r/summary.json" "runs/$r/"
            [ -f "$root/$r/best_params.bin" ] && cp "$root/$r/best_params.bin" "runs/$r/"
            return 0
        fi
    done
    return 1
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
            cp "$DRIVE_RUNS/$name/best_params.bin" "runs/$name/" 2>/dev/null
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
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

run_train_hpgm() {
    name=$1; ref_flat=$2; do_gen=$3; shift 3
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
            cp "$DRIVE_RUNS/$name/best_params.bin" "runs/$name/" 2>/dev/null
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
    if [ "$do_gen" = "1" ]; then
        $X generate --run "$name" --docs 16 --doc-len 512 --batch 4 --seed 1 --fp16 --out "runs/$name/gen_512.bytes" >> "runs/$name.log" 2>&1 || true
        if [ -n "$ref_flat" ] && fetch_run_params "$ref_flat" && [ -f "runs/$name/gen_512.bytes" ]; then
            $X eval --run "$ref_flat" --bytes "runs/$name/gen_512.bytes" --doc-len 512 --batch 4 --fp16 >> "runs/$name.log" 2>&1 || true
        fi
    fi
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

# ==============================================================================
# PART 1: Fast HPGM Throughput & d=512 Scale Verification (PG-19 Books)
# ==============================================================================
HPGM_CORE="--arch hpgm --z-cat --z-cat-bal 0.5 --pool-main --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 --window 4 --post-window 31 --dec-window 4 --lookahead 8 --sf-horizon 16 --sf-no-fb-tax --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25"

if ensure_long_data books 32768 4096 data/nt-long32-books; then
    B32_BASE="--data data/nt-long32-books --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000 --profile 5"
    if ensure_ent_ends n44-books32-flat-w1024; then
        run_train_hpgm n47-books32-hpgm-fast-d256-k64 n44-books32-flat-w1024 1 \
            $HPGM_CORE --d-model 256 --heads 8 --d-ff 1024 --d-z 64 --ends-from n44-books32-flat-w1024 --oracle-until 0.3 $B32_BASE --seed 1
    else
        run_train_hpgm n47-books32-hpgm-fast-d256-k64 "" 1 \
            $HPGM_CORE --d-model 256 --heads 8 --d-ff 1024 --d-z 64 --target-rate 0.25 $B32_BASE --seed 1
    fi
else
    failed="$failed nt-long32-books"
fi

if ensure_long_data books 16384 2048 data/nt-long16-books; then
    B16_BASE="--data data/nt-long16-books --batch 1 --grad-accum 4 --fp16 --steps 10000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    run_train_std n47-books16-bdet2-d512-pgate \
        --arch bdet --d-model 512 --heads 8 --d-ff 2048 \
        --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 1 --dec-layers 1 \
        --window 31 --mid-window 64 --dec-window 128 --pool-gate \
        --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03 \
        $B16_BASE --seed 1
    if ensure_ent_ends n44-books16-flat-w256; then
        run_train_hpgm n47-books16-hpgm-d512-k128 n44-books16-flat-w256 1 \
            $HPGM_CORE --d-model 512 --heads 8 --d-ff 2048 --d-z 128 --ends-from n44-books16-flat-w256 --oracle-until 0.3 $B16_BASE --seed 1
    else
        run_train_hpgm n47-books16-hpgm-d512-k128 "" 1 \
            $HPGM_CORE --d-model 512 --heads 8 --d-ff 2048 --d-z 128 --target-rate 0.25 $B16_BASE --seed 1
    fi
else
    failed="$failed nt-long16-books"
fi

# Free long-context data blobs once Part 1 finishes
rm -rf data/nt-long32-books data/nt-long16-books

# ==============================================================================
# PART 2: Unified Track 1 + Track 2 Head-to-Head on Multi-Domain WorldStream
# ==============================================================================
CLS_FM="--mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-write-l1 0.002 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256"
CLS_MOE="--moe-experts 64 --moe-topk 2 --moe-dff 128 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.02"
CLS_TR="--data data/nt-n47-multimix-120k --batch 4 --steps 24000 --warmup 600 --lr 5.0e-4 --wd 0.08 --clip 1.0 --eval-every 2000 --ckpt-every 4000 --log-every 200 --fp16 --seed 47"

NEED_CLS=0
for r in n47-cls-bdet1-d384-pgate-fm-moe64 n47-cls-bdet2-d384-pgate-fm-moe64 n47-cls-hpgm-d384-cat64-fm-moe64; do
    [ -f "$DRIVE_RUNS/$r/summary.json" ] || NEED_CLS=1
done

if [ "$NEED_CLS" = "1" ] && [ ! -f data/nt-n47-multimix-120k/summary.json ]; then
    echo "building data/nt-n47-multimix-120k (120,000 paired 4,096 B multi-domain WorldStream windows) $(date +%H:%M:%S)"
    python3 scripts/build_n46_multimix.py --out data/nt-n47-multimix-120k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" \
        --train-windows 120000 --val-pairs 128 --ctx-prob 0.85 --data-seed 47 \
        > runs/n47-build-multimix.log 2>&1 || { tail -30 runs/n47-build-multimix.log; failed="$failed nt-n47-multimix-120k"; }
fi

if [ -f data/nt-n47-multimix-120k/summary.json ] || [ "$NEED_CLS" = "0" ]; then
    # Control: L=1 B-det+pgate + L1 FastMem + L1 SlowMoE (N46 architecture at d=384)
    run_train_std n47-cls-bdet1-d384-pgate-fm-moe64 \
        --arch bdet --d-model 384 --heads 6 --d-ff 1536 \
        --enc-layers 1 --main-layers 4 --dec-layers 1 \
        --window 31 --dec-window 128 --pool-gate --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
        $CLS_FM $CLS_MOE $CLS_TR

    # Unification A: L=2 B-det+pgate + L2 Phrase-Level FastMem + L2 SlowMoE
    run_train_std n47-cls-bdet2-d384-pgate-fm-moe64 \
        --arch bdet --d-model 384 --heads 6 --d-ff 1536 \
        --enc-layers 1 --enc2-layers 1 --main-layers 4 --dec2-layers 1 --dec-layers 1 \
        --window 31 --mid-window 64 --dec-window 128 --pool-gate \
        --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03 \
        $CLS_FM $CLS_MOE $CLS_TR

    # Unification B: Balanced Discrete HPGM (z_cat K=64) + Segment FastMem + SlowMoE
    run_train_hpgm n47-cls-hpgm-d384-cat64-fm-moe64 "" 0 \
        --arch hpgm --d-model 384 --heads 6 --d-ff 1536 \
        --enc-layers 1 --post-layers 2 --main-layers 4 --dec-layers 1 \
        --window 4 --post-window 31 --dec-window 31 \
        --z-cat --d-z 64 --z-cat-bal 0.5 --pool-main --n-max 16 --lookahead 8 \
        --sf-horizon 16 --sf-no-fb-tax --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25 --target-rate 0.25 \
        $CLS_FM $CLS_MOE $CLS_TR
fi

rm -rf data/nt-n47-multimix-120k

# ==============================================================================
# PART 3: Online Continual-Learning & Recall Verification (L2 vs L1 B-det CLS)
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || failed="$failed nt-enwiki-n17"
fi

C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"

run_online_enwiki() {
    out=$1; base=$2
    begin "$out" || return 0
    if ! fetch_run_params "$base"; then fail "$out"; return 0; fi
    pfile="best_params.bin"
    [ -f "runs/$base/$pfile" ] || pfile="params.bin"
    if $X online --run "$base" --params "$pfile" --data data/nt-enwiki-n17 --out "$out" --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD \
        --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25 \
        > "runs/$out.log" 2>&1; then
        $X recall --run "$out" --params "$pfile" --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall >> "runs/$out.log" 2>&1 || fail "$out"
        rm -f "runs/$out/params_final.bin" "runs/$out/m_final.bin" "runs/$out/addon_final.bin"
        save "$out"
        echo "done $out $(date +%H:%M:%S)"
    else
        fail "$out"
    fi
}

if [ -f data/nt-enwiki-n17/summary.json ]; then
    run_online_enwiki n47-online-bdet1-enwiki256 n47-cls-bdet1-d384-pgate-fm-moe64
    run_online_enwiki n47-online-bdet2-enwiki256 n47-cls-bdet2-d384-pgate-fm-moe64
fi

# ==============================================================================
# Final Summary
# ==============================================================================
python3 scripts/eval_n44_longctx.py --runs-dir "$DRIVE_RUNS" --prefix n47- --json "$DRIVE_RUNS/n47_longctx_summary.json" | tee "$DRIVE_RUNS/n47_longctx_summary.md" || true

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N47 Track 1 + Track 2 merge jobs done!"
