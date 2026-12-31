#!/bin/sh
# N48b — Per-L1-Query Compressed-Key Sparse Attention (`--l2-route-k 16 --l2-route-l1`)
#
# Direct apples-to-apples follow-up to N48, N47b & N47 (all controls already on Drive;
# every stage auto-skips if `$DRIVE_RUNS/$name/summary.json` exists and auto-resumes via Drive `ckpt.bin`):
#
#   Part 1 — Unified Track 1 + Track 2 on Multi-Domain WorldStream (`nt-n47-multimix-120k`):
#     Matched at `d=384, H=6 (D=64), ff=1536`, `127 KB` routed int8 `FastMem`, `3 x 64E x top2 x 128` `SlowMoE`,
#     24,000 steps — exact comparison vs N48 `--l2-route-k 16` (`1.3399` BPB, `ctx.first 1.826`) and
#     N47 L1 `bdet1` (`1.2998` BPB, `ctx.first 1.369`):
#     1. `n48b-cls-bdet2-l1cls-l1r16-d384-pgate-fm-moe64` : Hybrid L1-CLS + L2-Global + `--l2-route-k 16 --l2-route-l1`:
#        Each `(dec2 layer, head, L1 query i)` queries block-mean compressed keys `k_cmp[m_k]` directly with its
#        own live `Q_L1[i]` (zero L2-boundary lag!) to select its own top-16 earlier L2 phrases for verbatim L1 attention.
#
#   Part 2 — Online Continual Learning & Recall Verification (Unseen EnWiki 256w `nt-enwiki-n17`):
#     2. `n48b-online-bdet2-l1cls-l1r16-enwiki256`        : Full 256w online consolidation + recall vs
#        N47 `bdet1` (`slow_epi word_exact 16.90%`, `F 0.0024 / slow F 0.0112`) and
#        N48 `l1cls+r16` (`slow_epi word_exact 14.82%`, `F 0.0011 / slow F 0.0046`).
#
#   Part 3 — 32 KiB Long-Context Stress Test (PG-19 Books 32 KiB, `d=256`, 12k steps):
#     3. `n48b-books32-bdet2-l1cls-l1r16-pgate`           : Same Hybrid L1-CLS + `--l2-route-k 16 --l2-route-l1`
#        vs N48 `n48-books32-bdet2-l1cls-r16-pgate` (`1.5504` BPB, `1.7755` far recur, `6.17 MF/B`).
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

# ==============================================================================
# PART 1: Unified L1-CLS + Per-L1-Query Compressed-Key Sparse Attention on WorldStream
# ==============================================================================
CLS_FM="--mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-write-l1 0.002 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256"
CLS_MOE="--moe-experts 64 --moe-topk 2 --moe-dff 128 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.02"
CLS_TR="--data data/nt-n47-multimix-120k --batch 4 --steps 24000 --warmup 600 --lr 5.0e-4 --wd 0.08 --clip 1.0 --eval-every 2000 --ckpt-every 4000 --log-every 200 --fp16 --seed 47"

if [ ! -f "$DRIVE_RUNS/n48b-cls-bdet2-l1cls-l1r16-d384-pgate-fm-moe64/summary.json" ]; then
    if [ ! -f data/nt-n47-multimix-120k/summary.json ]; then
        echo "building data/nt-n47-multimix-120k (120,000 paired 4,096 B multi-domain WorldStream windows) $(date +%H:%M:%S)"
        python3 scripts/build_n46_multimix.py --out data/nt-n47-multimix-120k \
            --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" \
            --train-windows 120000 --val-pairs 128 --ctx-prob 0.85 --data-seed 47 \
            > runs/n48b-build-multimix.log 2>&1 || { tail -30 runs/n48b-build-multimix.log; failed="$failed nt-n47-multimix-120k"; }
    fi

    if [ -f data/nt-n47-multimix-120k/summary.json ]; then
        run_train_std n48b-cls-bdet2-l1cls-l1r16-d384-pgate-fm-moe64 \
            --arch bdet --d-model 384 --heads 6 --d-ff 1536 \
            --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 3 --dec-layers 1 \
            --window 31 --mid-window 64 --dec2-window 128 --dec-window 128 --pool-gate --l1-cls --l2-route-k 16 --l2-route-l1 \
            --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03 \
            $CLS_FM $CLS_MOE $CLS_TR
    fi

    rm -rf data/nt-n47-multimix-120k
fi

# ==============================================================================
# PART 2: Online Continual Learning & Recall on Unseen EnWiki 256w (`nt-enwiki-n17`)
# ==============================================================================
if [ ! -f "$DRIVE_RUNS/n48b-online-bdet2-l1cls-l1r16-enwiki256/summary.json" ]; then
    if [ ! -f data/nt-enwiki-n17/summary.json ]; then
        python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
            --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
            --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
            --blocked-cp-every 8 --schedules blocked,interleaved || failed="$failed nt-enwiki-n17"
    fi

    C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"

    if [ -f data/nt-enwiki-n17/summary.json ] && begin n48b-online-bdet2-l1cls-l1r16-enwiki256; then
        base=n48b-cls-bdet2-l1cls-l1r16-d384-pgate-fm-moe64
        if fetch_run_params "$base"; then
            pfile="best_params.bin"
            [ -f "runs/$base/$pfile" ] || pfile="params.bin"
            if $X online --run "$base" --params "$pfile" --data data/nt-enwiki-n17 --out n48b-online-bdet2-l1cls-l1r16-enwiki256 --fp16 --save-final \
                --schedule blocked --consolidate-every 2 $C_STD \
                --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25 \
                > runs/n48b-online-bdet2-l1cls-l1r16-enwiki256.log 2>&1; then
                $X recall --run n48b-online-bdet2-l1cls-l1r16-enwiki256 --params "$pfile" --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
                    --eval-data data/nt-enwiki-n17 --out recall >> runs/n48b-online-bdet2-l1cls-l1r16-enwiki256.log 2>&1 || fail n48b-online-bdet2-l1cls-l1r16-enwiki256
                rm -f runs/n48b-online-bdet2-l1cls-l1r16-enwiki256/params_final.bin runs/n48b-online-bdet2-l1cls-l1r16-enwiki256/m_final.bin runs/n48b-online-bdet2-l1cls-l1r16-enwiki256/addon_final.bin
                save n48b-online-bdet2-l1cls-l1r16-enwiki256
                echo "done n48b-online-bdet2-l1cls-l1r16-enwiki256 $(date +%H:%M:%S)"
            else
                fail n48b-online-bdet2-l1cls-l1r16-enwiki256
            fi
        else
            fail n48b-online-bdet2-l1cls-l1r16-enwiki256
        fi
    fi
fi

# ==============================================================================
# PART 3: 32 KiB Long-Context Stress Test (PG-19 Books 32 KiB, `d=256`, 12k steps)
# ==============================================================================
if [ ! -f "$DRIVE_RUNS/n48b-books32-bdet2-l1cls-l1r16-pgate/summary.json" ]; then
    if ensure_long_data books 32768 4096 data/nt-long32-books; then
        run_train_std n48b-books32-bdet2-l1cls-l1r16-pgate \
            --arch bdet --d-model 256 --heads 8 --d-ff 1024 \
            --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 2 --dec-layers 1 \
            --window 31 --mid-window 64 --dec2-window 128 --dec-window 128 --pool-gate --l1-cls --l2-route-k 16 --l2-route-l1 \
            --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03 \
            --mem-heads 64 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-write-l1 0.001 \
            --moe-experts 32 --moe-topk 2 --moe-dff 128 --moe-bal 0.01 --moe-topic-ema 0.02 \
            --data data/nt-long32-books --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 \
            --eval-every 1000 --log-every 100 --ckpt-every 1000 --seed 1
        rm -rf data/nt-long32-books
    else
        failed="$failed nt-long32-books"
    fi
fi

# ==============================================================================
# Final Consolidated Summary
# ==============================================================================
python3 scripts/eval_n44_longctx.py --runs-dir "$DRIVE_RUNS" --prefix n48b- --json "$DRIVE_RUNS/n48b_summary.json" | tee "$DRIVE_RUNS/n48b_summary.md" || true

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N48b jobs done!"
