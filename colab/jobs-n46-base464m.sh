#!/bin/sh
# N46 — Pretrain Unified Next-Gen Base (`464M` `d=768` `B-det + --pool-gate + --dec-window 128 + FastMem + 256E SlowMoE`)
#       on Leak-Free 10-Domain / 6-Script + Code + Math + Books + QA Pretraining Mixture (`nt-n46-multimix`)
#       + Native 1536d Universal Keyers + Continual-Learning & Multi-Hop QA Benchmark Suite
#
# Architecture (`n46-bdet768-pgate-hmoe256-multimix-144k`, ~463.7M params — fits comfortably in Colab L4 24 GB):
#   - Dense shared trunk : `d=768, H=12 (D=64), ff=3072`, `B-det 2/7/2` (11 layers, `83.9M` dense = 2.36x `n28`!)
#   - Track 1 upgrades   : `--pool-gate` (N45b learned per-channel gated causal pooling) + `--dec-window 128`
#                          (N44b/N45b asymmetric local decoder window for code/LaTeX/entity copying)
#   - Timescale 1        : `127 KB` routed gated delta-rule `FastMem` (`248H, dk=32, dv=16, top2, int8, soft_norm`)
#   - Timescale 2        : `6 x 256 x 2 x 160` hybrid local+topic `SlowMoE` (`379.8M` MoE, `0.78%` active)
#   - Pretraining data   : `900,000` paired `4,096 B` WorldStream windows (`3.69 GB` raw UTF-8, `< 1` epoch at `144k` steps):
#                          42% EnWiki (shards 0..18) + 16% Python Code (sh>=10) + 10% arXiv (sh>=10) + 8% PG-19 Books (sh>=10)
#                          + 12% Multilingual Wiki (`de/fr/ru/el/ar/ja`, sh>=1) + 6% SQuAD train + 6% HotpotQA train
#                          (100% shard/split-disjoint from EVERY AHLM eval suite!)
#
# Structure (every stage auto-skips if `$DRIVE_RUNS/$name/summary.json` exists; pretraining auto-resumes via Drive `ckpt.bin`):
#   Part 0 : Build `data/nt-n46-multimix` on local VM SSD (~8-12 min, skipped if pretraining already finished)
#   Part A : Pretrain `n46-bdet768-pgate-hmoe256-multimix-144k` (`144k` steps = `2.36 GB` seen = 0.64 epochs;
#            ~14-15 h on 1x L4 or ~5.5-6.5 h on 1x A100; auto-checkpoints to Drive every `4,000` steps!)
#            Override step budget with `N46_STEPS=180000` if desired.
#   Part B : Train native `1536d` `lo_hi` template-stripped universal keyers (`n46-keyer-univ-doc`, `n46-keyer-univ-mv`)
#   Part C : Zero-retraining continual-learning & multilingual suite on `n46` (apples-to-apples vs `n28` `339M`):
#            - C1: Unseen EnWiki `256w` (`nt-enwiki-n17`)
#            - C2: 10-Domain / 6-Script Multilingual (`nt-seq10-multi-w1280`, `10,280` docs) — 0 B SlowMoE & Dynamic AddonMoE+UTF8
#            - C3: Zero-SFT Continual Multi-Hop QA & Belief Revision (HotpotQA `192w`, 3-Hop Ripple-3, `512w` SQuAD `val`, `256w` Mutable QA)
#   Part D : Elastic-anchored multi-task QA SFT (`n46-multihop-sft-mix3k`, `3,000` steps @ `lr=2.5e-5`) + full HotpotQA/Ripple-3/SQuAD/Mutable re-eval!
#
# Copy `ahlm-src.tar.gz` and this file (as `jobs.sh`) to `MyDrive/ahlm/` and run `colab/ahlm.ipynb`.

X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
QA_CACHE=/content/cache_qa
HOTPOT_CACHE=/content/cache_hotpot
N46_STEPS=${N46_STEPS:-144000}
N46_TRAIN_WINS=${N46_TRAIN_WINS:-900000}

if [ -L runs ]; then rm runs; fi
mkdir -p runs data "$ENWIKI_CACHE" "$OOD_CACHE" "$QA_CACHE" "$HOTPOT_CACHE"
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

copy_run() {
    mkdir -p "$DRIVE_RUNS/$1" || return 1
    for f in runs/$1/*; do
        case "$f" in
            */summary.json|*/params_final.bin|*/m_final.bin|*/addon_final.bin|*/ckpt.bin|*/.synced*) ;;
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

run_meta() {
    name=$1; shift
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
            cp "$DRIVE_RUNS/$name/best_params.bin" "runs/$name/" 2>/dev/null
            cp "$DRIVE_RUNS/$name/log.csv" "runs/$name/" 2>/dev/null
            cp "$DRIVE_RUNS/$name.log" runs/ 2>/dev/null
            resume=1
            echo "resuming $name from Drive ckpt.bin $(date +%H:%M:%S)"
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
    $X chunks --run "$name" --batch 1 --fp16 > "runs/$name/chunks.txt" 2>&1 || true
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done |worldstream|fastmem|pool_gate)' "runs/$name.log" | tail -8 | tr '\n' ' ')"
}

fetch_meta() {
    meta=$1
    [ -f "runs/$meta/best_params.bin" ] && [ -f "runs/$meta/summary.json" ] && return 0
    src=""
    if [ -f "$DRIVE_RUNS/$meta/best_params.bin" ]; then
        src="$DRIVE_RUNS/$meta"
    elif [ -f "$DRIVE_ARCHIVE_RUNS/$meta/best_params.bin" ]; then
        src="$DRIVE_ARCHIVE_RUNS/$meta"
    else
        return 1
    fi
    mkdir -p "runs/$meta" && cp "$src/summary.json" "$src/params.bin" "$src/best_params.bin" "runs/$meta/"
}

fetch_keyer() {
    kname=$1
    [ -f "runs/$kname/keyer.bin" ] && return 0
    if [ -f "$DRIVE_RUNS/$kname/keyer.bin" ]; then
        mkdir -p "runs/$kname" && cp "$DRIVE_RUNS/$kname/keyer.bin" "$DRIVE_RUNS/$kname/summary.json" "runs/$kname/"
        return 0
    elif [ -f "$DRIVE_ARCHIVE_RUNS/$kname/keyer.bin" ]; then
        mkdir -p "runs/$kname" && cp "$DRIVE_ARCHIVE_RUNS/$kname/keyer.bin" "$DRIVE_ARCHIVE_RUNS/$kname/summary.json" "runs/$kname/"
        return 0
    fi
    return 1
}

run_keyer_train() {
    name=$1; meta=$2; shift 2
    if [ -f "$DRIVE_RUNS/$name/keyer.bin" ] && [ -f "$DRIVE_RUNS/$name/summary.json" ]; then
        fetch_keyer "$name"
        echo "skip $name (cached keyer.bin on Drive)"
        return 0
    fi
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X keyer-train --run "$meta" --params best_params.bin --fp16 --out "runs/$name" "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(keyer-train|  val_)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Shared N46 Unified Base Architecture Config (~463.7M params, L4 24GB safe)
# ==============================================================================
M_N46=n46-bdet768-pgate-hmoe256-multimix-144k
M_N46_SFT=n46-multihop-sft-mix3k

N46_ARCH="--arch bdet --d-model 768 --heads 12 --d-ff 3072 --enc-layers 2 --main-layers 7 --dec-layers 2 --window 31 --dec-window 128 --pool-gate --n-max 16 --target-ratio 4 --ratio-weight 0.03"
N46_FM="--mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-write-l1 0.002 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256"
N46_MOE="--moe-experts 256 --moe-topk 2 --moe-dff 160 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.02"

# ==============================================================================
# Part A: Build Leak-Free Multi-Domain Pretraining Package & Pretrain N46 Base
# ==============================================================================
if [ ! -f "$DRIVE_RUNS/$M_N46/summary.json" ]; then
    if [ ! -f data/nt-n46-multimix/summary.json ]; then
        echo "building data/nt-n46-multimix ($N46_TRAIN_WINS windows, 10 domains + 6 scripts + QA) $(date +%H:%M:%S)"
        if ! python3 scripts/build_n46_multimix.py --out data/nt-n46-multimix \
            --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" \
            --train-windows "$N46_TRAIN_WINS" --val-pairs 256 --ctx-prob 0.85 --data-seed 46 \
            > runs/n46-build-data.log 2>&1; then
            echo "FAIL build_n46_multimix.py:"
            tail -40 runs/n46-build-data.log
            cp runs/n46-build-data.log "$DRIVE_RUNS/" 2>/dev/null || true
            exit 1
        fi
        tail -20 runs/n46-build-data.log
        cp runs/n46-build-data.log "$DRIVE_RUNS/" 2>/dev/null || true
    fi
    run_meta "$M_N46" \
        --data data/nt-n46-multimix \
        $N46_ARCH $N46_FM $N46_MOE \
        --batch 4 --steps "$N46_STEPS" --warmup 1500 --lr 4.0e-4 --wd 0.08 --clip 1.0 \
        --eval-every 2000 --ckpt-every 4000 --log-every 200 --seed 46 --fp16
fi

if ! fetch_meta "$M_N46"; then
    echo "FAIL: $M_N46 did not complete or is missing on Drive."
    exit 1
fi

# Free the 3.69 GB pretraining blob once pretraining is done to leave plenty of Colab SSD for eval suites
rm -rf data/nt-n46-multimix

# ==============================================================================
# Part B: Train Native 1536d `lo_hi` Template-Stripped Universal Keyers on N46
# ==============================================================================
NEED_KEYER_DATA=0
if [ ! -f "$DRIVE_RUNS/n46-keyer-univ-doc/keyer.bin" ] || [ ! -f "$DRIVE_RUNS/n46-keyer-univ-mv/keyer.bin" ]; then
    NEED_KEYER_DATA=1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-keyer-train-3k/summary.json ]; then
    echo "building data/nt-keyer-train-3k (3,072 disjoint 4-domain prose worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train-3k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 22 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 768 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-qa-keyer-train/summary.json ]; then
    echo "building data/nt-qa-keyer-train (1,536 disjoint SQuAD train QA worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode keyer --out data/nt-qa-keyer-train \
        --qa-cache "$QA_CACHE" --worlds 1536 --docs-per-world 4 --data-seed 35 || exit 1
fi

run_keyer_train n46-keyer-univ-doc "$M_N46" \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi \
    --keyer-strip-templates --steps 1500 --batch 128 --lr 1.0e-3 --wd 2.0e-2 \
    --keyer-hid 512 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

run_keyer_train n46-keyer-univ-mv "$M_N46" \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi --keyer-chunks 6 \
    --keyer-strip-templates --steps 1200 --batch 64 --lr 1.0e-3 --wd 2.0e-2 \
    --keyer-hid 512 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

KEYER_DOC=runs/n46-keyer-univ-doc/keyer.bin
KEYER_MV=runs/n46-keyer-univ-mv/keyer.bin

# ==============================================================================
# Build Held-Out Evaluation Suites (100% Shard/Split-Disjoint from N46 Pretraining)
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
fi

if [ ! -f data/nt-seq10-multi-w1280/summary.json ]; then
    python3 scripts/build_n30_multilingual.py --out data/nt-seq10-multi-w1280 \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 1 \
        --worlds-per-domain 128 --docs-per-world 8 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 2 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    python3 scripts/build_n36_multihop.py --mode hotpot --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-ripple3/summary.json ]; then
    python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-qa-multihop-ripple3 \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi

# ==============================================================================
# Shared N46 Continual-Learning Presets (N34/N42b Flagships)
# ==============================================================================
C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
C_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_QA_1HOP="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5"
RAT_MH="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --ctx-distill-bridge --sleep-tagfree-chain --sleep-rationale"
RAT_1H="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --sleep-tagfree-chain --sleep-rationale"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_DYN="--addon-experts 12 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0 --addon-dynamic --addon-merge-sim 0.55 --addon-recycle-max 2"
AUTO_PLAST="--auto-plasticity --auto-kl-target 0.0035 --auto-lr-min 0.25 --auto-lr-max 1.25"

# ==============================================================================
# Part C: Zero-Retraining Continual Learning & Multilingual Benchmarks on N46 Base
# ==============================================================================

# C1: Unseen EnWiki 256w (`nt-enwiki-n17`)
if begin n46-base-enwiki256; then
    if $X online --run "$M_N46" --params best_params.bin --data data/nt-enwiki-n17 --out n46-base-enwiki256 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD \
        --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25 \
        > runs/n46-base-enwiki256.log 2>&1; then
        $X recall --run n46-base-enwiki256 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" --epi-delta-alpha 0.25 \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 \
            --eval-data data/nt-enwiki-n17 --out recall_n46_mvsem >> runs/n46-base-enwiki256.log 2>&1 || fail n46-base-enwiki256
        rm -f runs/n46-base-enwiki256/params_final.bin runs/n46-base-enwiki256/m_final.bin runs/n46-base-enwiki256/addon_final.bin
        save n46-base-enwiki256
        echo "done n46-base-enwiki256 $(date +%H:%M:%S)"
    else
        fail n46-base-enwiki256
    fi
fi

# C2: 10-Domain / 6-Script Multilingual (`nt-seq10-multi-w1280`, `10,280` docs)
if begin n46-base-seq10-dynaddon-utf8; then
    if $X online --run "$M_N46" --params best_params.bin --data data/nt-seq10-multi-w1280 --out n46-base-seq10-dynaddon-utf8 --fp16 --save-final \
        --schedule blocked --consolidate-every 4 $C_STD $REM50 $STIFF_Q $ADDON_DYN $AUTO_PLAST \
        --chunk-utf8-adapt --chunk-utf8-lr 0.004 --chunk-utf8-ratio-weight 0.03 \
        --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n46-base-seq10-dynaddon-utf8.log 2>&1; then
        python3 scripts/eval_domains.py runs/n46-base-seq10-dynaddon-utf8 data/nt-seq10-multi-w1280 \
            --json runs/n46-base-seq10-dynaddon-utf8/domains.json >> runs/n46-base-seq10-dynaddon-utf8.log 2>&1 || true
        $X recall --run n46-base-seq10-dynaddon-utf8 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall >> runs/n46-base-seq10-dynaddon-utf8.log 2>&1 || fail n46-base-seq10-dynaddon-utf8
        rm -f runs/n46-base-seq10-dynaddon-utf8/params_final.bin runs/n46-base-seq10-dynaddon-utf8/m_final.bin runs/n46-base-seq10-dynaddon-utf8/addon_final.bin
        save n46-base-seq10-dynaddon-utf8
        echo "done n46-base-seq10-dynaddon-utf8 $(date +%H:%M:%S)"
    else
        fail n46-base-seq10-dynaddon-utf8
    fi
fi

# C3a: Zero-SFT Real HotpotQA `val` (`192w` = `384` articles)
if begin n46-base-hotpot-zerosft; then
    if $X online --run "$M_N46" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n46-base-hotpot-zerosft --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q $ADDON_DYN \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n46-base-hotpot-zerosft.log 2>&1; then
        python3 scripts/eval_qa.py runs/n46-base-hotpot-zerosft data/nt-qa-multihop-hotpot \
            --json runs/n46-base-hotpot-zerosft/qa_summary.json >> runs/n46-base-hotpot-zerosft.log 2>&1 || true
        $X recall --run n46-base-hotpot-zerosft --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46_zerosft >> runs/n46-base-hotpot-zerosft.log 2>&1 || fail n46-base-hotpot-zerosft
        rm -f runs/n46-base-hotpot-zerosft/params_final.bin runs/n46-base-hotpot-zerosft/m_final.bin runs/n46-base-hotpot-zerosft/addon_final.bin
        save n46-base-hotpot-zerosft
        echo "done n46-base-hotpot-zerosft $(date +%H:%M:%S)"
    else
        fail n46-base-hotpot-zerosft
    fi
fi

# C3b: Zero-SFT 512w SQuAD `val` (full `epi512` + auto-plasticity)
if begin n46-base-squad512-zerosft; then
    if $X online --run "$M_N46" --params best_params.bin --data data/nt-qa-eval-w512 --out n46-base-squad512-zerosft --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_QA_1HOP $RAT_1H $REM50 $STIFF_Q $ADDON_DYN $AUTO_PLAST \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n46-base-squad512-zerosft.log 2>&1; then
        python3 scripts/eval_qa.py runs/n46-base-squad512-zerosft data/nt-qa-eval-w512 \
            --json runs/n46-base-squad512-zerosft/qa_summary.json >> runs/n46-base-squad512-zerosft.log 2>&1 || true
        $X recall --run n46-base-squad512-zerosft --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46_zerosft >> runs/n46-base-squad512-zerosft.log 2>&1 || fail n46-base-squad512-zerosft
        rm -f runs/n46-base-squad512-zerosft/params_final.bin runs/n46-base-squad512-zerosft/m_final.bin runs/n46-base-squad512-zerosft/addon_final.bin
        save n46-base-squad512-zerosft
        echo "done n46-base-squad512-zerosft $(date +%H:%M:%S)"
    else
        fail n46-base-squad512-zerosft
    fi
fi

# ==============================================================================
# Part D: Elastic-Anchored Multi-Task QA SFT (`3,000` steps) + Full Multi-Hop Eval
# ==============================================================================
if [ ! -f "$DRIVE_RUNS/$M_N46_SFT/best_params.bin" ] && [ ! -f data/nt-qa-multihop-sft-mix3k/summary.json ]; then
    echo "building data/nt-qa-multihop-sft-mix3k (25% EnWiki + 20% SQuAD + 45% HotpotQA + 10% 3-hop, 16k windows) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode sft_mix --out data/nt-qa-multihop-sft-mix3k \
        --hotpot-cache "$HOTPOT_CACHE" --qa-cache "$QA_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
        --enwiki-mix 0.25 --squad-mix 0.20 --chain3-mix 0.10 \
        --train-windows 16000 --val-pairs 128 --data-seed 39 || exit 1
fi

if [ -f "$DRIVE_RUNS/$M_N46_SFT/best_params.bin" ]; then
    fetch_meta "$M_N46_SFT"
    echo "skip $M_N46_SFT (cached on Drive)"
elif begin "$M_N46_SFT"; then
    if ! $X train --data data/nt-qa-multihop-sft-mix3k --run "$M_N46_SFT" --init-from "runs/$M_N46/best_params.bin" \
        --init-anchor-wd 0.05 --init-anchor-clip 0.01 \
        $N46_ARCH --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-layer 1 --mem-bal 0.002 --mem-write-l1 0.002 --mem-reset 2 \
        $N46_MOE \
        --batch 4 --grad-accum 1 --steps 3000 --warmup 150 --lr 2.5e-5 --wd 0.0 --clip 1.0 \
        --eval-every 500 --log-every 100 --ckpt-every 0 --fp16 --seed 46 > "runs/$M_N46_SFT.log" 2>&1; then
        fail "$M_N46_SFT"
    else
        save "$M_N46_SFT"
        echo "done $M_N46_SFT $(date +%H:%M:%S): $(tail -6 "runs/$M_N46_SFT.log" | tr '\n' ' ')"
    fi
fi

if fetch_meta "$M_N46_SFT"; then
    # D1: HotpotQA `val` (`192w`)
    if begin n46-sft-hotpot192; then
        if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n46-sft-hotpot192 --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q $ADDON_DYN \
            --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            > runs/n46-sft-hotpot192.log 2>&1; then
            python3 scripts/eval_qa.py runs/n46-sft-hotpot192 data/nt-qa-multihop-hotpot \
                --json runs/n46-sft-hotpot192/qa_summary.json >> runs/n46-sft-hotpot192.log 2>&1 || true
            $X recall --run n46-sft-hotpot192 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
                --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
                --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
                --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
                --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
                --eval-data data/nt-enwiki-n17 --out recall_n46_sft >> runs/n46-sft-hotpot192.log 2>&1 || fail n46-sft-hotpot192
            rm -f runs/n46-sft-hotpot192/params_final.bin runs/n46-sft-hotpot192/m_final.bin runs/n46-sft-hotpot192/addon_final.bin
            save n46-sft-hotpot192
            echo "done n46-sft-hotpot192 $(date +%H:%M:%S)"
        else
            fail n46-sft-hotpot192
        fi
    fi

    # D2: 3-Hop Ripple-3 (`384` eps, 100% tag-free `--auto-contradict`)
    if begin n46-sft-ripple3-autocontra; then
        if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n46-sft-ripple3-autocontra --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
            --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
            --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n46-sft-ripple3-autocontra.log 2>&1; then
            python3 scripts/eval_qa.py runs/n46-sft-ripple3-autocontra data/nt-qa-multihop-ripple3 \
                --json runs/n46-sft-ripple3-autocontra/qa_summary.json >> runs/n46-sft-ripple3-autocontra.log 2>&1 || true
            $X recall --run n46-sft-ripple3-autocontra --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
                --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
                --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
                --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
                --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
                --eval-data data/nt-enwiki-n17 --out recall_n46_sft >> runs/n46-sft-ripple3-autocontra.log 2>&1 || fail n46-sft-ripple3-autocontra
            rm -f runs/n46-sft-ripple3-autocontra/params_final.bin runs/n46-sft-ripple3-autocontra/m_final.bin runs/n46-sft-ripple3-autocontra/addon_final.bin
            save n46-sft-ripple3-autocontra
            echo "done n46-sft-ripple3-autocontra $(date +%H:%M:%S)"
        else
            fail n46-sft-ripple3-autocontra
        fi
    fi

    # D3: 512w SQuAD `val` (`epi512`, auto-plasticity)
    if begin n46-sft-squad512; then
        if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-eval-w512 --out n46-sft-squad512 --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_QA_1HOP $RAT_1H $REM50 $STIFF_Q $ADDON_DYN $AUTO_PLAST \
            --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            > runs/n46-sft-squad512.log 2>&1; then
            python3 scripts/eval_qa.py runs/n46-sft-squad512 data/nt-qa-eval-w512 \
                --json runs/n46-sft-squad512/qa_summary.json >> runs/n46-sft-squad512.log 2>&1 || true
            $X recall --run n46-sft-squad512 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
                --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
                --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
                --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
                --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
                --eval-data data/nt-enwiki-n17 --out recall_n46_sft >> runs/n46-sft-squad512.log 2>&1 || fail n46-sft-squad512
            rm -f runs/n46-sft-squad512/params_final.bin runs/n46-sft-squad512/m_final.bin runs/n46-sft-squad512/addon_final.bin
            save n46-sft-squad512
            echo "done n46-sft-squad512 $(date +%H:%M:%S)"
        else
            fail n46-sft-squad512
        fi
    fi

    # D4: 256w Paraphrased Mutable QA (100% tag-free `--auto-contradict`)
    if begin n46-sft-mutable256-autocontra; then
        if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-mutable-w256 --out n46-sft-mutable256-autocontra --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_QA_1HOP $RAT_1H $REM50 $STIFF_Q \
            --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
            --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n46-sft-mutable256-autocontra.log 2>&1; then
            python3 scripts/eval_qa.py runs/n46-sft-mutable256-autocontra data/nt-qa-mutable-w256 \
                --json runs/n46-sft-mutable256-autocontra/qa_summary.json >> runs/n46-sft-mutable256-autocontra.log 2>&1 || true
            $X recall --run n46-sft-mutable256-autocontra --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
                --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
                --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
                --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-task-b-tagfree \
                --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
                --eval-data data/nt-enwiki-n17 --out recall_n46_sft >> runs/n46-sft-mutable256-autocontra.log 2>&1 || fail n46-sft-mutable256-autocontra
            rm -f runs/n46-sft-mutable256-autocontra/params_final.bin runs/n46-sft-mutable256-autocontra/m_final.bin runs/n46-sft-mutable256-autocontra/addon_final.bin
            save n46-sft-mutable256-autocontra
            echo "done n46-sft-mutable256-autocontra $(date +%H:%M:%S)"
        else
            fail n46-sft-mutable256-autocontra
        fi
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N46 unified next-gen base jobs done!"
