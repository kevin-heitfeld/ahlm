#!/bin/sh
# N46b — Complete N46 Keyer, Multi-Hop QA & Recall Suite on the Finished `464M` Unified Next-Gen Base
#
# Reuses the completed checkpoints already on Google Drive (zero pretraining / zero SFT time!):
#   - `n46-bdet768-pgate-hmoe256-multimix-144k` (final multi-domain val BPB = 0.9870!)
#   - `n46-multihop-sft-mix3k`                 (final val BPB = 0.19995!)
#
# After fixing the 1024 -> 2048 `lo_hi` keyer buffer/load limit (`d_in = 1536` for `d_model = 768`):
#   Part A (~8 min): Train clean `1536d` universal doc-mean & K=6 MaxSim keyers (`n46b-keyer-univ-doc`, `n46b-keyer-univ-mv`)
#   Part B (~30 min): Base `n46` zero-SFT continual-learning & QA benchmarks with full `recall`:
#                     - `n46b-base-enwiki256`
#                     - `n46b-base-hotpot-zerosft`
#                     - `n46b-base-squad512-zerosft`
#   Part C (~45 min): SFT `n46-multihop-sft-mix3k` full continual QA & belief-revision suite with full `recall`:
#                     - `n46b-sft-hotpot192`
#                     - `n46b-sft-ripple3-autocontra`
#                     - `n46b-sft-squad512`
#                     - `n46b-sft-mutable256-autocontra`
#
# Every run only calls `save` when BOTH `online` AND `recall` succeed, and skips if `$DRIVE_RUNS/$name/summary.json` exists.
# Copy `ahlm-src.tar.gz` and this file (as `jobs.sh`) to `MyDrive/ahlm/` and run `colab/ahlm.ipynb`.

X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
QA_CACHE=/content/cache_qa
HOTPOT_CACHE=/content/cache_hotpot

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

M_N46=n46-bdet768-pgate-hmoe256-multimix-144k
M_N46_SFT=n46-multihop-sft-mix3k

if ! fetch_meta "$M_N46"; then echo "FAIL: cached $M_N46 missing on Drive!"; exit 1; fi
if ! fetch_meta "$M_N46_SFT"; then echo "FAIL: cached $M_N46_SFT missing on Drive!"; exit 1; fi

# ==============================================================================
# Part A: Clean 1536d `lo_hi` Universal Keyers (with fixed 2048-dim Keyer buffers)
# ==============================================================================
NEED_KEYER_DATA=0
if [ ! -f "$DRIVE_RUNS/n46b-keyer-univ-doc/keyer.bin" ] || [ ! -f "$DRIVE_RUNS/n46b-keyer-univ-mv/keyer.bin" ]; then
    NEED_KEYER_DATA=1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-keyer-train-3k/summary.json ]; then
    echo "building data/nt-keyer-train-3k $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train-3k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 22 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 768 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-qa-keyer-train/summary.json ]; then
    echo "building data/nt-qa-keyer-train $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode keyer --out data/nt-qa-keyer-train \
        --qa-cache "$QA_CACHE" --worlds 1536 --docs-per-world 4 --data-seed 35 || exit 1
fi

run_keyer_train n46b-keyer-univ-doc "$M_N46" \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi \
    --keyer-strip-templates --steps 1500 --batch 128 --lr 1.0e-3 --wd 2.0e-2 \
    --keyer-hid 512 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

run_keyer_train n46b-keyer-univ-mv "$M_N46" \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi --keyer-chunks 6 \
    --keyer-strip-templates --steps 1200 --batch 64 --lr 1.0e-3 --wd 2.0e-2 \
    --keyer-hid 512 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

KEYER_DOC=runs/n46b-keyer-univ-doc/keyer.bin
KEYER_MV=runs/n46b-keyer-univ-mv/keyer.bin
if [ ! -f "$KEYER_DOC" ] || [ ! -f "$KEYER_MV" ]; then
    echo "FAIL: keyers missing after Part A!"
    exit 1
fi

# ==============================================================================
# Build Held-Out Evaluation Suites (100% Shard/Split-Disjoint from N46 Pretraining)
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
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
# Shared Continual-Learning Presets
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
# Part B: Base N46 Zero-SFT Benchmarks (Full Online + Recall)
# ==============================================================================

# B1: Zero-SFT Real HotpotQA `val` (`192w` = `384` articles)
if begin n46b-base-hotpot-zerosft; then
    if $X online --run "$M_N46" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n46b-base-hotpot-zerosft --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q $ADDON_DYN \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n46b-base-hotpot-zerosft.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46b-base-hotpot-zerosft data/nt-qa-multihop-hotpot --json runs/n46b-base-hotpot-zerosft/qa_summary.json >> runs/n46b-base-hotpot-zerosft.log 2>&1 || true) \
        && $X recall --run n46b-base-hotpot-zerosft --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46b_zerosft >> runs/n46b-base-hotpot-zerosft.log 2>&1; then
        rm -f runs/n46b-base-hotpot-zerosft/params_final.bin runs/n46b-base-hotpot-zerosft/m_final.bin runs/n46b-base-hotpot-zerosft/addon_final.bin
        save n46b-base-hotpot-zerosft
        echo "done n46b-base-hotpot-zerosft $(date +%H:%M:%S)"
    else
        rm -f runs/n46b-base-hotpot-zerosft/params_final.bin runs/n46b-base-hotpot-zerosft/m_final.bin runs/n46b-base-hotpot-zerosft/addon_final.bin
        fail n46b-base-hotpot-zerosft
    fi
fi

# B2: Zero-SFT 512w SQuAD `val`
if begin n46b-base-squad512-zerosft; then
    if $X online --run "$M_N46" --params best_params.bin --data data/nt-qa-eval-w512 --out n46b-base-squad512-zerosft --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_QA_1HOP $RAT_1H $REM50 $STIFF_Q $ADDON_DYN $AUTO_PLAST \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n46b-base-squad512-zerosft.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46b-base-squad512-zerosft data/nt-qa-eval-w512 --json runs/n46b-base-squad512-zerosft/qa_summary.json >> runs/n46b-base-squad512-zerosft.log 2>&1 || true) \
        && $X recall --run n46b-base-squad512-zerosft --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46b_zerosft >> runs/n46b-base-squad512-zerosft.log 2>&1; then
        rm -f runs/n46b-base-squad512-zerosft/params_final.bin runs/n46b-base-squad512-zerosft/m_final.bin runs/n46b-base-squad512-zerosft/addon_final.bin
        save n46b-base-squad512-zerosft
        echo "done n46b-base-squad512-zerosft $(date +%H:%M:%S)"
    else
        rm -f runs/n46b-base-squad512-zerosft/params_final.bin runs/n46b-base-squad512-zerosft/m_final.bin runs/n46b-base-squad512-zerosft/addon_final.bin
        fail n46b-base-squad512-zerosft
    fi
fi

# B3: Unseen EnWiki 256w (`nt-enwiki-n17`)
if begin n46b-base-enwiki256; then
    if $X online --run "$M_N46" --params best_params.bin --data data/nt-enwiki-n17 --out n46b-base-enwiki256 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD \
        --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25 \
        > runs/n46b-base-enwiki256.log 2>&1 \
        && $X recall --run n46b-base-enwiki256 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" --epi-delta-alpha 0.25 \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 \
            --eval-data data/nt-enwiki-n17 --out recall_n46b_mvsem >> runs/n46b-base-enwiki256.log 2>&1; then
        rm -f runs/n46b-base-enwiki256/params_final.bin runs/n46b-base-enwiki256/m_final.bin runs/n46b-base-enwiki256/addon_final.bin
        save n46b-base-enwiki256
        echo "done n46b-base-enwiki256 $(date +%H:%M:%S)"
    else
        rm -f runs/n46b-base-enwiki256/params_final.bin runs/n46b-base-enwiki256/m_final.bin runs/n46b-base-enwiki256/addon_final.bin
        fail n46b-base-enwiki256
    fi
fi

# ==============================================================================
# Part C: SFT `n46-multihop-sft-mix3k` Full Multi-Hop QA & Belief Revision Suite
# ==============================================================================

# C1: Real HotpotQA `val` (`192w`)
if begin n46b-sft-hotpot192; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n46b-sft-hotpot192 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q $ADDON_DYN \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n46b-sft-hotpot192.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46b-sft-hotpot192 data/nt-qa-multihop-hotpot --json runs/n46b-sft-hotpot192/qa_summary.json >> runs/n46b-sft-hotpot192.log 2>&1 || true) \
        && $X recall --run n46b-sft-hotpot192 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46b_sft >> runs/n46b-sft-hotpot192.log 2>&1; then
        rm -f runs/n46b-sft-hotpot192/params_final.bin runs/n46b-sft-hotpot192/m_final.bin runs/n46b-sft-hotpot192/addon_final.bin
        save n46b-sft-hotpot192
        echo "done n46b-sft-hotpot192 $(date +%H:%M:%S)"
    else
        rm -f runs/n46b-sft-hotpot192/params_final.bin runs/n46b-sft-hotpot192/m_final.bin runs/n46b-sft-hotpot192/addon_final.bin
        fail n46b-sft-hotpot192
    fi
fi

# C2: 3-Hop Ripple-3 (`384` eps, 100% tag-free `--auto-contradict`)
if begin n46b-sft-ripple3-autocontra; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n46b-sft-ripple3-autocontra --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n46b-sft-ripple3-autocontra.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46b-sft-ripple3-autocontra data/nt-qa-multihop-ripple3 --json runs/n46b-sft-ripple3-autocontra/qa_summary.json >> runs/n46b-sft-ripple3-autocontra.log 2>&1 || true) \
        && $X recall --run n46b-sft-ripple3-autocontra --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46b_sft >> runs/n46b-sft-ripple3-autocontra.log 2>&1; then
        rm -f runs/n46b-sft-ripple3-autocontra/params_final.bin runs/n46b-sft-ripple3-autocontra/m_final.bin runs/n46b-sft-ripple3-autocontra/addon_final.bin
        save n46b-sft-ripple3-autocontra
        echo "done n46b-sft-ripple3-autocontra $(date +%H:%M:%S)"
    else
        rm -f runs/n46b-sft-ripple3-autocontra/params_final.bin runs/n46b-sft-ripple3-autocontra/m_final.bin runs/n46b-sft-ripple3-autocontra/addon_final.bin
        fail n46b-sft-ripple3-autocontra
    fi
fi

# C3: 512w SQuAD `val` (`epi512`, auto-plasticity)
if begin n46b-sft-squad512; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-eval-w512 --out n46b-sft-squad512 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_QA_1HOP $RAT_1H $REM50 $STIFF_Q $ADDON_DYN $AUTO_PLAST \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n46b-sft-squad512.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46b-sft-squad512 data/nt-qa-eval-w512 --json runs/n46b-sft-squad512/qa_summary.json >> runs/n46b-sft-squad512.log 2>&1 || true) \
        && $X recall --run n46b-sft-squad512 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46b_sft >> runs/n46b-sft-squad512.log 2>&1; then
        rm -f runs/n46b-sft-squad512/params_final.bin runs/n46b-sft-squad512/m_final.bin runs/n46b-sft-squad512/addon_final.bin
        save n46b-sft-squad512
        echo "done n46b-sft-squad512 $(date +%H:%M:%S)"
    else
        rm -f runs/n46b-sft-squad512/params_final.bin runs/n46b-sft-squad512/m_final.bin runs/n46b-sft-squad512/addon_final.bin
        fail n46b-sft-squad512
    fi
fi

# C4: 256w Paraphrased Mutable QA (100% tag-free `--auto-contradict`)
if begin n46b-sft-mutable256-autocontra; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-mutable-w256 --out n46b-sft-mutable256-autocontra --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_QA_1HOP $RAT_1H $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n46b-sft-mutable256-autocontra.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46b-sft-mutable256-autocontra data/nt-qa-mutable-w256 --json runs/n46b-sft-mutable256-autocontra/qa_summary.json >> runs/n46b-sft-mutable256-autocontra.log 2>&1 || true) \
        && $X recall --run n46b-sft-mutable256-autocontra --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n46b_sft >> runs/n46b-sft-mutable256-autocontra.log 2>&1; then
        rm -f runs/n46b-sft-mutable256-autocontra/params_final.bin runs/n46b-sft-mutable256-autocontra/m_final.bin runs/n46b-sft-mutable256-autocontra/addon_final.bin
        save n46b-sft-mutable256-autocontra
        echo "done n46b-sft-mutable256-autocontra $(date +%H:%M:%S)"
    else
        rm -f runs/n46b-sft-mutable256-autocontra/params_final.bin runs/n46b-sft-mutable256-autocontra/m_final.bin runs/n46b-sft-mutable256-autocontra/addon_final.bin
        fail n46b-sft-mutable256-autocontra
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N46b keyer, multi-hop QA, and recall jobs done!"
