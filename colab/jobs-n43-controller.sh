#!/bin/sh
# N43 — Unified Learned End-to-End Memory Controller (`MemController`: FastMem + EpisodicStore + SlowMoE)
#
# Replaces AHLM's 25+ hand-engineered thresholds (`z_admit`, `evt_scale`, `epi_delta_alpha`,
# `epi_hops_adaptive`, `evict_surp_thresh`, `release_decay`, `self_recall_min_lift`, `self_recall_blend`)
# with ONE compact (~2.7K-param, ~11 KB) 4-head learned controller (`controller.bin`) trained on
# strictly disjoint train-split / seed-101 traces and evaluated ZERO-SHOT across 5 held-out benchmarks!
#
# Total runtime: ~48 min on a single Colab L4 (auto-skips completed runs on Drive).
#   Phase 1 (~15 min): Collect strictly disjoint train-split / seed-101 traces (SQuAD-tr, Hotpot-tr,
#                      Ripple3-s101, Mutable-s101, Scale2K-tr) -> `--ctrl-dump`
#   Phase 2 (~2 sec) : Train ONE universal `runs/n43-mem-ctrl/controller.bin` via `ahlm-bench ctrl-train`
#   Phase 3 (~33 min): Zero-shot held-out evaluation of ONE `--mem-ctrl` + uniform `--epi-hops 3` across:
#     1. `n43-eval-ripple3`         (~6 min)  : 3-Hop Ripple-3 (seed 1, tag-free auto-contradict)
#     2. `n43-eval-hotpot-cap192`   (~8 min)  : 2-Hop HotpotQA val (192w, bounded cap=192 + full cap=512)
#     3. `n43-eval-squad512-cap128` (~10 min) : 1-Hop SQuAD val (512w, bounded cap=128 + auto-plasticity)
#     4. `n43-eval-mutable256`      (~6 min)  : 256w Paraphrased Mutable QA (seed 1, tag-free auto-contradict)
#     5. `n43-eval-scale10k`        (~3 min)  : 10,240-episode scale test (IVF C=256, zero-shot 40x scale!)
#
# Copy `ahlm-src.tar.gz` and this file (as `jobs.sh`) to `MyDrive/ahlm/` and run `colab/ahlm.ipynb`.

X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
QA_CACHE=/content/cache_qa
HOTPOT_CACHE=/content/cache_hotpot
if [ -L runs ]; then rm runs; fi
mkdir -p runs data
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

copy_run() {
    mkdir -p "$DRIVE_RUNS/$1" || return 1
    for f in runs/$1/*; do
        case "$f" in
            */summary.json|*/params_final.bin|*/m_final.bin|*/addon_final.bin|*/ckpt.bin|*/.synced*|*.bin.tmp) ;;
            *) cp -r "$f" "$DRIVE_RUNS/$1/" || return 1 ;;
        esac
    done
    [ -f "runs/$1.log" ] && cp "runs/$1.log" "$DRIVE_RUNS/"
    cp "runs/$1/summary.json" "$DRIVE_RUNS/$1/"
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
    [ -f "runs/$meta/best_params.bin" ] && return 0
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

# ==============================================================================
# Step 0: Fetch Cached Checkpoints & Universal Keyers
# ==============================================================================
M_QA=""
for cand in n39-n28-multihop-sft-mix3k n38-n28-multihop-sft-mix n36-n28-multihop-sft n31-n28-qa-sft; do
    if fetch_meta "$cand"; then M_QA=$cand; echo "Using QA/multi-hop checkpoint: $M_QA"; break; fi
done
M_SFT31=""
for cand in n31-n28-qa-sft n39-n28-multihop-sft-mix3k; do
    if fetch_meta "$cand"; then M_SFT31=$cand; echo "Using mutable-QA checkpoint: $M_SFT31"; break; fi
done
KEYER_DOC=""
for cand in n38-keyer-univ-doc n35b-keyer-qa-4dom-lohi; do
    if fetch_keyer "$cand"; then KEYER_DOC="runs/$cand/keyer.bin"; echo "Using doc-mean keyer: $KEYER_DOC"; break; fi
done
KEYER_MV=""
for cand in n38-keyer-univ-mv n35b-keyer-mv-qa-4dom; do
    if fetch_keyer "$cand"; then KEYER_MV="runs/$cand/keyer.bin"; echo "Using multi-vec keyer: $KEYER_MV"; break; fi
done
if [ -z "$M_QA" ] || [ -z "$KEYER_DOC" ] || [ -z "$KEYER_MV" ]; then
    echo "FAIL: required cached checkpoints/keyers missing on Drive!"
    exit 1
fi

# Shared Consolidation Presets
C_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5"
RAT_MH="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --ctx-distill-bridge --sleep-tagfree-chain --sleep-rationale"
RAT_1H="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --sleep-tagfree-chain --sleep-rationale"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"

# ==============================================================================
# Phase 1 & 2: Strictly Disjoint Controller Training Traces -> Train `n43-mem-ctrl`
# ==============================================================================
CTRL_DIR=runs/n43-mem-ctrl
CTRL_BIN=$CTRL_DIR/controller.bin
if [ -f "$DRIVE_RUNS/n43-mem-ctrl/controller.bin" ]; then
    echo "Fetching cached universal controller from Drive: $DRIVE_RUNS/n43-mem-ctrl/controller.bin"
    mkdir -p "$CTRL_DIR"
    cp "$DRIVE_RUNS/n43-mem-ctrl/controller.bin" "$DRIVE_RUNS/n43-mem-ctrl/summary.json" "$CTRL_DIR/"
else
    echo "=== Phase 1: Building strictly disjoint train-split / seed-101 calibration streams $(date +%H:%M:%S) ==="
    if [ ! -f data/nt-ctrl-squad-tr/summary.json ]; then
        python3 scripts/build_n31_qa.py --mode eval --split train --out data/nt-ctrl-squad-tr \
            --qa-cache "$QA_CACHE" --worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-hotpot-tr/summary.json ]; then
        python3 scripts/build_n36_multihop.py --mode hotpot --split train --out data/nt-ctrl-hotpot-tr \
            --hotpot-cache "$HOTPOT_CACHE" --worlds 128 --controls 32 --cp-every 64 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-ripple3-tr/summary.json ]; then
        python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-ctrl-ripple3-tr \
            --mutable-worlds 48 --stable-worlds 48 --controls 24 --cp-every 48 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-mutable-tr/summary.json ]; then
        python3 scripts/build_n31_qa.py --mode mutable --out data/nt-ctrl-mutable-tr \
            --mutable-worlds 64 --stable-worlds 64 --controls 24 --docs-per-world 4 --cp-every 64 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-scale2k-tr/summary.json ]; then
        python3 scripts/build_n40_scale10k.py --split train --out data/nt-ctrl-scale2k-tr \
            --qa-cache "$QA_CACHE" --hotpot-cache "$HOTPOT_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
            --total-episodes 2048 --squad-worlds 128 --hotpot-worlds 64 --controls 48 \
            --enwiki-shard-offset 12 --data-seed 101 || exit 1
    fi

    # 1a. Bounded SQuAD train (cap=64): dumps eviction yield traces + 1-hop recall/stop/blend traces
    if [ ! -f runs/n43-tr-squad/recall_trace.bin ]; then
        echo "Phase 1a: n43-tr-squad $(date +%H:%M:%S)"
        $X online --run "$M_QA" --params best_params.bin --data data/nt-ctrl-squad-tr --out n43-tr-squad --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q \
            --auto-plasticity --auto-kl-target 0.0035 --auto-lr-min 0.25 --auto-lr-max 1.25 \
            --epi-cap 64 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --evict-consolidate --evict-surp-thresh 1.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
            --ctrl-dump runs/n43-tr-squad/evict_trace.bin > runs/n43-tr-squad.log 2>&1 || { fail n43-tr-squad; exit 1; }
        $X recall --run n43-tr-squad --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 128 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n43-tr-squad/recall_trace.bin --out recall_tr >> runs/n43-tr-squad.log 2>&1 || { fail n43-tr-squad; exit 1; }
        rm -f runs/n43-tr-squad/params_final.bin runs/n43-tr-squad/m_final.bin runs/n43-tr-squad/addon_final.bin
    fi

    # 1b. Bounded HotpotQA train (cap=128): dumps multi-hop eviction traces + 2-hop continue / Hop-3 stop / blend traces
    if [ ! -f runs/n43-tr-hotpot/recall_trace.bin ]; then
        echo "Phase 1b: n43-tr-hotpot $(date +%H:%M:%S)"
        $X online --run "$M_QA" --params best_params.bin --data data/nt-ctrl-hotpot-tr --out n43-tr-hotpot --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
            --epi-cap 128 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --evict-consolidate --evict-surp-thresh 1.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
            --ctrl-dump runs/n43-tr-hotpot/evict_trace.bin > runs/n43-tr-hotpot.log 2>&1 || { fail n43-tr-hotpot; exit 1; }
        $X recall --run n43-tr-hotpot --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 256 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n43-tr-hotpot/recall_trace.bin --out recall_tr >> runs/n43-tr-hotpot.log 2>&1 || { fail n43-tr-hotpot; exit 1; }
        rm -f runs/n43-tr-hotpot/params_final.bin runs/n43-tr-hotpot/m_final.bin runs/n43-tr-hotpot/addon_final.bin
    fi

    # 1c. Ripple-3 seed-101: dumps 3-hop continue (Hop 2 + Hop 3) + belief-revision blend traces
    if [ ! -f runs/n43-tr-ripple3/recall_trace.bin ]; then
        echo "Phase 1c: n43-tr-ripple3 $(date +%H:%M:%S)"
        $X online --run "$M_QA" --params best_params.bin --data data/nt-ctrl-ripple3-tr --out n43-tr-ripple3 --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
            --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
            --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n43-tr-ripple3.log 2>&1 || { fail n43-tr-ripple3; exit 1; }
        $X recall --run n43-tr-ripple3 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n43-tr-ripple3/recall_trace.bin --out recall_tr >> runs/n43-tr-ripple3.log 2>&1 || { fail n43-tr-ripple3; exit 1; }
        rm -f runs/n43-tr-ripple3/params_final.bin runs/n43-tr-ripple3/m_final.bin runs/n43-tr-ripple3/addon_final.bin
    fi

    # 1d. Mutable QA seed-101: dumps paraphrased revision rerank/admit + 1-hop stop + blend traces
    if [ ! -f runs/n43-tr-mutable/recall_trace.bin ]; then
        echo "Phase 1d: n43-tr-mutable $(date +%H:%M:%S)"
        $X online --run "$M_SFT31" --params best_params.bin --data data/nt-ctrl-mutable-tr --out n43-tr-mutable --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q \
            --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
            --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n43-tr-mutable.log 2>&1 || { fail n43-tr-mutable; exit 1; }
        $X recall --run n43-tr-mutable --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 256 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n43-tr-mutable/recall_trace.bin --out recall_tr >> runs/n43-tr-mutable.log 2>&1 || { fail n43-tr-mutable; exit 1; }
        rm -f runs/n43-tr-mutable/params_final.bin runs/n43-tr-mutable/m_final.bin runs/n43-tr-mutable/addon_final.bin
    fi

    # 1e. Scale-2K train (2,048 episodes): teaches EVT extreme-value scale slope so Head 1 generalizes to 10K+!
    if [ ! -f runs/n43-tr-scale2k/recall_trace.bin ]; then
        echo "Phase 1e: n43-tr-scale2k $(date +%H:%M:%S)"
        $X online --run "$M_QA" --params best_params.bin --data data/nt-ctrl-scale2k-tr --out n43-tr-scale2k --fp16 --save-final \
            --schedule blocked --method frozen > runs/n43-tr-scale2k.log 2>&1 || { fail n43-tr-scale2k; exit 1; }
        $X recall --run n43-tr-scale2k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --task-d-only --epi-cap 2048 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 64 --epi-ivf-nprobe 12 \
            --ctrl-dump runs/n43-tr-scale2k/recall_trace.bin --out recall_tr >> runs/n43-tr-scale2k.log 2>&1 || { fail n43-tr-scale2k; exit 1; }
        rm -f runs/n43-tr-scale2k/params_final.bin runs/n43-tr-scale2k/m_final.bin runs/n43-tr-scale2k/addon_final.bin
    fi

    # Phase 2: Train ONE universal MemController on all 7 disjoint trace files (~2s CPU!)
    echo "=== Phase 2: Training universal MemController ($CTRL_BIN) $(date +%H:%M:%S) ==="
    $X ctrl-train \
        --traces runs/n43-tr-squad/evict_trace.bin,runs/n43-tr-squad/recall_trace.bin,runs/n43-tr-hotpot/evict_trace.bin,runs/n43-tr-hotpot/recall_trace.bin,runs/n43-tr-ripple3/recall_trace.bin,runs/n43-tr-mutable/recall_trace.bin,runs/n43-tr-scale2k/recall_trace.bin \
        --out "$CTRL_DIR" --steps 1500 --lr 3e-3 --wd 1e-2 --ctrl-fp-weight 1.5 --target-fp 0.08 --seed 1 \
        > runs/n43-mem-ctrl.log 2>&1 || { fail n43-mem-ctrl; exit 1; }
    cat runs/n43-mem-ctrl.log
    save n43-mem-ctrl
fi

# ==============================================================================
# Step 1: Build Held-Out Evaluation Datasets (100% Disjoint from Phase 1!)
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
fi
if [ ! -f data/nt-qa-multihop-ripple3/summary.json ]; then
    python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-qa-multihop-ripple3 \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    python3 scripts/build_n36_multihop.py --mode hotpot --split validation --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode eval --split validation --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-scale10k-eval/summary.json ]; then
    python3 scripts/build_n40_scale10k.py --split validation --out data/nt-scale10k-eval \
        --qa-cache "$QA_CACHE" --hotpot-cache "$HOTPOT_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
        --total-episodes 10240 --squad-worlds 512 --hotpot-worlds 192 --controls 64 \
        --enwiki-shard-offset 30 --data-seed 40 || exit 1
fi

# ==============================================================================
# Phase 3: Zero-Shot Held-Out Evaluation of ONE Universal `--mem-ctrl`
# Notice: Uniform `--epi-hops 3 --epi-delta-alpha 1.0 --self-recall-min-lift 0.0`
# across ALL 1-hop, 2-hop, 3-hop, mutable, and 10K-scale benchmarks!
# ==============================================================================

# Run 1 (~6 min): Held-Out 3-Hop Ripple-3 (seed 1) — zero hand-tuned thresholds!
if begin n43-eval-ripple3; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n43-eval-ripple3 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 --mem-ctrl "$CTRL_BIN" > runs/n43-eval-ripple3.log 2>&1; then
        python3 scripts/eval_qa.py runs/n43-eval-ripple3 data/nt-qa-multihop-ripple3 --json runs/n43-eval-ripple3/qa_summary.json >> runs/n43-eval-ripple3.log 2>&1 || true
        $X recall --run n43-eval-ripple3 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n43_ctrl >> runs/n43-eval-ripple3.log 2>&1 || fail n43-eval-ripple3
        rm -f runs/n43-eval-ripple3/params_final.bin runs/n43-eval-ripple3/m_final.bin runs/n43-eval-ripple3/addon_final.bin
        save n43-eval-ripple3
        echo "done n43-eval-ripple3 $(date +%H:%M:%S)"
    else
        fail n43-eval-ripple3
    fi
fi

# Run 2 (~8 min): Held-Out 2-Hop HotpotQA val (192w, bounded cap=192) — Head 4 eviction + Head 1/2/3 zero-shot!
if begin n43-eval-hotpot-cap192; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n43-eval-hotpot-cap192 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
        --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-batch 4 --evict-unstiff 0.35 --mem-ctrl "$CTRL_BIN" > runs/n43-eval-hotpot-cap192.log 2>&1; then
        python3 scripts/eval_qa.py runs/n43-eval-hotpot-cap192 data/nt-qa-multihop-hotpot --json runs/n43-eval-hotpot-cap192/qa_summary.json >> runs/n43-eval-hotpot-cap192.log 2>&1 || true
        $X recall --run n43-eval-hotpot-cap192 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n43_cap192 >> runs/n43-eval-hotpot-cap192.log 2>&1 && \
        $X recall --run n43-eval-hotpot-cap192 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --out recall_n43_full >> runs/n43-eval-hotpot-cap192.log 2>&1 || fail n43-eval-hotpot-cap192
        rm -f runs/n43-eval-hotpot-cap192/params_final.bin runs/n43-eval-hotpot-cap192/m_final.bin runs/n43-eval-hotpot-cap192/addon_final.bin
        save n43-eval-hotpot-cap192
        echo "done n43-eval-hotpot-cap192 $(date +%H:%M:%S)"
    else
        fail n43-eval-hotpot-cap192
    fi
fi

# Run 3 (~10 min): Held-Out 1-Hop SQuAD val (512w, bounded cap=128) — Head 4 eviction + adaptive FastMem release + auto-stop at ~1 hop!
if begin n43-eval-squad512-cap128; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-eval-w512 --out n43-eval-squad512-cap128 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q $ADDON_N34 \
        --auto-plasticity --auto-kl-target 0.0035 --auto-lr-min 0.25 --auto-lr-max 1.25 \
        --epi-cap 128 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-batch 4 --evict-unstiff 0.35 --mem-ctrl "$CTRL_BIN" > runs/n43-eval-squad512-cap128.log 2>&1; then
        python3 scripts/eval_qa.py runs/n43-eval-squad512-cap128 data/nt-qa-eval-w512 --json runs/n43-eval-squad512-cap128/qa_summary.json >> runs/n43-eval-squad512-cap128.log 2>&1 || true
        $X recall --run n43-eval-squad512-cap128 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n43_cap128 >> runs/n43-eval-squad512-cap128.log 2>&1 || fail n43-eval-squad512-cap128
        rm -f runs/n43-eval-squad512-cap128/params_final.bin runs/n43-eval-squad512-cap128/m_final.bin runs/n43-eval-squad512-cap128/addon_final.bin
        save n43-eval-squad512-cap128
        echo "done n43-eval-squad512-cap128 $(date +%H:%M:%S)"
    else
        fail n43-eval-squad512-cap128
    fi
fi

# Run 4 (~6 min): Held-Out 256w Paraphrased Mutable QA (seed 1) — 100% tag-free revision + MemController zero-shot!
if begin n43-eval-mutable256; then
    if $X online --run "$M_SFT31" --params best_params.bin --data data/nt-qa-mutable-w256 --out n43-eval-mutable256 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 --mem-ctrl "$CTRL_BIN" > runs/n43-eval-mutable256.log 2>&1; then
        python3 scripts/eval_qa.py runs/n43-eval-mutable256 data/nt-qa-mutable-w256 --json runs/n43-eval-mutable256/qa_summary.json >> runs/n43-eval-mutable256.log 2>&1 || true
        $X recall --run n43-eval-mutable256 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n43_ctrl >> runs/n43-eval-mutable256.log 2>&1 || fail n43-eval-mutable256
        rm -f runs/n43-eval-mutable256/params_final.bin runs/n43-eval-mutable256/m_final.bin runs/n43-eval-mutable256/addon_final.bin
        save n43-eval-mutable256
        echo "done n43-eval-mutable256 $(date +%H:%M:%S)"
    else
        fail n43-eval-mutable256
    fi
fi

# Run 5 (~3 min): Held-Out 10,240-Episode Scale Test — Zero-Shot 5x/40x Scale Generalization vs Hand-Tuned EVT Rerank!
if begin n43-eval-scale10k; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-scale10k-eval --out n43-eval-scale10k --fp16 --save-final \
        --schedule blocked --method frozen > runs/n43-eval-scale10k.log 2>&1; then
        $X recall --run n43-eval-scale10k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 10240 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 256 --epi-ivf-nprobe 24 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --out recall_n43_10k >> runs/n43-eval-scale10k.log 2>&1 || fail n43-eval-scale10k
        rm -f runs/n43-eval-scale10k/params_final.bin runs/n43-eval-scale10k/m_final.bin runs/n43-eval-scale10k/addon_final.bin
        save n43-eval-scale10k
        echo "done n43-eval-scale10k $(date +%H:%M:%S)"
    else
        fail n43-eval-scale10k
    fi
fi

echo "=== N43 Unified Memory Controller Suite Finished $(date +%H:%M:%S) ==="
if [ -n "$failed" ]; then echo "FAILED:$failed"; exit 1; fi
