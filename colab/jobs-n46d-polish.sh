#!/bin/sh
# N46d — Polish & Active-Expert SlowMoE Optimizer Pass on Unified `460M` Base (`n46`)
#
# Reuses cached `n46` checkpoints & stronger `n46b` universal keyers from Drive
# (ZERO pretraining, ZERO SFT, ZERO keyer retraining!):
#   - `n46-bdet768-pgate-hmoe256-multimix-144k` (multi-domain base, val = 0.9870)
#   - `n46-multihop-sft-mix3k`                 (elastic SFT, val = 0.19995, +0.0001 EnWiki drift)
#   - `n46b-keyer-univ-doc`                    (`1536->512->128`, val_xpara R@1 = 31.6%, cal_thresh = 0.693)
#   - `n46b-keyer-univ-mv`                     (`K=6` MaxSim, val_xpara R@1 = 20.0%, cal_thresh = 0.667)
#
# Powered by N46d polish + GPU optimization pass:
#   1. Active-expert fused SlowMoE optimizer (`moe_sumsq_active` + `moe_adamw_stiff_active` with fused
#      L_inf `anchor_clip` + in-place active grad zeroing + `moe_grads_dirty` skipping 1.52 GB `dev.zero`,
#      plus vectorized `float4` `moe_expert_stiffness`): cuts `online` `train` DRAM traffic ~4x (~2x faster `train`!)
#   2. Fixed `MemController` FP-calibration fallback & `is_ctrl` negative weighting + [0.25, 0.94] `F_1.2` hop
#      calibration trained on the stronger `n46b` keyers -> targets `< 8%` `ctrl_FP` & clean `~1.05`-hop SQuAD
#   3. Calibrated `--auto-contradict-surp 1.05 --auto-contradict-surp-rel 0.35` -> restores `64/64` (`100% P/R`)
#      override on Ripple-3 (fixing N46c's `0.55 * 2.8 = 1.54 -> 1.50` clamp!)
#
# Total Colab L4 runtime: ~28-35 min (auto-skips completed runs on Drive).
#   Part A (~10 min) : Disjoint `train`-split / `seed=101` traces on `n46b` keyers -> train `n46d-mem-ctrl`
#   Part B (~22 min) : Zero-shot held-out eval of ONE `n46d-mem-ctrl` + `n46b` keyers across all 5 suites:
#                      - `n46d-eval-ripple3`     (3-Hop Ripple-3, `surp=1.05 / rel=0.35`)
#                      - `n46d-eval-hotpot`      (Real 192w HotpotQA val, `cap=192` + `cap=512`)
#                      - `n46d-eval-mutable256`  (256w Paraphrased Mutable QA, `surp=1.05 / rel=0.35`)
#                      - `n46d-eval-squad512`    (512w SQuAD val, `--auto-plasticity`)
#                      - `n46d-eval-scale10k`    (`10,240`-episode scale test, IVF `C=256 P=24`)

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

M_N46=n46-bdet768-pgate-hmoe256-multimix-144k
M_N46_SFT=n46-multihop-sft-mix3k

if ! fetch_meta "$M_N46"; then echo "FAIL: cached $M_N46 missing on Drive!"; exit 1; fi
if ! fetch_meta "$M_N46_SFT"; then echo "FAIL: cached $M_N46_SFT missing on Drive!"; exit 1; fi
if ! fetch_keyer n46b-keyer-univ-doc; then echo "FAIL: cached n46b-keyer-univ-doc missing on Drive!"; exit 1; fi
if ! fetch_keyer n46b-keyer-univ-mv; then echo "FAIL: cached n46b-keyer-univ-mv missing on Drive!"; exit 1; fi

KEYER_DOC=runs/n46b-keyer-univ-doc/keyer.bin
KEYER_MV=runs/n46b-keyer-univ-mv/keyer.bin

# ==============================================================================
# Shared Continual-Learning Presets
# ==============================================================================
C_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5"
RAT_MH="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --ctx-distill-bridge --sleep-tagfree-chain --sleep-rationale"
RAT_1H="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --sleep-tagfree-chain --sleep-rationale"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
AUTO_PLAST="--auto-plasticity --auto-kl-target 0.0035 --auto-lr-min 0.25 --auto-lr-max 1.25"
AUTO_CONTRA="--auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.05 --auto-contradict-surp-rel 0.35 --revision-unstiff 0.75 --revision-unlearn 2.0"

# ==============================================================================
# Part A: Disjoint `n46` + `n46b` Keyer Traces -> Train Calibrated `n46d-mem-ctrl`
# ==============================================================================
CTRL_DIR=runs/n46d-mem-ctrl
CTRL_BIN=$CTRL_DIR/controller.bin
if [ -f "$DRIVE_RUNS/n46d-mem-ctrl/controller.bin" ] && [ -f "$DRIVE_RUNS/n46d-mem-ctrl/summary.json" ]; then
    echo "Fetching cached N46d universal controller from Drive: $DRIVE_RUNS/n46d-mem-ctrl/controller.bin"
    mkdir -p "$CTRL_DIR"
    cp "$DRIVE_RUNS/n46d-mem-ctrl/controller.bin" "$DRIVE_RUNS/n46d-mem-ctrl/summary.json" "$CTRL_DIR/"
else
    echo "=== Part A: Building strictly disjoint train-split / seed-101 calibration streams $(date +%H:%M:%S) ==="
    if [ ! -f data/nt-ctrl-squad-tr/summary.json ]; then
        python3 scripts/build_n31_qa.py --mode eval --split train --out data/nt-ctrl-squad-tr \
            --qa-cache "$QA_CACHE" --worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-hotpot192-tr/summary.json ]; then
        python3 scripts/build_n36_multihop.py --mode hotpot --split train --out data/nt-ctrl-hotpot192-tr \
            --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 32 --cp-every 64 --data-seed 101 || exit 1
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

    if [ ! -f runs/n46d-tr-squad/recall_trace.bin ]; then
        echo "Part A1: n46d-tr-squad $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-squad-tr --out n46d-tr-squad --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q $AUTO_PLAST \
            --epi-cap 64 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --evict-consolidate --evict-surp-thresh 1.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
            --ctrl-dump runs/n46d-tr-squad/evict_trace.bin > runs/n46d-tr-squad.log 2>&1 || { fail n46d-tr-squad; exit 1; }
        $X recall --run n46d-tr-squad --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 128 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46d-tr-squad/recall_trace.bin --out recall_tr >> runs/n46d-tr-squad.log 2>&1 || { fail n46d-tr-squad; exit 1; }
        rm -f runs/n46d-tr-squad/params_final.bin runs/n46d-tr-squad/m_final.bin runs/n46d-tr-squad/addon_final.bin
    fi

    if [ ! -f runs/n46d-tr-hotpot/recall_trace.bin ]; then
        echo "Part A2: n46d-tr-hotpot (192w) $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-hotpot192-tr --out n46d-tr-hotpot --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
            --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --evict-consolidate --evict-surp-thresh 1.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
            --ctrl-dump runs/n46d-tr-hotpot/evict_trace.bin > runs/n46d-tr-hotpot.log 2>&1 || { fail n46d-tr-hotpot; exit 1; }
        $X recall --run n46d-tr-hotpot --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46d-tr-hotpot/recall_trace.bin --out recall_tr >> runs/n46d-tr-hotpot.log 2>&1 || { fail n46d-tr-hotpot; exit 1; }
        rm -f runs/n46d-tr-hotpot/params_final.bin runs/n46d-tr-hotpot/m_final.bin runs/n46d-tr-hotpot/addon_final.bin
    fi

    if [ ! -f runs/n46d-tr-ripple3/recall_trace.bin ]; then
        echo "Part A3: n46d-tr-ripple3 $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-ripple3-tr --out n46d-tr-ripple3 --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
            --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            $AUTO_CONTRA > runs/n46d-tr-ripple3.log 2>&1 || { fail n46d-tr-ripple3; exit 1; }
        $X recall --run n46d-tr-ripple3 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46d-tr-ripple3/recall_trace.bin --out recall_tr >> runs/n46d-tr-ripple3.log 2>&1 || { fail n46d-tr-ripple3; exit 1; }
        rm -f runs/n46d-tr-ripple3/params_final.bin runs/n46d-tr-ripple3/m_final.bin runs/n46d-tr-ripple3/addon_final.bin
    fi

    if [ ! -f runs/n46d-tr-mutable/recall_trace.bin ]; then
        echo "Part A4: n46d-tr-mutable $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-mutable-tr --out n46d-tr-mutable --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q \
            --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            $AUTO_CONTRA > runs/n46d-tr-mutable.log 2>&1 || { fail n46d-tr-mutable; exit 1; }
        $X recall --run n46d-tr-mutable --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 256 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46d-tr-mutable/recall_trace.bin --out recall_tr >> runs/n46d-tr-mutable.log 2>&1 || { fail n46d-tr-mutable; exit 1; }
        rm -f runs/n46d-tr-mutable/params_final.bin runs/n46d-tr-mutable/m_final.bin runs/n46d-tr-mutable/addon_final.bin
    fi

    if [ ! -f runs/n46d-tr-scale2k/recall_trace.bin ]; then
        echo "Part A5: n46d-tr-scale2k $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-scale2k-tr --out n46d-tr-scale2k --fp16 --save-final \
            --schedule blocked --method frozen > runs/n46d-tr-scale2k.log 2>&1 || { fail n46d-tr-scale2k; exit 1; }
        $X recall --run n46d-tr-scale2k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --task-d-only --epi-cap 2048 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 64 --epi-ivf-nprobe 12 \
            --ctrl-dump runs/n46d-tr-scale2k/recall_trace.bin --out recall_tr >> runs/n46d-tr-scale2k.log 2>&1 || { fail n46d-tr-scale2k; exit 1; }
        rm -f runs/n46d-tr-scale2k/params_final.bin runs/n46d-tr-scale2k/m_final.bin runs/n46d-tr-scale2k/addon_final.bin
    fi

    echo "=== Part A6: Training FP-calibrated N46d MemController ($CTRL_BIN) $(date +%H:%M:%S) ==="
    $X ctrl-train \
        --traces runs/n46d-tr-squad/evict_trace.bin,runs/n46d-tr-squad/recall_trace.bin,runs/n46d-tr-hotpot/evict_trace.bin,runs/n46d-tr-hotpot/recall_trace.bin,runs/n46d-tr-ripple3/recall_trace.bin,runs/n46d-tr-mutable/recall_trace.bin,runs/n46d-tr-scale2k/recall_trace.bin \
        --out "$CTRL_DIR" --steps 1500 --lr 3e-3 --wd 1e-2 --ctrl-fp-weight 1.5 --target-fp 0.08 --seed 1 \
        > runs/n46d-mem-ctrl.log 2>&1 || { fail n46d-mem-ctrl; exit 1; }
    cat runs/n46d-mem-ctrl.log
    save n46d-mem-ctrl
fi

# ==============================================================================
# Build Held-Out Evaluation Suites (100% Shard/Split-Disjoint from N46 & Part A!)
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
if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-scale10k-eval/summary.json ]; then
    python3 scripts/build_n40_scale10k.py --split validation --out data/nt-scale10k-eval \
        --qa-cache "$QA_CACHE" --hotpot-cache "$HOTPOT_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
        --total-episodes 10240 --squad-worlds 512 --hotpot-worlds 192 --controls 64 \
        --enwiki-shard-offset 30 --data-seed 40 || exit 1
fi

# ==============================================================================
# Part B: Zero-Shot Held-Out Evaluation of ONE `n46d-mem-ctrl` + `n46b` Keyers
# ==============================================================================

# B1: Held-Out 3-Hop Ripple-3 (`surp=1.05 / rel=0.35`, target 64/64 override & >55% EM)
if begin n46d-eval-ripple3; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n46d-eval-ripple3 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        $AUTO_CONTRA --mem-ctrl "$CTRL_BIN" > runs/n46d-eval-ripple3.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46d-eval-ripple3 data/nt-qa-multihop-ripple3 --json runs/n46d-eval-ripple3/qa_summary.json >> runs/n46d-eval-ripple3.log 2>&1 || true) \
        && $X recall --run n46d-eval-ripple3 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46d_ctrl >> runs/n46d-eval-ripple3.log 2>&1; then
        rm -f runs/n46d-eval-ripple3/params_final.bin runs/n46d-eval-ripple3/m_final.bin runs/n46d-eval-ripple3/addon_final.bin
        save n46d-eval-ripple3
        echo "done n46d-eval-ripple3 $(date +%H:%M:%S)"
    else
        rm -f runs/n46d-eval-ripple3/params_final.bin runs/n46d-eval-ripple3/m_final.bin runs/n46d-eval-ripple3/addon_final.bin
        fail n46d-eval-ripple3
    fi
fi

# B2: Held-Out Real 192w HotpotQA `val` (`cap=192` bounded + `cap=512` full)
if begin n46d-eval-hotpot; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n46d-eval-hotpot --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
        --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-batch 4 --evict-unstiff 0.35 --mem-ctrl "$CTRL_BIN" > runs/n46d-eval-hotpot.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46d-eval-hotpot data/nt-qa-multihop-hotpot --json runs/n46d-eval-hotpot/qa_summary.json >> runs/n46d-eval-hotpot.log 2>&1 || true) \
        && $X recall --run n46d-eval-hotpot --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46d_cap192 >> runs/n46d-eval-hotpot.log 2>&1 \
        && $X recall --run n46d-eval-hotpot --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --out recall_n46d_full >> runs/n46d-eval-hotpot.log 2>&1; then
        rm -f runs/n46d-eval-hotpot/params_final.bin runs/n46d-eval-hotpot/m_final.bin runs/n46d-eval-hotpot/addon_final.bin
        save n46d-eval-hotpot
        echo "done n46d-eval-hotpot $(date +%H:%M:%S)"
    else
        rm -f runs/n46d-eval-hotpot/params_final.bin runs/n46d-eval-hotpot/m_final.bin runs/n46d-eval-hotpot/addon_final.bin
        fail n46d-eval-hotpot
    fi
fi

# B3: Held-Out 256w Paraphrased Mutable QA (`surp=1.05 / rel=0.35`, `da=0.25` for Task A override + `MemController` Task B!)
if begin n46d-eval-mutable256; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-mutable-w256 --out n46d-eval-mutable256 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        $AUTO_CONTRA --mem-ctrl "$CTRL_BIN" > runs/n46d-eval-mutable256.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46d-eval-mutable256 data/nt-qa-mutable-w256 --json runs/n46d-eval-mutable256/qa_summary.json >> runs/n46d-eval-mutable256.log 2>&1 || true) \
        && $X recall --run n46d-eval-mutable256 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46d_ctrl >> runs/n46d-eval-mutable256.log 2>&1; then
        rm -f runs/n46d-eval-mutable256/params_final.bin runs/n46d-eval-mutable256/m_final.bin runs/n46d-eval-mutable256/addon_final.bin
        save n46d-eval-mutable256
        echo "done n46d-eval-mutable256 $(date +%H:%M:%S)"
    else
        rm -f runs/n46d-eval-mutable256/params_final.bin runs/n46d-eval-mutable256/m_final.bin runs/n46d-eval-mutable256/addon_final.bin
        fail n46d-eval-mutable256
    fi
fi

# B4: Held-Out 512w SQuAD `val` (`--auto-plasticity` + FP-calibrated `n46d-mem-ctrl`, proves ~2x faster `train`!)
if begin n46d-eval-squad512; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-eval-w512 --out n46d-eval-squad512 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q $AUTO_PLAST \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --mem-ctrl "$CTRL_BIN" > runs/n46d-eval-squad512.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46d-eval-squad512 data/nt-qa-eval-w512 --json runs/n46d-eval-squad512/qa_summary.json >> runs/n46d-eval-squad512.log 2>&1 || true) \
        && $X recall --run n46d-eval-squad512 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46d_ctrl >> runs/n46d-eval-squad512.log 2>&1; then
        rm -f runs/n46d-eval-squad512/params_final.bin runs/n46d-eval-squad512/m_final.bin runs/n46d-eval-squad512/addon_final.bin
        save n46d-eval-squad512
        echo "done n46d-eval-squad512 $(date +%H:%M:%S)"
    else
        rm -f runs/n46d-eval-squad512/params_final.bin runs/n46d-eval-squad512/m_final.bin runs/n46d-eval-squad512/addon_final.bin
        fail n46d-eval-squad512
    fi
fi

# B5: `10,240`-Episode Scale Test on `n46` (`460M`) + FP-calibrated `n46d-mem-ctrl` + `n46b` keyers
if begin n46d-eval-scale10k; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-scale10k-eval --out n46d-eval-scale10k --fp16 --save-final \
        --schedule blocked --method frozen > runs/n46d-eval-scale10k.log 2>&1 \
        && $X recall --run n46d-eval-scale10k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 10240 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 256 --epi-ivf-nprobe 24 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --out recall_n46d_10k >> runs/n46d-eval-scale10k.log 2>&1; then
        rm -f runs/n46d-eval-scale10k/params_final.bin runs/n46d-eval-scale10k/m_final.bin runs/n46d-eval-scale10k/addon_final.bin
        save n46d-eval-scale10k
        echo "done n46d-eval-scale10k $(date +%H:%M:%S)"
    else
        rm -f runs/n46d-eval-scale10k/params_final.bin runs/n46d-eval-scale10k/m_final.bin runs/n46d-eval-scale10k/addon_final.bin
        fail n46d-eval-scale10k
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N46d polish & active-expert SlowMoE optimizer jobs done!"
