#!/bin/sh
# N41b Phase 2 — Tag-Free Deductive Chains, Entity-Surprisal Plasticity & Verified Parametric Self-Recall (`339.1M`)
#
# Directly addresses all 4 bottlenecks diagnosed in N41 Phase 1 (reusing N39, N40b, and N41 Phase 1 controls on Drive!):
#   1. Unique-intro/revision QA synthesis (`~2x` faster `dream_seconds`) + SQuAD `(Part N)` stripping & degenerate-question filtering.
#   2. Tag-free deductive multi-hop chain compilation (`--sleep-tagfree-chain`, context-distilled from `[A, B, (C)]`)
#      so `SlowMoE (M = 0)` stores complete multi-hop chains accessible to tag-free `#000000` test-time self-recall.
#   3. Entity-surprisal focusing (`--surp-thresh 0.85`) + unlocked `SlowMoE` plasticity (`lr=8e-5`, `clip=0.008`, `steps=8`)
#      spending our newly gained `2x-7.6x` `dEnW` headroom strictly on novel facts/entities instead of routine syntax.
#   4. Factual-prose test-time self-recall prompting (`#000000\nTitle: <Cue>\n<Cue> `), sentence-boundary period fix,
#      and strictly causal Parametric Familiarity Verification (`--self-recall-min-lift 0.15` bpb).
#
# 4 controlled runs (~29 min total on Colab L4, auto-resumes via Drive `summary.json`):
#   1. `n41b-ripple3-chain-plastic`           (~6 min)  : 3-Hop Ripple-3 (`384` eps) vs `n41-ripple3` & `n39-ripple3`
#   2. `n41b-hotpot-cap192-chain-plastic`     (~6 min)  : Bounded `192w` HotpotQA `cap=192` vs `n41-hotpot-cap192` & `n40b`
#   3. `n41b-hotpot-full-chain-plastic`       (~6 min)  : Full `192w` HotpotQA `cap=512` vs `n41-hotpot-full` & `n39`
#   4. `n41b-squad-w512-cap128-chain-plastic` (~11 min) : Bounded `512w` SQuAD `cap=128` vs `n41-squad-cap128` & `n40b`
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
HOTPOT_CACHE=/content/cache_hotpot
QA_CACHE=/content/cache_qa
if [ -L runs ]; then rm runs; fi
mkdir -p runs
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
    echo "FAIL $1 (runs/$1.log)"; tail -16 "runs/$1.log"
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
    if fetch_meta "$cand"; then
        M_QA=$cand
        echo "Using QA/multi-hop checkpoint: $M_QA"
        break
    fi
done
if [ -z "$M_QA" ]; then
    echo "FAIL: no cached QA/multi-hop checkpoint found on Drive!"
    exit 1
fi

KEYER_DOC=""
for cand in n38-keyer-univ-doc n35b-keyer-qa-4dom-lohi n35-keyer-qa-4dom-lohi; do
    if fetch_keyer "$cand"; then
        KEYER_DOC="runs/$cand/keyer.bin"
        echo "Using doc-mean keyer: $KEYER_DOC"
        break
    fi
done

KEYER_MV=""
for cand in n38-keyer-univ-mv n35b-keyer-mv-qa-4dom n35-keyer-mv-qa-4dom; do
    if fetch_keyer "$cand"; then
        KEYER_MV="runs/$cand/keyer.bin"
        echo "Using multi-vec keyer: $KEYER_MV"
        break
    fi
done

if [ -z "$KEYER_DOC" ] || [ -z "$KEYER_MV" ]; then
    echo "FAIL: cached doc/mv keyers not found on Drive!"
    exit 1
fi

# ==============================================================================
# Step 1: Build Evaluation Datasets (Cached on Colab VM)
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    echo "building data/nt-enwiki-n17 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
fi

if [ ! -f data/nt-qa-multihop-ripple3/summary.json ]; then
    echo "building data/nt-qa-multihop-ripple3 (3-hop ripple: 384 episodes) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-qa-multihop-ripple3 \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    echo "building data/nt-qa-multihop-hotpot (192 HotpotQA val worlds = 384 articles) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode hotpot --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    echo "building data/nt-qa-eval-w512 (512 disjoint SQuAD validation worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

# ==============================================================================
# Shared N41b Online Consolidation Presets (Entity-Surprisal Focusing + Unlocked Plasticity + Tag-Free Chains)
# ==============================================================================
C_BRIDGE_N41B="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_SQUAD_N41B="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.007 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 7 --lr 7.0e-5"
N41B_SYNTH="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --ctx-distill-bridge --sleep-tagfree-chain"
N41B_SYNTH_1HOP="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --sleep-tagfree-chain"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"

# ==============================================================================
# Run 1 (~6 min): 3-Hop Ripple-3 + Tag-Free Deductive Chain + Surprisal Plasticity + Verified 3-Hop Self-Recall
# ==============================================================================
if begin n41b-ripple3-chain-plastic; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n41b-ripple3-chain-plastic --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE_N41B $N41B_SYNTH $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n41b-ripple3-chain-plastic.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41b-ripple3-chain-plastic data/nt-qa-multihop-ripple3 --json runs/n41b-ripple3-chain-plastic/qa_summary.json >> runs/n41b-ripple3-chain-plastic.log 2>&1 || true
        $X recall --run n41b-ripple3-chain-plastic --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-hops 3 --self-recall-bytes 128 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n41b_sr3 >> runs/n41b-ripple3-chain-plastic.log 2>&1 || fail n41b-ripple3-chain-plastic
        rm -f runs/n41b-ripple3-chain-plastic/params_final.bin runs/n41b-ripple3-chain-plastic/m_final.bin runs/n41b-ripple3-chain-plastic/addon_final.bin
        save n41b-ripple3-chain-plastic
        echo "done n41b-ripple3-chain-plastic $(date +%H:%M:%S)"
    else
        fail n41b-ripple3-chain-plastic
    fi
fi

# ==============================================================================
# Run 2 (~6 min): Bounded 192w HotpotQA `cap=192` + Evict-Flush + Tag-Free Chains + Verified 2-Hop Self-Recall
# ==============================================================================
if begin n41b-hotpot-cap192-chain-plastic; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n41b-hotpot-cap192-chain-plastic --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE_N41B $N41B_SYNTH $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 1.8 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n41b-hotpot-cap192-chain-plastic.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41b-hotpot-cap192-chain-plastic data/nt-qa-multihop-hotpot --json runs/n41b-hotpot-cap192-chain-plastic/qa_summary.json >> runs/n41b-hotpot-cap192-chain-plastic.log 2>&1 || true
        $X recall --run n41b-hotpot-cap192-chain-plastic --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-hops 2 --self-recall-bytes 128 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_cap192_n41b_sr2 >> runs/n41b-hotpot-cap192-chain-plastic.log 2>&1 || fail n41b-hotpot-cap192-chain-plastic
        rm -f runs/n41b-hotpot-cap192-chain-plastic/params_final.bin runs/n41b-hotpot-cap192-chain-plastic/m_final.bin runs/n41b-hotpot-cap192-chain-plastic/addon_final.bin
        save n41b-hotpot-cap192-chain-plastic
        echo "done n41b-hotpot-cap192-chain-plastic $(date +%H:%M:%S)"
    else
        fail n41b-hotpot-cap192-chain-plastic
    fi
fi

# ==============================================================================
# Run 3 (~6 min): Full 192w HotpotQA `cap=512` (All 456 Bridges) + Tag-Free Chains + Verified 2-Hop Self-Recall
# ==============================================================================
if begin n41b-hotpot-full-chain-plastic; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n41b-hotpot-full-chain-plastic --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE_N41B $N41B_SYNTH $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n41b-hotpot-full-chain-plastic.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41b-hotpot-full-chain-plastic data/nt-qa-multihop-hotpot --json runs/n41b-hotpot-full-chain-plastic/qa_summary.json >> runs/n41b-hotpot-full-chain-plastic.log 2>&1 || true
        $X recall --run n41b-hotpot-full-chain-plastic --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-hops 2 --self-recall-bytes 128 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_full_n41b_sr2 >> runs/n41b-hotpot-full-chain-plastic.log 2>&1 || fail n41b-hotpot-full-chain-plastic
        rm -f runs/n41b-hotpot-full-chain-plastic/params_final.bin runs/n41b-hotpot-full-chain-plastic/m_final.bin runs/n41b-hotpot-full-chain-plastic/addon_final.bin
        save n41b-hotpot-full-chain-plastic
        echo "done n41b-hotpot-full-chain-plastic $(date +%H:%M:%S)"
    else
        fail n41b-hotpot-full-chain-plastic
    fi
fi

# ==============================================================================
# Run 4 (~11 min): Bounded 512w SQuAD `cap=128` + Evict-Flush + Cleaned QA Synth + Verified 1-Hop Self-Recall
# ==============================================================================
if begin n41b-squad-w512-cap128-chain-plastic; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-eval-w512 --out n41b-squad-w512-cap128-chain-plastic --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SQUAD_N41B $N41B_SYNTH_1HOP $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 128 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 2.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n41b-squad-w512-cap128-chain-plastic.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41b-squad-w512-cap128-chain-plastic data/nt-qa-eval-w512 --json runs/n41b-squad-w512-cap128-chain-plastic/qa_summary.json >> runs/n41b-squad-w512-cap128-chain-plastic.log 2>&1 || true
        $X recall --run n41b-squad-w512-cap128-chain-plastic --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-hops 1 --self-recall-bytes 128 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_cap128_n41b_sr1 >> runs/n41b-squad-w512-cap128-chain-plastic.log 2>&1 || fail n41b-squad-w512-cap128-chain-plastic
        rm -f runs/n41b-squad-w512-cap128-chain-plastic/params_final.bin runs/n41b-squad-w512-cap128-chain-plastic/m_final.bin runs/n41b-squad-w512-cap128-chain-plastic/addon_final.bin
        save n41b-squad-w512-cap128-chain-plastic
        echo "done n41b-squad-w512-cap128-chain-plastic $(date +%H:%M:%S)"
    else
        fail n41b-squad-w512-cap128-chain-plastic
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
