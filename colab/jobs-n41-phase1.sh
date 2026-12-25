#!/bin/sh
# N41 — Closed-Book Parametric Synthesis & Sleep-Time Reasoning (`339.1M`)
#
# Attacks the closed-book parametric `SlowMoE (M = 0)` vs episodic retrieval gap across three coordinated mechanisms:
#   1. Sleep-Time Grounded QA Synthesis & In-Context Teacher Distillation (`--sleep-synth`, `--ctx-distill-bridge`):
#      Prompts frozen `θ_0 (M = 0)` with `[A (, B (, C))]` to synthesize titled & title-free grounded Q&As,
#      self-verifies via format + non-echo + lexical grounding + in-context confidence + Context Information Gain,
#      and distills strictly on the `Answer:` span into closed-book `SlowMoE (M = 0)` (plus counterfactual v1 QA unlearning).
#   2. Focused Consolidation Plasticity (`--sleep-pin-all`):
#      Eliminates batch dilution so `cur`, `bridge`, and `synth_qa` slices receive full gradient steps alongside anchors.
#   3. Test-Time Multi-Hop Parametric Self-Recall (`--self-recall-hops 1..3`, 0 B external store):
#      Extracts causal entity cues from the question, chains 1-3 associative recall hops strictly inside `SlowMoE`
#      weights (`M = 0`), filters degenerate loops, and scores both raw self-recall and a causal Bayesian mixture.
#
# 4 controlled runs (~35 min total on Colab L4, auto-resumes via Drive `summary.json`, directly comparable
# against N39 & N40b controls already saved on Drive!):
#   1. `n41-ripple3-sleep-synth`           (~7 min)  : 3-Hop Ripple-3 (`384` eps) vs `n39-ripple3-sftmix3k-sembridge`
#   2. `n41-hotpot-cap192-sleep-synth`     (~8 min)  : Bounded `192w` HotpotQA `cap=192` vs `n40b-hotpot-cap192-evict`
#   3. `n41-hotpot-full-sleep-synth`       (~7 min)  : Full `192w` HotpotQA `cap=512` vs `n39-hotpot-sftmix3k-sembridge`
#   4. `n41-squad-w512-cap128-sleep-synth` (~14 min) : Bounded `512w` SQuAD `cap=128` vs `n40b-squad-w512-cap128-evict`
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
# Shared N41 Online Consolidation Presets (matched to N39/N40b + N41 Sleep Synthesis)
# ==============================================================================
C_SEM_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_SQUAD_N41="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
N41_SYNTH="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 2.5 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --ctx-distill-bridge"
N41_SYNTH_1HOP="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 2.5 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"

# ==============================================================================
# Run 1 (~7 min): 3-Hop Ripple-3 + Sleep QA Synthesis + Counterfactual Unlearning + 3-Hop Self-Recall
# Direct comparison vs `n39-ripple3-sftmix3k-sembridge`!
# ==============================================================================
if begin n41-ripple3-sleep-synth; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n41-ripple3-sleep-synth --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SEM_BRIDGE $N41_SYNTH $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n41-ripple3-sleep-synth.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41-ripple3-sleep-synth data/nt-qa-multihop-ripple3 --json runs/n41-ripple3-sleep-synth/qa_summary.json >> runs/n41-ripple3-sleep-synth.log 2>&1 || true
        $X recall --run n41-ripple3-sleep-synth --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-hops 3 --self-recall-bytes 128 --self-recall-blend 0.50 \
            --eval-data data/nt-enwiki-n17 --out recall_n41_sr3 >> runs/n41-ripple3-sleep-synth.log 2>&1 || fail n41-ripple3-sleep-synth
        rm -f runs/n41-ripple3-sleep-synth/params_final.bin runs/n41-ripple3-sleep-synth/m_final.bin runs/n41-ripple3-sleep-synth/addon_final.bin
        save n41-ripple3-sleep-synth
        echo "done n41-ripple3-sleep-synth $(date +%H:%M:%S)"
    else
        fail n41-ripple3-sleep-synth
    fi
fi

# ==============================================================================
# Run 2 (~8 min): Bounded 192w HotpotQA `cap=192` + Evict-Flush + Sleep QA Synthesis + 2-Hop Self-Recall
# Direct comparison vs `n40b-hotpot-cap192-evict` & `n40-hotpot-cap192-ctrl`!
# ==============================================================================
if begin n41-hotpot-cap192-sleep-synth; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n41-hotpot-cap192-sleep-synth --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SEM_BRIDGE $N41_SYNTH $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 1.8 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n41-hotpot-cap192-sleep-synth.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41-hotpot-cap192-sleep-synth data/nt-qa-multihop-hotpot --json runs/n41-hotpot-cap192-sleep-synth/qa_summary.json >> runs/n41-hotpot-cap192-sleep-synth.log 2>&1 || true
        $X recall --run n41-hotpot-cap192-sleep-synth --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-hops 2 --self-recall-bytes 128 --self-recall-blend 0.50 \
            --eval-data data/nt-enwiki-n17 --out recall_cap192_n41_sr2 >> runs/n41-hotpot-cap192-sleep-synth.log 2>&1 || fail n41-hotpot-cap192-sleep-synth
        rm -f runs/n41-hotpot-cap192-sleep-synth/params_final.bin runs/n41-hotpot-cap192-sleep-synth/m_final.bin runs/n41-hotpot-cap192-sleep-synth/addon_final.bin
        save n41-hotpot-cap192-sleep-synth
        echo "done n41-hotpot-cap192-sleep-synth $(date +%H:%M:%S)"
    else
        fail n41-hotpot-cap192-sleep-synth
    fi
fi

# ==============================================================================
# Run 3 (~7 min): Full 192w HotpotQA `cap=512` (All 456 Bridges) + Sleep QA Synthesis + 2-Hop Self-Recall
# Direct comparison vs `n39-hotpot-sftmix3k-sembridge`!
# ==============================================================================
if begin n41-hotpot-full-sleep-synth; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n41-hotpot-full-sleep-synth --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SEM_BRIDGE $N41_SYNTH $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n41-hotpot-full-sleep-synth.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41-hotpot-full-sleep-synth data/nt-qa-multihop-hotpot --json runs/n41-hotpot-full-sleep-synth/qa_summary.json >> runs/n41-hotpot-full-sleep-synth.log 2>&1 || true
        $X recall --run n41-hotpot-full-sleep-synth --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-hops 2 --self-recall-bytes 128 --self-recall-blend 0.50 \
            --eval-data data/nt-enwiki-n17 --out recall_full_n41_sr2 >> runs/n41-hotpot-full-sleep-synth.log 2>&1 || fail n41-hotpot-full-sleep-synth
        rm -f runs/n41-hotpot-full-sleep-synth/params_final.bin runs/n41-hotpot-full-sleep-synth/m_final.bin runs/n41-hotpot-full-sleep-synth/addon_final.bin
        save n41-hotpot-full-sleep-synth
        echo "done n41-hotpot-full-sleep-synth $(date +%H:%M:%S)"
    else
        fail n41-hotpot-full-sleep-synth
    fi
fi

# ==============================================================================
# Run 4 (~14 min): Bounded 512w SQuAD `cap=128` + Evict-Flush + Sleep QA Synthesis + 1-Hop Self-Recall
# Direct comparison vs `n40b-squad-w512-cap128-evict` & `n40-squad-w512-cap128-ctrl`!
# ==============================================================================
if begin n41-squad-w512-cap128-sleep-synth; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-eval-w512 --out n41-squad-w512-cap128-sleep-synth --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SQUAD_N41 $N41_SYNTH_1HOP $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 128 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 2.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n41-squad-w512-cap128-sleep-synth.log 2>&1; then
        python3 scripts/eval_qa.py runs/n41-squad-w512-cap128-sleep-synth data/nt-qa-eval-w512 --json runs/n41-squad-w512-cap128-sleep-synth/qa_summary.json >> runs/n41-squad-w512-cap128-sleep-synth.log 2>&1 || true
        $X recall --run n41-squad-w512-cap128-sleep-synth --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-hops 1 --self-recall-bytes 128 --self-recall-blend 0.50 \
            --eval-data data/nt-enwiki-n17 --out recall_cap128_n41_sr1 >> runs/n41-squad-w512-cap128-sleep-synth.log 2>&1 || fail n41-squad-w512-cap128-sleep-synth
        rm -f runs/n41-squad-w512-cap128-sleep-synth/params_final.bin runs/n41-squad-w512-cap128-sleep-synth/m_final.bin runs/n41-squad-w512-cap128-sleep-synth/addon_final.bin
        save n41-squad-w512-cap128-sleep-synth
        echo "done n41-squad-w512-cap128-sleep-synth $(date +%H:%M:%S)"
    else
        fail n41-squad-w512-cap128-sleep-synth
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
