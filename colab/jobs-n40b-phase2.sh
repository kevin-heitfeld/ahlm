#!/bin/sh
# N40b — Sublinear 10K+ Retrieval Speedup, EVT Reranker FP Fix, & Dedicated Eviction-Flush Consolidation (`339.1M`)
#
# Directly fixes all 4 bottlenecks discovered in N40 Phase 1 (reusing N40 control runs on Drive!):
#   1. Exact Prefix-Filtered 4-Gram Inverted Index in `queryContent`: eliminates the `37.65 ms/q` linear Bloom scan!
#   2. PLAID-style 2-Stage Centroid-MaxSim IVF in `mv_ivf` (`C=256, P=16/24`): eliminates `60%+` slot evaluation!
#   3. Fixed `rerank` Gate (B) respecting `--epi-ent-cos > 1.0` + tightened EVT floors: slashes `512w` SQuAD & `10K` FP!
#   4. Top-Quartile Factual Surprisal Gating + Dedicated 2-Pass Eviction-Flush Cycles + `--evict-unstiff 0.35`:
#      fires cleanly on unmemorized entities in SQuAD/HotpotQA AND runs full dedicated anchor-protected eviction flushes!
#
# 4 targeted runs (~45 min total on Colab L4, auto-resumes via Drive `summary.json`):
#   1. `n40b-scale10k-retrieval`        (~4 min)  : `10,240`-episode latency + recall + FP + Task B QA (`C=0`, `C=128 P=12`, `C=256 P=16/24`)
#   2. `n40b-squad-w512-cap128-evict`   (~10 min) : `512w` SQuAD `cap=128` dedicated eviction consolidation + fixed `rerank` Task D (`512w`)
#   3. `n40b-hotpot-cap192-evict`       (~6 min)  : `192w` HotpotQA `cap=192` dedicated eviction+bridge consolidation + fixed `rerank`
#   4. `n40b-seq4-cap256-evict`         (~25 min) : `1,024w` 4-domain sequential `cap=256` dedicated eviction consolidation
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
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

M_BASE=""
for cand in n28-bdet512-hmoe256-enwiki-144k "$M_QA"; do
    if fetch_meta "$cand"; then
        M_BASE=$cand
        echo "Using 4-domain prose checkpoint: $M_BASE"
        break
    fi
done

KEYER_DOC=""
for cand in n38-keyer-univ-doc n35b-keyer-qa-4dom-lohi n35-keyer-qa-4dom-lohi n28-keyer-4dom-lohi; do
    if fetch_keyer "$cand"; then
        KEYER_DOC="runs/$cand/keyer.bin"
        echo "Using doc-mean keyer: $KEYER_DOC"
        break
    fi
done

KEYER_MV=""
for cand in n38-keyer-univ-mv n35b-keyer-mv-qa-4dom n35-keyer-mv-qa-4dom n32-keyer-mv-4dom; do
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

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    echo "building data/nt-qa-eval-w512 (512 disjoint SQuAD validation worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    echo "building data/nt-qa-multihop-hotpot (192 HotpotQA val worlds = 384 articles) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode hotpot --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-seq4-w1024-n40/summary.json ]; then
    echo "building data/nt-seq4-w1024-n40 (1,024 4-domain sequential worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-seq4-w1024-n40 \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 1 \
        --enwiki-shard-offset 20 --ood-shard-offset 0 \
        --worlds-per-domain 256 --docs-per-world 4 --episodic-per-domain 8 --controls-per-domain 8 \
        --tests-per-world 2 --blocked-cp-every 64 --schedules blocked || exit 1
fi

if [ ! -f data/nt-scale10k-eval/summary.json ]; then
    echo "building data/nt-scale10k-eval (10,240 authentic episodes: 512 SQuAD + 384 HotpotQA + 9,344 EnWiki + 64 controls) $(date +%H:%M:%S)"
    python3 scripts/build_n40_scale10k.py --out data/nt-scale10k-eval \
        --qa-cache "$QA_CACHE" --hotpot-cache "$HOTPOT_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
        --total-episodes 10240 --squad-worlds 512 --hotpot-worlds 192 --controls 64 \
        --enwiki-shard-offset 30 --data-seed 40 || exit 1
fi

# ==============================================================================
# Shared N40b Online Consolidation Presets (exact match to N40 controls + N40b eviction fixes)
# ==============================================================================
C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
C_SEM_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"

# ==============================================================================
# Run 1 (~4 min): 10,240-Episode Sublinear Retrieval Speedup + Fixed EVT Reranker
# Compares Exact Linear (with sublinear queryContent) vs IVF C=128 P=12 vs IVF C=256 P=16 vs IVF C=256 P=24 + Task B QA!
# ==============================================================================
if begin n40b-scale10k-retrieval; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-scale10k-eval --out n40b-scale10k-retrieval --fp16 --save-final \
        --schedule blocked --method frozen > runs/n40b-scale10k-retrieval.log 2>&1; then
        $X recall --run n40b-scale10k-retrieval --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --task-d-only --epi-cap 10240 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 0 \
            --out recall_10k_n40b_linear >> runs/n40b-scale10k-retrieval.log 2>&1 && \
        $X recall --run n40b-scale10k-retrieval --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --task-d-only --epi-cap 10240 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 128 --epi-ivf-nprobe 12 \
            --out recall_10k_n40b_ivf128_p12 >> runs/n40b-scale10k-retrieval.log 2>&1 && \
        $X recall --run n40b-scale10k-retrieval --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --task-d-only --epi-cap 10240 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 256 --epi-ivf-nprobe 16 \
            --out recall_10k_n40b_ivf256_p16 >> runs/n40b-scale10k-retrieval.log 2>&1 && \
        $X recall --run n40b-scale10k-retrieval --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 10240 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 256 --epi-ivf-nprobe 24 \
            --epi-hops 2 --epi-hops-adaptive --epi-task-b-tagfree \
            --out recall_10k_n40b_ivf256_p24_full >> runs/n40b-scale10k-retrieval.log 2>&1 || fail n40b-scale10k-retrieval
        rm -f runs/n40b-scale10k-retrieval/params_final.bin runs/n40b-scale10k-retrieval/m_final.bin runs/n40b-scale10k-retrieval/addon_final.bin
        save n40b-scale10k-retrieval
        echo "done n40b-scale10k-retrieval $(date +%H:%M:%S)"
    else
        fail n40b-scale10k-retrieval
    fi
fi

# ==============================================================================
# Run 2 (~10 min): 512w SQuAD `cap=128` Dedicated Eviction-Flush Consolidation + Fixed Reranker (vs n40-squad-w512-cap128-ctrl)
# ==============================================================================
if begin n40b-squad-w512-cap128-evict; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-eval-w512 --out n40b-squad-w512-cap128-evict --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 128 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 2.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n40b-squad-w512-cap128-evict.log 2>&1; then
        python3 scripts/eval_qa.py runs/n40b-squad-w512-cap128-evict data/nt-qa-eval-w512 --json runs/n40b-squad-w512-cap128-evict/qa_summary.json >> runs/n40b-squad-w512-cap128-evict.log 2>&1 || true
        $X recall --run n40b-squad-w512-cap128-evict --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_cap128_rerank >> runs/n40b-squad-w512-cap128-evict.log 2>&1 && \
        $X recall --run n40b-squad-w512-cap128-evict --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --task-d-only --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 \
            --out recall_w512_taskd_rerank >> runs/n40b-squad-w512-cap128-evict.log 2>&1 || fail n40b-squad-w512-cap128-evict
        rm -f runs/n40b-squad-w512-cap128-evict/params_final.bin runs/n40b-squad-w512-cap128-evict/m_final.bin runs/n40b-squad-w512-cap128-evict/addon_final.bin
        save n40b-squad-w512-cap128-evict
        echo "done n40b-squad-w512-cap128-evict $(date +%H:%M:%S)"
    else
        fail n40b-squad-w512-cap128-evict
    fi
fi

# ==============================================================================
# Run 3 (~6 min): 192w HotpotQA `cap=192` Dedicated Eviction+Bridge Consolidation + Fixed Reranker (vs n40-hotpot-cap192-ctrl)
# ==============================================================================
if begin n40b-hotpot-cap192-evict; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n40b-hotpot-cap192-evict --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SEM_BRIDGE $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 1.8 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n40b-hotpot-cap192-evict.log 2>&1; then
        python3 scripts/eval_qa.py runs/n40b-hotpot-cap192-evict data/nt-qa-multihop-hotpot --json runs/n40b-hotpot-cap192-evict/qa_summary.json >> runs/n40b-hotpot-cap192-evict.log 2>&1 || true
        $X recall --run n40b-hotpot-cap192-evict --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_cap192_rerank >> runs/n40b-hotpot-cap192-evict.log 2>&1 || fail n40b-hotpot-cap192-evict
        rm -f runs/n40b-hotpot-cap192-evict/params_final.bin runs/n40b-hotpot-cap192-evict/m_final.bin runs/n40b-hotpot-cap192-evict/addon_final.bin
        save n40b-hotpot-cap192-evict
        echo "done n40b-hotpot-cap192-evict $(date +%H:%M:%S)"
    else
        fail n40b-hotpot-cap192-evict
    fi
fi

# ==============================================================================
# Run 4 (~25 min): 1,024w 4-Domain Sequential `cap=256` Dedicated Eviction-Flush Consolidation (vs n40-seq4-cap256-ctrl)
# ==============================================================================
if begin n40b-seq4-cap256-evict; then
    if $X online --run "$M_BASE" --params best_params.bin --data data/nt-seq4-w1024-n40 --out n40b-seq4-cap256-evict --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 2.5 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n40b-seq4-cap256-evict.log 2>&1; then
        $X recall --run n40b-seq4-cap256-evict --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 \
            --eval-data data/nt-enwiki-n17 --out recall_cap256_rerank >> runs/n40b-seq4-cap256-evict.log 2>&1 || fail n40b-seq4-cap256-evict
        rm -f runs/n40b-seq4-cap256-evict/params_final.bin runs/n40b-seq4-cap256-evict/m_final.bin runs/n40b-seq4-cap256-evict/addon_final.bin
        save n40b-seq4-cap256-evict
        echo "done n40b-seq4-cap256-evict $(date +%H:%M:%S)"
    else
        fail n40b-seq4-cap256-evict
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
