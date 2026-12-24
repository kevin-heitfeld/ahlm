#!/bin/sh
# N36 — Multi-Hop / Compositional Continual QA & Ripple-Effect Belief Revision (`339.1M`)
#
# Motivation:
#   Single-hop continual QA & paraphrased belief revision are solved at 339.1M scale (N31–N35b).
#   N36 opens the compositional multi-hop frontier where the answer does NOT exist in any single
#   document, requiring `k = 2` iterative episodic chaining (`--epi-hops 2`) + 3-timescale CLS:
#     1. `nt-qa-multihop-ripple` (Compositional 2-Hop Ripple Belief Revision):
#        Phase 1a teaches 192 independent Director biographies (`B -> university, instrument, city`);
#        Phase 1b teaches 128 Org dossiers (`Org -> Director_v1`);
#        Phase 2 revises ONLY 64 mutable Orgs (`Org -> Director_v2`) without touching `Director_v2`.
#        Held-out questions ask about Org's director's university/instrument/city with ZERO mention
#        of any director's name — testing single-hop (`hops=1`) failure vs 2-hop (`hops=2`) ripple!
#     2. `nt-qa-multihop-hotpot` (Real Human-Written 2-Hop HotpotQA `validation`):
#        192 title-disjoint HotpotQA `validation` bridge/comparison questions (`384` separate
#        Wikipedia supporting articles split across stream halves), raw `Question:` probes (NO Title!).
#     3. Lightweight 2-Hop Compositional SFT (`n36-n28-multihop-sft`, ~8 min from `n31-n28-qa-sft`
#        on HotpotQA `train` + 20% EnWiki fluency) compared head-to-head against zero-shot `n31-n28-qa-sft`!
#
# 5 runs (~1.5 h total on Colab L4, auto-resumes via Drive `summary.json`):
#   1. `n36-n28-multihop-sft`          : 2-hop compositional SFT (3,000 steps from `n31-n28-qa-sft`, ~8 min)
#   2. `n36-ripple-zeroshot-sft31`     : Zero-shot `n31-n28-qa-sft` on `nt-qa-multihop-ripple` (`hop1` vs `hop2` vs `oracle2`)
#   3. `n36-ripple-multihop-sft36`     : 2-hop-adapted `n36-n28-multihop-sft` on `nt-qa-multihop-ripple`
#   4. `n36-hotpot-zeroshot-sft31`     : Zero-shot `n31-n28-qa-sft` on `nt-qa-multihop-hotpot` (`hop1` vs `hop2` vs `oracle2`)
#   5. `n36-hotpot-multihop-sft36`     : 2-hop-adapted `n36-n28-multihop-sft` on `nt-qa-multihop-hotpot`
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
HOTPOT_CACHE=/content/cache_hotpot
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

online_multihop_n36() {
    name=$1; meta=$2; data_dir=$3; epi_cap=$4; epi_bytes=$5
    doc_k=$6; mv_k=$7; shift 7
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --data "$data_dir" --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_qa.py "runs/$name" "$data_dir" --json "runs/$name/qa_summary.json" >> "runs/$name.log" 2>&1 || true

    # 1. Single-hop baseline (`--epi-hops 1`, 100% tag-free `z_mv_sem`) — demonstrates single-hop ceiling!
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes "$epi_bytes" --epi-key mv_sem --epi-keyer "$doc_k" --epi-mv-keyer "$mv_k" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --epi-z-fusion --epi-z-admit 4.5 --epi-hops 1 --epi-task-b-tagfree \
        --eval-data data/nt-enwiki-n17 --out recall_hop1_tfb >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi

    # 2. 100% Tag-Free 2-Hop Iterative Chaining (`--epi-hops 2`, `z_mv_sem` + bridge chaining)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes "$epi_bytes" --epi-key mv_sem --epi-keyer "$doc_k" --epi-mv-keyer "$mv_k" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --epi-z-fusion --epi-z-admit 4.5 --epi-hops 2 --epi-task-b-tagfree \
        --out recall_hop2_tfb >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi

    # 3. Oracle 2-Hop Upper Bound (`--epi-key tag --epi-hops 2`, ground-truth `[E1*, E2*]` pair)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes "$epi_bytes" --epi-key tag --epi-delta-alpha 0.25 --epi-hops 2 \
        --out recall_hop2_tag >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi

    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|qa-.*-summary|Multi-hop|slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Datasets & Cached Artifacts
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    echo "building data/nt-enwiki-n17 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
fi

if [ ! -f data/nt-qa-multihop-ripple/summary.json ]; then
    echo "building data/nt-qa-multihop-ripple (64 mutable ripple + 64 stable 2-hop chains) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode ripple --out data/nt-qa-multihop-ripple \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    echo "building data/nt-qa-multihop-hotpot (192 HotpotQA validation 2-hop worlds = 384 articles) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode hotpot --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f "$DRIVE_RUNS/n36-n28-multihop-sft/best_params.bin" ] && [ ! -f data/nt-qa-multihop-sft/summary.json ]; then
    echo "building data/nt-qa-multihop-sft (8,000 HotpotQA train 2-hop + 20% EnWiki fluency) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode sft --out data/nt-qa-multihop-sft \
        --hotpot-cache "$HOTPOT_CACHE" --enwiki-cache "$ENWIKI_CACHE" --enwiki-mix 0.20 \
        --train-windows 8000 --val-pairs 128 --data-seed 36 || exit 1
fi

M_SFT31=n31-n28-qa-sft
if ! fetch_meta "$M_SFT31"; then echo "FAIL: cached $M_SFT31 not found on Drive!"; exit 1; fi
if ! fetch_keyer n28-keyer-4dom-lohi; then echo "FAIL: cached n28-keyer-4dom-lohi not found on Drive!"; exit 1; fi
if ! fetch_keyer n32-keyer-mv-4dom; then echo "FAIL: cached n32-keyer-mv-4dom not found on Drive!"; exit 1; fi
fetch_keyer n35-keyer-qa-4dom-lohi || true
fetch_keyer n35-keyer-mv-qa-4dom || true

KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin
KEYER_MV=runs/n32-keyer-mv-4dom/keyer.bin
KEYER_QA_DOC=runs/n35-keyer-qa-4dom-lohi/keyer.bin
KEYER_QA_MV=runs/n35-keyer-mv-qa-4dom/keyer.bin
[ ! -f "$KEYER_QA_DOC" ] && KEYER_QA_DOC=$KEYER_N28
[ ! -f "$KEYER_QA_MV" ] && KEYER_QA_MV=$KEYER_MV

# ==============================================================================
# Part A: Lightweight 2-Hop Compositional QA SFT (~8 min on L4 from `n31-n28-qa-sft`)
# ==============================================================================
M_SFT36=n36-n28-multihop-sft
if [ -f "$DRIVE_RUNS/$M_SFT36/best_params.bin" ]; then
    fetch_meta "$M_SFT36"
    echo "skip $M_SFT36 (cached on Drive)"
elif begin "$M_SFT36"; then
    if ! $X train --data data/nt-qa-multihop-sft --run "$M_SFT36" --init-from "runs/$M_SFT31/best_params.bin" \
        --arch bdet --d-model 512 --heads 8 --d-ff 2048 --enc-layers 2 --main-layers 7 --dec-layers 2 \
        --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
        --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-layer 1 --mem-bal 0.002 --mem-write-l1 0.002 --mem-reset 2 \
        --moe-experts 256 --moe-topk 2 --moe-dff 192 --moe-topic-ema 0.02 --moe-bal 0.01 \
        --batch 4 --grad-accum 2 --steps 1500 --warmup 100 --lr 6.0e-5 --wd 0.05 --clip 1.0 \
        --eval-every 300 --log-every 100 --ckpt-every 0 --fp16 --seed 36 > "runs/$M_SFT36.log" 2>&1; then
        fail "$M_SFT36"
    else
        save "$M_SFT36"
        echo "done $M_SFT36 $(date +%H:%M:%S): $(tail -6 "runs/$M_SFT36.log" | tr '\n' ' ')"
    fi
fi

# ==============================================================================
# Shared N34/N36 Online Consolidation Presets
# ==============================================================================
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
EPI_MH="--epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Part B: Compositional 2-Hop Ripple Belief Revision (`nt-qa-multihop-ripple`)
# ==============================================================================
online_multihop_n36 n36-ripple-zeroshot-sft31 $M_SFT31 data/nt-qa-multihop-ripple 512 512 \
    "$KEYER_N28" "$KEYER_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $EPI_MH \
    --revision-unstiff 0.75 --revision-unlearn 2.0

online_multihop_n36 n36-ripple-multihop-sft36 $M_SFT36 data/nt-qa-multihop-ripple 512 512 \
    "$KEYER_N28" "$KEYER_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $EPI_MH \
    --revision-unstiff 0.75 --revision-unlearn 2.0

# ==============================================================================
# Part C: Real Human-Written 2-Hop HotpotQA Validation (`nt-qa-multihop-hotpot`)
# ==============================================================================
online_multihop_n36 n36-hotpot-zeroshot-sft31 $M_SFT31 data/nt-qa-multihop-hotpot 512 512 \
    "$KEYER_QA_DOC" "$KEYER_QA_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $ADDON_N34 $EPI_MH

online_multihop_n36 n36-hotpot-multihop-sft36 $M_SFT36 data/nt-qa-multihop-hotpot 512 512 \
    "$KEYER_QA_DOC" "$KEYER_QA_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $ADDON_N34 $EPI_MH

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
