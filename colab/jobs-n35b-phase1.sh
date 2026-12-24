#!/bin/sh
# N35b — Article-Disjoint QA-Aware Keyer Calibration & Query-Time Z-Score Admission (`339.1M`)
#
# Motivation from N35:
#   N35 proved two clean wins:
#     1. `--epi-z-fusion` jumped `256w` mutable QA `mv_sem` Task B prec `+11.7 pp` (`75.5% -> 87.2%`)
#        and `slow_epi` EM `+4.54 pp` (`29.98% -> 34.52%`, beating `embed`!) with zero retraining.
#     2. QA-aware keyers (`n35-keyer-qa`) cut `512w` SQuAD `xpara` FP `2.15x` (`87.5% -> 40.6%`),
#        raised Task B prec `+6.6 pp` (`72.8% -> 79.4%`), and hit `95.6%` prec @ `0.0%` FP on
#        `256w` mutable QA — but inflated `cal_thresh` to `0.757 / 0.879` because sibling paragraphs
#        from the same Wikipedia article (`"Normans"`, `"Normans (Part 4)"`) leaked into `val_ctrl`!
#
#   N35b fixes BOTH:
#     1. Article-disjoint train/val/ctrl grouping in `keyer.zig` (`extractBaseTitleHash`) so hard
#        same-article negatives stay inside `train` while `val_ctrl` has ZERO article overlap!
#     2. Query-time Z-score admission (`--epi-z-admit 4.5`: admits sharp `z >= 4.5, z_margin >= 1.25,
#        sim >= 0.35` matches even below conservative raw cosine thresholds).
#
# 4 fast runs (~50-55 min total on Colab L4, auto-resumes via Drive `summary.json`):
#   1. `n35b-keyer-qa-4dom-lohi` : Article-disjoint doc-mean QA+4dom keyer (`M_SFT`)
#   2. `n35b-keyer-mv-qa-4dom`   : Article-disjoint `K=6` MaxSim QA+4dom keyer (`M_SFT`)
#   3. `n35b-qa-eval-w512`       : 512w SQuAD `val` ablations (`n35b_cal`, `n35b_zad45`, `embed_n35b`, `old_zad45`, `n35a_zad45`)
#   4. `n35b-qa-mutable-w256`    : 256w Paraphrased Mutable QA (same 5 ablations!)
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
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
    echo "done $name $(date +%H:%M:%S): $(cat "runs/$name.log" | tr '\n' ' ')"
}

online_qa_n35b() {
    name=$1; meta=$2; data_dir=$3; epi_cap=$4
    old_doc_k=$5; old_mv_k=$6; shift 6
    n35a_doc_k=$1; n35a_mv_k=$2; n35b_doc_k=$3; n35b_mv_k=$4
    shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --data "$data_dir" --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_qa.py "runs/$name" "$data_dir" --json "runs/$name/qa_summary.json" >> "runs/$name.log" 2>&1 || true

    # 1. Article-disjoint N35b QA-aware keyers + Z-fusion (calibrated threshold only)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes 256 --epi-key mv_sem --epi-keyer "$n35b_doc_k" --epi-mv-keyer "$n35b_mv_k" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --epi-z-fusion --epi-task-b-tagfree --eval-data data/nt-enwiki-n17 --out recall_z_n35b_cal >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi

    # 2. Article-disjoint N35b QA-aware keyers + Z-fusion + Z-admission (`--epi-z-admit 4.5`)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes 256 --epi-key mv_sem --epi-keyer "$n35b_doc_k" --epi-mv-keyer "$n35b_mv_k" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree --out recall_z_n35b_zad45 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi

    # 3. Article-disjoint N35b doc-mean `embed` solo
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes 256 --epi-key embed --epi-keyer "$n35b_doc_k" --epi-delta-alpha 0.25 \
        --epi-task-b-tagfree --out recall_embed_n35b >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi

    # 4. Old prose keyers (`n28/n32`) + Z-fusion + Z-admission (`--epi-z-admit 4.5`)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes 256 --epi-key mv_sem --epi-keyer "$old_doc_k" --epi-mv-keyer "$old_mv_k" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree --out recall_z_old_zad45 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi

    # 5. Existing N35a QA keyers (`0.757/0.879`) rescued by Z-admission (`--epi-z-admit 4.5`)
    if [ -f "$n35a_doc_k" ] && [ -f "$n35a_mv_k" ]; then
        $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap "$epi_cap" --epi-bytes 256 --epi-key mv_sem --epi-keyer "$n35a_doc_k" --epi-mv-keyer "$n35a_mv_k" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree --out recall_z_n35a_zad45 >> "runs/$name.log" 2>&1 || true
    fi

    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|qa-.*-summary|  z_mv_sem|slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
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

NEED_KEYER_DATA=0
if [ ! -f "$DRIVE_RUNS/n35b-keyer-qa-4dom-lohi/keyer.bin" ] || [ ! -f "$DRIVE_RUNS/n35b-keyer-mv-qa-4dom/keyer.bin" ]; then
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
    echo "building data/nt-qa-keyer-train (1,536 strictly disjoint SQuAD train QA worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode keyer --out data/nt-qa-keyer-train \
        --qa-cache "$QA_CACHE" --worlds 1536 --docs-per-world 4 --data-seed 35 || exit 1
fi

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    echo "building data/nt-qa-eval-w512 (512 disjoint SQuAD validation worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    echo "building data/nt-qa-mutable-w256 (128 mutable v1->v2 + 128 stable paraphrased QA) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi

M_SFT=n31-n28-qa-sft
if ! fetch_meta "$M_SFT"; then echo "FAIL: cached $M_SFT not found on Drive!"; exit 1; fi
if ! fetch_keyer n28-keyer-4dom-lohi; then echo "FAIL: cached n28-keyer-4dom-lohi not found on Drive!"; exit 1; fi
if ! fetch_keyer n32-keyer-mv-4dom; then echo "FAIL: cached n32-keyer-mv-4dom not found on Drive!"; exit 1; fi
fetch_keyer n35-keyer-qa-4dom-lohi || true
fetch_keyer n35-keyer-mv-qa-4dom || true

KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin
KEYER_MV=runs/n32-keyer-mv-4dom/keyer.bin
KEYER_N35A_DOC=runs/n35-keyer-qa-4dom-lohi/keyer.bin
KEYER_N35A_MV=runs/n35-keyer-mv-qa-4dom/keyer.bin

# ==============================================================================
# Part A: Train Article-Disjoint QA-Aware Keyers (`M_SFT`)
# ==============================================================================
run_keyer_train n35b-keyer-qa-4dom-lohi $M_SFT \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi \
    --steps 1500 --batch 128 --lr 1.0e-3 --wd 2.0e-2 --keyer-hid 256 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

run_keyer_train n35b-keyer-mv-qa-4dom $M_SFT \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi --keyer-chunks 6 \
    --steps 1200 --batch 64 --lr 1.0e-3 --wd 2.0e-2 --keyer-hid 256 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

KEYER_N35B_DOC=runs/n35b-keyer-qa-4dom-lohi/keyer.bin
KEYER_N35B_MV=runs/n35b-keyer-mv-qa-4dom/keyer.bin

# ==============================================================================
# Part B: Controlled Ablations on `512w` SQuAD `val` & `256w` Paraphrased Mutable QA
# ==============================================================================
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
EPI_512="--epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

online_qa_n35b n35b-qa-eval-w512 $M_SFT data/nt-qa-eval-w512 512 \
    "$KEYER_N28" "$KEYER_MV" "$KEYER_N35A_DOC" "$KEYER_N35A_MV" "$KEYER_N35B_DOC" "$KEYER_N35B_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $ADDON_N34 $EPI_512

online_qa_n35b n35b-qa-mutable-w256 $M_SFT data/nt-qa-mutable-w256 512 \
    "$KEYER_N28" "$KEYER_MV" "$KEYER_N35A_DOC" "$KEYER_N35A_MV" "$KEYER_N35B_DOC" "$KEYER_N35B_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $EPI_512 \
    --revision-unstiff 0.75 --revision-unlearn 2.0

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
