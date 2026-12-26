#!/bin/sh
# N42 — Items (A1–A4): Rationale Distillation, Tag-Free Contradiction Detection,
#       Self-Regulating Meta-Plasticity + Dynamic AddonMoE, HPGM Boundary-Tax Fix,
#       Hybrid L1+L2 B-det, and Script-Adaptive Online UTF-8 Chunking
#
# Reuses all cached checkpoints, keyers, and datasets on Google Drive (`MyDrive/ahlm/`).
# Every run auto-skips if `$DRIVE_RUNS/$name/summary.json` already exists, and training
# runs auto-resume from `ckpt.bin` on Drive if Colab disconnects.
#
# 9 controlled runs covering all 4 (A) items:
#   Part 1 — Item (A1): Sleep-Time Rationale Distillation + Rationale Self-Recall
#     1. `n42-ripple3-rationale`          (~6 min)  : 3-Hop Ripple-3 + `--sleep-rationale` + rationale vs prose self-recall
#     2. `n42-hotpot-full-rationale`      (~6 min)  : Full 192w HotpotQA + `--sleep-rationale` + rationale self-recall
#   Part 2 — Item (A2): Autonomous 100% Tag-Free Contradiction Detection & Belief Revision
#     3. `n42-mutable256-autocontra`      (~6 min)  : 256w Paraphrased Mutable QA (`--auto-contradict --auto-contradict-ignore-tag`)
#     4. `n42-ripple3-autocontra`         (~6 min)  : 3-Hop Ripple-3 (`--auto-contradict --auto-contradict-ignore-tag --sleep-rationale`)
#   Part 3 — Items (A3 & A4C): Auto Meta-Plasticity, Dynamic AddonMoE, & Script-Adaptive UTF-8 Chunking
#     5. `n42-squad512-cap128-autoplast`  (~11 min) : Bounded 512w SQuAD `cap=128` (`--auto-plasticity` curing calibration trade-off)
#     6. `n42-seq10-dynaddon-utf8chunk`   (~18 min) : 10-domain / 6-script (`M=12 --addon-dynamic --chunk-utf8-adapt --auto-plasticity`)
#   Part 4 — Items (A4A & A4B): Reconciling Track 1 & Track 2 (HPGM Tax Fix & Hybrid L1+L2 B-det)
#     7. `n42-d16-hpgm-gauss-nofbtax`     (~15 min) : doclex16 HPGM Gaussian `fbe=0.25 --sf-no-fb-tax`
#     8. `n42-d32-bdet2-dec2w256`         (~20 min) : doclex32 2-level B-det + asymmetric `--dec2-window 256`
#     9. `n42-d32-bdet2-l1fm`             (~25 min) : doclex32 2-level B-det + L1 routed FastMem (O(Tc1) linear retrieval)
#
# Copy `ahlm-src.tar.gz` and this file (as `jobs.sh`) to `MyDrive/ahlm/` and run `colab/ahlm.ipynb`.

X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
HOTPOT_CACHE=/content/cache_hotpot
QA_CACHE=/content/cache_qa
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
    echo "FAIL $1 (runs/$1.log)"; tail -20 "runs/$1.log"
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
        mv "runs/$n/.synced.new" "runs/$n/.synced"
    fi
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

ensure_doclex16() {
    if [ -f data/synth-doclex16/summary.json ]; then return 0; fi
    if [ -f "$DRIVE_ROOT/data-synth-doclex16.tar.gz" ]; then
        echo "unpacking cached $DRIVE_ROOT/data-synth-doclex16.tar.gz"
        tar xzf "$DRIVE_ROOT/data-synth-doclex16.tar.gz" -C data && return 0
    fi
    echo "generating data/synth-doclex16 $(date +%H:%M:%S)"
    $X gen --preset doclex16 --doc-len 16384 --train-docs 2048 --val-docs 64 --test-docs 64 --no-posterior --out data/synth-doclex16
}

ensure_doclex32() {
    if [ -f data/synth-doclex32/summary.json ]; then return 0; fi
    if [ -f "$DRIVE_ROOT/data-synth-doclex32.tar.gz" ]; then
        echo "unpacking cached $DRIVE_ROOT/data-synth-doclex32.tar.gz"
        tar xzf "$DRIVE_ROOT/data-synth-doclex32.tar.gz" -C data && return 0
    fi
    echo "generating data/synth-doclex32 $(date +%H:%M:%S)"
    $X gen --preset doclex32 --doc-len 32768 --train-docs 2048 --val-docs 32 --test-docs 32 --no-posterior --out data/synth-doclex32
}

ensure_d16_ent_ends() {
    ENT_RUN=d16-flat-w256-ga4-12k
    if [ -f "runs/$ENT_RUN/train.ends" ] && [ -f "runs/$ENT_RUN/val.ends" ]; then return 0; fi
    mkdir -p "runs/$ENT_RUN"
    for root in "$DRIVE_RUNS" "$DRIVE_ARCHIVE_RUNS"; do
        if [ -f "$root/$ENT_RUN/train.ends" ] && [ -f "$root/$ENT_RUN/val.ends" ]; then
            cp "$root/$ENT_RUN/train.ends" "$root/$ENT_RUN/val.ends" "runs/$ENT_RUN/"
            return 0
        fi
    done
    for root in "$DRIVE_RUNS" "$DRIVE_ARCHIVE_RUNS"; do
        if [ -f "$root/$ENT_RUN/summary.json" ] && [ -f "$root/$ENT_RUN/params.bin" ]; then
            cp "$root/$ENT_RUN/summary.json" "$root/$ENT_RUN/params.bin" "runs/$ENT_RUN/" || return 1
            $X entropy --run "$ENT_RUN" --rule rise --rate 0.25 --batch 1 > "runs/$ENT_RUN/entropy.txt" 2>&1 || return 1
            mkdir -p "$DRIVE_RUNS/$ENT_RUN" && cp "runs/$ENT_RUN/train.ends" "runs/$ENT_RUN/val.ends" "runs/$ENT_RUN/entropy.txt" "$DRIVE_RUNS/$ENT_RUN/" || true
            return 0
        fi
    done
    return 1
}

run_train_std() {
    name=$1; shift
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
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
    case " $* " in *" --arch bdet "*) $X chunks --run "$name" --batch 1 > "runs/$name/chunks.txt" 2>&1 || true ;; esac
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

run_train_hpgm_d16() {
    name=$1; shift
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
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
    $X segments --run "$name" --batch 1 > "runs/$name/segments.txt" 2>&1 || true
    $X probe    --run "$name" --docs 16 --batch 1 > "runs/$name/probe.txt" 2>&1 || true
    $X iwae     --run "$name" --samples 1,16,64 --docs 16 --batch 1 > "runs/$name/iwae.txt" 2>&1 || true
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S)"
}

# ==============================================================================
# Step 0: Fetch Cached Checkpoints & Universal Keyers from Drive
# ==============================================================================
M_QA=""
for cand in n39-n28-multihop-sft-mix3k n38-n28-multihop-sft-mix n36-n28-multihop-sft n31-n28-qa-sft; do
    if fetch_meta "$cand"; then
        M_QA=$cand
        echo "Using QA/multi-hop checkpoint: $M_QA"
        break
    fi
done
M_SFT31=""
for cand in n31-n28-qa-sft n39-n28-multihop-sft-mix3k; do
    if fetch_meta "$cand"; then
        M_SFT31=$cand
        echo "Using mutable-QA checkpoint: $M_SFT31"
        break
    fi
done
M_N28=n28-bdet512-hmoe256-enwiki-144k
fetch_meta "$M_N28" && echo "Using base 339.1M checkpoint: $M_N28" || echo "warn: $M_N28 not found"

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

if [ -z "$M_QA" ] || [ -z "$KEYER_DOC" ] || [ -z "$KEYER_MV" ]; then
    echo "FAIL: required cached checkpoints/keyers missing on Drive!"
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
    echo "building data/nt-qa-multihop-ripple3 $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-qa-multihop-ripple3 \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    echo "building data/nt-qa-multihop-hotpot $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode hotpot --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    echo "building data/nt-qa-mutable-w256 $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    echo "building data/nt-qa-eval-w512 $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

# ==============================================================================
# Shared N42 Consolidation Presets
# ==============================================================================
C_BRIDGE_N42="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_STD_N42="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5"
N42_RAT="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --ctx-distill-bridge --sleep-tagfree-chain --sleep-rationale"
N42_RAT_1HOP="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --sleep-tagfree-chain --sleep-rationale"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"

# ==============================================================================
# PART 1 — ITEM (A1): Sleep-Time Rationale Distillation & Self-Recall Alignment
# ==============================================================================

# Run 1 (~6 min): 3-Hop Ripple-3 + `--sleep-rationale` + rationale vs prose self-recall A/B
if begin n42-ripple3-rationale; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n42-ripple3-rationale --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE_N42 $N42_RAT $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n42-ripple3-rationale.log 2>&1; then
        python3 scripts/eval_qa.py runs/n42-ripple3-rationale data/nt-qa-multihop-ripple3 --json runs/n42-ripple3-rationale/qa_summary.json >> runs/n42-ripple3-rationale.log 2>&1 || true
        $X recall --run n42-ripple3-rationale --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n42_rationale >> runs/n42-ripple3-rationale.log 2>&1 && \
        $X recall --run n42-ripple3-rationale --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode prose --self-recall-hops 3 --self-recall-bytes 128 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --out recall_n42_prose >> runs/n42-ripple3-rationale.log 2>&1 || fail n42-ripple3-rationale
        rm -f runs/n42-ripple3-rationale/params_final.bin runs/n42-ripple3-rationale/m_final.bin runs/n42-ripple3-rationale/addon_final.bin
        save n42-ripple3-rationale
        echo "done n42-ripple3-rationale $(date +%H:%M:%S)"
    else
        fail n42-ripple3-rationale
    fi
fi

# Run 2 (~6 min): Full 192w HotpotQA `cap=512` + `--sleep-rationale` + rationale self-recall
if begin n42-hotpot-full-rationale; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n42-hotpot-full-rationale --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE_N42 $N42_RAT $REM50 $STIFF_Q $ADDON_N34 \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        > runs/n42-hotpot-full-rationale.log 2>&1; then
        python3 scripts/eval_qa.py runs/n42-hotpot-full-rationale data/nt-qa-multihop-hotpot --json runs/n42-hotpot-full-rationale/qa_summary.json >> runs/n42-hotpot-full-rationale.log 2>&1 || true
        $X recall --run n42-hotpot-full-rationale --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n42_rationale >> runs/n42-hotpot-full-rationale.log 2>&1 || fail n42-hotpot-full-rationale
        rm -f runs/n42-hotpot-full-rationale/params_final.bin runs/n42-hotpot-full-rationale/m_final.bin runs/n42-hotpot-full-rationale/addon_final.bin
        save n42-hotpot-full-rationale
        echo "done n42-hotpot-full-rationale $(date +%H:%M:%S)"
    else
        fail n42-hotpot-full-rationale
    fi
fi

# ==============================================================================
# PART 2 — ITEM (A2): Autonomous 100% Tag-Free Contradiction Detection & Belief Revision
# ==============================================================================

# Run 3 (~6 min): 256w Paraphrased Mutable QA (100% tag-free contradiction detection vs N38 oracle-tag baseline)
if begin n42-mutable256-autocontra; then
    if $X online --run "$M_SFT31" --params best_params.bin --data data/nt-qa-mutable-w256 --out n42-mutable256-autocontra --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD_N42 $N42_RAT_1HOP $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n42-mutable256-autocontra.log 2>&1; then
        python3 scripts/eval_qa.py runs/n42-mutable256-autocontra data/nt-qa-mutable-w256 --json runs/n42-mutable256-autocontra/qa_summary.json >> runs/n42-mutable256-autocontra.log 2>&1 || true
        $X recall --run n42-mutable256-autocontra --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n42_autocontra >> runs/n42-mutable256-autocontra.log 2>&1 || fail n42-mutable256-autocontra
        rm -f runs/n42-mutable256-autocontra/params_final.bin runs/n42-mutable256-autocontra/m_final.bin runs/n42-mutable256-autocontra/addon_final.bin
        save n42-mutable256-autocontra
        echo "done n42-mutable256-autocontra $(date +%H:%M:%S)"
    else
        fail n42-mutable256-autocontra
    fi
fi

# Run 4 (~6 min): 3-Hop Ripple-3 with 100% tag-free contradiction detection + rationale distillation
if begin n42-ripple3-autocontra; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n42-ripple3-autocontra --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE_N42 $N42_RAT $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n42-ripple3-autocontra.log 2>&1; then
        python3 scripts/eval_qa.py runs/n42-ripple3-autocontra data/nt-qa-multihop-ripple3 --json runs/n42-ripple3-autocontra/qa_summary.json >> runs/n42-ripple3-autocontra.log 2>&1 || true
        $X recall --run n42-ripple3-autocontra --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n42_autocontra >> runs/n42-ripple3-autocontra.log 2>&1 || fail n42-ripple3-autocontra
        rm -f runs/n42-ripple3-autocontra/params_final.bin runs/n42-ripple3-autocontra/m_final.bin runs/n42-ripple3-autocontra/addon_final.bin
        save n42-ripple3-autocontra
        echo "done n42-ripple3-autocontra $(date +%H:%M:%S)"
    else
        fail n42-ripple3-autocontra
    fi
fi

# ==============================================================================
# PART 3 — ITEMS (A3 & A4C): Auto Meta-Plasticity, Dynamic AddonMoE, & UTF-8 Chunking
# ==============================================================================

# Run 5 (~11 min): Bounded 512w SQuAD `cap=128` + `--auto-plasticity` (starts aggressive `lr=8e-5, steps=8`)
if begin n42-squad512-cap128-autoplast; then
    if $X online --run "$M_QA" --params best_params.bin --data data/nt-qa-eval-w512 --out n42-squad512-cap128-autoplast --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD_N42 $N42_RAT_1HOP $REM50 $STIFF_Q $ADDON_N34 \
        --auto-plasticity --auto-kl-target 0.015 --auto-lr-min 0.25 --auto-lr-max 1.50 \
        --epi-cap 128 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-surp-thresh 2.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
        > runs/n42-squad512-cap128-autoplast.log 2>&1; then
        python3 scripts/eval_qa.py runs/n42-squad512-cap128-autoplast data/nt-qa-eval-w512 --json runs/n42-squad512-cap128-autoplast/qa_summary.json >> runs/n42-squad512-cap128-autoplast.log 2>&1 || true
        $X recall --run n42-squad512-cap128-autoplast --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.15 \
            --eval-data data/nt-enwiki-n17 --out recall_n42_autoplast >> runs/n42-squad512-cap128-autoplast.log 2>&1 || fail n42-squad512-cap128-autoplast
        rm -f runs/n42-squad512-cap128-autoplast/params_final.bin runs/n42-squad512-cap128-autoplast/m_final.bin runs/n42-squad512-cap128-autoplast/addon_final.bin
        save n42-squad512-cap128-autoplast
        echo "done n42-squad512-cap128-autoplast $(date +%H:%M:%S)"
    else
        fail n42-squad512-cap128-autoplast
    fi
fi

# Run 6 (~18 min): 10-Domain / 6-Script Multilingual (`M=12 --addon-dynamic` + `--chunk-utf8-adapt` + `--auto-plasticity`)
if begin n42-seq10-dynaddon-utf8chunk; then
    if [ ! -f data/nt-seq10-multi-w1280/summary.json ]; then
        echo "building data/nt-seq10-multi-w1280 (10 domains / 6 UTF-8 scripts) $(date +%H:%M:%S)"
        python3 scripts/build_n30_multilingual.py --out data/nt-seq10-multi-w1280 \
            --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 1 \
            --worlds-per-domain 128 --docs-per-world 8 --episodic-per-domain 4 --controls-per-domain 4 \
            --tests-per-world 2 --blocked-cp-every 128 --schedules blocked || { fail n42-seq10-dynaddon-utf8chunk; }
    fi
    if [ -f data/nt-seq10-multi-w1280/summary.json ] && fetch_meta "$M_N28"; then
        C_SEQ10="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
        ADDON_DYN="--addon-experts 12 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0 --addon-dynamic --addon-merge-sim 0.55 --addon-recycle-max 2"
        if $X online --run "$M_N28" --params best_params.bin --data data/nt-seq10-multi-w1280 --out n42-seq10-dynaddon-utf8chunk --fp16 --save-final \
            --schedule blocked --consolidate-every 4 $C_SEQ10 $REM50 $STIFF_Q $ADDON_DYN \
            --auto-plasticity --auto-kl-target 0.015 --auto-lr-min 0.25 --auto-lr-max 1.50 \
            --chunk-utf8-adapt --chunk-utf8-lr 0.02 --chunk-utf8-ratio-weight 0.03 \
            --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            > runs/n42-seq10-dynaddon-utf8chunk.log 2>&1; then
            python3 scripts/eval_domains.py runs/n42-seq10-dynaddon-utf8chunk data/nt-seq10-multi-w1280 --json runs/n42-seq10-dynaddon-utf8chunk/domains.json >> runs/n42-seq10-dynaddon-utf8chunk.log 2>&1 || true
            $X recall --run n42-seq10-dynaddon-utf8chunk --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
                --eval-data data/nt-enwiki-n17 --out recall >> runs/n42-seq10-dynaddon-utf8chunk.log 2>&1 || fail n42-seq10-dynaddon-utf8chunk
            rm -f runs/n42-seq10-dynaddon-utf8chunk/params_final.bin runs/n42-seq10-dynaddon-utf8chunk/m_final.bin runs/n42-seq10-dynaddon-utf8chunk/addon_final.bin
            save n42-seq10-dynaddon-utf8chunk
            echo "done n42-seq10-dynaddon-utf8chunk $(date +%H:%M:%S)"
        else
            fail n42-seq10-dynaddon-utf8chunk
        fi
    else
        fail n42-seq10-dynaddon-utf8chunk
    fi
fi

# ==============================================================================
# PART 4 — ITEMS (A4A & A4B): Reconciling Track 1 & Track 2
# ==============================================================================

# Run 7 (~15 min): Item (A4A) — doclex16 HPGM Gaussian `fbe=0.25 --sf-no-fb-tax`
if ensure_doclex16; then
    D16_ENT_OPT=""
    if ensure_d16_ent_ends; then
        D16_ENT_OPT="--ends-from d16-flat-w256-ga4-12k --oracle-until 0.3"
    else
        echo "note: d16-flat-w256-ga4-12k ends unavailable; running doclex16 HPGM from scratch"
    fi
    run_train_hpgm_d16 n42-d16-hpgm-gauss-nofbtax \
        --arch hpgm --data data/synth-doclex16 --d-z 32 --pool-main \
        --enc-layers 1 --post-layers 2 --main-layers 2 --dec-layers 1 \
        --window 4 --post-window 31 --dec-window 4 --lookahead 8 \
        --sf-horizon 16 --sf-no-fb-tax --kl-warmup 0.25 --free-bits 1.0 --free-bits-end 0.25 \
        --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000 --seed 1 \
        $D16_ENT_OPT
else
    failed="$failed doclex16"
fi

# Runs 8–9 (~20-25 min each): Item (A4B) — Hybrid L1+L2 B-det on doclex32 (32 KiB)
if ensure_doclex32; then
    D32_BASE="--data data/synth-doclex32 --batch 1 --grad-accum 4 --fp16 --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --ckpt-every 1000"
    D32_BDET2="--arch bdet --enc-layers 1 --enc2-layers 1 --main-layers 2 --dec2-layers 1 --dec-layers 1 --window 31 --mid-window 31 --n-max 16 --n-max2 16 --target-ratio 4 --target-ratio2 4 --ratio-weight 0.03 --ratio-weight2 0.03"

    # Run 8: Asymmetric L1 retrieval window (`--dec2-window 256` on dec2)
    run_train_std n42-d32-bdet2-dec2w256 $D32_BDET2 --dec2-window 256 $D32_BASE --seed 1

    # Run 9: Hybrid L2 Global Main + O(Tc1) L1 Routed FastMem (`16` banks, `top-2`, `dk=32, dv=16`)
    run_train_std n42-d32-bdet2-l1fm $D32_BDET2 \
        --mem-heads 16 --mem-topk 2 --mem-dk 32 --mem-dv 16 --mem-soft-norm --mem-bal 0.005 --mem-write-l1 0.002 \
        $D32_BASE --seed 1
else
    failed="$failed doclex32"
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N42 (A1-A4) jobs done!"
