#!/bin/sh
# N31 — Cross-Script `AddonMoE` (UTF-8 Signature + Surprisal Slot Forking),
#       Multi-Vector High-Surprisal Chunk Retrieval (Task D), and
#       Downstream Continual Factual QA & Paraphrased Belief Revision on `339.1M` `n28`
#
# Motivation from N30:
#   1. Direction 1 (Multilingual / Cross-Script `AddonMoE` Fix):
#      In N30, `nt-seq10-multi-w1280` revealed that `ruwiki/elwiki/arwiki/jawiki` collapsed into a
#      single `AddonMoE` slot because unseen non-Latin scripts all project into one cone (`cos > 0.35`)
#      in the frozen English `s_topic` space. N31 adds causal 16-bin UTF-8 byte-lead script gating
#      (`--addon-sig-power 1.0`) + surprisal-triggered slot forking (`--addon-fork-bpb 2.15`) so
#      every script cleanly claims dedicated slots and `M=16` vs `M=32` scales cleanly.
#   2. Direction 2A (Multi-Vector High-Surprisal Chunk Retrieval for Task D):
#      Adds compact ColBERT-style MaxSim late interaction over top-`K` highest-surprisal `B-det`
#      chunk embeddings (`--epi-key mv_sem --epi-mv-k 8 --epi-mv-thresh ... --epi-mv-margin ...`)
#      inside `EpisodicStore` & `recall`, boosting tag-free cross-paragraph recall without hurting FP%.
#   3. Direction 2B (Downstream Continual Factual QA & Paraphrased Belief Revision):
#      Warm-starts `339.1M` `n28` via lightweight SFT (`--init-from`, 2,000 steps on `rajpurkar/squad`
#      train + 25% EnWiki fluency mix), then evaluates exact continual factual QA on 128 unseen SQuAD
#      `validation` worlds (`nt-qa-eval`) and paraphrased `v1 -> v2` QA belief revision (`nt-qa-mutable`)
#      across all 7 memory regimes (`base`, `slow`, `fm`, `full`, `epi`, `slow_epi`, `hybrid`).
#
# 6 runs (~2.8 h total on Colab L4, auto-resumes via Drive `summary.json` / `ckpt.bin`):
#   Part A — Cross-Script `AddonMoE` Fix on 10-Domain / 6-Script Stream (`nt-seq10-multi-w1280`):
#     1. `n31-n28-seq10-sig-fork-m16-blk` : Joint `SlowMoE + AddonMoE` (`M=16, sig=1.0, fork=2.15`)
#     2. `n31-n28-seq10-sig-fork-m32-blk` : Joint `SlowMoE + AddonMoE` (`M=32, sig=1.0, fork=2.15`)
#   Part B — 4-Domain Parity + Multi-Vector High-Surprisal Chunk Task D Sweep:
#     3. `n31-n28-seq4-sig-fork-blk`      : `nt-seq4-w1024` parity + Task D `mv_sem` threshold sweep + full recall
#   Part C — Downstream Continual Factual QA & Paraphrased Belief Revision (`339.1M`):
#     4. `n31-n28-qa-sft`                 : Warm-start QA SFT (`2,000` steps from `n28/best_params.bin`)
#     5. `n31-qa-eval-cls`                : Continual factual QA on `128` unseen SQuAD validation worlds
#     6. `n31-qa-mutable-cls`             : Paraphrased `v1 -> v2` continual QA belief revision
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
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(initialized|done |worldstream|fastmem)' "runs/$name.log" | tail -6 | tr '\n' ' ')"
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

online_seq10_n31() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_domains.py "runs/$name" data/nt-seq10-multi-w1280 --json "runs/$name/domains.json" >> "runs/$name.log" 2>&1 || true
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --eval-data data/nt-enwiki-n17 --out recall >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|timing   |addon     calibrated|domain-summary|addon_moe|end of stream|cross-domain)' "runs/$name.log" | tail -14 | tr '\n' ' ')"
}

online_seq4_mv_n31() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_domains.py "runs/$name" data/nt-seq4-w1024 --json "runs/$name/domains.json" >> "runs/$name.log" 2>&1 || true
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --eval-data data/nt-enwiki-n17 --out recall >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # Direction 2A: Task D Multi-Vector High-Surprisal Chunk MaxSim sweep (fast --task-d-only)
    for mt in 0.45 0.55 0.65; do
        tag_mt=$(echo "$mt" | tr -d '.')
        $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-cap 1024 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 8 --epi-mv-thresh "$mt" --epi-mv-margin 0.03 \
            --task-d-only --out "taskd_mv8_t${tag_mt}" >> "runs/$name.log" 2>&1 || true
    done
    # Full 7-regime recall with mv_sem (K=8, thresh=0.55, margin=0.03) and tag-8 oracle comparison
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --epi-cap 1024 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
        --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 8 --epi-mv-thresh 0.55 --epi-mv-margin 0.03 \
        --out recall_epi1024_mvsem_k8_t055 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 \
        --epi-cap 1024 --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 --out recall_epi1024_tag8_da025 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|domain-summary|addon_moe|mv_embed|mv_ent_sem|slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

online_qa_n31() {
    name=$1; meta=$2; data_dir=$3; keyer_bin=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --data "$data_dir" --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_qa.py "runs/$name" "$data_dir" --json "runs/$name/qa_summary.json" >> "runs/$name.log" 2>&1 || true
    # Tag-keyed 7-regime recall (measures Task B exact answer BPB/Top1/EM + Task A belief revision + dEnW)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap 256 --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 \
        --eval-data data/nt-enwiki-n17 --out recall_tag >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # Tag-free multi-vector recall (mv_sem K=8)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap 256 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
        --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 8 --epi-mv-thresh 0.50 --epi-mv-margin 0.03 \
        --out recall_mvsem >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|qa-.*-summary|base |slow |epi |slow_epi |hybrid |belief_rev|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Datasets & Cached N28 339M Artifacts
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    echo "building data/nt-enwiki-n17 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
fi

if [ ! -f data/nt-seq4-w1024/summary.json ]; then
    echo "building data/nt-seq4-w1024 $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-seq4-w1024 \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 1 \
        --worlds-per-domain 256 --docs-per-world 8 --episodic-per-domain 8 --controls-per-domain 8 \
        --tests-per-world 2 --blocked-cp-every 64 --schedules blocked || exit 1
fi

if [ ! -f data/nt-seq10-multi-w1280/summary.json ]; then
    echo "building data/nt-seq10-multi-w1280 (10 domains / 6 UTF-8 scripts) $(date +%H:%M:%S)"
    python3 scripts/build_n30_multilingual.py --out data/nt-seq10-multi-w1280 \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 1 \
        --worlds-per-domain 128 --docs-per-world 8 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 2 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ ! -f data/nt-qa-sft/summary.json ]; then
    echo "building data/nt-qa-sft (SQuAD train + 25% EnWiki fluency mix) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode sft --out data/nt-qa-sft \
        --qa-cache "$QA_CACHE" --enwiki-cache "$ENWIKI_CACHE" --enwiki-mix 0.25 \
        --train-windows 16000 --val-pairs 128 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval/summary.json ]; then
    echo "building data/nt-qa-eval (128 disjoint SQuAD validation worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval \
        --qa-cache "$QA_CACHE" --worlds 128 --controls 16 --docs-per-world 4 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-mutable/summary.json ]; then
    echo "building data/nt-qa-mutable (64 mutable v1->v2 + 64 stable paraphrased QA) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --docs-per-world 4 --cp-every 32 --data-seed 1 || exit 1
fi

M_N28=n28-bdet512-hmoe256-enwiki-144k
if ! fetch_meta "$M_N28"; then
    echo "FAIL: cached $M_N28/best_params.bin not found on Drive!"; exit 1
fi
if ! fetch_keyer n28-keyer-4dom-lohi; then
    echo "FAIL: cached n28-keyer-4dom-lohi/keyer.bin not found on Drive!"; exit 1
fi
KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin

# ==============================================================================
# Shared N31 Presets (339.1M d=512 6-layer AddonMoE with UTF-8 Signature + Fork)
# ==============================================================================
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N31_16="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.03 --addon-lr-scale 4.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 2.15"
ADDON_N31_32="--addon-experts 32 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.03 --addon-lr-scale 4.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 2.15"
EPI_DA25="--epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Part A: Direction 1 — Cross-Script `AddonMoE` Fix on `nt-seq10-multi-w1280`
# ==============================================================================
online_seq10_n31 n31-n28-seq10-sig-fork-m16-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N31_16 $EPI_DA25

online_seq10_n31 n31-n28-seq10-sig-fork-m32-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N31_32 $EPI_DA25

# ==============================================================================
# Part B: Direction 1 Parity + Direction 2A Task D Multi-Vector Chunk Sweep
# ==============================================================================
online_seq4_mv_n31 n31-n28-seq4-sig-fork-blk $M_N28 "$KEYER_N28" \
    --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N31_16 $EPI_DA25

# ==============================================================================
# Part C: Direction 2B — Warm-Start QA SFT + Continual Factual QA & Belief Rev
# ==============================================================================
M_SFT=n31-n28-qa-sft
run_meta $M_SFT \
    --init-from "runs/$M_N28/best_params.bin" \
    --data data/nt-qa-sft --arch bdet \
    --d-model 512 --heads 8 --d-ff 2048 \
    --enc-layers 2 --main-layers 7 --dec-layers 2 \
    --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
    --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 \
    --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
    --mem-write-l1 0.002 --mem-wl1-warmup 0.0 --mem-reset 8 \
    --moe-experts 256 --moe-topk 2 --moe-dff 192 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.02 \
    --batch 4 --grad-accum 2 --steps 2000 --warmup 100 --lr 1.0e-4 --wd 0.05 \
    --eval-every 400 --ckpt-every 1000 --log-every 100 --seed 31 --fp16

online_qa_n31 n31-qa-eval-cls $M_SFT data/nt-qa-eval "$KEYER_N28" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $ADDON_N31_16 $EPI_DA25

online_qa_n31 n31-qa-mutable-cls $M_SFT data/nt-qa-mutable "$KEYER_N28" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $EPI_DA25 \
    --revision-unstiff 0.75 --revision-unlearn 2.0

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
