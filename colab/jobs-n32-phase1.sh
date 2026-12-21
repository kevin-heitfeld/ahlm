#!/bin/sh
# N32 — Clean Cross-Script `AddonMoE` (`self_rem` CFG Fix + Pure UTF-8 Signature),
#       Chunk-Level Contrastive MaxSim Keyer (`--keyer-chunks 6`), and
#       Strictly Causal Tag-Free Task B Continual QA & Paraphrased Belief Revision (`339.1M`)
#
# Motivation from N31:
#   1. Direction 1 (Cross-Script `AddonMoE` Fix on `nt-seq10-multi-w1280`):
#      N31 showed causal UTF-8 byte-lead gating (`--addon-sig-power 1.0`) cured cross-script
#      collision on `ru/el/ar/ja` (`93-100%` ret, beating `SlowMoE`-only on `ru/el/ja`), while
#      exposing two bugs: aggressive `--addon-fork-bpb 2.15` exhausted all slots early in Latin,
#      and running `self_rem` CFG (`cfg=1.5`) with `AddonMoE` active triggered a runaway garbage
#      feedback loop (`ma ??????`, `}}}}}}`) that exploded `books`/`dewiki`.
#      N32 disables `AddonMoE` during `self_rem` CFG generation (while keeping it active for teacher
#      anchoring), drops `fork_bpb` (`0.0`), and uses `--addon-sig-power 1.0 --addon-clip 0.02`.
#   2. Direction 2 (Chunk-Level Contrastive MaxSim Keyer):
#      N31 showed `mv_embed` beat single-vector `embed` on `nt-qa-eval` (`3x` lower FP, `+11.3 pp`
#      prec) and `seq4` literal cues (`+10.8 pp` exact), but dropped on `seq4` xpara because
#      `n28-keyer-4dom-lohi` was trained on document-mean embeddings rather than chunk embeddings.
#      N32 adds exact differentiable ColBERT MaxSim InfoNCE (`--keyer-chunks 6`) to `keyer-train`
#      and `--epi-mv-keyer` to `recall` for head-to-head doc-mean vs chunk-level Task D evaluation.
#   3. Direction 3 (Strictly Causal Tag-Free Task B QA):
#      N31 achieved `40.63%` EM (`104x` base) & `+0.966 BPB` paraphrased belief revision on
#      `nt-qa-mutable` and `13.22%` EM (`dEnW +0.0007`) on `nt-qa-eval` with tag-keyed Task B.
#      N32 wires `--epi-task-b-tagfree` (strictly causal pre-answer prefix lookup with `#tag` stripped)
#      so `slow_epi` / `hybrid` deliver continual QA EM & belief revision completely tag-free!
#
# 6 runs (~2.5-3.0 h total on Colab L4, auto-resumes via Drive `summary.json`, reuses `n28` & `n31-n28-qa-sft`):
#   Part A — Chunk-Level Contrastive MaxSim Keyer (~8 min):
#     1. `n32-keyer-mv-4dom`               : Chunk-level MaxSim keyer (`--keyer-chunks 6`, `3,072` disjoint worlds)
#   Part B — Clean Cross-Script `AddonMoE` on 10-Domain / 6-Script Stream (`nt-seq10-multi-w1280`):
#     2. `n32-n28-seq10-sig-clean-m16-blk` : Joint `SlowMoE + AddonMoE` (`M=16, sig=1.0, fork=0, clip=0.02`)
#     3. `n32-n28-seq10-sig-clean-m32-blk` : Joint `SlowMoE + AddonMoE` (`M=32, sig=1.0, fork=0, clip=0.02`)
#   Part C — 4-Domain Parity + Head-to-Head Doc-Mean vs Chunk-Keyer Task D:
#     4. `n32-n28-seq4-sig-clean-blk`      : `nt-seq4-w1024` parity + Task D `mv_sem` with `n32-keyer-mv-4dom`
#   Part D — Strictly Causal Tag-Free Task B Continual QA & Paraphrased Belief Revision:
#     5. `n32-qa-eval-tagfree`             : SQuAD `val` continual QA with tag-free `ent_sem`/`mv_sem` Task B
#     6. `n32-qa-mutable-tagfree`          : Paraphrased `v1 -> v2` QA belief revision with tag-free `embed`/`mv_sem` Task B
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

online_seq10_n32() {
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

online_seq4_mv_n32() {
    name=$1; meta=$2; doc_keyer=$3; mv_keyer=$4; shift 4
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
    # Head-to-head Task D: doc-mean keyer (`embed`/`ent_sem`) vs chunk-trained MaxSim keyer (`mv_embed`/`mv_ent_sem`)
    for mg in 0.01 0.02 0.03; do
        tag_mg=$(echo "$mg" | tr -d '.')
        $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-cap 1024 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$doc_keyer" --epi-mv-keyer "$mv_keyer" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin "$mg" \
            --task-d-only --out "taskd_mvkeyer_m${tag_mg}" >> "runs/$name.log" 2>&1 || true
    done
    # Full 7-regime recall with chunk-trained MaxSim keyer (auto-calibrated threshold, margin=0.02)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --epi-cap 1024 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$doc_keyer" --epi-mv-keyer "$mv_keyer" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --out recall_epi1024_mvkeyer_k6 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|domain-summary|addon_moe|  embed |  ent_sem |  mv_embed |  mv_ent_sem|slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

online_qa_tagfree_n32() {
    name=$1; meta=$2; data_dir=$3; doc_keyer=$4; mv_keyer=$5; shift 5
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --data "$data_dir" --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_qa.py "runs/$name" "$data_dir" --json "runs/$name/qa_summary.json" >> "runs/$name.log" 2>&1 || true
    # 1. Oracle tag-keyed 7-regime recall + dEnW
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap 256 --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 \
        --eval-data data/nt-enwiki-n17 --out recall_tag >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # 2. Strictly causal 100% tag-free Task B + Task A with neural `embed` (doc-mean keyer)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap 256 --epi-bytes 256 --epi-key embed --epi-keyer "$doc_keyer" --epi-delta-alpha 0.25 \
        --epi-task-b-tagfree --out recall_embed_tfb >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # 3. Strictly causal 100% tag-free Task B + Task A with `mv_sem` (doc-mean + chunk-trained MaxSim keyer)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap 256 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$doc_keyer" --epi-mv-keyer "$mv_keyer" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --epi-task-b-tagfree --out recall_mvsem_tfb >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|qa-.*-summary|recall |slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Datasets & Cached 339.1M Artifacts (`n28`, `n28-keyer`, `n31-n28-qa-sft`)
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

if [ ! -f "$DRIVE_RUNS/n32-keyer-mv-4dom/keyer.bin" ] && [ ! -f data/nt-keyer-train-3k/summary.json ]; then
    echo "building data/nt-keyer-train-3k (3,072 disjoint 4-domain worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train-3k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 22 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 768 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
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
M_SFT=n31-n28-qa-sft
if ! fetch_meta "$M_N28"; then
    echo "FAIL: cached $M_N28/best_params.bin not found on Drive!"; exit 1
fi
if ! fetch_meta "$M_SFT"; then
    echo "FAIL: cached $M_SFT/best_params.bin not found on Drive!"; exit 1
fi
if ! fetch_keyer n28-keyer-4dom-lohi; then
    echo "FAIL: cached n28-keyer-4dom-lohi/keyer.bin not found on Drive!"; exit 1
fi
KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin

# ==============================================================================
# Part A: Direction 2 — Train Chunk-Level Contrastive MaxSim Keyer (`K=6`)
# ==============================================================================
run_keyer_train n32-keyer-mv-4dom $M_N28 \
    --data data/nt-keyer-train-3k --schedule blocked --embed-mode lo_hi --keyer-chunks 6 \
    --steps 1000 --batch 64 --lr 1.0e-3 --wd 2.0e-2 --keyer-hid 256 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03
KEYER_MV=runs/n32-keyer-mv-4dom/keyer.bin

# ==============================================================================
# Shared N32 Presets (Clean UTF-8 Signature + self_rem CFG Fix, ZERO Fork Spam)
# ==============================================================================
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N32_16="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
ADDON_N32_32="--addon-experts 32 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
EPI_DA25="--epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Part B: Direction 1 — Clean Cross-Script `AddonMoE` on `nt-seq10-multi-w1280`
# ==============================================================================
online_seq10_n32 n32-n28-seq10-sig-clean-m16-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N32_16 $EPI_DA25

online_seq10_n32 n32-n28-seq10-sig-clean-m32-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N32_32 $EPI_DA25

# ==============================================================================
# Part C: Direction 1 Parity + Direction 2 Chunk-Keyer Task D on `nt-seq4-w1024`
# ==============================================================================
online_seq4_mv_n32 n32-n28-seq4-sig-clean-blk $M_N28 "$KEYER_N28" "$KEYER_MV" \
    --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N32_16 $EPI_DA25

# ==============================================================================
# Part D: Direction 3 — Tag-Free Task B Continual QA & Paraphrased Belief Rev
# ==============================================================================
online_qa_tagfree_n32 n32-qa-eval-tagfree $M_SFT data/nt-qa-eval "$KEYER_N28" "$KEYER_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $ADDON_N32_16 $EPI_DA25

online_qa_tagfree_n32 n32-qa-mutable-tagfree $M_SFT data/nt-qa-mutable "$KEYER_N28" "$KEYER_MV" \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $EPI_DA25 \
    --revision-unstiff 0.75 --revision-unlearn 2.0

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
