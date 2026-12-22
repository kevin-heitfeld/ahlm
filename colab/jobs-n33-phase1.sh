#!/bin/sh
# N33 — Anchor-Row Masked Cross-Script `AddonMoE`, Boilerplate-Free `mv_sem` / `mv_embed`,
#       and 4x-Scale Tag-Free Continual Factual QA & Paraphrased Belief Revision (`339.1M`)
#
# Motivation from N32:
#   1. Direction 1 (Anchor-Row `AddonMoE` Masking on `seq10` & `seq4`):
#      N32 cured the `dewiki`/`frwiki`/`m32` blowups and made all 4 non-Latin scripts (`ru/el/ar/ja`)
#      beat `SlowMoE`-only at 90-100% retention, while checkpoint forensics isolated the lone remaining
#      `books` `+0.81` drift to `AddonMoE` receiving `12x`-weighted gradients on ASCII `self_rem` anchor
#      rows (`b >= bn_rep`) during non-Latin blocks.
#      N33 masks `AddonMoE` off (`active_batch_limit = bn_rep`) on anchor rows during consolidation and
#      keeps `AddonMoE` off during `self_rem` teacher-logit recording so anchors cleanly protect `SlowMoE`.
#   2. Direction 2 (Fix Later-Doc Boilerplate DF-Freeze in `episodic.zig` + IDF `queryContent` + `mv_embed`):
#      N32 forensics found `indexSlotWords(..., is_intro=false)` froze common later-doc words ("Question",
#      "Answer") at `df == 2` on slots 0 & 1, hijacking `mv_sem` Task B (`1.6%` prec on `nt-qa-mutable`).
#      N33 tracks true DF on later docs, prunes `df > max_df` words on `Store.save`, filters >25%-DF
#      boilerplate 4-grams in `queryContent`, and adds pure-neural `--epi-key mv_embed`.
#   3. Direction 3 (4x-Scale Tag-Free Continual QA & 2x-Scale Paraphrased Belief Revision):
#      Scale unseen SQuAD `val` continual QA from 128 -> 512 worlds (`2,048` docs) and paraphrased
#      mutable QA belief revision from 128 -> 256 worlds (`128` v1->v2 + `128` stable, `1,536` docs).
#
# 5 runs (~2.3 h total on Colab L4, auto-resumes via Drive `summary.json`, reuses cached `n28`, `n31-n28-qa-sft`, `n28-keyer`, `n32-keyer-mv`):
#   1. `n33-n28-seq10-ancmask-m16-blk` : 10-domain 6-script `AddonMoE` with anchor-row masking (`M=16`)
#   2. `n33-n28-seq4-ancmask-blk`      : 4-domain parity + Task D verification (`1,024` worlds)
#   3. `n33-qa-mutable-clean`          : 128-world mutable QA head-to-head (`tag` vs `embed` vs `mv_embed` vs `mv_sem`)
#   4. `n33-qa-eval-w512`              : 512-world unseen SQuAD `val` continual QA (`--epi-cap 512`, tag-free Task B)
#   5. `n33-qa-mutable-w256`           : 256-world paraphrased QA belief revision (`128` mut + `128` stable, tag-free Task B)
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

online_seq10_n33() {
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
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|domain-summary|addon_moe|end of stream|cross-domain)' "runs/$name.log" | tail -14 | tr '\n' ' ')"
}

online_seq4_n33() {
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
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --epi-cap 1024 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$doc_keyer" --epi-mv-keyer "$mv_keyer" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --task-d-only --out taskd_clean_mvsem >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|domain-summary|addon_moe|  content |  embed |  ent_sem |  mv_embed |  mv_ent_sem|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

online_qa_n33() {
    name=$1; meta=$2; data_dir=$3; epi_cap=$4; doc_keyer=$5; mv_keyer=$6; do_mvembed=$7; shift 7
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --data "$data_dir" --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_qa.py "runs/$name" "$data_dir" --json "runs/$name/qa_summary.json" >> "runs/$name.log" 2>&1 || true
    # 1. Oracle tag-keyed 7-regime recall + dEnW
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 \
        --eval-data data/nt-enwiki-n17 --out recall_tag >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # 2. Strictly causal 100% tag-free Task B + Task A with pure neural `embed`
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes 256 --epi-key embed --epi-keyer "$doc_keyer" --epi-delta-alpha 0.25 \
        --epi-task-b-tagfree --out recall_embed_tfb >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # 3. Optional pure neural `mv_embed` ablation (no lexical/entity cascade)
    if [ "$do_mvembed" = "1" ]; then
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap "$epi_cap" --epi-bytes 256 --epi-key mv_embed --epi-keyer "$doc_keyer" --epi-mv-keyer "$mv_keyer" \
            --epi-delta-alpha 0.25 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-task-b-tagfree --out recall_mvembed_tfb >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    fi
    # 4. Strictly causal 100% tag-free unified `mv_sem` (with N33 boilerplate DF fix!)
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
        --epi-cap "$epi_cap" --epi-bytes 256 --epi-key mv_sem --epi-keyer "$doc_keyer" --epi-mv-keyer "$mv_keyer" \
        --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
        --epi-task-b-tagfree --out recall_mvsem_tfb >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|qa-.*-summary|recall |slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Datasets & Cached 339.1M Artifacts (`n28`, `n31-n28-qa-sft`, `n28-keyer`, `n32-keyer-mv`)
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

if [ ! -f data/nt-qa-mutable/summary.json ]; then
    echo "building data/nt-qa-mutable (64 mutable v1->v2 + 64 stable) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --docs-per-world 4 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    echo "building data/nt-qa-eval-w512 (512 disjoint SQuAD validation worlds, 4x scale) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    echo "building data/nt-qa-mutable-w256 (128 mutable v1->v2 + 128 stable, 2x scale) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi

M_N28=n28-bdet512-hmoe256-enwiki-144k
M_SFT=n31-n28-qa-sft
if ! fetch_meta "$M_N28"; then echo "FAIL: cached $M_N28 not found on Drive!"; exit 1; fi
if ! fetch_meta "$M_SFT"; then echo "FAIL: cached $M_SFT not found on Drive!"; exit 1; fi
if ! fetch_keyer n28-keyer-4dom-lohi; then echo "FAIL: cached n28-keyer-4dom-lohi not found on Drive!"; exit 1; fi
if ! fetch_keyer n32-keyer-mv-4dom; then echo "FAIL: cached n32-keyer-mv-4dom not found on Drive!"; exit 1; fi
KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin
KEYER_MV=runs/n32-keyer-mv-4dom/keyer.bin

# ==============================================================================
# Shared N33 Presets (Anchor-Row Masked `AddonMoE` + Pure UTF-8 Script Gating)
# ==============================================================================
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N33="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
EPI_256="--epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"
EPI_512="--epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Part A: Direction 1 — Anchor-Row Masked `AddonMoE` on 10-Domain 6-Script & 4-Domain Parity
# ==============================================================================
online_seq10_n33 n33-n28-seq10-ancmask-m16-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N33 $EPI_256

online_seq4_n33 n33-n28-seq4-ancmask-blk $M_N28 "$KEYER_N28" "$KEYER_MV" \
    --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N33 $EPI_256

# ==============================================================================
# Part B: Direction 2 — Boilerplate-Clean `mv_sem` & `mv_embed` Head-to-Head (`128w` Mutable QA)
# ==============================================================================
online_qa_n33 n33-qa-mutable-clean $M_SFT data/nt-qa-mutable 256 "$KEYER_N28" "$KEYER_MV" 1 \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $EPI_256 \
    --revision-unstiff 0.75 --revision-unlearn 2.0

# ==============================================================================
# Part C: Direction 3 — 4x-Scale Unseen SQuAD `val` (`512w`) & 2x-Scale Mutable QA (`256w`)
# ==============================================================================
online_qa_n33 n33-qa-eval-w512 $M_SFT data/nt-qa-eval-w512 512 "$KEYER_N28" "$KEYER_MV" 0 \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $ADDON_N33 $EPI_512

online_qa_n33 n33-qa-mutable-w256 $M_SFT data/nt-qa-mutable-w256 512 "$KEYER_N28" "$KEYER_MV" 0 \
    --schedule blocked --consolidate-every 2 $C005 $REM50 $STIFF_Q $EPI_512 \
    --revision-unstiff 0.75 --revision-unlearn 2.0

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
