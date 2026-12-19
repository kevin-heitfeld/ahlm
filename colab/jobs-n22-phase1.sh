#!/bin/sh
# N22 — Four Sharpened Frontiers (Zero Retraining on `n16-bdet384-hmoe256-enwiki-144k`):
#   Part A (Item 2): Deeper Multi-Chunk `lo_hi` (768d) Contrastive Semantic Keyer + Dropout + 3x Data (`keyer-train`)
#   Part B (Item 3): Zero-Initialized Prototype-Routed Additive LoRA-MoE Domain Bank (`AddonMoE`: `addon-only` & `main-moe + addon`)
#   Part C (Item 1): Delta-Interpolated Episodic SlowMoE (`--epi-delta-alpha` sweep: 1.0, 0.50, 0.25, 0.0)
#   Part D (Item 4): Active Parametric Unlearning on Belief Revisions (`--revision-unlearn` 0 B self-dream & 66 KB old_ep)
#
# Total runtime: ~2.4-2.8 h on Colab L4 (auto-resumes; skips completed runs on Drive).
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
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
            */summary.json|*/params_final.bin|*/m_final.bin|*/addon_final.bin) ;;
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
    echo "FAIL $1 (runs/$1.log)"; tail -12 "runs/$1.log"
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
    if ! fetch_meta "$meta"; then
        echo "FAIL $name: meta run $meta not found"; failed="$failed $name"; return 0
    fi
    if ! $X keyer-train --run "$meta" --params best_params.bin --fp16 --out "runs/$name" "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(keyer-train|  val_)' "runs/$name.log" | tr '\n' ' ')"
}

online_enw_n22() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key sem_lex --eval-data data/nt-enwiki-n17 --out recall_raw_semlex >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key embed --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 --out recall_keyer_embed >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key sem_lex --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 --out recall_keyer_semlex >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|end of stream|epi   |slow_epi|hybrid|cross-domain|  content|  embed|  sem_lex)' "runs/$name.log" | tr '\n' ' ')"
}

online_seq4_n22() {
    name=$1; meta=$2; keyer_bin=$3; run_da_sweep=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --eval-data data/nt-enwiki-n17 --out recall >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if [ "$run_da_sweep" = "1" ]; then
        # Item 2 (4-domain Task D with N22 lo_hi keyer, 1,024 worlds) + Item 1 (`--epi-delta-alpha` 1.0 vs 0.25)
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key sem_lex --epi-keyer "$keyer_bin" --epi-delta-alpha 1.0 --out recall_epi1024_keyer_da100 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key sem_lex --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 --out recall_epi1024_keyer_da025 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
        # Direct Item 1 sweep on `cue=8 B` (`tag`) across delta_alpha = 1.0, 0.50, 0.25, 0.0
        for da in 1.0 0.50 0.25 0.0; do
            tag_da=$(echo "$da" | tr -d '.')
            if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key tag --epi-delta-alpha "$da" --out "recall_epi1024_tag8_da${tag_da}" >> "runs/$name.log" 2>&1; then
                fail "$name"; return 0
            fi
        done
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|addon_moe|end of stream|epi   |slow  |slow_epi|hybrid|cross-domain|  content|  embed|  sem_lex)' "runs/$name.log" | tr '\n' ' ')"
}

online_mutable_n22() {
    name=$1; meta=$2; keyer_bin=$3; is_hybrid=$4; da_val=$5; shift 5
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # Tag-only 8B belief revision test: given ONLY `#NNNNNN\n`, does model recall revised v2 vs stale v1?
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 --epi-key tag --epi-delta-alpha "$da_val" --eval-data data/nt-enwiki-n17 --out recall_tag8 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # Tag-free 48B belief revision test (with N22 lo_hi semantic keyer when episodic is active)
    if [ "$is_hybrid" = "1" ]; then
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key sem_lex --epi-keyer "$keyer_bin" --epi-delta-alpha "$da_val" --out recall_keyer48 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    else
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --out recall_cue48 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|end of stream|Belief revision|  slow|  epi|  hybrid|cross-domain)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Build Datasets (reusing cached EnWiki & OOD Parquet shards!)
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

if [ ! -f data/nt-keyer-train-3k/summary.json ]; then
    echo "building data/nt-keyer-train-3k (3,072 disjoint 4-domain worlds for N22 lo_hi keyer) $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train-3k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 22 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 768 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ ! -f data/nt-mutable-w256/summary.json ]; then
    echo "building data/nt-mutable-w256 (128 mutable + 128 stable belief-revision benchmark) $(date +%H:%M:%S)"
    python3 scripts/build_n21_mutable.py --out data/nt-mutable-w256 \
        --enwiki-cache "$ENWIKI_CACHE" --shard-offset 20 --data-seed 1 \
        --mutable-worlds 128 --stable-worlds 128 --controls 16 --docs-per-phase 4 --cp-every 32 || exit 1
fi

# ==============================================================================
# Shared N22 Presets
# ==============================================================================
M_N16=n16-bdet384-hmoe256-enwiki-144k
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON16="--addon-experts 16 --addon-rank 64 --addon-nov-thresh 0.72 --addon-gate-lo 0.55 --addon-gate-hi 0.75 --addon-clip 0.05 --addon-lr-scale 4.0"
KEYER_BIN=runs/n22-keyer-4dom-lohi/keyer.bin

# ==============================================================================
# Part A (Item 2): Deeper `lo_hi` (768d) InfoNCE Keyer + EnWiki Task D Eval
# ==============================================================================
run_keyer_train n22-keyer-4dom-lohi $M_N16 --data data/nt-keyer-train-3k --schedule blocked --embed-mode lo_hi --steps 3000 --batch 256 --lr 1.0e-3 --wd 2.0e-2 --keyer-hid 384 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03
online_enw_n22 n22-enw-keyer-lohi-epi256-blk $M_N16 "$KEYER_BIN" --data data/nt-enwiki-n17 --schedule blocked --consolidate-every 2 $C005 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25

# ==============================================================================
# Part B & C (Items 1 & 3): `AddonMoE` Domain Bank + `--epi-delta-alpha` (`nt-seq4-w1024`)
# ==============================================================================
# B1: Pure zero-init additive isolation (`--consolidate-scope addon-only`, 100% of θ_0 frozen!)
online_seq4_n22 n22-seq4-addon-only-blk    $M_N16 "$KEYER_BIN" 0 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 --consolidate-scope addon-only $ADDON16
# C1: Clean Item 1 ablation on N21 champion (`main-moe` + `--epi-copy-anchor` + `--epi-delta-alpha 0.25`, no AddonMoE)
online_seq4_n22 n22-seq4-copyanc-da25-blk  $M_N16 "$KEYER_BIN" 1 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25
# B2+C2: Joint `main-moe + AddonMoE` + `--epi-copy-anchor` + `--epi-delta-alpha 0.25`
online_seq4_n22 n22-seq4-moe-addon-da25-blk $M_N16 "$KEYER_BIN" 1 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON16 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25

# ==============================================================================
# Part D (Item 4 + Item 1): Active Parametric Unlearning on `nt-mutable-w256`
# ==============================================================================
# D1: Pure 0 B parametric revision unlearning (self-dreamed contrastive v1 -> θ_0)
online_mutable_n22 n22-mut-unlearn-0b-blk           $M_N16 "$KEYER_BIN" 0 1.0  --data data/nt-mutable-w256 --schedule blocked --consolidate-every 2 $C005 $REM50 --expert-stiff 6.0 --revision-unstiff 0.75 --revision-unlearn 2.0
# D2: Hybrid 66 KB targeted old_ep unlearning + `--epi-delta-alpha 0.25` (fixes N21 +0.35 BPB probe regression!)
online_mutable_n22 n22-mut-hybrid-unlearn-da25-blk  $M_N16 "$KEYER_BIN" 1 0.25 --data data/nt-mutable-w256 --schedule blocked --consolidate-every 2 $C005 $REM50 --expert-stiff 6.0 --revision-unstiff 0.75 --revision-unlearn 2.0 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
