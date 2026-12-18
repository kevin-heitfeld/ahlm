#!/bin/sh
# N21 â€” Four Near-Term Frontiers (Zero Retraining on `n16-bdet384-hmoe256-enwiki-144k`):
#   Part A (Item 1): Contrastive InfoNCE Semantic Keyer (`keyer-train`) -> Task D cross-paragraph retrieval
#   Part B (Item 2): Stiffness-Aware Topic Router Adaptation (`--router-adapt --router-free-reg`) on `nt-seq4-w1024`
#   Part C (Item 3): Episodic-Aware `SlowMoE` Calibration (`--epi-moe-scale` sweep + `--epi-copy-anchor`)
#   Part D (Item 4): Mutable-World Belief-Revision Benchmark (`nt-mutable-w256`) + `--revision-unstiff`
#
# Total runtime: ~2.3-2.7 h on Colab L4 (auto-resumes; skips completed runs on Drive).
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
            */summary.json|*/params_final.bin|*/m_final.bin) ;;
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

online_enw_keyer() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # Compare raw frozen embeddings vs N21 trained InfoNCE semantic keyer on EnWiki Task D + recall
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key sem_lex --eval-data data/nt-enwiki-n17 --out recall_raw_semlex >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key embed --epi-keyer "$keyer_bin" --out recall_keyer_embed >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key sem_lex --epi-keyer "$keyer_bin" --out recall_keyer_semlex >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|end of stream|epi   |slow_epi|hybrid|cross-domain|  content|  embed|  sem_lex)' "runs/$name.log" | tr '\n' ' ')"
}

online_seq4_n21() {
    name=$1; meta=$2; keyer_bin=$3; run_calib=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --eval-data data/nt-enwiki-n17 --out recall >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if [ "$run_calib" = "1" ]; then
        # Item 1 (4-domain Task D with trained keyer, 1,024 worlds) + Item 3 (`--epi-moe-scale` calibration sweep)
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key sem_lex --epi-keyer "$keyer_bin" --epi-moe-scale 1.0 --out recall_epi1024_keyer_s100 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key sem_lex --epi-keyer "$keyer_bin" --epi-moe-scale 0.25 --out recall_epi1024_keyer_s025 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
        # Direct fix check for N20 Falsification 1 (`cue=8 B` arXiv boilerplate drop: moe_scale 1.0 vs 0.25 vs 0.0)
        for ms in 1.0 0.25 0.0; do
            tag_ms=$(echo "$ms" | tr -d '.')
            if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key tag --epi-moe-scale "$ms" --out "recall_epi1024_tag8_s${tag_ms}" >> "runs/$name.log" 2>&1; then
                fail "$name"; return 0
            fi
        done
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|end of stream|epi   |slow  |slow_epi|hybrid|cross-domain|  content|  embed|  sem_lex)' "runs/$name.log" | tr '\n' ' ')"
}

online_mutable() {
    name=$1; meta=$2; keyer_bin=$3; is_hybrid=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # Tag-only 8B belief revision test: given ONLY `#NNNNNN\n`, does model recall revised v2 vs stale v1?
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 --epi-key tag --eval-data data/nt-enwiki-n17 --out recall_tag8 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # Tag-free 48B belief revision test (with trained semantic keyer when episodic is active)
    if [ "$is_hybrid" = "1" ]; then
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key sem_lex --epi-keyer "$keyer_bin" --out recall_keyer48 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    else
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --out recall_cue48 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin"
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

if [ ! -f data/nt-keyer-train/summary.json ]; then
    echo "building data/nt-keyer-train (100% disjoint 4-domain shards for InfoNCE keyer) $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 21 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 256 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ ! -f data/nt-mutable-w256/summary.json ]; then
    echo "building data/nt-mutable-w256 (128 mutable + 128 stable belief-revision benchmark) $(date +%H:%M:%S)"
    python3 scripts/build_n21_mutable.py --out data/nt-mutable-w256 \
        --enwiki-cache "$ENWIKI_CACHE" --shard-offset 20 --data-seed 1 \
        --mutable-worlds 128 --stable-worlds 128 --controls 16 --docs-per-phase 4 --cp-every 32 || exit 1
fi
cp data/nt-mutable-w256/mutable_map.json "$DRIVE_RUNS/n21-mutable-map.json" 2>/dev/null

# ==============================================================================
# Shared N21 Presets
# ==============================================================================
M_N16=n16-bdet384-hmoe256-enwiki-144k
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
KEYER_BIN=runs/n21-keyer-4dom/keyer.bin

# ==============================================================================
# Part A (Item 1): Contrastive InfoNCE Semantic Keyer + EnWiki Task D Eval
# ==============================================================================
run_keyer_train n21-keyer-4dom $M_N16 --data data/nt-keyer-train --schedule blocked --steps 1500 --batch 128 --lr 1.0e-3 --wd 1.0e-2 --keyer-hid 256 --keyer-out 128 --keyer-tau 0.07 --target-fp 0.03
online_enw_keyer n21-enw-keyer-epi256-blk $M_N16 "$KEYER_BIN" --data data/nt-enwiki-n17 --schedule blocked --consolidate-every 2 $C005 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm

# ==============================================================================
# Part B & C (Items 2 & 3): Stiffness-Aware Topic Router Adaptation + Episodic SlowMoE Calibration (`nt-seq4-w1024`)
# ==============================================================================
online_seq4_n21 n21-seq4-rtadapt-r02-blk  $M_N16 "$KEYER_BIN" 0 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q --router-adapt --router-free-reg 0.20 --router-lr-scale 0.5 --router-clip 0.01
online_seq4_n21 n21-seq4-rtadapt-r05-blk  $M_N16 "$KEYER_BIN" 1 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q --router-adapt --router-free-reg 0.50 --router-lr-scale 0.5 --router-clip 0.01
online_seq4_n21 n21-seq4-copyanc-epi256-blk $M_N16 "$KEYER_BIN" 1 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor

# ==============================================================================
# Part D (Item 4): WorldStream-Mutable Belief Revision (`nt-mutable-w256`)
# ==============================================================================
online_mutable n21-mut-stiff6-blk           $M_N16 "$KEYER_BIN" 0 --data data/nt-mutable-w256 --schedule blocked --consolidate-every 2 $C005 $REM50 --expert-stiff 6.0
online_mutable n21-mut-unstiff75-blk        $M_N16 "$KEYER_BIN" 0 --data data/nt-mutable-w256 --schedule blocked --consolidate-every 2 $C005 $REM50 --expert-stiff 6.0 --revision-unstiff 0.75
online_mutable n21-mut-hybrid-unstiff75-blk $M_N16 "$KEYER_BIN" 1 --data data/nt-mutable-w256 --schedule blocked --consolidate-every 2 $C005 $REM50 --expert-stiff 6.0 --revision-unstiff 0.75 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-moe-scale 0.25

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
