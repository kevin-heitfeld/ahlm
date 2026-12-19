#!/bin/sh
# N23 — Three Targeted Fixes (Zero Retraining on `n16-bdet384-hmoe256-enwiki-144k` + Cached N22 `lo_hi` Keyer):
#   Part A (Item 3): Salient-Entity Inverted Index + `lo_hi` Neural Fusion (`ent_sem`) -> 5-way Task D benchmark
#   Part B (Item 1): Mean-Centered (`s_topic - mu_0`), EnWiki Dead-Zone (`id_norm`), Stiffened `AddonMoE` on `nt-seq4-w1024`
#   Part C (Item 2): Title-Prompted Compact (`10 KB` cue) Revision Unlearning on `nt-mutable-w256`
#
# Total runtime: ~1.8-2.2 h on Colab L4 (auto-resumes; skips completed runs on Drive).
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
    elif [ -f "$DRIVE_ARCHIVE_RUNS/$kname/keyer.bin" ]; then
        mkdir -p "runs/$kname" && cp "$DRIVE_ARCHIVE_RUNS/$kname/keyer.bin" "$DRIVE_ARCHIVE_RUNS/$kname/summary.json" "runs/$kname/"
        return 0
    fi
    return 1
}

online_enw_n23() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # 5-way Task D benchmark (`content`, `embed`, `sem_lex`, `entity`, `ent_sem`) + recall using `ent_sem`
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 --eval-data data/nt-enwiki-n17 --out recall_entsem >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|end of stream|epi   |slow_epi|hybrid|cross-domain|  content|  embed|  sem_lex|  entity|  ent_sem)' "runs/$name.log" | tr '\n' ' ')"
}

online_seq4_n23() {
    name=$1; meta=$2; keyer_bin=$3; run_epi1024=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --eval-data data/nt-enwiki-n17 --out recall >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if [ "$run_epi1024" = "1" ]; then
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 --out recall_epi1024_entsem_da025 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 --epi-cap 1024 --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 --out recall_epi1024_tag8_da025 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|addon_moe|end of stream|epi   |slow  |slow_epi|hybrid|cross-domain|  content|  embed|  sem_lex|  entity|  ent_sem)' "runs/$name.log" | tr '\n' ' ')"
}

online_mutable_n23() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 --eval-data data/nt-enwiki-n17 --out recall_tag8 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --out recall_cue48 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|end of stream|Belief revision|  slow|  full|cross-domain)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Datasets & Cached N22 Keyer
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

if [ ! -f data/nt-mutable-w256/summary.json ]; then
    echo "building data/nt-mutable-w256 $(date +%H:%M:%S)"
    python3 scripts/build_n21_mutable.py --out data/nt-mutable-w256 \
        --enwiki-cache "$ENWIKI_CACHE" --shard-offset 20 --data-seed 1 \
        --mutable-worlds 128 --stable-worlds 128 --controls 16 --docs-per-phase 4 --cp-every 32 || exit 1
fi

if ! fetch_keyer n22-keyer-4dom-lohi; then
    echo "FAIL: cached n22-keyer-4dom-lohi/keyer.bin not found on Drive!"; exit 1
fi

# ==============================================================================
# Shared N23 Presets
# ==============================================================================
M_N16=n16-bdet384-hmoe256-enwiki-144k
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_CTR="--addon-experts 16 --addon-rank 64 --addon-nov-thresh 0.45 --addon-gate-lo 0.35 --addon-gate-hi 0.60 --addon-clip 0.05 --addon-lr-scale 4.0 --addon-slot-stiff 12.0"
KEYER_BIN=runs/n22-keyer-4dom-lohi/keyer.bin

# ==============================================================================
# Part A (Item 3): Salient-Entity + `lo_hi` Neural Fusion (`ent_sem`) on EnWiki 256w
# ==============================================================================
online_enw_n23 n23-enw-entsem-epi256-blk $M_N16 "$KEYER_BIN" --data data/nt-enwiki-n17 --schedule blocked --consolidate-every 2 $C005 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25

# ==============================================================================
# Part B (Item 1): Mean-Centered, EnWiki-Gated, Stiffened `AddonMoE` (`nt-seq4-w1024`)
# ==============================================================================
# B1: Pure `addon-only` (`θ_0` 100% frozen!) with μ_0 centering + radial EnWiki dead-zone (1.15) + slot stiffness
online_seq4_n23 n23-seq4-addon-only-ctr-blk     $M_N16 "$KEYER_BIN" 0 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 --consolidate-scope addon-only $ADDON_CTR --addon-id-norm 1.15
# B2: Joint `main-moe + AddonMoE` with μ_0 centering + slot stiffness (NO radial dead-zone, keeps full Books plasticity)
online_seq4_n23 n23-seq4-moe-addon-ctr0-da25-blk $M_N16 "$KEYER_BIN" 1 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_CTR --addon-id-norm 0.0  --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25
# B3: Joint `main-moe + AddonMoE` with μ_0 centering + radial EnWiki dead-zone (1.15) + slot stiffness
online_seq4_n23 n23-seq4-moe-addon-ctr1-da25-blk $M_N16 "$KEYER_BIN" 1 --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_CTR --addon-id-norm 1.15 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25

# ==============================================================================
# Part C (Item 2): Title-Prompted Compact (`10 KB`) Revision Unlearning (`nt-mutable-w256`)
# ==============================================================================
online_mutable_n23 n23-mut-unlearn-cue48-blk $M_N16 --data data/nt-mutable-w256 --schedule blocked --consolidate-every 2 $C005 $REM50 --expert-stiff 6.0 --revision-unstiff 0.75 --revision-unlearn 2.5 --cue-bytes 48

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
