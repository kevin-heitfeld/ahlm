#!/bin/sh
# N24 — Optimization & Calibration Pass (Zero Retraining on `n16-bdet384-hmoe256-enwiki-144k` + Cached N22 `lo_hi` Keyer):
#   Part A (Item 2): Threshold-Calibrated Low-FP `entity` & `ent_sem` Task D Retrieval Pareto Sweep (EnWiki 256w)
#   Part B (Item 1): Surprisal-Gated (`--addon-claim-bpb`) + Matched-Length 512 B `mu_0`/`sigma_0` `AddonMoE` (`nt-seq4-w1024`)
#                    + 4-Domain 1,024w `ent_sem` Pareto Sweep
#
# Total runtime: ~1.5-1.8 h on Colab L4 (auto-resumes; skips completed runs on Drive).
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

online_enw_pareto_n24() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    # 5-point Task D Pareto calibration sweep on the exact same saved episodic_final.bin
    for pt in "c25:1.75:0.25" "c32:1.75:0.32" "c38:1.75:0.38" "c45:1.75:0.45" "t20_c38:2.00:0.38"; do
        tag=$(echo "$pt" | cut -d: -f1)
        eth=$(echo "$pt" | cut -d: -f2)
        eco=$(echo "$pt" | cut -d: -f3)
        extra=""
        if [ "$tag" = "c38" ]; then extra="--eval-data data/nt-enwiki-n17"; fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
            --epi-ent-thresh "$eth" --epi-ent-cos "$eco" $extra --out "recall_entsem_$tag" >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    done
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(recurring|consolidation|end of stream|cross-domain|  entity|  ent_sem)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

online_seq4_n24() {
    name=$1; meta=$2; keyer_bin=$3; sweep_mode=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --eval-data data/nt-enwiki-n17 --out recall >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if [ "$sweep_mode" = "pareto" ]; then
        for pt in "c25:1.75:0.25" "c32:1.75:0.32" "c38:1.75:0.38" "c45:1.75:0.45"; do
            tag=$(echo "$pt" | cut -d: -f1)
            eth=$(echo "$pt" | cut -d: -f2)
            eco=$(echo "$pt" | cut -d: -f3)
            if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
                --epi-cap 1024 --epi-bytes 256 --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
                --epi-ent-thresh "$eth" --epi-ent-cos "$eco" --out "recall_epi1024_entsem_$tag" >> "runs/$name.log" 2>&1; then
                fail "$name"; return 0
            fi
        done
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 \
            --epi-cap 1024 --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 --out recall_epi1024_tag8_da025 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    elif [ "$sweep_mode" = "single" ]; then
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-cap 1024 --epi-bytes 256 --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
            --epi-ent-thresh 1.75 --epi-ent-cos 0.38 --out recall_epi1024_entsem_c38 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 \
            --epi-cap 1024 --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 --out recall_epi1024_tag8_da025 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(addon     calibrated|recurring|consolidation|addon_moe|end of stream|slow_epi|hybrid|cross-domain|  entity|  ent_sem)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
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

if ! fetch_keyer n22-keyer-4dom-lohi; then
    echo "FAIL: cached n22-keyer-4dom-lohi/keyer.bin not found on Drive!"; exit 1
fi

# ==============================================================================
# Shared N24 Presets
# ==============================================================================
M_N16=n16-bdet384-hmoe256-enwiki-144k
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N24="--addon-experts 16 --addon-rank 64 --addon-nov-thresh 0.45 --addon-gate-lo 0.40 --addon-gate-hi 0.65 --addon-clip 0.05 --addon-lr-scale 4.0 --addon-slot-stiff 12.0"
KEYER_BIN=runs/n22-keyer-4dom-lohi/keyer.bin

# ==============================================================================
# Part A (Item 2): Threshold-Calibrated `entity` & `ent_sem` Pareto Sweep (EnWiki 256w)
# ==============================================================================
online_enw_pareto_n24 n24-enw-entsem-cal-blk $M_N16 "$KEYER_BIN" --data data/nt-enwiki-n17 --schedule blocked --consolidate-every 2 $C005 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25

# ==============================================================================
# Part B (Item 1): Surprisal-Gated + Matched-Length 512 B `AddonMoE` (`nt-seq4-w1024`)
# ==============================================================================
# B1: Pure `addon-only` (`theta_0` 100% frozen!) with 512 B `mu_0` + surprisal gate (`claim_bpb=1.55`) -> target dEnW ~ 0.000
online_seq4_n24 n24-seq4-addon-only-bpb155-blk $M_N16 "$KEYER_BIN" none --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 --consolidate-scope addon-only $ADDON_N24 --addon-claim-bpb 1.55 --addon-id-norm 0.0

# B2: Joint `main-moe + AddonMoE` with 512 B `mu_0` + surprisal gate (`claim_bpb=1.55`) + 4-domain `ent_sem` Pareto sweep
online_seq4_n24 n24-seq4-moe-addon-bpb155-da25-blk $M_N16 "$KEYER_BIN" pareto --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N24 --addon-claim-bpb 1.55 --addon-id-norm 0.0 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25

# B3: Joint `main-moe + AddonMoE` with stricter surprisal gate (`claim_bpb=1.65`) + matched-length radial dead-zone (`id_norm=1.25`)
online_seq4_n24 n24-seq4-moe-addon-bpb165-idn125-da25-blk $M_N16 "$KEYER_BIN" single --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_N24 --addon-claim-bpb 1.65 --addon-id-norm 1.25 --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
