#!/bin/sh
# N30 — Decoupled Z-Score `AddonMoE` Calibration + 10-Domain Multilingual / Cross-Script
#       Lifelong Learning on `339.1M` `n28-bdet512-hmoe256-enwiki-144k` (Zero Retraining!)
#
# Motivation from N29:
#   1. Decoupled claim-time vs inference-time gating + diagonal Mahalanobis z-score whitening
#      (`--addon-zscore --addon-id-norm 1.55 --addon-route-id-norm 1.10`):
#      N29 showed strict `id_norm = 1.65` achieved zero EnWiki drift (`+0.0001`) and `1.6030` AbsBPB,
#      but muted subtle prose OOD (`Books` −0.0074) and `addon-only` (`−0.0286`). Decoupling creation
#      vs routing thresholds and whitening by per-dimension `inv_std` should recover full `Books`
#      adaptation while keeping zero EnWiki drift and scale-invariance across `d`.
#   2. Tokenizer-free multilingual & cross-script 10-domain lifelong stream (`nt-seq10-multi-w1280`):
#      `enwiki -> arxiv -> code -> books -> dewiki -> frwiki -> ruwiki -> elwiki -> arwiki -> jawiki`
#      (1,280 worlds / 10,280 docs / 21.0 MB across 6 UTF-8 scripts: Latin, LaTeX, Python, Cyrillic,
#      Greek, Arabic RTL, and Japanese CJK/Kana) — directly testing raw-byte lifelong learning and
#      `AddonMoE` slot capacity (`SlowMoE`-only vs `M=16` vs `M=32`) beyond 4 domains!
#
# 6 runs (~4.0-4.5 h total on Colab L4, auto-resumes via Drive `summary.json`):
#   Part A — Decoupled Z-Score `AddonMoE` on 4-Domain (`nt-seq4-w1024`) & 6-Phase (`nt-revisit6-w768`):
#     1. `n30-n28-seq4-zsc-decoupled-blk`     : Joint `SlowMoE + AddonMoE` (`zscore`, `idn=1.55`, `rid=1.10`) + 3-mode recall
#     2. `n30-n28-seq4-addon-only-zsc-blk`    : Pure frozen-`θ_0` `addon-only` (`zscore`, `idn=1.55`, `rid=1.10`)
#     3. `n30-n28-rev6-zsc-decoupled-blk`     : 6-phase revisit (`nt-revisit6-w768`) + `recall_epi768_t185`
#   Part B — 10-Domain Multilingual & Cross-Script Lifelong Stream (`nt-seq10-multi-w1280`):
#     4. `n30-n28-seq10-moe-only-blk`         : `0 B` `SlowMoE`-only baseline across 10 domains / 6 scripts
#     5. `n30-n28-seq10-zsc-m16-blk`          : Joint `SlowMoE + AddonMoE` (`M=16`, `zscore`, `idn=1.55`, `rid=1.10`)
#     6. `n30-n28-seq10-zsc-m32-blk`          : Joint `SlowMoE + AddonMoE` (`M=32`, `zscore`, `idn=1.55`, `rid=1.10`)
#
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

online_seq4_n30() {
    name=$1; meta=$2; keyer_bin=$3; epi_mode=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_domains.py "runs/$name" data/nt-seq4-w1024 --json "runs/$name/domains.json" >> "runs/$name.log" 2>&1 || true
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 --eval-data data/nt-enwiki-n17 --out recall >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if [ "$epi_mode" = "full" ]; then
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
            --epi-cap 1024 --epi-bytes 256 --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --out recall_epi1024_entsem_t185 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 8 --gen-bytes 192 --temp 0.0 \
            --epi-cap 1024 --epi-bytes 256 --epi-key tag --epi-delta-alpha 0.25 --out recall_epi1024_tag8_da025 >> "runs/$name.log" 2>&1; then
            fail "$name"; return 0
        fi
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|timing   |addon     calibrated|domain-summary|addon_moe|end of stream|slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -14 | tr '\n' ' ')"
}

online_rev6_n30() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_domains.py "runs/$name" data/nt-revisit6-w768 --json "runs/$name/domains.json" >> "runs/$name.log" 2>&1 || true
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --epi-cap 768 --epi-bytes 256 --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
        --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --eval-data data/nt-enwiki-n17 --out recall_epi768_t185 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|timing   |addon     calibrated|domain-summary|addon_moe|end of stream|slow_epi|hybrid|cross-domain)' "runs/$name.log" | tail -14 | tr '\n' ' ')"
}

online_seq10_n30() {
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

# ==============================================================================
# Step 0: Datasets & Cached N28 339M Keyer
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

if [ ! -f data/nt-revisit6-w768/summary.json ]; then
    echo "building data/nt-revisit6-w768 $(date +%H:%M:%S)"
    python3 scripts/build_n20_revisit.py --out data/nt-revisit6-w768 \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 1 \
        --worlds-per-phase 128 --docs-per-world 8 --episodic-per-domain 6 --controls-per-domain 8 \
        --tests-per-world 2 --blocked-cp-every 64 --schedules blocked || exit 1
fi

if [ ! -f data/nt-seq10-multi-w1280/summary.json ]; then
    echo "building data/nt-seq10-multi-w1280 (10 domains / 6 UTF-8 scripts) $(date +%H:%M:%S)"
    python3 scripts/build_n30_multilingual.py --out data/nt-seq10-multi-w1280 \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 1 \
        --worlds-per-domain 128 --docs-per-world 8 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 2 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if ! fetch_keyer n28-keyer-4dom-lohi; then
    echo "FAIL: cached n28-keyer-4dom-lohi/keyer.bin not found on Drive!"; exit 1
fi

# ==============================================================================
# Shared N30 Presets (339.1M d=512 6-layer AddonMoE with Decoupled Z-Score Gating)
# ==============================================================================
M_N28=n28-bdet512-hmoe256-enwiki-144k
KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_ZSC16="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.03 --addon-lr-scale 4.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10"
ADDON_ZSC32="--addon-experts 32 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.03 --addon-lr-scale 4.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10"
EPI_DA25="--epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Part A: Decoupled Z-Score AddonMoE on 4-Domain & 6-Phase Revisit (339.1M)
# ==============================================================================
online_seq4_n30 n30-n28-seq4-zsc-decoupled-blk $M_N28 "$KEYER_N28" full \
    --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_ZSC16 $EPI_DA25

online_seq4_n30 n30-n28-seq4-addon-only-zsc-blk $M_N28 "$KEYER_N28" none \
    --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 $REM50 --consolidate-scope addon-only $ADDON_ZSC16

online_rev6_n30 n30-n28-rev6-zsc-decoupled-blk $M_N28 "$KEYER_N28" \
    --data data/nt-revisit6-w768 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_ZSC16 $EPI_DA25

# ==============================================================================
# Part B: 10-Domain Multilingual & Cross-Script Lifelong Stream (339.1M)
# ==============================================================================
online_seq10_n30 n30-n28-seq10-moe-only-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q

online_seq10_n30 n30-n28-seq10-zsc-m16-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_ZSC16 $EPI_DA25

online_seq10_n30 n30-n28-seq10-zsc-m32-blk $M_N28 \
    --data data/nt-seq10-multi-w1280 --schedule blocked --consolidate-every 4 $C005 $REM50 $STIFF_Q $ADDON_ZSC32 $EPI_DA25

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
