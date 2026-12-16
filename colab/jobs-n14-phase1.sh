#!/bin/sh
# N14 Phase 1 — Idle-Preserving Hard Trust Region (`--anchor-clip`), Active-Only Sparse AdamW
# (`--sparse-adamw`), Fresh `theta_0` Anchor Refresh (`--anchor-refresh`), & Gentle Step Budget
#
# Motivation from N12 + N13:
#   - N12 (coupled `anchor_grad`): `sDrf ~ 0.000`, `netRawM0 = -0.00177`, zero collapse, but AdamW
#     normalized idle experts' `0.01 * Delta` into `sign(Delta)`, erasing them in ~15 steps (`lost 73-97%`).
#   - N13 (decoupled `anchor_decay` / `wd=0`): confirmed idle-expert preservation (`lost: 0.73 -> 0.08`,
#     `body_first` relative gap `+0.134..+0.199` BPB), but removing the weight-space clamp caused severe
#     global drift (`sDrf = +0.14..+0.51` BPB) driven by: (1) 12-step `lr=1.5e-4, alpha=1.00` cycle-#1
#     `10x` KL overshoot, (2) recursive self-dreaming, (3) memorizing the static `16`-seq (`3 KB`) anchor
#     pool, and (4) dense AdamW momentum coasting on idle (`g=0`) experts.
#   - N14 combines:
#     1. Hard `L_inf` trust-region projection `--anchor-clip D` (`0%` decay on idle experts inside the ball
#        forever, strict bound on active experts),
#     2. Active-only `--sparse-adamw` (bit-for-bit frozen `p, m, v` whenever `g == 0`),
#     3. Periodic fresh `theta_0` anchor regeneration `--anchor-refresh 16` (`0 B` extra persistent storage),
#     4. Gentle consolidation step budget (`lr=5e-5, steps=6, alpha=0.75`) vs standard (`lr=1.5e-4, steps=12`).
#
# Structure (14 zero-retraining online runs across 2 existing checkpoints, 0 B extra storage):
#   Part A (6 runs on `n12-bdet384-hmoe128-enwiki-96k`, `nt-enwiki-w64` blocked ablation ladder):
#     - `clip002-sp`, `clip005-sp`, `clip010-sp` (trust-region radius sweep `D = 0.002 / 0.005 / 0.010`)
#     - `clip005-dense` (controls `--sparse-adamw` vs dense AdamW at `D = 0.005`)
#     - `clip005-sp-gnt` (`lr=5e-5, steps=6, alpha=0.75` gentle step budget + `D = 0.005`)
#     - `noclip-sp-gnt` (`D = 0` control: sparse AdamW + fresh anchors + gentle budget alone)
#   Part B (4 runs on `n12-bdet384-hmoe128-enwiki-96k`, `nt-enwiki` `256` worlds / `2,080` docs):
#     - `clip002-sp` & `clip005-sp-gnt` on both `blocked` and `interleaved`
#   Part C (4 runs on `n10p2-bdet384-hmoe64-68k`, `nt-wiki-long` `256` worlds / `2,080` docs):
#     - `clip002-sp` & `clip005-sp-gnt` on both `blocked` and `interleaved`
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
WT_CACHE=$DRIVE_ROOT/cache_wt103
ENWIKI_CACHE=/content/cache_enwiki
if [ -L runs ]; then rm runs; fi
mkdir -p runs
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

copy_run() {
    mkdir -p "$DRIVE_RUNS/$1" || return 1
    for f in runs/$1/*; do
        case "$f" in */summary.json) ;; *) cp -r "$f" "$DRIVE_RUNS/$1/" || return 1 ;; esac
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
    echo "FAIL $1 (runs/$1.log)"; tail -8 "runs/$1.log"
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

online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then
        echo "FAIL $name: meta run $meta (best_params.bin) not in runs/ or archive/runs/"
        failed="$failed $name"
        return 0
    fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|consolidation|dreaming|end of stream|prequential)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Step 0a: Stream-only Authentic English Wikipedia (`nt-enwiki-w64` 64w & `nt-enwiki` 256w)
# ==============================================================================
if [ ! -f data/nt-enwiki-w64/summary.json ]; then
    echo "building data/nt-enwiki-w64 (stream-only, 64 worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-w64 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 64 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --schedules blocked,interleaved,spaced || exit 1
fi

if [ ! -f data/nt-enwiki/summary.json ]; then
    echo "building data/nt-enwiki (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part A: Ablation Ladder on `n12-bdet384-hmoe128-enwiki-96k` (`nt-enwiki-w64` blocked)
# ==============================================================================
M_N12=n12-bdet384-hmoe128-enwiki-96k
BASE_E64="--data data/nt-enwiki-w64 --schedule blocked --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 2 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --release-mode none --dream-cfg 0.0"

online n14-enwiki128-w64-clip002-sp     $M_N12 $BASE_E64 --anchor-clip 0.002 --sparse-adamw --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-enwiki128-w64-clip005-sp     $M_N12 $BASE_E64 --anchor-clip 0.005 --sparse-adamw --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-enwiki128-w64-clip010-sp     $M_N12 $BASE_E64 --anchor-clip 0.010 --sparse-adamw --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-enwiki128-w64-clip005-dense  $M_N12 $BASE_E64 --anchor-clip 0.005                --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-enwiki128-w64-clip005-sp-gnt $M_N12 $BASE_E64 --anchor-clip 0.005 --sparse-adamw --consolidate-steps 6  --distill-alpha 0.75 --lr 5.0e-5
online n14-enwiki128-w64-noclip-sp-gnt  $M_N12 $BASE_E64 --anchor-clip 0.0   --sparse-adamw --consolidate-steps 6  --distill-alpha 0.75 --lr 5.0e-5

# ==============================================================================
# Part B: Long-Horizon `256` Worlds on `n12-bdet384-hmoe128-enwiki-96k` (`nt-enwiki`)
# ==============================================================================
BASE_E256="--data data/nt-enwiki --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 4 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --release-mode none --dream-cfg 0.0"

online n14-enwiki128-w256-clip002-sp-blk     $M_N12 $BASE_E256 --schedule blocked     --anchor-clip 0.002 --sparse-adamw --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-enwiki128-w256-clip005-sp-gnt-blk $M_N12 $BASE_E256 --schedule blocked     --anchor-clip 0.005 --sparse-adamw --consolidate-steps 6  --distill-alpha 0.75 --lr 5.0e-5
online n14-enwiki128-w256-clip002-sp-int     $M_N12 $BASE_E256 --schedule interleaved --anchor-clip 0.002 --sparse-adamw --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-enwiki128-w256-clip005-sp-gnt-int $M_N12 $BASE_E256 --schedule interleaved --anchor-clip 0.005 --sparse-adamw --consolidate-steps 6  --distill-alpha 0.75 --lr 5.0e-5

# ==============================================================================
# Step 0b: Stream-only WikiText-103 (`nt-wiki-long` 256w)
# ==============================================================================
if [ ! -f data/nt-wiki-long/summary.json ]; then
    echo "building data/nt-wiki-long (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki-long --cache-dir "$WT_CACHE" --data-seed 1 \
        --stream-only --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part C: Long-Horizon `256` Worlds on `n10p2-bdet384-hmoe64-68k` (`nt-wiki-long`)
# ==============================================================================
M_N10P2=n10p2-bdet384-hmoe64-68k
BASE_P2_256="--data data/nt-wiki-long --method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-every 4 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --release-mode none --dream-cfg 0.0"

online n14-p2-w256-clip002-sp-blk     $M_N10P2 $BASE_P2_256 --schedule blocked     --anchor-clip 0.002 --sparse-adamw --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-p2-w256-clip005-sp-gnt-blk $M_N10P2 $BASE_P2_256 --schedule blocked     --anchor-clip 0.005 --sparse-adamw --consolidate-steps 6  --distill-alpha 0.75 --lr 5.0e-5
online n14-p2-w256-clip002-sp-int     $M_N10P2 $BASE_P2_256 --schedule interleaved --anchor-clip 0.002 --sparse-adamw --consolidate-steps 12 --distill-alpha 1.00 --lr 1.5e-4
online n14-p2-w256-clip005-sp-gnt-int $M_N10P2 $BASE_P2_256 --schedule interleaved --anchor-clip 0.005 --sparse-adamw --consolidate-steps 6  --distill-alpha 0.75 --lr 5.0e-5

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
