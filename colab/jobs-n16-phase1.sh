#!/bin/sh
# N16 Phase 1 — Combined Option A (`n12-128E` Handoff Polish at `w256` & `w1024`) +
#               Option B (`145.3M` `256`-Expert Hybrid `SlowMoE` `144k`-Step `< 1`-Epoch Wikipedia Backbone & Online Suite)
#
# Motivation from N15:
#   - Option A (zero-retraining polish on `n12-bdet384-hmoe128-enwiki-96k`):
#     N15 proved `rel95` completely eliminates `FastMem` `M`-saturation drift (`drf: +0.0020 -> -0.0008`),
#     restores `Pi ~ FM`, and beats `FM` on `pLat`, `finA`, and `bf1A`, while `ev2` lifts `w256` `slowAll`
#     to `+0.306` and `alpha=1.00` matches `0.75` at zero drift. Combining `ev2 + rel95 + alpha=1.00` on
#     `w256` (all 3 schedules) and `gnt + rel95 + alpha=1.00` on `w1024` (`blk` & `int`) cures `w1024`'s
#     `M`-saturation drift (`+0.0060/+0.0104 -> ~0`) and unites peak retention with peak raw BPB.
#   - Option B (next architectural leap — `256`-expert Hybrid `SlowMoE`, `0.78%` active):
#     `n12-128E` (`96k` steps, `wd=0.12`) landed at `val=1.2552` (+0.041 above `64E`) because each of 128
#     experts saw 2x fewer updates. Scaling to `256 x 2 x 128` (`145.3M` params, LOWER MF/B ~23.9 < `128E`
#     24.62, 2x sparser routing = `0.78%` active!) over `144k` steps (`0.80` epochs on `360k` unique authentic
#     Wikipedia articles, `wd=0.08`, `lr=7e-4`) targets BOTH `val <= 1.19` BPB AND higher `1,024`-article
#     slow-weight capacity!
#
# Structure (13 runs total: 5 zero-retraining Option A + 1 auto-resumable meta-train + 7 Option B online runs):
#   Part A (5 zero-retraining runs on `n12-bdet384-hmoe128-enwiki-96k`, `0 B` extra):
#     - `w256` (`blk`, `int`, `spc`): `ev2 + rel95 + alpha=1.00` (`clip=0.005`, `sparse-adamw`, `ref=16`)
#     - `w1024` (`blk`, `int`, `--shard-offset 20`): `ev8 + rel95 + alpha=1.00`
#   Part B (1 meta-training run, auto-resumable via Drive `ckpt.bin`):
#     - `n16-bdet384-hmoe256-enwiki-144k` (`256x2x128`, `145.3M`, `0.80` epochs on `360k` unique enwiki)
#   Part C (7 online runs on `n16-bdet384-hmoe256-enwiki-144k` `best_params.bin`, `0 B` extra):
#     - `w256` (`nt-enwiki-360k`): `fm-blk`, `gnt-rel95-blk` (`ev4`), `ev2-rel95-blk` (`ev2`), `gnt-rel95-int` (`ev4`)
#     - `w1024` (EXACT same `--shard-offset 20` 1,024-article stream as `n12-128E`): `fm-blk`, `gnt-rel95-blk`, `gnt-rel95-int`
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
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
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done |worldstream|fastmem)' "runs/$name.log" | tr '\n' ' ')"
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
# Step 0a: Stream-only `nt-enwiki` (`256`w) & `nt-enwiki-w1024` (`1,024`w, `--shard-offset 20`)
# ==============================================================================
if [ ! -f data/nt-enwiki/summary.json ]; then
    echo "building data/nt-enwiki (stream-only, 256 worlds / 2,080 docs) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --target-articles 265000 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

if [ ! -f data/nt-enwiki-w1024/summary.json ]; then
    echo "building data/nt-enwiki-w1024 (stream-only, 1,024 worlds / 8,224 docs, shard-offset 20) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-w1024 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --stream-only --shard-offset 20 --target-articles 35000 \
        --worlds 1024 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 2 \
        --blocked-cp-every 64 --schedules blocked,interleaved || exit 1
fi

# ==============================================================================
# Part A (Option A): `n12-128E` Two-Timescale Handoff Polish (`rel95 + alpha=1.00`)
# ==============================================================================
M_N12=n12-bdet384-hmoe128-enwiki-96k
GNT_R95="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --consolidate-steps 6 --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --lr 5.0e-5 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0"

online n16-enwiki128-w256-ev2-rel95-a100-blk $M_N12 --data data/nt-enwiki       --schedule blocked     --consolidate-every 2 $GNT_R95
online n16-enwiki128-w256-ev2-rel95-a100-int $M_N12 --data data/nt-enwiki       --schedule interleaved --consolidate-every 2 $GNT_R95
online n16-enwiki128-w256-ev2-rel95-a100-spc $M_N12 --data data/nt-enwiki       --schedule spaced      --consolidate-every 2 $GNT_R95
online n16-enwiki128-w1024-gnt-rel95-blk     $M_N12 --data data/nt-enwiki-w1024 --schedule blocked     --consolidate-every 8 $GNT_R95
online n16-enwiki128-w1024-gnt-rel95-int     $M_N12 --data data/nt-enwiki-w1024 --schedule interleaved --consolidate-every 8 $GNT_R95

# ==============================================================================
# Step 0b: Build `0.80`-Epoch `360k`-Article Authentic English Wikipedia (`data/nt-enwiki-360k`)
# ==============================================================================
# Uses ~11-14 shards starting from shard-offset 0 -> 100% disjoint from `nt-enwiki-w1024` (shard-offset 20).
if [ ! -f data/nt-enwiki-360k/summary.json ]; then
    echo "building data/nt-enwiki-360k (360k unique enwiki articles, 720,000 train windows, 256 eval worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-360k --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --target-articles 360000 --train-windows 720000 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

# ==============================================================================
# Part B (Option B): Meta-Train `145.3M` `256`-Expert Hybrid `SlowMoE` (`256x2x128`, `0.78%` Active, `144k` Steps)
# ==============================================================================
M_N16=n16-bdet384-hmoe256-enwiki-144k
run_meta $M_N16 \
    --data data/nt-enwiki-360k --arch bdet \
    --d-model 384 --heads 6 --d-ff 1536 \
    --enc-layers 2 --main-layers 6 --dec-layers 2 \
    --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
    --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 \
    --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
    --mem-write-l1 0.002 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256 \
    --moe-experts 256 --moe-topk 2 --moe-dff 128 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.02 \
    --batch 4 --steps 144000 --warmup 800 --lr 7e-4 --wd 0.08 \
    --eval-every 2000 --ckpt-every 8000 --log-every 200 --seed 1 --fp16

# ==============================================================================
# Part C (Option B Online): Evaluate `n16-256E` on `w256` (`nt-enwiki-360k`) & `w1024` (`nt-enwiki-w1024`)
# ==============================================================================
online n16-enwiki256-w256-fm-blk        $M_N16 --data data/nt-enwiki-360k  --schedule blocked     --method fastmem
online n16-enwiki256-w256-gnt-rel95-blk $M_N16 --data data/nt-enwiki-360k  --schedule blocked     --consolidate-every 4 $GNT_R95
online n16-enwiki256-w256-ev2-rel95-blk $M_N16 --data data/nt-enwiki-360k  --schedule blocked     --consolidate-every 2 $GNT_R95
online n16-enwiki256-w256-gnt-rel95-int $M_N16 --data data/nt-enwiki-360k  --schedule interleaved --consolidate-every 4 $GNT_R95
online n16-enwiki256-w1024-fm-blk       $M_N16 --data data/nt-enwiki-w1024 --schedule blocked     --method fastmem
online n16-enwiki256-w1024-gnt-rel95-blk $M_N16 --data data/nt-enwiki-w1024 --schedule blocked    --consolidate-every 8 $GNT_R95
online n16-enwiki256-w1024-gnt-rel95-int $M_N16 --data data/nt-enwiki-w1024 --schedule interleaved --consolidate-every 8 $GNT_R95

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
