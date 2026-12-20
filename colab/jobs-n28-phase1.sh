#!/bin/sh
# N28 — Controlled Scale-Up to 339.2M `B-det + H-MoE-256` (`d_model=512, 11 layers, 6x256x192 MoE`)
#       + Single-Batch Periodic `θ_0` Anchor Refresh Parity Check on `n16`
#
# Structure (auto-resumes cleanly across Colab sessions via Drive `ckpt.bin` & `summary.json`):
#   Part 0 (~26 min on L4): `n16` (`145M`) parity verification of single-batch periodic `θ_0` refresh
#                           (confirms N27 speed ~1,585 s + N26 record dEnW ~ +0.006 & Mean4 ~ -0.170)
#   Part A (~9.5-11 h on L4 / ~3.5-4 h on A100, auto-resumable every 4,000 steps via Drive `ckpt.bin`):
#          Meta-train `n28-bdet512-hmoe256-enwiki-144k` (`339.2M` params = 2.34x N16; dense 35.4M, MoE 303.6M)
#          on exact N16 `0.80`-epoch `360k` unique EnWiki dataset (`data/nt-enwiki-360k`, `batch=4`, `steps=144000`)
#   Part B (~8 min): Train native `1024d` `lo_hi` contrastive SemanticKeyer (`n28-keyer-4dom-lohi`) on `n28`
#   Part C (~1.5-2.0 h on L4): Full continual-learning + generative-recall suite on `339.2M` `n28`:
#          - C1: EnWiki `256w` (`nt-enwiki-n17`, `dref=8`, `aref=16`) + `recall_entsem_t185`
#          - C2: 4-Domain Sequential `1,024w` (`nt-seq4-w1024`, `bpb155 + da25 + dref=16 + aref=16`) + 3-mode recall
#          - C3: 6-Phase Lifelong Revisit `768w` (`nt-revisit6-w768`, `bpb155 + da25 + dref=16 + aref=16`) + `recall_epi768_t185`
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
    echo "FAIL $1 (runs/$1.log)"; tail -12 "runs/$1.log"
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
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done |worldstream|fastmem)' "runs/$name.log" | tail -6 | tr '\n' ' ')"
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
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(keyer-train|  val_)' "runs/$name.log" | tr '\n' ' ')"
}

online_enw_n28() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
        --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --eval-data data/nt-enwiki-n17 --out recall_entsem_t185 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|timing   |recurring|consolidation|end of stream|cross-domain|  entity|  ent_sem)' "runs/$name.log" | tail -14 | tr '\n' ' ')"
}

online_seq4_n28() {
    name=$1; meta=$2; keyer_bin=$3; epi_mode=$4; shift 4
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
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
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|timing   |addon     calibrated|recurring|consolidation|addon_moe|end of stream|slow_epi|hybrid|cross-domain|  entity|  ent_sem)' "runs/$name.log" | tail -16 | tr '\n' ' ')"
}

online_rev6_n28() {
    name=$1; meta=$2; keyer_bin=$3; shift 3
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 192 --temp 0.0 \
        --epi-cap 768 --epi-bytes 256 --epi-key ent_sem --epi-keyer "$keyer_bin" --epi-delta-alpha 0.25 \
        --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --eval-data data/nt-enwiki-n17 --out recall_epi768_t185 >> "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|timing   |addon     calibrated|recurring|consolidation|addon_moe|end of stream|slow_epi|hybrid|cross-domain|  entity|  ent_sem)' "runs/$name.log" | tail -14 | tr '\n' ' ')"
}

# ==============================================================================
# Shared N28 Presets
# ==============================================================================
M_N16=n16-bdet384-hmoe256-enwiki-144k
M_N28=n28-bdet512-hmoe256-enwiki-144k
C005="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N24="--addon-experts 16 --addon-rank 64 --addon-nov-thresh 0.45 --addon-gate-lo 0.40 --addon-gate-hi 0.65 --addon-clip 0.05 --addon-lr-scale 4.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 0.0"
EPI_DA25="--epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Step 0: Datasets (reusing cached EnWiki & OOD Parquet shards)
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

# ==============================================================================
# Part 0: Quick `n16` Parity Check — Single-Batch Periodic `θ_0` Anchor Refresh
# ==============================================================================
if fetch_keyer n22-keyer-4dom-lohi; then
    online_seq4_n28 n28-n16-seq4-dref16-refbase-blk $M_N16 runs/n22-keyer-4dom-lohi/keyer.bin none \
        --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 --dream-refresh 16 $REM50 $STIFF_Q $ADDON_N24 $EPI_DA25
fi

# ==============================================================================
# Part A: Meta-Train 339.2M `B-det + H-MoE-256` (`d=512, 11L, 6x256x192`, 144k steps)
# ==============================================================================
if [ ! -f "$DRIVE_RUNS/$M_N28/summary.json" ] && [ ! -f data/nt-enwiki-360k/summary.json ]; then
    echo "building data/nt-enwiki-360k (360k unique EnWiki articles, 720k train windows) $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-360k --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --target-articles 360000 --train-windows 720000 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved,spaced || exit 1
fi

run_meta $M_N28 \
    --data data/nt-enwiki-360k --arch bdet \
    --d-model 512 --heads 8 --d-ff 2048 \
    --enc-layers 2 --main-layers 7 --dec-layers 2 \
    --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
    --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-layer 1 \
    --mem-int8 --mem-soft-norm --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 \
    --mem-write-l1 0.002 --mem-wl1-warmup 0.25 --mem-reset-sched 2,4,8,16,64,256 \
    --moe-experts 256 --moe-topk 2 --moe-dff 192 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.02 \
    --batch 4 --steps 144000 --warmup 1000 --lr 5.5e-4 --wd 0.08 \
    --eval-every 2000 --ckpt-every 4000 --log-every 200 --seed 1 --fp16

# ==============================================================================
# Part B: Train Native `1024d` `lo_hi` SemanticKeyer on `339.2M` `n28`
# ==============================================================================
if [ ! -f "$DRIVE_RUNS/n28-keyer-4dom-lohi/keyer.bin" ] && [ ! -f data/nt-keyer-train-3k/summary.json ]; then
    echo "building data/nt-keyer-train-3k (3,072 disjoint 4-domain worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train-3k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 22 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 768 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
fi

KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin
run_keyer_train n28-keyer-4dom-lohi $M_N28 --data data/nt-keyer-train-3k --schedule blocked --embed-mode lo_hi \
    --steps 3000 --batch 256 --lr 1.0e-3 --wd 2.0e-2 --keyer-hid 512 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

# ==============================================================================
# Part C: Full Continual-Learning & Recall Suite on 339.2M `n28`
# ==============================================================================
# C1: EnWiki `256w`
online_enw_n28 n28-enw-dref8-blk $M_N28 "$KEYER_N28" \
    --data data/nt-enwiki-n17 --schedule blocked --consolidate-every 2 $C005 --dream-refresh 8 \
    --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-delta-alpha 0.25

# C2: 4-Domain Sequential `1,024w` (`nt-seq4-w1024`) + 3-mode recall
online_seq4_n28 n28-seq4-moe-addon-dref16-blk $M_N28 "$KEYER_N28" full \
    --data data/nt-seq4-w1024 --schedule blocked --consolidate-every 4 $C005 --dream-refresh 16 $REM50 $STIFF_Q $ADDON_N24 $EPI_DA25

# C3: 6-Phase Lifelong Revisit `768w` (`nt-revisit6-w768`) + `recall_epi768_t185`
online_rev6_n28 n28-rev6-moe-addon-dref16-blk $M_N28 "$KEYER_N28" \
    --data data/nt-revisit6-w768 --schedule blocked --consolidate-every 4 $C005 --dream-refresh 16 $REM50 $STIFF_Q $ADDON_N24 $EPI_DA25

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
