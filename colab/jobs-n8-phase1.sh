#!/bin/sh
# N8 Phase 1 — Topic-Conditioned 64-Expert `SlowMoE` (`81.3M`, `3.1%` active) + Stronger `FastMem` Teacher (`wl1=0.004`)
# 100% hierarchical `B-det 2/6/2` (`d=384`) on unmodified English WikiText-103 (`nt-wiki`).
#
# Tests two clean architectural upgrades over N7 (`slowEnd = +0.030`, `sDrf = -0.0006`, `ctxD = +0.0003`):
#   1. Causal topic-EMA routing (`--moe-topic-ema 0.04`, half-life ~17 chunks ~65 B) so all chunks of an
#      article/paragraph route consistently to topic-specialized experts (out of 64, top-2 = 3.1% active,
#      d_exp = 256 -> +62.9M sparse slow params at virtually unchanged FLOPs) — tested in BOTH:
#        - Part A: Pure topic routing (`--moe-topic-only`: r_t = s_t W_r)
#        - Part B: Hybrid topic + local routing (r_t = h2_t W_r + s_t W_rt)
#   2. Stronger `FastMem` teacher (`--mem-write-l1 0.004` vs N7 P2's `0.010`), plus pushing consolidation
#      intensity (`lr = 1e-4 / 2e-4`, `alpha = 0.0 / 0.50 / 1.00`, `steps = 8..16`) inside `main-moe`.
#
# Upload ahlm-src.tar.gz and copy this file to MyDrive/ahlm/jobs.sh.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
WT_CACHE=$DRIVE_ROOT/cache_wt103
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
        mv "runs/$n/.synced.new" "runs/$n/.synced"
    fi
}

run_meta() {
    name=$1; shift
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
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
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' "runs/$name/summary.json" | head -1) $(grep -oE '"(g4_gain_first|g4_share|eta_mem_d0|eta_mem_k4|eta_mem_k16|eta_mem_k64|beta_hdr|beta_body)": [0-9a-z.-]*' "runs/$name/summary.json" | tr '\n' ' ')"
}

online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if [ ! -f "runs/$meta/params.bin" ]; then
        mkdir -p "runs/$meta" && cp "$DRIVE_RUNS/$meta/summary.json" "$DRIVE_RUNS/$meta/params.bin" "runs/$meta/" \
            || { echo "FAIL $name: meta run $meta not on Drive"; failed="$failed $name"; return 0; }
    fi
    if ! $X online --run "$meta" --out "$name" --fp16 "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|consolidation|end of stream|prequential)' "runs/$name.log" | tr '\n' ' ')"
}

# ==============================================================================
# Step 0: Ensure `data/nt-wiki` (WikiText-103) exists
# ==============================================================================
if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki from WikiText-103 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 --train-windows 98304 --val-pairs 128 --schedules blocked,interleaved,spaced || exit 1
fi

BDET_N8="--data data/nt-wiki --arch bdet --d-model 384 --heads 6 --d-ff 1536 --enc-layers 2 --main-layers 6 --dec-layers 2 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 --batch 4 --lr 6e-4 --warmup 400 --eval-every 1000 --steps 48000 --seed 1 --fp16 --mem-layer 1 --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-write-l1 0.004 --mem-wl1-warmup 0.25 --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256 --moe-experts 64 --moe-topk 2 --moe-dff 256 --moe-bal 0.01 --moe-bal-ema 0.01 --moe-topic-ema 0.04"

CON_BASE="--method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope main-moe --consolidate-every 2 --replay-seqs 8 --replay-recent 2 --replay-len 192 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none"

# ==============================================================================
# Part A: Pure Topic-Routed 64-Expert `SlowMoE` (`--moe-topic-only`, `81.3M` params)
# ==============================================================================
M_TMOE=n8-bdet384-tmoe64-wiki
run_meta $M_TMOE $BDET_N8 --moe-topic-only

online n8-tmoe64-fm-blk              $M_TMOE --schedule blocked     --method fastmem
online n8-tmoe64-fm-int              $M_TMOE --schedule interleaved --method fastmem
online n8-tmoe64-con-a000-lr1e4-blk  $M_TMOE --schedule blocked     $CON_BASE --consolidate-steps 8  --distill-alpha 0.00 --anchor-seqs 2 --anchor-weight 2.0 --lr 1e-4
online n8-tmoe64-con-a050-lr1e4-blk  $M_TMOE --schedule blocked     $CON_BASE --consolidate-steps 8  --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 1e-4
online n8-tmoe64-con-a050-lr2e4-blk  $M_TMOE --schedule blocked     $CON_BASE --consolidate-steps 12 --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 2e-4
online n8-tmoe64-con-a100-lr1e4-blk  $M_TMOE --schedule blocked     $CON_BASE --consolidate-steps 12 --distill-alpha 1.00 --anchor-seqs 2 --anchor-weight 4.0 --lr 1e-4
online n8-tmoe64-con-a100-lr2e4-blk  $M_TMOE --schedule blocked     $CON_BASE --consolidate-steps 16 --distill-alpha 1.00 --anchor-seqs 2 --anchor-weight 4.0 --lr 2e-4
online n8-tmoe64-con-a050-lr2e4-int  $M_TMOE --schedule interleaved $CON_BASE --consolidate-steps 12 --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 2e-4
online n8-tmoe64-con-a050-lr2e4-spc  $M_TMOE --schedule spaced      $CON_BASE --consolidate-steps 12 --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 2e-4

# ==============================================================================
# Part B: Hybrid Topic + Local 64-Expert `SlowMoE` (`81.4M` params, Ablation)
# ==============================================================================
M_HMOE=n8-bdet384-hmoe64-wiki
run_meta $M_HMOE $BDET_N8

online n8-hmoe64-fm-blk              $M_HMOE --schedule blocked     --method fastmem
online n8-hmoe64-con-a000-lr1e4-blk  $M_HMOE --schedule blocked     $CON_BASE --consolidate-steps 8  --distill-alpha 0.00 --anchor-seqs 2 --anchor-weight 2.0 --lr 1e-4
online n8-hmoe64-con-a050-lr2e4-blk  $M_HMOE --schedule blocked     $CON_BASE --consolidate-steps 12 --distill-alpha 0.50 --anchor-seqs 2 --anchor-weight 2.0 --lr 2e-4
online n8-hmoe64-con-a100-lr1e4-blk  $M_HMOE --schedule blocked     $CON_BASE --consolidate-steps 12 --distill-alpha 1.00 --anchor-seqs 2 --anchor-weight 4.0 --lr 1e-4

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
