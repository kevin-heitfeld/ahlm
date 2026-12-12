#!/bin/sh
# N7 Phase 1 — High-Capacity B-det (2/6/2, d=384, ~18.2M) + Surgical Slow-Weight Consolidation
# Flat architecture dropped from active matrix; all runs use hierarchical B-det with early
# FastMem (`--mem-layer 1`, leaving 5 full `main_hi` layers + 2 `dec` layers = ~12.4M params
# strictly above FastMem so lower layers & routing stay 100% frozen during consolidation).
#
# Tests:
#   Part A (`nt-wiki`, unmodified WikiText-103):
#     1. Stronger natural-text FastMem teacher (`wl1 = 0.005` vs N6's `0.020`) + `d=384 2/6/2`
#     2. `B1` slow-weight ceiling on real English (`lr=3e-5`) + low-LR `B0` control (`lr=2e-5`)
#     3. Surgical consolidation: `main-ffn` & `upper-ffn`, pure soft KL (`alpha=0`), `--kl-thresh 0.02`,
#        `θ_0` functional anchors, live-doc `cur` mode, and compact 48-byte title cue replay (`--cue-bytes 48`).
#   Part B (`ws-doclex-s0`, rho=0, 64 disjoint worlds):
#     4. `B1` slow-weight ceiling check on `18.2M` `B-det 2/6/2` (vs N5's `0.145` ceiling on `3.3M` Flat)
#     5. Surgical pure-KL FFN-only consolidation (`gen`, `gen-cur`, `cur`) with zero attention/routing drift.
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
# Step 0: Ensure `data/nt-wiki` (WikiText-103) and `data/ws-doclex-s0` exist
# ==============================================================================
if [ ! -f data/nt-wiki/summary.json ]; then
    echo "building data/nt-wiki from WikiText-103 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --out data/nt-wiki --cache-dir "$WT_CACHE" --data-seed 1 --train-windows 98304 --val-pairs 128 --schedules blocked,interleaved,spaced || exit 1
fi
if [ ! -f data/ws-doclex-s0/summary.json ]; then
    echo "ERROR: data/ws-doclex-s0 missing (expected data-ws-doclex-s0.tar.gz in $DRIVE_ROOT)"
    exit 1
fi

BDET384="--arch bdet --d-model 384 --heads 6 --d-ff 1536 --enc-layers 2 --main-layers 6 --dec-layers 2 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 --batch 4 --lr 6e-4 --warmup 400 --eval-every 1000 --fp16 --mem-layer 1 --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256"

# ==============================================================================
# Part A: Natural English (`nt-wiki`, WikiText-103) — Stronger Teacher + Surgical Consolidation
# ==============================================================================
M_WIKI=n7-bdet384-wiki
run_meta $M_WIKI --data data/nt-wiki $BDET384 --steps 48000 --seed 1 --mem-write-l1 0.005

# 0-FLOP FastMem check (blocked & interleaved)
online n7-wiki-fm-blk           $M_WIKI --schedule blocked     --method fastmem
online n7-wiki-fm-int           $M_WIKI --schedule interleaved --method fastmem

# Slow-weight B1 ceiling & low-LR B0 control on natural English
online n7-wiki-b1-ceil-int      $M_WIKI --schedule interleaved --method replay --replay-docs 544 --replay-batch 3 --lr 3e-5 --steps-per-doc 2
online n7-wiki-b0-lr2e5-blk     $M_WIKI --schedule blocked     --method ogd    --train-context mixed --lr 2e-5 --steps-per-doc 4

# Surgical pure-KL (alpha=0) FFN-only consolidation (pure soft KL vs kl-thresh=0.01 + θ_0 anchors)
WIKI_ANC="--distill-alpha 0.0 --anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --release-mode none"
online n7-wiki-con-mffn-cur-blk $M_WIKI --schedule blocked --method consolidate --replay-mode cur     --consolidate-scope main-ffn  --consolidate-every 1 --consolidate-steps 4 --replay-len 256 --lr 3e-5 --kl-thresh 0.0  $WIKI_ANC
online n7-wiki-con-uffn-cur-blk $M_WIKI --schedule blocked --method consolidate --replay-mode cur     --consolidate-scope upper-ffn --consolidate-every 1 --consolidate-steps 4 --replay-len 256 --lr 3e-5 --kl-thresh 0.01 $WIKI_ANC
online n7-wiki-con-mffn-cue-blk $M_WIKI --schedule blocked --method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope main-ffn  --consolidate-every 4 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 192 --lr 3e-5 --kl-thresh 0.0  $WIKI_ANC
online n7-wiki-con-uffn-cue-blk $M_WIKI --schedule blocked --method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope upper-ffn --consolidate-every 4 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 192 --lr 5e-5 --kl-thresh 0.01 $WIKI_ANC

# ==============================================================================
# Part B: Synthetic WorldStream (`ws-doclex-s0`, rho=0) — B1 Capacity Ceiling & Gate G7 Check
# ==============================================================================
M_S0=n7-bdet384-s0
run_meta $M_S0 --data data/ws-doclex-s0 $BDET384 --steps 36000 --seed 1 --mem-write-l1 0.020

online n7-s0-fm-blk              $M_S0 --schedule blocked     --method fastmem
online n7-s0-b1-ceil-int         $M_S0 --schedule interleaved --method replay --replay-docs 544 --replay-batch 3 --lr 2e-4 --steps-per-doc 4

S0_ANC="--distill-alpha 0.0 --anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --replay-no-sep --release-mode none"
online n7-s0-con-mffn-gen-blk    $M_S0 --schedule blocked --method consolidate --replay-mode gen     --consolidate-scope main-ffn  --consolidate-every 4 --consolidate-steps 16 --replay-seqs 12 --replay-recent 3 --replay-len 192 --lr 1e-4 --kl-thresh 0.0  $S0_ANC
online n7-s0-con-uffn-gencur-blk $M_S0 --schedule blocked --method consolidate --replay-mode gen-cur --cur-per-step --consolidate-scope upper-ffn --consolidate-every 2 --consolidate-steps 8  --replay-seqs 8  --replay-recent 2 --replay-len 192 --lr 1e-4 --kl-thresh 0.02 $S0_ANC
online n7-s0-con-uffn-cur-blk    $M_S0 --schedule blocked --method consolidate --replay-mode cur     --consolidate-scope upper-ffn --consolidate-every 1 --consolidate-steps 4  --replay-len 256 --lr 1e-4 --kl-thresh 0.0  --distill-alpha 0.0 --anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --release-mode none

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
