#!/bin/sh
# N7 Phase 2 — Sparse Routed Residual Slow FFN Experts (`SlowMoE`) + Stronger-Anchor Dense Verification
# All runs use hierarchical B-det (`2/6/2`, `d=384`); Flat remains dropped from the active matrix.
#
# Part A (0 retraining, runs on existing `n7-bdet384-wiki`):
#   Tests stronger θ_0 anchoring (`anchor-seqs 2, anchor-weight 2..4`) and mild `--kl-thresh 0.002`
#   on Phase 1's winning `main-ffn + 48B cue + pure soft KL` setup to push `+0.003` drift -> 0.
#
# Part B (`nt-wiki`, WikiText-103 — `B-det 2/6/2 d=384 + FastMem 128K (wl1=0.010) + SlowMoE 32x2x192`):
#   32 routed FFN experts (top-2, d_exp=192) across all 5 `main_hi` layers (~23.6M sparse params on top
#   of the 18.3M shared dense backbone). During `--consolidate-scope main-moe`, 100% of the shared dense
#   model (including shared FFNs, attention, FastMem, dec) AND the MoE routers stay frozen; only the 2
#   routed experts active per chunk update.
#
# Part C (`ws-doclex-s0`, rho=0 — fixed `--mem-layer 2` + 4 `main_hi` SlowMoE layers):
#   Checks Gate G7 pure-gen and gen-cur consolidation into sparse SlowMoE experts on 64 disjoint worlds.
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

# ==============================================================================
# Part A: Stronger-Anchor Verification on Existing `n7-bdet384-wiki` (Dense main-ffn)
# ==============================================================================
M_WIKI_DENSE=n7-bdet384-wiki
CUE_BASE="--method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope main-ffn --consolidate-every 4 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 192 --distill-alpha 0.0 --anchor-wd 0.01 --release-mode none"
online n7p2-wiki-mffn-cue-a2w2-blk       $M_WIKI_DENSE --schedule blocked     $CUE_BASE --anchor-seqs 2 --anchor-weight 2.0 --kl-thresh 0.0   --lr 3e-5
online n7p2-wiki-mffn-cue-a2w4-lr6e5-blk $M_WIKI_DENSE --schedule blocked     $CUE_BASE --anchor-seqs 2 --anchor-weight 4.0 --kl-thresh 0.0   --lr 6e-5
online n7p2-wiki-mffn-cue-thr002-blk     $M_WIKI_DENSE --schedule blocked     $CUE_BASE --anchor-seqs 1 --anchor-weight 2.0 --kl-thresh 0.002 --lr 5e-5
online n7p2-wiki-mffn-cue-a2w2-int       $M_WIKI_DENSE --schedule interleaved $CUE_BASE --anchor-seqs 2 --anchor-weight 2.0 --kl-thresh 0.0   --lr 3e-5

# ==============================================================================
# Part B: Sparse Routed Slow FFN Experts (`SlowMoE`) on WikiText-103 (`nt-wiki`)
# ==============================================================================
BDET_MOE="--arch bdet --d-model 384 --heads 6 --d-ff 1536 --enc-layers 2 --main-layers 6 --dec-layers 2 --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 --batch 4 --lr 6e-4 --warmup 400 --eval-every 1000 --fp16 --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-wl1-warmup 0.25 --mem-bb -2.0 --mem-bal 0.002 --mem-bal-ema 0.01 --mem-reset-sched 2,4,8,16,64,256 --moe-experts 32 --moe-topk 2 --moe-dff 192 --moe-bal 0.01 --moe-bal-ema 0.01"

M_WIKI_MOE=n7p2-bdet384-moe32-wiki
run_meta $M_WIKI_MOE --data data/nt-wiki $BDET_MOE --mem-layer 1 --mem-write-l1 0.010 --steps 48000 --seed 1

online n7p2-moe-wiki-fm-blk              $M_WIKI_MOE --schedule blocked     --method fastmem
online n7p2-moe-wiki-fm-int              $M_WIKI_MOE --schedule interleaved --method fastmem
online n7p2-moe-wiki-b1-ceil-int         $M_WIKI_MOE --schedule interleaved --method replay --replay-docs 544 --replay-batch 3 --lr 3e-5 --steps-per-doc 2

MOE_CUE="--method consolidate --replay-mode gen-cur --cur-per-step --cue-bytes 48 --consolidate-scope main-moe --replay-seqs 8 --replay-recent 2 --replay-len 192 --distill-alpha 0.0 --kl-thresh 0.0 --anchor-wd 0.01 --release-mode none"
online n7p2-moe-wiki-con-lr3e5-blk       $M_WIKI_MOE --schedule blocked     $MOE_CUE --consolidate-every 4 --consolidate-steps 8 --anchor-seqs 1 --anchor-weight 1.0 --lr 3e-5
online n7p2-moe-wiki-con-lr1e4-blk       $M_WIKI_MOE --schedule blocked     $MOE_CUE --consolidate-every 4 --consolidate-steps 8 --anchor-seqs 1 --anchor-weight 1.0 --lr 1e-4
online n7p2-moe-wiki-con-a2w2-lr1e4-blk  $M_WIKI_MOE --schedule blocked     $MOE_CUE --consolidate-every 2 --consolidate-steps 8 --anchor-seqs 2 --anchor-weight 2.0 --lr 1e-4
online n7p2-moe-wiki-con-cur-lr1e4-blk   $M_WIKI_MOE --schedule blocked     --method consolidate --replay-mode cur --consolidate-scope main-moe --consolidate-every 1 --consolidate-steps 4 --replay-len 256 --distill-alpha 0.0 --kl-thresh 0.0 --anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --lr 1e-4 --release-mode none
online n7p2-moe-wiki-con-lr1e4-int       $M_WIKI_MOE --schedule interleaved $MOE_CUE --consolidate-every 4 --consolidate-steps 8 --anchor-seqs 1 --anchor-weight 1.0 --lr 1e-4
online n7p2-moe-wiki-con-lr1e4-spc       $M_WIKI_MOE --schedule spaced      $MOE_CUE --consolidate-every 4 --consolidate-steps 8 --anchor-seqs 1 --anchor-weight 1.0 --lr 1e-4

# ==============================================================================
# Part C: Sparse Routed Slow FFN Experts (`SlowMoE`) on `ws-doclex-s0` (fixed `--mem-layer 2`)
# ==============================================================================
M_S0_MOE=n7p2-bdet384-moe32-s0
run_meta $M_S0_MOE --data data/ws-doclex-s0 $BDET_MOE --mem-layer 2 --mem-write-l1 0.020 --steps 36000 --seed 1

online n7p2-moe-s0-fm-blk                $M_S0_MOE --schedule blocked --method fastmem
S0_MOE_ANC="--distill-alpha 0.0 --kl-thresh 0.0 --anchor-seqs 1 --anchor-weight 1.0 --anchor-wd 0.01 --replay-no-sep --release-mode none"
online n7p2-moe-s0-con-gen-blk           $M_S0_MOE --schedule blocked --method consolidate --replay-mode gen     --consolidate-scope main-moe --consolidate-every 4 --consolidate-steps 16 --replay-seqs 12 --replay-recent 3 --replay-len 192 --lr 3e-4 $S0_MOE_ANC
online n7p2-moe-s0-con-gencur-blk        $M_S0_MOE --schedule blocked --method consolidate --replay-mode gen-cur --cur-per-step --consolidate-scope main-moe --consolidate-every 2 --consolidate-steps 8 --replay-seqs 8 --replay-recent 2 --replay-len 192 --lr 3e-4 $S0_MOE_ANC

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
