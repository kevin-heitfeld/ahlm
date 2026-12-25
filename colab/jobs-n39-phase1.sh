#!/bin/sh
# N39 — Elastic-Anchored Scaled Multi-Task SFT (`sft-mix3k`) & Z-Verified Semantic Bridge Consolidation (`339.1M`)
#
# Motivation:
#   1. N38's template-stripped universal keyers (`n38-keyer-univ-*`, `d_hid=512`) cured subspace compression
#      (`cal_thresh 0.659/0.656`), set all-time `256w` mutable QA records (`94.5%` prec, `81.6%` xpara, `34.62%` EM),
#      and boosted HotpotQA retrieval (`79.7%` joint_all).
#   2. N38's `1,500`-step `sft-mix` surged 3-Hop Ripple-3 `+15-16 pp` (`52.26%` EM), but diluting HotpotQA to `35%`
#      (`~525` steps vs `1,200` in N36) and decaying weights toward `0` at `lr=6e-5` softened HotpotQA (`43.75% -> 39.06%`),
#      SQuAD `512w` (`1.3283 -> 1.3622`), and base EnWiki (`1.1591 -> 1.1722`).
#   3. N39 fixes BOTH with:
#      (a) Elastic-anchored `3,000`-step multi-task SFT (`--lr 3e-5 --wd 0.0 --init-anchor-wd 0.05 --init-anchor-clip 0.01`,
#          `45%` HotpotQA = `1,350` steps + `25%` EnWiki + `20%` SQuAD + `10%` disjoint 3-hop = `300` steps)
#      (b) Tier-3 Z-Verified Semantic Bridge Consolidation (`--bridge-consolidate --bridge-semantic` using frozen-θ_0
#          `n38` universal keyers + hardened `len >= 8` reverse title bridging) to capture comparison & implicit links.
#
# 5 runs (~1.2–1.4 h total on Colab L4, auto-resumes via Drive `summary.json`):
#   1. `n39-n28-multihop-sft-mix3k`     : Elastic-anchored 4-task SFT (`3,000` steps @ `lr=3e-5`, ~21 min)
#   2. `n39-hotpot-sft36-sembridge`     : Controlled ablation on N36 `sft36` isolating `--bridge-semantic` vs N37 (~10 min)
#   3. `n39-hotpot-sftmix3k-sembridge`  : Full N39 (`sft-mix3k` + `--bridge-semantic` + universal `n38` keyers, ~11 min)
#   4. `n39-ripple3-sftmix3k-sembridge` : 3-Hop Ripple-3 (`384` eps, `sft-mix3k` + `--bridge-semantic` + `n38`, ~11 min)
#   5. `n39-qa-squad-w512-sftmix3k`     : `512w` SQuAD `val` (`sft-mix3k` + `n38` `hop1`/`hop3-adapt` vs `n35b`, ~18 min)
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
HOTPOT_CACHE=/content/cache_hotpot
QA_CACHE=/content/cache_qa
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

# ==============================================================================
# Step 0: Datasets & Cached Artifacts
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    echo "building data/nt-enwiki-n17 $(date +%H:%M:%S)"
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
fi

if [ ! -f "$DRIVE_RUNS/n39-n28-multihop-sft-mix3k/best_params.bin" ] && [ ! -f data/nt-qa-multihop-sft-mix3k/summary.json ]; then
    echo "building data/nt-qa-multihop-sft-mix3k (25% EnWiki + 20% SQuAD + 45% HotpotQA + 10% 3-hop, 16k windows) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode sft_mix --out data/nt-qa-multihop-sft-mix3k \
        --hotpot-cache "$HOTPOT_CACHE" --qa-cache "$QA_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
        --enwiki-mix 0.25 --squad-mix 0.20 --chain3-mix 0.10 \
        --train-windows 16000 --val-pairs 128 --data-seed 39 || exit 1
fi

if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    echo "building data/nt-qa-multihop-hotpot (192 HotpotQA val worlds = 384 articles) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode hotpot --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-ripple3/summary.json ]; then
    echo "building data/nt-qa-multihop-ripple3 (3-hop ripple: 384 episodes) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-qa-multihop-ripple3 \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    echo "building data/nt-qa-eval-w512 (512 disjoint SQuAD validation worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

M_SFT31=n31-n28-qa-sft
M_SFT36=n36-n28-multihop-sft
if ! fetch_meta "$M_SFT31"; then echo "FAIL: cached $M_SFT31 not found on Drive!"; exit 1; fi
if ! fetch_meta "$M_SFT36"; then echo "FAIL: cached $M_SFT36 not found on Drive!"; exit 1; fi
if ! fetch_keyer n38-keyer-univ-doc; then echo "FAIL: cached n38-keyer-univ-doc not found on Drive!"; exit 1; fi
if ! fetch_keyer n38-keyer-univ-mv; then echo "FAIL: cached n38-keyer-univ-mv not found on Drive!"; exit 1; fi
fetch_keyer n35b-keyer-qa-4dom-lohi || fetch_keyer n35-keyer-qa-4dom-lohi || true
fetch_keyer n35b-keyer-mv-qa-4dom || fetch_keyer n35-keyer-mv-qa-4dom || true

KEYER_N38_DOC=runs/n38-keyer-univ-doc/keyer.bin
KEYER_N38_MV=runs/n38-keyer-univ-mv/keyer.bin
KEYER_N35B_DOC=runs/n35b-keyer-qa-4dom-lohi/keyer.bin
[ ! -f "$KEYER_N35B_DOC" ] && KEYER_N35B_DOC=runs/n35-keyer-qa-4dom-lohi/keyer.bin
[ ! -f "$KEYER_N35B_DOC" ] && KEYER_N35B_DOC=$KEYER_N38_DOC
KEYER_N35B_MV=runs/n35b-keyer-mv-qa-4dom/keyer.bin
[ ! -f "$KEYER_N35B_MV" ] && KEYER_N35B_MV=runs/n35-keyer-mv-qa-4dom/keyer.bin
[ ! -f "$KEYER_N35B_MV" ] && KEYER_N35B_MV=$KEYER_N38_MV

# ==============================================================================
# Run 1: Elastic-Anchored Scaled 4-Task Compositional SFT (`3,000` steps @ `lr=3e-5`)
# ==============================================================================
M_SFT39=n39-n28-multihop-sft-mix3k
if [ -f "$DRIVE_RUNS/$M_SFT39/best_params.bin" ]; then
    fetch_meta "$M_SFT39"
    echo "skip $M_SFT39 (cached on Drive)"
elif begin "$M_SFT39"; then
    if ! $X train --data data/nt-qa-multihop-sft-mix3k --run "$M_SFT39" --init-from "runs/$M_SFT31/best_params.bin" \
        --init-anchor-wd 0.05 --init-anchor-clip 0.01 \
        --arch bdet --d-model 512 --heads 8 --d-ff 2048 --enc-layers 2 --main-layers 7 --dec-layers 2 \
        --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
        --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-layer 1 --mem-bal 0.002 --mem-write-l1 0.002 --mem-reset 2 \
        --moe-experts 256 --moe-topk 2 --moe-dff 192 --moe-topic-ema 0.02 --moe-bal 0.01 \
        --batch 4 --grad-accum 2 --steps 3000 --warmup 150 --lr 3.0e-5 --wd 0.0 --clip 1.0 \
        --eval-every 500 --log-every 100 --ckpt-every 0 --fp16 --seed 39 > "runs/$M_SFT39.log" 2>&1; then
        fail "$M_SFT39"
    else
        save "$M_SFT39"
        echo "done $M_SFT39 $(date +%H:%M:%S): $(tail -6 "runs/$M_SFT39.log" | tr '\n' ' ')"
    fi
fi

# ==============================================================================
# Shared N39 Online Consolidation Presets
# ==============================================================================
C_SEM_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_N38_DOC --epi-mv-keyer $KEYER_N38_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
EPI_512="--epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"
EPI_256="--epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Run 2: Controlled Ablation — N36 `sft36` + N39 Semantic Bridge Consolidation on HotpotQA `192w`
# ==============================================================================
if begin n39-hotpot-sft36-sembridge; then
    if fetch_meta "$M_SFT36" && $X online --run "$M_SFT36" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n39-hotpot-sft36-sembridge --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SEM_BRIDGE $REM50 $STIFF_Q $ADDON_N34 $EPI_512 > runs/n39-hotpot-sft36-sembridge.log 2>&1; then
        python3 scripts/eval_qa.py runs/n39-hotpot-sft36-sembridge data/nt-qa-multihop-hotpot --json runs/n39-hotpot-sft36-sembridge/qa_summary.json >> runs/n39-hotpot-sft36-sembridge.log 2>&1 || true
        $X recall --run n39-hotpot-sft36-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_hop3_adapt_n38 >> runs/n39-hotpot-sft36-sembridge.log 2>&1 && \
        $X recall --run n39-hotpot-sft36-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N35B_DOC" --epi-mv-keyer "$KEYER_N35B_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --out recall_hop3_adapt_n35b >> runs/n39-hotpot-sft36-sembridge.log 2>&1 && \
        $X recall --run n39-hotpot-sft36-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key tag --epi-delta-alpha 0.25 --epi-hops 2 \
            --out recall_hop2_tag >> runs/n39-hotpot-sft36-sembridge.log 2>&1 || fail n39-hotpot-sft36-sembridge
        rm -f runs/n39-hotpot-sft36-sembridge/params_final.bin runs/n39-hotpot-sft36-sembridge/m_final.bin runs/n39-hotpot-sft36-sembridge/addon_final.bin
        save n39-hotpot-sft36-sembridge
        echo "done n39-hotpot-sft36-sembridge $(date +%H:%M:%S)"
    else
        fail n39-hotpot-sft36-sembridge
    fi
fi

# ==============================================================================
# Run 3: Full N39 — `sft-mix3k` + Semantic Bridge Consolidation on HotpotQA `192w`
# ==============================================================================
if begin n39-hotpot-sftmix3k-sembridge; then
    if fetch_meta "$M_SFT39" && $X online --run "$M_SFT39" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n39-hotpot-sftmix3k-sembridge --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SEM_BRIDGE $REM50 $STIFF_Q $ADDON_N34 $EPI_512 > runs/n39-hotpot-sftmix3k-sembridge.log 2>&1; then
        python3 scripts/eval_qa.py runs/n39-hotpot-sftmix3k-sembridge data/nt-qa-multihop-hotpot --json runs/n39-hotpot-sftmix3k-sembridge/qa_summary.json >> runs/n39-hotpot-sftmix3k-sembridge.log 2>&1 || true
        $X recall --run n39-hotpot-sftmix3k-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_hop3_adapt_n38 >> runs/n39-hotpot-sftmix3k-sembridge.log 2>&1 && \
        $X recall --run n39-hotpot-sftmix3k-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N35B_DOC" --epi-mv-keyer "$KEYER_N35B_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --out recall_hop3_adapt_n35b >> runs/n39-hotpot-sftmix3k-sembridge.log 2>&1 && \
        $X recall --run n39-hotpot-sftmix3k-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key tag --epi-delta-alpha 0.25 --epi-hops 2 \
            --out recall_hop2_tag >> runs/n39-hotpot-sftmix3k-sembridge.log 2>&1 || fail n39-hotpot-sftmix3k-sembridge
        rm -f runs/n39-hotpot-sftmix3k-sembridge/params_final.bin runs/n39-hotpot-sftmix3k-sembridge/m_final.bin runs/n39-hotpot-sftmix3k-sembridge/addon_final.bin
        save n39-hotpot-sftmix3k-sembridge
        echo "done n39-hotpot-sftmix3k-sembridge $(date +%H:%M:%S)"
    else
        fail n39-hotpot-sftmix3k-sembridge
    fi
fi

# ==============================================================================
# Run 4: 3-Hop Ripple-3 (`384` eps) — `sft-mix3k` + Semantic Bridge + Universal Keyer
# ==============================================================================
if begin n39-ripple3-sftmix3k-sembridge; then
    if fetch_meta "$M_SFT39" && $X online --run "$M_SFT39" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n39-ripple3-sftmix3k-sembridge --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_SEM_BRIDGE $REM50 $STIFF_Q $EPI_512 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n39-ripple3-sftmix3k-sembridge.log 2>&1; then
        python3 scripts/eval_qa.py runs/n39-ripple3-sftmix3k-sembridge data/nt-qa-multihop-ripple3 --json runs/n39-ripple3-sftmix3k-sembridge/qa_summary.json >> runs/n39-ripple3-sftmix3k-sembridge.log 2>&1 || true
        $X recall --run n39-ripple3-sftmix3k-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_hop3_adapt_n38 >> runs/n39-ripple3-sftmix3k-sembridge.log 2>&1 && \
        $X recall --run n39-ripple3-sftmix3k-sembridge --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key tag --epi-delta-alpha 0.25 --epi-hops 3 \
            --out recall_hop3_tag >> runs/n39-ripple3-sftmix3k-sembridge.log 2>&1 || fail n39-ripple3-sftmix3k-sembridge
        rm -f runs/n39-ripple3-sftmix3k-sembridge/params_final.bin runs/n39-ripple3-sftmix3k-sembridge/m_final.bin runs/n39-ripple3-sftmix3k-sembridge/addon_final.bin
        save n39-ripple3-sftmix3k-sembridge
        echo "done n39-ripple3-sftmix3k-sembridge $(date +%H:%M:%S)"
    else
        fail n39-ripple3-sftmix3k-sembridge
    fi
fi

# ==============================================================================
# Run 5: `512w` SQuAD `val` — `sft-mix3k` + Universal Keyer (`hop1` & `hop3-adapt`) vs `n35b`
# ==============================================================================
if begin n39-qa-squad-w512-sftmix3k; then
    if fetch_meta "$M_SFT39" && $X online --run "$M_SFT39" --params best_params.bin --data data/nt-qa-eval-w512 --out n39-qa-squad-w512-sftmix3k --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $REM50 $STIFF_Q $ADDON_N34 $EPI_256 > runs/n39-qa-squad-w512-sftmix3k.log 2>&1; then
        python3 scripts/eval_qa.py runs/n39-qa-squad-w512-sftmix3k data/nt-qa-eval-w512 --json runs/n39-qa-squad-w512-sftmix3k/qa_summary.json >> runs/n39-qa-squad-w512-sftmix3k.log 2>&1 || true
        $X recall --run n39-qa-squad-w512-sftmix3k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 1 --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_hop1_n38 >> runs/n39-qa-squad-w512-sftmix3k.log 2>&1 && \
        $X recall --run n39-qa-squad-w512-sftmix3k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --out recall_hop3_adapt_n38 >> runs/n39-qa-squad-w512-sftmix3k.log 2>&1 && \
        $X recall --run n39-qa-squad-w512-sftmix3k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N35B_DOC" --epi-mv-keyer "$KEYER_N35B_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 1 --epi-task-b-tagfree \
            --out recall_hop1_n35b >> runs/n39-qa-squad-w512-sftmix3k.log 2>&1 || fail n39-qa-squad-w512-sftmix3k
        rm -f runs/n39-qa-squad-w512-sftmix3k/params_final.bin runs/n39-qa-squad-w512-sftmix3k/m_final.bin runs/n39-qa-squad-w512-sftmix3k/addon_final.bin
        save n39-qa-squad-w512-sftmix3k
        echo "done n39-qa-squad-w512-sftmix3k $(date +%H:%M:%S)"
    else
        fail n39-qa-squad-w512-sftmix3k
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
