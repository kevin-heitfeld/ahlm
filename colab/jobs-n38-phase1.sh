#!/bin/sh
# N38 — Template-Stripped Universal Keyers (`d_hid=512`), Mixed-Format Compositional SFT & Bidirectional Bridge Consolidation (`339.1M`)
#
# Motivation:
#   1. N35b diagnosed QA-template subspace compression (`cal_thresh 0.731/0.852`) when training mixed
#      prose+QA keyers with literal `Title:/Question:/Answer:` wrapper markers still present. N38 adds
#      `--keyer-strip-templates` (auto-encoded in `keyer.bin` and applied symmetrically in `recall`)
#      with `d_hid=512` to test ONE universal keyer across SQuAD `512w`, mutable QA `256w`, HotpotQA, and Ripple-3.
#   2. N37 showed `--bridge-consolidate` jumped pure parametric `slow (M=0)` HotpotQA EM `+5.72 pp`
#      (`15.63% -> 21.35%`) using only forward title links (`212` links). N38 adds reverse structural
#      title bridging (`queryReverseBridge`) to also capture asymmetric Wikipedia links (`Actor <- Film`).
#   3. N36's HotpotQA-only SFT shifted base EnWiki (`+0.0108` BPB) and dropped synthetic Ripple EM.
#      N38 tests `--mode sft_mix` (`35%` EnWiki + `20%` SQuAD + `35%` HotpotQA + `10%` disjoint 3-hop chains)
#      to preserve EnWiki/SQuAD while pushing 2-hop HotpotQA and 3-hop Ripple-3 to new records.
#
# 7 runs (~1.3–1.6 h total on Colab L4, auto-resumes via Drive `summary.json`):
#   1. `n38-keyer-univ-doc`          : Template-stripped universal doc-mean keyer (`d_hid=512`, ~3 min)
#   2. `n38-keyer-univ-mv`           : Template-stripped universal `K=6` MaxSim chunk keyer (`d_hid=512`, ~5 min)
#   3. `n38-n28-multihop-sft-mix`    : Mixed-format compositional SFT (`1,500` steps from `n31-n28-qa-sft`, ~10 min)
#   4. `n38-hotpot-sftmix-bidir`     : Real `192w` HotpotQA `val` (`sft-mix` + bidirectional bridge + `n38` vs `n35b` keyers)
#   5. `n38-ripple3-sftmix-bidir`    : 3-Hop Ripple-3 (`384` eps, `sft-mix` + bidirectional bridge + `n38` vs `n28` keyers)
#   6. `n38-qa-mutable-w256-univ`    : `256w` Paraphrased Mutable QA (A/B: universal `n38` vs `n28/n32` vs `n35b` keyers)
#   7. `n38-qa-squad-w512-univ`      : `512w` SQuAD `val` (`sft-mix` + universal `n38` `hop1` & `hop3-adapt` vs `n35b`)
#
# Copy ahlm-src.tar.gz and this file (as jobs.sh) to MyDrive/ahlm/.
X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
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
    echo "done $name $(date +%H:%M:%S): $(cat "runs/$name.log" | tr '\n' ' ')"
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

NEED_KEYER_DATA=0
if [ ! -f "$DRIVE_RUNS/n38-keyer-univ-doc/keyer.bin" ] || [ ! -f "$DRIVE_RUNS/n38-keyer-univ-mv/keyer.bin" ]; then
    NEED_KEYER_DATA=1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-keyer-train-3k/summary.json ]; then
    echo "building data/nt-keyer-train-3k (3,072 disjoint 4-domain prose worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train-3k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 22 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 768 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-qa-keyer-train/summary.json ]; then
    echo "building data/nt-qa-keyer-train (1,536 disjoint SQuAD train QA worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode keyer --out data/nt-qa-keyer-train \
        --qa-cache "$QA_CACHE" --worlds 1536 --docs-per-world 4 --data-seed 35 || exit 1
fi

if [ ! -f "$DRIVE_RUNS/n38-n28-multihop-sft-mix/best_params.bin" ] && [ ! -f data/nt-qa-multihop-sft-mix/summary.json ]; then
    echo "building data/nt-qa-multihop-sft-mix (35% EnWiki + 20% SQuAD + 35% HotpotQA + 10% 3-hop) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode sft_mix --out data/nt-qa-multihop-sft-mix \
        --hotpot-cache "$HOTPOT_CACHE" --qa-cache "$QA_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
        --enwiki-mix 0.35 --squad-mix 0.20 --chain3-mix 0.10 \
        --train-windows 10000 --val-pairs 128 --data-seed 38 || exit 1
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

if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    echo "building data/nt-qa-mutable-w256 (128 mutable + 128 stable paraphrased QA) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    echo "building data/nt-qa-eval-w512 (512 disjoint SQuAD validation worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi

M_SFT31=n31-n28-qa-sft
if ! fetch_meta "$M_SFT31"; then echo "FAIL: cached $M_SFT31 not found on Drive!"; exit 1; fi
if ! fetch_keyer n28-keyer-4dom-lohi; then echo "FAIL: cached n28-keyer-4dom-lohi not found on Drive!"; exit 1; fi
if ! fetch_keyer n32-keyer-mv-4dom; then echo "FAIL: cached n32-keyer-mv-4dom not found on Drive!"; exit 1; fi
fetch_keyer n35b-keyer-qa-4dom-lohi || fetch_keyer n35-keyer-qa-4dom-lohi || true
fetch_keyer n35b-keyer-mv-qa-4dom || fetch_keyer n35-keyer-mv-qa-4dom || true

KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin
KEYER_MV=runs/n32-keyer-mv-4dom/keyer.bin
KEYER_N35B_DOC=runs/n35b-keyer-qa-4dom-lohi/keyer.bin
[ ! -f "$KEYER_N35B_DOC" ] && KEYER_N35B_DOC=runs/n35-keyer-qa-4dom-lohi/keyer.bin
[ ! -f "$KEYER_N35B_DOC" ] && KEYER_N35B_DOC=$KEYER_N28
KEYER_N35B_MV=runs/n35b-keyer-mv-qa-4dom/keyer.bin
[ ! -f "$KEYER_N35B_MV" ] && KEYER_N35B_MV=runs/n35-keyer-mv-qa-4dom/keyer.bin
[ ! -f "$KEYER_N35B_MV" ] && KEYER_N35B_MV=$KEYER_MV

# ==============================================================================
# Part A: Train Template-Stripped Universal Keyers (`d_hid = 512`)
# ==============================================================================
run_keyer_train n38-keyer-univ-doc "$M_SFT31" \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi \
    --keyer-strip-templates --steps 1500 --batch 128 --lr 1.0e-3 --wd 2.0e-2 \
    --keyer-hid 512 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

run_keyer_train n38-keyer-univ-mv "$M_SFT31" \
    --data data/nt-keyer-train-3k,data/nt-qa-keyer-train --schedule blocked --embed-mode lo_hi --keyer-chunks 6 \
    --keyer-strip-templates --steps 1200 --batch 64 --lr 1.0e-3 --wd 2.0e-2 \
    --keyer-hid 512 --keyer-out 128 --keyer-dropout 0.15 --keyer-tau 0.07 --target-fp 0.03

KEYER_N38_DOC=runs/n38-keyer-univ-doc/keyer.bin
KEYER_N38_MV=runs/n38-keyer-univ-mv/keyer.bin

# ==============================================================================
# Part B: Mixed-Format Compositional SFT (`35% EnWiki + 20% SQuAD + 35% HotpotQA + 10% 3-Hop`)
# ==============================================================================
M_SFT38=n38-n28-multihop-sft-mix
if [ -f "$DRIVE_RUNS/$M_SFT38/best_params.bin" ]; then
    fetch_meta "$M_SFT38"
    echo "skip $M_SFT38 (cached on Drive)"
elif begin "$M_SFT38"; then
    if ! $X train --data data/nt-qa-multihop-sft-mix --run "$M_SFT38" --init-from "runs/$M_SFT31/best_params.bin" \
        --arch bdet --d-model 512 --heads 8 --d-ff 2048 --enc-layers 2 --main-layers 7 --dec-layers 2 \
        --window 31 --n-max 16 --target-ratio 4 --ratio-weight 0.03 \
        --mem-heads 248 --mem-dk 32 --mem-dv 16 --mem-topk 2 --mem-int8 --mem-soft-norm --mem-layer 1 --mem-bal 0.002 --mem-write-l1 0.002 --mem-reset 2 \
        --moe-experts 256 --moe-topk 2 --moe-dff 192 --moe-topic-ema 0.02 --moe-bal 0.01 \
        --batch 4 --grad-accum 2 --steps 1500 --warmup 100 --lr 6.0e-5 --wd 0.05 --clip 1.0 \
        --eval-every 300 --log-every 100 --ckpt-every 0 --fp16 --seed 38 > "runs/$M_SFT38.log" 2>&1; then
        fail "$M_SFT38"
    else
        save "$M_SFT38"
        echo "done $M_SFT38 $(date +%H:%M:%S): $(tail -6 "runs/$M_SFT38.log" | tr '\n' ' ')"
    fi
fi

# ==============================================================================
# Shared N38 Online Consolidation Presets
# ==============================================================================
C_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5 --bridge-consolidate"
C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 3 --consolidate-scope main-moe --replay-seqs 8 --replay-len 192 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
EPI_512="--epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"
EPI_256="--epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Run 4: Real 192w HotpotQA `val` — `sft-mix` + Bidirectional Bridge + Universal Keyer A/B
# ==============================================================================
if begin n38-hotpot-sftmix-bidir; then
    if fetch_meta "$M_SFT38" && $X online --run "$M_SFT38" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n38-hotpot-sftmix-bidir --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $REM50 $STIFF_Q $ADDON_N34 $EPI_512 > runs/n38-hotpot-sftmix-bidir.log 2>&1; then
        python3 scripts/eval_qa.py runs/n38-hotpot-sftmix-bidir data/nt-qa-multihop-hotpot --json runs/n38-hotpot-sftmix-bidir/qa_summary.json >> runs/n38-hotpot-sftmix-bidir.log 2>&1 || true
        $X recall --run n38-hotpot-sftmix-bidir --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_hop3_adapt_n38 >> runs/n38-hotpot-sftmix-bidir.log 2>&1 && \
        $X recall --run n38-hotpot-sftmix-bidir --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N35B_DOC" --epi-mv-keyer "$KEYER_N35B_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --out recall_hop3_adapt_n35b >> runs/n38-hotpot-sftmix-bidir.log 2>&1 && \
        $X recall --run n38-hotpot-sftmix-bidir --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key tag --epi-delta-alpha 0.25 --epi-hops 2 \
            --out recall_hop2_tag >> runs/n38-hotpot-sftmix-bidir.log 2>&1 || fail n38-hotpot-sftmix-bidir
        rm -f runs/n38-hotpot-sftmix-bidir/params_final.bin runs/n38-hotpot-sftmix-bidir/m_final.bin runs/n38-hotpot-sftmix-bidir/addon_final.bin
        save n38-hotpot-sftmix-bidir
        echo "done n38-hotpot-sftmix-bidir $(date +%H:%M:%S)"
    else
        fail n38-hotpot-sftmix-bidir
    fi
fi

# ==============================================================================
# Run 5: 3-Hop Ripple-3 (`384` eps) — `sft-mix` + Bidirectional Bridge + Universal Keyer A/B
# ==============================================================================
if begin n38-ripple3-sftmix-bidir; then
    if fetch_meta "$M_SFT38" && $X online --run "$M_SFT38" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n38-ripple3-sftmix-bidir --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $REM50 $STIFF_Q $EPI_512 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n38-ripple3-sftmix-bidir.log 2>&1; then
        python3 scripts/eval_qa.py runs/n38-ripple3-sftmix-bidir data/nt-qa-multihop-ripple3 --json runs/n38-ripple3-sftmix-bidir/qa_summary.json >> runs/n38-ripple3-sftmix-bidir.log 2>&1 || true
        $X recall --run n38-ripple3-sftmix-bidir --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_hop3_adapt_n38 >> runs/n38-ripple3-sftmix-bidir.log 2>&1 && \
        $X recall --run n38-ripple3-sftmix-bidir --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key tag --epi-delta-alpha 0.25 --epi-hops 3 \
            --out recall_hop3_tag >> runs/n38-ripple3-sftmix-bidir.log 2>&1 || fail n38-ripple3-sftmix-bidir
        rm -f runs/n38-ripple3-sftmix-bidir/params_final.bin runs/n38-ripple3-sftmix-bidir/m_final.bin runs/n38-ripple3-sftmix-bidir/addon_final.bin
        save n38-ripple3-sftmix-bidir
        echo "done n38-ripple3-sftmix-bidir $(date +%H:%M:%S)"
    else
        fail n38-ripple3-sftmix-bidir
    fi
fi

# ==============================================================================
# Run 6: `256w` Paraphrased Mutable QA — Universal Template-Stripped Keyer (`n38`) vs `n28/n32` vs `n35b`
# ==============================================================================
if begin n38-qa-mutable-w256-univ; then
    if fetch_meta "$M_SFT31" && $X online --run "$M_SFT31" --params best_params.bin --data data/nt-qa-mutable-w256 --out n38-qa-mutable-w256-univ --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $REM50 $STIFF_Q $EPI_256 \
        --revision-unstiff 0.75 --revision-unlearn 2.0 > runs/n38-qa-mutable-w256-univ.log 2>&1; then
        python3 scripts/eval_qa.py runs/n38-qa-mutable-w256-univ data/nt-qa-mutable-w256 --json runs/n38-qa-mutable-w256-univ/qa_summary.json >> runs/n38-qa-mutable-w256-univ.log 2>&1 || true
        $X recall --run n38-qa-mutable-w256-univ --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_z_n38_zad45 >> runs/n38-qa-mutable-w256-univ.log 2>&1 && \
        $X recall --run n38-qa-mutable-w256-univ --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N28" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree \
            --out recall_z_n28_zad45 >> runs/n38-qa-mutable-w256-univ.log 2>&1 && \
        $X recall --run n38-qa-mutable-w256-univ --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N35B_DOC" --epi-mv-keyer "$KEYER_N35B_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree \
            --out recall_z_n35b_zad45 >> runs/n38-qa-mutable-w256-univ.log 2>&1 || fail n38-qa-mutable-w256-univ
        rm -f runs/n38-qa-mutable-w256-univ/params_final.bin runs/n38-qa-mutable-w256-univ/m_final.bin runs/n38-qa-mutable-w256-univ/addon_final.bin
        save n38-qa-mutable-w256-univ
        echo "done n38-qa-mutable-w256-univ $(date +%H:%M:%S)"
    else
        fail n38-qa-mutable-w256-univ
    fi
fi

# ==============================================================================
# Run 7: `512w` SQuAD `val` — `sft-mix` + Universal Keyer (`n38` `hop1` & `hop3-adapt`) vs `n35b`
# ==============================================================================
if begin n38-qa-squad-w512-univ; then
    if fetch_meta "$M_SFT38" && $X online --run "$M_SFT38" --params best_params.bin --data data/nt-qa-eval-w512 --out n38-qa-squad-w512-univ --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $REM50 $STIFF_Q $ADDON_N34 $EPI_256 > runs/n38-qa-squad-w512-univ.log 2>&1; then
        python3 scripts/eval_qa.py runs/n38-qa-squad-w512-univ data/nt-qa-eval-w512 --json runs/n38-qa-squad-w512-univ/qa_summary.json >> runs/n38-qa-squad-w512-univ.log 2>&1 || true
        $X recall --run n38-qa-squad-w512-univ --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 1 --epi-task-b-tagfree \
            --eval-data data/nt-enwiki-n17 --out recall_hop1_n38 >> runs/n38-qa-squad-w512-univ.log 2>&1 && \
        $X recall --run n38-qa-squad-w512-univ --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N38_DOC" --epi-mv-keyer "$KEYER_N38_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --out recall_hop3_adapt_n38 >> runs/n38-qa-squad-w512-univ.log 2>&1 && \
        $X recall --run n38-qa-squad-w512-univ --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_N35B_DOC" --epi-mv-keyer "$KEYER_N35B_MV" \
            --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-hops 1 --epi-task-b-tagfree \
            --out recall_hop1_n35b >> runs/n38-qa-squad-w512-univ.log 2>&1 || fail n38-qa-squad-w512-univ
        rm -f runs/n38-qa-squad-w512-univ/params_final.bin runs/n38-qa-squad-w512-univ/m_final.bin runs/n38-qa-squad-w512-univ/addon_final.bin
        save n38-qa-squad-w512-univ
        echo "done n38-qa-squad-w512-univ $(date +%H:%M:%S)"
    else
        fail n38-qa-squad-w512-univ
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
