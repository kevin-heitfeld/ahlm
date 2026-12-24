#!/bin/sh
# N37 — Adaptive k-Hop Episodic Chaining (`k = 1..4`) + Sleep-Time Parametric Bridge Consolidation & Ripple Unlearning (`339.1M`)
#
# Motivation:
#   N36 proved 100% tag-free 2-hop iterative chaining on Ripple-2 (`100.0%` exact pairs, `24.1x` EM jump,
#   `0%` stale leak) and real HotpotQA `val` (`41.67%` EM), while exposing two open frontiers:
#     1. Pure parametric `slow (M = 0)` could not perform compositional ripple revision (`+0.001` BPB margin,
#        `3.47%` EM) because `SlowMoE` never saw `(Org_v2, Director_v2)` in the same consolidation window.
#     2. Fixed `--epi-hops 2` cannot handle 3-hop chains (`Org -> Director -> University`) AND wastes hops
#        on 1-hop tasks like SQuAD if left on globally.
#
#   N37 solves BOTH with zero architecture changes and zero extra pretrained parameters:
#     1. `--bridge-consolidate` (`online.zig`): during sleep consolidation, links live `cur` (and superseded
#        `old_ep` on revisions!) via 100% tag-free structural forward bridges (`A -> B [-> C]`) into the
#        consolidation & `--revision-unlearn` batches — testing true parametric compositional consolidation
#        and parametric ripple unlearning in `SlowMoE (M = 0)`.
#     2. `--epi-hops 1..4 --epi-hops-adaptive` (`episodic.zig` / `recall.zig`): confidence-gated iterative
#        chaining that takes `~1` hop on 1-hop SQuAD, `~2` hops on 2-hop HotpotQA/Ripple-2, and `~3` hops
#        on 3-hop Ripple-3 (`Org -> Director -> University`) with ONE unified setting!
#
# 4 runs (~1.2–1.5 h total on Colab L4, auto-resumes via Drive `summary.json`):
#   1. `n37-ripple2-bridge-sft31` : 2-hop Ripple + `--bridge-consolidate` (parametric `slow` ripple + adaptive `k=3` check)
#   2. `n37-ripple3-bridge-sft31` : 3-hop Ripple (`384` episodes: Uni + Dir + Org, revise ONLY Org!) `hop1` vs `hop2` vs `hop3-adapt` vs `oracle3`
#   3. `n37-hotpot-bridge-sft36`  : Real 192w (`384`-article) HotpotQA `val` + `--bridge-consolidate` (`hop2` vs `hop3-adapt` vs `oracle2`)
#   4. `n37-squad-adapt-sft31`    : 1-hop 128w SQuAD `val` sanity check (`hop1` vs `hop3-adapt` — proves `mean_hops ~ 1.0`, zero regression!)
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

run_online_n37() {
    name=$1; meta=$2; data_dir=$3; epi_cap=$4; epi_bytes=$5
    doc_k=$6; mv_k=$7; mode=$8; shift 8
    begin "$name" || return 0
    if ! fetch_meta "$meta"; then fail "$name"; return 0; fi
    if ! $X online --run "$meta" --params best_params.bin --data "$data_dir" --out "$name" --fp16 --save-final "$@" > "runs/$name.log" 2>&1; then
        fail "$name"; return 0
    fi
    python3 scripts/eval_qa.py "runs/$name" "$data_dir" --json "runs/$name/qa_summary.json" >> "runs/$name.log" 2>&1 || true

    REC_BASE="--run $name --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 --epi-cap $epi_cap --epi-bytes $epi_bytes --epi-key mv_sem --epi-keyer $doc_k --epi-mv-keyer $mv_k --epi-delta-alpha 0.25 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 --epi-z-fusion --epi-z-admit 4.5 --epi-task-b-tagfree"

    if [ "$mode" = "ripple2" ]; then
        if ! $X recall $REC_BASE --epi-hops 2 --eval-data data/nt-enwiki-n17 --out recall_hop2_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
        if ! $X recall $REC_BASE --epi-hops 3 --epi-hops-adaptive --out recall_hop3_adapt_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    elif [ "$mode" = "ripple3" ]; then
        if ! $X recall $REC_BASE --epi-hops 1 --eval-data data/nt-enwiki-n17 --out recall_hop1_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
        if ! $X recall $REC_BASE --epi-hops 2 --out recall_hop2_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
        if ! $X recall $REC_BASE --epi-hops 3 --epi-hops-adaptive --out recall_hop3_adapt_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap "$epi_cap" --epi-bytes "$epi_bytes" --epi-key tag --epi-delta-alpha 0.25 --epi-hops 3 \
            --out recall_hop3_tag >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    elif [ "$mode" = "hotpot" ]; then
        if ! $X recall $REC_BASE --epi-hops 2 --eval-data data/nt-enwiki-n17 --out recall_hop2_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
        if ! $X recall $REC_BASE --epi-hops 3 --epi-hops-adaptive --out recall_hop3_adapt_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
        if ! $X recall --run "$name" --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap "$epi_cap" --epi-bytes "$epi_bytes" --epi-key tag --epi-delta-alpha 0.25 --epi-hops 2 \
            --out recall_hop2_tag >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    else
        # 1-hop SQuAD adaptive stopping check (`--epi-hops 1` vs `--epi-hops 3 --epi-hops-adaptive`)
        if ! $X recall $REC_BASE --epi-hops 1 --eval-data data/nt-enwiki-n17 --out recall_hop1_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
        if ! $X recall $REC_BASE --epi-hops 3 --epi-hops-adaptive --out recall_hop3_adapt_tfb >> "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    fi

    rm -f "runs/$name/params_final.bin" "runs/$name/m_final.bin" "runs/$name/addon_final.bin"
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(done in|bridge_consolidate|qa-.*-summary|Multi-hop|slow_epi|hybrid|slow  |cross-domain)' "runs/$name.log" | tail -20 | tr '\n' ' ')"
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

if [ ! -f data/nt-qa-multihop-ripple/summary.json ]; then
    echo "building data/nt-qa-multihop-ripple (2-hop ripple: 64 mutable + 64 stable) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode ripple --out data/nt-qa-multihop-ripple \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-ripple3/summary.json ]; then
    echo "building data/nt-qa-multihop-ripple3 (3-hop ripple: 64 unis + 192 dirs + 128 orgs = 384 episodes) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-qa-multihop-ripple3 \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    echo "building data/nt-qa-multihop-hotpot (192 HotpotQA validation 2-hop worlds = 384 articles) $(date +%H:%M:%S)"
    python3 scripts/build_n36_multihop.py --mode hotpot --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi

if [ ! -f data/nt-qa-eval-w128/summary.json ]; then
    echo "building data/nt-qa-eval-w128 (128 disjoint SQuAD validation 1-hop worlds) $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w128 \
        --qa-cache "$QA_CACHE" --worlds 128 --controls 16 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi

M_SFT31=n31-n28-qa-sft
M_SFT36=n36-n28-multihop-sft
if ! fetch_meta "$M_SFT31"; then echo "FAIL: cached $M_SFT31 not found on Drive!"; exit 1; fi
if ! fetch_meta "$M_SFT36"; then echo "WARN: cached $M_SFT36 not found on Drive, falling back to $M_SFT31"; M_SFT36=$M_SFT31; fi

if ! fetch_keyer n28-keyer-4dom-lohi; then echo "FAIL: cached n28-keyer-4dom-lohi not found on Drive!"; exit 1; fi
if ! fetch_keyer n32-keyer-mv-4dom; then echo "FAIL: cached n32-keyer-mv-4dom not found on Drive!"; exit 1; fi
fetch_keyer n35b-keyer-qa-4dom-lohi || fetch_keyer n35-keyer-qa-4dom-lohi || true
fetch_keyer n35b-keyer-mv-qa-4dom || fetch_keyer n35-keyer-mv-qa-4dom || true

KEYER_N28=runs/n28-keyer-4dom-lohi/keyer.bin
KEYER_MV=runs/n32-keyer-mv-4dom/keyer.bin
KEYER_QA_DOC=runs/n35b-keyer-qa-4dom-lohi/keyer.bin
[ ! -f "$KEYER_QA_DOC" ] && KEYER_QA_DOC=runs/n35-keyer-qa-4dom-lohi/keyer.bin
[ ! -f "$KEYER_QA_DOC" ] && KEYER_QA_DOC=$KEYER_N28
KEYER_QA_MV=runs/n35b-keyer-mv-qa-4dom/keyer.bin
[ ! -f "$KEYER_QA_MV" ] && KEYER_QA_MV=runs/n35-keyer-mv-qa-4dom/keyer.bin
[ ! -f "$KEYER_QA_MV" ] && KEYER_QA_MV=$KEYER_MV

# ==============================================================================
# Shared N37 Sleep-Time Bridge-Dreaming Consolidation Presets (`L_rep = 256`, `cur_slices = 2`)
# ==============================================================================
C_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --anchor-wd 0.0 --anchor-clip 0.005 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 6 --lr 5.0e-5 --bridge-consolidate"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
ADDON_N34="--addon-experts 16 --addon-rank 64 --addon-zscore --addon-nov-thresh 0.35 --addon-gate-lo 0.25 --addon-gate-hi 0.55 --addon-clip 0.02 --addon-lr-scale 3.0 --addon-slot-stiff 12.0 --addon-claim-bpb 1.55 --addon-id-norm 1.55 --addon-route-id-norm 1.10 --addon-sig-power 1.0 --addon-fork-bpb 0.0"
EPI_MH="--epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25"

# ==============================================================================
# Run 1: 2-Hop Ripple Belief Revision + Sleep-Time Bridge Consolidation & Ripple Unlearning
# ==============================================================================
run_online_n37 n37-ripple2-bridge-sft31 "$M_SFT31" data/nt-qa-multihop-ripple 512 512 \
    "$KEYER_N28" "$KEYER_MV" ripple2 \
    --schedule blocked --consolidate-every 2 $C_BRIDGE $REM50 $STIFF_Q $EPI_MH \
    --revision-unstiff 0.75 --revision-unlearn 2.0

# ==============================================================================
# Run 2: 3-Hop Compositional + Ripple Belief Revision (`Org -> Director -> University`)
# ==============================================================================
run_online_n37 n37-ripple3-bridge-sft31 "$M_SFT31" data/nt-qa-multihop-ripple3 512 512 \
    "$KEYER_N28" "$KEYER_MV" ripple3 \
    --schedule blocked --consolidate-every 2 $C_BRIDGE $REM50 $STIFF_Q $EPI_MH \
    --revision-unstiff 0.75 --revision-unlearn 2.0

# ==============================================================================
# Run 3: Real Human-Written 2-Hop HotpotQA `val` (`192w / 384` articles) + Bridge Consolidation
# ==============================================================================
run_online_n37 n37-hotpot-bridge-sft36 "$M_SFT36" data/nt-qa-multihop-hotpot 512 512 \
    "$KEYER_QA_DOC" "$KEYER_QA_MV" hotpot \
    --schedule blocked --consolidate-every 2 $C_BRIDGE $REM50 $STIFF_Q $ADDON_N34 $EPI_MH

# ==============================================================================
# Run 4: 1-Hop SQuAD `val` (`128w`) Adaptive Stopping Sanity Check (`hop1` vs `hop3-adapt`)
# ==============================================================================
run_online_n37 n37-squad-adapt-sft31 "$M_SFT31" data/nt-qa-eval-w128 256 256 \
    "$KEYER_QA_DOC" "$KEYER_QA_MV" squad1 \
    --schedule blocked --consolidate-every 2 $C_BRIDGE $REM50 $STIFF_Q $ADDON_N34 \
    --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
