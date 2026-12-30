#!/bin/sh
# N46c — Polish & Optimization Suite on the Unified `460M` Next-Gen Base (`n46`)
#
# Reuses completed `n46` checkpoints from Drive (zero pretraining / zero SFT!):
#   - `n46-bdet768-pgate-hmoe256-multimix-144k` (multi-domain base, val = 0.9870)
#   - `n46-multihop-sft-mix3k`                 (elastic SFT, val = 0.19995, +0.0001 EnWiki drift)
#
# Powered by N46c polish + optimizations:
#   1. Parallel `KvCache` prefill (`forwardPrefillKv`) — ~3-5x faster `sleep-synth` & `recall`!
#   2. SIMD `@Vector(8, f32)` CPU `keyer-train` + `--keyer-in-dropout 0.15` regularization on `6,144` worlds
#   3. Scale-adaptive `--auto-contradict-surp-rel 0.55` (restores 100% Ripple-3 contradiction recall @ 0% FP)
#   4. Unified `~11 KB` N43b `MemController` (`n46c-mem-ctrl/controller.bin`) trained on disjoint `n46` traces
#
# Total Colab L4 runtime: ~50-60 min (auto-skips completed runs on Drive).
#   Part A (~3 min)  : Train regularized `1536d` universal keyers (`n46c-keyer-univ-doc`, `n46c-keyer-univ-mv`)
#   Part B (~18 min) : Disjoint `train`-split / `seed=101` traces -> train ONE `n46c-mem-ctrl/controller.bin`
#   Part C (~30 min) : Zero-shot held-out evaluation of ONE `--mem-ctrl` + uniform `--epi-hops 3` across:
#                      - `n46c-eval-ripple3`     (3-Hop Ripple-3, scale-adaptive `auto-contradict`)
#                      - `n46c-eval-hotpot`      (Real 192w HotpotQA val, `cap=192` + `cap=512`)
#                      - `n46c-eval-mutable256`  (256w Paraphrased Mutable QA, scale-adaptive `auto-contradict`)
#                      - `n46c-eval-squad512`    (512w SQuAD val, `--auto-plasticity`)
#                      - `n46c-eval-scale10k`    (First-ever `10,240`-episode scale test on `n46` 460M!)

X=./zig-out/bin/ahlm-bench
DRIVE_ROOT=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}
DRIVE_RUNS=$DRIVE_ROOT/runs
DRIVE_ARCHIVE_RUNS=$DRIVE_ROOT/archive/runs
ENWIKI_CACHE=/content/cache_enwiki
OOD_CACHE=/content/cache_ood
QA_CACHE=/content/cache_qa
HOTPOT_CACHE=/content/cache_hotpot

if [ -L runs ]; then rm runs; fi
mkdir -p runs data "$ENWIKI_CACHE" "$OOD_CACHE" "$QA_CACHE" "$HOTPOT_CACHE"
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

copy_run() {
    mkdir -p "$DRIVE_RUNS/$1" || return 1
    for f in runs/$1/*; do
        case "$f" in
            */summary.json|*/params_final.bin|*/m_final.bin|*/addon_final.bin|*/ckpt.bin|*/.synced*|*.bin.tmp) ;;
            *) cp -r "$f" "$DRIVE_RUNS/$1/" || return 1 ;;
        esac
    done
    [ -f "runs/$1.log" ] && cp "runs/$1.log" "$DRIVE_RUNS/"
    cp "runs/$1/summary.json" "$DRIVE_RUNS/$1/"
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
    echo "FAIL $1 (runs/$1.log)"; tail -25 "runs/$1.log"
    cp "runs/$1.log" "$DRIVE_RUNS/" 2>/dev/null
    failed="$failed $1"
}

fetch_meta() {
    meta=$1
    [ -f "runs/$meta/best_params.bin" ] && [ -f "runs/$meta/summary.json" ] && return 0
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

M_N46=n46-bdet768-pgate-hmoe256-multimix-144k
M_N46_SFT=n46-multihop-sft-mix3k

if ! fetch_meta "$M_N46"; then echo "FAIL: cached $M_N46 missing on Drive!"; exit 1; fi
if ! fetch_meta "$M_N46_SFT"; then echo "FAIL: cached $M_N46_SFT missing on Drive!"; exit 1; fi

# ==============================================================================
# Part A: Regularized `1536d` Universal Keyers (6,144 worlds, in_dropout=0.15, d_hid=384)
# ==============================================================================
NEED_KEYER_DATA=0
if [ ! -f "$DRIVE_RUNS/n46c-keyer-univ-doc/keyer.bin" ] || [ ! -f "$DRIVE_RUNS/n46c-keyer-univ-mv/keyer.bin" ]; then
    NEED_KEYER_DATA=1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-keyer-train-4k/summary.json ]; then
    echo "building data/nt-keyer-train-4k $(date +%H:%M:%S)"
    python3 scripts/build_n18_multidomain.py --out data/nt-keyer-train-4k \
        --enwiki-cache "$ENWIKI_CACHE" --ood-cache "$OOD_CACHE" --data-seed 23 \
        --enwiki-shard-offset 26 --ood-shard-offset 3 \
        --worlds-per-domain 1024 --docs-per-world 5 --episodic-per-domain 4 --controls-per-domain 4 \
        --tests-per-world 1 --blocked-cp-every 128 --schedules blocked || exit 1
fi

if [ "$NEED_KEYER_DATA" = "1" ] && [ ! -f data/nt-qa-keyer-train-2k/summary.json ]; then
    echo "building data/nt-qa-keyer-train-2k $(date +%H:%M:%S)"
    python3 scripts/build_n31_qa.py --mode keyer --out data/nt-qa-keyer-train-2k \
        --qa-cache "$QA_CACHE" --worlds 2048 --docs-per-world 4 --data-seed 36 || exit 1
fi

run_keyer_train n46c-keyer-univ-doc "$M_N46" \
    --data data/nt-keyer-train-4k,data/nt-qa-keyer-train-2k --schedule blocked --embed-mode lo_hi \
    --keyer-strip-templates --steps 1500 --batch 128 --lr 1.0e-3 --wd 5.0e-2 \
    --keyer-hid 384 --keyer-out 128 --keyer-dropout 0.25 --keyer-in-dropout 0.15 --keyer-tau 0.08 --target-fp 0.03

run_keyer_train n46c-keyer-univ-mv "$M_N46" \
    --data data/nt-keyer-train-4k,data/nt-qa-keyer-train-2k --schedule blocked --embed-mode lo_hi --keyer-chunks 6 \
    --keyer-strip-templates --steps 1000 --batch 64 --lr 1.0e-3 --wd 5.0e-2 \
    --keyer-hid 384 --keyer-out 128 --keyer-dropout 0.25 --keyer-in-dropout 0.15 --keyer-tau 0.08 --target-fp 0.03

KEYER_DOC=runs/n46c-keyer-univ-doc/keyer.bin
KEYER_MV=runs/n46c-keyer-univ-mv/keyer.bin
if [ ! -f "$KEYER_DOC" ] || [ ! -f "$KEYER_MV" ]; then
    echo "FAIL: N46c keyers missing after Part A!"
    exit 1
fi

# ==============================================================================
# Shared Continual-Learning Presets
# ==============================================================================
C_BRIDGE="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5 --bridge-consolidate --bridge-semantic --epi-keyer $KEYER_DOC --epi-mv-keyer $KEYER_MV --epi-mv-k 6 --epi-z-admit 5.0"
C_STD="--method consolidate --replay-mode dream-cur --cur-per-step --cur-slices 2 --consolidate-scope main-moe --replay-seqs 8 --replay-len 256 --anchor-seqs 2 --anchor-weight 4.0 --anchor-refresh 16 --dream-refresh 16 --kl-thresh 0.0 --surp-thresh 0.85 --anchor-wd 0.0 --anchor-clip 0.008 --sparse-adamw --distill-alpha 1.00 --release-mode uniform --release-decay 0.95 --dream-cfg 0.0 --consolidate-on-intro --consolidate-steps 8 --lr 8.0e-5"
RAT_MH="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --ctx-distill-bridge --sleep-tagfree-chain --sleep-rationale"
RAT_1H="--sleep-synth --sleep-synth-seqs 2 --sleep-synth-weight 3.0 --sleep-synth-gain 0.25 --sleep-synth-alpha 0.50 --sleep-pin-all --sleep-tagfree-chain --sleep-rationale"
REM50="--self-anchor-frac 0.50 --self-anchor-cfg 1.5"
STIFF_Q="--expert-stiff 12.0 --expert-stiff-thresh 0.25 --expert-stiff-power 4.0"
AUTO_PLAST="--auto-plasticity --auto-kl-target 0.0035 --auto-lr-min 0.25 --auto-lr-max 1.25"
AUTO_CONTRA="--auto-contradict --auto-contradict-ignore-tag --auto-contradict-div 0.20 --auto-contradict-surp 1.50 --auto-contradict-surp-rel 0.55 --revision-unstiff 0.75 --revision-unlearn 2.0"

# ==============================================================================
# Part B: Disjoint `n46` Traces -> Train ONE Unified `~11 KB` `n46c-mem-ctrl`
# ==============================================================================
CTRL_DIR=runs/n46c-mem-ctrl
CTRL_BIN=$CTRL_DIR/controller.bin
if [ -f "$DRIVE_RUNS/n46c-mem-ctrl/controller.bin" ] && [ -f "$DRIVE_RUNS/n46c-mem-ctrl/summary.json" ]; then
    echo "Fetching cached N46c universal controller from Drive: $DRIVE_RUNS/n46c-mem-ctrl/controller.bin"
    mkdir -p "$CTRL_DIR"
    cp "$DRIVE_RUNS/n46c-mem-ctrl/controller.bin" "$DRIVE_RUNS/n46c-mem-ctrl/summary.json" "$CTRL_DIR/"
else
    echo "=== Part B: Building strictly disjoint train-split / seed-101 calibration streams $(date +%H:%M:%S) ==="
    if [ ! -f data/nt-ctrl-squad-tr/summary.json ]; then
        python3 scripts/build_n31_qa.py --mode eval --split train --out data/nt-ctrl-squad-tr \
            --qa-cache "$QA_CACHE" --worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-hotpot192-tr/summary.json ]; then
        python3 scripts/build_n36_multihop.py --mode hotpot --split train --out data/nt-ctrl-hotpot192-tr \
            --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 32 --cp-every 64 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-ripple3-tr/summary.json ]; then
        python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-ctrl-ripple3-tr \
            --mutable-worlds 48 --stable-worlds 48 --controls 24 --cp-every 48 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-mutable-tr/summary.json ]; then
        python3 scripts/build_n31_qa.py --mode mutable --out data/nt-ctrl-mutable-tr \
            --mutable-worlds 64 --stable-worlds 64 --controls 24 --docs-per-world 4 --cp-every 64 --data-seed 101 || exit 1
    fi
    if [ ! -f data/nt-ctrl-scale2k-tr/summary.json ]; then
        python3 scripts/build_n40_scale10k.py --split train --out data/nt-ctrl-scale2k-tr \
            --qa-cache "$QA_CACHE" --hotpot-cache "$HOTPOT_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
            --total-episodes 2048 --squad-worlds 128 --hotpot-worlds 64 --controls 48 \
            --enwiki-shard-offset 12 --data-seed 101 || exit 1
    fi

    if [ ! -f runs/n46c-tr-squad/recall_trace.bin ]; then
        echo "Part B1: n46c-tr-squad $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-squad-tr --out n46c-tr-squad --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q $AUTO_PLAST \
            --epi-cap 64 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --evict-consolidate --evict-surp-thresh 1.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
            --ctrl-dump runs/n46c-tr-squad/evict_trace.bin > runs/n46c-tr-squad.log 2>&1 || { fail n46c-tr-squad; exit 1; }
        $X recall --run n46c-tr-squad --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 128 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46c-tr-squad/recall_trace.bin --out recall_tr >> runs/n46c-tr-squad.log 2>&1 || { fail n46c-tr-squad; exit 1; }
        rm -f runs/n46c-tr-squad/params_final.bin runs/n46c-tr-squad/m_final.bin runs/n46c-tr-squad/addon_final.bin
    fi

    if [ ! -f runs/n46c-tr-hotpot/recall_trace.bin ]; then
        echo "Part B2: n46c-tr-hotpot (192w) $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-hotpot192-tr --out n46c-tr-hotpot --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
            --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            --evict-consolidate --evict-surp-thresh 1.0 --evict-batch 4 --evict-min-hits 0 --evict-unstiff 0.35 \
            --ctrl-dump runs/n46c-tr-hotpot/evict_trace.bin > runs/n46c-tr-hotpot.log 2>&1 || { fail n46c-tr-hotpot; exit 1; }
        $X recall --run n46c-tr-hotpot --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46c-tr-hotpot/recall_trace.bin --out recall_tr >> runs/n46c-tr-hotpot.log 2>&1 || { fail n46c-tr-hotpot; exit 1; }
        rm -f runs/n46c-tr-hotpot/params_final.bin runs/n46c-tr-hotpot/m_final.bin runs/n46c-tr-hotpot/addon_final.bin
    fi

    if [ ! -f runs/n46c-tr-ripple3/recall_trace.bin ]; then
        echo "Part B3: n46c-tr-ripple3 $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-ripple3-tr --out n46c-tr-ripple3 --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
            --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            $AUTO_CONTRA > runs/n46c-tr-ripple3.log 2>&1 || { fail n46c-tr-ripple3; exit 1; }
        $X recall --run n46c-tr-ripple3 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 3 --epi-hops-adaptive --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46c-tr-ripple3/recall_trace.bin --out recall_tr >> runs/n46c-tr-ripple3.log 2>&1 || { fail n46c-tr-ripple3; exit 1; }
        rm -f runs/n46c-tr-ripple3/params_final.bin runs/n46c-tr-ripple3/m_final.bin runs/n46c-tr-ripple3/addon_final.bin
    fi

    if [ ! -f runs/n46c-tr-mutable/recall_trace.bin ]; then
        echo "Part B4: n46c-tr-mutable $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-mutable-tr --out n46c-tr-mutable --fp16 --save-final \
            --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q \
            --epi-cap 256 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
            $AUTO_CONTRA > runs/n46c-tr-mutable.log 2>&1 || { fail n46c-tr-mutable; exit 1; }
        $X recall --run n46c-tr-mutable --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --epi-cap 256 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-hops 1 --epi-task-b-tagfree \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --ctrl-dump runs/n46c-tr-mutable/recall_trace.bin --out recall_tr >> runs/n46c-tr-mutable.log 2>&1 || { fail n46c-tr-mutable; exit 1; }
        rm -f runs/n46c-tr-mutable/params_final.bin runs/n46c-tr-mutable/m_final.bin runs/n46c-tr-mutable/addon_final.bin
    fi

    if [ ! -f runs/n46c-tr-scale2k/recall_trace.bin ]; then
        echo "Part B5: n46c-tr-scale2k $(date +%H:%M:%S)"
        $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-ctrl-scale2k-tr --out n46c-tr-scale2k --fp16 --save-final \
            --schedule blocked --method frozen > runs/n46c-tr-scale2k.log 2>&1 || { fail n46c-tr-scale2k; exit 1; }
        $X recall --run n46c-tr-scale2k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 128 --temp 0.0 \
            --task-d-only --epi-cap 2048 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 64 --epi-ivf-nprobe 12 \
            --ctrl-dump runs/n46c-tr-scale2k/recall_trace.bin --out recall_tr >> runs/n46c-tr-scale2k.log 2>&1 || { fail n46c-tr-scale2k; exit 1; }
        rm -f runs/n46c-tr-scale2k/params_final.bin runs/n46c-tr-scale2k/m_final.bin runs/n46c-tr-scale2k/addon_final.bin
    fi

    echo "=== Part B6: Training unified N46c MemController ($CTRL_BIN) $(date +%H:%M:%S) ==="
    $X ctrl-train \
        --traces runs/n46c-tr-squad/evict_trace.bin,runs/n46c-tr-squad/recall_trace.bin,runs/n46c-tr-hotpot/evict_trace.bin,runs/n46c-tr-hotpot/recall_trace.bin,runs/n46c-tr-ripple3/recall_trace.bin,runs/n46c-tr-mutable/recall_trace.bin,runs/n46c-tr-scale2k/recall_trace.bin \
        --out "$CTRL_DIR" --steps 1500 --lr 3e-3 --wd 1e-2 --ctrl-fp-weight 1.0 --target-fp 0.08 --seed 1 \
        > runs/n46c-mem-ctrl.log 2>&1 || { fail n46c-mem-ctrl; exit 1; }
    cat runs/n46c-mem-ctrl.log
    save n46c-mem-ctrl
fi

# ==============================================================================
# Build Held-Out Evaluation Suites (100% Shard/Split-Disjoint from N46 & Part B!)
# ==============================================================================
if [ ! -f data/nt-enwiki-n17/summary.json ]; then
    python3 scripts/build_n6_wiki.py --source enwiki --out data/nt-enwiki-n17 --cache-dir "$ENWIKI_CACHE" --data-seed 1 \
        --shard-offset 20 --target-articles 6000 --train-windows 8 --val-pairs 128 \
        --worlds 256 --docs-per-world 8 --episodic 32 --controls 16 --tests-per-world 4 \
        --blocked-cp-every 8 --schedules blocked,interleaved || exit 1
fi
if [ ! -f data/nt-qa-multihop-ripple3/summary.json ]; then
    python3 scripts/build_n36_multihop.py --mode ripple3 --out data/nt-qa-multihop-ripple3 \
        --mutable-worlds 64 --stable-worlds 64 --controls 16 --cp-every 32 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-qa-multihop-hotpot/summary.json ]; then
    python3 scripts/build_n36_multihop.py --mode hotpot --split validation --out data/nt-qa-multihop-hotpot \
        --hotpot-cache "$HOTPOT_CACHE" --worlds 192 --controls 16 --cp-every 64 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-qa-mutable-w256/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode mutable --out data/nt-qa-mutable-w256 \
        --mutable-worlds 128 --stable-worlds 128 --controls 32 --docs-per-world 4 --cp-every 64 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-qa-eval-w512/summary.json ]; then
    python3 scripts/build_n31_qa.py --mode eval --out data/nt-qa-eval-w512 \
        --qa-cache "$QA_CACHE" --worlds 512 --controls 32 --docs-per-world 4 --cp-every 128 --data-seed 1 || exit 1
fi
if [ ! -f data/nt-scale10k-eval/summary.json ]; then
    python3 scripts/build_n40_scale10k.py --split validation --out data/nt-scale10k-eval \
        --qa-cache "$QA_CACHE" --hotpot-cache "$HOTPOT_CACHE" --enwiki-cache "$ENWIKI_CACHE" \
        --total-episodes 10240 --squad-worlds 512 --hotpot-worlds 192 --controls 64 \
        --enwiki-shard-offset 30 --data-seed 40 || exit 1
fi

# ==============================================================================
# Part C: Zero-Shot Held-Out Evaluation of ONE `n46c-mem-ctrl` + Scale-Adaptive AutoContradict
# ==============================================================================

# C1: Held-Out 3-Hop Ripple-3 (seed 1, scale-adaptive `auto-contradict`)
if begin n46c-eval-ripple3; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-ripple3 --out n46c-eval-ripple3 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        $AUTO_CONTRA --mem-ctrl "$CTRL_BIN" > runs/n46c-eval-ripple3.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46c-eval-ripple3 data/nt-qa-multihop-ripple3 --json runs/n46c-eval-ripple3/qa_summary.json >> runs/n46c-eval-ripple3.log 2>&1 || true) \
        && $X recall --run n46c-eval-ripple3 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46c_ctrl >> runs/n46c-eval-ripple3.log 2>&1; then
        rm -f runs/n46c-eval-ripple3/params_final.bin runs/n46c-eval-ripple3/m_final.bin runs/n46c-eval-ripple3/addon_final.bin
        save n46c-eval-ripple3
        echo "done n46c-eval-ripple3 $(date +%H:%M:%S)"
    else
        rm -f runs/n46c-eval-ripple3/params_final.bin runs/n46c-eval-ripple3/m_final.bin runs/n46c-eval-ripple3/addon_final.bin
        fail n46c-eval-ripple3
    fi
fi

# C2: Held-Out Real 192w HotpotQA `val` (`cap=192` bounded + `cap=512` full!)
if begin n46c-eval-hotpot; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-multihop-hotpot --out n46c-eval-hotpot --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_BRIDGE $RAT_MH $REM50 $STIFF_Q \
        --epi-cap 192 --epi-bytes 512 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --evict-consolidate --evict-batch 4 --evict-unstiff 0.35 --mem-ctrl "$CTRL_BIN" > runs/n46c-eval-hotpot.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46c-eval-hotpot data/nt-qa-multihop-hotpot --json runs/n46c-eval-hotpot/qa_summary.json >> runs/n46c-eval-hotpot.log 2>&1 || true) \
        && $X recall --run n46c-eval-hotpot --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46c_cap192 >> runs/n46c-eval-hotpot.log 2>&1 \
        && $X recall --run n46c-eval-hotpot --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 512 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 160 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --out recall_n46c_full >> runs/n46c-eval-hotpot.log 2>&1; then
        rm -f runs/n46c-eval-hotpot/params_final.bin runs/n46c-eval-hotpot/m_final.bin runs/n46c-eval-hotpot/addon_final.bin
        save n46c-eval-hotpot
        echo "done n46c-eval-hotpot $(date +%H:%M:%S)"
    else
        rm -f runs/n46c-eval-hotpot/params_final.bin runs/n46c-eval-hotpot/m_final.bin runs/n46c-eval-hotpot/addon_final.bin
        fail n46c-eval-hotpot
    fi
fi

# C3: Held-Out 256w Paraphrased Mutable QA (seed 1, scale-adaptive `auto-contradict` + `MemController`)
if begin n46c-eval-mutable256; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-mutable-w256 --out n46c-eval-mutable256 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        $AUTO_CONTRA --mem-ctrl "$CTRL_BIN" > runs/n46c-eval-mutable256.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46c-eval-mutable256 data/nt-qa-mutable-w256 --json runs/n46c-eval-mutable256/qa_summary.json >> runs/n46c-eval-mutable256.log 2>&1 || true) \
        && $X recall --run n46c-eval-mutable256 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46c_ctrl >> runs/n46c-eval-mutable256.log 2>&1; then
        rm -f runs/n46c-eval-mutable256/params_final.bin runs/n46c-eval-mutable256/m_final.bin runs/n46c-eval-mutable256/addon_final.bin
        save n46c-eval-mutable256
        echo "done n46c-eval-mutable256 $(date +%H:%M:%S)"
    else
        rm -f runs/n46c-eval-mutable256/params_final.bin runs/n46c-eval-mutable256/m_final.bin runs/n46c-eval-mutable256/addon_final.bin
        fail n46c-eval-mutable256
    fi
fi

# C4: Held-Out 512w SQuAD `val` (`--auto-plasticity` + `MemController`)
if begin n46c-eval-squad512; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-qa-eval-w512 --out n46c-eval-squad512 --fp16 --save-final \
        --schedule blocked --consolidate-every 2 $C_STD $RAT_1H $REM50 $STIFF_Q $AUTO_PLAST \
        --epi-cap 512 --epi-bytes 256 --epi-policy intros --epi-key tag --epi-gate-fm --epi-copy-anchor --epi-delta-alpha 0.25 \
        --mem-ctrl "$CTRL_BIN" > runs/n46c-eval-squad512.log 2>&1 \
        && (python3 scripts/eval_qa.py runs/n46c-eval-squad512 data/nt-qa-eval-w512 --json runs/n46c-eval-squad512/qa_summary.json >> runs/n46c-eval-squad512.log 2>&1 || true) \
        && $X recall --run n46c-eval-squad512 --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 512 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --self-recall-mode rationale --self-recall-hops 1 --self-recall-bytes 144 --self-recall-blend 0.50 --self-recall-min-lift 0.0 \
            --eval-data data/nt-enwiki-n17 --out recall_n46c_ctrl >> runs/n46c-eval-squad512.log 2>&1; then
        rm -f runs/n46c-eval-squad512/params_final.bin runs/n46c-eval-squad512/m_final.bin runs/n46c-eval-squad512/addon_final.bin
        save n46c-eval-squad512
        echo "done n46c-eval-squad512 $(date +%H:%M:%S)"
    else
        rm -f runs/n46c-eval-squad512/params_final.bin runs/n46c-eval-squad512/m_final.bin runs/n46c-eval-squad512/addon_final.bin
        fail n46c-eval-squad512
    fi
fi

# C5: First-Ever `10,240`-Episode Scale Test on `n46` (`460M`) + `n46c-mem-ctrl`
if begin n46c-eval-scale10k; then
    if $X online --run "$M_N46_SFT" --params best_params.bin --data data/nt-scale10k-eval --out n46c-eval-scale10k --fp16 --save-final \
        --schedule blocked --method frozen > runs/n46c-eval-scale10k.log 2>&1 \
        && $X recall --run n46c-eval-scale10k --params best_params.bin --fp16 --cue-bytes 48 --gen-bytes 160 --temp 0.0 \
            --epi-cap 10240 --epi-bytes 256 --epi-key mv_sem --epi-keyer "$KEYER_DOC" --epi-mv-keyer "$KEYER_MV" \
            --epi-delta-alpha 1.0 --epi-ent-thresh 1.85 --epi-ent-cos 1.01 --epi-mv-k 6 --epi-mv-margin 0.02 \
            --epi-z-fusion --epi-z-admit 4.5 --epi-rerank --epi-evt-scale 0.85 --epi-ivf-clusters 256 --epi-ivf-nprobe 24 \
            --epi-hops 3 --epi-task-b-tagfree --mem-ctrl "$CTRL_BIN" \
            --out recall_n46c_10k >> runs/n46c-eval-scale10k.log 2>&1; then
        rm -f runs/n46c-eval-scale10k/params_final.bin runs/n46c-eval-scale10k/m_final.bin runs/n46c-eval-scale10k/addon_final.bin
        save n46c-eval-scale10k
        echo "done n46c-eval-scale10k $(date +%H:%M:%S)"
    else
        rm -f runs/n46c-eval-scale10k/params_final.bin runs/n46c-eval-scale10k/m_final.bin runs/n46c-eval-scale10k/addon_final.bin
        fail n46c-eval-scale10k
    fi
fi

echo "finished $(date +%H:%M:%S)"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "all N46c polish, MemController, and 10K-scale jobs done!"
