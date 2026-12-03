#!/bin/sh
# Job list for Colab. Copy it to MyDrive/ahlm/jobs.sh and edit it there; the notebook runs that
# copy. Finished runs (runs/NAME/summary.json on Drive) are skipped, so the list can be
# restarted after a disconnect. Run logs go to runs/NAME.log next to the run directory.
X=./zig-out/bin/ahlm-bench

run() {
    name=$1; shift
    if [ -f runs/$name/summary.json ]; then echo "skip $name"; return; fi
    echo "start $name $(date +%H:%M:%S)"
    $X train --run $name "$@" > runs/$name.log 2>&1 || { echo "FAIL $name (runs/$name.log)"; tail -5 runs/$name.log; return; }
    case " $* " in *" --arch hpgm "*) $X segments --run $name > runs/$name/segments.txt 2>&1 || true ;; esac
    case " $* " in *" --arch bdet "*) $X chunks --run $name > runs/$name/chunks.txt 2>&1 || true ;; esac
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' runs/$name/summary.json | head -1) $(grep -oE '"(delta_ctx|delta_never|g4_share|g4_in_context_met)": [0-9a-z.-]*' runs/$name/summary.json | tr '\n' ' ')"
}

# online learning on a WorldStream evaluation stream (needs a finished meta run: --run META)
online() {
    name=$1; shift
    if [ -f runs/$name/summary.json ]; then echo "skip $name"; return; fi
    echo "start $name $(date +%H:%M:%S)"
    $X online --out $name "$@" > runs/$name.log 2>&1 || { echo "FAIL $name (runs/$name.log)"; tail -5 runs/$name.log; return; }
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|end of stream)' runs/$name.log | tr '\n' ' ')"
}

# ---- Persistent learning, round 2 (package v0.2, metrics v0.2) ------------------------------
# data-ws-doclex-s0/s12.tar.gz: 98,304 train windows (the most that fits: two worlds per window),
# val/test unchanged, streams with 32 episodic worlds, 4 test documents per world, pre events.
# Round 1 (12k steps, about 1 epoch of 49,152 windows) had not converged: Δctx still falling.
# 36k steps of 4 windows = 1.5 epochs. On a T4 (strict f32) about 3.9 h per run; L4/A100 faster.
# G4 (restated): summary.json "worldstream" g4_share >= 0.8 and g4_gain_first >= 0.05.
L1="--batch 4 --steps 36000 --warmup 300 --eval-every 1000"
run ws0-l1-36k   --data data/ws-doclex-s0  $L1

# ---- N3/L2-L3 on the 36k meta run: paired η, drift-corrected F, Δctx damage ------------------
# frozen = the reference (paired η exactly 0; its Δs are the meta-trained model's).
# The Δctx damage of interleaved OGD in round 1: lower lr vs lr warm-up (fresh AdamW state).
M=ws0-l1-36k
online ws0-36k-int-frozen       --run $M --schedule interleaved --method frozen
online ws0-36k-blk-frozen       --run $M --schedule blocked     --method frozen
online ws0-36k-int-ogd-1e-4     --run $M --schedule interleaved --method ogd --lr 1e-4
online ws0-36k-int-ogd-3e-5     --run $M --schedule interleaved --method ogd --lr 3e-5
online ws0-36k-int-ogd-1e-4-wu  --run $M --schedule interleaved --method ogd --lr 1e-4 --warmup-docs 64
online ws0-36k-blk-ogd-1e-4     --run $M --schedule blocked     --method ogd --lr 1e-4
online ws0-36k-blk-replay-1e-4  --run $M --schedule blocked     --method replay --lr 1e-4 --replay-docs 64

# ---- second package last (rho = 0.25: 12 shared spellings) -----------------------------------
run ws12-l1-36k  --data data/ws-doclex-s12 $L1
