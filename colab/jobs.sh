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
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' runs/$name/summary.json | head -1) $(grep -o '"delta_[a-z]*": [0-9.-]*' runs/$name/summary.json | head -3 | tr '\n' ' ')"
}

# online learning on a WorldStream evaluation stream (needs a finished meta run: --run META)
online() {
    name=$1; shift
    if [ -f runs/$name/summary.json ]; then echo "skip $name"; return; fi
    echo "start $name $(date +%H:%M:%S)"
    $X online --out $name "$@" > runs/$name.log 2>&1 || { echo "FAIL $name (runs/$name.log)"; tail -5 runs/$name.log; return; }
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η|forgetting|prequential)' runs/$name.log | tr '\n' ' ')"
}

# ---- Persistent learning, N2/L1: in-context reference (gate G4) ----------------------------
# WorldStream packages (data-ws-doclex-s0.tar.gz, data-ws-doclex-s12.tar.gz): 2 KiB documents,
# windows of 4 KiB [introduction, later document]; val pairs ctx/never on the same test document.
# G4 (in-context part, threshold to be confirmed): delta_ctx <= delta_never / 2 on the val test
# bodies (summary.json "worldstream"). The log shows Δctx / Δnever at every evaluation.
L1="--batch 4 --steps 12000 --warmup 150 --eval-every 500"
run ws0-l1-12k   --data data/ws-doclex-s0  $L1
run ws12-l1-12k  --data data/ws-doclex-s12 $L1

# ---- N3/L2-L3: online baselines on the evaluation streams of the meta run's package --------
# frozen = no update (eta = 0 reference); ogd = B0; replay = B2 (64 documents = 128 KiB stored).
online ws0-int-frozen      --run ws0-l1-12k --schedule interleaved --method frozen
online ws0-int-ogd-1e-4    --run ws0-l1-12k --schedule interleaved --method ogd --lr 1e-4
online ws0-int-ogd-3e-4    --run ws0-l1-12k --schedule interleaved --method ogd --lr 3e-4
online ws0-blk-ogd-1e-4    --run ws0-l1-12k --schedule blocked     --method ogd --lr 1e-4
online ws0-blk-replay-1e-4 --run ws0-l1-12k --schedule blocked     --method replay --lr 1e-4 --replay-docs 64
