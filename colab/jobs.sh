#!/bin/sh
# Job list for Colab. Copy it to MyDrive/ahlm/jobs.sh and edit it there; the notebook runs that
# copy. Finished runs (runs/NAME/summary.json on Drive) are skipped, so the list can be
# restarted after a disconnect.
#
# Runs are written to the local disk (/content/ahlm/runs) and copied to Drive after each job,
# summary.json last. The Drive mount can drop or stall during a long session; with runs/ on Drive
# a dropped mount lost the running job's files and every later job failed at once. Now a dropped
# mount costs at most the current job, and the list stops when Drive is not reachable.
# Training jobs are resumable: their checkpoint (every 1000 steps) is copied to Drive while they
# run, and a later session continues from it, so a dropped runtime costs at most ~1000 steps.
X=./zig-out/bin/ahlm-bench
DRIVE_RUNS=${AHLM_DRIVE:-/content/drive/MyDrive/ahlm}/runs
# older notebooks link runs/ to Drive: replace the link (only the link) by a local directory
if [ -L runs ]; then rm runs; fi
mkdir -p runs
failed=""

drive_ok() {
    mkdir -p "$DRIVE_RUNS" 2>/dev/null && touch "$DRIVE_RUNS/.alive" 2>/dev/null
}

# copy a run directory and its log to Drive; summary.json last (it marks the run as done)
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
    echo "SAVE FAILED $1: the results are only in /content/ahlm/runs/$1"
    failed="$failed save:$1"
    return 1
}

# start of every job: skip finished runs, stop the list when Drive is gone
begin() {
    if ! drive_ok; then
        echo "Drive not reachable ($DRIVE_RUNS): stopping. Remount (run all cells again) to continue."
        echo "FAILED:$failed"
        exit 1
    fi
    if [ -f "$DRIVE_RUNS/$1/summary.json" ]; then echo "skip $1"; return 1; fi
    echo "start $1 $(date +%H:%M:%S)"
    return 0
}

fail() {
    echo "FAIL $1 (runs/$1.log)"; tail -5 "runs/$1.log"
    cp "runs/$1.log" "$DRIVE_RUNS/" 2>/dev/null
    failed="$failed $1"
}

# copy a running training job's checkpoint (runs/NAME/ckpt.bin, written every 1000 steps by
# default) and its logs to Drive, when the checkpoint has changed since the last copy
sync_ckpt() {
    n=$1
    [ -f "runs/$n/ckpt.bin" ] || return 0
    if [ -f "runs/$n/.synced" ] && [ ! "runs/$n/ckpt.bin" -nt "runs/$n/.synced" ]; then return 0; fi
    # mark before copying: a checkpoint written during the copy is newer, and copied next time
    touch "runs/$n/.synced.new"
    if mkdir -p "$DRIVE_RUNS/$n" && cp "runs/$n/ckpt.bin" "$DRIVE_RUNS/$n/ckpt.tmp" && mv "$DRIVE_RUNS/$n/ckpt.tmp" "$DRIVE_RUNS/$n/ckpt.bin" \
        && cp "runs/$n/log.csv" "$DRIVE_RUNS/$n/" && cp "runs/$n.log" "$DRIVE_RUNS/"; then
        mv "runs/$n/.synced.new" "runs/$n/.synced"
    else
        echo "  checkpoint of $n: copy to Drive failed (retried after the next check)"
    fi
}

# training job. Resumable: a checkpoint on Drive from an interrupted session is fetched, and
# `train --resume` continues from it (the log is appended to).
run() {
    name=$1; shift
    begin "$name" || return 0
    resume=""
    if [ -f "$DRIVE_RUNS/$name/ckpt.bin" ]; then
        if mkdir -p "runs/$name" && cp "$DRIVE_RUNS/$name/ckpt.bin" "runs/$name/" && touch "runs/$name/.synced"; then
            cp "$DRIVE_RUNS/$name/log.csv" "runs/$name/" 2>/dev/null
            cp "$DRIVE_RUNS/$name.log" runs/ 2>/dev/null
            resume=1
            echo "  resuming from the checkpoint on Drive"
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
    case " $* " in *" --arch hpgm "*) $X segments --run "$name" > "runs/$name/segments.txt" 2>&1 || true ;; esac
    case " $* " in *" --arch bdet "*) $X chunks --run "$name" > "runs/$name/chunks.txt" 2>&1 || true ;; esac
    save "$name" && rm -f "$DRIVE_RUNS/$name/ckpt.bin"
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' "runs/$name/summary.json" | head -1) $(grep -oE '"(delta_ctx|delta_never|g4_share|g4_in_context_met)": [0-9a-z.-]*' "runs/$name/summary.json" | tr '\n' ' ')"
}

# online learning on a WorldStream evaluation stream: online NAME META [options]. The meta run
# (a finished flat run on the package) is fetched from Drive unless it was trained in this session.
online() {
    name=$1; meta=$2; shift 2
    begin "$name" || return 0
    if [ ! -f "runs/$meta/params.bin" ]; then
        mkdir -p "runs/$meta" && cp "$DRIVE_RUNS/$meta/summary.json" "$DRIVE_RUNS/$meta/params.bin" "runs/$meta/" \
            || { echo "FAIL $name: meta run $meta not on Drive"; failed="$failed $name"; return 0; }
    fi
    if ! $X online --run "$meta" --out "$name" "$@" > "runs/$name.log" 2>&1; then fail "$name"; return 0; fi
    save "$name"
    echo "done $name $(date +%H:%M:%S): $(grep -E '^(η\(d\), paired|recurring|end of stream)' "runs/$name.log" | tr '\n' ' ')"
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
online ws0-36k-int-frozen       $M --schedule interleaved --method frozen
online ws0-36k-blk-frozen       $M --schedule blocked     --method frozen
online ws0-36k-int-ogd-1e-4     $M --schedule interleaved --method ogd --lr 1e-4
online ws0-36k-int-ogd-3e-5     $M --schedule interleaved --method ogd --lr 3e-5
online ws0-36k-int-ogd-1e-4-wu  $M --schedule interleaved --method ogd --lr 1e-4 --warmup-docs 64
online ws0-36k-blk-ogd-1e-4     $M --schedule blocked     --method ogd --lr 1e-4
online ws0-36k-blk-replay-1e-4  $M --schedule blocked     --method replay --lr 1e-4 --replay-docs 64
# Round 2 showed that the Δctx damage is the same with lr warm-up (+0.039) and at lr 3e-5 (+0.040),
# but absent under blocked (−0.017). Test the cause: interleaved stream, each update on
# [the same world's previous document, current document] instead of [previous stream document,
# current] (prequential scoring unchanged)
online ws0-36k-int-ogd-1e-4-sw  $M --schedule interleaved --method ogd --lr 1e-4 --train-context same-world

# ---- second package last (rho = 0.25: 12 shared spellings) -----------------------------------
run ws12-l1-36k  --data data/ws-doclex-s12 $L1

# ---- N3 round 3: the best weight-update baseline (G5, restated 2026-12-04) --------------------
# Tuning on other worlds: data-ws-doclex-s0-tune.tar.gz (wsgen --data-seed 2, same stream shape).
# B0 = ogd with the mixed training context (same world with p = 0.5, as in meta-training), lr x
# AdamW steps per document. The setting with the highest eta(16) on the tuning stream is the
# "best B0"; G5a reads its eta(16) on the package's own interleaved stream, G5b its forgetting
# share on the blocked stream. About 12-25 min per run on a T4.
TUNE="--schedule interleaved --data data/ws-doclex-s0-tune"
online tune-frozen $M $TUNE --method frozen
# document retrieval (no update; FIFO buffer of raw documents, B2's 64-document budget)
online ws0-36k-int-retrieve-64 $M --schedule interleaved --method retrieve --replay-docs 64
online ws0-36k-blk-retrieve-64 $M --schedule blocked     --method retrieve --replay-docs 64
# R(S) of the restated G6 (S = 16 KiB = 8 documents), and the curve over S = 4 ... 128 KiB
for n in 2 4 8 16 64; do
    online ws0-36k-int-retr-intros-$n $M --schedule interleaved --method retrieve --retrieve-policy intros --replay-docs $n
done
for n in 4 16; do
    online ws0-36k-int-retrieve-$n $M --schedule interleaved --method retrieve --replay-docs $n
done
for k in 1 4 16; do for lr in 1e-4 3e-4 1e-3 3e-3; do
    online tune-mx-$lr-k$k $M $TUNE --method ogd --train-context mixed --lr $lr --steps-per-doc $k
done; done
# The same grid on the package's own streams (reported for the tuned setting; the rest is a
# sensitivity table, not a second selection). First the two candidates for "best B0" from the
# tuning stream (round 3, first session): 3e-4 x 16 steps (highest eta(16), but it wrecks the
# model) and 1e-4 x 4 steps (highest eta(16) without damage).
for s in 3e-4-k16 1e-4-k4; do
    lr=${s%-k*}; k=${s#*-k}
    online ws0-36k-int-mx-$s $M --schedule interleaved --method ogd --train-context mixed --lr $lr --steps-per-doc $k
    online ws0-36k-blk-mx-$s $M --schedule blocked     --method ogd --train-context mixed --lr $lr --steps-per-doc $k
done
# G5 decided on meta seed 1 with best B0 = 1e-4 x 4 (the best setting that does not make
# prequential coding worse than frozen). G5b (forgetting share 0.92 vs 0.5) is within a factor 2
# of its threshold, so by the seed rule it needs 3 meta seeds: two more meta runs (about 3.9 h
# each on a T4, resumable), each with B0 on both schedules.
for sd in 2 3; do
    run ws0-l1-36k-s$sd --data data/ws-doclex-s0 $L1 --seed $sd
    online ws0-36k-s$sd-blk-mx-1e-4-k4 ws0-l1-36k-s$sd --schedule blocked     --method ogd --train-context mixed --lr 1e-4 --steps-per-doc 4
    online ws0-36k-s$sd-int-mx-1e-4-k4 ws0-l1-36k-s$sd --schedule interleaved --method ogd --train-context mixed --lr 1e-4 --steps-per-doc 4
    online ws0-36k-s$sd-blk-frozen     ws0-l1-36k-s$sd --schedule blocked     --method frozen
done
# the rest of the sensitivity grid (no gate depends on it)
for k in 1 4 16; do for lr in 1e-4 3e-4 1e-3 3e-3; do
    online ws0-36k-int-mx-$lr-k$k $M --schedule interleaved --method ogd --train-context mixed --lr $lr --steps-per-doc $k
    online ws0-36k-blk-mx-$lr-k$k $M --schedule blocked     --method ogd --train-context mixed --lr $lr --steps-per-doc $k
done; done

if [ -n "$failed" ]; then echo "FAILED:$failed"; exit 1; fi
echo "all jobs done"
