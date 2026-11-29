#!/bin/sh
# Example job list for Colab. Copy it to MyDrive/ahlm/jobs.sh and edit it there; the notebook
# runs that copy. Finished runs (runs/NAME/summary.json on Drive) are skipped, so the list can
# be restarted after a disconnect. Run logs go to runs/NAME.log next to the run directory.
X=./zig-out/bin/ahlm-bench

run() {
    name=$1; shift
    if [ -f runs/$name/summary.json ]; then echo "skip $name"; return; fi
    echo "start $name $(date +%H:%M:%S)"
    $X train --run $name "$@" > runs/$name.log 2>&1 || { echo "FAIL $name (runs/$name.log)"; tail -5 runs/$name.log; return; }
    case " $* " in *" --arch hpgm "*) $X segments --run $name > runs/$name/segments.txt 2>&1 || true ;; esac
    echo "done $name $(date +%H:%M:%S): $(grep -o '"val_bpb": [0-9.]*' runs/$name/summary.json | head -1)"
}

SCR="--arch hpgm --window 4 --post-window 31 --steps 3000 --free-bits 1 --sf-horizon 16 --kl-warmup 0.5 --boundary-freeze 0.3 --boundary-warmup 0.2"

# smoke test: B-det reference (bdet-r4 reached val BPB 1.3428 locally)
run colab-bdet-r4 --arch bdet --steps 3000 --warmup 150
# run m4p3-res-s2 $SCR --post-layers 3 --seed 2
