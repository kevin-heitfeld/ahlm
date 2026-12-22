# Running AHLM on Google Colab

The GPU code runs on Linux as well as Windows: on Linux, `ahlm-bench` links libc and loads
`libcuda.so.1`, NVRTC and cuBLAS with `dlopen`. NVRTC and cuBLAS come from `$CUDA_PATH/lib64`
(default `/usr/local/cuda`), or from the loader's search path as `libnvrtc.so.12` /
`libcublas.so.12`. Colab images ship CUDA 12 in `/usr/local/cuda`.

GPUs:

- **A100 / L4 (sm_80 / sm_89):** TF32 and `--fp16` Tensor Cores (all N17–N34 `SlowMoE`/`B-det`
  training, online consolidation, and recall sweeps run in `--fp16` on a single Colab L4).
- **T4 (sm_75):** works, with strict f32 GEMMs and the f32 attention kernels. The TF32
  `mma.sync` kernels need sm_80, so `Device` turns TF32 off and the log says so.
  - Measured: 70–150 kB/s (HPGM 70–106, B-det 104–153). The laptop does 110–170 when not
    throttled and 10–25 when throttled.
  - B-det bdet-r4 gives 1.3408 on the T4, against 1.3428 with TF32 locally.

## Steps

1. **Pack locally** (commit first: only `git HEAD` is packed):

   ```sh
   sh colab/pack.sh                    # -> colab-upload/ahlm-src.tar.gz, data-synth-ambiguous.tar.gz
   sh colab/pack.sh colab-upload synth-ambiguous synth-long-range   # several data packages
   sh colab/pack.sh colab-upload ws-doclex-s0 ws-doclex-s12         # WorldStream (wsgen) packages
   ```

   `online` runs read the evaluation streams from their meta run's package, so that package
   must be on Drive too.

2. **Upload** the files in `colab-upload/` to `MyDrive/ahlm/` in Google Drive. Also upload
   `colab/jobs.sh` there as `MyDrive/ahlm/jobs.sh`, and edit the job list. Runs that read
   another run (`--ends-from FLAT`) need `runs/FLAT/` copied to `MyDrive/ahlm/runs/FLAT/`.
3. **Open `colab/ahlm.ipynb`** in Colab (File → Upload notebook), pick a GPU runtime and run
   all cells. The notebook:
   - mounts Drive;
   - installs Zig 0.17.1 (checksum from ziglang.org's `index.json`);
   - unpacks the source and data to `/content/ahlm`;
   - links `.kcache/` to Drive; `runs/` stays on the local disk, and `jobs.sh` copies each
     finished run to Drive (`summary.json` last). In round 2 the Drive mount appears to have
     dropped during a job while `runs/` was a link to Drive: the running job lost its files and
     every later job failed at once. Now a dropped mount costs at most one job, and `jobs.sh`
     stops when Drive is not reachable. `online` jobs fetch their meta run from Drive;
   - builds `-Doptimize=ReleaseFast`, runs the tests, and runs `MyDrive/ahlm/jobs.sh`.
4. **Results** are in `MyDrive/ahlm/runs/NAME/`, with the train log at `runs/NAME.log`. Copy
   the run directories to the local `runs/` to use `ahlm-bench runs`, `segments` or `iwae`
   locally (a run directory holds `params.bin`).

After a disconnect, run all cells again: `jobs.sh` skips runs that have `summary.json` on Drive.

Training runs are resumable:
- `train` writes `runs/NAME/ckpt.bin` every 1000 steps (`--ckpt-every`): weights, AdamW
  moments and step, rate multiplier, best val BPB, training time. It is written to a temporary
  file and renamed.
- While the run trains, `jobs.sh` copies the checkpoint, `log.csv` and the log to Drive within
  a minute of each new checkpoint.
- The next session fetches the checkpoint, and `train --resume` continues from it: the batch
  order is replayed from the seed, and `log.csv` is cut back to the checkpoint's step. The log
  is appended to.
- A dropped runtime therefore costs at most about 1000 steps. The checkpoint is deleted when
  the run is complete.
- A resumed run matches an uninterrupted one within the run-to-run spread of GPU training
  (60-step test: val 1.93283 resumed, 1.93307 and 1.93353 for two uninterrupted runs).
- `--resume` refuses a checkpoint written with other options (batch, steps, seed, model size).

Online runs are short and start again from the beginning. A failed job does not stop the list;
the cell ends with `FAILED: <names>` (and an error) when any job failed.

Modern sweep scripts (such as `colab/jobs-n34-phase1.sh`) reuse cached checkpoints and keyers from
`MyDrive/ahlm/runs/` (or `MyDrive/ahlm/archive/runs/`), e.g. `n28-bdet512-hmoe256-enwiki-144k`,
`n31-n28-qa-sft`, `n28-keyer-4dom-lohi`, and `n32-keyer-mv-4dom`, building evaluation streams on
demand into `/content/ahlm/data/` and skipping any run whose `summary.json` is already on Drive.
