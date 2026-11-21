# B200 power limits

This repository holds the microbenchmark, the test harness, and the analysis for a study of the B200 power limit (1000 W, 148 SMs).
The study finds when the GPU decreases its SM clock during heavy work.
It also measures the decrease in speed for each limit.
It also measures how long the decrease stays after the heavy work stops.
All work is synthetic. One persistent kernel does a schedule of phases and records the SM clock at 0.1 ms intervals.

## Layout

| Path | Contents |
|---|---|
| `kernel/lm.cu` | The pattern player. Warp 0 issues MMA, warp 1 records the clock, warps 2-7 do light work. |
| `harness/configs.py` | The config sets. The seeds give the same configs as the jobs in `results/`. |
| `harness/job.sh`, `harness/run.sh` | The Slurm entry and the per-GPU runner. |
| `harness/nvml.py` | An NVML dump and an instant-power sampler. |
| `analysis/` | One script for each experiment group. `lmdata.py` holds the loader. |
| `results/` | The output of each script on the study data. |

## Build and run

1. Build the kernel and write the configs:

   ```
   make && make cfg
   ```

2. Submit one or more config sets from the top directory of the repository:

   ```
   LM_DATA=/scratch/$USER/b200pl PY=<python with pynvml> \
     sbatch -p priority --time=30:00 --gres=gpu:3 -o logs/%j.out harness/job.sh l1 wa
   ```

3. If a GPU in the node is defective, set `SKIP_BUS=<pci bus id>`.
4. Do the analysis:

   ```
   cd analysis && LM_DATA=/scratch/$USER/b200pl JOB_L1=<job id> python limits_single_burst.py
   ```

The trace data (2.1 GB) is not in this repository.
Before each launch, the GPU is idle for 2 s. If 0x4 is set before the launch starts, the analysis does not use that launch.

## Experiments

| Script | Experiment |
|---|---|
| `limits_single_burst.py` | The three limits on one burst (start dip, fast plateau, sustained steps), and a check for a fourth limit up to 2.5 s. |
| `heavy_after_burst.py` | The speed of heavy work after a burst, as a function of the gap and the work in the gap. |
| `light_after_burst.py` | The speed of light work (FFMA, DRAM-bound copy) after a burst. |
| `thresholds_by_sm_count.py` | The burst power for each SM count, and the limits that act at each SM count. |
| `duty_cycle.py` ★ | The cost of the same 10 % duty cycle at four burst lengths. |
| `probe_overhead.py` ★ | The effect of the clock-probe warp on the results. |

★ These experiments are not in the four questions. The medium-MMA background table in `heavy_after_burst.py` and the 0x4 columns of `limits_single_burst.py` and `thresholds_by_sm_count.py` also give results outside the four questions.

## Data notes

- The P1-P3 data came from a different build of `lm.cu` with 128 threads and no light-work warps.
- The L3 copy (job 24360) used 2 x 512 MB buffers. L2 supplied most of its data, thus it is not a DRAM-bound result. The analysis does not use it as light work.
- The 8 GB copy is DRAM-bound only in its first 50 ms. `light_after_burst.py` uses only the copy values for 0-20 ms and 20-50 ms.
