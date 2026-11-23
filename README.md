# B200 power limits

This repository holds the microbenchmark, the test harness, and the analysis for a study of the B200 power limit (1000 W, 148 SMs).
The study finds when the GPU decreases its SM clock during heavy work.
It also measures the decrease in speed for each limit.
It also measures how long the decrease stays after the heavy work stops.
All work is synthetic. One persistent kernel does a schedule of phases and records the SM clock at 0.1 ms intervals.

## Layout

| Path | Contents |
|---|---|
| `kernel/README.md` | How the experiments make a burst, where the clock probe is, and how we get the numbers. |
| `kernel/lm.cu` | The pattern player. Warp 0 issues MMA, warp 1 records the clock, warps 2-7 do light work. |
| `kernel/smclock.cu` | The clock-domain test. It runs MMA on one SM and records the clock of each SM. |
| `kernel/ridge/` | The ridge-point kernel (`ridge.cu`). It streams tiles from HBM to the tensor cores at a set arithmetic intensity. |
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

## What does this benchmark answer

1. Which limits decrease the SM clock during a burst of heavy work?
2. How much slower is heavy work and light work that starts after a burst?
3. At which power and SM count does each limit start?
4. Is the speed at the ridge point farther below its theoretical maximum than the speed at other arithmetic intensities?
5. Do all SMs share one clock? If not, which groups of SMs share a clock, and does the power cap act on each group or on the full chip?

## Experiments

| Script | Experiment |
|---|---|
| `limits_single_burst.py` | The three limits on one burst (start dip, fast plateau, sustained steps), and a check for a fourth limit up to 2.5 s. |
| `heavy_after_burst.py` | The speed of heavy work after a burst, as a function of the gap and the work in the gap. |
| `light_after_burst.py` | The speed of light work (FFMA, DRAM-bound copy) after a burst. |
| `thresholds_by_sm_count.py` | The burst power for each SM count, and the limits that act at each SM count. |
| `duty_cycle.py` ★ | The cost of the same 10 % duty cycle at four burst lengths. |
| `probe_overhead.py` ★ | The effect of the clock-probe warp on the results. |
| `ridge.py` | The speed, SM clock and power against the arithmetic intensity, at and near the ridge point (`results/ridge.md`). |
| `clock_domains.py` | The 8 groups of SMs that share one clock (the clock domains), measured with MMA on one SM at a time (`kernel/smclock.cu`). Two map variants, found on the 7 working boards of the node (the GPU on PCI bus 43 is broken). |
| `cross_domain_throttle.py` | MMA on whole domains (`kernel/lm.cu`, key `mdom`): the domain map with a second kernel, and whether the power cap also slows the domains without MMA. |
| `cross_domain_checks.py` | Checks for the run above: the map variant of each board, no MMA on the light SMs, the MMA SM counts. |

★ These experiments are not in the questions above. The medium-MMA background table in `heavy_after_burst.py` and the 0x4 columns of `limits_single_burst.py` and `thresholds_by_sm_count.py` also give results outside the four questions.

## Clock domains (question 5)

- The 148 SMs are in 8 clock domains of 12 to 20 SMs. MMA on one SM decreases the clock of every SM in its domain (to about 1845 MHz) and of no other SM (about 1965 MHz).
- The map has two variants: boards `9D`, `C3` (A) and `1B`, `52`, `61`, `D1`, `DF` (B). They differ only in SMs 144-147. `kernel/cap.cuh` selects the map from the PCI bus.
- The node has 8 B200s. The GPU on PCI bus 43 (`00000000:43:00.0`) is broken (all jobs set `SKIP_BUS=00000000:43`), so it has no map. Other boards can have another map; `cap.cuh` stops on an unknown bus.
- Results: `results/clock_domains.md` (one SM at a time, jobs 21958, 24640, 24641, 24646) and `results/cross_domain_throttle.md` (whole domains, job 24792). Plan: `plans/cross_domain_throttle.md`.
- The data is not in git. `data/clock_domains/README.md` tells how to make it with the harness (sets `dom`, `domx`, `cdx`) and how to run the three scripts.
