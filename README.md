# B200 power limits

This repository holds the microbenchmark, the test harness, and the analysis for a study of the B200 power limit (1000 W, 148 SMs).
The study finds when the GPU decreases its SM clock during heavy work.
It also measures the decrease in speed for each limit.
It also measures how long the decrease stays after the heavy work stops.
All work is synthetic. One persistent kernel does a schedule of phases and records the SM clock at 0.1 ms intervals.

## Terms

| Term | Meaning |
|---|---|
| burst | One phase of heavy work: bf16 tcgen05 MMA on n SMs (one CTA for each SM). |
| n | The number of SMs that do the burst. |
| light work | FFMA (4 chains for each lane), or a DRAM-bound copy over 2 x 8 GB, on all SMs. |
| urand, zero | Random input data, or zero input data. Zero data does the same work at approximately half the power. Each urand row has a zero row as its control. |
| rested | The same work after 2 s of idle. Speeds are divided by the rested speed on the same GPU. |
| 0x4 | The NVML clocks-event reason "SW power cap". |
| table cell | Median over GPUs of the per-GPU median, with [min, max] over GPUs. |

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
   cd analysis && LM_DATA=/scratch/$USER/b200pl JOB_L1=<job id> python e1_limits.py
   ```

The trace data (2.1 GB) is not in this repository.
Before each launch, the GPU is idle for 2 s. If 0x4 is set before the launch starts, the analysis does not use that launch.

## Experiments

The experiments with ★ are other experiments that the four questions do not include. Their results agree on all GPUs (small [min, max] ranges).

| Question | ID | Config set (job) | Script | Result |
|---|---|---|---|---|
| 1. Three limits | E1a | `p1` (24316) | `e1_limits.py` | Each burst starts with a dip: 1635-1711 MHz in the first ms, then the plateau (1852 MHz or lower). Zero data also shows a dip (1784-1821 MHz). |
| | E1b | `l1` (24360), `wa` (24580) | `e1_limits.py` | The sustained limit starts at n = 100. Its first step comes at 38-61 ms for most n (sooner at a larger n). A second step comes at 385-422 ms for all n. |
| | E1c, E1d | `wa` (24580), `e1s` (24604) | `e1_limits.py` | No fourth limit up to 1.2 s (n = 104-148) and 2.5 s (n = 148). After the second step, the clock goes up by 18-52 MHz at 600 ms, then stays within 15 MHz. |
| 2. Heavy work after a burst | E2a, E2b | `p2` (24317), `wb` (24580) | `e2_heavy_after.py` | After a 500 ms burst, a test burst runs at 0.86-0.89 of rested speed if the idle gap is 20 ms or less. After 100 ms of idle, the speed is 1.01. |
| | E2c | `l3` (24360) | `e2_heavy_after.py` | With light work in the gap, the test burst runs at 0.87-0.90 at 20 ms (idle gap: 0.93) and 1.01-1.02 at 100 ms. The reset takes 50-100 ms in all cases. |
| 3. Light work after a burst | E3a | `wb` (24580) | `e3_light_after.py` | After 10-20 ms bursts, light work runs at 1.000. After a 500 ms burst, FFMA runs at 0.836 (0-20 ms) and 0.999 (100-200 ms). The copy runs at 0.964-0.968. |
| | E3b, E3c | `l3` (24360), `p1` (24316) | `e3_light_after.py` | FFMA and medium MMA after a 500 ms burst: 0.82-0.83 at 20 ms, 0.95-0.96 at 200 ms. The recorder FFMA runs at 0.84-0.88 for 20 ms after bursts of 50 ms or more, and at 1.000 after 20 ms bursts. |
| 4. Power thresholds by SM count | E4a | `wa` (24580) | `e4_thresholds.py` | Measured burst power: 933 W (n = 96), 1002-1088 W (n = 100-112), 1278-1310 W (n = 132-148). The start dip occurs at all n. |
| | E4b | `l1` (24360), `wa` (24580) | `e4_thresholds.py` | n = 96 (933 W): start dip only. n = 100-128 (1002-1188 W): also the sustained limit. n = 130-148: also a lower fast plateau, small at n = 130-136 (0.987-0.990 of zero) and 0.954 at n = 148 (1310 W). |
| ★ Load on a capped background | E2d | `wb` (24580) | `e2_heavy_after.py` | When medium MMA runs on 96 or 112 SMs, an all-SM step drops the clock by only 50-65 MHz at its start (from idle: 410 MHz). The background on 112 SMs alone sets 0x4 at 168 ms, on 96 SMs not. |
| ★ Burst length at the same duty | X1 | `p3` (24317) | `x1_duty_cycle.py` | At 10 % duty, the burst length sets the cost: MMA speed urand/zero is 0.91 (1 ms), 0.95 (10 ms), 0.90 (100 ms), 0.85 (500 ms). |
| ★ Effect of the clock recorder | X2 | `rul` (24580) | `x2_ruler_check.py` | The recorder warp changes MMA speed by less than 0.5 % and the clock by 23 MHz or less. |
| ★ NVML 0x4 delay | E1a, E1b, E4a | as above | as above | 0x4 comes 108-242 ms after the burst starts, which is 70-180 ms after the clock step. Of 6 rows of 20 ms bursts, 2 set 0x4 (n = 136, 148). |

## Data notes

- The P1-P3 data came from a different build of `lm.cu` with 128 threads and no light-work warps.
- The L3 copy (job 24360) used 2 x 512 MB buffers. L2 supplied most of its data, thus it is not a DRAM-bound result. The analysis does not use it as light work.
- The 8 GB copy is DRAM-bound only in its first 50 ms. E3a uses only the copy values for 0-20 ms and 20-50 ms.
