# Clock-domain data

This folder is the output folder for the clock-domain experiments.
In git, this folder contains only this file.
The harness writes the data to this folder, and the analysis scripts read the data from this folder.

## Purpose of the experiments

The B200 has 148 SMs.
These experiments find which SMs use the same clock (a clock domain).
They also find the effect of the power cap on the domains that run MMA and on the domains that do not run MMA.

## Experiments

| Set | Kernel | Work |
|---|---|---|
| `dom` | `kernel/smclock.cu` | MMA with zero data on one SM. All other SMs run only the clock probe. One launch for each SM. |
| `dom2` | `kernel/smclock.cu` | MMA with zero data on each even SM, on each board. |
| `domx` | `kernel/smclock.cu` | MMA with zero data on SM 144 and on SM 146. This is a quick check of the map variant. |
| `cdx` | `kernel/lm.cu` (key `mdom`) | MMA for 1200 ms on all SMs of some domains, with random data and with zero data. FFMA runs on every SM. |
| `cds` | `kernel/lm.cu` (key `mdom`) | A short version of `cdx`. Use it as a smoke test. |

The harness writes one `.jsonl` file, one `.cfg` file, and one `.err` file for each set and each GPU.
The clock traces go to `$LM_TRACES/<job>/`.

## Make the data

1. Build the kernels and write the configs:

   ```
   make && make cfg
   ```

2. Submit the sets. Use 4 GPUs or more. The `cdx` set runs for approximately 4 minutes on 4 GPUs.

   ```
   LM_DATA=$PWD/data/clock_domains LM_TRACES=/scratch/$USER/b200pl/traces PY=<python with pynvml> \
     sbatch -p main --time=20:00 --gres=gpu:4 -o logs/%j.out harness/job.sh dom domx cdx
   ```

3. If a GPU in the node is defective, set `SKIP_BUS=<pci bus id>`.

## Do the analysis

```
cd analysis
LM_DATA=../data/clock_domains JOB_DOM=<dom job id> python clock_domains.py
LM_DATA=../data/clock_domains LM_TRACES=/scratch/$USER/b200pl/traces JOB_CDX=<cdx job id> python cross_domain_throttle.py
cd .. && python3 -I analysis/cross_domain_checks.py data/clock_domains <cdx job id>
```

The results of this study are in `results/clock_domains.md` and `results/cross_domain_throttle.md`.

## Results

- The 148 SMs are in 8 clock domains. The domains do not overlap. All SMs in one domain use the same clock.
- MMA on one SM decreases the clock of all SMs in its domain to approximately 1845 MHz. The other domains stay at approximately 1964 MHz. The board power is approximately 220 W, thus the power cap does not cause this decrease.
- The node has 8 B200s. The GPU on PCI bus 43 is broken. Thus, we did the tests on the other 7 boards only.
- There are two map variants. On 2 of the 7 boards, the domains have 16, 18, 18, 18, 18, 20, 20 and 20 SMs. On 5 boards, the domains have 12, 18, 18, 20, 20, 20, 20 and 20 SMs. The two variants are different only in SMs 144-147. `kernel/cap.cuh` uses the PCI bus of the board to find the map.
- When the sustained power limit operates, it decreases the clock of all domains by the same number of MHz. The domains without MMA stay approximately 115 MHz faster than the MMA domains.
- Thus, the MMA on some SMs also decreases the speed of light work on other SMs. With MMA on 130 SMs, FFMA on the other 18 SMs runs at 0.879 of its rate with zero data.
- Light work in a domain without MMA runs approximately 7 % faster than light work on the MMA SMs.
- We did not do a test of the fast plateau (2-10 ms) across domains. The clock decrease in that window was too small.
