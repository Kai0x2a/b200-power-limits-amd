# Blog figures

Script: `cd analysis && LM_DATA=/scratch/$USER/b200pl/data python blog_figs.py`.
The script writes the figures of the blog to `results/fig/blog/` and prints the tables below. All figures and tables come from the job data.

| Folder | Figures | Data |
|---|---|---|
| `clock_during_and_after_burst/` | three phases, bursts of 20-100 ms, recovery of single runs, clock by SM count | set t2 (job 24635); sets l1 (job 24360) and wa (job 24580) via `thresholds_by_sm_count.py` |
| `work_lost_after_burst/` | FFMA in the 150 ms after a burst | set t2 (job 24635) |
| `gaps_between_heavy_phases/` | ten 30 ms MMA phases with idle gaps | set t2 (job 24635) |
| `clock_sensitivity/` | light work against the clock ratio | set s3 (job 24636) |
| `cost_at_ridge_point/` | roofline, share of the roofline, loss and power against I | set ridge_one (job 25160), `results/ridge_one.md` |
| `scheduling/` | schedule gain with random and zero data | sets q4 (job 24634) and qt (job 24672) via `schedule_fixed_quota.py` and `schedule_shared_pools.py` |

## Script output

Bursts on 148 SMs, random data, then idle (16 runs per burst length). Back to max = t_back (clock >= 1950 MHz to the end of the record).
Fall = fall_time (1 ms mean more than 40 MHz below the 5-15 ms level of the same run, from 10 ms on).

| burst ms | back to max, median of runs (ms) | back to max, single runs (ms) | runs back later than 10 ms (ms) | median clock 1-4 ms after the end (MHz) | median clock, last 5 ms of the burst (MHz) | no fall | fall before the end | fall after the end (ms after the start) |
|---|---|---|---|---|---|---|---|---|
| 20 | 0.2 | 0-95 | 66, 95 | 1965 | 1770 | 14 | 2 | 0 |
| 40 | 99.2 | 67-127 | 67, 79, 79, 80, 89, 91, 91, 98, 100, 101, 105, 110, 116, 119, 125, 127 | 1867 | 1782 | 3 | 9 | 4 (46-48) |
| 50 | 105.0 | 88-135 | 88, 92, 98, 99, 99, 99, 102, 104, 106, 106, 107, 108, 108, 114, 129, 135 | 1717 | 1665 | 1 | 14 | 1 (60-60) |
| 60 | 103.4 | 89-134 | 89, 98, 98, 99, 99, 99, 102, 102, 105, 106, 107, 109, 110, 113, 115, 134 | 1695 | 1600 | 0 | 16 | 0 |
| 100 | 103.8 | 90-128 | 90, 96, 97, 97, 99, 101, 102, 104, 104, 107, 108, 110, 112, 115, 116, 128 | 1661 | 1551 | 0 | 16 | 0 |

Back to max, single runs after bursts of 40, 60 and 100 ms: 67-134 ms.
20 ms burst, runs back later than 10 ms: lowest clock after the burst 1850 MHz (95 ms), 1865 MHz (66 ms).
Rested FFMA (t2fref): 60.5 TFLOP/s on 148 SMs, 45.7 TFLOP/s on 112 SMs (median over boards).

10 x (30 ms MMA, gap g), random data: time for the MMA work that takes 300 ms with zero data (no cap).
MMA time = 300 ms x (zero-data batches / random-data batches), median over boards. Total = MMA time + 9 gaps.

| gap ms | zero / random batches | MMA time ms | total ms |
|---|---|---|---|
| 0 | 1.157 | 347 | 347 |
| 5 | 1.111 | 333 | 378 |
| 10 | 1.080 | 324 | 414 |
| 20 | 1.056 | 317 | 497 |
| 50 | 1.044 | 313 | 763 |

Light work, 0-20 ms after a 100 ms random-data burst (median [min, max] over boards):
| work | clock ratio | speed | speed loss / clock loss |
|---|---|---|---|
| FFMA (compute) | 0.848 [0.845, 0.854] | 0.844 [0.841, 0.850] | 1.02 [1.02, 1.03] |
| shared memory | 0.849 [0.843, 0.867] | 0.849 [0.842, 0.866] | 1.00 [1.00, 1.01] |
| tensor memory | 0.848 [0.842, 0.860] | 0.848 [0.843, 0.861] | 0.99 [0.99, 1.00] |
| L2 | 0.848 [0.837, 0.857] | 0.847 [0.837, 0.855] | 1.01 [1.00, 1.01] |
| pointer chase (memory latency) | 0.850 [0.842, 0.859] | 0.905 [0.900, 0.910] | 0.63 [0.63, 0.64] |
| HBM copy (bandwidth) | 0.849 [0.845, 0.862] | 0.968 [0.967, 0.971] | 0.21 [0.21, 0.21] |

Schedule figure: speed-up against the sequential schedule, % (median [min, max] over boards):
| arm | random data | zero data |
|---|---|---|
| MMA chunks with idle gaps | -20.2 [-20.7, -19.8] | -26.9 [-27.1, -26.2] |
| chunks of 40 ms, copy between | -3.9 [-4.1, -3.4] | -5.1 [-5.5, -3.4] |
| chunks of 20 ms, copy between | -4.0 [-4.1, -3.6] | -5.0 [-5.1, -3.4] |
| chunks of 10 ms, copy between | -3.6 [-3.8, -2.8] | -4.2 [-4.3, -3.8] |
| SM split: 128 MMA + 20 copy | +4.3 [+4.1, +4.4] | +7.1 [+7.0, +7.1] |
| SM split: 112 MMA + 36 copy | +8.8 [+8.2, +9.1] | +13.0 [+12.8, +13.1] |
| SM split: 96 MMA + 52 copy | +8.6 [+8.2, +8.9] | +11.5 [+11.4, +11.7] |
