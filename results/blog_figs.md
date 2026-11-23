# Blog figures

Script: `cd analysis && LM_DATA=/scratch/$USER/b200pl/data python blog_figs.py`.
The script writes the figures of the blog to `results/fig/blog/` and prints the table below.

| Folder | Figures | Data |
|---|---|---|
| `clock_during_and_after_burst/` | three phases, bursts of 20-100 ms, recovery of single runs, clock by SM count | set t2 (job 24635); `results/thresholds_by_sm_count.md` |
| `work_lost_after_burst/` | FFMA in the 150 ms after a burst | set t2 (job 24635) |
| `gaps_between_heavy_phases/` | ten 30 ms MMA phases with idle gaps | set t2 (job 24635) |
| `clock_sensitivity/` | light work against the clock ratio | set s3 (job 24636) |
| `cost_at_ridge_point/` | roofline, share of the roofline, loss and power against I | set ridge_one (job 25160), `results/ridge_one.md` |
| `scheduling/` | schedule gain with random and zero data | `results/schedule_fixed_quota.md`, `results/schedule_shared_pools.md` |

## Script output

Light work, 0-20 ms after a 100 ms random-data burst (median [min, max] over boards):
| work | clock ratio | speed | speed loss / clock loss |
|---|---|---|---|
| FFMA (compute) | 0.848 [0.845, 0.854] | 0.844 [0.841, 0.850] | 1.02 [1.02, 1.03] |
| shared memory | 0.849 [0.843, 0.867] | 0.849 [0.842, 0.866] | 1.00 [1.00, 1.01] |
| tensor memory | 0.848 [0.842, 0.860] | 0.848 [0.843, 0.861] | 0.99 [0.99, 1.00] |
| L2 | 0.848 [0.837, 0.857] | 0.847 [0.837, 0.855] | 1.01 [1.00, 1.01] |
| pointer chase (memory latency) | 0.850 [0.842, 0.859] | 0.905 [0.900, 0.910] | 0.63 [0.63, 0.64] |
| HBM copy (bandwidth) | 0.849 [0.845, 0.862] | 0.968 [0.967, 0.971] | 0.21 [0.21, 0.21] |
