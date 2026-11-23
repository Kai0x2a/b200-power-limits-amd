# Board repeat of p2 and l3 (job 24773)

Why: the gap tables in heavy_after_burst.py (sets p2, l3) are the core data for the lasting effect of a burst on heavy
work, and l3 also gives light work in the gap. The original runs (p2 24317, l3 24360) used boards 61, 9D, C3.
This run used the same configs on boards 1B, 9D, C3, D1 (two boards new). 24 events per cell (4 boards x 6 rounds).
Full tables: results/replication_after_burst_heavy.txt, results/replication_after_burst_light.txt
(`JOB_P2=24773 JOB_L3=24773 python analysis/heavy_after_burst.py`, same for light_after_burst.py).

## Result: replicates

- p2 (B = 20 ms after A and an idle gap): every cell within 0.025 of the original. Recovery shape unchanged:
  a 20 ms gap leaves B at 0.89 of rested (A = 100 or 500 ms), 50 ms at 0.99, 100 ms or more at 1.01.
  Zero-data control unchanged (1.05, the data effect, not a hangover).
- l3 heavy side (B after a gap filled with light work X): all cells within 0.025 except idle g = 20 ms
  (0.925 -> 0.878). The new value agrees with p2 at the same point (0.887), so the old l3 cell was the outlier.
  The ranking stays: idle, copy and FFMA in the gap recover the same; medium MMA (64 or 88 SMs) in the gap leaves B
  slightly faster afterwards (1.017-1.019) because it keeps the chip warm without triggering the limiter.
- l3 light side (light work X right after A = 500 ms): every cell within 0.017. FFMA in the gap runs at 0.83 of
  rested in the first 20 ms, 0.92 over 100 ms, 0.98 over 500 ms; the gap clock recovers to 1949 MHz by 100 ms.
- Board spread is largest at the recovery edge (g = 20 ms: B speed 0.86-0.90 across boards); elsewhere within 0.01.
