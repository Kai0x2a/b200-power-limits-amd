# GEMV light work on cayenne: from idle and after a burst (sets gv2_smoke, gv10, gv10u, gv10v)

Question: how much does the cap slow a GEMV that runs after a 100 ms MMA burst, and how long does the clock stay low?
The study uses two GEMV sizes: W of 8 GB in HBM (memory-bound) and W of 32 MB in L2 (clock-bound). Does a GEMV alone also start the cap?
Control: the same rows after a zero-data burst (no cap), and the GEMV with no burst (rested, B=0).
Script: `cd analysis && LM_DATA=<dir> python gemv_after_burst.py`. Figures: `results/fig/gemv/`, numbers: `results/fig/gemv/numbers.json`.
The first tests of the GEMV kernels (cloud B200s) are in `results/gemv_smoke.md`.

## Answer

1. **The L2 GEMV (Z) follows the clock.** After a random-data burst it starts at 10.80 TB/s, against 12.63 TB/s after a zero-data burst.
   It is back to the full rate after about 130 ms. It loses 92 GB of work in 200 ms, that is 7.3 ms of extra time.
2. **The HBM GEMV (Y) is almost not slowed.** It starts at 7.42 TB/s, against 7.48 TB/s. It loses 5 GB, that is 0.6 ms.
   But the clock does not come back to maximum while Y runs: Y keeps the board at the cap (mean clock 1824 MHz at 100-300 ms).
   The clock is back to maximum only when Y stops (200 ms after the burst ends).
3. **The clock comes back to maximum 106 ms after the burst** with idle after it, and 101 ms with the L2 GEMV after it.
4. **From idle, only the long HBM GEMV starts the cap.** Y for 1000 ms reaches the cap after about 369 ms (clock 1831 MHz at 900-1000 ms).
   The clock is back to maximum 87 ms after Y stops. Y for 100 ms, and Z or U for 100 or 1000 ms, stay at maximum.
   On the cloud boards (`results/gemv_smoke.md`) a rested Y started the cap within 50 ms. On cayenne (boards 52, 61) it did not.
5. **The old HBM GEMV (U, plain loads, not memory-bound) is between Y and Z.** It reads 4.28 TB/s rested and 3.83 TB/s after a
   random-data burst. It loses 27 GB, that is 6.2 ms. The clock is back to maximum 108 ms after the burst, as with idle.
6. **Phase U does not change the MMA loop.** A/B job 25735: all 12 medians within 0.33 %.

## Kinds of GEMV (kernel/README.md)

| Kind | W | Loop | Rested rate (TB/s) | Use |
|---|---|---|---|---|
| Y | 8 GB, HBM | TMA ring, each CTA reads its own rows | 7.45-7.48 | the HBM GEMV |
| Z | 32 MB, L2 | TMA ring, each CTA reads its own rows | 12.61-12.64 | the L2 GEMV |
| U | 8 GB, HBM | plain loads (1 row of 8 KB in flight per warp), each CTA reads its own rows | 4.28-4.61 | the "old" HBM GEMV |
| V | 8 GB, HBM | plain loads, one global row order | 4.73-5.46 | comparison only: after 100-300 ms the CTAs read rows that are in L2 |

U rises in steps from 4.28 to 4.61 TB/s during the 200 ms, also at the maximum clock. The cause is not known (not checked with Nsight Compute).

## Jobs and boards

| Set | Job | Boards | Rows |
|---|---|---|---|
| gv2_smoke | 25723 | 52, 61 | `gvs` (100 ms) and `gvl` (1000 ms) from idle; Y and Z used here |
| gv10 | 25717, 25718 | 1B (25717); 52, 61 (25718) | Y, Z: 200 ms in 20 windows of 10 ms, B = 0 and B = 100 (urand, zero); `gvi`: burst, then idle |
| gv10v | 25734 | 52, 61 | the gv10 rows for V |
| gv10u | 25736 | 52, 61 | the gv10 rows for U, `gvi`, and U from idle (`gvs`, `gvl`) |
| A/B | 25735 | 52, 61 | MMA-loop check of phase U (below) |

All jobs: `-p priority`, `--gres=gpu:2`, 12 launches for each row (6 for gv2_smoke). The analysis puts the launches of all boards together.

## A/B check of phase U (job 25735)

- A = `build/burst` with phase U. B = `build/burst` built from commit e1839d3 (before phase U).
- Rows `t2a n=148 pat=G50,H100,G150 gap=sparse`, data urand and zero, 6 rounds, A and B in turn on each GPU (files `abA<i>_25735`, `abB<i>_25735`).
- To repeat: build B from e1839d3 (`git worktree add ../before e1839d3 && make -C ../before build/burst`), copy it to `build/burst_e1839d3`,
  write the rows to `cfg/abA<i>_r<rank>.txt` and `cfg/abB<i>_r<rank>.txt`, and run the B files with that binary.
- Analysis: `cd analysis && LM_DATA=<dir> JOB_GV=25735 python gemv_smoke.py` (Test 1).

## Limits

- Two or three boards. The boards are pooled; each value is the median over launches, with no range.
- The figure scripts use the all-SM clock series. "Back to max" means the clock stays at 1950 MHz or more from that time to the end of the record.

## Script output: gemv_after_burst.py

### GEMV from idle (no work for 2 s before; sets gv2_smoke, gv10u)

Median all-SM clock over launches. "Back to max": the clock stays >= 1950 MHz from that time on.

| GEMV | launches (1000 / 100 ms) | 1000 ms rate TB/s | cap reached (ms) | min clock, 1000 ms run | clock 900-1000 ms | back to max after 1000 ms run (ms) | min clock, 100 ms run | back to max after 100 ms run (ms) |
|---|---|---|---|---|---|---|---|---|
| Y | 6 / 6 | 7.44 | 369 | 1773 | 1831 | 87 | 1940 | 0 |
| Z | 6 / 6 | 12.72 | no | 1895 | 1965 | 0 | 1896 | 0 |
| U | 12 / 12 | 4.57 | no | 1948 | 1964 | 0 | 1948 | 0 |

### GEMV after a 100 ms burst on 148 SMs (sets gv10, gv10u, gv10v)

Rate in TB/s of W read, median over launches, in the 10 ms windows that start at 100, 110, ... ms after the burst start. Lost = sum over windows of (zero - urand) x 10 ms; extra ms = lost / mean zero-data rate.

| GEMV | burst | first 5 windows | range, 20 windows | lost GB | extra ms |
|---|---|---|---|---|---|
| Y | rested (B=0) | 7.48 7.47 7.46 7.46 7.46 | 7.45-7.48 |  |  |
| Y | urand | 7.42 7.41 7.40 7.40 7.40 | 7.40-7.45 | 5 | 0.6 |
| Y | zero | 7.48 7.47 7.46 7.46 7.45 | 7.45-7.48 |  |  |
| Z | rested (B=0) | 12.61 12.63 12.63 12.63 12.63 | 12.61-12.63 |  |  |
| Z | urand | 10.80 10.82 11.05 11.26 11.75 | 10.80-12.63 | 92 | 7.3 |
| Z | zero | 12.64 12.63 12.63 12.63 12.63 | 12.63-12.64 |  |  |
| U | rested (B=0) | 4.28 4.28 4.28 4.28 4.28 | 4.28-4.61 |  |  |
| U | urand | 3.83 3.83 3.84 3.84 3.88 | 3.83-4.61 | 27 | 6.2 |
| U | zero | 4.28 4.28 4.28 4.28 4.28 | 4.28-4.61 |  |  |
| V | rested (B=0) | 4.73 4.73 4.73 4.73 4.73 | 4.73-5.46 |  |  |
| V | urand | 4.35 4.35 4.37 4.41 4.42 | 4.35-5.49 | 19 | 3.8 |
| V | zero | 4.73 4.73 4.73 4.73 4.73 | 4.73-5.45 |  |  |

SM clock after the burst (median all-SM clock over launches).

| GEMV | launches | mean clock 100-300 ms, urand / zero | back to max after the burst ends (ms), urand / zero |
|---|---|---|---|
| Y | 12 | 1824 / 1964 | 200 / 0 |
| Z | 12 | 1893 / 1964 | 101 / 0 |
| U | 12 | 1864 / 1964 | 108 / 0 |
| V | 12 | 1878 / 1965 | 106 / 0 |

Idle after the burst (set gvi), back to max after the burst ends (ms): idle after the burst: 106 (12 launches), L2 GEMV (32 MB): 101 (12 launches), HBM GEMV (8 GB): 200 (12 launches), old HBM GEMV (8 GB): 108 (12 launches)

## Script output: gemv_smoke.py, Test 1 (job 25735)

Median [min, max] over launches. TFLOP/s = batches x 64 x 2 x 128 x 256 x 16 / burst seconds. Clocks: all-SM series, MHz.

| GPU | data | quantity | n A | A (new) | n B | B (old) | B/A - 1 (%) | <= 0.5 % |
|---|---|---|---|---|---|---|---|---|
| 52 | urand | TFLOP/s | 6 | 2021 [2004, 2032] | 6 | 2021 [2014, 2026] | +0.00 | PASS |
| 52 | urand | clock 2-38 ms | 6 | 1766 [1755, 1770] | 6 | 1766 [1763, 1770] | -0.02 | PASS |
| 52 | urand | clock 90-100 ms | 6 | 1545 [1523, 1628] | 6 | 1545 [1545, 1583] | -0.00 | PASS |
| 52 | zero | TFLOP/s | 6 | 2243 [2243, 2243] | 6 | 2244 [2243, 2244] | +0.00 | PASS |
| 52 | zero | clock 2-38 ms | 6 | 1852 [1851, 1852] | 6 | 1852 [1851, 1852] | +0.00 | PASS |
| 52 | zero | clock 90-100 ms | 6 | 1851 [1851, 1852] | 6 | 1852 [1851, 1852] | +0.00 | PASS |
| 61 | urand | TFLOP/s | 6 | 1998 [1985, 2010] | 6 | 2005 [1992, 2029] | +0.33 | PASS |
| 61 | urand | clock 2-38 ms | 6 | 1774 [1762, 1776] | 6 | 1775 [1762, 1778] | +0.10 | PASS |
| 61 | urand | clock 90-100 ms | 6 | 1544 [1523, 1553] | 6 | 1540 [1530, 1545] | -0.25 | PASS |
| 61 | zero | TFLOP/s | 6 | 2242 [2241, 2242] | 6 | 2241 [2240, 2243] | -0.01 | PASS |
| 61 | zero | clock 2-38 ms | 6 | 1852 [1852, 1852] | 6 | 1852 [1852, 1852] | -0.00 | PASS |
| 61 | zero | clock 90-100 ms | 6 | 1837 [1836, 1837] | 6 | 1837 [1836, 1837] | -0.00 | PASS |

All medians within 0.5 %: True.
