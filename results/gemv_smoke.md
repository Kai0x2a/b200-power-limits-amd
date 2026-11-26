# GEMV light work after a burst (sets gv_smoke, gv2_smoke) and the MMA-loop A/B check

Question: the light work of the blog is now GEMV, one production operation in two sizes. Does the large GEMV (8 GB W in HBM)
behave like memory-bound work, and the small GEMV (32 MB W in L2) like FFMA? Is any slowdown after a burst caused only by the cap
(the lower SM clock), and not by a kernel that is not memory-bound?
Script: `python analysis/gemv_smoke.py` with `LM_DATA=<dir> LM_TRACES=<dir>/traces JOB_GV=<job> GV_SET=<set>` (jobs below).

## Answer

1. **The first GEMV kernel (V) was not memory-bound.** V reads 4.73-4.82 TB/s, 64-65 % of the HBM read rate (7.36 TB/s, ridge kernel at I = 0).
   Each warp has only one 8 KB row in flight (16 loads), so the rate is set by bytes in flight and latency, and part of that latency
   is in SM cycles. Thus V felt 0.48-0.57 of the clock cut. That loss came from the kernel design, not from HBM.
2. **The TMA-fed GEMV (Y) is memory-bound.** The design is from the ridge kernel: 2 producer threads, a ring of 8 x 16 KB slots,
   4 consumer warps. Y reads 7.45-7.48 TB/s in 20-100 ms windows and 7.37-7.40 TB/s for 1000 ms (100-101 % of 7.36 TB/s).
   Nsight Compute (Y1000): kernel count 7.380 TB, DRAM read 7.38 TB, L2 read hits 800 sectors.
3. **After a 100 ms urand burst, Y feels only 0.07-0.09 of the clock cut.** The clock is 81-90 % of rested and Y is 0.8-1.6 % slower.
   That is less than the HBM copy (0.21 on cayenne, set s3), because Y only reads and has no store traffic.
4. **The small sizes follow the clock fully.** W (ld path) 0.99-1.01 and Z (TMA path) 0.99-1.02 (one cell 1.10, see Limits).
5. **Zero-data control:** GEMV speed is 0.998-1.001 of rested for all four kinds. The zero-data burst does not slow the GEMV.
6. **The MMA loop is unchanged by the GEMV commits** (Test 1). 12 rounds on 2 boards: all medians within 0.18 %.

Recommendation for the blog: use Y (large) and Z (small) as the two GEMV sizes. Y is the memory-bound case (about 8 % of the clock cut).
Z is the clock-bound case (100 %). V and W stay in the kernel only for comparison.

## Two new findings

- **The large GEMV alone triggers the power cap.** A rested Y with no burst sets 0x4 (SW power cap) within 50 ms. The SM clock falls to
  about 1750 MHz by 100 ms and to 1522-1552 MHz after 500-1000 ms, while the Y rate stays at 7.38-7.48 TB/s. The rested Y windows
  therefore have a median clock of 1900-1927 MHz, not 1965 MHz. The ratios use these rested windows as the reference.
- **With one global read order, long phases hit in L2.** In V, W and the copy C, all CTAs walk the same addresses in one global order.
  After about 100-300 ms the CTAs drift into convoys: a slow CTA reads rows that a faster CTA has just brought into L2. Then the counted rate
  rises above the HBM rate: C1000 gives 9.9 TB/s (read + write), Y1000 with the global order 10.1-10.3 TB/s. Nsight Compute (Y1000, global order):
  count 10.2 TB, DRAM read only 4.90 TB, L2 read hits 1.98 TB. The copy is already inflated in the 50-100 ms window (6.48 vs 5.88 TB/s
  at 0-20 ms in job lorvm2). Set s3 used C only at 0-20 and 20-50 ms. Y and Z do not have this problem: each CTA owns its own 1/n of W.
  Not checked: the effect on earlier sets that used C in windows longer than about 100 ms.

## Machines and cost

Cloud GPU VMs (Lor), 2 x NVIDIA B200 each, image nvidia/cuda:13.1.0-devel-ubuntu24.04. The cayenne B200s were down.
All boards: power limit 1000 W, max SM clock 1965 MHz, 148 SMs, driver 620.70.06 (the same as cayenne). Binaries built on cayenne
(CUDA 13.1, nvcc V13.1.115) and copied to the VM.

| job | VM | boards (bus) | clock-domain map | what | time, cost |
|---|---|---|---|---|---|
| lorvm | sbx_01M8BF2DMN33QTFGZ6KNHZ8Y0Y | 75, 76 | dom2 measured: both A | dom2, Test 1 (commit 9956715), gv_smoke | 0.17 h, about $2.3 |
| lorvm2 | sbx_01M8BGAH9P6JSPMYTMVF5TFTVA | 75, 76 | A (LM_DOMS=A) | Test 1 (Y/Z commit), gv2_smoke, gv_ref, length sweep, Nsight | 0.30 h, about $4.1 |
| lorvm3 | sbx_01M8BHDFMFC6HAQCTD6KRSBTNK | 52, 62 | 52: B (table), 62: A (LM_DOMS, not measured) | Test 1, 12 rounds | 0.07 h, about $0.9 |

Total about $7.3. Raw data: `/scratch/garv901/b200pl/data_lorvm`, `data_lorvm2` (with `ncu_*.txt`, `len_*.jsonl`), `data_lorvm3`.
The domain map is used only for the tracer SMs and the per-domain series. This report uses the all-SM series. On boards 52/62 both
binaries used the same map, so the A/B comparison is fair.

## Kernel changes (`kernel/burst.cu`, `kernel/common.cuh`)

- `common.cuh`: `LM_DOMS=A|B` selects the clock-domain table for a bus that is not in the table (host code only; SASS unchanged).
- `burst.cu`: phases `Y` and `Z` (TMA-fed GEMV, 8 GB and 32 MB; `kernel/README.md`). x moved from smem 128 KB to 48 KB.
  The time read of the worker loop is warp-uniform (`gt_w`). Before, the lanes of one warp could disagree on the phase at an edge; the GEMV kinds use full-warp shuffles.
- The phase end of Y/Z: each producer publishes its next tile and waits until its consumers have left the phase. (The first version
  without this wait hung: a producer could start the next window and overwrite the record before a slow consumer read it.)
- Set `gv2_smoke` in `harness/configs.py`: gv_smoke rows for V, W, Y, Z plus a rested 1000 ms row of each (`gvl`).

## Test 1: MMA loop, new vs old binary

- A = `build/burst` of this branch. B = `build/burst` of 653c5c9 (before GEMV) with the same host-only LM_DOMS change (its SASS is identical
  to 653c5c9). Rows t2a n=148 pat=G50,H100,G150 gap=sparse, urand and zero, order A B B A ..., both GPUs at the same time.
- SASS: the UTCHMMA issue loop is the same instruction sequence in A and B; only register numbers differ. A few scalar instructions after the commit are in a different order.
- lorvm (9956715, 6 rounds): all 12 medians within 0.39 %.
- lorvm2 (Y/Z commit, 6 rounds, boards 75/76): 11 of 12 within 0.07 %. The 90-100 ms urand clock of board 76 was +2.0 % (A 1492 [1463, 1522],
  B 1522 [1492, 1545] MHz; the ranges overlap). TFLOP/s -0.04 %.
- lorvm3 (same binaries, 12 rounds, boards 52/62): **all 12 medians within 0.18 %** (90-100 ms clock +0.11 % and 0.00 %). Thus the +2.0 %
  was noise of the late clock, not a code effect.

## Test 2: share of the clock cut felt, (1 - speed) / (1 - c), after a 100 ms urand burst (job lorvm2, set gv2_smoke)

| GEMV | W in | path | rested rate (TB/s) | 0-20 ms | 20-50 ms | 50-100 ms |
|---|---|---|---|---|---|---|
| V | HBM 8 GB | ld, 1 row / warp | 4.73-4.78 | 0.57, 0.57 | 0.56, 0.56 | 0.53, 0.48 |
| Y | HBM 8 GB | TMA ring | 7.45-7.48 | 0.08, 0.07 | 0.09, 0.08 | 0.09, 0.07 |
| W | L2 32 MB | ld, 1 row / warp | 8.26-8.28 | 1.00, 1.01 | 1.00, 1.00 | 0.99, 1.01 |
| Z | L2 32 MB | TMA ring | 12.65-12.70 | 1.00, 1.00 | 0.99, 1.01 | 1.10, 1.02 |

Values: board 75, board 76. Clock c (all SMs, time mean in the window, vs the rested window): 0.81-0.83 at 0-20 ms, 0.81-0.88 at 20-50 ms,
0.88-0.95 at 50-100 ms. Speed of Y after the burst: 0.984-0.992. The first job (lorvm, commit 9956715) gave the same V and W values
(V 0.48-0.56, W 0.99-1.01).

## Limits

- 3 launches per cell, 2 boards. Z 50-100 ms on board 75 (1.10) has c = 0.93 and a wide range; a small 1 - c magnifies noise.
- The rested Y reference is itself under the cap (median clock 1900-1927 MHz); a reference at 1965 MHz would give a slightly larger c cut.
- The VM boards are not the cayenne boards. The same driver and power limit, but no cayenne rerun.

## Script output: job lorvm2 (set gv2_smoke)
## Test 2: set gv2_smoke (job lorvm2)

HBM reference: rested copy (bytes read + written per second), GB/s.

| GPU | C 0-20 ms | C 20-50 ms | C 50-100 ms | C 1000 ms |
|---|---|---|---|---|
| 75 | 5883 [5882, 5884] | 5875 [5874, 5875] | 6476 [6462, 6484] | 9928 [9925, 9934] |
| 76 | 5884 [5884, 5885] | 5876 [5876, 5876] | 6489 [6486, 6499] | 9857 [9857, 9858] |

Rested GEMV rate (B=0), GB/s of W read.

| GPU | GEMV | n | 0-20 ms | 20-50 ms | 50-100 ms | rested clock MHz |
|---|---|---|---|---|---|---|
| 75 | V | 3 | 4733 [4732, 4734] | 4732 [4730, 4732] | 4771 [4770, 4772] | 1966 [1966, 1966] |
| 75 | W | 3 | 8261 [8261, 8262] | 8269 [8269, 8274] | 8273 [8271, 8273] | 1965 [1965, 1965] |
| 75 | Y | 3 | 7479 [7477, 7483] | 7469 [7468, 7471] | 7448 [7445, 7449] | 1900 [1898, 1909] |
| 75 | Z | 3 | 1.265e+04 [1.265e+04, 1.266e+04] | 1.268e+04 [1.268e+04, 1.269e+04] | 1.269e+04 [1.269e+04, 1.269e+04] | 1965 [1965, 1965] |
| 76 | V | 3 | 4737 [4737, 4737] | 4737 [4737, 4737] | 4777 [4775, 4777] | 1965 [1965, 1965] |
| 76 | W | 3 | 8269 [8268, 8269] | 8276 [8276, 8276] | 8276 [8276, 8276] | 1964 [1964, 1964] |
| 76 | Y | 3 | 7479 [7479, 7480] | 7470 [7467, 7473] | 7455 [7454, 7457] | 1927 [1926, 1929] |
| 76 | Z | 3 | 1.266e+04 [1.266e+04, 1.267e+04] | 1.269e+04 [1.268e+04, 1.269e+04] | 1.27e+04 [1.27e+04, 1.27e+04] | 1964 [1964, 1964] |

After a 100 ms burst on 148 SMs vs rested. speed = work / rested work in the same window; c = clock / rested clock; felt = (1 - speed) / (1 - c). Medians over launches.

| GPU | GEMV | burst data | window | n | speed | clock c | (1 - speed) / (1 - c) |
|---|---|---|---|---|---|---|---|
| 75 | V | urand | 0-20 | 3 | 0.893 [0.8927, 0.8963] | 0.8129 [0.8123, 0.8158] | 0.57 |
| 75 | V | urand | 20-50 | 3 | 0.8971 [0.8931, 0.9339] | 0.8175 [0.8112, 0.8762] | 0.56 |
| 75 | V | urand | 50-100 | 3 | 0.9373 [0.9034, 0.9456] | 0.8812 [0.8273, 0.8993] | 0.53 |
| 75 | V | zero | 0-20 | 3 | 1 [1, 1.001] | 1 [1, 1] | n/a (c >= 0.99) |
| 75 | V | zero | 20-50 | 3 | 1 [1, 1.001] | 0.9985 [0.9984, 0.9985] | n/a (c >= 0.99) |
| 75 | V | zero | 50-100 | 3 | 1 [1, 1] | 0.9999 [0.9999, 1] | n/a (c >= 0.99) |
| 75 | W | urand | 0-20 | 3 | 0.8196 [0.8168, 0.8198] | 0.8194 [0.8174, 0.8198] | 1.00 |
| 75 | W | urand | 20-50 | 3 | 0.8812 [0.8133, 0.8912] | 0.8812 [0.8167, 0.891] | 1.00 |
| 75 | W | urand | 50-100 | 3 | 0.955 [0.8308, 0.9721] | 0.9546 [0.8359, 0.9712] | 0.99 |
| 75 | W | zero | 0-20 | 3 | 1.001 [1.001, 1.001] | 1.001 [1.001, 1.001] | n/a (c >= 0.99) |
| 75 | W | zero | 20-50 | 3 | 1 [1, 1] | 1 [1, 1] | n/a (c >= 0.99) |
| 75 | W | zero | 50-100 | 3 | 0.9998 [0.9997, 0.9998] | 0.9991 [0.9991, 0.9991] | n/a (c >= 0.99) |
| 75 | Y | urand | 0-20 | 3 | 0.9863 [0.9853, 0.9867] | 0.8188 [0.8129, 0.8241] | 0.08 |
| 75 | Y | urand | 20-50 | 3 | 0.9836 [0.9795, 0.9845] | 0.8142 [0.8121, 0.8246] | 0.09 |
| 75 | Y | urand | 50-100 | 3 | 0.9903 [0.9844, 0.9915] | 0.8966 [0.88, 0.9133] | 0.09 |
| 75 | Y | zero | 0-20 | 3 | 0.9994 [0.999, 0.9996] | 1 [1, 1] | n/a (c >= 0.99) |
| 75 | Y | zero | 20-50 | 3 | 0.9988 [0.9988, 0.9997] | 1 [0.9834, 1] | n/a (c >= 0.99) |
| 75 | Y | zero | 50-100 | 3 | 0.9993 [0.9985, 1] | 0.995 [0.9865, 1.01] | n/a (c >= 0.99) |
| 75 | Z | urand | 0-20 | 3 | 0.8194 [0.7979, 0.8201] | 0.8197 [0.798, 0.8201] | 1.00 |
| 75 | Z | urand | 20-50 | 3 | 0.8166 [0.8162, 0.8181] | 0.8156 [0.8152, 0.8181] | 0.99 |
| 75 | Z | urand | 50-100 | 3 | 0.9193 [0.9113, 0.9595] | 0.9267 [0.9107, 0.9592] | 1.10 |
| 75 | Z | zero | 0-20 | 3 | 1 [1, 1.001] | 1.001 [1.001, 1.001] | n/a (c >= 0.99) |
| 75 | Z | zero | 20-50 | 3 | 0.9993 [0.999, 0.9994] | 0.9985 [0.9985, 0.9985] | n/a (c >= 0.99) |
| 75 | Z | zero | 50-100 | 3 | 0.9999 [0.9997, 1] | 1 [1, 1] | n/a (c >= 0.99) |
| 76 | V | urand | 0-20 | 3 | 0.9024 [0.9024, 0.9025] | 0.828 [0.8278, 0.8281] | 0.57 |
| 76 | V | urand | 20-50 | 3 | 0.9241 [0.9044, 0.9284] | 0.8633 [0.8306, 0.871] | 0.56 |
| 76 | V | urand | 50-100 | 3 | 0.9733 [0.9091, 0.9858] | 0.9448 [0.8378, 0.9688] | 0.48 |
| 76 | V | zero | 0-20 | 3 | 0.9996 [0.9995, 0.9997] | 0.9996 [0.9996, 0.9996] | n/a (c >= 0.99) |
| 76 | V | zero | 20-50 | 3 | 0.9997 [0.9996, 0.9997] | 0.9995 [0.9995, 0.9995] | n/a (c >= 0.99) |
| 76 | V | zero | 50-100 | 3 | 1 [0.9999, 1] | 0.9995 [0.9995, 0.9995] | n/a (c >= 0.99) |
| 76 | W | urand | 0-20 | 3 | 0.8191 [0.819, 0.8256] | 0.8204 [0.8203, 0.83] | 1.01 |
| 76 | W | urand | 20-50 | 3 | 0.8331 [0.8296, 0.8866] | 0.8335 [0.8301, 0.8873] | 1.00 |
| 76 | W | urand | 50-100 | 3 | 0.9502 [0.9476, 0.9745] | 0.9508 [0.9481, 0.9749] | 1.01 |
| 76 | W | zero | 0-20 | 3 | 0.9991 [0.9991, 1.001] | 1 [1, 1.001] | n/a (c >= 0.99) |
| 76 | W | zero | 20-50 | 3 | 0.9987 [0.9987, 1] | 0.9997 [0.9997, 1] | n/a (c >= 0.99) |
| 76 | W | zero | 50-100 | 3 | 0.9987 [0.9987, 1] | 0.9997 [0.9997, 1] | n/a (c >= 0.99) |
| 76 | Y | urand | 0-20 | 3 | 0.9875 [0.9869, 0.9885] | 0.8298 [0.8282, 0.8355] | 0.07 |
| 76 | Y | urand | 20-50 | 3 | 0.9876 [0.9869, 0.989] | 0.8348 [0.8277, 0.8394] | 0.08 |
| 76 | Y | urand | 50-100 | 3 | 0.9922 [0.9912, 0.9923] | 0.8943 [0.8882, 0.895] | 0.07 |
| 76 | Y | zero | 0-20 | 3 | 0.9993 [0.9989, 0.9999] | 0.9997 [0.9997, 0.9998] | n/a (c >= 0.99) |
| 76 | Y | zero | 20-50 | 3 | 0.9988 [0.9987, 0.999] | 0.9929 [0.9879, 0.9996] | n/a (c >= 0.99) |
| 76 | Y | zero | 50-100 | 3 | 0.9994 [0.9992, 0.9995] | 0.9877 [0.9872, 1.009] | 0.05 |
| 76 | Z | urand | 0-20 | 3 | 0.8281 [0.8207, 0.8281] | 0.8286 [0.8208, 0.8287] | 1.00 |
| 76 | Z | urand | 20-50 | 3 | 0.8563 [0.85, 0.8957] | 0.857 [0.8509, 0.8961] | 1.01 |
| 76 | Z | urand | 50-100 | 3 | 0.9507 [0.946, 0.9602] | 0.9517 [0.9462, 0.9609] | 1.02 |
| 76 | Z | zero | 0-20 | 3 | 0.9992 [0.9987, 1] | 1 [1, 1.001] | n/a (c >= 0.99) |
| 76 | Z | zero | 20-50 | 3 | 0.9986 [0.998, 0.9994] | 0.9997 [0.9997, 1] | n/a (c >= 0.99) |
| 76 | Z | zero | 50-100 | 3 | 0.9984 [0.9983, 0.9998] | 0.9997 [0.9996, 1] | n/a (c >= 0.99) |

Plain pattern G50,H100,<X>150 (gvp, gap=sparse): GEMV rate over the 150 ms after the burst, GB/s; urand / zero.


Rested 1000 ms rows (gvl): GEMV rate, GB/s of W read. HBM reads stream at about 7360 GB/s (ridge kernel, I = 0, results/ridge.md).

| GPU | GEMV | n | GB/s | share of 7360 GB/s |
|---|---|---|---|---|
| 75 | V | 3 | 5612 [5611, 5612] | 76 % |
| 75 | W | 3 | 8271 [8271, 8272] | 112 % |
| 75 | Y | 3 | 7370 [7369, 7372] | 100 % |
| 75 | Z | 3 | 1.271e+04 [1.271e+04, 1.271e+04] | 173 % |
| 76 | V | 3 | 5608 [5607, 5609] | 76 % |
| 76 | W | 3 | 8269 [8268, 8269] | 112 % |
| 76 | Y | 3 | 7400 [7398, 7402] | 101 % |
| 76 | Z | 3 | 1.271e+04 [1.27e+04, 1.271e+04] | 173 % |

## Script output: job lorvm2, Test 1 (6 rounds)

Median [min, max] over launches. TFLOP/s = batches x 64 x 2 x 128 x 256 x 16 / burst seconds. Clocks: all-SM series, MHz.

| GPU | data | quantity | n A | A (new) | n B | B (old) | B/A - 1 (%) | <= 0.5 % |
|---|---|---|---|---|---|---|---|---|
| 75 | urand | TFLOP/s | 6 | 1936 [1930, 1938] | 6 | 1935 [1929, 1941] | -0.05 | PASS |
| 75 | urand | clock 2-38 ms | 6 | 1720 [1716, 1722] | 6 | 1721 [1719, 1723] | +0.07 | PASS |
| 75 | urand | clock 90-100 ms | 6 | 1507 [1502, 1532] | 6 | 1507 [1440, 1508] | +0.00 | PASS |
| 75 | zero | TFLOP/s | 6 | 2235 [2235, 2235] | 6 | 2235 [2235, 2235] | -0.00 | PASS |
| 75 | zero | clock 2-38 ms | 6 | 1845 [1845, 1845] | 6 | 1845 [1845, 1845] | +0.00 | PASS |
| 75 | zero | clock 90-100 ms | 6 | 1845 [1845, 1845] | 6 | 1845 [1845, 1845] | +0.00 | PASS |
| 76 | urand | TFLOP/s | 6 | 1941 [1927, 1987] | 6 | 1940 [1934, 1950] | -0.04 | PASS |
| 76 | urand | clock 2-38 ms | 6 | 1708 [1706, 1710] | 6 | 1709 [1708, 1712] | +0.04 | PASS |
| 76 | urand | clock 90-100 ms | 6 | 1492 [1463, 1522] | 6 | 1522 [1492, 1545] | +2.00 | FAIL |
| 76 | zero | TFLOP/s | 6 | 2236 [2236, 2236] | 6 | 2236 [2236, 2236] | +0.00 | PASS |
| 76 | zero | clock 2-38 ms | 6 | 1845 [1845, 1845] | 6 | 1845 [1845, 1845] | +0.00 | PASS |
| 76 | zero | clock 90-100 ms | 6 | 1845 [1845, 1845] | 6 | 1845 [1845, 1845] | +0.00 | PASS |

All medians within 0.5 %: False.

## Script output: job lorvm3, Test 1 (12 rounds)

Median [min, max] over launches. TFLOP/s = batches x 64 x 2 x 128 x 256 x 16 / burst seconds. Clocks: all-SM series, MHz.

| GPU | data | quantity | n A | A (new) | n B | B (old) | B/A - 1 (%) | <= 0.5 % |
|---|---|---|---|---|---|---|---|---|
| 52 | urand | TFLOP/s | 12 | 1941 [1932, 1948] | 12 | 1940 [1932, 1957] | -0.09 | PASS |
| 52 | urand | clock 2-38 ms | 12 | 1719 [1715, 1722] | 12 | 1722 [1717, 1726] | +0.18 | PASS |
| 52 | urand | clock 90-100 ms | 12 | 1499 [1498, 1545] | 12 | 1500 [1498, 1515] | +0.11 | PASS |
| 52 | zero | TFLOP/s | 12 | 2235 [2234, 2235] | 12 | 2235 [2234, 2235] | +0.00 | PASS |
| 52 | zero | clock 2-38 ms | 12 | 1844 [1843, 1844] | 12 | 1844 [1844, 1844] | +0.01 | PASS |
| 52 | zero | clock 90-100 ms | 12 | 1843 [1843, 1843] | 12 | 1843 [1843, 1843] | +0.00 | PASS |
| 62 | urand | TFLOP/s | 12 | 1939 [1933, 1946] | 12 | 1939 [1932, 1948] | -0.00 | PASS |
| 62 | urand | clock 2-38 ms | 12 | 1710 [1703, 1718] | 12 | 1712 [1709, 1718] | +0.10 | PASS |
| 62 | urand | clock 90-100 ms | 12 | 1508 [1492, 1523] | 12 | 1508 [1492, 1515] | +0.00 | PASS |
| 62 | zero | TFLOP/s | 12 | 2235 [2235, 2235] | 12 | 2235 [2235, 2235] | +0.00 | PASS |
| 62 | zero | clock 2-38 ms | 12 | 1845 [1845, 1845] | 12 | 1845 [1845, 1845] | +0.00 | PASS |
| 62 | zero | clock 90-100 ms | 12 | 1845 [1845, 1845] | 12 | 1845 [1845, 1845] | +0.00 | PASS |

All medians within 0.5 %: True.

## Script output: job lorvm (commit 9956715, set gv_smoke)
## Test 1: MMA loop, new (A) vs old (B) burst binary (job lorvm)

Median [min, max] over launches. TFLOP/s = batches x 64 x 2 x 128 x 256 x 16 / burst seconds. Clocks: all-SM series, MHz.

| GPU | data | quantity | n A | A (new) | n B | B (old) | B/A - 1 (%) | <= 0.5 % |
|---|---|---|---|---|---|---|---|---|
| 75 | urand | TFLOP/s | 6 | 1966 [1955, 1967] | 6 | 1963 [1961, 1970] | -0.15 | PASS |
| 75 | urand | clock 2-38 ms | 6 | 1717 [1716, 1722] | 6 | 1717 [1716, 1721] | -0.00 | PASS |
| 75 | urand | clock 90-100 ms | 6 | 1536 [1525, 1546] | 6 | 1536 [1521, 1546] | +0.00 | PASS |
| 75 | zero | TFLOP/s | 6 | 2235 [2235, 2235] | 6 | 2235 [2235, 2235] | -0.00 | PASS |
| 75 | zero | clock 2-38 ms | 6 | 1845 [1845, 1845] | 6 | 1845 [1845, 1845] | -0.00 | PASS |
| 75 | zero | clock 90-100 ms | 6 | 1845 [1845, 1845] | 6 | 1845 [1844, 1845] | +0.00 | PASS |
| 76 | urand | TFLOP/s | 6 | 1907 [1903, 1913] | 6 | 1909 [1906, 1911] | +0.14 | PASS |
| 76 | urand | clock 2-38 ms | 6 | 1689 [1688, 1691] | 6 | 1688 [1687, 1691] | -0.06 | PASS |
| 76 | urand | clock 90-100 ms | 6 | 1489 [1483, 1500] | 6 | 1495 [1466, 1500] | +0.39 | PASS |
| 76 | zero | TFLOP/s | 6 | 2234 [2234, 2234] | 6 | 2234 [2234, 2234] | +0.00 | PASS |
| 76 | zero | clock 2-38 ms | 6 | 1844 [1844, 1845] | 6 | 1844 [1844, 1844] | -0.00 | PASS |
| 76 | zero | clock 90-100 ms | 6 | 1844 [1844, 1844] | 6 | 1844 [1844, 1844] | -0.00 | PASS |

All medians within 0.5 %: True.

## Test 2: set gv_smoke (job lorvm)

HBM reference: rested copy (bytes read + written per second), GB/s.

| GPU | C 0-20 ms | C 20-50 ms | C 50-100 ms | C 1000 ms |
|---|---|---|---|---|
| 75 | 5895 [5895, 5896] | 5885 [5884, 5886] | 6076 [6075, 6080] | 9886 [9886, 9888] |
| 76 | 5895 [5895, 5895] | 5885 [5885, 5885] | 6087 [6084, 6096] | 9916 [9906, 9920] |

Rested GEMV rate (B=0), GB/s of W read.

| GPU | GEMV | n | 0-20 ms | 20-50 ms | 50-100 ms | rested clock MHz |
|---|---|---|---|---|---|---|
| 75 | V | 3 | 4795 [4795, 4796] | 4794 [4794, 4794] | 4813 [4812, 4813] | 1964 [1964, 1964] |
| 75 | W | 3 | 8467 [8465, 8468] | 8475 [8474, 8475] | 8475 [8473, 8475] | 1964 [1964, 1964] |
| 76 | V | 3 | 4794 [4794, 4794] | 4793 [4793, 4793] | 4818 [4817, 4818] | 1964 [1964, 1964] |
| 76 | W | 3 | 8469 [8469, 8470] | 8474 [8474, 8474] | 8475 [8474, 8475] | 1964 [1963, 1964] |

After a 100 ms burst on 148 SMs vs rested. speed = work / rested work in the same window; c = clock / rested clock; felt = (1 - speed) / (1 - c). Medians over launches.

| GPU | GEMV | burst data | window | n | speed | clock c | (1 - speed) / (1 - c) |
|---|---|---|---|---|---|---|---|
| 75 | V | urand | 0-20 | 3 | 0.9096 [0.9072, 0.9099] | 0.8353 [0.8315, 0.8357] | 0.55 |
| 75 | V | urand | 20-50 | 3 | 0.9479 [0.9361, 0.9517] | 0.8994 [0.8812, 0.9054] | 0.52 |
| 75 | V | urand | 50-100 | 3 | 0.9822 [0.979, 0.9862] | 0.9631 [0.9574, 0.9706] | 0.48 |
| 75 | V | zero | 0-20 | 3 | 0.9998 [0.9998, 0.9998] | 0.9998 [0.9998, 0.9998] | n/a (c >= 0.99) |
| 75 | V | zero | 20-50 | 3 | 0.9998 [0.9998, 0.9998] | 0.9999 [0.9999, 0.9999] | n/a (c >= 0.99) |
| 75 | V | zero | 50-100 | 3 | 0.9999 [0.9996, 1] | 0.9999 [0.9998, 0.9999] | n/a (c >= 0.99) |
| 75 | W | urand | 0-20 | 3 | 0.8388 [0.8238, 0.8452] | 0.8398 [0.8248, 0.846] | 1.01 |
| 75 | W | urand | 20-50 | 3 | 0.8815 [0.8384, 0.8899] | 0.8819 [0.839, 0.8902] | 1.00 |
| 75 | W | urand | 50-100 | 3 | 0.9718 [0.9089, 0.9806] | 0.9718 [0.9092, 0.9807] | 1.00 |
| 75 | W | zero | 0-20 | 3 | 1 [1, 1] | 1.001 [1.001, 1.001] | n/a (c >= 0.99) |
| 75 | W | zero | 20-50 | 3 | 0.9998 [0.9997, 0.9998] | 0.9999 [0.9998, 0.9999] | n/a (c >= 0.99) |
| 75 | W | zero | 50-100 | 3 | 0.9998 [0.9997, 0.9998] | 0.9999 [0.9998, 0.9999] | n/a (c >= 0.99) |
| 76 | V | urand | 0-20 | 3 | 0.8926 [0.8885, 0.8957] | 0.8094 [0.8019, 0.8132] | 0.56 |
| 76 | V | urand | 20-50 | 3 | 0.891 [0.8893, 0.916] | 0.8059 [0.8014, 0.8464] | 0.56 |
| 76 | V | urand | 50-100 | 3 | 0.9398 [0.9169, 0.9584] | 0.8895 [0.852, 0.9151] | 0.55 |
| 76 | V | zero | 0-20 | 3 | 0.9999 [0.9997, 1] | 1 [1, 1] | n/a (c >= 0.99) |
| 76 | V | zero | 20-50 | 3 | 1 [0.9999, 1] | 1 [0.9999, 1] | n/a (c >= 0.99) |
| 76 | V | zero | 50-100 | 3 | 0.9999 [0.9998, 1] | 1 [0.9999, 1] | n/a (c >= 0.99) |
| 76 | W | urand | 0-20 | 3 | 0.8155 [0.809, 0.82] | 0.8159 [0.8096, 0.8203] | 1.00 |
| 76 | W | urand | 20-50 | 3 | 0.8632 [0.8201, 0.892] | 0.8634 [0.8206, 0.892] | 1.00 |
| 76 | W | urand | 50-100 | 3 | 0.9689 [0.8783, 0.9699] | 0.9684 [0.8805, 0.97] | 0.99 |
| 76 | W | zero | 0-20 | 3 | 1 [1, 1] | 1 [1, 1] | n/a (c >= 0.99) |
| 76 | W | zero | 20-50 | 3 | 1 [1, 1] | 1 [1, 1] | n/a (c >= 0.99) |
| 76 | W | zero | 50-100 | 3 | 1 [1, 1] | 1 [1, 1] | n/a (c >= 0.99) |

Plain pattern G50,H100,<X>150 (gvp, gap=sparse): GEMV rate over the 150 ms after the burst, GB/s; urand / zero.

| GPU | GEMV | urand GB/s | zero GB/s | urand / zero |
|---|---|---|---|---|
| 75 | V | 4736 [4717, 4736] | 4869 [4868, 4870] | 0.973 |
| 75 | W | 8041 [7777, 8071] | 8471 [8471, 8471] | 0.949 |
| 76 | V | 4541 [4506, 4633] | 4863 [4863, 4864] | 0.934 |
| 76 | W | 7720 [7686, 7813] | 8472 [8472, 8473] | 0.911 |
