# GEMV light work after a burst (set gv_smoke) and the MMA-loop A/B check (job lorvm)

Question: the light work of the blog is now GEMV, one production operation in two sizes. Does the large GEMV (V, 8 GB W in HBM) behave like
the HBM copy, and the small GEMV (W, 32 MB W in L2) like FFMA? And does the GEMV commit (9956715) change the MMA loop?
Script: `python analysis/gemv_smoke.py` (`LM_DATA=/scratch/$USER/b200pl/data_lorvm LM_TRACES=/scratch/$USER/b200pl/data_lorvm/traces`).

## Machine

- Cloud GPU VM (Lor), 2 x NVIDIA B200 (sandbox sbx_01M8BF2DMN33QTFGZ6KNHZ8Y0Y), 8 host cores visible, image nvidia/cuda:13.1.0-devel-ubuntu24.04.
  The cayenne B200s were down. Run 2026-11-26 08:20:54-08:31:23 UTC (0.17 h), about $2.3 (2 x $6.25/h GPU + 16 vCPU + 64 GiB).
- Buses 00000000:75:00.0 and 00000000:76:00.0 (boards `75`, `76`). Power limit 1000 W (max 1000 W), max SM clock 1965 MHz,
  148 SMs, driver 620.70.06 (the same driver as cayenne).
- Binaries built on cayenne with CUDA 13.1 (nvcc V13.1.115, as for all earlier results) and copied to the VM.
- Raw data (jsonl, cfg, err, traces, nvml dumps, logs, `nvidia-smi -q`): `/scratch/garv901/b200pl/data_lorvm/` (archive `data_lorvm.tar.xz`).

## Clock-domain map

- Set dom2 (`build/clock_domains`, job `lorvm_dom`) on both boards: 8 disjoint domains, 148 of 148 SMs, sizes 16-20. Both boards are **variant A**
  (the same map as boards 9D and C3). `analysis/clock_domains.py` with `JOB_DOM=lorvm_dom` gives the check.
- `kernel/common.cuh` now takes `LM_DOMS=A|B` for a bus that is not in its table (host code only). The jobs below used `LM_DOMS=A`.
  The SASS of `build/burst` is identical with and without this change (cuobjdump -sass, addresses removed), for the new and for the old source.

## Test 1: MMA loop, new vs old binary

- A = `build/burst` at 9956715 + LM_DOMS. B = `build/burst` at 653c5c9 + the same host-only LM_DOMS change (the old source exits on an unknown bus).
- Rows: t2a n=148 pat=G50,H100,G150 gap=sparse, urand and zero. 6 rounds per GPU, one launch of each data per invocation, order A B B A A B ...
  (ABBA, not strict ABAB), both GPUs at the same time.
- **Pass.** All 12 medians agree within 0.5 % (largest: +0.39 %, board 76, urand 90-100 ms clock; the ranges overlap). Burst TFLOP/s: 0.15 % or less.

## Test 2: gv_smoke

- Rested GEMV rate (B=0): V = 4.79-4.82 TB/s of W read, W = 8.47 TB/s. As a reference, a rested HBM copy in the same windows
  (set gv_ref, 3 launches, not in harness/configs.py; cfg in the data directory) moves 5.9-6.1 TB/s (read + write).
  Thus, V reaches about 80 % of the copy rate in the same windows, and about 65 % of the 7.35 TB/s long-copy rate of `results/ridge.md`.
- After a 100 ms urand burst, the clock is 81-84 % of rested at 0-20 ms (s3 on cayenne: about 85 %).
- **W follows the clock fully**: (1 - speed) / (1 - c) = 0.99-1.01 in all windows on both boards. This agrees with the prediction (like FFMA).
- **V does not behave like the HBM copy.** V feels 0.48-0.56 of the clock cut (board 75: 0.55 / 0.52 / 0.48; board 76: 0.56 / 0.56 / 0.55).
  The copy felt 0.21 on cayenne (s3, `results/hbm_clock.md`). The prediction "a large GEMV gives the copy result" is not supported for this kernel.
  A possible cause (not tested): V is below the HBM rate even when rested, so part of its time is SM work (issue, FMA, shuffle reduce, the
  16-load-per-row limit on bytes in flight per warp), and that part follows the SM clock.
- Zero-data control: speed and clock are 0.9996-1.001 of rested for V and W. The zero-data burst does not slow the GEMV.
- Each cell has 3 launches per board; all launches had reset_ok. 2 boards only.

Not resolved: the rested 1000 ms copy row of gv_ref gives 9.9 TB/s (read + write). This is above the HBM peak, so that number cannot be
DRAM traffic only. I did not find the cause, and the report does not use that row. The windowed copy rows (5.9 TB/s) agree with cayenne.

## Script output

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

Rested GEMV rate (B=0), GB/s of W read. V share = V rate / rested copy rate in the same window (gv_ref).

| GPU | GEMV | n | 0-20 ms | 20-50 ms | 50-100 ms | rested clock MHz |
|---|---|---|---|---|---|---|
| 75 | V | 3 | 4795 [4795, 4796] (81 %) | 4794 [4794, 4794] (81 %) | 4813 [4812, 4813] (79 %) | 1964 [1964, 1964] |
| 75 | W | 3 | 8467 [8465, 8468] | 8475 [8474, 8475] | 8475 [8473, 8475] | 1964 [1964, 1964] |
| 76 | V | 3 | 4794 [4794, 4794] (81 %) | 4793 [4793, 4793] (81 %) | 4818 [4817, 4818] (79 %) | 1964 [1964, 1964] |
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
