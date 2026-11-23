# Per-tile timestamps in the ridge kernel: loads in flight, load time, producer wait (B200, bf16)

Question (phase C of `results/ridge_below.md`): the ridge kernel has a per-SM floor of about 430-440 SM cycles per 16 KB
TMA tile at n = 8-64 SMs. How many loads are really in flight, how long does a load take under full load, and does the
producer thread wait on the ring (empty barrier) or spend its time issuing?

- Kernel: `kernel/ridge/tile_timestamps.cu` (build `build/ridge/tile_timestamps`), a copy of `kernel/ridge/producer_variants.cu` with the key `ts=`.
- Sets: `harness/configs.py` (`bxts_smoke`, `bxts`, `bxts_ref`; seeds 650, 660, 670). Script: `analysis/ridge_below_ts.py`.
- Data: the rows `bxts*_<job>_r*.jsonl` in `LM_DATA` (jobs 25142, 25146, 25151;
  `LM_DATA=<your data dir> JOB_BXTS=25151 JOB_BXTS_REF=25151 python3 ridge_below_ts.py`). With `LM_OUT` set, the kernel
  also writes the raw sample records of 2 blocks per row to `$LM_TRACES/<job>/ts_*.bin` (8 x u64 per record).
- The mechanism and the fix are summarized in `results/ridge_below.md`.

## Answer

1. **The ring is not full at n = 32.** About 3 loads are in flight (2.8-2.95 counted, 3.4-4.0 by Little), not 12.
   The load time (consumer sees the tile complete minus the producer before issue) is about 1800-2100 cycles, not 5300.
   The 12-slot ring is mostly empty: the prediction "12 in flight, 5300 cycles" is wrong for n = 32.
2. **The producer thread does not wait on the empty barrier at n = 32; it spends its time in the issue path.** The empty
   wait is 55-80 cycles (10-14 % of the time between tiles; this is the cost of a try_wait that passes at once). The
   issue (timer read, address math and expect_tx, TMA instruction) is about 300 cycles = 53-56 % of the time between
   tiles. This points to the issue path as the limit at n = 32. It is not a direct proof (see the caveat below).
3. **Where the HBM load is high (n = 148, zero data), the picture changes.** 7.3-8.6 loads in flight (histogram 5-11,
   never 12), load time 5900-7200 cycles (3.2-3.9 us), producer empty wait 29-49 % of the time. The ring is partly full,
   and the rate is the HBM bandwidth (610-647 cycles per tile). The ts overhead is only 0.15-0.4 % in these rows.
4. **The ts = 1 code is not cheap where the producer is the limit.** The rate falls by 17-21 % at n = 32 (and 4-6 % at
   n = 148 urand, where the clock then rises). Reducing the sampling from 1 tile in 64 to 1 in 256 did not change it, so
   the cost is the fixed per-iteration code (extra branches with their reconvergence points in a warp that also holds the
   probe lane), not the samples. The ts = 1 numbers at n = 32 and in the cap rows are therefore from a slowed kernel.
   The first version (v1, clocks read on every tile, 1 in 16 sampling) was slowed by 7-9 % and gave the same in-flight
   count (2.95-3.0) and load time (1790-2070); so the finding in 1 and 2 does not depend on the size of the slowdown.
   An unperturbed kernel at 438 cycles per tile with a load time of about 1700-1960 cycles would hold about 4 loads.
5. **ts = 0 is the same code as `producer_variants.cu` and the same speed** (SASS and A/B below).

## Method

- `ts=1` (template parameter `TS`; `ts=0` compiles the new code out). The producer reads `clock64` on candidate tiles only
  (1 tile in 2^tss, key `tss`, default 6 = 1 in 64, after the window start, the first 4096 samples per block, 16 ms to 115 ms of the
  window depending on the rate), at: c1 start of the iteration, c2 after the empty wait, c2b after the stop-test timer
  read, c2c after address math and `expect_tx`, c3 after the TMA instruction. After c3 it tests the `full[]` barrier of
  the 11 older slots (non-blocking `test_wait`): a barrier that has not completed is a load in flight (plus the tile itself).
  c4 is read by the consumer (the MMA warp for opt; the loop thread for naive I = 0) when its full wait for that tile
  returns, or when the look-ahead test of arm L passes (opt only). So c4 is the first time the consumer saw the tile complete;
  it can be later than the real completion if the consumer lags (not the case when the consumer waits).
- Records go to a global buffer (per block 4096 x 64 B). The host prints per-row stats in the JSON (`ts_*`, median / p10 /
  p90 and means, pooled over the stream blocks) and writes the raw records of 2 blocks to `$LM_OUT`.
- Load time = c4 - c2 (includes the issue cost); also c4 - c3. Little: mean load time / dt, dt = cycles between sampled
  tiles / tiles between them (producer clock).
- Rows: naive I = 0 and opt I = 128 at (a) n = 32 zero (no cap), (b) n = 32 + h = 116 urand heater (stream zero; the heater
  caps the clock to about 1530-1570 MHz), (c) n = 148 urand (cap), (d) n = 148 zero (HBM bound, no cap); opt I = 192 at (c).
  Each with ts = 0 and ts = 1 (adjacent). `bxts_ref`: the ts = 0 keys on `build/ridge/producer_variants` (same job, same boards).
  Extra rows `bxts_s8`: n = 32 zero with tss = 8. 2 rounds (ABBA).

### SASS check (ts = 0 against `build/ridge/producer_variants`, same template arguments)

Compared all 35 `ridge_kernel` instantiations, registers renamed by first use, branch targets made relative.
For the kernels used here (naive, opt k = 2 and k = 3, pv = 0) the MMA loop and the producer loop are identical. The
differences are only: one extra `STS` (store of `s_ts0 = -1`, setup, outside the loops) with its constant `IMAD.MOV -1`,
the constants of 3 `MOV` instructions that hold code addresses (shifted by 3 instructions), the `BSSY` / `BRA` targets of
the setup branch, and padding `NOP`s at the end. The other 33 variants (other pv, k = 4, 8) show the same kind of
differences, plus shifted addresses of the out-of-line division and `shfl` helper calls.

### A/B (same job 25151, same boards)

`bxts_ref` (`below`, pv = 0) against `bxts` ts = 0, same keys: per-board difference -0.30 to +0.64 % over all 9 keys
(table 1, column 3). Required: within 1 %. Passed. (ts = 0 is on average 0.1-0.45 % faster at n = 32; the A/B in
`results/ridge_below.md` had -0.6 to +0.1 %.)

### Overhead of ts = 1 (table 1, column 4)

Above 2 % in 6 of 9 rows (up to 21 %). The brief asks to reduce sampling; this was done (v1: 1 in 16; v2: 1 in 64 and
1 in 256) and did not help, because the cost is per iteration, not per sample. A structured loop (a plain inner loop of
63 iterations identical to the ts = 0 body, plus one instrumented iteration) was not built: the budget of 3 GPU jobs
was used (25142 smoke, 25146 main v1, 25151 main v2).

## Test conditions

| Item | Value |
|---|---|
| GPU | B200, 148 SMs, 1000 W limit |
| Jobs | 25142 smoke (2 boards D1, DF; v1 code; opt rows only because of a bug in the ts set config that dropped the naive rows; fixed before 25146), 25146 main v1, 25151 main v2 |
| Boards | 25146: 52, 61, 9D, C3. 25151: 1B, 52, 61, 9D. Bus 43 not used. |
| Run | 3.5 s per row, window 0.4-0.95, 300 ms idle, 2 rounds, 0 hangs |
| Versions | v1 = clock64 read on every producer iteration (job 25146, 1 in 64 sampling; smoke 25142 1 in 16). v2 = clocks on candidate tiles only (job 25151); v2 is the final kernel. |

## Tables

Numbers: median [min, max] over 4 boards (per-board median over rounds first). All times in SM cycles of the producer.
The table of v1 is in the script output of `python ridge_below_ts.py v1`; the numbers of v2 follow.

## Script output (job 25151, v2, `python ridge_below_ts.py main`)

#### bxts (job 25151): boards 1B, 52, 61, 9D, hangs 0

### A/B and ts overhead (rate = TB/s for I = 0, TFLOP/s otherwise; per-board relative difference, %)

| row | rate ts=0 | ts=0 / ref (below) - 1, % | ts=1 / ts=0 - 1, % | cycles/tile ts=0 | cycles/tile ts=1 | MHz ts=0 | MHz ts=1 | W ts=0 |
|---|---|---|---|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 2.41 [2.41, 2.41] | 0.13 [0.10, 0.14] | -17.13 [-17.14, -17.12] | 427 [427, 428] | 516 [516, 516] | 1964 [1963, 1965] | 1964 [1963, 1965] | 418 [402, 431] |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 1.95 [1.94, 1.96] | 0.20 [-0.27, 0.64] | -16.13 [-16.27, -16.08] | 421 [421, 446] | 508 [507, 538] | 1566 [1557, 1663] | 1585 [1571, 1681] | 989 [985, 1009] |
| naive I=0, (c) n=148 urand | 7.36 [7.36, 7.37] | -0.01 [-0.05, -0.00] | -0.14 [-0.15, -0.14] | 645 [642, 648] | 646 [643, 649] | 1958 [1950, 1965] | 1957 [1950, 1965] | 994 [961, 1009] |
| naive I=0, (d) n=148 zero | 7.36 [7.36, 7.36] | 0.00 [-0.00, 0.01] | -0.15 [-0.15, -0.15] | 647 [646, 648] | 648 [647, 649] | 1964 [1962, 1965] | 1965 [1962, 1965] | 744 [741, 773] |
| opt I=128, (a) n=32 zero | 283 [282, 283] | 0.45 [0.40, 0.48] | -21.18 [-21.18, -21.16] | 438 [438, 438] | 556 [556, 557] | 1846 [1841, 1850] | 1847 [1842, 1851] | 444 [435, 456] |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 233 [231, 235] | 0.34 [0.02, 0.63] | -19.45 [-19.68, -19.37] | 442 [442, 442] | 561 [561, 562] | 1533 [1520, 1547] | 1568 [1556, 1580] | 985 [980, 1005] |
| opt I=128, (c) n=148 urand | 801 [791, 817] | 0.12 [-0.30, 0.40] | -5.99 [-6.66, -4.61] | 451 [450, 456] | 565 [565, 569] | 1164 [1158, 1184] | 1378 [1367, 1389] | 990 [975, 1011] |
| opt I=128, (d) n=148 zero | 941 [941, 942] | -0.00 [-0.02, 0.02] | -0.37 [-0.40, -0.32] | 610 [609, 611] | 613 [611, 613] | 1850 [1848, 1852] | 1849 [1848, 1851] | 903 [898, 908] |
| opt I=192, (c) n=148 urand | 1050 [1035, 1061] | 0.29 [-0.20, 0.41] | -4.68 [-6.16, -3.94] | 458 [457, 458] | 571 [570, 590] | 1032 [1017, 1043] | 1232 [1219, 1251] | 993 [975, 1006] |

### Overhead of the sampling at n = 32 zero: tss = 6 (1 in 64) against tss = 8 (1 in 256), per-board ts / ts=0 - 1, %

| arm | tss=6 | tss=8 | dt tss=6 | dt tss=8 | in flight (mean) tss=6 | tss=8 |
|---|---|---|---|---|---|---|
| naive I=0 | -17.13 [-17.14, -17.12] | -17.13 [-17.14, -17.12] | 531 [531, 531] | 519 [519, 519] | 2.94 [2.94, 2.96] | 2.95 [2.95, 2.96] |
| opt I=128 | -21.18 [-21.18, -21.16] | -21.18 [-21.18, -21.17] | 571 [571, 571] | 559 [559, 559] | 2.81 [2.80, 2.82] | 2.80 [2.80, 2.82] |

### Timestamps (ts=1 rows; SM cycles; median [min, max] over boards of the pooled per-board stat)

| row | dt (cycles between tiles) | load p10 | load p50 | load p90 | load mean | Little: load mean / dt | in flight, counted (mean) | in flight (median) | empty wait p10 | empty wait p50 | empty wait p90 | wait mean / dt | issue p10 | issue p50 | issue p90 | issue mean / dt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 531 [531, 531] | 1940 [1932, 1962] | 2101 [2095, 2119] | 2233 [2226, 2279] | 2097 [2090, 2122] | 3.95 [3.93, 4.00] | 2.94 [2.94, 2.96] | 3 [3, 3] | 55 [55, 55] | 55 [55, 55] | 55 [55, 55] | 0.10 [0.10, 0.10] | 299 [299, 299] | 299 [299, 299] | 299 [299, 299] | 0.563 [0.563, 0.563] |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 536 [535, 536] | 1763 [1746, 1768] | 1916 [1902, 1920] | 2028 [2019, 2034] | 1908 [1894, 1912] | 3.56 [3.54, 3.57] | 2.78 [2.74, 2.79] | 3 [3, 3] | 55 [55, 55] | 55 [55, 55] | 55 [55, 55] | 0.10 [0.10, 0.10] | 299 [299, 299] | 299 [299, 299] | 299 [299, 299] | 0.558 [0.558, 0.558] |
| naive I=0, (c) n=148 urand | 652 [651, 654] | 5950 [5932, 5960] | 7155 [7130, 7170] | 9066 [9010, 9130] | 7366 [7342, 7392] | 11.29 [11.29, 11.30] | 8.55 [8.54, 8.55] | 9 [9, 9] | 55 [55, 55] | 55 [55, 55] | 1051 [1050, 1052] | 0.49 [0.48, 0.49] | 299 [299, 299] | 299 [299, 299] | 299 [299, 299] | 0.458 [0.457, 0.460] |
| naive I=0, (d) n=148 zero | 654 [652, 654] | 5958 [5952, 5962] | 7169 [7155, 7175] | 9104 [9038, 9133] | 7388 [7363, 7393] | 11.30 [11.29, 11.30] | 8.55 [8.55, 8.55] | 9 [9, 9] | 55 [55, 55] | 55 [55, 55] | 1052 [1051, 1052] | 0.49 [0.49, 0.49] | 299 [299, 299] | 299 [299, 299] | 299 [299, 299] | 0.457 [0.457, 0.459] |
| opt I=128, (a) n=32 zero | 571 [571, 571] | 1818 [1816, 1822] | 1964 [1962, 1970] | 2067 [2064, 2072] | 1954 [1953, 1961] | 3.42 [3.42, 3.43] | 2.81 [2.80, 2.82] | 3 [3, 3] | 80 [80, 80] | 80 [80, 80] | 83 [82, 83] | 0.14 [0.14, 0.14] | 299 [299, 299] | 302 [302, 302] | 303 [302, 303] | 0.529 [0.529, 0.529] |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 576 [575, 576] | 1698 [1686, 1711] | 1836 [1826, 1852] | 1927 [1914, 1944] | 1826 [1815, 1842] | 3.17 [3.15, 3.20] | 2.35 [2.27, 2.41] | 2 [2, 2] | 80 [80, 80] | 80 [80, 80] | 82 [82, 82] | 0.14 [0.14, 0.14] | 299 [299, 299] | 299 [299, 300] | 302 [302, 302] | 0.522 [0.521, 0.522] |
| opt I=128, (c) n=148 urand | 579 [579, 580] | 1880 [1857, 1901] | 2030 [2001, 2054] | 2276 [2227, 2318] | 2073 [2038, 2102] | 3.58 [3.52, 3.63] | 2.90 [2.85, 2.94] | 3 [3, 3] | 80 [80, 80] | 80 [80, 80] | 83 [82, 83] | 0.14 [0.14, 0.14] | 299 [299, 300] | 302 [302, 302] | 304 [302, 304] | 0.522 [0.521, 0.522] |
| opt I=128, (d) n=148 zero | 616 [615, 617] | 4908 [4885, 4912] | 5854 [5842, 5869] | 7093 [7055, 7107] | 5942 [5928, 5956] | 9.65 [9.63, 9.66] | 7.32 [7.30, 7.33] | 7 [7, 7] | 80 [80, 80] | 80 [80, 80] | 475 [475, 475] | 0.29 [0.29, 0.29] | 299 [299, 299] | 300 [299, 300] | 302 [302, 302] | 0.488 [0.488, 0.489] |
| opt I=192, (c) n=148 urand | 585 [584, 586] | 1698 [1656, 1734] | 1824 [1792, 1872] | 1989 [1970, 2055] | 1842 [1810, 1892] | 3.15 [3.09, 3.24] | 2.09 [1.96, 2.33] | 2 [2, 2] | 80 [80, 80] | 80 [80, 80] | 83 [83, 83] | 0.14 [0.14, 0.14] | 302 [300, 302] | 302 [302, 302] | 302 [302, 304] | 0.516 [0.515, 0.518] |

### Split of the issue cost (c3 - c2), cycles: median over boards of the pooled mean [min, max]

| row | stop-test timer read (gt) | expect_tx | TMA issue + c3 clock read | sum | c3 - c2 mean |
|---|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 32 [32, 32] | 85 [85, 85] | 182 [182, 182] | 299 [299, 299] | 299 [299, 299] |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 32 [32, 32] | 85 [85, 85] | 182 [182, 182] | 299 [299, 299] | 299 [299, 299] |
| naive I=0, (c) n=148 urand | 32 [32, 32] | 85 [85, 85] | 182 [182, 182] | 299 [299, 299] | 299 [299, 299] |
| naive I=0, (d) n=148 zero | 32 [32, 32] | 85 [85, 85] | 182 [182, 182] | 299 [299, 299] | 299 [299, 299] |
| opt I=128, (a) n=32 zero | 32 [32, 32] | 83 [83, 83] | 187 [187, 187] | 302 [302, 302] | 302 [302, 302] |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 32 [32, 32] | 83 [83, 83] | 185 [185, 185] | 300 [300, 300] | 300 [300, 300] |
| opt I=128, (c) n=148 urand | 32 [32, 32] | 83 [83, 83] | 187 [187, 187] | 302 [302, 302] | 302 [302, 302] |
| opt I=128, (d) n=148 zero | 32 [32, 32] | 83 [83, 83] | 186 [186, 186] | 301 [301, 301] | 301 [301, 301] |
| opt I=192, (c) n=148 urand | 32 [32, 32] | 83 [83, 83] | 187 [187, 187] | 302 [302, 302] | 302 [302, 302] |

### Load time from after the issue (c4 - c3), and sample checks

| row | load p50 (c4 - c3) | samples per block | missing consumer stamp (all blocks) | c4 < c3 |
|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 1802 [1796, 1820] | 131072 [131072, 131072] | 0 [0, 0] | 0 [0, 0] |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 1618 [1602, 1621] | 131072 [131072, 131072] | 0 [0, 0] | 0 [0, 0] |
| naive I=0, (c) n=148 urand | 6856 [6830, 6871] | 606208 [606208, 606208] | 0 [0, 0] | 0 [0, 0] |
| naive I=0, (d) n=148 zero | 6870 [6856, 6876] | 606208 [606208, 606208] | 0 [0, 0] | 0 [0, 0] |
| opt I=128, (a) n=32 zero | 1662 [1660, 1668] | 131072 [131072, 131072] | 0 [0, 0] | 0 [0, 0] |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 1536 [1525, 1551] | 131072 [131072, 131072] | 0 [0, 0] | 0 [0, 0] |
| opt I=128, (c) n=148 urand | 1728 [1699, 1752] | 606208 [606208, 606208] | 0 [0, 0] | 0 [0, 0] |
| opt I=128, (d) n=148 zero | 5553 [5540, 5568] | 606208 [606208, 606208] | 0 [0, 0] | 0 [0, 0] |
| opt I=192, (c) n=148 urand | 1521 [1490, 1569] | 606208 [606208, 606208] | 0 [0, 0] | 0 [0, 0] |

### Histogram of the number of loads in flight at the issue (all boards and rounds pooled; share of samples, %)

| row | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 0 | 0 | 6 | 94 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 0 | 0 | 23 | 77 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| naive I=0, (c) n=148 urand | 0 | 0 | 0 | 0 | 0 | 5 | 1 | 25 | 4 | 48 | 3 | 15 | 0 |
| naive I=0, (d) n=148 zero | 0 | 0 | 0 | 0 | 0 | 5 | 1 | 25 | 4 | 47 | 3 | 15 | 0 |
| opt I=128, (a) n=32 zero | 0 | 0 | 19 | 81 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 0 | 1 | 64 | 35 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| opt I=128, (c) n=148 urand | 0 | 0 | 11 | 88 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| opt I=128, (d) n=148 zero | 0 | 0 | 0 | 0 | 0 | 14 | 2 | 51 | 3 | 28 | 0 | 1 | 0 |
| opt I=192, (c) n=148 urand | 0 | 19 | 50 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |


## Script output of v1 (job 25146, `python ridge_below_ts.py v1`), overhead and stats

#### bxts_v1 (job 25146): boards 52, 61, 9D, C3, hangs 0

### A/B and ts overhead (rate = TB/s for I = 0, TFLOP/s otherwise; per-board relative difference, %)

| row | rate ts=0 | ts=0 / ref (below) - 1, % | ts=1 / ts=0 - 1, % | cycles/tile ts=0 | cycles/tile ts=1 | MHz ts=0 | MHz ts=1 | W ts=0 |
|---|---|---|---|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 2.41 [2.41, 2.41] | 0.11 [0.10, 0.11] | -8.81 [-8.82, -8.81] | 428 [427, 428] | 469 [469, 469] | 1965 [1962, 1965] | 1965 [1963, 1965] | 423 [411, 430] |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 1.96 [1.93, 1.96] | 0.18 [-0.19, 0.58] | -8.36 [-8.51, -8.23] | 433 [421, 446] | 476 [461, 490] | 1616 [1548, 1667] | 1626 [1558, 1674] | 998 [982, 1031] |
| naive I=0, (c) n=148 urand | 7.36 [7.36, 7.37] | -0.00 [-0.00, 0.00] | -0.11 [-0.13, -0.08] | 642 [641, 647] | 641 [640, 648] | 1950 [1946, 1964] | 1946 [1942, 1963] | 984 [980, 1016] |
| naive I=0, (d) n=148 zero | 7.36 [7.36, 7.36] | 0.00 [-0.00, 0.04] | -0.09 [-0.09, -0.09] | 647 [646, 648] | 648 [647, 648] | 1964 [1962, 1965] | 1964 [1962, 1965] | 759 [743, 774] |
| opt I=128, (a) n=32 zero | 283 [282, 283] | 0.47 [0.39, 0.53] | -7.90 [-7.92, -7.87] | 438 [438, 438] | 476 [476, 476] | 1849 [1842, 1850] | 1850 [1844, 1851] | 452 [446, 467] |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 231 [230, 234] | 0.26 [-0.17, 0.42] | -7.18 [-7.47, -6.78] | 443 [442, 445] | 481 [480, 482] | 1528 [1515, 1539] | 1535 [1527, 1558] | 983 [978, 986] |
| opt I=128, (c) n=148 urand | 798 [793, 803] | 0.14 [0.02, 0.36] | -1.79 [-2.12, -1.37] | 451 [450, 455] | 488 [487, 504] | 1162 [1156, 1169] | 1236 [1228, 1267] | 1007 [984, 1013] |
| opt I=128, (d) n=148 zero | 941 [941, 942] | 0.00 [0.00, 0.01] | -0.15 [-0.15, -0.14] | 610 [609, 611] | 611 [610, 612] | 1851 [1848, 1852] | 1851 [1848, 1852] | 908 [882, 915] |
| opt I=192, (c) n=148 urand | 1041 [1035, 1056] | 0.13 [-0.14, 0.40] | -1.39 [-1.49, -1.26] | 458 [458, 460] | 494 [492, 494] | 1026 [1018, 1039] | 1089 [1081, 1100] | 981 [978, 985] |

### Overhead of the sampling at n = 32 zero: tss = 6 (1 in 64) against tss = 8 (1 in 256), per-board ts / ts=0 - 1, %

| arm | tss=6 | tss=8 | dt tss=6 | dt tss=8 | in flight (mean) tss=6 | tss=8 |
|---|---|---|---|---|---|---|
| naive I=0 | -8.81 [-8.82, -8.81] | -8.82 [-8.85, -8.81] | 484 [484, 484] | 472 [472, 472] | 2.99 [2.99, 2.99] | 2.99 [2.99, 2.99] |
| opt I=128 | -7.90 [-7.92, -7.87] | -7.93 [-7.95, -7.88] | 491 [491, 491] | 479 [479, 479] | 2.95 [2.95, 2.95] | 2.95 [2.95, 2.95] |

### Timestamps (ts=1 rows; SM cycles; median [min, max] over boards of the pooled per-board stat)

| row | dt (cycles between tiles) | load p10 | load p50 | load p90 | load mean | Little: load mean / dt | in flight, counted (mean) | in flight (median) | empty wait p10 | empty wait p50 | empty wait p90 | wait mean / dt | issue p10 | issue p50 | issue p90 | issue mean / dt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 484 [484, 484] | 1946 [1942, 1954] | 2072 [2070, 2075] | 2196 [2196, 2198] | 2074 [2072, 2078] | 4.29 [4.28, 4.29] | 2.99 [2.99, 2.99] | 3 [3, 3] | 53 [53, 53] | 53 [53, 53] | 53 [53, 53] | 0.11 [0.11, 0.11] | 266 [266, 266] | 266 [266, 266] | 266 [266, 266] | 0.550 [0.550, 0.550] |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 488 [488, 494] | 1769 [1748, 1770] | 1889 [1871, 1892] | 2004 [1987, 2005] | 1888 [1871, 1890] | 3.85 [3.83, 3.87] | 2.91 [2.89, 2.91] | 3 [3, 3] | 53 [53, 53] | 53 [53, 53] | 53 [53, 53] | 0.11 [0.11, 0.11] | 266 [266, 266] | 266 [266, 266] | 266 [266, 266] | 0.545 [0.539, 0.545] |
| naive I=0, (c) n=148 urand | 652 [649, 655] | 5973 [5962, 6016] | 7252 [7238, 7302] | 9388 [9286, 9434] | 7504 [7472, 7551] | 11.52 [11.51, 11.53] | 8.68 [8.68, 8.70] | 9 [9, 9] | 53 [53, 53] | 53 [53, 53] | 1348 [1318, 1361] | 0.64 [0.63, 0.65] | 266 [266, 266] | 266 [266, 266] | 266 [266, 266] | 0.408 [0.406, 0.410] |
| naive I=0, (d) n=148 zero | 656 [653, 656] | 6010 [6002, 6015] | 7301 [7287, 7306] | 9448 [9356, 9464] | 7554 [7524, 7557] | 11.52 [11.52, 11.53] | 8.70 [8.69, 8.70] | 9 [9, 9] | 53 [53, 53] | 53 [53, 53] | 1368 [1352, 1368] | 0.65 [0.65, 0.65] | 266 [266, 266] | 266 [266, 266] | 266 [266, 266] | 0.406 [0.406, 0.407] |
| opt I=128, (a) n=32 zero | 491 [491, 491] | 1788 [1784, 1793] | 1938 [1934, 1944] | 2047 [2045, 2054] | 1929 [1926, 1936] | 3.93 [3.92, 3.94] | 2.95 [2.95, 2.95] | 3 [3, 3] | 60 [60, 60] | 60 [60, 60] | 61 [61, 61] | 0.12 [0.12, 0.12] | 267 [267, 267] | 267 [267, 267] | 272 [272, 272] | 0.545 [0.545, 0.545] |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 495 [495, 495] | 1653 [1640, 1666] | 1790 [1782, 1806] | 1880 [1872, 1896] | 1780 [1770, 1796] | 3.60 [3.58, 3.63] | 2.86 [2.84, 2.87] | 3 [3, 3] | 60 [60, 60] | 60 [60, 60] | 61 [61, 61] | 0.12 [0.12, 0.12] | 267 [267, 267] | 267 [267, 267] | 270 [270, 270] | 0.541 [0.540, 0.541] |
| opt I=128, (c) n=148 urand | 501 [501, 501] | 1766 [1738, 1804] | 1918 [1904, 1966] | 2213 [2180, 2308] | 1972 [1956, 2032] | 3.94 [3.90, 4.06] | 3.01 [2.98, 3.04] | 3 [3, 3] | 60 [60, 60] | 60 [60, 60] | 60 [60, 61] | 0.12 [0.12, 0.12] | 264 [264, 264] | 267 [267, 267] | 271 [271, 271] | 0.534 [0.533, 0.534] |
| opt I=128, (d) n=148 zero | 616 [615, 616] | 5093 [5082, 5098] | 6142 [6128, 6146] | 7644 [7620, 7656] | 6287 [6271, 6293] | 10.21 [10.20, 10.21] | 7.69 [7.68, 7.69] | 7 [7, 7] | 60 [60, 60] | 60 [60, 60] | 1205 [1156, 1205] | 0.62 [0.62, 0.62] | 264 [264, 264] | 264 [264, 264] | 267 [267, 267] | 0.432 [0.431, 0.432] |
| opt I=192, (c) n=148 urand | 506 [506, 507] | 1573 [1568, 1592] | 1683 [1679, 1707] | 1832 [1829, 1866] | 1702 [1698, 1728] | 3.36 [3.35, 3.42] | 2.40 [2.37, 2.52] | 2 [2, 3] | 60 [60, 60] | 60 [60, 60] | 61 [61, 61] | 0.12 [0.12, 0.12] | 267 [267, 267] | 267 [267, 267] | 270 [270, 270] | 0.529 [0.528, 0.529] |

### Load time from after the issue (c4 - c3), and sample checks

| row | load p50 (c4 - c3) | samples per block | missing consumer stamp (all blocks) | c4 < c3 |
|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 1806 [1804, 1809] | 131072 [131072, 131072] | 0 [0, 0] | 0 [0, 0] |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 1623 [1605, 1626] | 131072 [131072, 131072] | 0 [0, 0] | 0 [0, 0] |
| naive I=0, (c) n=148 urand | 6986 [6972, 7036] | 606208 [606208, 606208] | 0 [0, 0] | 0 [0, 0] |
| naive I=0, (d) n=148 zero | 7035 [7021, 7040] | 606208 [606208, 606208] | 0 [0, 0] | 0 [0, 0] |
| opt I=128, (a) n=32 zero | 1670 [1666, 1676] | 130509 [130470, 130534] | 563 [538, 602] | 0 [0, 0] |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 1522 [1514, 1538] | 130740 [130658, 130747] | 332 [325, 414] | 0 [0, 0] |
| opt I=128, (c) n=148 urand | 1651 [1637, 1700] | 588417 [582610, 590534] | 17791 [15674, 23598] | 0 [0, 0] |
| opt I=128, (d) n=148 zero | 5877 [5862, 5880] | 426812 [425916, 426988] | 179396 [179220, 180292] | 0 [0, 0] |
| opt I=192, (c) n=148 urand | 1416 [1412, 1440] | 603884 [603205, 604060] | 2324 [2148, 3003] | 0 [0, 0] |

### Histogram of the number of loads in flight at the issue (all boards and rounds pooled; share of samples, %)

| row | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive I=0, (a) n=32 zero | 0 | 0 | 1 | 99 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| naive I=0, (b) n=32 + h=116 urand heater, stream zero | 0 | 0 | 10 | 90 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| naive I=0, (c) n=148 urand | 0 | 0 | 0 | 0 | 0 | 5 | 1 | 22 | 4 | 46 | 4 | 19 | 0 |
| naive I=0, (d) n=148 zero | 0 | 0 | 0 | 0 | 0 | 5 | 1 | 21 | 4 | 46 | 4 | 19 | 0 |
| opt I=128, (a) n=32 zero | 0 | 0 | 5 | 95 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| opt I=128, (b) n=32 + h=116 urand heater, stream zero | 0 | 0 | 14 | 86 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| opt I=128, (c) n=148 urand | 0 | 0 | 3 | 95 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| opt I=128, (d) n=148 zero | 0 | 0 | 0 | 1 | 0 | 12 | 2 | 39 | 4 | 37 | 1 | 5 | 0 |
| opt I=192, (c) n=148 urand | 0 | 6 | 47 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

