# Ring-size sweep: is the per-SM floor a rate limit? (experiment "ring", phase C of ridge_below.md)

## Question

The ridge kernel has a per-SM floor of 430-440 SM cycles per 16 KB tile with a 12-slot ring. Is it a rate limit (flat in the ring
size S) or a latency limit? What is the load time L under real load? Model: cycles per tile = max(T_floor, L / S); expected knee
near S = L / T_floor.

## Method

- Kernel: `kernel/ridge/ring_size.cu` = `producer_variants.cu` with the ring size as template parameter S (config key `s=`, values 1, 2, 3, 4, 6, 8,
  12, default 12; JSON field `stages` = s). No extra wait: the ring really has S slots (loop, barriers, producer index, full/empty
  arrays use S). Smem is still allocated for 12 slots, so there is one CTA per SM for every S. Only pv = 0 is built; heater (h, hdata)
  kept. Arms: naive (NK = 0), opt (K + L + C2, NK = 2, 3). C2 pairs slots, so opt exists only for even S. For S = 1, 3 the opt
  rows use arm KL (K + L, one commit per tile). KL is also run at S = 2, 4 (I = 128) as a bridge. Rows marked `*` below are KL.
- SASS check: S = 12 against `build/ridge/producer_variants` (naive, opt I = 128 NK 2, opt I = 192 NK 3; whole kernel, all lines incl.
  registers and offsets): 0 differing lines (1264 / 3520 / 3840 lines). The code path at S = 12 is identical.
- A/B (same job, same boards, n = 148, set `bxring_ref` = `below` binary with pv = 0 against `bxring_ab` = ring binary with s = 12):
  within 0.2 % on every row (table below). Passed (limit 1 %).
- Conditions: (a) n = 32, zero data, no cap (1849 / 1965 MHz). (b) n = 32 urand stream + h = 116 heater with hdata = urand
  (1430-1570 MHz). (c) n = 148 urand (the cap; 1166 MHz for opt I = 128, 1026 MHz for opt I = 192). 2 rounds (ABBA).
- Jobs: smoke 25139 (2 GPUs, 8 rows), main 25140 (priority, 4 GPUs: boards 52, 61, 9D, C3; bus 43 skipped; 0 hangs, 0 errors,
  122 + 12 rows per GPU). Seeds 600-603 (smoke), 610-613, 620-623. Configs: `harness/configs.py` (sets bxring_*).
  Data: the rows of these jobs in `LM_DATA` (`LM_DATA=<your data dir> python3 ridge_below_ring.py`). Script: `analysis/ridge_below_ring.py`.
- The mechanism and the fix are summarized in `results/ridge_below.md`.
- Tables: median [min, max] over boards (per-board median over rounds). cycles = n x 16384 x f / bytes-per-s (f = probe clock).

## A/B (S = 12 against producer_variants.cu, n = 148)

| arm | I | data | rate ref | rate ring | ring / ref - 1, % | MHz ref | MHz ring |
|---|---|---|---|---|---|---|---|
| naive | 0 | urand | 7.36 TB/s | 7.36 | 0.00 [-0.03, 0.01] | 1951 | 1950 |
| naive | 0 | zero | 7.36 | 7.36 | -0.00 [-0.08, 0.03] | 1965 | 1964 |
| opt | 128 | urand | 797 TFLOP/s | 796 | -0.17 [-0.22, -0.06] | 1164 | 1163 |
| opt | 128 | zero | 941 | 941 | 0.00 [-0.04, 0.04] | 1849 | 1850 |
| opt | 192 | urand | 1040 | 1038 | -0.06 [-0.39, 0.01] | 1028 | 1026 |
| opt | 192 | zero | 1411 | 1411 | 0.04 [-0.04, 0.07] | 1849 | 1839 |

## Cycles per 16 KB tile against S

(a) n = 32 zero, no cap

| row | S=1 | S=2 | S=3 | S=4 | S=6 | S=8 | S=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1719 [1635, 1725] | 1013 | 615 | 513 | 428 | 423 | 428 |
| opt I = 128 | 1970* | 1219 | 665* | 614 | 440 | 428 | 440 |
| KL I = 128 (bridge) | | 1077 | | 551 | | | |

(b) n = 32 urand + heater h = 116 urand (1430-1570 MHz)

| row | S=1 | S=2 | S=3 | S=4 | S=6 | S=8 | S=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1634 [1529, 1690] | 916 | 572 | 463 | 435 | 430 | 435 |
| opt I = 128 | 1898* | 1161 | 632* | 575 | 444 | 434 | 446 |
| KL I = 128 (bridge) | | 1022 | | 512 | | | |

(c) n = 148 urand (the cap)

| row | S=1 | S=2 | S=3 | S=4 | S=6 | S=8 | S=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1637 | 1084 | 761 | 723 | 677 | 657 | 642 |
| opt I = 128 | 1873* | 1275 | 691* | 641 | 458 | 442 | 453 |
| opt I = 192 | 1984* | 1399 | 702* | 686 | 458 | 447 | 459 |
| KL I = 128 (bridge) | | 1150 | | 571 | | | |

(Board spread is small: see the full output below. Medians over boards; `*` = arm KL.)

## L = cycles x S from the rows below the knee (S = 1, 2, 3; median over boards)

| condition | row | L cycles | L ns | knee L / T_floor |
|---|---|---|---|---|
| a | naive I = 0 | 1846 | 940 | 4.3 |
| a | opt I = 128 | 1995 | 1079 | 4.5 |
| b | naive I = 0 | 1717 | 1071 | 3.9 |
| b | opt I = 128 | 1900 | 1264 | 4.3 |
| c | naive I = 0 | 2167 | 1104 | (HBM-bound, no floor) |
| c | opt I = 128 | 2072 | 1367 | 4.6 |
| c | opt I = 192 | 2106 | 1509 | 4.6 |

L is not one number: cycles x S for S = 1 gives 1719 (a), 1634 (b), 1637 (c) for naive (833 ns in c), then 1846-2282 at S = 3.
So the single-load time is about 830-880 ns for the stream (D1 in ridge_below.md: ~700 ns for the load alone; the ring adds
the release and re-issue), and the effective L grows to 1.1-1.4 us as more loads are in flight (queueing in the SM / chip).
The bridge KL rows give L = 2154 (S = 2) and 2204 (S = 4) cycles in (a), so cycles x S is also not constant between S = 2 and 4.
C2 costs 11-12 % at S = 2 and S = 4 (opt vs KL), which is why the opt series is above the KL series.

## What the data say

1. Not an ideal max(T_floor, L / S). The cycles fall as about L / S for S = 1-3 (a, naive: 1719, 1013, 615: x S = 1719, 2026,
   1846), the knee is at S = 4-5 (cycles at S = 4 are still 6-40 % above the S = 12 value; the model with L = 1850-2000 gives 460-500
   at S = 4, measured 513-614), and S = 6 is already at the floor.
2. Above the knee the curve is flat to within 3 %: S = 6 against S = 12: -0.1 % (a, b), +0.9 % (c, opt). But S = 8 is lower than
   both, by 1.2 % (naive) and 2.7-2.9 % (opt) in (a), (b), (c) (428 against 440 cycles for opt I = 128 in a). So the floor is not
   exactly independent of S: S = 12 pays 1-3 % over S = 8. Cause not tested (smem layout / producer index arithmetic for a
   power of two, or the number of slots).
3. n = 148 urand opt is flat at its floor too: 458 / 442 / 453 cycles for S = 6 / 8 / 12 (I = 128), 458 / 447 / 459 (I = 192).
   The clock in that row falls with S (1176 / 1147 / 1166 MHz) but the ns per tile is flat (389 / 387 / 389), as it is power-bound.
   Naive I = 0 at n = 148 is not at a floor: it is still falling at S = 12 (677 / 657 / 642) because n = 148 is HBM-bound
   (7.36 TB/s, 1964 MHz); the per-SM floor is not its limit.
4. The floor is a rate limit in the sense that 6 slots (96 KB in flight per SM) give the same rate as 12. With S = 4 (64 KB in
   flight) it is not reached for any condition. So at most about 6 of 12 slots are useful; the other 6 do nothing for the rate.
5. Clock: lowering the clock 1965 -> 1570 MHz (a -> b, naive) changes L from 1846 to 1717 cycles (-7 %) and from 940 to 1071 ns
   (+14 %). A fixed L in ns would give -20 % in cycles. So the load time is neither fixed in ns nor fixed in cycles: part of
   it follows the SM clock. The knee moves from S = 4.3 to 3.9 (naive), 4.5 to 4.3 (opt): a small shift (b has the heater and more
   NVML power, same-chip fabric clock not measured).

## Settled / not settled

Settled: the S = 12 kernel is SASS-identical to producer_variants.cu and agrees with it within 0.2 %; the per-SM floor needs at least about 6
ring slots; it is flat at S = 6-12 within 3 % in all three conditions (also at n = 148 urand opt); L under real load is 1.7-2.2 k cycles
(0.9-1.5 us), above the 700 ns of one load alone; below the knee the rate is about S / L.

Not settled: why S = 8 is 1-3 % faster than S = 12 (and S = 6); whether the floor itself is the producer thread or the SM hardware
(the sweep says only that the floor is reached with 6 slots, not what bounds the issue rate); KL at S >= 6 was not run, so
opt vs KL at the floor is not compared; S = 5, 7 not run (knee between 4 and 6 not resolved); condition (b) uses one heater setting;
the n = 148 naive I = 0 row is HBM-bound, so no floor is read from it; the number of loads actually in flight was not measured
(only deduced from S).

## Script output

Run `python analysis/ridge_below_ring.py ab` and `... sweep` (full tables incl. ns, MHz, TB/s, W):

```
# A/B (job 25140): bxring_ab (build/ridge/ring_size, s = 12) against bxring_ref (build/ridge/producer_variants), n = 148; hangs 0

| arm | I | data | rate ref | rate ring | ring / ref - 1, % per board: median [min, max] | MHz ref | MHz ring |
|---|---|---|---|---|---|---|---|
| naive | 0 | urand | 7.36 [7.36, 7.37] | 7.36 [7.36, 7.36] | 0.00 [-0.03, 0.01] | 1951 [1947, 1964] | 1950 [1947, 1964] |
| naive | 0 | zero | 7.36 [7.36, 7.36] | 7.36 [7.35, 7.36] | -0.00 [-0.08, 0.03] | 1965 [1962, 1965] | 1964 [1962, 1965] |
| opt | 128 | urand | 797 [791, 803] | 796 [790, 802] | -0.17 [-0.22, -0.06] | 1164 [1161, 1173] | 1163 [1160, 1171] |
| opt | 128 | zero | 941 [941, 942] | 941 [941, 942] | 0.00 [-0.04, 0.04] | 1849 [1843, 1851] | 1850 [1848, 1851] |
| opt | 192 | urand | 1040 [1034, 1058] | 1038 [1032, 1058] | -0.06 [-0.39, 0.01] | 1028 [1019, 1041] | 1026 [1018, 1040] |
| opt | 192 | zero | 1411 [1410, 1412] | 1411 [1410, 1413] | 0.04 [-0.04, 0.07] | 1849 [1841, 1851] | 1839 [1834, 1850] |

# bxring (job 25140): boards 52, 61, 9D, C3, hangs 0

## Condition a: n = 32 zero (no cap)

### cyc

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1719 [1635, 1725] | 1013 [1011, 1017] | 615 [615, 616] | 513 [512, 514] | 428 [428, 428] | 423 [423, 423] | 428 [428, 428] |
| opt I = 128 | 1970 [1903, 1977]* | 1219 [1218, 1221] | 665 [664, 665]* | 614 [614, 615] | 440 [440, 440] | 428 [428, 428] | 440 [440, 440] |

### ns

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 875 [832, 879] | 516 [515, 517] | 313 [313, 314] | 261 [261, 262] | 218 [218, 218] | 215 [215, 216] | 218 [218, 218] |
| opt I = 128 | 1066 [1027, 1068]* | 659 [658, 660] | 360 [359, 360]* | 332 [332, 333] | 238 [238, 239] | 231 [231, 232] | 238 [238, 239] |

### MHz

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1965 [1963, 1965] | 1965 [1963, 1965] | 1965 [1963, 1965] | 1965 [1963, 1965] | 1965 [1963, 1965] | 1965 [1963, 1965] | 1965 [1963, 1965] |
| opt I = 128 | 1851 [1846, 1852]* | 1851 [1846, 1852] | 1850 [1845, 1851]* | 1850 [1844, 1851] | 1850 [1844, 1851] | 1849 [1843, 1851] | 1849 [1843, 1850] |

### TB/s

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 0.60 [0.60, 0.63] | 1.02 [1.01, 1.02] | 1.67 [1.67, 1.68] | 2.01 [2.00, 2.01] | 2.41 [2.40, 2.41] | 2.44 [2.43, 2.44] | 2.41 [2.40, 2.41] |
| opt I = 128 | 0.49 [0.49, 0.51]* | 0.80 [0.79, 0.80] | 1.46 [1.46, 1.46]* | 1.58 [1.58, 1.58] | 2.20 [2.20, 2.21] | 2.27 [2.26, 2.27] | 2.20 [2.19, 2.20] |

### W

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 281 [278, 290] | 320 [312, 327] | 374 [365, 387] | 394 [388, 404] | 424 [414, 430] | 427 [412, 439] | 426 [413, 433] |
| opt I = 128 | 283 [278, 284]* | 317 [310, 333] | 379 [375, 384]* | 405 [386, 408] | 451 [450, 454] | 447 [445, 450] | 441 [438, 455] |

(* = arm KL: opt without C2, odd s). KL bridge rows (I = 128, cycles):

| | s=2 | s=4 |
|---|---|---|
| KL I = 128 | 1077 [1074, 1079] | 551 [550, 552] |
| opt I = 128 | 1219 [1218, 1221] | 614 [614, 615] |

Flatness above the knee (cycles at s = 4, 6, 8, 12 relative to s = 12, %) and L = cycles x s (cycles, ns):

| row | s=4 | s=6 | s=8 | L (s = 1, 2, 3) cycles | L ns | L (s = 1 only) cycles | L ns | L (s = 3 only) cycles |
|---|---|---|---|---|---|---|---|---|
| naive I = 0 | 19.9 [19.8, 20.1] | -0.1 [-0.1, -0.1] | -1.2 [-1.3, -1.2] | 1846 [1844, 1848] | 940 [939, 941] | 1719 [1635, 1725] | 875 [832, 879] | 1846 [1844, 1848] |
| opt I = 128 | 39.5 [39.4, 39.7] | -0.1 [-0.1, -0.0] | -2.9 [-2.9, -2.8] | 1995 [1993, 1996] | 1079 [1077, 1080] | 1970 [1903, 1977] | 1066 [1027, 1068] | 1995 [1993, 1996] |

## Condition b: n = 32 urand + heater h = 116 urand

### cyc

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1634 [1529, 1690] | 916 [878, 942] | 572 [552, 589] | 463 [446, 477] | 435 [422, 449] | 430 [417, 444] | 435 [422, 449] |
| opt I = 128 | 1898 [1824, 1917]* | 1161 [1153, 1166] | 632 [630, 633]* | 575 [571, 577] | 444 [443, 445] | 434 [433, 434] | 446 [445, 446] |

### ns

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 971 [926, 972] | 553 [552, 555] | 357 [356, 357] | 294 [293, 294] | 277 [276, 280] | 275 [272, 277] | 277 [276, 280] |
| opt I = 128 | 1179 [1121, 1183]* | 737 [728, 739] | 421 [417, 422]* | 387 [384, 388] | 310 [304, 312] | 304 [301, 305] | 310 [306, 312] |

### MHz

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1694 [1626, 1742] | 1655 [1582, 1707] | 1605 [1544, 1650] | 1580 [1517, 1628] | 1570 [1509, 1626] | 1574 [1508, 1615] | 1574 [1506, 1624] |
| opt I = 128 | 1617 [1606, 1627]* | 1574 [1564, 1597] | 1500 [1493, 1516]* | 1486 [1472, 1501] | 1434 [1418, 1460] | 1429 [1424, 1441] | 1437 [1425, 1457] |

### TB/s

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 0.54 [0.54, 0.57] | 0.95 [0.94, 0.95] | 1.47 [1.47, 1.47] | 1.79 [1.78, 1.79] | 1.89 [1.88, 1.90] | 1.91 [1.90, 1.93] | 1.89 [1.87, 1.90] |
| opt I = 128 | 0.44 [0.44, 0.47]* | 0.71 [0.71, 0.72] | 1.24 [1.24, 1.26]* | 1.35 [1.35, 1.36] | 1.69 [1.68, 1.73] | 1.73 [1.72, 1.74] | 1.69 [1.68, 1.72] |

### W

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 986 [979, 990] | 994 [976, 1007] | 999 [982, 1010] | 995 [980, 1007] | 1010 [981, 1036] | 1000 [984, 1004] | 993 [978, 1008] |
| opt I = 128 | 986 [979, 1031]* | 997 [982, 1032] | 983 [980, 988]* | 982 [980, 984] | 1006 [979, 1032] | 980 [978, 1007] | 983 [977, 1005] |

(* = arm KL: opt without C2, odd s). KL bridge rows (I = 128, cycles):

| | s=2 | s=4 |
|---|---|---|
| KL I = 128 | 1022 [1015, 1027] | 512 [505, 515] |
| opt I = 128 | 1161 [1153, 1166] | 575 [571, 577] |

Flatness above the knee (cycles at s = 4, 6, 8, 12 relative to s = 12, %) and L = cycles x s (cycles, ns):

| row | s=4 | s=6 | s=8 | L (s = 1, 2, 3) cycles | L ns | L (s = 1 only) cycles | L ns | L (s = 3 only) cycles |
|---|---|---|---|---|---|---|---|---|
| naive I = 0 | 6.3 [5.7, 6.4] | -0.1 [-0.1, -0.0] | -1.2 [-1.3, -1.1] | 1717 [1656, 1767] | 1071 [1069, 1072] | 1634 [1529, 1690] | 971 [926, 972] | 1717 [1656, 1767] |
| opt I = 128 | 29.0 [28.3, 29.5] | -0.4 [-0.5, -0.4] | -2.7 [-2.7, -2.4] | 1900 [1892, 1917] | 1264 [1251, 1266] | 1898 [1824, 1917] | 1179 [1121, 1183] | 1896 [1889, 1898] |

## Condition c: n = 148 urand (cap)

### cyc

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1637 [1635, 1638] | 1084 [1083, 1084] | 761 [760, 761] | 723 [723, 724] | 677 [676, 677] | 657 [656, 657] | 642 [640, 647] |
| opt I = 128 | 1873 [1873, 1874]* | 1275 [1264, 1276] | 691 [689, 693]* | 641 [640, 646] | 458 [456, 461] | 442 [441, 447] | 453 [452, 458] |
| opt I = 192 | 1984 [1982, 1985]* | 1399 [1389, 1400] | 702 [700, 708]* | 686 [682, 690] | 458 [457, 459] | 447 [447, 448] | 459 [458, 461] |

### ns

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 833 [832, 834] | 552 [551, 552] | 387 [387, 387] | 368 [368, 368] | 345 [345, 345] | 334 [334, 335] | 329 [329, 330] |
| opt I = 128 | 1015 [1014, 1017]* | 692 [691, 692] | 456 [453, 457]* | 439 [435, 440] | 389 [388, 393] | 387 [385, 390] | 389 [388, 391] |
| opt I = 192 | 1078 [1077, 1078]* | 759 [758, 759] | 503 [499, 504]* | 497 [491, 497] | 448 [439, 451] | 444 [437, 448] | 449 [440, 451] |

### MHz

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 1964 [1963, 1965] | 1964 [1962, 1965] | 1964 [1963, 1965] | 1964 [1963, 1965] | 1964 [1963, 1965] | 1964 [1963, 1965] | 1950 [1944, 1962] |
| opt I = 128 | 1845 [1843, 1847]* | 1843 [1827, 1845] | 1516 [1508, 1530]* | 1459 [1455, 1486] | 1176 [1169, 1183] | 1147 [1132, 1148] | 1166 [1160, 1170] |
| opt I = 192 | 1842 [1838, 1842]* | 1845 [1830, 1847] | 1396 [1389, 1419]* | 1380 [1372, 1404] | 1024 [1013, 1041] | 1007 [998, 1023] | 1026 [1018, 1040] |

### TB/s

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 2.91 [2.91, 2.91] | 4.39 [4.39, 4.40] | 6.26 [6.26, 6.26] | 6.59 [6.58, 6.59] | 7.04 [7.04, 7.04] | 7.25 [7.25, 7.25] | 7.36 [7.36, 7.37] |
| opt I = 128 | 2.39 [2.38, 2.39]* | 3.51 [3.50, 3.51] | 5.32 [5.31, 5.36]* | 5.52 [5.51, 5.57] | 6.23 [6.17, 6.25] | 6.26 [6.22, 6.30] | 6.23 [6.20, 6.25] |
| opt I = 192 | 2.25 [2.25, 2.25]* | 3.20 [3.19, 3.20] | 4.82 [4.81, 4.86]* | 4.88 [4.88, 4.94] | 5.41 [5.37, 5.53] | 5.46 [5.41, 5.55] | 5.40 [5.38, 5.51] |

### W

| row | s=1 | s=2 | s=3 | s=4 | s=6 | s=8 | s=12 |
|---|---|---|---|---|---|---|---|
| naive I = 0 | 557 [555, 567] | 704 [692, 720] | 879 [869, 883] | 923 [896, 960] | 970 [957, 993] | 1002 [991, 1008] | 983 [972, 1011] |
| opt I = 128 | 665 [656, 678]* | 848 [839, 852] | 985 [983, 1004]* | 1008 [979, 1012] | 998 [985, 1037] | 996 [983, 1012] | 995 [982, 1007] |
| opt I = 192 | 718 [703, 728]* | 907 [894, 912] | 994 [981, 1010]* | 993 [982, 1008] | 997 [982, 1038] | 1006 [983, 1009] | 982 [978, 984] |

(* = arm KL: opt without C2, odd s). KL bridge rows (I = 128, cycles):

| | s=2 | s=4 |
|---|---|---|
| KL I = 128 | 1150 [1142, 1151] | 571 [569, 582] |
| opt I = 128 | 1275 [1264, 1276] | 641 [640, 646] |

Flatness above the knee (cycles at s = 4, 6, 8, 12 relative to s = 12, %) and L = cycles x s (cycles, ns):

| row | s=4 | s=6 | s=8 | L (s = 1, 2, 3) cycles | L ns | L (s = 1 only) cycles | L ns | L (s = 3 only) cycles |
|---|---|---|---|---|---|---|---|---|
| naive I = 0 | 12.6 [11.8, 13.1] | 5.3 [4.7, 5.8] | 2.2 [1.6, 2.6] | 2167 [2167, 2169] | 1104 [1103, 1104] | 1637 [1635, 1638] | 833 [832, 834] | 2282 [2281, 2283] |
| opt I = 128 | 41.6 [39.9, 42.8] | 0.9 [0.7, 1.4] | -2.5 [-2.6, -2.3] | 2072 [2066, 2078] | 1367 [1358, 1370] | 1873 [1873, 1874] | 1015 [1014, 1017] | 2072 [2066, 2078] |
| opt I = 192 | 49.1 [48.7, 50.3] | -0.3 [-0.5, -0.2] | -2.7 [-2.9, -2.4] | 2106 [2100, 2124] | 1509 [1497, 1512] | 1984 [1982, 1985] | 1078 [1077, 1078] | 2106 [2100, 2124] |

```
