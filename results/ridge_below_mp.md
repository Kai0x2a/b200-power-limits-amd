# More than one producer per SM: is the floor the issue loop or the SM hardware? (experiment mp)

Question: the ridge kernel has a per-SM floor of about 430 (TMA only) to 440 (opt) SM cycles per 16 KB tile
(`results/ridge_below.md`). Is that the issue loop of the one producer thread (software, avoidable), or the SM hardware
(TMA unit, smem fill, network port)?

- Script: `analysis/ridge_below_mp.py` (full output at the end). Kernel: `kernel/ridge/producer_threads.cu` (`make build/ridge/producer_threads`).
  Configs: `harness/configs.py` (sets bxmp, bxmp_ref, bxmp_smoke). Data: the rows of job 25150 in `LM_DATA`
  (`LM_DATA=<your data dir> JOB_BXMP_REF=25150 python3 ridge_below_mp.py`; see `analysis/ridge_below_data.py`).
- The mechanism and the fix are summarized in `results/ridge_below.md`.

## Answer

1. **The floor is mostly the single producer loop, not the SM hardware.** Per SM, at n = 32 and no cap, cycles per 16 KB tile:

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| 1 CTA, 1 producer, 12 slots (default) | 428 | 437 | 437 |
| 2 producer threads in one CTA (np=2, 12 slots) | 296 | 257 | 384 |
| 2 CTAs on the SM (cps=2; naive 2 x 6 slots, opt 2 x 4 slots) | 215 | 339 (ring of 4 is short; see 3) | 392 |
| 2 CTAs, 2 producers each (cps=2, np=2) | 198 | 349 | 397 |
| tensor time of the tile (2 I) | - | 256 | 384 |

   Two CTAs on one SM (both measured on the SM: 2 CTAs with traffic on every active SM, byte split 0.999-1.000) give
   half the cycles per tile for the TMA-only stream (215 = 428 / 2). Two producers in one CTA give 296 (naive) and bring
   opt to the tensor time: 257 at I = 128 (2 I = 256) and 384 at I = 192 (2 I = 384). So the SM can take 2x the tile rate of the
   default kernel. The floor of 430-440 is the issue/consume path of one producer (and one CTA), which a production kernel can avoid.
2. **A second limit exists that this study did not separate.** Naive I = 0, one CTA, np = 2: 296, not 215. Two CTAs with
   2 producers: 198 per SM (5.2 TB/s over 32 SMs; 83 B per SM cycle). Possible causes: the one consumer warp of the CTA
   (poll + arrive per tile), a shared-barrier path, or (with the smid < 32 set used by cps rows) a port / GPC bandwidth limit
   (SMs 0-31 may sit in few GPCs; not checked). The cps = 1 rows use the same SMs and give 427, so the set itself does not
   change the default floor.
3. **Under the cap (n = 148, urand) the rate rises for opt, but only up to what the power allows.** Rate against the default
   (np = 1, 1 CTA, 12 slots), median [min, max] over 4 boards:

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| np=2 | +0.2 % [0.2, 0.2] | **+6.7 % [5.9, 7.1]** (cycles 449 -> 257, clock 1159 -> 707 MHz) | +1.7 % [1.3, 2.4] (455 -> 384, 1025 -> 879 MHz) |
| cps=2 (ns 6 / 4 per CTA) | -0.6 % | +5.2 % [3.8, 5.9] (320 cycles, 868 MHz) | +2.4 % [2.4, 3.4] (385, 890 MHz) |

   With np = 2, opt gets 99.6 % (I = 128: 257 cycles against 2 I = 256) and 100 % (I = 192: 384 against 384) of the tensor
   roofline at its own clock. But the clock falls (1159 -> 707 MHz at I = 128) because the SM now draws more power at the
   same cap, so the rate rises by 6.7 % and not by the 17 % the cycles suggest. It is still 854 TFLOP/s, below the 942 TFLOP/s
   of the HBM roofline at I = 128 with no cap. Naive I = 0 and all rows at n = 148 with zero data are at the HBM bandwidth (7.36 TB/s)
   and do not change.
4. **Ring depth.** One CTA with 6 slots (naive) is already short of slots at n = 148 (7.04 TB/s, -4.4 %); 2 CTAs x 6 slots
   recover 7.32 (-0.6 %). opt with 4 slots in one CTA: 615-679 cycles at n = 32 (latency of the ring), so 2 x 4 slots
   (339 / 392) are not a clean test of the floor; the np = 2 rows (12 slots) are.

## Method

- **producer_threads.cu** = producer_variants.cu plus: `np=1|2` (template NP): np = 2 adds a producer thread, thread 64 in an extra warp (CTA of 96
  threads; the MMA warp is still warp 1 only: TMEM alloc/dealloc and the MMA role run on tid 32-63). Producer k issues
  tiles t % 2 == k with the same ring, the same barriers and the same `full` expect_tx; the stop count is the minimum of both
  producers' first not-issued tile (shared atomicMin). `ns=` (template S): ring slots per CTA (12; 6 for I = 0, where the
  CTA has no B tile; 4 and 8 for opt). `cps=1|2`: the grid has cps x 148 blocks; a block reads %smid, is active if smid < n,
  takes ring region smid x cps + k (k from a global atomic per SM); idle blocks on SMs >= n stay resident to the end so no
  CTA lands on the free slot; dynamic smem is the full 225 KB for cps = 1 (one CTA per SM) and the CTA size (99 KB) for
  cps = 2. The cuda occupancy API says 1 CTA/SM for these kernels; the measured count is 2 (JSON `cps_min` / `cps_max`,
  per SM with traffic) and the 2 CTAs split the bytes 0.996-1.000. n = number of SMs; cycles per tile are per SM
  (both CTAs). Rows without `cps=` use the producer_variants.cu block selection (b < n).
- **SASS check** (default np = 1, S = 12 against `build/ridge/producer_variants`, same V, NK, PV): the MMA loops (UTCHMMA
  windows) are identical in naive, opt I = 128 and opt I = 192 (0 differences, register names normalized). The naive producer
  loop is identical (64 instructions). The opt producer loops have 64 vs 66 instructions in the loop with a small change
  of the mix of address / integer ops (a few IMAD / LEA / R2UR / UIADD3; the same TMA, barrier and timer instructions). The
  setup code differs (the cps selection).
- **A/B** (same job, same 4 boards, n = 148, bxmp_ab on producer_threads default against bxmp_ref on below pv = 0): per-board rate
  difference -0.01 / 0.00 (naive I = 0 urand / zero), +0.21 [0.08, 0.35] (opt 128 urand), 0.00 (opt 128 zero), +0.26 [0.00, 0.47]
  (opt 192 urand), +0.01 (opt 192 zero) %. Required: within 1 %. Passed.
- Rows: variant A (np = 1, 2; naive I = 0, opt 128, 192), variant B (cps / ns / np as in the tables), conditions n = 32 zero,
  n = 148 zero, n = 148 urand; A/B rows. 2 rounds (ABBA), seeds 750-779.

## Test conditions

| Item | Value |
|---|---|
| Jobs | smokes 25141 (aborted at cps = 2, occupancy check), 25144 (same), 25147 (cps = 2 ran; idle CTAs of SMs >= n exited, so the 2 CTAs did not share an SM at n = 32), 25149 (fix: idle CTAs stay resident; ok); main 25150 (bxmp + bxmp_ref, 4 GPUs, queued in main because the priority quota was used) |
| Boards (25150) | 1B, 52, 61, 9D (bus 43 skipped) |
| Run | 3.5 s per row, window 0.4-0.95, 300 ms idle before each row, 132 + 12 rows per GPU, 0 hangs |
| Warnings | the occupancy API warning (see Method) appears in all cps = 2 rows' stderr |

## What is settled

- At n = 32 with no cap, the per-SM floor (428 naive / 437 opt) is not an SM hardware limit: two CTAs per SM halve it for
  the TMA-only stream (215), and two producers in one CTA bring opt to the tensor time (257 at I = 128, 384 at I = 192).
- Under the cap the single producer costs opt about 7 % of rate at I = 128 (+6.7 % with np = 2) and about 2 % at I = 192 (+1.7 %).
  It does not reach the HBM roofline there because the clock falls when the SM works harder.
- With no cap at n = 148 (HBM bound) none of the variants changes the rate (< 0.3 %).

## What is not settled

- What limits the SM at about 200 cycles per tile (naive, cps = 2 np = 2: 198) and the one-CTA np = 2 floor of 296 (naive):
  consumer warp, barrier path, TMA unit, or a GPC / port limit of the smid < 32 SM set. Not tested: np = 3-4, three CTAs,
  a different consumer loop, other SM sets.
- opt with 2 CTAs and 4 slots each is ring-limited (latency), so it does not show the hardware limit; opt at 2 x 6 slots does
  not fit in smem (32 KB B tile per CTA).
- Correctness of the data was not checked (as in producer_variants.cu); np = 2 and cps = 2 change the order of the loads only.
- 4 boards, one node.

# Script output: python ridge_below_mp.py

# mp: job 25150, boards 1B, 52, 61, 9D, hangs 0

## A/B: bxmp_ab (build/ridge/producer_threads, defaults) against bxmp_ref (build/ridge/producer_variants pv = 0), n = 148

| arm | I | data | rate ref | rate mp | mp / ref - 1, % per board: median [min, max] | MHz ref | MHz mp |
|---|---|---|---|---|---|---|---|
| naive | 0 | urand | 7.36 [7.36, 7.37] | 7.36 [7.36, 7.37] | -0.01 [-0.01, 0.00] | 1956 [1925, 1965] | 1956 [1934, 1965] |
| naive | 0 | zero | 7.36 [7.36, 7.36] | 7.36 [7.36, 7.36] | 0.00 [-0.00, 0.00] | 1964 [1962, 1965] | 1965 [1962, 1965] |
| opt | 128 | urand | 797 [791, 819] | 800 [792, 820] | 0.21 [0.08, 0.35] | 1168 [1157, 1193] | 1161 [1152, 1184] |
| opt | 128 | zero | 941 [941, 942] | 941 [941, 942] | 0.00 [-0.01, 0.01] | 1848 [1833, 1851] | 1848 [1834, 1850] |
| opt | 192 | urand | 1047 [1034, 1063] | 1049 [1036, 1069] | 0.26 [-0.00, 0.47] | 1032 [1019, 1048] | 1024 [1013, 1043] |
| opt | 192 | zero | 1411 [1410, 1412] | 1411 [1411, 1413] | 0.01 [0.01, 0.03] | 1848 [1834, 1850] | 1845 [1834, 1851] |

## Variant A (two producer threads in one CTA): naive I = 0, 12 slots, 1 CTA per SM

cycles per tile per SM:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 428 [428, 428] | 647 [646, 648] | 644 [641, 648] |
| np=2 | 296 [296, 296] | 646 [645, 647] | 640 [633, 647] |

SM clock, MHz:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 1964 [1963, 1965] | 1965 [1962, 1965] | 1955 [1946, 1965] |
| np=2 | 1964 [1962, 1965] | 1964 [1962, 1965] | 1948 [1924, 1965] |

rate:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 2.41 [2.40, 2.41] | 7.36 [7.36, 7.36] | 7.36 [7.35, 7.37] |
| np=2 | 3.48 [3.47, 3.48] | 7.37 [7.37, 7.37] | 7.37 [7.37, 7.38] |

power, W:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 424 [414, 432] | 749 [739, 775] | 985 [983, 1024] |
| np=2 | 489 [476, 505] | 752 [734, 771] | 1000 [971, 1010] |

np = 2 against np = 1, per board, %: n=32 zero: cycles -30.8 [-30.8, -30.8], rate 44.6 [44.5, 44.6]; n=148 zero: cycles -0.2 [-0.2, -0.1], rate 0.2 [0.1, 0.2]; n=148 urand: cycles -0.6 [-1.3, -0.0], rate 0.2 [0.2, 0.2]

## Variant A (two producer threads in one CTA): opt I = 128, 12 slots, 1 CTA per SM

cycles per tile per SM:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 437 [436, 437] | 610 [609, 610] | 449 [448, 456] |
| np=2 | 257 [257, 257] | 610 [605, 611] | 257 [257, 258] |

SM clock, MHz:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 1845 [1842, 1849] | 1849 [1845, 1850] | 1159 [1155, 1188] |
| np=2 | 1848 [1844, 1852] | 1849 [1834, 1850] | 707 [699, 725] |

rate:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 284 [283, 284] | 941 [941, 942] | 800 [791, 822] |
| np=2 | 483 [481, 483] | 940 [940, 941] | 854 [845, 871] |

power, W:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 450 [431, 451] | 895 [893, 920] | 1003 [981, 1013] |
| np=2 | 584 [568, 589] | 911 [895, 953] | 987 [985, 1008] |

np = 2 against np = 1, per board, %: n=32 zero: cycles -41.1 [-41.2, -41.1], rate 70.0 [69.9, 70.3]; n=148 zero: cycles 0.1 [-0.6, 0.1], rate -0.1 [-0.1, -0.0]; n=148 urand: cycles -42.7 [-43.6, -42.4], rate 6.7 [5.9, 7.1]

## Variant A (two producer threads in one CTA): opt I = 192, 12 slots, 1 CTA per SM

cycles per tile per SM:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 437 [437, 438] | 610 [605, 610] | 455 [454, 456] |
| np=2 | 384 [384, 384] | 609 [606, 612] | 384 [384, 385] |

SM clock, MHz:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 1847 [1843, 1852] | 1848 [1834, 1850] | 1025 [1012, 1040] |
| np=2 | 1848 [1844, 1852] | 1844 [1833, 1851] | 879 [869, 902] |

rate:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 425 [424, 426] | 1411 [1410, 1413] | 1050 [1034, 1065] |
| np=2 | 484 [483, 486] | 1408 [1407, 1410] | 1066 [1053, 1091] |

power, W:

| | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|
| np=1 | 469 [447, 486] | 968 [964, 970] | 984 [981, 986] |
| np=2 | 507 [498, 531] | 981 [976, 998] | 1008 [1006, 1014] |

np = 2 against np = 1, per board, %: n=32 zero: cycles -12.2 [-12.2, -12.2], rate 14.0 [13.9, 14.1]; n=148 zero: cycles 0.2 [-0.3, 0.3], rate -0.2 [-0.2, -0.2]; n=148 urand: cycles -15.5 [-15.7, -15.3], rate 1.7 [1.3, 2.4]

## Variant B (cps CTAs per SM, ns slots per CTA, np producers per CTA): naive I = 0

cycles per tile per SM (all CTAs of the SM):

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 428 [428, 428] | 647 [646, 648] | 644 [637, 648] |
| 1 / 6 / 1 | 6 | 427 [427, 427] | 677 [676, 677] | 677 [677, 677] |
| 2 / 6 / 1 | 12 | 215 [214, 215] | 651 [650, 652] | 648 [638, 651] |
| 2 / 6 / 2 | 12 | 198 [198, 198] | 651 [650, 652] | 645 [640, 652] |

SM clock, MHz:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 1965 [1964, 1965] | 1964 [1962, 1965] | 1955 [1935, 1965] |
| 1 / 6 / 1 | 6 | 1965 [1964, 1965] | 1965 [1962, 1965] | 1964 [1964, 1965] |
| 2 / 6 / 1 | 12 | 1965 [1963, 1965] | 1965 [1962, 1965] | 1956 [1926, 1965] |
| 2 / 6 / 2 | 12 | 1965 [1963, 1965] | 1965 [1962, 1965] | 1945 [1931, 1965] |

rate:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 2.41 [2.40, 2.41] | 7.36 [7.36, 7.37] | 7.36 [7.35, 7.37] |
| 1 / 6 / 1 | 6 | 2.41 [2.41, 2.42] | 7.04 [7.04, 7.04] | 7.04 [7.04, 7.04] |
| 2 / 6 / 1 | 12 | 4.80 [4.80, 4.80] | 7.31 [7.31, 7.32] | 7.32 [7.31, 7.32] |
| 2 / 6 / 2 | 12 | 5.19 [5.19, 5.19] | 7.31 [7.31, 7.32] | 7.32 [7.31, 7.33] |

power, W:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 414 [405, 421] | 750 [730, 760] | 980 [969, 985] |
| 1 / 6 / 1 | 6 | 422 [414, 435] | 743 [706, 755] | 960 [929, 983] |
| 2 / 6 / 1 | 12 | 581 [560, 600] | 758 [733, 765] | 994 [971, 1014] |
| 2 / 6 / 2 | 12 | 607 [595, 615] | 769 [750, 779] | 986 [978, 990] |

CTAs with traffic per active SM (cps_min / cps_max, min and max over all boards), and bytes balance of the two CTAs (bal, median): cps=1 ns=12 np=1: 1 / 1; cps=1 ns=6 np=1: 1 / 1; cps=2 ns=6 np=1: 2 / 2, bal 0.999 [0.999, 0.999]; cps=2 ns=6 np=2: 2 / 2, bal 0.999 [0.999, 0.999]

## Variant B (cps CTAs per SM, ns slots per CTA, np producers per CTA): opt I = 128

cycles per tile per SM (all CTAs of the SM):

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 436 [436, 437] | 610 [605, 610] | 449 [448, 454] |
| 1 / 8 / 1 | 8 | 427 [427, 428] | 627 [625, 628] | 442 [441, 448] |
| 1 / 4 / 1 | 4 | 615 [614, 615] | 735 [734, 735] | 643 [638, 647] |
| 2 / 4 / 1 | 8 | 339 [339, 340] | 624 [622, 625] | 320 [316, 330] |
| 2 / 4 / 2 | 8 | 349 [348, 349] | 625 [624, 625] | 313 [303, 324] |

SM clock, MHz:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 1851 [1844, 1852] | 1849 [1834, 1850] | 1163 [1157, 1188] |
| 1 / 8 / 1 | 8 | 1851 [1845, 1852] | 1849 [1842, 1850] | 1148 [1136, 1167] |
| 1 / 4 / 1 | 4 | 1851 [1845, 1852] | 1850 [1848, 1852] | 1472 [1452, 1489] |
| 2 / 4 / 1 | 8 | 1852 [1844, 1853] | 1849 [1840, 1850] | 868 [853, 909] |
| 2 / 4 / 2 | 8 | 1852 [1844, 1852] | 1849 [1848, 1850] | 837 [803, 879] |

rate:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 284 [284, 285] | 941 [941, 942] | 802 [794, 823] |
| 1 / 8 / 1 | 8 | 290 [290, 291] | 915 [914, 915] | 802 [798, 820] |
| 1 / 4 / 1 | 4 | 202 [202, 202] | 782 [781, 782] | 710 [706, 715] |
| 2 / 4 / 1 | 8 | 366 [366, 366] | 919 [919, 919] | 842 [838, 853] |
| 2 / 4 / 2 | 8 | 356 [355, 356] | 919 [919, 919] | 830 [821, 843] |

power, W:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 444 [441, 448] | 902 [869, 939] | 997 [980, 1011] |
| 1 / 8 / 1 | 8 | 448 [446, 466] | 876 [869, 886] | 1007 [983, 1009] |
| 1 / 4 / 1 | 4 | 386 [385, 402] | 796 [784, 817] | 1009 [982, 1012] |
| 2 / 4 / 1 | 8 | 514 [504, 522] | 897 [887, 905] | 987 [984, 1008] |
| 2 / 4 / 2 | 8 | 506 [493, 519] | 904 [871, 921] | 997 [979, 1013] |

CTAs with traffic per active SM (cps_min / cps_max, min and max over all boards), and bytes balance of the two CTAs (bal, median): cps=1 ns=12 np=1: 1 / 1; cps=1 ns=8 np=1: 1 / 1; cps=1 ns=4 np=1: 1 / 1; cps=2 ns=4 np=1: 2 / 2, bal 1.000 [1.000, 1.000]; cps=2 ns=4 np=2: 2 / 2, bal 0.996 [0.995, 0.996]

## Variant B (cps CTAs per SM, ns slots per CTA, np producers per CTA): opt I = 192

cycles per tile per SM (all CTAs of the SM):

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 438 [437, 438] | 609 [605, 611] | 455 [455, 456] |
| 1 / 8 / 1 | 8 | 428 [428, 429] | 632 [627, 632] | 446 [445, 446] |
| 1 / 4 / 1 | 4 | 679 [678, 680] | 781 [779, 782] | 686 [683, 692] |
| 2 / 4 / 1 | 8 | 392 [391, 392] | 629 [625, 630] | 385 [385, 387] |
| 2 / 4 / 2 | 8 | 397 [397, 398] | 630 [626, 631] | 386 [385, 387] |

SM clock, MHz:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 1852 [1845, 1852] | 1846 [1834, 1850] | 1025 [1013, 1041] |
| 1 / 8 / 1 | 8 | 1852 [1849, 1852] | 1848 [1834, 1850] | 1008 [991, 1024] |
| 1 / 4 / 1 | 4 | 1851 [1845, 1852] | 1849 [1843, 1850] | 1392 [1370, 1413] |
| 2 / 4 / 1 | 8 | 1852 [1844, 1852] | 1849 [1834, 1850] | 890 [877, 915] |
| 2 / 4 / 2 | 8 | 1852 [1849, 1852] | 1849 [1837, 1850] | 880 [868, 901] |

rate:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 426 [425, 426] | 1411 [1411, 1413] | 1049 [1037, 1066] |
| 1 / 8 / 1 | 8 | 435 [434, 436] | 1362 [1361, 1363] | 1052 [1034, 1068] |
| 1 / 4 / 1 | 4 | 274 [274, 275] | 1102 [1102, 1102] | 942 [934, 955] |
| 2 / 4 / 1 | 8 | 476 [475, 476] | 1367 [1366, 1368] | 1076 [1059, 1101] |
| 2 / 4 / 2 | 8 | 469 [469, 469] | 1366 [1365, 1366] | 1063 [1049, 1085] |

power, W:

| cps / ns / np | in flight per SM | n=32 zero | n=148 zero | n=148 urand |
|---|---|---|---|---|
| 1 / 12 / 1 | 12 | 468 [461, 478] | 977 [973, 991] | 995 [978, 1010] |
| 1 / 8 / 1 | 8 | 477 [455, 492] | 962 [918, 971] | 979 [974, 1021] |
| 1 / 4 / 1 | 4 | 384 [382, 391] | 828 [806, 847] | 981 [981, 984] |
| 2 / 4 / 1 | 8 | 497 [490, 506] | 979 [925, 998] | 994 [982, 1007] |
| 2 / 4 / 2 | 8 | 501 [484, 509] | 971 [948, 994] | 994 [984, 1008] |

CTAs with traffic per active SM (cps_min / cps_max, min and max over all boards), and bytes balance of the two CTAs (bal, median): cps=1 ns=12 np=1: 1 / 1; cps=1 ns=8 np=1: 1 / 1; cps=1 ns=4 np=1: 1 / 1; cps=2 ns=4 np=1: 2 / 2, bal 1.000 [1.000, 1.000]; cps=2 ns=4 np=2: 2 / 2, bal 0.999 [0.999, 0.999]

## n = 148 urand (the cap): rate against the default (np = 1, 1 CTA, 12 slots, bxmp_a np=1), per board %

| arm | I | variant | rate | rate vs default, % | MHz | W | cycles per tile |
|---|---|---|---|---|---|---|---|
| naive | 0 | np=2 | 7.37 [7.37, 7.38] | 0.2 [0.2, 0.2] | 1948 [1924, 1965] | 1000 [971, 1010] | 640 [633, 647] |
| naive | 0 | cps=1 ns=12 np=1 | 7.36 [7.35, 7.37] | 0.0 [-0.0, 0.0] | 1955 [1935, 1965] | 980 [969, 985] | 644 [637, 648] |
| naive | 0 | cps=1 ns=6 np=1 | 7.04 [7.04, 7.04] | -4.4 [-4.5, -4.3] | 1964 [1964, 1965] | 960 [929, 983] | 677 [677, 677] |
| naive | 0 | cps=2 ns=6 np=1 | 7.32 [7.31, 7.32] | -0.6 [-0.6, -0.5] | 1956 [1926, 1965] | 994 [971, 1014] | 648 [638, 651] |
| naive | 0 | cps=2 ns=6 np=2 | 7.32 [7.31, 7.33] | -0.6 [-0.6, -0.6] | 1945 [1931, 1965] | 986 [978, 990] | 645 [640, 652] |
| opt | 128 | np=2 | 854 [845, 871] | 6.7 [5.9, 7.1] | 707 [699, 725] | 987 [985, 1008] | 257 [257, 258] |
| opt | 128 | cps=1 ns=12 np=1 | 802 [794, 823] | 0.2 [0.1, 0.4] | 1163 [1157, 1188] | 997 [980, 1011] | 449 [448, 454] |
| opt | 128 | cps=1 ns=8 np=1 | 802 [798, 820] | 0.3 [-0.2, 0.9] | 1148 [1136, 1167] | 1007 [983, 1009] | 442 [441, 448] |
| opt | 128 | cps=1 ns=4 np=1 | 710 [706, 715] | -11.3 [-13.0, -10.6] | 1472 [1452, 1489] | 1009 [982, 1012] | 643 [638, 647] |
| opt | 128 | cps=2 ns=4 np=1 | 842 [838, 853] | 5.2 [3.8, 5.9] | 868 [853, 909] | 987 [984, 1008] | 320 [316, 330] |
| opt | 128 | cps=2 ns=4 np=2 | 830 [821, 843] | 3.5 [2.5, 4.3] | 837 [803, 879] | 997 [979, 1013] | 313 [303, 324] |
| opt | 192 | np=2 | 1066 [1053, 1091] | 1.7 [1.3, 2.4] | 879 [869, 902] | 1008 [1006, 1014] | 384 [384, 385] |
| opt | 192 | cps=1 ns=12 np=1 | 1049 [1037, 1066] | -0.1 [-0.3, 0.3] | 1025 [1013, 1041] | 995 [978, 1010] | 455 [455, 456] |
| opt | 192 | cps=1 ns=8 np=1 | 1052 [1034, 1068] | 0.2 [-0.4, 0.6] | 1008 [991, 1024] | 979 [974, 1021] | 446 [445, 446] |
| opt | 192 | cps=1 ns=4 np=1 | 942 [934, 955] | -9.9 [-12.1, -8.7] | 1392 [1370, 1413] | 981 [981, 984] | 686 [683, 692] |
| opt | 192 | cps=2 ns=4 np=1 | 1076 [1059, 1101] | 2.4 [2.4, 3.4] | 890 [877, 915] | 994 [982, 1007] | 385 [385, 387] |
| opt | 192 | cps=2 ns=4 np=2 | 1063 [1049, 1085] | 1.4 [1.0, 1.9] | 880 [868, 901] | 994 [984, 1008] | 386 [385, 387] |

