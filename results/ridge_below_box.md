# Below the ridge, phase C "box": cost per TMA operation against cost per byte

Files: kernel/ridge/tma_box.cu (build/ridge/tma_box), harness/configs.py (sets bxbox_*), analysis/ridge_below_box.py.
Data: the rows of these jobs in `LM_DATA` (`LM_DATA=<your data dir> python3 ridge_below_box.py`). The mechanism and the fix are summarized in `results/ridge_below.md`.
Jobs: smoke 25143 (2 GPUs, boards D1, DF), main 25148 (sets bxbox_ref, bxbox, bxbox_pf, bxbox_mc; boards 52, 61, 9D, C3; no hang, no skipped row).
Seeds 700-749 (smoke 700, bxbox 710, pf 720, mc 730, ref 740). 2 rounds (ABBA). Tables: median [min, max] over boards (per-board median over rounds first).

## Question
The ridge kernel has a per-SM floor of about 430 SM cycles per 16 KB tile (TMA only) and 438-440 (opt I = 128/192). Is the floor
a cost per TMA operation (box), per slot (mbarrier ring step), or per byte into the SM?

## Method
Code change (copy of producer_variants.cu, PV 1-6 removed):
- `box=<rows>` 32 / 64 / 128 / 256 (inner dim 64 bf16 = 128 B, SW128). 16 KB slot = 4 x 32, 2 x 64, 1 x 128 rows. box=256: a 32 KB slot, one box, ring of 6 slots
  (12 x 16 KB of smem). The MMA side then does two 128-row tiles per slot (NK MMAs each, one commit per slot or per two slots). Naive I > 0 is not built for box 256.
- `pf=1`: the producer issues `cp.async.bulk.prefetch.tensor.2d.L2` for the same boxes in a loop (timer read per 16 slots, window counter in the producer). I = 0 only, no MMA warp.
- `mc=1`: cluster of 2 CTAs, box 64. The pair walks the same region. Each CTA issues one of the two 64-row boxes of each tile with `.multicast::cluster` (mask 3); each SM still gets 16 KB per tile with 1 TMA op per tile. `empty[]` has count 2 (plain arrive or `tcgen05.commit...multicast::cluster` goes to both CTAs). Stop: timeouts instead of the exact stop tile, 3 ms drain, cluster sync.
- New config keys `box`, `pf`, `mc`; the JSON has `box`, `pf`, `mc`, `nbox`.

SASS check (default setting, box 128, MODE 0, against build/ridge/producer_variants pv = 0; naive and opt NK = 2, 3, 4): the whole kernel has the same instruction count
(1264 / 3520 / 3840 / 4096) and differs in only 4 lines: the constant-bank offsets of `dur_ns` / `win` fields (c[0x0][0x508/0x50c] -> c[0x0][0x600/0x604]), because the Params struct
has two more tensor maps. The MMA loop and the producer loop are identical. For box 256 the MMA count per slot is 2 x NK (24 for NK = 2, as in the default);
the new paths (box 256, pf, mc) have no reference SASS.
A/B (same job, same boards, same keys, n = 32 zero and n = 148 urand/zero, naive I = 0, opt I = 128/192): per-board difference 0.00 % (range -0.15 to +0.10 %), clock the same. Within the 1 % rule.
(The smoke job 25143 found a bug in the first mc build: opt mc waited on the wrong empty barrier with C2 and stalled. Fixed before the main job; the smoke rows of mc are not used. The smoke also used the `release.cluster` remote arrive; the main job uses the plain CUTLASS form. I did not isolate which of the two changes made naive mc fast: the smoke rows showed 2050 cycles per tile, the main rows 491.)

## What the data say

Part 1, box sweep, n = 32 zero (no cap), naive I = 0, cycles per 16 KB:
box 32: 604, box 64: 491, box 128: 428, box 256 (32 KB slot): 219 (= 438 per 32 KB slot).
- A 16 KB slot costs 57 cycles per extra box (naive fit over boxes 32-128: a = 58, b = 372, residual 3 cycles; opt I = 128: a = 55, b = 384; opt I = 192: a = 57, b = 386).
- The fixed part is per slot, not per byte: one box of 32 KB in one slot costs 438 cycles, only +10 cycles more than one 16 KB slot. Per-slot fit (naive, x = boxes per slot over the 4 points): a = 57, b_slot = 376, residual 5 cycles. A per-16-KB fit over the 4 points fails (residual 89 cycles). Per byte: about +10 cycles for +16 KB, i.e. 0.0006 cycle per byte.
- Does the 32 KB box lower the floor per 16 KB? Yes, by 49 % for TMA only (428 -> 219). With the MMA: opt I = 128 275 cycles per 16 KB (-38 %); the tensor work is 256 cycles per tile, so it is then 7 % above the MMA bound; opt I = 192 384 (= the MMA bound 2 I, -13 %). At I = 128 and 192 the load floor is no longer the limit with a 32 KB slot.
- The opt arms sit +2 (box 32) to +12 (box 128) cycles above naive; the slope in boxes is the same.
- n = 148 urand (the power cap): naive I = 0 does not change (HBM-bound, 7.3 TB/s at every box size; box 256 -1.2 %). opt I = 128: box 32 -9.5 %, box 64 -2.6 %, box 128 797 TFLOP/s, box 256 +7.7 % (858 TFLOP/s, clock 732 MHz). opt I = 192: -6.7 / -2.1 / 0 / +3.2 %. A cheaper box raises the rate at the cap, and more bytes per second means a lower clock (1424 / 1265 / 1164 / 732 MHz at I = 128).
- n = 148 zero (no cap): opt rate equals the HBM bandwidth (610 cycles per tile) at all box sizes; box 256 is -1.1 to -1.6 %, box 32 -0.7 to -1.4 %.

Part 2, L2 prefetch (no bytes into the SM), issue cost per box (cycles, n = 8 / 32 / 148):
box 32: 67 / 69 / 66, box 64: 91 / 91 / 91, box 128: 141 / 140 / 160, box 256: 262 / 275 / 320. Clock about 1.98 GHz.
- Cycles per box grow with the box size: about 42 cycles per op + 0.8 cycle per row (128 B), i.e. the request generation is a per-byte (per line) rate of about 160 B per cycle per SM, with a small fixed part. A 16 KB tile is issued in 140 cycles (box 128), a third of the 430-cycle floor. So the floor is not the TMA request generation.
- Caveat: a prefetch has no back-pressure. At n = 148 the requested rate is 30 TB/s (HBM peak is about 8 TB/s), so most of these requests cannot be real HBM reads. The row only bounds the issue rate; it says nothing about HBM traffic (I did not read it).
- Conclusion (with that caveat): the floor lies behind the issue, in the path that brings the data into the SM and completes the slot (smem fill, mbarrier completion).

Part 3, multicast pair (box 64), cycles per 16 KB tile per SM:
- n = 32 zero: naive 492 (box 64 without mc: 491), opt I = 128 483 (492), opt I = 192 483 (500). Half the TMA ops per SM does not lower the floor (at most -2 % to -3 % for opt).
- n = 148: naive 491 (the pair needs half of the HBM bytes, so no HBM limit: 644 without mc); opt zero 483; opt urand I = 128 488 at 1510 MHz, I = 192 492 at 1351 MHz (box 64 without mc: 503 at 1265 and 516 at 1129 MHz; these runs are at different clocks).
- So the cost is not per issued operation. With mc each SM issues one op per tile but still receives two boxes per slot and pays the same 2-box cost: the per-box cost (57 cycles) is on the receiving side (data landing and completion in the SM), not in the issue.

## Settled
- The floor is per slot (about 376 cycles for a slot with one box) plus about 57 cycles per box received. It is not per byte (+10 cycles for twice the bytes per slot).
- A 32 KB slot (one 256-row box) halves the floor per 16 KB for TMA only and puts opt I = 128/192 at the MMA bound at n = 32. At the cap it raises opt I = 128 by 7.7 % and I = 192 by 3.2 %.
- The TMA issue is not the limit (prefetch issues 16 KB in about 140 cycles; multicast halves the issued ops and gives no gain).

## Not settled
- What the 376 cycles per slot are made of (full-barrier completion, smem write latency, ring turnaround). Only slot size and boxes per slot were varied. The ring depth (6 vs 12 slots at box 256) changed together with the slot size.
- Prefetch rows say nothing on HBM traffic (no counters). The mc rows are one build with a fix between smoke and main; correctness of the multicast data was not checked (no data check, as in all arms), only that the barriers complete and the rate is steady.
- Box 256 at I = 128 and 192 is MMA-bound, so its load floor is only bounded above (275 / 384 per 16 KB), not measured. I = 64 with a 32 KB slot was not built.
- mc with an odd n, a pair on non-adjacent SMs, and box 128 with mc (the 16 KB data from two 8 KB boxes only) were not run.

## Script output (analysis/ridge_below_box.py)

# bxbox (job 25148): boards 52, 61, 9D, C3; dropped rows {}

## Part 1: box sweep, n = 32, zero data (no cap): cycles per 16 KB tile, median [min, max] over boards

| arm | box 32 (4 x 32) | box 64 (2 x 64) | box 128 (1 x 128) | box 256 (1 x 256, 32 KB slot) |
|---|---|---|---|---|
| naive I=0 | 604 [603, 604] | 491 [491, 491] | 428 [428, 428] | 219 [219, 219] |
| opt I=128 | 606 [605, 606] | 492 [492, 492] | 440 [440, 440] | 275 [275, 275] |
| opt I=192 | 613 [612, 613] | 500 [500, 500] | 442 [442, 443] | 384 [384, 385] |

ns:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 307 [307, 308] | 250 [250, 250] | 218 [218, 218] | 111 [111, 112] |
| opt I=128 | 328 [327, 329] | 266 [266, 267] | 238 [238, 239] | 149 [148, 149] |
| opt I=192 | 331 [331, 332] | 270 [270, 271] | 239 [239, 240] | 208 [207, 208] |

MHz:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 1965 [1963, 1965] | 1965 [1963, 1965] | 1965 [1963, 1965] | 1964 [1962, 1965] |
| opt I=128 | 1849 [1844, 1850] | 1850 [1845, 1851] | 1849 [1843, 1850] | 1849 [1845, 1852] |
| opt I=192 | 1850 [1845, 1852] | 1850 [1844, 1852] | 1849 [1845, 1852] | 1850 [1845, 1852] |

W:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 373 [361, 382] | 398 [392, 410] | 426 [413, 432] | 564 [556, 568] |
| opt I=128 | 394 [387, 403] | 427 [422, 429] | 443 [438, 445] | 565 [559, 572] |
| opt I=192 | 406 [399, 422] | 444 [438, 445] | 463 [455, 477] | 499 [490, 505] |

### Fit: cycles per 16 KB = a x (boxes per 16 KB) + b (per board, then median [min, max]); x = 4, 2, 1, 0.5 (boxes 32, 64, 128, 256)

| arm | fit | a: cycles per box | b: cycles per 16 KB | max residual, cycles |
|---|---|---|---|---|
| naive I=0 | 4 points (32-256) | 93.1 [92.9, 93.1] | 261 [261, 261] | 88.6 [88.3, 88.7] |
| naive I=0 | 3 points (32-128) | 58.2 [58.2, 58.3] | 372 [371, 372] | 2.7 [2.7, 2.7] |
| opt I=128 | 4 points (32-256) | 81.4 [81.4, 81.5] | 301 [300, 301] | 66.4 [66.3, 66.5] |
| opt I=128 | 3 points (32-128) | 55.4 [55.3, 55.4] | 384 [383, 384] | 2.2 [2.1, 2.2] |
| opt I=192 | 4 points (32-256) | 62.5 [62.5, 62.5] | 368 [367, 368] | 14.6 [14.6, 14.7] |
| opt I=192 | 3 points (32-128) | 56.7 [56.7, 56.7] | 386 [386, 386] | 0.6 [0.5, 0.7] |

### Per-slot model: cycles per slot = a x (boxes per slot) + b_slot (slot = 16 KB for boxes 32-128, 32 KB for box 256); x = 4, 2, 1, 1

| arm | a: cycles per box | b_slot: cycles per slot | max residual, cycles |
|---|---|---|---|
| naive I=0 | 57.0 [56.8, 57.0] | 376 [376, 377] | 5.0 [4.9, 5.5] |
| opt I=128 | 36.9 [36.8, 36.9] | 448 [448, 448] | 64.7 [64.3, 64.9] |
| opt I=192 | 2.4 [2.4, 2.5] | 576 [576, 576] | 190.0 [189.9, 190.3] |

### 32 KB box (box 256) against box 128 at n = 32 zero: cycles per 16 KB, difference %

| arm | box 256 / box 128 - 1, % |
|---|---|
| naive I=0 | -48.9 [-48.9, -48.8] |
| opt I=128 | -37.6 [-37.7, -37.5] |
| opt I=192 | -13.1 [-13.1, -13.1] |

## n = 148, urand data (the cap for urand): rate per box size

TB/s:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 7.34 [7.34, 7.35] | 7.35 [7.35, 7.36] | 7.36 [7.36, 7.37] | 7.27 [7.27, 7.28] |

TFLOP/s:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| opt I=128 | 720 [718, 726] | 778 [771, 782] | 797 [790, 803] | 858 [856, 863] |
| opt I=192 | 970 [966, 971] | 1018 [1012, 1027] | 1039 [1034, 1058] | 1072 [1066, 1096] |

cyc:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 646 [644, 649] | 644 [643, 648] | 642 [641, 647] | 655 [654, 656] |
| opt I=128 | 614 [613, 614] | 503 [502, 526] | 453 [452, 458] | 265 [261, 280] |
| opt I=192 | 624 [622, 641] | 516 [515, 516] | 459 [459, 461] | 384 [384, 385] |

MHz:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 1955 [1950, 1964] | 1954 [1950, 1964] | 1951 [1946, 1964] | 1965 [1964, 1965] |
| opt I=128 | 1424 [1420, 1434] | 1265 [1256, 1307] | 1164 [1161, 1173] | 732 [720, 778] |
| opt I=192 | 1302 [1297, 1330] | 1129 [1122, 1137] | 1027 [1019, 1043] | 885 [879, 906] |

W:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 991 [984, 1009] | 994 [983, 1010] | 997 [973, 1011] | 1006 [990, 1016] |
| opt I=128 | 983 [981, 1006] | 994 [981, 1005] | 981 [978, 984] | 1010 [983, 1036] |
| opt I=192 | 981 [980, 1034] | 1006 [982, 1011] | 994 [983, 1007] | 998 [980, 1017] |

share4:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 0.75 [0.00, 1.00] | 0.91 [0.00, 1.00] | 0.99 [0.00, 1.00] | 0.00 [0.00, 0.00] |
| opt I=128 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| opt I=192 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

rate relative to box 128, %:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | -0.3 [-0.3, -0.3] | -0.1 [-0.1, -0.1] | 0.0 [0.0, 0.0] | -1.2 [-1.3, -1.1] |
| opt I=128 | -9.5 [-10.1, -8.9] | -2.6 [-2.8, -1.8] | 0.0 [0.0, 0.0] | 7.7 [7.5, 8.2] |
| opt I=192 | -6.7 [-8.4, -6.2] | -2.1 [-3.0, -1.9] | 0.0 [0.0, 0.0] | 3.2 [3.0, 3.6] |

## n = 148, zero data (the cap for urand): rate per box size

TB/s:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 7.34 [7.33, 7.34] | 7.35 [7.35, 7.36] | 7.36 [7.36, 7.36] | 7.27 [7.27, 7.28] |

TFLOP/s:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| opt I=128 | 934 [933, 935] | 940 [940, 941] | 941 [941, 942] | 931 [929, 932] |
| opt I=192 | 1392 [1389, 1393] | 1409 [1408, 1411] | 1411 [1410, 1413] | 1389 [1388, 1391] |

cyc:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 649 [648, 650] | 648 [647, 648] | 647 [646, 648] | 655 [653, 656] |
| opt I=128 | 615 [613, 616] | 611 [609, 612] | 610 [609, 611] | 618 [616, 618] |
| opt I=192 | 618 [617, 619] | 610 [606, 611] | 610 [606, 611] | 619 [617, 621] |

MHz:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 1964 [1962, 1965] | 1964 [1962, 1965] | 1964 [1962, 1965] | 1964 [1962, 1965] |
| opt I=128 | 1851 [1848, 1852] | 1851 [1848, 1852] | 1851 [1848, 1852] | 1851 [1848, 1852] |
| opt I=192 | 1849 [1843, 1851] | 1849 [1834, 1850] | 1849 [1837, 1850] | 1849 [1838, 1851] |

W:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 750 [744, 756] | 762 [753, 769] | 751 [738, 785] | 764 [731, 782] |
| opt I=128 | 894 [885, 923] | 904 [897, 923] | 903 [900, 926] | 909 [873, 932] |
| opt I=192 | 965 [957, 1017] | 988 [958, 1008] | 979 [960, 997] | 973 [954, 986] |

share4:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| opt I=128 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| opt I=192 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

rate relative to box 128, %:
| arm | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| naive I=0 | -0.3 [-0.3, -0.3] | -0.1 [-0.1, -0.1] | 0.0 [0.0, 0.0] | -1.2 [-1.2, -1.1] |
| opt I=128 | -0.7 [-0.8, -0.7] | -0.1 [-0.1, -0.1] | 0.0 [0.0, 0.0] | -1.1 [-1.2, -1.1] |
| opt I=192 | -1.4 [-1.5, -1.3] | -0.1 [-0.1, -0.1] | 0.0 [0.0, 0.0] | -1.6 [-1.6, -1.5] |

## Part 2: L2 prefetch (job 25148), I = 0; dropped rows {}

Issue rate per SM. cycles per box = cycles per 16 KB / (boxes per 16 KB). Requests are not back-pressured by the SM.

n = 8 (zero):
|  | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| cyc | 267.3 [261.6, 269.4] | 181.3 [180.0, 183.4] | 140.8 [139.2, 146.9] | 131.0 [129.5, 131.8] |
| ns | 133.4 [133.3, 133.5] | 91.6 [91.6, 91.7] | 70.8 [70.7, 70.8] | 65.9 [65.5, 66.3] |
| TB/s | 0.98 [0.98, 0.98] | 1.43 [1.43, 1.43] | 1.85 [1.85, 1.85] | 1.99 [1.98, 2.00] |
| MHz | 2003 [1959, 2020] | 1977 [1964, 2002] | 1990 [1965, 2077] | 1984 [1977, 1995] |
| W | 300 [290, 302] | 327 [319, 331] | 353 [342, 361] | 360 [350, 364] |
| cycles per box | 66.8 [65.4, 67.3] | 90.6 [90.0, 91.7] | 140.8 [139.2, 146.9] | 262.1 [259.1, 263.6] |

n = 32 (zero):
|  | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| cyc | 273.8 [264.7, 280.1] | 182.4 [182.2, 184.5] | 139.9 [139.2, 140.1] | 137.3 [134.4, 138.2] |
| ns | 133.4 [133.3, 133.5] | 91.7 [91.6, 91.8] | 70.8 [70.7, 70.9] | 69.4 [67.9, 69.6] |
| TB/s | 3.93 [3.93, 3.93] | 5.72 [5.71, 5.72] | 7.41 [7.40, 7.41] | 7.56 [7.54, 7.73] |
| MHz | 2053 [1985, 2098] | 1991 [1987, 2011] | 1977 [1966, 1978] | 1980 [1975, 1989] |
| W | 455 [449, 466] | 538 [526, 546] | 592 [580, 603] | 591 [582, 609] |
| cycles per box | 68.5 [66.2, 70.0] | 91.2 [91.1, 92.3] | 139.9 [139.2, 140.1] | 274.5 [268.8, 276.4] |

n = 148 (zero):
|  | box 32 | box 64 | box 128 | box 256 |
|---|---|---|---|---|
| cyc | 263.7 [261.6, 266.0] | 182.4 [180.6, 182.8] | 160.1 [159.8, 160.7] | 160.2 [159.9, 160.3] |
| ns | 133.4 [133.4, 133.6] | 91.6 [91.6, 91.8] | 80.7 [80.6, 80.9] | 80.8 [80.8, 81.0] |
| TB/s | 18.18 [18.15, 18.18] | 26.46 [26.43, 26.47] | 30.06 [29.98, 30.09] | 30.00 [29.93, 30.03] |
| MHz | 1976 [1961, 1994] | 1991 [1971, 1992] | 1984 [1982, 1987] | 1981 [1979, 1982] |
| W | 667 [661, 686] | 712 [705, 720] | 749 [741, 756] | 737 [729, 743] |
| cycles per box | 65.9 [65.4, 66.5] | 91.2 [90.3, 91.4] | 160.1 [159.8, 160.7] | 320.4 [319.9, 320.6] |

## Part 3: multicast pair, box 64 (job 25148); dropped rows {}

n = 32, zero: cycles per 16 KB tile per SM
| arm | mc (box 64) | no mc box 64 | no mc box 128 | MHz mc | W mc |
|---|---|---|---|---|---|
| naive I=0 | 492 [491, 492] | 491 [491, 491] | 428 [428, 428] | 1965 [1963, 1965] | 326 [319, 333] |
| opt I=128 | 483 [483, 483] | 492 [492, 492] | 440 [440, 440] | 1851 [1844, 1852] | 363 [360, 370] |
| opt I=192 | 483 [483, 484] | 500 [500, 500] | 442 [442, 443] | 1852 [1845, 1852] | 374 [367, 377] |

n = 148, urand: cycles per 16 KB tile per SM
| arm | mc (box 64) | no mc box 64 | no mc box 128 | MHz mc | W mc |
|---|---|---|---|---|---|
| naive I=0 | 491 [491, 492] | 644 [643, 648] | 642 [641, 647] | 1964 [1963, 1965] | 776 [766, 784] |
| opt I=128 | 488 [487, 488] | 503 [502, 526] | 453 [452, 458] | 1510 [1503, 1525] | 989 [970, 1010] |
| opt I=192 | 492 [492, 505] | 516 [515, 516] | 459 [459, 461] | 1351 [1342, 1377] | 997 [974, 1005] |

n = 148, zero: cycles per 16 KB tile per SM
| arm | mc (box 64) | no mc box 64 | no mc box 128 | MHz mc | W mc |
|---|---|---|---|---|---|
| naive I=0 | 491 [491, 492] | 648 [647, 648] | 647 [646, 648] | 1964 [1963, 1965] | 610 [603, 617] |
| opt I=128 | 483 [483, 483] | 611 [609, 612] | 610 [609, 611] | 1849 [1846, 1850] | 771 [764, 775] |
| opt I=192 | 483 [483, 484] | 610 [606, 611] | 610 [606, 611] | 1848 [1846, 1850] | 871 [862, 888] |

## A/B: build/ridge/producer_variants (bxbox_ref, job 25148) against tma_box at box 128 (bxbox); dropped rows {}

| arm | n data | rate ref | rate tma_box | tma_box / ref - 1, % (per board) | MHz ref | MHz tma_box |
|---|---|---|---|---|---|---|
| naive I=0 | 32 zero | 2.41 [2.40, 2.41] | 2.41 [2.40, 2.41] | 0.00 [0.00, 0.01] | 1965 [1962, 1965] | 1965 [1963, 1965] |
| opt I=128 | 32 zero | 282 [281, 282] | 282 [281, 282] | 0.01 [-0.01, 0.03] | 1849 [1842, 1850] | 1849 [1843, 1850] |
| opt I=192 | 32 zero | 421 [420, 422] | 421 [420, 422] | 0.01 [-0.04, 0.04] | 1849 [1845, 1852] | 1849 [1845, 1852] |
| naive I=0 | 148 urand | 7.36 [7.36, 7.37] | 7.36 [7.36, 7.37] | 0.00 [-0.01, 0.01] | 1952 [1947, 1964] | 1951 [1946, 1964] |
| opt I=128 | 148 urand | 797 [791, 802] | 797 [790, 803] | -0.01 [-0.05, 0.04] | 1165 [1162, 1172] | 1164 [1161, 1173] |
| opt I=192 | 148 urand | 1039 [1035, 1057] | 1039 [1034, 1058] | -0.02 [-0.15, 0.10] | 1027 [1020, 1040] | 1027 [1019, 1043] |
| naive I=0 | 148 zero | 7.36 [7.36, 7.36] | 7.36 [7.36, 7.36] | 0.00 [0.00, 0.01] | 1964 [1962, 1965] | 1964 [1962, 1965] |
| opt I=128 | 148 zero | 941 [940, 942] | 941 [941, 942] | -0.00 [-0.04, 0.05] | 1850 [1848, 1852] | 1851 [1848, 1852] |
| opt I=192 | 148 zero | 1411 [1410, 1412] | 1411 [1410, 1413] | -0.00 [-0.01, 0.01] | 1849 [1836, 1851] | 1849 [1837, 1850] |

