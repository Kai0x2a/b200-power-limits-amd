# Scheduling trade-off (follow-up to G4), job 24672

Kernel: build/schedule with shared work pools (Hp, Cp) and two SM groups (nh, patb). Same total work as G4 (HQ x 148 MMA batches,
CQ x 148 MB copy). 4 boards, 5 rounds, hr=none (no FFMA anywhere). Light work = HBM copy only (s ~ 0.19).
Tables: `python analysis/schedule_shared_pools.py` (qd, qt). The script output is at the end of this file.

## qd: why chunked copies are slow (knob: what sits between 15 copy chunks)
- No gap (G0.001): no cost (+0.00 ms per chunk). The phase boundary itself is free.
- Idle 1 / 5 / 20 ms: +3.9 / +2.8 / +2.2 ms per chunk. MMA gaps of ~5 / ~20 ms: +3.0 / +2.5 (zero), +3.1 / +3.5 (urand).
- Zero and urand are the same in idle gaps, so this is not the cap. The copy clock stays at 1964 MHz.
- **Prediction failed:** I predicted the cost would grow with gap length; it shrinks. The cause is not identified. A related fact:
  the pooled copy (each warp streams its own 1 MB block instead of all warps sweeping memory together) is ~30 % slower
  (copy pool done at 298 ms vs 207 ms). So copy speed depends on how the SMs' streams line up in DRAM. Any pause that
  breaks that alignment costs a few ms. Not a cap effect.

## qt: schedules of the same work
Speed-up vs A (quota copy), T_A / T_X - 1, median [min, max] over 4 boards:

| arm | urand % | zero % | cap-attributable % | heavy clock urand MHz |
|---|---|---|---|---|
| B10 (60 x ~10 ms heavy, copy between) | -3.6 [-3.8, -2.8] | -4.2 [-4.3, -3.8] | +0.7 [+0.0, +1.5] (not claimable) | 1564 |
| B20 (30 x ~20 ms) | -3.7 [-4.2, -3.0] | -4.7 [-4.8, -3.7] | +1.1 [-0.5, +1.8] (not claimable) | 1575 |
| A | 0 | 0 | 0 | 1548 |

- Chunks of 10 or 20 ms (below the 20-25 ms trigger) do not escape the sustained limiter: the heavy clock rises only
  1548 -> 1564-1575 MHz. Copy between chunks does not reset it, at any chunk length tested. Time-chunking loses 3.6-3.7 %,
  almost all of it from the copy restart cost (zero data loses the same).

SM splits (n SMs start on heavy, 148 - n on copy, both drain the shared pools) vs Ap (same pooled code, sequential):

| arm | urand % | zero % | cap-attributable % |
|---|---|---|---|
| S96 | +8.6 [+8.2, +8.9] | +11.5 [+11.4, +11.7] | -2.7 [-2.9, -2.4] |
| S112 | +8.8 [+8.2, +9.1] | +13.0 [+12.8, +13.1] | -3.7 [-4.2, -3.4] |
| S128 | +4.3 [+4.1, +4.4] | +7.1 [+7.0, +7.1] | -2.6 [-2.8, -2.5] |
| S136 | +2.2 [+1.9, +2.3] | +4.1 [+4.0, +4.1] | -1.8 [-2.1, -1.7] |
| S144 | +0.7 [+0.4, +0.9] | +1.3 [+1.3, +1.4] | -0.7 [-0.9, -0.5] |
| Ac (copy first) | -0.1 | -0.0 | -0.1 |

- Overlap is the only schedule that wins: +8.6-8.8 % at n = 96-112 with random data, same sign on all boards.
- The gain is an overlap gain, not a cap gain: without the cap it is larger (+11.5-13 %). The cap takes 2.7-3.7 points of
  it, because the copy adds power while the heavy work runs (heavy clock in S112: 1568-1578 MHz on the heavy group).
- Order (heavy first or copy first) does not matter (Ac = Ap within 0.1 %).
- Later result (results/schedule_light_corunner.md): with a low-power co-runner (chase or FFMA) in place of copy, the split gets a positive,
  claimable cap part (+6.6 to +10.6 %). The conclusion above holds only for the copy co-runner.
- The cap part in this file is the ratio (1 + urand) / (1 + zero) - 1, not a difference of points.
- Not measured: a split with the faster (lockstep) copy pattern. In absolute time the pooled S112 ties A
  (932.5 vs 931.7 ms, urand) because its copy code is ~30 % slower.

## Predictions (written before the run)
- S beats the sequential baseline with urand and zero: PASS (vs Ap). Best n 112-136: PARTLY (best 96-112).
- Cap-attributable part small: FAIL in sign. It is negative (-2.7 to -3.7 %): the cap shrinks the overlap gain.
- B10 not better than B20: PASS (equal). Ac within 1 % of Ap: PASS. qd gap-length trend: FAIL (see above).

## Script output (`python analysis/schedule_shared_pools.py`)

## qd: copy time (sum over chunks, median SM) and extra time per chunk vs one long copy (C1)

| arm | data | copy ms (sum) | extra ms per chunk | first chunk ms | last 5 chunks ms (median) | copy clock MHz | MMA-gap clock MHz |
|---|---|---|---|---|---|---|---|
| C1 | zero | 206.9 [206.6, 207.4] | +0.00 [+0.00, +0.00] | 206.90 [206.58, 207.45] | 206.90 [206.58, 207.45] | 1965 [1963, 1965] | n/a |
| C1 | urand | 206.9 [206.6, 207.4] | +0.00 [+0.00, +0.00] | 206.92 [206.59, 207.43] | 206.92 [206.59, 207.43] | 1965 [1963, 1965] | n/a |
| CG0 | zero | 207.0 [206.7, 207.5] | +0.00 [+0.00, +0.01] | 20.57 [20.54, 20.57] | 12.91 [12.88, 12.95] | 1964 [1963, 1965] | n/a |
| CG0 | urand | 207.0 [206.6, 207.5] | +0.00 [+0.00, +0.01] | 20.57 [20.54, 20.57] | 12.91 [12.88, 12.96] | 1964 [1963, 1965] | n/a |
| CG1 | zero | 266.1 [264.8, 267.0] | +3.92 [+3.87, +4.03] | 20.55 [20.52, 20.55] | 18.41 [18.32, 18.53] | 1965 [1962, 1965] | n/a |
| CG1 | urand | 265.7 [262.9, 266.6] | +3.93 [+3.74, +3.95] | 20.55 [20.52, 20.55] | 18.40 [18.29, 18.48] | 1965 [1962, 1965] | n/a |
| CG5 | zero | 249.1 [248.3, 249.8] | +2.80 [+2.77, +2.85] | 20.55 [20.52, 20.55] | 16.93 [16.86, 17.02] | 1964 [1963, 1965] | n/a |
| CG5 | urand | 249.0 [248.8, 250.1] | +2.81 [+2.80, +2.84] | 20.55 [20.52, 20.55] | 16.90 [16.80, 16.99] | 1964 [1963, 1965] | n/a |
| CG20 | zero | 239.6 [236.5, 240.3] | +2.17 [+1.99, +2.21] | 20.55 [20.52, 20.55] | 15.45 [15.42, 15.59] | 1964 [1962, 1965] | n/a |
| CG20 | urand | 240.1 [237.5, 240.7] | +2.21 [+2.05, +2.24] | 20.55 [20.52, 20.55] | 15.50 [15.47, 15.55] | 1964 [1963, 1965] | n/a |
| CH5 | zero | 251.9 [249.8, 252.8] | +2.98 [+2.87, +3.08] | 20.55 [20.52, 20.56] | 17.13 [17.05, 17.20] | 1895 [1892, 1904] | 1851 [1844, 1852] |
| CH5 | urand | 253.0 [252.1, 254.4] | +3.05 [+3.02, +3.19] | 20.55 [20.52, 20.55] | 17.11 [17.09, 17.19] | 1906 [1894, 1916] | 1830 [1819, 1849] |
| CH20 | zero | 245.4 [242.7, 245.8] | +2.54 [+2.39, +2.61] | 20.55 [20.52, 20.56] | 15.87 [15.76, 16.01] | 1897 [1888, 1906] | 1851 [1848, 1852] |
| CH20 | urand | 259.0 [256.4, 259.8] | +3.47 [+3.31, +3.52] | 20.55 [20.52, 20.56] | 17.22 [17.14, 17.36] | 1746 [1729, 1786] | 1640 [1624, 1690] |

## qt: total time, copy finish time, heavy clock (group 0) and energy per arm

| arm | data | total ms | copy pool done at ms | heavy clock MHz (median SM, group 0) | energy J |
|---|---|---|---|---|---|
| A | urand | 931.7 [918.0, 936.0] | 931.7 [918.0, 936.0] | 1548 [1545, 1571] | 863 [841, 868] |
| A | zero | 809.1 [808.8, 815.9] | 809.1 [808.8, 815.9] | 1848 [1837, 1851] | 500 [481, 527] |
| Ap | urand | 1013.6 [1006.0, 1019.1] | 1013.6 [1006.0, 1019.1] | 1550 [1547, 1572] | 921 [910, 936] |
| Ap | zero | 899.2 [898.3, 901.0] | 899.2 [898.3, 901.0] | 1848 [1837, 1851] | 552 [527, 559] |
| Ac | urand | 1013.9 [1008.1, 1019.4] | 297.6 [297.6, 297.7] | 1544 [1537, 1566] | 912 [896, 924] |
| Ac | zero | 899.4 [898.5, 901.4] | 297.6 [297.6, 297.7] | 1848 [1836, 1851] | 573 [554, 576] |
| B10 | urand | 964.8 [952.2, 967.4] | 964.8 [952.2, 967.4] | 1564 [1557, 1582] | 955 [935, 983] |
| B10 | zero | 844.8 [844.0, 848.3] | 844.8 [844.0, 848.3] | 1848 [1835, 1851] | 553 [542, 606] |
| B20 | urand | 966.5 [953.0, 970.7] | 966.5 [953.0, 970.7] | 1575 [1563, 1589] | 951 [942, 962] |
| B20 | zero | 848.6 [846.9, 849.7] | 848.6 [846.9, 849.7] | 1849 [1836, 1851] | 557 [534, 566] |
| S96 | urand | 933.9 [924.2, 940.1] | 933.9 [924.2, 940.1] | 1571 [1555, 1595] | 888 [877, 907] |
| S96 | zero | 805.9 [805.2, 808.9] | 805.9 [805.2, 808.8] | 1846 [1836, 1852] | 569 [563, 585] |
| S112 | urand | 932.5 [921.9, 940.1] | 932.5 [921.9, 940.1] | 1557 [1537, 1579] | 907 [881, 957] |
| S112 | zero | 795.5 [795.1, 798.4] | 795.5 [795.1, 798.4] | 1846 [1837, 1850] | 578 [559, 591] |
| S128 | urand | 972.6 [963.4, 977.0] | 972.6 [963.4, 977.0] | 1541 [1529, 1576] | 930 [894, 934] |
| S128 | zero | 839.6 [838.9, 841.7] | 839.6 [838.9, 841.7] | 1846 [1837, 1852] | 566 [550, 594] |
| S136 | urand | 992.6 [983.2, 997.9] | 992.6 [983.2, 997.9] | 1544 [1532, 1576] | 940 [932, 955] |
| S136 | zero | 864.1 [863.3, 866.0] | 864.1 [863.3, 866.0] | 1846 [1838, 1851] | 589 [576, 618] |
| S144 | urand | 1008.5 [997.2, 1011.2] | 1008.5 [997.2, 1011.2] | 1543 [1536, 1571] | 938 [915, 954] |
| S144 | zero | 887.2 [886.4, 889.0] | 887.2 [886.4, 889.0] | 1848 [1838, 1851] | 585 [554, 591] |

## qt: speed-up vs A (quota copy), T_A / T_X - 1 (%), and the cap-attributable part (urand gain / zero gain)

| arm | urand % | zero % | cap-attributable % | urand gain claimable | cap part claimable | energy A/X - 1 urand % | boards |
|---|---|---|---|---|---|---|---|
| Ap | -8.47 [-8.75, -7.36] | -9.99 [-10.03, -9.45] | +1.60 [+1.03, +2.90] | yes | yes | -6.2 [-10.2, -4.9] | 4 |
| Ac | -8.47 [-8.93, -7.46] | -10.01 [-10.04, -9.49] | +1.50 [+1.10, +2.80] | yes | yes | -5.2 [-9.0, -3.5] | 4 |
| B10 | -3.56 [-3.79, -2.78] | -4.17 [-4.30, -3.82] | +0.70 [+0.03, +1.46] | yes | no | -9.3 [-14.4, -7.9] | 4 |
| B20 | -3.66 [-4.18, -2.96] | -4.67 [-4.78, -3.67] | +1.12 [-0.53, +1.81] | yes | no | -9.9 [-10.7, -8.5] | 4 |
| S96 | -0.59 [-1.06, +0.67] | +0.46 [+0.33, +0.86] | -1.00 [-1.90, +0.24] | no | no | -2.5 [-7.3, -1.9] | 4 |
| S112 | -0.34 [-1.06, +0.71] | +1.73 [+1.65, +2.19] | -2.00 [-3.17, -0.99] | no | no | -4.5 [-12.1, -2.3] | 4 |
| S128 | -4.54 [-4.79, -3.43] | -3.61 [-3.64, -3.07] | -0.94 [-1.78, +0.17] | yes | no | -7.2 [-9.3, -3.7] | 4 |
| S136 | -6.48 [-6.79, -5.36] | -6.33 [-6.37, -5.79] | -0.12 [-1.06, +1.01] | yes | no | -8.6 [-10.5, -7.6] | 4 |
| S144 | -7.82 [-8.01, -6.94] | -8.78 [-8.81, -8.23] | +1.08 [+0.24, +1.98] | yes | no | -8.4 [-10.5, -5.9] | 4 |

## qt: SM splits vs Ap (same pooled code, sequential), T_Ap / T_X - 1 (%)

| arm | urand % | zero % | cap-attributable % | urand gain claimable | cap part claimable | energy Ap/X - 1 urand % | boards |
|---|---|---|---|---|---|---|---|
| Ac | -0.07 [-0.21, +0.03] | -0.02 [-0.04, -0.01] | -0.05 [-0.19, +0.07] | no | no | +1.4 [+0.6, +1.5] | 4 |
| S96 | +8.65 [+8.15, +8.85] | +11.53 [+11.38, +11.68] | -2.66 [-2.90, -2.39] | yes | yes | +3.6 [+2.1, +5.0] | 4 |
| S112 | +8.81 [+8.16, +9.13] | +12.98 [+12.85, +13.09] | -3.73 [-4.16, -3.41] | yes | yes | +1.4 [-2.1, +3.6] | 4 |
| S128 | +4.33 [+4.07, +4.42] | +7.09 [+7.05, +7.11] | -2.58 [-2.78, -2.50] | yes | yes | +0.4 [-2.7, +2.0] | 4 |
| S136 | +2.23 [+1.89, +2.31] | +4.06 [+4.03, +4.08] | -1.76 [-2.06, -1.69] | yes | yes | -1.6 [-4.8, -0.4] | 4 |
| S144 | +0.67 [+0.45, +0.89] | +1.35 [+1.35, +1.36] | -0.67 [-0.89, -0.46] | no | no | -0.6 [-4.6, -0.3] | 4 |

Claimable = same sign on all boards and above 1 %. Energy counter is coarse (about +-50 J per launch).
