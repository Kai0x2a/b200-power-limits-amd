# Clock levers (sets qo and qk, job 24802; smoke and calibration job 24801)

Question: is there a schedule of the same work that is faster because the cap keeps a higher clock?
The test is the cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1. With zero data, the cap does not act.
Kernel: build/schedule with two new light kinds, FFMA (Fq/Fp) and pointer chase (Pq/Pp). hr=none. 5 rounds, urand/zero pairs.
Boards: 52, 61, 9D, C3 (bus 43 skipped). 600 rows, all with reset_ok, all pools empty at the end.
Claim rule (the same as schedule_shared_pools.py): the same sign on all boards and more than 1 %.
Script: `python analysis/schedule_light_corunner.py` (`LM_DATA=/scratch/$USER/b200pl/data`).

## Findings

1. **An SM split with a low-power co-runner gets its gain from the cap (qk).**
   MMA starts on 112 SMs, and chase or FFMA starts on the other 36 SMs. Both groups empty the shared pools.
   - S112-P: +6.3 % with urand, -1.1 % with zero. Cap-attributable part +7.4 % [+7.4, +7.8]. Claimable on all 4 boards.
   - S112-F: +6.1 % with urand, -0.4 % with zero. Cap-attributable part +6.6 % [+6.3, +6.9]. Claimable on all 4 boards.
   - S128-P and S128-F: cap-attributable part +3.2 % and +2.6 %. Claimable.
   - Mechanism: the heavy clock on the MMA SMs goes up from 1561 MHz (148 SMs) to 1723-1736 MHz (112 SMs).
     With zero data, the heavy clock stays at 1851 MHz in all arms, and the split loses time.
   - Cost: the split uses 6 to 11 % more energy (urand). The board power goes up from about 800-830 W to about 940-950 W.
2. **The copy co-runner is the control, and it agrees with qt.** S112-C: +8.9 % with urand, +13.0 % with zero,
   cap-attributable part -3.7 % (qt: -3.7 %). The gain of the copy split is an overlap gain, not a clock gain.
3. **Order after a burst (qo) has the expected sign, but the gain is below the claim limit.**
   - Copy in the slow time after the burst, FFMA after it (HCF), against FFMA in the slow time (HFC):
     O1 (one 500 ms burst) +0.26 %, O4 (four 100 ms bursts) +0.69 % with urand. With zero data, -0.06 % and -0.23 %.
   - Cap-attributable part: O1 +0.32 %, O4 +0.95 % [+0.73, +1.10]. The sign is the same on all boards, but the median is less than 1 %.
   - The FFMA side agrees with the s model: FFMA in the slow time loses 7.7 ms for each long burst (estimate 7.7 ms).
   - The copy side does not agree: copy in the slow time loses 5.0 ms (O1), not the 1.5 ms that s = 0.19 gives.
     Thus, the net gain is 2.1 ms, not about 6 ms. I did not find the cause.
   - Chase in place of copy (O4-HPF): +0.35 %, about half of the copy gain.

## Follow-up checks (user request: timeline, co-runner clock, s model in the script)

4. **Split timeline: the gain comes from a faster MMA rate on each SM while the co-runners work, not from the work split at the end.**
   - In the P and F splits, the co-runner SMs never do MMA (0 % of the MMA pool). The MMA group empties the MMA pool,
     then helps with the X pool for the tail (S112: 48 ms for F, 88 ms for P).
   - MMA rate per SM, urand: 210-212 batches/ms in S112 against 190 in Ap (+11 %). The clock ratio is the same (1723-1736 / 1561 MHz).
     With zero data, the rate per SM is 225.6 against 225.8: no change. Thus, the higher rate per SM comes only from the cap.
   - Total MMA rate, urand, S112 against Ap: 83-84 % with 76 % of the SMs. kappa (n^0.56) gives 85.5 %.
5. **The co-runners pay a part of the MMA power, as in cdx.**
   - Co-runner clock in S112 (urand): 1858 MHz for P, 1842 MHz for F, against 1965 MHz with zero data.
     FFMA rate per SM is 6.5 % lower than with zero data. Chase rate per SM is 3.1 % lower.
   - The gap between the co-runner clock and the MMA clock is about 120 MHz (1842 against 1723 MHz). This is the same MMA offset as in cdx.
   - In Ap, the X work runs after the burst at 1902 MHz (the after-burst deficit). Thus, X also runs at a reduced clock in the sequential schedule.
   - With the copy co-runner (S112-C), the co-runner clock is 1671 MHz and the MMA clock does not go up (1554 MHz). The copy takes the power.
6. **s model, computed in the script (qo, urand against zero of the same arm, each light phase):**
   - FFMA: measured +7.9 ms (O1) and +27.5 ms (O4), the model gives +8.2 and +27.9 ms. It agrees within 0.6 ms.
   - Copy: measured +4.5 ms (O1) and +17.0 ms (O4), the model gives +2.0 and +6.5 ms. The effective s is about 0.42-0.48, not 0.19.
   - Chase: measured +21.5 ms, the model gives +17.1 ms. The effective s is about 0.74, not 0.60.
   - Thus, the s model is correct for FFMA. It is too low for copy and chase in this kernel (quota phases of the schedule kernel, right after a burst).
     The s values came from the burst kernel (time windows). I did not find the cause of the difference. This is why the order gain (finding 3) is small.

7. **n = 96 is better than n = 112 (set qn, job 24803, user request).** Boards 1B, 52, 61, 9D (C3 was not allocated). Ap-X and S112-X were in the same job.
   - S96-P: +9.2 % with urand, -1.2 % with zero. Cap-attributable part +10.6 % [+10.5, +10.9]. Claimable.
   - S96-F: +8.3 % with urand, -0.3 % with zero. Cap-attributable part +8.6 % [+8.2, +9.0]. Claimable.
   - S112-P and S112-F in the same job: +7.35 % and +6.41 % (qk: +7.44 % and +6.60 %). The result replicates on a different set of boards.
   - MMA clock: 1806 MHz (S96-P) and 1762 MHz (S96-F), against 1564 MHz in Ap. The co-runner clock is 1937-1948 MHz, near the rested clock.
   - At n = 96 the co-runners finish their X work first, then do 4.5 % (P) or 9.5 % (F) of the MMA pool. Thus, the schedule ends with the MMA, not with a tail of X.
   - S96-C: cap-attributable part -2.6 %. The copy co-runner still gets no clock gain.
   - I did not test n below 96. The best n is possibly lower. In the qn timeline table, the column "X clock, group 0 after the MMA" has no meaning for S96, because the X pool is empty before group 0 gets to it.

## Predictions (written before the run; reference only)

- Q1 O1 gain about 6 ms (0.8 %): **failed.** 2.1 ms (0.26 %). The FFMA loss agreed, the copy loss was 3 times the estimate.
- Q2 O4 gain 1 to 3 % (urand), less than 0.3 % (zero): **failed** for urand (+0.69 %), passed for zero (-0.23 %).
- Q3 O4-HPF gain about half of O4-HCF: **passed** (+0.35 % against +0.69 %).
- Q4 S112-P cap-attributable part more than +1 % on all boards: **passed** (+7.4 %).
- Q5 S112-F cap part less than S112-P: **passed** (+6.6 % against +7.4 %, the board ranges do not overlap).
- Q6 S112-C cap part negative, as qt: **passed** (-3.7 %).

## Notes

- Calibration (qcs, job 24801, board 52, rested GPU): Cq3783 78.5 ms, Fq600000 114.4 ms, Pq1200000 89.8 ms.
  The two-value pool form gave Ap 1007 ms and S112 920 ms (qt: about 1014 and 932 ms).
- The split arms in qk are faster than Ap-X in absolute time with urand. Example: S112-F 901 ms against Ap-F 956 ms.
- Not tested: n below 96, and MMA with a paced issue rate on all 148 SMs (W7 in the plan). Finding 1 suggests that this is possibly also a gain.


## qo: total time and time per kind (sum over phases, median SM), per arm

| arm | data | total ms | heavy ms | copy ms | chase ms | FFMA ms | FFMA clock MHz | energy J |
|---|---|---|---|---|---|---|---|---|
| O1-HCF | urand | 796.1 [791.6, 797.1] | 590.8 [586.5, 591.9] | 100.4 [99.6, 101.5] | n/a | 100.2 [100.1, 100.3] | 1961 [1958, 1962] | 709 [704, 712] |
| O1-HCF | zero | 699.7 [699.3, 701.3] | 500.2 [499.8, 501.9] | 96.1 [95.8, 96.2] | n/a | 100.0 [100.0, 100.0] | 1965 [1963, 1965] | 377 [372, 390] |
| O1-HFC | urand | 798.1 [795.4, 798.4] | 590.8 [587.2, 591.4] | 95.5 [95.1, 95.9] | n/a | 107.9 [106.6, 108.2] | 1819 [1813, 1842] | 692 [682, 697] |
| O1-HFC | zero | 699.3 [698.5, 701.2] | 500.2 [499.8, 501.8] | 95.8 [95.6, 96.1] | n/a | 100.0 [100.0, 100.0] | 1964 [1963, 1965] | 351 [338, 365] |
| O4-HCF | urand | 1259.1 [1250.6, 1259.5] | 446.2 [445.0, 450.5] | 391.1 [387.3, 395.0] | n/a | 401.4 [401.2, 401.6] | 1957 [1955, 1958] | 937 [910, 939] |
| O4-HCF | zero | 1192.3 [1189.5, 1192.3] | 400.2 [399.9, 401.5] | 374.5 [372.8, 376.9] | n/a | 400.4 [400.3, 400.7] | 1962 [1960, 1962] | 651 [648, 660] |
| O4-HFC | urand | 1266.9 [1261.6, 1268.9] | 450.9 [447.7, 454.4] | 372.6 [372.0, 373.9] | n/a | 429.2 [427.0, 431.3] | 1833 [1826, 1842] | 930 [920, 948] |
| O4-HFC | zero | 1189.3 [1187.9, 1189.7] | 400.2 [399.9, 401.5] | 372.7 [370.9, 373.9] | n/a | 400.6 [400.4, 400.9] | 1960 [1958, 1961] | 637 [623, 648] |
| O4-HPF | urand | 1289.5 [1281.7, 1291.7] | 446.2 [442.8, 449.4] | n/a | 405.6 [403.0, 409.4] | 401.7 [401.5, 402.1] | 1954 [1952, 1955] | 742 [734, 746] |
| O4-HPF | zero | 1222.0 [1216.5, 1226.1] | 400.1 [399.9, 401.5] | n/a | 384.3 [382.9, 385.5] | 401.1 [400.9, 401.5] | 1957 [1954, 1958] | 449 [440, 471] |
| O4-HFP | urand | 1292.7 [1287.7, 1295.2] | 445.6 [442.2, 449.3] | n/a | 384.3 [383.1, 384.5] | 430.0 [427.9, 435.0] | 1829 [1815, 1834] | 743 [741, 745] |
| O4-HFP | zero | 1217.4 [1214.9, 1221.7] | 400.1 [399.9, 401.5] | n/a | 383.5 [382.9, 384.6] | 401.5 [401.3, 401.9] | 1957 [1955, 1958] | 443 [437, 450] |

## qo: gain of light-in-slot (HXF) over FFMA-in-slot (HFX), T_HFX / T_HXF - 1 (%)

| pair | urand % | zero % | cap-attributable % | urand gain claimable | cap part claimable | boards |
|---|---|---|---|---|---|---|
| O1-HCF vs O1-HFC | +0.26 [+0.13, +0.48] | -0.06 [-0.20, +0.04] | +0.32 [+0.09, +0.68] | no | no | 4 |
| O4-HCF vs O4-HFC | +0.69 [+0.59, +0.88] | -0.23 [-0.26, -0.14] | +0.95 [+0.73, +1.10] | no | no | 4 |
| O4-HPF vs O4-HFP | +0.35 [+0.06, +0.47] | -0.43 [-0.51, +0.12] | +0.59 [+0.35, +0.94] | no | no | 4 |

## qo: where the time goes, urand, HXF minus HFX (ms): FFMA time, light-X time

| pair | FFMA ms | X ms | heavy ms | total ms |
|---|---|---|---|---|
| O1-HCF - O1-HFC | -7.72 [-7.92, -6.47] | +5.01 [+4.03, +5.65] | +0.03 [-0.76, +0.57] | -2.09 [-3.78, -1.03] |
| O4-HCF - O4-HFC | -27.65 [-29.88, -25.88] | +17.97 [+15.27, +22.29] | -3.41 [-6.41, -2.73] | -8.75 [-11.01, -7.47] |
| O4-HPF - O4-HFP | -28.05 [-33.32, -26.40] | +21.35 [+18.42, +26.36] | +0.45 [+0.06, +0.90] | -4.51 [-6.03, -0.83] |

## qo: extra time of each light kind with urand vs zero (sum over the phases of that kind, ms): measured and s model

| arm | kind | mean c (urand / zero clock) | measured extra ms | s-model extra ms | measured - model ms |
|---|---|---|---|---|---|
| O1-HCF | copy | 0.895 [0.891, 0.905] | +4.45 [+3.47, +5.25] | +1.96 [+1.76, +2.03] | +2.58 [+1.54, +3.23] |
| O1-HCF | FFMA | 0.998 [0.998, 0.998] | +0.19 [+0.16, +0.28] | +0.20 [+0.16, +0.26] | +0.00 [-0.02, +0.02] |
| O1-HFC | copy | 0.999 [0.998, 1.000] | -0.31 [-1.02, +0.32] | +0.01 [+0.01, +0.03] | -0.33 [-1.03, +0.31] |
| O1-HFC | FFMA | 0.926 [0.924, 0.937] | +7.89 [+6.68, +8.20] | +8.24 [+6.92, +8.52] | -0.31 [-0.40, -0.24] |
| O4-HCF | copy | 0.909 [0.896, 0.920] | +16.95 [+12.82, +18.11] | +6.52 [+5.80, +7.62] | +9.70 [+7.01, +11.95] |
| O4-HCF | FFMA | 0.998 [0.997, 0.998] | +0.87 [+0.73, +1.13] | +0.98 [+0.76, +1.07] | -0.01 [-0.24, +0.07] |
| O4-HFC | copy | 0.999 [0.999, 0.999] | -0.22 [-1.75, +1.50] | +0.06 [+0.05, +0.08] | -0.28 [-1.81, +1.42] |
| O4-HFC | FFMA | 0.937 [0.930, 0.939] | +27.49 [+26.22, +30.56] | +27.91 [+26.69, +31.24] | -0.45 [-0.69, -0.40] |
| O4-HPF | FFMA | 0.999 [0.999, 0.999] | +0.55 [+0.48, +0.57] | +0.57 [+0.52, +0.60] | -0.05 [-0.06, +0.05] |
| O4-HPF | chase | 0.929 [0.923, 0.935] | +21.45 [+19.31, +23.38] | +17.08 [+15.50, +18.63] | +4.34 [+3.82, +4.82] |
| O4-HFP | FFMA | 0.935 [0.928, 0.938] | +27.99 [+26.56, +31.71] | +28.63 [+27.21, +32.25] | -0.60 [-0.73, -0.54] |
| O4-HFP | chase | 0.999 [0.999, 0.999] | +0.43 [-1.10, +1.51] | +0.23 [+0.18, +0.27] | +0.15 [-1.29, +1.33] |

## qk: total time, heavy clock (group 0) and energy per arm

| arm | data | total ms | heavy clock MHz | energy J |
|---|---|---|---|---|
| Ap-P | urand | 992.9 [988.9, 996.0] | 1561 [1560, 1573] | 798 [790, 801] |
| Ap-P | zero | 876.4 [875.8, 878.5] | 1851 [1845, 1852] | 401 [394, 417] |
| S112-P | urand | 933.9 [927.8, 938.1] | 1736 [1730, 1750] | 888 [871, 894] |
| S112-P | zero | 886.1 [885.2, 888.0] | 1851 [1846, 1852] | 399 [381, 417] |
| S128-P | urand | 968.7 [960.2, 971.6] | 1643 [1637, 1660] | 848 [825, 852] |
| S128-P | zero | 881.8 [881.6, 884.1] | 1851 [1845, 1852] | 400 [384, 416] |
| Ap-F | urand | 956.2 [949.9, 958.7] | 1563 [1558, 1573] | 805 [781, 816] |
| Ap-F | zero | 836.5 [836.3, 838.8] | 1851 [1845, 1852] | 411 [405, 417] |
| S112-F | urand | 901.1 [894.2, 904.3] | 1723 [1718, 1736] | 858 [851, 871] |
| S112-F | zero | 840.4 [839.9, 842.5] | 1851 [1846, 1852] | 384 [380, 424] |
| S128-F | urand | 931.9 [923.8, 934.5] | 1636 [1630, 1655] | 846 [830, 861] |
| S128-F | zero | 836.1 [835.8, 838.3] | 1851 [1845, 1852] | 397 [384, 414] |
| Ap-C | urand | 1012.8 [1006.5, 1014.6] | 1560 [1558, 1574] | 925 [913, 955] |
| Ap-C | zero | 898.3 [898.0, 900.3] | 1851 [1845, 1852] | 546 [512, 554] |
| S112-C | urand | 930.3 [922.4, 933.2] | 1554 [1549, 1570] | 885 [874, 893] |
| S112-C | zero | 795.0 [794.5, 795.9] | 1851 [1847, 1852] | 558 [551, 577] |
| S128-C | urand | 970.5 [962.2, 972.4] | 1539 [1538, 1557] | 935 [895, 950] |
| S128-C | zero | 838.9 [838.6, 840.2] | 1851 [1845, 1852] | 563 [535, 576] |

## qk: gain of the split over Ap-X, T_Ap / T_S - 1 (%), and the cap-attributable part

| arm | urand % | zero % | cap-attributable % | urand gain claimable | cap part claimable | energy Ap/S - 1 urand % | boards |
|---|---|---|---|---|---|---|---|
| S112-P | +6.32 [+6.17, +6.59] | -1.09 [-1.13, -1.00] | +7.44 [+7.37, +7.80] | yes | yes | -10.5 [-11.0, -8.1] | 4 |
| S128-P | +2.52 [+2.46, +2.99] | -0.62 [-0.66, -0.60] | +3.18 [+3.12, +3.62] | yes | yes | -5.9 [-6.0, -4.3] | 4 |
| S112-F | +6.11 [+5.85, +6.42] | -0.44 [-0.48, -0.43] | +6.60 [+6.30, +6.89] | yes | yes | -6.3 [-10.4, -4.0] | 4 |
| S128-F | +2.69 [+2.43, +2.83] | +0.06 [+0.04, +0.06] | +2.64 [+2.37, +2.79] | yes | yes | -5.6 [-6.2, -3.5] | 4 |
| S112-C | +8.87 [+8.72, +9.12] | +13.03 [+12.96, +13.12] | -3.74 [-3.79, -3.40] | yes | yes | +5.3 [+2.8, +7.0] | 4 |
| S128-C | +4.42 [+4.21, +4.60] | +7.09 [+7.06, +7.15] | -2.52 [-2.69, -2.30] | yes | yes | +0.3 [-3.1, +2.9] | 4 |

Energy counter is coarse (about +-50 J per launch).

## qk: split timeline. MMA group (group 0) and co-runner group (group 1); times from the launch start (ms)

| arm | data | total ms | MMA pool done | co-runners done with X | tail after MMA pool (all SMs on X) | X done by co-runners % | MMA done by co-runners % |
|---|---|---|---|---|---|---|---|
| S112-P | urand | 933.9 [927.8, 938.1] | 846.6 [838.8, 850.3] | 933.9 [927.8, 938.1] | 87.7 [87.4, 88.5] | 77 [77, 77] | 0.0 [0.0, 0.0] |
| S112-P | zero | 886.1 [885.2, 888.0] | 794.2 [793.8, 796.3] | 886.1 [885.2, 888.0] | 91.8 [91.2, 92.1] | 75 [75, 76] | 0.0 [0.0, 0.0] |
| S128-P | urand | 968.7 [960.2, 971.6] | 782.7 [775.1, 786.1] | 968.7 [960.2, 971.6] | 185.4 [185.1, 185.8] | 44 [43, 44] | 0.0 [0.0, 0.0] |
| S128-P | zero | 881.8 [881.6, 884.1] | 694.8 [694.5, 697.0] | 881.8 [881.6, 884.1] | 187.1 [186.8, 187.1] | 42 [42, 42] | 0.0 [0.0, 0.0] |
| S112-F | urand | 901.1 [894.2, 904.3] | 853.3 [846.5, 856.1] | 901.1 [894.1, 904.3] | 47.8 [47.4, 48.2] | 85 [85, 85] | 0.0 [0.0, 0.0] |
| S112-F | zero | 840.4 [839.9, 842.5] | 794.2 [793.8, 796.3] | 840.3 [839.9, 842.5] | 46.2 [46.0, 46.3] | 85 [85, 85] | 0.0 [0.0, 0.0] |
| S128-F | urand | 931.9 [923.8, 934.5] | 785.9 [777.8, 789.2] | 931.9 [923.8, 934.5] | 145.7 [145.2, 145.9] | 48 [48, 49] | 0.0 [0.0, 0.0] |
| S128-F | zero | 836.1 [835.8, 838.3] | 694.8 [694.5, 697.0] | 836.1 [835.8, 838.3] | 141.3 [141.2, 141.3] | 48 [48, 48] | 0.0 [0.0, 0.0] |
| S112-C | urand | 930.3 [922.4, 933.2] | 930.3 [922.4, 933.2] | 880.8 [878.5, 884.3] | 0.0 [0.0, 0.0] | 100 [100, 100] | 1.6 [1.5, 1.7] |
| S112-C | zero | 795.0 [794.5, 795.9] | 794.2 [793.6, 795.9] | 794.9 [794.5, 795.2] | 0.6 [0.0, 1.1] | 100 [100, 100] | 0.0 [0.0, 0.0] |
| S128-C | urand | 970.5 [962.2, 972.4] | 834.6 [826.0, 836.6] | 970.5 [962.2, 972.4] | 135.7 [135.5, 136.4] | 61 [61, 61] | 0.0 [0.0, 0.0] |
| S128-C | zero | 838.9 [838.6, 840.2] | 694.9 [694.4, 696.9] | 838.9 [838.6, 840.2] | 144.0 [143.3, 144.2] | 58 [58, 58] | 0.0 [0.0, 0.0] |

## qk: clock and per-SM rate of each group. MMA: group 0 Hp phase. X: co-runners (split) or all 148 SMs after the MMA (Ap)

| arm | data | MMA clock MHz | MMA batches / ms / SM | X clock MHz | X work / ms / SM | X clock, group 0 after the MMA MHz |
|---|---|---|---|---|---|---|
| Ap-P | urand | 1561 [1560, 1573] | 190.3 [190.1, 191.7] | 1903 [1897, 1915] | 1.427e+04 [1.422e+04, 1.429e+04] | 1903 [1897, 1915] |
| Ap-P | zero | 1851 [1845, 1852] | 225.8 [225.0, 225.8] | 1965 [1963, 1965] | 1.454e+04 [1.452e+04, 1.456e+04] | 1965 [1963, 1965] |
| S112-P | urand | 1736 [1730, 1750] | 211.7 [210.8, 213.6] | 1858 [1851, 1872] | 1.358e+04 [1.352e+04, 1.36e+04] | 1904 [1899, 1926] |
| S112-P | zero | 1851 [1846, 1852] | 225.6 [225.0, 225.8] | 1965 [1965, 1965] | 1.402e+04 [1.401e+04, 1.406e+04] | 1964 [1962, 1965] |
| S128-P | urand | 1643 [1637, 1660] | 200.4 [199.5, 202.3] | 1789 [1784, 1800] | 1.333e+04 [1.332e+04, 1.341e+04] | 1913 [1903, 1918] |
| S128-P | zero | 1851 [1845, 1852] | 225.7 [225.0, 225.8] | 1965 [1965, 1965] | 1.411e+04 [1.41e+04, 1.412e+04] | 1964 [1962, 1965] |
| Ap-F | urand | 1563 [1558, 1573] | 190.4 [189.8, 191.8] | 1902 [1896, 1907] | 6459 [6436, 6481] | 1902 [1896, 1907] |
| Ap-F | zero | 1851 [1845, 1852] | 225.8 [225.0, 225.8] | 1965 [1963, 1965] | 6671 [6664, 6675] | 1965 [1963, 1965] |
| S112-F | urand | 1723 [1718, 1736] | 210.0 [209.3, 211.7] | 1842 [1834, 1854] | 6132 [6109, 6177] | 1871 [1856, 1882] |
| S112-F | zero | 1851 [1846, 1852] | 225.6 [225.1, 225.8] | 1965 [1965, 1965] | 6558 [6541, 6561] | 1964 [1960, 1965] |
| S128-F | urand | 1636 [1630, 1655] | 199.5 [198.7, 201.6] | 1776 [1772, 1787] | 6057 [6047, 6100] | 1894 [1892, 1902] |
| S128-F | zero | 1851 [1845, 1852] | 225.7 [225.0, 225.8] | 1965 [1965, 1965] | 6710 [6701, 6711] | 1965 [1961, 1965] |
| Ap-C | urand | 1560 [1558, 1574] | 190.1 [189.8, 191.9] | 1896 [1876, 1901] | 3.971e+07 [3.963e+07, 3.974e+07] | 1896 [1876, 1901] |
| Ap-C | zero | 1851 [1845, 1852] | 225.8 [225.0, 225.8] | 1964 [1962, 1965] | 3.999e+07 [3.998e+07, 4e+07] | 1964 [1962, 1965] |
| S112-C | urand | 1554 [1549, 1570] | 189.4 [188.9, 191.4] | 1671 [1667, 1684] | 5.555e+07 [5.533e+07, 5.569e+07] | 1554 [1542, 1565] |
| S112-C | zero | 1851 [1847, 1852] | 225.6 [225.1, 225.8] | 1965 [1964, 1965] | 6.145e+07 [6.138e+07, 6.154e+07] | 1959 [1858, 1962] |
| S128-C | urand | 1539 [1538, 1557] | 187.9 [187.4, 189.8] | 1678 [1672, 1692] | 5.552e+07 [5.539e+07, 5.573e+07] | 1807 [1795, 1815] |
| S128-C | zero | 1851 [1845, 1852] | 225.7 [225.0, 225.8] | 1965 [1964, 1965] | 6.101e+07 [6.098e+07, 6.112e+07] | 1964 [1961, 1965] |

X work units: chase = hops, FFMA = units (4 x 256 FFMA per lane, one warp), copy = bytes (read + write).

## qn (job 24803): gain of the split over Ap-X (%), n = 96 and 112, same job

| arm | urand % | zero % | cap-attributable % | urand gain claimable | cap part claimable | MMA clock urand MHz | boards |
|---|---|---|---|---|---|---|---|
| S96-P | +9.23 [+9.16, +10.55] | -1.19 [-1.27, -0.34] | +10.59 [+10.48, +10.92] | yes | yes | 1806 [1793, 1816] | 4 |
| S112-P | +6.16 [+5.97, +6.26] | -1.11 [-1.19, -1.03] | +7.35 [+7.17, +7.45] | yes | yes | 1736 [1724, 1746] | 4 |
| S96-F | +8.27 [+7.94, +8.74] | -0.26 [-0.29, -0.21] | +8.58 [+8.17, +9.02] | yes | yes | 1762 [1748, 1772] | 4 |
| S112-F | +5.95 [+5.72, +6.10] | -0.46 [-0.49, -0.43] | +6.41 [+6.24, +6.62] | yes | yes | 1723 [1715, 1733] | 4 |
| S96-C | +8.75 [+8.62, +9.24] | +11.56 [+11.53, +11.74] | -2.55 [-2.72, -2.06] | yes | yes | 1576 [1559, 1589] | 4 |
| S112-C | +8.97 [+8.56, +9.13] | +13.01 [+12.96, +13.11] | -3.60 [-3.93, -3.42] | yes | yes | 1556 [1546, 1574] | 4 |

## qn: split timeline. MMA group (group 0) and co-runner group (group 1); times from the launch start (ms)

| arm | data | total ms | MMA pool done | co-runners done with X | tail after MMA pool (all SMs on X) | X done by co-runners % | MMA done by co-runners % |
|---|---|---|---|---|---|---|---|
| S96-P | urand | 903.8 [902.4, 912.3] | 903.8 [902.4, 912.3] | 817.1 [798.3, 820.5] | 0.0 [0.0, 0.0] | 100 [100, 100] | 4.5 [4.4, 5.2] |
| S96-P | zero | 886.8 [881.8, 888.4] | 886.8 [881.8, 888.4] | 813.1 [794.6, 814.2] | 0.0 [0.0, 0.0] | 100 [100, 100] | 4.3 [4.3, 5.1] |
| S112-P | urand | 934.6 [929.5, 939.7] | 846.7 [841.3, 852.0] | 934.6 [929.5, 939.7] | 87.8 [87.4, 88.5] | 77 [77, 77] | 0.0 [0.0, 0.0] |
| S112-P | zero | 887.1 [885.7, 888.0] | 795.3 [793.8, 796.4] | 887.1 [885.7, 888.0] | 91.8 [91.6, 92.0] | 75 [75, 75] | 0.0 [0.0, 0.0] |
| S96-F | urand | 880.8 [875.3, 887.1] | 880.8 [875.3, 887.1] | 687.0 [683.8, 690.7] | 0.0 [0.0, 0.0] | 100 [100, 100] | 9.5 [9.5, 9.6] |
| S96-F | zero | 839.3 [838.1, 840.9] | 839.3 [838.1, 840.9] | 676.1 [675.9, 678.1] | 0.0 [0.0, 0.0] | 100 [100, 100] | 9.5 [9.5, 9.6] |
| S112-F | urand | 900.8 [895.6, 905.6] | 853.4 [847.9, 857.4] | 900.8 [895.6, 905.6] | 47.7 [47.3, 48.3] | 85 [85, 85] | 0.0 [0.0, 0.0] |
| S112-F | zero | 841.0 [839.9, 842.5] | 795.2 [793.8, 796.3] | 841.0 [839.9, 842.5] | 46.1 [45.6, 46.2] | 85 [85, 85] | 0.0 [0.0, 0.0] |
| S96-C | urand | 928.8 [922.7, 936.3] | 928.8 [922.7, 936.3] | 627.9 [625.4, 631.8] | 0.0 [0.0, 0.0] | 100 [100, 100] | 14.7 [14.5, 14.8] |
| S96-C | zero | 805.5 [804.9, 806.3] | 805.5 [804.9, 806.3] | 581.1 [578.8, 581.6] | 0.0 [0.0, 0.0] | 100 [100, 100] | 13.1 [13.1, 13.2] |
| S112-C | urand | 929.7 [919.9, 935.0] | 929.7 [919.9, 935.0] | 881.6 [875.2, 885.3] | 0.0 [0.0, 0.0] | 100 [100, 100] | 1.6 [1.5, 1.7] |
| S112-C | zero | 795.5 [794.7, 795.9] | 795.1 [793.7, 795.9] | 795.2 [794.7, 795.6] | 0.4 [0.0, 1.0] | 100 [100, 100] | 0.0 [0.0, 0.0] |

## qn: clock and per-SM rate of each group. MMA: group 0 Hp phase. X: co-runners (split) or all 148 SMs after the MMA (Ap)

| arm | data | MMA clock MHz | MMA batches / ms / SM | X clock MHz | X work / ms / SM | X clock, group 0 after the MMA MHz |
|---|---|---|---|---|---|---|
| Ap-P | urand | 1564 [1551, 1574] | 190.6 [189.2, 192.3] | 1905 [1902, 1911] | 1.427e+04 [1.426e+04, 1.43e+04] | 1905 [1902, 1911] |
| Ap-P | zero | 1850 [1845, 1852] | 225.6 [225.0, 225.8] | 1964 [1964, 1965] | 1.454e+04 [1.452e+04, 1.456e+04] | 1964 [1964, 1965] |
| S96-P | urand | 1806 [1793, 1816] | 220.3 [218.6, 221.5] | 1948 [1935, 1952] | 1.396e+04 [1.39e+04, 1.429e+04] | 1515 [1488, 1542] |
| S96-P | zero | 1848 [1844, 1852] | 225.3 [225.0, 225.8] | 1965 [1965, 1965] | 1.403e+04 [1.401e+04, 1.436e+04] | 1856 [1850, 1861] |
| S112-P | urand | 1736 [1724, 1746] | 211.7 [210.4, 213.0] | 1857 [1847, 1869] | 1.355e+04 [1.351e+04, 1.36e+04] | 1910 [1900, 1920] |
| S112-P | zero | 1849 [1845, 1851] | 225.4 [225.1, 225.8] | 1965 [1965, 1965] | 1.401e+04 [1.401e+04, 1.402e+04] | 1964 [1963, 1965] |
| Ap-F | urand | 1564 [1550, 1575] | 190.7 [189.0, 192.1] | 1907 [1904, 1911] | 6476 [6462, 6494] | 1907 [1904, 1911] |
| Ap-F | zero | 1850 [1845, 1852] | 225.6 [225.0, 225.8] | 1965 [1963, 1965] | 6672 [6664, 6675] | 1965 [1963, 1965] |
| S96-F | urand | 1762 [1748, 1772] | 214.9 [213.1, 216.1] | 1937 [1923, 1943] | 6518 [6484, 6550] | 1545 [1522, 1568] |
| S96-F | zero | 1848 [1844, 1852] | 225.4 [225.0, 225.8] | 1964 [1964, 1965] | 6624 [6605, 6626] | 1855 [1852, 1860] |
| S112-F | urand | 1723 [1715, 1733] | 210.0 [209.0, 211.4] | 1842 [1833, 1851] | 6136 [6100, 6167] | 1871 [1850, 1875] |
| S112-F | zero | 1848 [1845, 1851] | 225.4 [225.1, 225.8] | 1965 [1965, 1965] | 6560 [6541, 6561] | 1964 [1961, 1965] |
| Ap-C | urand | 1563 [1550, 1577] | 190.5 [189.1, 192.6] | 1895 [1891, 1903] | 3.97e+07 [3.969e+07, 3.973e+07] | 1895 [1891, 1903] |
| Ap-C | zero | 1850 [1845, 1852] | 225.6 [225.0, 225.8] | 1964 [1962, 1965] | 3.999e+07 [3.998e+07, 4e+07] | 1964 [1962, 1965] |
| S96-C | urand | 1576 [1559, 1589] | 192.1 [190.2, 193.7] | 1706 [1694, 1722] | 5.395e+07 [5.362e+07, 5.417e+07] | 1556 [1542, 1578] |
| S96-C | zero | 1849 [1844, 1852] | 225.4 [225.1, 225.8] | 1965 [1964, 1965] | 5.83e+07 [5.824e+07, 5.852e+07] | 1856 [1853, 1857] |
| S112-C | urand | 1556 [1546, 1574] | 189.8 [188.4, 191.9] | 1673 [1663, 1692] | 5.55e+07 [5.527e+07, 5.59e+07] | 1553 [1542, 1561] |
| S112-C | zero | 1849 [1845, 1852] | 225.4 [225.1, 225.8] | 1965 [1964, 1965] | 6.144e+07 [6.138e+07, 6.154e+07] | 1911 [1853, 1962] |

X work units: chase = hops, FFMA = units (4 x 256 FFMA per lane, one warp), copy = bytes (read + write).
