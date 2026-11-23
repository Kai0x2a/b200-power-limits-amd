# HBM clock and memory-bound work under the cap (set hm, job 24857; probe job 24856)

Question: is "the HBM is in a separate clock domain" correct? Better form: does HBM bandwidth follow the SM clock?
Clock locking is not permitted for users (job 24856: SetGpuLockedClocks, SetMemoryLockedClocks and SetApplicationsClocks all return Insufficient Permissions).
Thus, the cap is the lever. NVML lists two HBM clocks on these boards: 3996 and 3402 MHz.
Kernel: build/burst (the 1 ms NVML sampler also reads NVML_CLOCK_MEM, field nv_memmhz). 5 rounds, urand/zero pairs. Boards 1B and C3 (bus 43 skipped).
Script: `python analysis/hbm_clock.py` (`LM_DATA=/scratch/$USER/b200pl/data`).

## Findings

1. **The HBM clock does not move.** All 95 k NVML samples read 3996 MHz, including 30 k samples with 0x4 (SW power cap) set
   and the full 1500 ms urand burst (SM clock cut by about 15 %). The 3402 MHz state never occurred.
2. **HBM copy loses only a small part of the SM-clock cut.** In 4 ms slices between H30 bursts, the SM clock is 14.3 % lower (urand vs zero),
   and the copy is 3.0 % slower (loss / cut 0.21, s = 0.18). After a 1500 ms burst: 14.9 % cut, 3.2 % loss. Copy BW 5.70 vs 5.87 TB/s.
3. **The control follows the clock.** FFMA: 12.8 % cut, 13.1 % loss (s = 1.03). Pointer chase is between them (s = 0.61).
4. The s values agree with s3 (copy 0.19, chase 0.60, FFMA 1.03), with a different schedule (short slices between bursts, not one window after a burst).
5. zero / rest speed = 1.000 for all kinds: a zero-data burst does not itself slow the light work.

Wording supported by the data: "The HBM clock stayed at 3996 MHz while the cap cut the SM clock by 15 %. Copy bandwidth lost only
about one fifth of the cut, so memory-bound work loses only a small part of the cut."
Not measured: whether the HBM interface has its own clock generator in hardware (NVML reports one value). Only 2 boards.
Note: copy BW in 4 ms slices (5.9 TB/s) is below the 7.35 TB/s of a long copy. I did not check the cause (possibly the start-up of each short slice). The ratio urand / zero uses the same slices, so it is not affected.

## Script output
rows: 110 (reset_ok), boards: 1B, C3

## HBM clock (NVML_CLOCK_MEM, 1 ms samples over the whole launch)

| arm | data | launches | samples | HBM MHz: samples | samples with 0x4 (SW power cap) | HBM MHz when 0x4 |
|---|---|---|---|---|---|---|
| int | urand | 30 | 21336 | 3996: 21336 | 15844 | 3996 |
| int | zero | 30 | 20929 | 3996: 20929 | 0 | - |
| long | urand | 10 | 16094 | 3996: 16094 | 14219 | 3996 |
| long | zero | 10 | 15451 | 3996: 15451 | 0 | - |
| rest | urand | 30 | 21129 | 3996: 21129 | 0 | - |

## FFMA (control): per board, mean over the 10 slices

| board | SM clock cut % | speed loss % | loss / cut | s |
|---|---|---|---|---|
| 1B | 12.4 | 12.8 | 1.03 | 1.03 |
| C3 | 13.1 | 13.5 | 1.03 | 1.03 |

## pointer chase: per board, mean over the 10 slices

| board | SM clock cut % | speed loss % | loss / cut | s |
|---|---|---|---|---|
| 1B | 12.0 | 7.7 | 0.64 | 0.61 |
| C3 | 13.2 | 8.4 | 0.64 | 0.60 |

## HBM copy: per board, mean over the 10 slices

| board | SM clock cut % | speed loss % | loss / cut | s |
|---|---|---|---|---|
| 1B | 13.8 | 2.9 | 0.21 | 0.18 |
| C3 | 14.8 | 3.1 | 0.21 | 0.18 |

## Summary: light work in 4 ms slices between H30 bursts, urand against zero (median [min, max] over boards)

| kind | SM clock cut % | speed loss % | loss / cut | s fit | zero / rest speed | BW urand TB/s | BW zero TB/s | HBM MHz in urand slices | boards |
|---|---|---|---|---|---|---|---|---|---|
| FFMA (control) | 12.8 [12.4, 13.1] | 13.1 [12.8, 13.5] | 1.03 [1.03, 1.03] | 1.03 [1.03, 1.03] | 1.001 [1.001, 1.001] | - | - | 3996 [3996, 3996] | 2 |
| pointer chase | 12.6 [12.0, 13.2] | 8.1 [7.7, 8.4] | 0.64 [0.64, 0.64] | 0.61 [0.60, 0.61] | 1.000 [1.000, 1.000] | - | - | 3996 [3996, 3996] | 2 |
| HBM copy | 14.3 [13.8, 14.8] | 3.0 [2.9, 3.1] | 0.21 [0.21, 0.21] | 0.18 [0.18, 0.18] | 1.000 [1.000, 1.000] | 5.70 [5.69, 5.70] | 5.87 [5.87, 5.87] | 3996 [3996, 3996] | 2 |

zero / rest speed: the same slices with zero-data bursts against no bursts at all (1.000 = the zero burst itself does not slow X).
BW = (bytes read + written) / slice time, the copy counter of the burst kernel (= DRAM bytes by ncu for the first 50 ms of copy).

## Copy (40 ms) right after a 1500 ms burst, urand against zero

| quantity | value |
|---|---|
| SM clock cut % | 14.9 [14.5, 15.3] |
| copy speed loss % | 3.2 [3.1, 3.2] |
| HBM MHz during the 1500 ms burst (urand) | 3996 [3996, 3996] |
