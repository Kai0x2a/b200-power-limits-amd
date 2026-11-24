# Below the ridge: what limits the ridge kernel at I = 128-192 (B200, bf16)

Question: at I = 128 and 192 (below the ridge, I = 304) the ridge kernel (`kernel/ridge/ridge.cu`, arm opt, n = 148
SMs, urand data) gets only 84-85 % of the roofline at its measured SM clock (`results/ridge.md`, Outcome point 5).
At I >= 256 it gets 99.7-100 %. What limits the rate below the ridge, and how does the loss depend on the SM clock?

Rerun (2026-11-23): `results/ridge_one.md` (job 25160) repeats np = 1 (`ridge.cu`) and np = 2 (`producer_threads.cu`) at I = 128-512
in one job with the ridge curve. Result there: np = 2 gets 99.4 % / 100.0 % of the roofline at the row clock (I = 128 / 192),
the rate rises 6.4 % / 2.3 %, and the clock falls 1163 to 713 MHz / 1040 to 887 MHz. At I = 256-512 np = 2 is 0.7-1.3 %
slower (random data). The blog uses those values; the numbers below are from jobs 25154 / 25155.

## Answer

1. **The loss comes from the single producer thread of the kernel.** Thread 0 issues one 16 KB TMA tile each
   430-440 SM cycles, and it cannot issue faster. This floor is in the per-tile path of one producer thread, not in
   the SM hardware: with two producer threads the same SM takes a tile each 257 cycles at I = 128 (phase C, mp).
2. **The floor is fixed in SM cycles.** The cap lowers the clock, so the HBM time of a tile in SM cycles falls.
   Below f* = 1330 MHz (I = 128, n = 148) the HBM time is shorter than the floor, and the floor sets the rate. Under
   the cap, I = 128 runs at 1161 MHz and I = 192 at 1029 MHz. Both are below f*.
3. **Two producers close the gap.** With two producer threads (np = 2), opt gets 99.5 % (I = 128) and 99.9 %
   (I = 192) of the roofline at the row clock, against 84.8 % and 84.1 % for `ridge.cu` (job 25154).
4. **The rate gain is small, because the cap takes it back.** The faster kernel draws more power per cycle, so the
   clock falls: 1161 to 710 MHz (I = 128) and 1029 to 883 MHz (I = 192). The rate rises only by 6.6 % (799 to
   857 TFLOP/s) and 1.8 % (1050 to 1070 TFLOP/s).
5. **At and above the ridge nothing changes.** At I = 256-512 np = 2 is within 1 % of np = 1 (-0.7 to -1.0 %), and
   both get 99.7-100 % of the roofline at the row clock. The numbers of `results/ridge.md` for I >= 256 stay valid.

## Terms (used in all of this file)

| Term | Definition |
|---|---|
| n | Number of SMs that run the stream (as in `results/ridge.md`). |
| k | MMAs per tile, k = I / 64 (as in `results/ridge.md`). One MMA (M128 N256 K16 bf16) takes 128 SM cycles. |
| f | The SM clock of the row (field `mhz_true`, the probe clock). |
| cycles per tile | n x 16384 B x f / (bytes per s). The SM cycles between two 16 KB tiles on one SM. |
| floor, T_floor | Cycles per tile of the same arm and I at n = 32, zero data, no cap. 430 (naive I = 0), 438-440 (opt). |
| BW | The TB/s of the naive arm at I = 0, zero data, n = 148: 7.36 TB/s (reference measured in the same jobs). |
| T_hbm | 16384 n f / BW. The HBM time of one tile in SM cycles. It falls with f. |
| tensor time | 2 I cycles per tile (k MMAs of 128 cycles). |
| f* | The clock where T_hbm = T_floor: f* = T_floor x BW / (16384 n). n = 148, T_floor = 438: f* = 1330 MHz. |
| roofline at the row clock | min(I x BW, 148 x 8192 FLOP per cycle x f). 148 x 8192 x f is the tensor peak at the clock f. |
| np | Producer threads per CTA (np = 1: `ridge.cu`; np = 2: threads 0 and 64 issue the even and the odd tiles). |

The power `P_W` has a high mode 3-5 % above the NVML reading in about 1 of 4 rows (`results/ridge.md`, "What the
columns measure"). Power differences of up to about 50 W between rows under the cap are therefore not real. This file
does not use them as results.

## The fix in STE: the problem and the solution

- **Problem.** In `ridge.cu` one thread (thread 0) issues all the TMA loads of an SM. For each tile it waits for a
  free slot, calculates the address, sets the expected bytes, and issues the TMA instruction. These steps take about
  430-440 SM cycles. Thus one SM cannot receive more than one 16 KB tile each 430-440 cycles.
- **Why it shows only under the cap.** At 1850 MHz with 148 SMs, HBM needs 610 cycles per tile, so HBM is slower
  than the producer. Under the cap the clock falls to 1029-1161 MHz. Then HBM needs only 338-383 cycles per tile,
  and the producer becomes the limit.
- **Solution.** Two producer threads issue the loads (one for the even tiles, one for the odd tiles). The ring and the
  MMA warp stay the same. The issue rate doubles, and the producer is no longer the limit.
- **Result.** Below the ridge the kernel gets 99.5-99.9 % of the roofline at its clock. The rate rises 6.6 % at
  I = 128 and 1.8 % at I = 192. The cap lowers the clock and takes back most of the gain.
- **What did not change.** `kernel/ridge/ridge.cu` is not changed. The two-producer kernel is the study kernel
  `kernel/ridge/producer_threads.cu`. Its np = 1 path is within 1 % of `ridge.cu` (A/B below).

## How the study found it

| Phase | Hypothesis | Test | Result |
|---|---|---|---|
| A | The 12-slot ring holds too few bytes for the latency | n sweep 8-148 | **No.** Flat 430-440 cycles at n = 8-64 (HBM load x8). |
| A | The limit follows the SM clock, not ns | n = 32 stream + heater SMs | **Yes.** opt I = 128: 440 / 444 / 445 cycles at 1849 / 1528 / 1438 MHz. |
| B | The stop-test timer read | PT: one read per 16 tiles | **No.** Within 0.2 %. |
| B | The cost per TMA operation | PH: two 8 KB boxes; P1D: one 1-D bulk copy | PH +52-63 cycles per tile. P1D not faster (+25). |
| B | The load latency | D1: one load in flight | One load takes 690-730 ns (1342-1412 cycles at n = 32). |
| C ring | Rate limit or latency limit | ring size S = 1-12 | **Rate limit.** Flat from S >= 6. Knee at S = 4-5. Load time L = 1850-2100 cycles. |
| C ts | Loads in flight, where the producer waits | per-tile timestamps | About 3 loads in flight, not 12. The producer spends about 300 cycles per tile in the issue code and only 10-14 % in the wait. |
| C box | Cost per box or per byte | box 32-256 rows; L2 prefetch; multicast | 57 cycles per box + 372-386 per slot. A 32 KB slot gives 219 cycles per 16 KB. |
| C mp | Producer loop or SM hardware | np = 2; 2 CTAs per SM | **Producer loop.** np = 2: 257 cycles (opt I = 128, = tensor time). 2 CTAs: 215 (naive). |
| ridge | Does np = 2 change the ridge curve? | opt I = 128-512, np = 1 and 2, n = 148 | Answer points 3-5. |

Phases A and B (this file, tables below) found the floor and showed that it is per SM and fixed in SM cycles. Phase A/B
first gave it as a hardware limit of the TMA load path. Phase C showed that this conclusion was wrong: the ring is mostly
empty (ts), and a second producer removes the floor (mp). Each phase C test has its own file:
`results/ridge_below_ring.md`, `results/ridge_below_ts.md`, `results/ridge_below_box.md`, `results/ridge_below_mp.md`.
Their numbers trace to the script outputs at the end of each file.

## Method

- **Kernels.**
  - `build/ridge/ridge` (`kernel/ridge/ridge.cu`, not changed): sets below_n, below_ab, below_ridgeref, below_rrz*.
  - `build/ridge/producer_variants` (`kernel/ridge/producer_variants.cu`): a copy of `ridge.cu` with producer variants (`pv=`) and heater
    blocks (`h=`, `hdata=`). Only arms naive and opt. P0 = the `ridge.cu` producer. PT = timer read once per 16 tiles.
    PH = two 64-row boxes (8 KB) per slot. P1D = one 16 KB `cp.async.bulk` per slot. D6 / D3 / D1 = at most 6 / 3 / 1
    loads in flight. Heater blocks run the I = inf MMA loop on a resident tile and lower the chip clock through the cap.
  - `build/ridge/ring_size`, `tile_timestamps`, `tma_box` and `producer_threads` (`kernel/ridge/<same name>.cu`, tags ring, ts, box, mp):
    copies of `producer_variants.cu` for phase C.
- **Codegen checks** (the loop is codegen-sensitive). Before we used a binary, we compared the SASS of the MMA loop and
  the producer loop with the reference, and did an A/B on the same boards in the same job (limit: 1 % per board).
  - `producer_variants.cu` P0 against `ridge.cu`: the MMA loop has the same instructions. The producer loop has a small change of
    the order of the integer ops. A/B (job 25135, 12 keys): -0.57 to +0.14 % per board. Passed.
  - ring, ts, box, mp at their default setting against `producer_variants.cu`: see each file. All passed.
  - `producer_threads.cu` np = 1 against `ridge.cu` for the ridge rerun: same MMA loop. About 72 more setup instructions are before
    the loops. A/B in job 25154 (same job, sets run one after the other): **FAILED** at one key (opt I = 320 zero,
    board 9D, +3.66 %). All other keys were within 0.95 %. We did the A/B again in job 25155 with the binaries in
    alternate sets (bxmp_rrza, below_rrza, bxmp_rrzb, below_rrzb): largest difference 0.04 %. **Passed.** The first rows
    of 25155 (the first set, bxmp_rrza) were 0.5-5 % low (warm-up, see the rrz output at the end of this file).
    The medians do not change. In 25154 bxmp_ridge also ran first (before below_ridgeref), so the I = 320 zero rows
    of 25154 are less certain than the others.
- **Rows.** 3.5 s per row, window 0.4-0.95, 300 ms idle before each row, 2 rounds (ABBA, the second round in reverse
  order). Tables: median [min, max] over boards, each board value the median over its rounds.
- **Sets** (`harness/configs.py`, with the predictions in the comments): below_n (seed 510), below_ab and belowb
  (540), the phase C sets bxring_*, bxts_*, bxbox_*, bxmp_* (seeds 600-770), bxmp_ridge and below_ridgeref (780, 790),
  bxmp_rrz* and below_rrz* (800).

## Test conditions

| Item | Value |
|---|---|
| GPU | NVIDIA B200, 148 SMs, power limit 1000 W, driver 620.70.06, CUDA 13.1 |
| Jobs | Phase A/B: 25131-25135. Phase C: ring 25139/25140, mp 25141/25144/25147/25149/25150, ts 25142/25146/25151, box 25143/25148. Ridge rerun: 25153 (smoke), 25154, 25155 (A/B repeat). |
| Boards | Phase A/B and C: 52, 61, 9D, C3. Ridge rerun: 1B, 52, 61, 9D. Smokes: other boards. Bus 43 not used (defective). |
| Hangs | 0 in all jobs used |
| Not used | Job 25130 (below_smoke ran the wrong binary, `build/burst`; cancelled after 30 s). |

## Ridge rerun: one and two producers (jobs 25154, 25155; `python ridge_below_rr.py`)

opt, n = 148, urand (the cap is active at all I):

| I | rate ridge.cu, TFLOP/s | np = 1 | np = 2 | np = 2 / np = 1 - 1, % | MHz np = 1 | MHz np = 2 | % of roofline at clock, ridge.cu | np = 2 |
|---|---|---|---|---|---|---|---|---|
| 128 | 799 | 802 | 857 | +6.6 [5.9, 7.2] | 1161 | 710 | 84.8 | 99.5 |
| 192 | 1050 | 1051 | 1070 | +1.8 [1.6, 2.2] | 1027 | 883 | 84.1 | 99.9 |
| 256 | 1226 | 1225 | 1211 | -0.9 [-1.3, -0.6] | 1013 | 1000 | 99.7 | 99.8 |
| 320 | 1329 | 1332 | 1319 | -0.9 [-1.1, -0.6] | 1102 | 1090 | 100.0 | 99.9 |
| 384 | 1401 | 1402 | 1388 | -1.0 [-1.2, -0.9] | 1161 | 1148 | 99.9 | 99.9 |
| 512 | 1502 | 1501 | 1494 | -0.7 [-1.3, -0.2] | 1255 | 1241 | 99.9 | 100.0 |

- With np = 2 the share of the roofline at the row clock is 99.5-100 % at all I. The loss below the ridge is gone.
  What remains is the clock cut of the cap, as above the ridge.
- At I = 128 the cycles per tile fall from 451 to the tensor time (256), but the clock falls by 39 %. So the rate
  rises only 6.6 %.
- At I >= 256 np = 2 is 0.7-1.0 % slower and its clock about 1 % lower. The extra producer possibly costs power. The
  difference is close to the A/B limit, so we do not read it as a firm result.
- With zero data (no cap at I = 128-192) the rate does not change: 941 and 1408-1411 TFLOP/s for all three kernels. At
  I = 320 zero np = 2 is -1.9 % [-3.0, -0.2], at I = 384 -0.7 %. These rows are in job 25154 (see the A/B gate).

## Phase A/B tables (median [min, max] over 4 boards)

### The floor does not depend on n (below_n, zero data, no cap)

Cycles per 16 KB tile per SM:

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 (1965 MHz) | 430 | 430 | 430 | 430 | 430 | 439 [438, 463] | 559 | 647 |
| opt I=128 (1849 MHz) | 438 | 438 | 438 | 438 | 438 | 440 | 529 | 610 |
| opt I=192 (1849 MHz) | 441 | 440 | 440 | 440 | 440 | 442 | 531 | 610 |

At n = 128-148 the rate is the HBM bandwidth (7.33-7.37 TB/s). At n <= 96 it is n x 16384 B / floor. The floor shows
at 1849 MHz below about 106 SMs (n = T_floor x BW / (16384 f)).

### The floor is fixed in SM cycles (belowb heater, n = 32 stream SMs, stream data zero)

| opt I = 128 | cycles | ns | MHz |
|---|---|---|---|
| h = 0 | 440 | 238 | 1849 |
| h = 116, zero heater | 440 | 238 | 1849 |
| h = 116, urand heater | 444 [444, 447] | 292 | 1528 |
| h = 116, urand heater + urand stream | 445 [444, 446] | 310 | 1438 |

Per board against h = 0, the urand heater adds +0.9-1.1 % cycles (median) and +22-30 % ns at opt I = 128. At
I = 192 it adds +1.1-1.6 % cycles and +23-34 % ns. The zero heater (no cap) changes neither.

### Producer variants (belowb), cycles per tile, n = 32, zero (no cap)

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 428 | 440 | 442 |
| PT | 429 | 440 | 443 |
| PH | 491 | 492 | 500 |
| P1D | 453 | 454 | 462 |
| D6 | 511 | 527 | 528 |
| D3 | 563 | 546 | 547 |
| D1 | 1412 [1361, 1416] | 1342 [1273, 1349] | 1344 [1275, 1350] |

At n = 148 urand (the cap), PH costs 12 % more cycles per tile (453 to 503). But the clock rises from 1164 to
1267 MHz, so the rate falls only 2.5 %. A slower producer draws less power. This is the same effect as point 4 of the
answer, in the other direction.

### Floor model against n = 148 (`python ridge_below.py model`)

Cycles per tile = max(T_floor, T_hbm, tensor time).

| I | n | data | MHz | T_hbm | max(T_hbm, tensor time) | T_floor | measured | model, % of roofline at clock | measured, % |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 96 | zero | 1849 | 395 | 395 | 438 | 440 | 90.2 | 89.9 |
| 128 | 148 | zero | 1850 | 610 | 610 | 438 | 610 | 100.0 | 99.9 |
| 128 | 148 | urand | 1162 | 383 | 383 | 438 | 451 | 87.3 | 84.8 |
| 192 | 148 | urand | 1025 | 338 | 384 | 440 | 458 | 87.2 | 83.9 |

The floor model gives 87.2-87.3 %. The measured value is 2.5-3.3 points lower: at n = 148 under the cap the floor is
3-4 % higher than at n = 32 (451-458 against 438-440 cycles). Phase A/B did not find the cause of this rise. With
np = 2 the question is moot, because the producer is no longer the limit (99.5-99.9 %).

## Predictions (written in `harness/configs.py` before each run; reference only)

| Set | Prediction | Result |
|---|---|---|
| below_n | opt zero floor 430-460 cycles at small n | Hit (438-440) |
| below_n | n = 148 zero about 608 cycles | Hit (610) |
| below_n | naive I = 0 420-440 cycles | Hit (430) |
| below_n | urand at n <= 64 not capped | Miss (n = 64 share4: 0.8 at I = 128, 1.0 at I = 192) |
| belowb | A/B within 0.5 % | Miss (-0.57 % on one board; the 1 % gate passed) |
| belowb | heater clock 1550-1700 MHz | Miss (1528 and 1512) |
| belowb | cycles per tile change by less than 3 % with the heater | Hit |
| belowb | zero heater: no change | Hit |
| belowb | PT within 2 % | Hit |
| belowb | PH the same or slower | Hit |
| belowb | P1D changes the floor most | Miss (PH +52, P1D +25) |
| belowb | at n = 148 the rate moves by the same fraction as the floor | Miss (PH +12 % cycles, -2.5 % rate) |
| belowb | D6 = P0 | Miss (511-528 against 428-442) |
| belowb | D1 1500-2000 cycles, 0.8-1.1 us | Miss (1342-1412 cycles, 719-727 ns) |
| ring | knee near S = 3, flat from S = 4 | Miss (knee at S = 4-5, flat from S = 6) |
| ts | about 12 loads in flight, load time about 5300 cycles | Miss (about 3, about 2000 cycles) |
| ts | ts = 1 costs less than 2 % | Miss (17-21 % at n = 32) |
| box | about 60 cycles per box, about 370 per slot | Hit (57, 372-386) |
| box | multicast lowers the floor by about one box | Miss (no lower floor) |
| mp | my guess: SM hardware, np = 2 within 5 % of np = 1 | Miss (257 against 437 cycles) |
| mp | under the cap the rate changes less than 2 % | Miss at I = 128 (+6.7 %), hit at I = 192 (+1.7 %) |
| ridge | A/B within 0.5 % | Miss in 25154 (3.66 %), hit in 25155 (0.04 %) |
| ridge | urand I = 128: np = 2 +5-8 % | Hit (+6.6 %) |
| ridge | urand I = 192: np = 2 +1-3 % | Hit (+1.8 %) |
| ridge | urand I >= 256: within 1 % | Hit (medians -0.7 to -1.0 %) |
| ridge | zero: np = 2 = np = 1 within 0.5 % | Hit at I = 128, 192, 256, 512. Miss at 320 (-1.9 %) and 384 (-0.7 %) |
| ridge | urand, clock within 2 % at I >= 256 | Hit (about -1 %) |
| A/B repeat | per-board difference within 1 % | Hit (0.04 %) |

## What is settled

- The loss below the ridge in `ridge.cu` is the issue rate of its single producer thread: one 16 KB tile each
  430-440 SM cycles. It is not HBM, not the ring depth, not the timer read and not the SM hardware.
- The floor is fixed in SM cycles. The cap lowers the clock below f*, and then the floor sets the rate.
- Two producer threads remove the loss: 99.5-99.9 % of the roofline at the row clock below the ridge. The rate gain
  is +6.6 % (I = 128) and +1.8 % (I = 192), because the cap lowers the clock.
- At I >= 256 the results of `results/ridge.md` do not change.

## What is not settled

- A second limit near 200 cycles per tile: 2 CTAs with 2 producers each give 198 cycles (naive), not half of 215.
  Not needed for this kernel at n = 148 (HBM needs 338-610 cycles per tile).
- Ring S = 8 is 1-3 % faster than S = 12 in some rows (`results/ridge_below_ring.md`). Not explained.
- Whether the -0.7 to -1.0 % of np = 2 at I >= 256 (urand) is real, and the I = 320 zero rows of job 25154.
- Which part of the producer path costs most. ts: about 300 cycles per tile in the issue code, of which about 187
  in the TMA instruction. box: an L2 prefetch issues 16 KB in about 140 cycles.
- The ts = 1 timestamps slow the kernel by 17-21 % at n = 32, so the in-flight count and the load time are from a
  slowed kernel.
- 4 boards in one node. Only one tile shape (M128 N256 K16, 12 slots).

## Reproduce

From the top of the repository (Slurm, the same commands as in `results/ridge.md`):

```
make ridge below cfg
LM_DATA=<your data dir> SKIP_BUS=<bad bus> sbatch -p <partition> --time=00:30:00 --gres=gpu:4 \
  -o logs/%j.out harness/job.sh bxmp_ridge below_ridgeref
cd analysis
LM_DATA=<your data dir> python3 ridge_below.py n | b | model
LM_DATA=<your data dir> python3 ridge_below_rr.py [rrz]
```

The scripts read the rows `<set>_<job>_r<rank>.jsonl` in `LM_DATA`. If a set has rows of more than one job, set
`JOB_<SET>=<job id>` (see `analysis/ridge_below_data.py`).

# Script output: python ridge_below.py n

# below_n (job 25132): boards 52, 61, 9D, C3, hangs 0

## cyc, zero data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | 430 [430, 430] | 430 [430, 430] | 430 [430, 430] | 430 [430, 430] | 430 [430, 430] | 439 [438, 463] | 559 [558, 559] | 647 [646, 648] |
| opt I=128 | 438 [438, 439] | 438 [438, 438] | 438 [438, 438] | 438 [437, 438] | 438 [438, 438] | 440 [439, 442] | 529 [529, 530] | 610 [609, 611] |
| opt I=192 | 441 [440, 441] | 440 [440, 440] | 440 [440, 441] | 440 [440, 440] | 440 [440, 440] | 442 [442, 443] | 531 [528, 532] | 610 [607, 611] |

## ns, zero data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | 219 [219, 219] | 219 [219, 219] | 219 [219, 219] | 219 [219, 219] | 219 [219, 219] | 224 [223, 236] | 284 [284, 285] | 330 [329, 330] |
| opt I=128 | 237 [237, 238] | 237 [237, 238] | 237 [237, 238] | 237 [237, 237] | 237 [237, 237] | 238 [237, 240] | 286 [286, 286] | 330 [329, 330] |
| opt I=192 | 238 [238, 239] | 238 [238, 239] | 238 [238, 239] | 238 [238, 239] | 238 [238, 238] | 239 [239, 241] | 287 [287, 287] | 330 [330, 330] |

## TB/s, zero data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | 0.60 [0.60, 0.60] | 1.20 [1.20, 1.20] | 2.40 [2.39, 2.40] | 3.60 [3.59, 3.60] | 4.79 [4.79, 4.80] | 7.03 [6.67, 7.06] | 7.37 [7.37, 7.38] | 7.36 [7.35, 7.36] |
| opt I=128 | 0.55 [0.55, 0.55] | 1.11 [1.10, 1.11] | 2.21 [2.20, 2.21] | 3.32 [3.31, 3.32] | 4.43 [4.42, 4.43] | 6.62 [6.56, 6.62] | 7.33 [7.33, 7.33] | 7.35 [7.35, 7.36] |
| opt I=192 | 0.55 [0.55, 0.55] | 1.10 [1.10, 1.10] | 2.20 [2.19, 2.21] | 3.31 [3.30, 3.31] | 4.41 [4.40, 4.41] | 6.57 [6.52, 6.58] | 7.30 [7.30, 7.30] | 7.35 [7.35, 7.36] |

## MHz, zero data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | 1964 [1962, 1965] | 1963 [1962, 1965] | 1965 [1962, 1965] | 1965 [1961, 1965] | 1965 [1961, 1965] | 1965 [1961, 1965] | 1964 [1961, 1965] | 1964 [1962, 1965] |
| opt I=128 | 1849 [1841, 1852] | 1847 [1841, 1850] | 1849 [1843, 1850] | 1847 [1844, 1849] | 1849 [1845, 1850] | 1849 [1846, 1851] | 1850 [1848, 1852] | 1850 [1848, 1852] |
| opt I=192 | 1849 [1842, 1852] | 1848 [1841, 1852] | 1849 [1844, 1852] | 1849 [1846, 1851] | 1851 [1847, 1852] | 1849 [1833, 1851] | 1849 [1836, 1851] | 1849 [1838, 1851] |

## W, zero data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | 275 [274, 287] | 335 [325, 339] | 418 [411, 430] | 500 [492, 510] | 580 [572, 598] | 722 [698, 731] | 762 [753, 766] | 748 [734, 752] |
| opt I=128 | 282 [277, 284] | 341 [339, 344] | 450 [443, 459] | 551 [535, 556] | 634 [629, 641] | 828 [806, 837] | 905 [885, 938] | 899 [881, 924] |
| opt I=192 | 295 [284, 298] | 356 [345, 360] | 461 [456, 477] | 574 [565, 582] | 676 [672, 682] | 889 [877, 904] | 968 [941, 978] | 986 [968, 1000] |

## share4, zero data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| opt I=128 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| opt I=192 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.2] |

## cyc, urand data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | - | - | 430 [430, 430] | - | 430 [430, 430] | 439 [438, 463] | - | 644 [642, 647] |
| opt I=128 | - | - | 438 [438, 438] | - | 438 [438, 439] | 442 [442, 443] | - | 451 [450, 456] |
| opt I=192 | - | - | 441 [440, 441] | - | 442 [442, 443] | 448 [447, 449] | - | 458 [456, 459] |

## ns, urand data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | - | - | 219 [219, 219] | - | 219 [219, 219] | 224 [223, 236] | - | 329 [329, 329] |
| opt I=128 | - | - | 239 [238, 239] | - | 240 [238, 241] | 291 [289, 293] | - | 389 [387, 391] |
| opt I=192 | - | - | 239 [238, 240] | - | 263 [262, 263] | 321 [317, 324] | - | 448 [439, 450] |

## TB/s, urand data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | - | - | 2.40 [2.39, 2.40] | - | 4.79 [4.79, 4.79] | 7.03 [6.67, 7.06] | - | 7.36 [7.36, 7.37] |
| opt I=128 | - | - | 2.20 [2.19, 2.20] | - | 4.38 [4.35, 4.41] | 5.40 [5.36, 5.45] | - | 6.24 [6.19, 6.26] |
| opt I=192 | - | - | 2.20 [2.19, 2.20] | - | 3.99 [3.98, 4.00] | 4.90 [4.85, 4.96] | - | 5.42 [5.39, 5.53] |

## MHz, urand data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | - | - | 1964 [1962, 1965] | - | 1964 [1961, 1965] | 1965 [1962, 1965] | - | 1954 [1949, 1964] |
| opt I=128 | - | - | 1835 [1830, 1839] | - | 1827 [1815, 1844] | 1518 [1509, 1533] | - | 1162 [1158, 1167] |
| opt I=192 | - | - | 1846 [1839, 1850] | - | 1684 [1679, 1689] | 1394 [1382, 1415] | - | 1025 [1016, 1041] |

## W, urand data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | - | - | 489 [478, 496] | - | 720 [712, 724] | 950 [941, 955] | - | 995 [984, 1032] |
| opt I=128 | - | - | 613 [609, 617] | - | 990 [981, 1013] | 1010 [990, 1042] | - | 985 [983, 1007] |
| opt I=192 | - | - | 695 [687, 732] | - | 989 [986, 1019] | 997 [981, 1042] | - | 980 [971, 1005] |

## share4, urand data: median [min, max] over boards

| | n=8 | n=16 | n=32 | n=48 | n=64 | n=96 | n=128 | n=148 |
|---|---|---|---|---|---|---|---|---|
| naive I=0 | - | - | 0.0 [0.0, 0.0] | - | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | - | 0.6 [0.0, 1.0] |
| opt I=128 | - | - | 0.0 [0.0, 0.0] | - | 0.8 [0.0, 1.0] | 1.0 [1.0, 1.0] | - | 1.0 [1.0, 1.0] |
| opt I=192 | - | - | 0.0 [0.0, 0.0] | - | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | - | 1.0 [1.0, 1.0] |


# Script output: python ridge_below.py b

# below_ab + belowb (job 25135): boards 52, 61, 9D, C3, hangs 0

## A/B: build/ridge/ridge (below_ab) against build/ridge/producer_variants pv = 0 (belowb_ab), n = 148

| arm | I | data | rate ridge | rate below | below / ridge - 1, % (per board: median [min, max]) | MHz ridge | MHz below |
|---|---|---|---|---|---|---|---|
| naive | 0 | urand | 7.36 [7.36, 7.37] | 7.36 [7.36, 7.37] | -0.01 [-0.01, 0.03] | 1950 [1948, 1964] | 1950 [1949, 1964] |
| naive | 0 | zero | 7.36 [7.36, 7.37] | 7.36 [7.36, 7.36] | -0.00 [-0.01, 0.03] | 1964 [1962, 1965] | 1964 [1962, 1965] |
| opt | 128 | urand | 798 [794, 804] | 795 [794, 802] | -0.11 [-0.57, 0.03] | 1162 [1155, 1167] | 1163 [1159, 1172] |
| opt | 128 | zero | 941 [941, 942] | 941 [941, 942] | -0.01 [-0.02, -0.01] | 1849 [1842, 1851] | 1851 [1848, 1851] |
| opt | 192 | urand | 1041 [1035, 1062] | 1038 [1035, 1058] | -0.34 [-0.44, 0.05] | 1025 [1016, 1040] | 1026 [1020, 1040] |
| opt | 192 | zero | 1411 [1411, 1412] | 1411 [1410, 1412] | -0.01 [-0.01, 0.03] | 1849 [1834, 1851] | 1849 [1834, 1851] |
| opt | 256 | urand | 1220 [1208, 1243] | 1215 [1202, 1244] | -0.36 [-0.55, 0.14] | 1008 [996, 1028] | 1004 [992, 1029] |
| opt | 256 | zero | 1873 [1871, 1874] | 1871 [1870, 1872] | -0.06 [-0.21, 0.07] | 1666 [1656, 1712] | 1661 [1632, 1681] |
| opt | 512 | urand | 1502 [1497, 1509] | 1499 [1495, 1504] | -0.22 [-0.41, -0.01] | 1243 [1236, 1270] | 1240 [1235, 1267] |
| opt | 512 | zero | 2242 [2233, 2245] | 2243 [2233, 2245] | 0.00 [-0.00, 0.01] | 1850 [1836, 1852] | 1850 [1836, 1852] |
| naive | inf | urand | 1870 [1861, 1893] | 1866 [1858, 1890] | -0.15 [-0.34, -0.05] | 1545 [1534, 1561] | 1541 [1532, 1554] |
| naive | inf | zero | 2244 [2241, 2244] | 2242 [2240, 2244] | -0.03 [-0.21, 0.01] | 1852 [1848, 1853] | 1849 [1844, 1852] |

## Heater: naive I = 0, n = 32 stream SMs (stream data zero unless noted): median [min, max] over boards

| | cyc | ns | MHz | W | share4 |
|---|---|---|---|---|---|
| h = 0 | 428 [428, 428] | 218 [218, 218] | 1965 [1963, 1965] | 422 [415, 429] | 0.0 [0.0, 0.0] |
| h = 58 zero | 430 [419, 441] | 225 [225, 226] | 1907 [1852, 1962] | 553 [546, 559] | 0.0 [0.0, 0.0] |
| h = 58 urand | 430 [417, 442] | 226 [225, 229] | 1905 [1822, 1965] | 871 [864, 934] | 0.0 [0.0, 0.0] |
| h = 116 zero | 430 [419, 441] | 225 [224, 226] | 1908 [1852, 1965] | 709 [703, 726] | 0.0 [0.0, 0.0] |
| h = 116 urand | 434 [421, 447] | 269 [268, 272] | 1614 [1550, 1660] | 1007 [998, 1010] | 1.0 [1.0, 1.0] |
| h = 116 urand, stream urand | 436 [422, 450] | 277 [276, 279] | 1574 [1515, 1626] | 995 [980, 1033] | 1.0 [1.0, 1.0] |

Relative to h = 0 (naive I = 0), %: h = 58 zero: cycles 0.4 [-2.1, 3.0], ns 3.5 [3.0, 3.9]; h = 58 urand: cycles 0.5 [-2.6, 3.2], ns 3.7 [3.1, 5.0]; h = 116 zero: cycles 0.5 [-2.0, 3.0], ns 3.5 [2.9, 3.9]; h = 116 urand: cycles 1.4 [-1.7, 4.4], ns 23.6 [23.2, 24.7]; h = 116 urand, stream urand: cycles 1.8 [-1.5, 5.0], ns 27.0 [26.7, 28.0]

## Heater: opt I = 128, n = 32 stream SMs (stream data zero unless noted): median [min, max] over boards

| | cyc | ns | MHz | W | share4 |
|---|---|---|---|---|---|
| h = 0 | 440 [440, 440] | 238 [238, 239] | 1849 [1843, 1850] | 440 [434, 446] | 0.0 [0.0, 0.0] |
| h = 58 zero | 440 [440, 441] | 238 [238, 238] | 1849 [1846, 1850] | 585 [582, 623] | 0.0 [0.0, 0.0] |
| h = 58 urand | 440 [439, 441] | 239 [238, 239] | 1844 [1841, 1852] | 910 [904, 967] | 0.0 [0.0, 0.0] |
| h = 116 zero | 440 [439, 440] | 238 [238, 239] | 1849 [1839, 1851] | 750 [738, 760] | 0.0 [0.0, 0.0] |
| h = 116 urand | 444 [444, 447] | 292 [287, 294] | 1528 [1513, 1546] | 995 [983, 1007] | 1.0 [1.0, 1.0] |
| h = 116 urand, stream urand | 445 [444, 446] | 310 [304, 312] | 1438 [1425, 1462] | 986 [983, 1035] | 1.0 [1.0, 1.0] |

Relative to h = 0 (opt I = 128), %: h = 58 zero: cycles -0.0 [-0.1, 0.0], ns -0.1 [-0.2, 0.0]; h = 58 urand: cycles -0.1 [-0.2, 0.1], ns 0.2 [-0.3, 0.3]; h = 116 zero: cycles -0.1 [-0.3, -0.0], ns -0.1 [-0.3, 0.2]; h = 116 urand: cycles 0.9 [0.8, 1.5], ns 22.4 [20.6, 23.0]; h = 116 urand, stream urand: cycles 1.1 [0.9, 1.3], ns 29.9 [27.9, 30.9]

## Heater: opt I = 192, n = 32 stream SMs (stream data zero unless noted): median [min, max] over boards

| | cyc | ns | MHz | W | share4 |
|---|---|---|---|---|---|
| h = 0 | 442 [442, 442] | 239 [239, 240] | 1849 [1845, 1852] | 463 [458, 476] | 0.0 [0.0, 0.0] |
| h = 58 zero | 442 [442, 443] | 239 [239, 239] | 1850 [1847, 1852] | 621 [595, 651] | 0.0 [0.0, 0.0] |
| h = 58 urand | 442 [442, 443] | 240 [239, 240] | 1845 [1844, 1846] | 948 [926, 970] | 0.0 [0.0, 0.0] |
| h = 116 zero | 442 [440, 442] | 239 [239, 241] | 1850 [1830, 1851] | 771 [756, 797] | 0.0 [0.0, 0.0] |
| h = 116 urand | 447 [447, 447] | 296 [290, 296] | 1512 [1508, 1538] | 995 [980, 1036] | 1.0 [1.0, 1.0] |
| h = 116 urand, stream urand | 449 [447, 450] | 320 [314, 323] | 1406 [1384, 1425] | 1006 [979, 1023] | 1.0 [1.0, 1.0] |

Relative to h = 0 (opt I = 192), %: h = 58 zero: cycles -0.0 [-0.1, 0.0], ns -0.0 [-0.1, -0.0]; h = 58 urand: cycles -0.0 [-0.1, 0.2], ns 0.2 [0.1, 0.5]; h = 116 zero: cycles -0.0 [-0.4, -0.0], ns -0.0 [-0.2, 0.6]; h = 116 urand: cycles 1.1 [1.0, 1.1], ns 23.5 [21.7, 24.0]; h = 116 urand, stream urand: cycles 1.6 [1.1, 1.7], ns 33.7 [31.8, 35.2]

## Producer variants: cycles per tile, n = 32, zero: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 428 [428, 428] | 440 [440, 440] | 442 [442, 442] |
| PT | 429 [429, 429] | 440 [440, 441] | 443 [443, 444] |
| PH | 491 [491, 491] | 492 [492, 492] | 500 [500, 500] |
| P1D | 453 [453, 453] | 454 [454, 455] | 462 [462, 462] |
| D6 | 511 [511, 511] | 527 [527, 528] | 528 [528, 529] |
| D3 | 563 [563, 564] | 546 [546, 547] | 547 [546, 548] |
| D1 | 1412 [1361, 1416] | 1342 [1273, 1349] | 1344 [1275, 1350] |

## Producer variants: ns per tile, n = 32, zero: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 218 [218, 218] | 238 [238, 239] | 239 [239, 240] |
| PT | 218 [218, 219] | 238 [238, 239] | 240 [239, 241] |
| PH | 250 [250, 250] | 266 [266, 267] | 270 [270, 271] |
| P1D | 231 [231, 231] | 246 [245, 246] | 250 [249, 250] |
| D6 | 260 [260, 260] | 285 [285, 286] | 286 [285, 286] |
| D3 | 287 [286, 287] | 296 [295, 296] | 296 [295, 296] |
| D1 | 719 [693, 721] | 726 [687, 729] | 727 [688, 730] |

## Producer variants: SM clock MHz, n = 32, zero: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 1965 [1963, 1965] | 1849 [1842, 1850] | 1849 [1845, 1852] |
| PT | 1965 [1963, 1965] | 1849 [1842, 1850] | 1849 [1844, 1852] |
| PH | 1965 [1963, 1965] | 1850 [1845, 1851] | 1850 [1844, 1852] |
| P1D | 1965 [1962, 1965] | 1850 [1845, 1852] | 1850 [1846, 1852] |
| D6 | 1965 [1963, 1965] | 1850 [1844, 1851] | 1850 [1845, 1852] |
| D3 | 1965 [1963, 1965] | 1850 [1844, 1851] | 1850 [1844, 1852] |
| D1 | 1965 [1963, 1965] | 1851 [1846, 1852] | 1851 [1846, 1852] |

## Producer variants: rate / P0 - 1, %, n = 32, zero: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| PT | -0.2 [-0.2, -0.2] | -0.0 [-0.0, 0.0] | -0.2 [-0.4, -0.2] |
| PH | -12.8 [-12.8, -12.8] | -10.4 [-10.5, -10.4] | -11.5 [-11.6, -11.5] |
| P1D | -5.6 [-5.6, -5.6] | -3.0 [-3.1, -3.0] | -4.2 [-4.3, -4.2] |
| D6 | -16.2 [-16.2, -16.2] | -16.4 [-16.4, -16.4] | -16.3 [-16.3, -16.3] |
| D3 | -24.0 [-24.1, -24.0] | -19.3 [-19.5, -19.3] | -19.1 [-19.3, -19.1] |
| D1 | -69.7 [-69.8, -68.6] | -67.1 [-67.3, -65.4] | -67.1 [-67.2, -65.3] |

## Producer variants: cycles per tile, n = 148, urand: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 643 [641, 647] | 453 [452, 459] | 459 [458, 461] |
| PT | 643 [641, 647] | 452 [452, 458] | 460 [459, 461] |
| PH | 644 [642, 648] | 503 [503, 526] | 516 [516, 518] |
| P1D | 631 [630, 631] | 466 [466, 481] | 478 [477, 478] |
| D6 | 672 [672, 673] | 537 [537, 552] | 544 [543, 554] |
| D3 | 738 [738, 738] | 567 [565, 579] | 546 [544, 553] |
| D1 | 1392 [1391, 1393] | 1297 [1297, 1298] | 1298 [1289, 1299] |

## Producer variants: ns per tile, n = 148, urand: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 329 [329, 330] | 389 [387, 393] | 448 [440, 451] |
| PT | 329 [329, 329] | 389 [386, 393] | 447 [440, 450] |
| PH | 330 [329, 330] | 399 [396, 402] | 458 [453, 461] |
| P1D | 321 [321, 321] | 381 [380, 384] | 439 [433, 443] |
| D6 | 342 [342, 342] | 407 [402, 408] | 464 [460, 466] |
| D3 | 376 [376, 376] | 414 [410, 415] | 463 [459, 466] |
| D1 | 709 [708, 710] | 704 [703, 704] | 705 [705, 706] |

## Producer variants: SM clock MHz, n = 148, urand: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 1952 [1946, 1964] | 1164 [1163, 1170] | 1027 [1017, 1041] |
| PT | 1951 [1947, 1964] | 1165 [1163, 1170] | 1031 [1020, 1042] |
| PH | 1952 [1949, 1964] | 1267 [1257, 1307] | 1128 [1123, 1138] |
| P1D | 1964 [1963, 1965] | 1225 [1219, 1255] | 1090 [1080, 1101] |
| D6 | 1964 [1964, 1965] | 1330 [1317, 1356] | 1178 [1171, 1188] |
| D3 | 1964 [1963, 1965] | 1368 [1364, 1411] | 1185 [1172, 1190] |
| D1 | 1964 [1963, 1965] | 1844 [1841, 1845] | 1841 [1826, 1844] |

## Producer variants: rate / P0 - 1, %, n = 148, urand: median [min, max] over boards

| | naive I=0 | opt I=128 | opt I=192 |
|---|---|---|---|
| P0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| PT | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.2] | 0.1 [-0.1, 0.5] |
| PH | -0.1 [-0.1, -0.0] | -2.5 [-2.7, -1.7] | -2.3 [-2.9, -1.9] |
| P1D | 2.6 [2.5, 2.6] | 2.0 [1.8, 2.5] | 1.8 [1.6, 2.4] |
| D6 | -3.7 [-3.8, -3.7] | -4.1 [-4.7, -3.2] | -3.6 [-4.4, -2.9] |
| D3 | -12.3 [-12.4, -12.3] | -5.6 [-6.5, -5.1] | -3.3 [-4.2, -3.0] |
| D1 | -53.5 [-53.6, -53.4] | -44.7 [-45.0, -44.2] | -36.5 [-37.7, -36.0] |


# Script output: python ridge_below.py model

# Floor model: cycles per tile = max(T_floor, T_roof), T_roof = max(16384 n f / BW, 2 I)

T_floor = cycles per tile of the same arm and I at n = 32, zero data (below_n). BW = naive I = 0, zero, n = 148.

| arm | I | n | data | T_floor | MHz | T_hbm | T_roof | model cycles | measured cycles | model share of the roofline at the row clock, % | measured share, % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| opt | 128 | 64 | zero | 438 [438, 438] | 1849 [1845, 1850] | 264 [263, 264] | 264 [263, 264] | 438 [438, 438] | 438 [438, 438] | 60.1 [59.9, 60.2] | 60.2 [60.0, 60.3] |
| opt | 128 | 64 | urand | 438 [438, 438] | 1827 [1815, 1844] | 260 [259, 263] | 260 [259, 263] | 438 [438, 438] | 438 [438, 439] | 59.4 [59.1, 60.0] | 59.5 [59.1, 59.9] |
| opt | 128 | 96 | zero | 438 [438, 438] | 1849 [1846, 1851] | 395 [395, 396] | 395 [395, 396] | 438 [438, 438] | 440 [439, 442] | 90.2 [90.0, 90.3] | 89.9 [89.2, 90.0] |
| opt | 128 | 96 | urand | 438 [438, 438] | 1518 [1509, 1533] | 324 [323, 328] | 324 [323, 328] | 438 [438, 438] | 442 [442, 443] | 74.0 [73.7, 74.8] | 73.4 [72.9, 74.1] |
| opt | 128 | 128 | zero | 438 [438, 438] | 1850 [1848, 1852] | 527 [526, 528] | 527 [526, 528] | 527 [526, 528] | 529 [529, 530] | 100.0 [100.0, 100.0] | 99.6 [99.5, 99.6] |
| opt | 128 | 148 | zero | 438 [438, 438] | 1850 [1848, 1852] | 610 [608, 610] | 610 [608, 610] | 610 [608, 610] | 610 [609, 611] | 100.0 [100.0, 100.0] | 99.9 [99.9, 100.0] |
| opt | 128 | 148 | urand | 438 [438, 438] | 1162 [1158, 1167] | 383 [382, 385] | 383 [382, 385] | 438 [438, 438] | 451 [450, 456] | 87.3 [87.1, 87.8] | 84.8 [84.1, 85.2] |
| opt | 192 | 64 | zero | 440 [440, 441] | 1851 [1847, 1852] | 264 [263, 264] | 384 [384, 384] | 440 [440, 441] | 440 [440, 440] | 87.2 [87.2, 87.2] | 87.3 [87.2, 87.3] |
| opt | 192 | 64 | urand | 440 [440, 441] | 1684 [1679, 1689] | 240 [239, 241] | 384 [384, 384] | 440 [440, 441] | 442 [442, 443] | 87.2 [87.2, 87.2] | 86.8 [86.8, 86.9] |
| opt | 192 | 96 | zero | 440 [440, 441] | 1849 [1833, 1851] | 395 [392, 396] | 395 [392, 396] | 440 [440, 441] | 442 [442, 443] | 89.7 [89.1, 89.9] | 89.3 [88.6, 89.4] |
| opt | 192 | 96 | urand | 440 [440, 441] | 1394 [1382, 1415] | 298 [296, 302] | 384 [384, 384] | 440 [440, 441] | 448 [447, 449] | 87.2 [87.2, 87.2] | 85.7 [85.5, 86.0] |
| opt | 192 | 128 | zero | 440 [440, 441] | 1849 [1836, 1851] | 527 [524, 528] | 527 [524, 528] | 527 [524, 528] | 531 [528, 532] | 100.0 [100.0, 100.0] | 99.2 [99.2, 99.2] |
| opt | 192 | 148 | zero | 440 [440, 441] | 1849 [1838, 1851] | 609 [606, 610] | 609 [606, 610] | 609 [606, 610] | 610 [607, 611] | 100.0 [100.0, 100.0] | 99.9 [99.8, 99.9] |
| opt | 192 | 148 | urand | 440 [440, 441] | 1025 [1016, 1041] | 338 [335, 343] | 384 [384, 384] | 440 [440, 441] | 458 [456, 459] | 87.2 [87.2, 87.2] | 83.9 [83.7, 84.1] |


# Script output: python ridge_below_rr.py

# bxmp_ridge + below_ridgeref (job 25154 / 25154): boards 1B, 52, 61, 9D, hangs 0

BW (naive I = 0 zero, below_ridgeref), TB/s: 7.36 [7.36, 7.36]

## A/B: bxmp_ridge np = 1 against below_ridgeref (build/ridge/ridge), rate / ref - 1, % (median [min, max] over boards)

| arm | I | urand | zero |
|---|---|---|---|
| opt | 128 | 0.08 [-0.03, 0.72] | 0.00 [-0.00, 0.01] |
| opt | 192 | 0.05 [-0.00, 0.44] | 0.00 [-0.01, 0.01] |
| opt | 256 | -0.08 [-0.22, 0.05] | -0.04 [-0.06, 0.17] |
| opt | 320 | -0.00 [-0.09, 0.31] | -0.14 [-0.40, 3.66] |
| opt | 384 | 0.13 [-0.03, 0.36] | -0.15 [-0.43, 0.95] |
| opt | 512 | 0.04 [-0.13, 0.40] | -0.00 [-0.09, 0.00] |
| naive | 0 | 0.01 [0.00, 0.01] | 0.00 [-0.00, 0.00] |
| naive | inf | -0.11 [-0.15, -0.09] | 0.01 [-0.00, 0.03] |

Largest per-board |difference|: 3.66 % (gate: 1 %): FAIL

## opt, urand data: ridge.cu (ref), np = 1 and np = 2 (bxmp_ridge)

| I | rate ref, TFLOP/s | rate np=1 | rate np=2 | np=2 / np=1 - 1, % | MHz ref | MHz np=1 | MHz np=2 | % of roofline at clock: ref | np=1 | np=2 | W np=1 | W np=2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 799 [795, 818] | 802 [796, 818] | 857 [843, 873] | 6.6 [5.9, 7.2] | 1161 [1155, 1186] | 1161 [1157, 1183] | 710 [698, 728] | 84.8 [84.3, 86.9] | 85.1 [84.5, 86.9] | 99.5 [98.9, 99.8] | 984 [983, 988] | 984 [983, 985] |
| 192 | 1050 [1036, 1065] | 1051 [1039, 1065] | 1070 [1057, 1087] | 1.8 [1.6, 2.2] | 1029 [1018, 1045] | 1027 [1015, 1040] | 883 [872, 898] | 84.1 [83.9, 84.2] | 84.5 [84.3, 84.6] | 99.9 [99.8, 100.1] | 983 [975, 1003] | 999 [983, 1011] |
| 256 | 1226 [1208, 1243] | 1225 [1206, 1243] | 1211 [1197, 1236] | -0.9 [-1.3, -0.6] | 1014 [996, 1030] | 1013 [995, 1029] | 1000 [989, 1022] | 99.7 [99.5, 100.0] | 99.8 [99.6, 100.0] | 99.8 [99.7, 100.0] | 1018 [1009, 1035] | 984 [982, 1011] |
| 320 | 1329 [1312, 1353] | 1332 [1311, 1352] | 1319 [1297, 1344] | -0.9 [-1.1, -0.6] | 1099 [1082, 1117] | 1102 [1081, 1120] | 1090 [1070, 1110] | 100.0 [99.6, 100.0] | 100.0 [99.0, 100.0] | 99.9 [99.7, 100.0] | 1008 [987, 1011] | 1007 [986, 1011] |
| 384 | 1401 [1387, 1433] | 1402 [1388, 1438] | 1388 [1375, 1420] | -1.0 [-1.2, -0.9] | 1159 [1144, 1183] | 1161 [1146, 1186] | 1148 [1134, 1173] | 99.9 [99.5, 100.0] | 99.8 [99.4, 100.0] | 99.9 [99.2, 100.2] | 986 [985, 988] | 997 [982, 1009] |
| 512 | 1502 [1493, 1536] | 1501 [1496, 1542] | 1494 [1485, 1523] | -0.7 [-1.3, -0.2] | 1255 [1237, 1267] | 1255 [1236, 1276] | 1241 [1232, 1254] | 99.9 [97.3, 100.0] | 99.8 [97.3, 100.0] | 100.0 [97.7, 100.6] | 981 [978, 984] | 1007 [976, 1009] |

## opt, zero data: ridge.cu (ref), np = 1 and np = 2 (bxmp_ridge)

| I | rate ref, TFLOP/s | rate np=1 | rate np=2 | np=2 / np=1 - 1, % | MHz ref | MHz np=1 | MHz np=2 | % of roofline at clock: ref | np=1 | np=2 | W np=1 | W np=2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 941 [941, 942] | 941 [941, 942] | 941 [940, 941] | -0.1 [-0.1, -0.0] | 1848 [1833, 1850] | 1848 [1833, 1850] | 1849 [1834, 1851] | 99.9 [99.9, 99.9] | 99.9 [99.9, 99.9] | 99.9 [99.8, 99.9] | 900 [892, 929] | 897 [886, 908] |
| 192 | 1411 [1410, 1413] | 1411 [1411, 1413] | 1408 [1408, 1410] | -0.2 [-0.2, -0.2] | 1848 [1834, 1850] | 1849 [1834, 1850] | 1849 [1834, 1850] | 99.9 [99.8, 99.9] | 99.9 [99.9, 99.9] | 99.7 [99.6, 99.7] | 976 [968, 986] | 978 [963, 995] |
| 256 | 1872 [1870, 1873] | 1872 [1868, 1875] | 1867 [1864, 1871] | -0.3 [-0.3, -0.1] | 1667 [1641, 1699] | 1668 [1642, 1690] | 1654 [1646, 1687] | 99.3 [99.3, 99.5] | 99.4 [99.2, 99.5] | 99.1 [98.9, 99.2] | 1010 [1009, 1034] | 985 [983, 1015] |
| 320 | 2099 [2050, 2119] | 2113 [2077, 2125] | 2071 [2062, 2078] | -1.9 [-3.0, -0.2] | 1731 [1697, 1748] | 1743 [1712, 1754] | 1709 [1707, 1713] | 100.0 [99.6, 100.0] | 100.0 [100.0, 100.1] | 100.0 [99.5, 100.1] | 995 [983, 1009] | 995 [979, 1009] |
| 384 | 2215 [2193, 2227] | 2216 [2203, 2221] | 2202 [2180, 2207] | -0.7 [-1.0, -0.5] | 1825 [1813, 1837] | 1828 [1815, 1832] | 1815 [1800, 1821] | 100.1 [99.8, 100.1] | 100.0 [100.0, 100.1] | 100.0 [99.9, 100.2] | 985 [983, 988] | 1009 [981, 1012] |
| 512 | 2243 [2233, 2245] | 2242 [2233, 2245] | 2242 [2234, 2245] | 0.0 [-0.0, 0.1] | 1850 [1836, 1852] | 1850 [1836, 1852] | 1850 [1837, 1852] | 100.0 [100.0, 100.3] | 100.0 [99.9, 100.3] | 100.0 [100.0, 100.3] | 917 [908, 931] | 945 [925, 966] |


# Script output: python ridge_below_rr.py rrz

# A/B repeat (job 25155): opt zero, mp np = 1 / ridge.cu - 1, % per board (median over 6 rows each); hangs 0

| I | 1B | 52 | 61 | 9D |
|---|---|---|---|---|
| 256 | 0.00 | -0.01 | -0.03 | -0.01 |
| 320 | 0.00 | -0.00 | -0.02 | 0.04 |
| 384 | -0.00 | 0.00 | 0.00 | -0.03 |

Largest per-board |difference|: 0.04 % (gate: 1 %): PASS

Rows in file order (TFLOP/s; the first rows of a board are low: warm-up):

I = 256, 1B: mp [1874, 1872, 1874, 1874, 1874, 1874], ref [1874, 1874, 1874, 1873, 1874, 1874]
I = 256, 52: mp [1871, 1870, 1872, 1875, 1872, 1872], ref [1875, 1872, 1872, 1875, 1872, 1872]
I = 256, 61: mp [1870, 1870, 1872, 1874, 1870, 1870], ref [1876, 1872, 1870, 1874, 1870, 1868]
I = 256, 9D: mp [1873, 1871, 1876, 1876, 1876, 1876], ref [1876, 1875, 1876, 1876, 1876, 1876]
I = 320, 1B: mp [2086, 2093, 2114, 2114, 2114, 2114], ref [2114, 2114, 2114, 2114, 2114, 2111]
I = 320, 52: mp [2083, 2105, 2153, 2154, 2152, 2152], ref [2152, 2152, 2152, 2153, 2152, 2152]
I = 320, 61: mp [2092, 2110, 2125, 2124, 2123, 2122], ref [2125, 2123, 2123, 2124, 2123, 2123]
I = 320, 9D: mp [2034, 2063, 2139, 2137, 2133, 2132], ref [2132, 2132, 2131, 2135, 2134, 2131]
I = 384, 1B: mp [2233, 2238, 2245, 2245, 2245, 2245], ref [2245, 2245, 2245, 2245, 2245, 2245]
I = 384, 52: mp [2225, 2232, 2241, 2244, 2241, 2241], ref [2243, 2240, 2241, 2244, 2241, 2240]
I = 384, 61: mp [2202, 2205, 2218, 2218, 2217, 2216], ref [2218, 2216, 2216, 2218, 2216, 2216]
I = 384, 9D: mp [2191, 2200, 2222, 2224, 2220, 2220], ref [2225, 2221, 2220, 2223, 2220, 2219]
