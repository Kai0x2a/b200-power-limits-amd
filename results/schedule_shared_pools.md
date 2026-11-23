# Scheduling trade-off (follow-up to G4), job 24672

Kernel: build/schedule with shared work pools (Hp, Cp) and two SM groups (nh, patb). Same total work as G4 (HQ x 148 MMA batches,
CQ x 148 MB copy). 4 boards, 5 rounds, hr=none (no FFMA anywhere). Light work = HBM copy only (s ~ 0.19).
Tables: `python analysis/schedule_shared_pools.py` (qd, qt); pooled-baseline comparison below.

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
