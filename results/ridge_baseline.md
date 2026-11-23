# Ridge analysis: the baseline kernel was issuer-bound (short history)

The ridge results now come from `kernel/ridge/ridge.cu`, arm `opt` (`results/ridge.md`). This note keeps what the earlier
work found about the first kernel. The code and the full results of that work are not in this branch. They are on the
branch `ridge-point-fix`, up to commit 439c4d8, and the set and job names below refer to that branch. The rows of those
jobs are not published (not on that branch either), so the numbers in this note cannot be checked from the repository.

## The baseline kernel (`kernel/ix/ix.cu`, base loop; removed)

A synthetic roofline kernel: 1 CTA per SM, a 12-slot TMA ring of 16 KB A tiles, a resident 32 KB B tile, and one MMA warp
that issues `tcgen05.mma` M128 N256 K16 (bf16, 128 cycles of tensor work for each MMA). I = tensor FLOP per HBM byte.

## What limited it at the ridge (zero data, so no power cap)

- **The MMA issue loop, not the hardware.** The loop cost 481 cycles for each tile + 72 cycles for each MMA (set xb, job
  24866). At I = 256 the kernel got 79.3 % of the measured roofline.
  - The rate with no HBM traffic (the producer gives each slot without a TMA load) was the same as with HBM (within 0.1 %).
  - MMA at full rate plus a free TMA stream at full rate on the same SMs did not slow each other.
  - A deeper ring did not help after 4 slots.
- **About 122 cycles of each tile were the measurement.** The timer read (globaltimer + warp shuffle) on each tile was in
  the MMA loop. With one timer read for each 16 tiles (arm T), the cost became 359 + 72 k for k MMAs per tile (set xc, job 24989).
- **With a fast loop the next limit was the producer thread.** The fast `ix` arms (K, L, C2 and two issuing warps) went
  down to a flat 403-426 cycles for each tile with no HBM traffic. A change of 4 instructions in the producer loop changed
  their rate by 7-8 % (job 24998). The producer loop of the ridge kernel is shorter: its opt arm uses 244 cycles at 1 MMA per tile and
  the tensor time (128 cycles for each MMA) at 2 or more MMAs per tile (job 25045).
- **A 2-CTA MMA (cta_group::2) did not help.** It gave at most +3.3 % over the matching 1-CTA arm with random data
  (jobs 25006, 25007).

## Effect on the earlier cap results

The earlier ridge cap results (r3, G5 = x5, x7, x8, and xd with the base loop) used this issuer-bound kernel.
- Their zero-data reference was only about 79 % of the roofline at I = 256.
- Their cap loss (1 - urand / zero) was smaller than the cap loss of a fast kernel: 26-30 % for the base loop against
  33-36 % for the fast arms at I = 256-384 (job 25003). A fast loop draws more power, so the clock falls more.

Thus the ridge cap numbers come only from the ridge kernel, arm opt (jobs 25045, 25049).
