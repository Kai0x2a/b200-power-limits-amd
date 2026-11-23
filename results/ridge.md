# Ridge point: the power cap at the ridge point (kernel/ridge/ridge.cu, bf16)

This study measures the speed, the SM clock and the board power of one B200 kernel at arithmetic intensities I from 0 to
pure MMA (I = inf). The kernel streams data from HBM to the tensor cores. The question: is the speed at the ridge point
farther below its theoretical maximum than the speed at other I? (Question 4 in `README.md`.)

- Kernel: `kernel/ridge/ridge.cu` (see `kernel/README.md`). The opt arm (K + L + C2) is the main kernel. The naive arm
  (a simple issue loop) is a reference and gives the anchors.
- Script: `analysis/ridge.py` (tables, full outputs at the end) and `analysis/ridge_figs.py` (figures in `fig/ridge/`).
- Data: `data/ridge/` (rows and config files of jobs 25044, 25045, 25049). Sets: ridge_smoke (job 25044), ridge_arms and
  ridge_loop (job 25045), ridge_high (job 25049). `data/ridge/check_25051/`: the reproduction check (see below).
- History of the first kernel of this study (removed): `results/ridge_baseline.md`.

## Test conditions

| Item | Value |
|---|---|
| GPU | NVIDIA B200, 148 SMs, power limit 1000 W (the default, also the enforced limit) |
| Boards | 3 boards in one node (PCI bus 52, 61, 9D). One more board (bus 43) was defective and was not used. |
| Software | CUDA 13.1 (nvcc V13.1.115), NVIDIA driver 620.70.06 (see below) |
| Kernel | 1 CTA per SM, 12-slot TMA ring of 16 KB A tiles, resident 32 KB B tile, `tcgen05.mma` M128 N256 K16, bf16 |
| Data | urand: each bf16 value has a random sign, a fixed exponent and 7 random mantissa bits, so \|v\| is in [0.5, 1) (`rand_word` in `ridge.cu`). zero: all bits 0 (much lower power). Other distributions (for example normal data) are not measured. |
| Run | 3.5 s per row (ridge_loop noload rows: 2 s). The measured window is 0.4-0.95 of the run. |
| Idle | 300 ms idle before each row (`pre_idle_ms`). All rows are used, also the rows with the power cap active. |
| Order | 2 rounds per set. The second round has the reverse order. A seed per set and GPU shuffles each round. |
| SMs | n = 148 (ridge_loop also has n = 96, where the power cap is not active) |

I = tensor FLOP per HBM byte. The anchors are measured on the same kernel with zero data (arm naive): BW = the TB/s at
I = 0 (TMA only), P = the TFLOP/s at I = inf (MMA only, no HBM loads). R = min(I BW, P) is the measured roofline.
Each table cell is the median over the 3 boards [min, max], and each board value is the median over its 2 rounds.

The study jobs did not record the driver version. The check job 25051 (below) ran on the same node and recorded driver
620.70.06. I did not measure if a different driver changes the results.

## What the columns measure

| Column | Measurement |
|---|---|
| TFLOP/s (`A_main`) | Tensor FLOP that the MMA warps issue in the window, divided by the window length (globaltimer). At I = 0: TB/s. |
| SM clock (`mhz_true`) | For each SM: `clock64` cycles divided by globaltimer ns over the window (probe thread). Median over the SMs. |
| power W (`P_W`) | NVML energy counter at the window end minus at the window start, divided by the host time between the two reads. |
| `w_max_nvml` | The largest `nvmlDeviceGetPowerUsage` reading in the window (sampled each 1 ms). On this GPU each reading is the power averaged over 1 s (`nvml.h`). |
| share4 | The share of the 1 ms NVML samples in the window with clock-event reason 0x4 (`nvmlClocksEventReasonSwPowerCap`, the software power cap). 1 = the cap held the clock in all of the window, 0 = never. |

**The power readings and the 1000 W limit.** Under the cap (share4 >= 0.99, 635 rows) the 1 s NVML average stays at
994-1000 W (5-95 % range; the largest value in all rows is 1005.9 W). `P_W` has two modes. In 470 of these rows it is
0-2 % below `w_max_nvml` (median 983 W). In 165 rows it is 3-5 % above (median 1034 W). The high mode occurs on all
3 boards and with both data kinds, in about 1 of 4 rows of 3.5 s and in 1 % of the 2 s rows. I did not find its cause.
Thus a `P_W` above 1000 W does not show that the board drew more than the limit, and power differences of up to about
50 W between rows under the cap are within this offset. This file does not read them as real differences. The power
changes with zero data (for example 974 W to 575 W above the ridge) are much larger than the offset.

## Reproduce

All commands run from the top directory of the repository.

```
python3 -m pip install -r requirements.txt   # numpy, matplotlib (analysis), nvidia-ml-py (harness)
make ridge                      # build/ridge/ridge
make cfg                        # cfg/ridge_{smoke,arms,loop,high}_r*.txt (ranks 0-2 = the files that the jobs ran)
LM_DATA=<your data dir> PY=<python with pynvml> \
  sbatch -p <partition> --time=00:20:00 --gres=gpu:3 -o logs/%j.out harness/job.sh ridge_smoke
```

Without Slurm, run one GPU (rank r reads `cfg/<set>_r<r>.txt`; the job id in the file names is `local`):

```
LM_DATA=<your data dir> PY=<python with pynvml> GPU_RANK=0 CUDA_VISIBLE_DEVICES=0 bash harness/run.sh ridge_smoke
```

Set times in our jobs: ridge_smoke 2.8 min, ridge_arms 12.7 min, ridge_loop 7.1 min, ridge_high 2.1 min (each set runs
on all GPUs at the same time). If a GPU is defective, set `SKIP_BUS=<pci bus id>`. `make cfg` writes ranks 0-3 only, so
use at most 4 GPUs (with more, `run.sh` stops at the ranks with no config file).

The tables and the figures of this file (study data in `data/ridge/`):

```
cd analysis
python3 ridge.py smoke | arms | high | curve
python3 ridge_figs.py
```

## Compare your runs with our numbers

```
cd analysis
python3 ridge.py compare <your data dir>              # arms naive and opt; add --all for all arms
python3 ridge_figs.py --yours <your data dir>         # our figures with your points; writes <your data dir>/fig/
```

`compare` reads each ridge_* set in your directory (any job id) and puts your values next to ours for each row key
(arm, I, data, noload, n): the rate, the SM clock, the power and the share of R (your R from your anchors).
`diff` = your median / our median - 1. `in` = yes if your median rate is inside our range over the 3 boards.
Our range comes from only 3 boards in one node, so a value outside it is not necessarily an error.
Check (job 25051, 2026-11-22): set ridge_smoke, built and run from this branch on the same 3 boards, against job 25044.
All 22 row keys are within 0.2 % of our rate. 21 of 22 are inside our range. The key naive, I = 320, urand is at the
lower edge of our range (0.0003 % below our lowest board; 0.08 % below our median). The rows and config files of this
job are in `data/ridge/check_25051/` (`gpus.csv` = the bus, driver and power limit of each GPU, from the job log).
To repeat the check: `python3 ridge.py compare ../data/ridge/check_25051`.

Things that possibly change the results: the power limit (`nvidia-smi -q -d POWER`), the board temperature, the cooling,
a power profile or power smoothing, and other work on the same node.

## Why opt is the kernel for the cap question

- With zero data on 96 SMs (no power cap, share4 = 0, clock 1847 MHz) opt gets 100.0 % of min(I BW, P) at I = 256-384
  and 93.8-94.4 % at I = 128-192. naive gets 72-97 %. So at and above the ridge the opt loop adds no loss of its own.
- The loop alone (noload, n = 148): opt uses 244 cycles per tile at k = 1 MMA per tile and 128 k cycles (the tensor time)
  for k >= 2. naive uses 361 + 72 k (433-792 cycles at k = 1-6; fit over k = 1-6, where the loop sets the rate).

## The power cap at the ridge (opt, n = 148, urand data; measured ridge P / BW = 304)

Uncapped roofline R = min(I BW, P) with BW = 7.36 TB/s, P = 2240 TFLOP/s (zero-data anchors). Tensor peak at the row clock
= 148 x 8192 x f.

| I | 128 | 192 | 256 | 320 | 384 | 512 | inf |
|---|---|---|---|---|---|---|---|
| TFLOP/s | 799 | 1035 | 1204 | 1307 | 1387 | 1494 | 1863 |
| share of R, % | 84.8 | 73.2 | 63.9 | 58.3 | 61.9 | 66.6 | 83.1 |
| SM clock, MHz | 1160 | 1016 | 994 | 1078 | 1145 | 1244 | 1537 |
| share of the roofline at the row clock, % | 84.8 | 84.0 | 99.9 | 100.0 | 99.9 | 99.7 | 100.1 |
| power, W | 981 | 985 | 1011 | 993 | 990 | 987 | 983 |

The values are the output of `ridge.py curve`: I = 128-512 from ridge_arms (job 25045), I = inf from ridge_high
(job 25049). I = inf is arm naive, because opt has no I = inf kernel (at I = inf there is no TMA stream, so the loop
changes of opt do not apply). I = inf per board: 1859-1884 TFLOP/s at 1532-1551 MHz. The same I = inf row in ridge_arms
gave the same rate (1853-1883 TFLOP/s at 1528-1542 MHz) at 1006-1037 W per board. 5 of its 6 rows are in the high mode
of `P_W` (see "What the columns measure"); the 1 s NVML average was 994-1002 W in both jobs. I = 0 (TMA only) with urand (ridge_arms, per board): 7.36 TB/s at 1943-1961 MHz
(share4 0.3-1.0), the same rate as zero data.

## Outcome

1. **With random data, the cap is active at every I (share4 = 1) and the power stays at about 1000 W** (`P_W` medians
   981-1011 W).
2. **At and above the ridge (I >= 256) the loss is the SM-clock cut only.** The rate is the tensor peak at the row clock
   (99.7-100.0 %). The rate falls with the clock: at I = 320 the clock is 58.4 % of 1847 MHz and the rate is 58.3 % of R.
3. **The clock is lowest near the ridge.** 994-1078 MHz at I = 256-320, against 1160 at I = 128, 1244 at I = 512 and
   1537 at I = inf. The power is about 1000 W at all I (the differences are within the offset of
   `P_W`), so the board energy per SM cycle is largest where the clock is lowest, at I = 192-320.
   The share of R is lowest at I = 320 (58.3 %), next to the ridge (304).
4. **The cap moves the ridge to a lower I.** At 994 MHz the tensor peak is 1205 TFLOP/s, so the kernel is compute-bound
   at I = 256 (99.9 % of the tensor peak at its clock), where the uncapped roofline is memory-bound (I BW = 1884).
5. **Below the ridge (I = 128-192) the clock cut is not the full loss.** The rate is 84-85 % of the roofline at the row
   clock. At I = 128 that roofline is I BW (84.8 %). At I = 192 it is the tensor peak at 1016 MHz (1232 TFLOP/s, below
   I BW = 1413), so the rate is 84.0 % of the tensor peak and 73.2 % of I BW. The tensor time (256 and 384 cycles per
   tile) and the loop alone are below the measured 450-457 cycles per tile, and the HBM time at 1160 MHz (I = 128) is
   about 382 cycles. A TMA-only stream with urand keeps 7.36 TB/s, but at about 1950 MHz, not at 1000-1160 MHz.
   The source of the 15 % gap is not measured.
6. **Zero data is not an uncapped reference at n = 148.** With zero data opt is also capped at I = 256-384 (share4 = 1,
   1636-1802 MHz). So the reference for the cap loss is R (or zero data on 96 SMs), not zero data on 148 SMs.
   Cap loss 1 - urand / zero (n = 148): 15.1, 26.6, 35.5, 35.4, 35.9, 33.4 % at I = 128-512.
7. **96 SMs give the same picture.** urand is capped at all I (1378-1511 MHz); share of the roofline at the row clock
   99.7-99.9 % at I = 256-384, 77.5 % at 128 and 85.6 % at 192.

## Above the ridge: I = 512-2048 and inf (opt, n = 148, set ridge_high, job 25049)

Boards 52, 61, 9D, 2 rounds, no hang. I = inf = MMA only on a resident A tile in shared memory, no HBM loads (a measured
row, not a model). opt with K needed k = I / 64 = 10, 16, 24, 32 MMAs per tile: four new kernel instances for each of
the 4 K arms (16 in all). The other 43 functions of the binary (36 `ridge_kernel` instances, `fill_kernel` and 6 `cap`
helpers) have the same SASS as before this change.

| I | 512 | 640 | 768 | 1024 | 1536 | 2048 | inf |
|---|---|---|---|---|---|---|---|
| TFLOP/s, urand | 1493 | 1564 | 1603 | 1653 | 1710 | 1733 | 1863 |
| % of P, urand | 66.5 | 69.7 | 71.5 | 73.8 | 76.3 | 77.3 | 83.1 |
| SM clock MHz, urand | 1245 | 1292 | 1325 | 1385 | 1411 | 1431 | 1537 |
| % of the tensor peak at the row clock, urand | 99.6 | 99.9 | 99.8 | 99.9 | 100.0 | 99.9 | 100.1 |
| power W, urand (share4 = 1) | 1003 | 985 | 985 | 987 | 1005 | 988 | 983 |
| TFLOP/s, zero (share4 = 0, 1847 MHz) | 2241 | 2241 | 2241 | 2241 | 2241 | 2241 | 2243 |
| power W, zero | 974 | 905 | 840 | 805 | 739 | 706 | 575 |

1. **With urand the cap is active at every I up to inf.** The rate is the tensor peak at the row clock (99.6-100.1 %),
   so the loss is the clock cut only.
2. **The clock rises with I above the ridge**: 1245 MHz at I = 512 to 1537 MHz at inf. The rate goes from 66.5 % to
   83.1 % of P.
3. **With zero data the power falls with I**: 974 W at I = 512 to 575 W at inf (no cap, 1847 MHz). The HBM traffic per
   FLOP falls as 1 / I. With urand the power is at the cap at all I and the clock goes up with I. That the HBM power is
   the part that moves the clock is an inference from these two facts; I did not measure the HBM power directly.

## Not settled

- The source of the gap below the ridge (point 5).
- Only one tile shape (M128 N256 K16, 12 slots, 1 CTA per SM). The numerical result is not checked (accumulators not read).
- 3 boards.

# Script output: python3 ridge.py smoke (job 25044)

# ridge smoke: set ridge_smoke, boards 52, 61, 9D

## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)

| board | n | BW | P |
|---|---|---|---|
| 52 | 148 | 7.360 | 2245 |
| 61 | 148 | 7.357 | 2245 |
| 9D | 148 | 7.365 | 2241 |

## zero data, n = 148: median [min, max] over boards

| arm | I=128 | I=256 | I=320 | I=512 |
|---|---|---|---|---|
| naive TFLOP/s | 940.2 [939.9, 941.2] | 1732.1 [1719.8, 1742.4] | 1952.3 [1944.5, 1960.6] | 2241.2 [2233.4, 2245.0] |
| opt TFLOP/s | 941.0 [940.7, 941.9] | 1868.3 [1867.8, 1869.5] | 2052.8 [2026.7, 2062.2] | 2241.1 [2233.5, 2244.8] |
| opt / naive - 1, % | 0.1 [0.1, 0.1] | 7.9 [7.2, 8.6] | 4.7 [4.2, 5.6] | -0.0 [-0.0, 0.0] |
| naive MHz | 1849.1 [1847.1, 1851.0] | 1806.2 [1797.2, 1817.8] | 1813.0 [1810.3, 1817.8] | 1849.0 [1836.5, 1852.2] |
| opt MHz | 1847.7 [1847.4, 1850.3] | 1636.0 [1614.6, 1650.0] | 1694.2 [1673.1, 1700.6] | 1849.3 [1836.5, 1852.2] |

## urand data, n = 148: median [min, max] over boards

| arm | I=128 | I=256 | I=320 | I=512 |
|---|---|---|---|---|
| naive TFLOP/s | 779.0 [771.3, 782.2] | 1147.8 [1142.4, 1157.1] | 1271.7 [1270.7, 1281.4] | 1493.7 [1483.9, 1499.7] |
| opt TFLOP/s | 793.9 [787.7, 805.3] | 1204.9 [1200.4, 1244.0] | 1308.4 [1303.5, 1342.0] | 1494.9 [1487.1, 1501.2] |
| opt / naive - 1, % | 2.1 [1.9, 3.0] | 5.5 [4.6, 7.5] | 2.9 [2.6, 4.7] | 0.1 [0.1, 0.2] |
| naive MHz | 1268.7 [1264.6, 1309.7] | 1209.0 [1198.4, 1216.0] | 1187.2 [1179.5, 1191.2] | 1238.6 [1232.7, 1251.1] |
| opt MHz | 1159.5 [1152.7, 1168.8] | 994.8 [991.0, 1031.0] | 1079.5 [1075.2, 1122.5] | 1241.8 [1234.0, 1256.2] |

## Checks: noload cycles per tile at I = 256 (k = 4); TFLOP/s at I = 768 (must be <= P)

| arm | noload cycles, I = 256 | TFLOP/s, I = 768 |
|---|---|---|
| naive | 648.8 [648.7, 649.0] | 2240.9 [2233.4, 2244.8] |
| opt | 511.9 [511.9, 512.1] | 2240.8 [2233.4, 2244.8] |

# Script output: python3 ridge.py arms (job 25045)

# ridge arms: sets ridge_arms + ridge_loop, boards 52, 61, 9D

## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)

| board | n | BW | P | ridge |
|---|---|---|---|---|
| 52 | 96 | 7.006 | 1455 | 208 |
| 52 | 148 | 7.360 | 2245 | 305 |
| 61 | 96 | 6.668 | 1456 | 218 |
| 61 | 148 | 7.357 | 2234 | 304 |
| 9D | 96 | 7.047 | 1451 | 206 |
| 9D | 148 | 7.364 | 2241 | 304 |

# n = 148 SMs

## TFLOP/s, zero data (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 940.2 [940.1, 941.2] | 1406.6 [1406.3, 1408.7] | 1732.2 [1718.8, 1739.1] | 1952.7 [1939.6, 1958.1] | 2130.8 [2122.8, 2146.8] | 2241.2 [2233.5, 2244.9] |
| K | 941.5 [941.1, 942.1] | 1412.2 [1411.9, 1413.8] | 1875.8 [1874.8, 1877.3] | 2052.8 [2024.9, 2062.8] | 2180.9 [2163.0, 2190.4] | 2241.2 [2233.5, 2244.9] |
| L | 941.2 [941.1, 941.9] | 1410.7 [1410.1, 1412.5] | 1813.1 [1794.4, 1817.0] | 2042.7 [2017.0, 2044.8] | 2177.2 [2160.4, 2186.0] | 2241.2 [2233.5, 2244.9] |
| C2 | 939.3 [939.0, 940.5] | 1402.2 [1402.2, 1406.4] | 1744.3 [1729.4, 1752.3] | 1966.5 [1953.7, 1975.3] | 2149.5 [2134.3, 2160.1] | 2241.3 [2233.5, 2244.9] |
| KL | 941.5 [941.2, 942.1] | 1412.2 [1411.8, 1414.0] | 1876.3 [1874.8, 1877.2] | 2052.9 [2025.0, 2064.8] | 2181.0 [2164.1, 2190.3] | 2241.2 [2233.5, 2245.0] |
| KC2 | 941.0 [940.8, 941.9] | 1411.0 [1410.6, 1413.1] | 1868.4 [1867.4, 1869.7] | 2052.9 [2024.9, 2063.6] | 2181.0 [2163.0, 2190.3] | 2241.2 [2233.5, 2244.9] |
| LC2 | 940.0 [939.8, 941.2] | 1406.6 [1405.6, 1408.9] | 1772.4 [1758.0, 1798.0] | 2028.1 [2012.2, 2037.6] | 2175.6 [2160.5, 2189.1] | 2241.3 [2233.5, 2245.0] |
| opt | 941.1 [940.7, 941.9] | 1410.8 [1410.5, 1413.3] | 1868.6 [1866.7, 1869.5] | 2052.8 [2024.9, 2064.2] | 2180.6 [2165.1, 2190.4] | 2241.1 [2233.5, 2244.9] |

## TFLOP/s, urand (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 779.5 [771.3, 782.4] | 988.7 [985.1, 994.2] | 1146.4 [1142.4, 1154.6] | 1269.2 [1268.9, 1281.9] | 1373.9 [1369.8, 1388.8] | 1489.5 [1482.7, 1498.4] |
| K | 800.1 [794.7, 807.8] | 1037.4 [1036.3, 1064.3] | 1203.2 [1202.5, 1240.3] | 1305.7 [1302.6, 1340.2] | 1384.9 [1379.1, 1405.2] | 1495.1 [1486.0, 1501.3] |
| L | 797.2 [792.5, 805.1] | 1014.7 [1013.5, 1037.2] | 1174.6 [1173.8, 1205.0] | 1302.4 [1299.5, 1336.0] | 1381.8 [1376.0, 1403.2] | 1488.7 [1481.8, 1499.1] |
| C2 | 781.3 [776.0, 783.1] | 995.7 [985.2, 998.7] | 1148.5 [1148.1, 1160.4] | 1276.6 [1275.1, 1287.8] | 1375.4 [1373.6, 1397.4] | 1490.6 [1482.9, 1500.4] |
| KL | 799.9 [793.7, 807.0] | 1036.9 [1035.2, 1067.1] | 1202.7 [1202.4, 1240.6] | 1305.4 [1303.3, 1342.0] | 1384.9 [1379.4, 1407.3] | 1493.9 [1485.4, 1499.3] |
| KC2 | 796.5 [791.2, 803.6] | 1031.9 [1030.7, 1060.9] | 1203.1 [1202.8, 1240.2] | 1306.5 [1303.7, 1340.3] | 1385.5 [1380.2, 1407.3] | 1492.9 [1486.7, 1499.7] |
| LC2 | 791.7 [788.5, 799.9] | 1007.5 [1005.0, 1019.6] | 1162.5 [1162.3, 1182.9] | 1289.6 [1288.7, 1318.7] | 1383.3 [1379.1, 1404.1] | 1489.6 [1481.6, 1498.5] |
| opt | 799.1 [791.6, 804.7] | 1034.8 [1033.4, 1060.2] | 1203.9 [1203.3, 1241.0] | 1307.1 [1304.7, 1343.2] | 1387.1 [1381.0, 1405.9] | 1494.0 [1485.6, 1503.4] |

## Rate vs naive, zero data, % (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| K | 0.1 [0.1, 0.1] | 0.4 [0.4, 0.4] | 8.3 [7.8, 9.2] | 4.8 [4.4, 5.6] | 2.0 [1.9, 2.4] | -0.0 [-0.0, -0.0] |
| L | 0.1 [0.1, 0.1] | 0.3 [0.3, 0.3] | 4.5 [4.4, 4.7] | 4.4 [4.0, 4.6] | 1.8 [1.8, 2.2] | 0.0 [-0.0, 0.0] |
| C2 | -0.1 [-0.1, -0.1] | -0.3 [-0.3, -0.2] | 0.7 [0.6, 0.8] | 0.7 [0.7, 0.9] | 0.6 [0.5, 0.9] | 0.0 [-0.0, 0.0] |
| KL | 0.1 [0.1, 0.1] | 0.4 [0.4, 0.4] | 8.3 [7.8, 9.2] | 4.8 [4.4, 5.7] | 2.0 [1.9, 2.4] | 0.0 [-0.0, 0.0] |
| KC2 | 0.1 [0.1, 0.1] | 0.3 [0.3, 0.3] | 7.9 [7.4, 8.6] | 4.8 [4.4, 5.7] | 2.0 [1.9, 2.4] | -0.0 [-0.0, 0.0] |
| LC2 | -0.0 [-0.0, 0.0] | 0.0 [-0.1, 0.0] | 2.3 [1.9, 3.8] | 3.9 [3.7, 4.1] | 2.0 [1.8, 2.1] | 0.0 [-0.0, 0.0] |
| opt | 0.1 [0.1, 0.1] | 0.3 [0.3, 0.3] | 7.9 [7.4, 8.6] | 4.8 [4.4, 5.7] | 2.0 [2.0, 2.3] | -0.0 [-0.0, -0.0] |

## Rate vs naive, urand, % (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| K | 3.0 [2.3, 3.6] | 5.2 [4.9, 7.1] | 5.3 [5.0, 7.4] | 2.9 [2.7, 4.6] | 1.1 [0.4, 1.2] | 0.2 [0.2, 0.4] |
| L | 2.7 [1.9, 3.3] | 3.0 [2.5, 4.3] | 2.8 [2.4, 4.4] | 2.6 [2.4, 4.2] | 0.9 [0.2, 1.0] | -0.1 [-0.1, 0.0] |
| C2 | 0.5 [-0.1, 0.6] | 0.5 [0.0, 0.7] | 0.5 [0.1, 0.5] | 0.5 [0.5, 0.6] | 0.3 [0.1, 0.6] | 0.1 [0.0, 0.1] |
| KL | 2.9 [2.2, 3.5] | 5.1 [4.9, 7.3] | 5.3 [4.9, 7.4] | 2.9 [2.7, 4.7] | 1.1 [0.4, 1.3] | 0.2 [0.1, 0.3] |
| KC2 | 2.6 [1.8, 3.1] | 4.6 [4.4, 6.7] | 5.3 [4.9, 7.4] | 2.9 [2.7, 4.6] | 1.1 [0.5, 1.3] | 0.2 [0.1, 0.3] |
| LC2 | 2.2 [1.2, 2.6] | 2.0 [1.9, 2.5] | 1.8 [1.4, 2.5] | 1.6 [1.6, 2.9] | 1.0 [0.4, 1.1] | 0.0 [-0.1, 0.0] |
| opt | 2.6 [2.1, 3.2] | 4.9 [4.7, 6.6] | 5.4 [5.0, 7.5] | 3.0 [2.8, 4.8] | 1.2 [0.5, 1.3] | 0.3 [0.2, 0.3] |

## Rate vs opt, urand, % (leave-one-out: KL = opt - C2, KC2 = opt - L, LC2 = opt - K) (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | -2.6 [-3.1, -2.1] | -4.7 [-6.2, -4.5] | -5.1 [-7.0, -4.7] | -2.9 [-4.6, -2.7] | -1.2 [-1.2, -0.5] | -0.3 [-0.3, -0.2] |
| K | 0.4 [0.1, 0.4] | 0.3 [0.2, 0.4] | -0.1 [-0.1, -0.0] | -0.2 [-0.2, -0.1] | -0.1 [-0.2, -0.0] | 0.0 [-0.1, 0.1] |
| L | 0.1 [-0.2, 0.1] | -2.1 [-2.2, -1.8] | -2.5 [-2.9, -2.4] | -0.4 [-0.5, -0.4] | -0.4 [-0.4, -0.2] | -0.3 [-0.4, -0.3] |
| C2 | -2.2 [-2.7, -2.0] | -4.7 [-5.8, -3.8] | -4.6 [-6.5, -4.6] | -2.4 [-4.1, -2.2] | -0.6 [-1.0, -0.4] | -0.2 [-0.2, -0.2] |
| KL | 0.3 [0.1, 0.3] | 0.2 [0.2, 0.6] | -0.1 [-0.1, -0.0] | -0.1 [-0.1, -0.1] | -0.1 [-0.2, 0.1] | -0.0 [-0.3, -0.0] |
| KC2 | -0.1 [-0.3, -0.1] | -0.3 [-0.3, 0.1] | -0.1 [-0.1, -0.0] | -0.1 [-0.2, -0.0] | -0.1 [-0.1, 0.1] | -0.1 [-0.2, 0.1] |
| LC2 | -0.6 [-0.9, -0.4] | -2.7 [-3.8, -2.6] | -3.4 [-4.7, -3.4] | -1.3 [-1.8, -1.2] | -0.1 [-0.3, -0.1] | -0.3 [-0.3, -0.3] |
| opt | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

## Cap loss % = 1 - urand / zero (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 17.1 [16.8, 18.1] | 29.7 [29.3, 30.1] | 33.5 [33.3, 34.1] | 34.6 [34.4, 35.2] | 35.5 [34.8, 36.0] | 33.7 [32.9, 33.8] |
| K | 15.0 [14.2, 15.6] | 26.5 [24.6, 26.7] | 35.8 [33.9, 35.9] | 35.5 [35.0, 36.5] | 36.0 [35.6, 37.0] | 33.4 [32.8, 33.7] |
| L | 15.3 [14.5, 15.9] | 28.2 [26.4, 28.2] | 34.5 [33.5, 35.4] | 35.4 [34.6, 36.4] | 36.0 [35.5, 37.1] | 33.7 [32.9, 33.9] |
| C2 | 16.8 [16.6, 17.5] | 29.0 [28.8, 29.9] | 33.6 [33.5, 34.5] | 34.7 [34.5, 35.4] | 35.6 [35.0, 36.3] | 33.6 [32.8, 33.8] |
| KL | 15.0 [14.3, 15.7] | 26.6 [24.4, 26.8] | 35.9 [33.9, 35.9] | 35.5 [35.0, 36.5] | 36.0 [35.5, 37.0] | 33.5 [32.9, 33.7] |
| KC2 | 15.4 [14.6, 16.0] | 26.9 [24.8, 27.1] | 35.6 [33.7, 35.6] | 35.5 [35.1, 36.5] | 35.9 [35.5, 37.0] | 33.5 [32.9, 33.7] |
| LC2 | 15.8 [14.9, 16.2] | 28.3 [27.5, 28.7] | 34.2 [33.9, 34.4] | 35.9 [35.0, 36.8] | 36.0 [35.5, 37.0] | 33.6 [32.9, 33.9] |
| opt | 15.1 [14.5, 16.0] | 26.6 [24.8, 26.9] | 35.5 [33.6, 35.6] | 35.4 [34.9, 36.4] | 35.9 [35.5, 37.0] | 33.4 [32.7, 33.7] |

## Share of the uncapped roofline min(I BW, P), zero data, % (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 99.8 [99.8, 99.8] | 99.6 [99.5, 99.6] | 92.0 [91.2, 92.3] | 87.2 [86.6, 87.4] | 95.4 [94.7, 95.6] | 100.0 [100.0, 100.0] |
| K | 99.9 [99.9, 99.9] | 99.9 [99.9, 100.0] | 99.6 [99.5, 99.6] | 91.5 [90.4, 92.3] | 97.6 [96.5, 97.6] | 100.0 [100.0, 100.0] |
| L | 99.9 [99.9, 99.9] | 99.8 [99.8, 99.9] | 96.3 [95.2, 96.4] | 91.1 [90.0, 91.4] | 97.4 [96.4, 97.4] | 100.0 [100.0, 100.0] |
| C2 | 99.7 [99.7, 99.8] | 99.3 [99.2, 99.5] | 92.6 [91.7, 93.0] | 88.0 [87.2, 88.0] | 96.2 [95.2, 96.2] | 100.0 [100.0, 100.0] |
| KL | 99.9 [99.9, 99.9] | 99.9 [99.9, 100.0] | 99.6 [99.5, 99.6] | 91.5 [90.4, 92.4] | 97.6 [96.6, 97.6] | 100.0 [100.0, 100.0] |
| KC2 | 99.9 [99.9, 99.9] | 99.9 [99.9, 99.9] | 99.2 [99.0, 99.3] | 91.5 [90.4, 92.4] | 97.6 [96.5, 97.6] | 100.0 [100.0, 100.0] |
| LC2 | 99.8 [99.8, 99.8] | 99.6 [99.5, 99.6] | 94.1 [93.3, 95.5] | 90.8 [89.8, 90.8] | 97.4 [96.4, 97.5] | 100.0 [100.0, 100.0] |
| opt | 99.9 [99.9, 99.9] | 99.8 [99.8, 100.0] | 99.2 [99.0, 99.3] | 91.5 [90.4, 92.4] | 97.6 [96.6, 97.6] | 100.0 [100.0, 100.0] |

## Share of the uncapped roofline min(I BW, P), urand, % (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 82.8 [81.8, 83.1] | 70.0 [69.7, 70.4] | 60.8 [60.6, 61.3] | 56.6 [56.5, 57.4] | 61.2 [61.1, 62.2] | 66.4 [66.2, 67.1] |
| K | 84.9 [84.3, 85.8] | 73.4 [73.3, 75.3] | 63.9 [63.8, 65.9] | 58.3 [58.0, 60.0] | 61.8 [61.4, 62.9] | 66.6 [66.3, 67.2] |
| L | 84.6 [84.1, 85.5] | 71.8 [71.7, 73.4] | 62.3 [62.3, 64.0] | 58.1 [57.9, 59.8] | 61.7 [61.3, 62.8] | 66.3 [66.1, 67.1] |
| C2 | 82.9 [82.3, 83.2] | 70.5 [69.7, 70.7] | 60.9 [60.9, 61.6] | 56.9 [56.9, 57.6] | 61.3 [61.3, 62.5] | 66.4 [66.2, 67.1] |
| KL | 84.9 [84.2, 85.7] | 73.4 [73.2, 75.5] | 63.8 [63.8, 65.9] | 58.3 [58.1, 60.1] | 61.8 [61.5, 63.0] | 66.6 [66.3, 67.1] |
| KC2 | 84.5 [83.9, 85.3] | 73.0 [72.9, 75.1] | 63.8 [63.8, 65.8] | 58.3 [58.1, 60.0] | 61.8 [61.5, 63.0] | 66.5 [66.3, 67.1] |
| LC2 | 84.0 [83.6, 84.9] | 71.3 [71.1, 72.2] | 61.7 [61.7, 62.8] | 57.5 [57.4, 59.0] | 61.7 [61.4, 62.8] | 66.4 [66.1, 67.1] |
| opt | 84.8 [84.0, 85.4] | 73.2 [73.1, 75.1] | 63.9 [63.9, 65.9] | 58.3 [58.1, 60.1] | 61.9 [61.5, 62.9] | 66.6 [66.3, 67.3] |

## Share of the roofline at the row clock min(I BW, n 8192 f), urand, % (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 82.8 [81.8, 83.1] | 70.0 [69.7, 70.4] | 78.9 [77.5, 79.0] | 88.9 [88.2, 89.0] | 96.9 [96.8, 97.0] | 99.8 [97.9, 99.9] |
| K | 84.9 [84.3, 85.8] | 85.3 [85.3, 85.4] | 99.9 [99.6, 100.0] | 100.0 [98.8, 100.0] | 100.0 [99.7, 100.0] | 99.7 [97.7, 100.0] |
| L | 84.6 [84.1, 85.5] | 77.0 [76.9, 77.0] | 89.6 [89.5, 89.7] | 99.6 [98.3, 99.6] | 100.0 [99.8, 100.1] | 99.8 [97.9, 99.9] |
| C2 | 82.9 [82.3, 83.2] | 70.5 [69.7, 70.7] | 80.0 [79.1, 80.2] | 90.0 [89.8, 90.0] | 98.0 [97.5, 98.1] | 99.7 [97.9, 99.9] |
| KL | 84.9 [84.2, 85.7] | 85.3 [85.2, 85.6] | 99.9 [99.5, 99.9] | 100.0 [99.3, 100.0] | 100.0 [99.8, 100.0] | 99.7 [97.8, 100.0] |
| KC2 | 84.5 [83.9, 85.3] | 84.0 [83.8, 84.2] | 99.9 [99.7, 100.0] | 100.0 [98.8, 100.0] | 100.0 [99.8, 100.0] | 99.8 [97.7, 99.9] |
| LC2 | 84.0 [83.6, 84.9] | 72.5 [72.2, 72.7] | 84.9 [84.9, 85.1] | 94.7 [94.6, 94.8] | 100.0 [99.7, 100.0] | 99.8 [97.9, 100.0] |
| opt | 84.8 [84.0, 85.4] | 84.0 [83.9, 84.2] | 99.9 [99.6, 100.0] | 100.0 [99.0, 100.0] | 99.9 [99.8, 100.0] | 99.7 [97.7, 99.9] |

## SM cycles per 16 KB tile, zero data (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 609.0 [605.0, 610.4] | 606.9 [599.7, 611.6] | 647.8 [647.3, 649.3] | 720.7 [719.2, 720.9] | 792.4 [791.8, 795.2] | 1024.3 [1020.9, 1024.3] |
| K | 608.5 [604.6, 610.0] | 604.7 [600.4, 609.1] | 536.4 [529.9, 542.4] | 640.4 [640.3, 640.7] | 771.4 [769.6, 771.7] | 1024.3 [1020.8, 1024.3] |
| L | 608.6 [604.5, 609.9] | 605.3 [597.2, 609.6] | 571.4 [571.3, 572.1] | 642.9 [641.1, 643.2] | 769.5 [768.7, 772.6] | 1024.4 [1020.9, 1024.5] |
| C2 | 609.5 [605.8, 611.1] | 608.6 [600.1, 614.2] | 642.3 [641.1, 643.1] | 712.3 [711.6, 712.6] | 782.9 [782.4, 785.0] | 1024.3 [1020.9, 1024.3] |
| KL | 608.6 [604.5, 610.0] | 604.7 [596.9, 609.1] | 537.1 [529.9, 542.3] | 640.3 [639.8, 640.7] | 771.2 [768.6, 771.4] | 1024.4 [1020.8, 1024.4] |
| KC2 | 608.8 [604.8, 610.3] | 605.2 [597.8, 610.1] | 542.2 [535.3, 548.2] | 640.3 [640.2, 640.7] | 771.5 [769.9, 771.7] | 1024.4 [1020.9, 1024.4] |
| LC2 | 609.1 [605.2, 610.6] | 606.8 [598.9, 612.1] | 603.6 [603.5, 606.1] | 675.9 [674.1, 676.3] | 770.9 [768.5, 772.5] | 1024.3 [1020.8, 1024.4] |
| opt | 608.7 [606.5, 610.3] | 605.2 [597.2, 610.2] | 543.0 [534.4, 548.2] | 640.4 [640.1, 640.7] | 770.9 [769.6, 771.4] | 1024.4 [1020.8, 1024.4] |

## SM cycles per 16 KB tile, urand (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 504.7 [503.7, 525.0] | 576.6 [576.5, 588.2] | 649.1 [648.3, 661.0] | 720.3 [718.9, 725.7] | 792.4 [792.1, 793.0] | 1026.2 [1024.5, 1046.5] |
| K | 444.7 [444.0, 445.4] | 450.1 [449.9, 450.3] | 512.5 [512.2, 514.3] | 640.1 [640.0, 647.5] | 768.2 [768.1, 770.3] | 1027.2 [1024.2, 1047.8] |
| L | 446.0 [445.4, 447.3] | 498.8 [498.6, 499.1] | 571.4 [571.0, 572.0] | 642.7 [642.5, 651.1] | 768.1 [767.4, 769.6] | 1025.9 [1024.6, 1046.2] |
| C2 | 495.3 [494.4, 512.9] | 567.5 [566.6, 578.7] | 640.0 [638.7, 647.5] | 711.5 [711.2, 712.7] | 784.0 [782.9, 787.8] | 1027.2 [1024.6, 1046.3] |
| KL | 445.4 [444.6, 446.2] | 450.0 [448.5, 450.7] | 512.5 [512.3, 514.4] | 640.2 [640.0, 644.7] | 768.4 [768.1, 769.3] | 1026.6 [1024.5, 1047.3] |
| KC2 | 451.5 [451.5, 454.2] | 457.2 [456.0, 458.2] | 512.5 [512.2, 513.5] | 640.2 [640.0, 647.7] | 768.3 [768.1, 769.2] | 1026.0 [1024.6, 1048.3] |
| LC2 | 456.5 [456.1, 458.1] | 529.9 [528.4, 531.9] | 602.8 [601.8, 603.1] | 676.0 [675.0, 676.5] | 768.1 [767.9, 770.0] | 1026.3 [1024.4, 1046.2] |
| opt | 450.5 [450.3, 454.5] | 457.0 [456.3, 457.9] | 512.5 [512.2, 514.1] | 640.2 [640.0, 646.7] | 768.9 [768.1, 769.9] | 1027.0 [1024.6, 1047.6] |

## Probe clock MHz, zero data (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 1846.8 [1832.5, 1849.1] | 1833.2 [1814.5, 1847.8] | 1806.2 [1797.8, 1815.0] | 1813.7 [1802.1, 1815.0] | 1813.3 [1812.9, 1825.6] | 1849.1 [1836.5, 1852.2] |
| K | 1847.2 [1833.2, 1850.4] | 1833.8 [1823.3, 1847.6] | 1620.9 [1602.5, 1638.2] | 1694.1 [1672.0, 1702.2] | 1802.7 [1792.5, 1814.6] | 1849.0 [1836.4, 1852.2] |
| L | 1847.0 [1833.0, 1849.5] | 1833.2 [1812.0, 1847.2] | 1670.9 [1651.4, 1672.5] | 1687.7 [1672.0, 1694.2] | 1797.3 [1792.5, 1806.6] | 1849.4 [1836.6, 1852.2] |
| C2 | 1846.9 [1832.7, 1849.3] | 1833.1 [1813.0, 1849.8] | 1801.5 [1791.8, 1813.2] | 1803.3 [1793.3, 1814.0] | 1807.4 [1799.5, 1815.0] | 1849.2 [1836.7, 1852.2] |
| KL | 1847.2 [1833.2, 1850.3] | 1833.7 [1812.9, 1847.6] | 1623.4 [1602.4, 1637.8] | 1694.0 [1672.0, 1702.5] | 1800.4 [1792.5, 1814.7] | 1849.3 [1836.5, 1852.3] |
| KC2 | 1847.3 [1833.2, 1850.2] | 1833.5 [1814.5, 1849.1] | 1633.2 [1610.4, 1650.0] | 1694.1 [1672.1, 1702.5] | 1803.2 [1792.5, 1814.7] | 1849.3 [1836.7, 1852.2] |
| LC2 | 1847.0 [1832.7, 1849.3] | 1833.2 [1812.5, 1848.0] | 1730.5 [1709.5, 1747.9] | 1761.8 [1752.8, 1775.8] | 1795.7 [1792.5, 1812.4] | 1849.3 [1836.5, 1852.3] |
| opt | 1847.2 [1838.1, 1850.3] | 1833.5 [1813.0, 1849.1] | 1635.5 [1607.1, 1650.0] | 1694.1 [1672.0, 1702.9] | 1802.3 [1792.5, 1814.7] | 1849.2 [1836.3, 1852.2] |

## Probe clock MHz, urand (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 1269.8 [1267.4, 1304.6] | 1231.3 [1224.3, 1244.6] | 1207.2 [1197.2, 1216.5] | 1187.0 [1177.9, 1187.7] | 1170.2 [1165.2, 1181.8] | 1238.6 [1229.2, 1249.8] |
| K | 1146.3 [1140.3, 1155.5] | 1002.5 [1002.5, 1029.0] | 992.9 [992.7, 1027.6] | 1077.2 [1074.4, 1118.3] | 1142.6 [1137.7, 1162.5] | 1242.1 [1233.3, 1254.1] |
| L | 1145.5 [1142.1, 1155.3] | 1087.7 [1086.0, 1110.8] | 1081.2 [1079.7, 1110.3] | 1078.7 [1076.0, 1120.9] | 1138.9 [1135.0, 1159.8] | 1238.8 [1228.6, 1248.7] |
| C2 | 1247.5 [1246.7, 1282.3] | 1215.5 [1213.7, 1224.8] | 1193.9 [1183.7, 1198.0] | 1170.5 [1168.7, 1182.8] | 1162.0 [1158.1, 1174.9] | 1241.4 [1230.2, 1249.7] |
| KL | 1147.8 [1141.1, 1156.0] | 1002.3 [1002.1, 1028.0] | 993.0 [992.2, 1028.0] | 1077.0 [1075.0, 1114.9] | 1142.8 [1137.8, 1162.7] | 1239.8 [1232.8, 1253.0] |
| KC2 | 1158.7 [1157.8, 1169.0] | 1014.4 [1013.3, 1039.2] | 993.2 [992.5, 1026.0] | 1077.9 [1075.3, 1118.8] | 1143.2 [1138.6, 1162.5] | 1239.3 [1232.1, 1255.3] |
| LC2 | 1164.5 [1163.8, 1175.3] | 1148.2 [1146.6, 1157.0] | 1129.5 [1128.7, 1146.8] | 1124.3 [1122.7, 1147.1] | 1140.7 [1137.7, 1161.1] | 1238.7 [1229.1, 1248.5] |
| opt | 1159.8 [1159.2, 1167.3] | 1016.4 [1015.8, 1039.1] | 993.9 [993.0, 1027.9] | 1078.4 [1076.2, 1119.4] | 1145.4 [1139.2, 1162.5] | 1243.6 [1233.0, 1253.6] |

## Power W, zero data (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 905.4 [900.1, 916.1] | 984.2 [982.9, 1009.1] | 1010.5 [983.4, 1011.9] | 1011.2 [1007.2, 1012.1] | 986.9 [981.7, 1009.7] | 946.0 [942.2, 953.1] |
| K | 920.3 [912.9, 928.7] | 982.5 [980.2, 984.7] | 982.1 [981.0, 982.6] | 987.2 [982.7, 1008.3] | 1007.5 [986.1, 1008.2] | 965.0 [964.9, 976.0] |
| L | 939.1 [910.4, 954.4] | 1006.1 [1003.4, 1010.4] | 1010.5 [1008.2, 1031.5] | 983.4 [983.4, 1007.0] | 985.3 [984.2, 1009.0] | 945.5 [942.4, 957.3] |
| C2 | 925.0 [904.8, 935.4] | 982.7 [980.4, 1006.3] | 986.2 [985.1, 1008.1] | 984.0 [983.9, 1035.2] | 1011.7 [985.9, 1037.2] | 969.2 [966.8, 981.7] |
| KL | 911.2 [903.2, 924.8] | 981.6 [980.7, 1008.7] | 982.7 [981.8, 984.1] | 1007.3 [1006.4, 1010.9] | 1010.2 [983.6, 1010.4] | 952.2 [938.3, 965.1] |
| KC2 | 900.8 [900.7, 913.3] | 1005.6 [985.4, 1011.4] | 986.0 [979.0, 1011.2] | 983.7 [980.5, 986.7] | 1006.7 [982.2, 1007.1] | 977.5 [937.0, 986.5] |
| LC2 | 924.9 [906.6, 935.4] | 1008.2 [984.2, 1010.5] | 987.2 [983.2, 1009.5] | 1011.7 [983.1, 1038.0] | 984.2 [984.1, 1010.1] | 946.8 [944.9, 981.2] |
| opt | 911.5 [905.1, 924.2] | 986.7 [982.5, 1006.4] | 1008.6 [1005.8, 1009.7] | 984.4 [981.4, 1008.9] | 982.8 [980.9, 1009.1] | 951.3 [938.7, 964.2] |

## Power W, urand (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 982.6 [981.7, 1011.5] | 981.9 [980.1, 1005.5] | 985.0 [977.3, 1007.9] | 1007.4 [1000.5, 1012.7] | 985.7 [984.3, 1008.0] | 985.8 [980.6, 1009.3] |
| K | 1006.4 [979.6, 1013.4] | 982.8 [979.0, 990.2] | 988.3 [981.3, 1008.8] | 988.1 [983.6, 1032.2] | 1008.9 [979.5, 1012.4] | 1009.1 [975.4, 1011.3] |
| L | 1009.9 [985.8, 1010.0] | 1011.0 [999.0, 1011.6] | 1008.8 [1008.7, 1009.9] | 988.5 [982.8, 1011.0] | 983.0 [982.1, 1010.0] | 984.4 [983.4, 988.0] |
| C2 | 982.1 [982.0, 1006.4] | 982.9 [977.2, 1004.9] | 987.9 [981.5, 1009.6] | 987.8 [979.8, 1036.5] | 986.3 [981.9, 1001.4] | 1009.4 [1003.9, 1016.9] |
| KL | 981.5 [979.1, 1010.6] | 980.6 [979.0, 1008.4] | 981.5 [979.8, 982.7] | 1012.8 [1012.2, 1032.4] | 990.6 [986.5, 1012.0] | 983.3 [977.5, 984.1] |
| KC2 | 983.0 [980.0, 1008.8] | 1005.2 [985.2, 1006.2] | 1005.4 [980.8, 1012.7] | 985.8 [981.7, 986.6] | 1008.2 [982.0, 1013.2] | 985.5 [981.1, 1035.7] |
| LC2 | 1007.4 [981.3, 1008.2] | 982.1 [979.5, 982.5] | 990.7 [985.1, 1006.2] | 1012.0 [982.4, 1029.0] | 988.0 [982.6, 1007.2] | 984.9 [982.4, 1009.0] |
| opt | 981.4 [978.5, 1009.1] | 984.8 [982.8, 1007.0] | 1010.8 [1008.4, 1010.9] | 992.6 [979.0, 1009.8] | 989.8 [983.8, 1012.6] | 986.7 [981.2, 1008.5] |

## share4, zero data (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 0.0 [0.0, 0.0] | 0.4 [0.4, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |
| K | 0.0 [0.0, 0.0] | 0.4 [0.4, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |
| L | 0.0 [0.0, 0.0] | 1.0 [0.9, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |
| C2 | 0.0 [0.0, 0.0] | 0.0 [0.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |
| KL | 0.0 [0.0, 0.0] | 0.5 [0.3, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |
| KC2 | 0.0 [0.0, 0.0] | 0.4 [0.2, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |
| LC2 | 0.0 [0.0, 0.0] | 0.7 [0.4, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |
| opt | 0.0 [0.0, 0.0] | 0.3 [0.2, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] |

## share4, urand (n = 148): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 |
|---|---|---|---|---|---|---|
| naive | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| K | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| L | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| C2 | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| KL | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| KC2 | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| LC2 | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| opt | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |

# n = 96 SMs

## TFLOP/s, zero data (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 738.3 [737.5, 738.7] | 968.1 [965.7, 969.2] | 1147.3 [1144.5, 1148.6] | 1290.3 [1282.4, 1291.8] | 1408.1 [1399.3, 1410.1] |
| opt | 846.8 [839.3, 847.0] | 1261.9 [1251.6, 1262.1] | 1452.8 [1443.5, 1455.1] | 1452.9 [1443.7, 1455.1] | 1452.9 [1449.2, 1455.1] |

## TFLOP/s, urand (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 644.2 [643.4, 649.7] | 822.6 [822.5, 831.0] | 959.7 [959.4, 971.0] | 1063.6 [1061.9, 1074.0] | 1150.2 [1144.8, 1162.3] |
| opt | 688.6 [687.1, 695.3] | 937.2 [930.6, 952.9] | 1081.7 [1080.2, 1097.5] | 1136.4 [1131.1, 1143.9] | 1170.7 [1165.9, 1180.6] |

## Rate vs naive, zero data, % (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| opt | 14.7 [13.6, 14.8] | 30.2 [29.6, 30.4] | 26.6 [26.1, 26.7] | 12.6 [12.6, 12.6] | 3.2 [3.2, 3.6] |

## Rate vs naive, urand, % (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| opt | 6.9 [6.8, 7.0] | 13.9 [13.1, 14.7] | 12.7 [12.6, 13.0] | 6.5 [6.5, 6.8] | 1.8 [1.6, 1.8] |

## Rate vs opt, urand, % (leave-one-out: KL = opt - C2, KC2 = opt - L, LC2 = opt - K) (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | -6.4 [-6.6, -6.4] | -12.2 [-12.8, -11.6] | -11.3 [-11.5, -11.2] | -6.1 [-6.4, -6.1] | -1.8 [-1.8, -1.6] |
| opt | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

## Cap loss % = 1 - urand / zero (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 12.7 [12.0, 12.9] | 14.8 [14.3, 15.0] | 16.2 [15.5, 16.4] | 17.1 [16.9, 17.7] | 17.8 [17.6, 18.7] |
| opt | 18.1 [17.9, 18.7] | 25.6 [24.5, 25.7] | 25.1 [24.6, 25.6] | 21.4 [21.3, 22.1] | 19.2 [18.9, 19.8] |

## Share of the uncapped roofline min(I BW, P), zero data, % (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 82.3 [81.8, 86.5] | 72.1 [71.5, 75.4] | 78.9 [78.6, 79.0] | 88.8 [88.1, 88.9] | 96.9 [96.1, 97.0] |
| opt | 94.4 [93.9, 98.3] | 93.8 [93.3, 97.8] | 100.0 [99.1, 100.1] | 100.0 [99.1, 100.1] | 100.0 [99.5, 100.1] |

## Share of the uncapped roofline min(I BW, P), urand, % (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 72.4 [71.4, 75.4] | 61.8 [60.8, 64.2] | 66.1 [65.9, 66.7] | 73.2 [73.0, 73.8] | 79.0 [78.9, 79.9] |
| opt | 77.5 [76.3, 80.5] | 70.8 [69.3, 72.7] | 74.4 [74.3, 75.4] | 78.0 [77.9, 78.6] | 80.4 [80.3, 81.1] |

## Share of the roofline at the row clock min(I BW, n 8192 f), urand, % (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 72.4 [71.4, 75.4] | 66.6 [66.5, 66.7] | 78.9 [78.1, 78.9] | 88.7 [88.1, 88.9] | 96.7 [95.7, 96.7] |
| opt | 77.5 [76.3, 80.5] | 85.6 [85.6, 85.9] | 99.7 [99.6, 99.8] | 99.9 [99.1, 100.0] | 99.7 [99.3, 100.1] |

## SM cycles per 16 KB tile, zero data (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 504.2 [504.1, 504.5] | 576.1 [575.8, 576.7] | 648.2 [647.9, 648.7] | 720.3 [719.7, 721.0] | 792.1 [791.6, 793.2] |
| opt | 439.9 [439.1, 440.8] | 442.4 [441.9, 442.9] | 511.9 [511.4, 512.5] | 639.8 [639.5, 640.6] | 767.8 [767.7, 768.8] |

## SM cycles per 16 KB tile, urand (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 503.9 [503.9, 504.1] | 576.5 [576.0, 577.5] | 648.9 [648.6, 655.6] | 721.5 [720.2, 726.5] | 794.2 [794.2, 802.5] |
| opt | 442.5 [441.8, 443.7] | 448.7 [447.2, 448.7] | 513.4 [513.0, 513.9] | 640.4 [639.8, 645.9] | 770.0 [767.0, 773.5] |

## Probe clock MHz, zero data (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 1849.7 [1846.8, 1850.2] | 1846.9 [1841.5, 1850.8] | 1846.8 [1841.5, 1850.6] | 1846.5 [1833.7, 1850.5] | 1846.8 [1834.0, 1851.9] |
| opt | 1846.8 [1837.7, 1850.7] | 1846.8 [1833.4, 1850.8] | 1846.8 [1833.3, 1852.0] | 1846.8 [1834.2, 1852.0] | 1846.7 [1842.2, 1852.2] |

## Probe clock MHz, urand (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 1612.2 [1611.1, 1626.2] | 1573.0 [1570.0, 1585.2] | 1546.7 [1545.5, 1581.0] | 1524.7 [1519.6, 1550.2] | 1512.5 [1505.3, 1544.4] |
| opt | 1511.2 [1510.3, 1532.5] | 1392.5 [1378.0, 1415.7] | 1378.1 [1377.2, 1400.8] | 1444.5 [1439.2, 1468.0] | 1492.5 [1480.5, 1512.1] |

## Power W, zero data (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 779.4 [752.4, 798.6] | 767.5 [755.1, 777.7] | 766.4 [747.7, 770.6] | 746.6 [739.1, 758.7] | 739.1 [736.9, 743.2] |
| opt | 826.6 [821.3, 852.9] | 900.6 [891.0, 914.5] | 888.2 [870.1, 903.2] | 820.4 [796.8, 828.5] | 771.4 [767.3, 778.2] |

## Power W, urand (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 1013.6 [983.7, 1034.9] | 1005.4 [980.5, 1014.5] | 988.1 [979.1, 1041.8] | 983.6 [981.5, 991.1] | 988.6 [983.4, 993.6] |
| opt | 983.6 [980.8, 1015.5] | 984.2 [983.4, 1008.7] | 1004.1 [980.9, 1019.1] | 991.4 [985.0, 1009.5] | 1006.1 [989.4, 1007.2] |

## share4, zero data (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| opt | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

## share4, urand (n = 96): median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 |
|---|---|---|---|---|---|
| naive | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| opt | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |

## Loop alone (noload, zero data, n = 148): cycles per tile = 128 k P / A; fit L + c k (least squares over the k with cycles > 1.02 x 128 k, the loop-bound k; - = fewer than 2 such k)

| arm | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=8 | L | c | fit k |
|---|---|---|---|---|---|---|---|---|---|---|
| naive | 433.3 [431.1, 434.1] | 505.5 [503.0, 505.5] | 576.7 [574.0, 577.0] | 648.8 [645.8, 648.9] | 720.1 [716.8, 720.4] | 792.0 [788.4, 792.5] | 1023.8 [1018.9, 1024.2] | 361.7 [359.8, 362.3] | 71.6 [71.4, 71.8] | 1-6 |
| K | 265.2 [263.9, 265.2] | 267.0 [265.8, 267.1] | 384.0 [382.1, 384.1] | 511.9 [509.5, 512.1] | 639.8 [636.8, 640.2] | 767.9 [764.2, 768.2] | 1023.9 [1018.9, 1024.3] | 263.3 [262.1, 263.5] | 1.8 [1.8, 1.9] | 1-2 |
| L | 355.3 [353.5, 356.0] | 427.1 [424.9, 427.1] | 499.4 [497.0, 499.6] | 571.0 [568.4, 571.3] | 642.6 [639.5, 642.8] | 767.8 [764.2, 768.2] | 1023.9 [1018.9, 1024.2] | 283.1 [281.8, 284.1] | 71.7 [71.7, 72.1] | 1-4 |
| C2 | 424.4 [422.2, 425.0] | 496.7 [494.2, 497.2] | 568.2 [565.5, 568.5] | 640.2 [637.3, 640.3] | 711.8 [708.5, 712.1] | 783.6 [779.9, 783.9] | 1023.9 [1019.0, 1024.3] | 352.8 [350.9, 353.5] | 71.7 [71.6, 71.9] | 1-5 / 1-6 |
| KL | 235.0 [233.8, 235.3] | 256.0 [254.7, 256.1] | 384.0 [382.1, 384.1] | 511.9 [509.5, 512.1] | 639.9 [636.8, 640.1] | 767.9 [764.2, 768.2] | 1023.9 [1018.9, 1024.2] | - | - | - |
| KC2 | 271.2 [269.9, 271.7] | 287.8 [286.5, 287.9] | 384.0 [382.1, 384.1] | 511.9 [509.5, 512.1] | 639.9 [636.8, 640.1] | 767.9 [764.2, 768.2] | 1023.8 [1018.9, 1024.2] | 254.6 [253.4, 255.7] | 16.5 [16.1, 16.7] | 1-2 |
| LC2 | 384.4 [382.4, 384.9] | 457.3 [455.0, 457.5] | 530.0 [527.5, 530.1] | 603.1 [600.3, 603.4] | 675.9 [672.7, 676.2] | 768.0 [764.2, 768.2] | 1023.8 [1018.9, 1024.2] | 311.4 [309.8, 312.1] | 72.7 [72.6, 73.0] | 1-5 |
| opt | 244.0 [242.8, 244.5] | 256.0 [254.7, 256.1] | 383.9 [382.1, 384.1] | 511.9 [509.5, 512.1] | 639.9 [636.8, 640.1] | 767.9 [764.2, 768.1] | 1023.8 [1018.9, 1024.2] | - | - | - |

# Script output: python3 ridge.py high (job 25049)

# Above the ridge: set ridge_high, boards 52, 61, 9D

## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)

| board | BW | P |
|---|---|---|
| 52 | 7.360 | 2244 |
| 61 | 7.358 | 2243 |
| 9D | 7.365 | 2241 |

## opt above the ridge (I = inf: arm naive, no HBM loads), n = 148: median [min, max] over boards

| arm | I=512 | I=640 | I=768 | I=1024 | I=1536 | I=2048 | I=inf |
|---|---|---|---|---|---|---|---|
| TFLOP/s, urand | 1492.5 [1488.7, 1503.3] | 1564.3 [1558.3, 1565.1] | 1603.2 [1598.4, 1605.3] | 1653.4 [1646.6, 1676.3] | 1710.1 [1700.9, 1731.4] | 1732.8 [1729.9, 1758.6] | 1863.3 [1858.9, 1884.0] |
| % of P, urand | 66.5 [66.4, 67.0] | 69.7 [69.5, 69.7] | 71.5 [71.3, 71.5] | 73.8 [73.4, 74.7] | 76.3 [75.8, 77.1] | 77.3 [77.1, 78.4] | 83.1 [82.9, 83.9] |
| SM clock MHz, urand | 1244.8 [1233.7, 1258.8] | 1291.9 [1288.5, 1333.2] | 1325.0 [1324.1, 1366.8] | 1384.6 [1355.8, 1388.1] | 1411.3 [1403.6, 1427.2] | 1431.1 [1428.3, 1450.0] | 1537.3 [1532.5, 1550.6] |
| % of the tensor peak at the row clock, urand | 99.6 [97.5, 99.8] | 99.9 [96.4, 100.1] | 99.8 [96.5, 100.0] | 99.9 [98.2, 100.2] | 100.0 [99.9, 100.1] | 99.9 [99.9, 100.0] | 100.1 [100.0, 100.2] |
| power W, urand | 1003.2 [996.0, 1005.4] | 984.5 [982.5, 1004.5] | 984.9 [978.6, 988.5] | 986.9 [983.2, 1011.3] | 1004.9 [982.4, 1009.4] | 987.5 [982.0, 1000.7] | 983.0 [978.1, 1005.3] |
| share4, urand | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| TFLOP/s, zero | 2241.0 [2233.4, 2244.9] | 2240.8 [2233.3, 2244.8] | 2240.8 [2239.5, 2244.7] | 2240.9 [2233.2, 2244.7] | 2240.7 [2233.1, 2244.6] | 2240.8 [2233.1, 2244.2] | 2243.0 [2241.2, 2244.3] |
| SM clock MHz, zero | 1848.5 [1836.3, 1852.2] | 1847.8 [1836.1, 1852.2] | 1847.7 [1844.1, 1852.1] | 1848.0 [1835.8, 1852.0] | 1847.3 [1835.3, 1851.9] | 1847.2 [1835.1, 1851.3] | 1848.8 [1848.0, 1851.3] |
| power W, zero | 974.1 [959.5, 981.1] | 905.2 [875.3, 912.7] | 840.2 [839.2, 845.7] | 804.6 [792.7, 805.8] | 738.9 [737.9, 748.1] | 705.5 [696.8, 708.0] | 575.3 [569.9, 590.8] |
| share4, zero | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

# Script output: python3 ridge.py curve (jobs 25045 + 25049; the data of the blog ridge figures)

# Ridge curve: opt, n = 148 (ridge_arms: I = 128-512, ridge_high: I = 640-2048, inf)

Anchors (ridge_arms, zero data): BW 7.4 [7.4, 7.4] TB/s, P 2240.9 [2234.5, 2244.5] TFLOP/s, ridge P / BW = 304

## opt curve: median [min, max] over boards

| arm | I=128 | I=192 | I=256 | I=320 | I=384 | I=512 | I=640 | I=768 | I=1024 | I=1536 | I=2048 | I=inf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TFLOP/s, urand | 799.1 [791.6, 804.7] | 1034.8 [1033.4, 1060.2] | 1203.9 [1203.3, 1241.0] | 1307.1 [1304.7, 1343.2] | 1387.1 [1381.0, 1405.9] | 1494.0 [1485.6, 1503.4] | 1564.3 [1558.3, 1565.1] | 1603.2 [1598.4, 1605.3] | 1653.4 [1646.6, 1676.3] | 1710.1 [1700.9, 1731.4] | 1732.8 [1729.9, 1758.6] | 1863.3 [1858.9, 1884.0] |
| % of R = min(I BW, P), urand | 84.8 [84.0, 85.4] | 73.2 [73.1, 75.1] | 63.9 [63.9, 65.9] | 58.3 [58.1, 60.1] | 61.9 [61.5, 62.9] | 66.6 [66.3, 67.3] | 69.7 [69.5, 69.7] | 71.5 [71.3, 71.5] | 73.8 [73.4, 74.7] | 76.3 [75.8, 77.1] | 77.3 [77.1, 78.4] | 83.1 [82.9, 83.9] |
| % of the roofline at the row clock, urand | 84.8 [84.0, 85.4] | 84.0 [83.9, 84.2] | 99.9 [99.6, 100.0] | 100.0 [99.0, 100.0] | 99.9 [99.8, 100.0] | 99.7 [97.7, 99.9] | 99.9 [96.4, 100.1] | 99.8 [96.5, 100.0] | 99.9 [98.2, 100.2] | 100.0 [99.9, 100.1] | 99.9 [99.9, 100.0] | 100.1 [100.0, 100.2] |
| SM clock MHz, urand | 1159.8 [1159.2, 1167.3] | 1016.4 [1015.8, 1039.1] | 993.9 [993.0, 1027.9] | 1078.4 [1076.2, 1119.4] | 1145.4 [1139.2, 1162.5] | 1243.6 [1233.0, 1253.6] | 1291.9 [1288.5, 1333.2] | 1325.0 [1324.1, 1366.8] | 1384.6 [1355.8, 1388.1] | 1411.3 [1403.6, 1427.2] | 1431.1 [1428.3, 1450.0] | 1537.3 [1532.5, 1550.6] |
| power W, urand | 981.4 [978.5, 1009.1] | 984.8 [982.8, 1007.0] | 1010.8 [1008.4, 1010.9] | 992.6 [979.0, 1009.8] | 989.8 [983.8, 1012.6] | 986.7 [981.2, 1008.5] | 984.5 [982.5, 1004.5] | 984.9 [978.6, 988.5] | 986.9 [983.2, 1011.3] | 1004.9 [982.4, 1009.4] | 987.5 [982.0, 1000.7] | 983.0 [978.1, 1005.3] |
| share4, urand | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| TFLOP/s, zero | 941.1 [940.7, 941.9] | 1410.8 [1410.5, 1413.3] | 1868.6 [1866.7, 1869.5] | 2052.8 [2024.9, 2064.2] | 2180.6 [2165.1, 2190.4] | 2241.1 [2233.5, 2244.9] | 2240.8 [2233.3, 2244.8] | 2240.8 [2239.5, 2244.7] | 2240.9 [2233.2, 2244.7] | 2240.7 [2233.1, 2244.6] | 2240.8 [2233.1, 2244.2] | 2243.0 [2241.2, 2244.3] |
| % of R = min(I BW, P), zero | 99.9 [99.9, 99.9] | 99.8 [99.8, 100.0] | 99.2 [99.0, 99.3] | 91.5 [90.4, 92.4] | 97.6 [96.6, 97.6] | 100.0 [100.0, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.8, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [100.0, 100.0] |
| % of the roofline at the row clock, zero | 99.9 [99.9, 99.9] | 99.8 [99.8, 100.0] | 99.2 [99.0, 99.3] | 99.9 [99.9, 100.0] | 99.6 [99.6, 99.8] | 100.0 [100.0, 100.3] | 100.0 [100.0, 100.3] | 100.0 [100.0, 100.2] | 100.0 [100.0, 100.3] | 100.0 [100.0, 100.4] | 100.1 [100.0, 100.4] | 100.0 [100.0, 100.1] |
| SM clock MHz, zero | 1847.2 [1838.1, 1850.3] | 1833.5 [1813.0, 1849.1] | 1635.5 [1607.1, 1650.0] | 1694.1 [1672.0, 1702.9] | 1802.3 [1792.5, 1814.7] | 1849.2 [1836.3, 1852.2] | 1847.8 [1836.1, 1852.2] | 1847.7 [1844.1, 1852.1] | 1848.0 [1835.8, 1852.0] | 1847.3 [1835.3, 1851.9] | 1847.2 [1835.1, 1851.3] | 1848.8 [1848.0, 1851.3] |
| power W, zero | 911.5 [905.1, 924.2] | 986.7 [982.5, 1006.4] | 1008.6 [1005.8, 1009.7] | 984.4 [981.4, 1008.9] | 982.8 [980.9, 1009.1] | 951.3 [938.7, 964.2] | 905.2 [875.3, 912.7] | 840.2 [839.2, 845.7] | 804.6 [792.7, 805.8] | 738.9 [737.9, 748.1] | 705.5 [696.8, 708.0] | 575.3 [569.9, 590.8] |
| share4, zero | 0.0 [0.0, 0.0] | 0.3 [0.2, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
