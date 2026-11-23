# Plan: cross-domain throttle experiment (set `cdx`)

This is the plan as approved and run (branch `xdomain`). On branch `clock-domains` the files have new names:
`analysis/cdx_domains.py` -> `analysis/cross_domain_throttle.py`, `analysis/cdx_smoke.py` -> `analysis/cross_domain_checks.py`,
`results/cdx_domains.md` -> `results/cross_domain_throttle.md`. The data is not in git; `data/clock_domains/README.md` tells how to make it.

Status: done. Smoke job 24789, main job 24792 (4 boards). Results: `results/cross_domain_throttle.md`.
Do not submit a GPU job before the user approves the GPU budget. Record each job in `BUDGET.md`.

## 1. Question

The B200 has 8 SM clock domains (branch `domcheck`, job 24646).
When the power cap acts, does a clock decrease stay in the domains that do the heavy work?
Or does the decrease also reach the domains that do only light work?

Answer this question separately for each of the three limits:

| Limit | Window after MMA start | Data that we have now |
|---|---|---|
| Start dip | 0-0.3 ms, 0.3-1 ms | R2: spread of 70 to 130 MHz across domains. The limit possibly acts for each domain. |
| Fast plateau | 2-10 ms | R2: spread of 0 to 10 MHz |
| Sustained limit | 10-40, 40-400, 400-1200 ms | R2: spread of 7 to 16 MHz |

R2 (`analysis/r2_domains.py`, `results/r2_domains.md`) cannot answer the question.
In R2, all 8 domains do heavy work.
This plan puts MMA on some domains and only the FFMA ruler on the other domains.

Also measure the lasting effect after the MMA stops, for each domain.

## 2. What we know before the test

- Low-power test (domcheck, about 222 W): MMA with zero data on one SM decreases the clock of its full domain to about 1845 MHz.
  The SMs in the 7 other domains stay at about 1963 MHz. Thus, at low power, the MMA clock decrease stays in its domain.

- The cap engages at about 980 to 1000 W board power.
  One domain has only 12 to 20 SMs. One domain alone cannot reach the cap.
  Thus, the test must load a group of domains.

- Set `wb`, part W3b: medium MMA (`M` phase) on `mk = 112` SMs with urand data engages the cap (0x4 in 16 of 16 rows).
  The clock decreases from 1852 MHz to about 1703 MHz. In W3b, the 112 SMs are spread over all 8 domains.
  Thus, a load of about 110 SMs is enough.

## 3. Domain maps

Two map variants exist. Use the correct map on each board.

Variant A. Boards `9D`, `C3`. This is the current `DOMS` table in `kernel/cap.cuh`:

```
D0 (16): 0 1 16 17 32 33 48 49 64 65 142 143 144 145 146 147
D1 (18): 2 3 18 19 34 35 50 51 66 67 80 81 94 95 108 109 122 123
D2 (18): 4 5 20 21 36 37 52 53 68 69 82 83 96 97 110 111 124 125
D3 (18): 6 7 22 23 38 39 54 55 70 71 84 85 98 99 112 113 126 127
D4 (18): 8 9 24 25 40 41 56 57 72 73 86 87 100 101 114 115 128 129
D5 (20): 10 11 26 27 42 43 58 59 74 75 88 89 102 103 116 117 130 131 136 137
D6 (20): 12 13 28 29 44 45 60 61 76 77 90 91 104 105 118 119 132 133 138 139
D7 (20): 14 15 30 31 46 47 62 63 78 79 92 93 106 107 120 121 134 135 140 141
```

Variant B. Boards `1B`, `52`, `61`, `D1`, `DF`. SMs 144 and 145 move to D3. SMs 146 and 147 move to D4:

```
D0 (12): 0 1 16 17 32 33 48 49 64 65 142 143
D1 (18): same as variant A
D2 (18): same as variant A
D3 (20): variant A D3 + 144 145
D4 (20): variant A D4 + 146 147
D5, D6, D7: same as variant A
```

Source: the raw data of job 24646 (`/scratch/garv901/b200pl/data/dom2_24646_r*.jsonl`).
The bus ID of each board is in the `.err` file of the same rank.
The GPU on bus `43` is broken. Use `SKIP_BUS`.

Domains D1, D2, D5, D6, and D7 are the same in the two variants.
The main arms (section 5) use only these 5 domains as light domains.
Thus, the same config gives the same SM counts on all 7 working boards (the GPU on PCI bus 43 is broken).

## 4. Code changes

Work on a new branch `xdomain` from `ablations`.
Do not merge `domcheck`. Copy only the files that you need:

```
git checkout -b xdomain ablations
git checkout domcheck -- analysis/clock_domains.py kernel/smclock.cu results/clock_domains.md
```

Then add the `dom` and `dom2` sets and the `smclock` build from `domcheck` by hand.
Do not copy all of `harness/configs.py`, `harness/run.sh`, or `Makefile`, because they will conflict with the ablations versions.

### 4.1 `kernel/cap.cuh`: one map for each board

- Keep two tables, `DOMS_A` and `DOMS_B`.
- Select the table from `D.bus`. Variant B: `1B`, `52`, `61`, `D1`, `DF`. Variant A: `9D`, `C3`.
- If the bus is not in the list, stop with an error. Do not use a default table.
- Record the variant in the output JSON row as `"dom_variant":"A"` or `"B"`, and the full map as `"doms"`.

CAUTION: `lm.cu` and `lq.cu` include `kernel/cap.cuh`. `kernel/ridge/ridge.cu` does not: its host helpers are in `kernel/ridge/host.cuh`.
On variant B boards, this change alters the tracers and domain series of later lm and lq jobs.
Write this in `kernel/README.md`. Old jobs used variant A on all boards.

### 4.2 `kernel/lm.cu`: MMA on complete domains

Add the config key `mdom=<list>`, for example `mdom=0.3.4.5.6.7`. The separator is `.`, because the config uses commas in `pat`.

- If `mdom` is set, the medium-MMA SMs (`mdm` and `mdsm`, at about lines 282 to 286) are all the SMs of the listed domains.
  If `mdom` is not set, keep the current round-robin selection from `mk`.
- `mdom` and `mk` together are an error.
- Use `n=148`, so there is no green-context partition and no rounding of the SM count.
- Record `"mdom"` and the number of MMA SMs in the JSON row. `med_sm` is already in the row.

No change to the device code is necessary:

- In a `K_MED` phase, warp 0 issues MMA only on SMs with `p.med[s_sm] != 0` (`mm()`, about line 82).
- With `gap=dense`, the ruler (warp 1) runs FFMA on every SM in every phase (about line 106). The ruler gives the clock (clock64 / globaltimer) and the FFMA rate on each SM.
- The binned trace already has one series for each domain (median over the SMs of the domain) and one series for all SMs. It uses `D.dom_of`, so it will use the correct map after change 4.1.

### 4.3 Set name

`harness/run.sh` selects the binary from the first letter of the set name: `q*` runs `lq`, and `x*` runs `ix`.
Thus, do not use a set name that starts with `q` or `x`. Use `cdx` (main set) and `cds` (smoke set).

## 5. Config set `cdx`

Pattern for each launch: `pat=G50,M1200,G300 gap=dense n=148`.
The windows are the same as the windows of set `k`: 0-40, 40-400, and 400-1200 ms. The 300 ms gap after the MMA shows the lasting effect.

Each arm has two data fills: `data=urand` (the cap acts) and `data=zero` (the control, no cap).
Use `PAIR` in `harness/configs.py`.

| Arm | MMA domains (`mdom`) | Light domains | MMA SMs (A and B) | Purpose |
|---|---|---|---|---|
| L0 | all 8 | none | 148 | Reference. All domains load. Compare with R2. |
| L1 | all except D1 | D1 | 130 | One light domain, cap engaged |
| L2a | all except D1, D2 | D1, D2 | 112 | Main arm |
| L2b | all except D5, D6 | D5, D6 | 108 | Main arm, different light domains. Is the result the same for each domain? |
| L2c | all except D1, D7 | D1, D7 | 110 | Main arm, a third pair |
| L3 | all except D1, D2, D5 | D1, D2, D5 | 92 | Near the cap threshold |
| L4 | all except D1, D2, D5, D6 | D1, D2, D5, D6 | 72 | Below the cap. Control for an effect that is not from the cap. |
| S112 | none (`mk=112`, round-robin) | none | 112 | Same SM count as L2a, spread over all 8 domains (same as W3b) |
| B0 | `mdom=0` (variant B only) | D1-D7 | 12 | Optional. The smallest domain. Not capped. |

- Before the arms, add one launch of `pat=G1500` (idle) and one launch of `pat=H100,G300` on all SMs. Use these to make sure that the board is normal.
- Use 3 rounds. Use `rounds()` to put the arms in a random order in each round, with a fixed seed.
- Time: about 2 s reset + 1.55 s run = about 4 s for each launch. 18 launches x 3 rounds = about 4 min for each board.

Map check in the same job: before `cdx`, run 2 launches from the `dom2` method: MMA with zero data on SM 144, then on SM 146.
On a variant A board, both SMs slow D0. On a variant B board, SM 144 slows D3 and SM 146 slows D4.
If the result does not agree with the variant from the bus ID, the analysis must not use that board.

## 6. Analysis: `analysis/cdx_domains.py`, report `results/cdx_domains.md`

Use `lmdata.load('cdx')`. Add `cdx` to `lmdata.JOBS` after the job runs.
Use the per-domain series of the binned trace (series 0-7) and the `doms` field of each row.

Windows after the start of the M phase: 0-0.3, 0.3-1, 1-2, 2-10, 10-40, 40-400, and 400-1200 ms.
Windows after the end of the M phase: 0-20, 20-50, 50-100, and 100-300 ms.
Use the time-mean clock in each window, not the median. The reason is in `s3_smodel.py`, function `wmean()`.

For each arm, board, and window, calculate:

- `c_L`: mean clock of the light domains. `c_H`: mean clock of the MMA domains.
- `dL = c_L(urand) - c_L(zero)`: the cap effect on the light domains (MHz).
- `dH = c_H(urand) - c_H(zero)`: the cap effect on the MMA domains (MHz).
- Coupling `k = dL / dH`, only where `|dH| >= 40 MHz`.
  - `k` near 0: the decrease stays in the MMA domains.
  - `k` near 1: the decrease is the same in all domains.
  - Also report `c_L(urand)` and `c_H(urand)` as values. The zero-data clocks are different (about 1852 MHz with MMA and about 1965 MHz without MMA). Thus, a chip-wide cap can show as a clock ceiling that both groups reach, and not as equal decreases.
- FFMA rate of the ruler on the light domains, urand / zero. The ruler has s ≈ 1 (G3), so this is the speed loss for light work.
- Board power (NVML counter) and the 0x4 flag, for each launch.

Tables in the report:

1. Map check for each board (section 5).
2. `dL`, `dH`, and `k` for each arm and window. Show the median [min, max] over boards. Show variant A boards and variant B boards in separate rows.
3. Arms L1 to L4: `dL` as a function of the number of MMA SMs and the board power. Is there an effect on light domains only when the cap engages?
4. L2a / L2b / L2c: is `dL` the same for each pair of light domains?
5. L2a against S112: the same SM count, concentrated or spread. Compare the MMA rate and the clock.
6. After the MMA stops: the clock of the light domains against the clock of the MMA domains. Do the light domains also have a lasting effect?

Rule for a claim: claim an effect only if it has the same sign on all boards and it is more than 20 MHz.
This rule is the same as the rule in `q4_sched.py`.

## 7. Predictions

Status: approved by the user on 2026-11-21. Copy these lines to `harness/configs.py` (set `cdx`) when the code changes are made.

The predictions come from the R2 data only. They are a reference, not a target.
Do not let them steer the analysis. Report what the data shows, also if it agrees with no prediction.
A failed prediction is a result, not a problem to explain away.

- P1. Start dip (0-1 ms): `k` near 0 (`|k| < 0.3`, or `|dL| < 20 MHz` where `|dH| >= 40 MHz`). The dip stays in the MMA domains.
- P2. Fast plateau (2-10 ms) and sustained limit (40-1200 ms): the light domains also decrease. `c_L(urand) - c_H(urand)` is less than 20 MHz, so the cap acts as one clock ceiling for the full chip.
- P3. L4 (72 SMs, no cap): `dL` is less than 10 MHz in all windows.
- P4. After the MMA stops: the light domains recover at the same time as the MMA domains (the recovery times differ by less than one post-MMA window).

## 8. Steps

1. Do the code changes in section 4. Build with `make`. Write the configs with `make cfg`.
2. Write set `cds` (smoke set): 1 round of L0, L2a, and S112, urand only, `M200`.
3. Run `cds` on 1 GPU, 5 min limit. Then do these checks:
   - Each row has the correct `dom_variant` for its bus.
   - On the SMs of the light domains, `ph_batches` of the M phase is 0. Read the per-SM data in the JSON row.
   - The number of MMA SMs is 148, 112, and 112.
   - The per-domain series of the light domains has a ruler FFMA rate that is not zero.
4. GPU budget: approved by the user on 2026-11-21. Smoke run: 1 GPU x 5 min. Main run: 5 GPUs x 15 min limit (about 4 min of run time for each board), partition `priority` or `main`. Record each job in `BUDGET.md`.
5. Run the map check and `cdx` on 5 GPUs: `SKIP_BUS=<bus 43> ... harness/job.sh cdx`.
6. Run `analysis/cdx_domains.py`. Write `results/cdx_domains.md`. Add the job to `BUDGET.md`.
7. Compare the result with the predictions. Write which predictions passed and which failed.

## 9. Risks

- The `M` phase on 108 to 112 SMs possibly does not engage the cap on each board. The burst power at n = 112 is about 1107 W, but the board-to-board spread is about 50 W. Arm L1 (130 SMs) is the backup.
- MMA with zero data decreases the clock of its domain (about 1852 MHz) without the cap. Thus, compare urand with zero for each domain group. Do not compare the MMA domains with the light domains directly.
- The ruler FFMA on the light domains adds a small amount of power. G0 found that the probe changes the MMA speed by less than 0.65 %.
- The map change in section 4.1 changes the tracers on variant B boards for all later sets. On variant B boards, do not compare the domain series of new jobs with old jobs.
