# G0: clock-probe overhead

Knob: probe mode (hr = all / tracer / none); gap probe (sparse / quiet); ring interval. Control: hr=none, same burst, same n, same data; zero-data twin separates contention from power. Job 24634. Script: analysis/probe_modes.py.

## (a) MMA overhead of the probe vs no probe, per window: batches(arm) / batches(none) - 1, % (median [min, max] over boards)

| n | data | probe | 0-40 ms % | 40-400 ms % | 400-1200 ms % | clock 40-400 vs none (MHz) | launch W vs none | rows |
|---|---|---|---|---|---|---|---|---|
| 148 | urand | all | -0.63 [-0.95, -0.12] | -0.41 [-0.74, -0.37] | -0.34 [-0.51, -0.26] | -0.6 [-2.2, +0.1] | +0.4 [-4.8, +2.5] | 16 |
| 148 | urand | tracer | +0.02 [-0.14, +0.26] | -0.12 [-0.23, +0.18] | -0.02 [-0.08, +0.02] | +1.5 [-0.1, +3.7] | -2.7 [-12.2, +7.5] | 16 |
| 148 | zero | all | -0.00 [-0.00, -0.00] | -0.00 [-0.02, -0.00] | +0.00 [-0.00, +0.01] | -0.2 [-1.3, +0.6] | +12.1 [+1.2, +20.7] | 16 |
| 148 | zero | tracer | +0.00 [-0.01, +0.00] | -0.00 [-0.02, -0.00] | -0.00 [-0.00, +0.00] | -0.1 [-0.6, +0.2] | -0.6 [-3.2, +1.4] | 16 |
| 112 | urand | all | +0.15 [-0.01, +0.46] | -0.31 [-0.36, -0.29] | -0.47 [-0.55, -0.38] | -6.0 [-8.0, -1.3] | -3.9 [-9.0, +4.9] | 16 |
| 112 | urand | tracer | +0.10 [-0.21, +0.55] | +0.01 [-0.06, +0.06] | -0.03 [-0.04, -0.01] | -0.2 [-3.6, +0.0] | +1.5 [-8.2, +4.5] | 16 |
| 112 | zero | all | -0.00 [-0.01, +0.00] | +0.00 [-0.05, +0.00] | +0.00 [-0.01, +0.00] | -0.1 [-0.7, +0.1] | +12.6 [-6.3, +19.7] | 16 |
| 112 | zero | tracer | +0.00 [-0.00, +0.00] | +0.00 [-0.05, +0.00] | +0.00 [-0.02, +0.00] | +0.0 [-0.0, +0.4] | +0.5 [-0.1, +12.6] | 16 |

Contention part = the zero-data rows (no power cap). Power part = urand row minus zero row, same probe and window.

## (b) Tracer FFMA in the gap: light work done, gap=sparse / gap=quiet - 1, % per window after a 500 ms burst (urand)

| kind | 0-20 ms | 20-50 ms | 50-100 ms |
|---|---|---|---|
| S | -0.43 [-1.37, -0.13] | -0.37 [-1.61, +4.16] | +0.48 [-0.77, +0.98] |
| L | +0.21 [-0.76, +1.32] | -2.69 [-5.54, +5.63] | +0.16 [-0.71, +3.10] |
| C | +0.08 [-0.11, +0.11] | -0.06 [-0.34, +0.19] | +0.05 [-1.04, +0.06] |

## (c) Ring writes: 500 ms burst at hr=none, ring_us=50 / ring_us=500 - 1, % (urand)

MMA batches: +0.036 [-0.030, +0.150] %  (boards: 4)
