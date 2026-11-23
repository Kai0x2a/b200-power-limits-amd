"""G3: s-model sweep. Set s3, job 24636. One knob: the clock, set by the burst before (B = 500, 100, 30 ms; B = 0 rested;
zero-data B = 500 = no cut). Light kind X on all SMs for 100 ms in windows 0-20 / 20-50 / 50-100 ms. gap=quiet (no probe FFMA).
speed = work in window / work in the same window after reset; c = window clock / rested window clock (all-SM median).
Model: speed = 1 / (s / c + 1 - s). Fit s on the B=500 windows (+ zero B=500), predict the B=100 and B=30 windows (not circular).
Pass: |predicted - measured| <= 1 point. C only in 0-20 and 20-50 ms (DRAM-bound part)."""
import collections
import numpy as np
from lmdata import load, bygpu, F, table, h2

def wmean(r, a, b):
    """Time-mean clock (all-SM series) over [a, b) ms. Work in a window is a time integral, so the clock must be averaged the same way
    (a median misstates it while the clock recovers inside the window)."""
    x = r['tr'][8, 0]; m = (r['t'] >= a) & (r['t'] < b) & (x > 0)
    return float(x[m].mean()) if m.any() else np.nan

WIN = [('0-20', 2, 20), ('20-50', 4, 30), ('50-100', 6, 50)]
PRED = dict(F='~1', S='~1', T='~1', L='0.95-1', P='~0.46', C='0.15-0.25')

def main():
    R = load('s3'); out = []
    for X in ('F', 'S', 'T', 'L', 'P', 'C'):
        rs = [r for r in R if r['cfg']['X'] == X]
        wins = WIN[:2] if X == 'C' else WIN
        pts = collections.defaultdict(lambda: collections.defaultdict(dict))   # pts[board][(B, data, w)] = (c, speed)
        for g in sorted({r['gpu'] for r in rs}):
            gr = [r for r in rs if r['gpu'] == g]
            for w, i, L in wins:
                ref = [r for r in gr if r['cfg']['B'] == '0']
                if not ref: continue
                j = i - 1   # the rested reference has no burst phase, so its light phases sit one index earlier
                wr = np.median([r['ph_light'][j] for r in ref]); cr = np.median([wmean(r, r['ph_start_ms'][j], r['ph_end_ms'][j]) for r in ref])
                for B in ('500', '100', '30'):
                    for d in ('urand', 'zero'):
                        sel = [r for r in gr if r['cfg']['B'] == B and r['data'] == d]
                        if sel: pts[g][(B, d, w)] = (np.median([wmean(r, r['ph_start_ms'][i], r['ph_end_ms'][i]) for r in sel]) / cr, np.median([r['ph_light'][i] for r in sel]) / wr)
        S, E, C = {}, [], {}
        for g, p in pts.items():
            fit = [v for (B, d, w), v in p.items() if B == '500']
            x = np.array([1 / c - 1 for c, _ in fit]); y = np.array([1 / s - 1 for _, s in fit])
            if (x ** 2).sum() <= 0: continue
            s = float((x * y).sum() / (x ** 2).sum()); S[g] = s
            for (B, d, w), (c, sp) in p.items():
                if B in ('100', '30') and d == 'urand': E.append((g, B, w, c, sp, 1 / (s / c + 1 - s)))
            C[g] = min(c for c, _ in fit)
        err = [100 * (pr - sp) for *_, sp, pr in E]
        out.append([X, PRED[X], F(S, '%.2f'), F(C, '%.3f'), f'{max(map(abs, err)):.2f}' if err else 'n/a', 'PASS' if err and max(map(abs, err)) <= 1 else 'FAIL', len(S)])
        h2(f'{X}: measured vs predicted speed (B = 100, 30; urand), per board and window')
        table(['board', 'B', 'window', 'c', 'speed', 'predicted', 'error pt'], [[g, B, w, f'{c:.3f}', f'{sp:.4f}', f'{pr:.4f}', f'{100 * (pr - sp):+.2f}'] for g, B, w, c, sp, pr in sorted(E)])
    h2('s per light kind (fit on the B = 500 windows; prediction written before the run)')
    table(['kind', 'predicted s', 'fitted s', 'lowest c in fit', 'max |error| pt on B=100/30', 'check (<= 1 pt)', 'boards'], out)

if __name__ == '__main__': main()
