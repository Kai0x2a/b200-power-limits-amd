"""Light work that follows a burst. Light work = FFMA (4 independent chains per lane, warps 2-7 of every SM) or an HBM copy
(DRAM-bound, 2 x 8 GB). Rate = work units per ms, divided by the same work after a 2 s reset on the same GPU.
Sets: wb/w2 (light work right after a burst of T = 10 / 20 / 30 / 500 ms, four sub-phases 0-20, 20-50, 50-100, 100-200 ms),
l3 (A = 500 ms, then light work X for g ms), p1 (clock-probe FFMA speed after one burst, urand / zero)."""
import collections
import numpy as np
from lmdata import load, bygpu, wmed, heavy, F, table, h2

def w2():
    h2('Light work right after a burst of T ms (n = 148); rate / the same sub-phase after reset')
    R = load('wb')
    def subs(r): return [(r['ph_light'][i] / (r['ph_end_ms'][i] - r['ph_start_ms'][i]), r['ph_start_ms'][i]) for i, k in enumerate(r['ph_kind']) if k in (2, 3)]
    body = []
    for x in ('F', 'C'):
        ref = {g: np.median([[s[0] for s in subs(r)] for r in R if r['name'] == 'w2x' and r['cfg']['X'] == x and r['gpu'] == g], axis=0)
               for g in {r['gpu'] for r in R}}
        for T in (10, 20, 30, 500):
            for d in ('urand', 'zero'):
                X = [r for r in R if r['name'] == 'w2' and r['cfg']['X'] == x and int(r['cfg']['T']) == T and r['data'] == d]
                cells = [F(bygpu(X, lambda r, j=j: subs(r)[j][0] / ref[r['gpu']][j]), '%.3f') for j in range(4)]
                cells += [F(bygpu(X, lambda r, a=a, b=b: wmed(r, subs(r)[0][1] + a, subs(r)[0][1] + b))) for a, b in [(0, 20), (20, 50), (50, 100)]]
                body.append([{'F': 'FFMA', 'C': 'copy'}[x], T, d, *cells, len(X)])
    table(['light work', 'T ms', 'data', '0-20 ms', '20-50', '50-100', '100-200', 'clock 0-20 ms', 'clock 20-50', 'clock 50-100', 'events'], body)
    print('\nCopy: only the 0-20 and 20-50 ms windows are memory-bound. Beyond ~50 ms the copy alone counts more than cudaMemcpy'
          ' (part of the traffic is again cache-served), so its 50-100 and 100-200 ms values are not memory-bound results.')

def l3():
    h2('Light work X for g ms right after A = 500 ms at n = 148; X rate / X rate after reset, and the clock in the gap')
    R = load('l3'); FL_B = 64 * 2 * 128 * 256 * 16
    def gap(r):   # the phase just before B
        i = heavy(r)[-1] - 1; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]; k = r['ph_kind'][i]
        rate = r['ph_light'][i] / (b - a) if k in (2, 3) else (r['ph_batches'][i] * FL_B / (b - a) if k == 4 else np.nan)
        return rate, wmed(r, a, min(b, a + 10)), wmed(r, max(a, b - 10), b)
    body = []
    for x in ('ffma', 'med64', 'med88', 'idle'):      # copy rows of set l3 are left out: see the note below
        ref = bygpu([r for r in R if r['name'] == 'l3x' and r['cfg']['X'] == x], lambda r: gap(r)[0])
        for g in (20, 50, 100, 200, 500):
            X = [r for r in R if r['name'] == 'l3' and r['cfg']['X'] == x and int(r['cfg']['g']) == g]
            body.append([x, g, F(bygpu(X, lambda r: gap(r)[0] / ref[r['gpu']] if r['gpu'] in ref else None), '%.3f'),
                         F(bygpu(X, lambda r: gap(r)[1])), F(bygpu(X, lambda r: gap(r)[2])), len(X)])
    table(['X', 'g ms', 'X rate / after reset', 'gap clock, first 10 ms', 'gap clock, last 10 ms', 'events'], body)
    print('\nmed64 / med88 = the heavy MMA loop on 64 / 88 SMs only (medium work). idle has no rate.')
    print('Copy rows of set l3 are not shown: job 24360 used the old copy (2 x 512 MB), which ncu showed is mostly L2-served in runs >= 100 ms,'
          ' so it is not memory-bound. Use the first table for the copy.')

def p1_hangover():
    h2('Clock-probe FFMA speed after one burst, urand / zero (dense: all SMs run FFMA in the gap; sparse: 8 tracer SMs)')
    R = [r for r in load('p1') if r['gap'] != 'quiet']
    offs = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 200), (200, 500)]
    by = collections.defaultdict(list)
    for r in R: by[(r['n_req'], int(r['cfg']['T']), r['gap'])].append(r)
    body = []
    for k in sorted(by):
        end = lambda r: r['ph_end_ms'][heavy(r)[0]]; cells = []
        for a, b in offs:
            fn = lambda r, a=a, b=b: wmed(r, end(r) + a, end(r) + b, q=1)
            U = bygpu([r for r in by[k] if r['data'] == 'urand'], fn); Z = bygpu([r for r in by[k] if r['data'] == 'zero'], fn)
            cells.append(F({g: U[g] / Z[g] for g in U if g in Z}, '%.3f'))
        body.append([*k, *cells])
    table(['n', 'T ms', 'gap', *[f'{a}-{b} ms' for a, b in offs]], body)

if __name__ == '__main__':
    w2(); l3(); p1_hangover()
