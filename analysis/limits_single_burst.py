"""The three limiter behaviours on one burst after reset, and the check for a fourth one up to 2.5 s.
Sets: p1 (one burst, T = 20..500 ms, n = 148 / 112), l1 + wa/w4 (one 500 ms burst, n = 96..148), wa/w4long (2.5 s, n = 148),
e1s (1.2 s, n = 104..148), rep (replication of w4long and p1 n = 112 on all good boards). Clock = all-SM median (MHz). Zero-data rows are the control: same launch, lower power."""
import collections
import numpy as np
from lmdata import load, burst_event, bygpu, wmed, smooth, flag4, heavy, F, stats, table, h2

def per_gpu(rows, key):
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows: g[key(r)][r['gpu']].append(burst_event(r))
    return {k: {gpu: {f: np.nanmedian([e[f] for e in ev]) if any(e[f] == e[f] for e in ev) else np.nan for f in ev[0]}
                for gpu, ev in d.items()} for k, d in g.items()}

def col(pg, f, fm='%.0f'): return F({g: v[f] for g, v in pg.items()}, fm)

def p1():
    h2('One burst of T ms after reset: start dip (first ms), fast plateau (2-10 ms), late clock, t_on, NVML 0x4')
    R = load('p1'); res = per_gpu(R, lambda r: (r['n_req'], int(r['cfg']['T']), r['gap'], r['data']))
    table(['n', 'T ms', 'gap', 'data', 'first ms MHz', 'plateau 2-10 ms', 'late MHz', 't_on ms', 'first 0x4 ms', 'last 0x4 after end ms', 'TFLOPS', 'events'],
          [[*k, col(pg, 'first'), col(pg, 'plat'), col(pg, 'late'), col(pg, 'ton', '%.1f'), col(pg, 'f4on'), col(pg, 'f4off'), col(pg, 'tf'),
            sum(1 for r in R if (r['n_req'], int(r['cfg']['T']), r['gap'], r['data']) == k)] for k, pg in sorted(res.items())])

def steps(r, a, b):
    """First step: first t >= 10 ms where the 2 ms-smoothed clock is >= 20 MHz below its 10-40 ms level for 10 ms in a row.
    Second step: t in [200, b - a - 10] that maximizes mean clock[t-20, t) - mean clock[t, t+20)."""
    x = smooth(r['tr'][8, 0], 20); t = r['t'] - a; lvl = wmed(r, a + 10, a + 40)
    ok = np.convolve(((x <= lvl - 20) & (t >= 10) & (t < b - a)).astype(int), np.ones(100, int), 'valid') >= 100
    i1 = np.where(ok)[0]; t1 = float(t[i1[0]]) if len(i1) else np.nan
    raw = np.where(r['tr'][8, 0] > 0, r['tr'][8, 0], np.nan); best = (-1e9, np.nan)
    for tt in np.arange(200, min(b - a - 10, 1150) + 0.05, 0.5):
        d = np.nanmean(raw[(t >= tt - 20) & (t < tt)]) - np.nanmean(raw[(t >= tt) & (t < tt + 20)])
        if d > best[0]: best = (d, tt)
    return t1, best[1], best[0]

def single(rows, title, wins):
    h2(title)
    hdr = ['n', 'T', 'data'] + [f'{a}-{b}' for a, b in wins] + ['1st step ms', '2nd step ms', '2nd step MHz', 'first 0x4 ms', 'events']
    body = []
    for key in sorted({(int(r['cfg']['n']), int(r['cfg']['T'])) for r in rows}):
        for d in ('urand', 'zero'):
            X = [r for r in rows if (int(r['cfg']['n']), int(r['cfg']['T'])) == key and r['data'] == d]
            if not X: continue
            a0 = lambda r: r['ph_start_ms'][heavy(r)[0]]; b0 = lambda r: r['ph_end_ms'][heavy(r)[0]]
            st = {id(r): steps(r, a0(r), b0(r)) for r in X}
            cells = [F(bygpu(X, lambda r, x=x, y=y: wmed(r, a0(r) + x, a0(r) + y))) for x, y in wins]
            body.append([*key, d, *cells, F(bygpu(X, lambda r: st[id(r)][0]), '%.1f'), F(bygpu(X, lambda r: st[id(r)][1])),
                         F(bygpu(X, lambda r: st[id(r)][2])), F(bygpu(X, lambda r: flag4(r, a0(r), b0(r) + 400) - a0(r))), len(X)])
    table(hdr, body)

if __name__ == '__main__':
    p1()
    W = [(0, 0.3), (1, 2), (2, 10), (10, 40), (50, 100), (100, 300), (420, 480)]
    single(load('l1') + [r for r in load('wa') if r['name'] == 'w4'], 'One 500 ms burst after reset vs n; clock (MHz) by window (ms after start)', W)
    single([r for r in load('wa') if r['name'] == 'w4long'], 'One 2.5 s burst at n = 148',
           W + [(900, 1000), (1400, 1500), (1900, 2000), (2400, 2500)])
    E = load('e1s')
    if E: single(E, 'One 1.2 s burst after reset vs n', W + [(600, 700), (900, 1000), (1100, 1200)])
    P = load('rep')
    if P:
        h2('Replication (set rep): first step at n = 112 and 148, one burst of T ms after reset')
        res = per_gpu([r for r in P if r['name'] == 'p1'], lambda r: (r['n_req'], int(r['cfg']['T']), r['data']))
        table(['n', 'T ms', 'data', 'plateau 2-10 ms', 'late MHz', 't_on ms', 'boards', 'events'],
              [[*k, col(pg, 'plat'), col(pg, 'late'), col(pg, 'ton', '%.1f'), len(pg),
                sum(1 for r in P if r['name'] == 'p1' and (r['n_req'], int(r['cfg']['T']), r['data']) == k)] for k, pg in sorted(res.items())])
        single([r for r in P if r['name'] == 'w4long'], 'Replication (set rep): one 2.5 s burst at n = 148',
               W + [(900, 1000), (1400, 1500), (1900, 2000), (2400, 2500)])
    print('\nZero-data rows: same launch at lower power. A clock change in urand rows that zero rows do not show is a power limit, not a clock artifact.')
