"""Does the clock-probe warp ("ruler" in burst.cu) change what it measures? hr=all (probe FFMA on every SM in bursts, as in every other set) vs
hr=tracer (only on the 8 tracer SMs). sliced=1 cuts each burst into 10 ms phases (a check that phase edges cost nothing).
Set rul. Per GPU: median over events; table: median [min, max] over GPUs; delta = tracer - all (relative for TFLOPS)."""
import collections
import numpy as np
from lmdata import load, burst_event, wmed, stats, table, h2

def ev(r):
    e = burst_event(r)      # the burst kernel merges adjacent H phases, so the sliced burst is one phase here
    return dict(tf=e['tf'], first=e['first'], plat=e['plat'], late=e['late'], ton=e['ton'], post=wmed(r, e['b'], e['b'] + 20), W=r['P_W_counter'])

if __name__ == '__main__':
    h2('Clock probe on all SMs vs on 8 tracer SMs')
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in load('rul'):
        hs = [int(x[1:]) for x in r['pat'].split(',') if x.startswith('H')]      # the burst kernel merges adjacent H phases: use the pattern
        g[(sum(hs), int(len(hs) > 1), r['data'], r['cfg']['hr'])][r['gpu']].append(ev(r))
    med = {k: {gpu: {f: np.nanmedian([e[f] for e in v]) for f in v[0]} for gpu, v in d.items()} for k, d in g.items()}
    M = [('tf', 'MMA TFLOPS', '%.0f', 1), ('first', 'clock first ms', '%.0f', 0), ('plat', 'clock 2-10 ms', '%.0f', 0), ('late', 'clock last 10 ms', '%.0f', 0),
         ('ton', 'clock t_on ms', '%.1f', 0), ('post', 'clock 0-20 ms after', '%.0f', 0), ('W', 'launch W (counter)', '%.0f', 0)]
    s = lambda v, f: (lambda m: 'n/a' if m[0] != m[0] else f'{f % m[0]} [{f % m[1]}, {f % m[2]}]')(stats(v))
    body = []
    for T, sl, d in sorted({k[:3] for k in med}):
        a, t = med.get((T, sl, d, 'all'), {}), med.get((T, sl, d, 'tracer'), {}); gp = sorted(set(a) & set(t))
        for f, lab, fm, rel in M:
            va, vt = [a[x][f] for x in gp], [t[x][f] for x in gp]
            if all(v != v for v in va + vt): continue
            dl = [(vt[i] / va[i] - 1) * 100 if rel else vt[i] - va[i] for i in range(len(gp))]
            body.append([T, sl, d, lab, s(va, fm), s(vt, fm), s(dl, '%+.2f') + (' %' if rel else '')])
    table(['T ms', 'sliced', 'data', 'metric', 'hr=all', 'hr=tracer', 'tracer - all'], body)
