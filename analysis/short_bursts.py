"""G2: short-burst timer. Set t2, job 24635.
G2a (t2a): one burst of T ms after reset, then 150 ms traced idle; knob T. Gap clock urand - zero twin (MHz) by time since burst start.
  If the sustained timer keeps running after a short burst ends, the urand gap clock drops near t_on (~40 ms at n=148) even for T < t_on.
G2a' (t2f): FFMA on all SMs after the burst (s ~ 1, so the clock ratio is the cost); total FFMA work vs the rested reference t2fref.
G2b (t2b): 10 x (H30, gap g); knob g. Clock per H phase; first phase whose clock is > 40 MHz below the first phase -> cumulative on-time."""
import numpy as np
from lmdata import load, wmed, bygpu, ratio, F, table, h2

WIN = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 80), (80, 100), (100, 150)]

def main():
    R = load('t2')
    for n in (148, 112):
        h2(f'G2a n={n}: gap clock, urand minus zero twin (MHz), by time since burst start (only windows after the burst end)')
        body = []
        for T in sorted({int(r['cfg']['T']) for r in R if r['name'] == 't2a'}):
            rows = lambda d: [r for r in R if r['name'] == 't2a' and r['nA'] == n and int(r['cfg']['T']) == T and r['data'] == d]
            row = [T]
            for a, b in WIN:
                if a < T: row.append(''); continue
                u = bygpu(rows('urand'), lambda r: wmed(r, 50 + a, 50 + b)); z = bygpu(rows('zero'), lambda r: wmed(r, 50 + a, 50 + b))
                row.append(F({g: u[g] - z[g] for g in u if g in z}, '%+.0f'))
            body.append(row)
        table(['T ms'] + [f'{a}-{b}' for a, b in WIN], body)
        h2(f'G2a\' n={n}: FFMA work in the 150 ms after the burst, relative to FFMA after reset (t2fref), %')
        ref = bygpu([r for r in R if r['name'] == 't2fref' and r['nA'] == n], lambda r: r['ph_light'][1])
        body = []
        for T in sorted({int(r['cfg']['T']) for r in R if r['name'] == 't2f'}):
            v = bygpu([r for r in R if r['name'] == 't2f' and r['nA'] == n and int(r['cfg']['T']) == T], lambda r: r['ph_light'][2])
            body.append([T, F({g: 100 * (x - 1) for g, x in ratio(v, ref).items()}, '%+.2f')])
        table(['T ms', 'FFMA work vs rested %'], body)

    h2('G2b: 10 x (H30, gap g), n=148. Clock per H phase (urand, MHz); first phase > 40 MHz below phase 1')
    body = []
    for g in sorted({int(r['cfg']['g']) for r in R if r['name'] == 't2b'}):
        rows = [r for r in R if r['name'] == 't2b' and int(r['cfg']['g']) == g and r['data'] == 'urand']
        if g == 0:
            per = [bygpu(rows, lambda r, k=k: wmed(r, 50 + 30 * k + 2, 50 + 30 * k + 30)) for k in range(10)]
        else:
            per = [bygpu(rows, lambda r, k=k: wmed(r, r['ph_start_ms'][1 + 2 * k] + 2, r['ph_end_ms'][1 + 2 * k])) for k in range(10)]
        med = [np.median(list(p.values())) if p else np.nan for p in per]
        first = next((k for k in range(1, 10) if med[k] < med[0] - 40), None)
        body.append([g] + [f'{m:.0f}' for m in med] + ['none' if first is None else f'phase {first + 1} (on-time {30 * first} ms)'])
    table(['g ms'] + [f'H{k + 1}' for k in range(10)] + ['first step'], body)
    print('\ng = 0 is one continuous 300 ms burst cut into 30 ms windows (reference). Prediction: step at ~40 ms on-time for g < reset time.')

if __name__ == '__main__': main()
