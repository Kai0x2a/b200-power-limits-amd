"""E2: heavy work that follows a burst. Test burst B (all 148 SMs) after burst A and a gap; speed = MMA batches per ms of B,
divided by the same B after a 2 s reset on the same GPU.
Sets: p2 (A = 100 / 500 ms, idle gap 20..1000 ms, B = 20 ms), wb/w3a (A = 500 ms, idle gap 1..50 ms, B = 10 ms),
l3 (A = 500 ms, gap filled with light work X, B = 20 ms), wb/w3b (10 ms all-SM steps on a medium-MMA background)."""
import numpy as np
from lmdata import load, bygpu, wmed, heavy, flag4, F, ratio, table, h2

def bsp(r):
    i = heavy(r)[-1]; return np.array([r['ph_batches'][i] / (r['ph_end_ms'][i] - r['ph_start_ms'][i]), r['ph_batches_2ms'][i] / 2.0])

def ref_speed(rows):
    return {g: np.median([bsp(r) for r in rows if r['gpu'] == g], axis=0) for g in {r['gpu'] for r in rows}}

def bwin(x, y): return lambda r: wmed(r, r['ph_start_ms'][heavy(r)[-1]] + x, r['ph_start_ms'][heavy(r)[-1]] + y)

def p2():
    h2('E2a (P2): B = 20 ms after A and an idle gap g; B speed / rested B')
    R = load('p2'); ref = ref_speed([r for r in R if r['name'] == 'p2ref']); body = []
    for k in sorted({(int(r['cfg']['A']), int(r['cfg']['g']), r['data']) for r in R if r['name'] == 'p2'}):
        X = [r for r in R if r['name'] == 'p2' and (int(r['cfg']['A']), int(r['cfg']['g']), r['data']) == k]
        body.append([*k, F(bygpu(X, lambda r: bsp(r)[0] / ref[r['gpu']][0]), '%.3f'), F(bygpu(X, lambda r: bsp(r)[1] / ref[r['gpu']][1]), '%.3f'),
                     F(bygpu(X, bwin(-2, 0))), F(bygpu(X, bwin(0, 2))), F(bygpu(X, bwin(2, 20))), len(X)])
    X = [r for r in R if r['name'] == 'p2ref']
    body.append(['rested', '-', 'urand', '1', '1', F(bygpu(X, bwin(-2, 0))), F(bygpu(X, bwin(0, 2))), F(bygpu(X, bwin(2, 20))), len(X)])
    print('Zero rows are divided by the rested urand B, so they show the data effect, not a hangover.\n')
    table(['A ms', 'g ms', 'data', 'B speed / rested', 'B first 2 ms / rested', 'gap clock, last 2 ms', 'B clock 0-2 ms', 'B clock 2-20 ms', 'events'], body)

def w3a():
    h2('E2b (W3a): B = 10 ms after A = 500 ms and a short idle gap g; B speed / rested B')
    R = [r for r in load('wb') if r['name'] in ('w3a', 'w3aref')]; ref = ref_speed([r for r in R if r['name'] == 'w3aref']); body = []
    for g in (1, 2, 5, 10, 20, 50):
        for d in ('urand', 'zero'):
            X = [r for r in R if r['name'] == 'w3a' and int(r['cfg']['g']) == g and r['data'] == d]
            if not X: continue
            body.append([g, d, F(bygpu(X, lambda r: bsp(r)[0] / ref[r['gpu']][0]), '%.3f'), F(bygpu(X, lambda r: bsp(r)[1] / ref[r['gpu']][1]), '%.3f'),
                         F(bygpu(X, bwin(-0.5, 0))), F(bygpu(X, bwin(0, .3))), F(bygpu(X, bwin(.3, 1))), F(bygpu(X, bwin(1, 2))), F(bygpu(X, bwin(2, 10))), len(X)])
    X = [r for r in R if r['name'] == 'w3aref']
    body.append(['rested', 'urand', '1', '1', '-', F(bygpu(X, bwin(0, .3))), F(bygpu(X, bwin(.3, 1))), F(bygpu(X, bwin(1, 2))), F(bygpu(X, bwin(2, 10))), len(X)])
    table(['g ms', 'data', 'B speed / rested', 'B first 2 ms / rested', 'gap clock, last 0.5 ms', 'B clock 0-0.3', '0.3-1', '1-2', '2-10', 'events'], body)

def l3():
    h2('E2c (L3): B = 20 ms after A = 500 ms and a gap g filled with light work X; B speed / rested B')
    R = load('l3'); ref = ref_speed([r for r in R if r['name'] == 'l3ref'])
    print('X alone = X for 200 ms after reset, then B (does X alone slow B?). copy = the old copy (2 x 512 MB, partly L2-served, not memory-bound).\n')
    body = []
    for x in ('idle', 'copy', 'ffma', 'med64', 'med88'):
        for g in (20, 50, 100, 200, 500):
            X = [r for r in R if r['name'] == 'l3' and r['cfg']['X'] == x and int(r['cfg']['g']) == g]
            if X: body.append([x, g, F(bygpu(X, lambda r: bsp(r)[0] / ref[r['gpu']][0]), '%.3f'), F(bygpu(X, lambda r: bsp(r)[1] / ref[r['gpu']][1]), '%.3f'), len(X)])
        X = [r for r in R if r['name'] == 'l3x' and r['cfg']['X'] == x]
        if X: body.append([f'{x} alone', 200, F(bygpu(X, lambda r: bsp(r)[0] / ref[r['gpu']][0]), '%.3f'), F(bygpu(X, lambda r: bsp(r)[1] / ref[r['gpu']][1]), '%.3f'), len(X)])
    table(['X in gap', 'g ms', 'B speed / rested', 'B first 2 ms / rested', 'events'], body)

def w3b():
    h2('E2d (W3b): 10 ms all-SM steps on a medium-MMA background on mk SMs (5 steps, 90 ms apart, from 300 ms on)')
    print('mk = 0: the same steps with idle between them. Step speed = MMA batches per ms in the step, urand / zero.\n')
    R = [r for r in load('wb') if r['name'] == 'w3b']; body = []
    def agg(fn): return lambda r: float(np.nanmedian([fn(r, i) for i in heavy(r)])) if heavy(r) else None
    rate = lambda r, i: r['ph_batches'][i] / (r['ph_end_ms'][i] - r['ph_start_ms'][i]); r2 = lambda r, i: r['ph_batches_2ms'][i] / 2.0
    cw = lambda x, y: agg(lambda r, i: wmed(r, r['ph_start_ms'][i] + x, r['ph_start_ms'][i] + y))
    for mk in (0, 96, 112):
        X = {d: [r for r in R if int(r['cfg']['mk']) == mk and r['cfg']['step'] == '1' and r['data'] == d] for d in ('urand', 'zero')}
        zr, z2 = bygpu(X['zero'], agg(rate)), bygpu(X['zero'], agg(r2))
        for d in ('urand', 'zero'):
            Y = X[d]
            body.append([mk, d, F(bygpu(Y, cw(-1, 0))), F(bygpu(Y, cw(0, .3))), F(bygpu(Y, cw(2, 10))), F(ratio(bygpu(Y, agg(rate)), zr), '%.3f'),
                         F(ratio(bygpu(Y, agg(r2)), z2), '%.3f'), f"{sum(r['reasons'] != '0x0' for r in Y)}/{len(Y)}"])
    table(['mk', 'data', 'background clock, last 1 ms before step', 'step clock 0-0.3', 'step clock 2-10', 'step speed urand/zero', 'first 2 ms urand/zero', 'rows with 0x4'], body)
    print('\nBackground alone (step = 0): clock by window (ms after the background starts)\n')
    body = []
    for mk in (96, 112):
        for d in ('urand', 'zero'):
            Y = [r for r in R if int(r['cfg']['mk']) == mk and r['cfg']['step'] == '0' and r['data'] == d]
            mw = lambda x, y: lambda r: wmed(r, r['ph_start_ms'][1] + x, r['ph_start_ms'][1] + y)
            body.append([mk, d] + [F(bygpu(Y, mw(a, b))) for a, b in [(0, 10), (30, 40), (60, 100), (200, 300), (400, 500), (700, 800)]]
                        + [F(bygpu(Y, lambda r: flag4(r, r['ph_start_ms'][1], r['ph_end_ms'][1] + 300) - r['ph_start_ms'][1])), f"{sum(r['reasons'] != '0x0' for r in Y)}/{len(Y)}"])
    table(['mk', 'data', '0-10', '30-40', '60-100', '200-300', '400-500', '700-800', 'first 0x4 ms', 'rows with 0x4'], body)

if __name__ == '__main__':
    p2(); w3a(); l3(); w3b()
