"""G1 k: kappa per window from DIRECT MMA counts (nomerge windows; no clock x n assumption). Set k, job 24633.
One 1.2 s burst at n = 96..148 (multiples of 8), urand and zero. Window rate = batches / window length.
kappa = slope of log(rate) vs log(n) per board, urand, n >= 104 (sustained limit active from 104 up). Zero rows: should give ~1.
Also: urand/zero rate per n and window (the cap loss at that n), and the window clock."""
import collections
import numpy as np
from lmdata import load, wmed, bygpu, ratio, F, table, h2

W = [('0-40', 1, 40), ('40-400', 2, 360), ('400-1200', 3, 800)]

def main():
    R = load('k'); ns = sorted({r['nA'] for r in R})
    rate = lambda d, n, i, L: bygpu([r for r in R if r['nA'] == n and r['data'] == d], lambda r: r['ph_batches'][i] / L)
    h2('Cap loss per n and window: 1 - rate(urand) / rate(zero), % ; clock (MHz, urand)')
    body = []
    for n in ns:
        row = [n]
        for w, i, L in W:
            row.append(F({g: 100 * (1 - v) for g, v in ratio(rate('urand', n, i, L), rate('zero', n, i, L)).items()}, '%.1f'))
        for w, i, L in W:
            row.append(F(bygpu([r for r in R if r['nA'] == n and r['data'] == 'urand'], lambda r, i=i: wmed(r, r['ph_start_ms'][i], r['ph_start_ms'][i + 1]))))
        body.append(row)
    table(['nA'] + [f'loss {w} ms' for w, _, _ in W] + [f'MHz {w} ms' for w, _, _ in W], body)

    h2('kappa per window (fit over n >= 104 per board; median [min, max] over boards)')
    body = []
    for d in ('urand', 'zero'):
        for w, i, L in W:
            per = collections.defaultdict(dict)
            for n in ns:
                if n < 104: continue
                for g, v in rate(d, n, i, L).items(): per[g][n] = v
            kap = {g: float(np.polyfit(np.log(sorted(x)), np.log([x[k] for k in sorted(x)]), 1)[0]) for g, x in per.items() if len(x) >= 4}
            body.append([d, w, F(kap, '%.3f'), len(kap)])
    table(['data', 'window ms', 'kappa', 'boards'], body)
    print('\nPrediction (written before the run): kappa 0.55-0.58 at 400-1200 ms; 40-400 ms unknown. Zero data should give ~1.')

if __name__ == '__main__': main()
