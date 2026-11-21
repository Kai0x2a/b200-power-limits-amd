"""X1: same 10 % duty cycle at four burst lengths (1/9, 10/90, 100/900, 500/4500 ms), n = 148. Set p3.
Per burst after the first 1 s: first-ms clock, 2-10 ms clock, last-quarter clock; TFLOPS inside bursts; launch power (energy counter)."""
import numpy as np
from lmdata import load, wmed, heavy, FL_B, F, table, h2

if __name__ == '__main__':
    h2('X1 (P3): 10 % duty cycle, different burst length; per-burst clock (MHz), median over bursts after 1 s')
    R = load('p3'); body = []
    for on in (1, 10, 100, 500):
        for d in ('urand', 'zero'):
            X = [r for r in R if int(r['cfg']['on']) == on and r['data'] == d]
            per = {}
            for r in X:
                hv = [i for i in heavy(r) if r['ph_start_ms'][i] > 1000]; s = lambda i: r['ph_start_ms'][i]; e = lambda i: r['ph_end_ms'][i]
                per.setdefault(r['gpu'], []).append((np.nanmedian([wmed(r, s(i), s(i) + min(1, on)) for i in hv]),
                    np.nanmedian([wmed(r, s(i) + 2, s(i) + 10) for i in hv]) if on >= 10 else np.nan,
                    np.nanmedian([wmed(r, e(i) - on / 4, e(i)) for i in hv]),
                    sum(r['ph_batches'][i] for i in hv) * FL_B / (len(hv) * on * 1e-3) * 1e-12, r['P_W_counter']))
            m = {g: np.nanmedian(v, axis=0) for g, v in per.items()}
            body.append([f'{on}/{9 * on}', d] + [F({g: v[j] for g, v in m.items()}) for j in range(5)] + [len(X)])
    table(['on/off ms', 'data', 'first ms', '2-10 ms', 'last quarter', 'TFLOPS in bursts', 'launch W (counter)', 'launches'], body)
