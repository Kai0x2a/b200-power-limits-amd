"""R1: kappa (capped throughput ~ n^kappa) per time window inside one long burst, from existing data (no new GPU time).
Sets: l1 (500 ms, n = 96..148, 3 GPUs), wa/w4 + w4long (500 ms / 2.5 s, 2 GPUs), e1s (1.2 s, n = 104..148, 2 GPUs).
n is the ACTUAL partition size nA (green-context splits round the requested n up to a multiple of 8).

Window throughput = k * nA * clock(window), where clock is the all-SM median clock of the trace and k = MMA batches per SM
per clock cycle. The burst records only one MMA count, so k is checked first: k = batches / (nA * integral of clock) must
be the same constant for every row, urand and zero, within 0.5 %. If it is not, the window values are not valid.
Windows: pre-step 10-30 ms, between the steps 80-380 ms, after the second step 430-490 ms (and 430-1150 ms for e1s / w4long).
kappa = slope of log(window throughput) vs log(nA) over urand rows with nA >= 104, per GPU."""
import collections
import numpy as np
from lmdata import load, heavy, wmed, bygpu, F, stats, table, h2

def rows():
    R = []
    for kind in ('l1', 'wa', 'e1s'):
        for r in load(kind):
            if r['name'] in ('l1', 'w4', 'w4long', 'e1s'): R.append(r)
    return R

def kconst(r):
    i = heavy(r)[0]; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]
    x = r['tr'][8, 0]; m = (r['t'] >= a) & (r['t'] < b) & (x > 0)
    cyc = x[m].mean() * 1e6 * (b - a) * 1e-3          # mean MHz * duration = cycles per SM
    return r['ph_batches'][i] / (r['nA'] * cyc)

WIN = [('10-30', 10, 30), ('80-380', 80, 380), ('430-490', 430, 490), ('430-1150', 430, 1150)]

def main():
    R = rows()
    h2('Check: MMA batches per SM per clock cycle (k) must be constant')
    ks = {(r['name'], r['data']): [] for r in R}
    for r in R: ks[(r['name'], r['data'])].append(kconst(r))
    allk = np.concatenate([np.array(v) for v in ks.values()]); k0 = float(np.median(allk))
    table(['set', 'data', 'rows', 'k median x1e3', 'max |dev| from pooled %'],
          [[s, d, len(v), f'{np.median(v)*1e3:.5f}', f'{np.max(np.abs(np.array(v)/k0-1))*100:.2f}'] for (s, d), v in sorted(ks.items())])
    ok = np.max(np.abs(allk / k0 - 1)) < 0.005
    print(f'\nPooled k = {k0*1e3:.5f}e-3 batches/SM/cycle. Constant within 0.5 %: {"PASS" if ok else "FAIL"}')
    bad = [(r, 100 * (kconst(r) / k0 - 1)) for r in R if abs(kconst(r) / k0 - 1) >= 0.005]
    if bad:
        print(f'Rows outside 0.5 %: {len(bad)} of {len(R)}: ' + ', '.join(f"{r['name']} {r['data']} board {r['gpu']} nA {r['nA']} {d:+.2f} %" for r, d in bad) + '.')
        print('Thus the window values of these rows, and the kappa of the windows that use them, have an error of up to this size.')
        print('The kappa values of the blog come from direct MMA counts per window (mma_per_cycle_by_sm_count.py), which do not need this check.')

    h2('Window clock (MHz) and urand/zero window throughput ratio, by actual n')
    by = collections.defaultdict(list)
    for r in R:
        i = heavy(r)[0]; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]
        for w, lo, hi in WIN:
            if a + hi <= b: by[(r['nA'], w, r['data'])].append(r)
    body = []
    for (n, w, d) in sorted(k for k in by if k[2] == 'urand'):
        lo, hi = next((l, h) for ww, l, h in WIN if ww == w)
        cu = bygpu(by[(n, w, 'urand')], lambda r: wmed(r, r['ph_start_ms'][heavy(r)[0]] + lo, r['ph_start_ms'][heavy(r)[0]] + hi))
        cz = bygpu(by.get((n, w, 'zero'), []), lambda r: wmed(r, r['ph_start_ms'][heavy(r)[0]] + lo, r['ph_start_ms'][heavy(r)[0]] + hi))
        body.append([n, w, F(cu), F(cz), F({g: cu[g] / cz[g] for g in cu if g in cz}, '%.3f'), len(by[(n, w, 'urand')])])
    table(['nA', 'window ms', 'urand MHz', 'zero MHz', 'urand/zero', 'urand rows'], body)

    h2('kappa per window (urand, nA >= 104, fit per GPU over the per-GPU median clock at each nA)')
    out = []
    for w, lo, hi in WIN:
        per = collections.defaultdict(dict)
        for (n, ww, d), rs in by.items():
            if ww != w or d != 'urand' or n < 104: continue
            for g, c in bygpu(rs, lambda r: wmed(r, r['ph_start_ms'][heavy(r)[0]] + lo, r['ph_start_ms'][heavy(r)[0]] + hi)).items():
                per[g][n] = c
        kap = {}
        for g, d in per.items():
            if len(d) >= 3:
                n = np.array(sorted(d)); y = np.log(n * np.array([d[x] for x in n]))
                kap[g] = float(np.polyfit(np.log(n), y, 1)[0])
        out.append([w, F(kap, '%.3f'), ', '.join(f'{g}:{len(per[g])}' for g in sorted(per)), ', '.join(sorted({str(x) for g in per for x in per[g]}, key=int))])
    table(['window ms', 'kappa median [min, max] over GPUs', 'GPU:n points', 'nA used'], out)

if __name__ == '__main__': main()
