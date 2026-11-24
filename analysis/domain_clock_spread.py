"""R2: do the three limiter behaviours act per clock domain or chip-wide? Existing data, no new GPU time.
Series 0-7 of each trace = one tracer SM per clock domain (domain map: kernel/common.cuh DOMS_A / DOMS_B, selected by PCI bus).
Sets: l1 (one 500 ms burst, n = 96..148, 3 GPUs) and wa/w4 + w4long (2 GPUs). n = actual nA.
Per row and domain: clock in 0-0.3, 0.3-1, 2-10, 10-30, 80-380, 430-490 ms after the burst start, and the first-step time
(first t >= 10 ms where the 1 ms-smoothed clock stays >= 20 MHz below its 10-30 ms level for 5 ms).
Reported: spread over the 8 domains (max - min) per row, median per GPU; and whether the same domain is lowest in the dip
on every event of a GPU (a fixed per-domain property) or not (noise)."""
import collections
import numpy as np
from lmdata import load, heavy, smooth, F, table, h2

WIN = [('0-0.3', 0, 0.3), ('0.3-1', 0.3, 1), ('2-10', 2, 10), ('10-30', 10, 30), ('80-380', 80, 380), ('430-490', 430, 490)]

def dom_vals(r):
    a = r['ph_start_ms'][heavy(r)[0]]; t = r['t'] - a; out = {}
    for d in range(8):
        x = r['tr'][d, 0]
        out[d] = {w: float(np.median(x[(t >= lo) & (t < hi) & (x > 0)])) if ((t >= lo) & (t < hi) & (x > 0)).any() else np.nan for w, lo, hi in WIN}
        s = smooth(x, 10); lvl = out[d]['10-30']; ok = (s <= lvl - 20) & (t >= 10) & (t < 500)
        run = np.convolve(ok.astype(int), np.ones(50, int), 'valid') >= 50; i = np.where(run)[0]
        out[d]['t1'] = float(t[i[0]]) if len(i) else np.nan
    return out

def main():
    R = [r for k in ('l1', 'wa') for r in load(k) if r['name'] in ('l1', 'w4', 'w4long') and r['data'] == 'urand']
    by = collections.defaultdict(list)
    for r in R: by[r['nA']].append((r, dom_vals(r)))
    h2('Spread over the 8 domains (max - min, MHz; t1 in ms), median per GPU, then median [min, max] over GPUs')
    cols = [w for w, _, _ in WIN] + ['t1']; body = []
    for n in sorted(by):
        row = [n, len(by[n])]
        for c in cols:
            per = collections.defaultdict(list)
            for r, v in by[n]:
                x = [v[d][c] for d in range(8)]
                if all(xx == xx for xx in x): per[r['gpu']].append(max(x) - min(x))
            row.append(F({g: float(np.median(v)) for g, v in per.items()}, '%.0f' if c != 't1' else '%.1f'))
        body.append(row)
    table(['nA', 'rows'] + [f'{c} spread' for c in cols], body)

    h2('Start dip (0-0.3 ms): is the lowest domain the same on every event of a GPU? (nA >= 128)')
    body = []
    for n in sorted(x for x in by if x >= 128):
        g = collections.defaultdict(list)
        for r, v in by[n]: g[r['gpu']].append(int(np.argmin([v[d]['0-0.3'] for d in range(8)])))
        for gpu, l in sorted(g.items()):
            c = collections.Counter(l); top, k = c.most_common(1)[0]
            body.append([n, gpu, len(l), f'D{top}', f'{k}/{len(l)}', ' '.join(f'D{a}:{b}' for a, b in sorted(c.items()))])
    table(['nA', 'GPU', 'events', 'most often lowest', 'share', 'all'], body)

    h2('Per-domain dip clock 0-0.3 ms at nA = 148, per GPU (median over events, MHz)')
    body = []
    g = collections.defaultdict(list)
    for r, v in by.get(148, []): g[r['gpu']].append([v[d]['0-0.3'] for d in range(8)])
    for gpu, l in sorted(g.items()): body.append([gpu, len(l)] + [f'{x:.0f}' for x in np.median(np.array(l), 0)])
    table(['GPU', 'events'] + [f'D{d}' for d in range(8)], body)

if __name__ == '__main__': main()
