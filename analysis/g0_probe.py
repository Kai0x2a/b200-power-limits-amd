"""G0: overhead of the clock probe (ruler warp). Set g0, job 24634. One knob per part.
(a) hr = all / tracer / none, same 1.2 s burst (windows 0-40, 40-400, 400-1200 ms), n = 148 and 112, urand and zero.
    overhead = batches(arm) / batches(none) - 1 per window, per board. Contention = zero-data overhead; power part = urand - zero.
(b) gap = sparse (tracer FFMA on 8 SMs beside the light work) vs quiet (none), light kinds S, L, C after a 500 ms burst.
(c) ring_us 50 vs 500 at hr=none (cost of the ring writes)."""
import collections
import numpy as np
from lmdata import load, wmed, bygpu, ratio, F, table, h2

W = [('0-40', 1), ('40-400', 2), ('400-1200', 3)]

def main():
    R = load('g0')
    A = [r for r in R if r['name'] == 'g0a']
    h2('(a) MMA overhead of the probe vs no probe, per window: batches(arm) / batches(none) - 1, % (median [min, max] over boards)')
    body = []
    for n in (148, 112):
        for d in ('urand', 'zero'):
            rows = lambda hr: [r for r in A if r['nA'] == n and r['data'] == d and r['hr'] == hr]
            base = {w: bygpu(rows('none'), lambda r, i=i: r['ph_batches'][i]) for w, i in W}
            for hr in ('all', 'tracer'):
                row = [n, d, hr]
                for w, i in W:
                    v = bygpu(rows(hr), lambda r, i=i: r['ph_batches'][i]); row.append(F({g: 100 * (x - 1) for g, x in ratio(v, base[w]).items()}, '%+.2f'))
                cl = {g: x for g, x in bygpu(rows(hr), lambda r: wmed(r, r['ph_start_ms'][2], r['ph_start_ms'][3])).items()}
                c0 = bygpu(rows('none'), lambda r: wmed(r, r['ph_start_ms'][2], r['ph_start_ms'][3]))
                pw = ratio(bygpu(rows(hr), lambda r: r['P_W_counter']), {g: 1 for g in c0})
                p0 = bygpu(rows('none'), lambda r: r['P_W_counter'])
                row += [F({g: cl[g] - c0[g] for g in cl if g in c0}, '%+.1f'), F({g: pw[g] - p0[g] for g in pw if g in p0}, '%+.1f'), len(rows(hr))]
                body.append(row)
    table(['n', 'data', 'probe', '0-40 ms %', '40-400 ms %', '400-1200 ms %', 'clock 40-400 vs none (MHz)', 'launch W vs none', 'rows'], body)
    print('\nContention part = the zero-data rows (no power cap). Power part = urand row minus zero row, same probe and window.')

    h2('(b) Tracer FFMA in the gap: light work done, gap=sparse / gap=quiet - 1, % per window after a 500 ms burst (urand)')
    B = [r for r in R if r['name'] == 'g0b']; body = []
    for x in ('S', 'L', 'C'):
        row = [x]
        for w, i in (('0-20', 2), ('20-50', 4), ('50-100', 6)):
            sp = bygpu([r for r in B if r['cfg']['X'] == x and r['gap'] == 'sparse'], lambda r, i=i: r['ph_light'][i])
            qu = bygpu([r for r in B if r['cfg']['X'] == x and r['gap'] == 'quiet'], lambda r, i=i: r['ph_light'][i])
            row.append(F({g: 100 * (v - 1) for g, v in ratio(sp, qu).items()}, '%+.2f'))
        body.append(row)
    table(['kind', '0-20 ms', '20-50 ms', '50-100 ms'], body)

    h2('(c) Ring writes: 500 ms burst at hr=none, ring_us=50 / ring_us=500 - 1, % (urand)')
    C = [r for r in R if r['name'] == 'g0c']
    a = bygpu([r for r in C if r['cfg']['ring_us'] == '50'], lambda r: r['ph_batches'][1]); b = bygpu([r for r in C if r['cfg']['ring_us'] == '500'], lambda r: r['ph_batches'][1])
    print(f'MMA batches: {F({g: 100 * (v - 1) for g, v in ratio(a, b).items()}, "%+.3f")} %  (boards: {len(a)})')

if __name__ == '__main__': main()
