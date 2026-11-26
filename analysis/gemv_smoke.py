"""GEMV light work: the two tests of results/gemv_smoke.md (job lorvm, 2 B200 of a cloud VM; JOB_GV=<job> to change).

Test 1 (codegen check of the MMA loop). Files ab<A|B><i>_<job>_r<rank>.jsonl: A = build/burst (GEMV commit), B = burst from
653c5c9 (before it). Rows t2a n=148 pat=G50,H100,G150 gap=sparse, data urand and zero, 6 rounds, interleaved A/B per GPU.
Per GPU and binary: MMA TFLOP/s of the burst phase, the 2-38 ms plateau clock and the 90-100 ms clock (all-SM series).
Pass: |B / A - 1| <= 0.5 % for each median.

Test 2 (set gv_smoke). V = GEMV on an 8 GB W (HBM), W = GEMV on a 32 MB W (L2). Units = bytes of W read.
Rested (B=0) rate in GB/s per window; after a 100 ms burst (urand, and the zero-data control): speed = work in window / rested work
in the same window; c = time-mean all-SM clock in window / rested; and (1 - speed) / (1 - c), the share of the clock cut the
GEMV feels. Windows 0-20 / 20-50 / 50-100 ms after the burst (as in set s3, analysis/light_work_vs_clock.py).
HBM reference (set gv_ref, optional): the copy C in the same rested windows and for 1000 ms; copy units = bytes read + written."""
import os
import numpy as np
from lmdata import load, wmed, burst_event, heavy, table, h2

JB = os.environ.get('JOB_GV', 'lorvm')
WIN = [('0-20', 2, 20), ('20-50', 4, 30), ('50-100', 6, 50)]   # (window, phase index after a burst, ms); rested index = i - 1


def wmean(r, a, b):
    """Time-mean all-SM clock over [a, b) ms (work in a window is a time integral, so the clock is averaged the same way)."""
    x = r['tr'][8, 0]; m = (r['t'] >= a) & (r['t'] < b) & (x > 0)
    return float(x[m].mean()) if m.any() else np.nan


def rate(r, i):
    """GB/s of light work in phase i (units per second / 1e9)."""
    return r['ph_light'][i] / ((r['ph_end_ms'][i] - r['ph_start_ms'][i]) * 1e-3) / 1e9


def mr(v): return f'{np.median(v):.4g} [{min(v):.4g}, {max(v):.4g}]' if len(v) else 'n/a'


def test1():
    rows = {b: [r for i in range(1, 7) for r in load(f'ab{b}{i}', JB)] for b in 'AB'}
    if not rows['A']: return
    h2(f'Test 1: MMA loop, new (A) vs old (B) burst binary (job {JB})')
    print('Median [min, max] over launches. TFLOP/s = batches x 64 x 2 x 128 x 256 x 16 / burst seconds. Clocks: all-SM series, MHz.\n')
    body, verdict = [], []
    for g in sorted({r['gpu'] for r in rows['A']}):
        for d in ('urand', 'zero'):
            m = {}
            for b in 'AB':
                sel = [r for r in rows[b] if r['gpu'] == g and r['data'] == d]
                ev = [burst_event(r) for r in sel]
                m[b] = dict(n=len(sel), tf=[e['tf'] for e in ev], plat=[wmed(r, e['a'] + 2, e['a'] + 38) for r, e in zip(sel, ev)],
                            late=[wmed(r, e['a'] + 90, e['a'] + 100) for r, e in zip(sel, ev)])
            for q, name in (('tf', 'TFLOP/s'), ('plat', 'clock 2-38 ms'), ('late', 'clock 90-100 ms')):
                a, b = np.median(m['A'][q]), np.median(m['B'][q]); dd = 100 * (b / a - 1)
                verdict.append(abs(dd) <= 0.5)
                body.append([g, d, name, m['A']['n'], mr(m['A'][q]), m['B']['n'], mr(m['B'][q]), f'{dd:+.2f}', 'PASS' if abs(dd) <= 0.5 else 'FAIL'])
    table(['GPU', 'data', 'quantity', 'n A', 'A (new)', 'n B', 'B (old)', 'B/A - 1 (%)', '<= 0.5 %'], body)
    print(f'\nAll medians within 0.5 %: {all(verdict)}.')


def test2():
    R = load('gv_smoke', JB)
    if not R: return
    gs = sorted({r['gpu'] for r in R})
    h2(f'Test 2: set gv_smoke (job {JB})')
    ref = {g: {} for g in gs}
    try:
        C = [r for r in load('gv_ref', JB) if r['cfg']['X'] == 'C']
    except Exception:
        C = []
    if C:
        print('HBM reference: rested copy (bytes read + written per second), GB/s.\n')
        body = []
        for g in gs:
            cw = [r for r in C if r['gpu'] == g and len(r['ph_kind']) > 3]
            cl = [r for r in C if r['gpu'] == g and len(r['ph_kind']) <= 3]
            for w, i, L in WIN:
                ref[g][w] = float(np.median([rate(r, i - 1) for r in cw]))
            ref[g]['1000'] = float(np.median([rate(r, 1) for r in cl])) if cl else np.nan
            body.append([g] + [mr([rate(r, i - 1) for r in cw]) for _, i, _ in WIN] + [mr([rate(r, 1) for r in cl])])
        table(['GPU', 'C 0-20 ms', 'C 20-50 ms', 'C 50-100 ms', 'C 1000 ms'], body)
    print('\nRested GEMV rate (B=0), GB/s of W read. V share = V rate / rested copy rate in the same window (gv_ref).\n')
    body = []
    for g in gs:
        for X in ('V', 'W'):
            ref0 = [r for r in R if r['gpu'] == g and r['cfg'].get('name') == 'gvs' and r['cfg']['X'] == X and r['cfg']['B'] == '0']
            cells = []
            for w, i, L in WIN:
                v = [rate(r, i - 1) for r in ref0]
                sh = f' ({100 * np.median(v) / ref[g][w]:.0f} %)' if X == 'V' and w in ref[g] else ''
                cells.append(mr(v) + sh)
            cl = [wmean(r, r['ph_start_ms'][1], r['ph_end_ms'][5]) for r in ref0]
            body.append([g, X, len(ref0)] + cells + [mr(cl)])
    table(['GPU', 'GEMV', 'n', '0-20 ms', '20-50 ms', '50-100 ms', 'rested clock MHz'], body)
    print('\nAfter a 100 ms burst on 148 SMs vs rested. speed = work / rested work in the same window; c = clock / rested clock;'
          ' felt = (1 - speed) / (1 - c). Medians over launches.\n')
    body = []
    for g in gs:
        for X in ('V', 'W'):
            gr = [r for r in R if r['gpu'] == g and r['cfg'].get('name') == 'gvs' and r['cfg']['X'] == X]
            ref0 = [r for r in gr if r['cfg']['B'] == '0']
            for d in ('urand', 'zero'):
                sel = [r for r in gr if r['cfg']['B'] == '100' and r['data'] == d]
                if not sel or not ref0: continue
                for w, i, L in WIN:
                    wr = np.median([r['ph_light'][i - 1] for r in ref0]); cr = np.median([wmean(r, r['ph_start_ms'][i - 1], r['ph_end_ms'][i - 1]) for r in ref0])
                    sp = [r['ph_light'][i] / wr for r in sel]; c = [wmean(r, r['ph_start_ms'][i], r['ph_end_ms'][i]) / cr for r in sel]
                    s, cc = float(np.median(sp)), float(np.median(c))
                    felt = f'{(1 - s) / (1 - cc):.2f}' if abs(1 - cc) >= 0.01 else 'n/a (c >= 0.99)'
                    body.append([g, X, d, w, len(sel), mr(sp), mr(c), felt])
    table(['GPU', 'GEMV', 'burst data', 'window', 'n', 'speed', 'clock c', '(1 - speed) / (1 - c)'], body)
    print('\nPlain pattern G50,H100,<X>150 (gvp, gap=sparse): GEMV rate over the 150 ms after the burst, GB/s; urand / zero.\n')
    body = []
    for g in gs:
        for X in ('V', 'W'):
            m = {d: [rate(r, len(r['ph_kind']) - 1) for r in R if r['gpu'] == g and r['cfg'].get('name') == 'gvp' and r['cfg']['X'] == X and r['data'] == d] for d in ('urand', 'zero')}
            if m['urand'] and m['zero']: body.append([g, X, mr(m['urand']), mr(m['zero']), f'{np.median(m["urand"]) / np.median(m["zero"]):.3f}'])
    table(['GPU', 'GEMV', 'urand GB/s', 'zero GB/s', 'urand / zero'], body)


if __name__ == '__main__':
    test1()
    test2()
