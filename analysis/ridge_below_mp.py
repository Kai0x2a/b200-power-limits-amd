"""Experiment mp (phase C of results/ridge_below.md): more than one producer per SM. results/ridge_below_mp.md.
Kernel: build/ridge/producer_threads = kernel/ridge/producer_threads.cu (producer_variants.cu + np = producers per CTA, cps = CTAs per SM, ns = ring slots per CTA).
Reference: build/ridge/producer_variants (set bxmp_ref). Data: data/ridge/ (set LM_DATA=<dir>[:<dir>] to read other directories).
Cycles per tile per SM = n x 16384 B x f / (bytes per s), f = probe clock of the row (all CTAs of the SM counted).
Tables: median [min, max] over boards (per-board median over rounds first).
Usage (from analysis/):  python ridge_below_mp.py"""
import collections, glob, json, os
import numpy as np

from ridge_below_data import DIRS, files, jobs   # LM_DATA, JOB_<SET>
CONDS = [('n=32 zero', 32, 'zero'), ('n=148 zero', 148, 'zero'), ('n=148 urand', 148, 'urand')]


def load(kind):
    g = collections.defaultdict(list); hangs = 0
    for d in DIRS:
        for f in files(kind, d):
            for l in open(f):
                r = json.loads(l)
                if r.get('hang'): hangs += 1; continue
                g[(r['bus'][5:7], r['name'], r['xarm'], r['I'], r['data'], r['n'], r.get('np', 1), r.get('cps', 0), r.get('ns', 12))].append(r)
    return g, hangs


FN = {'cyc': lambda r: r['n'] * 16384 * r['mhz_true'] * 1e6 / (r['TBs'] * 1e12), 'MHz': lambda r: r['mhz_true'],
      'TB/s': lambda r: r['TBs'], 'TFLOP/s': lambda r: r['TFLOPS'], 'W': lambda r: r['P_W'], 'share4': lambda r: r['share4'],
      'cps_min': lambda r: r['cps_min'], 'cps_max': lambda r: r['cps_max'], 'bal': lambda r: r['bal']}
IDX = dict(name=1, arm=2, I=3, data=4, n=5, np=6, cps=7, ns=8)


def per_board(g, sel, f):
    out = []
    for b in sorted({k[0] for k in g}):
        rows = [r for k, v in g.items() if k[0] == b and all(k[IDX[a]] == x for a, x in sel.items()) for r in v]
        if rows: out.append(float(np.median([FN[f](r) for r in rows])))
    return out


def agg(v, nd=0):
    if not v: return '-'
    return f'{np.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}]' if len(v) > 1 else f'{v[0]:.{nd}f}'


def rate(I): return 'TB/s' if I == '0' else 'TFLOP/s'


def main():
    g, h1 = load('bxmp'); gr, h2 = load('bxmp_ref')
    bd = sorted({k[0] for k in g})
    print(f'# mp: job {jobs("bxmp")}, boards {", ".join(bd)}, hangs {h1 + h2}\n')
    # A/B
    print('## A/B: bxmp_ab (build/ridge/producer_threads, defaults) against bxmp_ref (build/ridge/producer_variants pv = 0), n = 148\n')
    print('| arm | I | data | rate ref | rate mp | mp / ref - 1, % per board: median [min, max] | MHz ref | MHz mp |')
    print('|---' * 8 + '|')
    for a, I in (('naive', '0'), ('opt', '128'), ('opt', '192')):
        for d in ('urand', 'zero'):
            f = rate(I); nd = 2 if I == '0' else 0
            x = per_board(gr, dict(name='bxmp_ref', arm=a, I=I, data=d), f); y = per_board(g, dict(name='bxmp_ab', arm=a, I=I, data=d), f)
            diff = [100 * (q / p - 1) for p, q in zip(x, y)] if len(x) == len(y) else []
            print(f'| {a} | {I} | {d} | {agg(x, nd)} | {agg(y, nd)} | {agg(diff, 2)} | {agg(per_board(gr, dict(name="bxmp_ref", arm=a, I=I, data=d), "MHz"))} | '
                  f'{agg(per_board(g, dict(name="bxmp_ab", arm=a, I=I, data=d), "MHz"))} |')
    print()
    streams = (('naive', '0'), ('opt', '128'), ('opt', '192'))
    # Variant A
    for a, I in streams:
        print(f'## Variant A (two producer threads in one CTA): {a} I = {I}, 12 slots, 1 CTA per SM\n')
        for f, nd, t in (('cyc', 0, 'cycles per tile per SM'), ('MHz', 0, 'SM clock, MHz'), (rate(I), 2 if I == '0' else 0, 'rate'), ('W', 0, 'power, W')):
            print(f'{t}:\n'); print('| | ' + ' | '.join(c for c, _, _ in CONDS) + ' |'); print('|---' * (len(CONDS) + 1) + '|')
            for npn in (1, 2):
                print(f'| np={npn} | ' + ' | '.join(agg(per_board(g, dict(name='bxmp_a', arm=a, I=I, np=npn, n=n, data=d), f), nd) for _, n, d in CONDS) + ' |')
            print()
        print('np = 2 against np = 1, per board, %: ' + '; '.join(
            f'{c}: cycles {agg([100 * (q / p - 1) for p, q in zip(per_board(g, dict(name="bxmp_a", arm=a, I=I, np=1, n=n, data=d), "cyc"), per_board(g, dict(name="bxmp_a", arm=a, I=I, np=2, n=n, data=d), "cyc"))], 1)}'
            f', rate {agg([100 * (q / p - 1) for p, q in zip(per_board(g, dict(name="bxmp_a", arm=a, I=I, np=1, n=n, data=d), rate(I)), per_board(g, dict(name="bxmp_a", arm=a, I=I, np=2, n=n, data=d), rate(I)))], 1)}'
            for c, n, d in CONDS) + '\n')
    # Variant B
    cfgs = {'naive': [(1, 12, 1), (1, 6, 1), (2, 6, 1), (2, 6, 2)], 'opt': [(1, 12, 1), (1, 8, 1), (1, 4, 1), (2, 4, 1), (2, 4, 2)]}
    for a, I in streams:
        print(f'## Variant B (cps CTAs per SM, ns slots per CTA, np producers per CTA): {a} I = {I}\n')
        for f, nd, t in (('cyc', 0, 'cycles per tile per SM (all CTAs of the SM)'), ('MHz', 0, 'SM clock, MHz'), (rate(I), 2 if I == '0' else 0, 'rate'), ('W', 0, 'power, W')):
            print(f'{t}:\n'); print('| cps / ns / np | in flight per SM | ' + ' | '.join(c for c, _, _ in CONDS) + ' |'); print('|---' * (len(CONDS) + 2) + '|')
            for cps, ns, npn in cfgs[a]:
                print(f'| {cps} / {ns} / {npn} | {cps * ns} | ' + ' | '.join(agg(per_board(g, dict(name='bxmp_b', arm=a, I=I, cps=cps, ns=ns, np=npn, n=n, data=d), f), nd) for _, n, d in CONDS) + ' |')
            print()
        print('CTAs with traffic per active SM (cps_min / cps_max, min and max over all boards), and bytes balance of the two CTAs (bal, median): ', end='')
        parts = []
        for cps, ns, npn in cfgs[a]:
            lo = per_board(g, dict(name='bxmp_b', arm=a, I=I, cps=cps, ns=ns, np=npn), 'cps_min'); hi = per_board(g, dict(name='bxmp_b', arm=a, I=I, cps=cps, ns=ns, np=npn), 'cps_max')
            bl = per_board(g, dict(name='bxmp_b', arm=a, I=I, cps=cps, ns=ns, np=npn), 'bal')
            parts.append(f'cps={cps} ns={ns} np={npn}: {min(lo):.0f} / {max(hi):.0f}' + (f', bal {agg(bl, 3)}' if cps == 2 else ''))
        print('; '.join(parts) + '\n')
    # n = 148 urand against the default
    print('## n = 148 urand (the cap): rate against the default (np = 1, 1 CTA, 12 slots, bxmp_a np=1), per board %\n')
    print('| arm | I | variant | rate | rate vs default, % | MHz | W | cycles per tile |'); print('|---' * 8 + '|')
    for a, I in streams:
        f = rate(I); nd = 2 if I == '0' else 0
        base = per_board(g, dict(name='bxmp_a', arm=a, I=I, np=1, n=148, data='urand'), f)
        rows = [('np=2', dict(name='bxmp_a', np=2))] + [(f'cps={c} ns={s} np={p}', dict(name='bxmp_b', cps=c, ns=s, np=p)) for c, s, p in cfgs[a]]
        for lab, sel in rows:
            sel = dict(sel, arm=a, I=I, n=148, data='urand'); x = per_board(g, sel, f)
            print(f'| {a} | {I} | {lab} | {agg(x, nd)} | {agg([100 * (q / p - 1) for p, q in zip(base, x)], 1) if len(x) == len(base) else "-"} | '
                  f'{agg(per_board(g, sel, "MHz"))} | {agg(per_board(g, sel, "W"))} | {agg(per_board(g, sel, "cyc"))} |')
    print()


if __name__ == '__main__':
    main()
