"""Ridge curve with one and two producer threads (follow-up of results/ridge_below_mp.md).

Sets: bxmp_ridge (build/ridge/producer_threads: opt at I = 128-512 with np = 1 and np = 2, naive I = 0 / inf anchors) and
below_ridgeref (build/ridge/ridge, the same keys without np), same job, same boards, n = 148, urand / zero pairs.
Data and job: see ridge_below_data.py (LM_DATA, JOB_<SET>).
Per key: median over the rounds of a board; tables give median [min, max] over boards.
  roofline at the row clock = min(I x BW, 148 x 8192 FLOP per cycle x f)   (8192 = one M128 N256 K16 bf16 MMA / 128 cycles)
  BW = the naive I = 0 zero row of below_ridgeref of the same board (TB/s), f = the probe clock of the row.
  A/B gate: bxmp_ridge np = 1 against below_ridgeref, per board within 1 %, before the np = 2 rows are used.
  A/B repeat (job 25155): sets bxmp_rrza / below_rrza / bxmp_rrzb / below_rrzb (binaries alternate by set), opt zero at
  I = 256-384, 3 rounds each; mp rows np = 1 against ridge.cu, per board.
Usage (from analysis/): python ridge_below_rr.py [rrz]"""
import collections, json
import numpy as np
from ridge_below_data import files, jobs

TPC = 148 * 8192   # FLOP per SM-clock cycle of the chip (tensor peak)
IS = ('128', '192', '256', '320', '384', '512')


def load(kind):
    g = collections.defaultdict(list); hangs = 0
    for f in files(kind):
        for l in open(f):
            r = json.loads(l)
            if r.get('hang'): hangs += 1; continue
            g[(r['bus'][5:7], r['xarm'], r['I'], r['data'], r.get('np', 0) if kind == 'bxmp_ridge' else 0)].append(r)
    return g, hangs


def boards(g): return sorted({k[0] for k in g})


def med(g, b, a, I, d, np_, f):
    v = [f(r) for r in g.get((b, a, I, d, np_), [])]
    return float(np.median(v)) if v else None


def agg(v, nd=1):
    v = [x for x in v if x is not None]
    if not v: return '-'
    return f'{np.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}]' if len(v) > 1 else f'{v[0]:.{nd}f}'


RATE = lambda r: r['TFLOPS']; MHZ = lambda r: r['mhz_true']; TBS = lambda r: r['TBs']; W = lambda r: r['P_W']


def main():
    gm, hm = load('bxmp_ridge'); gr, hr = load('below_ridgeref')
    bs = [b for b in boards(gr) if b in boards(gm)]
    print(f'# bxmp_ridge + below_ridgeref (job {jobs("bxmp_ridge")} / {jobs("below_ridgeref")}): boards {", ".join(bs)}, hangs {hm + hr}\n')
    bw = {b: med(gr, b, 'naive', '0', 'zero', 0, TBS) for b in bs}
    print(f'BW (naive I = 0 zero, below_ridgeref), TB/s: {agg(list(bw.values()), 2)}\n')
    print('## A/B: bxmp_ridge np = 1 against below_ridgeref (build/ridge/ridge), rate / ref - 1, % (median [min, max] over boards)\n')
    print('| arm | I | urand | zero |'); print('|---|---|---|---|')
    keys = [('opt', I, 1) for I in IS] + [('naive', '0', 1), ('naive', 'inf', 1)]   # bxmp rows carry np = 1 by default
    worst = 0.0
    for a, I, npk in keys:
        f = TBS if I == '0' else RATE; cells = []
        for d in ('urand', 'zero'):
            v = []
            for b in bs:
                x, y = med(gm, b, a, I, d, npk, f), med(gr, b, a, I, d, 0, f)
                if x is not None and y: v.append(100 * (x / y - 1)); worst = max(worst, abs(v[-1]))
            cells.append(agg(v, 2))
        print(f'| {a} | {I} | {cells[0]} | {cells[1]} |')
    print(f'\nLargest per-board |difference|: {worst:.2f} % (gate: 1 %): {"PASS" if worst < 1 else "FAIL"}\n')
    for d in ('urand', 'zero'):
        print(f'## opt, {d} data: ridge.cu (ref), np = 1 and np = 2 (bxmp_ridge)\n')
        print('| I | rate ref, TFLOP/s | rate np=1 | rate np=2 | np=2 / np=1 - 1, % | MHz ref | MHz np=1 | MHz np=2 | '
              '% of roofline at clock: ref | np=1 | np=2 | W np=1 | W np=2 |')
        print('|---' * 13 + '|')
        for I in IS:
            def share(g, npk):
                out = []
                for b in bs:
                    x, f = med(g, b, 'opt', I, d, npk, RATE), med(g, b, 'opt', I, d, npk, MHZ)
                    if x is None: continue
                    roof = min(int(I) * bw[b], TPC * f * 1e6 / 1e12)
                    out.append(100 * x / roof)
                return out
            rel = []
            for b in bs:
                x, y = med(gm, b, 'opt', I, d, 2, RATE), med(gm, b, 'opt', I, d, 1, RATE)
                if x is not None and y: rel.append(100 * (x / y - 1))
            col = lambda g, npk, f, nd: agg([med(g, b, 'opt', I, d, npk, f) for b in bs], nd)
            print(f'| {I} | {col(gr, 0, RATE, 0)} | {col(gm, 1, RATE, 0)} | {col(gm, 2, RATE, 0)} | {agg(rel, 1)} | '
                  f'{col(gr, 0, MHZ, 0)} | {col(gm, 1, MHZ, 0)} | {col(gm, 2, MHZ, 0)} | '
                  f'{agg(share(gr, 0), 1)} | {agg(share(gm, 1), 1)} | {agg(share(gm, 2), 1)} | {col(gm, 1, W, 0)} | {col(gm, 2, W, 0)} |')
        print()


def rrz():
    g = collections.defaultdict(list); hangs = 0
    for kind in ('bxmp_rrza', 'below_rrza', 'bxmp_rrzb', 'below_rrzb'):
        for f in files(kind):
            for l in open(f):
                r = json.loads(l)
                if r.get('hang'): hangs += 1; continue
                g[(r['I'], r['bus'][5:7], 'mp' if kind.startswith('bx') else 'ref')].append(r['TFLOPS'])
    bs = sorted({k[1] for k in g})
    print(f'# A/B repeat (job {jobs("bxmp_rrza")}): opt zero, mp np = 1 / ridge.cu - 1, % per board (median over 6 rows each); hangs {hangs}\n')
    print('| I | ' + ' | '.join(bs) + ' |'); print('|---' * (len(bs) + 1) + '|')
    worst = 0.0
    for I in ('256', '320', '384'):
        d = [100 * (np.median(g[(I, b, 'mp')]) / np.median(g[(I, b, 'ref')]) - 1) for b in bs]; worst = max([worst] + [abs(x) for x in d])
        print(f'| {I} | ' + ' | '.join(f'{x:.2f}' for x in d) + ' |')
    print(f'\nLargest per-board |difference|: {worst:.2f} % (gate: 1 %): {"PASS" if worst < 1 else "FAIL"}')
    print('\nRows in file order (TFLOP/s; the first rows of a board are low: warm-up):\n')
    for I in ('256', '320', '384'):
        for b in bs:
            print(f'I = {I}, {b}: mp {[round(x) for x in g[(I, b, "mp")]]}, ref {[round(x) for x in g[(I, b, "ref")]]}')


if __name__ == '__main__':
    import sys
    rrz() if sys.argv[1:] == ['rrz'] else main()
