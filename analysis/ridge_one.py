"""One job for all the ridge numbers (harness/configs.py, sets ridge_one_a/b and bxmp_one_a/b).

ridge_one: build/ridge/ridge (np = 1), opt at I = 128-2048, naive I = 0 / inf, urand / zero, n = 148; n = 96 zero rows.
bxmp_one: build/ridge_bx/mp, opt np = 2 at I = 128-512 (urand / zero), naive I = 0 / inf zero.
The a and b files of a set are the two rounds. Per key: median over the rounds of a board; tables give median [min, max]
over boards. The n = 148 curve (rate, clock, share of the roofline) is ridge.py curve with RIDGE_SET=one.
  roofline at the row clock = min(I x BW, n x 8192 FLOP per cycle x f); BW = the naive I = 0 zero row (same set, board, n).
  measured roofline = min(I x BW, P); P = the naive I = inf zero row (same set, board, n).
Data and job: ridge_below_data.py (LM_DATA, JOB_<SET>).
Usage (from analysis/): python ridge_one.py"""
import collections, json
import numpy as np
from ridge_below_data import files, jobs

IS = ('128', '192', '256', '320', '384', '512')
RATE = lambda r: r['TFLOPS']; MHZ = lambda r: r['mhz_true']; TBS = lambda r: r['TBs']; W = lambda r: r['P_W']


def load(kinds):
    g = collections.defaultdict(list); hangs = 0
    for kind in kinds:
        for f in files(kind):
            for l in open(f):
                r = json.loads(l)
                if r.get('hang'): hangs += 1; continue
                g[(r['bus'][5:7], r['xarm'], r['I'], r['data'], r['n'])].append(r)
    return g, hangs


def med(g, b, a, I, d, n, f):
    v = [f(r) for r in g.get((b, a, I, d, n), [])]
    return float(np.median(v)) if v else None


def agg(v, nd=1):
    v = [x for x in v if x is not None]
    if not v: return '-'
    return f'{np.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}]' if len(v) > 1 else f'{v[0]:.{nd}f}'


def main():
    g1, h1 = load(('ridge_one_a', 'ridge_one_b')); g2, h2 = load(('bxmp_one_a', 'bxmp_one_b'))
    bs = sorted({k[0] for k in g1} & {k[0] for k in g2})
    print(f'# ridge_one + bxmp_one (job {jobs("ridge_one_a")} / {jobs("bxmp_one_a")}): boards {", ".join(bs)}, hangs {h1 + h2}\n')
    rows = collections.Counter(k for g in (g1, g2) for k, v in g.items() for _ in v)
    print(f'Rows per key: {sorted(set(rows.values()))} (2 = one per round)\n')
    bw = {b: med(g1, b, 'naive', '0', 'zero', 148, TBS) for b in bs}
    print(f'BW n = 148 (naive I = 0 zero, ridge_one), TB/s: {agg(list(bw.values()), 2)}; '
          f'bxmp_one I = 0: {agg([med(g2, b, "naive", "0", "zero", 148, TBS) for b in bs], 2)}\n')
    def roof(b, I, f): return min(int(I) * bw[b], 148 * 8192 * f * 1e-6)
    for d in ('urand', 'zero'):
        print(f'## opt, {d} data, n = 148: np = 1 (ridge_one, build/ridge/ridge) and np = 2 (bxmp_one)\n')
        print('| I | rate np=1, TFLOP/s | rate np=2 | np=2 / np=1 - 1, % | MHz np=1 | MHz np=2 | '
              '% of roofline at clock: np=1 | np=2 | W np=1 | W np=2 |')
        print('|---' * 10 + '|')
        for I in IS:
            col = lambda g, f, nd: agg([med(g, b, 'opt', I, d, 148, f) for b in bs], nd)
            rel = [100 * (x / y - 1) for b in bs for x, y in [(med(g2, b, 'opt', I, d, 148, RATE), med(g1, b, 'opt', I, d, 148, RATE))] if x and y]
            def share(g):
                return [100 * x / roof(b, I, f) for b in bs for x, f in [(med(g, b, 'opt', I, d, 148, RATE), med(g, b, 'opt', I, d, 148, MHZ))] if x]
            print(f'| {I} | {col(g1, RATE, 0)} | {col(g2, RATE, 0)} | {agg(rel, 1)} | {col(g1, MHZ, 0)} | {col(g2, MHZ, 0)} | '
                  f'{agg(share(g1), 1)} | {agg(share(g2), 1)} | {col(g1, W, 0)} | {col(g2, W, 0)} |')
        print()
    print('## n = 96, zero data (no cap): opt against the n = 96 roofline min(I BW96, P96) (ridge_one)\n')
    bw96 = {b: med(g1, b, 'naive', '0', 'zero', 96, TBS) for b in bs}; p96 = {b: med(g1, b, 'naive', 'inf', 'zero', 96, RATE) for b in bs}
    print(f'BW96 {agg(list(bw96.values()), 2)} TB/s, P96 {agg(list(p96.values()), 0)} TFLOP/s\n')
    print('| I | rate, TFLOP/s | MHz | % of min(I BW96, P96) | % of the roofline at the row clock |'); print('|---' * 5 + '|')
    for I in IS[:5]:
        x = {b: med(g1, b, 'opt', I, 'zero', 96, RATE) for b in bs}; f = {b: med(g1, b, 'opt', I, 'zero', 96, MHZ) for b in bs}
        s1 = [100 * x[b] / min(int(I) * bw96[b], p96[b]) for b in bs if x[b]]
        s2 = [100 * x[b] / min(int(I) * bw96[b], 96 * 8192 * f[b] * 1e-6) for b in bs if x[b]]
        print(f'| {I} | {agg(list(x.values()), 0)} | {agg(list(f.values()), 0)} | {agg(s1)} | {agg(s2)} |')


if __name__ == '__main__':
    main()
