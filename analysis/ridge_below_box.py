"""Phase C "box" of results/ridge_below.md: cost per TMA operation against cost per byte. results/ridge_below_box.md.
Data: data/ridge/bxbox*_<job>_r*.jsonl (kernel/ridge/tma_box.cu, harness/sets_box.py). Set LM_DATA=<dir> to read another directory.
Per key: median over the rounds of a board; tables give median [min, max] over boards.
  cycles per 16 KB (per SM) = n x 16384 x f / (bytes per s)   (f = probe clock of the row, rate = TBs)
Usage (from analysis/): python ridge_below_box.py"""
import collections, glob, json, os, sys
import numpy as np

from ridge_below_data import files, jobs   # LM_DATA, JOB_<SET>
BOXES = (32, 64, 128, 256)


def load(kind):
    g = collections.defaultdict(list); bad = collections.Counter()
    for f in files(kind):
        for l in open(f):
            r = json.loads(l)
            if r.get('hang'): bad['hang'] += 1; continue
            if r.get('skip'): bad['skip ' + r['skip']] += 1; continue
            g[(r['bus'][5:7], r['name'], r['xarm'], r['I'], r['data'], r['n'], r.get('box', 128), r.get('pf', 0), r.get('mc', 0))].append(r)
    return g, bad


def cyc(r): return r['n'] * 16384 * r['mhz_true'] * 1e6 / (r['TBs'] * 1e12)


FN = {'cyc': cyc, 'ns': lambda r: cyc(r) / r['mhz_true'] * 1e3, 'MHz': lambda r: r['mhz_true'], 'TB/s': lambda r: r['TBs'],
      'TFLOP/s': lambda r: r['TFLOPS'], 'W': lambda r: r['P_W'], 'share4': lambda r: r['share4']}
IDX = dict(name=1, arm=2, I=3, data=4, n=5, box=6, pf=7, mc=8)


def boards(g): return sorted({k[0] for k in g})


def per_board(g, sel, f):
    out = {}
    for b in boards(g):
        rows = [r for k, v in g.items() if k[0] == b and all(k[IDX[a]] == x for a, x in sel.items()) for r in v]
        if rows: out[b] = float(np.median([FN[f](r) for r in rows]))
    return out


def agg(d, nd=1):
    v = list(d.values()) if isinstance(d, dict) else d
    if not v: return '-'
    return f'{np.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}]' if len(v) > 1 else f'{v[0]:.{nd}f}'


def rel(a, b):   # per-board % difference a / b - 1
    return {k: 100 * (a[k] / b[k] - 1) for k in a if k in b}


def table(head, rows):
    print('| ' + ' | '.join(head) + ' |'); print('|---' * len(head) + '|')
    for r in rows: print('| ' + ' | '.join(r) + ' |')
    print()


ARMS = (('naive', '0'), ('opt', '128'), ('opt', '192'))
lab = lambda a, I: f'{a} I={I}'


def main():
    g, bad = load('bxbox'); print(f'# bxbox (job {jobs("bxbox")}): boards {", ".join(boards(g))}; dropped rows {dict(bad)}\n')
    # ---- part 1: box sweep at n = 32 zero
    print('## Part 1: box sweep, n = 32, zero data (no cap): cycles per 16 KB tile, median [min, max] over boards\n')
    rows = []
    for a, I in ARMS:
        rows.append([lab(a, I)] + [agg(per_board(g, dict(name='bxbox', arm=a, I=I, n=32, data='zero', box=b), 'cyc'), 0) for b in BOXES])
    table(['arm'] + [f'box {b} ({"4 x 32" if b == 32 else "2 x 64" if b == 64 else "1 x 128" if b == 128 else "1 x 256, 32 KB slot"})' for b in BOXES], rows)
    for f, nd in (('ns', 0), ('MHz', 0), ('W', 0)):
        print(f'{f}:'); table(['arm'] + [f'box {b}' for b in BOXES],
            [[lab(a, I)] + [agg(per_board(g, dict(name='bxbox', arm=a, I=I, n=32, data='zero', box=b), f), nd) for b in BOXES] for a, I in ARMS])
    print('### Fit: cycles per 16 KB = a x (boxes per 16 KB) + b (per board, then median [min, max]); x = 4, 2, 1, 0.5 (boxes 32, 64, 128, 256)\n')
    rows = []
    for a, I in ARMS:
        for lbl, bs in (('4 points (32-256)', BOXES), ('3 points (32-128)', BOXES[:3])):
            pbs = [per_board(g, dict(name='bxbox', arm=a, I=I, n=32, data='zero', box=b), 'cyc') for b in bs]
            fa, fb, res = {}, {}, {}
            for bd in boards(g):
                if all(bd in p for p in pbs):
                    x = np.array([128 / b for b in bs]); y = np.array([p[bd] for p in pbs]); A = np.vstack([x, np.ones_like(x)]).T
                    (ca, cb), *_ = np.linalg.lstsq(A, y, rcond=None); fa[bd] = ca; fb[bd] = cb; res[bd] = float(np.abs(A @ [ca, cb] - y).max())
            rows.append([lab(a, I), lbl, agg(fa, 1), agg(fb, 0), agg(res, 1)])
    table(['arm', 'fit', 'a: cycles per box', 'b: cycles per 16 KB', 'max residual, cycles'], rows)
    print('### Per-slot model: cycles per slot = a x (boxes per slot) + b_slot (slot = 16 KB for boxes 32-128, 32 KB for box 256); x = 4, 2, 1, 1\n')
    rows = []
    for a, I in ARMS:
        pbs = [per_board(g, dict(name='bxbox', arm=a, I=I, n=32, data='zero', box=b), 'cyc') for b in BOXES]
        fa, fb, res = {}, {}, {}
        for bd in boards(g):
            if all(bd in q for q in pbs):
                x = np.array([4, 2, 1, 1.]); y = np.array([q[bd] * (2 if b == 256 else 1) for q, b in zip(pbs, BOXES)]); A = np.vstack([x, np.ones_like(x)]).T
                (ca, cb), *_ = np.linalg.lstsq(A, y, rcond=None); fa[bd] = ca; fb[bd] = cb; res[bd] = float(np.abs(A @ [ca, cb] - y).max())
        rows.append([lab(a, I), agg(fa, 1), agg(fb, 0), agg(res, 1)])
    table(['arm', 'a: cycles per box', 'b_slot: cycles per slot', 'max residual, cycles'], rows)
    print('### 32 KB box (box 256) against box 128 at n = 32 zero: cycles per 16 KB, difference %\n')
    table(['arm', 'box 256 / box 128 - 1, %'], [[lab(a, I), agg(rel(per_board(g, dict(name='bxbox', arm=a, I=I, n=32, data='zero', box=256), 'cyc'),
        per_board(g, dict(name='bxbox', arm=a, I=I, n=32, data='zero', box=128), 'cyc')), 1)] for a, I in ARMS])
    # ---- n = 148
    for d in ('urand', 'zero'):
        print(f'## n = 148, {d} data (the cap for urand): rate per box size\n')
        for f, nd, key in (('TB/s', 2, 'naive0'), ('TFLOP/s', 0, 'opt')):
            rows = []
            for a, I in ARMS:
                if (a == 'naive') != (key == 'naive0'): continue
                rows.append([lab(a, I)] + [agg(per_board(g, dict(name='bxbox', arm=a, I=I, n=148, data=d, box=b), f), nd) for b in BOXES])
            print(f'{f}:'); table(['arm'] + [f'box {b}' for b in BOXES], rows)
        for f, nd in (('cyc', 0), ('MHz', 0), ('W', 0), ('share4', 2)):
            print(f'{f}:'); table(['arm'] + [f'box {b}' for b in BOXES],
                [[lab(a, I)] + [agg(per_board(g, dict(name='bxbox', arm=a, I=I, n=148, data=d, box=b), f), nd) for b in BOXES] for a, I in ARMS])
        print('rate relative to box 128, %:'); table(['arm'] + [f'box {b}' for b in BOXES],
            [[lab(a, I)] + [agg(rel(per_board(g, dict(name='bxbox', arm=a, I=I, n=148, data=d, box=b), 'TB/s' if a == 'naive' else 'TFLOP/s'),
                per_board(g, dict(name='bxbox', arm=a, I=I, n=148, data=d, box=128), 'TB/s' if a == 'naive' else 'TFLOP/s')), 1) for b in BOXES] for a, I in ARMS])
    # ---- part 2: prefetch
    try: gp, bp = load('bxbox_pf')
    except KeyError: gp = None
    if gp:
        print(f'## Part 2: L2 prefetch (job {jobs("bxbox_pf")}), I = 0; dropped rows {dict(bp)}\n')
        print('Issue rate per SM. cycles per box = cycles per 16 KB / (boxes per 16 KB). Requests are not back-pressured by the SM.\n')
        for n in (8, 32, 148):
            rows = []
            for f, nd in (('cyc', 1), ('ns', 1), ('TB/s', 2), ('MHz', 0), ('W', 0)):
                rows.append([f] + [agg(per_board(gp, dict(name='bxbox_pf', n=n, box=b, pf=1), f), nd) for b in BOXES])
            cpb = [agg({k: v / (128 / b if b != 256 else 0.5) for k, v in per_board(gp, dict(name='bxbox_pf', n=n, box=b, pf=1), 'cyc').items()}, 1) for b in BOXES]
            rows.append(['cycles per box'] + cpb)
            print(f'n = {n} (zero):'); table([''] + [f'box {b}' for b in BOXES], rows)
    # ---- part 3: multicast
    try: gm, bm = load('bxbox_mc')
    except KeyError: gm = None
    if gm:
        print(f'## Part 3: multicast pair, box 64 (job {jobs("bxbox_mc")}); dropped rows {dict(bm)}\n')
        for n, d in ((32, 'zero'), (148, 'urand'), (148, 'zero')):
            rows = []
            for a, I in ARMS:
                f = 'cyc'
                rows.append([lab(a, I), agg(per_board(gm, dict(name='bxbox_mc', arm=a, I=I, n=n, data=d, mc=1), f), 0),
                             agg(per_board(g, dict(name='bxbox', arm=a, I=I, n=n, data=d, box=64), f), 0), agg(per_board(g, dict(name='bxbox', arm=a, I=I, n=n, data=d, box=128), f), 0),
                             agg(per_board(gm, dict(name='bxbox_mc', arm=a, I=I, n=n, data=d, mc=1), 'MHz'), 0), agg(per_board(gm, dict(name='bxbox_mc', arm=a, I=I, n=n, data=d, mc=1), 'W'), 0)])
            print(f'n = {n}, {d}: cycles per 16 KB tile per SM'); table(['arm', 'mc (box 64)', 'no mc box 64', 'no mc box 128', 'MHz mc', 'W mc'], rows)
    # ---- A/B
    try: gr, br = load('bxbox_ref')
    except KeyError: gr = None
    if gr:
        print(f'## A/B: build/ridge/producer_variants (bxbox_ref, job {jobs("bxbox_ref")}) against tma_box at box 128 (bxbox); dropped rows {dict(br)}\n')
        rows = []
        for n, d in ((32, 'zero'), (148, 'urand'), (148, 'zero')):
            for a, I in ARMS:
                f = 'TB/s' if a == 'naive' else 'TFLOP/s'
                x = per_board(gr, dict(name='bxbox_ref', arm=a, I=I, n=n, data=d), f); y = per_board(g, dict(name='bxbox', arm=a, I=I, n=n, data=d, box=128), f)
                rows.append([lab(a, I), f'{n} {d}', agg(x, 2 if f == 'TB/s' else 0), agg(y, 2 if f == 'TB/s' else 0), agg(rel(y, x), 2),
                             agg(per_board(gr, dict(name='bxbox_ref', arm=a, I=I, n=n, data=d), 'MHz'), 0), agg(per_board(g, dict(name='bxbox', arm=a, I=I, n=n, data=d, box=128), 'MHz'), 0)])
        table(['arm', 'n data', 'rate ref', 'rate tma_box', 'tma_box / ref - 1, % (per board)', 'MHz ref', 'MHz tma_box'], rows)


if __name__ == '__main__': main()
