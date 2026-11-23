"""Below the ridge (B200, bf16): what limits kernel/ridge/ridge.cu arm opt at I = 128-192. results/ridge_below.md.

Data and job: see ridge_below_data.py (LM_DATA, JOB_<SET>).
Per key: median over the rounds of a board; tables give median [min, max] over boards.
  cycles per 16 KB tile (per stream SM) = n x 16384 B x f / (bytes per s)   (f = probe clock of the row)
  ns per tile = the same time in ns.
Sets:
  below_n   (build/ridge/ridge): SM-count sweep n = 8-148, naive I = 0 (TMA only), opt I = 128 / 192; zero (no cap)
            and urand.
  below_ab  (build/ridge/ridge) and belowb (build/ridge/producer_variants, kernel/ridge/producer_variants.cu): A/B rows (same keys),
            heater rows (n = 32 stream SMs + h heater SMs that run MMA only, no HBM), producer variants pv:
            0 = P0 (ridge.cu), 1 = PT (stop test once per 16 tiles), 2 = PH (two 8 KB TMA boxes), 3 = P1D (1-D bulk
            copy), 4 / 5 / 6 = D6 / D3 / D1 (at most 6 / 3 / 1 loads in flight).
Usage (from analysis/):
  python ridge_below.py n       the SM-count sweep (below_n)
  python ridge_below.py b       A/B, heater, producer variants (below_ab + belowb)
  python ridge_below.py model   the floor model against the n = 148 urand rows (ridge_arms, below_n, belowb)"""
import collections, glob, json, os, sys
import numpy as np
from ridge_below_data import DIRS, files, jobs

PV = {0: 'P0', 1: 'PT', 2: 'PH', 3: 'P1D', 4: 'D6', 5: 'D3', 6: 'D1'}


def load(kind):
    """Rows by key (board, name, arm, I, data, n, pv, h, hdata) -> list of rows (rounds)."""
    g = collections.defaultdict(list); hangs = 0
    for d in DIRS:
        for f in files(kind, d):
            for l in open(f):
                r = json.loads(l)
                if r.get('hang'): hangs += 1; continue
                g[(r['bus'][5:7], r['name'], r['xarm'], r['I'], r['data'], r['n'], r.get('pv', 0), r.get('h', 0),
                   r.get('hdata', 'zero') if r.get('h', 0) else '-')].append(r)
    return g, hangs


def cyc(r):   # SM cycles per 16 KB tile per stream SM
    return r['n'] * 16384 * r['mhz_true'] * 1e6 / (r['TBs'] * 1e12)


def nst(r): return r['n'] * 16384 / (r['TBs'] * 1e12) * 1e9


FN = {'cyc': cyc, 'ns': nst, 'MHz': lambda r: r['mhz_true'], 'TB/s': lambda r: r['TBs'], 'TFLOP/s': lambda r: r['TFLOPS'],
      'W': lambda r: r['P_W'], 'share4': lambda r: r['share4']}


def boards(g): return sorted({k[0] for k in g})


def per_board(g, sel, f):
    """Per-board medians (over rounds) of FN[f] for the key that matches sel (dict of key fields)."""
    idx = dict(name=1, arm=2, I=3, data=4, n=5, pv=6, h=7, hdata=8)
    out = []
    for b in boards(g):
        rows = [r for k, v in g.items() if k[0] == b and all(k[idx[a]] == x for a, x in sel.items()) for r in v]
        if rows: out.append(float(np.median([FN[f](r) for r in rows])))
    return out


def agg(v, nd=1):
    if not v: return '-'
    return f'{np.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}]' if len(v) > 1 else f'{v[0]:.{nd}f}'


def grid(title, rows, cols, cell):
    print(f'## {title}: median [min, max] over boards\n')
    print('| | ' + ' | '.join(c for c, _ in cols) + ' |'); print('|---' * (len(cols) + 1) + '|')
    for lab, rs in rows: print(f'| {lab} | ' + ' | '.join(cell(rs, cs) for _, cs in cols) + ' |')
    print()


STREAMS = (('naive', '0'), ('opt', '128'), ('opt', '192'))


def mode_n():
    g, hangs = load('below_n')
    print(f'# below_n (job {jobs("below_n")}): boards {", ".join(boards(g))}, hangs {hangs}\n')
    ns = sorted({k[5] for k in g})
    cols = [(f'n={n}', dict(n=n)) for n in ns]
    for d in ('zero', 'urand'):
        rows = [(f'{a} I={I}', dict(arm=a, I=I, data=d)) for a, I in STREAMS]
        for f, nd in (('cyc', 0), ('ns', 0), ('TB/s', 2), ('MHz', 0), ('W', 0), ('share4', 1)):
            grid(f'{f}, {d} data', rows, cols, lambda rs, cs: agg(per_board(g, {**rs, **cs}, f), nd))


def mode_b():
    ga, ha = load('below_ab'); gb, hb = load('belowb')
    print(f'# below_ab + belowb (job {jobs("belowb")}): boards {", ".join(boards(gb))}, hangs {ha + hb}\n')
    # A/B: same keys, ridge (below_ab) against below pv = 0, h = 0 (belowb_ab)
    print('## A/B: build/ridge/ridge (below_ab) against build/ridge/producer_variants pv = 0 (belowb_ab), n = 148\n')
    print('| arm | I | data | rate ridge | rate below | below / ridge - 1, % (per board: median [min, max]) | MHz ridge | MHz below |')
    print('|---' * 8 + '|')
    keys = sorted({(k[2], k[3], k[4]) for k in ga}, key=lambda x: (x[1] == 'inf', int(x[1]) if x[1] != 'inf' else 0, x[2]))
    for a, I, d in keys:
        f = 'TFLOP/s' if I != '0' else 'TB/s'
        ra = per_board(ga, dict(arm=a, I=I, data=d), f); rb = per_board(gb, dict(name='belowb_ab', arm=a, I=I, data=d), f)
        diff = [100 * (y / x - 1) for x, y in zip(ra, rb)] if len(ra) == len(rb) else []
        print(f'| {a} | {I} | {d} | {agg(ra, 2 if I == "0" else 0)} | {agg(rb, 2 if I == "0" else 0)} | {agg(diff, 2)} | '
              f'{agg(per_board(ga, dict(arm=a, I=I, data=d), "MHz"), 0)} | {agg(per_board(gb, dict(name="belowb_ab", arm=a, I=I, data=d), "MHz"), 0)} |')
    print()
    # heater: n = 32 stream, h heater SMs
    hk = [('h = 0', dict(h=0, data='zero')), ('h = 58 zero', dict(h=58, hdata='zero', data='zero')),
          ('h = 58 urand', dict(h=58, hdata='urand', data='zero')), ('h = 116 zero', dict(h=116, hdata='zero', data='zero')),
          ('h = 116 urand', dict(h=116, hdata='urand', data='zero')), ('h = 116 urand, stream urand', dict(h=116, hdata='urand', data='urand'))]
    for a, I in STREAMS:
        cols = [(f, f) for f in ('cyc', 'ns', 'MHz', 'W', 'share4')]
        grid(f'Heater: {a} I = {I}, n = 32 stream SMs (stream data zero unless noted)', hk, cols,
             lambda rs, f: agg(per_board(gb, dict(name='belowb_heat', arm=a, I=I, n=32, **rs), f), 0 if f not in ('share4',) else 1))
        # cycles and ns relative to h = 0
        base_c = per_board(gb, dict(name='belowb_heat', arm=a, I=I, n=32, h=0, data='zero'), 'cyc')
        base_n = per_board(gb, dict(name='belowb_heat', arm=a, I=I, n=32, h=0, data='zero'), 'ns')
        print(f'Relative to h = 0 ({a} I = {I}), %: ' + '; '.join(
            f'{lab}: cycles {agg([100 * (x / y - 1) for x, y in zip(per_board(gb, dict(name="belowb_heat", arm=a, I=I, n=32, **rs), "cyc"), base_c)], 1)}, '
            f'ns {agg([100 * (x / y - 1) for x, y in zip(per_board(gb, dict(name="belowb_heat", arm=a, I=I, n=32, **rs), "ns"), base_n)], 1)}'
            for lab, rs in hk[1:]) + '\n')
    # producer variants
    for n, d in ((32, 'zero'), (148, 'urand')):
        rows = [(PV[v], dict(pv=v)) for v in sorted(PV)]
        cols = [(f'{a} I={I}', dict(arm=a, I=I)) for a, I in STREAMS]
        sel = dict(name='belowb_prod', n=n, data=d)
        grid(f'Producer variants: cycles per tile, n = {n}, {d}', rows, cols, lambda rs, cs: agg(per_board(gb, {**sel, **rs, **cs}, 'cyc'), 0))
        grid(f'Producer variants: ns per tile, n = {n}, {d}', rows, cols, lambda rs, cs: agg(per_board(gb, {**sel, **rs, **cs}, 'ns'), 0))
        grid(f'Producer variants: SM clock MHz, n = {n}, {d}', rows, cols, lambda rs, cs: agg(per_board(gb, {**sel, **rs, **cs}, 'MHz'), 0))

        def rel(rs, cs):
            x = per_board(gb, {**sel, **rs, **cs}, 'TB/s'); y = per_board(gb, {**sel, 'pv': 0, **cs}, 'TB/s')
            return agg([100 * (p / q - 1) for p, q in zip(x, y)], 1) if len(x) == len(y) else '-'
        grid(f'Producer variants: rate / P0 - 1, %, n = {n}, {d}', rows, cols, rel)


def mode_model():
    """Floor model: cycles per tile = max(T_floor, T_roof), T_roof = max(T_hbm, T_mma) (the roofline at the row clock in
    cycles), T_hbm = 16384 n f / BW, T_mma = 2 I (I / 64 MMAs of 128 cycles).
    T_floor: the n = 32 zero rows of below_n (per board; the rows that are the farthest from HBM saturation and the cap).
    BW: the I = 0 zero row at n = 148 of below_n (per board)."""
    g, _ = load('below_n')
    print('# Floor model: cycles per tile = max(T_floor, T_roof), T_roof = max(16384 n f / BW, 2 I)\n')
    print('T_floor = cycles per tile of the same arm and I at n = 32, zero data (below_n). BW = naive I = 0, zero, n = 148.\n')
    print('| arm | I | n | data | T_floor | MHz | T_hbm | T_roof | model cycles | measured cycles | model share of the roofline at the row clock, % | measured share, % |')
    print('|---' * 12 + '|')
    for a, I in STREAMS[1:]:
        for n in (64, 96, 128, 148):
            for d in ('zero', 'urand'):
                tf = per_board(g, dict(arm=a, I=I, n=32, data='zero'), 'cyc')
                bw = per_board(g, dict(arm='naive', I='0', n=148, data='zero'), 'TB/s')
                f = per_board(g, dict(arm=a, I=I, n=n, data=d), 'MHz'); c = per_board(g, dict(arm=a, I=I, n=n, data=d), 'cyc')
                if not (tf and bw and f and c) or not (len(tf) == len(bw) == len(f) == len(c)): continue
                th = [16384 * n * fi * 1e6 / (bi * 1e12) for fi, bi in zip(f, bw)]
                tr = [max(x, 2 * int(I)) for x in th]
                mc = [max(x, y) for x, y in zip(tf, tr)]
                print(f'| {a} | {I} | {n} | {d} | {agg(tf, 0)} | {agg(f, 0)} | {agg(th, 0)} | {agg(tr, 0)} | {agg(mc, 0)} | {agg(c, 0)} | '
                      f'{agg([100 * y / x for x, y in zip(mc, tr)], 1)} | {agg([100 * y / x for x, y in zip(c, tr)], 1)} |')
    print()


if __name__ == '__main__':
    {'n': mode_n, 'b': mode_b, 'model': mode_model}[sys.argv[1] if len(sys.argv) > 1 else 'n']()
