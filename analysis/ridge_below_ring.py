"""Ring-size sweep (experiment 'ring', results/ridge_below_ring.md). Data: data/ridge/bxring*_<job>_r*.jsonl.
Per key: median over the rounds of a board; tables give median [min, max] over boards.
  cycles per 16 KB tile (per stream SM) = n x 16384 B x f / (bytes per s), f = probe clock of the row (mhz_true).
Model: cycles per tile = max(T_floor, L / S). L is fitted per board from rows below the knee (S = 1, 2, 3): L = cyc x S.
Usage: python ridge_below_ring.py [sweep|ab]"""
import collections, glob, json, os, sys
import numpy as np

from ridge_below_data import DIRS, files, jobs   # LM_DATA, JOB_<SET>
SV = (1, 2, 3, 4, 6, 8, 12)


def load(kind):
    g = collections.defaultdict(list); hangs = 0
    for d in DIRS:
        for f in files(kind, d):
            for l in open(f):
                r = json.loads(l)
                if r.get('hang'): hangs += 1; continue
                g[(r['bus'][5:7], r['name'], r['xarm'], r['I'], r['data'], r['n'], r['stages'])].append(r)
    return g, hangs


def cyc(r): return r['n'] * 16384 * r['mhz_true'] * 1e6 / (r['TBs'] * 1e12)
def nst(r): return r['n'] * 16384 / (r['TBs'] * 1e12) * 1e9
FN = {'cyc': cyc, 'ns': nst, 'MHz': lambda r: r['mhz_true'], 'TB/s': lambda r: r['TBs'], 'TFLOP/s': lambda r: r['TFLOPS'],
      'W': lambda r: r['P_W'], 'share4': lambda r: r['share4']}


def boards(g): return sorted({k[0] for k in g})


def pb(g, f, **sel):
    """per-board medians over rounds; sel keys: name arm I data n s. Returns {board: value}."""
    idx = dict(name=1, arm=2, I=3, data=4, n=5, s=6); out = {}
    for b in boards(g):
        rows = [r for k, v in g.items() if k[0] == b and all(k[idx[a]] == x for a, x in sel.items()) for r in v]
        if rows: out[b] = float(np.median([FN[f](r) for r in rows]))
    return out


def agg(v, nd=0):
    v = list(v.values()) if isinstance(v, dict) else v
    if not v: return '-'
    return f'{np.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}]' if len(v) > 1 else f'{v[0]:.{nd}f}'


# (label, condition name, arm of the row at even s, I)
COND = [('a: n = 32 zero (no cap)', 'bxring_a', 32, 'zero'), ('b: n = 32 urand + heater h = 116 urand', 'bxring_b', 32, 'urand'),
        ('c: n = 148 urand (cap)', 'bxring_c', 148, 'urand')]
ROWS = [('naive I = 0', 'naive', '0'), ('opt I = 128', 'opt', '128'), ('opt I = 192', 'opt', '192')]


def armfor(a, s): return 'KL' if a == 'opt' and s % 2 else a


def fit_L(g, nm, n, d, a, I, ss=(1, 2, 3)):
    """L per board = median over s in ss of cyc * s (rows below the knee); returns {board: L cycles}, {board: L ns}."""
    Lc = collections.defaultdict(list); Ln = collections.defaultdict(list)
    for s in ss:
        c = pb(g, 'cyc', name=nm, arm=armfor(a, s), I=I, n=n, data=d, s=s); t = pb(g, 'ns', name=nm, arm=armfor(a, s), I=I, n=n, data=d, s=s)
        for b in c: Lc[b].append(c[b] * s); Ln[b].append(t[b] * s)
    return {b: float(np.median(v)) for b, v in Lc.items()}, {b: float(np.median(v)) for b, v in Ln.items()}


def mode_sweep():
    g, hangs = load('bxring')
    print(f'# bxring (job {jobs("bxring")}): boards {", ".join(boards(g))}, hangs {hangs}\n')
    for lab, nm, n, d in COND:
        print(f'## Condition {lab}\n')
        for f, nd in (('cyc', 0), ('ns', 0), ('MHz', 0), ('TB/s', 2), ('W', 0)):
            print(f'### {f}\n'); print('| row | ' + ' | '.join(f's={s}' for s in SV) + ' |'); print('|---' * (len(SV) + 1) + '|')
            for rl, a, I in ROWS:
                if I == '192' and nm != 'bxring_c': continue
                cells = []
                for s in SV:
                    arm = armfor(a, s); v = pb(g, f, name=nm, arm=arm, I=I, n=n, data=d, s=s)
                    cells.append(agg(v, nd) + ('*' if arm != a and v else ''))
                print(f'| {rl} | ' + ' | '.join(cells) + ' |')
            print()
        print('(* = arm KL: opt without C2, odd s). KL bridge rows (I = 128, cycles):\n')
        print('| | s=2 | s=4 |\n|---|---|---|')
        print('| KL I = 128 | ' + ' | '.join(agg(pb(g, 'cyc', name=nm, arm='KL', I='128', n=n, data=d, s=s)) for s in (2, 4)) + ' |')
        print('| opt I = 128 | ' + ' | '.join(agg(pb(g, 'cyc', name=nm, arm='opt', I='128', n=n, data=d, s=s)) for s in (2, 4)) + ' |\n')
        # flatness and L fits
        print('Flatness above the knee (cycles at s = 4, 6, 8, 12 relative to s = 12, %) and L = cycles x s (cycles, ns):\n')
        print('| row | s=4 | s=6 | s=8 | L (s = 1, 2, 3) cycles | L ns | L (s = 1 only) cycles | L ns | L (s = 3 only) cycles |\n|---|---|---|---|---|---|---|---|---|')
        for rl, a, I in ROWS:
            if I == '192' and nm != 'bxring_c': continue
            ref = pb(g, 'cyc', name=nm, arm=a, I=I, n=n, data=d, s=12)
            rel = []
            for s in (4, 6, 8):
                v = pb(g, 'cyc', name=nm, arm=armfor(a, s), I=I, n=n, data=d, s=s)
                rel.append(agg([100 * (v[b] / ref[b] - 1) for b in v if b in ref], 1))
            Lc, Ln = fit_L(g, nm, n, d, a, I); L1, N1 = fit_L(g, nm, n, d, a, I, (1,)); L3, _ = fit_L(g, nm, n, d, a, I, (3,))
            print(f'| {rl} | ' + ' | '.join(rel) + f' | {agg(Lc)} | {agg(Ln)} | {agg(L1)} | {agg(N1)} | {agg(L3)} |')
        print()


def mode_ab():
    g, hangs = load('bxring'); gr, h2 = load('bxring_ref')
    print(f'# A/B (job {jobs("bxring")}): bxring_ab (build/ridge/ring_size, s = 12) against bxring_ref (build/ridge/producer_variants), n = 148; hangs {hangs + h2}\n')
    print('| arm | I | data | rate ref | rate ring | ring / ref - 1, % per board: median [min, max] | MHz ref | MHz ring |\n|---' * 1 + '|---' * 7 + '|')
    for a, I in (('naive', '0'), ('opt', '128'), ('opt', '192')):
        for d in ('urand', 'zero'):
            f = 'TB/s' if I == '0' else 'TFLOP/s'; nd = 2 if I == '0' else 0
            x = pb(gr, f, name='bxring_ref', arm=a, I=I, n=148, data=d, s=12); y = pb(g, f, name='bxring_ab', arm=a, I=I, n=148, data=d, s=12)
            diff = [100 * (y[b] / x[b] - 1) for b in x if b in y]
            print(f'| {a} | {I} | {d} | {agg(x, nd)} | {agg(y, nd)} | {agg(diff, 2)} | {agg(pb(gr, "MHz", name="bxring_ref", arm=a, I=I, n=148, data=d, s=12))} | {agg(pb(g, "MHz", name="bxring_ab", arm=a, I=I, n=148, data=d, s=12))} |')
    print()


if __name__ == '__main__':
    {'sweep': mode_sweep, 'ab': mode_ab}[sys.argv[1] if len(sys.argv) > 1 else 'sweep']()
