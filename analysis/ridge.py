"""The power cap at the ridge point (B200, bf16): kernel/ridge/ridge.cu, results/ridge.md.
Arms: naive (a simple MMA issue loop) and opt (K + L + C2, the main kernel); K, L, C2, KL, KC2, LC2 = parts of opt.

Data: the rows that harness/run.sh writes (<set>_<job>_r<rank>.jsonl) in LM_DATA=<dir>[:<dir>] (default: data/).
Job: all job ids in the directory; set JOB_<SET>=<id> (for example JOB_RIDGE_ARMS=12345) to read one job only.
Row key: (board, arm, I, data, noload, set, n). Per key: median over rounds; tables give median [min, max] over boards.
All rows are used (capped rows included); share4 and the probe clock are reported.
Anchors per board and n (zero data, arm naive): BW = TB/s at I = 0, P = TFLOP/s at I = inf. R = min(I BW, P).
  cycles per 16 KB tile = n_SM x 16384 B x f / (A / I)   (f = probe clock of the row)
  cap loss = 1 - A(urand) / A(zero), same board, arm and I.
  loop alone (noload): cycles per tile = 128 k P / A, k = I / 64 MMAs per tile (= 128 k when the loop is at P).
    The line L + c k is fitted only over the k where the loop sets the rate (cycles > 1.02 x 128 k).
Usage (from analysis/):
  python3 ridge.py smoke     set ridge_smoke: anchors, naive vs opt, I = 768 check (must be <= P), noload check
  python3 ridge.py arms      sets ridge_arms (all arms, n = 148) and ridge_loop (noload; n = 96)
  python3 ridge.py high      set ridge_high: opt above the ridge, I = 512-2048 and inf
  python3 ridge.py curve     the opt curve: ridge_arms (I <= 512) + ridge_high (I > 512, inf)"""
import collections, glob, json, os, sys
import numpy as np
from lmdata import ROOT

DIRS = os.environ.get('LM_DATA', os.path.join(ROOT, 'data')).split(':')


def job(kind): return os.environ.get(f'JOB_{kind.upper()}', '*')

SPEC_FLOP_CYC = 8192   # bf16 FLOP per cycle per SM (M128 N256 K16 MMA in 128 cycles)


def load(kinds, dirs=None, jb=None):
    """Rows by key (board, arm, I, data, noload, set tag, n). Tag = set name if several sets are loaded, else ''.
    dirs: default DIRS. jb: job id; default job(kind); '*' = all jobs."""
    g = collections.defaultdict(list); hangs = []
    for kind in kinds:
        for d in dirs or DIRS:
            for f in sorted(glob.glob(f'{d}/{kind}_{jb or job(kind)}_r*.jsonl')):
                for l in open(f):
                    r = json.loads(l)
                    if r.get('hang'): hangs.append(r['cfg']); continue
                    tag = r['name'] if len(kinds) > 1 else ''
                    g[(r['bus'][5:7], r.get('xarm', 'base'), r['I'], r['data'], r.get('noload', 0), tag, r['n'])].append(r)
    return g, hangs


def med(rows, f): return float(np.median([r[f] for r in rows]))


def agg(vals):
    v = [x for x in vals if x == x]
    if not v: return '-'
    return f'{np.median(v):.1f} [{min(v):.1f}, {max(v):.1f}]' if len(v) > 1 else f'{v[0]:.1f}'

ARMS = ('naive', 'K', 'L', 'C2', 'KL', 'KC2', 'LC2', 'opt')


def anchors(g):
    anc = {}
    for b in sorted({k[0] for k in g}):
        for n in sorted({k[6] for k in g}):
            z0 = [r for k, v in g.items() if k[0] == b and k[2] == '0' and k[3] == 'zero' and k[6] == n for r in v]
            zi = [r for k, v in g.items() if k[0] == b and k[2] == 'inf' and k[3] == 'zero' and k[6] == n for r in v]
            if z0 and zi: anc[(b, n)] = (med(z0, 'A_main'), med(zi, 'A_main'))
    return anc


def get(g, b, a, I, d, n, nl=0):   # rows of one key, any set tag
    return next((v for k, v in g.items() if k[:5] == (b, a, I, d, nl) and k[6] == n), None)


def table(title, rows, Is):
    print(f'## {title}: median [min, max] over boards\n')
    print('| arm | ' + ' | '.join(f'I={I}' for I in Is) + ' |'); print('|---' * (len(Is) + 1) + '|')
    for lab, cells in rows: print(f'| {lab} | ' + ' | '.join(cells) + ' |')
    print()


def smoke():
    g, hangs = load(['ridge_smoke'])
    boards = sorted({k[0] for k in g})
    print(f'# ridge smoke: set ridge_smoke, boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  '); print()
    anc = anchors(g)
    print('## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)\n')
    print('| board | n | BW | P |'); print('|---|---|---|---|')
    for (b, n), (bw, P) in sorted(anc.items()): print(f'| {b} | {n} | {bw:.3f} | {P:.0f} |')
    print()
    Is = ['128', '256', '320', '512']
    for d in ('zero', 'urand'):
        rows = []
        for lab, fn in (('naive TFLOP/s', lambda b, I: med(get(g, b, 'naive', I, d, 148), 'A_main')),
                        ('opt TFLOP/s', lambda b, I: med(get(g, b, 'opt', I, d, 148), 'A_main')),
                        ('opt / naive - 1, %', lambda b, I: 100 * (med(get(g, b, 'opt', I, d, 148), 'A_main') / med(get(g, b, 'naive', I, d, 148), 'A_main') - 1)),
                        ('naive MHz', lambda b, I: med(get(g, b, 'naive', I, d, 148), 'mhz_true')),
                        ('opt MHz', lambda b, I: med(get(g, b, 'opt', I, d, 148), 'mhz_true'))):
            rows.append((lab, [agg([fn(b, I) for b in boards if get(g, b, 'naive', I, d, 148) and get(g, b, 'opt', I, d, 148)]) for I in Is]))
        table(f'{d} data, n = 148', rows, Is)
    rows = []
    for a in ('naive', 'opt'):
        nl = [128 * 4 * anc[(b, 148)][1] / med(get(g, b, a, '256', 'zero', 148, 1), 'A_main') for b in boards if get(g, b, a, '256', 'zero', 148, 1) and (b, 148) in anc]
        hi = [med(get(g, b, a, '768', 'zero', 148), 'A_main') for b in boards if get(g, b, a, '768', 'zero', 148)]
        rows.append((a, [agg(nl), agg(hi)]))
    print('## Checks: noload cycles per tile at I = 256 (k = 4); TFLOP/s at I = 768 (must be <= P)\n')
    print('| arm | noload cycles, I = 256 | TFLOP/s, I = 768 |'); print('|---|---|---|')
    for lab, c in rows: print(f'| {lab} | {c[0]} | {c[1]} |')
    print()


def arms():
    g, hangs = load(['ridge_arms', 'ridge_loop'])
    boards = sorted({k[0] for k in g})
    print(f'# ridge arms: sets ridge_arms + ridge_loop, boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  '); print()
    anc = anchors(g)
    print('## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)\n')
    print('| board | n | BW | P | ridge |'); print('|---|---|---|---|---|')
    for (b, n), (bw, P) in sorted(anc.items()): print(f'| {b} | {n} | {bw:.3f} | {P:.0f} | {P / bw:.0f} |')
    print()

    def grid(n, arms, Is, fn):
        rows = []
        for a in arms:
            cells = []
            for I in Is:
                vals = []
                for b in boards:
                    if (b, n) not in anc: continue
                    x = fn(b, a, I, n, *anc[(b, n)])
                    if x is not None: vals.append(x)
                cells.append(agg(vals))
            rows.append((a, cells))
        return rows

    def rate(d): return lambda b, a, I, n, bw, P: (lambda r: med(r, 'A_main') if r else None)(get(g, b, a, I, d, n))
    def vs(d, ref): return lambda b, a, I, n, bw, P: (lambda r, q: 100 * (med(r, 'A_main') / med(q, 'A_main') - 1) if r and q else None)(get(g, b, a, I, d, n), get(g, b, ref, I, d, n))
    def share(d): return lambda b, a, I, n, bw, P: (lambda r: 100 * med(r, 'A_main') / min(int(I) * bw, P) if r else None)(get(g, b, a, I, d, n))
    def rowclk(d): return lambda b, a, I, n, bw, P: (lambda r: 100 * med(r, 'A_main') / min(int(I) * bw, n * 8192 * med(r, 'mhz_true') * 1e-6) if r else None)(get(g, b, a, I, d, n))
    def cyc(d): return lambda b, a, I, n, bw, P: (lambda r: n * 16384 * med(r, 'mhz_true') * 1e6 * int(I) / (med(r, 'A_main') * 1e12) if r else None)(get(g, b, a, I, d, n))
    def fld(d, f): return lambda b, a, I, n, bw, P: (lambda r: med(r, f) if r else None)(get(g, b, a, I, d, n))
    def caploss(b, a, I, n, bw, P):
        z, u = get(g, b, a, I, 'zero', n), get(g, b, a, I, 'urand', n)
        return 100 * (1 - med(u, 'A_main') / med(z, 'A_main')) if z and u else None

    for n, arms in ((148, ARMS), (96, ('naive', 'opt'))):
        Is = sorted({k[2] for k in g if k[6] == n and k[4] == 0 and k[2] not in ('0', 'inf')}, key=int)
        if not Is: continue
        print(f'# n = {n} SMs\n')
        for title, fn in [('TFLOP/s, zero data', rate('zero')), ('TFLOP/s, urand', rate('urand')),
                          ('Rate vs naive, zero data, %', vs('zero', 'naive')), ('Rate vs naive, urand, %', vs('urand', 'naive')),
                          ('Rate vs opt, urand, % (leave-one-out: KL = opt - C2, KC2 = opt - L, LC2 = opt - K)', vs('urand', 'opt')),
                          ('Cap loss % = 1 - urand / zero', caploss),
                          ('Share of the uncapped roofline min(I BW, P), zero data, %', share('zero')),
                          ('Share of the uncapped roofline min(I BW, P), urand, %', share('urand')),
                          ('Share of the roofline at the row clock min(I BW, n 8192 f), urand, %', rowclk('urand')),
                          ('SM cycles per 16 KB tile, zero data', cyc('zero')), ('SM cycles per 16 KB tile, urand', cyc('urand')),
                          ('Probe clock MHz, zero data', fld('zero', 'mhz_true')), ('Probe clock MHz, urand', fld('urand', 'mhz_true')),
                          ('Power W, zero data', fld('zero', 'P_W')), ('Power W, urand', fld('urand', 'P_W')),
                          ('share4, zero data', fld('zero', 'share4')), ('share4, urand', fld('urand', 'share4'))]:
            rows = grid(n, arms, Is, fn)
            if all(c == '-' for _, cs in rows for c in cs): continue
            table(f'{title} (n = {n})', rows, Is)

    # loop alone: cycles per tile at k = 1..8 MMAs per tile, and a least-squares line L + c k over the k where the loop
    # sets the rate. At the other k the rate is the tensor time 128 k, which says nothing about the loop cost.
    nI = sorted({k[2] for k in g if k[4] == 1}, key=int)
    if nI:
        print('## Loop alone (noload, zero data, n = 148): cycles per tile = 128 k P / A; fit L + c k (least squares over '
              'the k with cycles > 1.02 x 128 k, the loop-bound k; - = fewer than 2 such k)\n')
        print('| arm | ' + ' | '.join(f'k={int(I) // 64}' for I in nI) + ' | L | c | fit k |'); print('|---' * (len(nI) + 4) + '|')
        for a in ARMS:
            cells, fits = [], []
            for I in nI:
                vals = [128 * (int(I) // 64) * anc[(b, 148)][1] / med(get(g, b, a, I, 'zero', 148, 1), 'A_main')
                        for b in boards if get(g, b, a, I, 'zero', 148, 1) and (b, 148) in anc]
                cells.append(agg(vals))
            used = set()
            for b in boards:
                ks, ys = [], []
                for I in nI:
                    r = get(g, b, a, I, 'zero', 148, 1)
                    if not (r and (b, 148) in anc): continue
                    k = int(I) // 64; y = 128 * k * anc[(b, 148)][1] / med(r, 'A_main')
                    if y > 1.02 * 128 * k: ks.append(k); ys.append(y)
                if len(ks) >= 2: fits.append(np.polyfit(ks, ys, 1)); used.add(f'{min(ks)}-{max(ks)}' if len(ks) == max(ks) - min(ks) + 1 else ','.join(map(str, ks)))
            L = agg([f[1] for f in fits]); c = agg([f[0] for f in fits])
            print(f'| {a} | ' + ' | '.join(cells) + f' | {L} | {c} | {" / ".join(sorted(used)) or "-"} |')
        print()


FIELDS = ('A_main', 'mhz_true', 'P_W', 'share4')


def curve(dirs=None, jb=None):
    """The opt curve at n = 148: ridge_arms for I = 128-512 (arm opt), ridge_high for I = 640-2048 (arm opt) and I = inf (arm naive: at
    I = inf there is no TMA stream). Each set uses its own anchors (zero data, naive, same board).
    RIDGE_SET=one: all I from set ridge_one (files ridge_one_a, ridge_one_b; one job, harness/configs.py).
    Returns {(I, data): {field: [per-board median over rounds]}} with extra fields R (= min(I BW, P)), share (% of R),
    rowclk (% of min(I BW, 148 x 8192 x f)); and {'BW': [...], 'P': [...]} (ridge_arms anchors, per board).
    dirs, jb: as in load()."""
    out = collections.defaultdict(lambda: collections.defaultdict(list)); anc_out = {'BW': [], 'P': []}
    src = ((('ridge_arms',), ('128', '192', '256', '320', '384', '512')), (('ridge_high',), ('640', '768', '1024', '1536', '2048', 'inf')))
    if os.environ.get('RIDGE_SET') == 'one':   # set ridge_one (one job for all I): files ridge_one_a and ridge_one_b
        src = ((('ridge_one_a', 'ridge_one_b'), ('128', '192', '256', '320', '384', '512', '640', '768', '1024', '1536', '2048', 'inf')),)
    for kinds, Is in src:
        g, _ = load(list(kinds), dirs, jb); anc = anchors(g)
        for b in sorted({k[0] for k in g}):
            if (b, 148) not in anc: continue
            bw, P = anc[(b, 148)]
            if kinds[0] != 'ridge_high': anc_out['BW'].append(bw); anc_out['P'].append(P)
            for I in Is:
                for d in ('urand', 'zero'):
                    r = get(g, b, 'naive' if I == 'inf' else 'opt', I, d, 148)
                    if not r: continue
                    o = out[(I, d)]
                    for f in FIELDS: o[f].append(med(r, f))
                    A, f = med(r, 'A_main'), med(r, 'mhz_true')
                    R = P if I == 'inf' else min(int(I) * bw, P)
                    peak = 148 * SPEC_FLOP_CYC * f * 1e-6
                    o['R'].append(R); o['share'].append(100 * A / R)
                    o['rowclk'].append(100 * A / (peak if I == 'inf' else min(int(I) * bw, peak)))
    return out, anc_out


def curve_table():
    c, anc = curve()
    Is = [I for I in ('128', '192', '256', '320', '384', '512', '640', '768', '1024', '1536', '2048', 'inf') if (I, 'urand') in c]
    one = os.environ.get('RIDGE_SET') == 'one'
    print('# Ridge curve: opt, n = 148 ' + ('(set ridge_one: all I, one job)\n' if one else '(ridge_arms: I = 128-512, ridge_high: I = 640-2048, inf)\n'))
    print(f'Anchors ({"ridge_one" if one else "ridge_arms"}, zero data): BW {agg(anc["BW"])} TB/s, P {agg(anc["P"])} TFLOP/s, ridge P / BW = '
          f'{np.median(anc["P"]) / np.median(anc["BW"]):.0f}\n')
    rows = [(f'{lab}, {d}', [agg(c[(I, d)][f]) for I in Is]) for d in ('urand', 'zero')
            for lab, f in (('TFLOP/s', 'A_main'), ('% of R = min(I BW, P)', 'share'), ('% of the roofline at the row clock', 'rowclk'),
                           ('SM clock MHz', 'mhz_true'), ('power W', 'P_W'), ('share4', 'share4'))]
    table('opt curve', rows, Is)


def high():
    g, hangs = load(['ridge_high'])
    boards = sorted({k[0] for k in g})
    print(f'# Above the ridge: set ridge_high, boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  '); print()
    anc = anchors(g)
    print('## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)\n')
    print('| board | BW | P |'); print('|---|---|---|')
    for (b, n), (bw, P) in sorted(anc.items()): print(f'| {b} | {bw:.3f} | {P:.0f} |')
    print()
    Is = ['512', '640', '768', '1024', '1536', '2048', 'inf']
    def cell(d, fn):
        out = []
        for I in Is:
            vals = []
            for b in boards:
                r = get(g, b, 'naive' if I == 'inf' else 'opt', I, d, 148)
                if r and (b, 148) in anc: vals.append(fn(r, *anc[(b, 148)]))
            out.append(agg(vals))
        return out
    peak = lambda r: 148 * SPEC_FLOP_CYC * med(r, 'mhz_true') * 1e-6
    rows = [('TFLOP/s, urand', cell('urand', lambda r, bw, P: med(r, 'A_main'))),
            ('% of P, urand', cell('urand', lambda r, bw, P: 100 * med(r, 'A_main') / P)),
            ('SM clock MHz, urand', cell('urand', lambda r, bw, P: med(r, 'mhz_true'))),
            ('% of the tensor peak at the row clock, urand', cell('urand', lambda r, bw, P: 100 * med(r, 'A_main') / peak(r))),
            ('power W, urand', cell('urand', lambda r, bw, P: med(r, 'P_W'))),
            ('share4, urand', cell('urand', lambda r, bw, P: med(r, 'share4'))),
            ('TFLOP/s, zero', cell('zero', lambda r, bw, P: med(r, 'A_main'))),
            ('SM clock MHz, zero', cell('zero', lambda r, bw, P: med(r, 'mhz_true'))),
            ('power W, zero', cell('zero', lambda r, bw, P: med(r, 'P_W'))),
            ('share4, zero', cell('zero', lambda r, bw, P: med(r, 'share4')))]
    table('opt above the ridge (I = inf: arm naive, no HBM loads), n = 148', rows, Is)


if __name__ == '__main__':
    {'smoke': smoke, 'arms': arms, 'high': high, 'curve': curve_table}[sys.argv[1] if len(sys.argv) > 1 else 'arms']()
