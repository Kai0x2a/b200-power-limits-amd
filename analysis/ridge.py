"""The power cap at the ridge point (B200, bf16): kernel/ridge/ridge.cu, results/ridge.md.
Arms: naive (a simple MMA issue loop) and opt (K + L + C2, the main kernel); K, L, C2, KL, KC2, LC2 = parts of opt.

Data: data/ridge/ (the study data, jobs in lmdata.JOBS). Set LM_DATA=<dir>[:<dir>] to read other directories.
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
  python3 ridge.py curve     the opt curve: ridge_arms (I <= 512) + ridge_high (I > 512, inf)
  python3 ridge.py compare <dir> [--all]
                            your rows in <dir> (any job id) against the study data, set by set (arms naive and opt;
                            --all = all arms)."""
import collections, glob, json, os, sys
import numpy as np
from lmdata import ROOT, job

STUDY = os.path.join(ROOT, 'data', 'ridge')   # our data; compare always reads it from here
DIRS = os.environ.get('LM_DATA', STUDY).split(':')

SPEC_FLOP_CYC = 8192   # bf16 FLOP per cycle per SM (M128 N256 K16 MMA in 128 cycles)


def load(kinds, dirs=None, jb=None):
    """Rows by key (board, arm, I, data, noload, set tag, n). Tag = set name if several sets are loaded, else ''.
    dirs: default DIRS. jb: job id; default lmdata.job(kind); '*' = all jobs."""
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
    Returns {(I, data): {field: [per-board median over rounds]}} with extra fields R (= min(I BW, P)), share (% of R),
    rowclk (% of min(I BW, 148 x 8192 x f)); and {'BW': [...], 'P': [...]} (ridge_arms anchors, per board).
    dirs, jb: as in load()."""
    out = collections.defaultdict(lambda: collections.defaultdict(list)); anc_out = {'BW': [], 'P': []}
    for kind, Is in (('ridge_arms', ('128', '192', '256', '320', '384', '512')), ('ridge_high', ('640', '768', '1024', '1536', '2048', 'inf'))):
        g, _ = load([kind], dirs, jb); anc = anchors(g)
        for b in sorted({k[0] for k in g}):
            if (b, 148) not in anc: continue
            bw, P = anc[(b, 148)]
            if kind == 'ridge_arms': anc_out['BW'].append(bw); anc_out['P'].append(P)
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
    print('# Ridge curve: opt, n = 148 (ridge_arms: I = 128-512, ridge_high: I = 640-2048, inf)\n')
    print(f'Anchors (ridge_arms, zero data): BW {agg(anc["BW"])} TB/s, P {agg(anc["P"])} TFLOP/s, ridge P / BW = '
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


SETS = ('ridge_smoke', 'ridge_arms', 'ridge_loop', 'ridge_high')


def compare():
    """Your rows (python3 ridge.py compare <dir>) against the study data, for each set that <dir> holds.
    Per key: rate (TFLOP/s; TB/s at I = 0), SM clock, power and % of R, as median [min, max] over boards.
    diff = your median / our median - 1. in = your median rate is inside our [min, max] over boards."""
    args = [a for a in sys.argv[2:] if not a.startswith('--')]
    if not args: sys.exit('usage: python3 ridge.py compare <dir> [--all]')
    theirs_dir, all_arms = args[0], '--all' in sys.argv
    found = False
    for kind in SETS:
        jobs = sorted({os.path.basename(f)[len(kind) + 1:].rsplit('_r', 1)[0] for f in glob.glob(f'{theirs_dir}/{kind}_*_r*.jsonl')})
        if not jobs: continue
        found = True
        ours, _ = load([kind], [STUDY])   # not DIRS: an LM_DATA set for your runs must not replace our data
        if not ours: sys.exit(f'no study rows for {kind} (job {job(kind)}) in {STUDY}')
        theirs, hangs = load([kind], [theirs_dir], '*')
        ob, tb = sorted({k[0] for k in ours}), sorted({k[0] for k in theirs})
        print(f'# {kind}: ours job {job(kind)}, boards {", ".join(ob)}; yours job {", ".join(jobs)}, boards {", ".join(tb)}\n')
        if hangs: print('HANG rows (yours):', *hangs, sep='\n  '); print()
        oa, ta = anchors(ours), anchors(theirs)
        keys = sorted({(k[1], k[2], k[3], k[4], k[6]) for k in theirs} & {(k[1], k[2], k[3], k[4], k[6]) for k in ours},
                      key=lambda k: (k[4], k[3], k[0] != 'naive', k[0], -1 if k[1] == '0' else 1e9 if k[1] == 'inf' else int(k[1]), k[2]))
        if not all_arms: keys = [k for k in keys if k[0] in ('naive', 'opt')]
        if not keys: sys.exit(f'{kind}: no row key (arm, I, data, noload, n) of your rows matches our rows')

        def vals(g, anc, boards, key, f):
            a, I, d, nl, n = key; out = []
            for b in boards:
                r = get(g, b, a, I, d, n, nl)
                if not r: continue
                if f != 'pctR': out.append(med(r, f)); continue
                if (b, n) not in anc or I == '0' or nl: continue
                bw, P = anc[(b, n)]
                out.append(100 * med(r, 'A_main') / (P if I == 'inf' else min(int(I) * bw, P)))
            return out
        print('| arm | I | data | noload | n | rate, ours | rate, yours | diff % | in | MHz, ours | MHz, yours | W, ours | W, yours | % of R, ours | % of R, yours |')
        print('|---' * 15 + '|')
        for key in keys:
            o = {f: vals(ours, oa, ob, key, f) for f in ('A_main', 'mhz_true', 'P_W', 'pctR')}
            y = {f: vals(theirs, ta, tb, key, f) for f in ('A_main', 'mhz_true', 'P_W', 'pctR')}
            if not o['A_main'] or not y['A_main']: continue
            om, ym = np.median(o['A_main']), np.median(y['A_main'])
            fmt = lambda v: f'{np.median(v):.2f}' if v and np.median(v) < 20 else agg(v)
            inn = 'yes' if min(o['A_main']) <= ym <= max(o['A_main']) else 'no'
            print(f'| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | {fmt(o["A_main"])} | {fmt(y["A_main"])} | '
                  f'{100 * (ym / om - 1):+.1f} | {inn} | {agg(o["mhz_true"])} | {agg(y["mhz_true"])} | {agg(o["P_W"])} | '
                  f'{agg(y["P_W"])} | {agg(o["pctR"])} | {agg(y["pctR"])} |')
        print()
    if not found: sys.exit(f'no ridge_* rows in {theirs_dir}')


if __name__ == '__main__':
    {'smoke': smoke, 'arms': arms, 'high': high, 'curve': curve_table, 'compare': compare}[sys.argv[1] if len(sys.argv) > 1 else 'arms']()
