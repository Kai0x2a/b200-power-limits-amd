"""Experiment ts (phase C of results/ridge_below.md): per-tile timestamps in the ridge kernel. results/ridge_below_ts.md.

Data: data/ridge/bxts*_<job>_r*.jsonl (kernel/ridge/tile_timestamps.cu = build/ridge/tile_timestamps; bxts_ref = build/ridge/producer_variants).
Set LM_DATA=<dir>[:<dir>] to read other directories. Per key: median over the rounds of a board; tables give
median [min, max] over boards. Times are SM clock64 cycles; dt = cycles between tiles (from the samples).
  ts_ld  = c4 - c2   load time: from before the TMA issue (after the empty wait) to the consumer full-wait return
  ts_ldi = c4 - c3   the same from after the issue call returned
  ts_wt  = c2 - c1   producer empty-slot wait;  ts_is = c3 - c2  issue cost (expect_tx + TMA issue)
  ts_lit = mean(c4 - c2) / dt   Little: mean loads in flight (issue to consumer return)
  ts_inf = mean loads in flight counted by the producer at the issue of a sampled tile (test_wait of full[] of the 11 older slots)
Usage (from analysis/):  python ridge_below_ts.py [main|v1|smoke]"""
import collections, glob, json, os, sys
import numpy as np

from ridge_below_data import DIRS, files, jobs   # LM_DATA, JOB_<SET>
# Two kernel versions ran the set bxts. v1 (kind bxts_v1, bxts_v1_ref): clock64 read on every tile; its ts overhead was
# 7-9 % (the clocks, not the sampling rate); needs JOB_BXTS_V1 and JOB_BXTS_V1_REF. v2 (bxts, bxts_ref): clocks only on
# candidate tiles, the final kernel. If a directory has rows of both, set JOB_BXTS and JOB_BXTS_REF.


def load(kind):
    """Rows by key (board, arm, I, data, n, h, ts) -> list of rows (rounds)."""
    g = collections.defaultdict(list); hangs = 0
    for d in DIRS:
        for f in files(kind, d):
            for l in open(f):
                r = json.loads(l)
                if r.get('hang'): hangs += 1; continue
                if r.get('ts', 0) and 'ts_tm' not in r: r['ts_tm'] = r['ts_ex'] = r['ts_tma'] = [0, 0]
                g[(r['bus'][5:7], r['xarm'], r['I'], r['data'], r['n'], r.get('h', 0), r.get('ts', 0) + (10 if r['name'].endswith('_s8') else 0))].append(r)
    return g, hangs


def cyc(r): return r['n'] * 16384 * r['mhz_true'] * 1e6 / (r['TBs'] * 1e12)


FN = {'cyc': cyc, 'MHz': lambda r: r['mhz_true'], 'TB/s': lambda r: r['TBs'], 'TFLOP/s': lambda r: r['TFLOPS'],
      'W': lambda r: r['P_W'], 'dt': lambda r: r['ts_dt'], 'n': lambda r: r['ts_n'],
      'ld50': lambda r: r['ts_ld'][1], 'ld10': lambda r: r['ts_ld'][0], 'ld90': lambda r: r['ts_ld'][2], 'ldm': lambda r: r['ts_ld'][3],
      'ldi50': lambda r: r['ts_ldi'][1], 'wt50': lambda r: r['ts_wt'][1], 'wt10': lambda r: r['ts_wt'][0], 'wt90': lambda r: r['ts_wt'][2],
      'wtm': lambda r: r['ts_wt'][3], 'is50': lambda r: r['ts_is'][1], 'is10': lambda r: r['ts_is'][0], 'is90': lambda r: r['ts_is'][2],
      'ism': lambda r: r['ts_is'][3], 'lit': lambda r: r['ts_lit'], 'liti': lambda r: r['ts_liti'], 'infm': lambda r: r['ts_inf'][0],
      'inf50': lambda r: r['ts_inf'][1], 'wfrac': lambda r: r['ts_wfrac'], 'ifrac': lambda r: r['ts_ifrac'],
      'tm50': lambda r: r['ts_tm'][0], 'tmm': lambda r: r['ts_tm'][1], 'ex50': lambda r: r['ts_ex'][0], 'exm': lambda r: r['ts_ex'][1],
      'tma50': lambda r: r['ts_tma'][0], 'tmam': lambda r: r['ts_tma'][1], 'bad': lambda r: r['ts_bad'], 'neg': lambda r: r['ts_neg']}


def boards(g): return sorted({k[0] for k in g})


def per_board(g, sel, f):
    idx = dict(arm=1, I=2, data=3, n=4, h=5, ts=6)
    out = []
    for b in boards(g):
        rows = [r for k, v in g.items() if k[0] == b and all(k[idx[a]] == x for a, x in sel.items()) for r in v]
        if rows: out.append(float(np.median([FN[f](r) for r in rows])))
    return out


def agg(v, nd=1):
    if not v: return '-'
    return f'{np.median(v):.{nd}f} [{min(v):.{nd}f}, {max(v):.{nd}f}]' if len(v) > 1 else f'{v[0]:.{nd}f}'


# (label, selector). The same for ts=0 / ts=1 rows. rate = TB/s for I = 0, TFLOP/s otherwise.
CONDS = [('(a) n=32 zero', dict(n=32, h=0, data='zero')), ('(b) n=32 + h=116 urand heater, stream zero', dict(n=32, h=116, data='zero')),
         ('(c) n=148 urand', dict(n=148, h=0, data='urand')), ('(d) n=148 zero', dict(n=148, h=0, data='zero'))]
ARMS = [('naive I=0', dict(arm='naive', I='0')), ('opt I=128', dict(arm='opt', I='128'))]
ALL = [(f'{a}, {c}', {**s, **t}) for a, s in ARMS for c, t in CONDS] + [('opt I=192, (c) n=148 urand', dict(arm='opt', I='192', n=148, h=0, data='urand'))]
rate = lambda s: 'TB/s' if s['I'] == '0' else 'TFLOP/s'


def main(kind):
    g, hg = load(kind); gr, hr = load(kind + '_ref') if kind in ('bxts', 'bxts_v1') else ({}, 0)
    print(f'# {kind} (job {jobs(kind)}): boards {", ".join(boards(g))}, hangs {hg + hr}\n')
    print('## A/B and ts overhead (rate = TB/s for I = 0, TFLOP/s otherwise; per-board relative difference, %)\n')
    print('| row | rate ts=0 | ts=0 / ref (below) - 1, % | ts=1 / ts=0 - 1, % | cycles/tile ts=0 | cycles/tile ts=1 | MHz ts=0 | MHz ts=1 | W ts=0 |')
    print('|---' * 9 + '|')
    for lab, s in ALL:
        f = rate(s); r0 = per_board(g, {**s, 'ts': 0}, f); r1 = per_board(g, {**s, 'ts': 1}, f); rr = per_board(gr, {**s}, f) if gr else []
        d1 = [100 * (y / x - 1) for x, y in zip(r0, r1)] if len(r0) == len(r1) else []
        dr = [100 * (y / x - 1) for x, y in zip(rr, r0)] if gr and len(r0) == len(rr) else []
        nd = 2 if f == 'TB/s' else 0
        print(f'| {lab} | {agg(r0, nd)} | {agg(dr, 2)} | {agg(d1, 2)} | {agg(per_board(g, {**s, "ts": 0}, "cyc"), 0)} | '
              f'{agg(per_board(g, {**s, "ts": 1}, "cyc"), 0)} | {agg(per_board(g, {**s, "ts": 0}, "MHz"), 0)} | {agg(per_board(g, {**s, "ts": 1}, "MHz"), 0)} | '
              f'{agg(per_board(g, {**s, "ts": 0}, "W"), 0)} |')
    print()
    print('## Overhead of the sampling at n = 32 zero: tss = 6 (1 in 64) against tss = 8 (1 in 256), per-board ts / ts=0 - 1, %\n')
    print('| arm | tss=6 | tss=8 | dt tss=6 | dt tss=8 | in flight (mean) tss=6 | tss=8 |'); print('|---' * 7 + '|')
    for a, I in (('naive', '0'), ('opt', '128')):
        s = dict(arm=a, I=I, n=32, h=0, data='zero'); f = rate(s)
        r0 = per_board(g, {**s, 'ts': 0}, f); r6 = per_board(g, {**s, 'ts': 1}, f); r80 = per_board(g, {**s, 'ts': 10}, f); r8 = per_board(g, {**s, 'ts': 11}, f)
        print(f'| {a} I={I} | {agg([100 * (y / x - 1) for x, y in zip(r0, r6)], 2)} | {agg([100 * (y / x - 1) for x, y in zip(r80, r8)], 2)} | '
              f'{agg(per_board(g, {**s, "ts": 1}, "dt"), 0)} | {agg(per_board(g, {**s, "ts": 11}, "dt"), 0)} | {agg(per_board(g, {**s, "ts": 1}, "infm"), 2)} | {agg(per_board(g, {**s, "ts": 11}, "infm"), 2)} |')
    print()
    print('## Timestamps (ts=1 rows; SM cycles; median [min, max] over boards of the pooled per-board stat)\n')
    cols = [('dt', 0), ('ld10', 0), ('ld50', 0), ('ld90', 0), ('ldm', 0), ('lit', 2), ('infm', 2), ('inf50', 0), ('wt10', 0), ('wt50', 0), ('wt90', 0),
            ('wfrac', 2), ('is10', 0), ('is50', 0), ('is90', 0), ('ifrac', 3)]
    names = {'dt': 'dt (cycles between tiles)', 'ld10': 'load p10', 'ld50': 'load p50', 'ld90': 'load p90', 'ldm': 'load mean', 'lit': 'Little: load mean / dt',
             'infm': 'in flight, counted (mean)', 'inf50': 'in flight (median)', 'wt10': 'empty wait p10', 'wt50': 'empty wait p50', 'wt90': 'empty wait p90',
             'wfrac': 'wait mean / dt', 'is10': 'issue p10', 'is50': 'issue p50', 'is90': 'issue p90', 'ifrac': 'issue mean / dt'}
    print('| row | ' + ' | '.join(names[c] for c, _ in cols) + ' |'); print('|---' * (len(cols) + 1) + '|')
    for lab, s in ALL:
        print(f'| {lab} | ' + ' | '.join(agg(per_board(g, {**s, 'ts': 1}, c), nd) for c, nd in cols) + ' |')
    print()
    if kind == 'bxts':
        print('## Split of the issue cost (c3 - c2), cycles: median over boards of the pooled mean [min, max]\n')
        print('| row | stop-test timer read (gt) | expect_tx | TMA issue + c3 clock read | sum | c3 - c2 mean |'); print('|---' * 6 + '|')
        for lab, s in ALL:
            print(f'| {lab} | ' + ' | '.join(agg(per_board(g, {**s, 'ts': 1}, c), 0) for c in ('tmm', 'exm', 'tmam')) +
                  f' | {agg([x + y + z for x, y, z in zip(*[per_board(g, {**s, "ts": 1}, c) for c in ("tmm", "exm", "tmam")])], 0)} | {agg(per_board(g, {**s, "ts": 1}, "ism"), 0)} |')
        print()
    print('## Load time from after the issue (c4 - c3), and sample checks\n')
    print('| row | load p50 (c4 - c3) | samples per block | missing consumer stamp (all blocks) | c4 < c3 |'); print('|---' * 5 + '|')
    for lab, s in ALL:
        print(f'| {lab} | {agg(per_board(g, {**s, "ts": 1}, "ldi50"), 0)} | {agg(per_board(g, {**s, "ts": 1}, "n"), 0)} | '
              f'{agg(per_board(g, {**s, "ts": 1}, "bad"), 0)} | {agg(per_board(g, {**s, "ts": 1}, "neg"), 0)} |')
    print()
    print('## Histogram of the number of loads in flight at the issue (all boards and rounds pooled; share of samples, %)\n')
    print('| row | ' + ' | '.join(str(i) for i in range(13)) + ' |'); print('|---' * 14 + '|')
    for lab, s in ALL:
        h = np.zeros(13)
        for k, v in g.items():
            if k[6] == 1 and all(k[i] == s[a] for a, i in dict(arm=1, I=2, data=3, n=4, h=5).items()):
                for r in v: h += np.array(r['ts_infh'])
        print(f'| {lab} | ' + ' | '.join(f'{100 * x / max(h.sum(), 1):.0f}' for x in h) + ' |')
    print()


if __name__ == '__main__':
    main({'smoke': 'bxts_smoke', 'main': 'bxts', 'v1': 'bxts_v1'}[sys.argv[1] if len(sys.argv) > 1 else 'main'])
