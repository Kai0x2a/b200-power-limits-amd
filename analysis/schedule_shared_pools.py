"""Scheduling trade-off (follow-up to G4), build/schedule, sets qd and qt (job in lmdata.JOBS).
qd: copy work fixed (15 chunks of CQ/15 per SM); knob = what sits between chunks. Extra copy time per chunk vs C1 (one long copy).
qt: same pooled work (G4 totals); knob = schedule. Speed-up vs A and (SM splits) vs Ap per data fill; cap-attributable = urand gain / zero gain.
Time per arm = last SM to finish. Medians per board over rounds; cells are median [min, max] over boards."""
import collections, json
import numpy as np
from lmdata import files, job, F, table, h2

def load(s):
    rows = []
    for f in files(s, job(s)):
        cfg = [dict(t.split('=', 1) for t in l.split()) for l in open(f[:-6] + '.cfg') if l.strip()]
        for l in open(f):
            r = json.loads(l)
            if not r['reset_ok']: continue
            r['gpu'] = r['bus'][5:7]; r['arm'] = cfg[r['idx']]['arm']; rows.append(r)
    return rows

def per_board(R, key, fn):
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R: g[(r['arm'], r['data'])][r['gpu']].append(fn(r))
    return {k: {b: {f: float(np.median([x[f] for x in v])) for f in v[0]} for b, v in bb.items()} for k, bb in g.items()}

def ph(r, kinds, g=''):
    k = np.array(r[g + 'ph_kind']); d = np.array(r[g + 'ph_dur_med_ms']); c = np.array(r[g + 'ph_clk_med'])
    m = np.isin(k, kinds); return d[m], c[m]

def qd():
    R = load('qd')
    def fn(r):
        d, c = ph(r, (2,)); dh, ch = ph(r, (1,))
        return dict(C=d.sum(), first=d[0], last=np.median(d[-5:]), clk=np.median(c), Hclk=np.median(ch) if len(ch) else np.nan, T=r['total_ms'])
    M = per_board(R, None, fn)
    h2('qd: copy time (sum over chunks, median SM) and extra time per chunk vs one long copy (C1)')
    body = []
    for arm in ('C1', 'CG0', 'CG1', 'CG5', 'CG20', 'CH5', 'CH20'):
        for dt in ('zero', 'urand'):
            m, ref = M.get((arm, dt)), M.get(('C1', dt))
            if not m: continue
            body.append([arm, dt, F({b: v['C'] for b, v in m.items()}, '%.1f'), F({b: (v['C'] - ref[b]['C']) / (1 if arm == 'C1' else 15) for b, v in m.items() if b in ref}, '%+.2f'),
                         F({b: v['first'] for b, v in m.items()}, '%.2f'), F({b: v['last'] for b, v in m.items()}, '%.2f'),
                         F({b: v['clk'] for b, v in m.items()}), F({b: v['Hclk'] for b, v in m.items()})])
    table(['arm', 'data', 'copy ms (sum)', 'extra ms per chunk', 'first chunk ms', 'last 5 chunks ms (median)', 'copy clock MHz', 'MMA-gap clock MHz'], body)

def speedup(M, ref, arms, title):
    h2(title)
    body = []
    for arm in arms:
        sp = {}
        for dt in ('urand', 'zero'):
            a, x = M.get((ref, dt), {}), M.get((arm, dt), {})
            sp[dt] = {b: a[b]['T'] / x[b]['T'] for b in a if b in x}
        if not sp['urand'] or not sp['zero']: continue
        cap = {b: sp['urand'][b] / sp['zero'][b] for b in sp['urand'] if b in sp['zero']}
        same = lambda d: len({np.sign(v - 1) for v in d.values()}) == 1 and all(abs(v - 1) > 0.01 for v in d.values())
        ea = {b: M[(ref, 'urand')][b]['E'] / M[(arm, 'urand')][b]['E'] for b in sp['urand']}
        body.append([arm] + [F({b: 100 * (v - 1) for b, v in d.items()}, '%+.2f') for d in (sp['urand'], sp['zero'], cap)]
                    + ['yes' if same(sp['urand']) else 'no', 'yes' if same(cap) else 'no', F({b: 100 * (v - 1) for b, v in ea.items()}, '%+.1f'), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', f'energy {ref}/X - 1 urand %', 'boards'], body)

def qt():
    R = load('qt')
    def fn(r):
        d0, c0 = ph(r, (1, 3)); out = dict(T=r['total_ms'], E=r['energy_J'], Hclk=np.median(c0) if len(c0) else np.nan)
        cend = [e for k, e in zip(r['ph_kind'] + r.get('g1_ph_kind', []), r['ph_end_max_ms'] + r.get('g1_ph_end_max_ms', [])) if k in (2, 4)]
        out['Cend'] = max(cend); return out
    M = per_board(R, None, fn)
    ARMS = ('A', 'Ap', 'Ac', 'B10', 'B20', 'S96', 'S112', 'S128', 'S136', 'S144')
    h2('qt: total time, copy finish time, heavy clock (group 0) and energy per arm')
    body = []
    for arm in ARMS:
        for dt in ('urand', 'zero'):
            m = M.get((arm, dt))
            if m: body.append([arm, dt] + [F({b: v[f] for b, v in m.items()}, fm) for f, fm in (('T', '%.1f'), ('Cend', '%.1f'), ('Hclk', '%.0f'), ('E', '%.0f'))])
    table(['arm', 'data', 'total ms', 'copy pool done at ms', 'heavy clock MHz (median SM, group 0)', 'energy J'], body)
    speedup(M, 'A', ARMS[1:], 'qt: speed-up vs A (quota copy), T_A / T_X - 1 (%), and the cap-attributable part (urand gain / zero gain)')
    speedup(M, 'Ap', ('Ac', 'S96', 'S112', 'S128', 'S136', 'S144'), 'qt: SM splits vs Ap (same pooled code, sequential), T_Ap / T_X - 1 (%)')
    print('\nClaimable = same sign on all boards and above 1 %. Energy counter is coarse (about +-50 J per launch).')

if __name__ == '__main__': qd(); qt()
