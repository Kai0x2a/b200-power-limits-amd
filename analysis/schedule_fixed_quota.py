"""G4: schedule test with fixed work (build/schedule). Set q4, job 24634. Knob: the schedule. Same MMA batches and copy bytes per SM in every arm.
Arms: A = all heavy then all copy; B40/B20/B80 = 15/30/8 chunks of (heavy, copy); D40 = 15 x (heavy chunk, 20 ms idle), then all copy.
Cap-attributable gain of arm X = (T_A / T_X)_urand / (T_A / T_X)_zero. Time split (adds exactly per SM, median SM): heavy, copy, idle.
Energy from the board energy counter (coarse: about +-50 J per launch at this length; read as secondary).
Claim only if the sign is the same on all boards and the effect is above 1 %."""
import collections, glob, json, os
import numpy as np
from lmdata import DIRS, job, F, table, h2

def load():
    rows = []
    for d in DIRS:
        for f in sorted(glob.glob(f'{d}/q4_{job("q4")}_r*.jsonl')):
            cfg = [dict(t.split('=', 1) for t in l.split()) for l in open(f[:-6] + '.cfg') if l.strip()]
            for l in open(f):
                r = json.loads(l)
                if not r['reset_ok']: continue
                r['gpu'] = r['bus'][5:7]; r['arm'] = cfg[r['idx']]['arm']; rows.append(r)
    return rows

def split(r):
    k = np.array(r['ph_kind']); d = np.array(r['ph_dur_med_ms'])
    return dict(T=r['total_ms'], H=d[k == 1].sum(), C=d[k == 2].sum(), G=d[k == 0].sum(), E=r['energy_J'])

def main():
    R = load(); med = collections.defaultdict(dict)
    for key in {(r['arm'], r['hr'], r['data']) for r in R}:
        g = collections.defaultdict(list)
        for r in R:
            if (r['arm'], r['hr'], r['data']) == key: g[r['gpu']].append(split(r))
        med[key] = {b: {f: float(np.median([x[f] for x in v])) for f in v[0]} for b, v in g.items()}
    for hr in ('none', 'all'):
        h2(f'hr={hr}: time per arm (ms) and split into heavy / copy / idle phases (median SM), median [min, max] over boards')
        body = []
        for arm in ('A', 'B40', 'B20', 'B80', 'D40'):
            for d in ('urand', 'zero'):
                m = med.get((arm, hr, d))
                if m: body.append([arm, d] + [F({b: v[f] for b, v in m.items()}, '%.1f') for f in ('T', 'H', 'C', 'G', 'E')])
        table(['arm', 'data', 'total ms', 'heavy ms', 'copy ms', 'idle ms', 'energy J'], body)
        h2(f'hr={hr}: speed-up vs A, T_A / T_X - 1 (%), and the cap-attributable part')
        body = []
        for arm in ('B40', 'B20', 'B80', 'D40'):
            sp = {}
            for d in ('urand', 'zero'):
                a, x = med.get(('A', hr, d), {}), med.get((arm, hr, d), {})
                sp[d] = {b: a[b]['T'] / x[b]['T'] for b in a if b in x}
            if not sp['urand']: continue
            cap = {b: sp['urand'][b] / sp['zero'][b] for b in sp['urand'] if b in sp['zero']}
            same = len({np.sign(v - 1) for v in cap.values()}) == 1 and all(abs(v - 1) > 0.01 for v in cap.values())
            ea = {b: med[('A', hr, 'urand')][b]['E'] / med[(arm, hr, 'urand')][b]['E'] for b in sp['urand']}
            body.append([arm, F({b: 100 * (v - 1) for b, v in sp['urand'].items()}, '%+.2f'), F({b: 100 * (v - 1) for b, v in sp['zero'].items()}, '%+.2f'),
                         F({b: 100 * (v - 1) for b, v in cap.items()}, '%+.2f'), 'yes' if same else 'no', F({b: 100 * (v - 1) for b, v in ea.items()}, '%+.1f'), len(cap)])
        table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'claimable (same sign, > 1 %, all boards)', 'energy A/X - 1 urand %', 'boards'], body)
    print('\nPrediction (before the run): B40 faster than A by about the sustained loss on the heavy part (~10 %) minus ~15 x 0.1 ms dips; zero < 1 %.')

if __name__ == '__main__': main()
