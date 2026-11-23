"""HM: does HBM bandwidth follow the SM clock? Set hm (build/burst logs NVML_CLOCK_MEM as nv_memmhz at 1 ms).
Clock locking is not permitted for users, so the cap is the lever: 10 slices of light kind X (4 ms each), each right after an
H30 burst (after H300). urand: the cap cuts the SM clock in the slices. zero: no cut (control, same schedule). rest: no bursts.
Per slice: speed = work(urand) / work(zero), c = time-mean SM clock (urand) / (zero) (all-SM clock64 series).
s fit (as s3): speed = 1 / (s / c + 1 - s), least squares in (1/c - 1, 1/speed - 1) over the slices of all rounds of one board.
s = 1: the kind follows the SM clock fully (FFMA control). s = 0: it does not follow it at all.
Copy BW (TB/s) = bytes read + written / slice time. Claim rule as before: the same result on all boards."""
import collections
import numpy as np
from lmdata import load, F, table, h2

KIND = dict(C=2, F=3, P=8)
NAME = dict(C='HBM copy', F='FFMA (control)', P='pointer chase')

def wmean(r, a, b):
    x = r['tr'][8, 0]; m = (r['t'] >= a) & (r['t'] < b) & (x > 0)
    return float(x[m].mean()) if m.any() else np.nan

def slices(r):
    k = KIND[r['cfg']['X']]
    return [(r['ph_start_ms'][i], r['ph_end_ms'][i], r['ph_light'][i]) for i, kk in enumerate(r['ph_kind']) if kk == k]

def mem(r, a=None, b=None):
    t = np.array(r['nv_t_ms']); m = np.array(r['nv_memmhz'])
    if a is not None: s = (t >= a) & (t < b); m = m[s]
    return m

def main():
    R = load('hm')
    if 'nv_memmhz' not in R[0]: raise SystemExit('rows have no nv_memmhz: rebuild build/burst (make)')
    boards = sorted({r['gpu'] for r in R})
    print(f'rows: {len(R)} (reset_ok), boards: {", ".join(boards)}')

    # 1. HBM clock over all NVML samples, by arm and data
    h2('HBM clock (NVML_CLOCK_MEM, 1 ms samples over the whole launch)')
    body = []
    for arm in ('int', 'long', 'rest'):
        for d in ('urand', 'zero'):
            rs = [r for r in R if r['cfg']['arm'] == arm and r['data'] == d]
            if not rs: continue
            m = np.concatenate([mem(r) for r in rs]); t = np.concatenate([np.array(r['nv_t_ms']) for r in rs])
            rsn = np.concatenate([np.array(r['nv_rsn']) for r in rs]); m4 = m[(rsn & 4) > 0]
            body.append([arm, d, len(rs), len(m), ', '.join(f'{v}: {n}' for v, n in zip(*np.unique(m, return_counts=True))),
                         len(m4), ', '.join(f'{v}' for v in np.unique(m4)) if len(m4) else '-'])
    table(['arm', 'data', 'launches', 'samples', 'HBM MHz: samples', 'samples with 0x4 (SW power cap)', 'HBM MHz when 0x4'], body)

    # 2. per kind: speed vs clock in the slices (int arm)
    out = []
    for X in ('F', 'P', 'C'):
        per = collections.defaultdict(lambda: collections.defaultdict(list))   # per[g][(data, slice)] = [(clock, work, bw, ms)]
        for r in R:
            if r['cfg']['arm'] != 'int' or r['cfg']['X'] != X: continue
            for j, (a, b, w) in enumerate(slices(r)): per[r['gpu']][(r['data'], j)].append((wmean(r, a, b), w, w / (b - a) * 1e-9, np.median(mem(r, a, b))))
        rest = collections.defaultdict(list)
        for r in R:
            if r['cfg']['arm'] == 'rest' and r['cfg']['X'] == X:
                for a, b, w in slices(r): rest[r['gpu']].append((wmean(r, a, b), w))
        S, C, SP, RZ, BWu, BWz, MEMU = {}, {}, {}, {}, {}, {}, {}
        for g, p in per.items():
            x, y, cs, sps = [], [], [], []
            for j in range(10):
                if ('urand', j) not in p or ('zero', j) not in p: continue
                cu = np.median([v[0] for v in p[('urand', j)]]); cz = np.median([v[0] for v in p[('zero', j)]])
                wu = np.median([v[1] for v in p[('urand', j)]]); wz = np.median([v[1] for v in p[('zero', j)]])
                c, sp = cu / cz, wu / wz; cs.append(c); sps.append(sp); x.append(1 / c - 1); y.append(1 / sp - 1)
            x, y = np.array(x), np.array(y)
            S[g] = float((x * y).sum() / (x ** 2).sum()); C[g] = float(np.mean(cs)); SP[g] = float(np.mean(sps))
            BWu[g] = np.median([v[2] for k, vs in p.items() if k[0] == 'urand' for v in vs])
            BWz[g] = np.median([v[2] for k, vs in p.items() if k[0] == 'zero' for v in vs])
            MEMU[g] = np.median([v[3] for k, vs in p.items() if k[0] == 'urand' for v in vs])
            if rest[g]:
                wr = np.median([w for _, w in rest[g]]); wz = np.median([v[1] for k, vs in p.items() if k[0] == 'zero' for v in vs]); RZ[g] = wz / wr
        loss = {g: 100 * (1 - SP[g]) for g in SP}; cut = {g: 100 * (1 - C[g]) for g in C}
        out.append([NAME[X], F(cut, '%.1f'), F(loss, '%.1f'), F({g: loss[g] / cut[g] for g in loss}, '%.2f'), F(S, '%.2f'),
                    F(RZ, '%.3f'), F(BWu, '%.2f') if X == 'C' else '-', F(BWz, '%.2f') if X == 'C' else '-', F(MEMU, '%.0f'), len(S)])
        h2(f'{NAME[X]}: per board, mean over the 10 slices')
        table(['board', 'SM clock cut %', 'speed loss %', 'loss / cut', 's'], [[g, f'{cut[g]:.1f}', f'{loss[g]:.1f}', f'{loss[g] / cut[g]:.2f}', f'{S[g]:.2f}'] for g in sorted(S)])
    h2('Summary: light work in 4 ms slices between H30 bursts, urand against zero (median [min, max] over boards)')
    table(['kind', 'SM clock cut %', 'speed loss %', 'loss / cut', 's fit', 'zero / rest speed', 'BW urand TB/s', 'BW zero TB/s', 'HBM MHz in urand slices', 'boards'], out)
    print('\nzero / rest speed: the same slices with zero-data bursts against no bursts at all (1.000 = the zero burst itself does not slow X).')
    print('BW = (bytes read + written) / slice time, the copy counter of the burst kernel (= DRAM bytes by ncu for the first 50 ms of copy).')

    # 3. long arm: copy after a 1500 ms burst
    h2('Copy (40 ms) right after a 1500 ms burst, urand against zero')
    sp, cc, mm = {}, {}, {}
    for g in boards:
        u = [r for r in R if r['gpu'] == g and r['cfg']['arm'] == 'long' and r['data'] == 'urand']
        z = [r for r in R if r['gpu'] == g and r['cfg']['arm'] == 'long' and r['data'] == 'zero']
        if not (u and z): continue
        f = lambda rs, fn: np.median([fn(r, *slices(r)[0]) for r in rs])
        sp[g] = f(u, lambda r, a, b, w: w) / f(z, lambda r, a, b, w: w)
        cc[g] = f(u, lambda r, a, b, w: wmean(r, a, b)) / f(z, lambda r, a, b, w: wmean(r, a, b))
        hi = [r for r in u]; mm[g] = float(np.median(np.concatenate([mem(r, r['ph_start_ms'][1], r['ph_end_ms'][1]) for r in hi])))
    table(['quantity', 'value'], [['SM clock cut %', F({g: 100 * (1 - v) for g, v in cc.items()}, '%.1f')],
                                  ['copy speed loss %', F({g: 100 * (1 - v) for g, v in sp.items()}, '%.1f')],
                                  ['HBM MHz during the 1500 ms burst (urand)', F(mm, '%.0f')]])

if __name__ == '__main__': main()
