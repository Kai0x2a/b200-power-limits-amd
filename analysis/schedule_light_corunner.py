"""Clock levers (build/schedule), sets qo, qk and qn (jobs in lmdata.JOBS or JOB_QO / JOB_QK / JOB_QN).
qo: order after a burst. Gain of the copy-(or chase-)in-slot arm over the FFMA-in-slot arm, T_HFX / T_HXF - 1, per data fill.
qk: SM split with co-runner X (P chase, F FFMA, C copy). Gain of S<n>-X over Ap-X, T_Ap / T_S - 1, per data fill.
qn: the same as qk with n = 96 and 112 in one job.
Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1. Claimable = same sign on all boards and |value| > 1 %.
Time per arm = last SM to finish. Medians per board over rounds; cells are median [min, max] over boards."""
import collections
import numpy as np
from lmdata import F, job, table, h2
from schedule_shared_pools import load, per_board, ph

KC, KF, KP = (2, 4), (5, 6), (7, 8)   # copy, FFMA, chase (quota and pool kinds)


def same(d):
    return len({np.sign(v) for v in d.values()}) == 1 and all(abs(v) > 1 for v in d.values())


def gains(M, ref, arm):
    sp = {}
    for dt in ('urand', 'zero'):
        a, x = M.get((ref, dt), {}), M.get((arm, dt), {})
        sp[dt] = {b: 100 * (a[b]['T'] / x[b]['T'] - 1) for b in a if b in x}
    cap = {b: 100 * ((1 + sp['urand'][b] / 100) / (1 + sp['zero'][b] / 100) - 1) for b in sp['urand'] if b in sp['zero']}
    return sp['urand'], sp['zero'], cap


def qo():
    R = load('qo')
    def fn(r):
        out = dict(T=r['total_ms'], E=r['energy_J'])
        for nm, ks in (('C', KC), ('F', KF), ('P', KP), ('H', (1, 3))):
            d, c = ph(r, ks)
            out[nm] = d.sum() if len(d) else np.nan
            out[nm + 'clk'] = float(np.median(c)) if len(c) else np.nan
        return out
    M = per_board(R, None, fn)
    h2('qo: total time and time per kind (sum over phases, median SM), per arm')
    body = []
    for arm in ('O1-HCF', 'O1-HFC', 'O4-HCF', 'O4-HFC', 'O4-HPF', 'O4-HFP'):
        for dt in ('urand', 'zero'):
            m = M.get((arm, dt))
            if not m: continue
            body.append([arm, dt] + [F({b: v[f] for b, v in m.items()}, fm) for f, fm in
                                     (('T', '%.1f'), ('H', '%.1f'), ('C', '%.1f'), ('P', '%.1f'), ('F', '%.1f'), ('Fclk', '%.0f'), ('E', '%.0f'))])
    table(['arm', 'data', 'total ms', 'heavy ms', 'copy ms', 'chase ms', 'FFMA ms', 'FFMA clock MHz', 'energy J'], body)
    h2('qo: gain of light-in-slot (HXF) over FFMA-in-slot (HFX), T_HFX / T_HXF - 1 (%)')
    body = []
    for ref, arm in (('O1-HFC', 'O1-HCF'), ('O4-HFC', 'O4-HCF'), ('O4-HFP', 'O4-HPF')):
        u, z, cap = gains(M, ref, arm)
        if not u or not z: continue
        body.append([f'{arm} vs {ref}'] + [F(d, '%+.2f') for d in (u, z, cap)] + ['yes' if same(u) else 'no', 'yes' if same(cap) else 'no', len(cap)])
    table(['pair', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'boards'], body)
    h2('qo: where the time goes, urand, HXF minus HFX (ms): FFMA time, light-X time')
    body = []
    for ref, arm, x in (('O1-HFC', 'O1-HCF', 'C'), ('O4-HFC', 'O4-HCF', 'C'), ('O4-HFP', 'O4-HPF', 'P')):
        a, b_ = M.get((arm, 'urand'), {}), M.get((ref, 'urand'), {})
        bs = [b for b in a if b in b_]
        if not bs: continue
        body.append([f'{arm} - {ref}'] + [F({b: a[b][f] - b_[b][f] for b in bs}, '%+.2f') for f in ('F', x, 'H', 'T')])
    table(['pair', 'FFMA ms', 'X ms', 'heavy ms', 'total ms'], body)


def qk():
    R = load('qk')
    def fn(r):
        d0, c0 = ph(r, (1, 3))
        return dict(T=r['total_ms'], E=r['energy_J'], Hclk=float(np.median(c0)) if len(c0) else np.nan)
    M = per_board(R, None, fn)
    h2('qk: total time, heavy clock (group 0) and energy per arm')
    body = []
    for x in ('P', 'F', 'C'):
        for a in ('Ap', 'S112', 'S128'):
            for dt in ('urand', 'zero'):
                m = M.get((f'{a}-{x}', dt))
                if m: body.append([f'{a}-{x}', dt] + [F({b: v[f] for b, v in m.items()}, fm) for f, fm in (('T', '%.1f'), ('Hclk', '%.0f'), ('E', '%.0f'))])
    table(['arm', 'data', 'total ms', 'heavy clock MHz', 'energy J'], body)
    h2('qk: gain of the split over Ap-X, T_Ap / T_S - 1 (%), and the cap-attributable part')
    body = []
    for x in ('P', 'F', 'C'):
        for a in ('S112', 'S128'):
            u, z, cap = gains(M, f'Ap-{x}', f'{a}-{x}')
            if not u or not z: continue
            ea = {b: 100 * (M[(f'Ap-{x}', 'urand')][b]['E'] / M[(f'{a}-{x}', 'urand')][b]['E'] - 1) for b in u}
            body.append([f'{a}-{x}'] + [F(d, '%+.2f') for d in (u, z, cap)] + ['yes' if same(u) else 'no', 'yes' if same(cap) else 'no', F(ea, '%+.1f'), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'energy Ap/S - 1 urand %', 'boards'], body)
    print('\nEnergy counter is coarse (about +-50 J per launch).')


def grp(R, fn):   # (arm, data) -> board -> list of fn(row)
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R: g[(r['arm'], r['data'])][r['gpu']].append(fn(r))
    return g


S_MODEL = {2: 0.19, 4: 0.19, 5: 1.03, 6: 1.03, 7: 0.60, 8: 0.60}   # s per light kind (s3, job 24636); copy, FFMA, chase
NAME = {2: 'copy', 5: 'FFMA', 7: 'chase'}


def qo_smodel():
    """Each light phase of qo, urand vs zero of the same arm: measured extra time vs the s model.
    c = phase clock urand / phase clock zero (time-mean per SM, median SM); predicted extra = d_zero * (1 / (1 - s (1 - c)) - 1)."""
    R = load('qo')
    G = grp(R, lambda r: (np.array(r['ph_kind']), np.array(r['ph_dur_med_ms']), np.array(r['ph_clk_med'])))
    h2('qo: extra time of each light kind with urand vs zero (sum over the phases of that kind, ms): measured and s model')
    body = []
    for arm in ('O1-HCF', 'O1-HFC', 'O4-HCF', 'O4-HFC', 'O4-HPF', 'O4-HFP'):
        U, Z = G.get((arm, 'urand'), {}), G.get((arm, 'zero'), {})
        for k in (2, 5, 7):
            meas, pred, cs = {}, {}, {}
            for b in U:
                if b not in Z: continue
                du = np.median([x[1] for x in U[b]], 0); cu = np.median([x[2] for x in U[b]], 0)
                dz = np.median([x[1] for x in Z[b]], 0); cz = np.median([x[2] for x in Z[b]], 0)
                m = U[b][0][0] == k
                if not m.any(): continue
                c = cu[m] / cz[m]
                meas[b] = float((du[m] - dz[m]).sum()); pred[b] = float((dz[m] * (1 / (1 - S_MODEL[k] * (1 - c)) - 1)).sum()); cs[b] = float(np.mean(c))
            if meas:
                body.append([arm, NAME[k], F(cs, '%.3f'), F(meas, '%+.2f'), F(pred, '%+.2f'), F({b: meas[b] - pred[b] for b in meas}, '%+.2f')])
    table(['arm', 'kind', 'mean c (urand / zero clock)', 'measured extra ms', 's-model extra ms', 'measured - model ms'], body)


def qk_timeline(s='qk', arms=None):
    """Split arms: when each group finishes, who does which work, and the clock and per-SM rate of each group."""
    R = load(s)
    def fn(r):
        n0 = r['nh']; n1 = 148 - n0; P = r['poolH']; X = r['poolF'] or r['poolP'] or r['poolC']
        out = dict(T=r['total_ms'], Hdone=r['ph_end_max_ms'][0], Hclk=r['ph_clk_med'][0], Hrate=r['ph_work'][0] / r['ph_dur_med_ms'][0] / n0,
                   tailclk=r['ph_clk_med'][1], tail=r['total_ms'] - r['ph_end_max_ms'][0])
        if n1:
            out.update(Xdone1=r['g1_ph_end_max_ms'][0], Xclk1=r['g1_ph_clk_med'][0], Xrate1=r['g1_ph_work'][0] / r['g1_ph_dur_med_ms'][0] / n1,
                       Xshare1=100 * r['g1_ph_work'][0] / X, Hshare1=100 * r['g1_ph_work'][1] / P)
        else:   # Ap: X runs on all 148 SMs after the MMA
            out.update(Xclk1=r['ph_clk_med'][1], Xrate1=r['ph_work'][1] / r['ph_dur_med_ms'][1] / 148)
        return out
    G = grp(R, fn)
    M = {k: {b: {f: float(np.median([x.get(f, np.nan) for x in v])) for f in v[0]} for b, v in bb.items()} for k, bb in G.items()}
    unit = {'P': 'hops', 'F': 'units', 'C': 'B'}
    h2(f'{s}: split timeline. MMA group (group 0) and co-runner group (group 1); times from the launch start (ms)')
    body = []
    for x in ('P', 'F', 'C'):
        for a in (arms or ('S112', 'S128')):
            for dt in ('urand', 'zero'):
                m = M.get((f'{a}-{x}', dt))
                if not m: continue
                body.append([f'{a}-{x}', dt] + [F({b: v[f] for b, v in m.items()}, fm) for f, fm in
                    (('T', '%.1f'), ('Hdone', '%.1f'), ('Xdone1', '%.1f'), ('tail', '%.1f'), ('Xshare1', '%.0f'), ('Hshare1', '%.1f'))])
    table(['arm', 'data', 'total ms', 'MMA pool done', 'co-runners done with X', 'tail after MMA pool (all SMs on X)', 'X done by co-runners %', 'MMA done by co-runners %'], body)
    h2(f'{s}: clock and per-SM rate of each group. MMA: group 0 Hp phase. X: co-runners (split) or all 148 SMs after the MMA (Ap)')
    body = []
    for x in ('P', 'F', 'C'):
        for a in ('Ap',) + tuple(arms or ('S112', 'S128')):
            for dt in ('urand', 'zero'):
                m = M.get((f'{a}-{x}', dt))
                if not m: continue
                body.append([f'{a}-{x}', dt] + [F({b: v[f] for b, v in m.items()}, fm) for f, fm in
                    (('Hclk', '%.0f'), ('Hrate', '%.1f'), ('Xclk1', '%.0f'), ('Xrate1', '%.4g'), ('tailclk', '%.0f'))])
    table(['arm', 'data', 'MMA clock MHz', 'MMA batches / ms / SM', 'X clock MHz', f'X work / ms / SM', 'X clock, group 0 after the MMA MHz'], body)
    print('\nX work units: chase = hops, FFMA = units (4 x 256 FFMA per lane, one warp), copy = bytes (read + write).')


def qn():
    """Set qn (one job): the split gains of S96 and S112 against Ap-X, with the MMA clock of the split (urand)."""
    R = load('qn')
    def fn(r):
        d0, c0 = ph(r, (1, 3))
        return dict(T=r['total_ms'], Hclk=float(np.median(c0)) if len(c0) else np.nan)
    M = per_board(R, None, fn)
    h2(f'qn (job {job("qn")}): gain of the split over Ap-X (%), n = 96 and 112, same job')
    body = []
    for x in ('P', 'F', 'C'):
        for a in ('S96', 'S112'):
            u, z, cap = gains(M, f'Ap-{x}', f'{a}-{x}')
            if not u or not z: continue
            hc = {b: v['Hclk'] for b, v in M[(f'{a}-{x}', 'urand')].items()}
            body.append([f'{a}-{x}'] + [F(d, '%+.2f') for d in (u, z, cap)] + ['yes' if same(u) else 'no', 'yes' if same(cap) else 'no', F(hc), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'MMA clock urand MHz', 'boards'], body)


def qn_timeline(): qk_timeline('qn', ('S96', 'S112'))


if __name__ == '__main__':
    import sys
    for s in (sys.argv[1:] or ('qo', 'qo_smodel', 'qk', 'qk_timeline', 'qn', 'qn_timeline')): globals()[s]()
