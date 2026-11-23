"""Cross-domain throttle (set cdx, plans/cross_domain_throttle.md). Usage: cd analysis && LM_DATA=../data/clock_domains
LM_TRACES=<traces dir> JOB_CDX=<job> python cross_domain_throttle.py   (make the data first: data/clock_domains/README.md).
 When the power cap acts, does the clock cut stay in the clock domains that run MMA,
or does it also reach the domains that run only the FFMA ruler?

Each launch: G50, M1200, G300, gap=dense (ruler FFMA on every SM in every phase). The M phase runs MMA on every SM of the
domains in mdom (arms L0-L4, B0) or on mk=112 SMs spread over all domains (S112). Each arm has data=urand (cap acts) and zero.
Per row and window: c_L = SM-weighted time-mean clock of the light domains, c_H = the same for the MMA domains (trace series
0-7 = median over the SMs of one domain, from the row's own map `doms`). dL = c_L(urand) - c_L(zero), dH likewise, per board;
k = dL / dH where |dH| >= 40 MHz. Time means, not medians (light_work_vs_clock.wmean). Per board: median over the 3 rounds.
Tables: median [min, max] over boards, variant A and B boards in separate rows.
Claim rule (schedule_fixed_quota): an effect counts only if it has the same sign on all boards and the median is more than 20 MHz.
The predictions in the plan are a reference only; they are listed at the end and do not drive the tables."""
import collections, glob, json, os, re
import numpy as np
from lmdata import DIRS, job, load, F, stats, table, h2

WIN_M = [(0, 0.3), (0.3, 1), (1, 2), (2, 10), (10, 40), (40, 400), (400, 1200)]   # ms after M start
WIN_P = [(0, 20), (20, 50), (50, 100), (100, 300)]                                  # ms after M end
ARMS = ['L0', 'L1', 'L2a', 'L2b', 'L2c', 'L3', 'L4', 'S112', 'B0']
VARIANT = {'9D': 'A', 'C3': 'A', '1B': 'B', '52': 'B', '61': 'B', 'D1': 'B', 'DF': 'B'}


def wm(r, d, a, b, q=0):
    x = r['tr'][d, q]; m = (r['t'] >= a) & (r['t'] < b) & (x > 0)
    return float(x[m].mean()) if m.any() else np.nan


def grp(r, ds, a, b, q=0):
    """SM-weighted mean over domains ds of the time-mean of series d."""
    v = [(wm(r, d, a, b, q), len(r['doms'][d])) for d in ds]; v = [(x, w) for x, w in v if x == x]
    return sum(x * w for x, w in v) / sum(w for _, w in v) if v else np.nan


def row_vals(r):
    i = int(np.argmax(r['ph_batches'])); a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]
    H = r['mdom'] or None; L = [d for d in range(8) if H and d not in H]
    out = {'M': (a, b)}
    for tag, base, wins in (('m', a, WIN_M), ('p', b, WIN_P)):
        for w0, w1 in wins:
            lo, hi = base + w0, base + w1
            out[(tag, w0, w1)] = dict(cL=grp(r, L, lo, hi) if L else np.nan, cH=grp(r, H, lo, hi) if H else wm(r, 8, lo, hi),
                                      fL=grp(r, L, lo, hi, 1) if L else np.nan, fH=grp(r, H, lo, hi, 1) if H else wm(r, 8, lo, hi, 1), call=wm(r, 8, lo, hi))
    # NVML power and 0x4 lag the kernel by ~150-250 ms and are smoothed (smoke job 24789), so read them over M 400-1200 ms only
    t = np.array(r['nv_t_ms']); w = np.array(r['nv_w']); s = np.array(r['nv_rsn']); m = (t >= a + 400) & (t < b)
    out['W'] = float(w[m].mean()) if m.any() else np.nan
    out['f4'] = float(((s[m] & 4) > 0).mean()) if m.any() else np.nan
    out['rate'] = r['ph_batches'][i] / max(r['n_mma_sm'], 1) / (b - a)          # MMA batches per MMA SM per ms
    return out


def per_board(R, arm, data, fn):
    """{board: median over rounds of fn(row values)}."""
    g = collections.defaultdict(list)
    for r in R:
        if r['arm'] == arm and r['data'] == data:
            v = fn(r['v'])
            if v == v: g[r['gpu']].append(v)
    return {k: float(np.median(v)) for k, v in g.items()}


def diff(a, b): return {k: a[k] - b[k] for k in a if k in b}


def claim(per):
    v = [x for x in per.values() if x == x]
    return 'yes' if v and abs(np.median(v)) > 20 and (all(x > 0 for x in v) or all(x < 0 for x in v)) else ''


def split(per):
    """[(label, sub-dict)] for all boards, variant A, variant B."""
    out = [('all', per)]
    for v in 'AB':
        s = {k: x for k, x in per.items() if VARIANT.get(k) == v}
        if s: out.append((v, s))
    return out


def map_check(jb):
    rows = []
    for d in DIRS:
        for f in sorted(glob.glob(f'{d}/domx_{jb}_r*.jsonl')):
            bus = re.search(r'bus=(\S+)', open(f[:-6] + '.err').read()).group(1); v = VARIANT.get(bus.split(':')[1].upper(), '?')
            res = {}
            for l in open(f):
                j = json.loads(l)
                if j.get('name') != 'dom': continue
                clk = {s[0]: s[3] / s[4] * 1e3 for s in j['sm'] if s[4]}; top = max(clk.values())
                res[int(j['pat'][4:])] = sorted(k for k, x in clk.items() if x < 0.97 * top)
            want = {'A': {144: 0, 146: 0}, 'B': {144: 6, 146: 8}}.get(v, {})   # lowest SM of D0 / D3 / D4
            ok = all(res.get(sm, [None])[0] == lo for sm, lo in want.items()) if want else False
            rows.append([bus, v] + [f'{len(res.get(sm, []))} SMs from {res.get(sm, ["-"])[0]}' for sm in (144, 146)] + ['OK' if ok else 'MISMATCH'])
    return rows


def main():
    jb = job('cdx'); R = load(os.environ.get('CDX_SET', 'cdx'), jb)   # CDX_SET=cds: run on the smoke set
    for r in R: r['arm'] = r['cfg']['arm']
    pre = [r for r in R if r['arm'] in ('idle', 'H100')]
    R = [r for r in R if r['arm'] in ARMS]
    for r in R: r['v'] = row_vals(r)
    boards = sorted({r['gpu'] for r in R})
    print(f'# Cross-domain throttle tables (set cdx, job {jb})\n\nBoards: {", ".join(f"{b} ({VARIANT.get(b, "?")})" for b in boards)}. '
          f'Rows after reset check: {len(R)} arm launches, {len(pre)} board-check launches.')

    h2('1. Map check (domx): MMA with zero data on SM 144 and on SM 146; the SMs that slow down')
    table(['board', 'variant from bus', 'SM 144', 'SM 146', 'result'], map_check(jb))
    h2('Board check: idle clock and H100 clock (all-SM series, time mean)')
    body = []
    for b in boards:
        idl = [wm(r, 8, 100, 1400) for r in pre if r['gpu'] == b and r['arm'] == 'idle']
        h = [wm(r, 8, 2, 100) for r in pre if r['gpu'] == b and r['arm'] == 'H100']
        body.append([b, f'{np.median(idl):.0f}' if idl else 'n/a', f'{np.median(h):.0f}' if h else 'n/a'])
    table(['board', 'idle MHz', 'H100 2-100 ms MHz'], body)

    h2('Clock of each domain with zero data (no cap), M 40-1200 ms. MMA domains in brackets')
    print('This is the domain test with whole domains: MMA slows every SM of its own domain and no SM of the other domains.\n')
    body = []
    for arm in ('B0', 'L4', 'L3', 'L2a', 'L2b', 'L2c', 'L1', 'L0'):
        for v in 'AB':
            rs = [r for r in R if r['arm'] == arm and r['data'] == 'zero' and VARIANT.get(r['gpu']) == v]
            if not rs: continue
            cl = []
            for d in range(8):
                x = [wm(r, d, r['v']['M'][0] + 40, r['v']['M'][1]) for r in rs]
                cl.append(f'[{np.median(x):.0f}]' if d in rs[0]['mdom'] else f'{np.median(x):.0f}')
            body.append([arm, v, len({r['gpu'] for r in rs})] + cl)
    table(['arm', 'variant', 'boards'] + [f'D{d}' for d in range(8)], body)

    h2('Light domains against MMA domains, urand: clock ratio and ruler FFMA ratio c_L / c_H (speed of light work placed outside the MMA domains)')
    body = []
    for arm in ('B0', 'L4', 'L3', 'L2a', 'L1'):
        row = [arm]
        for w0, w1 in WIN_M:
            key = ('m', w0, w1)
            c = per_board(R, arm, 'urand', lambda v: v[key]['cL'] / v[key]['cH'])
            f = per_board(R, arm, 'urand', lambda v: v[key]['fL'] / v[key]['fH'])
            row.append(f'{stats(c)[0]:.3f} / {stats(f)[0]:.3f}')
        body.append(row)
    table(['arm (clock / FFMA)'] + [f'{a}-{b} ms' for a, b in WIN_M], body)
    print('\nB0, L4: no cap. L3: cap on some boards only. L2a, L1: capped. Values are medians over boards.')

    h2('NVML power and 0x4 share in M 400-1200 ms (NVML lags the kernel by ~200 ms), MMA SMs per arm')
    body = []
    for arm in ARMS:
        n = sorted({r['n_mma_sm'] for r in R if r['arm'] == arm})
        body.append([arm, '/'.join(map(str, n)), F(per_board(R, arm, 'urand', lambda v: v['W'])), F(per_board(R, arm, 'zero', lambda v: v['W'])),
                     F(per_board(R, arm, 'urand', lambda v: v['f4']), '%.2f'), F(per_board(R, arm, 'zero', lambda v: v['f4']), '%.2f')])
    table(['arm', 'MMA SMs', 'urand W', 'zero W', 'urand 0x4 share', 'zero 0x4 share'], body)

    def eff(arm, key, q):
        return diff(per_board(R, arm, 'urand', lambda v: v[key][q]), per_board(R, arm, 'zero', lambda v: v[key][q]))

    h2('2. Cap effect on light (dL) and MMA (dH) domains, and coupling k = dL / dH (MHz, urand - zero)')
    print('k only where the board median |dH| >= 40 MHz. "claim" = same sign on all boards and |median| > 20 MHz.\n')
    body = []
    for arm in ARMS:
        if arm in ('L0', 'S112'): continue
        for w0, w1 in WIN_M:
            key = ('m', w0, w1); dL, dH = eff(arm, key, 'cL'), eff(arm, key, 'cH')
            k = {g: dL[g] / dH[g] for g in dL if g in dH and abs(dH[g]) >= 40}
            for lab, s in split(dL):
                sH = {g: dH[g] for g in s if g in dH}; sk = {g: k[g] for g in s if g in k}
                body.append([arm, f'{w0}-{w1}', lab, F(s), claim(s), F(sH), claim(sH), F(sk, '%.2f') if sk else 'n/a'])
    table(['arm', 'window ms', 'boards', 'dL', 'dL claim', 'dH', 'dH claim', 'k'], body)

    h2('2b. Absolute clocks with urand: light c_L and MMA c_H, and c_L - c_H (MHz)')
    body = []
    for arm in ARMS:
        if arm in ('L0', 'S112'): continue
        for w0, w1 in WIN_M:
            key = ('m', w0, w1); cL = per_board(R, arm, 'urand', lambda v: v[key]['cL']); cH = per_board(R, arm, 'urand', lambda v: v[key]['cH'])
            zL = per_board(R, arm, 'zero', lambda v: v[key]['cL']); zH = per_board(R, arm, 'zero', lambda v: v[key]['cH'])
            body.append([arm, f'{w0}-{w1}', F(cL), F(cH), F(diff(cL, cH)), F(zL), F(zH)])
    table(['arm', 'window ms', 'c_L urand', 'c_H urand', 'c_L - c_H urand', 'c_L zero', 'c_H zero'], body)

    h2('2c. Ruler FFMA rate on the light domains, urand / zero (speed of light work)')
    body = []
    for arm in ARMS:
        if arm in ('L0', 'S112'): continue
        row = [arm]
        for w0, w1 in WIN_M:
            key = ('m', w0, w1); u = per_board(R, arm, 'urand', lambda v: v[key]['fL']); z = per_board(R, arm, 'zero', lambda v: v[key]['fL'])
            row.append(F({g: u[g] / z[g] for g in u if g in z}, '%.3f'))
        body.append(row)
    table(['arm'] + [f'{a}-{b} ms' for a, b in WIN_M], body)

    h2('3. dL against the number of MMA SMs and the board power (L1 to L4, B0)')
    body = []
    for arm in ('L1', 'L2a', 'L3', 'L4', 'B0'):
        n = sorted({r['n_mma_sm'] for r in R if r['arm'] == arm})
        body.append([arm, '/'.join(map(str, n)), F(per_board(R, arm, 'urand', lambda v: v['W'])), F(per_board(R, arm, 'urand', lambda v: v['f4']), '%.2f')]
                    + [F(eff(arm, ('m', a, b), 'cL')) for a, b in ((2, 10), (40, 400), (400, 1200))])
    table(['arm', 'MMA SMs', 'urand W (M 400-1200)', '0x4 share', 'dL 2-10', 'dL 40-400', 'dL 400-1200'], body)

    h2('4. Same result for each pair of light domains? (L2a: D1 D2, L2b: D5 D6, L2c: D1 D7)')
    body = []
    for arm in ('L2a', 'L2b', 'L2c'):
        body.append([arm] + [F(eff(arm, ('m', a, b), 'cL')) for a, b in WIN_M])
    table(['arm'] + [f'dL {a}-{b}' for a, b in WIN_M], body)

    h2('5. L2a (112 SMs in 6 whole domains) against S112 (112 SMs spread over 8 domains), urand')
    body = []
    for arm in ('L2a', 'S112'):
        body.append([arm, F(per_board(R, arm, 'urand', lambda v: v['rate']), '%.2f'), F(per_board(R, arm, 'urand', lambda v: v['W']))]
                    + [F(per_board(R, arm, 'urand', lambda v: v[('m', a, b)]['cH'])) for a, b in ((2, 10), (40, 400), (400, 1200))])
    rr = {g: x / y for g, x in per_board(R, 'L2a', 'urand', lambda v: v['rate']).items()
                   for g2, y in per_board(R, 'S112', 'urand', lambda v: v['rate']).items() if g == g2}
    table(['arm', 'MMA batches / SM / ms', 'W', 'MMA-SM clock 2-10', '40-400', '400-1200'], body)
    print(f'\nMMA rate per SM, L2a / S112: {F(rr, "%.3f")}.')

    h2('6. After the M phase: light and MMA domain clocks (urand), and dL / dH (urand - zero)')
    body = []
    for arm in ('L1', 'L2a', 'L2b', 'L2c', 'L3', 'L4'):
        for w0, w1 in WIN_P:
            key = ('p', w0, w1)
            body.append([arm, f'{w0}-{w1}', F(per_board(R, arm, 'urand', lambda v: v[key]['cL'])), F(per_board(R, arm, 'urand', lambda v: v[key]['cH'])),
                         F(eff(arm, key, 'cL')), F(eff(arm, key, 'cH'))])
    table(['arm', 'ms after M', 'c_L urand', 'c_H urand', 'dL', 'dH'], body)

    h2('Reference: L0 (all 8 domains) and S112, all-SM clock (urand, zero)')
    body = []
    for arm in ('L0', 'S112'):
        for w0, w1 in WIN_M:
            key = ('m', w0, w1)
            body.append([arm, f'{w0}-{w1}', F(per_board(R, arm, 'urand', lambda v: v[key]['call'])), F(per_board(R, arm, 'zero', lambda v: v[key]['call']))])
    table(['arm', 'window ms', 'urand MHz', 'zero MHz'], body)


if __name__ == '__main__':
    main()
