"""Which SMs share a clock? Set dom (build/smclock). Each launch runs MMA (zero data) on one SM; all other SMs run only the
clock probe. An SM is in the domain of the MMA SM if its clock (clock64 / globaltimer) is below 97 % of the fastest SM.
The script checks that the domains are disjoint, cover all SMs, give the same set from each SM in them, and equal DOMS in
kernel/cap.cuh. It also compares them with the cluster groups (a cluster never spans two GPCs). One GPU and one launch per SM
in each job; JOB_DOM takes a comma-separated list of jobs."""
import glob, json, os, re, statistics as st
from lmdata import DIRS, ROOT, h2, table

NOTE = ('The node has 8 B200s. The GPU on PCI bus 43 (00000000:43:00.0) is broken and ran no test, so the map covers the other 7 '
        'boards. Job 21958 did not record its bus; its map is variant A, so it ran on 9D or C3.')
JOBS = os.environ.get('JOB_DOM', '21958,24640').split(',')


def cap_doms(v='A'):
    """DOMS_A or DOMS_B from kernel/cap.cuh (one table for each map variant)."""
    src = open(f'{ROOT}/kernel/cap.cuh').read()
    i = src.index(f'DOMS_{v} = {{')
    body = src[i:src.index('}};', i) + 3]
    return [sorted(int(x) for x in g.split(',')) for g in re.findall(r'\{([\d,\s]+)\}', body)]


if __name__ == '__main__':
    maps = {}
    for JOB, F in [(j, f) for j in JOBS for d in DIRS for f in sorted(glob.glob(f'{d}/dom*_{j}_r*.jsonl'))]:
        L = [json.loads(l) for l in open(F)]
        e = F[:-6] + '.err'; m = re.search(r'bus=(\S+)', open(e).read()) if os.path.exists(e) else None
        BUS = m.group(1) if m else 'unknown'
        gmap = next(j['gpc_map'] for j in L if 'gpc_map' in j)
        runs, rows = {}, []
        for j in L:
            if j.get('name') != 'dom': continue
            sm = int(j['pat'][4:]); clk = {s[0]: s[3] / s[4] * 1e3 for s in j['sm'] if s[4]}
            top = max(clk.values()); dom = sorted(k for k, v in clk.items() if v < 0.97 * top)
            runs[sm] = dom
            rest = [v for k, v in clk.items() if k not in dom]
            rows.append([sm, len(dom), f'{clk[sm]:.0f}', f'{st.median(clk[k] for k in dom if k != sm):.0f}', f'{st.median(rest):.0f}', f'{j["P_W"]:.0f}'])
        doms = sorted({tuple(v) for v in runs.values()})
        h2(f'Clock domains from MMA on one SM (job {JOB}, board {BUS})')
        table(['MMA SM', 'SMs that slow', 'MMA SM MHz', 'other SMs of domain MHz', 'SMs outside MHz', 'board W'], rows)
        allsm = [x for d in doms for x in d]
        cov = {x for g in gmap for x in g}
        print(f'\n- Board: {BUS}.')
        print(f'- Distinct domains: {len(doms)}, sizes {[len(d) for d in doms]}.')
        print(f'- Disjoint: {len(allsm) == len(set(allsm))}. SMs covered: {len(set(allsm))} of {len(cov)}.')
        print(f'- Each MMA SM is in the domain it slows: {all(sm in d for sm, d in runs.items())}.')
        print(f'- Same domain from every MMA SM in it: {all(runs[s] == runs[t] for s in runs for t in runs if s in runs[t])}.')
        print(f'- Equal to DOMS_A / DOMS_B in kernel/cap.cuh: {[v for v in "AB" if sorted(map(list, doms)) == sorted(cap_doms(v))] or "neither"}.')
        inside = all(any(set(g) <= set(d) for d in doms) for g in gmap)
        print(f'- Cluster groups: {len(gmap)}. Each is inside one domain: {inside}.')
        maps[(JOB, BUS)] = doms
    h2('Same map on every board?')
    ref = {v: sorted(cap_doms(v)) for v in 'AB'}
    table(['job', 'board', 'domains', 'SMs covered', 'map variant'], [[j, b, len(d), len({x for g in d for x in g}), next((v for v in 'AB' if sorted(map(list, d)) == ref[v]), 'neither')] for (j, b), d in maps.items()])
    print(f'\n{NOTE}')
