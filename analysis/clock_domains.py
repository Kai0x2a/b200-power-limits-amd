"""Which SMs share a clock? Set dom (build/smclock). Each launch runs MMA (zero data) on one SM; all other SMs run only the
clock probe. An SM is in the domain of the MMA SM if its clock (clock64 / globaltimer) is below 97 % of the fastest SM.
The script checks that the domains are disjoint, cover all SMs, give the same set from each SM in them, and equal DOMS in
kernel/cap.cuh. It also compares them with the cluster groups (a cluster never spans two GPCs). One GPU and one launch per SM
in each job; JOB_DOM takes a comma-separated list of jobs."""
import glob, json, os, re, statistics as st
from lmdata import DIRS, ROOT, h2, table

JOBS = os.environ.get('JOB_DOM', '21958,24640').split(',')


def cap_doms():
    src = open(f'{ROOT}/kernel/cap.cuh').read()
    body = src[src.index('DOMS = {'):src.index('}};') + 3]
    return [sorted(int(x) for x in g.split(',')) for g in re.findall(r'\{([\d,\s]+)\}', body)]


if __name__ == '__main__':
    for JOB in JOBS:
        L = [json.loads(l) for d in DIRS for f in sorted(glob.glob(f'{d}/dom_{JOB}_r*.jsonl')) for l in open(f)]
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
        h2(f'Clock domains from MMA on one SM (job {JOB})')
        table(['MMA SM', 'SMs that slow', 'MMA SM MHz', 'other SMs of domain MHz', 'SMs outside MHz', 'board W'], rows)
        allsm = [x for d in doms for x in d]
        cov = {x for g in gmap for x in g}
        print(f'\n- Distinct domains: {len(doms)}, sizes {[len(d) for d in doms]}.')
        print(f'- Disjoint: {len(allsm) == len(set(allsm))}. SMs covered: {len(set(allsm))} of {len(cov)}.')
        print(f'- Each MMA SM is in the domain it slows: {all(sm in d for sm, d in runs.items())}.')
        print(f'- Same domain from every MMA SM in it: {all(runs[s] == runs[t] for s in runs for t in runs if s in runs[t])}.')
        print(f'- Equal to DOMS in kernel/cap.cuh: {sorted(map(list, doms)) == sorted(cap_doms())}.')
        inside = all(any(set(g) <= set(d) for d in doms) for g in gmap)
        print(f'- Cluster groups: {len(gmap)}. Each is inside one domain: {inside}.')
