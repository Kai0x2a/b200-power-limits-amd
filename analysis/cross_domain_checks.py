"""Checks for sets cds / cdx and the map check domx (plans/cross_domain_throttle.md, section 8, step 3).

Usage: python3 -I analysis/cross_domain_checks.py data/clock_domains <job>   (our jobs: 24789 smoke, 24792 main; make the data first: data/clock_domains/README.md)
Checks for each burst-kernel row (cds or cdx):
  1. dom_variant agrees with the board bus (A: 9D, C3; B: 1B, 52, 61, D1, DF), and doms is that variant.
  2. m_batches_sm: every SM outside the MMA set has 0 batches in the M phase; every MMA SM has > 0.
  3. n_mma_sm: L0 = 148, L2a = 112, S112 = 112 (and the mdom arms = the sum of their domain sizes).
  4. trace: the ruler FFMA rate (series d, quantity 1) of each light domain is > 0 in the M phase.
Check for domx (build/clock_domains): SM 144 and SM 146 slow D0 (variant A) or D3 / D4 (variant B).
Exit code 1 if a check fails."""
import glob, json, os, re, sys
import numpy as np

VA, VB = {'9D', 'C3'}, {'1B', '52', '61', 'D1', 'DF'}
EXPECT_N = {'L0': 148, 'L2a': 112, 'S112': 112}


def variant(bus):
    b = bus.split(':')[1].upper()
    return 'A' if b in VA else 'B' if b in VB else '?'


def main(ddir, job):
    bad = []
    for f in sorted(glob.glob(f'{ddir}/cd[sx]_{job}_r*.jsonl')):
        for l in open(f):
            r = json.loads(l); tag = f'{os.path.basename(f)} idx={r["idx"]} {r["name"]}'
            v = variant(r['bus']); doms = r['doms']
            if r['dom_variant'] != v: bad.append(f'{tag}: dom_variant {r["dom_variant"]} but bus {r["bus"]} is {v}')
            if v == 'B' and (144 not in doms[3] or 146 not in doms[4]): bad.append(f'{tag}: doms is not variant B')
            if v == 'A' and not {144, 145, 146, 147} <= set(doms[0]): bad.append(f'{tag}: doms is not variant A')
            if not r['m_batches_sm']: continue            # no M phase (idle and H100 launches)
            arm = re.search(r'arm=(\S+)', open(f[:-6] + '.cfg').read().splitlines()[r['idx']]).group(1)
            mma = set(r['med_sm'])
            for sm, b in r['m_batches_sm']:
                if sm in mma and b <= 0: bad.append(f'{tag} {arm}: MMA SM {sm} has 0 batches')
                if sm not in mma and b != 0: bad.append(f'{tag} {arm}: light SM {sm} has {b:.0f} batches')
            if r['mdom']:
                want = sum(len(doms[d]) for d in r['mdom'])
                if r['n_mma_sm'] != want: bad.append(f'{tag} {arm}: n_mma_sm {r["n_mma_sm"]}, domains have {want}')
            if arm in EXPECT_N and r['n_mma_sm'] != EXPECT_N[arm]: bad.append(f'{tag} {arm}: n_mma_sm {r["n_mma_sm"]} != {EXPECT_N[arm]}')
            light = [d for d in range(8) if r['mdom'] and d not in r['mdom']]
            # trace: [9][2][nbin]; M phase = the phase with batches
            tr = np.fromfile(r['trace'], dtype=np.float32).reshape(9, 2, r['nbin'])
            i = next(k for k, b in enumerate(r['ph_batches']) if b > 0)
            a = int(r['ph_start_ms'][i] * 1e3 / r['bin_us']); e = int((r['ph_start_ms'][i + 1] if i + 1 < len(r['ph_start_ms']) else r['total_ms']) * 1e3 / r['bin_us'])
            for d in light:
                fr = tr[d, 1, a:e]
                if not (np.median(fr) > 0): bad.append(f'{tag} {arm}: light domain D{d} ruler FFMA rate {np.median(fr):.3g} in M phase')
            clk = tr[:8, 0, a:e]; clk = np.where(clk > 0, clk, np.nan)
            print(f'{tag:40s} {arm:5s} variant {v} n_mma {r["n_mma_sm"]:3d} light {light} P {r["P_W_counter"]:.0f} W share4 {r["share4"]:.2f} '
                  f'M-phase clock by domain {[int(x) for x in np.nanmean(clk, axis=1)]}')
    for f in sorted(glob.glob(f'{ddir}/domx_{job}_r*.jsonl')):
        bus = re.search(r'bus=(\S+)', open(f[:-6] + '.err').read()).group(1); v = variant(bus)
        ref = {'A': {144: [0, 1, 16, 17], 146: [0, 1, 16, 17]}, 'B': {144: [6, 7, 22, 23], 146: [8, 9, 24, 25]}}[v] if v in 'AB' else {}
        for l in open(f):
            j = json.loads(l)
            if j.get('name') != 'dom': continue
            sm = int(j['pat'][4:]); clk = {s[0]: s[3] / s[4] * 1e3 for s in j['sm'] if s[4]}; top = max(clk.values())
            dom = sorted(k for k, x in clk.items() if x < 0.97 * top)
            ok = dom[:4] == ref.get(sm) and len(dom) == (16 if v == 'A' else 20)
            print(f'domx board {bus} variant {v}: MMA on SM {sm} slows {len(dom)} SMs {dom[:6]}... -> {"OK" if ok else "MISMATCH"}')
            if not ok: bad.append(f'domx {bus}: SM {sm} slows {dom}')
    print('\nFAILED:\n  ' + '\n  '.join(bad) if bad else '\nALL CHECKS PASSED')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
