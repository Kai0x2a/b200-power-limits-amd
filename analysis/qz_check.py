"""Smoke gate for the schedule-kernel pool / group extension (set qz). Exit 1 on any failure, so run.sh stops before qd / qt."""
import json, sys
bad = 0
for l in open(sys.argv[1]):
    r = json.loads(l); kinds = r['ph_kind'] + r.get('g1_ph_kind', []); work = r['ph_work'] + r.get('g1_ph_work', [])
    quota = r['ph_quota'] + r.get('g1_ph_quota', [])
    H = sum(w for k, w in zip(kinds, work) if k in (1, 3)); C = sum(w for k, w in zip(kinds, work) if k in (2, 4))
    if r['poolH']:
        ok = H == r['poolH'] and C == r['poolC'] * 1 and r['poolH_end'] >= r['poolH'] and r['poolC_end'] >= r['poolC']
    else:
        ok = all(w == q * 148 for k, q, w in zip(kinds, quota, work) if k == 1)
    ok = ok and 0 < r['total_ms'] < 5000
    bad += not ok
    print(f"{r['pat']:24s} nh={r['nh']} {r['data']:5s} total {r['total_ms']:.1f} ms H {H:.0f} / {r['poolH']} C {C:.0f} / {r['poolC']} "
          f"clk {r['ph_clk_med']} g1 {r.get('g1_ph_clk_med')} {'PASS' if ok else 'FAIL'}")
sys.exit(1 if bad else 0)
