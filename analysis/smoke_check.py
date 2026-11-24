"""Smoke checks for the ablations branch (job id as argument). Prints PASS/FAIL per check.
burst kernel (set sm): rested ceilings of the light kinds, zero data uncapped, phase edges < 5 us, hr=none vs all.
schedule kernel (set qs): equal work per SM in quota phases, A vs B totals."""
import glob, json, os, sys
import numpy as np

J = sys.argv[1]; DD = os.environ.get('LM_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')).split(':')[0]
rd = lambda s: [json.loads(l) for f in sorted(glob.glob(f'{DD}/{s}_{J}_r*.jsonl')) for l in open(f) if l.startswith('{')]
ok = lambda c: 'PASS' if c else 'FAIL'

print('## burst kernel (sm)')
UNIT = {'F': ('FFMA/ns', 1e-9), 'S': ('B/clk/SM', None), 'T': ('TB/s', 1e-12), 'L': ('TB/s', 1e-12), 'P': ('ns/hop', None), 'C': ('TB/s r+w', 1e-12)}
for r in rd('sm'):
    pat, light = r['pat'], r['ph_light']
    if 'X=' in json.dumps(r) or r['name'] == 'sm' and pat.count(',') == 2:
        k = pat.split(',')[1][0]; i = 1; dur = (r['ph_start_ms'][2] - r['ph_start_ms'][1]) * 1e-3; v = light[i] / dur
        mhz = np.median(r['nv_mhz']) if r['nv_mhz'] else 1965
        if k == 'S': val = v / (mhz * 1e6) / r['nA']; tgt = 'about 118'
        elif k == 'P': val = dur * 1e9 / (light[i] / (r['nA'] * 6)) if light[i] else -1; tgt = 'about 420 (one chain per worker warp, 6 per SM)'
        else: val = v * UNIT[k][1]; tgt = {'F': '-', 'T': '-', 'L': 'about 19.6', 'C': 'about 6.66'}[k]
        print(f'{r["bus"][-7:]} kind {k}: {val:.3f} {UNIT[k][0]} (target {tgt}); 0x4 share {r["share4"]:.3f}')
    else:
        e = max(max(r['ph_edge0_us']), max(r['ph_edge1_us']))
        print(f'{r["bus"][-7:]} {r["hr"]:6s} n={r["nA"]} {r["data"]:5s} batches={r["ph_batches"]} share4={r["share4"]:.3f} '
              f'P={r["P_W_counter"]:.0f} W  max edge {e:.1f} us {ok(e < 5)}' + (f'  zero uncapped {ok(r["share4"] == 0)}' if r['data'] == 'zero' else ''))

print('\n## schedule kernel (qs)')
for r in rd('qs'):
    print(f'{r["bus"][-7:]} {r["pat"][:28]:28s} {r["data"]:5s} hr={r["hr"]} total {r["total_ms"]:.1f} ms  E {r["energy_J"]:.0f} J  share4 {r["share4"]:.3f} '
          f'reset_ok {r["reset_ok"]}  clk {r["ph_clk_med"][:3]}  end med/max {r["ph_end_med_ms"][-1]:.1f}/{r["ph_end_max_ms"][-1]:.1f}')
    for i, (k, q, w) in enumerate(zip(r['ph_kind'], r['ph_quota'], r['ph_work'])):
        if k == 1 and w != q * 148: print(f'   phase {i} H work {w:.0f} != quota x 148 {q * 148}  FAIL')
        if k == 2 and not (q * 148 <= w <= q * 148 + 148 * 6 * 16384): print(f'   phase {i} C work {w:.0f} outside [quota, quota + 1 step per warp]  FAIL')

