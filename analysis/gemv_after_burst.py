"""GEMV light work on cayenne: from idle, and after a 100 ms MMA burst (results/gemv_after_burst.md, figures in results/fig/gemv/).
GEMV kinds (kernel/README.md): Y = 8 GB W in HBM and Z = 32 MB W in L2 (TMA ring); U = the plain-load loop of V with per-CTA rows
(the "old" HBM GEMV, not memory-bound); V = the plain-load loop with one global row order (L2 convoys, for comparison only).
Throughput = bytes of W read (and multiplied with x) per second.

Sets and jobs (override with JOB_<SET>=<id>[,<id>...]):
  gv2_smoke  25723        rows gvs (B=0, 100 ms) and gvl (B=0, 1000 ms): Y and Z from idle.
  gv10       25717,25718  GEMV 200 ms in 20 windows of 10 ms, rested (B=0) and after a 100 ms burst (urand, zero); gvi = burst, then idle.
  gv10u      25736        gv10 rows for U, gvi, and U from idle (gvs, gvl).
  gv10v      25734        gv10 rows for V.
Run:  cd analysis && LM_DATA=/scratch/$USER/b200pl/data python gemv_after_burst.py
Each clock trace is the median over launches of the all-SM clock in 0.1 ms bins. Each rate is the median over launches. The boards are pooled.
The MMA-loop A/B check of phase U (job 25735) is in gemv_smoke.py: JOB_GV=25735 python gemv_smoke.py."""
import os, sys, json, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lmdata import load, job, table, h2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'fig', 'gemv')
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID, GREY = '#ffffff', '#111111', '#5a5955', '#e6e5e1', '#8a8984'
HBM_C, L2_C, OLD_C, V_C = '#1f4e9c', '#2e9d5b', '#7a4fa3', '#b5651d'   # Y, Z, U, V
HBM_L, L2_L, OLD_L, V_L = '#7fa6dc', '#8fcda6', '#bea5d8', '#e0b48a'   # lighter shade: the 100 ms run from idle
BURST_C = '#eb6834'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 11,
                     'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 2, 'legend.frameon': False, 'text.color': INK})
PRE = 50        # ms of gap before the burst (or the GEMV) in every row
THR = 1950      # MHz: "back to max" means the clock stays at or above THR until the record ends
SPAN = 3.0      # TB/s on the y-axis of each throughput figure (the same span on all)
GEMV = {'Y': ('HBM GEMV (8 GB)', HBM_C, HBM_L), 'Z': ('L2 GEMV (32 MB)', L2_C, L2_L),
        'U': ('old HBM GEMV (8 GB)', OLD_C, OLD_L), 'V': ('old HBM GEMV, global order (8 GB)', V_C, V_L)}
NUM = {}


def save(fig, name):
    fig.tight_layout(); p = os.path.join(OUT, name); fig.savefig(p, dpi=200); plt.close(fig); print(f'wrote {os.path.relpath(p)}', file=sys.stderr)


def jobs(kind): return job(kind).split(',')


def rows(kind): return [r for j in jobs(kind) for r in load(kind, j)]


def groups(rs):
    G = collections.defaultdict(list)
    for r in rs: G[(r['cfg']['name'], r['cfg']['X'], int(r['cfg']['B']), r['data'])].append(r)
    return G


def med(rs, t0):
    """t (ms since t0), median all-SM clock over the launches, number of launches."""
    L = min(r['tr'].shape[2] for r in rs); X = np.stack([r['tr'][8, 0, :L] for r in rs]).astype(float); X[X <= 0] = np.nan
    return rs[0]['t'][:L] - t0, np.nanmedian(X, 0), len(rs)


def recovery(t, x, end):
    """ms after `end` from which the clock stays >= THR until the record ends (empty bins do not count)."""
    k = np.where((t >= end) & (x < THR))[0]
    return float(t[k[-1] + 1] - end) if len(k) else 0.0


def windows(rs):
    """GEMV windows: start, end (ms since the burst start) and the median rate over launches (TB/s)."""
    r0 = rs[0]; ph = [i for i, b in enumerate(r0['ph_light']) if b > 0]
    a = np.array([r0['ph_start_ms'][i] for i in ph]) - PRE; b = np.array([r0['ph_end_ms'][i] for i in ph]) - PRE
    rate = np.median([[r['ph_light'][i] / ((r['ph_end_ms'][i] - r['ph_start_ms'][i]) * 1e-3) * 1e-12 for i in ph] for r in rs], 0)
    return a, b, rate


def steps(a, b, v): return np.c_[a, b].ravel(), np.repeat(v, 2)


def strip(top, items, xmax):
    for i, (a, b, c, lab) in enumerate(items):
        y = len(items) - 1 - i
        top.barh(y, b - a, left=a, height=0.62, color=c, lw=0)
        top.text(b + xmax * 0.006, y, lab, color=c, va='center', fontsize=9)
    top.set_yticks([]); top.grid(False); top.spines['left'].set_visible(False)
    top.set_ylim(-0.6, len(items) - 0.4)


def two_axes(h=4.8):
    return plt.subplots(2, 1, figsize=(9, h), sharex=True, gridspec_kw=dict(height_ratios=[1, 4.2], hspace=0.06))


def from_idle(G, x, name):
    """The GEMV from idle (no work for 2 s before), 100 ms and 1000 ms runs: SM clock, and its recovery after the GEMV stops."""
    lab, c_long, c_short = GEMV[x]
    lng, sh = G[('gvl', x, 0, 'urand')], G[('gvs', x, 0, 'urand')]
    t, u, n = med(lng, PRE); t2, u2, n2 = med(sh, PRE)
    rec_l, rec_s = recovery(t, u, 1000), recovery(t2, u2, 100)
    cap = t[(t > 20) & (t < 1000) & (u < THR)]                       # skip the launch spike at t = 0
    NUM[name] = dict(gemv=x, launches=(n, n2), gemv_1000ms_TBps=float(np.median([r['ph_light'][1] * 1e-12 for r in lng])),
                     clock_900_1000ms=float(np.nanmedian(u[(t >= 900) & (t < 1000)])), clock_min_1000ms_run=float(np.nanmin(u[(t >= 0) & (t < 1000)])),
                     clock_min_100ms_run=float(np.nanmin(u2[(t2 >= 0) & (t2 < 300)])), cap_reached_ms=float(cap[0]) if len(cap) else None,
                     back_to_max_after_1000ms_run_ms=rec_l, back_to_max_after_100ms_run_ms=rec_s)
    fig, (top, ax) = two_axes()
    strip(top, [(0, 100, c_short, '100 ms run'), (0, 1000, c_long, '1000 ms run')], 1210)
    top.set_title(f'{lab} active, starting from idle (no work for the previous 2 s)', loc='left', fontsize=9.5, color=INK2, pad=3)
    m = (t >= -20) & (t <= 1200); m2 = (t2 >= -20) & (t2 <= 300)
    ax.plot(t[m], u[m], color=c_long, lw=1.6); ax.plot(t2[m2], u2[m2], color=c_short, lw=1.6)
    for e, c in ((100, c_short), (1000, c_long)): ax.axvline(e, color=c, lw=0.9, ls=(0, (2, 2)))
    if rec_l > 0:
        ax.annotate('', xy=(1000, 1600), xytext=(1000 + rec_l, 1600), arrowprops=dict(arrowstyle='<->', color=c_long, lw=1))
        ax.text(1008, 1588, f'back to max\n{rec_l:.0f} ms after\nthe end', color=c_long, ha='left', va='top', fontsize=9)
    if rec_s > 0:
        ax.annotate('', xy=(100, 1700), xytext=(100 + rec_s, 1700), arrowprops=dict(arrowstyle='<->', color=c_short, lw=1))
        ax.text(100 + rec_s / 2, 1690, f'back to max\n{rec_s:.0f} ms after the end', color=c_short, ha='left', va='top', fontsize=9)
    ax.set_xlim(-20, 1210); ax.set_ylim(1480, 2000)
    ax.set_xlabel('time since the GEMV started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, name)


def throughput(G, x, name, show_lost=True):
    """GEMV throughput in 10 ms windows after a 100 ms burst, random-data vs zero-data burst."""
    lab, c, _ = GEMV[x]
    u, z = G[('gv10', x, 100, 'urand')], G[('gv10', x, 100, 'zero')]
    a, b, ru = windows(u); _, _, rz = windows(z)
    lost_TB = float(np.sum((rz - ru) * (b - a) * 1e-3)); extra_ms = lost_TB / float(np.mean(rz)) * 1e3
    rested = G[('gv10', x, 0, 'urand')]
    NUM[name] = dict(gemv=x, launches=(len(u), len(z)), window_ms=[[float(p), float(q)] for p, q in zip(a, b)],
                     rate_urand_TBps=[float(v) for v in ru], rate_zero_TBps=[float(v) for v in rz],
                     rate_rested_TBps=[float(v) for v in windows(rested)[2]] if rested else None,
                     lost_GB=lost_TB * 1e3, extra_ms_at_zero_rate=extra_ms, first_window_loss=float(1 - ru[0] / rz[0]))
    g1 = float(b[-1])
    fig, (top, ax) = two_axes()
    strip(top, [(0, 100, BURST_C, 'MMA burst'), (100, g1, c, lab)], g1 + 40)
    top.set_title('active', loc='left', fontsize=9.5, color=INK2, pad=3)
    xs, yu = steps(a, b, ru); _, yz = steps(a, b, rz)
    ax.fill_between(xs, yu, yz, color=c, alpha=0.18, lw=0)
    ax.plot(xs, yz, color=GREY, lw=1.6, ls=(0, (4, 2))); ax.plot(xs, yu, color=c, lw=2.2)
    top_y = round(float(rz.max()) + 0.3, 1); lo = top_y - SPAN
    ax.text(g1 - 2, float(rz.max()) + 0.06, (f'after a zero-data burst: {rz.min():.2f} to {rz.max():.2f} TB/s' if rz.max() - rz.min() > 0.1
            else f'after a zero-data burst: {np.mean(rz):.2f} TB/s'), color=INK2, ha='right', va='bottom', fontsize=9.5)
    ax.text(103, float(ru[0]) - 0.06, f'after a random-data burst: {ru[0]:.2f} TB/s in the first 10 ms', color=c, ha='left', va='top', fontsize=9.5)
    if show_lost:
        ax.text(103, float(ru[0]) - 0.3, f'+{extra_ms:.1f} ms to finish the same work\nvs after a zero-data burst', color=INK2, ha='left', va='top', fontsize=10)
    ax.text(50, lo + SPAN / 2, 'no GEMV\nduring the burst', ha='center', va='center', fontsize=9, color=INK2)
    ax.axvline(100, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xlim(-5, g1 + 40); ax.set_ylim(lo, top_y)
    ax.set_xlabel('time since the burst started (ms)'); ax.set_ylabel(f'GEMV throughput (TB/s)\n(axis spans {SPAN:.0f} TB/s)', fontsize=10)
    save(fig, name)


def clock(G, x, name):
    """SM clock in the throughput runs, random-data vs zero-data burst."""
    lab, c, _ = GEMV[x]
    t, u, n = med(G[('gv10', x, 100, 'urand')], PRE); _, z, _ = med(G[('gv10', x, 100, 'zero')], PRE)
    rec, recz = recovery(t, u, 100), recovery(t, z, 100)
    NUM[name] = dict(gemv=x, launches=n, back_to_max_after_burst_end_ms=rec, zero_back_to_max_after_burst_end_ms=recz,
                     clock_100_300ms=float(np.nanmean(u[(t >= 100) & (t < 300)])), zero_clock_100_300ms=float(np.nanmean(z[(t >= 100) & (t < 300)])))
    fig, (top, ax) = two_axes()
    strip(top, [(0, 100, BURST_C, 'MMA burst'), (100, 300, c, lab)], 520)
    top.set_title('active', loc='left', fontsize=9.5, color=INK2, pad=3)
    m = (t >= -5) & (t <= 500)
    ax.plot(t[m], z[m], color=GREY, lw=1.5, ls=(0, (4, 2))); ax.plot(t[m], u[m], color=c, lw=1.8)
    ax.text(50, 1862, 'zero-data burst', color=INK2, ha='center', va='bottom', fontsize=9.5)
    ax.text(50, 1490, 'random-data burst', color=c, ha='center', va='bottom', fontsize=9.5)
    for e in (100, 300): ax.axvline(e, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.annotate('', xy=(100, 1540), xytext=(100 + rec, 1540), arrowprops=dict(arrowstyle='<->', color=c, lw=1))
    ax.text(100 + rec + 4, 1540, 'back to max only when the GEMV stops' if rec >= 190 else f'back to max {rec:.0f} ms after the burst,\nwhile the GEMV still runs',
            color=c, ha='left', va='center', fontsize=9.5)
    ax.set_xlim(-5, 505); ax.set_ylim(1480, 2000)
    ax.set_xlabel('time since the burst started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, name)


def clock_all(series, name):
    """SM clock after a random-data burst: idle and each GEMV on one plot."""
    fig, (top, ax) = two_axes()
    strip(top, [(0, 100, BURST_C, 'MMA burst (random data)'), (100, 300, INK2, 'GEMV (or idle)')], 520)
    top.set_title('active', loc='left', fontsize=9.5, color=INK2, pad=3)
    NUM[name] = {}
    for rs, c, lab in series:
        t, u, n = med(rs, PRE); m = (t >= -5) & (t <= 500); rec = recovery(t, u, 100)
        ax.plot(t[m], u[m], color=c, lw=1.6, label=f'{lab}: back to max ' + ('only when the GEMV stops' if rec >= 190 else f'{rec:.0f} ms after the burst'))
        NUM[name][lab] = dict(launches=n, back_to_max_after_burst_end_ms=rec)
    for e in (100, 300): ax.axvline(e, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.legend(loc='lower right', fontsize=9, frameon=True, facecolor='white', edgecolor='none', framealpha=1)
    ax.set_xlim(-5, 505); ax.set_ylim(1480, 2000)
    ax.set_xlabel('time since the burst started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, name)


def report():
    h2('GEMV from idle (no work for 2 s before; sets gv2_smoke, gv10u)')
    print(f'Median all-SM clock over launches. "Back to max": the clock stays >= {THR} MHz from that time on.\n')
    table(['GEMV', 'launches (1000 / 100 ms)', '1000 ms rate TB/s', 'cap reached (ms)', 'min clock, 1000 ms run', 'clock 900-1000 ms',
           'back to max after 1000 ms run (ms)', 'min clock, 100 ms run', 'back to max after 100 ms run (ms)'],
          [[v['gemv'], f'{v["launches"][0]} / {v["launches"][1]}', f'{v["gemv_1000ms_TBps"]:.2f}',
            'no' if v['cap_reached_ms'] is None else f'{v["cap_reached_ms"]:.0f}', f'{v["clock_min_1000ms_run"]:.0f}', f'{v["clock_900_1000ms"]:.0f}',
            f'{v["back_to_max_after_1000ms_run_ms"]:.0f}', f'{v["clock_min_100ms_run"]:.0f}', f'{v["back_to_max_after_100ms_run_ms"]:.0f}']
           for k, v in NUM.items() if k.endswith('from_idle.png')])
    h2('GEMV after a 100 ms burst on 148 SMs (sets gv10, gv10u, gv10v)')
    print('Rate in TB/s of W read, median over launches, in the 10 ms windows that start at 100, 110, ... ms after the burst start.'
          ' Lost = sum over windows of (zero - urand) x 10 ms; extra ms = lost / mean zero-data rate.\n')
    body = []
    for k, v in NUM.items():
        if not k.endswith('throughput.png'): continue
        for d, key in (('rested (B=0)', 'rate_rested_TBps'), ('urand', 'rate_urand_TBps'), ('zero', 'rate_zero_TBps')):
            r = v[key]
            if r is None: continue
            body.append([v['gemv'], d, ' '.join(f'{x:.2f}' for x in r[:5]), f'{min(r):.2f}-{max(r):.2f}',
                         f'{v["lost_GB"]:.0f}' if d == 'urand' else '', f'{v["extra_ms_at_zero_rate"]:.1f}' if d == 'urand' else ''])
    table(['GEMV', 'burst', 'first 5 windows', 'range, 20 windows', 'lost GB', 'extra ms'], body)
    print('\nSM clock after the burst (median all-SM clock over launches).\n')
    table(['GEMV', 'launches', 'mean clock 100-300 ms, urand / zero', 'back to max after the burst ends (ms), urand / zero'],
          [[v['gemv'], v['launches'], f'{v["clock_100_300ms"]:.0f} / {v["zero_clock_100_300ms"]:.0f}',
            f'{v["back_to_max_after_burst_end_ms"]:.0f} / {v["zero_back_to_max_after_burst_end_ms"]:.0f}'] for k, v in NUM.items() if k.endswith('_clock.png')])
    print('\nIdle after the burst (set gvi), back to max after the burst ends (ms):',
          ', '.join(f'{lab}: {v["back_to_max_after_burst_end_ms"]:.0f} ({v["launches"]} launches)' for lab, v in NUM['clock_idle_and_gemv.png'].items()))


if __name__ == '__main__':
    r2, r10, ru, rv = rows('gv2_smoke'), rows('gv10'), rows('gv10u'), rows('gv10v')
    NUM['source'] = {k: dict(jobs=jobs(k), boards=sorted({r['gpu'] for r in rs})) for k, rs in
                     (('gv2_smoke', r2), ('gv10', r10), ('gv10u', ru), ('gv10v', rv))}
    G2, G10, GU, GV = groups(r2), groups(r10), groups(ru), groups(rv)
    if r2:
        from_idle(G2, 'Y', 'hbm_from_idle.png'); from_idle(G2, 'Z', 'l2_from_idle.png')
    if ru: from_idle(GU, 'U', 'hbm_old_from_idle.png')
    if r10:
        throughput(G10, 'Y', 'hbm_throughput.png', show_lost=False); throughput(G10, 'Z', 'l2_throughput.png')
        clock(G10, 'Y', 'hbm_clock.png'); clock(G10, 'Z', 'l2_clock.png')
    if ru:
        throughput(GU, 'U', 'hbm_old_throughput.png'); clock(GU, 'U', 'hbm_old_clock.png')
    if rv:
        throughput(GV, 'V', 'hbm_old_global_order_throughput.png'); clock(GV, 'V', 'hbm_old_global_order_clock.png')
    if r10:
        sel = lambda G, nm, x: G[(nm, x, 100, 'urand')]
        series = [(sel(GU if ru else G10, 'gvi', '-'), GREY, 'idle after the burst'), (sel(G10, 'gv10', 'Z'), L2_C, GEMV['Z'][0]),
                  (sel(G10, 'gv10', 'Y'), HBM_C, GEMV['Y'][0])] + ([(sel(GU, 'gv10', 'U'), OLD_C, GEMV['U'][0])] if ru else [])
        clock_all(series, 'clock_idle_and_gemv.png')
    json.dump(NUM, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=1, default=float)
    print(f'Jobs: ' + '; '.join(f'{k} {",".join(v["jobs"])} (boards {", ".join(v["boards"])})' for k, v in NUM['source'].items()))
    report()
