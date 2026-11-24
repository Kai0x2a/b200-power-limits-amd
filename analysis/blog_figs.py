"""The figures of the blog, in results/fig/blog/, and the tables that the script prints (results/blog_figs.md).
The values come from the job data (jsonl rows + float32 traces) and from tables in results/.
Run:  cd analysis && LM_DATA=/scratch/$USER/b200pl/data python blog_figs.py
Jobs: t2 = 24635 (results/short_bursts.md), s3 = 24636 (light work after a burst). Ridge figures: kernel/ridge/ridge.cu
arm opt, set ridge_one (job 25160, all I in one job; this script sets RIDGE_SET=one), via ridge.py curve() (results/ridge_one.md).
Schedule figure: the tables in results/schedule_fixed_quota.md and results/schedule_shared_pools.md."""
import os, sys, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lmdata import load, bygpu, wmed, smooth
os.environ.setdefault("RIDGE_SET", "one")   # ridge figures: set ridge_one (job 25160)
import ridge

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'fig', 'blog')
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
SEQ = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281']   # blue ramp steps 250..650 (ordered knob)
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 10,
                     'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 2, 'legend.frameon': False, 'text.color': INK})


def save(fig, name, note, star=None):
    """One-line caption below the plot, plus an optional '*' line on how the data was pooled. No title."""
    h = fig.get_size_inches()[1]; line = 0.17 / h          # one text line in figure units
    extra = ([] if star is None else ['* ' + star] if isinstance(star, str) else list(star))   # lines under the caption
    for i, txt in enumerate(reversed(extra)):
        fig.text(0.01, 0.012 + i * line, txt, color=INK2, fontsize=7.5, ha='left', va='bottom')
    fig.text(0.01, 0.012 + len(extra) * line, note, color=INK2, fontsize=8, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.02 + line * (1 + len(extra)), 1, 1)); p = os.path.join(OUT, name); fig.savefig(p, dpi=160); plt.close(fig); print(p)


def legend(ax, **kw):
    """Small legend outside the plot, aligned with its top-right corner."""
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8, handlelength=1.8, borderaxespad=0, **kw)


def title(ax, s): pass   # titles removed on request; kept as a no-op


# ---------------- G2 (set t2, job 24635)
T2 = load('t2')

def med_trace(T, d, smooth_ms=0):
    rs = [r for r in T2 if r['name'] == 't2a' and r['nA'] == 148 and int(r['cfg']['T']) == T and r['data'] == d]
    L = min(r['tr'].shape[2] for r in rs); X = np.stack([r['tr'][8, 0, :L] for r in rs]); X[X <= 0] = np.nan
    y = np.nanmedian(X, 0); t = rs[0]['t'][:L] - 50
    if smooth_ms: k = int(smooth_ms * 10); y = np.convolve(np.nan_to_num(y), np.ones(k) / k, 'same'); y[-k:] = np.nan   # drop the edge bins of the running mean
    return t, y, len({r['gpu'] for r in rs})

def runs(T, d='urand'):
    rs = [r for r in T2 if r['name'] == 't2a' and r['nA'] == 148 and int(r['cfg']['T']) == T and r['data'] == d]
    L = min(r['tr'].shape[2] for r in rs); X = np.stack([r['tr'][8, 0, :L] for r in rs]); X[X <= 0] = np.nan
    return rs[0]['t'][:L] - 50, X, rs


SUB = 'clock_during_and_after_burst'   # sub-folder for the burst-trace figures (fig 1)
SUB3, SUB4, SUB5 = 'gaps_between_heavy_phases', 'clock_sensitivity', 'cost_at_ridge_point'   # figs 3, 4, 5
for d in (SUB, SUB3, SUB4, SUB5): os.makedirs(os.path.join(OUT, d), exist_ok=True)
MAXCLK = 1950   # "back to max": clock >= 1950 MHz (within 15 MHz of the 1965 MHz idle clock) until the record ends


def t_back(t, x, T):
    """ms after the burst end when x is >= MAXCLK and stays there until the end of the record."""
    m = t >= T; tt, xx = t[m], x[m]; bad = np.where(np.isfinite(xx) & (xx < MAXCLK))[0]
    if len(bad) == 0: return tt[0] - T
    i = bad[-1] + 1
    return tt[i] - T if i < len(tt) else np.nan


def fig_bursts():
    """One independent figure per burst length: the full record (burst + 150 ms after), random data vs its own
    zero-data twin, and the time when the clock is back to max (median run, and the range of the 16 runs)."""
    for T in (20, 40, 60, 100):
        fig, ax = plt.subplots(figsize=(9, 3.9))
        t, z, g = med_trace(T, 'zero'); tu, X, rs = runs(T); u = np.nanmedian(X, 0); m = t > -3
        back = np.array([t_back(tu, x, T) for x in X]); bmed = np.nanmedian(back)
        ax.axvspan(0, T, color=GRID, alpha=0.5, lw=0, label='burst (MMA on 148 SMs)')
        ax.plot(t[m], z[m], color=INK2, lw=1.2, ls=(0, (3, 2)), label='zero data (no cap)')
        ax.plot(tu[m], u[m], color=BLUE, lw=1.5, label='random data')
        ax.axvline(T + bmed, color=INK, lw=1, ls=(0, (1, 2)), label='back to max: median run')
        lab = 'at the burst end' if bmed < 1 else f'{bmed:.0f} ms after the burst end'
        right = bmed < 110   # put the label on the side with space
        ax.text(T + bmed + (1.5 if right else -1.5), 1545, lab, fontsize=8, color=INK, ha='left' if right else 'right', va='bottom')
        ax.set_xlim(-3, T + 150); ax.set_ylim(1530, 1995); ax.set_ylabel('SM clock (MHz)')
        ax.set_xlabel('time after the start of the burst (ms)')
        legend(ax)
        save(fig, f'{SUB}/burst_{T:03d}ms.png', f'A burst of {T} ms on 148 SMs, then idle. Back to max: the clock stays at 1950 MHz or more.')


def fig_recovery():
    """Clock after the burst ends, time zero = burst end. Thin lines = single runs, so the steps are visible;
    the median alone smears steps that occur at different times in each run."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True, sharex=True)
    for ax, T in zip(axs, (20, 50, 100)):
        t, X, rs = runs(T); t = t - T; m = (t >= -2) & (t < 145)
        for i, x in enumerate(X):
            ax.plot(t[m], x[m], color=SEQ[0], lw=0.6, alpha=0.55, label='one run' if i == 0 else None)
        ax.plot(t[m], np.nanmedian(X, 0)[m], color=BLUE, lw=1.6, label='median of the runs')
        ax.axhline(1965, color=INK2, lw=1, ls=(0, (1, 2)), label='idle clock (1965 MHz)')
        ax.axvspan(-2, 0, color=GRID, alpha=0.5, lw=0, label='end of the burst')
        ax.set_xlim(-2, 145); ax.set_ylim(1590, 1995); ax.set_xlabel('time after the end of the burst (ms)')
        ax.text(0.98, 0.04, f'burst of {T} ms', transform=ax.transAxes, ha='right', va='bottom', fontsize=9.5, color=INK)
    axs[0].set_ylabel('SM clock (MHz)'); legend(axs[2])
    save(fig, f'{SUB}/recovery_single_runs.png', 'The SM clock after bursts of 20, 50, and 100 ms on 148 SMs, with random data.')


def fig_three_phases():
    """The 100 ms burst only, with the three phases of the limiter as shaded bands (named in the legend, not on the plot)."""
    t, z, g = med_trace(100, 'zero'); tu, u, g = med_trace(100, 'urand'); m = (t >= -2) & (t <= 100)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for (a, b), c, lab in (((0, 2), ORANGE, 'start dip (0-2 ms)'), ((2, 38), YELLOW, 'fast plateau (2-38 ms)'),
                           ((38, 100), AQUA, 'sustained limit (from about 38 ms)')):
        ax.axvspan(a, b, color=c, alpha=0.14, lw=0, label=lab)
    ax.plot(t[m], z[m], color=INK2, lw=1.2, ls=(0, (3, 2)), label='zero data (no cap)')
    ax.plot(tu[m], u[m], color=BLUE, lw=1.6, label='random data')
    ax.set_xlim(-2, 100); ax.set_ylim(1500, 1995); ax.set_ylabel('SM clock (MHz)')
    ax.set_xlabel('time after the start of the burst (ms)'); legend(ax)
    save(fig, f'{SUB}/three_phases.png', 'The three phases of the power limiter during a burst of 100 ms on 148 SMs.')


def fig_lasting():
    """FFMA work in the 150 ms after a burst of T ms vs the same work after reset (t2f / t2fref), %."""
    fig, ax = plt.subplots(figsize=(8.2, 4))
    for n, c, off in ((148, BLUE, -0.6), (112, ORANGE, 0.6)):
        ref = bygpu([r for r in T2 if r['name'] == 't2fref' and r['nA'] == n], lambda r: r['ph_light'][1])
        Ts = sorted({int(r['cfg']['T']) for r in T2 if r['name'] == 't2f'}); med, lo, hi = [], [], []
        for T in Ts:
            v = bygpu([r for r in T2 if r['name'] == 't2f' and r['nA'] == n and int(r['cfg']['T']) == T], lambda r: r['ph_light'][2])
            x = [100 * (1 - v[g] / ref[g]) for g in v if g in ref]; med.append(np.median(x)); lo.append(min(x)); hi.append(max(x))
        Ts = np.array(Ts) + off; med = np.array(med)
        ax.errorbar(Ts, med, yerr=[med - lo, np.array(hi) - med], color=c, marker='o', ms=5, capsize=0, elinewidth=1, lw=1.8, label=f'{n} SMs')
    ax.axvspan(0, 25, color=GRID, alpha=0.5, lw=0, label='no lasting effect at 148 SMs')
    ax.set_xlim(15, 105); ax.set_ylim(-0.3, 6)
    ax.set_xlabel('length of the heavy burst T (ms)'); ax.set_ylabel('FFMA work lost in the next 150 ms (%)')
    title(ax, 'The lasting cost grows with time in the cap, and with SM count'); legend(ax)
    save(fig, f'{SUB2}/v1_loss_percent.png', 'FFMA work in the 150 ms after a burst, against the same work after rest.')


SUB2 = 'work_lost_after_burst'   # sub-folder for the fig-2 drafts
os.makedirs(os.path.join(OUT, SUB2), exist_ok=True)


def fig_vs_max():
    """FFMA throughput in the 150 ms after a burst, as % of the max throughput. Max = the same 150 ms of FFMA on a
    rested GPU (t2fref); a zero-data burst never reaches the cap, so FFMA after it runs at this same max."""
    fig, ax = plt.subplots(figsize=(8.2, 4))
    ax.axhline(100, color=INK2, lw=1.2, ls=(0, (3, 2)), label='max (no cap)')
    for n, c, off in ((148, BLUE, -0.6), (112, ORANGE, 0.6)):
        ref = bygpu([r for r in T2 if r['name'] == 't2fref' and r['nA'] == n], lambda r: r['ph_light'][1])
        Ts = sorted({int(r['cfg']['T']) for r in T2 if r['name'] == 't2f'}); med, lo, hi = [], [], []
        for T in Ts:
            v = bygpu([r for r in T2 if r['name'] == 't2f' and r['nA'] == n and int(r['cfg']['T']) == T], lambda r: r['ph_light'][2])
            x = [100 * v[g] / ref[g] for g in v if g in ref]; med.append(np.median(x)); lo.append(min(x)); hi.append(max(x))
        med = np.array(med)
        ax.errorbar(np.array(Ts) + off, med, yerr=[med - lo, np.array(hi) - med], color=c, marker='o', ms=5, capsize=0,
                    elinewidth=1, lw=1.8, label=f'random data, {n} SMs')
    ax.set_xlim(15, 105); ax.set_ylim(93.5, 100.6)
    ax.set_xlabel('length of the heavy burst (ms)'); ax.set_ylabel('FFMA throughput, % of max')
    legend(ax)
    r148, r112 = rested_ffma(148), rested_ffma(112)
    save(fig, f'{SUB2}/v2_throughput_vs_max.png', 'FFMA throughput in the 150 ms after a heavy burst, as a percent of the max throughput.',
         [f'* Max: the same FFMA on a rested GPU, with no cap ({r148:.1f} TFLOP/s on 148 SMs, {r112:.1f} on 112 SMs).',
          'Note: FFMA does not read data from memory. It does its operations on registers with fixed values from the kernel,',
          'so random data and zero data do not apply to it.'])


def rested_ffma(n):
    """FFMA rate on a rested GPU (t2fref: 150 ms of FFMA after 50 ms idle), TFLOP/s, median over boards. ph_light = FLOP in the phase."""
    v = bygpu([r for r in T2 if r['name'] == 't2fref' and r['nA'] == n], lambda r: r['ph_light'][1] / (r['ph_end_ms'][1] - r['ph_start_ms'][1]) * 1e-9)
    return float(np.median(list(v.values())))


def fall_time(t, x):
    """First t >= 10 ms where the 1 ms running mean of the clock is more than 40 MHz below the run's own 5-15 ms level; nan if none."""
    lvl = np.nanmedian(x[(t >= 5) & (t < 15)]); j = np.where((t >= 10) & (smooth(x, 10) < lvl - 40))[0]
    return t[j[0]] if len(j) else np.nan


def blog_numbers():
    """The numbers of blog sections 4-6 that the figures show (set t2): recovery times, single-run statistics, gap cost."""
    print('\nBursts on 148 SMs, random data, then idle (16 runs per burst length). Back to max = t_back (clock >= 1950 MHz to the end of the record).')
    print('Fall = fall_time (1 ms mean more than 40 MHz below the 5-15 ms level of the same run, from 10 ms on).\n')
    print('| burst ms | back to max, median of runs (ms) | back to max, single runs (ms) | runs back later than 10 ms (ms) | median clock 1-4 ms after the end (MHz) | median clock, last 5 ms of the burst (MHz) | no fall | fall before the end | fall after the end (ms after the start) |')
    print('|---|---|---|---|---|---|---|---|---|')
    allb = []
    for T in (20, 40, 50, 60, 100):
        t, X, rs = runs(T); u = np.nanmedian(X, 0)
        back = np.array([t_back(t, x, T) for x in X]); fall = np.array([fall_time(t, x) for x in X])
        if T in (40, 60, 100): allb += list(back)
        late = sorted(back[back > 10]); after = sorted(fall[fall >= T])
        print(f'| {T} | {np.nanmedian(back):.1f} | {np.nanmin(back):.0f}-{np.nanmax(back):.0f} | {", ".join(f"{v:.0f}" for v in late) or "-"} | '
              f'{np.nanmedian(u[(t >= T + 1) & (t < T + 4)]):.0f} | {np.nanmedian(u[(t >= T - 5) & (t < T)]):.0f} | {int(np.sum(np.isnan(fall)))} | '
              f'{int(np.sum(fall < T))} | {len(after)}' + (f' ({after[0]:.0f}-{after[-1]:.0f})' if after else '') + ' |')
    print(f'\nBack to max, single runs after bursts of 40, 60 and 100 ms: {np.nanmin(allb):.0f}-{np.nanmax(allb):.0f} ms.')
    t, X, rs = runs(20); back = np.array([t_back(t, x, 20) for x in X])
    print('20 ms burst, runs back later than 10 ms: lowest clock after the burst ' + ', '.join(f'{np.nanmin(x[t >= 21]):.0f} MHz ({b:.0f} ms)' for x, b in zip(X, back) if b > 10) + '.')
    print(f'Rested FFMA (t2fref): {rested_ffma(148):.1f} TFLOP/s on 148 SMs, {rested_ffma(112):.1f} TFLOP/s on 112 SMs (median over boards).')
    print('\n10 x (30 ms MMA, gap g), random data: time for the MMA work that takes 300 ms with zero data (no cap).')
    print('MMA time = 300 ms x (zero-data batches / random-data batches), median over boards. Total = MMA time + 9 gaps.\n')
    print('| gap ms | zero / random batches | MMA time ms | total ms |'); print('|---|---|---|---|')
    hb = lambda r: sum(r['ph_batches'][i] for i, k in enumerate(r['ph_kind']) if k == 1)
    for g in sorted({int(r['cfg']['g']) for r in T2 if r['name'] == 't2b'}):
        rows = [r for r in T2 if r['name'] == 't2b' and int(r['cfg']['g']) == g]
        u = bygpu([r for r in rows if r['data'] == 'urand'], hb); z = bygpu([r for r in rows if r['data'] == 'zero'], hb)
        q = float(np.median([z[b] / u[b] for b in u if b in z]))
        print(f'| {g} | {q:.3f} | {300 * q:.0f} | {300 * q + 9 * g:.0f} |')


# ---------------- Ridge (kernel/ridge/ridge.cu, arm opt, n = 148): per board median over 2 rounds; median and range over 3 boards
HBM_SPEC, PEAK_SPEC = 8.0, 148 * 8192 * 1.852e9 / 1e12   # HBM spec bandwidth; bf16 dense peak at 1852 MHz, our highest measured MMA clock (= 2245)
INF_X = 4096   # x position of I = inf (pure MMA, no HBM loads) on the log axis


def ridge_data():
    """Arrays over the finite I values plus the I = inf point: median [min, max] over boards of each field."""
    c, anc = ridge.curve()
    keys = sorted({I for I, d in c if I != 'inf'}, key=int)
    def stat(d, f, Is):
        v = [c[(I, d)][f] for I in Is]
        return np.array([[np.median(x), min(x), max(x)] for x in v])
    D = {'I': np.array([int(I) for I in keys], float), 'BW': float(np.median(anc['BW'])), 'P': float(np.median(anc['P']))}
    for d in ('urand', 'zero'):
        for f in ('A_main', 'mhz_true', 'P_W', 'share', 'rowclk'):
            D[d, f] = stat(d, f, keys); D[d, f, 'inf'] = stat(d, f, ['inf'])[0]
    return D


def ridge_x(ax):
    ax.set_xscale('log', base=2); ax.set_xlim(90, INF_X * 1.35)
    ticks = [128, 256, 512, 1024, 2048, INF_X]
    ax.set_xticks(ticks); ax.set_xticklabels([f'{t}' for t in ticks[:-1]] + ['pure\nMMA'], fontsize=8)
    ax.set_xticks([192, 320, 384, 640, 768, 1536], minor=True); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvspan(2048 * 1.25, INF_X / 1.25, color=SURF, lw=0, zorder=3)   # gap: I = inf is not on the I scale
    ax.set_xlabel('arithmetic intensity I (tensor FLOP per HBM byte)')


REF_STAR = ('** Reference roofline: 8 TB/s (B200 spec HBM bandwidth) and 2245 TFLOP/s (148 SMs x 8192 FLOP/cycle x 1852 MHz, '
            'about our highest zero-data MMA clock).')
POWER_STAR = ('* Energy-counter power. It reads 3-5 % high in about 1 of 4 runs (cause not found), so values above 1000 W do not '
              'show power over the cap.')


def ridge_star(D):
    return (f'* Measured roofline: {D["BW"]:.2f} TB/s (TMA read stream from HBM) and {D["P"]:.0f} TFLOP/s (pure MMA), both with zero data on the '
            f'same kernel. Ridge at I = {D["P"] / D["BW"]:.0f}.')


def errline(ax, x, M, xi, mi, **kw):
    """Median line with a range bar per point over the finite I, plus the I = inf point (not joined)."""
    ax.errorbar(x, M[:, 0], yerr=[M[:, 0] - M[:, 1], M[:, 2] - M[:, 0]], elinewidth=1, capsize=0, **kw)
    kw.pop('label', None); kw.pop('ls', None)
    ax.errorbar([xi], [mi[0]], yerr=[[mi[0] - mi[1]], [mi[2] - mi[0]]], elinewidth=1, capsize=0, ls='none', **kw)


def fig_roofline(logy):
    """Measured roofline (zero-data anchors of the same kernel) and the reference roofline; measured rate with random data and with zero data."""
    D = ridge_data(); I = D['I']; ridge_I = D['P'] / D['BW']
    xx = np.geomspace(80, 2048 * 1.2, 400)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(xx, np.minimum(xx * HBM_SPEC, PEAK_SPEC), color=INK2, lw=0.9, ls=(0, (1, 2)), label='reference roofline (8 TB/s, 2245 TFLOP/s) **')
    ax.plot(xx, np.minimum(xx * D['BW'], D['P']), color=INK, lw=1.6, label='measured roofline (no cap)')
    ax.plot([INF_X / 1.2, INF_X * 1.2], [D['P']] * 2, color=INK, lw=1.6)
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    errline(ax, I, D['zero', 'A_main'], INF_X, D['zero', 'A_main', 'inf'], color=INK2, lw=1.2, ls=(0, (3, 2)), marker='o', ms=5, mfc=SURF, mew=1.2, label='zero data')
    errline(ax, I, D['urand', 'A_main'], INF_X, D['urand', 'A_main', 'inf'], color=BLUE, lw=1.8, marker='o', ms=5, label='random data (cap)')
    ridge_x(ax)
    if logy:
        ax.set_yscale('log', base=2); ax.set_ylim(500, 2900)
        ax.set_yticks([500, 750, 1000, 1500, 2000]); ax.set_yticklabels(['500', '750', '1000', '1500', '2000'])
    else:
        ax.set_ylim(0, 2450)
    ax.set_ylabel('bf16 tensor throughput (TFLOP/s)'); legend(ax)
    save(fig, f'{SUB5}/roofline_{"loglog" if logy else "linear"}.png',
         'Roofline of the B200 and the measured throughput of one kernel that streams data from HBM to the tensor cores.', [ridge_star(D), REF_STAR])


def fig_roof_gap():
    """Gap between the measured roofline and the random-data rate, split into the part that the clock cut explains
    (roofline at the measured SM clock, min(I BW, 148 x 8192 x f)) and the rest."""
    D = ridge_data(); I = D['I']; ridge_I = D['P'] / D['BW']
    U = D['urand', 'A_main'][:, 0]; F = D['urand', 'mhz_true'][:, 0]
    g = np.geomspace(I[0], I[-1], 600); lg = np.log2(g)
    Rg = np.minimum(g * D['BW'], D['P']); Fg = np.interp(lg, np.log2(I), F); Ug = np.interp(lg, np.log2(I), U)
    Cg = np.minimum(g * D['BW'], 148 * 8192 * Fg * 1e-6)   # roofline at the row clock
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.fill_between(g, Cg, Rg, color=SEQ[0], alpha=0.45, lw=0, label='lost to the SM clock cut')
    ax.fill_between(g, Ug, Cg, color=ORANGE, alpha=0.30, lw=0, label='other loss (single producer thread)')
    ui, fi = D['urand', 'A_main', 'inf'][0], D['urand', 'mhz_true', 'inf'][0]
    ax.fill_between([INF_X / 1.2, INF_X * 1.2], [ui] * 2, [D['P']] * 2, color=SEQ[0], alpha=0.45, lw=0)
    ax.plot(np.geomspace(80, 2048 * 1.2, 400), np.minimum(np.geomspace(80, 2048 * 1.2, 400) * D['BW'], D['P']), color=INK, lw=1.6, label='measured roofline (no cap)')
    ax.plot([INF_X / 1.2, INF_X * 1.2], [D['P']] * 2, color=INK, lw=1.6)
    ax.plot(I, U, color=BLUE, lw=1.8, marker='o', ms=4.5, label='random data (cap)'); ax.plot([INF_X], [ui], color=BLUE, marker='o', ms=4.5)
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    ridge_x(ax); ax.set_ylim(0, 2450); ax.set_ylabel('bf16 tensor throughput (TFLOP/s)'); legend(ax)
    save(fig, f'{SUB5}/roofline_gap_shaded.png', 'The gap between the roofline and the throughput with random data. At I >= 256 the clock cut explains all of it.',
         [ridge_star(D), '* Clock-cut part: roofline at the measured SM clock, min(I x BW, 148 x 8192 FLOP per cycle x clock), against the roofline.'])


def fig_roof_share():
    """Share of the measured (uncapped) roofline: random data and zero data."""
    D = ridge_data(); I = D['I']; ridge_I = D['P'] / D['BW']
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axhline(100, color=INK, lw=1.2, label='measured roofline (100 %)')
    errline(ax, I, D['zero', 'share'], INF_X, D['zero', 'share', 'inf'], color=INK2, lw=1.2, ls=(0, (3, 2)), marker='o', ms=5, mfc=SURF, mew=1.2, label='zero data')
    errline(ax, I, D['urand', 'share'], INF_X, D['urand', 'share', 'inf'], color=BLUE, lw=1.8, marker='o', ms=5, label='random data (cap)')
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    ridge_x(ax); ax.set_ylim(40, 104); ax.set_ylabel('share of the measured roofline (%)'); legend(ax)
    save(fig, f'{SUB5}/share_of_roofline.png', 'The share of the roofline that the kernel gets at each arithmetic intensity.', [ridge_star(D)])


def fig_ridge():
    """Speed loss against the roofline and SM clock cut, random data."""
    D = ridge_data(); I = D['I']; ridge_I = D['P'] / D['BW']
    zf = [D['zero', 'mhz_true'][k, 0] for k in range(len(I)) if D['zero', 'share'][k, 0] > 99.5] + [D['zero', 'mhz_true', 'inf'][0]]
    f0 = float(np.median(zf))   # SM clock with zero data where the kernel is at the roofline (no cap)
    L = 100 - D['urand', 'share']; Li = 100 - D['urand', 'share', 'inf']
    C = 100 * (1 - D['urand', 'mhz_true'] / f0); Ci = 100 * (1 - D['urand', 'mhz_true', 'inf'] / f0)
    L = L[:, [0, 2, 1]]; Li = Li[[0, 2, 1]]; C = C[:, [0, 2, 1]]; Ci = Ci[[0, 2, 1]]   # min / max swap under 100 - x
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    errline(ax, I, C, INF_X * 0.92, Ci, color=ORANGE, lw=1.8, marker='o', ms=4, label=f'SM clock cut (against {f0:.0f} MHz)')
    errline(ax, I, L, INF_X, Li, color=BLUE, lw=1.8, marker='o', ms=4.5, label='speed loss (against the roofline)')
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    ridge_x(ax); ax.set_ylim(0, 50); ax.set_ylabel('random data (%)'); legend(ax)
    save(fig, f'{SUB5}/loss_vs_intensity.png', 'Speed loss and SM clock cut with random data at each arithmetic intensity.',
         [ridge_star(D), f'* {f0:.0f} MHz: the SM clock with zero data where the kernel is at the roofline (no cap).'])


def fig_power():
    """Board power with random data and with zero data, and the 1000 W cap."""
    D = ridge_data(); I = D['I']; ridge_I = D['P'] / D['BW']
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.axhline(1000, color=INK, lw=1.3, ls=(0, (3, 2)), label='power cap (1000 W)')
    errline(ax, I, D['urand', 'P_W'], INF_X, D['urand', 'P_W', 'inf'], color=BLUE, lw=1.8, marker='o', ms=5, label='random data')
    errline(ax, I, D['zero', 'P_W'], INF_X, D['zero', 'P_W', 'inf'], color=INK2, lw=1.2, ls=(0, (3, 2)), marker='o', ms=5, mfc=SURF, mew=1.2, label='zero data')
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    ridge_x(ax); ax.set_ylim(0, 1150); ax.set_ylabel('board power (W)'); legend(ax)
    save(fig, f'{SUB5}/power_vs_intensity.png', 'Board power at each arithmetic intensity, with random data and with zero data.', [POWER_STAR])


SUB6 = 'scheduling'
os.makedirs(os.path.join(OUT, SUB6), exist_ok=True)


def pct(a, x):
    """Speed-up T_a / T_x - 1 in %, per board (a, x: board -> per-board median time), as (median, min, max) over boards."""
    v = [100 * (a[b] / x[b] - 1) for b in a if b in x]
    return float(np.median(v)), min(v), max(v)


def fig_schedules():
    """B2: time saved against the sequential schedule (all MMA, then all copy), random data against zero data.
    Sets q4 (schedule_fixed_quota.py, hr=none) and qt (schedule_shared_pools.py); the same speed-ups as the tables of those scripts."""
    import schedule_fixed_quota as sfq, schedule_shared_pools as ssp
    q4 = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in sfq.load():
        if r['hr'] == 'none': q4[(r['arm'], r['data'])][r['gpu']].append(r['total_ms'])
    q4 = {k: {b: float(np.median(v)) for b, v in bb.items()} for k, bb in q4.items()}
    qt = {k: {b: v['T'] for b, v in bb.items()} for k, bb in ssp.per_board(ssp.load('qt'), None, lambda r: dict(T=r['total_ms'])).items()}
    g = lambda M, ref, arm: [pct(M[(ref, d)], M[(arm, d)]) for d in ('urand', 'zero')]
    arms = [('MMA chunks with idle gaps', *g(q4, 'A', 'D40')),
            ('chunks of 40 ms, copy between', *g(q4, 'A', 'B40')),
            ('chunks of 20 ms, copy between', *g(q4, 'A', 'B20')),
            ('chunks of 10 ms, copy between', *g(qt, 'A', 'B10')),
            ('SM split: 128 MMA + 20 copy', *g(qt, 'Ap', 'S128')),
            ('SM split: 112 MMA + 36 copy', *g(qt, 'Ap', 'S112')),
            ('SM split: 96 MMA + 52 copy', *g(qt, 'Ap', 'S96'))]
    print('\nSchedule figure: speed-up against the sequential schedule, % (median [min, max] over boards):')
    print('| arm | random data | zero data |'); print('|---|---|---|')
    for a in arms: print(f'| {a[0]} | ' + ' | '.join(f'{m:+.1f} [{lo:+.1f}, {hi:+.1f}]' for m, lo, hi in a[1:]) + ' |')
    y = np.arange(len(arms))[::-1]; h = 0.36
    U = np.array([a[1] for a in arms]); Z = np.array([a[2] for a in arms])
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.barh(y + h / 2, Z[:, 0], height=h, color=INK2, alpha=0.55, label='zero data (no cap)')
    ax.barh(y - h / 2, U[:, 0], height=h, color=BLUE, label='random data (cap)')
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y); ax.set_yticklabels([a[0] for a in arms], fontsize=9); ax.grid(axis='y', visible=False)
    ax.set_xlim(-30, 16); ax.set_xlabel('faster (+) or slower (-) than the sequential schedule (%)'); legend(ax)
    save(fig, f'{SUB6}/schedule_gain_random_vs_zero.png', 'The same MMA and HBM-copy work in different schedules, against all MMA first and then all copy.',
         ['* Idle-gap and 40/20 ms rows: one test. 10 ms and SM-split rows: a second test with shared work pools. Each row has its own sequential reference.'])


def fig_sm_count():
    """B3: clock with random data / clock with zero data, in the fast plateau (2-10 ms) and late in a 500 ms burst (420-480 ms), by SM count.
    n = the SMs that ran (thresholds_by_sm_count.long_burst; sets l1 and wa/w4)."""
    from thresholds_by_sm_count import long_burst
    L = long_burst(load('l1') + [r for r in load('wa') if r['name'] == 'w4'])
    st = lambda d: (float(np.median(list(d.values()))), min(d.values()), max(d.values()))
    n = np.array(sorted(L)); F = np.array([st(L[k]['plat']) for k in n]); S = np.array([st(L[k]['late']) for k in n])
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for A, c, lab in ((F, YELLOW, 'fast plateau (2-10 ms)'), (S, AQUA, 'sustained limit (420-480 ms)')):
        ax.errorbar(n, 100 * A[:, 0], yerr=[100 * (A[:, 0] - A[:, 1]), 100 * (A[:, 2] - A[:, 0])], color=c, marker='o', ms=5, lw=1.8, elinewidth=1, label=lab)
    ax.axhline(100, color=INK2, lw=1.1, ls=(0, (3, 2)), label='zero data (no cap)')
    ax.set_xlim(92, 152); ax.set_ylim(78, 102); ax.set_xlabel('SMs that run MMA'); ax.set_ylabel('clock, % of the zero-data clock'); legend(ax)
    save(fig, f'{SUB}/sustained_by_sm_count.png', 'The clock in one burst of 500 ms with random data, against zero data, for each number of MMA SMs.')


def fig_timer():
    """10 x (30 ms heavy, gap g): clock in each heavy phase. g = 0 = one 300 ms burst cut in 30 ms windows."""
    fig, ax = plt.subplots(figsize=(8.2, 4))
    gs = sorted({int(r['cfg']['g']) for r in T2 if r['name'] == 't2b'})
    for g, c in zip(gs[::-1], SEQ):
        rows = [r for r in T2 if r['name'] == 't2b' and int(r['cfg']['g']) == g and r['data'] == 'urand']
        if g == 0: per = [bygpu(rows, lambda r, k=k: wmed(r, 50 + 30 * k + 2, 50 + 30 * k + 30)) for k in range(10)]
        else: per = [bygpu(rows, lambda r, k=k: wmed(r, r['ph_start_ms'][1 + 2 * k] + 2, r['ph_end_ms'][1 + 2 * k])) for k in range(10)]
        y = [np.median(list(p.values())) for p in per]
        ax.plot(np.arange(1, 11), y, color=c, marker='o', ms=4, lw=1.8, label='no gap (one 300 ms burst)' if g == 0 else f'gap {g} ms')
    ax.set_xticks(range(1, 11)); ax.set_xlim(0.7, 10.3)
    ax.set_xlabel('heavy phase number (each phase = 30 ms of MMA)'); ax.set_ylabel('SM clock in the phase (MHz)')
    title(ax, 'Short gaps do not reset the limiter: it adds up the time in the cap'); legend(ax, title='gap between phases', title_fontsize=8)
    save(fig, f'{SUB3}/clock_per_phase_by_gap.png', 'Ten MMA phases of 30 ms on 148 SMs, with a gap after each phase. Random data.')


# ---------------- G3 (set s3, job 24636)
LIGHT_WIN = [('0-20', 2), ('20-50', 4), ('50-100', 6)]   # light-phase windows (ms) and their phase index (set s3)


def wmean(r, a, b):
    """Time-mean clock (all-SM series) over [a, b) ms: work in a window is a time integral, so the clock is averaged the same way."""
    x = r['tr'][8, 0]; m = (r['t'] >= a) & (r['t'] < b) & (x > 0)
    return float(x[m].mean()) if m.any() else np.nan


def light_points(S3, X):
    """(board, B, window) -> (clock ratio, speed) for light kind X after a random-data burst of B ms, against the rested run (B = 0)."""
    rs = [r for r in S3 if r['cfg']['X'] == X]; wins = LIGHT_WIN[:2] if X == 'C' else LIGHT_WIN; pts = {}
    for g in sorted({r['gpu'] for r in rs}):
        gr = [r for r in rs if r['gpu'] == g]; ref = [r for r in gr if r['cfg']['B'] == '0']
        for w, i in wins:
            j = i - 1   # the rested run has no burst phase, so its light phases sit one index earlier
            wr = np.median([r['ph_light'][j] for r in ref]); cr = np.median([wmean(r, r['ph_start_ms'][j], r['ph_end_ms'][j]) for r in ref])
            for B in ('500', '100', '30'):
                sel = [r for r in gr if r['cfg']['B'] == B and r['data'] == 'urand']
                if sel: pts[(g, B, w)] = (np.median([wmean(r, r['ph_start_ms'][i], r['ph_end_ms'][i]) for r in sel]) / cr,
                                          np.median([r['ph_light'][i] for r in sel]) / wr)
    return pts


LIGHT = (('F', 'FFMA (compute)'), ('S', 'shared memory'), ('T', 'tensor memory'), ('L', 'L2'),
         ('P', 'pointer chase (memory latency)'), ('C', 'HBM copy (bandwidth)'))


def fig_light_vs_clock():
    """Measured speed of light work against the clock ratio after a burst (set s3, job 24636). No model is fitted.
    Prints, per kind, the clock ratio and the speed in the 0-20 ms window after a 100 ms burst: median [min, max] over boards."""
    S3 = load('s3'); P = {X: light_points(S3, X) for X, _ in LIGHT}
    print('\nLight work, 0-20 ms after a 100 ms random-data burst (median [min, max] over boards):')
    print('| work | clock ratio | speed | speed loss / clock loss |'); print('|---|---|---|---|')
    for X, name in LIGHT:
        v = [P[X][k] for k in P[X] if k[1] == '100' and k[2] == '0-20']; c = [x for x, _ in v]; sp = [y for _, y in v]
        q = [(1 - y) / (1 - x) for x, y in v]
        f = lambda a, nd: f'{np.median(a):.{nd}f} [{min(a):.{nd}f}, {max(a):.{nd}f}]'
        print(f'| {name} | {f(c, 3)} | {f(sp, 3)} | {f(q, 2)} |')
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for (X, name), c in zip((LIGHT[0], LIGHT[4], LIGHT[5]), (BLUE, ORANGE, AQUA)):
        ax.scatter(*zip(*P[X].values()), color=c, s=24, zorder=3, edgecolor=SURF, lw=0.8, label=name)
    ax.plot([0.78, 1], [0.78, 1], color=INK2, lw=0.8, ls=':', label='speed falls exactly with the clock')
    ax.set_xlim(0.775, 1.005); ax.set_ylim(0.8, 1.01)
    ax.set_xlabel('clock ratio (clock / clock after rest)'); ax.set_ylabel('speed / speed after rest'); legend(ax)
    save(fig, f'{SUB4}/speed_vs_clock.png', 'Light work on all SMs after a heavy burst of 30, 100 or 500 ms. One marker for each GPU and time window.')


if __name__ == '__main__':
    blog_numbers(); fig_bursts(); fig_three_phases(); fig_recovery(); fig_lasting(); fig_vs_max(); fig_timer(); fig_light_vs_clock(); fig_ridge(); fig_roofline(True); fig_roofline(False); fig_roof_gap(); fig_roof_share(); fig_power(); fig_schedules(); fig_sm_count()
