"""Figures of the ridge-point study (results/ridge.md): kernel/ridge/ridge.cu, arm opt, n = 148, sets ridge_arms and
ridge_high. Values come from ridge.curve() (per board: median over rounds; plots: median and [min, max] over boards).
Usage (from analysis/):
  python3 ridge_figs.py                  the study data (data/ridge/) -> results/fig/ridge/*.png
  python3 ridge_figs.py --yours <dir>    also plot your random-data rows from <dir> (sets ridge_arms and ridge_high,
                                        any job id) -> <dir>/fig/*.png"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ridge

YOURS = sys.argv[sys.argv.index('--yours') + 1] if '--yours' in sys.argv else None
OUT = os.path.join(YOURS, 'fig') if YOURS else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'fig', 'ridge')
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




HBM_SPEC, PEAK_REF = 8.0, 148 * 8192 * 1.852e9 / 1e12   # spec HBM bandwidth (8 TB/s); tensor peak at 1852 MHz, the highest
                                                         # SM clock of the zero-data MMA rows (= 2245 TFLOP/s; computed, not a datasheet value)
INF_X = 4096   # x position of I = inf (pure MMA, no HBM loads) on the log axis


def ridge_data(dirs=None, jb=None):
    """Arrays over the finite I values plus the I = inf point: median [min, max] over boards of each field."""
    c, anc = ridge.curve(dirs, jb)
    keys = sorted({I for I, d in c if I != 'inf' and d == 'urand'}, key=int)
    def stat(d, f, Is):
        v = [c[(I, d)][f] for I in Is]
        return np.array([[np.median(x), min(x), max(x)] if x else [np.nan] * 3 for x in v]).reshape(-1, 3)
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


REF_STAR = ('** Reference roofline: 8 TB/s (B200 spec HBM bandwidth) and 2245 TFLOP/s '
            '(148 SMs x 8192 FLOP/cycle x 1852 MHz, about our highest zero-data MMA clock).')


def ridge_star(D):
    return (f'* Measured roofline: {D["BW"]:.2f} TB/s (TMA read stream from HBM) and {D["P"]:.0f} TFLOP/s (pure MMA), both with zero data on the '
            f'same kernel. Ridge at I = {D["P"] / D["BW"]:.0f}.')


def yours(ax, f):
    """With --yours: your random-data medians (over your boards) on the same axes."""
    if not YOURS: return
    Y = ridge_data([YOURS], '*')
    if not len(Y['I']): return
    ax.plot(Y['I'], Y['urand', f][:, 0], color=ORANGE, lw=0, marker='D', ms=5, label='random data, your runs')
    if not np.isnan(Y['urand', f, 'inf'][0]): ax.plot([INF_X], [Y['urand', f, 'inf'][0]], color=ORANGE, lw=0, marker='D', ms=5)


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
    ax.plot(xx, np.minimum(xx * HBM_SPEC, PEAK_REF), color=INK2, lw=0.9, ls=(0, (1, 2)), label='reference roofline (8 TB/s, 2245 TFLOP/s) **')
    ax.plot(xx, np.minimum(xx * D['BW'], D['P']), color=INK, lw=1.6, label='measured roofline (no cap)')
    ax.plot([INF_X / 1.2, INF_X * 1.2], [D['P']] * 2, color=INK, lw=1.6)
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    errline(ax, I, D['zero', 'A_main'], INF_X, D['zero', 'A_main', 'inf'], color=INK2, lw=1.2, ls=(0, (3, 2)), marker='o', ms=5, mfc=SURF, mew=1.2, label='zero data')
    errline(ax, I, D['urand', 'A_main'], INF_X, D['urand', 'A_main', 'inf'], color=BLUE, lw=1.8, marker='o', ms=5, label='random data (cap)')
    yours(ax, 'A_main'); ridge_x(ax)
    if logy:
        ax.set_yscale('log', base=2); ax.set_ylim(500, 2900)
        ax.set_yticks([500, 750, 1000, 1500, 2000]); ax.set_yticklabels(['500', '750', '1000', '1500', '2000'])
    else:
        ax.set_ylim(0, 2450)
    ax.set_ylabel('bf16 tensor throughput (TFLOP/s)'); legend(ax)
    save(fig, f'roofline_{"loglog" if logy else "linear"}.png',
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
    ax.fill_between(g, Ug, Cg, color=ORANGE, alpha=0.30, lw=0, label='other loss (source not measured)')
    ui, fi = D['urand', 'A_main', 'inf'][0], D['urand', 'mhz_true', 'inf'][0]
    ax.fill_between([INF_X / 1.2, INF_X * 1.2], [ui] * 2, [D['P']] * 2, color=SEQ[0], alpha=0.45, lw=0)
    ax.plot(np.geomspace(80, 2048 * 1.2, 400), np.minimum(np.geomspace(80, 2048 * 1.2, 400) * D['BW'], D['P']), color=INK, lw=1.6, label='measured roofline (no cap)')
    ax.plot([INF_X / 1.2, INF_X * 1.2], [D['P']] * 2, color=INK, lw=1.6)
    ax.plot(I, U, color=BLUE, lw=1.8, marker='o', ms=4.5, label='random data (cap)'); ax.plot([INF_X], [ui], color=BLUE, marker='o', ms=4.5)
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    ridge_x(ax); ax.set_ylim(0, 2450); ax.set_ylabel('bf16 tensor throughput (TFLOP/s)'); legend(ax)
    save(fig, f'roofline_gap_shaded.png', 'The gap between the roofline and the throughput with random data. At I >= 256 the clock cut explains all of it.',
         [ridge_star(D), '* Clock-cut part: roofline at the measured SM clock, min(I x BW, 148 x 8192 FLOP per cycle x clock), against the roofline.',
          '* Measured at the dots only; between them the clock and the rate are interpolated (log I), so the shapes there are not data.'])


def fig_roof_share():
    """Share of the measured (uncapped) roofline: random data and zero data."""
    D = ridge_data(); I = D['I']; ridge_I = D['P'] / D['BW']
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axhline(100, color=INK, lw=1.2, label='measured roofline (100 %)')
    errline(ax, I, D['zero', 'share'], INF_X, D['zero', 'share', 'inf'], color=INK2, lw=1.2, ls=(0, (3, 2)), marker='o', ms=5, mfc=SURF, mew=1.2, label='zero data')
    errline(ax, I, D['urand', 'share'], INF_X, D['urand', 'share', 'inf'], color=BLUE, lw=1.8, marker='o', ms=5, label='random data (cap)')
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    yours(ax, 'share'); ridge_x(ax); ax.set_ylim(40, 104); ax.set_ylabel('share of the measured roofline (%)'); legend(ax)
    save(fig, f'share_of_roofline.png', 'The share of the roofline that the kernel gets at each arithmetic intensity.', [ridge_star(D)])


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
    save(fig, f'loss_vs_intensity.png', 'Speed loss and SM clock cut with random data at each arithmetic intensity.',
         [ridge_star(D), f'* {f0:.0f} MHz: the SM clock with zero data where the kernel is at the roofline (no cap).'])


def fig_power():
    """Board power with random data and with zero data, and the 1000 W cap."""
    D = ridge_data(); I = D['I']; ridge_I = D['P'] / D['BW']
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.axhline(1000, color=INK, lw=1.3, ls=(0, (3, 2)), label='power cap (1000 W)')
    errline(ax, I, D['urand', 'P_W'], INF_X, D['urand', 'P_W', 'inf'], color=BLUE, lw=1.8, marker='o', ms=5, label='random data')
    errline(ax, I, D['zero', 'P_W'], INF_X, D['zero', 'P_W', 'inf'], color=INK2, lw=1.2, ls=(0, (3, 2)), marker='o', ms=5, mfc=SURF, mew=1.2, label='zero data')
    ax.axvline(ridge_I, color=INK2, lw=0.9, ls=(0, (1, 2)), label=f'ridge point (I = {ridge_I:.0f})')
    yours(ax, 'P_W'); ridge_x(ax); ax.set_ylim(0, 1150); ax.set_ylabel('board power (W)'); legend(ax)
    save(fig, f'power_vs_intensity.png', 'Board power at each arithmetic intensity, with random data and with zero data.')


if __name__ == '__main__':
    fig_roofline(True); fig_roofline(False); fig_roof_gap(); fig_roof_share(); fig_ridge(); fig_power()
