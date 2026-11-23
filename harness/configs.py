"""Config sets for build/lm (and build/ridge/ridge for the ridge_* sets): python3 harness/configs.py -> cfg/<set>_r<rank>.txt (rank 0..3, one file per GPU).

Each line is one lm launch (key=val). lm idles reset_s = 2 s before each launch and drops the row if NVML 0x4 is set.
The ridge_* sets are different: build/ridge/ridge idles pre_idle_ms = 300 ms before each launch and keeps all rows
(also the rows with 0x4; the row has share4).
Pairs (data=urand, data=zero) stay adjacent. Rounds alternate order (ABAB): odd rounds reverse the item order and the order
inside each pair. A seed per (set, rank) also shuffles the items inside each round. The seeds reproduce the runs in results/."""
import os, random

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cfg')
PAIR = lambda base: (f'{base} data=urand', f'{base} data=zero')


def rounds(items, nr, seed):
    out = []
    for r in range(nr):
        seq = list(items); random.Random(seed * 100 + r).shuffle(seq)
        if r % 2: seq = list(reversed(seq))
        for it in seq:
            g = it if isinstance(it, tuple) else (it,)
            if r % 2: g = tuple(reversed(g))
            out += [f'{x} round={r} ev={r}' for x in g]
    return out


# P1: one burst of T ms after reset, then 1 s of gap (clock and ruler speed after the burst).
def p1(seed):
    it = []
    for T in (20, 50, 100, 200, 500):
        for gp in ('dense', 'sparse'): it.append(PAIR(f'name=p1 T={T} n=148 pat=G50,H{T},G1000 gap={gp}'))
    for T in (100, 500): it.append(PAIR(f'name=p1 T={T} n=148 pat=G50,H{T},G1000 gap=quiet'))
    for T in (100, 500):
        for gp in ('dense', 'sparse'): it.append(PAIR(f'name=p1 T={T} n=112 pat=G50,H{T},G1000 gap={gp}'))
    return rounds(it, 6, seed)


# P2: burst A, idle gap g, then a 20 ms test burst B; p2ref = B after reset.
def p2(seed):
    it = []
    for A in (100, 500):
        for g in (20, 50, 100, 200, 500, 1000):
            base = f'name=p2 A={A} g={g} pat=G50,H{A},G{g},H20,G300 gap=sparse'
            it.append(PAIR(base) if (A == 500 and g in (20, 200)) else f'{base} data=urand')
    it.append('name=p2ref A=0 g=-1 pat=G50,H20,G300 gap=sparse data=urand')
    return rounds(it, 6, seed)


# P3: 10 % duty cycle at four burst lengths (1, 10, 100, 500 ms on).
def p3(seed):
    it = []
    for on, off, dur in ((1, 9, 5000), (10, 90, 5000), (100, 900, 5000), (500, 4500, 10000)):
        it.append(PAIR(f'name=p3 on={on} off={off} pat=G50,{dur // (on + off)}xH{on}:G{off},G100 gap=sparse'))
    return rounds(it, 2, seed)


# L1: one 500 ms burst after reset at n = 96..148 SMs.
def l1(seed):
    return rounds([PAIR(f'name=l1 n={n} T=500 pat=G50,H500,G500 gap=sparse') for n in (96, 104, 112, 120, 128, 136, 148)], 6, seed)


# L3: A = 500 ms, gap g filled with light work X, then a 20 ms test burst B. l3x = X alone after reset, then B.
LIGHT = {'idle': ('G', ''), 'copy': ('C', ''), 'ffma': ('F', ''), 'med64': ('M', ' mk=64'), 'med88': ('M', ' mk=88')}
def l3(seed):
    it = []
    for x, (k, extra) in LIGHT.items():
        for g in (20, 50, 100, 200, 500):
            it.append(f'name=l3 X={x} A=500 g={g} pat=G50,H500,{k}{g},H20,G300 gap=sparse data=urand{extra}')
        if x != 'idle': it.append(f'name=l3x X={x} A=0 g=200 pat=G50,{k}200,H20,G300 gap=sparse data=urand{extra}')
    it.append('name=l3ref X=none A=0 g=-1 pat=G50,H20,G300 gap=sparse data=urand')
    return rounds(it, 6, seed)


# rul: ruler FFMA on all SMs (hr=all, as in every other set) vs on the 8 tracer SMs only; 10 ms slices give an MMA-only speed trace.
def rul(seed):
    it = []
    for hr in ('all', 'tracer'):
        for T in (100, 500):
            it.append(PAIR(f'name=rul hr={hr} T={T} sliced=1 n=148 pat=G50,{",".join(["H10"] * (T // 10))},G500 gap=sparse'))
        it.append(PAIR(f'name=rul hr={hr} T=500 sliced=0 n=148 pat=G50,H500,G500 gap=sparse'))
    return rounds(it, 6, seed)


# wa: W1 burst power per n (25 x [20 ms burst, 180 ms gap]) + idle control; W4 one 500 ms burst at more n; W4long one 2.5 s burst.
def wa(seed):
    it = [PAIR(f'name=w1 n={n} pat=G50,25xH20:G180,G100 gap=sparse') for n in (96, 100, 104, 108, 112, 120, 128, 132, 136, 148)]
    it.append('name=w1idle n=148 pat=G5150 gap=sparse data=zero')
    it += [PAIR(f'name=w4 n={n} T=500 pat=G50,H500,G500 gap=sparse') for n in (100, 108, 130, 132, 134)]
    it.append(PAIR('name=w4long n=148 T=2500 pat=G50,H2500,G500 gap=sparse'))
    return rounds(it, 3, seed)


# wb: W2 light work (F = FFMA, C = copy) right after a burst of T ms, and alone (w2x); W3a 10 ms burst after A = 500 ms and
# idle gap g = 1..50 ms; W3b 10 ms all-SM steps on top of medium MMA on mk SMs.
def wb(seed):
    it = []
    for x in ('F', 'C'):
        xs = f'{x}20,G0.001,{x}30,G0.001,{x}50,G0.001,{x}100'   # 1 us gaps keep the four light sub-phases separate
        for T in (10, 20, 30, 500): it.append(PAIR(f'name=w2 X={x} T={T} n=148 pat=G50,H{T},{xs},G200 gap=sparse'))
        it.append(f'name=w2x X={x} T=0 n=148 pat=G50,{xs},G200 gap=sparse data=urand')
    for g in (1, 2, 5, 10, 20, 50): it.append(f'name=w3a g={g} n=148 pat=G50,H500,G{g},H10,G300 gap=sparse data=urand')
    it.append('name=w3aref g=-1 n=148 pat=G50,H10,G300 gap=sparse data=urand')
    it.append('name=w3a g=5 n=148 pat=G50,H500,G5,H10,G300 gap=sparse data=zero')
    for mk in (96, 112):
        it.append(PAIR(f'name=w3b mk={mk} step=1 n=148 pat=G50,M300,{",".join(["H10,M90"] * 5)},G300 gap=sparse'))
        it.append(PAIR(f'name=w3b mk={mk} step=0 n=148 pat=G50,M800,G300 gap=sparse'))
    it.append(PAIR('name=w3b mk=0 step=1 n=148 pat=G50,G300,5xH10:G90,G300 gap=sparse'))
    return rounds(it, 4, seed)


# e1s: one 1.2 s burst after reset at n = 104..148 (does anything change after the ~400 ms second step, and does it depend on n?).
def e1s(seed):
    return rounds([PAIR(f'name=e1s n={n} T=1200 pat=G50,H1200,G500 gap=sparse') for n in (104, 112, 120, 136, 148)], 3, seed)



# dom: clock-domain map for build/smclock. MMA (zero data) on one SM at a time; the analysis finds the idle SMs that slow down.
# The 19 SMs are one SM of each cluster group that the startup cluster probe finds. Order is fixed (no seed).
def dom(seed):
    sms = (0, 2, 4, 6, 8, 10, 12, 14, 64, 122, 124, 126, 128, 130, 132, 134, 142, 144, 146)
    return ['pat=idle dur_s=1.5'] + [f'pat=one:{sm} data=zero dur_s=1.5 name=dom' for sm in sms]


# dom2: every even SM (one per 2-SM pair), so no SM list taken from one board's map; run on every board (ranks 0-7).
def dom2(seed):
    sms = range(0, 148, 2)
    return ['pat=idle dur_s=1.5'] + [f'pat=one:{sm} data=zero dur_s=1.5 name=dom' for sm in sms]

def domx(seed):   # map check before cdx: variant A -> SM 144 and 146 both slow D0; variant B -> 144 slows D3, 146 slows D4
    return ['pat=idle dur_s=1.5'] + [f'pat=one:{sm} data=zero dur_s=1.5 name=dom' for sm in (144, 146)]


# cdx: cross-domain throttle (plans/cross_domain_throttle.md). MMA (M phase) on all SMs of some clock domains, FFMA ruler on every
# SM (gap=dense). Does the cap clock cut reach the light domains? Light domains in the main arms are only D1, D2, D5, D6, D7
# (same SMs on map variants A and B). n=148: full grid, no green-context partition. Each arm is a urand / zero pair.
# Predictions (approved 2026-11-21; a reference only, they must not steer the analysis):
#   P1 start dip (0-1 ms): k = dL/dH near 0 (|k| < 0.3, or |dL| < 20 MHz where |dH| >= 40 MHz): the dip stays in the MMA domains.
#   P2 fast plateau (2-10 ms) and sustained (40-1200 ms): light domains also decrease; c_L(urand) - c_H(urand) < 20 MHz
#      (one clock ceiling for the full chip).
#   P3 L4 (72 SMs, no cap): dL < 10 MHz in all windows.
#   P4 after the M phase: light domains recover at the same time as the MMA domains (differ by less than one post window).
CDX_ARMS = {'L0': 'mdom=0.1.2.3.4.5.6.7', 'L1': 'mdom=0.2.3.4.5.6.7', 'L2a': 'mdom=0.3.4.5.6.7', 'L2b': 'mdom=0.1.2.3.4.7',
            'L2c': 'mdom=0.2.3.4.5.6', 'L3': 'mdom=0.3.4.6.7', 'L4': 'mdom=0.3.4.7', 'S112': 'mk=112', 'B0': 'mdom=0'}
CDX_BASE = 'gap=dense n=148'
def cdx(seed):
    pre = [f'name=cdx arm=idle pat=G1500 {CDX_BASE} data=urand', f'name=cdx arm=H100 pat=H100,G300 {CDX_BASE} data=urand']
    return pre + rounds([PAIR(f'name=cdx arm={a} {m} pat=G50,M1200,G300 {CDX_BASE}') for a, m in CDX_ARMS.items()], 3, seed)
def cds(seed):   # smoke: 1 round, urand only, short M phase
    return rounds([f'name=cds arm={a} {CDX_ARMS[a]} pat=G50,M200,G300 {CDX_BASE} data=urand' for a in ('L0', 'L2a', 'S112')], 1, seed)


# Ridge point: the power cap at the ridge point (results/ridge.md). The ridge_* sets run build/ridge/ridge
# (kernel/ridge/ridge.cu). Arms: naive (a simple MMA issue loop) and opt (the fast loop; the main arm). The other
# arms are the single parts of opt: K, L, C2 and their pairs. dur_s = run length, win_a..win_b = the measured part.
RIDGE_BASE = 'mode=cont dur_s=3.5 win_a=0.4 win_b=0.95 pre_idle_ms=300 n=148'
RIDGE_ARMS = ('naive', 'K', 'L', 'C2', 'KL', 'KC2', 'LC2', 'opt')
def ridge_smoke(seed):   # smoke: naive / opt; I = 768 accounting (must give P); anchors; noload
    it = [PAIR(f'name=ridge_smoke arm={a} I={I} {RIDGE_BASE}') for a in ('naive', 'opt') for I in (128, 256, 320, 512)]
    it += [f'name=ridge_smoke arm={a} I=768 {RIDGE_BASE} data=zero' for a in ('naive', 'opt')]
    it += [f'name=ridge_smoke arm=naive I={I} {RIDGE_BASE} data=zero' for I in (0, 'inf')]
    it += [f'name=ridge_smoke arm={a} I=256 noload=1 {RIDGE_BASE} data=zero' for a in ('naive', 'opt')]
    return rounds(it, 2, seed)
def ridge_arms(seed):   # main: all 8 arms, urand/zero pairs at I = 128-512, n = 148; anchors
    it = [PAIR(f'name=ridge_arms arm={a} I={I} {RIDGE_BASE}') for a in RIDGE_ARMS for I in (128, 192, 256, 320, 384, 512)]
    it += [PAIR(f'name=ridge_arms arm=naive I={I} {RIDGE_BASE}') for I in (0, 'inf')]
    return rounds(it, 2, seed)
def ridge_loop(seed):   # loop alone (noload, k = 1-8 MMAs per tile) for all arms; n = 96 SMs (no power cap) naive / opt
    nb = RIDGE_BASE.replace('dur_s=3.5', 'dur_s=2')
    it = [f'name=ridge_loop arm={a} I={64 * k} noload=1 {nb} data=zero' for a in RIDGE_ARMS for k in (1, 2, 3, 4, 5, 6, 8)]
    n96 = RIDGE_BASE.replace('n=148', 'n=96')
    it += [PAIR(f'name=ridge_loop arm={a} I={I} {n96}') for a in ('naive', 'opt') for I in (128, 192, 256, 320, 384)]
    it += [f'name=ridge_loop arm=naive I={I} {n96} data=zero' for I in (0, 'inf')]
    return rounds(it, 2, seed)
def ridge_high(seed):   # above the ridge: opt at I = 512-2048 and inf (urand/zero pairs), anchors I = 0, n = 148
    it = [PAIR(f'name=ridge_high arm=opt I={I} {RIDGE_BASE}') for I in (512, 640, 768, 1024, 1536, 2048)]
    it += [PAIR(f'name=ridge_high arm=naive I={I} {RIDGE_BASE}') for I in (0, 'inf')]
    return rounds(it, 2, seed)


SETS = {'p1': (p1, 10), 'p2': (p2, 20), 'p3': (p3, 30), 'l1': (l1, 40), 'l3': (l3, 50),
        'rul': (rul, 70), 'wa': (wa, 80), 'wb': (wb, 90), 'e1s': (e1s, 100), 'dom': (dom, 0), 'dom2': (dom2, 0),
        'domx': (domx, 0), 'cdx': (cdx, 260), 'cds': (cds, 270),
        'ridge_smoke': (ridge_smoke, 450), 'ridge_arms': (ridge_arms, 470), 'ridge_loop': (ridge_loop, 480),
        'ridge_high': (ridge_high, 490)}

if __name__ == '__main__':
    os.makedirs(D, exist_ok=True)
    for name, (fn, s0) in SETS.items():
        for r in range(8 if name.startswith(('dom', 'cd')) else 4):
            open(f'{D}/{name}_r{r}.txt', 'w').write('\n'.join(fn(s0 + r)) + '\n')
        print(f'{name:11s} {sum(1 for _ in open(f"{D}/{name}_r0.txt")):4d} launches per GPU')
