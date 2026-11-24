"""Power thresholds by SM count n, and which limiter acts at each n.
Sets: wa/w1 (25 x [20 ms burst, 180 ms gap] after reset: measured burst power; 20 ms is below the sustained-limiter delay),
l1 + wa/w4 (one 500 ms burst after reset: plateau, sustained step, NVML 0x4).
Burst power = P_idle + (E_launch - P_idle * t_launch) / (25 x 20 ms). E_launch = NVML energy counter over the launch;
P_idle = counter power of an idle launch of the same length on the same GPU. No fitted value is used.
n = nA, the SMs that ran (the harness rounds a requested n up to whole clusters: 100 -> 104, 108 -> 112, 130-134 -> 136).
Rows with the same nA are pooled."""
import numpy as np
from lmdata import load, bygpu, wmed, heavy, burst_event, F, ratio, table, h2
from limits_single_burst import steps

def w1_power(W):
    pid = bygpu([r for r in W if r['name'] == 'w1idle'], lambda r: r['P_W_counter'])
    R = [r for r in W if r['name'] == 'w1']
    def pb(r): return pid[r['gpu']] + (r['P_W_counter'] - pid[r['gpu']]) * r['total_ms'] / (25 * 20.0) if r['gpu'] in pid else None
    def clk(x, y): return lambda r: float(np.median([wmed(r, r['ph_start_ms'][i] + x, r['ph_start_ms'][i] + y) for i in heavy(r)[1:]]))
    def speed(r): return sum(r['ph_batches'][i] for i in heavy(r)) / sum(r['ph_end_ms'][i] - r['ph_start_ms'][i] for i in heavy(r))
    out = {}
    for n in sorted({r['nA'] for r in R}):
        X = {d: [r for r in R if r['nA'] == n and r['data'] == d] for d in ('urand', 'zero')}
        out[n] = dict(pu=bygpu(X['urand'], pb), pz=bygpu(X['zero'], pb), dip=ratio(bygpu(X['urand'], clk(0, 0.3)), bygpu(X['zero'], clk(0, 0.3))), c0=bygpu(X['urand'], clk(0, 0.3)),
                      plat=ratio(bygpu(X['urand'], clk(2, 20)), bygpu(X['zero'], clk(2, 20))),
                      sp=ratio(bygpu(X['urand'], speed), bygpu(X['zero'], speed)),
                      f4=f"{sum(r['reasons'] != '0x0' for r in X['urand'])}/{len(X['urand'])}")
    return out, pid

def long_burst(rows):
    out = {}
    for n in sorted({r['nA'] for r in rows}):
        X = {d: [r for r in rows if r['nA'] == n and r['data'] == d] for d in ('urand', 'zero')}
        ev = {d: {id(r): burst_event(r) for r in X[d]} for d in X}
        g = lambda d, f: bygpu(X[d], lambda r: ev[d][id(r)][f])
        late = lambda d: bygpu(X[d], lambda r: wmed(r, r['ph_start_ms'][heavy(r)[0]] + 420, r['ph_start_ms'][heavy(r)[0]] + 480))
        st = bygpu(X['urand'], lambda r: steps(r, r['ph_start_ms'][heavy(r)[0]], r['ph_end_ms'][heavy(r)[0]])[0])
        out[n] = dict(plat=ratio(g('urand', 'plat'), g('zero', 'plat')), ton=st, late=ratio(late('urand'), late('zero')),
                      f4=g('urand', 'f4on'), ev=len(X['urand']))
    return out

if __name__ == '__main__':
    W = load('wa'); P, pid = w1_power(W); L = long_burst(load('l1') + [r for r in W if r['name'] == 'w4'])
    h2('Measured burst power per n, 20 ms bursts (fast limiter only)')
    print(f'P_idle per GPU (W): { {k: round(v, 1) for k, v in pid.items()} }\n')
    table(['n', 'burst W urand (counter)', 'burst W zero (counter)', 'clock 0-0.3 ms urand', 'start dip: 0-0.3 ms urand/zero',
           'plateau: 2-20 ms urand/zero', 'MMA speed urand/zero', 'urand rows with 0x4'],
          [[n, F(v['pu']), F(v['pz']), F(v['c0']), F(v['dip'], '%.3f'), F(v['plat'], '%.3f'), F(v['sp'], '%.3f'), v['f4']] for n, v in P.items()])
    h2('Which limiter acts at each n (one 500 ms burst after reset; burst power from the 20 ms bursts above)')
    table(['n', 'burst W urand (20 ms bursts)', 'fast plateau: 2-10 ms urand/zero', 'sustained: 1st step ms', 'sustained: 420-480 ms urand/zero', 'first 0x4 ms', 'events'],
          [[n, F(P[n]['pu']) if n in P else '-', F(v['plat'], '%.3f'), F(v['ton'], '%.1f'), F(v['late'], '%.3f'), F(v['f4']), v['ev']] for n, v in L.items()])
    print('\n1st step = first t >= 10 ms where the 2 ms-smoothed clock is >= 20 MHz below its 10-40 ms level for 10 ms (limits_single_burst.steps).')
