"""NVML power-control fields of the first visible GPU (no load), and an instant-power sampler.
usage: nvml.py dump <out.json> | nvml.py sample <seconds> <out.csv>"""
import sys, json, time, pynvml as N
N.nvmlInit(); h = N.nvmlDeviceGetHandleByIndex(0)
def safe(f, *a):
    try: return f(*a)
    except Exception as e: return f'ERR {e}'
FI = {k: getattr(N, k) for k in dir(N) if k.startswith('NVML_FI_DEV_') and any(s in k for s in ('POWER', 'EDPP', 'SMOOTH', 'VIOLATION', 'CLOCK', 'ENERGY', 'PWR', 'PERF_POLICY'))}
def fields(names):
    out = {}
    for k in names:
        try:
            v = N.nvmlDeviceGetFieldValues(h, [FI[k]])[0]
            out[k] = None if v.nvmlReturn != 0 else (v.value.ullVal, v.valueType, v.timestamp)
        except Exception as e: out[k] = f'ERR {e}'
    return out
if sys.argv[1] == 'dump':
    d = {'bus': safe(lambda: N.nvmlDeviceGetPciInfo(h).busId.decode() if isinstance(N.nvmlDeviceGetPciInfo(h).busId, bytes) else N.nvmlDeviceGetPciInfo(h).busId),
         'pl_mW': safe(N.nvmlDeviceGetPowerManagementLimit, h), 'enforced_mW': safe(N.nvmlDeviceGetEnforcedPowerLimit, h),
         'constraints_mW': safe(N.nvmlDeviceGetPowerManagementLimitConstraints, h), 'default_mW': safe(N.nvmlDeviceGetPowerManagementDefaultLimit, h),
         'reasons_supported': safe(N.nvmlDeviceGetSupportedClocksEventReasons, h) if hasattr(N, 'nvmlDeviceGetSupportedClocksEventReasons') else None,
         'fields': fields(sorted(FI))}
    json.dump(d, open(sys.argv[2], 'w'), indent=1, default=str); print(json.dumps(d, default=str)[:3000])
else:
    T = float(sys.argv[2]); k = [x for x in ('NVML_FI_DEV_POWER_INSTANT', 'NVML_FI_DEV_POWER_AVERAGE') if x in FI]
    ids = [FI[x] for x in k]; f = open(sys.argv[3], 'w'); f.write('t_host,' + ','.join(k) + ',ts_instant,energy_mJ\n'); t_end = time.time() + T
    while time.time() < t_end:
        v = N.nvmlDeviceGetFieldValues(h, ids); e = N.nvmlDeviceGetTotalEnergyConsumption(h)
        f.write(f'{time.time():.6f},' + ','.join(str(x.value.uiVal if x.nvmlReturn == 0 else -1) for x in v) + f',{v[0].timestamp},{e}\n')
