import sys, time, json; sys.path.insert(0, 'code')
import numpy as np, pandas as pd
from detectors import *
from evaluate import *
from intel_labels import build_labels
from harvest_sim import inject_intrinsic
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
X = pd.read_pickle('data/intel/intel5m_X.pkl'); V = pd.read_pickle('data/intel/intel5m_V.pkl')
loc = pd.read_csv('data/intel/mote_locs.txt', sep=r'\s+', header=None, names=['m', 'x', 'y']).set_index('m')
P = loc.loc[X.columns].values
x = X.values.copy(); v = V.values.copy()
lab, ref, tau = build_labels(x, v, P)
rng = np.random.default_rng(seed)
allow = (v >= 2.5) & (lab == 0)
kinds = inject_intrinsic(x, None, lab, rng, rate=0.03, bph=12, allow=allow)
T, N = x.shape
train = np.zeros(T, bool); train[:10 * 288] = True
S = setup(x, train, k=6, lo=0, hi=50)
valid = (lab >= 0); valid[:288] = False
phi = regime(lab, S['nb'])
print('tau', round(tau, 2), 'valid', valid.sum(), 'energy', np.sum(valid & (lab == 1)), 'intrinsic', np.sum(valid & (lab == 2)),
      'ambiguous excluded', np.sum(lab == -2))
res = {}
fl, ae, sc, tm, W = ecc(x, v, S, train); res['ECC'] = fl
print('trust:', dict(zip(np.round(np.arange(2.2, 2.71, 0.05), 2), tm.trust(np.arange(2.2, 2.71, 0.05)).round(2))))
res['Range'] = range_check(x, S); res['MedCons'] = median_consensus(x, v, S); res['Vote'] = majority_vote(x, v, S)
res['Temporal'] = temporal_only(x, v, S, train); res['IsoForest'] = iso_forest(x, v, S)
res['ECC-noTrust'] = run_consensus(x, v, S, None, W, True)[0]
best = None; curve = {}
for g in np.round(np.arange(2.25, 2.56, 0.025), 3):
    f = voltage_gate(x, v, S, train, g); m = metrics(f, lab, valid); curve[float(g)] = m['F1']
    if best is None or m['F1'] > best[1]['F1']: best = (g, m, f)
res[f'VGate*({best[0]:.3f}V)'] = best[2]
out = {}
for k, f in res.items():
    m = metrics(f, lab, valid); rg = by_regime(f, lab, valid, phi); out[k] = dict(all=m, regimes=rg)
    print(f"{k:18s} F1={m['F1']:.3f} P={m['P']:.3f} R={m['R']:.3f} FPR={m['FPR']:.4f} | " +
          ' '.join(f"{r['regime']}:n={r['n']},R={r['R']:.2f},FPR={r['FPR']:.3f}" for r in rg))
print('ECC attribution', round(attribution(ae, fl, lab, valid), 3))
inr = valid & (x >= 0) & (x <= 50)
print('--- in-range readings only (range check cannot help) ---  energy', np.sum(inr & (lab == 1)), 'intrinsic', np.sum(inr & (lab == 2)))
for k, f in res.items():
    m = metrics(f, lab, inr); rg = by_regime(f, lab, inr, phi); out[k]['inrange'] = dict(all=m, regimes=rg)
    print(f"{k:18s} F1={m['F1']:.3f} P={m['P']:.3f} R={m['R']:.3f} FPR={m['FPR']:.4f} | " +
          ' '.join(f"{r['regime']}:n={r['n']},R={r['R']:.2f},FPR={r['FPR']:.3f}" for r in rg))
print('ECC attribution (in-range)', round(attribution(ae, fl, lab, inr), 3))
print('VGate curve', curve)
# ---- save results and figure data
vv = np.round(np.arange(2.10, 2.80, 0.025), 3)
emp = []
for lo in vv:
    mm = (v >= lo) & (v < lo + 0.025) & (lab >= 0) & (lab != 2)
    emp.append(float(np.mean(lab[mm] == 1)) if mm.sum() > 50 else None)
e_t = ((lab == 1).sum(1) / np.maximum((lab >= 0).sum(1), 1))
day = pd.Series(e_t, index=X.index).resample('6h').mean()
json.dump(dict(tau=tau, results=out, trust_v=vv.tolist(), pi=tm.pi(vv).tolist(), emp_fault=emp,
               attr=float(attribution(ae, fl, lab, valid)), attr_inrange=float(attribution(ae, fl, lab, inr)),
               frac_energy_faulty_6h={str(k): float(x_) for k, x_ in day.items()}, vgate_curve=curve,
               counts=dict(valid=int(valid.sum()), energy=int(np.sum(valid & (lab == 1))), intrinsic=int(np.sum(valid & (lab == 2))),
                           ambiguous=int(np.sum(lab == -2)), energy_inrange=int(np.sum(inr & (lab == 1))))),
          open(f'results/intel_seed{seed}.json', 'w'), default=float, indent=1)
