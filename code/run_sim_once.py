import sys, time; sys.path.insert(0, 'code')
import numpy as np, pandas as pd
from harvest_sim import clean_truth, assign_solar, simulate
from detectors import *
from evaluate import *
rho = float(sys.argv[1]); seed = int(sys.argv[2]); thsd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.04
TX = pd.read_pickle('data/sensorscope/stb10m_T.pkl'); SX = pd.read_pickle('data/sensorscope/stb10m_S.pkl')
Xt = clean_truth(TX); G, _ = assign_solar(Xt, SX)
obs, V, lab, par, kinds = simulate(Xt, G, rho0=rho, seed=seed, th_sd=thsd)
T, N = obs.shape
train = np.zeros(T, bool); train[:5 * 144] = True
S = setup(obs, train, k=6, lo=-30, hi=35)
valid = (lab >= 0) & ~np.isnan(obs); valid[:144] = False
phi = regime(lab, S['nb'])
res = {}
t0 = time.time()
fl, ae, sc, tm, W = ecc(obs, V, S, train); res['ECC'] = fl; print('ecc', round(time.time() - t0, 1), 's; pi_base', round(tm.pi_base, 3))
res['Range'] = range_check(obs, S)
res['MedCons'] = median_consensus(obs, V, S)
res['Vote'] = majority_vote(obs, V, S)
res['Temporal'] = temporal_only(obs, V, S, train)
res['IsoForest'] = iso_forest(obs, V, S)
res['ECC-noTrust'] = run_consensus(obs, V, S, None, W, True)[0]
res['ECC-noFcst'] = run_consensus(obs, V, S, tm.trust, None, True)[0]
best = None
for g in np.arange(2.25, 2.66, 0.05):
    f = voltage_gate(obs, V, S, train, g); m = metrics(f, lab, valid)
    if best is None or m['F1'] > best[1]['F1']: best = (g, m, f)
res[f'VGate*({best[0]:.2f}V)'] = best[2]
for k, f in res.items():
    m = metrics(f, lab, valid); rg = by_regime(f, lab, valid, phi)
    print(f"{k:18s} F1={m['F1']:.3f} P={m['P']:.3f} R={m['R']:.3f} FPR={m['FPR']:.3f} | " +
          ' '.join(f"{r['regime']}:R={r['R']:.2f},FPR={r['FPR']:.3f}" for r in rg))
print('ECC attribution acc', round(attribution(ae, fl, lab, valid), 3))
vv = np.linspace(2.1, 3.3, 13); print('trust(v):', dict(zip(vv.round(2), tm.trust(vv).round(2))))
