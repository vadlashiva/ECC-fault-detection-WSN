"""Add causal (online) ECC to the existing result files: harvesting grid and Intel Lab.
Usage: python3 code/run_online.py   (after run_sim_grid.py and run_intel.py)"""
import sys, os, json, glob; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from harvest_sim import clean_truth, assign_solar, simulate, inject_intrinsic
from detectors import setup
from evaluate import metrics, regime, by_regime, attribution
from online import ecc_online
R = 'results'

TX = pd.read_pickle('data/sensorscope/stb10m_T.pkl'); SX = pd.read_pickle('data/sensorscope/stb10m_S.pkl')
Xt = clean_truth(TX); G, _ = assign_solar(Xt, SX)
for fn in sorted(glob.glob(f'{R}/sim/*.json')):
    d = json.load(open(fn))
    obs, V, lab, par, kinds = simulate(Xt, G, rho0=d['rho'], seed=d['seed'], th_sd=d['thsd'])
    T, N = obs.shape
    train = np.zeros(T, bool); train[:5 * 144] = True
    S = setup(obs, train, k=6, lo=-30, hi=35)
    valid = (lab >= 0) & ~np.isnan(obs); valid[:144] = False
    phi = regime(lab, S['nb'])
    fl, ae, sc, tm, _ = ecc_online(obs, V, S, train, block=144)
    d['methods']['ECC-online'] = dict(all=metrics(fl, lab, valid), regimes=by_regime(fl, lab, valid, phi))
    d['extra']['attr_acc_online'] = attribution(ae, fl, lab, valid)
    json.dump(d, open(fn, 'w'), default=float, indent=1)
    print(os.path.basename(fn), round(d['methods']['ECC-online']['all']['F1'], 3), round(d['methods']['ECC']['all']['F1'], 3), flush=True)

from intel_labels import build_labels
X = pd.read_pickle('data/intel/intel5m_X.pkl'); Vd = pd.read_pickle('data/intel/intel5m_V.pkl')
loc = pd.read_csv('data/intel/mote_locs.txt', sep=r'\s+', header=None, names=['m', 'x', 'y']).set_index('m')
P = loc.loc[X.columns].values
for seed in (0, 1):
    fn = f'{R}/intel_seed{seed}.json'
    if not os.path.exists(fn): continue
    x = X.values.copy(); v = Vd.values.copy()
    lab, ref, tau = build_labels(x, v, P)
    rng = np.random.default_rng(seed)
    allow = (v >= 2.5) & (lab == 0)
    inject_intrinsic(x, None, lab, rng, rate=0.03, bph=12, allow=allow)
    T, N = x.shape
    train = np.zeros(T, bool); train[:10 * 288] = True
    S = setup(x, train, k=6, lo=0, hi=50)
    valid = (lab >= 0); valid[:288] = False
    phi = regime(lab, S['nb'])
    inr = valid & (x >= 0) & (x <= 50)
    fl, ae, sc, tm, hist = ecc_online(x, v, S, train, block=288)
    d = json.load(open(fn))
    d['results']['ECC-online'] = dict(all=metrics(fl, lab, valid), regimes=by_regime(fl, lab, valid, phi),
                                      inrange=dict(all=metrics(fl, lab, inr), regimes=by_regime(fl, lab, inr, phi)))
    d['attr_online'] = float(attribution(ae, fl, lab, valid))
    vv = np.array(d['trust_v']); d['pi_online'] = tm.pi(vv).tolist() if tm.delta is None else np.interp(vv, tm.vc, tm.pg).tolist()
    d['pi_base_online'] = tm.pi_base
    json.dump(d, open(fn, 'w'), default=float, indent=1)
    print('intel', seed, 'online', round(d['results']['ECC-online']['all']['F1'], 3), 'batch', round(d['results']['ECC']['all']['F1'], 3),
          'attr', round(d['attr_online'], 3), 'vs', round(d['attr'], 3), flush=True)
