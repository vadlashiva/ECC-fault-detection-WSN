"""Robustness tests on the harvesting networks (sigma_theta = 0.04 V, rho in {0.8, 1.0, 1.3}, seeds 0-4):
  events : genuine regional temperature events (not faults) added to the ground truth -> false alarms on them
  stuck  : fault-model mismatch, energy-faulty readings freeze at their last value (no ratiometric bias)
  noise  : fault-model mismatch, energy-faulty readings carry heavy additive noise (no ratiometric bias)"""
import sys, os, json; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from multiprocessing import Pool
from harvest_sim import clean_truth, assign_solar, simulate
from detectors import *
from evaluate import *
from online import ecc_online
OUT = 'results/robust'
TX = pd.read_pickle('data/sensorscope/stb10m_T.pkl'); SX = pd.read_pickle('data/sensorscope/stb10m_S.pkl')
Xt = clean_truth(TX); G, _ = assign_solar(Xt, SX)
GATES = np.round(np.arange(2.30, 2.61, 0.05), 2)


def run(cfg):
    variant, rho, seed = cfg
    fn = f'{OUT}/{variant}_r{rho}_s{seed}.json'
    if os.path.exists(fn): return fn
    kw = dict(events=True) if variant == 'events' else dict(fault_mode=variant)
    obs, V, lab, par, kinds = simulate(Xt, G, rho0=rho, seed=seed, th_sd=0.04, **kw)
    T, N = obs.shape; train = np.zeros(T, bool); train[:720] = True
    S = setup(obs, train, k=6, lo=-30, hi=35)
    valid = (lab >= 0) & ~np.isnan(obs); valid[:144] = False
    res = {}
    fl, ae, sc, tm, W = ecc(obs, V, S, train); res['ECC'] = fl
    res['ECC-online'] = ecc_online(obs, V, S, train, block=144)[0]
    res['MedCons'] = median_consensus(obs, V, S); res['Vote'] = majority_vote(obs, V, S)
    res['Temporal'] = temporal_only(obs, V, S, train); res['IsoForest'] = iso_forest(obs, V, S, seed=seed)
    res['RankW'] = rank_weighted(obs, V, S, W); res['FixedW'] = fixed_weighted(obs, V, S, W)
    res['VGate-nom'] = voltage_gate(obs, V, S, train, V_NOM)
    best = None
    for g in GATES:
        f = voltage_gate(obs, V, S, train, g); m = metrics(f, lab, valid)
        if best is None or m['F1'] > best[1]['F1']: best = (g, m, f)
    res['VGate*'] = best[2]
    ev = par['event'] & valid & (lab == 0)
    out = dict(variant=variant, rho=rho, seed=seed, n_event_healthy=int(ev.sum()), energy=float(np.mean(lab[valid] == 1)),
               methods={k: dict(all=metrics(f, lab, valid), event_fpr=float(f[ev].mean()) if ev.any() else None,
                                nonevent_fpr=float(f[valid & (lab == 0) & ~par['event']].mean())) for k, f in res.items()})
    json.dump(out, open(fn, 'w'), default=float, indent=1)
    return fn


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    cfgs = [(v, r, s) for v in ('events', 'stuck', 'noise') for r in (0.8, 1.0, 1.3) for s in range(5)]
    with Pool(2) as p:
        for fn in p.imap_unordered(run, cfgs): print(fn, flush=True)
