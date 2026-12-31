"""Harvesting-WSN experiment grid: provisioning ratio x threshold spread x seed. One JSON per run."""
import sys, os, json, time; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from multiprocessing import Pool
from harvest_sim import clean_truth, assign_solar, simulate
from detectors import *
from evaluate import *
from online import ecc_online

OUT = 'results/sim'
TX = pd.read_pickle('data/sensorscope/stb10m_T.pkl'); SX = pd.read_pickle('data/sensorscope/stb10m_S.pkl')
Xt = clean_truth(TX); G, _ = assign_solar(Xt, SX)
GATES = np.round(np.arange(2.30, 2.61, 0.05), 2)


def make(rho, seed, thsd):
    obs, V, lab, par, kinds = simulate(Xt, G, rho0=rho, seed=seed, th_sd=thsd)
    T, N = obs.shape
    train = np.zeros(T, bool); train[:5 * 144] = True
    S = setup(obs, train, k=6, lo=-30, hi=35)
    valid = (lab >= 0) & ~np.isnan(obs); valid[:144] = False
    return obs, V, lab, S, train, valid


def run(cfg):
    rho, seed, thsd = cfg
    fn = f'{OUT}/r{rho}_s{seed}_t{thsd}.json'
    if os.path.exists(fn): return fn
    t0 = time.time()
    obs, V, lab, S, train, valid = make(rho, seed, thsd)
    phi = regime(lab, S['nb'])
    res, extra = {}, {}
    fl, ae, sc, tm, W = ecc(obs, V, S, train); res['ECC'] = fl
    extra['attr_acc'] = attribution(ae, fl, lab, valid)
    extra['trust_curve'] = {float(v): float(t) for v, t in zip(np.arange(2.1, 3.31, 0.05).round(2), tm.trust(np.arange(2.1, 3.31, 0.05)))}
    res['ECC-noPost'] = ecc(obs, V, S, train, use_post=False)[0]
    res['ECC-noFcst'] = ecc(obs, V, S, train, use_fcst=False)[0]
    res['ECC-shift'] = ecc(obs, V, S, train, per_node=True)[0]
    res['ECC-noTrust'] = run_consensus(obs, V, S, None, W, True)[0]
    res['RankW'] = rank_weighted(obs, V, S, W)
    res['FixedW'] = fixed_weighted(obs, V, S, W)
    res['VGate-nom'] = voltage_gate(obs, V, S, train, V_NOM)
    flo, aeo, _, _, _ = ecc_online(obs, V, S, train, block=144); res['ECC-online'] = flo
    extra['attr_acc_online'] = attribution(aeo, flo, lab, valid)
    extra['attr_table'] = attribution_table(ae, fl, lab, valid, V, 2.55)
    extra['attr_table_online'] = attribution_table(aeo, flo, lab, valid, V, 2.55)
    res['Range'] = range_check(obs, S)
    res['MedCons'] = median_consensus(obs, V, S)
    res['Vote'] = majority_vote(obs, V, S)
    res['Temporal'] = temporal_only(obs, V, S, train)
    res['IsoForest'] = iso_forest(obs, V, S, seed=seed)
    curve = {}
    best = None
    for g in GATES:
        f = voltage_gate(obs, V, S, train, g); m = metrics(f, lab, valid); curve[float(g)] = m
        if best is None or m['F1'] > best[1]['F1']: best = (g, m, f)
    res['VGate*'] = best[2]; extra['vgate_best'] = float(best[0]); extra['vgate_curve'] = curve
    # supervised RF upper bound: trained on another seed of the same configuration
    o2, V2, l2, S2, tr2, va2 = make(rho, seed + 100, thsd)
    W2, _ = fit_ar(o2, tr2, S2)
    F2 = features_for_rf(o2, V2, S2, W2); m2 = va2
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=1, random_state=0)
    idx = np.where(m2.ravel())[0]; rs = np.random.default_rng(0).choice(idx, min(len(idx), 150000), replace=False)
    rf.fit(F2.reshape(-1, F2.shape[-1])[rs], (l2.ravel()[rs] > 0))
    F = features_for_rf(obs, V, S, W)
    res['RF-sup'] = rf.predict(F.reshape(-1, F.shape[-1])).reshape(obs.shape).astype(bool)
    out = dict(rho=rho, seed=seed, thsd=thsd, secs=time.time() - t0, extra=extra,
               stats=dict(energy=float(np.mean(lab[valid] == 1)), intrinsic=float(np.mean(lab[valid] == 2)),
                          off=float(np.mean(lab == -1)), maj=float(np.nanmean(phi[valid] >= 0.5))),
               methods={k: dict(all=metrics(f, lab, valid), regimes=by_regime(f, lab, valid, phi)) for k, f in res.items()})
    json.dump(out, open(fn, 'w'), default=float, indent=1)
    return fn


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    cfgs = [(r, s, t) for t in (0.04, 0.10) for r in (0.8, 1.0, 1.3, 2.0) for s in (0, 1, 2, 3, 4)]
    with Pool(2) as p:
        for fn in p.imap_unordered(run, cfgs):
            print(fn, flush=True)
