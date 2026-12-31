"""Empirical check of Proposition 1 (weighted-median breakdown) and Theorem 1 (Hoeffding bound) on the harvesting grid.
For every node-step we compute, over the k neighbours,
   weighted margin  M = sum_j tau_j (1 - 2 z_j)      (z_j = 1 if neighbour reading is faulty)
   uniform margin   M_u = sum_j (1 - 2 z_j)          (plain median)
and the bound  B = exp(-mu^2 / (2 sum tau_j^2))  with  mu = sum_j tau_j (1 - 2 pi_j),  pi_j, tau_j from the learned model.
The forecaster vote is ignored here (it only adds healthy weight), so the check is conservative."""
import sys, os, json, glob; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from harvest_sim import clean_truth, assign_solar, simulate
from detectors import setup, ecc, run_consensus
R = 'results'
TX = pd.read_pickle('data/sensorscope/stb10m_T.pkl'); SX = pd.read_pickle('data/sensorscope/stb10m_S.pkl')
Xt = clean_truth(TX); G, _ = assign_solar(Xt, SX)
agg = dict(n_maj=0, ok_w_maj=0, ok_u_maj=0, err_ok=[], err_fail=[], err_u_maj=[], err_w_maj=[])
B_all, F_all = [], []
for rho in (0.8, 1.0, 1.3, 2.0):
    for seed in range(5):
        for thsd in (0.04, 0.10):
            obs, V, lab, par, kinds = simulate(Xt, G, rho0=rho, seed=seed, th_sd=thsd)
            T, N = obs.shape; train = np.zeros(T, bool); train[:720] = True
            S = setup(obs, train, k=6, lo=-30, hi=35)
            fl, ae, sc, tm, W = ecc(obs, V, S, train)
            _, _, ref_w = run_consensus(obs, V, S, tm.trust, None, True)     # neighbours only, learned trust
            _, _, ref_u = run_consensus(obs, V, S, None, None, True)         # plain median
            nb = S['nb']; truth = Xt.values
            rep = (lab >= 0) & ~np.isnan(obs) & (obs >= -30) & (obs <= 35)   # in-range reporting neighbours vote
            z = (lab > 0).astype(float)
            tau = np.nan_to_num(tm.trust(V), nan=0.0); pi = np.nan_to_num(tm.pi(V), nan=1.0)
            R_ = rep[:, nb]; Z = z[:, nb]; TA = tau[:, nb] * R_; PI = pi[:, nb]
            Mw = np.sum(TA * (1 - 2 * Z), 2); Mu = np.sum(R_ * (1 - 2 * Z), 2)
            mu = np.sum(TA * (1 - 2 * PI), 2); s2 = np.sum(TA ** 2, 2)
            B = np.where(mu > 0, np.exp(-mu ** 2 / np.maximum(2 * s2, 1e-12)), 1.0)
            nrep = R_.sum(2); frac = np.where(nrep > 0, (Z * R_).sum(2) / np.maximum(nrep, 1), np.nan)
            ok = (nrep >= 3) & (lab >= 0) & ~np.isnan(truth)
            ok[:144] = False
            maj = ok & (frac > 0.5)
            agg['n_maj'] += int(maj.sum()); agg['ok_w_maj'] += int((maj & (Mw > 0)).sum()); agg['ok_u_maj'] += int((maj & (Mu > 0)).sum())
            ew = np.abs(ref_w - truth); eu = np.abs(ref_u - truth)
            agg['err_w_maj'] += list(ew[maj & ~np.isnan(ew)]); agg['err_u_maj'] += list(eu[maj & ~np.isnan(eu)])
            agg['err_ok'] += list(ew[ok & (Mw > 0) & ~np.isnan(ew)]); agg['err_fail'] += list(ew[ok & (Mw <= 0) & ~np.isnan(ew)])
            B_all += list(B[ok]); F_all += list((Mw[ok] <= 0).astype(float))
            print(rho, seed, thsd, 'maj steps', int(maj.sum()), flush=True)
B_all = np.array(B_all); F_all = np.array(F_all)
edges = [0, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.4, 0.7, 0.999, 1.01]
cal = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (B_all >= lo) & (B_all < hi)
    if m.sum(): cal.append(dict(lo=lo, hi=min(hi, 1.0), n=int(m.sum()), mean_bound=float(B_all[m].mean()), emp_fail=float(F_all[m].mean())))
out = dict(n_maj=agg['n_maj'], frac_w_ok_maj=agg['ok_w_maj'] / max(agg['n_maj'], 1), frac_u_ok_maj=agg['ok_u_maj'] / max(agg['n_maj'], 1),
           med_err_w_maj=float(np.median(agg['err_w_maj'])), med_err_u_maj=float(np.median(agg['err_u_maj'])),
           p90_err_w_maj=float(np.percentile(agg['err_w_maj'], 90)), p90_err_u_maj=float(np.percentile(agg['err_u_maj'], 90)),
           med_err_ok=float(np.median(agg['err_ok'])), med_err_fail=float(np.median(agg['err_fail'])),
           bound_violations=int(sum(c['emp_fail'] > c['hi'] + 1e-9 for c in cal)), calibration=cal,
           overall_fail=float(F_all.mean()), overall_bound=float(B_all.mean()))
json.dump(out, open(f'{R}/theory_check.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'calibration'}, indent=1))
for c in cal: print(c)
