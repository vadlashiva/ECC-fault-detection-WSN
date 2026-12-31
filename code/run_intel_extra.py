"""Intel Lab additions: simple energy-weighting baselines, cause-attribution confusion tables, and a variant in which
intrinsic faults are also injected during low-voltage periods (to test attribution when voltage alone would mislead)."""
import sys, os, json; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from detectors import *
from evaluate import metrics, regime, by_regime, attribution
from intel_labels import build_labels
from harvest_sim import inject_intrinsic
from online import ecc_online
R = 'results'
X = pd.read_pickle('data/intel/intel5m_X.pkl'); Vd = pd.read_pickle('data/intel/intel5m_V.pkl')
loc = pd.read_csv('data/intel/mote_locs.txt', sep=r'\s+', header=None, names=['m', 'x', 'y']).set_index('m')
P = loc.loc[X.columns].values
for seed in (0, 1):
    for variant in ('std', 'lowv'):
        x = X.values.copy(); v = Vd.values.copy()
        lab, ref, tau = build_labels(x, v, P)
        rng = np.random.default_rng(seed)
        allow = ((v >= 2.5) & (lab == 0)) if variant == 'std' else (lab == 0)
        inject_intrinsic(x, None, lab, rng, rate=0.03, bph=12, allow=allow)
        T, N = x.shape; train = np.zeros(T, bool); train[:10 * 288] = True
        S = setup(x, train, k=6, lo=0, hi=50)
        valid = (lab >= 0); valid[:288] = False
        inr = valid & (x >= 0) & (x <= 50); phi = regime(lab, S['nb'])
        fl, ae, sc, tm, W = ecc(x, v, S, train)
        flo, aeo, _, _, _ = ecc_online(x, v, S, train, block=288)
        tabs = dict(ECC=attribution_table(ae, fl, lab, valid, v, 2.5), ECC_online=attribution_table(aeo, flo, lab, valid, v, 2.5))
        if variant == 'std':
            d = json.load(open(f'{R}/intel_seed{seed}.json'))
            assert abs(metrics(fl, lab, valid)['F1'] - d['results']['ECC']['all']['F1']) < 1e-9, 'Intel ECC not reproduced'
            for k, f in dict(RankW=rank_weighted(x, v, S, W), FixedW=fixed_weighted(x, v, S, W),
                             **{'VGate-nom': voltage_gate(x, v, S, train, V_NOM)}).items():
                d['results'][k] = dict(all=metrics(f, lab, valid), regimes=by_regime(f, lab, valid, phi),
                                       inrange=dict(all=metrics(f, lab, inr), regimes=by_regime(f, lab, inr, phi)))
            d['attr_table'] = tabs
            json.dump(d, open(f'{R}/intel_seed{seed}.json', 'w'), default=float, indent=1)
        else:
            out = dict(seed=seed, n_intr_low=int(np.sum(valid & (lab == 2) & (v < 2.5))), attr_table=tabs,
                       F1=dict(ECC=metrics(fl, lab, valid)['F1'], ECC_online=metrics(flo, lab, valid)['F1']))
            json.dump(out, open(f'{R}/intel_lowv_seed{seed}.json', 'w'), default=float, indent=1)
        print(seed, variant, tabs, flush=True)
