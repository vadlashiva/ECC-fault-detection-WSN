import numpy as np

def metrics(flags, lab, valid):
    y = lab[valid] > 0; p = flags[valid]
    tp = np.sum(p & y); fp = np.sum(p & ~y); fn = np.sum(~p & y); tn = np.sum(~p & ~y)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(P=prec, R=rec, F1=f1, FPR=fp / max(fp + tn, 1), n=int(valid.sum()))

def regime(lab, nb):
    """phi: fraction of a node's reporting neighbours that are energy-faulty at the same time."""
    e = (lab == 1).astype(float); rep = (lab >= 0).astype(float)
    num = e[:, nb].sum(2); den = rep[:, nb].sum(2)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)

def by_regime(flags, lab, valid, phi, edges=(0, 0.25, 0.5, 1.01)):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = valid & (phi >= lo) & (phi < hi)
        r = metrics(flags, lab, m); r['regime'] = f'[{lo:.2f},{min(hi,1):.2f}]'; out.append(r)
    return out

def attribution(attr_energy, flags, lab, valid):
    m = valid & flags & (lab > 0)
    if m.sum() == 0: return np.nan
    return np.mean(attr_energy[m] == (lab[m] == 1))
