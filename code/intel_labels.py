"""Ground-truth construction for Intel Lab (no native labels).
Energy-induced fault (1): V < 2.45 V and (out of range [0,50] or |x - healthy reference| > tau),
   where the healthy reference is the median of nodes within 10 m whose voltage is >= 2.45 V (>=3 needed)
   and tau is the 99.5th percentile of healthy-voltage deviations.
Healthy (0): reference available, |x - ref| <= tau, and no injected fault.
Ambiguous (-2): no reference available and in range, or V >= 2.45 V with |x-ref| > tau (natural faults).
Intrinsic (2): injected faults (bias, drift, stuck, spike, noise) placed in healthy-voltage periods.
NOTE: the 2.45 V oracle threshold is used only for labelling; detectors never see it."""
import numpy as np, pandas as pd

def healthy_ref(x, v, P, vth=2.45, radius=10.0, lo=0, hi=50):
    N = x.shape[1]
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    healthy = (v >= vth) & (x > lo + 5) & (x < hi - 10)
    ref = np.full_like(x, np.nan)
    for i in range(N):
        nbi = np.where((D[i] < radius) & (np.arange(N) != i))[0]
        xn = np.where(healthy[:, nbi], x[:, nbi], np.nan)
        cnt = np.sum(~np.isnan(xn), 1)
        with np.errstate(all='ignore'):
            r = np.nanmedian(xn, 1)
        r[cnt < 3] = np.nan; ref[:, i] = r
    return ref

def build_labels(x, v, P, vth=2.45, lo=0, hi=50):
    ref = healthy_ref(x, v, P, vth, lo=lo, hi=hi)
    dev = x - ref
    hd = np.abs(dev[(v >= vth) & ~np.isnan(dev)])
    tau = float(np.percentile(hd, 99.5))
    obs = ~np.isnan(x)
    oor = obs & ((x < lo) | (x > hi))
    lab = np.full(x.shape, -2, np.int8)
    lab[~obs] = -1
    has = obs & ~np.isnan(ref)
    lab[has & (np.abs(dev) <= tau)] = 0
    lab[obs & (v < vth) & (oor | (has & (np.abs(dev) > tau)))] = 1
    return lab, ref, tau
