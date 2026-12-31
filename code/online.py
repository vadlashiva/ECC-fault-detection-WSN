"""Online (causal, streaming) Energy-Conditioned Consensus.

The batch ECC fits the energy-trust model on the residuals of the whole record and then re-runs the detector.
Online ECC never looks ahead: data arrive in blocks (e.g. one day); each block is processed with the trust
model learned from the past blocks only, and its residuals then update the model by one online-EM step:

  * sufficient statistics of the emission mixture are accumulated with exponential forgetting (factor lam);
  * the voltage-dependent prior pi(v) is re-fitted by isotonic regression on decayed per-voltage-bin
    responsibility sums (pool-adjacent-violators on ~100 bins, so the update is cheap);
  * per-node voltage shifts are chosen from decayed per-node log-likelihoods on a grid.

Before any data has been seen, the physics prior (voltage rank) is used, exactly as in the first pass of
batch ECC. The AR forecaster is trained once on the initial window, as in batch ECC.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from detectors import (wmedian, fit_ar, run_consensus, rank_trust, clip_res, L_AR, S_CAP)


class OnlineTrust:
    def __init__(self, vmin, vmax, nbins=120, lam=0.9, grid=np.arange(-0.20, 0.201, 0.01), n_inner=3, min_n=2000, per_node=False):
        self.per_node = per_node
        self.edges = np.linspace(vmin, vmax, nbins + 1); self.vc = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.lam, self.grid, self.n_inner, self.min_n = lam, grid, n_inner, min_n
        self.R = np.zeros(nbins); self.C = np.zeros(nbins)                  # decayed sum of r, count per bin
        self.st = None                                                      # decayed emission statistics
        self.s0, self.mb, self.sb, self.sg, self.w = 1.0, 2.0, 1.0, 8.0, 0.5
        self.pg = np.full(nbins, 0.1); self.pi_base = 0.1
        self.LL = None; self.delta = None; self.ready = False; self.n_seen = 0

    @staticmethod
    def _n(e, mu, sd):
        return np.exp(-0.5 * ((e - mu) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)

    def _lik(self, e):
        oor = e >= S_CAP; ee = np.where(oor, 0.0, e)
        f0 = self._n(ee, 0.0, self.s0)
        f1 = self.w * self._n(ee, self.mb, self.sb) + (1 - self.w) * self._n(ee, 0.0, self.sg)
        return np.where(oor, 0.0, f0), np.where(oor, 1.0, f1)

    def _pi_raw(self, v):
        return np.interp(v, self.vc, self.pg)

    def pi(self, v):
        v = np.asarray(v, float)
        if self.delta is not None and v.ndim >= 1 and v.shape[-1] == len(self.delta):
            v = v - self.delta
        out = np.full(v.shape, np.nan); m = ~np.isnan(v)
        if m.any(): out[m] = self._pi_raw(v[m])
        return out

    def trust(self, v):
        if not self.ready: return rank_trust(v)
        return np.clip((1 - self.pi(v)) / (1 - self.pi_base), 0, 1)

    def posterior(self, s, v):
        p = self.pi(v); s = clip_res(np.nan_to_num(s, nan=0.0)); f0, f1 = self._lik(s)
        return np.where(np.isnan(p), 0.0, p * f1 / (p * f1 + (1 - p) * f0 + 1e-300))

    def energy_share(self, v):
        if not self.ready: return np.zeros_like(np.asarray(v, float))
        p = self.pi(v)
        return np.clip((p - self.pi_base) / np.maximum(p, 1e-9), 0, 1)

    def update(self, S, V):
        """S, V: (B, N) block of signed residuals and voltages."""
        B, N = S.shape; S = clip_res(S)
        if self.LL is None: self.LL = np.zeros((N, len(self.grid))); self.delta = np.zeros(N)
        m = ~np.isnan(S) & ~np.isnan(V)
        if not m.any(): return self
        node = np.broadcast_to(np.arange(N), S.shape)[m]
        s, v = S[m], V[m]; vs = v - self.delta[node]
        b = np.clip(np.digitize(vs, self.edges) - 1, 0, len(self.vc) - 1)
        inr = s < S_CAP
        st_old, R_old, C_old = self.st, self.R * self.lam, self.C * self.lam
        for _ in range(self.n_inner):
            p = self._pi_raw(vs); f0, f1 = self._lik(s)
            r = p * f1 / (p * f1 + (1 - p) * f0 + 1e-300)
            ei, ri = s[inr], r[inr]
            gb = self.w * self._n(ei, self.mb, self.sb); gg = (1 - self.w) * self._n(ei, 0.0, self.sg)
            q = gb / (gb + gg + 1e-300); rb, rg = ri * q, ri * (1 - q)
            blk = np.array([np.sum(1 - ri), np.sum((1 - ri) * ei ** 2), rb.sum(), np.sum(rb * ei), np.sum(rb * ei ** 2),
                            rg.sum(), np.sum(rg * ei ** 2), ri.sum()])
            st = blk if st_old is None else self.lam * st_old + blk
            self.s0 = max(np.sqrt(st[1] / max(st[0], 1e-9)), 0.2)
            self.w = np.clip(st[2] / max(st[7], 1e-9), 0.05, 0.95)
            self.mb = st[3] / max(st[2], 1e-9)
            self.sb = max(np.sqrt(max(st[4] / max(st[2], 1e-9) - self.mb ** 2, 0.0)), 0.5 * self.s0)
            self.sg = max(np.sqrt(st[6] / max(st[5], 1e-9)), 2 * self.s0)
            self.R = R_old + np.bincount(b, r, len(self.vc)); self.C = C_old + np.bincount(b, None, len(self.vc))
            ok = self.C > 1e-6
            if ok.sum() >= 2:
                iso = IsotonicRegression(increasing=False, y_min=1e-3, y_max=1 - 1e-3, out_of_bounds='clip')
                iso.fit(self.vc[ok], self.R[ok] / self.C[ok], sample_weight=self.C[ok])
                self.pg = iso.predict(self.vc)
        self.st = st
        self.n_seen += int(m.sum())
        # pi_0: fault floor at well-charged states (count-weighted median of pi over bins above the median voltage)
        cw = np.cumsum(self.C); hi = cw >= 0.5 * cw[-1]
        self.pi_base = float(np.median(self.pg[hi & (self.C > 0)])) if np.any(hi & (self.C > 0)) else float(self.pg[-1])
        if not self.per_node:
            self.ready = self.n_seen >= self.min_n
            return self
        # optional per-node shifts from decayed log-likelihoods
        f0, f1 = self._lik(s)
        self.LL *= self.lam
        for gi, g in enumerate(self.grid):
            p = self._pi_raw(v - g)
            self.LL[:, gi] += np.bincount(node, np.log(p * f1 + (1 - p) * f0 + 1e-300), N)
        cnt = np.bincount(node, None, N)
        best = self.grid[np.argmax(self.LL, axis=1)]
        self.delta = np.where(cnt > 0, best, self.delta)
        self.ready = self.n_seen >= self.min_n
        return self


def ecc_online(X, V, S, train, block=144, kappa=4.0, lam=0.9, alpha=0.6, gamma=0.97, use_post=True):
    """Causal ECC. Same detector as batch ECC; trust (and decision prior) for block b come from blocks < b."""
    T, N = X.shape
    f0, _, _ = run_consensus(X, V, S, None, None, True, kappa)
    W, _ = fit_ar(X, train, S, ok=~f0)
    nb, b, sig, lo, hi = S['nb'], S['b'], S['sig'], S['lo'], S['hi']
    vv = V[~np.isnan(V)]
    tm = OnlineTrust(np.percentile(vv, 0.1) - 0.25, np.percentile(vv, 99.9) + 0.25, lam=lam)
    flags = np.zeros((T, N), bool); score = np.full((T, N), np.nan); attr = np.zeros((T, N), bool)
    first = np.where(~np.isnan(X[:L_AR]), X[:L_AR], np.nanmedian(X[:200], 0)).copy()
    buf = first[::-1].T.copy(); since = np.zeros(N)
    trust_hist = []
    for t0 in range(0, T, block):
        t1 = min(T, t0 + block)
        for t in range(t0, t1):
            x = X[t]; v = V[t]
            obs = ~np.isnan(x); inr = obs & (x >= lo) & (x <= hi)
            xn = np.where(inr, x, np.nan); cand = xn[nb] + b
            tw = np.nan_to_num(tm.trust(v), nan=0.0); wc = tw[nb]
            fc = np.einsum('nl,nl->n', buf, W[:, :L_AR]) + W[:, L_AR]
            wf = alpha * gamma ** since
            cand = np.concatenate([cand, fc[:, None]], 1); wc = np.concatenate([wc, wf[:, None]], 1)
            m = wmedian(cand, wc)
            s = np.abs(x - m) / sig
            f = (obs & ~inr) | (inr & (s > kappa))
            sc = np.where(inr, (x - m) / sig, np.where(obs, S_CAP, np.nan))
            if use_post and tm.ready:
                risk = tm.energy_share(v) > 0.5
                f = f | (risk & (tm.posterior(sc, v) > 0.5) & obs)
            flags[t] = f; score[t] = sc
            attr[t] = f & (tm.energy_share(v) > 0.5)
            good = inr & ~f
            newv = np.where(good, x, np.where(np.isnan(fc), buf[:, 0], fc))
            buf = np.concatenate([newv[:, None], buf[:, :-1]], 1)
            since = np.where(good, 0, since + 1)
        tm.update(score[t0:t1], V[t0:t1])
        if tm.ready: trust_hist.append((t1, tm.vc.copy(), tm.pg.copy(), tm.pi_base))
    return flags, attr, score, tm, trust_hist
