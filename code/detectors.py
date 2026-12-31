"""Fault detectors for WSNs under energy common-cause faults.

Proposed: ECC (Energy-Conditioned Consensus)
  1. learned temporal forecaster (ridge AR on the node's own clean history, closed loop)
  2. unsupervised energy-trust model: EM over a two-component mixture of inconsistency scores
     whose mixing weight is a logistic function of the node's supply-voltage state
  3. trust-weighted median consensus over offset-calibrated neighbours plus the forecast
Baselines: range check, median consensus, majority vote (DFD), temporal-only, Isolation Forest,
oracle-tuned hard voltage gate, supervised random forest.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import IsolationForest, RandomForestClassifier

L_AR = 6
E_CLIP = 30.0  # in-range residuals are clipped here in the mixture, so both densities cannot underflow to zero
S_CAP = 50.0   # inconsistency score assigned to out-of-range readings (evidence for the trust EM)


# ---------------------------------------------------------------- setup
def setup(X, train, k=6, lo=-30, hi=60):
    """Neighbour sets (top-k by correlation in training window), pairwise offsets, robust scales."""
    T, N = X.shape
    Xtr = X[train].copy()
    Xtr[(Xtr < lo) | (Xtr > hi)] = np.nan
    # pairwise correlation with NaNs
    C = np.full((N, N), -np.inf)
    for i in range(N):
        for j in range(N):
            if i == j: continue
            m = ~np.isnan(Xtr[:, i]) & ~np.isnan(Xtr[:, j])
            if m.sum() > 50:
                C[i, j] = np.corrcoef(Xtr[m, i], Xtr[m, j])[0, 1]
    nb = np.argsort(-C, axis=1)[:, :k]
    b = np.zeros((N, k))
    for i in range(N):
        for a, j in enumerate(nb[i]):
            d = Xtr[:, i] - Xtr[:, j]
            b[i, a] = np.nanmedian(d) if np.any(~np.isnan(d)) else 0.0
    cand = X[:, nb] + b[None]                      # T x N x k
    med = np.nanmedian(np.where(train[:, None, None], cand, np.nan), axis=2)
    r = Xtr - med[train]
    sig = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r, 0)), 0)
    sig = np.maximum(np.nan_to_num(sig, nan=1.0), 0.3)
    # extended neighbourhood for ECC: up to k_ext most correlated nodes, correlation-weighted
    k_ext = min(N - 1, 15)
    nbx = np.argsort(-C, axis=1)[:, :k_ext]
    bx = np.zeros((N, k_ext)); rx = np.zeros((N, k_ext))
    for i in range(N):
        for a, j in enumerate(nbx[i]):
            dd = Xtr[:, i] - Xtr[:, j]
            bx[i, a] = np.nanmedian(dd) if np.any(~np.isnan(dd)) else 0.0
            rx[i, a] = max(C[i, j], 0.0) ** 8 if np.isfinite(C[i, j]) else 0.0
    return dict(nb=nb, b=b, sig=sig, lo=lo, hi=hi, k=k, nbx=nbx, bx=bx, rx=rx)


def fit_ar(X, train, S, ok=None):
    """Per-node ridge AR(L) forecaster trained on training-window readings judged clean."""
    T, N = X.shape
    W = np.zeros((N, L_AR + 1)); res_sd = np.ones(N)
    for i in range(N):
        x = X[:, i]
        rows, ys = [], []
        for t in np.where(train)[0]:
            if t < L_AR: continue
            seg = x[t - L_AR:t + 1]
            if np.any(np.isnan(seg)) or (ok is not None and not ok[t - L_AR:t + 1, i].all()): continue
            if np.any(seg < S['lo']) or np.any(seg > S['hi']): continue
            rows.append(np.r_[seg[:-1][::-1], 1.0]); ys.append(seg[-1])
        if len(rows) < 30:
            W[i, 0] = 1.0; continue
        A = np.array(rows); y = np.array(ys)
        lam = 1e-2 * np.eye(L_AR + 1); lam[-1, -1] = 0
        w = np.linalg.solve(A.T @ A + lam * len(y), A.T @ y)
        W[i] = w
        res_sd[i] = max(np.std(y - A @ w), 0.1)
    return W, res_sd


# ---------------------------------------------------------------- weighted median
def wmedian(vals, w):
    """Row-wise weighted median. vals, w: (N, m); NaN vals get weight 0. Returns NaN where total weight is 0."""
    w = np.where(np.isnan(vals), 0.0, w)
    v = np.where(np.isnan(vals), np.inf, vals)
    o = np.argsort(v, axis=1)
    vs = np.take_along_axis(v, o, 1); ws = np.take_along_axis(w, o, 1)
    cw = np.cumsum(ws, 1); tot = cw[:, -1:]
    idx = np.argmax(cw >= 0.5 * tot, axis=1)
    out = vs[np.arange(len(vals)), idx]
    out[tot[:, 0] <= 1e-9] = np.nan
    return out


# ---------------------------------------------------------------- sequential consensus engine
def run_consensus(X, V, S, trust=None, W=None, use_nb=True, kappa=4.0, alpha=0.6, gamma=0.97,
                  gate=None, ext=False):
    """Sequential detector. trust: callable v->[0,1] or None (uniform). W: AR weights or None (no forecast).
    gate: voltage threshold for hard gating (neighbours below are ignored, node below is flagged)."""
    T, N = X.shape
    nb, b, sig, lo, hi = S['nb'], S['b'], S['sig'], S['lo'], S['hi']
    rw = None
    if ext:
        nb, b, rw = S['nbx'], S['bx'], S['rx']
    flags = np.zeros((T, N), bool); score = np.full((T, N), np.nan); ref = np.full((T, N), np.nan)
    buf = None; since = np.zeros(N)
    if W is not None:
        first = np.where(~np.isnan(X[:L_AR]), X[:L_AR], np.nanmedian(X[:200], 0)).copy()
        buf = first[::-1].T.copy()                  # N x L (most recent first)
    for t in range(T):
        x = X[t]; v = V[t]
        obs = ~np.isnan(x)
        inr = obs & (x >= lo) & (x <= hi)
        cand = np.full((N, 0), np.nan); wc = np.full((N, 0), 0.0)
        if use_nb:
            xn = np.where(inr, x, np.nan)
            cand = xn[nb] + b
            if trust is not None:
                tw = trust(v)
                tw = np.where(np.isnan(tw), 0.0, tw)
                wc = tw[nb]
            else:
                wc = np.ones_like(cand)
            if gate is not None:
                wc = wc * (v[nb] >= gate)
            if rw is not None:
                wc = wc * rw
        if W is not None:
            fc = np.einsum('nl,nl->n', buf, W[:, :L_AR]) + W[:, L_AR]
            wf = alpha * gamma ** since
            cand = np.concatenate([cand, fc[:, None]], 1); wc = np.concatenate([wc, wf[:, None]], 1)
        m = wmedian(cand, wc)
        s = np.abs(x - m) / sig
        f = (obs & ~inr) | (inr & (s > kappa))
        if gate is not None:
            f = f | (obs & (v < gate))
        flags[t] = f; score[t] = np.where(inr, (x - m) / sig, np.where(obs, S_CAP, np.nan)); ref[t] = m   # signed
        if W is not None:
            good = inr & ~f
            newv = np.where(good, x, np.where(np.isnan(fc), buf[:, 0], fc))
            buf = np.concatenate([newv[:, None], buf[:, :-1]], 1)
            since = np.where(good, 0, since + 1)
    return flags, score, ref


def clip_res(s):
    """Clip in-range residuals to +-E_CLIP; out-of-range markers (S_CAP) are kept."""
    return np.where(s >= S_CAP, s, np.clip(s, -E_CLIP, E_CLIP))


# ---------------------------------------------------------------- energy-trust EM
class EnergyTrust:
    """Unsupervised energy-trust model.
    pi(v) = P(reading is faulty | supply voltage v), constrained non-increasing in v (isotonic M-step).
    Emissions of the normalised inconsistency score s of in-range readings:
        s | healthy ~ half-normal(s0),   s | faulty ~ half-normal(s1), s1 > s0
    Out-of-range readings (s = S_CAP) are certain faults (responsibility 1) and inform pi(v) directly.
    Fitted by EM; per-node voltage shifts capture component-threshold variation."""

    def __init__(self, n_iter=30, max_rows=150000, seed=0):
        self.n_iter, self.max_rows, self.seed = n_iter, max_rows, seed
        self.delta = None

    @staticmethod
    def _n(e, mu, sd):
        return np.exp(-0.5 * ((e - mu) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)

    def _lik(self, e):
        """e: signed normalised residual (S_CAP marks out-of-range readings)."""
        oor = e >= S_CAP
        ee = np.where(oor, 0.0, e)
        f0 = self._n(ee, 0.0, self.s0)
        f1 = self.w * self._n(ee, self.mb, self.sb) + (1 - self.w) * self._n(ee, 0.0, self.sg)
        return np.where(oor, 0.0, f0), np.where(oor, 1.0, f1)

    def fit(self, s, v):
        """s: signed residuals. Fault emission = coherent-bias Gaussian N(mb, sb) + gross Gaussian N(0, sg)."""
        rng = np.random.default_rng(self.seed); s = clip_res(s)
        m = ~np.isnan(s) & ~np.isnan(v)
        s, v = s[m], v[m]
        if len(s) > self.max_rows:
            idx = rng.choice(len(s), self.max_rows, replace=False); s, v = s[idx], v[idx]
        inr = s < S_CAP
        pi = np.full(len(s), 0.1)
        self.s0, self.mb, self.sb, self.sg, self.w = 1.0, 2.0, 1.0, 8.0, 0.5
        iso = IsotonicRegression(increasing=False, y_min=1e-3, y_max=1 - 1e-3, out_of_bounds='clip')
        for _ in range(self.n_iter):
            f0, f1 = self._lik(s)
            r = pi * f1 / (pi * f1 + (1 - pi) * f0 + 1e-300)
            ei, ri = s[inr], r[inr]
            # split fault responsibility between bias and gross sub-components
            gb = self.w * self._n(ei, self.mb, self.sb); gg = (1 - self.w) * self._n(ei, 0.0, self.sg)
            q = gb / (gb + gg + 1e-300)
            rb, rg = ri * q, ri * (1 - q)
            self.s0 = max(np.sqrt(np.sum((1 - ri) * ei ** 2) / np.sum(1 - ri)), 0.2)
            self.w = np.clip(rb.sum() / max(ri.sum(), 1e-9), 0.05, 0.95)
            self.mb = np.sum(rb * ei) / max(rb.sum(), 1e-9)
            self.sb = max(np.sqrt(np.sum(rb * (ei - self.mb) ** 2) / max(rb.sum(), 1e-9)), 0.5 * self.s0)
            self.sg = max(np.sqrt(np.sum(rg * ei ** 2) / max(rg.sum(), 1e-9)), 2 * self.s0)
            pi = iso.fit(v, r).predict(v)          # M-step: monotone (non-increasing) prior in voltage
        self.vg = np.linspace(np.nanmin(v), np.nanmax(v), 400)
        self.pg = iso.predict(self.vg)
        hi_v = v >= np.median(v)
        self.pi_base = float(np.median(pi[hi_v]))
        return self

    def pi(self, v):
        v = np.asarray(v, float)
        if self.delta is not None and v.ndim >= 1 and v.shape[-1] == len(self.delta):
            v = v - self.delta
        out = np.full(v.shape, np.nan); m = ~np.isnan(v)
        if m.any():
            out[m] = np.interp(v[m], self.vg, self.pg)
        return out

    def fit_node_shifts(self, s, v, grid=np.arange(-0.20, 0.201, 0.01)):
        """Per-node voltage shift delta_i (component-threshold variation) by maximum mixture likelihood."""
        self.delta = None; s = clip_res(s)
        N = v.shape[1]; d = np.zeros(N)
        for i in range(N):
            m = ~np.isnan(s[:, i]) & ~np.isnan(v[:, i])
            si, vi = s[m, i], v[m, i]
            if len(si) < 100: continue
            f0, f1 = self._lik(si)
            best, bl = 0.0, -np.inf
            for g in grid:
                p = self.pi(vi - g)
                ll = np.sum(np.log(p * f1 + (1 - p) * f0 + 1e-300))
                if ll > bl + 1e-9: best, bl = g, ll
            d[i] = best
        self.delta = d
        return self

    def trust(self, v):
        p = self.pi(v)
        return np.clip((1 - p) / (1 - self.pi_base), 0, 1)

    def posterior(self, s, v):
        p = self.pi(v); s = clip_res(np.nan_to_num(s, nan=0.0))
        f0, f1 = self._lik(s)
        return np.where(np.isnan(p), 0.0, p * f1 / (p * f1 + (1 - p) * f0 + 1e-300))

    def energy_share(self, v):
        p = self.pi(v)
        return np.clip((p - self.pi_base) / np.maximum(p, 1e-9), 0, 1)


def rank_trust(v):
    """Physics prior: energy-induced faults only become more likely as supply voltage falls, so before any
    learning a node is trusted in proportion to its voltage rank among the nodes reporting at that instant."""
    out = np.zeros_like(v); m = ~np.isnan(v)
    if m.sum() > 1:
        r = np.argsort(np.argsort(v[m]))
        out[m] = (r / (m.sum() - 1)) ** 2
    return out


def ecc(X, V, S, train, kappa=4.0, n_outer=2, use_fcst=True, seed=0, per_node=False, use_post=True, use_wts=True,
        ext=False):
    """Energy-Conditioned Consensus. Returns flags, energy attribution (bool), scores, trust model."""
    W = None
    if use_fcst:
        f0, _, _ = run_consensus(X, V, S, None, None, True, kappa)
        W, _ = fit_ar(X, train, S, ok=~f0)
    # initial pass: monotone energy prior only (relative voltage rank within the time step)
    flags, score, ref = run_consensus(X, V, S, rank_trust if use_wts else None, W, True, kappa, ext=ext)
    tm = None
    for _ in range(n_outer):
        tm = EnergyTrust(seed=seed).fit(score, V)
        if per_node: tm.fit_node_shifts(score, V)
        flags, score, ref = run_consensus(X, V, S, tm.trust if use_wts else None, W, True, kappa, ext=ext)
    # Bayesian decision with the energy prior: in energy-risk states the posterior can flag readings whose
    # deviation is below the plain kappa threshold (e.g. small ratiometric biases)
    post = tm.posterior(score, V)
    risk = tm.energy_share(V) > 0.5
    if use_post:
        flags = flags | (risk & (post > 0.5))
    attr_energy = flags & (tm.energy_share(V) > 0.5)
    return flags, attr_energy, score, tm, W


# ---------------------------------------------------------------- baselines
def range_check(X, S):
    return ~np.isnan(X) & ((X < S['lo']) | (X > S['hi']))


def median_consensus(X, V, S, kappa=4.0):
    return run_consensus(X, V, S, None, None, True, kappa)[0]


def temporal_only(X, V, S, train, kappa=4.0):
    f0 = median_consensus(X, V, S, kappa)
    W, sd = fit_ar(X, train, S, ok=~f0)
    return run_consensus(X, V, S, None, W, False, kappa)[0]


def majority_vote(X, V, S, kappa=4.0):
    """Distributed fault detection by neighbour tests (Chen et al. style): node is faulty if more than
    half of its valid neighbours disagree with it beyond kappa*sqrt(s_i^2+s_j^2)."""
    nb, b, sig, lo, hi = S['nb'], S['b'], S['sig'], S['lo'], S['hi']
    obs = ~np.isnan(X); inr = obs & (X >= lo) & (X <= hi)
    xn = np.where(inr, X, np.nan)
    d = np.abs(xn[:, :, None] - xn[:, nb] - b[None])
    thr = kappa * np.sqrt(sig[:, None] ** 2 + sig[nb] ** 2)
    valid = ~np.isnan(d)
    dis = (d > thr[None]) & valid
    frac = dis.sum(2) / np.maximum(valid.sum(2), 1)
    return (obs & ~inr) | (inr & (frac > 0.5) & (valid.sum(2) >= 2))


def iso_forest(X, V, S, contamination=0.1, seed=0):
    nb, b, sig, lo, hi = S['nb'], S['b'], S['sig'], S['lo'], S['hi']
    obs = ~np.isnan(X); inr = obs & (X >= lo) & (X <= hi)
    xn = np.where(inr, X, np.nan)
    med = np.nanmedian(xn[:, nb] + b[None], axis=2)
    lag1 = np.vstack([xn[:1], xn[:-1]]); lag3 = np.vstack([xn[:3], xn[:-3]])
    F = np.stack([(xn - med) / sig, (xn - lag1) / sig, (xn - lag3) / sig], -1)
    m = inr & ~np.isnan(F).any(-1)
    out = obs & ~inr
    rng = np.random.default_rng(seed)
    Fm = F[m]
    tr = Fm[rng.choice(len(Fm), min(len(Fm), 100000), replace=False)]
    iso = IsolationForest(n_estimators=100, contamination=contamination, random_state=seed).fit(tr)
    pred = iso.predict(Fm) == -1
    out[m] = pred
    return out


def voltage_gate(X, V, S, train, gate, kappa=4.0):
    f0 = median_consensus(X, V, S, kappa)
    W, _ = fit_ar(X, train, S, ok=~f0)
    return run_consensus(X, V, S, None, W, True, kappa, gate=gate)[0]


def features_for_rf(X, V, S, W):
    """Features available to a supervised learner (per reading)."""
    nb, b, sig, lo, hi = S['nb'], S['b'], S['sig'], S['lo'], S['hi']
    obs = ~np.isnan(X); inr = obs & (X >= lo) & (X <= hi)
    xn = np.where(inr, X, np.nan)
    med = np.nanmedian(xn[:, nb] + b[None], axis=2)
    lag1 = np.vstack([xn[:1], xn[:-1]])
    vnb = np.nanmedian(V[:, nb], axis=2)
    dv = np.vstack([np.zeros((1, V.shape[1])), np.diff(V, axis=0)])
    F = np.stack([np.nan_to_num((xn - med) / sig, nan=50.0), np.nan_to_num((xn - lag1) / sig, nan=50.0),
                  np.nan_to_num(V, nan=0), np.nan_to_num(dv, nan=0), np.nan_to_num(vnb, nan=0),
                  np.nan_to_num(V - vnb, nan=0), (~inr & obs).astype(float)], -1)
    return F


# ---------------------------------------------------------------- simple energy-aware baselines (no learning, no labels)
V_NOM = 2.4   # nominal threshold chosen without labels (typical datasheet-style low-voltage limit); not tuned

def fixed_trust(v, v0=V_NOM, width=0.03):
    """Hand-set monotone trust: logistic in voltage centred at a nominal threshold."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(v, float) - v0) / width))


def rank_weighted(X, V, S, W, kappa=4.0):
    """Neighbours weighted by squared voltage rank (ECC's physics prior, no learning), plus the forecaster."""
    return run_consensus(X, V, S, rank_trust, W, True, kappa)[0]


def fixed_weighted(X, V, S, W, kappa=4.0):
    """Neighbours weighted by a fixed, hand-set monotone voltage curve, plus the forecaster."""
    return run_consensus(X, V, S, fixed_trust, W, True, kappa)[0]


def attribution_table(attr_energy, flags, lab, valid, V=None, v_low=None):
    """Confusion counts of the cause assigned to correctly flagged faults; optional split of intrinsic faults
    that occur in low-voltage states (V < v_low), where voltage alone would suggest an energy cause."""
    m = valid & flags & (lab > 0)
    E, I = lab == 1, lab == 2
    out = dict(EE=int(np.sum(m & E & attr_energy)), EI=int(np.sum(m & E & ~attr_energy)),
               IE=int(np.sum(m & I & attr_energy)), II=int(np.sum(m & I & ~attr_energy)))
    if V is not None and v_low is not None:
        lo = V < v_low
        out.update(II_low=int(np.sum(m & I & lo & ~attr_energy)), IE_low=int(np.sum(m & I & lo & attr_energy)))
    return out
