"""Solar-harvesting WSN with energy-induced (common-cause) and intrinsic sensor faults.

Ground-truth signals and irradiance are real SensorScope Grand St Bernard measurements.
Energy model: PV panel -> supercapacitor directly on the supply rail (no regulator), duty-cycled load.
Energy-induced fault model calibrated on Intel Lab voltage/fault statistics (see calib in paper).
"""
import numpy as np, pandas as pd

def clean_truth(TX):
    """Remove natural faults from raw SensorScope temperatures to obtain a reference 'true' field."""
    X = TX.copy()
    X[(X < -25) | (X > 30)] = np.nan
    med = X.median(axis=1)
    off = X.sub(med, axis=0).median()            # station climatological offset
    dev = X.sub(med, axis=0).sub(off, axis=1)
    X[dev.abs() > 6] = np.nan
    d1 = X.diff().abs()
    X[d1 > 5] = np.nan
    X = X.interpolate(limit=6, limit_direction='both')
    return X

def assign_solar(TX, SX):
    """Each temperature station uses its own pyranometer if available, else the most temperature-correlated one."""
    S = SX.clip(lower=0, upper=1200).interpolate(limit=12).fillna(0.0)
    corr = TX.corr()
    src = {}
    for c in TX.columns:
        if c in S.columns and SX[c].notna().mean() > 0.9: src[c] = c
        else:
            cand = [s for s in S.columns if s in corr.columns and SX[s].notna().mean() > 0.9]
            src[c] = max(cand, key=lambda s: corr.loc[c, s])
    G = pd.DataFrame({c: S[src[c]].values for c in TX.columns}, index=TX.index)
    return G, src

def add_events(x, Xtrue, seed, n_events=10, amp=(4.0, 8.0), dur=(12, 36), t_min=864):
    """Genuine regional environmental events (not faults): a node and its 5 most correlated stations see the same
    temperature excursion (1-h ramp, hold, 1-h ramp). Modifies x in place; returns a boolean event mask."""
    r = np.random.default_rng(seed + 313)
    T, N = x.shape
    C = np.nan_to_num(pd.DataFrame(Xtrue.values[:720]).corr().values, nan=-1.0); np.fill_diagonal(C, 2.0)
    ev = np.zeros((T, N), bool)
    for _ in range(n_events):
        c = int(r.integers(N)); grp = np.argsort(-C[c])[:6]
        t0 = int(r.integers(t_min, T - 60)); L = int(r.integers(*dur)); a = r.choice([-1, 1]) * r.uniform(*amp)
        prof = np.r_[np.linspace(0, 1, 6), np.ones(L), np.linspace(1, 0, 6)]
        t1 = min(T, t0 + len(prof)); x[t0:t1, grp] += a * prof[:t1 - t0, None]; ev[t0:t1, grp] = True
    return ev


def simulate(Xtrue, G, rho0=1.5, seed=0, dt=600.0, intrinsic_rate=0.03, th_sd=0.04, fault_mode='ratio', events=False):
    """fault_mode: 'ratio' (default: ratiometric bias + erratic readings, calibrated on Intel Lab),
    'stuck' (mismatch: energy-faulty readings freeze at the last value), 'noise' (mismatch: heavy additive noise)."""
    rng = np.random.default_rng(seed)
    T, N = Xtrue.shape
    x = Xtrue.values.copy(); g = G.values
    ev = add_events(x, Xtrue, seed) if events else np.zeros(x.shape, bool)
    # --- node energy parameters (heterogeneous) ---
    P_load = rng.uniform(0.6e-3, 1.2e-3, N)            # W, average duty-cycled load
    C = rng.uniform(20, 50, N)                          # F supercapacitor
    shade = rng.uniform(0.6, 1.0, N)
    mean_g = g.mean(0) * shade + 1e-9
    rho = rho0 * rng.uniform(0.75, 1.25, N)             # provisioning ratio (mean harvest / mean load)
    k_h = rho * P_load / mean_g                         # W per (W/m^2): eta*A
    Vmax, Voff, Von = 3.3, 2.10, 2.60
    # fault thresholds with per-node component variation (Widhalm et al.)
    dth = rng.normal(0, th_sd, N)
    th_b = 2.55 + dth                # ratiometric bias onset
    th_e = 2.36 + dth + rng.normal(0, 0.01, N)                # erratic-reading onset (Intel: 2.30-2.40 V)
    kappa = rng.uniform(15, 40, N)                      # degC per V bias slope (ratiometric droop)
    V = np.zeros((T, N)); E = 0.5 * C * rng.uniform(2.8, 3.3, N) ** 2
    on = np.ones(N, bool)
    for t in range(T):
        Ph = k_h * g[t] * shade
        Pl = np.where(on, P_load * rng.uniform(0.85, 1.15, N), 2e-5)
        E = np.clip(E + (Ph - Pl) * dt, 0, 0.5 * C * Vmax ** 2)
        v = np.sqrt(2 * E / C)
        on = np.where(on, v > Voff, v > Von)
        V[t] = v
    obs = x.copy(); lab = np.zeros((T, N), np.int8)    # 0 healthy, 1 energy, 2 intrinsic
    off = V <= Voff
    # hysteresis: node off until it recovers past Von
    state = np.ones(N, bool); offm = np.zeros((T, N), bool)
    for t in range(T):
        state = np.where(state, V[t] > Voff, V[t] > Von); offm[t] = ~state
    # ratiometric bias
    bias = kappa * np.clip(th_b - V, 0, None) if fault_mode == 'ratio' else np.zeros((T, N))
    obs = obs + bias
    lab[bias >= 1.5] = 1
    # erratic readings, probability logistic in voltage below th_e (fit to Intel: ~0.16@2.35, ~0.85@2.25, ~0.96@2.15)
    onset = th_e - 0.08 if fault_mode == 'ratio' else 0.5 * (th_b + th_e)   # mismatch modes: different onset too
    p_e = 1.0 / (1.0 + np.exp((V - onset) / 0.025))
    err = rng.random((T, N)) < p_e
    sat = rng.random((T, N)) < 0.5
    garbage = np.where(sat, rng.uniform(100, 125, (T, N)), rng.uniform(-20, 30, (T, N)))
    if fault_mode == 'ratio':
        obs[err] = garbage[err]; lab[err] = 1
    elif fault_mode == 'stuck':                       # reading frozen at the last pre-fault value
        for i in range(N):
            last = obs[0, i]
            for t in range(T):
                if err[t, i]: obs[t, i] = last
                elif not np.isnan(obs[t, i]): last = obs[t, i]
        lab[err & (np.abs(obs - x) >= 1.5)] = 1
    elif fault_mode == 'noise':                       # heavy additive noise, mostly in range
        nz = rng.normal(0, 4.0, (T, N)); obs[err] += nz[err]
        lab[err & (np.abs(obs - x) >= 1.5)] = 1
    kinds = inject_intrinsic(obs, x + bias, lab, rng, intrinsic_rate, bph=6)
    obs[offm] = np.nan; lab[offm] = -1                  # node off: no reading
    obs[np.isnan(x)] = np.nan; lab[np.isnan(x)] = -1
    params = dict(P_load=P_load, C=C, rho=rho, th_b=th_b, th_e=th_e, kappa=kappa, truth=x, event=ev)
    return obs, V, lab, params, kinds


def inject_intrinsic(obs, ref, lab, rng, rate, bph=6, allow=None):
    """Independent node faults (bias, drift, stuck-at, spike, noise), episodes 6-48 h.
    obs is modified in place; lab set to 2 where the injected deviation >= 1.5 and the reading was healthy.
    allow: optional boolean (T,N) mask where faults may start (e.g., healthy-voltage periods)."""
    T, N = obs.shape
    kinds = []
    for i in range(N):
        t = int(rng.integers(0, 6 * bph))
        while t < T:
            t += int(rng.exponential(1.0 / rate * 6 * bph))
            if t >= T: break
            if allow is not None and not allow[t, i]:
                t += bph; continue
            kind = rng.choice(['bias', 'drift', 'stuck', 'spike', 'noise'])
            L = 1 if kind == 'spike' else int(rng.integers(6 * bph, 48 * bph))
            sl = slice(t, min(T, t + L)); n = sl.stop - sl.start
            before = obs[sl, i].copy()
            if kind == 'bias': obs[sl, i] += rng.choice([-1, 1]) * rng.uniform(2.5, 6)
            elif kind == 'drift': obs[sl, i] += rng.choice([-1, 1]) * np.linspace(0, rng.uniform(5, 10), n)
            elif kind == 'stuck':
                prev = obs[:sl.start, i]; prev = prev[~np.isnan(prev)]
                obs[sl, i] = prev[-1] if len(prev) else np.nanmean(obs[sl, i])
            elif kind == 'spike': obs[sl, i] += rng.choice([-1, 1]) * rng.uniform(8, 15)
            elif kind == 'noise': obs[sl, i] += rng.normal(0, rng.uniform(2, 3.5), n)
            d = np.abs(obs[sl, i] - before)
            seg = lab[sl, i]; seg[(seg == 0) & (d >= 1.5)] = 2; lab[sl, i] = seg
            kinds.append((i, sl.start, sl.stop, str(kind)))
            t += L
    return kinds
