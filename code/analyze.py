"""Aggregate results into tables, numbers and figures for the manuscript."""
import json, glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'results'; TEX = 'tex'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'legend.frameon': False, 'pdf.fonttype': 42})
COL = {'ECC': '#2a78d6', 'MedCons': '#eb6834', 'VGate*': '#1baf7a', 'Vote': '#eda100', 'RF-sup': '#e87ba4',
       'Temporal': '#888780', 'IsoForest': '#b4b2a9', 'Range': '#d3d1c7', 'ECC-noTrust': '#9ec5f4'}
ORDER = ['Range', 'MedCons', 'Vote', 'Temporal', 'IsoForest', 'RankW', 'FixedW', 'VGate-nom', 'VGate*', 'RF-sup', 'ECC']
ABL = ['ECC', 'ECC-noPost', 'ECC-noFcst', 'ECC-shift', 'ECC-noTrust']

# ------------------------------------------------------------------ simulation
rows = []
for fn in glob.glob(f'{R}/sim/*.json'):
    d = json.load(open(fn))
    for k, m in d['methods'].items():
        r = dict(rho=d['rho'], seed=d['seed'], thsd=d['thsd'], method=k, **{f'{x}': m['all'][x] for x in ['P', 'R', 'F1', 'FPR']})
        for j, g in enumerate(m['regimes']):
            r[f'R{j}'] = g['R']; r[f'FPR{j}'] = g['FPR']; r[f'n{j}'] = g['n']
        r['attr_online'] = d['extra'].get('attr_acc_online', np.nan)
        r['attr'] = d['extra']['attr_acc']; r['gate'] = d['extra']['vgate_best']
        r['maj'] = d['stats']['maj']; r['energy'] = d['stats']['energy']; r['intr'] = d['stats']['intrinsic']
        rows.append(r)
df = pd.DataFrame(rows)
print('sim runs:', df.groupby(['rho', 'thsd']).seed.nunique().to_dict())
agg = df.groupby(['method']).agg(F1=('F1', 'mean'), F1sd=('F1', 'std'), P=('P', 'mean'), R=('R', 'mean'), FPR=('FPR', 'mean'),
                                 FPR2=('FPR2', 'mean'), R2=('R2', 'mean'), FPR0=('FPR0', 'mean'))
print(agg.round(3))
byrho = df.groupby(['thsd', 'rho', 'method']).F1.mean().unstack('method')
print(byrho.round(3))
stats = df[df.method == 'ECC'].groupby(['rho']).agg(energy=('energy', 'mean'), intr=('intr', 'mean'), maj=('maj', 'mean'))
print(stats.round(3))

def fmt(x, d=3): return f'{x:.{d}f}'

# table: main simulation results per rho (averaged over seeds and spreads)
with open(f'{TEX}/tab_sim.tex', 'w') as f:
    rhos = sorted(df.rho.unique())
    f.write('\\begin{table}[t]\n\\centering\n\\caption{Harvesting networks: F1-score by provisioning ratio $\\rho$ (mean of 5 seeds $\\times$ 2 threshold spreads) and false-alarm rate on healthy readings, overall and in the majority-faulty regime $\\phi\\geq0.5$. Bold: best method that needs no labels}\\label{tab:sim}\n')
    f.write('\\setlength{\\tabcolsep}{2.4pt}\\footnotesize\n\\begin{tabular}{l' + 'c' * len(rhos) + 'cccc}\n\\toprule\n')
    f.write(' & \\multicolumn{%d}{c}{F1 at $\\rho=$} & & & FPR & FPR \\\\\n' % len(rhos))
    f.write('Method & ' + ' & '.join(f'{r:g}' for r in rhos) + ' & F1 & sd & all & $\\phi{\\geq}.5$ \\\\\n\\midrule\n')
    for mth in ORDER:
        sub = df[df.method == mth]
        vals = [sub[sub.rho == r].F1.mean() for r in rhos]
        best = [df[df.rho == r].groupby('method').F1.mean().drop(['VGate*', 'RF-sup', 'ECC-online'] + [a for a in ABL if a != 'ECC'], errors='ignore').max() for r in rhos]
        cells = [('\\textbf{%s}' % fmt(v) if abs(v - b) < 1e-9 else fmt(v)) for v, b in zip(vals, best)]
        name = {'VGate*': 'VGate* (oracle)', 'RF-sup': 'RF (supervised)', 'VGate-nom': 'VGate (2.4~V)', 'ECC': '\\textbf{ECC (ours)}'}.get(mth, mth)
        f.write(f"{name} & " + ' & '.join(cells) + f" & {fmt(sub.F1.mean())} & {fmt(sub.F1.std(),2)} & {fmt(sub.FPR.mean())} & {fmt(sub.FPR2.mean())} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

with open(f'{TEX}/tab_abl.tex', 'w') as f:
    f.write('\\begin{table}[t]\n\\centering\n\\caption{Ablation on the harvesting networks (means over all runs)}\\label{tab:abl}\n\\footnotesize\n')
    f.write('\\begin{tabular}{lcccc}\n\\toprule\nVariant & F1 & Recall & FPR & FPR ($\\phi{\\geq}.5$) \\\\\n\\midrule\n')
    lab = {'ECC': 'ECC (full)', 'ECC-noPost': 'w/o Bayesian decision', 'ECC-noFcst': 'w/o forecaster',
           'ECC-shift': 'with per-node shifts', 'ECC-noTrust': 'w/o energy trust'}
    for a in ABL:
        s = df[df.method == a]
        f.write(f"{lab[a]} & {fmt(s.F1.mean())} & {fmt(s.R.mean())} & {fmt(s.FPR.mean())} & {fmt(s.FPR2.mean())} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# figure: F1 vs rho, two panels (threshold spread)
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
for ax, t in zip(axs, sorted(df.thsd.unique())):
    for mth in ['MedCons', 'Vote', 'IsoForest', 'VGate*', 'RF-sup', 'ECC']:
        s = df[(df.method == mth) & (df.thsd == t)].groupby('rho').F1.mean()
        ax.plot(s.index, s.values, marker='o', ms=3, lw=1.6 if mth == 'ECC' else 1.0, color=COL[mth],
                ls='--' if mth in ('VGate*', 'RF-sup') else '-', label=mth.replace('VGate*', 'VGate* (oracle)').replace('RF-sup', 'RF (sup.)'))
    ax.set_title(f'threshold spread {t:g} V', fontsize=8); ax.set_xlabel(r'provisioning ratio $\rho$')
    ax.grid(axis='y', lw=0.3, color='#e0e0e0')
axs[0].set_ylabel('F1-score')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 1.2))
fig.tight_layout(); fig.savefig(f'{TEX}/fig_sim_f1.pdf', bbox_inches='tight'); plt.close(fig)

# figure: healthy FPR and recall by regime
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.7))
reg = ['<.25', '.25-.5', r'$\geq$.5']
ms = ['MedCons', 'Vote', 'VGate*', 'ECC']
w = 0.2
for j, (key, ttl) in enumerate([('FPR', 'false alarms on healthy'), ('R', 'recall of faults')]):
    ax = axs[j]
    for q, mth in enumerate(ms):
        s = df[df.method == mth]
        vals = [s[f'{key}{r}'].mean() for r in range(3)]
        ax.bar(np.arange(3) + (q - 1.5) * w, vals, w * 0.9, color=COL[mth], label=mth.replace('VGate*', 'VGate* (oracle)'))
    ax.set_xticks(range(3)); ax.set_xticklabels(reg); ax.set_xlabel(r'common-cause fraction $\phi$'); ax.set_title(ttl, fontsize=8)
    ax.grid(axis='y', lw=0.3, color='#e0e0e0'); ax.set_axisbelow(True)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout(); fig.savefig(f'{TEX}/fig_regime.pdf', bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ intel
I = [json.load(open(fn)) for fn in sorted(glob.glob(f'{R}/intel_seed*.json'))]
num = {}
if I:
    d = I[0]
    v = np.array(d['trust_v']); pi_raw = np.array(d['pi'])
    p0 = np.median(pi_raw[v >= 2.6])                     # floor = pi_0 (intrinsic + natural variation)
    pi = np.clip(1 - (1 - pi_raw) / (1 - p0), 0, 1)      # learned energy-fault probability 1 - tau(v)
    emp = np.array([np.nan if e is None else e for e in d['emp_fault']])
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    ax.plot(v + 0.0125, emp, 'o', ms=3, color='#888780', label='empirical (from labels)')
    ax.plot(v, pi, color=COL['ECC'], lw=1.8, label=r'learned $1-\tau(v)$, no labels')
    ax.set_xlabel('supply voltage (V)'); ax.set_ylabel('P(faulty reading)'); ax.set_xlim(2.1, 2.8); ax.set_ylim(-0.02, 1.02)
    ax.grid(lw=0.3, color='#e0e0e0'); ax.legend(fontsize=7, loc='upper right')
    fig.tight_layout(); fig.savefig(f'{TEX}/fig_intel_curve.pdf', bbox_inches='tight'); plt.close(fig)
    s = pd.Series(d['frac_energy_faulty_6h']); s.index = pd.to_datetime(s.index)
    fig, ax = plt.subplots(figsize=(3.4, 1.5))
    ax.fill_between(s.index, 0, s.values, color=COL['ECC'], alpha=0.25, lw=0)
    ax.plot(s.index, s.values, color=COL['ECC'], lw=1.2)
    ax.axhline(0.5, color='#888780', lw=0.6, ls='--'); ax.text(s.index[2], 0.53, 'majority faulty', fontsize=6.5, color='#5f5e5a')
    ax.set_ylabel('fraction of motes\nenergy-faulty'); ax.set_ylim(0, 1.02)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b')); ax.grid(axis='y', lw=0.3, color='#e0e0e0')
    fig.tight_layout(); fig.savefig(f'{TEX}/fig_intel_time.pdf', bbox_inches='tight'); plt.close(fig)
    # intel table (mean over seeds)
    meth = [k for k in d['results']]
    with open(f'{TEX}/tab_intel.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\n\\caption{Intel Lab (real energy faults, injected intrinsic faults): all labelled readings and in-range readings only (mean of %d injection seeds)}\\label{tab:intel}\n\\setlength{\\tabcolsep}{3pt}\\footnotesize\n' % len(I))
        f.write('\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{All readings} & \\multicolumn{3}{c}{In-range readings} \\\\\n')
        f.write('Method & F1 & Recall & FPR & F1 & Recall & FPR \\\\\n\\midrule\n')
        for k in ['Range', 'MedCons', 'Vote', 'Temporal', 'IsoForest', 'ECC-noTrust'] + [m for m in meth if m.startswith('VGate')] + ['ECC']:
            a = np.mean([x['results'][k]['all']['F1'] for x in I]); rr = np.mean([x['results'][k]['all']['R'] for x in I])
            fp = np.mean([x['results'][k]['all']['FPR'] for x in I])
            b = np.mean([x['results'][k]['inrange']['all']['F1'] for x in I]); rb = np.mean([x['results'][k]['inrange']['all']['R'] for x in I])
            fb = np.mean([x['results'][k]['inrange']['all']['FPR'] for x in I])
            name = {'ECC': '\\textbf{ECC (ours)}', 'ECC-noTrust': 'ECC w/o trust'}.get(k, k.replace('VGate*', 'VGate* (oracle, ').replace('V)', '\\,V)') if k.startswith('VGate') else k)
            f.write(f'{name} & {fmt(a)} & {fmt(rr)} & {fmt(fp)} & {fmt(b)} & {fmt(rb)} & {fmt(fb)} \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    num['IntelAttr'] = f"{100*np.mean([x['attr'] for x in I]):.1f}\\%"
    num['IntelAttrIn'] = f"{100*np.mean([x['attr_inrange'] for x in I]):.1f}\\%"
    num['IntelTau'] = f"{d['tau']:.2f}"
    num['IntelAmbig'] = f"{d['counts']['ambiguous']:,}".replace(',', '{,}')
    num['IntelIntr'] = f"{int(np.mean([x['counts']['intrinsic'] for x in I])):,}".replace(',', '{,}')
    num['IntelEccF'] = fmt(np.mean([x['results']['ECC']['all']['F1'] for x in I]))
    num['IntelEccFin'] = fmt(np.mean([x['results']['ECC']['inrange']['all']['F1'] for x in I]))
    num['IntelMedFin'] = fmt(np.mean([x['results']['MedCons']['inrange']['all']['F1'] for x in I]))
    vg = d['vgate_curve']; num['IntelVgCurve'] = vg

# simulation numbers
def m_(k, col='F1'): return df[df.method == k][col].mean()
num.update(SimEccF=fmt(m_('ECC')), SimMedF=fmt(m_('MedCons')), SimVgF=fmt(m_('VGate*')), SimRfF=fmt(m_('RF-sup')),
           SimVoteF=fmt(m_('Vote')), SimIsoF=fmt(m_('IsoForest')), SimTempF=fmt(m_('Temporal')),
           SimEccMajFPR=fmt(m_('ECC', 'FPR2')), SimMedMajFPR=fmt(m_('MedCons', 'FPR2')), SimVgMajFPR=fmt(m_('VGate*', 'FPR2')),
           SimAttr=f"{100*df[df.method=='ECC'].attr.mean():.1f}\\%")
json.dump({k: (v if not isinstance(v, dict) else v) for k, v in num.items()}, open(f'{R}/numbers.json', 'w'), indent=1, default=str)
print(json.dumps(num, indent=1, default=str))
df.to_csv(f'{R}/sim_all.csv', index=False)

# ---- gate sensitivity figure and extra numbers
curves = {}
for fn in glob.glob(f'{R}/sim/*.json'):
    d = json.load(open(fn))
    curves.setdefault(d['rho'], []).append(({float(g): m['F1'] for g, m in d['extra']['vgate_curve'].items()}, d['methods']['ECC']['all']['F1']))
fig, ax = plt.subplots(figsize=(3.4, 1.8))
for rho, c in zip([0.8, 1.3], ['#2a78d6', '#eb6834']):
    if rho not in curves: continue
    gs = sorted(curves[rho][0][0]); F = np.mean([[cc[0][g] for g in gs] for cc in curves[rho]], 0)
    E = np.mean([cc[1] for cc in curves[rho]])
    ax.plot(gs, F, marker='o', ms=3, color=c, lw=1.0, label=fr'voltage gate, $\rho$={rho:g}')
    ax.axhline(E, color=c, lw=1.6, ls='--', label=fr'ECC, $\rho$={rho:g}')
ax.set_xlabel('gate threshold (V)', labelpad=1); ax.set_ylabel('F1-score'); ax.grid(lw=0.3, color='#e0e0e0'); ax.legend(fontsize=6.5, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.50))
fig.tight_layout(); fig.savefig(f'{TEX}/fig_gate.pdf', bbox_inches='tight'); plt.close(fig)
allg = [F for rho in curves for cc in curves[rho] for F in [list(cc[0].values())]]
gate_loss = np.mean([max(cc[0].values()) - min(cc[0].values()) for rho in curves for cc in curves[rho]])
num['GateLoss'] = fmt(gate_loss, 2)
e = df[df.method == 'ECC']
num['SimEnergyLow'] = f"{100*e[e.rho==0.8].energy.mean():.0f}\\%"; num['SimEnergyHigh'] = f"{100*e[e.rho==2.0].energy.mean():.1f}\\%"
num['SimMajLow'] = f"{100*e[e.rho==0.8].maj.mean():.0f}\\%"
num['SimGapVg'] = fmt(m_('VGate*') - m_('ECC'), 3)
num['SimMedFPRlow'] = fmt(m_('MedCons', 'FPR0')); num['SimEccMajR'] = fmt(m_('ECC', 'R2'))
num['AblTrust'] = fmt(m_('ECC') - m_('ECC-noTrust'), 2); num['AblPost'] = fmt(m_('ECC') - m_('ECC-noPost'), 2)
num['AblFcstFPR'] = fmt(m_('ECC-noFcst', 'FPR')); num['AblShift'] = f"F1 {fmt(m_('ECC-shift'))} with versus {fmt(m_('ECC'))} without"
if I:
    vv = np.array(I[0]['trust_v']); pr = np.array(I[0]['pi']); p0 = np.median(pr[vv >= 2.6])
    pp = np.clip(1 - (1 - pr) / (1 - p0), 0, 1)
    num['IntelPiA'] = fmt(np.interp(2.30, vv, pp), 2); num['IntelPiB'] = fmt(np.interp(2.35, vv, pp), 2)
    num['IntelPiC'] = fmt(max(np.interp(x, vv, pp) for x in np.arange(2.45, 2.8, 0.025)), 2)
with open(f'{TEX}/numbers.tex', 'w') as f:
    for k, v in num.items():
        if isinstance(v, (str, int, float)): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print({k: v for k, v in num.items() if not isinstance(v, dict)})
# constants from code/explore_intel.py on the raw Intel archive (2,313,682 lines; 2,210,084 parsed readings)
extra_consts = dict(IntelReadings='2.2~million', IntelMotes='51', IntelFaultHi='under 0.1\\%', IntelFaultLo='96.2\\%', IntelMajHours='31\\%')
with open(f'{TEX}/numbers.tex', 'a') as f:
    for k, v in extra_consts.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
if I:
    g = lambda k, key='F1': np.mean([x['results'][k]['inrange']['all'][key] for x in I])
    txt = (f"On in-range readings, ECC improves on median consensus (F1 {fmt(g('ECC'))} versus {fmt(g('MedCons'))}) and lowers its "
           f"false-alarm rate from {fmt(g('MedCons','FPR'))} to {fmt(g('ECC','FPR'))}, and it clearly outperforms the isolation forest "
           f"({fmt(g('IsoForest'))}) and the temporal detector ({fmt(g('Temporal'))}). Neighbour voting attains the highest in-range F1 "
           f"({fmt(g('Vote'))}) through a much lower false-alarm rate ({fmt(g('Vote','FPR'))}) at lower recall. Here the in-range faults are "
           f"dominated by the injected independent faults ({int(np.mean([x['counts']['intrinsic'] for x in I]))} readings against "
           f"{I[0]['counts']['energy_inrange']} in-range energy faults), the setting for which voting was designed; Intel Lab energy faults are "
           f"mostly gross and leave the voters' majority intact once out-of-range readings are discarded, and the energy trust does not improve "
           f"in-range detection here (F1 {fmt(g('ECC-noTrust'))} without it). The value of ECC on these data lies "
           f"in recovering the voltage--fault relationship and in attribution; its detection advantage appears where energy faults are subtle "
           f"and coherent, as in the harvesting networks below.")
    with open(f'{TEX}/numbers.tex', 'a') as f:
        f.write('\\newcommand{\\IntelText}{' + txt + '}\n')

# ---- online ECC and reliability analysis (code/run_online.py, code/theory_check.py)
on = df[df.method == 'ECC-online'] if 'ECC-online' in set(df.method) else None
num2 = {}
if on is not None and len(on):
    with open(f'{TEX}/tab_online.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\n\\caption{Batch versus online (causal) ECC: F1-score}\\label{tab:online}\n\\setlength{\\tabcolsep}{3pt}\\footnotesize\n'
                '\\begin{tabular}{lcccc}\n\\toprule\nSetting & MedCons & ECC (batch) & ECC (online) & $\\Delta$ \\\\\n\\midrule\n')
        for rho in sorted(df.rho.unique()):
            a = df[(df.method == 'MedCons') & (df.rho == rho)].F1.mean(); b_ = df[(df.method == 'ECC') & (df.rho == rho)].F1.mean()
            c = on[on.rho == rho].F1.mean()
            f.write(f'Harvesting, $\\rho={rho:g}$ & {fmt(a)} & {fmt(b_)} & {fmt(c)} & {c-b_:+.3f} \\\\\n')
        a, b_, c = m_('MedCons'), m_('ECC'), on.F1.mean()
        f.write(f'Harvesting, mean & {fmt(a)} & {fmt(b_)} & {fmt(c)} & {c-b_:+.3f} \\\\\n')
        if I and 'ECC-online' in I[0]['results']:
            gi = lambda k: np.mean([x['results'][k]['all']['F1'] for x in I])
            f.write(f"Intel Lab & {fmt(gi('MedCons'))} & {fmt(gi('ECC'))} & {fmt(gi('ECC-online'))} & {gi('ECC-online')-gi('ECC'):+.3f} \\\\\n")
            num2.update(IntelOnF=fmt(gi('ECC-online')), IntelBatF=fmt(gi('ECC')), IntelMedAll=fmt(gi('MedCons')),
                        IntelOnAttr=f"{100*np.mean([x['attr_online'] for x in I]):.1f}\\%")
        f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    num2.update(SimOnF=fmt(on.F1.mean()), SimOnGap=fmt(abs(on.F1.mean() - m_('ECC')), 3),
                SimOnMajFPR=fmt(on.FPR2.mean()), SimOnAttr=f"{100*on.attr_online.mean():.1f}\\%" if 'attr_online' in on else '')
tc_fn = f'{R}/theory_check.json'
if os.path.exists(tc_fn):
    tc = json.load(open(tc_fn))
    num2.update(ThNmaj=f"{tc['n_maj']:,}".replace(',', '{,}'), ThWok=f"{100*tc['frac_w_ok_maj']:.0f}\\%",
                ThUok=f"{100*tc['frac_u_ok_maj']:.0f}\\%", ThErrW=f"{tc['med_err_w_maj']:.2f}", ThErrU=f"{tc['med_err_u_maj']:.2f}",
                ThErrOk=f"{tc['med_err_ok']:.2f}", ThErrFail=f"{tc['med_err_fail']:.2f}",
                ThFail=f"{100*tc['overall_fail']:.1f}\\%", ThBound=f"{tc['overall_bound']:.2f}")
    with open(f'{TEX}/tab_bound.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\n\\caption{Check of Theorem~\\ref{thm:hoeff} on the harvesting networks: predicted bound versus observed rate of losing the healthy weighted majority}\\label{tab:bound}\n\\footnotesize\n'
                '\\begin{tabular}{lccc}\n\\toprule\nBound range & Node-steps & Mean bound & Observed rate \\\\\n\\midrule\n')
        for c in tc['calibration']:
            lab_ = '$=1$ (no guarantee)' if c['lo'] >= 0.999 else f"{c['lo']:.2f}--{min(c['hi'], 0.999):.2f}"
            f.write(f"{lab_} & {c['n']:,}".replace(',', '{,}') + f" & {c['mean_bound']:.2f} & {c['emp_fail']:.3f} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
with open(f'{TEX}/numbers.tex', 'a') as f:
    for k, v in num2.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(num2)


# ---- review additions: paired statistics, attribution confusion, robustness
from scipy.stats import wilcoxon
piv = df.pivot_table(index=['rho', 'seed', 'thsd'], columns='method', values='F1')
rng_b = np.random.default_rng(0)
def paired(a, b):
    d = (piv[a] - piv[b]).dropna().values
    bs = np.array([rng_b.choice(d, len(d)).mean() for _ in range(10000)])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, len(d), np.mean(d > 0)
comps = [('ECC', 'MedCons', 'MedCons'), ('ECC', 'RankW', 'RankW'), ('ECC', 'FixedW', 'FixedW'),
         ('ECC', 'VGate-nom', 'VGate (2.4~V)'), ('ECC', 'RF-sup', 'RF (supervised)'), ('ECC', 'VGate*', 'VGate* (oracle)'),
         ('ECC-online', 'ECC', 'online vs.\\ batch ECC')]
st = {}
with open(f'{TEX}/tab_stats.tex', 'w') as f:
    f.write('\\begin{table}[t]\n\\centering\n\\caption{Paired differences in F1 on the harvesting networks over %d independent runs: mean, 95\\%% bootstrap confidence interval (runs resampled), share of runs in which the first method is better, and Wilcoxon signed-rank $p$-value}\\label{tab:stats}\n' % len(piv))
    f.write('\\setlength{\\tabcolsep}{3pt}\\footnotesize\n\\begin{tabular}{lcccc}\n\\toprule\nComparison & $\\Delta$F1 & 95\\% CI & Wins & $p$ \\\\\n\\midrule\n')
    for a, b, lab_ in comps:
        mu, lo, hi, p, n, w = paired(a, b); st[(a, b)] = (mu, lo, hi, p, w)
        an = 'Online ECC' if a == 'ECC-online' else 'ECC'
        f.write(f"{an} $-$ {lab_ if a!='ECC-online' else 'batch ECC'} & {mu:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {100*w:.0f}\\% & {('$<$0.001' if p < 1e-3 else f'{p:.3f}')} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
num3 = dict(NRuns=str(len(piv)))
def cis(a, b, key): mu, lo, hi, p, w = st[(a, b)]; num3[key] = f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}]"
cis('ECC', 'MedCons', 'CiMed'); cis('ECC', 'RF-sup', 'CiRf'); cis('ECC', 'VGate*', 'CiVg'); cis('ECC', 'RankW', 'CiRank')
cis('ECC', 'FixedW', 'CiFixed'); cis('ECC', 'VGate-nom', 'CiNom'); cis('ECC-online', 'ECC', 'CiOn')
num3['WinNom'] = f"{100*st[('ECC', 'VGate-nom')][4]:.0f}\\%"
num3.update(SimRankF=fmt(m_('RankW')), SimFixedF=fmt(m_('FixedW')), SimNomF=fmt(m_('VGate-nom')))

# attribution confusion (harvesting: summed over runs; Intel standard and low-voltage-intrinsic variants)
def prf(t):
    EE, EI, IE, II = t['EE'], t['EI'], t['IE'], t['II']
    r = dict(Erec=EE / max(EE + EI, 1), Eprec=EE / max(EE + IE, 1), Irec=II / max(II + IE, 1), Iprec=II / max(II + EI, 1), n=EE + EI + IE + II)
    if 'II_low' in t: r['Ilow'] = t['II_low'] / max(t['II_low'] + t['IE_low'], 1); r['nlow'] = t['II_low'] + t['IE_low']
    return r
def sumtabs(tabs):
    out = {}
    for t in tabs:
        for k, v in t.items(): out[k] = out.get(k, 0) + v
    return out
rows_attr = []
H = [json.load(open(fn)) for fn in glob.glob(f'{R}/sim/*.json')]
if H and 'attr_table' in H[0]['extra']:
    rows_attr.append(('Harvest., ECC', prf(sumtabs([h['extra']['attr_table'] for h in H]))))
    rows_attr.append(('Harvest., online', prf(sumtabs([h['extra']['attr_table_online'] for h in H]))))
if I and 'attr_table' in I[0]:
    rows_attr.append(('Intel, ECC', prf(sumtabs([x['attr_table']['ECC'] for x in I]))))
LV = [json.load(open(fn)) for fn in sorted(glob.glob(f'{R}/intel_lowv_seed*.json'))]
if LV:
    rows_attr.append(('Intel, low-$v$ intr.', prf(sumtabs([x['attr_table']['ECC'] for x in LV]))))
if rows_attr:
    with open(f'{TEX}/tab_attr.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\n\\caption{Cause attribution of correctly flagged faults against the constructed cause labels: precision and recall per cause, and the share of intrinsic faults occurring in low-voltage states (harvesting: $v<2.55$~V, the bias onset; Intel Lab: $v<2.5$~V) that are correctly attributed, with their number}\\label{tab:attr}\n')
        f.write('\\setlength{\\tabcolsep}{2pt}\\footnotesize\n\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{Energy} & \\multicolumn{2}{c}{Intrinsic} & Intr.\\ at low $v$ & \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nSetting & P & R & P & R & correct & $n$ \\\\\n\\midrule\n')
        for name, r in rows_attr:
            low = f"{r['Ilow']:.3f} ({r['nlow']:,})".replace(',', '{,}') if 'Ilow' in r and r['nlow'] > 0 else '--'
            nn = f"{r['n']:,}".replace(',', '{,}')
            f.write(f"{name} & {r['Eprec']:.3f} & {r['Erec']:.3f} & {r['Iprec']:.3f} & {r['Irec']:.3f} & {low} & {nn} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    for name, r in rows_attr:
        key = {'Harvest., ECC': 'Hv', 'Harvest., online': 'HvOn', 'Intel, ECC': 'In', 'Intel, low-$v$ intr.': 'InLow'}[name]
        num3[f'Attr{key}Irec'] = fmt(r['Irec']); num3[f'Attr{key}Erec'] = fmt(r['Erec'])
        if 'Ilow' in r and r['nlow'] > 0: num3[f'Attr{key}Ilow'] = fmt(r['Ilow'])

# robustness
RB = [json.load(open(fn)) for fn in glob.glob(f'{R}/robust/*.json')]
if RB:
    rb = pd.DataFrame([dict(variant=d['variant'], rho=d['rho'], seed=d['seed'], method=k, F1=m['all']['F1'], evfpr=m['event_fpr'], nevfpr=m['nonevent_fpr'])
                       for d in RB for k, m in d['methods'].items()])
    meths = ['MedCons', 'Vote', 'IsoForest', 'RankW', 'FixedW', 'VGate-nom', 'VGate*', 'ECC', 'ECC-online']
    names = {'VGate*': 'VGate* (oracle)', 'VGate-nom': 'VGate (2.4~V)', 'ECC': '\\textbf{ECC}', 'ECC-online': 'ECC online'}
    g = lambda v, m, c='F1': rb[(rb.variant == v) & (rb.method == m)][c].mean()
    with open(f'{TEX}/tab_robust.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\n\\caption{Robustness on the harvesting networks ($\\rho\\in\\{0.8,1,1.3\\}$, 5 seeds): F1 under fault-model mismatch, and F1 and false-alarm rate on healthy readings during genuine regional temperature events}\\label{tab:robust}\n')
        f.write('\\setlength{\\tabcolsep}{3pt}\\footnotesize\n\\begin{tabular}{lcccc}\n\\toprule\n & Stuck & Noise & \\multicolumn{2}{c}{Events} \\\\\n\\cmidrule(lr){2-2}\\cmidrule(lr){3-3}\\cmidrule(lr){4-5}\nMethod & F1 & F1 & F1 & FPR (event) \\\\\n\\midrule\n')
        for m in meths:
            f.write(f"{names.get(m, m)} & {fmt(g('stuck', m))} & {fmt(g('noise', m))} & {fmt(g('events', m))} & {fmt(g('events', m, 'evfpr'))} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    for v in ('stuck', 'noise', 'events'):
        for m, k in (('ECC', 'Ecc'), ('MedCons', 'Med'), ('RankW', 'Rank'), ('FixedW', 'Fixed'), ('VGate*', 'Vg'), ('ECC-online', 'On'), ('Vote', 'Vote')):
            num3[f'Rb{v.capitalize()}{k}'] = fmt(g(v, m))
    for m, k in (('ECC', 'Ecc'), ('MedCons', 'Med'), ('ECC-online', 'On'), ('Vote', 'Vote'), ('IsoForest', 'Iso'), ('VGate*', 'Vg')):
        num3[f'RbEvFpr{k}'] = fmt(g('events', m, 'evfpr')); num3[f'RbNevFpr{k}'] = fmt(g('events', m, 'nevfpr'))
    num3['RbEnergyStuck'] = f"{100*np.mean([d['energy'] for d in RB if d['variant']=='stuck']):.1f}\\%"
    num3['RbEnergyNoise'] = f"{100*np.mean([d['energy'] for d in RB if d['variant']=='noise']):.1f}\\%"
with open(f'{TEX}/numbers.tex', 'a') as f:
    for k, v in num3.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(num3)
