import json,numpy as np,pandas as pd,os
O='revision_experiments/results/'; T='tex/'; J=lambda f:json.load(open(O+f)); f3=lambda x:f'{x:.3f}'; N={}
th=lambda n:f'{int(n):,}'.replace(',','{,}')
def tab(fn,cap,lab,cols,head,rows,sep='3pt',star=False):
    s='*' if star else ''
    open(T+fn,'w').write(f'\\begin{{table{s}}}[t]\n\\centering\n\\caption{{{cap}}}\\label{{{lab}}}\n\\setlength{{\\tabcolsep}}{{{sep}}}\\footnotesize\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\n\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n'+f'\\end{{table{s}}}\n')
# ---- stress
E1=J('e1.json'); F=pd.DataFrame([dict(c=x['cond'],r=x['rho'],s=x['seed'],**{k:v['F1'] for k,v in x['m'].items()}) for x in E1]); A=F.groupby('c').mean(numeric_only=True)
E2=J('e2.json'); 
def row(l,c): a=A.loc[c]; return f"{l} & {f3(a.ECC)} & {f3(a.noTrust)} & {f3(a.MedCons)} & {f3(a['VGate-nom'])} \\\\"
g=lambda t:f'\\multicolumn{{5}}{{l}}{{\\emph{{{t}}}}} \\\\'
R=[row('Faults follow voltage','base'),g('Delay of the fault law'),row('\\quad 1 h','lag1h'),row('\\quad 3 h','lag3h'),row('\\quad 6 h','lag6h'),
 g('Common-cause faults unrelated to voltage')]+[row(f'\\quad {int(q*100)}\\%','q%g'%q) for q in(.25,.5,.75,1.)]+[g('Nodes that also fail at high voltage')]+[row(f'\\quad {int(q*100)}\\%','nm%g'%q) for q in(.1,.25,.5)]+[g('Voltage noise (standard deviation)')]+[row(f'\\quad {q:.2f}~V','vn%g'%q) for q in(.02,.05,.1)]+[g('Faulty readings added to the training window$^{a}$')]+[row(f'\\quad {int(q*100)}\\%','contam%g'%q) for q in(0.,.1,.2,.3,.4)]+[g('Length of the training window$^{b}$')]+[row(f"\\quad {q} day{'s' if q>1 else ''}",'train%dd'%q) for q in(1,2,3,5,7)]
tab('tab_stress.tex','Stress tests on the harvesting networks: mean F1 over 15 runs per row','tab:stress','lcccc','Condition & ECC & \\makecell{ECC w/o\\\\trust} & MedCons & \\makecell{VGate\\\\(2.4~V)} \\\\',R)
s=open(T+'tab_stress.tex').read().replace('\\end{tabular}\n','\\end{tabular}\n\n\\vspace{2pt}\\parbox{\\columnwidth}{\\scriptsize $^{a}$Scored after day 5. $^{b}$Scored after day 7.}\n'); open(T+'tab_stress.tex','w').write(s)
nm={'base':'Base','lag3h':'LagB','lag6h':'LagC','q0.25':'QA','q0.5':'QB','q1':'QD','vn0.05':'VnB','vn0.1':'VnC','contam0':'CoZ','contam0.4':'CoD','nm0.5':'NmC','train1d':'TrA','train5d':'TrE','train7d':'TrG'}
for c,k in nm.items():
    for m,u in(('ECC','Ecc'),('MedCons','Med'),('noTrust','Nt'),('VGate-nom','Vg')): N[f'St{k}{u}']=f3(A.loc[c,m])
w=lambda c,m='MedCons':int((F[F.c==c].ECC>F[F.c==c][m]).sum())
print('wins vs Med',{c:w(c) for c in A.index}); print('wins vs gate',{c:w(c,'VGate-nom') for c in A.index}); N['StNmCWins']=str(w('nm0.5')); print(A.round(3).to_string())
# ---- mis-calibration, missing voltage
mis=pd.DataFrame([{a:b['F1'] for a,b in e['mis'].items()} for e in E2]).mean(); mf=pd.DataFrame([{a:b['FPR'] for a,b in e['mis'].items()} for e in E2]).mean(); print(mis.round(3).to_dict(),mf.round(3).to_dict())
for k,c in(('Z','0'),('Ma','shift-0.1'),('Mb','shift-0.05'),('Pa','shift+0.05'),('Pb','shift+0.1')): N['Mis'+k]=f3(mis[c]); N['MisF'+k]=f3(mf[c])
N['MisR']=f3(min(mis[c] for c in mis.index if c.startswith('rand')))
mv={p:[np.mean([e['missing'][p][m]['F1'] for e in E2]) for m in('proxy','neutral')] for p in E2[0]['missing']}; print(mv)
tab('tab_missing.tex','Nodes without a voltage reading: mean F1 over 15 runs','tab:missing','lccccc','Nodes without voltage & 0\\% & 25\\% & 50\\% & 75\\% & 100\\% \\\\',['Borrowed median voltage & '+' & '.join(f3(v[0]) for v in mv.values())+' \\\\','Average trust instead & '+' & '.join(f3(v[1]) for v in mv.values())+' \\\\'])
N['MvHalfKeep']=f"{100*(mv['0.5'][0]-mv['1'][0])/(mv['0'][0]-mv['1'][0]):.0f}\\%"; N['MvHalf']=f3(mv['0.5'][0]); N['MvAll']=f3(mv['1'][0])
# ---- theory
t=pd.DataFrame([{k:v for k,v in q.items() if k!='cal'} for e in E2 for q in e['theory']]).groupby('tag').mean(numeric_only=True); print(t.round(4).to_string())
rows=[]
for l,c in(('0\\%','base'),('25\\%','q0.25'),('50\\%','q0.5'),('100\\%','q1')): a=t.loc[c]; rows.append(f"{l} & {a.r:.2f} & {f3(a.obs)} & {f3(a.exact)} & {f3(a.hoeff)} & {f3(a.cantr)} \\\\")
tab('tab_corr.tex','Loss of the healthy weighted majority when common causes are not explained by voltage: observed rate, exact probability under (A1), and bounds (means over 15 runs)','tab:corr','lccccc','\\makecell[l]{Unrelated\\\\faults} & \\makecell{Est.\\\\$r$} & Observed & \\makecell{Exact\\\\(A1)} & \\makecell{Bound\\\\\\eqref{eq:bound}} & \\makecell{Bound\\\\\\eqref{eq:cantelli}} \\\\',rows)
N.update(ThObs=f3(t.obs['base']),ThExact=f3(t.exact['base']),ThHoeff=f3(t.hoeff['base']),ThObsD=f3(t.obs['q1']),ThRatio=f"{t.obs['q1']/t.obs['base']:.1f}",ThObsB=f3(t.obs['q0.5']))
bad=[]
for tag in('base','q0.25','q0.5','q1'):
  for b in('hoeff','cantr','exact'):
    a=np.array([q['cal'][b] for e in E2 for q in e['theory'] if q['tag']==tag]).sum(0); x=[(int(n),round(s/max(n,1),3),round(f/max(n,1),3)) for n,s,f in a]; print(tag,b,x)
    if b=='exact' and tag=='base': N['ExHiObs']=f'{x[-1][2]:.2f}'; N['ExHiPred']=f'{x[-1][1]:.2f}'
# ---- attribution
att={a:{k:np.sum([e['att'][a][k] for e in E2],0) for k in('E','I','Ilow','Elow')} for a in E2[0]['att']}; print(att)
rows=[]
for l,k in(('Energy','E'),('Intrinsic, all','I'),('Intrinsic, $v<2.55$~V','Ilow')):
    a,b=att['orig'][k],att['rec12h'][k]; rows+= [f"{l} & voltage only & {th(a[0])} & {th(a[1])} & -- \\\\",f" & with check & {th(b[0])} & {th(b[1])} & {th(b[2])} \\\\"]
tab('tab_conf.tex','Harvesting networks: attributed cause of correctly flagged faults, before and after the check on well-charged readings (counts over 15 runs)','tab:conf','llccc','Constructed cause & Attribution & Energy & Intrinsic & Uncertain \\\\',rows)
o,c=att['orig'],att['rec12h']; N.update(AtLowA=f"{100*o['Ilow'][0]/sum(o['Ilow']):.0f}\\%",AtLowB=f"{100*c['Ilow'][0]/sum(c['Ilow']):.0f}\\%",AtEun=f"{100*c['E'][2]/sum(c['E']):.0f}\\%",AtEin=f"{100*c['E'][1]/sum(c['E']):.0f}\\%")
# ---- events
ev=pd.DataFrame([dict(m=k,**v) for e in E2 for k,v in e['events'].items()]).groupby('m').mean(); print(ev.round(3).to_string())
rows=[f"{l} & {f3(ev.evfpr[k])} & {f3(ev.nev[k])} & {f3(ev.F1[k])} & {f3(ev.Rintr[k])} & {f3(ev.Rener[k])} \\\\" for l,k in(('MedCons','MedCons'),('Vote','Vote'),('ECC','ECC'),('ECC, event rule','ECC+event m=2'))]
tab('tab_events.tex','Genuine regional events: false-alarm rate on event readings and elsewhere, F1, and recall by cause (15 runs)','tab:events','lccccc',' & \\multicolumn{2}{c}{False alarms} & & \\multicolumn{2}{c}{Recall} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\nMethod & events & other & F1 & intrinsic & energy \\\\',rows)
q=[[np.mean([e['evq']['1'][i][k] for e in E2]) for k in('F1','R')] for i in(0,1)]; print('evq1',q,'prec',ev.prec_event['ECC+event m=2'])
N.update(EvA=f3(ev.evfpr['ECC']),EvB=f3(ev.evfpr['ECC+event m=2']),EvFa=f3(ev.F1['ECC']),EvFb=f3(ev.F1['ECC+event m=2']),EvPrec=f"{100*ev.prec_event['ECC+event m=2']:.0f}\\%",EvRa=f3(q[0][1]),EvRb=f3(q[1][1]))
# ---- intel decomposition
I=J('e3.json'); d=pd.DataFrame([dict(m=k,**v) for s in I for k,v in I[s]['rules'].items()]).groupby('m').mean(); print(d.round(3).to_string()); print({k:v for k,v in I['0'].items() if 'train' in k or 'well' in k or k=='AP'}); print(I['0']['n'],I['1']['n'])
rows=[f"{l} & {f3(d.F1[k])} & {f3(d.Renergy[k])} & {f3(d.Rintr[k])} & {f3(d.FPRlowV[k])} & {f3(d.FPRhiV[k])} \\\\" for l,k in(('Vote','Vote'),('ECC w/o trust','noTrust'),('ECC w/o Bayesian decision','ECC-noPost'),('ECC','ECC'))]
tab('tab_dec.tex','Intel Lab, in-range readings: recall by cause and false-alarm rate by voltage (mean of 2 injection seeds)','tab:dec','lccccc',' & & \\multicolumn{2}{c}{Recall} & \\multicolumn{2}{c}{False alarms} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nMethod & F1 & energy & intr. & ${<}2.45$~V & ${\\ge}2.45$~V \\\\',rows,'2.4pt')
# ---- baselines
if os.path.exists(O+'D4'):
    B=J('e4.json'); b=pd.DataFrame([dict(rho=x['rho'],s=x['seed'],m=k,**v) for x in B for k,v in x['m'].items()]); b['F1oracle']=b.F1oracle.astype(float); pv=b.pivot_table(index='m',columns='rho',values='F1'); print(pv.round(3).to_string()); mm=b.groupby('m')[['F1','F1oracle','FPR','FPRmaj']].mean(); print(mm.round(3).to_string())
    W=b.pivot_table(index=['rho','s'],columns='m',values='F1'); oth=[c for c in W if c!='ECC']; print('ECC best',(W.ECC>W[oth].max(1)).groupby('rho').sum().to_dict()); print('dae>ecc',(W['DAE+V']>W.ECC).groupby('rho').sum().to_dict())
    rows=[f"{l} & "+' & '.join((f'\\textbf{{{f3(v)}}}' if abs(v-pv[c].max())<1e-9 else f3(v)) for c,v in pv.loc[k].items())+f" & {f3(mm.F1[k])} & {'--' if k=='ECC' else f3(mm.F1oracle[k])} \\\\" for l,k in(('Denoising autoencoder','DAE+V'),('Isolation forest','IsoForest+V'),('Graph attention','STGAT+V'),('Graph deviation net.','GDN+V'),('\\textbf{ECC (ours)}','ECC'))]
    tab('tab_base.tex','Unsupervised baselines with the same voltage input as ECC, harvesting networks with $\\sigma_\\theta=0.04$~V: F1 (5 seeds per $\\rho$); last column: best threshold chosen with labels','tab:base','lcccccc',' & \\multicolumn{4}{c}{F1 at $\\rho=$} & & Best \\\\\nMethod & 0.8 & 1 & 1.3 & 2 & Mean & thr. \\\\',rows,'2.6pt')
    N.update(BsEccTwo=f3(pv.loc['ECC',2.0]),BsDaeTwo=f3(pv.loc['DAE+V',2.0]),BsEccM=f3(mm.F1['ECC']),BsDaeM=f3(mm.F1['DAE+V']))
P=pd.read_csv(T+'pib.csv').pib.mean(); rt=8*(1-P)*(1-2*P); N.update(PiFloor=f'{P:.2f}',RatioTol=f'{rt:.1f}',FracTol=f'{100*rt/(1+rt):.0f}\\%')
num={l.split('}{')[0].split('\\')[-1]:l.split('}{',1)[1].rstrip()[:-1] for l in open('tex/numbers.tex')}
N['IntelTauLow']=f"{1-float(num['IntelPiA']):.2f}"; N['IntelVoteFin']=f3(d.F1['Vote'])
open(T+'numbers_rev.tex','w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in N.items())); print(N)
open(T+'numbers_rev.tex','a').write(r'''\newcommand{\BaseText}{ECC is best at $\rho=0.8$, 1.0 and 1.3 in all 15 runs. The denoising autoencoder is better at $\rho=2.0$ in all five runs (\BsDaeTwo\ against \BsEccTwo); energy faults are rare there, so there is little for energy trust to correct. Even with the best threshold chosen with labels, no baseline reaches the mean F1 of ECC (\BsEccM). The short records (about 4{,}100 steps) limit the graph models, and larger or tuned networks may do better.}
''')
