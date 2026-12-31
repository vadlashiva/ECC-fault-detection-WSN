from sim2 import *; import json,itertools; from multiprocessing import Pool
RS=[(r,s) for r in(.8,1.,1.3) for s in range(5)]
def core(d,start=144,ntrain=720):
    S,tr,va=prep(d,ntrain,start); o,V,l=d['o'],d['V'],d['lab']
    f,a,sc,tm,W=ecc(o,V,S,tr); R={'ECC':f,'MedCons':median_consensus(o,V,S),'Vote':majority_vote(o,V,S),'noTrust':run_consensus(o,V,S,None,W,True)[0],'VGate-nom':voltage_gate(o,V,S,tr,2.4)}
    best=max((voltage_gate(o,V,S,tr,g) for g in np.arange(2.3,2.61,.05)),key=lambda q:metrics(q,l,va)['F1']); R['VGate*']=best
    return {k:{m:float(metrics(v,l,va)[m]) for m in('F1','P','R','FPR')} for k,v in R.items()}
conds=[('base',{})]+[('lag%gh'%(L/6),dict(lag=L)) for L in(6,18,36)]+[('q%g'%q,dict(q=q)) for q in(.25,.5,.75,1.)]+[('cop%g'%c,dict(cop=c)) for c in(0.,.2,.5,.8)]+[('nm%g'%n,dict(nonmono=n)) for n in(.1,.25,.5)]
extra=[('contam%g'%c,dict(contam=c)) for c in(0.,.1,.2,.3,.4)]+[('train%gd'%t,dict()) for t in(1,2,3,5,7)]+[('vn%g'%s,{}) for s in(.02,.05,.1)]
def job(a):
    (nm,kw),(r,s)=a; d=sim(r,s,**kw)
    if nm.startswith('vn'): d['V']=d['V']+np.random.default_rng(s).normal(0,float(nm[2:]),d['V'].shape)
    if nm.startswith('contam'): m=core(d,720)
    elif nm.startswith('train'): m=core(d,1008,int(nm[5:-1])*144)
    else: m=core(d)
    va=(d['lab']>=0); return dict(cond=nm,rho=r,seed=s,cc=float((d['lab'][va]==1).mean()),m=m)
if __name__=='__main__':
    d=sim(1.,0); from harvest_sim import simulate; o=simulate(Xt,G,rho0=1.,seed=0,th_sd=.04); assert np.allclose(d['o'],o[0],equal_nan=True) and (d['lab']==o[2]).all(); print('sim identical to original')
    with Pool(2) as p: out=p.map(job,list(itertools.product(conds+extra,RS)),chunksize=1)
    json.dump(out,open('out/e1.json','w'))
    rows=[dict(cond=x['cond'],cc=x['cc'],**{k:v['F1'] for k,v in x['m'].items()},FPR_E=x['m']['ECC']['FPR'],FPR_M=x['m']['MedCons']['FPR']) for x in out]
    print(pd.DataFrame(rows).groupby('cond',sort=False).mean().round(3).to_string())
