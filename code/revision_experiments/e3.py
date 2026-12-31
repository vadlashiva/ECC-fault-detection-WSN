from sim2 import *; import json; from intel_labels import build_labels
X=pd.read_pickle('data/intel/intel5m_X.pkl'); Vd=pd.read_pickle('data/intel/intel5m_V.pkl')
loc=pd.read_csv('data/intel/mote_locs.txt',sep=r'\s+',header=None,names=['m','x','y']).set_index('m'); P=loc.loc[X.columns].values
out={}
for seed in(0,1):
    x=X.values.copy(); v=Vd.values.copy(); lab,ref,tau=build_labels(x,v,P); rng=np.random.default_rng(seed)
    inject_intrinsic(x,None,lab,rng,rate=.03,bph=12,allow=(v>=2.5)&(lab==0)); T,N=x.shape; O={}
    for days in((10,3,5,7,14) if seed==0 else (10,)):
        tr=np.zeros(T,bool); tr[:days*288]=True; S=setup(x,tr,k=6,lo=0,hi=50); va=lab>=0; va[:288]=False; inr=va&(x>=0)&(x<=50)
        f,ae,sc,tm,W=ecc(x,v,S,tr); mm=metrics(f,lab,inr); O['ECC_train%d'%days]=[mm['F1'],mm['R'],mm['FPR'],float(tm.pi(np.array([2.30]))[0]),float(tm.pi(np.array([2.35]))[0]),float(tm.pi(np.array([2.45]))[0])]
        if days==10:
            keep=(f,sc,tm,W,S,tr); q=(v>=2.5)&~np.isnan(x)&tr[:,None]; O['wellcharged_per_node']=[int(np.min(q.sum(0))),float(np.median(q.sum(0))),int(np.max(q.sum(0)))]
    f,sc,tm,W,S,tr=keep; nt,snt,_=run_consensus(x,v,S,None,W,True); share=tm.energy_share(v)>.5; post=share&(tm.posterior(sc,v)>.5); vo=majority_vote(x,v,S); tw=np.nan_to_num(tm.trust(v))
    def row(ff):
        a=metrics(ff,lab,inr); return dict(F1=a['F1'],P=a['P'],R=a['R'],FPR=a['FPR'],Renergy=float(ff[inr&(lab==1)].mean()),Rintr=float(ff[inr&(lab==2)].mean()),FPRlowV=float(ff[inr&(lab==0)&(v<2.45)].mean()),FPRhiV=float(ff[inr&(lab==0)&(v>=2.45)].mean()))
    rules={'ECC':f,'noTrust':nt,'ECC-noPost':np.abs(sc)>4,'Vote':vo,'tVote':vote_w(x,S,tw),'tVote+post':vote_w(x,S,tw)|post,'MedCons':median_consensus(x,v,S)}
    O['rules']={k:row(z) for k,z in rules.items()}; O['n']=dict(energy=int((inr&(lab==1)).sum()),intr=int((inr&(lab==2)).sum()),lowV_healthy=int((inr&(lab==0)&(v<2.45)).sum()),hiV=int((inr&(lab==0)&(v>=2.45)).sum()))
    for kp in(5,6,7,8,10):
        a=run_consensus(x,v,S,tm.trust,W,True,kp)[0]; b=run_consensus(x,v,S,None,W,True,kp)[0]; c=majority_vote(x,v,S,kp); dd=vote_w(x,S,tw,kp); O['k%d'%kp]={'ECC':row(a|post),'noTrust':row(b),'Vote':row(c),'tVote':row(dd)}
    # threshold-free ranking of in-range readings
    from sklearn.metrics import average_precision_score,roc_auc_score
    y=lab[inr]>0; O['AP']={k:float(average_precision_score(y,np.nan_to_num(np.abs(z[inr]),nan=0.))) for k,z in(('ECC',sc),('noTrust',snt))}
    # common-cause structure without any voltage in the label
    if seed==0:
        x0=X.values; oor=(x0<0)|(x0>50); ob=~np.isnan(x0); fr=oor.sum(1)/np.maximum(ob.sum(1),1); O['volt_free_majority_bins']=float((fr[ob.sum(1)>=5]>.5).mean())
        # reference chosen by time only: deviation from own-hour network median of plausible readings is not voltage based
        bins=np.arange(2.0,2.81,.05); O['curve']=[(float(b),int(q.sum()),float(oor[q].mean()),float(1-tm.trust(np.array([b+.025]))[0])) for b in bins for q in[ob&(v>=b)&(v<b+.05)] if q.sum()>50]
    out[seed]=O; print(json.dumps(O,indent=None,default=float),flush=True)
json.dump(out,open('out/e3.json','w'),default=float)
