from sim2 import *; import json,itertools,copy; from multiprocessing import Pool
RS=[(r,s) for r in(.8,1.,1.3) for s in range(5)]
combos=np.array(list(itertools.product([0,1],repeat=6)))
def finish(o,V,S,tm,W,trust):
    fl,sc,rf=run_consensus(o,V,S,trust,W,True); return fl|((tm.energy_share(V)>.5)&(tm.posterior(sc,V)>.5)),sc
def M(f,l,va): return {k:float(v) for k,v in metrics(f,l,va).items()}
def theory(d,S,tm,tag):
    o,V,l=d['o'],d['V'],d['lab']; nb=S['nb']; rep=(l>=0)&~np.isnan(o)&(o>=-30)&(o<=35); z=(l>0).astype(float)
    ta=np.nan_to_num(tm.trust(V))*rep; pi=np.nan_to_num(tm.pi(V),nan=1.); TA=ta[:,nb]; PI=pi[:,nb]; Z=z[:,nb]
    ok=(rep[:,nb].sum(2)>=3)&(l>=0); ok[:144]=False
    TA,PI,Z=TA[ok],PI[ok],Z[ok]; m=(TA*(1-2*Z)).sum(1)<=0; mu=(TA*(1-2*PI)).sum(1); s2=(TA**2).sum(1)
    H=np.where(mu>0,np.exp(-mu**2/np.maximum(2*s2,1e-12)),1.)
    sd=TA*np.sqrt(PI*(1-PI)); v0=4*(sd**2).sum(1); cr=4*(sd.sum(1)**2-(sd**2).sum(1))
    # residual correlation of neighbour fault indicators given voltage, weighted as in the variance of the margin
    e=(Z-PI)*TA; num=(e.sum(1)**2-(e**2).sum(1)).sum(); r=float(num/max((sd.sum(1)**2-(sd**2).sum(1)).sum(),1e-9))
    can=lambda rr:np.where(mu>0,(v0+rr*cr)/(v0+rr*cr+mu**2),1.)
    ex=np.zeros(len(mu))
    for c in combos: ex+=np.prod(np.where(c,PI,1-PI),1)*((TA*(1-2*c)).sum(1)<=0)
    C0,C1=can(0.),can(min(max(r,0),1.)); bins=[0,.05,.1,.2,.4,.7,.999]
    cal={}
    for nm,B in(('hoeff',H),('cant0',C0),('cantr',C1),('exact',ex)):
        cal[nm]=[(int(q.sum()),float(B[q].sum()),float(m[q].sum())) for lo,hi in zip(bins[:-1],bins[1:]) for q in[(B>=lo)&(B<hi)]]
    return dict(tag=tag,obs=float(m.mean()),hoeff=float(H.mean()),cant0=float(C0.mean()),cantr=float(C1.mean()),exact=float(ex.mean()),r=r,n=len(mu),cal=cal)
def job(a):
    r,s=a; out=dict(rho=r,seed=s); d=sim(r,s); S,tr,va=prep(d); o,V,l=d['o'],d['V'],d['lab']; f,ae,sc,tm,W=ecc(o,V,S,tr); T,N=o.shape
    # theory under rising conditional correlation
    out['theory']=[theory(d,S,tm,'base')]
    for c in(0.,.2,.5,.8):
        dc=sim(r,s,cop=c); Sc,trc,_=prep(dc); tmc=ecc(dc['o'],dc['V'],Sc,trc)[3]; out['theory'].append(theory(dc,Sc,tmc,'cop%g'%c))
    for c in(.25,.5,1.):
        dc=sim(r,s,q=c); Sc,trc,_=prep(dc); tmc=ecc(dc['o'],dc['V'],Sc,trc)[3]; out['theory'].append(theory(dc,Sc,tmc,'q%g'%c))
    # trust miscalibration
    mis={'0':M(f,l,va)}; g=np.random.default_rng(s)
    for dv in(-.1,-.05,.05,.1):
        t2=copy.copy(tm); t2.vg=tm.vg+dv; mis['shift%+g'%dv]=M(finish(o,V,S,t2,W,t2.trust)[0],l,va)
    for dl in(.1,.2,.4): mis['rand%g'%dl]=M(finish(o,V,S,tm,W,lambda v:np.clip(tm.trust(v)+g.uniform(-dl,dl,N),0,1))[0],l,va)
    out['mis']=mis
    # nodes without a voltage channel
    mv={}; perm=g.permutation(N)
    for p in(0,.25,.5,.75,1.):
        no=perm[:int(round(p*N))]; V2=V.copy(); V2[:,no]=np.nan
        if p==1: ff=run_consensus(o,V,S,None,W,True)[0]; mv['1']=dict(proxy=M(ff,l,va),neutral=M(ff,l,va)); continue
        Vp=np.where(np.isnan(V2),np.nanmedian(np.where(np.isnan(o),np.nan,V2),1)[:,None],V2)
        Vp=np.where(np.isnan(Vp),np.nanmedian(V2,1)[:,None],Vp); fp=ecc(o,Vp,S,tr)[0]
        t3=EnergyTrust().fit(sc*np.where(np.isnan(V2),np.nan,1),V2)
        fn=finish(o,V2,S,t3,W,lambda v:np.where(np.isnan(v),np.nanmean(np.r_[t3.trust(v),1.]),t3.trust(v)))[0]
        mv['%g'%p]=dict(proxy=M(fp,l,va),neutral=M(fn,l,va))
    out['missing']=mv
    # attribution: confusion, abstention, recovery check
    risk=tm.energy_share(V)>.5; e=va&f&(l>0); E,I=l==1,l==2
    def rec(H):
        # flagged rate among the node's own well-charged readings within +-H steps
        w=(~risk)&~np.isnan(o); cs=lambda q:np.vstack([np.zeros((1,N)),np.cumsum(q,0)]); a_,b_=cs(w),cs(w&f)
        hi=np.minimum(np.arange(T)+H+1,T); lo=np.maximum(np.arange(T)-H,0); n=a_[hi]-a_[lo]; return n,np.where(n>0,(b_[hi]-b_[lo])/np.maximum(n,1),np.nan)
    att={}
    def tab(nm,en,un):
        q=lambda m:[int((e&m&en&~un).sum()),int((e&m&~en&~un).sum()),int((e&m&un).sum())]
        lo=V<2.55; att[nm]=dict(E=q(E),I=q(I),Ilow=q(I&lo),Elow=q(E&lo))
    no=np.zeros_like(f); tab('orig',risk,no)
    for H in(36,72):
        n,fr=rec(H); pers=risk&(fr>.5); part=risk&((n<6)|((fr>.2)&(fr<=.5))); tab('rec%dh'%(H//6),risk&~pers,part)
    out['att']=att
    # genuine events: coherent deviation shared by well-charged neighbours
    dv=sim(r,s,events=True); S,tr,va=prep(dv); o,V,l=dv['o'],dv['V'],dv['lab']; f,ae,sc,tm,W=ecc(o,V,S,tr); ev=dv['event']&va&(l==0)
    share=tm.energy_share(V)>.5; res={}
    def add(nm,ff): res[nm]=dict(M(ff,l,va),evfpr=float(ff[ev].mean()),nev=float(ff[va&(l==0)&~dv['event']].mean()),Rintr=float(ff[va&(l==2)].mean()),Rener=float(ff[va&(l==1)].mean()))
    add('ECC',f); add('MedCons',median_consensus(o,V,S)); add('Vote',majority_vote(o,V,S))
    def evrule(o,V,S,tm,f,share,m,K=10,tol=2.):
        inr=(o>=S['lo'])&(o<=S['hi']); xn=np.where(inr&(np.nan_to_num(tm.trust(V))>.5),o,np.nan); nx=S['nbx'][:,:K]
        dd=np.abs(o[:,:,None]-xn[:,nx]-S['bx'][None,:,:K]); return f&~share&inr&((dd<tol*np.sqrt(S['sig'][:,None]**2+S['sig'][nx]**2)).sum(2)>=m)
    for m in(2,3):
        e=evrule(o,V,S,tm,f,share,m); add('ECC+event m=%d'%m,f&~e); res['ECC+event m=%d'%m]['prec_event']=float((ev&e).sum()/max((e&va).sum(),1))
    for q in(0.,1.):
        dq=sim(r,s,q=q); Sq,trq,vq=prep(dq); fq,_,_,tq,_=ecc(dq['o'],dq['V'],Sq,trq); sh=tq.energy_share(dq['V'])>.5; e=evrule(dq['o'],dq['V'],Sq,tq,fq,sh,2)
        out.setdefault('evq',{})['%g'%q]=[M(fq,dq['lab'],vq),M(fq&~e,dq['lab'],vq)]
    out['events']=res
    # decision rules
    d=sim(r,s); S,tr,va=prep(d); o,V,l=d['o'],d['V'],d['lab']; f,ae,sc,tm,W=ecc(o,V,S,tr); tw=np.nan_to_num(tm.trust(V)); post=(tm.energy_share(V)>.5)&(tm.posterior(sc,V)>.5)
    vw=vote_w(o,S,tw); out['rules']={'ECC':M(f,l,va),'Vote':M(majority_vote(o,V,S),l,va),'tVote':M(vw,l,va),'tVote+post':M(vw|post,l,va),'Vote+post':M(majority_vote(o,V,S)|post,l,va)}
    return out
if __name__=='__main__':
    with Pool(2) as p: out=p.map(job,RS,chunksize=1)
    json.dump(out,open('out/e2.json','w')); print('done')
