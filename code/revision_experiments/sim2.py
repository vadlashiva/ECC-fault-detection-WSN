import sys; sys.path.insert(0,'.')
import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from scipy.stats import norm
from harvest_sim import clean_truth,assign_solar,inject_intrinsic,add_events
from detectors import *; from evaluate import *
D='data/sensorscope/stb10m_'
Xt=clean_truth(pd.read_pickle(D+'T.pkl')); G,_=assign_solar(Xt,pd.read_pickle(D+'S.pkl'))
def sim(rho0,seed,th_sd=.04,lag=0,q=0.,cop=None,nonmono=0.,events=False,contam=0.):
    """Same draws, in the same order, as harvest_sim.simulate; extras use separate generators.
    lag: fault law driven by voltage `lag` steps ago. q: share of common-cause faults replaced by regional
    voltage-unrelated ones. cop: conditional correlation of erratic faults given voltage (marginals unchanged),
    with coherent in-range deviations. nonmono: share of nodes that also fail at high voltage.
    contam: share of training-window readings made faulty."""
    rng=np.random.default_rng(seed); r2=np.random.default_rng(seed+9000)
    T,N=Xt.shape; x=Xt.values.copy(); g=G.values
    ev=add_events(x,Xt,seed) if events else np.zeros(x.shape,bool)
    P=rng.uniform(.6e-3,1.2e-3,N); C=rng.uniform(20,50,N); sh=rng.uniform(.6,1,N)
    mg=g.mean(0)*sh+1e-9; rho=rho0*rng.uniform(.75,1.25,N); kh=rho*P/mg
    dth=rng.normal(0,th_sd,N); tb=2.55+dth; te=2.36+dth+rng.normal(0,.01,N); kap=rng.uniform(15,40,N)
    V=np.zeros((T,N)); E=.5*C*rng.uniform(2.8,3.3,N)**2; on=np.ones(N,bool)
    for t in range(T):
        Pl=np.where(on,P*rng.uniform(.85,1.15,N),2e-5)
        E=np.clip(E+(kh*g[t]*sh-Pl)*600.,0,.5*C*3.3**2); v=np.sqrt(2*E/C); on=np.where(on,v>2.1,v>2.6); V[t]=v
    st=np.ones(N,bool); off=np.zeros((T,N),bool)
    for t in range(T): st=np.where(st,V[t]>2.1,V[t]>2.6); off[t]=~st
    Vf=V.copy()
    if lag: Vf=np.vstack([np.repeat(V[:1],lag,0),V[:-lag]])
    def law(Vf,U,sat,val):
        bias=kap*np.clip(tb-Vf,0,None); o=x+bias; lab=(bias>=1.5).astype(np.int8)
        err=U<1/(1+np.exp((Vf-(te-.08))/.025)); o=np.where(err,np.where(sat,rngsat,val),o); lab[err]=1; return o,lab,bias
    U=rng.random((T,N)); sat=rng.random((T,N))<.5; rngsat=rng.uniform(100,125,(T,N)); val=rng.uniform(-20,30,(T,N))
    if cop is not None:
        z=r2.normal(size=(T,1)); U=norm.cdf(np.sqrt(cop)*z+np.sqrt(1-cop)*r2.normal(size=(T,N)))
        sat=np.zeros((T,N),bool); val=x+r2.choice([-1,1],(T,1))*r2.uniform(3,10,(T,1))+r2.normal(0,.5,(T,N))
    if q>0:
        _,l0,_=law(Vf,U,sat,val); n0=(l0==1)&~off&~np.isnan(x)
        sup=np.repeat(r2.random(T//36+1)<q,36)[:T]; Vf=np.where(sup[:,None],3.3,Vf); need=n0[sup].sum()
    o,lab,bias=law(Vf,U,sat,val)
    if q>0:
        Cc=np.nan_to_num(pd.DataFrame(Xt.values[:720]).corr().values,nan=-1.); np.fill_diagonal(Cc,2); got=0; tries=0
        while got<need and tries<3000:
            tries+=1; c=r2.integers(N); grp=np.argsort(-Cc[c])[:r2.integers(6,13)]; t0=r2.integers(144,T-80); L=r2.integers(18,72)
            s=r2.choice([-1,1])*r2.uniform(2.5,7)
            for i in grp:
                m=np.arange(t0,t0+L); m=m[(lab[m,i]==0)&~off[m,i]&~np.isnan(x[m,i])]; o[m,i]+=s*r2.uniform(.8,1.2); lab[m,i]=1; got+=len(m)
    if nonmono>0:
        w=r2.permutation(N)[:int(round(nonmono*N))]; hb=np.zeros((T,N)); hb[:,w]=kap[w]*np.clip(V[:,w]-3.1,0,None)
        o=o+hb; lab[(hb>=1.5)&(lab==0)]=1
    kinds=inject_intrinsic(o,x+bias,lab,rng,.03,bph=6)
    if contam>0:
        tot=contam*720*N; got=0
        while got<tot:
            i=r2.integers(N); t0=r2.integers(0,700); L=min(r2.integers(36,288),720-t0); m=np.arange(t0,t0+L); m=m[lab[m,i]==0]
            o[m,i]+=r2.choice([-1,1])*r2.uniform(2.5,8); lab[m,i]=2; got+=len(m)
    o[off]=np.nan; lab[off]=-1; o[np.isnan(x)]=np.nan; lab[np.isnan(x)]=-1
    return dict(o=o,V=V,lab=lab,truth=x,event=ev,kinds=kinds,tb=tb)
def prep(d,ntrain=720,start=144):
    T=len(d['o']); tr=np.zeros(T,bool); tr[:ntrain]=True; S=setup(d['o'],tr,k=6,lo=-30,hi=35)
    va=(d['lab']>=0)&~np.isnan(d['o']); va[:start]=False; return S,tr,va
def vote_w(X,S,w,kappa=4.):
    nb,b,sig=S['nb'],S['b'],S['sig']; obs=~np.isnan(X); inr=obs&(X>=S['lo'])&(X<=S['hi']); xn=np.where(inr,X,np.nan)
    d=np.abs(xn[:,:,None]-xn[:,nb]-b[None]); thr=kappa*np.sqrt(sig[:,None]**2+sig[nb]**2); ok=~np.isnan(d)
    W=np.where(ok,w[:,nb],0.); fr=np.sum(W*(d>thr[None]),2)/np.maximum(W.sum(2),1e-9)
    return (obs&~inr)|(inr&(fr>.5)&(W.sum(2)>=1.0))
