from sim2 import *; import json,jax,jax.numpy as jnp,time
from sklearn.ensemble import IsolationForest
def clean(o,V,S):
    x=np.where((o<S['lo'])|(o>S['hi']),np.nan,o); mu=np.nanmedian(x[:720],0); sd=np.nanstd(x[:720]); z=(x-mu)/sd
    m=~np.isnan(z); zf=pd.DataFrame(z).ffill().fillna(0).values; return z,zf,m,(np.nan_to_num(V,nan=2.)-2.6)/.35,sd
def adam(loss,p,data,n,steps,bs,key,lr=3e-3):
    tm=jax.tree_util.tree_map; m=tm(jnp.zeros_like,p); v=tm(jnp.zeros_like,p)
    @jax.jit
    def step(p,m,v,i,k):
        k1,k2=jax.random.split(k); idx=jax.random.randint(k1,(bs,),0,n); g=jax.grad(loss)(p,tuple(d[idx] for d in data),k2)
        m=tm(lambda a,b:.9*a+.1*b,m,g); v=tm(lambda a,b:.999*a+.001*b*b,v,g); lrt=lr*.5*(1+jnp.cos(jnp.pi*i/steps))
        p=tm(lambda q,a,b:q-lrt*(a/(1-.9**(i+1)))/(jnp.sqrt(b/(1-.999**(i+1)))+1e-8),p,m,v); return p,m,v
    for i in range(steps): key,k=jax.random.split(key); p,m,v=step(p,m,v,i,k)
    return p
def dense(k,a,b): return dict(w=jax.random.normal(k,(a,b))*np.sqrt(2/(a+b)),b=jnp.zeros(b))
ap=lambda l,x:x@l['w']+l['b']; hub=lambda e:jnp.where(jnp.abs(e)<.1,5*e*e,jnp.abs(e)-.05)
def dae(z,zf,m,Vn,seed,steps=3000):
    T,N=z.shape; X=jnp.array(np.hstack([zf*m,Vn])); Mk=jnp.array(m.astype(float)); Z=jnp.array(np.nan_to_num(z)); ks=jax.random.split(jax.random.PRNGKey(seed),5)
    p=[dense(ks[0],2*N,48),dense(ks[1],48,10),dense(ks[2],10,48),dense(ks[3],48,N)]
    f=lambda p,x:ap(p[3],jnp.tanh(ap(p[2],jnp.tanh(ap(p[1],jnp.tanh(ap(p[0],x)))))))
    def loss(p,d,k): x,mk,y=d; dr=jax.random.bernoulli(k,.8,mk.shape); return (hub(f(p,jnp.concatenate([x[:,:N]*dr,x[:,N:]],1))-y)*mk).sum()/mk.sum()
    p=adam(loss,p,(X,Mk,Z),T,steps,256,ks[4]); return np.array(f(p,X))
def graph(z,zf,m,Vn,nb,seed,current,steps=2500,L=6,H=24):
    """graph attention over k neighbours with node embeddings. current=False: GDN-style forecast from lags only.
    current=True: neighbours' present readings are also given (masked-node reconstruction). Attention sees every neighbour's voltage."""
    T,N=z.shape; k=nb.shape[1]; lag=np.stack([np.vstack([np.repeat(zf[:1],l,0),zf[:-l]]) for l in range(1,L+1)],-1)
    own=jnp.array(lag); nf=np.concatenate([lag[:,nb],Vn[:,nb][...,None],m[:,nb][...,None]]+([(zf*m)[:,nb][...,None]] if current else []),-1); nf=jnp.array(nf,dtype=jnp.float32)
    Mk=jnp.array(m.astype(float)); Z=jnp.array(np.nan_to_num(z)); F=nf.shape[-1]; ks=jax.random.split(jax.random.PRNGKey(seed),9); E=8
    p=dict(e=jax.random.normal(ks[0],(N,E))*.3,a1=dense(ks[1],F+2*E,H),a2=dense(ks[2],H,1),v1=dense(ks[3],F+2*E,H),v2=dense(ks[4],H,H),o1=dense(ks[5],H+L+E,H),o2=dense(ks[6],H,1))
    def f(p,ow,nf):
        B=ow.shape[0]; ei=jnp.broadcast_to(p['e'][None,:,None],(B,N,k,E)); ej=jnp.broadcast_to(p['e'][nb][None],(B,N,k,E)); h=jnp.concatenate([nf,ei,ej],-1)
        a=jax.nn.softmax(ap(p['a2'],jax.nn.leaky_relu(ap(p['a1'],h)))[...,0],-1); g=(a[...,None]*ap(p['v2'],jax.nn.relu(ap(p['v1'],h)))).sum(2)
        h2=jnp.concatenate([g,ow,jnp.broadcast_to(p['e'][None],(B,N,E))],-1); return ap(p['o2'],jax.nn.relu(ap(p['o1'],h2)))[...,0]
    def loss(p,d,kk): ow,nn,mk,y=d; return (hub(f(p,ow,nn)-y)*mk).sum()/mk.sum()
    p=adam(loss,p,(own,nf,Mk,Z),T,steps,64,ks[7]); fj=jax.jit(f); return np.vstack([np.array(fj(p,own[i:i+512],nf[i:i+512])) for i in range(0,T,512)])
def isoV(o,V,S,seed):
    nb=S['nb']; x=np.where((o<S['lo'])|(o>S['hi']),np.nan,o); med=np.nanmedian(x[:,nb]+S['b'][None],2); l1=np.vstack([x[:1],x[:-1]]); l3=np.vstack([x[:3],x[:-3]]); vn=np.nanmedian(V[:,nb],2)
    F=np.stack([(x-med)/S['sig'],(x-l1)/S['sig'],(x-l3)/S['sig'],V,V-vn],-1); m=~np.isnan(F).any(-1); Fm=F[m]; r=np.random.default_rng(seed); it=IsolationForest(n_estimators=100,contamination=.1,random_state=seed).fit(Fm[r.choice(len(Fm),min(len(Fm),100000),replace=False)])
    out=~np.isnan(o)&np.isnan(x); out[m]=it.predict(Fm)==-1; sc=np.full(o.shape,np.nan); sc[m]=-it.score_samples(Fm); return out,sc
def evalres(o,S,lab,va,phi,rec,z,ntr):
    r=np.abs(z-rec); r=r-0; sg=1.4826*np.nanmedian(np.abs((z-rec)[:ntr]-np.nanmedian((z-rec)[:ntr],0)),0); s=r/np.maximum(sg,1e-3); oor=(o<S['lo'])|(o>S['hi']); s=np.where(oor,1e6,s)
    f=np.nan_to_num(s)>4; best=max((metrics(np.nan_to_num(s)>k,lab,va)['F1'],k) for k in np.geomspace(1,60,40)); a=metrics(f,lab,va); b=metrics(f,lab,va&(phi>=.5)); return dict(F1=a['F1'],R=a['R'],FPR=a['FPR'],FPRmaj=b['FPR'],Rmaj=b['R'],F1oracle=best[0])
def run(o,V,lab,S,va,seed,ntr,ecc_f=None):
    phi=regime(lab,S['nb']); z,zf,m,Vn,sd=clean(o,V,S); R={}
    R['DAE+V']=evalres(o,S,lab,va,phi,dae(z,zf,m,Vn,seed),z,ntr)
    R['GDN+V']=evalres(o,S,lab,va,phi,graph(z,zf,m,Vn,S['nb'],seed,False),z,ntr); R['STGAT+V']=evalres(o,S,lab,va,phi,graph(z,zf,m,Vn,S['nb'],seed,True),z,ntr)
    f,sc=isoV(o,V,S,seed); a,b=metrics(f,lab,va),metrics(f,lab,va&(phi>=.5)); oor=(o<S['lo'])|(o>S['hi']); ss=np.where(oor,9,np.nan_to_num(sc)); R['IsoForest+V']=dict(F1=a['F1'],R=a['R'],FPR=a['FPR'],FPRmaj=b['FPR'],Rmaj=b['R'],F1oracle=max(metrics(ss>k,lab,va)['F1'] for k in np.nanquantile(sc,np.linspace(.4,.99,40))))
    a,b=metrics(ecc_f,lab,va),metrics(ecc_f,lab,va&(phi>=.5)); R['ECC']=dict(F1=a['F1'],R=a['R'],FPR=a['FPR'],FPRmaj=b['FPR'],Rmaj=b['R'],F1oracle=None); return R
if __name__=='__main__':
    out=[]
    for r in(.8,1.,1.3,2.):
        for s in range(3 if len(sys.argv)>1 else 5):
            t=time.time(); d=sim(r,s); S,tr,va=prep(d); f=ecc(d['o'],d['V'],S,tr)[0]; R=run(d['o'],d['V'],d['lab'],S,va,s,720,f); out.append(dict(rho=r,seed=s,m=R)); json.dump(out,open('out/e4.json','w'))
            print(r,s,round(time.time()-t),{k:(round(v['F1'],3),round(v['F1oracle'] or 0,3)) for k,v in R.items()},flush=True)
