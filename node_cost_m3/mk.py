import lzma,base64,hashlib,numpy as np
R=[l.strip() for l in open('d.txt') if l.strip()]
bad=[i+1 for i,l in enumerate(R) if hashlib.md5(l[:-3].encode()).hexdigest()[:3]!=l[-3:]]
assert not bad and len(R)==39,('bad lines',bad,len(R))
z=np.frombuffer(lzma.decompress(base64.b64decode(''.join(l[:-3] for l in R))),np.uint8)
h=len(z)//2; d=np.stack([z[:h],z[h:]],1).copy().view('<i2')[:,0].astype(np.int16); p=0
def take(*s):
    global p
    n=int(np.prod(s)); a=d[p:p+n].reshape(s); p+=n; return a
f=lambda a,k: np.where(a==-32000,np.nan,a/k)
tr=lambda k: f(np.cumsum(take(3,7,128),2,dtype=np.int16).transpose(0,2,1),k)
X=tr(10.); V=tr(200.); pi=np.cumsum(take(120),dtype=np.int16)/1e4; W=take(3,7)/1e4; B=take(3,6)/1e3; S=take(3)/1e3; BUF=take(3,6)/1e3
v0,idv,p0,s0,w,mb,sb,sg=2.1000169,99.168065,.12350707,.86403806,.37286993,2.9717797,1.5240465,8.5285505
P=lambda v:np.interp((v-v0)*idv,np.arange(120),pi)
g=lambda e,m,s:np.exp(-.5*((e-m)/s)**2)/s
F=[];E=[]                                  # double-precision reference
for s in range(3):
    b=BUF[s].copy(); dd=0
    for t in range(128):
        x=X[s,t,0]; xn=X[s,t,1:]; fc=b@W[s,:6]+W[s,6]
        ok=(xn>=-30)&(xn<=35); c=np.r_[(xn+B[s])[ok],fc]; k=np.r_[np.clip((1-P(V[s,t,1:]))/(1-p0),0,1)[ok],.6*.97**dd]
        o=np.argsort(c,kind='stable'); m=c[o][np.argmax(np.cumsum(k[o])>=.5*k.sum()-1e-12)]
        e=50.; fl=1
        if -30<=x<=35:
            e=(x-m)/S[s]; fl=int(abs(e)>4); q=P(V[s,t,0])
            if not fl and q-p0>.5*q:
                a=q*(w*g(e,mb,sb)+(1-w)*g(e,0,sg)); fl=2*int(a/(a+(1-q)*g(e,0,s0))>.5)
        b=np.r_[fc if fl else x,b[:-1]]; dd=dd+1 if fl else 0; F.append(fl); E.append(e)
n=lambda z:'NAN' if np.isnan(z) else '%.9ef'%z
A=lambda k,a,ty='float':'static const %s %s[]={%s};\n'%(ty,k,','.join((n(z) if ty=='float' else str(z)) for z in np.asarray(a).ravel()))
open('vectors.h','w').write('#include <math.h>\n#include <stdint.h>\n#define NSEG 3\n#define NSTEP 128\nstatic const ecc_model_t MODEL={%s,{%s}};\n'%(','.join(map(n,(v0,idv,p0,s0,w,mb,sb,sg))),','.join(map(n,pi)))
 +A('T_W',W)+A('T_B',B)+A('T_SIG',S)+A('T_BUF',BUF)+A('T_X',X[:,:,0])+A('T_V',V[:,:,0])+A('T_XN',X[:,:,1:])+A('T_VN',V[:,:,1:])+A('T_RES',E)+A('T_FLAG',F,'uint8_t'))
print('vectors ok; accepted/outlier/posterior =',[F.count(i) for i in range(3)])
