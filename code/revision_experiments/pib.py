import sys; sys.path.insert(0,'revision_experiments')
from sim2 import *
from multiprocessing import Pool
def j(a):
    r,s,t=a; d=sim(r,s,t); S,tr,va=prep(d); tm=ecc(d['o'],d['V'],S,tr)[3]; q=((d['V']>=2.65)&~np.isnan(d['o']))[:720].sum(0); return r,s,t,tm.pi_base,int(q.min())
if __name__=='__main__':
    with Pool(2) as p: R=p.map(j,[(r,s,t) for t in(.04,.1) for r in(.8,1.,1.3,2.) for s in range(5)])
    D=pd.DataFrame(R,columns=['rho','s','t','pib','minwc']); D.to_csv('pib.csv'); print(D.pib.mean(),D.groupby('rho').pib.mean().round(3).to_dict(),D[D.t==.04].groupby('rho').minwc.min().to_dict())
