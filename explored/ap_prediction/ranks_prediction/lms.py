# adaptive filter after the fixed prediction (the design used by OptimFROG and Monkey's Audio): NLMS per channel over own past, neighbors and earlier phases
import sys,json,numpy as np,numba as nb
from common import *; from tap import *; from ent2 import ph_for
@nb.njit(fastmath=True)
def nlms(E,ph,mu,L,W):
    T,C=E.shape; n=L*(2*W+1)+2*W; w=np.zeros((C,n),np.float32); out=np.zeros_like(E); u=np.zeros(n,np.float32); order=np.argsort(ph)
    for t in range(L,T):
        for c in order:
            k=0; e=1e-3
            for l in range(1,L+1):
                for d in range(-W,W+1):
                    q=c+d; u[k]=E[t-l,q] if 0<=q<C else 0; k+=1
            for d in range(-W,W+1):
                if d==0: continue
                q=c+d; u[k]=E[t,q] if (0<=q<C and ph[q]<ph[c]) else 0; k+=1
            p=np.float32(0)
            for i in range(n): p+=w[c,i]*u[i]; e+=u[i]*u[i]
            err=E[t,c]-p; out[t,c]=p; g=mu*err/e
            for i in range(n): w[c,i]+=g*u[i]
    return out
r=sys.argv[1]; ph=ph_for(r); x=[x for p,x in chunks(r) if p==50][0]; f=Fit(x); R,_,_=f.run(ph,8); E=R.astype(np.float32); b=Hch(R[15000:]); o={'rec':r,'fixed8':b}
R40,_,_=f.run(ph,40); o['fixed40']=Hch(R40[15000:])
for mu in (.002,.005): p=nlms(E,ph.astype(np.int64),np.float32(mu),4,6); o[f'lms{mu}']=Hch((R-np.round(p)).astype(np.int32)[15000:])
json.dump(o,open(paths.OUT/f'lms_{r}.json','w')); print({k:(round(z,3) if isinstance(z,float) else z) for k,z in o.items()},flush=True)
