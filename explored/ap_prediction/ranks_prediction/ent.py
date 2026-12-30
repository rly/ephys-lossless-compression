import sys,json,time,numpy as np, numba as nb
from common import *; from tap import *
import tap
_p=tap.phases
def phases2(kind,C):
    return (np.arange(C)%32)//2 if kind=='slot2' else _p(kind,C)
r=sys.argv[1]; o={'rec':r}
X=[x for p,x in chunks(r) if p==50][0]
kind='slot2' if 'mohapatra' in r else 'slot'
ph=phases2(kind,384); f=Fit(X)
R,h,ch=f.run(ph,8); o['slot8']=costs(R); 
if kind=='slot2': print('mohapatra slot2 order',costs(R),flush=True)
A=np.abs(R).astype(np.float32); T,C=R.shape
def Hc(R,ctx):
    R=R.ravel().astype(np.int64);R=R-R.min(); m=R.max()+1; c=np.bincount(ctx.ravel().astype(np.int64)*m+R); n=np.add.reduceat(np.pad(c,(0,-len(c)%m)),np.arange(0,len(c),m)); c=c[c>0]; n=n[n>0]
    return float(((n*np.log2(n)).sum()-(c*np.log2(c)).sum())/R.size)
# forward adaptive: Lloyd clustering of (block, channel) histograms into K tables
def cluster(R,B,K,it=12):
    T2=T//B*B; Q=np.clip(R[:T2],-60,60)+60
    n=T2//B; h=np.zeros((n*C,121),np.float32)
    ids=(np.arange(T2)//B)[:,None]*C+np.arange(C); np.add.at(h,(ids.ravel(),Q.ravel()),1) if False else None
    h=np.bincount((ids*121+Q).ravel(),minlength=n*C*121).reshape(-1,121).astype(np.float32)
    s=(h*np.abs(np.arange(121)-60)).sum(1); a=np.minimum(np.argsort(np.argsort(s))*K//len(s),K-1)
    for _ in range(it):
        t=np.stack([h[a==k].sum(0)+.02 for k in range(K)]); t/=t.sum(1,keepdims=True); L=-np.log2(t).T; c=h@L; a=c.argmin(1)
    side=H(a)/B; esc=0
    return float(c.min(1).sum()/(T2*C)),side
o['fwd']={f'B{B}K{K}':sum(cluster(R,B,K)) for B,K in ((29952,8),(29952,16),(2000,8),(2000,16),(512,16),(256,16),(128,16),(64,16))}
# backward adaptive scale: regress |R| on causal activity features, quantize to 24 levels
@nb.njit
def ema(A,k):
    E=np.empty_like(A); e=A[:200].sum(0)/200
    e=e.copy()
    for t in range(A.shape[0]):
        E[t]=e
        e+=(A[t]-e)*k
    return E
sc=A.mean(0)
def bw(F):
    G=np.stack([x.ravel()[::37] for x in F],1); w=np.linalg.lstsq(G,A.ravel()[::37],rcond=None)[0]
    P=sum(x*wi for x,wi in zip(F,w)); q=np.quantile(P.ravel()[::11],np.linspace(0,1,25)[1:-1]); return Hc(R,np.searchsorted(q,P.ravel()))
one=np.ones_like(A); chs=one*sc
nbp=np.zeros_like(A); rowm=np.zeros_like(A)
for d in (-4,-3,-2,-1,1,2,3,4):
    q=np.arange(C)+d; ok=(q>=0)&(q<C); q=np.clip(q,0,C-1); same=ph[q]<ph[np.arange(C)]
    S=np.where(same&ok,A[:,q],0); P=np.roll(A,1,0)[:,q]*(ok&~same); nbp+=(S+P)/8
E32,E8,E512=ema(A,1/32),ema(A,1/8),ema(A,1/512)
rm=np.roll(A,1,0).mean(1,keepdims=True)*one
o['bw_static']=bw([chs,one]); o['bw_own']=bw([chs,one,E32,E8,E512]); o['bw_all']=bw([chs,one,E32,E8,E512,nbp,rm])
# where the bits go: share of the bits in the 1% and 5% of 1 ms x channel blocks with most energy
sg=sc*1.2533; bits=np.log2(sg*2.5066)+R**2/(2*sg**2)*1.4427; b=bits[:T//30*30].reshape(-1,30,C).mean(1).ravel(); b.sort()
o['excess_top1pct_blocks']=float((b[-len(b)//100:]-np.median(b)).sum()/b.sum())
o['kurt']=float(np.median(((R-R.mean(0))**4).mean(0)/R.var(0)**2))
o['row_scale_cv']=float(np.sqrt((R.astype(float)**2/sc**2).mean(1)).std())
json.dump(o,open(paths.OUT/f'ent_{r}.json','w'))
print(r,'pooled %.3f perch %.3f |'%(o['slot8']['pooled'],o['slot8']['perch']),' '.join(f'{k}:{v:.3f}' for k,v in o['fwd'].items()),'|',' '.join(f'{k}:{v:.3f}' for k,v in o.items() if isinstance(v,float)),flush=True)
