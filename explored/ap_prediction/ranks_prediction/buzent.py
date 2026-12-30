import sys; from rp import *; from common import D; from buz import R,geo
def H(a): 
    c=np.bincount(a-a.min()); c=c[c>0]/len(a); return -(c*np.log2(c)).sum()
def Hg(r): # ideal cost, bits per sample, per channel: discretised Student-ish -> use empirical histogram with Miller bias correction
    out=[]
    for c in range(r.shape[1]):
        v=r[:,c].astype(np.int64); n=np.bincount(v-v.min()); n=n[n>0]; p=n/len(v); out.append(-(p*np.log2(p)).sum()+ (len(n)-1)/(2*len(v)*np.log(2)))
    return np.array(out)
def ls(y,F,lam=1e-3):
    A=F.T@F; A[np.diag_indices(len(A))]+=lam*np.trace(A)/len(A)*1e-6+1e-3; return y-F@np.linalg.solve(A,F.T@y)
for r in R:
    C=int(r.split('-')[-1]); fs=30000 if ('e1513' in r or C==32) else 20000; x=np.load(f'{D}/{r}/p50.npy')[:fs]; X=x.astype(np.float64); X=X-X.mean(0); T=len(X); y=X[16:]
    L=[X[16-k:T-k] for k in range(1,17)]; d1=(x[1:].astype(int)-x[:-1])
    sd=x.std(0); e1=[];e16=[];ec=[];en=[]
    for c in range(C):
        P=np.stack([l[:,c] for l in L],1); e1.append(ls(y[:,c],P[:,:3])); e16.append(ls(y[:,c],P))
    E=np.stack(e16,1); E4=np.stack(e1,1)
    # causal same time: channel c from channels <c, plus lag 1 and 2 of all
    ca=[]; full=[]
    for c in range(C):
        F=np.concatenate([y[:,:c],L[0],L[1],L[2][:,[c]],L[3][:,[c]]],1); ca.append(ls(y[:,c],F))
        o=[k for k in range(C) if k!=c]; full.append(ls(E[:,c],E[:,o]))
    ca=np.stack(ca,1); full=np.stack(full,1); q=lambda a:np.rint(a).astype(int)
    b=compress(np.ascontiguousarray(x),32,8); act=8*len(b)/x.size
    un=np.mean([1-len(np.unique(x[:,c]))/max(1,(np.percentile(x[:,c],84)-np.percentile(x[:,c],16)))  if 0 else 0 for c in range(C)])
    lo=np.percentile(x,16,axis=0).astype(int); hi=np.percentile(x,84,axis=0).astype(int); un=np.mean([1-len(np.unique(x[(x[:,c]>=lo[c])&(x[:,c]<=hi[c]),c]))/(hi[c]-lo[c]+1) for c in range(C)])
    print(f'{r}: sd {np.median(sd):.0f}, diff sd {np.median(d1.std(0)):.1f}, innov sd {np.median(E.std(0)):.1f} (channels {np.percentile(E.std(0),5):.1f} to {np.percentile(E.std(0),95):.1f}), shared of innovation {np.median(1-full.var(0)/E.var(0)):.2f}, unused codes {un:.3f} | bits: prototype {act:.3f}, ent diff {Hg(d1).mean():.3f}, own3 {Hg(q(E4)).mean():.3f}, own16 {Hg(q(E)).mean():.3f}, all earlier channels+lags {Hg(q(ca)).mean():.3f}',flush=True)
