import sys,json; from cl import *; from c1 import weights,lagmat
SHK={}
for f in paths.OUT.glob('maps*.json'):  # written by maps.py
    for r,d in json.load(open(f)).items(): SHK[r]=np.array([int(float(v)) for v in d['shank_ids']])
def held(R,ns,feat):
    """mean gain in bits, on rows not used for the fit, of per-channel least squares on feat(row) added to the version 6 residual"""
    T,C=R.shape; row=np.arange(C)%ns; te=(np.arange(T)//500)%5==4; g=np.zeros(C)
    for s in range(ns):
        i=np.where(row==s)[0]; F=feat(s); A=F[~te]; S=A.T@A/len(A); B=A.T@R[~te][:,i]/len(A); W=np.linalg.solve(S+np.eye(len(S))*1e-3*np.trace(S)/len(S),B); e0=R[te][:,i]; e=e0-F[te]@W; g[i]=.5*np.log2((e0.var(0)+1/12)/(e.var(0)+1/12))
    return g.mean()
def groups(R,ns,lab,J=8):
    """for every group of channels, the weighted sum of its residuals in each slot row"""
    T,C=R.shape; row=np.arange(C)%ns; o=[]
    for k in np.unique(lab):
        i=np.where(lab==k)[0]; Q=np.zeros((T,C),np.float32); sd=R.std(0)+.3; z=R[:,i]/sd[i]; sl=(i%ns)//2; u=np.ones(len(i))
        c=np.cov(z.T); np.fill_diagonal(c,0); w=np.ones(len(i))
        for _ in range(4): w=np.maximum(c@w,0); w/=np.linalg.norm(w)+1e-9
        M=np.stack([(z[:,row[i]==s]*(w[row[i]==s]+.02)).sum(1) if (row[i]==s).any() else np.zeros(T) for s in range(ns)],1).astype(np.float32); o.append(lagmat(M/(M.std(0)+1e-6),J))
    return o
if __name__=='__main__':
  for r in [r for r in RECS if not r.startswith(('aind','buz'))][int(sys.argv[1])::4]:
    x=load(r,50); ns=NS(r); C=384; n,R=res6(x,ns,not G14(r)); R=R.astype(np.float32); R-=R.mean(0); c=np.arange(C); sd=R.std(0); out=[]
    one=groups(R,ns,c*0); f=lambda G:held(R,ns,lambda s:np.concatenate([g[:,s] for g in G],1)); out.append(('same signal again',f(one)))
    if r in SHK: out.append(('per shank',f(groups(R,ns,SHK[r]))))
    out.append(('4 blocks of 96 ch',f(groups(R,ns,c//96)))); rng=np.random.default_rng(0); out.append(('4 random groups',f(groups(R,ns,rng.permutation(C)//96))))
    # any set of weights: every channel of the last two slot rows, each with a weight of its own for every target. Leaving channels out is a special case
    row=c%ns; lag=lambda s,j:R[:,row==s-j] if s>=j else np.r_[np.zeros((1,C//ns),np.float32),R[:-1][:,row==s-j+ns]]
    out.append(('free weights, last 2 rows',held(R,ns,lambda s:np.concatenate([lag(s,1),lag(s,2)],1)))); 
    med=np.median(sd); bad=(sd<.5*med)|(sd>1.6*med); nb=int(bad.sum()); Rg=R.copy(); Rg[:,bad]=0; G=groups(Rg+0,ns,c*0); out.append((f'without {nb} bad',f(G)))
    print(f'{r:26s} bits {8*n/x.size:.2f}',' | '.join(f'{a} {b:+.4f}' for a,b in out),flush=True)
