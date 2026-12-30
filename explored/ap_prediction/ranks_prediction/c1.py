import sys; from com import *
def lagmat(M,J):
    """row-order history: features of (t,s) are M at the J rows converted before it"""
    T,N=M.shape; f=M.ravel(); P=np.r_[np.zeros(J,np.float32),f]
    return np.stack([P[J-j:J-j+T*N].reshape(T,N) for j in range(1,J+1)],2)   # T,N,J
def solve(A,b,lam=1e-3): return np.linalg.solve(A+np.eye(len(A))*(lam*np.trace(A)/len(A)+1e-9),b)
def weights(e,ns):
    T,C=e.shape; sd=e.std(0)+.3; z=e/sd; row=np.arange(C)%ns; slot=row//2; g=np.zeros(C)
    for p in range(ns//2):
        i=np.where(slot==p)[0]; c=np.cov(z[:,i].T); np.fill_diagonal(c,0); w=np.ones(len(i))
        for _ in range(3): w=c@w; w=np.maximum(w,0) if w.sum()>0 else np.maximum(-w,0); w/=np.linalg.norm(w)+1e-9
        lam=w@(c@w)/(1-(w**4).sum()+1e-9); g[i]=w*np.sqrt(max(lam,0))
    g=np.clip(g,0,.95)+.02; return g/(1-g*g)/sd
def bitsg(v0,v1): return np.mean(.5*np.log2((v0+1/12)/(v1+1/12)))
if __name__=='__main__':
  for r in RECS[int(sys.argv[1])::4]:
    x=load(r,50); ns=NS(r); n,y,R,tab=resid(x,ns,8,not G14(r)); e=(R-R.mean(0)).astype(np.float32); T,C=e.shape; row=np.arange(C)%ns
    u=weights(e,ns); M=np.stack([e[:,row==s]@u[row==s].astype(np.float32) for s in range(ns)],1).astype(np.float32); M/=M.std(0)+1e-6
    o=[]; v0=e.var(0)
    for J in (8,16,32,64):
        F=lagmat(M,J); va=np.zeros(C); vb=np.zeros(C)
        for s in range(ns):
            i=np.where(row==s)[0]; f=F[:,s]; A=f.T@f/T; B=f.T@e[:,i]/T; W=solve(A,B); va[i]=(e[:,i]-f@W.astype(np.float32)).var(0)
            a=solve(A,B@(u[i])); q=f@a.astype(np.float32); g=(q@e[:,i])/(q@q+1e-9); vb[i]=(e[:,i]-q[:,None]*g).var(0)
        o.append((J,round(float(bitsg(v0,va)),3),round(float(bitsg(v0,vb)),3)))
    print(f'{r:26s} {8*n/x.size:.3f}',' '.join(f'J{j}: {a:.3f}/{b:.3f}' for j,a,b in o),flush=True)
