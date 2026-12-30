import sys; from com import *; from c1 import *; from c3sz import size,zz
def taps(x,ns,K,ranks):
    b=rp.compress(x,ns,K,ranks=ranks); q=np.frombuffer(b[:8].tobytes(),np.uint32); bl=zstandard.ZstdDecompressor().decompress(b[8:8+q[1]].tobytes(),max_output_size=int(q[0])+64)
    tab=np.frombuffer(bl[:32],np.int32)[7]; return len(b),np.frombuffer(bl,np.int8,ns//2*K*2,32).reshape(ns//2,K,2).astype(int),rp.ranks(x)[0] if tab==1 else x
def fitpred(y,ns,tp,w=None,extra=None,J=0):
    """weighted least squares for the taps of each channel; extra: list of (T,C) features of the whole array, used for all channels. Returns residual (float) and coefs of extras"""
    T,C=y.shape; f=(y-y.mean(0)).astype(np.float32); E=np.empty_like(f); K=tp.shape[1]; ne=len(extra) if extra else 0; G=np.zeros((ne,C),np.float32); sq=None if w is None else np.sqrt(w)[:,None].astype(np.float32); E0=np.empty_like(f)
    for c in range(C):
        X=np.zeros((T,K+ne+1),np.float32); X[:,-1]=1
        for k,(d,l) in enumerate(tp[(c%ns)//2]):
            if 0<=c+d<C: X[l:,k]=f[:T-l,c+d]
        for j in range(ne): X[:,K+j]=extra[j][:,c]
        A=X if sq is None else X*sq; Y=f[:,c] if sq is None else f[:,c]*sq[:,0]; S=A.T@A; b=A.T@Y; v=np.linalg.solve(S.astype(float)+np.eye(len(S))*1e-6*np.trace(S)/len(S),b).astype(np.float32)
        E[:,c]=f[:,c]-X@v; E0[:,c]=f[:,c]-X[:,:K]@v[:K]
        for j in range(ne): G[j,c]=v[K+j]
    return E,E0,G
def cm(e,ns,J=8,lane=0,w=None):
    """broadcast features: predicted common signal of the row (from the J rows before it), and the mean of the row's first lanes"""
    T,C=e.shape; row=np.arange(C)%ns; W=np.ones(T,np.float32) if w is None else w.astype(np.float32); ew=e*np.sqrt(W)[:,None]; u=weights(ew,ns).astype(np.float32); M=np.stack([e[:,row==s]@u[row==s] for s in range(ns)],1).astype(np.float32); M/=(M*np.sqrt(W)[:,None]).std(0)+1e-6; F=lagmat(M,J); out=np.zeros_like(e); L=np.zeros_like(e)
    for s in range(ns):
        i=np.where(row==s)[0]; f=F[:,s]; A=(f*W[:,None]).T@f; B=(f*W[:,None]).T@e[:,i]; a=solve(A,B@u[i]).astype(np.float32); q=f@a; out[:,i]=q[:,None]
        if lane: h,t=i[:lane],i[lane:]; r=e[:,h]-q[:,None]*((q*W)@e[:,h]/((q*W)@q+1e-9)); L[:,t]=(r@u[h])[:,None]
    return [out]+([L] if lane else [])
def rw(e,p=1.0,n=1):
    s=np.abs(e/(np.abs(e).mean(0)+.1)).mean(1); s=np.convolve(s,np.ones(n)/n,'same'); return np.minimum(1,(np.median(s)/s))**(2*p)
