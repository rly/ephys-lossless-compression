import sys; from com import *; from rp6 import Lib
L=Lib(paths.BUILD/f'librp6.{paths.EXT}'); X=rp.ct.CDLL(str(paths.BUILD/f'libresiduals6.{paths.EXT}')); V=rp.V; lag=2
def res6(x,ns,rk,K=8): b=L.comp(x,ns,K,rk); R=np.empty_like(x); assert X.residuals(V(b),V(R))==0; return len(b),R
if __name__=='__main__':
  for r in [r for r in RECS if not r.startswith(('aind','buz'))][int(sys.argv[1])::4]:
    x=load(r,50); ns=NS(r); n,R=res6(x,ns,not G14(r)); T,C=x.shape; sd=R.std(0)
    f=np.pad(x,0).astype(np.float32); f-=f.mean(0); lim=8*(np.diff(f,axis=0).std(0)+1)
    out=[]
    for nm in ('plain','typical'):
        # inputs: every channel now (earlier slots) and two samples back. 'typical' leaves out the 5% of rows with the largest residuals, which dominate a least squares fit
        a=np.abs(R/(sd+.3)).mean(1)[lag:]; keep=np.ones(T-lag,bool) if nm=='plain' else a<np.quantile(a,.95)
        tst=((np.arange(T)//1000)%6==5)[lag:]; Z=np.concatenate([f[lag-l:T-l] for l in range(1,lag+1)]+[f[lag:]],1); A=Z[~tst&keep]; S=(A.T@A).astype(float)/len(A); k=lag*C; S+=np.eye(len(S))*.02; o=np.argsort((np.arange(C)%ns)//2,kind='stable'); ix=np.r_[np.arange(k),k+o]; ch=np.linalg.cholesky(S[np.ix_(ix,ix)]); Li=np.linalg.inv(ch)[k:]; te=tst&keep; E=Z[te][:,ix]@Li.T*np.diag(ch)[k:]; e=R[lag:][te][:,o]
        out.append(np.mean(.5*np.log2((e.var(0)+1/12)/(E.var(0)+1/12))))
    med=np.median(sd); print(f'{r:26s} bits {8*n/x.size:.3f} linear bound left {out[0]:+.3f} typical rows {out[1]:+.3f} | dead(<.3 med) {np.sum(sd<.3*med)} noisy(>2 med) {np.sum(sd>2*med)}: {np.where((sd<.3*med)|(sd>2*med))[0][:10].tolist()}',flush=True)
