from c4 import *
def ceil(y,e,ns,L=2):
    T,C=y.shape; f=(y-y.mean(0)).astype(np.float32); tst=((np.arange(T)//1000)%6==5)[L:]; Z=np.concatenate([f[L-l:T-l] for l in range(1,L+1)]+[f[L:]],1); A=Z[~tst]; S=(A.T@A).astype(float)/len(A); k=L*C; S+=np.eye(len(S))*.02; o=np.argsort((np.arange(C)%ns)//2,kind='stable'); ix=np.r_[np.arange(k),k+o]; ch=np.linalg.cholesky(S[np.ix_(ix,ix)]); Li=np.linalg.inv(ch)[k:]; E=Z[tst][:,ix]@Li.T*np.diag(ch)[k:]; return np.mean(.5*np.log2((e[L:][tst][:,o].var(0)+1/12)/(E.var(0)+1/12)))
for r in sys.argv[1:]:
    x=load(r,50); ns=NS(r); C=384; T=len(x); row=np.arange(C)%ns; n,t8,y=taps(x,ns,8,not G14(r)); e,_,_=fitpred(y,ns,t8); e0=e
    for it in range(3): c=cm(e if it==0 else e2,ns,lane=4 if it==2 else 0); e1,e2,_=fitpred(y,ns,t8,None,c)
    z=e1/(e1.std(0)+.3); co=z.T@z/T; w,V=np.linalg.eigh(co); v=V[:,-1]
    np.fill_diagonal(co,0); i=np.arange(C); d=i[:,None]-i[None]
    print(f'{r:22s} gain so far {bitsg(e0.var(0),e1.var(0)):.3f} ceiling left {ceil(y,e1,ns):.3f} (was {ceil(y,e0,ns):.3f}) eig',w[-6:].round(1),'v by lane',(v.reshape(-1,ns).mean(1)*20).round(1),'corr d=1,2,3,4,ns,2ns',[round(float(co[d==q].mean()),3) for q in (1,2,3,4,ns,2*ns,4*ns)],flush=True)
    F=[]; 
    # which single lag tap over (d,l) would still explain most
    g=[]
    for l in range(0,7):
        for dd in range(-24,25):
            q=i+dd; ok=(q>=0)&(q<C)
            if l==0: ok&=((np.clip(q,0,C-1)%ns)//2<(row//2))
            if ok.sum()<20: continue
            a=i[ok]; b=q[ok]; cc=(z[l:,a]*z[:T-l,b]).mean(0); g.append((float(-.5*np.log2(1-cc**2).sum()/C),dd,l))
    g.sort(reverse=True); print('    best next taps',[(round(a,4),d,l) for a,d,l in g[:9]],flush=True)
