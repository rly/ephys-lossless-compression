import sys; from com import *
for r in RECS[int(sys.argv[1])::4]:
    x=load(r,50); n,y,R,tab=resid(x,NS(r),8,not G14(r)); T,C=R.shape
    H8=np.mean([H(R[:,c]) for c in range(C)]); y=y.astype(np.float32); y-=y.mean(0)
    # ceiling of linear prediction from all channels: conditional covariance of a row given L earlier rows, fitted on 5/6 of the blocks, tested on the rest
    out=[]
    tst=(np.arange(T)//1000)%6==5
    for L in (2,4):
        Z=np.concatenate([y[L-l:T-l] for l in range(1,L+1)]+[y[L:]],1); te=tst[L:]; A=Z[~te]; S=(A.T@A).astype(np.float64)/len(A); k=L*C; S+=np.eye(len(S))*1e-4*np.trace(S)/len(S)*1e-2+np.eye(len(S))*.02
        ph=(np.arange(C)%NS(r))//2; o=np.argsort(ph,kind='stable'); idx=np.r_[np.arange(k),k+o]; ch=np.linalg.cholesky(S[np.ix_(idx,idx)]); 
        inv=np.linalg.solve(ch[k:,k:],np.eye(C)); B=np.zeros((C,k+C)); 
        Li=np.linalg.inv(ch)[k:]; E=Z[te][:,idx].astype(np.float64)@Li.T; dg=np.diag(ch)[k:]; E*=dg; v=E.var(0); v8=R[L:][te][:,o].var(0)
        out.append(np.mean(.5*np.log2((v8+1/12)/(v+1/12+0))))
    s=R.std(0)+.3; z=R/s; w,V=np.linalg.eigh(np.corrcoef((z).T)); a=np.abs(z); 
    e=a.mean(1); rowcv=e.std()/ (a.std()/np.sqrt(C)*1)
    m=z.mean(1); print(f'{r:26s} {grp(r)} tab{tab} bits {8*n/x.size:.3f} H/ch {H8:.3f} linear ceiling gain bits L2 {out[0]:.3f} L4 {out[1]:.3f} | eig top {w[-1]:.1f} {w[-2]:.1f} {w[-3]:.1f} | rowmean sd vs indep {m.std()*np.sqrt(C):.2f} row|z| sd vs indep {rowcv:.2f}',flush=True)
