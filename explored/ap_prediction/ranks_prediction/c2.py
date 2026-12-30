import sys; from com import *; from c1 import *
def common(e,ns,J=8,lane=0):
    T,C=e.shape; row=np.arange(C)%ns; u=weights(e,ns); M=np.stack([e[:,row==s]@u[row==s].astype(np.float32) for s in range(ns)],1).astype(np.float32); M/=M.std(0)+1e-6; F=lagmat(M,J); out=e.copy(); 
    for s in range(ns):
        i=np.where(row==s)[0]; f=F[:,s]; A=f.T@f/T; B=f.T@e[:,i]/T; a=solve(A,B@u[i]); q=f@a.astype(np.float32); g=(q@e[:,i])/(q@q+1e-9); out[:,i]-=q[:,None]*g
        if lane:
            # the first lanes of the row, once decoded, predict the others
            h=i[:lane]; t=i[lane:]; m=out[:,h]@(out[:,h].T@out[:,t]/T).mean(1)/1.; m=out[:,h]@solve(out[:,h].T@out[:,h]/T,(out[:,h].T@out[:,t]/T)@u[t],1e-2).astype(np.float32); out[:,t]-=m[:,None]*((m@out[:,t])/(m@m+1e-9))
    return out
def Hctx(R,ctx):
    R=R.ravel().astype(np.int64); m=600; R=np.clip(R+300,0,m-1); _,k=np.unique(ctx.ravel(),return_inverse=True); c=np.bincount(k*m+R,minlength=(k.max()+1)*m).reshape(-1,m); n=c.sum(1,keepdims=True)
    with np.errstate(divide='ignore',invalid='ignore'): return float(np.nansum(np.where(c>0,-c*np.log2(c/n),0))/R.size)
if __name__=='__main__':
  for r in RECS[int(sys.argv[1])::4]:
    if G14(r): continue
    x=load(r,50)[:]; ns=NS(r); n,y,R,tab=resid(x,ns,8); e=(R-R.mean(0)).astype(np.float32); T,C=e.shape; row=np.arange(C)%ns; v0=e.var(0)
    e2=common(e,ns); e3=common(e,ns,lane=4); I=np.rint(e2).astype(np.int32)
    a=np.abs(e2); sc=a.mean(0)+.1; q=lambda v,k:np.rint(np.log2(v)*k).astype(int); one=np.ones((T,1),int)
    blk=(np.arange(T)//341)[:,None]*np.ones((1,C),int)
    z=(a/sc); sl=np.stack([z[:,row==s].mean(1) for s in range(ns)],1); f=sl.ravel(); cs=np.r_[0,np.cumsum(f)]; act=lambda J:np.stack([ (cs[np.arange(T*ns)]-cs[np.maximum(np.arange(T*ns)-J,0)])/J+.05],1).reshape(T,ns)[:,row]
    # own-channel recent activity
    own=np.zeros_like(a); 
    for l in range(1,9): own[l:]+=z[:-l]/8
    own[:8]=1
    A8,A24=act(8),act(ns); rowall=z.mean(1,keepdims=True)
    lw=np.stack([np.log(A8).ravel()[::17],np.log(A24).ravel()[::17],np.log(own+.1).ravel()[::17],np.ones(T*C)[::17]],1); 
    w=np.linalg.lstsq(lw,z.ravel()[::17],rcond=None)[0]; mix=np.maximum(w[0]*np.log(A8)+w[1]*np.log(A24)+w[2]*np.log(own+.1)+w[3],.2)
    b8=np.repeat(z[:T//8*8].reshape(-1,8,C).mean(1),8,0); 
    o=dict(bits=8*n/x.size,gain=bitsg(v0,e2.var(0)),gainlane=bitsg(v0,e3.var(0)),Hblk=Hctx(I,blk),H1=Hctx(I,one*np.ones(C,int)),Hch=Hctx(I,one*q(sc,4)),Hch_act8=Hctx(I,q(sc*A8,4)),Hch_actrow=Hctx(I,q(sc*A24,4)),Hchown=Hctx(I,q(sc*(own+.1),4)),Hmix=Hctx(I,q(sc*mix,4)),Hch_x_row=Hctx(I,q(sc*rowall,4)))
    print(f'{r:24s}',' '.join(f'{k} {v:.3f}' for k,v in o.items()),flush=True)
