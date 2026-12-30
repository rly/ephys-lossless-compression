import sys,json,numpy as np, zstandard, numba as nb
from common import *; from tap import *; from ent2 import ph_for
@nb.njit(cache=True)
def smooth_ex(P,s,n,Z):
    ex=np.zeros(n); h=np.zeros(n)
    for p in P: h[min(max(p,0),n-1)]+=1
    g=np.exp(-np.arange(-40,41)**2/(2*s*s)); g/=g.sum()
    for v in range(n):
        if h[v]:
            for k in range(-40,41):
                if 0<=v+k<n: ex[v+k]+=h[v]*g[k+40]
    return ex
def zs(b,l=1): return len(zstandard.ZstdCompressor(level=l,write_content_size=True).compress(b))
def real(R,K=8,B=2000):
    """bytes with K groups of channels by mean |residual|, tiles of B rows, low and high byte planes, zstd 1"""
    s=np.abs(R).mean(0); gs=np.array_split(np.argsort(s),K) if K>1 else [np.arange(R.shape[1])]; n=0
    Z=((R<<1)^(R>>31)).astype(np.uint16)
    for i in range(0,len(R),B):
        for g in gs:
            t=np.ascontiguousarray(Z[i:i+B,g]); n+=zs((t&255).astype(np.uint8).tobytes())+zs((t>>8).astype(np.uint8).tobytes())
    return n*8/R.size
def tables(Y,P,sd,thr):
    V0=int(min(Y.min(),P.min()))-1; n=int(max(Y.max(),P.max()))-V0+2; C=Y.shape[1]
    T=np.zeros((C,n),np.int32); side=0
    for c in range(C):
        o=np.bincount(Y[:,c]-V0,minlength=n)
        if thr==0: main=o>0
        else:
            ex=smooth_ex(P[:,c]-V0,max(sd[c],.5),n,0); main=(o>0)&~((ex>50)&(o<thr*ex))
        rk=np.cumsum(main)-main; m=main.sum(); rare=np.where((o>0)&~main)[0]
        t=rk.copy(); T[c]=t; T[c,rare]=m+np.arange(len(rare))+0  # rare codes go past the end
        yield_=None
    return T,V0
def ranked(Y,P,sd,thr):
    V0=int(min(Y.min(),P.min()))-1; n=int(max(Y.max(),P.max()))-V0+2; C=Y.shape[1]; R=np.empty_like(Y); bm=[]
    for c in range(C):
        o=np.bincount(Y[:,c]-V0,minlength=n)
        if thr==0: main=o>0
        else:
            ex=smooth_ex(P[:,c]-V0,max(float(sd[c]),.5),n,0); main=(o>0)&~((ex>50)&(o<thr*ex))
        rk=np.cumsum(main)-main; rare=np.where((o>0)&~main)[0]; tx=rk.copy(); tx[rare]=main.sum()+60+np.arange(len(rare))
        R[:,c]=tx[Y[:,c]-V0]-rk[P[:,c]-V0]; 
        nz=np.where(o>0)[0]; st=np.zeros(n,np.uint8); st[main]=1; st[rare]=2; bm.append(st[nz[0]:nz[-1]+1])
    side=zs(np.packbits(np.concatenate(bm)==1).tobytes(),19)+zs(np.packbits(np.concatenate(bm)==2).tobytes(),19)+4*C
    return R,side*8/Y.size
if __name__=='__main__':
    r=sys.argv[1]; ph=ph_for(r); o={'rec':r}
    x=[x for p,x in chunks(r) if p==50][0]; f=Fit(x); R,h,ch=f.run(ph,8); Y=x[4:].astype(np.int32); P=Y-R; sd=R.std(0)
    D=np.diff(x.astype(np.int32),axis=0)[3:]
    wside=384*10*8/Y.size
    o['diff']=[H(D),real(D,1)]; Dr,s0=ranked(Y,Y-D,sd,0); o['diff_rank']=[H(Dr)+s0,real(Dr,1)+s0]
    o['pred']=[Hch(R),real(R,1)+wside,real(R,8)+wside]
    for t in (0,.1,.2,.35): 
        Q,s=ranked(Y,P,sd,t); o[f'pred_rank{t}']=[Hch(Q)+s,real(Q,8)+wside+s,s]
    json.dump(o,open(paths.OUT/f'rank_{r}.json','w'))
    print(r,' '.join(k+':'+'/'.join('%.3f'%a for a in v) for k,v in o.items() if k!='rec'),flush=True)
