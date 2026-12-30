import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths
import sys,numpy as np,zstandard as zs,ctypes,os,time
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from elc import deltazig_c as dz
import muxpred
from muxpred import np1,common
from muxpred._lib import lib
C=384
cc=zs.ZstdCompressor(level=1)
def planes(y,B=2000):
    y=y.astype(np.int16); z=((y.astype(np.uint16)<<1)^(y>>15).astype(np.uint16)); n=0
    for s in range(0,len(z),B):
        t=z[s:s+B]
        for k in (0,8):
            p=((t>>k)&255).astype(np.uint8)
            if p.any(): n+=min(p.size,len(cc.compress(np.ascontiguousarray(p).tobytes())))
    return n
c=np.arange(C); slot=(c%24)//2
def posof(kind):
    if kind=='slot': return slot
    r=c//2
    if kind=='g2': return r%2
    if kind=='g4': return np.array([0,2,1,3])[r%4]
    if kind=='g4b': return np.array([0,2,1,2])[r%4]
    if kind=='none': return np.zeros(C,int)
def ncol(d,o,l):
    T=len(d); f=np.zeros((T,C),np.float32); a=max(0,-o); b=C-max(0,o)
    f[l:,a:b]=d[:T-l,a+o:b+o]; return f
def slotmean(d):
    m=np.zeros((len(d),C),np.float32)
    for s in range(12):
        src=d[:, slot==(s-1)%12].mean(1)
        if s==0: src=np.r_[0,src[:-1]]
        m[:,slot==s]=np.round(src)[:,None]
    return m
def feats(d,kind,own,R0,R1,l1,mean):
    pos=posof(kind); F=[]
    for l in range(1,own+1): F.append(ncol(d,0,l))
    for o in range(-R0,R0+1):
        if o==0 : continue
        ok=(c+o>=0)&(c+o<C); q=np.clip(c+o,0,C-1); ok&=pos[q]<pos[c]
        if ok.any(): F.append(ncol(d,o,0)*ok)
    for l in range(1,l1+1):
        for o in range(-R1,R1+1):
            if o: F.append(ncol(d,o,l))
    if mean: F.append(slotmean(d))
    return np.stack(F,2)
def fit(d,F,q=8,lim=127*256):
    y=d.astype(np.float32); out=np.empty(d.shape,np.int32); W=[]
    for ch in range(C):
        A=F[:,ch]; G=(A.T@A).astype(np.float64); G[np.diag_indices(len(G))]+=1e-6*np.trace(G)+1e-3
        w=np.linalg.solve(G,(A.T@y[:,ch]).astype(np.float64)); w=np.clip(np.round(w*(1<<q)),-lim,lim)
        W.append(w); out[:,ch]=d[:,ch]-np.floor((A@w.astype(np.float32)+(1<<(q-1)))/(1<<q)).astype(np.int32)
    return out,np.array(W)
IDS="ibl-cshl047-ap ibl-zad025-ap ibl-zad026-ap ibl-zad029-ap ibl-swc054-p0-ap ibl-swc054-p1-ap jazayeri-perle-ap npultra-zye0031-ap keyes-ceanpx01-ap lemerre-147463-ap mohapatra-m509-ap dwiel-np07-ap".split()
def load(i,p=50,k=5,T=30000): 
    x=np.load(paths.SEGMENTS/i/f"p{p}.npy",mmap_mode='r'); return np.array(x[k*30000:k*30000+T])
def mux_resid(x):
    b=muxpred.encode(x,"np1"); p=np1.parse(b)
    e=common.decode_residuals(p["rside"],p["body"],C,p["T"],4); return b,e.T
