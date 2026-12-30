"""Encoder side of the prototype: ranks, choice of taps and weights (fit.py), and the wrapper of rp.c."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths
import ctypes as ct, numpy as np, os, sys
from tap import Fit
L=ct.CDLL(paths.BUILD/f'librp5.{paths.EXT}'); L.rp_encode.restype=ct.c_long; L.rp_compress.restype=L.rp_compress_plain.restype=ct.c_long; V=lambda a:a.ctypes.data_as(ct.c_void_p)
CM={'pm0':1,'ep0':2,'sm1':3,'am1':4}
def ranks(x):
    y=np.empty_like(x); v0=x.min(0); n=np.zeros(x.shape[1],int); bm=[]
    for c in range(x.shape[1]):
        o=np.bincount(x[:,c].astype(np.int32)-int(v0[c]))>0; r=np.cumsum(o)-1+int(v0[c]); y[:,c]=r[x[:,c].astype(np.int32)-int(v0[c])]; bm.append(o); n[c]=len(o)-1
    return y,v0.astype(np.int16),n.astype(np.uint16),np.packbits(np.concatenate(bm),bitorder='little')
pl=lambda a:np.ascontiguousarray(a).view(np.uint8).reshape(-1,a.itemsize).T.tobytes()
def fit(y,NS,K,common):
    ph=(np.arange(y.shape[1])%NS)//2; f=Fit(y); R=f.run(ph,K,common=common)[0]; return f.model,R
def blob(T,C,NS,model,G,B,tab,mean,perm=None):
    P=len(model); K=len(model[0][1]); nb=C//NS; tp=np.zeros((P,K,2),np.int8); w=np.zeros((NS,K,nb),np.int16); off=np.zeros(C,np.int32)
    for p,(chs,fe,W,o) in model.items():
        for k,f in enumerate(fe): tp[p,k]=(f if len(f)==2 else (CM[f[0]],-1))
        w[chs%NS,:,chs//NS]=np.clip(np.round(W*1024),-32768,32767); off[chs]=np.clip(np.round(o*1024)+512,-2**30,2**30)
    b=np.array([T,C,NS,P,K,G,B,int(tab is not None)],np.int32).tobytes()+tp.tobytes()+pl(w)+pl(off)+pl(mean)
    if G>1: b+=perm.astype(np.int16).tobytes()
    if tab is not None: b+=pl(tab[1])+pl(tab[2])+tab[3].tobytes()
    return b
def encode(x,NS,K=8,common=True,G=1,B=2000,level=1,rank=True,model=None,tab=None):
    x=np.ascontiguousarray(x); T,C=x.shape
    if rank and tab is None: tab=ranks(x)
    y=tab[0] if tab is not None else x
    if model is None: model=fit(y,NS,K,common)[0]
    perm=None; mean=np.round(y.mean(0)).astype(np.int16)
    if G>1:
        b=blob(T,C,NS,model,1,B,tab,mean); R=np.empty_like(x); assert L.rp_resid(b,ct.c_size_t(len(b)),V(y),V(R))==0
        lay=(np.arange(C)%NS)*16+np.arange(C)//NS; perm=lay[np.argsort(np.abs(R.astype(np.int32)).mean(0),kind='stable')]
    b=blob(T,C,NS,model,G,B,tab,mean,perm); out=np.empty(x.nbytes*3+len(b)*2+200000,np.uint8); n=L.rp_encode(b,ct.c_size_t(len(b)),V(y),level,V(out),ct.c_size_t(out.size)); assert n>0,n; return out[:n].copy()
def decode(b,shape,out=None,tm=None):
    y=np.empty(shape,np.int16) if out is None else out; e=L.rp_decode(V(b),ct.c_size_t(len(b)),V(y),None if tm is None else V(tm)); assert e==0,e; return y

def compress(x,NS,K=6,B=2000,W=8,level=1,tm=None,ranks=True):
    """The encoder in C."""
    x=np.ascontiguousarray(x); T,C=x.shape; out=np.empty(x.nbytes*3+9*C*8192+200000,np.uint8); n=(L.rp_compress if ranks else L.rp_compress_plain)(V(x),T,C,NS,K,B,W,level,V(out),ct.c_size_t(out.size),None if tm is None else V(tm)); assert n>0,n; return out[:n].copy()
