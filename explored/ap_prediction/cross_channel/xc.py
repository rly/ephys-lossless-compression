import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths
import ctypes,numpy as np,os
_L={}
class Cfg(ctypes.Structure): _fields_=[(k,ctypes.c_int) for k in ('own','r0','r1','r2','mean')]
def lib(v="x86-64-v3"):
    if v not in _L:
        l=ctypes.CDLL(str(paths.BUILD/f"libxc{'-wide' if v=='x86-64-v3' else ''}.{paths.EXT}")); l.xc_encode.restype=ctypes.c_int64; _L[v]=l
    return _L[v]
P=ctypes.c_void_p
_out=None
def encode(x,cfg,sub=4,nc=4,v="x86-64-v3"):
    global _out
    L=lib(v); c=Cfg(*cfg); T=len(x); nw=L.xc_nweights(ctypes.byref(c)); w=np.zeros(nw,np.int16)
    L.xc_fit(P(x.ctypes.data),T,ctypes.byref(c),sub,P(w.ctypes.data))
    if _out is None or _out.size<x.nbytes*2+100000: _out=np.empty(x.nbytes*2+100000,np.uint8)
    lanes=None; ncc=abs(nc)
    if nc>1:   # equal classes by residual width, measured as mean |time difference| after prediction of a subsample
        d=wid(x,c,w,nw,L,v); o=np.argsort(d,kind='stable'); cl=np.empty(384,np.uint8)
        for g,a in enumerate(np.array_split(o,nc)): cl[a]=g
        lanes=cl
    elif nc<-1: # classes by depth
        lanes=np.tile((np.arange(16)*(-nc)//16).astype(np.uint8),24)
    n=L.xc_encode(P(x.ctypes.data),T,ctypes.byref(c),P(w.ctypes.data),nw,P(lanes.ctypes.data) if lanes is not None else None,ncc,P(_out.ctypes.data))
    return _out[:n].tobytes()
def wid(x,c,w,nw,L,v):
    y=x[2000:4000] if len(x)>=4000 else x
    z=np.empty((min(len(y),2000),384),np.uint8); 
    L.xc_width(P(y.ctypes.data),len(z),ctypes.byref(c),P(w.ctypes.data),P(z.ctypes.data)); return z[1:].mean(0)
def decode(b,shape,v="x86-64-v3",out=None):
    x=np.empty(shape,np.int16) if out is None else out
    r=lib(v).xc_decode(b,ctypes.c_int64(len(b)),P(x.ctypes.data))
    if r: raise ValueError(r)
    return x
