import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths
import ctypes,numpy as np
P=ctypes.c_void_p; _L={}; _o=[None]
A1=(4,4,2,0,1); B1=(4,4,4,2,1)
def lib(K,m):
    if (K,m) not in _L: l=ctypes.CDLL(str(paths.BUILD/f"libxc2-{K}{'-wide' if m=='x86-64-v3' else ''}.{paths.EXT}")); l.xc_encode.restype=ctypes.c_int64; _L[K,m]=l
    return _L[K,m]
def encode(x,cfg,K,m="x86-64-v3"):
    if _o[0] is None or _o[0].size<x.nbytes*2+200000: _o[0]=np.empty(x.nbytes*2+200000,np.uint8)
    n=lib(K,m).xc_encode(P(x.ctypes.data),len(x),(ctypes.c_int*5)(*cfg),4,P(_o[0].ctypes.data)); return _o[0][:n].tobytes()
def decode(b,shape,K,m="x86-64-v3",out=None):
    x=np.empty(shape,np.int16) if out is None else out; r=lib(K,m).xc_decode(b,ctypes.c_int64(len(b)),P(x.ctypes.data))
    if r: raise ValueError(r)
    return x
