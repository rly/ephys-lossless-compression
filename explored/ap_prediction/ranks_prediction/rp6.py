import ctypes as ct,numpy as np,os,sys
class Lib:
    def __init__(s,f):
        s.L=ct.CDLL(str(f)); s.L.rp_compress.restype=s.L.rp_compress_plain.restype=ct.c_long
    def comp(s,x,NS,K=8,ranks=True,tm=None,B=2000,W=8,level=1):
        x=np.ascontiguousarray(x); T,C=x.shape; out=np.empty(x.nbytes*3+9*C*8192+200000,np.uint8); V=lambda a:a.ctypes.data_as(ct.c_void_p)
        n=(s.L.rp_compress if ranks else s.L.rp_compress_plain)(V(x),T,C,NS,K,B,W,level,V(out),ct.c_size_t(out.size),None if tm is None else V(tm)); assert n>0,n; return out[:n].copy()
    def dec(s,b,shape,out=None,tm=None):
        y=np.empty(shape,np.int16) if out is None else out; V=lambda a:a.ctypes.data_as(ct.c_void_p); e=s.L.rp_decode(V(b),ct.c_size_t(len(b)),V(y),None if tm is None else V(tm)); assert e==0,e; return y
