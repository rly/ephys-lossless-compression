import sys,time; from rp import *; from common import D; import pcodec; from elc import deltazig_c as dz
from buz import R
S=pcodec.standalone; pc=pcodec.ChunkConfig(compression_level=12); dl=dz._load()
def best(f,n):
    b=9
    for _ in range(n): t=time.perf_counter(); f(); b=min(b,time.perf_counter()-t)
    return b
for r in list(R)+['xiao-ephys77-32']:
    X=np.load(f'{D}/{r}/p50.npy',mmap_mode='r'); fs=len(X)//10; x=np.ascontiguousarray(X[5*fs:6*fs]); C=x.shape[1]; mb=x.nbytes/1e6; o=np.zeros_like(x); t={}
    b=S.simple_compress(np.ascontiguousarray(x.T).ravel(),pc); t['pco']=mb/best(lambda:np.copyto(o,S.simple_decompress(b).reshape(C,-1).T),15); d=dz.encode(x); t['deltazig']=mb/best(lambda:dl.dz_decode(dz._context,d,len(d),o.ctypes.data,o.nbytes,None),15)
    for NS in (8,16,32):
        for K in (6,8):
            c=compress(x,NS,K); o[:]=0; t[f'NS{NS}/{K}']=mb/best(lambda:decode(c,x.shape,o),15); assert (o==x).all(); 
            if K==8: t[f'enc{NS}']=mb/best(lambda:compress(x,NS,K),3)
    print(r,{k:round(v) for k,v in t.items()},flush=True)
