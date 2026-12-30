"""One thread, alternating codecs, best of 5 per chunk; output buffers reused. usage: speed.py ids..."""
from explore import *
import xc,pcodec,csv,ctypes
P=ctypes.c_void_p
def best(f,n=5):
    b=1e9
    for _ in range(n): t=time.perf_counter(); r=f(); b=min(b,time.perf_counter()-t)
    return r,b
base=dz._load()
pc={l:pcodec.ChunkConfig(compression_level=l) for l in (8,12)}
w=csv.writer(open(paths.OUT/'speed.csv','a'))
for i in sys.argv[1:]:
    x=load(i,50,3); raw=x.nbytes/1e6; out=np.empty_like(x); R={}
    b,t=best(lambda:dz.encode(x),2); R['dz_enc']=t
    _,R['dz_dec']=best(lambda:base.dz_decode(dz._context,b,len(b),out.ctypes.data,out.nbytes,None)); assert (out==x).all()
    for l in (12,):
        q,R[f'pco{l}_enc']=best(lambda:pcodec.standalone.simple_compress(np.ascontiguousarray(x.T).ravel(),pc[l]),1)
        y,R[f'pco{l}_dec']=best(lambda:np.ascontiguousarray(pcodec.standalone.simple_decompress(q).reshape(x.shape[::-1]).T)); assert (y==x).all()
        _,R[f'pco{l}_dec_notranspose']=best(lambda:pcodec.standalone.simple_decompress(q))
    for n,cf in {'A1':(4,4,2,0,1),'B1':(4,4,4,2,1)}.items():
        for v,s in (('x86-64',''),('x86-64-v3','_v3')):
            q,R[f'{n}_enc{s}']=best(lambda:xc.encode(x,cf,4,1,v),2)
            _,R[f'{n}_dec{s}']=best(lambda:xc.decode(q,x.shape,v,out)); assert (out==x).all()
    m=muxpred.encode(x,"np1"); _,R['mux_dec']=best(lambda:muxpred.decode(m),1)
    w.writerow([i]+[f'{k}={raw/t:.0f}' for k,t in R.items()]); print(i,' '.join(f'{k}={raw/t:.0f}' for k,t in R.items()),flush=True)
