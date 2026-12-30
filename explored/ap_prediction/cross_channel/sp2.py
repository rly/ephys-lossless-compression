from explore import *
import xc2,pcodec,statistics as st
P=ctypes.c_void_p; L=dz._load(); pc=pcodec.ChunkConfig(compression_level=12); H={}
for i in sys.argv[1:]:
    x=np.array(np.load(paths.SEGMENTS/i/'p50.npy',mmap_mode='r')[90000:120000]); out=np.empty_like(x); b=dz.encode(x); q=pcodec.standalone.simple_compress(np.ascontiguousarray(x.T).ravel(),pc)
    J={'dz':lambda:L.dz_decode(dz._context,b,len(b),P(out.ctypes.data),out.nbytes,None),'pco12':lambda:np.ascontiguousarray(pcodec.standalone.simple_decompress(q).reshape(x.shape[::-1]).T)}
    for n,cf in (('A1',xc2.A1),('B1',xc2.B1)):
        e=xc2.encode(x,cf,32)
        for m in ('x86-64','x86-64-v3'): J[n+' '+m]=lambda e=e,m=m:xc2.decode(e,x.shape,32,m,out)
    T={k:1e9 for k in J}
    for _ in range(6):
        for k,f in J.items(): t=time.perf_counter(); f(); T[k]=min(T[k],time.perf_counter()-t)
    for k,t in T.items(): H.setdefault(k,[]).append(x.nbytes/t/1e6)
for k,v in H.items(): print(k,'median %.0f min %.0f max %.0f'%(st.median(v),min(v),max(v)))
for k in list(H)[2:]: print(k,'slowest vs pco12 %.2f'%min(a/b for a,b in zip(H[k],H['pco12'])))
