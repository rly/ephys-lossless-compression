import sys,json; from com import *; from rp6 import Lib
from pcodec import standalone,ChunkConfig
import muxpred
i=int(sys.argv[1]); A=Lib(paths.BUILD/f'librp5.{paths.EXT}'); B=Lib(paths.BUILD/f'librp6.{paths.EXT}'); f=open(paths.OUT/f'full_{i}.jsonl','w')
J=[(r,p) for r in RECS if grp(r)!='np1' or not r.startswith(('aind','buz')) for p in (20,50,80)]
for r,p in J[i::4]:
    x=np.ascontiguousarray(load(r,p)); ns=NS(r); pl=not G14(r); o=dict(rec=r,p=p,raw=x.nbytes,v5=len(A.comp(x,ns,8,pl)))
    for K in (6,8,10): b=B.comp(x,ns,K,pl); assert (B.dec(b,x.shape)==x).all(); o[f'v6_{K}']=len(b)
    o['pco']=len(standalone.simple_compress(np.ascontiguousarray(x.T).ravel(),ChunkConfig(compression_level=12)))
    try: m=muxpred.encode(x,layout='np1'); o['mux']=len(m)
    except Exception as e: o['mux']=None; o['err']=repr(e)[:100]
    f.write(json.dumps(o)+'\n'); f.flush()
