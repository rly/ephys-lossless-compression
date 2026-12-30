"""python bench.py <segments folder> <passes> <out.json> [--start ROW] recording[:slots] ...
Times version 5 (8 features), version 6 (6, 8 and 10) and pcodec 12 in turn on one second of all channels of each of three segments, on one thread.
Every decode is compared with the original. pcodec's times include its transpose, as in the shared benchmark. slots: 24 for Neuropixels 1.0, 32 for 2.0."""
import sys,json,time,os,numpy as np
from pcodec import standalone,ChunkConfig
from rp6 import Lib
a=sys.argv[1:]; start=150000
if '--start' in a: i=a.index('--start'); start=int(a[i+1]); del a[i:i+2]
D,P,O=a[0],int(a[1]),a[2]; ext='dylib' if sys.platform=='darwin' else 'so'; H=os.path.dirname(os.path.abspath(__file__))+'/../build'; L5,L6=Lib(f'{H}/librp5.{ext}'),Lib(f'{H}/librp6.{ext}'); now=time.perf_counter; res=[]
for a in a[3:]:
    r,_,ns=a.partition(':'); ns=int(ns or 24); rk=not r.startswith(('ucl','steinmetz'))  # 14-bit probes: no ranks
    for p in (20,50,80):
        f=f'{D}/{r}/p{p}.npy' if os.path.isdir(f'{D}/{r}') else f'{D}/{r}_p{p}.npy'
        if not os.path.exists(f): print('missing',f); continue
        x=np.load(f,mmap_mode='r'); x=np.ascontiguousarray(x[start:start+30000] if len(x)>30000 else x); y=np.empty_like(x); y[:]=1; T=x.T.copy(); o={}
        for _ in range(P):
            for nm,L,K in (('v5_8',L5,8),('v6_6',L6,6),('v6_8',L6,8),('v6_10',L6,10)):
                t=now(); b=L.comp(x,ns,K,rk); t1=now(); y[:]=0; t2=now(); L.dec(b,x.shape,y); t3=now(); assert (y==x).all(); q=o.setdefault(nm,dict(n=len(b),e=[],d=[])); q['e'].append(t1-t); q['d'].append(t3-t2)
            t=now(); b=standalone.simple_compress(np.ascontiguousarray(x.T).ravel(),ChunkConfig(compression_level=12)); t1=now(); z=np.ascontiguousarray(standalone.simple_decompress(b).reshape(T.shape).T); t2=now(); assert (z==x).all(); q=o.setdefault('pco12',dict(n=len(b),e=[],d=[])); q['e'].append(t1-t); q['d'].append(t2-t1)
        res.append(dict(rec=r,p=p,raw=x.nbytes,**o)); json.dump(res,open(O,'w'))
    v=[q for q in res if q['rec']==r]
    if v: print(f'{r:26s}',' | '.join(f"{k} {sum(q['raw'] for q in v)/sum(q[k]['n'] for q in v):.3f} d{sum(q['raw'] for q in v)/sum(np.median(q[k]['d']) for q in v)/1e6:.0f} e{sum(q['raw'] for q in v)/sum(np.median(q[k]['e']) for q in v)/1e6:.0f}" for k in ('v5_8','v6_6','v6_8','v6_10','pco12')),flush=True)
