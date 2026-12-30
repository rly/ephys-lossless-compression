"""DZ_BUILDS holds one checkout of deltazig per build, dz-<name>, each compiled in c/build.
sizes: all 3 segments, every variant, lossless check. time: middle segment, variants interleaved, best of rounds."""
import ctypes, json, os, sys, time, struct
import numpy as np
from pathlib import Path
from elc import manifest
from numcodecs.pcodec import PCodec
W=Path(os.environ['DZ_BUILDS']); OUT=W/'out'; OUT.mkdir(exist_ok=True)
class Opt(ctypes.Structure):
    _fields_=[("block_rows",ctypes.c_uint32)]+[(n,ctypes.c_int) for n in ("mode","level","checksum","split","mapping")]
class Dz:
    def __init__(s,path,mapping):
        L=s.lib=ctypes.CDLL(str(path)); L.dz_context_create.restype=ctypes.c_void_p
        P=ctypes.c_void_p
        L.dz_encode.argtypes=[P,P,ctypes.c_uint8,ctypes.c_uint8,ctypes.POINTER(ctypes.c_uint64),P,P,ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t)]
        L.dz_decode.argtypes=[P,P,ctypes.c_size_t,P,ctypes.c_size_t,P]
        s.ctx=L.dz_context_create(); s.o=Opt(0,-1,1,0,-1,mapping)
    def enc(s,x,buf):
        sh=(ctypes.c_uint64*2)(*x.shape); n=ctypes.c_size_t()
        r=s.lib.dz_encode(s.ctx,x.ctypes.data,0x11,2,sh,ctypes.byref(s.o),buf.ctypes.data,buf.nbytes,ctypes.byref(n))
        assert r==0,r
        return buf[:n.value]
    def dec(s,b,out):
        r=s.lib.dz_decode(s.ctx,b.ctypes.data,b.nbytes,out.ctypes.data,out.nbytes,None); assert r==0,r
class Pco:
    def __init__(s,l): s.c=PCodec(level=l)
    def enc(s,x,buf): return s.c.encode(np.ascontiguousarray(x.T))
    def dec(s,b,out): out[:]=np.frombuffer(s.c.decode(b),dtype=out.dtype).reshape(out.shape[::-1]).T
lib=lambda b:W/f'dz-{b}/c/build/libdeltazig.so'
def codecs(names):
    d={'main':lambda:Dz(lib('main'),0),'ranks':lambda:Dz(lib('ranks'),1),'grid':lambda:Dz(lib('grid'),1),
       'ranks_off':lambda:Dz(lib('ranks'),0),'grid_off':lambda:Dz(lib('grid'),0),'ranks_always':lambda:Dz(lib('ranks'),2),
       'gate':lambda:Dz(lib('gate'),1),'pco12':lambda:Pco(12),'pco8':lambda:Pco(8)}
    for m in '0235': d['ranks_m'+m]=lambda m=m:Dz(lib('m'+m),1)
    for b in('main','ranks','grid'): d[b+'3']=lambda b=b:Dz(lib(b+'3'),0 if b=='main' else 1)
    return {n:d[n]() for n in names}
def chunks(rec,pos):
    x=np.load(rec.segment_path(pos)); r=rec.chunk_samples
    return [np.ascontiguousarray(x[i:i+r]) for i in range(0,len(x)-r+1,r)]
def sizes(rec,names):
    C=codecs(names); out=None; res={n:0 for n in names}; raw=0; used={n:0 for n in names}; tab={n:0 for n in names}; nc=0
    for p in rec.positions:
        for x in chunks(rec,p):
            if out is None: out=np.empty_like(x); buf=np.empty(2*x.nbytes+(1<<20),np.uint8)
            raw+=x.nbytes; nc+=1
            for n,c in C.items():
                b=c.enc(x,buf); out[:]=0; c.dec(b,out); assert np.array_equal(out,x),(rec.id,n)
                res[n]+=len(b)
                if not n.startswith('pco'):
                    f=int(b[8]); used[n]+=f
                    if f and n.startswith(('ranks','gate')): tab[n]+=16+struct.unpack('<Q',bytes(b[48:56]))[0]
    return dict(id=rec.id,group=rec.group,probe=rec.probe,raw=raw,chunks=nc,sizes=res,used=used,table=tab)
def times(rec,names,rounds,pr):
    C=codecs(names); xs=chunks(rec,rec.positions[1]); out=np.empty_like(xs[0])
    bufs={n:[np.zeros(2*xs[0].nbytes+(1<<20),np.uint8) for _ in xs] for n in names if not n.startswith('pco')}
    T={n:[] for n in names}
    for r in range(rounds):
        order=names[r%len(names):]+names[:r%len(names)]
        for n in order:
            if n.startswith('pco') and r>=pr: continue
            c=C[n]; t0=time.perf_counter(); e=[c.enc(x,bufs[n][i] if n in bufs else None) for i,x in enumerate(xs)]
            t1=time.perf_counter()
            for b in e: c.dec(b,out)
            T[n].append((t1-t0,time.perf_counter()-t1))
    return dict(id=rec.id,raw=sum(x.nbytes for x in xs),times=T)
if __name__=='__main__':
    what,names,ids=sys.argv[1],sys.argv[2].split(','),sys.argv[3:]
    for rec in manifest.select(ids):
        t=time.time()
        r=sizes(rec,names) if what=='sizes' else times(rec,names,int(what[4:] or 5),2)
        (OUT/f"{what[:4]}-{'v3-' if 'main3' in names else 'm-' if 'ranks_m3' in names else ''}{rec.id}.json").write_text(json.dumps(r)); print(rec.id,round(time.time()-t),flush=True)
