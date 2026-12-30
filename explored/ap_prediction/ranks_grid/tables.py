# How much would another coding of the rank tables save on the Neuropixels 2.0 recordings?
import sys, struct, numpy as np, zstandard as zs, json
from bench import *
def z(b,l=1): return len(zs.ZstdCompressor(level=l).compress(bytes(b)))
for rec in manifest.select(sys.argv[1:]):
    c=Dz(lib('ranks'),1); tot=dict(now=0,planes=0,l19=0,runs=0); full=0; K=[]; W=[]
    for x in chunks(rec,rec.positions[1])[:4]+chunks(rec,rec.positions[0])[:3]+chunks(rec,rec.positions[2])[:3]:
        buf=np.empty(2*x.nbytes+(1<<20),np.uint8); b=bytes(c.enc(x,buf)); full+=len(b)
        L=struct.unpack('<Q',b[48:56])[0]; t=np.frombuffer(zs.ZstdDecompressor().decompress(b[56:56+L]),'<u2')
        k=t[:384].astype(int)+1; e=t[384:]; K.append(k.mean()); W.append(np.mean(np.ptp(x.astype(int),axis=0)))
        tot['now']+=L; tot['l19']+=z(t.tobytes(),19)
        tot['planes']+=z((t&255).astype('u1').tobytes())+z((t>>8).astype('u1').tobytes())
        # gaps as a step estimate: gap - (floor pattern predicted from the column's mean gap), as bytes
        o=0; r=[]
        for n in k:
            g=e[o:o+n].astype(int); o+=n; r.append(g[:1]); d=g[1:]
            if len(d): s=np.median(d) if len(d)<8 else d[d<=np.median(d)+1].mean(); v=np.cumsum(d); p=np.round(v/s)*s; r.append(np.diff(np.concatenate([[0],v-np.round(p)])))
        q=np.concatenate(r).astype('i2'); q=((q<<1)^(q>>15)).astype('u2'); tot['runs']+=z((q&255).astype('u1').tobytes())+z((q>>8).astype('u1').tobytes())
    print(rec.id,'entries/col %.0f range %.0f'%(np.mean(K),np.mean(W)),{a:f"{100*v/full:.2f}%" for a,v in tot.items()},'ratio gain with planes %.2f%%'%(100*(full/(full-tot['now']+tot['planes'])-1)))
