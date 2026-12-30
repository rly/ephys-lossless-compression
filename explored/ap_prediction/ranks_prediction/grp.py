import sys; from rp import *; from common import D; import zstandard
zc=zstandard.ZstdCompressor(level=1); L.rp_resid.restype=ct.c_int
def rule(z):
    n=z.size
    for s in range(8):
        if 100*np.count_nonzero(z>>s>=256)<=n: break
    else: s=7
    while s>0:
        c=np.bincount((z&((1<<s)-1)).ravel(),minlength=1<<s).astype(float)
        if (c*c).sum()*(1<<s)<=1.125*n*n: break
        s-=1
    return s
def size(z):
    s=rule(z); h=(z>>s).ravel(); a=min(len(zc.compress((h&255).astype(np.uint8).tobytes())),h.size); b=len(zc.compress((h>>8).astype(np.uint8).tobytes())); return a+b+(z.size*s+7)//8
for r in sys.argv[1:]:
    X=np.load(f'{D}/{r}/p50.npy',mmap_mode='r'); fs=len(X)//10; x=np.ascontiguousarray(X[5*fs:6*fs]); C=x.shape[1]
    b=compress(x,32,8,ranks=False); q=np.frombuffer(b[:8].tobytes(),np.uint32); h=zstandard.ZstdDecompressor().decompress(b[8:].tobytes(),max_output_size=1<<27)
    Y=np.empty_like(x); assert L.rp_resid(np.frombuffer(h+b'\0'*16,np.uint8).tobytes(),ct.c_size_t(len(h)),V(x),V(Y))==0
    z=((Y.astype(np.int32)<<1)^(Y.astype(np.int32)>>15))&0xffff; mag=np.abs(Y.astype(int)).mean(0); o=np.argsort(mag); out={}
    n=[np.unique(z[:,c],return_counts=True)[1]/len(z) for c in range(C)]; ent=np.mean([-(p*np.log2(p)).sum() for p in n])/8*z.size
    for G in (1,2,4,8,16,C):
        if G>C: continue
        t=0
        for a in range(0,len(z),2000):
            for g in np.array_split(o,G): t+=size(z[a:a+2000][:,g])+4
        out[G]=round(100*(t/len(b)),2)
    print(r,'size vs now %, by number of groups',out,'channel entropy %.2f'%(100*ent/len(b)),'mag ratio p95/p5 %.1f'%(np.percentile(mag,95)/np.percentile(mag,5)),flush=True)
