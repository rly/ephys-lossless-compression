import sys; from com import *; from c1 import *; from c2 import common
Z=zstandard.ZstdCompressor(level=1)
def zz(R): R=np.rint(R).astype(np.int32); return ((R<<1)^(R>>31)).astype(np.uint16)
def size(z,order,ng,B=2000):
    """bits per sample of the byte planes with columns in `order`, cut in ng groups; the high plane is not grouped"""
    n=0; T,C=z.shape; o=z[:,order]
    for t in range(0,T,B):
        w=o[t:t+B]; n+=len(Z.compress((w>>8).astype(np.uint8).tobytes()))
        for g in range(ng): n+=len(Z.compress(np.ascontiguousarray(w[:,C*g//ng:C*(g+1)//ng]).astype(np.uint8).tobytes()))
    return 8*n/z.size
for r in RECS[int(sys.argv[1])::4]:
    if G14(r): continue
    x=load(r,50); ns=NS(r); n,y,R,tab=resid(x,ns,8); e=(R-R.mean(0)).astype(np.float32); T,C=e.shape; row=np.arange(C)%ns; lane=np.arange(C)//ns; nb=C//ns
    e2=common(e,ns); z=zz(e2); s=np.abs(e2).mean(0); rk=np.zeros(C,int)
    for q in range(ns): i=np.where(row==q)[0]; rk[i]=np.argsort(np.argsort(s[i],kind='stable'))
    base=np.lexsort((lane,row)); g4=nb//4
    I=np.rint(e2).astype(int); Hch=np.mean([H(I[:,c]) for c in range(C)])
    full=np.argsort(s,kind='stable')
    print(f'{r:24s} rp5 {8*n/x.size:.3f} zstd e1 {size(zz(R),base,1):.3f} common {size(z,base,1):.3f} | lane groups {size(z,np.lexsort((lane,row,lane//4)),g4):.3f} | sorted in row {size(z,np.lexsort((rk,row,rk//4)),g4):.3f} | sorted g=nb {size(z,np.lexsort((row,rk)),nb):.3f} | full sort 4:{size(z,full,4):.3f} 8:{size(z,full,8):.3f} 16:{size(z,full,16):.3f} Hch {Hch:.3f}',flush=True)
