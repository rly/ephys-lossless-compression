"""All one-second chunks of the benchmark's three segments: bytes per codec, exact round trip of the prototype."""
from explore import *
import xc,pcodec,struct,csv,zlib
V={'A1':((4,4,2,0,1),1),'A4d':((4,4,2,0,1),-4),'A4w':((4,4,2,0,1),4),'B1':((4,4,4,2,1),1),'B4d':((4,4,4,2,1),-4),'N1':((4,4,2,0,0),1),'P1':((4,0,4,2,0),1)}
def meanmode(d,K,W):
    y=d.copy()
    for g in range(K):
        ix=np.flatnonzero((c%(K*W))//W==g); q=d[:,ix]; cs=np.cumsum(q,1,dtype=np.int64)
        k=np.arange(1,len(ix)); m=np.floor(np.log2(k)).astype(int); y[:,ix[1:]]=q[:,1:]-(cs[:,(1<<m)-1]>>m)
    return y
pc=pcodec.ChunkConfig(compression_level=12)
i=sys.argv[1]; f=csv.writer(open(paths.OUT/f"slow_{i}.csv","w")); f.writerow("recording position chunk codec bytes".split())
for p in (20,50,80):
    X=np.load(paths.SEGMENTS/i/f"p{p}.npy",mmap_mode='r')
    for k in (0,5):
        x=np.array(X[k*30000:(k+1)*30000]); R={}
        R['deltazig']=len(dz.encode(x)); R['mode0']=len(dz.encode(x,mode=0))
        d=np.diff(x,axis=0,prepend=np.zeros((1,C),np.int16)).astype(np.int32); hd=40+15*11
        R['mode2']=planes(meanmode(d,1,C))+hd; R['mode3']=planes(meanmode(d,12,2))+hd
        R['pcodec12']=len(pcodec.standalone.simple_compress(np.ascontiguousarray(x.T).ravel(),pc))
        b,e=mux_resid(x); R['muxpred']=len(b); assert (muxpred.decode(b)==x).all()
        R['muxpred_zstd']=planes(e)+hd+struct.unpack_from(np1.HDR,b,3)[-1]
        for n,(cf,nc) in V.items():
            b=xc.encode(x,cf,4,nc); assert np.array_equal(xc.decode(b,x.shape),x); R[n]=len(b)
        for n,v in R.items(): f.writerow([i,p,k,n,v])
print(i,"ok",flush=True)
