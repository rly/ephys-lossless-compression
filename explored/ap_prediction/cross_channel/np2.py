from explore import *
import xc2,pcodec,csv
i,part=sys.argv[1:]; pc=pcodec.ChunkConfig(compression_level=12)
def meanmode(d,K,W):
    y=d.copy()
    for g in range(K):
        ix=np.flatnonzero((c%(K*W))//W==g); q=d[:,ix]; cs=np.cumsum(q,1,dtype=np.int64); k=np.arange(1,len(ix)); m=np.floor(np.log2(k)).astype(int); y[:,ix[1:]]=q[:,1:]-(cs[:,(1<<m)-1]>>m)
    return y
f=csv.writer(open(paths.OUT/f"np2{part}_{i}.csv","w")); f.writerow("recording position chunk codec bytes".split())
for p in (20,50,80):
    X=np.load(paths.SEGMENTS/i/f"p{p}.npy",mmap_mode='r')
    for k in (range(10) if part=='fast' else (0,5)):
        x=np.array(X[k*30000:(k+1)*30000]); R={'deltazig':len(dz.encode(x))}
        if part=='fast':
            for n,cf in (('A1',xc2.A1),('B1',xc2.B1)):
                for K in (24,32):
                    b=xc2.encode(x,cf,K); assert np.array_equal(xc2.decode(b,x.shape,K),x); R[f'{n}_K{K}']=len(b)
        else:
            R['pcodec12']=len(pcodec.standalone.simple_compress(np.ascontiguousarray(x.T).ravel(),pc))
            b=muxpred.encode(x,"np1"); assert (muxpred.decode(b,4) if 0 else muxpred.decode(b)==x).all(); R['muxpred']=len(b)
            d=np.diff(x,axis=0,prepend=np.zeros((1,C),np.int16)).astype(np.int32)
            R['mode2']=planes(meanmode(d,1,C))+205; R['mode3_K16']=planes(meanmode(d,16,2))+205
            for n,cf in (('A1',xc2.A1),('B1',xc2.B1)): R[n+'_K32']=len(xc2.encode(x,cf,32))
        for n,v in R.items(): f.writerow([i,p,k,n,v])
