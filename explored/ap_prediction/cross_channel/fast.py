"""All 30 one-second chunks of a recording: bytes, with an exact round trip of the prototype for each."""
from explore import *
import xc,csv
V={'A1':((4,4,2,0,1),1),'A4d':((4,4,2,0,1),-4),'B1':((4,4,4,2,1),1),'B4d':((4,4,4,2,1),-4)}
i=sys.argv[1]; f=csv.writer(open(paths.OUT/f"fast_{i}.csv","w")); f.writerow("recording position chunk codec bytes".split())
for p in (20,50,80):
    X=np.load(paths.SEGMENTS/i/f"p{p}.npy",mmap_mode='r')
    for k in range(10):
        x=np.array(X[k*30000:(k+1)*30000]); f.writerow([i,p,k,'deltazig',len(dz.encode(x))])
        for n,(cf,nc) in V.items():
            b=xc.encode(x,cf,4,nc); assert np.array_equal(xc.decode(b,x.shape),x); f.writerow([i,p,k,n,len(b)])
print(i,"ok",flush=True)
