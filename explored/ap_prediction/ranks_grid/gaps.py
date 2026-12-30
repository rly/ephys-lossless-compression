# Are the missing integers of raw recordings regularly spaced, as rounding k*step would leave them?
import sys, numpy as np
from elc import manifest
for rec in manifest.select(sys.argv[1:]):
    x=np.load(rec.segment_path(rec.positions[1]),mmap_mode='r')[:60000]; S=[];F=[];M=[]
    for j in range(5,384,8):
        c=np.asarray(x[:,j]).astype(int); lo,hi=np.percentile(c,[.5,99.5]).astype(int); u=np.unique(c); u=u[(u>=lo)&(u<=hi)]
        miss=1-len(u)/(hi-lo+1); M.append(miss)
        if len(u)<25 or miss<.01: continue
        best=(0,1)
        for s in np.arange(1.005,1.4,.0002):
            for off in np.arange(0,1,.1):
                k=np.arange(np.floor((lo-off)/s)-1,np.ceil((hi-off)/s)+2); g=np.unique(np.round(k*s+off)); g=g[(g>=lo)&(g<=hi)]
                a=np.intersect1d(g,u).size; q=a/ (len(g)+len(u)-a)
                if q>best[0]: best=(q,s)
        S.append(best[1]); F.append(best[0])
    print(f"{rec.id:22s} missing mean {100*np.mean(M):.1f}% range {100*min(M):.1f}-{100*max(M):.1f}%  fitted step {np.median(S) if S else 1:.3f}  agreement of k*step with the values present: median {np.median(F) if F else 0:.3f} ({len(S)} ch)",flush=True)
