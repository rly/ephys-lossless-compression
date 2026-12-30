import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths
import numpy as np, glob, os
D=paths.SEGMENTS
RECS=['ibl-cshl047-ap','ibl-zad025-ap','ibl-zad026-ap','ibl-zad029-ap','ibl-swc054-p0-ap','ibl-swc054-p1-ap','jazayeri-perle-ap','npultra-zye0031-ap','keyes-ceanpx01-ap','lemerre-147463-ap','mohapatra-m509-ap','dwiel-np07-ap']
def seg(r,p): return np.load(f'{D}/{r}/p{p}.npy',mmap_mode='r')
def chunks(r,n=30000):
    for p in (20,50,80):
        yield p,np.ascontiguousarray(seg(r,p)[120000:120000+n])
def H(x):
    x=np.asarray(x).ravel(); x=x-x.min(); c=np.bincount(x.astype(np.int64)); c=c[c>0]; n=x.size
    return float(np.log2(n)-(c*np.log2(c)).sum()/n)
def Hch(R): # mean over columns of the order-0 entropy, with Miller-Madow-ish table cost included separately
    return float(np.mean([H(R[:,i]) for i in range(R.shape[1])]))
