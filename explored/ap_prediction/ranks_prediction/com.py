import sys
import numpy as np,zstandard
import rp
paths=rp.paths
RECS="""
dwiel-np07-ap ibl-cshl047-ap ibl-swc054-p0-ap ibl-swc054-p1-ap ibl-zad025-ap ibl-zad026-ap ibl-zad029-ap jazayeri-perle-ap keyes-ceanpx01-ap
lemerre-147463-ap mohapatra-m489-ap mohapatra-m509-ap mohapatra-m511-ap mohapatra-m536-ap mohapatra-m537-ap mohapatra-m540-ap mohapatra-m541-ap
mohapatra-m542-ap mohapatra-m588-ap mohapatra-m601-ap npultra-zye0031-ap steinmetz-motion1-np2-ap ucl-al031-20191202-ap ucl-al031-20200804-ap
ucl-al032-20191121-ap ucl-al032-20200603-ap ucl-al036-20200214-ap ucl-al036-20200805-ap xiao-260330-ap xiao-260330second-ap xiao-260402-ap
xiao-260402-mpoa2-ap xiao-260408-ap xiao-260416-ap
""".split()  # the 34 raw recordings, less those not extracted here
RECS=[r for r in RECS if (paths.SEGMENTS/r).is_dir()]
G14=lambda r:r.startswith(('ucl','steinmetz')); G2=lambda r:G14(r) or r.startswith(('moh','xiao')); NS=lambda r:32 if G2(r) else 24
grp=lambda r:'np2-14' if G14(r) else 'np2-12' if G2(r) else 'np1'
load=lambda r,p:np.ascontiguousarray(np.load(paths.SEGMENTS/r/f'p{p}.npy',mmap_mode='r')[150000:180000])  # the sixth second of a segment
def resid(x,ns,K=8,ranks=True):
    """bytes, stored values y (ranks or as they are), residuals"""
    b=rp.compress(x,ns,K,ranks=ranks); q=np.frombuffer(b[:8].tobytes(),np.uint32); bl=zstandard.ZstdDecompressor().decompress(b[8:8+q[1]].tobytes(),max_output_size=int(q[0])+64)
    h=np.frombuffer(bl[:32],np.int32); y=rp.ranks(x)[0] if h[7]==1 else x; blob=np.frombuffer(bl+bytes(8),np.uint8); R=np.empty_like(x)
    assert rp.L.rp_resid(rp.V(blob),rp.ct.c_size_t(int(q[0])),rp.V(np.ascontiguousarray(y)),rp.V(R))==0
    return len(b),y,R,h[7]
def H(x): x=np.asarray(x).ravel().astype(np.int64); c=np.bincount(x-x.min()); c=c[c>0]; return float(np.log2(x.size)-(c*np.log2(c)).sum()/x.size)
hm=lambda v:len(v)/sum(1/q for q in v)
