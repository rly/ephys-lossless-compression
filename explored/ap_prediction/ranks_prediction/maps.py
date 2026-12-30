import sys,json,h5py,remfile,numpy as np
from elc import manifest as M
R={r.id:r for r in M.load()}; out={}
for i in sys.argv[2:]:
    r=R[i]
    try:
        with h5py.File(remfile.File(f'https://api.dandiarchive.org/api/assets/{r.asset}/download/'),'r') as f:
            es=f[r.series]; e=f['general/extracellular_ephys/electrodes']; ix=es['electrodes'][:]; d={}
            for k in e:
                v=e[k]
                if isinstance(v,h5py.Dataset) and v.shape and v.shape[0]>=len(ix) and k not in('id',):
                    try: q=v[:]; q=[(x.decode() if isinstance(x,bytes) else str(x) if isinstance(x,(h5py.Reference,str)) else float(x)) for x in q[ix]]; d[k]=q
                    except Exception: pass
            out[i]=d; print(i,{k:(v[:6],len(set(v))) for k,v in d.items() if len(set(v))>1},flush=True)
    except Exception as x: print(i,'FAIL',repr(x)[:200],flush=True)
json.dump(out,open(sys.argv[1],'w'))
