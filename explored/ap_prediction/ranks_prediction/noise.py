import sys,json,numpy as np
from common import *; from tap import *; from ent2 import ph_for
r=sys.argv[1]; ph=ph_for(r); x=[x for p,x in chunks(r) if p==50][0]; f=Fit(x); no=phases('none',384)
own=f.run(no,4,common=False,neigh=False)[0]; past=f.run(no,8)[0]; best=f.run(ph,40)[0]; v=lambda R:R.var(0)+1e-3
o={'rec':r,'own_share_of_raw_var':float(np.median(1-v(own)/(x.var(0)+1e-3))),'others_share_of_own_resid_var':float(np.median(1-v(best)/v(own)))}
d=np.abs(np.arange(384)[:,None]-np.arange(384)); same=ph[:,None]==ph
def cc(R):
    k=R.std(0)>.5; c=np.corrcoef(R[:,k].astype(np.float32).T); dd=d[k][:,k]; s=same[k][:,k]; m=lambda q:float(np.median(c[q]))
    return dict(near=m((dd>=1)&(dd<=4)),mid=m((dd>=20)&(dd<=30)),far=m(dd>60),far_same_slot=m((dd>60)&s),far_other_slot=m((dd>60)&~s),top_eig=float(np.linalg.eigvalsh(c)[-1]/len(c)))
o['corr_own']=cc(own); o['corr_best']=cc(best); json.dump(o,open(paths.OUT/f'noise_{r}.json','w')); print(json.dumps(o),flush=True)
