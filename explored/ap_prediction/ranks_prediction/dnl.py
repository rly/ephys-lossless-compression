# do some codes occur less often than a smooth distribution predicts, per channel? train on p20, test on p50, conditional on an 8-tap prediction
import sys,json,numpy as np
from common import *; from tap import *
from ent2 import ph_for
r=sys.argv[1]; ph=ph_for(r)
def model(x):
    f=Fit(x); R,h,ch=f.run(ph,8); Y=x[4:].astype(np.int32); return Y,Y-R,R.std(0)
xs={p:x for p,x in chunks(r)}
def expect(Y,P,s,V0,n):
    # E[count of code v] under a discretized Gaussian around the rounded prediction, per channel
    C=Y.shape[1]; K=np.arange(-40,41); obs=np.zeros((C,n)); ex=np.zeros((C,n))
    for c in range(C):
        obs[c]=np.bincount(Y[:,c]-V0,minlength=n)[:n]; h=np.bincount(np.clip(P[:,c]-V0,0,n-1),minlength=n)
        g=np.exp(-K**2/(2*max(s[c],.3)**2)); g/=g.sum(); ex[c]=np.convolve(h,g)[40:40+n]
    return obs,ex
Y,P,s=model(xs[20]); V0=-1100;n=2200
obs,ex=expect(Y,P,s,V0,n)
adc=(np.arange(384)//24)*2+(np.arange(384)%2)   # NP1.0: 32 converters, 12 channels each (even/odd channels of 24)
Yt,Pt,st=model(xs[50])
res={}
def gain(ratio):  # bits per sample saved on the test chunk by reweighting the pmf with ratio(v), renormalized
    K=np.arange(-40,41); g=[]
    for c in range(0,384,4):
        q=np.exp(-K**2/(2*max(st[c],.3)**2)); q/=q.sum(); rr=ratio[c]
        Z=np.convolve(rr,q[::-1],'same')  # sum_k q(k) rr(p+k)
        g.append(np.mean(np.log2(rr[Yt[:,c]-V0])-np.log2(np.maximum(Z[np.clip(Pt[:,c]-V0,0,n-1)],1e-9))))
    return float(np.mean(g))
a=20.
glob=(obs.sum(0)+a)/(ex.sum(0)+a); res['global']=gain(np.repeat(glob[None],384,0))
A=np.stack([(obs[adc==k].sum(0)+a)/(ex[adc==k].sum(0)+a) for k in range(32)]); res['per_adc']=gain(A[adc])
res['per_channel']=gain((obs+a)/(ex+a))
ch=int(np.argsort(ex.max(1))[200]); v=np.argsort(-ex[ch])[:24]; v.sort()
miss=[(int((obs[c][(ex[c]>300)]<0.1*ex[c][(ex[c]>300)]).sum()),int((ex[c]>300).sum())) for c in range(384)]
m=np.array(miss); res['missing_codes_frac']=float(m[:,0].sum()/max(1,m[:,1].sum()))
print(r,{k:round(x,4) for k,x in res.items()},'ch',ch,'v0',int(v[0]+V0),'obs/exp',' '.join('%.1f'%(obs[ch,i]/ex[ch,i]) for i in range(v[0],v[0]+30)),flush=True)
json.dump(res,open(paths.OUT/f'dnl_{r}.json','w'))
