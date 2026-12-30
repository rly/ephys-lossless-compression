# slow upper limits: small neural net on many inputs, after the per-chunk linear model. Train on the first 0.7 s, test on the last 0.3 s.
import sys,json,time,numpy as np,torch,torch.nn as nn
# usage: nn.py recording steps
from common import *; from tap import *; from ent2 import ph_for
torch.set_num_threads(2); torch.manual_seed(0)
r=sys.argv[1]; ph=ph_for(r); x=[x for p,x in chunks(r) if p==50][0]
f=Fit(x); R40,_,_=f.run(ph,40); R8,_,_=f.run(ph,8); T,C=R40.shape; x=x[4:].astype(np.float32); x-=x.mean(0)
sd=R40.std(0)+.3; E=np.pad((R40/sd).astype(np.float32),((0,0),(16,16))); XX=np.pad((x/sd).astype(np.float32),((0,0),(16,16)))
phx=np.pad(ph,16,constant_values=99); L=8; NB=np.arange(-12,13)
rng=np.random.default_rng(0)
def batch(t,c):
    F=[]
    for l in range(1,L+1): F.append(E[(t-l)[:,None],c[:,None]+16+NB]); 
    for l in range(1,3): F.append(XX[(t-l)[:,None],c[:,None]+16+NB]-XX[(t-l)[:,None],c[:,None]+16])
    now=E[t[:,None],c[:,None]+16+NB]*(phx[c[:,None]+16+NB]<ph[c][:,None]); F.append(now)
    F.append(np.stack([E[t-l].mean(1) for l in range(1,3)],1)) ; F.append(np.log(np.abs(E[t-1]).mean(1)+.1)[:,None]); 
    F.append(np.eye(24 if ph.max()==11 else 32,dtype=np.float32)[c%(24 if ph.max()==11 else 32)])
    return torch.from_numpy(np.concatenate(F,1).astype(np.float32)),torch.from_numpy(R40[t,c].astype(np.float32)),torch.from_numpy(sd[c].astype(np.float32))
a,b,_=batch(np.array([20]),np.array([5])); D=a.shape[1]
net=nn.Sequential(nn.Linear(D,192),nn.GELU(),nn.Linear(192,192),nn.GELU(),nn.Linear(192,6)); net[-1].weight.data.mul_(.01); net[-1].bias.data.zero_()
def nll(o,y,s):
    w=torch.log_softmax(o[:,:2],1); m=o[:,2:4]*s[:,None]; sg=torch.exp(o[:,4:6].clamp(-3,3))*s[:,None]; y=y[:,None]
    N=torch.distributions.Normal(0,1); p=(N.cdf((y+.5-m)/sg)-N.cdf((y-.5-m)/sg)).clamp_min(1e-9); return -torch.logsumexp(w+torch.log(p),1)/np.log(2)
te_t=rng.integers(21500,T,40000); te_c=rng.integers(0,C,40000); te=batch(te_t,te_c)
with torch.no_grad(): base=float(nll(torch.zeros(40000,6),te[1],te[2]).mean())
opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2); t0=time.time(); N=int(sys.argv[2]); S=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,N)
for i in range(N):
    tt=rng.integers(20,21000,96).repeat(24); cc=rng.integers(0,C,96*24); q=batch(tt,cc); loss=nll(net(q[0]),q[1],q[2]).mean(); opt.zero_grad(); loss.backward(); opt.step(); S.step()
with torch.no_grad(): v=float(nll(net(te[0]),te[1],te[2]).mean())
o=dict(rec=r,perch8=Hch(R8),perch40=Hch(R40),lin40_nll=base,nn_nll=v,gain=base-v,sec=time.time()-t0); json.dump(o,open(paths.OUT/f'nn_{r}.json','w')); print({k:(round(z,3) if isinstance(z,float) else z) for k,z in o.items()},flush=True)
