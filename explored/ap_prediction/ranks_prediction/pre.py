# weights trained per probe (leave whole labs out) vs fitted per chunk. usage: pre.py recording [nodwiel], to leave dwiel-np07-ap out of the training set
import sys,json,os,numpy as np
from common import *; from tap import *
NP=[r for r in RECS if 'mohapatra' not in r]
lab=lambda r:'ibl' if r.startswith('ibl') else r
ph=phases('slot',384); K=8; CD=paths.OUT/'cov'; os.makedirs(CD,exist_ok=True)
def norm_cov(r):
    fn=f'{CD}/{r}.npy'
    if os.path.exists(fn): return np.load(fn)
    x=[x for p,x in chunks(r) if p==20][0]; f=Fit(x); f.run(ph,8); 
    R=f.run(ph,8)[0]; S=f.S/np.median(R.var(0)); np.save(fn,S.astype(np.float32)); return S
def design(taps,chs):   # list of index arrays into lagged samples, -1 where missing
    out=[]
    for dc,l in taps:
        q=chs+dc; ok=(q>=0)&(q<384); 
        if l==0: ok&=ph[np.clip(q,0,383)]<ph[chs[0]]
        out.append(np.where(ok,l*384+q,-1))
    return np.array(out).T
def solve(S,taps,tie,ridge=1e-5):
    n=len(S); G=np.zeros((n+1,n+1)); G[:n,:n]=S; W=np.zeros((384,K))
    for p in range(12):
        chs=np.where(ph==p)[0]; I=design(taps[p],chs); I=np.where(I<0,n,I); A=G[I[:,:,None],I[:,None,:]]; b=G[I,chs[:,None]]
        if tie:
            s=chs%24
            for u in np.unique(s): A[s==u]=A[s==u].sum(0); b[s==u]=b[s==u].sum(0)
        A=A+np.eye(K)*(ridge*np.einsum('cii->c',A)/K+1e-6)[:,None,None]; W[chs]=np.linalg.solve(A,b[:,:,None])[:,:,0]
    return np.round(W*1024)/1024
def resid(x,taps,W):
    T=len(x); R=np.zeros((T-4,384),np.int32); Z=[x[4-l:T-l].astype(np.float32) for l in range(5)]
    for p in range(12):
        chs=np.where(ph==p)[0]; I=design(taps[p],chs); pr=np.zeros((T-4,32),np.float32)
        for k in range(K): i=I[:,k]; pr+=np.where(i>=0,Z[max(0,taps[p][k][1])][:,np.clip(i,0,None)%384],0)*W[chs,k].astype(np.float32)
        y=Z[0][:,chs]; R[:,chs]=y-np.round(pr+np.round((y-pr).mean(0)))
    return R
def cov_small(x): return lagcov(x,4)[0]
r=sys.argv[1]; tr=[q for q in NP if lab(q)!=lab(r) and not(len(sys.argv)>2 and 'dwiel' in q)]; o={'rec':r}
def taps_from(S):
    f=Fit.__new__(Fit); f.X=np.zeros((64,384),np.int16); f.T,f.C=64,384; f.L=4; f.W=24; f.S=S; f.run(ph,K,common=False); return {p:f.model[p][1] for p in range(12)}
w=lambda q:1/sum(lab(z)==lab(q) for z in tr)
S=sum(w(q)*norm_cov(q).astype(np.float64) for q in tr); TP=taps_from(S); Wtie=solve(S,TP,True); Wch=solve(S,TP,False)
bank=[solve(norm_cov(q).astype(np.float64),TP,True) for q in tr]
x=[x for p,x in chunks(r) if p==50][0]
c8=lambda R:costs(R)['cls8']
for name,xx in (('1s',x),('0.1s',x[9000:12000]),('0.02s',x[9000:9604])):
    n=(len(xx)-4)*384; ct=lambda k:k*10/n; a={}
    H8=lambda R:(np.mean([np.log2(np.maximum(1,1))])*0)+c8(R)
    # Gaussian code length avoids the bias of empirical entropy on short chunks
    def L(R): v=np.maximum((R.astype(float)**2).mean(0),.05); return float((0.5*np.log2(2*np.pi*np.e*(v+1/12))).mean())
    Sx=cov_small(xx)
    a['diff']=L(np.diff(xx.astype(np.int32),axis=0)[3:])
    a['pre_tied']=L(resid(xx,TP,Wtie)); a['pre_perch']=L(resid(xx,TP,Wch)); bb=[L(resid(xx,TP,B)) for B in bank]; a['pre_bank_best']=min(bb)
    a['fit_tied']=L(resid(xx,TP,solve(Sx,TP,True)))+ct(24*K)
    rg=1e-5
    a['fit_perch']=L(resid(xx,TP,solve(Sx,TP,False,rg)))+ct(384*K)
    if name!='0.02s':
        t2=taps_from(Sx); a['fit_perch_owntaps']=L(resid(xx,t2,solve(Sx,t2,False)))+ct(384*K+96)
    o[name]=a
json.dump(o,open(paths.OUT/f'pre_{r}.json','w'))
for n in ('1s','0.1s','0.02s'): print(r,n,{k:round(v,3) for k,v in o[n].items()},flush=True)
