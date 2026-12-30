# Greedy choice of prediction taps. Every phase of channels has its own list of (dc, lag) taps, with weights per channel.
import sys, json, time
import numpy as np
from common import *
def phases(kind,C):
    c=np.arange(C)
    if kind=='slot': return (c%24)//2          # NP1.0 / Ultra converter slots
    if kind=='mod4': return np.array([0,2,1,3])[c%4]
    if kind=='mod2': return c%2
    if kind=='row2': return ((c//2)%2)
    if kind=='row4': return np.array([0,2,1,3])[(c//2)%4]
    if kind=='none': return np.zeros(C,int)
def lagcov(X,L):
    T,C=X.shape
    Z=np.concatenate([X[L-l:T-l] for l in range(L+1)],1).astype(np.float32); mu=Z.mean(0,dtype=np.float64).astype(np.float32)
    # differenced coordinates keep float32 accurate because values are small integers
    Z-=mu; return (Z.T@Z).astype(np.float64)/len(Z), mu
class Fit:
    def __init__(s,X,L=4,W=24):
        s.X=X; s.T,s.C=X.shape; s.L=L; s.W=W; s.S,s.mu=lagcov(X,L)
    def design(s,ph,common=True):
        """names and, for every channel, the sparse map feature -> lagged samples"""
        C=s.C; names=[]
        P=ph.max()+1
        self_=[(dc,l) for l in range(s.L+1) for dc in range(-s.W,s.W+1) if not(l==0 and dc==0)]
        return self_,(['pm0','ep0','sm1','am1'] if common else [])
    def run(s,ph,K,common=True,allow0=True,quant=8,neigh=True):
        X=s.X; C=s.C; S=s.S; P=ph.max()+1
        cand,com=s.design(ph,common)
        if not neigh: cand=[c for c in cand if c[0]==0]
        # mean features: rows of a matrix M (features x C*(L+1))
        nL=s.L+1; M=[];Mk={}
        def add(k,chs,l):
            v=np.zeros(C*nL); 
            if len(chs): v[l*C+chs]=1/len(chs)
            Mk[k]=len(M); M.append(v)
        for p in range(P):
            add(('pm0',p),np.where(ph==p-1)[0],0); add(('ep0',p),np.where(ph<p)[0],0)
            add(('sm1',p),np.where(ph==p)[0],1); add(('am1',p),np.arange(C),1)
        M=np.array(M); SM=S@M.T; MM=M@SM
        n=C*nL; big=np.zeros((n+len(M)+1,)*2); big[:n,:n]=S; big[:n,n:-1]=SM; big[n:-1,:n]=SM.T; big[n:-1,n:-1]=MM  # last index = null feature
        s.model={}; R=np.zeros((s.T-s.L,C),np.int32); hist=np.zeros((P,K+1)); chosen={}
        Z=[X[s.L-l:s.T-l].astype(np.float32) for l in range(nL)]
        for p in range(P):
            chs=np.where(ph==p)[0]; nc=len(chs); feats=[];idx=[]
            for dc,l in cand:
                q=chs+dc; ok=(q>=0)&(q<C)
                if l==0:
                    if not allow0: continue
                    ok&=ph[np.clip(q,0,C-1)]<p
                    if not ok.any(): continue
                    # keep only taps usable by most of the channels of the phase
                    if ok.mean()<.8: continue
                idx.append(np.where(ok,l*C+q,-1)); feats.append((dc,l))
            for k in com:
                if k in('pm0','ep0') and (p==0 or not allow0): continue
                idx.append(np.full(nc,n+Mk[(k,p)])); feats.append((k,))
            idx=np.array(idx).T  # nc x F
            I=np.concatenate([chs[:,None],idx],1); I=np.where(I<0,n+len(M),I)
            G=big[I[:,:,None],I[:,None,:]].copy(); G0=G.copy()   # nc x (F+1) x (F+1)
            sel=[]; hist[p,0]=0.5*np.log2(G[:,0,0]+1/12).mean()
            for k in range(K):
                d=np.einsum('cii->ci',G); d0=np.einsum('cii->ci',G0)
                good=d>1e-4*d0+1e-9
                red=np.where(good,G[:,0,:]**2/np.where(good,d,1),0); red[:,0]=0
                obj=np.log(np.maximum(G[:,0,0][:,None]-red,1e-3)).mean(0); obj[0]=1e9; obj[sel]=1e9
                j=int(obj.argmin()); sel.append(j)
                g=G[:,:,j]; dj=np.where(good[:,j],G[:,j,j],np.inf); G=G-g[:,:,None]*g[:,None,:]/dj[:,None,None]
                hist[p,k+1]=0.5*np.log2(G[:,0,0]+1/12).mean()
            sub=np.array(sel); A=G0[:,sub[:,None],sub[None,:]]; b=G0[:,sub,0]
            A=A+np.eye(len(sub))*(1e-5*np.einsum('cii->c',A)[:,None,None]/len(sub)+1e-6)
            w=np.linalg.solve(A,b[:,:,None])[:,:,0]
            if quant: w=np.round(w*2**quant)/2**quant
            pred=np.zeros((s.T-s.L,nc),np.float32); mu=np.zeros(nc)
            for i,j in enumerate(sel):
                f=feats[j-1]
                if len(f)==2:
                    q=chs+f[0]; ok=(q>=0)&(q<C); 
                    if f[1]==0: ok&=ph[np.clip(q,0,C-1)]<p
                    F=np.where(ok,Z[f[1]][:,np.clip(q,0,C-1)],0)
                else:
                    v=M[Mk[(f[0],p)]].reshape(nL,C); l=int(np.argmax(np.abs(v).sum(1))); F=np.round(Z[l]@v[l].astype(np.float32))[:,None]
                pred+=F*w[:,i].astype(np.float32)
            y=Z[0][:,chs]; off=np.round((y-pred).mean(0))
            R[:,chs]=y-np.round(pred+off); chosen[p]=[feats[j-1] for j in sel]; s.model[p]=(chs,chosen[p],w,off)
        wt=np.bincount(ph)/C
        return R,(hist*wt[:,None]).sum(0),chosen
def costs(R):
    """bits per sample under several idealized coders"""
    s=np.abs(R).mean(0); o=np.argsort(s); g8=np.mean([H(R[:,o[i::1]][:, :0]) if False else H(R[:,b]) for b in np.array_split(o,8)])
    return dict(pooled=H(R),cls8=float(g8),perch=Hch(R))
if __name__=='__main__':
    r=sys.argv[1]; out={'rec':r}
    X=next(iter([x for p,x in chunks(r) if p==50]))
    t=time.time(); f=Fit(X); 
    D=np.diff(X.astype(np.int32),axis=0)[3:]; out['diff']=costs(D)
    kinds=dict(own4=('none',4,False,False),own2=('none',2,False,False),past8=('none',8,True,True),
      slot4=('slot',4,True,True),slot8=('slot',8,True,True),slot16=('slot',16,True,True),slot40=('slot',40,True,True),
      mod4_8=('mod4',8,True,True),mod2_8=('mod2',8,True,True),row4_8=('row4',8,True,True),slot8nocm=('slot',8,False,True))
    for k,(ph,K,com,ne) in kinds.items():
        R,h,ch=f.run(phases(ph,X.shape[1]),K,com,neigh=ne); out[k]=costs(R); 
        if k in('slot8','mod4_8'): out[k+'_taps']={int(p):[str(x) for x in v] for p,v in ch.items()}
    out['sec']=time.time()-t; json.dump(out,open(paths.OUT/f'tap_{r}.json','w'))
    print(r,' '.join(f"{k}:{v['pooled']:.3f}/{v['cls8']:.3f}/{v['perch']:.3f}" for k,v in out.items() if isinstance(v,dict) and 'pooled' in v),round(out['sec']),flush=True)
