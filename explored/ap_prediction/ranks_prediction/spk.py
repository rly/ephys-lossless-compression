import sys,json,numpy as np,scipy.signal as ss
from common import *; from tap import *
r=sys.argv[1]; NS=int(sys.argv[2]); ph=(np.arange(384)%NS)//2
x=np.array(np.load(f'{D}/{r}/p50.npy',mmap_mode='r')[120000:150000]); f=Fit(x); R=f.run(ph,8)[0]; T,C=R.shape
y=x[4:].astype(np.float32); y=ss.sosfiltfilt(ss.butter(3,[300,6000],'band',fs=30000,output='sos'),y,axis=0).astype(np.float32); 
for s in range(12 if NS==24 else 16): i=ph==s; y[:,i]-=np.median(y[:,i],1,keepdims=True)
mad=np.median(np.abs(y),0)/.6745+1e-3; z=y/mad; o={'rec':r}
def events(th):
    import scipy.ndimage as nd
    m=nd.minimum_filter(z,size=(21,13)); t,c=np.where((z==m)&(z<-th)); k=(t>20)&(t<T-40); return t[k],c[k]
def ln(R,mask=None):   # code length of each sample under its channel's own distribution
    out=np.zeros(R.shape,np.float32); base=np.zeros(C)
    for c in range(C):
        q=R[:,c]-R[:,c].min(); n=np.bincount(q); out[:,c]=-np.log2(n[q]/T)
        if mask is not None: base[c]=H(R[~mask[:,c],c]) if (~mask[:,c]).sum()>3000 else out[:,c].mean()
    return out,base
for th in (5,4):
    t,c=events(th); M=np.zeros((T,C),bool)
    for a,b in zip(t,c): M[a-15:a+30,max(0,b-8):b+9]=True
    l,base=ln(R,M); tot=l.sum(dtype=np.float64); o[f'th{th}']=dict(events=len(t),win_share=float(M.mean()),bits_in=float(l[M].mean()),bits_out=float(base.mean()),ceiling_pct=float(100*(1-base.sum()*T/tot)))
print(r,json.dumps({k:{a:round(b,4) for a,b in v.items()} for k,v in o.items() if k!='rec'}),flush=True)
if len(sys.argv)>3 and o["th5"]["ceiling_pct"]>float(sys.argv[3]):  # third argument: try template subtraction above this ceiling (%)
    # generous template subtraction in the residual domain: templates learned from this chunk and stored for free
    t,c=events(4.5); W=8; P=np.pad(R.astype(np.float32),((0,0),(W,W))); S=np.stack([P[a-10:a+25,b:b+2*W+1] for a,b in zip(t,c)]); n=len(S); s2=R.std(0); s2p=np.pad(s2,(W,W),constant_values=1); sg=np.stack([s2p[b:b+2*W+1] for b in c])[:,None,:]
    Z=(S/sg).reshape(n,-1); best=None
    for K in (min(64,n//8),min(256,n//4)):
        rng=np.random.default_rng(0); 
        G=Z[rng.choice(n,K,False)].copy(); 
        for _ in range(12):
            g2=(G**2).sum(1)+1e-6; pr=Z@G.T; a=pr**2/g2; k=a.argmax(1); al=np.clip((pr[np.arange(n),k]/g2[k]),.3,3)
            for j in range(K):
                i=k==j
                if i.any(): G[j]=(Z[i]*al[i,None]).sum(0)/(al[i]**2).sum()
        al=np.round(al*8)/8; saved=((Z**2).sum(1)-((Z-al[:,None]*G[k])**2).sum(1))/2*np.log2(np.e)
        side=np.log2(T*C/n)+1.44+np.log2(K)+4; free=saved.clip(0).sum()/tot*100; net=(saved-side).clip(0).sum()/tot*100
        tpl=K*35*17*4/tot*100; print('  template subtraction',r,f'K={K} events={n} side={side:.0f} bits/event saved/event median={np.median(saved):.0f} before side info={free:.2f}% net={net:.2f}% storing templates in the chunk would cost {tpl:.2f}%',flush=True)
