# per recording analysis on 10 s (middle segment): amplitudes, spectrum, linear ceilings, slot noise, DNL, nonstationarity
import sys, json
import numpy as np
from common import *
r=sys.argv[1]
out={'rec':r}
X=np.asarray(seg(r,50)); T,C=X.shape
sd=X.std(0); out['range']=[int(X.min()),int(X.max())]
out['chan_sd']=[float(np.percentile(sd,q)) for q in (5,50,95)]
out['at_-512_or_511_pct']=float(np.mean((X==-512)|(X==511))*100)
out['dead_ch']=int((sd<0.5).sum())
out['distinct_med']=float(np.median([len(np.unique(X[:,i])) for i in range(0,C,8)]))
Y=X[:30000]; D=np.diff(Y.astype(np.int32),axis=0,prepend=0)[1:]
out['H_raw']=Hch(Y); out['H_diff_ch']=Hch(D); out['H_diff_pooled']=H(D)
# spectral matrix, nfft N, Hann, on 10 s float
def specs(N):
    F=np.zeros((N//2+1,C,C),np.complex64); w=np.hanning(N+1)[:N].astype(np.float32); w/=np.sqrt((w**2).sum())
    Z=X.astype(np.float32)-X.mean(0,dtype=np.float64).astype(np.float32)
    hop=N//2; n=(T-N)//hop+1; bs=512
    for s in range(0,n,bs):
        idx=np.arange(s,min(n,s+bs))[:,None]*hop+np.arange(N)
        A=np.fft.rfft(Z[idx]*w[None,:,None],axis=1).astype(np.complex64)  # b,f,c
        A=A.transpose(1,0,2); F+=np.matmul(A.transpose(0,2,1),A.conj())
    return F/n,n
from scipy.special import digamma
def ceil(N):
    S,n=specs(N); neff=n*0.52*1.0*1.9/1.0  # Hann 50% overlap: ~0.95 n effective independent
    neff=n*0.95
    f=np.arange(N//2+1); wt=np.ones(len(f)); wt[0]=wt[-1]=.5; wt/=wt.sum()
    q=1/12
    d=np.real(np.einsum('fii->fi',S)); per=0.5*np.log2(2*np.pi*np.e)+0.5*(wt[:,None]*np.log2(np.maximum(d,1e-6))).sum(0)
    # complex Wishart logdet bias: sum_{i}(digamma(n-i)) - C log n
    b=(digamma(neff-np.arange(C)).sum()-C*np.log(neff))/np.log(2)
    ld=np.array([np.linalg.slogdet(S[k].astype(np.complex128)+1e-6*np.eye(C))[1]/np.log(2) for k in range(len(f))])
    multi=0.5*np.log2(2*np.pi*np.e)+0.5*(wt*(ld-b)).sum()/C
    ev=np.linalg.eigvalsh(S[len(f)//4].astype(np.complex128))[::-1]
    return float(per.mean()),float(multi),S,ev
for N in (32,64):
    p,m,S,ev=ceil(N); out[f'gauss_perch_N{N}']=p; out[f'gauss_multi_N{N}']=m
out['ev_top_share']=[float(x) for x in np.cumsum(ev)[[0,1,3,11,31]]/ev.sum()]
# line noise and PSD: long window, average over channels
N=30000; Z=X.astype(np.float32); Z=Z-Z.mean(0); w=np.hanning(N).astype(np.float32)
P=np.zeros((N//2+1,48))
for s in range(0,T-N+1,N): P+=np.abs(np.fft.rfft(Z[s:s+N,::8]*w[:,None],axis=0))**2
P=P/P.sum(0); Pm=P.mean(1)
out['band_share']={k:float(Pm[a:b].sum()) for k,(a,b) in dict(lt300=(0,300),b300_1k=(300,1000),b1_3k=(1000,3000),b3_6k=(3000,6000),b6_10k=(6000,10000),gt10k=(10000,15001)).items()}
def peak(f0):
    h=[int(round(f0*k)) for k in range(1,41)]; tot=0
    for k in h: tot+=max(0,Pm[k-2:k+3].sum()-5*np.median(Pm[k-15:k+16]))
    return float(tot)
out['line50_share']=peak(50); out['line60_share']=peak(60)
# narrow peaks anywhere
import scipy.ndimage as nd
med=nd.median_filter(Pm,101); pk=(Pm>8*med); out['narrow_peak_share']=float((Pm-med)[pk].sum()); idx=np.where(pk)[0]
out['top_peaks_hz']=[int(i) for i in idx[np.argsort(-(Pm-med)[idx])][:10]]
print(json.dumps(out))
