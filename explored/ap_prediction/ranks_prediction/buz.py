import sys,json,os; from rp import *; from common import D
import urllib.request as u,h5py,remfile,pcodec; from elc import deltazig_c as dz
R={'buzsaki-ms21-128':'7ac54c41-0d59-47a4-90bd-226158fb6f2e','buzsaki-cgm32-128':None,'buzsaki-e1513f1-128':'a5ab1f7f-d39e-4c10-976a-c11d96c5d074','buzsaki-yutamouse33-96':'c868d4b8-02cf-4b6a-8345-55021c8f37f9','buzsaki-ymv07-64':None,'buzsaki-fcamk3-32':'8c4b16ef-33ff-4bbb-8783-79baf058964e'}
def geo(a):
    if a is None: return None
    m=json.load(u.urlopen(f'https://api.dandiarchive.org/api/assets/{a}/')); f=h5py.File(remfile.File([c for c in m['contentUrl'] if 's3' in c][0]),'r'); e=f['general/extracellular_ephys/electrodes']; g=[x.decode() if isinstance(x,bytes) else x for x in e['group_name'][:]]
    k=e['shank_electrode_number'][:] if 'shank_electrode_number' in e else e['rel_y'][:]
    return sorted(range(len(g)),key=lambda i:(g[i],float(k[i])))
def corder(x):
    d=np.diff(x[:20000].astype(np.float32),axis=0); c=np.abs(np.nan_to_num(np.corrcoef(d.T))); np.fill_diagonal(c,-1); C=len(c); left=set(range(C)); cur=int(np.argmax(c.max(1))); o=[cur]; left.remove(cur)
    while left: l=list(left); cur=l[int(np.argmax(c[cur,l]))]; o.append(cur); left.remove(cur)
    return o
if __name__=='__main__':
  pc=pcodec.ChunkConfig(compression_level=12); H={}
  for r in R:
    g=geo(R[r]); C=int(r.split('-')[-1]); fs=20000 if C!=32 and 'e1513' not in r else 30000; sz={}; n=0
    def add(k,v): sz[k]=sz.get(k,0)+v
    for p in (20,50,80):
      X=np.load(f'{D}/{r}/p{p}.npy')
      for k in (0,5):
        x=np.ascontiguousarray(X[k*fs:(k+1)*fs]); n+=x.nbytes; add('deltazig',len(dz.encode(x))); add('pco12',len(pcodec.standalone.simple_compress(np.ascontiguousarray(x.T).ravel(),pc)))
        O={'file':list(range(C)),'corr':corder(x)}
        if g: O['shank']=g
        for on,o in O.items():
          y=np.ascontiguousarray(x[:,o])
          for NS in (32,16,8):
            if C%NS or C//NS>16: continue
            for K in (6,8,12):
              if on!='file' and K!=8: continue
              b=compress(y,NS,K); assert (decode(b,y.shape)==y).all(); add(f'{on}/NS{NS}/{K}',len(b))
    print(r,{k:round(n/v,3) for k,v in sz.items()},'g',bool(g),flush=True)
