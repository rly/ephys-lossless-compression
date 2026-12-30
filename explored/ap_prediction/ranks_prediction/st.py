import sys; from com import *; from rp6 import Lib
L=Lib(paths.BUILD/f'librp6.{paths.EXT}'); E=rp.ct.CDLL(str(paths.BUILD/f'libresiduals6.{paths.EXT}')); V=rp.V
def f(R): z=(R-R.mean(0))/(R.std(0)+.3); return z.mean(1).std()*np.sqrt(z.shape[1])
for r in [r for r in RECS if not r.startswith(('aind','buz'))][int(sys.argv[1])::4]:
    x=load(r,50); R5=resid(x,NS(r),8,not G14(r))[2]; b=L.comp(x,NS(r),8,not G14(r)); R=np.empty_like(x); assert E.residuals(V(b),V(R))==0; h=np.mean([H(R[:,c]) for c in range(384)]); print(r,round(f(R5.astype(float)),2),round(f(R.astype(float)),2),round(8*len(b)/x.size,3),round(h,3),f'{100*(1-h/(8*len(b)/x.size)):.2f}%')
