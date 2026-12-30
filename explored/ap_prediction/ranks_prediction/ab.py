import sys; from com import *; from rp6 import Lib
A,B=Lib(paths.BUILD/f'librp6-nogroups.{paths.EXT}'),Lib(paths.BUILD/f'librp6-noshared.{paths.EXT}')
for r in [r for r in RECS if not r.startswith(('aind','buz'))][int(sys.argv[1])::4]:
    v=[0,0]
    for p in (20,50,80):
        x=load(r,p); 
        for i,L in enumerate((A,B)): v[i]+=len(L.comp(x,NS(r),8,not G14(r)))
    print(r,3*x.nbytes/v[0],3*x.nbytes/v[1],flush=True)
