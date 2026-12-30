from c4 import *
for r in sys.argv[1:]:
    x=load(r,50)[:15000]; ns=NS(r); C=384; base=np.lexsort((np.arange(C)//ns,np.arange(C)%ns)); S=lambda e:size(zz(e),base,1); o={}
    n,t8,y=taps(x,ns,8,not G14(r)); o['rp5']=8*n/x.size
    e,_,_=fitpred(y,ns,t8); o['ls']=S(e); w=rw(e); ew,_,_=fitpred(y,ns,t8,w); o['wls']=S(ew)
    c=cm(ew,ns,w=w); e2,e20,_=fitpred(y,ns,t8,w,c); o['wls+cm joint']=S(e2); c=cm(e20,ns,w=w); e3,e30,_=fitpred(y,ns,t8,w,c); o['iter2']=S(e3); c=cm(e30,ns,w=w); e3,e30,_=fitpred(y,ns,t8,w,c); o['iter3']=S(e3)
    c=cm(e30,ns,w=w,lane=nb if (nb:=384//ns//4*1+0)>=4 else 4); e4,_,_=fitpred(y,ns,t8,w,c); o['+lane']=S(e4)
    n,t6,_=taps(x,ns,6,not G14(r)); e4,_,_=fitpred(y,ns,t6,w,c); o['t6+cm+lane']=S(e4); n,t12,_=taps(x,ns,12,not G14(r)); e4,_,_=fitpred(y,ns,t12,w,c); o['t12+cm+lane']=S(e4)
    print(f'{r:22s}',' '.join(f'{k} {v:.3f}' for k,v in o.items()),flush=True)
