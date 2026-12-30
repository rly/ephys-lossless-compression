import sys; from com import *
r=sys.argv[1]; x=load(r,50); n,y,R,tab=resid(x,NS(r),8,not G14(r)); T,C=R.shape; z=(R-R.mean(0))/(R.std(0)+.3)
c=z.T@z/T; w,V=np.linalg.eigh(c); np.set_printoptions(linewidth=220,precision=2,suppress=True)
print(r,'eig',w[-12:])
i=np.arange(C); ns=NS(r)
# mean correlation by channel distance and by slot relation
for lag in (0,1,2,3):
    c=z[lag:].T@z[:T-lag]/T; sl=(i%ns)//2; ds=(sl[:,None]-sl[None]); far=abs(i[:,None]-i[None])>16
    print('lag',lag,'corr of far channels by slot difference (now - other)',np.array([c[(ds==d)&far].mean() for d in range(-(ns//2)+1,ns//2)]))
    f=[c[(i[:,None]-i[None])==d].mean() for d in (1,2,3,4,8,12,16,24,32,48,64,96,128,192)]; print('   by distance',np.array(f))
c=z.T@z/T; np.fill_diagonal(c,0)
for q in (100,101,201): o=np.argsort(-abs(c[q]))[:14]; print('ch',q,'top partners',[(int(a-q),round(float(c[q,a]),2)) for a in o])
