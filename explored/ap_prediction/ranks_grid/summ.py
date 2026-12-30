import json,os,statistics as st
from elc import manifest
O=[r for r in manifest.select(None)]
rows=[]
for r in O:
    try: s=json.load(open(os.environ['DZ_BUILDS']+f'/out/size-{r.id}.json')); t=json.load(open(os.environ['DZ_BUILDS']+f'/out/time-{r.id}.json'))
    except FileNotFoundError: continue
    N=['main','ranks','grid','pco12']; R={n:s['raw']/s['sizes'][n] for n in N}
    E={n:t['raw']/min(a for a,_ in t['times'][n])/1e6 for n in N}; D={n:t['raw']/min(b for _,b in t['times'][n])/1e6 for n in N}
    g='raw' if r.raw else ('offgrid' if 'vc-' in r.id else ('step<2' if R['grid']==R['main'] or r.id[5:11] in('682745','741753','790025','796263','836656','890751') else ('NP2 3.91' if 'np2' in r.id else 'NP1 12.02')))
    rows.append((g,r.id,R,E,D))
hm=lambda v:len(v)/sum(1/x for x in v)
if __name__=='__main__':
    for g in ['raw','step<2','NP1 12.02','NP2 3.91','offgrid']:
        q=[x for x in rows if x[0]==g]
        for _,i,R,E,D in q: print(f"{i:24s}",*[f"{R[n]:.3f}" for n in R],'| E',*[f"{E[n]:4.0f}" for n in E],'| D',*[f"{D[n]:4.0f}" for n in D])
        print('  ==',g,len(q),'HM',*[f"{hm([x[2][n] for x in q]):.3f}" for n in R],'| E',*[f"{st.median(x[3][n] for x in q):.0f}" for n in R],'| D',*[f"{st.median(x[4][n] for x in q):.0f}" for n in R],'| ranks/main E %.2f D %.2f  grid/main E %.2f D %.2f'%tuple(st.median(x[k][a]/x[k]['main'] for x in q) for a in('ranks','grid') for k in(3,4)))
