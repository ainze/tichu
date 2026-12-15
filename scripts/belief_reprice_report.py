"""Summary of `belief_test reprice` output (docs/notes/2026-12-14-belief-weighted-deals.md)."""
import json,sys,numpy as np
r=[json.loads(l) for l in open(sys.argv[1])]
deal=np.array([x['deal'] for x in r]); real=np.array([x['real'] for x in r],float); d=np.array([x['drawn'] for x in r]); kind=np.array([x['kind'] for x in r]); eff=np.array([x['effective'] for x in r])
def ci(x,g):
    _,i=np.unique(g,return_inverse=True); return f'{x.mean():+.2f} ± {1.96*np.sqrt((np.bincount(i,x-x.mean())**2).sum())/len(x):.2f}'
names=('uniform','soft1','soft.5','soft.25')
for lab,m in (('all',deal>=0),('even (choose)',deal%2==0),('odd (report)',deal%2==1),('card>card',kind==0),('pass>card',kind==1),('card>pass',kind==2)):
    print(lab,m.sum(),'real',ci(real[m],deal[m]))
    for j,n in enumerate(names):
        print('   ',n,ci(d[m,j],deal[m]),'| error',ci(d[m,j]-real[m],deal[m]),'| vs uniform',ci(d[m,j]-d[m,0],deal[m]),'| mse',round(((d[m,j]-real[m])**2).mean()))
print('median effective',np.median(eff,0))
