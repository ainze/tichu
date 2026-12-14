"""Summary of `belief_test survive` / `rounds` output (docs/notes/2026-12-14-belief-weighted-deals.md)."""
import json,sys,numpy as np
r=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
print(len(r),'moments, median events',np.median([x['events'] for x in r]),'secs mean/med/p95',np.mean([x['secs'] for x in r]).round(2),np.median([x['secs'] for x in r]).round(2),np.percentile([x['secs'] for x in r],95).round(2))
for n in [k for k in r[0] if k.isdigit()]:
    print('deals',n,'uniform holder prob all/high',np.mean([x[n][0] for x in r],0).round(4))
    for k,s in enumerate((1,.5,.25)):
        a=np.array([x[n][1+k] for x in r],float)
        hi=np.array([x[n][4][0] for x in r])>0
        print(f'  soft {s}: eff median {np.median(a[:,1]):.1f} p25 {np.percentile(a[:,1],25):.1f} >=32 {np.mean(a[:,1]>=32):.2f} | true lift ln median {np.median(a[:,0]):.2f} mean {a[:,0].mean():.2f} p10 {np.percentile(a[:,0],10):.2f} share>0 {np.mean(a[:,0]>0):.2f} | holder {a[:,2].mean():.4f} high {a[hi,3].mean():.4f} | truth ruled out {np.mean(a[:,0]<=-90):.3f}')
