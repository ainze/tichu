import json,glob,sys,statistics as s
al=[];seen={}
for f in sorted(glob.glob(sys.argv[1]+'/m_*.jsonl')):
    r=[json.loads(l) for l in open(f)]; assert len({x['deal'] for x in r})==4000
    d=[(x['a'],x['b']) for x in r]
    for n,g in (('a-b',lambda a,b:a-b),('(a-b)/2',lambda a,b:(a-b)/2),('(a+b)/2',lambda a,b:(a+b)/2)):
        v=[g(*x) for x in d]; print(f[-14:-6],n,round(s.mean(v),3),'+-',round(1.96*s.stdev(v)/len(v)**.5,3))
    al.append(d); seen[f]=[(x['a'],x['b']) for x in sorted(r,key=lambda x:x['deal'])][:6]
for f,v in seen.items(): print(f[-14:-6],v)
for n,g in (('a-b',lambda a,b:a-b),('(a-b)/2',lambda a,b:(a-b)/2)):
    v=[g(*x) for d in al for x in d]; m=s.mean(v);h=1.96*s.stdev(v)/len(v)**.5
    print('POOL',n,len(v),round(m,3),round(m-h,3),round(m+h,3), 'same',sum(x==0 for x in v)/len(v))
