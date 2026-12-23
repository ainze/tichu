import numpy as np, sys, glob
sys.path.insert(0,'.')
from train_ranges_net import HEAD
def heads(path, limit=None):
    raw=open(path,'rb').read(); at=0; out={}
    while at+HEAD.itemsize<=len(raw):
        h=np.frombuffer(raw,HEAD,1,at)[0]; at+=HEAD.itemsize+6*int(h['nnz'])
        out.setdefault(int(h['deal']),[]).append(h['label'].tobytes())
        if limit and len(out)>limit*2 and False: break
    return out
orig={}
raw=open('data/part1.bin','rb').read(300_000_000); at=0
while at+HEAD.itemsize<=len(raw):
    h=np.frombuffer(raw,HEAD,1,at)[0]; k=int(h['nnz']); at+=HEAD.itemsize+6*k
    if at>len(raw): break
    orig.setdefault(int(h['deal']),[]).append(h['label'].tobytes())
print("orig deals sampled",len(orig),"max id",max(orig))
for f in sorted(glob.glob('data/seed*.bin')):
    g=heads(f); common=[d for d in g if d in orig]
    same=sum(sorted(g[d])==sorted(orig[d]) for d in common)
    print(f,len(g),"deals; in orig sample",len(common),"identical",same)
