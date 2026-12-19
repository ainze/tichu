"""Count the GPU batches one 512-game rollout would need if every game always offers its next net Decision."""
import sys, yaml, torch, collections, json
torch.set_num_threads(1)
cfg=yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
from tichu_training.cli import train_cotrain as cli
from tichu_training.ppo import rollout_parallel as rp, rollout, cotrain
from tichu_eval.full_position_pool import generate_full_position_pool
rp._init_worker(cli._arch_cfg(cfg),1024,3,True,"cuda")
w=r"C:\workbench\tichu\data\runs\cotrain_v8_rulesfix\_rollout_weights.pt"
runs=[]; seq=collections.defaultdict(list); base=[0]
d0=rollout._drive
def drive(r,*a,**k): runs[:]=r; d0(r,*a,**k); base[0]+=len(r)
rollout._drive=drive
P=cotrain.BatchedCoTrainPolicy
for nm,kd in (("act_play_batch","play"),("act_schupfen_batch","schupfen"),("act_wish_batch","wish"),("act_dragon_batch","dragon"),("act_call_batch",None)):
    def mkw(f,kd):
        def g(self,*a):
            k=kd or a[0]
            if k!="grand":
                ix={id(r.state):i for i,r in enumerate(runs)}
                for d in a[-1]: seq[base[0]+ix[id(d[2])]].append(k)
            return f(self,*a)
        return g
    setattr(P,nm,mkw(getattr(P,nm),kd))
for s in range(8): rp._rollout_chunk(rp.RolloutTask(generate_full_position_pool(seed=200+s,n=64),w,None,0,9,s,True,True,True))
S=list(seq.values()); print(len(S),'games, net decisions a game',sum(map(len,S))/len(S),'longest',max(map(len,S)))
T={16:2.55,64:2.19,128:2.52,256:2.78,512:2.77,1024:3.82,2048:6.71}
def cost(b): return T[min((k for k in T if k>=b),default=2048)]
ms=0;n=0;nt=0
for t in range(max(map(len,S))):
    c=collections.Counter(x[t] for x in S if t<len(x)); n+=len(c); nt+=1; ms+=sum(cost(v) for v in c.values())
print('ticks',nt,'batches (one per net per tick)',n,'GPU+copy+sampling',round(ms/1e3,2),'s (plus 4 grand batches)')
m1=sum(cost(sum(1 for x in S if t<len(x))) for t in range(nt)); print('if only the play net mattered',round(m1/1e3,2),'s')
