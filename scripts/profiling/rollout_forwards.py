"""Net time of one GPU worker chunk by caller; and the featurize calls that are repeats."""
import time, yaml, torch, collections
torch.set_num_threads(1)
cfg=yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
from tichu_training.cli import train_cotrain as cli
from tichu_training.ppo import rollout_parallel as rp, on_device, cotrain
from tichu_eval.full_position_pool import generate_full_position_pool
rp._init_worker(cli._arch_cfg(cfg),1024,3,True,"cuda")
w=r"C:\workbench\tichu\data\runs\cotrain_v8_rulesfix\_rollout_weights.pt"
mk=lambda p,s:rp.RolloutTask(p,w,None,0,9,s,True,True,True)
rp._rollout_chunk(mk(generate_full_position_pool(seed=5,n=51),5))
cur=[None]; N=collections.Counter(); C=collections.Counter(); T=collections.Counter(); R=collections.Counter(); pc=time.perf_counter
P=cotrain.BatchedCoTrainPolicy
for nm in ("act_play_batch","act_schupfen_batch","act_wish_batch","act_dragon_batch","act_call_batch"):
    def mkw(nm,f):
        def g(self,*a):
            k=nm if nm!="act_call_batch" else "call "+a[0]; cur[0]=k; C[k]+=1; R[k]+=len(a[-1]); t=pc(); r=f(self,*a); T["all "+k]+=pc()-t; return r
        return g
    setattr(P,nm,mkw(nm,getattr(P,nm)))
f=on_device.OnDevice.forward
def g(self,*a,**k):
    t=pc(); r=f(self,*a,**k); T["net "+str(cur[0])]+=pc()-t; N[cur[0]]+=1; return r
on_device.OnDevice.forward=g
t=pc()
for s in range(6): rp._rollout_chunk(mk(generate_full_position_pool(seed=100+s,n=51),s))
w_=(pc()-t)/6
print('chunk',round(w_,3))
for k in C: print(f"{k:20s} batches {C[k]/6:7.1f} rows {R[k]/6:7.1f} forwards {N[k]/6:7.1f} net {T['net '+k]/6:.3f}s total {T['all '+k]/6:.3f}s")
