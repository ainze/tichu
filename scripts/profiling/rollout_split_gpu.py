"""One rollout worker chunk (51 rounds) alone, nets on the GPU; wrap functions for an exclusive split."""
import time, yaml, torch
torch.set_num_threads(1)
cfg=yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
from tichu_training.cli import train_cotrain as cli
from tichu_training.ppo import rollout_parallel as rp, policy, rollout, on_device, cotrain
from tichu_eval.full_position_pool import generate_full_position_pool
import tichu_training.perfect_info as pi
rp._init_worker(cli._arch_cfg(cfg),1024,3,True,"cuda")
w=r"C:\workbench\tichu\data\runs\cotrain_v8_rulesfix\_rollout_weights.pt"
mk=lambda p,s:rp.RolloutTask(p,w,None,0,9,s,True,True,True)
rp._rollout_chunk(mk(generate_full_position_pool(seed=5,n=51),5))
T={};stack=[];pc=time.perf_counter
def wrap(mod,name,b):
    f=getattr(mod,name)
    def g(*a,**k):
        t=pc(); stack.append(0.0)
        try: return f(*a,**k)
        finally:
            d=pc()-t; inner=stack.pop(); T[b]=T.get(b,0)+d-inner
            if stack: stack[-1]+=d
    setattr(mod,name,g)
wrap(on_device.OnDevice,"forward","nets (GPU round trip)")
for mo in (policy,pi,cotrain):
    if hasattr(mo,"featurize"): wrap(mo,"featurize","featurize")
wrap(policy,"legal_actions_for","legal"); wrap(rollout,"legal_actions","legal")
wrap(rollout.BombWindows,"apply","engine step"); wrap(policy,"play_intent_index","index")
wrap(policy,"sample_masked","sampling")
wrap(rp,"trajectories_to_numpy","to numpy"); wrap(rollout,"collect_rollout","glue")
wrap(rp,"_rollout_chunk","load weights, rest")
tot=0;steps=0
for s in range(6):
    p=generate_full_position_pool(seed=100+s,n=51); t=pc(); tr=rp._rollout_chunk(mk(p,s)); tot+=pc()-t; steps+=sum(len(x.steps) for x in tr)
print('per 51-round chunk',round(tot/6,3),'s; recorded steps per round',steps/6/51)
for k,v in sorted(T.items(),key=lambda x:-x[1]): print(f"  {k:24s}{v/6:7.3f}s {100*v/tot:5.1f}%")
