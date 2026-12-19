"""What the GPU itself needs for one 512-game rollout: one forward per tick for play + critic,
with realistic shrinking batches, dense float32 rows sent from the CPU, sampling on the GPU."""
import sys, time, yaml, torch, numpy as np
torch.set_num_threads(1)
cfg=yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
from tichu_training.cli import train_cotrain as cli
from tichu_training.awr.value_baseline import ValueBaseline
from tichu_training.perfect_info import PERFECT_INFO_DIM
from tichu_training.bc.heads import forward_play_model, HEAD_LOGIT_DIMS
m=cli._build_models(cli._arch_cfg(cfg))["play"].cuda().eval()
c=ValueBaseline(PERFECT_INFO_DIM,hidden=1024,depth=3).cuda().eval()
D=HEAD_LOGIT_DIMS["play"]
def tick(b):
    x=torch.rand(b,PERFECT_INFO_DIM); mk=torch.rand(b,D)>.95; mk[:,0]=True
    t=time.perf_counter()
    with torch.inference_mode():
        x=x.cuda(non_blocking=True); mk=mk.cuda(non_blocking=True); s=torch.full((b,),9,device="cuda")
        lg=forward_play_model(m,x[:,:965],s,mk)["play"].masked_fill(~mk,float("-inf"))
        lp=torch.log_softmax(lg,-1); i=torch.multinomial(lp.exp(),1); p=lp.gather(-1,i); v=c(x)
        torch.cat([i.float().view(-1,1),p,v.view(-1,1)],1).cpu()
    return time.perf_counter()-t
for _ in range(20): tick(512)
for b in (16,64,128,256,512,1024,2048): 
    r=sorted(tick(b) for _ in range(60)); print(b, round(1e3*r[30],2),'ms median per tick', round(1e6*r[30]/b,1),'us/row')
