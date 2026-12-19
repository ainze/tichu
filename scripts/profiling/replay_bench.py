"""Replay a trace of policy-played Rounds in the Python engine and time the parts a rollout
runs per Decision. `cargo run --release --bin replaybench t.bin` does the same work in Rust.

    python rust/parity/trace.py t.bin --rounds 300 --export <export-dir>
    python scripts/profiling/replay_bench.py t.bin
"""
import struct, sys, time
sys.path.insert(0, "rust/parity")
from collections import defaultdict
from trace import encode
from tichu_engine.bomb_windows import BombWindows
from tichu_engine.card_slots import slot_to_card
from tichu_engine.legality import legal_actions_for, SchupfenPass
from tichu_engine.state import schupfen_start_state
from tichu_eval.play_full import _with_callers
from tichu_training.featurizer import featurize
from tichu_training.action_space import play_intent_index

raw = open(sys.argv[1],'rb').read(); at=0
def rd(f):
    global at
    v=struct.unpack_from(f,raw,at); at+=struct.calcsize(f); return v
T=defaultdict(float); n=0; rounds=0; pc=time.perf_counter
cards=lambda b: frozenset(slot_to_card(i) for i in range(56) if b>>i&1)
while at<len(raw):
    h=rd("<4Q"); sc=rd("<2i"); g=rd("<B")[0]
    state=schupfen_start_state(tuple(map(cards,h)),grand_tichu_callers=frozenset(s for s in range(4) if g>>s&1),start_scores=sc)
    win=BombWindows(); callers=set(); rounds+=1
    while True:
        k=rd("<B")[0]
        if k==0: break
        if k==1:
            callers.add(rd("<B")[0]); state=_with_callers(state,tichu=frozenset(callers)); continue
        actor,inw=rd("<BB"); rd("<3I"); a=raw[at:at+14]; at+=14; rd("<IB"); n+=1
        assert win.next_actor(state)==(actor,bool(inw))
        t0=pc(); ps=state.private_view(actor); t1=pc(); T['view']+=t1-t0
        pend=ps.public.pending_decision
        if a[0]==11:
            act=SchupfenPass(*(slot_to_card(c) for c in a[1:4])); 
            t1=pc(); featurize(ps); T['featurize']+=pc()-t1; legal=None
        else:
            legal=legal_actions_for(ps); t2=pc(); T['legal']+=t2-t1
            featurize(ps); t3=pc(); T['featurize']+=t3-t2
            if pend is None:
                for x in legal:
                    try: play_intent_index(x)
                    except ValueError: pass
            T['index']+=pc()-t3
            act=next(x for x in legal if encode(x)==a)
        t4=pc(); state,done,_=win.apply(state,act,actor,bool(inw),legal=legal if not inw and pend is None else None); T['step']+=pc()-t4
tot=sum(T.values())
print(rounds,'rounds',n,'steps; total',round(tot,3),'s;',round(1e6*tot/n,1),'us/step;',round(1e3*tot/rounds,2),'ms/round')
for k,v in T.items(): print(f"  {k:10s}{1e6*v/n:8.1f} us/step {100*v/tot:5.1f}%")
