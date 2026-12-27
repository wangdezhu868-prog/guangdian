"""Same-state, swapped-car regulation duels. Viewer/controller files from prior studies stay frozen."""
import sys
import numpy as np
from strategy_v2.stable294_trial import read,save,ROOT,OUT,LOCK,digest,install,MODEL
from strategy_v2.stable294_policy import Ensemble,decide
from strategy_v2.both294_eval import actions
from strategy_v2.both294 import Both as Trees

def prepare():
    import strategy_v2.reply294_duel as sim
    info=install()
    parent=sim.PLAN
    original=sim.design
    assert sim.read(parent)==original()
    sim.PATH=OUT/"swap";sim.PLAN=sim.PATH/"plan.json"
    sim.CODES=("whole","safe_net","both_guard","both","free_net")
    sim.PAIRS=((1,0),(0,1),(2,0),(0,2),(3,0),(0,3),(4,0),(0,4),(0,0),(0,0))
    sim.BASE=37100000
    sim.COUNT=480
    class Joint(sim.Both):
        def ready(self):
            super().ready()
            self.net=Ensemble()
            self.tree=Trees()
        def plan(self,t,car,k):
            late=t==740
            ok=sim.fresh(k).cpu().numpy()
            prev=self.moves[700] if late else np.zeros_like(self.start_act)
            x,p,h=sim.features(self.window.cpu().numpy(),sim.flat(self.belief.tracks).cpu().numpy(),self.side_idx,
                self.state[:,0].cpu().numpy(),self.start_act,prev,late)
            past=self.middle if late else self.tape[:,-11:].cpu().numpy()
            sig=sim.fingerprint([self.window,self.state,self.h,self.hist,self.prev_cmd,car,k,sim.flat(self.belief.tracks),
                  sim.wp.to_torch(self.arena.data.qpos),sim.wp.to_torch(self.arena.data.qvel),self.tape])
            if not late and self.current is not None:
                assert self.current[0]==sig
                proposals=self.current[1]
            else:
                query=dict(x=x,p=p,h=h,past=past,long=self.tape[:,::5].cpu().numpy())
                if not late:self.middle=self.window.cpu().numpy().copy()
                menu=actions(query,ok,late,self.tree,self.actor)
                menu.update(decide(self.net.batch(query,late),menu["whole"][0],ok,late))
                proposals=np.stack([menu[code][0] for code in sim.CODES],1)
                if not late:self.current=(sig,proposals)
            self.inputs_at[t]=(sig,ok,proposals)
            choice=proposals[np.arange(2*self.n),self.methods]
            assert not choice[~ok].any()
            self.moves[t]=choice
            return choice
    sim.Both=Joint
    def protocol():
        z=original()
        assert not set(range(sim.BASE,sim.BASE+sim.COUNT)) & set(read(MODEL/"fit.json")["boards"])
        assert read(OUT/"comparison.json")["protocol"]==digest(LOCK)
        assert read(LOCK)["engine"]==info
        z.update(primary="Additional robustness measurement only. Swap safe_net, both_guard, both, free_net against whole under exactly the same 105s snapshot, W1 D.5 L0. No gold. Bootstrap complete layouts. Include two whole v whole repeats.",
           controller=digest(OUT/"comparison.json"),parent=digest(parent),source=digest(ROOT/"stable294_swap.py"),engine=info,
           verifier=digest(ROOT/"stable294_swap_check.py"),weights=digest(MODEL/"history.onnx"),
           previous=digest(ROOT/"results/both294/seal.json"),actors=list(sim.CODES))
        return z
    sim.design=protocol
    return sim
if __name__=="__main__":
    mode=sys.argv[1]
    sim=prepare()
    if mode=="lock":
        sim.PATH.mkdir(exist_ok=True)
        if sim.PLAN.exists():raise FileExistsError(sim.PLAN)
        sim.save(sim.PLAN,sim.design());print(sim.digest(sim.PLAN))
    elif mode in ("smoke","run"):sim.run(mode=="smoke")
    else:raise ValueError(mode)
