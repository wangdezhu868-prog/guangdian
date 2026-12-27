"""Held-out 294 mm arena. Four complete alternatives and a fifth responsive policy."""
import sys
import torch
from strategy_v2.watch_collect import Watch,collect,TIMES,OUT,ROOT,RIVALS,ARMS,SETS,save,read,digest,A
from strategy_v2.watch_net import MODEL,PLAN,design,open_net
from strategy_v2.end_net import Committee,augment,choose,MIND,load_model,MODEL as SECOND
from strategy_v2.end_actions import vector
from strategy_v2.watch_rule import recommendations,row

LOCK=OUT/"verify_plan.json"
ARMS5=ARMS+["swing_then_replan"]

def plan():
    return dict(original=design(),train=digest(PLAN),fit=digest(MODEL/"fit.json"),
          domains={k:list(SETS[k]) for k in ("verify","dr")},primary="External rivals, original 102s eligibility, first four valid, paired final wins with same shared PPO tiebreak. Veto vs old probe; superiority only if lower 95% bound positive, inspect coverage and safety. Resample boards 16384 times within each domain.",
          candidate="Single-decision veto takes the previously simulated probe or read when offered. Non-triggers equal read. Rival actions and all subsequent feedback are endogenous.",
          secondary="Five-way all-valid external, realized fifth vs actual read+repeat average. Last two roles use read vs read and read vs press, count regulation only.",
          arms=ARMS5,sources={k:digest(ROOT/k) for k in ("watch_arena.py","watch_gold.py","end_net.py","end_actions.py","mind_net.py")},
          second=digest(SECOND/"second.pt"),prior=digest(MIND/"model"/"ensemble.pt"))

class Trial(Watch):
    def before(self,tag):
        super().before(tag)
        self.observer=open_net()
        self.prior=load_model(MIND/"model")
        self.second_model=Committee()
        self.second_model.load_state_dict(torch.load(SECOND/"second.pt",map_location="cpu",weights_only=True))
        self.second_model=self.second_model.eval().cuda()
        # Exactly one pass per row gets the live follow-up. Store only that pass.
        self.second_actions=torch.full_like(self.idx,-1)
        self.second_inputs=torch.zeros((self.n,429),device=self.device)
        self.second_prior=torch.zeros((self.n,6,3,13),device=self.device)
        self.second_eligible=torch.zeros(self.n,dtype=torch.bool,device=self.device)
    def decide(self,t,car,k,sums):
        assert torch.equal(self.latest,row(torch,self.hist,self.ctx[self.player]))
        x=torch.cat((self.previous,self.latest[:,None]),1)
        status,branch,motion,turn,risk=self.observer(x)
        veto,swing=recommendations(torch,self.flag,self.phase,self.is_fresh,x,status,branch,turn,risk)
        self.first=torch.where(self.arm==4,swing,torch.where(self.arm==3,0,self.arm))
        self.second=torch.zeros_like(self.first)
        self.scores=dict(p_status=status,p_branch=branch,p_motion=motion,p_turn=turn,p_risk=risk,veto=veto,swing=swing)
        self.scores.update(second_actions=self.second_actions,second_inputs=self.second_inputs,
                           second_prior=self.second_prior,second_eligible=self.second_eligible)
    def extra(self):
        return self.scores
    def control(self,t,car,k,sums):
        if t==TIMES[1]:
            ix=self.player
            taken=self.arm==4
            enabled=(self.first>0)&(k[ix,0]>=0)&(k[ix,4]>=0)&(k[ix,4]<.45)
            prior=self.prior(self.hist)[0]
            inp=vector(torch,self.hist,self.ctx[ix],self.state[ix],self.first)
            adv=self.second_model(augment(inp,prior))[1]
            self.second=torch.where(taken&enabled,choose(adv),0)
            self.second_actions[taken]=self.second[taken]
            self.second_eligible[taken]=enabled[taken]
            self.second_inputs[taken]=inp[taken]
            self.second_prior[taken]=prior[taken]
        return super().control(t,car,k,sums)
if __name__=="__main__":
    name=sys.argv[1]
    if name=="freeze":
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,plan())
    elif name in ("verify","dr"):
        assert read(LOCK)==plan()
        collect(name,bot=Trial,labels=ARMS5,metadata=digest(LOCK))
    else:raise ValueError(name)
