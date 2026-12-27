"""Opt-in NumPy G5 option for the existing PhaseLivePolicy. No simulator imports."""
import numpy as np

from strategy_v2.g5_fit import OUT,load_policy
from strategy_v2.g5_option import START,STOP,eligible,observe,route


def install(policy,path=OUT/"model.json"):
    """Attach only to the gold sprint. A missed timing window disables the override."""
    bot=policy.sprint
    if getattr(bot,"action_filter",None) is not None:
        raise ValueError("G5 requires the unmodified sprint policy")
    if bot.opponent_source!="camera":
        raise ValueError("Use the camera gold policy")
    model=load_policy(path)
    side=np.asarray([bot.side])
    state=np.zeros((1,2),np.float32)
    previous=None
    status={}
    def act(car,summary,post,kin,t,chosen,switch):
        nonlocal previous
        tick=bot.tick_count
        b=bot.skills
        if tick==0:
            state.fill(0.)
            previous=None
            status.clear()
            status.update(considered=False,committed=False,steps=0,released=False)
        timed=abs(.15*tick-t)<.075
        if tick==START-4 and timed:
            previous=np.asarray(car[:2],np.float32).copy()
        if tick<START or tick>STOP:
            return chosen,switch
        start=None
        if tick==START:
            if previous is None or not timed:
                return chosen,switch
            obs=observe(car[None],kin[None],bot.belief.tracks[None],side,previous[None],
                        np.asarray([b.exec_skill]),b.exec_meta[None])
            score=model(obs)
            start=eligible(obs)&(score>0.)
            status.update(considered=True,margin=float(score[0]),committed=bool(start[0]))
        on,release,x,y=route(np,tick if timed else STOP,car[None],kin[None],side,state,start)
        if release[0]:
            b.exec_skill=-1
            b.exec_phase=6
            b.exec_meta[:]=0.
            status["released"]=True
        if on[0]:
            b.best_aff[10,0]=1.
            b.best_aff[10,4]=1.5
            b.best_route[10,:,0]=x[0]
            b.best_route[10,:,1]=y[0]
            b.best_pphase[10]=3
            status["steps"]+=1
            return 10,True
        return chosen,switch
    bot.action_filter=act
    return status
