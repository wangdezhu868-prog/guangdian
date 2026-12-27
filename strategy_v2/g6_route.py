"""Optional, explicitly enabled closed-loop bench candidate. Default is untouched."""
import numpy as np
from strategy_v2.g5_option import START,STOP,route,eligible
from strategy_v2.g6_live import PATH,install,inference

LIMIT=.05


def recommendation(x,weights):
    """Only pre-branch local observations are legal inputs."""
    z=inference(np.asarray(x,np.float32)[:,None,:],weights)[:,0]
    gain=z[:,18]-z[:,0]
    return eligible(x)&(gain>LIMIT),gain


def install_bench(policy,path=PATH):
    """Dry-run only. Never install together with another action filter."""
    watch=install(policy,path)
    bot=policy.sprint
    observer=bot.action_filter
    state=np.zeros((1,2),np.float32)
    side=np.array([bot.side])
    report={}
    def act(car,summary,post,kin,t,chosen,switch):
        i=bot.tick_count
        if i==0:
            report.clear()
            report.update(request=False,steps=0,released=False)
            state.fill(0.)
        if i<=START:
            observer(car,summary,post,kin,t,chosen,switch)
        if i<START or i>STOP:
            return chosen,switch
        start=None
        if i==START:
            if watch.error or watch.last is None:
                return chosen,switch
            start,gain=recommendation(watch.frames[0][None],watch.weights)
            report.update(request=bool(start[0]),margin=float(gain[0]))
        if not report["request"]:
            return chosen,switch
        tindex=i if abs(t-.15*i)<.075 else STOP
        on,release,x,y=route(np,tindex,car[None],kin[None],side,state,start)
        b=bot.skills
        if release[0]:
            b.exec_skill=-1
            b.exec_phase=6
            b.exec_meta[:]=0.
            report["released"]=True
        if on[0]:
            b.best_aff[10,0]=1.
            b.best_aff[10,4]=1.5
            b.best_route[10,:,0]=x[0]
            b.best_route[10,:,1]=y[0]
            b.best_pphase[10]=3
            report["steps"]+=1
            return 10,True
        return chosen,switch
    bot.action_filter=act
    return report
