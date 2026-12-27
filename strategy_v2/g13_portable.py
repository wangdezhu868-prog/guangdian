"""CPU feasibility pilot on G12. Uses observed tracks to approximate skill11 support, no match claims."""
import numpy as np
from strategy_v2.g13_plan import G12,SEEDS,FT,N,checked
from strategy_v2.g13_policy import camera_signals
from strategy_v2.portable.skills import SkillLibraryCPU,SKILL_ID
from strategy_v2.portable.obs_builder import build_obs_cpu


def posterior(tr,s):
    # Re-use the residual-score equations from portable/belief.py. Missing transient flag (column 6)
    # and unlogged map-surprise values stay zero. No true piece colors or poses.
    rows=np.zeros((32,9),np.float32)
    rows[:,:6]=tr
    tm,val,age,conf=tr[:,2],tr[:,3],tr[:,4],tr[:,5]
    rem=[]
    for who in (s,1-s):
        ok=(tm==who)&(val>0.)&(age>=0.)&(conf>=.45)
        rem.append(np.clip((45.-val[ok].sum())/max(1,16-ok.sum()),.9,5.5))
    for i,team in enumerate((s,1-s)):
        rows[:,7+i]=np.where(age<0.,0.,np.where(tm<0.,.5*np.where(val>0.,val,.5*sum(rem)),
                                      np.where(tm==team,np.where(val>0.,val,rem[i]),0.)))
    return rows


def estimate(x,tr,side,t):
    if x[11]<=.5:
        return None
    sign=1.-2.*side
    car=np.zeros(7,np.float32)
    car[0]=(x[0] if not side else 3000.-x[0])
    car[1]=1000.+x[20]
    kin=np.zeros(8,np.float32)
    kin[:5]=(car[0]-sign*x[12],car[1]+x[21],sign*x[14],x[22],x[23])
    rows=posterior(tr,side)
    summary=np.zeros(16,np.float32)
    bot=SkillLibraryCPU(side)
    _,aff=bot.evaluate(car,rows,summary,kin,t,True)
    _,mask=build_obs_cpu(side,car,summary,np.zeros(6),kin,bot,t,True)
    checked((mask[11]>.5)==(aff[11,0]>.5),"CPU skill11 feasibility mismatch")
    if aff[11,0]>.5:
        cmd=bot.execute(car,kin,t,11,True)
        checked(bot.exec_skill==11 and np.isfinite(cmd).all(),"CPU skill11 action")
    return mask>.5


def pilot():
    checked(SKILL_ID["gold_spoil"]==11,"Wrong skill ID")
    report={}
    with np.load(G12/"choices.npz") as f:
        action={k:f[k] for k in ("ppo","vision")}
    for j,tag in enumerate(SEEDS):
        with np.load(G12/(tag+".npz"),allow_pickle=False) as z:
            states=z["local"][:,:,FT]
            tr=z["tracks"][:,:,FT]
            live=z["active"][:,:,FT]
            s=z["side"]
            board=z["board"]
        for name,arms in action.items():
            i=np.arange(N)
            a=arms[j*N:(j+1)*N]
            x=states[a,i]
            cam=tr[a,i]
            raw=camera_signals(x,cam,s)["both"]&live[a,i]
            out=report.setdefault(name,dict(double_alert=0,portable11=0,boards=set(),by_batch={}))
            total=0
            for row in np.flatnonzero(raw):
                legal=estimate(x[row],cam[row],int(s[row]),4.2)
                if legal is not None and legal[11]:
                    total+=1
                    out["boards"].add(int(board[row]))
            out["double_alert"]+=int(raw.sum())
            out["portable11"]+=total
            out["by_batch"][tag]=[int(raw.sum()),total]
    for values in report.values():
        values["boards"]=sorted(values["boards"])
    return report


if __name__=="__main__":
    print(pilot())
