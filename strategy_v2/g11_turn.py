"""Post-hoc 8 s acceleration and outcome erosion. Full cross-tables, no score filtering."""
from strategy_v2.g11_time import paired_events
from strategy_v2.g11_design import OUT,read,save,digest,checked
from pathlib import Path
import numpy as np


def states(x,t,j):
    return np.where((x[:,j]>0)&(x[:,j]<=t),x[:,j+1],3).astype(int)


def cross(x):
    early=[states(x,8,j) for j in [5,7]]
    final=[states(x,60,j) for j in [5,7]]
    table=np.zeros((4,)*4,int)
    np.add.at(table,(*early,*final),1)
    n=int(len(x))
    first=table.sum((2,3))
    last=table.sum((0,1))
    stable=table[3,0,0,0]
    postponed=table[0,3,0,0]
    improved=table[1:,0,1:,0].sum()
    lost_early=table[0,1:,0,1:].sum()
    acceleration=int(stable-postponed)
    flips=int(improved-lost_early)
    checked(acceleration+flips==first[:,0].sum()-first[0].sum(),"Time attribution")
    checked(last.sum()==n,"Accounting")
    return dict(n=n,eight=first.tolist(),sixty=last.tolist(),earlier_both_win=int(stable),
        later_both_win=int(postponed),earlier_gain=int(improved),earlier_loss=int(lost_early),
        timing=acceleration,outcome=flips,details=table.tolist())


if __name__=="__main__":
    x,_=paired_events()
    cases={"all":x,"main":x[x[:,1]==0],"random":x[x[:,1]==1]}
    report=dict(source=digest(Path(__file__)),prior=digest(OUT/"time.json"),
       dimensions=["8 PPO","8 G11","60 PPO","60 G11"],states=["own","rival","both","not_yet"])
    for name,m in cases.items():
        s=report[name]=cross(m)
        print(name,{k:v for k,v in s.items() if k!="details"})
    save(OUT/"turn.json",report)
