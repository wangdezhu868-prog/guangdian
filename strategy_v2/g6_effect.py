"""Describe action-response support without making off-support causal claims."""
import os
os.environ.update(OMP_NUM_THREADS="3",OPENBLAS_NUM_THREADS="3",MKL_NUM_THREADS="3",CUDA_VISIBLE_DEVICES="")
from pathlib import Path
import numpy as np
from strategy_v2.g6_data import OUT,THRESHOLD,load,save,digest
from strategy_v2.g6_live import ENDS,params,inference
from strategy_v2.g6_report import paired_gain,validate


def auc(y,score):
    pos=score[y]
    neg=score[~y]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:,None]>neg[None]).mean()+.5*(pos[:,None]==neg[None]).mean())


def proper(y,base,alternate,b,d):
    truth=np.eye(base.shape[1])[y]
    e0=((truth-base)**2).sum(1)
    e1=((truth-alternate)**2).sum(1)
    return dict(n=len(y),brier_assume_ppo=float(e0.mean()),brier_direct=float(e1.mean()),
                delta=paired_gain(e1-e0,b,d))


def contrast(data,raw,negative_control=False):
    q,_,_,r,w,s=[a[:,0] for a in np.split(raw,ENDS,axis=-1)]
    b=data["board"]
    d=data["block"]
    treated=data["treated"]
    supported=data["eligible"]&(True if negative_control else treated)
    first=data["y"][:,0,3]
    second=data["observed_alt"]
    observable=(first>=3)&(second>=3)&supported
    active=supported&(second>=0)
    wanted=data["eligible"]&((w[:,0]-q[:,0])>THRESHOLD)
    actual=data["p"][:,1]
    y=np.where(actual==1,0,np.where(actual==0,1,2))
    base=r[:,3:]/r[:,3:].sum(1,keepdims=True).clip(1.e-8)
    other=s[:,3:]/s[:,3:].sum(1,keepdims=True).clip(1.e-8)
    score=.5*np.abs(other-base).sum(1)
    changed=first!=second
    cls=np.zeros((3,3),int)
    np.add.at(cls,(first[observable]-3,second[observable]-3),1)
    high=score>=np.median(score[observable])
    info=dict(n=len(y),supported=int(supported.sum()),requests=int(wanted.sum()),
          supported_requests=int((wanted&supported).sum()),negative_control=negative_control,
          direction_transition_counts=cls.tolist(),comparable=int(observable.sum()),
          observed_changed=int((observable&changed).sum()),score_auc=auc(changed[observable],score[observable]))
    for key,k in (("above_median",high),("below_median",~high)):
        m=k&observable
        info[key]=dict(n=int(m.sum()),changed=int(changed[m].sum()))
    if not negative_control:
        info["terminal"]=proper(y[supported],q[supported],w[supported],b[supported],d[supported])
        info["rival_joint"]=proper(second[active],r[active],s[active],b[active],d[active])
        info["rival_direction_only"]=proper(second[observable]-3,base[observable],other[observable],
                                            b[observable],d[observable])
        # Best and worst possible net wins under arbitrary outcomes on the missing alternative.
        delta=(data["p"][:,1]==1).astype(int)-(data["p"][:,0]==1).astype(int)
        known=int(delta[supported&wanted].sum())
        missing=wanted&~supported
        prior_wins=int((data["p"][:,0][missing]==1).sum())
        info.update(observed_net=known,missing=int(missing.sum()),
                    logical_bounds_net_wins=[known-prior_wins,known+int(missing.sum())-prior_wins])
    return info


def run():
    _,tr,oof=validate()
    result=dict(crossfit=contrast(tr,oof),script=digest(Path(__file__)),fit=digest(OUT/"fit.json"))
    for name in ("test","repeat"):
        d=load(name)
        result[name]=contrast(d,inference(d["x"],params(OUT/"gru.npz")),name=="repeat")
    save(OUT/"effects.json",result)
    print(result)


if __name__=="__main__":
    run()
