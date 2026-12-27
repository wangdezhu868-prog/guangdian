"""Secondary forecast transfer audit. Never used for model choice or thresholds."""
from pathlib import Path
import numpy as np
from strategy_v2.g6_trial import TRIAL,SEEDS,LAYOUTS,RIVALS_,validate,report
from strategy_v2.g6_data import OUT,load,read,save,digest,checked,plan
from strategy_v2.g6_live import inference,params
from strategy_v2.g6_effect import proper
from strategy_v2.g6_report import metrics


def assess(raw,domain):
    tag=raw["tag"]
    record=validate(raw,tag)
    shape=record["mask"].shape
    checked(shape==(len(RIVALS_),LAYOUTS,2),"Unexpected axes")
    k=np.repeat(record["keep"][...,None],2,axis=-1).ravel()&np.asarray(raw["context"]["alive"])
    board=np.broadcast_to(np.arange(LAYOUTS)[None,:,None]+SEEDS[tag],shape).ravel()[k]
    old=set(sum(plan()["boards"].values(),[]))
    checked(old.isdisjoint(set(board)),"Layout overlap")
    x=np.asarray(raw["context"]["x"],np.float32)[k]
    use=record["mask"].ravel()[k]
    p=record["out"].reshape(3,-1,10)[:,k]
    first=np.asarray(raw["arms"]["ppo"]["cmd"])[k]
    second=np.asarray(raw["arms"]["gate"]["cmd"])[k]
    return dict(x=x,ppo=p[0,:,1:4].argmax(1),direct=p[1,:,1:4].argmax(1),
        repeat=p[2,:,1:4].argmax(1),board=board,block=np.full_like(board,domain),use=use,
        cmd_changed=(first!=second).any((1,2)),tick=p[1,:,6],margin=np.asarray(raw["context"]["margin"])[k])


def forecast(data):
    y=data["ppo"]
    alt=data["direct"]
    drift=data["repeat"]
    use=data["use"]
    b=data["board"]
    ids=data["block"]
    train=load("train")["y"][:,0,0]
    prior=np.bincount(train[train>=0],minlength=3)
    models={"frequency":np.tile(prior/prior.sum(),(len(y),1))}
    for s in ("motion","snapshot","gru"):
        pred=inference(data["x"][:,None,:],params(OUT/(s+".npz")))[:,0]
        models[s]=pred[:,:3]
    delta=(alt==0).astype(int)-(y==0).astype(int)
    out=dict(ppo=metrics(y,models,b,ids),requested_effect_brier=proper(alt[use],models["gru"][use],pred[use,18:21],b[use],ids[use]))
    for key,k in (("requested",use),("not_requested",~use),("first_cmd_changed",data["cmd_changed"])):
        if not k.any():
            continue
        out[key]=dict(n=int(k.sum()),ppo_wins=int((y[k]==0).sum()),alternative_arm_wins=int((alt[k]==0).sum()),
              ppo_repeat_wins=int((drift[k]==0).sum()),changed_result=int((y[k]!=alt[k]).sum()),
              replay_changed_result=int((y[k]!=drift[k]).sum()),actual_net=int(delta[k].sum()),
              forecast_direct_minus_ppo_wins=round(float(data["margin"][k].sum()),3) if (use[k]).all() else None,
              mean_override_s=round(float(.15*data["tick"][k].mean()),4))
    # Descriptive only. No threshold is re-fit after running the experiment.
    px=models["gru"][:,0]
    x=data["x"]
    slices=out["posthoc_on_requested"]={}
    for name,g in (("prior_below_30",px<.30),("prior_30_70",(px>=.30)&(px<.70)),
                   ("prior_70_plus",px>=.70),("already_pushing",x[:,19]>.5),
                   ("not_pushing",x[:,19]<=.5),("own_in_strip",x[:,5]>0),("no_own_seen_in_strip",x[:,5]==0)):
        k=g&use
        if k.any():
            slices[name]=dict(n=int(k.sum()),ppo_wins=int((y[k]==0).sum()),direct_wins=int((alt[k]==0).sum()),
                repeat_wins=int((drift[k]==0).sum()),observed_net=int(delta[k].sum()),
                expected_net=round(float(data["margin"][k].sum()),3))
    return out


def run():
    report()
    ds={tag:assess(read(TRIAL/(tag+".json")),i) for i,tag in enumerate(SEEDS)}
    ds["pooled"]={k:np.concatenate([v[k] for v in ds.values()]) for k in ds["dr"]}
    final={tag:forecast(v) for tag,v in ds.items()}
    final.update(script=digest(Path(__file__)),audit=digest(TRIAL/"audit.json"))
    save(TRIAL/"transfer.json",final)
    print(final["pooled"])


if __name__=="__main__":
    run()
