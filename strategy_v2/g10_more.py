"""Additional side predictor, robustness and warning utility checks after primary G10 analysis."""
from pathlib import Path
import numpy as np
from strategy_v2.g10_report import OUT,ROOT,read,digest,save,checked,load,ID,values,windows,batched,model,scores,multi,paired_gain
from strategy_v2.g10_lane_fit import prep
from strategy_v2.g10_inputs import BINARY,BENCH
from strategy_v2.g9_stress import estimate
from strategy_v2.g9_data import load as load_old


def side(d):
    spec=read(OUT/"lane.json")
    for key,f in spec["models"].items():
        checked(digest(OUT/(key+".npz"))==f["sha256"],"Changed "+key)
    x=prep("test",d)
    active=d["active"][:,ID]
    k,t=np.nonzero(active)
    b=d["board"][k]
    dom=d["domain"][k]
    x=x[active]
    raw=d["x"][k,ID[t]]
    seen=raw[:,11]>.5
    label=d["event"][k,ID[t]]
    single=(label==1)|(label==2)
    with np.load(OUT/"observations.npz") as f:
        preds={m:f[m][:,:,7:12][active] for m in ("fused","vision")}
    preds["lane"]=batched(x,model("event"))
    preds["opposite"]=np.zeros_like(preds["lane"])
    sides={"special":batched(x,model("lane"))[:,1]}
    sides["opposite"]=np.zeros(len(x))
    for v,key in ((0,"random_only_"),(1,"standard_only_")):
        use=dom==v
        sides["opposite"][use]=batched(x[use],model(key+"lane"))[:,1]
        preds["opposite"][use]=batched(x[use],model(key+"event"))
    for m,q in preds.items():
        if m!="opposite":
            sides[m]=q[:,2]/q[:,1:3].sum(1).clip(1.e-9)
    for dt in (0.,.3,.6):
        sides[str(dt)]=np.where(seen,(raw[:,20]+raw[:,21]+dt*raw[:,22]>=0).astype(float),.5)
    out={}
    for name,v in (("all",active[active]),("visible",seen),("unseen",~seen),("standard",dom==0),("random",dom==1),
                   ("central",seen&(abs(raw[:,20]+raw[:,21])<=150.))):
        z=single&v
        y=label[z]==2
        rows=out[name]={}
        for m,q in sides.items():
            p=q[z]>=.5
            match=(p==y).astype(float)
            r=rows[m]=dict(n=len(y),accuracy=round(float(match.mean()),5))
            if m not in ("0.0","0.3","0.6"):
                r["score"]=scores(y,q[z])
            if m=="special":
                for baseline in ("0.0","0.3","0.6","fused","vision"):
                    base=((sides[baseline][z]>=.5)==y).astype(float)
                    r["accuracy_delta_vs_"+baseline]=paired_gain(match-base,b[z],dom[z])
        rows["event"]={m:dict(all=multi(label[v],q[v]),new=scores((label[v]>=1)&(label[v]<=3),q[v,1:4].sum(1),.5)) for m,q in preds.items()}
    return out


def stress(d):
    out={}
    m=model("window_fused")
    cut=read(OUT/"window.json")["limits"]["fused"]
    a,_=estimate()
    y=d["binary"][:,ID[2]]
    for name,params in [("nominal",{}),("on_02",dict(on=.02)),("on_20",dict(on=.2)),
                        ("delay_0",dict(delay=0)),("miss",dict(miss=.2)),("noise",dict(miss=.2,spurious=.03)),
                        ("zero",dict(scale=0.)),("inertial",dict(on=.0422875)),("double",dict(on=.0422875))]:
        local=dict(d)
        if name in ("inertial","double"):
            local["force"]=np.maximum(d["force"]+.011697*a*(1 if name=="inertial" else 2),0.)
        x=values(local,True,**params)
        q=batched(windows(x)[:,ID[2]-4],m)
        out[name]={label:scores(y[:,i],q[:,i],cut[label]) for i,label in enumerate(BINARY[:6])}
    return out


def paired(d):
    old=load_old("test")
    with np.load(OUT/"observations.npz") as f:
        q=f["window_fused"]
    cuts=read(OUT/"window.json")["limits"]["fused"]
    out={}
    for j,t in enumerate(BENCH[:3]):
        row=out[str(t)]={}
        now=d["binary"][:,ID[j]]
        win=old["win"]
        risk=old["risk"]
        for key,col in (("own_now",0),("same_but_slow",2),("continuous",4)):
            contact=now[:,col]
            fire=q[:,j,col]>=cuts[key]
            groups=row[key]={}
            for name,ok in (("trigger",fire),("pass",~fire),("tp",fire&contact),("fp",fire&~contact),
                            ("fn",~fire&contact),("tn",~fire&~contact)):
                sel=ok&d["active"][:,ID[j]]
                stats=groups[name]=dict(n=int(sel.sum()),wins=int(win[sel,0].sum()))
                for arm in ([2] if j==0 else [3,4] if j==1 else []):
                    delta=win[sel,arm]-win[sel,0]
                    if len(delta):
                        stats[str(arm)]=dict(wins=int(win[sel,arm].sum()),risks=[int(risk[sel,k].sum()) for k in (0,arm)],
                             delta=paired_gain(delta,d["board"][sel],d["domain"][sel]))
    return out


if __name__=="__main__":
    d=load("test")
    report=dict(source=digest(Path(__file__)),related=digest(OUT/"report.json"),
                lane=side(d),stress=stress(d),group=paired(d))
    save(OUT/"more.json",report)
    print(report["lane"]["visible"]["special"])
    print(report["group"]["20"]["own_now"]["pass"])
