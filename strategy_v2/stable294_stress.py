"""Exploratory decision-interface stress. No perturbation of motor commands or world state.
Vary explicit last camera chess tracks only (camera) OR the rival position in recorded local features
(radar). The upstream recurrent context stays fixed. These are sensitivity tests, not hardware trials.
"""
import sys,os
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
from pathlib import Path
import numpy as np
from strategy_v2.stable294_data import ROOT,OUT,history,digest,read,save,join
from strategy_v2.stable294_policy import Ensemble,decide
from strategy_v2.reserve_backward import infer,design,restore,select
from strategy_v2.whole294_metrics import paired
SCENARIOS=("clean","cam_x20","cam_x-20","cam_y20","cam_y-20","cam_x5","cam_x-5","rad_x50","rad_x-50","rad_y50","rad_y-50","blind")
def perturb(d,case):
    if case=="clean":return d
    if case not in SCENARIOS:raise ValueError(case)
    z=dict(d)
    if case.startswith("cam") or case=="blind":
        p=z["p"]=d["p"].copy()
        active=p[:,:,13]>.5
        if case=="blind":
            p[active]=0.
        else:
            q=int(case[5:])
            if case[4]=="x":
                p[:,:,0]+=q/3000.*active
                p[:,:,2]+=q/3000.*active
            else:
                p[:,:,1]+=q/1000.*active
                p[:,:,3]+=q/2000.*active
            x,y=p[:,:,0]*3000,p[:,:,1]*1000
            p[:,:,11]=np.where(active,(abs(y)<266.5)&(x>33.5)&(x<366.5),p[:,:,11])
            p[:,:,12]=np.where(active,(abs(y)<266.5)&(x>2633.5)&(x<2966.5),p[:,:,12])
    else:
        shift=int(case[5:])
        for k in ("x","past","long"):
            x=z[k]=d[k].copy()
            j=int(case[4]=="y")
            delta=shift/(1000. if j else 3000.)*(x[:,:,6]>.5)
            x[:,:,2+j]+=delta
            x[:,:,21+j]-=delta
            if j:x[:,:,23]=np.abs(x[:,:,3])
            if k=="x":x[:,:,58:]=x[:,:,:8]-x[:,0:1,:8]
    return z
def collect(tag):
    dest=OUT/tag;keys=["first_act","side","mid_act","tape"]
    keys+=[k+p for k in ("mid_","") for p in ("ready","stage","tracks","x")]
    assert read(dest/"manifest.json")["sha"]==digest(dest/"data.npz")
    with np.load(dest/"data.npz") as h:d={k:h[k] for k in keys}
    with np.load(dest/"choices.npz") as h:base=dict(h)
    model=Ensemble()
    opt=[history(d,False),history(d,True)]
    weights=[restore(k) for k in ("greedy","late")]
    res={}
    for case in SCENARIOS:
        arms=[]
        for j,(arg,ready) in enumerate(opt):
            u=perturb(arg,case)
            f=select(infer(design(u),weights[j]),ready)
            y=decide(model.batch(u,bool(j)),f,ready,bool(j))
            arms.append(dict(whole=f,safe=y["safe_net"][0],mean=y["mean_gate"][0]))
        result={}
        for k,m in zip(("whole","safe","mean"),("whole","safe_net","mean_gate")):
            a=arms[0][k]
            path=3*a+arms[1][k][3*np.arange(len(a))+a]
            if case=="clean":assert np.array_equal(path,base[m])
            result[k]=path
        res[case]=np.stack(list(result.values()),1)
        print(tag,case,flush=True)
    np.savez_compressed(dest/"stress.npz",**res)
def audit():
    packs=[];out=[];source={}
    for tag in ("fixed","noise"):
        path=OUT/tag
        with np.load(path/"stress.npz") as f:packs.append(dict(f))
        with np.load(path/"outcomes.npz") as f:out.append(dict(f))
        assert digest(path/"outcomes.npz")==read(path/"results.json")["outcomes"]
        source[tag]=digest(path/"stress.npz")
    d,z=join(out),join(packs);scope=d["role"]<8
    r=np.arange(len(scope));stats={}
    for case,plans in z.items():
        acc={}
        for i,name in enumerate(("whole","safe","mean")):
            clean=z["clean"][:,i];new=plans[:,i]
            def contrast(a,b):
                sel=scope&d["valid"][r,a]&d["valid"][r,b]
                delta=d["win"][r,a].astype(int)-d["win"][r,b].astype(int)
                alarm=d["match_alert"][r,a].astype(int)-d["match_alert"][r,b].astype(int)
                return dict(n=int(sel.sum()),changed=int((sel&(a!=b)).sum()),net=int(delta[sel].sum()),
                   rescued=int((delta[sel]>0).sum()),lost=int((delta[sel]<0).sum()),alert=int(alarm[sel].sum()))
            acc[name]=dict(versus_clean=contrast(new,clean),versus_control=contrast(new,plans[:,0]))
        stats[case]=acc
    data=dict(code=digest(Path(__file__)),source=source,stats=stats)
    p=OUT/"stress.json"
    if p.exists():assert read(p)==data
    else:save(p,data)
    print("stress cases",len(stats))
if __name__=="__main__":
    if sys.argv[1:]==["--collect"]:
        for t in ("fixed","noise"):collect(t)
    audit()
