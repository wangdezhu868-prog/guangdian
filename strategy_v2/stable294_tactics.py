"""Goalkeeper choices and matched response / no-response diagnostics. Exploratory only."""
import sys
from pathlib import Path
import numpy as np
from strategy_v2.stable294_tree import extract,FILE,OUT,ROOT,read,save,digest,predict
from strategy_v2.whole294_metrics import paired
from strategy_v2.pulse_data import join,directions,events
def load(path):
    with np.load(path,allow_pickle=False) as f:return dict(f)
def prepare(tag):
    path=OUT/tag
    meta=read(FILE)
    assert digest(path/"data.npz")==read(path/"manifest.json")["sha"]
    assert meta["code"]==digest(ROOT/"stable294_tree.py")
    with np.load(path/"data.npz") as f:
        keys=["tape","first_act","side","board","mid_act","first_mm","mid_mm","mid_cmd"]
        d={k:f[k] for k in keys+[p+k for p in ("mid_","") for k in ("x","tracks","stage","ready")]}
    assert not set(d["board"])&set(meta["boards"])
    (ca,a,ra),(cb,b,rb)=extract(d)
    i=np.arange(len(a))
    plan=predict(ca,a,ra,meta["trees"][0])
    after=predict(cb,b,rb,meta["trees"][1])
    def route(x,y):return x*3+y[3*i+x]
    base=route(a,b)
    assert np.array_equal(base,load(path/"choices.npz")["whole"])
    depart=np.where(ra,1,0)
    send=np.where(ra,2,0)
    forced=route(depart,b)
    hold=route(np.zeros_like(a),b)
    # Physical consequences are outcomes, never controller inputs.
    def norm(v):
        red=d["side"]==0
        if v.ndim==4:red=red[:,None,None]
        f=v.astype(float)
        return np.stack([np.where(red,f[...,2],3000.-f[...,0]),np.where(red,f[...,3],f[...,1])-1000.],-1)*.001
    pre=norm(d["first_mm"][:,-1])
    rivals=norm(d["mid_mm"][:,:,[1,4,9]])
    response=events(pre,rivals)
    act=directions(d["mid_cmd"])
    centers=np.linalg.norm(rivals[:,1:]-rivals[:,:1],axis=-1)
    z=dict(tree_105=route(plan,b),tree_111=route(a,after),tree_both=route(plan,after),whole=base,force=forced,
           send=route(send,b),hold=hold,bank=ca["bank_stage"],home=ca["at_home"],guard=ca["guarding_rival"],
           danger=ca["threat"],ready=ra,
           late_trigger=rb[3*i+a]&cb["threat"][3*i+a]&(~cb["visible_theirs <= 3.5"][3*i+a]),
           visible=~ca["visible_theirs <= 3.5"],behind=ca["estimated_margin <= -0.14"],
           turn=act[:,1:]!=act[:,:1],distance=centers,response=response)
    dest=path/"tactics.npz"
    np.savez_compressed(dest,**z)
    print(tag,{k:int(np.sum(z[k])) for k in ("late_trigger","home","guard")})
def compare(game,plans,z):
    n=len(game["side"]);i=np.arange(n)
    ext=game["role"]<8
    options={k:z[k] for k in ("whole","tree_105","tree_111","tree_both","force","send","hold")}
    def pair(k,base="whole",where=ext,paths=options):
        s=paired(game,paths,where,k,base)
        if not s["n"]:return {"n":0}
        m=k+"_"+base
        return dict(n=s["n"],**s["changes"][m],win=s["effects"][m+"_win"],alert=s["effects"][m+"_match_alert"],points=s["effects"][m+"_points"])
    out={k:pair(k) for k in ("tree_105","tree_111","tree_both")}
    out["late"]=pair("tree_111",where=ext&z["late_trigger"])
    # Evaluate the observed rule only on 105 conditions, using the same frozen 111 policy.
    cohorts={"all":ext,"at_home":z["home"],"bank":z["bank"],"at_home_threat":z["home"]&z["danger"],
          "at_home_visible":z["home"]&z["visible"],"at_home_behind":z["home"]&z["behind"],
          "at_home_no_threat":z["home"]&~z["danger"],"guard":z["guard"],"threat":z["danger"],
          "threat_visible":z["danger"]&z["visible"]}
    for j,key in enumerate(("force","send")):
        r=z["response"][:,j]
        left=(r[:,-1,1]==1)
        back=(r[:,-1,0]==1)
        away=(r[:,-1,1]==2)
        out[key]={}
        for label,group in cohorts.items():
            valid=ext&z["ready"]&group&game["valid"][i,z[key]]&game["valid"][i,z["hold"]]
            s=pair(key,"hold",valid)
            gap=game["score"][i,z[key]].astype(int)-game["score"][i,z["hold"]]
            s.update(turn=int((valid&z["turn"][:,j,1]).sum()),dist150=int((valid&(z["distance"][:,j,-1]>=.15)).sum()),
                 leave=int((valid&left).sum()),returning=int((valid&back).sum()),prevent_leave=int((valid&away).sum()),
                 own_rival_points=gap[valid].sum(0).tolist())
            out[key][label]=s
    # Safe controller's actual 111 correction vs its planned action at 105.
    upstream=plans["safe_net"]//3
    a=np.maximum(0,upstream-1)
    shifted=(upstream>0)&z["turn"][i,a,1]
    out["revision"]={k:pair("safe_net","no_revision",ext&v,plans) for k,v in {
       "all":ext,"issued":upstream>0,"changed":shifted,"unchanged":(upstream>0)&~shifted,"continue":upstream==0}.items()}
    return out
def run():
    data=[];plans=[];results=[];value={}
    for t in ("fixed","noise"):
        path=OUT/t
        m=read(path/"results.json")
        for k in ("outcomes","choices"):assert m[k]==digest(path/(k+".npz"))
        d=load(path/"outcomes.npz");p=load(path/"choices.npz");z=load(path/"tactics.npz")
        assert np.array_equal(z["whole"],p["whole"])
        assert np.array_equal(p["safe_net"]//3,p["no_revision"]//3)
        data.append(d);plans.append(p);results.append(z)
        value[t]=dict(sha=digest(path/"tactics.npz"),study=compare(d,p,z))
    value["combined"]=compare(join(data),join(plans),join(results))
    value["code"]=digest(Path(__file__))
    value["model"]=digest(FILE)
    target=OUT/"tactics.json"
    if target.exists():assert read(target)==value
    else:save(target,value)
    print("tree_111",value["combined"]["tree_111"])
if __name__=="__main__":
    if len(sys.argv)==1:run()
    elif sys.argv[1] in ("fixed","noise"):prepare(sys.argv[1])
    else:raise ValueError(sys.argv[1])
