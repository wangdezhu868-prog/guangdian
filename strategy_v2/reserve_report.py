"""Held-domain audit and precommitted primary evaluation."""
import sys,os
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from strategy_v2.reserve_protocol import ROOT,OUT,MODEL,LOCK,SETS,ROSTER,digest,save,read
from strategy_v2.reserve_data import checked,batch
from strategy_v2.reserve_play import play,MODES
from strategy_v2.reserve_metrics import predictions,compare,coast,primary,light
from strategy_v2.reserve_net import SPEC,plan
from strategy_v2.reserve_inputs import KEYS
from strategy_v2.pulse_data import join
from strategy_v2.lanes_motion import steer

SEAL=OUT/"selection.json"
def selection():
    assert read(SPEC)==plan()
    train=read(MODEL/"trained.json")
    assert train["source"]==digest(SPEC) and train["data"]==digest(OUT/"data.json")
    assert read(MODEL/"trees.json")["source"]==digest(ROOT/"reserve_tree.py")
    return dict(data=digest(LOCK),versions={k:digest(ROOT/k) for k in ("reserve_play.py","reserve_inputs.py","reserve_metrics.py","reserve_live.py","reserve_tree.py",
        "relay_tree.py","reserve_data.py","reserve_net.py","pulse_forest.py","watch_metric.py","pulse_live.py","reserve_report.py")},
        weights={k:digest(MODEL/k) for k in ("reserve.onnx","tree_mid.npz","tree_late.npz","trained.json","trees.json")},
        primary="reserve vs selective. Only paths used. Both external domains. Same tactical implementation online and offline.",
        secondary=list(MODES),role="Eight external and four frozen relatives scored separately",test=["fixed","noise"])
def motion(d):
    result=dict(n=0,mismatch=0,max_error=0.,adjusted=0)
    first=d["first_act"]>0
    mid=first[:,None]|(d["mid_act"]>0)
    last=mid[:,np.r_[np.arange(9)//3,0]]|(d["act"]>0)
    for k,active in (("first_",first),("mid_",mid),("",last)):
        z=d[k+"motion"]
        assert not z[~active,:,11].any() and (z[~active,:,7:9]==z[~active,:,9:11]).all()
        q=z[active].reshape(-1,12)
        for i in range(0,len(q),4096):
            v=q[i:i+4096]
            xy,j=steer(np,v[:,:2],v[:,2:7],v[:,7:9])
            result["n"]+=len(v)
            result["adjusted"]+=int((j>0).sum())
            result["mismatch"]+=int((j!=v[:,11]).sum())
            result["max_error"]=max(result["max_error"],float(abs(xy-v[:,9:11]).max()))
    return result
def run():
    assert selection()==read(SEAL)
    train=read(MODEL/"trained.json")
    collection=[];orders=[]
    result=dict(selection=digest(SEAL))
    for tag in read(SEAL)["test"]:
        d,proof=checked(tag)
        assert not set(train["boards"]).intersection(d["board"])
        proof["motion"]=motion(d)
        mid=batch(d)
        last=batch(d,True)
        routes,info=play(MODEL,d["tape"],d["first_act"],mid,last)
        r=np.arange(len(d["board"]))
        for key,v in routes.items():
            if key=="repeat":continue
            assert (v//3==d["mid_act"][r,v//3]).all() and (v%3==d["act"][r,v]).all()
        local=light(d)
        s=compare(local,routes)
        s["proof"]=proof
        rows=np.arange(len(d["board"]))
        flag=(d["role"]<8)&d["valid"].all(1)
        onpath=routes["reserve"]//3
        s["freshness"]=dict(n=int(flag.sum()),missing_102=int((flag&~d["first_fresh"]).sum()),
           missing_105=int((flag&~d["mid_ready"][:,0]).sum()),missing_111=int((flag&~d["ready"][rows,3*onpath]).sum()))
        s["coast"]=coast(d,d["role"]<8)
        s["prediction"]={}
        for pre,b in (("mid_",mid),("late_",last)):
            y={k:info[pre+k] for k in KEYS}
            use=(b["role"]<8)&d["valid"].all(1)[b["row"]]
            if pre=="late_":use&=b["action"]==(routes["reserve"][b["row"]]//3)
            s["prediction"][pre[:-1]]=predictions(b,y,info[pre+"tree"],use)
        f=OUT/tag/"decisions.npz"
        np.savez_compressed(f,**info,**routes,mid_pair_label=mid["pair"],late_pair_label=last["pair"])
        s["decisions"]=digest(f)
        print(tag,proof,s["primary"]["effect"]["reserve_selective_win"],flush=True)
        collection.append(local)
        orders.append(routes)
        result[tag]=s
        del d,mid,last
    d=join(collection)
    routes=join(orders)
    paired=result["paired"]=compare(d,routes)
    result["by_role"]={k:primary(d,d["role"]==i,routes) for i,k in enumerate(ROSTER)}
    result["by_entry"]={str(k):primary(d,(d["role"]<8)&(d["first_act"]==k),routes) for k in range(3)}
    m=paired["primary"]
    a=m["effect"]
    result["pass"]=bool(a["reserve_selective_win"]["ci"][0]>0. and a["reserve_selective_alert"]["net"]<=0.)
    save(OUT/"report.json",result)
    print(m["n"],a["reserve_selective_win"],a["reserve_selective_alert"],result["pass"])
if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:
        if SEAL.exists():raise FileExistsError()
        save(SEAL,selection())
    else:
        run()
