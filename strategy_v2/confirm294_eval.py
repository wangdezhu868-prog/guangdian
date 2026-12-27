"""Independent greedy confirmation. Emit one manifest for each stage and paired audit, never fit to test."""
import os,sys
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from strategy_v2 import confirm294 as trial
from strategy_v2.reserve_protocol import ROOT,MODEL,ROSTER,digest,read,save
from strategy_v2.reserve_metrics import predictions,coast,light,group
from strategy_v2.reserve_report import motion
from strategy_v2.reserve_play import play
from strategy_v2.reserve_backward import design,restore,infer,select,run
from strategy_v2.reserve_inputs import KEYS
from strategy_v2.pulse_data import join

def configure():
    # Distinct module-level destination. Retain pulse_arena's original parent lock when auditing provenance.
    assert trial.protocol()==read(trial.LOCK)
    data=trial.data
    data.OUT,data.LOCK,data.SETS,data.protocol=trial.OUT,trial.LOCK,trial.SETS,trial.protocol
    assert data.protocol()==read(trial.LOCK)

def choose(mid,last):
    # All three inputs correspond to one side's own estimator, no observer labels.
    def values(batch,name):
        x=design({k:batch[k] for k in ("x","p","h")})
        score=infer(x,restore(name))
        assert np.isfinite(score).all() and (score[:,0]==0).all()
        return score,select(score,batch["legal"])
    q,a=values(mid,"greedy")
    w,b=values(last,"late")
    ix=3*np.arange(len(a))+a
    return 3*a+b[ix],q,w

def pair(d,plans,scope):
    primary={k:plans[k] for k in ("greedy","selective")}
    return group(d,scope,primary,[("greedy","selective")])

def evaluate(d,p):
    ext=d["role"]<8
    comps=[(k,"selective") for k in p if k!="selective"]+[("greedy",k) for k in ("max","relay","reserve","raw","only111","afterprobe","repeat")]
    return dict(primary=pair(d,p,ext),selfplay=pair(d,p,~ext),
                external=group(d,ext,p,comps,True),internal=group(d,~ext,p,comps,True))

def compute(d,proof):
    assert not set(read(MODEL/"back.json")["fit_boards"])&set(d["board"])
    proof["motion"]=motion(d)
    assert not proof["motion"]["mismatch"] and proof["motion"]["max_error"]==0
    mid=trial.data.batch(d)
    last=trial.data.batch(d,True)
    ids,q,w=choose(mid,last)
    variants=run(mid,last)
    assert np.array_equal(ids,variants["greedy"])
    routes,info=play(MODEL,d["tape"],d["first_act"],mid,last)
    p={k:routes[k] for k in ("selective","repeat","reserve","commit","tree","relay","raw")}
    p.update(variants)
    # Exploratory only. The first action is already known at each correction window.
    p["afterprobe"]=np.where(d["first_act"]==1,p["relay"],ids)
    p["probeonly"]=np.where(d["first_act"]==1,ids,0)
    p["firstonly"]=ids//3*3
    r=np.arange(len(ids))
    for k,v in p.items():
        if k!="repeat":
            assert np.array_equal(v//3,d["mid_act"][r,v//3]) and np.array_equal(v%3,d["act"][r,v])
    report=evaluate(light(d),p)
    report.update(proof=proof,coast=coast(d,d["role"]<8),prediction={})
    for pre,b in (("mid_",mid),("late_",last)):
        y={k:info[pre+k] for k in KEYS}
        use=(b["role"]<8)&d["valid"].all(1)[b["row"]]
        if pre=="late_":use&=b["action"]==(ids[b["row"]]//3)
        report["prediction"][pre[:-1]]=predictions(b,y,info[pre+"tree"],use)
    info.update(mid_pair_label=mid["pair"],late_pair_label=last["pair"],greedy_q=q,greedy_late=w)
    return report,p,info

def main(audit=False):
    if audit:
        out=trial.old.OUT
        reference=read(out/"backward.json")
    else:
        configure()
        out=trial.OUT
        if (out/"report.json").exists():raise FileExistsError(out/"report.json")
    report=dict(protocol=digest(out/"protocol.json"),analysis=digest(ROOT/"confirm294_eval.py"))
    entries=[];routes=[]
    for tag in ("fixed","noise"):
        d,proof=trial.data.checked(tag)
        m,p,z=compute(d,proof)
        if not audit:
            f=out/tag/"decisions.npz"
            np.savez_compressed(f,**p,**z)
            m["decisions"]=digest(f)
        report[tag]=m
        print(tag,m["primary"]["effect"]["greedy_selective_win"],flush=True)
        entries.append(light(d));routes.append(p)
        del d,p,z
    d=join(entries);p=join(routes)
    s=report["paired"]=evaluate(d,p)
    for k in ("external","internal"):
        if audit:
            for key,value in reference[k]["plans"].items():assert value==s[k]["plans"][key],key
            assert reference[k]["effect"]["greedy_selective_win"]==s[k]["effect"]["greedy_selective_win"]
    ext=d["role"]<8
    report["by_role"]={k:pair(d,p,d["role"]==i) for i,k in enumerate(ROSTER)}
    report["by_entry"]={str(k):pair(d,p,ext&(d["first_act"]==k)) for k in range(3)}
    report["by_side"]={str(k):pair(d,p,ext&(d["side"]==k)) for k in range(2)}
    m=s["primary"]
    a=m["effect"]
    report["pass"]=bool(a["greedy_selective_win"]["ci"][0]>0. and a["greedy_selective_alert"]["net"]<=0.)
    if not audit:save(out/"report.json",report)
    print("DISCOVERY CHECK" if audit else "CONFIRM",m["n"],a["greedy_selective_win"],a["greedy_selective_alert"],report["pass"])
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--audit"])
    main(bool(sys.argv[1:]))
