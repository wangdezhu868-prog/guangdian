"""Secondary controllers only. Never alter the signed three-stage selection."""
import numpy as np
from strategy_v2.reserve_protocol import OUT,ROOT,MODEL,digest,read,save
from strategy_v2.reserve_data import batch
from strategy_v2.reserve_study import inputs
from strategy_v2.reserve_metrics import light,group
from strategy_v2.reserve_backward import run
from strategy_v2.pulse_data import join
def main():
    meta=read(MODEL/"back.json")
    assert meta["source"]==digest(ROOT/"reserve_backward.py")
    assert meta["selection"]==digest(OUT/"selection.json") and meta["data"]==digest(OUT/"data.json")
    base=read(OUT/"report.json")
    out=dict(models=digest(MODEL/"back.json"),report=digest(OUT/"report.json"),source=digest(ROOT/"reserve_back_eval.py"))
    entries=[];choices=[]
    for tag in ("fixed","noise"):
        d,z=inputs(tag,base)
        assert not set(d["board"])&set(meta["fit_boards"])
        mid=batch(d);last=batch(d,True)
        plans=run(mid,last)
        r=np.arange(len(d["board"]))
        for v in plans.values():
            assert np.array_equal(v//3,d["mid_act"][r,v//3]) and np.array_equal(v%3,d["act"][r,v])
        plans.update(selective=z["selective"],tree=z["tree"],reserve=z["reserve"])
        entries.append(light(d));choices.append(plans)
        del d,z,mid,last
    d=join(entries)
    routes=join(choices)
    compare=[(a,"selective") for a in ("exact","max","greedy","only111","reserve","tree")]
    compare.extend([("exact","max"),("exact","greedy"),("exact","tree"),("exact","reserve")])
    ext=d["role"]<8
    for tag,m in (("external",ext),("internal",~ext),("fixed",ext&(d["board"]//10000==2301)),("noise",ext&(d["board"]//10000==2302))):
        out[tag]=group(d,m,routes,compare,True)
    for k in ("external","internal"):
        assert out[k]["n"]==base["paired"][k]["n"]
        for name in ("selective","reserve","tree"):assert out[k]["plans"][name]==base["paired"][k]["plans"][name]
    f=OUT/"back_paths.npz"
    np.savez_compressed(f,**routes)
    out["actions"]=digest(f)
    save(OUT/"backward.json",out)
    print({k:int(v["win"]) for k,v in out["external"]["plans"].items()})
if __name__=="__main__":main()
