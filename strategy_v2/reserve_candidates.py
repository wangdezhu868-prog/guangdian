"""Post hoc comparison only. Verify against both frozen score tables and split outcomes by opening."""
import numpy as np
from strategy_v2.reserve_protocol import ROOT,OUT,ROSTER,digest,read,save
from strategy_v2.reserve_metrics import light,group
from strategy_v2.reserve_study import inputs
from strategy_v2.pulse_data import join

def main():
    report=read(OUT/"report.json")
    tree=read(OUT/"backward.json")
    assert tree["report"]==digest(OUT/"report.json") and tree["actions"]==digest(OUT/"back_paths.npz")
    with np.load(OUT/"back_paths.npz",allow_pickle=False) as f:
        paths={k:f[k] for k in ("selective","greedy","max","only111","reserve")}
    entries=[]
    rivals=[]
    for name in ("fixed","noise"):
        d,a=inputs(name,report)
        entries.append(light(d))
        rivals.append({k:a[k] for k in ("relay","raw","reserve")})
        del d,a
    d=join(entries)
    other=join(rivals)
    assert np.array_equal(other["reserve"],paths["reserve"])
    paths.update(other)
    r=np.arange(len(d["board"]))
    ext=d["role"]<8
    ok=ext&d["valid"].all(1)
    comp=[("greedy",k) for k in ("selective","max","only111","reserve","relay","raw")]
    overall=group(d,ext,paths,comp,True)
    for k,v in overall["plans"].items():
        ref=tree["external"] if k in tree["external"]["plans"] else report["paired"]["external"]
        assert ref["plans"][k]==v
    def tab(mask):
        keep=mask&ok
        return dict(n=int(keep.sum()),**{k:[int((d[m][r,p].astype(int)-d[m][:,0].astype(int))[keep].sum()) for m in ("win","alert")] for k,p in paths.items()})
    groups={k:tab(d["first_act"]==i) for i,k in enumerate(("continue","probe","direct"))}
    for k,p in paths.items():
        assert sum(g[k][0] for g in groups.values())==overall["plans"][k]["win"]-overall["plans"]["selective"]["win"]
    out=dict(archive=digest(OUT/"backward.json"),source=digest(ROOT/"reserve_candidates.py"),
             note="Exploratory only. All ten valid. Entries are [net wins, net games with warnings] vs selective.",
             overall=overall,entry=groups,role={k:tab(d["role"]==i) for i,k in enumerate(ROSTER[:8])},
             side=[tab(d["side"]==i) for i in (0,1)])
    save(OUT/"candidates.json",out)
    print(groups)
if __name__=="__main__":main()
