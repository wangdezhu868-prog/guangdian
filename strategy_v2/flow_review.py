"""Select from complete games, then report matched changes on untouched boards."""
import argparse
import json
from pathlib import Path
import torch

from strategy_v2.exit_report import _pooled
from strategy_v2.exit_stats import _complete
from strategy_v2.flow_arena import OUT, digest
from strategy_v2.flow_plan import PROFILES, NAMES
from strategy_v2.paired_review import save
from strategy_v2.flow_view import build


def read(folder,name):
    return json.loads((folder/(name+".json")).read_text("utf8"))


def freeze(root):
    reports=[read(root/k,"summary") for k in ("select","select_dr")]
    manifests=[read(root/k,"manifest") for k in ("select","select_dr")]
    base=manifests[0]
    if any(base[k]!=manifests[1][k] for k in ("sha256","arms","model_sha256")):
        raise ValueError("Inconsistent controls")
    # Fixed ordering: maximize combined matched gain, then worst domain, then fewer contacts.
    scores={}
    for profile in PROFILES:
        pair=[r[profile]["paired"] for r in reports]
        scores[profile]=[sum(p["net_points"] for p in pair),min(p["net_points"] for p in pair),
                         -sum(p["contact_games"] for p in pair)]
    candidate=max(scores,key=scores.get)
    frozen=dict(candidate=candidate,ranking=scores,sha256=base["sha256"],model_sha256=base["model_sha256"],
                inputs={s:digest(root/s/"summary.json") for s in ("select","select_dr")})
    if (root/"selection.json").exists() and read(root,"selection")!=frozen:
        raise ValueError("Selection changed")
    save(root/"selection.json",frozen)
    print(candidate)


def _game(log, m, raw, j):
    frames=[]
    side=j%2
    for i in range(len(log["xy"])):
        z={k:v[i,j] for k,v in log.items() if k not in ("labels","context","options")}
        forecast=z["now"]
        rx=float(forecast[4])*3000.
        observed=z["pieces"].float()
        observed=observed[(observed[:,-1]>.5)&(observed[:,10]<.001)]
        seen=[[round(float((1-x if side else x)*3000.),1),round(float(1000.+y*1000.),1)]
              for x,y in observed[:,:2]]
        frames.append(dict(xy=z["xy"].round(decimals=1).tolist(),score=z["measure"][:2].int().tolist(),
                estimate=forecast[:2].round(decimals=2).tolist(),
                forecast=[round(3000.-rx if side else rx,1),round(1000.+float(forecast[5])*1000.,1)],
                plan=int(z["action"]),skill=int(z["skill"]),values=z["values"].round(decimals=4).tolist(),
                visible=seen,cmd=z["motion"].round(decimals=3).tolist()))
    return dict(seed=m["first_seed"]+(j//2)%m["layouts"], opponent=m["opponents"][j//(2*m["layouts"])],
                side=side,winner=raw["points"][j],final=raw["score"][j],pieces=log["labels"][j].tolist(),
                frames=frames)


def summarize(root):
    primary=read(root,"selection")["candidate"]
    comparison=[]
    records=[]
    groups={}
    results={}
    for name in ("test","test_dr"):
        folder=root/name
        raw=read(folder,"raw")
        meta=read(folder,"manifest")
        if meta["arms"]!=["static",primary]:
            raise ValueError("Wrong arms")
        def points(key):
            p=torch.tensor(raw[key]["points"],device="cuda")
            return p.masked_fill(p<0, torch.nan)
        a,b=points(primary),points("static")
        valid=_complete(a,b)
        l=meta["layouts"]
        comparison.append((a,b,l))
        for k,opp in enumerate(meta["opponents"]):
            s=slice(2*l*k,2*l*(k+1))
            groups.setdefault(opp,[]).append((a[s],b[s],l))
        trace=torch.load(folder/(primary+".pt"),map_location="cpu",weights_only=True)
        plans=trace["action"].long()
        switch=plans[:-1]!=plans[1:]
        active=(plans==4)
        observed=(trace["pieces"][...,-1]>.5)&(trace["pieces"][...,10]<.001)
        depth=trace["pose"][:,:,0].clone()
        depth[:,1::2]=3000.-depth[:,1::2]
        # Distinguish a requested option from real car displacement and work.
        was_away=(((depth>2000)&active).int().cumsum(0)>0)
        back=was_away & (depth<550.) & ((plans==1)|(plans==2))
        clear=(trace["skill"]==3)&active
        old=plans[:-1]
        turn=(old==4)&((plans[1:]==1)|(plans[1:]==2))
        peek=(plans==3)&(depth>=710.)&(depth<925.)
        idx=valid.cpu()
        results[name]=dict(plans={intent:int(((plans==i).any(0)&idx).sum()) for i,intent in enumerate(NAMES)},
              valid=int(idx.sum()),raid_and_return=int((back.any(0)&idx).sum()),
              reached_enemy_half_deep=int((was_away.any(0)&idx).sum()),
              raid_interrupted=int((turn.any(0)&idx).sum()),scan_reached=int((peek.any(0)&idx).sum()),
              clear_committed=int((clear.any(0)&idx).sum()),
              visual_rows=int(observed.sum()),nonempty_frames=int(observed.any(-1).sum()))
        # Choose illustrative successes, failures and replans, never use these to rank models.
        used=set()
        for goal in [back.any(0),peek.any(0), (a>b).cpu(), (a<b).cpu()]:
            options=torch.where(idx&goal)[0].tolist()
            if not options:
                continue
            quality=clear.any(0).int()*3+active.any(0).int()+turn.any(0).int()
            j=max(options,key=lambda j:(j not in used,int(quality[j]),-abs(int(switch[:,j].sum())-30)))
            if j not in used:
                records.append(_game(trace,meta,raw[primary],j))
                used.add(j)
    report=dict(primary=primary,paired=_pooled(comparison), behavior=results,
                opponents={k:_pooled(g) for k,g in groups.items()})
    save(root/"pooled.json",report)
    (root/"trace.json").write_text(json.dumps(dict(games=records),allow_nan=False,separators=(",",":")),encoding="utf8")
    build(root/"trace.json",root/"replay.html")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("freeze","report"))
    p.add_argument("--root",type=Path,default=OUT)
    args=p.parse_args()
    (freeze if args.mode=="freeze" else summarize)(args.root)
