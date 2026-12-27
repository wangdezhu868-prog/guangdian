"""Audit the first fresh observation after reaching the inspection viewpoint."""
import argparse
import json
from pathlib import Path
import torch
from strategy_v2.flow_review import _game, read
from strategy_v2.flow_arena import OUT
from strategy_v2.flow_view import build
from strategy_v2.paired_review import save
from strategy_v2.exit_report import _pooled
from strategy_v2.exit_stats import _complete


def report(root):
    paired,examples,summary=[],[],{}
    for name in ("probe","probe_dr"):
        folder=root/name
        data=read(folder,"raw")
        meta=read(folder,"manifest")
        stats=read(folder,"summary")
        a,b=[torch.tensor(data[k]["points"],device="cuda") for k in ("probe","static")]
        a,b=a.masked_fill(a<0,torch.nan),b.masked_fill(b<0,torch.nan)
        paired.append((a,b,meta["layouts"]))
        good=_complete(a,b)
        used,done=[torch.tensor(stats[k],device="cuda").bool() for k in ("used","finished")]
        log=torch.load(folder/"probe.pt",map_location="cpu",weights_only=True)
        depth=log["context"][:,:,10].float()*3000.
        visible=((log["pieces"][...,-1]>.5)&(log["pieces"][...,10]<.001)&(log["pieces"][...,11]>.5)).sum(-1)
        rows=[]
        for j in torch.where(done&good)[0].tolist():
            acts=torch.where(data_plan(log,j))[0]
            if not len(acts):
                continue
            start,end=int(acts[0]),int(acts[-1])+1
            if end>=len(depth):
                continue
            view=next((i for i in range(start,end+1) if 748<=float(depth[i,j])<=933),None)
            if view is None:
                continue
            rows.append(dict(game=j, from_s=round(start*.3,2), at_s=round(view*.3,2),
                        seen=[int(visible[i,j]) for i in (start,view)],
                        actual=[float(log["measure"][i,j,0]) for i in (start,view)],
                        estimate=[round(float(log["now"][i,j,0]),2) for i in (start,view)]))
        summary[name]=dict(used=int(used.sum()),completed=int(done.sum()),matched_completed=int((done&good).sum()),
                views=rows,seen_totals=[sum(q["seen"][i] for q in rows) for i in (0,1)])
        for target in (True,False):
            choices=[q for q in rows if (float(a[q["game"]])>=.5)==target]
            if choices:
                item=max(choices,key=lambda q:q["seen"][1]-q["seen"][0])
                examples.append(_game(log,meta,data["probe"],item["game"]))
    summary["vs_unmodified_cover"]=_pooled(paired)
    save(root/"inspection.json",summary)
    if examples:
        (root/"look.json").write_text(json.dumps(dict(games=examples),separators=(",",":"),allow_nan=False),"utf8")
        build(root/"look.json",root/"inspection.html")
    for key,s in summary.items():
        print(key,{k:v if k!="views" else len(v) for k,v in s.items()})


def data_plan(log,j):
    return log["action"][:,j]==3


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=OUT)
    report(parser.parse_args().root)
