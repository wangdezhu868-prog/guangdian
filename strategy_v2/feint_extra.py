"""Predeclare one additional policy from the external development games."""
import argparse
import json
from pathlib import Path

import torch

from strategy_v2.feint_arena import OUT, digest, save, run
from strategy_v2.feint_report import load, comparison


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare():
    src=OUT/"dev_report.json"
    table=read(src)["paired"]["pooled"]
    best=max((k for k in table if k.endswith("-bank") and k!="blind-bank"),
             key=lambda k:table[k]["pp"]).split("-")[0]
    dst=OUT/"secondary.json"
    if dst.exists() or (OUT/"test"/"games.json").exists():
        raise FileExistsError("Supplementary arm already chosen or unblinded")
    save(dst,dict(candidate=best,rule="best paired points vs bank on both dev sets among portable options",
                  dev=digest(src),league=digest(OUT/"league.json"),source=digest(Path(__file__))))
    print(best)


def extra(tag,candidate):
    m=read(OUT/(tag+"_gold")/"manifest.json")
    run(argparse.Namespace(name=tag+"_extra",seed=m["first_seed"],layouts=m["layouts"],dr=m["dr"],
                           gold=tag,arms=[candidate]))


def report(candidate):
    blocks=[]
    for tag in ("test","test_dr"):
        a=load(tag)
        b=load(tag+"_extra")
        ma,mb=[read(OUT/x/"manifest.json") for x in (tag,tag+"_extra")]
        assert b["arms"]==[candidate]
        for k in ("seed","layouts","dr","gold_sha256"):
            assert ma[k]==mb[k]
        for k in ("p","risk","state","reg"):
            a[k]=torch.cat((a[k],b[k]),0)
        a["arms"].append(candidate)
        blocks.append(a)
    report={}
    for dom,ds in zip(("test","test_dr","pooled"),([blocks[0]],[blocks[1]],blocks)):
        report[dom]={ref:comparison(ds,candidate,ref) for ref in ("bank","direct","read")}
        r=report[dom]["bank"]
        print(dom,r["n"],r["pp"],r["ci"],r["candidate"])
    save(OUT/"secondary_report.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","test","test_dr","report"])
    action=p.parse_args().action
    if action=="prepare":
        prepare()
    else:
        m=read(OUT/"secondary.json")
        if m["source"]!=digest(Path(__file__)) or m["league"]!=digest(OUT/"league.json"):
            raise ValueError("Selection mismatch")
        if action=="report":
            report(m["candidate"])
        else:
            extra(action,m["candidate"])
