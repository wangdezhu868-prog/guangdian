"""Compare outcomes, risk monitors, and options on matched held-out boards."""
import argparse
import json
import torch

from strategy_v2.exit_report import _pooled
from strategy_v2.exit_stats import _count, _complete
from strategy_v2.feint_arena import OUT, RIVALS, digest, save


def load(tag):
    folder=OUT/tag
    meta=json.loads((folder/"manifest.json").read_text("utf8"))
    g=json.loads((folder/"games.json").read_text("utf8"))
    arms=list(dict.fromkeys(a for a,b in meta["pairs"]))
    assert meta["pairs"]==[[a,b] for a in arms for b in RIVALS]
    if tag in ("test","test_dr"):
        assert meta["league"]==digest(OUT/"league.json")
        assert arms==["bank","direct","read","mix"]
    elif tag.endswith("_extra"):
        frozen=json.loads((OUT/"secondary.json").read_text("utf8"))
        assert frozen["league"]==digest(OUT/"league.json")
        assert arms==[frozen["candidate"]]
    n=meta["layouts"]
    def get(key):
        x=torch.tensor(g[key],device="cuda")
        return x.reshape(len(arms),len(RIVALS)*2*n,*x.shape[1:])
    p=get("points").float()
    p[p<0]=float("nan")
    risk=get("risk")
    state=get("state")
    reg=get("regular")
    for i,a in enumerate(arms):
        if a!="mix":
            continue
        counts={s:meta["mix_choice"].count(s) for s in sorted(set(meta["mix_choice"]))}
        assert sum(counts.values())==len(p[0])
    return dict(n=n,arms=arms,p=p,risk=risk,state=state,reg=reg,
                valid_raw=int(p.isfinite().sum()),time=g["seconds"],hash=digest(folder/"games.json"))


def summary(p,risk,reg):
    ok=p.isfinite()
    return dict(**_count(p),regular_wins=int(((reg==torch.arange(p.numel(),device=p.device)%2)&ok).sum()),
                gold=int(((reg<0)&ok).sum()),risk=risk[ok].sum(0).tolist(),
                risky_games=int(((risk[ok]>0).any(1)).sum()))


def comparison(data,name,ref):
    blocks=[]
    for d in data:
        i,j=(d["arms"].index(a) for a in (name,ref))
        blocks.append((d["p"][i],d["p"][j],d["n"]))
    groups=[(a,b,n) for a,b,n in blocks]
    result=_pooled(groups)
    mask=torch.cat([_complete(a,b) for a,b,n in groups])
    def summ(k):
        i=data[0]["arms"].index(k)
        p,r,s=[torch.cat([d[key][i] for d in data]) for key in ("p","risk","reg")]
        return summary(torch.where(mask,p,float("nan")),r,s)
    def wins(p):
        return torch.where(p.isfinite(),(p==1.).float(),float("nan"))
    result.update(wins_only=_pooled([(wins(a),wins(b),n) for a,b,n in groups]),
                  candidate=summ(name),control=summ(ref))
    by={}
    for i,opp in enumerate(RIVALS):
        slices=[(a.reshape(-1,2*n)[i],b.reshape(-1,2*n)[i],n) for a,b,n in blocks]
        by[opp]=_pooled(slices)
    result["opponents"]=by
    return result


def report(group):
    tags=[group,group+"_dr"]
    data=[load(tag) for tag in tags]
    arms=data[0]["arms"]
    assert arms==data[1]["arms"]
    out=dict(arms=arms,domains={},files={k:d["hash"] for k,d in zip(tags,data)},
             primary="read-bank",paired={},totals={})
    for dom,d in zip(tags+["pooled"],data+[None]):
        ds=data if d is None else [d]
        raw={}
        for i,a in enumerate(arms):
            p,r,reg,s=[torch.cat([x[k][i] for x in ds]) for k in ("p","risk","reg","state")]
            counts=s[p.isfinite(),6:13].sum(0).int().tolist()
            raw[a]=dict(**summary(p,r,reg),options=counts,
                        initiated=int((p.isfinite() & (s[:,10]>0)).sum()))
        out["totals"][dom]=raw
        comparisons=[(a,"bank") for a in arms[1:]]+[("read","direct")]
        if "blind" in arms:
            comparisons.append(("read","blind"))
        out["paired"][dom]={"-".join(pair):comparison(ds,*pair) for pair in comparisons}
        if d is not None:
            out["domains"][dom]=dict(valid=d["valid_raw"],n=d["p"].numel(),seconds=d["time"])
        print(dom,[(a,v["wins"],v["losses"],v["ties"],v["pct"],v["risky_games"]) for a,v in raw.items()])
        print([(a,v["n"],v["pp"],v["ci"]) for a,v in out["paired"][dom].items()])
    save(OUT/(group+"_report.json"),out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=["dev","test"])
    report(p.parse_args().group)
