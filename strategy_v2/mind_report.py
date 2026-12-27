"""Matched comparisons by color and layout, with regulation/gold split."""
from itertools import combinations
import json
import torch
from strategy_v2.exit_report import _pooled
from strategy_v2.exit_stats import _complete
from strategy_v2.feint_arena import digest,save,RIVALS
from strategy_v2.feint_report import comparison,summary
from strategy_v2.feint_meta import solve
from strategy_v2.mind_eval import SETTINGS,PROFILES,OUT,ROOT


def read(tag):
    path=OUT/tag
    meta=json.loads((path/"manifest.json").read_text("utf8"))
    data=json.loads((path/"games.json").read_text("utf8"))
    assert meta["profiles"]==list(PROFILES) and meta["model"]==digest(OUT/"model"/"ensemble.pt")
    for key,expected in meta["sha256"].items():
        assert digest(ROOT.parent/key)==expected,key
    n=meta["layouts"]
    arms=list(PROFILES)
    count=len(arms) if tag!="self" else len(meta["pairs"])
    def get(name):
        z=torch.tensor(data[name],device="cuda")
        return z.reshape(count,-1,*z.shape[1:])
    p=get("points").float()
    p[p<0]=float("nan")
    if tag!="self":
        assert meta["pairs"]==[[a,b] for a in arms for b in RIVALS]
        assert digest(OUT/(tag+"_gold")/"ppo.json")==meta["gold_hash"]
        for i in range(1,count):
            assert int(get("mind")[0,:,1].sum())==0
    return dict(n=n,arms=arms,p=p,risk=get("risk"),reg=get("regular"),mind=get("mind"),
                pairs=meta["pairs"],seconds=data["seconds"],sha=digest(path/"games.json"))


def evaluate():
    s=read("self")
    mat=torch.full((len(PROFILES),len(PROFILES)),.5,device="cuda")
    details={}
    assert s["pairs"]==[list(p) for p in combinations(PROFILES,2)]
    for p,(a,b) in zip(s["p"],s["pairs"]):
        i,j=PROFILES.index(a),PROFILES.index(b)
        keep=_complete(p,p)
        mat[i,j]=p[keep].mean()
        mat[j,i]=1-mat[i,j]
        details[a+"-"+b]=dict(valid=int(keep.sum()),points=float(mat[i,j]))
    out=dict(arms=PROFILES,self_play=dict(matrix=mat.tolist(),equilibrium=solve(mat),pairs=details),
             primary="value-read",controls={},files={"self":s["sha"]})
    data=[read(t) for t in ("standard","dr")]
    for label,ds in [("standard",data[:1]),("dr",data[1:]),("combined",data)]:
        raw={}
        if label!="combined":
            out["files"][label]=ds[0]["sha"]
        for i,name in enumerate(PROFILES):
            p,r,reg,log=[torch.cat([v[k][i] for v in ds]) for k in ("p","risk","reg","mind")]
            y=log[p.isfinite()]
            raw[name]=dict(**summary(p,r,reg),openings=int(y[:,0].sum()),redirects=int(y[:,1].sum()),
                           handoffs=int(y[:,2].sum()),replans=int(y[:,3].sum()),
                           changed_games=int(((y[:,1]+y[:,3])>0).sum()),stays=int(y[:,11].sum()))
        paired={k:comparison(ds,k,"read") for k in PROFILES[1:]}
        print(label,{k:(v["wins"],v["valid"],v["changed_games"],v["risky_games"]) for k,v in raw.items()})
        print(label,{k:(v["n"],v["pp"],v["ci"]) for k,v in paired.items()})
        out["controls"][label]=dict(arms=raw,paired=paired)
    save(OUT/"report.json",out)


if __name__=="__main__":
    evaluate()
