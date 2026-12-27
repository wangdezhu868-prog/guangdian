"""Independent paired regulation transition audit for the frozen primary arms."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"feint"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def audit():
    league=read(OUT/"league.json")
    for fn,checksum in league["files"].items():
        assert sha256((ROOT/fn).read_bytes()).hexdigest()==checksum,fn
    summary=read(OUT/"test_report.json")
    population=np.zeros((3,3),int)
    gained=population.copy()
    details={}
    for tag in league["test"]:
        folder=OUT/tag
        m=read(folder/"manifest.json")
        d=read(folder/"games.json")
        g=read(OUT/(tag+"_gold")/"ppo.json")
        assert sha256((folder/"games.json").read_bytes()).hexdigest()==summary["files"][tag]
        for fn,checksum in m["sha256"].items():
            assert sha256((ROOT.parent/fn).read_bytes()).hexdigest()==checksum,fn
        size=m["layouts"]*len(m["opponents"])*2
        names=league["test_arms"]
        i,j=names.index("bank"),names.index("read")
        p=np.array(d["points"]).reshape(len(names),size)
        w=np.array(d["regular"]).reshape(p.shape)
        actual=np.where(w<0,np.array(g["winner"]),w)
        expected=np.where(actual<0,.5,(actual==np.arange(size)%2).astype(float))
        assert np.all((p<0)|(p==expected))
        both=np.repeat((p[[i,j]].reshape(2,-1,2)>=0).all(axis=(0,2)),2)
        r=np.where(w<0,1,np.where(w==np.arange(size)%2,0,2))
        a,b=r[i,both],r[j,both]
        delta=(p[j,both]==1).astype(int)-(p[i,both]==1)
        np.add.at(population,(a,b),1)
        np.add.at(gained,(a,b),delta)
        details[tag]=dict(n=int(both.sum()),gold_draws=dict(bank=int((a==1).sum()),read=int((b==1).sum())),
                          wins_gain=int(delta.sum()))
    pair=summary["paired"]["pooled"]["read-bank"]
    assert population.sum()==pair["n"] and gained.sum()==pair["wins_only"]["gain"]
    result=dict(order=["regulation win","gold needed","regulation loss"],
                rows="bank",columns="read",games=population.tolist(),wins_gain=gained.tolist(),
                domains=details,net_regulation_wins=int(population[:,0].sum()-population[0].sum()),
                net_gold_wins=int(gained.sum()-population[:,0].sum()+population[0].sum()))
    (OUT/"transitions.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    audit()
