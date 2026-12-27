"""Matched wins and diagnostic score conversion. Excludes incomplete color pairs."""
from itertools import product,combinations
import json
import torch

from strategy_v2.gain_arena import NAMES,OUT,SETTINGS,RIVALS,PLAN,check,digest,save,ROOT
from strategy_v2.feint_report import comparison,summary
from strategy_v2.exit_stats import _complete


def read(tag):
    folder=OUT/tag
    seed,n,dr=SETTINGS[tag]
    pairs=list(product(NAMES,RIVALS) if tag!="duels" else combinations(NAMES[:3],2))
    meta=json.loads((folder/"manifest.json").read_text("utf8"))
    assert meta["plan"]==digest(PLAN)
    assert [tuple(v) for v in meta["pairs"]]==pairs
    assert (meta["layouts"],meta["first_seed"],meta["dr"])==(n,seed,dr)
    for k,v in meta["sha256"].items():assert digest(ROOT.parent/k)==v,k
    raw=json.loads((folder/"games.json").read_text("utf8"))
    rows=len(NAMES) if tag!="duels" else len(pairs)
    def arr(k):
        a=torch.tensor(raw[k],device="cuda")
        return a.reshape(rows,-1,*a.shape[1:])
    p=arr("points").float()
    reg=arr("regular")
    sc=arr("score")
    active=p>=0
    side=torch.arange(p.shape[1],device=p.device)%2
    if tag!="duels":
        file=OUT/(tag+"_gold")/"ppo.json"
        assert digest(file)==meta["gold"]
        gold=json.loads(file.read_text("utf8"))
        gw=torch.tensor(gold["winner"],device=p.device)
        assert not (active & (reg<0)&~torch.tensor(gold["valid"],device=p.device).bool()).any()
        result=torch.where(reg>=0,reg,gw)
    else:
        result=reg
    actual=torch.where(result<0,.5,(result==side).float())
    assert torch.equal(actual[active],p[active])
    diff=sc[:,:,0]-sc[:,:,1]
    expected=torch.where(diff==0,-1,torch.where(diff>0,side,1-side))
    assert torch.equal(expected[active],reg[active])
    p[~active]=float("nan")
    if tag!="duels":
        assert not arr("memory")[[0,3]][:,:,[1,3,4]].any()
    return dict(p=p,n=n,reg=reg,risk=arr("risk"),arms=NAMES,event=arr("event"),
                mem=arr("memory"),pairs=pairs,sha=digest(folder/"games.json"))


def event_stats(rows,valid):
    e=rows[valid&(rows[:,8]==32)]
    result={}
    for j,name in enumerate(["base","direct","draw","recall","deliver","cross"]):
        a=e[e[:,1]==j]
        if not len(a):continue
        delta=a[:,5]-a[:,2]
        opened=(a[:,11]==0)&(a[:,12]>0)
        gained=delta>0
        result[name]=dict(n=len(a),improved=int(gained.sum()),worse=int((delta<0).sum()),
            avg_margin_change=float(delta.mean()),opened=int(opened.sum()),opened_and_improved=int((opened&gained).sum()),
            any_handoff=int((a[:,4]>0).sum()),seconds_outside=float(a[:,3].mean()),
            actually_scored=int((a[:,6]>a[:,9]).sum()),removed_rival_score=int((a[:,7]<a[:,10]).sum()))
    return result


def summarize(groups):
    whole={}
    for i,k in enumerate(NAMES):
        p,g,risk,mem,events=[torch.cat([v[a][i] for v in groups]) for a in ("p","reg","risk","mem","event")]
        valid=p.isfinite()
        m=mem[valid]
        whole[k]=dict(**summary(p,risk,g),openings=int(m[:,0].sum()),redirects=int(m[:,1].sum()),
                     reactions=int(m[:,2].sum()),changes=int(m[:,3].sum()),early=int(m[:,4].sum()),
                     waits=int(m[:,5].sum()),altered_games=int((m[:,[1,3,4]].sum(1)>0).sum()),
                     first_action=event_stats(events,valid))
    vs={k:comparison(groups,k,"read") for k in NAMES[1:]}
    return dict(arms=whole,paired=vs)


def main():
    check()
    a,b,c=map(read,SETTINGS)
    result={"sources":{name:d["sha"] for name,d in zip(SETTINGS,(a,b,c))}}
    for name,groups in (("standard",[a]),("dr",[b]),("combined",[a,b])):
        result[name]=summarize(groups)
        print(name,{k:v["wins_only"] for k,v in result[name]["paired"].items()})
    result["duels"]={}
    for pair,x in zip(c["pairs"],c["p"]):
        both=x[_complete(x,x)]
        result["duels"]["-".join(pair)]=dict(n=len(both),wins=int((both==1.).sum()),
           loss=int((both==0.).sum()),tie=int((both==.5).sum()),points=float(both.mean()))
    save(OUT/"report.json",result)


if __name__=="__main__":
    main()
