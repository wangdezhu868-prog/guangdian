"""Independent CPU-only audit of the frozen gate confirmation. No simulator imports."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"mind"
TAGS=("confirm","confirm_dr")
ARMS=["read","gate","direct"]
RIVALS=["buzzer","br3","ppo","raid","br2","shadow","mirror","defender"]


def require(test,what):
    if not test:
        raise ValueError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(base,hashes):
    for name,expected in hashes.items():
        require(digest(base/name)==expected,"Hash mismatch "+name)
    return len(hashes)


def array(raw,k,shape):
    v=np.asarray(raw[k])
    require(v.shape==shape and np.isfinite(v).all(),k+" invalid shape/value")
    return v


def dataset(tag,plan,read):
    m=read(tag+"/manifest.json")
    d=read(tag+"/games.json")
    gm=read(tag+"_gold/manifest.json")
    g=read(tag+"_gold/ppo.json")
    require(m["protocol"]==digest(OUT/"confirm_plan.json"),"Protocol")
    require(m["gold"]==digest(OUT/(tag+"_gold")/"ppo.json"),"Gold raw data")
    require(m["primary"]==plan["primary"] and m["profiles"]==ARMS and
            m["pairs"]==[[a,b] for a in ARMS for b in RIVALS],"Arm order")
    n=plan["layouts"]
    start=plan["seeds"][tag]
    for block in (m,gm):
        require(block["opponents"]==RIVALS and block["layouts"]==n and
                block["first_seed"]==start and block["gold_offset"]==800000 and
                block["dr"]==(tag=="confirm_dr") and block["shared_localization"],"Layout mismatch")
    require(gm["golden"] and gm["models"]==["ppo"] and m["seed"]==start,"Model or seed mismatch")
    files=verify(ROOT.parent,m["sha256"])+verify(ROOT.parent,gm["sha256"])
    count=n*len(RIVALS)*2
    side=np.arange(count)%2
    winners=array(g,"winner",(count,))
    gv=array(g,"valid",(count,)).astype(bool)
    require(np.array_equal(gv,array(g,"health",(count,))==0),"Gold health")
    scores=array(g,"score",(count,2))
    touched=scores>0
    winner_from_board=np.where(touched.sum(1)==1,touched.argmax(1),-1)
    require(np.array_equal(winners[gv],winner_from_board[gv]),"Gold winner inconsistent with score")
    time=array(g,"gold_time",(count,))
    require(((time>=0.)&(time<=60.0001)).all() and (time[winners>=0]>0.).all(),"Gold clock")
    goldrisk=array(g,"foul_counts",(count,2,3))[np.arange(count),side]
    N=3*count
    score=array(d,"score",(N,2)).reshape(3,count,2)
    health=array(d,"health",(N,)).reshape(3,count)
    regular=array(d,"regular",(N,)).reshape(3,count)
    risk=array(d,"risk",(N,3)).reshape(3,count,3)
    p=array(d,"points",(N,)).reshape(3,count)
    for key,width in (("state",16),("opponent",16),("gate_counts",12)):
        array(d,key,(count if key=="gate_counts" else N,width))
    require((risk>=0).all() and (goldrisk>=0).all(),"Negative risk count")
    # Ordinary scores are ordered own-rival. Winner labels use the physical side.
    rr=np.where(score[...,0]>score[...,1],side,np.where(score[...,0]<score[...,1],1-side,-1))
    require(np.array_equal(regular,np.where(health==0,rr,-1)),"Ordinary winner coding")
    valid=(health==0)&((regular>=0)|gv)
    final=np.where(regular<0,winners,regular)
    expected=np.where(valid,np.where(final<0,.5,(final==side).astype(float)),-1.)
    require(np.array_equal(p,expected),"Gold stitching failed")
    control=np.where(regular==side,0,np.where(regular<0,1,2))
    invalid=[]
    for i,j in zip(*np.where(~valid)):
        invalid.append(dict(arm=ARMS[i],opponent=RIVALS[j//(2*n)],board=int(start+(j//2)%n),
                            color=int(side[j]),health=int(health[i,j]),gold_valid=bool(gv[j])))
    output=dict(source_hashes_verified=files,raw_games=N,gold_games=count,valid_gold=int(gv.sum()),
                invalid=invalid,gold_offset=m["gold_offset"],first_seed=start,
                registered_hashes=dict(protocol=m["protocol"],gold=m["gold"]),
                raw_games_hash_has_external_reference=False)
    return dict(points=p,reg=control,risk=risk,goldrisk=np.stack([goldrisk]*3)),output


def evaluate(d,ref,previous):
    i,j=1,ARMS.index(ref)
    p=d["points"]
    ok=(p[[i,j]]>=0.).all(0)
    included=ok.reshape(-1,2).all(1).repeat(2)
    a,b=p[[i,j]][:,included]
    n=len(a)
    def team(idx,prior):
        r=d["reg"][idx,included]
        f=p[idx,included]
        rk=d["risk"][idx,included]
        gr=d["goldrisk"][idx,included]*(r==1)[:,None]
        result=dict(valid=n,wins=int((f==1).sum()),losses=int((f==0).sum()),ties=int((f==.5).sum()),
                    regular_wins=int((r==0).sum()),regular_losses=int((r==2).sum()),gold=int((r==1).sum()),
                    gold_wins=int(((f==1)&(r==1)).sum()),gold_losses=int(((f==0)&(r==1)).sum()),
                    risk=rk.sum(0).tolist(),risky_games=int(rk.any(1).sum()),
                    gold_risk=gr.sum(0).tolist(),gold_risky_games=int(gr.any(1).sum()),
                    any_period_risky_games=int((gr+rk).any(1).sum()),win_pct=round(100*float((f==1).mean()),4))
        for field in ("valid","wins","losses","ties","regular_wins","gold","risk","risky_games"):
            require(result[field]==prior[field],"Summary mismatch "+field)
        require(result["regular_wins"]+result["gold_wins"]==result["wins"],"Win split mismatch")
        require(result["regular_losses"]+result["gold_losses"]==result["losses"],"Loss split mismatch")
        return result
    gate=team(i,previous["candidate"])
    base=team(j,previous["control"])
    win=(a==1).astype(int)-(b==1)
    pairs=previous["wins_only"]
    for diff,v in ((win,pairs),(a-b,previous)):
        require((v["n"],v["gain"],v["better"],v["worse"])==
                (n,float(diff.sum()),int((diff>0).sum()),int((diff<0).sum())),"Paired delta")
    rw=gate["regular_wins"]-base["regular_wins"]
    gw=gate["gold_wins"]-base["gold_wins"]
    dg=gate["gold"]-base["gold"]
    require(rw+gw==win.sum(),"Decomposition")
    rows,cols=d["reg"][[j,i]][:,included]
    transition=np.zeros((3,3),int)
    contribution=transition.copy()
    np.add.at(transition,(rows,cols),1)
    np.add.at(contribution,(rows,cols),win)
    shared=(rows==1)&(cols==1)
    require(np.array_equal(a[shared],b[shared]),"Shared tiebreak differs")
    return dict(gate=gate,baseline_name=ref,baseline=base,n=n,individual_common=int(ok.sum()),
                color_companions_removed=int(ok.sum())-n,only_gate_wins=int((win>0).sum()),
                only_baseline_wins=int((win<0).sum()),net_wins=int(win.sum()),
                net_win_pp=round(100*float(win.mean()),6),net_regular_wins=rw,net_gold_wins=gw,
                delta_gold_entries=dg,shared_gold=int(shared.sum()),transition_order=["win","gold","loss"],
                rows_baseline_columns_gate=transition.tolist(),win_delta_by_transition=contribution.tolist(),
                equal_gold_win_probability=dict(intercept=rw,slope=dg,
                    break_even=(-rw/dg if dg and 0<=-rw/dg<=1 else None),
                    scenarios=[dict(q=q,expected_net_wins=round(rw+dg*q,4),
                                    expected_net_win_pp=round(100*(rw+dg*q)/n,4))
                               for q in (0,.25,.4,.5,.6,.75,1)]))


def audit():
    hashes={}
    def read(path):
        data=(OUT/path).read_bytes()
        hashes[path]=sha256(data).hexdigest()
        return json.loads(data.decode("utf8"))
    plan=read("confirm_plan.json")
    require(plan["arms"]==ARMS and plan["seeds"]==dict(confirm=16300000,confirm_dr=16310000)
            and plan["layouts"]==16,"Unexpected plan")
    files=verify(ROOT,plan["sources"])
    read("report.json")
    require(plan["selection"]==hashes["report.json"],"Exploratory selection source")
    summary=read("confirm_report.json")
    out=dict(frozen_source_hashes_verified=files,inputs=hashes,domains={},paired={},
        notes=[
            "CPU 独立重算。常规比分按己方在前，winner 用绝对阵营。金球沿用同布局加 800000 的共享结果。只有两臂两色均有效才保留该组。",
            "常规与金球接触警报分列。risk 顺序为冲入、持续顶靠、死锁，仅为代理指标，不是裁判判罚。",
            "等胜率分析假设两臂进入金球后不分棋阵、对手、颜色都有同一胜率 q。期望净胜差等于 intercept + slope × q。进入金球的局面由策略选择，实际胜率可以不同，这项敏感性分析不作因果解释。",
            "原始 games.json 无单独预存散列，本次首次记录其 SHA256，并独立核对比分、拼接和既有统计。对有预存散列的输入逐项核验。"
        ])
    collection=[]
    for tag in TAGS:
        d,details=dataset(tag,plan,read)
        out["domains"][tag]=details
        collection.append(d)
    joined={k:np.concatenate([d[k] for d in collection],axis=1) for k in collection[0]}
    for name,d in zip((*TAGS,"combined"),[*collection,joined]):
        out["paired"][name]={ref:evaluate(d,ref,summary[name]["gate_"+ref]) for ref in ("read","direct")}
    for ref,combined in out["paired"]["combined"].items():
        by_domain=[out["paired"][tag][ref] for tag in TAGS]
        require(combined["n"]==sum(item["n"] for item in by_domain)
                ==summary["combined"]["gate_"+ref]["n"],"Paired sample mismatch "+ref)
        for field in ("net_wins","net_regular_wins","net_gold_wins","delta_gold_entries",
                      "only_gate_wins","only_baseline_wins","shared_gold"):
            require(combined[field]==sum(item[field] for item in by_domain),"Domain mismatch "+field)
    p=out["paired"]["combined"]["read"]
    (OUT/"audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return p


if __name__=="__main__":
    print(audit())
