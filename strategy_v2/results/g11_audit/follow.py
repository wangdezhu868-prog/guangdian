"""Check the chosen subgroup and a post-decision warning. Both are retrospective."""
import sys
sys.dont_write_bytecode=True
from recheck import archive,np,digest,Path,checked,save,dump,MODES,OUT,SEEDS,FT,RECORD,RIVALS_
from signals import pick,summarize,rules
from strategy_v2.g8_inputs import FIELDS

def accept(z,gap,threshold=100.):
    """Use the single t=20 camera signal only on the early decision."""
    keep=pick(z["adv"],z["legal"],z["held"])
    return np.where(keep[:,0]&(gap<threshold),2,np.where(keep[:,1],3,0))


def distance(tr,side):
    """Euclidean mm from observed center to the scoring rectangle of that team."""
    known=(tr[:,:,2]==side[:,None])&(tr[:,:,4]>=0)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.60)
    x=np.where(side[:,None]==0,tr[:,:,0],3000.-tr[:,:,0])
    dx=np.maximum(abs(x-200.)-166.5,0.)
    dy=np.maximum(abs(tr[:,:,1]-1000.)-266.5,0.)
    return np.where(known,np.hypot(dx,dy),np.inf).min(1)


def gap_from_tracks(d,max_age=.61):
    z=d["tr"][:,0]
    x=d["hist"][:,0,-1]
    xy=z[:,:,:2]
    side=d["side"]
    car=np.column_stack([np.where(side==0,x[:,0],3000.-x[:,0]),1000.+x[:,20]])
    delta=np.maximum(abs(xy-car[:,None,:])-147.,0.)
    known=(z[:,:,2]==(1-side)[:,None])&(z[:,:,4]>=0.)&(z[:,:,4]<max_age)&(z[:,:,5]>=.6)
    gap=np.where(known,np.hypot(delta[:,:,0],delta[:,:,1])-33.5,900.)
    return gap.min(1)


def measure(p,target,active):
    a=p&active
    y=target&active
    return dict(n=active.sum(),target=y.sum(),alarms=a.sum(),true=(a&y).sum(),false=(a&~y).sum(),
                missed=(y&~p).sum(),other_positive=(~a&active).sum())


def warnings(d,z,r,tracks):
    index=np.arange(len(d["board"]))
    arm=z["action"]
    switched=arm>0
    won=d["win"][index,arm]>.5
    lost=~won&(d["pending"][index,arm]<.5)
    changed=~won&(d["win"][:,0]>.5)
    late=changed&(r["gold_time"][0]>8)
    other_late=late&lost&(r["gold_time"][arm,index]>8)
    out={}
    for step in [28,32,36,40,44,46]:
        j=step-RECORD
        tr=tracks[arm,index,j]
        # This warning needs neither opponent commands nor the PPO branch.
        own=distance(tr,d["side"])
        other=distance(tr,1-d["side"])
        valid=np.isfinite(own)&np.isfinite(other)
        alarm=valid&(other+100.<own)
        live=switched&r["active"][arm,index,j]
        out[str(step)]=dict(live=live.sum(),both_known=(live&valid).sum(),
                   loss=measure(alarm,lost,live),late_loss=measure(alarm,late,live),
                   late_rival=measure(alarm,other_late,live))
    return out


def drift(d,z,gap):
    i=np.arange(len(d["board"]))
    b=d["board"]
    ids,idx=np.unique(b,return_inverse=True)
    orig=z["action"]
    y=d["win"][i,orig]
    action=accept(z,gap)
    summary=summarize(d,action,y)
    s=d["win"][i,action]
    base=d["win"][:,0]
    groups={}
    support=[]
    for key,ref in (("ppo",base),("unchanged",y)):
        by_layout=np.bincount(idx,weights=s-ref)
        groups[key]=dict(positive=(by_layout>0).sum(),negative=(by_layout<0).sum(),
              flat=(by_layout==0).sum(),max=by_layout.max(),min=by_layout.min(),
              top3=np.sort(by_layout)[-3:].sum(),net=by_layout.sum(),
              opponents={v:(s-ref)[d["opponent"]==j].sum() for j,v in enumerate(RIVALS_)},
              colors=[(s-ref)[d["side"]==j].sum() for j in (0,1)])
    near=(orig==2)&(gap<100)
    far=(orig==2)&~near
    overlap=set(b[near])&set(b[far])
    summary.update(both_gate_sides_boards=len(overlap),near_boards=len(set(b[near])),
                   far_boards=len(set(b[far])))
    for board in ids:
        k=b==board
        if not np.any(k&(orig!=0)):
            continue
        support.append(dict(board=board,domain=list(SEEDS)[d["domain"][k][0]],
               early_near=(k&near).sum(),early_far=(k&far).sum(),late=((action==3)&k).sum(),
               delta_vs_PPO=(s-base)[k].sum(),delta_vs_unchanged=(s-y)[k].sum(),
               same_board_both=board in overlap))
    group={}
    for tag,k in (("near",near),("far",far)):
        by={v:(y-base)[k&(d["opponent"]==j)].sum() for j,v in enumerate(RIVALS_)}
        across={}
        for dom,domname in enumerate(SEEDS):
            rows=k&(d["domain"]==dom)
            across[domname]=dict(n=rows.sum(),n_boards=len(set(b[rows])),gain=(y>base)[rows].sum(),
                loss=(y<base)[rows].sum(),net=(y-base)[rows].sum())
        group[tag]=dict(opponents=by,domain=across)
    # Threshold jitter + age sensitivity, never reselect on these results.
    perturbed={str(t):summarize(d,accept(z,gap,t),y) for t in (50,75,90,100,110,125,150)}
    age={str(t):summarize(d,accept(z,gap_from_tracks(d,t)),y) for t in (.16,.31,.46,.61)}
    return dict(summary=summary,support=groups,split=group,thresholds=perturbed,age=age),support


def main():
    d,m,r,source=archive()
    checked(FIELDS[33]=="other_gap","Wrong field")
    gap=d["hist"][:,0,-1,33]
    np.testing.assert_allclose(gap_from_tracks(d),gap,atol=.001,rtol=0.)
    out={"source":dict(source,follow_script=digest(Path(__file__)),signals=digest(Path(__file__).with_name("signals.py")))}
    tracks=[]
    for key in SEEDS:
        with np.load(OUT/(key+".npz")) as f:
            tracks.append(f["tracks"])
    tr=np.concatenate(tracks,1)
    board=[]
    for mode,z in m.items():
        acts,_=rules(mode,d,z)
        checked(np.array_equal(accept(z,gap),acts["other_gap_ge100_no"]),"Mismatched gate")
        detail,lines=drift(d,z,gap)
        detail["warnings"]=warnings(d,z,r,tr)
        out[mode]=detail
        board.extend(dict(mode=mode,**v) for v in lines)
        print(mode,detail["summary"],detail["support"])
        print("threshold",[(k,v["delta"]) for k,v in detail["thresholds"].items()])
        print("age",[(k,v["delta"]) for k,v in detail["age"].items()])
    dump("boards.csv",board)
    save("follow.json",out)


if __name__=="__main__":
    main()
