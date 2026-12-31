"""Retrospective audit, CPU + NumPy only. All files written under g11_audit."""
import csv
import os
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2")
import numpy as np
from strategy_v2.g11_design import OUT,SEEDS,FT,RECORD,END,ROOT,read,checked,digest,RIVALS_
from strategy_v2.g11_report import verify,evaluation,decisions
from strategy_v2.g9_data import commands

MODES=("fused","vision")
TIMES=(5,6,8,12,20,60)
GROUPS=("all","early_flip","late_flip","late_loss","late_gain","lost_to_late_rival","both_late_change")
def save(name,x):
    def cast(obj):
        return obj.tolist() if isinstance(obj,np.ndarray) else obj.item()
    (HERE/name).write_text(json.dumps(x,indent=2,allow_nan=False,default=cast)+"\n",encoding="utf8")


def dump(name,rows):
    with (HERE/name).open("w",newline="",encoding="utf-8-sig") as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def archive():
    verify()
    d,_=evaluation()
    checked(d["keep"].all() and len(d["keep"])==960,"Complete pairs required")
    report=read(OUT/"report.json")
    checked(digest(OUT/"predictions.npz")==report["predictions"],"Decisions changed")
    model={}
    with np.load(OUT/"predictions.npz",allow_pickle=False) as f:
        for mode in MODES:
            z=decisions(d,mode)
            checked(np.array_equal(z["action"],f[mode]),mode)
            model[mode]=z
    source={}
    for domain,key in enumerate(SEEDS):
        path=OUT/(key+".npz")
        source[key]=digest(path)
        with np.load(path,allow_pickle=False) as f:
            if not domain:
                rec={k:[] for k in ("gold_time","skills","cmd","active","qpos","contact","colors","winner")}
            for k in rec:
                rec[k].append(f[k])
    for k,v in rec.items():
        rec[k]=np.concatenate(v,0 if k=="colors" else 1)
    checked(np.array_equal((rec["winner"].T==d["side"][:,None]),d["win"]),"Winner mismatch")
    checked(np.all(rec["skills"][0,:,:FT+1,1]==rec["skills"][2,:,:FT+1,1]),"Rival pre-change skill")
    source.update({k:digest(OUT/k) for k in ("report.json","predictions.npz","plan.json","fit.json")})
    source["scoring"]=digest(ROOT.parent/"win_lab"/"device_arena.py")
    source["script"]=digest(Path(__file__))
    return d,model,rec,source


def events(arm):
    a=np.broadcast_to(arm,I.shape)
    clock=R["gold_time"][a,I].astype(float)
    code=np.where(D["pending"][I,a],np.where(clock>0,2,3),1-D["win"][I,a]).astype(int)
    return code,clock


def timing(x,y):
    u,t=x
    v,q=y
    before=u==0
    after=v==0
    gain=after&~before
    loss=before&~after
    a=before&after
    def band(t):
        return np.searchsorted(TIMES,t,side="left")
    def bins(t,z):
        return np.bincount(band(t[z]),minlength=len(TIMES))
    earlier=a&(q<=8)&(t>8)
    later=a&(t<=8)&(q>8)
    lead=(after&(q<=8)).astype(int)-(before&(t<=8))
    quick_gain=gain&(q<=8)
    quick_loss=loss&(t<=8)
    checked(np.array_equal(lead,earlier.astype(int)-later+quick_gain-quick_loss),"8 second counts")
    mat=np.zeros((4,4),int)
    np.add.at(mat,(u,v),1)
    own8=gain&(q>8)
    opp8=loss&(t>8)
    def result(z):
        return dict(n=int(z.sum()),layouts=len(set(D["board"][z])))
    def lost(z,c,r):
        return [int((z&f).sum()) for f in ((c==1)&(r<=8),(c==1)&(r>8),c==2,c==3)]
    return dict(total=mat,pre8=dict(total=lead.sum(),both_win_got_earlier=earlier.sum(),
        both_win_got_later=later.sum(),early_gain=quick_gain.sum(),early_loss=quick_loss.sum()),
        bands_s=TIMES,exclusive_gain=bins(q,gain),exclusive_loss=bins(t,loss),
        late_gain=result(own8),late_loss=result(opp8),
        late_gain_baseline_other_outcome=lost(own8,u,t),late_loss_treatment_other_outcome=lost(opp8,v,q),
        by_t={s:[[int(((k==e)&(b<=s)).sum()) for e in (0,1,2)]+[int(((k==3)|(b>s)).sum())]
                    for k,b in (x,y)] for s in TIMES})


def masks(x,y):
    u,t=x
    v,q=y
    g=(v==0)&(u!=0)
    l=(u==0)&(v!=0)
    lg=g&(q>8)
    ll=l&(t>8)
    return dict(all=np.ones_like(g),early_flip=(g&(q<=8))|(l&(t<=8)),late_flip=lg|ll,
                late_loss=ll,late_gain=lg,lost_to_late_rival=ll&(v==1)&(q>8),
                both_late_change=(lg|ll)&(t>8)&(q>8))


def tally(x,y,valid):
    u,t=x
    v,q=y
    a=(v==0)&(u!=0)&valid
    b=(u==0)&(v!=0)&valid
    return dict(n=valid.sum(),boards=len(set(D["board"][valid])),gain=a.sum(),loss=b.sum(),
         early_gain=(a&(q<=8)).sum(),early_loss=(b&(t<=8)).sum(),late_gain=(a&(q>8)).sum(),
         late_loss=(b&(t>8)).sum(),delta=int(a.sum())-int(b.sum()))


def scoring_gap(q,colors,side):
    # Distance from a piece center to the rectangle in win_lab.device_arena._scoring (meters).
    xyz=q[...,4:].reshape(*q.shape[:-1],32,3)
    x=np.where(side[:,None]==0,xyz[:,:,0],3.-xyz[:,:,0])
    y=xyz[:,:,1]
    dx=np.maximum(abs(x-.2)-.1665,0.)
    dy=np.maximum(abs(y-1.)-.2665,0.)
    dist=np.hypot(dx,dy)
    return 1000.*np.where(colors==1+side[:,None],dist,1.e4).min(1)


def median(x):
    return None if not x.size else round(float(np.median(x)),2)


def behavior(a,base,x,y):
    groups=masks(x,y)
    requested=a!=base
    u=np.broadcast_to(base,a.shape)
    v=a
    result={}
    # Relative to the PPO execution on the other branch. No direct observation of intentions.
    for sec,step in [(3.0,20),(3.6,24),(4.2,28),(4.8,32),(5.4,36),(6.0,40),(6.9,46)]:
        j=step-RECORD
        valid=R["active"][u,I,j]&R["active"][v,I,j]&requested
        gap=[]
        for idx in (u,v):
            q=R["qpos"][idx,I,j]
            gap.append(np.stack([scoring_gap(q,R["colors"],s) for s in (D["side"],1-D["side"])],1))
        vals=gap[1]-gap[0]
        skill=R["skills"][u,I,j]!=R["skills"][v,I,j]
        steer=DIR[u,I,j]!=DIR[v,I,j]
        speed=np.linalg.norm(R["cmd"][u,I,j]-R["cmd"][v,I,j],axis=-1)>.05
        # Both goal areas are fixed and independent of team.
        dd={}
        for name,k in groups.items():
            z=valid&k
            g=vals[z]
            dd[name]=dict(n=z.sum(),skill=skill[z].sum(0),direction=steer[z].sum(0),
                  velocity=speed[z].sum(0),median_gap_change_mm=[median(g[:,j]) for j in (0,1)],
                  further_over_100mm=(g>100).sum(0),nearer_over_100mm=(g< -100).sum(0),
                  both_gap_med_mm=[[median(v[z,i]) for i in (0,1)] for v in gap])
        result[str(sec)]=dd
    return result


def sides(a,base,x,y):
    # At +0.6/1.2/1.8 seconds from each actual fork; only both still active.
    out={}
    pre=np.where(a==3,FT+4,FT)
    u=np.broadcast_to(base,I.shape)
    for offset in (0,4,8,12,16,20):
        j=pre+offset
        z=(a!=u)&R["active"][a,I,j]&R["active"][u,I,j]
        out[str(offset)]={}
        for key,buf in (("axis",DIR),("skill",R["skills"])):
            across=buf[a,I,j]!=buf[u,I,j]
            # A within-branch change differs from a change relative to the baseline.
            within=buf[a,I,j]!=buf[a,I,pre-1]
            for what,bits in (("vs_PPO",across),("vs_prior",within)):
                b=bits[:,0].astype(int)+2*bits[:,1]
                out[str(offset)][key+"_"+what]=[tally(x,y,z&(b==r)) for r in range(4)]
    return out


def portion(a,baseline=0):
    x=events(baseline)
    y=events(a)
    t=timing(x,y)
    t["differ"]=tally(x,y,a!=baseline)
    t["by_arm"]={str(k):tally(x,y,a==k) for k in (0,1,2,3)}
    t["by_domain"]={s:tally(x,y,D["domain"]==i) for i,s in enumerate(SEEDS)}
    t["by_color"]={str(i):tally(x,y,D["side"]==i) for i in (0,1)}
    t["opponents"]={s:tally(x,y,D["opponent"]==i) for i,s in enumerate(RIVALS_)}
    t["cross"]={k:{s:tally(x,y,(D["domain"]==j)&(D["opponent"]==i)) for i,s in enumerate(RIVALS_)}
                for j,k in enumerate(SEEDS)}
    return t


def per_case():
    modes=("ppo","repeat",*MODES)
    actions=[np.zeros(len(I),int),np.ones(len(I),int),M["fused"]["action"],M["vision"]["action"]]
    outcomes=[events(a) for a in actions]
    rows=[]
    for i in I:
        row=dict(board=D["board"][i],physics=list(SEEDS)[D["domain"][i]],opponent=RIVALS_[D["opponent"][i]],
                side=("red","white")[D["side"][i]])
        for name,a,(r,t) in zip(modes,actions,outcomes):
            row[name+"_arm"]=a[i]
            row[name+"_outcome"]=("win","loss","both","unscored")[r[i]]
            row[name+"_seconds"]=round(float(t[i]),5)
            row[name+"_risk"]=int(D["risk"][i,a[i]])
        rows.append(row)
    dump("pairs.csv",rows)


def main():
    global D,M,R,I,DIR
    D,M,R,source=archive()
    I=np.arange(len(D["board"]))
    DIR=np.stack([commands(R["cmd"][:,:,:,j],D["side"]) for j in (0,1)],-1)
    zero=np.zeros_like(I)
    original=events(0)
    out=dict(source=source,repeat=portion(zero+1))
    for mode,rec in M.items():
        a=rec["action"]
        y=events(a)
        z=out[mode]=portion(a)
        z["vs_repeat_on_requests"]=portion(a,(a!=0).astype(int))
        z["behavior"]=behavior(a,zero,original,y)
        z["changes"]=sides(a,zero,original,y)
        z["control_repeat"]=behavior((a!=0).astype(int),zero,original,events((a!=0).astype(int)))
        checked(z["total"][:,0].sum()==read(OUT/"report.json")["comparisons"][mode]["wins"],"Totals")
        print(mode,z["differ"],z["pre8"],z["by_domain"],flush=True)
    a=M["vision"]["action"]
    b=M["fused"]["action"]
    out["vision_vs_fused"]=portion(a,b)
    out["agreement"]={str((i,j)):tally(original,events(a if i==0 else b),(b==i)&(a==j))
         for i in (0,2,3) for j in (0,2,3)}
    per_case()
    save("audit.json",out)


if __name__=="__main__":
    main()
