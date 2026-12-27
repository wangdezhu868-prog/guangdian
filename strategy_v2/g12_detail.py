"""Post-hoc G12 mechanism checks. Never use the retrospective columns for selecting actions."""
from pathlib import Path
import numpy as np
from strategy_v2.g12_plan import OUT,BASE,LAYOUTS,SEEDS,RIVALS_,EXTRA,RECORD,END,checked,digest,read,save,select
from strategy_v2.g12_audit import evaluation
from strategy_v2.g9_data import commands


def history():
    telemetry=[]
    for tag in SEEDS:
        with np.load(OUT/(tag+".npz"),allow_pickle=False) as f:
            row={}
            for raw,late in (("qpos","later_q"),("cmd","later_cmd"),("skills","later_skill"),("active","later_live")):
                row[raw]=np.concatenate([f[raw],f[late]],2)
            row["colors"]=f["colors"]
            telemetry.append(row)
    trace={k:np.concatenate([r[k] for r in telemetry],int(k!="colors")) for k in telemetry[0]}
    return trace


def metric(q,colors,s):
    x=np.where(s[:,None]==0,q[:,4::3],3.-q[:,4::3])
    dy=np.maximum(np.abs(q[:,5::3]-1.)-.2665,0.)
    dx=np.maximum(np.abs(x-.2)-.1665,0.)
    gap=np.where(colors==s[:,None]+1,np.hypot(dx,dy),np.inf)
    return 1000.*gap.min(1)


def checkgap(d):
    x=d["hist"][:,0,-1]
    tr=d["tr"][:,0]
    s=d["side"]
    own_x=np.where(s==0,x[:,0],3000.-x[:,0])
    dx=np.maximum(abs(own_x[:,None]-tr[:,:,0])-147.,0.)
    dy=np.maximum(abs(1000.+x[:,20,None]-tr[:,:,1])-147.,0.)
    visible=(tr[:,:,2]==(1-s)[:,None])&(tr[:,:,4]>=0.)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.6)
    gap=np.where(visible,np.hypot(dx,dy)-33.5,900.).min(1)
    checked(np.allclose(x[:,33],gap,atol=.001,rtol=0.),"Wrong team or axis for gap")
    checked(np.array_equal(x[:,33]<100.,gap<100.),"Eligibility mismatch")
    return gap


def context(d,mode,out,a):
    gap=checkgap(d)
    gate=a[mode+"100"]
    original=a[mode]
    i=np.arange(len(gate))
    k=d["keep"]
    checked((gate[original!=2]==original[original!=2]).all(),"Late action changed")
    checked(np.array_equal(gate==2,(original==2)&(gap<100.)),"Wrong early screen")
    y=d["win"][i,original]
    p=d["win"][i,gate]
    b=d["win"][:,0]
    z=out["screen"]={}
    for name,mask in [("near",(gap<100.)&(original==2)),("far",(gap>=100.)&(original==2)),
               ("late_after_veto",(gate==3)&(original==2)),("unchanged_late",(original==3))]:
        board={}
        for label,group in [("all",k),("red",d["side"]==0),("white",d["side"]==1),
                   ("standard",d["domain"]==0),("random",d["domain"]==1),
                   ("random_white",(d["domain"]==1)&(d["side"]==1))]:
            use=k&mask&group
            board[label]=dict(n=int(use.sum()),boards=len(set(d["board"][use])),
                     wins_ppo_original_gate=[int(q[use].sum()) for q in (b,y,p)],
                     early_model_vs_ppo=int((y-b)[use].sum()),gate_vs_ppo=int((p-b)[use].sum()))
        z[name]=board
    records={}
    for j in range(LAYOUTS):
        used=k&(d["board"]==BASE+j)
        if not used.any():
            continue
        records[str(BASE+j)]=dict(triggers=int((used&(gate>0)).sum()),delta=int((p-b)[used].sum()),
            net_by_color=[int((p-b)[used&(d["side"]==c)].sum()) for c in (0,1)],
            net_by_mirror=[int((p-b)[used&(d["orientation"]==c)].sum()) for c in (0,1)])
    out["seeds"]=records


def describe(d,a,tr,dirn):
    idx=np.arange(len(a))
    selected=d["keep"]&(a!=0)
    p=d["win"][idx,a]
    raw=d["win"][:,0]
    t=d["time"]
    loss=(raw>p)&(t[:,0]>8)&selected
    by_clock=[]
    for mask in (loss,(p>raw)&(t[idx,a]>8)&selected):
        times=t[idx,a] if mask is loss else t[:,0]
        by_clock.append([int((mask&z).sum()) for z in ((times>0)&(times<=8),times>8,times==0)])
    steps=(*range(RECORD,END+1),*EXTRA)
    result=dict(late_exclusive_other_event=by_clock,trace={})
    s=d["side"]
    for j,tick in enumerate(steps):
        if tick not in (20,24,28,32,36,40,46,48,52,54,60,66,80,100):
            continue
        alive=tr["active"][:,:,j]
        q=tr["qpos"][:,:,j]
        cmd=tr["cmd"][:,:,j]
        skills=tr["skills"][:,:,j]
        z=result["trace"][str(tick)]={}
        for label,arm,subset in (("active",a,selected),("repeat",np.ones_like(a),selected),
                                 ("PPO_wins_after8_only",a,loss)):
            k=alive[0]&alive[arm,idx]&subset
            ii=idx[k]
            act=arm[k]
            msk=(act,ii)
            ch=dirn[act,ii,j]!=dirn[0,ii,j]
            dl=skills[msk]!=skills[0,ii]
            speed=np.linalg.norm(cmd[msk]-cmd[0,ii],axis=-1)>.05
            gaps=[]
            for who in (s,1-s):
                delta=metric(q[msk],tr["colors"][ii],who[ii])-metric(q[0,ii],tr["colors"][ii],who[ii])
                gaps.append(None if not len(ii) else round(float(np.median(delta)),2))
            z[label]=dict(n=len(ii),axis=ch.sum(0).tolist(),skill=dl.sum(0).tolist(),
                        speed=speed.sum(0).tolist(),median_gap_delta_mm=gaps)
    return result


def main():
    report=read(OUT/"report.json")
    d,_=evaluation()
    a=select(d)
    checked(report["data"]["choices"]==digest(OUT/"choices.npz"),"Changed choices")
    with np.load(OUT/"choices.npz") as f:
        for k,v in a.items():
            checked(np.array_equal(f[k],v),"Different branch "+k)
    tr=history()
    dirs=np.stack([commands(tr["cmd"][:,:,:,j],d["side"]) for j in (0,1)],-1)
    out=dict(source=digest(Path(__file__)),report=digest(OUT/"report.json"))
    for mode in ("vision","fused"):
        for name in (mode,mode+"100"):
            out[name]=describe(d,a[name],tr,dirs)
        context(d,mode,out[mode+"100"],a)
    save(OUT/"detail.json",out)
    for mode in ("vision100","fused100"):
        m=out[mode]
        print(mode,{k:v["all"] for k,v in m["screen"].items()})
        print({j:m["trace"][j]["active"] for j in ("24","40","54","80")})


if __name__=="__main__":
    main()
