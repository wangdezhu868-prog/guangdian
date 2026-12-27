"""Offline only. No CUDA graphs, no saved match files, no synthetic claims about G13 outcomes."""
import ast
import csv
import io
import os
from types import SimpleNamespace as Obj
import numpy as np
from strategy_v2.g13_plan import (N,ARMS,LAYOUTS,ROOT,G12,PRIOR,EXTRA,END,SEEDS,BASES,
                  SIGNALS,FORK,FT,RECORD,SKILL,read,checked,digest)
from strategy_v2.g13_policy import gate,camera_signals,VisionPrefix
from strategy_v2.g13_audit import verify_batch,summary_row
from strategy_v2.g13_report import compute,csv_data,chinese
from strategy_v2.g7_options import local as observe_local


def test_signals():
    n=10
    s=np.arange(n)%2
    tr=np.zeros((n,32,6),np.float32)
    tr[:,:,4]=-1.
    tr[:,:2,4:6]=[0.,1.]
    tr[:,0,2]=s
    tr[:,1,2]=1-s
    tr[:,0,0]=np.where(s==0,1200.,1800.)
    tr[:,1,0]=np.where(s==0,2280.,720.)
    tr[:,:2,1]=1000.
    x=np.zeros((n,28),np.float32)
    x[:,0]=1800.
    x[:,11]=1.
    x[:,12]=-300.
    p=np.tile(np.array([1.,1.,0.,10.,0.]),(n,1))
    a=np.ones(n,bool)
    checked(gate(28,x,tr,s,a,p)[:,-1].all(),"Both roles must pass nominal geometry")
    p[0,0]=0.
    p[1,1]=0.
    p[2,2]=11.
    p[3,3]=11.
    a[4]=False
    x[5,11]=0.
    tr[6,1,4]=.62
    tr[7,1,5]=.59
    tr[8,0,0]=820. # own gap 453.5, rival 353.5: exactly 100 is excluded.
    checked(gate(28,x,tr,s,a,p)[:,-1].tolist()==[False]*9+[True],"Eligibility boundaries")
    for bad in (27,29):
        try:
            gate(bad,x,tr,s,a,p)
            raise AssertionError("Unexpected time accepted")
        except ValueError:
            pass


def tick_test():
    """Compile actual tick and command-update methods in a CPU test harness with mock Warp arrays."""
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    checked(not torch.cuda.is_initialized(),"CPU harness requires no GPU")
    module=ast.parse((ROOT/"g13_gpu.py").read_text("utf8"))
    cls=next(node for node in module.body if isinstance(node,ast.ClassDef) and node.name=="G13")
    methods=[node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name in ("request","tick")]
    checked(len(methods)==2,"Runner functions")
    program=ast.Module(body=methods,type_ignores=[])
    ctx=dict(np=np,torch=torch,wp=Obj(to_torch=lambda x:x),FORK=FORK,SKILL=SKILL,RECORD=RECORD,END=END,
       EXTRA=EXTRA,local=observe_local,N=N,checked=checked,gate=gate,build_obs_gpu=lambda *a:None,
       _merge_decisions=lambda c,s,x,y,*unused:(c.copy_(x),s.copy_(y)))
    exec(compile(program,"G13_test_cpu","exec"),ctx)
    fake=type("CPUOnly",(),{k:ctx[k] for k in ("tick","request")})()
    n=N
    idx=torch.arange(n)
    side=idx%2
    slot=idx,side
    zero=lambda *dims:torch.zeros(dims,dtype=torch.float32)
    cars=zero(n,2,7)
    cars[:,:,0]=torch.tensor([1800.,1200.])
    cars[:,:,1]=1000.
    kin=zero(n,2,8)
    kin[:,:,0]=torch.tensor([2100.,900.])
    kin[:,:,1]=1000.
    tracks=zero(n,2,32,9)
    tracks[:,:,:,4]=-1.
    tracks[:,:,:2,4:6]=torch.tensor([0.,1.])
    tracks[:,:,:2,1]=1000.
    tracks[:,:,0,0]=torch.tensor([1200.,1800.])
    tracks[:,:,1,0]=torch.tensor([2280.,720.])
    tracks[:,:,0,2]=torch.tensor([0.,1.])
    tracks[:,:,1,2]=torch.tensor([1.,0.])
    fake.n=n
    fake.idx=idx
    fake.side=side
    fake.slot=slot
    fake.s=side.numpy()
    fake.num=np.arange(n)
    fake.device="cpu"
    fake.arena=Obj(observe=lambda:(cars,None,None,None),cmd=zero(n,4),ticks=None,
                  active=torch.ones(n,dtype=torch.int32),step=lambda:None)
    fake.belief=Obj(update=lambda *args:(tracks,None))
    fake.opp_model=Obj(update=lambda *args:(None,kin))
    fake.switcher=Obj(select=lambda *args:None,chosen_skill=torch.full((n,2),10,dtype=torch.int32),
                      do_switch=torch.zeros((n,2),dtype=torch.int32))
    fake.nets=[]
    fake.decisions=[]
    fake._chosen_buf=torch.zeros((n,2),dtype=torch.int32)
    fake._switch_buf=fake._chosen_buf.clone()
    fake._v2_mask_buf=None
    fake.mask_gpu=zero(n,2,12)
    fake.obs_gpu=None
    ids=torch.zeros((n,2),dtype=torch.int32)
    fake.skills=Obj(evaluate=lambda *args,**kw:None,exec_skill=ids,exec_meta=zero(n,2,6),
                    best_aff=zero(n,2,12,6),best_route=zero(n,2,12,12))
    def execute(*args):
        ids.copy_(torch.where(fake._switch_buf>0,fake._chosen_buf,ids))
    fake.skills.execute=execute
    fake.skills.best_aff[:n//2,:,11,0]=1.
    fake.mask_gpu[:n//2,:,11]=1.
    fake.start_tick=28
    fake.fork_x=None
    fake.pose={24:cars[slot][:,:2].numpy()}
    fake.rec={}
    fake.prior=None,None,None
    for arm in ARMS:
        ids.zero_()
        fake.tick(28,arm)
        expected=n//2 if arm=="spoil" else 0
        checked((ids[:,0]==11).sum().item()+(ids[:,1]==11).sum().item()==expected,"Skill override")
        checked((ids[idx,1-side]==0).all().item(),"Opponent modified")
        checked((fake.rec[28][4]==2).sum()==expected,"Intervention audit mismatch")
    checked(not torch.cuda.is_initialized(),"Unexpected CUDA initialization")


def prefix(base,j,z):
    """Exercise the online G11 prefix on the actual G12 selected paths before any t28 action."""
    if base=="ppo":
        arms=np.zeros(N,int)
    else:
        with np.load(G12/"choices.npz",allow_pickle=False) as f:
            arms=f["vision"][j*N:(j+1)*N]
    k=np.arange(N)
    x=z["local"][arms,k]
    tr=z["tracks"][arms,k]
    alive=z["active"][arms,k]
    cmd=z["cmd"][arms,k]
    st=z["state"][arms,k]
    if base=="vision":
        net=VisionPrefix()
        prior=np.zeros(N,bool)
        for index,t in enumerate((20,24)):
            slot=t-RECORD
            on,skill,_=net.advise(t,x[:,slot-5:slot+1],tr[:,slot-5:slot+1],cmd[:,slot-5:slot,0],z["side"],
                                st[:,index],alive[:,slot],prior)
            checked(np.array_equal(on,arms==2+index),"G11 live and archived disagreement")
            checked(np.array_equal(z["skills"][arms,k,slot,0][on],skill[on]),"Wrong G11 prefix route")
            prior|=on
    return arms


def fixture(z,mode,arms):
    """In memory no-intervention fixture. Reuse authentic G12 terminal poses for score auditing only."""
    i=np.arange(N)
    branch=("winner","valid","health","score","gold_time","foul_counts","settled_q","gold_mask",
            "active","local","cmd","skills","override","qpos","contact","tracks","pressure",
            "later_live","later_q","later_cmd","later_skill")
    case={k:np.broadcast_to(z[k][arms,i],(3,*z[k].shape[1:])) for k in branch}
    for k in ("q0","params","domain","orientation","side","opponent","board","colors","values","delay",
              "sizes","trackers","dr"):
        case[k]=z[k]
    case.update(state=z["state"][arms,i],prefix=np.array(["fixture"]*3),base=np.array(mode))
    plan=np.zeros((3,N,5),np.float32)
    plan[:,:,2]=case["skills"][:,:,FT-1,0]
    plan[:,:,3]=case["skills"][:,:,FT,0]
    case.update(proposal=plan,route11=np.zeros((3,N,12)),aff11=np.zeros((3,N,6)))
    flags=gate(28,case["local"][0,:,FT],case["tracks"][0,:,FT],case["side"],case["active"][0,:,FT],plan[0])
    case["signals"]=np.stack([flags]*3)
    return case


def preflight():
    test_signals()
    tick_test()
    verified=read(G12/"verified.json")
    pilot=read(G12/"brief"/"prior.json")
    rows={k:[] for k in BASES}
    for j,tag in enumerate(SEEDS):
        name=tag+".npz"
        checked(digest(G12/name)==verified["data"][name],"Changed reference "+tag)
        with np.load(G12/name,allow_pickle=False) as f:
            source=dict(f)
        for base in BASES:
            a=prefix(base,j,source)
            z=fixture(source,base,a)
            keep=verify_batch(z,base,tag,fixture_seed=PRIOR)
            rows[base].append(summary_row(z,keep))
    out={}
    for base in BASES:
        d={k:np.concatenate([r[k] for r in rows[base]]) for k in rows[base][0]}
        rep=compute(d,base)
        txt=chinese(rep).decode("utf8")
        checked("G13" in txt and not rep["eligible_for_review"],"Report fixture")
        table=list(csv.DictReader(io.StringIO(csv_data(d).decode("utf-8-sig"))))
        checked(len(table)==1920 and not sum(int(r["request"]) for r in table),"No-op fixture")
        p=pilot[base]["all"]["both"]["all"]
        alerts=d["signals"][:,3]
        checked(alerts.sum()==p["triggers"] and d["win"][alerts,0].sum()==p["win"],"Pilot mismatch")
        out[base]=dict(g12_observations=len(alerts),gate_matches=int(alerts.sum()),
                    vision_prefix_early_or_late=int(d["prefix_changed"].sum()))
    print("CPU preflight OK. G12 fixtures only. No G13 outcomes generated.",out)
    from strategy_v2.g13_portable import pilot as portable_pilot
    out["approximate_portable_support"]=portable_pilot()
    for k,v in out["approximate_portable_support"].items():
        checked(v["double_alert"]==out[k]["gate_matches"],"Reference alert coverage mismatch")
        print(k,"G12 approximate eligible in CPU library",v["portable11"],"layouts",len(v["boards"]))
    return out


if __name__=="__main__":
    preflight()
