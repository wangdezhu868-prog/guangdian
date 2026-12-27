"""Replay only the recorded G19 observer and opposing controller on Warp CPU.
No arena, dynamics, weight updates, CUDA or old archive writes. Use via g20_audit.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",
                  NUMEXPR_NUM_THREADS="2",PYTHONUTF8="1")
from pathlib import Path
import numpy as np
import warp as wp

wp.config.log_level=wp.LOG_WARNING
if os.environ.get("G20_AUDIT_CACHE"):
    wp.config.kernel_cache_dir=os.environ["G20_AUDIT_CACHE"]
wp.init()
if wp.get_cuda_device_count()!=0:
    raise RuntimeError("Only CPU allowed")
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
from strategy_v2.mini_kernels import _navigation_v2,_detections_v2
from strategy_v2.belief import BeliefStateGPU
from strategy_v2.opponent_model import OpponentModelGPU
from strategy_v2.hysteresis_switcher import HysteresisSwitcherGPU
from strategy_v2.skills import SkillLibraryGPU, N_SKILLS, LOCAL_CANDS, _seg_blocked_car
from strategy_v2.obs_builder import build_obs_gpu, OBS_DIM
from strategy_v2.policy_net import load_checkpoint
from strategy_v2.portable.skills import _seg_blocked_cpu
from win_lab.device_arena import _new_frame


@wp.kernel(enable_backward=False)
def lane_origin(seed:wp.array(dtype=int),tick:wp.array(dtype=int),identity:wp.array3d(dtype=int)):
    # Same shuffled lane indexing as mini_kernels._detections_v2. No policy consumes this table.
    w,s,k=wp.tid()
    t=tick[w]
    if _new_frame(t):
        rot=wp.rand_init(seed[w],t*128+s*64+33)
        shift=wp.randi(rot,0,32)
        stride=2*wp.randi(rot,0,16)+1
        identity[w,s,k]=(shift+stride*k)%32


@wp.kernel(enable_backward=False)
def pre_avoidance(car:wp.array3d(dtype=float),kin:wp.array3d(dtype=float),
                  skill:wp.array2d(dtype=int),phase:wp.array2d(dtype=int),route:wp.array4d(dtype=float),
                  nominal:wp.array3d(dtype=float),evade:wp.array2d(dtype=int)):
    # Inspect the chosen waypoint after phase advancement. No effects on subsequent observations.
    w,s=wp.tid()
    evade[w,s]=0
    if phase[w,s]>=6 or skill[w,s]<0:
        return
    k=phase[w,s]
    me=wp.vec2(car[w,s,0],car[w,s,1])
    opp=wp.vec2(kin[w,s,0],kin[w,s,1])
    target=wp.vec2(route[w,s,k,0],route[w,s,k,1])
    delta=target-me
    dist=wp.length(delta)
    unit=delta/wp.max(dist,0.1)
    speed=wp.min(650.0,wp.min(dist/0.15,wp.sqrt(3600.0*wp.max(1.0,dist-10.0))))
    ahead=me+unit*wp.min(dist,speed*0.28)
    nominal[w,s,0]=unit[0]*speed*0.001
    nominal[w,s,1]=unit[1]*speed*0.001
    nominal[w,s,2]=ahead[0]
    nominal[w,s,3]=ahead[1]
    if kin[w,s,0]>=0.0 and kin[w,s,4]<1.5 and _seg_blocked_car(me,ahead,opp,328.0) and wp.length(ahead-opp)<wp.length(me-opp):
        evade[w,s]=1


def dev(x):
    return wp.array(np.ascontiguousarray(x),device="cpu")


def zeros(shape,dtype=float):
    return wp.zeros(shape,dtype=dtype,device="cpu")


def minus(shape,dtype=float):
    return wp.full(shape,-1,dtype=dtype,device="cpu")


def assign_ids(previous,obs,raw,origin,live):
    """On a camera frame, belief writes the exact detection xy to every updated track.
    A track slot can be reused or change object. Never infer a match by proximity.
    """
    out=previous.copy()
    out[obs[:,:,4]<0]=-1
    new=(obs[:,:,4]==0)&live[:,None]
    idx,lane=np.where(new)
    equal=(obs[idx,lane,None,:2]==raw[idx,:,:2]).all(-1)&(raw[idx,:,0]>=0)
    ok=equal.sum(1)==1
    out[idx,lane]=-1
    out[idx[ok],lane[ok]]=origin[idx[ok],equal[ok].argmax(1)]
    return out


def roster(which,side):
    names=("results/ppo_generalist/policy_best.pt","results/psro_league/br_round_2/policy_best.pt",
           "results/psro_league/br_round_3/policy_best.pt")
    nets=[]
    for key in range(3):
        ids=np.flatnonzero(which==key)
        if len(ids):
            model,_=load_checkpoint(Path(__file__).resolve().parent/names[key],device="cpu")
            nets.append([ids,model,model.init_hidden(len(ids),device="cpu")])
    modes=[]
    for j,k in enumerate(which):
        mode="v2_exile_raider" if k==3 else None
        modes.append((None,mode) if side[j] else (mode,None))
    return modes,nets


@torch.inference_mode()
def replay(d,stop):
    n=len(d["board"])
    idx=np.arange(n)
    side=1-d["side"]
    rival=idx,side
    own=idx,d["side"]
    boards=dev(d["board"].astype("i4"))
    colors=dev(d["colors"].astype("i4"))
    values=dev(d["values"].astype("i4"))
    params=dev(d["params"].astype("f"))
    sensors=dev(d["sensors"].astype("i4"))
    assert np.array_equal(d["sensors"],np.stack([d["side"],side],1))
    car=minus((n,2,7)); legacy=minus((n,2,4)); seen=minus((n,2),int)
    det=minus((n,2,32,4)); origin=minus((n,2,32),int)
    belief=BeliefStateGPU(n,device="cpu")
    opponent=OpponentModelGPU(n,device="cpu")
    skills=SkillLibraryGPU(n,device="cpu")
    gate=HysteresisSwitcherGPU(n,device="cpu")
    modes,nets=roster(d["role"],side)
    gate.configure(modes)
    mask=dev(np.eye(2,dtype="i4")[side])
    obs=zeros((n,2,OBS_DIM)); legal=zeros((n,2,N_SKILLS))
    candidate=zeros((n,2),int); switch=zeros((n,2),int)
    out=zeros((n,4)); nom=zeros((n,2,4)); evade=zeros((n,2),int)
    batches=[]
    track_id=np.full((n,32),-1,np.int16)
    last=np.zeros(n,int)
    for t in range(stop):
        pos=dev(d["qpos"][:,t]);vel=dev(d["velocity"][:,t])
        live=d["active"][:,t]
        active=dev(live.astype("i4"));ticks=dev(np.full(n,t*30,"i4"))
        wp.launch(_navigation_v2,(n,2),[pos,vel,boards,ticks,active,sensors,1,params,car,legacy,seen],device="cpu")
        wp.launch(_detections_v2,(n,2,32),[pos,colors,values,boards,ticks,active,legacy,params,det],device="cpu")
        wp.launch(lane_origin,(n,2,32),[boards,ticks,origin],device="cpu")
        tr,summary=belief.update(car,det,ticks,active)
        tracks=tr.numpy()[rival]
        track_id=assign_ids(track_id,tracks,det.numpy()[rival],origin.numpy()[rival],live)
        post,kin=opponent.update(car,summary,active)
        skills.evaluate(car,tr,summary,kin,ticks,active,golden=True)
        c,s=gate.select(active,ticks,True,summary,post,skills)
        chosen=c.numpy().copy(); ask=s.numpy().copy()
        if t%2==0:
            build_obs_gpu(car,summary,post,kin,skills,ticks,True,obs,legal)
            for item in nets:
                ids,model,h=item
                sl=ids,side[ids]
                sk,tm,_,_,_,h=model.act(torch.from_numpy(obs.numpy()[sl]),torch.from_numpy(legal.numpy()[sl]),h,deterministic=True)
                item[2]=h
                chosen[sl]=sk.numpy()
                ask[sl]=tm.numpy()
        else:
            for ids,_,_ in nets:
                chosen[ids,side[ids]]=last[ids]
                ask[ids,side[ids]]=0
        last=chosen[rival].copy()
        candidate.assign(chosen)
        switch.assign(ask)
        counts=skills.skill_usage.numpy()[rival].sum(1)
        # Snapshot immediately before any recommit. Mirrors skills._execute.
        previous=skills.exec_skill.numpy()[rival]
        old_phase=skills.exec_phase.numpy()[rival]
        deadline=skills.exec_meta.numpy()[rival][:,1]
        check=skills.exec_stall.numpy()[rival]
        current=np.float32(t*30)*np.float32(.005)
        drift=np.linalg.norm(car.numpy()[rival][:,:2]-check[:,1:3],axis=-1)
        stall=(previous>=0)&(current-check[:,0]>np.float32(1.35))&(drift<np.float32(35.))
        timeout=(previous>=0)&(current>=deadline)
        ended=(previous>=0)&(old_phase>=6)
        initial=previous<0
        out.zero_()
        skills.execute(car,kin,ticks,active,mask,candidate,switch,out)
        commit=skills.skill_usage.numpy()[rival].sum(1)!=counts
        assert np.all((stall|timeout|ended|initial|(ask[rival]!=0))[commit])
        nom.zero_()
        wp.launch(pre_avoidance,(n,2),[car,kin,skills.exec_skill,skills.exec_phase,skills.exec_route,nom,evade],device="cpu")
        phase=skills.exec_phase.numpy()[rival]
        skill=skills.exec_skill.numpy()[rival]
        scores=skills.cand_score.numpy().reshape(n,2,N_SKILLS,LOCAL_CANDS)[idx,side,skill]
        local_id=scores.argmax(1)
        ties=scores==scores.max(1)[:,None]
        ties[~commit]=False
        route=skills.exec_route.numpy()[rival]
        candidates=skills.cand_route.numpy().reshape(n,2,N_SKILLS,LOCAL_CANDS,6,2)[idx,side,skill]
        same_path=(candidates==route[:,None]).all((2,3))
        assert np.all(same_path[commit,local_id[commit]])
        proposed=out.numpy().reshape(n,2,2)[rival]
        avoid=evade.numpy()[rival]>0
        raw=nom.numpy()[rival]
        follow=live&(phase<6)&(skill>=0)
        nominal=np.where(follow[:,None],raw[:,:2],proposed)
        assert np.allclose(proposed[~avoid],nominal[~avoid],rtol=0.,atol=.000001)
        assert not (avoid&~follow).any()
        opp=kin.numpy()[rival]
        me=car.numpy()[rival][:,:2]
        cross=np.array([b[0]>=0 and b[4]<1.5 and _seg_blocked_cpu(*map(float,(*a,*h,*b[:2])),328.)
                        and np.linalg.norm(h-b[:2])<np.linalg.norm(a-b[:2]) for a,h,b in zip(me,raw[:,2:],opp)])
        assert np.array_equal(avoid,cross&follow)
        batch=dict(skill=skill,cmd=proposed,chosen=last,switch=ask[rival],commit=commit,phase=phase,
                   route=route,tracks=tracks,track_id=track_id,lc=local_id.astype(np.int16),
                   tie=ties,alias=same_path&ties,nominal=nominal,avoid=avoid,me=me,kin=opp,
                   stall=stall,timeout=timeout,ended=ended,initial=initial,deadline=deadline,
                   displacement=drift,check_time=check[:,0],previous=previous,old_phase=old_phase,
                   owntracks=tr.numpy()[own][:,:,:6])
        batches.append(batch)
    return {k:np.stack([b[k] for b in batches],axis=1) for k in batches[0]}


def main():
    import sys
    src,out=sys.argv[1:3]
    with np.load(src,allow_pickle=False) as z:d=dict(z)
    with wp.ScopedDevice("cpu"):
        raw=replay(d,d["active"].shape[1])
    np.savez_compressed(out,**raw)
    print("CPU",len(d["board"]),"rival histories, torch",torch.__version__,"warp",wp.__version__,flush=True)


if __name__=="__main__":
    main()
