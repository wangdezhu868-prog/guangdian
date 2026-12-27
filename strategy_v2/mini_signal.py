"""Paired intervention on the delivered opponent channel of a frozen dual-camera policy."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

from strategy_v2 import mini_gmr as g
from strategy_v2 import mini_gmr_gpu as base
from strategy_v2.mini_latency import read,digest,layout,ROOT

# lag and late use the paired runner's conventional baseline/prefix slot names.
ARMS=("lag","late","position","delay","zero","zero_none","zero_pos","zero_delay")
SEEDS={"fixed":77100000,"noise":77200000}
COUNT=15
BLOCKS=4
TIMING={k:(3,0,0) for k in ARMS}
PAIRS=(("lag","late"),("zero","zero_none"),("zero","lag"),("lag","position"),
       ("lag","delay"),("zero","zero_pos"),("zero","zero_delay"))
REFERENCE=ROOT/"results/mini_gmr"
METRICS=("input","obs","choice","skill","route","slot","wire")
# These events are recorded only as long as the two worlds remain identical.
# The first different wire command is included. World states after that are excluded.


def batches():
    for domain,first in SEEDS.items():
        for j in range(BLOCKS):
            seed=first+j*COUNT
            yield domain,seed,layout(seed,COUNT)


def schedule(group):
    rows=[]
    for b,role,seat in group:
        d=next((d for d,s in SEEDS.items() if s<=b<s+COUNT*BLOCKS),None)
        if d is None:
            raise ValueError("unexpected board")
        beat,mcu=g.phase(g.SEEDS[d]+b-SEEDS[d])
        steps=(g.timeline(g.costs(b),beat,mcu,True)+g.DT_US-1)//g.DT_US
        parity=((mcu+g.DT_US-1)//g.DT_US)%2
        if (steps%2!=parity).any():
            raise ValueError("unexpected sampling grid")
        rows.append([1,parity,*steps])
    table=np.tile(np.asarray(rows,dtype=np.int32),(8,1))
    table[4*len(group):,0]=2
    return table


def intervene(raw,used,history,ids,seats,n):
    """Keep the plant's tracker intact. Treat the latest delivered value as a sample and hold."""
    used.copy_(raw)
    v=raw[ids,seats,2:7].view(2,4,n,5)
    h=history.view(2,4,n,5)
    altered=v.clone()
    altered[:,1,:,:2]=-1
    altered[:,1,:,2:]=0
    altered[:,2,:,2:4]=0
    altered[:,3]=h[:,3]
    used[ids,seats,2:7]=altered.view(-1,5)
    h.copy_(v)


class Audit:
    """Aggregate only in GPU memory, without additional per-step device synchronization."""
    def __init__(self,runner,ids,seats,n):
        import torch
        import warp as wp
        a=runner.arena
        self.r=runner
        self.ids,self.seats,self.n=ids,seats,n
        self.src=a.observe
        self.shadow=wp.empty_like(a.cars_v2)
        self.delivered=wp.to_torch(self.shadow)
        self.hist=torch.zeros((a.n,5),device=ids.device)
        self.hist[:,:2]=-1.
        self.t=0
        self.first=torch.full((a.n,len(METRICS)+1),-1,dtype=torch.int32,device=ids.device)
        self.rec=torch.full((a.n,8),-1,dtype=torch.int32,device=ids.device)
        self.bad=torch.zeros(a.n,dtype=torch.bool,device=ids.device)
        self.slot=torch.full((a.n,),-1,dtype=torch.int32,device=ids.device)
        self.usage=torch.zeros_like(self.slot)
        self.ref=(ids//(4*n))*(4*n)+ids%n
        self.cache={field:wp.to_torch(x) for field,x in {
            "q":a.data.qpos,"v":a.data.qvel,"raw":a.cars_v2,"active":a.active,
            "dets":a.detections,"cmd":a.cmd,"chosen":runner._chosen_buf,"switch":runner._switch_buf,
            "obs":runner.obs_gpu,"mask":runner.mask_gpu,"exec":runner.skills.exec_skill,
            "route":runner.skills.exec_route,"count":runner.skills.skill_usage,
            "cand":runner.skills.cand_score}.items()}

    def observe(self):
        cars,dets,c,p=self.src()
        if self.r.arena._controls!=self.t or cars is not self.r.arena.cars_v2:
            raise ValueError("changed perception order")
        intervene(self.cache["raw"],self.delivered,self.hist,self.ids,self.seats,self.n)
        return self.shadow,dets,c,p

    def record(self):
        import torch
        a=self.r.arena
        if a._controls!=self.t:
            raise ValueError("changed control index")
        t=self.t
        self.t+=1
        ix,seat,ref=self.ids,self.seats,self.ref
        def own(x):
            return x[ix,seat]
        def different(x):
            return (x!=x[ref]).reshape(a.n,-1).any(dim=1)
        c=self.cache
        active=c["active"]!=0
        keep=(self.first[:,6]<0)
        live=active&keep
        # Until a wire command changes both trajectories must be bit-identical.
        self.bad|=keep & different(active)
        for key in ("q","v","raw"):
            self.bad|=live & different(c[key])
        d=c["dets"]
        self.bad|=live & different(torch.where(d[...,:1]>=0,d,0.))
        self.bad|=live & different(self.delivered[ix,1-seat])
        self.bad|=live & different(own(self.delivered)[:,:2])
        self.first[:,7].masked_fill_(active & (self.first[:,7]<0) & (own(self.delivered)[:,6]>.5),t)
        # Mirror skills.py: on a new commitment gold skills 10/11 choose the
        # lowest-index maximum, local candidate = tracked slot + 32*variant.
        skill=own(c["exec"])
        use=own(c["count"]).sum(dim=1,dtype=torch.int32)
        changed=(use>self.usage)&active
        self.bad|=active & ((use<self.usage)|(use>self.usage+1))
        scores=c["cand"].view(a.n,2,12,64)[ix,seat,skill.clamp(0,11).long()]
        slot=(scores.argmax(dim=1)%32).int()
        self.slot=torch.where(changed,slot,self.slot)
        self.slot.masked_fill_((skill!=10)&(skill!=11),-1)
        self.usage.copy_(use)
        xy=own(c["cmd"].view(a.n,2,2))
        choice=own(c["chosen"])
        input_change=different(own(self.delivered)[:,2:])
        obs_change=(different(own(c["obs"]))|different(own(c["mask"]))) if t%2==0 else False
        choice_change=(different(choice)|different(own(c["switch"]))) if t%2==0 else False
        route=own(c["route"])
        route_change=((route-route[ref]).abs()>1.).flatten(1).any(1)
        slot_change=different(self.slot)&(self.slot>=0)&(self.slot[ref]>=0)
        wire_change=different(xy)
        for j,change in enumerate((input_change,obs_change,choice_change,different(skill),
                                   route_change,slot_change,wire_change)):
            self.first[:,j].masked_fill_(live & (self.first[:,j]<0) & change,t)
        # At the first different command report both adopted skills and targets.
        px=torch.round(xy*1000.).int()
        sides=torch.stack([skill[ref],skill,self.slot[ref],self.slot,px[ref,0],px[ref,1],px[:,0],px[:,1]],1)
        self.rec=torch.where((live&wire_change)[:,None],sides,self.rec)
        self.bad|=live & (self.first[:,0]<0) & (self.first[:,1:7]>=0).any(dim=1)

    def values(self):
        if self.bad.any().item() or self.t!=400:
            raise ValueError("nonidentical upstream trajectory or action before intervention")
        keys=(*METRICS,"feed","ref_skill","arm_skill","ref_slot","arm_slot","ref_x","ref_y","arm_x","arm_y")
        return [dict(zip(keys,map(int,x),strict=True)) for x in
                np.column_stack((self.first.cpu().numpy(),self.rec.cpu().numpy()))]


def run(runner,planes,domain,group,table):
    hooks=[]
    def attach(a,ids,seats,arms,n):
        if arms!=ARMS or n!=120:
            raise ValueError("unexpected layout")
        step=base.delivery(table,True,a,ids,seats,arms,n)
        audit=Audit(runner,ids,seats,n)
        a.observe=audit.observe
        hooks.append((audit,step))
        def recorded_step():
            audit.record()
            step()
        return recorded_step
    rows=base.play(runner,planes,domain,group,ARMS,timing=TIMING,delivery=attach)[0]
    audit,step=hooks.pop()
    a=runner.arena
    penalties=a.foul_counts.numpy()[np.arange(a.n),[r["side"] for r in rows]]
    for row,z,metric,dr,f in zip(rows,audit.values(),step.counts.numpy(),a.dr_delay.numpy(),penalties,strict=True):
        row.update(dr=int(dr),ram=int(f[0]),pin=int(f[1]),reset=int(f[2]),
                   reversals=int(metric[1]),touch_ticks=int(metric[2]),risk_ticks=int(metric[3]),
                   press_peak=int(metric[5]),changes=int(metric[6]),steps=int(metric[8]),**z)
    return rows


def verify(rows):
    """On a known board compare both execution modes, including contact and fix times."""
    path=REFERENCE/"noise_76200000.csv"
    if read(REFERENCE/"finished.json")["files"][path.name]!=digest(path):
        raise ValueError("old archive changed")
    with path.open(encoding="utf8",newline="") as f:
        ref=[x for x in csv.DictReader(f) if x["arm"] in ("ready","zero_ready")]
    current=[x for x in rows if x["arm"] in ("lag","zero")]
    if len(ref)!=240:
        raise ValueError("bad reference size")
    for r,v in zip(ref,current,strict=True):
        if any(str(v[k])!=x for k,x in r.items() if k!="arm"):
            raise ValueError(f"old row mismatch: {r} {v}")
    return len(ref)


def main(dest,restart=False):
    print("available MiB",base.check_resources(startup=True),flush=True)
    import torch
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner
    engine,planes=install(),base.nominal()
    old=read(REFERENCE/"protocol.json")
    deps=dict(old["sha256"])
    for k,h in deps.items():
        if digest(ROOT.parent/k)!=h:
            raise ValueError("changed source "+k)
    deps["strategy_v2/mini_signal.py"]=digest(Path(__file__))
    meta=dict(device=torch.cuda.get_device_name(),engine=engine,planes=planes,sha256=deps,
              reference=digest(REFERENCE/"protocol.json"),dr_seed=base.DR_SEED,seeds=SEEDS,arms=ARMS,
              comparisons=PAIRS,schedule={str(s):g.stamp(schedule(b)) for _,s,b in batches()},files={},verified=240)
    meta=json.loads(json.dumps(meta))
    if any(meta[k]!=old[k] for k in ("engine","planes","dr_seed")) or restart!=dest.exists():
        raise ValueError("changed engine or destination")
    paths=[dest/f"{d}_{s}.csv" for d,s,_ in batches()]
    if restart:
        base.resume(dest,meta,paths)
    runner=MatchRunner(960,shared_localization=True)
    guard_layout(runner.arena)
    if not restart:
        group=layout(76200000,COUNT)
        table=g.schedule(group,("ready",)*4+("zero_ready",)*4)
        print("matched",verify(run(runner,planes,"noise",group,table)),flush=True)
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    for (d,seed,group),path in zip(batches(),paths,strict=True):
        if path.name in meta["files"]:
            continue
        start=monotonic()
        rows=run(runner,planes,d,group,schedule(group))
        with path.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        meta["files"][path.name]=digest(path)
        save(path.with_suffix(".json"),{"sha256":meta["files"][path.name]})
        print(path.name,len(rows),sum(r["valid"] for r in rows),round(monotonic()-start,2),flush=True)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--resume",dest="restart",action="store_true")
    main(**vars(p.parse_args()))
