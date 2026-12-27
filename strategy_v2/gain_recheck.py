"""Find the earliest per-substep divergence in a duplicate-policy batch.
No switch to a different solver, no modification of the physics graph.
A 768-world ALL attempt exceeded the installed Warp reduction buffer index limit.
"""
import argparse
from unittest.mock import patch
import torch
import warp as wp
import mujoco_warp as mjw
from strategy_v2.gain_arena import Match,OUT,check,digest,save,RIVALS
from strategy_v2.arena_v2 import SUBSTEPS
from pathlib import Path


@torch.no_grad()
def probe(ticks=50):
    check()
    args=argparse.Namespace(seed=16560000,layouts=1,dr=True,name="micro")
    g=Match(4,shared_localization=True)
    a=g.arena
    d=a.data
    tensors={k:wp.to_torch(getattr(d,k)) for k in ("qpos","qvel","qfrc_constraint","nefc")}
    tensors.update(cmd=wp.to_torch(a.cmd),executed=wp.to_torch(a._cmd_exec),
                   dr_delay=wp.to_torch(a.dr_delay),dr=wp.to_torch(a.dr_params))
    original=wp.capture_launch
    history=[]
    def record(graph,*p,**kw):
        original(graph,*p,**kw)
        if graph is not a._graph:return
        snapshot={k:v.clone() for k,v in tensors.items()}
        for k in ("worldid","geom","pos","dist"):
            snapshot[k]=wp.to_torch(getattr(d.contact,k)).clone()
        snapshot["count"]=wp.to_torch(d.nacon).clone()
        history.append(snapshot)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.setup(args,[(k,RIVALS[0]) for k in ("read","repeat")],True)
        for key in ("qpos","qvel","dr","dr_delay"):
            assert torch.equal(tensors[key][:2],tensors[key][2:]),key
        with patch.object(wp,"capture_launch",record):
            for i in range(ticks):
                g.tick(i)
                assert len(history)==(i+1)*SUBSTEPS
        trace={k:torch.stack([row[k] for row in history]).cpu().numpy() for k in history[0]}
    def contacts(t,i):
        n=int(trace["count"][t,0])
        w=trace["worldid"][t,:n]==i
        def get(key):return trace[key][t,:n][w].tolist()
        return [[pair,xyz,dist] for pair,xyz,dist in zip(get("geom"),get("pos"),get("dist"))]
    def mark(t):return dict(tick=t//SUBSTEPS+1,substep=t%SUBSTEPS+1,seconds=(t+1)*.15/SUBSTEPS)
    result=[]
    for i in range(2):
        record_pair={}
        for k in tensors:
            x=trace[k].reshape(ticks*SUBSTEPS,4,-1)
            times,indices=(x[:,i]!=x[:,i+2]).nonzero()
            if not len(times):
                record_pair[k]=None
                continue
            t,j=int(times[0]),int(indices[0])
            left,right=contacts(t,i),contacts(t,i+2)
            record_pair[k]=dict(**mark(t),component=j,values=x[t,[i,i+2],j].tolist(),
                                  same_contacts_sorted=sorted(left)==sorted(right),
                                  same_contacts_ordered=left==right)
            if k=="qfrc_constraint":record_pair[k]["contacts"]=[left,right]
        for t in range(len(history)):
            left,right=contacts(t,i),contacts(t,i+2)
            if left!=right:
                record_pair["first_contact_difference"]=dict(**mark(t),same_set=sorted(left)==sorted(right),contacts=[left,right])
                break
        result.append(record_pair)
    report=dict(seed=args.seed,rival=RIVALS[0],mode=int(a.sim.opt.deterministic),substeps=SUBSTEPS,
                ticks=ticks,source=digest(Path(__file__)),warp=wp.__version__,mjwarp=getattr(mjw,"__version__","unknown"),
                comparisons=result)
    save(OUT/"substep.json",report)
    for row in result:
        print({k:(v["tick"],v["substep"]) if v else None for k,v in row.items()})

if __name__=="__main__":probe()
