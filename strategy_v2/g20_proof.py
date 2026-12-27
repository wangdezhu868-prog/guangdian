"""Audit-only Warp sidecars. Never write controller state or hand privileged fields to the player."""
import warp as wp
import numpy as np
import torch
from strategy_v2.skills import _seg_blocked_car,WAYPOINTS,LOCAL_CANDS
from strategy_v2.g20_run import check
@wp.kernel(enable_backward=False)
def _camera_keys(seeds:wp.array(dtype=int), ticks:wp.array(dtype=int), dest:wp.array3d(dtype=int)):
    w,s=wp.tid()
    # Same randomization as the installed mini_kernels._detections_v2.
    rng=wp.rand_init(seeds[w],ticks[w]*128+s*64+33)
    dest[w,s,0]=wp.randi(rng,0,32)
    dest[w,s,1]=2*wp.randi(rng,0,16)+1

@wp.kernel(enable_backward=False)
def _avoidance(cars:wp.array3d(dtype=float),kin:wp.array3d(dtype=float),
               route:wp.array4d(dtype=float),phase:wp.array2d(dtype=int),out:wp.array2d(dtype=int)):
    w,s=wp.tid()
    out[w,s]=0
    k=phase[w,s]
    if k>=6 or k<0 or kin[w,s,0]<0.0 or kin[w,s,4]>=1.5:
        return
    # Reconstruct the avoidance condition in _commit_and_follow_v2 at the active waypoint.
    me=wp.vec2(cars[w,s,0],cars[w,s,1])
    other=wp.vec2(kin[w,s,0],kin[w,s,1])
    p=wp.vec2(route[w,s,k,0],route[w,s,k,1])
    delta=p-me
    dist=wp.length(delta)
    unit=delta/wp.max(dist,0.1)
    speed=wp.min(650.0,wp.min(dist/0.15,wp.sqrt(3600.0*wp.max(1.0,dist-10.0))))
    ahead=me+unit*wp.min(dist,speed*0.28)
    if _seg_blocked_car(me,ahead,other,328.0) and wp.length(ahead-other)<wp.length(me-other):
        out[w,s]=1

class Evidence:
    def __init__(self,n,device,side,d):
        self.n=n
        self.arc=d
        self.idx=np.arange(n)
        self.rival=self.idx,1-side
        self.order=self.idx[:,None],np.column_stack((side,1-side))
        self.keys=wp.zeros((n,2,2),dtype=int,device=device)
        self.flag=wp.zeros((n,2),dtype=int,device=device)
        self.count=np.zeros(n,int)
        self.world=torch.arange(n,device=str(device))
        self.away=torch.as_tensor(1-side,device=str(device))
        check(WAYPOINTS==6 and LOCAL_CANDS==64,"unexpected skill topology")
        for name,shape,dtype in (("prior",(7,),"f"),("rival_car",(7,),"f"),("clock",(),"i4"),("rot",(2,2),"i1"),("seen",(2,32,2),"f"),
                ("map",(2,32,3),"f"),("commits",(),"i2"),("side_step",(),"i1"),("phase",(),"i1"),
                ("scores",(64,),"f"),("maxscore",(),"f"),("slot",(),"i1"),
                ("plan_xy",(6,2),"f"),("request_skill",(),"i2"),("switch",(),"i1")):
            d[name]=np.zeros((n,41,*shape),dtype=dtype)
        d["slot"].fill(-1)
    def before(self,t,bot,cars):
        if t>40:return
        rr=self.rival
        self.arc["prior"][:,t]=np.column_stack((bot.exec_skill.numpy()[rr],bot.exec_phase.numpy()[rr],
                 bot.exec_meta.numpy()[rr][:,:2],bot.exec_stall.numpy()[rr][:,:3]))
        self.arc["rival_car"][:,t]=cars.numpy()[rr][:,:7]
    def record(self,t,arena,bot,cars,kin,chosen,switch):
        if t>40:return
        d=self.arc
        live=d["active"][:,t]
        rr=self.rival
        wp.launch(_camera_keys,(self.n,2),[arena.seeds,arena.ticks,self.keys],device=bot.dev)
        wp.launch(_avoidance,(self.n,2),[cars,kin,bot.exec_route,bot.exec_phase,self.flag],device=bot.dev)
        d["clock"][:,t]=arena.ticks.numpy()
        d["rot"][:,t]=self.keys.numpy()[self.order]
        d["seen"][:,t]=arena.detections.numpy()[self.order][:,:,:,:2]
        tracks=bot.track.numpy()[self.order]
        d["map"][:,t]=tracks[:,:,:,[0,1,4]]
        usage=bot.skill_usage.numpy()[rr].sum(-1)
        diff=usage-self.count
        check(np.isin(diff,[0,1]).all() and not diff[~live].any(),"commit counts")
        self.count=usage
        d["commits"][:,t]=usage
        d["side_step"][:,t]=self.flag.numpy()[rr]*live
        d["phase"][:,t]=bot.exec_phase.numpy()[rr]
        d["plan_xy"][:,t]=bot.exec_route.numpy()[rr]
        d["request_skill"][:,t]=chosen.numpy()[rr]
        d["switch"][:,t]=switch.numpy()[rr]
        mask=diff==1
        if not mask.any():return
        # Fetch the committed row only. A recommit may choose the same skill and a different anchor.
        w=self.world
        s=self.away
        ids=wp.to_torch(bot.exec_skill)[w,s].long().clamp(0,11)
        row=wp.to_torch(bot.cand_score).reshape(self.n,2,12,64)[w,s,ids]
        scores=row.cpu().numpy()
        top=scores.argmax(1)
        best=wp.to_torch(bot.best_score)[w,s,ids].cpu().numpy()
        accepted=wp.to_torch(bot.cand_route)[w,s,64*ids+row.argmax(1)].cpu().numpy().reshape(-1,6,2)
        check(np.array_equal(accepted[mask],d["plan_xy"][mask,t]),"anchor and committed route disagree")
        check(np.array_equal(best[mask],scores[mask].max(1)) and (best[mask]>-1.e7).all(),"bad top")
        d["scores"][mask,t]=scores[mask]
        d["maxscore"][mask,t]=best[mask]
        d["slot"][mask,t]=top[mask]
