"""Measure the earliest difference within one control interval. All coordinates in SI."""
import json,sys
from time import perf_counter
import numpy as np
from strategy_v2.stable294 import OUT,sha
def run(flags,masks):
    import torch,warp as wp
    from strategy_v2.g12_gpu import G12
    from strategy_v2.arena_v2 import _limit_and_delay_cmd,SUBSTEPS
    from strategy_v2.mini_geometry import install as mini
    from strategy_v2.g12_plan import DR
    import strategy_v2.g9_gpu as backend
    backend.DR=DR
    mini()
    from strategy_v2.stable294_sparse import activate
    activate(flags)
    g=G12(480,shared_localization=True)
    a=g.arena;d=a.data
    print("sparse",a.sim.is_sparse,"opt",a.sim.opt.solver,"substeps",SUBSTEPS)
    with torch.no_grad(),torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.prepare(30710000,True)
        g.start_tick=-1;g.states={};g.extra={}
        for t in range(24):g.tick(t)
        g.start_tick=24;g.prior=g.truth();g.fork_x=None
        def limit():
            wp.launch(_limit_and_delay_cmd,(a.n,2),[a.cmd,a._cmd_prev,a._cmd_exec,a.active,a.dr_params,a.dr_delay,a.health],device=a.dev)
        a.step=limit;g.tick(24)
        snap=g.checkpoint()
        def extract():
            e={k:getattr(d,k).numpy().copy() for k in ("qpos","qvel","qacc","qfrc_smooth","qacc_smooth","qfrc_constraint","qfrc_applied","nefc","solver_niter") if hasattr(d,k)}
            c=d.nefc.numpy().reshape(-1)
            mask=np.arange(c.max())[None,:]<c[:,None]
            for k in ("force","aref","D","state","J_rownnz"):
                v=getattr(d.efc,k).numpy()
                e[k]=np.where(mask,v[:,:mask.shape[1]],0)
            e["xy"]=np.concatenate((e["qpos"][:,:4],e["qpos"][:,4:].reshape(480,32,3)[:,:,:2].reshape(480,64)),1)
            n=int(d.nacon.numpy().reshape(-1)[0])
            geo=d.contact.geom.numpy()[:n];world=d.contact.worldid.numpy()[:n]
            table=np.full((480,192),-1)
            order=np.argsort(world,kind="stable")
            w=world[order].astype(int);s=np.r_[0,np.cumsum(np.bincount(w,minlength=480))[:-1]]
            table[w,np.arange(len(w))-s[w]]=geo[order,0]*100+geo[order,1]
            e["order"]=table;e["pairs"]=np.sort(table,1)
            return e
        for code in masks:
            g.restore(24,snap)
            a.sim.opt.deterministic=code
            with wp.ScopedCapture(device=a.dev) as cap:a._physics()
            def collect():
                g.restore(24,snap)
                rec=[]
                for i in range(SUBSTEPS):
                    wp.capture_launch(cap.graph)
                    if i in (0,1,2,3,9,29):rec.append(extract())
                return rec
            p=collect();z=collect()
            summary=[]
            for x,y in zip(p,z):
                counts={}
                for k,v in x.items():
                    if v.shape!=y[k].shape:counts[k]=-1;continue
                    counts[k]=int((v!=y[k]).reshape(480,-1).any(1).sum())
                counts["dx_max_mm"]=float(abs(x["xy"]-y["xy"]).max()*1000)
                summary.append(counts)
            print("mode",code,summary[0],summary[-1],flush=True)
            path=OUT/"micro";path.mkdir(exist_ok=True)
            (path/(str(flags)+"_"+str(code)+".json")).write_text(json.dumps(dict(src=sha(__file__),flags=flags,mask=code,ticks=[1,2,3,4,10,30],summary=summary),indent=2),"utf8")
if __name__=="__main__":run(int(sys.argv[1]),list(map(int,sys.argv[2:])))
