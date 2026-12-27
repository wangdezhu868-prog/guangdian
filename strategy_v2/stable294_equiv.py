"""Physical equivalence and replay audit on a third suite of 480 worlds, no action selection."""
import sys,json
import numpy as np
from strategy_v2.stable294 import ROOT,OUT,sha
def run():
    import warp as wp,torch
    from strategy_v2.g12_gpu import G12
    from strategy_v2.arena_v2 import _limit_and_delay_cmd
    from strategy_v2.mini_geometry import install
    from strategy_v2.stable294_sparse import activate
    install()
    g=G12(480,shared_localization=True)
    a=g.arena;d=a.data
    def snapshot():
        h={}
        for k in ("qpos","qvel","qacc","qfrc_constraint","qfrc_applied","qfrc_smooth","qacc_smooth","nefc"):
            h[k]=getattr(d,k).numpy().copy()
        return h
    def state():
        s=snapshot()
        n=int(d.nacon.numpy()[0])
        w=d.contact.worldid.numpy()[:n]
        ij=d.contact.geom.numpy()[:n]
        point=d.contact.pos.numpy()[:n]
        dist=d.contact.dist.numpy()[:n]
        order=np.lexsort((dist,point[:,2],point[:,1],point[:,0],ij[:,1],ij[:,0],w))
        addr=d.contact.efc_address.numpy()[:n,:4]
        valid=addr[:,0]>=0
        assert (addr[valid]>=0).all() and (addr[valid]<d.njmax).all()
        active=np.nonzero(valid)[0]
        r=addr[active];world=w[active,None]
        assert (d.efc.id.numpy()[world,r]==active[:,None]).all()
        assert (d.efc.J_rownnz.numpy()[world,r]<=6).all()
        force=d.efc.force.numpy()[world,r]
        assert np.isfinite(force).all()
        # Use independent float64 assembly of J^T f. Compare per-dof to MJWarp's result.
        out=np.zeros_like(s["qfrc_constraint"],dtype=np.float64)
        rows=np.arange(d.njmax)[None,:]<s["nefc"][:,None]
        assert rows.sum()==len(active)*4
        wi,ri=np.nonzero(rows)
        cnt=d.efc.J_rownnz.numpy()[wi,ri]
        start=d.efc.J_rowadr.numpy()[wi,ri]
        ji,jj=np.nonzero(np.arange(6)[None,:]<cnt[:,None])
        adr=start[ji]+jj
        col=d.efc.J_colind.numpy()[wi[ji],0,adr]
        val=d.efc.J.numpy()[wi[ji],0,adr].astype("d")
        f=d.efc.force.numpy()[wi[ji],ri[ji]]
        np.add.at(out,(wi[ji],col),val*f)
        s["reference"]=float(abs(out-s["qfrc_constraint"]).max())
        s["contacts"]=np.column_stack((w,ij,point,dist))[order]
        assert np.isfinite(out).all()
        chosen=order[valid[order]]; remap=addr[chosen]; world=w[chosen,None]
        idx=d.efc.J_rowadr.numpy()[world,remap]
        cnt=d.efc.J_rownnz.numpy()[world,remap]
        i,j,k=np.nonzero(np.arange(6)[None,None,:]<cnt[:,:,None])
        pos_idx=idx[i,j]+k; ww=w[chosen][i]
        s["Jcol"]=d.efc.J_colind.numpy()[ww,0,pos_idx]
        s["Jac"]=d.efc.J.numpy()[ww,0,pos_idx]
        s["width"]=cnt
        s["n"]=len(active)
        return s
    def compare(x,y):
        e={k:float(abs(y[k]-x[k]).max()) for k in ("qvel","qpos","qacc","qfrc_constraint","qfrc_applied","qacc_smooth","qfrc_smooth")}
        e["jac_equal"]=all(np.array_equal(x[k],y[k]) for k in ("Jcol","Jac","width"))
        e["count"]=x["n"];e["reference"]=y["reference"]
        e["baseline_reference"]=x["reference"]
        e["contacts_equal"]=bool(np.array_equal(x["contacts"],y["contacts"]))
        e["counts_equal"]=bool(np.array_equal(x["nefc"],y["nefc"]))
        return e
    with torch.no_grad(),torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.prepare(34600000,True)
        g.start_tick=-1;g.states={};g.extra={}
        def limit():
            wp.launch(_limit_and_delay_cmd,(a.n,2),[a.cmd,a._cmd_prev,a._cmd_exec,a.active,a.dr_params,a.dr_delay,a.health],device=a.dev)
        old=a.step
        rows=[]
        # Keep only inputs to a single substep. No restore of the output from that substep.
        fields=[d.qpos,d.qvel,d.qacc,d.qacc_warmstart,d.time,d.overflow,a._cmd_exec,a._stop,a._ref,a.flags,
                a.ticks,a.event_time,a._event_q,a._event_v,a.peaks]
        def save():return [wp.clone(x) for x in fields]
        def load(z):
            for v,u in zip(fields,z):wp.copy(v,u)
        def sample(graph,inp):
            load(inp)
            wp.capture_launch(graph)
            return state()
        for t in range(49):
            if t not in (10,18,20,24,30,36,42,48):
                g.tick(t)
                continue
            prev=wp.clone(a._cmd_prev)
            a.step=limit
            g.tick(t)
            a.step=old
            z=save()
            b=sample(a._graph,z)
            c=sample(a._graph,z)
            rows.append((t,z,b,compare(b,c)))
            load(z)
            # Restore command history before the scheduled tick recalculates delay.
            wp.copy(a._cmd_prev,prev)
            old()
        activate(11)
        from mujoco_warp._src import constraint
        from functools import lru_cache
        original=constraint._efc_contact_jac_sparse
        constraint._efc_contact_jac_sparse=lru_cache(None)(original.__wrapped__)
        assert constraint._CONTACT_JAC_LANES==1
        a.sim.opt.deterministic=2
        with wp.ScopedCapture(device=a.dev) as cap:a._physics()
        ans=[]
        for t,z,b,natural in rows:
            f=sample(cap.graph,z);again=sample(cap.graph,z)
            eq=compare(f,again);shift=compare(b,f)
            assert all(eq[k]==0. for k in ("qpos","qvel","qacc","qfrc_constraint"))
            assert shift["jac_equal"]
            assert shift["contacts_equal"] and shift["counts_equal"]
            assert shift["qfrc_applied"]==0. and shift["qfrc_smooth"]==0.
            ans.append(dict(t=t,stock_repeat=natural,stable_repeat=eq,change=shift))
    path=OUT/"physics.json"
    res=dict(code=sha(__file__),seed=34600000,dt=.005,worlds=480,rows=ans)
    print("summary",[(k,max(u["change"][k] for u in ans)) for k in ans[0]["change"]],flush=True)
    path.write_text(json.dumps(res,indent=2,allow_nan=False),"utf8")
if __name__=="__main__":run()
