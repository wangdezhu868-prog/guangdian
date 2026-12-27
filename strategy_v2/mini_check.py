"""GPU boundary checks in a dedicated process; no need to change the baseline runner."""
import warp as wp
import torch
import json
from strategy_v2 import arena_v2 as arena
from strategy_v2 import mini_kernels as k
from strategy_v2.mini_geometry import ROOT,install,check_model

@wp.kernel(enable_backward=False)
def _vision(out:wp.array(dtype=int)):
    i=wp.tid()
    y=146.+float(i)*3.
    out[i]=int(k._blocked(wp.vec2(0.,y),wp.vec2(1000.,y),wp.vec2(500.,0.)))
    out[2+i]=int(k._fov(wp.vec2(0.,0.),wp.vec2(y,0.)))

def gap_mm(piece,centres):
    return torch.linalg.vector_norm((abs(centres-piece)-147.).clamp_min(0.),dim=-1)-33.5

def run():
    N=64
    dev=wp.get_device("cuda:0")
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(dev))):
        info=install()
        a=arena.ArenaV2(N,shared_localization=True)
        check_model(a.model)
        a.reset(list(range(19173920,19173920+N)))
        q=wp.to_torch(a.data.qpos);v=wp.to_torch(a.data.qvel)
        start=torch.tensor([.2,1.8,2.8,.2],device=q.device)
        assert torch.allclose(q[:,:4],start.expand(N,-1))
        pos=q[:,4:].reshape(N,32,3)[:,:,:2]
        assert ((pos-pos.new_tensor([1.5,1.])).abs()<=.26651).all()
        assert not wp.to_torch(a.health).any()
        q[:,:4]=q.new_tensor([.147,.147,2.853,1.853])
        cars=wp.to_torch(a.observe()[0])
        low=cars[:,0,:2].amin(0)
        high=cars[:,1,:2].amax(0)
        assert torch.equal(low,q.new_tensor([147.,147.]))
        assert torch.equal(high,q.new_tensor([2853.,1853.]))
        a.reset(list(range(19173920,19173920+N)))
        q=wp.to_torch(a.data.qpos);v=wp.to_torch(a.data.qvel)
        q[:4,:4]=q.new_tensor([[.3,1.,.608,1.],[.3,1.,.610,1.],[.3,1.,.595,1.],[.3,1.,.597,1.]])
        v[:2,0]=.4
        wp.to_torch(a._cmd_exec)[:4,0]=.55
        wp.to_torch(a._cmd_exec)[2:4,2]=-.55
        wp.launch(arena._referee_v2,N,[a.data.qpos,a.data.qvel,a._cmd_exec,a.flags,a.active,a.stall,a.stats,
                a.ticks,24000,a.q0,a.health,a._pin_streak,a.foul_counts,a.step_foul_penalty,a.live_score,
                a._event_q,a._colors,a._values],device=a.dev)
        ram=wp.to_torch(a.foul_counts)[:2,0,0].tolist()
        stall=wp.to_torch(a.stall)[2:4].tolist()
        assert ram==[1,0] and stall==[30,0]
        probe=wp.empty(4,dtype=int,device=dev)
        wp.launch(_vision,2,[probe],device=dev)
        vis=wp.to_torch(probe).tolist()
        assert vis==[1,0,0,1],vis
        gap=gap_mm(q.new_tensor([0.,0.]),q.new_tensor([[180.5,0.],[183.5,0.],[184.,0.]]))
        assert gap.tolist()==[0.,3.,3.5]
        a.reset(list(range(19173920,19173920+N)))
        for i in range(16):
            a.observe()
            wp.to_torch(a.cmd)[:,0]=-.55
            wp.to_torch(a.cmd)[:,2]=.55
            a.step()
        wall=wp.to_torch(a.data.qpos)[0,[0,2]]*1000
        assert abs(wall[0]-147)<1.5 and abs(wall[1]-2853)<1.5
        assert not wp.to_torch(a.health).any()
        return dict(geometry=info,worlds=N,ram_308_and_310=ram,stall_295_and_297=stall,clamp_min=low.tolist(),
             clamp_max=high.tolist(),vision=vis,gaps_mm=gap.tolist(),centres_at_wall_mm=wall.tolist(),
             initial_positions_mm=[200,1800,2800,200])
if __name__=="__main__":
    result=run()
    print(result)
    (ROOT/"results/watch/geometry.json").write_text(json.dumps(result,indent=2),"utf8")
