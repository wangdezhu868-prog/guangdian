"""Independent checks of host timing arithmetic and free motion."""
import numpy as np
import pytest

from hardware_v3.electronics.delivery import MS,arrivals,history,opportunities
from strategy_v2.mini_delivery import schedule,simulate,wire


def test_gpu_match_recounts_from_archived_rows():
    from strategy_v2.mini_delivery import ROOT
    from strategy_v2.mini_dispatch_score import score,read,ARMS
    from strategy_v2.mini_dispatch_gpu import batches
    from strategy_v2.mini_latency import batches as earlier
    dest=ROOT/"results/mini_delivery/match"
    result=score(dest)
    assert result==read(dest/"score.json")
    assert result["starts"]==480 and result["boards"]==60 and result["invalid"]==0
    old={s for _,_,layout in earlier() for s,_,_ in layout}
    assert old.isdisjoint({s for _,_,layout in batches() for s,_,_ in layout})
    for k in set(ARMS)-{"repeat"}:
        for group in ("domains","roles"):
            sub=result[group].values()
            for metric in ("wins","draws","alerts","ever","by_cut","before_either_plan"):
                assert sum(s[k][metric] for s in sub)==result["totals"][k][metric]
    for ab,z in result["paired"].items():
        a,b=ab.split("_vs_")
        assert z["added"]-z["lost"]==result["totals"][a]["wins"]-result["totals"][b]["wins"]


@pytest.mark.parametrize("phase",range(0,40,5))
def test_event_grid(phase):
    times=[(150*i+5)*MS for i in range(8)]
    periodic=arrivals(times,offset=phase*MS)
    at_ready=arrivals(times,offset=phase*MS,on_ready=True)
    assert at_ready==times
    assert all(a>=t and a-t<40*MS and (a-phase*MS)%(40*MS)==0 for a,t in zip(periodic,times))
    assert len(set(t for t,_,_ in opportunities(0,1200*MS,times,offset=phase*MS,on_ready=True)))==sum(
        1 for _ in opportunities(0,1200*MS,times,offset=phase*MS,on_ready=True))
    assert np.all(schedule(5,phase,on_ready=True)==1)


def test_noncausal_and_missed_events():
    assert list(history([1,151*MS]))[29:32]==[0,0,1]
    with pytest.raises(ValueError):
        list(history([0,149*MS]))
    with pytest.raises(ValueError):
        arrivals([149*MS,151*MS])
    with pytest.raises(ValueError):
        list(opportunities(0,100,[4,3]))
    with pytest.raises(ValueError):
        schedule(130,offset_ms=20)
    np.testing.assert_array_equal(schedule(5,n=4),[8,2,4,6])
    np.testing.assert_array_equal(schedule(1,n=4,on_ready=True),[1,1,1,1])


def test_response_before_braking():
    # Only change the number of old substeps, not the initial condition.
    v=np.array([[400.,0.],[0.,-400.],[400.,0.]])
    after=np.zeros_like(v)
    p=simulate(v,v,after,np.array([0,8,30]))
    for j,lag in enumerate((0,8,30)):
        x=0.
        speed=400.
        for i in range(30):
            if i>=lag:
                speed-=.005*min(1800.,speed/.035)
            x+=.005*speed
        assert np.linalg.norm(p[j])==pytest.approx(x)
    assert np.linalg.norm(p[0])<np.linalg.norm(p[1])<60
    assert p[2,0]==pytest.approx(60.)
    np.testing.assert_array_equal(wire(np.array([[.4,.4],[-.5,0.]])),[[324,324],[-500,0]])

def test_resume_refuses_unverified_or_changed_results(tmp_path):
    import json
    from strategy_v2 import mini_dispatch_gpu as sim
    info={"test":1,"files":{}}
    (tmp_path/"protocol.json").write_text(json.dumps(dict(info,verified=480)))
    domain,seed,_=next(sim.batches())
    trial=tmp_path/f"{domain}_{seed}.csv"
    trial.write_text("experiment")
    with pytest.raises(ValueError,match="changed batch"):
        sim.resume(tmp_path,info)
    trial.with_suffix(".json").write_text(json.dumps({"sha256":sim.digest(trial)}))
    sim.resume(tmp_path,info)
    assert info["files"]=={trial.name:sim.digest(trial)}
    trial.write_text("different")
    with pytest.raises(ValueError,match="changed batch"):
        sim.resume(tmp_path,{"test":1,"files":{}})
    with pytest.raises(ValueError,match="protocol"):
        sim.resume(tmp_path,{"test":2,"files":{}})


def test_recount_g19():
    from strategy_v2.mini_delivery import analysis,ROOT
    import json
    path=ROOT/"results/mini_delivery/g19.json"
    if not (ROOT/"results/g19/test/fixed/ppo.npz").exists():
        pytest.skip("full G19 simulation archive kept locally")
    assert json.loads(path.read_text("utf8"))==analysis()


def test_physics_substeps_and_seats(monkeypatch):
    import sys
    import torch
    from types import SimpleNamespace
    from strategy_v2 import mini_dispatch_gpu as sim
    import strategy_v2
    # Run the same step closure with a recording backend on CPU. It must not
    # alter the opposing vehicle's command during a hold.
    n=2
    count=len(sim.ARMS)*n
    ids=torch.arange(count)
    seats=ids%2
    executed=torch.zeros((count,2,2))
    a=SimpleNamespace(n=count,_controls=0,_ended=False,max_control_steps=400,
                      active=torch.ones(count),_cmd_exec=executed,dev="cpu",
                      cmd=torch.zeros_like(executed),data=SimpleNamespace(qpos=None,qvel=None))
    for field in ("_cmd_prev","dr_params","dr_delay","health","_graph","flags","stall","stats","ticks",
                  "q0","_pin_streak","foul_counts","step_foul_penalty","live_score","_event_q","_colors","_values"):
        setattr(a,field,None)
    calls=[]
    def launch(func,*args,**kwargs):
        if func=="limit":
            executed.copy_(a.cmd)
        else:
            assert func=="referee" and len(calls)%30==0
    backend=SimpleNamespace(launch=launch,capture_launch=lambda graph:calls.append(executed.clone()),
                            to_torch=lambda x:x,synchronize_device=lambda dev:None)
    monkeypatch.setitem(sys.modules,"warp",backend)
    module=SimpleNamespace(SUBSTEPS=30,DT=.005,_limit_and_delay_cmd="limit",_referee_v2="referee")
    monkeypatch.setattr(strategy_v2,"arena_v2",module,raising=False)
    monkeypatch.setattr(sim,"check_resources",lambda:None)
    step=sim.delivery(a,ids,seats,sim.ARMS,n)
    for i in range(8):
        a.cmd[ids,seats]=float(i+1)
        a.cmd[ids,1-seats]=-float(i+1)
        step()
    data=torch.stack(calls)
    for j,arm in enumerate(sim.ARMS):
        delays=sim.offsets()[arm]
        for s in (0,1):
            for t in range(8):
                u=data[t*30:(t+1)*30,2*j+s]
                assert (u[:,1-s]==-t-1).all()
                assert (u[:delays[t],s]==t).all()
                assert (u[delays[t]:,s]==t+1).all()
