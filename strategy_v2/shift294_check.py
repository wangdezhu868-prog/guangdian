"""Independent CPU checks. No CUDA, no training and no writes."""
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np

from strategy_v2 import shift294_trial as t
from strategy_v2 import shift294_eval as e


def legacy(tag):
    # Existing terminal fork data are only for feature parity, not for early-action fitting.
    path = t.ROOT/"results/stable294"/tag
    bot = t.Whole()
    with np.load(path/"data.npz",allow_pickle=False) as f, np.load(path/"choices.npz",allow_pickle=False) as ref:
        side = f["side"]
        r = np.arange(len(side))
        a = bot.begin(f["tape"],f["first_stage"],f["first_fresh"])
        np.testing.assert_array_equal(a,f["first_act"])
        b = bot.next(f["mid_x"][:,0],f["mid_tracks"][:,0],side,f["mid_stage"][:,0],
                     a,np.zeros_like(a),f["mid_ready"][:,0],False)
        c = bot.next(f["x"][r,b*3],f["tracks"][r,b*3],side,f["stage"][r,b*3],
                     a,b,f["ready"][r,b*3],True)
        np.testing.assert_array_equal(b*3+c,ref["whole"])
    print("whole parity",tag,len(r),"nonzero",*[np.count_nonzero(q) for q in (a,b,c)],flush=True)


def fixture():
    d = t.layout("fixed")
    n = len(d["side"])
    def zero(*suffix,dtype=np.float32):
        return np.zeros((n,4,*suffix),dtype)
    correct = np.column_stack((np.broadcast_to(np.arange(3),(n,3)),d["repeat"]))
    d.update(y=zero(t.STEPS,len(t.FIELDS)),risk=zero(3,dtype=int),x=zero(3,11,58),
        fresh=zero(6,dtype=bool),health=zero(dtype=int),overflow=zero(dtype=int),
        plan=zero(3,16),proposed=zero(3,3,dtype=int),
        action=zero(6,dtype=int),regular=zero(dtype=int)-1,actual=correct,valid=np.ones((n,4),bool),
        stats=zero(3)+1,score=zero(2),speed=zero(),settled=zero(100),fouls=zero(2,3,dtype=int),
        at_stop=zero(2),points=zero()+.5,state=zero(16),opponent=zero(16),raw_match=np.ones(n,bool),
        peaks=np.zeros((4,3),int),color=np.ones((n,32),int),value=np.ones((n,32),int))
    m = int((d["role"]<8).sum())
    g = dict(health=np.zeros(m,int),board=d["board"][:m]+800000,
        valid=np.ones(m,bool),winner=d["side"][:m].copy(),foul_counts=np.ones((m,2,3),int))
    return d,g


def synthetic():
    d,g = fixture()
    proof = e.inspect("fixed",d)
    assert proof["replay_by_policy"]==[192]*3
    assert proof["same_policy_pairs"]==576*3
    def reject(key,index,value):
        old = d[key][index].copy()
        d[key][index] = value
        try:
            e.inspect("fixed",d)
        except ValueError:
            pass
        else:
            raise ValueError("accepted corrupted "+key)
        finally:
            d[key][index] = old
    reject("raw_match",1,False)
    reject("y",(5,3,20,4),1)
    reject("action",(0,3,3),1)
    reject("score",(2,0,0),4)
    reject("peaks",(0,1),768)
    reject("y",(30,0,201,19),1)
    z = e.outcomes(d,g)
    q = e.table([z])
    assert q["arms"]["whole"]["win"]==q["arms"]["whole"]["alerts"]==384
    assert e.table([z],False,True)["arms"]["whole"]["tie"]==192
    assert e.table([z],True,True)["arms"]["whole"]["alerts"]==0
    assert e.table([z],pair=2)["contrast"]["anticipate"]["ci975"]==[0.,0.]
    e.render(dict(primary=q,fixed=q,noise=q,selfplay=q,regulation=q,proof={"fixed":dict(proof,gold_invalid=0)},
                  promote={"anticipate":False}))
    # Invalid golden game removes only the arms actually needing it.
    d["regular"][0,1] = d["side"][0]
    g["valid"][0] = 0
    g["health"][0] = 4
    z = e.outcomes(d,g)
    np.testing.assert_array_equal(z["valid"][0],[False,True,False,False])
    assert e.table([z])["n"]==383
    assert not z["alert"][0,1] and z["alert"][0,0]
    print("shift294 synthetic checks passed",flush=True)


def learned():
    # Re-evaluate held early294 local features only after both models are available.
    path = t.ROOT/"results/early294"
    with np.load(path/"data.npz",allow_pickle=False) as f, np.load(path/"predictions.npz",allow_pickle=False) as g:
        i = np.flatnonzero(g["test"])
        x,p = f["x"][i],f["plan"][i]
        a = np.concatenate([t.decide(x[k:k+576],p[k:k+576]) for k in range(0,len(x),576)])
        np.testing.assert_array_equal(a[:,1],g["action"][i])
        print("reproduced held decisions",len(i),"tree and net counts",
              *[np.bincount(y,minlength=5).tolist() for y in a[:,1:].T],flush=True)


def cpu_control():
    """Exercise the real control and response transitions with CPU Torch and local fake tensors."""
    import torch
    import warp as wp
    torch.set_num_threads(1)
    Shift = t.inspector()
    n = 24
    m = 2*n
    z = torch.zeros
    g = object.__new__(Shift)
    g.device = "cpu"
    g.n,g.idx,g.side = n,torch.arange(n),torch.arange(n)%2
    g.player,g.teams = 2*g.idx+g.side,torch.arange(m)%2
    g.code = torch.full((m,),4,dtype=torch.int32)
    g.pick = torch.full_like(g.code,-1)
    g.force = None
    g.records = ()
    g.assign = lambda:None
    g.start(1)
    g.hist,g.ctx,g.future,g.now = z(n,8,32),z(m,128),z(m,6,3,6),z(m,6)
    g.h,g.state,g.prev_cmd = z(1,m,12),z(m,16),z(m,2)
    g.arena = SimpleNamespace(data=SimpleNamespace(qpos=z(n,100),qvel=z(n,100)))
    g.belief = SimpleNamespace(tracks=z(n,2,32,9))
    g.nets,g.ready,g.samples,g.sequence = [],[],[],[]
    g.policy = np.tile([0,1,1,2,2,0],4)
    g.hits = []
    car,kin,sums = z(m,7),z(m,8),z(m,4)
    car[:,0:2] = torch.tensor([1500.,1000.])
    kin[:,1] = 1000.
    sign = (1.-2*g.teams)
    opt = np.tile(np.column_stack((np.zeros(6,int),np.array([0,1,2,1,1,0]),np.array([0,2,1,3,4,0]))),(4,1))
    with patch.object(wp,"to_torch",side_effect=lambda v:v),patch.object(t,"decide",return_value=opt):
        for tick in range(800):
            g.hist[:,-1,6] = 1.
            g.hist[:,-1,20] = tick/800.
            dt = min((tick-q for q in t.TICKS if tick>=q),default=0)
            kin[:,0] = 1500.+sign*(-400 if dt<5 else 100)
            kin[:,2] = sign*380
            mode,wing = g.control(tick,car,kin,sums)
            if tick in t.TICKS:
                np.testing.assert_array_equal(g.sequence[-1],np.tile([0,1,2,3,4,0],4))
                assert g.release.sum()==16
            if tick-5 in t.TICKS:
                assert g.state[g.player[3],0]==6 and g.state[g.player[4],0]==4
                assert mode[g.player[4]]==8
            if tick-t.H in t.TICKS:
                assert g.fork is None
    assert len(g.sequence)==6 and len(g.samples)==3
    assert not torch.cuda.is_initialized()
    print("CPU Torch 800 control ticks and three recall/cross transitions passed")


if __name__=="__main__":
    if "control" in sys.argv:
        cpu_control()
    elif "learned" in sys.argv:
        learned()
    else:
        synthetic()
        for tag in t.SETS:
            legacy(tag)
