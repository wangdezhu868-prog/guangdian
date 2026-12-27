"""G10 CPU tests: prefix invariance, simulated sensor delay, fallback and frozen controllers."""
import numpy as np
import pytest
from strategy_v2.g10_inputs import TIMES,BENCH,pads,BINARY,encode
from strategy_v2.g10_watch import Hybrid,Clock,field_pads,install
from strategy_v2.g10_data import OUT,ROOT,N,load,read,digest,audit,features,values,plate_bits,SLOTS
from strategy_v2.g10_live import predict,read_model
from strategy_v2.g10_window import windows
from strategy_v2.g10_check import run


def frame(ns,on=0,age=7):
    names=("front","left","rear","right")
    return dict(valid=True,faces=[dict(name=name,pressed=j==on,age_ms=age,quality=.8,valid=True,
                         sample_ns=ns-int(age*1.e6)) for j,name in enumerate(names)])


def test_heading_and_age():
    t=4_000_000_000
    for heading in range(4):
        for side in range(4):
            q=field_pads(frame(t,side),t,heading)
            assert q.sum()==1 and q[(heading-side)%4]
    c=Clock(0)
    assert c.read(frame(t,1),t) is None
    now=t+150_000_000
    assert c.read(frame(now,2),now).tolist()==[False,False,False,True]
    with pytest.raises(ValueError):
        c.read(frame(now,2),now)
    with pytest.raises(ValueError):
        c.read(frame(now,age=181),now)


def test_pose_and_face_mirror():
    s=np.arange(2)
    x=np.zeros((2,40))
    x[:,0]=1400.
    tr=np.zeros((2,32,6))
    tr[:,0]=[[1219.5,1000.,0.,1.,.15,.8],[1780.5,1000.,1.,1.,.15,.8]]
    q=encode(20,x,x,tr,s,[[-1.,.1],[1.,.1]])
    np.testing.assert_allclose(q[0],q[1])
    assert q[0,45]==0. and q[1,49]==400.
    bits=np.array([[[0,1,1,0]],[[1,1,0,0]]])
    p=pads(bits,s)
    np.testing.assert_array_equal(p[0],p[1])
    with pytest.raises(ValueError):
        pads(np.full_like(bits,-1),s)


def test_no_hidden_inputs_or_future():
    z,_=audit("train_main")
    side=np.arange(N)%2
    x,f=features(z,side)
    for key in ("contact","qpos","colors","winner","score","gold_time","state","skills","health"):
        z[key].fill(0)
    z["local"][:,:,9:]=0.
    z["tracks"][:,:,9:]=0.
    z["cmd"][:,:,:,1]=0.
    z["cmd"][:,:,8:,0]=0.
    z["pressure"][:,:,8:]=0.
    x2,f2=features(z,side)
    np.testing.assert_array_equal(x[:,:8],x2[:,:8])
    h1,h2=[plate_bits(y)[:,1:9] for y in (f,f2)]
    np.testing.assert_array_equal(h1,h2)
    model=read_model(OUT/"vision.npz")
    np.testing.assert_allclose(predict(x[:8],model)[:,:8],predict(x2[:8],model)[:,:8])
    np.testing.assert_allclose(windows(x[:8])[:,:4],windows(x2[:8])[:,:4])


@pytest.fixture(scope="module")
def holdout():
    return load("test")


def test_continuous_is_stricter(holdout):
    a=holdout["binary"][:,7:]
    assert not (a[:,:,4]&~a[:,:,1]).any()
    assert not (a[:,:,5]&~a[:,:,3]).any()
    assert not (a[:,:,1]&a[:,:,2]).any()
    assert not ((a[:,:,1]|a[:,:,2])&~a[:,:,0]).any()
    assert (a[:,:,1]&~a[:,:,4]).any()


def test_batch_stream_equivalence(holdout):
    d=holdout
    b=plate_bits(d["force"])[:,SLOTS]
    hybrid=Hybrid()
    with np.load(OUT/"observations.npz") as p:
        for n in range(0,len(b),51):
            hybrid.reset()
            for i,t in enumerate(TIMES):
                if not d["active"][n,i]:
                    break
                out=hybrid.step(t,d["x"][n,i],int(d["side"][n]),b[n,i])
                if t not in BENCH:
                    continue
                j=BENCH.index(t)
                actual=[out["estimates"][k] for k in BINARY[:6]]
                np.testing.assert_allclose(actual,p["window_fused"][n,j],atol=2.e-6)
                np.testing.assert_allclose(list(out["rival_new_contact_600ms"].values()),p["fused"][n,j,7:12],atol=2.e-6)


def test_package_and_frozen():
    run()
    assert digest(OUT/"g10_cpu.zip")==read(OUT/"package.json")["sha256"]
    assert digest(OUT/"report.json")==read(OUT/"more.json")["related"]
    assert digest(OUT/"observations.npz")==read(OUT/"report.json")["obs"]
    assert read(OUT/"report.json")["source"]["test"]==read(OUT.parent/"g9"/"report.json")["hashes"]


def test_history_faults(holdout):
    h=Hybrid()
    with pytest.raises(ValueError):
        h.step(15,holdout["x"][0,0],0,None)
    for i,t in enumerate(TIMES[:13]):
        r=h.step(t,holdout["x"][0,i],0,None if t==20 else [False]*4)
        if t in (20,24):
            assert r["contact_mode"]=="vision" and r["mode"]=="vision"
        if t==25:
            assert r["contact_mode"]=="fused" and r["mode"]=="vision"


def test_real_reader_synthetic_packets():
    from hardware_v3.touch_io.reader import Reader
    from hardware_v3.touch_io.dryrun import synthetic,sequence
    from hardware_v3.touch_io.calibrate import certify,fit
    from hardware_v3.touch_io.capture import feed
    profile=certify(fit(synthetic("fit")),[synthetic("latency",i,delay=i+4) for i in range(8)])
    reader=Reader(profile,source="synthetic")
    log=synthetic(motion=sequence)
    hit=set()
    for event in log["events"]:
        state=feed(reader,event)
        if state is None or not state["valid"]:
            continue
        f,l,b,r=state["pressed"]
        bits=field_pads(state,event["ns"],0)
        assert bits.tolist()==[f,r,b,l]
        hit.update(np.flatnonzero(bits))
    assert hit=={0,1,2,3}


def test_first_new_rival_contact_and_continuous_physics(holdout):
    # Reconstruct targets directly from disk IDs without the vectorized label code.
    d=holdout
    verified=0
    for j,name in enumerate(("test_main","test_dr")):
        with np.load(OUT.parent/"g9"/(name+".npz")) as f:
            alive=f["active"][0]
            contact=f["contact"][0]
            disk=f["qpos"][0,:,:,4:].reshape(N,-1,32,3)
            colors=f["colors"]
        for row in range(N):
            index=j*N+row
            side=row%2
            for t in BENCH:
                slot=t-12
                if not alive[row,slot]:
                    continue
                own=colors[row]==side+1
                ids=np.flatnonzero(own&contact[row,slot-4:slot+1,side].all(0))
                moves=[(disk[row,slot,i,0]-disk[row,slot-4,i,0])*1000.*(2*side-1) for i in ids]
                assert bool(d["binary"][index,TIMES.index(t),4])==any(v>=60. for v in moves)
                previous=set(np.flatnonzero(contact[row,slot,1-side]))
                outcome=0
                for step in range(slot+1,slot+5):
                    if not alive[row,step]:
                        outcome=4
                        break
                    ids=set(np.flatnonzero(contact[row,step,1-side]&~own))-previous
                    if ids:
                        outcome=sum({1 if disk[row,step,i,1]<1. else 2 for i in ids})
                        break
                assert outcome==d["event"][index,TIMES.index(t)]
                verified+=1
    assert verified==read(OUT/"more.json")["lane"]["all"]["event"]["lane"]["all"]["n"]


@pytest.mark.parametrize("team",["red","white"])
def test_read_only_controller(team):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    path=str(OUT.parent/"ppo_generalist"/"policy_best.onnx")
    policy=PhaseLivePolicy(team,regular_model=path,golden_model=path)
    observation=dict(units="mm",frame="field",pieces=[dict(team=team,x=1050.,y=860.,value=3)])
    def trace(w=None,missing=()):
        policy.reset(golden=True)
        cmds=[]
        for i in range(44):
            now=5_000_000_000+150_000_000*i
            kw=dict(own_xy=(1450.,960.),elapsed_s=i*.15)
            r=(w.command(observation,touch=None if i in missing else frame(now,i%4),now_ns=now,**kw)
                if w else policy.command(observation,**kw))
            cmds.append(tuple(r[k] for k in ("action","skill","vx_m_s","vy_m_s")))
        return cmds
    baseline=trace()
    w=install(policy,with_lane=True)
    with pytest.raises(ValueError):
        install(policy)
    assert trace(w)==baseline and w.error is None
    assert len(w.readings)==21 and w.readings[20]["contact_mode"]=="fused"
    assert trace(w,range(44))==baseline and w.readings[28]["contact_mode"]=="vision"
    assert trace(w,{20})==baseline and w.readings[28]["contact_mode"]=="fused"
    assert w.readings[28]["mode"]=="vision" and w.last is None
