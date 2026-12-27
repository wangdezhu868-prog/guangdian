"""CPU-only G9 tests. No original controller, archive or hardware changes."""
import numpy as np
import pytest
from strategy_v2.g9_watch import install
from strategy_v2.g9_live import packet_bits,FourFace,choose
from strategy_v2.g9_inputs import plate_bits,STEPS,features
from strategy_v2.g9_data import OUT,FT,digest,read,load,build,T,physical_labels
from strategy_v2.g9_next import request
from strategy_v2.g9_check import run


def face(now,age=7,on=0):
    names=("front","left","rear","right")
    return {"valid":True,"faces":[dict(name=name,valid=True,quality=.90,pressed=i==on,
                   age_ms=age,sample_ns=now-int(1.e6*age)) for i,name in enumerate(names)]}


def test_age_failures_and_orientation():
    now=4_555_000_000
    frame=face(now)
    for n in range(4):
        assert packet_bits(frame,now,n).tolist()==[j==n for j in range(4)]
    for k,v in [("valid",False),("pressed",None),("quality",0.),("age_ms",181.),("age_ms",np.nan),
                ("sample_ns",now+1),("sample_ns",now-181_000_000)]:
        f=face(now)
        f["faces"][0][k]=v
        with pytest.raises(ValueError):
            packet_bits(f,now)
    with pytest.raises(ValueError):
        packet_bits(None,now)


def test_hysteresis_and_delay():
    pressure=np.zeros((1,7,4))
    pressure[0,:,0]=[.01,.06,.045,.032,.030,.01,.2]
    assert plate_bits(pressure)[0,:,0].tolist()==[False,False,True,True,True,False,False]
    assert not plate_bits(pressure,scale=.5).any()
    val=np.array([[.13,1.,1.],[.11,.2,.21],[.11,.23,.22],[.12,.12,.12]])
    allowed=np.ones_like(val,bool)
    assert choose(val,allowed,.12).tolist()==[2,4,3,0]
    allowed[1,-1]=False
    assert choose(val,allowed,.12)[1]==3


def test_normalization():
    frame=np.zeros((2,3,40))
    state=np.zeros((2,6))
    side=np.array([0,1])
    vel=np.zeros((2,4,2))
    vel[0,:,0]=-.3
    vel[1,:,0]=.3
    pads=np.zeros((2,4,4),bool)
    pads[0,:,2]=True
    pads[1,:,0]=True
    x,_,_=features(frame,state,side,vel,pads)
    np.testing.assert_array_equal(x[0],x[1])
    with pytest.raises(ValueError):
        features(frame,state,side,vel,pads[:,:3])


def test_same_disc_labels():
    colors=np.ones((2,32),int)
    colors[1]=2
    c=np.zeros((5,2,T,2,32),bool)
    q=np.zeros((5,2,T,100))
    for i in (0,1):
        c[:,i,FT,i,0]=True
        c[:,i,FT-4,i,0]=True
        q[:,i,FT,4]=1.
        q[:,i,FT-4,4]=1.07 if i==0 else .93
    raw=dict(colors=colors,qpos=q,contact=c)
    labels,delta=physical_labels(raw,np.arange(2))
    assert labels[:,:,0,:].all()
    np.testing.assert_allclose(delta[:,:,0],70.,atol=.001)
    c[:,:,FT-4,:,0]=False
    c[:,:,FT-4,:,1]=True
    labels,_=physical_labels(raw,np.arange(2))
    assert labels[:,:,0,1].all() and not labels[:,:,0,2:].any()


@pytest.fixture(scope="module")
def data():
    return load("test")


def test_future_and_forbidden_information(data):
    d=data
    bits=plate_bits(d["measured"])
    for j in (0,1):
        i=FT+4*j
        x,m,s=build(d,bits,j)
        alt={k:v.copy() for k,v in d.items()}
        for fld in ("win","risk","pending","labels","dx","physical","skills","rival_cmd","bysource"):
            alt[fld].fill(0)
        alt["cmd"][:,i:]=3.
        alt["measured"][:,i:]=100.
        alt["frames"][:,j+3:]=500.
        alt["state"][:,j+1:]=400.
        after=plate_bits(alt["measured"])
        for a,b in zip((x,m,s),build(alt,after,j)):
            np.testing.assert_array_equal(a,b)


def test_archives_and_offline_equivalence(data):
    d=data
    run()
    for file,manifest in (("g9_cpu.zip","package.json"),("review.html","webtest.json")):
        assert digest(OUT/file)==read(OUT/manifest)["sha256"]
    report=read(OUT/"report.json")
    active=read(OUT/"active.json")
    assert active["source"]==digest(OUT/"report.json")
    assert sum(active["total"][k] for k in ("disc_frames","retained_disc_frames_after_end"))==report["physical"]["disc_contacts"]
    checks=read(OUT/"warning_report.json")
    assert checks["report"]==digest(OUT/"report.json")
    assert read(OUT/"webtest.json")["counts"]["alarm"]==checks["fused"]["28"]["same_but_slow"]["tp"]
    assert report["scores"]["fused"]["n"]==d["keep"].sum()
    with np.load(OUT/"predictions.npz") as p:
        assert digest(OUT/"predictions.npz")==report["predictions"]
        model=FourFace()
        for n in range(0,len(d["keep"]),21):
            choice=0
            for j,t in enumerate(STEPS[:6]):
                k=FT+j*4
                if not p["alive_"+str(t)][n]:
                    continue
                r=model.estimate(t,d["frames"][n,j:j+3],d["state"][n,min(j,1)],int(d["side"][n]),
                    d["cmd"][n,k-4:k],p["bits"][n,k-3:k+1])
                offset=p["alive_"+str(t)][:n].sum()
                np.testing.assert_allclose(list(r["estimates"].values()),p["pred_"+str(t)][offset],rtol=0.,atol=2.e-6)
                if j<2 and not choice:
                    choice=dict(ppo=0,race=2,late=3,follow=4)[r["advice"]]
            assert choice==p["action"][n]


def test_frozen_request_and_no_future_overlap(data):
    d=data
    pads=plate_bits(d["measured"])[:,FT]
    args=(d["frames"][:,:3],d["state"][:,0])
    ok,raw,_=request(*args,pads,d["keep"])
    assert np.array_equal(ok,raw&~pads.any(1)&d["keep"])
    assert not request(*args,np.ones_like(pads),d["keep"])[0].any()
    assert not request(*args,pads,np.zeros(len(pads),bool))[0].any()
    info=read(OUT/"next.json")
    starts={s+i for c in info["batch"] for s in (c["standard"],c["random"]) for i in range(c["layouts"])}
    assert len(starts)==info["n_layouts"] and starts.isdisjoint(d["board"])


@pytest.mark.parametrize("team",["red","white"])
def test_shadow_unchanged(team):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    model=str(OUT.parent/"ppo_generalist"/"policy_best.onnx")
    policy=PhaseLivePolicy(team,regular_model=model,golden_model=model)
    packet=dict(units="mm",frame="field",pieces=[dict(team=team,x=1050.,y=880.,value=3)])
    def trace(observer=None,fail=()):
        policy.reset(golden=True)
        output=[]
        for i in range(42):
            at=3_000_000_000+150_000_000*i
            if observer is None:
                c=policy.command(packet,own_xy=(1500.,900.),elapsed_s=.15*i)
            else:
                touch=face(at,age=181 if i in fail else 7,on=i%4)
                c=observer.command(packet,own_xy=(1500.,900.),elapsed_s=.15*i,touch=touch,now_ns=at)
            output.append(tuple(c[k] for k in ("action","skill","vx_m_s","vy_m_s")))
        return output
    original=trace()
    w=install(policy)
    with pytest.raises(ValueError):
        install(policy)
    assert policy.regular.action_filter is None
    assert trace(w)==original
    assert tuple(w.readings)==STEPS[:6] and w.error is None
    assert w.pads[20].tolist()==[False,False,False,True]
    assert trace(w,fail={20})==original
    assert 20 not in w.readings and 24 not in w.readings and 28 in w.readings
    assert trace(w,fail=range(42))==original and not w.readings and w.error


def test_external_reader_wire_contract():
    from hardware_v3.touch_io.reader import Reader
    from hardware_v3.touch_io.dryrun import synthetic,sequence
    from hardware_v3.touch_io.calibrate import certify,fit
    from hardware_v3.touch_io.capture import feed
    with pytest.raises(ValueError):
        packet_bits(Reader().snapshot(8),8)
    profile=certify(fit(synthetic("fit")),[synthetic("latency",i,delay=i+4) for i in range(8)])
    reader=Reader(profile,source="synthetic")
    log=synthetic(motion=sequence)
    seen=set()
    for event in log["events"]:
        snap=feed(reader,event)
        if snap is None or not snap["valid"]:
            continue
        values=packet_bits(snap,event["ns"])
        assert values.tolist()==snap["pressed"]
        seen.update(np.flatnonzero(values))
    assert seen=={0,1,2,3}


def test_next_decode_rejects_prefix_drift():
    from strategy_v2.g9_blind import decode,recipe
    from strategy_v2.g9_design import SEEDS
    cfg,_=recipe()
    assert len(cfg["order"])==20
    # Shape check only, not a new evaluation: duplicate the PPO prefix three times.
    with np.load(OUT/"test_main.npz") as f:
        z={k:f[k] for k in ("board","dr")}
        for key in ("health","score","winner","gold_time","valid","prefix","foul_counts"):
            z[key]=np.repeat(f[key][:1],3,axis=0)
        for key in ("active","local","qpos","contact","tracks","pressure","cmd","override"):
            z[key]=np.repeat(f[key][:1,:,:FT+1],3,axis=0)
        z["state"]=np.repeat(f["state"][:1,:,0],3,axis=0)
        z["override"][2,:,FT]=z["active"][2,:,FT]&(z["state"][2,:,:3].min(1)<1.e4)
    d=decode(z,"test_main",SEEDS["test_main"])
    assert (d["win"]==d["win"][:,:1]).all() and d["ask"].any()
    z["pressure"][2,0,3,0,1,0]+=1.
    with pytest.raises(ValueError,match="Changed at fork"):
        decode(z,"test_main",SEEDS["test_main"])
