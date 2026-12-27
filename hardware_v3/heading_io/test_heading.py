"""CPU-only. IMU I/O uses a strict memory bus and synthetic replay only."""
from __future__ import annotations
from dataclasses import replace
import json,math,struct
import numpy as np
import pytest
from . import ingest,geometry,jig,wall,audit,dryrun,capture
from .fit import calibrate,wrap
from .fuse import Heading


class DummyBus:
    def __init__(self):
        self.memory={0x0f:0x6c,0x12:4,0x10:0,0x11:0,0x1e:0}
        self.writes=[]
    def read_byte_data(self,addr,reg):
        assert addr==0x6a
        return self.memory[reg]
    def write_byte_data(self,addr,reg,v):
        assert addr==0x6a and reg in (0x10,0x11,0x12)
        self.memory[reg]=v
        self.writes.append((reg,v))
    def read_i2c_block_data(self,addr,reg,n):
        assert (addr,reg,n)==(0x6a,0x22,12)
        self.memory[0x1e]=0
        return list(struct.pack("<6h",0,-15,-98,0,0,16389))


def test_sensor_registration_times_and_cleanup():
    bus=DummyBus()
    with capture.Board(bus,clock=iter((100,120,130,160)).__next__) as b:
        assert not b.sample()
        bus.memory[0x1e]=3
        r=b.sample()
        assert r["gyro"]==[0,-15,-98] and r["read_ns"]==120 and r["ready_ns"]==130
        assert b.sample() is None
    assert [bus.memory[k] for k in (16,17,18)]==[0,0,4]
    bad=DummyBus()
    bad.memory[15]=0
    with pytest.raises(ValueError):
        with capture.Board(bad):pass
    assert bad.writes==[]


def test_stock_wire_mask_and_sign(tmp_path):
    file=dryrun.fixture(tmp_path/"stock","disabled",imu="stock",issue="disabled",length=5)
    with pytest.raises(ValueError,match="Flag_Stop"):ingest.load(file)
    file=dryrun.fixture(tmp_path/"active","active",imu="stock",length=5)
    data=ingest.load(file)
    assert .15<np.median(data.rate[:30])<.4
    broken=dryrun.wire(-1.,210)[:-2]+b"xx"
    with pytest.raises(ValueError):ingest.log.decode(broken)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root=tmp_path_factory.mktemp("runs")
    train=ingest.load(dryrun.fixture(root/"train","fit",role="calibration",seed=1,length=20))
    test=ingest.load(dryrun.fixture(root/"test","held",seed=3,length=22))
    return train,test,calibrate(train)


def test_identifies_delay_and_scale(runs):
    _,_,model=runs
    assert abs(model["scale"]-dryrun.SCALE)<.01
    assert abs(model["effective_lag_ms"]-13.5)<2.


def test_calibration_reject_unexcited_bad_axes_and_reused_run(runs):
    train,test,model=runs
    with pytest.raises(ValueError):calibrate(test)
    with pytest.raises(ValueError):calibrate(replace(train,rate=train.rate*0.))
    with pytest.raises(ValueError):calibrate(replace(train,rate=-train.rate))
    with pytest.raises(ValueError):audit.evaluate(test,dict(model,run_id=test.meta["run_id"]))
    with pytest.raises(ValueError):audit.evaluate(test,dict(model,profile=dict(model["profile"],source="pi")))


def test_no_reference_leakage_and_no_future_rewrite(runs):
    train,test,model=runs
    result,trace=audit.evaluate(test,model)
    assert result["diagnostics"]["fix_events"]["accepted"]>20
    assert result["diagnostics"]["fix_events"]["stale"]>=1
    assert result["diagnostics"]["fix_events"]["innovation"]>=1
    alt=replace(test,truth=test.truth+45)
    altered,_=audit.estimate(alt,model)
    np.testing.assert_array_equal([x["fused_yaw_cw_deg"] for x in trace],
                                  [x["fused_yaw_cw_deg"] for x in altered])
    cutoff=test.fixes[4][1]
    alt=replace(test,fixes=[u for u in test.fixes if u[1]<cutoff])
    old,_=audit.estimate(alt,model)
    for a,b in zip(old,trace):
        if a["ready_ns"]<cutoff:assert a["fused_yaw_cw_deg"]==b["fused_yaw_cw_deg"]
    assert result["fused_error_at_estimated_sample_deg"]["abs_p95"]<.35
    assert result["wheel_diagnostic"]["wheel_only_error_deg"]["abs_p95"]>8.


def test_missing_data_cannot_be_filled_by_replay(runs):
    _,data,model=runs
    t=(data.ready-data.ready[0])/1e9
    keep=(t<6.)|(t>6.25)
    partial=replace(data,ready=data.ready[keep],rate=data.rate[keep])
    result,trace=audit.evaluate(partial,model)
    assert "broken_gyro_continuity" in result["data_quality_reject"]
    assert trace[-1]["ready_ns"]<data.ready[0]+int(6.02e9)
    mask=np.arange(len(data.truth))
    mask=(mask<120)|(mask>500)
    sparse=replace(data,truth_t=data.truth_t[mask],truth=data.truth[mask])
    result,rows=audit.evaluate(sparse,model)
    assert "reference_coverage" in result["data_quality_reject"]
    assert any(e["ref_sample_cw_deg"]=="" for e in rows)


def test_gate_during_wrap_and_stale_update():
    k=Heading(0.,2.,179.9)
    for j in range(1,11):k.step(j*.02,2.)
    assert abs(wrap(k.yaw+179.7))<1.e-6
    assert k.correct(.12,.18,-179.86,.1,.20)
    assert not k.correct(.12,.21,-179.86,.1,.21)
    assert not k.correct(.16,.22,0.,.1,.22)
    assert not k.correct(.18,.21,-179.8,.1,.6)
    with pytest.raises(ValueError):k.correct(.2,.3,-179.9,.1,.27)


def test_wall_robust_orientation_and_four_echo_refusal(runs):
    _,t,_=runs
    a=math.radians(-.7)
    x=np.arange(-300.,320.,20.)
    p=np.c_[x,500.+np.tan(a)*x]
    args=dict(sample_ns=2,ready_ns=3,heading_seed_cw_deg=0.,origin="onboard_wall_line",
              sigma_floor_deg=.1,orthogonal_wall_confirmed=True)
    result=wall.wall_fix(t.meta,xy_forward_left_mm=p,**args)
    assert abs(result["yaw_cw_deg"]+.7)<.001
    with pytest.raises(ValueError):wall.wall_fix(t.meta,xy_forward_left_mm=p[:4],**args)
    with pytest.raises(ValueError):ingest.absolute(t.meta,[dict(result,origin="overhead")])
    with pytest.raises(ValueError):ingest.absolute(t.meta,[dict(result,boot="wrong-boot")])
    with pytest.raises(ValueError):ingest.absolute(t.meta,[result,result])


def test_direction_sensitivity():
    assert geometry.transport(0.)["flat_margin_mm"]==2.
    assert geometry.transport(.5)["contact_if_continued"]=="corner_only"
    assert geometry.transport(3.5)["contact_if_continued"]=="miss"
    assert geometry.transport(-.5,tangent_mm=-145.)["flat_margin_mm"]==pytest.approx(geometry.transport(.5)["flat_margin_mm"])
    assert geometry.shell_error(.5)["n_99_read_ge100"]==8
    assert geometry.shell_error(0.)["n_100_read_lt100"]==0
    assert geometry.radial(1000.,.5)==pytest.approx(8.7266,abs=.0001)


def test_static_jig_clock_sign_and_independent_target(runs):
    _,test,model=runs
    t=test.ready[0]+3_000_000_000
    row=dict(case_id="L-P050",face="L",source="synthetic",run_id=test.meta["run_id"],yaw_ccw_deg=.5,
            base_yaw_cw_deg=0.,yaw_cw_deg=-.5,uncertainty_deg=.12,clock="CLOCK_BOOTTIME",sample_ns=t,ready_ns=t+1000)
    hold=replace(test,rate=np.full_like(test.rate,.24),fixes=[],config=dict(test.config,seed_yaw_cw_deg=-.5))
    out=jig.compare(hold,model,[row])
    assert abs(out["median_residual_deg"])<.0001 and out["worst_with_jig_deg"]==pytest.approx(.12)
    with pytest.raises(ValueError):jig.compare(hold,model,[dict(row,yaw_cw_deg=.5)])
    with pytest.raises(ValueError):jig.compare(hold,model,[dict(row,clock="manual",sample_ns="",ready_ns="")])


@pytest.mark.parametrize("optical",[False,True])
def test_overhead_clocks_using_stop_fixture(tmp_path,optical):
    from hardware_v3.stop.dryrun import trial
    p=trial(tmp_path/"bench",optical=optical)
    meta,streams,*_=ingest.chassis(p["body"])
    raw,lens,cfg=[ingest.read(p[k]) for k in ("log","lens","settings")]
    rows,diag=ingest.optical(meta,streams["light"],raw,lens,cfg)
    t,angles,u=ingest.reference(meta,rows,50)
    assert len(t)>50 and np.ptp(angles)<.1 and u>0
    with pytest.raises(ValueError):
        ingest.optical(meta,streams["light"],dict(raw,run_id="mixed"),lens,cfg)


def test_jig_export_36_holds(runs):
    path=ingest.ROOT.parent/"heading_jig"/"example"/"out"/"faces.csv"
    if not path.exists():pytest.skip("optional sibling fixture unavailable")
    faces=ingest.load_rows(path)
    assert len(faces)==36
    _,data,model=runs
    t=(data.ready[:600]-data.ready[0])/1.e9
    # Rotate from 0 according to the nominal angle, then hold. The independent
    # gauge reading is evaluated only after gyro integration.
    for face in faces:
        shape=np.sin(np.pi*(t-2.3)/2.)
        shape[(t<2.3)|(t>4.3)]=0.
        speed=-float(face["nominal_deg"])*shape*math.pi/(4*model["scale"])
        held=replace(data,ready=data.ready[:len(t)],rate=.24+speed,fixes=[],
                     meta=dict(data.meta,run_id=face["run_id"]),config=dict(data.config,face=face["face"]))
        report=jig.compare(held,model,faces,int(held.ready[-1]))
        assert abs(report["median_residual_deg"])<.02
        assert report["worst_with_jig_deg"]<.17
