"""No I2C, GPIO or real cameras in this suite."""
from pathlib import Path
import numpy as np
import cv2
import pytest
from .analysis import fit,evaluate,unpack
from .capture import configure,collect,power_gate,meter
from .dryrun import simulated,replay,image
from .motion import locate,dictionary,observations,sheet
from hardware_v3.field.session import read

cv2.setNumThreads(1)


class Adc:
    def __init__(self):
        self.t=0
        self.next=0
        self.reg=[0x8e,39,48]
    def begin(self): return True
    def get_register(self,i): return self.reg[i]
    def available(self): return self.t>=self.next
    def get_reading(self):
        self.next+=12500000
        return -63991
    def clock(self):
        self.t+=80000
        return self.t
    def wait(self,dt): self.t+=round(dt*1e9)


def test_driver_timing_and_stall():
    adc=Adc()
    assert configure(adc)["gain"]==128
    rows=collect(adc,1.,clock=adc.clock,pause=adc.wait)
    t,v,valid,audit=unpack(rows)
    assert t[0]>=12_500_000 and np.all(v==-63991) and valid.all()
    assert 79<=audit["observed_sps"]<=81
    adc.reg[2]=0x08
    with pytest.raises(RuntimeError): configure(adc)
    adc.next=2_000_000_000
    with pytest.raises(TimeoutError): collect(adc,.8,clock=adc.clock,pause=adc.wait)


@pytest.mark.parametrize("v",[2.95,float("nan"),5.])
def test_power_gate(v):
    with pytest.raises(ValueError): power_gate(v)


def test_advisory_meter_warns_and_latches_invalid():
    stages,trial=simulated()
    messages=[]
    check=meter(trial,fit(stages),trial["empty"],lambda msg,**kw:messages.append(msg))
    check(1,112000-3*64000)
    assert "RELEASE" in messages[-1]
    with pytest.raises(ValueError): check(2,112000-4*64000)
    assert "invalid" in messages[-1]


@pytest.mark.parametrize("slope",[-64000,64000])
def test_fixed_stop_is_never_push(slope):
    stages,trial=simulated("fixed_stop",slope)
    cal=fit(stages)
    assert abs(cal["counts_per_n"]/slope-1)<.001
    report=evaluate(trial,cal)
    assert report["windows"]["contact_only"]>=20 and "pushing" not in report["windows"]
    assert report["windows"]["no_load"]>0


@pytest.mark.parametrize("failure",["hysteresis","missing","clock","saturation","unstable"])
def test_bad_calibration(failure):
    stages,_=simulated()
    last=stages["stages"][-1]["rows"]
    if failure=="hysteresis":
        for row in last: row[-1]+=10000
    if failure=="missing": stages["stages"].pop()
    if failure=="clock": last[5]=last[4]
    if failure=="saturation": last[1][-1]=8388607
    if failure=="unstable":
        for row in last[::2]: row[-1]-=6000
    with pytest.raises(ValueError): fit(stages)


@pytest.mark.parametrize("failure",["drift","reverse","limit","mode","source","stop","fixture","overlap"])
def test_bad_run(failure):
    stages,trial=simulated("fixed_stop")
    cal=fit(stages)
    if failure=="drift":
        for row in trial["final"]: row[-1]-=10000
    if failure=="reverse": trial["rows"][3][-1]=170000
    if failure=="limit": trial["rows"][3][-1]=-180000
    if failure=="mode": trial["mode"]="hand_sled"
    if failure=="source": trial["source"]="pi"
    if failure=="stop": trial["stop_clear"]=False
    if failure=="fixture": trial["fixture"]="new-stack"
    if failure=="overlap": trial["empty"]=trial["final"]
    with pytest.raises(ValueError): evaluate(trial,cal)


def test_sled_rejects_motion_without_force_or_time_support():
    stages,trial=simulated()
    cal=fit(stages)
    with pytest.raises(ValueError): evaluate(trial,cal)
    with pytest.raises(ValueError): evaluate(trial,cal,[(0,[0.,0.])])
    frames=[(q[1],[i*3.,100.]) for i,q in enumerate(trial["rows"][::4])]
    with pytest.raises(ValueError): evaluate(trial,cal,frames[::-1])
    trial["rows"][80][0]=None
    del trial["rows"][120:123]
    r=evaluate(trial,cal,frames)
    assert r["frames"][8]["state"]=="no_load"
    assert r["frames"][19]["state"]=="pushing"
    assert r["frames"][21]["state"]=="unknown"
    assert r["frames"][31]["state"]=="unknown"
    assert r["timing"]["estimated_missing_periods"]==3
    assert r["timing"]["unbracketed"]==1
    invisible=evaluate(trial,cal,[(t,None) for t,_ in frames])
    assert "blocked_candidate" not in invisible["windows"]
    assert "pushing" not in invisible["windows"]


def test_marker_geometry_occlusion_and_sheet():
    d=cv2.aruco.ArucoDetector(dictionary())
    assert locate(image(110,hidden=True),d) is None
    assert locate(image(110,check=(158.,0.)),d) is None
    H=np.array([[.96,.05,6.],[-.01,.97,12.],[.00011,.00007,1.]])
    im=cv2.warpPerspective(image(110),H,(800,560),borderValue=(255,255,255))
    assert np.linalg.norm(np.asarray(locate(im,d))-[110,100])<1
    assert sheet()==Path(__file__).with_name("markers_A4.svg").read_text(encoding="utf8")


def test_replay_and_hash(tmp_path):
    summary=replay(tmp_path)
    assert summary["unavailable"]==1
    assert summary["windows"]==dict(unknown=18,no_load=8,pushing=15,contact_only=9,blocked_candidate=10)
    run=read(tmp_path/"run.json")
    run["camera_sha256"]="bad"
    with pytest.raises(ValueError,match="session"):
        observations(tmp_path/"camera",run,read(tmp_path/"lens.json"))
