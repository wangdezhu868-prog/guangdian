"""Offline contract between heartbeat previews, GMR ticks and the 5 ms arena."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hardware_v3.electronics.chassis_link import State,command_frame
from hardware_v3.stop.log import actual_velocity
from strategy_v2 import mini_heartbeat as h


M=h.MS
START=1_000*M
RESULTS=Path(h.__file__).parent/"results"


def slot(ms,x,*,origin=0,status="ok"):
    return dict(slot_ns=START+ms*M,origin=START+origin*M,status=status,
                body_mm_s_mrad_s=[x,0,0])


def test_uart_fifo_tie_last_writer_and_hold():
    assert h.UART==955_000
    a=slot(0,100)
    b=dict(slot(1,-100,origin=1),slot_ns=START+100_000,origin=START+100_000)
    trace=[a,b,slot(40,0,origin=10,status="old_feedback")]
    def trial(phase):
        return h.schedule(trace,START,START+50*M,phase)
    assert trial(h.UART-1)[0,2]==-1
    assert trial(h.UART)[0,2]==0
    assert trial(2*h.UART-1)[0,2]==0
    assert trial(2*h.UART)[0,2]==1
    table=trial(2*M)
    assert table[:,1].tolist()==[1,3,5,7,9]
    assert table[:,2].tolist()==[1,1,1,1,2]
    raw,body=h.targets(trace,table)
    assert raw[:,0].tolist()==[-100]*4+[0]
    np.testing.assert_allclose(body[:,0],[-.01,-.02,-.03,-.04,0],atol=1e-7)
    physics=h.physics(table,body,10)
    np.testing.assert_array_equal(physics[0],np.zeros(3))
    np.testing.assert_array_equal(physics[1::2],body)
    np.testing.assert_array_equal(physics[2::2],body[:-1])
    # Phase 9 ms puts the very last sample at 49 ms, too late for steps 0..9.
    table=trial(9*M)
    _,body=h.targets(trace,table)
    assert table[-1,1]==10 and h.physics(table,body,10)[-1,0]<0 and body[-1,0]==0


def test_frozen_value_fails_while_feedback_is_old():
    trace=[slot(0,298),slot(40,298),slot(80,0,status="old_feedback"),
           slot(120,0,status="cancelled"),slot(150,298,origin=150)]
    result=h.comparison(trace,START,START+210*M,0)
    assert result["missed_zero_origins"]==1 and result["missed_zero_ticks"]==7
    assert result["first_missed_zero"]["sample_ns"]==START+90*M
    assert result["first_missed_zero"]["full_target"]==[0.,0.,0.]
    assert result["different_target_ticks"]>result["missed_zero_ticks"]
    trace[2]=slot(80,298)
    trace[3]=slot(120,298)
    same=h.comparison(trace,START,START+210*M,0)
    assert same["different_target_ticks"]==same["different_physics_steps"]==0


@pytest.mark.parametrize("immediate",[True,False])
def test_fresh_unchanged_heartbeats_recover_old_gpu_schedule(immediate):
    from hardware_v3.electronics.delivery import CONTROL,opportunities
    from strategy_v2.mini_gmr import timeline
    delays_us=[8001,54120,20100,10000,35555]
    ready=[START+i*CONTROL+d*1000 for i,d in enumerate(delays_us)]
    end=START+len(ready)*CONTROL
    for beat_us,mcu_us in ((8000,9500),(0,0),(35000,5000)):
        trace=[]
        for t,j,_ in opportunities(START,end,ready,offset=beat_us*1000,on_ready=immediate):
            origin=None if j<0 else START+j*CONTROL
            trace.append(dict(slot_ns=t,origin=origin,status="no_valid_decision" if j<0 else "ok",
                              body_mm_s_mrad_s=[(j+1)*30,0,0]))
        table=h.schedule(trace,START,end,mcu_us*1000)
        raw,body=h.targets(trace,table)
        np.testing.assert_array_equal(body,h.targets(trace,table,first_only=True)[1])
        expected=timeline(delays_us,beat_us,mcu_us,immediate)
        for j,dt in enumerate(expected):
            i=int(np.flatnonzero(raw[:,0]==(j+1)*30)[0])
            assert table[i,0]==START+j*CONTROL+dt*1000
            assert table[i,1]==j*30+(dt+4999)//5000


@pytest.mark.parametrize("heading",[0.,math.pi])
def test_live_heading_correction_reallocates_wheels(heading):
    cmd=dict(action="push",vx_m_s=.65,vy_m_s=0.)
    fb=State(False,0.,0.,0.,(),(),12.)
    def preview(ms,angle):
        frame,status=command_frame(cmd,now=1+ms/1000,cmd_time=1.,feedback_time=1.,
            pose_time=1.,yaw_cw=heading+angle,heading_cw=heading,feedback=fb,
            permit=True,stopped=False)
        return dict(slot(ms,0,status=status),body_mm_s_mrad_s=list(actual_velocity(frame)))
    trace=[preview(0,0.),preview(40,.08),preview(80,-.08)]
    a,b,c=(s["body_mm_s_mrad_s"] for s in trace)
    sign=1 if heading==0. else -1
    assert a==[298*sign,0,0] and b[1]*sign>0 and b[2]>0
    assert c==[b[0],-b[1],-b[2]] and abs(c[0])<abs(a[0])
    table=h.schedule(trace,START,START+120*M)
    _,body=h.targets(trace,table)
    wheels=h.wheels(body)
    assert np.abs(wheels).max()<=.30
    # Forward transform of motor targets, compare against all three smoothed axes.
    A,B,C,D=wheels.T
    recovered=np.column_stack(((A+B+C+D)/4,(A-B+C-D)/4,(-A-B+C+D)/4/.178))
    np.testing.assert_allclose(recovered,body,atol=1e-7)
    assert h.comparison(trace,START,START+120*M,0)["changed_request_ticks"]>0


def test_signed_wheel_mixing_and_limit():
    np.testing.assert_array_equal(h.wheels([.125,.25,0]),[.375,-.125,.375,-.125])
    np.testing.assert_allclose(h.wheels([0,0,1.]),[-.178,-.178,.178,.178])
    np.testing.assert_array_equal(h.wheels([-4.,0.,0.]),[-3.5]*4)


@pytest.mark.parametrize("change",[
    dict(status="old_pose"),dict(body_mm_s_mrad_s=[650,0,1]),dict(origin=None),
    dict(origin=START+1),dict(body_mm_s_mrad_s=[1.5,0,0])])
def test_refuse_bad_previews(change):
    with pytest.raises(ValueError):
        h.schedule([slot(0,10)|change],START,START+10*M)


def test_archive():
    report=h.audit()
    json.dumps(report,allow_nan=False)
    assert report==json.loads((RESULTS/"mini_heartbeat.json").read_text("utf8"))
    assert [s["golden"] for s in report["runs"]]==[False,True]
    assert all(s["source"]=="synthetic" for s in report["runs"])
    regular=report["runs"][0]["gates"]["heartbeat"]
    assert regular["later_changed_slots"]["old_feedback"]>0
    assert len(regular["phases"])==10
    example=regular["phases"][0]["first_missed_zero"]
    assert (example["origin"],example["held_slot_ns"],example["zero_slot_ns"],
            example["sample_ns"])==(1350*M,1360*M,1440*M,1450*M)
    assert example["first_only_mm_s_mrad_s"]==[298,0,0]
    assert example["actual_preview_mm_s_mrad_s"]==[0,0,0]
    assert example["full_target"]==[0.,0.,0.]
    case=copy.deepcopy(json.loads(h.SOURCE.read_text(encoding="utf8"))[0])
    case["heartbeat"]["trace"][1]["origin"]=None
    case["heartbeat"]["trace"][1]["slot_ns"]+=1
    with pytest.raises(ValueError):
        h.inspect_run(case)


def test_controlled_feedback_only():
    report=h.cadence()
    archived=json.loads((RESULTS/"mini_feedback_cadence.json").read_text("utf8"))
    assert report==archived
    for run in report["runs"]:
        cases=run["tests"]
        for name in ("heartbeat","heartbeat_ready"):
            expected=10 if run["golden"] else 8
            reference=cases["fixture"]["gates"][name]
            assert reference["phase_ranges"]["missed_zero_origins"]==[expected,expected]
            for key in ("nominal","drop_one"):
                record=cases[key]["gates"][name]
                assert "old_feedback" not in record["status"]
                assert all(lo==hi==0 for lo,hi in record["phase_ranges"].values())
            gap=cases["drop_two"]["gates"][name]
            assert gap["phase_ranges"]["missed_zero_origins"]==[1,1]
            assert gap["example_phase0"]["zero_slot_ns"]==START+440*M
            assert gap["example_phase0"]["reason"]=="old_feedback"
