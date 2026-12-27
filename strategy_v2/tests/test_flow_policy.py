"""Causal, deployment and masking regressions for the recurrent selector."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from strategy_v2.flow_plan import decide, PROFILES
from strategy_v2.flow_net import Predictor, Step, labels
from strategy_v2.flow_stream import SensorLoop

ROOT=Path(__file__).resolve().parents[1]/"results"/"flow"


def test_no_crossing_treatment_or_end():
    a=torch.zeros(50,1,dtype=torch.int32,device="cuda")
    a[8:]=4
    sample=labels({"action":a,"measure":torch.zeros(50,1,5,device="cuda"),
                   "context":torch.zeros(50,1,152,device="cuda")})
    assert sample["valid"][4,0,0] and not sample["valid"][5,0,0]
    assert sample["valid"][8,0,2] and not sample["valid"][-1].any()
    assert not sample["seen"][-4:].any()


@torch.no_grad()
def test_sequence_onnx_and_missing_history():
    example=torch.load(ROOT/"validation/data.pt",map_location="cpu",weights_only=True)
    net=Step(Predictor()).cuda().eval()
    net.model.load_state_dict(torch.load(ROOT/"model.pt",map_location="cuda",weights_only=True))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    sess=ort.InferenceSession(str(ROOT/"flow.onnx"),opts,providers=["CPUExecutionProvider"])
    h=torch.zeros(1,1,96,device="cuda")
    mem=h.cpu().numpy()
    for t in range(96):
        p,c=[example[key][t,:1].float() for key in ("pieces","context")]
        result=sess.run(None,{"pieces":p.numpy(),"context":c.numpy(),"hidden":mem})
        mem=result[-1]
        now,fut,h=net(p.cuda(),c.cuda(),h)
        for gpu,cpu in zip((now,fut,h),result):
            np.testing.assert_allclose(gpu.cpu().numpy(),cpu,atol=1.e-4,rtol=1.e-4)
    new=net(p.cuda(),c.cuda(),torch.zeros_like(h))
    assert not torch.allclose(new[0],now)
    left=net(p.cuda(),c.cuda(),h)
    right=net(p.flip(1).cuda(),c.cuda(),h)
    for a,b in zip(left,right):
        torch.testing.assert_close(a,b,rtol=1.e-5,atol=1.e-5)


def scene():
    ctx=np.zeros((1,152),np.float32)
    now=np.array([[8.,3.,.7,.15,.8,0.]],np.float32)
    future=np.zeros((1,6,3,5),np.float32)
    car=np.array([[620.,1000.,2450.,990.,0.,0.,1.]],np.float32)
    kin=np.array([[2400.,1000.,0.,0.,0.,0.,0.,0.]],np.float32)
    sums=np.zeros((1,16),np.float32)
    prev=np.array([4],np.int32)
    age=np.array([2.],np.float32)
    side=np.array([0])
    return ctx,now,future,car,kin,sums,prev,age,side


def test_interrupt_and_retarget_off_clock():
    ctx,now,future,car,kin,sums,prev,age,side=scene()
    future[0,4,:,2]=1.
    def action():
        return int(decide(np,"balanced",36.15,ctx,now,future,car,kin,sums,prev,age,side)[0][0])
    assert action()==4
    now[0,4]=.23
    assert action()==2
    car[0,0]=370.
    assert action()==1
    prev[0]=1
    now[0,4]=.8
    future[0,4,:,2]=0.
    future[0,3,:,2]=1.
    assert action()==3
    kin[0,4]=.46
    assert action()==1


@pytest.mark.parametrize("profile",PROFILES)
def test_batch_decision_numpy_cuda(profile):
    inp=scene()
    inputs=[np.repeat(a,20,axis=0) for a in inp]
    rng=np.random.default_rng(9021)
    inputs[2][:]=rng.random(inputs[2].shape)
    inputs[3][:,:2]=rng.uniform(180.,1700.,size=(20,2))
    inputs[6][:]=np.arange(20)%6
    inputs[8][1::2]=1
    arr=decide(np,profile,63.2,*inputs)
    cuda=decide(torch,profile,63.2,*[torch.as_tensor(a,device="cuda") for a in inputs])
    for cpu,gpu in zip(arr,cuda):
        np.testing.assert_allclose(cpu,gpu.cpu().numpy(),atol=1.e-6)


class Mock:
    def reset(self,golden=False):
        self.golden=golden

    def command(self,packet,**kwargs):
        return dict(action="ok",packet=packet,**kwargs)


def test_timestamped_ingress_and_recovery():
    loop=SensorLoop(Mock())
    assert loop.tick(0.)["action"]=="stop"
    packet=dict(frame="field",units="mm",pieces=[])
    assert loop.camera(.1,packet)
    assert not loop.camera(.08,packet)
    packet["pieces"].append({"stale":True})
    loop.radar(.13,(2200,700))
    loop.pose(.14,(300,900))
    a=loop.tick(.15)
    assert not a["packet"]["pieces"] and a["new_cam"] and a["tracker_opponent_xy"]
    b=loop.tick(.30)
    assert "tracker_opponent_xy" not in b and not b["new_cam"]
    assert loop.tick(.45)["action"]=="stop"
    loop.pose(.6,(300,900))
    assert loop.tick(.6)["decision_reason"]=="radar_timeout"
    assert loop.tick(120.)["action"]=="stop"
    assert not loop.camera(120.,packet)
    loop.reset(golden=True)
    loop.pose(0.,(300,900))
    loop.camera(0.,dict(frame="field",units="mm",pieces=[]))
    assert loop.tick(0.)["action"]=="ok"
    assert loop.tick(60.)["action"]=="stop"
