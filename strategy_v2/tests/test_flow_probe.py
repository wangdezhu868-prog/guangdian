import numpy as np
from threading import Event
from strategy_v2.flow_probe import inspection
from strategy_v2.flow_camera import CameraWorker
from strategy_v2.flow_stream import SensorLoop


def test_observation_commitment_and_interrupt():
    used=np.array([False])
    car=np.array([[380.,1000.]])
    radar=np.array([[2400.,1000.,0.,0.,0.]])
    state=np.array([[6.,5.,.48,.42,.74,.15]])
    ctx=np.zeros((1,152))
    def choose(prev,age,used):
        return inspection(np,used,np.array([4]),45.,ctx,state,car,radar,np.zeros((1,16)),
                          np.array([prev]),np.array([age]),np.array([0]))
    plan,used,_=choose(1,5.,used)
    assert plan[0]==3 and used[0]
    car[0,0]=720.
    assert choose(3,.6,used)[0][0]==3
    car[0,0]=830.
    ctx[0,10]=830./3000.
    assert choose(3,1.2,used)[0][0]==3
    ctx[0,147]=1.
    plan,used,done=choose(3,1.5,used)
    assert done[0] and plan[0]==2
    radar[0,0]=1250.
    assert choose(3,.3,used)[0][0]==2
    car[0,0]=380.
    radar[0,0]=2350.
    assert choose(1,5.,used)[0][0]!=3


def test_latest_pending_frame_replaces_queue_and_uses_exposure_stamp():
    running,release=Event(),Event()
    class Fake:
        def reset(self,**kwargs):
            pass

        def detect(self,image,calibration,pose):
            running.set()
            assert release.wait(timeout=5.)
            return dict(units="mm",frame="field",pieces=[int(image[0])])
    loop=SensorLoop(Fake())
    with CameraWorker(loop,Fake(),None) as worker:
        assert worker.submit(0.,np.array([0]))
        assert running.wait(timeout=3.)
        assert worker.submit(.15,np.array([1]))
        assert worker.submit(.3,np.array([2]))
        assert not worker.submit(.15,np.array([1]))
        release.set()
        worker.wait(.3)
        assert worker.dropped==1
    assert loop.data["camera"][1][0]["time_s"]==.3
    assert loop.data["camera"][1][0]["pieces"]==[2]
