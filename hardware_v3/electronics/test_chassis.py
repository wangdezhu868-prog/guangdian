"""Run from the project root with python -m pytest hardware_v3/electronics."""
import struct
from functools import reduce
from operator import xor
from pathlib import Path
import math
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from chassis_link import Stream, decode, tx, ZERO, command_frame, body_velocity, wall_fix, from_vision


def rx():
    b=struct.pack(">BB9hH",0x7b,0,240,-180,-1,0,-2,3,-4,5,-6,11520)
    return b+bytes([reduce(xor,b),0x7d])


def test_uart_stream():
    s=Stream()
    sample=rx()
    fault=bytearray(sample)
    fault[13]^=1
    assert not s.feed(b"noise"+fault+sample[:9])
    assert s.bad==1
    z=s.feed(sample[9:]+sample)
    assert len(z)==2 and z[0].forward==.24 and z[0].left==-.18 and z[0].battery_v==11.52
    assert z[0].accel_raw==(0,-2,3) and z[0].gyro_raw==(-4,5,-6)
    assert tx(.1,-.1,0).hex()=="7b00000064ff9c00007c7d"
    assert ZERO.hex()=="7b00000000000000007b7d"


@pytest.mark.parametrize("yaw,v,body",[(0,(0.,.15),(0.,-.15)),(0,(.1,0.),(.1,0.)),
       (math.pi,(0.,-.15),(0.,-.15)),(math.pi/2,(.1,0.),(0.,.1))])
def test_coordinates(yaw,v,body):
    a,b,c=body_velocity(*v,yaw,yaw)
    assert (a,b,c)==pytest.approx((*body,0.))


def test_budget():
    a,b,c=body_velocity(.4,-.4,.1,0.)
    assert c>0 and abs(a)+abs(b)+.178*abs(c)<=.3
    with pytest.raises(ValueError):
        body_velocity(.4,-.4,.75,0.)


def test_interlock():
    k=dict(now=2.,cmd_time=1.85,feedback_time=1.95,pose_time=1.94,yaw_cw=0.,heading_cw=0.,
           feedback=decode(rx()),permit=True,stopped=False)
    cmd=dict(action="raid",vx_m_s=.1,vy_m_s=.1)
    assert command_frame(cmd,**k)[0]==tx(.1,-.1,0.)
    for fault in (dict(permit=False),dict(stopped=True),dict(feedback=None),dict(now=math.nan),
                  dict(pose_time=2.1),dict(feedback_time=1.8),dict(cmd_time=1.77)):
        assert command_frame(cmd,**(k|fault))[0]==ZERO
    for bad in (dict(action="stop"),dict(vy_m_s=math.inf),dict(vx_m_s=None)):
        assert command_frame(cmd|bad,**k)[0]==ZERO


def test_centering():
    # x=1495, y=995, yaw zero. Front/right baselines use 145 mm mounting.
    rays=[(i,1.,cm,1495,995,0.) for i,cm in enumerate((136,85,135,86))]
    z=wall_fix((1495,995),0.,1.05,rays)
    assert (z.x,z.y)==pytest.approx((1495,995)) and z.used_rays==4
    assert wall_fix((1495,995),0.,1.3,rays).used_rays==0
    # Raw 40 cm directed toward a car is not a valid wall estimate.
    assert wall_fix((1495,995),0.,1.05,[(0,1.,40,1495,995,0.)]).used_rays==0


def test_mode_switch():
    loop=Mock(golden=True)
    loop.camera.return_value=True
    from_vision(loop,.2,{},(150,160),(520,800))
    loop.radar.assert_not_called()
    loop.golden=False
    from_vision(loop,.3,{},(150,160))
    loop.radar.assert_not_called()
    from_vision(loop,.4,{},(150,160),(510,800))
    loop.radar.assert_called_once_with(.4,(510,800))
