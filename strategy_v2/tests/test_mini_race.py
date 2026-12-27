from copy import deepcopy

import pytest
import numpy as np

from strategy_v2.mini_optics import ROOT, TARGET, generated, nominal, edges
from strategy_v2.mini_race_gpu import CUT,batches
from strategy_v2.mini_race_fit import matrix,label,load_data
from strategy_v2.mini_race_score import decide,score,perf,read

BASE=ROOT/"results"/"mini_race"


def test_geometry():
    assert generated()==TARGET.read_text("utf8")
    cfg=nominal()
    planes=edges(cfg)
    for k,name in enumerate(("front","rear")):
        c=np.array(cfg[name]["plane_points_mm"])
        assert np.all(planes[k]@np.r_[c.mean(0),1.]>0)
        assert np.any(planes[k]@np.r_[0.,600.,1.]<0)
        assert np.allclose(np.linalg.norm(planes[k,:,:2],axis=1),1.)
    assert np.all(planes[0]@[600.,0.,1.]>0)
    assert np.all(planes[1]@[-600.,0.,1.]>0)
    for k in ("plane_z_mm","frame","plane_points_mm"):
        broken=deepcopy(cfg)
        broken["front"][k]={"plane_z_mm":0,"frame":"field","plane_points_mm":[[0,0]]*4}[k]
        with pytest.raises(ValueError):
            edges(broken)


def test_training_boards_and_recount():
    seeds=[]
    for part in ("check","fit","test"):
        s={k[0] for _,_,layout,_ in batches(part) for k in layout}
        assert not any(s&v for v in seeds)
        seeds.append(s)
        _,rows,_=load_data(BASE,part)
        unresolved=sum(all(g["lag"][k]>CUT or g["lag"][k]<0 for k in ("push","opponent")) for g in rows)
        assert unresolved==len(rows)
    assert score(BASE)==read(BASE/"score.json")


def test_no_outcome_or_id_inputs():
    prefix=np.zeros((5,5,122))
    prefix[:,2:]=1
    assert not matrix(prefix,"opening").any()
    assert matrix(prefix,"gain").shape==(5,610)
    with pytest.raises(ValueError):
        matrix(prefix[:,:4],"history")
    prefix[0,0,0]=np.nan
    with pytest.raises(ValueError):
        matrix(prefix,"gain")
    g={"lag":{"active":0}}
    assert decide(g,1.,.5)=="lag"
    g["lag"]["active"]=1
    assert decide(g,.5,.5)=="lag" and decide(g,.01,0.)=="late"
    assert perf(np.array([1,0]),np.array([.2,.2]))["auc"]==.5


@pytest.mark.parametrize("a,b,rival",[(-1,-1,0),(3,3,0),(-1,5,1),(5,-1,0),(7,2,1),(2,7,0)])
def test_planned_time_label(a,b,rival):
    g={"lag":dict(push=a,opponent=b,won=1),"late":dict(won=0)}
    assert label(g)==(rival,-1)
