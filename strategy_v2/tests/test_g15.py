"""G15 CPU protocol and portable route tests. No CUDA or G15 blind matches required."""
import hashlib
import io
from pathlib import Path
import sys
import subprocess
from zipfile import ZipFile

import numpy as np
import pytest

from strategy_v2.g15_plan import OUT,SEEDS,BASE,LAYOUTS,read,digest,verify_fit
from strategy_v2.g15_live import Driver,actions,window
from strategy_v2.g15_extra import Expanded,expanded_action
from strategy_v2.g15_report import repeat_ref


def test_no_future_window_and_command_units():
    x=np.zeros((6,28),np.float32)
    tr=np.zeros((6,32,6),np.float32)
    tr[:,:,4]=-1.
    u=np.arange(10,dtype=np.float32).reshape(5,2)/10.
    for side in (0,1):
        a=window(20,x,tr,u,side)
        assert a.shape==(5,53)
        np.testing.assert_array_equal(a[:,44],np.arange(16,21))
        np.testing.assert_array_equal(a[:,42],(side*2-1)*u[:,0])
        np.testing.assert_array_equal(a[:,43],u[:,1])
    with pytest.raises(ValueError):
        window(20,x,tr,np.zeros((6,2)),0)
    with pytest.raises(ValueError):
        window(21,x,tr,u,0)


def test_ties_follow_existing_continuation():
    early=np.array([1,1,0,0],bool)
    late=np.array([0,1,1,0],bool)
    val=np.array([.02501,.025,.8,.6])
    vis,primary=actions(early,late,val,.025)
    assert vis.tolist()==[2,2,3,0]
    assert primary.tolist()==[2,3,3,0]
    assert repeat_ref(primary).tolist()==[2,3,3,1]
    _,changed=actions(early,~late,val,.025)
    assert np.array_equal(primary==2,changed==2)


def test_expanded_keeps_eligibility():
    available=np.array([False,True,True,True])
    later=np.array([False,False,True,True])
    assert expanded_action(available,later,np.array([1.,.021,.02,.05]),.02).tolist()==[0,2,3,2]


def test_protocol_holdout_and_training_targets():
    a,b=verify_fit()
    assert a["n"]==2880 and a["early"]==495 and a["late_only"]==18 and b["training"]==1814
    assert set(a["layouts"]).isdisjoint(range(BASE,BASE+LAYOUTS))
    assert len(set(SEEDS.values()))==1
    with np.load(OUT/"oof.npz",allow_pickle=False) as z:
        w=z["win"]
        alt=np.where(z["late"],w[:,3],(w[:,0]+w[:,1])/2)
        np.testing.assert_array_equal(z["target"],w[:,2]-alt)
        assert int(np.sum(z["late"]&z["early"]))==8
        method=a["selected"]["method"]
        cutoff=a["selected"]["cutoff"]
        vis,keep=actions(z["early"],z["late"],z[method],cutoff)
        i=np.arange(len(w))
        assert int((w[i,keep]-w[i,vis])[z["keep"]].sum())==a["selected"]["net"][0]
    assert read(OUT/"preflight.json")["protocol"]==digest(OUT/"plan.json")


@pytest.mark.parametrize("observer", [Driver,Expanded])
def test_one_intervention_only(observer):
    with ZipFile(OUT/"g15_cpu.zip") as z:
        with np.load(io.BytesIO(z.read("windows.npz")),allow_pickle=False) as f:
            d=dict(f)
    driver=observer()
    j=int(observer is Expanded)
    i=np.flatnonzero(d["expected"][:,j]==2)[0]
    args=d["local"][i,:6],d["tracks"][i,:6],d["commands"][i,:5],int(d["side"][i]),d["state"][i,0]
    with pytest.raises(ValueError):
        driver.advise(24,*args)
    assert driver.advise(20,*args)["skill"] in (0,2,10)
    with pytest.raises(ValueError):
        driver.advise(24,*args)
    driver.reset()
    args[-1][0]=np.nan
    with pytest.raises(ValueError):
        driver.advise(20,*args)


def test_unpacked_without_project(tmp_path):
    with ZipFile(OUT/"g15_cpu.zip") as z:
        z.extractall(tmp_path)
    check=subprocess.run([sys.executable,"-B","-I","smoke.py"],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert "routes: 32" in check.stdout
    (tmp_path/"strategy_v2/results/g15/keep.npz").write_bytes(b"wrong")
    fail=subprocess.run([sys.executable,"-B","-I","smoke.py"],cwd=tmp_path,capture_output=True,text=True)
    assert fail.returncode!=0 and "keep.npz" in fail.stderr
