import json
from hashlib import sha256
from itertools import product
import pytest

from hardware_v3.coast import gmr_return as gr


def test_sample_both_edges_and_one_axis():
    def value(t): return [0.3 if t<30 else -.3,.18]
    fast=gr.Target("zero",1)
    slow=gr.Target("zero",2)
    stock=gr.Target("stock",1)
    for k in range(36):
        x,y,z=[f(k,value(k)).copy() for f in (fast,slow,stock)]
        if k in (0,1):
            assert y[0]==0 and x[0]==pytest.approx(k*.01)
        if k==31:
            assert x[0]==0<y[0] and z[0]>0
            assert x[1]==z[1]>0
        if k==32:
            assert y[0]==0
        if k==33:
            assert x[0]<0 and z[0]>0
    with pytest.raises(ValueError):
        slow(1,value(1))


def test_gmr_pairs_and_summary():
    source=gr.servo.ROOT
    saved=json.loads((source/"gmr_return.json").read_text("utf8"))
    assert saved["old_sha256"]==sha256((source/"return_study.json").read_bytes()).hexdigest()
    assert saved["profile_limit"]==dict(gr.SPECS)
    for (method,_),mode,first in product(gr.SPECS,gr.MODES,gr.PHASE):
        key=gr.name(method,mode,first)
        rows=saved["cases"][key]
        assert gr.servo.aggregate(rows)==saved["summary"][key]
        fixed={}
        assert len(rows)==81
        for item,param in zip(rows,gr.servo.PARAMS,strict=True):
            assert tuple(item[k] for k in ("mu","offset_mm","scale","deg"))==param
            assert fixed.setdefault(param[:2],item["fixed"])==item["fixed"]
        assert len(fixed)==9


@pytest.mark.parametrize("case",gr.SPECS)
def test_gmr_replay(case):
    method,cap=case
    if "profile" in method:
        pytest.importorskip("ruckig")
    saved=json.loads((gr.servo.ROOT/"gmr_return.json").read_text("utf8"))
    model=gr.servo.sim.field()
    for mode,first in product(gr.MODES,gr.PHASE):
        row=next(gr.servo.cases(model,method,.65,plant=lambda:gr.Target(mode,first),max_accel=cap))
        assert row==saved["cases"][gr.name(method,mode,first)][0]
