import numpy as np

from vision.tracking import _full_disc_in_polygon
from strategy_v2.mini_optics import ROOT,nominal,edges,ground_edges
from strategy_v2.mini_latency import batches,TIMING
from strategy_v2.mini_latency_score import score,read
from strategy_v2.mini_race_gpu import batches as old_batches


def test_half_planes_match_vehicle():
    c=nominal()
    b=edges(c)
    assert not np.array_equal(b,ground_edges())
    rng=np.random.default_rng(6434)
    probes=np.column_stack((rng.uniform(-1400.,1400.,(8000,2)),np.ones(8000)))
    for i,name in enumerate(("front","rear")):
        inside=_full_disc_in_polygon(c[name]["plane_points_mm"],33.5)
        signed=probes@b[i].T
        good=np.min(signed,axis=1)>=33.5
        assert np.any((signed>=0.).all(1)&~good)
        np.testing.assert_array_equal(good,[inside(x,y) for x,y,_ in probes])


def test_variants():
    assert TIMING["repeat"]==TIMING["lag"]
    for t in range(400):
        def delayed(name):
            _,start,end=TIMING[name]
            return start<=t<end
        assert delayed("boot")!=delayed("follow")
        assert delayed("late")==bool(t<8)
        assert delayed("lag") and delayed("alternate") and not delayed("pair")
    boards={k[0] for _,_,layout in batches() for k in layout}
    assert len(boards)==90
    for part in ("check","fit","test"):
        assert boards.isdisjoint({k[0] for _,_,layout,_ in old_batches(part) for k in layout})


def test_latency_recount():
    root=ROOT/"results/mini_latency"
    assert score(root)==read(root/"score.json")
