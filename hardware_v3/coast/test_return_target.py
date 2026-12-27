import pytest

from hardware_v3.coast import return_target as rt


def frame(t,*points):
    return rt.Frame.from_centres(t,t+85,(640.,1000.),points)


def test_anonymous_permutation_and_unobserved_carried_disk():
    a,b = (900.,1150.), (870.,890.)
    one = frame(50,a,b)
    assert one==frame(50,b,a)
    assert rt.Selector("near").step(frame(50,(481.,1100.),a))["xy"]==[481.,1100.]
    assert rt.Selector("rear").step(frame(50,(481.,1100.),a))["xy"]==list(a)
    assert rt.Selector("rear").step(frame(50,a,(900.,850.))) is None


def test_matches_motion_and_does_not_assign_nearest_static():
    for method in ("track","hybrid"):
        s = rt.Selector(method)
        assert s.step(frame(50,(868.,900.),(1000.,1240.))) is None
        result = s.step(frame(100,(885.,1230.),(868.,900.)))
        assert result["side"]==1
        assert result["previous_xy"]==[1000.,1240.]
        assert result["ms"]==185


def test_single_or_paired():
    first = frame(50,(1000.,1200.))
    assert rt.Selector("hybrid").step(first)["side"]==1
    assert rt.Selector("track").step(first) is None
    assert rt.Selector("track").step(frame(100)) is None


def test_projection_rejects_lateral_flyby_and_noise():
    s = rt.Selector("track",5)
    s.step(frame(50,(990.,870.)))
    assert s.step(frame(100,(900.,775.))) is None
    assert s.step(frame(150,(893.,775.))) is None


def test_drop_and_discontinuity():
    s = rt.Selector("track")
    s.step(frame(50,(990.,1200.)))
    assert s.step(frame(300,(893.,1210.))) is None
    with pytest.raises(ValueError):
        s.step(frame(300,(840.,1210.)))
    with pytest.raises(ValueError):
        frame(50,(1.,float("nan")))


def test_dispatch_does_not_see_newer_unready_frame():
    a = dict(ms=135,side=1)
    b = dict(ms=185,side=-1)
    events = [(50,a),(100,b)]
    assert rt.dispatch(events,150)["side"]==1
    assert rt.dispatch(events,190)["side"]==-1
    assert rt.dispatch(events,300) is None
    assert rt.dispatch([(50,a)],200)["ms"]==200
    assert rt.dispatch([(50,a)],201) is None
    assert rt.dispatch([(2900,dict(ms=3000,side=1))],2800) is None
