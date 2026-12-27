import json
import numpy as np
import pytest
import warp as wp

from strategy_v2 import mini_grip as g,mini_grip_ref as ref


def test_cross_clock_and_force_pairing():
    cases=list(g.batches())
    assert len(cases)==16 and g.MODES==ref.MODES
    starts=set()
    for d,b,_,group in cases:
        table,refs,cfg=g.schedule(d,b,group)
        assert table.shape==(15,12000) and refs.shape==cfg.shape==(960,3)
        for i,(row,mode) in enumerate(zip(refs,cfg,strict=True)):
            k,j=divmod(i,g.SIZE)
            force,zero=g.DESIGN[k]
            seed,role,side=group[j]
            starts.add((d,seed,role,side))
            assert row[0]==seed-b and row[1]==zero
            assert list(mode)==[side,force,2*zero*g.SIZE+j]
            assert row[2]%g.SIZE==j and g.DESIGN[row[2]//g.SIZE]==(force,0)
    assert len(starts)==960


def test_force_parity_and_scoring_latch():
    from strategy_v2 import arena_v2 as ar
    from strategy_v2.mini_grip_kernel import constrain,finish
    rng=np.random.default_rng(9415)
    # Each trial includes both seats, each surface and both axes. Include a stationary start.
    cfg=np.array([[s,k,2*t+s] for k in range(7) for t in range(80) for s in (0,1)],np.int32)
    n=len(cfg)
    def samples(high,size,low=None):
        a=rng.uniform(-high if low is None else low,high,size=(n//7,size)).astype(np.float32)
        a[:2]=0. if low is None else 1.
        return np.tile(a,(7,1))
    v=samples(.65,100)
    cmd=samples(.65,4)
    cmd[:,:2]+=.1
    dr=samples(1.1,6,.7)
    def array(x):
        return wp.array(x,device="cpu")
    vv,cc,dd,index=map(array,(v,cmd,dr,cfg))
    log=wp.zeros((n,8),device="cpu",dtype=int)
    original=wp.zeros((n,100),device="cpu",dtype=float)
    stop=wp.zeros(n,device="cpu",dtype=int)
    wp.launch(ar._drive_v2,(n,34),[vv,original,cc,stop,dd],device="cpu")
    raw=original.numpy().copy()
    wp.launch(constrain,n,[vv,original,dd,index,log],device="cpu")
    stats=log.numpy().copy()
    result=original.numpy().copy()
    assert not stats[:,2].any() and (stats[:,0]==1).all()
    for i,(s,m,_) in enumerate(cfg):
        j=2*s
        expected=ref.force(s,v[i,j:j+2],cmd[i,j:j+2],dr[i],m)
        np.testing.assert_allclose(result[i,j:j+2],expected,atol=1e-6,rtol=1e-6)
        assert np.array_equal(raw[i,:j],result[i,:j]) and np.array_equal(raw[i,j+2:],result[i,j+2:])
        assert stats[i,4:].sum()==np.count_nonzero(raw[i]!=result[i])
    assert all(stats[cfg[:,1]==k,3].any() for k in range(1,7))
    wp.launch(finish,n,[array(np.ones(n,np.int32)),log],device="cpu")
    wp.launch(constrain,n,[vv,original,dd,index,log],device="cpu")
    assert (log.numpy()[:,0:2]==1).all()


def test_force_archive_and_actuator_integrity():
    import csv
    from strategy_v2 import mini_grip_score as score
    keys,rows=score.load(score.LOC)
    report=score.summarize(keys,rows)
    assert report==g.p.read(score.LOC/"score.json")
    assert (report["boards"],report["starts"],report["unique_arms"],report["worlds"])==(120,960,14,15360)
    for rec in report["arms"].values():
        stock,zero=rec["counts"].values()
        assert rec["added"]-rec["lost"]==zero["wins"]-stock["wins"]==sum(rec["by_opponent"].values())
    d,b,i,group=next(g.batches())
    with (score.LOC/g.name(d,b,i)).open(encoding="utf8",newline="") as f:
        raw=list(csv.DictReader(f))
    with pytest.raises(ValueError,match="changed control"):
        g.verify([dict(raw[0],winner="-9"),*raw[1:]],d,b,group)
    clipped=next(r for r in raw if int(r["first_clip"])>=0)
    clipped["first_clip"]="-1"
    with pytest.raises(ValueError,match="invalid force"):
        g.verify(raw,d,b,group)
    row=rows[0]
    q=row["brake_all"]
    with pytest.raises(ValueError,match="excess force"):
        score.validate(dict(row,brake_all=dict(q,first_clip=q["steps"]-1,clip_F=1,clip_L=1)))
    with pytest.raises(ValueError,match="without actuator"):
        score.validate(dict(row,brake_all_zero=dict(q,winner=-9)))
