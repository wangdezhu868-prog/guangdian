"""No GPU, simulator or historical files. Exercises grouped split, no-op lanes and NumPy scoring."""
import tempfile
from pathlib import Path
import numpy as np

from strategy_v2 import early294_trial as a, early294_fit as b
from strategy_v2.early294_windows import render


def fixture():
    m = 2*a.BOARDS*len(a.ROLES)
    ids = np.arange(m*3)
    n = len(ids)
    rng = np.random.default_rng(462)
    x = rng.random((n,11,58),dtype="f")
    fresh = x[:,-1,6]>.1
    x[:,-1,6] = fresh
    base = np.zeros((n,9),"f")
    base[:,0] = x[:,-1,2]*3
    y = np.zeros((n,6,a.H,len(a.FIELDS)),"f")
    y[:,:,:,0] = base[:,None,None,0]
    y[:,:,1:,9] = rng.integers(-1,2,(n,6,1))
    y[:,:,4:,0] += .65*y[:,:,4:,9]
    y[:,:,4:,2:4] = rng.integers(0,4,(n,6,1,2))
    y[~fresh] = y[~fresh,:1]
    y[:,5] = y[:,0]
    y[:,4] = y[:,3]
    swap = fresh & (x[:,-1,3]>.72)
    y[swap,3,10:,13] = 6
    y[swap,4,10:,13] = 4
    y[swap,3:5,10:,16] = 1
    y[swap,4,12:,2] += 1
    return dict(x=x,plan=np.zeros((n,16),"f"),fresh=fresh,y=y,base=base,
       valid=np.ones((n,6),bool),replay=np.ones(n,bool),side=ids%2,
       role=(ids%m)//(2*a.BOARDS),board=a.SEED+(ids//2)%a.BOARDS,tick=np.asarray(a.TICKS)[ids//m])


def main():
    o = a.allocation(240,72)
    assert np.all(a.canonical(o,o)==np.arange(a.N+1))
    d = fixture()
    assert b.check(d).any()
    for arm in (4,5):
        d["y"][0,arm,1,0] += 1
        try:
            b.check(d)
        except ValueError:
            pass
        else:
            raise RuntimeError("corrupt prefix was accepted")
        d["y"][0,arm,1,0] = d["y"][0,3 if arm==4 else 0,1,0]
    b.PARAM = dict(b.PARAM,n_estimators=4,max_depth=4,max_features=10)
    with tempfile.TemporaryDirectory() as f:
        path = Path(f)
        q = b.evaluate(d,path)
        assert q["cross_vs_cash"]["observed"]["mean"]==1.
        assert q["external"]==24*2*8*3
        assert "9.6" in b.render(q)
        assert "9.6" in render(q)
        a.save(path/"summary.json",q)
    print("early294 synthetic tests passed")


if __name__ == "__main__":
    main()
