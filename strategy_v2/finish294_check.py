"""CPU-only edge tests, inference parity and target leakage checks."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import numpy as np

from strategy_v2 import finish294 as live,finish294_fit as fit
from strategy_v2.finish294_transfer import match,partial_bounds,stats
from strategy_v2.finish294_data import shift_data,folds,validate_folds
from strategy_v2.finish294_report import render,summarize


def raises(fun,*args):
    try:
        fun(*args)
    except ValueError:
        return
    raise AssertionError("accepted malformed input")


def synthetic():
    x = np.zeros((4,11,58),np.float32)
    x[:,:,20] = (30.+np.arange(11)*.6)/120.
    plan = np.zeros((4,16),"f")
    assert live.features(x,plan).shape==(4,248)
    raises(live.features,x[:,::-1],plan)
    raises(live.features,x,plan[:,:12])
    prop = np.tile([0,3,4],(4,1))
    np.testing.assert_array_equal(live.choose_command(np.array([0,1,2,2]),prop),[0,3,4,4])
    raises(live.choose_command,np.array([0,1,3,2]),prop)
    pred = np.array([[.1,.2,0,.01],[.1,.2,0,0],[-.2,.0,-.3,-.4],[.4,.4,0,0]])
    np.testing.assert_array_equal(live.choose(pred,np.array([1,1,1,0],bool)),[1,2,0,0])
    # A separable observed reward is routed to a different action on each side.
    q = np.arange(200,dtype="f")[:,None]
    y = np.zeros((200,6))
    y[:100,0],y[100:,1] = 1,1
    stump = fit.stump(q,y)
    decisions = live.choose(live.walk(q,stump),np.ones(200,bool))
    assert (decisions[:100]==1).all() and (decisions[100:]==2).all()
    y[:,3] = 1.
    assert not (live.choose(live.walk(q,fit.stump(q,y)),np.ones(200,bool))==2).any()
    # A matching later action on a different parent must not restore support.
    actions = np.array([[[0,0,0],[1,2,0],[2,3,4]]])
    d = dict(action=actions,x=np.zeros((1,3,3,1)),plan=np.zeros((1,3,3,1)),y=np.zeros((1,3,560,1)),
             win=np.zeros((1,3)),alert=np.zeros((1,3)),score=np.zeros((1,3)),settled=np.zeros((1,3)))
    d["x"][0,:,:,0] = np.arange(3)
    def predict(obs,plan):
        return np.array([[0,1,2],[0,3,3],[0,0,4]])[obs[:,0].astype(int)]
    s,_ = match(d,predict)
    np.testing.assert_array_equal(s[0].any(1),[[1,1,1],[1,0,0],[1,1,1]])
    orig = np.array([1,0,1,0],bool)
    news = np.array([0,1,0,1],bool)
    assert partial_bounds(orig,news,np.array([1,1,0,0],bool))==(0,[-.25,.25])
    print("synthetic checks passed")


def verify():
    root = live.OUT
    info = live.read(root/"model.json")
    assert live.read(root/"plan.json")==fit.design()
    assert live.sha(root/"plan.json")==info["plan"] and info["oof"]==live.sha(root/"oof.npz")
    d = shift_data()
    k = folds(d)
    bad = k.copy()
    bad[0] = (bad[0]+1)%fit.FOLDS
    raises(validate_folds,d,bad)
    with np.load(root/"oof.npz",allow_pickle=False) as f:
        o = dict(f)
    for name in ("board","gold_board","role","side","win","alert","margin","response"):
        np.testing.assert_array_equal(o[name],d[name])
    np.testing.assert_array_equal(o["fold"],k)
    for fold,row in enumerate(info["outer"]):
        hold = k==fold
        inner = {j:o["inner_"+j][fold] for j in live.METHODS[1:]}
        inner["whole"] = np.zeros(len(k),int)
        assert all((v[hold]==-1).all() and (v[~hold]>=0).all() for j,v in inner.items() if j!="whole")
        pick = fit.best(d,inner,~hold)
        assert row["method"]==pick["method"] and row["inner"]==pick["inner"]
        np.testing.assert_array_equal(o["pick_nested"][hold],o["pick_"+pick["method"]][hold])
        # Counterexample test: flip every held outcome. Selection must be unchanged.
        shadow = {k:v.copy() for k,v in d.items() if k in ("win","alert")}
        for v in shadow.values():
            v[hold] = ~v[hold]
        assert fit.best(shadow,inner,~hold)==pick
    x = fit.inputs(d)
    y = fit.targets(d)
    hold = k==0
    for name in ("joint","extra"):
        altered = y[name].copy()
        altered[hold] = 100.+altered[hold]
        q = fit.held_prediction(name,x[name],altered,k,[0])
        np.testing.assert_allclose(q[hold],o["pred_"+name][hold],rtol=0,atol=1.e-12)
    np.testing.assert_allclose(x["joint"],x["extra"])
    for name in live.METHODS:
        ans = live.forecast(d["x"],d["plan"],method=name)
        one = np.concatenate([live.predict(d["x"][i:i+1],d["plan"][i:i+1],method=name)
                              for i in range(32)])
        np.testing.assert_array_equal(ans["controller"][:32],one)
        ok = ans["controller"]>0
        act = ans["controller"][ok]
        assert (ans["win_delta"][ok,act]>0).all() and (ans["alert_delta"][ok,act]<=0).all()
    if (root/"transfer.json").exists():
        transfer = live.read(root/"transfer.json")
        assert transfer["data"]==live.sha(root/"support.npz")
        with np.load(root/"support.npz",allow_pickle=False) as f:
            z = dict(f)
        for name,v in transfer["policies"].items():
            assert stats(z,z["strategy_"+name])==v
        assert render(root)==(root/"review.md").read_text("utf8")
    print("verified all grouped decisions, score identities, fold exclusion and one-car parity")


if __name__=="__main__":
    synthetic()
    if "--self-test" not in sys.argv:
        verify()
