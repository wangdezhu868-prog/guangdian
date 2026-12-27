"""Check saved CPU alternatives, perturb unused labels, compare optional parent decisions.
Does not load Warp or invoke the GPU; only CPU arrays and source trees are read.
"""
from strategy_v2 import end_alt as exp
from strategy_v2.end_report import strata
import argparse
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

# Bind the dependencies normally loaded by the command-line fit entry point.
exp.np=np
exp.torch=torch
exp.ExtraTreesRegressor=ExtraTreesRegressor
exp.Ridge=Ridge
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def audit(folder,parent=False):
    assert exp.read(exp.ALT/"plan.json")==exp.plan()
    m=exp.read(folder/"report.json")
    assert m["plan"]==exp.digest(exp.ALT/"plan.json")
    assert m["decisions"]==exp.digest(folder/"decisions.npz")
    with np.load(folder/"decisions.npz",allow_pickle=False) as obj:
        log=dict(obj)
    trees=[exp.verify(tag) for tag in exp.DOMAINS]
    for tag in exp.DOMAINS:
        assert m["trees"][tag]==exp.digest(exp.OUT/tag/"tree.pt")
    d={k:np.concatenate([t[k] for t in trees]) for k in trees[0]}
    for key in ("board","side","ok"):
        assert np.array_equal(d[key],log[key])
    board=d["board"]
    split=board%10
    train=(split<7)&d["ok"]
    test=(split>=8)&d["ok"]
    assert not np.intersect1d(board[train],board[test]).size
    assert np.array_equal(log["fold"],board%10000%3)
    w=d["points"]==1
    fixed=list(map(int,np.unravel_index(w[train].sum(0).argmax(),(3,3))))
    assert m["fixed"]==fixed
    wins=dict(read=w[:,0,0],fixed=w[:,fixed[0],fixed[1]])
    i=np.arange(len(board))
    result=dict(source=exp.digest(folder/"report.json"),program=exp.digest(exp.Path(__file__)),
                audit={},layouts_tested=len(np.unique(board[test])),cohort=int(test.sum()))
    for method in exp.METHODS:
        act={k[len(method)+1:]:v for k,v in log.items() if k.startswith(method+"_")}
        a=act["first"]
        children=act["second"]
        assert np.array_equal(act["actual"],children[i,a])
        assert np.isin(act["oof"][train],[0,1,2]).all() and (act["oof"][~train]==-1).all()
        # Invert every eligible validation and holdout result in memory. No model reranking.
        unused=(split>=7)&d["ok"]
        altered=d["points"].copy()
        altered[unused]=1.-altered[unused]
        independent=exp.predict(method,dict(d,points=altered))
        assert independent.keys()==act.keys()
        for k in act:
            np.testing.assert_array_equal(independent[k],act[k])
        # Flip outcomes for every training board of one fold. Its own out-of-fold
        # future decisions must remain unchanged even though the final trees may differ.
        challenge=train&(log["fold"]==0)
        altered[challenge]=1.-altered[challenge]
        changed=exp.predict(method,dict(d,points=altered))
        np.testing.assert_array_equal(changed["oof"][challenge],act["oof"][challenge])
        result["audit"][method]=dict(heldout_roots_flipped=int(unused.sum()),
             changed_actions=0,changed_predictions=0,fold0_roots_flipped=int(challenge.sum()),
             changed_fold0_oof_actions=0)
        wins[method]=w[i,a,act["actual"]]
        print(method,result["audit"][method],flush=True)
    if parent:
        root=exp.OUT/"model"
        fit=exp.read(root/"fit.json")
        assert fit["protocol"]==exp.read(exp.OUT/"plan.json") and not fit["smoke"]
        assert fit["decisions"]==exp.digest(root/"decisions.npz")
        with np.load(root/"decisions.npz",allow_pickle=False) as raw:
            for k in ("board","side","ok"):
                assert np.array_equal(d[k],raw[k])
            assert np.array_equal(raw["win"],w)
            assert np.array_equal(raw["actual"],raw["second"][i,raw["first"]])
            wins["neural"]=w[i,raw["first"],raw["actual"]]
        result["model"]=exp.digest(root/"fit.json")
        result["exploratory_vs_neural"]={}
        for name,outcome in wins.items():
            diff=outcome.astype(int)-wins["neural"].astype(int)
            result["exploratory_vs_neural"][name]=strata(board[test],diff[test],np.ones(test.sum(),bool))
    result["wins"]={}
    for key,score in wins.items():
        result["wins"][key]=int(score[test].sum())
        if key=="neural": continue
        recorded=m["holdout"]["plans"][key]
        assert recorded["wins"]==result["wins"][key]
        for ref in ["read","fixed"]:
            dx=score.astype(int)-wins[ref].astype(int)
            assert recorded["vs_"+ref]["net"]==dx[test].sum()
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=exp.Path,default=exp.ALT)
    cli.add_argument("--model",action="store_true",help="compare existing parent end_net decisions")
    cli.add_argument("--out",type=exp.Path)
    args=cli.parse_args()
    result=audit(args.folder,args.model)
    if args.out: exp.write(args.out,result)
    print(result)
