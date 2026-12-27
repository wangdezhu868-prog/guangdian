"""CPU-only negative tests for pairing, tie weighting and the independent verifier."""
import numpy as np

from strategy_v2 import rematch294_trial as trial
from strategy_v2.rematch294_score import outcomes,results
from strategy_v2.rematch294_eval import compact
from strategy_v2.rematch294_recheck import verify,SEAL
from strategy_v2.rematch294_report import render,cases,csvtext
from strategy_v2.shift294_check import fixture


def exercise(tag):
    with trial.use("play"):
        d,g = fixture()
        d.update(trial.base.layout(tag))
    n,m = 576,384
    x = d["x"][:,0,0]
    x[:,:,20] = (30.+np.arange(11)*.6)[None]/120.
    x[0,:,6] = 1
    x[0,:,37] = .5
    x[0,:,12] = .5
    d["origin"] = np.zeros((n,9),"f")
    d["score"] = d["score"].astype(int)
    g["board"] = d["board"][:m]+800000
    g["peaks"] = np.zeros(3,int)
    g["overflow"] = np.zeros(m,int)
    h = {k:v.copy() for k,v in g.items()}
    h["board"] += 800000
    h["winner"] = 1-g["winner"]
    h["foul_counts"][:] = 0
    cart = np.zeros(n,int)
    cart[0] = 2
    # First sample is a regular win on CART only. No need to look up a gold.
    d["regular"][0,1] = d["side"][0]
    d["score"][0,1,0] = 5
    d["action"][0,1,0] = 3
    d["proposed"][0,:,0,1] = 3
    # Regular and gold both have alerts on the second sample. Still one alert game.
    d["risk"][1,:,0] = 1
    d["fouls"][1,:,1,0] = 1
    proof = dict(valid=n*4,regulation=n*4,verified=n,invalid_both=0,raw_equal=n,
                 replay_by_policy=[192]*3,gold_invalid=0,sources=["fixture"]*3,seconds=0.)
    a = compact(d,g,h,cart,np.zeros(n,bool),proof["sources"])
    z = outcomes(a)
    assert z["win"][0,0]==.5 and z["win"][0,1]==1.
    assert z["alert"][0,0]==.5 and z["alert"][0,1]==0.
    assert (z["alert"][1]==1.).all() and (z["events"][1,:,0]==1.5).all()
    assert not z["alert"][m:].any()
    altered = dict(a,gold_health=a["gold_health"].copy())
    altered["gold_health"][0,1] = 4
    bad = outcomes(altered)
    assert not bad["valid"][0,0] and bad["valid"][0,1]
    assert bad["regular"][0,0]
    return a,z,proof


def main():
    data = {"seal":np.array(SEAL)}
    groups,proof,records = {},{},{}
    for tag in trial.SETS:
        records[tag],groups[tag],proof[tag] = exercise(tag)
        data.update({tag+"_"+k:v for k,v in records[tag].items()})
    report = results(groups)
    report.update(proof=proof,protocol=SEAL)
    assert report["primary"]["n"]==768 and report["selfplay"]["n"]==384
    assert report["primary"]["contrast"]["cart36"]["net_wins"]==1.
    assert report["coins"][0]["contrast"]["cart36"]["net_wins"]==0.
    assert report["coins"][1]["contrast"]["cart36"]["net_wins"]==2.
    verify(data,report)
    assert "CART" in render(report,records,groups)
    assert "61010000" in cases(report,records,groups)
    assert len(csvtext(records,groups).splitlines())==1153
    for key,idx in (("fixed_gold_board",(0,1)),("noise_risk",(0,1,1)),
                    ("fixed_score",(0,1,1)),("noise_gold_winner",(0,1))):
        corrupt = dict(data)
        corrupt[key] = data[key].copy()
        corrupt[key][idx] += 8
        try:
            verify(corrupt,report)
        except ValueError:
            continue
        raise ValueError("accepted wrong "+key)
    print("rematch294 verified weighted wins, overlapping alerts, invalid gold, grouping, evidence corruption")


if __name__=="__main__":
    main()
