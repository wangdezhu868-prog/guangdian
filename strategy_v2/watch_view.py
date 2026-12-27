"""Interactive local counterfactual reviewer for the held-out Mini matches."""
import json
from strategy_v2.watch_report import check,read,OUT,LOCK,digest
from strategy_v2.watch_data import join
from strategy_v2.watch_collect import RIVALS
import numpy as np
def data():
    audit=read(OUT/"audit.json")
    assert audit["plan"]==digest(LOCK)
    groups=[]
    for tag in ("verify","dr"):
        d,info=check(tag)
        assert info["manifest"]==audit[tag]["manifest"] and info["gold"]==audit[tag]["gold"]
        groups.append(d)
    d=join(*groups)
    with np.load(OUT/"effect"/"estimates.npz",allow_pickle=False) as z:
        p,y=z["p"],z["y"]
    assert read(OUT/"effect"/"audit.json")["valid_checksum"]==digest(OUT/"audit.json")
    assert len(p)==len(y)==len(d["x"])
    records=[]
    use=d["eligible"]&d["valid"].all(1)&(d["role"]<len(RIVALS))
    for i in np.flatnonzero(use):
        def at(k):return d[k][i]
        def rd(x):return x.round(4).astype(float).round(4).tolist()
        records.append(dict(board=int(at("board")),role=RIVALS[at("role")],side=int(at("side")),
            state=rd(at("base")[2:4]),origin=rd(at("base")[:2]),
            margin=rd(at("old")),p=rd(at("p_status")),s=at("score").tolist(),
            event=rd(p[i]),observed=y[i].tolist(),
            raw=at("outcome").tolist(),w=at("win").astype(int).tolist(),
            alert=at("alerts").astype(int).tolist(),opt=at("option").tolist(),
            veto=int(at("veto")),swing=int(at("swing")),second=int(at("second_actions")),
            path=rd(at("trajectory")[:,:,:4]),heading=at("direction").tolist(),
            d=at("p_motion").argmax(-1).tolist(),turn=rd(at("p_turn")),risk=rd(at("p_risk")),
            seq=at("sequence")[:,::5].tolist(),status=int(at("status")[-1])))
    z=audit["both"]["triggered"]
    assert len(records)==z["n"]
    for j,k in enumerate(("read","probe","direct","repeat","replan")):
        assert sum(r["w"][j] for r in records)==z["plans"][k]["win"]
    return records

def main():
    scenes=data()
    html=(OUT.parents[1]/"watch_review.html").read_text("utf8")
    html=html.replace("/*EXAMPLES*/",json.dumps(scenes,ensure_ascii=False,separators=(",",":")))
    (OUT/"review.html").write_text(html,"utf8")
    print(len(scenes),len(html))
if __name__=="__main__":main()
