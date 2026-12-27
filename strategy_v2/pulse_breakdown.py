"""Exploratory subgroup accounting after confirmation. No new independent trials here."""
from strategy_v2.pulse_data import OUT,ROOT,read,save,digest
import numpy as np
def main():
    result={"post_selection":True,"script":digest(ROOT/"pulse_breakdown.py"),
      "scope":"External full pairs: old 102 s gate stays, tree proposes an intervention. All groups identified after reviewing the data."}
    for tag in ("main","noise","confirm"):
        p=OUT/tag
        assert digest(p/"data.npz")==read(p/"manifest.json")["sha"]
        if tag!="confirm":
            with np.load(p/"selected.npz",allow_pickle=False) as f:
                ok=f["valid"].all((1,2))&(f["role"]<8)&(f["pol_old"]==0)
                action=f["pol_tree"]
                w=f["win"][:,0]
                alert=f["alert"][:,0]
            names=["old","tree","old_replay"]
            risk_since=78
        else:
            with np.load(p/"data.npz",allow_pickle=False) as f:
                ok=(f["points"]>=0).all(1)&(f["act"][:,1]==0)
                action=f["act"][:,2]
                gold=read(p/"confirm_gold.json")["result"]
                assert all(gold["valid"])
                score=f["score"]
                w=(score[:,:,0]>score[:,:,1])|((score[:,:,0]==score[:,:,1])&(f["side"]==np.array(gold["winner"]))[:,None])
                alert=(f["risk"]>f["base"][:,:,4:7]).any(-1)
            names=["old","tree","tree_replay"]
            risk_since=102
        data=result[tag]=dict(order=names,risk_since=risk_since)
        for j,k in ((1,"probe"),(2,"direct")):
            mask=ok&(action==j)
            cols=[1,2,3] if tag=="confirm" else [0,j,3]
            data[k]=dict(n=int(mask.sum()),wins=w[mask][:,cols].sum(0).tolist(),
                warnings=alert[mask][:,cols].sum(0).tolist())
    save(OUT/"breakdown.json",result)
    print(result)
if __name__=="__main__":main()
