"""Post-hoc diagnosis, never used for training or selection."""
from strategy_v2.relay_protocol import ROOT,OUT,read,save,digest,ROSTER
from strategy_v2.relay_data import checked
from strategy_v2.relay_rules import ARM_INDEX
import numpy as np

def main():
    report=read(OUT/"report.json")
    assert digest(OUT/"predictions.npz")==report["second"]["archive"]
    with np.load(OUT/"predictions.npz",allow_pickle=False) as f:z=dict(f)
    d,_=checked("random")
    common=d["valid"].all(1)&(d["role"]<8)
    r=np.flatnonzero(common&(d["control"]>0))
    a=d["control"][r]
    s=z["selected"][r]
    assert np.array_equal(2*r+a-1,s)
    b=z["relay"][r]
    j=d["actual"][r,b]
    assert np.array_equal(ARM_INDEX[a,j],b)
    cls=z["pair_label"][s]
    altered=(cls//5)!=(cls%5)
    w=d["win"][r,b].astype(int)-d["win"][r,a].astype(int)
    t=d["points"][r,b]-d["points"][r,a]
    yes=j>0
    ix=np.arange(len(r))
    expected=z["val"][s,np.maximum(0,j.astype(int)-1)]
    shifted=z["dir_label"][s,j,1]!=z["dir_label"][s,0,1]
    direction=z["dir_label"][s,0,1]
    forced=z["change"][s,np.maximum(0,j.astype(int)-1),1]
    def count(mask):
        q=np.flatnonzero(yes&mask)
        return dict(n=len(q),flip=int(shifted[q].sum()),plus=int((w[q]>0).sum()),minus=int((w[q]<0).sum()),
            gain=float(t[q].sum()),predicted=float(expected[q].sum()),net=int(w[q].sum()))
    groups=dict(all=count(True),probe=count(a==1),direct=count(a==2),clear=count(j==1),deliver=count(j==2),
        first_changed=count(altered),first_same=count(~altered),second_changed=count(shifted),second_same=count(~shifted),
        high_shift=count(forced>=.5),low_shift=count(forced<.5),early_draw=count(d["draw"][r,a]),late_draw=count(d["draw"][r,b]))
    for x in (1,2):
        for y in (1,2):groups[str(x)+"_"+str(y)]=count((a==x)&(j==y))
    assert groups["all"]["net"]==report["second"]["all"]["effect"]["relay_selective_win"]["net"]
    def outcome(i,k):
        return dict(score=d["score"][r[i],k].astype(int).tolist(),win=bool(d["win"][r[i],k]),draw=bool(d["draw"][r[i],k]))
    rows=[]
    for i in ix[w!=0]:
        rows.append(dict(board=int(d["board"][r[i]]),role=ROSTER[d["role"][r[i]]],side=int(d["side"][r[i]]),
              first=int(a[i]),next=int(j[i]),delta=int(w[i]),estimated=float(expected[i]),
              prior_direction=int(cls[i]//5),actual_direction=int(cls[i]%5),
              next_stay=int(direction[i]),next_changed=int(z["dir_label"][s[i],j[i],1]),predicted_change=float(forced[i]),
              keep=outcome(i,a[i]),switch=outcome(i,b[i])))
    assert len(rows)==groups["all"]["plus"]+groups["all"]["minus"]
    transitions={}
    for x in rows:
        outcome_key=lambda v:'tie' if v["draw"] else ('win' if v["win"] else 'lose')
        k=outcome_key(x["keep"])+"_"+outcome_key(x["switch"])
        transitions[k]=transitions.get(k,0)+1
    save(OUT/"post.json",dict(source=digest(ROOT/"relay_post.py"),report=digest(OUT/"report.json"),
         warning="Post-hoc only. Changed direction at 108 s uses both simulator branches, unavailable in deployment.",
         groups=groups,transitions=transitions,rows=rows))
    print(groups["all"],transitions)
if __name__=="__main__":main()
