"""Within-state swapped-car estimates for reply vs whole. Requires numpy only."""
from pathlib import Path
import csv,json
import numpy as np
from strategy_v2.reply294_duel_check import BASE,read_verified,read,digest,interval
HERE=BASE.parent/"flip"
def run():
    m,p,d,r,s,b,n,x,ok,keep,total,base=read_verified("match",HERE)
    assert p["pairs"]==[[1,0],[0,1],[0,0],[0,0]] and p["parent"]==digest(BASE/"plan.json")
    assert p["source"]==digest(HERE.parents[2]/"reply294_flip.py")
    assert not set(d["board"])&set(range(read(BASE/"plan.json")["base"],read(BASE/"plan.json")["base"]+read(BASE/"plan.json")["n"]))
    # Column 1 has reply on the OTHER side within the same physical state.
    y=x[keep]
    both=np.stack([y[:,0],1.-y[:,1]],1)
    score=both.mean(1)
    neutral=(y[:,2]+1.-y[:,3])*.5
    ref=y[:,2]
    dep=d["warnings"].sum(-1)-d["base_alert"].sum(-1)[:,None]
    assert (dep[ok]>=0).all()
    def paired(t):return np.stack([t[r,0,s],t[r,1,1-s]],1)[keep]
    def reversed_pair(t):return np.stack([t[r,0,1-s],t[r,1,s]],1)[keep]
    alerts=dep>0
    t=3*d["mid"]+d["late"]
    standard=np.stack([t[r,2,s],t[r,2,1-s]],1)[keep]
    moves=paired(t)!=standard
    other=reversed_pair(t)!=standard[:,::-1]
    risk=(paired(alerts).astype(float)-reversed_pair(alerts)).mean(1)
    eq=np.where(keep)[0]
    assert len(score)==len(eq)
    path=HERE/"swaps.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow("seed copy candidate_side points warnings original_side_points same_role_replay original_actions actions opponent_original opponent_actions".split())
        for j,i in enumerate(eq):
            for arm,c in enumerate((s[i],1-s[i])):
                w.writerow([d["board"][i],s[i],c,both[j,arm],int(dep[i,arm,c]),x[i,2] if not arm else 1.-x[i,2],
                    x[i,3] if not arm else 1.-x[i,3],t[i,2,c],t[i,arm,c],t[i,2,1-c],t[i,arm,1-c]])
    result=dict(archive=m["sha"],plan=m["plan"],seconds=m["seconds"],layouts=int(keep.sum()//2),states=int(keep.sum()),total=n*b,
       valid=int(ok.sum()),direct_games=both.size,win=int((both==1).sum()),draw=int((both==.5).sum()),loss=int((both==0).sum()),
       credit=interval(score),delta=interval(score-.5),same_state_up=int((score>.5).sum()),same_state_down=int((score<.5).sum()),
       duplicate_credit=interval(neutral),different_old_outcomes=int((ref!=y[:,3]).sum()),
       reply_alert=int(paired(alerts).sum()),whole_alert=int(reversed_pair(alerts).sum()),risk_delta=interval(risk),
       changed=int(moves.sum()),rival_changed=int(other.sum()),both_changed=int((moves&other).sum()),csv=digest(path),
       note="Red and white receive reply separately at the same 105s state. Points W1 D0.5 L0 averaged over both assignments per state. Bootstrap draws paired layouts, including both snapshots together. No selection by score or post-105 outcomes.")
    path=HERE/"stats.json"
    if path.exists():assert result==read(path)
    else:path.write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
    print(json.dumps(result))
if __name__=="__main__":run()
