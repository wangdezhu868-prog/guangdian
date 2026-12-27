"""NumPy audit of all four predeclared swapped-car challenges, including repeats and health."""
from pathlib import Path
import sys,json,csv
import numpy as np
from strategy_v2.reply294_duel_check import read_verified,read,digest,interval
ROOT=Path(__file__).resolve().parent
HERE=ROOT/"results/stable294/swap"
def run(name="match"):
    m,p,d,r,s,b,n,x,ok,keep,total,base=read_verified(name,HERE)
    assert p["pairs"]==[[1,0],[0,1],[2,0],[0,2],[3,0],[0,3],[4,0],[0,4],[0,0],[0,0]]
    assert p["source"]==digest(ROOT/"stable294_swap.py") and p["verifier"]==digest(ROOT/"stable294_swap_check.py")
    assert p["engine"]==read(HERE.parent/"design.json")["engine"]
    assert p["weights"]==digest(HERE.parent/"model/history.onnx")
    assert not set(d["board"])&set(read(HERE.parent/"model/fit.json")["boards"])
    dep=d["warnings"].sum(-1)-d["base_alert"].sum(-1)[:,None]
    assert (dep[ok]>=0).all()
    replay={}
    for k in ("mid","late","mid_actions","late_actions","cmd","pos","adjust","score","warnings","final","points","health","winner","settled"):
        replay[k]=int(np.any((d[k][:,-1]!=d[k][:,-2]).reshape(n,-1),axis=1).sum())
    z=3*d["mid"]+d["late"]
    a=dep>0
    kept=np.flatnonzero(keep)
    ref=np.stack([z[r,8,s],z[r,8,1-s]],1)[keep]
    def audit_pair(j,key,w):
        def pair(t):return np.stack([t[r,j,s],t[r,j+1,1-s]],1)[keep]
        def reverse(t):return np.stack([t[r,j,1-s],t[r,j+1,s]],1)[keep]
        pts=np.stack([x[:,j],1.-x[:,j+1]],1)[keep]
        average=pts.mean(1)
        prop=pair(z)
        reply=reverse(z)
        moved=prop!=ref
        responded=reply!=ref[:,::-1]
        mid=prop//3!=ref//3
        # Same snapshot and inputs on the whole side before either intervention.
        assert not np.any(reply//3!=ref[:,::-1]//3)
        if not any(replay.values()):
            assert not (responded&~mid).any()
            baseline=np.stack([x[:,8],1.-x[:,8]],1)[keep]
            assert np.array_equal(baseline[~moved],pts[~moved])
        for i,row in enumerate(kept):
            for h,c in enumerate((s[row],1-s[row])):
                w.writerow([key,d["board"][row],s[row],c,pts[i,h],int(dep[row,j+h,c]),int(dep[row,j+h,1-c]),
                   ref[i,h],prop[i,h],ref[i,1-h],reply[i,h]])
        return dict(games=int(pts.size),w=int((pts==1.).sum()),d=int((pts==.5).sum()),l=int((pts==0.).sum()),
               credit=interval(average),delta=interval(average-.5),up=int((average>.5).sum()),down=int((average<.5).sum()),
               changed=int(moved.sum()),changed_105=int(mid.sum()),rival_switched_111=int(responded.sum()),
               alerts=int(pair(a).sum()),other_alerts=int(reverse(a).sum()),
               alert_delta=interval((pair(a).astype(float)-reverse(a)).mean(1)))
    path=HERE/(name+"_swaps.csv")
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f);w.writerow("method layout copy side points warnings rival_warnings original path other_original other_path".split())
        result={k:audit_pair(2*j,k,w) for j,k in enumerate(p["actors"][1:])}
    res=dict(archive=m["sha"],plan=m["plan"],seconds=m["seconds"],layouts=int(keep.sum()//2),states=int(keep.sum()),
       total=n*b,valid=int(ok.sum()),replay=replay,clean=not any(replay.values()),results=result,csv=digest(path))
    dest=HERE/(name+"_audit.json")
    if dest.exists():assert read(dest)==res
    else:dest.write_text(json.dumps(res,indent=2,allow_nan=False),"utf8")
    print(res["clean"],res["layouts"],{k:z["delta"] for k,z in result.items()})
if __name__=="__main__":run(sys.argv[1] if len(sys.argv)>1 else "match")
