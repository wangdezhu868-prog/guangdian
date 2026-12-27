"""Which pieces differ in the 38 selected outcomes? Geometry rounded to mm at 0.6 s, before settling."""
from strategy_v2.pulse_data import ROOT,save,read,digest
from pathlib import Path
import numpy as np
OUT=ROOT/"results/relay"
def inside(points,c):
    x,y=np.moveaxis(points,-1,0)
    return (y>733.5)&(y<1266.5)&np.where(c==1,(x>33.5)&(x<366.5),(x>2633.5)&(x<2966.5))
def main():
    p=OUT/"random/data.npz"
    assert digest(p)==read(OUT/"report.json")["random"]["proof"]["data"]
    roles=read(OUT/"protocol.json")["roles"]
    with np.load(p,allow_pickle=False) as f:
        d={k:f[k] for k in ("board","role","side","board_mm","color","value","first_board_mm","score","actual")}
    result=[]
    for item in read(OUT/"post.json")["rows"]:
        i,=np.flatnonzero((d["board"]==item["board"])&(d["role"]==roles.index(item["role"]))&(d["side"]==item["side"]))
        a=item["first"]
        b=a*2+1+item["next"]
        assert int(d["actual"][i,b])==item["next"]
        side=int(d["side"][i])
        c=d["color"][i]
        v=d["value"][i]
        q=d["board_mm"][i,[a,b]]
        both=np.concatenate([np.repeat(d["first_board_mm"][i,a,None,-1:],2,0),q],1)[:,:,4:].reshape(2,26,32,2)
        inside_goal=inside(both,c)
        initial=inside_goal[0,0]
        score=np.stack([(inside_goal[:,:,c==1+u]*v[c==1+u]).sum(-1) for u in (side,1-side)],-1)
        diff=[]
        for j in np.flatnonzero(inside_goal[0,-1]!=inside_goal[1,-1]):
            diff.append(dict(index=int(j),own=bool(c[j]==1+side),value=int(v[j]),at105=bool(initial[j]),
                kept=bool(inside_goal[0,-1,j]),switched=bool(inside_goal[1,-1,j]),
                xy105=both[0,0,j].tolist(),keep120=both[0,-1,j].tolist(),switch120=both[1,-1,j].tolist(),
                crossings=[[round(105+.6*int(t+1),1) for t in np.flatnonzero(active[1:]!=active[:-1])] for active in inside_goal[:,:,j]]))
        official=d["score"][i,[a,b]].astype(int)
        assert official.tolist()==[item[k]["score"] for k in ("keep","switch")]
        result.append(dict(board=item["board"],side=side,role=item["role"],first=a,next=item["next"],delta=item["delta"],
                 at105=score[0,0].tolist(),at120=score[:,-1].tolist(),settled=official.tolist(),
                 agree=bool(np.array_equal(official,score[:,-1])),differences=diff))
    save(OUT/"discs.json",dict(post=digest(OUT/"post.json"),source=digest(ROOT/"relay_discs.py"),
          definition="Geometric occupancy, not settled truth. Compare to settled before interpreting.",rows=result))
    print(len(result),sum(z["agree"] for z in result))
if __name__=="__main__":main()
