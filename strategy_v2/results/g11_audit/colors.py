"""Confounding diagnostic after the initial sweep. Do not tune on these results."""
import sys
sys.dont_write_bytecode=True
from recheck import archive,np,digest,Path,checked,save,dump,MODES,OUT,SEEDS,FT,RECORD,RIVALS_
from signals import summarize,bootstrap
from follow import accept


def main():
    d,m,r,source=archive()
    source.update(color_script=digest(Path(__file__)),follow=digest(Path(__file__).with_name("follow.py")))
    i=np.arange(len(d["board"]))
    b=d["board"]
    xy=d["hist"][:,0,-1]
    gap=xy[:,33]
    rows=[]
    out=dict(source=source)
    contrast=[]
    for name in MODES:
        z=m[name]
        a=z["action"]
        seen=gap<100.
        groups=dict(all=np.ones_like(seen),early=(a==2),early_near=(a==2)&seen,early_far=(a==2)&~seen,
                        late=(a==3),upper=(xy[:,20]<0),lower=(xy[:,20]>=0))
        w=d["win"][i,a]
        raw=d["win"][:,0]
        forced=d["win"][:,2]
        delta=w-raw
        board={}
        for key,valid in groups.items():
            for num,tag in enumerate(SEEDS):
                for side,label in enumerate(("red","white")):
                    k=valid&(d["domain"]==num)&(d["side"]==side)&(a>0)
                    by={str(j):int(delta[k&(b==j)].sum()) for j in np.unique(b[k])}
                    board["/".join([key,tag,label])]=by
                    row=dict(mode=name,subset=key,domain=tag,side=label,n=k.sum(),boards=len(by),
                         ppo=raw[k].sum(),repeat=d["win"][k,1].sum(),strategy=w[k].sum(),
                         risk_ppo=d["risk"][k,0].sum(),risk_strategy=d["risk"][k,a[k]].sum(),
                         net=delta[k].sum(),gain=(delta[k]>0).sum(),loss=(delta[k]<0).sum(),
                         lost_late=(k&(delta<0)&(r["gold_time"][0]>8)).sum())
                    rows.append(row)
        candidates={}
        for side,label in enumerate(("red","white")):
            mask=d["side"]==side
            act=np.where(mask,a,0)
            candidates[label]=summarize(d,act,w)
            contrast.append(d["win"][i,act]-raw)
        out[name]=dict(layout_effects=board,side_only=candidates)
    ci,band=bootstrap(d,np.column_stack(contrast))
    out["after_inspection_order"]=["fused red only","fused white only","vision red only","vision white only"]
    out["descriptive_ci_pp"]=ci
    out["within_additional_four_band_pp"]=band
    save("color.json",out)
    dump("colors.csv",rows)
    for row in rows:
        if row["subset"] in ("all","early_near","early_far"):
            print(row["mode"],row["subset"],row["domain"],row["side"],
                 *(row[k] for k in ("n","boards","ppo","repeat","strategy","net","lost_late")))
    print(out["fused"]["layout_effects"]["all/random/white"])
    print(out["vision"]["layout_effects"]["all/random/white"])
    print("Descriptive only",ci)


if __name__=="__main__":
    main()
