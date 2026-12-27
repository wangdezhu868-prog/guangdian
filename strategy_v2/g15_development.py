"""Post-selection descriptive tables on the stored development folds. No G15 outcomes."""
import numpy as np
from strategy_v2.g15_plan import verify_fit, OUT, ROOT, save, digest, checked
from strategy_v2.g15_live import actions
from strategy_v2.g15_extra import expanded_action


def matrix():
    m,e=verify_fit()
    with np.load(OUT/"oof.npz",allow_pickle=False) as f:
        d=dict(f)
    with np.load(OUT/"extra_oof.npz",allow_pickle=False) as f:
        alt=dict(f)
    a=m["selected"]
    b=e["selected"]
    vis,keep=actions(d["early"],d["late"],d[a["method"]],a["cutoff"])
    extra=expanded_action(alt["eligible"],d["late"],alt[b["method"]+str(int(b["residual"]))],b["cutoff"])
    all_rows=d["keep"]
    groups={"all":all_rows,"standard":d["domain"]==0,"random":d["domain"]==1,
            "red":d["side"]==0,"white":d["side"]==1,"G11":d["old"],"G12":~d["old"]}
    groups.update({"fold_"+str(j):d["board"]%5==j for j in range(5)})
    policies={"keep":keep,"extra":extra}
    result={}
    win=d["win"]
    flags=d["risk"]
    i=np.arange(len(vis))
    for tag,scope in groups.items():
        k=scope&all_rows
        z=result[tag]=dict(n=int(k.sum()),layouts=len(np.unique(d["board"][k])),
             ppo=int(win[k,0].sum()),repeat=int(win[k,1].sum()),vision=int(win[i,vis][k].sum()),
             vis_flags=int(flags[i,vis][k].sum()),candidate={})
        for name,p in policies.items():
            cand=z["candidate"][name]=dict(wins=int(win[i,p][k].sum()),flags=int(flags[i,p][k].sum()))
            for action,mask in (("all",p!=vis),("added",(p==2)&(vis!=2)),("veto",(p!=2)&(vis==2))):
                use=k&mask
                delta=(win[i,p]-win[i,vis])[use]
                risky=(flags[i,p]-flags[i,vis])[use]
                ref=np.where(vis==0,1,vis)
                oth=np.where(p==0,1,p)
                repeat=(win[i,oth]-win[i,ref])[use]
                cand[action]=dict(n=int(use.sum()),gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                          net=int(delta.sum()),risk=int(risky.sum()),repeat=int(repeat.sum()),
                          gain_both=int(((delta>0)&(repeat>0)).sum()),loss_both=int(((delta<0)&(repeat<0)).sum()))
    for key,chosen in (("keep",a),("extra",b)):
        totals=result["all"]["candidate"][key]["all"]
        checked([totals["net"],totals["repeat"]]==chosen["net"],"Development totals")
    return result


if __name__=="__main__":
    z=matrix()
    save(OUT/"development.json",dict(source=digest(ROOT/"g15_development.py"),
         training=digest(OUT/"fit.json"),extra=digest(OUT/"extra.json"),tables=z))
    for k,r in z.items():
        print(k,r["n"],r["ppo"],r["vision"],r["vis_flags"])
        for name,a in r["candidate"].items():
            print(name,a["wins"],a["flags"],[(q,a[q]["n"],a[q]["net"],a[q]["risk"]) for q in ("added","veto","all")])
