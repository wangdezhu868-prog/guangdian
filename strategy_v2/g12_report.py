"""One-shot G12 scoring. Shared 48 seed clusters across regimes, colors, opponents and mirrors."""
from pathlib import Path
import csv
import io
import numpy as np
from strategy_v2.g12_plan import (BOOT,BOOT_N,BASE,LAYOUTS,OUT,ROOT,RIVALS_,ARMS,SEEDS,
                                  save,digest,checked,read,select)
from strategy_v2.g12_audit import evaluation


def immutable(path,raw):
    if path.exists():
        checked(path.read_bytes()==raw,"Output changed "+path.name)
    else:
        path.write_bytes(raw)


class Score:
    def __init__(self,d):
        self.d=d
        self.i=np.arange(len(d["board"]))
        self.keep=d["keep"]
        keys,self.ids=np.unique(d["board"],return_inverse=True)
        self.keys=keys
        valid=np.flatnonzero(np.isin(keys,d["board"][self.keep]))
        self.draws=np.zeros((BOOT_N,len(keys)))
        sampled=np.random.default_rng(BOOT).integers(0,len(valid),size=(BOOT_N,len(valid)))
        np.add.at(self.draws,(np.arange(BOOT_N)[:,None],valid[sampled]),1.)
        self.groups=self.strata()

    def strata(self):
        d=self.d
        e={"all":np.ones_like(self.keep)}
        for k,names in (("domain",("main","random")),("orientation",("A","B")),("side",("red","white")),
                        ("opponent",RIVALS_)):
            for i,s in enumerate(names):
                e["op_"+s if k=="opponent" else s]=d[k]==i
        for g in ("main","random",""):
            for m in ("A","B",""):
                for s in ("red","white",""):
                    keys=[v for v in (g,m,s) if v]
                    if len(keys)>=2:
                        e["_".join(keys)]=np.logical_and.reduce([e[v] for v in keys])
        e["random_delay"]=e["random"]&(d["delay"]>0)
        e["random_immediate"]=e["random"]&(d["delay"]==0)
        return e

    def interval(self,delta,mask):
        ix=self.ids[mask]
        counts=np.bincount(ix,minlength=len(self.keys))
        sums=np.bincount(ix,weights=delta[mask],minlength=len(self.keys))
        if not len(ix):
            return None
        num=self.draws@sums
        den=self.draws@counts
        valid=den>0
        vals=100.*num[valid]/den[valid]
        return dict(delta=float(sums.sum()),pp=round(100.*sums.sum()/len(ix),4),
                   ci=np.percentile(vals,[2.5,97.5]).round(4).tolist(),
                   positive_layouts=int((sums>0).sum()),negative_layouts=int((sums<0).sum()),
                   zero_layouts=int(((sums==0)&(counts>0)).sum()),layouts=int((counts>0).sum()))

    def result(self,a):
        i=self.i
        y=self.d["win"][i,a]
        t=self.d["time"][i,a]
        p=self.d["pending"][i,a]
        risk=self.d["risk"][i,a]
        out=np.where(p>0,np.where(t>0,2,3),1-y).astype(int)
        return y,risk,t,out

    def compare(self,a,b=0,full=True):
        y,r,t,out=self.result(a)
        w,f,u,base=self.result(b)
        result={}
        diff=a!=b
        for key,group in self.groups.items():
            if not full and key not in ("all","red","white","main","random","A","B"):
                continue
            k=group&self.keep
            if not k.any():
                continue
            loss=(y<w)&k
            gain=(y>w)&k
            row=result[key]=dict(n=int(k.sum()),requests=int((k&(a>0)).sum()),
             changed=int((k&diff).sum()),early=int((k&(a==2)).sum()),late=int((k&(a==3)).sum()),
             wins=[int(z[k].sum()) for z in (w,y)],risk=[int(z[k].sum()) for z in (f,r)],
             outcomes=np.bincount(out[k],minlength=4).tolist(),gain=int(gain.sum()),loss=int(loss.sum()),
             early_gain=int((gain&(t<=8)).sum()),early_loss=int((loss&(u<=8)).sum()),
             late_gain=int((gain&(t>8)).sum()),late_loss=int((loss&(u>8)).sum()),
             estimate=self.interval(y-w,k))
            if key=="all":
                row["risk_difference"]=self.interval(r-f,k)
                row["late_loss_fate"]=[int((loss&(u>8)&cond).sum()) for cond in (
                   (out==1)&(t<=8),(out==1)&(t>8),out==2,out==3)]
                row["at"]={str(s):[int(((out==j)&(t<=s)&k).sum()) for j in (0,1,2)]+
                         [int((((t>s)|(t==0))&k).sum())] for s in (5,6,8,12,20,60)}
        return result

    def symmetry(self,a):
        # Pair (A red, B white) and (B red, A white) by seed, domain and rival.
        y=self.result(a)[0]-self.d["win"][:,0]
        result={}
        for left,right in (("A_red","B_white"),("B_red","A_white"),("red","white"),
                           ("A","B"),("main","random")):
            first=np.flatnonzero(self.groups[left])
            second=np.flatnonzero(self.groups[right])
            for k in ("board","opponent"):
                checked(np.array_equal(self.d[k][first],self.d[k][second]),"Mismatched paired strata")
            if left!="main":
                checked(np.array_equal(self.d["domain"][first],self.d["domain"][second]),"Domain row order")
            contrast=np.zeros(len(y))
            contrast[first]=y[first]-y[second]
            result[left+"_minus_"+right]=self.interval(contrast,self.groups[left]&self.keep)
        return result


def archive(s,arms):
    d=s.d
    gap=d["hist"][:,0,-1,33]
    pairs=io.StringIO(newline="")
    result={key:s.result(a) for key,a in arms.items()}
    rows=[]
    for j in s.i:
        info=dict(board=d["board"][j],domain=("main","random")[d["domain"][j]],variant="AB"[d["orientation"][j]],
                  side=("red","white")[d["side"][j]],opponent=RIVALS_[d["opponent"][j]],
                  included=int(d["keep"][j]),delay=int(d["delay"][j]),gap_mm=float(gap[j]))
        for key,a in arms.items():
            _,r,t,out=result[key]
            info[key+"_arm"]=ARMS[a[j]]
            info[key+"_outcome"]=("win","loss","both","unscored")[out[j]]
            info[key+"_time"]=round(float(t[j]),6)
            info[key+"_risk"]=int(r[j])
        rows.append(info)
    table=csv.DictWriter(pairs,fieldnames=list(rows[0]))
    table.writeheader()
    table.writerows(rows)
    immutable(OUT/"pairs.csv",pairs.getvalue().encode("utf-8-sig"))
    raw=OUT/"choices.npz"
    records=dict(**arms,**{key:d[key] for key in ("board","side","orientation","domain","keep","opponent")},gap=gap)
    if not raw.exists():
        np.savez_compressed(raw,**records)
    with np.load(raw,allow_pickle=False) as f:
        for key,v in records.items():
            checked(np.array_equal(v,f[key]),"Stored predictions differ "+key)
    return dict(csv=digest(OUT/"pairs.csv"),choices=digest(raw))


def main():
    d,proof=evaluation()
    s=Score(d)
    arms=dict(ppo=np.zeros(len(s.i),int),repeat=np.ones(len(s.i),int),**select(d))
    rec={k:s.compare(a) for k,a in arms.items()}
    mirrors={k:s.symmetry(a) for k,a in arms.items() if k not in ("ppo","repeat")}
    for name in ("vision100","fused100","vision","fused"):
        a=arms[name]
        rec[name+"_vs_repeat_requested"]=s.compare(a,(a!=0).astype(int),False)
        if name.endswith("100"):
            rec[name+"_vs_ungated"]=s.compare(a,arms[name[:-3]])
    rec["fused100_vs_vision100"]=s.compare(arms["fused100"],arms["vision100"])
    primary=rec["vision100"]
    block=primary["all"]
    ok=(proof["kept_layouts"]==LAYOUTS and block["estimate"]["ci"][0]>0 and
        all(primary[t]["estimate"]["delta"]>0 for t in ("main","random","red","white","A","B"))
        and block["risk"][1]<=block["risk"][0] and
        rec["vision100_vs_repeat_requested"]["all"]["estimate"]["delta"]>=0)
    data=dict(design=digest(OUT/"plan.json"),report_code=digest(Path(__file__)),audit_code=digest(ROOT/"g12_audit.py"),
          proof=proof,data=archive(s,arms),primary="vision100",comparisons=rec,symmetry=mirrors,
          eligible_for_review=bool(ok))
    save(OUT/"report.json",data)
    for k,z in rec.items():
        p=z["all"]
        print(k,p["wins"],p["risk"],p["estimate"]["pp"],p["estimate"]["ci"],
              [z[g]["estimate"]["delta"] for g in ("main","random","A","B","red","white")])
    print("confirmed",ok)


if __name__=="__main__":
    main()
