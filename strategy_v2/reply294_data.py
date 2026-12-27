"""Learn from previous 294 mm trials only. Official score, rival commands and coordinates are labels."""
from pathlib import Path
import numpy as np
from strategy_v2.reply294_trial import OUT,MODEL,LOCK,PREV,SETS,ROOT,read,save,digest
from strategy_v2.pulse_data import join,directions
from strategy_v2.reserve_data import batch

OLD=[("reserve","fit"),("reserve","fixed"),("reserve","noise"),("confirm294","fixed"),("confirm294","noise")]
def histories(d,mid,late):
    # t=96..102 in .6s steps or 102..105 in .3s steps, respectively. Never current stage in prior.
    return (d["tape"][:,-11:],
            np.repeat(d["mid_x"][:,0],3,axis=0))

def location(v,s):
    # World car x,y for the opponent, mapped into our attacking axis and centred vertical metres.
    a=np.asarray(v[...,:4],dtype=np.float32)
    mask=(s==0).reshape((len(s),)+(1,)*(a.ndim-2))
    return np.stack([np.where(mask,a[...,2],3000.-a[...,0])*.001,np.where(mask,a[...,3]-1000.,a[...,1]-1000.)*.001],-1).astype("f")

def sample(d,b,tape,late):
    n=len(b["x"]);s=d["side"];r=b["row"];a=b["action"]
    prev=d["mid_cmd"][r,a] if late else d["first_cmd"]
    v=location(d["mid_mm"][:,:,-1],s)[r,a] if late else location(d["first_mm"][:,-1],s)
    end=prev[:,-6:].mean(1)
    prior=directions(np.concatenate([prev,prev],1)[:,None] if not late else prev[:,None])[:,0,2 if late else 1]
    xy=location((d["mm"] if late else d["mid_mm"])[:,:,[4,9]],s)
    pos=xy[r[:,None],b["ids"]] if late else xy
    # Predict signed gate pressure and any physical movement in paired counterfactuals.
    distance=np.linalg.norm(pos[:,1:]-pos[:,:1],axis=-1)
    dx=pos[:,1:,:,0]-pos[:,:1,:,0]
    signs=np.where(dx>=.15,2,np.where(dx<=-.15,0,1))
    pair=b["pair"][:,1:]
    valid=b["clean"].copy()
    k=[0,1,2]*3 if late else list(range(9))
    z=dict(x=b["x"],p=b["p"],h=b["h"],past=tape,prev=prior,xy=v,vel=end,
        loc=pos,pair=pair,displaced=(distance>=.15).astype("f"),signs=signs,returns=b["returns"][:,k],
        risk=b["risk"][:,k],board=b["board"],clean=valid,role=d["role"][r])
    assert z["loc"].shape==(n,3,2,2) and z["past"].shape==(n,11,58)
    assert (pair[:,0]//5==pair[:,1]//5).all()
    return z
def archive(exp,tag):
    base=ROOT/"results"/exp
    m=read(base/tag/"manifest.json")
    if exp=="whole294":
        for k,v in m["files"].items():assert digest(base/tag/k)==v
        with np.load(base/tag/"prefix.npz",allow_pickle=False) as f:
            start={k:f[k] for k in ("role","board","side","value","color","allocation")}
        with np.load(base/tag/"pass0.npz",allow_pickle=False) as f, np.load(base/tag/"pass1.npz",allow_pickle=False) as g:
            assert np.array_equal(f["first_cmd"][:,0],g["first_cmd"][:,0])
            assert np.array_equal(f["tape"],g["tape"])
            differs=f["first_act"]!=g["first_act"]
            # If both 102 arms did the same thing, keep only the predetermined S arm.
            for j,t in enumerate([f,g]):
                d=read_data(dict(start),t)
                d["ok"]&=(differs|(start["allocation"][j]==0))[:,None]
                yield d
    else:
        p=base/tag/"data.npz"
        assert digest(p)==m["sha"]
        with np.load(p,allow_pickle=False) as f:
            d={k:f[k] for k in ("side","board","role","value","color")}
            yield read_data(d,f)
def read_data(d,z):
    for k in ("tape","first_act","first_cmd","first_mm","mid_act","mid_mm","mid_cmd","mm","cmd","points","risk","score","final","act"):
        d[k]=z[k]
    for prefix in ("mid_",""):
        for k in ("info","tracks","x","stage","position","ready"):d[prefix+k]=z[prefix+k]
    d["ok"]=d["points"]>=0
    return d

def examples(d):
    mid,last=batch(d),batch(d,True)
    before=histories(d,mid,last)
    return [sample(d,b,x,l) for l,(b,x) in enumerate(zip((mid,last),before))]
def main():
    out=MODEL/"learn.npz"
    if out.exists():raise FileExistsError(out)
    data=[];sources=[]
    for exp,tag in OLD+[("whole294","standard"),("whole294","random")]:
        for d in archive(exp,tag):
            counts=[]
            for z in examples(d):
                use=z["clean"]
                data.append({k:v[use] for k,v in z.items() if k!="clean"})
                counts.append(int(use.sum()))
            print(exp,tag,counts,flush=True)
            sources.append(dict(trial=exp+"/"+tag,manifest=digest(ROOT/"results"/exp/tag/"manifest.json"),n=counts))
            del d,z
    b=join(data)
    assert all(np.isfinite(x).all() for x in b.values())
    assert (b["returns"][:,0]==2).all() and np.isin(b["returns"],np.arange(5)).all()
    fit=b["board"]%5!=0
    for s,_,n in SETS.values():assert not set(b["board"])&set(range(s,s+n))
    np.savez_compressed(out,**b)
    save(MODEL/"data.json",dict(source=digest(Path(__file__)),lock=digest(LOCK),sha=digest(out),archives=sources,
        n=len(b["x"]),boards=np.unique(b["board"]).tolist(),train=int(fit.sum()),val=int((~fit).sum())))
    print(len(b["x"]),fit.sum(),len(np.unique(b["board"])))
if __name__=="__main__":main()
