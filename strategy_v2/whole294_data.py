"""Build supervised paired branches from previous experiments, never from whole294."""
import numpy as np
from strategy_v2.reserve_data import batch
from strategy_v2.pulse_data import join,ROOT,save,read,digest
OUT=ROOT/"results/whole294"
F=OUT/"model"
FILES=[("reserve","fit"),("reserve","fixed"),("reserve","noise"),("confirm294","fixed"),("confirm294","noise")]
def samples(d,late):
    b=batch(d,late)
    n=len(d["board"]);r=b["row"];p=b["action"]
    pos=d["mm" if late else "mid_mm"][:,:,4,:4].astype(float).reshape(n,-1,2,2)
    alt=b["ids"] if late else np.broadcast_to(np.arange(3),(n,3))
    loc=pos[r[:,None],alt,1-d["side"][r,None]]
    moved=np.linalg.norm(loc-loc[:,:1],axis=-1)
    assert not (moved[:,0]>0).any()
    ind=[1,2] if late else [3,6]
    y=dict(dist=moved[:,1:].astype("f"),outcome=b["returns"][:,ind].astype(int),
           danger=b["risk"][:,[0]+ind],scores=b["score"][:,[0]+ind],
           **{k:b[k] for k in ("x","p","h","board","pair")})
    return {k:v[b["clean"]] for k,v in y.items()}
def readold(exp,key):
    q=ROOT/"results"/exp
    f=q/key/"data.npz"
    sig=read(q/"data.json")["proof"] if key=="fit" else read(q/"report.json")[key]["proof"]
    assert digest(f)==sig["sample"]==read(f.with_name("manifest.json"))["sha"]
    with np.load(f,allow_pickle=False) as h:
        d={k:h[k] for k in ("board","role","side","points","value","color","first_act","first_stage","first_fresh",
            "score","risk","final","mid_act","cmd","mm","mid_cmd","mid_mm","act")}
        for prefix in ("mid_",""):
            for name in ("position","x","tracks","stage","info","ready"):d[prefix+name]=h[prefix+name]
    d["ok"]=d["points"]>=0.
    assert int(d["ok"].sum())==sig["valid"]
    return d,sig["sample"]
def main():
    F.mkdir(exist_ok=True)
    if (F/"archive.json").exists():raise FileExistsError(F)
    tables=[];meta=[]
    for exp,k in FILES:
        d,sha=readold(exp,k)
        obs=[samples(d,l) for l in (False,True)]
        info=dict(source=exp+"/"+k,digest=sha,n=[len(v["board"]) for v in obs])
        print(info,flush=True);meta.append(info);tables+=obs
        del d
    z=join(tables)
    assert np.isin(z["outcome"],np.arange(5)).all()
    assert not (z["pair"][:,0]//5!=z["pair"][:,0]%5).any()
    assert (z["pair"]//5==z["pair"][:,:1]//5).all()
    for s,_,n in read(OUT/"protocol.json")["sets"].values():assert not set(z["board"])&set(range(s,s+n))
    f=F/"learn.npz"
    np.savez_compressed(f,**z)
    save(F/"archive.json",dict(sha=digest(f),files=meta,code=digest(ROOT/"whole294_data.py"),
         boards=len(np.unique(z["board"])),cases=len(z["board"])))
if __name__=="__main__":main()
