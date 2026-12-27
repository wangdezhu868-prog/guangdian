"""Only baseline starts enter the forecast study. Side and home coordinate convention follow G10."""
import numpy as np
from strategy_v2.g14_design import ROOT,OUT,plan,load,sha
from strategy_v2.g8_inputs import vision
from strategy_v2.g10_inputs import encode
from strategy_v2.g9_data import commands
from strategy_v2.pulse_data import join,save

def inputs(active,local,tracks,side,own_prior):
    n=len(side)
    assert active.shape==(n,17) and local.shape==(n,17,28) and tracks.shape==(n,17,32,6)
    assert own_prior.shape==(n,16,2)
    l=[vision(local[:,i],tracks[:,i],side) for i in range(17)]
    frames=[encode(12+i,l[i-1],l[i],tracks[:,i],side,own_prior[:,i-1]) for i in range(1,17)]
    return np.stack([np.stack(frames[t-20:t-12],1) for t in range(20,29)],1)
def batch(folder,name):
    f=folder/(name+".npz")
    sig=load(f.with_suffix(".json"))
    assert sha(f)==sig["digest"]
    with np.load(f,allow_pickle=False) as a:
        board=a["board"]
        n=len(board)
        side=np.arange(n)%2
        if "side" in a:assert (a["side"]==side).all()
        # Other arms never supply labels. Drop a bad base layout as a whole.
        valid=a["valid"][0].astype(bool)
        win=a["winner"][0];active=a["active"][0].astype(bool)
        cmd=a["cmd"][0]
        x=inputs(active[:,:17],a["local"][0,:,:17],a["tracks"][0,:,:17],side,cmd[:,:16,0])
        direction=commands(cmd[None,:,:,1],side)[0]
        direction[~active]=5
        y=np.where(win==side,0,np.where(win==1-side,1,2))
        assert (active[:,1:]<=active[:,:-1]).all()
        ix=np.arange(8,17)
        data=dict(board=board,side=side,x=x,valid=valid,y=y,labels=direction[:,ix[:,None]+np.array([4,8])],
                  active=active[:,ix],opponent=np.arange(n)//96,random=np.full(n,int(name.startswith("random"))))
        assert x.shape==(480,9,8,53) and np.isfinite(x).all()
        assert (np.unique(board)==np.arange(sig["seed"],sig["seed"]+48)).all()
        return data
def collect(part):
    assert load(OUT/"plan.json")==plan()
    groups=("g11","g12") if part=="train" else ("g13/"+part,)
    arrays=[];files={}
    for g in groups:
        folder=ROOT/"results"/g
        if part!="train":
            stamp=load(folder/"verified.json")
            for k,v in stamp["archive"].items():assert sha(folder/k)==v
        for name in (("main","random") if g=="g11" else ("main_A","main_B","random_A","random_B")):
            sample=batch(folder,name)
            arrays.append(sample)
            files[g+"/"+name]=sha(folder/(name+".npz"))
    z=join(arrays)
    bad=np.unique(z["board"][~z["valid"]])
    good=~np.isin(z["board"],bad)
    r,t=np.nonzero(z["active"]&good[:,None])
    data={k:v[r] for k,v in z.items() if k in ("y","board","side","opponent","random")}
    data.update(x=z["x"][r,t],d=z["labels"][r,t],tick=t+20)
    assert (data["x"][:,-1,44]==data["tick"]).all()
    if part=="train":
        held=load(ROOT/"results/g13/plan.json")["seeds"]["main_A"]
        assert not set(data["board"])&set(range(held,held+48))
    else:assert not set(data["board"])&set(load(OUT/"train.json")["boards"])
    return data,files
if __name__=="__main__":
    z,s=collect("train")
    f=OUT/"input.npz"
    np.savez_compressed(f,**z)
    save(OUT/"input.json",dict(source=sha(OUT/"plan.json"),code=sha(ROOT/"g14_data.py"),samples=sha(f),files=s))
    print(len(z["x"]),len(np.unique(z["board"])),np.bincount(z["y"]))
