"""Causal supervision from the last nine completed Mini archives. Does not read stable294 matches."""
from pathlib import Path
import numpy as np
from strategy_v2.stable294 import OUT,ROOT
from strategy_v2.pulse_data import directions,read,save,join,digest
from strategy_v2 import both294_data as old
MODEL=OUT/"model"
IN=["x","p","h","past","long"]
TARGET=["before","where","pairs","gain","alarm","flows","turn_loss","final"]
OUTPUT=["intent","prior","natural","response","prob_turn","reward","warning","movement","loss_if_turned","wdl"]
ARCHIVES=old.FIT+old.CHECK
def labels(d,late=False):
    n=len(d["side"])
    r=np.repeat(np.arange(n),3) if late else np.arange(n)
    a=np.tile(np.arange(3),n) if late else np.zeros(n,int)
    y,ok=old.targets(d,late)
    # 111: each current action occupies an entire row, there is no later choice.
    if late:y=np.repeat(y,3,axis=1)
    y=y.reshape(len(r),3,3,-1)
    prev=d["mid_cmd"][r,a] if late else d["first_cmd"]
    end=prev[:,-6:].mean(1)
    x,yv=end.T
    before=np.where(x*x+yv*yv<.01,0,np.where(abs(x)>abs(yv),np.where(x>0,1,2),np.where(yv<0,3,4)))
    pre=d["mid_mm"][r,a,-1,:4] if late else d["first_mm"][:,-1,:4]
    s=d["side"][r]
    where=np.stack((np.where(s==0,pre[:,2],3000-pre[:,0]),np.where(s==0,pre[:,3],pre[:,1])-1000),1)*.001
    cmd=d["cmd"][r[:,None],3*a[:,None]+np.arange(3)] if late else d["mid_cmd"]
    v=directions(cmd)
    pairs=5*v[:,0:1]+v[:,1:]
    assert np.array_equal(y[:,:,0,7],(v[:,:,1]!=v[:,:1,1]))
    gain=(y[:,:,:,9]+2).astype("int64")
    final=y[:,:,:,0]*2+y[:,:,:,1]
    assert np.array_equal(final[ok]-final[ok,:1,:1],gain[ok]-2)
    return dict(before=before.astype("int64"),where=where.astype("f"),pairs=pairs.astype("int64"),
          gain=gain,alarm=y[:,:,:,6],flows=y[:,:,:,2:6],turn_loss=y[:,:,:,8],final=final.astype("int64")),ok

def history(d,late=False):
    arg,ok=old.inputs(d,late)
    seq=d["tape"][:,::5]
    arg["long"]=np.repeat(seq,3,axis=0) if late else seq
    return arg,ok

def historical(exp,tag):
    # The manifest is checked by archive() before loading. The previous helper exposes a named field list.
    before=old.FIELDS
    try:
        old.FIELDS=before+("first_cmd","first_mm","mid_mm")
        return old.archive(exp,tag)
    finally:old.FIELDS=before

def generate():
    MODEL.mkdir(exist_ok=True)
    path=MODEL/"fit.npz"
    if path.exists():raise FileExistsError(path)
    packed=[];sources={}
    for exp,tag in ARCHIVES:
        d=historical(exp,tag);counts=[]
        for late in (False,True):
            arg,ready=history(d,late)
            y,valid=labels(d,late)
            keep=ready&valid
            s=dict(**arg,**y,board=np.repeat(d["board"],3 if late else 1))
            assert all(np.isfinite(v[keep]).all() for v in s.values())
            packed.append({k:v[keep] for k,v in s.items()})
            counts.append(int(sum(keep)))
        sources[exp+"/"+tag]=dict(counts=counts,manifest=digest(ROOT/"results"/exp/tag/"manifest.json"))
        print(exp,tag,counts,flush=True)
        del d,s
    total=join(packed);board=total["board"]
    np.savez_compressed(path,**total)
    save(MODEL/"fit.json",dict(files=sources,n=len(board),train=int((board%5!=0).sum()),val=int((board%5==0).sum()),
         boards=np.unique(board).tolist(),code=digest(Path(__file__)),sha=digest(path)))
    print(len(board),len(np.unique(board)))
if __name__=="__main__":generate()
