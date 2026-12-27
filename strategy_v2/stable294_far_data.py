"""Score supervision for the hidden opposing gate, from historical local tapes and referee labels."""
from pathlib import Path
import numpy as np
from strategy_v2.stable294_data import OUT,ROOT,MODEL,ARCHIVES,history,labels,historical,digest,save,read
FOLDER=OUT/"far"
def run():
    FOLDER.mkdir(exist_ok=True)
    p=FOLDER/"label.npz"
    if p.exists():raise FileExistsError(p)
    blocks=[];verify=[]
    for exp,tag in ARCHIVES:
        d=historical(exp,tag)
        for j in (0,1):
            args,ready=history(d,bool(j));_,ok=labels(d,bool(j))
            keep=ready&ok
            a=d["info"][:,0:9:3,2:4].reshape(-1,2) if j else d["mid_info"][:,0,2:4]
            blocks.append(a[keep]);verify.append(args["x"][keep,-1,:4])
        print(exp,tag,flush=True)
    score=np.concatenate(blocks)
    with np.load(MODEL/"fit.npz") as f:
        assert np.array_equal(f["x"][:,-1,:4],np.concatenate(verify))
    assert (score>=0).all() and (np.rint(score)==score).all()
    np.savez_compressed(p,score=score.astype(int))
    save(FOLDER/"labels.json",dict(sha=digest(p),code=digest(Path(__file__)),source=digest(MODEL/"fit.json"),n=len(score),max=int(score.max())))
    print(score.shape,score.max())
if __name__=="__main__":run()
