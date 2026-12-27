"""G19. Recreate shared prefixes by deterministic replay. No reset to a pose."""
from pathlib import Path
import os,sys,subprocess,time
import numpy as np
from strategy_v2.g18_data import ROOT,OUT as G18,join,sha,check,put,read
from strategy_v2.g18_run import KEEP,seal as parent
OUT=G18.parent/"g19"
OLD=G18.parent/"fuse294_gold"
LOCK=OUT/"protocol.json"
TIMES=(24,32)
TAGS=("fixed","noise")
SEEDS=(51210000,51220000)
LAYOUTS=96
ARMS=("00","01","02","10","11","12","20","21","22","again")
ROLES=("buzzer","br3","ppo","raid","br2","shadow","mirror","defender")
def protocol():
    sources={}
    for folder in (G18,OLD):
        for tag in TAGS:
            path=folder/(tag+"_g18.npz")
            check(sha(path)==read(path.with_suffix(".json"))["digest"],"source changed")
            sources[path.relative_to(ROOT).as_posix()]=sha(path)
    return dict(parent=parent(),inputs=sources,files={f:sha(ROOT/(f+".py")) for f in ("g19_run","g19_gpu","g7_options","g18_gpu","g18_live","skills","mini_kernels")},
        actions=["continue","cap 325 mm/s, at most four ticks, preserve 380 mm/s or slower","G7 escape away with original 380 mm/s lateral primitive for two ticks; keep native avoidance and pose bounds"],
        times=list(TIMES),train=list(ARMS),seed=list(SEEDS),layouts=LAYOUTS,roles=list(KEEP),
        selection="Previously observed G18 early changes, only four distinct controllers and both colors; re-simulate full match from initial state. Require same reset, trajectory, score and warnings before using any source results together. Training archive scoped to actual new branches, no graft.",
        outcome="Paired full gold from first move. Use only a recorded early G18 change. No t24 fallback if early change was vetoed. At t24 and t32 separately, choose one of three options. Activity, fresh readings and motion executor limiting mandatory. A no-op counts. Per-tick sensors before command; never rival command, contact, future or terminal data as input.",
        replay="A fourth schedule label again repeats one of nine paths cycling across boards. Full states, commands, input, actions, scores and warning counts compared. Duplicate is not another observation. Include all 9 from each complete healthy board/role/side tuple.")
def lock():
    check(read(LOCK)==protocol(),"G19 experiment changed")
    return sha(LOCK)
def rows(tag,train):
    if train:
        data=[]
        for j,folder in enumerate((G18,OLD)):
            with np.load(folder/(tag+"_g18.npz")) as z:
                keep=z["route"]==20
                if j:keep&=np.isin(z["role"],[1,2,3,4])
                idx=np.flatnonzero(keep)
                role=z["role"][idx]
                if j:role=np.array([KEEP.index(ROLES[i]) for i in role])
                data.append(dict(side=z["side"][idx],role=role,board=z["board"][idx],src=np.full(len(idx),j),idx=idx))
        d=join(data)
    else:
        n=LAYOUTS
        i=np.arange(n*8)
        d=dict(side=i%2,role=i//(n*2),board=SEEDS[TAGS.index(tag)]+i//2%n,src=np.full(len(i),-1),idx=i)
    check(len(np.unique(np.column_stack([d[k] for k in ("side","role","board")]),axis=0))==len(d["board"]),"duplicate")
    return d
def request(tag,key,d):
    if key=="again":a=np.unique(d["board"],return_inverse=True)[1]%9
    else:a=np.full(len(d["side"]),int(key[0])*3+int(key[1]))
    return np.column_stack((a//3,a%3)).astype("i1")
def archive(tag,key,train=True):
    return OUT/("fit" if train else "test")/tag/(key+".npz")
def load(tag,key,train=True):
    path=archive(tag,key,train)
    stamp=read(path.with_suffix(".json"))
    check(sha(path)==stamp["raw"] and stamp["setup"]==sha(LOCK),"raw data changed")
    with np.load(path) as z:return dict(z)
def main():
    op=sys.argv[1]
    if op=="lock":
        OUT.mkdir(exist_ok=True)
        put(LOCK,protocol())
        print(lock(),[(tag,len(rows(tag,True)["board"])) for tag in TAGS])
        return
    lock()
    assert op in ("train","test","probe")
    for tag in TAGS:
        args=[sys.executable,"-B","-u","-m","strategy_v2.g19_gpu",op,tag]
        subprocess.run(args,cwd=ROOT.parent,env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
              OPENBLAS_NUM_THREADS="2",PYTHONUTF8="1"),check=True)
if __name__=="__main__":main()
