"""G19 read-only two-decision adviser. CPU-only local inputs. No command writes."""
from pathlib import Path
import numpy as np
from strategy_v2.g19_run import OUT,ROOT,TIMES,read,put,sha,LOCK,check
from strategy_v2.g8_live import read_model,predict
from strategy_v2.g7_options import allowed
TRAIN=OUT/"study.json"
CHOICE=OUT/"fit.json"
SEAL=OUT/"holdout.json"
NAMES=("continue","slow","yield")
METHODS=("joint","plain","forest","ridge")
PENALTY=.75
def design():
    files=("g19_data","g19_net","g19_live","g19_fit","g7_fit","g8_fit","g8_live")
    return dict(setup=sha(LOCK),hashes={k:sha(ROOT/(k+".py")) for k in files},
        methods=list(METHODS),seeds=[1903,1907,1913],epochs=24,folds=4,penalty=PENALTY,
        input="6 local frames, 5 preceding own commands, side, previous option and initial history. No future observation, opponent command, role, simulator parameters, raw positions, warning labels or scores.",
        supervision="All 9 terminal paired returns at 3.60s. All 3 terminal returns at 4.80s following each reachable parent. Bonuses only for a real win, warnings as separate paired costs. Neural auxiliary task predicts conditional rival direction in 0.6 and 1.2 seconds.",
        rule="Choose highest net win advantage minus .75 times positive change in risk. Ties follow first index, with continuation at zero. No extra thresholds or later interventions. If stale do not switch.",
        choice="Use four folds by board. For each method take OOF closed-loop decisions with the own parent observation. Maximize net win minus .75 positive extra flags overall, then fewer flag games then fewer requested changes. All models exploratory on old schedules. Compare one chosen policy on new boards to G18 and PPO.")
def seal():
    s=read(SEAL)
    check(s["protocol"]==sha(LOCK) and s["training"]==sha(CHOICE) and read(TRAIN)==design(),"seal mismatch")
    for name,v in s["files"].items():check(sha(ROOT/name)==v,"changed "+name)
    return sha(SEAL)
def tape(obs,cmd):
    x=np.asarray(obs,dtype="f");u=np.asarray(cmd,dtype="f")
    n=len(x)
    if not n or x.shape!=(n,6,28) or u.shape!=(n,5,2):raise ValueError("history shape")
    if not np.isfinite(x).all() or not np.isfinite(u).all():raise ValueError("invalid history")
    return np.concatenate((x,np.pad(u,((0,0),(0,1),(0,0)))),2)
def feed(j,x,early,side,parent):
    side=np.asarray(side);parent=np.asarray(parent)
    n=len(x)
    if j not in (0,1) or side.shape!=(n,) or parent.shape!=(n,) or not np.isin(side,[0,1]).all() or not np.isin(parent,[0,1,2]).all():
        raise ValueError("decision context")
    first=early if j else x
    meta=np.column_stack((side,np.eye(4,dtype="f")[parent.astype(int)+1 if j else np.zeros(n,int)])).astype("f")
    return dict(x=x.astype("f"),early=first.astype("f"),meta=meta)
def flatten(arg):
    return np.column_stack([a.reshape(len(a),-1) for a in (arg["x"],arg["early"],arg["meta"])])
def value(q):
    return q[...,0]-PENALTY*np.maximum(q[...,1],0.)
def best(j,q,x,live):
    n=len(x)
    check(q.shape==(n,9,2) and np.isfinite(q).all(),"value")
    u=value(q[:,:3 if j else 9]).copy()
    u[:,0]=0.
    ready=np.asarray(live,bool)&(x[:,-1,11]>.5)&(x[:,-1,23]<.45)
    opt=np.arange(u.shape[1])//(1 if j else 3)
    u[:,opt==2]=np.where(allowed(x[:,-1])[:,None],u[:,opt==2],-np.inf)
    route=np.where(ready,u.argmax(1),0)
    return route if j else route//3,route
def ort(name):
    import onnxruntime as rt
    opt=rt.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    return rt.InferenceSession(str(OUT/(name+".onnx")),opt,providers=["CPUExecutionProvider"])
def infer(engine,j,arg):
    if isinstance(engine,list):
        z=predict(flatten(arg),engine[j]).reshape(len(arg["x"]),-1,2)
        return np.pad(z,((0,0),(0,9-z.shape[1]),(0,0))),None,None
    return engine.run(None,arg)
class Planner:
    def __init__(self,method=None):
        record=read(CHOICE)
        if record["study"]!=sha(TRAIN):raise ValueError("study")
        self.method=method or record["choice"]
        if self.method not in METHODS:raise ValueError("policy name")
        for name,v in record["weights"].items():
            if sha(OUT/name)!=v:raise ValueError(name)
        self.engine=ort(self.method) if self.method in METHODS[:2] else [read_model(OUT/(self.method+str(j)+".npz")) for j in range(2)]
        self.mind=self.engine if self.method=="joint" else ort("joint")
    def choose(self,j,obs,cmd,side,initial,prior_cmd,previous,valid):
        x=tape(obs,cmd)
        args=feed(j,x,tape(initial,prior_cmd),side,previous)
        return best(j,infer(self.engine,j,args)[0],x,valid)[0]
    def observe(self,t,obs,cmd,side,*,active,early_request,initial=None,initial_cmd=None,previous=None):
        if t not in TIMES or early_request!=20 or not active:raise ValueError("only active after t20 release")
        j=TIMES.index(t)
        x=tape(np.asarray(obs)[None],np.asarray(cmd)[None])
        if j and (initial is None or initial_cmd is None or previous is None):raise ValueError("missing prior")
        first=tape(np.asarray(initial)[None],np.asarray(initial_cmd)[None]) if j else x
        args=feed(j,x,first,np.array([side]),np.array([previous if j else 0]))
        if x[0,-1,11]<.5 or x[0,-1,23]>=.45:return dict(status="stale",recommend=0)
        q,p,h=infer(self.engine,j,args)
        if self.method!="joint":_,p,h=infer(self.mind,j,args)
        a,r=best(j,q,x,[True])
        return dict(status="ok",recommend=int(a[0]),name=NAMES[a[0]],provisional=None if j else int(r[0]%3),
            paired=q[0,:3 if j else 9].tolist(),method=self.method,order=list(NAMES),
            probabilities=p[0].tolist(),active_change=h[0].tolist(),horizons=[.6,1.2],
            directions=["stop","toward_us","toward_them","up","down","ended"],stop_index=0)
