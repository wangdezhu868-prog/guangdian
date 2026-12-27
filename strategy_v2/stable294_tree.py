"""Depth-2 welfare tree for leaving or keeping the goal. Offline exploratory comparator only.
Implements the reward-matrix search in grf-labs/policytree (no R dependency).
Only the incumbent controller and local observations are used in predict(). Units are mm and points.
"""
import sys
import numpy as np
from strategy_v2.stable294_data import OUT,ROOT,digest,read,save
from strategy_v2.both294_data import archive,inputs,FIT,CHECK
from strategy_v2.reserve_backward import design,restore,select,infer
PAPER="https://github.com/grf-labs/policytree"
FILE=OUT/"guard.json"
ACTIONS=("whole","continue","clear","deliver")
SOURCES=(FIT+CHECK)[1:]
def columns(arg,old):
    x=arg["x"];p=arg["p"];h=arg["h"]
    cur=x[:,-1]
    me=3000*cur[:,0];oy=abs(cur[:,3]*1000);my=abs(cur[:,1]*1000);ox=cur[:,2]*3000
    pin=p[:,:,13]>.5
    ours=(p[:,:,4]>.5)&(p[:,:,11]>.5)&pin
    theirs=(p[:,:,4]<-.5)&(p[:,:,12]>.5)&pin
    val=p[:,:,5]*10
    counts=(ours*val).sum(1)-(theirs*val).sum(1)
    cols={}
    def cuts(key,v,tt):
        for t in tt:cols[key+" <= "+str(t)]=v<=t
    cuts("me_x_mm",me,[480,920,1500,2080])
    cuts("abs_me_y_mm",my,[260,540])
    cuts("rival_x_mm",ox,[480,920,1500,1640,2080,2480])
    cuts("abs_rival_y_mm",oy,[260,380,580])
    cuts("rival_dx_3s_mm",ox-3000*x[:,0,2],[-370,-150,150,370])
    cuts("visible_home_lead",counts,[-3.5,-.5,.5,3.5])
    cuts("visible_theirs",(theirs*val).sum(1),[.5,3.5])
    cuts("visible_ours",(ours*val).sum(1),[.5,3.5])
    cuts("local_balance",cur[:,18]*20,[-3.5,-1.5,-.5,.5,1.5,3.5])
    cuts("estimated_margin",cur[:,12]-cur[:,13],[-.32,-.14,0,.14,.32])
    cuts("own_score_estimate",cur[:,10]*20,[1.65,2.,4.])
    cuts("rival_score_estimate",cur[:,11]*20,[1.65,2.,4.])
    cols["bank_stage"]=h[:,8]>.5
    cols["at_home"]=(me<480)&(my<=260)
    cols["guarding_rival"]=(ox>=2080)&(oy<580)
    cols["threat"]=(ox<920)&(oy<540)
    cols["already_clearing"]=h[:,5]>.5
    for i,k in enumerate(ACTIONS[1:]):cols["old_"+k]=old==i
    return cols

def fit(cols,payoff,min_leaf=256):
    """Exact on this finite set of binary tests, permitting unsplit leaves.
    Joint split counts and welfare computed once. Utilities are integer fortieths.
    """
    keys=list(cols);splits=np.stack(list(cols.values()),1).astype(float)
    y=np.column_stack((payoff,np.ones(len(payoff))))
    if not np.isfinite(y).all() or not np.all(y==np.rint(y)):raise ValueError("integer rewards")
    both=np.stack([splits.T@(splits*v[:,None]) for v in y.T],-1)
    u=splits.T@y; total=y.sum(0)
    def leaf(v):
        a=int(v[:-1].argmax())
        return dict(action=ACTIONS[a],gain40=int(v[a]),n=int(v[-1]))
    def branch(v,l,r):
        scores=l[:,:-1].max(1)+r[:,:-1].max(1)
        viable=(np.minimum(l[:,-1],r[:,-1])>=min_leaf)
        scores[~viable]=-np.inf
        best=leaf(v);ix=int(scores.argmax())
        if scores[ix]<=best["gain40"]:return best
        return dict(test=keys[ix],yes=leaf(l[ix]),no=leaf(r[ix]),n=int(v[-1]),gain40=int(scores[ix]))
    tree=branch(total,u,total-u)
    for k,name in enumerate(keys):
        if min(u[k,-1],total[-1]-u[k,-1])<min_leaf:continue
        a=branch(u[k],both[k],u[k]-both[k])
        b=branch(total-u[k],u-both[k],total-u-u[k]+both[k])
        score=a["gain40"]+b["gain40"]
        if score>tree["gain40"]:tree=dict(test=name,yes=a,no=b,n=len(payoff),gain40=score)
    return tree
def predict(cols,old,fresh,tree):
    def lookup(node):
        if "action" in node:
            a=ACTIONS.index(node["action"])
            return old if not a else np.full_like(old,a-1)
        return np.where(cols[node["test"]],lookup(node["yes"]),lookup(node["no"]))
    return np.where(fresh,lookup(tree),0)
def extract(d):
    for late in (False,True):
        arg,ready=inputs(d,late)
        old=select(infer(design(arg),restore("late" if late else "greedy")),ready)
        yield columns(arg,old),old,ready
def learn_data(d):
    (ca,a,ra),(cb,b,rb)=list(extract(d))
    n=len(a);i=np.arange(n)
    paths=3*np.arange(3)+b.reshape(n,3)
    cond=d["points"][:,:9].reshape(3*n,3)
    valid=(cond>=0).all(1)
    quality=20*np.rint(2*cond).astype(int)
    # warning since 105, comparing the same 111 policy for all three 105 options
    alarm=(d["risk"][:,:9]>d["mid_info"][:,0:1,4:7]).any(-1)
    a_score=(quality.reshape(n,9)-6*alarm)[i[:,None],paths]
    alarm_b=(d["risk"][:,:9].reshape(3*n,3,3)>d["info"][:,0:9:3,4:7].reshape(3*n,1,3)).any(-1)
    b_score=quality-6*alarm_b
    def mat(c,o,z,ok):
        g=z-z[np.arange(len(z)),o,None]-(o[:,None]!=np.arange(3))
        return ({k:v[ok] for k,v in c.items()},np.column_stack((np.zeros(ok.sum(),int),g[ok])))
    return mat(ca,a,a_score,ra&valid.reshape(n,3).all(1)),mat(cb,b,b_score,rb&valid&((np.arange(3*n)%3==0)|(d["mid_act"].reshape(-1)>0)))
def train():
    if FILE.exists():raise FileExistsError(FILE)
    pairs=[];sources={};ids=set()
    for exp,tag in SOURCES:
        d=archive(exp,tag)
        pairs.append(learn_data(d))
        ids.update(map(int,d["board"]))
        sources[exp+"/"+tag]=digest(ROOT/"results"/exp/tag/"manifest.json")
        print(exp,tag,flush=True)
    trees=[]
    for j in (0,1):
        c={k:np.concatenate([t[j][0][k] for t in pairs]) for k in pairs[0][j][0]}
        g=np.concatenate([t[j][1] for t in pairs]);tree=fit(c,g)
        print(tree,flush=True)
        trees.append(tree)
    save(FILE,dict(code=digest(ROOT/"stable294_tree.py"),method=PAPER,trees=trees,source=sources,boards=sorted(ids),
        study="exploratory. Keep 111 whole when fitting 105. Compare 105 only, 111 only, and both on previously locked new matches. No automatic promotion."))
if __name__=="__main__":train()
