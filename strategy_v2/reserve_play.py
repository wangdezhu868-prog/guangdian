"""Select the second and third moves using only on-branch observations. No outcome access."""
import numpy as np
from strategy_v2.reserve_inputs import KEYS,decide
from strategy_v2.reserve_live import Predictor
from strategy_v2.reserve_tree import predict,design,weights,action
from strategy_v2.pulse_live import Pulse
from strategy_v2.relay_live import Reaction
from strategy_v2.relay_rules import prior,align,choose
from strategy_v2.pulse_data import ROOT

MODES=("reserve","commit","single","late","clear_only","plain","raw")
def replay102(tape,window,first,legal):
    # Exactly the preceding controller, using only the actual 102 s branch.
    q=np.flatnonzero(first>0)
    step=np.zeros(len(first),int)
    if not len(q):return step
    prev=ROOT/"results"
    pulse=Pulse(prev/"pulse/model")
    net=Reaction(prev/"relay/model")
    for i in np.array_split(q,(len(q)+95)//96):
        y,w=pulse.forecast(tape[i])
        x=align(window[i],prior(y,w,first[i]))
        step[i]=choose(net.infer(x),legal[i])[0]
    return step
def forecast(model,batch):
    indices=np.arange(len(batch["x"]))
    return tuple(np.concatenate(k) for k in zip(*(model.run(*(batch[a][i] for a in ("x","p","h")))
                for i in np.array_split(indices,(len(indices)+127)//128))))
def tree(batch,key,folder):
    data=design(batch)
    forest=weights(key,folder)
    return np.concatenate([predict(x,forest) for x in np.array_split(data,1+len(data)//200)])
def combine(request,legal,second,lock=False):
    row=np.arange(len(request))
    assert legal.shape==second.shape==(len(row)*3,)
    mid=request//3
    s=3*row+mid
    end=np.where(legal[s],request%3 if lock else second[s],0)
    return 3*mid+end
def play(modeldir,tape,first,mid,last):
    net=Predictor(modeldir)
    u=forecast(net,mid)
    v=forecast(net,last)
    f=mid["legal"]
    g=last["legal"]
    tm=tree(mid,"mid",modeldir)
    tl=tree(last,"late",modeldir)
    assert len(g)==3*len(f)
    assert np.array_equal(last["row"],np.arange(len(g))//3) and np.array_equal(last["action"],np.arange(len(g))%3)
    z=np.zeros_like(first,dtype=int)
    plans=dict(selective=z,repeat=z+9)
    info=dict()
    for m in MODES:
        a,qa=decide(u,f,False,m)
        b,qb=decide(v,g,True,m)
        plans[m]=combine(a,g,b,m=="commit")
        if m=="reserve":info.update(request=a,midval=qa,lateval=qb[:,:3],nextmove=b)
    plans["tree"]=combine(action(tm,f),g,action(tl,g))
    old=replay102(tape,mid["x"][:,:,:58],first,f)
    plans["relay"]=3*old
    plans["no_delivery"]=3*np.where(old==2,0,old)
    plans["clear"]=3*f.astype(int)
    plans["deliver"]=6*f.astype(int)
    plans["late_clear"]=g[::3].astype(int)
    plans["late_deliver"]=2*g[::3].astype(int)
    assert np.array_equal(plans["reserve"]//3,plans["commit"]//3)
    for k,a in plans.items():
        assert np.isin(a,np.arange(10)).all()
        if k=="repeat":continue
        assert (a[~f]//3==0).all() and (a[~g[3*np.arange(len(f))+a//3]]%3==0).all()
    for pre,pred in [("mid_",u),("late_",v)]:
        info.update({pre+k:y for k,y in zip(KEYS,pred)})
    info.update(mid_tree=tm,late_tree=tl)
    return plans,info
