import numpy as np
from strategy_v2.fork20_report import paired,summarize

def sample(scores,mask=None):
    p=np.asarray(scores)
    wins=p==1
    return paired(np.ones(p.shape[1],bool) if mask is None else np.array(mask),
                  dict(win=wins,reg=wins,gold=p==.5,alert=p==0,delta48=p*2),p)

def run(blocks):
    return summarize([np.repeat(blocks.sum(0,keepdims=True),3,0)],np.random.default_rng(32))

def test_fork20_paired():
    s=run(sample([[0,0,1,.5],[1,1,0,1]]))
    assert s["win"]["mean"]==50 and s["win"]["ci"]==[50.,50.]
    assert s["delta48"]["mean"]==.75 and s["n"]==12
    assert s["read"]==3 and s["wait"]==9 and s["different"]["net"]==12

def test_fork20_filter():
    s=run(sample([[1,.5,0,0],[1,0,1,1]],[True,True,False,False]))
    assert s["n"]==6 and s["win"]["net"]==0 and s["different"]["net"]==3
    assert s["read"]==s["wait"]==3 and s["bounds_pp"]==[0.,0.]

def test_fork20_incomplete():
    s=run(sample([[-1,0,1,-1],[1,1,-1,-1]]))
    assert s["n"]==3 and s["eligible"]==12 and s["win"]["mean"]==100
    assert s["bounds_pp"]==[-25.,75.]
    assert s["worst_ci"]==[-25.,-25.]
