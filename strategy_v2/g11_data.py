"""G11 selector input is built from pre-action observations only."""
import numpy as np
from strategy_v2.g11_design import N,FT,RECORD,OUT,SEEDS,RIVALS_,LAYOUTS,checked,read,digest,ROOT
from strategy_v2.g9_data import audit as old_audit,SEEDS as OLD_SEEDS,plate_bits
from strategy_v2.g10_data import features
from strategy_v2.g10_inputs import TIMES
from strategy_v2.g8_inputs import vision,decision
from strategy_v2.g8_live import predict,read_model


def encode(z):
    side=np.arange(N)%2
    x,force=features(z,side)
    tr=z["tracks"][0]
    camera=np.stack([vision(z["local"][0,:,i],tr[:,i],side) for i in (0,4,8)],1)
    st=z["state"][0]
    g8=read_model(ROOT/"results"/"g8"/"gate.npz")
    v,m,_=decision(camera,st[:,0])
    old=m[:,0]&(predict(v,g8)[:,0]>float(g8["gate"]))
    return dict(hist=np.stack([x[:,TIMES.index(t)-4:TIMES.index(t)+1] for t in (20,24)],1),
            tr=tr[:,[FT,FT+4]],st=st,force=force,side=side,g8=old)


def readings(d,**kwargs):
    a=plate_bits(d["force"],**kwargs)
    return np.stack([a[:,i-4:i+1] for i in (FT,FT+4)],1)


def assemble(z,keep,random):
    d=encode(z)
    idx=np.arange(N)
    s=d["side"]
    w=z["winner"][:4].T
    risk=(z["foul_counts"][:4,idx,s]>0).any(2).T
    d.update(board=z["board"],opponent=idx//(LAYOUTS*2),keep=keep,domain=np.full(N,int(random)),
             active=z["active"][0][:,[FT,FT+4]],risk=risk.astype(float),win=(w==s[:,None]).astype(float),
             pending=(w<0).astype(float))
    return d


def join(rows):
    d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    checked(len(set(d["board"]))==LAYOUTS*len(rows),"Repeated boards")
    return d


def train():
    return join([assemble(*old_audit(tag),tag.endswith("_dr")) for tag in OLD_SEEDS])


def batches(d,sensors,mode,bits=None):
    b=readings(d) if bits is None else bits
    result=[]
    for j in (0,1):
        x,legal,held,fast,physical=sensors.describe(d["hist"][:,j],d["tr"][:,j],d["st"][:,j],d["side"],b[:,j],mode)
        result.append((x,legal&d["active"][:,j],held,fast,physical))
    return result
