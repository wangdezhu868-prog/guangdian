"""Short-horizon vs final outcome decomposition. Only first-intervention histories are identical up to selection.
All later measurements include any subsequent controller choices. Descriptive, never a selector.
"""
import sys,json
from pathlib import Path
import numpy as np
from strategy_v2.pulse_data import ROOT,join,read,digest,save
from strategy_v2.path294 import load
from strategy_v2.watch_metric import estimate
TIMES=(36,60,90)
STEPS=(0,160,360)
def branches(p,tag,k):
    d=load(p/tag,"play")
    g=load(p/tag,"gold")
    n=len(g["valid"])
    ix=np.flatnonzero(d["valid"][:n].all(1)&((d["regular"][:n]!=-1).all(1)|g["valid"].astype(bool)))
    assert np.array_equal(d["board"][ix]+800000,g["board"][ix])
    cmd=d["action"][ix,k,:3]
    common=d["action"][ix,0,:3]
    assert not common.any()
    a=(cmd!=0).argmax(1)
    active=(cmd!=0).any(1)
    slot=np.array(STEPS)[a]
    first=cmd[np.arange(len(a)),a]
    assert np.array_equal(d["x"][ix,k,a],d["x"][ix,0,a])
    assert np.array_equal(d["plan"][ix,k,a],d["plan"][ix,0,a])
    pair=np.array([0,k])[None]
    rows=ix[:,None]
    y=d["y"][rows,pair]
    score=d["score"][rows,pair].astype(float)
    diff=score[:,:,0]-score[:,:,1]
    reg=diff>0;draw=diff==0
    gold=(d["side"][ix]==g["winner"][ix])
    win=reg|(draw&gold[:,None])
    alert=(d["risk"][rows,pair].sum(-1)>0)|(draw&(g["foul_counts"][ix,d["side"][ix]].sum(-1)>0)[:,None])
    positions=np.column_stack([slot[:,None]+np.array([7,19,39,63]),np.array([159,359,439])[a],
                 np.full(len(a),439),np.full(len(a),559)])
    world=np.arange(len(a))
    def series(arm):
        return np.concatenate((y[world[:,None],arm,positions,2:4],score[:,arm,None]),1).astype(float)
    excess=series(1)-series(0)
    # No observed or actual difference is expected for passive sessions.
    assert not excess[~active].any()
    assert np.array_equal(win[~active,0],win[~active,1])
    cur=d["x"][ix,k,a,-1]
    pre=d["plan"][ix,k,a]
    stage=y[world,1,slot,13]
    cross=np.array([(arr[1,t:t+64,13]==4).any() for arr,t in zip(y,slot)])
    first_window=excess[:,3,0]-excess[:,3,1]
    return dict(board=d["board"][ix],reg=reg,draw=draw,gold=gold,win=win,alert=alert,slot=np.where(active,np.array(TIMES)[a],0),
         arm=first,own=excess[:,:,0],other=excess[:,:,1],margin=excess[:,:,0]-excess[:,:,1],
         stage=stage,cross=cross&active,holding=pre[:,0]==8,pressure=cur[:,2]*3<1.64,
         distant=(cur[:,2]*3>=2.08)&(np.abs(cur[:,3])<.58),improved=first_window>0,
         pressured=np.abs(cur[:,3])<.38,interventions=(cmd!=0).sum(1),role=d["role"][ix],side=d["side"][ix])
def measure(d):
    active=d["arm"]>0
    w=d["win"].astype(int);s=d["reg"].astype(int);q=d["draw"].astype(int)
    delta=w[:,1]-w[:,0]
    regulation=s[:,1]-s[:,0]
    extra=q[:,1]-q[:,0]
    assert np.array_equal(delta,regulation+extra*d["gold"])
    rows={}
    def group(key,mask):
        if not mask.any():return
        def series(k):return np.round(d[k][mask].mean(0),5).tolist()
        up=(extra>0)&mask;down=(extra<0)&mask
        answers=w[mask]
        row=dict(n=int(mask.sum()),own=series("own"),other=series("other"),margin=series("margin"),
            reg=int(regulation[mask].sum()),draw=int(extra[mask].sum()),new_draw=int(up.sum()),lost_draw=int(down.sum()),
            picked_up=int(d["gold"][up].sum()),given_up=int(d["gold"][down].sum()),gold_effect=int((extra*d["gold"])[mask].sum()),
            win=int(delta[mask].sum()),recovered=int((delta[mask]>0).sum()),lost=int((delta[mask]<0).sum()),
            counts=answers.sum(0).tolist(),warnings=d["alert"][mask].sum(0).tolist(),stages=np.bincount(d["stage"][mask&active].astype(int),minlength=10).tolist(),
            crossed=int(d["cross"][mask].sum()),commands=np.bincount(d["arm"][mask].astype(int),minlength=5).tolist())
        # Sensitivity only. p is a hypothetical constant gold chance for both draw sets, unrelated to layout or opponent.
        row["constant_gold_win_change"]=[row["reg"]+row["draw"]*p for p in (0.,.5,1.)]
        if key in ("active","all","first36","first60","first90"):
            row["contrasts"]=estimate(d["board"],dict(n=mask,total=mask,short=mask*d["margin"][:,3]/100.,
                           final=mask*d["margin"][:,-1]/100.,win=mask*delta))
        rows[key]=row
    group("all",np.ones_like(active));group("active",active)
    for t in TIMES:group("first"+str(t),d["slot"]==t)
    for a in range(1,5):group("option"+str(a),d["arm"]==a)
    for k in ("holding","pressure","distant","improved"):group(k,active&d[k])
    group("short_worse",active&(d["margin"][:,3]<0))
    group("short_same",active&(d["margin"][:,3]==0))
    for n in (1,2,3):group("requests"+str(n),d["interventions"]==n)
    return rows
def evaluate(p):
    groups={}
    for k in (1,2):
        d=join([branches(p,tag,k) for tag in ("fixed","noise")])
        q=measure(d)
        groups[str(k)]=q
        print(k,[(name,v["n"],v["margin"][3],v["margin"][-1],v["reg"],v["gold_effect"],v["win"])
             for name,v in q.items() if name in ("active","first36","first60","first90","improved")])
    result=dict(groups=groups,summary=digest(p/"summary.json"),code=digest(Path(__file__)),
        timeline=["first+1.2","first+3","first+6","first+9.6","next stage","102","120","settled"])
    file=p/"credit.json"
    if file.exists():assert read(file)==result
    else:save(file,result)
if __name__=="__main__":
    evaluate(ROOT/"results"/{"shift":"shift294","duel":"duel294/deployment"}[sys.argv[1]])
