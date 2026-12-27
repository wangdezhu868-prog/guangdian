"""Apply independent gate camera geometry to archived local histories. No decisions changed."""
from pathlib import Path
import numpy as np
from hardware_v3.gate_sense import geometry as g
from strategy_v2.watch_collect import OUT,digest,read,save,RIVALS
from strategy_v2.watch_data import load,join

def clear(orig,pts,enemy,pad=0):
    delta=pts-orig
    lo=np.zeros(len(pts));hi=np.ones(len(pts));ok=np.ones(len(pts),bool)
    for j in range(2):
        u=delta[:,j];close=abs(u)<1.e-8
        offset=orig[j]-enemy[j]
        half=150.+pad
        ok&=(~close)|(abs(offset)<=half)
        z=np.where(close,1.,u)
        a=(-half-offset)/z;b=(half-offset)/z
        lo=np.where(close,lo,np.maximum(lo,np.minimum(a,b)))
        hi=np.where(close,hi,np.minimum(hi,np.maximum(a,b)))
    return ~(ok&(lo<=hi))

def view(pts,pose,enemy,rois,radius):
    ans=np.zeros(len(pts),bool)
    for lens,roi in rois.items():
        eye=g.to_world(pose,g.LENSES[lens])
        possible=g.inset(pts,g.to_world(pose,roi),radius)
        ans |= possible&clear(eye,pts,enemy,radius)
    free=~g.in_body(pts,pose)
    return (ans&free).sum()/max(free.sum(),1)

def measurements(x):
    rois={k:v for k,v in g.nominal().items() if k in ("front","near")}
    points=g.samples(5.)
    out=[]
    for last in x[:,-1]:
        mx,my=last[0]*3000.,last[1]*1000.+1000.
        enemy=np.array([last[2]*3000.,last[3]*1000.+1000.])
        records=[]
        for ax,ay in ((mx,my),(550.,1000.),(625.,1000.),(750.,1000.)):
            pos=(ax,ay,180.)
            blocked=np.all(abs(enemy-pos[:2])<=(147.+150.+15.))
            cost=2*np.linalg.norm(np.array([mx-ax,my-ay]))/650.
            records.append([view(points["throat"],pos,enemy,rois,0.),
                        view(points["goal"],pos,enemy,rois,g.RAD),cost,float(blocked)])
        out.append(records)
    return np.asarray(out)

def summarize(v):
    out={}
    for j,k in enumerate(("current","550","625","750")):
        throat,face,cost,blocked=v[:,j].T
        viable=(blocked==0)&(throat>=.95)&(face>=.95)
        out[k]=dict(n=len(v),mean_front=float(throat.mean()),mean_complete=float(face.mean()),
               median_front=float(np.median(throat)),median_complete=float(np.median(face)),
               no_front=int((throat==0).sum()),nearby=int(blocked.sum()),both_95_unblocked=int(viable.sum()),
               median_round_trip_at_650_s=float(np.median(cost)))
    return out

def main():
    d=join(load("verify"),load("dr"))
    use=d["eligible"]&d["ok"].all(1)&(d["role"]<len(RIVALS))
    x=d["x"][use].copy()
    # White-forward coordinates rotate both x and y by 180 degrees.
    x[d["side"][use]==1,:,1]*=-1
    x[d["side"][use]==1,:,3]*=-1
    a=measurements(x)
    ahead=d["status"][use,-1]==2
    info=dict(sources=[digest(OUT/k/"manifest.json") for k in ("verify","dr")],
         rule="5 mm grid. Local measured pose and fixed rival. D54 front and near facing home. Trip distance / 650 mm/s, no inertia or sensing time. Endpoint proximity is not a collision-free path test. Geometry only.",
         script=digest(Path(__file__)),all=summarize(a),actual_lead=summarize(a[ahead]))
    save(OUT/"visibility.json",info)
    print(info["all"])
if __name__=="__main__":main()
