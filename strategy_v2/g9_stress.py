"""Uncalibrated mechanical perturbations only. No training, no changes to archived branches."""
from pathlib import Path
import numpy as np
from strategy_v2.g9_data import OUT,STEPS,FT,load,plate_bits,read,digest,save,checked,N,T
from strategy_v2.g9_report import evaluate,binary
from strategy_v2.g9_targets import diagnostic
from strategy_v2.g9_live import read_model,predict
from strategy_v2.g9_warn import counts


def estimate():
    result=[]
    verify=[]
    for name in ("test_main","test_dr"):
        with np.load(OUT/(name+".npz")) as z:
            idx=np.arange(N)
            cars=z["qpos"][0,:,:,:4].reshape(N,T,2,2)
            position=cars[idx,:,idx%2]
            v=np.zeros_like(position)
            v[:,2:]=np.diff(position,n=2,axis=1)/(.15**2)
            result.append(np.concatenate([v,-v],-1))
            # Independently check pressure polarity against geometry, count corner mismatches.
            discs=z["qpos"][0,:,:,4:].reshape(N,T,32,3)[...,:2]
            load=z["pressure"][0,idx,:,idx%2]
            hit=z["contact"][0,idx,:,idx%2]
            direction=discs-position[:,:,None,:]
            reverse=(np.concatenate([direction,-direction],-1)).argmax(-1)
            nearby=((reverse[...,None]==np.arange(4))&hit[...,None]).any(-2)
            disc=load[:,:,:,0]>0.
            k=~nearby&disc
            rival=cars[idx,:,1-idx%2]-position
            car=(np.concatenate([rival,-rival],-1)).argmax(-1)
            other=load[:,:,:,1]>0.
            mismatch=other&(np.arange(4)!=car[...,None])
            verify.append(dict(tag=name,disc_faces=int(disc.sum()),disc_axis_disagrees=int(k.sum()),
                  rival_faces=int(other.sum()),rival_axis_disagrees=int(mismatch.sum()),
                  wall_faces=int((load[:,:,:,2]>0.).sum())))
    return np.concatenate(result),verify


def main():
    d=load("test")
    a,axis=estimate()
    m=d["measured"]
    ref=plate_bits(m)
    default=read(OUT/"warning.json")["fused"]["same_but_slow"]["cut"]
    model=read_model(OUT/"diagnostic.npz")
    with np.load(OUT/"predictions.npz") as p:
        original=p["action"]
    summary={}
    for label,factor,share,threshold in [("nominal",0.,1.,.060),("static",0.,1.,.0423),
            ("static_split",0.,.5,.0423),("inertia",1.,1.,.0423),("inertia_split",1.,.5,.0423),
            ("doubled",2.,1.,.0423),("doubled_split",2.,.5,.0423)]:
        adjusted=np.maximum(share*m+.011707*factor*a,0.)
        bits=plate_bits(adjusted,on=threshold)
        action,_,_=evaluate(d,bits)
        x,y,k=diagnostic(d,bits,2)
        q=predict(x,model)
        s=summary[label]=dict(share=share,on_N=threshold,inertia_scale=factor,
           requests=int((action!=0).sum()),changed=int((action!=original).sum()),
           wins=int(d["win"][np.arange(len(action)),action][d["keep"]].sum()),
           own=binary(y[:,1],q[:,1]),slow=binary(y[:,4],q[:,4]),
           slow_alarm=counts(y[:,4]>0,q[:,4],default))
        row=s["samples"]={}
        for j,t in enumerate(STEPS[:6]):
            v=d["active"][:,0,j]&d["keep"]
            i=FT+4*j
            pressed=bits[v,i]
            off=m[v,i-1]==0.
            row[str(t)]=dict(n=int(v.sum()),on=int(pressed.any(1).sum()),any_face_change=int((pressed!=ref[v,i]).any(1).sum()),
                unloaded_any=int((pressed.any(1)&off.all(1)).sum()),unloaded_faces=int((pressed&off).sum()))
        print(label,s["requests"],s["wins"],s["slow"]["auc"],s["slow_alarm"]["precision"],s["samples"]["28"])
    data=dict(code=digest(Path(__file__)),reference=digest(OUT/"report.json"),geometry_check=axis,
          assumptions="11.707g. Concentrated force or 50% split. 0.0423N. Inward apparent load = mass times signed acceleration, clipped >=0. Backward difference of measured positions only. No high-rate dynamics or calibration.",scenarios=summary)
    save(OUT/"stress.json",data)


if __name__=="__main__":
    main()
