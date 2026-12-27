"""Open-loop CUDA sensitivity of recorded body requests and straight-line brake deadlines."""
from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import warp as wp

from hardware_v3.stop.log import check
from hardware_v3.electronics import gmr
from strategy_v2.mini_gmr_kernels import smooth_axis
from strategy_v2 import mini_pulse, mini_grip_ref as grip
from strategy_v2.mini_dispatch_gpu import check_resources
from . import cross_probe_run as runs

p=runs.p
STEPS=p.c.TICKS*30
MODES=("fixed","brake80","drive80","lower")
CUTS=(300,450,600,750)


@wp.kernel(enable_backward=False)
def motion(codes:wp.array2d(dtype=int),body:wp.array3d(dtype=int),
           other:wp.array3d(dtype=float),limits:wp.array(dtype=int),
           stats:wp.array4d(dtype=float)):
    a,b,h=wp.tid()
    target=wp.vec2(0.,0.)
    velocity=wp.vec2(0.,0.)
    xy=wp.vec2(0.,0.)
    vmax=wp.where(h==3,0.55,0.65)
    sideways=wp.where(h==3,0.75,1.)
    cap=1.8*wp.where(h==3,0.8,1.)
    near=float(10000.)
    depth=float(10000.)
    furthest=float(0.)
    speed=float(0.)
    for j in range(limits[a]):
        code=codes[b,j]
        if code!=10000:
            pulse=wp.vec2(0.,0.)
            if code>0:
                pulse=wp.vec2(float(body[a,code-1,0])/1000.,-float(body[a,code-1,1])/1000.)
            target=wp.vec2(smooth_axis(target[0],pulse[0]),smooth_axis(target[1],pulse[1]))
        ylimit=vmax*sideways
        applied=wp.vec2(target[0],wp.clamp(target[1],-ylimit,ylimit))
        applied=applied*wp.min(1.,vmax/wp.max(wp.length(applied),1.e-8))
        error=applied-velocity
        acc=error*wp.min(1./0.035,cap/wp.max(wp.length(error),1.e-8))
        for i in range(2):
            if (h==1 and velocity[i]*error[i]<0.) or (h==2 and velocity[i]*error[i]>=0.):
                acc[i]=wp.clamp(acc[i],-cap*0.8,cap*0.8)
        acc[1]=acc[1]*sideways
        velocity=velocity+0.005*acc
        xy=xy+5.*velocity
        gap=wp.vec2(other[a,j,0],other[a,j,1])-xy
        near=wp.min(near,wp.max(wp.abs(gap[0]),wp.abs(gap[1])))
        if j%2==1:
            depth=wp.min(depth,gap[0])
        furthest=wp.max(furthest,xy[0])
        speed=wp.max(speed,wp.length(velocity))
    stats[a,b,h,0]=xy[0]
    stats[a,b,h,1]=xy[1]
    stats[a,b,h,2]=near
    stats[a,b,h,3]=depth
    stats[a,b,h,4]=furthest
    stats[a,b,h,5]=speed


def clocks():
    check(mini_pulse.HOLD==10000,"MCU hold code")
    rows=[];labels=[]
    for name in ("zero","jitter","late","periodic","drop"):
        for beat in range(0,40000,5000):
            for mcu in range(0,10000,1000):
                lengths=np.zeros(p.c.TICKS,dtype=int)
                if name=="jitter":
                    lengths=mini_pulse.g.costs(78463000+len(rows))[:p.c.TICKS]
                elif name in ("periodic","late"):
                    lengths[2:]=60000
                rows.append(mini_pulse.compile_clock(lengths,beat,mcu,name!="periodic",
                             missing=(350,400) if name=="drop" else ()))
                labels.append(name)
    return np.stack(rows),np.asarray(labels)


def programs(folder):
    manifest=json.loads((folder/"matches/finished.json").read_bytes())
    score=json.loads((folder/"score.json").read_bytes())
    check(score["manifest"]==runs.digest(folder/"matches/finished.json"),"unverified source")
    for k in runs.design():
        seed,dx,rival,arm,mode=k
        if rival=="absent" or mode!="fixed":
            continue
        name=runs.key(k)
        path=folder/"matches"/(name+".json.gz")
        check(manifest["files"][path.name]==runs.digest(path),"changed trajectory")
        data=runs.unpack(path)
        entry=score["table"][name]
        body=[s["motion"]["wire_body"][:2] for s in data["moving_samples"]]
        yield name,rival,dx,entry["end_ms"]//5,body,entry
    for dx in (415,475,510):
        for rival in p.c.ARMS:
            for speed in (298,648):
                for stop in CUTS:
                    name=f"straight_{dx}_{rival}_{speed}_{stop}"
                    body=[[speed if 0<i*150<stop else 0,0] for i in range(p.c.TICKS)]
                    yield name,rival,dx,STEPS,body,None


def arrays(program):
    other=np.empty((len(program),STEPS,2),np.float32)
    body=np.zeros((len(program),p.c.TICKS,2),np.int32)
    limits=np.zeros(len(program),np.int32)
    for i,(_,rival,dx,steps,wire,_) in enumerate(program):
        other[i]=np.asarray([p.c.path(rival,dx,(j+1)/200) for j in range(STEPS)])-p.c.OWN
        body[i,:len(wire)]=wire
        limits[i]=steps
    check(np.all(limits>0) and np.all(limits<=STEPS) and (np.abs(body).sum(2)<=650).all(),"bad requests")
    return body,other,limits


def oracle(commands,schedule,truth,n,h):
    """Independent CPU reference using the original project GMR and force functions."""
    dr=np.array(grip.PROFILES["lower" if h==3 else "fixed"],grip.F)
    mode=(0,5,6,0)[h]
    v=np.zeros(2,grip.F)
    target=v.copy()
    xy=np.zeros(2)
    near=depth=10000.
    high=peak=0.
    for j,code in enumerate(schedule[:n]):
        if code!=mini_pulse.HOLD:
            goal=commands[code-1] if code>0 else [0,0]
            for i,q in enumerate(goal):
                target[i]=gmr.smooth(target[i],gmr.decode_axis(int(q)))
        force=grip.force(0,v,grip._speed_cap(target*grip.basis(0),dr),dr,mode)
        v+=grip.DT*force/grip.MASS
        xy+=v.astype(float)*5
        delta=truth[j]-xy
        high=max(high,xy[0])
        peak=max(peak,np.linalg.norm(v))
        near=min(near,max(abs(delta)))
        if j%2:
            depth=min(depth,delta[0])
    return np.array([*xy,near,depth,high,peak])


def compute(folder):
    print("available",check_resources(startup=True),flush=True)
    wp.init()
    check(wp.is_cuda_available(),"CUDA required")
    device="cuda:0"
    program=list(programs(folder))
    body,other,limits=arrays(program)
    codes,labels=clocks()
    shape=(len(body),len(codes),len(MODES))
    stats=wp.zeros((*shape,6),dtype=float,device=device)
    with wp.ScopedDevice(device):
        args=[wp.array(a,dtype=t,device=device) for a,t in zip(
            (codes,body,other,limits),(int,int,float,int),strict=True)]
        wp.launch(motion,shape,[*args,stats],device=device)
        x=stats.numpy()
    check_resources()
    check(np.isfinite(x).all(),"invalid physics")
    verified=0
    errors=[]
    result={}
    for i,(name,rival,dx,n,wire,reference) in enumerate(program):
        if reference is not None:
            check(np.allclose(x[i,0,0,:2],reference["end_offset_mm"],atol=.002,rtol=0)
                  and abs(x[i,0,0,2]-328-reference["buffer_mm"])<.003,"different reference "+name)
            verified+=1
        if i%13==0 or i==len(program)-1:
            for h in range(len(MODES)):
                b=(i*37+h*89)%len(codes)
                diff=np.abs(oracle(body[i],codes[b],other[i],n,h)-x[i,b,h])
                check(np.max(diff[:5])<.002 and diff[5]<.00001,"different CPU result")
                errors.append(diff)
        gap=x[i,:,:,2]-328.
        result[name]=dict(steps=int(n),start_mm=dx,worst=round(float(gap.min()),3),
            guard=int((gap<=0).sum()),overlap=int((gap<=-34).sum()),depth=int((x[i,:,:,3]<=281.).sum()),
            reach_mm=[round(float(x[i,:,:,4].min()),3),round(float(x[i,:,:,4].max()),3)],
            by_mode={mode:int((gap[:,h]<=0).sum()) for h,mode in enumerate(MODES)},
            by_clock={k:int((gap[labels==k]<=0).sum()) for k in sorted(set(labels.tolist()))},
            end_shift_max_mm=round(float(np.linalg.norm(x[i,:,:,:2]-x[i,0,0,:2],axis=-1).max()),3))
    return dict(device=wp.get_device(device).name,shape=list(shape),trajectories=int(np.prod(shape)),
                clock_sha256=sha256(codes.tobytes()).hexdigest(),recorded_prefixes=verified,
                checked_cpu=len(errors),max_diff=np.max(errors,axis=0).round(8).tolist(),
                score=runs.digest(folder/"score.json"),table=result)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    result=compute(p.ROOT)
    dest=p.ROOT/"dynamics.json"
    if args.save:
        p.c.write(dest,result,False)
    check(json.loads(dest.read_bytes())==result,"different results")
    print(result["shape"],result["recorded_prefixes"],result["checked_cpu"],result["max_diff"])
    for k,row in result["table"].items():
        if k.startswith("straight_415_return_"):
            print(k,row["reach_mm"],row["guard"],row["by_clock"])
