"""Read-only G11 geometry and single-object fixture helpers. Millimetres throughout."""
from pathlib import Path
import csv
import numpy as np
from strategy_v2.g8_inputs import FIELDS,vision
from strategy_v2.g10_inputs import encode

HERE=Path(__file__).resolve().parent
CASES=HERE.parent/"gap100"/"cases.csv"
INDEX=FIELDS.index("other_gap")
if INDEX!=33:raise RuntimeError("The G11 observation layout has changed")


def require(condition,why):
    if not condition:raise ValueError(why)


def clearance(xy,radius=33.5,hx=147.,hy=147.):
    delta=np.maximum(np.abs(np.asarray(xy,float))-[hx,hy],0.)
    return np.hypot(delta[...,0],delta[...,1])-radius


def world(xy,heading):
    """G10/G11 clockwise from field +X. Body +Y left, field +Y down."""
    require(type(heading) is int and 0<=heading<=3,"heading_quarters must be 0..3")
    m=np.array([[1,0],[0,-1]])
    for _ in range(heading):m=np.array([[0,-1],[1,0]])@m
    return np.asarray(xy,float)@m.T


def cases(path=CASES):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    result={}
    for p in rows:
        ident=p["case_id"]
        x,y,z,g=(float(p[k]) for k in ("x_forward_mm","y_left_mm","z_mm","gap_mm"))
        require(ident and ident not in result and z==17 and abs(clearance([x,y])-g)<.001 and
                int(p["under100"])==int(g<100),"case geometry "+ident)
        result[ident]=(x,y,g)
    require(len(result)==576,"wrong fixture revision")
    return result


def reconstruct(side,local,tr):
    """Recover global axes independently; compare against the frozen float32 transform."""
    s=np.asarray(side)
    x=np.asarray(local,np.float32)
    z=np.asarray(tr,np.float32)
    n=len(s)
    require(s.shape==(n,) and np.isin(s,[0,1]).all() and x.shape==(n,28) and z.shape==(n,32,6),"invalid shapes")
    car=np.column_stack([np.where(s==0,x[:,0],3000.-x[:,0]),1000.+x[:,20]])
    delta=z[:,:,:2].astype(float)-car[:,None]
    g=clearance(delta)
    recent=(z[:,:,4]>=0)&(z[:,:,4]<np.float32(.61))&(z[:,:,5]>=np.float32(.6))
    valid=recent&(z[:,:,2]==1-s[:,None])
    exact=np.where(valid,g,np.inf)
    found=valid.any(1)
    k=exact.argmin(1)
    ix=np.arange(n)
    expected=np.where(valid,g,900.).min(1)
    value=vision(x,z,s)[:,INDEX]
    np.testing.assert_allclose(value,expected,rtol=0,atol=.001)
    return dict(gap=value,found=found,slot=np.where(found,k,-1),track_age=np.where(found,z[ix,k,4],-1.),
                observed_xy=delta[ix,k],other_count=valid.sum(1),
                unknown=(recent&(z[:,:,2]==-1)).sum(1),error=np.abs(value-expected),
                current=np.where(valid&(z[:,:,4]==0),g,np.inf).min(1),pos=car)


def single(side,car,tr):
    """Compute the real field 33 without inventing other decision inputs."""
    require(type(side) is int and side in (0,1),"invalid side")
    a=np.asarray(car,np.float32)
    z=np.asarray(tr,np.float32)
    require(a.shape==(2,) and np.isfinite(a).all() and z.shape in ((32,6),(32,9)),"car/tracks")
    local=np.zeros((1,28),np.float32)
    local[0,0]=a[0] if side==0 else np.float32(3000)-a[0]
    local[0,20]=a[1]-np.float32(1000)
    return {k:v[0] for k,v in reconstruct([side],local,z[None,:,:6]).items()}


def ideal():
    """Checks all stations against the G8 and G10 encoders at a centred pose."""
    rows=cases()
    side=np.tile([0,1],len(rows)*4)
    n=len(side)
    seq=np.repeat(np.arange(len(rows)),8)
    a=np.array(list(rows.values()))
    place=np.stack([world(a[:,:2],rot) for rot in range(4)],1)
    tr=np.zeros((n,32,6),np.float32)
    tr[:,:,4]=-1
    tr[:,0,:2]=place[seq,np.arange(n)//2%4]+[1500,1000]
    tr[:,0,2]=1-side
    tr[:,0,4:]=[0,1]
    local=np.zeros((n,28),np.float32)
    local[:,0]=1500.
    f=vision(local,tr,side)
    h=encode(20,f,f,tr,side,np.zeros((n,2),np.float32))
    observed=reconstruct(side,local,tr)["gap"]
    np.testing.assert_array_equal(observed,h[:,INDEX])
    proposed=a[seq,2]
    eq=proposed==100.
    require(np.array_equal(observed[~eq]<100,proposed[~eq]<100),"non-boundary mismatch")
    return dict(permutations=n,off_boundary=int((~eq).sum()),equal=int(eq.sum()),
                rounded_near=int((eq&(observed<100)).sum()),max_error_mm=float(abs(observed-proposed).max()))
