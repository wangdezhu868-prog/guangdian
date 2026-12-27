"""Two-point depth readings for the fixed upper skirt. Python standard library only."""
import argparse,csv,json,math,itertools
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parent
FACES="FLBR"
ANGLES=(0.,.1,-.1,.5,-.5,1.,-1.,2.,-2.)
HALF=147.
STATION=110.
BLOCK=135.
DATUM=190.
SPAN=2*STATION
SIGN=(-1.,1.)
COLUMNS=("rail_n_mm","station_minus_mm","station_plus_mm","depth_minus_mm","depth_plus_mm",
         "zero_minus_mm","zero_plus_mm","block_minus_mm","block_plus_mm",
         "mount_bias_deg","axle_face_mm","read_error_mm","zero_error_mm","block_error_mm",
         "flat_error_mm","station_error_mm","rail_n_error_mm","rail_angle_error_deg",
         "mount_error_deg","axle_face_error_mm")
HEAD=("case_id","run_id","pose_id","source","sample_ns","ready_ns","base_yaw_cw_deg")+COLUMNS
OUT=("case_id","face","yaw_ccw_deg","uncertainty_deg","run_id","sample_ns","ready_ns","source",
     "base_yaw_cw_deg","yaw_cw_deg","pose_id","nominal_deg","raw_face_deg","depth_diff_mm",
     "projection_mm","projection_bound_mm","target_compatible","sign_resolved","clock")


def need(condition,reason):
    if not condition:raise ValueError(reason)


def tag(face,theta):
    return f"{face}-{'P' if theta>0 else 'M' if theta<0 else 'Z'}{int(round(abs(theta)*100)):03d}"


def expected(theta,h=HALF):
    a=math.radians(theta)
    return tuple(DATUM-h/math.cos(a)+i*STATION*math.tan(a) for i in SIGN)


def catalogue():
    for face in FACES:
        for t in ANGLES:
            x,y=expected(t)
            yield dict(case_id=tag(face,t),face=face,yaw_ccw_deg=t,
                       normal_mm=round(HALF*math.cos(math.radians(t)),6),
                       left_mm=round(HALF*math.sin(math.radians(t)),6),base_yaw_cw_deg=0.,
                       minus_nominal_gap_mm=round(x,6),plus_nominal_gap_mm=round(y,6),
                       difference_mm=round(y-x,6))


CASES={r["case_id"]:r for r in catalogue()}


def valid_number(v,key):
    need(type(v) in (float,int,str) and v!="","missing "+key)
    f=float(v)
    need(math.isfinite(f),"invalid "+key)
    return f


def timing(row):
    if row["sample_ns"]==row["ready_ns"]=="":return "manual"
    a,b=[row[k] for k in ("sample_ns","ready_ns")]
    need(all(type(x) is str and x.isascii() and x.isdecimal() for x in (a,b))
         and 0<int(a)<=int(b)<2**63,"paired CLOCK_BOOTTIME ns or both blank")
    return "CLOCK_BOOTTIME"


def solve(row):
    """Instrument angle is measured relative to the surveyed rail, not assumed from case_id."""
    need(set(row)==set(HEAD),"column mismatch")
    ident=row["case_id"]
    need(ident in CASES,"case_id")
    need(all(isinstance(row[k],str) and row[k].strip() for k in ("pose_id","run_id")),"IDs")
    need(row["source"] in ("measured","synthetic"),"source")
    clock=timing(row)
    face=CASES[ident]["face"]
    base=valid_number(row["base_yaw_cw_deg"],"base")
    r,tm,tp,dm,dp,zm,zp,lm,lp,beta,h,em,ez,el,ef,et,er,ea,eb,eh=[valid_number(row[k],k) for k in COLUMNS]
    need(all(0<v<=2. for v in (em,ez,el,ef,et,er,ea,eb,eh)),"positive error inputs within fixture range")
    need(180<=r<=205 and abs(tm+STATION)+et<=2 and abs(tp-STATION)+et<=2,"rail or probe stations")
    need(all(39<=v<=41 for v in (lm,lp)) and abs(lm-lp)<=.5,"spacer pair must be checked")
    need(all(57<=v<=63 for v in (zm,zp)) and all(40<=v<=90 for v in (dm,dp)),"caliper range or calibration")
    need(143<h<150 and abs(beta)<=2 and abs(base)<=360,"axle survey or base")
    # The 300 mm master face spans the measured spacers centred at +/-135.
    def corrected(t,raw,z):
        return raw-z+lm+(lp-lm)*(t+BLOCK)/(2*BLOCK)
    m,p=corrected(tm,dm,zm),corrected(tp,dp,zp)
    e=em+ez+el+ef+abs(lp-lm)*2*et/(2*BLOCK-2*et)
    def line(u,v,x,y):
        slope=(y-x)/(v-u)
        theta=math.atan(slope)
        intercept=r-x+u*slope
        return math.degrees(theta),intercept*math.cos(theta)-h
    raw,proj=line(tm,tp,m,p)
    # Tight independent endpoint envelope for angles. For projection, use an
    # interval for the positive intercept multiplied by the cosine envelope.
    trial=[]
    for a,b,c,d in itertools.product(SIGN,repeat=4):
        u,v,x,y=tm+a*et,tp+b*et,m+c*e,p+d*e
        k=(y-x)/(v-u)
        trial.append((math.degrees(math.atan(k)),r-x+u*k))
    lo,hi=min(v[0] for v in trial),max(v[0] for v in trial)
    need(-3.<=lo<=hi<=3.,"outside verified +/-3 deg service envelope")
    angle_error=max(raw-lo,hi-raw)+ea
    angle=raw-beta
    bound=angle_error+eb
    cosine=[math.cos(math.radians(a)) for a in (lo,hi)]
    if lo<=0<=hi:cosine.append(1.)
    lower=(min(v[1] for v in trial)-er)*min(cosine)-h-eh
    upper=(max(v[1] for v in trial)+er)*max(cosine)-h+eh
    radius=max(proj-lower,upper-proj)
    need(abs(proj)<5.5+radius,"face projection outside station range")
    nominal=CASES[ident]["yaw_ccw_deg"]
    return dict(case_id=ident,face=face,yaw_ccw_deg=angle,uncertainty_deg=bound,
                **{k:row[k] for k in ("run_id","sample_ns","ready_ns","source","pose_id")},
                base_yaw_cw_deg=base,yaw_cw_deg=base-angle,nominal_deg=nominal,
                raw_face_deg=raw,depth_diff_mm=p-m,projection_mm=proj,projection_bound_mm=radius,
                target_compatible=abs(angle-nominal)<=bound,sign_resolved=abs(angle)>bound,clock=clock)


def combine(rows):
    """Four readings from one unchanged pose. Reject mixed hardware or inconsistent angular bands."""
    need(len(rows)==4 and {r["face"] for r in rows}==set(FACES),"one reading per face")
    for k in ("pose_id","source","base_yaw_cw_deg","nominal_deg","clock"):
        need(len(set(r[k] for r in rows))==1,"mismatched "+k)
    by={r["face"]:r for r in rows}
    low=max(r["yaw_ccw_deg"]-r["uncertainty_deg"] for r in rows)
    high=min(r["yaw_ccw_deg"]+r["uncertainty_deg"] for r in rows)
    stats={}
    for a,b in ("FB","LR","FL","LB","BR","RF"):
        stats[a+b]=dict(raw_deg=by[a]["raw_face_deg"]-by[b]["raw_face_deg"],
                        corrected_deg=by[a]["yaw_ccw_deg"]-by[b]["yaw_ccw_deg"],
                        bound_deg=by[a]["uncertainty_deg"]+by[b]["uncertainty_deg"])
    # Intersection of F and L equations, B and R as independent rail closure checks.
    axes={}
    for i,face in enumerate(FACES):
        theta=math.radians(i*90+by[face]["raw_face_deg"])
        axes[face]=(math.cos(theta),math.sin(theta))
    a,b=axes["F"];c,d=axes["L"]
    det=a*d-b*c
    need(det>.9,"not perpendicular")
    m,n=by["F"]["projection_mm"],by["L"]["projection_mm"]
    x=(d*m-b*n)/det;y=(-c*m+a*n)/det
    # Each angular error in radians bounds the normal-vector error. Solve the
    # resulting bound B <= ||A^-1||_inf (e + sqrt(2)*angle*B + angle*|estimate|).
    radius=math.hypot(x,y)
    e=max(by[k]["projection_bound_mm"] for k in "FL")
    t=math.radians(max(by[k]["uncertainty_deg"] for k in "FL"))
    inv=max(abs(d)+abs(b),abs(c)+abs(a))/det
    need(inv*math.sqrt(2)*t<.5,"alignment uncertainty too large")
    bound=inv*(e+t*radius)/(1.-inv*math.sqrt(2)*t)
    closure={}
    for f in "BR":
        a,b=axes[f]
        residual=abs(a*x+b*y-by[f]["projection_mm"])
        limit=by[f]["projection_bound_mm"]+math.sqrt(2)*bound+math.radians(by[f]["uncertainty_deg"])*radius
        closure[f]=dict(error_mm=residual,bound_mm=limit,consistent=residual<=limit)
    on_station=max(abs(x),abs(y))+bound<=5.
    ok=low<=high and all(v["consistent"] for v in closure.values()) and on_station
    return dict(pose_id=rows[0]["pose_id"],source=rows[0]["source"],face_alignment=stats,
                closure=closure,consistent=ok,in_station=on_station,common_yaw_interval_deg=[low,high] if ok else None,
                centre_local_mm=[x,y] if ok else None,axis_bound_mm=bound if ok else None)


def savecsv(path,fields,rows):
    with Path(path).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for v in rows:w.writerow({k:round(x,9) if isinstance(x,float) else x for k,x in v.items()})


def read_sheet(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        inp=csv.DictReader(f)
        need(inp.fieldnames==list(HEAD),"use unmodified readings.csv columns")
        out=[];seen=set()
        for i,x in enumerate(inp,2):
            need(set(x)==set(HEAD) and None not in x.values() and x["case_id"] in CASES,"columns/ID at line "+str(i))
            if not any(x[k] for k in HEAD[1:]):continue
            y=solve(x)
            need(y["run_id"] not in seen,"duplicate run_id")
            seen.add(y["run_id"]);out.append(y)
    need(out and len({v["source"] for v in out})==1,"no readings or mixed source")
    return out


def check(path,target):
    entries=read_sheet(path)
    groups=defaultdict(list)
    for r in entries:groups[r["pose_id"]].append(r)
    for group in groups.values():
        need(len(group)==len(set(r["face"] for r in group)),"duplicate face for same pose_id")
    summaries=[combine(g) for g in groups.values() if len(g)==4]
    folder=Path(target)
    folder.mkdir(parents=True,exist_ok=False)
    savecsv(folder/"faces.csv",OUT,entries)
    (folder/"closure.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(len(entries),"faces and",len(summaries),"complete poses")


def template(path):
    savecsv(path,HEAD,[dict(case_id=ident) for ident in CASES])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="op",required=True)
    sub.add_parser("template").add_argument("path")
    a=sub.add_parser("check")
    a.add_argument("path");a.add_argument("--out",required=True)
    v=p.parse_args()
    if v.op=="template":template(v.path)
    else:check(v.path,v.out)
