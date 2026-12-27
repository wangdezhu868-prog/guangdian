"""Screening only. Euler-Bernoulli fixed-guided foil, rigid lower panel, linear optics.
No measured data are inferred. Not used to select robot thresholds or infer actual force.
"""
from pathlib import Path
import csv,json,math,itertools
HERE=Path(__file__).resolve().parent
STOP=.55

def k_mm(e=3600.,b=8.,t=.3,length=23.):
    # k = 4 (12 E I / L^3), I = b t^3 / 12.
    return 4*e*b*t**3/length**3

def transmission(d,offset=0.,dz=0.):
    # A uniform 0.3 x 1 receiver, edge x=131.775 - 0.8*(z-13) - d.
    # Positive offset moves receiver outward, dz moves the receiver upward.
    def ramp_integral(x):
        return .5*(max(0.,x)**2-max(0.,x-1.)**2)
    a=(.275-d-offset-.8*dz)/.3+.5
    return (ramp_integral(a+.4/.3)-ramp_integral(a-.4/.3))/(.8/.3)

def loss(d):
    return (transmission(0)-transmission(d))/(transmission(0)-transmission(STOP))

def inverse_loss(q):
    if not 0<=q<=1: raise ValueError("normalized_loss")
    lo=0.
    hi=STOP
    for i in range(50):
        d=(lo+hi)/2
        if loss(d)>q: hi=d
        else: lo=d
    return (lo+hi)/2

def equilibrium(N,y,k,transverse=1.,t=.30,acceleration=0.,mass_g=11.697):
    """Solve a 2 DOF constrained elastic equilibrium by enumerating active bounds.
    N is positive inward; h=47 mm accounts for the outer edges of the two stops.
    transverse=0 or 1 brackets free lateral motion versus rigid in-plane blade bending.
    This sensitivity exercise is not a confidence interval.
    """
    h=47.
    kt=k*(36**2+transverse*(8/t)**2*5.2**2)
    P=N+mass_g*.001*acceleration
    M=N*(y-72.)+mass_g*.001*acceleration*.392
    rhs=((P-M/h)/2,(P+M/h)/2)
    diag=(k+kt/h**2)/4
    off=(k-kt/h**2)/4
    def energy(pair):
        a,b=pair
        return .5*diag*(a*a+b*b)+off*a*b-rhs[0]*a-rhs[1]*b
    def clip(v):return max(0.,min(v,STOP))
    opt=(P/k-h*M/kt,P/k+h*M/kt)
    candidates=[opt] if all(0<=v<=STOP for v in opt) else []
    for stop in (0.,STOP):
        candidates.extend([(stop,clip((rhs[1]-off*stop)/diag)),(clip((rhs[0]-off*stop)/diag),stop)])
    a,b=min(candidates,key=energy)
    return dict(near_stop_mm=a,far_stop_mm=b,center_mm=(a+b)/2,
                yaw_deg=math.degrees((b-a)/(2*h)),normalized_loss=loss((a+b)/2))

def response_ms(a,ms,m,k,zeta):
    """Free underdamped step before any rebound or hard stop. m in grams, k in N/mm."""
    if not 0<=zeta<1:raise ValueError("zeta")
    w=math.sqrt(k*1e6/m)
    wd=w*math.sqrt(1-zeta*zeta)
    sec=ms*.001
    return 1000*a/w**2*(1-math.exp(-zeta*w*sec)*
                   (math.cos(wd*sec)+zeta*w/wd*math.sin(wd*sec)))

def build():
    inspection=json.loads((HERE/"inspection.json").read_text())
    m=inspection["items"]["T03a"]["PETG_g"]
    d=inverse_loss(.30)
    k=k_mm()
    wn=math.sqrt(k*1e6/m)
    output=dict(source="synthetic_nominal_geometry_only",threshold_example_normalized=.30,
        rest_light=transmission(0),end_light=transmission(STOP),moving_g=m,
        travel_at_example_mm=d,stiffness_N_mm=k,center_force_N=k*d,center_stop_N=k*STOP,
        static_inertia_m_s2=k*d*1000/m,natural_hz=wn/(2*math.pi),
        undamped_first_peak_ms=1000*math.pi/wn,
        strain_estimate_max=3*.30*STOP/(23**2))
    output["thickness_cases"]=[dict(E_MPa=e,t_mm=t,free_mm=l,k_N_mm=k_mm(e,t=t,length=l),
         center_N=k_mm(e,t=t,length=l)*d,static_inertia_m_s2=k_mm(e,t=t,length=l)*d*1000/m)
         for e,t,l in itertools.product((2500,3600,4500),(.25,.3,.35),(22,23,24))]
    output["optical_offsets"]=[dict(dx_mm=dx,unloaded=transmission(0,dx),closed=transmission(STOP,dx))
                               for dx in (-.2,-.1,0,.1,.2)]
    pulses=[]
    for a,zeta in itertools.product((1.,1.8,2.5,3.6,4.),(0.,.15,.5)):
        seq=[response_ms(a,ms,m,k,zeta) for ms in range(101)]
        assert max(seq)<STOP
        positives=[v>=d for v in seq]
        first_hit=next((i for i,q in enumerate(positives) if q),None)
        n=sum(any(positives[i] and positives[i+10] for i in range(p,91,10)) for p in range(10))
        pulses.append(dict(accel_m_s2=a,assumed_zeta=zeta,peak_mm=max(seq),first_ms=first_hit,
                           two_sample_hits_of_ten_phases=n))
    output["step_100ms"]=pulses
    rows=[]
    for eta,n,y in itertools.product((0,1),(.02,.035,.047,.064,.094,.15),(.25,10.,27.,36.,72.,108.,117.,135.,145.85)):
        p=equilibrium(n,y,k,eta,mass_g=m)
        rows.append(dict(source="model_only",transverse=eta,normal_N=n,y_mm=y,**p,
                         crosses_example=p["normalized_loss"]>=.30))
    with (HERE/"loads.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (HERE/"response.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in output.items() if not isinstance(v,list)})

if __name__=="__main__":build()
