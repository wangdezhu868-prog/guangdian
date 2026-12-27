"""Paired approach sweeps near the right-hand white goal. Regular-time scoring only."""
from .replay import mj, width, BANDS, xml, np, HERE, json
from .alignment import layout
from concurrent.futures import ProcessPoolExecutor
import argparse

VARIANTS=("M294","L296","L297","L298")
SHIFTS=(0,3,6)
NEAR=np.array([0,5,10])
OTHER=np.array([4,9,14])
SEED=1540297


def scenes():
    rng=np.random.default_rng(SEED)
    for both in (False,True):
        for i in range(40):
            x0=2390+20*(i%5)
            band=list(BANDS)[(i//5+i)%5]
            # Match the approach tests, then add piece offsets. X spacing
            # stays at least 67.4 and y spacing at least 68 mm.
            start=np.array(layout(both),float)
            start[:,0]+=x0-900
            start+=rng.uniform(-1,1,start.shape)*[.8,1.5]
            yield dict(id=i+40*both,scenario="both" if both else "one",band=band,
                       car_xy_mm=[x0-300,1000+float(rng.uniform(-4,4))],pieces_xy_mm=start.tolist())


def entering(q):
    return np.minimum.reduce([q[:,0]-2.6335,2.9665-q[:,0],q[:,1]-.7335,1.2665-q[:,1]])*1000


def run(m,s,shift):
    d=mj.MjData(m)
    d.qpos[:4]=[.25,.25,s["car_xy_mm"][0]/1000,(s["car_xy_mm"][1]+shift)/1000]
    q=d.qpos[4:].reshape(32,3)
    q[:15,:2]=np.array(s["pieces_xy_mm"])/1000
    for j in range(17):
        q[15+j,:2]=[.55+.14*(j%6),.50+.3*(j//6)]
    plate,floor=BANDS[s["band"]]
    m.geom_friction[np.isin(m.geom_bodyid,[1,2]),0]=plate
    mj.mj_forward(m,d)
    assert d.ncon==0 and entering(q).max()<0
    previous=width.MU
    width.MU=floor
    try:
        for tick in range(420):
            width.drive(m,d,0.)
            error=np.array([.32 if tick<300 else 0.,0.])-d.qvel[2:4]
            d.qfrc_applied[2:4]=m.body_mass[2]*error*min(1/.035,1.8/max(np.linalg.norm(error),1.e-8))
            mj.mj_step(m,d)
    finally:
        width.MU=previous
    assert np.max(np.abs(d.qvel[4:].reshape(32,3)[:,:2]))<.0001
    assert np.all(q[:15,0]<2.9665) and np.all(q[15:,0]<1.5)
    gap=entering(q[:15])
    a,b=gap[NEAR],gap[OTHER]
    white_a=int((a>0)@[10,3,1])
    white_b=int((b>0)@[5,3,1])
    return dict(id=s["id"],shift=shift,scenario=s["scenario"],band=s["band"],
                a_pts=white_a,b_pts=white_b,both_pts=white_a+white_b,goal_a=(a>0).tolist(),goal_b=(b>0).tolist(),
                a_margins_mm=a.round(3).tolist(),b_margins_mm=b.round(3).tolist(),
                final_mm=(q[:15,:2]*1000).round(3).tolist())


def evaluate(key):
    m=mj.MjModel.from_xml_string(xml(key))
    return key,[run(m,s,shift) for s in scenes() for shift in SHIFTS]


def compare(a,b):
    delta=np.array(a)-np.array(b)
    return dict(gain=int(np.sum(delta>0)),equal=int(np.sum(delta==0)),loss=int(np.sum(delta<0)),
                mean_delta=float(np.mean(delta)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",choices=(1,2),type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        data=dict(pool.map(evaluate,VARIANTS))
    starts=list(scenes())
    groups={}
    for kind in ("one","both"):
        def values(key,shift,what):
            return [r[what] for r in data[key] if r["shift"]==shift and r["scenario"]==kind]
        groups[kind]={}
        for key in VARIANTS:
            for shift in SHIFTS:
                pack={}
                for field in ("a_pts","b_pts","both_pts"):
                    v=values(key,shift,field)
                    pack[field]=dict(mean=float(np.mean(v)),vs_M294_same_shift=compare(v,values("M294",shift,field)),
                                     vs_same_model_center=compare(v,values(key,0,field)))
                groups[kind][key+"_"+str(shift)]=pack
                print(kind,key,shift,*(pack[k]["mean"] for k in pack))
    record=dict(paired_starts=len(starts),rollouts=len(starts)*len(SHIFTS)*len(VARIANTS),
                seed=SEED,regular_only=True,simulated_not_measured=True,plate_floor_mu=BANDS,
                mass_kg=1.8,dt_s=.005,drive_m_s=.32,white_a_points=[10,3,1],white_b_points=[5,3,1],summary=groups)
    (HERE/"goal_summary.json").write_text(json.dumps(record,indent=2)+"\n","utf8")
    (HERE/"goal_starts.json").write_text(json.dumps(starts,indent=1)+"\n","utf8")
    (HERE/"goal_results.jsonl").write_text("".join(json.dumps(dict(model=k,**r))+"\n" for k,v in data.items()
                                                      for r in v),"utf8")


if __name__=="__main__":main()
