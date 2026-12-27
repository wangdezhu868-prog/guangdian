"""Shared perturbations of the pre-push lateral line. Direct CPU dynamics, no interpolation."""
from . import goal as g
from .replay import np,json,HERE,xml,mj
from concurrent.futures import ProcessPoolExecutor
import argparse

KEYS=("M294","L297")
SIG_DET=(0,5,10,20)
SIG_CTL=(0,3,6,12)
SEED=533297


def errors():
    # Fixed Gaussian draw, then standardize the two columns jointly. Empirical
    # first and second moments are exact; these are not independent field data.
    z=np.random.default_rng(SEED).standard_normal((40,2))
    z-=z.mean(axis=0)
    return np.linalg.solve(np.linalg.cholesky(z.T@z/len(z)),z.T).T


def batch(args):
    det,ctl=args
    models={key:mj.MjModel.from_xml_string(xml(key)) for key in KEYS}
    noise=errors()
    rows=[]
    for scene in g.scenes():
        # Replace the earlier ±4 mm residual instead of counting it twice.
        scene["car_xy_mm"][1]=1000.
        index=scene["id"]
        shift=float(noise[index%40]@[det,ctl])
        pair={key:g.run(model,scene,shift) for key,model in models.items()}
        rows.append(dict(det_mm=det,ctl_mm=ctl,id=index,shift_mm=shift,scenario=scene["scenario"],
                    models={k:{field:d[field] for field in ("both_pts","a_pts","b_pts","a_margins_mm","b_margins_mm")}
                            for k,d in pair.items()}))
    return rows


def summarize(samples):
    stats=[]
    for kind in ("one","both"):
        for a in SIG_DET:
            for b in SIG_CTL:
                pairs=[s for s in samples if (s["scenario"],s["det_mm"],s["ctl_mm"])==(kind,a,b)]
                assert len(pairs)==40
                pts=np.array([[s["models"][k]["both_pts"] for k in KEYS] for s in pairs])
                delta=pts[:,1]-pts[:,0]
                stats.append(dict(layout=kind,det_mm=a,ctl_mm=b,M294=pts[:,0].mean(),L297=pts[:,1].mean(),
                         min_delta=int(delta.min()),max_delta=int(delta.max()),
                         **g.compare(pts[:,1],pts[:,0])))
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",choices=(1,2),type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=[s for batch_rows in pool.map(batch,[(a,b) for a in SIG_DET for b in SIG_CTL]) for s in batch_rows]
    stats=summarize(records)
    payload=dict(seed=SEED,standardized_noise=errors().tolist(),rollouts=len(records)*2,paired_per_cell=40,
                 simulation_only=True,requested_shift_mm=0,summary=stats)
    (HERE/"error_summary.json").write_text(json.dumps(payload,indent=1)+"\n","utf8")
    (HERE/"error_pairs.jsonl").write_text("".join(json.dumps(v)+"\n" for v in records),"utf8")
    for v in stats:
        print(v["layout"],v["det_mm"],v["ctl_mm"],v["M294"],v["L297"],v["mean_delta"],
              v["gain"],v["equal"],v["loss"])


if __name__=="__main__":main()
