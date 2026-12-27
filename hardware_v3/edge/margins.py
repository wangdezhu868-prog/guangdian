"""Adversarial ±1 mm uncertainty on every terminal goal-line clearance."""
from .error_sweep import HERE,json,np,KEYS,SIG_CTL,SIG_DET


def interval(record,mm):
    lo,hi=[],[]
    for model in KEYS:
        d=record["models"][model]
        z=np.array(d["a_margins_mm"]+d["b_margins_mm"])
        lo.append(int((z>mm)@[10,3,1,5,3,1]))
        hi.append(int((z>-mm)@[10,3,1,5,3,1]))
    return lo[1]-hi[0],hi[1]-lo[0]


def summarize(data):
    rows=[]
    for k in ("one","both"):
        for a in SIG_DET:
            for b in SIG_CTL:
                runs=[r for r in data if r["scenario"]==k and r["det_mm"]==a and r["ctl_mm"]==b]
                lo,hi=np.array([interval(r,1.0005) for r in runs]).T
                rows.append(dict(layout=k,det_mm=a,ctl_mm=b,minimum_mean=float(lo.mean()),
                                 maximum_mean=float(hi.mean()),guaranteed_gain=int(sum(lo>0)),
                                 possible_loss=int(sum(lo<0)),uncertain_count=int(sum(lo!=hi))))
    return rows


def main():
    records=[json.loads(v) for v in (HERE/"error_pairs.jsonl").read_text("utf8").splitlines()]
    rows=summarize(records)
    (HERE/"terminal_bounds.json").write_text(json.dumps(rows,indent=1)+"\n","utf8")
    for r in rows:
        if (r["det_mm"],r["ctl_mm"]) in [(0,0),(5,3),(10,6),(20,12)]:
            print(*r.values())


if __name__=="__main__":main()
