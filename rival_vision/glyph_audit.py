"""Recount single-camera and fused results, ignoring stored aggregates."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

ROOT=Path(__file__).resolve().parent/"results"/"glyph2"
ARMS=("near","glyph","dual","plus")
SETS=("hold","fresh","unseen")
def read(p):return json.loads((ROOT/p).read_text("utf8"))
def digest(p):return sha256((ROOT/p).read_bytes()).hexdigest()
def classify(p):
    truth=p["label"]
    pred=p["pred"]
    good=pred==truth
    missing=pred is None
    abstain=not missing and pred.endswith("_unknown") or not missing and pred.startswith("unknown_")
    wrong=not good and not missing and not abstain
    return [1,good,wrong,abstain,missing,not good and not missing and pred.endswith("_king"),
            not good and truth.endswith("_king")]

def rows(samples,arm,contact=False):
    return np.array([np.sum([classify(p) for p in row[arm]["rows"]
        if (not contact or (p["front"] and p["gap"]==0))],axis=0,initial=0) if any(
        not contact or (p["front"] and p["gap"]==0) for p in row[arm]["rows"]) else np.zeros(7)
        for row in samples],dtype=int)


def main():
    rng=np.random.default_rng(923096)
    fit=read("fit.json")
    assert digest("glyph.onnx")==fit["onnx"]
    fields=["n","correct","wrong","unknown","missed","false_king","miss_king"]
    sources={}
    total=np.zeros((4,7),int)
    close=total.copy()
    boot=np.zeros((8192,3))
    for tag in SETS:
        info=read(tag+".json")
        samples=read(tag+"_rows.json")
        assert info["patch"]==fit["onnx"] and info["font"] in fit["font_selection"]["excluded"]
        assert len(samples)==120 and [s["seed"] for s in samples]==list(range(info["seed"],info["seed"]+len(samples)))
        for s in samples:
            labels=lambda a:[(p["label"],p["x"],p["y"]) for p in s[a]["rows"]]
            assert all(labels(k)==labels("near") and not s[k]["extra"] for k in ARMS)
        data=np.stack([rows(samples,k) for k in ARMS])
        near=np.stack([rows(samples,k,True) for k in ARMS])
        for k,a,b in zip(ARMS,data,near):
            for name,values in (("all",a),("contact",b)):
                result=info[k][name]
                assert values.sum(0)[:4].tolist()==[result[x] for x in fields[:4]]
            assert int(a[:,5].sum())==info[k]["false_king"]
        total+=data.sum(1)
        close+=near.sum(1)
        delta=np.stack([data[2,:,0],data[3,:,1]-data[2,:,1],data[3,:,2]-data[2,:,2]],1)
        boot+=delta[rng.integers(len(samples),size=(8192,len(samples)))].sum(1)
        sources[tag]=dict(font=info["font"],sha256=digest(tag+"_rows.json"))
    def table(a):return {k:dict(zip(fields,v.tolist())) for k,v in zip(ARMS,a)}
    out=dict(sources=sources,scope="Synthetic held-out fonts only. Resample paired frames within font. No real calibration.",
             all=table(total),contact=table(close),paired_dual_correct_wrong_delta_pp_ci=np.percentile(
                 100*boot[:,1:]/boot[:,0:1],[2.5,97.5],axis=0).T.tolist())
    (ROOT/"audit.json").write_text(json.dumps(out,indent=2,allow_nan=False),"utf8")
    print(out["all"]["plus"],out["paired_dual_correct_wrong_delta_pp_ci"])

if __name__=="__main__":main()
