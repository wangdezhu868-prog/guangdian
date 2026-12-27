"""Compare image evidence across the sealed 0.17 / 0.18 trajectories, no models needed."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path

from . import lane_open as lane
from .lane_open import check

HERE = Path(__file__).resolve().parent
ROOT = HERE/"results"
OUT = ROOT/"lane"/"scan.json"
MANIFESTS = {"phase": ("phase/diagnostic_8130000.json",84), "edge": ("edge/matches/finished.json",102),
             "flip": ("edge/flip/summary.json",14), "stop": ("edge/stop/summary.json",18)}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def corpus():
    for group,(path,n) in MANIFESTS.items():
        manifest = ROOT/path
        directory = manifest.parent/("matches" if group=="phase" else "")
        files = json.loads(manifest.read_bytes())["files"]
        check(len(files)==n,"incomplete design "+group)
        for name,expected in sorted(files.items()):
            f = directory/(name+".json.gz" if group=="phase" else name)
            check(digest(f)==expected,"changed input "+name)
            z = json.loads(gzip.decompress(f.read_bytes()))
            if group=="phase":
                seed,dx,arm,_,grip = z["key"]
                mode,clock = z["mode"],z["clock"]
            else:
                seed,dx,arm,grip = [z[k] for k in ("seed","dx","rival","mode")]
                mode,clock = name.split("_")[0],"nominal"
            yield group+"/"+name.removesuffix(".json.gz"),dict(
                group=group,seed=seed,dx=dx,arm=arm,grip=grip,mode=mode,clock=clock),z


def options(series, strict):
    choices = {}
    for channel in ("center","inner"):
        last = None
        for r in series:
            if not r["still"] or not r[channel]["outward"]:
                continue
            choices.setdefault(channel,r)
            if r["stationary"]:
                choices.setdefault(channel+"_parked",r)
            if last and last["now"]+lane.STEP==r["now"] and last["anchor_ms"]==r["anchor_ms"]:
                choices.setdefault(channel+"_twice",r)
            last = r
    for r in strict:
        if r["still"] and r["inner"]["outward"]:
            choices.setdefault("score50",r)
    return choices


def evaluate(z):
    return options(list(lane.observations(z)),list(lane.observations(z,.50)))


def summarize(table):
    result = {}
    for group in (*MANIFESTS,"all"):
        sub = [row for row in table.values() if group=="all" or row["group"]==group]
        stats = {}
        for arm in sorted(set(row["arm"] for row in sub)):
            cases = [row["events"] for row in sub if row["arm"]==arm]
            counts = {"n":len(cases)}
            for variant in ("center","center_parked","center_twice","inner","inner_parked","inner_twice","score50"):
                cues = [v[variant] for v in cases if variant in v]
                counts[variant] = dict(n=len(cues),ms=dict(Counter(str(v["now"]) for v in cues)),
                                       skill=dict(Counter(str(v["skill"]) for v in cues)))
            stats[arm] = counts
        result[group] = stats
    return result


def scan():
    table = {key:dict(**info,events=evaluate(z)) for key,info,z in corpus()}
    check(len(table)==sum(v[1] for v in MANIFESTS.values()),"name collision")
    return dict(inputs={path:digest(ROOT/path) for path,n in MANIFESTS.values()},
                scripts={Path(p).name:digest(p) for p in (__file__,lane.__file__)},
                summary=summarize(table),cases=table,sent_frames=0)


def verify(data,out,save):
    if save:
        out.parent.mkdir(parents=True,exist_ok=True)
        with out.open("x",encoding="utf8",newline="\n") as dst:
            json.dump(data,dst,allow_nan=False,separators=(",",":"),sort_keys=True)
            dst.write("\n")
    check(data==json.loads(out.read_bytes()),"replay mismatch "+str(out))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--inspect",action="store_true")
    cli.add_argument("--out",type=Path,default=OUT)
    args = cli.parse_args()
    data = scan()
    for group,arms in data["summary"].items():
        for arm,r in arms.items():
            print(group,arm,r["n"],{k:v["n"] for k,v in r.items() if k!="n"})
    if not args.inspect:
        verify(data,args.out,args.save)
