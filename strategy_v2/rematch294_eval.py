"""Read-only GPU archive validation, locked inference replay, compact evidence and report."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from strategy_v2.finish294 import ROOT,sha,read,features
from strategy_v2.finish294_eval import memory_audit
from strategy_v2.pulse_data import save
from strategy_v2.stable294_capacity import check_peaks
from strategy_v2.rematch294_trial import OUT,PLAN,SEAL,SETS,OFFSETS,use,seal,metric
from strategy_v2.rematch294_score import outcomes,results
from strategy_v2.rematch294_recheck import verify,same
from strategy_v2.rematch294_report import render,cases,csvtext

PRIMARY = ("board","side","role","order","repeat","actual","score","at_stop","regular",
           "health","valid","risk","fouls","action","proposed","raw_match","peaks","overflow")
TIEBREAK = ("board","winner","valid","health","foul_counts","overflow")


def compact(d,first,second,cart,gate,sources):
    a = {k:d[k] for k in PRIMARY}
    a["sources"] = np.asarray(sources)
    a["cart"],a["gate"] = cart,gate
    a["cart_x"] = features(d["x"][:,0,0],d["plan"][:,0,0])[:,[37,61,128,218]]
    a["cart_fresh"] = d["x"][:,0,0,-1,6]>.5
    for key in TIEBREAK:
        name = "fouls" if key=="foul_counts" else key
        a["gold_"+name] = np.stack([first[key],second[key]],axis=1)
    a["gold_peaks"] = np.stack([first["peaks"],second["peaks"]])
    # Retain applied plan stages and observed 3 s travel for each 9.6 s window.
    # Requested option may become another stage immediately on the very first tick.
    y = d["y"]
    phases,move,margins,contacts,avoid = [],[],[],[],[]
    for t in (0,160,360):
        q = y[:,:,t:t+64]
        p0 = d["origin"][:,None,7:9] if not t else y[:,:,t-1,7:9]
        phases.append(q[:,:,:,13].astype(np.int8))
        move.append(np.rint((q[:,:,19,7:9]-p0)*1000).astype(np.int16))
        margins.append((q[:,:,[7,19,39,63],2]-q[:,:,[7,19,39,63],3]).astype(np.int16))
        contacts.append(q[:,:,63,4:7].astype(np.int32))
        avoid.append((q[:,:,:,19]!=0).sum(2).astype(np.int16))
    for name,arrays in (("phase",phases),("move",move),("live",margins),
                        ("warnings_by_window",contacts),("avoid",avoid)):
        a[name] = np.stack(arrays,axis=2)
    return a


def collect(tag):
    with use("play") as mem:
        # Complete original replay checks and re-run every policy in the original
        # shuffled order, with a new 36 s memory at each branch.
        legacy,proof = metric.archive(tag)
        mem.check(4)
        d,pm = metric.read_archive(tag,"play")
        first,m1 = metric.read_archive(tag,"gold")
        cart,gate = memory_audit(d)
    with use("gold2") as mem:
        second,m2 = metric.read_archive(tag,"gold")
        mem.check(0)
    if not (pm["engine"]==m1["engine"]==m2["engine"]):
        raise ValueError("physics changed across phases")
    for meta in (pm,m1,m2):
        if meta["config"]["sha256"]!=pm["config"]["sha256"]:
            raise ValueError("simulation files differ")
    for name,digest in pm["config"]["sha256"].items():
        if sha(ROOT.parent/name)!=digest:
            raise ValueError("simulation source changed "+name)
    m = 384
    for j,(g,meta) in enumerate(((first,m1),(second,m2))):
        if (meta["seed"]!=SETS[tag][0]+OFFSETS[j] or meta["policy"]!="ppo" or
            meta["opponents"]!=read(PLAN)["roles"][:8]):
            raise ValueError("gold protocol mismatch")
        np.testing.assert_array_equal(g["board"],d["board"][:m]+OFFSETS[j])
        np.testing.assert_array_equal(g["valid"],g["health"]==0)
        if not check_peaks(g["peaks"],g["overflow"],g["health"])["capacity_clear"]:
            raise ValueError("gold capacity")
    sources = [md["data_sha"] for md in (pm,m1,m2)]
    a = compact(d,first,second,cart,gate,sources)
    z = outcomes(a)
    # Independent agreement with the legacy single-tiebreak accounting.
    for j,g in enumerate((first,second)):
        direct = metric.outcomes(d,g) if j==0 else None
        if j==1:
            # The legacy helper expects +800000; only adjust its input board
            # key for comparison after verifying the physical seed above.
            keys = dict(d,board=d["board"]+(OFFSETS[1]-OFFSETS[0]))
            direct = metric.outcomes(keys,g)
        ok = z["valid"]
        if (ok&~direct["valid"]).any():
            raise ValueError("two-board eligibility error")
        for field,coin in (("win","coins"),("tie","coin_draws"),("alert","coin_alerts"),("warnings","coin_events")):
            np.testing.assert_array_equal(direct[field][ok],z[coin][:,:,j][ok])
        if j==0:
            np.testing.assert_array_equal(direct["valid"],legacy["valid"])
    proof.update(sources=sources,seconds=sum(md["seconds"] for md in (pm,m1,m2)),
        gold_peak=[g["peaks"].tolist() for g in (first,second)],
        gold_invalid=int((a["gold_health"]!=0).sum()),gold_calls_per_scenario=int(legacy["gold_calls"]),
        prefix_signature=pm["signature"])
    proof.pop("gold_calls")
    proof.pop("regular_sha")
    proof.pop("gold_sha")
    return a,z,proof


def write_new(path,text):
    if path.exists():
        if path.read_text("utf8")!=text:
            raise ValueError("refusing to overwrite "+str(path))
    else:
        with path.open("x",encoding="utf8") as f:
            f.write(text)


def bundle():
    dest = OUT/"rematch294_portable.zip"
    entries = [OUT/k for k in ("review.md","cases.md","game_rows.csv","summary.json","evidence.npz","plan.json","seal.json")]
    entries += [ROOT/"rematch294_recheck.py"]
    if not dest.exists():
        with ZipFile(dest,"x",compression=ZIP_DEFLATED) as z:
            for f in entries:
                z.write(f,f.name)
    with TemporaryDirectory(dir=OUT) as td, ZipFile(dest) as z:
        if set(z.namelist())!={f.name for f in entries}:
            raise ValueError("unexpected archive files")
        for f in entries:
            if z.read(f.name)!=f.read_bytes():
                raise ValueError("package differs "+f.name)
            z.extract(f.name,td)
        subprocess.run([sys.executable,"-I","-B","rematch294_recheck.py","--sha256",sha(OUT/"evidence.npz")],
                       cwd=td,check=True)
    print("portable",dest,sha(dest),flush=True)


def run():
    if read(SEAL)!=seal():
        raise ValueError("wrong preregistration")
    groups,records,proof = {},{},{}
    for tag in SETS:
        a,z,p = collect(tag)
        groups[tag],records[tag],proof[tag] = z,a,p
        print("validated",tag,p["verified"],p["raw_equal"],flush=True)
    report = results(groups)
    report.update(protocol=sha(SEAL),proof=proof)
    payload = {"seal":np.array(report["protocol"])}
    for tag,d in records.items():
        payload.update({tag+"_"+k:v for k,v in d.items()})
    verify(payload,report)
    file = OUT/"evidence.npz"
    if not file.exists():
        with file.open("xb") as f:
            np.savez_compressed(f,**payload)
    with np.load(file,allow_pickle=False) as f:
        if set(f.files)!=set(payload) or not all(np.array_equal(f[k],v) for k,v in payload.items()):
            raise ValueError("evidence differs")
    report["evidence_sha"] = sha(file)
    write_new(OUT/"review.md",render(report,records,groups))
    write_new(OUT/"cases.md",cases(report,records,groups))
    write_new(OUT/"game_rows.csv",csvtext(records,groups))
    dst = OUT/"summary.json"
    if not dst.exists():
        save(dst,report)
    else:
        same(read(dst),report,"report")
    bundle()
    print("primary",report["primary"],"pass",report["passes"],flush=True)


if __name__=="__main__":
    run()
