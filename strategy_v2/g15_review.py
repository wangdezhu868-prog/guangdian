"""CPU-only G15 rendering. Live gate tests use old G12 data only in a disposable directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import json
import csv
import argparse
import shutil
import subprocess
import numpy as np
from strategy_v2.g15_plan import (OUT,ROOT,FT,RECORD,END,EXTRA,RIVALS_,ARMS,SEEDS,N,NAMES,lock,read,digest,checked,save)
from strategy_v2.g15_audit import load_raw
from strategy_v2.g15_check import verify
from strategy_v2.g15_report import write,immutable
from strategy_v2.g15_package import write_zip

TICKS=(20,21,22,23,24,25,26,28,30,32,36,40,46,48,54,60,80,100)


def pose(q):
    return np.rint(1000.*np.r_[q[:4],q[4:].reshape(32,3)[:,:2].reshape(-1)]).astype(int).tolist()


def trace(z,i):
    motion=[]
    for a in range(4):
        row=[]
        for t in TICKS:
            if t<=END:
                j=t-RECORD
                keys="active","qpos","cmd","skills"
            else:
                j=EXTRA.index(t)
                keys="later_live","later_q","later_cmd","later_skill"
            if not z[keys[0]][a,i,j]:
                row.append(None)
                continue
            p=pose(z[keys[1]][a,i,j])
            c=np.rint(1000.*z[keys[2]][a,i,j]).astype(int).reshape(-1).tolist()
            row.append([p,c,z[keys[3]][a,i,j].tolist()])
        row.append([pose(z["settled_q"][a,i]),None,None])
        motion.append(row)
    return [z["colors"][i].tolist(),motion]


def prepare_rows(root,dry,protocol):
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    output=[]
    history={}
    for j,tag in enumerate(SEEDS):
        z,_,_=load_raw(tag,dry,protocol)
        for i,r in enumerate(rows[j*N:(j+1)*N]):
            if not int(r["included"]):
                continue
            side=int(z["side"][i])
            checked(z["board"][i]==int(r["board"]) and ("red","white")[side]==r["side"],"Review identity")
            record=[]
            for k in range(4):
                t=float(z["gold_time"][k,i])
                w=z["winner"][k,i]
                event=0 if w==side else 1 if w>=0 else 2 if t else 3
                risk=int(z["foul_counts"][k,i,side].any())
                record.append([event,round(t,5),risk])
            arm={key:ARMS.index(r[key+"_arm"]) for key in NAMES}
            for key in NAMES:
                checked(("win","loss","both","unscored")[record[arm[key]][0]]==r[key+"_outcome"],"Review alignment")
            meta=dict(id=len(output),board=int(r["board"]),domain=r["domain"],variant=r["variant"],side=r["side"],
                opponent=r["opponent"],arm=arm,result=record,proposed=int(r["proposed"]),late=int(r["late"]),
                eligible=int(r["eligible"]),movement=int(r["movement20"]),vision=float(r["vision_score"]),
                keep=float(r["keep_score"]),extra=float(r["extra_score"]),fast=[int(r["fast20"]),int(r["fast24"])])
            if arm["vision"]!=arm["keep"] or arm["vision"]!=arm["extra"]:
                history[meta["id"]]=trace(z,i)
            output.append(meta)
    return output,history


def build(root,dry,protocol):
    if dry:
        rep=write(root,True,protocol)
        proof=verify(root,True,protocol)
        save(root/"verified.json",dict(protocol=protocol,proof=proof))
    else:
        stamp=read(root/"verified.json")
        checked(stamp["protocol"]==protocol,"Registry")
        for name,signature in stamp["files"].items():
            checked(digest(root/name)==signature,name)
        checked(verify(root,False,protocol)==stamp["proof"],"Wrong G15 proof")
        rep=read(root/"report.json")
        checked(not rep["fixture"],"Fixture not allowed")
    rows,tracebook=prepare_rows(root,dry,protocol)
    summary={m:rep["comparisons"][m+"_vs_vision"]["all"] for m in ("keep","extra")}
    for name,v in summary.items():
        checked(sum(r["arm"][name]!=r["arm"]["vision"] for r in rows)==v["changed"],"Replay coverage")
    data=dict(rows=rows,trace=tracebook,summary=summary,ticks=TICKS,rivals=RIVALS_,fixture=dry)
    script=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    template=(OUT/"review_template.html").read_text("utf8")
    checked(template.count("__DATA__")==1,"Unexpected HTML template")
    immutable(root/"review.html",template.replace("__DATA__",script).encode("utf8"))
    files={name:(root/name).read_bytes() for name in ("review.html","report.md","report.json","verified.json","pairs.csv","choices.npz")}
    for name in ("plan.json","preflight.json","training.json","fit.json","explore.json","extra.json"):
        files[name]=(OUT/name).read_bytes()
    files["recount.py"]=(ROOT/"g15_recount.py").read_bytes()
    write_zip(root/"g15_offline.zip",files,"recount.py")
    print(len(tracebook),"changed paths in review")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--browser",action="store_true")
    args=p.parse_args()
    if not args.self_test and not (OUT/"verified.json").exists():
        raise SystemExit("Awaiting G15 verified.json")
    with TemporaryDirectory() as tmp:
        root=Path(tmp) if args.self_test else OUT
        build(root,args.self_test,lock())
        if args.browser:
            exe=os.environ.get("G15_BROWSER_PYTHON") or shutil.which("python") or sys.executable
            subprocess.run([exe,"-B",str(ROOT/"g15_webtest.py"),str(root)],check=True)


if __name__=="__main__":
    main()
