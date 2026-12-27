"""Build/independently test a compact CPU-only G15 inference bundle."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import json
import subprocess
import sys
import numpy as np
from strategy_v2.g15_plan import OUT,ROOT,SEEDS,FT,lock,checked,read,digest
from strategy_v2.g15_live import WEIGHTS
from strategy_v2.g15_audit import choices,load_raw,assemble

SOURCES=("g5_option.py","g7_options.py","g8_inputs.py","g8_live.py","g10_inputs.py","g10_lane.py",
         "g10_window.py","g11_policy.py","g15_live.py","g15_extra.py")


def fixtures():
    chosen=[]
    for tag in ("main_A","random_B"):
        z,valid,_=load_raw(tag,True,None)
        d=assemble(z,valid,tag.startswith("random"))
        arms,info=choices(d)
        samples=set()
        for side in (0,1):
            for k in ("keep","extra"):
                for mask in (arms[k]==0,arms[k]==2,arms[k]==3,arms[k]!=arms["vision"]):
                    candidates=np.flatnonzero(valid&(d["side"]==side)&mask&d["active"][:,1])
                    samples.update(candidates[:1].tolist())
        for i in sorted(samples):
            chosen.append(dict(local=z["local"][0,i,FT-5:FT+5],tracks=z["tracks"][0,i,FT-5:FT+5],
                     commands=z["cmd"][0,i,FT-5:FT+4,0],state=z["state"][0,i],side=z["side"][i],
                     skills=[info["fast20"][i],info["fast24"][i]],expected=[arms[k][i] for k in ("keep","extra")]))
    fields={k:np.array([r[k] for r in chosen]) for k in chosen[0]}
    checked(set(np.ravel(fields["expected"]).tolist())=={0,2,3},"Expected all branch types")
    stream=BytesIO()
    np.savez_compressed(stream,**fields)
    return stream.getvalue()


def write_zip(target,body,script):
    body=dict(body)
    body["SHA256.json"]=json.dumps({k:sha256(v).hexdigest() for k,v in sorted(body.items())},indent=2).encode()
    with TemporaryDirectory(dir=target.parent) as tmp:
        path=Path(tmp)/target.name
        with ZipFile(path,"w") as z:
            for name,data in sorted(body.items()):
                z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
        with ZipFile(path) as z:
            z.extractall(tmp)
        subprocess.run([sys.executable,"-B","-I",script],cwd=tmp,check=True)
        if target.exists():
            checked(digest(path)==digest(target),"Existing zip differs")
        else:
            path.rename(target)
    print(target,target.stat().st_size,digest(target))


def main():
    checked(read(OUT/"preflight.json")["protocol"]==lock(),"Changed plan")
    files={"strategy_v2/__init__.py":b"","smoke.py":(ROOT/"g15_smoke.py").read_bytes(),
           "README.md":(OUT/"PORTABLE.md").read_bytes(),"windows.npz":fixtures()}
    for f in SOURCES:
        files["strategy_v2/"+f]=(ROOT/f).read_bytes()
    for w in (*WEIGHTS,"g15/fit.json","g15/extra.json","g15/keep.npz","g15/extra.npz","g15/plan.json"):
        files["strategy_v2/results/"+w]=(OUT.parent/w).read_bytes()
    write_zip(OUT/"g15_cpu.zip",files,"smoke.py")


if __name__=="__main__":
    main()
