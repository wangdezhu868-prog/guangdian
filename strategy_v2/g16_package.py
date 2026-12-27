"""Package only the fixed G16 observer, tested on historical G15 prefixes."""
from io import BytesIO
import numpy as np
from strategy_v2.g15_package import SOURCES,write_zip
from strategy_v2.g16_eval import batch,assemble,select,Driver,FT
from strategy_v2.g16_run import TAGS,ROOT,OUT,lock,checked,read


def build():
    checked(lock()==read(OUT/"preflight.json")["protocol"],"Lock")
    rows=[]
    for tag in TAGS:
        z,k,_=batch(tag,True,None)
        d=assemble(z,k,tag.startswith("random"))
        a,aux=select(d,Driver())
        for side in (0,1):
            for case in (a["robust"]==2,(a["robust"]==0)&(a["mean"]==2),~aux["legal"]):
                for i in np.flatnonzero(k&case&(z["side"]==side))[:2]:
                    rows.append(dict(side=side,local=z["local"][0,i,FT-5:FT+1],tracks=z["tracks"][0,i,FT-5:FT+1],
                           command=z["cmd"][0,i,FT-5:FT,0],state=z["state"][0,i,0],
                           skill=int(z["skills"][2,i,FT,0]) if a["robust"][i]==2 else -1,
                           expected=aux["pred"][i,[0,2,1]]))
    stream=BytesIO()
    np.savez_compressed(stream,**{k:np.array([r[k] for r in rows]) for k in rows[0]})
    body={"strategy_v2/__init__.py":b"","smoke.py":(ROOT/"g16_smoke.py").read_bytes(),
        "README.md":(OUT/"PORTABLE.md").read_bytes(),"examples.npz":stream.getvalue()}
    for file in (*SOURCES,"g16_live.py"):
        if file!="g15_extra.py":
            body["strategy_v2/"+file]=(ROOT/file).read_bytes()
    for f in (*read(OUT/"fit.json")["weights"],"g16/fit.json","g16/plan.json"):
        body["strategy_v2/results/"+f]=(OUT.parent/f).read_bytes()
    write_zip(OUT/"g16_cpu.zip",body,"smoke.py")


if __name__=="__main__":
    build()
