"""CPU export of local sensor recordings and board-grouped labels only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
SRC=ROOT/"results"/"adapt"
OUT=ROOT/"results"/"rocket"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract():
    OUT.mkdir(exist_ok=True,parents=True)
    roles=json.loads((SRC/"model"/"route.json").read_text("utf8"))["roles"]
    provenance={}
    rows=[]
    for tag in ("normal","random"):
        path=SRC/tag/"data.pt"
        m=json.loads((path.parent/"manifest.json").read_text("utf8"))
        assert m["collector"]==sha(ROOT/"adapt_collect.py") and m["sha_data"]==sha(path)
        provenance[tag]=m["sha_data"]
        assert roles==m["opponents"] and m["layouts"]==32
        d=torch.load(path,map_location="cpu",weights_only=True)
        board=d["board"].numpy()
        role=d["role"].numpy()
        assert np.array_equal(role,np.repeat(np.arange(8),64))
        assert np.array_equal(board,m["seed"]+np.arange(len(role))//2%32)
        end=d["tick"].numpy()//2
        assert end.tolist()==[67,88,112,148,188,236,316]
        assert d["good"][:,:end[-1]+1].all()
        tape=d["tape"][:,:end[-1]+1].numpy()
        assert np.isfinite(tape).all()
        rows.append(dict(x=tape,board=board,role=role,split=(board-m["seed"])%8))
    all_rows={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    for part,mask in (("train",all_rows["split"]<6),("val",all_rows["split"]==6),("holdout",all_rows["split"]==7)):
        out={k:v[mask] for k,v in all_rows.items()}
        print(part,out["x"].shape,len(np.unique(out["board"])),flush=True)
        np.savez(OUT/(part+".npz"),end=end,**out)
        provenance[part]=sha(OUT/(part+".npz"))
    (OUT/"source.json").write_text(json.dumps(dict(hashes=provenance,roles=roles,collector=sha(ROOT/"adapt_collect.py"),
           extract=sha(Path(__file__))),indent=2),encoding="utf8")


if __name__=="__main__":
    extract()
