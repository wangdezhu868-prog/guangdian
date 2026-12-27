"""Portable G15 fixture acceptance. Run from the unpacked bundle root with Python + NumPy."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))


def verify():
    for f,h in json.loads((root/"SHA256.json").read_text("utf8")).items():
        if hashlib.sha256((root/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f)
    from strategy_v2.g15_live import Driver
    from strategy_v2.g15_extra import Expanded
    models=[Driver(),Expanded()]
    with np.load(root/"windows.npz",allow_pickle=False) as z:
        d=dict(z)
    for i,side in enumerate(d["side"]):
        for j,model in enumerate(models):
            model.reset()
            choice=0
            for stage,t in enumerate((20,24)):
                k=stage*4
                status=model.advise(t,d["local"][i,k:k+6],d["tracks"][i,k:k+6],d["commands"][i,k:k+5],
                                    int(side),d["state"][i,stage])
                if status["skill"] is not None:
                    choice=stage+2
                    if status["skill"]!=d["skills"][i,stage]:
                        raise ValueError("Unexpected skill")
                    break
            if choice!=d["expected"][i,j]:
                raise ValueError("Wrong G15 route")
    if set(("torch","warp","mujoco","mujoco_warp","sklearn"))&set(sys.modules):
        raise ValueError("Unexpected simulator or fitting import")
    print("Verified G15 CPU routes:",len(d["side"])*2)


if __name__=="__main__":
    verify()
