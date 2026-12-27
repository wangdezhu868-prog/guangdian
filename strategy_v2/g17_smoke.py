"""Run from the extracted G17 CPU bundle root. NumPy only."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))


def main():
    files=json.loads((root/"SHA256.json").read_text("utf8"))
    for f,h in files.items():
        if sha256((root/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f)
    from strategy_v2.g17_live import Vision
    controller=Vision()
    with np.load(root/"observations.npz",allow_pickle=False) as src:
        z=dict(src)
    counts=[0,0,0]
    for i,s in enumerate(z["side"]):
        controller.reset()
        idx=0
        for j,t in enumerate((20,24)):
            k=j*4
            result=controller.advise(t,z["local"][i,k:k+6],z["tracks"][i,k:k+6],z["cmd"][i,k:k+5],int(s),z["state"][i,j])
            if result["skill"] is not None:
                idx=j+1
                if result["skill"]!=z["expected"][i,1]:
                    raise ValueError("Wrong route")
                break
        if z["expected"][i,0]!=idx:
            raise ValueError("Wrong timing")
        counts[idx]+=1
    if set(("torch","warp","mujoco","sklearn"))&set(sys.modules):
        raise ValueError("Unexpected training or simulator module")
    if not min(counts):
        raise ValueError("Incomplete timing tests")
    print("G17 G11-vision observer passed: PPO, early, late",counts)


if __name__=="__main__":
    main()
