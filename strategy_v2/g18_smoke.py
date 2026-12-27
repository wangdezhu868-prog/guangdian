"""Extracted CPU adviser tests, including stage alignment and unsupported interventions."""
import sys
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))


def main():
    for k,h in json.loads((root/"SHA256.json").read_text("utf8")).items():
        if sha256((root/k).read_bytes()).hexdigest()!=h:
            raise RuntimeError("Changed file "+k)
    from strategy_v2.g18_live import Adviser
    adviser=Adviser()
    with np.load(root/"tests.npz",allow_pickle=False) as f:
        z=dict(f)
    tally={}
    for i,side in enumerate(z["side"]):
        adviser.reset()
        for j,t in enumerate((20,24)):
            x=slice(4*j,4*j+6)
            answer=adviser.query(t,z["local"][i,x],z["tracks"][i,x],z["cmd"][i,4*j:4*j+5],side,z["state"][i,j])
            if answer["skill"] is not None and answer["skill"]!=z["fast"][i]:
                raise ValueError("Wrong skill")
            if answer["opportunity"]:
                for q in answer["opponent"]:
                    if not all(np.isclose(sum(q[k]),1.) for k in ("ppo","after")):
                        raise ValueError("Direction distribution")
            if answer["next_tick"] is None:
                break
        k=(int(adviser.offered[0]),int(adviser.taken[0]))
        tally[k]=tally.get(k,0)+1
        if k!=(z["offer"][i],z["take"][i]) or not np.allclose(adviser.response[0],z["response"][i],atol=2.e-7,rtol=0.):
            raise ValueError("Wrong response forecast or decision")
    if not all(k in tally for k in ((0,0),(20,0),(20,20),(24,24))):
        raise ValueError("Missing coverage")
    def rejected(t,obs):
        adviser.reset()
        try:
            adviser.query(t,obs,z["tracks"][0,:6],z["cmd"][0,:5],z["side"][0],z["state"][0,0])
        except ValueError:
            return
        raise ValueError("Malformed request accepted")
    rejected(24,z["local"][0,:6])
    rejected(20,z["local"][0,:5])
    broken=z["local"][0,:6].copy()
    broken[0,1]=np.nan
    rejected(20,broken)
    if set(sys.modules)&{"torch","warp","sklearn","mujoco"}:
        raise RuntimeError("Unexpected training dependency")
    print("G18 portable local-only observer",tally)


if __name__=="__main__":
    main()
