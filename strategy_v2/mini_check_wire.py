"""Full archived G19 PPO requests vs the actual D/GMR encoder (CPU, no serial)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
import torch

from hardware_v3.electronics.chassis_link import body_velocity, tx
from strategy_v2.mini_motion import translated


def audit():
    root = Path(__file__).resolve().parent / "results/g19/test"
    rows = []
    for domain in ("fixed", "noise"):
        f = root / domain / "ppo.npz"
        meta = json.loads(f.with_suffix(".json").read_text(encoding="utf8"))
        if meta["train"] or meta["tag"] != domain or meta["key"] != "ppo" or sha256(f.read_bytes()).hexdigest()!=meta["raw"]:
            raise ValueError("unexpected holdout input")
        with np.load(f, allow_pickle=False) as data:
            active = data["active"] & data["valid"].astype(bool)[:,None]
            cmd = data["cmd"][:,:,0,:][active]
        for wheel_limit in (.30,.65):
            mapped,rejected=translated(torch.from_numpy(cmd),wheel_limit)
            simulated=(mapped.numpy()*1000).round().astype(int)
            expected=[]
            for x,y in cmd.tolist():
                a,b,z = struct.unpack(">hhh",tx(*body_velocity(x,y,0.,0.,wheel_limit))[3:9])
                if z!=0 or abs(a)+abs(b)>wheel_limit*1000:
                    raise ValueError("wheel budget or yaw")
                expected.append((a,-b))
            err=np.abs(simulated-np.asarray(expected))
            if err.any() or rejected.any():
                raise ValueError(f"wire mismatch on {domain} with limit {wheel_limit}")
            rows.append(dict(domain=domain,digest=meta["raw"],limit=wheel_limit,
                             frames=len(cmd),moving=int(np.count_nonzero((cmd!=0).any(1))),
                             maximum_mm_s=int(err.max())))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    data=audit()
    print(data)
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
