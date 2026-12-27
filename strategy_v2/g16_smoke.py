"""G16 isolated, CPU-only observer self-test."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))


def main():
    for f,h in json.loads((root/"SHA256.json").read_text("utf8")).items():
        if hashlib.sha256((root/f).read_bytes()).hexdigest()!=h:
            raise ValueError("Changed "+f)
    from strategy_v2.g16_live import Driver
    model=Driver()
    with np.load(root/"examples.npz",allow_pickle=False) as data:
        x=dict(data)
    for i,s in enumerate(x["side"]):
        model.reset()
        got=model.advise(20,x["local"][i],x["tracks"][i],x["command"][i],int(s),x["state"][i])
        target=int(x["skill"][i])
        if (got["skill"] if got["skill"] is not None else -1)!=target:
            raise ValueError("Wrong action")
        np.testing.assert_allclose([got["lower_gain"],got["upper_risk"],got["mean_gain"]],x["expected"][i],atol=2.e-6,rtol=0.)
    if set(("torch","warp","mujoco","mujoco_warp","sklearn"))&set(sys.modules):
        raise ValueError("Unexpected imports")
    print("G16 NumPy only",len(x["side"]),"cases")


if __name__=="__main__":
    main()
