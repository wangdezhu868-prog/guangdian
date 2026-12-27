"""Three-arm gold test with paired boards, swapped colors and a held-out DR seed."""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch

from strategy_v2.g3_train import OUT, PRIOR, digest
from strategy_v2.paired_review import MODELS, ROOT, MatchRunner, save
from strategy_v2.strategy_trials import RIVALS
from strategy_v2.arena_v2 import DomainRandomizationConfig

ARMS=("ppo","fine","g3")
OPPONENTS=("ppo","br2","br3","raid","buzzer")
SENSORS=("camera","tracker")
SEEDS=(15400000,15410000)


def schedule(root,seed,layouts):
    options={"ppo":MODELS["ppo"],"fine":PRIOR,"g3":root/"train"/"candidate.pt"}
    seeds,pairs,sensors=[],[],[]
    for arm in ARMS:
        us="nn:"+str(options[arm])
        for mode in SENSORS:
            for opponent in OPPONENTS:
                rival=RIVALS[opponent]
                for j in range(layouts):
                    for direction in (1,-1):
                        seeds.append(seed+j)
                        pairs.append((us,rival)[::direction])
                        sensors.append((False,mode=="tracker")[::direction])
    return seeds,pairs,sensors


def verify_onnx(root):
    import onnxruntime as ort
    from strategy_v2.policy_net import _ONNXStepWrapper,load_checkpoint
    dst=root/"train"/"candidate.pt"
    model,_=load_checkpoint(dst,device="cpu")
    ref=_ONNXStepWrapper(model).eval()
    session=ort.InferenceSession(str(dst.with_suffix(".onnx")),providers=["CPUExecutionProvider"])
    gen=np.random.default_rng(1204)
    h0=np.zeros((1,model.hidden_dim),np.float32)
    h1=h0.copy()
    maxerr=np.zeros(4)
    with torch.no_grad():
        for _ in range(120):
            x=gen.standard_normal((1,model.obs_dim)).astype(np.float32)
            y=[a.numpy() for a in ref(torch.from_numpy(x),torch.from_numpy(h0))]
            z=session.run(None,{"obs":x,"h_in":h1})
            maxerr=np.maximum(maxerr,[np.max(abs(a-b)) for a,b in zip(y,z)])
            h0,h1=y[-1],z[-1]
    if not np.all(maxerr<5e-5):
        raise ValueError(maxerr)
    return maxerr.tolist()


def run(root,layouts,part):
    if not torch.cuda.is_available() or not 1<=layouts<10000:
        raise ValueError("CUDA and 1..9999 layouts required")
    dst=root/"test"
    dst.mkdir(exist_ok=True)
    files=[Path(__file__),ROOT/"g3_train.py",ROOT/"arena_v2.py",ROOT/"match_runner.py",
           ROOT/"policy_net.py",ROOT/"skills.py",ROOT/"belief.py",ROOT/"opponent_model.py",
           ROOT/"hysteresis_switcher.py",ROOT/"obs_builder.py",ROOT/"strategy_trials.py",
           ROOT.parent/"win_lab"/"device_arena.py",ROOT.parent/"win_lab"/"warp_match.py",
           *(MODELS[k] for k in ("ppo","br2","br3")),PRIOR,
           root/"train"/"candidate.pt",root/"train"/"candidate.onnx"]
    meta=dict(arms=ARMS,sensors=SENSORS,opponents=OPPONENTS,seeds=SEEDS,layouts=layouts,
              dr_seed=15412040,shared_localization=True,learner_lidar=False,
              mode="gold only; primary g3 vs ppo, both cameras; tracker opponent separate",
              order="arm, opponent sensor, opponent, layout, candidate red then white",
              device=torch.cuda.get_device_name(),
              sha256={str(f):digest(f) for f in files})
    manifest=dst/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8"))!=json.loads(json.dumps(meta)):
        raise ValueError("Protocol differs from original")
    save(manifest,meta)
    save(dst/"onnx_check.json",dict(steps=120,max_abs_errors=verify_onnx(root)))
    runner=None
    for i,tag in enumerate(("standard","dr")):
        if part not in (tag,"all"):
            continue
        path=dst/(tag+".json")
        if path.exists():
            continue
        t0=monotonic()
        seeds,pairs,sensors=schedule(root,SEEDS[i],layouts)
        print("Starting",tag,len(seeds),"worlds",flush=True)
        if runner is None:
            runner=MatchRunner(len(seeds),shared_localization=True)
        raw=runner._run_period(seeds,pairs,golden=True,lidar_opponent=sensors,
                               dr_config=DomainRandomizationConfig() if i else None,
                               dr_seed=meta["dr_seed"])
        masks=runner.arena._lidar_mask.numpy().astype(bool)
        if not np.array_equal(masks,sensors):
            raise RuntimeError("Tracker leakage")
        valid=raw["valid"].astype(bool)
        n=len(seeds)
        r=raw["foul_counts"][np.arange(n),np.arange(n)%2]
        data={k:raw[k].tolist() for k in ("winner","gold_time","valid","health")}
        data.update(risk=r.tolist(),seconds=round(monotonic()-t0,2),candidate_trackers=0)
        save(path,data)
        print(tag,int(valid.sum()),"valid",data["seconds"],"seconds",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--layouts",type=int,default=16)
    p.add_argument("--part",choices=("all","standard","dr"),default="all")
    run(**vars(p.parse_args()))
