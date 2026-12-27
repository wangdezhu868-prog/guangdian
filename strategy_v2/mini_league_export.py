"""Compare the fixed-size portable ONNX policy with the trained recurrent policy on held-out observations."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
import torch

from strategy_v2.mini_league_score import digest,read
from strategy_v2.policy_net import load_checkpoint


def decisions(logits,term,mask):
    return np.where(mask>=.5,logits,-1.e9).argmax(-1),term.reshape(-1)>0


@torch.no_grad()
def check(directory):
    metadata=read(directory/"trained.json")
    for name,key in metadata["hashes"].items():
        if key!=digest(directory/name):
            raise ValueError(name)
    torch.set_num_threads(1)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(directory/"mini_gold.onnx"),sess_options=opts,
                                 providers=["CPUExecutionProvider"])
    model,_=load_checkpoint(directory/"mini_gold.pt",device="cpu")
    trace=directory/"holdout/replay.npz"
    with np.load(trace,allow_pickle=False) as z:
        obs,legal,active=z["obs"],z["legal"],z["active"].astype(bool)
    ticks,n,dim=obs.shape
    if (dim!=model.obs_dim or legal.shape!=(ticks,n,model.n_skills) or
        active.shape!=(ticks,n) or (active[1:]&~active[:-1]).any() or not active[0].all()):
        raise ValueError("bad replay")
    h=model.init_hidden(n)
    state=h.numpy().copy()
    errors=np.zeros(4)
    skill_diff=switch_diff=0
    latency=[]
    for t in range(ticks):
        outputs=model.forward_step(torch.from_numpy(obs[t]),h)
        h=outputs[-1]
        ids=np.flatnonzero(active[t])
        if not len(ids):
            continue
        expected=[a.numpy()[ids] for a in outputs]
        values=[]
        for i in ids:
            inputs=dict(obs=obs[t,i:i+1],h_in=state[i:i+1])
            start=perf_counter_ns()
            item=session.run(None,inputs)
            latency.append((perf_counter_ns()-start)/1.e6)
            values.append(item)
            state[i]=item[-1][0]
        port=[np.concatenate(v) for v in zip(*values)]
        # _ONNXStepWrapper exports the two scalar heads with an extra column axis.
        for k in (1,2):
            if port[k].shape!=(len(ids),1):
                raise ValueError("unexpected scalar head")
            port[k]=port[k][:,0]
        for i,(x,y) in enumerate(zip(expected,port)):
            if not (np.isfinite(y).all() and np.isfinite(x).all()) or x.shape!=y.shape:
                raise ValueError("bad output shape or nonfinite")
            errors[i]=max(errors[i],float(np.abs(y-x).max()))
        a,b=decisions(*expected[:2],legal[t,ids])
        c,d=decisions(*port[:2],legal[t,ids])
        skill_diff+=int((a!=c).sum())
        switch_diff+=int((b!=d).sum())
    return dict(model_sha256=digest(directory/"mini_gold.onnx"),trace_sha256=digest(trace),
                n_sequences=n,max_macro_ticks=ticks,n_decisions=len(latency),
                skill_mismatches=skill_diff,switch_mismatches=switch_diff,
                max_error=dict(zip(("skill_logits","term_logit","value","h_out"),errors.tolist())),
                cpu_step_ms=dict(zip(("p50","p95","p99"),np.percentile(latency,[50,95,99]).round(5).tolist())),
                torch=str(torch.__version__),ort=ort.__version__,scope="CPU single-step network, no downstream control")


if __name__=="__main__":
    import json
    p=ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=check(args.directory)
    print(data)
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
