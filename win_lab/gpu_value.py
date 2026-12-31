"""Train a four-action endgame value MLP on CUDA; verify identical decisions on CPU."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn


ARMS = ("direct", "poach", "sweep", "lock")
SEED = 81417
EPOCHS = 200
WIDTH = 16
DATA = Path(__file__).resolve().parent / "results"


def architecture():
    return nn.Sequential(nn.Linear(1, WIDTH), nn.Tanh(), nn.Linear(WIDTH, len(ARMS)))


def examples(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["split"], int(row["seed"]), row["team"])
            arm = row["arm"]
            if arm not in ARMS or arm in groups[key]:
                raise ValueError(f"Invalid or repeated branch at {key}, {arm}")
            groups[key][arm] = row
    splits = {"fit": [], "test": []}
    for (split, seed, team), branches in sorted(groups.items()):
        if split not in splits or set(branches) != set(ARMS):
            raise ValueError("Invalid split or a missing counterfactual")
        if len({(r["prefix"],r["observed_margin"]) for r in branches.values()}) != 1:
            raise ValueError("Branches must have identical decision-time history")
        row = branches[ARMS[0]]
        labels = [branches[a]["final"] for a in ARMS]
        rewards = [{"win": 1., "pending": .5, "loss": 0.}[value] for value in labels]
        if not all(v == float(branches[a]["utility"]) for a,v in zip(ARMS,rewards)):
            raise ValueError("Raw final result and reward do not agree")
        splits[split].append(dict(seed=seed, team=team, prefix=row["prefix"],
                                  margin=float(row["observed_margin"]), rewards=rewards, labels=labels))
    train, test = splits["fit"], splits["test"]
    if len(train) != 40 or len(test) != 64:
        raise ValueError("Expected the original 40 fit and 64 held-out prefixes")
    for field in ("seed","prefix"):
        if {e[field] for e in train} & {e[field] for e in test}:
            raise ValueError(f"Fit and test share {field}")
    return train, test


def tensors(records, device):
    # The sole input is available on the car from the last observed goal states.
    x = torch.tensor([[row["margin"]/45.] for row in records], dtype=torch.float32, device=device)
    y = torch.tensor([row["rewards"] for row in records], dtype=torch.float32, device=device)
    return x,y


def score(records, actions):
    c = Counter(row["labels"][int(i)] for row,i in zip(records,actions))
    n = len(records)
    return dict(n=n, wins=c["win"], losses=c["loss"], mass_pending=c["pending"],
                confirmed_win_rate=c["win"]/n, neutral_points_rate=(c["win"]+.5*c["pending"])/n,
                choices=dict(Counter(ARMS[int(i)] for i in actions)))


def bootstrap_difference(records, actions, reference):
    groups=defaultdict(list)
    for row,i,j in zip(records,actions,reference):
        groups[row["seed"]].append(row["rewards"][int(i)]-row["rewards"][int(j)])
    values=np.array([np.mean(v) for v in groups.values()])
    rng=np.random.default_rng(81724)
    ci=np.quantile(rng.choice(values,size=(4000,len(values))).mean(axis=1),[.025,.975])
    return dict(neutral_points_difference=float(values.mean()),seed_ci95=ci.tolist())


def cpu_model(artifact):
    model=architecture()
    model.load_state_dict({k: torch.tensor(v,dtype=torch.float32) for k,v in artifact["weights"].items()})
    return model.eval()


def train(path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch is required for training; use D:/CondaEnvs/yolo/python.exe on this host.")
    train_rows, test_rows = examples(path)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")
    model = architecture().to(dev)
    x, y = tensors(train_rows,dev)
    opt = torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=.02,foreach=False)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    wall_start=time.perf_counter()
    losses = []
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits,y)
        loss.backward()
        opt.step()
        if epoch in (0,EPOCHS-1):
            losses.append(float(loss.detach().cpu()))
    torch.cuda.synchronize(dev)
    elapsed=time.perf_counter()-wall_start
    model.eval()
    with torch.inference_mode():
        xt,_=tensors(test_rows,dev)
        cuda_pred=model(xt).sigmoid().cpu()
    state={k: v.detach().cpu().tolist() for k,v in model.state_dict().items()}
    on_cpu=cpu_model({"weights":state})
    with torch.inference_mode():
        xc,_=tensors(test_rows,"cpu")
        cpu_pred=on_cpu(xc).sigmoid()
    gpu_arms=cuda_pred.argmax(dim=1).numpy()
    cpu_arms=cpu_pred.argmax(dim=1).numpy()
    max_diff=float((cuda_pred-cpu_pred).abs().max())
    if not np.array_equal(cpu_arms,gpu_arms) or max_diff>1e-5:
        raise RuntimeError("CPU verification did not reproduce all CUDA actions")
    fixed_index=int(np.mean([r["rewards"] for r in train_rows],axis=0).argmax())
    baseline=np.full(len(test_rows),fixed_index)
    heldout_gpu, heldout_cpu=score(test_rows,gpu_arms),score(test_rows,cpu_arms)
    assert heldout_gpu==heldout_cpu
    device_evidence=dict(interpreter=sys.executable,torch_version=str(torch.__version__),
                         cuda_runtime=torch.version.cuda,card=torch.cuda.get_device_name(dev),
                         capability=list(torch.cuda.get_device_capability(dev)),input=str(x.device),
                         target=str(y.device),forward_logits=str(logits.device),loss=str(loss.device),
                         gradient=str(next(model.parameters()).grad.device),
                         optimizer_exp_avg=str(opt.state[next(model.parameters())]["exp_avg"].device),
                         peak_allocated_bytes=int(torch.cuda.max_memory_allocated(dev)),
                         synchronized_fit_wall_s=elapsed)
    return dict(source=str(path.name),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope="One decision at 90 s, all four counterfactual outcomes available in fit and test",
                feature="observed_margin/45",actions=ARMS,fit_prefixes=len(train_rows),
                test_prefixes=len(test_rows),fit_seed_count=len({r["seed"] for r in train_rows}),
                test_seed_count=len({r["seed"] for r in test_rows}),training_seed=SEED,epochs=EPOCHS,
                hidden=WIDTH,activation="tanh",output="sigmoid, neutral-points estimate per action",
                optimizer={"name":"AdamW","lr":.015,"weight_decay":.02,"full_batch":40},
                free_parameters=sum(p.numel() for p in model.parameters()),
                fit_bce_first_last_before_update=losses,
                gpu=device_evidence,heldout_cuda=heldout_gpu,heldout_cpu=heldout_cpu,
                cpu_check={"all_action_indices_equal":True,"max_abs_output_difference":max_diff},
                fixed_fit_best=ARMS[fixed_index],heldout_fixed=score(test_rows,baseline),
                paired_vs_fit_best=bootstrap_difference(test_rows,gpu_arms,baseline),
                heldout_all_fixed={a:score(test_rows,[i]*len(test_rows)) for i,a in enumerate(ARMS)},
                heldout_choices=[dict(seed=r["seed"],team=r["team"],observed_margin=r["margin"],
                                      chosen=ARMS[i],outcome=r["labels"][i])
                                 for r,i in zip(test_rows,gpu_arms)],
                weights=state)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,default=DATA/"endgame.csv")
    ap.add_argument("--output",type=Path,default=DATA/"gpu_value.json")
    ap.add_argument("--predict-margin",type=float,help="Run CPU inference with weights already in --output")
    args=ap.parse_args()
    if args.predict_margin is not None:
        model=cpu_model(json.loads(args.output.read_text(encoding="utf-8")))
        with torch.inference_mode():
            values=model(torch.tensor([[args.predict_margin/45.]],dtype=torch.float32)).sigmoid().flatten()
        print(json.dumps(dict(predicted=ARMS[int(values.argmax())],values=dict(zip(ARMS,values.tolist())))))
        return
    result=train(args.input)
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("gpu","heldout_cuda","cpu_check","heldout_fixed","paired_vs_fit_best")}))


if __name__=="__main__":
    main()
