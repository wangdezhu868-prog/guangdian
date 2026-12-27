"""CPU-only callback test using G16 PPO observations and the archived per-row G11 decisions."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys
import csv
from types import SimpleNamespace as Struct
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from strategy_v2 import stable294_gold_gpu as g
from strategy_v2.stable294_gold import SRC,OUT,check
from strategy_v2.stable294_gold_eval import predictions,dry_run,compare_bits


def test():
    import torch
    check(not torch.cuda.is_initialized(),"Unexpected device")
    p=SRC.parent/"g16"
    with (p/"pairs.csv").open(encoding="utf-8-sig") as f:
        expected=[{"ppo":0,"race":20,"late":24}[r["vision_arm"]] for r in csv.DictReader(f)]
    for block,tag in enumerate(("main_A","main_B","random_A","random_B")):
        with np.load(p/(tag+".npz"),allow_pickle=False) as src:
            o={k:src[k][0] for k in ("active","local","cmd","tracks","state","qpos","skills")}
        n=480
        a=Struct(golden=True,max_control_steps=400,data=Struct())
        b=Struct()
        as_t=torch.as_tensor
        rec=g.Trace(n,"vision")
        rec.t=11
        me=rec.me
        b.exec_meta=torch.zeros(n,2,6)
        drive=torch.zeros(n,2,2)
        for t in range(11,25):
            k=max(0,t-12)
            a._controls=t
            a.data.qpos=as_t(o["qpos"][:,k])
            prior=o["state"][:,int(t==24)]
            b.best_aff=torch.zeros(n,2,12,5)
            for m,skill in enumerate((0,2,10)):
                b.best_aff[:,:,skill,0]=as_t(prior[:,m,None]<1.e4)
                b.best_aff[:,:,skill,4]=as_t(prior[:,m,None])
            old,chosen,switch=[as_t(np.repeat(prior[:,j,None].astype(np.int32),2,axis=1)) for j in range(3,6)]
            b.exec_skill=old
            tr=as_t(np.repeat(o["tracks"][:,k,None],2,axis=1))
            active=as_t(o["active"][:,k])
            cars=torch.zeros(n,2,2)
            # Recorded local fields substitute only for the sensor layer. Test the actual window and command adapter.
            with patch.object(g,"local",return_value=o["local"][:,k].copy()),patch.dict(
                     sys.modules,warp=Struct(to_torch=lambda x:x)):
                rec.before(b,a,cars,cars,tr,active,chosen,switch)
            check(np.array_equal(chosen.numpy()[np.arange(n),1-rec.s],prior[:,4]),"Opponent proposal overwritten")
            drive.numpy()[rec.order]=o["cmd"][:,k]
            b.exec_skill=chosen
            rec.after(b,drive)
        check(predictions(rec.data).tolist()==expected[block*n:block*n+n],"Wrong historical G11 decisions")
        print("Archived decision check",tag,n,np.unique(rec.data["route"],return_counts=True))
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/"example.npz"
        g.persist(path,rec.data)
        with np.load(path,allow_pickle=False) as z:
            for k,v in rec.data.items():
                check(compare_bits(z[k],v),"Serialization "+k)
    check(not torch.cuda.is_initialized(),"Unexpected device")
    dry_run()


if __name__=="__main__":
    test()
