"""Directional force stress. All solver, command, observation and game logic remains pinned."""
from argparse import ArgumentParser
import csv
import ctypes
import gc
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from strategy_v2 import mini_grip as g, mini_pulse_gpu as pulse
from strategy_v2.mini_pulse import read,digest,ROOT

base=pulse.base


class Capture:
    """Insert a force limit and a scoring latch into the guarded simulation graph."""
    def __init__(self, ar, n):
        import warp as wp
        from strategy_v2.mini_grip_kernel import constrain,finish
        self.launch_original,self.wp,self.ar=wp.launch,wp,ar
        self.limit,self.latch=constrain,finish
        self.config=wp.zeros((n,3),dtype=int,device="cuda:0")
        self.log=wp.zeros((n,8),dtype=int,device="cuda:0")
        self.calls=[0,0]

    def launch(self,*args,**kw):
        result=self.launch_original(*args,**kw)
        kernel=args[0] if args else kw["kernel"]
        if kernel is self.ar._drive_v2 or kernel is self.ar._goals:
            inputs=args[2] if len(args)>2 else kw["inputs"]
            if kernel is self.ar._drive_v2:
                self.calls[0]+=1
                self.launch_original(self.limit,self.log.shape[0],
                      [inputs[0],inputs[1],inputs[4],self.config,self.log],device=kw["device"])
            else:
                self.calls[1]+=1
                self.launch_original(self.latch,self.log.shape[0],[inputs[4],self.log],device=kw["device"])
        return result

    def run(self,runner,planes,domain,seed,group):
        codes,refs,config=g.schedule(domain,seed,group)
        self.config.assign(config)
        self.log.zero_()
        with patch.object(pulse,"ARMS",g.ARMS),patch.object(pulse,"TIMING",g.TIMING):
            rows=pulse.run(runner,planes,domain,group,(codes,refs))
        for r,stats in zip(rows,self.log.numpy().copy(),strict=True):
            if stats[0]!=r["steps"] or stats[2]:
                raise ValueError(f"invalid physics prefix {stats} {r}")
            r["first_clip"]=int(stats[3])-1
            r.update({key:int(v) for key,v in zip(g.DIRECTIONS,stats[4:],strict=True)})
        g.verify(rows,domain,seed,group)
        return rows


def main(dest, resume=False, trim_self=False):
    print("available MiB",base.check_resources(startup=True),flush=True)
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<4*1024**3:
        raise RuntimeError("CUDA with 4 GiB free required")
    torch.cuda.set_per_process_memory_fraction(.42)
    from strategy_v2 import arena_v2 as ar
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner
    engine,planes=install(),base.nominal()
    ref=read(g.ORIGIN/"finished.json")
    files=ref["sha256"].copy()
    for k,h in files.items():
        if digest(ROOT.parent/k)!=h:
            raise ValueError("changed baseline dependency "+k)
    for file in ("mini_grip.py","mini_grip_kernel.py","mini_grip_gpu.py"):
        files["strategy_v2/"+file]=digest(ROOT/file)
    meta=dict(engine=engine,planes=planes,dr_seed=base.DR_SEED,device=torch.cuda.get_device_name(),
              sha256=files,baseline=digest(g.ORIGIN/"finished.json"),arms=g.ARMS,modes=g.MODES,
              design=g.DESIGN,primary=g.PRIMARY,ratio=.80,files={},
              schedule={g.name(d,b,i):g.p.stamp(g.schedule(d,b,group)) for d,b,i,group in g.batches()})
    meta=json.loads(json.dumps(meta))
    if any(meta[k]!=ref[k] for k in ("device","engine","planes","dr_seed")) or resume!=dest.exists():
        raise ValueError("unexpected hardware, engine or destination")
    if resume:
        base.resume(dest,meta,[dest/f for f in meta["schedule"]])
    n=g.SIZE*len(g.ARMS)
    cap=Capture(ar,n)
    with patch.object(cap.wp,"launch",cap.launch):
        runner=MatchRunner(n,shared_localization=True)
    if not 1<=cap.calls[0]==cap.calls[1]:
        raise RuntimeError(f"missed graph capture {cap.calls}")
    guard_layout(runner.arena)
    print("capture",cap.calls,base.check_resources(),flush=True)
    if trim_self:
        gc.collect()
        k=ctypes.WinDLL("kernel32",use_last_error=True)
        if not k.K32EmptyWorkingSet(ctypes.c_void_p(-1)):
            raise ctypes.WinError()
        print("after worker trim MiB",base.check_resources(),flush=True)
    for d,b,i,group in g.batches():
        name=g.name(d,b,i)
        if name in meta["files"]:
            continue
        start=monotonic()
        rows=cap.run(runner,planes,d,b,group)
        if not dest.exists():
            dest.mkdir(parents=True)
            save(dest/"protocol.json",meta)
        path=dest/name
        with path.open("x",encoding="utf8",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
        meta["files"][name]=digest(path)
        save(path.with_suffix(".json"),dict(sha256=meta["files"][name]))
        print(name,len(rows),"control matches",4*len(group),"s",round(monotonic()-start,2),flush=True)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--trim-self",action="store_true")
    main(**vars(parser.parse_args()))
