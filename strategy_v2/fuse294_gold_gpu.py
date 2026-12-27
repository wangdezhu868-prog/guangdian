"""Guarded engine only. Same strategy_trials.trial, paired starts and camera inputs as stable294_gold."""
import sys
from time import monotonic
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from tempfile import TemporaryDirectory
import numpy as np
from strategy_v2.fuse294_gold import N,SEEDS,OUT,LAYOUTS,LOCK,KEEP,read,put,sha,check,seal,old,KEYS
from strategy_v2.g18_live import Adviser


def persist(path,d):
    with TemporaryDirectory(dir=OUT) as tmp:
        f=Path(tmp)/path.name
        with ZipFile(f,"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
            for k,v in d.items():
                with archive.open(k+".npy","w",force_zip64=True) as stream:
                    np.lib.format.write_array(stream,np.ascontiguousarray(v),allow_pickle=False)
        check(not path.exists(),"Existing recordings")
        f.rename(path)


def run(tag):
    check(tag in SEEDS,"Tag")
    protocol=seal()
    # The bounded force kernel must be installed before the first simulator is constructed.
    from strategy_v2.stable294_guarded import install,guard_layout
    engine=install()
    from strategy_v2.strategy_trials import trial,MatchRunner,ClosingSkills,protocol as existing
    from strategy_v2.mini_geometry import check_model
    from strategy_v2.stable294_gold_gpu import Trace
    import torch
    check(torch.cuda.is_available(),"CUDA required")
    check(engine["guarded_version"]==1 and engine["geometry"]==read(LOCK)["geometry"],"Guarded geometry")
    check(engine==read(LOCK)["engine"],"Reproduce original fuse294 guard configuration")
    check(existing()["sha256"]==read(LOCK)["ppo_sources"],"Changed PPO or simulator")
    put(OUT/"engine.json",engine)
    print("CUDA",torch.cuda.get_device_name(),"fuse294 + G18",tag,N,"guarded",engine["guarded_version"],flush=True)

    class Instrument(ClosingSkills):
        def evaluate(self,cars_v2,tracks,summary,opp_kin,ticks,active,golden=False):
            self.camera_tracks=tracks
            return super().evaluate(cars_v2,tracks,summary,opp_kin,ticks,active,golden)
        def execute(self,cars_v2,opp_kin,ticks,active,side_mask,chosen_skill,do_switch,cmd):
            self.trace.before(self,runner.arena,cars_v2,opp_kin,self.camera_tracks,active,chosen_skill,do_switch)
            ret=super().execute(cars_v2,opp_kin,ticks,active,side_mask,chosen_skill,do_switch,cmd)
            self.trace.after(self,cmd)
            return ret

    runner=None
    reference=old(tag)
    for pos,arm in enumerate(("ppo","g18")):
        path=OUT/(tag+"_"+arm+".npz")
        meta=path.with_suffix(".json")
        if meta.exists():
            m=read(meta)
            check((m["protocol"],m["order"],m["arm"],m["tag"],m["digest"],m["engine"])==
                (protocol,pos,arm,tag,sha(path),sha(OUT/"engine.json")),"Prior batch changed")
            if arm=="ppo":
                check(not any(m["reference_diff"].values()),"Archived disagreement")
            continue
        check(not path.exists(),"Orphan trajectory")
        start=monotonic()
        if runner is None:
            runner=MatchRunner(N,shared_localization=True)
            runner.skills=Instrument(N)
            check_model(runner.arena.model)
            guard_layout(runner.arena)
        trace=Trace(N,"ppo")
        visual=arm.startswith("g18")
        if visual:
            trace.adviser=Adviser(N)
        runner.skills.trace=trace
        result=trial(runner,["ppo"],list(KEEP),SEEDS[tag]-800000,LAYOUTS,True,tag=="noise")
        check(trace.t==400 and install()==engine,"Horizon or engine changed")
        board=runner.arena
        check(int(board.sim.opt.deterministic)==engine["mask"],"Inactive deterministic settings")
        d=trace.data
        if visual:
            m=trace.adviser
            check(np.array_equal(m.taken,d["route"]),"Decision execution")
            d.update(offered=m.offered,response=m.response,expected=m.expected,fast=m.fast)
        d.update({k:np.asarray(v) for k,v in result.items()})
        d.update(settled_q=board.settled_q.numpy().copy(),gold_mask=board.flags.numpy().copy(),peaks=board.peaks.numpy().copy())
        persist(path,d)
        drift={k:int((d[k]!=reference[k]).reshape(N,-1).any(1).sum()) for k in KEYS}
        log=dict(protocol=protocol,reference_diff=drift,arm=arm,tag=tag,order=pos,digest=sha(path),engine=sha(OUT/"engine.json"),
            device=torch.cuda.get_device_name(),valid=int(d["valid"].sum()),peaks=d["peaks"].tolist(),
            requested=int((d["route"]>0).sum()),seconds=round(monotonic()-start,3))
        put(meta,log)
        print(log,flush=True)
        if arm=="ppo":
            check(not any(drift.values()),"Old gold disagreement. Do not score selectively.")
        runner.skills.trace=None
        del trace,d,result


if __name__=="__main__":
    run(sys.argv[1])
