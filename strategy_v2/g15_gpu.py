"""G15 CUDA entry. Reuse the frozen four-arm G12 runner, without writing to G12."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import numpy as np
from strategy_v2.g15_plan import OUT,SEEDS,N,DR,save,read,digest,checked,lock


def collect():
    protocol=lock()
    checked(read(OUT/"preflight.json")["protocol"]==protocol,"Run --prepare first")
    # Separate process entry only. The NumPy preflight never imports these modules.
    import torch
    import warp as wp
    import strategy_v2.g9_gpu as backend
    from strategy_v2.g12_gpu import G12
    from strategy_v2.mini_geometry import install
    backend.DR=DR
    info=install()
    save(OUT/"geometry.json",info)
    checked(torch.cuda.is_available(),"CUDA unavailable")
    runner=None
    for tag,seed in SEEDS.items():
        path=OUT/(tag+".npz")
        log=path.with_suffix(".json")
        if log.exists():
            checked(read(log)["protocol"]==protocol and read(log)["digest"]==digest(path),"Changed "+tag)
            continue
        checked(not path.exists(),"Unpaired array "+tag)
        t0=monotonic()
        if runner is None:
            free=torch.cuda.mem_get_info()[0]//2**20
            checked(N==480 and free>2300,"Check available GPU memory")
            print("GPU",torch.cuda.get_device_name(),"free MiB",free,"batch",N,flush=True)
            runner=G12(N,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            data=runner.collect(tag,seed)
        with TemporaryDirectory(dir=OUT) as tmp:
            dest=Path(tmp)/path.name
            np.savez_compressed(dest,**data)
            checked(not path.exists(),"Unexpected archive")
            dest.rename(path)
        meta=dict(tag=tag,seed=seed,protocol=protocol,digest=digest(path),seconds=round(monotonic()-t0,2),
            device=torch.cuda.get_device_name(),torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
            warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2))
        save(log,meta)
        print(meta,flush=True)


if __name__=="__main__":
    collect()
