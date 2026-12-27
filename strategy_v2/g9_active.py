"""Additional active-only audit; terminal worlds can retain contact telemetry."""
import numpy as np
from pathlib import Path
from strategy_v2.g9_data import audit,read,digest,save,OUT,N,T,SEEDS


def main():
    rows={}
    for name in SEEDS:
        if not name.startswith("test"):
            continue
        z,keep=audit(name)
        idx=np.arange(N)
        side=idx%2
        ok=z["active"][0]&keep[:,None]
        q=z["qpos"][0]
        xy=q[:,:,:4].reshape(N,T,2,2)
        me=xy[idx,:,side]
        pressure=z["pressure"][0,idx,:,side]
        hit=z["contact"][0,idx,:,side]
        target=q[:,:,4:].reshape(N,T,32,3)[...,:2]-me[:,:,None,:]
        direction=np.concatenate([target,-target],-1).argmax(-1)
        matching=((direction[...,None]==np.arange(4))&hit[...,None]).any(-2)
        enemy=xy[idx,:,1-side]-me
        heading=np.concatenate([enemy,-enemy],-1).argmax(-1)
        disc=pressure[...,0]>0.
        rival=pressure[...,1]>0.
        rows[name]=dict(alive=int(ok.sum()),retained_disc_frames_after_end=int(hit[~ok].any(-1).sum()),
              disc_frames=int(hit[ok].any(-1).sum()),loaded_disc_frames=int(disc[ok].any(-1).sum()),
              disc_faces=int(disc[ok].sum()),disc_disagreement=int((~matching&disc)[ok].sum()),
              rival_faces=int(rival[ok].sum()),rival_disagreement=int((rival&(heading[...,None]!=np.arange(4)))[ok].sum()),
              wall_faces=int((pressure[ok,...,2]>0.).sum()))
    total={k:sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
    save(OUT/"active.json",dict(code=digest(Path(__file__)),source=digest(OUT/"report.json"),total=total,batches=rows))
    print(total)


if __name__=="__main__":
    main()
