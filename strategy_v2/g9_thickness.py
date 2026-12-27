"""T03a manufacturing sensitivity using final geometry assumptions. No hardware load measurements."""
from pathlib import Path
import numpy as np
from strategy_v2.g9_data import OUT,ROOT,FT,load,digest,read,save,checked,plate_bits
from strategy_v2.g9_report import evaluate
from strategy_v2.g9_warn import counts
from strategy_v2.g9_targets import diagnostic
from strategy_v2.g9_stress import estimate
from strategy_v2.g9_live import predict,read_model


def main():
    src=ROOT.parent/"hardware_v3"/"tactile"/"response.json"
    geometry=read(src)
    checked(geometry["source"]=="synthetic_nominal_geometry_only","Unexpected hardware data type")
    mass=geometry["moving_g"]/1000.
    d=load("test")
    m=d["measured"]
    a,_=estimate()
    threshold=read(OUT/"warning.json")["fused"]["same_but_slow"]["cut"]
    model=read_model(OUT/"diagnostic.npz")
    report=dict(code=digest(Path(__file__)),mechanics=digest(src),moving_g=geometry["moving_g"],
                on_N=geometry["center_force_N"],rows=[],
                approximation="150ms final substeps + 150ms backward difference. 2x scale is a stress test, not a measured transient.")
    for cfg in geometry["thickness_cases"]:
        for scale in (1.,2.):
            for share in (1.,.5):
                force=np.maximum(share*m+mass*scale*a,0.)
                bits=plate_bits(force,on=cfg["center_N"])
                act,_,_=evaluate(d,bits)
                x,y,k=diagnostic(d,bits,2)
                q=predict(x,model)
                pressed=bits[k,FT+8]
                unloaded=(m[k,FT+7]==0.)
                row=dict(t_mm=cfg["t_mm"],free_mm=cfg["free_mm"],on_N=cfg["center_N"],gain=scale,share=share,
                    requests=int((act!=0).sum()),wins=int(d["win"][np.arange(len(act)),act][d["keep"]].sum()),
                    signals=int(pressed.any(1).sum()),unloaded_episodes=int((pressed.any(1)&unloaded.all(1)).sum()),
                    unloaded_faces=int((pressed&unloaded).sum()),warning=counts(y[:,4]>0,q[:,4],threshold))
                report["rows"].append(row)
                if cfg["free_mm"]==23.:
                    print(row["t_mm"],scale,share,row["unloaded_episodes"],row["unloaded_faces"],row["warning"]["precision"])
    save(OUT/"thickness.json",report)


if __name__=="__main__":
    main()
