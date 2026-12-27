"""Measure actual detector + geometry + filter coverage, not injected detections."""
from collections import Counter
import json
from time import perf_counter
import numpy as np
import cv2

from hardware_v3.rival.rig import ideal_calibrations
from hardware_v3.rival.tracker import RivalTracker
from .infer import GroundDetector,DEFAULT
from .scenes import scene


def perc(v):
    return [round(a,3) for a in np.percentile(v,[50,90,95]).tolist()] if len(v) else None


def path(j,seq):
    # Constant opponent style for the sequence. The first half approaches
    # the camera while strafing; after reversal it moves away.
    u=j*.05
    x=455.+270.*(seq%5)+190.*np.cos(u*2.1)
    y=255.*np.sin(u*2.7+seq*.3)
    return x,y,.36*np.sin(seq)


def cycle(detector,novel,n=20,frames=64):
    pose=(390.,1000.,0.)
    cals=ideal_calibrations(plane_z_mm=17.)
    filters=[RivalTracker({"front":cals["front"]},min_score=detector.threshold,sigma_accel=a)
             for a in (1300.,4500.)]
    reports=[]
    data=[]
    for seq in range(n):
        seed=650000+(5000 if novel else 0)+seq
        for tr in filters:tr.reset()
        for j in range(frames):
            x,y,a=path(j,seq)
            t=j*.05
            im,tag=scene(seed,novel,True,(x,y,a))
            outputs=detector.detect(im,"front",t)
            truth=np.array([pose[0]+116.+x,pose[1]+y])
            raw=None
            if outputs:
                try:
                    m=filters[0].cameras["front"].project(outputs[0],pose,min_score=detector.threshold)
                    raw=m.xy
                except ValueError:
                    pass
            fixes=[tr.update(outputs,lambda _:pose,t+.02) for tr in filters]
            def error(pt):
                return np.linalg.norm(pt-truth) if pt is not None else -1.
            data.append([seq,j,tag[0],len(outputs),error(raw),*[error(f.xy if f else None) for f in fixes]])
    rows=np.array(data)
    for i,tr in enumerate(filters):
        accepted=rows[:,5+i]>=0
        eligible=rows[:,2]>0
        common=accepted&eligible
        intervals=[]
        for seq in range(n):
            times=rows[common&(rows[:,0]==seq),1]
            intervals.append(float(np.diff(np.r_[-1,times,frames]).max())*.05)
        assert (rows[accepted,4]>=0).all()
        reports.append(dict(sigma=tr.sigma_accel,total=len(rows),visible=int(eligible.sum()),
                     called=int(rows[:,3].sum()),fixes=int(accepted.sum()),matched=int(common.sum()),
                     clipped_fixes=int((accepted&~eligible).sum()),sequences=n,
                     recovered_sequences=int(len(np.unique(rows[common,0]))),
                     accepted_within150=int((common&(rows[:,5+i]<=150.)).sum()),
                     paired_raw_mm=perc(rows[common,4]),filtered_mm=perc(rows[common,5+i]),
                     worst_gap_per_sequence_s=perc(intervals)))
    return reports,rows


def main(dest=DEFAULT):
    cv2.setNumThreads(1)
    model=GroundDetector(dest)
    out=dict(model_threshold=model.threshold,scope="synthetic, one camera, mm, 20 Hz simulated time, nominal intrinsics, fixed known pose")
    for novel in (False,True):
        key="novel" if novel else "standard"
        report,data=cycle(model,novel)
        out[key]=report
        np.save(dest/("track_"+key+".npy"),data,allow_pickle=False)
        print(key,report[-1],flush=True)
    (dest/"tracks.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",default=DEFAULT.name)
    main(DEFAULT.parent/parser.parse_args().run)
