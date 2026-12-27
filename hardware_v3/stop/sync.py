"""Map independent CLOCK_BOOTTIME clocks using bounded simultaneous optical changes.

No network, GPIO triggering or assumptions about equal boot epochs. Feasible
affine transforms are the intersection of linear half-planes in rate/offset.
"""
from __future__ import annotations
import itertools
import math
import numpy as np
from .log import check,stamp


def changes(rows,levels,readout_ms):
    """Return conservative transition brackets for shutter/exposure and missed samples."""
    dark,bright=levels
    check(0<=dark<bright<=255 and 0<=readout_ms<100.,"invalid light calibration")
    intervals=[]
    known=None
    prev=-1
    for r in rows:
        t=stamp(r["sensor_ns"])
        value=r["level"]
        exposure=r["exposure_us"]
        check(t>prev and 0<=value<=255 and 0<exposure<1.e6,"bad light sample")
        prev=t
        current=0 if value<=dark else 1 if value>=bright else None
        if current is None: continue
        if known is not None and known[0]!=current:
            intervals.append((known[1],t+math.ceil(exposure*1.e3+readout_ms*1.e6),current))
        known=current,t
    return intervals


class ClockMap:
    def __init__(self,meta,ref,body_light,spec):
        check(meta["source"]==ref["source"] and meta["clock"]==ref["clock"]=="CLOCK_BOOTTIME"
              and meta["run_id"]==ref["run_id"] and meta["boot"] and ref["boot"],"session mismatch")
        self.x0=self.y0=0
        self.bounds=None
        self.report=dict(mode=spec["mode"])
        if spec["mode"]=="shared_host":
            check(meta["boot"]==ref["boot"],"cannot claim a shared clock across hosts")
            self.vertices=np.array([[1.,0.]])
            return
        check(spec["mode"]=="optical","unknown clock mode")
        a=changes(ref["light"],spec["overhead_levels"],0.)
        b=changes(body_light,spec["onboard_levels"],spec["onboard_readout_bound_ms"])
        check(len(a)==len(b) and 4<=len(a)<=24 and [z[2] for z in a]==[z[2] for z in b],
              "missing, extra or reversed optical edge")
        check(a[1][1]<a[-2][0] and b[1][1]<b[-2][0],"sync edges do not bracket the trial")
        for seq in (a,b):
            check(all(x[1]<y[0] for x,y in zip(seq,seq[1:])),"overlapping transition intervals")
            # At least two clearly different inter-edge delays avoid accepting
            # a periodic light source shifted by an unknown whole cycle.
            shortest=max(y[0]-x[1] for x,y in zip(seq,seq[1:]))
            longest=min(y[1]-x[0] for x,y in zip(seq,seq[1:]))
            check(shortest>longest,"require visibly aperiodic optical sequence")
        self.x0=a[0][0]
        self.y0=b[0][0]
        self.bounds=(a[1][1],a[-2][0])
        ppm=spec["rate_error_ppm"]
        check(0<ppm<1.e5,"check oscillator bound")
        # For each transition, s*x_low+b <= y_high and s*x_high+b >= y_low.
        rows=[(1.,0.,1+ppm*1.e-6),(-1.,0.,-1+ppm*1.e-6)]
        for (al,ah,_),(bl,bh,_) in zip(a,b):
            rows.extend([((al-self.x0)/1e9,1.,(bh-self.y0)/1e9),
                         (-(ah-self.x0)/1e9,-1.,-(bl-self.y0)/1e9)])
        A=np.asarray(rows)[:,:2]
        rhs=np.asarray(rows)[:,2]
        verts=[]
        for i,j in itertools.combinations(range(len(rows)),2):
            mat=A[[i,j]]
            if abs(np.linalg.det(mat))<1.e-12: continue
            p=np.linalg.solve(mat,rhs[[i,j]])
            if (A@p<=rhs+1e-10).all(): verts.append(p)
        check(bool(verts),"inconsistent optical brackets")
        self.vertices=np.asarray(verts)
        self.report.update(transitions=len(a),rate_ppm_range=((self.vertices[:,0]-1)*1.e6)[
            [self.vertices[:,0].argmin(),self.vertices[:,0].argmax()]].tolist(),
            reference_interval_ns=self.bounds)

    def map(self,reference_ns):
        """Return nominal onboard time and uncertainty in ns, refusing extrapolation."""
        x=stamp(reference_ns)
        if self.bounds is None: return x,0
        check(self.bounds[0]<=x<=self.bounds[1],"unbracketed clock sample")
        candidates=self.vertices[:,0]*((x-self.x0)/1e9)+self.vertices[:,1]
        # One affine map for all frames. Bound against every feasible extreme.
        center=candidates.mean()
        return self.y0+round(center*1.e9),int(math.ceil(max(abs(candidates-center))*1.e9))
