"""Signed displacement from already synchronized tracking samples. No actuator access."""
import argparse,csv,json
from pathlib import Path
import numpy as np
FIELDS=("ms","x_mm","y_mm","ok")
def measure(rows,direction,max_gap_ms):
    if direction not in ("+x","-x","+y","-y"):raise ValueError("expected signed field axis")
    if not 0<max_gap_ms<=150:raise ValueError("invalid gap budget")
    d=np.asarray(rows,dtype=float)
    if d.ndim!=2 or d.shape[1]!=4 or not np.isfinite(d).all() or len(d)<4 or (d[:,3]!=1).any():
        raise ValueError("finite and trusted samples required")
    t=d[:,0]
    if t[0]>-150 or t[-1]<300 or (np.diff(t)<=0).any() or np.diff(t).max()>max_gap_ms:
        raise ValueError("missing or unordered time coverage")
    sign=1 if direction[0]=="+" else -1
    col=1 if direction[1]=="x" else 2
    ts=[-150,0,150,300]
    def disp(k):
        u=np.interp(ts,t,d[:,k])
        return u-u[1]
    v=sign*disp(col)
    w=disp(3-col)
    return dict(direction=direction,prior_150ms_mean_signed_mm_s=float(-v[0]/.15),
             signed_mm_150=float(v[2]),signed_mm_300=float(v[3]),cross_axis_mm_300=float(w[3]),
             behind_start_300=bool(v[3]<0),largest_gap_ms=float(np.diff(t).max()))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--axis",choices=("+x","-x","+y","-y"),required=True)
    p.add_argument("--gap",type=float,required=True)
    a=p.parse_args()
    with a.file.open(encoding="utf-8-sig",newline="") as f:
        r=csv.reader(f)
        if tuple(next(r))!=FIELDS:raise ValueError("expected "+str(FIELDS))
        print(json.dumps(measure(list(r),a.axis,a.gap),allow_nan=False))
if __name__=="__main__":main()
