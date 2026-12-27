"""Observation-only alternatives and class-aware correction of plate memory. No device I/O."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from hardware_v3.stop.log import check
from vision.detect import VALUES
from . import contact_view as cv, push_memory as pm

CASES = {"center":pm.ROOT/"contact_red.json",
         **{s:pm.ROOT.parent/"push_trials"/"logs"/(s+".json")
            for s in ("upper","lower","stagger","near")}}
DIAMETER = pm.RADIUS*2


def paired(hypotheses, measurements):
    """Hungarian-style rectangular matching. A label can occur more than once."""
    a, b = pm.points(hypotheses), pm.points(measurements)
    cost = np.linalg.norm(a[:,None,:]-b[None,:,:], axis=-1)
    for i, h in enumerate(hypotheses):
        for j, p in enumerate(measurements):
            if any(h[k] != p[k] for k in ("team","kind") if "unknown" not in (h[k],p[k])):
                cost[i,j] = np.inf
    fallback = np.full((len(a), len(a)), DIAMETER)
    r,c = linear_sum_assignment(np.column_stack((cost, fallback)))
    return {int(i):int(j) for i,j in zip(r,c) if j < len(b)}


class Center:
    """OpenCV constant velocity filter in mm and frames. SORT position/velocity noise ratios."""
    def __init__(self, point):
        k = self.kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        k.transitionMatrix = np.eye(4)+np.eye(4, k=2)
        k.measurementMatrix = np.eye(2,4)
        k.errorCovPost = np.diag([10., 10., 1e4, 1e4])
        k.processNoiseCov = np.diag([1., 1., .01, .01])
        k.measurementNoiseCov = np.eye(2)
        k.statePost = np.array([[*point,0.,0.]], dtype=float).T.copy()
        self.xy = point.copy()
        self.age = 0

    def step(self):
        self.age += 1
        return self.kf.predict()[:2,0].copy()

    def observe(self, point):
        last = self.xy
        elapsed = self.age
        self.xy = point.copy()
        self.age = 0
        self.kf.correct(point.reshape(2,1))
        return (point-last)/elapsed


class Follow:
    """One track per first-frame observation, no access to identity or contact annotations."""
    def __init__(self, *, physical=True):
        self.t = None
        self.sim = pm.PushMemory(mode="free") if physical else None

    def update(self, row):
        t, end = row["ms"], row["decision"]
        check(end == t+100 and (self.t is None or t == self.t+150), "bad exposure cadence")
        hits = row["pieces"]
        z = pm.points(hits)
        odo = np.asarray([row["start"],row["end"]], float)
        check(odo.shape == (2,2) and np.isfinite(odo).all(), "invalid odometry")
        if self.t is None:
            self.labels = pm.pack(z, hits)
            self.filters = [Center(x) for x in z]
            if self.sim is not None:
                self.sim.initialize(t, odo[0], hits)
            velocity = np.zeros_like(z)
        else:
            if self.sim is not None:
                self.sim.propagate(t, odo[0])
            pred = pm.pack([f.step() for f in self.filters], self.labels)
            velocity = np.zeros((len(pred),2))
            for i,j in paired(pred, hits).items():
                velocity[i] = self.filters[i].observe(z[j])
            # Evaluate the extra contact model only in the branch comparison.
            if self.sim is not None:
                physical = pm.pack(self.sim.xy*1000, self.labels)
                for i,j in paired(physical, hits).items():
                    self.sim.xy[i] = z[j]*.001
        self.t = t
        out = {"kalman":[], "two_frame":[]}
        if self.sim is not None:
            self.sim.propagate(end, odo[1])
            out["physical"] = pm.pack(self.sim.xy*1000, self.labels)
        for i, f in enumerate(self.filters):
            if f.age:
                continue
            s = f.kf.statePost[:,0]
            for key, xy, v in (("kalman",s[:2],s[2:]), ("two_frame",f.xy,velocity[i])):
                x,y = xy+v*((end-t)/150)
                out[key].append(dict(self.labels[i], x=float(x), y=float(y)))
        return out


def play(stream):
    tracker = Follow()
    for r in stream:
        yield dict(ms=r["decision"], positions=tracker.update(r))


def signed(label):
    if not label:
        return None
    team, kind = label.split("_", 1)
    if team not in ("white","red") or kind not in VALUES:
        return None
    return VALUES[kind]*(1 if team=="red" else -1)


def value_scores(data, frames):
    """Only audit here, after all estimates are frozen. Match at scoring time, not exposure."""
    ref = data["reference"]
    first = next(c["ms"] for c in ref["contacts"] if c["plate"])
    out = {}
    for i, frame in enumerate(frames):
        if data["packets"][i]["ms"] <= first:
            continue
        truth = ref["snapshots"][2*i+1]
        check(frame["ms"] == truth["ms"], "wrong target time")
        for name, positions in frame["positions"].items():
            z = out.setdefault(name,dict(n=0, hits=0, extra=0, exact=0, value=0, opposite=0, unknown=0))
            matches, extra = cv.centers(positions, truth)
            z["extra"] += extra
            z["n"] += len(matches)
            for m,label in zip(matches,ref["labels"],strict=True):
                if m["error"] is None:
                    continue
                z["hits"] += 1
                a,b = signed(m["pred"]),signed(label)
                if a is None:
                    z["unknown"] += 1
                else:
                    z["value"] += int(a == b)
                    z["opposite"] += int(a*b < 0)
                    z["exact"] += int(m["pred"] == label)
    return out


def assess(raw):
    data = json.loads(raw)
    rec = data["record"]
    stream = pm.inputs(data["packets"],rec["moving_samples"],[r["tick_ns"] for r in rec["rows"][:-1]])
    frames = list(play(stream))
    for frame, prev in zip(frames,pm.replay(data),strict=True):
        for name in ("hold","translate","full","all"):
            frame["positions"][name] = prev["positions"][name]
    cv.audit(data)
    return dict(input_sha256=sha256(raw).hexdigest(), scores=value_scores(data,frames))


def study():
    cases = {k:assess(p.read_bytes()) for k,p in CASES.items()}
    joined = {}
    for name, case in cases.items():
        if name == "center":
            continue
        for method, row in case["scores"].items():
            target = joined.setdefault(method,dict.fromkeys(row,0))
            for key, v in row.items():
                target[key] += v
    return dict(source="synthetic",sent_frames=0,cases=cases,additional=joined)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    report = study()
    if args.save:
        cv.write(args.save,report)
    for key,val in report["cases"].items():
        print(key, {m:(r["hits"],r["value"],r["opposite"]) for m,r in val["scores"].items()})
    print(report["additional"])
