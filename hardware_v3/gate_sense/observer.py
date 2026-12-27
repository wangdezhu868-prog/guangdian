"""Shadow-only gate crossing evidence on the on-board field clock.

Reuse NearStack, mind_camera.combine and PoseBuffer. Implements SORT-style
constant-velocity tracking using OpenCV and SciPy's global one-to-one assignment.
A prediction can only suggest a match. It never supplies a crossing or a score.
"""
from __future__ import annotations
from collections import deque, Counter
from dataclasses import dataclass
import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from vision.tracking import VALUES
from vision_net.infer import LIMITS
from .geometry import RAD,TEAMS,margin,in_body,shadow,to_world

MAX_AGE=.15
MAX_DT=.20
MAX_TRACKS=32


@dataclass(frozen=True)
class ErrorBudget:
    """Example one-sided allowances. Replace from held-out runs on the built robot."""
    projection_mm:float=8.
    position_mm:float=12.
    angle_deg:float=1.
    line_mm:float=2.
    timing_mm:float=3.

    def __post_init__(self):
        if not all(math.isfinite(a) and a>=0 for a in vars(self).values()):
            raise ValueError("invalid error budget")

    def at(self,distance):
        return (self.projection_mm+self.position_mm+self.line_mm+self.timing_mm+
                2*distance*math.sin(math.radians(min(180.,self.angle_deg))*.5))


def kalman(xy):
    k=cv2.KalmanFilter(4,2,0,cv2.CV_64F)
    k.statePost=np.asarray([*xy,0.,0.],np.float64)[:,None]
    k.errorCovPost=np.diag([100.,100.,250000.,250000.])
    k.measurementMatrix=np.eye(2,4,dtype=np.float64)
    k.measurementNoiseCov=np.eye(2,dtype=float)*100.
    return k


class Track:
    def __init__(self,idx,sample):
        self.id=idx
        self.k=kalman(sample["xy"])
        self.t=sample["t"]
        self.history=deque(maxlen=4)
        self.identity=None
        self.pending=None
        self.agreed=None
        self.count=0
        self.state="unconfirmed"
        self.last=sample
        self.step(sample,new=True)

    def predict(self,t):
        """Do not commit until a real detection has matched the track."""
        dt=t-self.t
        F=np.eye(4)
        F[0,2]=F[1,3]=dt
        G=np.vstack((.5*dt*dt*np.eye(2),dt*np.eye(2)))
        self.k.transitionMatrix=F
        self.k.processNoiseCov=G@G.T*2000.**2
        return (F@self.k.statePost).ravel()[:2]

    def step(self,sample,new=False,ambiguous=False):
        self.last=sample
        if not new:
            self.predict(sample["t"])
            self.k.predict()
            self.k.correct(np.asarray(sample["xy"],dtype=float)[:,None])
        self.t=sample["t"]
        self.state="unconfirmed"
        if ambiguous:
            self.history.clear()
            self.pending=self.agreed=self.identity=None
            self.count=0
            self.state="ambiguous"
            return None
        label=sample["label"]
        self.history.append((self.t,label))
        votes=[k for t,k in self.history if self.t-t<=.32 and k is not None]
        if not label or len(votes)<2 or len(set(votes))!=1:
            self.pending=None
            self.count=0
            self.state="identity_uncertain"
            return None
        if self.identity!=label:
            self.agreed=self.pending=None
            self.count=0
            self.identity=label
        team,kind=label
        m=margin(sample["xy"],team)
        k=margin(self.k.statePost[:2,0],team)
        tol=sample["band"]
        hit=1 if min(k,m)>tol else -1 if max(k,m)<-tol else 0
        if not hit:
            self.state="edge_uncertain"
            self.count=0
            self.pending=None
            return None
        if self.pending!=hit:
            self.pending=hit
            self.since=self.t
            self.count=1
        else:
            self.count+=1
        if self.count<2: return None
        previous=self.agreed
        self.agreed=(hit,self.t)
        self.state="inside" if hit==1 else "outside"
        if not previous or previous[0]==hit or self.t-previous[1]>1.4:
            return None
        return dict(track=self.id,team=team,kind=kind,nominal_value=VALUES[kind],
                    direction="enter" if hit==1 else "leave",
                    bracket_s=[previous[1],self.since],confirmed_exposure_s=self.t)


class GateObserver:
    """One observer per vehicle per round. Use only on the sequential inference thread.

    centers maps camera name to measured local (x_forward, y_right) mm. Each packet
    must preserve the camera exposures from NearStack.infer. Position is read at
    exposure, not at publication. 'now' on the same clock is inference completion.
    """
    def __init__(self,team,centers,*,budget=ErrorBudget(),generation=None):
        if team not in TEAMS or not centers: raise ValueError("team and lens centers")
        self.team=team
        self.centers={k:np.asarray(v,dtype=float) for k,v in centers.items()}
        if any(c.shape!=(2,) or not np.isfinite(c).all() for c in self.centers.values()):
            raise ValueError("optical centers require local x,y mm")
        self.budget=budget
        self.reset(generation=generation)

    def reset(self,*,generation=None):
        self.tracks=[]
        self.latest=self.published=-1.
        self.seq=0
        self.generation=generation
        self.last_leave=None
        self.diagnostics=Counter()

    def _reject(self,reason,now):
        self.diagnostics[reason]+=1
        return dict(accepted=False,reason=reason,now_s=now,events=[],observed_points=None,
                    lead=None,lead_status="no_current_observation",tracks=[])

    def ingest(self,batch,pose_at,now,*,rival_at=None):
        """Consume (generation, packet, opponent_rows, exposure_times). Never consumes scores."""
        if not math.isfinite(now) or now<0: raise ValueError("clock")
        if batch is None: return self._reject("no_frame",now)
        generation,packet,_,times=batch
        if self.generation is None or self.generation!=generation:
            return self._reject("round_generation",now)
        if packet.get("frame")!="field" or packet.get("units")!="mm":
            raise ValueError("field coordinates in mm required")
        if not times or not all(math.isfinite(t) and t>=0 for t in times.values()):
            return self._reject("invalid_exposure",now)
        names=packet["views"]
        polys=packet["visible_regions_mm"]
        if (set(names)!=set(times) or len(names)!=len(times) or len(polys)!=len(names)
                or not set(times)<=set(self.centers)):
            return self._reject("camera_binding",now)
        first,last=min(times.values()),max(times.values())
        if (first<=self.latest or now<self.published or last>now or packet["time_s"]!=last):
            return self._reject("stale_or_mixed_clock",now)
        if now-first>=MAX_AGE or last-first>=.025:
            return self._reject("late_or_skew",now)
        cameras={}
        for key,polygon in zip(names,polys):
            t=times[key]
            pose=pose_at(t)
            if (pose is None or np.shape(pose)!=(3,) or not np.isfinite(pose).all()
                    or not 0<=pose[0]<=3000 or not 0<=pose[1]<=2000):
                return self._reject("unbracketed_pose",now)
            occluder=rival_at(t) if rival_at else None
            if occluder is not None and (np.shape(occluder)!=(2,) or not np.isfinite(occluder).all()
                               or not 0<=occluder[0]<=3000 or not 0<=occluder[1]<=2000):
                return self._reject("invalid_occluder",now)
            polygon=np.asarray(polygon,np.float32)
            if (polygon.shape!=(4,2) or not np.isfinite(polygon).all() or
                    not cv2.isContourConvex(polygon)):
                return self._reject("invalid_roi",now)
            cameras[key]=(pose,to_world(pose,self.centers[key]),occluder,polygon)
        samples=[]
        for piece in packet["pieces"]:
            t=piece["last_seen"]
            key=piece["view"]
            if (key not in times or t!=times[key] or key not in piece["views"] or
                    not set(piece["views"])<=set(times)):
                return self._reject("piece_provenance",now)
            x,y=map(float,(piece["x"],piece["y"]))
            if not (0<=x<=3000 and 0<=y<=2000):
                return self._reject("invalid_detection",now)
            if 680.<x<2320. or abs(y-1000.)>560.: continue
            pose,origin,occluder,poly=cameras[key]
            xy=np.array([x,y])
            if cv2.pointPolygonTest(poly,(x,y),True)<-.15 or in_body(xy,pose):
                self.diagnostics["outside_usable_geometry"]+=1
                continue
            if shadow(origin,xy,occluder,pad=RAD+10.):
                self.diagnostics["rival_shadow"]+=1
                continue
            team,kind=piece["team"],piece["kind"]
            q=[float(piece[k]) for k in ("team_confidence","kind_confidence")]
            if not all(0<=v<=1 for v in q):
                return self._reject("invalid_confidence",now)
            label=(team,kind) if team in TEAMS and kind in VALUES and min(q)>=.65 else None
            band=self.budget.at(math.dist(xy,pose[:2]))
            samples.append(dict(t=t,xy=xy,label=label,band=band,view=key))
        if len(samples)>MAX_TRACKS: return self._reject("too_many_pieces",now)
        # Distinct 67-mm discs rarely project to nearly coincident centers. Keep
        # neither as scoring evidence when shared-camera fusion leaves duplicates.
        bad=set()
        for i,a in enumerate(samples):
            for j,b in enumerate(samples[:i]):
                if math.dist(a["xy"],b["xy"])<49.:
                    bad.update((i,j))
        self.diagnostics["duplicate_centers"]+=len(bad)
        samples=[s for i,s in enumerate(samples) if i not in bad]
        self.latest=last
        self.published=now
        self.tracks=[v for v in self.tracks if first-v.t<=MAX_DT]
        cost=np.full((len(self.tracks),len(samples)),1.e6)
        for i,v in enumerate(self.tracks):
            for j,s in enumerate(samples):
                dt=s["t"]-v.t
                if not 0.<dt<=MAX_DT: continue
                distance=math.dist(s["xy"],v.predict(s["t"]))
                if distance>min(125.,28.+950.*dt): continue
                penalty=0.
                if v.identity and s["label"] and s["label"]!=v.identity: penalty=35.
                cost[i,j]=distance+penalty
        r,c=linear_sum_assignment(cost)
        matched=set()
        seen=[]
        events=[]
        for i,j in zip(r,c):
            if cost[i,j]>=1.e6: continue
            ambiguity=((cost[i,:]<=cost[i,j]+12.).sum()>1 or
                       (cost[:,j]<=cost[i,j]+12.).sum()>1)
            v=self.tracks[i]
            event=v.step(samples[j],ambiguous=ambiguity)
            if event: events.append(event)
            seen.append(v)
            matched.add(j)
        for j,s in enumerate(samples):
            if j not in matched:
                self.seq+=1
                v=Track(self.seq,s)
                self.tracks.append(v)
                seen.append(v)
        self.tracks=sorted(self.tracks,key=lambda v:-v.t)[:MAX_TRACKS]
        # Only rows matched at this exposure group. Disappearance is NOT an exit.
        stock=Counter(v.identity for v in seen if v.state=="inside")
        conflicts={k for k,n in stock.items() if n>LIMITS[k[1]]}
        for v in seen:
            if v.identity in conflicts: v.state="inventory_conflict"
        events=[e for e in events if (e["team"],e["kind"]) not in conflicts]
        candidate={name:0 for name in TEAMS}
        rows=[]
        for v in seen:
            if v.state=="inside":
                side,kind=v.identity
                candidate[side]+=VALUES[kind]
            s=v.last
            rows.append(dict(track=v.id,xy_mm=s["xy"].tolist(),time_s=v.t,age_s=now-v.t,
                             label=v.identity,view=s["view"],band_mm=s["band"],state=v.state))
        for e in events:
            if e["team"]==self.team and e["direction"]=="leave":
                self.last_leave=e["confirmed_exposure_s"]
        # Separate local pieces from a global score. An EOS scoreboard cannot
        # be recovered from one incomplete frustum or a stack of pieces.
        current_leave=self.last_leave is not None and now-self.last_leave<=1.
        return dict(accepted=True,time_s=last,now_s=now,events=events,tracks=rows,
                    observed_points=candidate,lead=None,
                    lead_status="recheck_recent_exit" if current_leave else "unverified_other_gate_or_support",
                    occlusion_checked=all(z[2] is not None for z in cameras.values()))
