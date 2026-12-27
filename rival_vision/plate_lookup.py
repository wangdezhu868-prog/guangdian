"""Nearest-neighbour push prediction using precomputed MuJoCo entry masks, no chess labels."""
import json
from hashlib import sha256

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from hardware_v3.stop.log import check
from . import plate_choice as p


def library():
    frozen=json.loads(p.OUT.read_bytes())["cases"]
    bank=[]
    for name,path in p.sources():
        raw=path.read_bytes()
        check(sha256(raw).hexdigest()==frozen[name]["sha256"],"different source")
        xy=p.memory.points(json.loads(raw)["packets"][0]["pieces"])
        masks=np.zeros((len(p.LANES),len(xy)),int)
        for i,lane in enumerate(p.LANES):
            # Selection only from the detector's forecast, never scored trial outcomes.
            masks[i,frozen[name]["estimated"][str(lane)]["entered"]]=1
        bank.append((name,xy,masks))
    return bank


def query(bank,hits):
    """Align all layouts with 1:1 assignments. Missing or unobserved pieces receive zero votes."""
    xy=p.memory.points(hits)
    if not len(xy):
        return dict(layout=None,matched=0,lane="pass",values=[0]*len(p.LANES))
    check(len(xy)<=32 and all(h["view"]=="rear" for h in hits),"isolated rear push only")
    signed=np.array([p.net.pf.signed(h["team"]+"_"+h["kind"]) or 0 for h in hits],int)
    def match(ref):
        name,prior,masks=ref
        cost=cdist(prior,xy)
        radius=p.memory.RADIUS
        a,b=linear_sum_assignment(np.minimum(cost,radius))
        ok=cost[a,b]<radius
        a,b=a[ok],b[ok]
        loss=cost[a,b].sum()+radius*(max(len(xy),len(prior))-len(a))
        return loss,name,len(a),masks[:,a]@signed[b]
    _,name,n,values=min(map(match,bank),key=lambda row:row[0])
    choice=str(p.LANES[int(values.argmax())]) if values.max()>0 else "pass"
    return dict(layout=name,matched=n,lane=choice,values=values.tolist())
