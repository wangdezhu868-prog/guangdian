"""Read-only CPU verification. Keep paired outcomes separate from 36s inference."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from strategy_v2.finish294 import ROOT,read,sha,features
from strategy_v2 import shift294_eval as audit
from strategy_v2 import shift294_trial as shift
from strategy_v2.pulse_data import directions

FOLDS = 6
TIMES = (37.2,39.,42.,45.6,60.,69.6,90.,99.6,102.,120.)
IDX = np.rint((np.array(TIMES)-36.)/.15).astype(int)-1


def checked(domain,transfer=False):
    if transfer:
        from strategy_v2 import duel294_trial as source
        ctx = source.bound()
    else:
        source = shift
        ctx = nullcontext()
    if read(source.SEAL)!=source.seal():
        raise ValueError("source changed")
    with ctx:
        d,meta = audit.read_archive(domain,"play")
        g,gm = audit.read_archive(domain,"gold")
        if meta["engine"]!=gm["engine"] or audit.inspect(domain,d)!=meta["replay"]:
            raise ValueError("rollout identity")
        audit.capacity(g["peaks"],len(g["board"]))
        out = audit.outcomes(d,g)
        ext = out["external"]&out["valid"].all(1)
        if int(ext.sum())!=read(source.OUT/"summary.json")[domain]["n"]:
            raise ValueError("health mask")
        # Check first selection against all native siblings before cutting labels.
        for key in ("x","plan"):
            a = d[key][ext,:,0]
            if not (a==a[:,:1]).all():
                raise ValueError("unequal input")
        take = np.flatnonzero(ext)
        eligible = {k:d[k][take,:3] for k in
                    ("x","plan","action","score","risk","settled","y","proposed")}
        eligible.update({k:out[k][take,:3] for k in ("win","reg_win","reg_tie","reg_alert","alert","tie")})
        eligible.update(board=d["board"][take],side=d["side"][take],role=d["role"][take],
             origin=d["origin"][take],gold=g["winner"][take]==d["side"][take],
             domain=np.full(len(take),int(domain=="noise")),gold_board=g["board"][take])
        if not np.array_equal(eligible["board"]+800000,eligible["gold_board"]):
            raise ValueError("wrong tiebreak source")
        signed = eligible["reg_win"]|(eligible["reg_tie"]&eligible["gold"][:,None])
        if not np.array_equal(signed,eligible["win"]):
            raise ValueError("win label")
        return eligible


def labels(d):
    # Only the observed common prefix enters features. Commands, role, physical
    # observations, future states, layout, goals and gold are audit/targets only.
    x = d["x"][:,0,0]
    m = d["plan"][:,0,0]
    features(x,m)
    y = d["y"]
    score = d["score"]
    path = y[:,:,IDX,2:4]
    margin = path[...,0]-path[...,1]
    final = score[...,0]-score[...,1]
    margin = np.concatenate((margin,final[:,:,None]),axis=2)
    dirs = directions(y[...,9:11])
    turn = (dirs[:,1:]!=dirs[:,:1]).astype(float)
    p = y[:,:,[7,19,39],:2]
    inside = ((p[...,0]>=2.08)&(np.abs(p[...,1])<.58)).astype(float)
    response = np.concatenate((turn,inside[:,1:]-inside[:,:1]),axis=2)
    alerts = (y[:,:,63,4:7]>d["origin"][:,None,4:7]).any(2)
    # Same immediate action must produce the same local horizon, even when
    # a different policy may act at t=60 or 90. These equalities are never
    # used to decide which policy to play.
    for j in (1,2):
        same = d["action"][:,j,0]==0
        np.testing.assert_array_equal(y[same,0,:64],y[same,j,:64])
    return dict(x=x,plan=m,margin=margin,short_alert=alerts,response=response,
                first=d["action"][:,:,0],early=d["action"][:,:,:3],
                **{k:d[k] for k in ("board","side","role","domain","gold_board","gold","win",
                      "reg_win","reg_tie","reg_alert","alert","tie")})


def combine(items):
    return {k:np.concatenate([v[k] for v in items]) for k in items[0]}


def shift_data():
    d = combine([labels(checked(tag)) for tag in ("fixed","noise")])
    if not (d["early"][:,0]==0).all():
        raise ValueError("wrong reference")
    return d


def folds(d):
    # Preassigned complete layouts, independent of match outcomes or actions.
    out = np.full(len(d["board"]),-1,int)
    for dom in (0,1):
        group = d["domain"]==dom
        ids = np.unique(d["board"][group])
        if len(ids)!=24:
            raise ValueError("missing layout")
        shuffled = np.random.default_rng(29401+dom).permutation(ids)
        for j,row in enumerate(shuffled.reshape(FOLDS,-1)):
            out[np.isin(d["board"],row)] = j
    validate_folds(d,out)
    return out


def validate_folds(d,k):
    if len(k)!=len(d["board"]) or not np.array_equal(np.unique(k),np.arange(FOLDS)):
        raise ValueError("fold index")
    for j in range(FOLDS):
        yes = k==j
        for key in ("board","gold_board"):
            if np.intersect1d(d[key][yes],d[key][~yes]).size:
                raise ValueError("layout split "+key)
        for dom in (0,1):
            if len(np.unique(d["board"][yes&(d["domain"]==dom)]))!=4:
                raise ValueError("stratum not balanced")
