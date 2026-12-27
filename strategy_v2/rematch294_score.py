"""Frozen two-gold paired estimand. Pure NumPy, no training or project imports."""
import numpy as np

SETS = {"fixed":(61010000,False,24),"noise":(61020000,True,24)}
OFFSETS = (800000,1600000)
ARMS = ("whole","cart36","blind36")
REPS = 16384
BOOT_SEED = 610294


def outcomes(d):
    """Average the two potential tiebreaks within each start, never pool them as games."""
    score = d["score"]
    lead = score[:,:,0]-score[:,:,1]
    who = d["side"]
    n,m = len(who),len(d["gold_winner"])
    health = d["health"]==0
    tied = lead==0
    good_gold = (d["gold_health"]==0).all(1)
    ok = health.copy()
    ok[:m] &= ~tied[:m]|good_gold[:,None]
    claims = tied[:m,:,None]
    gold = d["gold_winner"][:,None,:]
    own = who[:m,None,None]
    penalty = d["gold_fouls"][np.arange(m),:,who[:m]].astype(np.int64)
    cuts = np.repeat((lead>0)[:,:,None],2,axis=2)
    draws = np.repeat(tied[:,:,None],2,axis=2)
    alerts = np.repeat(d["risk"][:,:,None,:].astype(np.int64),2,axis=2)
    cuts[:m] |= claims&(gold==own)
    draws[:m] &= gold<0
    alerts[:m] += claims[:,:,:,None]*penalty[:,None]
    return dict(board=d["board"],external=np.arange(n)<m,valid=ok,regular=health,
            reg_win=lead>0,reg_draw=tied,reg_alert=d["risk"].sum(2)>0,
            reg_events=d["risk"],win=cuts.mean(2),draw=draws.mean(2),
            alert=(alerts.sum(3)>0).mean(2),events=alerts.mean(2),
            coins=cuts,coin_draws=draws,coin_alerts=alerts.sum(3)>0,coin_events=alerts)


def cluster(blocks):
    # All boards in both domains are resampled separately with replacement.
    # Red/white, rivals and both tiebreaks stay inside their board.
    rng = np.random.default_rng(BOOT_SEED)
    counts = np.zeros(REPS)
    total = np.zeros((REPS,2))
    boards = 0
    for ids,delta in blocks:
        labels,idx = np.unique(ids,return_inverse=True)
        n = len(labels)
        if not n:
            continue
        boards += n
        draw = rng.integers(0,n,(REPS,n))
        counts += np.bincount(idx)[draw].sum(1)
        for j in range(2):
            total[:,j] += np.bincount(idx,weights=delta[:,j])[draw].sum(1)
    if not boards or (counts<=0).any():
        raise ValueError("no eligible boards")
    prob = total/counts[:,None]
    low,low95,high95,high = np.percentile(prob,[1.25,2.5,97.5,98.75],axis=0)
    return dict(boards=boards,ci975=[float(low[0]),float(high[0])],
                ci95=[float(low95[0]),float(high95[0])],
                alert_ci975=[float(low[1]),float(high[1])])


def table(domains,external=True,regular=False,pair=None,coin=None):
    candidates = [0,pair] if pair is not None else [0,1,2]
    valid = "regular" if regular else "valid"
    columns = [0,pair] if pair is not None else [0,1,2,3]
    masks = [(d["external"]==external)&d[valid][:,columns].all(1) for d in domains]
    boards = [d["board"][m] for d,m in zip(domains,masks)]
    def gather(k):
        return np.concatenate([d[k][m] for d,m in zip(domains,masks)])
    if coin is None:
        win,draw,alert,events = [gather(("reg_" if regular else "")+k).astype(float)
                                   for k in ("win","draw","alert","events")]
    else:
        win,draw,alert,events = [gather(k)[:,:,coin].astype(float)
                                  for k in ("coins","coin_draws","coin_alerts","coin_events")]
    base = gather("reg_win").astype(float)
    n = len(win)
    info = dict(n=n,arms={},contrast={})
    if not n:
        raise ValueError("missing valid rows")
    for j in candidates:
        w,t = float(win[:,j].sum()),float(draw[:,j].sum())
        label = ARMS[j]
        info["arms"][label] = dict(wins=w,ties=t,losses=n-w-t,win_rate=w/n,points=(w+.5*t)/n,
            alerts=float(alert[:,j].sum()),events=events[:,j].sum(0).tolist(),
            reg_wins=int(base[:,j].sum()),gold_calls=int(gather("reg_draw")[:,j].sum()) if external and not regular else 0)
        if j:
            delta = np.column_stack((win[:,j]-win[:,0],alert[:,j]-alert[:,0]))
            blocks = np.split(delta,np.cumsum(list(map(len,boards)))[:-1])
            contrast = cluster(zip(boards,blocks))
            reg = int((base[:,j]-base[:,0]).sum())
            diff,risk = delta.T
            contrast.update(gain=float(diff.mean()),net_wins=float(diff.sum()),reg=reg,
               from_gold=float(diff.sum()-reg),net_alerts=float(risk.sum()),
               improved=int((diff>0).sum()),worse=int((diff<0).sum()),
               gained_weight=float(np.maximum(diff,0).sum()),lost_weight=float(np.maximum(-diff,0).sum()),
               new_alert_weight=float(np.maximum(risk,0).sum()),cleared_alert_weight=float(np.maximum(-risk,0).sum()))
            info["contrast"][label] = contrast
    return info


def results(groups):
    rows = list(groups.values())
    report = dict(primary=table(rows),regulation=table(rows,regular=True),
         selfplay=table(rows,external=False,regular=True),
         paired={ARMS[i]:table(rows,pair=i) for i in (1,2)},
         coins=[table(rows,coin=j) for j in range(2)],
         **{k:table([v]) for k,v in groups.items()})
    report["passes"] = {k:v["ci975"][0]>0 and v["net_alerts"]<=0
                          for k,v in report["primary"]["contrast"].items()}
    return report
