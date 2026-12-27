"""Coverage analysis on other controller trajectories. No fitting or model selection."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from strategy_v2.finish294 import ROOT,OUT,read,sha,predict
from strategy_v2.finish294_data import checked,combine
from strategy_v2.finish294_report import render
from strategy_v2.pulse_data import save
from strategy_v2.shift294_trial import decide


def routing(x,plan):
    return dict(selected=predict(x,plan),joint=predict(x,plan,method="joint"),
                extra=predict(x,plan,method="extra"),
                early_tree=np.ones(len(x),int),anticipate=np.full(len(x),2,int))


def match(d,actor=decide):
    """Record only reachable prefixes. No matching to a different isolated later state.

    Axes: layout-side-role, shift policy id, archived duel path id, decision time.
    A later proposal is never used to issue an earlier decision.
    """
    n = len(d["x"])
    alive = np.ones((n,3,3),bool)
    support = np.zeros((n,3,3,3),bool)
    proposed = np.full((n,3,3,3),-1,np.int8)
    for t in range(3):
        for branch in range(3):
            rx = np.flatnonzero(alive[:,:,branch].any(1))
            if not len(rx):
                continue
            obs,plan = d["x"][rx,branch,t],d["plan"][rx,branch,t]
            m = actor(obs,plan)
            if m.shape!=(len(rx),3) or m[:,0].any():
                raise ValueError("proposal interface differs")
            proposed[rx,:,branch,t] = np.where(alive[rx,:,branch],m,-1)
            alive[rx,:,branch] &= m==d["action"][rx,branch,t,None]
        support[:,:,:,t] = alive
    if not support[:,0,0].all() or np.any(support[:,:,:,1:]&~support[:,:,:,:-1]):
        raise ValueError("broken reference or re-entered an unmatched path")
    for i in range(3):
        for j in range(i+1,3):
            for t,stop in enumerate((160,360,560)):
                same = (support[:,:,i,t]&support[:,:,j,t]).any(1)
                np.testing.assert_array_equal(d["y"][same,i,:stop],d["y"][same,j,:stop])
                if t==2:
                    for k in ("win","alert","settled","score"):
                        np.testing.assert_array_equal(d[k][same,i],d[k][same,j])
    return support,proposed


def partial_bounds(base,example,known):
    if not (base.dtype==example.dtype==known.dtype==bool):
        raise ValueError("expected binary outcomes")
    gain = example.astype(int)-base.astype(int)
    net = int(gain[known].sum())
    missing = ~known
    lower = (net-int(base[missing].sum()))/len(base)
    upper = (net+int((~base[missing]).sum()))/len(base)
    return net,[lower,upper]


def stats(z,policy):
    r = np.arange(len(policy))
    feasible = z["support"][r,policy]
    supported = feasible.any(1)
    c = feasible.argmax(1)
    # Use only values where a path is supported. Unknown matches are retained
    # in denominators and in [loss,win] bounds, never filled with reference rewards.
    final = supported[:,2]
    active = policy!=0
    result = dict(n=len(r),chosen=int(active.sum()),chosen_full=int((final&active).sum()),
        prefix=supported.sum(0).tolist(),chosen_prefix=supported[active].sum(0).tolist(),
        first_nonzero=int((z["proposed"][r,policy,0,0]>0).sum()),full=int(final.sum()),
        request_nonzero_full=int((final&(z["proposed"][r,policy,0,0]>0)).sum()),
        policy_counts=np.bincount(policy,minlength=3).tolist())
    for q in ("win","alert"):
        y = z[q]
        net,bounds = partial_bounds(y[:,0],y[r,c[:,2]],final)
        result["known_net_"+q+"s"] = net
        result[q+"_bounds"] = bounds
    signal = z["short"]
    known = supported[:,0]
    dy = signal[r,c[:,0]]-signal[:,0]
    first = known & (z["proposed"][r,policy,0,0]>0)
    result.update(known_initial_requests=int(first.sum()),
        short_gain=float(dy[known].mean()) if known.any() else None,
        initial_request_gain=float(dy[first].mean()) if first.any() else None)
    return result


def domain(tag):
    d = checked(tag,True)
    # Freeze strategy assignment before touching any path after 36 s.
    policies = routing(d["x"][:,0,0],d["plan"][:,0,0])
    support,proposed = match(d)
    return dict(**{k:d[k] for k in ("board","gold_board","domain","side","role","win","alert")},
        **{"strategy_"+k:v for k,v in policies.items()},support=support,proposed=proposed,
        actions=d["action"][:,:,:3],short=d["y"][:,:,63,2]-d["y"][:,:,63,3])


def run():
    model = read(OUT/"model.json")
    plan = read(OUT/"plan.json")
    if (model["plan"]!=sha(OUT/"plan.json") or
        plan["source"]["finish294_transfer.py"]!=sha(__file__)):
        raise ValueError("frozen protocol changed")
    if (OUT/"transfer.json").exists():
        raise FileExistsError("support analysis exists")
    # Test that shift policies reconstructed from local observations agree
    # with archived live proposals, without using duel outcomes for fitting.
    n = 0
    for tag in ("fixed","noise"):
        d = checked(tag)
        for branch in range(3):
            for t in range(3):
                ans = decide(d["x"][:,branch,t],d["plan"][:,branch,t])
                np.testing.assert_array_equal(ans,d["proposed"][:,branch,t])
                n += len(ans)
        del d
    z = combine([domain(k) for k in ("fixed","noise")])
    if np.intersect1d(z["board"],model["training_boards"]).size:
        raise ValueError("transfer layout overlap")
    policies = {k[9:]:stats(z,v) for k,v in z.items() if k.startswith("strategy_")}
    np.savez_compressed(OUT/"support.npz",**z)
    report = dict(model=sha(OUT/"model.json"),policies=policies,
       verified_proposals=n,data=sha(OUT/"support.npz"),
       target=sha(ROOT/"results/duel294/deployment/summary.json"))
    save(OUT/"transfer.json",report)
    (OUT/"review.md").write_text(render(OUT),"utf8")
    print("matched",n,"shift policy sets")
    print("transfer selected",policies["selected"])


if __name__=="__main__":
    run()
