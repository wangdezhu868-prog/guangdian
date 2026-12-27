"""Recount full-camera, stock avoidance, ready-to-send arms across three experiments."""
import json

from strategy_v2 import mini_gmr_score as gmr, mini_signal_score as signal, mini_yield_score as avoidance
from strategy_v2 import mini_yield as y


def pool():
    cases=(("mini_gmr",y.g,gmr.verify_protocol,"ready","zero_ready"),
           ("mini_signal",y.s,signal.protocol,"lag","zero"),
           ("mini_yield",y,avoidance.protocol,"lag","zero"))
    matched=[]
    used=set()
    for name,module,verify,stock,zero in cases:
        root=y.ROOT/"results"/name
        meta=verify(root)
        if not matched:
            ref=meta
        elif (any(meta[k]!=ref[k] for k in ("planes","dr_seed","engine"))
              or any(meta["sha256"][k]!=v for k,v in ref["sha256"].items())):
            raise ValueError("changed execution model")
        records=[]
        for domain,seed,group in module.batches():
            path=gmr.verify_file(root,meta,f"{domain}_{seed}.csv")
            rows=gmr.load_batch(path,domain,group,module.ARMS)
            for (b,role,seat),r in zip(group,rows,strict=True):
                key=(domain,b,role,seat)
                if key in used or not all(z["valid"] for z in r.values()):
                    raise ValueError("reused start or incomplete block")
                used.add(key)
                a,c=r[stock],r[zero]
                for z in (a,c):
                    gmr.check_counters(z)
                if a["dr"]!=c["dr"] or (domain=="fixed" and a["dr"]):
                    raise ValueError("unmatched perturbations")
                # Cluster corresponding phase slots together across rounds.
                # All opponents and seats stay together as in the parent analysis.
                records.append(((domain,b-module.SEEDS[domain],role,seat),a,c))
        if len(records)!=960 or (matched and [k for k,*_ in records]!=[k for k,*_ in matched[0]]):
            raise ValueError("incompatible schedule")
        matched.append(records)
    return matched


def evaluate(rounds):
    entries=[row for group in rounds for row in group]
    def paired(metric):
        trials=[{"stock":{"won":int(metric(a))},"zero":{"won":int(metric(c))}} for _,a,c in entries]
        counts={k:sum(t[k]["won"] for t in trials) for k in ("stock","zero")}
        return dict(**counts,**gmr.compare([k for k,_,_ in entries],trials,"zero","stock"))
    return dict(starts=len(entries),win=paired(lambda z:z["won"]),
                clean_win=paired(lambda z:z["won"] and not z["alerts"]),
                alerts=paired(lambda z:z["alerts"]>0),risk=paired(lambda z:z["risk_ticks"]>0),
                press600=paired(lambda z:z["press_peak"]>=120))


def results():
    groups=pool()
    return dict(replications=evaluate(groups[1:]),all_rounds=evaluate(groups))


if __name__=="__main__":
    print(json.dumps(results(),indent=2,allow_nan=False))
