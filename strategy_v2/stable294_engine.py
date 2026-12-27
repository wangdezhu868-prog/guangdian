"""Opt-in, process-local canonical sparse contact pipeline for this Mini only."""
from strategy_v2.stable294 import ROOT,sha,install as configure
def install():
    from strategy_v2.stable294_sparse import activate,PIN
    from strategy_v2.stable294_rows import PIN as constraint
    from strategy_v2.arena_v2 import ArenaV2
    status=configure(2)
    activate(11)
    status.update(flags=11,solver=PIN,constraint=constraint,
        modules={x:sha(ROOT/(x+".py")) for x in ("stable294_engine","stable294_sparse","stable294_rows")},
        method="Standard Newton reassembly; per-world sparse contact row rank by geom and contact coordinates. One contact lane and one Hessian group per world. Raw contact list is not sorted.")
    return status
