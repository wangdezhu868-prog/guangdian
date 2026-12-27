"""Low-memory execution of MJWarp 4.0.1's existing sparse Newton solver for the Mini.
Adaptation of google-deepmind/mujoco_warp, _src/solver.py (Apache-2.0).
Only reorder reductions. No changes to constraints, masses, contact capacities or goals.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import warp as wp
from mujoco_warp._src import solver
PIN="5e03972d7934d1077f75ac36df6f2528f0b3927e8984beae0d50a9576b2db922"

@lru_cache(None)
def force_kernel(compact,nv,deterministic=False):
    # Rows are sorted by DeterminismType.CONSTRAINT. Process one row per
    # iteration and one support entry per lane (at most six for this model).
    @wp.kernel(module="unique",enable_backward=False)
    def force(nefc:wp.array[int],cnt:wp.array2d[int],off:wp.array2d[int],
              col:wp.array3d[int],jac:wp.array3d[float],f:wp.array2d[float],mapping:wp.array2d[int],
              changed:wp.array[int],done:wp.array[bool],out:wp.array2d[float]):
        w,i=wp.tid()
        if done[w] or changed[w]==0 or i>=32:
            return
        for row in range(nefc[w]):
            u=f[w,row]
            if u==0.0:
                continue
            for j in range(i,cnt[w,row],32):
                ix=off[w,row]+j
                c=col[w,0,ix]
                if wp.static(compact):
                    c=mapping[w,c]
                    if c<0:
                        continue
                wp.atomic_add(out[w],c,jac[w,0,ix]*u)
    return force

def activate(flags=7):
    if hashlib.sha256(Path(solver.__file__).read_bytes()).hexdigest()!=PIN:
        raise RuntimeError("This integration requires the audited solver version")
    # Always reassemble H using stock Newton instead of a difference of
    # unordered state-change lists. A single warp handles each scene.
    if flags&8:
        from strategy_v2.stable294_rows import enable
        enable(not (flags&16))
    if flags&1:
        solver._use_incremental=lambda m: False
        solver._jtdaj_groups_per_world=lambda nworld,max_groups,kernel,min_groups=1: 1
    if flags&2:solver._update_constraint_init_qfrc_constraint_sparse=force_kernel
    if flags&4:
        old=solver._update_gradient_grad
        solver._update_gradient_grad=lambda stable_fast,deterministic=False:old(stable_fast,True)
