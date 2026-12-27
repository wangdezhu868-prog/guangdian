"""Opt-in, process-local Mini 294 x 294 mm arena for ArenaV2 only.
Keep the published 300 mm simulation and the policy's training priors intact.
Run python -m strategy_v2.mini_geometry --generate once to regenerate kernels.
"""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
TARGET=ROOT/"mini_kernels.py"

def generated():
    # Include only the five pieces of simulation code where geometry is visible.
    src=(ROOT/"arena_v2.py").read_text("utf8")
    old=(ROOT.parent/"win_lab/device_arena.py").read_text("utf8")
    piece=old[old.index("@wp.func\ndef _fov"):old.index("@wp.func\ndef _car_mm")]
    piece+=src[src.index("@wp.kernel(enable_backward=False)\ndef _navigation_v2"):src.index("class ArenaV2:")]
    for before,after,count in (("150.0","147.0",10),("2850.0","2853.0",4),("1850.0","1853.0",2),
                               ("0.315","0.309",2),("0.302","0.296",2)):
        if piece.count(before)!=count:raise ValueError((before,piece.count(before)))
        piece=piece.replace(before,after)
    return ('"""Derived from device_arena and arena_v2 via mini_geometry.generated()."""\n'
            'import warp as wp\nfrom win_lab.device_arena import DT, _car_mm, _new_frame, _scoring\n\n'+piece.rstrip()+'\n')

@lru_cache(maxsize=1)
def xml():
    from hardware_v3.contact_fit.width import width_mjcf
    from win_lab.warp_match import field_mjcf
    import mujoco as mj
    import numpy as np
    text=width_mjcf("box294")
    baseline=mj.MjModel.from_xml_string(field_mjcf())
    m=mj.MjModel.from_xml_string(text)
    sizes=baseline.geom_size.copy()
    for team in ("red","white"):
        g=m.geom(team+"_plate")
        assert g.id==baseline.geom(team+"_plate").id
        assert np.array_equal(sizes[g.id,:2],[.15,.15])
        sizes[g.id,:2]=.147
    assert np.allclose(m.geom_size,sizes,atol=1e-14,rtol=0)
    assert (m.nv,m.ngeom)==(100,38)
    for key in ("geom_bodyid","geom_pos","body_mass","geom_type","geom_friction","dof_damping"):
        assert np.array_equal(getattr(m,key),getattr(baseline,key)),key
    return text

def check_model(model):
    for t in ("red","white"):
        if not all(abs(x-.147)<1e-10 for x in model.geom(t+"_plate").size[:2]):
            raise RuntimeError("unexpected plate size")

def record():
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    return dict(full_width_mm=[294,294],shape="box294",xml=sha256(xml().encode()).hexdigest(),
                sources={p.relative_to(ROOT.parent).as_posix():digest(p) for p in (
                Path(__file__).resolve(),TARGET,ROOT/"arena_v2.py",ROOT.parent/"win_lab/device_arena.py",
                ROOT.parent/"hardware_v3/contact_fit/width.py",ROOT.parent/"win_lab/warp_match.py")},
                clamp_min_mm=147,near_mm=309,touch_mm=296,policy_prior_mm=150)

def install():
    """Call before constructing any ArenaV2 in a dedicated GPU worker."""
    if TARGET.read_text("utf8")!=generated():raise ValueError("Regenerate named Mini kernels")
    from strategy_v2 import arena_v2 as a,mini_kernels as k
    from win_lab.warp_match import field_mjcf
    if a.field_mjcf not in (field_mjcf,xml):raise RuntimeError("different geometry already installed")
    info=record()
    a.field_mjcf=xml
    for name in ("_navigation_v2","_detections_v2","_referee_v2"):
        setattr(a,name,getattr(k,name))
    return info

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--generate"]:
        TARGET.write_text(generated(),"utf8")
    else:
        print(install())
