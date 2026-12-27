"""Run-local MuJoCo Warp options. No source edits to the vendor package or existing trials."""
from hashlib import sha256
from pathlib import Path
import importlib.metadata as md
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/stable294"
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def config(mask):
    import mujoco_warp as mjw
    flags=mjw.DeterminismType
    if type(mask)!=int or mask<0 or mask>int(flags.ALL):raise ValueError("determinism mask")
    return dict(mask=mask,options=[f.name for f in flags if mask&f],versions={k:md.version(k) for k in ("warp-lang","mujoco-warp","mujoco")},
                source=sha(__file__),arena=sha(ROOT/"arena_v2.py"))
def install(mask=7):
    """Must be called before creating the first arena. Only affects this Python process."""
    from strategy_v2.arena_v2 import ArenaV2
    info=config(mask)
    old=ArenaV2._physics
    if hasattr(old,"_stable_mask"):
        if old._stable_mask!=mask:raise ValueError("Start a new process to change CUDA capture configuration")
        return info
    def physics(self):
        self.sim.opt.deterministic=mask
        old(self)
    physics._stable_mask=mask
    ArenaV2._physics=physics
    return info
