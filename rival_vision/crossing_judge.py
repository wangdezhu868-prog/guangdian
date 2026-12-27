"""Post-hoc checks of an already executed camera-driven recon. Never call the actor here."""
from hashlib import sha256

import cv2
import numpy as np

from hardware_v3.stop.log import check
from strategy_v2 import mini_corridor as geo
from strategy_v2.portable.skills import SkillLibraryCPU, _seg_blocked_cpu
from . import closed_loop
from .plan_trace import candidate


def replay_segment(car, kin, target, anchor, age_ms, future):
    """Fixed recon goal, isolated from live decisions. Same horizon as mini_cross_demo."""
    def velocity(k):
        skills = SkillLibraryCPU(0)
        skills.exec_skill = 8
        skills.exec_phase, skills.exec_pphase = 0, 5
        skills.exec_route[:] = target
        skills.exec_meta[1] = 1.
        vx, vy = skills.execute(car, k, 0., 8, False)
        check(skills.exec_phase == 0 and not skills.skill_usage.any(), "unexpected transition")
        return [round(float(v), 5) for v in (vx,vy)]
    direct = velocity([-1.,-1.,0.,0.,99.])
    actual = velocity(kin)
    check(direct == [.65,0.], "fixture must look along +X")
    v = [1000*x for x in direct]
    # All methods share the last actual camera track. No future observation or
    # synthetic reference is passed to these admission checks.
    choices = (None if anchor is None else
               geo.decisions(car[:2], anchor["xy"], anchor["velocity"], v, .28, age_ms/1000))
    op, plus150, plus300 = future
    args = car[:2], op, plus150, plus300, v, .28
    return dict(direct_m_s=direct, estimate_m_s=actual, local_detour=actual != direct,
                hypothetical_release=choices, blocked_now=geo.static(car[:2], op, v, .28),
                within_328=geo.audit_segment(*args, 328.),
                within_294=geo.audit_segment(*args, 294.))


def geometry(plan, own, point):
    """Skill 8 first tries X then Y. Its alternative route uses Y then X."""
    if plan is None or point is None:
        return None
    p, goal = plan["route_mm"][:2]
    return any(_seg_blocked_cpu(*a, *b, *point, 320.) for a,b in ((own,p),(p,goal)))


def planning(ex, reference):
    """Remove occupancy in an isolated CPU candidate search, retaining all other inputs."""
    raw = ex["plan"]
    car, kin = raw["car_v2"], raw["opp_kin"]
    tracks = np.asarray(raw["tracks"], np.float32)
    summary = np.asarray(raw["summary"], np.float32)
    check(ex["selected_skill"] == 8, "this attribution is limited to recon")
    actual = raw["chosen"]
    masked = list(kin)
    masked[0] = -1.
    separate = SkillLibraryCPU(0)
    separate.evaluate(car, tracks, summary, masked, raw["now_s"], golden=True)
    free = candidate(separate, 8)
    # Skill 8 scores candidates without a direct position term. The 320 mm
    # occupancy gate alone sees XY. Never insert ground truth into a live policy.
    occupied = kin[:2] if kin[0] >= 0 and kin[4] < 1.8 else None
    blocked = geometry(free, car[:2], occupied)
    truth_blocked = geometry(free, car[:2], reference)
    changed = (None if actual is None else actual["route_mm"]) != (
               None if free is None else free["route_mm"])
    check(not changed or blocked, "candidate change unexplained by occupancy")
    return dict(current_route=None if actual is None else actual["route_mm"][:2],
                unoccupied_route=None if free is None else free["route_mm"][:2],
                changed=changed, blocked_by_estimate=blocked, blocked_by_reference=truth_blocked,
                rejects_clear_alternative=bool(changed and blocked and truth_blocked is False),
                accepted_blocked_alternative=bool(not changed and truth_blocked and not blocked))


def verify_frames(world, recording, start, ms):
    """Reconstruct both the supplied raw pixels and each detector's rectified input."""
    lenses = world.rig[0]
    profiles = {k:v["profile"] for k,v in lenses.items()}
    context = dict(profiles=profiles, source="synthetic")
    maps = {k:closed_loop.calibrate.prepare(context, k, v) for k,v in lenses.items()}
    frames = recording["frame_trace"]
    check(len(frames) == (len(recording["moving_samples"])-1)*2, "incomplete camera trace")
    for i, sample in enumerate(recording["moving_samples"][:-1]):
        image = sample["exposure"]
        offset = image["sensor_ns"]-start
        raw = world.frames(image["odom_mm"], offset/1e9)
        views = frames[2*i:2*i+2]
        check(offset == (150*i+50)*ms and {f["camera"] for f in views} == {"front", "rear"},
              "wrong camera pair")
        for f in views:
            k = f["camera"]
            pixels = cv2.remap(raw[k], *maps[k], cv2.INTER_LINEAR)
            check(f["elapsed_ns"] == offset and f["pose"] == [*image["odom_mm"],0.] and
                  sha256(raw[k].tobytes()).hexdigest() == image["image_sha256"][k] and
                  sha256(pixels.tobytes()).hexdigest() == f["image_sha256"],
                  "pixels or detector input do not reproduce")
