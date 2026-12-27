"""Mini execution layer for a fixed heading aligned with either field axis.

The existing WHEELTEC D adapter is authoritative. This module does not arm
anything. The control output is quantised to the same 1 mm/s as the UART.
The optional projection implements the 2-D L1-ball projection used in JAXopt.
https://github.com/google/jaxopt/blob/main/jaxopt/_src/projection.py
"""
from contextlib import contextmanager
import math

import torch


def translated(request, wheel_limit=.30, project=False):
    """... x 2 field speeds, no yaw error. Invalid inputs become a rejected zero.

    Returns (command, rejected). Reflections and 90-degree changes of body
    frame commute with the limit and rounding when heading correction is zero.
    """
    if not .002 < wheel_limit <= .65 or request.shape[-1] != 2 or not request.is_floating_point():
        raise ValueError("invalid wheel budget or command")
    # The adapter receives Python floats and rounds ties to even.
    v = request.double()
    invalid = (~torch.isfinite(v).all(-1)) | (v.square().sum(-1) > .75**2)
    v = torch.where(invalid[..., None], 0., v)
    radius = wheel_limit - .002
    size = v.abs().sum(-1, keepdim=True)
    if project is not False:
        # Project |v| onto the nonnegative simplex only outside the diamond.
        threshold = torch.maximum((size - radius) * .5, v.abs().amax(-1, keepdim=True) - radius)
        alternative = v.sign() * (v.abs() - threshold.clamp_min(0.)).clamp_min(0.)
        v = alternative if project is True else torch.where(project[..., None], alternative, v)
        size = v.abs().sum(-1, keepdim=True)
    scaled = v * (radius / (size + 1.e-8)).clamp_max(1.)
    return (torch.round(scaled * 1000.) / 1000.).to(request.dtype), invalid


@contextmanager
def apply_motion(arena, modes, wheel_limit=.30):
    """One row per world, one mode per car. 0 original, 1 serial, 2 project for 3s.

    Local to this instance. Position sensing, latency, DR and referee stay in
    the existing arena. Delayed commands are already quantised when queued.
    """
    import warp as wp
    mode = torch.as_tensor(modes, device=str(arena.dev))
    if mode.shape != (arena.n, 2) or not ((mode == 0) | (mode == 1) | (mode == 2)).all():
        raise ValueError("expected explicit per-car execution modes")
    if "step" in vars(arena):
        raise RuntimeError("arena already has a step override")
    original = arena.step
    cmd = wp.to_torch(arena.cmd).reshape(arena.n, 2, 2)
    health = wp.to_torch(arena.health)
    enabled = mode != 0
    project = mode == 2

    def step():
        out, bad = translated(cmd, wheel_limit, project if arena._controls < 20 else False)
        # Preserve the original invalid-command health flag even for rejected zeros.
        health.bitwise_or_((bad & enabled).any(-1).int() * 2)
        cmd.copy_(torch.where(enabled[..., None], out, cmd))
        return original()

    arena.step = step
    try:
        yield
    finally:
        del arena.step
