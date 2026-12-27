"""Locked-heading Mini command adapter. The caller owns the physical stop and UART.

All timestamps for one instance must be from the same monotonic clock. Call
step at each actual send opportunity, retaining the original decision time.
No background thread, hardware connection, queued reversal or auto-arm.
"""
from collections import deque
import math

from hardware_v3.electronics import chassis_link as link
from hardware_v3.electronics.delivery import BEAT, MS
from hardware_v3.stop.log import actual_velocity

DEFAULT_LIMIT = .30
State, Stream, decode, ZERO = link.State, link.Stream, link.decode, link.ZERO


def _budget(limit, calibration=None, dwell=False):
    if (type(limit) not in (float,int) or not math.isfinite(limit) or not .002 < limit <= .65
            or type(dwell) is not bool):
        raise ValueError("invalid wheel limit or dwell switch")
    ceiling, available = DEFAULT_LIMIT, False
    if calibration is not None:
        from ..calibration import load
        cfg = load(calibration)["control"]
        ceiling, available = cfg["wheel_limit_m_s"], cfg["enable_host_neutral_dwell"]
    if limit > ceiling:
        raise ValueError("wheel limit exceeds field qualification")
    if dwell and not available:
        raise ValueError("neutral dwell requires verified braking and MCU samples")
    return float(limit)


def translate(vx, vy, side=0, *, wheel_limit=DEFAULT_LIMIT, calibration=None):
    """Scalar equivalent of mini_motion.translated(project=False), in field m/s.

    Reflect exactly for west heading to preserve ties-to-even wire rounding.
    This preview cannot authorize sending a packet. Invalid requests yield zero.
    """
    limit = _budget(wheel_limit,calibration)
    if type(side) is not int or side not in (0,1):
        raise ValueError("expected 0 for red or 1 for white")
    sign = 1 if side == 0 else -1
    try:
        body = link.body_velocity(sign*float(vx),sign*float(vy),0.,0.,limit)
        x,y,_ = actual_velocity(link.tx(*body))
    except (TypeError,ValueError,OverflowError):
        return 0.,0.
    return sign*x/1000., -sign*y/1000.


def translated(request, wheel_limit=DEFAULT_LIMIT, *, calibration=None):
    """Training adapter. Keep Torch out of the single-car CPU process."""
    from strategy_v2.mini_motion import translated as proportional
    return proportional(request,_budget(wheel_limit,calibration),project=False)


class _Dwell:
    """Online bounded replay of phase_dwell.neutral on gated, quantized requests.

    Retain the last emitted vector at or before the 10 ms window and every
    subsequent one. If that older axis was zero it already covers the full
    dwell. Otherwise its sign is sufficient. UART start times include the
    backlog, so trimming the prefix cannot remove serialization delay.
    """
    def __init__(self):
        from rival_vision import phase_dwell
        self.rule = phase_dwell
        self.rows = deque()
        self.free = 0

    def apply(self, frame, status, now, origin):
        slot = max(now,self.free)
        self.free = slot+self.rule.hb.UART
        while len(self.rows)>1 and self.rows[1]["slot_ns"] <= slot-self.rule.hb.TICK:
            self.rows.popleft()
        if status == "ok" and slot-origin >= 220*MS:
            frame,status = ZERO,"stale"
        x,y,z = actual_velocity(frame)
        row = dict(slot_ns=slot,origin=origin,status=status,body_mm_s_mrad_s=[x,y,0])
        # The original rule is for translation only. Preserve the D adapter's
        # bounded heading correction, never smooth targets again on the host.
        accepted = self.rule.neutral([*self.rows,row])[-1]
        self.rows.append(accepted)
        a,b,_ = accepted["body_mm_s_mrad_s"]
        if (a,b) != (x,y):
            return link.tx(a/1000.,b/1000.,z/1000.),"neutral"
        return frame,status


class Controller:
    """Generate one D frame per external ready event or 40 ms heartbeat.

    Feed only the newest command. A stale or inhibited decision is not revived
    by a later heartbeat. A neutral frame is a valid frame to transmit, including
    any unaffected translation axis. The decision must be checked again on the
    next call. Construct a fresh instance only after the chassis is stopped.
    """
    heartbeat_ns = BEAT

    def __init__(self, *, calibration=None, wheel_limit=DEFAULT_LIMIT,
                 enable_host_neutral_dwell: bool = False):
        self._limit = _budget(wheel_limit,calibration,enable_host_neutral_dwell)
        self._dwell = _Dwell() if enable_host_neutral_dwell else None
        self._last_slot = self._latest = self._cancelled = -1

    @property
    def wheel_limit(self):
        return self._limit

    @property
    def enable_host_neutral_dwell(self):
        return self._dwell is not None

    def step(self, cmd, *, now_ns, decision_ns, feedback_ns, pose_ns, feedback,
             yaw_cw, heading_cw, permit=False, stopped=True):
        """Return (11-byte packet, status). The two angles are clockwise radians."""
        valid = lambda t:type(t) is int and t>=0
        if not valid(now_ns) or now_ns <= self._last_slot:
            return ZERO,"bad_time"
        self._last_slot = now_ns
        if not valid(decision_ns) or decision_ns>now_ns:
            frame,status = ZERO,"bad_time"
            decision_ns = None
        elif decision_ns < self._latest or decision_ns <= self._cancelled:
            frame,status = ZERO,"cancelled"
        elif not valid(feedback_ns) or not valid(pose_ns):
            frame,status = ZERO,"bad_time"
        elif not (0<=now_ns-decision_ns<220*MS and 0<=now_ns-feedback_ns<120*MS
                  and 0<=now_ns-pose_ns<100*MS):
            frame,status = ZERO,"stale"
        else:
            # Subtract a common epoch before conversion to seconds. Keep the
            # nanosecond boundary checks above even after very long uptime.
            base = min(decision_ns, feedback_ns, pose_ns)
            frame,status = link.command_frame(
                cmd, now=(now_ns-base)/1e9, cmd_time=(decision_ns-base)/1e9,
                feedback_time=(feedback_ns-base)/1e9, pose_time=(pose_ns-base)/1e9,
                yaw_cw=yaw_cw, heading_cw=heading_cw, feedback=feedback,
                permit=permit, stopped=stopped, wheel_limit=self._limit)
        if self._dwell is not None:
            frame,status = self._dwell.apply(frame,status,now_ns,decision_ns)
        if decision_ns is not None:
            self._latest = max(self._latest,decision_ns)
            if status not in ("ok","neutral"):
                self._cancelled = max(self._cancelled,decision_ns)
        return frame,status
