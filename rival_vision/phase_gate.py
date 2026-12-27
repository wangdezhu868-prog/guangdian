"""Offline control experiments. No actuation, sensor acquisition or ground truth."""
from hardware_v3.stop.log import check
from . import edge_policy as base

MS, BEGIN = base.p.m.MS, base.p.m.BEGIN
MODES = ("watch", "brake", "stock", "mcu", "host", "burst", "zone")
WIRE = ("stock", "mcu", "host", "burst")


def packet_at(packets, obs, now):
    """Require the exact main stereo pair delivered to this policy call."""
    if not obs:
        return None
    stamp = obs["exposure_ns"]
    check(stamp["front"] == stamp["rear"] and (stamp["front"]-BEGIN)%MS == 0,
          "unsynchronized fixture")
    t = (stamp["front"]-BEGIN)//MS
    item = packets.get(t)
    check(item and item["pair"] and item["ready"]*MS+BEGIN == obs["ready_ns"]
          and t <= item["ready"] <= now, "uncommitted stereo input")
    return item


def visible(packet, now):
    # A delayed packet can be logged, but cannot authorize a fresh retreat.
    return (packet is not None and packet["pair"] and 0 < now-packet["ms"] <= 150
            and packet.get("side_ready", now+1) <= now)


def in_front(event):
    """A deliberately conservative visual stop zone on the normalized image."""
    if not event or not event["proposal"]:
        return False
    left, _, right, _ = event["proposal"]["box"]
    return left <= 144 and right >= 176


class Decision(base.p.Brake):
    """Keep existing no-fix and stale protection, separate paired and side clocks."""
    def __init__(self, mode, packets, *, surveyed=False):
        check(mode in MODES and type(surveyed) is bool, "unknown phase gate")
        super().__init__("stale")
        self.mode, self.packets, self.surveyed = mode, packets, surveyed
        self.prev = self.start = None
        self.closed = self.hold = False

    def decide(self, now, row, cmd, state, rear):
        # No candidate stop in these arms. The gated primary fix is authoritative.
        normal, ev = super().decide(now, row, cmd, None, rear)
        obs, ex = row["observation"], row["policy_execution"]
        item = packet_at(self.packets, obs, now)
        fresh = visible(item, now)
        event = item["event"] if fresh else None
        trend = event and event["edge"]
        out = bool(trend and trend["phase"] == "out")
        found = bool(event and event["proposal"])
        pair = item["ms"] if item else None
        prev, self.prev = self.prev, (pair if found else None)
        ev.update(pair_ms=pair, used_side=fresh)
        if self.mode == "watch" or self.closed or ev["action"] != "native":
            self.closed |= self.start is not None
            return normal, ev
        if self.mode == "zone":
            # Single-frame stop, never publish a pose or manufacture forward motion.
            if in_front(event):
                return base.ZERO.copy(), dict(ev, action="zone")
        if self.last is None and 300 <= now < 600:
            self.hold |= bool(out and found and prev is not None and pair-prev == 150)
            if self.hold:
                return base.ZERO.copy(), dict(ev, action="brake")
        active = (ex and obs and ex["execute"]["active_skill"] == 8
                  and cmd["action"] not in ("stop","hold_goal")
                  and ex["route_input"]["remaining_mm"] and
                  ex["route_input"]["remaining_mm"][0] == [750.,1000.])
        if self.start is not None and (now-self.start >= 450 or not active):
            self.closed = True
            return base.ZERO.copy(), dict(ev, action="clear")
        if not active:
            return normal, ev
        xy = ex["route_input"]["car_v2"][:2]
        if self.start is None:
            if not (fresh and (row["policy_use"] or {}).get("fix")
                    and ev["age_ms"] == now-pair and base.trigger(obs["fix"], xy, trend)):
                return normal, ev
            self.start = now
        clear = base.rear_check(self.surveyed, xy, rear, obs, item if fresh else None)
        reverse = self.mode in WIRE and out and clear == "open"
        if self.mode in WIRE and not reverse:
            self.closed = True
        action = "room" if reverse else "brake"
        return (base.RETREAT if reverse else base.ZERO).copy(), dict(ev, action=action, rear=clear)
