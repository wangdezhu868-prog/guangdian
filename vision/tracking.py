"""Short-lived, field-frame chess-piece memory. No detector or simulator IDs are reused."""

from dataclasses import dataclass
import math

VALUES = {"king": 10, "rook": 5, "horse": 3, "cannon": 3, "elephant": 2, "advisor": 2, "pawn": 1}


@dataclass
class _Track:
    id: int
    x: float
    y: float
    team: str
    kind: str
    team_confidence: float
    kind_confidence: float
    last_seen: float
    misses: int = 0


def _quality(detection, label, field):
    if detection[label] == "unknown":
        return 0.0
    quality = float(
        detection.get(field, detection.get("confidence", 1.0) if label == "kind" else 1.0)
    )
    if not math.isfinite(quality) or not 0 <= quality <= 1:
        raise ValueError(f"{field} must be finite and in [0, 1]")
    return quality


def _observation(piece):
    x, y = float(piece["x"]), float(piece["y"])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Chess centers must be finite field coordinates in mm")
    team, kind = piece["team"], piece["kind"]
    if team not in ("red", "white", "unknown") or (kind not in VALUES and kind != "unknown"):
        raise ValueError("Unexpected team or kind")
    return _Track(
        0,
        x,
        y,
        team,
        kind,
        _quality(piece, "team", "team_confidence"),
        _quality(piece, "kind", "kind_confidence"),
        0.0,
    )


def _full_disc_in_polygon(polygon, radius):
    """Return membership in a convex polygon inset by a chess radius."""
    if not polygon:
        return lambda x, y: False
    if len(polygon) < 3:
        raise ValueError("visible_polygon_mm needs at least 3 vertices")
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polygon, polygon[1:] + polygon[:1]))
    if not math.isfinite(area) or abs(area) < 1e-6:
        raise ValueError("visible_polygon_mm has zero area or invalid coordinates")
    sign = 1 if area > 0 else -1
    edges = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            raise ValueError("visible_polygon_mm has a zero-length edge")
        nx, ny = -sign * dy / length, sign * dx / length
        edges.append((nx, ny, nx * a[0] + ny * a[1] + radius))
    return lambda x, y: all(nx * x + ny * y >= offset for nx, ny, offset in edges)


def _label(old, old_quality, new, new_quality, ambiguous):
    if new == "unknown":
        return ("unknown", 0.0) if ambiguous else (old, old_quality)
    if old == "unknown" or ambiguous or (new != old and new_quality >= old_quality):
        return new, new_quality
    return (old, max(old_quality, new_quality)) if new == old else (old, old_quality)


class PieceMap:
    """One map per vehicle per round. Coordinates and gates are in mm, time in seconds."""

    def __init__(
        self, ttl_s=2.0, gate_mm=85.0, miss_limit=2, edge_margin_mm=33.5, ambiguity_mm=8.0
    ):
        if not all(math.isfinite(v) for v in (ttl_s, gate_mm, edge_margin_mm, ambiguity_mm)):
            raise ValueError("Map parameters must be finite")
        if ttl_s < 0 or gate_mm <= 0 or edge_margin_mm < 0 or ambiguity_mm < 0:
            raise ValueError("Invalid TTL or association distances")
        if not isinstance(miss_limit, int) or miss_limit < 1:
            raise ValueError("miss_limit must be a positive integer")
        self.ttl_s = ttl_s
        self.gate_mm = gate_mm
        self.miss_limit = miss_limit
        self.edge_margin_mm = edge_margin_mm
        self.ambiguity_mm = ambiguity_mm
        self.clear()

    def clear(self):
        self._tracks = {}
        self._sequence = 0
        self._time = -math.inf
        self.visible_ids = set()

    def _pairs(self, items):
        # Buckets keep the work local when pieces have spread across the field.
        gate = self.gate_mm
        buckets = {}
        for track in self._tracks.values():
            key = (math.floor(track.x / gate), math.floor(track.y / gate))
            buckets.setdefault(key, []).append(track)
        pairs = []
        options = [[] for _ in items]
        for i, item in enumerate(items):
            ix, iy = math.floor(item.x / gate), math.floor(item.y / gate)
            for gx in range(ix - 1, ix + 2):
                for gy in range(iy - 1, iy + 2):
                    for track in buckets.get((gx, gy), ()):
                        distance = math.hypot(track.x - item.x, track.y - item.y)
                        if distance > gate:
                            continue
                        if "unknown" not in (item.team, track.team) and item.team != track.team:
                            if min(item.team_confidence, track.team_confidence) >= 0.60:
                                continue
                            distance += gate * 0.5
                        if "unknown" not in (item.kind, track.kind) and item.kind != track.kind:
                            distance += (
                                gate * 0.45 * min(item.kind_confidence, track.kind_confidence)
                            )
                        pairs.append((distance, track.id, i))
                        options[i].append((distance, track))
        return sorted(pairs), options

    def update(self, observation, now, visible=None):
        """Process one camera exposure, optionally using an unobscured visibility predicate.

        Source IDs are frame-local. 'visible' overrides polygon-based negative evidence
        and should return true only where an entire disk could have been seen this frame.
        """
        if observation.get("units") != "mm" or observation.get("frame") != "field":
            raise ValueError("PieceMap requires units='mm' and frame='field'")
        if not math.isfinite(now) or now <= self._time:
            raise ValueError("update requires strictly increasing exposure times")
        items = [_observation(p) for p in observation["pieces"]]
        if visible is None:
            visible = _full_disc_in_polygon(
                observation.get("visible_polygon_mm"), self.edge_margin_mm
            )
        self._tracks = {k: v for k, v in self._tracks.items() if now - v.last_seen <= self.ttl_s}
        self.visible_ids = set()
        used = set()
        pairs, options = self._pairs(items)
        # Record choices before updating tracks so ambiguity tests refer to the previous frame.
        matches = []
        for distance, key, i in pairs:
            if i in used or key in self.visible_ids:
                continue
            old = self._tracks[key]
            others = [t for d, t in options[i] if t.id != key and d <= distance + self.ambiguity_mm]
            team_unclear = any(t.team != old.team for t in others)
            kind_unclear = any(t.kind != old.kind for t in others)
            matches.append((old, items[i], team_unclear, kind_unclear))
            used.add(i)
            self.visible_ids.add(key)
        for old, item, team_unclear, kind_unclear in matches:
            old.team, old.team_confidence = _label(
                old.team, old.team_confidence, item.team, item.team_confidence, team_unclear
            )
            old.kind, old.kind_confidence = _label(
                old.kind,
                old.kind_confidence,
                item.kind,
                item.kind_confidence,
                kind_unclear or team_unclear,
            )
            old.x, old.y, old.last_seen, old.misses = item.x, item.y, now, 0
        for i, item in enumerate(items):
            if i in used:
                continue
            self._sequence += 1
            item.id, item.last_seen = self._sequence, now
            self._tracks[item.id] = item
            self.visible_ids.add(item.id)
        for key, track in list(self._tracks.items()):
            if key not in self.visible_ids and visible(track.x, track.y):
                track.misses += 1
                if track.misses >= self.miss_limit:
                    del self._tracks[key]
        self._time = now
        return self.snapshot(now)

    def snapshot(self, now):
        """Return planning rows without counting the same camera exposure as a new miss."""
        if not math.isfinite(now) or now < self._time:
            raise ValueError("snapshot time must be finite and at or after the last exposure")
        pieces = []
        for key, track in self._tracks.items():
            age = now - track.last_seen
            if age > self.ttl_s:
                continue
            trust = 1 - 0.55 * age / max(1e-9, self.ttl_s)
            trust *= 1 - 0.45 * track.misses / self.miss_limit
            tc, kc = track.team_confidence * trust, track.kind_confidence * trust
            pieces.append(
                dict(
                    id=key,
                    x=track.x,
                    y=track.y,
                    team=track.team,
                    kind=track.kind,
                    value=VALUES.get(track.kind),
                    team_confidence=tc,
                    kind_confidence=kc,
                    confidence=tc * kc,
                    last_seen=track.last_seen,
                    age_s=age,
                    misses=track.misses,
                    observed=(key in self.visible_ids and now == self._time),
                )
            )
        return dict(units="mm", frame="field", time_s=now, pieces=pieces)
