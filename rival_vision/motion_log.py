"""Record already available onboard state for a Pi vision replay. No device I/O."""
from hashlib import sha256
import json
import math
from pathlib import Path
from threading import Lock

from hardware_v3.electronics.chassis_link import decode


def ns(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("expected CLOCK_BOOTTIME nanoseconds")
    return value


class MotionLog:
    """One continuous round. The caller supplies acquisition and availability times."""
    def __init__(self, start_ns, team, golden, heading_cw_deg, *, source="pi"):
        if team not in ("red", "white") or type(golden) is not bool or source not in ("pi", "synthetic"):
            raise ValueError("team, phase or source")
        if type(heading_cw_deg) not in (float, int) or not math.isfinite(heading_cw_deg):
            raise ValueError("heading")
        self.start, self.lock = ns(start_ns), Lock()
        self.limit = self.start + (60 if golden else 120)*10**9
        self.data = dict(start_ns=self.start, team=team, golden=golden, heading_cw_deg=heading_cw_deg,
                         source=source, clock="CLOCK_BOOTTIME", poses=[], feedback=[])

    def _append(self, stream, sample_ns, ready_ns, **value):
        with self.lock:
            rows = self.data[stream]
            if not self.start <= ns(sample_ns) <= ns(ready_ns) <= self.limit:
                raise ValueError("wrong clock or outside round")
            if rows and (sample_ns <= rows[-1]["sample_ns"] or ready_ns < rows[-1]["ready_ns"]):
                raise ValueError("out-of-order sample")
            rows.append(dict(sample_ns=sample_ns, ready_ns=ready_ns, **value))

    def pose(self, sample_ns, ready_ns, x_mm, y_mm, yaw_cw_deg):
        values = [float(x_mm), float(y_mm), float(yaw_cw_deg)]
        if not all(map(math.isfinite, values)) or not (0 <= values[0] <= 3000 and 0 <= values[1] <= 2000):
            raise ValueError("field pose")
        self._append("poses", sample_ns, ready_ns, pose=values)

    def feedback(self, sample_ns, ready_ns, frame):
        frame = bytes(frame)
        decode(frame)
        self._append("feedback", sample_ns, ready_ns, feedback_hex=frame.hex())

    def export(self, folder, end_ns, out):
        """Call after field.record and both motion producers have stopped."""
        manifest = (Path(folder) / "session.json").read_bytes()
        meta = json.loads(manifest.decode("utf-8-sig"))
        with self.lock:
            if (not self.start < ns(end_ns) <= self.limit or
                    meta["source"] != self.data["source"] or meta["clock"] != self.data["clock"]
                    or ns(meta["origin_ns"]) > self.start or set(meta["profiles"]) != {"front", "rear"}):
                raise ValueError("not the matching front/rear recording")
            saved = {e["camera"] for e in meta["events"] if e["storage"] == "saved"
                     and self.start <= ns(e["sensor_ns"]) <= ns(e["copied_ns"]) <= end_ns}
            if (saved != {"front", "rear"} or not self.data["poses"]
                    or any(self.data[k] and self.data[k][-1]["ready_ns"] > end_ns for k in ("poses", "feedback"))):
                raise ValueError("missing frames, poses, or late data")
            result = dict(self.data, end_ns=end_ns, session_sha256=sha256(manifest).hexdigest())
            with Path(out).open("x", encoding="utf8") as f:
                json.dump(result, f, allow_nan=False)
                f.write("\n")
