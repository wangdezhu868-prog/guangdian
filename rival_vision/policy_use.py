"""Trace image delivery and first policy use separately. No model or device access."""
from hardware_v3.stop.log import check


def receipt(exposures, ready, delivered, fix):
    base = dict(ready_ns=ready, delivered_ns=delivered)
    camera = dict(base, exposure_ns=dict(exposures))
    rival = None if fix is None else dict(
        base, exposure_ns=max(exposures[k] for k in fix["cameras"]))
    return camera, rival


class InputTrace:
    """One per round. Kept outside policy resets so pending inputs retain their clocks."""
    def __init__(self, ttl_ns, counters):
        self.ttl = ttl_ns
        self.counters = counters
        self.waiting = {}
        self.camera = self.fix = None

    def deliver(self, loop, staged, exposures, ready, now, fix):
        first = min(exposures.values())
        check(max(exposures.values()) <= ready <= now, "unready camera batch")
        if now-first >= self.ttl:
            self.counters["expired_mail"] += 1
            return False
        staged.deliver(loop)
        self.camera, rival = receipt(exposures, ready, now, fix)
        self.waiting["camera"] = first
        if loop.golden or rival is not None:
            self.fix = rival
        if not loop.golden and rival is not None:
            self.waiting["radar"] = first
        return True

    def used(self, kwargs, result):
        """Called from Policy.command only, after SensorLoop's preconditions."""
        fresh = kwargs["new_cam"]
        if "gold_clock" in result:
            hit = result["gold_clock"]["used_s"] is not None
        else:
            hit = (kwargs.get("tracker_opponent_xy") is not None or
                   (fresh and kwargs.get("camera_opponent_xy") is not None))
        check((not fresh or self.camera is not None) and (not hit or self.fix is not None),
              "policy received untracked input")
        result["policy_use"] = dict(camera=self.camera if fresh else None,
                                    fix=self.fix if hit else None)
        self.waiting.clear()

    def tick(self, loop, now, elapsed_s):
        # Unused inputs can survive a missing pose or control timeout. Enforce
        # the same first-use limit on recovery; do not expire consumed memory.
        for key, first in list(self.waiting.items()):
            if now-first >= self.ttl:
                loop.data.pop(key, None)
                del self.waiting[key]
                self.counters["expired_before_use_"+key] += 1
        result = loop.tick(elapsed_s)
        if loop.recover:
            for key, consumed in loop.consumed.items():
                if key in loop.data and loop.data[key][0] <= consumed:
                    del loop.data[key]
        return result


def usage(rows, summarize):
    """Report the decision thread's calls, even when they ran on memory or ran late."""
    calls = late = 0
    samples = {k:[] for k in ("ready_to_policy", "exposure_to_policy", "policy_to_done",
                              "exposure_to_done", "exposure_to_timely_done", "fix_ready_to_policy")}
    delayed = {"camera":0, "fix":0}
    for row in rows:
        use = row.get("policy_use")
        if use is None:
            continue
        calls += 1
        tick = row["tick_ns"] if "tick_ns" in row else row["decision_ns"]
        done = row["done_ns"] if "done_ns" in row else row["preview_ns"]
        over = row["reason"] == "late_policy"
        late += int(over)
        samples["policy_to_done"].append((done-tick)/1e6)
        for key, item in use.items():
            if item is None:
                continue
            delayed[key] += int(item["delivered_ns"] < tick)
            if key == "fix":
                samples["fix_ready_to_policy"].append((tick-item["ready_ns"])/1e6)
                continue
            start = min(item["exposure_ns"].values())
            samples["ready_to_policy"].append((tick-item["ready_ns"])/1e6)
            samples["exposure_to_policy"].append((tick-start)/1e6)
            samples["exposure_to_done"].append((done-start)/1e6)
            if not over:
                samples["exposure_to_timely_done"].append((done-start)/1e6)
    return dict(status="recorded", calls=calls, late_calls=late, delayed=delayed,
                cameras=len(samples["exposure_to_policy"]), fixes=len(samples["fix_ready_to_policy"]),
                ready_wait_ge150=sum(v >= 150 for v in samples["ready_to_policy"]),
                age_ge150=sum(v >= 150 for v in samples["exposure_to_done"]),
                stages_ms={k:summarize(v) for k,v in samples.items()})
