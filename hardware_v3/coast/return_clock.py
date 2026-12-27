"""Decision opportunities before the first incoming-piece interaction.

Read-only replay of station_wait and its paired station_probe control. The
physics is the archived MuJoCo run (https://github.com/google-deepmind/mujoco).
No image, motor, estimator or physics code is executed. A timing opportunity
assumes ideal visibility and does not change the archived interception result.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "return_clock.json"
# cover.py, station_probe.py and station_wait.py use a common absolute clock.
STEP, END, HOLD = 5, 3000, 100
WAITS = (0, 150, 600, 1050, 1200, 1500)
CASES = ("short", "center", "long")
LANES = ("in_top", "in_bottom", "out_top", "out_bottom")
DUE = (1050, 1950)
SIGNS = (-1, 1)
FIELDS = ("case", "lane", "start_sign", "stop_sign")
TIMES = ("stable_ms", "usable_ms", "confirmed_ms")
# rival_vision/cross_probe_score.audit_tracker checks a main exposure at +50,
# ready at +135, delivered at +150. No intermediate opponent-only probes.
PERIOD, EXPOSURE, READY = 150, 50, 135
CLOCKS = ("pose", "one", "two")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ms(v, low=0, high=END):
    require(type(v) is int and low <= v <= high and v % STEP == 0, "invalid 5 ms timestamp")
    return v


def deadline(arm, due):
    """A contact belongs to the start of its archived 5 ms step."""
    return min([due] + [v[0] for v in arm["hits_ms"].values() if v])


def opportunities(spans, spawn, cutoff, clock):
    """Eligible decision instants. The cutoff is for retrospective censoring only.

    pose tests the station alone and can precede spawn. one and two require
    the latest one or two consecutive primary exposures since spawn. The older
    frame may have arrived while returning. The 100 ms confirmation interval
    must end by the latest exposure and remain unbroken through dispatch.
    """
    require(clock in CLOCKS and ms(spawn) <= ms(cutoff), "invalid clock or cutoff")
    result = []
    for t in range(PERIOD, cutoff, PERIOD):
        last = t if clock == "pose" else t - PERIOD + EXPOSURE
        if clock != "pose" and last - (PERIOD if clock == "two" else 0) < spawn:
            continue
        if any(a <= last - HOLD and t <= b for a, b in spans):
            result.append(t)
    return result


def validate_outcome(z, start):
    """Geometry of deflect.outcome. Rounded terminal states cannot prove rest."""
    status = z["status"]
    require(status in ("never_in", "rested_in", "entered_then_out", "unresolved"),
            "unknown disk status")
    x, y = z["final_mm"]
    margin = min(x - 33.5, 366.5 - x, y - 733.5, 1266.5 - y)
    require(math.isfinite(x) and math.isfinite(y)
            and abs(margin - z["final_margin_mm"]) <= .00011, "disk terminal margin")
    entered = z["entered"]
    sampled = z["sampled_in_ms"]
    require(type(entered) is bool, "missing crossing flag")
    if sampled is not None:
        ms(sampled, start)
        require(entered, "sample inside without crossing")
    if status != "unresolved":
        require(entered == (status != "never_in"), "crossing and outcome disagree")
        if status == "rested_in":
            require(sampled is not None and sampled <= END - HOLD and margin >= -.00011,
                    "missing terminal goal dwell")
        else:
            require(margin <= .00011, "terminal disk inside")


def validate_arm(z, wait, spawn=None, due=None):
    """Independently reconstruct inclusive spans and first-hit success."""
    setup = 0 if wait is None else 150
    require(z["wait_ms"] == wait and z["setup_ms"] == setup, "wrong preparation clock")
    resume = ms(z["resume_ms"], setup)
    if wait is not None:
        require(resume == setup + 40 * ((wait + 39) // 40), "wrong release permission")
    else:
        require(resume % PERIOD == 0, "wrong fixed reversal phase")
    request = z["first_request_ms"]
    if request is not None:
        require((ms(request, resume, END - STEP) - resume) % 40 == 0, "wrong return request phase")
    validate_outcome(z["own"], setup)
    prev = setup - 2 * STEP
    physical = z["physical_spans_ms"]
    for a, b in physical:
        ms(a, prev + 2 * STEP)
        prev = ms(b, a)
    usable = [[max(a, resume), b] for a, b in physical if b >= resume]
    require(z["usable_spans_ms"] == usable, "permission and spans disagree")

    def suffix(spans):
        if spans and spans[-1][1] == END and END - spans[-1][0] >= HOLD:
            return spans[-1][0]
        return None

    confirm = next((a + HOLD for a, b in usable if b - a >= HOLD), None)
    require([z[k] for k in TIMES] == [suffix(physical), suffix(usable), confirm],
            "retrospective and first confirmation times disagree")
    if z["stable_ms"] is not None:
        require(z["own"]["status"] == "rested_in"
                and math.dist(z["car_final_mm"], [640., 1000.]) <= 35.0001, "invalid final return")
    covered = None if due is None else any(a <= due - HOLD and b >= due for a, b in usable)
    require(z["ready_at_due"] is covered, "incorrect deadline status")
    if due is None:
        return
    require(ms(z["spawn_ms"], setup + STEP, due - STEP) == spawn, "arrival clock drift")
    validate_outcome(z["incoming"], spawn)
    hits = z["hits_ms"]
    require(set(hits) == {"plate", "piece", "wall"}, "missing contact channel")
    for series in hits.values():
        # Several contact points can occur in one MuJoCo time step.
        require(series == sorted(series), "contact order")
        for t in series:
            ms(t, spawn, END - STEP)
    p = hits["plate"]
    primary = bool(p) and all(p[0] < t for t in hits["piece"] + hits["wall"])
    clean = primary and z["incoming"]["status"] == "never_in" and z["own"]["status"] == "rested_in"
    require(z["primary"] is primary and z["clean"] is clean
            and z["hit_before_permission"] is (primary and p[0] < resume), "contact judgement")


def savings(pairs):
    out = {}
    for k in TIMES:
        ds = [a[k] - b[k] for a, b in pairs if a[k] is not None and b[k] is not None]
        out[k] = dict(joint=len(ds), earlier=sum(d > 0 for d in ds), tied=ds.count(0),
                      median_saved_ms=median(ds) if ds else None,
                      range_ms=[min(ds), max(ds)] if ds else None)
    return out


def contrasts(pairs):
    left = sum(a for a, _ in pairs)
    right = sum(b for _, b in pairs)
    return dict(fixed=left, release=right, net=right-left,
                gained=sum(b and not a for a, b in pairs), lost=sum(a and not b for a, b in pairs))


def source_summary(rows, isolated, key):
    """Independently reproduce the complete station_wait.summarize section."""
    def pair(r):
        return r["fixed"], r["release"][key]

    def tally(group):
        pairs = [pair(r) for r in group]
        a, b = zip(*pairs)
        flags = contrasts([(x["clean"], y["clean"]) for x, y in pairs])
        return dict(total=len(group), **flags, savings=savings(pairs),
                    wait_interceptions=sum(z["clean"] and z["hit_before_permission"] for z in b),
                    during_wait_at_due=sum(z["resume_ms"] > r["due_ms"] for z, r in zip(b, group)),
                    ready_at_due=[sum(z["ready_at_due"] for z in arm) for arm in (a, b)],
                    own_retained=[sum(z["own"]["status"] == "rested_in" for z in arm) for arm in (a, b)],
                    unresolved=[sum("unresolved" in (z["own"]["status"], z["incoming"]["status"])
                                    for z in arm) for arm in (a, b)],
                    touched_entered=[sum(z["primary"] and z["incoming"]["entered"] for z in arm)
                                     for arm in (a, b)])
    result = dict(resume_ms=pair(isolated[0])[1]["resume_ms"],
                  isolated=savings([pair(r) for r in isolated]), all=tally(rows))
    for due, lane in product(DUE, ("in", "out")):
        result[f"{lane}_{due}"] = tally([r for r in rows if r["due_ms"] == due
                                         and r["lane"].startswith(lane + "_")])
    return result


def validate(data, probe):
    def key(z):
        require(type(z["start_sign"]) is int and type(z["stop_sign"]) is int, "invalid signs")
        return tuple(z[k] for k in FIELDS)
    rows, isolated = data["rows"], data["isolated"]
    require(data["station_mm"] == 640 and data["waits_ms"] == list(WAITS)
            and probe["stations_mm"] == [750, 640] and probe["due_ms"] == list(DUE)
            and probe["stop_x_mm"] == 310, "different study")
    controls = {key(z): z for z in probe["controls"]}
    refs = {(key(z), z["due_ms"], z["arm"]): z for z in probe["rows"]}
    require(set(controls) == set(product(CASES, LANES, SIGNS, SIGNS))
            and len(controls) == len(probe["controls"])
            and set(refs) == set(product(controls, DUE, ("fixed", "release")))
            and len(refs) == len(probe["rows"]), "incomplete control grid")
    require(len(isolated) == len(CASES) and {r["case"] for r in isolated} == set(CASES)
            and len(rows) == len(controls) * len(DUE)
            and {(key(r), r["due_ms"]) for r in rows} == set(product(controls, DUE)),
            "incomplete paired grid")
    for r in rows + isolated:
        require(set(r["release"]) == set(map(str, WAITS)), "waiting arm mismatch")
    for r in isolated:
        validate_arm(r["fixed"], None)
        for wait in WAITS:
            validate_arm(r["release"][str(wait)], wait)
    for r in rows:
        k, due = key(r), r["due_ms"]
        control = controls[k]
        validate_outcome(control, 0)
        require(control["status"] == "rested_in" and control["final_margin_mm"] > 0
                and type(control["gate_step"]) is int, "unverified scoring path")
        spawn = due - STEP * control["gate_step"]
        validate_arm(r["fixed"], None, spawn, due)
        for wait in WAITS:
            validate_arm(r["release"][str(wait)], wait, spawn, due)
        for name, z in (("fixed", r["fixed"]), ("release", r["release"]["0"])):
            ref = refs[k, due, name]
            old = ref["stations"]["640"]
            require(ref["delivery_verified"] is True and ref["spawn_ms"] == spawn
                    and old["return_ms"] == z["resume_ms"]
                    and all(old[f] == z[f] for f in ("hits_ms", "incoming", "own", "clean",
                                                     "primary", "car_final_mm", "car_at_spawn_mm")),
                    "unpaired zero-wait reference")
    require(data["summaries"] == {str(w): source_summary(rows, isolated, str(w)) for w in WAITS},
            "station_wait summary differs from rows")


def paired_row(r, wait):
    due = r["due_ms"]
    fixed, release = r["fixed"], r["release"][str(wait)]
    spawn = fixed["spawn_ms"]
    # Identical cutoff for the pair. Also freeze an earlier common bound
    # across all waits to avoid treating a later contact as an earlier return.
    cutoff = min(deadline(z, due) for z in (fixed, release))
    frozen = min([cutoff] + [deadline(z, due) for z in r["release"].values()])

    def sample(z):
        times = {mode: opportunities(z["usable_spans_ms"], spawn, cutoff, mode) for mode in CLOCKS}
        first = z["hits_ms"]["plate"][0] if z["hits_ms"]["plate"] else None
        request = z["first_request_ms"]
        return dict(clean=z["clean"], primary=z["primary"], plate_ms=first,
                    own_retained=z["own"]["status"] == "rested_in",
                    permission_ms=z["resume_ms"], first_request_ms=request,
                    no_request_before_plate=first is not None and (request is None or request >= first),
                    before_permission=z["hit_before_permission"], ticks_ms=times)
    return dict(**{k: r[k] for k in FIELDS}, due_ms=due, spawn_ms=spawn,
                cutoff_ms=cutoff, all_waits_cutoff_ms=frozen, fixed=sample(fixed), release=sample(release))


def count_arm(rows, arm):
    zs = [row[arm] for row in rows]
    return dict(clean=sum(z["clean"] for z in zs),
                clean_before_permission=sum(z["clean"] and z["before_permission"] for z in zs),
                clean_no_prior_request=sum(z["clean"] and z["no_request_before_plate"] for z in zs),
                no_request=sum(z["first_request_ms"] is None for z in zs),
                contact_after_other_or_simultaneous=sum(z["plate_ms"] is not None and not z["primary"]
                                                       for z in zs),
                own_retained=sum(z["own_retained"] for z in zs))


def compare(rows, mode):
    def details(r, arm):
        ticks = r[arm]["ticks_ms"][mode]
        lead = r["cutoff_ms"] - ticks[0] if ticks else 0
        full = lead >= PERIOD
        return dict(any=bool(ticks), full=full, partial=0 < lead < PERIOD, none=not ticks,
                    total_ticks=len(ticks), full_ticks=sum(t + PERIOD <= r["cutoff_ms"] for t in ticks),
                    clean_with_full=full and r[arm]["clean"],
                    clean_without_tick=not ticks and r[arm]["clean"],
                    missed_with_full=full and not r[arm]["clean"])

    result = {}
    for name in ("fixed", "release"):
        items = [details(r, name) for r in rows]
        result[name] = {k: sum(z[k] for z in items) for k in items[0]}
    result["full_pairs"] = contrasts([(details(r, "fixed")["full"], details(r, "release")["full"])
                                      for r in rows])
    diffs = [r["fixed"]["ticks_ms"][mode][0] - r["release"]["ticks_ms"][mode][0]
             for r in rows if r["fixed"]["ticks_ms"][mode] and r["release"]["ticks_ms"][mode]]
    result["joint_ticks"] = len(diffs)
    result["median_first_tick_saved_ms"] = median(diffs) if diffs else None
    return result


def cost(rows, zero, mode):
    """Zero versus delayed release under one common bound for all seven arms."""
    def full_ticks(r):
        return [t for t in r["release"]["ticks_ms"][mode] if t + PERIOD <= r["all_waits_cutoff_ms"]]
    pairs = [(full_ticks(a), full_ticks(b)) for a, b in zip(zero, rows, strict=True)]
    delayed = [b[0] - a[0] for a, b in pairs if a and b]
    return dict(zero_full=sum(bool(a) for a, _ in pairs), wait_full=sum(bool(b) for _, b in pairs),
                lost_full=sum(bool(a) and not b for a, b in pairs),
                gained_full=sum(not a and bool(b) for a, b in pairs),
                net_ticks_lost=sum(len(a)-len(b) for a, b in pairs),
                jointly_full=len(delayed), median_delay_ms=median(delayed) if delayed else None)


def section(rows):
    return dict(n=len(rows), fixed=count_arm(rows, "fixed"), release=count_arm(rows, "release"),
                interceptions=contrasts([(r["fixed"]["clean"], r["release"]["clean"]) for r in rows]),
                clocks={mode: compare(rows, mode) for mode in CLOCKS})


def analyze(data):
    zero = [paired_row(r, 0) for r in data["rows"]]
    summaries = {}
    branches = {}
    for wait in WAITS:
        rows = [paired_row(r, wait) for r in data["rows"]] if wait else zero
        branches[str(wait)] = rows
        parts = {f"{direction}_{due}": section([r for r in rows if r["due_ms"] == due
                                                and r["lane"].startswith(direction + "_")])
                 for direction, due in product(("in", "out"), DUE)}
        summaries[str(wait)] = dict(
            all=section(rows), strata=parts,
            vs_zero={mode: cost(rows, zero, mode) for mode in CLOCKS},
            clean_lost_vs_zero=sum(a["release"]["clean"] and not b["release"]["clean"]
                                   for a, b in zip(zero, rows, strict=True)),
            clean_gained_vs_zero=sum(not a["release"]["clean"] and b["release"]["clean"]
                                     for a, b in zip(zero, rows, strict=True)))
    return dict(scope="Archived synthetic MuJoCo timing upper bound, ideal visibility, no new actions",
                assumptions=dict(station_mm=640, step_ms=STEP, horizon_ms=END, dwell_ms=HOLD,
                                 absolute_period_ms=PERIOD, exposure_offset_ms=EXPOSURE,
                                 ready_offset_ms=READY, delivery_offset_ms=PERIOD,
                                 pose="Station and own disk only. May precede spawn.",
                                 one="Latest main exposure after or at spawn.",
                                 two="Two consecutive main exposures after or at spawn.",
                                 hold="Ready by latest exposure and continuously through dispatch.",
                                 cutoff="Strictly before due and first incoming contact in either arm.",
                                 full="Time remaining >= one period. No motion or continued stability inferred.",
                                 vs_zero="Same earliest cutoff over fixed and all six release waits.",
                                 request="Nonzero held return request, not measured motion."),
                references=["hardware_v3/coast/station_wait.py:timing",
                            "hardware_v3/coast/deflect.py:outcome",
                            "hardware_v3/coast/incoming_choice.py:select",
                            "rival_vision/cross_probe_score.py:audit_tracker",
                            "https://github.com/google-deepmind/mujoco"],
                summaries=summaries, rows=branches)


def study(root=ROOT):
    source = (root / "station_wait.json").read_bytes()
    earlier = (root / "station_probe.json").read_bytes()
    data, probe = json.loads(source), json.loads(earlier)
    require(data["source_sha256"] == sha256(earlier).hexdigest(), "station_probe digest mismatch")
    validate(data, probe)
    return dict(station_wait_sha256=sha256(source).hexdigest(), station_probe_sha256=data["source_sha256"],
                **analyze(data))


def run(save=False, out=OUT, root=ROOT):
    if save and out.exists():
        raise FileExistsError(out)
    report = study(root)
    if save:
        with out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    require(json.loads(out.read_bytes()) == report, "return_clock archive differs from recomputation")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="create a new report, never overwrite")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = run(args.save, args.out)
    for wait, summary in result["summaries"].items():
        group = summary["all"]
        print(wait, "clean", group["interceptions"], "no previous request",
              group["release"]["clean_no_prior_request"], "full pairs",
              {k: v["full_pairs"] for k, v in group["clocks"].items()}, flush=True)
