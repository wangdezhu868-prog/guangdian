"""One-batch Mini calibration. Export and verify measurements without device I/O."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from hardware_v3.stop.log import check

FACES = ("F","B","L","R")
OPPOSITE = dict(F="B", B="F", L="R", R="L")
WHEELS = ("stock","silicone")
CAMERAS = ("front","rear")
LOADS = ("empty","loaded")
SCHEMA = "mini294-calibration-1"
FIELDS = {
    "camera": ("camera","lens","plane","forward_mm","right_mm","height_mm","exposure_to_ready_p95_ms"),
    "braking": ("wheel","face","load","pieces","retained","command_mm_s","ground_mm_s",
                "peak_mm","allowed_mm","v0_mm_s","v1_mm_s","interval_ms"),
    "slip": ("wheel","face","command_mm_s","ground_mm_s","encoder_mm_s","allowed_residual_mm_s"),
    "neutral": ("wheel","face","run_id","command_mm_s","paired","direct_decel_mm_s2",
                "neutral_decel_mm_s2","min_ratio","ready_ns","write_ns","mcu_trace"),
}
TRACE = ("run_id","face","event","ns","axis_mm_s")


def template(folder, *, setup="", wheel="stock"):
    """Write four blank measurement forms. Never pre-confirm any measurement."""
    check(wheel in WHEELS, "wheel")
    root = Path(folder)
    root.mkdir(parents=True,exist_ok=False)
    forms = {
        "camera": [dict(camera=c,lens=f"lenses/{c}.json",plane=f"plane/{c}.json") for c in CAMERAS],
        "braking": [dict(wheel=wheel,face=f,load=l,pieces=0 if l=="empty" else "")
                    for l in LOADS for f in FACES],
        "slip": [dict(wheel=w,face=f) for w in WHEELS for f in FACES],
        "neutral": [dict(wheel=wheel,face=f) for f in FACES],
    }
    for name,rows in forms.items():
        with (root/(name+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
            writer = csv.DictWriter(f,("setup",*FIELDS[name],"evidence"))
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(setup=setup,**row))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _digest(path):
    check(path.is_file() and path.stat().st_size > 0, "missing or empty recording "+str(path))
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def _rows(path, columns):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames or ()) == columns, "unexpected header in "+path.name)
        for row in reader:
            check(None not in row and None not in row.values(), "wrong column count in "+path.name)
            yield {k:v.strip() for k,v in row.items()}


def _number(row,key,*,signed=False):
    x = float(row[key])
    check(math.isfinite(x) and (signed or x>0), "invalid "+key)
    return x


def _audit_mcu(path, run_id, face):
    """Use raw target events on one board clock, not feedback receipt times.

    Project the requested target onto the incoming direction. Require the
    observed positive -> zero -> negative reversal in both the UART receive
    and control-loop sample streams. The clock need not share the host epoch.
    """
    events = list(_rows(path,TRACE))
    before = -1
    received = None
    first_zero = first_negative = None
    prior = sampled_zero = sampled_negative = False
    for r in events:
        check(r["run_id"] == run_id and r["face"] == face and r["event"] in ("rx","sample"),
              "MCU trace identity or event")
        t, v = int(r["ns"]), int(r["axis_mm_s"])
        check(t>before and abs(v)<=650, "MCU time or target")
        before = t
        if r["event"] == "rx":
            received = v
            if v == 0 and first_zero is None:
                first_zero = t
            if v < 0 and first_negative is None:
                first_negative = t
            check((first_negative is None or v<0) and (first_zero is None or v<=0),
                  "multiple MCU reversals")
        else:
            check(v == received, "target sample differs from latest complete frame")
            if v>0:
                prior = True
            elif v == 0:
                sampled_zero |= prior
            else:
                sampled_negative = True
    interval = None if first_zero is None or first_negative is None else first_negative-first_zero
    return dict(zero_sampled=sampled_zero, reverse_sampled=sampled_negative,
                receive_interval_ns=interval,
                passed=sampled_zero and sampled_negative and interval is not None and interval>=10_000_000)


def _camera(c, lens, plane, center, source):
    from hardware_v3.rival.tracker import CameraPlane
    from hardware_v3.field.calibrate import lens_spec
    profile = lens["profile"]
    check(lens["camera"] == plane["camera"] == c and lens["source"] == plane["source"] == source
          and not lens["reject"] and profile == plane["profile"] and profile["id"]
          and profile["size"] == plane["image_size_px"] and plane["plane_z_mm"] == 17
          and lens["rectified_K"] == plane["rectified_K"], "lens/plane identity")
    if source == "pi":
        check(profile["id"]!="SIM" and profile["optics"] not in ("","SIM"), "simulation camera")
    spec = lens_spec(lens)
    check(plane.get("lens_spec") == spec, "changed or unverified optics")
    CameraPlane(c,plane,center)


def _seal(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def export(folder, out, *, setup, wheel, source="pi", reviewer="", field_limit=.30):
    """Make one self-contained JSON for the selected car and wheel set."""
    check(wheel in WHEELS and source in ("pi","synthetic") and setup.strip(), "setup, wheel or source")
    check(.30 <= field_limit <= .65, "field limit")
    root = Path(folder)
    evidence, inputs = {}, {}
    def asset(name):
        check(name and not Path(name).is_absolute() and (root/name).resolve().is_relative_to(root.resolve()),
              "use batch-relative evidence paths")
        if name not in evidence:
            evidence[name] = _digest(root/name)
        return root/name

    def cells(name, keys, expected):
        path = root/(name+".csv")
        inputs[name] = _digest(path)
        rows = {}
        for r in _rows(path,("setup",*FIELDS[name],"evidence")):
            key = tuple(r[k] for k in keys)
            check(key not in rows and r["setup"] == setup, "duplicate row or wrong setup in "+name)
            check(name not in ("braking","neutral") or r["wheel"] == wheel, "different wheel")
            asset(r["evidence"])
            rows[key] = r
        check(set(rows) == set(expected), "incomplete "+name)
        return rows

    cams = cells("camera",("camera",),[(c,) for c in CAMERAS])
    brakes = cells("braking",("load","face"),[(l,f) for l in LOADS for f in FACES])
    slip = cells("slip",("wheel","face"),[(w,f) for w in WHEELS for f in FACES])
    neutral = cells("neutral",("face",),[(f,) for f in FACES])
    lenses,planes,centers,latency = {},{},{},{}
    for (c,),r in cams.items():
        lenses[c],planes[c] = _read(asset(r["lens"])),_read(asset(r["plane"]))
        centers[c] = [_number(r,k,signed=True) for k in ("forward_mm","right_mm","height_mm")]
        _camera(c,lenses[c],planes[c],centers[c],source)
        latency[c] = _number(r,"exposure_to_ready_p95_ms")
    check(lenses["front"]["profile"]["id"] != lenses["rear"]["profile"]["id"], "duplicate camera")

    # A stop from the write timestamp includes output, GMR and mechanical
    # response. Only an independently measured slope during saturated braking
    # scales the simulated force. Loaded stops stay separate from empty stops.
    references, scales = {l:{} for l in LOADS}, {}
    residuals = {w:{} for w in WHEELS}
    reasons = []
    if source != "pi" or not reviewer.strip():
        reasons.append("unreviewed_or_synthetic")
    if max(latency.values()) >= 120:
        reasons.append("camera_latency")
    required = round((field_limit-.002)*1000)
    count = set()
    for (load,face),r in brakes.items():
        pieces = int(r["pieces"])
        check((load=="empty" and pieces==0 and r["retained"]=="empty") or
              (load=="loaded" and 0<pieces<=32 and r["retained"]=="yes"), "load not matched")
        if pieces:
            count.add(pieces)
        peak = references[load][face] = _number(r,"peak_mm")
        cmd,ground = _number(r,"command_mm_s"),_number(r,"ground_mm_s")
        check(cmd<=650,"invalid brake command")
        if min(cmd,ground)<required or not r["allowed_mm"] or peak>_number(r,"allowed_mm"):
            reasons.append("brake_"+load+"_"+face)
        if load=="empty":
            begin,end = _number(r,"v0_mm_s"),_number(r,"v1_mm_s",signed=True)
            check(0<=end<begin<=ground,"invalid saturated braking segment")
            scales[OPPOSITE[face]] = (begin-end)*1000/_number(r,"interval_ms")/1800
    check(len(count)==1,"different piece counts")

    for (w,face),r in slip.items():
        cmd = _number(r,"command_mm_s")
        check(cmd<=650 and cmd==_number(slip["stock",face],"command_mm_s"), "unpaired wheel speeds")
        ground = _number(r,"ground_mm_s")
        delta = residuals[w][face] = _number(r,"encoder_mm_s")-ground
        if w==wheel and (cmd<required or not r["allowed_residual_mm_s"] or
                         abs(delta)>_number(r,"allowed_residual_mm_s")):
            reasons.append("slip_"+face)

    checks, delays, identities = {},[],set()
    for (face,),r in neutral.items():
        identity = r["run_id"]
        check(identity and identity not in identities,"missing or repeated reversal run")
        identities.add(identity)
        ready,write = int(r["ready_ns"]),int(r["write_ns"])
        check(0<=ready<=write,"host clock")
        delays.append((write-ready)/1e6)
        ratio = _number(r,"neutral_decel_mm_s2")/_number(r,"direct_decel_mm_s2")
        minimum = _number(r,"min_ratio") if r["min_ratio"] else None
        cmd = _number(r,"command_mm_s")
        check(cmd<=650 and r["paired"] in ("yes","no") and (minimum is None or minimum<=1),
              "reversal pairing or ratio")
        raw = (_audit_mcu(asset(r["mcu_trace"]),identity,face) if r["mcu_trace"] else None)
        checks[face] = dict(run_id=identity,brake_ratio=ratio,minimum=minimum,mcu=raw,
                            passed=bool(raw and raw["passed"] and r["paired"]=="yes" and
                                        cmd>=required and minimum is not None and ratio>=minimum))

    # The two capabilities remain independent. Qualification never enables an
    # option implicitly. Missing MCU evidence cannot block a stock-mode export.
    control = dict(wheel_limit_m_s=.30 if reasons else field_limit,
                   enable_host_neutral_dwell=not reasons and all(r["passed"] for r in checks.values()))
    simulation = dict(brake_scale=scales,vision_delay_ms=latency,communication_delay_ms=max(delays),
                      slip_residual_mm_s=residuals[wheel],stop_mm=references)
    data = dict(schema=SCHEMA,source=source,setup=setup,wheel=wheel,reviewer=reviewer.strip(),
                inputs=inputs,evidence=evidence,control=control,simulation=simulation,
                field_limit_m_s=field_limit,blocked=reasons,neutral=checks,loaded_pieces=count.pop(),
                wheel_residuals_mm_s=residuals,lenses=lenses,planes=planes,centers=centers)
    data["sha256"] = _seal(data)
    with Path(out).open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,indent=2,ensure_ascii=False)
        f.write("\n")
    return data


def load(path):
    """Check the exported bundle on startup. Its digest detects accidental edits."""
    data = _read(Path(path))
    digest = data.pop("sha256",None)
    check(data.get("schema")==SCHEMA and digest==_seal(data),"invalid calibration or digest")
    control = data["control"]
    approved = data["source"]=="pi" and bool(data["reviewer"]) and not data["blocked"]
    check(data["source"] in ("pi","synthetic") and data["wheel"] in WHEELS and
          .30<=data["field_limit_m_s"]<=.65 and set(data["neutral"])==set(FACES)
          and control["wheel_limit_m_s"]==(.30 if not approved else data["field_limit_m_s"])
          and control["enable_host_neutral_dwell"] is
              (approved and all(r["passed"] is True for r in data["neutral"].values())),
          "inconsistent control qualification")
    return dict(data,sha256=digest)
