"""Trace bare-board continuity in local EasyEDA Pro 3.2.149 CAM exports.

Usage: python check_cam.py <gerber.zip> [--source <matching.epro2>] [--out cam_check.json]
Dependencies: pyclipper, shapely >= 2.  All distances are in integer units of
10 nm. Arc chords have <= 0.5 um ideal sagitta. Only this exporter dialect is
supported. Use the editor's design rules separately. No file leaves this PC.
"""

from __future__ import annotations
import argparse, collections, hashlib, json, math, pathlib, re, zipfile
from functools import lru_cache
from collections import defaultdict
import pyclipper as pc
from shapely import Polygon, STRtree, points, prepare, covers, make_valid, Point

LAYERS = {1: "GTL", 15: "G1", 16: "G2", 17: "G3", 18: "G4", 2: "GBL"}
UNIT = 100000
MIL = 2540
TOL = 50


def mil(a, b):
    return round(a * MIL), round(b * MIL)


def mm(p):
    return tuple(round(a / UNIT, 5) for a in p)


def digest(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def union(contours, mode=pc.PFT_NONZERO, negatives=(), tree=False, strict=False):
    q = pc.Pyclipper()
    q.StrictlySimple = strict
    q.AddPaths(contours, pc.PT_SUBJECT, True)
    if negatives:
        q.AddPaths(negatives, pc.PT_CLIP, True)
    call = q.Execute2 if tree else q.Execute
    return call(pc.CT_DIFFERENCE if negatives else pc.CT_UNION, mode, pc.PFT_NONZERO)


def polygons(node):
    for c in node.Childs:
        if not c.IsHole:
            yield Polygon(c.Contour, [h.Contour for h in c.Childs])
        yield from polygons(c)


def sweep(path, radius):
    q = pc.PyclipperOffset(arc_tolerance=TOL)
    q.AddPath(path, pc.JT_ROUND, pc.ET_OPENROUND)
    return q.Execute(radius)


@lru_cache(None)
def flash_shape(kind, w, h):
    if kind == "R":
        x = w // 2
        y = h // 2
        return [(-x, -y), (x, -y), (x, y), (-x, y)]
    if kind == "C" or kind == "O":
        if w == h:
            n = 4 * max(4, math.ceil(math.pi / (4 * math.acos(1 - TOL / (w / 2)))))
            return [
                (round(w / 2 * math.cos(math.tau * i / n)), round(w / 2 * math.sin(math.tau * i / n)))
                for i in range(n)
            ]
        x = max(w - h, 0) // 2
        y = max(h - w, 0) // 2
        return sweep([(-x, -y), (x, y)], min(w, h) / 2)[0]
    raise ValueError(kind)


def arc(a, b, i, j, ccw):
    x = a[0] + i
    y = a[1] + j
    r = math.hypot(i, j)
    if abs(r - math.dist(b, (x, y))) > 100:
        raise ValueError(("arc radius mismatch", a, b, i, j))
    t = math.atan2(-j, -i)
    sign = 1 if ccw else -1
    d = sign * ((sign * (math.atan2(b[1] - y, b[0] - x) - t)) % math.tau or math.tau)
    n = max(2, math.ceil(abs(d) / (2 * math.acos(1 - min(1, TOL / r)))))
    return [
        (round(x + r * math.cos(t + d * k / n)), round(y + r * math.sin(t + d * k / n)))
        for k in range(1, n)
    ] + [b]


def gerber(raw):
    s = raw.decode("utf8")
    assert "%FSLAX45Y45*%" in s and "%MOMM*%" in s and s.strip().endswith("M02*")
    apertures = {}
    ap = None
    cu = []
    region = None
    prev = None
    for l in s.splitlines():
        if not l or l.startswith("G04 ") or l in ("%FSLAX45Y45*%", "%MOMM*%", "M02*", "G75*"):
            continue
        if m := re.fullmatch(r"%ADD(\d+)([RCO]),([\d.]+)(?:X([\d.]+))?\*%", l):
            k, shape, w, h = m.groups()
            apertures[k] = (shape, round(float(w) * UNIT), round(float(h or w) * UNIT))
            continue
        if m := re.fullmatch(r"G54D(\d+)\*", l):
            ap = apertures[m[1]]
            continue
        if l == "G36*":
            assert region is None
            region = []
            continue
        if l == "G37*":
            assert region and len(region) >= 3
            # Exported copper areas include folded keyhole contours.
            try:
                cu.extend(union([region], pc.PFT_EVENODD, strict=True))
            except pc.ClipperException:
                if pc.Area(region) != 0:
                    raise
            region = None
            continue
        m = re.fullmatch(r"G0([123])X(-?\d+)Y(-?\d+)(?:I(-?\d+)J(-?\d+))?D0([123])\*", l)
        if not m:
            raise ValueError("unsupported Gerber record " + l)
        kind, x, y, i, j, op = m.groups()
        p = (int(x), int(y))
        if op == "3":
            assert region is None and ap
            cu.append([(p[0] + dx, p[1] + dy) for dx, dy in flash_shape(*ap)])
        elif op == "2":
            if region is not None:
                assert not region
                region.append(p)
        else:
            assert prev is not None
            path = [p] if kind == "1" else arc(prev, p, int(i), int(j), kind == "3")
            if region is not None:
                region.extend(path)
            else:
                assert ap[0] == "C"
                cu.extend(sweep([prev] + path, ap[1] / 2))
        prev = p
    assert region is None and cu
    return cu


def drill(raw):
    s = raw.decode()
    assert "METRIC,LZ,0000.00000" in s and s.strip().endswith("M30")
    defs = {}
    size = None
    holes = []
    for l in s.splitlines():
        if l.startswith(";") or l in ("M48", "G90", "G05", "%", "M30", "METRIC,LZ,0000.00000", ""):
            continue
        if m := re.fullmatch(r"T(\d+)C([\d.]+)", l):
            defs[m[1]] = round(float(m[2]) * UNIT)
            continue
        if m := re.fullmatch(r"T(\d+)", l):
            size = defs[m[1]]
            continue
        m = re.fullmatch(r"X([-\d.]+)Y([-\d.]+)(?:G85X([-\d.]+)Y([-\d.]+))?", l)
        if not m or not size:
            raise ValueError("unsupported drill " + l)
        x, y, b, c = [round(float(v) * UNIT) if v is not None else None for v in m.groups()]
        holes.append(((x, y), (x, y) if b is None else (b, c), size))
    return holes


def readsource(path):
    with zipfile.ZipFile(path) as project:
        (ep,) = [f for f in project.namelist() if f.endswith(".epru")]
        raw = project.read(ep).decode()
    keys = {}
    active = False
    docs = set()
    fpvias = defaultdict(dict)
    fppads = {}
    lib = {}
    for l in raw.split("|\n"):
        if not l.strip():
            continue
        a, b = l.split("||", 1)
        a = json.loads(a)
        if a["type"] == "DOCHEAD":
            doc = json.loads(b)
            active = doc["docType"] == "PCB"
            if active:
                docs.add(doc["uuid"])
        elif doc["docType"] == "FOOTPRINT" and a["type"] == "VIA" and b:
            fpvias[doc["uuid"]][a["id"]] = json.loads(b)
        elif doc["docType"] == "FOOTPRINT" and a["type"] == "PAD" and b:
            fppads[(doc["uuid"], a["id"])] = json.loads(b)
        elif doc["docType"] == "DEVICE" and a["type"] == "META" and b:
            lib[doc["uuid"]] = json.loads(b).get("attributes", {}).get("Footprint")
        elif active:
            key = a["id"]
            ticket = a["ticket"]
            if key in keys and keys[key][0] > ticket:
                continue
            keys[key] = (ticket, a["type"], json.loads(b) if b else None)
    assert len(docs) == 1
    r = {k: (t, b) for k, (_, t, b) in keys.items() if b}
    refs = {b["parentId"]: b["value"] for t, b in r.values() if t == "ATTR" and b["key"] == "Footprint"}
    for t, b in r.values():
        if t == "ATTR" and b["key"] == "Device" and b["value"] in lib:
            refs.setdefault(b["parentId"], lib[b["value"]])
    # Thermal vias embedded in U3 are PAD_NET entries in the source and drill
    # objects only in the CAM export, not separate named FlyingProbe pins.
    for key, (t, b) in list(r.items()):
        if t != "PAD_NET":
            continue
        _, owner, pin, pad = json.loads(key)
        if pad not in fpvias.get(refs[owner], {}):
            value = fppads[(refs[owner], pad)]
            u = r[owner][1]
            angle = math.radians(u["angle"])
            x = value["centerX"]
            y = value["centerY"]
            # Bottom-side components on this revision are horizontal two-pad
            # local footprints. Reject untested asymmetric transformations.
            if u["layerId"] == 2:
                assert abs(y) < 0.0001
            b["predicted_xy"] = mil(
                u["x"] + x * math.cos(angle) - y * math.sin(angle),
                u["y"] + x * math.sin(angle) + y * math.cos(angle),
            )
            b["predicted_side"] = u["layerId"]
            continue
        via = dict(fpvias[refs[owner]][pad])
        u = r[owner][1]
        assert pin == pad and u["layerId"] == 1
        angle = math.radians(u["angle"])
        x = via["centerX"]
        y = via["centerY"]
        via.update(
            centerX=u["x"] + x * math.cos(angle) - y * math.sin(angle),
            centerY=u["y"] + x * math.sin(angle) + y * math.cos(angle),
            netName=b["padNet"],
        )
        del r[key]
        r[owner + "." + pad] = ("VIA", via)
    return r


class Graph:
    def __init__(self):
        self.parent = {}

    def root(self, a):
        self.parent.setdefault(a, a)
        q = a
        while self.parent[q] != q:
            q = self.parent[q]
        while a != q:
            self.parent[a], a = q, self.parent[a]
        return q

    def join(self, a, b):
        a = self.root(a)
        b = self.root(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def compare_source(rows, pinpos, data):
    """Native exporter renames some long nets NET_n. Require a bijection."""
    ds = {v["parentId"]: v["value"] for t, v in rows.values() if t == "ATTR" and v["key"] == "Designator"}
    places = {
        ds[k]: (b["layerId"], mil(b["x"], b["y"]))
        for k, (t, b) in rows.items()
        if t == "COMPONENT" and k in ds
    }
    export_places = {
        name: (1 if face == "T" else 2, mil(x, y))
        for i, name, face, x, y, a in data["components"]["rows"]
        if not re.fullmatch(r"PAD\d+", name) or name in places
    }
    errors = []
    for name in sorted(set(places) | set(export_places)):
        if (
            name not in places
            or name not in export_places
            or places[name][0] != export_places[name][0]
            or math.dist(places[name][1], export_places[name][1]) > 2
        ):
            errors.append(("placement", name, places.get(name), export_places.get(name)))
    labels = defaultdict(list)
    predicted = defaultdict(list)
    for ident, (t, b) in rows.items():
        if t != "PAD_NET":
            continue
        _, owner, pin, *_ = json.loads(ident)
        labels[ds[owner] + "_" + pin].append(b["padNet"])
        predicted[ds[owner] + "_" + pin].append((b["predicted_side"], b["predicted_xy"]))
    export = defaultdict(list)
    for pin, detail in pinpos.items():
        name = pin.split("#")[0]
        export[name].append(detail["net"])
        exp = tuple(round(v * UNIT) for v in detail["mm"])
        choices = [c for c in predicted[name] if c[0] == detail["layer"] and math.dist(c[1], exp) <= 3]
        if not choices:
            errors.append(("pad centre", name, detail["mm"], predicted[name]))
        else:
            predicted[name].remove(choices[0])
    alias = {}
    rev = {}
    for name in sorted(set(labels) | set(export)):
        if (
            len(labels[name]) != len(export[name])
            or len(set(labels[name])) != 1
            or len(set(export[name])) != 1
        ):
            errors.append(("multiplicity", name, labels[name], export[name]))
            continue
        target = labels[name][0] or "NC:" + name
        raw = export[name][0]
        if (
            (raw != target and not re.fullmatch(r"NET_\d+", raw))
            or alias.get(raw, target) != target
            or rev.get(target, raw) != raw
        ):
            errors.append(("net", name, raw, target))
        alias[raw] = target
        rev[target] = raw
    return alias, errors


def local_links(pins, holes, drill_pos, ids):
    """Find a witness via or via pair on the same CAM islands, if available.
    Rank by geometric direct distances. These are not routed path lengths.
    """
    checks = [
        ("C83_2", "U1_19"),
        ("C83_1", "U1_21"),
        ("C84_1", "U1_19"),
        ("C84_2", "U1_20"),
        ("L17_2", "U1_21"),
        ("U1_20", "U1_21"),
        ("C85_2", "U5_1"),
        ("C85_1", "U5_9"),
        ("C52_1", "U1_75"),
        ("C52_2", "U1_74"),
        ("C55_1", "U1_73"),
        ("R61_2", "P1_2"),
    ]
    checks.extend(("U5_1", "U1_" + str(q)) for q in (11, 27, 50, 75, 100))
    ls = defaultdict(list)
    for i, ns in enumerate(holes):
        for k in ns:
            ls[k].append(i)
    details = {}

    def via(i):
        p = drill_pos[i]
        return dict(mm=mm(p), id=ids.get(p))

    for a, b in checks:
        if not all("group" in pins.get(x, {}) for x in [a, b]):
            continue
        u = pins[a]
        v = pins[b]
        s, t = u["local"], v["local"]
        key = a + " -> " + b
        d = details[key] = {"connected": u["group"] == v["group"], "same_copper_polygon": s == t}
        if not d["connected"] or s == t:
            continue

        def delta(k, p):
            return math.dist(mm(drill_pos[k]), p["mm"])

        direct = set(ls[s]) & set(ls[t])
        if direct:
            d["barrels"] = [via(min(direct, key=lambda k: delta(k, u) + delta(k, v)))]
            continue
        adjacent = defaultdict(list)
        for k in ls[s]:
            for n in holes[k]:
                adjacent[n].append(k)
        # Among the nearest neighbours on each side, find a pair with a shared island.
        pairs = []
        for l in sorted(ls[t], key=lambda k: delta(k, v))[:25]:
            for m in holes[l]:
                for k in sorted(adjacent[m], key=lambda k: delta(k, u))[:25]:
                    pairs.append(
                        (delta(k, u) + delta(l, v) + math.dist(drill_pos[k], drill_pos[l]) / UNIT, k, l, m)
                    )
        if pairs:
            _, k, l, m = min(pairs)
            d.update(barrels=[via(k), via(l)], middle_layer=LAYERS[m[0]])
    return details


def mask_openings(raw):
    """Return mask aperture polygons, unexpanded beyond actual CAM artwork."""
    apertures = {}
    active = None
    for l in raw.splitlines():
        if (
            not l
            or l.startswith(("G04 ", "%AMRoundRect"))
            or l in ("%FSLAX45Y45*%", "%MOMM*%", "M02*", "G75*")
        ):
            continue
        if m := re.fullmatch(r"%ADD(\d+)([RCO]|RoundRect),([-\dX.]+)\*%", l):
            ident, kind, param = m.groups()
            dims = [round(float(v) * UNIT) for v in param.split("X")]
            if kind == "RoundRect":
                d, x, y, i, j = dims
                apertures[ident] = (
                    Polygon([(x, y), (i, j), (-x, -y), (-i, -j)])
                    .buffer(d / 2, quad_segs=16)
                    .exterior.coords[:]
                )
            else:
                apertures[ident] = flash_shape(kind, dims[0], dims[-1])
            continue
        if m := re.fullmatch(r"G54D(\d+)\*", l):
            active = apertures[m[1]]
            continue
        if m := re.fullmatch(r"G01X(-?\d+)Y(-?\d+)D03\*", l):
            p = int(m[1]), int(m[2])
            yield p, Polygon([(p[0] + x, p[1] + y) for x, y in active])
            continue
        raise ValueError("unsupported mask command " + l)


def edge_and_mask(file, pinpos, via, vialist):
    """Flat unrotated polygon board, flash mask and standard paste apertures."""
    outline = file(".GKO").decode()
    assert "%FSLAX45Y45*%" in outline and "%MOMM*%" in outline
    chain = re.findall(r"G01X(-?\d+)Y(-?\d+)D0([12])\*", outline)
    assert len(chain) >= 4 and chain[0][2] == "2" and all(p[2] == "1" for p in chain[1:])
    assert chain[0][:2] == chain[-1][:2] and not re.search(r"G0[23]X", outline)
    board = Polygon([(int(x), int(y)) for x, y, op in chain])
    assert board.is_valid
    result = {
        "outline": [mm((int(x), int(y))) for x, y, op in chain],
        "area_mm2": round(board.area / (UNIT**2), 6),
        "mask_checks": {},
        "outside_pads": [],
    }
    for face, mask, paste in [(1, ".GTS", ".GTP"), (2, ".GBS", ".GBP")]:
        pts = {k: tuple(round(q * UNIT) for q in d["mm"]) for k, d in pinpos.items() if d["layer"] == face}
        result["outside_pads"].extend(k for k, p in pts.items() if not board.contains(Point(p)))
        mask_raw = file(mask).decode()
        assert "%FSLAX45Y45*%" in mask_raw and "%MOMM*%" in mask_raw
        apertures, windows = zip(*mask_openings(mask_raw))
        index = STRtree(windows)
        viaIDs = {pos: name for name, pos, net, d in vialist}
        bare = []
        gaps = {}
        for p, q, d in via:
            assert p == q
            loc = Point(p)
            j = index.nearest(loc)
            gap = round((windows[j].distance(loc) - d / 2) / UNIT, 5)
            name = viaIDs.get(p)
            if name and len(name) == 16:
                gaps[name] = gap
            if gap <= 0:
                bare.append((name, mm(p), mm(apertures[j])))
        missed = [k for k, p in pts.items() if not any(math.dist(a, p) <= 3 for a in apertures)]
        key = {
            k: p
            for k, p in pts.items()
            if k.split("_")[0] in ("C83", "C84", "C85", "U1", "C52", "C55", "U52", "R61")
        }
        paste_bad = []
        if key:
            masks = list(polygons(union(gerber(file(paste)), tree=True)))
            paste_bad = [k for k, p in key.items() if not any(g.covers(Point(p)) for g in masks)]
        result["mask_checks"][mask] = dict(
            pad_centres=len(pts),
            no_mask_flash=missed,
            exposed_via_drills=len(bare),
            via_gaps_mm=gaps,
            key_paste_centres=len(key),
            no_key_paste=paste_bad,
        )
        result.setdefault("uncovered_via_details", {})[mask] = bare
    return board, result


def analyse(path, source=None, strict=False):
    cam = zipfile.ZipFile(path)

    def file(suffix):
        (f,) = [p for p in cam.namelist() if p.endswith(suffix)]
        return cam.read(f)

    pth = drill(file("Drill_PTH_Through.DRL"))
    via = drill(file("Drill_PTH_Through_Via.DRL"))
    npth = drill(file("Drill_NPTH_Through.DRL"))
    assert set(via) <= set(pth) and len({(a, b) for a, b, r in pth}) == len(pth)
    drilled = [((a[0] + b[0]) // 2, (a[1] + b[1]) // 2) for a, b, r in pth]
    voids = [q for a, b, d in npth for q in sweep([a, b], d / 2)]
    data = json.loads(file("FlyingProbeTesting.json"))
    assert data["lengthUnit"] == "mil" and data["pins"]["fields"][1:7] == [
        "PIN_NAME",
        "PIN_X",
        "PIN_Y",
        "LAYER",
        "PIN_TYPE",
        "NET_NAME",
    ]
    samples = defaultdict(list)
    pinpos = {}
    aliases = {}
    for no, pin, x, y, face, kind, net, *rest in data["pins"]["rows"]:
        assert face in ("T", "B") and net
        layer = 1 if face == "T" else 2
        pt = mil(x, y)
        key = (layer, pt, net)
        if key in aliases and (pin.startswith("PAD") or aliases[key] == pin):
            continue
        aliases[key] = pin
        pn = pin if pin not in pinpos else pin + "#" + str(no)
        pinpos[pn] = {"net": net, "layer": layer, "mm": mm(pt)}
        samples[layer].append((pn, pt, net, "pad"))
    source_missing = []
    record_count = collections.Counter()
    vialist = []
    errors = []
    rename = {}
    if source:
        rows = readsource(source)
        rename, errors = compare_source(rows, pinpos, data)
        for pin, d in pinpos.items():
            d["source_net"] = rename.get(d["net"], d["net"])
        for k, l in samples.items():
            samples[k] = [(n, p, rename.get(net, net), kind) for n, p, net, kind in l]
        for ident, (t, b) in rows.items():
            net = b.get("netName")
            if t == "VIA" and net:
                pos = mil(b["centerX"], b["centerY"])
                vialist.append((ident, pos, net, round(b["holeDiameter"] * MIL)))
                samples[1].append((ident, pos, net, "via"))
                record_count["via"] += 1
            elif t == "LINE" and b["layerId"] in LAYERS and net:
                a = mil(b["startX"], b["startY"])
                c = mil(b["endX"], b["endY"])
                for f in (0, 0.5, 1):
                    point = tuple(round(a[j] * (1 - f) + c[j] * f) for j in range(2))
                    samples[b["layerId"]].append((ident + "@" + str(f), point, net, "line"))
                record_count["line"] += 1
        va = {(a, d) for a, b, d in via}
        for ident, pos, net, d in vialist:
            if (pos, d) not in va and not any(math.dist(x, pos) <= 3 and abs(d - h) <= 1 for x, h in va):
                source_missing.append(ident)
    board, mechanical = edge_and_mask(file, pinpos, via, vialist)
    g = Graph()
    hole_nodes = [[] for _ in drilled]
    labelled = []
    absent = []
    summary = {}
    for layer, suffix in LAYERS.items():
        cu = gerber(file("." + suffix))
        islands = list(polygons(union(cu, negatives=voids, tree=True, strict=strict)))
        for i, p in enumerate(islands):
            if p.is_valid:
                continue
            v = make_valid(p)
            if not isinstance(v, Polygon) or abs(v.area - p.area) > 1:
                islands = list(polygons(union(cu, negatives=voids, tree=True, strict=True)))
                break
            islands[i] = v
        assert all(p.is_valid for p in islands)
        tree = STRtree(islands)
        # PTH annular flashes include their centers in this exporter.
        # Contract each barrel after checking its copper in each layer.
        probes = drilled + [p for n, p, t, k in samples[layer]]
        input_pts = points(probes)
        prepare(islands)
        a, b = tree.query(input_pts)
        ok = covers(tree.geometries.take(b), input_pts.take(a))
        hits = defaultdict(list)
        for i, j in zip(a[ok], b[ok]):
            hits[int(i)].append((layer, int(j)))
        for i, p in enumerate(drilled):
            for node in hits[i]:
                if hole_nodes[i]:
                    g.join(hole_nodes[i][0], node)
                hole_nodes[i].append(node)
        for i, (name, p, net, kind) in enumerate(samples[layer], len(drilled)):
            hit = hits[i]
            if not hit:
                absent.append([layer, name, mm(p), net, kind])
                continue
            labelled.append((hit[0], net, name, kind))
            if kind == "pad":
                pinpos[name]["local"] = hit[0]
        summary[suffix] = dict(
            islands=len(islands),
            drill_centres=sum(bool(hits[i]) for i in range(len(drilled))),
            copper_edge_gap_mm=round(min(board.boundary.distance(p) for p in islands) / UNIT, 5),
            exterior_count=sum(not board.covers(p) for p in islands),
            samples=len(samples[layer]),
            shapes=len(cu),
        )
        print(suffix, summary[suffix], flush=True)
    groups = defaultdict(lambda: defaultdict(list))
    named = defaultdict(lambda: defaultdict(list))
    for node, net, label, kind in labelled:
        group = str(g.root(node))
        groups[group][net].append(label)
        named[net][group].append(label)
        if kind == "pad":
            pinpos[label]["group"] = group
    shorts = {k: {n: l[:9] for n, l in nets.items()} for k, nets in groups.items() if len(nets) > 1}
    opens = {k: {g: l[:9] for g, l in gs.items()} for k, gs in named.items() if len(gs) > 1}
    holes = [(mm(drilled[i]), len(ns)) for i, ns in enumerate(hole_nodes) if len(ns) != len(LAYERS)]
    via_counts_mismatch = bool(source and len(vialist) != len(via))
    links = local_links(pinpos, hole_nodes, drilled, {pos: name for name, pos, net, d in vialist})
    result = dict(
        sha256=digest(path),
        source_sha256=digest(source) if source else None,
        layers=summary,
        source_conflicts=errors,
        cam_net_aliases={k: v for k, v in rename.items() if k != v},
        local_links=links,
        outline_and_mask=mechanical,
        pth=len(pth),
        via=len(via),
        npth=len(npth),
        nets=len(named),
        pins=len(pinpos),
        source_samples=record_count,
        missing_source_drills=source_missing,
        via_counts_mismatch=via_counts_mismatch,
        bad_annulus_centres=holes,
        missing_copper=absent,
        opens=opens,
        shorts=shorts,
        pad_results=pinpos,
    )
    result["ok"] = not any(
        (
            errors,
            source_missing,
            via_counts_mismatch,
            holes,
            absent,
            opens,
            shorts,
            mechanical["outside_pads"],
            any(r["exterior_count"] for r in summary.values()),
            any(r["no_mask_flash"] or r["no_key_paste"] for r in mechanical["mask_checks"].values()),
        )
    )
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("gerber")
    a.add_argument("--source")
    a.add_argument("--out")
    a.add_argument(
        "--strict", action="store_true", help="Force strict polygon simplification on every layer (slower)"
    )
    args = a.parse_args()
    res = analyse(args.gerber, args.source, args.strict)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
    print(
        {
            k: res[k]
            for k in ["ok", "nets", "pins", "via", "npth", "pth", "source_samples", "via_counts_mismatch"]
        }
    )
    print({k: v for k, v in res["outline_and_mask"].items() if k != "uncovered_via_details"})
    for k in [
        "shorts",
        "opens",
        "missing_copper",
        "missing_source_drills",
        "bad_annulus_centres",
        "source_conflicts",
    ]:
        print(k, len(res[k]), str(res[k])[:1000])
    raise SystemExit(0 if res["ok"] else 1)
