"""Independent GEOS union of CAM primitives and physical PTH connectivity."""

import sys, zipfile, pathlib, json, re, math, collections
from collections import defaultdict
import shapely as sh
from shapely import Point, LineString, Polygon, STRtree
import networkx as nx
import check_cam as c


def primitives(raw):
    s = raw.decode()
    assert "%FSLAX45Y45*%" in s and "%MOMM*%" in s and s.strip().endswith("M02*")
    ap = {}
    active = None
    region = None
    prev = None
    for l in s.splitlines():
        if not l or l.startswith("G04 ") or l in ("%FSLAX45Y45*%", "%MOMM*%", "M02*", "G75*"):
            continue
        if l.startswith("%ADD"):
            k, shape, w, h = re.fullmatch(r"%ADD(\d+)([RCO]),([\d.]+)(?:X([\d.]+))?\*%", l).groups()
            ap[k] = (shape, float(w), float(h or w))
            continue
        if l.startswith("G54D"):
            active = ap[l[4:-1]]
            continue
        if l == "G36*":
            assert region is None
            region = []
            continue
        if l == "G37*":
            assert region
            yield Polygon(region).buffer(0)
            region = None
            continue
        g, x, y, i, j, op = re.fullmatch(
            r"G0([123])X(-?\d+)Y(-?\d+)(?:I(-?\d+)J(-?\d+))?D0([123])\*", l
        ).groups()
        x = int(x) / 1e5
        y = int(y) / 1e5
        p = x, y
        if op == "3":
            kind, w, h = active
            if kind == "R":
                yield sh.box(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            elif w == h:
                yield Point(p).buffer(w / 2, quad_segs=26)
            else:
                dx = max(w - h, 0) / 2
                dy = max(h - w, 0) / 2
                yield LineString([(x - dx, y - dy), (x + dx, y + dy)]).buffer(min(w, h) / 2, quad_segs=26)
        elif op == "2":
            if region is not None:
                assert not region
                region.append(p)
        else:
            path = []
            if g != "1":
                i = int(i) / 1e5
                j = int(j) / 1e5
                ox = prev[0] + i
                oy = prev[1] + j
                r = math.hypot(i, j)
                t = math.atan2(-j, -i)
                delta = math.atan2(y - oy, x - ox) - t
                if g == "3" and delta <= 0:
                    delta += math.tau
                if g == "2" and delta >= 0:
                    delta -= math.tau
                steps = max(
                    2, math.ceil(abs(delta) / max(0.005, min(0.08, math.sqrt(0.001 / max(0.01, r)))))
                )
                path = [
                    (ox + r * math.cos(t + delta * k / steps), oy + r * math.sin(t + delta * k / steps))
                    for k in range(1, steps)
                ]
            path.append(p)
            if region is not None:
                region.extend(path)
            else:
                assert active[0] == "C"
                yield LineString([prev] + path).buffer(active[1] / 2, quad_segs=26)
        prev = p


def detail(zipname, source, out, camfile):
    cam = json.loads(pathlib.Path(camfile).read_text(encoding="utf8"))
    assert c.digest(zipname) == cam["sha256"] and c.digest(source) == cam["source_sha256"]
    rows = c.readsource(source)
    via = {
        c.mm(c.mil(b["centerX"], b["centerY"])): (
            uid,
            b["netName"],
            b["holeDiameter"] * 0.0254,
            b["viaDiameter"] * 0.0254,
        )
        for uid, (t, b) in rows.items()
        if t == "VIA"
    }
    z = zipfile.ZipFile(zipname)

    def file(suffix):
        (f,) = [p for p in z.namelist() if p.endswith(suffix)]
        return z.read(f)

    plated = c.drill(file("Drill_PTH_Through.DRL"))
    npth = c.drill(file("Drill_NPTH_Through.DRL"))
    holes = sh.union_all([Point(c.mm(a)).buffer(d / 2e5) for a, b, d in npth if a == b])
    assert all(a == b for a, b, d in npth)
    barrels = [tuple(round((x + y) / 2e5, 5) for x, y in zip(a, b)) for a, b, d in plated]
    p = cam["pad_results"]
    g = nx.Graph()
    board = Polygon(cam["outline_and_mask"]["outline"])
    padnodes = {}
    ident = {}
    anchors = {}
    near = {}
    via_nodes = {}
    adj = {}
    newgap = {}

    def labels(node):
        return sorted(set(anchors[i] for i in nx.node_connected_component(g, node) if i in anchors))

    for layer, suffix in c.LAYERS.items():
        cu = sh.union_all(list(primitives(file("." + suffix))), grid_size=0.000001).difference(holes)
        assert cu.is_valid
        islands = sh.get_parts(cu)
        d = sh.distance(board.boundary, islands)
        ix = int(d.argmin())
        closest = sh.shortest_line(islands[ix], board.boundary)
        near[suffix] = dict(node=(suffix, ix), gap=float(d[ix]), xy=list(closest.coords))
        tree = STRtree(islands)
        sh.prepare(islands)
        probes = {("pth", n): xy for n, xy in enumerate(barrels)}
        probes.update({("pad", k): b["mm"] for k, b in p.items() if b["layer"] == layer})
        for tag, xy in probes.items():
            point = Point(xy)
            (i,) = [k for k in tree.query(point) if islands[k].covers(point)]
            node = (suffix, int(i))
            g.add_edge(tag, node)
            if tag[0] == "pth":
                if xy in via:
                    uid, net, diam, width = via[xy]
                    ident[tag] = uid
                    via_nodes[uid] = tag
                    anchors[tag] = net
                    if len(uid) == 16:
                        P = Point(xy)
                        vals = tree.query(P.buffer(0.9))
                        nj = min(
                            (int(j) for j in vals if j != i),
                            key=lambda k: float(islands[k].distance(P)),
                            default=None,
                        )
                        newgap.setdefault(
                            uid, {"xy": xy, "net": net, "drill": diam, "land": width, "other_islands": {}}
                        )
                        if nj is not None:
                            newgap[uid]["other_islands"][suffix] = {
                                "node": (suffix, nj),
                                "land_gap": islands[nj].distance(P) - width / 2,
                            }
            else:
                anchors[tag] = p[tag[1]]["source_net"]
                padnodes[tag[1]] = node
        print(suffix, len(islands), near[suffix], flush=True)
    netgroups = defaultdict(set)
    for i, nodes in enumerate(nx.connected_components(g)):
        names = {anchors[k] for k in nodes if k in anchors}
        assert len(names) <= 1, ("short", names)
        for name in names:
            netgroups[name].add(i)
    assert all(len(v) == 1 for v in netgroups.values()), (
        "open",
        {k: v for k, v in netgroups.items() if len(v) > 1},
    )
    for suffix, b in near.items():
        b["net"] = labels(b["node"])
    for hole in newgap.values():
        for suffix, b in hole["other_islands"].items():
            b["net"] = labels(b["node"])
    for u, v in [
        ("C83_2", "U1_19"),
        ("C84_1", "U1_19"),
        ("C85_1", "U1_99"),
        ("C85_2", "U1_100"),
        ("C83_1", "U1_21"),
        ("C84_2", "U1_20"),
        ("C52_1", "U1_75"),
        ("C52_2", "U1_74"),
        ("U1_19", "U5_9"),
        ("U1_6", "L15_2"),
        ("U1_48", "C54_2"),
        ("U1_73", "C55_1"),
    ]:
        if u not in p or v not in p or p[u]["source_net"] != p[v]["source_net"]:
            continue
        su = padnodes[u]
        sv = padnodes[v]
        use = {
            "C83_2": "ee4b568da5d0d25e",
            "C84_1": "ee4b568da5d0d25e",
            "C85_1": "41b04d0c05456255",
            "C85_2": "e10444",
            "C83_1": "e7095",
            "C84_2": "e7104",
            "C52_1": "e10549",
        }.get(u)

        def cost(a, b, extra):
            pt = a if a[0] == "pth" else b
            if pt[0] != "pth":
                return 100000
            return 1 + math.dist(barrels[pt[1]], p[v]["mm"])

        if use:
            through = via_nodes[use]
            assert g.has_edge(su, through)
            path = [su] + nx.shortest_path(g, through, sv, weight=cost)
        else:
            path = nx.shortest_path(g, su, sv, weight=cost)
        adj[f"{u}→{v}"] = [
            (ident.get(node), barrels[node[1]]) if node[0] == "pth" else node for node in path
        ]
    ink = sh.union_all(list(primitives(file(".GBO"))))
    windows = c.mask_openings(file(".GBS").decode())
    mask = []
    from shapely.affinity import scale

    for p0, op in windows:
        window = scale(op, xfact=0.00001, yfact=0.00001, origin=(0, 0))
        mask.append(
            {"mm": c.mm(p0), "ink_gap": ink.distance(window), "overlap_mm2": ink.intersection(window).area}
        )
    info = dict(
        sha256=cam["sha256"],
        source=cam["source_sha256"],
        nets=len(netgroups),
        pins=len(p),
        edge=near,
        drills=newgap,
        paths=adj,
        bottom_masks=mask,
    )
    pathlib.Path(out).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    print("nets", len(netgroups), "pins", len(p), "min ink gap", min(w["ink_gap"] for w in mask))
    print("edge", near)
    print("paths", adj)


if __name__ == "__main__":
    detail(*sys.argv[1:])
