"""Compare the three local EasyEDA Pro exports. Never changes a design or CAM file."""

from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json, re, zipfile, argparse
import check_cam
import cam_trace

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "tmp/pcb-audit"
ORDER = ROOT / "output/H750-DM/裸板打样"
WARN = set(
    "U3 D3 U11 ESP32_EN ESP32_BOOT0 RST USER P2 ESP32_User0 ESP32_User1 U52 J1 D12 R60 U4 SW1 R61 D1".split()
)


def read(file):
    """3.2.149 native backup, collapsed document records."""
    docs = {}
    with zipfile.ZipFile(file) as archive:
        (key,) = [k for k in archive.namelist() if k.endswith(".epru")]
        for line in archive.read(key).decode().split("|\n"):
            if not line:
                continue
            h, body = line.split("||", 1)
            h = json.loads(h)
            item = json.loads(body) if body else None
            if h["type"] == "DOCHEAD":
                doc = docs.setdefault((item["docType"], item["uuid"]), {})
            elif item is not None:
                doc[h["id"]] = (h["type"], item)
            else:
                doc.pop(h["id"], None)
    return docs


def pcb(docs):
    (board,) = [d for (t, _), d in docs.items() if t == "PCB"]
    return board


def attrs(records):
    out = defaultdict(dict)
    for kind, a in records.values():
        if kind == "ATTR":
            out[a["parentId"]][a["key"]] = a["value"]
    return {v["Designator"]: (k, v) for k, v in out.items() if v.get("Designator")}


def meta(records):
    (m,) = [x for t, x in records.values() if t == "META"]
    return m


def bom(db, path):
    brd = pcb(db)
    parts = attrs(brd)
    schem = [(n, v) for (t, _), d in db.items() if t == "SCH_PAGE" for n, (k, v) in attrs(d).items()]
    assert len(schem) == len(parts) == 159 and set(dict(schem)) == set(parts)
    assert WARN <= set(parts)
    s = dict(schem)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        table = csv.writer(fh)
        table.writerow(
            [
                "位号",
                "面",
                "中心X_mm",
                "中心Y_mm",
                "工程角度_度",
                "实例值或库标称",
                "库制造商型号",
                "库LCSC",
                "PCB实际封装",
                "人工检查项",
                "商城资料",
            ]
        )
        for name in sorted(parts, key=lambda n: re.sub(r"\d+", lambda x: x.group().zfill(4), n)):
            cid, a = parts[name]
            assert a["Device"] == s[name]["Device"], name
            lib = meta(db["DEVICE", a["Device"]])["attributes"]
            assert lib["Footprint"] == a["Footprint"], name
            fp = meta(db["FOOTPRINT", a["Footprint"]])["title"]
            part = lib.get("Supplier Part", "")
            value = s[name].get("Value") or lib.get("Value") or ""
            pos = brd[cid][1]
            notes = []
            if name in WARN:
                notes.append("ERC 供应商属性警告。对实物封装、方向与料号")
            if name == "C1":
                notes.append("实例为 N/A 且采购号留空。暂不贴，库号仅供追溯")
            if name == "D7":
                notes.append("实例无独立采购号，按库记录核双二极管方向")
            if name == "U12":
                notes.append("备份电池，核对装配方式和极性")
            if name == "C85":
                notes.append("3.3 V 偏置下有效电容待核")
            if name == "R61":
                notes.append("GND 地桥，额定 1 A，核负载")
            if name == "R60":
                notes.append("仅总线端点装 120 Ω")
            if name in ("C83", "C84", "C85"):
                notes.append("底面元件")
            assert not s[name].get("Supplier Part") or s[name]["Supplier Part"] == part
            table.writerow(
                [
                    name,
                    "顶" if pos["layerId"] == 1 else "底",
                    round(pos["x"] * 0.0254, 5),
                    round(pos["y"] * 0.0254, 5),
                    pos["angle"],
                    value,
                    lib.get("Manufacturer Part", ""),
                    part,
                    fp,
                    "。".join(notes),
                    (
                        "https://www.lcsc.com/product-detail/" + part + ".html"
                        if re.fullmatch("C[0-9]+", part)
                        else ""
                    ),
                ]
            )


def source_diff(before, after):
    sch = lambda db: {k: v for k, v in db.items() if k[0] in {"SCH", "SCH_PAGE"}}
    assert sch(before) == sch(after) and len(sch(after)) == 3
    old, new = pcb(before), pcb(after)
    a, b = attrs(old), attrs(new)
    assert a == b and len(a) == 159
    assert sum(t == "POURED" for t, x in new.values()) == 20
    ignored = {"ELE_PLACEHOLDER", "ACTIVE_LAYER", "POURED"}
    edits = {k: (t, x) for k, (t, x) in new.items() if t not in ignored and old.get(k) != (t, x)}
    removed = {k for k, (t, x) in old.items() if k not in new and t not in ignored}
    assert removed == {"e355", "e373", "e471"} and all(old[k][0] == "IMAGE" for k in removed)
    assert Counter(t for t, x in edits.values()) == dict(
        COMPONENT=2, LINE=13, VIA=3, ATTR=6, STRING=1, POUR=14
    )
    moved = {a[name][0] for name in ("C84", "C85")}
    assert moved == {k for k, (t, x) in edits.items() if t == "COMPONENT"}
    assert {k for k, (t, x) in edits.items() if t == "LINE" and k in old} == {"e934", "e935", "e10319"}
    for k, (t, x) in edits.items():
        if t == "ATTR":
            assert x["parentId"] in moved
        if t == "POUR":
            assert dict(old[k][1], path=x["path"]) == x
        if t == "VIA":
            assert k not in old and x["netName"] in ("GND", "+3.3V")
        if t == "LINE" and k != "e10319":
            assert x["netName"] in ("GND", "+3.3V", "VDDA_3V3")
    assert dict(old["e10319"][1], width=51.1811) == new["e10319"][1]
    for n in ("C83", "C84", "C85"):
        assert new[b[n][0]][1]["layerId"] == 2
    return {
        "removed_images": sorted(removed),
        "edits": {
            k: [t, x if k not in old else {j: v for j, v in x.items() if v != old[k][1].get(j)}]
            for k, (t, x) in edits.items()
        },
    }


def relation(p, common):
    groups = defaultdict(list)
    for k in common:
        groups[p[k]["group"]].append(k)
    return {k: frozenset(members) for members in groups.values() for k in members}


def compare(teacher, routed):
    assert teacher["ok"] and routed["ok"]
    t, u = teacher["pad_results"], routed["pad_results"]
    same = t.keys() & u.keys()
    assert len(same) == 683 and not any(
        (t[i]["layer"], t[i]["mm"]) != (u[i]["layer"], u[i]["mm"]) for i in same
    )
    assert teacher["outline_and_mask"]["outline"] == routed["outline_and_mask"]["outline"]
    vdd = ["U1_" + str(n) for n in (11, 27, 50, 75, 100)]
    expected = {i: "+3.3V" for i in vdd}
    expected.update({i: "VDDA_3V3" for i in ("U1_20", "U1_21", "L17_2")})
    expected.update({"USB2_A4B9": "USB2_VBUS_ISLAND", "USB2_B4A9": "USB2_VBUS_ISLAND", "U4_3": "AGND"})
    expected.update({"U13_" + str(i): "NC:U13_" + str(i) for i in range(1, 40, 2)})
    changed = {i: u[i]["source_net"] for i in sorted(same) if t[i]["source_net"] != u[i]["source_net"]}
    assert changed == expected, changed
    # Independent of Gerber alias spelling, check each pair of shared pads.
    expected_groups = defaultdict(set)
    for i in same:
        expected_groups[expected.get(i, t[i]["source_net"])].add(i)
    actual = relation(u, same)
    assert all(actual[i] == group for group in expected_groups.values() for i in group)
    must = {
        "+3.3V": "U5_1 U5_2 U5_3 C48_1 C50_1 C51_1 C52_1 C53_1 C85_2 L17_1 U52_3 U52_5 C81_1 C82_1",
        "GND": "U5_9 U1_10 U1_19 U1_26 U1_49 U1_74 U1_99 C48_2 C50_2 C51_2 C52_2 C53_2 C83_2 C84_1 C85_1 R61_1 U52_2 U52_8 C81_2 C82_2 J1_1 J1_5 J1_6 D12_3",
        "VDDA_3V3": "C83_1 C84_2 L17_2 U1_20 U1_21",
        "AGND": "R61_2 P1_2 U4_3 U4_9",
        "CANH": "J1_3 D12_1 R60_2 U52_7",
        "CANL": "J1_2 D12_2 R60_1 U52_6",
        "PB8": "U1_95 U52_4 U51_18",
        "PB9": "U1_96 U52_1 U51_20",
        "NC:J1_4": "J1_4",
        "+12V_IN": "P1_1 SW1_1",
        "USB2_VBUS_ISLAND": "USB2_A4B9 USB2_B4A9",
    }
    for net, names in must.items():
        pins = set(names.split())
        found = {i for i, v in u.items() if v["source_net"] == net}
        assert pins <= found and len({u[i]["group"] for i in found}) == 1, net
        if net not in {"+3.3V", "GND", "AGND"}:
            assert pins == found, (net, found)
    exposure = {}
    for layer, items in routed["outline_and_mask"]["uncovered_via_details"].items():
        old = {tuple(p) for _, p, _ in teacher["outline_and_mask"]["uncovered_via_details"][layer]}
        new = {tuple(p) for _, p, _ in items}
        assert not new - old
        exposure[layer] = dict(teacher=len(old), board=len(new), new=len(new - old))
    assert min(v["copper_edge_gap_mm"] for v in routed["layers"].values()) >= 0.30
    return dict(
        shared_pads=len(same), moved=[], expected_net_changes=changed, mask_drill_intersections=exposure
    )


def load(path):
    return json.loads(path.read_text("utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=AUDIT, help="Local directory for results")
    parser.add_argument(
        "--reuse", action="store_true", help="Use existing geometry reports only if hashes match"
    )
    args = parser.parse_args()
    assert __debug__
    args.evidence.mkdir(exist_ok=True, parents=True)
    (teacher,) = AUDIT.glob("H750-Teacher_backup/teacher-reference*.epro2")
    (before,) = AUDIT.glob("H750-Source_backup/before-routing*.epro2")
    (archive,) = ORDER.glob("H750-DM_backup/H750-DM-Board*.epro2")
    gerber = ORDER / "H750-DM-Gerber.zip"
    oldzip = AUDIT / "teacher-comparison-only.zip"

    def getcam(cam, src, filename):
        destination = args.evidence / filename
        if not args.reuse:
            result = check_cam.analyse(cam, src, strict=True)
            destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
        result = load(destination)
        assert (
            result["ok"]
            and result["sha256"] == check_cam.digest(cam)
            and result["source_sha256"] == check_cam.digest(src)
        )
        return result

    old = getcam(oldzip, teacher, "cam_teacher.json")
    final = getcam(gerber, archive, "cam_board.json")
    trace = args.evidence / "trace_board.json"
    if not args.reuse:
        cam_trace.detail(gerber, archive, trace, args.evidence / "cam_board.json")
    tr = load(trace)
    assert (tr["sha256"], tr["source"], tr["nets"], tr["pins"]) == (
        final["sha256"],
        final["source_sha256"],
        final["nets"],
        final["pins"],
    )
    assert len(tr["edge"]) == 6 and min(l["gap"] for l in tr["edge"].values()) >= 0.30
    assert all(d["overlap_mm2"] == 0 for d in tr["bottom_masks"])
    assert len(tr["drills"]) == 3 and len(tr["paths"]) == 12
    d0, d1, d2 = map(read, (teacher, before, archive))
    changes = source_diff(d1, d2)
    diff = compare(old, final)
    orig = set(attrs(pcb(d0)))
    now = set(attrs(pcb(d2)))
    diff["removed_parts"] = sorted(orig - now)
    diff["added_parts"] = sorted(now - orig)
    assert orig - now >= set("U7 U8 L16 L18 L19 L20 L21 CN2 CN3 CN4 CN5 L22".split())
    assert now - orig == set("U52 D12 R60 R61 J1 C81 C82 C83 C84 C85".split())
    bom(d2, args.evidence / "BOM核对.csv")
    summary = {
        k: final[k]
        for k in (
            "ok",
            "sha256",
            "source_sha256",
            "nets",
            "pins",
            "via",
            "npth",
            "pth",
            "layers",
            "source_samples",
            "opens",
            "shorts",
            "source_conflicts",
            "missing_copper",
            "missing_source_drills",
            "bad_annulus_centres",
            "local_links",
        )
    }
    summary.update(
        teacher={
            k: old[k]
            for k in ("sha256", "source_sha256", "nets", "pins", "via", "opens", "shorts", "layers")
        },
        repair_source_sha256=check_cam.digest(before),
        teacher_delta=diff,
        repair_delta=changes,
        paths=tr["paths"],
        drills=tr["drills"],
    )
    (args.evidence / "audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print("PASS", summary["sha256"], diff["shared_pads"], "shared pads and", len(now), "BOM records")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable validation.")
    main()
