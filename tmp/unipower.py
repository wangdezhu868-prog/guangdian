"""Two in-memory wiring fixes for the H750 UniBoard V0.1.1alpha source only.

Apply before refilling copper and checking the project in EasyEDA Pro.  This
module never opens or writes an EDA project.  Keep USB2 externally powered:
the USB2 receptacle cannot power this board and there is no added VBUS sense.
"""

import json
from copy import deepcopy


_USB = "+5V_USB"
_ISLAND = "USB2_VBUS_ISLAND"
_EN = "$2N1085"


def _require(ok, detail):
    if not ok:
        raise ValueError("UniBoard source mismatch: " + detail)


def _only(rows, kind, key):
    hits = [r for r in rows if r[0] == kind and r[1] == key]
    _require(len(hits) == 1, f"{kind} {key!r}")
    return hits[0]


def _edit(sch, pwr, pcb):
    # The numeric IDs refer to this specific board layout. Never silently
    # reroute a board whose QFN, ports or return via have moved.
    for ref, ident, placement in (
        ("U4", "e160", [1, 887.3679, 528.5665, 180]),
        ("USB2", "e180", [1, 1535.4331, 2952.7559, 180]),
        ("USB1", "e179", [1, 1968.5039, 2952.7559, 180]),
    ):
        _require(_only(pcb, "COMPONENT", ident)[3:7] == placement, ref)
        _require(any(r[0] == "ATTR" and r[3] == ident and
                     r[7:9] == ["Designator", ref] for r in pcb), ref)

    def pad(part, pin, net):
        hits = [r for r in pcb if r[:3] == ["PAD_NET", part, pin]]
        _require(len(hits) == 1 and hits[0][3] == net, part + "." + pin)
        return hits[0]

    # SY8368QNC AN_SY8368 rev. 0.9B pp. 2-4: ILMT low selects the 8 A
    # low-side current limit. Only EN may retain the R2 pull-up to +12V.
    en = _only(pwr, "WIRE", "e1085")
    ret = _only(pwr, "WIRE", "e1083")
    ground = _only(pwr, "ATTR", "e1087")[4]
    _require(ground in ("AGND", "GND"), "U4 ground")
    _require(_only(pwr, "COMPONENT", "e267")[3:7] == [625, 1400, 0, 0], "U4 symbol")
    _require(en[2] == [[565, 1420, 575, 1420], [565, 1480, 565, 1420],
                       [610, 1480, 565, 1480], [565, 1480, 540, 1480],
                       [540, 1400, 540, 1480], [575, 1400, 540, 1400]], "EN/ILMT")
    trunk = [500, 1440, 500, 1380]
    _require(ret[2].count(trunk) == 1, "U4 return wire")
    pad("e113", "2", _EN)
    pad("e160", "1", _EN)
    ilmt = pad("e160", "3", _EN)
    _require(ilmt[4] == "e17" and all(r[3] == ground for r in pcb
             if r[:3] == ["PAD_NET", "e160", "9"]), "U4 footprint")
    via = _only(pcb, "VIA", "e17399")
    _require(via[3:7] == [ground, "", 889.3109, 514.7892], "exposed pad via")
    tracks = {r[1]: r for r in pcb if r[0] == "LINE"}
    old = {"e271", "e272", "e273", "e274", "e275"}
    _require({k for k, r in tracks.items() if r[3] == _EN} ==
             old | {"e337", "e338", "e339", "e340"}, "EN route")
    _require(tracks["e273"][4:7] == [1, 896.2309, 477.3795] and
             tracks["e337"][4:7] == [1, 931.6609, 477.3795], "ILMT and EN pads")

    # USB2 uses two schematic power symbols and two short wires. Their
    # visible net names, hidden aliases and PCB pad nets must all agree.
    usb_attrs = []
    for ident, owner, prop in (
        ("e18726", "e18723", "Global Net Name"), ("e18729", "e18723", "Name"),
        ("e18736", "e18733", "Global Net Name"), ("e18739", "e18733", "Name"),
        ("e19268", "e19221", "NET"), ("e19267", "e19222", "NET"),
    ):
        attr = _only(sch, "ATTR", ident)
        _require(attr[2:5] == [owner, prop, _USB], "USB2 symbol " + ident)
        usb_attrs.append(attr)
    ports = ("A4B9", "B4A9")
    usb_pads = [pad("e180", pin, _USB) for pin in ports]
    for pin in ports:
        pad("e179", pin, _USB)
    top = {"e2361", "e2364", "e2367", "e2368", "e2369"}
    inner = {"e2386", "e2394", "e2395", "e2396", "e2397"}
    usb_vias = {"e2345", "e2346"}
    _require({k for k, r in tracks.items() if r[3] == _USB and
              min(r[5], r[7]) < 1874} == top | inner, "USB2 copper")
    _require(all(tracks[k][4] == 1 for k in top) and
             all(tracks[k][4] == 18 for k in inner), "USB2 layers")
    _require({r[1] for r in pcb if r[0] == "VIA" and r[3] == _USB
              and r[5] < 1874} == usb_vias, "USB2 vias")
    net = _only(pcb, "NET", _USB)
    selector = _only(pcb, "RULE_SELECTOR", ["NET", _USB])
    _require(not any(r[0] == "NET" and r[1] == _ISLAND for r in pcb), "duplicate USB2 island")

    # Apply only after all preflight checks. Use the existing EN wire ID to
    # preserve its generated $2N1085 name. Reuse two old trace IDs for ILMT.
    del en[2][3:]
    i = ret[2].index(trunk)
    ret[2][i:i+1] = [[500, 1440, 500, 1400], [500, 1400, 500, 1380],
                     [500, 1400, 575, 1400]]
    ilmt[3] = ground
    bend = [896.2309, 507.8692]
    tracks["e273"][3:10] = [ground, 1, 896.2309, 477.3795, *bend, 5]
    tracks["e274"][3:10] = [ground, 1, *bend, *via[5:7], 5]

    # USB2's existing top-layer U connects its two VBUS pads locally.
    # Delete both pad vias and the redundant inner path as well as the
    # inter-port bridge. USB1 and the Q5/Q6 supply path remain unchanged.
    for attr in usb_attrs:
        attr[4] = _ISLAND
    for r in usb_pads + [tracks[k] for k in top]:
        r[3] = _ISLAND
    fresh = deepcopy(net)
    fresh[1] = _ISLAND
    pcb.insert(pcb.index(net) + 1, fresh)
    rule = deepcopy(selector)
    rule[1][1] = _ISLAND
    pcb.insert(pcb.index(selector) + 1, rule)

    removed = {"e271", "e272", "e275"} | inner | usb_vias
    touched = old | inner | usb_vias | top | {"e160e17", "e180e7", "e180e9"}
    drops = {r[1] for r in pcb if r[0] == "CONNECT" and touched.intersection(r[2])}
    pcb[:] = [r for r in pcb if not (
        (r[0] in ("LINE", "VIA") and r[1] in removed) or
        (r[0] in ("TEARDROP", "CONNECT") and r[1] in drops))]


def fix(sch, pwr, pcb):
    """Edit the MCU schematic, power schematic and PCB lists in place.

    Accept either lists of decoded records or lists of JSON lines. The
    caller is responsible for a full copper refill and final ERC/DRC.
    """
    originals = (sch, pwr, pcb)
    packed = [isinstance(rows[0], str) for rows in originals]
    docs = [[json.loads(r) for r in rows] if raw else rows
            for rows, raw in zip(originals, packed)]
    _edit(*docs)
    for doc, original, raw in zip(docs, originals, packed):
        if raw:
            original[:] = [json.dumps(r, ensure_ascii=False, separators=(",", ":"))
                           for r in doc]
