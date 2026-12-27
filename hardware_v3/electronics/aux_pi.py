"""Optional non-lidar stack, cut from 1.5 mm sheet. Coordinates in mm."""
from pathlib import Path
from itertools import product
import cadquery as cq
import json
from make_parts import dc, DECK, hole, OUT, box


def main():
    OUT.mkdir(exist_ok=True)
    h=float(dc.get('deck_thickness_mm',1.5))
    z=DECK+8.
    # Cut profile centered on (0, -6). Use the face as DXF input, not a 3D projection.
    blank=box(0,0,0,88,61,h).edges('|Z').fillet(3)
    void=box(0,0,-1,45,34,h+2).edges('|Z').fillet(4)
    p=blank.cut(void)
    for i,j in product((-1,1),repeat=2):
        p=p.cut(hole(i*38,j*24,3.5)).cut(hole(i*29,j*24.5,2.8))
    assert len(p.solids().vals())==1 and p.val().isValid()
    profile=p.faces('<Z').val()
    assert len(profile.Wires())==10
    cq.exporters.export(cq.Workplane("XY").newObject(profile.Wires()),str(OUT/"aux_pi_cut_mm.dxf"))
    placed=p.translate((0,-6,z))
    cq.exporters.export(placed,str(OUT/"aux_pi_placed.step"))
    m=dict(place_mm=[0,-6,z],deck_drill_diameter_mm=3.5,
        extra_deck_holes_xy=list(product((-38,38),(-30,18))),
        pi_holes_xy=list(product((-29,29),(-30.5,18.5))),
        pi_bore_mm=2.8,sheet_mm=h,mass_g=round(placed.val().Volume()*1.85/1000,2))
    (OUT/"aux_pi.json").write_text(json.dumps(m,indent=2),encoding="utf8")
    print(m)

if __name__=="__main__":
    main()
