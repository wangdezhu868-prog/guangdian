"""CAD envelopes and plates for M294. Dimensions in mm, +X forward, +Y left."""
from pathlib import Path
from itertools import combinations
import json
import cadquery as cq
import ezdxf

HERE=Path(__file__).parent/"cad"
HERE.mkdir(exist_ok=True)


def box(x,y,z,dx,dy,dz):
    return cq.Workplane("XY").box(dx,dy,dz,centered=(True,True,False)).translate((x,y,z)).val()


def save(name,parts):
    assert all(p.isValid() and p.Volume()>0 for p in parts)
    solid=cq.Compound.makeCompound(parts)
    for p,q in combinations(parts,2):
        if p.BoundingBox().xmax<q.BoundingBox().xmin or q.BoundingBox().xmax<p.BoundingBox().xmin:
            continue
        assert p.intersect(q).Volume()<1.e-5,name
    cq.exporters.export(solid,str(HERE/(name+".step")))
    return solid


def head():
    pcb=box(0,0,-1.6,12,22,1.6)
    for y in (-8.,8.):
        slot=cq.Workplane("XY",origin=(0,y,-2.)).slot2D(4.4,2.4,0).extrude(3.).val()
        pcb=pcb.cut(slot)
    op=box(0.,0.,0.,4.,5.1,4.).cut(box(0.,0.,1.2,5.,2.,4.))
    eol=box(4.25,2.55,0.,.8,1.6,.6)
    pads=[box(-4.7,y,0.,2.,1.4,.035) for y in (-3.,-1.,1.,3.)]
    solder=[box(-5.35,y,.035,1.3,1.1,1.3) for y in (-3.,-1.,1.,3.)]
    return [pcb,op,eol,*pads,*solder]


def placed(obj,angle,x,y,z):
    return obj.translate((x,y,z)).rotate((0.,0.,0.),(0.,0.,1.),angle)


def plate(name,w,h,holes,thickness):
    piece=box(0.,0.,0.,w,h,thickness)
    d=ezdxf.new("R2010")
    d.units=4
    m=d.modelspace()
    m.add_lwpolyline([(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)],close=True)
    for x,y,diameter in holes:
        piece=piece.cut(cq.Solid.makeCylinder(diameter/2,5.,(x,y,-1.)))
        m.add_circle((x,y),diameter/2)
    d.saveas(str(HERE/(name+".dxf")))
    cq.exporters.export(piece,str(HERE/(name+".step")))
    return piece


def build():
    base=head()
    item=save("head_local",base)
    all_units=[placed(item,90*i,131.5,y,10.) for i in range(4) for y in (-72.,72.)]
    cq.exporters.export(cq.Compound.makeCompound(all_units),str(HERE/"heads_placed.step"))
    holes=[(x,y,2.8) for x in (-30.,30.) for y in (-18.,18.)]
    outer=[(x,y,3.5) for x in (-38.,38.) for y in (-24.,24.)]
    lower=plate("insulator",84.,60.,holes+outer,1.5)
    cover=plate("aux_shelf",84.,60.,holes,1.5)
    card=plate("carrier_drill",65.,42.,holes,1.6)
    # Upper slab is clearance reserved for the original sonar Pico and TCA9548A.
    parts=[lower.translate((0.,0.,145.)),cover.translate((0.,0.,169.1)),
           card.translate((0.,0.,152.5)),box(0.,0.,154.1,54.,37.,10.),
           box(0.,0.,170.6,78.,50.,19.)]
    for x,y,diameter in outer:
        parts.append(cq.Solid.makeCylinder(2.8,5.,(x,y,140.)).cut(
                     cq.Solid.makeCylinder(1.75,5.,(x,y,140.))))
    for x,y,diameter in holes:
        for z,length in ((146.5,6.),(154.1,15.)):
            parts.append(cq.Solid.makeCylinder(2.6,length,(x,y,z)).cut(
                         cq.Solid.makeCylinder(1.4,length,(x,y,z))))
    stack=save("stack_placed",[p.translate((0.,-6.,0.)) for p in parts])
    assert stack.BoundingBox().zmax<=195.01
    report=dict(count=8,head_slots_mm=[4.4,2.4],head_FR4_mm3=base[0].Volume(),
                g10_mm3=lower.Volume()+cover.Volume(),carrier_FR4_mm3=card.Volume(),
                bare_laminate_g_if_1p85=(base[0].Volume()*8+lower.Volume()+cover.Volume()
                                         +card.Volume())*.00185,top_z_mm=stack.BoundingBox().zmax,
                optical_z_mm=13.,bottom_lip_mm=11.2,
                assumptions="Head nominal body, no plated thickness. Stack clearance only. No cable bend or screw heads.")
    (HERE/"geometry.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__": build()
