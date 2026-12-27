"""Four fixed push faces plus top-deck interfaces. All dimensions in mm.
Local +x is forward, +y left. Rerun with --config as_measured.json --out as_measured.
The placeholder stock mounting holes are excluded from the production DXF.
"""
from __future__ import annotations
from pathlib import Path
import argparse, csv, json, math, itertools
import numpy as np
import cadquery as cq
import trimesh
import ezdxf
from shapely.geometry import Polygon, Point, box as rect
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
V = cq.Vector
X,Y,Z = (1,0,0),(0,1,0),(0,0,1)
O = (0,0,0)


def block(x1,x2,y1,y2,z1,z2):
    return cq.Solid.makeBox(x2-x1,y2-y1,z2-z1,V(x1,y1,z1))


def cyl(d,p,l,ax=Z):
    return cq.Solid.makeCylinder(d/2,l,V(*p),V(*ax))


def rot(s,j):
    return s.rotate(O,Z,90*j) if j else s


def xyturn(u,v,j):
    for _ in range(j):
        u,v=-v,u
    return u,v


def flat(poly, z, height):
    return cq.Workplane("XY",origin=(0,0,z)).polyline(list(poly)).close().extrude(height).val()


def xsink(s,x,y,z):
    return s.cut(cyl(3.5,(x-25,y,z),27,X),
                 cq.Solid.makeCone(1.75,3.55,1.8,V(x-1.70,y,z),V(*X)))


def output_mesh(s,path):
    # OCCT gets triangulated here and the actual serialized STL is read back.
    s.exportStl(str(path), tolerance=.035, angularTolerance=.10, relative=False)
    t=trimesh.load_mesh(path)
    assert t.is_watertight and t.is_winding_consistent and t.volume>0, path
    assert len(t.split(only_watertight=False))==1, path
    assert abs(t.volume-s.Volume())/s.Volume()<.004, path
    return t


def holes_csv(path,holes):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["interface","x_mm","y_mm","diameter_mm","cut"])
        w.writerows(holes)


def trace_plate(path,outline,windows,holes):
    doc=ezdxf.new("R2010",units=ezdxf.units.MM)
    model=doc.modelspace()
    for poly in [outline,*windows]:
        model.add_lwpolyline(list(poly.exterior.coords)[:-1],close=True)
    for role,x,y,d,use in holes:
        if use:
            model.add_circle((x,y),d/2)
    doc.saveas(path/"deck_cut_mm.dxf")
    size=320
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}mm" height="{size}mm">',
         '<g stroke="#092d42" fill="none" stroke-width=".20" transform="translate(160 160) scale(1 -1)">']
    for poly in [outline,*windows]:
        pts=" ".join(f"{x:.4f},{y:.4f}" for x,y in poly.exterior.coords)
        svg.append(f'<polygon points="{pts}"/>')
    for role,x,y,d,use in holes:
        col='#006e68' if use else '#c9360d'
        svg.append(f'<g stroke="{col}"><circle cx="{x}" cy="{y}" r="{d/2}"/><path d="M{x-2} {y}h4 M{x} {y-2}v4"/></g>')
    svg.append('</g><path d="M16 310h100 M16 307v6 M116 307v6" stroke="black" stroke-width=".25"/>')
    label='RED = UNVERIFIED STOCK HOLES / NOT IN DXF' if any(not h[4] for h in holes) else 'ALL DRILLS IN DXF'
    svg.append(f'<g font-family="Arial" font-size="3.6" fill="#0a2840"><text x="16" y="10">TOP VIEW  /  +X FORWARD  →     +Y LEFT  ↑     ORIGIN AT DECK CENTER</text><text x="54" y="307">100 mm</text><text x="142" y="311" fill="#b32a19">{label}</text></g></svg>')
    (path/"deck_1_to_1.svg").write_text("\n".join(svg),"utf8")


def make(cfg,path):
    out=path
    for sub in ["stl","step","cut","views"]:
        (out/sub).mkdir(parents=True,exist_ok=True)
    H=cfg["outer_mm"]/2
    gap=cfg["skirt_gap_mm"]
    zi=cfg["deck_z_mm"]
    zd=zi-cfg["deck_thickness_mm"]
    top=cfg["stock_top_z_mm"]
    ins=cfg["insert_bore_mm"]
    cx,cz=cfg["camera_aim_xz_mm"]
    angle=cfg["camera_theta_deg"]
    light=bool(cfg.get("lightweight",False))
    quad=bool(cfg.get("four_cameras",False))
    assert 146.85<=H<=148.5 and 2<=gap<=5
    assert 136<=zd<=152 and 8<=zd-top<=30
    assert 3.5<=ins<=4.5 and 27<=angle<=35
    assert len(cfg["stock_holes_xy_mm"])==4
    B=H-3               # back plane of flat face
    C=B-8               # uniform corner column bolt centre
    M=B-3.5             # center column front/rear edge clears 270 mm deck
    zt=gap+46
    a=cq.Assembly(name="GDX_four_face")
    actual={}
    refs={}
    parts=[]
    volumes={}
    colors={"push":(0.11,0.49,0.53),"post":(.13,.26,.36),"camera":(.94,.51,.12),
            "plate":(.48,.65,.72),"stock":(.4,.44,.52),"tyre":(.16,.17,.23),
            "sensor":(.52,.35,.72),"board":(.16,.53,.36),"stop":(.87,.20,.21)}
    def place(key,shape,role,physical=True):
        assert shape.isValid() and shape.Volume()>0, key
        a.add(shape,name=key,color=cq.Color(*colors[role]))
        (actual if physical else refs)[key]=shape
        parts.append((key,shape,role,physical))
    def printpart(name,s,n,direction=None):
        assert s.isValid() and len(s.Solids())==1,(name,len(s.Solids()))
        s.exportStep(str(out/"step"/(name+".step")))
        if direction is not None:
            s=s.rotate(O,*direction)
        bb=s.BoundingBox()
        s=s.translate((-bb.xmin,-bb.ymin,-bb.zmin))
        t=output_mesh(s,out/"stl"/(name+".stl"))
        assert max(t.extents[:2])<180 and t.extents[2]<160
        volumes[name]=dict(count=n,bounds_mm=t.extents.round(2).tolist(),solid_g=round(s.Volume()*.001*cfg["print_g_cm3"],2))
    # Positive-y half at the front takes a high/low pair different from its
    # neighbour so orthogonal bolts cannot intersect inside the corner post.
    faces=[]
    for sign,levels,name in ((1,(24,38),"01_flank_A"),(-1,(31,45),"02_flank_B")):
        tip=H-.20
        face=flat([(H,sign*.15),(H,sign*tip),(B,sign*(B-.20)),(B,sign*.15)],gap,46)
        for zz in (gap+1.2,zt-4):
            lo,hi=sorted((sign*17,sign*(B-17)))
            face=face.fuse(block(B-5.5,B,lo,hi,zz,zz+2.8))
        for z in (24,39):
            face=xsink(face,H,sign*8,z)
        for z in levels:
            face=xsink(face,H,sign*C,z)
        if light:
            # Skin remains continuous below 25 mm. Leave a thick land at
            # every bolt, and retain lateral stiffness at the two returns.
            lo,hi=sorted((sign*17,sign*(B-17)))
            face=face.cut(block(B-.1,B+1.25,lo,hi,gap+4.1,zt-4.1))
            for y in (37,72,107):
                lo,hi=sorted((sign*(y-14),sign*(y+14)))
                opening=block(B-1,H+1,lo,hi,26,zt-6)
                opening=opening.fillet(4,[e for e in opening.Edges() if e.BoundingBox().xlen>4.8])
                face=face.cut(opening)
        face=face.clean()
        faces.append(face)
        printpart(name,face,4,(Y,90))
    # 16 mm thick clamping lands. Lower edge remains clear of the floor.
    corner=block(B-16,B,B-16,B,19 if light else gap,zd)
    for z in (24,38):
        corner=corner.cut(cyl(3.5,(B-20,C,z),25,X))
    for z in (31,45):
        corner=corner.cut(cyl(3.5,(C,B-20,z),25,Y))
    # L section along the unsupported span, cap at both threaded ends.
    leg=3.5 if light else 5
    corner=corner.cut(block(B-17,B-leg,B-17,B-leg,51,zd-10))
    corner=corner.cut(cyl(ins,(C,C,zd-7),8))
    mid=block(B-16,B,-16,16,gap,53).fuse(block(B-7,B,-16,16,53,zd))
    mid=mid.cut(block(B-8,B-2.6,-9,9,53,zd-10))
    if light:
        mid=block(B-7,B,-14,14,19,zd)
        mid=mid.cut(block(B-8,B-2,-11,11,45,zd-10))
    for y in (-8,8):
        for z in (24,39):
            mid=mid.cut(cyl(3.5,(B-20,y,z),25,X))
        mid=mid.cut(cyl(ins,(M,y,zd-7),8))
    corner=corner.clean()
    mid=mid.clean()
    printpart("03_corner",corner,4,(Y,90))
    printpart("04_middle",mid,4,(Y,90))
    holes=[]
    def hole(role,x,y,d,use=True):
        holes.append((role,x,y,d,use))
    for i in range(4):
        for kind,s,role in (("flank_A",faces[0],"push"),("flank_B",faces[1],"push"),
                             ("corner",corner,"post"),("middle",mid,"post")):
            place(f"{kind}_{i}",rot(s,i),role)
        hole("corner",*xyturn(C,C,i),3.5)
        for sy in [-8,8]:
            hole("middle",*xyturn(M,sy,i),3.5)
        for sy in (62,98):
            hole("ultrasonic",*xyturn(129,sy,i),3.5)
    # Fixed camera bracket. Aim point is a nominal lens datum. PCB locator
    # holes reside on two rows at +0 and -12.5 mm from its upper row.
    def pose(s):
        return s.rotate(O,Y,angle).translate((cx,0,cz))
    base=block(78,118,-22,22,zi,zi+4)
    if light:
        base=base.cut(block(84,112,-10,10,zi-1,zi+5))
    for ix,iy in itertools.product((84,112),(-16,16)):
        base=base.cut(cyl(3.5,(ix,iy,zi-1),7))
        for k in (0,2):
            hole("camera",*xyturn(ix,iy,k),3.5)
    back=block(-17,-13,-22,22,-17,4)
    # Relief behind the ribbon and rear board components.
    back=back.cut(block(-18,-12,-7,7,-18,-1.5))
    for q,z in itertools.product((-10.5,10.5),(0,-12.5)):
        back=back.cut(cyl(2.45,(-20,q,z),11,X))
    cam=pose(back)
    for sig in (-1,1):
        lo,hi=sorted((sig*16,sig*22))
        leg=block(92,103,lo,hi,zi,cz-2)
        if light:
            for zl in (zi+10,zi+48):
                leg=leg.cut(block(95,100,lo-1,hi+1,zl,zl+32))
        cam=cam.fuse(leg)
    cam=cam.fuse(base).clean()
    printpart("05_cam_bridge",cam,2)
    for i in (0,2):
        place(f"bridge_{i}",rot(cam,i),"camera")
        mod=block(-9.5,-8.3,-12.5,12.5,-14.5,9.5).fuse(cyl(13.4,(-8.3,0,0),11.2,X))
        place(f"camera_module_{i}",rot(pose(mod),i),"sensor",False)
    if quad:
        assert abs(H-147)<1.e-6 and (cx,cz,angle)==(116.,240.,31.)
        # Above the main SBC the side pillars dogleg back onto the same
        # calibrated rear plate as the forward-facing Camera Module 3 Wide.
        side=block(124,144,-22,22,zi,zi+4)
        for x,y in [(128,-11),(128,11),(M,-8),(M,8)]:
            side=side.cut(cyl(3.5,(x,y,zi-1),6))
            if x==128:
                for i in (1,3):
                    hole("side_camera",*xyturn(x,y,i),3.5)
        profile=[(125,zi),(134,zi),(134,206),(126,225),(126,cz-2),
                 (115,cz-2),(115,225),(125,203)]
        for y in (-16,22):
            upright=cq.Workplane("XZ",origin=(0,y,0)).polyline(profile).close().extrude(6).val()
            upright=upright.cut(block(127.5,131.5,y-7,y+1,zi+10,196))
            side=side.fuse(upright)
        side=side.fuse(pose(back).translate((23,0,0))).clean()
        printpart("07_side_camera",side,2)
        for i in (1,3):
            place(f"side_bridge_{i}",rot(side,i),"camera")
            place(f"camera_module_{i}",rot(pose(mod).translate((23,0,0)),i),"sensor",False)
        for xx,yy in itertools.product((-38,38),(-30,18)):
            hole("aux_pi",xx,yy,3.5)
    # These are mechanical keepouts, not fabricated parts.
    place("base_urdf",block(-135,135,-92.5,92.5,70,top),"stock",False)
    for j,(x,y) in enumerate(itertools.product((-85,85),(-97.5,97.5))):
        place(f"wheel_{j}",cyl(75,(x,y-15,37.5),30,Y),"tyre",False)
    place("pi_stack",block(-51,59,38,122,zi,zi+55),"board",False)
    if quad:
        place("aux_pi_space",block(-51,59,-48,36,zi,zi+65),"sensor",False)
    else:
        place("radar_or_processor",block(-42.5,42.5,-48.5,36.5,zi,zi+55),"sensor",False)
    place("enclosed_module",block(-36,36,-86,-60,zi,zi+25),"sensor",False)
    for i in range(4):
        place(f"sonar_{i}",rot(block(116,146,54,106,zi,zi+30),i),"sensor",False)
    place("stop",block(-102.5,-57.5,-133,-99,zi,zi+65),"stop",False)
    for x,y in itertools.product(cfg["pi_holes_x_mm"],cfg["pi_holes_y_mm"]):
        hole("pi_base",x,y,2.9)
    for x,y in itertools.product((-29,29),(-81,-65)):
        hole("enclosed",x,y,3.5)
    hole("stop_wire",-80,-116,22.3)
    for d in (-.5,.5):
        hole("stop_mount",-80+cfg["emergency_mount_pitch_mm"]*d,-116,3.5)
    measured=bool(cfg["stock_holes_measured"])
    for j,(x,y) in enumerate(cfg["stock_holes_xy_mm"]):
        hole("stock",x,y,3.5,measured)
        stand=cyl(8,(x,y,top),zd-top).cut(cyl(3.4,(x,y,top-1),zd-top+2))
        place(f"standoff_{j}",stand,"stock",False)
    # Cut plate edge remains behind all four pushing planes. Keep a 7 mm
    # local web around stock posts, connector and emergency button lands.
    E=H-3
    outline=rect(-E+5,-E+5,E-5,E-5).buffer(5,quad_segs=10)
    windows=[]
    ties=[rect(min(x,math.copysign(124,x)),y-8,max(x,math.copysign(124,x)),y+8)
          for x,y in cfg["stock_holes_xy_mm"]]
    land=unary_union(ties+[Point(x,y).buffer(d/2+6.5) for role,x,y,d,use in holes]+[
        rect(-106,-136,-54,-96),rect(-44,-50,44,38)])
    for x1,x2,y1,y2 in [(47,116,28,119),(47,116,-119,-28),(-116,-47,-119,-28),(-116,-47,28,119),
                         (-29,10,60,98),(-41,41,-120,-94),(49,71,-13,13),(-71,-49,-13,13)]:
        window=rect(x1,y1,x2,y2).difference(land).buffer(-4,quad_segs=6).buffer(4,quad_segs=6)
        for p in getattr(window,"geoms",[window]):
            if p.area>65:
                assert not p.interiors, "stock hole is floating in a plate cutout"
                windows.append(p)
    if light:
        # No holes through the center 58 x 24 mm electronics landing.
        for ya,yb in [(-44,-19),(7,32)]:
            windows.append(rect(-32,ya,32,yb).buffer(-4).buffer(4,quad_segs=6))
    blank=outline.difference(unary_union(windows))
    for a1,a2 in itertools.combinations(holes,2):
        assert math.dist(a1[1:3],a2[1:3])>(a1[3]+a2[3])/2+1.3,(a1,a2)
    for role,x,y,d,use in holes:
        assert blank.contains(Point(x,y).buffer(d/2+1.3)),(role,x,y)
    cutters=[flat(list(p.exterior.coords)[:-1],zd-1,zi-zd+2) for p in windows]
    cutters.extend([cyl(d,(x,y,zd-1),zi-zd+2) for role,x,y,d,use in holes if use])
    plate=flat(list(outline.exterior.coords)[:-1],zd,zi-zd).cut(*cutters).clean()
    assert len(plate.Solids())==1
    place("06_deck",plate,"plate")
    plate.exportStep(str(out/"step"/"06_deck.step"))
    trace_plate(out/"cut",outline,windows,holes)
    holes_csv(out/"cut"/"interfaces.csv",holes)
    # Small sacrificial gauge for gap, screw heads and chosen insert.
    sample=block(0,84,0,18,0,8)
    for i,d in enumerate((ins-.2,ins,ins+.2,3.5,2.45)):
        sample=sample.cut(cyl(d,(9+13*i,9,-1),10))
    for y,h in [(0,2.5),(6,3.),(12,4.)]:
        sample=sample.fuse(block(84,99,y,y+6,0,h))
    sample=sample.cut(cyl(3.5,(74,9,-1),10),cq.Solid.makeCone(1.75,3.55,1.8,V(74,9,6.3),V(*Z))).clean()
    printpart("00_fit_coupon",sample,1)
    a.export(str(out/"assembly.step"))
    fixtures=ROOT.parent/"electronics"/"parts"/"in_vehicle.step"
    sensor_count=0
    interface_count=0
    if fixtures.exists() and abs(zi-140)<1.e-6:
        sub=cq.importers.importStep(str(fixtures))
        mounts=[s for val in sub.vals() for s in val.Solids()]
        assert len(mounts)==7,len(mounts)
        kept=[p for p in parts if not p[0].startswith(("sonar_","enclosed_module","stop"))]
        add=cq.Assembly(name="mounted")
        for key,s,role,physical in kept:
            add.add(s,name=key,color=cq.Color(*colors[role]))
        for j,part in enumerate(mounts):
            key=f"fixture_{j}"
            col="stop" if part.BoundingBox().xmin < -70 and part.BoundingBox().ymax < -80 else "sensor"
            add.add(part,name=key,color=cq.Color(*colors[col]))
            kept.append((key,part,col,True))
        for typ,x,y,d,use in holes:
            if typ in ("ultrasonic","enclosed","stop_mount"):
                probe=cyl(3.15,(x,y,zd-.5),40)
                assert plate.intersect(probe).Volume()<1.e-4
                assert any(p.intersect(cyl(5.6,(x,y,zi-.1),4)).Volume()>1 for p in mounts),(typ,x,y)
                assert all(p.intersect(probe).Volume()<1.e-4 for p in mounts),(typ,x,y)
                interface_count+=1
        add.export(str(out/"mounted.step"))
        sensor_count=len(mounts)
    # Pairwise exact-shape intersections, including known envelopes.
    def check(k1,s1,k2,s2):
        b,t=s1.BoundingBox(),s2.BoundingBox()
        for ax in "xyz":
            if min(getattr(b,ax+"max"),getattr(t,ax+"max"))-max(getattr(b,ax+"min"),getattr(t,ax+"min"))<.001:
                return
        v=s1.intersect(s2).Volume()
        if v>1.e-4:
            raise ValueError(f"interference {k1} {k2} {v:.3f} cubic mm")
    checks=0
    for (k1,s1,r1,f1),(k2,s2,r2,f2) in itertools.combinations(parts,2):
        # Simplified URDF stock wheel cylinders overlap its stock rectangular
        # body. They are not newly mated pieces, so do not test those pairs.
        if {r1,r2}=={"stock","tyre"}: continue
        check(k1,s1,k2,s2)
        checks+=1
    extra=0
    if sensor_count:
        for (k1,s1,r1,f1),(k2,s2,r2,f2) in itertools.combinations(kept,2):
            if k1.startswith("fixture_") or k2.startswith("fixture_"):
                check(k1,s1,k2,s2)
                extra+=1
    all_shapes=cq.Compound.makeCompound([s for _,s,_,_ in parts])
    extent=all_shapes.BoundingBox()
    dims=[round(b,3) for b in (extent.xlen,extent.ylen,extent.zmax)]
    assert max(dims)<300 and all_shapes.isValid()
    plate_mass=round(plate.Volume()*.001*cfg["plate_g_cm3"],2)
    print_mass=round(sum(v["solid_g"]*v["count"] for k,v in volumes.items() if not k.startswith("00")),2)
    result=dict(config=cfg,parts=volumes,deck_solid_g=plate_mass,FDM_if_solid_g=print_mass,
                allowance_other_g=round(2500-plate_mass-print_mass,1),collision_pairs_checked=checks,
                max_occupied_mm=dims,complete_stock_interface=measured,
                sensor_cad_solids=sensor_count,external_checks=extra,m3_probes=interface_count,
                drill_count=sum(1 for *_,use in holes if use),window_count=len(windows))
    (out/"inspection.json").write_text(json.dumps(result,indent=2),"utf8")
    print(json.dumps(result,indent=2))
    return (kept if sensor_count else parts),colors


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=ROOT/"geometry.json")
    p.add_argument("--out",type=Path,default=ROOT/"kit")
    opt=p.parse_args()
    make(json.loads(opt.config.read_text("utf8")),opt.out)
