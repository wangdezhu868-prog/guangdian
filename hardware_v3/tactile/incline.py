"""Gravity-only test cradle for installed half plate A, fixed-angle pairs."""
import sys
sys.dont_write_bytecode=True
from build import *
ANGLES=(15,22.5,30,45,60)

def mount(theta,s):
    return s.translate((-88,0,0)).rotate((0,0,0),Y,-theta).translate((0,0,13))

def label(theta):return "T06_"+str(theta).replace(".","p")

def wedge(theta,y=27):
    a=math.radians(theta)
    poly=[(0,4),(34*math.cos(a),4),(34*math.cos(a),13+34*math.sin(a)),(0,13)]
    web=cq.Workplane("XZ",origin=(0,y+10,0)).polyline(poly).close().extrude(20).val()
    base=box(-36,60,y-10,y+10,0,4)
    blank=base.fuse(web)
    return blank.cut(mount(theta,cyl(98,y,-10.6,3.3,11.6)),
                     *[cyl(x,y,-1,4.6,6) for x in (-28,52)]).clean()

def fastener(y):
    # M4 x 16 nominal head, engagement modelled by tap core.
    return cyl(98,y,-10,3.25,10).fuse(cyl(98,y,0,4,6),cyl(98,y,6,8,4)).clean()

def station(source,t):
    w=wedge(t)
    fixed={"wedge1":w,"wedge2":w.translate((0,90,0))}
    p={k:mount(t,s) for k,s in source.items()}
    p.update({f"M4_{y}":mount(t,fastener(y)) for y in (27,117)})
    return {**fixed,**p}

def build_gravity():
    s=printed()
    source=module(s,"A",True)
    source["T05"]=s["T05"]
    stats={}
    for t in ANGLES:
        tag=label(t)
        data=station(source,t)
        geom=stl(tag,data["wedge1"],False)
        motion=check(data,old=set(source))
        if t==30: motion.update(**export("gravity_30",data))
        mat=[(v.Volume()*(.00785 if k.startswith("M") else
                          .00139 if k.startswith("PET") else
                          .00185 if k.startswith("ele") else PETG),v.Center().toTuple())
             for k,v in data.items()]
        kg=np.array([m for m,v in mat])
        com=kg@np.array([v for m,v in mat])/sum(kg)
        margin=min(com[0]+36,60-com[0],com[1]-17,127-com[1])
        assert margin>15 and abs(com[1]-72)<8
        assert min(bbox(v)[2][0] for v in data.values())>-.001
        stats[tag]=dict(nominal_deg=t,**geom,assembly_check=motion,
                        estimated_com_mm=com.round(2).tolist(),static_margin_mm=round(margin,2),
                        span_mm=round(34*math.cos(math.radians(t)),4),
                        rise_mm=round(34*math.sin(math.radians(t)),4))
    (HERE/"incline.json").write_text(json.dumps(stats,indent=2)+"\n")
    print([(k,v["PETG_g"],v["static_margin_mm"]) for k,v in stats.items()])

if __name__=="__main__":build_gravity()
