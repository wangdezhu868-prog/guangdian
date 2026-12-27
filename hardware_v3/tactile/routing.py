"""Clearance only. 8 insulated wire bundles, from head edge to deck. No plug model."""
import sys
sys.dont_write_bytecode=True
from build import *

def route(i,y):
    def r(x,X,b,B,z,Z):return box(x,X,y+b,y+B,z,Z)
    # Use generous rectangular turning pockets where a sharper fold is not needed.
    lead=r(116.5,125.5,-4,4,10,12)
    if i%2==0:
        dy=8 if y>0 else -8
        s=lead.fuse(r(116.5,121.5,-4,4,10,58),r(116.5,142,-4,4,52,58),
                    r(137,142,-4,4,52,134),r(107,142,min(-4,dy-4),max(4,dy+4),128,134),
                    r(107,112,dy-4,dy+4,128,147)).clean()
    else:
        s=lead.fuse(r(116.5,121.5,-4,4,10,134),r(82,121.5,-4,4,128,134),
                    r(82,87,-4,4,128,147)).clean()
    return turn(s,i)

def build_routes():
    r={f"installed_{i}":s for i,s in enumerate(read(HERE/"installed.step"))}
    new={f"route_{i}_{y}":route(i,y) for i in range(4) for y in (-72,72)}
    checks=check({**r,**new},old=set(r))
    passing={k:[round(s.Center().x,3),round(s.Center().y,3)] for k,v in new.items()
             for s in [v.intersect(box(-150,150,-150,150,141,146))]}
    result=dict(checks=checks,deck_centers_mm=passing,**export("routing",new))
    (HERE/"routing.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":build_routes()
